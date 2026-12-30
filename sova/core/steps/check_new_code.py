"""Step: check the new code the way SonarCloud's quality gate will, before the first push.

SonarCloud judges a pull request only after its CI passed, so a coverage gap
or a rule finding it raises costs another push and another CI run. This step
runs right after ``develop``, whose inner check loop just ran ``make check``
and so wrote a ``coverage.xml`` for exactly this worktree. It reports the
share of added lines that run covered (``sova.core.new_code_coverage``, no
extra test run) and the local SonarCloud rule findings on them
(``sova.core.local_sonar_rules``), plus the comment and docstring length
findings (``sova.core.local_prose_rules``). When coverage is below
``external_reviews.sonarcloud.coverage_threshold`` or a rule fires, the agent
gets one prompt for both and leaves its edits uncommitted, so ``commit``,
``validate`` and ``review`` handle them like the rest of the change.

It runs right after ``develop`` rather than right before ``push``: later steps
edit files without running ``make check`` again, so by ``push`` the report
usually predates the code and says nothing about it. The agent's own edits here
can still add a rule finding (merged branches pushing a function over the
Cognitive Complexity limit, a nested ``with``), and the rules need no test run,
so ``check_new_code_rules`` (:class:`CheckNewCodeRulesStep`) runs them again
right before ``commit``.

Coverage is measured once: after the agent adds tests the report predates
them, and re-measuring would need another test run (``validate``'s
``make check`` is the one that measures them, before ``push``). A coverage gap
therefore gets one agent pass. The rules need no test run, so they are
re-checked from the recomputed diff after every pass, up to
``external_reviews.sonarcloud.local_precheck_attempts`` passes. Whatever
shortfall remains is logged and the pipeline goes on to push, never blocked
by it.

The SonarCloud half runs only where SonarCloud is set up
(``external_reviews.sonarcloud.local_precheck``); the prose half runs in every
project unless ``validation.prose_budget`` is off.
"""

from __future__ import annotations

import asyncio
import os
import tempfile
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path

from sova.adapters.external_reviews import coverage_test_rules
from sova.core import local_prose_rules
from sova.core.agent_dispatch import dispatch_prompt
from sova.core.context import BUDGET_STOP_RETRY_THRESHOLD, ExecutionContext
from sova.core.local_prose_rules import ProseLimits, is_prose_rule
from sova.core.local_sonar_rules import RuleFinding, check_file, format_findings
from sova.core.new_code_coverage import (
    CoverageState,
    NewCodeCoverage,
    added_lines,
    changed_python_files,
    format_gaps,
    measure,
    merge_base,
)
from sova.core.steps._commit_fold import _resolve_base_ref
from sova.core.steps.address_review import _checked_content
from sova.core.steps.base import BaseStep, StepResult
from sova.core.steps.commit import is_agent_artifact
from sova.git.artifact_exclusions import RUNTIME_STATE_PATHS
from sova.llm.errors import SandboxUnavailableError
from sova.utils.logging import get_logger
from sova.utils.shell import run

log = get_logger(component="step.check_new_code")


@dataclass(frozen=True)
class NewCodeReport:
    """One pass of the check: the coverage result and the rule findings on added lines."""

    # None when coverage is not measured: the rules-only pass before commit, or no SonarCloud set up.
    coverage: NewCodeCoverage | None
    findings: list[RuleFinding] = field(default_factory=list)
    # True once an agent pass was given the coverage gap: the gap is not asked for again, nor re-measured.
    coverage_fixed: bool = False
    # git could not list the added lines: no rule ran, which must not read as "no rule findings".
    diff_failed: bool = False

    @property
    def coverage_gap(self) -> bool:
        """Whether the agent still has to be given the coverage gap."""
        return self.coverage is not None and self.coverage.state == CoverageState.BELOW and not self.coverage_fixed

    @property
    def needs_fix(self) -> bool:
        return self.coverage_gap or bool(self.findings)

    def summary(self) -> str:
        if self.diff_failed and self.coverage is None:
            return "could not list the added lines; local rules not checked"
        if self.diff_failed:
            return f"{self.coverage.summary()}; local rules not checked"
        rules = f"{len(self.findings)} local rule finding(s)" if self.findings else "no rule findings"
        return f"{self.coverage.summary()}; {rules}" if self.coverage is not None else rules


@dataclass(frozen=True)
class RuleSelection:
    """Which local rules run: the SonarCloud ones, and the prose ones with their limits (``None`` for off)."""

    sonar: bool
    prose: ProseLimits | None

    @property
    def any(self) -> bool:
        return self.sonar or self.prose is not None


@dataclass
class _FixPasses:
    """Where the fix loop ended."""

    report: NewCodeReport
    most_findings: int
    attempts: int = 0
    note: str = ""
    # A failed pass whose edits are still in the worktree.
    unverified: bool = False


async def rule_findings(
    cwd: Path, base_sha: str, added: dict[str, set[int]], rules: RuleSelection
) -> list[RuleFinding]:
    """Run the selected local rules on every Python file the change adds lines to, against its merge-base version."""
    findings: list[RuleFinding] = []
    async for path, lines, text, base in changed_python_files(cwd, base_sha, added):
        if rules.sonar:
            findings.extend(check_file(path, text, lines, base))
        if rules.prose is not None:
            findings.extend(local_prose_rules.check_file(path, text, lines, base, rules.prose))
    return findings


async def inspect_new_code(
    cwd: Path,
    base_sha: str,
    threshold: Decimal,
    *,
    expected_stamp: str = "",
    provenance_unknown: bool = False,
    rules: RuleSelection,
    coverage: bool = True,
) -> NewCodeReport:
    """Measure new-code coverage (unless *coverage* is False) and run the local rules on the change's added lines."""
    added = await added_lines(cwd, base_sha)
    if added is None:
        failed = NewCodeCoverage(CoverageState.DIFF_FAILED, threshold) if coverage else None
        return NewCodeReport(failed, diff_failed=True)
    measured = (
        measure(cwd, added, threshold, expected_stamp=expected_stamp, provenance_unknown=provenance_unknown)
        if coverage
        else None
    )
    return NewCodeReport(measured, await rule_findings(cwd, base_sha, added, rules))


async def recheck_rules(
    cwd: Path, base_sha: str, previous: NewCodeReport, rules: RuleSelection
) -> NewCodeReport | None:
    """The report after an agent pass given *previous*: its rules re-run on the diff as it stands now.

    The coverage result is carried over, marked fixed when that pass was given
    the gap. ``None`` when git cannot list the added lines.
    """
    added = await added_lines(cwd, base_sha)
    if added is None:
        return None
    findings = await rule_findings(cwd, base_sha, added, rules)
    return NewCodeReport(previous.coverage, findings, coverage_fixed=previous.coverage_fixed or previous.coverage_gap)


def build_fix_prompt(report: NewCodeReport, base_sha: str, test_cmd: str = "") -> str:
    """The agent prompt for one pass; *base_sha* tells the agent which tests the base has and which are its own."""
    sections = ["Before this change is pushed, SOVA checked its new code. Fix what it found below."]
    if report.coverage_gap and report.coverage is not None:
        sections.append(
            "## New-code coverage\n\n"
            f"The change's added lines are {report.coverage.share}% covered; the gate requires "
            f"{report.coverage.threshold}%. The added lines no test covers:\n\n"
            f"{format_gaps(report.coverage)}\n\n"
            "Add tests until the gate is met, then stop: it is a share of the added lines, not every line. "
            "Judge that from the list above and never run the whole suite here: the pipeline's own check does that "
            "next. A test this change added is yours to reshape: put a new case into it, or merge two that share "
            "their set-up.\n\n"
            f"{coverage_test_rules(test_cmd).rstrip()}"
        )
    sonar = [f for f in report.findings if not is_prose_rule(f.rule)]
    prose = [f for f in report.findings if is_prose_rule(f.rule)]
    if sonar:
        sections.append(
            "## SonarCloud rules\n\n"
            f"These findings are on lines this change added:\n\n{format_findings(sonar)}\n\n"
            "For a `# noqa:` comment, keep the parenthesised reason the project requires but rephrase it "
            "without a comma. For Cognitive Complexity, extract helpers rather than suppressing it."
        )
    if prose:
        sections.append(
            "## Comment and docstring length\n\n"
            f"These comments and docstrings this change added are too long:\n\n{format_findings(prose)}\n\n"
            "Keep what the code cannot say (a reason, a constraint, a non-obvious contract) and cut what restates "
            "the code or narrates history. Never reword or remove a directive comment (`noqa`, `NOSONAR`, "
            "`type: ignore`, `pragma`, `fmt:`). Where the length is genuinely needed (a licence header, "
            "say), keep it and add `# prose-budget: <reason>` on the block or after the docstring instead."
        )
    sections.append(
        "Leave your edits uncommitted (do not run git commit): the pipeline commits them with the rest of the "
        "change. Do not change behaviour to raise coverage. Do not skip or weaken a test, and do not delete one "
        f"that commit {base_sha[:12]} (the base of this change) already has."
    )
    return "\n\n".join(sections)


async def _untracked_agent_files(cwd: Path) -> frozenset[str] | None:
    """Untracked agent-folder files, SOVA's runtime state aside; None when git could not list them."""
    listed = await run("git", "-c", "core.quotePath=false", "ls-files", "--others", "--exclude-standard", "-z", cwd=cwd)
    if not listed.success:
        return None
    return frozenset(
        n for n in listed.stdout.split("\0") if n and is_agent_artifact(n) and not n.startswith(RUNTIME_STATE_PATHS)
    )


async def _restore_tree(ctx: ExecutionContext, before: str, kept: frozenset[str]) -> bool:
    """Put the worktree's files back to the tree *before*, through a throwaway index; ``False`` when it cannot."""
    cwd = Path(ctx.working_dir)
    after = await _checked_content(ctx, kept) if before else ""
    if not after:
        return False
    if after == before:
        return True
    try:
        with tempfile.TemporaryDirectory(prefix="sova-restore-") as scratch:
            env = {**os.environ, "GIT_INDEX_FILE": str(Path(scratch) / "index")}
            for args in (
                ("read-tree", after),
                ("update-index", "-q", "--refresh"),
                ("read-tree", "-m", "-u", after, before),
            ):
                result = await run("git", *args, cwd=cwd, env=env)
                if not result.success:
                    log.warning("step.check_new_code.restore_failed", stderr=result.stderr[:200])
                    return False
    except Exception:  # noqa: BLE001 (a failed restore is reported in the summary and must not fail the step)
        log.warning("step.check_new_code.restore_failed", exc_info=True)
        return False
    return True


async def _discard_edits(ctx: ExecutionContext, before: str, kept: frozenset[str]) -> bool:
    """Restore *before*, with the timeout's partial-work commit blocked unless the restore succeeds."""
    previous = ctx.partial_work_blocked
    # Blocked first: a cancel ends the await while the shielded restore is still running.
    ctx.partial_work_blocked = "a failed or cancelled fix pass left unverified edits that could not be discarded"
    restored = await asyncio.shield(_restore_tree(ctx, before, kept))
    if restored:
        ctx.partial_work_blocked = previous
    return restored


def step_timeout(ctx: ExecutionContext, floor: int) -> int:
    """The step's hard timeout: every agent pass it may run, each capped at ``validation.fix_timeout``, plus git.

    Never below *floor* (the engine's default for a step), so a small ``fix_timeout`` cannot shorten it.
    """
    passes = ctx.config.external_reviews.sonarcloud.local_precheck_attempts
    return max(floor, passes * ctx.config.validation.fix_timeout + 120)


class CheckNewCodeStep(BaseStep):
    name = "check_new_code"
    max_retries = 0
    requires_tools = True
    # A report, plus edits the agent leaves for CommitStep: nothing of its own for the base gate to check.
    no_artifact = True
    # False for the rules-only pass before commit: the report predates the edits it checks.
    measures_coverage = True
    # Set for the last pass before commit: a failed pass's unverified edits must not reach it (the review may not run).
    discards_failed_pass = False

    async def execute(self, ctx: ExecutionContext) -> StepResult:
        cwd = Path(ctx.working_dir)
        sonar = ctx.config.external_reviews.sonarcloud
        rules = _rule_selection(ctx)
        base_ref = await _resolve_base_ref(cwd, ctx.base_branch)
        base_sha = await merge_base(cwd, base_ref) if base_ref else None
        if base_sha is None:
            log.warning("step.check_new_code.no_merge_base", base_branch=ctx.base_branch)
            return StepResult(success=True, summary="Could not find the merge base; new-code check skipped")

        cost_before = ctx.cost_usd
        report = await inspect_new_code(
            cwd,
            base_sha,
            sonar.coverage_threshold,
            expected_stamp=ctx.coverage_report_stamp,
            # An empty stamp is no known provenance (develop ran no check, or reused a record with none).
            provenance_unknown=not ctx.coverage_report_stamp,
            coverage=self.measures_coverage and rules.sonar,
            rules=rules,
        )
        self._log_report(ctx, report, attempt=0)
        passes = await self._fix_passes(ctx, base_sha, report, rules)

        last = passes.report
        if last.needs_fix:
            log.warning(
                "step.check_new_code.shortfall_left",
                step=self.name,
                attempts=passes.attempts,
                coverage_gap=last.coverage_gap,
                share=str(last.coverage.share) if last.coverage is not None else None,
                rules=sorted({f.rule for f in last.findings}),
            )
        summary = _summary(report, last, passes.attempts, passes.most_findings) + passes.note
        return StepResult(
            # Edits no check saw and git could not discard must not reach commit as if they had passed.
            success=not passes.unverified,
            summary=summary,
            error=summary if passes.unverified else None,
            cost_usd=ctx.cost_usd - cost_before,
        )

    async def _fix_passes(
        self, ctx: ExecutionContext, base_sha: str, report: NewCodeReport, rules: RuleSelection
    ) -> _FixPasses:
        """Give the agent what *report* found, pass by pass, until nothing is left or a pass cannot run."""
        passes = _FixPasses(report, most_findings=len(report.findings))
        limit = ctx.config.external_reviews.sonarcloud.local_precheck_attempts
        while passes.report.needs_fix and passes.attempts < limit:
            if ctx.is_budget_exceeded or ctx.resource_remaining_fraction < BUDGET_STOP_RETRY_THRESHOLD:
                log.warning("step.check_new_code.budget_stop", step=self.name, attempt=passes.attempts)
                break
            if not await self._guarded_pass(ctx, base_sha, rules, passes):
                break
        return passes

    async def _guarded_pass(
        self, ctx: ExecutionContext, base_sha: str, rules: RuleSelection, passes: _FixPasses
    ) -> bool:
        """Run one pass, discarding edits that cannot be verified when asked to; ``False`` ends the loop."""
        before = ""
        # Files already there that no commit takes: a render may rewrite one, and the rollback must put it back.
        kept: frozenset[str] = frozenset()
        if self.discards_failed_pass:
            listed = await _untracked_agent_files(Path(ctx.working_dir))
            kept = listed or frozenset()
            before = "" if listed is None else await _checked_content(ctx, kept)
            if not before:
                passes.note = "; no fix pass, the worktree could not be snapshotted"
                return False
        passes.attempts += 1
        try:
            rechecked, failure = await self._fix_pass(ctx, base_sha, passes.report, rules, attempt=passes.attempts)
        except (asyncio.CancelledError, SandboxUnavailableError):
            # The engine's step timeout commits whatever the worktree holds, so discard before it does.
            if before:
                await _discard_edits(ctx, before, kept)
            raise
        if rechecked is None:
            if before:
                passes.unverified = not await _discard_edits(ctx, before, kept)
                outcome = "left UNVERIFIED in the worktree" if passes.unverified else "discarded"
                passes.note = f"; {failure}, its edits {outcome}"
            return False
        passes.report = rechecked
        passes.most_findings = max(passes.most_findings, len(rechecked.findings))
        self._log_report(ctx, rechecked, attempt=passes.attempts)
        return True

    async def _fix_pass(
        self,
        ctx: ExecutionContext,
        base_sha: str,
        report: NewCodeReport,
        rules: RuleSelection,
        *,
        attempt: int,
    ) -> tuple[NewCodeReport | None, str]:
        """One agent pass and its recheck: the new report, or ``None`` and why there is none."""
        if not await self._dispatch_fix(ctx, report, base_sha, attempt=attempt):
            return None, "fix pass failed"
        rechecked = await recheck_rules(Path(ctx.working_dir), base_sha, report, rules)
        if rechecked is None:
            log.warning("step.check_new_code.recheck_failed", step=self.name, attempt=attempt)
            return None, "recheck failed"
        return rechecked, ""

    async def _dispatch_fix(self, ctx: ExecutionContext, report: NewCodeReport, base_sha: str, *, attempt: int) -> bool:
        """Run one fix pass on *report*; ``False`` when the agent call failed."""
        try:
            result = await dispatch_prompt(
                self,
                build_fix_prompt(report, base_sha, ctx.config.test_cmd),
                model=ctx.resolved_model or ctx.config.agent.model,
                fallback_model=ctx.get_cli_fallback_model(),
                task_type=ctx.routing_task_type("develop"),
                cwd=ctx.working_dir,
                max_budget_usd=ctx.config.agent.max_budget - ctx.cost_usd,
                ctx=ctx,
                timeout=ctx.config.validation.fix_timeout,
            )
            ctx.add_usage(result)
        except SandboxUnavailableError:
            raise  # an agent that may not start (agent.sandbox) is the operator's to fix, not a shortfall
        except Exception as exc:  # noqa: BLE001 (a timeout or adapter error must not block the push either)
            # A shortfall never blocks the push: the post-CI steps still see what SonarCloud reports.
            log.warning(
                "step.check_new_code.fix_failed",
                step=self.name,
                attempt=attempt,
                error=str(exc)[:300],
                exc_info=True,
            )
            return False
        return True

    def _log_report(self, ctx: ExecutionContext, report: NewCodeReport, *, attempt: int) -> None:
        coverage = report.coverage
        fields: dict[str, object] = {}
        if coverage is not None:
            fields = {
                "coverage_state": str(coverage.state),
                "share": str(coverage.share) if coverage.share is not None else None,
                "covered": coverage.covered,
                "total": coverage.total,
                "threshold": str(coverage.threshold),
            }
        log.info(
            "step.check_new_code.report",
            step=self.name,
            issue=ctx.issue_number,
            attempt=attempt,
            rule_findings=len(report.findings),
            rules=sorted({f.rule for f in report.findings}),
            **fields,
        )

    async def can_skip(self, ctx: ExecutionContext) -> bool:
        if self.name in ctx.completed_steps:
            return True
        return not _rule_selection(ctx).any


class CheckNewCodeRulesStep(CheckNewCodeStep):
    """Re-run the local rules on the change as ``check_new_code`` left it, before commit.

    Coverage is not measured again: that step ran no test, so the report
    predates its edits. The agent gets up to ``local_precheck_attempts``
    passes, and its edits stay uncommitted for ``commit``.
    """

    name = "check_new_code_rules"
    measures_coverage = False
    discards_failed_pass = True


def _rule_selection(ctx: ExecutionContext) -> RuleSelection:
    ext = ctx.config.external_reviews
    validation = ctx.config.validation
    return RuleSelection(
        sonar=ext.sonarcloud_configured and ext.sonarcloud.local_precheck,
        prose=ProseLimits.from_config(validation) if validation.prose_budget else None,
    )


def _summary(first: NewCodeReport, last: NewCodeReport, attempts: int, most_findings: int) -> str:
    if attempts == 0:
        return first.summary()
    parts = []
    if first.coverage is not None:
        coverage = first.coverage.summary()
        if last.coverage_fixed:
            # The agent's tests postdate the report: say what was measured, not a figure for code it never saw.
            coverage += " before the fix, not re-measured after it"
        parts.append(coverage)
    if most_findings:
        # A coverage pass can add a finding of its own (a composite assert in a new test), and a later pass can fix
        # it before the last report: the first count and the last count alone would hide the pass spent on it.
        text = f"{len(first.findings)} local rule finding(s), {len(last.findings)} left"
        if most_findings > max(len(first.findings), len(last.findings)):
            text += f" ({most_findings} at the most between passes)"
        parts.append(text)
    else:
        parts.append("no rule findings")
    return "; ".join([*parts, f"{attempts} fix pass(es)"])
