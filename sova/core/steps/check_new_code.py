"""Step: check the new code the way SonarCloud's quality gate will, before the first push.

SonarCloud judges a pull request only after its CI passed, so a coverage gap
or a rule finding it raises costs another push and another CI run. This step
runs right after ``develop``, whose inner check loop just ran ``make check``
and so wrote a ``coverage.xml`` for exactly this worktree. It reports the
share of added lines that run covered (``sova.core.new_code_coverage``, no
extra test run) and the local SonarCloud rule findings on them
(``sova.core.local_sonar_rules``). When coverage is below
``external_reviews.sonarcloud.coverage_threshold`` or a rule fires, the agent
gets one prompt for both and leaves its edits uncommitted, so ``simplify``,
``self_review``, ``commit`` and ``validate`` handle them like the rest of the
change.

It runs right after ``develop`` rather than right before ``push``: ``simplify``
and ``self_review`` edit files without running ``make check`` again, so by
``push`` the report usually predates the code and says nothing about it. Those
edits can still add a rule finding (merged branches pushing a function over
the Cognitive Complexity limit, a nested ``with``), and the rules need no test
run, so ``check_new_code_rules`` (:class:`CheckNewCodeRulesStep`) runs them
again after ``self_review``, right before ``commit``.

Coverage is measured once: after the agent adds tests the report predates
them, and re-measuring would need another test run (``validate``'s
``make check`` is the one that measures them, before ``push``). A coverage gap
therefore gets one agent pass. The rules need no test run, so they are
re-checked from the recomputed diff after every pass, up to
``external_reviews.sonarcloud.local_precheck_attempts`` passes. Whatever
shortfall remains is logged and the pipeline goes on to push, never blocked
by it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path

from sova.core.agent_dispatch import dispatch_prompt
from sova.core.context import BUDGET_STOP_RETRY_THRESHOLD, ExecutionContext
from sova.core.local_sonar_rules import RuleFinding, check_file, format_findings
from sova.core.new_code_coverage import (
    CoverageState,
    NewCodeCoverage,
    added_lines,
    format_gaps,
    measure,
    merge_base,
    renamed_paths,
)
from sova.core.steps._commit_fold import _resolve_base_ref
from sova.core.steps.base import BaseStep, StepResult
from sova.utils.files import read_text_or_none
from sova.utils.logging import get_logger
from sova.utils.shell import run

log = get_logger(component="step.check_new_code")


@dataclass(frozen=True)
class NewCodeReport:
    """One pass of the check: the coverage result and the rule findings on added lines."""

    # None for the rules-only pass after self_review, which measures no coverage.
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
        rules = f"{len(self.findings)} local SonarCloud rule finding(s)" if self.findings else "no rule findings"
        return f"{self.coverage.summary()}; {rules}" if self.coverage is not None else rules


def _python_changes(added: dict[str, set[int]]) -> list[tuple[str, set[int]]]:
    """The Python files the change adds lines to, with their added lines, in path order."""
    return [(path, lines) for path, lines in sorted(added.items()) if path.endswith(".py") and lines]


async def rule_findings(cwd: Path, base_sha: str, added: dict[str, set[int]]) -> list[RuleFinding]:
    """Run the local rules on every Python file the change adds lines to, against its merge-base version.

    A renamed or moved file is compared with the base version at its old path,
    so a function already over a limit there is not reported as new.
    """
    findings: list[RuleFinding] = []
    renames: dict[str, str] | None = None
    for path, lines in _python_changes(added):
        text = read_text_or_none(cwd / path)
        if text is None:
            continue
        base = await run("git", "show", f"{base_sha}:{path}", cwd=cwd)
        if not base.success:
            if renames is None:
                renames = await renamed_paths(cwd, base_sha)
            if path in renames:
                base = await run("git", "show", f"{base_sha}:{renames[path]}", cwd=cwd)
        findings.extend(check_file(path, text, lines, base.stdout if base.success else None))
    return findings


async def inspect_new_code(
    cwd: Path,
    base_sha: str,
    threshold: Decimal,
    *,
    expected_stamp: str = "",
    provenance_unknown: bool = False,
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
    return NewCodeReport(measured, await rule_findings(cwd, base_sha, added))


async def recheck_rules(cwd: Path, base_sha: str, previous: NewCodeReport) -> NewCodeReport | None:
    """The report after an agent pass given *previous*: its rules re-run on the diff as it stands now.

    The coverage result is carried over, marked fixed when that pass was given
    the gap. ``None`` when git cannot list the added lines.
    """
    added = await added_lines(cwd, base_sha)
    if added is None:
        return None
    findings = await rule_findings(cwd, base_sha, added)
    return NewCodeReport(previous.coverage, findings, coverage_fixed=previous.coverage_fixed or previous.coverage_gap)


def build_fix_prompt(report: NewCodeReport) -> str:
    """The agent prompt for one pass: the coverage gaps and the rule findings, whichever apply."""
    sections = [
        "Before this change is pushed, SOVA checked it the way SonarCloud's quality gate will after CI. "
        "Fix what it found below."
    ]
    if report.coverage_gap and report.coverage is not None:
        sections.append(
            "## New-code coverage\n\n"
            f"The change's added lines are {report.coverage.share}% covered; the gate requires "
            f"{report.coverage.threshold}%. Add or extend tests so these added lines run:\n\n"
            f"{format_gaps(report.coverage)}\n\n"
            "Run only the test files you add or change (for example `pytest tests/test_x.py`), "
            "never the whole suite. Test behaviour, not lines: do not add a test that only executes code."
        )
    if report.findings:
        sections.append(
            "## SonarCloud rules\n\n"
            f"These findings are on lines this change added:\n\n{format_findings(report.findings)}\n\n"
            "For a `# noqa:` comment, keep the parenthesised reason the project requires but rephrase it "
            "without a comma. For Cognitive Complexity, extract helpers rather than suppressing it."
        )
    sections.append(
        "Leave your edits uncommitted (do not run git commit): the pipeline commits them with the rest of the "
        "change. Do not change behaviour to raise coverage, and do not delete, skip or weaken a test."
    )
    return "\n\n".join(sections)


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
    # False for the rules-only pass after self_review: the report predates simplify's and self_review's edits.
    measures_coverage = True

    async def execute(self, ctx: ExecutionContext) -> StepResult:
        cwd = Path(ctx.working_dir)
        sonar = ctx.config.external_reviews.sonarcloud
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
            coverage=self.measures_coverage,
        )
        first = report
        most_findings = len(report.findings)
        self._log_report(ctx, report, attempt=0)
        attempts = 0
        while report.needs_fix and attempts < sonar.local_precheck_attempts:
            if ctx.is_budget_exceeded or ctx.resource_remaining_fraction < BUDGET_STOP_RETRY_THRESHOLD:
                log.warning("step.check_new_code.budget_stop", step=self.name, attempt=attempts)
                break
            attempts += 1
            try:
                result = await dispatch_prompt(
                    self,
                    build_fix_prompt(report),
                    model=ctx.resolved_model or ctx.config.agent.model,
                    fallback_model=ctx.get_cli_fallback_model(),
                    task_type=ctx.routing_task_type("develop"),
                    cwd=ctx.working_dir,
                    max_budget_usd=ctx.config.agent.max_budget - ctx.cost_usd,
                    ctx=ctx,
                    timeout=ctx.config.validation.fix_timeout,
                )
                ctx.add_usage(result)
            except Exception as exc:  # noqa: BLE001 (a timeout or adapter error must not block the push either)
                # A shortfall never blocks the push: the post-CI steps still see what SonarCloud reports.
                log.warning(
                    "step.check_new_code.fix_failed",
                    step=self.name,
                    attempt=attempts,
                    error=str(exc)[:300],
                    exc_info=True,
                )
                break
            rechecked = await recheck_rules(cwd, base_sha, report)
            if rechecked is None:
                log.warning("step.check_new_code.recheck_failed", step=self.name, attempt=attempts)
                break
            report = rechecked
            most_findings = max(most_findings, len(report.findings))
            self._log_report(ctx, report, attempt=attempts)

        if report.needs_fix:
            log.warning(
                "step.check_new_code.shortfall_left",
                step=self.name,
                attempts=attempts,
                coverage_gap=report.coverage_gap,
                share=str(report.coverage.share) if report.coverage is not None else None,
                rules=sorted({f.rule for f in report.findings}),
            )
        return StepResult(
            success=True,
            summary=_summary(first, report, attempts, most_findings),
            cost_usd=ctx.cost_usd - cost_before,
        )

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
        ext = ctx.config.external_reviews
        return not (ext.sonarcloud_configured and ext.sonarcloud.local_precheck)


class CheckNewCodeRulesStep(CheckNewCodeStep):
    """Re-run the local SonarCloud rules on the change as ``simplify`` and ``self_review`` left it, before commit.

    Coverage is not measured again: those steps ran no test, so the report
    predates their edits. The agent gets up to ``local_precheck_attempts``
    passes, and its edits stay uncommitted for ``commit``.
    """

    name = "check_new_code_rules"
    measures_coverage = False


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
        text = f"{len(first.findings)} local SonarCloud rule finding(s), {len(last.findings)} left"
        if most_findings > max(len(first.findings), len(last.findings)):
            text += f" ({most_findings} at the most between passes)"
        parts.append(text)
    else:
        parts.append("no rule findings")
    return "; ".join([*parts, f"{attempts} fix pass(es)"])
