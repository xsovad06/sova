"""Step 12: Address external findings. Fetch and fix issues from external review tools."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from decimal import Decimal
from typing import TYPE_CHECKING, Any, TypedDict

from sova.core.context import ExecutionContext
from sova.core.steps.base import BaseStep, GateCheckResult, StepResult, trigger_coderabbit_review
from sova.core.steps.commit_convention import format_type_scope, resolve_default_scope, resolve_default_type
from sova.git.artifact_exclusions import EXCLUDED_PATHSPECS, IGNORABLE_UNTRACKED_RE
from sova.git.branch import base_refs
from sova.git.untracked_collisions import untracked_note_excludes
from sova.utils.logging import get_logger
from sova.utils.shell import run

if TYPE_CHECKING:
    from sova.adapters.external_reviews import ExternalFinding


class ExternalFindingDict(TypedDict):
    """Schema for serialized external findings passed through handoffs."""

    source: str
    severity: str
    file_path: str
    tool_id: str
    message: str


log = get_logger(component="step.address_external_findings")


def _findings_commit_message(ctx: ExecutionContext) -> str:
    """Build the success-path commit subject from the project's own commit convention."""
    commit_type = resolve_default_type(ctx.config.commit.types, preferred="fix")
    scope = resolve_default_scope(ctx.config.commit.scopes)
    return f"{format_type_scope(commit_type, scope)}: address external review findings"


def _preserve_commit_message(ctx: ExecutionContext) -> str:
    """Build the failure-path commit subject.

    Distinct from :func:`_findings_commit_message`: a reader of ``git log``
    (human or bot) must be able to tell, from the subject line alone, that
    the dispatch that produced this commit failed and never confirmed every
    finding was addressed, rather than reading the same confident "address
    external review findings" subject on both an actually-complete fix and a
    partial one.
    """
    commit_type = resolve_default_type(ctx.config.commit.types, preferred="fix")
    scope = resolve_default_scope(ctx.config.commit.scopes)
    return f"{format_type_scope(commit_type, scope)}: preserve partial external review fixes after agent failure"


@dataclass(frozen=True)
class _UncommittedChangesCheck:
    """Outcome of checking whether the worktree holds uncommitted edits.

    ``checked=False`` means at least one of the underlying git queries itself
    failed (e.g. index.lock contention), so whether edits exist is genuinely
    unknown. Callers must never treat that the same as ``has_changes=False``:
    a helper that swallows a query failure into the "clean" answer silently
    drops real work it never actually looked at.
    """

    checked: bool
    has_changes: bool = False


class _DispatchFailedButPreserved(RuntimeError):
    """A dispatch failure whose preserved edits were pushed to the PR branch.

    Raised by :meth:`AddressExternalFindingsStep._apply_fixes` instead of the
    bare dispatch error when preservation got the agent's pre-failure edits
    onto the remote: ``execute()`` uses this to let the pipeline continue
    (``monitor_ci``/``handoff_to_reviewer`` still need to run against the
    commit that was just pushed) rather than ending the run on a PR whose new
    head nothing is watching.
    """

    def __init__(self, original: BaseException) -> None:
        super().__init__(str(original))
        self.original = original


BATCHED_SUMMARY = "External findings left for the fixes after CI, to share their push"


@dataclass
class ExternalPass:
    """One run of the external findings fix: its StepResult, and what reached the PR branch.

    ``pushed`` and ``changed`` come from the commit and push themselves, never
    from a moved local HEAD: a local commit whose push failed moves HEAD too.
    ``partial`` marks an agent failure whose edits were preserved and pushed.
    """

    result: StepResult
    pushed: bool = False
    changed: bool = False
    partial: bool = False


@dataclass
class ExternalWork:
    """What the external review tools reported on the PR: findings, CodeRabbit thread ids, a coverage-gap prompt."""

    findings: list[ExternalFinding] = field(default_factory=list)
    thread_ids: list[str] = field(default_factory=list)
    coverage_prompt: str = ""


def batches_into_sonarcloud(ctx: ExecutionContext) -> bool:
    """Whether the external findings wait for the fixes after CI, so they share a push with them.

    monitor_ci folds them into its fixes of a red head (leaving their threads open), and
    address_sonarcloud_findings (which runs on every head that passed) into
    its SonarCloud fix, or fixes them alone when SonarCloud found nothing.
    Only when SonarCloud is set up (else that step skips itself) and this run's
    pipeline has both steps, address_external_findings first: the address-review
    pipeline has no address_external_findings (address_review handles the review
    threads there), and a custom pipeline without the later step keeps the
    per-step behaviour. Nor when CI fixing is off (``ci.max_fix_attempts`` 0):
    monitor_ci then stops on a red head before it collects anything, and the
    run never reaches a green head for address_sonarcloud_findings.
    """
    ext = ctx.config.external_reviews
    if not (ext.batch_fixes and ext.sonarcloud_configured) or ctx.config.ci.max_fix_attempts == 0:
        return False
    names = ctx.pipeline_step_names
    first, last = AddressExternalFindingsStep.name, "address_sonarcloud_findings"
    return first in names and last in names and names.index(first) < names.index(last)


def record_found(ctx: ExecutionContext, work: ExternalWork) -> None:
    """Add *work*'s findings to ``ctx.addressed_external_findings``, skipping ones already recorded.

    Recorded before the fix is applied, so the handoff records what was found
    whether or not the fix succeeds.
    """
    found = [
        ExternalFindingDict(
            source=f.source, severity=f.severity, file_path=f.file_path, tool_id=f.tool_id, message=f.message
        )
        for f in work.findings
    ]
    if work.coverage_prompt:
        found.append(
            ExternalFindingDict(
                source="sonarcloud",
                severity="coverage",
                file_path="project-wide",
                tool_id="",
                message="Coverage gap remediation applied",
            )
        )
    existing = list(ctx.addressed_external_findings)
    ctx.addressed_external_findings = existing + [f for f in found if f not in existing]


async def collect_external(
    ctx: ExecutionContext, *, sonar_issues: bool = True, sonar_coverage: bool = True
) -> ExternalWork:
    """Fetch the PR's external findings: SonarCloud issues and coverage gap, and CodeRabbit's open threads.

    *sonar_issues* is False for address_sonarcloud_findings, which reads SonarCloud's issues itself and filters
    out the ones already handed over; *sonar_coverage* is False for monitor_ci, whose head SonarCloud has not
    analysed (it reports only on a green head).
    """
    from sova.adapters.external_reviews import (
        _fetch_coderabbit_threads,
        fetch_sonarcloud_coverage_issues,
        fetch_sonarcloud_issues,
        format_coverage_findings_for_prompt,
    )

    ext = ctx.config.external_reviews
    work = ExternalWork()

    tasks: list[tuple[str, Any]] = []
    if ext.sonarcloud_configured:
        pk = ext.sonarcloud.project_key
        if sonar_issues:
            tasks.append(("sonar_issues", fetch_sonarcloud_issues(pk, ctx.pr_number)))
        if sonar_coverage:
            required = ext.sonarcloud.coverage_threshold
            tasks.append(("sonar_coverage", fetch_sonarcloud_coverage_issues(pk, ctx.pr_number, required_pct=required)))
    if "coderabbit" in ext.tools:
        coro = _fetch_coderabbit_threads(ctx.repo, ctx.pr_number, github_user=ctx.config.github_user)
        tasks.append(("coderabbit", coro))

    results = await asyncio.gather(*(t[1] for t in tasks)) if tasks else []
    result_map = {tasks[i][0]: results[i] for i in range(len(tasks))}

    if "sonar_issues" in result_map:
        # None is a failed fetch; address_sonarcloud_findings reads it again after CI.
        work.findings.extend(result_map["sonar_issues"] or [])
    if "sonar_coverage" in result_map:
        report = result_map["sonar_coverage"]
        if report and (report.coverage_pct < report.required_pct or report.findings):
            work.coverage_prompt = format_coverage_findings_for_prompt(report)
    if "coderabbit" in result_map:
        cr_result = result_map["coderabbit"]
        work.findings.extend(cr_result.findings)
        work.thread_ids = list(cr_result.thread_ids)
    return work


@dataclass
class ExternalBatch(ExternalWork):
    """External findings a later step fixes with its own in one push, less the ones the prompt guard withheld."""

    withheld: int = 0

    @property
    def has_work(self) -> bool:
        return bool(self.findings or self.coverage_prompt)


async def collect_batch(ctx: ExecutionContext, *, sonar_coverage: bool, step: str) -> ExternalBatch:
    """Collect the external findings on the PR now, for *step* to fix together with its own in one push.

    SonarCloud's issues are left out: address_sonarcloud_findings reads them
    itself. Nothing is carried from an earlier head or lost by a resume that
    skipped address_external_findings: what the agent gets is what the tools
    report now. The findings are recorded on ctx as found; one the prompt guard
    withholds stays out of the batch, and its thread stays open for a person.
    """
    from sova.adapters.external_reviews import withheld_findings

    work = await collect_external(ctx, sonar_issues=False, sonar_coverage=sonar_coverage)
    if work.findings or work.coverage_prompt:
        record_found(ctx, work)
    withheld = withheld_findings(work.findings, security=ctx.config.security)
    withheld_ids = {f.tool_id for f in withheld if f.tool_id}
    if withheld:
        log.warning(
            "step.address_external_findings.batch_findings_withheld",
            step=step,
            pr=ctx.pr_number,
            count=len(withheld),
            tool_ids=sorted(withheld_ids),
        )
    withheld_objects = {id(f) for f in withheld}
    return ExternalBatch(
        findings=[f for f in work.findings if id(f) not in withheld_objects],
        thread_ids=[t for t in work.thread_ids if t not in withheld_ids],
        coverage_prompt=work.coverage_prompt,
        withheld=len(withheld),
    )


async def threads_touched(ctx: ExecutionContext, batch: ExternalWork, since_sha: str) -> list[str]:
    """The batch's thread ids whose finding's file the commits after *since_sha* changed.

    address_sonarcloud_findings' combined pass, whose prompt also held
    SonarCloud's findings, resolves only these: a fix that never touched a
    thread's file proves nothing about it, so that thread stays open for the
    next cycle. (monitor_ci resolves none at all: its fix is led by the CI
    failure, so even a touched file says nothing about a review finding.)
    """
    if not (batch.thread_ids and since_sha):
        return []
    result = await run("git", "diff", "--name-only", "-z", since_sha, "HEAD", cwd=ctx.working_dir)
    if not result.success:
        log.warning("step.address_external_findings.touched_files_unread", pr=ctx.pr_number, stderr=result.stderr[:300])
        return []
    touched = set(filter(None, result.stdout.split("\0")))
    paths = {f.tool_id: f.file_path for f in batch.findings if f.tool_id}
    return [t for t in batch.thread_ids if paths.get(t) in touched]


async def resolve_addressed_threads(
    ctx: ExecutionContext, thread_ids: list[str], *, pushed: bool, changed: bool, step: str
) -> None:
    """Resolve the CodeRabbit threads a pushed fix addressed, then ask CodeRabbit to re-review.

    Gated on actual evidence of edits that reached the PR branch, not
    billing: an agent run can be billed while producing zero file changes,
    and a local commit whose push failed never reaches the PR CodeRabbit
    is reviewing. Neither must resolve threads for a fix reviewers can't see.
    """
    from sova.adapters.external_reviews import resolve_coderabbit_threads

    if not thread_ids:
        return
    if not (pushed and changed):
        reason = "no_changes_detected" if not changed else "push_failed"
        log.info("step.address_external_findings.threads_not_resolved", step=step, reason=reason)
        return
    try:
        resolved_count = await resolve_coderabbit_threads(thread_ids, github_user=ctx.config.github_user)
    except RuntimeError:
        log.warning("step.address_external_findings.resolve_failed", step=step, exc_info=True)
        return
    log.info(
        "step.address_external_findings.threads_resolved", step=step, count=resolved_count, requested=len(thread_ids)
    )
    # Resolving threads does not dismiss CodeRabbit's CHANGES_REQUESTED review: only its re-review of the
    # pushed head does, and the PR waits in awaiting_bot_rereview until then. Asked for once per step
    # run (CodeRabbit allows one manual review an hour). A failed mutation is logged and not
    # counted, so a run that resolved no thread has nothing to ask a re-review for.
    if resolved_count:
        await trigger_coderabbit_review(ctx, ctx.pr_number, step=step)


def _withhold(
    ctx: ExecutionContext, findings: list[ExternalFinding], thread_ids: list[str]
) -> tuple[list[ExternalFinding], list[str]]:
    """The findings the prompt guard withholds, and the CodeRabbit thread ids left once theirs are dropped.

    A withheld finding's thread stays open for a person, so it is never resolved as addressed.
    """
    from sova.adapters.external_reviews import withheld_findings

    withheld = withheld_findings(findings, security=ctx.config.security)
    if not withheld:
        return withheld, thread_ids
    withheld_ids = {f.tool_id for f in withheld if f.tool_id}
    log.warning(
        "step.address_external_findings.findings_withheld",
        pr=ctx.pr_number,
        count=len(withheld),
        tool_ids=sorted(withheld_ids),
    )
    return withheld, [t for t in thread_ids if t not in withheld_ids]


def _fix_prompt(ctx: ExecutionContext, findings: list[ExternalFinding], coverage_prompt: str) -> str:
    """The agent prompt for the findings, followed by the coverage gap remediation when there is one."""
    from sova.adapters.external_reviews import format_findings_for_prompt

    prompt = format_findings_for_prompt(findings, security=ctx.config.security)
    if not coverage_prompt:
        return prompt
    return f"{prompt}\n\n---\n\n{coverage_prompt}" if prompt else coverage_prompt


class AddressExternalFindingsStep(BaseStep):
    name = "address_external_findings"
    max_retries = 0
    requires_tools = True
    agent_outside_sandbox = True  # the agent commits

    async def execute(self, ctx: ExecutionContext) -> StepResult:
        if ctx.pr_number is None:
            return StepResult(success=False, summary="No PR to address", error="pr_number is None")
        if batches_into_sonarcloud(ctx):
            # Collected and fixed by monitor_ci (a red head) or address_sonarcloud_findings (a green one) on the
            # head they see, in the same push as their own fix. Nothing is recorded here, so a resumed run (which
            # skips this step) loses nothing: the later steps collect the findings themselves.
            log.info("step.address_external_findings.batched", pr=ctx.pr_number)
            return StepResult(success=True, summary=BATCHED_SUMMARY)
        return await self._address_external(ctx)

    async def _address_external(self, ctx: ExecutionContext, *, include_sonar_issues: bool = True) -> StepResult:
        """Collect the external findings, fix them, commit and push: this step's own behaviour without batching."""
        return (await self._external_pass(ctx, include_sonar_issues=include_sonar_issues)).result

    async def _external_pass(self, ctx: ExecutionContext, *, include_sonar_issues: bool = True) -> ExternalPass:
        """:meth:`_address_external`, plus whether its fix was pushed, for a caller that acts on the push."""
        work = await collect_external(ctx, sonar_issues=include_sonar_issues)
        all_findings = work.findings
        coderabbit_thread_ids = work.thread_ids
        coverage_prompt = work.coverage_prompt

        if not all_findings and not coverage_prompt:
            log.info("step.address_external_findings.none_found", pr=ctx.pr_number)
            return ExternalPass(StepResult(success=True, summary="No external findings to address"))

        log.info(
            "step.address_external_findings.found",
            count=len(all_findings),
            has_coverage_gap=bool(coverage_prompt),
            sources=list({f.source for f in all_findings}),
        )

        # Capture findings on ctx BEFORE applying fixes so the handoff
        # records what was *found*, regardless of whether fixes succeed.
        record_found(ctx, work)

        # A finding whose own text would trip the prompt guard is replaced by a placeholder in the prompt, so
        # the agent never sees it: its thread stays open for a person, and with nothing else to do no agent runs.
        withheld, coderabbit_thread_ids = _withhold(ctx, all_findings, coderabbit_thread_ids)
        withheld_note = f" ({len(withheld)} withheld by the prompt guard, left open)" if withheld else ""
        if len(withheld) == len(all_findings) and not coverage_prompt:
            return ExternalPass(StepResult(success=True, summary=f"No external findings to address{withheld_note}"))

        prompt = _fix_prompt(ctx, all_findings, coverage_prompt)

        # Captured so a dispatch failure can still bill the StepResult it
        # returns: agent_dispatch._run_agent_process() calls ctx.add_usage()
        # for a failed turn's reported cost before raising, so the spend is
        # already on ctx.cost_usd by the time either except branch below
        # runs. Without this delta, the failed StepResult.cost_usd (what
        # StepExecution.cost_usd, surfaced on the run-detail dashboard,
        # records) would read 0 for a run that spent real money.
        cost_before = ctx.cost_usd
        try:
            _, has_changes, new_commits, pushed = await self._apply_fixes(ctx, prompt)
        except _DispatchFailedButPreserved as exc:
            # The agent's pre-failure edits made it to the remote PR branch,
            # so the pipeline must keep going: monitor_ci needs to watch the
            # commit that was just pushed, and handoff_to_reviewer still needs
            # to spawn the Reviewer against it. Ending the run here (as a bare
            # dispatch failure would) strands the PR on a brand-new,
            # unreviewed head with nothing watching it. CodeRabbit threads are
            # still never resolved on this path: a dispatch that failed never
            # confirmed it addressed every finding.
            log.error(
                "step.address_external_findings.dispatch_failed_partial_preserved",
                error=str(exc.original),
            )
            partial = StepResult(
                success=True,
                summary=(
                    "Partially addressed external findings before a dispatch failure "
                    f"(edits preserved and pushed): {exc.original}"
                ),
                cost_usd=ctx.cost_usd - cost_before,
            )
            return ExternalPass(partial, pushed=True, changed=True, partial=True)
        except RuntimeError as exc:
            log.error("step.address_external_findings.dispatch_failed", error=str(exc))
            failed = StepResult(
                success=False,
                summary=f"Failed to address external findings: {exc}",
                error=str(exc),
                cost_usd=ctx.cost_usd - cost_before,
            )
            return ExternalPass(failed)

        await resolve_addressed_threads(
            ctx, coderabbit_thread_ids, pushed=pushed, changed=has_changes or new_commits, step=self.name
        )

        parts: list[str] = []
        if len(all_findings) > len(withheld):
            parts.append(f"{len(all_findings) - len(withheld)} external finding(s)")
        if coverage_prompt:
            parts.append("coverage gap remediation")
        summary = f"Addressed {' + '.join(parts)}" if parts else "Addressed external findings"
        summary += withheld_note

        result = StepResult(
            success=True,
            summary=summary,
            # ctx.cost_usd - cost_before, not _apply_fixes()'s own returned
            # cost: a fallback chain can bill a failed earlier attempt via
            # agent_dispatch's failure-path ctx.add_usage() before the
            # eventual success, and that spend must land in this
            # StepResult/StepExecution the same way the two failure branches
            # above already account for it, not only in the run-wide total.
            cost_usd=ctx.cost_usd - cost_before,
        )
        return ExternalPass(result, pushed=pushed, changed=has_changes or new_commits)

    async def _check_uncommitted_changes(self, ctx: ExecutionContext) -> _UncommittedChangesCheck:
        """Check whether the worktree holds edits that are not yet committed.

        Covers all three shapes an agent's work can take: unstaged edits to
        tracked files, already-staged edits, and brand-new untracked files.
        The untracked check is not redundant: an agent that only creates files
        (a new test module, for instance) moves neither ``git diff`` nor
        ``git diff --cached``, so omitting it reads real work as "no changes"
        and discards it. Mirrored agent infrastructure (``.claude/``,
        ``.sova/``, a runtime's own skills mirror) is excluded from both the
        diff pathspecs and the untracked-file scan: none of it is the agent's
        own work, so churn there must never be read as "uncommitted changes"
        (issue #1090's failure mode, reopened here without the exclusion).
        Agent note names (``.agent-*``) are excluded from the untracked scan only.

        Returns ``checked=False`` when any of the three underlying git
        queries itself fails, so a caller never mistakes "could not verify"
        for "verified clean".
        """
        diff_result = await run("git", "diff", "--stat", "HEAD", "--", ".", *EXCLUDED_PATHSPECS, cwd=ctx.working_dir)
        staged = await run("git", "diff", "--cached", "--stat", "--", ".", *EXCLUDED_PATHSPECS, cwd=ctx.working_dir)
        # --untracked-files=all forces one line per untracked file rather than
        # collapsing a wholly-untracked directory (e.g. a fresh `.agents/skills/`
        # mirror in a project that doesn't track it) into a single parent-level
        # line that IGNORABLE_UNTRACKED_RE's per-directory prefixes can't match.
        status = await run("git", "status", "--porcelain", "--untracked-files=all", cwd=ctx.working_dir)

        if not (diff_result.success and staged.success and status.success):
            failed = [
                name
                for name, result in (
                    ("git diff --stat HEAD", diff_result),
                    ("git diff --cached --stat", staged),
                    ("git status --porcelain", status),
                )
                if not result.success
            ]
            log.warning("step.address_external_findings.status_check_failed", failed_commands=failed)
            return _UncommittedChangesCheck(checked=False, has_changes=True)

        untracked = any(
            line.startswith("??") and not IGNORABLE_UNTRACKED_RE.search(line[3:].strip())
            for line in status.stdout.splitlines()
        )
        has_changes = bool(diff_result.stdout.strip() or staged.stdout.strip() or untracked)
        return _UncommittedChangesCheck(checked=True, has_changes=has_changes)

    async def _detect_changes(self, ctx: ExecutionContext, prev_count: int) -> tuple[bool, bool]:
        """Detect if LLM produced changes and new commits.

        Returns (has_changes, new_commits) tuple. An unverifiable uncommitted-
        changes check (``checked=False``) is treated as ``has_changes=True``:
        failure must not look like success, and a silent "no changes" answer
        here is indistinguishable from the agent genuinely doing nothing.
        """
        check = await self._check_uncommitted_changes(ctx)
        if not check.checked:
            log.warning(
                "step.address_external_findings.detect_changes_unverifiable",
                reason="uncommitted-changes check failed; treating the worktree as unverified",
            )
        has_changes = check.has_changes

        base = await base_refs(ctx.working_dir, ctx.base_branch)
        post_log = await run("git", "log", "--oneline", "HEAD", "--not", *base, cwd=ctx.working_dir)
        post_count = len(post_log.stdout.strip().splitlines()) if post_log.success and post_log.stdout.strip() else 0
        new_commits = post_count > prev_count

        return has_changes, new_commits

    async def _apply_fixes(self, ctx: ExecutionContext, prompt: str) -> tuple[Decimal, bool, bool, bool]:
        """Invoke the agent to fix external findings, commit, and push.

        Returns ``(cost, has_changes, new_commits, pushed)`` so the caller can
        gate outward-facing side effects (resolving external review threads)
        on actual evidence of edits that reached the PR branch, rather than on
        whether the call was billed or merely committed locally: a push that
        fails must not resolve threads for a fix the PR's reviewers can't see.

        If the dispatch itself fails, any edits the agent made before the
        failure are still committed and pushed (never discarded). When that
        push actually succeeds, raises :class:`_DispatchFailedButPreserved`
        instead of the bare dispatch error, so the caller can let the
        pipeline continue against the commit that just reached the PR branch.
        Otherwise re-raises the original ``RuntimeError`` so the caller
        reports a plain dispatch failure.
        """
        from sova.core.agent_dispatch import dispatch_prompt

        # Captured before dispatch: the agent runtime commits directly to the
        # worktree, so "previous" commit count must be read before it runs,
        # not after (text-only invoke() could never move HEAD, so this ordering
        # did not matter under the prior implementation).
        base = await base_refs(ctx.working_dir, ctx.base_branch)
        log_result = await run("git", "log", "--oneline", "HEAD", "--not", *base, cwd=ctx.working_dir)
        prev_commits = log_result.stdout.strip() if log_result.success else ""
        prev_count = len(prev_commits.splitlines()) if prev_commits else 0

        try:
            result = await dispatch_prompt(
                self,
                prompt,
                model=ctx.resolved_model or ctx.config.agent.model,
                fallback_model=ctx.get_cli_fallback_model(),
                # Reuses "address_review" rather than a key of its own: both
                # steps address reviewer findings against an open PR, and a
                # second key would split one routing decision across two
                # config entries (same reasoning as develop.py's "extraction"
                # tag).
                task_type=ctx.routing_task_type("address_review"),
                cwd=ctx.working_dir,
                max_budget_usd=ctx.config.agent.max_budget - ctx.cost_usd,
                ctx=ctx,
                timeout=ctx.config.agent.step_timeout,
            )
            ctx.add_usage(result)
        except RuntimeError as exc:
            log.warning("step.address_external_findings.llm_failed", exc_info=True)
            # Preservation is best effort and must never shadow the dispatch
            # error: _detect_changes() shells out, so a missing git binary or a
            # deleted cwd raises OSError, which is not a RuntimeError and would
            # otherwise escape past execute()'s handler and lose the real cause.
            persisted = False
            preserved_changes = preserved_commits = pushed = False
            try:
                preserved_changes, preserved_commits, pushed = await self._persist_changes(
                    ctx, prev_count, message=_preserve_commit_message(ctx)
                )
                persisted = True
            except Exception:  # noqa: BLE001 (best effort preservation; original error must win)
                log.warning("step.address_external_findings.edit_preservation_failed", exc_info=True)
            else:
                if preserved_changes or preserved_commits:
                    log.info(
                        "step.address_external_findings.edits_preserved",
                        uncommitted_edits=preserved_changes,
                        agent_commits=preserved_commits,
                        pushed=pushed,
                    )
                else:
                    log.info("step.address_external_findings.nothing_to_preserve")
            if persisted and pushed:
                raise _DispatchFailedButPreserved(exc) from exc
            raise

        has_changes, new_commits, pushed = await self._persist_changes(
            ctx, prev_count, message=_findings_commit_message(ctx)
        )

        return result.cost_usd, has_changes, new_commits, pushed

    async def _persist_changes(
        self, ctx: ExecutionContext, prev_count: int, *, message: str
    ) -> tuple[bool, bool, bool]:
        """Detect the agent's edits, commit any uncommitted ones under *message*, then push.

        Returns ``(has_changes, new_commits, pushed)``: the first two match
        :meth:`_detect_changes`'s tuple so the caller can gate outward-facing
        side effects (resolving external review threads) on it; ``pushed`` is
        ``True`` only when the push actually succeeded, so a caller deciding
        whether preserved work truly reached the PR branch (as opposed to a
        local-only commit a failed push left stranded) can tell the two apart.
        Pushes if the fallback commit above succeeded or the agent added
        commits of its own; the latter is a commit-count comparison, which
        cannot detect the agent amending, squashing, or rebasing its own
        history (HEAD moves without the count changing), a known gap rather
        than a guarantee.
        """
        from sova.git import operations as git_ops

        has_changes, new_commits = await self._detect_changes(ctx, prev_count)

        # Tracked separately from has_changes: a failed commit leaves the edits
        # in the worktree and HEAD where it was, so pushing on has_changes alone
        # would force-with-lease the remote back over whatever is already there
        # while publishing none of the work the push was meant to preserve.
        committed = False
        if has_changes:
            try:
                await git_ops.commit(
                    message,
                    # Excludes agent files (mirrored directories and an
                    # agent's own untracked notes): a bare `git add -A` would
                    # otherwise stage and commit them onto the PR branch.
                    files=[".", *EXCLUDED_PATHSPECS, *await untracked_note_excludes(ctx.working_dir)],
                    cwd=ctx.working_dir,
                    config=ctx.config,
                )
                committed = True
            except RuntimeError:
                log.warning("step.address_external_findings.commit_failed", exc_info=True)

        pushed = False
        if committed or new_commits:
            try:
                await git_ops.push(
                    ctx.branch_name,
                    force=True,
                    set_upstream=True,
                    cwd=ctx.working_dir,
                    github_user=ctx.config.github_user,
                    config=ctx.config,
                )
                pushed = True
            except RuntimeError:
                log.warning("step.address_external_findings.push_failed", exc_info=True)

        return has_changes, new_commits, pushed

    async def validate_output(self, ctx: ExecutionContext) -> GateCheckResult:
        ext = ctx.config.external_reviews
        if not ext.enabled or not ext.tools:
            return GateCheckResult(passed=True)
        # Same helper _detect_changes() uses, so the gate and the persistence
        # path cannot disagree about what counts as an uncommitted edit.
        check = await self._check_uncommitted_changes(ctx)
        if not check.checked:
            return GateCheckResult(passed=False, reason="Could not verify worktree state")
        base = await base_refs(ctx.working_dir, ctx.base_branch)
        log_result = await run("git", "log", "--oneline", "HEAD", "--not", *base, cwd=ctx.working_dir)
        has_commits = bool(log_result.success and log_result.stdout.strip())
        if check.has_changes:
            return GateCheckResult(passed=False, reason="Uncommitted changes after addressing findings")
        if not has_commits:
            return GateCheckResult(passed=False, reason="No commits ahead of base after addressing findings")
        return GateCheckResult(passed=True)

    async def can_skip(self, ctx: ExecutionContext) -> bool:
        if self.name in ctx.completed_steps:
            return True
        ext = ctx.config.external_reviews
        return not ext.enabled or not ext.tools
