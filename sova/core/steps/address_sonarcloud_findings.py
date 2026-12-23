"""Step: address SonarCloud findings once CI has passed.

SonarCloud analyses a pull request only after its CI passes, since its scan
reuses the coverage report CI produces. ``address_external_findings`` runs
before ``monitor_ci``, so on a PR whose first push is red it finds no
SonarCloud issues at all, and the issues SonarCloud raises once CI is fixed
reached no agent (PR #1526 shipped 15 of them that way).

This step runs after ``monitor_ci``. It waits for SonarCloud's check on the
head commit, fetches the PR's open SonarCloud issues, gives the agent the ones
no run on this PR has handed over already, pushes the fix, and watches CI
again. It skips itself unless SonarCloud is set up for the project
(``external_reviews.sonarcloud_configured``), and when SonarCloud never
reports on the head commit it proceeds without waiting out the full timeout.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

from sova.adapters.external_reviews import (
    _CHECK_NAMES,
    ExternalFinding,
    fetch_sonarcloud_issues,
    format_findings_for_prompt,
    withheld_findings,
)
from sova.core.context import ExecutionContext
from sova.core.steps.address_external_findings import (
    AddressExternalFindingsStep,
    ExternalBatch,
    ExternalFindingDict,
    _DispatchFailedButPreserved,
    batches_into_sonarcloud,
    collect_batch,
    resolve_addressed_threads,
    threads_touched,
)
from sova.core.steps.base import StepResult
from sova.core.steps.monitor_ci import MonitorCIStep
from sova.db.models import TaskRun
from sova.db.session import get_session
from sova.git.operations import CICheck, UnknownCommitError, get_ci_checks_for_sha, get_pr_head_sha
from sova.utils.logging import get_logger
from sova.utils.shell import run

log = get_logger(component="step.address_sonarcloud_findings")

SONARCLOUD_SOURCE = "sonarcloud"


class SonarAnalysis(StrEnum):
    """What SonarCloud's check on the head commit showed by the end of the wait."""

    PASSED = "passed"
    FAILED = "failed"
    # Every other check on the commit finished and no SonarCloud check appeared
    # within the grace period: the repository does not run SonarCloud, or did
    # not run it for this commit.
    ABSENT = "absent"
    # SonarCloud's check appeared but was still running at the timeout.
    TIMED_OUT = "timed_out"
    # The head commit could not be resolved or GitHub has no record of it.
    UNKNOWN = "unknown"


@dataclass
class _FixOutcome:
    """What one fix pass did: pushed, only partly (the agent failed, its edits pushed), changed anything.

    ``failure`` is the StepResult the step returns when the pass failed; ``dispatch_failed`` marks the agent call
    itself failing with nothing pushed, the one failure a per-source retry can still help with. ``handled`` marks
    SonarCloud's findings as given to a pass that completed, so they are recorded as handed over. A fallback whose
    one source failed while the other pushed carries both ``failure`` and ``pushed``: the push is still watched on
    CI before the step fails. ``pushed_sha`` is the head the last push that succeeded put on the PR, read right
    after it: the CI watch and the unverified-head marker use it, never the local HEAD, which a later pass's
    commit whose push failed has moved past what the remote has.
    """

    pushed: bool = False
    pushed_sha: str = ""
    partial: bool = False
    changed: bool = False
    dispatch_failed: bool = False
    handled: bool = False
    failure: StepResult | None = None


def _handed_over(findings: list[ExternalFinding]) -> list[ExternalFindingDict]:
    return [
        ExternalFindingDict(
            source=f.source, severity=f.severity, file_path=f.file_path, tool_id=f.tool_id, message=f.message
        )
        for f in findings
    ]


def merge_findings(sonar: list[ExternalFinding], external: list[ExternalFinding]) -> list[ExternalFinding]:
    """Combine SonarCloud's and the other tools' findings for one prompt.

    Every finding keeps its own source and text, so the prompt frames each
    tool's text under that tool's own heading and untrusted-text quoting. An
    external finding on a line a SonarCloud finding also flags gets a short
    cross-reference, so the agent fixes the line once.
    """
    flagged = {(f.file_path, f.line) for f in sonar if f.line is not None}
    merged = list(sonar)
    for finding in external:
        if finding.line is not None and (finding.file_path, finding.line) in flagged:
            finding = ExternalFinding(
                source=finding.source,
                file_path=finding.file_path,
                line=finding.line,
                severity=finding.severity,
                message=f"{finding.message}\n(SonarCloud also flags this line: fix both together.)",
                tool_id=finding.tool_id,
            )
        merged.append(finding)
    return merged


def _batch_note(external: list[ExternalFinding], coverage_prompt: str) -> str:
    parts = [f"{len(external)} external review finding(s)"] if external else []
    if coverage_prompt:
        parts.append("the coverage gap")
    return f" (with {' and '.join(parts)} in the same push)"


class AddressSonarCloudFindingsStep(AddressExternalFindingsStep):
    """Fix SonarCloud issues raised after CI passed, then re-watch CI."""

    name = "address_sonarcloud_findings"

    async def execute(self, ctx: ExecutionContext) -> StepResult:
        if ctx.pr_number is None:
            return StepResult(success=False, summary="No PR to address", error="pr_number is None")

        cost_before = ctx.cost_usd
        unverified = ctx.sonarcloud_unverified_head
        if unverified and unverified == (await _pr_head(ctx) or await _head_sha(ctx)):
            # A retry after this step pushed a fix whose CI watch did not pass. SonarCloud
            # never analyses a red head, so waiting for it would read "did not report" and
            # turn red CI into a success: watch CI on that head again instead. The marker is
            # compared with the PR's head, not the local one, which a commit whose push
            # failed has moved past anything CI will ever run on.
            log.info("step.address_sonarcloud_findings.rewatch_unverified_head", pr=ctx.pr_number)
            return await self._watch_ci(ctx, "Fix pushed earlier", cost_before, expected_sha=unverified)

        batched = batches_into_sonarcloud(ctx)
        head = await _head_sha(ctx)
        analysis = await self._wait_for_analysis(ctx, head)
        read = await self._read_new_findings(ctx, analysis)
        if isinstance(read, str):
            # SonarCloud gave nothing to fix on this head, so a batch is the external findings alone.
            if batched:
                moved = await _pr_head_moved(ctx, head)
                if moved:
                    return _head_moved_failure(ctx, head, moved, cost_before)
                return await self._address_external_alone(ctx, read, cost_before)
            return StepResult(success=True, summary=read)
        new_findings, read_failed = read

        # A finding whose own text would trip the prompt guard never reaches the agent: it is not handed over, so it
        # is neither recorded as handled nor paid for, and the summary leaves it for a person.
        actionable, withheld = self._split_withheld(ctx, new_findings)
        batch = await collect_batch(ctx, sonar_coverage=True, step=self.name) if batched else ExternalBatch()
        batch = await self._settle_folded(ctx, batch)
        withheld_count = len(withheld) + batch.withheld
        withheld_note = f" ({withheld_count} withheld by the prompt guard, left open)" if withheld_count else ""

        fix, batch_note = _FixOutcome(), ""
        if actionable or batch.has_work:
            moved = await _pr_head_moved(ctx, head)
            if moved:
                return _head_moved_failure(ctx, head, moved, cost_before)
            fix, batch_note = await self._fix(ctx, actionable, batch, cost_before, head_before=head)
            if fix.failure and not fix.pushed:
                return fix.failure

        if not actionable and not batch.has_work and analysis == SonarAnalysis.PASSED:
            return StepResult(success=True, summary=f"No new SonarCloud findings after CI passed{withheld_note}")

        if actionable or analysis != SonarAnalysis.PASSED:
            summary = _findings_summary(actionable, fix.pushed, partial=fix.partial, read_failed=read_failed)
            summary += batch_note + withheld_note
        else:
            verb = "Addressed" if fix.pushed else "Reviewed (no changes pushed)"
            summary = f"{verb} the batched external review findings; no new SonarCloud findings{withheld_note}"
        # A pushed fix needs CI and SonarCloud to pass again on the new head, and a failed
        # SonarCloud check (a quality gate that reported after monitor_ci finished) needs
        # monitor_ci's fix loop, whose CI poll sees SonarCloud's check unless the operator
        # listed it in ci.exclude_checks.
        if fix.failure:
            summary = fix.failure.summary
        if fix.pushed or analysis == SonarAnalysis.FAILED:
            if fix.pushed:
                ctx.sonarcloud_unverified_head = fix.pushed_sha
            watched = await self._watch_ci(ctx, summary, cost_before, expected_sha=fix.pushed_sha)
            if fix.failure:
                # One source's pass failed after the other pushed: that push was watched, and the step still fails.
                return StepResult(
                    success=False, summary=watched.summary, error=fix.failure.error, cost_usd=watched.cost_usd
                )
            return watched

        return StepResult(success=True, summary=summary, cost_usd=ctx.cost_usd - cost_before)

    async def _read_new_findings(
        self, ctx: ExecutionContext, analysis: SonarAnalysis
    ) -> tuple[list[ExternalFinding], bool] | str:
        """SonarCloud's findings no run handed over yet and whether reading them failed, or why there are none.

        A string is the summary of a head SonarCloud gave nothing to act on: no
        analysis, or an unreadable issue list on a passing gate. A failed gate
        whose issues cannot be read still returns ``([], True)``: it is a known
        red check, which the step re-watches CI for.
        """
        if analysis in _NO_ANALYSIS_SUMMARY:
            log.warning("step.address_sonarcloud_findings.no_analysis", pr=ctx.pr_number, analysis=str(analysis))
            return _NO_ANALYSIS_SUMMARY[analysis]

        findings = await fetch_sonarcloud_issues(ctx.config.external_reviews.sonarcloud.project_key, ctx.pr_number)
        read_failed = findings is None
        if findings is None:
            log.warning("step.address_sonarcloud_findings.fetch_failed", pr=ctx.pr_number, analysis=str(analysis))
            if analysis != SonarAnalysis.FAILED:
                return "Could not read SonarCloud issues; skipped"
            findings = []
        handled = await self._handled_tool_ids(ctx)
        new_findings = [f for f in findings if not f.tool_id or f.tool_id not in handled]
        log.info(
            "step.address_sonarcloud_findings.fetched",
            pr=ctx.pr_number,
            open=len(findings),
            new=len(new_findings),
            analysis=str(analysis),
        )
        return new_findings, read_failed

    async def _fix(
        self,
        ctx: ExecutionContext,
        actionable: list[ExternalFinding],
        batch: ExternalBatch,
        cost_before: Decimal,
        *,
        head_before: str,
    ) -> tuple[_FixOutcome, str]:
        """Fix SonarCloud's findings and the batch in one pass; returns the outcome and a note for the summary.

        Only the batch's threads on a file the fix changed since *head_before* are resolved: a pass that touched
        only SonarCloud's files proves nothing about a CodeRabbit finding elsewhere, whose thread stays open.
        """
        prompt = _combined_prompt(ctx, actionable, batch)
        note = _batch_note(batch.findings, batch.coverage_prompt) if batch.has_work else ""
        fix = await self._dispatch_fix(ctx, prompt, cost_before, source=_source_label(actionable, batch))
        unchanged = fix.failure is None and not fix.changed
        if batch.has_work and (fix.dispatch_failed or unchanged):
            # The batched pass failed or changed nothing: fall back to the per-step fixes for this head, external
            # first, so no finding is dropped because the combined prompt failed or buried it.
            reason = "failed" if fix.dispatch_failed else "changed nothing"
            log.warning("step.address_sonarcloud_findings.batch_fallback", pr=ctx.pr_number, reason=reason)
            fix = await self._fall_back_per_step(ctx, actionable, cost_before)
            note = f" (batched fix {reason}; fixed per source)"
        else:
            note += await self._settle_batch_threads(ctx, batch, fix, head_before)
        if fix.handled:
            ctx.addressed_external_findings = [*ctx.addressed_external_findings, *_handed_over(actionable)]
        return fix, note

    async def _settle_folded(self, ctx: ExecutionContext, batch: ExternalBatch) -> ExternalBatch:
        """Take out of *batch* the findings a monitor_ci fix already carried, resolving the threads it addressed.

        monitor_ci put them in a CI fix it pushed and left their threads open
        (a fix led by a CI failure proves nothing about a review finding). Giving
        the same findings to the agent again would spend a pass on code that is
        already fixed, so the threads are settled here by the files that fix
        changed, the same evidence the combined pass resolves on. A folded
        thread on a file that fix left alone stays open for a person.
        """
        folded = {t: ctx.ci_folded_external[t] for t in batch.thread_ids if t in ctx.ci_folded_external}
        if not folded:
            return batch
        by_base: dict[str, list[str]] = {}
        for thread_id, base in folded.items():
            by_base.setdefault(base, []).append(thread_id)
        settled: list[str] = []
        for base, ids in by_base.items():
            settled += await threads_touched(ctx, ExternalBatch(findings=batch.findings, thread_ids=ids), base)
        log.info(
            "step.address_sonarcloud_findings.folded_threads",
            pr=ctx.pr_number,
            folded=len(folded),
            settled=len(settled),
        )
        if settled:
            await resolve_addressed_threads(ctx, settled, pushed=True, changed=True, step=self.name)
        return ExternalBatch(
            findings=[f for f in batch.findings if f.tool_id not in folded],
            thread_ids=[t for t in batch.thread_ids if t not in folded],
            coverage_prompt=batch.coverage_prompt,
            withheld=batch.withheld,
        )

    async def _settle_batch_threads(
        self, ctx: ExecutionContext, batch: ExternalBatch, fix: _FixOutcome, head_before: str
    ) -> str:
        """Resolve the batch's threads the combined pass addressed; returns a note for the summary."""
        if fix.partial:
            # A pass whose agent failed never confirmed it addressed every finding: threads stay open.
            if not batch.thread_ids:
                return ""
            return f"; {len(batch.thread_ids)} external review thread(s) left open: the agent failed mid-fix"
        if fix.failure:
            return ""
        touched = await threads_touched(ctx, batch, head_before) if fix.pushed and fix.changed else []
        if len(touched) < len(batch.thread_ids):
            log.info(
                "step.address_sonarcloud_findings.threads_left_open",
                pr=ctx.pr_number,
                left=len(batch.thread_ids) - len(touched),
            )
        await resolve_addressed_threads(ctx, touched, pushed=fix.pushed, changed=fix.changed, step=self.name)
        return ""

    def _split_withheld(self, ctx: ExecutionContext, findings: list[ExternalFinding]) -> tuple[list, list]:
        """Split *findings* into the ones the agent may see and the ones the prompt guard withholds."""
        withheld = withheld_findings(findings, security=ctx.config.security)
        if withheld:
            log.warning(
                "step.address_sonarcloud_findings.findings_withheld",
                pr=ctx.pr_number,
                count=len(withheld),
                tool_ids=sorted(f.tool_id for f in withheld if f.tool_id),
            )
        withheld_ids = {id(f) for f in withheld}
        return [f for f in findings if id(f) not in withheld_ids], withheld

    async def _dispatch_fix(
        self, ctx: ExecutionContext, prompt: str, cost_before: Decimal, *, source: str = "SonarCloud findings"
    ) -> _FixOutcome:
        """Run the agent on *prompt*, then commit and push; a failure carries the StepResult to return.

        *source* names what the prompt held, for the failure summary the operator reads.
        """
        try:
            _, has_changes, new_commits, pushed = await self._apply_fixes(ctx, prompt)
        except _DispatchFailedButPreserved as exc:
            log.error("step.address_sonarcloud_findings.dispatch_failed_partial_preserved", error=str(exc.original))
            return _FixOutcome(pushed=True, pushed_sha=await _head_sha(ctx), partial=True, changed=True, handled=True)
        except RuntimeError as exc:
            # Not recorded as handled: a retry must hand the same findings to the agent again.
            log.error("step.address_sonarcloud_findings.dispatch_failed", error=str(exc))
            failure = StepResult(
                success=False,
                summary=f"Failed to address {source}: {exc}",
                error=str(exc),
                cost_usd=ctx.cost_usd - cost_before,
            )
            return _FixOutcome(dispatch_failed=True, failure=failure)
        changed = has_changes or new_commits
        if changed and not pushed:
            # Edits exist only locally: succeeding would record the findings as handled and let the
            # pipeline move on with a fix no reviewer or CI run can see. Not recorded, so a retry redoes it.
            log.error("step.address_sonarcloud_findings.push_failed", pr=ctx.pr_number)
            failure = StepResult(
                success=False,
                summary=f"Addressed {source} but the push failed; fixes not published",
                error="push failed",
                cost_usd=ctx.cost_usd - cost_before,
            )
            return _FixOutcome(changed=True, failure=failure)
        pushed_sha = await _head_sha(ctx) if pushed else ""
        return _FixOutcome(pushed=pushed, pushed_sha=pushed_sha, changed=changed, handled=True)

    async def _external_fix(self, ctx: ExecutionContext, cost_before: Decimal) -> tuple[_FixOutcome, StepResult]:
        """Fix the external findings alone, the way address_external_findings does; returns the outcome and result.

        Whether the fix is on the PR comes from the push itself: a commit whose
        push failed is a failure here, never a pushed fix whose CI is watched.
        """
        external = await self._external_pass(ctx, include_sonar_issues=False)
        if not external.result.success:
            error = external.result.error or external.result.summary
            failure = StepResult(
                success=False,
                summary=f"External review fix failed: {error}",
                error=external.result.error,
                cost_usd=external.result.cost_usd,
                partial_work=external.result.partial_work,
            )
            return _FixOutcome(failure=failure), external.result
        if external.changed and not external.pushed:
            log.error("step.address_sonarcloud_findings.external_push_failed", pr=ctx.pr_number)
            failure = StepResult(
                success=False,
                summary="External review fix failed: the push failed; fixes not published",
                error="push failed",
                cost_usd=ctx.cost_usd - cost_before,
            )
            return _FixOutcome(changed=True, failure=failure), external.result
        pushed_sha = await _head_sha(ctx) if external.pushed else ""
        outcome = _FixOutcome(
            pushed=external.pushed, pushed_sha=pushed_sha, changed=external.changed, partial=external.partial
        )
        return outcome, external.result

    async def _fall_back_per_step(
        self, ctx: ExecutionContext, actionable: list[ExternalFinding], cost_before: Decimal
    ) -> _FixOutcome:
        """Fix the external findings the way address_external_findings does, then SonarCloud's on their own.

        SonarCloud's pass runs even when the external one failed: a failure on
        an unrelated review finding must not block the fixes only SonarCloud
        can see. Whatever succeeded is recorded and pushed, and the step still
        fails, its summary leading with the source that failed.
        """
        external, _ = await self._external_fix(ctx, cost_before)
        if not actionable:
            return external
        sonar = await self._dispatch_fix(
            ctx, format_findings_for_prompt(actionable, security=ctx.config.security), cost_before
        )
        pushed = external.pushed or sonar.pushed
        changed = external.changed or sonar.changed
        # SonarCloud's pass ran last, so its push (when it made one) is the newest head on the PR.
        pushed_sha = sonar.pushed_sha or external.pushed_sha
        if external.failure is None and sonar.failure is None:
            return _FixOutcome(
                pushed=pushed,
                pushed_sha=pushed_sha,
                changed=changed,
                partial=external.partial or sonar.partial,
                handled=sonar.handled,
            )
        failures = [f.failure.summary for f in (external, sonar) if f.failure is not None]
        error = "; ".join(f.failure.error or "" for f in (external, sonar) if f.failure is not None)
        failure = StepResult(
            success=False, summary="; ".join(failures), error=error, cost_usd=ctx.cost_usd - cost_before
        )
        return _FixOutcome(
            pushed=pushed, pushed_sha=pushed_sha, changed=changed, handled=sonar.handled, failure=failure
        )

    async def _address_external_alone(self, ctx: ExecutionContext, prefix: str, cost_before: Decimal) -> StepResult:
        """With nothing from SonarCloud, fix the batched external findings alone, and watch CI if that pushed."""
        external, result = await self._external_fix(ctx, cost_before)
        if external.failure:
            # Led by the failed fix, not by SonarCloud's silence: that is what the operator has to look at.
            failure = external.failure
            return StepResult(
                success=False,
                summary=f"{failure.summary}; {prefix}",
                error=failure.error,
                cost_usd=ctx.cost_usd - cost_before,
            )
        summary = f"{prefix}; {result.summary}"
        if external.pushed and external.changed:
            ctx.sonarcloud_unverified_head = external.pushed_sha
            return await self._watch_ci(ctx, summary, cost_before, expected_sha=external.pushed_sha)
        return StepResult(success=True, summary=summary, cost_usd=ctx.cost_usd - cost_before)

    async def _watch_ci(
        self, ctx: ExecutionContext, prefix: str, cost_before: Decimal, *, expected_sha: str = ""
    ) -> StepResult:
        """Watch CI on *expected_sha* (the local HEAD when empty), running monitor_ci's fix loop.

        Green clears the unverified-head marker.
        """
        ci_result = await MonitorCIStep().watch(ctx, expected_sha=expected_sha)
        if ci_result.success:
            ctx.sonarcloud_unverified_head = ""
        else:
            # The watch may have pushed a fix of its own before giving up, so the head this step recorded can be
            # stale: record the PR's head the watch left, which no passing CI run has verified. Not the local HEAD:
            # a commit whose push failed is on it, and a retry would watch CI on a head the PR never gets.
            ctx.sonarcloud_unverified_head = await _pr_head(ctx) or expected_sha or await _head_sha(ctx)
        return StepResult(
            success=ci_result.success,
            summary=f"{prefix}; {ci_result.summary}",
            error=ci_result.error,
            cost_usd=ctx.cost_usd - cost_before,
        )

    async def _wait_for_analysis(self, ctx: ExecutionContext, head: str | None = None) -> SonarAnalysis:
        """Wait for SonarCloud's check on *head* (the working tree's HEAD when not given) to complete.

        SonarCloud posts its check only when its own analysis finishes, which
        can be after every other check on the commit is done, so a missing
        check is only read as "SonarCloud does not run here" once the rest of
        the commit's checks have all been complete for
        ``ci.no_checks_grace_period`` seconds. A check that appeared waits up
        to ``external_reviews.timeout`` minutes. A failed lookup is retried
        until that same deadline.
        """
        if head is None:
            head = await _head_sha(ctx)
        if not head:
            return SonarAnalysis.UNKNOWN

        check_name = _CHECK_NAMES[SONARCLOUD_SOURCE]
        ext = ctx.config.external_reviews
        grace = ctx.config.ci.no_checks_grace_period
        max_wait = ext.timeout * 60
        start_time = time.monotonic()
        settled_since: float | None = None

        while True:
            try:
                checks = await get_ci_checks_for_sha(head, repo=ctx.repo, github_user=ctx.config.github_user)
            except UnknownCommitError:
                log.warning("step.address_sonarcloud_findings.unknown_commit", sha=head[:8])
                return SonarAnalysis.UNKNOWN

            verdict, settled_since = _poll_verdict(checks, check_name, settled_since, grace)
            if verdict is not None:
                return verdict

            elapsed = time.monotonic() - start_time
            if elapsed >= max_wait:
                return SonarAnalysis.TIMED_OUT
            progress = "fetch failed (retrying)" if checks is None else "analysis not finished yet"
            await self._sleep_between_polls(
                ctx,
                ext.poll_interval,
                label="SonarCloud poll",
                elapsed=int(elapsed),
                max_wait=max_wait,
                progress=progress,
            )

    async def _handled_tool_ids(self, ctx: ExecutionContext) -> set[str]:
        """SonarCloud issue keys an agent was already given on this PR.

        Covers this run (``address_external_findings`` may have handed some
        over before CI) and every earlier run on the PR, from the
        ``addressed_findings`` each one wrote to its handoff. An issue still
        open after that was judged a false positive or left on purpose, so
        handing it over again on every address-review cycle only spends
        money. A failed lookup falls back to this run's own findings and is
        logged: the cost is a repeated finding, not a lost one.
        """
        ids = _sonar_ids(ctx.addressed_external_findings)
        try:
            async with await get_session() as session:
                stmt = select(TaskRun.handoff_json).where(
                    TaskRun.pr_number == ctx.pr_number,
                    TaskRun.handoff_json.isnot(None),
                )
                for (handoff,) in await session.execute(stmt):
                    if isinstance(handoff, dict):
                        ids |= _sonar_ids(handoff.get("addressed_findings") or [])
        except (OSError, RuntimeError, SQLAlchemyError):
            log.warning("step.address_sonarcloud_findings.history_lookup_failed", pr=ctx.pr_number, exc_info=True)
        return ids

    async def can_skip(self, ctx: ExecutionContext) -> bool:
        if self.name in ctx.completed_steps:
            return True
        return not ctx.config.external_reviews.sonarcloud_configured


_NO_ANALYSIS_SUMMARY: dict[SonarAnalysis, str] = {
    SonarAnalysis.ABSENT: "SonarCloud did not report on the head commit; skipped",
    SonarAnalysis.TIMED_OUT: "SonarCloud analysis still running at the timeout; skipped",
    SonarAnalysis.UNKNOWN: "Could not resolve the head commit to check SonarCloud; skipped",
}


def _read_checks(checks: list[CICheck], check_name: str) -> tuple[SonarAnalysis | None, bool]:
    """Read one poll of the head commit's checks.

    Returns SonarCloud's verdict once its check has completed (else ``None``),
    and whether the commit has settled without it: no SonarCloud check, and
    every other check complete.
    """
    sonar = next((c for c in checks if c.name == check_name), None)
    if sonar is None:
        # An empty list is GitHub not having registered the commit's checks yet, not a settled commit.
        return None, bool(checks) and all(c.is_completed for c in checks)
    if sonar.is_completed:
        return (SonarAnalysis.FAILED if sonar.is_failed else SonarAnalysis.PASSED), False
    return None, False


def _poll_verdict(
    checks: list[CICheck] | None, check_name: str, settled_since: float | None, grace: float
) -> tuple[SonarAnalysis | None, float | None]:
    """Read one poll: SonarCloud's verdict, or ABSENT once the commit stayed settled for *grace* seconds.

    Returns the verdict (``None`` to keep waiting) and the updated grace clock; an unread poll leaves the clock as is.
    """
    if checks is None:
        return None, settled_since
    verdict, settled = _read_checks(checks, check_name)
    if verdict is not None:
        return verdict, settled_since
    settled_since = _settle_clock(settled_since, settled)
    if settled_since is not None and time.monotonic() - settled_since >= grace:
        return SonarAnalysis.ABSENT, settled_since
    return None, settled_since


def _settle_clock(settled_since: float | None, settled: bool) -> float | None:
    """Start the grace clock on the first settled poll, keep it while settled, and reset it otherwise."""
    if not settled:
        return None
    return settled_since if settled_since is not None else time.monotonic()


def _sonar_ids(findings: list) -> set[str]:
    """Return the SonarCloud issue keys in a list of serialized findings."""
    return {
        str(f["tool_id"])
        for f in findings
        if isinstance(f, dict) and f.get("source") == SONARCLOUD_SOURCE and f.get("tool_id")
    }


def _findings_summary(findings: list, pushed: bool, *, partial: bool = False, read_failed: bool = False) -> str:
    if read_failed:
        return "SonarCloud check failed and its issues could not be read"
    if not findings:
        return "SonarCloud check failed with no new issues"
    if partial:
        verb = "Partially addressed (agent failed, edits pushed)"
    else:
        verb = "Addressed" if pushed else "Reviewed (no changes pushed)"
    return f"{verb} {len(findings)} SonarCloud finding(s) raised after CI"


def _combined_prompt(ctx: ExecutionContext, actionable: list[ExternalFinding], batch: ExternalBatch) -> str:
    """The one prompt for SonarCloud's findings, the batched external findings and the coverage gap."""
    prompt = format_findings_for_prompt(merge_findings(actionable, batch.findings), security=ctx.config.security)
    if not batch.coverage_prompt:
        return prompt
    return f"{prompt}\n\n---\n\n{batch.coverage_prompt}" if prompt else batch.coverage_prompt


def _source_label(actionable: list[ExternalFinding], batch: ExternalBatch) -> str:
    """What a combined pass's prompt held, as the summary names it."""
    if actionable and batch.has_work:
        return "SonarCloud and external review findings"
    return "SonarCloud findings" if actionable else "external review findings"


async def _pr_head(ctx: ExecutionContext) -> str:
    """The PR's head commit on GitHub, or ``""`` when it cannot be read."""
    if ctx.pr_number is None:
        return ""
    try:
        return await get_pr_head_sha(ctx.pr_number, repo=ctx.repo, github_user=ctx.config.github_user)
    except Exception:  # noqa: BLE001 (any gh or API failure reads as an unknown head, never a crash before the fix)
        log.warning("step.address_sonarcloud_findings.pr_head_unread", pr=ctx.pr_number, exc_info=True)
        return ""


def _head_moved_failure(ctx: ExecutionContext, analysed: str, moved: str, cost_before: Decimal) -> StepResult:
    """The failure for a PR head that moved under the step (a person pushed, or a rebase).

    Fixing on the stale head would fail as non-fast-forward or land on the wrong base, and the step cannot adopt
    the new head itself (its CI fix loop force-pushes). It fails rather than reporting success, so the findings it
    discarded are not silently dropped: a rerun starts from the new head.
    """
    log.warning("step.address_sonarcloud_findings.head_moved", pr=ctx.pr_number, analysed=analysed, head=moved)
    return StepResult(
        success=False,
        summary=(
            f"The PR head moved to {moved[:8]} while the findings for {analysed[:8]} were collected; they were "
            "discarded and not fixed. Rerun on the new head"
        ),
        error="pr head moved",
        cost_usd=ctx.cost_usd - cost_before,
    )


async def _pr_head_moved(ctx: ExecutionContext, analysed: str) -> str:
    """The PR's head when it is no longer *analysed* (a person pushed, or a rebase), else ``""``.

    A head that cannot be read is not a move: the fix goes ahead, and a push onto a moved head still fails.
    """
    remote = await _pr_head(ctx) if analysed else ""
    return remote if remote and remote != analysed else ""


async def _head_sha(ctx: ExecutionContext) -> str:
    """Return the working tree's HEAD SHA, or ``""`` when it cannot be read."""
    try:
        result = await run("git", "rev-parse", "HEAD", cwd=ctx.working_dir)
    except OSError:
        log.warning("step.address_sonarcloud_findings.head_sha_failed", cwd=str(ctx.working_dir), exc_info=True)
        return ""
    return result.stdout.strip() if result.success else ""
