"""Step 11: Wait for external reviews. Poll until configured tools complete."""

from __future__ import annotations

from datetime import datetime, timezone

from sova.adapters.external_reviews import ExternalCheckStatus, get_check_statuses
from sova.core.coderabbit_requests import LOOP_INTERVAL_SECONDS, review_request_queued_at
from sova.core.context import ExecutionContext
from sova.core.steps.base import BaseStep, GateCheckResult, StepResult
from sova.utils.logging import get_logger

log = get_logger(component="step.wait_external_reviews")

# A request still pending two passes of the server's loop after it was queued found no free slot.
_SLOT_GRACE_SECONDS = 2 * LOOP_INTERVAL_SECONDS


class WaitForExternalReviewsStep(BaseStep):
    name = "wait_for_external_reviews"
    max_retries = 0

    async def execute(self, ctx: ExecutionContext) -> StepResult:
        if ctx.pr_number is None:
            return StepResult(success=False, summary="No PR to monitor", error="pr_number is None")

        ext = ctx.config.external_reviews
        tools = ext.tools
        poll_interval = ext.poll_interval
        max_wait = ext.timeout * 60
        elapsed = 0

        log.info(
            "step.wait_external_reviews.start",
            pr=ctx.pr_number,
            tools=tools,
            timeout_min=ext.timeout,
        )

        if not tools:
            return StepResult(success=True, summary="No external review tools configured")

        statuses: list[ExternalCheckStatus] | None = None
        while elapsed < max_wait:
            if "coderabbit" in tools and await _has_no_slot(ctx, elapsed, max_wait - poll_interval):
                log.info("step.wait_external_reviews.coderabbit_not_awaited", pr=ctx.pr_number)
                tools = [t for t in tools if t != "coderabbit"]
                if not tools:
                    return StepResult(success=True, summary="CodeRabbit has no free review slot, proceeding")

            # A failed poll (None) is never "all completed", and the loop never reuses an earlier good list.
            statuses = await get_check_statuses(
                ctx.pr_number,
                repo=ctx.repo,
                tools=tools,
                github_user=ctx.config.github_user,
            )

            if statuses and all(s.completed for s in statuses):
                names = ", ".join(s.name for s in statuses)
                log.info("step.wait_external_reviews.all_completed", checks=names)
                return StepResult(
                    success=True,
                    summary=f"External reviews completed: {names}",
                )

            progress = _progress(statuses, ctx.pr_number, elapsed)
            await self._sleep_between_polls(
                ctx, poll_interval, label="External review poll", elapsed=elapsed, max_wait=max_wait, progress=progress
            )
            elapsed += poll_interval

        return _timed_out(statuses, ext.timeout, elapsed)

    async def validate_output(self, ctx: ExecutionContext) -> GateCheckResult:
        # Wait step does not modify code: gate passes if PR exists
        if ctx.pr_number is not None:
            return GateCheckResult(passed=True)
        return GateCheckResult(passed=False, reason="No PR number after wait step")

    async def can_skip(self, ctx: ExecutionContext) -> bool:
        if self.name in ctx.completed_steps:
            return True
        ext = ctx.config.external_reviews
        return not ext.enabled or not ext.tools


async def _has_no_slot(ctx: ExecutionContext, elapsed: int, last_poll: int) -> bool:
    """Whether the PR's request has waited out the grace period, which never outlasts the *last_poll* of the step."""
    queued_at = await review_request_queued_at(ctx.config, ctx.pr_number, project_dir=ctx.project_dir)
    if queued_at is None:
        return False
    age = max((datetime.now(timezone.utc) - queued_at).total_seconds(), elapsed)
    return age >= min(_SLOT_GRACE_SECONDS, max(last_poll, 0))


def _progress(statuses: list[ExternalCheckStatus] | None, pr_number: int, elapsed: int) -> str:
    if statuses is None:
        log.warning("step.wait_external_reviews.poll_failed", pr=pr_number, elapsed=elapsed)
        return "could not read check status (retrying)"
    pending = [s.name for s in statuses if not s.completed]
    log.debug("step.wait_external_reviews.waiting", pending=pending, elapsed=elapsed)
    return f"waiting for {', '.join(pending)}" if pending else "no review checks registered yet"


def _timed_out(statuses: list[ExternalCheckStatus] | None, timeout_min: int, elapsed: int) -> StepResult:
    """The wait ran out: the run proceeds either way."""
    if statuses is None:
        log.warning("step.wait_external_reviews.timeout_unreadable", elapsed=elapsed)
        outcome = "could not read check status"
        summary = f"External review wait timed out after {timeout_min}min: {outcome}, proceeding"
    else:
        pending = [s.name for s in statuses if not s.completed]
        log.warning("step.wait_external_reviews.timeout", pending=pending, elapsed=elapsed)
        summary = f"External review wait timed out after {timeout_min}min with checks still pending, proceeding"
    return StepResult(success=True, summary=summary)
