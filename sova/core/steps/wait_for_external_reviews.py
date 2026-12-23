"""Step 11: Wait for external reviews. Poll until configured tools complete."""

from __future__ import annotations

from sova.adapters.external_reviews import ExternalCheckStatus, get_check_statuses
from sova.core.context import ExecutionContext
from sova.core.steps.base import BaseStep, GateCheckResult, StepResult
from sova.utils.logging import get_logger

log = get_logger(component="step.wait_external_reviews")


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

            if statuses is None:
                log.warning("step.wait_external_reviews.poll_failed", pr=ctx.pr_number, elapsed=elapsed)
                progress = "could not read check status (retrying)"
            else:
                pending = [s.name for s in statuses if not s.completed]
                log.debug(
                    "step.wait_external_reviews.waiting",
                    pending=pending,
                    elapsed=elapsed,
                )
                progress = f"waiting for {', '.join(pending)}" if pending else "no review checks registered yet"
            await self._sleep_between_polls(
                ctx, poll_interval, label="External review poll", elapsed=elapsed, max_wait=max_wait, progress=progress
            )
            elapsed += poll_interval

        if statuses is None:
            log.warning("step.wait_external_reviews.timeout_unreadable", elapsed=elapsed)
            return StepResult(
                success=True,
                summary=(
                    f"External review wait timed out after {ext.timeout}min: could not read check status, proceeding"
                ),
            )
        pending = [s.name for s in statuses if not s.completed]
        log.warning(
            "step.wait_external_reviews.timeout",
            pending=pending,
            elapsed=elapsed,
        )
        return StepResult(
            success=True,
            summary=f"External review wait timed out after {ext.timeout}min with checks still pending, proceeding",
        )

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
