"""Step: Resolve external reviews (dismiss bot CHANGES_REQUESTED reviews once CI has passed).

Dismissal goes through ``sova.adapters.review_threads.dismiss_bot_reviews()``, the gate ``sova finish-address
--allow-dismiss`` uses: passing CI on the PR's head and every finding of the review verified, here by a SOVA
reply on its resolved thread. It runs after the cycle's threads are resolved, which happens only once its fixes
reached the branch, so a thread this cycle could not close (an unmoved head, a failed resolve) keeps the review
active.

Thread resolution and the address summary belong to ``resolve_review_threads``, which runs right after the push.
A persisted ``[pipelines] address_review`` override that predates that step has no such step, so this one falls back
to the same logic when the cycle's summary is still unposted: without it the cycle would post no ``sova-addressed``
marker and escape ``pipeline.max_address_review_cycles``.
"""

from __future__ import annotations

from sova.adapters.review_threads import dismiss_bot_reviews, fetch_review_snapshot, resolved_thread_evidence
from sova.core.context import ExecutionContext
from sova.core.steps.base import BaseStep, GateCheckResult, StepResult
from sova.core.steps.resolve_review_threads import finish_cycle_for_context
from sova.git.head_ci import read_head_ci_state
from sova.git.pr import get_pr_head_sha
from sova.utils.logging import get_logger

log = get_logger(component="step.resolve_external_reviews")


async def _dismiss_bot_reviews(
    pr_number: int,
    *,
    repo: str,
    github_user: str = "",
) -> int | None:
    """Dismiss the bot CHANGES_REQUESTED reviews the shared gate allows. Returns how many were dismissed.

    The pipeline's policy authorizes every bot review (never a human one); ``dismiss_bot_reviews()`` still
    keeps a review active unless CI passes on the PR's head and every finding of it is verified. The
    pipeline writes no dispositions, so a thread is verified by its resolution after a reply SOVA's own login
    posted (or by the reviewer itself); an open thread, a thread someone else resolved, and a summary-only
    claim keep the review. Returns None when the head, the reviews or the threads could not be read, or the
    head moved while CI was read: nothing is dismissed then. Never raises for a GitHub read failure.
    """
    head_sha = await get_pr_head_sha(pr_number, repo=repo, github_user=github_user)
    if not head_sha:
        log.warning("resolve_reviews.head_unknown", pr=pr_number)
        return None
    snapshot = await fetch_review_snapshot(repo, pr_number, github_user=github_user, head_sha=head_sha)
    if snapshot is None:
        log.warning("resolve_reviews.fetch_failed", pr=pr_number)
        return None
    ci = await read_head_ci_state(head_sha, repo=repo, github_user=github_user)
    # GitHub has no head precondition on a dismissal: re-reading the head right before it narrows the window
    # in which a new push could ride on the previous commit's green checks.
    if await get_pr_head_sha(pr_number, repo=repo, github_user=github_user) != head_sha:
        log.warning("resolve_reviews.head_moved", pr=pr_number, head=head_sha[:7])
        return None
    resolved, verified = resolved_thread_evidence(snapshot.threads.values(), snapshot.sova_login)
    outcome = await dismiss_bot_reviews(
        repo,
        pr_number,
        reviews=snapshot.reviews,
        findings=[*snapshot.findings, *resolved],
        verified_refs=verified,
        ci_passing=ci.passing,
        authorized=lambda _review_id: True,
        github_user=github_user,
    )
    for kept in outcome.kept:
        log.info("resolve_reviews.kept_open", **kept)
    return len(outcome.dismissed)


class ResolveExternalReviewsStep(BaseStep):
    name = "resolve_external_reviews"
    max_retries = 0

    async def execute(self, ctx: ExecutionContext) -> StepResult:
        if not ctx.pr_number:
            return StepResult(success=True, summary="No PR to resolve reviews for")

        log.info("step.resolve_external_reviews", pr=ctx.pr_number)

        # Close the cycle first (a no-op in the default pipeline), so dismissal sees the threads it resolved.
        fallback = await self._finish_unrecorded_cycle(ctx)

        dismissed_count: int | None = None
        try:
            dismissed_count = await _dismiss_bot_reviews(
                ctx.pr_number,
                repo=ctx.repo,
                github_user=ctx.config.github_user,
            )
            if dismissed_count:
                log.info("step.resolve_external_reviews.reviews_dismissed", count=dismissed_count)
        except Exception:  # noqa: BLE001 (dismissal is optional; any failure keeps the reviews and never fails the step)
            log.warning("step.resolve_external_reviews.dismiss_failed", exc_info=True)
            dismissed_count = None

        # Dismissal is optional: a review it could not check stays active, which is not a step failure.
        if dismissed_count is None:
            summary = "Could not check bot reviews for dismissal"
        elif dismissed_count:
            summary = f"{dismissed_count} bot reviews dismissed"
        else:
            summary = "No bot reviews to dismiss"
        if fallback is not None:
            if not fallback.success:
                return fallback
            summary = f"{summary}; {fallback.summary}"
        return StepResult(success=True, summary=summary)

    @staticmethod
    async def _finish_unrecorded_cycle(ctx: ExecutionContext) -> StepResult | None:
        """Run ``resolve_review_threads``' logic when the pipeline did not (or its summary post failed).

        A no-op in the default pipeline, where ``resolve_review_threads`` already posted the summary and set
        ``address_summary_posted``. Returns the fallback result, or None when nothing ran.
        """
        if ctx.pipeline_variant != "address_review" or not ctx.address_cycle_recorded or ctx.address_summary_posted:
            return None
        log.warning("step.resolve_external_reviews.address_cycle_fallback", pr=ctx.pr_number)
        try:
            return await finish_cycle_for_context(ctx)
        except Exception:  # noqa: BLE001 (external adapter failures must not look like success)
            log.warning("step.resolve_external_reviews.address_cycle_fallback_failed", exc_info=True)
            return StepResult(success=False, summary="Could not finish address review cycle")

    async def validate_output(self, ctx: ExecutionContext) -> GateCheckResult:
        return GateCheckResult(passed=True)

    async def can_skip(self, ctx: ExecutionContext) -> bool:
        if self.name in ctx.completed_steps:
            return True
        return not ctx.pr_number
