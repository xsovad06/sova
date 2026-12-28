"""Step: Resolve external reviews (dismiss bot CHANGES_REQUESTED reviews once CI has passed).

Dismissal goes through ``sova.adapters.review_threads.dismiss_bot_reviews()``, the gate ``sova finish-address
--allow-dismiss`` uses: passing CI on the PR's head and every finding of the review verified, including its
summary-only claims, here by a SOVA reply on its resolved thread or SOVA's summary on the head. It runs after
``resolve_review_threads`` applied the cycle's verified decisions, so a finding this cycle could not close
(declined, pending, a stale decision, a failed resolve) keeps the review active.

Authorization: in the pipeline, SOVA's own policy is the authorization ``--allow-dismiss`` gives the command.
It covers every review whose author is a bot account and never a human's; there is no per-login allow-list,
so the narrowing comes from the gate itself (passing CI, every finding verified, the head unchanged). A head
with no checks at all is not passing, so a repository without CI keeps every bot review for a person.

Thread resolution and the address summary belong to ``resolve_review_threads``, which runs right after the push.
A persisted ``[pipelines] address_review`` override that predates that step has no such step, so this one falls back
to the same logic when the cycle's summary is still unposted: without it the cycle would post no ``sova-addressed``
marker and escape ``pipeline.max_address_review_cycles``.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

from sova.adapters.review_threads import (
    DismissOutcome,
    ReviewSnapshot,
    dismiss_bot_reviews,
    fetch_review_snapshot,
    head_summary_handled_refs,
    resolved_thread_evidence,
    verified_for_dismissal,
)
from sova.config.models import CIConfig
from sova.core.context import ExecutionContext
from sova.core.steps.base import BaseStep, StepResult
from sova.core.steps.resolve_review_threads import finish_cycle_for_context
from sova.git.head_ci import CI_POLL_INTERVAL_SECONDS, UNKNOWN, HeadCiState, confirm_head_ci, wait_for_head_ci
from sova.git.pr import get_pr_head_sha
from sova.git.required_checks import RequiredChecks
from sova.utils.logging import get_logger

log = get_logger(component="step.resolve_external_reviews")


def ci_wait_budget(ci: CIConfig) -> int:
    """How long the step may wait for the head's CI, on top of its other work: 0 is a single read.

    Only a project whose full suite waits for a label waits. Until its checks have held for the grace period, a
    required check the push has yet to register cannot be told from one the label starts, and ``monitor_ci`` can end
    earlier. The engine adds this to the step's deadline, so a long grace period cannot fail the run.
    """
    return ci.no_checks_grace_period + 2 * CI_POLL_INTERVAL_SECONDS if ci.full_suite_label else 0


async def _wait_for_ci(
    head_sha: str, required: RequiredChecks, heartbeat: Callable[[str], None] | None
) -> HeadCiState | None:
    """The state the step's wait ended with, or None when the project needs no wait (:func:`ci_wait_budget`)."""
    budget = ci_wait_budget(required.ci)
    if not budget:
        return None

    async def still_head() -> bool:
        # An unreadable head does not say it moved: the wait goes on, and the read before the dismissal decides.
        current = await get_pr_head_sha(required.pr, repo=required.repo, github_user=required.github_user)
        return not current or current == head_sha

    def on_poll(state: HeadCiState) -> None:
        if heartbeat is not None:
            heartbeat(f"Waiting for CI on {head_sha[:7]}: {state.state}, {len(state.pending)} checks pending")

    return await wait_for_head_ci(head_sha, required, wait_seconds=budget, still_head=still_head, on_poll=on_poll)


def _is_bot_change_request(review: dict) -> bool:
    return review.get("state") == "CHANGES_REQUESTED" and (review.get("user") or {}).get("type") == "Bot"


async def _ci_for_dismissal(
    head_sha: str,
    required: RequiredChecks,
    snapshot: ReviewSnapshot,
    heartbeat: Callable[[str], None] | None,
) -> tuple[ReviewSnapshot, HeadCiState] | None:
    """The head's CI and the reviews to judge it against, or None when nothing may be dismissed."""
    pr, repo, github_user = required.pr, required.repo, required.github_user
    waited = await _wait_for_ci(head_sha, required, heartbeat)
    if waited is not None:
        # A thread reopened during the wait must keep its review.
        fresh = await fetch_review_snapshot(repo, pr, github_user=github_user, head_sha=head_sha)
        if fresh is None:
            log.warning("resolve_reviews.fetch_failed", pr=pr)
            return None
        snapshot = fresh
    ci = await confirm_head_ci(head_sha, required) if waited is None or waited.passing else waited
    # GitHub has no head precondition on a dismissal: re-reading the head right before it narrows the window
    # in which a new push could ride on the previous commit's green checks.
    if ci.head_moved or await get_pr_head_sha(pr, repo=repo, github_user=github_user) != head_sha:
        log.warning("resolve_reviews.head_moved", pr=pr, head=head_sha[:7])
        return None
    return snapshot, ci


async def _dismiss_bot_reviews(
    pr_number: int,
    *,
    repo: str,
    ci_config: CIConfig,
    github_user: str = "",
    heartbeat: Callable[[str], None] | None = None,
) -> DismissOutcome | None:
    """Dismiss the bot CHANGES_REQUESTED reviews the shared gate allows. Returns what was dismissed and kept.

    The pipeline's policy authorizes every bot review (never a human one); ``dismiss_bot_reviews()`` still
    keeps a review active unless CI passes on the PR's head and every finding of it is verified. The verified
    decisions were applied by ``resolve_review_threads`` and are read back from GitHub, never from a local flag:
    a thread is verified by its resolution after a reply SOVA's own login posted (or by the reviewer itself), and
    a summary-only claim by the ``sova-handled`` marker of SOVA's summary on this very head
    (:func:`head_summary_handled_refs`), or by restating one inline thread verified that way (Platex's summary of
    its inline items, :func:`verified_for_dismissal`). An open thread, a thread someone else resolved, and a
    declined, pending or unprocessed claim keep the review. Returns None when the head, the reviews or the threads
    could not be read, or the head moved while CI was read: nothing is dismissed then. Never raises for a
    GitHub read failure.
    """
    head_sha = await get_pr_head_sha(pr_number, repo=repo, github_user=github_user)
    if not head_sha:
        log.warning("resolve_reviews.head_unknown", pr=pr_number)
        return None
    snapshot = await fetch_review_snapshot(repo, pr_number, github_user=github_user, head_sha=head_sha)
    ci = HeadCiState(UNKNOWN)
    # CI matters only to a bot's change request, and reading it can take the whole grace period.
    if snapshot is not None and any(_is_bot_change_request(review) for review in snapshot.reviews):
        required = RequiredChecks(pr_number, repo=repo, ci=ci_config, github_user=github_user)
        judged = await _ci_for_dismissal(head_sha, required, snapshot, heartbeat)
        if judged is None:
            return None
        snapshot, ci = judged
    if snapshot is None:
        log.warning("resolve_reviews.fetch_failed", pr=pr_number)
        return None
    resolved, closed_by_sova = resolved_thread_evidence(snapshot.threads.values(), snapshot.sova_login)
    handled = head_summary_handled_refs(snapshot.reviews, head_sha, snapshot.sova_login)
    outcome = await dismiss_bot_reviews(
        repo,
        pr_number,
        reviews=snapshot.reviews,
        findings=[*snapshot.findings, *resolved],
        verified_refs=verified_for_dismissal(snapshot.findings, resolved, closed_by_sova | handled),
        ci_passing=ci.passing,
        authorized=lambda _review_id: True,
        github_user=github_user,
    )
    for kept in outcome.kept:
        log.info("resolve_reviews.kept_open", **kept)
    return outcome


def _dismissal_summary(outcome: DismissOutcome | None) -> str:
    """The step summary's dismissal part, naming why each kept bot review stays active."""
    if outcome is None:
        return "Could not check bot reviews for dismissal"
    parts = [f"{len(outcome.dismissed)} bot reviews dismissed"] if outcome.dismissed else []
    kept: dict[str, int] = {}
    for hold in outcome.kept:
        kept[hold["reason"]] = kept.get(hold["reason"], 0) + 1
    parts.extend(f"{n} bot review{'s' if n != 1 else ''} kept: {reason}" for reason, n in kept.items())
    if outcome.failed:
        parts.append(f"{len(outcome.failed)} dismissals failed")
    return "; ".join(parts) or "No bot reviews to dismiss"


class ResolveExternalReviewsStep(BaseStep):
    name = "resolve_external_reviews"
    no_artifact = True
    max_retries = 0

    async def execute(self, ctx: ExecutionContext) -> StepResult:
        if not ctx.pr_number:
            return StepResult(success=True, summary="No PR to resolve reviews for")

        log.info("step.resolve_external_reviews", pr=ctx.pr_number)

        # Close the cycle first (a no-op in the default pipeline), so dismissal sees the threads it resolved.
        fallback = await self._finish_unrecorded_cycle(ctx)

        outcome: DismissOutcome | None = None
        try:
            outcome = await _dismiss_bot_reviews(
                ctx.pr_number,
                repo=ctx.repo,
                ci_config=ctx.config.ci,
                github_user=ctx.config.github_user,
                heartbeat=partial(self._write_heartbeat, ctx),
            )
            if outcome is not None and outcome.dismissed:
                log.info("step.resolve_external_reviews.reviews_dismissed", count=len(outcome.dismissed))
        except Exception:  # noqa: BLE001 (dismissal is optional; any failure keeps the reviews and never fails the step)
            log.warning("step.resolve_external_reviews.dismiss_failed", exc_info=True)
            outcome = None

        # Dismissal is optional: a review it could not check stays active, which is not a step failure.
        summary = _dismissal_summary(outcome)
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

    async def can_skip(self, ctx: ExecutionContext) -> bool:
        if self.name in ctx.completed_steps:
            return True
        return not ctx.pr_number
