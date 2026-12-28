"""Step: Review. The reviewer role's own review, run on the local diff before the first push.

Finding a defect here saves a push, a CI run and an address cycle. The review is ``sova.core.review.run_review()``,
the code ``ReviewerRole`` runs on a PR; nothing is posted, because there is no PR yet. A review that fails, times out or
is skipped never fails the run and is never recorded as clean: the reviewer after CI then reviews as a first review.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from decimal import Decimal

from sova.adapters.base import Task, TaskState
from sova.adapters.review_threads import claim_fingerprint, handoff_finding, handoff_ref
from sova.core.context import BUDGET_SKIP_OPTIONAL_THRESHOLD, ExecutionContext
from sova.core.pre_push_review import PrePushReview, ReviewOutcome
from sova.core.review.comments import ReviewResult, files_in_chunk
from sova.core.review.run import prompt_diff, run_review
from sova.core.steps._commit_fold import _head_sha, _resolve_base_ref
from sova.core.steps._pre_push import abort_interrupted_operation, has_tracked_changes, settle_branch, unwind_to
from sova.core.steps.base import BaseStep, StepResult
from sova.git.diff import pr_patch
from sova.llm.client import running_role
from sova.utils.logging import get_logger

log = get_logger(component="step.review")

# Kept back from the step's own deadline, so a slow review ends as unavailable instead of failing the run.
_DEADLINE_RESERVE_SECONDS = 90
_OUT_OF_TIME = "the review ran out of time"


@dataclass(frozen=True)
class _Prepared:
    """The settled branch's diff against its base."""

    diff: str
    head: str
    base_ref: str


class BranchNotRestoredError(RuntimeError):
    """The branch was left in an unknown git state, which must stop the run before the push."""


class ReviewStep(BaseStep):
    name = "review"
    TASK_TYPE = "review"
    no_artifact = True

    async def execute(self, ctx: ExecutionContext) -> StepResult:
        cost_before = ctx.cost_usd
        try:
            review = await self._review(ctx)
        except BranchNotRestoredError as exc:
            log.error("step.review.branch_not_restored", error=str(exc))
            summary = "Pre-push review left the branch unrestored"
            return StepResult(success=False, summary=summary, error=str(exc), cost_usd=ctx.cost_usd - cost_before)
        except Exception as exc:  # noqa: BLE001 (a failed review leaves the code unreviewed and must not fail the run)
            log.warning("step.review.failed", error=str(exc), exc_info=True)
            review = _unavailable(f"{type(exc).__name__}: {exc}")
        review.run_id = ctx.task_run_id
        review.branch = ctx.branch_name
        ctx.pre_push_review = review
        log.info(
            "step.review.done",
            outcome=review.outcome.value,
            findings=len(review.findings),
            reason=review.reason or None,
        )
        return StepResult(success=True, summary=_summary(review), cost_usd=ctx.cost_usd - cost_before)

    async def can_skip(self, ctx: ExecutionContext) -> bool:
        return self.name in ctx.completed_steps or ctx.pr_number is not None

    async def _review(self, ctx: ExecutionContext) -> PrePushReview:
        if not ctx.config.review.enabled:
            return PrePushReview(ReviewOutcome.NOT_RUN, "review.enabled is off")
        if ctx.resource_remaining_fraction < BUDGET_SKIP_OPTIONAL_THRESHOLD:
            return _unavailable(f"only {ctx.resource_remaining_fraction:.0%} of the run's budget is left")
        start = ""
        try:
            async with asyncio.timeout(_time_limit(ctx)):
                if reason := await abort_interrupted_operation(ctx):
                    raise BranchNotRestoredError(reason)
                # Read after the abort: a commit HEAD was detached at inside a rebase is no point to go back to.
                start = await _head_sha(ctx.working_dir) or ""
                prepared = await self._prepare(ctx)
        except BranchNotRestoredError:
            raise
        except TimeoutError:
            return _unavailable(await _recover_branch(ctx, start, _OUT_OF_TIME))
        except Exception as exc:  # noqa: BLE001 (a half-settled branch must not reach the push)
            log.warning("step.review.prepare_failed", error=str(exc), exc_info=True)
            return _unavailable(await _recover_branch(ctx, start, f"{type(exc).__name__}: {exc}"))
        if isinstance(prepared, PrePushReview):
            return prepared

        result = ReviewResult()
        cut_short = ""
        try:
            async with asyncio.timeout(_time_limit(ctx)):
                await self._run(ctx, prepared, result)
        except TimeoutError:
            # What the finished calls found is paid for and still worth fixing.
            cut_short = _OUT_OF_TIME
        except Exception as exc:  # noqa: BLE001 (a failed review keeps what it found and never fails the run)
            log.warning("step.review.failed", error=str(exc), exc_info=True)
            cut_short = f"{type(exc).__name__}: {exc}"
        finally:
            _book_usage(ctx, result)
        return _record(result, prepared.head, cut_short=cut_short)

    @staticmethod
    async def _prepare(ctx: ExecutionContext) -> _Prepared | PrePushReview:
        """Settle the branch and read its diff, or the outcome that ends the step when there is nothing to review."""
        # An untracked file alone is the hook's own output, which validate leaves alone too.
        if await has_tracked_changes(ctx) and (reason := await settle_branch(ctx)):
            return _unavailable(f"uncommitted changes remain: {reason}")

        head = await _head_sha(ctx.working_dir)
        base_ref = await _resolve_base_ref(ctx.working_dir, ctx.base_branch)
        diff = await pr_patch(ctx.working_dir, base_ref, head) if head and base_ref else None
        if diff is None:
            return _unavailable(f"the diff against {ctx.base_branch} could not be read")
        if not diff.strip():
            return PrePushReview(ReviewOutcome.NOT_RUN, f"no changes against {ctx.base_branch}")
        return _Prepared(diff, head, base_ref)

    @staticmethod
    async def _run(ctx: ExecutionContext, prepared: _Prepared, result: ReviewResult) -> None:
        """Run the shared review into *result*."""
        with running_role("reviewer"):
            shown = prepared.diff
            if not ctx.config.review.panel.enabled:
                shown = await prompt_diff(ctx, prepared.diff, prepared.head, base_ref=prepared.base_ref)
            await run_review(
                ctx,
                await _task(ctx),
                shown,
                files_in_chunk(prepared.diff),
                result=result,
                budget=max(Decimal("0"), ctx.config.agent.max_budget - ctx.cost_usd),
            )


def _time_limit(ctx: ExecutionContext) -> float | None:
    """Seconds until the review must stop, so that it ends before the engine would fail the step.

    None for a deadline set by the run's own wall-clock guard: that one is the engine's, which pauses the run at it.
    """
    remaining = None if ctx.step_deadline_is_runaway else ctx.step_time_remaining
    return max(0.0, remaining - _DEADLINE_RESERVE_SECONDS) if remaining is not None else None


async def _recover_branch(ctx: ExecutionContext, start: str, cause: str) -> str:
    """Undo a fold *cause* stopped half way: back to pending edits on *start*.

    Returns *cause*. Raises :class:`BranchNotRestoredError` when the branch could not be restored.
    """
    if reason := await abort_interrupted_operation(ctx) or await unwind_to(ctx, start):
        raise BranchNotRestoredError(f"{cause}, and {reason}")
    return cause


def _unavailable(reason: str) -> PrePushReview:
    return PrePushReview(ReviewOutcome.UNAVAILABLE, reason)


async def _task(ctx: ExecutionContext) -> Task:
    """The issue under work, or a stand-in describing a run that has none."""
    if ctx.task is not None:
        return ctx.task
    if ctx.has_issue:
        return await ctx.adapter.get_task(ctx.issue_number)
    return Task(id=ctx.run_label or ctx.branch_name, title=ctx.display_label, body="", state=TaskState.IN_PROGRESS)


def _book_usage(ctx: ExecutionContext, result: ReviewResult) -> None:
    """Add the review's calls to the context, whose change during the step the engine writes as one cost record."""
    for call in result.llm_results:
        ctx.add_usage(call)
    # A panel call that failed after spending is only an estimate, with no result of its own.
    estimated = result.total_cost - sum((call.cost_usd for call in result.llm_results), Decimal("0"))
    if estimated > 0:
        ctx.add_cost(estimated)


def _record(result: ReviewResult, head: str, *, cut_short: str = "") -> PrePushReview:
    """The outcome of a finished review, or of one stopped part-way for the reason *cut_short*."""
    partial = bool(cut_short) or not result.complete
    findings: dict[str, dict] = {}
    for item in result.actionable_dicts():
        ref = handoff_ref(item)
        fingerprint = claim_fingerprint(handoff_finding(item, ref))
        findings.setdefault(ref, {**item, "ref": ref, "fingerprint": fingerprint, "followup": ""})
    if findings:
        return PrePushReview(
            ReviewOutcome.FINDINGS, reviewed_sha=head, partial=partial, findings=list(findings.values())
        )
    if partial:
        causes = cut_short or "; ".join(dict.fromkeys(result.unreviewed_causes))
        return _unavailable(causes or "part of the change was not reviewed")
    return PrePushReview(ReviewOutcome.CLEAN, reviewed_sha=head)


def _summary(review: PrePushReview) -> str:
    if review.outcome is ReviewOutcome.FINDINGS:
        part = " (part of the diff was not reviewed)" if review.partial else ""
        return f"Pre-push review: {len(review.findings)} finding(s) to fix before the first push{part}"
    if review.outcome is ReviewOutcome.CLEAN:
        return "Pre-push review: no findings"
    state = "not run" if review.outcome is ReviewOutcome.NOT_RUN else "unavailable"
    return f"Pre-push review {state}: {review.reason}"
