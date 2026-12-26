"""Step 5b: Self-review. Review own changes before pushing."""

from __future__ import annotations

from sova.core.agent_dispatch import dispatch_command
from sova.core.context import BUDGET_SKIP_OPTIONAL_THRESHOLD, ExecutionContext
from sova.core.steps._failure_evidence import failure_evidence_for_prompt
from sova.core.steps._handoff_helpers import HandoffSpec, persist_step_handoff
from sova.core.steps._spec_helpers import issue_criteria_for_prompt
from sova.core.steps.base import (
    BaseStep,
    GateCheckResult,
    StepResult,
    preserve_step_partial_work,
    with_partial_work_block,
)
from sova.llm.complexity import tier_timeout
from sova.llm.errors import LLMTimeoutError
from sova.llm.guard import guard_hit
from sova.utils.issue_criteria import REVIEW_PURPOSE
from sova.utils.logging import get_logger
from sova.utils.shell import run

log = get_logger(component="step.self_review")

# Seconds of the step deadline kept back from the /review call, so the call's own timeout fires first and leaves
# time to commit the reviewer's edits and write the handoff before the engine's outer timeout cancels the step.
_REVIEW_DEADLINE_RESERVE_SECONDS = 90

_SELF_REVIEW_FAILED = "Self-review failed"
# The subject preserve_step_partial_work() gives the commit it makes for this step's timeout.
_PARTIAL_WORK_SUBJECT_SUFFIX = "preserve partial work from self_review (timeout)"
_TIMEOUT_EVENT = "step.self_review.timeout"


def _review_time_budget(ctx: ExecutionContext) -> tuple[int, int]:
    """Return ``(time_left, dispatch_timeout)`` for the /review call, in seconds.

    The step deadline is the engine's per-tier ``WorkflowEngine._step_timeout()`` (``ctx.step_time_remaining``),
    or the same per-tier agent base when no engine drives the step. ``time_left`` is that deadline less
    ``_REVIEW_DEADLINE_RESERVE_SECONDS``, floored at zero, and is the figure the prompt states. Under a deadline
    capped by the runaway guard the call is given more than the deadline, so the engine's outer timeout fires
    first and routes the run to the resumable PAUSED path.
    """
    remaining = ctx.step_time_remaining
    if remaining is None:
        agent = ctx.config.agent
        remaining = tier_timeout(ctx.complexity, agent.step_timeout_normal, agent.step_timeout_complex)
    time_left = max(0, int(remaining) - _REVIEW_DEADLINE_RESERVE_SECONDS)
    if ctx.step_deadline_is_runaway:
        return time_left, max(1, int(remaining) + _REVIEW_DEADLINE_RESERVE_SECONDS)
    return time_left, max(1, time_left)


def _fast_check_cmd(ctx: ExecutionContext) -> str:
    """The project's fast check command, as /review's Step 7 renders it (``fast_check_cmd``, else the full check)."""
    from sova.commands.templates import build_variables

    return build_variables(ctx.config)["fast_check_cmd"]


def autonomous_run_limits(time_left: int, fast_check_cmd: str) -> str:
    """The ``## Autonomous Run Limits`` block /review reads in an autonomous run (interactive runs never get it)."""
    return (
        "## Autonomous Run Limits\n"
        f"About {time_left}s remain in this step; the review is stopped when they run out.\n"
        "- Do not run a full browser or E2E suite (Playwright, Cypress, Selenium or similar).\n"
        f"- Run only the browser tests this branch added or changed, plus the fast check, `{fast_check_cmd}`.\n"
        "- Rerun a test that fails and then passes at most once."
    )


async def _has_uncommitted_changes(ctx: ExecutionContext) -> bool | None:
    """True when the worktree has tracked or untracked changes, None when git status could not be read."""
    status = await run("git", "status", "--porcelain", cwd=ctx.working_dir)
    if not status.success:
        return None
    return bool(status.stdout.strip())


async def _head_sha(ctx: ExecutionContext) -> str:
    """The worktree's HEAD commit, or "" when git could not read it."""
    try:
        head = await run("git", "rev-parse", "HEAD", cwd=ctx.working_dir)
    except OSError:  # a worktree that does not exist (yet) has no HEAD
        return ""
    return head.stdout.strip() if head.success else ""


async def _head_subject(ctx: ExecutionContext) -> str:
    """The subject of the worktree's HEAD commit, or "" when git could not read it."""
    subject = await run("git", "log", "-1", "--format=%s", cwd=ctx.working_dir)
    return subject.stdout.strip() if subject.success else ""


async def _restore_handoff_checks(ctx: ExecutionContext) -> None:
    """Take develop's green check back on a resume of this step's own partial-work handoff.

    The resumed run skips develop, so ``develop_checks_passed`` starts False. The handoff's HEAD is develop's
    green work plus the one unvalidated fix the handoff named and the operator checked before resuming, so the
    check is trusted again only while HEAD is still that commit: a branch moved since then was never validated.
    """
    if ctx.develop_checks_passed or not ctx.self_review_handoff_head:
        return
    head = await _head_sha(ctx)
    dirty = await _has_uncommitted_changes(ctx)
    # Edits the operator left uncommitted were never validated either, so they void the trust (an unreadable
    # status does too: the check is only taken back on evidence).
    trusted = head == ctx.self_review_handoff_head and dirty is False
    log.info(
        "step.self_review.handoff_resume",
        trusted=trusted,
        head=head,
        handoff_head=ctx.self_review_handoff_head,
        dirty=dirty,
    )
    ctx.develop_checks_passed = trusted


def _review_failure_evidence(ctx: ExecutionContext) -> str:
    """The evidence block for ``/review``, or "" when the prompt guard would reject the review because of it."""
    block = failure_evidence_for_prompt(ctx.test_failure_evidence)
    if block and guard_hit(block, security=ctx.config.security) is not None:
        log.warning("step.self_review.evidence_withheld", reason="prompt_guard")
        return ""
    return block


class SelfReviewStep(BaseStep):
    name = "self_review"
    TASK_TYPE = "self_review"
    requires_tools = True
    agent_outside_sandbox = True  # the recipe fetches the base branch first

    def __init__(self) -> None:
        # HEAD when the current attempt began: tells a partial-work commit this attempt made from an older one.
        self._start_head = ""

    async def execute(self, ctx: ExecutionContext) -> StepResult:
        await _restore_handoff_checks(ctx)
        self._start_head = await _head_sha(ctx)
        time_left, timeout = _review_time_budget(ctx)
        log.info("step.self_review", cwd=str(ctx.working_dir), timeout=timeout, time_left=time_left)

        # The reviewer grades the PR against the issue's Acceptance Criteria, so the self-review checks them too;
        # without them /review still reviews the whole branch, as the limits block does not narrow its scope.
        try:
            criteria = issue_criteria_for_prompt(ctx, purpose=REVIEW_PURPOSE).strip()
            evidence = _review_failure_evidence(ctx)
            limits = autonomous_run_limits(time_left, _fast_check_cmd(ctx))
            args = "\n\n".join(part for part in (criteria, evidence, limits) if part)
            result = await dispatch_command(
                self,
                "/review",
                args=args,
                model=ctx.resolved_model or ctx.config.agent.model,
                fallback_model=ctx.get_cli_fallback_model(),
                task_type=ctx.routing_task_type(self.TASK_TYPE),
                cwd=ctx.working_dir,
                max_budget_usd=ctx.config.agent.max_budget - ctx.cost_usd,
                timeout=timeout,
                ctx=ctx,
            )
            ctx.add_usage(result)
            # The handoff was consumed: a stale head must not ride into the stored assessment of later runs.
            ctx.self_review_handoff_head = ""
            return StepResult(success=True, summary="Self-review completed", cost_usd=result.cost_usd)
        except LLMTimeoutError as exc:
            return await self._timeout_result(ctx, exc, budget_seconds=timeout)
        except RuntimeError as exc:
            return StepResult(success=False, summary=_SELF_REVIEW_FAILED, error=str(exc))

    async def _timeout_result(self, ctx: ExecutionContext, exc: LLMTimeoutError, *, budget_seconds: int) -> StepResult:
        """Hand off a timed-out review's uncommitted edits as partial work, or fail as before.

        Only after a green develop with edits left in the worktree: the reviewer was then fixing work that had
        passed its checks, so the edits are committed and the run stops in a handoff naming the unvalidated fix.
        A clean worktree, a develop whose checks did not pass, or a partial-work commit that did not land keeps
        the failed outcome: a handoff must never report work that was not committed.
        """
        failed = StepResult(
            success=False,
            summary=_SELF_REVIEW_FAILED,
            error=f"self_review_llm_timeout (budget {budget_seconds}s): {exc}",
        )
        if not ctx.develop_checks_passed:
            log.warning(_TIMEOUT_EVENT, partial_work=False, reason="develop_checks_not_passed")
            return failed
        dirty = await _has_uncommitted_changes(ctx)
        if not dirty:
            reason = "clean_worktree" if dirty is False else "git_status_failed"
            log.warning(_TIMEOUT_EVENT, partial_work=False, reason=reason)
            return failed
        try:
            committed = await preserve_step_partial_work(ctx, self.name)
        except Exception as preserve_exc:  # noqa: BLE001 (a failed commit must not replace the attributable timeout)
            log.error("step.self_review.partial_work_failed", error=str(preserve_exc), exc_info=True)
            committed = False
        if not committed:
            log.error(_TIMEOUT_EVENT, partial_work=False, reason="partial_work_commit_failed")
            failed.summary = with_partial_work_block(ctx, _SELF_REVIEW_FAILED)
            return failed
        log.warning(_TIMEOUT_EVENT, partial_work=True, timeout=budget_seconds)
        handoff = await self._partial_work_handoff(ctx, budget_seconds=budget_seconds)
        handoff.partial_work = True
        return handoff

    async def hard_timeout_result(self, ctx: ExecutionContext, *, partial_work: bool) -> StepResult | None:
        """Hand off the partial work left behind when the step deadline cancelled this step.

        Reached when the /review call, this step's own commit (a slow commit hook) or its handoff write outlived
        the deadline. The engine's own commit (*partial_work*) or a commit this attempt already made before the
        cancellation (HEAD past the attempt's start with the partial-work subject, which leaves the engine nothing
        to commit) then stops, for a green develop, in the same handoff as an inner timeout.
        """
        if not ctx.develop_checks_passed:
            return None
        if not partial_work and not await self._committed_partial_work(ctx):
            return None
        budget_seconds = ctx.step_deadline_seconds or 0
        log.warning("step.self_review.hard_timeout", partial_work=True, timeout=budget_seconds)
        handoff = await self._partial_work_handoff(ctx, budget_seconds=budget_seconds)
        handoff.partial_work = True
        return handoff

    async def _committed_partial_work(self, ctx: ExecutionContext) -> bool:
        """True when this attempt's own timeout handler committed partial work before the step was cancelled."""
        head = await _head_sha(ctx)
        if not head or head == self._start_head:
            return False
        return (await _head_subject(ctx)).endswith(_PARTIAL_WORK_SUBJECT_SUFFIX)

    async def _partial_work_handoff(self, ctx: ExecutionContext, *, budget_seconds: int) -> StepResult:
        """Stop the run awaiting the operator, naming the uncommitted fix the review left behind."""
        head = await _head_sha(ctx)
        label = ctx.display_label
        branch = ctx.branch_name or "the branch"
        summary = (
            f"Self-review of {label} timed out after {budget_seconds}s with an uncommitted fix. The fix is committed "
            f"as partial work on {branch} and has not been validated: nothing ran the fast check on it. "
            "Check the commit, then resume the run to review it again."
        )
        result, persisted = await persist_step_handoff(
            ctx,
            HandoffSpec(
                role="developer",
                phase="self_review",
                summary=summary,
                agent_summary=f"Self-review timed out; its uncommitted fix is committed as partial work on {branch}",
                next_action="resume",
                needs_human=True,
                human_message=summary,
                actions=(),
                notification_message=f"Self-review of {label} timed out, its unvalidated fix awaits you",
                notification_subtitle=f"Developer paused {label}",
                result_summary=summary,
                awaiting_approval=True,
            ),
        )
        # The HEAD the operator checks before resuming, persisted so the resume can trust develop's check again.
        # Set only once a handoff record landed: a step cancelled mid-write, or one whose writes both failed,
        # leaves no handoff naming the commit, so a resume must not trust develop's check on it.
        if persisted:
            ctx.self_review_handoff_head = head
        else:
            log.warning("step.self_review.handoff_not_persisted", head=head)
        return result

    async def validate_output(self, ctx: ExecutionContext) -> GateCheckResult:
        """Gate: changes or commits must still exist after review."""
        log_result = await run("git", "log", f"{ctx.base_branch}..HEAD", "--oneline", cwd=ctx.working_dir)
        has_commits = bool(log_result.success and log_result.stdout.strip())

        diff_result = await run("git", "diff", "--stat", "HEAD", cwd=ctx.working_dir)
        staged = await run("git", "diff", "--cached", "--stat", cwd=ctx.working_dir)
        untracked = await run("git", "ls-files", "--others", "--exclude-standard", cwd=ctx.working_dir)
        has_changes = bool(
            (diff_result.success and diff_result.stdout.strip())
            or (staged.success and staged.stdout.strip())
            or (untracked.success and untracked.stdout.strip())
        )

        if has_commits or has_changes:
            return GateCheckResult(passed=True)
        return GateCheckResult(passed=False, reason="All commits and changes lost during review")

    async def can_skip(self, ctx: ExecutionContext) -> bool:
        if self.name in ctx.completed_steps or not ctx.config.review.enabled:
            return True
        if ctx.resource_remaining_fraction < BUDGET_SKIP_OPTIONAL_THRESHOLD:
            log.warning("step.self_review.budget_skip", fraction=ctx.resource_remaining_fraction)
            return True
        return False
