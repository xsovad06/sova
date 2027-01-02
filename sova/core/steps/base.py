"""Base step abstraction with gate checks.

A step implements execute() and validate_output(), a fast structural gate that fails closed unless it is overridden or
the step sets ``no_artifact = True``. verify_output() is for heavy checks such as a test suite, can_skip() decides
whether the step runs at all (docs/architecture/step-gate-checks.md).
"""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from dataclasses import dataclass
from decimal import Decimal
from typing import TYPE_CHECKING, Literal

from sova.core.coderabbit_requests import REVIEW_COMMENT, forget_request, queue_review_request
from sova.core.context import ExecutionContext, TokenUsage
from sova.utils.logging import get_logger

if TYPE_CHECKING:
    from sova.ipc.handoff import HandoffAction
    from sova.llm.models import LLMResult

log = get_logger(component="step.base")

# Longest silence inside one poll interval, well under the watchdog's default watchdog.no_output_kill_minutes (25).
_HEARTBEAT_INTERVAL_SECONDS = 300


@dataclass
class StepResult:
    """Outcome of a step execution."""

    success: bool
    summary: str
    error: str | None = None
    cost_usd: Decimal = Decimal("0")
    awaiting_approval: bool = False
    handoff_actions: list[HandoffAction] | None = None
    partial_work: bool = False
    # Set by WorkflowEngine from the context delta, not by steps themselves.
    usage: TokenUsage | None = None
    # Set by WorkflowEngine when the run's wall-clock deadline, not the step's own timeout, ended the step: the run is
    # then PAUSED as "runaway_guard" instead of FAILED.
    runaway_triggered: bool = False
    # Set by a step whose failure a retry or a fallback-model hop would only repeat or worsen (the tracker holds
    # state the step could not repair). WorkflowEngine._handle_step_failure_result maps it to "non_retryable".
    non_retryable: bool = False
    # The notice for an approval pause, when the step has one richer than ``summary`` (SpecStep: "Spec for #42
    # ready for review ..."). WorkflowEngine._handle_step_approval sends the pause's only notification and prefers it.
    notification_message: str | None = None


@dataclass
class GateCheckResult:
    """Outcome of a post-step validation gate."""

    passed: bool
    reason: str | None = None


class BaseStep(ABC):
    """Abstract base for all workflow steps."""

    name: str = ""
    max_retries: int = 0
    # Routing category for llm.routing lookups, empty when the step is not
    # routable. Steps pass it to the LLM call via ctx.routing_task_type().
    TASK_TYPE: str = ""
    # True when this step edits the working tree, and so needs an AgentRuntime. Such a step must dispatch through
    # sova.core.agent_dispatch, never sova.llm.client: a text-only provider would answer with text and change nothing.
    requires_tools: bool = False
    # True when this step's agent commits, or needs the network: neither works inside the sandbox agent.sandbox starts.
    agent_outside_sandbox: bool = False
    # True when this step's agent keeps skills and the default tools instead of the lean pipeline-step start.
    agent_keeps_full_toolset: bool = False
    # True when this step leaves no artefact a gate could check (a best-effort side effect, a read, a handoff).
    # Every other step must override validate_output(): the default fails closed, so a new step cannot inherit
    # a silent pass.
    no_artifact: bool = False

    @abstractmethod
    async def execute(self, ctx: ExecutionContext) -> StepResult:
        """Execute the step and return a result."""

    async def validate_output(self, ctx: ExecutionContext) -> GateCheckResult:  # noqa: RUF029  # NOSONAR(S7503)
        """Validate that the step produced acceptable output.

        Passes only for a step that declares ``no_artifact``; a step with an artefact overrides this with a real
        check. Stays a coroutine for the same polymorphic-await reason as verify_output() below.
        """
        if self.no_artifact:
            return GateCheckResult(passed=True)
        return GateCheckResult(
            passed=False, reason=f"Step {self.name!r} has no output gate and does not declare no_artifact"
        )

    async def verify_output(self, ctx: ExecutionContext) -> GateCheckResult:  # noqa: RUF029  # NOSONAR(S7503)
        """Heavyweight verification pass after the structural gate passes, such as the full test suite.

        A coroutine although the default awaits nothing: callers await it through the base class (#1193).
        """
        return GateCheckResult(passed=True)

    async def can_skip(self, ctx: ExecutionContext) -> bool:  # noqa: RUF029  # NOSONAR(S7503)
        """Whether this step can be skipped; by default when it already passed in a prior run (resume).

        A coroutine for the same reason as verify_output().
        """
        return self.name in ctx.completed_steps

    @staticmethod
    def _write_heartbeat(ctx: ExecutionContext, message: str) -> None:
        """Write a progress line, so the watchdog's no-output check does not read a polling wait as a hang.

        Call it only from the wait loop's own iterations, never from a separate timer: a loop that really hangs
        must fall silent and be stopped.
        """
        if ctx.output_writer is not None:
            ctx.output_writer.write_line(message)

    async def _sleep_between_polls(
        self, ctx: ExecutionContext, poll_interval: int, *, label: str, elapsed: int, max_wait: int, progress: str
    ) -> None:
        """Sleep one poll interval, with a heartbeat at its start and every ``_HEARTBEAT_INTERVAL_SECONDS`` in it.

        The poll interval is an operator setting with no upper bound, so one heartbeat per poll is not enough to
        keep a waiting run visibly alive.
        """
        slept = 0
        while slept < poll_interval:
            self._write_heartbeat(ctx, f"{label}: {elapsed + slept}s/{max_wait}s elapsed, {progress}")
            chunk = min(poll_interval - slept, _HEARTBEAT_INTERVAL_SECONDS)
            await asyncio.sleep(chunk)
            slept += chunk


def resolve_fix_attempt_route(ctx: ExecutionContext, task_type: str, attempt: int) -> tuple[str | None, str | None]:
    """Return the ``(model, task_type)`` pair a fix-loop attempt should dispatch with.

    Attempt 1 carries its ``task_type``, so a configured cheap route gets exactly one try; later ones drop it and run on
    the dev model, which a route would otherwise outrank. Attempt 1 goes through ``ctx.routing_task_type()``, so a model
    fallback in flight is not pinned back to the route it is escaping.

    The escalation is recorded (step-scoped) only when ``ctx.routed_spend`` shows that attempt 1 really ran another
    model: a configured route may not have taken effect (docs/architecture/fix-loop-one-cheap-try.md).
    """
    dev_model = ctx.resolved_model or ctx.config.agent.model
    routed_task_type = ctx.routing_task_type(task_type)
    if attempt <= 1:
        return dev_model, routed_task_type

    if ctx.routed_spend:
        log.info("step.escalate_to_dev_model", task_type=task_type, attempt=attempt, model=dev_model)
        ctx.step_model_selection_reason = (
            f"task_type:{task_type} fix attempt {attempt - 1} failed, escalated to dev model {dev_model}"
        )
    return dev_model, None


def fix_attempt_routed_reason(result: LLMResult, task_type: str, attempt_task_type: str | None) -> str | None:
    """Return the ``routed_reason`` a fix-loop attempt passes to ``ctx.add_usage()``, or ``None``.

    Read from *result*, where the dispatch recorded whether the route took effect, not from ``ctx.config.llm.routing``:
    that is the run-start snapshot, and a route swapped back to the dev model must not get a CostRecord of its own.
    """
    if attempt_task_type is None or result.routed_task_type_model is None:
        return None
    return f"task_type:{task_type} fix attempt 1 routed to {result.routed_task_type_model}"


async def trigger_coderabbit_review(ctx: ExecutionContext, pr_number: int | None, *, step: str) -> None:
    """Ask CodeRabbit to review the PR when ``external_reviews.coderabbit.trigger_review`` is on.

    The request is stored for the server to post when a review slot is free, or posted here when nothing stores it
    (``queue_review_request()``). Fail-open: a failed post is only logged, and the run never waits for a slot.
    A context with no PR number is a clean skip, not a failed post.
    """
    if not ctx.config.external_reviews.coderabbit.trigger_review:
        return
    if pr_number is None:
        log.info("step.trigger_coderabbit_skipped", step=step, reason="no_pr_number")
        return
    if await queue_review_request(ctx.config, pr_number, project_dir=ctx.project_dir):
        return
    log.info("step.trigger_coderabbit", step=step, pr=pr_number)
    try:
        await ctx.adapter.post_pr_comment(pr_number, REVIEW_COMMENT)
    except Exception:  # noqa: BLE001 (adapter raises AdapterError/ValueError too; stay fail-open)
        log.warning("step.trigger_coderabbit_failed", step=step, pr=pr_number, exc_info=True)
        return
    # A request stored while a server was running would ask for a second review.
    await forget_request(ctx.config, pr_number, project_dir=ctx.project_dir)


def with_partial_work_block(ctx: ExecutionContext, summary: str) -> str:
    """Append why the partial-work commit was skipped (``ctx.partial_work_blocked``) to a timeout *summary*.

    Shared by ``WorkflowEngine``'s outer step timeout and ``DevelopStep``'s own initial-call timeout, so both
    carry the reason into the stored summary the recovery command reads.
    """
    blocked = ctx.partial_work_blocked
    return f"{summary}. Partial work was not committed: {blocked}" if blocked else summary


async def preserve_step_partial_work(
    ctx: ExecutionContext, step_name: str, *, cause: Literal["timeout", "failed"] = "timeout"
) -> bool:
    """Stage and commit the worktree's changes after *step_name* timed out or failed; True when something was committed.

    No-op before a worktree exists: ``ctx.working_dir`` is then ``project_dir``, and staging there could capture the
    operator's own uncommitted edits in the primary checkout. Also a no-op when ``ctx.partial_work_blocked`` is set: the
    step could not put the branch back, and a commit now would sit on that broken base.
    """
    if ctx.worktree_dir is None:
        return False
    if ctx.partial_work_blocked:
        log.error("workflow.partial_work.blocked", step=step_name, reason=ctx.partial_work_blocked)
        return False

    from sova.core.steps.commit_convention import resolve_default_scope, resolve_default_type
    from sova.git.worktree import preserve_partial_work

    commit = ctx.config.commit
    return await preserve_partial_work(
        ctx.worktree_dir,
        f"{step_name} ({cause})",
        run_id=ctx.task_run_id,
        step_name=step_name,
        commit_type=resolve_default_type(commit.types, preferred="chore"),
        scope=resolve_default_scope(commit.scopes),
        config=ctx.config,
    )
