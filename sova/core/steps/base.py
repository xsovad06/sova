"""Base step abstraction with gate checks.

Every workflow step inherits from BaseStep and implements:
- execute(): do the work
- validate_output(): structural gate check (fast); a step with nothing to
  check sets ``no_artifact = True`` instead, and any other step that does not
  override it fails its gate
- verify_output(): heavyweight verification (optional, e.g. test suite)
- can_skip(): should this step be skipped for this context?
"""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from dataclasses import dataclass
from decimal import Decimal
from typing import TYPE_CHECKING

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
    # Set by WorkflowEngine._run_step_with_timeout when a step is aborted
    # because the runaway wall-clock deadline (not the step's own configured
    # timeout) expired mid-execution. Routes the failure through the same
    # PAUSED + failure_type="runaway_guard" path as the pre-step guard check,
    # instead of the generic FAILED/step_hard_timeout path.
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
    # True when this step edits the working tree and therefore needs a real
    # coding-agent runtime (sova.ipc.runtime.AgentRuntime), not a text-only
    # LLMProvider. Steps that set this must dispatch through
    # sova.core.agent_dispatch.dispatch_command() rather than calling
    # sova.llm.client.invoke_command() directly, so a text-only provider
    # fails fast instead of silently producing a no-op text response.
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
        """Heavyweight verification pass after the structural gate passes.

        Override in subclasses that need expensive verification (e.g., running
        the full test suite). The default is a passing no-op, but it stays a
        coroutine (python:S7503 accepted exception, issue #1193): every
        caller awaits it polymorphically through the ABC, and real overrides
        (e.g. ValidateStep) do await inside their body.
        """
        return GateCheckResult(passed=True)

    async def hard_timeout_result(  # noqa: RUF029  # NOSONAR(S7503)
        self, ctx: ExecutionContext, *, partial_work: bool
    ) -> StepResult | None:
        """The outcome of an engine hard timeout after the engine preserved the worktree, or None.

        None (the default) keeps the engine's ``step_hard_timeout`` failure. The engine calls it only for a
        timeout of the step's own deadline (never a runaway-guard one, which pauses the run), outside the expired
        deadline. *partial_work* is True when the engine committed the worktree; it is False when nothing was
        left to commit, which a step that committed for itself before the cancellation must tell apart. Stays a
        coroutine for the same polymorphic-await reason as verify_output() above.
        """
        return None

    async def can_skip(self, ctx: ExecutionContext) -> bool:  # noqa: RUF029  # NOSONAR(S7503)
        """Whether this step can be skipped for the given context.

        Default: skip if this step already passed in a prior run (resume).
        Override in subclasses for additional skip logic. Stays a coroutine
        (python:S7503 accepted exception, issue #1193) for the same
        polymorphic-await reason as verify_output() above.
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

    Shared by ``ValidateStep`` and ``MonitorCIStep``, whose fix loops make the
    identical decision (issue #780): attempt 1 carries its ``task_type`` so a
    configured ``llm.routing[task_type]`` cheap model gets exactly one try,
    and every later attempt drops the task type so the step falls back to the
    model the rest of the developer pipeline uses.

    The model returned is always the step's dev model; dropping the task type
    is what changes which model actually runs, because
    ``client.prepare_invocation()`` resolves a configured route *ahead* of the
    passed model. Attempt 1 goes through ``ctx.routing_task_type()`` rather
    than passing *task_type* straight through, so a model fallback already in
    flight is not pinned back to the route that step-level retry is trying to
    escape.

    The escalation is recorded on ``ctx.step_model_selection_reason`` (step
    scoped, so it cannot relabel a later step's CostRecord) only when attempt
    1 is observed to have actually run a different model: ``ctx.routed_spend``
    is populated by ``ctx.add_usage()`` only when a routed call's reported
    model differed from ``resolved_model``, so gating on it (rather than on
    config alone) avoids a false escalation record in every case where
    config named a route but attempt 1 ran the dev model anyway: the default
    empty ``llm.routing``; a fallback in flight suppressing the route; a
    route ``_ensure_task_type_model_compatible()`` already found the runtime
    could not honour and swapped back to the dev model; a runtime whose
    ``honours_model_override`` is False (e.g. Codex), which never applies the
    route in the first place; and a route that pins back to ``agent.model``
    (same model, different spelling).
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

    Non-``None`` only when *result* itself reports ``routed_task_type_model``:
    ``sova.core.agent_dispatch`` sets that field from the same freshly loaded
    config the dispatch actually used, only when a configured route for
    *task_type* survived both the runtime-compatibility check and any
    role-level runtime pin (issue #780). Reading it here rather than
    re-deriving the answer from ``ctx.config.llm.routing`` (the run-start
    snapshot) means a mid-run ``llm.routing`` edit is reflected identically to
    how dispatch itself saw it, and a route the dispatch swapped back to the
    dev model, or one that merely pins to it under a different spelling,
    never gets split off into its own CostRecord (issue #780 review).
    """
    if attempt_task_type is None or result.routed_task_type_model is None:
        return None
    return f"task_type:{task_type} fix attempt 1 routed to {result.routed_task_type_model}"


async def trigger_coderabbit_review(ctx: ExecutionContext, pr_number: int | None, *, step: str) -> None:
    """Post ``@coderabbitai review`` on the PR when ``external_reviews.coderabbit.trigger_review`` is on.

    Fail-open and never retried: CodeRabbit allows one manual review an hour, so a failed post is only logged.
    A context with no PR number is a clean skip, not a failed post.
    """
    if not ctx.config.external_reviews.coderabbit.trigger_review:
        return
    if pr_number is None:
        log.info("step.trigger_coderabbit_skipped", step=step, reason="no_pr_number")
        return
    log.info("step.trigger_coderabbit", step=step, pr=pr_number)
    try:
        await ctx.adapter.post_pr_comment(pr_number, "@coderabbitai review")
    except Exception:  # noqa: BLE001 (adapter raises AdapterError/ValueError too; stay fail-open)
        log.warning("step.trigger_coderabbit_failed", step=step, pr=pr_number, exc_info=True)


def with_partial_work_block(ctx: ExecutionContext, summary: str) -> str:
    """Append why the partial-work commit was skipped (``ctx.partial_work_blocked``) to a timeout *summary*.

    Shared by ``WorkflowEngine``'s outer step timeout and ``DevelopStep``'s own initial-call timeout, so both
    carry the reason into the stored summary the recovery command reads.
    """
    blocked = ctx.partial_work_blocked
    return f"{summary}. Partial work was not committed: {blocked}" if blocked else summary


async def preserve_step_partial_work(ctx: ExecutionContext, step_name: str) -> bool:
    """Stage and commit the worktree's changes after *step_name* timed out, so partial work is not lost.

    Shared by ``WorkflowEngine``'s outer step timeout and a step that catches its own LLM call's
    ``LLMTimeoutError`` (``DevelopStep``), so both commit the same way. Returns True if partial work was
    committed. No-op before a worktree exists: ``ctx.working_dir`` falls back to ``project_dir`` in that
    window, and staging there could capture the operator's own uncommitted edits on whatever branch they
    have checked out in the primary checkout. Also a no-op when ``ctx.partial_work_blocked`` is set: the
    step could not put the branch back, and a commit now would record the PR on top of that broken base.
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
        f"{step_name} (timeout)",
        commit_type=resolve_default_type(commit.types, preferred="chore"),
        scope=resolve_default_scope(commit.scopes),
        config=ctx.config,
    )
