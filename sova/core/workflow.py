"""Workflow engine: drives the state machine for a single task.

The WorkflowEngine coordinates step execution, gate checks, retries,
and DB persistence. It is the heart of the orchestrator.

Key responsibilities:
- Create/update TaskRun records in the database
- Record StepExecution for every step
- Record FailureRecord on failures (gate check or exception)
- Enforce budget limits
- Track total cost across all steps
"""

from __future__ import annotations

import asyncio
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from sova.core.context import (
    ADDRESS_CYCLE_KEY,
    COMPLEXITY_KEY,
    RENDERED_PATHS_KEY,
    TEST_FAILURE_EVIDENCE_KEY,
    ExecutionContext,
    TokenUsage,
)
from sova.core.output import PRUNED_COMPLETED_STEPS_KEY, OutputWriter
from sova.core.pre_push_review import PRE_PUSH_REVIEW_KEY
from sova.core.state import TASK_RUN_TERMINAL, TaskStatus
from sova.core.step_limit import STEP_LIMIT_KEY, StepLimit
from sova.core.steps import resumed_steps
from sova.core.steps.base import (
    BaseStep,
    GateCheckResult,
    StepResult,
    preserve_step_partial_work,
    with_partial_work_block,
)
from sova.db.models import (
    FAILURE_ANNOUNCED_KEY,
    FINISH_ANNOUNCED_KEY,
    PAUSE_ANNOUNCED_KEY,
    CostRecord,
    FailureRecord,
    StepExecution,
    TaskRun,
)
from sova.db.session import get_session, redact_database_url
from sova.ipc.codex_recovery import (
    lock_codex_sessions,
    mark_recorded,
    reconcile_codex_spawns_safely,
    settle_session_writes,
    write_run_cost,
)
from sova.ipc.notifications import NotificationKind, drain_notifications, notify
from sova.llm.client import running_role, start_call_counter
from sova.llm.errors import is_billing_failure, is_configuration_failure
from sova.llm.models import CostSource
from sova.utils.logging import get_logger

log = get_logger(component="workflow")


# Delegation alias: sova.llm.errors owns both the pattern table and the typed
# isinstance dispatch. The exception form is forward-looking: steps stringify
# exceptions into StepResult.error before this ever runs, so the pattern table
# stays the classifier that actually fires today.
_is_billing_failure = is_billing_failure
_is_configuration_failure = is_configuration_failure

# Prefix sova.llm.client raises a plain RuntimeError with when
# runaway.max_llm_calls is already exhausted at the invocation boundary (see
# _check_runaway_call_limit), matching _check_runaway_guard's own message
# format. Detected here the same way billing failures are: by the time a step
# raises through to WorkflowEngine, the exception has already been
# stringified into StepResult.error.
_RUNAWAY_GUARD_PREFIX = "Runaway guard:"


def _is_runaway_failure(error: str | None) -> bool:
    """Return True if *error* is a runaway-guard failure raised through the LLM call boundary."""
    return bool(error) and error.startswith(_RUNAWAY_GUARD_PREFIX)


# Maps step names to the TaskStatus they represent while executing
_STEP_STATUS_MAP: dict[str, TaskStatus] = {
    "sync": TaskStatus.PENDING,
    "assess": TaskStatus.ASSESSING,
    "create_worktree": TaskStatus.IN_PROGRESS,
    "develop": TaskStatus.DEVELOPING,
    "commit": TaskStatus.COMMITTING,
    "validate": TaskStatus.COMMITTING,
    "review": TaskStatus.REVIEWING,
    "revalidate": TaskStatus.COMMITTING,
    "rebase": TaskStatus.ADDRESSING_REVIEW,
    "push": TaskStatus.PUSHING,
    "create_pr": TaskStatus.PR_CREATED,
    "monitor_ci": TaskStatus.CI_MONITORING,
    "address_review": TaskStatus.ADDRESSING_REVIEW,
    "handoff_to_reviewer": TaskStatus.DONE,
    "handoff_to_user": TaskStatus.DONE,
}


@dataclass
class StepRecord:
    """In-memory record of a single step execution."""

    step_name: str
    status: str  # "done", "failed", "skipped"
    result: StepResult | None = None
    gate: GateCheckResult | None = None
    duration_ms: int = 0
    retries: int = 0
    step_exec_id: int | None = None
    # Cumulative attempts at this step across every pass through
    # _execute_with_retries' outer fallback-switch loop, not just the current
    # model's inner retry loop. The record is reused across fallback switches,
    # so this persists where `retries` (reset per model) does not.
    total_attempts: int = 0


@dataclass
class WorkflowResult:
    """Final result of a workflow execution."""

    success: bool
    final_status: TaskStatus
    task_run_id: int | None = None
    steps_completed: int = 0
    steps_failed: int = 0
    steps_skipped: int = 0
    total_cost_usd: Decimal = Decimal("0")
    error: str | None = None
    step_records: list[StepRecord] = field(default_factory=list)


class WorkflowEngine:
    """Drives a sequence of steps for a single task run.

    Creates TaskRun, StepExecution, and FailureRecord DB entries
    as steps execute so the dashboard can observe progress in real time.
    """

    def __init__(self, *, steps: list[BaseStep], ctx: ExecutionContext) -> None:
        self._steps = steps
        self._ctx = ctx
        ctx.pipeline_step_names = tuple(step.name for step in steps)
        if ctx.completed_steps:
            review = ctx.pre_push_review
            ctx.completed_steps = resumed_steps(
                ctx.completed_steps,
                ctx.resume_step,
                ctx.pipeline_step_names,
                # A run with a PR never reviews before a push again, record or not.
                review_recorded=review is not None or ctx.pr_number is not None,
                fixes_recorded=review is None or not review.has_findings or review.decided,
            )
        self._task_run_id: int | None = None
        self._output_writer: OutputWriter | None = None
        self._run_started_at: float = 0.0
        # Strong references to the reconciles _reconcile_when_written() starts: the loop holds a task only weakly.
        self._late_reconciles: set[asyncio.Task[None]] = set()

    async def run(self) -> WorkflowResult:
        """Execute all steps in order, respecting gates and retries.

        Every LLM call the steps make runs as ``ctx.role``'s, so the client's model fallback chain uses that
        role's own fallbacks (``running_role()``), as the engine's own step fallback walk does.
        """
        with running_role(self._ctx.role):
            return await self._run()

    async def _run(self) -> WorkflowResult:
        # Set once, never re-stamped: the wall-clock guard must not be resettable
        # by re-entering run() on the same engine. The conditional is also what
        # lets a test preset the start to simulate an already-long-running pipeline
        # (time.monotonic() cannot be patched globally without breaking asyncio).
        if not self._run_started_at:
            self._run_started_at = time.monotonic()
            self._ctx.check_wait_seconds = 0.0
            # Fresh counter per run: a resumed run's own retry/fallback loops
            # must not inherit a stale count from whatever call happened to run
            # earlier in this process or asyncio task tree.
            start_call_counter()
        self._ctx.run_started_at = self._run_started_at
        if self._ctx.task_run_id is not None:
            self._task_run_id = self._ctx.task_run_id
            await self._adopt_task_run()
        else:
            self._task_run_id = await self._create_task_run()
            self._ctx.task_run_id = self._task_run_id

        self._output_writer = OutputWriter(self._ctx.project_dir, self._task_run_id)
        self._ctx.output_writer = self._output_writer
        self._output_writer.write_line(f"=== Workflow started: {self._ctx.display_label}, role={self._ctx.role} ===")
        await self._output_writer.flush()

        result = WorkflowResult(
            success=False,
            final_status=TaskStatus.PENDING,
            task_run_id=self._task_run_id,
        )

        await self._check_per_issue_budget(result)
        if result.error:
            return result

        log.info(
            "workflow.start",
            issue=self._ctx.issue_number or "",
            label=self._ctx.display_label,
            run_id=self._task_run_id,
        )

        for step in self._steps:
            if not await self._execute_step(step, result):
                return result

        await self._finalize(result)
        return result

    async def _execute_step(self, step: BaseStep, result: WorkflowResult) -> bool:
        """Execute a single pipeline step. Returns False to abort the pipeline."""
        # Check worktree existence before any step logic
        if self._ctx.worktree_dir is not None:
            if not self._ctx.worktree_dir.exists():
                error_msg = f"Worktree does not exist: {self._ctx.worktree_dir}"
                log.error("workflow.worktree_deleted", path=str(self._ctx.worktree_dir), step=step.name)
                result.final_status = TaskStatus.FAILED
                result.error = error_msg
                await self._write_output(f"FAILED: {error_msg}")
                await self._close_output()
                await self._record_failure(step.name, "worktree_deleted", error_msg)
                await self._update_task_run_status(TaskStatus.FAILED, error=error_msg)
                return False

        if self._ctx.is_budget_exceeded:
            log.warning("workflow.budget_exceeded", cost=str(self._ctx.cost_usd))
            result.final_status = TaskStatus.PAUSED
            result.error = f"Budget exceeded: ${self._ctx.cost_usd}"
            await self._write_output(f"PAUSED: {result.error}")
            await self._close_output()
            await self._record_failure(step.name, "budget_exceeded", result.error)
            await self._update_task_run_status(TaskStatus.PAUSED, error=result.error)
            await self._sync_task_run_context()
            return False

        if await self._check_runaway_guard(step, result):
            return False

        if await step.can_skip(self._ctx):
            log.info("workflow.step.skip", step=step.name)
            result.steps_skipped += 1
            result.step_records.append(StepRecord(step_name=step.name, status="skipped"))
            try:
                now = datetime.now(timezone.utc)
                await self._create_step_execution(
                    step.name,
                    status="skipped",
                    duration_ms=0,
                    started_at=now,
                    ended_at=now,
                )
            except Exception:  # noqa: BLE001 (non-fatal: DB bookkeeping failure must not abort the workflow)
                log.warning("workflow.step_exec.skip_create_failed", step=step.name, exc_info=True)
            return True

        await self._set_current_step(step.name)
        await self._write_output(f"\n--- Step: {step.name} ---")

        record = await self._execute_with_retries(step)
        result.step_records.append(record)

        if record.result and record.result.summary:
            await self._write_output(record.result.summary)

        if record.status == "runaway":
            await self._pause_for_runaway(step, record, result)
            return False

        if record.status == "failed":
            await self._handle_step_failure(step, record, result)
            return False

        result.steps_completed += 1
        result.total_cost_usd += record.result.cost_usd if record.result else Decimal("0")
        await self._sync_task_run_context()

        if record.result and record.result.awaiting_approval:
            await self._handle_step_approval(step, record, result)
            return False

        step_status = _STEP_STATUS_MAP.get(step.name)
        if step_status:
            result.final_status = step_status

        return True

    async def _handle_step_failure(self, step: BaseStep, record: StepRecord, result: WorkflowResult) -> None:
        """Handle a failed step: record failure, notify, close output."""
        result.steps_failed += 1
        result.error = record.result.error if record.result else "Unknown error"

        if record.gate and not record.gate.passed:
            result.final_status = TaskStatus.PAUSED
            result.error = record.gate.reason
            failure_type = "gate_check"
        else:
            result.final_status = TaskStatus.FAILED
            failure_type = "exception"

        # announced: the notify() below is this failure's push, and the dashboard's exit-time summary reads the
        # marker to avoid a second one. Only a run that ends "failed" carries it (a gate failure ends "paused"),
        # and any other path that writes "failed" leaves it unset and gets its push there.
        await self._record_failure(
            step.name,
            failure_type,
            result.error or "Unknown error",
            announced=result.final_status == TaskStatus.FAILED,
        )
        await self._update_task_run_status(result.final_status, error=result.error)
        await self._sync_task_run_context()

        await self._write_output(f"FAILED: {result.error}")
        await self._close_output()

        role_label = self._ctx.role.capitalize()
        project_name = self._ctx.project_dir.name
        label = self._ctx.display_label
        notify(
            self._ctx.config.notification,
            "SOVA",
            f"{project_name} | Step '{step.name}' failed: {result.error or 'Unknown error'}",
            kind=NotificationKind.FAILED,
            subtitle=f"{role_label} failed {label}",
            group=self._ctx.notification_group,
            **self._ctx.notification_item,
        )
        # The failure marker above already tells the dashboard not to announce it, so this push is the only one:
        # let it finish its retries before a short-lived `sova run` exits and asyncio.run() cancels it.
        if not await drain_notifications():
            log.warning("workflow.failure_notice_undrained", run_id=self._task_run_id)

        log.error(
            "workflow.step.failed",
            step=step.name,
            error=result.error,
            status=result.final_status,
        )

    async def _check_runaway_guard(self, step: BaseStep, result: WorkflowResult) -> bool:
        """Cost-independent runaway guard: wall-clock, step-count, and LLM call-count limits.

        Backstops the dollar-based budget checks (is_budget_exceeded,
        _check_per_issue_budget), which go blind against a provider that
        always reports cost_usd=0 (docs/model-selection-risk-assessment.md,
        R6). Each limit set to 0 disables that check. Returns True if the
        pipeline was paused and should abort.

        The LLM call count (sova.llm.client.get_call_count) is the limit that
        actually catches retry/fix loops burning calls inside a single step's
        execute() (MonitorCIStep's CI-fix loop, AddressReviewStep's consensus
        loop) without ever incrementing steps_completed: invisible to the
        step-count guard alone. Wall clock is scaled by task complexity (via
        sova.llm.complexity.complexity_multiplier, which _step_timeout no
        longer applies) so a legitimate EPIC run isn't paused by a limit sized
        for the default tier. ``steps_completed`` is
        bounded by ``len(self._steps)`` within a single run (retries produce one
        record, and the engine never loops), so ``max_run_steps`` is a ceiling
        for future longer pipelines rather than an active guard on today's
        16-step developer pipeline.

        A single ``failure_type="runaway_guard"`` is recorded for every trip
        (mirroring the single "budget_exceeded" type), with the specific
        dimension and its value carried in the message so downstream
        consumers (dashboard filters, retry classification) only need to match
        one value.
        """
        from sova.llm.client import get_call_count
        from sova.llm.complexity import complexity_multiplier

        runaway = self._ctx.config.runaway
        elapsed = self._run_elapsed_seconds()
        scaled_wall_clock = runaway.max_run_wall_clock_seconds * complexity_multiplier(self._ctx.complexity)
        call_count = get_call_count()

        if runaway.max_run_wall_clock_seconds and elapsed > scaled_wall_clock:
            message = (
                f"Runaway guard: wall clock exceeded {scaled_wall_clock:.0f}s "
                f"(base {runaway.max_run_wall_clock_seconds}s, elapsed {elapsed:.0f}s)"
            )
        elif runaway.max_run_steps and result.steps_completed >= runaway.max_run_steps:
            message = f"Runaway guard: step count exceeded {runaway.max_run_steps} steps"
        elif runaway.max_llm_calls and call_count >= runaway.max_llm_calls:
            message = f"Runaway guard: LLM call count exceeded {runaway.max_llm_calls} calls"
        else:
            return False

        await self._pause_run(step.name, "runaway_guard", message, result)
        return True

    async def _pause_run(self, step_name: str, failure_type: str, message: str, result: WorkflowResult) -> None:
        """Pause the run: record a failure, close output, and persist state.

        Shared by three trip points that must all produce the same PAUSED +
        failure_type="runaway_guard" contract: the pre-step check above, a
        step aborted mid-execution by the wall-clock deadline
        (``_run_step_with_timeout``), and step-attempt-limit exhaustion
        (``_try_step_with_retries``). Without a single helper, the latter two
        would fall through to ``_handle_step_failure``'s generic FAILED +
        "exception" path, which is indistinguishable from an ordinary bug.
        """
        log.warning("workflow.runaway_guard", message=message, step=step_name)
        result.final_status = TaskStatus.PAUSED
        result.error = message
        await self._write_output(f"PAUSED: {message}")
        await self._close_output()
        await self._record_failure(step_name, failure_type, message)
        await self._update_task_run_status(TaskStatus.PAUSED, error=message)
        await self._sync_task_run_context()

    async def _pause_for_runaway(self, step: BaseStep, record: StepRecord, result: WorkflowResult) -> None:
        """Pause the run for a runaway trip discovered inside the retry loop.

        Covers the two trip points ``_check_runaway_guard`` cannot see because
        they fire mid-attempt rather than between steps: a step aborted by the
        wall-clock deadline (``record.result.runaway_triggered``) and
        step-attempt-limit exhaustion (``runaway.max_step_attempts``). Both
        paths set ``record.status = "runaway"`` and stash the message on
        ``record.result.error`` before returning here.
        """
        message = (record.result.error if record.result else None) or f"Runaway guard tripped in step '{step.name}'"
        await self._pause_run(step.name, "runaway_guard", message, result)

    async def _handle_step_approval(self, step: BaseStep, record: StepRecord, result: WorkflowResult) -> None:
        """Handle a step requesting human approval: pause pipeline, notify.

        Two handoff patterns exist for steps that pause for approval:
        (A) Step calls write_step_handoff(ctx, HandoffSpec(..., awaiting_approval=True)) and writes its own
            handoff file. Return StepResult with awaiting_approval=True but no
            handoff_actions: the engine only sets DB status.
        (B) Step returns StepResult(awaiting_approval=True, handoff_actions=[...]) and lets
            the engine write the handoff file via _write_approval_handoff below.
        SpecStep uses pattern (A); generic approval steps use pattern (B). In both, the
        notification below is the pause's only one, on every channel.
        """
        result.final_status = TaskStatus.AWAITING_APPROVAL
        await self._write_output(f"AWAITING APPROVAL: {record.result.summary}")
        await self._update_step_execution_status(record.step_exec_id, TaskStatus.AWAITING_APPROVAL.value)
        await self._update_task_run_status(TaskStatus.AWAITING_APPROVAL)

        if record.result.handoff_actions:
            self._write_approval_handoff(step.name, record.result)

        await self._close_output()

        role_label = self._ctx.role.capitalize()
        project_name = self._ctx.project_dir.name
        label = self._ctx.display_label
        # The only announcement of this pause (a step's own handoff notice stays silent for it), so it carries the
        # step's own notice when it has one (SpecStep's names the spec and the open questions behind it). Otherwise
        # it says the run awaits approval, with the step's summary, which alone may not say so.
        summary = record.result.summary if record.result else ""
        detail = record.result.notification_message if record.result else None
        if not detail:
            detail = f"Step '{step.name}' awaiting approval" + (f": {summary}" if summary else "")
        notify(
            self._ctx.config.notification,
            "SOVA",
            f"{project_name} | {detail}",
            kind=NotificationKind.NEEDS_HUMAN,
            subtitle=f"{role_label} paused {label}",
            group=self._ctx.notification_group,
            **self._ctx.notification_item,
        )
        # The process exits right after a pause, and asyncio.run() cancels a send still queued, so the pause's sends
        # are awaited before the marker the dashboard's exit summary reads is written.
        await self._record_announced(PAUSE_ANNOUNCED_KEY, "workflow.pause_notice_not_delivered")

        log.info("workflow.step.awaiting_approval", step=step.name)

    async def _finalize(self, result: WorkflowResult) -> None:
        """Write final state after all steps complete successfully."""
        result.success = True
        result.final_status = TaskStatus.DONE
        await self._write_output(f"\n=== Workflow completed: ${result.total_cost_usd} ===")
        await self._close_output()
        await self._update_task_run_status(TaskStatus.DONE)
        await self._finalize_task_run()

        role_label = self._ctx.role.capitalize()
        project_name = self._ctx.project_dir.name
        label = self._ctx.display_label
        notify(
            self._ctx.config.notification,
            "SOVA",
            f"{project_name} | ${result.total_cost_usd}",
            kind=NotificationKind.FINISHED,
            subtitle=f"{role_label} finished {label}",
            group=self._ctx.notification_group,
            **self._ctx.notification_item,
        )
        await self._record_announced(FINISH_ANNOUNCED_KEY, "workflow.finish_notice_not_delivered")

        log.info("workflow.done", label=label, cost=str(result.total_cost_usd))

    async def _record_announced(self, key: str, undelivered_event: str) -> None:
        """Store *key* (``FINISH_ANNOUNCED_KEY`` or ``PAUSE_ANNOUNCED_KEY``) on the run once its notice was sent.

        The dashboard's exit summary reads it to skip announcing the same finish or pause again (#1663). Written
        only after ``notify()`` returned, so a crash between the status write and the notice costs a duplicate,
        never an outcome announced by nobody. The queued sends are awaited first, because ``asyncio.run()`` cancels
        a send still pending when the process exits: a send the wait did not see through leaves no marker (and logs
        *undelivered_event*), so the dashboard announces it. Best effort: a failed write leaves no marker, which
        also errs toward a duplicate.
        """
        if not await drain_notifications():
            log.warning(undelivered_event, run_id=self._task_run_id)
            return
        try:
            async with await get_session(self._ctx.project_dir) as session, session.begin():
                task_run = await session.get(TaskRun, self._task_run_id) if self._task_run_id is not None else None
                if task_run is not None:
                    task_run.assessment_json = {**(task_run.assessment_json or {}), key: True}
        except (OSError, RuntimeError, SQLAlchemyError):
            log.warning("workflow.announced_marker_write_failed", key=key, run_id=self._task_run_id, exc_info=True)

    async def _execute_with_retries(self, step: BaseStep) -> StepRecord:
        """Execute a step, retrying on failure up to max_retries.

        When all retries are exhausted with a billing/rate-limit failure,
        advances to the next model in the run's fallback chain (the role's own
        fallbacks when set, else ``agent.fallback_models``) and resets the
        retry counter.
        """
        record = StepRecord(step_name=step.name, status="pending")
        fallback_chain = self._ctx.fallback_chain

        while True:
            result = await self._try_step_with_retries(step, record)
            if result != "billing_exhausted":
                return record

            next_model = self._advance_fallback(fallback_chain)
            if next_model is None:
                log.warning(
                    "workflow.fallback.exhausted",
                    step=step.name,
                    chain=[self._ctx.config.agent.model, *fallback_chain],
                )
                record.status = "failed"
                return record

            log.info(
                "workflow.fallback.switch",
                step=step.name,
                from_model=self._ctx.resolved_model,
                to_model=next_model,
            )
            self._ctx.resolved_model = next_model
            self._ctx.model_selection_reason = f"fallback (billing failure) -> {next_model}"

    async def _try_step_with_retries(self, step: BaseStep, record: StepRecord) -> str:
        """Run the step retry loop for the current model.

        Returns:
            "done" if step succeeded, "failed" for non-billing failure,
            "billing_exhausted" if all retries failed with billing errors,
            "runaway" if a runaway guard tripped (attempt limit or a
            wall-clock/call-count deadline caught mid-attempt); never retried.
            A static configuration failure (_handle_step_failure_result's
            "non_retryable") is also never retried and is reported as
            "failed" here, the same terminal outcome a non-billing failure
            reaches after exhausting its retries, just without spending them.
        """
        attempts = 0
        max_attempts = step.max_retries + 1
        max_total_attempts = self._ctx.config.runaway.max_step_attempts
        last_was_billing = False

        while attempts < max_attempts:
            # Incremented here (per attempt, cumulative across every fallback
            # switch via _execute_with_retries' outer loop reusing `record`),
            # not in the outer loop: each billing_exhausted advance resets
            # `attempts` to 0 for the new model, so without a counter that
            # survives model switches a long fallback chain could retry a
            # single step an unbounded number of times. 0 disables the cap.
            if max_total_attempts and record.total_attempts >= max_total_attempts:
                message = f"Runaway guard: step '{step.name}' exceeded {max_total_attempts} attempts"
                log.warning(
                    "workflow.step.max_attempts_exceeded",
                    step=step.name,
                    total_attempts=record.total_attempts,
                    limit=max_total_attempts,
                )
                # Routed as a runaway trip (PAUSED), not a generic failure
                # (FAILED): an attempt-limit exhaustion is the runaway guard's
                # own contract, not an ordinary step bug, and must be
                # resumable the same way the pre-step wall-clock/call-count
                # checks are.
                record.result = StepResult(success=False, summary=message, error=message)
                record.status = "runaway"
                return "runaway"
            record.total_attempts += 1

            attempt_result = await self._execute_single_attempt(step, record, attempts)
            attempts += 1
            record.retries = attempts - 1

            if attempt_result == "continue":
                continue
            if attempt_result == "runaway":
                record.status = "runaway"
                return "runaway"
            if attempt_result == "done":
                record.status = "done"
                log.info("workflow.step.done", step=step.name, duration_ms=record.duration_ms)
                return "done"
            if attempt_result == "non_retryable":
                # Never retried and never counted toward last_was_billing: a
                # static configuration fault stays identical on every
                # attempt, so retrying (or walking agent.fallback_models via
                # "billing_exhausted") would only re-raise it for no benefit.
                record.status = "failed"
                return "failed"
            if attempt_result in ("failed", "billing_exhausted"):
                last_was_billing = attempt_result == "billing_exhausted"
                if attempts < max_attempts and attempt_result != "billing_exhausted":
                    log.info("workflow.step.retry", step=step.name, attempt=attempts)
                    continue
                record.status = "failed"
                return attempt_result

        record.status = "failed"
        return "billing_exhausted" if last_was_billing and self._has_fallback_models() else "failed"

    async def _execute_single_attempt(self, step: BaseStep, record: StepRecord, attempt: int) -> str:
        """Execute a single attempt of a step.

        Returns:
            "done" if succeeded, "failed" for non-billing failure,
            "billing_exhausted" for billing failure with fallbacks available,
            "non_retryable" for a static configuration failure (never
            retried, never a fallback-model hop),
            "runaway" if the runaway guard tripped mid-attempt (wall-clock
            deadline expiry, or an LLM call rejected at the invocation
            boundary once runaway.max_llm_calls was already reached),
            "continue" to retry with same model.
        """
        step_exec_id = await self._prepare_step_execution(step, record, attempt)
        if step_exec_id is None:
            return "continue"

        start = time.monotonic()
        self._ctx.step_exec_id = step_exec_id
        try:
            step_result = await self._run_step_with_timeout(step)
        finally:
            self._ctx.step_exec_id = None
        # A spawn's session entry must be on the step before the step records its spend: a billed one is flagged
        # recorded then, an unbilled one is what the reconcile below reads. Waited for here, not in the dispatch,
        # because a step timeout cancels the dispatch before it could wait (issue #1395).
        await settle_session_writes(self._ctx.codex_session_writes)
        self._reconcile_when_written(self._ctx.codex_session_writes)
        elapsed_ms = int((time.monotonic() - start) * 1000)

        record.duration_ms = elapsed_ms
        record.result = step_result

        persisted = await self._persist_step_result(step_exec_id, step_result, elapsed_ms, step.name)
        await self._reconcile_unbilled_codex_spawns(persisted=persisted)

        if not step_result.success:
            if step_result.runaway_triggered:
                return "runaway"
            return self._handle_step_failure_result(step_result)

        return await self._validate_step_gate(step, step_exec_id, record)

    async def _reconcile_unbilled_codex_spawns(self, *, persisted: bool = True) -> None:
        """Record, from its rollout file, the spend of a Codex spawn this attempt started but never billed.

        A spawn the step timeout or a cancelled retry stopped before its terminal event is dead once the attempt
        is over, so it is reconciled now; otherwise a run that goes on to finish never would (issue #1395). When
        the step's own transaction failed (*persisted* False) the in-memory billed set cannot be trusted, so every
        started spawn is reconciled: the locked read skips one whose flag did commit. Bounded and logged, never
        raising. The recovered dollars join ``ctx.cost_usd`` before the reconcile commits them to the run total
        (``_reconcile()``). A session this run's stream already billed is passed as ``counted``: its dollars are
        in ``ctx.cost_usd`` already, so only its rolled-back record is rewritten.
        """
        if self._task_run_id is None:
            return
        if persisted and not (self._ctx.codex_sessions_started - self._ctx.codex_sessions_billed):
            return
        if not persisted and not (self._ctx.codex_sessions_started or self._ctx.codex_sessions_billed):
            return
        await self._reconcile(self._ctx.project_dir, self._task_run_id)

    async def _reconcile(self, project_dir: Path | None, task_run_id: int) -> None:
        """Reconcile the run's unrecorded Codex spawns, adding what it recovers to ``ctx`` before it commits.

        Through ``add_recovered_cost()``, so a step attempt running when a late reconcile lands does not take the
        dollars for its own spend and write them into a second CostRecord. The counted set is read when the
        reconcile starts: it is run-cumulative, so a later attempt only adds to it.
        """
        await reconcile_codex_spawns_safely(
            project_dir,
            task_run_id,
            counted=frozenset(self._ctx.codex_sessions_counted),
            on_recovered=self._ctx.add_recovered_cost,
        )

    async def _write_run_total(self, session: AsyncSession) -> TaskRun | None:
        """Assign the run total from ``ctx`` under the reconcile's lock (``write_run_cost()``); first statement.

        A reconcile and this write never interleave: the context is read only once the lock is held, and a
        reconcile adds its dollars to the context before it commits, so none is overwritten or counted twice.
        """
        if self._task_run_id is None:
            return None
        return await write_run_cost(
            session, self._task_run_id, lambda: self._ctx.own_cost_usd, self._ctx.codex_sessions_counted
        )

    def _reconcile_when_written(self, writes: list[asyncio.Task[bool]]) -> None:
        """Reconcile once each session write that outlived ``settle_session_writes()`` lands.

        Such a write may commit after the step-completion reconcile has read the step, and a later attempt's
        gate would skip a spawn that is not its own, so without this the entry would wait for a resume or a
        dead-run sweep (issue #1395). A write that already finished is covered by the reconcile that follows.
        """
        if self._task_run_id is None:
            return
        task_run_id, project_dir = self._task_run_id, self._ctx.project_dir
        for write in writes:
            if write.done():
                continue

            def _on_written(done: asyncio.Task[bool]) -> None:
                if done.cancelled():
                    return
                task = asyncio.ensure_future(self._reconcile(project_dir, task_run_id))
                self._late_reconciles.add(task)
                task.add_done_callback(self._late_reconciles.discard)

            write.add_done_callback(_on_written)

    async def _prepare_step_execution(self, step: BaseStep, record: StepRecord, attempt: int) -> int | None:
        """Create StepExecution record. Returns None on failure (caller should continue retry loop)."""
        try:
            step_exec_id = await self._create_step_execution(
                step.name, retry_count=attempt, limit_seconds=self._attempt_limit(step)
            )
            record.step_exec_id = step_exec_id
            return step_exec_id
        except Exception as exc:  # noqa: BLE001 (non-fatal: DB bookkeeping failure must not abort the step)
            log.warning("workflow.step_exec.create_failed", step=step.name, error=str(exc), exc_info=True)
            record.result = StepResult(
                success=False,
                summary=f"DB error creating step execution for {step.name}",
                error=str(exc),
            )
            return None

    async def _run_step_with_timeout(self, step: BaseStep) -> StepResult:
        """Execute step with timeout and exception handling.

        On timeout: commits any changes in the worktree (tracked and new) so
        partial work is not lost. Sets partial_work=True in the returned
        StepResult.
        """
        timeout_seconds, runaway_deadline = self._effective_step_timeout(step.name)
        usage_before = self._ctx.usage_snapshot()
        cost_before = self._ctx.cost_usd
        recovered_before = self._ctx.recovered_cost_usd
        self._ctx.step_deadline_seconds = timeout_seconds
        self._ctx.step_deadline_is_runaway = runaway_deadline
        self._ctx.current_step = step.name
        self._ctx.step_started_at = time.monotonic()
        # Reset before every attempt (not just every step): a prior attempt's
        # AgentRuntime report must never leak into this attempt's CostRecord,
        # and a step that never dispatches to a runtime at all must not keep
        # reading a value a completely different, earlier step's runtime set.
        self._ctx.runtime_model = None
        self._ctx.runtime_model_reason = None
        self._ctx.provider_model = None
        self._ctx.provider_model_spend = {}
        self._ctx.runtime_cost_source = None
        self._ctx.runtime_usage = None
        self._ctx.runtime_cost_usd = Decimal("0")
        self._ctx.cost_source = None
        self._ctx.step_model_selection_reason = None
        self._ctx.routed_spend = {}
        self._ctx.codex_sessions_billed = set()
        self._ctx.codex_sessions_started = set()
        self._ctx.codex_session_writes = []
        self._ctx.partial_work_blocked = ""
        try:
            async with self._step_timeout_scope(timeout_seconds):
                result = await step.execute(self._ctx)
        except TimeoutError:
            partial_work = await self._preserve_partial_work_on_timeout(step.name)
            if runaway_deadline:
                # The scaled runaway.max_run_wall_clock_seconds deadline, not
                # the step's own configured timeout, was the binding
                # constraint: _check_runaway_guard only checks between steps,
                # so a long-running attempt could otherwise keep going past
                # the deadline until its own (longer) timeout fired.
                message = (
                    f"Runaway guard: wall clock exceeded during step '{step.name}' "
                    f"(step aborted after {timeout_seconds}s of remaining budget)"
                )
                message = self._with_partial_work_block(message)
                result = StepResult(
                    success=False,
                    summary=message,
                    error=message,
                    partial_work=partial_work,
                    runaway_triggered=True,
                )
            else:
                result = StepResult(
                    success=False,
                    summary=self._with_partial_work_block(
                        f"Step '{step.name}' exceeded hard timeout ({timeout_seconds}s)"
                    ),
                    error="step_hard_timeout",
                    partial_work=partial_work,
                )
        except Exception as exc:  # noqa: BLE001 (documented boundary: any step failure becomes StepResult(success=False))
            log.exception("workflow.step.unhandled_exception", step=step.name, error=str(exc))
            result = StepResult(
                success=False,
                summary=f"Exception in {step.name}",
                error=str(exc),
            )
        # The step's spend is the context delta whenever its result carries less: the synthetic
        # timeout and exception results above, a step that records its calls through
        # ctx.add_usage() and returns no cost of its own (CommitStep's subject, CreatePRStep's and
        # RefreshPrBodyStep's body; issue #1396), and a partial result that leaves out a priced
        # failed fix attempt the context already recorded. _update_step_execution only writes a CostRecord
        # when there is cost, token usage, or a runtime-reported model, and a record with tokens
        # but no cost would read as a priced $0 call.
        # Recovered dollars a late reconcile added during this attempt are not its spend: the reconcile already
        # wrote their CostRecord and added them to the run total.
        result.usage = self._ctx.usage_snapshot() - usage_before
        step_cost = self._ctx.cost_usd - cost_before - (self._ctx.recovered_cost_usd - recovered_before)
        if step_cost > result.cost_usd:
            result.cost_usd = step_cost
        return result

    def _with_partial_work_block(self, summary: str) -> str:
        """Append why the partial-work commit was skipped, so the recovery command reaches the stored summary."""
        return with_partial_work_block(self._ctx, summary)

    async def _preserve_partial_work_on_timeout(self, step_name: str) -> bool:
        """Stage and commit changes on timeout to preserve partial work (``preserve_step_partial_work()``).

        Returns True if partial work was committed, False otherwise.
        """
        return await preserve_step_partial_work(self._ctx, step_name)

    async def _persist_step_result(
        self, step_exec_id: int, result: StepResult, elapsed_ms: int, step_name: str
    ) -> bool:
        """Update StepExecution record with result (non-fatal on failure). False when the update failed."""
        try:
            await self._update_step_execution(step_exec_id, result, elapsed_ms)
        except Exception as exc:  # noqa: BLE001 (non-fatal: DB bookkeeping failure must not fail a completed step)
            log.warning("workflow.step_exec.update_failed", step=step_name, error=str(exc), exc_info=True)
            return False
        return True

    def _handle_step_failure_result(self, step_result: StepResult) -> str:
        """Classify step failure and determine retry strategy."""
        if _is_runaway_failure(step_result.error):
            return "runaway"
        if step_result.non_retryable:
            return "non_retryable"
        # DevelopStep's inner check loop appends a target project's own raw
        # check output after this separator (sova/core/steps/develop.py's
        # _with_check_output_tail()). That text is not an LLM invocation
        # failure, but its substring-matching classifiers don't know that:
        # a failing pytest node id like "test_rate_limit_patterns" or an
        # assertion like "assert 429 == 200" would otherwise misclassify an
        # ordinary check failure as billing/rate-limit exhaustion and divert
        # it into the (expensive) fallback-model walk instead of a normal
        # retry. Classify only the reason paragraph that precedes the tail.
        detail = (step_result.error or "").split("\n\nLast check output", 1)[0]
        if _is_configuration_failure(detail):
            # A static, operator-fixable configuration fact (e.g. a runtime
            # that cannot enforce a budget cap and has no explicit opt-in).
            # No retry or fallback-model hop changes it, so this must not
            # retry (step.max_retries) or walk agent.fallback_models the way
            # a billing failure does: both would just re-raise the identical
            # error once more for no benefit.
            return "non_retryable"
        is_billing = _is_billing_failure(detail)
        if is_billing and self._has_fallback_models():
            return "billing_exhausted"
        return "failed"

    async def _validate_step_gate(self, step: BaseStep, step_exec_id: int, record: StepRecord) -> str:
        """Run structural gate check, then heavyweight verification if it passes.

        Wraps validate_output in a configurable timeout (gate_timeout) and
        verify_output in a separate timeout (verify_timeout or step timeout).
        """
        timeout_seconds = self._gate_timeout(step.name)
        try:
            async with asyncio.timeout(timeout_seconds):
                gate = await step.validate_output(self._ctx)
        except TimeoutError:
            log.warning("workflow.gate.timeout", step=step.name, timeout_seconds=timeout_seconds)
            gate = GateCheckResult(passed=False, reason=f"Gate check timed out after {timeout_seconds}s")
        except Exception as exc:  # noqa: BLE001 (a raising gate check must fail the gate, not the run)
            log.warning("workflow.gate.exception", step=step.name, error=str(exc), exc_info=True)
            gate = GateCheckResult(
                passed=False, reason=f"Gate check failed with exception: {type(exc).__name__}: {exc}"
            )

        record.gate = gate

        if not gate.passed:
            log.warning("workflow.gate.failed", step=step.name, reason=gate.reason)
            await self._update_step_execution_gate(step_exec_id, gate)
            return "failed"

        return await self._verify_step_output(step, step_exec_id, record)

    async def _verify_step_output(self, step: BaseStep, step_exec_id: int, record: StepRecord) -> str:
        """Run heavyweight verification after the structural gate passes.

        Uses verify_timeout (0 means full step timeout) clamped to the step
        timeout. Failure is persisted through the same gate path.
        """
        timeout_seconds = self._verify_timeout(step.name)
        try:
            async with self._step_timeout_scope(timeout_seconds):
                gate = await step.verify_output(self._ctx)
        except TimeoutError:
            log.warning("workflow.verify.timeout", step=step.name, timeout_seconds=timeout_seconds)
            gate = GateCheckResult(passed=False, reason=f"Verification timed out after {timeout_seconds}s")
        except Exception as exc:  # noqa: BLE001 (a raising verification must fail the gate, not the run)
            log.warning("workflow.verify.exception", step=step.name, error=str(exc), exc_info=True)
            gate = GateCheckResult(
                passed=False, reason=f"Verification failed with exception: {type(exc).__name__}: {exc}"
            )

        if not gate.passed:
            record.gate = gate
            log.warning("workflow.verify.failed", step=step.name, reason=gate.reason)
            await self._update_step_execution_gate(step_exec_id, gate)
            return "failed"

        # Record that verification ran and passed (audit trail).
        record.gate = gate
        if gate.reason:
            await self._append_step_note(step_exec_id, record, gate.reason)
        return "done"

    def _has_fallback_models(self) -> bool:
        """Check if there are remaining fallback models to try.

        Returns False unless ``llm.engine_owned_fallback`` is set: the fallback
        chain is owned by sova/llm/client.py, and letting the engine advance too
        would nest a second chain walk inside every client-owned one. Flipping
        the flag on restores the legacy engine-driven advance as a rollback path.

        Note: with the flag off (default), a client-owned fallback that recovers
        mid-step never updates ``ctx.resolved_model`` (see the comment on that
        field in sova/core/context.py and docs/model-selection-architecture.md
        Q5). This method's False return is unrelated to and does not fix that
        gap, it only concerns the engine's own retry-then-advance path.
        """
        if not self._ctx.config.llm.engine_owned_fallback:
            return False
        chain = self._ctx.fallback_chain
        return self._ctx.fallback_model_index < len(chain)

    def _advance_fallback(self, chain: list[str]) -> str | None:
        """Advance to the next fallback model, skipping duplicates.

        Returns the next model name or None if exhausted.
        """
        current = self._ctx.resolved_model or self._ctx.config.agent.model
        while self._ctx.fallback_model_index < len(chain):
            candidate = chain[self._ctx.fallback_model_index]
            self._ctx.fallback_model_index += 1
            if candidate != current:
                return candidate
        return None

    def _step_timeout(self, step_name: str) -> int:
        """Return the hard timeout in seconds for a given step.

        monitor_ci gets ci.max_wait + a 120s grace period, unaffected by
        complexity tier: no per-tier base and no multiplier, unlike every
        other step below (behavior change from the old flat-multiplier
        scheme, where monitor_ci was scaled like everything else).

        develop and all other steps select between an explicit "normal" and
        "complex" base timeout per sova.llm.complexity.ComplexityTier, via the
        shared sova.llm.complexity.tier_timeout dispatch: TRIVIAL/SIMPLE/MODERATE
        (and unset/unknown complexity) use the normal-tier base, COMPLEX/EPIC use
        the complex-tier base. This is the step's outer hard timeout only;
        DevelopStep's own /develop invocation is capped by the flat legacy
        develop.step_timeout, not this per-tier base, and shortened to leave one
        worst-case fix cycle of the remaining deadline, so the widened
        complex-tier headroom reaches the inner check/fix loop rather than being
        consumable entirely by the LLM call itself. No
        multiplier is applied on top of the selected base. That scheme
        (sova.llm.complexity.complexity_multiplier) is still used by the
        wall-clock runaway guard (_check_runaway_guard, _effective_step_timeout)
        but is no longer read here, since a single base tuned for "normal"
        issues can't serve both TRIVIAL and COMPLEX tasks well under
        multiplication alone: raising the base over-times TRIVIAL tasks,
        lowering it under-times COMPLEX ones.

        develop.step_timeout_normal/_complex are authoritative, deliberately
        NOT clamped by agent.step_timeout_normal/_complex: the step-specific
        knob is the more specific setting and must win. Taking min() of the
        two would silently discard any develop timeout raised above the
        agent default, reintroducing the exact bug fixed by removing that
        clamp (a project that raised develop.step_timeout to 3000 still had
        develop steps killed at agent.step_timeout's 1800s default with no
        indication the configured value was being ignored).
        """
        from sova.llm.complexity import tier_timeout

        if step_name == "monitor_ci":
            return self._ctx.config.ci.max_wait + 120

        cfg = self._ctx.config.develop if step_name == "develop" else self._ctx.config.agent
        agent_timeout = tier_timeout(self._ctx.complexity, cfg.step_timeout_normal, cfg.step_timeout_complex)
        if step_name in ("check_new_code", "check_new_code_rules"):
            # Up to local_precheck_attempts agent passes in one step, each capped at validation.fix_timeout:
            # the single-call default would let the engine kill a step whose shortfall must never block the push.
            from sova.core.steps.check_new_code import step_timeout

            return step_timeout(self._ctx, agent_timeout)
        if step_name == "address_sonarcloud_findings":
            # Three phases in one step: wait for SonarCloud's analysis, one agent
            # fix, then a full monitor_ci watch of the pushed fix. Batched with the
            # external findings, the fix can take three agent calls: the combined
            # pass, then one per source if it fails.
            from sova.core.steps.address_external_findings import batches_into_sonarcloud

            agent_calls = 3 if batches_into_sonarcloud(self._ctx) else 1
            wait = self._ctx.config.external_reviews.timeout * 60
            return wait + agent_calls * agent_timeout + self._ctx.config.ci.max_wait + 120
        if step_name == "resolve_external_reviews":
            from sova.core.steps.resolve_external_reviews import ci_wait_budget

            return agent_timeout + ci_wait_budget(self._ctx.config.ci)
        return agent_timeout

    def _run_elapsed_seconds(self) -> float:
        """The run's wall clock without the time it waited for another run's full check (issue #1749)."""
        return time.monotonic() - self._run_started_at - self._ctx.check_wait_seconds

    @asynccontextmanager
    async def _step_timeout_scope(self, timeout_seconds: float) -> AsyncIterator[None]:
        """``asyncio.timeout()`` that the step can pause through ``ctx.step_clock_paused()``."""
        async with asyncio.timeout(timeout_seconds) as scope:
            self._ctx.step_timeout_scope = scope
            try:
                yield
            finally:
                self._ctx.step_timeout_scope = None

    def _effective_step_timeout(self, step_name: str) -> tuple[int, bool]:
        """Return ``(timeout_seconds, capped_by_runaway)`` for the active attempt.

        ``_check_runaway_guard`` only checks the scaled wall-clock deadline
        between steps, so a step whose own ``_step_timeout`` is longer than
        what remains of that deadline could otherwise keep running past it.
        Caps the step's timeout to whatever remains of
        ``runaway.max_run_wall_clock_seconds`` (scaled by complexity, same as
        the pre-step guard), so a step never runs past the deadline just
        because its own timeout is longer. ``capped_by_runaway`` is True when
        the runaway deadline (not the step's own timeout) is the binding
        constraint, so the caller can attribute a subsequent TimeoutError to
        the runaway guard's PAUSED path rather than the generic
        FAILED/step_hard_timeout path.
        """
        step_timeout = self._step_timeout(step_name)
        runaway = self._ctx.config.runaway
        if not runaway.max_run_wall_clock_seconds or not self._run_started_at:
            return step_timeout, False

        from sova.llm.complexity import complexity_multiplier

        scaled = runaway.max_run_wall_clock_seconds * complexity_multiplier(self._ctx.complexity)
        remaining = max(0, int(scaled - self._run_elapsed_seconds()))
        if remaining < step_timeout:
            return remaining, True
        return step_timeout, False

    def _gate_timeout(self, step_name: str) -> int:
        return min(self._step_timeout(step_name), self._ctx.config.validation.gate_timeout)

    def _verify_timeout(self, step_name: str) -> int:
        step_timeout = self._step_timeout(step_name)
        verify_timeout = self._ctx.config.validation.verify_timeout
        return min(step_timeout, verify_timeout) if verify_timeout > 0 else step_timeout

    def _attempt_limit(self, step: BaseStep) -> int:
        """The longest one attempt at *step* may take: its own time, the gate check, then its verification if any."""
        limit = self._effective_step_timeout(step.name)[0] + self._gate_timeout(step.name)
        if type(step).verify_output is not BaseStep.verify_output:
            limit += self._verify_timeout(step.name)
        return limit

    # Output helpers

    async def _write_output(self, text: str) -> None:
        if self._output_writer:
            self._output_writer.write_line(text)
            if self._output_writer.should_flush():
                await self._output_writer.flush()

    async def _close_output(self) -> None:
        if self._output_writer:
            await self._output_writer.close()
            self._output_writer = None

    # DB persistence

    async def _check_per_issue_budget(self, result: WorkflowResult) -> None:
        """Check if the per-issue budget has been exceeded by prior runs.

        Queries all TaskRuns for this issue and sums their cost. If the total
        exceeds max_issue_budget, sets result.error and result.final_status to
        abort the pipeline before any steps execute.

        Skipped when ``self._ctx.budget_override`` is True (budget override
        explicitly confirmed via the dashboard modal or ``--budget-override``
        CLI flag). The generic ``force`` flag does NOT skip this check on its
        own, so callers that pass ``force=True`` for unrelated reasons (e.g.
        ``resume_from_approval``) still get the hard stop when over budget.
        """
        if self._ctx.budget_override:
            return

        if not self._ctx.issue_number:
            return

        max_issue_budget = self._ctx.config.agent.max_issue_budget
        async with await get_session(self._ctx.project_dir) as session:
            from sqlalchemy import func

            _TERMINAL = TASK_RUN_TERMINAL - {TaskStatus.AWAITING_APPROVAL}
            stmt = (
                select(func.coalesce(func.sum(TaskRun.total_cost_usd), Decimal("0")))
                .where(TaskRun.issue_number == self._ctx.issue_number)
                .where(TaskRun.id != self._task_run_id)
                .where(TaskRun.status.in_(_TERMINAL))
            )
            prior_cost = await session.scalar(stmt)
            prior_cost = prior_cost or Decimal("0")

            if prior_cost >= max_issue_budget:
                result.final_status = TaskStatus.PAUSED
                result.error = (
                    f"Per-issue budget exceeded: ${prior_cost:.2f} spent on issue "
                    f"#{self._ctx.issue_number} (limit: ${max_issue_budget})"
                )
                try:
                    await self._write_output(f"PAUSED: {result.error}")
                    await self._close_output()
                    await self._record_failure("budget_check", "per_issue_budget_exceeded", result.error)
                    await self._update_task_run_status(TaskStatus.PAUSED, error=result.error)
                except Exception as exc:  # noqa: BLE001 (cleanup after a budget stop must not mask the stop itself)
                    log.error("workflow.budget_check_cleanup_failed", error=str(exc), exc_info=True)
                log.warning(
                    "workflow.per_issue_budget_exceeded",
                    issue=self._ctx.issue_number,
                    prior_cost=str(prior_cost),
                    limit=str(max_issue_budget),
                )

    async def _create_task_run(self) -> int:
        """Create the initial TaskRun record and return its ID."""
        async with await get_session(self._ctx.project_dir) as session, session.begin():
            task_run = TaskRun(
                issue_number=self._ctx.issue_number or None,
                run_label=self._ctx.run_label,
                role=self._ctx.role,
                status=TaskStatus.PENDING.value,
                branch_name=self._ctx.branch_name,
                resumed_from_id=self._ctx.resume_run_id,
                pid=os.getpid(),
            )
            session.add(task_run)
            await session.flush()
            return task_run.id

    async def _adopt_task_run(self) -> None:
        """Adopt an existing TaskRun created by the dashboard.

        Clears the "agent" sentinel and preserves "running" status so the
        dashboard correctly reflects that steps are executing. Preserves the
        PID field (the dashboard uses the subprocess PID for process management).

        Raises RuntimeError if the TaskRun does not exist in the DB,
        which surfaces DB path mismatches instead of silently proceeding
        with no step tracking.
        """
        async with await get_session(self._ctx.project_dir) as session, session.begin():
            task_run = await session.get(TaskRun, self._task_run_id)
            if not task_run:
                # Only an env-supplied URL can hold a credential; the default is a plain file path, kept
                # verbatim (a path may contain "@", which the URL redactor would replace).
                env_url = os.environ.get("SOVA_DATABASE_URL")
                db_url = redact_database_url(env_url) if env_url else str(self._ctx.project_dir / ".claude" / "sova.db")
                log.error(
                    "workflow.adopt_missing_task_run",
                    run_id=self._task_run_id,
                    project_dir=str(self._ctx.project_dir),
                    db_url=db_url,
                )
                raise RuntimeError(
                    f"TaskRun {self._task_run_id} not found in DB (project_dir={self._ctx.project_dir}, db={db_url})"
                )
            task_run.status = TaskStatus.RUNNING.value
            task_run.current_step = None
            task_run.resumed_from_id = self._ctx.resume_run_id
            # The limit of an attempt that ended must not be taken for the one about to start at the same step.
            if STEP_LIMIT_KEY in (task_run.assessment_json or {}):
                task_run.assessment_json = {k: v for k, v in task_run.assessment_json.items() if k != STEP_LIMIT_KEY}
            # The run is moving away from its prior terminal state: a failure announced then must not make the
            # dashboard treat a later, unannounced failure of this same run as already pushed.
            records = await session.scalars(select(FailureRecord).where(FailureRecord.task_run_id == task_run.id))
            for record in records:
                if isinstance(record.context, dict) and FAILURE_ANNOUNCED_KEY in record.context:
                    record.context = {k: v for k, v in record.context.items() if k != FAILURE_ANNOUNCED_KEY}

    async def _set_current_step(self, step_name: str) -> None:
        """Update the current_step field on the TaskRun."""
        async with await get_session(self._ctx.project_dir) as session, session.begin():
            task_run = await session.get(TaskRun, self._task_run_id)
            if task_run:
                task_run.current_step = step_name

    async def _update_task_run_status(self, status: TaskStatus, *, error: str | None = None) -> None:
        """Update the TaskRun status and optional error message."""
        async with await get_session(self._ctx.project_dir) as session, session.begin():
            task_run = await self._write_run_total(session)
            if task_run:
                task_run.status = status.value
                if error:
                    task_run.error_message = error
                if status in (TaskStatus.DONE, TaskStatus.FAILED, TaskStatus.PAUSED, TaskStatus.AWAITING_APPROVAL):
                    task_run.ended_at = datetime.now(timezone.utc)

    async def _sync_task_run_context(self) -> None:
        """Persist mutable context fields to the TaskRun so they survive crashes and are available on resume."""
        async with await get_session(self._ctx.project_dir) as session, session.begin():
            task_run = await self._write_run_total(session)
            if task_run:
                task_run.branch_name = self._ctx.branch_name
                if self._ctx.worktree_dir:
                    task_run.worktree_path = str(self._ctx.worktree_dir)
                if self._ctx.pr_number:
                    task_run.pr_number = self._ctx.pr_number
                assessment = self._merged_assessment(task_run.assessment_json or {})
                if assessment != (task_run.assessment_json or {}):
                    task_run.assessment_json = assessment

    def _merged_assessment(self, stored: dict) -> dict:
        """*stored* (the launch records its suitability check in the same column) with the context's own fields."""
        assessment = dict(stored)
        if self._ctx.confidence_score is not None:
            assessment["confidence_score"] = self._ctx.confidence_score
            assessment["confidence_details"] = self._ctx.confidence_details
        else:
            # A step that cleared the score (a resumed run's stale one, then a skipped assessment) must not leave
            # the stored copy behind: the dashboard and the next resume would read it back as a fresh score.
            assessment.pop("confidence_score", None)
            assessment.pop("confidence_details", None)
        # Both or neither: a tier with no source (a context restored without one) would make per-source
        # cost comparisons lossy, so only AssessStep's complete answer is recorded.
        if self._ctx.complexity is not None and self._ctx.complexity_source is not None:
            assessment[COMPLEXITY_KEY] = {
                "tier": self._ctx.complexity.value,
                "source": self._ctx.complexity_source,
            }
        # A step this resume skips gets no done row, so the next resume reads it from here.
        if self._ctx.completed_steps:
            assessment[PRUNED_COMPLETED_STEPS_KEY] = sorted(self._ctx.completed_steps)
        else:
            assessment.pop(PRUNED_COMPLETED_STEPS_KEY, None)
        address_cycle = self._ctx.address_cycle_state()
        if address_cycle is not None:
            assessment[ADDRESS_CYCLE_KEY] = address_cycle
        pre_push = self._ctx.pre_push_state()
        if pre_push is not None:
            assessment[PRE_PUSH_REVIEW_KEY] = pre_push
        else:
            # A run that dropped a closed PR's state must not leave that PR's review for the next resume.
            assessment.pop(PRE_PUSH_REVIEW_KEY, None)
        if self._ctx.test_failure_evidence:
            assessment[TEST_FAILURE_EVIDENCE_KEY] = self._ctx.test_failure_evidence
        else:
            assessment.pop(TEST_FAILURE_EVIDENCE_KEY, None)
        if self._ctx.rendered_paths:
            assessment[RENDERED_PATHS_KEY] = sorted(self._ctx.rendered_paths)
        else:
            assessment.pop(RENDERED_PATHS_KEY, None)
        return assessment

    async def _finalize_task_run(self) -> None:
        """Write final state to the TaskRun after successful completion."""
        async with await get_session(self._ctx.project_dir) as session, session.begin():
            task_run = await self._write_run_total(session)
            if task_run:
                task_run.branch_name = self._ctx.branch_name
                task_run.pr_number = self._ctx.pr_number
                if self._ctx.worktree_dir:
                    task_run.worktree_path = str(self._ctx.worktree_dir)
                if not task_run.ended_at:
                    task_run.ended_at = datetime.now(timezone.utc)

    async def _update_step_execution_status(self, step_exec_id: int | None, status: str) -> None:
        """Update a StepExecution's status by ID."""
        if step_exec_id is None:
            return
        try:
            async with await get_session(self._ctx.project_dir) as session, session.begin():
                step_exec = await session.get(StepExecution, step_exec_id)
                if step_exec:
                    step_exec.status = status
        except (OSError, RuntimeError, SQLAlchemyError) as exc:
            log.warning(
                "workflow.step_exec.status_update_failed", step_exec_id=step_exec_id, error=str(exc), exc_info=True
            )

    def _write_approval_handoff(self, step_name: str, result: StepResult) -> None:
        """Write a DashboardHandoff with approval actions from a paused step."""
        try:
            from sova.ipc.handoff import DashboardHandoff, write_handoff_file

            dashboard_handoff = DashboardHandoff(
                source=self._ctx.role,
                status="awaiting_action",
                issue=self._ctx.issue_number or "",
                pr_number=self._ctx.pr_number,
                branch=self._ctx.branch_name,
                summary=f"Step '{step_name}' awaiting approval: {result.summary}",
                details={
                    "step": step_name,
                    "cost_usd": str(self._ctx.own_cost_usd),
                    "task_run_id": self._task_run_id,
                },
                next_actions=result.handoff_actions or [],
            )
            write_handoff_file(self._ctx.project_dir, dashboard_handoff)
        except (OSError, ValueError):
            log.warning("workflow.approval_handoff.write_failed", step=step_name, exc_info=True)

    async def _create_step_execution(
        self,
        step_name: str,
        retry_count: int = 0,
        *,
        status: str = "running",
        duration_ms: int | None = None,
        started_at: datetime | None = None,
        ended_at: datetime | None = None,
        limit_seconds: float | None = None,
    ) -> int:
        """Create a StepExecution record and return its ID.

        *limit_seconds* is stored on the run for the watchdog, in the same transaction: a new attempt is never
        held to the limit of the one before it.
        """
        async with await get_session(self._ctx.project_dir) as session, session.begin():
            step_exec = StepExecution(
                task_run_id=self._task_run_id,
                step_name=step_name,
                status=status,
                retry_count=retry_count,
            )
            if started_at is not None:
                step_exec.started_at = started_at
            if duration_ms is not None:
                step_exec.duration_ms = duration_ms
            if ended_at is not None:
                step_exec.ended_at = ended_at
            session.add(step_exec)
            await session.flush()
            task_run = await session.get(TaskRun, self._task_run_id) if limit_seconds is not None else None
            if task_run is not None:
                limit = StepLimit(step=step_name, attempt=step_exec.id, seconds=limit_seconds)
                task_run.assessment_json = {**(task_run.assessment_json or {}), STEP_LIMIT_KEY: limit.to_dict()}
            return step_exec.id

    @staticmethod
    def _usage_has_tokens(usage: TokenUsage) -> bool:
        # Usage-aware, not dollar-aware: a runtime that reports real token
        # usage at zero dollar cost (e.g. Codex, which has no SOVA pricing
        # table) would otherwise never get a CostRecord at all, leaving its
        # spend and model entirely unattributed. Includes the cache
        # dimensions: a step served entirely from cache (input_tokens/
        # output_tokens both 0) still used real tokens and must not be
        # silently dropped.
        return (
            usage.input_tokens > 0
            or usage.output_tokens > 0
            or usage.cache_read_tokens > 0
            or usage.cache_write_tokens > 0
            # A share that reported turns but no tokens still recorded real agent work.
            or usage.turns_reported_calls > 0
        )

    def _build_cost_record(
        self,
        step_name: str,
        elapsed_ms: int,
        model: str,
        cost_usd: Decimal,
        cost_source: CostSource | None,
        model_selection_reason: str | None,
        usage: TokenUsage,
    ) -> CostRecord:
        # cache_write_tokens/reasoning_tokens stay int internally (always
        # summable), but a step whose only usage came from a source that
        # never reports the figure at all (a Codex-only step for cache
        # writes; any non-Codex step for reasoning tokens) must persist NULL,
        # not a fabricated 0 confirmed-zero reading.
        cache_write_tokens = usage.cache_write_tokens if usage.cache_write_reported_calls > 0 else None
        reasoning_tokens = usage.reasoning_tokens if usage.reasoning_reported_calls > 0 else None
        num_turns = usage.turns if usage.turns_reported_calls > 0 else None
        return CostRecord(
            task_run_id=self._task_run_id,
            phase=step_name,
            issue=self._ctx.issue_number or self._ctx.run_label or "",
            model=model,
            cost_usd=cost_usd,
            cost_source=cost_source.value if cost_source is not None else None,
            duration_ms=elapsed_ms,
            model_selection_reason=model_selection_reason,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_tokens=usage.cache_read_tokens + usage.cache_write_tokens,
            cache_read_tokens=usage.cache_read_tokens,
            cache_write_tokens=cache_write_tokens,
            reasoning_tokens=reasoning_tokens,
            num_turns=num_turns,
            tokens_saved=usage.tokens_saved,
            pre_compression_input_tokens=(
                usage.input_tokens + usage.tokens_saved if usage.tokens_saved is not None else None
            ),
        )

    async def _update_step_execution(self, step_exec_id: int, result: StepResult, elapsed_ms: int) -> None:
        """Update a StepExecution after step completion."""
        codex_spawned = bool(self._ctx.codex_sessions_started or self._ctx.codex_sessions_billed)
        async with await get_session(self._ctx.project_dir) as session, session.begin():
            if codex_spawned:
                # A session write of this attempt that outlived settle_session_writes() may still land: the lock
                # makes it wait, and the codex_sessions read below see it, instead of one overwriting the other.
                await lock_codex_sessions(session, StepExecution.id == step_exec_id)
            record = await session.get(StepExecution, step_exec_id)
            if record:
                record.status = "done" if result.success else "failed"
                record.duration_ms = elapsed_ms
                record.cost_usd = result.cost_usd
                record.output_summary = result.summary
                record.error_message = result.error if not result.success else None
                record.ended_at = datetime.now(timezone.utc)
                if codex_spawned:
                    # The records written below cover every Codex spawn of this attempt that reached a terminal
                    # result, so recovery must never write a second one from its rollout file (issue #1395).
                    record.codex_sessions = mark_recorded(record.codex_sessions, self._ctx.codex_sessions_billed)

                total_usage = result.usage or TokenUsage()
                provider_usage = total_usage
                provider_cost = result.cost_usd
                # runtime_usage is every model-ignoring runtime dispatch in
                # this attempt (Codex), accumulated by add_usage() from results
                # _dispatch_to_runtime tagged. It gets its own CostRecord, even
                # with no tokens (a dispatch killed before its terminal event),
                # so an unknown cost is recorded rather than dropped as free,
                # and is subtracted from the step delta, so Codex's tokens
                # never land in a record labelled with a provider call's Claude
                # model, whatever order the step made its calls in (Issue #1128).
                runtime_usage = self._ctx.runtime_usage
                if runtime_usage is not None:
                    session.add(
                        self._build_cost_record(
                            record.step_name,
                            elapsed_ms,
                            model=self._ctx.runtime_model or "unknown",
                            cost_usd=self._ctx.runtime_cost_usd,
                            cost_source=self._ctx.runtime_cost_source,
                            model_selection_reason=self._ctx.runtime_model_reason,
                            usage=runtime_usage,
                        )
                    )
                    # A StepResult with no usage at all must not turn the
                    # runtime's share into negative provider token counts.
                    provider_usage = total_usage - runtime_usage if result.usage is not None else TokenUsage()
                    provider_cost = max(result.cost_usd - self._ctx.runtime_cost_usd, Decimal("0"))

                # Spend a step routed to a model other than resolved_model
                # (the fix loops' task-type route) gets a record per model
                # that ran, subtracted from the provider share, so a cheap
                # routed attempt and the dev-model attempt that escalated
                # past it are never merged under one model id (issue #780).
                for routed in self._ctx.routed_spend.values():
                    session.add(
                        self._build_cost_record(
                            record.step_name,
                            elapsed_ms,
                            model=routed.model,
                            cost_usd=routed.cost_usd,
                            cost_source=routed.cost_source,
                            model_selection_reason=routed.reason,
                            usage=routed.usage,
                        )
                    )
                    if result.usage is not None:
                        provider_usage = provider_usage - routed.usage
                    provider_cost = max(provider_cost - routed.cost_usd, Decimal("0"))

                if provider_cost > 0 or self._usage_has_tokens(provider_usage):
                    session.add(
                        self._build_cost_record(
                            record.step_name,
                            elapsed_ms,
                            model=self._ctx.provider_model or self._ctx.resolved_model or "unknown",
                            cost_usd=provider_cost,
                            cost_source=self._ctx.cost_source,
                            model_selection_reason=(
                                self._ctx.step_model_selection_reason or self._ctx.model_selection_reason
                            ),
                            usage=provider_usage,
                        )
                    )

    async def _update_step_execution_gate(self, step_exec_id: int, gate: GateCheckResult) -> None:
        """Record gate check result on the StepExecution."""
        async with await get_session(self._ctx.project_dir) as session, session.begin():
            record = await session.get(StepExecution, step_exec_id)
            if record:
                record.gate_check_result = gate.reason
                record.status = "gate_failed"

    async def _append_step_note(self, step_exec_id: int, record: StepRecord, note: str) -> None:
        """Add *note*, a passing gate's caveat, to the step's summary so the run shows it."""
        if record.result is None:
            return
        record.result.summary = f"{record.result.summary}. {note}" if record.result.summary else note
        try:
            async with await get_session(self._ctx.project_dir) as session, session.begin():
                row = await session.get(StepExecution, step_exec_id)
                if row:
                    row.output_summary = record.result.summary
        except Exception:  # noqa: BLE001 (non-fatal: DB bookkeeping failure must not fail a passed step)
            log.warning("workflow.step_exec.note_failed", step=record.step_name, exc_info=True)

    async def _record_failure(
        self, step_name: str, failure_type: str, message: str, *, announced: bool = False
    ) -> None:
        """Create a FailureRecord for dashboard observability.

        ``announced`` stores ``FAILURE_ANNOUNCED_KEY`` in the record's context: the engine sent the FAILED push.
        """
        async with await get_session(self._ctx.project_dir) as session, session.begin():
            failure = FailureRecord(
                task_run_id=self._task_run_id,
                step_name=step_name,
                failure_type=failure_type,
                message=message,
                context={
                    "issue": self._ctx.issue_number or "",
                    "label": self._ctx.display_label,
                    "branch": self._ctx.branch_name,
                    "cost_usd": str(self._ctx.cost_usd),
                    **({FAILURE_ANNOUNCED_KEY: True} if announced else {}),
                },
            )
            session.add(failure)
