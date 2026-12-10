"""Run persistence: TaskRun, StepExecution and CostRecord CRUD for dashboard-spawned agents.

Makes no ``gh`` reads of its own: those live in ``sova.runs.gh_reads`` and the outcome policy that uses them in
``sova.runs.outcome``. Finalizing or downgrading a failed run still awaits ``recovery.rollback_issue_state()``, which
can call the tracker to restore the issue's state.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, NamedTuple

from sqlalchemy.exc import SQLAlchemyError

from sova.core.state import OUTCOME_UNVERIFIED_KEY, TASK_RUN_TERMINAL, TaskStatus
from sova.db.session import get_session
from sova.ipc.control import EXIT_OUTCOME_UNKNOWN, normalize_signal_exit
from sova.llm.phase_usage import PhaseTally
from sova.runs import hooks
from sova.runs.pool import AgentState
from sova.utils.formatting import format_cost_usd
from sova.utils.logging import get_logger

try:
    import psutil

    _PSUTIL_AVAILABLE = True
except ImportError:
    _PSUTIL_AVAILABLE = False

log = get_logger(component="runs.db")

_ERROR_MESSAGE_MAX_LENGTH = 2000
_OUTPUT_TAIL_MAX_LINES = 20
_OUTPUT_TAIL_MAX_CHARS = 500
_OUTPUT_LINE_MAX_CHARS = 2000


def _classify_exit_status(exit_code: int, agent: AgentState) -> tuple[str, str | None]:
    """Classify a nonzero process exit into (status, termination_reason).

    A ``TerminationRecord`` on the process wrapper means an in-process caller
    (dashboard stop button, watchdog) sent the signal itself: the cause wins
    regardless of the exact exit code, even if ``stop()`` escalated from
    SIGTERM to SIGKILL along the way (the record still names the original
    deliberate cause). With no record, a signal-shaped exit (either form,
    see ``normalize_signal_exit()``) means something external killed the
    process (OOM, `pkill`, a supervisor sending SIGTERM); an ordinary nonzero
    exit with no signal shape is a plain application failure.
    """
    record = agent.process.termination_record if agent.process is not None else None
    if record is not None:
        return TaskStatus.STOPPED, record.cause
    if exit_code == EXIT_OUTCOME_UNKNOWN:
        return TaskStatus.INTERRUPTED, "outcome_unknown"
    if normalize_signal_exit(exit_code) is not None:
        return TaskStatus.INTERRUPTED, "external_signal"
    return TaskStatus.FAILED, None


def _memory_snapshot_text() -> str | None:
    """Best-effort system memory snapshot for an external-signal exit.

    Fails open (returns None) when psutil is unavailable or raises, so a
    missing snapshot never blocks or fails finalization: it only means the
    resulting error message carries less context for distinguishing an OOM
    kill from an external stop while the machine was idle.
    """
    if not _PSUTIL_AVAILABLE:
        return None
    try:
        mem = psutil.virtual_memory()
        available_gb = mem.available / (1024**3)
        total_gb = mem.total / (1024**3)
        return f"memory at exit: {available_gb:.2f}GB available / {total_gb:.2f}GB total"
    except Exception:  # noqa: BLE001 (snapshot is diagnostic only; any failure means "no snapshot")
        log.debug("finalize.memory_snapshot_failed", exc_info=True)
        return None


def _build_exit_failure_message(exit_code: int, output_lines: Sequence[str], current_step: str | None) -> str:
    """Build an enriched failure message for a process that exited nonzero with no structured LLM error.

    Includes a bounded tail of captured output and the last recorded step name instead of
    just the bare exit code. The fully assembled message is a single line (readable in table
    cells and log lines) and length-bounded, so concatenating an already-truncated output tail
    with the step name can never bloat the row. The output tail is raw agent stdout/stderr, so
    it is redacted before truncation (a secret could otherwise straddle the truncation boundary
    and survive redaction as a mangled fragment): this field is displayed on the dashboard and
    pushed to an external telemetry hub (see telemetry_push.py), unlike the full per-line output
    which never leaves the local DB/log viewer. Each raw line is bounded before joining so a
    single oversized line (e.g. a large stream-json text block) cannot make the redaction scan
    arbitrarily expensive while this function runs inside _finalize_task_run()'s DB transaction.
    """
    import itertools

    from sova.llm.egress import scan_and_redact

    tail = list(itertools.islice(reversed(output_lines), _OUTPUT_TAIL_MAX_LINES))[::-1]
    tail = [line[:_OUTPUT_LINE_MAX_CHARS] for line in tail]
    tail_text = ""
    if tail:
        tail_text = scan_and_redact("\n".join(tail)).redacted_text[-_OUTPUT_TAIL_MAX_CHARS:]

    if exit_code == EXIT_OUTCOME_UNKNOWN:
        message = "Outcome unknown: the adopted agent exited and left no status, handoff or result to read"
    else:
        message = f"Process exited with code {exit_code}"
    if current_step and current_step != "agent":
        message += f" (step={current_step})"
    if tail_text:
        tail_line = " | ".join(tail_text.splitlines())
        message += f"; last output: {tail_line}"

    return message[:_ERROR_MESSAGE_MAX_LENGTH]


# Key in TaskRun.assessment_json recording how the launch's suitability check went, so a resume of the run
# can tell a run the user chose to launch anyway from one that was checked and passed.
SUITABILITY_CHECK_KEY = "suitability_check"
SUITABILITY_OVERRIDDEN = "overridden"  # the user confirmed "Launch anyway" on an epic or human-only issue
SUITABILITY_SKIPPED = "skipped"  # an autonomous or continuation launch, which never enforces the check
# A resume of a run carrying one of these is not refused for the issue's suitability.
SUITABILITY_RESUMABLE = frozenset({SUITABILITY_OVERRIDDEN, SUITABILITY_SKIPPED})


async def _load_suitability_check(run_id: int, project_dir: Path) -> str | None:
    """How the suitability check went for run *run_id* (see ``SUITABILITY_CHECK_KEY``), None when unrecorded.

    Unrecorded covers a run that was enforced and passed, one that predates the marker, and a read failure
    (logged): the resume is then checked like a fresh launch, which is the safe side.
    """
    try:
        from sova.db.models import TaskRun

        async with await get_session(project_dir=project_dir) as session:
            task_run = await session.get(TaskRun, run_id)
            value = (task_run.assessment_json or {}).get(SUITABILITY_CHECK_KEY) if task_run else None
            return value if isinstance(value, str) else None
    except (OSError, RuntimeError, SQLAlchemyError):
        log.warning("task_run.suitability_check_read_failed", run_id=run_id, exc_info=True)
        return None


# Key in TaskRun.assessment_json recording the tracker state the issue had when this run was launched, written
# with the run itself (``_create_task_run(assessment=...)``) so a failed run restores exactly what it changed and
# nothing it did not set, and no later read-modify-write can lose it.
PRIOR_STATE_KEY = "prior_state"


async def _load_task_run_role(run_id: int, issue: str, project_dir: Path) -> str | None:
    """Read the saved role for this issue, propagating database failures."""
    from sova.db.models import TaskRun

    async with await get_session(project_dir=project_dir) as session:
        run = await session.get(TaskRun, run_id)
        if run is not None and run.issue_number == (issue or None):
            return run.role or None
        return None


async def _create_task_run(
    issue: str | None,
    role: str,
    project_dir: Path,
    *,
    pid: int | None = None,
    pr_number: int | None = None,
    assessment: dict | None = None,
    start_error: str | None = None,
) -> int | None:
    """Create a TaskRun, already failed if the launch ended before spawn."""
    try:
        from sova.db.models import TaskRun

        async with await get_session(project_dir=project_dir) as session:
            async with session.begin():
                task_run = TaskRun(
                    issue_number=issue or None,
                    role=role,
                    status=TaskStatus.FAILED.value if start_error is not None else TaskStatus.RUNNING.value,
                    current_step="agent",
                    error_message=start_error,
                    ended_at=datetime.now(timezone.utc) if start_error is not None else None,
                    pid=pid,
                    pr_number=pr_number,
                    assessment_json=assessment,
                )
                session.add(task_run)
                await session.flush()
                run_id = task_run.id
        log.info("task_run.created", run_id=run_id, issue=issue or "(none)")
        return run_id
    except (OSError, RuntimeError, SQLAlchemyError):
        log.warning("task_run.create_failed", exc_info=True)
        return None


async def _update_task_run_pid(run_id: int, pid: int, project_dir: Path) -> None:
    """Set the PID on an existing TaskRun after process spawn."""
    try:
        from sova.db.models import TaskRun

        async with await get_session(project_dir=project_dir) as session:
            async with session.begin():
                task_run = await session.get(TaskRun, run_id)
                if task_run:
                    task_run.pid = pid
    except (OSError, RuntimeError, SQLAlchemyError):
        log.warning("task_run.pid_update_failed", run_id=run_id, exc_info=True)


async def _update_task_run_output_path(run_id: int, output_path: str, project_dir: Path) -> None:
    """Store the output file path on a TaskRun for reconnection after restart."""
    try:
        from sova.db.models import TaskRun

        async with await get_session(project_dir=project_dir) as session:
            async with session.begin():
                task_run = await session.get(TaskRun, run_id)
                if task_run:
                    task_run.output_file_path = output_path
    except (OSError, RuntimeError, SQLAlchemyError):
        log.warning("task_run.output_path_update_failed", run_id=run_id, exc_info=True)


async def _finalize_orphaned_run(run_id: int, project_dir: Path) -> None:
    """Mark a TaskRun as failed when the process never started."""
    try:
        from sova.db.models import TaskRun

        async with await get_session(project_dir=project_dir) as session:
            async with session.begin():
                task_run = await session.get(TaskRun, run_id)
                if task_run:
                    task_run.status = TaskStatus.FAILED
                    task_run.error_message = "Process spawn failed"
                    task_run.ended_at = datetime.now(timezone.utc)
    except (OSError, RuntimeError, SQLAlchemyError):
        log.warning("task_run.orphan_cleanup_failed", run_id=run_id, exc_info=True)


def _read_file_handoff(project_dir: Path, issue: str = "") -> dict | None:
    """Read file-based handoff details (sync I/O, call outside async transactions)."""
    try:
        from sova.ipc.handoff import read_handoff_file

        handoff = read_handoff_file(project_dir, issue=issue or None)
        if handoff is None:
            return None
        return {
            "issue": handoff.issue,
            "pr_number": handoff.pr_number,
            "details": handoff.details,
            "source": handoff.source,
        }
    except (OSError, ValueError, TypeError):
        log.debug("task_run.file_handoff_read_failed", exc_info=True)
        return None


def _apply_file_handoff(task_run: object, file_handoff: dict | None, run_id: int) -> None:
    """Apply file-based handoff to a TaskRun if it matches by issue or PR."""
    if not file_handoff:
        return
    handoff_issue = str(file_handoff["issue"]).lstrip("#").strip() if file_handoff["issue"] else ""
    run_issue = str(task_run.issue_number).lstrip("#").strip() if task_run.issue_number else ""
    issue_match = (handoff_issue and run_issue and handoff_issue == run_issue) or (not handoff_issue and not run_issue)
    pr_match = file_handoff["pr_number"] and file_handoff["pr_number"] == task_run.pr_number
    if issue_match or pr_match:
        task_run.handoff_json = file_handoff["details"]
        log.info("task_run.file_handoff_persisted", run_id=run_id, source=file_handoff["source"])


def _emit_finalize_event(
    run_id: int, *, status: str, exit_code: int, agent: AgentState, cost: Decimal, outcome_error: str | None = None
) -> None:
    """Emit a feed event for task run finalization."""
    issue = agent.issue
    label = f"#{issue}" if issue else "Agent"
    role_label = (agent.role or "agent").capitalize()
    if status in (TaskStatus.FAILED, TaskStatus.INTERRUPTED):
        sev = "error"
    elif status == TaskStatus.STOPPED:
        sev = "warning"
    else:
        sev = "success"
    if outcome_error is not None:
        detail = outcome_error
    elif exit_code == EXIT_OUTCOME_UNKNOWN:
        detail = "Outcome unknown (adopted run)"
    else:
        detail = f"Exit code: {exit_code}" if exit_code != 0 else None
    hooks.emit_feed(
        f"{label} {role_label} {status}",
        severity=sev,
        detail=detail,
        category="agent",
        metadata={"run_id": run_id, "issue": issue, "role": agent.role, "cost_usd": str(cost)},
    )


async def _handle_terminal_status(task_run: object, file_handoff: dict | None, session: object, run_id: int) -> None:
    """Handle already-terminal TaskRun status (apply handoff and finalize steps)."""
    log.info("task_run.already_terminal", run_id=run_id, status=task_run.status)
    # Apply file handoff even for already-terminal runs. WorkflowEngine
    # finalizes status in the subprocess before exiting, but write_handoff()
    # there may target the wrong DB when CWD is a linked worktree. Persisting
    # here (dashboard context, correct project_dir) ensures every other
    # consumer of TaskRun.handoff_json can always find it.
    if not task_run.handoff_json:
        _apply_file_handoff(task_run, file_handoff, run_id)
    # A run that ended must not leave a pending PR queue entry for the throttle loop to create a PR from
    # later; the create_pr step cancels its own, so this catches one a killed subprocess never reached.
    await _dequeue_pr_entry(session, run_id)
    await _finalize_orphaned_steps(session, run_id)


def _record_cost(task_run: object, run_id: int, cost: Decimal, agent: AgentState, session: object) -> None:
    """Record cost for a completed task run.

    Gated on ``last_result_cost is not None`` (a terminal result actually
    arrived), not on it being truthy: a Codex subscription run's terminal
    result reports a confirmed, verified ``$0``, and the earlier
    ``agent.last_result_cost and agent.last_result_cost > 0`` check treated
    that falsy-but-legitimate zero the same as "no terminal event arrived",
    silently dropping the record (and the model/token data with it) for
    every zero-cost runtime.
    """
    from sova.db.models import CostRecord

    if agent.last_result_cost is None and agent.runtime_model is None:
        return
    cost_record = CostRecord(
        task_run_id=run_id,
        phase="agent",
        issue=task_run.issue_number or "",
        # runtime_name (the spawning AgentRuntime's own name, e.g. "codex")
        # before the hardcoded Claude Code default: a runtime whose stream
        # reported no model of its own must never be mislabeled as Claude.
        # Excludes "claude-code" from that fallback: _parse_stream_line's
        # inline branch now sets runtime_model to the real model id from
        # every Claude Code "result" event (build_claude_cli_result), so
        # runtime_name="claude-code" reaching here means no result event
        # arrived at all, not that the runtime ignored the model override.
        # Falling through to the runtime name there would relabel every such
        # run from the historical "claude" literal to "claude-code" (a
        # runtime name, not a model id), splitting cost_service's
        # by-model aggregation across two labels for the same thing.
        model=agent.runtime_model or (agent.runtime_name if agent.runtime_name != "claude-code" else None) or "claude",
        cost_usd=cost,
        cost_source=agent.last_result_cost_source.value if agent.last_result_cost_source else None,
        input_tokens=agent.last_result_input_tokens or 0,
        output_tokens=agent.last_result_output_tokens or 0,
        cache_tokens=(agent.last_result_cache_read_tokens or 0) + (agent.last_result_cache_write_tokens or 0),
        cache_read_tokens=agent.last_result_cache_read_tokens,
        cache_write_tokens=agent.last_result_cache_write_tokens,
        reasoning_tokens=agent.last_result_reasoning_tokens,
        num_turns=agent.last_result_num_turns if isinstance(agent.last_result_num_turns, int) else None,
    )
    session.add(cost_record)


async def _dequeue_pr_entry(session: object, run_id: int) -> None:
    """Cancel pending PR queue entries on terminal transition.

    Runs inside the caller's finalize transaction, so the dequeue gets a savepoint: a failed statement
    otherwise leaves the session needing a rollback, and the handoff and step finalization that follow
    would be lost with it.
    """
    try:
        from sova.supervisor.pr_throttle import dequeue as pr_dequeue

        async with session.begin_nested():
            await pr_dequeue(session, task_run_id=run_id)
    except (SQLAlchemyError, OSError):
        log.warning("task_run.pr_dequeue_failed", run_id=run_id, exc_info=True)


async def _finalize_task_run(
    run_id: int, *, exit_code: int, agent: AgentState, outcome_error: str | None = None
) -> bool:
    """Update the TaskRun with final status and cost.

    Status is only updated if not already terminal (the WorkflowEngine may
    have set it first). Cost is always updated from the stream output since
    it includes Claude Code's own overhead.

    Returns True if the status was actually transitioned (not already terminal).
    """
    try:
        from sova.db.models import TaskRun

        if exit_code == 0:
            status, termination_reason = TaskStatus.DONE, None
        else:
            status, termination_reason = _classify_exit_status(exit_code, agent)
        cost = Decimal(str(agent.last_result_cost)) if agent.last_result_cost else Decimal("0")
        file_handoff = _read_file_handoff(agent.project_dir, issue=agent.issue)

        async with await get_session(project_dir=agent.project_dir) as session:
            async with session.begin():
                task_run = await session.get(TaskRun, run_id)
                if task_run is None:
                    return False

                if cost > 0:
                    task_run.total_cost_usd = cost

                if isinstance(agent.runtime_session_id, str) and agent.runtime_session_id:
                    # Diagnostics only: merged under a dedicated key rather than
                    # overwriting assessment_json, which confidence scoring may
                    # already have populated. Reassigned wholesale (not mutated
                    # in place) so SQLAlchemy's JSON change tracking sees it.
                    # Written before the terminal-status early return below:
                    # for a run the inner `sova run` already finalized (the
                    # common path for a spawned pipeline role, see the
                    # --run-id passthrough in architecture.md), that return
                    # fires first, so anything after it never records the id.
                    task_run.assessment_json = {
                        **(task_run.assessment_json or {}),
                        "runtime": {"session_id": agent.runtime_session_id},
                    }

                # Before the terminal-status return, for the same reason as the session id above.
                # Tokens, turns and time only: no dollar figure is apportioned to a phase.
                if isinstance(agent.phase_tally, PhaseTally):
                    phase_usage = agent.phase_tally.snapshot()
                    if phase_usage is not None:
                        task_run.phase_usage = phase_usage

                if task_run.status in TASK_RUN_TERMINAL:
                    await _handle_terminal_status(task_run, file_handoff, session, run_id)
                    return False

                task_run.status = status
                task_run.termination_reason = termination_reason
                task_run.ended_at = datetime.now(timezone.utc)
                if exit_code != 0:
                    message = outcome_error
                    if message is None:
                        message = _build_exit_failure_message(exit_code, agent.output_lines, task_run.current_step)
                    if termination_reason == "external_signal":
                        snapshot = _memory_snapshot_text()
                        if snapshot:
                            message = f"{message}; {snapshot}"[:_ERROR_MESSAGE_MAX_LENGTH]
                    task_run.error_message = message

                _record_cost(task_run, run_id, cost, agent, session)

                if not task_run.handoff_json:
                    _apply_file_handoff(task_run, file_handoff, run_id)

                await _dequeue_pr_entry(session, run_id)
                await _finalize_orphaned_steps(session, run_id)

        log.info("task_run.finalized", run_id=run_id, status=status, cost=float(cost))
        _emit_finalize_event(
            run_id, status=status, exit_code=exit_code, agent=agent, cost=cost, outcome_error=outcome_error
        )

        # A lost triage exit or an unverified update does not prove the run owns the current labels.
        triage_unverified = agent.role == "triage" and (outcome_error is not None or exit_code == EXIT_OUTCOME_UNKNOWN)
        if status in (TaskStatus.FAILED, TaskStatus.INTERRUPTED, TaskStatus.STOPPED) and not triage_unverified:
            from sova.runs.recovery import rollback_issue_state

            try:
                await rollback_issue_state(run_id, agent.project_dir)
            except Exception:  # noqa: BLE001 (rollback is best-effort; finalization must complete regardless)
                log.debug("task_run.rollback_on_finalize_failed", run_id=run_id, exc_info=True)

        return True
    except Exception:  # noqa: BLE001 (finalization boundary spans DB, file I/O and agent state; must not crash exit handling)
        log.warning("task_run.finalize_failed", exc_info=True)
        return False


async def _get_task_run_status(run_id: int, project_dir: Path) -> str | None:
    """Read the TaskRun's current status, the authoritative outcome for a terminal-state broadcast.

    ``_finalize_task_run``'s exit-code-derived status only matches the row it
    wrote when this call actually transitioned it: on the already-terminal
    early return, or after a later downgrade (``_downgrade_to_failed``), the
    locally computed status diverges from what the DB holds. Returns None
    (rather than raising) so a caller can fall back to its own best-effort
    value instead of losing the notification entirely.
    """
    try:
        from sova.db.models import TaskRun

        async with await get_session(project_dir=project_dir) as session:
            task_run = await session.get(TaskRun, run_id)
            return task_run.status if task_run is not None else None
    except (SQLAlchemyError, OSError):
        log.debug("task_run.status_read_failed", run_id=run_id, exc_info=True)
        return None


async def _has_wrapped_failure(run_id: int, project_dir: Path) -> bool:
    """True when ``sova run`` already recorded this run ``failed`` for a wrapped role (``WRAPPED_FAILURE_KEY``).

    The wrapping agent's own exit is 0 once it ends its turn, so ``_wait_and_finalize`` reads the stored row to
    keep that 0 from announcing a success (notification, lifecycle phase, auto-handoff) the row contradicts.
    False (rather than raising) when the row cannot be read: the exit code then stands as before.
    """
    try:
        from sova.core.state import WRAPPED_FAILURE_KEY
        from sova.db.models import TaskRun

        async with await get_session(project_dir=project_dir) as session:
            task_run = await session.get(TaskRun, run_id)
            return (
                task_run is not None
                and task_run.status == TaskStatus.FAILED
                and bool((task_run.assessment_json or {}).get(WRAPPED_FAILURE_KEY))
            )
    except (SQLAlchemyError, OSError):
        log.debug("task_run.wrapped_failure_read_failed", run_id=run_id, exc_info=True)
        return False


async def _engine_announced_failure(run_id: int, project_dir: Path) -> bool:
    """True when the workflow engine already sent the FAILED push for this run (its newest FailureRecord says so).

    Only the newest record counts: an earlier announced failure says nothing about how the run last failed.

    Fails toward False: an unreadable DB costs a possible duplicate push, never a silent failed run.
    """
    try:
        from sqlalchemy import select

        from sova.db.models import FAILURE_ANNOUNCED_KEY, FailureRecord

        async with await get_session(project_dir=project_dir) as session:
            latest = await session.scalar(
                select(FailureRecord.context)
                .where(FailureRecord.task_run_id == run_id)
                .order_by(FailureRecord.id.desc())
                .limit(1)
            )
            return isinstance(latest, dict) and latest.get(FAILURE_ANNOUNCED_KEY) is True
    except (SQLAlchemyError, OSError):
        log.debug("task_run.failure_marker_read_failed", run_id=run_id, exc_info=True)
        return False


async def _engine_announced_finish(run_id: int, project_dir: Path) -> bool:
    """True when this run's ``done`` was already announced: the engine sent the FINISHED notice itself, or a person
    approved the paused run straight to ``done`` (its pause notice was the announcement).

    Read from the marker the engine's ``_finalize`` (``FINISH_ANNOUNCED_KEY``) or the approval's claim
    (``APPROVAL_CLAIMED_KEY``) stores on the run, not from its role: any run that goes through the engine carries
    the first, and a ``done`` with neither was announced by nobody else.

    Fails toward False: an unreadable DB costs a possible duplicate notice, never a silent finish.
    """
    try:
        from sova.db.models import APPROVAL_CLAIMED_KEY, FINISH_ANNOUNCED_KEY, TaskRun

        async with await get_session(project_dir=project_dir) as session:
            task_run = await session.get(TaskRun, run_id)
            assessment = task_run.assessment_json if task_run is not None else None
            return isinstance(assessment, dict) and any(
                assessment.get(key) is True for key in (FINISH_ANNOUNCED_KEY, APPROVAL_CLAIMED_KEY)
            )
    except (SQLAlchemyError, OSError):
        log.debug("task_run.finish_marker_read_failed", run_id=run_id, exc_info=True)
        return False


async def _engine_announced_pause(run_id: int, project_dir: Path) -> bool:
    """True when the engine's notice of this run's approval pause was sent (``PAUSE_ANNOUNCED_KEY`` on the run).

    The marker is written only after the pause's sends completed, so a worker that died between recording
    ``awaiting_approval`` and sending the notice leaves it unset and the dashboard's exit summary announces the pause.

    Fails toward False: an unreadable DB costs a possible duplicate notice, never a pause nobody heard of.
    """
    try:
        from sova.db.models import PAUSE_ANNOUNCED_KEY, TaskRun

        async with await get_session(project_dir=project_dir) as session:
            task_run = await session.get(TaskRun, run_id)
            assessment = task_run.assessment_json if task_run is not None else None
            return isinstance(assessment, dict) and assessment.get(PAUSE_ANNOUNCED_KEY) is True
    except (SQLAlchemyError, OSError):
        log.debug("task_run.pause_marker_read_failed", run_id=run_id, exc_info=True)
        return False


async def _finalize_orphaned_steps(session: object, run_id: int) -> None:
    """Mark any StepExecution records still in 'running' as 'interrupted'.

    Called inside the _finalize_task_run transaction so the step status
    is consistent with the terminal TaskRun status. Without this, the
    dashboard step progress bar shows "running" for a step in a "done"
    or "failed" run.
    """
    try:
        from sqlalchemy import update

        from sova.db.models import StepExecution

        result = await session.execute(
            update(StepExecution)
            .where(StepExecution.task_run_id == run_id)
            .where(StepExecution.status == "running")
            .values(status="interrupted", ended_at=datetime.now(timezone.utc))
        )
        if result.rowcount:
            log.info("task_run.orphaned_steps_finalized", run_id=run_id, count=result.rowcount)
    except (OSError, SQLAlchemyError):
        log.debug("task_run.orphaned_steps_finalize_failed", run_id=run_id, exc_info=True)


async def _fetch_output_lines(run_id: int, project_dir: Path | None) -> list[str] | None:
    """Fetch output lines for a TaskRun. Returns None if no lines exist or on error."""
    from sova.db.models import OutputLine

    try:
        async with await get_session(project_dir=project_dir) as session:
            async with session.begin():
                from sqlalchemy import select

                stmt = select(OutputLine.text).where(OutputLine.task_run_id == run_id).order_by(OutputLine.line_number)
                result = await session.execute(stmt)
                rows = [row[0] for row in result.fetchall()]
                return rows or None
    except (OSError, RuntimeError, SQLAlchemyError):
        log.debug("fetch_output_lines.failed", run_id=run_id, exc_info=True)
        return None


async def _downgrade_to_failed(run_id: int, reason: str, project_dir: Path, *, status: str = TaskStatus.FAILED) -> None:
    """Downgrade a 'done' TaskRun to a failure status with the given reason.

    ``status`` is "interrupted" when the outcome could not be verified rather
    than verified as bad (a network-blocked validation): the work may well have
    succeeded, so recording a definite failure would be an accusation the
    evidence does not support. "interrupted" also makes the run eligible for
    the network self-heal pass.
    """
    try:
        from sova.db.models import TaskRun

        async with await get_session(project_dir=project_dir) as session:
            async with session.begin():
                task_run = await session.get(TaskRun, run_id)
                if task_run and task_run.status == TaskStatus.DONE:
                    task_run.status = status
                    task_run.error_message = reason
                    if status == TaskStatus.INTERRUPTED:
                        # Marks the reason as an unverified outcome's, not a restart's (OUTCOME_UNVERIFIED_KEY).
                        task_run.assessment_json = {**(task_run.assessment_json or {}), OUTCOME_UNVERIFIED_KEY: True}
                    log.warning("task_run.downgraded", run_id=run_id, reason=reason, status=status)

        from sova.runs.recovery import rollback_issue_state

        try:
            await rollback_issue_state(run_id, project_dir)
        except Exception:  # noqa: BLE001 (rollback is best-effort; the downgrade must still be recorded)
            log.debug("task_run.rollback_on_downgrade_failed", run_id=run_id, exc_info=True)
    except (OSError, RuntimeError, SQLAlchemyError):
        log.warning("task_run.downgrade_failed", run_id=run_id, exc_info=True)


async def _fetch_run_states(run_ids: list[int]) -> dict[int, dict]:
    """Fetch current_step, status, and cost from the DB for running agents."""
    if not run_ids:
        return {}
    try:
        from sqlalchemy import select

        from sova.db.models import TaskRun

        async with await get_session() as session:
            async with session.begin():
                stmt = select(TaskRun).where(TaskRun.id.in_(run_ids))
                result = await session.execute(stmt)
                runs = result.scalars().all()
        return {
            r.id: {
                "current_step": r.current_step or "agent",
                "status": r.status,
                "cost_usd": format_cost_usd(r.total_cost_usd),
                "pr_number": r.pr_number,
            }
            for r in runs
        }
    except (OSError, RuntimeError, SQLAlchemyError):
        log.debug("fetch_run_states.failed", exc_info=True)
        return {}


class FailedStep(NamedTuple):
    """A failed run's identity and its latest failed step, as "mark step done" previews and executes it."""

    run_id: int
    issue: str
    role: str
    run_status: str
    step_name: str
    # The step a user last marked done by hand ("" when none): a resume refused after the mark continues from it.
    marked_step: str = ""


_MARKED_DONE_PREFIX = "Marked done by "
_ORIGINAL_SUMMARY_SEPARATOR = "\n\nOriginal: "


def _current_failed_step_query(run_id: int) -> Any:
    """The run's current failed step: the newest step whose own latest execution failed.

    An older failure of a step that was later retried successfully (or marked done) is history, not the failure a
    resume would continue from, so only each step's latest execution counts.
    """
    from sqlalchemy import func, select

    from sova.db.models import StepExecution

    latest = (
        select(func.max(StepExecution.id))
        .where(StepExecution.task_run_id == run_id)
        .group_by(StepExecution.step_name)
        .scalar_subquery()
    )
    return (
        select(StepExecution)
        .where(StepExecution.id.in_(latest), StepExecution.status == "failed")
        .order_by(StepExecution.id.desc())
        .limit(1)
    )


async def find_failed_step(run_id: int, *, project_dir: Path) -> FailedStep | None:
    """The run's status and its current failed step (``step_name`` is "" when it has none), or None for no such run.

    The current failed step is the newest step whose latest execution failed (``_current_failed_step_query``).
    """
    from sqlalchemy import select

    from sova.db.models import StepExecution, TaskRun

    async with await get_session(project_dir=project_dir) as session:
        task_run = await session.get(TaskRun, run_id)
        if task_run is None:
            return None
        failed = await session.scalar(_current_failed_step_query(run_id))
        step = failed.step_name if failed is not None else ""
        marked = await session.scalar(
            select(StepExecution.step_name)
            .where(StepExecution.task_run_id == run_id, StepExecution.output_summary.startswith(_MARKED_DONE_PREFIX))
            .order_by(StepExecution.id.desc())
            .limit(1)
        )
        issue = task_run.issue_number or ""
        return FailedStep(run_id, issue, task_run.role, task_run.status, step or "", marked or "")


async def mark_failed_step_done(
    run_id: int, *, step_name: str, confirmed_by: str, reason: str, project_dir: Path
) -> str | None:
    """Mark a failed run's failed step done, so a resume continues from the step after it.

    Replaces the hand edit of ``.claude/sova.db``. Refuses (returns the reason) unless the run is still failed and
    ``step_name`` is its latest failed step. The audit is written on the run: the step's ``output_summary`` names who
    confirmed it and why, and that step's open failure records are resolved by that user with the same note in their
    context. Returns None on success. The write is shielded: a cancelled confirm cannot interrupt its commit.
    An empty ``confirmed_by`` is refused: a manual override is never recorded without who confirmed it.
    """
    if not confirmed_by.strip():
        return "No confirming user: set github_user (sova config set github_user <login>) before marking a step done"
    refusal = await asyncio.shield(
        _mark_failed_step_done_tx(
            run_id, step_name=step_name, confirmed_by=confirmed_by, reason=reason, project_dir=project_dir
        )
    )
    if refusal is None:
        log.info("agent_db.step_marked_done", run_id=run_id, step=step_name, confirmed_by=confirmed_by)
    return refusal


async def _mark_failed_step_done_tx(
    run_id: int, *, step_name: str, confirmed_by: str, reason: str, project_dir: Path
) -> str | None:
    """The one transaction behind ``mark_failed_step_done()``: the refusal reason, or None once committed."""
    from sqlalchemy import select

    from sova.db.models import FAILURE_RESOLVED_BY_MAX_LENGTH, FailureRecord, TaskRun

    note = {"by": confirmed_by, "reason": reason, "at": datetime.now(timezone.utc).isoformat()}
    async with await get_session(project_dir=project_dir) as session, session.begin():
        task_run = await session.get(TaskRun, run_id)
        if task_run is None:
            return f"Run #{run_id} not found"
        if task_run.status != TaskStatus.FAILED:
            return f"Run #{run_id} is {task_run.status}, not failed"
        step = await session.scalar(_current_failed_step_query(run_id))
        if step is None or step.step_name != step_name:
            return f"Step {step_name} is not the failed step of run #{run_id}"
        step.status = "done"
        # The note leads (find_failed_step matches its prefix); what had failed stays after it for the audit.
        original = (step.output_summary or "").strip()
        step.output_summary = f"{_MARKED_DONE_PREFIX}{confirmed_by}: {reason}" + (
            f"{_ORIGINAL_SUMMARY_SEPARATOR}{original}" if original else ""
        )
        records = await session.scalars(
            select(FailureRecord).where(
                FailureRecord.task_run_id == run_id,
                FailureRecord.step_name == step_name,
                FailureRecord.resolved.is_(False),
            )
        )
        for record in records:
            record.resolved = True
            record.resolved_by = confirmed_by[:FAILURE_RESOLVED_BY_MAX_LENGTH]
            # A new dict, never an in-place edit: SQLAlchemy does not track a mutated JSON value.
            record.context = {**(record.context or {}), "manual_resolution": note}
    return None
