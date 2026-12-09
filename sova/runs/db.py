"""Agent DB persistence: TaskRun/CostRecord CRUD for dashboard-spawned agents.

Separated from agent_lifecycle to keep DB logic focused and testable.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Sequence
from contextvars import ContextVar
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

from sqlalchemy.exc import SQLAlchemyError

from sova.adapters.base import TaskState
from sova.config.loader import load_config
from sova.core.state import OUTCOME_UNVERIFIED_KEY, TaskStatus
from sova.db.session import get_session
from sova.ipc.control import EXIT_OUTCOME_UNKNOWN, normalize_signal_exit
from sova.llm.phase_usage import PhaseTally
from sova.runs import hooks
from sova.runs.context import _resolve_project_gh_env, jira_credential_error
from sova.runs.pool import AgentState
from sova.utils.formatting import format_cost_usd
from sova.utils.logging import get_logger
from sova.utils.review_markers import SOVA_ADDRESSED_MARKER_RE, SOVA_VERDICT_MARKER_RE

if TYPE_CHECKING:
    from sova.core.pr_diff_guard import PinDowngrade

try:
    import psutil

    _PSUTIL_AVAILABLE = True
except ImportError:
    _PSUTIL_AVAILABLE = False

log = get_logger(component="dashboard.agent_db")

_HEX_SHA_RE = re.compile(r"[0-9a-fA-F]{7,64}")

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
        return "stopped", record.cause
    if exit_code == EXIT_OUTCOME_UNKNOWN:
        return "interrupted", "outcome_unknown"
    if normalize_signal_exit(exit_code) is not None:
        return "interrupted", "external_signal"
    return "failed", None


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
                    task_run.status = "failed"
                    task_run.error_message = "Process spawn failed"
                    task_run.ended_at = datetime.now(timezone.utc)
    except (OSError, RuntimeError, SQLAlchemyError):
        log.warning("task_run.orphan_cleanup_failed", run_id=run_id, exc_info=True)


_TERMINAL_STATUSES = frozenset({"done", "failed", "rejected", "interrupted", "paused", "awaiting_approval", "stopped"})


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
    if status in ("failed", "interrupted"):
        sev = "error"
    elif status == "stopped":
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
            status, termination_reason = "done", None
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

                if task_run.status in _TERMINAL_STATUSES:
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
        if status in ("failed", "interrupted", "stopped") and not triage_unverified:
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
                and task_run.status == "failed"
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


# The project gh environments one outcome validation resolved, by project, so its several PR reads pay for one
# config load and `gh auth token` each rather than one per read. Set by `_validate_command_outcome()` for exactly
# the duration of its validator; unset (None) everywhere else, where each read resolves its own.
_validation_gh_envs: ContextVar[dict[Path, dict[str, str] | None] | None] = ContextVar(
    "_validation_gh_envs", default=None
)


async def _project_gh_env(project_dir: Path) -> dict[str, str] | None:
    """The project's ``gh`` environment, resolved once per outcome validation (``_validation_gh_envs``)."""
    resolved = _validation_gh_envs.get()
    if resolved is None:
        return await _resolve_project_gh_env(project_dir)
    if project_dir not in resolved:
        resolved[project_dir] = await _resolve_project_gh_env(project_dir)
    return resolved[project_dir]


async def _fetch_pr_fields(
    pr_number: int,
    project_dir: Path,
    fields: str,
    jq_expr: str,
    *,
    cwd: Path | None = None,
    warn_event: str | None = None,
) -> tuple[str | None, bool]:
    """Fetch PR fields via gh CLI with standard timeout and error handling.

    Returns ``(value, network_blocked)``: the stripped stdout on success, else
    None plus whether the call failed because the network was unreachable.
    Callers need that second value to tell "verified: nothing happened" apart
    from "could not verify", which during an outage is the difference between
    blaming the agent and reporting the outage.

    ``gh`` runs as the project's ``github_user`` (``_resolve_project_gh_env``): a ``--multi`` hub's own login
    may not see this project's repo, and with no account configured it inherits the environment as before.
    *cwd* (default *project_dir*) is where ``gh`` resolves the repo; *warn_event* names a warning logged with
    the cause when the read fails, for a caller whose failure is not otherwise reported.
    """
    from sova.utils.shell import run as run_shell

    try:
        env = await _project_gh_env(project_dir) if project_dir is not None else None
        result = await run_shell(
            "gh",
            "pr",
            "view",
            str(pr_number),
            "--json",
            fields,
            "--jq",
            jq_expr,
            cwd=cwd or project_dir,
            timeout=10,
            env=env,
        )
        # This is a gh call that bypasses the adapter and sova/git/pr.py, so it
        # would otherwise be invisible to the connectivity tracker.
        _track_connectivity_safe(result)
        if result.success and (output := result.stdout.strip()):
            return output, False
        if warn_event:
            stderr = str(result.stderr or "").strip()[:300]
            cause = "gh returned no value" if result.success else (stderr or "gh failed")
            log.warning(warn_event, pr=pr_number, fields=fields, cause=cause)
        return None, result.is_network_unreachable
    except (RuntimeError, OSError) as exc:
        if warn_event:
            log.warning(warn_event, pr=pr_number, fields=fields, cause=str(exc) or type(exc).__name__)
        log.debug("fetch_pr_fields.failed", pr=pr_number, fields=fields, exc_info=True)
    return None, False


def _track_connectivity_safe(result: object) -> None:
    """Feed a ShellResult to the connectivity tracker, never raising."""
    try:
        from sova.supervisor.network_health import track_connectivity

        track_connectivity(result, source="github")
    except Exception:  # noqa: BLE001 (tracking must never break the validation it observes)
        log.debug("track_connectivity.failed", exc_info=True)


async def _capture_pr_head_sha(pr_number: int, project_dir: Path) -> str | None:
    """Capture the current headRefOid of a PR before an agent run starts.

    Returns None on any error (API failure, timeout, missing PR), logging a warning with the cause. Address
    PR validation then falls back to the run's own address summary (``_validate_address_pr_without_baseline``).
    """
    sha, _ = await _fetch_pr_fields(
        pr_number, project_dir, "headRefOid", ".headRefOid", warn_event="capture_pr_head_sha.failed"
    )
    if sha:
        log.debug("capture_pr_head_sha.ok", pr=pr_number, sha=sha[:12])
    return sha


async def _capture_worktree_head_sha(worktree_dir: Path) -> str | None:
    """Capture the resolved worktree's local HEAD before a non-PR command run starts.

    Used only when there is no PR number to capture a ``headRefOid`` from
    (see ``_capture_pr_head_sha``), so a command like ``rearrange-commits``
    invoked without a PR number still has a baseline for
    ``_check_pr_diff_guard()``. Returns None on any error.
    """
    from sova.utils.shell import run as run_shell

    try:
        result = await run_shell("git", "rev-parse", "HEAD", cwd=worktree_dir, timeout=10)
    except (RuntimeError, OSError):
        log.debug("capture_worktree_head_sha.failed", worktree_dir=str(worktree_dir), exc_info=True)
        return None
    if not result.success:
        return None
    sha = result.stdout.strip()
    return sha or None


async def _check_pr_pushed_via_sha(agent: AgentState) -> tuple[bool | None, bool]:
    """Compare the PR's current headRefOid against the pre-run snapshot.

    Returns ``(answer, network_blocked)`` where answer is:
        True: SHA changed (agent pushed) or PR is merged
        False: the PR head is unchanged
        None: inconclusive (no pre_run_sha or API error)
    """
    if agent.pre_run_sha is None or not agent.pr_number:
        return None, False

    output, network_blocked = await _fetch_pr_fields(
        agent.pr_number, agent.project_dir, "headRefOid,state", "[.headRefOid, .state] | @tsv"
    )
    if not output:
        return None, network_blocked

    parts = output.split("\t")
    if len(parts) < 2:
        return None, False
    current_sha, state = parts[0], parts[1]

    if not current_sha or not state:
        return None, False

    if state == "MERGED":
        log.info("check_pr_pushed_via_sha.merged", pr=agent.pr_number)
        return True, False

    if current_sha != agent.pre_run_sha:
        log.info(
            "check_pr_pushed_via_sha.sha_changed",
            pr=agent.pr_number,
            before=agent.pre_run_sha[:12],
            after=current_sha[:12],
        )
        return True, False

    log.debug("check_pr_pushed_via_sha.unchanged", pr=agent.pr_number)
    return False, False


def _address_summary_shas(reviews: list, agent: AgentState) -> list[str | None]:
    """The marker sha of each address summary submitted since this run started (None for a marker without one)."""
    started = agent.started_at_utc
    if started.tzinfo is None:
        started = started.replace(tzinfo=timezone.utc)
    shas: list[str | None] = []
    for review in reviews:
        if not isinstance(review, dict):
            continue
        marker = SOVA_ADDRESSED_MARKER_RE.search(review.get("body") or "")
        submitted = review.get("submittedAt")
        if marker is None or not isinstance(submitted, str):
            continue
        try:
            submitted_at = datetime.fromisoformat(submitted.replace("Z", "+00:00"))
        except ValueError:
            continue
        if submitted_at.tzinfo is not None and submitted_at >= started:
            shas.append(marker.group(1))
    return shas


async def _check_address_summary(agent: AgentState) -> tuple[bool | None, bool]:
    """Check for an addressed review posted during this command run."""
    output, network_blocked = await _fetch_pr_fields(agent.pr_number, agent.project_dir, "reviews", ".reviews")
    if output is None:
        return None, network_blocked
    try:
        reviews = json.loads(output)
    except json.JSONDecodeError:
        return None, False
    if not isinstance(reviews, list):
        return None, False
    return bool(_address_summary_shas(reviews, agent)), False


class OutcomeValidation(NamedTuple):
    """Result of validating a run's expected remote outcome.

    ``network_blocked`` means the required remote evidence was unavailable.
    Callers record the unverified outcome as "interrupted".
    """

    failure_reason: str | None
    network_blocked: bool = False


_VALID = OutcomeValidation(None)


def _is_pin_downgrade_exempted(downgrade: PinDowngrade, exemption_text: str) -> bool:
    """Check if a pin downgrade was explicitly named in the operator's own intent.

    Requires both the file and the package name as a case-insensitive
    substring match against ``exemption_text``: the file name alone is too
    common in dependency-adjacent prose (``pyproject.toml`` or
    ``requirements.txt`` appears in almost any Python dependency spec, even
    one that only adds a package) to mean "this specific package's downgrade
    was intended". No structured exemptions config is introduced, keeping
    the check dependency-free; the nameless lockfile fallback
    (``<lockfile entry>``, used only when no enclosing package key could be
    resolved from the diff) is exempted on the file name alone, since there
    is no real package name to match.
    """
    if not exemption_text:
        return False
    lowered = exemption_text.lower()
    if downgrade.file.lower() not in lowered:
        return False
    if downgrade.package == "<lockfile entry>":
        return True
    return downgrade.package.lower() in lowered


async def _resolve_pin_downgrade_exemption_text(agent: AgentState) -> str:
    """Build the text an operator-approved pin downgrade is expected to be named in.

    For a project with the command installed under ``.claude/commands/``,
    ``agent.prompt`` is just e.g. ``"/address-pr pr=123"`` (see
    `agent_context.py::_resolve_command_prompt`), which can never name a
    dependency file, so the prompt alone cannot express intent. The issue's
    spec document and tracker body carry the operator's actual request, so
    both are checked too; each lookup is independently best-effort (a missing
    spec, an unassigned issue, or an adapter failure must not block the
    outcome check), and the prompt is always included as a fallback.
    """
    parts: list[str] = []
    if agent.prompt:
        parts.append(agent.prompt)

    if agent.issue:
        try:
            from sova.core.spec_utils import read_spec

            spec = read_spec(agent.issue, agent.project_dir)
            if spec and spec.get("raw_content"):
                parts.append(spec["raw_content"])
        except Exception:  # noqa: BLE001 (exemption lookup must not block the outcome check)
            log.debug("pin_downgrade_exemption.spec_read_failed", issue=agent.issue, exc_info=True)

        try:
            from sova.adapters import create_adapter

            cfg = load_config(agent.project_dir)
            adapter = create_adapter(cfg)
            task = await adapter.get_task(agent.issue)
            if task.body:
                parts.append(task.body)
        except Exception:  # noqa: BLE001 (exemption lookup must not block the outcome check)
            log.debug("pin_downgrade_exemption.issue_fetch_failed", issue=agent.issue, exc_info=True)

    return "\n".join(parts)


async def _check_pr_diff_guard(agent: AgentState) -> OutcomeValidation:
    """Run the pure git-diff silent-revert and pin-downgrade guards against a pushed squash-capable command.

    A squash-capable command rewrites history, which can silently discard a
    sibling PR's change that landed on the base since the fork point, or
    quietly downgrade a dependency pin while resolving a rebase conflict (see
    `sova/core/pr_diff_guard.py`). Skips (returns valid) when there is no
    recorded pre-run baseline: a missing baseline means "cannot verify", not
    "verified bad", and this check is additive on top of the push tiers above.
    Shared by ``address-pr``, ``rearrange-commits`` and ``pr``, so messages
    use the agent's own command name rather than hardcoding one.

    Runs against ``agent.worktree_path``, preferring it over
    ``agent.project_dir``: a PR-based command run always has a worktree set
    (both `start_agent()` and `start_command()` populate it from the resolved
    ``cwd``, and a PR-based run aborts if that equals ``project_dir``), so
    resolving ``HEAD`` against ``project_dir`` instead would check out a
    different checkout entirely (typically parked on the base branch); the
    fallback exists only for a run that has no worktree at all.

    Falls back to ``agent.pre_run_head_sha`` (the worktree's local HEAD at
    spawn time, captured whenever ``pre_run_sha`` could not be) when
    ``agent.pre_run_sha`` is unset: a non-PR command run (e.g. an operator
    hand-posting ``rearrange-commits`` without a PR number) never gets a
    ``pre_run_sha``, since that field is only ever captured from a PR's
    ``headRefOid``, and a PR run whose head could not be read at spawn gets
    the local HEAD instead. The guard skips only when both are unset.
    """
    baseline_sha = agent.pre_run_sha if agent.pre_run_sha is not None else agent.pre_run_head_sha
    if baseline_sha is None:
        return _VALID

    from sova.core.pr_diff_guard import check_pin_downgrades, check_silent_revert

    repo_dir = agent.worktree_path or agent.project_dir
    cmd_name = _strip_command_prefix(agent.role) or "address-pr"

    try:
        cfg = load_config(agent.project_dir)

        head_ref = "HEAD"
        base_branch = cfg.base_branch
        if agent.pr_number:
            fields, network_blocked = await _fetch_pr_fields(
                agent.pr_number,
                agent.project_dir,
                "headRefName,baseRefName",
                "[.headRefName, .baseRefName] | @tsv",
                cwd=repo_dir,
            )
            if fields:
                parts = fields.split("\t")
                branch = parts[0] if parts else ""
                pr_base = parts[1] if len(parts) > 1 else ""
                if branch:
                    head_ref = branch
                if pr_base:
                    base_branch = pr_base
            elif network_blocked:
                return OutcomeValidation(
                    f"{cmd_name} could not fetch PR #{agent.pr_number} branch info to verify the diff",
                    network_blocked=True,
                )

        revert_result = await check_silent_revert(repo_dir, base_branch, baseline_sha, head_ref=head_ref)
        if not revert_result.ok:
            return OutcomeValidation(f"{cmd_name} {revert_result.reason}", network_blocked=revert_result.inconclusive)

        if revert_result.pre_merge_base is None or revert_result.post_merge_base is None:
            # check_silent_revert() itself could not resolve a usable fork
            # point (e.g. baseline_sha is not present locally) and already
            # skipped with ok=True for exactly that "cannot verify" reason.
            # Diffing pin downgrades against that same unresolvable SHA would
            # just rediscover the same failure as a false network_blocked
            # outcome, cancelling the skip this branch exists to provide.
            return _VALID

        # Both sides diffed from their own fork point, never from the
        # pre-run SHA on the post-run side: a rebase pulls in whatever the
        # base advanced by, and attributing that span to the agent would
        # flag a pin the base itself moved. The pre-run side establishes
        # which downgrades already existed (and were presumably already
        # reviewed) before this run started, so only a downgrade absent from
        # that set is "introduced" by this run.
        pre_run_downgrades, pre_inconclusive = await check_pin_downgrades(
            repo_dir, revert_result.pre_merge_base, baseline_sha
        )
        post_run_downgrades, post_inconclusive = await check_pin_downgrades(
            repo_dir, revert_result.post_merge_base, head_ref
        )
        if pre_inconclusive or post_inconclusive:
            return OutcomeValidation(
                f"{cmd_name} outcome unverified: could not diff dependency pin changes",
                network_blocked=True,
            )

        pre_keys = {(d.file, d.package) for d in pre_run_downgrades}
        downgrades = [d for d in post_run_downgrades if (d.file, d.package) not in pre_keys]
    except Exception:  # noqa: BLE001 (a guard failure must not block an otherwise-valid push)
        log.debug("check_pr_diff_guard.failed", pr_number=agent.pr_number, exc_info=True)
        return _VALID

    if not downgrades:
        return _VALID

    exemption_text = await _resolve_pin_downgrade_exemption_text(agent)
    unexempted = [d for d in downgrades if not _is_pin_downgrade_exempted(d, exemption_text)]
    if unexempted:
        detail = ", ".join(f"{d.package} {d.from_version}->{d.to_version} in {d.file}" for d in unexempted)
        return OutcomeValidation(f"{cmd_name} introduced a dependency pin downgrade: {detail}")

    return _VALID


async def _validate_address_pr(run_id: int, agent: AgentState) -> OutcomeValidation:
    """Check that address-pr actually committed and pushed changes.

    A branch being synchronized with its remote is not proof that this run
    pushed anything: it is also true before a failed run. Output prose is not
    evidence either. Require a captured pre-run PR head and a changed remote
    head before accepting completion.

    A confirmed push also runs the silent-revert diff guard
    (`_check_pr_diff_guard`) before the outcome is accepted as valid.
    """
    if agent.pr_number is None:
        return OutcomeValidation("address-pr run has no associated PR number")

    # Output must exist (agent actually ran).
    lines = await _fetch_output_lines(run_id, agent.project_dir)
    if lines is None:
        return OutcomeValidation("address-pr produced no output (agent never ran meaningfully)")

    if agent.pre_run_sha is None:
        return await _validate_address_pr_without_baseline(agent)

    sha_pushed, sha_blocked = await _check_pr_pushed_via_sha(agent)
    if sha_pushed is True:
        summary_posted, summary_blocked = await _check_address_summary(agent)
        if summary_posted is False:
            return OutcomeValidation(f"address-pr exited before posting the address summary for PR #{agent.pr_number}")
        if summary_posted is None:
            return OutcomeValidation(
                f"address-pr outcome unverified: could not check PR #{agent.pr_number} reviews",
                network_blocked=summary_blocked,
            )
        return await _check_pr_diff_guard(agent)
    if sha_blocked or sha_pushed is None:
        return OutcomeValidation(
            f"address-pr outcome unverified: could not check PR #{agent.pr_number} head",
            network_blocked=sha_blocked,
        )

    return OutcomeValidation("address-pr completed without pushing changes")


# The ``gh`` filters of the no-baseline address-pr check: the PR's head and reviews, then the head commit's own
# committer date, read by sha rather than from ``gh pr view --json commits``, a connection gh reads only the
# first 100 entries of, so a longer PR would leave its head out.
_ADDRESS_PR_FIELDS = "headRefOid,reviews,url"
_ADDRESS_PR_FIELDS_JQ = "{headRefOid, reviews, url}"
# ``gh pr view --json reviews`` reads one fixed first page of this size, oldest first: a list this long may have
# left the newest address summary out, so an empty summary set read from it proves nothing.
_GH_REVIEWS_PAGE_CAP = 100
_PR_URL_RE = re.compile(r"^https://(?P<host>[^/\s]+)/(?P<owner>[^/\s]+)/(?P<repo>[^/\s]+)/pull/\d+")
_HEAD_COMMIT_DATE_JQ = ".commit.committer.date"


async def _validate_address_pr_without_baseline(agent: AgentState) -> OutcomeValidation:
    """Verify an address-pr run that has no pre-run PR head from its own address summary and the PR's head commit.

    The summary's marker names the commit the run addressed. A summary submitted during this run whose sha is
    the PR's current head, on a head commit committed during this run, shows both the push and the summary; a
    summary naming an unchanged head committed before the run would not prove a push. With several summaries in
    the run, the newest one decides. No summary posted during
    the run is a fact read from the PR, as on the baseline path, so that run fails. Anything that cannot be tied
    to the head (a marker naming another commit after a later force-push, a head older than the run or of an
    unreadable date, an unreadable PR) is unverified and keeps its reason, never promoted to done on a guess.

    A verified run still goes through ``_check_pr_diff_guard()``, but with no pre-run commit to diff from that
    guard skips: neither the summary's commit nor the PR base is the head before the run (the run may have
    rewritten every commit), so the skip is logged rather than run against a substitute baseline.
    """
    prefix = "address-pr outcome unverified: PR head baseline was unavailable"
    output, _ = await _fetch_pr_fields(agent.pr_number, agent.project_dir, _ADDRESS_PR_FIELDS, _ADDRESS_PR_FIELDS_JQ)
    try:
        payload = json.loads(output) if output else None
    except json.JSONDecodeError:
        payload = None
    head = payload.get("headRefOid") if isinstance(payload, dict) else None
    reviews = payload.get("reviews") if isinstance(payload, dict) else None
    if not isinstance(head, str) or not head or not isinstance(reviews, list):
        return OutcomeValidation(f"{prefix} and PR #{agent.pr_number} could not be read", network_blocked=True)

    shas = _address_summary_shas(reviews, agent)
    if not shas and len(reviews) >= _GH_REVIEWS_PAGE_CAP:
        return OutcomeValidation(
            f"{prefix} and PR #{agent.pr_number} has {len(reviews)} reviews, so its newest address summary may be "
            "past the page gh reads",
            network_blocked=True,
        )
    if not shas:
        return OutcomeValidation(
            f"address-pr exited before posting the address summary for PR #{agent.pr_number} "
            "(no PR head baseline was captured)"
        )
    # The newest summary decides (gh lists reviews oldest first): an earlier one naming a commit since replaced
    # proves nothing, and a newer one naming another commit means the head moved after the run's last summary.
    named = shas[-1]
    if not (named and head.lower().startswith(named.lower())):
        detail = f"names {named[:12]}" if named else "names no commit"
        return OutcomeValidation(
            f"{prefix} and the address summary {detail}, not the current head {head[:12]}", network_blocked=True
        )
    committed = await _fetch_head_committed_date(agent, head, payload.get("url"))
    if committed is None:
        return OutcomeValidation(
            f"{prefix} and the commit date of the head {head[:12]} could not be read", network_blocked=True
        )
    if not _committed_during_run(committed, agent):
        return OutcomeValidation(
            f"{prefix} and the head {head[:12]} the address summary names was not committed during this run",
            network_blocked=True,
        )
    log.info("validate_address_pr.verified_from_summary", pr=agent.pr_number, head=head[:12])
    if agent.pre_run_head_sha is None:
        log.warning("validate_address_pr.diff_guard_skipped", pr=agent.pr_number, reason="no pre-run baseline")
    return await _check_pr_diff_guard(agent)


async def _fetch_head_committed_date(agent: AgentState, head: str, pr_url: object = None) -> str | None:
    """The committer date of commit *head* in the PR's repo, or None (logged) when it cannot be read.

    The repo comes from the PR's own *pr_url* when it parses, so the read never depends on which remote the cwd
    resolves; otherwise ``gh`` resolves ``{owner}/{repo}`` from the run's checkout, as ``_check_pr_diff_guard`` does.
    """
    from sova.utils.shell import run as run_shell

    if not _HEX_SHA_RE.fullmatch(head):
        log.warning("validate_address_pr.head_date_failed", pr=agent.pr_number, cause="head is not a commit sha")
        return None
    try:
        env = await _project_gh_env(agent.project_dir) if agent.project_dir is not None else None
        match = _PR_URL_RE.match(pr_url) if isinstance(pr_url, str) else None
        endpoint = (
            f"repos/{match['owner']}/{match['repo']}/commits/{head}"
            if match
            else f"repos/{{owner}}/{{repo}}/commits/{head}"
        )
        host = ("--hostname", match["host"]) if match and match["host"] != "github.com" else ()
        result = await run_shell(
            "gh",
            "api",
            *host,
            endpoint,
            "--jq",
            _HEAD_COMMIT_DATE_JQ,
            cwd=agent.worktree_path or agent.project_dir,
            timeout=10,
            env=env,
        )
        _track_connectivity_safe(result)
        if result.success and (output := result.stdout.strip()):
            return output
        cause = "gh returned no value" if result.success else (str(result.stderr or "").strip()[:300] or "gh failed")
    except (RuntimeError, OSError) as exc:
        cause = str(exc) or type(exc).__name__
    log.warning("validate_address_pr.head_date_failed", pr=agent.pr_number, head=head[:12], cause=cause)
    return None


def _committed_during_run(committed: object, agent: AgentState) -> bool:
    """Whether a GitHub ``committedDate`` is at or after the run's start (to the second, git's precision)."""
    if not isinstance(committed, str):
        return False
    try:
        committed_at = datetime.fromisoformat(committed.replace("Z", "+00:00"))
    except ValueError:
        return False
    started = agent.started_at_utc
    if started.tzinfo is None:
        started = started.replace(tzinfo=timezone.utc)
    return committed_at.tzinfo is not None and committed_at >= started.replace(microsecond=0)


async def _check_pr_branch_pushed(agent: AgentState) -> tuple[bool | None, bool]:
    """Check if the PR branch has unpushed commits.

    Returns ``(answer, network_blocked)``; answer is None when inconclusive.
    A failed ``git fetch`` is the common inconclusive case during an outage,
    which is why its transport failure is reported rather than discarded.
    """
    from sova.utils.shell import run as run_shell

    if not agent.pr_number:
        return None, False
    try:
        branch, network_blocked = await _fetch_pr_fields(
            agent.pr_number, agent.project_dir, "headRefName", ".headRefName"
        )
        if not branch:
            return None, network_blocked

        fetch_result = await run_shell("git", "fetch", "origin", branch, cwd=agent.project_dir, timeout=15)
        if not fetch_result.success:
            return None, fetch_result.is_network_unreachable

        count_result = await run_shell(
            "git",
            "rev-list",
            "--count",
            f"origin/{branch}..{branch}",
            cwd=agent.project_dir,
            timeout=5,
        )
        if count_result.success and count_result.stdout.strip() == "0":
            return True, False
        if count_result.success and count_result.stdout.strip().isdigit():
            return False, False
    except (RuntimeError, OSError):
        log.debug("check_pr_branch_pushed.failed", pr=agent.pr_number, exc_info=True)
    return None, False


_VERDICT_TO_NEXT_ACTION = {
    "approve": "approve",
    "revise": "address_review",
    "block": "address_review",
}


def _extract_review_verdict_marker(lines: list[str]) -> tuple[str, str | None] | None:
    """Extract verdict and SHA from <!-- sova-review: X sha=Y --> marker in output lines.

    Scans lines in reverse, and each line's own matches last-first, so the last
    marker in the output wins (per spec). Returns (verdict, sha) where sha is
    None if the marker predates SHA-anchoring. Shares the marker pattern with
    the GitHub-review scan but not its parse_verdict_marker() helper, which
    reports a body's *first* match: the opposite tiebreak.
    """
    for line in reversed(lines):
        matches = SOVA_VERDICT_MARKER_RE.findall(line)
        if matches:
            verdict, sha = matches[-1]
            return verdict.lower(), (sha or None)
    return None


async def _persist_review_verdict(run_id: int, verdict: str, project_dir: Path | None, sha: str | None = None) -> None:
    """Write structured handoff_json to a review-pr TaskRun."""
    from sova.db.models import TaskRun

    next_action = _VERDICT_TO_NEXT_ACTION.get(verdict, "address_review")
    handoff_data = {
        "next_action": next_action,
        "pending_findings": [],
        "metadata": {"review_head_sha": sha},
    }

    try:
        async with await get_session(project_dir=project_dir) as session:
            async with session.begin():
                task_run = await session.get(TaskRun, run_id)
                if task_run is None:
                    return
                if task_run.handoff_json is not None:
                    log.debug("review_pr.handoff_already_set", run_id=run_id)
                    return
                task_run.handoff_json = handoff_data
                log.info("review_pr.verdict_persisted", run_id=run_id, verdict=verdict, next_action=next_action)
    except Exception:  # noqa: BLE001 (logged then re-raised; the caller decides how to handle it)
        log.warning("review_pr.persist_verdict_failed", run_id=run_id, exc_info=True)
        raise


async def _validate_review_pr(run_id: int, agent: AgentState) -> OutcomeValidation:
    """Check that review-pr posted a review, then persist the verdict as handoff_json."""
    if agent.pr_number is None:
        return OutcomeValidation("review-pr run has no associated PR number")

    lines = await _fetch_output_lines(run_id, agent.project_dir)
    if lines is None:
        return OutcomeValidation("review-pr has no recorded output")

    has_post_evidence = any(
        "review posted" in line.lower()
        or "pullrequestreview" in line.lower()
        or ("pulls/" in line.lower() and "/reviews" in line.lower())
        for line in lines
    )

    if not has_post_evidence:
        return OutcomeValidation("review-pr completed without posting a review on GitHub")

    marker = _extract_review_verdict_marker(lines)
    if marker:
        verdict, sha = marker
    else:
        # No sova-review marker in the output: the GitHub review body posted
        # (confirmed above by has_post_evidence) is the verdict's sole source
        # of truth, so there is nothing left to guess from output text. Default
        # to the conservative "revise" so a missing marker never reads as approved.
        verdict, sha = "revise", None
    await _persist_review_verdict(run_id, verdict, agent.project_dir, sha=sha)

    return _VALID


async def _has_active_merge_queue_entry(pr_number: int, project_dir: Path) -> bool:
    """Check for an unresolved MergeQueueEntry for this PR.

    A merge-role agent that enqueues a PR and exits is not a validation
    failure: MergeQueueMonitor tracks the PR to completion independently
    (see `_check_merge_queue_marker_file`, which converts the marker file
    into this DB row before outcome validation runs).
    """
    from sqlalchemy import select

    from sova.db.models import MergeQueueEntry

    try:
        async with await get_session(project_dir=project_dir) as session:
            stmt = select(MergeQueueEntry).where(
                MergeQueueEntry.pr_number == pr_number,
                MergeQueueEntry.status == "queued",
            )
            result = await session.execute(stmt)
            return result.scalars().first() is not None
    except (OSError, RuntimeError, SQLAlchemyError):
        log.debug("check_merge_queue_entry.failed", pr_number=pr_number, exc_info=True)
        return False


_COMMAND_ROLE_PREFIX = "command:"


def _strip_command_prefix(role: str | None) -> str:
    """Extract the bare command name from a `command:/name ...` role string."""
    return (role or "").removeprefix(_COMMAND_ROLE_PREFIX).removeprefix("/").split()[0]


async def _validate_merge_command(run_id: int, agent: AgentState) -> OutcomeValidation:
    """Check that integrate-pr actually reached a terminal PR state.

    A headless `claude -p` process can exit cleanly (exit 0, is_error=False)
    after the model spawns a long-running wait (e.g. the CI-polling phase) as
    a background task, then ends its turn believing something will resume it
    later. Headless mode has no such resumption mechanism: the process
    exits on that text-only turn, so the run dies mid-pipeline with the PR
    still open while looking like a clean success. Fail-closed: require the
    PR to be MERGED, legitimately CLOSED (the command's own documented
    early-stop), or actively tracked by the merge queue monitor before
    accepting "done".
    """
    if agent.pr_number is None:
        return _VALID

    from sova.git.pr import get_pr_status

    try:
        cfg = load_config(agent.project_dir)
        repo = cfg.github_repo
        if not repo:
            return _VALID
        pr_status = await get_pr_status(agent.pr_number, repo=repo, github_user=cfg.github_user)
    except Exception:  # noqa: BLE001 (config load or PR status lookup failure aborts validation gracefully)
        # Unlike _validate_address_pr, this path needs no network-blocked
        # branch: get_pr_status() raises on a transport failure and this
        # already degrades to "no accusation", so an outage leaves the run as
        # it was rather than reporting a merge that did not happen.
        log.debug("validate_merge_command.pr_status_failed", pr_number=agent.pr_number, exc_info=True)
        return _VALID

    if pr_status.state in ("MERGED", "CLOSED"):
        return _VALID

    if await _has_active_merge_queue_entry(agent.pr_number, agent.project_dir):
        return _VALID

    cmd_name = _strip_command_prefix(agent.role)
    return OutcomeValidation(f"{cmd_name} exited without merging PR #{agent.pr_number} (state={pr_status.state})")


async def _validate_squash_command(run_id: int, agent: AgentState) -> OutcomeValidation:  # noqa: ARG001 (run_id kept for _COMMAND_VALIDATORS' shared signature)
    """Check that rearrange-commits or pr did not silently revert a sibling PR's change.

    Unlike address-pr, neither has a "confirm the push happened" tier to gate
    on first: rearrange-commits never pushes on its own, and pr may be
    creating the PR rather than updating one. The squash-capable rewrite both
    can perform (soft-reset to the fork point, then recommit) is exactly the
    risk `_check_pr_diff_guard` exists to catch, so it runs directly against
    the branch.
    """
    return await _check_pr_diff_guard(agent)


_COMMAND_VALIDATORS = {
    "address-pr": _validate_address_pr,
    "review-pr": _validate_review_pr,
    "integrate-pr": _validate_merge_command,
    "rearrange-commits": _validate_squash_command,
    "pr": _validate_squash_command,
}

_PIPELINE_ROLES = frozenset({"developer", "researcher", "planner"})


async def _validate_command_outcome(run_id: int, agent: AgentState) -> OutcomeValidation:
    """Validate that a command run actually produced its expected outcome.

    For known command types (those in ``_COMMAND_VALIDATORS``), checks evidence of
    the expected side effects (commits pushed, review posted, etc.).
    Returns a failure reason if validation fails, and whether the verification
    itself was blocked by the network being unreachable.
    """
    if not agent.role or not agent.role.startswith(_COMMAND_ROLE_PREFIX):
        return _VALID

    cmd_name = _strip_command_prefix(agent.role)
    validator_fn = _COMMAND_VALIDATORS.get(cmd_name)
    if not validator_fn:
        return _VALID

    gh_envs = _validation_gh_envs.set({})
    try:
        return await validator_fn(run_id, agent)
    except Exception:  # noqa: BLE001 (external validation can raise unexpectedly)
        log.debug("validate_command.failed", run_id=run_id, cmd=cmd_name, exc_info=True)
        if cmd_name == "address-pr":
            return OutcomeValidation("address-pr outcome unverified: validation failed")
        return _VALID
    finally:
        _validation_gh_envs.reset(gh_envs)


def _collect_bypass_diagnostics(
    started_at: object | None,
    worktree_path: str | None,
    project_dir: object | None,
) -> list[str]:
    """Collect non-empty diagnostic fields for bypass messages."""
    parts: list[str] = []
    if started_at:
        parts.append(f"started_at={started_at}")
    if worktree_path:
        parts.append(f"worktree={worktree_path}")
    if project_dir:
        parts.append(f"project_dir={project_dir}")
    return parts


def _build_bypass_message(
    role: str,
    pr_number: int | None,
    prompt: str | None,
    run_id: int,
    *,
    diagnostics: list[str] | None = None,
) -> str:
    """Build the error message for a pipeline bypass detection."""
    msg = (
        f"Pipeline bypassed: {role} agent completed without "
        f"executing workflow steps (current_step still 'agent', "
        f"0 step executions)"
    )
    if role == "developer" and pr_number is None:
        msg += " and no PR was created"
    if diagnostics:
        msg += f" [{', '.join(diagnostics)}]"
    if prompt:
        log.warning(
            "validate_pipeline.bypass_diagnostic",
            run_id=run_id,
            role=role,
            prompt_sent=prompt[:500],
        )
    return msg


async def _check_incomplete_pr(run_id: int, session: object) -> str | None:
    """Check if a developer run committed code but never produced a PR.

    Two cases:
    1. push/create_pr step completed but pr_number is still None (existing).
    2. commit step completed but push/create_pr never ran: pipeline stopped
       mid-flight after committing code.
    """
    from sqlalchemy import select

    from sova.core.state import STEP_DONE_STATUSES
    from sova.db.models import StepExecution

    done_steps_stmt = select(StepExecution.step_name).where(
        StepExecution.task_run_id == run_id,
        StepExecution.status.in_(STEP_DONE_STATUSES),
    )
    result = await session.execute(done_steps_stmt)
    done_names = {row[0] for row in result.fetchall()}
    if "create_pr" in done_names or "push" in done_names:
        return "Pipeline incomplete: developer agent reached push/create_pr step but pr_number is still None"
    if "commit" in done_names:
        return "Pipeline incomplete: developer agent committed code but never pushed or created a PR"
    return None


async def _check_interrupted_step(run_id: int, session: object) -> str | None:
    """Check if a pipeline step was interrupted (died mid-execution).

    After _finalize_orphaned_steps runs, steps that were still 'running' when
    the process exited are marked 'interrupted'. If the last step in the
    pipeline is interrupted and no subsequent steps ran, the pipeline crashed
    silently during that step.
    """
    from sqlalchemy import select

    from sova.db.models import StepExecution

    stmt = (
        select(StepExecution.step_name, StepExecution.status)
        .where(StepExecution.task_run_id == run_id)
        .order_by(StepExecution.id.desc())
        .limit(1)
    )
    result = await session.execute(stmt)
    row = result.first()
    if row and row[1] == "interrupted":
        return f"Pipeline incomplete: '{row[0]}' step was interrupted (process exited mid-step)"
    return None


async def _check_pipeline_steps(
    run_id: int,
    role: str,
    prompt: str | None,
    project_dir: str | None,
    session: object,
) -> str | None:
    """Check pipeline execution within an active DB session."""
    from sqlalchemy import func, select

    from sova.db.models import StepExecution, TaskRun

    task_run = await session.get(TaskRun, run_id)
    if task_run is None:
        return None

    sentinel_active = task_run.current_step == "agent"

    stmt = select(func.count()).where(StepExecution.task_run_id == run_id)
    result = await session.execute(stmt)
    step_count = result.scalar() or 0

    if sentinel_active and step_count == 0:
        diag = _collect_bypass_diagnostics(task_run.started_at, task_run.worktree_path, project_dir)
        return _build_bypass_message(role, task_run.pr_number, prompt, run_id, diagnostics=diag)

    if role == "developer" and step_count > 0 and task_run.pr_number is None:
        incomplete = await _check_incomplete_pr(run_id, session)
        if incomplete:
            return incomplete

    return await _check_interrupted_step(run_id, session)


_TRIAGE_STATE_LABELS = {
    TaskState.TRIAGED: "agent:triaged",
    TaskState.NEEDS_SPEC: "agent:needs-spec",
    TaskState.HUMAN_ONLY: "agent:human-only",
}
_TRIAGE_OUTCOME_TIMEOUT_S = 15


async def _validate_triage_outcome(run_id: int, agent: AgentState) -> OutcomeValidation:
    """Require a trusted CLI exit and the tracker state label a writing triage run should leave."""
    from sova.adapters import close_adapter, create_adapter

    if agent.runtime_name is not None:
        return OutcomeValidation(
            "Triage ran through a coding-agent wrapper. Its command exit could not be verified. Retry triage."
        )
    if not agent.issue:
        return OutcomeValidation("Triage could not be verified because the run has no associated issue.")

    try:
        cfg = await asyncio.to_thread(load_config, agent.project_dir)
        if cfg.triage.mode == "dry_run" or not cfg.triage.write_transition:
            return _VALID
        if error := jira_credential_error(cfg):
            return OutcomeValidation(error, network_blocked=True)
        async with asyncio.timeout(_TRIAGE_OUTCOME_TIMEOUT_S):
            adapter = create_adapter(cfg, require_configured_github_auth=True)
            try:
                task = await adapter.get_task(agent.issue)
            finally:
                await close_adapter(adapter)
    except Exception:  # noqa: BLE001 (an unreadable tracker cannot confirm a successful triage)
        log.warning("validate_triage.tracker_read_failed", run_id=run_id, issue=agent.issue, exc_info=True)
        return OutcomeValidation(
            f"Could not verify triage on the tracker for {agent.issue}. Check tracker access before retrying.",
            network_blocked=True,
        )

    label = _TRIAGE_STATE_LABELS.get(task.state)
    if label is None or label not in task.labels:
        return OutcomeValidation(
            f"Triage did not leave the expected state label on the tracker for {task.id} "
            f"(state: {task.state.value}). Check tracker write permissions and retry."
        )
    return _VALID


async def _validate_pipeline_outcome(run_id: int, agent: AgentState) -> str | None:
    """Return a failure reason for a bypassed workflow."""
    if not agent.role or agent.role not in _PIPELINE_ROLES:
        return None

    try:
        async with await get_session(project_dir=agent.project_dir) as session:
            async with session.begin():
                return await _check_pipeline_steps(
                    run_id,
                    agent.role,
                    agent.prompt,
                    agent.project_dir,
                    session,
                )
    except (OSError, RuntimeError, SQLAlchemyError):
        log.debug("validate_pipeline.failed", run_id=run_id, exc_info=True)
        return None


async def _downgrade_to_failed(run_id: int, reason: str, project_dir: Path, *, status: str = "failed") -> None:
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
                if task_run and task_run.status == "done":
                    task_run.status = status
                    task_run.error_message = reason
                    if status == "interrupted":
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

    from sova.db.models import FailureRecord, TaskRun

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
            record.resolved_by = confirmed_by[:30]
            # A new dict, never an in-place edit: SQLAlchemy does not track a mutated JSON value.
            record.context = {**(record.context or {}), "manual_resolution": note}
    return None
