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

    A ``TerminationRecord`` means an in-process caller (the stop button, the watchdog) sent the signal: its cause wins
    whatever the exit code, also when ``stop()`` escalated to SIGKILL. Without one, a signal-shaped exit (see
    ``normalize_signal_exit()``) means something external killed the process, and any other is a plain application
    failure (docs/architecture/run-termination-provenance.md).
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
    """Best-effort system memory snapshot for an external-signal exit, which helps to recognize an OOM kill.

    None when psutil is unavailable or raises, so it never fails the finalization.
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

    A single, length-bounded line with the last step and a tail of the output. The tail is raw agent output and is
    displayed across the dashboard and the MCP tools, so it is redacted before it is truncated: a secret cut at the
    boundary would survive as a fragment. Each raw line is bounded first, because the scan runs inside a DB transaction.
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
    # Also for a run the engine finalized itself: write_handoff() in the subprocess may have written to the wrong DB
    # when its CWD is a linked worktree, and every other reader of TaskRun.handoff_json needs it here.
    if not task_run.handoff_json:
        _apply_file_handoff(task_run, file_handoff, run_id)
    await _finalize_orphaned_steps(session, run_id)


def _record_cost(task_run: object, run_id: int, cost: Decimal, agent: AgentState, session: object) -> None:
    """Record cost for a completed task run.

    Gated on ``last_result_cost is not None``, never on its truth: a Codex subscription run reports a confirmed ``$0``,
    and dropping that would lose the record with its model and tokens.
    """
    from sova.db.models import CostRecord

    if agent.last_result_cost is None and agent.runtime_model is None:
        return
    cost_record = CostRecord(
        task_run_id=run_id,
        phase="agent",
        issue=task_run.issue_number or "",
        # The runtime's own name before the Claude Code default, or a stream that reported no model would be labeled
        # Claude. "claude-code" is excluded: its result events always carry a model id, so reaching this means none
        # arrived, and the runtime name would split cost_service's by-model figures across two labels.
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


async def _finalize_task_run(
    run_id: int, *, exit_code: int, agent: AgentState, outcome_error: str | None = None
) -> bool:
    """Update the TaskRun with final status and cost; True when this call transitioned the status.

    An already terminal status (the WorkflowEngine may have set it first) is kept. Cost always comes from the stream
    output, which includes Claude Code's own overhead.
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
                    # Diagnostics only, under a key of its own, since confidence scoring may have filled
                    # assessment_json. Reassigned, not mutated, so SQLAlchemy sees the change. Before the
                    # terminal-status return below, which fires first for every run the inner `sova run` already
                    # finalized.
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

    The status derived from the exit code differs from it when the row was already terminal or was downgraded later.
    None, rather than raising, so a caller can fall back to its own value instead of losing the notification.
    """
    try:
        from sova.db.models import TaskRun

        async with await get_session(project_dir=project_dir) as session:
            task_run = await session.get(TaskRun, run_id)
            return task_run.status if task_run is not None else None
    except (SQLAlchemyError, OSError):
        log.debug("task_run.status_read_failed", run_id=run_id, exc_info=True)
        return None


class RunReport(NamedTuple):
    """What a finished run's row says about it, for the server log."""

    reason: str = ""
    summary: str = ""
    findings: int | None = None
    cost: float | None = None


async def _get_run_report(run_id: int, project_dir: Path) -> RunReport:
    """The finished run's failure reason, summary, review findings and cost; None or empty for what cannot be read."""
    try:
        from sova.db.models import TaskRun

        async with await get_session(project_dir=project_dir) as session:
            run = await session.get(TaskRun, run_id)
            if run is None:
                return RunReport()
            handoff = run.handoff_json if isinstance(run.handoff_json, dict) else {}
            reviewed = run.role == "reviewer"
            pending = handoff.get("pending_findings")
            return RunReport(
                reason=run.error_message or "",
                # A reviewer's summary is the review's text, too long for a log line; its findings say enough.
                summary="" if reviewed else str(handoff.get("summary") or ""),
                findings=len(pending) if reviewed and isinstance(pending, list) else None,
                cost=float(run.total_cost_usd or 0),
            )
    except Exception:  # noqa: BLE001 (only the log reads this and the auto-handoff that follows must still run)
        log.debug("task_run.report_read_failed", run_id=run_id, exc_info=True)
        return RunReport()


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
    """True when this run's ``done`` was already announced, by the engine or by a person's approval of the paused run.

    Read from the marker the engine (``FINISH_ANNOUNCED_KEY``) or the approval's claim (``APPROVAL_CLAIMED_KEY``) stores
    on the run, not from its role. Fails toward False: an unreadable DB costs a possible duplicate notice, never a
    silent finish.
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

    Written only after the sends completed, so a worker that died in between leaves it unset and the exit summary
    announces the pause. Fails toward False: an unreadable DB costs a possible duplicate notice, never a pause nobody
    heard of.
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

    Inside the _finalize_task_run transaction, so the progress bar never shows a running step in a finished run.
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

    ``status`` is "interrupted" when the outcome could not be verified (a network-blocked validation): the work may well
    have succeeded, so "failed" would claim more than is known. It also makes the run eligible for the network self-heal
    pass.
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
    """Mark a failed run's failed step done, so a resume continues from the step after it; the reason when refused.

    Refuses unless the run is still failed, ``step_name`` is its latest failed step and ``confirmed_by`` is not empty: a
    manual override is never recorded without who confirmed it. The step's ``output_summary`` names who and why, and its
    open failure records are resolved by that user. The write is shielded, so a cancelled confirm cannot interrupt its
    commit.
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
