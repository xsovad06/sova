"""Record the spend of Codex spawns a run never finished, from their rollout files (issue #1395).

A Codex spawn reports its token usage only in ``turn.completed``. A run killed before that (a dashboard restart,
``sova server restart``, a SIGTERM) used to lose the spawn's spend entirely. Two halves close the gap:

- ``record_codex_session()`` appends ``{"session_id", "recorded": false, ...}`` to the running
  ``StepExecution.codex_sessions`` as soon as ``thread.started`` names the session (``sova.core.agent_dispatch``).
- ``reconcile_codex_spawns()`` writes one ``CostRecord`` per entry still unrecorded, from the last cumulative
  ``total_token_usage`` in that session's rollout file (``sova.ipc.codex_rollout``), and flips the entry's
  ``recorded`` flag in the same transaction. It runs when a step attempt ends with a spawn it started but never
  billed (a step timeout, a cancelled retry), when recovery finalizes a dead run, when ``sova run --resume`` picks a
  run up, and when a SIGTERM-cancelled run unwinds (``reconcile_codex_spawns_safely()``).

A step attempt, once over, waits (bounded) for its spawns' session writes (``settle_session_writes()``), then
flips the entry of every spawn that delivered a terminal result in ``WorkflowEngine._update_step_execution()``
(``mark_recorded()``), in the transaction that writes its own records and under the same step lock the session
writes take, so a reconcile never double-counts it and a late session write never undoes the flag. A rollout with
no usable data writes nothing and leaves the entry unrecorded; no zero-token record is ever written for it.

Claude Code sessions are out of scope (their usage summing is #1375).
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

from sqlalchemy import ColumnElement, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from sova.db.models import CostRecord, StepExecution, TaskRun
from sova.db.session import get_session
from sova.ipc.codex_rollout import RolloutUsage, codex_home, read_rollout_usage, valid_session_id
from sova.llm.models import CostSource
from sova.utils.logging import get_logger

log = get_logger(component="ipc.codex_recovery")

RECOVERED_REASON = "recovered from codex rollout after the run was interrupted"
# Bound for the reconcile on the SIGTERM path, well inside the grace period before SIGKILL, and for the recovery
# and resume paths, so a slow disk never stalls either.
RECONCILE_TIMEOUT_SECONDS = 5.0
# record_codex_session() tries a failing write this many times, waiting a growing delay between tries.
SESSION_WRITE_ATTEMPTS = 3
SESSION_WRITE_RETRY_DELAY_SECONDS = 0.2
# Bound on waiting for a step attempt's in-flight session writes before the step records its spend.
SESSION_WRITE_TIMEOUT_SECONDS = 5.0
# Runs reconciled at once by reconcile_runs_safely(), so many dead runs cost a few time bounds, not one each.
RECONCILE_CONCURRENCY = 4
# A finalized run whose reconcile failed or found no rollout stays eligible for a later sweep for this long, and
# at most this many such runs are retried per sweep, so a run that never recovers costs a bounded amount.
RETRY_WINDOW = timedelta(hours=24)
RETRY_MAX_RUNS = 10
_FALLBACK_MODEL = "codex"
# Strong references to in-flight shielded reconciles: the event loop holds a task only weakly, and the shield's
# inner task is otherwise referenced only by the outer future, which an outer cancellation abandons.
_RECONCILES: set[asyncio.Task[int]] = set()


def mark_recorded(entries: list[dict[str, Any]] | None, session_ids: set[str]) -> list[dict[str, Any]] | None:
    """A copy of *entries* with each spawn in *session_ids* flagged recorded (a new list, so the JSON column sees it).

    A spawn not in *session_ids* never delivered a terminal result, so no record of the step covers it: it stays
    unrecorded for ``reconcile_codex_spawns()``. A billed spawn whose own ``record_codex_session()`` write has not
    landed yet gets a recorded entry here, so that write, landing later, finds it and adds nothing a reconcile
    would bill a second time.
    """
    if entries is None and not session_ids:
        return None
    marked = [
        {**entry, "recorded": True} if isinstance(entry, dict) and entry.get("session_id") in session_ids else entry
        for entry in entries or []
    ]
    present = {entry.get("session_id") for entry in marked if isinstance(entry, dict)}
    # Same shape as record_codex_session() writes, so every entry of the column carries the same keys.
    marked.extend(
        {"session_id": sid, "recorded": True, "model": "", "cost_source": CostSource.UNKNOWN.value}
        for sid in sorted(session_ids - present)
    )
    return marked


async def lock_codex_sessions(session: AsyncSession, condition: ColumnElement[bool]) -> None:
    """Serialize writers of the ``codex_sessions`` of the steps *condition* selects, for the rest of the transaction.

    Must be the transaction's first statement. pysqlite opens its transaction lazily at the first DML, after the
    read that decides what to write, so SQLite takes the write lock up front; elsewhere the rows are locked
    (``SELECT ... FOR UPDATE``).
    """
    if session.get_bind().dialect.name == "sqlite":
        await session.execute(text("BEGIN IMMEDIATE"))
    else:
        await session.execute(select(StepExecution.id).where(condition).with_for_update())


async def record_codex_session(
    project_dir: Path | None,
    step_exec_id: int,
    session_id: object,
    *,
    model: str = "",
    cost_source: CostSource = CostSource.UNKNOWN,
) -> bool:
    """Add *session_id* to the step's in-flight Codex spawns. True when it was written or already present.

    An empty or malformed id writes nothing. A write that keeps failing (``SESSION_WRITE_ATTEMPTS`` tries) is
    logged and returns False: it must not fail the spawn whose output is being read.
    """
    sid = valid_session_id(session_id)
    if sid is None:
        log.warning("codex_recovery.session_id_rejected", step_exec_id=step_exec_id)
        return False
    for attempt in range(1, SESSION_WRITE_ATTEMPTS + 1):
        try:
            async with await get_session(project_dir=project_dir) as session, session.begin():
                await lock_codex_sessions(session, StepExecution.id == step_exec_id)
                step = await session.get(StepExecution, step_exec_id)
                if step is None:
                    log.warning("codex_recovery.step_missing", step_exec_id=step_exec_id, session_id=sid)
                    return False
                entries = list(step.codex_sessions or [])
                if any(isinstance(entry, dict) and entry.get("session_id") == sid for entry in entries):
                    return True
                entries.append({"session_id": sid, "recorded": False, "model": model, "cost_source": cost_source.value})
                step.codex_sessions = entries
            break
        except Exception:  # noqa: BLE001 (bookkeeping write must never fail the running spawn)
            log.warning(
                "codex_recovery.session_write_failed",
                step_exec_id=step_exec_id,
                session_id=sid,
                attempt=attempt,
                exc_info=True,
            )
            if attempt == SESSION_WRITE_ATTEMPTS:
                return False
            # A transient fault (a locked database) is the usual cause: without the id, nothing can recover the
            # spawn's spend from its rollout file, so it is worth a bounded retry.
            await asyncio.sleep(SESSION_WRITE_RETRY_DELAY_SECONDS * attempt)
    log.info("codex_recovery.session_recorded", step_exec_id=step_exec_id, session_id=sid)
    return True


async def settle_session_writes(writes: list[asyncio.Task[bool]]) -> None:
    """Wait, at most ``SESSION_WRITE_TIMEOUT_SECONDS``, for the ``record_codex_session()`` writes in *writes*.

    Called before a step attempt records its spend, so the entries it flags, and the unbilled ones the
    step-completion reconcile reads, are on the step. A write still pending after the bound is left to finish,
    never cancelled: both writers lock the step, so it cannot overwrite the step's flags, and ``mark_recorded()``
    has already left a recorded entry for a billed spawn.
    """
    pending = [task for task in writes if not task.done()]
    if not pending:
        return
    _done, still_pending = await asyncio.wait(pending, timeout=SESSION_WRITE_TIMEOUT_SECONDS)
    if still_pending:
        log.warning("codex_recovery.session_write_timeout", pending=len(still_pending))


def _cost_source(entry: dict[str, Any]) -> str:
    raw = entry.get("cost_source")
    return raw if raw in {source.value for source in CostSource} else CostSource.UNKNOWN.value


def _recovered_record(
    task_run: TaskRun | None, step: StepExecution, entry: dict[str, Any], usage: RolloutUsage
) -> CostRecord:
    model = usage.model or (entry.get("model") if isinstance(entry.get("model"), str) else "") or _FALLBACK_MODEL
    cache_read = usage.cache_read_tokens
    return CostRecord(
        task_run_id=step.task_run_id,
        phase=step.step_name,
        issue=(task_run.issue_number or task_run.run_label or "") if task_run is not None else "",
        model=model[:50],
        cost_usd=Decimal("0"),
        cost_source=_cost_source(entry),
        model_selection_reason=f"{RECOVERED_REASON} (session {entry['session_id']})"[:200],
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        # cache_tokens is the NOT NULL denormalized read+write sum (default 0), as _build_cost_record() writes it;
        # the nullable cache_read_tokens is what keeps "not reported" apart from a reported zero.
        cache_tokens=cache_read if cache_read is not None else 0,
        cache_read_tokens=cache_read,
        reasoning_tokens=usage.reasoning_tokens,
    )


async def _unrecorded_sessions(project_dir: Path | None, task_run_id: int) -> list[str]:
    async with await get_session(project_dir=project_dir) as session:
        rows = await session.execute(
            select(StepExecution.codex_sessions).where(
                StepExecution.task_run_id == task_run_id, StepExecution.codex_sessions.isnot(None)
            )
        )
        return [
            entry["session_id"]
            for (entries,) in rows
            for entry in entries or []
            if isinstance(entry, dict) and not entry.get("recorded") and valid_session_id(entry.get("session_id"))
        ]


async def runs_pending_recovery(project_dir: Path | None, *, exclude: list[int] | None = None) -> list[int]:
    """Ids of recently ended runs that still hold an unrecorded Codex session, newest first.

    A reconcile that hit a transient database error or timeout, or whose rollout was unreadable at the time,
    leaves its entry unrecorded; the run is already terminal, so a sweep of stale runs never selects it again.
    This is what lets that sweep retry it (bounded by ``RETRY_WINDOW`` and ``RETRY_MAX_RUNS``). Never raises.
    """
    cutoff = datetime.now(timezone.utc) - RETRY_WINDOW
    try:
        async with await get_session(project_dir=project_dir) as session:
            rows = await session.execute(
                select(StepExecution.task_run_id, StepExecution.codex_sessions)
                .join(TaskRun, TaskRun.id == StepExecution.task_run_id)
                .where(StepExecution.codex_sessions.isnot(None), TaskRun.ended_at >= cutoff)
                .order_by(TaskRun.ended_at.desc())
            )
            found: dict[int, None] = {}
            for task_run_id, entries in rows:
                if task_run_id in (exclude or []) or task_run_id in found:
                    continue
                if any(
                    isinstance(entry, dict) and not entry.get("recorded") and valid_session_id(entry.get("session_id"))
                    for entry in entries or []
                ):
                    found[task_run_id] = None
                    if len(found) >= RETRY_MAX_RUNS:
                        break
            return list(found)
    except Exception:  # noqa: BLE001 (best-effort retry selection must not break the recovery sweep)
        log.warning("codex_recovery.pending_runs_failed", exc_info=True)
        return []


def _record_step(
    session: AsyncSession, task_run: TaskRun | None, step: StepExecution, usages: dict[str, RolloutUsage]
) -> int:
    """Add a recovered record for each unrecorded spawn of *step* with a usage reading; flag it; return how many."""
    entries = [dict(entry) for entry in step.codex_sessions or [] if isinstance(entry, dict)]
    written = 0
    for entry in entries:
        usage = usages.get(entry.get("session_id"))
        if entry.get("recorded") or usage is None:
            continue
        session.add(_recovered_record(task_run, step, entry, usage))
        entry["recorded"] = True
        written += 1
        log.info(
            "codex_recovery.recorded",
            task_run_id=step.task_run_id,
            step=step.step_name,
            session_id=entry["session_id"],
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
        )
    if written:
        step.codex_sessions = entries
    return written


async def reconcile_codex_spawns(project_dir: Path | None, task_run_id: int, *, home: Path | None = None) -> int:
    """Write a recovered ``CostRecord`` for every unrecorded Codex spawn of *task_run_id*; return how many.

    The rollout files are read before the write transaction opens. The transaction then takes the write lock,
    re-reads the entries, and writes a record only for an entry still unrecorded, flipping its flag in the same
    commit: a second, concurrent sweep re-reads ``recorded: true`` and writes nothing.
    """
    pending = await _unrecorded_sessions(project_dir, task_run_id)
    if not pending:
        return 0
    rollout_home = home if home is not None else codex_home()
    usages: dict[str, RolloutUsage] = {}
    for sid in dict.fromkeys(pending):
        usage = await asyncio.to_thread(read_rollout_usage, sid, home=rollout_home)
        if usage is not None:
            usages[sid] = usage
    if not usages:
        return 0

    written = 0
    async with await get_session(project_dir=project_dir) as session, session.begin():
        await lock_codex_sessions(session, StepExecution.task_run_id == task_run_id)
        task_run = await session.get(TaskRun, task_run_id)
        steps = await session.scalars(
            select(StepExecution).where(
                StepExecution.task_run_id == task_run_id, StepExecution.codex_sessions.isnot(None)
            )
        )
        for step in steps:
            written += _record_step(session, task_run, step, usages)
    return written


async def _bounded_reconcile(project_dir: Path | None, task_run_id: int) -> int:
    """``reconcile_codex_spawns()`` cancelled after ``RECONCILE_TIMEOUT_SECONDS``."""
    async with asyncio.timeout(RECONCILE_TIMEOUT_SECONDS):
        return await reconcile_codex_spawns(project_dir, task_run_id)


async def reconcile_codex_spawns_safely(project_dir: Path | None, task_run_id: int) -> int | None:
    """``reconcile_codex_spawns()`` time-bounded, shielded from a second cancel, and never raising.

    Returns the number of records written, or None when the reconcile failed or timed out (logged). A
    ``CancelledError`` of this await itself is re-raised so an outer cancellation is never absorbed.
    """
    try:
        task = asyncio.create_task(_bounded_reconcile(project_dir, task_run_id))
        _RECONCILES.add(task)
        task.add_done_callback(_RECONCILES.discard)
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        raise
    except Exception:  # noqa: BLE001 (best-effort cost recovery must not replace the caller's own outcome)
        log.warning("codex_recovery.reconcile_failed", task_run_id=task_run_id, exc_info=True)
        return None


async def reconcile_runs_safely(project_dir: Path | None, task_run_ids: list[int]) -> None:
    """``reconcile_codex_spawns_safely()`` for each of *task_run_ids*, ``RECONCILE_CONCURRENCY`` at a time.

    Each run keeps its own time bound; a run with no Codex spawns returns after one query.
    """
    limit = asyncio.Semaphore(RECONCILE_CONCURRENCY)

    async def _one(task_run_id: int) -> None:
        async with limit:
            await reconcile_codex_spawns_safely(project_dir, task_run_id)

    await asyncio.gather(*(_one(task_run_id) for task_run_id in task_run_ids))
