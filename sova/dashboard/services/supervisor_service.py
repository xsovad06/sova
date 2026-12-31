"""Supervisor dashboard service: decision logs, the approval plan, the task queue and the CI budget payload."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING

from sova.config.loader import load_config
from sova.dashboard.services import daemon_registry
from sova.utils.logging import get_logger

if TYPE_CHECKING:
    from sova.config.models import ProjectConfig
    from sova.supervisor.progression import ProgressionDecision

log = get_logger(component="dashboard.service.supervisor")


class PlanSetupError(Exception):
    """The engine for a plan's decisions could not be built (config, adapter or database), so none ran."""


def _decision_result(decision: ProgressionDecision, result: dict) -> dict:
    """One decision's outcome in the shape every caller reads: ``{ok, issue_number, ...}``.

    The engine reports a failure as an ``error`` key or as ``status: "failed"``, and its text is not all
    author-written (an auto-rebase failure carries the exception text). A failed result is therefore reduced to
    the fixed message below (the engine's own text is logged), so nothing the engine printed reaches a client.
    A result that did not fail passes through with ``ok: True``.
    """
    failed = bool(result.get("error")) or result.get("status") == "failed"
    if failed:
        log.warning(
            "plan.execute_decision_failed",
            issue_number=decision.issue_number,
            action=decision.action.value,
            engine_error=str(result.get("error", ""))[:200],
        )
        return {"ok": False, "issue_number": decision.issue_number, "error": "Decision failed"}
    return {**result, "ok": True, "issue_number": decision.issue_number}


async def execute_plan_decisions(decisions: list[ProgressionDecision], project_dir: Path) -> list[dict]:
    """Execute a list of ProgressionDecision objects via the engine.

    Isolated into its own function so tests can patch it without touching the entire engine lifecycle. Every
    result is ``{"ok": bool, "issue_number": int, ...}`` (see ``_decision_result()``): a failed decision has the
    fixed ``error`` "Decision failed", a raised exception is logged and replaced by the same message, so a caller
    never infers failure from a key being present and no engine text reaches a response. Raises
    ``PlanSetupError`` before any decision runs when the engine cannot be built.
    """
    from sqlalchemy.exc import SQLAlchemyError

    from sova.adapters import create_adapter
    from sova.adapters.base import AdapterError
    from sova.db.session import get_session_factory
    from sova.supervisor.progression import TaskProgressionEngine

    try:
        cfg = await asyncio.to_thread(load_config, project_dir)
        adapter = create_adapter(cfg)
        session_factory = await get_session_factory(project_dir)
        engine = TaskProgressionEngine(
            config=cfg,
            adapter=adapter,
            project_dir=project_dir,
            session_factory=session_factory,
        )
    except (ValueError, KeyError, OSError, RuntimeError, AdapterError, SQLAlchemyError) as exc:
        log.warning("plan.engine_setup_failed", exc_info=True)
        raise PlanSetupError("Failed to prepare the plan's decisions") from exc
    results: list[dict] = []
    for decision in decisions:
        try:
            result = await engine.execute_decision(decision)
        except Exception:  # noqa: BLE001 (one failed decision must not abort the rest of the plan)
            log.warning("plan.execute_decision_failed", issue_number=decision.issue_number, exc_info=True)
            results.append({"ok": False, "issue_number": decision.issue_number, "error": "Decision failed"})
        else:
            results.append(_decision_result(decision, result))
    return results


# Task queue. The callers (the router) hold ``task_queue_lock`` across a read-modify-write.


class QueuePersistError(Exception):
    """The task queue could not be saved (a database error)."""


class QueueConflictError(QueuePersistError):
    """The queue changed since the edit read it: the client can reload and retry, so this is not a server fault."""


def deduplicate(items: list[int]) -> list[int]:
    """Deduplicate preserving first occurrence order."""
    return list(dict.fromkeys(items))


async def persist_queue(
    project_dir: Path | None, queue: list[int], *, based_on: list[int] | None = None, expected: list[int] | None = None
) -> list[int]:
    """Persist task_queue via the shared DB helper and return what was saved.

    ``based_on`` (the queue the edit was computed from) rebases a single-entry edit onto the stored queue, so
    a write another process saved in between (the CLI's post-merge prune, the daemon) is kept. Raises
    ``QueuePersistError`` on a DB-layer failure and its subclass ``QueueConflictError`` on a concurrent write, or
    when the stored queue is not ``expected``.
    """
    from sqlalchemy.exc import SQLAlchemyError

    from sova.config.db_loader import TaskQueueConflictError, save_task_queue

    try:
        saved = await save_task_queue(project_dir, queue, based_on=based_on, expected=expected)
    except TaskQueueConflictError as exc:
        log.info("supervisor.queue.persist_conflict")
        raise QueueConflictError("The queue changed; reload and retry") from exc
    except SQLAlchemyError as exc:
        log.error("supervisor.queue.persist_failed", exc_info=True)
        raise QueuePersistError("Failed to persist queue to database") from exc
    _refresh_boards(project_dir)
    return saved


def _refresh_boards(project_dir: Path | None) -> None:
    from sova.dashboard.services.work_board_service import refresh_board_snapshots

    # The boards keep answering until their rebuild lands; a writer that reloads next awaits
    # work_board_service.board_rebuilds_settled() once it holds no lock. The queue is already saved, so a failed
    # refresh must not turn the write into an error the client would retry: the board catches up on its cadence.
    try:
        refresh_board_snapshots(project_dir)
    except Exception:  # noqa: BLE001 (the write succeeded; the board snapshot rebuild is best-effort)
        log.warning("supervisor.queue.board_refresh_failed", exc_info=True)


async def read_queue(project_dir: Path | None) -> list[int]:
    """Read the current task queue from DB (async)."""
    from sova.config.db_loader import load_task_queue

    return await load_task_queue(project_dir)


async def notify_daemon_queue_change(project_dir: Path | None) -> None:
    """Refresh a running daemon's config snapshot after a queue edit.

    Non-fatal: no registered daemon (supervisor disabled, or the dashboard
    running without the scheduler) is a no-op. Does not wake the daemon
    early (``wake=False``): ``_poll_once()`` already reloads config fresh
    every cycle, so the edit lands on the next natural cycle rather than
    triggering a burst of premature polls on rapid successive edits (e.g.
    drag-to-reorder).
    """
    daemon = daemon_registry.get_daemon(project_dir)
    if daemon is None:
        return
    try:
        cfg = await asyncio.to_thread(load_config, project_dir)
        daemon.reload_config(cfg, wake=False)
    except Exception:  # noqa: BLE001 (best-effort daemon notify; queue mutation must not fail on it)
        log.debug("supervisor.queue.daemon_notify_failed", exc_info=True)


# Per-process memo of the projects whose sova.toml queue was already considered for migration.
_toml_migrated: set[str] = set()


def reset_toml_migrated() -> None:
    """Forget which projects were already migrated (for tests)."""
    _toml_migrated.clear()


async def maybe_migrate_queue_from_toml(project_dir: Path | None) -> bool:
    """One-time migration: copy task_queue from sova.toml to DB if the DB stores no queue.

    Must be called under the task queue lock to prevent races with concurrent writes. False when the copy
    failed, so the database queue may not stand for the project's queue yet.
    """
    cache_key = str(project_dir) if project_dir else "__default__"
    if cache_key in _toml_migrated:
        return True

    db_queue = await read_queue(project_dir)
    if db_queue:
        _toml_migrated.add(cache_key)
        return True

    try:
        cfg = await asyncio.to_thread(load_config, project_dir)
        toml_queue = cfg.supervisor.task_queue
        if toml_queue:
            log.info("supervisor.queue.toml_migration", count=len(toml_queue))
            from sova.config.db_loader import seed_task_queue

            # Writes only if still unset: another process may have saved a queue (an empty one included).
            if await seed_task_queue(project_dir, toml_queue):
                _refresh_boards(project_dir)
        _toml_migrated.add(cache_key)
    except Exception:  # noqa: BLE001 (one-time migration is best-effort; the queue works without it)
        log.debug("supervisor.queue.toml_migration_skipped", exc_info=True)
        return False
    return True


# CI budget

CI_BUDGET_ZERO = {
    "total": 0,
    "used": 0,
    "remaining": 0,
    "pct_used": 0.0,
    "warn": False,
    "block": False,
    "cached": False,
}


async def get_ci_budget_payload(cfg: ProjectConfig) -> dict:
    """Current GitHub Actions CI minutes usage and threshold status; the zero state when it cannot be read."""
    from sova.supervisor.ci_budget import _UNLIMITED_SENTINEL, get_ci_budget_tracker

    if not cfg.github_repo:
        return dict(CI_BUDGET_ZERO)

    try:
        tracker = get_ci_budget_tracker(cfg.github_user)
        cached = tracker.is_cached(cfg.github_repo)
        budget = await tracker.get_budget(cfg.github_repo, cfg.github_user)
    except Exception:  # noqa: BLE001 (budget display falls back to zero state on any failure)
        log.warning("ci_budget.endpoint_failed", exc_info=True)
        return dict(CI_BUDGET_ZERO)

    if budget.total == 0 and budget.remaining == 0:
        return dict(CI_BUDGET_ZERO)

    warn = budget.remaining < cfg.supervisor.ci_warn_minutes and budget.remaining < _UNLIMITED_SENTINEL
    block = budget.remaining < cfg.supervisor.ci_block_minutes and budget.remaining < _UNLIMITED_SENTINEL
    return {
        "total": budget.total,
        "used": budget.used,
        "remaining": budget.remaining,
        "pct_used": budget.pct_used,
        "warn": warn,
        "block": block,
        "cached": cached,
    }
