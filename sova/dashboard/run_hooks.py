"""The dashboard's side of ``sova.runs.hooks``: what run code's announcements and verdict reads do in this process.

``register_dashboard_run_hooks()`` runs in ``create_app()`` and in the CLI callback, so every process that hosts
runs (the server, a standalone supervisor, ``sova run``) announces them the same way. Each hook imports its
dashboard module when called, never at registration, so registering costs the CLI nothing.
"""

from __future__ import annotations

from pathlib import Path
from types import ModuleType
from typing import Any

from sova.runs.hooks import RunHooks, register_run_hooks


def _emit_feed(
    title: str, *, severity: str, detail: str | None, category: str, metadata: dict[str, Any] | None
) -> None:
    from sova.work.feed import FeedEventSeverity, emit_safe

    emit_safe(title, severity=FeedEventSeverity(severity), detail=detail, category=category, metadata=metadata)


async def _broadcast_event(event_type: str, project_dir: Path | None, *, extra: dict[str, Any] | None) -> None:
    from sova.dashboard.routers.agents import _ws_manager

    await _ws_manager.broadcast_event(event_type, project_dir, extra=extra)


def _work_items_changed(project_dir: Path | None, *pr_numbers: int | None, prs: bool, every_verdict: bool) -> bool:
    from sova.dashboard.services.work_refresh_service import invalidate_work_item_caches

    return invalidate_work_item_caches(project_dir, *pr_numbers, prs=prs, every_verdict=every_verdict)


def _handoff_changed() -> None:
    from sova.dashboard.services.handoff_snapshot import invalidate_handoff_snapshot

    invalidate_handoff_snapshot()


def _verdicts() -> ModuleType:
    from sova.work import verdict as work_verdict

    return work_verdict


DASHBOARD_RUN_HOOKS = RunHooks(
    emit_feed=_emit_feed,
    broadcast_event=_broadcast_event,
    work_items_changed=_work_items_changed,
    handoff_changed=_handoff_changed,
    verdicts=_verdicts,
)


def register_dashboard_run_hooks() -> None:
    """Install the dashboard's run hooks for this process (idempotent: it replaces what was registered)."""
    register_run_hooks(DASHBOARD_RUN_HOOKS)
