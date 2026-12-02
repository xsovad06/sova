"""Callbacks the process hosting the runs registers, so run code reaches the dashboard without importing it.

Run management announces what it did (an activity feed line, a status socket event, stale work-item caches, a
changed handoff) and reads SOVA review verdicts, but the code that does those things lives in ``sova.dashboard``,
a layer above this package. The dashboard registers one ``RunHooks`` at startup (``create_app()``, and the CLI
callback for processes without an app) and run code calls the module functions below.

Hooks are process-global and registration replaces the previous set, so calling it again (every ``create_app()``
in tests or hub mode) is harmless. With nothing registered the announcements are silent no-ops; a verdict read
raises, as an unreachable verdict source did before.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sova.utils.logging import get_logger

log = get_logger(component="runs.hooks")


@dataclass(frozen=True)
class RunHooks:
    """What the hosting process does when run code announces something; ``None`` skips that announcement.

    ``emit_feed(title, *, severity, detail, category, metadata)`` writes an activity feed line (``severity`` is
    ``"info"``, ``"success"``, ``"warning"`` or ``"error"``). ``broadcast_event(event_type, project_dir, *,
    extra)`` pushes one status socket event to the project's dashboards. ``work_items_changed(project_dir,
    *pr_numbers, prs, every_verdict)`` drops the work-item caches a change made stale and returns whether a
    snapshot rebuild was requested. ``handoff_changed()`` drops the project-wide handoff snapshot.
    ``verdicts()`` returns the SOVA verdict reader (``resolve_verdict_for_pr``, ``resolve_sova_verdict``,
    ``invalidate_verdict``, ``TRUNCATED_KEY``, ``UNRESOLVED_KEY``).
    """

    emit_feed: Callable[..., None] | None = None
    broadcast_event: Callable[..., Awaitable[None]] | None = None
    work_items_changed: Callable[..., bool] | None = None
    handoff_changed: Callable[[], None] | None = None
    verdicts: Callable[[], Any] | None = None


_hooks = RunHooks()


def register_run_hooks(hooks: RunHooks) -> None:
    """Install ``hooks`` for this process, replacing any registered before."""
    global _hooks
    _hooks = hooks


def clear_run_hooks() -> None:
    """Remove every registered hook, so each announcement is a no-op again."""
    register_run_hooks(RunHooks())


def emit_feed(
    title: str,
    *,
    severity: str = "info",
    detail: str | None = None,
    category: str = "system",
    metadata: dict[str, Any] | None = None,
) -> None:
    """Write an activity feed line; a missing or failing hook never breaks the caller."""
    hook = _hooks.emit_feed
    if hook is None:
        return
    try:
        hook(title, severity=severity, detail=detail, category=category, metadata=metadata)
    except Exception:  # noqa: BLE001 (feed emission must never break the caller that reports the event)
        log.warning("hooks.emit_feed_failed", title=title, exc_info=True)


async def broadcast_event(event_type: str, project_dir: Path | None, *, extra: dict[str, Any] | None = None) -> None:
    """Push one status socket event to the project's dashboards; raises what the hook raises."""
    hook = _hooks.broadcast_event
    if hook is not None:
        await hook(event_type, project_dir, extra=extra)


def work_items_changed(
    project_dir: Path | None, *pr_numbers: int | None, prs: bool = True, every_verdict: bool = False
) -> bool:
    """Drop the work-item caches a change made stale; True when a snapshot rebuild was requested.

    False when no hook is registered or the hook failed: the caches then wait out their TTLs.
    """
    hook = _hooks.work_items_changed
    if hook is None:
        return False
    try:
        return hook(project_dir, *pr_numbers, prs=prs, every_verdict=every_verdict)
    except Exception:  # noqa: BLE001 (cache invalidation is best-effort; finalization must complete regardless)
        log.warning("hooks.work_items_changed_failed", project_dir=str(project_dir), exc_info=True)
        return False


def handoff_changed() -> None:
    """Drop the project-wide handoff snapshot after a handoff write; a failure only delays the next read."""
    hook = _hooks.handoff_changed
    if hook is None:
        return
    try:
        hook()
    except Exception:  # noqa: BLE001 (snapshot invalidation is best-effort; the write already happened)
        log.warning("hooks.handoff_changed_failed", exc_info=True)


def verdicts() -> Any:
    """The SOVA verdict reader; raises ``RuntimeError`` when no process registered one."""
    hook = _hooks.verdicts
    if hook is None:
        raise RuntimeError("no SOVA verdict reader is registered (sova.runs.hooks)")
    return hook()
