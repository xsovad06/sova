"""The project-wide handoff snapshot ``GET /handoff`` answers from, built from ``sova.runs.handoff_store``.

The synthesized handoff can wait on GitHub, so the project-wide read never builds on the request path: it answers
from the last build and rebuilds a stale one in the background. Run code drops the snapshot after a handoff write
through ``sova.runs.hooks.handoff_changed()``.
"""

from __future__ import annotations

from pathlib import Path

from sova.config.context import resolve_project_dir_or_none
from sova.dashboard.services.snapshot_service import get_snapshot, invalidate_snapshot, refresh_snapshot
from sova.runs import pool as agent_pool
from sova.runs.handoff_store import HandoffResponse, read_handoff


def _snapshot_project_dir() -> Path | None:
    """The snapshot's key: the hub request's project, else the single-project startup project.

    Inside a request it is the project ``ActiveProject`` names: a hub mounts ``GET /handoff`` only under
    ``/p/{slug}/``, where the contextvar is set and wins, and a single-project server's request has no contextvar
    and gets the startup project. So ``feed_activity_service``'s peek at the handoff snapshot finds the one
    ``GET /handoff`` and the status socket build. The two differ only outside a request (run hooks, the socket
    producer), where a hub with a startup project keys to it while ``ActiveProject`` never would; no request reads
    that key, since every hub request carries its slug.
    """
    return resolve_project_dir_or_none(default_project_dir=agent_pool.get_default_project_dir())


async def _build_project_handoff() -> HandoffResponse:
    return await read_handoff(None)


async def get_handoff_snapshot() -> HandoffResponse:
    """Return the project-wide handoff from the last build; a stale one is rebuilt in the background.

    The synthesized handoff can wait on GitHub, so the project-wide read never builds on the request path.
    """
    return (await get_snapshot("handoff", _snapshot_project_dir(), _build_project_handoff)).payload


async def build_handoff_snapshot() -> dict:
    """Rebuild the project-wide handoff snapshot now and return it; raises when the rebuild failed.

    The status socket's producer calls this, so the snapshot ``GET /handoff`` answers from stays warm. A failed
    rebuild raises rather than returning the previous payload: the producer then reports ``handoff_unavailable``
    instead of passing old data off as current.
    """
    project_dir = _snapshot_project_dir()
    await refresh_snapshot("handoff", project_dir, _build_project_handoff)
    snapshot = await get_snapshot("handoff", project_dir, _build_project_handoff)
    if snapshot.failed_at is not None:
        raise RuntimeError(f"handoff rebuild failed: {snapshot.last_error}")
    return snapshot.payload


def invalidate_handoff_snapshot() -> None:
    """Drop the project-wide snapshot after a handoff write, so the next read is built fresh."""
    invalidate_snapshot("handoff", _snapshot_project_dir())
