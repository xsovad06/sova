"""The project a dashboard request acts on, as one FastAPI dependency.

Every project-scoped route declares ``project_dir: ActiveProject`` instead of reading the contextvar, so none can
quietly act on the server's working directory. The few that must answer without a project declare
``OptionalActiveProject`` and handle ``None``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from fastapi import Depends, Request

from sova.config.context import resolve_project_dir_or_none
from sova.db.session import ProjectNotResolvedError
from sova.runs import pool as agent_pool

NO_PROJECT_DETAIL = "No project is configured for this dashboard"
"""The fixed ``detail`` of the 503 a request with no project gets outside a hub ``/p/`` path."""


def _project_for(request: Request) -> Path | None:
    """The request's project, or ``None``: the hub's ``/p/{slug}/`` project, else the startup project.

    On a hub only the per-request contextvar counts, with no daemon registry and no default: each of those would let a
    request for an unknown slug act on some other project. ``app.state.multi_project`` is read directly, so an app that
    lacks it fails loudly rather than treat a hub as a single-project server.
    """
    if request.app.state.multi_project:
        return resolve_project_dir_or_none()
    return resolve_project_dir_or_none(default_project_dir=agent_pool.get_default_project_dir())


async def resolve_active_project(request: Request) -> Path:  # NOSONAR(S7503)
    """The request's project (``_project_for``), or ``ProjectNotResolvedError`` when there is none.

    ``_project_not_resolved_handler`` in ``sova/dashboard/app.py`` turns that into the answer. ``async`` so FastAPI runs
    it in the request's context, not in a worker thread.
    """
    project_dir = _project_for(request)
    if project_dir is None:
        raise ProjectNotResolvedError("No project for this request: unknown /p/{slug}/ or no startup project")
    return project_dir


async def resolve_active_project_or_none(request: Request) -> Path | None:  # NOSONAR(S7503)
    """The same project as ``resolve_active_project``, or ``None`` for a route that answers without one.

    ``async`` for the same reason as ``resolve_active_project``.
    """
    return _project_for(request)


ActiveProject = Annotated[Path, Depends(resolve_active_project)]
OptionalActiveProject = Annotated[Path | None, Depends(resolve_active_project_or_none)]
