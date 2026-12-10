"""The project a dashboard request acts on, as one FastAPI dependency.

Every project-scoped route declares ``project_dir: ActiveProject`` instead of reading the contextvar itself, so a
route cannot quietly act on the server's working directory or skip the single-project default. The few routes that
must answer without a project (a diagnostics endpoint, a "never a 500" feed) declare ``OptionalActiveProject`` and
handle ``None`` themselves.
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

    On a hub only the per-request contextvar counts, which ``ProjectContextMiddleware`` sets for a registered
    ``/p/{slug}/``: ``resolve_project_dir_or_none()`` runs with no daemon registry and no default, so neither the
    single-entry registry step nor the startup project can answer, and that variant has no working-directory step.
    Each would let a request for an unknown slug act on some other project. A single-project server runs the same
    chain with its startup project as the default and still no daemon registry.

    ``app.state.multi_project`` is read directly, not through ``getattr`` with a default: ``create_app()`` always sets
    it, and an app that lacks it must fail loudly rather than quietly treat a hub as a single-project server.
    """
    if request.app.state.multi_project:
        return resolve_project_dir_or_none()
    return resolve_project_dir_or_none(default_project_dir=agent_pool.get_default_project_dir())


async def resolve_active_project(request: Request) -> Path:  # NOSONAR(S7503)
    """The request's project (``_project_for``), or ``ProjectNotResolvedError`` when there is none.

    ``_project_not_resolved_handler`` in ``sova/dashboard/app.py`` answers that error with 404 on a hub ``/p/`` path
    and 503 ``No project is configured for this dashboard`` anywhere else.

    ``async`` so FastAPI runs it on the event loop, in the request's context, rather than in a worker thread.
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
