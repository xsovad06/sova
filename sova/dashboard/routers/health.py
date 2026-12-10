"""Health API: read-only diagnostic checks for the settings page panel."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter
from pydantic import BaseModel

from sova.config.loader import load_config
from sova.dashboard.config_errors import load_config_or_http
from sova.dashboard.project import ActiveProject, OptionalActiveProject
from sova.dashboard.services import health_service
from sova.ipc.notifications import push_status

router = APIRouter(prefix="/health", tags=["health"])


class PushStatusResponse(BaseModel):
    """One project's ntfy delivery state (``sova.ipc.notifications.push_status``): counters and timestamps only."""

    configured: bool | None
    last_success_at: str | None
    last_failure_at: str | None
    consecutive_failures: int


@router.get("/checks")
async def checks(project_dir: OptionalActiveProject) -> dict:
    """Run every diagnostic check (sova.utils.diagnostics) and return the results.

    Never 500s: health_service.get_health_checks() converts any internal
    failure into a single failed check row rather than raising, and a server
    with no project gets one failed ``project`` row (``no_project_checks()``).
    """
    if project_dir is None:
        return health_service.no_project_checks()
    return await health_service.get_health_checks(project_dir)


@router.get("/project")
async def project(project_dir: ActiveProject) -> dict:
    """The project directory this server serves, so a client can confirm it reached the project it means.

    Read by the MCP operator tools before they send a project-scoped call to a single-project server: the
    configured port can belong to another project's server, or to an unrelated local app. The ``project_dir`` key
    (an absolute, resolved path) is a contract with ``sova/mcp/operator.py``, pinned by
    ``TestHealthChecksAPI.test_project_endpoint_reports_the_served_project_dir``. Like the rest of ``/api/health``
    it is read-only and carries no auth beyond the Host check. This route is a deliberate addition to the
    dashboard routers: no existing route reports the served directory.
    """
    return {"project_dir": str(project_dir.resolve())}


@router.get("/push", response_model=PushStatusResponse)
async def push(project_dir: ActiveProject) -> PushStatusResponse:
    """This project's ntfy delivery state for the phone page: the same entry ``/api/health`` reports under ``push``.

    Counters and timestamps only (``sova.ipc.notifications.push_status``); the URL, topic and token never appear.
    A config that does not load answers through the shared mapping (``load_config_or_http()``).
    """

    def read() -> PushStatusResponse:
        config = load_config_or_http(lambda: load_config(project_dir), event="health.push.config_load_failed")
        return PushStatusResponse(**push_status(project_dir, config.notification))

    return await asyncio.to_thread(read)
