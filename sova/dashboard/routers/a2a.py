"""A2A protocol API router: Agent Card discovery and task management."""

from __future__ import annotations

import asyncio
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from sqlalchemy import func, select

from sova.a2a.agent_card import generate_role_card
from sova.a2a.task_mapping import sova_status_to_a2a, task_run_to_a2a_task
from sova.config.context import resolve_project_dir_or_none
from sova.config.loader import load_config
from sova.config.models import ProjectConfig
from sova.dashboard.project import resolve_active_project
from sova.dashboard.security import require_same_origin_csrf
from sova.db.models import TaskRun
from sova.db.session import get_session
from sova.runs.mcp_token import get_or_generate_secret, validate_mcp_token
from sova.runs.pool import get_default_project_dir
from sova.utils.logging import get_logger

log = get_logger(component="dashboard.api.a2a")

router = APIRouter(prefix="/a2a", tags=["a2a"])


def _get_a2a_config() -> ProjectConfig | None:
    """Load the project config for the default project (``load_config`` caches it process-wide)."""
    project_dir = resolve_project_dir_or_none(default_project_dir=get_default_project_dir())
    if project_dir is None:
        return None
    return load_config(project_dir)


def _require_a2a_enabled() -> None:
    """Raise 404 if A2A protocol is disabled in config."""
    cfg = _get_a2a_config()
    if cfg is None or not cfg.a2a.enabled:
        raise HTTPException(status_code=404, detail="A2A protocol is disabled")


def _card_endpoint_base(request: Request, cfg: ProjectConfig | None) -> str:
    """The base URL a role card advertises: ``a2a.endpoint_base`` when set, else the request's own base.

    A hub serves a project's A2A routes only under ``/p/{slug}``, so on a hub the slug prefix is appended to
    either base (unless the configured one already ends with it): a card pointing at the root would send A2A
    clients to ``/a2a/...``, which a hub does not route.
    """
    base = ((cfg.a2a.endpoint_base if cfg else "") or str(request.base_url)).rstrip("/")
    slug = request.path_params.get("slug")
    if slug and not base.endswith(f"/p/{slug}"):
        base = f"{base}/p/{slug}"
    return base


def _parse_run_id(task_id: str) -> int | None:
    """Extract the numeric TaskRun ID from an A2A task ID like 'sova-run-42'."""
    prefix = "sova-run-"
    if task_id.startswith(prefix):
        try:
            return int(task_id[len(prefix) :])
        except ValueError:
            return None
    return None


# The reads take the CSRF guard every other router gets at registration (``_register_api_routers()``);
# the router as a whole cannot, since cancel authenticates with its run-scoped bearer token instead.
_READ_GUARD = [Depends(require_same_origin_csrf)]

# ``response_model=None`` on the annotated reads: a return annotation would otherwise become the response
# model, and pydantic's JSON mode would send a Decimal as a string and a UTC datetime as ``...Z``, where
# ``jsonable_encoder`` (the path A2A clients have always seen) sends a number and ``+00:00``.


@router.get("/tasks", dependencies=_READ_GUARD, response_model=None)
async def list_a2a_tasks(request: Request, limit: int = 50, offset: int = 0) -> dict[str, Any]:
    """List recent SOVA tasks in A2A format with pagination."""
    _require_a2a_enabled()

    capped_limit = min(max(limit, 1), 100)
    capped_offset = max(offset, 0)

    async with await get_session() as session, session.begin():
        count_stmt = select(func.count(TaskRun.id))
        total = (await session.execute(count_stmt)).scalar() or 0

        stmt = select(TaskRun).order_by(TaskRun.started_at.desc()).offset(capped_offset).limit(capped_limit)
        result = await session.execute(stmt)
        runs = result.scalars().all()
        tasks = [task_run_to_a2a_task(r) for r in runs]

    return {"tasks": tasks, "total": total, "limit": capped_limit, "offset": capped_offset}


@router.get("/tasks/{task_id}", dependencies=_READ_GUARD, response_model=None)
async def get_a2a_task(request: Request, task_id: str) -> dict[str, Any]:
    """Get a single SOVA task in A2A format."""
    _require_a2a_enabled()

    run_id = _parse_run_id(task_id)
    if run_id is None:
        raise HTTPException(status_code=404, detail=f"Invalid task ID: {task_id}")

    async with await get_session() as session, session.begin():
        run = await session.get(TaskRun, run_id)
        if run is None:
            raise HTTPException(status_code=404, detail=f"Task not found: {task_id}")
        return task_run_to_a2a_task(run)


async def _validate_a2a_cancel_auth(
    task_id: str,
    request: Request,
    authorization: Annotated[str | None, Header()] = None,
) -> int:
    """Gate the one mutating A2A route with the same run-scoped HMAC token MCP uses.

    Every other A2A route is a read, unauthenticated by design (see the module's
    read-only task/card endpoints above). Cancellation is the exception, so it
    reuses `sova.runs.mcp_token`'s existing generate/validate pair rather than a new
    scheme: a caller must hold a token minted for the exact run_id `task_id`
    encodes, the same bearer-token shape agents already present to `/mcp`.

    Raises:
        HTTPException: 404 if A2A is disabled or the task ID is malformed,
            401 if the token is missing or invalid, 403 if it is valid but
            scoped to a different run.
    """
    _require_a2a_enabled()

    run_id = _parse_run_id(task_id)
    if run_id is None:
        raise HTTPException(status_code=404, detail=f"Invalid task ID: {task_id}")

    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing or invalid Authorization header")

    # Resolved after the header check, so a request with no token is a 401 whatever the server's state.
    # The secret lookup reads (and on first use writes) a file, so it runs off the event loop.
    secret = await asyncio.to_thread(get_or_generate_secret, await resolve_active_project(request))
    token = authorization[7:]

    try:
        token_run_id = validate_mcp_token(token, secret)
    except ValueError as e:
        log.warning("a2a.cancel_auth_failed", error=str(e), exc_info=True)
        raise HTTPException(status_code=401, detail="Invalid or expired token") from e

    if token_run_id != run_id:
        raise HTTPException(status_code=403, detail=f"Token does not authorize task {task_id}")

    return run_id


@router.post("/tasks/{task_id}/cancel")
async def cancel_a2a_task(
    request: Request,
    task_id: str,
    authenticated_run_id: Annotated[int, Depends(_validate_a2a_cancel_auth)],
) -> dict[str, Any]:
    """Cancel a running SOVA task."""
    from sova.core.state import TASK_RUN_TERMINAL
    from sova.runs import lifecycle as agent_lifecycle

    async with await get_session() as session, session.begin():
        run = await session.get(TaskRun, authenticated_run_id)
        if run is None:
            raise HTTPException(status_code=404, detail=f"Task not found: {task_id}")
        if run.status in TASK_RUN_TERMINAL:
            a2a_state = sova_status_to_a2a(run.status)
            return {"id": task_id, "status": {"state": a2a_state, "message": "Already terminal"}}
        run.status = "rejected"

    try:
        await agent_lifecycle.stop_agent(run_id=authenticated_run_id)
    except Exception:  # noqa: BLE001 (the run is already marked rejected; stop failure is reported only)
        log.warning("a2a.stop_agent_after_reject_failed", run_id=authenticated_run_id, exc_info=True)
    return {"id": task_id, "status": {"state": "canceled", "message": "Task canceled"}}


@router.get("/{role}/agent.json", response_model=None)
async def role_agent_card(request: Request, role: str) -> dict[str, Any]:
    """Return the A2A Agent Card for a specific SOVA role."""
    _require_a2a_enabled()
    card = generate_role_card(role, endpoint_base=_card_endpoint_base(request, _get_a2a_config()))
    if card is None:
        raise HTTPException(status_code=404, detail=f"Unknown role: {role}")
    return card
