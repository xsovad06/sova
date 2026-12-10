"""Resources API: resource monitoring data for agent runs."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, HTTPException, Query, Request

from sova.config.context import get_project_slug
from sova.dashboard.project import ActiveProject, OptionalActiveProject
from sova.dashboard.services import resource_service
from sova.db.session import get_session
from sova.monitoring import system_metrics as monitoring_metrics
from sova.monitoring.system_metrics import SystemMetricsResponse

router = APIRouter(prefix="/resources")


@router.get(
    "/{run_id}/summary",
    responses={404: {"description": "Run not found"}, 500: {"description": "Internal error"}},
)
async def resource_summary(run_id: int) -> dict:
    async with await get_session() as session:
        result = await resource_service.get_resource_summary(session, run_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Run not found")
    return result


@router.get(
    "/{run_id}/samples",
    responses={404: {"description": "Run not found"}, 500: {"description": "Internal error"}},
)
async def resource_samples(run_id: int, limit: int = Query(default=500, ge=1, le=2000)) -> dict:
    async with await get_session() as session:
        result = await resource_service.get_resource_samples(session, run_id, limit=limit)
    if result is None:
        raise HTTPException(status_code=404, detail="Run not found")
    return result


@router.get("/live/{run_id}", responses={500: {"description": "Internal error"}})
async def live_metrics(run_id: int) -> dict:
    result = monitoring_metrics.get_live_metrics(run_id)
    if result is None:
        return {"run_id": run_id, "cpu_percent": None, "memory_rss_bytes": None}
    return result


@router.get("/system", responses={500: {"description": "Internal error"}})
async def system_info() -> dict:
    return monitoring_metrics.get_system_info()


@router.get("/system/metrics", responses={500: {"description": "Internal error"}})
async def system_metrics(project_dir: OptionalActiveProject) -> SystemMetricsResponse:
    metrics = await asyncio.to_thread(monitoring_metrics.get_system_metrics)
    return await resource_service.with_agent_variants(metrics, project_dir)


@router.get("/system/history", response_model=None, responses={500: {"description": "Internal error"}})
async def system_metrics_history() -> list[dict]:
    return monitoring_metrics.get_system_metrics_history()


@router.get("/cross-project", responses={500: {"description": "Internal error"}})
async def cross_project_metrics(request: Request, project_dir: ActiveProject) -> dict:
    # Only a multi-project hub answers from its own projects: a slug on a single-project dashboard's context
    # (which has no hub to read) must not switch it away from the snapshot files.
    slug = get_project_slug() if getattr(request.app.state, "multi_project", False) else None
    return await asyncio.to_thread(resource_service.get_cross_project_metrics, project_dir, slug)


@router.get("/capacity", response_model=None, responses={500: {"description": "Internal error"}})
async def capacity_recommendation(project_dir: ActiveProject) -> dict:
    async with await get_session(project_dir=project_dir) as session:
        return await resource_service.get_capacity_recommendation(session, project_dir)


@router.get("/energy/total", response_model=None, responses={500: {"description": "Internal error"}})
async def total_energy(project_dir: ActiveProject) -> dict:
    async with await get_session(project_dir=project_dir) as session:
        return await resource_service.get_total_energy(session)
