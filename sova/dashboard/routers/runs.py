"""Runs API: task run history from the database."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import RedirectResponse

from sova.dashboard.services import run_service
from sova.db.session import get_session

router = APIRouter(prefix="/runs", tags=["runs"])


@router.get("")
async def list_runs(limit: int = 50, status: str | None = None) -> dict:
    async with await get_session() as session:
        runs = await run_service.list_runs(session, limit=limit, status=status)
    return {"runs": runs}


@router.get("/{run_id}", responses={404: {"description": "Run not found"}})
async def get_run(run_id: int) -> dict:
    async with await get_session() as session:
        run = await run_service.get_run(session, run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="Run not found")
        steps = await run_service.get_run_steps(session, run_id)
    return {"run": run, "steps": steps}


@router.post("/{run_id}/mark-failed", status_code=308, responses={308: {"description": "Moved to the Work API"}})
async def mark_run_failed_moved(request: Request, run_id: int) -> RedirectResponse:
    """The old path: redirect to ``/work/{run_id}/mark-failed``, under the same API prefix.

    308, not 301: a client following a 301 may resend the POST as a GET, which the Work route does not take.
    """
    api_prefix = request.url.path.rsplit("/runs/", 1)[0]
    return RedirectResponse(url=f"{api_prefix}/work/{run_id}/mark-failed", status_code=308)
