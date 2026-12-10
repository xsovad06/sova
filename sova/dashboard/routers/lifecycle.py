"""Lifecycle API router: issue lifecycle tracking and phase control."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from sova.config.loader import load_config
from sova.core.state import LifecyclePhase
from sova.dashboard.project import ActiveProject
from sova.db.limits import LIST_LIMIT_DEFAULT, LIST_LIMIT_MAX
from sova.db.session import get_session
from sova.runs import issue_lifecycle
from sova.utils.logging import get_logger

log = get_logger(component="dashboard.api.lifecycle")

router = APIRouter(prefix="/lifecycle", tags=["lifecycle"])

_VALID_PHASES = {p.value for p in LifecyclePhase}


class AdvanceRequest(BaseModel):
    to_phase: str


# Read endpoints -----------------------------------------------------------


@router.get("/active")
async def list_active(
    limit: Annotated[int, Query(ge=1, le=LIST_LIMIT_MAX)] = LIST_LIMIT_DEFAULT,
    since: datetime | None = None,
) -> dict:
    """List active lifecycles, most recently updated first: at most ``limit``, updated at or after ``since``.

    ``truncated`` is true when more matched than the page carries.
    """
    async with await get_session() as session, session.begin():
        lifecycles, truncated = await issue_lifecycle.list_active_lifecycles(session, limit=limit, since=since)
        return {"lifecycles": [issue_lifecycle.lifecycle_to_dict(lc) for lc in lifecycles], "truncated": truncated}


@router.get("/issue/{issue_number}")
async def get_by_issue(issue_number: str, project_dir: ActiveProject) -> dict:
    """Get the lifecycle for an issue (real or reconstructed)."""
    github_repo = ""
    github_user = ""
    try:
        cfg = load_config(project_dir)
        github_repo = cfg.github_repo or ""
        github_user = cfg.github_user or ""
    except (OSError, ValueError, AttributeError):
        log.debug("config.load_failed", exc_info=True)

    async with await get_session() as session, session.begin():
        result = await issue_lifecycle.build_lifecycle_view(
            session, issue_number, github_repo=github_repo, github_user=github_user
        )
        if result is None:
            raise HTTPException(status_code=404, detail=f"No lifecycle found for issue #{issue_number}")
        return result


@router.get("/{lifecycle_id}")
async def get_lifecycle(lifecycle_id: int) -> dict:
    """Get a lifecycle by ID with full phase detail."""
    async with await get_session() as session, session.begin():
        lc = await issue_lifecycle.get_lifecycle(session, lifecycle_id)
        if lc is None:
            raise HTTPException(status_code=404, detail="Lifecycle not found")
        return issue_lifecycle.lifecycle_to_dict(lc)


# Phase action endpoints ---------------------------------------------------


@router.post("/{lifecycle_id}/phase/{phase}/start")
async def start_phase(lifecycle_id: int, phase: str) -> dict:
    """Start a phase within a lifecycle."""
    if phase not in _VALID_PHASES:
        raise HTTPException(status_code=400, detail=f"Invalid phase: {phase}")
    async with await get_session() as session, session.begin():
        record = await issue_lifecycle.start_phase(session, lifecycle_id, phase)
        if record is None:
            raise HTTPException(status_code=404, detail="Lifecycle not found or phase cannot be started")
        return {"status": "started", "phase": phase, "attempt": record.attempt}


@router.post("/{lifecycle_id}/phase/{phase}/skip")
async def skip_phase(lifecycle_id: int, phase: str) -> dict:
    """Skip a phase and advance."""
    if phase not in _VALID_PHASES:
        raise HTTPException(status_code=400, detail=f"Invalid phase: {phase}")
    async with await get_session() as session, session.begin():
        ok = await issue_lifecycle.skip_phase(session, lifecycle_id, phase)
        if not ok:
            raise HTTPException(status_code=400, detail="Failed to skip phase")
        lc = await issue_lifecycle.get_lifecycle(session, lifecycle_id)
        return {"status": "skipped", "phase": phase, "current_phase": lc.current_phase if lc else None}


@router.post("/{lifecycle_id}/phase/{phase}/restart")
async def restart_phase(lifecycle_id: int, phase: str) -> dict:
    """Restart a failed or stopped phase."""
    if phase not in _VALID_PHASES:
        raise HTTPException(status_code=400, detail=f"Invalid phase: {phase}")
    async with await get_session() as session, session.begin():
        record = await issue_lifecycle.restart_phase(session, lifecycle_id, phase)
        if record is None:
            raise HTTPException(status_code=400, detail="No failed or stopped phase to restart")
        return {"status": "restart_ready", "phase": phase}


@router.post("/{lifecycle_id}/advance")
async def force_advance(lifecycle_id: int, req: AdvanceRequest) -> dict:
    """Force-advance the lifecycle to a specific phase."""
    async with await get_session() as session, session.begin():
        ok = await issue_lifecycle.force_advance(session, lifecycle_id, req.to_phase)
        if not ok:
            raise HTTPException(status_code=400, detail="Failed to advance lifecycle")
        return {"status": "advanced", "to_phase": req.to_phase}


@router.post("/{lifecycle_id}/abandon")
async def abandon(lifecycle_id: int) -> dict:
    """Abandon a lifecycle."""
    async with await get_session() as session, session.begin():
        ok = await issue_lifecycle.abandon_lifecycle(session, lifecycle_id)
        if not ok:
            raise HTTPException(status_code=400, detail="Failed to abandon lifecycle")
        return {"status": "abandoned"}
