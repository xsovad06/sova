"""Briefing API: dashboard page backing the awareness briefing."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Annotated

from fastapi import APIRouter, HTTPException, Path
from sqlalchemy.exc import SQLAlchemyError

from sova.dashboard.project import ActiveProject
from sova.dashboard.services import awareness_service
from sova.db.models import DISMISSED_ITEM_ID_MAX
from sova.db.session import ProjectNotResolvedError
from sova.utils.logging import get_logger

router = APIRouter(prefix="/briefing", tags=["briefing"])
log = get_logger(component="dashboard.briefing")


@router.get("")
async def get_briefing(project_dir: ActiveProject) -> dict:
    # Same window as /feed/briefing (start of day), so the page and the feed
    # card agree on what "the briefing" covers: both go through
    # awareness_service.get_briefing() so the payload shape never drifts.
    start_of_day = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    try:
        return await awareness_service.get_briefing(project_dir, since=start_of_day)
    except Exception:  # noqa: BLE001 (briefing aggregates many providers; an empty briefing beats a 500)
        # Mirror /feed/briefing for a degraded/misconfigured awareness setup: render an empty-but-valid briefing
        # instead of a 500. With no project at all this route answers 503 before reaching here (the feed's
        # OptionalActiveProject card renders the empty briefing instead).
        log.warning("briefing.get.error", exc_info=True)
        return awareness_service.empty_briefing()


@router.get("/providers", responses={500: {"description": "Internal error"}})
async def get_providers(project_dir: ActiveProject) -> dict:
    statuses = await awareness_service.get_provider_statuses(project_dir)
    return {"providers": statuses}


@router.post("/{item_id}/dismiss", responses={503: {"description": "The dismissal could not be saved"}})
async def dismiss_item(
    item_id: Annotated[str, Path(max_length=DISMISSED_ITEM_ID_MAX)], project_dir: ActiveProject
) -> dict:
    try:
        await awareness_service.dismiss_item(project_dir, item_id)
    except (SQLAlchemyError, OSError, ProjectNotResolvedError) as exc:
        # ProjectNotResolvedError here is the service's own session failing to find the project's database
        # (tests/test_dashboard_briefing.py): a request with no project never gets this far, ActiveProject refuses it.
        # The page keeps the card and shows its "Failed to dismiss" toast; the briefing itself is unaffected.
        log.warning("briefing.dismiss.write_failed", item_id=item_id, exc_info=True)
        raise HTTPException(status_code=503, detail="Failed to save the dismissal") from exc
    return {"dismissed": True}
