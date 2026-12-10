"""Activity feed router: SSE stream, history, activity narration, and briefing endpoints."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from datetime import datetime, timezone
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query
from starlette.requests import Request
from starlette.responses import StreamingResponse

from sova.dashboard.project import ActiveProject, OptionalActiveProject
from sova.dashboard.services import awareness_service, feed_activity_service
from sova.utils.logging import get_logger
from sova.work.feed import FeedService, get_feed_service

log = get_logger(component="dashboard.feed.router")

router = APIRouter(prefix="/feed", tags=["feed"])


@router.get("/stream")
async def feed_stream(request: Request) -> StreamingResponse:
    """SSE endpoint: streams FeedEvents to the browser."""
    feed = get_feed_service()
    sub_id, queue = feed.subscribe()

    async def event_generator() -> AsyncGenerator[str, None]:
        try:
            yield "event: connected\ndata: {}\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=15.0)
                    yield feed.to_sse(event)
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            feed.unsubscribe(sub_id)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/history")
async def feed_history(
    feed: Annotated[FeedService, Depends(get_feed_service)],
    since_id: Annotated[int, Query(ge=0)] = 0,
    before_id: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> dict:
    """Return feed events.

    Two modes:
    - ``before_id`` > 0: backward pagination from the DB (infinite scroll).
      Returns older persisted events (oldest-first) plus a ``has_more`` flag.
    - otherwise: reconnection gap-fill from the in-memory buffer, returning
      events after ``since_id`` and a ``gap_detected`` flag when the buffer
      has already dropped events the client missed.
    """
    if before_id > 0:
        events, has_more = await feed.history_page(before_id=before_id, limit=limit)
        return {"events": events, "has_more": has_more}

    buffered, gap = feed.history(since_id=since_id)
    result: dict = {"events": [e.to_dict() for e in buffered]}
    if gap:
        result["gap_detected"] = True
        # Backfill from the DB so the client recovers events dropped from the
        # ring buffer during a long disconnect. Paginate until we reach since_id
        # or run out of persisted events, so no events are permanently lost.
        all_backfill: list[dict] = []
        cursor = buffered[0].id if buffered else None
        total = 0
        max_events = 5000
        while cursor is not None and total < max_events:
            older, has_more = await feed.history_page(before_id=cursor, limit=limit)
            older = [e for e in older if e["id"] > since_id]
            total += len(older)
            all_backfill = older + all_backfill
            if not has_more or not older:
                break
            cursor = older[0]["id"]
        result["events"] = all_backfill + result["events"]
    return result


@router.get("/activity")
async def feed_activity(project_dir: ActiveProject, tz: Annotated[str | None, Query()] = None) -> dict[str, Any]:
    """The feed as narration: today, what needs the user, background counts and past periods.

    ``tz`` is the browser's IANA zone; a missing or unknown one is read as UTC. Scoped to the request's project.
    """
    return await feed_activity_service.build_activity(project_dir, tz)


@router.get("/briefing")
async def feed_briefing(project_dir: OptionalActiveProject) -> dict[str, Any]:
    """Generate a morning briefing by aggregating awareness providers.

    Returns an empty briefing (never a 500) when the server has no project,
    awareness is disabled, no providers are configured, or all providers fail,
    so the client can always render the briefing card gracefully.
    """
    if project_dir is None:
        return awareness_service.empty_briefing()
    try:
        start_of_day = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
        return await awareness_service.get_briefing(project_dir, since=start_of_day)
    except Exception:  # noqa: BLE001 (briefing aggregates many providers; an empty briefing beats a 500)
        log.debug("feed.briefing_failed", exc_info=True)
        return awareness_service.empty_briefing()
