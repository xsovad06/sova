"""Activity feed service: in-memory event bus with SSE streaming + DB history.

Captures significant operations (agent lifecycle, batch progress, handoff
state changes, pipeline steps) and streams them to connected browser tabs via SSE.

The in-memory ring buffer drives SSE fan-out and fast reconnection gap-fill.
Events are also persisted to the ``feed_events`` table so the chat-style
cockpit timeline (issue #852) has durable history that survives page reloads
and server restarts, and can be paginated backward (infinite scroll).

Several processes (the server, each ``sova run``) write one project's table, so
the stored id is settled at write time, and an event reaches the buffer and the
subscribers after that write (issue #1748), or after ``_PUBLISH_WAIT_S`` when the write is slower.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from sova.db.session import get_session
from sova.utils.logging import get_logger

log = get_logger(component="dashboard.feed")


class FeedEventSeverity(str, Enum):
    info = "info"
    success = "success"
    warning = "warning"
    error = "error"


@dataclass
class FeedEvent:
    id: int
    severity: FeedEventSeverity
    title: str
    detail: str | None = None
    category: str = "system"
    metadata: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    # True on a row still being written whose event subscribers already have, so the write keeps that id.
    shown: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "severity": self.severity.value,
            "title": self.title,
            "detail": self.detail,
            "category": self.category,
            "metadata": self.metadata,
            "timestamp": self.timestamp,
        }


_BUFFER_SIZE = 500
_QUEUE_MAX = 100
# Writes tried for one event while other processes keep taking the id it was about to use.
_PERSIST_ATTEMPTS = 5
# How long a write may hold an event back from live subscribers: a locked database must not stall the live feed.
_PUBLISH_WAIT_S = 2.0


def _record_to_dict(record: Any) -> dict[str, Any]:
    """Serialize a FeedEventRecord row into the same shape as FeedEvent.to_dict()."""
    created = record.created_at
    if isinstance(created, datetime):
        ts = created.timestamp()
    else:
        ts = time.time()
    return {
        "id": record.id,
        "severity": record.severity,
        "title": record.title,
        "detail": record.detail,
        "category": record.category,
        "metadata": record.metadata_json or {},
        "timestamp": ts,
    }


class FeedService:
    """Singleton event bus: ring buffer + fan-out to SSE subscribers + DB history."""

    def __init__(self) -> None:
        self._buffer: deque[FeedEvent] = deque(maxlen=_BUFFER_SIZE)
        self._subscribers: dict[int, asyncio.Queue[FeedEvent]] = {}
        self._id_counter = itertools.count(1)
        # The highest id handed to subscribers, so ids only rise in the buffer even across a hub's databases.
        self._last_published_id = 0
        self._sub_counter = 0
        # Holds references to in-flight persistence tasks so they are not
        # garbage-collected before they finish (asyncio only holds weak refs).
        self._pending_persist: set[asyncio.Task[None]] = set()
        # Serializes DB writes: concurrent AsyncSessions can share a single
        # underlying DBAPI connection (e.g. SQLite's StaticPool for in-memory
        # test databases), where interleaved transactions from unserialized
        # concurrent commits can silently drop or reorder writes.
        self._persist_lock = asyncio.Lock()

    async def init_counter(self, project_dir: Path | None = None) -> None:
        """Advance the id counter past the project's highest stored id at startup, never backwards.

        Safe to call once per project of a hub, and while events are emitted. ``_store()`` still checks each write,
        since another process may store events after this.
        """
        try:
            from sqlalchemy import func, select

            from sova.db.models import FeedEventRecord

            async with await get_session(project_dir) as session:
                max_id = (await session.execute(select(func.max(FeedEventRecord.id)))).scalar()
            if max_id:
                self._advance_counter(max_id)
        except (OSError, RuntimeError, SQLAlchemyError):
            log.debug("feed.init_counter_failed", exc_info=True)

    def _advance_counter(self, used_id: int) -> None:
        """Move the id counter past *used_id*, never backwards."""
        self._id_counter = itertools.count(max(next(self._id_counter), used_id + 1))

    def emit(
        self,
        title: str,
        *,
        severity: FeedEventSeverity = FeedEventSeverity.info,
        detail: str | None = None,
        category: str = "system",
        metadata: dict[str, Any] | None = None,
        project_dir: Path | None = None,
        on_unstored: Callable[[], None] | None = None,
    ) -> FeedEvent:
        """Record an event and return it.

        *project_dir* names the project whose history keeps the event; a background task has no request context, so
        without it a hub stores nothing. None means the active project.
        With a running event loop the event is stored first and reaches the buffer and the subscribers after that,
        so its ``id`` is provisional until ``_persist()`` has run. Without one it is published at once, unstored.
        *on_unstored* is called when that write fails, for a caller that must report the event again.
        """
        event = FeedEvent(
            id=next(self._id_counter),
            severity=severity,
            title=title,
            detail=detail,
            category=category,
            metadata=metadata or {},
        )
        if not self._schedule_persist(event, project_dir, on_unstored):
            self._publish(event)
        return event

    def _publish(self, event: FeedEvent) -> None:
        """Hand the event, whose id is final, to the ring buffer and every subscriber."""
        self._last_published_id = max(self._last_published_id, event.id)
        self._advance_counter(event.id)
        self._buffer.append(event)

        for queue in self._subscribers.values():
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                pass  # drop for slow consumers

        log.debug("Feed event emitted", event_id=event.id, title=event.title)

    def _schedule_persist(
        self, event: FeedEvent, project_dir: Path | None, on_unstored: Callable[[], None] | None
    ) -> bool:
        """Persist, then publish, the event in a non-blocking background task. True when one was scheduled.

        False when there is no running event loop (e.g. sync CLI contexts):
        persistence is a best-effort side effect, never fatal to emit().
        Without a project_dir the active one is captured now, because the
        background task runs outside the request's contextvar scope.
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return False

        from sova.config.context import get_project_dir

        if project_dir is None:
            project_dir = get_project_dir()
        task = loop.create_task(self._persist(event, project_dir, on_unstored))
        self._pending_persist.add(task)
        task.add_done_callback(self._pending_persist.discard)
        return True

    async def drain_persist(self) -> None:
        """Await all in-flight persistence tasks. Call before close_db()."""
        if self._pending_persist:
            await asyncio.gather(*self._pending_persist, return_exceptions=True)

    async def _persist(
        self, event: FeedEvent, project_dir: Path | None, on_unstored: Callable[[], None] | None = None
    ) -> None:
        """Store the event, then publish it under its stored id; a failed write is logged, not raised.

        A write slower than ``_PUBLISH_WAIT_S`` no longer holds the event back: it is published under the id
        the write holds so far while the write, which works on a copy, carries on.
        """
        row = replace(event)
        write = asyncio.create_task(self._write(row, project_dir))
        try:
            done, _ = await asyncio.wait({write}, timeout=_PUBLISH_WAIT_S)
            if not done:
                event.id = row.id  # the write may already have chosen it, past other processes' events
                self._publish_unstored(event)
                log.warning("feed.persist_slow", event_id=event.id, title=event.title)
                row.id, row.shown = max(row.id, event.id), True
            stored = await write
            if done:
                event.id = row.id
                if stored:
                    self._publish(event)
                else:
                    self._publish_unstored(event)
            if not stored and on_unstored is not None:
                on_unstored()
        finally:
            if not write.done():
                # A second cancel, on a write already being cancelled, would cut off the closing of its session.
                if not write.cancelling():
                    write.cancel()
                # Until that closing ends, a drain's caller must not go on to close_db(): the two can deadlock.
                await asyncio.wait({write})

    async def _write(self, row: FeedEvent, project_dir: Path | None) -> bool:
        """``_store()`` one event at a time; False, logged, when it failed."""
        async with self._persist_lock:
            try:
                await self._store(row, project_dir)
            except Exception:  # noqa: BLE001 (a failed feed write must never reach the emitter; the event still shows live)
                log.warning("feed.persist_failed", event_id=row.id, title=row.title, exc_info=True)
                return False
        return True

    def _publish_unstored(self, event: FeedEvent) -> None:
        """Publish an event that has no stored id yet, above every id already published."""
        event.id = max(event.id, self._last_published_id + 1)
        self._publish(event)

    async def _store(self, event: FeedEvent, project_dir: Path | None) -> None:
        """Insert the event above every id already in the project's table, moving ``event.id`` up when needed.

        Another process may take the chosen id between the read and the insert, so a collision reads the highest id
        again, up to ``_PERSIST_ATTEMPTS`` times; the last one is raised with ``event.id`` past the taken id. Any
        other failure is raised at once.
        """
        from sqlalchemy import func, select

        from sova.db.models import FeedEventRecord

        async with await get_session(project_dir) as session:
            for attempt in range(1, _PERSIST_ATTEMPTS + 1):
                stored_max = await session.scalar(select(func.max(FeedEventRecord.id))) or 0
                floor = 0 if event.shown else self._last_published_id + 1
                event.id = record_id = max(event.id, stored_max + 1, floor)
                session.add(
                    FeedEventRecord(
                        id=record_id,  # keep the in-memory id and DB id in one space
                        severity=event.severity.value,
                        title=event.title[:500],
                        detail=event.detail,
                        category=event.category[:64],
                        metadata_json=event.metadata or None,
                        created_at=datetime.fromtimestamp(event.timestamp, tz=timezone.utc),
                    )
                )
                try:
                    await session.commit()
                    return
                except IntegrityError:
                    await session.rollback()
                    taken = await session.scalar(select(FeedEventRecord.id).where(FeedEventRecord.id == record_id))
                    if taken is None:
                        raise
                    if attempt == _PERSIST_ATTEMPTS:
                        event.id += 1  # published unstored, so never under the id of another process's event
                        raise
                    log.debug("feed.id_taken", event_id=event.id, attempt=attempt)

    def subscribe(self) -> tuple[int, asyncio.Queue[FeedEvent]]:
        self._sub_counter += 1
        sub_id = self._sub_counter
        queue: asyncio.Queue[FeedEvent] = asyncio.Queue(maxsize=_QUEUE_MAX)
        self._subscribers[sub_id] = queue
        return sub_id, queue

    def unsubscribe(self, sub_id: int) -> None:
        self._subscribers.pop(sub_id, None)

    def history(self, since_id: int = 0) -> tuple[list[FeedEvent], bool]:
        """Return events after since_id and whether a gap was detected."""
        oldest_id = self._buffer[0].id if self._buffer else 0
        gap = since_id > 0 and oldest_id > 0 and since_id < oldest_id
        return [e for e in self._buffer if e.id > since_id], gap

    async def history_page(
        self,
        *,
        before_id: int | None = None,
        limit: int = 50,
        project_dir: Path | None = None,
    ) -> tuple[list[dict[str, Any]], bool]:
        """Return a page of persisted events for backward pagination.

        Events are returned oldest-first (chat order). ``before_id`` is an
        exclusive cursor: only events with a smaller id are returned, so the
        client passes the id of its oldest loaded event to load older ones.
        The second tuple element indicates whether more history exists.
        """
        limit = max(1, min(limit, 200))
        try:
            from sqlalchemy import select

            from sova.db.models import FeedEventRecord

            async with await get_session(project_dir) as session:
                stmt = select(FeedEventRecord)
                if before_id is not None and before_id > 0:
                    stmt = stmt.where(FeedEventRecord.id < before_id)
                # Fetch one extra to detect whether more history remains.
                stmt = stmt.order_by(FeedEventRecord.id.desc()).limit(limit + 1)
                rows = list((await session.execute(stmt)).scalars().all())

            has_more = len(rows) > limit
            rows = rows[:limit]
            # Return oldest-first for natural chat rendering.
            rows.reverse()
            return [_record_to_dict(r) for r in rows], has_more
        except (OSError, RuntimeError, SQLAlchemyError):
            log.debug("feed.history_page_failed", exc_info=True)
            return [], False

    async def prune_old_events(self, *, retention_days: int, project_dir: Path | None = None) -> int | None:
        """Delete persisted events older than retention_days. Returns rows deleted, None when the prune failed."""
        if retention_days < 1:
            return 0
        try:
            from sqlalchemy import delete

            from sova.db.models import FeedEventRecord

            cutoff = datetime.now(timezone.utc) - timedelta(days=retention_days)
            async with await get_session(project_dir) as session:
                result = await session.execute(delete(FeedEventRecord).where(FeedEventRecord.created_at < cutoff))
                await session.commit()
                return result.rowcount or 0
        except (OSError, RuntimeError, SQLAlchemyError):
            log.warning("feed.prune_failed", exc_info=True)
            return None

    def to_sse(self, event: FeedEvent) -> str:
        try:
            data = json.dumps(event.to_dict())
        except (TypeError, ValueError):
            log.error("feed.serialize_failed", event_id=event.id, exc_info=True)
            fallback = {"id": event.id, "severity": "error", "title": "Feed serialization error", "category": "system"}
            data = json.dumps(fallback)
        return f"id: {event.id}\nevent: feed\ndata: {data}\n\n"


_feed_service: FeedService | None = None


def get_feed_service() -> FeedService:
    global _feed_service
    if _feed_service is None:
        _feed_service = FeedService()
    return _feed_service


def emit_safe(
    title: str,
    *,
    severity: FeedEventSeverity = FeedEventSeverity.info,
    detail: str | None = None,
    category: str = "system",
    metadata: dict[str, Any] | None = None,
    project_dir: Path | None = None,
    on_unstored: Callable[[], None] | None = None,
) -> None:
    """Emit a feed event, swallowing exceptions (non-fatal side effect)."""
    try:
        get_feed_service().emit(
            title,
            severity=severity,
            detail=detail,
            category=category,
            metadata=metadata,
            project_dir=project_dir,
            on_unstored=on_unstored,
        )
    except Exception:  # noqa: BLE001 (feed emission must never break the caller that reports the event)
        log.debug("feed.emit_safe_failed", exc_info=True)
