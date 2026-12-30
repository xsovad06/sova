"""Tests for sova.work.feed and feed router."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import AsyncIterator
from contextlib import closing
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine
from structlog.testing import capture_logs

from sova.db.models import FeedEventRecord
from sova.work.feed import (
    FeedEvent,
    FeedEventSeverity,
    FeedService,
    emit_safe,
)

# Unit tests for FeedService


class TestFeedService:
    def test_history_since_id(self) -> None:
        svc = FeedService()
        svc.emit("One")
        e2 = svc.emit("Two")
        svc.emit("Three")
        events, _ = svc.history(since_id=e2.id)
        assert len(events) == 1
        assert events[0].title == "Three"

    def test_slow_consumer_drops_events(self) -> None:
        svc = FeedService()
        _sub_id, queue = svc.subscribe()
        # Fill the queue to capacity (100)
        for i in range(110):
            svc.emit(f"Event {i}")
        assert queue.qsize() == 100  # capped at _QUEUE_MAX

    def test_to_sse_format(self) -> None:
        svc = FeedService()
        event = svc.emit("Test")
        sse = svc.to_sse(event)
        assert sse.startswith(f"id: {event.id}\n")
        assert "event: feed\n" in sse
        assert "data: " in sse
        data_line = [line for line in sse.split("\n") if line.startswith("data: ")][0]
        parsed = json.loads(data_line[6:])
        assert parsed["title"] == "Test"

    def test_event_to_dict(self) -> None:
        svc = FeedService()
        event = svc.emit("Test", category="agent", metadata={"x": 1})
        d = event.to_dict()
        assert d["id"] == event.id
        assert d["severity"] == "info"
        assert d["title"] == "Test"
        assert d["category"] == "agent"
        assert d["metadata"] == {"x": 1}
        assert isinstance(d["timestamp"], float)


# Integration tests for feed router


# Uses the shared per-worker in-memory DB, emptied before each test
# (see ``tests/conftest.py:reset_db_rows``).
pytestmark = pytest.mark.usefixtures("reset_db_rows")


@pytest.fixture
async def feed_service():
    """Provide a fresh FeedService for each test."""
    import sova.work.feed as mod

    svc = FeedService()
    mod._feed_service = svc
    yield svc
    # Drain any background persistence tasks a test scheduled via emit()
    # but never awaited (e.g. tests that only assert on the in-memory
    # buffer/SSE path) before ``mod._feed_service`` is reset below, so
    # ``reset_db_rows``'s own teardown drain (which looks the service up
    # again) does not miss them.
    await svc.drain_persist()
    mod._feed_service = None


@pytest.fixture
async def client(feed_service, dashboard_app):

    app = dashboard_app
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


class TestEmitSafe:
    def test_emit_safe_swallows_exception(self) -> None:
        """emit_safe should not raise even when get_feed_service().emit raises."""
        with patch("sova.work.feed.get_feed_service", side_effect=RuntimeError("boom")):
            with capture_logs() as logs:
                emit_safe("will fail")

        assert [e["event"] for e in logs if e["log_level"] == "debug"] == ["feed.emit_safe_failed"]


@pytest.mark.asyncio
async def test_feed_stream_returns_sse_content_type(feed_service: FeedService) -> None:
    """SSE stream endpoint returns event-stream content type."""
    # Call the endpoint function directly to avoid httpx stream hang
    from unittest.mock import AsyncMock

    from sova.dashboard.routers.feed import feed_stream

    mock_request = AsyncMock()
    mock_request.is_disconnected = AsyncMock(return_value=True)

    response = await feed_stream(mock_request)
    assert response.media_type == "text/event-stream"
    assert response.headers.get("Cache-Control") == "no-cache"
    assert response.headers.get("X-Accel-Buffering") == "no"


# DB persistence + pagination


class TestFeedPersistence:
    @pytest.mark.asyncio
    async def test_init_counter_seeds_from_db_max(self, feed_service: FeedService) -> None:
        from sova.db.models import FeedEventRecord
        from sova.db.session import get_session

        # Persist a row with a high id, as if from a previous process.
        async with await get_session() as session:
            session.add(FeedEventRecord(id=500, severity="info", title="old", category="system"))
            await session.commit()

        await feed_service.init_counter()
        # The next emitted event must not collide with the persisted id.
        event = feed_service.emit("after restart")
        assert event.id > 500
        await feed_service.drain_persist()
        events, _ = await feed_service.history_page(limit=50)
        # Both the seeded row and the new event are present, ordered by id.
        titles = [e["title"] for e in events]
        assert titles == ["old", "after restart"]

    @pytest.mark.asyncio
    async def test_prune_old_events(self, feed_service: FeedService) -> None:
        from datetime import datetime, timedelta, timezone

        from sova.db.models import FeedEventRecord
        from sova.db.session import get_session

        # Insert one old and one recent event directly.
        async with await get_session() as session:
            session.add(
                FeedEventRecord(
                    severity="info",
                    title="old",
                    category="system",
                    created_at=datetime.now(timezone.utc) - timedelta(days=40),
                )
            )
            session.add(
                FeedEventRecord(
                    severity="info",
                    title="fresh",
                    category="system",
                    created_at=datetime.now(timezone.utc),
                )
            )
            await session.commit()

        deleted = await feed_service.prune_old_events(retention_days=30)
        assert deleted == 1
        events, _ = await feed_service.history_page(limit=50)
        assert [e["title"] for e in events] == ["fresh"]


class _FeedDatabases:
    """One real SQLite file per project, and other processes that take an id between a read and its insert."""

    def __init__(self) -> None:
        self._sessions: dict[Path, async_sessionmaker] = {}
        self._engines: list[AsyncEngine] = []
        self.races = 0

    async def add(self, project_dir: Path, *stored_ids: int) -> None:
        project_dir.mkdir(parents=True, exist_ok=True)
        engine = create_async_engine(f"sqlite+aiosqlite:///{project_dir / 'feed.db'}")
        async with engine.begin() as conn:
            await conn.run_sync(FeedEventRecord.metadata.create_all, tables=[FeedEventRecord.__table__])
        self._engines.append(engine)
        self._sessions[project_dir] = async_sessionmaker(engine, class_=self._racing_session(project_dir))
        for stored_id in stored_ids:
            self.insert(project_dir, stored_id)

    def _racing_session(self, project_dir: Path) -> type[AsyncSession]:
        databases = self

        class RacingSession(AsyncSession):
            async def scalar(self, statement: Any, *args: Any, **kwargs: Any) -> Any:
                value = await super().scalar(statement, *args, **kwargs)
                if "max(" in str(statement) and databases.races:
                    databases.races -= 1
                    databases.insert(project_dir, (value or 0) + 1)
                return value

        return RacingSession

    def insert(self, project_dir: Path, event_id: int) -> None:
        with closing(sqlite3.connect(project_dir / "feed.db")) as conn, conn:
            conn.execute(
                "INSERT INTO feed_events (id, severity, title, category, created_at) "
                "VALUES (?, 'info', 'other process', 'system', '2026-12-01')",
                (event_id,),
            )

    def rows(self, project_dir: Path) -> list[tuple[int, str]]:
        with closing(sqlite3.connect(project_dir / "feed.db")) as conn:
            return conn.execute("SELECT id, title FROM feed_events ORDER BY id").fetchall()

    async def get_session(self, project_dir: Path | None = None) -> AsyncSession:
        assert project_dir is not None
        return self._sessions[project_dir]()

    async def dispose(self) -> None:
        for engine in self._engines:
            await engine.dispose()


async def _emit(svc: FeedService, title: str, project_dir: Path) -> FeedEvent:
    with patch("sova.config.context.get_project_dir", return_value=project_dir):
        event = svc.emit(title)
    await svc.drain_persist()
    return event


class TestFeedIdsAcrossProcesses:
    """A server and each ``sova run`` keep their own id counter but write one table (#1748)."""

    @pytest.fixture
    async def databases(self, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[_FeedDatabases]:
        databases = _FeedDatabases()
        monkeypatch.setattr("sova.work.feed.get_session", databases.get_session)
        yield databases
        await databases.dispose()

    async def test_an_id_taken_between_the_read_and_the_write_is_retried(
        self, databases: _FeedDatabases, tmp_path: Path
    ) -> None:
        await databases.add(tmp_path)
        databases.races = 2
        svc = FeedService()
        _sub_id, queue = svc.subscribe()

        event = await _emit(svc, "mine", tmp_path)

        assert databases.rows(tmp_path)[-1] == (3, "mine")
        assert event.id == 3
        assert queue.get_nowait().to_dict()["id"] == 3, "a subscriber sees the id the event was stored with"
        assert (await _emit(svc, "next", tmp_path)).id == 4

    async def test_an_event_that_never_finds_a_free_id_is_logged_and_still_shown_live(
        self, databases: _FeedDatabases, tmp_path: Path
    ) -> None:
        await databases.add(tmp_path)
        databases.races = 1000
        svc = FeedService()

        with capture_logs() as logs:
            await _emit(svc, "unlucky", tmp_path)

        assert [e["log_level"] for e in logs if e["event"] == "feed.persist_failed"] == ["warning"]
        assert "unlucky" not in [title for _id, title in databases.rows(tmp_path)]
        [live] = svc.history()[0]
        assert live.title == "unlucky"
        assert live.id not in [stored_id for stored_id, _title in databases.rows(tmp_path)], "the client drops a repeat"

    async def test_a_stalled_write_does_not_hold_the_event_back(
        self, databases: _FeedDatabases, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        await databases.add(tmp_path)
        monkeypatch.setattr("sova.work.feed._PUBLISH_WAIT_S", 0.01)
        svc = FeedService()
        release = asyncio.Event()
        store = svc._store

        async def stalled(*args: object) -> None:
            await release.wait()
            await store(*args)

        monkeypatch.setattr(svc, "_store", stalled)
        _, queue = svc.subscribe()
        with patch("sova.config.context.get_project_dir", return_value=tmp_path):
            first, second = svc.emit("first"), svc.emit("second")

        async with asyncio.timeout(5):
            live = [(await queue.get()).id, (await queue.get()).id]
        assert databases.rows(tmp_path) == []
        release.set()
        await svc.drain_persist()

        assert live == [first.id, second.id] == [1, 2]
        assert databases.rows(tmp_path) == [(1, "first"), (2, "second")], "the row keeps the id subscribers saw"
        assert queue.empty(), "published once"

    async def test_a_drain_that_times_out_leaves_no_write_running(
        self, databases: _FeedDatabases, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Server shutdown drains with a bound, then disposes the engines: the write must be over by then."""
        await databases.add(tmp_path)
        committing = asyncio.Event()

        async def stalled(_session: AsyncSession) -> None:
            committing.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(AsyncSession, "commit", stalled)
        svc = FeedService()
        before = asyncio.all_tasks()
        with patch("sova.config.context.get_project_dir", return_value=tmp_path):
            svc.emit("cut off")
        await committing.wait()

        drain = asyncio.wait_for(svc.drain_persist(), timeout=0.01)
        with pytest.raises(TimeoutError):
            await drain

        assert asyncio.all_tasks() - before == set()

    async def test_a_failure_that_is_no_id_collision_is_not_retried(
        self, databases: _FeedDatabases, tmp_path: Path
    ) -> None:
        await databases.add(tmp_path)
        with closing(sqlite3.connect(tmp_path / "feed.db")) as conn, conn:
            conn.execute("CREATE UNIQUE INDEX one_title ON feed_events (category)")
        databases.insert(tmp_path, 1)
        svc = FeedService()

        with capture_logs() as logs:
            await _emit(svc, "same category", tmp_path)

        assert [e["event"] for e in logs if e["event"] in ("feed.persist_failed", "feed.id_taken")] == [
            "feed.persist_failed"
        ]


@pytest.mark.asyncio
async def test_feed_history_before_id_endpoint(client: AsyncClient, feed_service: FeedService) -> None:
    for i in range(4):
        feed_service.emit(f"Event {i}")
        await feed_service.drain_persist()
    resp = await client.get("/api/feed/history?before_id=1000&limit=2")
    assert resp.status_code == 200
    data = resp.json()
    assert "has_more" in data
    assert data["has_more"] is True
    assert [e["title"] for e in data["events"]] == ["Event 2", "Event 3"]


@pytest.mark.asyncio
async def test_feed_briefing_empty_when_disabled(client: AsyncClient) -> None:
    """Briefing endpoint returns an empty briefing (200) when awareness is off."""
    resp = await client.get("/api/feed/briefing")
    assert resp.status_code == 200
    data = resp.json()
    assert data["attention_items"] == []
    assert data["informational_items"] == []
    assert data["schedule"] == []


@pytest.mark.asyncio
async def test_feed_history_gap_multi_page_backfill(client: AsyncClient, feed_service: FeedService) -> None:
    """Gap-fill paginates through multiple DB pages to recover all events."""
    import sova.work.feed as mod

    old_size = mod._BUFFER_SIZE
    mod._BUFFER_SIZE = 2
    feed_service._buffer = __import__("collections").deque(maxlen=2)

    for i in range(8):
        feed_service.emit(f"Event {i}")
        await feed_service.drain_persist()

    first_event_id = 1
    resp = await client.get(f"/api/feed/history?since_id={first_event_id}&limit=2")
    assert resp.status_code == 200
    data = resp.json()
    assert data.get("gap_detected") is True
    titles = [e["title"] for e in data["events"]]
    assert len(titles) >= 4

    mod._BUFFER_SIZE = old_size


@pytest.mark.asyncio
async def test_feed_drain_persist(feed_service: FeedService) -> None:
    """drain_persist awaits all in-flight persistence tasks."""
    feed_service.emit("Drain test")
    await feed_service.drain_persist()
    events, _ = await feed_service.history_page(limit=50)
    assert len(events) == 1
    assert events[0]["title"] == "Drain test"


@pytest.mark.asyncio
async def test_feed_briefing_exception_returns_empty(client: AsyncClient) -> None:
    """Briefing endpoint catches exceptions and returns empty briefing."""
    with patch("sova.dashboard.services.awareness_service.load_config", side_effect=RuntimeError("boom")):
        resp = await client.get("/api/feed/briefing")
        assert resp.status_code == 200
        data = resp.json()
        assert data["generated_at"] is None
        assert data["attention_items"] == []


@pytest.mark.asyncio
async def test_feed_briefing_with_providers(client: AsyncClient) -> None:
    """Briefing endpoint returns serialized briefing when awareness is configured."""
    from datetime import datetime, timezone
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, MagicMock

    mock_cfg = MagicMock()
    mock_cfg.awareness.enabled = True
    mock_cfg.awareness.providers = ["github"]

    mock_item = SimpleNamespace(
        id="item-1",
        provider="github",
        category=SimpleNamespace(value="pr"),
        title="Review needed",
        body="PR #1 needs review",
        source_url="https://github.com/pr/1",
        timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
        urgency=5,
        action_hint="Review",
    )
    mock_status = SimpleNamespace(name="github", ok=True, message="OK", items_fetched=1, fetch_time_ms=10)
    mock_briefing = SimpleNamespace(
        generated_at=datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc),
        attention_items=[mock_item],
        informational_items=[],
        schedule=[],
        project_pulses=[],
        provider_statuses=[mock_status],
        since=None,
    )

    mock_service = AsyncMock()
    mock_service.generate_briefing = AsyncMock(return_value=mock_briefing)

    with (
        patch("sova.dashboard.services.awareness_service.load_config", return_value=mock_cfg),
        patch("sova.dashboard.services.awareness_service.create_providers", return_value=[MagicMock()]),
        patch("sova.dashboard.services.awareness_service.BriefingService", return_value=mock_service),
    ):
        resp = await client.get("/api/feed/briefing")
        assert resp.status_code == 200
        data = resp.json()
        assert data["generated_at"] is not None
        assert len(data["attention_items"]) == 1
        assert data["attention_items"][0]["title"] == "Review needed"
        assert data["provider_statuses"][0]["name"] == "github"


def test_serialize_item_and_briefing() -> None:
    """Cover the briefing serialization helpers."""
    from datetime import datetime, timezone
    from types import SimpleNamespace

    from sova.dashboard.services.awareness_service import serialize_briefing, serialize_item

    item = SimpleNamespace(
        id="item-1",
        provider="github",
        category=SimpleNamespace(value="pr"),
        title="New PR",
        body="Details here",
        source_url="https://github.com/pr/1",
        timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
        urgency=3,
        action_hint="Review it",
    )
    serialized = serialize_item(item)
    assert serialized["id"] == "item-1"
    assert serialized["provider"] == "github"
    assert serialized["category"] == "pr"
    assert serialized["timestamp"] == "2026-01-01T00:00:00+00:00"
    assert serialized["urgency"] == 3
    assert serialized["source_url"] == "https://github.com/pr/1"

    status = SimpleNamespace(name="github", ok=True, message="OK", items_fetched=5, fetch_time_ms=10)
    briefing = SimpleNamespace(
        generated_at=datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc),
        attention_items=[item],
        informational_items=[],
        schedule=[],
        project_pulses=[],
        provider_statuses=[status],
        since=None,
    )
    result = serialize_briefing(briefing)
    assert result["generated_at"] == "2026-01-01T12:00:00+00:00"
    assert len(result["attention_items"]) == 1
    assert result["provider_statuses"][0]["name"] == "github"
    assert result["provider_statuses"][0]["items_fetched"] == 5

    none_ts_item = SimpleNamespace(
        id="x",
        provider="p",
        category="raw_string",
        title="T",
        body="B",
        source_url=None,
        timestamp=None,
        urgency=0,
        action_hint=None,
    )
    s2 = serialize_item(none_ts_item)
    assert s2["timestamp"] is None
    assert s2["category"] == "raw_string"

    none_briefing = SimpleNamespace(
        generated_at=None,
        attention_items=[],
        informational_items=[],
        schedule=[],
        project_pulses=[],
        provider_statuses=[],
        since=None,
    )
    r2 = serialize_briefing(none_briefing)
    assert r2["generated_at"] is None


def test_serialize_item_with_occurrence_count() -> None:
    """serialize_item includes occurrence_count when non-zero."""
    from datetime import datetime, timezone
    from types import SimpleNamespace

    from sova.dashboard.services.awareness_service import serialize_item

    item = SimpleNamespace(
        id="gcal:standup",
        provider="gcal",
        category=SimpleNamespace(value="informational"),
        title="Daily Standup",
        body="",
        source_url="",
        timestamp=datetime(2026, 9, 1, tzinfo=timezone.utc),
        urgency=0,
        action_hint="Upcoming meeting",
        occurrence_count=3,
        metadata={"recurring_event_id": "base123"},
    )
    result = serialize_item(item)
    assert result["occurrence_count"] == 3
    assert result["recurring_event_id"] == "base123"
    assert "is_recurring_exception" not in result


def test_serialize_item_with_recurring_exception() -> None:
    """serialize_item includes is_recurring_exception when set in metadata."""
    from datetime import datetime, timezone
    from types import SimpleNamespace

    from sova.dashboard.services.awareness_service import serialize_item

    item = SimpleNamespace(
        id="gcal:standup-exc",
        provider="gcal",
        category=SimpleNamespace(value="needs_attention"),
        title="Daily Standup",
        body="",
        source_url="",
        timestamp=datetime(2026, 9, 1, tzinfo=timezone.utc),
        urgency=2,
        action_hint="Attendees changed",
        occurrence_count=0,
        metadata={"is_recurring_exception": True, "recurring_event_id": "base123"},
    )
    result = serialize_item(item)
    assert result["is_recurring_exception"] is True
    assert result["recurring_event_id"] == "base123"
    assert "occurrence_count" not in result


class TestEmitFinalizeEvent:
    def test_emit_finalize_event_failure(self) -> None:
        import sova.work.feed as mod
        from sova.runs.db import _emit_finalize_event
        from sova.runs.pool import AgentState

        svc = FeedService()
        mod._feed_service = svc

        agent = AgentState.__new__(AgentState)
        agent.issue = None
        agent.role = None
        agent.project_dir = Path.cwd()
        agent.last_result_cost = None

        _emit_finalize_event(2, status="failed", exit_code=1, agent=agent, cost=Decimal("0"))
        events, _ = svc.history()
        assert len(events) == 1
        assert events[0].severity == FeedEventSeverity.error
        assert "Agent" in events[0].title
        assert events[0].detail == "Exit code: 1"

        mod._feed_service = None
