"""Tests for the dashboard briefing page: awareness_service + briefing router."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

from tests.conftest import csrf_request_headers as _csrf_request_headers

# Uses the shared per-worker in-memory DB, emptied before each test
# (see ``tests/conftest.py:reset_db_rows``).
pytestmark = pytest.mark.usefixtures("reset_db_rows")


@pytest.fixture(autouse=True)
def clear_known_items():
    """Forget the ids the last briefing showed, as a server restart would."""
    import sova.dashboard.services.awareness_service as mod

    mod._known_items.clear()
    yield
    mod._known_items.clear()


@pytest.fixture
async def client(dashboard_app):

    app = dashboard_app
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        c.headers.update(_csrf_request_headers(c))
        yield c


def _mock_disabled_config() -> MagicMock:
    cfg = MagicMock()
    cfg.awareness.enabled = False
    cfg.awareness.providers = []
    return cfg


def _mock_enabled_config() -> MagicMock:
    cfg = MagicMock()
    cfg.awareness.enabled = True
    cfg.awareness.providers = ["gmail"]
    return cfg


# --- GET /api/briefing --------------------------------------------------------


@pytest.mark.asyncio
async def test_get_briefing_empty_when_disabled(client: AsyncClient) -> None:
    with patch("sova.dashboard.services.awareness_service.load_config", return_value=_mock_disabled_config()):
        resp = await client.get("/api/briefing")
    assert resp.status_code == 200
    data = resp.json()
    assert data["attention_items"] == []
    assert data["informational_items"] == []
    assert data["schedule"] == []
    assert data["project_pulses"] == []
    assert data["provider_statuses"] == []


@pytest.mark.asyncio
async def test_get_briefing_with_providers(client: AsyncClient) -> None:
    item = SimpleNamespace(
        id="gmail:1",
        provider="gmail",
        category=SimpleNamespace(value="needs_attention"),
        title="Reply to boss",
        body="Please review the attached doc",
        source_url="https://mail.google.com/1",
        timestamp=datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc),
        urgency=2,
        action_hint="Reply",
    )
    pulse = SimpleNamespace(project_slug="sova", open_prs=3, agent_status="idle", last_ci="passing")
    status = SimpleNamespace(name="gmail", ok=True, message="ok", items_fetched=1, fetch_time_ms=120)
    mock_briefing = SimpleNamespace(
        generated_at=datetime(2026, 1, 1, 12, 5, tzinfo=timezone.utc),
        attention_items=[item],
        informational_items=[],
        schedule=[],
        project_pulses=[pulse],
        provider_statuses=[status],
        since=None,
    )
    mock_service = AsyncMock()
    mock_service.generate_briefing = AsyncMock(return_value=mock_briefing)

    with (
        patch("sova.dashboard.services.awareness_service.load_config", return_value=_mock_enabled_config()),
        patch("sova.dashboard.services.awareness_service.create_providers", return_value=[MagicMock()]),
        patch("sova.dashboard.services.awareness_service.BriefingService", return_value=mock_service),
    ):
        resp = await client.get("/api/briefing")

    assert resp.status_code == 200
    data = resp.json()
    assert data["generated_at"] is not None
    assert len(data["attention_items"]) == 1
    assert data["attention_items"][0]["title"] == "Reply to boss"
    assert data["project_pulses"][0]["project_slug"] == "sova"
    assert data["provider_statuses"][0]["name"] == "gmail"


@pytest.mark.asyncio
async def test_get_briefing_error_returns_empty_briefing(client: AsyncClient) -> None:
    """A backend failure (e.g. load_config raising) degrades to an empty briefing.

    Mirrors /feed/briefing: never a 500 for a misconfigured/degraded awareness
    setup, so the page can always render gracefully.
    """
    with patch(
        "sova.dashboard.services.awareness_service.load_config",
        side_effect=RuntimeError("boom"),
    ):
        resp = await client.get("/api/briefing")
    assert resp.status_code == 200
    data = resp.json()
    assert data["attention_items"] == []
    assert data["informational_items"] == []
    assert data["provider_statuses"] == []


@pytest.mark.asyncio
async def test_get_briefing_all_providers_failing(client: AsyncClient) -> None:
    """provider_statuses can report every configured provider as failed (ok=False).

    Locks in the response shape the frontend relies on to render the
    "all providers failed" error banner distinct from a network failure.
    """
    status = SimpleNamespace(name="gmail", ok=False, message="unreachable", items_fetched=0, fetch_time_ms=0)
    mock_briefing = SimpleNamespace(
        generated_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        attention_items=[],
        informational_items=[],
        schedule=[],
        project_pulses=[],
        provider_statuses=[status],
        since=None,
    )
    mock_service = AsyncMock()
    mock_service.generate_briefing = AsyncMock(return_value=mock_briefing)

    with (
        patch("sova.dashboard.services.awareness_service.load_config", return_value=_mock_enabled_config()),
        patch("sova.dashboard.services.awareness_service.create_providers", return_value=[MagicMock()]),
        patch("sova.dashboard.services.awareness_service.BriefingService", return_value=mock_service),
    ):
        resp = await client.get("/api/briefing")

    assert resp.status_code == 200
    data = resp.json()
    assert len(data["provider_statuses"]) == 1
    assert all(not s["ok"] for s in data["provider_statuses"])


@pytest.mark.asyncio
async def test_briefing_status_carries_provider_display_name(client: AsyncClient) -> None:
    """provider_statuses is enriched with the human label, not just the config key."""
    provider = MagicMock()
    provider.name = "gcal"
    provider.display_name = "Google Calendar"
    status = SimpleNamespace(name="gcal", ok=True, message="ok", items_fetched=0, fetch_time_ms=5)
    mock_briefing = SimpleNamespace(
        generated_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        attention_items=[],
        informational_items=[],
        schedule=[],
        project_pulses=[],
        provider_statuses=[status],
        since=None,
    )
    mock_service = AsyncMock()
    mock_service.generate_briefing = AsyncMock(return_value=mock_briefing)

    with (
        patch("sova.dashboard.services.awareness_service.load_config", return_value=_mock_enabled_config()),
        patch("sova.dashboard.services.awareness_service.create_providers", return_value=[provider]),
        patch("sova.dashboard.services.awareness_service.BriefingService", return_value=mock_service),
    ):
        resp = await client.get("/api/briefing")

    assert resp.status_code == 200
    assert resp.json()["provider_statuses"][0]["display_name"] == "Google Calendar"


@pytest.mark.asyncio
async def test_briefing_status_display_name_falls_back_to_key(client: AsyncClient) -> None:
    """An unmapped provider key is echoed as its own display name rather than dropped."""
    status = SimpleNamespace(name="unmapped", ok=False, message="down", items_fetched=0, fetch_time_ms=0)
    mock_briefing = SimpleNamespace(
        generated_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        attention_items=[],
        informational_items=[],
        schedule=[],
        project_pulses=[],
        provider_statuses=[status],
        since=None,
    )
    mock_service = AsyncMock()
    mock_service.generate_briefing = AsyncMock(return_value=mock_briefing)

    with (
        patch("sova.dashboard.services.awareness_service.load_config", return_value=_mock_enabled_config()),
        patch("sova.dashboard.services.awareness_service.create_providers", return_value=[MagicMock()]),
        patch("sova.dashboard.services.awareness_service.BriefingService", return_value=mock_service),
    ):
        resp = await client.get("/api/briefing")

    assert resp.status_code == 200
    assert resp.json()["provider_statuses"][0]["display_name"] == "unmapped"


# --- GET /api/briefing/providers ----------------------------------------------


@pytest.mark.asyncio
async def test_get_providers_empty_when_disabled(client: AsyncClient) -> None:
    with patch("sova.dashboard.services.awareness_service.load_config", return_value=_mock_disabled_config()):
        resp = await client.get("/api/briefing/providers")
    assert resp.status_code == 200
    assert resp.json() == {"providers": []}


@pytest.mark.asyncio
async def test_get_providers_with_health_checks(client: AsyncClient) -> None:
    provider = MagicMock()
    provider.name = "gmail"
    provider.display_name = "Gmail"
    provider.health_check = AsyncMock(return_value=(True, "Gmail: ok"))

    with (
        patch("sova.dashboard.services.awareness_service.load_config", return_value=_mock_enabled_config()),
        patch("sova.dashboard.services.awareness_service.create_providers", return_value=[provider]),
    ):
        resp = await client.get("/api/briefing/providers")

    assert resp.status_code == 200
    data = resp.json()
    assert data["providers"] == [{"name": "gmail", "display_name": "Gmail", "ok": True, "message": "Gmail: ok"}]


@pytest.mark.asyncio
async def test_get_providers_handles_failing_health_check(client: AsyncClient) -> None:
    provider = MagicMock()
    provider.name = "gmail"
    provider.display_name = "Gmail"
    provider.health_check = AsyncMock(side_effect=ConnectionError("unreachable"))

    with (
        patch("sova.dashboard.services.awareness_service.load_config", return_value=_mock_enabled_config()),
        patch("sova.dashboard.services.awareness_service.create_providers", return_value=[provider]),
    ):
        resp = await client.get("/api/briefing/providers")

    assert resp.status_code == 200
    data = resp.json()
    assert data["providers"][0]["ok"] is False
    assert "unreachable" in data["providers"][0]["message"]


# --- POST /api/briefing/{item_id}/dismiss -------------------------------------


@pytest.mark.asyncio
async def test_dismiss_item(client: AsyncClient) -> None:
    resp = await client.post("/api/briefing/gmail:1/dismiss")
    assert resp.status_code == 200
    assert resp.json() == {"dismissed": True}


@pytest.mark.asyncio
async def test_dismissed_item_excluded_from_briefing(client: AsyncClient) -> None:
    item = SimpleNamespace(
        id="gmail:1",
        provider="gmail",
        category=SimpleNamespace(value="needs_attention"),
        title="Reply to boss",
        body="",
        source_url="",
        timestamp=None,
        urgency=1,
        action_hint="",
    )
    status = SimpleNamespace(name="gmail", ok=True, message="ok", items_fetched=1, fetch_time_ms=1)
    mock_briefing = SimpleNamespace(
        generated_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        attention_items=[item],
        informational_items=[],
        schedule=[],
        project_pulses=[],
        provider_statuses=[status],
        since=None,
    )
    mock_service = AsyncMock()
    mock_service.generate_briefing = AsyncMock(return_value=mock_briefing)

    await client.post("/api/briefing/gmail:1/dismiss")

    with (
        patch("sova.dashboard.services.awareness_service.load_config", return_value=_mock_enabled_config()),
        patch("sova.dashboard.services.awareness_service.create_providers", return_value=[MagicMock()]),
        patch("sova.dashboard.services.awareness_service.BriefingService", return_value=mock_service),
    ):
        resp = await client.get("/api/briefing")

    assert resp.status_code == 200
    assert resp.json()["attention_items"] == []


def _item(item_id: str, provider: str = "gmail") -> SimpleNamespace:
    return SimpleNamespace(
        id=item_id,
        provider=provider,
        category=SimpleNamespace(value="needs_attention"),
        title=f"Item {item_id}",
        body="",
        source_url="",
        timestamp=None,
        urgency=1,
        action_hint="",
    )


async def _attention_ids(client: AsyncClient, *items: SimpleNamespace, config: MagicMock | None = None) -> list[str]:
    """GET /api/briefing with *items* as the attention bucket and return the ids the page shows."""
    briefing = SimpleNamespace(
        generated_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        attention_items=list(items),
        informational_items=[],
        schedule=[],
        project_pulses=[],
        provider_statuses=[],
        since=None,
    )
    service = AsyncMock()
    service.generate_briefing = AsyncMock(return_value=briefing)
    with (
        patch(
            "sova.dashboard.services.awareness_service.load_config",
            return_value=config or _mock_enabled_config(),
        ),
        patch("sova.dashboard.services.awareness_service.create_providers", return_value=[MagicMock()]),
        patch("sova.dashboard.services.awareness_service.BriefingService", return_value=service),
    ):
        resp = await client.get("/api/briefing")
    assert resp.status_code == 200
    return [i["id"] for i in resp.json()["attention_items"]]


async def _rows() -> list:
    from sqlalchemy import select

    from sova.db.models import DismissedItem
    from sova.db.session import get_session

    async with await get_session() as session:
        return list((await session.execute(select(DismissedItem).order_by(DismissedItem.item_id))).scalars())


async def _seed(item_id: str, *, expires_in: timedelta, provider: str = "gmail") -> None:
    from sova.db.models import DismissedItem
    from sova.db.session import get_session

    now = datetime.now(timezone.utc)
    async with await get_session() as session:
        session.add(
            DismissedItem(
                item_id=item_id, provider=provider, dismissed_at=now - timedelta(days=8), expires_at=now + expires_in
            )
        )
        await session.commit()


def _days(row) -> float:
    """The row's lifetime in days (SQLite hands timestamps back naive, so compare them naive)."""
    span = row.expires_at.replace(tzinfo=None) - row.dismissed_at.replace(tzinfo=None)
    return span.total_seconds() / 86400


@pytest.mark.asyncio
async def test_dismiss_persists_a_row_that_expires_after_seven_days(client: AsyncClient) -> None:
    resp = await client.post("/api/briefing/gmail:1/dismiss")

    assert resp.json() == {"dismissed": True}
    rows = await _rows()
    assert [(r.item_id, r.provider) for r in rows] == [("gmail:1", "gmail")]
    assert _days(rows[0]) == pytest.approx(7)


@pytest.mark.asyncio
async def test_dismissed_item_stays_hidden_after_a_restart(client: AsyncClient) -> None:
    import sova.dashboard.services.awareness_service as mod

    assert await _attention_ids(client, _item("gmail:1"), _item("gmail:2")) == ["gmail:1", "gmail:2"]
    await client.post("/api/briefing/gmail:1/dismiss")
    mod._known_items.clear()  # nothing the process remembered survives a restart

    assert await _attention_ids(client, _item("gmail:1"), _item("gmail:2")) == ["gmail:2"]


def test_in_memory_dismiss_store_is_gone() -> None:
    import sova.dashboard.services.awareness_service as mod

    assert not hasattr(mod, "_dismissed")


@pytest.mark.asyncio
async def test_an_item_shows_again_once_its_dismissal_expired(client: AsyncClient) -> None:
    await _seed("gmail:1", expires_in=timedelta(seconds=-1))
    await _seed("gmail:2", expires_in=timedelta(hours=1))

    assert await _attention_ids(client, _item("gmail:1"), _item("gmail:2")) == ["gmail:1"]


@pytest.mark.asyncio
async def test_a_dismiss_deletes_expired_rows(client: AsyncClient) -> None:
    await _seed("gmail:old", expires_in=timedelta(seconds=-1))
    await _seed("gmail:live", expires_in=timedelta(hours=1))

    await client.post("/api/briefing/gmail:1/dismiss")

    assert [r.item_id for r in await _rows()] == ["gmail:1", "gmail:live"]


@pytest.mark.asyncio
async def test_dismissing_again_refreshes_the_one_row(client: AsyncClient) -> None:
    await _seed("gmail:1", expires_in=timedelta(hours=1))

    await client.post("/api/briefing/gmail:1/dismiss")

    rows = await _rows()
    assert len(rows) == 1
    assert _days(rows[0]) == pytest.approx(7)


@pytest.mark.asyncio
async def test_dismiss_uses_the_configured_expiry(client: AsyncClient) -> None:
    cfg = _mock_enabled_config()
    cfg.awareness.dismiss_expiry_days = 2
    with patch("sova.dashboard.services.awareness_service.load_config", return_value=cfg):
        await client.post("/api/briefing/gmail:1/dismiss")

    assert _days((await _rows())[0]) == pytest.approx(2)


@pytest.mark.asyncio
async def test_dismiss_records_the_provider_the_briefing_showed(client: AsyncClient) -> None:
    await _attention_ids(client, _item("pr:sova:12", provider="pr_status"))

    await client.post("/api/briefing/pr:sova:12/dismiss")
    await client.post("/api/briefing/reminder:abc/dismiss")

    assert [(r.item_id, r.provider) for r in await _rows()] == [
        ("pr:sova:12", "pr_status"),
        ("reminder:abc", "reminder"),
    ]


@pytest.mark.asyncio
async def test_unreadable_dismissals_still_serve_the_briefing(client: AsyncClient) -> None:
    from sqlalchemy.exc import OperationalError

    import sova.dashboard.services.awareness_service as mod

    await _seed("gmail:1", expires_in=timedelta(hours=1))
    with patch(
        "sova.dashboard.services.awareness_service.get_session",
        side_effect=OperationalError("SELECT", {}, Exception("database is locked")),
    ):
        ids = await _attention_ids(client, _item("gmail:1"))
        unreadable = await mod._active_dismissals(None)

    assert ids == ["gmail:1"]
    # Distinct from "nothing dismissed" (an empty set), so the failure cannot pass for a real answer.
    assert unreadable is None
    assert await mod._active_dismissals(None) == {"gmail:1"}


@pytest.mark.asyncio
async def test_a_failed_dismiss_write_is_a_503_not_success(client: AsyncClient) -> None:
    from sqlalchemy.exc import OperationalError

    with patch(
        "sova.dashboard.services.awareness_service.get_session",
        side_effect=OperationalError("INSERT", {}, Exception("database is locked")),
    ):
        resp = await client.post("/api/briefing/gmail:1/dismiss")

    assert resp.status_code == 503
    assert resp.json() == {"detail": "Failed to save the dismissal"}


@pytest.mark.asyncio
async def test_an_unresolved_project_is_a_503_not_an_unlogged_500(client: AsyncClient) -> None:
    from sova.db.session import ProjectNotResolvedError

    with patch(
        "sova.dashboard.services.awareness_service.get_session",
        side_effect=ProjectNotResolvedError("no project"),
    ):
        resp = await client.post("/api/briefing/gmail:1/dismiss")

    assert resp.status_code == 503


@pytest.mark.asyncio
async def test_a_config_load_failure_falls_back_to_the_default_expiry(client: AsyncClient) -> None:
    from sova.config.models import AwarenessConfig

    with patch("sova.dashboard.services.awareness_service.load_config", side_effect=ValueError("bad stored value")):
        resp = await client.post("/api/briefing/gmail:1/dismiss")

    assert resp.status_code == 200
    rows = await _rows()
    assert _days(rows[0]) == pytest.approx(AwarenessConfig().dismiss_expiry_days)


@pytest.mark.asyncio
async def test_an_overlong_item_id_is_rejected(client: AsyncClient) -> None:
    resp = await client.post(f"/api/briefing/gmail:{'x' * 1200}/dismiss")

    assert resp.status_code == 422
    assert await _rows() == []


@pytest.mark.asyncio
async def test_a_long_calendar_event_id_can_be_dismissed(client: AsyncClient) -> None:
    item_id = f"gcal:{'a' * 1024}"

    resp = await client.post(f"/api/briefing/{item_id}/dismiss")

    assert resp.status_code == 200
    assert [r.item_id for r in await _rows()] == [item_id]


@pytest.mark.asyncio
async def test_a_losing_concurrent_insert_is_retried_as_an_update(client: AsyncClient) -> None:
    from sqlalchemy.exc import IntegrityError

    from sova.dashboard.services import awareness_service as mod
    from sova.db.session import get_session as real_get_session

    calls = 0

    async def losing_first(*args, **kwargs):
        nonlocal calls
        calls += 1
        session = await real_get_session(*args, **kwargs)
        if calls == 1:
            # The other tab commits its row between this request's read and its insert.
            await _seed("gmail:1", expires_in=timedelta(days=1))

            async def failing_commit() -> None:
                await session.rollback()
                raise IntegrityError("INSERT", {}, Exception("UNIQUE constraint failed"))

            session.commit = failing_commit  # type: ignore[method-assign]
        return session

    with patch.object(mod, "get_session", side_effect=losing_first):
        resp = await client.post("/api/briefing/gmail:1/dismiss")

    assert resp.status_code == 200
    rows = await _rows()
    assert len(rows) == 1
    assert _days(rows[0]) == pytest.approx(7)


@pytest.mark.asyncio
async def test_a_cancelled_dismiss_still_commits() -> None:
    from sova.dashboard.services import awareness_service as mod

    task = asyncio.ensure_future(mod.dismiss_item(None, "gmail:1"))
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    rows = await _rows()
    for _ in range(100):  # the shielded write finishes on its own; poll rather than guess a sleep
        if rows:
            break
        await asyncio.sleep(0.05)
        rows = await _rows()

    assert [r.item_id for r in rows] == ["gmail:1"]


# --- Page route ----------------------------------------------------------------


@pytest.mark.asyncio
async def test_briefing_page_renders(client: AsyncClient) -> None:
    resp = await client.get("/briefing")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]


# --- Nav item visibility (gated on awareness.enabled) ---------------------------


@pytest.mark.asyncio
async def test_nav_hides_briefing_link_when_awareness_disabled(client: AsyncClient) -> None:
    # The page's connection check reads setup_service's binding; one config for both, as one source patch gave.
    cfg = _mock_disabled_config()
    with (
        patch("sova.dashboard.services.awareness_service.load_config", return_value=cfg),
        patch("sova.dashboard.services.setup_service.load_config", return_value=cfg),
    ):
        resp = await client.get("/work")
    assert resp.status_code == 200
    assert 'href="/briefing"' not in resp.text


@pytest.mark.asyncio
async def test_nav_shows_briefing_link_when_awareness_enabled(client: AsyncClient) -> None:
    # The page's connection check reads setup_service's binding; one config for both, as one source patch gave.
    cfg = _mock_enabled_config()
    with (
        patch("sova.dashboard.services.awareness_service.load_config", return_value=cfg),
        patch("sova.dashboard.services.setup_service.load_config", return_value=cfg),
    ):
        resp = await client.get("/work")
    assert resp.status_code == 200
    assert 'href="/briefing"' in resp.text


@pytest.mark.asyncio
async def test_briefing_is_first_entry_of_the_more_group(client: AsyncClient) -> None:
    # The page's connection check reads setup_service's binding; one config for both, as one source patch gave.
    cfg = _mock_enabled_config()
    with (
        patch("sova.dashboard.services.awareness_service.load_config", return_value=cfg),
        patch("sova.dashboard.services.setup_service.load_config", return_value=cfg),
    ):
        resp = await client.get("/work")
    group = resp.text[resp.text.index('id="sidebar-more-group"') :]
    assert group.index('href="/briefing"') < group.index('href="/roles"')
