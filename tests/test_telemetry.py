"""Tests for the telemetry ingestion endpoint and FleetService telemetry merge."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import patch

import pytest
from httpx import ASGITransport, AsyncClient

from sova.config.models import FleetConfig
from sova.db.models import TelemetryEvent
from sova.db.session import get_session
from sova.oversight.fleet import FleetService

# Uses the shared per-worker in-memory DB, emptied before each test
# (see ``tests/conftest.py:reset_db_rows``).
pytestmark = pytest.mark.usefixtures("reset_db_rows")


@pytest.fixture(autouse=True)
def _clear_rate_windows():
    """Clear rate limit state before and after every test to prevent leakage."""
    from sova.dashboard.routers import telemetry as telemetry_mod

    telemetry_mod._rate_windows.clear()
    yield
    telemetry_mod._rate_windows.clear()


@pytest.fixture
def telemetry_token(monkeypatch: pytest.MonkeyPatch) -> str:
    token = "test-secret-token-abc123"
    monkeypatch.setenv("SOVA_TELEMETRY_TOKEN", token)
    return token


def _make_payload(**overrides) -> dict:
    base = {
        "machine_id": "machine-001",
        "run_id": "run-001",
        "project_slug": "my-project",
        "role": "developer",
        "status": "done",
        "cost_usd": 1.5,
        "duration_ms": 30000,
        "run_at": "2026-07-26T10:00:00Z",
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# Auth tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestTelemetryAuth:
    async def test_no_token_configured_returns_503(self, dashboard_app, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("SOVA_TELEMETRY_TOKEN", raising=False)
        app = dashboard_app
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post("/api/telemetry/ingest", json=_make_payload())
        assert resp.status_code == 503

    async def test_missing_auth_header_returns_401(self, dashboard_app, telemetry_token: str) -> None:
        app = dashboard_app
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post("/api/telemetry/ingest", json=_make_payload())
        assert resp.status_code == 401

    async def test_valid_token_accepted(self, dashboard_app, telemetry_token: str) -> None:
        app = dashboard_app
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post(
                "/api/telemetry/ingest",
                json=_make_payload(),
                headers={"Authorization": f"Bearer {telemetry_token}"},
            )
        assert resp.status_code == 201
        assert resp.json()["status"] == "ok"

    @pytest.mark.parametrize("content_type", ["text/plain", None])
    async def test_non_json_content_type_with_valid_token_returns_415(
        self, dashboard_app, telemetry_token: str, content_type: str | None
    ) -> None:
        app = dashboard_app
        headers = {"Authorization": f"Bearer {telemetry_token}"}
        if content_type:
            headers["Content-Type"] = content_type
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post("/api/telemetry/ingest", content=b"{}", headers=headers)
        assert resp.status_code == 415

    async def test_openapi_still_documents_the_request_body(self, dashboard_app) -> None:
        schema = dashboard_app.openapi()["paths"]["/api/telemetry/ingest"]["post"]["requestBody"]
        assert "machine_id" in schema["content"]["application/json"]["schema"]["properties"]

    async def test_invalid_body_with_wrong_token_returns_403(self, dashboard_app, telemetry_token: str) -> None:
        app = dashboard_app
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post("/api/telemetry/ingest", json={}, headers={"Authorization": "Bearer wrong-token"})
        assert resp.status_code == 403

    async def test_invalid_body_with_valid_token_returns_422(self, dashboard_app, telemetry_token: str) -> None:
        app = dashboard_app
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post(
                "/api/telemetry/ingest", json={}, headers={"Authorization": f"Bearer {telemetry_token}"}
            )
        assert resp.status_code == 422


# ---------------------------------------------------------------------------
# Ingestion tests
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Rate limiting tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestTelemetryRateLimit:
    async def test_rate_limit_retry_after_header(
        self, dashboard_app, telemetry_token: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """429 response includes Retry-After header."""
        from sova.dashboard.routers import telemetry as telemetry_mod

        monkeypatch.setattr(telemetry_mod, "_RATE_LIMIT_MAX", 1)

        app = dashboard_app
        headers = {"Authorization": f"Bearer {telemetry_token}"}

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            await client.post("/api/telemetry/ingest", json=_make_payload(run_id="fill"), headers=headers)
            resp = await client.post("/api/telemetry/ingest", json=_make_payload(run_id="over"), headers=headers)

        assert resp.status_code == 429
        assert resp.headers["retry-after"] == "60"


# ---------------------------------------------------------------------------
# FleetService telemetry merge tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestFleetServiceTelemetryMerge:
    async def _insert_telemetry_events(self, events: list[TelemetryEvent]) -> None:
        async with await get_session() as session:
            async with session.begin():
                for ev in events:
                    session.add(ev)

    async def test_remote_events_merged_into_insights(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Telemetry events appear in fleet insights as remote:{machine}:{slug} entries."""
        now = datetime.now(timezone.utc)
        await self._insert_telemetry_events(
            [
                TelemetryEvent(
                    machine_id="m1",
                    run_id="r1",
                    project_slug="proj-x",
                    role="developer",
                    status="done",
                    cost_usd=Decimal("2.0"),
                    duration_ms=10000,
                    run_at=now,
                    step_outcomes={"develop": "done", "push": "done"},
                ),
                TelemetryEvent(
                    machine_id="m1",
                    run_id="r2",
                    project_slug="proj-x",
                    role="developer",
                    status="failed",
                    cost_usd=Decimal("0.5"),
                    duration_ms=5000,
                    run_at=now,
                    step_outcomes={"develop": {"status": "failed"}},
                ),
            ]
        )

        monkeypatch.setattr("sova.oversight.fleet.list_projects", dict)
        svc = FleetService(FleetConfig(cache_ttl_seconds=1))
        result = await svc.get_insights()

        assert result.total_runs == 2
        assert result.total_cost_usd == Decimal("2.5")
        assert result.success_rate == pytest.approx(0.5)

        # Cost by project includes remote entry with machine_id
        assert len(result.cost_by_project) == 1
        assert result.cost_by_project[0].slug == "remote:m1:proj-x"

        # Step stats from step_outcomes
        develop_stat = next((s for s in result.step_failure_stats if s.step_name == "develop"), None)
        assert develop_stat is not None
        assert develop_stat.total_count == 2
        assert develop_stat.failure_count == 1

        push_stat = next((s for s in result.step_failure_stats if s.step_name == "push"), None)
        assert push_stat is not None
        assert push_stat.total_count == 1
        assert push_stat.failure_count == 0

    async def test_null_step_outcomes_skipped(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Events with None step_outcomes don't break iteration."""
        now = datetime.now(timezone.utc)
        await self._insert_telemetry_events(
            [
                TelemetryEvent(
                    machine_id="m1",
                    run_id="r1",
                    project_slug="proj-y",
                    role="developer",
                    status="done",
                    cost_usd=Decimal("1.0"),
                    duration_ms=5000,
                    run_at=now,
                    step_outcomes=None,
                ),
            ]
        )

        monkeypatch.setattr("sova.oversight.fleet.list_projects", dict)
        svc = FleetService(FleetConfig(cache_ttl_seconds=1))
        result = await svc.get_insights()

        assert result.total_runs == 1
        assert result.step_failure_stats == []

    async def test_telemetry_query_exception_falls_back(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """When _query_telemetry_events raises, falls back to empty results."""
        monkeypatch.setattr("sova.oversight.fleet.list_projects", dict)

        async def _broken() -> tuple[list, list]:
            raise Exception("no such table: telemetry_events")

        svc = FleetService(FleetConfig(cache_ttl_seconds=1))
        with patch.object(FleetService, "_query_telemetry_events", side_effect=_broken):
            result = await svc.get_insights()

        assert result.total_runs == 0

    async def test_malformed_step_outcomes_value_skipped(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Non-string, non-dict step_outcomes values are skipped without error."""
        now = datetime.now(timezone.utc)
        await self._insert_telemetry_events(
            [
                TelemetryEvent(
                    machine_id="m1",
                    run_id="r1",
                    project_slug="proj-m",
                    role="developer",
                    status="done",
                    cost_usd=Decimal("1.0"),
                    duration_ms=1000,
                    run_at=now,
                    step_outcomes={"develop": ["list", "value"], "push": 42, "commit": None},
                ),
            ]
        )

        monkeypatch.setattr("sova.oversight.fleet.list_projects", dict)
        svc = FleetService(FleetConfig(cache_ttl_seconds=1))
        result = await svc.get_insights()

        assert result.total_runs == 1
        # Malformed values are skipped; no step stats produced
        assert result.step_failure_stats == []

    async def test_stale_eviction_removes_idle_machines(self) -> None:
        """Stale machine entries with expired windows are evicted."""
        import time

        from sova.dashboard.routers import telemetry as telemetry_mod

        # Simulate >200 machine entries with empty deques
        for i in range(210):
            telemetry_mod._rate_windows[f"stale-{i}"] = deque()

        # Add one active entry
        telemetry_mod._rate_windows["active"] = deque([time.monotonic()])

        # Trigger eviction by calling _check_rate_limit on any machine
        try:
            telemetry_mod._check_rate_limit("trigger")
        except Exception:
            pass

        # Stale entries should be cleaned, active should remain
        assert "active" in telemetry_mod._rate_windows
        assert len(telemetry_mod._rate_windows) < 210


# Need deque for the stale eviction test
from collections import deque  # noqa: E402
