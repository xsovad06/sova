"""Tests for sova.dashboard.routers.fleet_insights: fleet analytics page and API."""

from __future__ import annotations

from decimal import Decimal
from unittest.mock import AsyncMock

import pytest
from httpx import ASGITransport, AsyncClient

from sova.dashboard.routers.fleet_insights import _get_fleet_service
from sova.oversight.fleet import (
    FailureCluster,
    FleetInsights,
    ProjectCostStat,
    StepFailureStat,
)

# Uses the shared per-worker in-memory DB, emptied before each test
# (see ``tests/conftest.py:reset_db_rows``).
pytestmark = pytest.mark.usefixtures("reset_db_rows")


def _make_insights(
    *,
    total_runs: int = 100,
    success_rate: float = 0.85,
    retry_success_rate: float = 0.6,
    total_cost: Decimal = Decimal("12.50"),
    scanned: list[str] | None = None,
    skipped: list[str] | None = None,
    steps: list[StepFailureStat] | None = None,
    clusters: list[FailureCluster] | None = None,
    costs: list[ProjectCostStat] | None = None,
) -> FleetInsights:
    return FleetInsights(
        generated_at=1700000000.0,
        projects_scanned=["alpha", "beta"] if scanned is None else scanned,
        projects_skipped=skipped if skipped is not None else [],
        total_runs=total_runs,
        total_cost_usd=total_cost,
        success_rate=success_rate,
        retry_success_rate=retry_success_rate,
        step_failure_stats=steps or [],
        failure_clusters=clusters or [],
        cost_by_project=costs or [],
    )


def _mock_service(insights: FleetInsights) -> object:
    """Create a mock FleetService returning the given insights."""
    svc = AsyncMock()
    svc.get_insights = AsyncMock(return_value=insights)
    return svc


@pytest.fixture
async def client(dashboard_app):

    app = dashboard_app
    transport = ASGITransport(app=app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


@pytest.fixture
def override_fleet(client: AsyncClient) -> object:
    """Return a helper that sets the FleetService dependency override on the app."""
    # Extract the app from the transport
    app = client._transport.app  # type: ignore[union-attr]

    def _set(insights: FleetInsights) -> AsyncMock:
        mock_svc = _mock_service(insights)
        app.dependency_overrides[_get_fleet_service] = lambda: mock_svc
        return mock_svc

    yield _set
    app.dependency_overrides.pop(_get_fleet_service, None)


# ---------------------------------------------------------------------------
# Page route tests
# ---------------------------------------------------------------------------


class TestFleetPage:
    @pytest.mark.parametrize(
        "expected",
        [
            pytest.param("Fleet Insights", id="title"),
            pytest.param("Step Failure Leaderboard", id="section-step-failure-leaderboard"),
            pytest.param("Error Clusters", id="section-error-clusters"),
            pytest.param("Cost by Project", id="section-cost-by-project"),
            pytest.param("Retry Success Rate", id="stat-retry-success-rate"),
            pytest.param("Project Scan Status", id="section-project-scan-status"),
            pytest.param("bg-sidebar-active", id="sidebar-active"),
        ],
    )
    async def test_fleet_page_renders(self, client: AsyncClient, expected: str) -> None:
        resp = await client.get("/fleet")
        assert resp.status_code == 200
        assert expected in resp.text


# ---------------------------------------------------------------------------
# API endpoint tests
# ---------------------------------------------------------------------------


class TestFleetInsightsAPI:
    async def test_skipped_projects_included(self, client: AsyncClient, override_fleet) -> None:
        override_fleet(_make_insights(skipped=["broken-proj"]))
        resp = await client.get("/api/fleet-insights/data")
        data = resp.json()
        assert data["projects_skipped"] == ["broken-proj"]

    async def test_service_error_returns_503(self, client: AsyncClient, override_fleet) -> None:
        mock_svc = _mock_service(_make_insights())
        mock_svc.get_insights = AsyncMock(side_effect=RuntimeError("db connection failed"))
        app = client._transport.app  # type: ignore[union-attr]
        app.dependency_overrides[_get_fleet_service] = lambda: mock_svc
        resp = await client.get("/api/fleet-insights/data")
        assert resp.status_code == 503
        assert resp.json() == {"detail": "Fleet insights temporarily unavailable"}
        assert "db connection failed" not in resp.text
        app.dependency_overrides.pop(_get_fleet_service, None)
