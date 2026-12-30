"""Overview, runs, costs and tasks API routes.

Split from tests/test_dashboard.py; see docs/testing-guidelines.md, "Test File Layout".
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from unittest.mock import patch

import pytest
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from sova.db.models import CostRecord

# Uses the shared per-worker in-memory DB, emptied before each test
# (see ``tests/conftest.py:reset_db_rows``). A test here that leaves a
# background task touching the DB when its event loop closes (the real
# ``start_agent()`` calls in ``TestDuplicateAgentPrevention``) can invalidate the
# shared connection; the next test's sweep recreates the schema.
pytestmark = pytest.mark.usefixtures("reset_db_rows")


# ---------------------------------------------------------------------------
# Overview API
# ---------------------------------------------------------------------------


class TestOverviewAPI:
    async def test_overview_api_with_data(self, client: AsyncClient, seed_data) -> None:
        resp = await client.get("/api/overview")
        assert resp.status_code == 200
        data = resp.json()
        assert data["runs"]["total"] == 3
        assert data["runs"]["active"] == 1
        assert data["runs"]["done"] == 1
        assert data["runs"]["failed"] == 1
        assert data["costs"]["total_cost_usd"] > 0


# ---------------------------------------------------------------------------
# Runs API
# ---------------------------------------------------------------------------


class TestRunsAPI:
    async def test_list_runs_empty(self, client: AsyncClient) -> None:
        resp = await client.get("/api/runs")
        assert resp.status_code == 200
        data = resp.json()
        assert data["runs"] == []

    async def test_get_run_detail(self, client: AsyncClient, seed_data) -> None:
        runs_resp = await client.get("/api/runs")
        run_id = runs_resp.json()["runs"][-1]["id"]  # run1 (oldest)
        resp = await client.get(f"/api/runs/{run_id}")
        assert resp.status_code == 200
        data = resp.json()
        assert data["run"]["issue_number"] == "42"
        assert len(data["steps"]) == 2
        assert data["steps"][0]["step_name"] == "sync"
        assert data["steps"][0]["retry_count"] == 0

    async def test_get_run_not_found(self, client: AsyncClient) -> None:
        resp = await client.get("/api/runs/999")
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Costs API
# ---------------------------------------------------------------------------


class TestCostsAPI:
    async def test_costs_summary_empty(self, client: AsyncClient) -> None:
        resp = await client.get("/api/costs/summary")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total_cost_usd"] == 0
        assert data["total_invocations"] == 0

    async def test_costs_daily(self, client: AsyncClient, seed_data) -> None:
        resp = await client.get("/api/costs/daily")
        assert resp.status_code == 200
        data = resp.json()
        assert isinstance(data, list)
        assert len(data) >= 1
        assert "date" in data[0]
        assert "cost_usd" in data[0]

    async def test_costs_by_routing_with_reasons(self, client: AsyncClient, session: AsyncSession) -> None:
        """Routing breakdown distinguishes tracked reasons from untracked."""
        session.add_all(
            [
                CostRecord(
                    phase="triage",
                    issue="80",
                    model="haiku",
                    cost_usd=Decimal("0.01"),
                    model_selection_reason="role:triage->haiku",
                ),
                CostRecord(
                    phase="develop",
                    issue="81",
                    model="opus",
                    cost_usd=Decimal("0.50"),
                    model_selection_reason="complexity:complex->opus",
                ),
                CostRecord(
                    phase="review",
                    issue="82",
                    model="sonnet",
                    cost_usd=Decimal("0.10"),
                    model_selection_reason="",
                ),
            ]
        )
        await session.commit()

        resp = await client.get("/api/costs/by-routing")
        assert resp.status_code == 200
        data = resp.json()
        reasons = {r["reason"] for r in data}
        assert "role:triage->haiku" in reasons
        assert "complexity:complex->opus" in reasons
        # Empty string reason is grouped as "untracked"
        assert "untracked" in reasons
        # Cost values must be JSON-serializable floats, not Decimal
        for entry in data:
            assert isinstance(entry["cost_usd"], (int, float))


class TestCostsAPIErrorHandling:
    """A service failure reaches the app-level handler: a 500 with the fixed body."""

    @pytest.mark.parametrize(
        ("service_method", "url"),
        [
            pytest.param("get_summary", "/api/costs/summary", id="summary"),
            pytest.param("get_daily", "/api/costs/daily", id="daily"),
            pytest.param("get_by_issue", "/api/costs/by-issue", id="by-issue"),
            pytest.param("get_by_phase", "/api/costs/by-phase", id="by-phase"),
            pytest.param("get_by_model", "/api/costs/by-model", id="by-model"),
            pytest.param("get_by_routing", "/api/costs/by-routing", id="by-routing"),
        ],
    )
    async def test_service_error_returns_500(self, client_no_raise: AsyncClient, service_method: str, url: str) -> None:
        with patch(f"sova.dashboard.routers.costs.cost_service.{service_method}", side_effect=RuntimeError("db down")):
            resp = await client_no_raise.get(url)
        assert resp.status_code == 500
        assert resp.json() == {"detail": "Internal error"}


# ---------------------------------------------------------------------------
# Setup API
# ---------------------------------------------------------------------------


class TestTasksAPI:
    """Tests for the tasks API endpoints."""

    async def test_queue_page_has_bulk_bar(self, client: AsyncClient) -> None:
        resp = await client.get("/queue")
        assert resp.status_code == 200
        assert b"bulk-bar" in resp.content
        assert b"select-all" in resp.content

    async def test_specs_page_has_search_and_filter(self, client: AsyncClient) -> None:
        resp = await client.get("/specs")
        assert resp.status_code == 200
        assert b"spec-search" in resp.content
        assert b"spec-status-filter" in resp.content


class TestMilestoneBadge:
    """Tests for _milestone_badge helper in queue_service."""

    @pytest.mark.parametrize(
        ("milestone", "expected"),
        [
            pytest.param("", "--", id="empty-string-returns-dash"),
            pytest.param("P3: v0.1 Public Release", "P3", id="standard-milestone"),
            pytest.param("Beta", "Beta", id="no-colon"),
            pytest.param("  P4  : future work", "P4", id="whitespace-around-prefix"),
        ],
    )
    def test_badge(self, milestone: str, expected: str) -> None:
        from sova.dashboard.services.queue_service import _milestone_badge

        assert _milestone_badge(milestone) == expected

    def test_long_prefix_truncated(self) -> None:
        from sova.dashboard.services.queue_service import _milestone_badge

        assert _milestone_badge("VeryLongPrefix: something") == "VeryLong"
        assert len(_milestone_badge("VeryLongPrefix: something")) <= 8


class TestComputeDurationMs:
    """Unit tests for _compute_duration_ms, the module's one duration-in-milliseconds helper."""

    def test_naive_datetimes(self) -> None:
        from sova.dashboard.services.work_service import _compute_duration_ms

        start = datetime(2026, 1, 1, 12, 0, 0)
        end = datetime(2026, 1, 1, 12, 0, 10)
        assert _compute_duration_ms(start, end) == 10_000
