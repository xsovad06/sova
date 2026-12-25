"""Tests for resource monitoring dashboard service and API router."""

from __future__ import annotations

import copy
import gc
import os
import re
import warnings
from collections import deque
from collections.abc import AsyncIterator
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from unittest.mock import MagicMock, patch

import psutil
import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from structlog.testing import capture_logs

from sova.db.models import ResourceSampleRecord, ResourceSummaryRecord, StepExecution, TaskRun
from sova.db.session import get_session
from tests.conftest import page_source
from tests.core_js import core_js_bundle, require_node

# Uses the shared per-worker in-memory DB, emptied before each test
# (see ``tests/conftest.py:reset_db_rows``).
pytestmark = pytest.mark.usefixtures("reset_db_rows")


@pytest.fixture
async def session() -> AsyncIterator[AsyncSession]:
    async with await get_session() as s:
        yield s


@pytest.fixture
async def client(dashboard_app):

    app = dashboard_app
    transport = ASGITransport(app=app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


@pytest.fixture
async def seed_run_with_resources(session: AsyncSession):
    """Create a TaskRun with resource samples and summary."""
    now = datetime.now(timezone.utc)
    run = TaskRun(
        issue_number="100",
        role="developer",
        status="done",
        current_step="complete",
        branch_name="feat/test",
        total_cost_usd=Decimal("1.00"),
        project_slug="test",
        started_at=now - timedelta(hours=1),
        ended_at=now,
    )
    session.add(run)
    await session.flush()

    # Add resource samples
    samples = []
    for i in range(10):
        samples.append(
            ResourceSampleRecord(
                task_run_id=run.id,
                sampled_at=now - timedelta(minutes=60 - i * 6),
                cpu_percent=10.0 + i * 5,
                memory_rss_bytes=100_000_000 + i * 10_000_000,
                memory_vms_bytes=200_000_000 + i * 10_000_000,
                io_read_bytes=1000 * i if i % 2 == 0 else None,
                io_write_bytes=500 * i if i % 2 == 0 else None,
                num_children=2,
                num_threads=4 + i,
            )
        )
    session.add_all(samples)

    summary = ResourceSummaryRecord(
        task_run_id=run.id,
        sample_count=10,
        peak_cpu_percent=55.0,
        avg_cpu_percent=32.5,
        peak_memory_rss_bytes=190_000_000,
        peak_memory_vms_bytes=290_000_000,
        total_io_read_bytes=20000,
        total_io_write_bytes=10000,
        peak_num_threads=13,
    )
    session.add(summary)
    await session.commit()
    return run


@pytest.fixture
async def seed_run_without_resources(session: AsyncSession):
    """Create a TaskRun without resource data."""
    now = datetime.now(timezone.utc)
    run = TaskRun(
        issue_number="101",
        role="triage",
        status="done",
        current_step="complete",
        total_cost_usd=Decimal("0.10"),
        project_slug="test",
        started_at=now - timedelta(minutes=5),
        ended_at=now,
    )
    session.add(run)
    await session.commit()
    return run


class TestResourceService:
    @pytest.mark.asyncio
    async def test_get_resource_summary_with_data(self, session: AsyncSession, seed_run_with_resources) -> None:
        from sova.dashboard.services.resource_service import get_resource_summary

        result = await get_resource_summary(session, seed_run_with_resources.id)
        assert result is not None
        assert result["run_id"] == seed_run_with_resources.id
        s = result["summary"]
        assert s is not None
        assert s["peak_cpu_percent"] == 55.0
        assert s["avg_cpu_percent"] == 32.5
        assert s["peak_memory_rss_bytes"] == 190_000_000
        assert s["sample_count"] == 10
        assert s["total_io_read_bytes"] == 20000

    @pytest.mark.asyncio
    async def test_get_resource_summary_no_data(self, session: AsyncSession, seed_run_without_resources) -> None:
        from sova.dashboard.services.resource_service import get_resource_summary

        result = await get_resource_summary(session, seed_run_without_resources.id)
        assert result is not None
        assert result["summary"] is None

    @pytest.mark.asyncio
    async def test_get_resource_summary_nonexistent_run(self, session: AsyncSession) -> None:
        from sova.dashboard.services.resource_service import get_resource_summary

        result = await get_resource_summary(session, 99999)
        assert result is None

    @pytest.mark.asyncio
    async def test_get_resource_samples(self, session: AsyncSession, seed_run_with_resources) -> None:
        from sova.dashboard.services.resource_service import get_resource_samples

        result = await get_resource_samples(session, seed_run_with_resources.id)
        assert result is not None
        assert result["total_count"] == 10
        assert result["returned_count"] == 10
        assert len(result["samples"]) == 10
        sample = result["samples"][0]
        assert "sampled_at" in sample
        assert "cpu_percent" in sample
        assert "memory_rss_bytes" in sample

    @pytest.mark.asyncio
    async def test_get_resource_samples_downsampling(self, session: AsyncSession, seed_run_with_resources) -> None:
        from sova.dashboard.services.resource_service import get_resource_samples

        result = await get_resource_samples(session, seed_run_with_resources.id, limit=5)
        assert result is not None
        assert result["total_count"] == 10
        assert result["returned_count"] == 5

    @pytest.mark.asyncio
    async def test_get_resource_samples_nonexistent_run(self, session: AsyncSession) -> None:
        from sova.dashboard.services.resource_service import get_resource_samples

        result = await get_resource_samples(session, 99999)
        assert result is None

    def test_get_live_metrics_no_agent(self) -> None:
        from sova.monitoring.system_metrics import get_live_metrics

        result = get_live_metrics(99999)
        assert result is None

    def test_get_live_metrics_no_collector(self) -> None:
        from sova.monitoring.system_metrics import get_live_metrics
        from sova.runs.pool import AgentState, get_project_agents

        pa = get_project_agents()
        mock_process = MagicMock()
        mock_process.pid = 12345
        agent = AgentState(run_id=777, issue="50", role="developer", process=mock_process)
        agent.resource_collector = None
        pa.agents[777] = agent
        try:
            result = get_live_metrics(777)
            assert result is not None
            assert result["cpu_percent"] is None
            assert result["memory_rss_bytes"] is None
        finally:
            del pa.agents[777]

    def test_get_live_metrics_with_collector(self) -> None:
        from sova.monitoring.models import ResourceSample
        from sova.monitoring.system_metrics import get_live_metrics
        from sova.runs.pool import AgentState, get_project_agents

        pa = get_project_agents()
        mock_process = MagicMock()
        mock_process.pid = 12345
        agent = AgentState(run_id=778, issue="51", role="developer", process=mock_process)
        mock_collector = MagicMock()
        sample = ResourceSample(
            timestamp=1000.0,
            cpu_percent=42.5,
            memory_rss_bytes=150_000_000,
            memory_vms_bytes=300_000_000,
            io_read_bytes=None,
            io_write_bytes=None,
            num_children=1,
            num_threads=3,
        )
        mock_collector.samples = deque([sample])
        agent.resource_collector = mock_collector
        pa.agents[778] = agent
        try:
            result = get_live_metrics(778)
            assert result is not None
            assert result["cpu_percent"] == 42.5
            assert result["memory_rss_bytes"] == 150_000_000
        finally:
            del pa.agents[778]

    def test_get_live_metrics_empty_samples(self) -> None:
        from sova.monitoring.system_metrics import get_live_metrics
        from sova.runs.pool import AgentState, get_project_agents

        pa = get_project_agents()
        mock_process = MagicMock()
        mock_process.pid = 12345
        agent = AgentState(run_id=779, issue="52", role="developer", process=mock_process)
        mock_collector = MagicMock()
        mock_collector.samples = deque()  # empty deque is falsy
        agent.resource_collector = mock_collector
        pa.agents[779] = agent
        try:
            result = get_live_metrics(779)
            assert result is not None
            assert result["cpu_percent"] is None
        finally:
            del pa.agents[779]

    def test_get_system_info(self) -> None:
        from sova.monitoring.system_metrics import get_system_info

        info = get_system_info()
        assert "cpu_count" in info
        assert "total_memory_bytes" in info
        assert info["cpu_count"] > 0
        assert info["total_memory_bytes"] > 0

    def test_downsample(self) -> None:
        from sova.dashboard.services.resource_service import _downsample

        items = list(range(100))
        result = _downsample(items, 10)
        assert len(result) == 10
        assert result[0] == 0
        assert result[-1] == 90

    def test_downsample_no_op(self) -> None:
        from sova.dashboard.services.resource_service import _downsample

        items = list(range(5))
        result = _downsample(items, 10)
        assert result == items

    def test_downsample_zero_limit_raises(self) -> None:
        from sova.dashboard.services.resource_service import _downsample

        with pytest.raises(ValueError, match="limit must be positive"):
            _downsample(list(range(10)), 0)

    def test_downsample_negative_limit_raises(self) -> None:
        from sova.dashboard.services.resource_service import _downsample

        with pytest.raises(ValueError, match="limit must be positive"):
            _downsample(list(range(10)), -5)


class TestWithAgentVariants:
    def setup_method(self) -> None:
        from sova.dashboard.services import resource_service

        resource_service._variant_cache.clear()

    def teardown_method(self) -> None:
        from sova.dashboard.services import resource_service

        resource_service._variant_cache.clear()

    @pytest.mark.asyncio
    async def test_with_agent_variants_no_agents_returns_metrics_unchanged(self) -> None:
        from sova.dashboard.services.resource_service import with_agent_variants

        metrics = {"cpu_percent": 3.0, "agents": []}
        assert await with_agent_variants(metrics) is metrics

    @pytest.mark.asyncio
    async def test_with_agent_variants_lookup_failure_leaves_variant_none(self) -> None:
        from unittest.mock import patch

        from sova.dashboard.services.resource_service import with_agent_variants

        metrics = {"agents": [{"run_id": 5, "role": "developer"}]}
        before = copy.deepcopy(metrics)
        with (
            patch("sova.db.session.get_session", side_effect=RuntimeError("db down")),
            capture_logs() as logs,
        ):
            result = await with_agent_variants(metrics)

        assert result["agents"] == [{"run_id": 5, "role": "developer", "pipeline_variant": None}]
        assert result is not metrics
        assert metrics == before, "the cached metrics dict must not gain a variant"
        assert any(entry["event"] == "resources.agent_variants_failed" for entry in logs)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "row",
        [
            pytest.param({"role": "developer"}, id="no-run-id-key"),
            pytest.param({"run_id": None, "role": "developer"}, id="run-id-none"),
        ],
    )
    async def test_with_agent_variants_row_without_run_id_gets_none(self, row: dict) -> None:
        """A row with no usable run id keeps its place in the popup instead of failing the whole response."""
        from unittest.mock import AsyncMock, patch

        from sova.dashboard.services.resource_service import with_agent_variants

        metrics = {"agents": [row, {"run_id": 9, "role": "developer"}]}
        before = copy.deepcopy(metrics)
        lookup = AsyncMock(return_value={9: "address_review"})
        with patch("sova.dashboard.services.work_service.get_run_variants", lookup):
            result = await with_agent_variants(metrics)

        assert [a["pipeline_variant"] for a in result["agents"]] == [None, "address_review"]
        assert result["agents"][0]["role"] == "developer"
        assert metrics == before, "the cached metrics dict must not gain a variant"
        assert all(row is not original for row, original in zip(result["agents"], metrics["agents"]))

    @pytest.mark.asyncio
    async def test_with_agent_variants_only_rows_without_run_id_skips_the_lookup(self) -> None:
        from unittest.mock import AsyncMock, patch

        from sova.dashboard.services.resource_service import with_agent_variants

        lookup = AsyncMock(return_value={})
        with patch("sova.dashboard.services.work_service.get_run_variants", lookup):
            result = await with_agent_variants({"agents": [{"run_id": None, "role": "developer"}]})

        assert result["agents"] == [{"run_id": None, "role": "developer", "pipeline_variant": None}]
        lookup.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_with_agent_variants_reuses_a_fresh_lookup(self) -> None:
        """Every open page polls the metrics; the same run set within the TTL costs one lookup, a new set another."""
        from unittest.mock import AsyncMock, patch

        from sova.dashboard.services.resource_service import with_agent_variants

        lookup = AsyncMock(return_value={5: "developer"})
        with patch("sova.dashboard.services.work_service.get_run_variants", lookup):
            first = await with_agent_variants({"agents": [{"run_id": 5}]})
            second = await with_agent_variants({"agents": [{"run_id": 5}]})
            await with_agent_variants({"agents": [{"run_id": 5}, {"run_id": 6}]})

        assert first["agents"] == second["agents"] == [{"run_id": 5, "pipeline_variant": "developer"}]
        assert lookup.await_count == 2

    @pytest.mark.asyncio
    async def test_with_agent_variants_does_not_cache_a_failed_lookup(self) -> None:
        from unittest.mock import AsyncMock, patch

        from sova.dashboard.services.resource_service import with_agent_variants

        lookup = AsyncMock(side_effect=[RuntimeError("db down"), {5: "developer"}])
        with patch("sova.dashboard.services.work_service.get_run_variants", lookup):
            failed = await with_agent_variants({"agents": [{"run_id": 5}]})
            recovered = await with_agent_variants({"agents": [{"run_id": 5}]})

        assert failed["agents"][0]["pipeline_variant"] is None
        assert recovered["agents"][0]["pipeline_variant"] == "developer"


class TestNoCpuReadingYet:
    """A collector's first sample has no CPU baseline (``cpu_percent`` None); every live consumer must pass it on."""

    @staticmethod
    def _agent_with_unmeasured_sample(run_id: int):
        from sova.monitoring.models import ResourceSample
        from sova.runs.pool import AgentState

        process = MagicMock()
        process.pid = 12345
        agent = AgentState(run_id=run_id, issue="60", role="developer", process=process)
        collector = MagicMock()
        collector.samples = deque(
            [
                ResourceSample(
                    timestamp=1000.0,
                    cpu_percent=None,
                    memory_rss_bytes=150_000_000,
                    memory_vms_bytes=300_000_000,
                    io_read_bytes=None,
                    io_write_bytes=None,
                    num_children=1,
                    num_threads=3,
                )
            ]
        )
        agent.resource_collector = collector
        return agent

    def test_live_metrics_report_null_cpu_with_the_memory_reading(self) -> None:
        from sova.monitoring.system_metrics import get_live_metrics
        from sova.runs.pool import get_project_agents

        pa = get_project_agents()
        pa.agents[880] = self._agent_with_unmeasured_sample(880)
        try:
            result = get_live_metrics(880)
        finally:
            del pa.agents[880]
        assert result == {"run_id": 880, "cpu_percent": None, "memory_rss_bytes": 150_000_000}

    def test_system_metrics_report_null_agent_cpu(self) -> None:
        from sova.monitoring.system_metrics import _metrics_cache, get_system_metrics
        from sova.runs.pool import get_project_agents

        _metrics_cache.clear()
        pa = get_project_agents()
        pa.agents[881] = self._agent_with_unmeasured_sample(881)
        try:
            result = get_system_metrics()
        finally:
            del pa.agents[881]
            _metrics_cache.clear()
        entry = next(a for a in result["agents"] if a["run_id"] == 881)
        assert entry["cpu_percent"] is None
        assert entry["memory_rss_bytes"] == 150_000_000

    def test_fleet_totals_sum_only_the_measured_agents(self) -> None:
        from sova.monitoring.cross_project import _aggregate_totals

        project = {
            "agent_slots": {"used": 2, "max": 4},
            "agents": [
                {"cpu_percent": None, "memory_rss_bytes": 100},
                {"cpu_percent": 40.0, "memory_rss_bytes": 200},
            ],
        }
        totals = _aggregate_totals([project])
        assert totals["total_agent_cpu_percent"] == 40.0
        assert totals["total_agent_memory_bytes"] == 300
        # The total is partial, and says so: one of the two running agents has a reading.
        assert totals["agents_with_cpu_reading"] == 1
        assert totals["agents_running"] == 2

    def test_fleet_totals_report_null_when_no_agent_has_a_reading(self) -> None:
        """Agents that all sit in their first interval give no total, not a measured 0.0%."""
        from sova.monitoring.cross_project import _aggregate_totals

        project = {
            "agent_slots": {"used": 2, "max": 4},
            "agents": [
                {"cpu_percent": None, "memory_rss_bytes": 100},
                {"cpu_percent": None, "memory_rss_bytes": 200},
            ],
        }
        totals = _aggregate_totals([project])
        assert totals["total_agent_cpu_percent"] is None
        assert totals["total_agent_memory_bytes"] == 300
        assert totals["agents_with_cpu_reading"] == 0
        assert totals["agents_running"] == 2

    def test_fleet_totals_with_no_agents_are_a_measured_zero(self) -> None:
        from sova.monitoring.cross_project import _aggregate_totals

        totals = _aggregate_totals([{"agent_slots": {"used": 0, "max": 4}, "agents": []}])
        assert totals["total_agent_cpu_percent"] == 0.0

    @pytest.mark.asyncio
    async def test_an_unmeasured_stored_summary_is_served_as_null_cpu(self, session: AsyncSession) -> None:
        """A run that ended before its second sample stores NULL CPU columns and its true sample count."""
        from sova.dashboard.services.resource_service import get_resource_summary

        run = TaskRun(
            issue_number="102",
            role="developer",
            status="done",
            current_step="complete",
            total_cost_usd=Decimal("0.10"),
            project_slug="test",
            started_at=datetime.now(timezone.utc) - timedelta(seconds=1),
            ended_at=datetime.now(timezone.utc),
        )
        session.add(run)
        await session.flush()
        session.add(
            ResourceSummaryRecord(
                task_run_id=run.id,
                sample_count=1,
                peak_cpu_percent=None,
                avg_cpu_percent=None,
                peak_memory_rss_bytes=50_000_000,
                peak_memory_vms_bytes=90_000_000,
                total_io_read_bytes=None,
                total_io_write_bytes=None,
                peak_num_threads=3,
            )
        )
        await session.commit()

        result = await get_resource_summary(session, run.id)
        assert result is not None
        summary = result["summary"]
        assert summary["peak_cpu_percent"] is None
        assert summary["avg_cpu_percent"] is None
        # sample_count stays the true count, beside the memory reading of that sample.
        assert summary["sample_count"] == 1
        assert summary["peak_memory_rss_bytes"] == 50_000_000

    @pytest.mark.asyncio
    async def test_agent_listing_reports_null_cpu(self) -> None:
        from sova.runs.lifecycle import get_all_agents
        from sova.runs.pool import get_project_agents

        pa = get_project_agents()
        pa.agents[882] = self._agent_with_unmeasured_sample(882)
        try:
            result = await get_all_agents()
        finally:
            del pa.agents[882]
        entry = next(a for a in result["agents"] if a["run_id"] == 882)
        assert entry["cpu_percent"] is None
        assert entry["memory_rss_bytes"] == 150_000_000

    def test_agent_status_live_fields_report_null_cpu(self) -> None:
        from sova.runs.status import _compute_live_fields

        agent = self._agent_with_unmeasured_sample(883)
        fields = _compute_live_fields(MagicMock(id=883), {883: agent})
        assert fields["cpu_percent"] is None
        assert fields["memory_rss_bytes"] == 150_000_000
        assert fields["source"] == "dashboard"


class TestResourceRouter:
    @pytest.mark.asyncio
    async def test_summary_endpoint(self, client, seed_run_with_resources) -> None:
        resp = await client.get(f"/api/resources/{seed_run_with_resources.id}/summary")
        assert resp.status_code == 200
        data = resp.json()
        assert data["run_id"] == seed_run_with_resources.id
        assert data["summary"]["peak_cpu_percent"] == 55.0

    @pytest.mark.asyncio
    async def test_summary_endpoint_no_resources(self, client, seed_run_without_resources) -> None:
        resp = await client.get(f"/api/resources/{seed_run_without_resources.id}/summary")
        assert resp.status_code == 200
        data = resp.json()
        assert data["summary"] is None

    @pytest.mark.asyncio
    async def test_summary_endpoint_404(self, client: AsyncClient) -> None:
        resp = await client.get("/api/resources/99999/summary")
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_samples_endpoint(self, client, seed_run_with_resources) -> None:
        resp = await client.get(f"/api/resources/{seed_run_with_resources.id}/samples")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total_count"] == 10
        assert len(data["samples"]) == 10

    @pytest.mark.asyncio
    async def test_samples_endpoint_with_limit(self, client, seed_run_with_resources) -> None:
        resp = await client.get(f"/api/resources/{seed_run_with_resources.id}/samples?limit=3")
        assert resp.status_code == 200
        data = resp.json()
        assert data["returned_count"] == 3

    @pytest.mark.asyncio
    async def test_samples_endpoint_404(self, client: AsyncClient) -> None:
        resp = await client.get("/api/resources/99999/samples")
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_live_metrics_endpoint_no_agent(self, client: AsyncClient) -> None:
        resp = await client.get("/api/resources/live/99999")
        assert resp.status_code == 200
        data = resp.json()
        assert data["cpu_percent"] is None
        assert data["memory_rss_bytes"] is None

    @pytest.mark.asyncio
    async def test_live_metrics_endpoint_with_agent(self, client: AsyncClient) -> None:
        from collections import deque
        from unittest.mock import MagicMock

        from sova.monitoring.models import ResourceSample
        from sova.runs.pool import AgentState, get_project_agents

        pa = get_project_agents()
        mock_process = MagicMock()
        mock_process.pid = 12345
        agent = AgentState(run_id=850, issue="80", role="developer", process=mock_process)
        mock_collector = MagicMock()
        sample = ResourceSample(
            timestamp=1000.0,
            cpu_percent=60.0,
            memory_rss_bytes=120_000_000,
            memory_vms_bytes=240_000_000,
            io_read_bytes=None,
            io_write_bytes=None,
            num_children=1,
            num_threads=4,
        )
        mock_collector.samples = deque([sample])
        agent.resource_collector = mock_collector
        pa.agents[850] = agent
        try:
            resp = await client.get("/api/resources/live/850")
            assert resp.status_code == 200
            data = resp.json()
            assert data["cpu_percent"] == 60.0
            assert data["memory_rss_bytes"] == 120_000_000
        finally:
            del pa.agents[850]

    @pytest.mark.asyncio
    async def test_system_info_endpoint(self, client: AsyncClient) -> None:
        resp = await client.get("/api/resources/system")
        assert resp.status_code == 200
        data = resp.json()
        assert data["cpu_count"] > 0
        assert data["total_memory_bytes"] > 0


class TestResourceRouterErrors:
    @pytest.mark.asyncio
    async def test_summary_endpoint_500_on_service_error(self, client: AsyncClient, seed_run_with_resources) -> None:
        from unittest.mock import patch

        target = "sova.dashboard.routers.resources.resource_service.get_resource_summary"
        with patch(target, side_effect=RuntimeError("db down")):
            resp = await client.get(f"/api/resources/{seed_run_with_resources.id}/summary")
        assert resp.status_code == 500
        assert resp.json()["detail"] == "Internal error"

    @pytest.mark.asyncio
    async def test_samples_endpoint_500_on_service_error(self, client: AsyncClient, seed_run_with_resources) -> None:
        from unittest.mock import patch

        target = "sova.dashboard.routers.resources.resource_service.get_resource_samples"
        with patch(target, side_effect=RuntimeError("db down")):
            resp = await client.get(f"/api/resources/{seed_run_with_resources.id}/samples")
        assert resp.status_code == 500
        assert resp.json()["detail"] == "Internal error"

    @pytest.mark.asyncio
    async def test_samples_endpoint_422_on_zero_limit(self, client: AsyncClient) -> None:
        resp = await client.get("/api/resources/1/samples?limit=0")
        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_samples_endpoint_422_on_negative_limit(self, client: AsyncClient) -> None:
        resp = await client.get("/api/resources/1/samples?limit=-5")
        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_live_metrics_endpoint_500_on_service_error(self, client: AsyncClient) -> None:
        from unittest.mock import patch

        target = "sova.monitoring.system_metrics.get_live_metrics"
        with patch(target, side_effect=RuntimeError("oops")):
            resp = await client.get("/api/resources/live/1")
        assert resp.status_code == 500
        assert resp.json()["detail"] == "Internal error"

    @pytest.mark.asyncio
    async def test_system_info_endpoint_500_on_service_error(self, client: AsyncClient) -> None:
        from unittest.mock import patch

        target = "sova.monitoring.system_metrics.get_system_info"
        with patch(target, side_effect=RuntimeError("oops")):
            resp = await client.get("/api/resources/system")
        assert resp.status_code == 500
        assert resp.json()["detail"] == "Internal error"


class TestWorkHistoryHelpers:
    def test_resolve_variant_researcher(self) -> None:
        from sova.dashboard.services.work_service import _resolve_variant

        result = _resolve_variant({"research", "spec"}, None, "researcher", None)
        assert result == "researcher"

    def test_resolve_variant_address_review(self) -> None:
        from sova.dashboard.services.work_service import _resolve_variant

        result = _resolve_variant({"address_review", "rebase"}, None, "developer", 42)
        assert result == "address_review"

    def test_resolve_variant_developer_fallback(self) -> None:
        from sova.dashboard.services.work_service import _resolve_variant

        result = _resolve_variant({"develop", "commit"}, "develop", "developer", None)
        assert result == "developer"


class TestRunToDict:
    @pytest.mark.asyncio
    async def test_run_to_dict_includes_resource_fields(self, session: AsyncSession, seed_run_with_resources) -> None:
        from sova.dashboard.services.work_service import list_runs

        runs = await list_runs(session, limit=10)
        run_dict = next(r for r in runs if r["id"] == seed_run_with_resources.id)
        assert "peak_cpu_percent" in run_dict
        assert run_dict["peak_cpu_percent"] == 55.0
        assert run_dict["peak_memory_rss_bytes"] == 190_000_000

    @pytest.mark.asyncio
    async def test_run_to_dict_no_resource_fields(self, session: AsyncSession, seed_run_without_resources) -> None:
        from sova.dashboard.services.work_service import list_runs

        runs = await list_runs(session, limit=10)
        run_dict = next(r for r in runs if r["id"] == seed_run_without_resources.id)
        assert "peak_cpu_percent" not in run_dict

    @pytest.mark.slow(reason="two full gc.collect() passes walk the whole worker heap, which a full CI run inflates")
    @pytest.mark.asyncio
    async def test_get_run_loads_the_summary_of_a_run_the_session_holds(
        self, session: AsyncSession, seed_run_with_resources
    ) -> None:
        """A run already in the identity map comes back from ``session.get()`` without its selectinload applied.

        Reading the unloaded relationship there would fire a sync lazy load, which fails with MissingGreenlet in
        async code and leaves the driver's ``Connection.cursor`` coroutine unawaited; skipping it would drop the
        run's peak metrics.
        """
        from sova.dashboard.services.work_service import get_run

        gc.collect()  # finalize an earlier test's garbage outside the recording below
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            run_dict = await get_run(session, seed_run_with_resources.id)
            gc.collect()

        assert run_dict is not None
        assert run_dict.get("peak_cpu_percent") == 55.0
        assert run_dict.get("peak_memory_rss_bytes") == 190_000_000
        assert [str(w.message) for w in caught if "Connection.cursor" in str(w.message)] == []

    @pytest.mark.asyncio
    async def test_get_run_with_summary_returns_none_for_unknown_run(self, session: AsyncSession) -> None:
        from sova.dashboard.services.work_service import _get_run_with_summary, get_run

        assert await _get_run_with_summary(session, 999_999) is None
        assert await get_run(session, 999_999) is None

    @pytest.mark.asyncio
    async def test_get_run_with_summary_reloads_an_expired_relationship(
        self, session: AsyncSession, seed_run_with_resources
    ) -> None:
        from sqlalchemy import inspect as sa_inspect

        from sova.dashboard.services.work_service import _get_run_with_summary

        session.expire(seed_run_with_resources, ["resource_summary"])
        assert "resource_summary" in sa_inspect(seed_run_with_resources).unloaded

        run = await _get_run_with_summary(session, seed_run_with_resources.id)

        assert run is seed_run_with_resources
        assert "resource_summary" not in sa_inspect(run).unloaded
        assert run.resource_summary is not None
        assert run.resource_summary.peak_memory_rss_bytes == 190_000_000

    @pytest.mark.asyncio
    async def test_run_to_dict_skips_an_unloaded_summary_without_lazy_loading(
        self, session: AsyncSession, seed_run_with_resources
    ) -> None:
        from sova.dashboard.services.work_service import _run_to_dict

        session.expire(seed_run_with_resources, ["resource_summary"])

        with capture_logs() as logs:
            run_dict = _run_to_dict(seed_run_with_resources)

        assert run_dict["id"] == seed_run_with_resources.id
        assert [e["run_id"] for e in logs if e["event"] == "work.run_to_dict.resource_summary_not_loaded"] == [
            seed_run_with_resources.id
        ]
        assert "peak_cpu_percent" not in run_dict
        assert "peak_memory_rss_bytes" not in run_dict

    @pytest.mark.asyncio
    async def test_run_to_dict_keeps_a_missing_peak_cpu_as_none(
        self, session: AsyncSession, seed_run_without_resources
    ) -> None:
        from sova.dashboard.services.work_service import get_run

        session.add(
            ResourceSummaryRecord(
                task_run_id=seed_run_without_resources.id,
                sample_count=0,
                peak_cpu_percent=None,
                peak_memory_rss_bytes=42,
            )
        )
        await session.commit()
        session.expire(seed_run_without_resources, ["resource_summary"])

        run_dict = await get_run(session, seed_run_without_resources.id)

        assert run_dict is not None
        assert run_dict["peak_cpu_percent"] is None
        assert run_dict["peak_memory_rss_bytes"] == 42

    @pytest.mark.asyncio
    async def test_get_work_detail_includes_the_summary_of_a_held_run(
        self, session: AsyncSession, seed_run_with_resources
    ) -> None:
        from sova.dashboard.services.work_service import get_work_detail

        detail = await get_work_detail(session, seed_run_with_resources.id)

        assert detail is not None
        assert detail["run"]["peak_cpu_percent"] == 55.0
        assert detail["run"]["peak_memory_rss_bytes"] == 190_000_000

    @pytest.mark.asyncio
    async def test_get_work_detail_returns_none_for_unknown_run(self, session: AsyncSession) -> None:
        from sova.dashboard.services.work_service import get_work_detail

        assert await get_work_detail(session, 999_999) is None

    @pytest.mark.asyncio
    async def test_mark_run_failed_keeps_the_summary_of_a_held_run(self, session: AsyncSession) -> None:
        from sova.dashboard.services.work_service import mark_run_failed

        run = TaskRun(issue_number="102", role="developer", status="running", project_slug="test")
        session.add(run)
        await session.flush()
        session.add(ResourceSummaryRecord(task_run_id=run.id, sample_count=1, peak_cpu_percent=12.5))
        await session.commit()
        session.expire(run, ["resource_summary"])

        result = await mark_run_failed(session, run.id, reason="stuck")

        assert result is not None
        assert result["status"] == "failed"
        assert result["error_message"] == "stuck"
        assert result["peak_cpu_percent"] == 12.5

    @pytest.mark.asyncio
    async def test_mark_run_failed_returns_none_for_unknown_run(self, session: AsyncSession) -> None:
        from sova.dashboard.services.work_service import mark_run_failed

        assert await mark_run_failed(session, 999_999) is None


class TestAgentLiveMetrics:
    @pytest.mark.asyncio
    async def test_get_all_agents_includes_resource_fields(self) -> None:
        from sova.monitoring.models import ResourceSample
        from sova.runs.lifecycle import get_all_agents
        from sova.runs.pool import AgentState, get_project_agents

        pa = get_project_agents()
        mock_process = MagicMock()
        mock_process.pid = 12345
        mock_process.returncode = None
        agent = AgentState(run_id=800, issue="60", role="developer", process=mock_process)
        mock_collector = MagicMock()
        sample = ResourceSample(
            timestamp=1000.0,
            cpu_percent=75.0,
            memory_rss_bytes=200_000_000,
            memory_vms_bytes=400_000_000,
            io_read_bytes=None,
            io_write_bytes=None,
            num_children=1,
            num_threads=5,
        )
        mock_collector.samples = deque([sample])
        agent.resource_collector = mock_collector
        pa.agents[800] = agent
        try:
            result = await get_all_agents()
            agent_data = next(a for a in result["agents"] if a["run_id"] == 800)
            assert agent_data["cpu_percent"] == 75.0
            assert agent_data["memory_rss_bytes"] == 200_000_000
        finally:
            del pa.agents[800]

    @pytest.mark.asyncio
    async def test_get_all_agents_null_collector(self) -> None:
        from sova.runs.lifecycle import get_all_agents
        from sova.runs.pool import AgentState, get_project_agents

        pa = get_project_agents()
        mock_process = MagicMock()
        mock_process.pid = 12345
        mock_process.returncode = None
        agent = AgentState(run_id=801, issue="61", role="developer", process=mock_process)
        agent.resource_collector = None
        pa.agents[801] = agent
        try:
            result = await get_all_agents()
            agent_data = next(a for a in result["agents"] if a["run_id"] == 801)
            assert agent_data["cpu_percent"] is None
            assert agent_data["memory_rss_bytes"] is None
        finally:
            del pa.agents[801]


class TestSystemMetricsService:
    def setup_method(self) -> None:
        import sova.monitoring.system_metrics as rs

        rs._metrics_cache.clear()

    def test_returns_available_and_system_data(self) -> None:
        from sova.monitoring.system_metrics import get_system_metrics

        result = get_system_metrics()
        assert result["available"] is True
        assert "system" in result
        assert "agents" in result
        assert "agent_slots" in result

        sys = result["system"]
        assert sys["cpu_count"] is not None
        assert sys["cpu_count"] > 0
        assert sys["memory_total_bytes"] is not None
        assert sys["memory_used_bytes"] is not None
        assert sys["memory_percent"] is not None
        assert sys["cpu_percent"] is not None
        assert isinstance(sys["cpu_percent"], (int, float))

    def test_memory_used_consistent_with_percent(self) -> None:
        """memory_used_bytes must equal total - available, matching percent."""
        from unittest.mock import patch

        from sova.monitoring.system_metrics import get_system_metrics

        mock_mem = MagicMock()
        mock_mem.total = 16_000_000_000
        mock_mem.available = 4_000_000_000
        mock_mem.used = 5_000_000_000  # macOS "active" only: should NOT be used
        mock_mem.percent = 75.0

        with patch("sova.monitoring.system_metrics.psutil.virtual_memory", return_value=mock_mem):
            result = get_system_metrics()

        sys = result["system"]
        assert sys["memory_used_bytes"] == 12_000_000_000  # total - available
        assert sys["memory_used_bytes"] != 5_000_000_000  # not the raw .used field

    @pytest.mark.parametrize(
        ("enabled", "available_gb", "kernel", "pressure", "reason"),
        [
            (True, 8.0, "critical", "critical", "system_pressure"),
            (True, 0.5, "critical", "critical", "both"),
            (True, 0.5, "normal", "critical", "low_available"),
            (True, 2.0, "unknown", "warning", "low_available"),
            (True, 8.0, "warning", "ok", "none"),
            (False, 0.5, "critical", "ok", "none"),
        ],
    )
    def test_the_verdict_its_reason_and_the_kernel_level_are_reported(
        self, enabled: bool, available_gb: float, kernel: str, pressure: str, reason: str
    ) -> None:
        """The guard decides the verdict; the kernel level and the swap are reported with the guard off too."""
        import sova.monitoring.system_metrics as rs
        from sova.config.models import MemoryGuardConfig
        from sova.utils.memory import KernelPressure

        gb = 1024**3
        memory = MagicMock(total=16 * gb, available=int(available_gb * gb), percent=50.0)
        with (
            patch("psutil.virtual_memory", return_value=memory),
            patch("psutil.swap_memory", return_value=MagicMock(used=3 * gb)),
            patch("sova.utils.memory.read_kernel_pressure", return_value=KernelPressure(kernel)),
            patch.object(rs, "_get_memory_guard_config", return_value=MemoryGuardConfig(enabled=enabled)),
        ):
            system = rs.get_system_metrics()["system"]

        assert (system["memory_pressure"], system["memory_pressure_reason"]) == (pressure, reason)
        assert (system["kernel_pressure"], system["swap_used_bytes"]) == (kernel, 3 * gb)

    def test_agent_slots_empty(self) -> None:
        from sova.monitoring.system_metrics import get_system_metrics

        result = get_system_metrics()
        assert result["agent_slots"]["used"] >= 0
        assert result["agent_slots"]["max"] > 0
        assert isinstance(result["agents"], list)

    def test_with_running_agent_and_collector(self) -> None:
        from sova.monitoring.models import ResourceSample
        from sova.monitoring.system_metrics import get_system_metrics
        from sova.runs.pool import AgentState, get_project_agents

        pa = get_project_agents()
        mock_process = MagicMock()
        mock_process.pid = 12345
        agent = AgentState(run_id=900, issue="70", role="developer", process=mock_process)
        mock_collector = MagicMock()
        sample = ResourceSample(
            timestamp=1000.0,
            cpu_percent=50.0,
            memory_rss_bytes=100_000_000,
            memory_vms_bytes=200_000_000,
            io_read_bytes=None,
            io_write_bytes=None,
            num_children=1,
            num_threads=3,
        )
        mock_collector.samples = deque([sample])
        agent.resource_collector = mock_collector
        pa.agents[900] = agent
        try:
            result = get_system_metrics()
            assert result["agent_slots"]["used"] >= 1
            agent_data = next(a for a in result["agents"] if a["run_id"] == 900)
            assert agent_data["cpu_percent"] == 50.0
            assert agent_data["memory_rss_bytes"] == 100_000_000
            assert agent_data["issue"] == "70"
            assert agent_data["role"] == "developer"
        finally:
            del pa.agents[900]

    def test_with_agent_no_collector(self) -> None:
        from sova.monitoring.system_metrics import get_system_metrics
        from sova.runs.pool import AgentState, get_project_agents

        pa = get_project_agents()
        mock_process = MagicMock()
        mock_process.pid = 12345
        agent = AgentState(run_id=901, issue="71", role="triage", process=mock_process)
        agent.resource_collector = None
        pa.agents[901] = agent
        try:
            result = get_system_metrics()
            agent_data = next(a for a in result["agents"] if a["run_id"] == 901)
            assert agent_data["cpu_percent"] is None
            assert agent_data["memory_rss_bytes"] is None
        finally:
            del pa.agents[901]

    def test_load_avg_present_on_unix(self) -> None:
        from sova.monitoring.system_metrics import get_system_metrics

        result = get_system_metrics()
        # On macOS/Linux, load_avg should be a list of 3 floats
        if hasattr(os, "getloadavg"):
            assert result["system"]["load_avg"] is not None
            assert len(result["system"]["load_avg"]) == 3

    @pytest.mark.parametrize("error", [RuntimeError("no psutil"), psutil.AccessDenied(pid=1)])
    def test_a_machine_nothing_can_be_read_from_is_not_available(self, error: Exception) -> None:
        import sova.monitoring.system_metrics as rs

        with patch("psutil.cpu_percent", side_effect=error), patch("psutil.virtual_memory", side_effect=error):
            result = rs.get_system_metrics()
        assert result == {"available": False}
        assert rs._MACHINE_CACHE_KEY not in rs._metrics_cache, "the next poll reads again"

    def test_a_failed_memory_read_keeps_the_kernel_verdict(self) -> None:
        """A start is refused on the kernel level alone, so the payload must still say why (issue #1750)."""
        import sova.monitoring.system_metrics as rs
        from sova.config.models import MemoryGuardConfig
        from sova.utils.memory import KernelPressure

        with (
            patch("psutil.virtual_memory", side_effect=OSError("host_statistics64")),
            patch("sova.utils.memory.read_kernel_pressure", return_value=KernelPressure.CRITICAL),
            patch.object(rs, "_get_memory_guard_config", return_value=MemoryGuardConfig()),
        ):
            result = rs.get_system_metrics()

        assert result["available"] is True
        system = result["system"]
        assert (system["memory_pressure"], system["memory_pressure_reason"]) == ("critical", "system_pressure")
        assert system["kernel_pressure"] == "critical"
        unread = ("memory_total_bytes", "memory_used_bytes", "memory_percent", "memory_available_gb")
        assert [system[key] for key in unread] == [None] * 4
        assert system["cpu_percent"] is not None
        assert rs.get_system_metrics_history()[-1]["memory_percent"] is None

    def test_a_failed_cpu_read_keeps_the_memory_reading(self) -> None:
        from sova.monitoring.system_metrics import get_system_metrics

        with patch("psutil.cpu_percent", side_effect=OSError("host_processor_info")):
            system = get_system_metrics()["system"]
        assert system["cpu_percent"] is None
        assert (system["memory_pressure"], system["memory_percent"]) == ("ok", 25.0)


class TestSystemMetricsRouter:
    def setup_method(self) -> None:
        import sova.monitoring.system_metrics as rs

        rs._metrics_cache.clear()

    @pytest.mark.asyncio
    async def test_system_metrics_endpoint(self, client: AsyncClient) -> None:
        with patch("psutil.swap_memory", side_effect=OSError("vm.swapusage")):
            resp = await client.get("/api/resources/system/metrics")
        assert resp.status_code == 200
        data = resp.json()
        assert data["available"] is True
        assert "agents" in data
        assert "agent_slots" in data
        system = data["system"]
        assert (system["memory_pressure"], system["memory_pressure_reason"]) == ("ok", "none")
        assert (system["kernel_pressure"], system["swap_used_bytes"]) == ("unknown", None), "unreadable swap is null"

    @pytest.mark.asyncio
    async def test_agent_rows_carry_the_pipeline_variant(self, client: AsyncClient, session: AsyncSession) -> None:
        from sova.runs.pool import AgentState, get_project_agents

        async with session.begin():
            # At monitor_ci, a step both pipelines share: only the step history tells the address-review run apart.
            address = TaskRun(
                issue_number="60",
                role="developer",
                status="running",
                project_slug="test",
                current_step="monitor_ci",
                pr_number=7,
            )
            plain = TaskRun(
                issue_number="61", role="developer", status="running", project_slug="test", current_step="develop"
            )
            session.add_all([address, plain])
            await session.flush()
            session.add(StepExecution(task_run_id=address.id, step_name="rebase", status="completed"))
        import sova.monitoring.system_metrics as rs
        from sova.dashboard.services import resource_service

        pa = get_project_agents()
        runs = {address.id: "60", plain.id: "61", 424242: "62"}
        # A cached metrics dict or variant map from an earlier request would hide these agents.
        rs._metrics_cache.clear()
        resource_service._variant_cache.clear()
        try:
            for run_id, issue in runs.items():
                pa.agents[run_id] = AgentState(run_id=run_id, issue=issue, role="developer", process=MagicMock(pid=1))
            resp = await client.get("/api/resources/system/metrics")
        finally:
            for run_id in runs:
                pa.agents.pop(run_id, None)
            rs._metrics_cache.clear()
            resource_service._variant_cache.clear()
        variants = {a["run_id"]: a["pipeline_variant"] for a in resp.json()["agents"]}
        assert variants == {address.id: "address_review", plain.id: "developer", 424242: None}

    @pytest.mark.asyncio
    async def test_an_agent_row_without_an_issue_or_run_id_survives_the_schema(self, client: AsyncClient) -> None:
        """The route validates against ``SystemMetricsResponse``: a command run with no issue (or a row with no run
        id) must come back as null, never turn every poll into a 500."""
        from unittest.mock import patch

        import sova.monitoring.system_metrics as rs

        payload = {
            "available": True,
            "agents": [
                {
                    "run_id": None,
                    "issue": None,
                    "role": "command:integrate-pr",
                    "pipeline_variant": None,
                    "cpu_percent": None,
                    "memory_rss_bytes": None,
                }
            ],
        }
        rs._metrics_cache.clear()
        with patch("sova.monitoring.system_metrics.get_system_metrics", return_value=payload):
            resp = await client.get("/api/resources/system/metrics")
        assert resp.status_code == 200
        row = resp.json()["agents"][0]
        assert (row["run_id"], row["issue"], row["pipeline_variant"]) == (None, None, None)

    @pytest.mark.asyncio
    async def test_active_work_carries_the_variant_the_board_reads(self, session: AsyncSession) -> None:
        """get_active_work() feeds the Work board's running entries: it must pass each run's step history on, which
        is what settles a step both pipelines share, and leave a command run without a developer variant."""
        from sova.dashboard.services.work_service import get_active_work

        async with session.begin():
            address = TaskRun(
                issue_number="70",
                role="developer",
                status="running",
                project_slug="test",
                current_step="monitor_ci",
                pr_number=7,
            )
            plain = TaskRun(
                issue_number="71", role="developer", status="running", project_slug="test", current_step="develop"
            )
            command = TaskRun(
                issue_number="72",
                role="command:integrate-pr",
                status="running",
                project_slug="test",
                current_step="agent",
            )
            session.add_all([address, plain, command])
            await session.flush()
            session.add(StepExecution(task_run_id=address.id, step_name="rebase", status="completed"))
        async with session.begin():
            active = await get_active_work(session)
        variants = {run["id"]: run["pipeline_variant"] for run in active}
        assert variants[address.id] == "address_review"
        assert variants[plain.id] == "developer"
        assert variants[command.id] == "command"

    @pytest.mark.asyncio
    async def test_system_metrics_endpoint_500(self, client: AsyncClient) -> None:
        from unittest.mock import patch

        target = "sova.monitoring.system_metrics.get_system_metrics"
        with patch(target, side_effect=RuntimeError("oops")):
            resp = await client.get("/api/resources/system/metrics")
        assert resp.status_code == 500
        assert resp.json()["detail"] == "Internal error"


class TestSystemMetricsHistory:
    def setup_method(self) -> None:
        import sova.monitoring.system_metrics as rs

        # The machine reading is cached under _MACHINE_CACHE_KEY and appends to the history: start every test without
        # either, so no test depends on what an earlier one (in any order, on any worker) left within the TTL.
        rs._metrics_cache.clear()
        rs._system_metrics_history.clear()

    def teardown_method(self) -> None:
        import sova.monitoring.system_metrics as rs

        rs._metrics_cache.clear()
        rs._system_metrics_history.clear()

    def test_expired_cache_entries_are_evicted(self) -> None:
        import time

        import sova.monitoring.system_metrics as rs

        rs._metrics_cache["other-project"] = (time.monotonic() - rs._METRICS_CACHE_TTL - 1, {})
        rs.get_system_metrics("this-project")
        assert set(rs._metrics_cache) == {"this-project", rs._MACHINE_CACHE_KEY}

    def test_each_hub_project_gets_its_own_cached_answer(self) -> None:
        import sova.monitoring.system_metrics as rs
        from sova.config.context import clear_project_context, set_project_context
        from sova.runs import pool
        from sova.runs.pool import get_project_agents

        agent = MagicMock(run_id=901, issue="1", role="developer", resource_collector=None)
        get_project_agents("cache-alpha").agents[901] = agent
        try:
            set_project_context(Path.cwd(), "cache-alpha")
            alpha = rs.get_system_metrics()
            set_project_context(Path.cwd(), "cache-beta")
            beta = rs.get_system_metrics()
        finally:
            clear_project_context()
            pool._projects.pop("cache-alpha", None)
            pool._projects.pop("cache-beta", None)
            rs._metrics_cache.clear()
        assert [a["run_id"] for a in alpha["agents"]] == [901]
        assert beta["agents"] == []

    def test_hub_projects_polled_within_the_ttl_share_one_machine_reading(self) -> None:
        """Each project caches its own answer, but psutil is read and the history appended once per TTL
        machine-wide: N open project tabs must not fill the sparkline history N times faster."""
        import sova.monitoring.system_metrics as rs

        rs._system_metrics_history.clear()
        with (
            patch.object(rs.psutil, "cpu_percent", wraps=rs.psutil.cpu_percent) as cpu_percent,
            patch.object(rs, "read_memory", wraps=rs.read_memory) as read_memory,
        ):
            try:
                alpha = rs.get_system_metrics("share-alpha")
                beta = rs.get_system_metrics("share-beta")
            finally:
                rs._metrics_cache.clear()
                rs._system_metrics_history.clear()
        assert (cpu_percent.call_count, read_memory.call_count) == (1, 1)
        assert alpha["system"] == beta["system"]

    def test_a_project_answer_expires_with_the_machine_reading_it_reuses(self) -> None:
        """A project polled late in the machine reading's TTL must not serve that reading for another full TTL."""

        import sova.monitoring.system_metrics as rs

        rs.get_system_metrics("stamp-alpha")
        machine_stamp = rs._metrics_cache[rs._MACHINE_CACHE_KEY][0]
        # Age the reading to just inside the TTL, then poll a project that has no cached answer yet.
        rs._metrics_cache[rs._MACHINE_CACHE_KEY] = (
            machine_stamp - rs._METRICS_CACHE_TTL + 0.5,
            rs._metrics_cache[rs._MACHINE_CACHE_KEY][1],
        )
        rs.get_system_metrics("stamp-beta")
        assert rs._metrics_cache["stamp-beta"][0] == rs._metrics_cache[rs._MACHINE_CACHE_KEY][0]

    def test_hub_projects_add_one_history_entry_per_ttl(self) -> None:
        import sova.monitoring.system_metrics as rs

        rs._system_metrics_history.clear()
        try:
            rs.get_system_metrics("share-alpha")
            rs.get_system_metrics("share-beta")
            history = rs.get_system_metrics_history()
        finally:
            rs._metrics_cache.clear()
            rs._system_metrics_history.clear()
        assert len(history) == 1

    def test_history_accumulates(self) -> None:
        import sova.monitoring.system_metrics as rs
        from sova.monitoring.system_metrics import (
            _system_metrics_history,
            get_system_metrics,
            get_system_metrics_history,
        )

        _system_metrics_history.clear()
        for _ in range(3):
            rs._metrics_cache.clear()
            get_system_metrics()

        history = get_system_metrics_history()
        assert len(history) == 3
        for entry in history:
            assert "cpu_percent" in entry
            assert "memory_percent" in entry
            assert "timestamp" in entry

    def test_history_respects_max_size(self) -> None:
        import sova.monitoring.system_metrics as rs
        from sova.monitoring.system_metrics import (
            _SYSTEM_HISTORY_MAX,
            _system_metrics_history,
            get_system_metrics,
            get_system_metrics_history,
        )

        _system_metrics_history.clear()
        for _ in range(_SYSTEM_HISTORY_MAX + 10):
            rs._metrics_cache.clear()
            get_system_metrics()

        history = get_system_metrics_history()
        assert len(history) == _SYSTEM_HISTORY_MAX

    def test_history_empty_initially(self) -> None:
        from sova.monitoring.system_metrics import _system_metrics_history, get_system_metrics_history

        _system_metrics_history.clear()
        history = get_system_metrics_history()
        assert history == []

    def test_history_not_populated_when_psutil_unavailable(self) -> None:
        from unittest.mock import patch

        from sova.monitoring.system_metrics import (
            _system_metrics_history,
            get_system_metrics,
            get_system_metrics_history,
        )

        _system_metrics_history.clear()
        error = RuntimeError("no psutil")
        with patch("psutil.cpu_percent", side_effect=error), patch("psutil.virtual_memory", side_effect=error):
            get_system_metrics()

        history = get_system_metrics_history()
        assert len(history) == 0

    @pytest.mark.asyncio
    async def test_history_endpoint(self, client: AsyncClient) -> None:
        import sova.monitoring.system_metrics as rs
        from sova.monitoring.system_metrics import _system_metrics_history, get_system_metrics

        _system_metrics_history.clear()
        rs._metrics_cache.clear()
        get_system_metrics()
        rs._metrics_cache.clear()
        get_system_metrics()

        resp = await client.get("/api/resources/system/history")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data) == 2
        assert "cpu_percent" in data[0]
        assert "memory_percent" in data[0]

    @pytest.mark.asyncio
    async def test_history_endpoint_500(self, client: AsyncClient) -> None:
        from unittest.mock import patch

        target = "sova.monitoring.system_metrics.get_system_metrics_history"
        with patch(target, side_effect=RuntimeError("oops")):
            resp = await client.get("/api/resources/system/history")
        assert resp.status_code == 500


class TestCapacityEndpoint:
    @pytest.mark.asyncio
    async def test_capacity_returns_recommendation(self, client: AsyncClient, seed_run_with_resources) -> None:
        resp = await client.get("/api/resources/capacity")
        assert resp.status_code == 200
        data = resp.json()
        assert "recommended_max" in data
        assert "current_max" in data
        assert "confidence" in data
        assert "reason" in data

    @pytest.mark.asyncio
    async def test_capacity_500_on_error(self, client: AsyncClient) -> None:
        from unittest.mock import patch

        target = "sova.dashboard.routers.resources.resource_service.get_capacity_recommendation"
        with patch(target, side_effect=RuntimeError("config fail")):
            resp = await client.get("/api/resources/capacity")
        assert resp.status_code == 500
        assert resp.json()["detail"] == "Internal error"


class TestEnergyTotalEndpoint:
    @pytest.mark.asyncio
    async def test_energy_total_returns_data(self, client: AsyncClient) -> None:
        resp = await client.get("/api/resources/energy/total")
        assert resp.status_code == 200
        data = resp.json()
        assert "total_energy_wh" in data
        assert "run_count" in data

    @pytest.mark.asyncio
    async def test_energy_total_with_data(self, client: AsyncClient, session: AsyncSession) -> None:
        """Verify energy total aggregates seeded records."""
        now = datetime.now(timezone.utc)
        run = TaskRun(
            issue_number="200",
            role="developer",
            status="done",
            current_step="complete",
            total_cost_usd=Decimal("1.00"),
            project_slug="test",
            started_at=now - timedelta(hours=1),
            ended_at=now,
        )
        session.add(run)
        await session.flush()

        summary = ResourceSummaryRecord(
            task_run_id=run.id,
            sample_count=5,
            peak_cpu_percent=40.0,
            avg_cpu_percent=25.0,
            peak_memory_rss_bytes=100_000_000,
            peak_memory_vms_bytes=200_000_000,
            peak_num_threads=6,
            energy_wh=0.5,
            co2_grams=0.218,
            chip_name="Apple M2",
            tdp_watts=10.0,
        )
        session.add(summary)
        await session.commit()

        resp = await client.get("/api/resources/energy/total")
        assert resp.status_code == 200
        data = resp.json()
        assert Decimal(data["total_energy_wh"]) > 0
        assert Decimal(data["total_co2_grams"]) > 0
        assert data["run_count"] >= 1

    @pytest.mark.asyncio
    async def test_energy_total_500_on_error(self, client: AsyncClient) -> None:
        from unittest.mock import patch

        target = "sova.dashboard.routers.resources.resource_service.get_total_energy"
        with patch(target, side_effect=RuntimeError("db fail")):
            resp = await client.get("/api/resources/energy/total")
        assert resp.status_code == 500
        assert resp.json()["detail"] == "Internal error"


class TestComputeAndStoreEnergy:
    @pytest.mark.asyncio
    async def test_computes_and_stores(self, session: AsyncSession) -> None:
        """End-to-end: _compute_and_store_energy updates ResourceSummaryRecord."""
        from unittest.mock import patch

        from sova.monitoring.collector import ResourceSummary
        from sova.runs.resource import _compute_and_store_energy

        now = datetime.now(timezone.utc)
        run = TaskRun(
            issue_number="300",
            role="developer",
            status="done",
            current_step="complete",
            total_cost_usd=Decimal("1.00"),
            project_slug="test",
            started_at=now - timedelta(hours=1),
            ended_at=now,
        )
        session.add(run)
        await session.flush()

        summary_rec = ResourceSummaryRecord(
            task_run_id=run.id,
            sample_count=5,
            peak_cpu_percent=40.0,
            avg_cpu_percent=25.0,
            peak_memory_rss_bytes=100_000_000,
            peak_memory_vms_bytes=200_000_000,
            peak_num_threads=6,
        )
        session.add(summary_rec)
        await session.commit()

        summary = ResourceSummary(
            sample_count=5,
            peak_cpu_percent=40.0,
            avg_cpu_percent=25.0,
            peak_memory_rss_bytes=100_000_000,
            peak_memory_vms_bytes=200_000_000,
            total_io_read_bytes=None,
            total_io_write_bytes=None,
            peak_num_threads=6,
        )

        with patch("sova.monitoring.energy.estimate_energy") as mock_est:
            from sova.monitoring.energy import EnergyEstimate

            mock_est.return_value = EnergyEstimate(
                energy_wh=0.5,
                co2_grams=0.218,
                chip_name="Apple M2",
                tdp_watts=10.0,
                duration_seconds=3600.0,
                avg_cpu_percent=25.0,
            )
            await _compute_and_store_energy(run.id, summary, None)

        async with await get_session() as sess:
            from sqlalchemy import select

            rec = await sess.scalar(select(ResourceSummaryRecord).where(ResourceSummaryRecord.task_run_id == run.id))
            assert rec is not None
            assert float(rec.energy_wh) == 0.5
            assert float(rec.co2_grams) == 0.218
            assert rec.chip_name == "Apple M2"
            assert float(rec.tdp_watts) == 10.0

    @pytest.mark.asyncio
    async def test_no_task_run_noop(self) -> None:
        """Missing TaskRun is a no-op."""
        from unittest.mock import patch

        from sova.monitoring.collector import ResourceSummary
        from sova.runs.resource import _compute_and_store_energy

        summary = ResourceSummary(
            sample_count=5,
            peak_cpu_percent=40.0,
            avg_cpu_percent=25.0,
            peak_memory_rss_bytes=100_000_000,
            peak_memory_vms_bytes=200_000_000,
            total_io_read_bytes=None,
            total_io_write_bytes=None,
            peak_num_threads=6,
        )
        with patch("sova.monitoring.energy.estimate_energy") as mock_est:
            await _compute_and_store_energy(99999, summary, None)
            mock_est.assert_not_called()

    @pytest.mark.asyncio
    async def test_a_summary_without_a_cpu_reading_stores_no_estimate(self) -> None:
        """A run that ended before its second sample has no CPU reading, so no energy is estimated from 0.0."""
        from unittest.mock import patch

        from sova.monitoring.collector import ResourceSummary
        from sova.runs.resource import _compute_and_store_energy

        summary = ResourceSummary(
            sample_count=1,
            peak_cpu_percent=0.0,
            avg_cpu_percent=0.0,
            peak_memory_rss_bytes=100_000_000,
            peak_memory_vms_bytes=200_000_000,
            total_io_read_bytes=None,
            total_io_write_bytes=None,
            peak_num_threads=6,
            cpu_measured=False,
        )
        with (
            patch("sova.runs.resource.get_session") as mock_session,
            patch("sova.monitoring.energy.estimate_energy") as mock_est,
        ):
            await _compute_and_store_energy(1, summary, None)
        mock_session.assert_not_called()
        mock_est.assert_not_called()

    @pytest.mark.asyncio
    async def test_zero_duration_noop(self, session: AsyncSession) -> None:
        """Zero-duration estimate returns None, no DB update."""
        from sova.monitoring.collector import ResourceSummary
        from sova.runs.resource import _compute_and_store_energy

        now = datetime.now(timezone.utc)
        run = TaskRun(
            issue_number="301",
            role="developer",
            status="done",
            current_step="complete",
            total_cost_usd=Decimal("0.10"),
            project_slug="test",
            started_at=now,
            ended_at=now,  # zero duration
        )
        session.add(run)
        await session.flush()

        summary_rec = ResourceSummaryRecord(
            task_run_id=run.id,
            sample_count=1,
            peak_cpu_percent=10.0,
            avg_cpu_percent=5.0,
            peak_memory_rss_bytes=50_000_000,
            peak_memory_vms_bytes=100_000_000,
            peak_num_threads=3,
        )
        session.add(summary_rec)
        await session.commit()

        summary = ResourceSummary(
            sample_count=1,
            peak_cpu_percent=10.0,
            avg_cpu_percent=5.0,
            peak_memory_rss_bytes=50_000_000,
            peak_memory_vms_bytes=100_000_000,
            total_io_read_bytes=None,
            total_io_write_bytes=None,
            peak_num_threads=3,
        )
        await _compute_and_store_energy(run.id, summary, None)

        async with await get_session() as sess:
            from sqlalchemy import select

            rec = await sess.scalar(select(ResourceSummaryRecord).where(ResourceSummaryRecord.task_run_id == run.id))
            assert rec is not None
            assert rec.energy_wh is None


class TestSummaryToDictEnergy:
    @pytest.mark.asyncio
    async def test_includes_energy_fields(self, session: AsyncSession) -> None:
        from sova.dashboard.services.resource_service import _summary_to_dict

        now = datetime.now(timezone.utc)
        run = TaskRun(
            issue_number="400",
            role="developer",
            status="done",
            current_step="complete",
            total_cost_usd=Decimal("1.00"),
            project_slug="test",
            started_at=now - timedelta(hours=1),
            ended_at=now,
        )
        session.add(run)
        await session.flush()

        summary = ResourceSummaryRecord(
            task_run_id=run.id,
            sample_count=5,
            peak_cpu_percent=40.0,
            avg_cpu_percent=25.0,
            peak_memory_rss_bytes=100_000_000,
            peak_memory_vms_bytes=200_000_000,
            peak_num_threads=6,
            energy_wh=0.5,
            co2_grams=0.218,
            chip_name="Apple M2",
            tdp_watts=10.0,
        )
        session.add(summary)
        await session.commit()

        d = _summary_to_dict(summary)
        assert d["energy_wh"] == 0.5
        assert d["co2_grams"] == 0.218
        assert d["chip_name"] == "Apple M2"
        assert d["tdp_watts"] == 10.0

    @pytest.mark.asyncio
    async def test_excludes_energy_when_none(self, session: AsyncSession) -> None:
        from sova.dashboard.services.resource_service import _summary_to_dict

        now = datetime.now(timezone.utc)
        run = TaskRun(
            issue_number="401",
            role="triage",
            status="done",
            current_step="complete",
            total_cost_usd=Decimal("0.10"),
            project_slug="test",
            started_at=now - timedelta(minutes=5),
            ended_at=now,
        )
        session.add(run)
        await session.flush()

        summary = ResourceSummaryRecord(
            task_run_id=run.id,
            sample_count=2,
            peak_cpu_percent=10.0,
            avg_cpu_percent=5.0,
            peak_memory_rss_bytes=50_000_000,
            peak_memory_vms_bytes=100_000_000,
            peak_num_threads=3,
        )
        session.add(summary)
        await session.commit()

        d = _summary_to_dict(summary)
        assert "energy_wh" not in d
        assert "co2_grams" not in d
        assert "chip_name" not in d


class TestCrossProjectRouter:
    @pytest.mark.asyncio
    async def test_cross_project_endpoint(self, client: AsyncClient) -> None:
        resp = await client.get("/api/resources/cross-project")
        assert resp.status_code == 200

    @pytest.mark.asyncio
    async def test_cross_project_endpoint_500(self, client: AsyncClient) -> None:
        from unittest.mock import patch

        target = "sova.dashboard.routers.resources.resource_service.get_cross_project_metrics"
        with patch(target, side_effect=RuntimeError("oops")):
            resp = await client.get("/api/resources/cross-project")
        assert resp.status_code == 500

    @pytest.mark.asyncio
    async def test_a_single_project_dashboard_never_takes_the_hub_path_even_with_a_slug_in_context(
        self, client: AsyncClient
    ) -> None:
        from unittest.mock import patch

        target = "sova.dashboard.routers.resources.resource_service.get_cross_project_metrics"
        with (
            patch(target, return_value={}) as service,
            patch("sova.dashboard.routers.resources.get_project_slug", return_value="alpha"),
        ):
            resp = await client.get("/api/resources/cross-project")
        assert resp.status_code == 200
        assert service.call_args.args[1] is None


class TestCo2GramsColumn:
    """Regression tests for co2_grams column missing from migration 017."""

    @pytest.mark.asyncio
    async def test_co2_grams_persists_and_round_trips(self, session: AsyncSession) -> None:
        """co2_grams must persist through ORM write and read."""
        run = TaskRun(
            issue_number="500",
            role="developer",
            status="done",
            current_step="complete",
            project_slug="test",
        )
        session.add(run)
        await session.flush()

        summary = ResourceSummaryRecord(
            task_run_id=run.id,
            sample_count=5,
            peak_cpu_percent=40.0,
            avg_cpu_percent=20.0,
            peak_memory_rss_bytes=100_000_000,
            peak_memory_vms_bytes=200_000_000,
            total_io_read_bytes=0,
            total_io_write_bytes=0,
            peak_num_threads=4,
            energy_wh=Decimal("0.0025"),
            co2_grams=Decimal("1.09"),
            chip_name="Apple M2",
            tdp_watts=Decimal("15.0"),
        )
        session.add(summary)
        await session.commit()

        from sqlalchemy import select as sa_select

        refreshed = await session.scalar(
            sa_select(ResourceSummaryRecord).where(ResourceSummaryRecord.task_run_id == run.id)
        )
        assert refreshed is not None
        assert float(refreshed.co2_grams) == pytest.approx(1.09, rel=1e-3)
        assert float(refreshed.energy_wh) == pytest.approx(0.0025, rel=1e-3)
        assert refreshed.chip_name == "Apple M2"

    @pytest.mark.asyncio
    async def test_summary_to_dict_includes_co2_grams(self, session: AsyncSession) -> None:
        """_summary_to_dict must include co2_grams in its output when energy_wh is set."""
        from sova.dashboard.services.resource_service import _summary_to_dict

        run = TaskRun(
            issue_number="501",
            role="developer",
            status="done",
            current_step="complete",
            project_slug="test",
        )
        session.add(run)
        await session.flush()

        summary = ResourceSummaryRecord(
            task_run_id=run.id,
            sample_count=3,
            peak_cpu_percent=30.0,
            avg_cpu_percent=15.0,
            peak_memory_rss_bytes=50_000_000,
            peak_memory_vms_bytes=100_000_000,
            total_io_read_bytes=0,
            total_io_write_bytes=0,
            peak_num_threads=2,
            energy_wh=Decimal("0.001"),
            co2_grams=Decimal("0.436"),
            chip_name="Apple M3",
            tdp_watts=Decimal("20.0"),
        )
        session.add(summary)
        await session.commit()

        d = _summary_to_dict(summary)
        assert "energy_wh" in d
        assert "co2_grams" in d
        assert d["co2_grams"] == pytest.approx(0.436, rel=1e-3)
        assert d["chip_name"] == "Apple M3"
        assert d["tdp_watts"] == pytest.approx(20.0, rel=1e-3)

    @pytest.mark.asyncio
    async def test_summary_to_dict_omits_energy_fields_when_null(self, session: AsyncSession) -> None:
        """_summary_to_dict must omit energy fields entirely when energy_wh is None."""
        from sova.dashboard.services.resource_service import _summary_to_dict

        run = TaskRun(
            issue_number="502",
            role="developer",
            status="done",
            current_step="complete",
            project_slug="test",
        )
        session.add(run)
        await session.flush()

        summary = ResourceSummaryRecord(
            task_run_id=run.id,
            sample_count=2,
            peak_cpu_percent=10.0,
            avg_cpu_percent=5.0,
            peak_memory_rss_bytes=20_000_000,
            peak_memory_vms_bytes=40_000_000,
            total_io_read_bytes=0,
            total_io_write_bytes=0,
            peak_num_threads=1,
        )
        session.add(summary)
        await session.commit()

        d = _summary_to_dict(summary)
        assert "energy_wh" not in d
        assert "co2_grams" not in d
        assert "chip_name" not in d


class TestCpuRenderingInTheClient:
    """An agent's CPU (percent of one core, unbounded) is shown as cores; the system line is a share of the machine."""

    _STATIC = Path(__file__).parent.parent / "sova" / "dashboard" / "static"
    _TEMPLATES = Path(__file__).parent.parent / "sova" / "dashboard" / "templates"

    @staticmethod
    def _format(values: list[float | None], name: str = "formatCpuCores") -> list[str]:
        import json
        import shutil
        import subprocess

        if shutil.which("node") is None:
            if os.environ.get("CI"):
                pytest.fail(f"node is required in CI: {name} is evaluated with node")
            pytest.skip("node is not installed")
        # Pass the path, not the source: the core is larger than Linux's 128 KiB per-argument limit (E2BIG).
        app_js = str(core_js_bundle())
        script = (
            "const src = require('fs').readFileSync(process.argv[1], 'utf8');\n"
            "const name = process.argv[3];\n"
            "const start = src.indexOf('function ' + name + '(');\n"
            "const body = src.slice(start, src.indexOf('\\n}\\n', start) + 2);\n"
            "const fn = new Function(body + '; return ' + name + ';')();\n"
            "console.log(JSON.stringify(JSON.parse(process.argv[2]).map((v) => fn(v))));\n"
        )
        result = subprocess.run(
            ["node", "-e", script, app_js, json.dumps(values), name],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        return json.loads(result.stdout)

    def test_null_is_a_placeholder_not_zero_or_nan(self) -> None:
        assert self._format([None]) == ["--"]
        assert self._format([None], "formatCpuPercent") == ["--"]

    def test_zero_is_a_measured_reading(self) -> None:
        assert self._format([0]) == ["0.00 cores"]

    def test_a_multi_core_tree_is_shown_as_several_cores(self) -> None:
        assert self._format([250.04, 1400, 100, 99.96]) == ["2.5 cores", "14.0 cores", "1.0 cores", "1.0 cores"]

    def test_under_one_core_keeps_two_decimals(self) -> None:
        assert self._format([45, 1.4]) == ["0.45 cores", "0.01 cores"]

    def test_a_barely_busy_agent_is_not_shown_as_idle(self) -> None:
        assert self._format([0.4]) == ["<0.01 cores"]

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (None, "--"),
            ("n/a", "--"),
            (0, "idle"),
            (0.4, "idle"),
            (0.5, "idle"),
            (0.99, "idle"),
            (0.995, "idle"),
            (1, "0.01"),
            (45, "0.45"),
            (250.04, "2.5"),
        ],
    )
    def test_the_popup_rows_show_a_bare_number_or_idle(self, value: float | None, expected: str) -> None:
        assert self._format([value], "formatCpuCoresValue") == [expected]

    @staticmethod
    def _widget_call(expression: str, *, hub: bool = False) -> object:
        """Evaluate *expression* inside resource-widget.js's Machine-section helpers with node.

        The script slices the helpers (``machineProjects`` to ``agentLabel``) out of the widget source, failing with a
        message naming the marker when one is renamed or moved, and runs them with ``isHub()`` answering *hub*.
        """
        import json
        import shutil
        import subprocess

        if shutil.which("node") is None:
            if os.environ.get("CI"):
                pytest.fail("node is required in CI: the Machine section's helpers are evaluated with node")
            pytest.skip("node is not installed")
        widget = TestCpuRenderingInTheClient._STATIC / "js" / "components" / "resource-widget.js"
        script = (
            "const src = require('fs').readFileSync(process.argv[1], 'utf8');\n"
            "const first = 'function machineProjects(';\n"
            "const last = 'function agentLabel(';\n"
            "const start = src.indexOf(first);\n"
            "const end = src.indexOf(last, start);\n"
            "if (start < 0 || end < 0) {\n"
            "  throw new Error('resource-widget.js lost the marker ' + (start < 0 ? first : last));\n"
            "}\n"
            "const body = src.slice(start, end);\n"
            "const run = new Function('isHub', body + '; return ' + process.argv[2] + ';');\n"
            "console.log(JSON.stringify(run(() => process.argv[3] === 'hub')));\n"
        )
        result = subprocess.run(
            ["node", "-e", script, str(widget), expression, "hub" if hub else "single"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)

    @classmethod
    def _machine_rows(cls, projects: list[dict]) -> list[dict]:
        import json

        return cls._widget_call(f"machineProjectRows({json.dumps(projects)})")  # type: ignore[return-value]

    @staticmethod
    def _project(name: str, used: int) -> dict:
        return {"project_name": name, "agent_slots": {"used": used, "max": 8}}

    def test_a_single_idle_project_keeps_its_own_name(self) -> None:
        assert self._machine_rows([self._project("idle-a", 0)]) == [{"label": "idle-a", "agents": 0}]

    def test_a_small_hub_lists_every_project_by_name_busy_first(self) -> None:
        projects = [self._project("zeta", 0), self._project("alpha", 0), self._project("busy", 2)]
        assert self._machine_rows(projects) == [
            {"label": "busy", "agents": 2},
            {"label": "alpha", "agents": 0},
            {"label": "zeta", "agents": 0},
        ]

    def test_exactly_the_cap_plus_one_projects_are_all_named(self) -> None:
        projects = [self._project(f"p{i}", 0) for i in range(5)]
        assert [r["label"] for r in self._machine_rows(projects)] == ["p0", "p1", "p2", "p3", "p4"]

    def test_one_project_over_that_folds_the_overflow_into_one_idle_row(self) -> None:
        projects = [self._project("busy", 1)] + [self._project(f"idle-{i}", 0) for i in range(5)]
        assert self._machine_rows(projects) == [
            {"label": "busy", "agents": 1},
            {"label": "5 more idle projects", "agents": 0},
        ]

    def test_a_hub_of_only_idle_projects_over_the_cap_says_how_many(self) -> None:
        projects = [self._project(f"idle-{i}", 0) for i in range(6)]
        assert self._machine_rows(projects) == [{"label": "6 idle projects", "agents": 0}]

    def test_a_single_leftover_project_is_singular(self) -> None:
        projects = [self._project(f"busy-{i}", i + 1) for i in range(5)] + [self._project("idle", 0)]
        rows = self._machine_rows(projects)
        assert rows[-1] == {"label": "2 more projects", "agents": 1 + 0}

    def test_exactly_four_busy_projects_and_one_idle_are_all_named(self) -> None:
        projects = [self._project(f"busy-{i}", i + 1) for i in range(4)] + [self._project("idle", 0)]
        assert [r["label"] for r in self._machine_rows(projects)] == ["busy-3", "busy-2", "busy-1", "busy-0", "idle"]

    def test_a_large_registry_keeps_the_machine_section_at_five_project_rows(self) -> None:
        """The popup's height must not grow with the hub's registry (no scrollbar at the agent limit)."""
        projects = [self._project(f"busy-{i}", i) for i in range(1, 9)]
        projects += [self._project(f"idle-{i}", 0) for i in range(30)]

        rows = self._machine_rows(projects)

        assert len(rows) == 5
        assert [r["label"] for r in rows[:4]] == ["busy-8", "busy-7", "busy-6", "busy-5"]
        # The fifth row counts every other project, idle or busy, with the busy ones' agents.
        assert rows[4] == {"label": "34 more projects", "agents": 1 + 2 + 3 + 4}

    def test_a_hub_whose_own_project_is_missing_still_lists_the_siblings(self) -> None:
        """The hub reader answers ``this_project: null`` when the requesting project is skipped."""
        data = {"this_project": None, "other_projects": [self._project("beta", 1)]}
        import json

        assert self._widget_call(f"machineProjects({json.dumps(data)})", hub=True) == data["other_projects"]
        assert self._widget_call(f"machineProjects({json.dumps(data)})", hub=False) == data["other_projects"]

    def test_the_load_row_stays_hidden_when_the_machine_reports_no_load_average(self) -> None:
        """Windows has no ``os.getloadavg``: the payload's ``load_avg`` is null and the row must not print it."""
        widget = (self._STATIC / "js" / "components" / "resource-widget.js").read_text(encoding="utf-8")
        assert "if (sys.load_avg) {" in widget
        assert "loadRow.classList.add('hidden');" in widget
        assert 'id="rw-load-row" class="flex items-center justify-between hidden"' in (
            self._TEMPLATES / "base.html"
        ).read_text(encoding="utf-8")

    @staticmethod
    def _memory_view(samples: list[dict]) -> list[dict]:
        """Draw each ``system`` sample in turn into base.html's own rows, as the widget's poll does, with node."""
        import json
        import subprocess

        require_node("node is required to draw the resource popup's memory rows")
        static = TestCpuRenderingInTheClient._STATIC
        base = (TestCpuRenderingInTheClient._TEMPLATES / "base.html").read_text(encoding="utf-8")
        rows = base[base.index('<div id="rw-pressure-row"') : base.index('<div id="rw-load-row"')]
        script = (
            "const { Document } = require(process.argv[1]);\n"
            "const doc = new Document();\n"
            "doc.body.innerHTML = process.argv[3];\n"
            "const src = require('fs').readFileSync(process.argv[2], 'utf8');\n"
            "const body = src.slice(src.indexOf('  var DOT_CLASSES ='), src.indexOf('  function updatePanel('));\n"
            "const setText = (id, text) => { doc.getElementById(id).textContent = text; };\n"
            "const run = new Function('document', 'setText',\n"
            "  body + '; return { draw: updateMemoryRows, dot: machineDotClass };')(doc, setText);\n"
            "const row = (name) => {\n"
            "  const val = doc.getElementById(`rw-${name}-val`);\n"
            "  const shown = !doc.getElementById(`rw-${name}-row`).classList.contains('hidden');\n"
            "  return [shown, val.textContent, val.className];\n"
            "};\n"
            "console.log(JSON.stringify(JSON.parse(process.argv[4]).map((sys) => {\n"
            "  run.draw(sys);\n"
            "  const dot = run.dot(sys).replace('resource-dot-', '');\n"
            "  return { dot, pressure: row('pressure'), swap: row('swap') };\n"
            "})));\n"
        )
        result = subprocess.run(
            [
                "node",
                "-e",
                script,
                str(Path(__file__).parent / "fixtures" / "fake_dom.cjs"),
                str(static / "js" / "components" / "resource-widget.js"),
                rows,
                json.dumps(samples),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)

    def test_the_pressure_and_swap_rows_follow_each_sample(self) -> None:
        """A level or swap that becomes unreadable hides its row again, and a zero swap is a reading."""
        gb = 1024**3
        views = self._memory_view(
            [
                {"kernel_pressure": "normal", "swap_used_bytes": int(3.24 * gb)},
                {"kernel_pressure": "warning", "swap_used_bytes": 0},
                {"kernel_pressure": "critical", "swap_used_bytes": 0},
                {"kernel_pressure": "unknown", "swap_used_bytes": None},
            ]
        )
        assert [v["pressure"] for v in views] == [
            [True, "Normal", "text-xs text-accent-green"],
            [True, "Warning", "text-xs text-accent-yellow"],
            [True, "Critical", "text-xs text-accent-red"],
            [False, "--", "text-xs"],
        ]
        assert [v["swap"][:2] for v in views] == [[True, "3.2 GB"], [True, "0.0 GB"], [True, "0.0 GB"], [False, "--"]]

    @pytest.mark.parametrize(
        ("cpu", "verdict", "kernel", "dot"),
        [
            (None, "ok", "unknown", "green"),
            (59.9, "ok", "normal", "green"),
            (60, "ok", "normal", "yellow"),
            (85, "ok", "normal", "red"),
            (10, "warning", "normal", "yellow"),
            (10, "critical", "unknown", "red"),
            (10, "ok", "warning", "yellow"),
            (10, "ok", "critical", "red"),
            (90, "warning", "warning", "red"),
        ],
    )
    def test_the_dot_shows_the_worst_of_cpu_load_and_memory_pressure(
        self, cpu: float | None, verdict: str, kernel: str, dot: str
    ) -> None:
        sample = {"cpu_percent": cpu, "memory_pressure": verdict, "kernel_pressure": kernel}
        assert self._memory_view([sample])[0]["dot"] == dot

    def test_the_popup_panel_has_a_viewport_guard_and_no_fixed_height(self) -> None:
        """The panel is as tall as its content: only the documented viewport guard may cap it."""
        css = re.sub(r"/\*.*?\*/", "", (self._STATIC / "style.css").read_text(encoding="utf-8"), flags=re.DOTALL)
        rule = re.search(r"\n\.resource-widget-panel\s*\{([^}]*)\}", css)
        assert rule is not None
        body = rule.group(1)
        assert re.findall(r"(?<![-\w])(?:max-)?height\s*:", body) == ["max-height:"]
        assert "max-height: calc(100vh - 5rem);" in body
        assert not re.search(r"(?<![-\w])height\s*:", body)

    def test_the_system_line_stays_a_percent_of_the_machine(self) -> None:
        assert self._format([50.54, 0], "formatCpuPercent") == ["50.5%", "0.0%"]

    def test_the_pages_format_cpu_through_the_shared_helpers(self) -> None:
        widget = (self._STATIC / "js" / "components" / "resource-widget.js").read_text(encoding="utf-8")
        run_detail = page_source("run_detail")
        assert "formatCpuPercent(sys.cpu_percent)" in widget
        assert widget.count("formatCpuPercent(") == 1
        assert "formatCpuCoresValue(a.cpu_percent)" in widget
        assert ">CPU (cores)</th>" in (self._TEMPLATES / "base.html").read_text(encoding="utf-8")
        assert "formatCpuCores(totals.total_agent_cpu_percent)" in widget
        assert "formatCpuCores(s.peak_cpu_percent)" in run_detail
        assert "formatCpuCores(s.avg_cpu_percent)" in run_detail
        assert "formatCpuPercent(" not in run_detail
        # No clamp to one core anywhere a CPU value is drawn or formatted.
        assert not re.search(r"Math\.min\([^)]*cpu[^)]*100", widget + run_detail)

    def test_the_run_chart_skips_a_null_sample_instead_of_plotting_nan(self) -> None:
        run_detail = page_source("run_detail")
        assert "s.cpu_percent != null ? parseFloat(s.cpu_percent) / 100 : null" in run_detail
        assert "if (vals[j] === null)" in run_detail
