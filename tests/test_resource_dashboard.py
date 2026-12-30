"""Tests for resource monitoring dashboard service and API router."""

from __future__ import annotations

import os
import re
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

    def test_downsample_zero_limit_raises(self) -> None:
        from sova.dashboard.services.resource_service import _downsample

        with pytest.raises(ValueError, match="limit must be positive"):
            _downsample(list(range(10)), 0)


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


class TestWorkHistoryHelpers:
    def test_resolve_variant_researcher(self) -> None:
        from sova.dashboard.services.work_service import _resolve_variant

        result = _resolve_variant({"research", "spec"}, None, "researcher", None)
        assert result == "researcher"

    def test_resolve_variant_developer_fallback(self) -> None:
        from sova.dashboard.services.work_service import _resolve_variant

        result = _resolve_variant({"develop", "commit"}, "develop", "developer", None)
        assert result == "developer"


class TestRunToDict:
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


class TestEnergyTotalEndpoint:
    @pytest.mark.asyncio
    async def test_energy_total_returns_data(self, client: AsyncClient) -> None:
        resp = await client.get("/api/resources/energy/total")
        assert resp.status_code == 200
        data = resp.json()
        assert "total_energy_wh" in data
        assert "run_count" in data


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


class TestCrossProjectRouter:
    @pytest.mark.asyncio
    async def test_cross_project_endpoint(self, client: AsyncClient) -> None:
        resp = await client.get("/api/resources/cross-project")
        assert resp.status_code == 200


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
