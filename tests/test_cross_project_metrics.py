"""Tests for cross-project metrics sharing (writer, reader, API)."""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path
from unittest.mock import patch

import pytest
from httpx import ASGITransport, AsyncClient
from structlog.testing import capture_logs

from sova.monitoring.cross_project import (
    MetricsSnapshotWriter,
    _aggregate_totals,
    _empty_totals,
    _read_snapshot,
    _slugify,
    read_cross_project_metrics,
    read_hub_metrics,
)


class TestSlugify:
    def test_basic_path(self) -> None:
        assert _slugify(Path("/home/user/project")) == "home_user_project"

    def test_strips_leading_underscores(self) -> None:
        slug = _slugify(Path("/foo/bar"))
        assert not slug.startswith("_")

    def test_different_paths_different_slugs(self) -> None:
        assert _slugify(Path("/a/b")) != _slugify(Path("/a/c"))


class TestReadSnapshot:
    def test_dead_pid_returns_none(self, tmp_path: Path) -> None:
        snapshot = {
            "timestamp": time.time(),
            "pid": 2_000_000_000,  # PID that certainly does not exist
            "project_name": "dead",
            "project_dir": str(tmp_path / "dead"),
        }
        path = tmp_path / "dead.json"
        path.write_text(json.dumps(snapshot))

        result = _read_snapshot(path, time.time())
        assert result is None

    def test_valid_snapshot(self, tmp_path: Path) -> None:
        snapshot = {
            "timestamp": time.time(),
            "pid": os.getpid(),
            "project_name": "test-project",
            "project_dir": str(tmp_path),
            "dashboard_port": 8111,
            "system": {"cpu_percent": 45.0},
            "agents": [],
            "agent_slots": {"used": 0, "max": 3},
        }
        path = tmp_path / "test.json"
        path.write_text(json.dumps(snapshot))

        result = _read_snapshot(path, time.time())
        assert result is not None
        assert result["project_name"] == "test-project"
        assert result["age_seconds"] >= 0

    def test_stale_snapshot_returns_none(self, tmp_path: Path) -> None:
        snapshot = {
            "timestamp": time.time() - 60,  # 60s old, well past threshold
            "pid": os.getpid(),
            "project_name": "stale",
        }
        path = tmp_path / "stale.json"
        path.write_text(json.dumps(snapshot))

        result = _read_snapshot(path, time.time())
        assert result is None

    def test_non_dict_json_returns_none(self, tmp_path: Path) -> None:
        path = tmp_path / "list.json"
        path.write_text(json.dumps([1, 2, 3]))

        result = _read_snapshot(path, time.time())
        assert result is None

    def test_corrupt_json(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.json"
        path.write_text("{not valid json")

        result = _read_snapshot(path, time.time())
        assert result is None

    def test_missing_timestamp(self, tmp_path: Path) -> None:
        path = tmp_path / "no_ts.json"
        path.write_text(json.dumps({"pid": 1, "project_name": "x"}))

        result = _read_snapshot(path, time.time())
        assert result is None

    def test_nonexistent_file(self, tmp_path: Path) -> None:
        result = _read_snapshot(tmp_path / "ghost.json", time.time())
        assert result is None


class TestReadCrossProjectMetrics:
    def test_no_metrics_dir(self, tmp_path: Path) -> None:
        result = read_cross_project_metrics(
            tmp_path / "proj",
            metrics_dir=tmp_path / "nonexistent",
        )
        assert result["this_project"] is None
        assert result["other_projects"] == []
        assert result["machine_totals"]["project_count"] == 0

    def test_single_project_self(self, tmp_path: Path) -> None:
        metrics_dir = tmp_path / "metrics"
        metrics_dir.mkdir()
        project_dir = tmp_path / "myproject"

        slug = _slugify(project_dir)
        snapshot = {
            "timestamp": time.time(),
            "pid": os.getpid(),
            "project_name": "my-project",
            "project_dir": str(project_dir),
            "dashboard_port": 8111,
            "system": {"cpu_percent": 30.0},
            "agents": [{"cpu_percent": 10.0, "memory_rss_bytes": 50_000_000}],
            "agent_slots": {"used": 1, "max": 3},
        }
        (metrics_dir / f"{slug}.json").write_text(json.dumps(snapshot))

        result = read_cross_project_metrics(project_dir, metrics_dir=metrics_dir)
        assert result["this_project"] is not None
        assert result["this_project"]["project_name"] == "my-project"
        assert result["other_projects"] == []
        assert result["machine_totals"]["project_count"] == 1

    def test_multiple_projects(self, tmp_path: Path) -> None:
        metrics_dir = tmp_path / "metrics"
        metrics_dir.mkdir()
        project_a = tmp_path / "project-a"
        project_b = tmp_path / "project-b"

        now = time.time()
        for proj, name, agents_used in [(project_a, "A", 2), (project_b, "B", 1)]:
            slug = _slugify(proj)
            snapshot = {
                "timestamp": now,
                "pid": os.getpid(),
                "project_name": name,
                "project_dir": str(proj),
                "dashboard_port": 8111,
                "system": {},
                "agents": [{"cpu_percent": 20.0, "memory_rss_bytes": 100_000_000}] * agents_used,
                "agent_slots": {"used": agents_used, "max": 3},
            }
            (metrics_dir / f"{slug}.json").write_text(json.dumps(snapshot))

        result = read_cross_project_metrics(project_a, metrics_dir=metrics_dir)
        assert result["this_project"] is not None
        assert len(result["other_projects"]) == 1
        assert result["other_projects"][0]["project_name"] == "B"
        assert result["machine_totals"]["project_count"] == 2
        assert result["machine_totals"]["total_agents_used"] == 3

    def test_stale_entries_filtered(self, tmp_path: Path) -> None:
        metrics_dir = tmp_path / "metrics"
        metrics_dir.mkdir()
        project_dir = tmp_path / "current"

        # Write a stale snapshot for another project
        stale_slug = _slugify(tmp_path / "stale-project")
        stale_snapshot = {
            "timestamp": time.time() - 120,  # very stale
            "pid": 999999999,
            "project_name": "stale",
        }
        (metrics_dir / f"{stale_slug}.json").write_text(json.dumps(stale_snapshot))

        result = read_cross_project_metrics(project_dir, metrics_dir=metrics_dir)
        assert result["other_projects"] == []


class TestReadHubMetrics:
    """A hub answers from its registered projects and in-memory pools, never from snapshot files."""

    def setup_method(self) -> None:
        from sova.monitoring import cross_project

        cross_project._idle_limit_cache.clear()

    def teardown_method(self) -> None:
        from sova.monitoring import cross_project

        cross_project._idle_limit_cache.clear()

    @staticmethod
    def _pool(*issues: str, max_concurrent: int = 3):
        from unittest.mock import MagicMock

        from sova.runs.pool import AgentState, ProjectAgents

        pa = ProjectAgents(max_concurrent=max_concurrent)
        for run_id, issue in enumerate(issues, start=1):
            pa.agents[run_id] = AgentState(run_id=run_id, issue=issue, role="developer", process=MagicMock())
        return pa

    def _read(self, registered: dict[str, str], pools: dict, current: str = "alpha") -> dict:
        from types import SimpleNamespace

        def _load(path: Path) -> SimpleNamespace:
            if path.name == "broken":
                raise ValueError("bad config")
            return SimpleNamespace(max_parallel_agents=4)

        with (
            patch("sova.monitoring.cross_project.list_projects", return_value=registered),
            patch("sova.monitoring.cross_project.list_all_pools", return_value=pools),
            patch("sova.monitoring.cross_project.load_config", side_effect=_load),
        ):
            return read_hub_metrics(current)

    def test_lists_every_usable_project_with_its_agent_count(self, tmp_path: Path) -> None:
        for name in ("alpha", "beta", "idle", "broken"):
            (tmp_path / name).mkdir()
        registered = {slug: str(tmp_path / slug) for slug in ("alpha", "beta", "idle", "broken")}
        registered["gone"] = str(tmp_path / "gone")

        result = self._read(registered, {"alpha": self._pool("1", "2"), "beta": self._pool("3")})

        assert result["this_project"]["project_name"] == "alpha"
        assert result["this_project"]["agent_slots"] == {"used": 2, "max": 3}
        assert [a["issue"] for a in result["this_project"]["agents"]] == ["1", "2"]
        others = {p["project_name"]: p["agent_slots"] for p in result["other_projects"]}
        # A project with no pool yet still appears, with its configured limit; a missing or unloadable one is skipped.
        assert others == {"beta": {"used": 1, "max": 3}, "idle": {"used": 0, "max": 4}}
        totals = result["machine_totals"]
        assert (totals["project_count"], totals["total_agents_used"], totals["total_agents_max"]) == (3, 3, 10)

    def test_a_live_pool_is_listed_even_when_its_config_no_longer_loads(self, tmp_path: Path) -> None:
        (tmp_path / "broken").mkdir()

        result = self._read({"broken": str(tmp_path / "broken")}, {"broken": self._pool("7")}, current="broken")

        assert result["this_project"]["agent_slots"] == {"used": 1, "max": 3}
        assert [a["issue"] for a in result["this_project"]["agents"]] == ["7"]
        assert result["machine_totals"]["total_agents_used"] == 1

    def test_a_single_project_hub_reports_that_project(self, tmp_path: Path) -> None:
        (tmp_path / "alpha").mkdir()

        result = self._read({"alpha": str(tmp_path / "alpha")}, {})

        assert result["this_project"]["agent_slots"] == {"used": 0, "max": 4}
        assert result["other_projects"] == []
        assert result["machine_totals"]["project_count"] == 1

    def test_repeated_polls_load_an_idle_project_config_once_per_ttl(self, tmp_path: Path) -> None:
        """Every open hub tab polls: an idle project's limit, and a broken config's failure, are remembered."""
        from types import SimpleNamespace

        for name in ("idle", "broken"):
            (tmp_path / name).mkdir()
        registered = {slug: str(tmp_path / slug) for slug in ("idle", "broken")}
        calls: list[str] = []

        def _load(path: Path) -> SimpleNamespace:
            calls.append(path.name)
            if path.name == "broken":
                raise ValueError("bad config")
            return SimpleNamespace(max_parallel_agents=4)

        with (
            patch("sova.monitoring.cross_project.list_projects", return_value=registered),
            patch("sova.monitoring.cross_project.list_all_pools", return_value={}),
            patch("sova.monitoring.cross_project.load_config", side_effect=_load),
        ):
            first = read_hub_metrics("idle")
            second = read_hub_metrics("idle")

        assert sorted(calls) == ["broken", "idle"]
        assert first == second
        assert first["this_project"]["agent_slots"] == {"used": 0, "max": 4}
        assert first["other_projects"] == []

    def test_a_skipped_current_project_leaves_this_project_none(self, tmp_path: Path) -> None:
        """The requesting project can be missing or unloadable too: the siblings and totals are still reported."""
        for name in ("alpha", "broken"):
            (tmp_path / name).mkdir()
        registered = {"alpha": str(tmp_path / "alpha"), "broken": str(tmp_path / "broken")}
        registered["gone"] = str(tmp_path / "gone")

        for current in ("broken", "gone"):
            result = self._read(registered, {"alpha": self._pool("1")}, current=current)

            assert result["this_project"] is None
            assert [p["project_name"] for p in result["other_projects"]] == ["alpha"]
            totals = result["machine_totals"]
            assert (totals["project_count"], totals["total_agents_used"], totals["total_agents_max"]) == (1, 1, 3)

    def test_projects_in_same_named_directories_are_shown_by_slug(self, tmp_path: Path) -> None:
        (tmp_path / "work" / "api").mkdir(parents=True)
        (tmp_path / "oss" / "api").mkdir(parents=True)
        (tmp_path / "web").mkdir()
        registered = {
            "work-api": str(tmp_path / "work" / "api"),
            "oss-api": str(tmp_path / "oss" / "api"),
            "web": str(tmp_path / "web"),
        }

        result = self._read(registered, {}, current="web")

        assert result["this_project"]["project_name"] == "web"
        assert sorted(p["project_name"] for p in result["other_projects"]) == ["oss-api", "work-api"]

    def test_a_skipped_project_does_not_force_a_slug_on_a_live_one_of_the_same_name(self, tmp_path: Path) -> None:
        (tmp_path / "work" / "api").mkdir(parents=True)
        registered = {"work-api": str(tmp_path / "work" / "api"), "gone-api": str(tmp_path / "gone" / "api")}

        result = self._read(registered, {}, current="work-api")

        assert result["this_project"]["project_name"] == "api"

    def test_a_failed_idle_config_is_retried_after_the_ttl(self, tmp_path: Path) -> None:
        from types import SimpleNamespace

        from sova.monitoring import cross_project

        (tmp_path / "flaky").mkdir()
        registered = {"flaky": str(tmp_path / "flaky")}
        outcomes: list[Exception | SimpleNamespace] = [ValueError("bad config"), SimpleNamespace(max_parallel_agents=5)]

        def _load(_path: Path) -> SimpleNamespace:
            outcome = outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        with (
            patch("sova.monitoring.cross_project.list_projects", return_value=registered),
            patch("sova.monitoring.cross_project.list_all_pools", return_value={}),
            patch("sova.monitoring.cross_project.load_config", side_effect=_load),
        ):
            assert read_hub_metrics("flaky")["this_project"] is None
            # Within the TTL the remembered failure answers: the config is not loaded again.
            assert read_hub_metrics("flaky")["this_project"] is None
            assert len(outcomes) == 1
            # Age the remembered failure past the TTL (patching time.monotonic would reach every caller of it).
            key = ("flaky", registered["flaky"])
            stamp, limit = cross_project._idle_limit_cache[key]
            cross_project._idle_limit_cache[key] = (stamp - cross_project._IDLE_LIMIT_TTL - 1, limit)
            fixed = read_hub_metrics("flaky")

        assert fixed["this_project"]["agent_slots"] == {"used": 0, "max": 5}
        assert outcomes == []

    def test_the_service_routes_a_request_with_a_slug_to_the_hub_reader(self, tmp_path: Path) -> None:
        from sova.dashboard.services.resource_service import get_cross_project_metrics

        with (
            patch("sova.monitoring.cross_project.read_hub_metrics", return_value={"hub": True}) as hub,
            patch("sova.monitoring.cross_project.read_cross_project_metrics", return_value={"hub": False}),
        ):
            assert get_cross_project_metrics(tmp_path, "alpha") == {"hub": True}
            assert get_cross_project_metrics(tmp_path) == {"hub": False}
        hub.assert_called_once_with("alpha")


class TestAggregateTotals:
    def test_empty(self) -> None:
        result = _aggregate_totals([])
        assert result == _empty_totals()

    def test_single_project(self) -> None:
        projects = [
            {
                "agent_slots": {"used": 2, "max": 5},
                "agents": [
                    {"cpu_percent": 30.0, "memory_rss_bytes": 100_000_000},
                    {"cpu_percent": 20.0, "memory_rss_bytes": 80_000_000},
                ],
            }
        ]
        result = _aggregate_totals(projects)
        assert result["project_count"] == 1
        assert result["total_agents_used"] == 2
        assert result["total_agents_max"] == 5
        assert result["total_agent_cpu_percent"] == 50.0
        assert result["total_agent_memory_bytes"] == 180_000_000

    def test_float_memory_values(self) -> None:
        projects = [
            {
                "agent_slots": {"used": 1, "max": 3},
                "agents": [{"cpu_percent": 10.0, "memory_rss_bytes": 50_000_000.5}],
            }
        ]
        result = _aggregate_totals(projects)
        assert result["total_agent_memory_bytes"] == 50_000_000
        assert isinstance(result["total_agent_memory_bytes"], int)

    def test_null_agent_metrics(self) -> None:
        projects = [
            {
                "agent_slots": {"used": 1, "max": 3},
                "agents": [{"cpu_percent": None, "memory_rss_bytes": None}],
            }
        ]
        result = _aggregate_totals(projects)
        # No agent has a CPU reading yet: no total, not a measured 0.0.
        assert result["total_agent_cpu_percent"] is None
        assert result["total_agent_memory_bytes"] == 0


class TestMetricsSnapshotWriter:
    @pytest.mark.asyncio
    async def test_start_creates_dir(self, tmp_path: Path) -> None:
        metrics_dir = tmp_path / "new_metrics"
        writer = MetricsSnapshotWriter(
            project_dir=tmp_path / "proj",
            project_name="test",
            dashboard_port=8111,
            get_metrics_fn=lambda: {"available": True, "system": {}, "agents": [], "agent_slots": {}},
            metrics_dir=metrics_dir,
        )
        writer.start()
        assert metrics_dir.is_dir()
        await writer.stop()

    @pytest.mark.asyncio
    async def test_start_writes_initial_snapshot(self, tmp_path: Path) -> None:
        metrics_dir = tmp_path / "metrics"
        writer = MetricsSnapshotWriter(
            project_dir=tmp_path / "proj",
            project_name="test",
            dashboard_port=8111,
            get_metrics_fn=lambda: {"available": True, "system": {"cpu_percent": 5.0}, "agents": [], "agent_slots": {}},
            metrics_dir=metrics_dir,
        )
        writer.start()
        # Snapshot should exist immediately after start(), before the loop fires
        assert writer._snapshot_path.exists()
        data = json.loads(writer._snapshot_path.read_text())
        assert data["project_name"] == "test"
        await writer.stop()

    @pytest.mark.asyncio
    async def test_stop_cleans_up_file(self, tmp_path: Path) -> None:
        metrics_dir = tmp_path / "metrics"
        writer = MetricsSnapshotWriter(
            project_dir=tmp_path / "proj",
            project_name="test",
            dashboard_port=8111,
            get_metrics_fn=lambda: {"available": True, "system": {}, "agents": [], "agent_slots": {}},
            metrics_dir=metrics_dir,
        )
        writer.start()
        # Manually write a snapshot to verify cleanup
        writer._write_snapshot()
        assert writer._snapshot_path.exists()
        await writer.stop()
        assert not writer._snapshot_path.exists()

    def test_write_snapshot_atomic(self, tmp_path: Path) -> None:
        metrics_dir = tmp_path / "metrics"
        metrics_dir.mkdir()
        writer = MetricsSnapshotWriter(
            project_dir=tmp_path / "proj",
            project_name="test",
            dashboard_port=8111,
            get_metrics_fn=lambda: {
                "available": True,
                "system": {"cpu_percent": 42.0},
                "agents": [],
                "agent_slots": {"used": 0, "max": 3},
            },
            metrics_dir=metrics_dir,
        )
        writer._write_snapshot()
        assert writer._snapshot_path.exists()
        data = json.loads(writer._snapshot_path.read_text())
        assert data["project_name"] == "test"
        assert data["dashboard_port"] == 8111
        assert "timestamp" in data
        assert data["system"]["cpu_percent"] == 42.0

    def test_write_snapshot_unavailable_metrics_skipped(self, tmp_path: Path) -> None:
        metrics_dir = tmp_path / "metrics"
        metrics_dir.mkdir()
        writer = MetricsSnapshotWriter(
            project_dir=tmp_path / "proj",
            project_name="test",
            dashboard_port=8111,
            get_metrics_fn=lambda: {"available": False},
            metrics_dir=metrics_dir,
        )
        writer._write_snapshot()
        assert not writer._snapshot_path.exists()

    @pytest.mark.asyncio
    async def test_permission_error_disables_writer(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        original_mkdir = Path.mkdir

        def failing_mkdir(self_path: Path, *args: object, **kwargs: object) -> None:
            if "metrics" in str(self_path):
                raise PermissionError("mocked permission denied")
            original_mkdir(self_path, *args, **kwargs)

        monkeypatch.setattr(Path, "mkdir", failing_mkdir)
        writer = MetricsSnapshotWriter(
            project_dir=tmp_path / "proj",
            project_name="test",
            dashboard_port=8111,
            metrics_dir=tmp_path / "metrics",
        )
        writer.start()
        assert not writer._enabled
        await writer.stop()

    def test_write_snapshot_disabled_returns_early(self, tmp_path: Path) -> None:
        metrics_dir = tmp_path / "metrics"
        metrics_dir.mkdir()
        writer = MetricsSnapshotWriter(
            project_dir=tmp_path / "proj",
            project_name="test",
            dashboard_port=8111,
            get_metrics_fn=lambda: {"available": True, "system": {}, "agents": [], "agent_slots": {}},
            metrics_dir=metrics_dir,
        )
        writer._enabled = False
        writer._write_snapshot()
        assert not writer._snapshot_path.exists()

    def test_write_snapshot_no_get_metrics_fn_uses_fallback(self, tmp_path: Path) -> None:
        metrics_dir = tmp_path / "metrics"
        metrics_dir.mkdir()
        writer = MetricsSnapshotWriter(
            project_dir=tmp_path / "proj",
            project_name="test",
            dashboard_port=8111,
            get_metrics_fn=None,
            metrics_dir=metrics_dir,
        )
        mock_data = {"available": True, "system": {"cpu_percent": 10.0}, "agents": [], "agent_slots": {}}
        with patch("sova.monitoring.cross_project.get_system_metrics", return_value=mock_data, create=True):
            with patch("sova.monitoring.system_metrics.get_system_metrics", return_value=mock_data):
                writer._write_snapshot()
        assert writer._snapshot_path.exists()
        data = json.loads(writer._snapshot_path.read_text())
        assert data["system"]["cpu_percent"] == 10.0

    def test_write_snapshot_atomic_write_oserror_disables(self, tmp_path: Path) -> None:
        metrics_dir = tmp_path / "metrics"
        metrics_dir.mkdir()
        writer = MetricsSnapshotWriter(
            project_dir=tmp_path / "proj",
            project_name="test",
            dashboard_port=8111,
            get_metrics_fn=lambda: {"available": True, "system": {}, "agents": [], "agent_slots": {}},
            metrics_dir=metrics_dir,
        )
        with patch("sova.monitoring.cross_project.tempfile.mkstemp", side_effect=OSError("disk full")):
            writer._write_snapshot()
        assert not writer._enabled

    def test_write_snapshot_replace_failure_unlink_also_fails(self, tmp_path: Path) -> None:
        metrics_dir = tmp_path / "metrics"
        metrics_dir.mkdir()
        writer = MetricsSnapshotWriter(
            project_dir=tmp_path / "proj",
            project_name="test",
            dashboard_port=8111,
            get_metrics_fn=lambda: {"available": True, "system": {}, "agents": [], "agent_slots": {}},
            metrics_dir=metrics_dir,
        )
        # os.replace raises OSError, cleanup os.unlink also raises OSError
        with (
            patch("sova.monitoring.cross_project.os.replace", side_effect=OSError("replace failed")),
            patch("sova.monitoring.cross_project.os.unlink", side_effect=OSError("unlink failed")),
        ):
            writer._write_snapshot()
        assert not writer._enabled

    def test_write_snapshot_replace_failure_cleans_temp(self, tmp_path: Path) -> None:
        metrics_dir = tmp_path / "metrics"
        metrics_dir.mkdir()
        writer = MetricsSnapshotWriter(
            project_dir=tmp_path / "proj",
            project_name="test",
            dashboard_port=8111,
            get_metrics_fn=lambda: {"available": True, "system": {}, "agents": [], "agent_slots": {}},
            metrics_dir=metrics_dir,
        )
        with patch("sova.monitoring.cross_project.os.replace", side_effect=OSError("replace failed")):
            writer._write_snapshot()
        # Writer should be disabled after OSError
        assert not writer._enabled
        # Temp file should have been cleaned up
        tmp_files = list(metrics_dir.glob("*.tmp"))
        assert len(tmp_files) == 0

    @pytest.mark.asyncio
    async def test_stop_unlink_oserror_suppressed(self, tmp_path: Path) -> None:
        metrics_dir = tmp_path / "metrics"
        metrics_dir.mkdir()
        writer = MetricsSnapshotWriter(
            project_dir=tmp_path / "proj",
            project_name="test",
            dashboard_port=8111,
            get_metrics_fn=lambda: {"available": True, "system": {}, "agents": [], "agent_slots": {}},
            metrics_dir=metrics_dir,
        )
        # Don't start the background task: just test the unlink error path
        with (
            patch("sova.monitoring.cross_project.Path.unlink", side_effect=OSError("perm denied")),
            capture_logs() as logs,
        ):
            await writer.stop()

        # The OSError is swallowed: stop() carries on to its final log line.
        assert [e["event"] for e in logs if e["log_level"] == "info"] == ["cross_project.writer_stopped"]

    @pytest.mark.asyncio
    async def test_write_loop_catches_exception(self, tmp_path: Path) -> None:
        """Verify _write_loop catches exceptions from _write_snapshot and continues."""
        metrics_dir = tmp_path / "metrics"
        metrics_dir.mkdir()
        call_count = 0

        def counting_metrics() -> dict:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise RuntimeError("transient error")
            return {"available": True, "system": {}, "agents": [], "agent_slots": {}}

        writer = MetricsSnapshotWriter(
            project_dir=tmp_path / "proj",
            project_name="test",
            dashboard_port=8111,
            get_metrics_fn=counting_metrics,
            metrics_dir=metrics_dir,
        )

        sleep_count = 0
        original_sleep = asyncio.sleep

        async def mock_sleep(delay: float) -> None:
            nonlocal sleep_count
            sleep_count += 1
            if sleep_count > 3:
                raise asyncio.CancelledError
            await original_sleep(0)  # yield control without waiting

        with patch("sova.monitoring.cross_project.asyncio.sleep", side_effect=mock_sleep):
            task = asyncio.create_task(writer._write_loop())
            try:
                await task
            except asyncio.CancelledError:
                pass

        # Loop survived the RuntimeError on first call and continued
        assert call_count >= 2


@pytest.mark.usefixtures("reset_db_rows")
class TestCrossProjectRouter:
    @pytest.fixture
    async def client(self, dashboard_app):

        app = dashboard_app
        transport = ASGITransport(app=app, raise_app_exceptions=False)
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            yield ac

    @pytest.mark.asyncio
    async def test_cross_project_endpoint(self, client: AsyncClient) -> None:
        resp = await client.get("/api/resources/cross-project")
        assert resp.status_code == 200
        data = resp.json()
        assert "other_projects" in data
        assert "machine_totals" in data
        assert isinstance(data["other_projects"], list)

    @pytest.mark.asyncio
    async def test_a_single_project_dashboard_still_reads_the_snapshots(self, client: AsyncClient) -> None:
        """Only a hub request (one with a slug) takes the hub reader; a single-project dashboard is unchanged."""
        with (
            patch("sova.monitoring.cross_project.read_hub_metrics") as hub,
            patch(
                "sova.monitoring.cross_project.read_cross_project_metrics",
                return_value={"this_project": None, "other_projects": [], "machine_totals": _empty_totals()},
            ) as snapshots,
        ):
            resp = await client.get("/api/resources/cross-project")
        assert resp.status_code == 200
        snapshots.assert_called_once()
        hub.assert_not_called()

    @pytest.mark.asyncio
    async def test_cross_project_endpoint_500_on_error(self, client: AsyncClient) -> None:
        target = "sova.dashboard.routers.resources.resource_service.get_cross_project_metrics"
        with patch(target, side_effect=RuntimeError("oops")):
            resp = await client.get("/api/resources/cross-project")
        assert resp.status_code == 500
        assert resp.json() == {"detail": "Internal error"}


pytestmark = pytest.mark.usefixtures("migrated_db_from_template")
