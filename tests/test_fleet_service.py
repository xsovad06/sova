"""Tests for the fleet insights service."""

from __future__ import annotations

import asyncio
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from sova.config.models import FleetConfig
from sova.db.models import (
    Base,
    FailureRecord,
    StepExecution,
    TaskRun,
)
from sova.oversight.fleet import (
    FleetInsights,
    FleetService,
)

# FleetService also reads TelemetryEvent rows through get_session(), so another file's leftover rows would count here.
pytestmark = pytest.mark.usefixtures("reset_db_rows")


@pytest.fixture(autouse=True)
def _clear_database_url(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent session.py from picking up a global DB URL."""
    monkeypatch.delenv("SOVA_DATABASE_URL", raising=False)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _create_project_db(db_path: Path) -> None:
    """Create a SOVA SQLite database with the full schema at db_path."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{db_path}",
        connect_args={"check_same_thread": False},
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    await engine.dispose()


async def _insert_rows(db_path: Path, rows: list) -> None:
    """Insert ORM model instances into the given database."""
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{db_path}",
        connect_args={"check_same_thread": False},
    )
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with factory() as session:
        for row in rows:
            session.add(row)
        await session.commit()
    await engine.dispose()


def _make_registry(tmp_path: Path, projects: dict[str, Path]) -> None:
    """Write a projects.json registry file."""
    import json

    registry_dir = tmp_path / ".config" / "sova"
    registry_dir.mkdir(parents=True, exist_ok=True)
    data = {slug: str(path) for slug, path in projects.items()}
    (registry_dir / "projects.json").write_text(json.dumps(data))


# ---------------------------------------------------------------------------
# Config model tests
# ---------------------------------------------------------------------------


class TestFleetConfig:
    def test_defaults(self) -> None:
        cfg = FleetConfig()
        assert cfg.cache_ttl_seconds == 300
        assert cfg.query_timeout_seconds == 10

    def test_custom_values(self) -> None:
        cfg = FleetConfig(cache_ttl_seconds=60, query_timeout_seconds=5)
        assert cfg.cache_ttl_seconds == 60
        assert cfg.query_timeout_seconds == 5

    def test_env_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("SOVA_FLEET_CACHE_TTL_SECONDS", "120")
        cfg = FleetConfig()
        assert cfg.cache_ttl_seconds == 120


# ---------------------------------------------------------------------------
# Settings meta tests
# ---------------------------------------------------------------------------


class TestSettingsMeta:
    def test_fleet_group_registered(self) -> None:
        from sova.config.settings_meta import GROUP_ORDER, GROUPS

        assert "fleet" in GROUPS
        assert "fleet" in GROUP_ORDER


# ---------------------------------------------------------------------------
# FleetService tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestFleetServiceMissingDB:
    async def test_db_missing_skips_project(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Project dir exists but no sova.db: project added to skipped list."""
        project_dir = tmp_path / "proj-a"
        project_dir.mkdir()

        monkeypatch.setattr(
            "sova.oversight.fleet.list_projects",
            lambda: {"proj-a": str(project_dir)},
        )
        svc = FleetService(FleetConfig(cache_ttl_seconds=1))
        result = await svc.get_insights()

        assert result.projects_scanned == []
        assert result.projects_skipped == ["proj-a"]


@pytest.mark.asyncio
class TestFleetServiceSingleProject:
    async def test_single_project_basic(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Single project with runs, steps, failures, costs."""
        project_dir = tmp_path / "alpha"
        project_dir.mkdir()
        db_path = project_dir / ".claude" / "sova.db"
        await _create_project_db(db_path)

        # Insert test data
        runs = [
            TaskRun(issue_number="1", role="developer", status="done", total_cost_usd=Decimal("1.50")),
            TaskRun(issue_number="2", role="developer", status="done", total_cost_usd=Decimal("0.75")),
            TaskRun(issue_number="3", role="developer", status="failed", total_cost_usd=Decimal("0.25")),
        ]
        await _insert_rows(db_path, runs)

        steps = [
            StepExecution(task_run_id=1, step_name="develop", status="done"),
            StepExecution(task_run_id=1, step_name="push", status="done"),
            StepExecution(task_run_id=3, step_name="develop", status="failed"),
        ]
        await _insert_rows(db_path, steps)

        failures = [
            FailureRecord(task_run_id=3, step_name="develop", failure_type="error", message="test suite failed"),
        ]
        await _insert_rows(db_path, failures)

        monkeypatch.setattr(
            "sova.oversight.fleet.list_projects",
            lambda: {"alpha": str(project_dir)},
        )
        svc = FleetService(FleetConfig(cache_ttl_seconds=1))
        result = await svc.get_insights()

        assert result.projects_scanned == ["alpha"]
        assert result.projects_skipped == []
        assert result.total_runs == 3
        assert result.total_cost_usd == Decimal("2.50")
        assert result.success_rate == pytest.approx(2 / 3, abs=0.01)

        # Step failure stats
        develop_stat = next((s for s in result.step_failure_stats if s.step_name == "develop"), None)
        assert develop_stat is not None
        assert develop_stat.total_count == 2
        assert develop_stat.failure_count == 1
        assert develop_stat.failure_rate == pytest.approx(0.5)

        push_stat = next((s for s in result.step_failure_stats if s.step_name == "push"), None)
        assert push_stat is not None
        assert push_stat.failure_count == 0

        # Failure clusters
        assert len(result.failure_clusters) == 1
        assert result.failure_clusters[0].pattern == "test suite failed"
        assert result.failure_clusters[0].count == 1

        # Cost by project
        assert len(result.cost_by_project) == 1
        assert result.cost_by_project[0].slug == "alpha"
        assert result.cost_by_project[0].run_count == 3
        assert result.cost_by_project[0].avg_cost_per_run == round(Decimal("2.50") / 3, 6)


@pytest.mark.asyncio
class TestFleetServiceIncompatibleDB:
    async def test_missing_tables_skips(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """DB exists but has no SOVA tables: added to skipped."""
        project_dir = tmp_path / "broken"
        project_dir.mkdir()
        db_path = project_dir / ".claude" / "sova.db"
        db_path.parent.mkdir(parents=True, exist_ok=True)

        # Create an empty database with no tables
        engine = create_async_engine(
            f"sqlite+aiosqlite:///{db_path}",
            connect_args={"check_same_thread": False},
        )
        async with engine.begin() as conn:
            await conn.execute(text("CREATE TABLE dummy (id INTEGER PRIMARY KEY)"))
        await engine.dispose()

        monkeypatch.setattr(
            "sova.oversight.fleet.list_projects",
            lambda: {"broken": str(project_dir)},
        )
        svc = FleetService(FleetConfig(cache_ttl_seconds=1))
        result = await svc.get_insights()

        # DB exists but lacks SOVA tables: classified as skipped, not scanned
        assert result.projects_scanned == []
        assert result.projects_skipped == ["broken"]
        assert result.total_runs == 0


@pytest.mark.asyncio
class TestFleetServiceCaching:
    async def test_cache_returns_same_result(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Cached result is returned within TTL."""
        monkeypatch.setattr("sova.oversight.fleet.list_projects", dict)
        svc = FleetService(FleetConfig(cache_ttl_seconds=300))

        first = await svc.get_insights()
        second = await svc.get_insights()
        assert first is second

    async def test_concurrent_callers_reuse_cache_after_lock(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Second caller hitting the lock re-check returns cached result (line 133)."""
        monkeypatch.setattr("sova.oversight.fleet.list_projects", dict)
        svc = FleetService(FleetConfig(cache_ttl_seconds=300))

        scan_count = 0
        original_scan = svc._scan_all_projects

        async def _slow_scan() -> FleetInsights:
            nonlocal scan_count
            scan_count += 1
            await asyncio.sleep(0.05)
            return await original_scan()

        svc._scan_all_projects = _slow_scan  # type: ignore[assignment]

        # Two concurrent callers: first acquires lock and scans, second waits
        # and then hits the re-check-after-lock path (line 133)
        first, second = await asyncio.gather(
            svc.get_insights(),
            svc.get_insights(),
        )
        assert first is second
        assert scan_count == 1  # Only one scan happened


@pytest.mark.asyncio
class TestFleetServiceRetries:
    async def test_retry_success_rate(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Runs with resumed_from_id are counted for retry success rate."""
        project_dir = tmp_path / "retries"
        project_dir.mkdir()
        db_path = project_dir / ".claude" / "sova.db"
        await _create_project_db(db_path)

        await _insert_rows(
            db_path,
            [
                TaskRun(issue_number="1", role="developer", status="failed", total_cost_usd=Decimal("0")),
                TaskRun(
                    issue_number="1", role="developer", status="done", total_cost_usd=Decimal("0"), resumed_from_id=1
                ),
                TaskRun(
                    issue_number="2",
                    role="developer",
                    status="failed",
                    total_cost_usd=Decimal("0"),
                    resumed_from_id=1,
                ),
            ],
        )

        monkeypatch.setattr(
            "sova.oversight.fleet.list_projects",
            lambda: {"retries": str(project_dir)},
        )
        svc = FleetService(FleetConfig(cache_ttl_seconds=1))
        result = await svc.get_insights()

        # 2 retried runs (resumed_from_id is not None), 1 done
        assert result.retry_success_rate == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Error branch coverage
# ---------------------------------------------------------------------------


async def _create_minimal_db(db_path: Path, extra_sql: str = "") -> None:
    """Create a SQLite DB with only a task_runs table (minimal schema)."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{db_path}",
        connect_args={"check_same_thread": False},
    )
    async with engine.begin() as conn:
        # Minimal task_runs for schema check to pass
        await conn.execute(text("CREATE TABLE task_runs (id INTEGER PRIMARY KEY)"))
        if extra_sql:
            await conn.execute(text(extra_sql))
    await engine.dispose()


@pytest.mark.asyncio
class TestFleetServiceQueryTimeout:
    async def test_timeout_skips_project(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Project whose query times out is added to skipped."""
        project_dir = tmp_path / "slow"
        project_dir.mkdir()
        db_path = project_dir / ".claude" / "sova.db"
        await _create_project_db(db_path)

        async def _slow_query(_self: object, _slug: str, _db_path: Path) -> None:
            await asyncio.sleep(10)

        monkeypatch.setattr(
            "sova.oversight.fleet.list_projects",
            lambda: {"slow": str(project_dir)},
        )

        svc = FleetService(FleetConfig(cache_ttl_seconds=1))
        svc._cfg = type(svc._cfg).model_construct(cache_ttl_seconds=1, query_timeout_seconds=0.01)
        with patch.object(FleetService, "_query_project", _slow_query):
            result = await svc.get_insights()

        assert result.projects_scanned == []
        assert "slow" in result.projects_skipped


@pytest.mark.asyncio
class TestFleetServiceQueryStepsFailed:
    async def test_query_steps_exception_returns_empty(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """_query_steps exception returns empty list when table is missing."""
        project_dir = tmp_path / "bad-steps"
        project_dir.mkdir()
        db_path = project_dir / ".claude" / "sova.db"
        # task_runs with correct columns but no step_executions table
        await _create_minimal_db(db_path)

        monkeypatch.setattr(
            "sova.oversight.fleet.list_projects",
            lambda: {"bad-steps": str(project_dir)},
        )

        svc = FleetService(FleetConfig(cache_ttl_seconds=1))
        result = await svc.get_insights()

        assert "bad-steps" in result.projects_scanned
        assert result.step_failure_stats == []
