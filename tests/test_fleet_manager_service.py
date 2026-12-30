"""Tests for the fleet manager service and registry extensions."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy.ext.asyncio import create_async_engine

from sova.config.registry import (
    ProjectEntry,
    get_project_entries,
    list_projects,
    update_fleet_priority,
)
from sova.dashboard.services.fleet_manager_service import (
    FleetManagerService,
    FleetStatus,
)
from sova.db.models import Base
from sova.runs.pool import (
    ProjectAgents,
)


@pytest.fixture(autouse=True)
def _clear_database_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SOVA_DATABASE_URL", raising=False)


# ---------------------------------------------------------------------------
# Registry tests
# ---------------------------------------------------------------------------


class TestRegistrySchemaTransparency:
    """Verify old-format and new-format coexistence."""

    def test_load_old_format(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Old format {slug: "/path"} loads correctly via list_projects()."""
        registry = tmp_path / "projects.json"
        registry.write_text(json.dumps({"myapp": "/home/user/myapp"}))
        monkeypatch.setattr("sova.config.registry._REGISTRY_FILE", registry)
        monkeypatch.setattr("sova.config.registry._REGISTRY_DIR", tmp_path)

        projects = list_projects()
        assert projects == {"myapp": "/home/user/myapp"}

    def test_get_entries_old_format_default_priority(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Old-format entries get fleet_priority=0 by default."""
        registry = tmp_path / "projects.json"
        registry.write_text(json.dumps({"myapp": "/home/user/myapp"}))
        monkeypatch.setattr("sova.config.registry._REGISTRY_FILE", registry)
        monkeypatch.setattr("sova.config.registry._REGISTRY_DIR", tmp_path)

        entries = get_project_entries()
        assert entries["myapp"].fleet_priority == 0


class TestUpdateFleetPriority:
    def test_update_existing(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        registry = tmp_path / "projects.json"
        data = {"myapp": {"path": "/home/user/myapp", "fleet_priority": 0}}
        registry.write_text(json.dumps(data))
        monkeypatch.setattr("sova.config.registry._REGISTRY_FILE", registry)
        monkeypatch.setattr("sova.config.registry._REGISTRY_DIR", tmp_path)

        assert update_fleet_priority("myapp", 5) is True
        entries = get_project_entries()
        assert entries["myapp"].fleet_priority == 5

    def test_update_nonexistent(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        registry = tmp_path / "projects.json"
        registry.write_text("{}")
        monkeypatch.setattr("sova.config.registry._REGISTRY_FILE", registry)
        monkeypatch.setattr("sova.config.registry._REGISTRY_DIR", tmp_path)

        assert update_fleet_priority("nope", 5) is False


# ---------------------------------------------------------------------------
# Agent pool tests
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Fleet Manager Service tests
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


class TestFleetManagerService:
    @pytest.mark.asyncio
    async def test_empty_registry(self) -> None:
        """Empty registry returns empty fleet status."""
        service = FleetManagerService()
        with patch("sova.dashboard.services.fleet_manager_service.get_project_entries", return_value={}):
            status = await service.get_fleet_status()
        assert isinstance(status, FleetStatus)
        assert status.projects == []
        assert status.total_active_agents == 0

    @pytest.mark.asyncio
    async def test_project_without_pool(self, tmp_path: Path) -> None:
        """Project in registry but not in pool uses TOML max_concurrent."""
        project_dir = tmp_path / "proj"
        project_dir.mkdir()
        db_path = project_dir / ".claude" / "sova.db"
        await _create_project_db(db_path)

        entries = {"proj": ProjectEntry(path=str(project_dir))}
        service = FleetManagerService()

        with (
            patch("sova.dashboard.services.fleet_manager_service.get_project_entries", return_value=entries),
            patch("sova.dashboard.services.fleet_manager_service.list_all_pools", return_value={}),
            patch("sova.dashboard.services.fleet_manager_service.read_max_parallel", return_value=5),
        ):
            status = await service.get_fleet_status()

        assert len(status.projects) == 1
        assert status.projects[0].slug == "proj"
        assert status.projects[0].max_concurrent == 5
        assert status.projects[0].active_agents == 0

    @pytest.mark.asyncio
    async def test_db_missing(self) -> None:
        """Project with no DB returns zero counts and error flag."""
        entries = {"proj": ProjectEntry(path="/nonexistent/path")}
        service = FleetManagerService()

        with (
            patch("sova.dashboard.services.fleet_manager_service.get_project_entries", return_value=entries),
            patch("sova.dashboard.services.fleet_manager_service.list_all_pools", return_value={}),
            patch("sova.dashboard.services.fleet_manager_service.read_max_parallel", return_value=2),
        ):
            status = await service.get_fleet_status()

        assert len(status.projects) == 1
        assert status.projects[0].queued_tasks == 0
        assert status.projects[0].error == "DB not found"

    @pytest.mark.asyncio
    async def test_set_max_concurrent_unknown_project(self) -> None:
        """set_max_concurrent returns 'not_found' for unknown project."""
        service = FleetManagerService()
        with patch("sova.dashboard.services.fleet_manager_service.list_projects", return_value={}):
            result = await service.set_max_concurrent("nope", 5)
        assert result == "not_found"

    @pytest.mark.asyncio
    async def test_set_max_concurrent_updates_pool(self, tmp_path: Path) -> None:
        """set_max_concurrent updates in-memory pool after successful DB write."""
        pa = ProjectAgents(max_concurrent=2)
        service = FleetManagerService()

        with (
            patch("sova.dashboard.services.fleet_manager_service.list_projects", return_value={"proj": str(tmp_path)}),
            patch("sova.dashboard.services.fleet_manager_service.list_all_pools", return_value={"proj": pa}),
            patch.object(service, "_write_max_concurrent_to_db", new_callable=AsyncMock, return_value=True),
        ):
            result = await service.set_max_concurrent("proj", 5)

        assert result is None
        assert pa.max_concurrent == 5

    @pytest.mark.asyncio
    async def test_set_max_concurrent_db_failure_no_memory_update(self, tmp_path: Path) -> None:
        """set_max_concurrent does NOT update in-memory pool when DB write fails."""
        pa = ProjectAgents(max_concurrent=2)
        service = FleetManagerService()

        with (
            patch("sova.dashboard.services.fleet_manager_service.list_projects", return_value={"proj": str(tmp_path)}),
            patch("sova.dashboard.services.fleet_manager_service.list_all_pools", return_value={"proj": pa}),
            patch.object(service, "_write_max_concurrent_to_db", new_callable=AsyncMock, return_value=False),
        ):
            result = await service.set_max_concurrent("proj", 5)

        assert result == "db_error"
        assert pa.max_concurrent == 2

    @pytest.mark.asyncio
    async def test_coderabbit_dedup_across_projects(self, tmp_path: Path) -> None:
        """Global CodeRabbit count deduplicates by review_id across projects."""
        # Create two project DBs with overlapping CodeRabbit events
        for name in ("proj-a", "proj-b"):
            project_dir = tmp_path / name
            project_dir.mkdir()
            db_path = project_dir / ".claude" / "sova.db"
            await _create_project_db(db_path)

            import aiosqlite

            async with aiosqlite.connect(str(db_path)) as db:
                # Both projects share review_id "shared-1"; each has one unique
                for i, rid in enumerate((f"unique-{name}", "shared-1")):
                    await db.execute(
                        "INSERT INTO coderabbit_events (pr_number, review_id, event_type, recorded_at, project_slug)"
                        " VALUES (?, ?, 'review', datetime('now'), ?)",
                        (100 + i, rid, name),
                    )
                await db.commit()

        entries = {
            "proj-a": ProjectEntry(path=str(tmp_path / "proj-a")),
            "proj-b": ProjectEntry(path=str(tmp_path / "proj-b")),
        }
        service = FleetManagerService()

        with (
            patch("sova.dashboard.services.fleet_manager_service.get_project_entries", return_value=entries),
            patch("sova.dashboard.services.fleet_manager_service.list_all_pools", return_value={}),
            patch("sova.dashboard.services.fleet_manager_service.read_max_parallel", return_value=2),
        ):
            status = await service.get_fleet_status()

        # 3 unique review_ids: unique-proj-a, unique-proj-b, shared-1
        assert status.global_coderabbit_used == 3
        # Per-project counts are local (not deduplicated)
        per_project = {p.slug: p.coderabbit_reviews_in_window for p in status.projects}
        assert per_project["proj-a"] == 2
        assert per_project["proj-b"] == 2

    @pytest.mark.asyncio
    async def test_sorted_by_priority(self) -> None:
        """Projects are sorted by fleet_priority then slug."""
        entries = {
            "beta": ProjectEntry(path="/b", fleet_priority=2),
            "alpha": ProjectEntry(path="/a", fleet_priority=1),
            "gamma": ProjectEntry(path="/g", fleet_priority=1),
        }
        service = FleetManagerService()

        with (
            patch("sova.dashboard.services.fleet_manager_service.get_project_entries", return_value=entries),
            patch("sova.dashboard.services.fleet_manager_service.list_all_pools", return_value={}),
            patch("sova.dashboard.services.fleet_manager_service.read_max_parallel", return_value=2),
        ):
            status = await service.get_fleet_status()

        slugs = [p.slug for p in status.projects]
        assert slugs == ["alpha", "gamma", "beta"]


# ---------------------------------------------------------------------------
# Router tests (via ASGI)
# ---------------------------------------------------------------------------


@pytest.fixture
def _fleet_app():
    """Create a minimal FastAPI app with the fleet_manager router."""
    from fastapi import FastAPI

    import sova.dashboard.routers.fleet_manager as fm_mod

    app = FastAPI()
    app.include_router(fm_mod.router, prefix="/api")
    return app, fm_mod


@pytest.mark.asyncio
async def test_fleet_manager_slots_endpoint(_fleet_app) -> None:
    """PATCH /api/fleet-manager/projects/{slug}/slots updates slots."""
    from httpx import ASGITransport, AsyncClient

    app, fm_mod = _fleet_app

    original = fm_mod._service
    try:
        mock_svc = AsyncMock()
        mock_svc.set_max_concurrent = AsyncMock(return_value=None)
        fm_mod._service = mock_svc
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.patch(
                "/api/fleet-manager/projects/myapp/slots",
                json={"value": 5},
            )
    finally:
        fm_mod._service = original

    assert resp.status_code == 200
    assert resp.json() == {"slug": "myapp", "max_concurrent": 5}


@pytest.mark.asyncio
async def test_fleet_manager_slots_not_found(_fleet_app) -> None:
    """PATCH to unknown project returns 404."""
    from httpx import ASGITransport, AsyncClient

    app, fm_mod = _fleet_app

    original = fm_mod._service
    try:
        mock_svc = AsyncMock()
        mock_svc.set_max_concurrent = AsyncMock(return_value="not_found")
        fm_mod._service = mock_svc
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.patch(
                "/api/fleet-manager/projects/nonexistent/slots",
                json={"value": 3},
            )
    finally:
        fm_mod._service = original

    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_fleet_manager_slots_db_error(_fleet_app) -> None:
    """PATCH returns 503 when DB write fails (not 404)."""
    from httpx import ASGITransport, AsyncClient

    app, fm_mod = _fleet_app

    original = fm_mod._service
    try:
        mock_svc = AsyncMock()
        mock_svc.set_max_concurrent = AsyncMock(return_value="db_error")
        fm_mod._service = mock_svc
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.patch(
                "/api/fleet-manager/projects/myapp/slots",
                json={"value": 3},
            )
    finally:
        fm_mod._service = original

    assert resp.status_code == 503


# ---------------------------------------------------------------------------
# Coverage: uncovered paths in FleetManagerService
# ---------------------------------------------------------------------------


class TestFleetManagerServiceCoverage:
    """Additional tests for uncovered error paths and edge cases."""

    @pytest.mark.asyncio
    async def test_get_project_status_exception_logged(self) -> None:
        """When _get_project_status raises, it is logged and skipped."""
        entries = {"bad": ProjectEntry(path="/nonexistent")}
        service = FleetManagerService()

        with (
            patch("sova.dashboard.services.fleet_manager_service.get_project_entries", return_value=entries),
            patch("sova.dashboard.services.fleet_manager_service.list_all_pools", return_value={}),
            patch.object(service, "_get_project_status", side_effect=RuntimeError("boom")),
        ):
            status = await service.get_fleet_status()

        assert status.projects == []
        assert status.total_active_agents == 0

    @pytest.mark.asyncio
    async def test_query_project_db_batch_fallback(self, tmp_path: Path) -> None:
        """When batch query fails (no coderabbit_events table), falls back to queue-only."""
        db_path = tmp_path / "test.db"
        # Create DB with only task_runs table (no coderabbit_events)
        import aiosqlite

        async with aiosqlite.connect(str(db_path)) as db:
            await db.execute("CREATE TABLE task_runs (id INTEGER PRIMARY KEY, status TEXT)")
            await db.execute("INSERT INTO task_runs (status) VALUES ('running')")
            await db.execute("INSERT INTO task_runs (status) VALUES ('done')")
            await db.commit()

        service = FleetManagerService()
        result = await service._query_project_db(db_path)
        assert result["queued"] == 1  # only 'running' is non-terminal
        assert result["cr_reviews"] == 0

    @pytest.mark.asyncio
    async def test_query_project_db_total_failure(self, tmp_path: Path) -> None:
        """When both batch and fallback queries fail, returns zeros."""
        db_path = tmp_path / "empty.db"
        # Create empty DB with no tables
        import aiosqlite

        async with aiosqlite.connect(str(db_path)) as db:
            await db.execute("SELECT 1")  # just create the file

        service = FleetManagerService()
        result = await service._query_project_db(db_path)
        assert result["queued"] == 0
        assert result["cr_reviews"] == 0

    def test_read_coderabbit_limit_exception(self) -> None:
        """_read_coderabbit_limit returns None (unknown, never 0 = unlimited) on config load failure."""
        with patch(
            "sova.dashboard.services.fleet_manager_service.load_config", side_effect=RuntimeError("config broken")
        ):
            result = FleetManagerService._read_coderabbit_limit(Path("/nonexistent"))
        assert result is None

    @pytest.mark.asyncio
    async def test_failed_config_reads_do_not_make_the_fleet_unlimited(self, tmp_path: Path) -> None:
        """A fleet whose configs all failed to read totals 0, but must not be flagged unlimited."""
        service = FleetManagerService()
        entry = MagicMock(path=str(tmp_path), fleet_priority=1)
        with patch.object(FleetManagerService, "_read_coderabbit_limit", return_value=None):
            status, _ids = await service._get_project_status("p", entry, None)
        assert status.coderabbit_limit_known is False
        assert status.coderabbit_reviews_per_hour == 0

        with (
            patch(
                "sova.dashboard.services.fleet_manager_service.get_project_entries",
                return_value={"p": MagicMock(path=str(tmp_path), fleet_priority=1)},
            ),
            patch.object(FleetManagerService, "_read_coderabbit_limit", return_value=None),
        ):
            fleet = await service.get_fleet_status()
        assert fleet.global_coderabbit_unlimited is False

    @pytest.mark.asyncio
    async def test_a_read_unlimited_limit_flags_the_fleet_unlimited(self, tmp_path: Path) -> None:
        service = FleetManagerService()
        with (
            patch(
                "sova.dashboard.services.fleet_manager_service.get_project_entries",
                return_value={"p": MagicMock(path=str(tmp_path), fleet_priority=1)},
            ),
            patch.object(FleetManagerService, "_read_coderabbit_limit", return_value=0),
        ):
            fleet = await service.get_fleet_status()
        assert fleet.global_coderabbit_unlimited is True

    @pytest.mark.asyncio
    async def test_write_max_concurrent_to_db_writes(self, tmp_path: Path) -> None:
        """_write_max_concurrent_to_db calls save_setting with correct key/value and returns True."""
        mock_save = AsyncMock()
        mock_commit = AsyncMock()
        mock_session = AsyncMock()
        mock_session.commit = mock_commit
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)
        mock_get_session = AsyncMock(return_value=mock_session)

        service = FleetManagerService()
        with (
            patch("sova.config.db_loader.save_setting", mock_save),
            patch("sova.dashboard.services.fleet_manager_service.get_session", mock_get_session),
        ):
            result = await service._write_max_concurrent_to_db(tmp_path, 8)

        assert result is True
        mock_save.assert_awaited_once_with(mock_session, "max_parallel_agents", 8)
        mock_commit.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_write_max_concurrent_to_db_invalidates_only_a_successful_write(self, tmp_path: Path) -> None:
        """On PostgreSQL the invalidation is the only way an in-process write shows before the TTL."""
        mock_session = AsyncMock()
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)
        service = FleetManagerService()
        with (
            patch("sova.config.db_loader.save_setting", AsyncMock()),
            patch("sova.dashboard.services.fleet_manager_service.get_session", AsyncMock(return_value=mock_session)),
            patch("sova.config.loader.invalidate_config_cache") as invalidate,
        ):
            assert await service._write_max_concurrent_to_db(tmp_path, 8) is True
        invalidate.assert_called_once_with(tmp_path)

        with (
            patch("sova.config.db_loader.save_setting", AsyncMock(side_effect=RuntimeError("DB gone"))),
            patch("sova.dashboard.services.fleet_manager_service.get_session", AsyncMock(return_value=mock_session)),
            patch("sova.config.loader.invalidate_config_cache") as invalidate,
        ):
            assert await service._write_max_concurrent_to_db(tmp_path, 8) is False
        invalidate.assert_not_called()

    @pytest.mark.asyncio
    async def test_write_max_concurrent_to_db_refusal_does_not_invalidate(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.setenv("SOVA_DATABASE_URL", "mysql+aiomysql://user:pw@host/db")
        with patch("sova.config.loader.invalidate_config_cache") as invalidate:
            assert await FleetManagerService()._write_max_concurrent_to_db(tmp_path, 8) is False
        invalidate.assert_not_called()
