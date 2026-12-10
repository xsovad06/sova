"""Tests for the supervisor dashboard API router and service."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.exc import OperationalError
from structlog.testing import capture_logs

from sova.db.models import SupervisorDecision
from sova.db.session import get_session
from sova.supervisor.decisions import get_decision_counts, get_planner_health, get_recent_decisions
from tests.conftest import csrf_request_headers as _csrf_request_headers

# Every test in this module runs against the shared per-worker in-memory DB
# (see ``tests/conftest.py:reset_db_rows``).
pytestmark = pytest.mark.usefixtures("reset_db_rows")


@pytest.fixture
async def seed_decisions():
    session = await get_session()
    async with session.begin():
        session.add_all(
            [
                SupervisorDecision(
                    component="progression",
                    event_type="decision",
                    action="spawn_developer",
                    issue_number="42",
                    detail="Dependencies met",
                    project_slug="test/repo",
                ),
                SupervisorDecision(
                    component="quota",
                    event_type="status",
                    action="ok",
                    detail="2/4 reviews in window",
                    project_slug="test/repo",
                ),
                SupervisorDecision(
                    component="health",
                    event_type="health",
                    action="error",
                    detail="Adapter check failed",
                    project_slug="test/repo",
                ),
            ]
        )


@pytest.fixture(autouse=True)
def clear_planner_health():
    """Reset the in-memory planner health counters before and after each test.

    Planner health is deliberately not persisted to the database (see
    ``supervisor_decisions._planner_health``), so it must be reset between
    tests the same way ``_pending_plan`` is in ``TestMultiProjectPlanIsolation``.
    """
    from sova.supervisor import decisions as supervisor_decisions

    supervisor_decisions._planner_health.clear()
    yield
    supervisor_decisions._planner_health.clear()


@pytest.fixture
def seed_planner_health():
    """Seed in-memory planner health counters for project_slug 'test/repo'."""
    from sova.supervisor.decisions import record_planner_outcome

    record_planner_outcome("test/repo", "success")
    record_planner_outcome("test/repo", "success")
    record_planner_outcome("test/repo", "failure")


class TestSupervisorService:
    async def test_get_recent_decisions_empty(self) -> None:
        result = await get_recent_decisions(Path.cwd())
        assert result == []

    async def test_get_recent_decisions_returns_data(self, seed_decisions) -> None:
        result = await get_recent_decisions(Path.cwd())
        assert len(result) == 3
        # Newest first
        assert result[0]["component"] == "health"

    async def test_get_recent_decisions_filter_component(self, seed_decisions) -> None:
        result = await get_recent_decisions(Path.cwd(), component="quota")
        assert len(result) == 1
        assert result[0]["component"] == "quota"

    async def test_get_recent_decisions_filter_event_type(self, seed_decisions) -> None:
        result = await get_recent_decisions(Path.cwd(), event_type="health")
        assert len(result) == 1
        assert result[0]["event_type"] == "health"

    async def test_get_recent_decisions_limit(self, seed_decisions) -> None:
        result = await get_recent_decisions(Path.cwd(), limit=1)
        assert len(result) == 1

    async def test_get_decision_counts(self, seed_decisions) -> None:
        counts = await get_decision_counts(Path.cwd())
        assert counts["progression"] == 1
        assert counts["quota"] == 1
        assert counts["health"] == 1

    async def test_get_recent_decisions_filter_project_slug(self, seed_decisions) -> None:
        result = await get_recent_decisions(Path.cwd(), project_slug="test/repo")
        assert len(result) == 3
        result_other = await get_recent_decisions(Path.cwd(), project_slug="other/repo")
        assert len(result_other) == 0

    async def test_get_decision_counts_filter_project_slug(self, seed_decisions) -> None:
        counts = await get_decision_counts(Path.cwd(), project_slug="test/repo")
        assert counts["progression"] == 1
        counts_other = await get_decision_counts(Path.cwd(), project_slug="other/repo")
        assert counts_other == {}

    def test_get_planner_health_empty(self) -> None:
        health = get_planner_health()
        assert health == {
            "success_count": 0,
            "failure_count": 0,
            "last_success_at": None,
            "last_failure_at": None,
        }

    def test_get_planner_health_returns_counts(self, seed_planner_health) -> None:
        health = get_planner_health()
        assert health["success_count"] == 2
        assert health["failure_count"] == 1
        assert health["last_success_at"] is not None
        assert health["last_failure_at"] is not None

    def test_get_planner_health_filter_project_slug(self, seed_planner_health) -> None:
        health = get_planner_health(project_slug="test/repo")
        assert health["success_count"] == 2
        health_other = get_planner_health(project_slug="other/repo")
        assert health_other["success_count"] == 0
        assert health_other["failure_count"] == 0


class TestSupervisorRouter:
    @pytest.fixture
    def app(self):
        from sova.dashboard.app import create_app

        with patch("sova.dashboard.app.recover_stale_runs", new_callable=AsyncMock):
            with patch("sova.dashboard.app.list_projects", return_value={}):
                return create_app(project_dir=Path.cwd())

    async def test_ci_budget_no_repo(self, app) -> None:
        with patch("sova.dashboard.routers.supervisor.load_config") as mock_cfg:
            mock_cfg.return_value.github_repo = ""
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.get("/api/supervisor/ci-budget")
                assert resp.status_code == 200
                data = resp.json()
                assert data["total"] == 0
                assert data["warn"] is False
                assert data["block"] is False

    async def test_ci_budget_with_data(self, app) -> None:
        from sova.supervisor.ci_budget import CIBudget

        mock_tracker = MagicMock()
        mock_tracker.get_budget = AsyncMock(return_value=CIBudget(total=2000, used=1850, remaining=150, pct_used=92.5))
        mock_tracker.is_cached.return_value = True

        with patch("sova.dashboard.routers.supervisor.load_config") as mock_cfg:
            mock_cfg.return_value.github_repo = "owner/repo"
            mock_cfg.return_value.github_user = "user"
            mock_cfg.return_value.supervisor.ci_warn_minutes = 200
            mock_cfg.return_value.supervisor.ci_block_minutes = 50
            with patch("sova.supervisor.ci_budget.get_ci_budget_tracker", return_value=mock_tracker):
                async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                    client.headers.update(_csrf_request_headers(client))
                    resp = await client.get("/api/supervisor/ci-budget")
                    assert resp.status_code == 200
                    data = resp.json()
                    assert data["total"] == 2000
                    assert data["used"] == 1850
                    assert data["remaining"] == 150
                    assert data["warn"] is True
                    assert data["block"] is False
                    assert data["cached"] is True

    async def test_ci_budget_block_state(self, app) -> None:
        from sova.supervisor.ci_budget import CIBudget

        mock_tracker = MagicMock()
        mock_tracker.get_budget = AsyncMock(return_value=CIBudget(total=2000, used=1970, remaining=30, pct_used=98.5))
        mock_tracker.is_cached.return_value = True

        with patch("sova.dashboard.routers.supervisor.load_config") as mock_cfg:
            mock_cfg.return_value.github_repo = "owner/repo"
            mock_cfg.return_value.github_user = "user"
            mock_cfg.return_value.supervisor.ci_warn_minutes = 200
            mock_cfg.return_value.supervisor.ci_block_minutes = 50
            with patch("sova.supervisor.ci_budget.get_ci_budget_tracker", return_value=mock_tracker):
                async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                    client.headers.update(_csrf_request_headers(client))
                    resp = await client.get("/api/supervisor/ci-budget")
                    data = resp.json()
                    assert data["warn"] is True
                    assert data["block"] is True

    async def test_ci_budget_exception_returns_zero(self, app) -> None:
        with patch("sova.dashboard.routers.supervisor.load_config") as mock_cfg:
            mock_cfg.return_value.github_repo = "owner/repo"
            mock_cfg.return_value.github_user = "user"
            with patch(
                "sova.supervisor.ci_budget.get_ci_budget_tracker",
                side_effect=RuntimeError("connection failed"),
            ):
                async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                    client.headers.update(_csrf_request_headers(client))
                    resp = await client.get("/api/supervisor/ci-budget")
                    assert resp.status_code == 200
                    data = resp.json()
                    assert data["total"] == 0
                    assert data["used"] == 0
                    assert data["remaining"] == 0
                    assert data["warn"] is False
                    assert data["block"] is False
                    assert data["cached"] is False

    async def test_ci_budget_zero_from_api(self, app) -> None:
        from sova.supervisor.ci_budget import CIBudget

        mock_tracker = MagicMock()
        mock_tracker.get_budget = AsyncMock(return_value=CIBudget(total=0, used=0, remaining=0, pct_used=0.0))
        mock_tracker.is_cached.return_value = False

        with patch("sova.dashboard.routers.supervisor.load_config") as mock_cfg:
            mock_cfg.return_value.github_repo = "owner/repo"
            mock_cfg.return_value.github_user = "user"
            mock_cfg.return_value.supervisor.ci_warn_minutes = 200
            mock_cfg.return_value.supervisor.ci_block_minutes = 50
            with patch("sova.supervisor.ci_budget.get_ci_budget_tracker", return_value=mock_tracker):
                async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                    client.headers.update(_csrf_request_headers(client))
                    resp = await client.get("/api/supervisor/ci-budget")
                    assert resp.status_code == 200
                    data = resp.json()
                    assert data["total"] == 0
                    assert data["warn"] is False
                    assert data["block"] is False

    async def test_get_status_no_daemon(self, app) -> None:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            client.headers.update(_csrf_request_headers(client))
            resp = await client.get("/api/supervisor/status")
            assert resp.status_code == 200
            data = resp.json()
            assert data["enabled"] is False
            assert data["running"] is False

    async def test_get_decisions_empty(self, app) -> None:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            client.headers.update(_csrf_request_headers(client))
            resp = await client.get("/api/supervisor/decisions")
            assert resp.status_code == 200
            assert resp.json()["decisions"] == []

    async def test_poll_without_daemon_returns_404(self, app) -> None:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            client.headers.update(_csrf_request_headers(client))
            resp = await client.post("/api/supervisor/poll")
            assert resp.status_code == 404

    async def test_supervisor_page_loads(self, app) -> None:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            client.headers.update(_csrf_request_headers(client))
            resp = await client.get("/supervisor")
            assert resp.status_code == 200
            assert "Supervisor" in resp.text
            assert '<script type="module" src="/static/js/pages/supervisor/index.js">' in resp.text
            graph = await client.get("/static/js/pages/supervisor/graph.js")
            assert graph.status_code == 200
            assert "let _hideDone = _lsGet('sova-graph-hide-done') !== '0';" in graph.text
            assert "visibleNodes.forEach" in graph.text

    async def test_get_status_with_daemon(self, app) -> None:
        from sova.dashboard.services.daemon_registry import set_daemon_registry

        mock_daemon = MagicMock()
        mock_daemon.get_status.return_value = {
            "enabled": True,
            "running": True,
            "poll_interval_seconds": 60,
            "log_retention_days": 14,
            "project_dir": str(Path.cwd()),
        }
        project_dir = Path.cwd().resolve()
        set_daemon_registry({str(project_dir): mock_daemon})

        try:
            with patch("sova.config.context.get_project_dir", return_value=project_dir):
                async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                    client.headers.update(_csrf_request_headers(client))
                    resp = await client.get("/api/supervisor/status")
                    assert resp.status_code == 200
                    data = resp.json()
                    assert data["enabled"] is True
                    assert data["running"] is True
        finally:
            set_daemon_registry({})

    async def test_trigger_poll_with_daemon(self, app) -> None:
        from unittest.mock import AsyncMock

        from sova.dashboard.services.daemon_registry import set_daemon_registry

        mock_daemon = MagicMock()
        mock_daemon.poll_once = AsyncMock(return_value={"progression": {"decisions": 0}})
        project_dir = Path.cwd().resolve()
        set_daemon_registry({str(project_dir): mock_daemon})

        try:
            with patch("sova.config.context.get_project_dir", return_value=project_dir):
                async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                    client.headers.update(_csrf_request_headers(client))
                    resp = await client.post("/api/supervisor/poll")
                    assert resp.status_code == 202
                    assert resp.json()["status"] == "accepted"
        finally:
            set_daemon_registry({})

    async def test_stop_supervisor_startup_project_without_a_daemon_returns_404(self, app) -> None:
        """With no request context, ActiveProject names the startup project; it has no daemon to stop."""
        with patch("sova.config.context.get_project_dir", return_value=None):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.post("/api/supervisor/stop")
        assert resp.status_code == 404

    async def test_stop_supervisor_without_any_project_is_refused_with_503(self, app) -> None:
        with (
            patch("sova.config.context.get_project_dir", return_value=None),
            patch("sova.runs.pool.get_default_project_dir", return_value=None),
        ):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.post("/api/supervisor/stop")
        assert (resp.status_code, resp.json()) == (503, {"detail": "No project is configured for this dashboard"})

    async def test_stop_supervisor_no_daemon_returns_404(self, app) -> None:
        project_dir = Path.cwd().resolve()
        with patch("sova.config.context.get_project_dir", return_value=project_dir):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.post("/api/supervisor/stop")
        assert resp.status_code == 404

    async def test_stop_supervisor_success(self, app) -> None:
        from sova.dashboard.services.daemon_registry import set_daemon_registry

        mock_daemon = MagicMock()
        mock_daemon.running = True
        mock_daemon.stop = AsyncMock()
        project_dir = Path.cwd().resolve()
        set_daemon_registry({str(project_dir): mock_daemon})

        try:
            with patch("sova.config.context.get_project_dir", return_value=project_dir):
                async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                    client.headers.update(_csrf_request_headers(client))
                    resp = await client.post("/api/supervisor/stop")
            assert resp.status_code == 200
            data = resp.json()
            assert data["stopped"] is True
            assert data["running"] is False
            mock_daemon.stop.assert_awaited_once()
        finally:
            set_daemon_registry({})

    async def test_get_counts_empty(self, app) -> None:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            client.headers.update(_csrf_request_headers(client))
            resp = await client.get("/api/supervisor/counts")
            assert resp.status_code == 200
            assert "counts" in resp.json()

    async def test_get_counts_with_data(self, app, seed_decisions) -> None:
        mock_cfg = MagicMock()
        mock_cfg.github_repo = "test/repo"
        with patch("sova.dashboard.routers.supervisor.load_config", return_value=mock_cfg):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.get("/api/supervisor/counts")
                assert resp.status_code == 200
                counts = resp.json()["counts"]
                assert counts.get("progression") == 1
                assert counts.get("quota") == 1

    async def test_get_planner_health_empty(self, app) -> None:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            client.headers.update(_csrf_request_headers(client))
            resp = await client.get("/api/supervisor/planner-health")
            assert resp.status_code == 200
            data = resp.json()
            assert data["success_count"] == 0
            assert data["failure_count"] == 0

    async def test_get_planner_health_with_data(self, app, seed_planner_health) -> None:
        mock_cfg = MagicMock()
        mock_cfg.github_repo = "test/repo"
        with patch("sova.dashboard.routers.supervisor.load_config", return_value=mock_cfg):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.get("/api/supervisor/planner-health")
                assert resp.status_code == 200
                data = resp.json()
                assert data["success_count"] == 2
                assert data["failure_count"] == 1

    async def test_get_decisions_with_filters(self, app, seed_decisions) -> None:
        mock_cfg = MagicMock()
        mock_cfg.github_repo = "test/repo"
        with patch("sova.dashboard.routers.supervisor.load_config", return_value=mock_cfg):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.get("/api/supervisor/decisions?component=progression&limit=10")
                assert resp.status_code == 200
                data = resp.json()["decisions"]
                assert all(d["component"] == "progression" for d in data)

    async def test_start_supervisor_disabled_in_config(self, app) -> None:
        """POST /supervisor/start returns 409 when supervisor.enabled is false."""
        mock_cfg = MagicMock()
        mock_cfg.supervisor.enabled = False
        project_dir = Path.cwd().resolve()
        with (
            patch("sova.config.context.get_project_dir", return_value=project_dir),
            patch("sova.dashboard.routers.supervisor.load_config", return_value=mock_cfg),
        ):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.post("/api/supervisor/start")
                assert resp.status_code == 409

    async def test_start_supervisor_already_running(self, app) -> None:
        """POST /supervisor/start returns started=False when daemon is already running."""
        from sova.dashboard.services.daemon_registry import set_daemon_registry

        mock_daemon = MagicMock()
        mock_daemon.running = True
        mock_daemon.get_status.return_value = {
            "enabled": True,
            "running": True,
            "poll_interval_seconds": 120,
            "log_retention_days": 7,
            "project_dir": str(Path.cwd()),
        }
        project_dir = Path.cwd().resolve()
        set_daemon_registry({str(project_dir): mock_daemon})

        try:
            with patch("sova.config.context.get_project_dir", return_value=project_dir):
                async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                    client.headers.update(_csrf_request_headers(client))
                    resp = await client.post("/api/supervisor/start")
                    assert resp.status_code == 200
                    data = resp.json()
                    assert data["started"] is False
                    assert data["reason"] == "already running"
        finally:
            set_daemon_registry({})

    async def test_start_supervisor_success(self, app) -> None:
        """POST /supervisor/start creates and starts a new daemon when config has it enabled."""
        from sova.dashboard.services.daemon_registry import set_daemon_registry

        mock_cfg = MagicMock()
        mock_cfg.supervisor.enabled = True
        mock_daemon = MagicMock()
        mock_daemon.running = False
        mock_daemon.get_status.return_value = {
            "enabled": True,
            "running": True,
            "poll_interval_seconds": 120,
            "log_retention_days": 7,
            "project_dir": str(Path.cwd()),
        }
        project_dir = Path.cwd().resolve()
        set_daemon_registry({})

        try:
            with (
                patch("sova.config.context.get_project_dir", return_value=project_dir),
                patch("sova.dashboard.routers.supervisor.load_config", return_value=mock_cfg),
                patch("sova.db.session.get_session_factory", new_callable=AsyncMock, return_value=MagicMock()),
                patch("sova.supervisor.daemon.SupervisorDaemon", return_value=mock_daemon),
            ):
                async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                    client.headers.update(_csrf_request_headers(client))
                    resp = await client.post("/api/supervisor/start")
                    assert resp.status_code == 200
                    data = resp.json()
                    assert data["started"] is True
                    assert data["running"] is True
                    mock_daemon.start.assert_called_once()
        finally:
            set_daemon_registry({})

    async def test_start_supervisor_no_project_context_uses_startup_project(self, app) -> None:
        """POST /supervisor/start loads the single-project startup project's config when the context is unset."""
        from sova.dashboard.services.daemon_registry import set_daemon_registry

        mock_cfg = MagicMock()
        mock_cfg.supervisor.enabled = False
        set_daemon_registry({})
        try:
            with (
                patch("sova.config.context.get_project_dir", return_value=None),
                patch("sova.dashboard.routers.supervisor.load_config", return_value=mock_cfg) as mock_load,
            ):
                async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                    client.headers.update(_csrf_request_headers(client))
                    resp = await client.post("/api/supervisor/start")
            assert resp.status_code == 409
            mock_load.assert_called_once_with(Path.cwd().resolve())
        finally:
            set_daemon_registry({})

    async def test_status_and_poll_use_the_startup_projects_daemon_never_a_sole_other(self, app) -> None:
        """Status and poll look up the request's project, like start and stop, never another project's sole daemon."""
        from sova.dashboard.services.daemon_registry import set_daemon_registry

        other = MagicMock()
        other.get_status.return_value = {"enabled": True, "running": True}
        set_daemon_registry({"/some/other/project": other})
        try:
            with patch("sova.config.context.get_project_dir", return_value=None):
                async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                    client.headers.update(_csrf_request_headers(client))
                    assert (await client.get("/api/supervisor/status")).json() == {"enabled": False, "running": False}
                    assert (await client.post("/api/supervisor/poll")).status_code == 404

                    own = MagicMock()
                    own.get_status.return_value = {"enabled": True, "running": True}
                    set_daemon_registry({"/some/other/project": other, str(Path.cwd().resolve()): own})
                    assert (await client.get("/api/supervisor/status")).json()["running"] is True
            other.get_status.assert_not_called()
        finally:
            set_daemon_registry({})

    async def test_start_supervisor_prefers_startup_project_over_sole_daemon(self, app) -> None:
        """A sole registered daemon never names the project: the startup project does, as on every other route."""
        from sova.dashboard.services.daemon_registry import set_daemon_registry

        mock_cfg = MagicMock()
        mock_cfg.supervisor.enabled = False
        stale_daemon = MagicMock()
        stale_daemon.running = False
        set_daemon_registry({"/registered/project": stale_daemon})
        try:
            with (
                patch("sova.config.context.get_project_dir", return_value=None),
                patch("sova.dashboard.routers.supervisor.load_config", return_value=mock_cfg) as mock_load,
            ):
                async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                    client.headers.update(_csrf_request_headers(client))
                    resp = await client.post("/api/supervisor/start")
            assert resp.status_code == 409
            mock_load.assert_called_once_with(Path.cwd().resolve())
        finally:
            set_daemon_registry({})

    async def test_start_supervisor_without_any_project_is_refused_with_503(self, app) -> None:
        """No context and no startup project: the request is refused, never run against the working directory."""
        from sova.dashboard.services.daemon_registry import set_daemon_registry

        set_daemon_registry({})
        try:
            with (
                patch("sova.config.context.get_project_dir", return_value=None),
                patch("sova.runs.pool.get_default_project_dir", return_value=None),
                patch("sova.dashboard.routers.supervisor.load_config") as mock_load,
            ):
                async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                    client.headers.update(_csrf_request_headers(client))
                    resp = await client.post("/api/supervisor/start")
            assert (resp.status_code, resp.json()) == (503, {"detail": "No project is configured for this dashboard"})
            mock_load.assert_not_called()
        finally:
            set_daemon_registry({})

    async def test_get_decisions_load_config_error(self, app) -> None:
        """GET /supervisor/decisions falls back to project_slug=None when load_config raises."""
        with patch("sova.dashboard.routers.supervisor.load_config", side_effect=Exception("no config")):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.get("/api/supervisor/decisions")
                assert resp.status_code == 200
                assert resp.json()["decisions"] == []

    async def test_get_counts_load_config_error(self, app) -> None:
        """GET /supervisor/counts falls back to project_slug=None when load_config raises."""
        with patch("sova.dashboard.routers.supervisor.load_config", side_effect=Exception("no config")):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.get("/api/supervisor/counts")
                assert resp.status_code == 200
                assert "counts" in resp.json()


class TestSupervisorPlan:
    """Tests for the supervisor approval plan endpoints and service."""

    @pytest.fixture
    def app(self):
        from sova.dashboard.app import create_app

        with patch("sova.dashboard.app.recover_stale_runs", new_callable=AsyncMock):
            with patch("sova.dashboard.app.list_projects", return_value={}):
                return create_app(project_dir=Path.cwd())

    @pytest.fixture(autouse=True)
    def clear_plan(self):
        """Reset the in-memory plan before and after each test."""
        from sova.supervisor.decisions import set_pending_plan

        set_pending_plan([], project_slug="test/repo")
        yield
        set_pending_plan([], project_slug="test/repo")

    async def test_get_plan_empty(self, app) -> None:
        with patch("sova.dashboard.routers.supervisor.load_config") as mock_cfg:
            mock_cfg.return_value = MagicMock(github_repo="test/repo")
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.get("/api/supervisor/plan")
        assert resp.status_code == 200
        assert resp.json()["pending"] == []

    async def test_get_plan_with_decisions(self, app) -> None:
        from sova.supervisor.decisions import set_pending_plan
        from sova.supervisor.progression import ProgressionAction, ProgressionDecision

        decisions = [
            ProgressionDecision(
                issue_number=42,
                action=ProgressionAction.SPAWN_RESEARCHER,
                role="researcher",
                reason="Dependencies met",
            ),
            ProgressionDecision(
                issue_number=43,
                action=ProgressionAction.SPAWN_DEVELOPER,
                role="developer",
                reason="Spec approved",
            ),
        ]
        set_pending_plan(decisions, project_slug="test/repo")

        with patch("sova.dashboard.routers.supervisor.load_config") as mock_cfg:
            mock_cfg.return_value = MagicMock(github_repo="test/repo")
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.get("/api/supervisor/plan")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["pending"]) == 2
        assert data["pending"][0]["issue_number"] == 42
        assert data["pending"][0]["action"] == "spawn_researcher"
        assert data["pending"][0]["role"] == "researcher"
        assert data["pending"][1]["issue_number"] == 43

    async def test_get_plan_returns_empty_when_config_load_fails(self, app) -> None:
        """GET /plan returns empty plan when load_config raises."""
        from sova.supervisor.decisions import set_pending_plan
        from sova.supervisor.progression import ProgressionAction, ProgressionDecision

        # Set up a plan for a project, but simulate config load failure
        decisions = [
            ProgressionDecision(issue_number=42, action=ProgressionAction.SPAWN_RESEARCHER, role="researcher"),
        ]
        set_pending_plan(decisions, project_slug="test/repo")

        with patch(
            "sova.dashboard.routers.supervisor.load_config", side_effect=FileNotFoundError("Config load failed")
        ):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.get("/api/supervisor/plan")
        assert resp.status_code == 200
        data = resp.json()
        # Should return empty plan on config failure, not crash
        assert data["reasoning"] is None
        assert data["pending"] == []
        assert data["deferred"] == []

    async def test_approve_empty_plan_returns_zero(self, app) -> None:
        """approve_plan returns early with approved=0 when plan is empty."""
        from sova.supervisor.decisions import set_pending_plan

        set_pending_plan([], project_slug="test/repo")

        with patch("sova.dashboard.routers.supervisor.load_config") as mock_cfg:
            mock_cfg.return_value = MagicMock(github_repo="test/repo")
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.post("/api/supervisor/plan/approve", json={})
        assert resp.status_code == 200
        data = resp.json()
        assert data["approved"] == 0
        assert data["results"] == []

    async def test_approve_all_executes_decisions(self, app) -> None:
        from sova.supervisor.decisions import get_pending_plan, set_pending_plan
        from sova.supervisor.progression import ProgressionAction, ProgressionDecision

        decisions = [
            ProgressionDecision(issue_number=42, action=ProgressionAction.SPAWN_RESEARCHER, role="researcher"),
        ]
        set_pending_plan(decisions, project_slug="test/repo")

        _mock_exec = patch(
            "sova.dashboard.services.supervisor_service.execute_plan_decisions",
            new_callable=AsyncMock,
            return_value=[{"run_id": 1}],
        )
        with patch("sova.dashboard.routers.supervisor.load_config") as mock_cfg, _mock_exec:
            mock_cfg.return_value = MagicMock(github_repo="test/repo")
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.post("/api/supervisor/plan/approve", json={})
        assert resp.status_code == 200
        # Plan should be cleared after approval
        assert get_pending_plan("test/repo") == []

    async def test_approve_selected_issues(self, app) -> None:
        from sova.supervisor.decisions import get_pending_plan, set_pending_plan
        from sova.supervisor.progression import ProgressionAction, ProgressionDecision

        decisions = [
            ProgressionDecision(issue_number=42, action=ProgressionAction.SPAWN_RESEARCHER, role="researcher"),
            ProgressionDecision(issue_number=43, action=ProgressionAction.SPAWN_DEVELOPER, role="developer"),
        ]
        set_pending_plan(decisions, project_slug="test/repo")

        _mock_exec = patch(
            "sova.dashboard.services.supervisor_service.execute_plan_decisions",
            new_callable=AsyncMock,
            return_value=[],
        )
        with patch("sova.dashboard.routers.supervisor.load_config") as mock_cfg, _mock_exec:
            mock_cfg.return_value = MagicMock(github_repo="test/repo")
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.post("/api/supervisor/plan/approve", json={"issue_numbers": [42]})
        assert resp.status_code == 200
        # Issue 43 should remain in the plan (not approved)
        remaining = get_pending_plan("test/repo")
        assert len(remaining) == 1
        assert remaining[0].issue_number == 43

    async def test_a_setup_failure_restores_the_plan_without_overwriting_a_newer_one(self, app) -> None:
        """The plan is merged back, not replaced: a plan the daemon wrote while the engine was built is kept."""
        from sova.dashboard.services.supervisor_service import PlanSetupError
        from sova.supervisor.decisions import get_pending_plan, set_pending_plan
        from sova.supervisor.progression import ProgressionAction, ProgressionDecision

        old = [ProgressionDecision(issue_number=42, action=ProgressionAction.SPAWN_RESEARCHER, role="researcher")]
        newer = ProgressionDecision(issue_number=50, action=ProgressionAction.SPAWN_DEVELOPER, role="developer")
        set_pending_plan(old, project_slug="test/repo", reasoning="old plan")

        async def daemon_writes_during_setup(*_args: object) -> list[dict]:
            set_pending_plan([newer], project_slug="test/repo", reasoning="fresh plan")
            raise PlanSetupError("no engine")

        _mock_exec = patch(
            "sova.dashboard.services.supervisor_service.execute_plan_decisions",
            side_effect=daemon_writes_during_setup,
        )
        with patch("sova.dashboard.routers.supervisor.load_config") as mock_cfg, _mock_exec:
            mock_cfg.return_value = MagicMock(github_repo="test/repo")
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.post("/api/supervisor/plan/approve", json={})
        assert resp.status_code == 503
        assert sorted(d.issue_number for d in get_pending_plan("test/repo")) == [42, 50]

    async def test_approve_partial_failure_returns_502_with_results(self, app) -> None:
        """approve_plan returns 502 with the per-decision results when some decisions fail."""
        from sova.supervisor.decisions import get_pending_plan, set_pending_plan
        from sova.supervisor.progression import ProgressionAction, ProgressionDecision

        decisions = [
            ProgressionDecision(issue_number=42, action=ProgressionAction.SPAWN_RESEARCHER, role="researcher"),
            ProgressionDecision(issue_number=43, action=ProgressionAction.SPAWN_DEVELOPER, role="developer"),
        ]
        set_pending_plan(decisions, project_slug="test/repo")

        _mock_exec = patch(
            "sova.dashboard.services.supervisor_service.execute_plan_decisions",
            new_callable=AsyncMock,
            return_value=[{"ok": True, "run_id": 1}, {"ok": False, "error": "spawn failed", "issue_number": 43}],
        )
        with patch("sova.dashboard.routers.supervisor.load_config") as mock_cfg, _mock_exec:
            mock_cfg.return_value = MagicMock(github_repo="test/repo")
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.post("/api/supervisor/plan/approve", json={})
        assert resp.status_code == 502
        detail = resp.json()["detail"]
        assert detail["message"] == "Some approved decisions failed to execute"
        assert detail["results"] == [
            {"ok": True, "run_id": 1},
            {"ok": False, "error": "spawn failed", "issue_number": 43},
        ]
        # Plan cleared regardless of partial failure
        assert get_pending_plan("test/repo") == []

    @pytest.mark.parametrize("body", [{}, {"issue_numbers": [42]}], ids=["approve-all", "approve-one"])
    async def test_an_engine_setup_failure_leaves_the_plan_unchanged(self, app, body: dict) -> None:
        """Building the adapter, session factory or engine fails: a 503, and no approved decision is lost."""
        from sova.supervisor.decisions import get_pending_plan, get_plan_deferred, get_plan_reasoning, set_pending_plan
        from sova.supervisor.progression import ProgressionAction, ProgressionDecision

        decisions = [
            ProgressionDecision(issue_number=42, action=ProgressionAction.SPAWN_RESEARCHER, role="researcher"),
            ProgressionDecision(issue_number=43, action=ProgressionAction.SPAWN_DEVELOPER, role="developer"),
        ]
        set_pending_plan(decisions, project_slug="test/repo", reasoning="why", deferred=[{"issue": 9}])

        with (
            patch("sova.dashboard.routers.supervisor.load_config") as mock_cfg,
            patch("sova.dashboard.services.supervisor_service.load_config", new=mock_cfg),
            patch("sova.adapters.create_adapter", side_effect=ValueError("no adapter /secret")),
        ):
            mock_cfg.return_value = MagicMock(github_repo="test/repo")
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.post("/api/supervisor/plan/approve", json=body)

        assert resp.status_code == 503
        assert "secret" not in resp.text
        assert [d.issue_number for d in get_pending_plan("test/repo")] == [42, 43]
        assert get_plan_reasoning("test/repo") == "why"
        assert get_plan_deferred("test/repo") == [{"issue": 9}]

    async def test_skip_removes_from_plan(self, app) -> None:
        from sova.supervisor.decisions import get_pending_plan, set_pending_plan
        from sova.supervisor.progression import ProgressionAction, ProgressionDecision

        decisions = [
            ProgressionDecision(issue_number=42, action=ProgressionAction.SPAWN_RESEARCHER),
            ProgressionDecision(issue_number=43, action=ProgressionAction.SPAWN_DEVELOPER),
        ]
        set_pending_plan(decisions, project_slug="test/repo")

        with patch("sova.dashboard.routers.supervisor.load_config") as mock_cfg:
            mock_cfg.return_value = MagicMock(github_repo="test/repo")
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.post("/api/supervisor/plan/skip/42")
        assert resp.status_code == 200
        remaining = get_pending_plan("test/repo")
        assert len(remaining) == 1
        assert remaining[0].issue_number == 43

    async def test_skip_nonexistent_issue_returns_404(self, app) -> None:
        with patch("sova.dashboard.routers.supervisor.load_config") as mock_cfg:
            mock_cfg.return_value = MagicMock(github_repo="test/repo")
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.post("/api/supervisor/plan/skip/999")
        assert resp.status_code == 404

    async def test_approve_with_config_load_failure(self, app) -> None:
        """approve_plan answers with the fixed 500 body when load_config fails."""
        with patch("sova.dashboard.routers.supervisor.load_config", side_effect=Exception("Config load failed")):
            async with AsyncClient(
                transport=ASGITransport(app=app, raise_app_exceptions=False), base_url="http://test"
            ) as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.post("/api/supervisor/plan/approve", json={})
                assert resp.status_code == 500
                assert resp.json() == {"detail": "Internal error"}

    async def test_skip_with_config_load_failure(self, app) -> None:
        """skip_plan_item answers with the fixed 500 body when load_config fails."""
        with patch("sova.dashboard.routers.supervisor.load_config", side_effect=Exception("Config load failed")):
            async with AsyncClient(
                transport=ASGITransport(app=app, raise_app_exceptions=False), base_url="http://test"
            ) as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.post("/api/supervisor/plan/skip/42")
                assert resp.status_code == 500
                assert resp.json() == {"detail": "Internal error"}


class TestSupervisorDaemonRequireApproval:
    """Tests for require_approval config in the daemon poll loop."""

    @pytest.fixture
    async def session_factory(self):
        from sova.db.session import get_session_factory

        return await get_session_factory(Path.cwd())

    async def test_require_approval_stores_plan_without_executing(self, session_factory, tmp_path: Path) -> None:
        from sova.config.models import ProjectConfig, SupervisorConfig
        from sova.supervisor.daemon import SupervisorDaemon
        from sova.supervisor.decisions import get_pending_plan, set_pending_plan
        from sova.supervisor.progression import ProgressionAction, ProgressionDecision

        set_pending_plan([], project_slug="test/repo")
        cfg = ProjectConfig(supervisor=SupervisorConfig(enabled=True, require_approval=True), github_repo="test/repo")
        daemon = SupervisorDaemon(config=cfg, project_dir=tmp_path, session_factory=session_factory)

        decisions = [ProgressionDecision(issue_number=42, action=ProgressionAction.SPAWN_RESEARCHER, role="researcher")]

        with (
            patch("sova.supervisor.daemon.load_config", return_value=cfg),
            patch("sova.adapters.create_adapter", return_value=MagicMock()),
            patch.object(daemon, "_poll_health", new_callable=AsyncMock, return_value={}),
            patch.object(daemon, "_poll_quota", new_callable=AsyncMock, return_value={"enabled": False}),
            patch(
                "sova.supervisor.progression.TaskProgressionEngine.evaluate_all",
                new_callable=AsyncMock,
                return_value=decisions,
            ),
        ):
            result = await daemon.poll_once()

        # Decisions stored in plan, not executed
        plan = get_pending_plan("test/repo")
        assert len(plan) == 1
        assert plan[0].issue_number == 42
        assert result["progression"]["pending"] == 1
        assert result["progression"]["executed"] == 0
        set_pending_plan([], project_slug="test/repo")

    async def test_require_approval_false_executes_directly(self, session_factory, tmp_path: Path) -> None:
        from sova.config.models import ProjectConfig, SupervisorConfig
        from sova.supervisor.daemon import SupervisorDaemon
        from sova.supervisor.progression import ProgressionAction, ProgressionDecision

        cfg = ProjectConfig(supervisor=SupervisorConfig(enabled=True, require_approval=False))
        daemon = SupervisorDaemon(config=cfg, project_dir=tmp_path, session_factory=session_factory)

        decisions = [ProgressionDecision(issue_number=42, action=ProgressionAction.SPAWN_RESEARCHER, role="researcher")]
        execute_results = [{"run_id": 1}]

        with (
            patch("sova.supervisor.daemon.load_config", return_value=cfg),
            patch("sova.adapters.create_adapter", return_value=MagicMock()),
            patch.object(daemon, "_poll_health", new_callable=AsyncMock, return_value={}),
            patch.object(daemon, "_poll_quota", new_callable=AsyncMock, return_value={"enabled": False}),
            patch(
                "sova.supervisor.progression.TaskProgressionEngine.evaluate_all",
                new_callable=AsyncMock,
                return_value=decisions,
            ),
            patch(
                "sova.supervisor.progression.TaskProgressionEngine.execute_decisions",
                new_callable=AsyncMock,
                return_value=execute_results,
            ),
        ):
            result = await daemon.poll_once()

        assert result["progression"]["executed"] == execute_results
        assert result["progression"].get("pending", 0) == 0


class TestExecutePlanDecisions:
    """Direct tests of execute_plan_decisions to cover lines not reached via mocked approve_plan tests."""

    async def test_execute_plan_decisions_success(self, tmp_path: Path) -> None:
        from sova.dashboard.services.supervisor_service import execute_plan_decisions
        from sova.supervisor.progression import ProgressionAction, ProgressionDecision

        decisions = [
            ProgressionDecision(issue_number=42, action=ProgressionAction.SPAWN_RESEARCHER, role="researcher"),
        ]

        async def _fake_execute_decision(decision):
            return {"run_id": 1, "issue_number": decision.issue_number}

        with (
            patch(
                "sova.dashboard.services.supervisor_service.load_config",
                return_value=MagicMock(supervisor=MagicMock(), github_repo="r/r"),
            ),
            patch("sova.adapters.create_adapter", return_value=MagicMock()),
            patch("sova.db.session.get_session_factory", new_callable=AsyncMock, return_value=MagicMock()),
            patch("sova.supervisor.progression.TaskProgressionEngine.__init__", return_value=None),
            patch(
                "sova.supervisor.progression.TaskProgressionEngine.execute_decision",
                new_callable=AsyncMock,
                side_effect=_fake_execute_decision,
            ),
        ):
            results = await execute_plan_decisions(decisions, tmp_path)

        assert len(results) == 1
        assert results[0]["run_id"] == 1

    async def test_execute_plan_decisions_catches_per_decision_exception(self, tmp_path: Path) -> None:
        from sova.dashboard.services.supervisor_service import execute_plan_decisions
        from sova.supervisor.progression import ProgressionAction, ProgressionDecision

        decisions = [
            ProgressionDecision(issue_number=42, action=ProgressionAction.SPAWN_RESEARCHER, role="researcher"),
            ProgressionDecision(issue_number=43, action=ProgressionAction.SPAWN_DEVELOPER, role="developer"),
        ]

        async def _fake_execute_decision(decision):
            if decision.issue_number == 43:
                raise RuntimeError("agent slot full")
            return {"run_id": 1}

        with (
            patch(
                "sova.dashboard.services.supervisor_service.load_config",
                return_value=MagicMock(supervisor=MagicMock(), github_repo="r/r"),
            ),
            patch("sova.adapters.create_adapter", return_value=MagicMock()),
            patch("sova.db.session.get_session_factory", new_callable=AsyncMock, return_value=MagicMock()),
            patch("sova.supervisor.progression.TaskProgressionEngine.__init__", return_value=None),
            patch(
                "sova.supervisor.progression.TaskProgressionEngine.execute_decision",
                new_callable=AsyncMock,
                side_effect=_fake_execute_decision,
            ),
            patch("sova.dashboard.services.supervisor_service.log") as mock_log,
        ):
            results = await execute_plan_decisions(decisions, tmp_path)

        # The cause is logged with its traceback (never returned), so a dropped log call cannot hide it.
        mock_log.warning.assert_called_once()
        assert mock_log.warning.call_args.args == ("plan.execute_decision_failed",)
        assert mock_log.warning.call_args.kwargs == {"issue_number": 43, "exc_info": True}
        assert len(results) == 2
        assert results[0] == {"run_id": 1, "ok": True, "issue_number": 42}
        assert results[1] == {"ok": False, "error": "Decision failed", "issue_number": 43}
        assert "agent slot full" not in str(results)

    @pytest.mark.parametrize(
        "engine_result",
        [
            pytest.param({"error": "boom: /secret/path token=abc", "issue": 43}, id="error-key"),
            pytest.param({"status": "failed", "pr_number": None, "error": "git said /secret/path"}, id="rebase-failed"),
            pytest.param({"status": "failed", "pr_number": 3}, id="failed-status-without-error"),
        ],
    )
    async def test_an_engine_reported_failure_is_normalized_to_a_fixed_message(
        self, tmp_path: Path, engine_result: dict
    ) -> None:
        """A failure the engine reports (not raises) is ``ok: False`` with the issue number and no engine text."""
        from sova.dashboard.services.supervisor_service import execute_plan_decisions
        from sova.supervisor.progression import ProgressionAction, ProgressionDecision

        decisions = [
            ProgressionDecision(issue_number=42, action=ProgressionAction.SPAWN_RESEARCHER, role="researcher"),
            ProgressionDecision(issue_number=43, action=ProgressionAction.SPAWN_DEVELOPER, role="developer"),
        ]

        async def _fake_execute_decision(decision):
            return {"run_id": 1} if decision.issue_number == 42 else engine_result

        with (
            patch(
                "sova.dashboard.services.supervisor_service.load_config",
                return_value=MagicMock(supervisor=MagicMock(), github_repo="r/r"),
            ),
            patch("sova.adapters.create_adapter", return_value=MagicMock()),
            patch("sova.db.session.get_session_factory", new_callable=AsyncMock, return_value=MagicMock()),
            patch("sova.supervisor.progression.TaskProgressionEngine.__init__", return_value=None),
            patch(
                "sova.supervisor.progression.TaskProgressionEngine.execute_decision",
                new_callable=AsyncMock,
                side_effect=_fake_execute_decision,
            ),
        ):
            results = await execute_plan_decisions(decisions, tmp_path)

        assert results == [
            {"run_id": 1, "ok": True, "issue_number": 42},
            {"ok": False, "error": "Decision failed", "issue_number": 43},
        ]
        assert "secret" not in str(results)

    async def test_an_engine_setup_failure_raises_before_any_decision_runs(self, tmp_path: Path) -> None:
        from sova.dashboard.services.supervisor_service import PlanSetupError, execute_plan_decisions
        from sova.supervisor.progression import ProgressionAction, ProgressionDecision

        decisions = [ProgressionDecision(issue_number=42, action=ProgressionAction.SPAWN_RESEARCHER, role="researcher")]
        with (
            patch(
                "sova.dashboard.services.supervisor_service.load_config",
                return_value=MagicMock(supervisor=MagicMock(), github_repo="r/r"),
            ),
            patch("sova.adapters.create_adapter", side_effect=ValueError("Jira adapter requires jira_base_url")),
            patch(
                "sova.supervisor.progression.TaskProgressionEngine.execute_decision", new_callable=AsyncMock
            ) as execute,
            pytest.raises(PlanSetupError),
        ):
            await execute_plan_decisions(decisions, tmp_path)

        execute.assert_not_called()


class TestMultiProjectPlanIsolation:
    """Tests for project-keyed plan isolation."""

    @pytest.fixture(autouse=True)
    def clear_all_plans(self):
        """Reset all project plans before and after each test."""
        from sova.supervisor import decisions as supervisor_decisions

        supervisor_decisions._pending_plan.clear()
        supervisor_decisions._plan_reasoning.clear()
        supervisor_decisions._plan_deferred.clear()
        yield
        supervisor_decisions._pending_plan.clear()
        supervisor_decisions._plan_reasoning.clear()
        supervisor_decisions._plan_deferred.clear()

    def test_plans_isolated_by_project(self) -> None:
        """Plans for different projects do not interfere with each other."""
        from sova.supervisor.decisions import get_pending_plan, set_pending_plan
        from sova.supervisor.progression import ProgressionAction, ProgressionDecision

        project_a_decisions = [
            ProgressionDecision(issue_number=10, action=ProgressionAction.SPAWN_RESEARCHER, role="researcher"),
        ]
        project_b_decisions = [
            ProgressionDecision(issue_number=20, action=ProgressionAction.SPAWN_DEVELOPER, role="developer"),
        ]

        set_pending_plan(project_a_decisions, project_slug="test/repo")
        set_pending_plan(project_b_decisions, project_slug="other/repo")

        # Each project sees only its own plan
        assert len(get_pending_plan(project_slug="test/repo")) == 1
        assert get_pending_plan(project_slug="test/repo")[0].issue_number == 10
        assert len(get_pending_plan(project_slug="other/repo")) == 1
        assert get_pending_plan(project_slug="other/repo")[0].issue_number == 20

    def test_remove_plan_items_scoped_to_project(self) -> None:
        """remove_plan_items only affects the specified project."""
        from sova.supervisor.decisions import get_pending_plan, remove_plan_items, set_pending_plan
        from sova.supervisor.progression import ProgressionAction, ProgressionDecision

        project_a_decisions = [
            ProgressionDecision(issue_number=10, action=ProgressionAction.SPAWN_RESEARCHER),
            ProgressionDecision(issue_number=11, action=ProgressionAction.SPAWN_DEVELOPER),
        ]
        project_b_decisions = [
            ProgressionDecision(issue_number=10, action=ProgressionAction.SPAWN_RESEARCHER),
        ]

        set_pending_plan(project_a_decisions, project_slug="test/repo")
        set_pending_plan(project_b_decisions, project_slug="other/repo")

        # Remove issue 10 from project A
        removed = remove_plan_items({10}, project_slug="test/repo")
        assert len(removed) == 1
        assert removed[0].issue_number == 10

        # Project A now has only issue 11
        assert len(get_pending_plan(project_slug="test/repo")) == 1
        assert get_pending_plan(project_slug="test/repo")[0].issue_number == 11

        # Project B still has issue 10
        assert len(get_pending_plan(project_slug="other/repo")) == 1
        assert get_pending_plan(project_slug="other/repo")[0].issue_number == 10

    def test_plan_reasoning_and_deferred_isolated(self) -> None:
        """Reasoning and deferred lists are also project-scoped."""
        from sova.supervisor.decisions import get_plan_deferred, get_plan_reasoning, set_pending_plan

        set_pending_plan([], project_slug="test/repo", reasoning="Test reasoning", deferred=[{"action": "test"}])
        set_pending_plan([], project_slug="other/repo", reasoning="Other reasoning", deferred=[{"action": "other"}])

        assert get_plan_reasoning(project_slug="test/repo") == "Test reasoning"
        assert get_plan_reasoning(project_slug="other/repo") == "Other reasoning"
        assert get_plan_deferred(project_slug="test/repo") == [{"action": "test"}]
        assert get_plan_deferred(project_slug="other/repo") == [{"action": "other"}]

    def test_empty_github_repo_uses_empty_string_key(self) -> None:
        """Projects with no github_repo use empty string as key."""
        from sova.supervisor.decisions import get_pending_plan, set_pending_plan
        from sova.supervisor.progression import ProgressionAction, ProgressionDecision

        decisions = [
            ProgressionDecision(issue_number=99, action=ProgressionAction.SPAWN_RESEARCHER),
        ]
        set_pending_plan(decisions, project_slug="")

        assert len(get_pending_plan(project_slug="")) == 1
        assert get_pending_plan(project_slug="")[0].issue_number == 99

        # Does not leak into projects with real slugs
        assert len(get_pending_plan(project_slug="test/repo")) == 0


class TestTaskQueueRouter:
    """Tests for the task queue CRUD endpoints."""

    @pytest.fixture
    def project_dir(self, tmp_path):
        return tmp_path

    @pytest.fixture
    def app(self, project_dir):
        from sova.dashboard.app import create_app

        # Write a minimal sova.toml so queue writes have a file to update
        (project_dir / "sova.toml").write_text('[project]\ngithub_repo = "test/repo"\n')

        with patch("sova.dashboard.app.recover_stale_runs", new_callable=AsyncMock):
            with patch("sova.dashboard.app.list_projects", return_value={}):
                return create_app(project_dir=project_dir)

    async def test_get_queue_empty(self, app, project_dir) -> None:
        with patch("sova.config.context.get_project_dir", return_value=project_dir):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.get("/api/supervisor/queue")
        assert resp.status_code == 200
        assert resp.json()["queue"] == []

    async def test_add_to_queue(self, app) -> None:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            client.headers.update(_csrf_request_headers(client))
            resp = await client.post("/api/supervisor/queue", json={"issue_number": 42})
        assert resp.status_code == 201
        assert resp.json()["queue"] == [42]

    async def test_a_failed_board_wait_after_a_saved_queue_write_is_not_an_error(self, app) -> None:
        with patch(
            "sova.dashboard.services.work_board_service.board_rebuilds_settled",
            AsyncMock(side_effect=RuntimeError("github is down")),
        ):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.post("/api/supervisor/queue", json={"issue_number": 43})
        assert resp.status_code == 201
        assert resp.json()["queue"] == [43]

    async def test_an_issue_another_login_owns_is_not_queued(self, app) -> None:
        """The supervisor drains the queue as automatic work, which leaves it alone: queueing it would only park it."""
        from sova.runs.validation import WriteOwnership

        refusal = {"error": "Issue #42 is owned by bob", "code": "owned_by_other", "owner": "bob"}
        check = AsyncMock(return_value=WriteOwnership(refusal=refusal))
        with patch("sova.dashboard.routers.supervisor.check_write_ownership", check):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.post("/api/supervisor/queue", json={"issue_number": 42})
                stored = await client.get("/api/supervisor/queue")
        assert resp.status_code == 409
        assert "bob" in resp.json()["detail"]
        assert stored.json()["queue"] == []
        assert check.await_args.kwargs["autonomous"] is True

    async def test_add_duplicate_returns_409(self, app) -> None:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            client.headers.update(_csrf_request_headers(client))
            await client.post("/api/supervisor/queue", json={"issue_number": 42})
            resp = await client.post("/api/supervisor/queue", json={"issue_number": 42})
        assert resp.status_code == 409

    async def test_set_queue_with_reorder(self, app) -> None:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            client.headers.update(_csrf_request_headers(client))
            await client.post("/api/supervisor/queue", json={"issue_number": 10})
            await client.post("/api/supervisor/queue", json={"issue_number": 20})
            resp = await client.put("/api/supervisor/queue", json={"issue_numbers": [20, 10]})
        assert resp.status_code == 200
        assert resp.json()["queue"] == [20, 10]

    async def test_set_queue_with_a_base_keeps_a_concurrent_addition(self, app) -> None:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            client.headers.update(_csrf_request_headers(client))
            await client.post("/api/supervisor/queue", json={"issue_number": 10})
            await client.post("/api/supervisor/queue", json={"issue_number": 20})
            # Another tab queued 30 after this move read [10, 20]: the move rebases onto the stored queue.
            await client.post("/api/supervisor/queue", json={"issue_number": 30})
            resp = await client.put("/api/supervisor/queue", json={"issue_numbers": [20, 10], "based_on": [10, 20]})
            stored = await client.get("/api/supervisor/queue")
        assert resp.status_code == 200
        assert sorted(resp.json()["queue"]) == [10, 20, 30]
        assert resp.json()["queue"].index(20) < resp.json()["queue"].index(10)
        assert stored.json()["queue"] == resp.json()["queue"]

    async def test_set_queue_with_a_base_keeps_a_concurrent_removal(self, app) -> None:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            client.headers.update(_csrf_request_headers(client))
            await client.post("/api/supervisor/queue", json={"issue_number": 10})
            await client.post("/api/supervisor/queue", json={"issue_number": 20})
            await client.delete("/api/supervisor/queue/10")
            resp = await client.put("/api/supervisor/queue", json={"issue_numbers": [20, 10], "based_on": [10, 20]})
        assert resp.json()["queue"] == [20]

    async def test_set_queue_rejects_a_non_positive_base(self, app) -> None:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            client.headers.update(_csrf_request_headers(client))
            resp = await client.put("/api/supervisor/queue", json={"issue_numbers": [1], "based_on": [0]})
        assert resp.status_code == 422

    async def test_set_queue_deduplicates(self, app) -> None:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            client.headers.update(_csrf_request_headers(client))
            resp = await client.put("/api/supervisor/queue", json={"issue_numbers": [5, 5, 10, 5]})
        assert resp.status_code == 200
        assert resp.json()["queue"] == [5, 10]

    async def test_remove_from_queue(self, app) -> None:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            client.headers.update(_csrf_request_headers(client))
            await client.post("/api/supervisor/queue", json={"issue_number": 42})
            await client.post("/api/supervisor/queue", json={"issue_number": 43})
            resp = await client.delete("/api/supervisor/queue/42")
        assert resp.status_code == 200
        assert resp.json()["queue"] == [43]

    async def test_remove_nonexistent_returns_404(self, app) -> None:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            client.headers.update(_csrf_request_headers(client))
            resp = await client.delete("/api/supervisor/queue/999")
        assert resp.status_code == 404

    async def test_clear_queue(self, app) -> None:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            client.headers.update(_csrf_request_headers(client))
            await client.post("/api/supervisor/queue", json={"issue_number": 42})
            resp = await client.delete("/api/supervisor/queue")
        assert resp.status_code == 200
        assert resp.json()["queue"] == []

    async def test_queue_persists_to_db(self, app, project_dir) -> None:
        """Verify queue changes are written to DB."""
        from sova.config.db_loader import get_setting
        from sova.db.session import get_session

        with patch("sova.config.context.get_project_dir", return_value=project_dir):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                await client.post("/api/supervisor/queue", json={"issue_number": 42})

        async with await get_session(project_dir=project_dir) as session:
            queue = await get_setting(session, "supervisor.task_queue")
        assert queue == [42]

    async def test_a_concurrent_queue_write_is_a_409_not_a_server_error(self, app, project_dir) -> None:
        """A save that lost a race to another writer is the client's to reload and retry: 409, logged below error."""
        from sova.config.db_loader import TaskQueueConflictError

        with (
            patch("sova.config.context.get_project_dir", return_value=project_dir),
            patch(
                "sova.config.db_loader.save_task_queue",
                new_callable=AsyncMock,
                side_effect=TaskQueueConflictError("queue changed"),
            ),
            patch("sova.dashboard.services.supervisor_service.log") as log,
        ):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.post("/api/supervisor/queue", json={"issue_number": 42})
        assert resp.status_code == 409
        assert resp.json() == {"detail": "The queue changed; reload and retry"}
        log.error.assert_not_called()

    async def test_concurrent_adds_no_duplicates(self, app, project_dir) -> None:
        """Concurrent add requests must not produce duplicate entries."""
        import asyncio

        with patch("sova.config.context.get_project_dir", return_value=project_dir):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                results = await asyncio.gather(
                    client.post("/api/supervisor/queue", json={"issue_number": 10}),
                    client.post("/api/supervisor/queue", json={"issue_number": 20}),
                    client.post("/api/supervisor/queue", json={"issue_number": 30}),
                )
        statuses = sorted(r.status_code for r in results)
        assert all(s in (201, 409) for s in statuses)

        with patch("sova.config.context.get_project_dir", return_value=project_dir):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.get("/api/supervisor/queue")
        queue = resp.json()["queue"]
        assert len(queue) == len(set(queue)), f"Duplicate entries in queue: {queue}"


class TestTaskQueueDaemonNotify:
    """Queue-mutating endpoints must refresh a registered daemon's config
    snapshot (non-fatal, without waking it early: see #935)."""

    @pytest.fixture
    def project_dir(self, tmp_path):
        return tmp_path

    @pytest.fixture
    def app(self, project_dir):
        from sova.dashboard.app import create_app

        (project_dir / "sova.toml").write_text('[project]\ngithub_repo = "test/repo"\n')

        with patch("sova.dashboard.app.recover_stale_runs", new_callable=AsyncMock):
            with patch("sova.dashboard.app.list_projects", return_value={}):
                return create_app(project_dir=project_dir)

    @staticmethod
    def _registered_daemon(project_dir):
        """Context manager registering a mock daemon for project_dir, restored after."""
        from contextlib import contextmanager

        from sova.dashboard.services import daemon_registry as registry_mod

        @contextmanager
        def _cm():
            mock_daemon = MagicMock()
            orig_registry = registry_mod._daemon_registry
            registry_mod._daemon_registry = {str(project_dir.resolve()): mock_daemon}
            try:
                yield mock_daemon
            finally:
                registry_mod._daemon_registry = orig_registry

        return _cm()

    async def test_add_to_queue_notifies_daemon_without_waking(self, app, project_dir) -> None:
        with (
            patch("sova.config.context.get_project_dir", return_value=project_dir),
            self._registered_daemon(project_dir) as mock_daemon,
        ):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.post("/api/supervisor/queue", json={"issue_number": 42})
        assert resp.status_code == 201
        mock_daemon.reload_config.assert_called_once()
        _args, kwargs = mock_daemon.reload_config.call_args
        assert kwargs.get("wake") is False

    async def test_set_queue_notifies_daemon(self, app, project_dir) -> None:
        with (
            patch("sova.config.context.get_project_dir", return_value=project_dir),
            self._registered_daemon(project_dir) as mock_daemon,
        ):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.put("/api/supervisor/queue", json={"issue_numbers": [1, 2]})
        assert resp.status_code == 200
        mock_daemon.reload_config.assert_called_once()

    async def test_remove_from_queue_notifies_daemon(self, app, project_dir) -> None:
        with patch("sova.config.context.get_project_dir", return_value=project_dir):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                await client.post("/api/supervisor/queue", json={"issue_number": 42})

            with self._registered_daemon(project_dir) as mock_daemon:
                async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                    client.headers.update(_csrf_request_headers(client))
                    resp = await client.delete("/api/supervisor/queue/42")
        assert resp.status_code == 200
        mock_daemon.reload_config.assert_called_once()

    async def test_clear_queue_notifies_daemon(self, app, project_dir) -> None:
        with (
            patch("sova.config.context.get_project_dir", return_value=project_dir),
            self._registered_daemon(project_dir) as mock_daemon,
        ):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.delete("/api/supervisor/queue")
        assert resp.status_code == 200
        mock_daemon.reload_config.assert_called_once()

    async def test_no_registered_daemon_is_noop(self, app, project_dir) -> None:
        """No daemon registered (supervisor disabled): endpoint still returns 200/201."""
        with patch("sova.config.context.get_project_dir", return_value=project_dir):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.post("/api/supervisor/queue", json={"issue_number": 42})
        assert resp.status_code == 201

    async def test_notify_failure_is_non_fatal(self, app, project_dir) -> None:
        """A broken daemon.reload_config() must not fail the queue write."""
        with (
            patch("sova.config.context.get_project_dir", return_value=project_dir),
            self._registered_daemon(project_dir) as mock_daemon,
        ):
            mock_daemon.reload_config.side_effect = RuntimeError("boom")
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.post("/api/supervisor/queue", json={"issue_number": 42})
        assert resp.status_code == 201
        assert resp.json()["queue"] == [42]

    async def test_notify_only_touches_daemon_for_own_project(self, app, project_dir, tmp_path_factory) -> None:
        """A queue edit on project A must not refresh project B's daemon (multi-project isolation)."""
        from sova.dashboard.services import daemon_registry as registry_mod

        other_project_dir = tmp_path_factory.mktemp("other-project")
        mock_daemon_a = MagicMock()
        mock_daemon_b = MagicMock()
        orig_registry = registry_mod._daemon_registry
        registry_mod._daemon_registry = {
            str(project_dir.resolve()): mock_daemon_a,
            str(other_project_dir.resolve()): mock_daemon_b,
        }
        try:
            with patch("sova.config.context.get_project_dir", return_value=project_dir):
                async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                    client.headers.update(_csrf_request_headers(client))
                    resp = await client.post("/api/supervisor/queue", json={"issue_number": 42})
            assert resp.status_code == 201
            mock_daemon_a.reload_config.assert_called_once()
            mock_daemon_b.reload_config.assert_not_called()
        finally:
            registry_mod._daemon_registry = orig_registry


class TestTaskQueueValidation:
    """Tests for task_queue field validation in SupervisorConfig and QueueAddRequest."""

    def test_task_queue_rejects_zero(self) -> None:
        from sova.config.models import SupervisorConfig

        with pytest.raises(ValueError, match="positive integers"):
            SupervisorConfig(task_queue=[0])

    def test_task_queue_rejects_negative(self) -> None:
        from sova.config.models import SupervisorConfig

        with pytest.raises(ValueError, match="positive integers"):
            SupervisorConfig(task_queue=[-1])

    def test_task_queue_accepts_positive(self) -> None:
        from sova.config.models import SupervisorConfig

        cfg = SupervisorConfig(task_queue=[1, 42, 100])
        assert cfg.task_queue == [1, 42, 100]

    def test_task_queue_accepts_empty(self) -> None:
        from sova.config.models import SupervisorConfig

        cfg = SupervisorConfig(task_queue=[])
        assert cfg.task_queue == []

    def test_queue_add_request_rejects_zero(self) -> None:
        from sova.dashboard.routers.supervisor import QueueAddRequest

        with pytest.raises(ValueError):
            QueueAddRequest(issue_number=0)

    def test_queue_add_request_rejects_negative(self) -> None:
        from sova.dashboard.routers.supervisor import QueueAddRequest

        with pytest.raises(ValueError):
            QueueAddRequest(issue_number=-5)

    def test_queue_add_request_accepts_positive(self) -> None:
        from sova.dashboard.routers.supervisor import QueueAddRequest

        req = QueueAddRequest(issue_number=42)
        assert req.issue_number == 42

    def test_queue_set_request_rejects_negative(self) -> None:
        from sova.dashboard.routers.supervisor import QueueSetRequest

        with pytest.raises(ValueError, match="positive integers"):
            QueueSetRequest(issue_numbers=[1, -2, 3])

    def test_queue_set_request_rejects_zero(self) -> None:
        from sova.dashboard.routers.supervisor import QueueSetRequest

        with pytest.raises(ValueError, match="positive integers"):
            QueueSetRequest(issue_numbers=[0])

    def test_queue_set_request_accepts_positive(self) -> None:
        from sova.dashboard.routers.supervisor import QueueSetRequest

        req = QueueSetRequest(issue_numbers=[1, 42, 100])
        assert req.issue_numbers == [1, 42, 100]

    async def test_add_zero_issue_returns_422(self, tmp_path) -> None:
        """POST /queue with issue_number=0 returns 422 validation error."""
        from sova.dashboard.app import create_app

        with patch("sova.dashboard.app.recover_stale_runs", new_callable=AsyncMock):
            with patch("sova.dashboard.app.list_projects", return_value={}):
                app = create_app(project_dir=tmp_path)

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            client.headers.update(_csrf_request_headers(client))
            resp = await client.post("/api/supervisor/queue", json={"issue_number": 0})
        assert resp.status_code == 422


class TestTaskQueueErrorPaths:
    """Tests for queue error paths: DB write failures, negative numbers."""

    @pytest.fixture
    def project_dir(self, tmp_path):
        return tmp_path

    @pytest.fixture
    def app(self, project_dir):
        from sova.dashboard.app import create_app

        (project_dir / "sova.toml").write_text('[project]\ngithub_repo = "test/repo"\n')

        with patch("sova.dashboard.app.recover_stale_runs", new_callable=AsyncMock):
            with patch("sova.dashboard.app.list_projects", return_value={}):
                return create_app(project_dir=project_dir)

    async def test_negative_issue_number_rejected(self, app, project_dir) -> None:
        """POST /queue with negative issue_number returns 422."""
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            client.headers.update(_csrf_request_headers(client))
            resp = await client.post("/api/supervisor/queue", json={"issue_number": -5})
        assert resp.status_code == 422

    async def test_set_queue_negative_rejected(self, app) -> None:
        """PUT /queue with negative issue_numbers returns 422."""
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            client.headers.update(_csrf_request_headers(client))
            resp = await client.put("/api/supervisor/queue", json={"issue_numbers": [1, -2, 3]})
        assert resp.status_code == 422

    async def test_set_queue_zero_rejected(self, app) -> None:
        """PUT /queue with zero issue_numbers returns 422."""
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            client.headers.update(_csrf_request_headers(client))
            resp = await client.put("/api/supervisor/queue", json={"issue_numbers": [0]})
        assert resp.status_code == 422

    async def test_set_queue_write_failure_returns_503(self, app, project_dir) -> None:
        """PUT /queue returns 503 when DB save fails."""
        with (
            patch("sova.config.context.get_project_dir", return_value=project_dir),
            patch("sova.config.db_loader.save_task_queue", side_effect=OperationalError("DB error", None, None)),
        ):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.put("/api/supervisor/queue", json={"issue_numbers": [42]})
        assert resp.status_code == 503

    async def test_add_to_queue_write_failure_returns_503(self, app, project_dir) -> None:
        """POST /queue returns 503 when DB save fails."""
        with (
            patch("sova.config.context.get_project_dir", return_value=project_dir),
            patch("sova.config.db_loader.save_task_queue", side_effect=OperationalError("DB error", None, None)),
        ):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.post("/api/supervisor/queue", json={"issue_number": 42})
        assert resp.status_code == 503

    async def test_remove_from_queue_write_failure_returns_503(self, app, project_dir) -> None:
        """DELETE /queue/{issue_number} returns 503 when DB save fails."""
        with patch("sova.config.context.get_project_dir", return_value=project_dir):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                await client.post("/api/supervisor/queue", json={"issue_number": 42})

        with (
            patch("sova.config.context.get_project_dir", return_value=project_dir),
            patch("sova.config.db_loader.save_task_queue", side_effect=OperationalError("DB error", None, None)),
        ):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.delete("/api/supervisor/queue/42")
        assert resp.status_code == 503

    async def test_clear_queue_write_failure_returns_503(self, app, project_dir) -> None:
        """DELETE /queue returns 503 when DB save fails."""
        with (
            patch("sova.config.context.get_project_dir", return_value=project_dir),
            patch("sova.config.db_loader.save_task_queue", side_effect=OperationalError("DB error", None, None)),
        ):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.delete("/api/supervisor/queue")
        assert resp.status_code == 503


class TestSaveTaskQueueEdgeCases:
    """Tests for save_task_queue/load_task_queue shared helpers."""

    async def test_save_creates_db_entry_when_missing(self, tmp_path) -> None:
        """Verify queue is saved to DB when no prior entry exists."""
        from sova.config.db_loader import get_setting, save_task_queue
        from sova.db.session import get_session

        await save_task_queue(tmp_path, [42, 43])

        async with await get_session(project_dir=tmp_path) as session:
            queue = await get_setting(session, "supervisor.task_queue")
        assert queue == [42, 43]

    async def test_save_updates_existing_queue(self, tmp_path) -> None:
        """Verify queue updates replace the existing DB entry."""
        from sova.config.db_loader import get_setting, save_setting, save_task_queue
        from sova.db.session import get_session

        async with await get_session(project_dir=tmp_path) as session:
            async with session.begin():
                await save_setting(session, "supervisor.task_queue", [1, 2])

        await save_task_queue(tmp_path, [10])

        async with await get_session(project_dir=tmp_path) as session:
            queue = await get_setting(session, "supervisor.task_queue")
        assert queue == [10]

    async def test_save_with_none_project_dir(self, tmp_path, monkeypatch) -> None:
        """Verify save_task_queue handles None project_dir."""
        from sova.config.db_loader import get_setting, save_task_queue
        from sova.db.session import get_session

        monkeypatch.chdir(tmp_path)
        await save_task_queue(None, [1])

        async with await get_session(project_dir=None) as session:
            queue = await get_setting(session, "supervisor.task_queue")
        assert queue == [1]

    async def test_load_returns_empty_when_unset(self, tmp_path) -> None:
        """load_task_queue returns [] when no queue is stored."""
        from sova.config.db_loader import load_task_queue

        result = await load_task_queue(tmp_path)
        assert result == []

    async def test_load_returns_saved_queue(self, tmp_path) -> None:
        """load_task_queue returns the queue that was saved."""
        from sova.config.db_loader import load_task_queue, save_task_queue

        await save_task_queue(tmp_path, [10, 20, 30])
        result = await load_task_queue(tmp_path)
        assert result == [10, 20, 30]


class TestSupervisorPersonaEndpoints:
    """Tests for persona GET and POST /persona/open endpoints."""

    @pytest.fixture
    def app(self):
        from sova.dashboard.app import create_app

        with patch("sova.dashboard.app.recover_stale_runs", new_callable=AsyncMock):
            with patch("sova.dashboard.app.list_projects", return_value={}):
                return create_app(project_dir=Path.cwd())

    async def test_get_persona_success(self, app, tmp_path: Path) -> None:
        persona_info = {"content": "Test persona", "path": str(tmp_path / "persona.md"), "exists": True}
        with (
            patch("sova.dashboard.routers.supervisor.load_config") as mock_cfg,
            patch("sova.supervisor.persona.get_persona_info", return_value=persona_info),
        ):
            mock_cfg.return_value.supervisor.persona_path = str(tmp_path / "persona.md")
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.get("/api/supervisor/persona")
        assert resp.status_code == 200
        assert resp.json()["content"] == "Test persona"

    async def test_get_persona_error_returns_500(self, app) -> None:
        with patch("sova.dashboard.routers.supervisor.load_config", side_effect=RuntimeError("bad config")):
            async with AsyncClient(
                transport=ASGITransport(app=app, raise_app_exceptions=False), base_url="http://test"
            ) as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.get("/api/supervisor/persona")
        assert resp.status_code == 500
        assert resp.json()["detail"] == "Internal error"

    async def test_open_persona_config_error_returns_500(self, app) -> None:
        with patch("sova.dashboard.routers.supervisor.load_config", side_effect=RuntimeError("no config")):
            async with AsyncClient(
                transport=ASGITransport(app=app, raise_app_exceptions=False), base_url="http://test"
            ) as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.post("/api/supervisor/persona/open")
        assert resp.status_code == 500
        assert resp.json()["detail"] == "Internal error"

    async def test_open_persona_no_editor_returns_400(self, app, tmp_path: Path) -> None:
        with (
            patch("sova.dashboard.routers.supervisor.load_config") as mock_cfg,
            patch("sova.supervisor.persona.ensure_persona_exists", return_value=tmp_path / "persona.md"),
            patch("sova.oversight.persona.get_open_command", return_value=None),
        ):
            mock_cfg.return_value.supervisor.persona_path = str(tmp_path / "persona.md")
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.post("/api/supervisor/persona/open")
        assert resp.status_code == 400
        assert "No editor command" in resp.json()["detail"]

    async def test_open_persona_editor_not_found_returns_400(self, app, tmp_path: Path) -> None:
        with (
            patch("sova.dashboard.routers.supervisor.load_config") as mock_cfg,
            patch("sova.supervisor.persona.ensure_persona_exists", return_value=tmp_path / "persona.md"),
            patch("sova.oversight.persona.get_open_command", return_value="nonexistent-editor"),
            patch("asyncio.create_subprocess_exec", new_callable=AsyncMock, side_effect=FileNotFoundError()),
        ):
            mock_cfg.return_value.supervisor.persona_path = str(tmp_path / "persona.md")
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.post("/api/supervisor/persona/open")
        assert resp.status_code == 400
        assert "not found" in resp.json()["detail"]

    async def test_open_persona_subprocess_error_is_a_500_not_a_client_error(self, app, tmp_path: Path) -> None:
        """A spawn failure other than a missing opener (permission, resources) is the host's fault."""
        with (
            patch("sova.dashboard.routers.supervisor.load_config") as mock_cfg,
            patch("sova.supervisor.persona.ensure_persona_exists", return_value=tmp_path / "persona.md"),
            patch("sova.oversight.persona.get_open_command", return_value="code"),
            patch("asyncio.create_subprocess_exec", new_callable=AsyncMock, side_effect=PermissionError("EPERM")),
        ):
            mock_cfg.return_value.supervisor.persona_path = str(tmp_path / "persona.md")
            async with AsyncClient(
                transport=ASGITransport(app=app, raise_app_exceptions=False), base_url="http://test"
            ) as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.post("/api/supervisor/persona/open")
        assert resp.status_code == 500
        assert resp.json() == {"detail": "Internal error"}
        assert "EPERM" not in resp.text

    async def test_open_persona_success(self, app, tmp_path: Path) -> None:
        with (
            patch("sova.dashboard.routers.supervisor.load_config") as mock_cfg,
            patch("sova.supervisor.persona.ensure_persona_exists", return_value=tmp_path / "persona.md"),
            patch("sova.oversight.persona.get_open_command", return_value="code"),
            patch("asyncio.create_subprocess_exec", new_callable=AsyncMock),
        ):
            mock_cfg.return_value.supervisor.persona_path = str(tmp_path / "persona.md")
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.post("/api/supervisor/persona/open")
        assert resp.status_code == 200
        assert resp.json()["status"] == "spawned"


class TestAutoResearchDefault:
    """Verify auto_research defaults to False per architecture.md."""

    def test_auto_research_defaults_to_false(self) -> None:
        from sova.config.models import SupervisorConfig

        cfg = SupervisorConfig()
        assert cfg.auto_research is False


class TestMaybeMigrateQueueFromToml:
    """Tests for maybe_migrate_queue_from_toml one-time migration."""

    @pytest.fixture
    def project_dir(self, tmp_path):
        return tmp_path

    @pytest.fixture(autouse=True)
    def _reset_flag(self):
        import sova.dashboard.services.supervisor_service as sup_mod

        sup_mod.reset_toml_migrated()
        yield
        sup_mod.reset_toml_migrated()

    async def test_skips_when_already_migrated(self) -> None:
        import sova.dashboard.services.supervisor_service as sup_mod

        project_dir = Path("/already-done")
        sup_mod._toml_migrated.add(str(project_dir))
        mock_read = AsyncMock()
        with patch("sova.dashboard.services.supervisor_service.read_queue", mock_read):
            await sup_mod.maybe_migrate_queue_from_toml(project_dir)
        mock_read.assert_not_called()

    async def test_skips_when_toml_queue_empty(self, project_dir) -> None:
        import sova.dashboard.services.supervisor_service as sup_mod

        mock_cfg = MagicMock()
        mock_cfg.supervisor.task_queue = []
        mock_persist = AsyncMock()
        with (
            patch("sova.dashboard.services.supervisor_service.load_config", return_value=mock_cfg),
            patch("sova.dashboard.services.supervisor_service.persist_queue", mock_persist),
        ):
            await sup_mod.maybe_migrate_queue_from_toml(project_dir)

        mock_persist.assert_not_called()
        assert str(project_dir) in sup_mod._toml_migrated

    async def test_migrates_toml_queue_to_db(self, project_dir) -> None:
        from sova.config.db_loader import load_task_queue
        from sova.dashboard.services.supervisor_service import maybe_migrate_queue_from_toml

        mock_cfg = MagicMock()
        mock_cfg.supervisor.task_queue = [10, 20, 30]
        with patch("sova.dashboard.services.supervisor_service.load_config", return_value=mock_cfg):
            await maybe_migrate_queue_from_toml(project_dir)

        loaded = await load_task_queue(project_dir)
        assert loaded == [10, 20, 30]

    async def test_does_not_overwrite_existing_db_value(self, project_dir) -> None:
        from sova.config.db_loader import load_task_queue, save_task_queue
        from sova.dashboard.services.supervisor_service import maybe_migrate_queue_from_toml

        await save_task_queue(project_dir, [99])

        mock_cfg = MagicMock()
        mock_cfg.supervisor.task_queue = [10, 20]
        with patch("sova.dashboard.services.supervisor_service.load_config", return_value=mock_cfg):
            await maybe_migrate_queue_from_toml(project_dir)

        loaded = await load_task_queue(project_dir)
        assert loaded == [99]

    async def test_exception_is_swallowed(self) -> None:
        import sova.dashboard.services.supervisor_service as sup_mod

        project_dir = Path("/nonexistent")
        with (
            patch("sova.dashboard.services.supervisor_service.load_config", side_effect=RuntimeError("boom")),
            capture_logs() as logs,
        ):
            await sup_mod.maybe_migrate_queue_from_toml(project_dir)

        assert [e["event"] for e in logs if e["log_level"] == "debug"] == ["supervisor.queue.toml_migration_skipped"]
        # A failed migration is not marked done, so the next call retries it.
        assert str(project_dir) not in sup_mod._toml_migrated


class TestDeduplicate:
    def test_preserves_first_occurrence(self) -> None:
        from sova.dashboard.services.supervisor_service import deduplicate

        assert deduplicate([3, 1, 2, 1, 3]) == [3, 1, 2]

    def test_empty_list(self) -> None:
        from sova.dashboard.services.supervisor_service import deduplicate

        assert deduplicate([]) == []

    def test_no_duplicates(self) -> None:
        from sova.dashboard.services.supervisor_service import deduplicate

        assert deduplicate([1, 2, 3]) == [1, 2, 3]
