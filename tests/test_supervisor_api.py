"""Tests for the supervisor dashboard API router and service."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.exc import OperationalError
from structlog.testing import capture_logs

import sova.dashboard.services.supervisor_service as sup_mod
from sova.config.db_loader import TaskQueueConflictError, load_task_queue, save_task_queue
from sova.config.models import ProjectConfig, SupervisorConfig
from sova.dashboard.app import create_app
from sova.dashboard.routers.supervisor import QueueAddRequest, QueueSetRequest
from sova.dashboard.services import daemon_registry as registry_mod
from sova.dashboard.services.daemon_registry import set_daemon_registry
from sova.dashboard.services.supervisor_service import execute_plan_decisions, maybe_migrate_queue_from_toml
from sova.db.models import SupervisorDecision
from sova.db.session import get_session, get_session_factory
from sova.runs.validation import WriteOwnership
from sova.supervisor import decisions as supervisor_decisions
from sova.supervisor.ci_budget import CIBudget
from sova.supervisor.daemon import SupervisorDaemon
from sova.supervisor.decisions import (
    get_decision_counts,
    get_pending_plan,
    get_plan_deferred,
    get_plan_reasoning,
    get_recent_decisions,
    record_planner_outcome,
    remove_plan_items,
    set_pending_plan,
)
from sova.supervisor.progression import ProgressionAction, ProgressionDecision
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


class TestSupervisorService:
    async def test_get_recent_decisions_filter_component(self, seed_decisions) -> None:
        result = await get_recent_decisions(Path.cwd(), component="quota")
        assert len(result) == 1
        assert result[0]["component"] == "quota"

    async def test_get_recent_decisions_filter_event_type(self, seed_decisions) -> None:
        result = await get_recent_decisions(Path.cwd(), event_type="health")
        assert len(result) == 1
        assert result[0]["event_type"] == "health"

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

    def test_only_the_first_of_consecutive_failures_starts_a_run(self, tmp_path: Path) -> None:
        outcomes = ["failure", "failure", "success", "success", "failure"]
        runs = [record_planner_outcome(Path.cwd(), o) for o in outcomes]
        assert [run is not None for run in runs] == [True, False, False, False, True]
        assert runs[0] is not runs[-1]
        assert record_planner_outcome(tmp_path, "failure") is not None


class TestSupervisorRouter:
    @pytest.fixture
    def app(self):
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

    async def test_trigger_poll_with_daemon(self, app) -> None:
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

    async def test_stop_supervisor_success(self, app) -> None:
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

    async def test_get_planner_health_empty(self, app) -> None:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            client.headers.update(_csrf_request_headers(client))
            resp = await client.get("/api/supervisor/planner-health")
            assert resp.status_code == 200
            data = resp.json()
            assert data["success_count"] == 0
            assert data["failure_count"] == 0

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

    async def test_status_and_poll_use_the_startup_projects_daemon_never_a_sole_other(self, app) -> None:
        """Status and poll look up the request's project, like start and stop, never another project's sole daemon."""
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

    async def test_get_decisions_load_config_error(self, app) -> None:
        """GET /supervisor/decisions falls back to project_slug=None when load_config raises."""
        with patch("sova.dashboard.routers.supervisor.load_config", side_effect=Exception("no config")):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.get("/api/supervisor/decisions")
                assert resp.status_code == 200
                assert resp.json()["decisions"] == []


class TestSupervisorPlan:
    """Tests for the supervisor approval plan endpoints and service."""

    @pytest.fixture
    def app(self):
        with patch("sova.dashboard.app.recover_stale_runs", new_callable=AsyncMock):
            with patch("sova.dashboard.app.list_projects", return_value={}):
                return create_app(project_dir=Path.cwd())

    @pytest.fixture(autouse=True)
    def clear_plan(self):
        """Reset the in-memory plan before and after each test."""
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

    async def test_get_plan_returns_empty_when_config_load_fails(self, app) -> None:
        """GET /plan returns empty plan when load_config raises."""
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

    @pytest.mark.parametrize("body", [{}, {"issue_numbers": [42]}], ids=["approve-all", "approve-one"])
    async def test_an_engine_setup_failure_leaves_the_plan_unchanged(self, app, body: dict) -> None:
        """Building the adapter, session factory or engine fails: a 503, and no approved decision is lost."""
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

    async def test_skip_nonexistent_issue_returns_404(self, app) -> None:
        with patch("sova.dashboard.routers.supervisor.load_config") as mock_cfg:
            mock_cfg.return_value = MagicMock(github_repo="test/repo")
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                client.headers.update(_csrf_request_headers(client))
                resp = await client.post("/api/supervisor/plan/skip/999")
        assert resp.status_code == 404


class TestSupervisorDaemonRequireApproval:
    """Tests for require_approval config in the daemon poll loop."""

    @pytest.fixture
    async def session_factory(self):
        return await get_session_factory(Path.cwd())

    async def test_require_approval_stores_plan_without_executing(self, session_factory, tmp_path: Path) -> None:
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


class TestExecutePlanDecisions:
    """Direct tests of execute_plan_decisions to cover lines not reached via mocked approve_plan tests."""

    async def test_execute_plan_decisions_catches_per_decision_exception(self, tmp_path: Path) -> None:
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


class TestMultiProjectPlanIsolation:
    """Tests for project-keyed plan isolation."""

    @pytest.fixture(autouse=True)
    def clear_all_plans(self):
        """Reset all project plans before and after each test."""
        supervisor_decisions._pending_plan.clear()
        supervisor_decisions._plan_reasoning.clear()
        supervisor_decisions._plan_deferred.clear()
        yield
        supervisor_decisions._pending_plan.clear()
        supervisor_decisions._plan_reasoning.clear()
        supervisor_decisions._plan_deferred.clear()

    def test_remove_plan_items_scoped_to_project(self) -> None:
        """remove_plan_items only affects the specified project."""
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


class TestTaskQueueRouter:
    """Tests for the task queue CRUD endpoints."""

    @pytest.fixture
    def project_dir(self, tmp_path):
        return tmp_path

    @pytest.fixture
    def app(self, project_dir):
        # Write a minimal sova.toml so queue writes have a file to update
        (project_dir / "sova.toml").write_text('[project]\ngithub_repo = "test/repo"\n')

        with patch("sova.dashboard.app.recover_stale_runs", new_callable=AsyncMock):
            with patch("sova.dashboard.app.list_projects", return_value={}):
                return create_app(project_dir=project_dir)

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

    async def test_set_queue_with_a_base_keeps_a_concurrent_removal(self, app) -> None:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            client.headers.update(_csrf_request_headers(client))
            await client.post("/api/supervisor/queue", json={"issue_number": 10})
            await client.post("/api/supervisor/queue", json={"issue_number": 20})
            await client.delete("/api/supervisor/queue/10")
            resp = await client.put("/api/supervisor/queue", json={"issue_numbers": [20, 10], "based_on": [10, 20]})
        assert resp.json()["queue"] == [20]

    @pytest.mark.parametrize("only_in_toml", [False, True])
    async def test_set_queue_refuses_when_the_stored_queue_is_not_the_expected_one(
        self, app, project_dir, only_in_toml: bool
    ) -> None:
        """The plan card's order replaces the queue only while it is the one the plan was made from."""
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            client.headers.update(_csrf_request_headers(client))
            if only_in_toml:
                (project_dir / "sova.toml").write_text("[supervisor]\ntask_queue = [10, 20]\n", encoding="utf-8")
            else:
                await client.put("/api/supervisor/queue", json={"issue_numbers": [10, 20]})
            order = {"issue_numbers": [30, 20], "based_on": [10, 20], "expected": [10, 20]}
            first = await client.put("/api/supervisor/queue", json=order)
            again = await client.put("/api/supervisor/queue", json={**order, "issue_numbers": [40]})
            stored = await client.get("/api/supervisor/queue")
        assert (first.status_code, first.json()) == (200, {"queue": [30, 20]})
        assert (again.status_code, again.json()["detail"]) == (409, "The queue changed; reload and retry")
        assert stored.json()["queue"] == [30, 20]

    async def test_a_toml_queue_that_cannot_be_copied_is_not_taken_for_an_empty_one(self, app, project_dir) -> None:
        (project_dir / "sova.toml").write_text("[supervisor]\ntask_queue = [10, 20]\n", encoding="utf-8")
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            client.headers.update(_csrf_request_headers(client))
            sup_mod.reset_toml_migrated()
            with patch.object(sup_mod, "load_config", side_effect=ValueError("bad config")):
                resp = await client.put("/api/supervisor/queue", json={"issue_numbers": [30], "expected": []})
            stored = await client.get("/api/supervisor/queue")
        assert (resp.status_code, resp.json()["detail"]) == (503, "Could not copy the sova.toml queue to the database")
        assert stored.json()["queue"] == [10, 20]

    async def test_set_queue_deduplicates(self, app) -> None:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            client.headers.update(_csrf_request_headers(client))
            resp = await client.put("/api/supervisor/queue", json={"issue_numbers": [5, 5, 10, 5]})
        assert resp.status_code == 200
        assert resp.json()["queue"] == [5, 10]

    async def test_remove_nonexistent_returns_404(self, app) -> None:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            client.headers.update(_csrf_request_headers(client))
            resp = await client.delete("/api/supervisor/queue/999")
        assert resp.status_code == 404

    async def test_a_concurrent_queue_write_is_a_409_not_a_server_error(self, app, project_dir) -> None:
        """A save that lost a race to another writer is the client's to reload and retry: 409, logged below error."""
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
        (project_dir / "sova.toml").write_text('[project]\ngithub_repo = "test/repo"\n')

        with patch("sova.dashboard.app.recover_stale_runs", new_callable=AsyncMock):
            with patch("sova.dashboard.app.list_projects", return_value={}):
                return create_app(project_dir=project_dir)

    @staticmethod
    def _registered_daemon(project_dir):
        """Context manager registering a mock daemon for project_dir, restored after."""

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


class TestTaskQueueValidation:
    """Tests for task_queue field validation in SupervisorConfig and QueueAddRequest."""

    def test_task_queue_rejects_zero(self) -> None:
        with pytest.raises(ValueError, match="positive integers"):
            SupervisorConfig(task_queue=[0])

    def test_queue_add_request_rejects_zero(self) -> None:
        with pytest.raises(ValueError):
            QueueAddRequest(issue_number=0)

    def test_queue_add_request_rejects_negative(self) -> None:
        with pytest.raises(ValueError):
            QueueAddRequest(issue_number=-5)

    def test_queue_add_request_accepts_positive(self) -> None:
        req = QueueAddRequest(issue_number=42)
        assert req.issue_number == 42

    def test_queue_set_request_rejects_negative(self) -> None:
        with pytest.raises(ValueError, match="positive integers"):
            QueueSetRequest(issue_numbers=[1, -2, 3])


class TestTaskQueueErrorPaths:
    """Tests for queue error paths: DB write failures, negative numbers."""

    @pytest.fixture
    def project_dir(self, tmp_path):
        return tmp_path

    @pytest.fixture
    def app(self, project_dir):
        (project_dir / "sova.toml").write_text('[project]\ngithub_repo = "test/repo"\n')

        with patch("sova.dashboard.app.recover_stale_runs", new_callable=AsyncMock):
            with patch("sova.dashboard.app.list_projects", return_value={}):
                return create_app(project_dir=project_dir)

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


class TestSupervisorPersonaEndpoints:
    """Tests for persona GET and POST /persona/open endpoints."""

    @pytest.fixture
    def app(self):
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


class TestMaybeMigrateQueueFromToml:
    """Tests for maybe_migrate_queue_from_toml one-time migration."""

    @pytest.fixture
    def project_dir(self, tmp_path):
        return tmp_path

    @pytest.fixture(autouse=True)
    def _reset_flag(self):
        sup_mod.reset_toml_migrated()
        yield
        sup_mod.reset_toml_migrated()

    async def test_skips_when_already_migrated(self) -> None:
        project_dir = Path("/already-done")
        sup_mod._toml_migrated.add(str(project_dir))
        mock_read = AsyncMock()
        with patch("sova.dashboard.services.supervisor_service.read_queue", mock_read):
            await sup_mod.maybe_migrate_queue_from_toml(project_dir)
        mock_read.assert_not_called()

    async def test_skips_when_toml_queue_empty(self, project_dir) -> None:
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
        mock_cfg = MagicMock()
        mock_cfg.supervisor.task_queue = [10, 20, 30]
        with patch("sova.dashboard.services.supervisor_service.load_config", return_value=mock_cfg):
            await maybe_migrate_queue_from_toml(project_dir)

        loaded = await load_task_queue(project_dir)
        assert loaded == [10, 20, 30]

        # A queue the operator emptied is stored, so a later migration (another process) leaves it empty.
        await save_task_queue(project_dir, [])
        sup_mod.reset_toml_migrated()
        with patch("sova.dashboard.services.supervisor_service.load_config", return_value=mock_cfg):
            assert await maybe_migrate_queue_from_toml(project_dir) is True
        assert await load_task_queue(project_dir) == []

    async def test_exception_is_swallowed(self) -> None:
        project_dir = Path("/nonexistent")
        with (
            patch("sova.dashboard.services.supervisor_service.load_config", side_effect=RuntimeError("boom")),
            capture_logs() as logs,
        ):
            assert await sup_mod.maybe_migrate_queue_from_toml(project_dir) is False

        assert [e["event"] for e in logs if e["log_level"] == "debug"] == ["supervisor.queue.toml_migration_skipped"]
        # A failed migration is not marked done, so the next call retries it.
        assert str(project_dir) not in sup_mod._toml_migrated
