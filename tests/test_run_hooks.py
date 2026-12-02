"""``sova.runs`` reaches the dashboard only through the hooks it registers (#1273)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from sova.dashboard.run_hooks import register_dashboard_run_hooks
from sova.runs import hooks
from sova.runs.hooks import RunHooks, clear_run_hooks, register_run_hooks

REPO_DIR = Path(__file__).parent.parent
RUNS_DIR = REPO_DIR / "sova" / "runs"
RUNS_MODULES = sorted(p.stem for p in RUNS_DIR.glob("*.py") if p.stem != "__init__")


@pytest.mark.parametrize("module", RUNS_MODULES)
def test_each_runs_module_imports_alone_without_loading_the_dashboard(module: str) -> None:
    """A fresh interpreter catches an import cycle inside the package that a warm test process would hide."""
    code = (
        f"import sys, sova.runs.{module}\n"
        "loaded = sorted(m for m in sys.modules if m.startswith('sova.dashboard'))\n"
        "assert not loaded, loaded\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_DIR, capture_output=True, text=True, timeout=60, check=False
    )
    assert result.returncode == 0, result.stderr


class TestWithNoHooksRegistered:
    @pytest.fixture(autouse=True)
    def _no_hooks(self) -> None:
        clear_run_hooks()

    async def test_announcements_are_silent_no_ops(self, tmp_path: Path) -> None:
        hooks.emit_feed("title", severity="warning")
        await hooks.broadcast_event("agent_finished", tmp_path, extra={"run_id": 1})
        hooks.handoff_changed()
        assert hooks.work_items_changed(tmp_path, 7) is False

    def test_a_verdict_read_raises(self) -> None:
        with pytest.raises(RuntimeError, match="verdict reader"):
            hooks.verdicts()


class TestAFailingHook:
    @pytest.fixture(autouse=True)
    def _failing_hooks(self) -> None:
        boom = MagicMock(side_effect=RuntimeError("hook broke"))
        register_run_hooks(RunHooks(emit_feed=boom, work_items_changed=boom, handoff_changed=boom))

    def test_is_logged_and_never_reaches_the_caller(self, tmp_path: Path) -> None:
        with patch.object(hooks.log, "warning") as warning:
            hooks.emit_feed("title")
            hooks.handoff_changed()
            assert hooks.work_items_changed(tmp_path, prs=False) is False
        assert [call.args[0] for call in warning.call_args_list] == [
            "hooks.emit_feed_failed",
            "hooks.handoff_changed_failed",
            "hooks.work_items_changed_failed",
        ]
        assert all(call.kwargs.get("exc_info") is True for call in warning.call_args_list)


def test_registering_again_replaces_the_previous_hooks() -> None:
    first, second = MagicMock(), MagicMock()
    register_run_hooks(RunHooks(emit_feed=first))
    register_run_hooks(RunHooks(emit_feed=second))
    hooks.emit_feed("title")
    first.assert_not_called()
    second.assert_called_once()


class TestDashboardHooks:
    @pytest.fixture(autouse=True)
    def _dashboard(self) -> None:
        register_dashboard_run_hooks()

    def test_a_feed_line_reaches_the_feed_service_with_its_severity(self) -> None:
        from sova.work.feed import FeedEventSeverity

        with patch("sova.work.feed.emit_safe") as emit_safe:
            hooks.emit_feed("#7 Developer failed", severity="error", category="agent", metadata={"run_id": 3})
        emit_safe.assert_called_once_with(
            "#7 Developer failed",
            severity=FeedEventSeverity.error,
            detail=None,
            category="agent",
            metadata={"run_id": 3},
        )

    async def test_a_socket_event_is_broadcast_to_the_runs_own_project(self, tmp_path: Path) -> None:
        manager = MagicMock(broadcast_event=AsyncMock())
        with patch("sova.dashboard.routers.agents._ws_manager", manager):
            await hooks.broadcast_event("agent_finished", tmp_path, extra={"run_id": 3})
        manager.broadcast_event.assert_awaited_once_with("agent_finished", tmp_path, extra={"run_id": 3})

    def test_the_verdict_reader_is_the_work_verdict_module(self) -> None:
        from sova.work import verdict as work_verdict

        assert hooks.verdicts() is work_verdict

    def test_a_finished_run_drops_the_work_item_caches(self, tmp_path: Path) -> None:
        with patch(
            "sova.dashboard.services.work_refresh_service.invalidate_work_item_caches", return_value=True
        ) as invalidate:
            assert hooks.work_items_changed(tmp_path, 7, prs=False) is True
        invalidate.assert_called_once_with(tmp_path, 7, prs=False, every_verdict=False)

    def test_a_handoff_write_drops_the_handoff_snapshot(self) -> None:
        with patch("sova.dashboard.services.handoff_snapshot.invalidate_handoff_snapshot") as invalidate:
            hooks.handoff_changed()
        invalidate.assert_called_once_with()


class TestEveryProcessHostingRunsInstallsTheDashboardHooks:
    """Finalization invalidates the work-item caches only through the hooks, so each host must install them."""

    @pytest.fixture(autouse=True)
    def _no_hooks(self) -> None:
        clear_run_hooks()

    def test_the_scheduler_server_app(self, tmp_path: Path) -> None:
        from sova.config.models import ProjectConfig
        from sova.dashboard.run_hooks import DASHBOARD_RUN_HOOKS
        from sova.scheduler.server import SOVAServer

        SOVAServer(config=ProjectConfig(project_dir=tmp_path, github_repo="owner/repo")).create_app()

        assert hooks._hooks is DASHBOARD_RUN_HOOKS

    def test_the_cli_callback(self) -> None:
        from typer.testing import CliRunner

        from sova.cli.app import app
        from sova.dashboard.run_hooks import DASHBOARD_RUN_HOOKS

        result = CliRunner().invoke(app, ["audit", "--help"])

        assert result.exit_code == 0, result.output
        assert hooks._hooks is DASHBOARD_RUN_HOOKS
