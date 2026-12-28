"""Tests for sova.scheduler: watch loop, server daemon."""

from __future__ import annotations

import asyncio
import os
import signal
import time
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import ANY, AsyncMock, MagicMock, patch

import pytest
from structlog.testing import capture_logs

from sova.adapters.base import OriginCheck, Task, TaskState
from sova.config.models import ProjectConfig, ServerConfig, WatchConfig
from sova.scheduler.server import StopResult
from sova.utils import daemon_health
from tests.conftest import skip_in_agent_sandbox

if TYPE_CHECKING:
    from click.testing import Result
    from sqlalchemy.ext.asyncio import AsyncSession

    from sova.scheduler.server import SOVAServer

# Every test in this module runs against the shared per-worker in-memory DB
# (see ``tests/conftest.py:reset_db_rows``).
pytestmark = pytest.mark.usefixtures("reset_db_rows")


@pytest.fixture(autouse=True)
def _isolate_default_pid_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep default PID reads and writes away from the user's running server."""
    monkeypatch.setattr("sova.scheduler.server._DEFAULT_PID_DIR", tmp_path / "global-pids")


def _make_config(**overrides: object) -> ProjectConfig:
    defaults = {
        "github_repo": "owner/repo",
        "max_parallel_agents": 2,
    }
    defaults.update(overrides)
    return ProjectConfig(**defaults)


def _make_task(
    task_id: str = "42",
    title: str = "Test issue",
    state: TaskState = TaskState.BACKLOG,
) -> Task:
    return Task(id=task_id, title=title, body="Body", state=state)


# A project directory with no .claude/specs, so the watch loop's spec hold never fires in these tests.
_NO_SPECS_PROJECT = Path("/nonexistent/sova-test-project")


def _mock_adapter(
    tasks: list[Task] | None = None,
    default_state: TaskState = TaskState.BACKLOG,
) -> AsyncMock:
    adapter = AsyncMock()
    adapter.check_origin.return_value = OriginCheck(trusted=True, reason="test")
    adapter.get_state.return_value = default_state
    adapter.list_tasks.return_value = tasks or []
    adapter.get_task.side_effect = lambda tid: Task(
        id=tid,
        title=f"Issue #{tid}",
        body="Body",
        state=default_state,
    )
    return adapter


def _server_with_watch_health(**health: object) -> SOVAServer:
    """A SOVAServer whose watch loop reports the given ``health()`` payload."""
    from sova.scheduler.server import SOVAServer

    server = SOVAServer(config=_make_config(watch=WatchConfig(interval_idle=60)))
    server._watch_loop = MagicMock()
    server._watch_loop.health.return_value = health
    return server


@pytest.fixture
def hub_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """The one project ("alpha") registered on the hub under test, its database probe answering "ok"."""
    from sova.config import registry

    monkeypatch.delenv("SOVA_DATABASE_URL", raising=False)
    project = tmp_path / "alpha"
    (project / ".claude").mkdir(parents=True)
    registry.register_project(project, slug="alpha")
    with patch("sova.db.health.check_db_health", new=AsyncMock(return_value="ok")):
        yield project


def _scan_age_iso(seconds_ago: float) -> str:
    """An ISO-8601 UTC timestamp ``seconds_ago`` seconds in the past."""
    return (datetime.now(UTC) - timedelta(seconds=seconds_ago)).isoformat()


def _invoke_install_service(
    service_type: str,
    *,
    home_dir: Path,
    project_dir: Path | None,
    sova_bin: str = "/usr/bin/sova",
    private_tmp_roots: tuple[Path, ...] = (),
    extra_args: tuple[str, ...] = (),
) -> Result:
    """Run ``install-service`` with ``$HOME`` and the resolved sova binary stubbed out.

    ``private_tmp_roots`` defaults to empty (the PrivateTmp=true /tmp guard never
    fires): pytest's own ``tmp_path`` fixture lives under the host's real /tmp on
    Linux, which would otherwise make every systemd test here collide with that
    guard. Only the tests exercising the guard itself pass the real roots.
    """
    from typer.testing import CliRunner

    from sova.cli.commands.server import app

    with (
        patch("pathlib.Path.home", return_value=home_dir),
        patch("shutil.which", return_value=sova_bin),
        # _DEFAULT_PID_DIR is a module-level constant bound at import time from the
        # real Path.home(), so the patch above alone does not redirect it: the
        # newsyslog config generator falls back to it whenever project_dir has no
        # .claude/, and without this it would create a directory under the real
        # developer/CI home instead of the test's sandbox.
        patch("sova.scheduler.server._DEFAULT_PID_DIR", home_dir / ".config" / "sova"),
        patch("sova.cli.commands.server._PRIVATE_TMP_ROOTS", private_tmp_roots),
    ):
        project_args = ["--project", str(project_dir)] if project_dir is not None else []
        return CliRunner().invoke(app, ["install-service", "--type", service_type, *project_args, *extra_args])


def _cli_output(result: Result) -> str:
    """Combined stdout and stderr of a CliRunner result.

    Rich writes errors to either stream depending on the runner's configuration,
    so every assertion on an install-service message has to look at both.
    """
    return result.stdout + (result.stderr or "")


def _flat_output(result: Result) -> str:
    """``_cli_output`` with Rich's line wrapping undone, for matching a sentence that may span lines."""
    return " ".join(_cli_output(result).split())


# ---------------------------------------------------------------------------
# WatchLoop tests
# ---------------------------------------------------------------------------


class TestWatchLoop:
    """Tests for sova.scheduler.watch.WatchLoop."""

    async def test_scan_finds_actionable_tasks(self) -> None:
        from sova.scheduler.watch import WatchLoop

        tasks = [
            _make_task("1", "Backlog task", TaskState.BACKLOG),
            _make_task("2", "Done task", TaskState.DONE),
            _make_task("3", "Triaged task", TaskState.TRIAGED),
        ]
        adapter = _mock_adapter(tasks=tasks)
        config = _make_config()

        loop = WatchLoop(config=config, adapter=adapter, project_dir=_NO_SPECS_PROJECT)
        actionable = await loop.scan()

        assert len(actionable) == 2
        # Sorted by pipeline priority: TRIAGED before BACKLOG
        assert actionable[0].id == "3"
        assert actionable[1].id == "1"

    async def test_scan_returns_empty_when_no_tasks(self) -> None:
        from sova.scheduler.watch import WatchLoop

        adapter = _mock_adapter(tasks=[])
        config = _make_config()

        loop = WatchLoop(config=config, adapter=adapter, project_dir=_NO_SPECS_PROJECT)
        actionable = await loop.scan()

        assert actionable == []

    async def test_scan_orders_by_pipeline_stage(self) -> None:
        from sova.scheduler.watch import WatchLoop

        tasks = [
            _make_task("1", "Backlog", TaskState.BACKLOG),
            _make_task("2", "Researched", TaskState.RESEARCHED),
            _make_task("3", "Triaged", TaskState.TRIAGED),
        ]
        adapter = _mock_adapter(tasks=tasks)
        config = _make_config()

        loop = WatchLoop(config=config, adapter=adapter, project_dir=_NO_SPECS_PROJECT)
        actionable = await loop.scan()

        # Researched tasks are most ready, then triaged, then backlog
        assert actionable[0].id == "2"
        assert actionable[1].id == "3"
        assert actionable[2].id == "1"

    async def test_run_processes_one_cycle_then_stops(self) -> None:
        from sova.scheduler.watch import WatchLoop

        tasks = [_make_task("1", state=TaskState.RESEARCHED)]
        adapter = _mock_adapter(tasks=tasks)
        config = _make_config(watch=WatchConfig(veto_seconds=1))

        loop = WatchLoop(config=config, adapter=adapter, project_dir=_NO_SPECS_PROJECT)

        call_count = 0

        async def mock_process(task: Task) -> bool:
            nonlocal call_count
            call_count += 1
            loop.stop()
            return True

        loop.process_task = mock_process  # type: ignore[assignment]
        await loop.run()

        assert call_count == 1

    @pytest.mark.parametrize(
        "held_sequence",
        [
            pytest.param([True, True], id="held-at-scan"),
            # The checkout moves during the veto wait: the hold is checked again before dispatch.
            pytest.param([False, True], id="held-after-veto"),
        ],
    )
    async def test_run_holds_tasks_while_a_restart_is_required(self, held_sequence: list[bool]) -> None:
        """A server running older code than its checkout dispatches nothing and asks for a restart (#1675)."""
        from sova.scheduler import watch as watch_module
        from sova.scheduler.watch import WatchLoop

        loop = WatchLoop(
            config=_make_config(),
            adapter=_mock_adapter(tasks=[_make_task("1", state=TaskState.RESEARCHED)]),
            project_dir=_NO_SPECS_PROJECT,
        )
        loop._running = True
        loop.process_task = AsyncMock()  # type: ignore[method-assign]
        with (
            # The veto always passes and no other hold applies, so only the restart hold can keep the task from
            # starting.
            patch.object(loop, "check_veto", AsyncMock(return_value=True)),
            patch.object(loop, "hold_reason", AsyncMock(return_value=None)),
            patch.object(watch_module, "automatic_starts_held", side_effect=held_sequence),
            patch.object(watch_module, "notify_restart_required_once") as notify_once,
        ):
            acted = await loop._run_cycle()

        # A held cycle counts as idle: the loop sleeps its idle interval rather than retrying at the active one.
        assert acted is False
        loop.process_task.assert_not_awaited()
        notify_once.assert_called_once()

    async def test_veto_window_skips_task_when_vetoed(self) -> None:
        from sova.scheduler.watch import WatchLoop

        config = _make_config(watch=WatchConfig(veto_seconds=1))
        adapter = _mock_adapter()
        loop = WatchLoop(config=config, adapter=adapter, project_dir=_NO_SPECS_PROJECT)

        # Short veto window expires without interruption, task proceeds
        task = _make_task("42", state=TaskState.BACKLOG)
        can_proceed = await loop.check_veto(task)
        assert can_proceed is True

    async def test_is_running_reflects_state(self) -> None:
        from sova.scheduler.watch import WatchLoop

        config = _make_config()
        adapter = _mock_adapter()
        loop = WatchLoop(config=config, adapter=adapter, project_dir=_NO_SPECS_PROJECT)

        assert loop.is_running is False
        # After calling stop it should still be False
        loop.stop()
        assert loop.is_running is False

    async def test_health_returns_initial_metrics(self) -> None:
        from sova.scheduler.watch import WatchLoop

        config = _make_config()
        adapter = _mock_adapter()
        loop = WatchLoop(config=config, adapter=adapter, project_dir=_NO_SPECS_PROJECT)

        health = loop.health()

        assert "uptime_seconds" in health
        assert health["uptime_seconds"] >= 0
        assert health["scans_total"] == 0
        assert health["errors_total"] == 0
        assert health["last_scan_at"] is None
        assert health["processing"] is False

    async def test_health_tracks_scan_count(self) -> None:
        from sova.scheduler.watch import WatchLoop

        tasks = [_make_task("1", state=TaskState.TRIAGED)]
        adapter = _mock_adapter(tasks=tasks)
        config = _make_config()
        loop = WatchLoop(config=config, adapter=adapter, project_dir=_NO_SPECS_PROJECT)

        await loop.scan()
        await loop.scan()

        health = loop.health()
        assert health["scans_total"] == 2
        assert health["last_scan_at"] is not None


# ---------------------------------------------------------------------------
# SOVAServer tests
# ---------------------------------------------------------------------------


class TestSOVAServer:
    """Tests for sova.scheduler.server.SOVAServer."""

    async def test_create_server(self) -> None:
        from sova.scheduler.server import SOVAServer

        config = _make_config()
        server = SOVAServer(config=config, host="127.0.0.1", port=8111)

        assert server.host == "127.0.0.1"
        assert server.port == 8111

    async def test_server_creates_dashboard_app(self) -> None:
        from sova.scheduler.server import SOVAServer

        config = _make_config()
        server = SOVAServer(config=config)
        app = server.create_app()

        assert app is not None
        assert app.title == "SOVA Dashboard"

    async def test_multi_project_server_scopes_csrf_guard_to_bind_address(self) -> None:
        """The multi-project branch must thread host/port into the dashboard's origin guard."""
        from sova.scheduler.server import SOVAServer

        config = _make_config()
        server = SOVAServer(config=config, host="127.0.0.1", port=9123, multi_project=True)
        app = server.create_app()

        assert app.state.is_loopback_bind is True
        assert "http://127.0.0.1:9123" in app.state.allowed_origins

    async def test_server_health_endpoint_returns_metrics(self) -> None:
        import httpx
        from httpx import ASGITransport

        from sova.scheduler.server import SOVAServer

        config = _make_config()
        server = SOVAServer(config=config)
        app = server.create_app()

        async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.get("/api/scheduler/health")

        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "uptime_seconds" in data
        assert "scheduler" in data
        assert data["scheduler"]["running"] in (True, False)
        assert "scans_total" in data["scheduler"]
        assert "errors_total" in data["scheduler"]
        assert "agents" in data
        assert "db" in data

    async def test_server_digest_endpoint_returns_summary(self) -> None:
        import httpx
        from httpx import ASGITransport

        from sova.scheduler.server import SOVAServer

        config = _make_config()
        server = SOVAServer(config=config)
        app = server.create_app()

        async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.get("/api/scheduler/digest")

        assert response.status_code == 200
        data = response.json()
        assert "period_hours" in data
        assert "tasks" in data
        assert "cost_usd" in data
        assert isinstance(data["tasks"]["completed"], int)
        assert isinstance(data["tasks"]["failed"], int)
        assert isinstance(data["cost_usd"], (int, float))

    async def test_digest_summary_keeps_two_decimal_places(self) -> None:
        from decimal import Decimal
        from unittest.mock import AsyncMock, MagicMock, patch

        from sova.scheduler.server import SOVAServer

        server = SOVAServer(config=_make_config())
        session = MagicMock()
        session.close = AsyncMock()
        with (
            patch("sova.scheduler.server.get_session", AsyncMock(return_value=session)),
            patch("sova.scheduler.server.query_digest_stats", AsyncMock(return_value=(2, 1, 0, Decimal("1.5")))),
        ):
            digest = await server._get_scheduler_digest(24)

        assert "$1.50 spent" in digest["summary"]
        assert digest["cost_usd"] == 1.5

    async def test_query_digest_stats_sums_cost_as_a_decimal(self, session: AsyncSession) -> None:
        from decimal import Decimal

        from sova.db.models import CostRecord
        from sova.scheduler.server import query_digest_stats

        cutoff = datetime.now(UTC) - timedelta(hours=1)
        assert await query_digest_stats(session, cutoff) == (0, 0, 0, Decimal("0"))
        *_, empty_total = await query_digest_stats(session, cutoff)
        assert isinstance(empty_total, Decimal)

        session.add_all(
            [
                CostRecord(phase="develop", issue="1", model="m", cost_usd=Decimal("1.25")),
                CostRecord(phase="review", issue="1", model="m", cost_usd=Decimal("0.50")),
            ]
        )
        await session.commit()
        *_, total_cost = await query_digest_stats(session, cutoff)
        assert total_cost == Decimal("1.75")
        assert isinstance(total_cost, Decimal)

    async def test_server_has_scheduler_status_endpoint(self) -> None:
        import httpx
        from httpx import ASGITransport

        from sova.scheduler.server import SOVAServer

        config = _make_config()
        server = SOVAServer(config=config)
        app = server.create_app()

        async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get("/api/scheduler/status")
            assert resp.status_code == 200
            data = resp.json()
            assert "running" in data
            assert "active_tasks" in data

    async def test_server_start_stop_lifecycle(self) -> None:
        from sova.scheduler.server import SOVAServer

        config = _make_config()
        server = SOVAServer(config=config)

        assert server.is_running is False
        # stop before start should not raise
        await server.stop()
        assert server.is_running is False


# ---------------------------------------------------------------------------
# CLI commands: sova server start/stop/status
# ---------------------------------------------------------------------------


class TestServerCLI:
    """Tests for sova server CLI subcommands."""

    def test_server_help(self) -> None:
        from typer.testing import CliRunner

        from sova.cli.app import app

        runner = CliRunner()
        result = runner.invoke(app, ["server", "--help"])
        assert result.exit_code == 0
        assert "start" in result.output
        assert "stop" in result.output
        assert "status" in result.output

    def test_server_start_help(self) -> None:
        from typer.testing import CliRunner

        from sova.cli.app import app

        runner = CliRunner()
        result = runner.invoke(app, ["server", "start", "--help"])
        assert result.exit_code == 0
        assert "host" in result.output.lower() or "port" in result.output.lower()

    def test_server_status_shows_not_running(self, tmp_path: Path) -> None:
        from typer.testing import CliRunner

        from sova.cli.app import app

        runner = CliRunner()
        # status() must be patched at its function-local import site (sova.scheduler.server),
        # not sova.cli.commands.server, because it re-imports read_pid_file on every call.
        # _is_port_listening is also patched so the test never depends on real machine state
        # (e.g. a dev dashboard actually listening on the default port).
        with (
            patch("sova.scheduler.server.read_pid_file", return_value=None) as mock_read_pid,
            patch("sova.scheduler.server._is_port_listening", return_value=False),
        ):
            result = runner.invoke(app, ["server", "status", "--project", str(tmp_path)])
        # --project names the server, so only its own PID file is read (no global fallback).
        mock_read_pid.assert_called_once_with(ANY, project_dir=tmp_path)
        assert result.exit_code == 0, result.output
        assert result.exception is None
        assert "not running" in result.output.lower() or "stopped" in result.output.lower()

    def test_server_status_shows_orphaned_when_port_listening(self, tmp_path: Path) -> None:
        """status() reports an orphaned server when the PID file is gone but the port is live."""
        from typer.testing import CliRunner

        from sova.cli.app import app

        runner = CliRunner()
        with (
            patch("sova.scheduler.server.read_pid_file", return_value=None),
            patch("sova.scheduler.server._is_port_listening", return_value=True) as mock_listening,
        ):
            result = runner.invoke(app, ["server", "status", "--project", str(tmp_path)])
        assert result.exit_code == 0, result.output
        assert result.exception is None
        assert "orphaned" in result.output.lower()
        assert mock_listening.called

    def test_server_status_shows_running(self, tmp_path: Path) -> None:
        from typer.testing import CliRunner

        from sova.cli.app import app

        runner = CliRunner()
        with patch("sova.scheduler.server.read_pid_file", return_value=12345) as mock_read_pid:
            result = runner.invoke(app, ["server", "status", "--project", str(tmp_path)])
        mock_read_pid.assert_called_once_with(ANY, project_dir=tmp_path)
        assert result.exit_code == 0, result.output
        assert result.exception is None
        assert "running" in result.output.lower()
        assert "12345" in result.output


class TestMultiProjectPidDiscovery:
    """status/stop/restart find a multi-project server, whose PID file is the global one (#1423)."""

    @pytest.fixture
    def dirs(self, tmp_path: Path) -> Iterator[tuple[Path, Path]]:
        project = tmp_path / "proj"
        (project / ".claude").mkdir(parents=True)
        global_dir = tmp_path / "global"
        global_dir.mkdir()
        with patch("sova.scheduler.server._DEFAULT_PID_DIR", global_dir):
            yield project, global_dir

    @staticmethod
    def _invoke(args: list[str], *, has_projects: bool) -> Result:
        from typer.testing import CliRunner

        from sova.cli.commands.server import app

        with (
            patch("sova.config.registry.has_projects", return_value=has_projects),
            patch("sova.scheduler.server._is_port_listening", return_value=False),
        ):
            return CliRunner().invoke(app, args)

    def test_status_reports_global_pid_in_multi_mode(self, dirs: tuple[Path, Path]) -> None:
        project, global_dir = dirs
        (global_dir / "sova-server.pid").write_text("4242", encoding="utf-8")
        with (
            patch("sova.scheduler.server.is_process_alive", return_value=True),
            patch("pathlib.Path.cwd", return_value=project),
        ):
            result = self._invoke(["status"], has_projects=True)
        assert "running (PID 4242)" in _cli_output(result)
        assert "orphaned" not in _cli_output(result)

    def test_status_falls_back_to_global_pid_in_single_mode(self, dirs: tuple[Path, Path]) -> None:
        project, global_dir = dirs
        (global_dir / "sova-server.pid").write_text("4242", encoding="utf-8")
        with (
            patch("sova.scheduler.server.is_process_alive", return_value=True),
            patch("pathlib.Path.cwd", return_value=project),
        ):
            result = self._invoke(["status"], has_projects=False)
        assert "running (PID 4242)" in _cli_output(result)

    def test_status_prefers_live_project_pid_and_keeps_it(self, dirs: tuple[Path, Path]) -> None:
        project, global_dir = dirs
        project_pid = project / ".claude" / "sova-server.pid"
        project_pid.write_text("1111", encoding="utf-8")
        (global_dir / "sova-server.pid").write_text("2222", encoding="utf-8")
        with (
            patch("sova.scheduler.server.is_process_alive", side_effect=lambda pid: pid == 1111),
            patch("pathlib.Path.cwd", return_value=project),
        ):
            result = self._invoke(["status"], has_projects=False)
        assert "running (PID 1111)" in _cli_output(result)
        assert project_pid.exists()

    def test_status_missing_global_dir_is_not_running_and_creates_nothing(self, dirs: tuple[Path, Path]) -> None:
        # No --project and a registry: the global path is primary, read from a directory that does not exist.
        # A read-only lookup must not create it (HOME may be read-only).
        project, global_dir = dirs
        absent = global_dir / "absent" / "sova"
        with (
            patch("sova.scheduler.server._DEFAULT_PID_DIR", absent),
            patch("pathlib.Path.cwd", return_value=project),
        ):
            result = self._invoke(["status"], has_projects=True)
        assert result.exit_code == 0, _cli_output(result)
        assert result.exception is None
        assert "not running" in _cli_output(result)
        assert not absent.exists()
        assert not absent.parent.exists()

    def test_status_dead_global_pid_falls_through_to_port_probe(self, dirs: tuple[Path, Path]) -> None:
        # The global file holds a dead PID and no per-project server runs: the stale file is cleared and the
        # listening port is reported as an orphan.
        from typer.testing import CliRunner

        from sova.cli.commands.server import app

        project, global_dir = dirs
        global_pid = global_dir / "sova-server.pid"
        global_pid.write_text("4242", encoding="utf-8")
        with (
            patch("sova.config.registry.has_projects", return_value=True),
            patch("sova.scheduler.server.is_process_alive", return_value=False),
            patch("sova.scheduler.server._is_port_listening", return_value=True),
            patch("pathlib.Path.cwd", return_value=project),
        ):
            result = CliRunner().invoke(app, ["status"])
        assert result.exit_code == 0, _cli_output(result)
        assert "orphaned" in _cli_output(result)
        assert "running (PID" not in _cli_output(result)
        assert not global_pid.exists()

    def test_status_clears_stale_global_pid_and_reports_live_project_pid(self, dirs: tuple[Path, Path]) -> None:
        project, global_dir = dirs
        project_pid = project / ".claude" / "sova-server.pid"
        global_pid = global_dir / "sova-server.pid"
        project_pid.write_text("1111", encoding="utf-8")
        global_pid.write_text("2222", encoding="utf-8")
        with (
            patch("sova.scheduler.server.is_process_alive", side_effect=lambda pid: pid == 1111),
            patch("pathlib.Path.cwd", return_value=project),
        ):
            result = self._invoke(["status"], has_projects=True)
        assert "running (PID 1111)" in _cli_output(result)
        assert project_pid.exists()
        assert not global_pid.exists()

    def test_stop_clears_stale_global_pid_and_stops_project_server(self, dirs: tuple[Path, Path]) -> None:
        project, global_dir = dirs
        (project / ".claude" / "sova-server.pid").write_text("1111", encoding="utf-8")
        global_pid = global_dir / "sova-server.pid"
        global_pid.write_text("2222", encoding="utf-8")
        with (
            patch("sova.scheduler.server.is_process_alive", side_effect=lambda pid: pid == 1111),
            patch("pathlib.Path.cwd", return_value=project),
            patch("sova.scheduler.server.stop_server", return_value=StopResult.STOPPED) as mock_stop,
        ):
            result = self._invoke(["stop"], has_projects=True)
        assert result.exit_code == 0, _cli_output(result)
        assert mock_stop.call_args.kwargs["project_dir"] == project
        assert not global_pid.exists()

    def test_stop_signals_global_server_not_project_one(self, dirs: tuple[Path, Path]) -> None:
        project, global_dir = dirs
        (global_dir / "sova-server.pid").write_text("4242", encoding="utf-8")
        with (
            patch("sova.scheduler.server.is_process_alive", return_value=True),
            patch("pathlib.Path.cwd", return_value=project),
            patch("sova.scheduler.server.stop_server", return_value=StopResult.STOPPED) as mock_stop,
        ):
            result = self._invoke(["stop"], has_projects=True)
        assert result.exit_code == 0, _cli_output(result)
        assert mock_stop.call_args.kwargs["project_dir"] is None

    @pytest.mark.parametrize("has_projects", [True, False])
    def test_stop_multi_reads_only_the_hub_pid_file(self, dirs: tuple[Path, Path], has_projects: bool) -> None:
        """The hub unit's ExecStop names --multi: it stops the hub whatever the registry says, and never a project
        server started from the same directory."""
        project, global_dir = dirs
        (project / ".claude" / "sova-server.pid").write_text("1111", encoding="utf-8")
        (global_dir / "sova-server.pid").write_text("2222", encoding="utf-8")
        with (
            patch("sova.scheduler.server.is_process_alive", return_value=True),
            patch("pathlib.Path.cwd", return_value=project),
            patch("sova.scheduler.server.stop_server", return_value=StopResult.STOPPED) as mock_stop,
        ):
            result = self._invoke(["stop", "--multi"], has_projects=has_projects)
        assert result.exit_code == 0, _cli_output(result)
        assert mock_stop.call_args.kwargs["project_dir"] is None

    def test_stop_multi_with_no_hub_running_does_not_fall_back_to_a_project_server(
        self, dirs: tuple[Path, Path]
    ) -> None:
        project, _ = dirs
        (project / ".claude" / "sova-server.pid").write_text("1111", encoding="utf-8")
        with (
            patch("sova.scheduler.server.is_process_alive", return_value=True),
            patch("pathlib.Path.cwd", return_value=project),
            patch("sova.scheduler.server.stop_server", return_value=StopResult.NOT_RUNNING) as mock_stop,
        ):
            result = self._invoke(["stop", "--multi"], has_projects=False)
        assert result.exit_code == 0, _cli_output(result)
        assert mock_stop.call_args.kwargs["project_dir"] is None

    def test_restart_keeps_multi_mode_of_stopped_server(self, dirs: tuple[Path, Path]) -> None:
        project, global_dir = dirs
        (global_dir / "sova-server.pid").write_text("4242", encoding="utf-8")
        with (
            patch("sova.scheduler.server.is_process_alive", return_value=True),
            patch("pathlib.Path.cwd", return_value=project),
            patch("sova.scheduler.server.stop_server", return_value=StopResult.STOPPED) as mock_stop,
            patch("sova.cli.commands.server._start_server") as mock_start,
        ):
            result = self._invoke(["restart"], has_projects=True)
        assert result.exit_code == 0, _cli_output(result)
        assert mock_stop.call_args.kwargs["project_dir"] is None
        assert mock_start.call_args.args[-1] is True

    def test_restart_does_not_adopt_global_pid_as_multi_without_registry(self, dirs: tuple[Path, Path]) -> None:
        # A single-project server from before #1423 wrote the global file. Restart stops it there, but with
        # no registered projects it must come back single-project, not as an empty multi-project server.
        project, global_dir = dirs
        (global_dir / "sova-server.pid").write_text("4242", encoding="utf-8")
        with (
            patch("sova.scheduler.server.is_process_alive", return_value=True),
            patch("pathlib.Path.cwd", return_value=project),
            patch("sova.scheduler.server.stop_server", return_value=StopResult.STOPPED) as mock_stop,
            patch("sova.cli.commands.server._start_server") as mock_start,
        ):
            result = self._invoke(["restart"], has_projects=False)
        assert result.exit_code == 0, _cli_output(result)
        assert mock_stop.call_args.kwargs["project_dir"] is None
        assert mock_start.call_args.args[-1] is False

    def test_restart_from_project_without_claude_dir_ignores_single_project_server_pid(self, tmp_path: Path) -> None:
        # A single-project server in a project with no .claude/ used to write the global PID file, which
        # restart then mistook for a multi-project server (#1423).
        from sova.scheduler.server import SOVAServer

        bare = tmp_path / "bare"
        bare.mkdir()
        global_dir = tmp_path / "global"
        global_dir.mkdir()
        with (
            patch("sova.scheduler.server._DEFAULT_PID_DIR", global_dir),
            patch("pathlib.Path.cwd", return_value=bare),
            patch("sova.scheduler.server.stop_server", return_value=StopResult.NOT_RUNNING) as mock_stop,
            patch("sova.cli.commands.server._start_server") as mock_start,
        ):
            server = SOVAServer(config=_make_config(), project_dir=bare)
            with patch("sova.scheduler.server.os.getpid", return_value=4242):
                server._write_pid_file()
            assert not (global_dir / "sova-server.pid").exists()
            assert server._pid_file_path().read_text(encoding="utf-8") == "4242"
            result = self._invoke(["restart"], has_projects=False)
        assert result.exit_code == 0, _cli_output(result)
        assert mock_stop.call_args.kwargs["project_dir"] == bare
        assert mock_start.call_args.args[-1] is False

    def test_single_project_start_from_subdirectory_creates_no_claude_dir(self, tmp_path: Path) -> None:
        # A start from a directory with no .claude/ (a project subdirectory, a scratch dir) must not create
        # one: it would turn that directory into a project root. The PID file goes to the global directory
        # under a per-project name, and status from the same directory finds it.
        from sova.scheduler.server import SOVAServer

        project = tmp_path / "proj"
        sub = project / "src"
        sub.mkdir(parents=True)
        (project / ".claude").mkdir()
        global_dir = tmp_path / "global"
        with (
            patch("sova.scheduler.server._DEFAULT_PID_DIR", global_dir),
            patch("sova.scheduler.server.is_process_alive", return_value=True),
            patch("pathlib.Path.cwd", return_value=sub),
        ):
            server = SOVAServer(config=_make_config(), project_dir=sub)
            with patch("sova.scheduler.server.os.getpid", return_value=4242):
                server._write_pid_file()
            pid_path = server._pid_file_path()
            result = self._invoke(["status"], has_projects=False)
        assert not (sub / ".claude").exists()
        assert (project / ".claude").is_dir()
        assert not (global_dir / "sova-server.pid").exists()
        assert pid_path.parent == global_dir
        assert "running (PID 4242)" in _cli_output(result)

    def test_pid_files_of_projects_without_claude_dir_are_distinct(self, tmp_path: Path) -> None:
        from sova.scheduler.server import _resolve_default_pid_path

        first, second = tmp_path / "a", tmp_path / "b"
        first.mkdir()
        second.mkdir()
        with patch("sova.scheduler.server._DEFAULT_PID_DIR", tmp_path / "global"):
            first_path = _resolve_default_pid_path(first)
            first_again = _resolve_default_pid_path(first)
            second_path = _resolve_default_pid_path(second)
        assert first_path != second_path
        assert first_path.name == first_again.name
        assert first_path.parent == first_again.parent

    def test_default_pid_path_resolution_creates_nothing(self, tmp_path: Path) -> None:
        from sova.scheduler.server import _resolve_default_pid_path

        bare = tmp_path / "bare"
        bare.mkdir()
        global_dir = tmp_path / "absent" / "global"
        with patch("sova.scheduler.server._DEFAULT_PID_DIR", global_dir):
            _resolve_default_pid_path(bare)
            _resolve_default_pid_path(None)
        assert not global_dir.parent.exists()

    def test_lookup_without_claude_dir_does_not_report_global_pid_as_single(self, tmp_path: Path) -> None:
        from sova.scheduler.server import read_pid_file

        bare = tmp_path / "bare"
        bare.mkdir()
        global_dir = tmp_path / "global"
        global_dir.mkdir()
        (global_dir / "sova-server.pid").write_text("4242", encoding="utf-8")
        with (
            patch("sova.scheduler.server._DEFAULT_PID_DIR", global_dir),
            patch("sova.scheduler.server.is_process_alive", return_value=True),
        ):
            assert read_pid_file(project_dir=bare) is None
            assert read_pid_file() == 4242

    def test_explicit_project_never_stops_global_server(self, dirs: tuple[Path, Path]) -> None:
        # A second server for a named project (e.g. on another port) must not reach the multi-project one.
        project, global_dir = dirs
        (global_dir / "sova-server.pid").write_text("4242", encoding="utf-8")
        with (
            patch("sova.scheduler.server.is_process_alive", return_value=True),
            patch("sova.scheduler.server.stop_server", return_value=StopResult.NOT_RUNNING) as mock_stop,
        ):
            result = self._invoke(["stop", "--project", str(project)], has_projects=True)
        assert result.exit_code == 0, _cli_output(result)
        assert mock_stop.call_args.kwargs["project_dir"] == project

    def test_explicit_project_start_is_not_blocked_by_global_server(self, dirs: tuple[Path, Path]) -> None:
        project, global_dir = dirs
        (global_dir / "sova-server.pid").write_text("4242", encoding="utf-8")
        with (
            patch("sova.scheduler.server.is_process_alive", return_value=True),
            patch("sova.cli.commands.server._start_server") as mock_start,
        ):
            result = self._invoke(["start", "--project", str(project), "--port", "8112"], has_projects=True)
        assert result.exit_code == 0, _cli_output(result)
        mock_start.assert_called_once()

    def test_explicit_project_start_refuses_when_global_server_holds_the_port(self, dirs: tuple[Path, Path]) -> None:
        # A same-port start would run the lifespan (and a scheduler) before failing to bind: refuse up front.
        from typer.testing import CliRunner

        from sova.cli.commands.server import app

        project, global_dir = dirs
        (global_dir / "sova-server.pid").write_text("4242", encoding="utf-8")
        with (
            patch("sova.config.registry.has_projects", return_value=True),
            patch("sova.scheduler.server.is_process_alive", return_value=True),
            patch("sova.scheduler.server._is_port_listening", return_value=True),
            patch("sova.cli.commands.server._start_server") as mock_start,
        ):
            result = CliRunner().invoke(app, ["start", "--project", str(project)])
        assert result.exit_code == 1
        assert "already running (PID 4242)" in _cli_output(result)
        mock_start.assert_not_called()

    def test_explicit_project_start_refuses_when_its_own_server_runs(self, dirs: tuple[Path, Path]) -> None:
        project, _ = dirs
        (project / ".claude" / "sova-server.pid").write_text("1111", encoding="utf-8")
        with (
            patch("sova.scheduler.server.is_process_alive", return_value=True),
            patch("sova.cli.commands.server._start_server") as mock_start,
        ):
            result = self._invoke(["start", "--project", str(project), "--port", "8112"], has_projects=False)
        assert result.exit_code == 1
        mock_start.assert_not_called()

    def test_start_from_project_dir_refuses_while_multi_server_runs(self, dirs: tuple[Path, Path]) -> None:
        project, global_dir = dirs
        (global_dir / "sova-server.pid").write_text("4242", encoding="utf-8")
        with (
            patch("sova.scheduler.server.is_process_alive", return_value=True),
            patch("pathlib.Path.cwd", return_value=project),
            patch("sova.cli.commands.server._start_server") as mock_start,
        ):
            result = self._invoke(["start"], has_projects=True)
        assert result.exit_code == 1
        assert "already running (PID 4242)" in _cli_output(result)
        mock_start.assert_not_called()


# ---------------------------------------------------------------------------
# ServerConfig tests
# ---------------------------------------------------------------------------


class TestServerConfig:
    """Tests for sova.config.models.ServerConfig."""

    def test_defaults(self) -> None:
        from sova.config.models import ServerConfig

        cfg = ServerConfig()
        assert cfg.host == "127.0.0.1"
        assert cfg.port == 8111
        assert cfg.pid_file == ""
        assert cfg.scheduler_enabled is False

    def test_env_override(self) -> None:
        from sova.config.models import ServerConfig

        os.environ["SOVA_SERVER_HOST"] = "0.0.0.0"
        os.environ["SOVA_SERVER_PORT"] = "9000"
        try:
            cfg = ServerConfig()
            assert cfg.host == "0.0.0.0"
            assert cfg.port == 9000
        finally:
            os.environ.pop("SOVA_SERVER_HOST", None)
            os.environ.pop("SOVA_SERVER_PORT", None)


# ---------------------------------------------------------------------------
# WatchLoop edge-case tests
# ---------------------------------------------------------------------------


class TestWatchLoopEdgeCases:
    """Additional edge-case tests for WatchLoop."""

    async def test_scan_excludes_done_and_in_review(self) -> None:
        from sova.scheduler.watch import WatchLoop

        tasks = [
            _make_task("1", "Done", TaskState.DONE),
            _make_task("2", "In review", TaskState.IN_REVIEW),
            _make_task("3", "Backlog", TaskState.BACKLOG),
        ]
        adapter = _mock_adapter(tasks=tasks)
        loop = WatchLoop(config=_make_config(), adapter=adapter, project_dir=_NO_SPECS_PROJECT)

        actionable = await loop.scan()
        assert len(actionable) == 1
        assert actionable[0].id == "3"

    @pytest.mark.parametrize("veto_seconds", [0.0, -1.0])
    async def test_check_veto_non_positive_seconds_fast_paths(self, veto_seconds: float) -> None:
        from sova.scheduler.watch import WatchLoop

        config = _make_config()
        adapter = _mock_adapter()
        loop = WatchLoop(config=config, adapter=adapter, project_dir=_NO_SPECS_PROJECT)
        # Bypass validation to test the <= 0 guard in check_veto
        loop._config.watch.veto_seconds = veto_seconds  # type: ignore[assignment]

        task = _make_task("42")
        result = await loop.check_veto(task)
        assert result is True

    async def test_check_veto_cancelled_by_stop(self) -> None:
        from sova.scheduler.watch import WatchLoop

        config = _make_config(watch=WatchConfig(veto_seconds=60))
        adapter = _mock_adapter()
        loop = WatchLoop(config=config, adapter=adapter, project_dir=_NO_SPECS_PROJECT)
        task = _make_task("42")

        async def stop_soon() -> None:
            await asyncio.sleep(0.05)
            loop.stop()

        asyncio.create_task(stop_soon())
        result = await loop.check_veto(task)
        assert result is False

    async def test_run_idle_cycle_then_stop(self) -> None:
        from sova.scheduler.watch import WatchLoop

        adapter = _mock_adapter(tasks=[])
        config = _make_config()
        config.watch.interval_idle = 1  # type: ignore[assignment]
        loop = WatchLoop(config=config, adapter=adapter, project_dir=_NO_SPECS_PROJECT)

        call_count = 0
        original_scan = loop.scan

        async def counting_scan() -> list:
            nonlocal call_count
            call_count += 1
            if call_count >= 2:
                loop.stop()
            return await original_scan()

        loop.scan = counting_scan  # type: ignore[assignment]
        await loop.run()

        assert call_count >= 2

    async def test_run_handles_scan_exception(self) -> None:
        from sova.scheduler.watch import WatchLoop

        adapter = _mock_adapter()
        adapter.list_tasks.side_effect = [RuntimeError("boom"), []]
        config = _make_config()
        config.watch.interval_active = 1  # type: ignore[assignment]
        loop = WatchLoop(config=config, adapter=adapter, project_dir=_NO_SPECS_PROJECT)

        call_count = 0
        original_scan = loop.scan

        async def stop_after_two() -> list:
            nonlocal call_count
            call_count += 1
            if call_count >= 2:
                loop.stop()
            return await original_scan()

        loop.scan = stop_after_two  # type: ignore[assignment]
        await loop.run()

        assert call_count >= 2
        assert loop.is_running is False

    async def test_run_sets_running_flag(self) -> None:
        from sova.scheduler.watch import WatchLoop

        adapter = _mock_adapter(tasks=[])
        config = _make_config()
        config.watch.interval_idle = 1  # type: ignore[assignment]
        loop = WatchLoop(config=config, adapter=adapter, project_dir=_NO_SPECS_PROJECT)
        was_running = False

        original_scan = loop.scan

        async def check_running() -> list:
            nonlocal was_running
            was_running = loop.is_running
            loop.stop()
            return await original_scan()

        loop.scan = check_running  # type: ignore[assignment]
        await loop.run()

        assert was_running is True
        assert loop.is_running is False

    async def test_stop_sets_event_and_flag(self) -> None:
        from sova.scheduler.watch import WatchLoop

        loop = WatchLoop(config=_make_config(), adapter=_mock_adapter(), project_dir=_NO_SPECS_PROJECT)
        assert loop._stop_event.is_set() is False

        loop.stop()
        assert loop.is_running is False
        assert loop._stop_event.is_set() is True


# ---------------------------------------------------------------------------
# read_pid_file / stop_server edge-case tests
# ---------------------------------------------------------------------------


class TestReadPidFile:
    """Tests for sova.scheduler.server.read_pid_file module-level function."""

    def test_read_pid_file_nonexistent(self, tmp_path: Path) -> None:
        from sova.scheduler.server import read_pid_file

        config = _make_config(server={"pid_file": str(tmp_path / "missing.pid")})
        assert read_pid_file(config) is None

    def test_read_pid_file_empty_file(self, tmp_path: Path) -> None:
        from sova.scheduler.server import read_pid_file

        pid_file = tmp_path / "empty.pid"
        pid_file.write_text("")
        config = _make_config(server={"pid_file": str(pid_file)})
        assert read_pid_file(config) is None

    def test_read_pid_file_invalid_content(self, tmp_path: Path) -> None:
        from sova.scheduler.server import read_pid_file

        pid_file = tmp_path / "bad.pid"
        pid_file.write_text("not-a-number")
        config = _make_config(server={"pid_file": str(pid_file)})
        assert read_pid_file(config) is None

    def test_read_pid_file_alive_process(self, tmp_path: Path) -> None:
        from sova.scheduler.server import read_pid_file

        pid_file = tmp_path / "sova.pid"
        pid_file.write_text(str(os.getpid()))
        config = _make_config(server={"pid_file": str(pid_file)})

        result = read_pid_file(config)
        assert result == os.getpid()

    def test_read_pid_file_stale_pid_cleans_up(self, tmp_path: Path) -> None:
        from sova.scheduler.server import read_pid_file

        pid_file = tmp_path / "stale.pid"
        pid_file.write_text("99999999")
        config = _make_config(server={"pid_file": str(pid_file)})

        with patch("sova.scheduler.server.os.kill", side_effect=ProcessLookupError("No such process")):
            result = read_pid_file(config)

        assert result is None
        assert not pid_file.exists(), "stale PID file should be removed"

    def test_read_pid_file_permission_error_treated_as_alive(self, tmp_path: Path) -> None:
        """EPERM means the process exists but we can't signal it: still alive, keep the PID file."""
        from sova.scheduler.server import read_pid_file

        pid_file = tmp_path / "eperm.pid"
        pid_file.write_text("99999999")
        config = _make_config(server={"pid_file": str(pid_file)})

        with patch("sova.scheduler.server.os.kill", side_effect=PermissionError("EPERM")):
            result = read_pid_file(config)

        assert result == 99999999
        assert pid_file.exists(), "PID file must not be removed when the process is still alive"

    def test_read_pid_file_rejects_negative_pid(self, tmp_path: Path) -> None:
        from sova.scheduler.server import read_pid_file

        pid_file = tmp_path / "negative.pid"
        pid_file.write_text("-1")
        config = _make_config(server={"pid_file": str(pid_file)})

        with patch("sova.scheduler.server.os.kill") as mock_kill:
            result = read_pid_file(config)

        assert result is None
        assert not mock_kill.called, "a non-positive PID must never be signalled"

    def test_read_pid_file_rejects_zero_pid(self, tmp_path: Path) -> None:
        from sova.scheduler.server import read_pid_file

        pid_file = tmp_path / "zero.pid"
        pid_file.write_text("0")
        config = _make_config(server={"pid_file": str(pid_file)})

        with patch("sova.scheduler.server.os.kill") as mock_kill:
            result = read_pid_file(config)

        assert result is None
        assert not mock_kill.called, "a non-positive PID must never be signalled"

    def test_read_pid_file_no_config_uses_default(self, tmp_path: Path) -> None:
        from sova.scheduler.server import read_pid_file

        with patch("sova.scheduler.server._DEFAULT_PID_DIR", tmp_path):
            result = read_pid_file(None)
        # tmp_path has no PID file, so result is None
        assert result is None

    def test_read_pid_file_whitespace_around_pid(self, tmp_path: Path) -> None:
        from sova.scheduler.server import read_pid_file

        pid_file = tmp_path / "ws.pid"
        pid_file.write_text(f"  {os.getpid()}  \n")
        config = _make_config(server={"pid_file": str(pid_file)})

        result = read_pid_file(config)
        assert result == os.getpid()


class TestStopServer:
    """Tests for sova.scheduler.server.stop_server module-level function."""

    def test_stop_server_no_running_server(self, tmp_path: Path) -> None:
        from sova.scheduler.server import StopResult, stop_server

        config = _make_config(server={"pid_file": str(tmp_path / "missing.pid")})
        with patch("sova.scheduler.server._is_port_listening", return_value=False):
            assert stop_server(config) is StopResult.NOT_RUNNING

    def test_stop_server_orphaned_port_listening_returns_not_running(self, tmp_path: Path) -> None:
        """No PID file, but something is bound to the configured port: still can't signal it."""
        from sova.scheduler.server import StopResult, stop_server

        config = _make_config(server={"pid_file": str(tmp_path / "missing.pid")})
        with patch("sova.scheduler.server._is_port_listening", return_value=True) as mock_listening:
            result = stop_server(config)

        assert result is StopResult.NOT_RUNNING
        assert mock_listening.called

    def test_stop_server_sends_sigterm(self, tmp_path: Path) -> None:
        from sova.scheduler.server import StopResult, stop_server

        pid_file = tmp_path / "server.pid"
        pid_file.write_text(str(os.getpid()))
        config = _make_config(server={"pid_file": str(pid_file)})

        call_count = 0

        def kill_side_effect(pid: int, sig: int) -> None:
            # Dies on the first liveness poll after SIGTERM is sent.
            nonlocal call_count
            call_count += 1
            if call_count >= 3:
                raise ProcessLookupError("No such process")

        with patch("sova.scheduler.server.os.kill", side_effect=kill_side_effect):
            result = stop_server(config)

        assert result is StopResult.STOPPED
        # call 1: read_pid_file's liveness check (alive). call 2: SIGTERM. call 3: post-SIGTERM
        # liveness poll (dead).
        assert call_count == 3
        assert not pid_file.exists(), "PID file should be removed once death is confirmed"

    def test_stop_server_sigterm_send_fails_returns_failed(self, tmp_path: Path) -> None:
        from sova.scheduler.server import StopResult, stop_server

        pid_file = tmp_path / "server.pid"
        pid_file.write_text(str(os.getpid()))
        config = _make_config(server={"pid_file": str(pid_file)})

        call_count = 0

        def kill_side_effect(pid: int, sig: int) -> None:
            nonlocal call_count
            call_count += 1
            if sig == signal.SIGTERM:
                raise OSError("Permission denied")

        with patch("sova.scheduler.server.os.kill", side_effect=kill_side_effect):
            result = stop_server(config)

        assert result is StopResult.FAILED
        assert pid_file.exists(), "PID file must not be removed when the signal was never delivered"

    def test_stop_server_sigterm_timeout_then_sigkill_succeeds(self, tmp_path: Path) -> None:
        """Process ignores SIGTERM but dies once SIGKILL is sent."""
        from sova.scheduler.server import StopResult, stop_server

        pid_file = tmp_path / "server.pid"
        pid_file.write_text(str(os.getpid()))
        config = _make_config(server={"pid_file": str(pid_file)})

        killed = {"value": False}

        def kill_side_effect(pid: int, sig: int) -> None:
            if sig == signal.SIGKILL:
                killed["value"] = True
                return
            if sig == signal.SIGTERM:
                return
            # signal 0: liveness check
            if killed["value"]:
                raise ProcessLookupError("No such process")

        with (
            patch("sova.scheduler.server.os.kill", side_effect=kill_side_effect),
            patch("sova.scheduler.server._SIGTERM_TIMEOUT_SECONDS", 0.05),
            patch("sova.scheduler.server._SIGKILL_TIMEOUT_SECONDS", 0.5),
            patch("sova.scheduler.server._POLL_INTERVAL_SECONDS", 0.01),
        ):
            result = stop_server(config)

        assert result is StopResult.STOPPED
        assert not pid_file.exists()

    def test_stop_server_sigterm_and_sigkill_both_ignored(self, tmp_path: Path) -> None:
        """Process survives both SIGTERM and SIGKILL within their timeouts: give up, return FAILED."""
        from sova.scheduler.server import StopResult, stop_server

        pid_file = tmp_path / "server.pid"
        pid_file.write_text(str(os.getpid()))
        config = _make_config(server={"pid_file": str(pid_file)})

        with (
            patch("sova.scheduler.server.os.kill", return_value=None),
            patch("sova.scheduler.server._SIGTERM_TIMEOUT_SECONDS", 0.02),
            patch("sova.scheduler.server._SIGKILL_TIMEOUT_SECONDS", 0.02),
            patch("sova.scheduler.server._POLL_INTERVAL_SECONDS", 0.01),
        ):
            result = stop_server(config)

        assert result is StopResult.FAILED
        assert pid_file.exists(), "PID file must be kept when the process could not be confirmed dead"

    def test_stop_server_sigkill_send_fails_returns_failed(self, tmp_path: Path) -> None:
        """SIGTERM times out, and the SIGKILL send itself fails (e.g. permission denied)."""
        from sova.scheduler.server import StopResult, stop_server

        pid_file = tmp_path / "server.pid"
        pid_file.write_text(str(os.getpid()))
        config = _make_config(server={"pid_file": str(pid_file)})

        def kill_side_effect(pid: int, sig: int) -> None:
            if sig == signal.SIGKILL:
                raise OSError("Permission denied")
            # SIGTERM send and liveness polls succeed (process stays alive)

        with (
            patch("sova.scheduler.server.os.kill", side_effect=kill_side_effect),
            patch("sova.scheduler.server._SIGTERM_TIMEOUT_SECONDS", 0.02),
            patch("sova.scheduler.server._POLL_INTERVAL_SECONDS", 0.01),
        ):
            result = stop_server(config)

        assert result is StopResult.FAILED
        assert pid_file.exists()

    def test_stop_server_rejects_non_positive_pid(self, tmp_path: Path) -> None:
        """A PID file containing 0 or a negative value must never reach a signal call."""
        from sova.scheduler.server import StopResult, stop_server

        pid_file = tmp_path / "server.pid"
        pid_file.write_text("0")
        config = _make_config(server={"pid_file": str(pid_file)})

        with (
            patch("sova.scheduler.server.os.kill") as mock_kill,
            patch("sova.scheduler.server._is_port_listening", return_value=False),
        ):
            result = stop_server(config)

        assert result is StopResult.NOT_RUNNING
        assert not mock_kill.called, "a non-positive PID must never be signalled"

    def test_wait_for_pid_death_permission_error_treated_as_alive(self) -> None:
        """EPERM means the process exists but we can't signal it: still alive, not dead."""
        from sova.scheduler.server import _wait_for_pid_death

        with patch("sova.scheduler.server.os.kill", side_effect=PermissionError("EPERM")):
            result = _wait_for_pid_death(12345, timeout=0.05, poll_interval=0.01)

        assert result is False


class TestIsPortListening:
    """Tests for sova.scheduler.server._is_port_listening."""

    @skip_in_agent_sandbox("a local port")
    def test_is_port_listening_true_when_bound(self) -> None:
        import socket

        from sova.scheduler.server import _is_port_listening

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            sock.listen(1)
            port = sock.getsockname()[1]
            assert _is_port_listening("127.0.0.1", port) is True

    @skip_in_agent_sandbox("a local port")
    def test_is_port_listening_false_when_nothing_bound(self) -> None:
        import socket

        from sova.scheduler.server import _is_port_listening

        # Find a free port, then close it immediately so nothing is listening.
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]

        assert _is_port_listening("127.0.0.1", port) is False


# ---------------------------------------------------------------------------
# SOVAServer additional tests
# ---------------------------------------------------------------------------


class TestSOVAServerEdgeCases:
    """Additional edge-case tests for SOVAServer."""

    async def test_health_check_endpoint(self) -> None:
        import httpx
        from httpx import ASGITransport

        from sova.scheduler.server import SOVAServer

        config = _make_config()
        server = SOVAServer(config=config)
        app = server.create_app()

        async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get("/api/health")
            assert resp.status_code == 200
            data = resp.json()
            assert data["status"] == "ok"
            assert "uptime_s" in data
            assert "scheduler_running" in data
            assert "agents_active" in data
            assert "version" in data
            assert "git_sha" in data

    async def test_health_check_returns_503_when_degraded(self) -> None:
        import httpx
        from httpx import ASGITransport

        from sova.scheduler.server import SOVAServer

        server = SOVAServer(config=_make_config())
        app = server.create_app()

        with patch.object(SOVAServer, "_compute_health_status", return_value="degraded"):
            async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                resp = await client.get("/api/health")

        assert resp.status_code == 503
        assert resp.json()["status"] == "degraded"
        assert "version" in resp.json()

    async def test_health_check_reports_an_unreachable_database_as_503(self) -> None:
        import httpx
        from httpx import ASGITransport

        from sova.scheduler.server import SOVAServer

        server = SOVAServer(config=_make_config())
        app = server.create_app()

        with patch("sova.db.health.check_db_health", new=AsyncMock(return_value="fail")):
            async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                resp = await client.get("/api/health")

        assert resp.status_code == 503
        assert resp.json()["database"] == "unreachable"
        assert resp.json()["status"] == "degraded"

    async def test_health_check_reports_the_code_sha_pair_and_restart_flag(self) -> None:
        from sova.scheduler.server import SOVAServer
        from sova.utils.version import CodeStaleness

        server = SOVAServer(config=_make_config())
        stale = CodeStaleness("a" * 40, "b" * 40, True)
        with (
            patch("sova.db.health.check_db_health", new=AsyncMock(return_value="ok")),
            patch("sova.scheduler.server.get_code_staleness", return_value=stale),
        ):
            body = await server._get_health_check()

        assert body["code_sha"] == "a" * 40
        assert body["checkout_sha"] == "b" * 40
        assert body["restart_required"] is True
        assert body["status"] == "ok"

    async def test_stale_code_does_not_degrade_health_or_change_the_status_code(self) -> None:
        import httpx
        from httpx import ASGITransport

        from sova.scheduler.server import SOVAServer
        from sova.utils.version import CodeStaleness

        server = SOVAServer(config=_make_config())
        app = server.create_app()
        stale = CodeStaleness("a" * 40, "b" * 40, True)
        with patch("sova.scheduler.server.get_code_staleness", return_value=stale):
            async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                resp = await client.get("/api/health")

        assert resp.status_code == 200
        assert resp.json()["restart_required"] is True

    async def test_health_check_reports_a_reachable_database(self) -> None:
        from sova.scheduler.server import SOVAServer

        server = SOVAServer(config=_make_config())
        with patch("sova.db.health.check_db_health", new=AsyncMock(return_value="ok")):
            body = await server._get_health_check()

        assert body["database"] == "ok"
        assert body["status"] == "ok"

    async def test_health_reports_push_failures_without_degrading(self, tmp_path: Path) -> None:
        """A phone-alert outage is reported per project, never graded: a service manager must not restart for it."""
        from sova.config.models import NotificationConfig
        from sova.ipc import notifications
        from sova.scheduler.server import SOVAServer

        config = _make_config(notification=NotificationConfig(ntfy_url="https://ntfy.example.com", ntfy_topic="t"))
        server = SOVAServer(config=config, project_dir=tmp_path)
        for _ in range(3):
            notifications.record_push_result(tmp_path, False)
        with (
            patch("sova.db.health.check_db_health", new=AsyncMock(return_value="ok")),
            patch("sova.scheduler.server.load_config", return_value=config),
        ):
            body = await server._get_health_check()

        assert body["status"] == "ok"
        entry = body["push"]["projects"][tmp_path.name]
        assert entry["configured"] is True
        assert entry["consecutive_failures"] == 3
        assert entry["last_success_at"] is None

    async def test_hub_health_reports_push_state_per_registered_project(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Same shape as a single-project server; the registry is isolated by conftest's _isolate_home_config."""
        from sova.config import registry
        from sova.config.models import NotificationConfig
        from sova.ipc import notifications
        from sova.scheduler.server import SOVAServer

        monkeypatch.delenv("SOVA_DATABASE_URL", raising=False)
        # Slugs differ from the directory names, and two directories share a basename.
        projects = {"alpha-work": tmp_path / "work" / "api", "alpha-oss": tmp_path / "oss" / "api"}
        for slug, path in projects.items():
            (path / ".claude").mkdir(parents=True)
            registry.register_project(path, slug=slug)
        (tmp_path / "bare").mkdir()
        registry.register_project(tmp_path / "bare", slug="bare")
        configured = _make_config(notification=NotificationConfig(ntfy_url="https://ntfy.example.com", ntfy_topic="t"))
        server = SOVAServer(config=_make_config(), multi_project=True)
        notifications.record_push_result(projects["alpha-work"], True)
        notifications.record_push_result(projects["alpha-oss"], False)
        with (
            patch("sova.db.health.check_db_health", new=AsyncMock(return_value="ok")),
            patch("sova.scheduler.server.load_config", return_value=configured),
        ):
            body = await server._get_health_check()

        assert list(body["push"]) == ["projects"]
        assert sorted(body["push"]["projects"]) == ["alpha-oss", "alpha-work"]
        work, oss = body["push"]["projects"]["alpha-work"], body["push"]["projects"]["alpha-oss"]
        assert work["consecutive_failures"] == 0
        assert work["last_success_at"] is not None
        assert oss["consecutive_failures"] == 1

    def test_push_report_survives_an_unloadable_config(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A single-project server falls back to its startup config; the hub still reports a failing project."""
        from sova.config import registry
        from sova.config.models import NotificationConfig
        from sova.ipc import notifications
        from sova.scheduler.server import SOVAServer

        monkeypatch.delenv("SOVA_DATABASE_URL", raising=False)
        config = _make_config(notification=NotificationConfig(ntfy_url="https://ntfy.example.com", ntfy_topic="t"))
        single = SOVAServer(config=config, project_dir=tmp_path)
        (tmp_path / "alpha" / ".claude").mkdir(parents=True)
        registry.register_project(tmp_path / "alpha", slug="alpha")
        hub = SOVAServer(config=_make_config(), multi_project=True)
        notifications.record_push_result(tmp_path / "alpha", False)
        notifications.record_push_result(tmp_path / "alpha", False)
        with patch("sova.scheduler.server.load_config", side_effect=RuntimeError("damaged config")):
            single_report = single._push_report()
            hub_report = hub._push_report()

        assert single_report["projects"][tmp_path.name]["configured"] is True
        alpha = hub_report["projects"]["alpha"]
        assert alpha["configured"] is None
        assert alpha["consecutive_failures"] == 2

    async def test_an_unreadable_registry_still_answers_the_degraded_health_body(self) -> None:
        from sova.scheduler.server import SOVAServer

        hub = SOVAServer(config=_make_config(), multi_project=True)
        with (
            patch("sova.config.registry.registry_readable", return_value=False),
            patch("sova.config.registry.list_projects", side_effect=OSError("unreadable registry")),
            patch.object(SOVAServer, "_probe_project_databases", new=AsyncMock(return_value={})),
        ):
            body = await hub._get_health_check()

        assert body["status"] == "degraded"
        assert body["registry"] == "unreadable"
        assert body["push"] == {"projects": {}}
        assert body["projects"] == {}

    async def test_a_stalled_push_report_is_bounded(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A locked project database must not stall the health endpoint a service manager polls."""
        import threading

        from sova.scheduler import server as server_mod
        from sova.scheduler.server import SOVAServer

        release = threading.Event()
        monkeypatch.setattr(server_mod, "_PUSH_REPORT_TIMEOUT_SECONDS", 0.05)
        server = SOVAServer(config=_make_config(), project_dir=tmp_path)
        try:
            with patch.object(SOVAServer, "_push_report", side_effect=lambda: release.wait(5) and {}):
                assert await server._bounded_push_report() == {"projects": {}, "stale": True}
        finally:
            release.set()

    async def test_repeated_stalls_start_one_worker_and_answer_the_last_report(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Each health poll during a stall must not leave another blocked thread in the default executor."""
        import threading

        from sova.scheduler import server as server_mod
        from sova.scheduler.server import SOVAServer

        release = threading.Event()
        started: list[int] = []
        calls = 0

        def report() -> dict:
            nonlocal calls
            calls += 1
            started.append(calls)
            if calls > 1:
                release.wait(5)
            return {"projects": {"alpha": {"consecutive_failures": calls}}}

        monkeypatch.setattr(server_mod, "_PUSH_REPORT_TIMEOUT_SECONDS", 0.05)
        server = SOVAServer(config=_make_config(), project_dir=tmp_path)
        try:
            with patch.object(SOVAServer, "_push_report", side_effect=report):
                first = await server._bounded_push_report()
                assert first == {"projects": {"alpha": {"consecutive_failures": 1}}}
                # The next call starts the worker that stalls; two more polls during it start nothing.
                stale = {**first, "stale": True}
                assert "stale" not in first
                assert await server._bounded_push_report() == stale
                assert await server._bounded_push_report() == stale
                assert await server._bounded_push_report() == stale
                assert started == [1, 2]
                release.set()
                # Wait on the stalled worker itself, then give the fresh one a generous bound: no fixed sleep.
                assert server._push_report_task is not None
                await server._push_report_task
                monkeypatch.setattr(server_mod, "_PUSH_REPORT_TIMEOUT_SECONDS", 30.0)
                fresh = await server._bounded_push_report()
                assert fresh["projects"]["alpha"]["consecutive_failures"] == 3
                assert "stale" not in fresh
        finally:
            release.set()

    async def test_database_probe_reuses_the_dashboard_bounded_probe(self, tmp_path: Path) -> None:
        from sova.scheduler.server import SOVAServer

        server = SOVAServer(config=_make_config(), project_dir=tmp_path)
        with patch("sova.db.health.check_db_health", new=AsyncMock(return_value="ok")) as probe:
            assert await server._probe_database() is True
        probe.assert_awaited_once_with(tmp_path)
        with patch("sova.db.health.check_db_health", new=AsyncMock(return_value="fail")):
            assert await server._probe_database() is False

    async def test_watchdog_is_not_started_without_watchdog_usec(self, monkeypatch) -> None:
        from sova.scheduler.server import SOVAServer

        monkeypatch.delenv("WATCHDOG_USEC", raising=False)
        monkeypatch.delenv("NOTIFY_SOCKET", raising=False)
        server = SOVAServer(config=_make_config())
        with patch("sova.scheduler.server.service.install_sighup_handler"):
            assert server._announce_ready() is None

    async def test_announce_ready_starts_the_watchdog_but_leaves_ready_to_uvicorn(self, monkeypatch) -> None:
        import asyncio

        from sova.scheduler.server import SOVAServer

        monkeypatch.setenv("WATCHDOG_USEC", "60000000")
        monkeypatch.delenv("WATCHDOG_PID", raising=False)
        server = SOVAServer(config=_make_config())
        with (
            patch("sova.scheduler.server.service.install_sighup_handler"),
            patch("sova.scheduler.server.service.sd_notify") as notify,
            patch("sova.scheduler.server.service.watchdog_loop", new=AsyncMock()),
        ):
            task = server._announce_ready()
            assert task is not None
            await asyncio.gather(task)

        notify.assert_not_called()

    async def test_liveness_predicate_ignores_a_stale_watch_loop(self) -> None:
        """A tracker outage stalls the watch loop (health 'degraded') but is not a hung process."""
        from sova.scheduler.server import SOVAServer

        server = SOVAServer(config=_make_config())
        with (
            patch("sova.db.health.check_db_health", new=AsyncMock(return_value="ok")),
            patch.object(SOVAServer, "_compute_health_status", return_value="degraded"),
        ):
            assert await server._is_live() is True
            assert (await server._get_health_check())["status"] == "degraded"
        with patch("sova.db.health.check_db_health", new=AsyncMock(return_value="fail")):
            # An unreachable database is /api/health's 503, not a reason for systemd to restart the process.
            assert await server._is_live() is True
            assert (await server._get_health_check())["status"] == "degraded"

    async def test_watchdog_keeps_pinging_while_scan_raises_adapter_errors(self, monkeypatch) -> None:
        """A persistent AdapterError leaves last_scan_at stale; the server is degraded but alive."""
        import asyncio

        from sova.adapters.base import AdapterError
        from sova.scheduler.server import SOVAServer
        from sova.scheduler.watch import WatchLoop

        monkeypatch.setenv("WATCHDOG_USEC", "100000")
        monkeypatch.delenv("WATCHDOG_PID", raising=False)
        server = SOVAServer(config=_make_config())
        server._start_time = time.monotonic() - 6000  # past the staleness window
        adapter = MagicMock()
        adapter.list_tasks = AsyncMock(side_effect=AdapterError("tracker down"))
        server._watch_loop = WatchLoop(config=_make_config(), adapter=adapter, project_dir=_NO_SPECS_PROJECT)
        for _ in range(3):
            assert await server._watch_loop.scan() == []
        assert server._compute_health_status() == "degraded"

        with (
            patch("sova.db.health.check_db_health", new=AsyncMock(return_value="ok")),
            patch("sova.scheduler.server.service.sd_notify") as notify,
            patch("sova.scheduler.server.service.install_sighup_handler"),
        ):
            task = server._announce_ready()
            assert task is not None
            await asyncio.sleep(0.15)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

        assert any(c.args == ("WATCHDOG=1",) for c in notify.call_args_list)

    def test_health_status_ok_when_scheduler_never_started(self) -> None:
        """No watch loop at all (never started, or disabled) is "ok", not "degraded"."""
        from sova.scheduler.server import SOVAServer

        server = SOVAServer(config=_make_config())
        assert server._compute_health_status() == "ok"

    def test_health_status_ok_when_no_scan_yet(self) -> None:
        """A freshly started loop with no completed scan is "ok", not "degraded"."""
        server = _server_with_watch_health(last_scan_at=None)
        assert server._compute_health_status() == "ok"

    def test_health_status_degraded_when_never_scanned_past_threshold(self) -> None:
        """scan() failing on every attempt since startup (e.g. a persistent
        AdapterError) never sets last_scan_at; "ok" must not hold forever."""
        server = _server_with_watch_health(last_scan_at=None)
        server._start_time = time.monotonic() - 6000
        assert server._compute_health_status() == "degraded"

    def test_health_status_ok_when_scan_is_fresh(self) -> None:
        server = _server_with_watch_health(last_scan_at=_scan_age_iso(0))
        assert server._compute_health_status() == "ok"

    def test_health_status_degraded_when_scan_is_stale(self) -> None:
        server = _server_with_watch_health(last_scan_at=_scan_age_iso(600))
        assert server._compute_health_status() == "degraded"

    def test_health_status_ok_while_processing_a_task(self) -> None:
        """A loop mid-pipeline is busy, not wedged: process_task() runs inline for hours."""
        server = _server_with_watch_health(last_scan_at=_scan_age_iso(6000), processing=True)
        assert server._compute_health_status() == "ok"

    def test_health_status_ok_when_last_scan_at_is_not_a_timestamp(self) -> None:
        """An unparseable or non-string last_scan_at must not escape as a 500."""
        for bad in ("not-a-timestamp", 1234567890):
            server = _server_with_watch_health(last_scan_at=bad)
            assert server._compute_health_status() == "ok"

    @pytest.mark.parametrize(
        ("scheduler_enabled", "multi_project", "started_ago", "crashed", "expected"),
        [
            (True, False, 600.0, False, "degraded"),
            (True, False, 1.0, False, "ok"),
            (True, False, None, False, "ok"),
            (True, False, 1.0, True, "degraded"),
            (False, False, 600.0, False, "ok"),
            (True, True, 600.0, True, "ok"),
        ],
        ids=[
            "loop-gone-after-grace",
            "inside-start-grace",
            "scheduler-not-started-yet",
            "crashed-inside-grace",
            "scheduler-disabled",
            "hub-runs-no-loop",
        ],
    )
    def test_health_status_for_a_missing_watch_loop(
        self,
        scheduler_enabled: bool,
        multi_project: bool,
        started_ago: float | None,
        crashed: bool,
        expected: str,
    ) -> None:
        """Only a single-project server with the scheduler enabled must have a loop; a crash needs no grace."""
        from sova.scheduler.server import SOVAServer

        config = _make_config()
        config.server.scheduler_enabled = scheduler_enabled
        server = SOVAServer(config=config, multi_project=multi_project)
        server._scheduler_started_at = None if started_ago is None else time.monotonic() - started_ago
        server._watch_loop_crashed = crashed

        assert server._compute_health_status() == expected

    async def test_health_check_reports_a_crashed_watch_loop_as_503(self) -> None:
        """The loop task dies on an exception: /api/health must not read the cleared loop as "not started"."""
        import httpx
        from httpx import ASGITransport

        from sova.scheduler.server import SOVAServer

        server = SOVAServer(config=_make_config(server=ServerConfig(scheduler_enabled=True)))
        app = server.create_app()
        crashing_loop = MagicMock()
        crashing_loop.run = AsyncMock(side_effect=RuntimeError("tracker client exploded"))

        with (
            patch("sova.adapters.create_adapter"),
            patch("sova.scheduler.watch.WatchLoop", return_value=crashing_loop),
        ):
            server._start_scheduler()
            await server._watch_task

        # Pin the database probe to ok so the 503 can only come from the crashed loop.
        with patch("sova.db.health.check_db_health", new=AsyncMock(return_value="ok")):
            async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                resp = await client.get("/api/health")

        assert server._watch_loop_crashed is True
        assert resp.status_code == 503
        assert resp.json()["status"] == "degraded"
        assert resp.json()["database"] == "ok"
        assert resp.json()["scheduler_running"] is False

    async def test_health_check_is_503_when_the_database_and_the_watch_loop_both_fail(self) -> None:
        import httpx
        from httpx import ASGITransport

        from sova.scheduler.server import SOVAServer

        server = SOVAServer(config=_make_config())
        app = server.create_app()
        server._watch_loop_crashed = True

        with patch("sova.db.health.check_db_health", new=AsyncMock(return_value="fail")):
            async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                resp = await client.get("/api/health")

        assert resp.status_code == 503
        assert resp.json()["status"] == "degraded"
        assert resp.json()["database"] == "unreachable"

    async def test_hub_health_probes_every_registered_project_database(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """One probe per project; a removed project directory is unreachable and is not recreated by a probe."""
        from sova.config import registry
        from sova.scheduler.server import SOVAServer

        monkeypatch.delenv("SOVA_DATABASE_URL", raising=False)
        for name in ("alpha", "beta", "gone", "bare"):
            (tmp_path / name).mkdir()
            registry.register_project(tmp_path / name, slug=name)
        (tmp_path / "alpha" / ".claude").mkdir()
        (tmp_path / "beta" / ".claude").mkdir()
        (tmp_path / "gone").rmdir()

        async def fake_probe(project_dir: Path | None = None, timeout: float = 2.0) -> str:
            return "fail" if project_dir is not None and project_dir.name == "beta" else "ok"

        server = SOVAServer(config=_make_config(), multi_project=True)
        probe_mock = AsyncMock(side_effect=fake_probe)
        with patch("sova.db.health.check_db_health", new=probe_mock), capture_logs() as logs:
            body = await server._get_health_check()
            await server._get_health_check()

        assert body["databases"] == {"alpha": "ok", "beta": "unreachable", "gone": "unreachable", "bare": "unreachable"}
        assert body["database"] == "unreachable"
        assert body["registry"] == "ok"
        assert body["status"] == "degraded"
        assert not (tmp_path / "gone").exists()
        # A directory without .claude/ is never opened, so a probe cannot create a database inside it.
        assert {call.args[0].name for call in probe_mock.await_args_list} == {"alpha", "beta"}
        assert not (tmp_path / "bare" / ".claude").exists()
        # Each unprobeable slug is logged once, not on every poll.
        warned = [entry["slug"] for entry in logs if entry["event"] == "server.project_unprobeable"]
        assert sorted(warned) == ["bare", "gone"]

    @pytest.mark.parametrize(
        ("enabled", "ending", "elapsed", "state", "status"),
        [
            pytest.param(True, None, 299, "starting", "ok", id="startup-grace"),
            pytest.param(True, None, 301, "stalled", "degraded", id="no-cycle-in-time"),
            pytest.param(True, "exited", 0, "stalled", "degraded", id="task-exited"),
            pytest.param(True, "start_failed", 0, "stalled", "degraded", id="start-failed"),
            pytest.param(False, None, 9999, "off", "ok", id="turned-off"),
        ],
    )
    @pytest.mark.parametrize("hub_wide", [False, True])
    async def test_hub_health_grades_a_daemon_that_should_run(
        self,
        hub_project: Path,
        monkeypatch: pytest.MonkeyPatch,
        hub_wide: bool,
        enabled: bool,
        ending: str | None,
        elapsed: float,
        state: str,
        status: str,
    ) -> None:
        from sova.scheduler.server import SOVAServer

        now = [1000.0]
        monkeypatch.setattr(daemon_health, "_clock", lambda: now[0])
        owner = None if hub_wide else hub_project

        async def loop() -> None:
            daemon_health.loop_started(owner, "d", interval_s=60)

        daemon_health.register(owner, "d", enabled=enabled, interval_s=60)
        if ending == "exited":
            await asyncio.create_task(loop())
        elif ending == "start_failed":
            daemon_health.start_failed(owner, "d")
        now[0] += elapsed

        body = await SOVAServer(config=_make_config(), multi_project=True)._get_health_check()

        daemons = {"d": {"state": state, "last_cycle_at": None, "interval_s": 60}}
        assert body["projects"] == {"alpha": {"daemons": {} if hub_wide else daemons}}
        assert body["hub_daemons"] == (daemons if hub_wide else {})
        assert body["status"] == status

    async def test_hub_health_stays_degraded_while_a_stalled_daemon_tries_again(
        self, hub_project: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from sova.scheduler.server import SOVAServer

        now = [1000.0]
        monkeypatch.setattr(daemon_health, "_clock", lambda: now[0])
        server = SOVAServer(config=_make_config(), multi_project=True)
        daemon_health.register(hub_project, "supervisor", enabled=True, interval_s=60)
        daemon_health.record_cycle(hub_project, "supervisor", ok=True, interval_s=60)
        now[0] += 301

        daemon_health.allow_long_cycle(hub_project, "supervisor", seconds=400)
        body = await server._get_health_check()
        assert body["projects"]["alpha"]["daemons"]["supervisor"]["state"] == "stalled"
        assert body["status"] == "degraded"

        daemon_health.record_cycle(hub_project, "supervisor", ok=True, interval_s=60)
        assert (await server._get_health_check())["status"] == "ok"

    async def test_hub_health_lists_the_daemons_of_registered_projects_only(
        self, hub_project: Path, tmp_path: Path
    ) -> None:
        """An unregistered project's leftover daemons are ignored, and an unreachable database hides no daemon."""
        from sova.scheduler.server import SOVAServer

        daemon_health.register(hub_project, "supervisor", enabled=True, interval_s=60)
        daemon_health.record_cycle(hub_project, "supervisor", ok=True, interval_s=60)
        daemon_health.register(tmp_path / "unregistered", "supervisor", enabled=True, interval_s=60)
        daemon_health.start_failed(tmp_path / "unregistered", "supervisor")
        server = SOVAServer(config=_make_config(), multi_project=True)

        assert (await server._get_health_check())["status"] == "ok"
        with patch("sova.db.health.check_db_health", new=AsyncMock(return_value="fail")):
            body = await server._get_health_check()

        assert body["databases"] == {"alpha": "unreachable"}
        assert list(body["projects"]) == ["alpha"]
        report = body["projects"]["alpha"]["daemons"]["supervisor"]
        assert report["state"] == "ok"
        assert datetime.fromisoformat(report["last_cycle_at"]).tzinfo is not None

    async def test_single_project_health_ignores_the_daemon_record(self, tmp_path: Path) -> None:
        from sova.scheduler.server import SOVAServer

        for owner in (tmp_path, None):
            daemon_health.register(owner, "supervisor", enabled=True, interval_s=60)
            daemon_health.start_failed(owner, "supervisor")
        with patch("sova.db.health.check_db_health", new=AsyncMock(return_value="ok")):
            body = await SOVAServer(config=_make_config(), project_dir=tmp_path)._get_health_check()

        assert body["status"] == "ok"
        assert not {"projects", "hub_daemons", "databases"} & set(body)

    async def test_hub_health_with_no_registered_project_probes_nothing(self) -> None:
        """The hub's start directory (home by default) is not a project: probing it would create a database there."""
        from sova.scheduler.server import SOVAServer

        server = SOVAServer(config=_make_config(), multi_project=True)
        probe_mock = AsyncMock(return_value="ok")
        with patch("sova.db.health.check_db_health", new=probe_mock):
            body = await server._get_health_check()

        probe_mock.assert_not_awaited()
        assert body["databases"] == {}
        assert body["database"] == "ok"
        assert body["status"] == "ok"

    async def test_hub_health_with_an_unreadable_registry_answers_503_in_its_contract_shape(self) -> None:
        """A corrupt registry reads as empty to list_projects(); health must say so rather than report "ok"."""
        import httpx
        from httpx import ASGITransport

        from sova.config import registry
        from sova.scheduler.server import SOVAServer

        registry._REGISTRY_FILE.parent.mkdir(parents=True, exist_ok=True)
        registry._REGISTRY_FILE.write_text("{not json", encoding="utf-8")
        server = SOVAServer(config=_make_config(), multi_project=True)
        app = server.create_app()

        async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get("/api/health")

        assert resp.status_code == 503
        assert resp.json()["status"] == "degraded"
        assert resp.json()["registry"] == "unreadable"
        assert resp.json()["databases"] == {}

    def test_run_disables_uvicorn_access_log(self, tmp_path: Path) -> None:
        """An access-log line per dashboard poll is exactly the unbounded growth this fixes."""
        from sova.scheduler.server import SOVAServer

        server = SOVAServer(config=_make_config(), project_dir=tmp_path)

        with (
            patch.object(SOVAServer, "create_app", return_value=MagicMock()),
            patch("uvicorn.Config") as mock_config,
            patch("uvicorn.Server.run"),
        ):
            server.run()

        assert mock_config.call_args.kwargs["access_log"] is False

    def test_run_warms_git_sha_before_serving(self, tmp_path: Path) -> None:
        """/api/health reads get_git_sha() from an async handler; its subprocess must not run there."""
        from sova.scheduler.server import SOVAServer
        from sova.utils.version import get_git_sha

        get_git_sha.cache_clear()
        server = SOVAServer(config=_make_config(), project_dir=tmp_path)

        with (
            patch.object(SOVAServer, "create_app", return_value=MagicMock()),
            patch("uvicorn.Config"),
            patch("uvicorn.Server.run"),
        ):
            server.run()

        assert get_git_sha.cache_info().currsize == 1

    def test_run_ignores_sighup_so_no_window_has_the_terminating_default(self, tmp_path: Path, monkeypatch) -> None:
        """SIGHUP's default action kills the process; the loop handler only exists during the lifespan."""
        from sova.scheduler.server import SOVAServer

        monkeypatch.setenv("SOVA_SERVER_LOG", str(tmp_path / "server.log"))
        server = SOVAServer(config=_make_config(), project_dir=tmp_path)
        events: list[str] = []

        with (
            patch.object(SOVAServer, "create_app", return_value=MagicMock()),
            patch("uvicorn.Config"),
            patch("uvicorn.Server.run", side_effect=lambda *_a, **_k: events.append("serve")),
            patch("sova.scheduler.server.service.ignore_sighup", side_effect=lambda: events.append("ignore")),
        ):
            server.run()

        assert events == ["ignore", "serve", "ignore"]

    @pytest.mark.skipif(not hasattr(signal, "SIGHUP"), reason="no SIGHUP on this platform")
    def test_interactive_run_leaves_sighup_at_its_default(self, tmp_path: Path, monkeypatch) -> None:
        """With no log env var no service manager owns the logs: closing the terminal must still stop it."""
        from sova.scheduler.server import SOVAServer

        monkeypatch.delenv("SOVA_SERVER_LOG", raising=False)
        monkeypatch.delenv("SOVA_SERVER_ERR_LOG", raising=False)
        server = SOVAServer(config=_make_config(), project_dir=tmp_path)
        before = signal.getsignal(signal.SIGHUP)

        with (
            patch.object(SOVAServer, "create_app", return_value=MagicMock()),
            patch("uvicorn.Config"),
            patch("uvicorn.Server.run"),
            patch("sova.scheduler.server.service.ignore_sighup") as ignore,
        ):
            server.run()

        ignore.assert_not_called()
        assert signal.getsignal(signal.SIGHUP) == before

    async def test_announce_ready_installs_no_sighup_handler_when_interactive(self, monkeypatch) -> None:
        from sova.scheduler.server import SOVAServer

        monkeypatch.delenv("SOVA_SERVER_LOG", raising=False)
        monkeypatch.delenv("SOVA_SERVER_ERR_LOG", raising=False)
        monkeypatch.delenv("WATCHDOG_USEC", raising=False)
        server = SOVAServer(config=_make_config())
        with patch("sova.scheduler.server.service.install_sighup_handler") as install:
            server._announce_ready()
        install.assert_not_called()

    async def test_announce_ready_installs_the_sighup_handler_when_service_managed(self, monkeypatch) -> None:
        from sova.scheduler.server import SOVAServer

        monkeypatch.setenv("SOVA_SERVER_ERR_LOG", "/tmp/sova-server.err")
        monkeypatch.delenv("WATCHDOG_USEC", raising=False)
        server = SOVAServer(config=_make_config())
        with patch("sova.scheduler.server.service.install_sighup_handler") as install:
            server._announce_ready()
        install.assert_called_once()

    def test_ctrl_c_after_a_graceful_shutdown_is_a_clean_exit_that_removes_the_pid_file(self, tmp_path: Path) -> None:
        """uvicorn re-raises the captured SIGINT after shutdown; run() must swallow it as uvicorn.run does."""
        import uvicorn

        from sova.scheduler.server import SOVAServer

        pid_file = tmp_path / "server.pid"
        server = SOVAServer(config=_make_config(server={"pid_file": str(pid_file)}), project_dir=tmp_path)
        with (
            patch.object(SOVAServer, "create_app", return_value=MagicMock()),
            patch("sova.scheduler.server.get_git_sha"),
            patch.object(uvicorn.Server, "run", side_effect=KeyboardInterrupt),
        ):
            server.run()  # does not raise

        assert not pid_file.exists()

    async def test_ready_is_sent_only_after_the_port_is_bound(self) -> None:
        """READY=1 follows uvicorn's startup() with `started` set, never the lifespan alone."""
        import uvicorn

        from sova.scheduler.server import _build_ready_notifying_server

        async def fake_startup(self, sockets=None) -> None:
            self.started = True

        async def failed_startup(self, sockets=None) -> None:
            self.started = False

        server = _build_ready_notifying_server(uvicorn.Config(MagicMock()))
        with (
            patch("sova.scheduler.server.service.sd_notify") as notify,
            patch.object(uvicorn.Server, "startup", new=failed_startup),
        ):
            await server.startup()
            notify.assert_not_called()
        with (
            patch("sova.scheduler.server.service.sd_notify") as notify,
            patch.object(uvicorn.Server, "startup", new=fake_startup),
        ):
            await server.startup()
            notify.assert_called_once_with("READY=1")

    async def test_scheduler_status_reports_config(self) -> None:
        import httpx
        from httpx import ASGITransport

        from sova.scheduler.server import SOVAServer

        config = _make_config(max_parallel_agents=5, watch=WatchConfig(interval_active=30, interval_idle=120))
        server = SOVAServer(config=config)
        app = server.create_app()

        async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get("/api/scheduler/status")
            data = resp.json()
            assert data["max_parallel"] == 5
            assert data["watch_interval"] == 30
            assert data["idle_interval"] == 120

    async def test_pid_file_path_uses_config(self, tmp_path: Path) -> None:
        from sova.scheduler.server import SOVAServer

        custom_pid = str(tmp_path / "custom.pid")
        config = _make_config(server={"pid_file": custom_pid})
        server = SOVAServer(config=config)

        assert str(server._pid_file_path()) == custom_pid

    async def test_pid_file_path_default(self) -> None:
        from sova.scheduler.server import _DEFAULT_PID_DIR, SOVAServer

        config = _make_config()
        server = SOVAServer(config=config)

        assert server._pid_file_path() == _DEFAULT_PID_DIR / "sova-server.pid"

    async def test_write_and_remove_pid_file(self, tmp_path: Path) -> None:
        from sova.scheduler.server import SOVAServer

        pid_file = tmp_path / "test.pid"
        config = _make_config(server={"pid_file": str(pid_file)})
        server = SOVAServer(config=config)

        server._write_pid_file()
        assert pid_file.exists()
        assert int(pid_file.read_text()) == os.getpid()

        server._remove_pid_file()
        assert not pid_file.exists()

    async def test_remove_pid_file_missing_is_ok(self, tmp_path: Path) -> None:
        from sova.scheduler.server import SOVAServer

        pid_file = tmp_path / "nonexistent.pid"
        config = _make_config(server={"pid_file": str(pid_file)})
        server = SOVAServer(config=config)

        with capture_logs() as logs:
            server._remove_pid_file()

        assert not pid_file.exists()
        assert [e for e in logs if e["log_level"] == "warning"] == []

    async def test_remove_pid_file_oserror_is_swallowed(self, tmp_path: Path) -> None:
        """_remove_pid_file() logs but does not raise on OSError."""
        from sova.scheduler.server import SOVAServer

        pid_file = tmp_path / "locked.pid"
        pid_file.write_text(str(os.getpid()))
        config = _make_config(server={"pid_file": str(pid_file)})
        server = SOVAServer(config=config)

        with capture_logs() as logs, patch.object(Path, "unlink", side_effect=OSError("permission denied")):
            server._remove_pid_file()

        warnings = [e for e in logs if e["log_level"] == "warning"]
        assert [e["event"] for e in warnings] == ["pid.remove_failed"]
        assert warnings[0]["path"] == str(pid_file)
        assert pid_file.exists()

    async def test_health_check_agents_active_exception(self) -> None:
        """Health endpoint returns agents_active=0 when import fails."""
        import httpx
        from httpx import ASGITransport

        from sova.scheduler.server import SOVAServer

        config = _make_config()
        server = SOVAServer(config=config)
        app = server.create_app()

        with patch("sova.runs.pool._projects", side_effect=RuntimeError):
            async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                resp = await client.get("/api/health")
                data = resp.json()
                assert data["agents_active"] == 0

    async def test_start_scheduler_idempotent(self) -> None:
        """_start_scheduler() does nothing if already running."""
        from sova.scheduler.server import SOVAServer

        config = _make_config()
        server = SOVAServer(config=config)
        server._running = True

        # Should return immediately without creating a task
        server._start_scheduler()
        assert server._watch_task is None

    async def test_stop_scheduler_with_task(self) -> None:
        """_stop_scheduler() cancels the watch task."""
        from sova.scheduler.server import SOVAServer

        config = _make_config()
        server = SOVAServer(config=config)

        # Create a mock task that simulates a running watch loop
        async def fake_watch() -> None:
            await asyncio.sleep(999)

        server._watch_task = asyncio.create_task(fake_watch())
        server._running = True

        await server._stop_scheduler()
        assert not server._running
        assert server._watch_task.cancelled() or server._watch_task.done()

    async def test_deliberate_stop_is_not_reported_as_a_dead_scheduler(self) -> None:
        """A stop clears the start time and crash flag, so health never reads it as a missing or crashed loop."""
        from sova.scheduler.server import _SCHEDULER_START_GRACE_SECONDS, SOVAServer

        server = SOVAServer(config=_make_config())
        server._scheduler_started_at = time.monotonic() - _SCHEDULER_START_GRACE_SECONDS - 1
        server._watch_loop_crashed = True
        server._running = True

        await server._stop_scheduler()

        assert server._scheduler_started_at is None
        assert server._watch_loop_crashed is False
        assert server._scheduler_dead() is False

    async def test_stop_scheduler_no_task(self) -> None:
        """_stop_scheduler() is safe when no watch task exists."""
        from sova.scheduler.server import SOVAServer

        config = _make_config()
        server = SOVAServer(config=config)
        server._running = True

        await server._stop_scheduler()
        assert not server._running

    async def test_read_pid_file_stale_unlink_failure(self, tmp_path: Path) -> None:
        """read_pid_file() returns None even if stale PID file can't be removed."""
        from sova.scheduler.server import read_pid_file

        pid_file = tmp_path / "stale.pid"
        pid_file.write_text("99999999")
        config = _make_config(server={"pid_file": str(pid_file)})

        with (
            patch("sova.scheduler.server.os.kill", side_effect=ProcessLookupError(3, "No such process")),
            patch.object(Path, "unlink", side_effect=OSError("permission denied")),
        ):
            result = read_pid_file(config)

        assert result is None


class TestServerCLICommands:
    """Tests for sova server CLI commands."""

    def test_restart_command_calls_stop_then_start(self, tmp_path: Path) -> None:
        """restart command calls stop() then start()."""
        from typer.testing import CliRunner

        from sova.cli.commands.server import app
        from sova.scheduler.server import StopResult

        runner = CliRunner()
        pid_file = tmp_path / "test.pid"

        # Mock both stop and start to avoid actual server startup
        with (
            patch("sova.scheduler.server.stop_server", return_value=StopResult.STOPPED) as mock_stop,
            patch("sova.scheduler.server.SOVAServer") as mock_server_class,
            patch("sova.cli.commands.server.load_config") as mock_config,
            patch("sova.config.registry.has_projects", return_value=False),
        ):
            mock_config.return_value = _make_config(server={"pid_file": str(pid_file)})
            mock_server = MagicMock()
            mock_server_class.return_value = mock_server

            runner.invoke(app, ["restart", "--project", str(tmp_path)])

            # Should have called stop_server
            assert mock_stop.called
            # Should have created and run a new server
            assert mock_server.run.called

    def test_restart_command_aborts_when_orphaned_and_port_still_listening(self, tmp_path: Path) -> None:
        """restart aborts instead of starting a second server when the old one won't die."""
        from typer.testing import CliRunner

        from sova.cli.commands.server import app
        from sova.scheduler.server import StopResult

        runner = CliRunner()
        pid_file = tmp_path / "test.pid"

        with (
            patch("sova.scheduler.server.stop_server", return_value=StopResult.NOT_RUNNING),
            patch("sova.scheduler.server._is_port_listening", return_value=True),
            patch("sova.scheduler.server.SOVAServer") as mock_server_class,
            patch("sova.cli.commands.server.load_config") as mock_config,
            patch("sova.config.registry.has_projects", return_value=False),
        ):
            mock_config.return_value = _make_config(server={"pid_file": str(pid_file)})
            mock_server = MagicMock()
            mock_server_class.return_value = mock_server

            result = runner.invoke(app, ["restart", "--project", str(tmp_path)])

            assert result.exit_code == 1
            # Must not start a second server on top of the one still bound to the port.
            assert not mock_server.run.called

    def test_restart_command_probes_its_own_bind_address_not_config(self, tmp_path: Path) -> None:
        """The orphan-detection fallback must probe the address restart is about to bind to.

        `config.server.host/port` reflects whatever sova.toml persisted, which can differ
        from the `--host`/`--port` CLI options passed to this restart invocation (those are
        an in-memory override, never written back). Probing the config's address instead of
        the CLI-supplied one can miss a still-live orphan on the real address and let a
        second server bind on top of it. Issue #996.
        """
        from typer.testing import CliRunner

        from sova.cli.commands.server import app
        from sova.scheduler.server import StopResult

        runner = CliRunner()
        pid_file = tmp_path / "test.pid"

        with (
            patch("sova.scheduler.server.stop_server", return_value=StopResult.NOT_RUNNING),
            patch("sova.scheduler.server._is_port_listening", return_value=False) as mock_listening,
            patch("sova.scheduler.server.SOVAServer") as mock_server_class,
            patch("sova.cli.commands.server.load_config") as mock_config,
            patch("sova.config.registry.has_projects", return_value=False),
        ):
            mock_config.return_value = _make_config(server={"pid_file": str(pid_file), "host": "0.0.0.0", "port": 9000})
            mock_server = MagicMock()
            mock_server_class.return_value = mock_server

            runner.invoke(app, ["restart", "--project", str(tmp_path), "--host", "127.0.0.1", "--port", "8111"])

            mock_listening.assert_called_once_with("127.0.0.1", 8111)

    def test_restart_command_aborts_when_stop_failed_even_if_port_not_listening(self, tmp_path: Path) -> None:
        """A FAILED stop must abort restart even when the process is no longer listening.

        Covers the #996 gap: a process that hangs after closing its listener is
        not detectable via the port probe alone, so FAILED must short-circuit
        before the port-listening fallback is ever consulted.
        """
        from typer.testing import CliRunner

        from sova.cli.commands.server import app
        from sova.scheduler.server import StopResult

        runner = CliRunner()
        pid_file = tmp_path / "test.pid"

        with (
            patch("sova.scheduler.server.stop_server", return_value=StopResult.FAILED),
            patch("sova.scheduler.server._is_port_listening", return_value=False),
            patch("sova.scheduler.server.SOVAServer") as mock_server_class,
            patch("sova.cli.commands.server.load_config") as mock_config,
            patch("sova.config.registry.has_projects", return_value=False),
        ):
            mock_config.return_value = _make_config(server={"pid_file": str(pid_file)})
            mock_server = MagicMock()
            mock_server_class.return_value = mock_server

            result = runner.invoke(app, ["restart", "--project", str(tmp_path)])

            assert result.exit_code == 1
            assert not mock_server.run.called

    def test_stop_command_reports_stopped(self, tmp_path: Path) -> None:
        from typer.testing import CliRunner

        from sova.cli.app import app
        from sova.scheduler.server import StopResult

        runner = CliRunner()
        with patch("sova.scheduler.server.stop_server", return_value=StopResult.STOPPED):
            result = runner.invoke(app, ["server", "stop", "--project", str(tmp_path)])
        assert result.exit_code == 0, result.output
        assert "stopped" in result.output.lower()

    def test_stop_command_reports_not_running(self, tmp_path: Path) -> None:
        from typer.testing import CliRunner

        from sova.cli.app import app
        from sova.scheduler.server import StopResult

        runner = CliRunner()
        with (
            patch("sova.scheduler.server.stop_server", return_value=StopResult.NOT_RUNNING),
            patch("sova.scheduler.server._is_port_listening", return_value=False),
        ):
            result = runner.invoke(app, ["server", "stop", "--project", str(tmp_path)])
        assert result.exit_code == 0, result.output
        assert "not running" in result.output.lower()

    def test_stop_command_reports_still_running_when_port_listening(self, tmp_path: Path) -> None:
        """No live PID but something is bound to the configured port: exit nonzero, not 'stopped'."""
        from typer.testing import CliRunner

        from sova.cli.app import app
        from sova.scheduler.server import StopResult

        runner = CliRunner()
        with (
            patch("sova.scheduler.server.stop_server", return_value=StopResult.NOT_RUNNING),
            patch("sova.scheduler.server._is_port_listening", return_value=True),
        ):
            result = runner.invoke(app, ["server", "stop", "--project", str(tmp_path)])
        assert result.exit_code == 1
        output = result.output.lower()
        assert "stopped" not in output
        assert "still listening" in output

    def test_stop_command_reports_failed_even_if_port_not_listening(self, tmp_path: Path) -> None:
        """stop_server() gave up: exit nonzero even when the port probe finds nothing.

        This is the exact #996 gap CodeRabbit flagged: a process that hangs
        after already closing its listening socket must not be reported as
        "not running" just because the port fallback comes back clean.
        """
        from typer.testing import CliRunner

        from sova.cli.app import app
        from sova.scheduler.server import StopResult

        runner = CliRunner()
        with (
            patch("sova.scheduler.server.stop_server", return_value=StopResult.FAILED),
            patch("sova.scheduler.server._is_port_listening", return_value=False),
        ):
            result = runner.invoke(app, ["server", "stop", "--project", str(tmp_path)])
        assert result.exit_code == 1
        output = result.output.lower()
        assert "not running" not in output
        assert "stopped" not in output

    def test_digest_command_prints_summary(self, tmp_path: Path) -> None:
        """digest command queries DB and prints summary."""
        from typer.testing import CliRunner

        from sova.cli.commands.server import app

        runner = CliRunner()

        # Mock DB session with canned results
        mock_session = AsyncMock()
        mock_session.close = AsyncMock()

        # Create mock results with proper scalar return values
        completed_result = MagicMock()
        completed_result.scalar.return_value = 5

        failed_result = MagicMock()
        failed_result.scalar.return_value = 1

        in_progress_result = MagicMock()
        in_progress_result.scalar.return_value = 2

        cost_result = MagicMock()
        cost_result.scalar.return_value = 12.50

        async def mock_execute(*args, **kwargs):
            # Rotate through results
            if not hasattr(mock_execute, "call_count"):
                mock_execute.call_count = 0
            mock_execute.call_count += 1

            results = [completed_result, failed_result, in_progress_result, cost_result]
            return results[mock_execute.call_count - 1]

        mock_session.execute.side_effect = mock_execute

        async def async_get_session(*args, **kwargs):
            return mock_session

        with patch("sova.cli.commands.server.get_session", side_effect=async_get_session):
            result = runner.invoke(app, ["digest", "--project", str(tmp_path), "--hours", "24"])

            assert result.exit_code == 0
            # Output goes to stderr via console.print
            output = result.stdout + (result.stderr or "")
            assert "Tasks completed: 5" in output or "5" in output
            assert "Tasks failed: 1" in output or "1" in output
            assert "$12.50" in output

    def test_install_service_systemd(self, tmp_path: Path) -> None:
        """install-service --type systemd renders and installs the service unit."""
        target_dir = tmp_path / ".config" / "systemd" / "user"

        result = _invoke_install_service("systemd", home_dir=tmp_path, project_dir=tmp_path)

        assert result.exit_code == 0
        service_file = target_dir / "sova-server.service"
        assert service_file.exists()

        content = service_file.read_text()
        assert "ExecStart=/usr/bin/sova server start" in content
        assert f"SOVA_PROJECT_DIR={tmp_path}" in content
        assert "StandardOutput=journal" in content
        assert "Environment=HOME=%h" in content
        assert "Type=notify" in content
        assert "WatchdogSec=60" in content
        assert "WatchdogSignal=SIGTERM" in content
        assert "KillMode=process" in content
        assert "1241" in _cli_output(result)  # the unverified ~/.claude.json write path is called out to the operator

    def test_install_service_launchd(self, tmp_path: Path) -> None:
        """install-service --type launchd renders and installs the plist."""
        from typer.testing import CliRunner

        from sova.cli.commands.server import app

        runner = CliRunner()
        target_dir = tmp_path / "Library" / "LaunchAgents"

        with (
            patch("pathlib.Path.home", return_value=tmp_path),
            patch("shutil.which", return_value="/usr/local/bin/sova"),
        ):
            result = runner.invoke(app, ["install-service", "--type", "launchd", "--project", str(tmp_path)])

            assert result.exit_code == 0
            plist_file = target_dir / "com.sova.server.plist"
            assert plist_file.exists()

            content = plist_file.read_text()
            assert "<string>/usr/local/bin/sova</string>" in content
            assert f"<string>{tmp_path}</string>" in content
            assert f"{tmp_path}/Library/Logs/sova/sova-server.log" in content
            assert f"{tmp_path}/Library/Logs/sova/sova-server.err" in content
            assert "<key>SOVA_PROJECT_DIR</key>" in content

    def test_install_service_systemd_readwrite_paths_cover_project_outside_home(self, tmp_path: Path) -> None:
        """ReadWritePaths must cover the whole project dir (git writes outside .claude/) plus %h/.claude."""
        home_dir = tmp_path / "home"
        home_dir.mkdir()
        project_dir = tmp_path / "elsewhere" / "myproject"
        project_dir.mkdir(parents=True)

        result = _invoke_install_service("systemd", home_dir=home_dir, project_dir=project_dir)

        assert result.exit_code == 0
        content = (home_dir / ".config" / "systemd" / "user" / "sova-server.service").read_text()
        assert f"ReadWritePaths=%h/.config/sova %h/.claude -%h/.claude.json -%h/.codex {project_dir}" in content
        assert "PrivateTmp=true" in content
        assert "User=%i" not in content

    def test_install_service_fails_when_project_dir_missing(self, tmp_path: Path) -> None:
        """A nonexistent project directory fails loudly instead of rendering a dead ReadWritePaths entry."""
        missing_project = tmp_path / "does-not-exist"

        result = _invoke_install_service("systemd", home_dir=tmp_path, project_dir=missing_project)

        assert result.exit_code == 1
        assert "does not exist" in _cli_output(result).lower()
        assert not (tmp_path / ".config" / "systemd" / "user" / "sova-server.service").exists()

    def test_install_service_systemd_refuses_a_project_path_with_whitespace(self, tmp_path: Path) -> None:
        """systemd splits Environment=/ExecStart=/ReadWritePaths= on whitespace."""
        home_dir = tmp_path / "home"
        home_dir.mkdir()
        project_dir = tmp_path / "My Projects" / "app"
        project_dir.mkdir(parents=True)

        result = _invoke_install_service("systemd", home_dir=home_dir, project_dir=project_dir)

        assert result.exit_code == 1
        assert "whitespace" in _cli_output(result).lower()
        assert not (home_dir / ".config" / "systemd" / "user" / "sova-server.service").exists()

    def test_install_service_launchd_accepts_a_project_path_with_whitespace(self, tmp_path: Path) -> None:
        """The plist puts every path in its own XML <string>, so it has no such limit."""
        home_dir = tmp_path / "home"
        home_dir.mkdir()
        project_dir = tmp_path / "My Projects" / "app"
        project_dir.mkdir(parents=True)

        result = _invoke_install_service("launchd", home_dir=home_dir, project_dir=project_dir)

        assert result.exit_code == 0
        content = (home_dir / "Library" / "LaunchAgents" / "com.sova.server.plist").read_text()
        assert f"<string>{project_dir}</string>" in content

    def test_install_service_launchd_sets_path_to_resolved_tool_dirs(self, tmp_path: Path) -> None:
        """launchd's default PATH misses where claude and sova live, so the plist names their directories."""
        import plistlib

        from typer.testing import CliRunner

        from sova.cli.commands.server import app

        resolved = {
            "sova": "/Users/you/Library/Python/3.14/bin/sova",
            "claude": "/Users/you/.local/bin/claude",
            "node": "/Users/you/.nvm/bin/node",
            "gh": "/opt/homebrew/bin/gh",
            "git": "/opt/homebrew/bin/git",
        }
        with (
            patch("pathlib.Path.home", return_value=tmp_path),
            patch("shutil.which", side_effect=resolved.get),
        ):
            result = CliRunner().invoke(app, ["install-service", "--type", "launchd", "--project", str(tmp_path)])

        assert result.exit_code == 0
        plist_file = tmp_path / "Library" / "LaunchAgents" / "com.sova.server.plist"
        env = plistlib.loads(plist_file.read_bytes())["EnvironmentVariables"]
        # Resolved tool directories first, then sova's, each directory once, unresolved tools skipped,
        # launchd's own default last.
        assert env["PATH"].split(":") == [
            "/Users/you/.local/bin",
            "/Users/you/.nvm/bin",
            "/opt/homebrew/bin",
            "/Users/you/Library/Python/3.14/bin",
            "/usr/bin",
            "/bin",
            "/usr/sbin",
            "/sbin",
        ]

    def test_install_service_launchd_generates_newsyslog_conf(self, tmp_path: Path) -> None:
        """launchd install also generates a real newsyslog.d config and prints a copy command."""
        (tmp_path / ".claude").mkdir()

        result = _invoke_install_service("launchd", home_dir=tmp_path, project_dir=tmp_path)

        assert result.exit_code == 0
        newsyslog_file = tmp_path / ".config" / "sova" / "sova-server.newsyslog.conf"
        assert newsyslog_file.exists()
        content = newsyslog_file.read_text()
        assert f"{tmp_path}/Library/Logs/sova/sova-server.log" in content
        assert f"{tmp_path}/Library/Logs/sova/sova-server.err" in content
        # [pid_file] [sig_num] makes newsyslog signal the server after rotation
        # instead of doing nothing; SIGHUP makes the server reopen the log paths
        # in place (newsyslog.conf(5)).
        pid_path = tmp_path / ".claude" / "sova-server.pid"
        log_lines = [line for line in content.splitlines() if line.startswith(f"{tmp_path}/Library")]
        assert len(log_lines) == 2
        for line in log_lines:
            fields = line.split()
            assert fields[-3] == "J"
            assert fields[-2] == str(pid_path)
            assert fields[-1] == str(signal.SIGHUP.value)

        output = _cli_output(result)
        assert "sudo cp" in output
        assert "/etc/newsyslog.d/sova-server.conf" in output

    def test_install_service_systemd_refuses_a_sova_binary_path_with_whitespace(self, tmp_path: Path) -> None:
        """ExecStart=/ExecStop= interpolate the binary path and split on whitespace too."""
        home_dir = tmp_path / "home"
        home_dir.mkdir()
        project_dir = tmp_path / "project"
        project_dir.mkdir()

        result = _invoke_install_service(
            "systemd", home_dir=home_dir, project_dir=project_dir, sova_bin="/opt/My Tools/bin/sova"
        )

        assert result.exit_code == 1
        assert "sova binary path contains whitespace" in _cli_output(result).lower()
        assert not (home_dir / ".config" / "systemd" / "user" / "sova-server.service").exists()

    def test_install_service_systemd_refuses_a_project_path_under_tmp(self, tmp_path: Path) -> None:
        """PrivateTmp=true gives the unit its own /tmp, so a project living there is unreachable.

        Uses a simulated tmp root (patched via private_tmp_roots) rather than the
        real /tmp: pytest's own tmp_path fixture lives under the host's real /tmp
        on Linux, which would make this indistinguishable from an unrelated path.
        """
        home_dir = tmp_path / "home"
        home_dir.mkdir()
        simulated_tmp = tmp_path / "simulated-tmp"
        project_dir = simulated_tmp / "project"
        project_dir.mkdir(parents=True)

        result = _invoke_install_service(
            "systemd", home_dir=home_dir, project_dir=project_dir, private_tmp_roots=(simulated_tmp.resolve(),)
        )

        output = _cli_output(result).lower()
        assert result.exit_code == 1
        assert "project path is under /tmp" in output
        assert "privatetmp" in output
        assert not (home_dir / ".config" / "systemd" / "user" / "sova-server.service").exists()

    def test_install_service_systemd_refuses_a_sova_binary_path_under_tmp(self, tmp_path: Path) -> None:
        """Same PrivateTmp=true isolation applies to the sova binary, not just the project path."""
        home_dir = tmp_path / "home"
        home_dir.mkdir()
        project_dir = tmp_path / "project"
        project_dir.mkdir()
        simulated_tmp = tmp_path / "simulated-tmp"
        simulated_tmp.mkdir()

        result = _invoke_install_service(
            "systemd",
            home_dir=home_dir,
            project_dir=project_dir,
            sova_bin=str(simulated_tmp / "sova-bin" / "sova"),
            private_tmp_roots=(simulated_tmp.resolve(),),
        )

        output = _cli_output(result).lower()
        assert result.exit_code == 1
        assert "sova binary path is under /tmp" in output
        assert not (home_dir / ".config" / "systemd" / "user" / "sova-server.service").exists()

    def test_install_service_launchd_accepts_a_project_path_under_tmp(self, tmp_path: Path) -> None:
        """The launchd plist has no PrivateTmp=true, so /tmp is unaffected there."""
        home_dir = tmp_path / "home"
        home_dir.mkdir()
        simulated_tmp = tmp_path / "simulated-tmp"
        project_dir = simulated_tmp / "project"
        project_dir.mkdir(parents=True)

        result = _invoke_install_service(
            "launchd", home_dir=home_dir, project_dir=project_dir, private_tmp_roots=(simulated_tmp.resolve(),)
        )

        assert result.exit_code == 0

    def test_install_service_launchd_skips_newsyslog_for_a_log_path_with_whitespace(self, tmp_path: Path) -> None:
        """newsyslog.conf has no quoting, so a space can only yield an entry it ignores."""
        home_dir = tmp_path / "My Home"
        home_dir.mkdir()

        result = _invoke_install_service("launchd", home_dir=home_dir, project_dir=tmp_path)

        # The service itself still installs; only the optional rotation helper is skipped.
        assert result.exit_code == 0
        assert (home_dir / "Library" / "LaunchAgents" / "com.sova.server.plist").is_file()
        assert not (home_dir / ".config" / "sova" / "sova-server.newsyslog.conf").exists()
        output = _cli_output(result).lower()
        assert "whitespace" in output
        assert "sudo cp" not in output

    def test_install_service_refuses_overwrite_without_force(self, tmp_path: Path) -> None:
        """install-service refuses to overwrite existing file without --force."""
        from typer.testing import CliRunner

        from sova.cli.commands.server import app

        runner = CliRunner()
        target_dir = tmp_path / ".config" / "systemd" / "user"
        target_dir.mkdir(parents=True)
        existing_file = target_dir / "sova-server.service"
        existing_file.write_text("existing content")

        with (
            patch("pathlib.Path.home", return_value=tmp_path),
            patch("shutil.which", return_value="/usr/bin/sova"),
            patch("sova.cli.commands.server._PRIVATE_TMP_ROOTS", ()),
        ):
            result = runner.invoke(app, ["install-service", "--type", "systemd", "--project", str(tmp_path)])

            assert result.exit_code == 1
            output = result.stdout + (result.stderr or "")
            assert "already exists" in output.lower()
            assert existing_file.read_text() == "existing content"

    def test_install_service_overwrites_with_force(self, tmp_path: Path) -> None:
        """install-service --force overwrites existing file."""
        from typer.testing import CliRunner

        from sova.cli.commands.server import app

        runner = CliRunner()
        target_dir = tmp_path / ".config" / "systemd" / "user"
        target_dir.mkdir(parents=True)
        existing_file = target_dir / "sova-server.service"
        existing_file.write_text("old content")

        with (
            patch("pathlib.Path.home", return_value=tmp_path),
            patch("shutil.which", return_value="/usr/bin/sova"),
            patch("sova.cli.commands.server._PRIVATE_TMP_ROOTS", ()),
        ):
            result = runner.invoke(app, ["install-service", "--type", "systemd", "--project", str(tmp_path), "--force"])

            assert result.exit_code == 0
            assert existing_file.read_text() != "old content"
            assert "ExecStart=/usr/bin/sova" in existing_file.read_text()

    @staticmethod
    def _register_projects(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *names: str) -> list[Path]:
        """Register projects as a hub has them: reset_db_rows' SOVA_DATABASE_URL would refuse a second one."""
        from sova.config import registry

        monkeypatch.delenv("SOVA_DATABASE_URL", raising=False)
        dirs = []
        for name in names:
            project = tmp_path / name
            project.mkdir()
            registry.register_project(project, slug=name.replace(" ", "-"))
            dirs.append(project.resolve())
        return dirs

    def test_install_service_multi_systemd_starts_the_hub_from_the_home_directory(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """No --project, a fixed WorkingDirectory=, and every registered project writable (git commits there)."""
        home_dir = tmp_path / "home"
        home_dir.mkdir()
        alpha, beta = self._register_projects(tmp_path, monkeypatch, "alpha", "beta")

        result = _invoke_install_service("systemd", home_dir=home_dir, project_dir=None, extra_args=("--multi",))

        assert result.exit_code == 0, _cli_output(result)
        content = (home_dir / ".config" / "systemd" / "user" / "sova-server.service").read_text()
        assert "ExecStart=/usr/bin/sova server start --host 127.0.0.1 --port 8111 --multi\n" in content
        assert "ExecStop=/usr/bin/sova server stop --multi\n" in content
        assert f"WorkingDirectory={home_dir.resolve()}\n" in content
        # The home directory stays read-only: its .claude/ is already listed.
        assert f"ReadWritePaths=%h/.config/sova %h/.claude -%h/.claude.json -%h/.codex {alpha} {beta}\n" in content
        assert "--project" not in content
        assert "SOVA_PROJECT_DIR" not in content
        assert "KillMode=process" in content

    def test_install_service_multi_refuses_an_unreadable_registry(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A corrupt registry reads as empty: the unit would list no writable project, so the install stops."""
        from sova.config import registry

        home_dir = tmp_path / "home"
        home_dir.mkdir()
        self._register_projects(tmp_path, monkeypatch, "alpha")
        registry._REGISTRY_FILE.write_text("not json", encoding="utf-8")

        result = _invoke_install_service("systemd", home_dir=home_dir, project_dir=None, extra_args=("--multi",))

        assert result.exit_code == 1
        assert "unreadable or malformed" in _flat_output(result)
        assert not (home_dir / ".config" / "systemd" / "user" / "sova-server.service").exists()

    def test_install_service_multi_launchd_starts_the_hub_from_the_given_workdir(self, tmp_path: Path) -> None:
        home_dir = tmp_path / "home"
        workdir = tmp_path / "hub"
        home_dir.mkdir()
        workdir.mkdir()

        result = _invoke_install_service(
            "launchd", home_dir=home_dir, project_dir=None, extra_args=("--multi", "--workdir", str(workdir))
        )

        assert result.exit_code == 0, _cli_output(result)
        content = (home_dir / "Library" / "LaunchAgents" / "com.sova.server.plist").read_text()
        assert "<string>8111</string>\n        <string>--multi</string>\n    </array>" in content
        assert f"<key>WorkingDirectory</key>\n    <string>{workdir.resolve()}</string>" in content
        assert "--project" not in content
        assert "SOVA_PROJECT_DIR" not in content
        # The hub writes the global PID file, so log rotation signals that one.
        newsyslog = (home_dir / ".config" / "sova" / "sova-server.newsyslog.conf").read_text()
        assert f"{home_dir / '.config' / 'sova' / 'sova-server.pid'}" in newsyslog

    @pytest.mark.parametrize(
        ("args", "message"),
        [
            (("--multi", "--project", "{dir}"), "--project selects a single-project server"),
            (("--workdir", "{dir}"), "--workdir applies only with --multi"),
        ],
        ids=["project-with-multi", "workdir-without-multi"],
    )
    def test_install_service_rejects_mixing_hub_and_project_options(
        self, tmp_path: Path, args: tuple[str, ...], message: str
    ) -> None:
        extra_args = tuple(a.replace("{dir}", str(tmp_path)) for a in args)

        result = _invoke_install_service("systemd", home_dir=tmp_path, project_dir=None, extra_args=extra_args)

        assert result.exit_code == 1
        assert message in _flat_output(result)
        assert not (tmp_path / ".config" / "systemd" / "user" / "sova-server.service").exists()

    def test_install_service_multi_systemd_refuses_a_registered_project_path_with_whitespace(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The hub unit lists every registered project in the whitespace-split ReadWritePaths=."""
        home_dir = tmp_path / "home"
        home_dir.mkdir()
        self._register_projects(tmp_path, monkeypatch, "My Project")

        result = _invoke_install_service("systemd", home_dir=home_dir, project_dir=None, extra_args=("--multi",))

        assert result.exit_code == 1
        assert "registered project path contains whitespace" in _flat_output(result)
        assert not (home_dir / ".config" / "systemd" / "user" / "sova-server.service").exists()

    def test_start_multi_refuses_a_shared_database_url(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from typer.testing import CliRunner

        from sova.cli.commands.server import app

        self._register_projects(tmp_path, monkeypatch, "alpha", "beta")
        monkeypatch.setenv("SOVA_DATABASE_URL", "postgresql://db.example/sova")

        with (
            patch("sova.cli.commands.server.load_config", return_value=_make_config()),
            patch("sova.scheduler.server.SOVAServer.run") as run,
        ):
            result = CliRunner().invoke(app, ["start", "--multi"])

        assert result.exit_code == 1
        assert "SOVA_DATABASE_URL is set and more than one project is registered" in _flat_output(result)
        run.assert_not_called()
