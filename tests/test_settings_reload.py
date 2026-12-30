"""Tests for settings-driven daemon lifecycle management.

Covers: supervisor daemon start/stop on enable toggle, oversight agent
start/stop on enable toggle, task_queue propagation, and restart_required
flag for non-hot-reloadable keys.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Callable, Coroutine
from pathlib import Path
from typing import Any, TypeVar
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

_T = TypeVar("_T")

# Far longer than the wake-up bound below, so a sleep that is never interrupted
# fails with TimeoutError instead of passing slowly.
_LONG_SLEEP = 3600.0
_WAKE_TIMEOUT = 5.0


async def _assert_wakes_early(sleep: Coroutine[Any, Any, _T], trigger: Callable[[], object]) -> _T:
    """Start *sleep*, let it suspend on its wait, fire *trigger*, and require it to return promptly.

    The single ``asyncio.sleep(0)`` yield runs the sleeper task up to its first
    suspension point, so the trigger fires while the sleeper is genuinely waiting
    rather than before it starts. The bounded ``wait_for`` is the assertion that
    the trigger woke it: an unwoken sleep of ``_LONG_SLEEP`` raises TimeoutError.
    """
    sleeper = asyncio.create_task(sleep)
    try:
        await asyncio.sleep(0)
        assert not sleeper.done(), "sleeper returned before the trigger fired"
        trigger()
        return await asyncio.wait_for(sleeper, timeout=_WAKE_TIMEOUT)
    finally:
        if not sleeper.done():
            sleeper.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await sleeper


class TestDaemonEnabledGuard:
    """SupervisorDaemon._poll_once skips when supervisor.enabled is False."""

    @pytest.mark.asyncio
    async def test_poll_skips_when_disabled(self, tmp_path: Path) -> None:
        from sova.supervisor.daemon import SupervisorDaemon

        cfg = MagicMock()
        cfg.supervisor.enabled = False
        cfg.supervisor.poll_interval_seconds = 60
        cfg.github_repo = "test/repo"

        daemon = SupervisorDaemon(
            config=cfg,
            project_dir=tmp_path,
            session_factory=MagicMock(),
        )

        with patch("sova.supervisor.daemon.load_config", return_value=cfg):
            result = await daemon._poll_once()
        assert "skipped" in result


class TestOversightLoopExit:
    """OversightAgent._run_loop exits when enabled becomes False."""

    @pytest.mark.asyncio
    async def test_loop_runs_cycle_when_enabled(self, tmp_path: Path) -> None:
        from sova.oversight.agent import OversightAgent

        call_count = 0

        cfg_enabled = MagicMock()
        cfg_enabled.enabled = True
        cfg_enabled.wake_interval_minutes = 0.001

        cfg_disabled = MagicMock()
        cfg_disabled.enabled = False

        agent = OversightAgent(config=cfg_enabled, project_dir=str(tmp_path))

        async def fake_cycle():
            nonlocal call_count
            call_count += 1

        configs = [cfg_enabled, cfg_disabled]

        def reload_side_effect():
            if configs:
                agent._config = configs.pop(0)
            return agent._config

        with (
            patch.object(agent, "_reload_config", side_effect=reload_side_effect),
            patch.object(agent, "run_cycle_once", side_effect=fake_cycle),
        ):
            agent._task = asyncio.current_task()
            await agent._run_loop()

        assert call_count == 1


class TestReloadDaemonConfigLifecycle:
    """reload_daemon_config stops/starts daemon based on enabled flag."""

    @pytest.mark.asyncio
    async def test_hot_reloads_when_enabled_and_running(self, tmp_path: Path) -> None:
        from sova.dashboard.services import daemon_registry as sup_mod
        from sova.dashboard.services.daemon_registry import reload_daemon_config

        daemon = MagicMock()
        daemon.running = True

        cfg = MagicMock()
        cfg.supervisor.enabled = True

        with (
            patch("sova.dashboard.services.daemon_registry.load_config", return_value=cfg),
            patch.object(sup_mod, "get_daemon", return_value=daemon),
        ):
            await reload_daemon_config(tmp_path)

        daemon.reload_config.assert_called_once_with(cfg)

    @pytest.mark.asyncio
    async def test_no_project_leaves_the_sole_daemon_running_when_disabled(self, tmp_path: Path) -> None:
        """A save that names no project (the root config) decides nothing about a project's daemon."""
        from sova.dashboard.services import daemon_registry as sup_mod

        daemon = MagicMock()
        daemon.running = True
        daemon.stop = AsyncMock()
        orig_registry = sup_mod._daemon_registry
        sup_mod._daemon_registry = {str(tmp_path.resolve()): daemon}
        try:
            cfg = MagicMock()
            cfg.supervisor.enabled = False
            with (
                patch("sova.dashboard.services.daemon_registry.load_config", return_value=cfg),
                patch.object(sup_mod, "get_project_dir", return_value=None),
                patch("sova.runs.pool.get_default_project_dir", return_value=None),
            ):
                await sup_mod.reload_daemon_config(None)

            daemon.stop.assert_not_awaited()
            assert sup_mod._daemon_registry == {str(tmp_path.resolve()): daemon}
        finally:
            sup_mod._daemon_registry = orig_registry

    def test_lifecycle_locks_are_keyed_on_the_resolved_path_and_cleared(self, tmp_path: Path) -> None:
        from sova.dashboard.services import daemon_registry as sup_mod

        sup_mod.clear_registries()
        first = sup_mod.get_lifecycle_lock(tmp_path)
        assert sup_mod.get_lifecycle_lock(tmp_path / ".." / tmp_path.name) is first
        sup_mod.clear_registries()
        assert sup_mod.get_lifecycle_lock(tmp_path) is not first


class TestRestartRequiredFlag:
    """Settings update returns restart_required for non-hot-reloadable keys."""

    def test_server_key_returns_restart_required(self) -> None:
        from sova.config.settings_meta import RESTART_REQUIRED_PREFIXES

        assert any("server." == p or "server.".startswith(p) for p in RESTART_REQUIRED_PREFIXES)

    def test_supervisor_key_no_restart_required(self) -> None:
        from sova.config.settings_meta import RESTART_REQUIRED_PREFIXES

        key = "supervisor.enabled"
        assert not any(key == p or key.startswith(p) for p in RESTART_REQUIRED_PREFIXES)

    def test_llm_provider_key_no_restart_required(self) -> None:
        """llm.provider is now live-reloadable, not restart-required."""
        from sova.config.settings_meta import RESTART_REQUIRED_PREFIXES

        key = "llm.provider"
        assert not any(key == p or key.startswith(p) for p in RESTART_REQUIRED_PREFIXES)

    def test_watch_key_returns_restart_required(self) -> None:
        from sova.config.settings_meta import RESTART_REQUIRED_PREFIXES

        key = "watch.poll_interval"
        assert any(key == p or key.startswith(p) for p in RESTART_REQUIRED_PREFIXES)

    def test_database_url_returns_restart_required(self) -> None:
        from sova.config.settings_meta import RESTART_REQUIRED_PREFIXES

        key = "database_url"
        assert any(key == p or key.startswith(p) for p in RESTART_REQUIRED_PREFIXES)

    def test_key_requires_restart_from_setting_meta(self) -> None:
        from sova.config.settings_meta import key_requires_restart

        assert key_requires_restart("watch.interval_active") is True

    def test_supervisor_enabled_applies_without_restart(self) -> None:
        """Saving supervisor.enabled starts or stops the daemon at once (reload_daemon_config), so the
        save must not answer restart_required: the page switches would show a false warning (#1461)."""
        from sova.config.settings_meta import key_requires_restart, match_reload_target

        assert match_reload_target("supervisor.enabled") == "supervisor"
        assert key_requires_restart("supervisor.enabled") is False


class TestConfigValueToStr:
    """JSON values from the settings form normalize to the service's string form."""

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [(True, "true"), (False, "false"), (3, "3"), (2.5, "2.5"), ("main", "main")],
    )
    def test_config_value_to_str(self, raw: object, expected: str) -> None:
        from sova.settings.store import config_value_to_str

        assert config_value_to_str(raw) == expected


class TestApplyConfigUpdate:
    """A saved setting propagates to running components and annotates the result."""

    async def test_apply_config_update_syncs_pool_and_flags_restart(self, tmp_path: Path) -> None:
        from sova.dashboard.services import settings_service

        result: dict = {"status": "ok"}
        with (
            patch("sova.runs.pool.sync_max_concurrent") as sync,
            patch.object(settings_service, "reload_all_configs", AsyncMock(return_value=None)) as reload,
            patch.object(settings_service, "key_requires_restart", return_value=True),
        ):
            await settings_service.apply_config_update(tmp_path, "max_parallel_agents", result)

        sync.assert_called_once_with(tmp_path)
        reload.assert_awaited_once_with(tmp_path, "max_parallel_agents")
        assert result == {"status": "ok", "restart_required": True}

    async def test_apply_config_update_records_lifecycle_error(self, tmp_path: Path) -> None:
        from sova.dashboard.services import settings_service

        result: dict = {"status": "ok"}
        with (
            patch("sova.runs.pool.sync_max_concurrent") as sync,
            patch.object(settings_service, "reload_all_configs", AsyncMock(return_value="boom")),
        ):
            await settings_service.apply_config_update(tmp_path, "llm.provider", result)

        sync.assert_not_called()
        assert result == {"status": "ok", "lifecycle_error": "boom"}


class TestLifecycleErrorPropagation:
    """Lifecycle failures propagate to the caller instead of being swallowed."""

    @pytest.mark.asyncio
    async def test_daemon_stop_failure_raises(self, tmp_path: Path) -> None:
        from sova.dashboard.services import daemon_registry as sup_mod
        from sova.dashboard.services.daemon_registry import reload_daemon_config

        daemon = MagicMock()
        daemon.running = True
        daemon.stop = AsyncMock(side_effect=RuntimeError("stop failed"))

        cfg = MagicMock()
        cfg.supervisor.enabled = False

        project_dir = tmp_path
        resolved_key = str(project_dir.resolve())

        orig_registry = sup_mod._daemon_registry
        sup_mod._daemon_registry = {resolved_key: daemon}
        try:
            with (
                patch("sova.dashboard.services.daemon_registry.load_config", return_value=cfg),
                patch.object(sup_mod, "get_daemon", return_value=daemon),
            ):
                with pytest.raises(RuntimeError, match="stop failed"):
                    await reload_daemon_config(project_dir)
        finally:
            sup_mod._daemon_registry = orig_registry


class TestWatchdogReloadConfig:
    """AgentWatchdog.reload_config swaps config and wakes interruptible sleep."""

    @pytest.mark.asyncio
    async def test_interruptible_sleep_wakes_on_reload(self, tmp_path: Path) -> None:
        from sova.supervisor.watchdog import AgentWatchdog

        cfg = MagicMock()
        cfg.check_interval_seconds = 30

        wd = AgentWatchdog(config=cfg, project_dir=tmp_path)

        await _assert_wakes_early(wd._interruptible_sleep(_LONG_SLEEP), lambda: wd.reload_config(cfg))
        assert not wd._wake_event.is_set()


class TestPRMonitorReloadConfig:
    """PRMonitor.reload_config swaps config and wakes interruptible sleep."""

    @pytest.mark.asyncio
    async def test_interruptible_sleep_wakes_on_reload(self, tmp_path: Path) -> None:
        from sova.supervisor.pr_monitor import PRMonitor

        cfg = MagicMock()
        cfg.poll_interval = 60
        ncfg = MagicMock()

        mon = PRMonitor(
            project_dir=tmp_path,
            monitor_config=cfg,
            notification_config=ncfg,
            repo="test/repo",
            github_user="testuser",
        )

        await _assert_wakes_early(mon._interruptible_sleep(_LONG_SLEEP), lambda: mon.reload_config(cfg, ncfg))
        assert not mon._wake_event.is_set()


class TestMergeQueueMonitorReloadConfig:
    """MergeQueueMonitor.reload_config swaps config and wakes sleep."""

    @pytest.mark.asyncio
    async def test_interruptible_sleep_wakes_on_reload_not_stop(self, tmp_path: Path) -> None:
        from sova.dashboard.services.merge_queue_monitor import MergeQueueMonitor

        cfg = MagicMock()
        cfg.merge_queue_poll_interval = 120

        mon = MergeQueueMonitor(
            project_dir=tmp_path,
            repo="test/repo",
            github_user="testuser",
            integration_config=cfg,
        )

        should_stop = await _assert_wakes_early(mon._interruptible_sleep(_LONG_SLEEP), lambda: mon.reload_config(cfg))
        assert not should_stop

    @pytest.mark.asyncio
    async def test_interruptible_sleep_exits_on_stop(self, tmp_path: Path) -> None:
        from sova.dashboard.services.merge_queue_monitor import MergeQueueMonitor

        cfg = MagicMock()
        cfg.merge_queue_poll_interval = 120

        mon = MergeQueueMonitor(
            project_dir=tmp_path,
            repo="test/repo",
            github_user="testuser",
            integration_config=cfg,
        )

        should_stop = await _assert_wakes_early(mon._interruptible_sleep(_LONG_SLEEP), mon.stop)
        assert should_stop


class TestReviewRequestLoopWake:
    """ReviewRequestLoop reads its settings every cycle, so a changed quota setting only wakes it."""

    @pytest.mark.asyncio
    async def test_wake_ends_the_sleep_early(self, tmp_path: Path) -> None:
        from sova.supervisor.review_requests import ReviewRequestLoop

        loop_instance = ReviewRequestLoop(tmp_path)
        await _assert_wakes_early(loop_instance._interruptible_sleep(_LONG_SLEEP), loop_instance.wake)
        assert not loop_instance._wake_event.is_set()


class TestOversightAgentReloadConfig:
    """OversightAgent.reload_config accepts ProjectConfig and wakes sleep."""

    def test_reload_without_config_falls_back_to_disk(self, tmp_path: Path) -> None:
        from sova.oversight.agent import OversightAgent

        agent = OversightAgent(config=MagicMock(), project_dir=str(tmp_path))
        with patch.object(agent, "_reload_config") as mock_disk:
            agent.reload_config()
            mock_disk.assert_called_once()

    @pytest.mark.asyncio
    async def test_interruptible_sleep_wakes_on_reload(self, tmp_path: Path) -> None:
        from sova.oversight.agent import OversightAgent

        agent = OversightAgent(config=MagicMock(), project_dir=str(tmp_path))

        project_cfg = MagicMock()
        await _assert_wakes_early(agent._interruptible_sleep(_LONG_SLEEP), lambda: agent.reload_config(project_cfg))
        assert agent._config is project_cfg.oversight
        assert not agent._wake_event.is_set()


class TestInterruptibleSleepTimeout:
    """Interruptible sleep reaches timeout when no event fires."""

    @pytest.mark.asyncio
    async def test_watchdog_sleep_timeout_path(self, tmp_path: Path) -> None:
        from sova.supervisor.watchdog import AgentWatchdog

        wd = AgentWatchdog(config=MagicMock(), project_dir=tmp_path)
        import time

        t0 = time.monotonic()
        await wd._interruptible_sleep(0.05)
        elapsed = time.monotonic() - t0
        assert elapsed >= 0.04

    @pytest.mark.asyncio
    async def test_pr_monitor_sleep_timeout_path(self, tmp_path: Path) -> None:
        from sova.supervisor.pr_monitor import PRMonitor

        mon = PRMonitor(
            project_dir=tmp_path,
            monitor_config=MagicMock(poll_interval=60),
            notification_config=MagicMock(),
            repo="test/repo",
            github_user="testuser",
        )
        import time

        t0 = time.monotonic()
        await mon._interruptible_sleep(0.05)
        elapsed = time.monotonic() - t0
        assert elapsed >= 0.04


class TestMergeQueueReloadWithNotification:
    """MergeQueueMonitor.reload_config passes notification_config when provided."""

    def test_reload_sets_notification_config(self, tmp_path: Path) -> None:
        from sova.dashboard.services.merge_queue_monitor import MergeQueueMonitor

        ncfg = MagicMock()
        mon = MergeQueueMonitor(
            project_dir=tmp_path,
            repo="test/repo",
            github_user="testuser",
            integration_config=MagicMock(),
        )
        assert mon.notification_config is None
        new_icfg = MagicMock()
        mon.reload_config(new_icfg, notification_config=ncfg)
        assert mon.notification_config is ncfg


class TestDispatchConfigReload:
    """dispatch_config_reload routes to the correct daemon."""

    @pytest.mark.asyncio
    async def test_quota_change_starts_a_loop_when_none_is_registered(self, tmp_path: Path) -> None:
        """Enabling the quota after server start must start a loop; there is none to reload."""
        from sova.dashboard.services.settings_service import dispatch_config_reload

        cfg = MagicMock()
        with patch("sova.dashboard.services.daemon_registry.ensure_review_request_loop") as ensure:
            await dispatch_config_reload("coderabbit_quota", cfg, {}, tmp_path)
        ensure.assert_called_once_with(tmp_path, cfg)

    @pytest.mark.asyncio
    async def test_quota_change_wakes_a_registered_loop(self, tmp_path: Path) -> None:
        from sova.dashboard.services.settings_service import dispatch_config_reload

        loop = MagicMock()
        with patch("sova.dashboard.services.daemon_registry.ensure_review_request_loop") as ensure:
            await dispatch_config_reload("coderabbit_quota", MagicMock(), {"review_requests": loop}, tmp_path)
        loop.wake.assert_called_once_with()
        ensure.assert_not_called()


class TestReloadAllConfigs:
    """reload_all_configs dispatches to correct daemons based on key prefix."""

    @pytest.mark.asyncio
    async def test_pr_monitor_key_dispatches_to_monitors(self, tmp_path: Path) -> None:
        from sova.dashboard.services.settings_service import reload_all_configs

        cfg = MagicMock()
        mon = MagicMock()

        project_dir = tmp_path
        resolved_key = str(project_dir.resolve())

        with (
            patch("sova.dashboard.services.settings_service.load_config", return_value=cfg),
            patch(
                "sova.dashboard.services.daemon_registry.get_daemon_components",
                return_value={resolved_key: {"pr_monitors": [mon]}},
            ),
        ):
            err = await reload_all_configs(project_dir, "pr_monitor.poll_interval")

        assert err is None
        mon.reload_config.assert_called_once_with(cfg.pr_monitor, cfg.notification)

    @pytest.mark.asyncio
    async def test_a_saved_quota_setting_is_visible_to_the_reload_that_follows(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Real config load and a real project database: the write and the reload must read the same store.

        The write has no project argument and lands in the database `init_db(resolved)` opened at startup;
        the reload reads the project the default names. The app project and the working directory differ
        on purpose: a reload that fell back to `load_config(project_dir)` would read the working
        directory's store, find `enabled=False`, and start no loop.
        """
        from sova.dashboard.services.settings_service import reload_all_configs
        from sova.db.session import close_db, init_db
        from sova.settings import store

        app_project = tmp_path / "app-project"
        app_project.mkdir()
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        monkeypatch.delenv("SOVA_DATABASE_URL", raising=False)
        monkeypatch.chdir(elsewhere)
        await init_db(app_project)
        try:
            with (
                patch("sova.dashboard.services.settings_service.get_default_project_dir", return_value=app_project),
                patch("sova.dashboard.services.daemon_registry.ensure_review_request_loop") as ensure,
            ):
                saved = await store.update_config(None, key="coderabbit_quota.enabled", value="true")
                err = await reload_all_configs(None, "coderabbit_quota.enabled")
        finally:
            await close_db()

        assert saved.get("status") == "ok"
        assert err is None
        ensure.assert_called_once()
        started_dir, started_cfg = ensure.call_args.args
        assert started_dir == app_project
        assert started_cfg.coderabbit_quota.enabled is True

    @pytest.mark.asyncio
    async def test_integration_key_dispatches_to_merge_queue(self, tmp_path: Path) -> None:
        from sova.dashboard.services.settings_service import reload_all_configs

        cfg = MagicMock()
        mqm = MagicMock()

        project_dir = tmp_path
        resolved_key = str(project_dir.resolve())

        with (
            patch("sova.dashboard.services.settings_service.load_config", return_value=cfg),
            patch(
                "sova.dashboard.services.daemon_registry.get_daemon_components",
                return_value={resolved_key: {"merge_queue_monitors": [mqm]}},
            ),
        ):
            err = await reload_all_configs(project_dir, "integration.merge_queue_timeout")

        assert err is None
        mqm.reload_config.assert_called_once_with(cfg.integration, cfg.notification)

    @pytest.mark.asyncio
    async def test_llm_key_reloads_provider(self, tmp_path: Path) -> None:
        from sova.dashboard.services.settings_service import reload_all_configs

        cfg = MagicMock()

        project_dir = tmp_path

        with (
            patch("sova.dashboard.services.settings_service.load_config", return_value=cfg),
            patch("sova.dashboard.services.daemon_registry.get_daemon_components", return_value={}),
            patch("sova.llm.client.reload_provider") as mock_reload,
        ):
            err = await reload_all_configs(project_dir, "llm.model")

        assert err is None
        mock_reload.assert_called_once_with(cfg, project_dir)

    @pytest.mark.asyncio
    async def test_supervisor_key_dispatches_to_daemon_config(self, tmp_path: Path) -> None:
        from sova.dashboard.services.settings_service import reload_all_configs

        cfg = MagicMock()
        project_dir = tmp_path

        with (
            patch("sova.dashboard.services.settings_service.load_config", return_value=cfg),
            patch("sova.dashboard.services.daemon_registry.get_daemon_components", return_value={}),
            patch(
                "sova.dashboard.services.daemon_registry.reload_daemon_config", new_callable=AsyncMock
            ) as mock_reload,
        ):
            err = await reload_all_configs(project_dir, "supervisor.enabled")

        assert err is None
        mock_reload.assert_called_once_with(project_dir)

    @pytest.mark.asyncio
    async def test_reload_failure_returns_error_message(self, tmp_path: Path) -> None:
        from sova.dashboard.services.settings_service import reload_all_configs

        cfg = MagicMock()
        wd = MagicMock()
        wd.reload_config.side_effect = RuntimeError("boom")

        project_dir = tmp_path
        resolved_key = str(project_dir.resolve())

        with (
            patch("sova.dashboard.services.settings_service.load_config", return_value=cfg),
            patch(
                "sova.dashboard.services.daemon_registry.get_daemon_components",
                return_value={resolved_key: {"watchdog": wd}},
            ),
        ):
            err = await reload_all_configs(project_dir, "watchdog.enabled")

        assert err is not None
        assert "watchdog" in err
