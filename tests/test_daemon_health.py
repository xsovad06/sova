"""Tests for sova.utils.daemon_health, and for what each background loop records in it."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from contextlib import AbstractContextManager
from datetime import datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from sova.config.models import (
    CodeRabbitQuotaConfig,
    IntegrationConfig,
    NotificationConfig,
    OversightConfig,
    PRMonitorConfig,
    ProjectConfig,
    SupervisorConfig,
    WatchdogConfig,
)
from sova.utils import daemon_health

# Background loops here run against stubs; the few that open a session use the shared in-memory DB.
pytestmark = pytest.mark.usefixtures("reset_db_rows")


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    fake = _Clock()
    monkeypatch.setattr(daemon_health, "_clock", fake)
    return fake


@pytest.mark.parametrize(
    ("enabled", "exited", "interval_s", "last_cycle", "now", "expected"),
    [
        (True, False, 200, None, 600, "starting"),
        (True, False, 200, None, 601, "stalled"),
        (True, False, 200, 500, 1100, "ok"),
        (True, False, 200, 500, 1101, "stalled"),
        # A short interval waits out the 300 s floor, not three of its own intervals.
        (True, False, 5, 500, 800, "ok"),
        (True, False, 5, 500, 801, "stalled"),
        (True, False, 5, None, 300, "starting"),
        # An exited task is stalled at once, before or after its first cycle.
        (True, True, 200, None, 1, "stalled"),
        (True, True, 200, 500, 501, "stalled"),
        (False, True, 200, 500, 9000, "off"),
    ],
)
def test_daemon_state(
    enabled: bool, exited: bool, interval_s: float, last_cycle: float | None, now: float, expected: str
) -> None:
    state = daemon_health.daemon_state(
        enabled=enabled, exited=exited, interval_s=interval_s, registered_at=0, last_cycle=last_cycle, now=now
    )
    assert state == expected


class TestRegistry:
    def test_only_a_successful_cycle_advances_the_last_cycle_time(self, tmp_path: Path, clock: _Clock) -> None:
        daemon_health.register(tmp_path, "d", enabled=True, interval_s=100)
        daemon_health.record_cycle(tmp_path, "d", ok=True, interval_s=100)
        first = daemon_health.snapshot(tmp_path)["d"]
        assert first["state"] == "ok"
        assert first["last_cycle_at"] is not None
        assert datetime.fromisoformat(first["last_cycle_at"]).utcoffset().total_seconds() == 0  # type: ignore[union-attr]

        clock.now += 301
        daemon_health.record_cycle(tmp_path, "d", ok=False, interval_s=90)
        assert daemon_health.snapshot(tmp_path)["d"] == {**first, "state": "stalled", "interval_s": 90}

        # A longer interval set while it runs counts from the next pass on, a failed one included.
        daemon_health.record_cycle(tmp_path, "d", ok=False, interval_s=600)
        assert daemon_health.snapshot(tmp_path)["d"]["state"] == "ok"

    def test_a_cycle_of_an_unregistered_daemon_is_ignored(self, tmp_path: Path) -> None:
        """A loop still finishing its pass after the shutdown cleared the record must not bring it back."""
        daemon_health.register(tmp_path, "d", enabled=True, interval_s=100)
        daemon_health.clear()
        daemon_health.record_cycle(tmp_path, "d", ok=True, interval_s=100)
        assert daemon_health.snapshot(tmp_path) == {}

    def test_a_long_pass_is_not_stalled_until_its_own_limit_passes(self, tmp_path: Path, clock: _Clock) -> None:
        daemon_health.register(tmp_path, "d", enabled=True, interval_s=100)
        daemon_health.allow_long_cycle(tmp_path, "d", seconds=600)
        clock.now += 900
        assert daemon_health.snapshot(tmp_path)["d"]["state"] == "starting"
        clock.now += 1
        assert daemon_health.snapshot(tmp_path)["d"]["state"] == "stalled"

        # The allowance is the pass's own: the next one is back on the ordinary limit.
        daemon_health.record_cycle(tmp_path, "d", ok=True, interval_s=100)
        daemon_health.allow_long_cycle(tmp_path, "d", seconds=600)
        daemon_health.record_cycle(tmp_path, "d", ok=True, interval_s=100)
        clock.now += 301
        assert daemon_health.snapshot(tmp_path)["d"]["state"] == "stalled"

    def test_a_second_long_step_extends_an_allowance_that_still_holds(self, tmp_path: Path, clock: _Clock) -> None:
        daemon_health.register(tmp_path, "d", enabled=True, interval_s=100)
        daemon_health.allow_long_cycle(tmp_path, "d", seconds=600)
        clock.now += 800
        daemon_health.allow_long_cycle(tmp_path, "d", seconds=600)
        clock.now += 900
        assert daemon_health.snapshot(tmp_path)["d"]["state"] == "starting"

    @pytest.mark.parametrize("cycled_before", [True, False])
    def test_a_new_long_pass_does_not_clear_a_stall(self, tmp_path: Path, clock: _Clock, cycled_before: bool) -> None:
        """Only a successful cycle does, or a daemon whose long passes all fail would read healthy during each one."""
        daemon_health.register(tmp_path, "d", enabled=True, interval_s=100)
        if cycled_before:
            daemon_health.record_cycle(tmp_path, "d", ok=True, interval_s=100)
        clock.now += 301
        daemon_health.record_cycle(tmp_path, "d", ok=False, interval_s=100)

        daemon_health.allow_long_cycle(tmp_path, "d", seconds=600)
        assert daemon_health.snapshot(tmp_path)["d"]["state"] == "stalled"

        daemon_health.record_cycle(tmp_path, "d", ok=True, interval_s=100)
        assert daemon_health.snapshot(tmp_path)["d"]["state"] == "ok"

    def test_one_failed_long_pass_leaves_a_retry_and_a_second_stalls(self, tmp_path: Path, clock: _Clock) -> None:
        def long_failed_pass() -> str:
            daemon_health.allow_long_cycle(tmp_path, "d", seconds=2100)
            clock.now += 1000
            daemon_health.record_cycle(tmp_path, "d", ok=False, interval_s=120)
            return daemon_health.snapshot(tmp_path)["d"]["state"]

        daemon_health.register(tmp_path, "d", enabled=True, interval_s=120)
        daemon_health.record_cycle(tmp_path, "d", ok=True, interval_s=120)
        assert long_failed_pass() == "ok"
        clock.now += 120
        assert long_failed_pass() == "stalled"

        # A success renews both the allowance and the retry.
        daemon_health.record_cycle(tmp_path, "d", ok=True, interval_s=120)
        assert long_failed_pass() == "ok"
        clock.now += 361
        assert daemon_health.snapshot(tmp_path)["d"]["state"] == "stalled"

    def test_a_change_to_an_unknown_field_raises(self, tmp_path: Path) -> None:
        daemon_health.register(tmp_path, "d", enabled=True, interval_s=100)
        with pytest.raises(AttributeError):
            daemon_health._update(tmp_path, "d", last_cicle=1.0)

    def test_projects_and_the_server_keep_separate_records(self, tmp_path: Path) -> None:
        daemon_health.register(tmp_path / "a", "d", enabled=True, interval_s=100)
        daemon_health.register(None, "d", enabled=False, interval_s=5)

        assert daemon_health.snapshot(tmp_path / "a" / ".." / "a")["d"]["state"] == "starting"
        assert daemon_health.snapshot(None)["d"]["state"] == "off"
        assert daemon_health.snapshot(tmp_path / "b") == {}

    def test_a_failed_start_is_stalled_until_a_loop_starts(self, tmp_path: Path) -> None:
        async def start() -> None:
            daemon_health.loop_started(tmp_path, "d", interval_s=100)
            assert daemon_health.snapshot(tmp_path)["d"]["state"] == "starting"

        daemon_health.register(tmp_path, "d", enabled=True, interval_s=100)
        daemon_health.start_failed(tmp_path, "d")
        assert daemon_health.snapshot(tmp_path)["d"]["state"] == "stalled"
        asyncio.run(start())

    @pytest.mark.parametrize("error", [None, RuntimeError("secret detail")])
    async def test_an_exited_loop_is_stalled_and_reports_no_error_text(
        self, tmp_path: Path, error: Exception | None
    ) -> None:
        async def loop() -> None:
            daemon_health.loop_started(tmp_path, "d", interval_s=100)
            daemon_health.record_cycle(tmp_path, "d", ok=True, interval_s=100)
            if error is not None:
                raise error

        await asyncio.gather(asyncio.create_task(loop()), return_exceptions=True)

        report = daemon_health.snapshot(tmp_path)["d"]
        assert report["state"] == "stalled"
        assert set(report) == {"state", "last_cycle_at", "interval_s"}


# What a pass does in the loop tests below: return this value, or raise it.
_FAILURE = RuntimeError("pass failed")


async def _state_after_one_pass(
    run: Callable[[], Awaitable[object]], sleep: AbstractContextManager[object], project_dir: Path | None, name: str
) -> daemon_health.DaemonReport:
    """Run a loop until *sleep* cancels it after its first pass, and return what it recorded."""
    with sleep, pytest.raises(asyncio.CancelledError):
        await run()
    return daemon_health.snapshot(project_dir)[name]


def _cancel_on_sleep(target: object) -> AbstractContextManager[object]:
    return patch.object(target, "_interruptible_sleep", side_effect=asyncio.CancelledError)


class TestLoopsRecordTheirCycles:
    """Each loop records a good pass, and leaves a pass that failed (raised, or reported by its result) unrecorded."""

    @pytest.mark.parametrize(
        ("outcome", "recorded"),
        [
            ({}, True),
            ({"quota": {"error": "x"}}, False),
            ({"health": {"db": "error: x"}}, False),
            (_FAILURE, False),
        ],
    )
    async def test_supervisor(self, tmp_path: Path, outcome: object, recorded: bool) -> None:
        from sova.supervisor.daemon import SupervisorDaemon

        cfg = ProjectConfig(supervisor=SupervisorConfig(enabled=True, poll_interval_seconds=90))
        daemon = SupervisorDaemon(config=cfg, project_dir=tmp_path, session_factory=MagicMock())
        daemon._running = True
        with (
            patch.object(daemon, "_poll_once", AsyncMock(side_effect=[outcome])),
            patch.object(daemon, "_purge_old_logs", AsyncMock()),
        ):
            report = await _state_after_one_pass(
                daemon._run_loop, _cancel_on_sleep(daemon), tmp_path, daemon_health.SUPERVISOR
            )
        assert (report["last_cycle_at"] is not None) is recorded
        assert report["interval_s"] == 90

    @pytest.mark.parametrize(
        ("outcomes", "delays", "ever_stalled"),
        [
            ([{}, _FAILURE, {}], [120, 120, 120], False),
            ([{}, {"quota": {"error": "x"}}, {}], [120, 120, 120], False),
            ([{}, _FAILURE, _FAILURE, _FAILURE], [120, 120, 240, 480], True),
        ],
        ids=["one-failure", "one-partial-failure", "keeps-failing"],
    )
    async def test_a_supervisor_stalls_on_repeated_failures_not_on_one(
        self, tmp_path: Path, clock: _Clock, outcomes: list[object], delays: list[int], ever_stalled: bool
    ) -> None:
        """The backoff is not part of the allowed time, so the first retry has to fit inside it."""
        from sova.supervisor.daemon import SupervisorDaemon

        cfg = ProjectConfig(supervisor=SupervisorConfig(enabled=True, poll_interval_seconds=120))
        daemon = SupervisorDaemon(config=cfg, project_dir=tmp_path, session_factory=MagicMock())
        daemon._running = True
        states: set[str] = set()
        slept: list[float] = []
        remaining = iter(outcomes)

        def advance(seconds: float) -> None:
            clock.now += seconds
            states.add(daemon_health.snapshot(tmp_path)[daemon_health.SUPERVISOR]["state"])

        async def poll() -> object:
            advance(30)
            outcome = next(remaining)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        async def sleep(delay: float) -> None:
            slept.append(delay)
            if len(slept) == len(outcomes):
                raise asyncio.CancelledError
            advance(delay)

        with (
            patch.object(daemon, "_poll_once", side_effect=poll),
            patch.object(daemon, "_purge_old_logs", AsyncMock()),
            patch.object(daemon, "_interruptible_sleep", side_effect=sleep),
            pytest.raises(asyncio.CancelledError),
        ):
            await daemon._run_loop()

        assert slept == delays
        assert ("stalled" in states) is ever_stalled

    @pytest.mark.parametrize(
        ("switches", "actions", "limit"),
        [
            ({"llm_planning": True, "planner_timeout_seconds": 200, "planner_max_attempts": 2}, [], 400),
            # Two of the three rebases fit in one pass; each may take 5 commits x 60 s, a 300 s hook and 600 s margin.
            ({"require_approval": False, "max_spawns_per_cycle": 2}, ["spawn_rebase"] * 3, 2 * 1200),
            ({"require_approval": False}, ["spawn_developer"], None),
        ],
        ids=["planner", "rebases", "agent-start"],
    )
    async def test_supervisor_allows_for_the_long_work_of_a_pass(
        self, tmp_path: Path, clock: _Clock, switches: dict, actions: list[str], limit: int | None
    ) -> None:
        from sova.supervisor.daemon import SupervisorDaemon
        from sova.supervisor.progression import ProgressionAction, ProgressionDecision

        cfg = ProjectConfig(supervisor=SupervisorConfig(enabled=True, **switches), llm={"cli_timeout": 60})
        daemon = SupervisorDaemon(config=cfg, project_dir=tmp_path, session_factory=MagicMock())
        daemon_health.register(tmp_path, daemon_health.SUPERVISOR, enabled=True, interval_s=60)
        during: list[str] = []

        def work(*_args: object, **_kwargs: object) -> None:
            for seconds in ((limit or 0) + daemon_health.STALE_FLOOR_SECONDS, 1):
                clock.now += seconds
                during.append(daemon_health.snapshot(tmp_path)[daemon_health.SUPERVISOR]["state"])

        engine = MagicMock(
            evaluate_all=AsyncMock(
                return_value=[
                    ProgressionDecision(issue_number=1, action=ProgressionAction(a), reason="") for a in actions
                ]
            ),
            execute_decisions=AsyncMock(side_effect=None if cfg.supervisor.llm_planning else work),
        )
        with (
            patch("sova.supervisor.progression.TaskProgressionEngine", return_value=engine),
            patch("sova.supervisor.planner.SupervisorPlanner.plan", AsyncMock(side_effect=work)),
            patch.object(daemon, "_log_decisions_batch", AsyncMock()),
        ):
            result, _engine = await daemon._poll_progression(MagicMock(), cfg)

        assert "error" not in result
        assert during == ["starting", "stalled"]

    @pytest.mark.parametrize(("outcome", "recorded"), [(True, True), (False, False), (_FAILURE, False)])
    async def test_pr_monitor(self, tmp_path: Path, outcome: object, recorded: bool) -> None:
        from sova.supervisor.pr_monitor import PRMonitor

        monitor = PRMonitor(tmp_path, PRMonitorConfig(poll_interval=77), NotificationConfig(), "o/r", "")
        with patch.object(monitor, "_poll_cycle", AsyncMock(side_effect=[outcome])):
            report = await _state_after_one_pass(
                monitor.run_loop, _cancel_on_sleep(monitor), tmp_path, daemon_health.PR_MONITOR
            )
        assert (report["last_cycle_at"] is not None) is recorded
        assert report["interval_s"] == 77

    @pytest.mark.parametrize(("outcome", "recorded"), [(True, True), (False, False), (_FAILURE, False)])
    async def test_merge_queue_monitor(self, tmp_path: Path, outcome: object, recorded: bool) -> None:
        from sova.dashboard.services.merge_queue_monitor import MergeQueueMonitor

        monitor = MergeQueueMonitor(tmp_path, "o/r", "", IntegrationConfig(merge_queue_poll_interval=44))
        with patch.object(monitor, "_poll_cycle", AsyncMock(side_effect=[outcome])):
            report = await _state_after_one_pass(
                monitor.run_loop, _cancel_on_sleep(monitor), tmp_path, daemon_health.MERGE_QUEUE_MONITOR
            )
        assert (report["last_cycle_at"] is not None) is recorded
        assert report["interval_s"] == 44

    @pytest.mark.parametrize(("outcome", "recorded"), [([], True), (_FAILURE, False)])
    async def test_watchdog(self, tmp_path: Path, outcome: object, recorded: bool) -> None:
        from sova.supervisor.watchdog import AgentWatchdog

        watchdog = AgentWatchdog(WatchdogConfig(check_interval_seconds=55), tmp_path)
        with patch.object(watchdog, "_scan_once", AsyncMock(side_effect=[outcome])):
            report = await _state_after_one_pass(
                watchdog._run_loop, _cancel_on_sleep(watchdog), tmp_path, daemon_health.WATCHDOG
            )
        assert (report["last_cycle_at"] is not None) is recorded
        assert report["interval_s"] == 55

    @pytest.mark.parametrize(("outcome", "recorded"), [(0, True), (_FAILURE, False)])
    async def test_pr_throttle(self, tmp_path: Path, outcome: object, recorded: bool) -> None:
        from sova.supervisor import pr_throttle

        loop = pr_throttle.PRThrottleLoop(
            AsyncMock(return_value=MagicMock(__aenter__=AsyncMock(), __aexit__=AsyncMock(return_value=None))),
            CodeRabbitQuotaConfig(enabled=True),
            project_dir=tmp_path,
        )
        with patch.object(pr_throttle, "process_queue", AsyncMock(side_effect=[outcome])):
            report = await _state_after_one_pass(loop.run, _cancel_on_sleep(loop), tmp_path, daemon_health.PR_THROTTLE)
        assert (report["last_cycle_at"] is not None) is recorded

    @pytest.mark.parametrize(("outcome", "recorded"), [(True, True), (False, False)])
    async def test_oversight(self, outcome: bool, recorded: bool) -> None:
        from sova.oversight.agent import OversightAgent

        agent = OversightAgent(OversightConfig(enabled=True, wake_interval_minutes=2))
        with (
            patch.object(agent, "_reload_config"),
            patch.object(agent, "run_cycle_once", AsyncMock(return_value=outcome)),
        ):
            report = await _state_after_one_pass(
                agent._run_loop, _cancel_on_sleep(agent), None, daemon_health.OVERSIGHT
            )
        assert (report["last_cycle_at"] is not None) is recorded
        assert report["interval_s"] == 120

    @pytest.mark.parametrize(("outcome", "recorded"), [(True, True), (False, False), (_FAILURE, False)])
    async def test_liveness_sweep(self, outcome: object, recorded: bool) -> None:
        from sova.dashboard import app as app_module

        with (
            patch.object(app_module, "_liveness_sweep_once", AsyncMock(side_effect=[outcome])),
            patch.object(app_module, "_maybe_probe_connectivity", AsyncMock()),
        ):
            report = await _state_after_one_pass(
                lambda: app_module._liveness_sweep_loop(None, True),
                patch("asyncio.sleep", side_effect=[None, asyncio.CancelledError()]),
                None,
                daemon_health.LIVENESS_SWEEP,
            )
        assert (report["last_cycle_at"] is not None) is recorded

    @pytest.mark.parametrize(
        ("broken", "recorded"),
        [
            (None, True),
            ("sova.dashboard.app.recover_stale_runs", False),
            ("sova.runs.recovery.attempt_network_self_heal", False),
            ("sova.dashboard.app._try_load_config", False),
            ("sova.dashboard.services.maintenance_service.run_daily_upkeep", False),
        ],
    )
    async def test_recovery_needs_every_step_of_every_project(
        self, tmp_path: Path, broken: str | None, recorded: bool
    ) -> None:
        """Each step reports its own failure (None, or False for the upkeep) without stopping the pass."""
        from sova.dashboard import app as app_module

        bad = tmp_path / "bad"

        def _step(
            target: str, good: object, failed: object, *, is_async: bool = True
        ) -> AbstractContextManager[object]:
            def answer(path: Path, *_args: object) -> object:
                return failed if target == broken and path == bad else good

            return patch(target, AsyncMock(side_effect=answer) if is_async else MagicMock(side_effect=answer))

        with (
            patch.object(app_module, "_collect_sweep_dirs", return_value=[bad, tmp_path / "good"]),
            patch.object(app_module, "notify_restart_required_once"),
            _step("sova.dashboard.app.recover_stale_runs", [], None),
            _step("sova.runs.recovery.attempt_network_self_heal", [], None),
            _step("sova.dashboard.app._try_load_config", ProjectConfig(), None, is_async=False),
            _step("sova.dashboard.services.maintenance_service.run_daily_upkeep", True, False),
        ):
            report = await _state_after_one_pass(
                lambda: app_module._periodic_recovery_loop(None, True),
                patch("asyncio.sleep", side_effect=[None, asyncio.CancelledError()]),
                None,
                daemon_health.RECOVERY,
            )
        assert (report["last_cycle_at"] is not None) is recorded


class TestSwitchedOff:
    async def test_a_supervisor_that_reads_its_switch_as_off_reports_off(self, tmp_path: Path) -> None:
        from sova.supervisor.daemon import SupervisorDaemon

        daemon = SupervisorDaemon(
            config=ProjectConfig(supervisor=SupervisorConfig(enabled=True)),
            project_dir=tmp_path,
            session_factory=MagicMock(),
        )
        states: list[str] = []

        async def sleep(_delay: float) -> None:
            states.append(daemon_health.snapshot(tmp_path)[daemon_health.SUPERVISOR]["state"])
            if len(states) == 2:
                raise asyncio.CancelledError

        switches = [ProjectConfig(supervisor=SupervisorConfig(enabled=on)) for on in (False, True)]
        with (
            patch("sova.supervisor.daemon.load_config", side_effect=switches),
            patch("sova.adapters.create_adapter"),
            patch.object(daemon, "_purge_old_logs", AsyncMock()),
            patch.object(daemon, "_poll_quota", AsyncMock(return_value={})),
            patch.object(daemon, "_poll_progression", AsyncMock(return_value=({}, None))),
            patch.object(daemon, "_poll_epic_close", AsyncMock(return_value={})),
            patch.object(daemon, "_poll_health", AsyncMock(return_value={"db": "ok"})),
            patch.object(daemon, "_interruptible_sleep", side_effect=sleep),
        ):
            daemon._running = True
            with pytest.raises(asyncio.CancelledError):
                await daemon._run_loop()

        assert states == ["off", "ok"]

    async def test_a_stopped_supervisor_is_off_not_stalled(self, tmp_path: Path) -> None:
        """POST /supervisor/stop leaves supervisor.enabled on, but nobody expects the loop to run."""
        from sova.supervisor.daemon import SupervisorDaemon

        daemon = SupervisorDaemon(
            config=ProjectConfig(supervisor=SupervisorConfig(enabled=True)),
            project_dir=tmp_path,
            session_factory=MagicMock(),
        )
        polled = asyncio.Event()

        async def poll_once() -> dict:
            polled.set()
            return {}

        with (
            patch.object(daemon, "_poll_once", side_effect=poll_once),
            patch.object(daemon, "_purge_old_logs", AsyncMock()),
        ):
            daemon.start()
            await asyncio.wait_for(polled.wait(), timeout=5)
            await daemon.stop()

        assert daemon_health.snapshot(tmp_path)[daemon_health.SUPERVISOR]["state"] == "off"

    async def test_an_oversight_loop_that_ends_because_it_was_turned_off_is_off(self) -> None:
        from sova.oversight.agent import OversightAgent

        agent = OversightAgent(OversightConfig(enabled=False))
        with patch.object(agent, "_reload_config"):
            await agent.start()

        assert daemon_health.snapshot(None)[daemon_health.OVERSIGHT]["state"] == "off"


class TestSettingsReload:
    """Saving a daemon's switch moves its record, whether or not the daemon is alive."""

    async def test_disabling_a_supervisor_that_never_started_clears_its_stall(self, tmp_path: Path) -> None:
        from sova.dashboard.services import daemon_registry

        daemon_health.register(tmp_path, daemon_health.SUPERVISOR, enabled=True, interval_s=120)
        daemon_health.start_failed(tmp_path, daemon_health.SUPERVISOR)
        off = ProjectConfig(supervisor=SupervisorConfig(enabled=False))
        with (
            patch("sova.dashboard.services.daemon_registry.load_config", return_value=off),
            patch.object(daemon_registry, "get_daemon", return_value=None),
        ):
            await daemon_registry.reload_daemon_config(tmp_path)

        assert daemon_health.snapshot(tmp_path)[daemon_health.SUPERVISOR]["state"] == "off"

    async def test_a_supervisor_enabled_at_runtime_that_cannot_start_is_stalled_at_once(self, tmp_path: Path) -> None:
        from sova.dashboard.services import daemon_registry

        daemon_health.register(tmp_path, daemon_health.SUPERVISOR, enabled=False, interval_s=120)
        on = ProjectConfig(supervisor=SupervisorConfig(enabled=True, poll_interval_seconds=120))
        with (
            patch("sova.dashboard.services.daemon_registry.load_config", return_value=on),
            patch.object(daemon_registry, "get_daemon", return_value=None),
            patch("sova.db.session.get_session_factory", AsyncMock(side_effect=RuntimeError("db down"))),
            pytest.raises(RuntimeError, match="db down"),
        ):
            await daemon_registry.reload_daemon_config(tmp_path)

        assert daemon_health.snapshot(tmp_path)[daemon_health.SUPERVISOR]["state"] == "stalled"

    async def test_a_registered_supervisor_that_is_not_running_is_started_again_when_enabled(
        self, tmp_path: Path
    ) -> None:
        """Reloading its config alone would start nothing. Turning it off first drops the dead one."""
        from sova.dashboard.services import daemon_registry
        from sova.supervisor.daemon import SupervisorDaemon

        async def save(enabled: bool) -> None:
            cfg = ProjectConfig(supervisor=SupervisorConfig(enabled=enabled))
            with patch("sova.dashboard.services.daemon_registry.load_config", return_value=cfg):
                await daemon_registry.reload_daemon_config(tmp_path)

        dead = MagicMock(running=False, stop=AsyncMock())
        previous = daemon_registry.get_registry()
        daemon_registry.set_daemon_registry({})
        try:
            with (
                patch("sova.db.session.get_session_factory", AsyncMock()),
                patch.object(SupervisorDaemon, "start") as start,
            ):
                daemon_registry.register_daemon(tmp_path, dead)
                await save(enabled=True)
                start.assert_called_once()
                assert daemon_registry.get_daemon(tmp_path) is not dead

                daemon_registry.register_daemon(tmp_path, dead)
                await save(enabled=False)
                assert daemon_registry.get_daemon(tmp_path) is None
                assert daemon_health.snapshot(tmp_path)[daemon_health.SUPERVISOR]["state"] == "off"
            dead.stop.assert_not_awaited()
        finally:
            daemon_registry.set_daemon_registry(previous)

    async def test_disabling_a_dead_oversight_agent_clears_its_stall(self) -> None:
        from sova.dashboard.services import daemon_registry, settings_service

        agent = MagicMock(enabled=False, running=False)
        daemon_health.register(None, daemon_health.OVERSIGHT, enabled=True, interval_s=3600)
        daemon_health.start_failed(None, daemon_health.OVERSIGHT)
        with patch.object(daemon_registry, "get_oversight_agent", return_value=agent):
            await settings_service.reload_oversight_config_with_cfg(ProjectConfig())

        assert daemon_health.snapshot(None)[daemon_health.OVERSIGHT]["state"] == "off"
        agent.start.assert_not_called()

    async def test_a_throttle_loop_whose_start_raises_is_stalled_at_once(self, tmp_path: Path) -> None:
        from sova.dashboard.services import daemon_registry

        cfg = ProjectConfig(coderabbit_quota=CodeRabbitQuotaConfig(enabled=True))
        try:
            with (
                patch.object(daemon_registry, "get_session", AsyncMock(side_effect=RuntimeError("db down"))),
                pytest.raises(RuntimeError, match="db down"),
            ):
                await daemon_registry.ensure_pr_throttle_loop(tmp_path, cfg)
            assert daemon_health.snapshot(tmp_path)[daemon_health.PR_THROTTLE]["state"] == "stalled"
        finally:
            daemon_registry.clear_registries()
