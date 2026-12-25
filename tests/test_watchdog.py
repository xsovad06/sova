"""Tests for sova.supervisor.watchdog: agent watchdog."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from structlog.testing import capture_logs

from sova.config.models import WatchdogConfig
from sova.db.models import Base, OutputLine
from sova.supervisor.watchdog import (
    AgentWatchdog,
    AnomalySignal,
    WatchdogAction,
    WatchdogFinding,
    _wait_spans,
)
from sova.utils.memory import KernelPressure

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_config(**overrides: object) -> WatchdogConfig:
    defaults = {
        "enabled": True,
        "check_interval_seconds": 10,
        "pipeline_adopt_timeout_minutes": 5,
        "no_output_warn_minutes": 15,
        "no_output_kill_minutes": 25,
        "step_warn_minutes": 45,
        "step_kill_minutes": 60,
        "cooldown_minutes": 10,
    }
    defaults.update(overrides)
    return WatchdogConfig(**defaults)


def _make_run(
    run_id: int = 1,
    status: str = "running",
    current_step: str | None = "develop",
    pid: int | None = 12345,
    started_at: datetime | None = None,
    issue_number: str | None = "42",
    role: str | None = "developer",
) -> MagicMock:
    run = MagicMock()
    run.id = run_id
    run.status = status
    run.role = role
    run.current_step = current_step
    run.pid = pid
    run.started_at = started_at or datetime.now(timezone.utc)
    run.issue_number = issue_number
    return run


def _make_watchdog(slug: str | None = None, **config_overrides: object) -> AgentWatchdog:
    cfg = _make_config(**config_overrides)
    return AgentWatchdog(config=cfg, project_dir=Path("/fake"), slug=slug)


# ---------------------------------------------------------------------------
# WatchdogConfig tests
# ---------------------------------------------------------------------------


class TestWatchdogConfig:
    def test_defaults(self) -> None:
        cfg = WatchdogConfig()
        assert cfg.enabled is False
        assert cfg.check_interval_seconds == 600
        assert cfg.pipeline_adopt_timeout_minutes == 5
        assert cfg.no_output_warn_minutes == 15
        assert cfg.no_output_kill_minutes == 25
        assert cfg.step_warn_minutes == 45
        assert cfg.step_kill_minutes == 60
        assert cfg.cooldown_minutes == 10

    def test_custom_values(self) -> None:
        cfg = WatchdogConfig(
            enabled=True,
            check_interval_seconds=300,
            no_output_kill_minutes=30,
        )
        assert cfg.enabled is True
        assert cfg.check_interval_seconds == 300
        assert cfg.no_output_kill_minutes == 30


# ---------------------------------------------------------------------------
# WatchdogFinding dataclass tests
# ---------------------------------------------------------------------------


class TestWatchdogFinding:
    def test_frozen(self) -> None:
        f = WatchdogFinding(
            run_id=1,
            issue_number="42",
            signal=AnomalySignal.NO_OUTPUT_WARN,
            action=WatchdogAction.WARN,
            detail="test",
            metadata={},
        )
        assert f.run_id == 1
        with pytest.raises(AttributeError):
            f.run_id = 2  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Anomaly detection tests
# ---------------------------------------------------------------------------


class TestDetectAnomalies:
    @patch("sova.supervisor.watchdog.is_process_alive", return_value=True)
    def test_pipeline_not_adopted_within_timeout(self, _mock_alive: MagicMock) -> None:
        wd = _make_watchdog()
        run = _make_run(
            current_step="agent",
            started_at=datetime.now(timezone.utc) - timedelta(minutes=2),
        )
        findings = wd._detect_anomalies(run, datetime.now(timezone.utc), {})
        assert len(findings) == 0

    @patch("sova.supervisor.watchdog.is_process_alive", return_value=True)
    def test_pipeline_not_adopted_past_timeout(self, _mock_alive: MagicMock) -> None:
        wd = _make_watchdog(pipeline_adopt_timeout_minutes=5)
        run = _make_run(
            current_step="agent",
            started_at=datetime.now(timezone.utc) - timedelta(minutes=10),
        )
        findings = wd._detect_anomalies(run, datetime.now(timezone.utc), {})
        assert len(findings) == 1
        assert findings[0].signal == AnomalySignal.PIPELINE_NOT_ADOPTED
        assert findings[0].action == WatchdogAction.KILL

    @pytest.mark.parametrize("role", ["command:address-pr", "command:/integrate-pr 1558"])
    @patch("sova.supervisor.watchdog.is_process_alive", return_value=True)
    def test_command_run_is_exempt_from_pipeline_adoption(self, _mock_alive: MagicMock, role: str) -> None:
        # A slash-command run never goes through WorkflowEngine, so the "agent"
        # sentinel is its normal state for the whole run, not a stuck pipeline.
        wd = _make_watchdog(pipeline_adopt_timeout_minutes=5)
        now = datetime.now(timezone.utc)
        run = _make_run(role=role, current_step="agent", started_at=now - timedelta(minutes=10))
        findings = wd._detect_anomalies(run, now, {run.id: now - timedelta(seconds=30)})
        assert findings == []

    @patch("sova.supervisor.watchdog.is_process_alive", return_value=True)
    def test_silent_command_run_still_hits_no_output_kill(self, _mock_alive: MagicMock) -> None:
        wd = _make_watchdog(no_output_warn_minutes=15, no_output_kill_minutes=25)
        now = datetime.now(timezone.utc)
        run = _make_run(role="command:address-pr", current_step="agent", started_at=now - timedelta(minutes=30))
        findings = wd._detect_anomalies(run, now, {})
        assert [f.signal for f in findings] == [AnomalySignal.NO_OUTPUT_KILL]

    @patch("sova.supervisor.watchdog.is_process_alive", return_value=True)
    def test_quiet_command_run_still_hits_no_output_warn(self, _mock_alive: MagicMock) -> None:
        wd = _make_watchdog(no_output_warn_minutes=15, no_output_kill_minutes=25)
        now = datetime.now(timezone.utc)
        run = _make_run(role="command:address-pr", current_step="agent", started_at=now - timedelta(minutes=60))
        findings = wd._detect_anomalies(run, now, {run.id: now - timedelta(minutes=20)})
        assert [f.signal for f in findings] == [AnomalySignal.NO_OUTPUT_WARN]

    @patch("sova.supervisor.watchdog.is_process_alive", return_value=False)
    def test_dead_command_run_still_flagged_as_zombie(self, _mock_alive: MagicMock) -> None:
        wd = _make_watchdog()
        now = datetime.now(timezone.utc)
        run = _make_run(role="command:address-pr", current_step="agent", started_at=now - timedelta(minutes=10))
        findings = wd._detect_anomalies(run, now, {})
        assert [f.signal for f in findings] == [AnomalySignal.ZOMBIE_PROCESS]

    @pytest.mark.parametrize("role", [None, "developer", "reviewer"])
    @patch("sova.supervisor.watchdog.is_process_alive", return_value=True)
    def test_non_command_run_still_killed_when_not_adopted(self, _mock_alive: MagicMock, role: str | None) -> None:
        wd = _make_watchdog(pipeline_adopt_timeout_minutes=5)
        now = datetime.now(timezone.utc)
        run = _make_run(role=role, current_step="agent", started_at=now - timedelta(minutes=10))
        findings = wd._detect_anomalies(run, now, {})
        assert [f.signal for f in findings] == [AnomalySignal.PIPELINE_NOT_ADOPTED]

    @patch("sova.supervisor.watchdog.is_process_alive", return_value=False)
    def test_zombie_process(self, _mock_alive: MagicMock) -> None:
        wd = _make_watchdog()
        run = _make_run(pid=99999)
        findings = wd._detect_anomalies(run, datetime.now(timezone.utc), {})
        assert len(findings) == 1
        assert findings[0].signal == AnomalySignal.ZOMBIE_PROCESS
        assert findings[0].action == WatchdogAction.KILL

    @patch("sova.supervisor.watchdog.is_process_alive", return_value=True)
    def test_no_output_warn(self, _mock_alive: MagicMock) -> None:
        wd = _make_watchdog(no_output_warn_minutes=15, no_output_kill_minutes=25)
        now = datetime.now(timezone.utc)
        run = _make_run(started_at=now - timedelta(minutes=20))
        # No output lines recorded (empty dict), so baseline is started_at
        findings = wd._detect_anomalies(run, now, {})
        no_output = [f for f in findings if f.signal == AnomalySignal.NO_OUTPUT_WARN]
        assert len(no_output) == 1
        assert no_output[0].action == WatchdogAction.WARN

    @pytest.mark.parametrize(
        "current_step", ["develop", "create_pr", "wait_for_external_reviews", "address_sonarcloud_findings"]
    )
    @patch("sova.supervisor.watchdog.is_process_alive", return_value=True)
    def test_no_output_kill(self, _mock_alive: MagicMock, current_step: str) -> None:
        """No step is exempt: one that waits by polling and falls silent is killed like any other."""
        wd = _make_watchdog(no_output_warn_minutes=15, no_output_kill_minutes=25)
        now = datetime.now(timezone.utc)
        run = _make_run(current_step=current_step, started_at=now - timedelta(minutes=30))
        findings = wd._detect_anomalies(run, now, {})
        no_output_kill = [f for f in findings if f.signal == AnomalySignal.NO_OUTPUT_KILL]
        assert len(no_output_kill) == 1
        assert no_output_kill[0].action == WatchdogAction.KILL

    @patch("sova.supervisor.watchdog.is_process_alive", return_value=True)
    def test_no_output_uses_last_output_time(self, _mock_alive: MagicMock) -> None:
        wd = _make_watchdog(no_output_warn_minutes=15, no_output_kill_minutes=25)
        now = datetime.now(timezone.utc)
        # Run started 60 minutes ago, but last output was 5 minutes ago
        run = _make_run(run_id=1, started_at=now - timedelta(minutes=60))
        last_output_times = {1: now - timedelta(minutes=5)}
        findings = wd._detect_anomalies(run, now, last_output_times)
        no_output = [f for f in findings if "no_output" in f.signal.value]
        assert len(no_output) == 0

    @patch("sova.supervisor.watchdog.is_process_alive", return_value=True)
    def test_step_timeout_warn(self, _mock_alive: MagicMock) -> None:
        wd = _make_watchdog(step_warn_minutes=45)
        now = datetime.now(timezone.utc)
        run = _make_run(
            current_step="develop",
            started_at=now - timedelta(minutes=50),
        )
        # Pre-populate step tracking to simulate the step running for 50 minutes
        wd._step_started_at[(run.id, "develop")] = time.monotonic() - (50 * 60)
        findings = wd._detect_anomalies(run, now, {run.id: now - timedelta(minutes=1)})
        step_warn = [f for f in findings if f.signal == AnomalySignal.STEP_TIMEOUT_WARN]
        assert len(step_warn) == 1
        assert step_warn[0].action == WatchdogAction.WARN

    @patch("sova.supervisor.watchdog.is_process_alive", return_value=True)
    def test_step_timeout_kill(self, _mock_alive: MagicMock) -> None:
        wd = _make_watchdog(step_warn_minutes=45, step_kill_minutes=60)
        now = datetime.now(timezone.utc)
        run = _make_run(
            current_step="monitor_ci",
            started_at=now - timedelta(minutes=70),
        )
        wd._step_started_at[(run.id, "monitor_ci")] = time.monotonic() - (70 * 60)
        findings = wd._detect_anomalies(run, now, {run.id: now - timedelta(minutes=1)})
        step_kill = [f for f in findings if f.signal == AnomalySignal.STEP_TIMEOUT_KILL]
        assert len(step_kill) == 1
        assert step_kill[0].action == WatchdogAction.KILL

    @patch("sova.supervisor.watchdog.is_process_alive", return_value=True)
    def test_waiting_for_the_check_turn_is_not_time_stuck_on_the_step(self, _mock_alive: MagicMock) -> None:
        """Only the wait is left out: the time the step ran before it still counts."""
        wd = _make_watchdog(step_warn_minutes=45, step_kill_minutes=60)
        now = datetime.now(timezone.utc)
        run = _make_run(current_step="develop", started_at=now - timedelta(minutes=200))
        output = {run.id: now - timedelta(minutes=1)}

        def signals(*waits: tuple[int, int]) -> list[AnomalySignal]:
            """The findings for a step first seen 100 minutes ago; each wait is (began, ended) in minutes ago."""
            wd._step_started_at[(run.id, "develop")] = time.monotonic() - (100 * 60)
            spans = [(now - timedelta(minutes=began), now - timedelta(minutes=ended)) for began, ended in waits]
            return [f.signal for f in wd._detect_anomalies(run, now, output, {run.id: spans})]

        assert signals((70, 10)) == []  # 30 minutes before the wait and 10 after it
        assert signals((70, 20)) == [AnomalySignal.STEP_TIMEOUT_WARN]
        assert signals((70, 35)) == [AnomalySignal.STEP_TIMEOUT_KILL]
        assert signals((90, 60), (50, 20)) == []  # two waits in one step
        assert signals((190, 95)) == [AnomalySignal.STEP_TIMEOUT_KILL]  # an earlier step's wait, bar 5 minutes

    @pytest.mark.parametrize(
        ("lines", "expected"),
        [
            pytest.param([(90, "waiting for its turn, 0s so far. x")], [(90, 0)], id="open"),
            pytest.param([(900, "waiting for its turn, 60s so far. x")], [(960, 900)], id="never closed, long ago"),
            pytest.param(
                [(130, "waiting for its turn, 0s so far. x"), (70, "waiting for its turn, 60s so far. x")],
                [(130, 0)],
                id="open, reported twice",
            ),
            pytest.param(
                [(130, "waiting for its turn, 0s so far. x"), (40, "turn taken after waiting 90s")],
                [(130, 40)],
                id="turn taken",
            ),
            pytest.param([(40, "not started after waiting 90s. x")], [(130, 40)], id="gave up"),
            pytest.param([(40, "the agent's own check waited 50s for its turn")], [(90, 40)], id="the agent's wait"),
            pytest.param(
                [(500, "waiting for its turn, 0s so far. x"), (90, "waiting for its turn, 0s so far. x")],
                [(500, 500), (90, 0)],
                id="a wait cut short, then another",
            ),
            pytest.param(
                [(900, "waiting for its turn, 600s so far. x"), (40, "the agent's own check waited 50s for its turn")],
                [(1500, 900), (90, 40)],
                id="a wait cut short, then the agent's",
            ),
            pytest.param(
                [(900, "waiting for its turn, 10s so far. x"), (40, "the agent's own check waited 50s for its turn")],
                [(910, 900), (90, 40)],
                id="a wait cut short, then a longer one of the agent",
            ),
            pytest.param(
                [(900, "waiting for its turn, 600s so far. x"), (40, "not started after waiting 5s. x")],
                [(1500, 900), (45, 40)],
                id="a wait cut short, then a shorter one that ended",
            ),
            pytest.param(
                [(130, "waiting for its turn, 0s so far. x"), (40, "no turn after waiting 90s")],
                [(130, 40)],
                id="the lock failed while waiting",
            ),
            pytest.param([(40, "running without the machine-wide turn, x")], [], id="no wait"),
            pytest.param([(90, "the agent's own check is waiting, 0s so far")], [(90, 0)], id="the agent's wait, open"),
            pytest.param(
                [
                    (130, "the agent's own check is waiting, 0s so far"),
                    (70, "the agent's own check is waiting, 60s so far"),
                    (40, "the agent's own check waited 90s for its turn"),
                ],
                [(130, 40)],
                id="the agent's wait, reported and ended",
            ),
        ],
    )
    def test_the_waits_are_read_from_the_output(
        self, lines: list[tuple[int, str]], expected: list[tuple[int, int]]
    ) -> None:
        now = datetime.now(timezone.utc)
        spans = _wait_spans([(f"Full check: {text}", now - timedelta(seconds=ago)) for ago, text in lines], now)
        assert spans == [(now - timedelta(seconds=a), now - timedelta(seconds=b)) for a, b in expected]

    @patch("sova.supervisor.watchdog.is_process_alive", return_value=True)
    def test_no_anomalies_healthy_run(self, _mock_alive: MagicMock) -> None:
        wd = _make_watchdog()
        now = datetime.now(timezone.utc)
        run = _make_run(
            current_step="develop",
            started_at=now - timedelta(minutes=2),
        )
        last_output_times = {run.id: now - timedelta(seconds=30)}
        findings = wd._detect_anomalies(run, now, last_output_times)
        assert len(findings) == 0


# ---------------------------------------------------------------------------
# Cooldown tests
# ---------------------------------------------------------------------------


class TestCooldowns:
    def test_cooldown_prevents_duplicate_alerts(self) -> None:
        wd = _make_watchdog(cooldown_minutes=10)
        finding = WatchdogFinding(
            run_id=1,
            issue_number="42",
            signal=AnomalySignal.NO_OUTPUT_WARN,
            action=WatchdogAction.WARN,
            detail="test",
            metadata={},
        )
        assert not wd._is_on_cooldown(finding)
        wd._record_cooldown(finding)
        assert wd._is_on_cooldown(finding)

    def test_different_signals_independent(self) -> None:
        wd = _make_watchdog(cooldown_minutes=10)
        warn = WatchdogFinding(
            run_id=1,
            issue_number="42",
            signal=AnomalySignal.NO_OUTPUT_WARN,
            action=WatchdogAction.WARN,
            detail="test",
            metadata={},
        )
        kill = WatchdogFinding(
            run_id=1,
            issue_number="42",
            signal=AnomalySignal.NO_OUTPUT_KILL,
            action=WatchdogAction.KILL,
            detail="test",
            metadata={},
        )
        wd._record_cooldown(warn)
        assert wd._is_on_cooldown(warn)
        assert not wd._is_on_cooldown(kill)

    def test_prune_removes_inactive_runs(self) -> None:
        wd = _make_watchdog()
        wd._cooldowns = {
            (1, "no_output_warn"): time.monotonic(),
            (2, "zombie_process"): time.monotonic(),
        }
        wd._prune_cooldowns({1})  # run 2 no longer active
        assert (1, "no_output_warn") in wd._cooldowns
        assert (2, "zombie_process") not in wd._cooldowns


# ---------------------------------------------------------------------------
# Execute finding tests
# ---------------------------------------------------------------------------


class TestExecuteFinding:
    @patch("sova.supervisor.watchdog.emit_safe")
    async def test_warn_only_emits_feed_event(self, mock_emit: MagicMock) -> None:
        wd = _make_watchdog()
        finding = WatchdogFinding(
            run_id=1,
            issue_number="42",
            signal=AnomalySignal.NO_OUTPUT_WARN,
            action=WatchdogAction.WARN,
            detail="slow run",
            metadata={"minutes_silent": 16.0},
        )
        await wd._execute_finding(finding)
        mock_emit.assert_called_once()
        call_kwargs = mock_emit.call_args
        assert "watchdog" in call_kwargs.kwargs["category"]
        # A background task has no project context, so the event must name the project whose history keeps it.
        assert call_kwargs.kwargs["project_dir"] == wd._project_dir

    @patch("sova.supervisor.watchdog.emit_safe")
    @patch("sova.supervisor.watchdog.get_session")
    async def test_kill_re_queries_status(self, mock_get_session: AsyncMock, _mock_emit: MagicMock) -> None:
        wd = _make_watchdog()
        finding = WatchdogFinding(
            run_id=1,
            issue_number="42",
            signal=AnomalySignal.PIPELINE_NOT_ADOPTED,
            action=WatchdogAction.KILL,
            detail="pipeline bypass",
            metadata={},
        )

        # Simulate run already terminal when re-queried
        mock_session = AsyncMock()
        mock_result = MagicMock()
        mock_result.first.return_value = ("done",)
        mock_session.execute = AsyncMock(return_value=mock_result)
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=None)
        mock_get_session.return_value = mock_session

        with patch("sova.runs.lifecycle.stop_agent", new_callable=AsyncMock) as mock_stop:
            await wd._execute_finding(finding)
            mock_stop.assert_not_called()  # should skip because status is terminal

    # None is a single-project server's default pool; a hub watchdog names its project's pool, since a
    # background task has no request context to find it from.
    @pytest.mark.parametrize("slug", [None, "proj-a"])
    @patch("sova.supervisor.watchdog.emit_safe")
    @patch("sova.supervisor.watchdog.get_session")
    async def test_kill_calls_stop_agent(
        self, mock_get_session: AsyncMock, _mock_emit: MagicMock, slug: str | None
    ) -> None:
        wd = _make_watchdog(slug=slug)
        finding = WatchdogFinding(
            run_id=1,
            issue_number="42",
            signal=AnomalySignal.PIPELINE_NOT_ADOPTED,
            action=WatchdogAction.KILL,
            detail="pipeline bypass",
            metadata={},
        )

        mock_session = AsyncMock()
        mock_result = MagicMock()
        mock_result.first.return_value = ("running",)
        mock_session.execute = AsyncMock(return_value=mock_result)
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=None)
        mock_get_session.return_value = mock_session

        with patch("sova.runs.lifecycle.stop_agent", new_callable=AsyncMock) as mock_stop:
            await wd._execute_finding(finding)
            mock_stop.assert_called_once_with(slug, run_id=1, cause="pipeline_not_adopted", requester="watchdog")
        # The status re-query is scoped to the watchdog's own project directory in both modes (the single-project
        # server's directory when slug is None), never to whatever the ambient default resolves to.
        assert mock_get_session.call_args_list
        assert all(call.kwargs == {"project_dir": wd._project_dir} for call in mock_get_session.call_args_list)


# ---------------------------------------------------------------------------
# Scan once integration tests
# ---------------------------------------------------------------------------


class TestScanOnce:
    @patch("sova.supervisor.watchdog.get_session")
    async def test_scan_no_active_runs(self, mock_get_session: AsyncMock) -> None:
        wd = _make_watchdog()

        mock_session = AsyncMock()
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = []
        mock_session.execute = AsyncMock(return_value=mock_result)
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=None)
        mock_get_session.return_value = mock_session

        # Memory pressure is reported to projects with an agent running only: an idle one learns of it from the
        # banner and from the refused start.
        with patch("sova.utils.memory.read_kernel_pressure", return_value=KernelPressure.CRITICAL):
            findings = await wd._scan_once()
        assert findings == []

    @patch("sova.supervisor.watchdog.emit_safe")
    @patch("sova.supervisor.watchdog.is_process_alive", return_value=True)
    @patch("sova.supervisor.watchdog.get_session")
    async def test_scan_detects_no_output_warn(
        self, mock_get_session: AsyncMock, _mock_alive: MagicMock, _mock_emit: MagicMock
    ) -> None:
        wd = _make_watchdog(no_output_warn_minutes=15, no_output_kill_minutes=25)
        now = datetime.now(timezone.utc)
        run = _make_run(
            run_id=1,
            started_at=now - timedelta(minutes=20),
            pid=12345,
        )

        # First call returns active runs, second returns output times
        mock_session = AsyncMock()
        call_count = 0

        async def _mock_execute(_stmt: object) -> MagicMock:
            nonlocal call_count
            call_count += 1
            result = MagicMock()
            if call_count == 1:
                result.scalars.return_value.all.return_value = [run]
            else:
                result.all.return_value = []  # no output lines
            return result

        mock_session.execute = _mock_execute
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=None)
        mock_get_session.return_value = mock_session

        findings = await wd._scan_once()
        assert len(findings) == 1
        assert findings[0].signal == AnomalySignal.NO_OUTPUT_WARN

    @patch("sova.supervisor.watchdog.emit_safe")
    @patch("sova.supervisor.watchdog.is_process_alive", return_value=True)
    @patch("sova.supervisor.watchdog.get_session")
    async def test_hub_watchdog_tick_reads_and_stops_in_its_own_project(
        self, mock_get_session: AsyncMock, _mock_alive: MagicMock, _mock_emit: MagicMock
    ) -> None:
        """A hub watchdog has no request context: every session it opens names its project_dir, and the memory
        guard's newest run is stopped in that project's agent pool, never the default or start-directory one."""
        from sova.config.models import MemoryGuardConfig

        project_dir = Path("/projects/proj-a")
        wd = AgentWatchdog(
            config=_make_config(),
            project_dir=project_dir,
            memory_guard=MemoryGuardConfig(enabled=True, block_threshold_gb=1.5, runtime_action="stop_newest"),
            slug="proj-a",
        )
        now = datetime.now(timezone.utc)
        older = _make_run(run_id=1, started_at=now - timedelta(minutes=2))
        newer = _make_run(run_id=2, started_at=now - timedelta(minutes=1))

        statuses_requeried: list[str] = []

        async def _execute(stmt: object) -> MagicMock:
            # One distinct answer per query: the run scan, the output-timestamp scan, the status re-query.
            sql = str(stmt)
            result = MagicMock()
            if "max(" in sql.lower():
                result.all.return_value = [(1, now), (2, now)]  # recent output keeps the no-output checks quiet
            elif sql.lstrip().upper().startswith("SELECT TASK_RUNS.STATUS"):
                statuses_requeried.append(sql)
                result.first.return_value = ("running",)
            else:
                result.scalars.return_value.all.return_value = [older, newer]
            return result

        mock_session = AsyncMock()
        mock_session.execute = _execute
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=None)
        mock_get_session.return_value = mock_session

        with (
            patch("psutil.virtual_memory", return_value=_mock_virtual_memory(0.5)),
            patch("sova.runs.lifecycle.stop_agent", new_callable=AsyncMock) as mock_stop,
        ):
            findings = await wd._scan_once()

        assert [f.signal for f in findings] == [AnomalySignal.MEMORY_PRESSURE]
        # Every session the scan and the kill's status re-query open names this project's database.
        assert mock_get_session.call_count >= 1
        assert len(statuses_requeried) == 1
        assert all(call.kwargs == {"project_dir": project_dir} for call in mock_get_session.call_args_list)
        mock_stop.assert_awaited_once_with("proj-a", run_id=2, cause="memory_pressure", requester="watchdog")


# ---------------------------------------------------------------------------
# Start / stop lifecycle
# ---------------------------------------------------------------------------


class TestLifecycle:
    async def test_start_creates_task(self) -> None:
        wd = _make_watchdog()
        task = wd.start()
        assert isinstance(task, asyncio.Task)
        assert wd._task is task
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    async def test_stop_cancels_task(self) -> None:
        wd = _make_watchdog()
        wd.start()
        await wd.stop()
        assert wd._task is None


# ---------------------------------------------------------------------------
# Config triple-registration test
# ---------------------------------------------------------------------------


class TestRunLoop:
    async def test_run_loop_initial_scan_error_is_caught(self) -> None:
        """Verify scan errors during initial startup scan are caught, not propagated."""
        wd = _make_watchdog(check_interval_seconds=3600)
        with capture_logs() as logs, patch.object(wd, "_scan_once", side_effect=RuntimeError("db error")) as scan:
            task = wd.start()
            # Give the loop time to run the initial scan and hit the error
            await asyncio.sleep(0.05)
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

        scan.assert_awaited_once()
        assert [e["event"] for e in logs if e["log_level"] == "warning"] == ["watchdog.scan_error"]

    async def test_run_loop_cancellation_propagates(self) -> None:
        """CancelledError in the loop must propagate (not swallowed)."""
        wd = _make_watchdog(check_interval_seconds=3600)
        task = wd.start()
        await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    async def test_run_loop_runs_initial_scan_before_sleep(self) -> None:
        """Verify that _scan_once is called immediately, before the first sleep."""
        wd = _make_watchdog(check_interval_seconds=3600)
        scan_called = asyncio.Event()
        original_scan = wd._scan_once

        async def _track_scan() -> list[WatchdogFinding]:
            scan_called.set()
            return await original_scan()

        with (
            patch.object(wd, "_scan_once", side_effect=_track_scan),
            patch("sova.supervisor.watchdog.get_session") as mock_get_session,
        ):
            mock_session = AsyncMock()
            mock_result = MagicMock()
            mock_result.scalars.return_value.all.return_value = []
            mock_session.execute = AsyncMock(return_value=mock_result)
            mock_session.__aenter__ = AsyncMock(return_value=mock_session)
            mock_session.__aexit__ = AsyncMock(return_value=None)
            mock_get_session.return_value = mock_session

            task = wd.start()
            # Should fire within milliseconds, not after check_interval_seconds
            await asyncio.wait_for(scan_called.wait(), timeout=1.0)
            assert scan_called.is_set()
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task


class TestStopMethod:
    async def test_stop_when_no_task(self) -> None:
        """Calling stop() when no task is running should be a no-op."""
        wd = _make_watchdog()
        await wd.stop()  # should not raise
        assert wd._task is None

    async def test_stop_suppresses_cancelled_error(self) -> None:
        """stop() must suppress CancelledError from the awaited task."""
        wd = _make_watchdog(check_interval_seconds=3600)
        wd.start()
        assert wd._task is not None
        await wd.stop()
        assert wd._task is None


class TestKillAgentEdgeCases:
    @patch("sova.supervisor.watchdog.emit_safe")
    @patch("sova.supervisor.watchdog.get_session")
    async def test_kill_agent_run_not_found(self, mock_get_session: AsyncMock, _mock_emit: MagicMock) -> None:
        """If the run is gone when re-queried, kill should be a no-op."""
        wd = _make_watchdog()
        finding = WatchdogFinding(
            run_id=999,
            issue_number="42",
            signal=AnomalySignal.PIPELINE_NOT_ADOPTED,
            action=WatchdogAction.KILL,
            detail="test",
            metadata={},
        )

        mock_session = AsyncMock()
        mock_result = MagicMock()
        mock_result.first.return_value = None  # run not found
        mock_session.execute = AsyncMock(return_value=mock_result)
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=None)
        mock_get_session.return_value = mock_session

        with patch("sova.runs.lifecycle.stop_agent", new_callable=AsyncMock) as mock_stop:
            await wd._execute_finding(finding)
            mock_stop.assert_not_called()

    @patch("sova.supervisor.watchdog.emit_safe")
    @patch("sova.supervisor.watchdog.get_session")
    async def test_kill_agent_stop_raises(self, mock_get_session: AsyncMock, _mock_emit: MagicMock) -> None:
        """If stop_agent raises, the error is logged but not propagated."""
        wd = _make_watchdog()
        finding = WatchdogFinding(
            run_id=1,
            issue_number="42",
            signal=AnomalySignal.NO_OUTPUT_KILL,
            action=WatchdogAction.KILL,
            detail="test",
            metadata={},
        )

        mock_session = AsyncMock()
        mock_result = MagicMock()
        mock_result.first.return_value = ("running",)
        mock_session.execute = AsyncMock(return_value=mock_result)
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=None)
        mock_get_session.return_value = mock_session

        with (
            capture_logs() as logs,
            patch(
                "sova.runs.lifecycle.stop_agent",
                new_callable=AsyncMock,
                side_effect=RuntimeError("stop failed"),
            ) as mock_stop,
        ):
            await wd._execute_finding(finding)

        mock_stop.assert_awaited_once()
        failed = [e for e in logs if e["event"] == "watchdog.kill_failed"]
        assert [e["log_level"] for e in failed] == ["warning"]
        assert failed[0]["run_id"] == 1


class TestConfigValidation:
    def test_kill_must_exceed_warn(self) -> None:
        """no_output_kill_minutes must be greater than no_output_warn_minutes."""
        with pytest.raises(ValueError, match="no_output_kill_minutes"):
            WatchdogConfig(no_output_warn_minutes=20, no_output_kill_minutes=20)

    def test_kill_less_than_warn_rejected(self) -> None:
        with pytest.raises(ValueError, match="no_output_kill_minutes"):
            WatchdogConfig(no_output_warn_minutes=30, no_output_kill_minutes=15)

    def test_valid_thresholds_accepted(self) -> None:
        cfg = WatchdogConfig(no_output_warn_minutes=10, no_output_kill_minutes=20)
        assert cfg.no_output_warn_minutes == 10
        assert cfg.no_output_kill_minutes == 20

    def test_step_kill_must_exceed_step_warn(self) -> None:
        with pytest.raises(ValueError, match="step_kill_minutes"):
            WatchdogConfig(step_warn_minutes=60, step_kill_minutes=60)

    def test_step_kill_less_than_warn_rejected(self) -> None:
        with pytest.raises(ValueError, match="step_kill_minutes"):
            WatchdogConfig(step_warn_minutes=60, step_kill_minutes=30)


class TestConfigRegistration:
    def test_watchdog_in_project_config(self) -> None:
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        assert cfg.watchdog.enabled is False

    def test_watchdog_in_nested_sections(self) -> None:
        from sova.config.loader import _NESTED_SECTIONS

        assert "watchdog" in _NESTED_SECTIONS

    def test_watchdog_in_settings_meta(self) -> None:
        from sova.config.settings_meta import GROUP_ORDER, GROUPS, META_BY_KEY

        assert "agent_health" in GROUPS
        assert "agent_health" in GROUP_ORDER
        assert "watchdog.enabled" in META_BY_KEY

    def test_all_config_fields_have_meta(self) -> None:
        from sova.config.settings_meta import META_BY_KEY

        expected_keys = [
            "watchdog.enabled",
            "watchdog.check_interval_seconds",
            "watchdog.pipeline_adopt_timeout_minutes",
            "watchdog.no_output_warn_minutes",
            "watchdog.no_output_kill_minutes",
            "watchdog.step_warn_minutes",
            "watchdog.step_kill_minutes",
            "watchdog.cooldown_minutes",
        ]
        for key in expected_keys:
            assert key in META_BY_KEY, f"Missing settings meta for {key}"

    def test_memory_guard_runtime_action_in_settings_meta(self) -> None:
        from sova.config.settings_meta import META_BY_KEY

        assert "memory_guard.runtime_action" in META_BY_KEY


# ---------------------------------------------------------------------------
# Runtime memory pressure check (issue #978)
# ---------------------------------------------------------------------------


def _make_watchdog_with_memory_guard(**overrides: object) -> AgentWatchdog:
    from sova.config.models import MemoryGuardConfig

    defaults = {"enabled": True, "warn_threshold_gb": 3.0, "block_threshold_gb": 1.5, "runtime_action": "warn"}
    defaults.update(overrides)
    return AgentWatchdog(config=_make_config(), project_dir=Path("/fake"), memory_guard=MemoryGuardConfig(**defaults))


def _mock_virtual_memory(available_gb: float) -> MagicMock:
    mem = MagicMock()
    mem.available = available_gb * (1024**3)
    return mem


@contextlib.contextmanager
def _memory(available_gb: float | None, kernel: KernelPressure) -> Iterator[None]:
    """The machine's reading for the block; None makes the available-memory read fail."""
    source = (
        {"side_effect": OSError("unreadable")}
        if available_gb is None
        else {"return_value": _mock_virtual_memory(available_gb)}
    )
    with (
        patch("psutil.virtual_memory", **source),
        patch("sova.utils.memory.read_kernel_pressure", return_value=kernel),
    ):
        yield


class TestMemoryPressureCheck:
    def test_returns_none_when_above_block_threshold(self) -> None:
        wd = _make_watchdog_with_memory_guard(block_threshold_gb=1.5)
        with patch("psutil.virtual_memory", return_value=_mock_virtual_memory(4.0)):
            assert wd._check_memory_pressure([]) is None

    def test_returns_none_when_disabled(self) -> None:
        wd = _make_watchdog_with_memory_guard(enabled=False, block_threshold_gb=1.5)
        with patch("psutil.virtual_memory", return_value=_mock_virtual_memory(0.1)):
            assert wd._check_memory_pressure([]) is None

    def test_warn_action_produces_warn_finding_with_sentinel_run_id(self) -> None:
        wd = _make_watchdog_with_memory_guard(block_threshold_gb=1.5, runtime_action="warn")
        with patch("psutil.virtual_memory", return_value=_mock_virtual_memory(0.5)):
            finding = wd._check_memory_pressure([_make_run(run_id=7)])

        assert finding is not None
        assert finding.run_id == 0
        assert finding.action == WatchdogAction.WARN
        assert finding.signal == AnomalySignal.MEMORY_PRESSURE

    def test_stop_newest_targets_most_recently_started_run(self) -> None:
        wd = _make_watchdog_with_memory_guard(block_threshold_gb=1.5, runtime_action="stop_newest")
        older = _make_run(run_id=1, started_at=datetime.now(timezone.utc) - timedelta(minutes=10))
        newer = _make_run(run_id=2, started_at=datetime.now(timezone.utc))
        with patch("psutil.virtual_memory", return_value=_mock_virtual_memory(0.5)):
            finding = wd._check_memory_pressure([older, newer])

        assert finding is not None
        assert finding.run_id == 2
        assert finding.action == WatchdogAction.KILL
        assert finding.signal == AnomalySignal.MEMORY_PRESSURE

    def test_stop_newest_with_no_active_runs_falls_back_to_warn(self) -> None:
        wd = _make_watchdog_with_memory_guard(block_threshold_gb=1.5, runtime_action="stop_newest")
        with patch("psutil.virtual_memory", return_value=_mock_virtual_memory(0.5)):
            finding = wd._check_memory_pressure([])

        assert finding is not None
        assert finding.run_id == 0
        assert finding.action == WatchdogAction.WARN

    def test_fails_open_on_psutil_error(self) -> None:
        wd = _make_watchdog_with_memory_guard(block_threshold_gb=1.5)
        with patch("psutil.virtual_memory", side_effect=RuntimeError("boom")):
            assert wd._check_memory_pressure([]) is None

    def test_kill_finding_labels_cause_memory_pressure(self) -> None:
        """The stop_agent() cause must be the constant 'memory_pressure' label."""
        wd = _make_watchdog_with_memory_guard(block_threshold_gb=1.5, runtime_action="stop_newest")
        with patch("psutil.virtual_memory", return_value=_mock_virtual_memory(0.5)):
            finding = wd._check_memory_pressure([_make_run(run_id=9)])

        assert finding.signal.value == "memory_pressure"

    @pytest.mark.parametrize("available", [8.0, None])
    def test_critical_system_pressure_warns_and_stops_nothing(self, available: float | None) -> None:
        """The kernel level alone never stops a run, not even with stop_newest (issue #1750)."""
        wd = _make_watchdog_with_memory_guard(block_threshold_gb=1.5, runtime_action="stop_newest")
        with _memory(available, KernelPressure.CRITICAL):
            finding = wd._check_memory_pressure([_make_run(run_id=9)])

        assert finding is not None
        assert (finding.run_id, finding.action) == (0, WatchdogAction.WARN)
        assert "operating system reports critical memory pressure" in finding.detail
        assert finding.metadata["reason"] == "system_pressure"

    def test_a_kernel_warning_is_no_finding(self) -> None:
        wd = _make_watchdog_with_memory_guard()
        with _memory(8.0, KernelPressure.WARNING):
            assert wd._check_memory_pressure([_make_run(run_id=9)]) is None

    async def test_a_reported_system_pressure_does_not_hold_back_a_later_stop(self) -> None:
        """The event repeats only after the cooldown, yet memory falling below the threshold still stops a run."""
        wd = _make_watchdog_with_memory_guard(block_threshold_gb=1.5, runtime_action="stop_newest")
        run = _make_run(run_id=9)
        session = AsyncMock()
        session.__aenter__.return_value = session
        scanned: list[list[tuple[int, WatchdogAction]]] = []
        with (
            patch("sova.supervisor.watchdog.get_session", AsyncMock(return_value=session)),
            patch.object(wd, "_get_active_runs", AsyncMock(return_value=[run])),
            patch.object(wd, "_get_last_output_times", AsyncMock(return_value={})),
            patch.object(wd, "_get_waits", AsyncMock(return_value={})),
            patch.object(wd, "_detect_anomalies", return_value=[]),
            patch.object(wd, "_kill_agent", AsyncMock()) as kill,
            patch("sova.supervisor.watchdog.emit_safe") as emit,
        ):
            for available in (8.0, 8.0, 0.5):
                with _memory(available, KernelPressure.CRITICAL):
                    scanned.append([(f.run_id, f.action) for f in await wd._scan_once()])

        assert scanned == [[(0, WatchdogAction.WARN)], [], [(9, WatchdogAction.KILL)]]
        assert kill.await_count == 1
        events = [call.kwargs["metadata"] for call in emit.call_args_list]
        assert [(e["signal"], e["action"], e["reason"]) for e in events] == [
            ("memory_pressure", "warn", "system_pressure"),
            ("memory_pressure", "kill", "both"),
        ]


class TestPruneCooldownsSentinel:
    def test_memory_pressure_sentinel_survives_prune(self) -> None:
        wd = _make_watchdog()
        wd._cooldowns = {(0, "memory_pressure"): time.monotonic(), (1, "no_output_warn"): time.monotonic()}
        wd._prune_cooldowns(set())  # no active runs at all
        assert (0, "memory_pressure") in wd._cooldowns
        assert (1, "no_output_warn") not in wd._cooldowns


class TestReloadConfigMemoryGuard:
    def test_reload_config_updates_memory_guard_when_given(self) -> None:
        from sova.config.models import MemoryGuardConfig

        wd = _make_watchdog_with_memory_guard(runtime_action="warn")
        wd.reload_config(_make_config(), MemoryGuardConfig(runtime_action="stop_newest"))
        assert wd._memory_guard.runtime_action == "stop_newest"

    def test_reload_config_preserves_memory_guard_when_omitted(self) -> None:
        wd = _make_watchdog_with_memory_guard(runtime_action="stop_newest")
        wd.reload_config(_make_config())
        assert wd._memory_guard.runtime_action == "stop_newest"


async def test_an_output_row_without_a_timestamp_is_skipped() -> None:
    """Legacy rows keep a NULL created_at, which must not end the whole scan."""
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    text = "Full check: turn taken after waiting 90s"
    async with AsyncSession(engine) as session:
        session.add(OutputLine(task_run_id=1, line_number=1, text=text))
        await session.commit()
        await session.execute(update(OutputLine).values(created_at=None))
        waits = await _make_watchdog()._get_waits(session, [1], datetime.now(timezone.utc))
    await engine.dispose()
    assert waits == {}
