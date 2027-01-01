"""Tests for sova.supervisor.watchdog: agent watchdog."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from structlog.testing import capture_logs

from sova.config.legacy_toml import _NESTED_SECTIONS
from sova.config.models import MemoryGuardConfig, WatchdogConfig
from sova.config.settings_meta import GROUP_ORDER, GROUPS, META_BY_KEY
from sova.core.step_limit import STEP_LIMIT_KEY, StepLimit
from sova.db.models import OutputLine, TaskRun
from sova.db.session import get_session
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
    run.assessment_json = None
    return run


def _make_watchdog(slug: str | None = None, **config_overrides: object) -> AgentWatchdog:
    cfg = _make_config(**config_overrides)
    return AgentWatchdog(config=cfg, project_dir=Path("/fake"), slug=slug)


# ---------------------------------------------------------------------------
# WatchdogConfig tests
# ---------------------------------------------------------------------------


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

    @pytest.mark.parametrize(
        ("role", "expected"),
        [
            ("developer", [AnomalySignal.PIPELINE_NOT_ADOPTED]),
            ("researcher", [AnomalySignal.PIPELINE_NOT_ADOPTED]),
            pytest.param(None, [AnomalySignal.PIPELINE_NOT_ADOPTED], id="no role counts as developer"),
            pytest.param("", [AnomalySignal.PIPELINE_NOT_ADOPTED], id="empty role counts as developer"),
            ("reviewer", []),
            ("planner", []),
            ("triage", []),
            ("command:address-pr", []),
            pytest.param("auditor", [], id="unknown role"),
        ],
    )
    @patch("sova.supervisor.watchdog.is_process_alive", return_value=True)
    def test_only_a_pipeline_role_is_killed_when_not_adopted(
        self, _mock_alive: MagicMock, role: str | None, expected: list[AnomalySignal]
    ) -> None:
        wd = _make_watchdog(pipeline_adopt_timeout_minutes=5)
        now = datetime.now(timezone.utc)
        run = _make_run(role=role, current_step="agent", started_at=now - timedelta(minutes=10))
        findings = wd._detect_anomalies(run, now, {})
        assert [f.signal for f in findings] == expected

    @patch("sova.supervisor.watchdog.is_process_alive", return_value=False)
    def test_zombie_process(self, _mock_alive: MagicMock) -> None:
        wd = _make_watchdog()
        run = _make_run(pid=99999)
        findings = wd._detect_anomalies(run, datetime.now(timezone.utc), {})
        assert len(findings) == 1
        assert findings[0].signal == AnomalySignal.ZOMBIE_PROCESS
        assert findings[0].action == WatchdogAction.KILL

    @patch("sova.supervisor.watchdog.is_process_alive", return_value=True)
    def test_waiting_for_the_check_turn_is_not_time_stuck_on_the_step(self, _mock_alive: MagicMock) -> None:
        """Only the wait is left out: the time the step ran before it still counts."""
        wd = _make_watchdog(step_warn_minutes=45, step_kill_minutes=60)
        now = datetime.now(timezone.utc)
        run = _make_run(current_step="develop", started_at=now - timedelta(minutes=200))
        output = {run.id: now - timedelta(minutes=1)}

        def signals(*waits: tuple[int, int]) -> list[AnomalySignal]:
            """The findings for a step first seen 100 minutes ago; each wait is (began, ended) in minutes ago."""
            wd._step_started_at[(run.id, "develop", None)] = time.monotonic() - (100 * 60)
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


# ---------------------------------------------------------------------------
# The step's own limit
# ---------------------------------------------------------------------------


class _WatchedRun:
    """One developer run on develop, looked at in chosen minutes; its output is always fresh."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *, limit_minutes: int | None) -> None:
        self._minute = 0
        self._began = datetime.now(timezone.utc)
        self.found: list[WatchdogFinding] = []
        self.watchdog = _make_watchdog()
        self.run = _make_run(started_at=self._began)
        if limit_minutes is not None:
            self.attempt(1, limit_minutes=limit_minutes)
        clock = SimpleNamespace(monotonic=lambda: self._minute * 60.0)
        monkeypatch.setattr("sova.supervisor.watchdog.time", clock)
        monkeypatch.setattr("sova.supervisor.watchdog.is_process_alive", lambda _pid: True)
        self.at(0)

    def attempt(self, attempt: int, *, limit_minutes: int) -> None:
        """The engine starts this attempt at the step."""
        limit = StepLimit(step="develop", attempt=attempt, seconds=limit_minutes * 60)
        self.run.assessment_json = {STEP_LIMIT_KEY: limit.to_dict()}

    def at(self, minute: int, *, waited: tuple[int, int] | None = None) -> list[AnomalySignal]:
        """What a look in *minute* finds; *waited* is when the run waited for the check turn, in minutes."""
        self._minute = minute
        now = self._began + timedelta(minutes=minute)
        waits = {}
        if waited is not None:
            start, end = waited
            waits[self.run.id] = [(self._began + timedelta(minutes=start), self._began + timedelta(minutes=end))]
        self.found = self.watchdog._detect_anomalies(self.run, now, {self.run.id: now}, waits)
        return [f.signal for f in self.found]


class TestStepLimit:
    """The watchdog waits for the step's own limit; the engine, which enforces it, should end the step first."""

    def test_a_90_minute_step_lives_through_the_60_minute_setting(self, monkeypatch: pytest.MonkeyPatch) -> None:
        watched = _WatchedRun(monkeypatch, limit_minutes=90)
        assert [watched.at(minute) for minute in (45, 65, 89)] == [[], [], []]

    def test_past_its_limit_it_is_warned_about_and_after_the_grace_killed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        watched = _WatchedRun(monkeypatch, limit_minutes=90)
        assert watched.at(90) == [AnomalySignal.STEP_TIMEOUT_WARN]
        assert "(warn threshold: 90m)" in watched.found[0].detail
        assert watched.at(99) == [AnomalySignal.STEP_TIMEOUT_WARN]
        assert watched.at(100) == [AnomalySignal.STEP_TIMEOUT_KILL]
        assert "(kill threshold: 100m)" in watched.found[0].detail

    def test_a_look_that_comes_late_still_warns_before_it_kills(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The grace is no longer than the usual time between two looks, so a look can miss the warning's minutes."""
        watched = _WatchedRun(monkeypatch, limit_minutes=90)
        assert watched.at(105) == [AnomalySignal.STEP_TIMEOUT_WARN]
        assert watched.at(115) == [AnomalySignal.STEP_TIMEOUT_KILL]

    def test_a_short_limit_does_not_bring_the_settings_forward(self, monkeypatch: pytest.MonkeyPatch) -> None:
        watched = _WatchedRun(monkeypatch, limit_minutes=20)
        assert watched.at(44) == []
        assert watched.at(45) == [AnomalySignal.STEP_TIMEOUT_WARN]
        assert watched.at(59) == [AnomalySignal.STEP_TIMEOUT_WARN]
        assert watched.at(60) == [AnomalySignal.STEP_TIMEOUT_KILL]

    def test_a_retry_starts_its_own_count(self, monkeypatch: pytest.MonkeyPatch) -> None:
        watched = _WatchedRun(monkeypatch, limit_minutes=90)
        assert watched.at(95) == [AnomalySignal.STEP_TIMEOUT_WARN]
        watched.attempt(2, limit_minutes=90)
        assert [watched.at(minute) for minute in (100, 189)] == [[], []]
        assert watched.at(205) == [AnomalySignal.STEP_TIMEOUT_WARN]  # the first attempt's warning is not this one's
        assert watched.at(215) == [AnomalySignal.STEP_TIMEOUT_KILL]

    @pytest.mark.parametrize(
        "assessment",
        [
            pytest.param(None, id="older run"),
            pytest.param({"confidence_score": 80}, id="no limit"),
            pytest.param({STEP_LIMIT_KEY: {"step": "validate", "attempt": 1, "seconds": 5400}}, id="another step's"),
            pytest.param({STEP_LIMIT_KEY: {"step": "develop", "attempt": 1}}, id="no seconds"),
            pytest.param({STEP_LIMIT_KEY: {"step": "develop", "attempt": 1, "seconds": "long"}}, id="no number"),
            pytest.param({STEP_LIMIT_KEY: "5400"}, id="no record"),
            pytest.param(["5400"], id="no object"),
        ],
    )
    def test_an_unknown_limit_leaves_the_settings_alone(
        self, monkeypatch: pytest.MonkeyPatch, assessment: object
    ) -> None:
        watched = _WatchedRun(monkeypatch, limit_minutes=None)
        watched.run.assessment_json = assessment
        assert watched.at(44) == []
        assert watched.at(45) == [AnomalySignal.STEP_TIMEOUT_WARN]
        assert watched.at(60) == [AnomalySignal.STEP_TIMEOUT_KILL]

    def test_waiting_for_the_check_turn_is_left_out_of_the_limit_too(self, monkeypatch: pytest.MonkeyPatch) -> None:
        watched = _WatchedRun(monkeypatch, limit_minutes=90)
        assert watched.at(129, waited=(30, 70)) == []
        assert watched.at(130, waited=(30, 70)) == [AnomalySignal.STEP_TIMEOUT_WARN]
        assert watched.at(140, waited=(30, 70)) == [AnomalySignal.STEP_TIMEOUT_KILL]

    def test_going_past_the_setting_is_logged_once_per_run_and_step(self, monkeypatch: pytest.MonkeyPatch) -> None:
        watched = _WatchedRun(monkeypatch, limit_minutes=90)
        with capture_logs() as logs:
            watched.at(59)
            assert logs == []
            watched.at(60)
            watched.at(70)
            watched.attempt(2, limit_minutes=90)
            watched.at(71)
            watched.at(135)
        (entry,) = [e for e in logs if e["event"] == "watchdog.step_limit_applies"]
        assert (entry["run_id"], entry["step"]) == (1, "develop")
        assert (entry["step_kill_minutes"], entry["limit_minutes"], entry["kill_after_minutes"]) == (60, 90, 100)

    def test_a_limit_the_setting_already_covers_is_not_logged(self, monkeypatch: pytest.MonkeyPatch) -> None:
        watched = _WatchedRun(monkeypatch, limit_minutes=50)
        with capture_logs() as logs:
            assert watched.at(59) == [AnomalySignal.STEP_TIMEOUT_WARN]
            assert watched.at(60) == [AnomalySignal.STEP_TIMEOUT_KILL]
        assert logs == []

    def test_a_finished_run_leaves_nothing_behind(self, monkeypatch: pytest.MonkeyPatch) -> None:
        watched = _WatchedRun(monkeypatch, limit_minutes=90)
        watched.at(95)
        watched.watchdog._prune_cooldowns(set())
        assert not watched.watchdog._step_started_at
        assert not watched.watchdog._step_warned
        assert not watched.watchdog._step_limit_told


# ---------------------------------------------------------------------------
# Cooldown tests
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Execute finding tests
# ---------------------------------------------------------------------------


class TestExecuteFinding:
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

    @pytest.mark.usefixtures("reset_db_rows")
    @patch("sova.supervisor.watchdog.emit_safe")
    async def test_scan_stops_hung_reviews_and_a_stuck_developer_but_not_a_healthy_review(
        self, _mock_emit: MagicMock, tmp_path: Path
    ) -> None:
        """Every run here still holds the "agent" sentinel; only the healthy review is left running."""
        now = datetime.now(timezone.utc)
        dead_pid = 103
        runs = {  # name: (role, pid, minutes since start, minutes since the last output)
            "healthy review": ("reviewer", 101, 10, 1),
            "silent review": ("reviewer", 102, 40, 30),
            "dead review": ("reviewer", dead_pid, 10, 1),
            "stuck developer": ("developer", 104, 10, 1),
        }
        names: dict[int, str] = {}
        async with await get_session(project_dir=tmp_path) as session, session.begin():
            for name, (role, pid, age, silent) in runs.items():
                run = TaskRun(
                    role=role,
                    status="running",
                    current_step="agent",
                    pid=pid,
                    started_at=now - timedelta(minutes=age),
                )
                session.add(run)
                await session.flush()
                names[run.id] = name
                session.add(
                    OutputLine(task_run_id=run.id, line_number=1, text="x", created_at=now - timedelta(minutes=silent))
                )
        wd = AgentWatchdog(config=_make_config(), project_dir=tmp_path, memory_guard=MemoryGuardConfig(enabled=False))

        with (
            patch("sova.supervisor.watchdog.is_process_alive", side_effect=lambda pid: pid != dead_pid),
            # Imported inside _kill_agent(), so patched where it is defined.
            patch("sova.runs.lifecycle.stop_agent", new_callable=AsyncMock) as mock_stop,
        ):
            await wd._scan_once()

        assert {names[c.kwargs["run_id"]]: c.kwargs["cause"] for c in mock_stop.await_args_list} == {
            "silent review": "no_output_kill",
            "dead review": "zombie_process",
            "stuck developer": "pipeline_not_adopted",
        }

    @patch("sova.supervisor.watchdog.emit_safe")
    @patch("sova.supervisor.watchdog.is_process_alive", return_value=True)
    @patch("sova.supervisor.watchdog.get_session")
    async def test_hub_watchdog_tick_reads_and_stops_in_its_own_project(
        self, mock_get_session: AsyncMock, _mock_alive: MagicMock, _mock_emit: MagicMock
    ) -> None:
        """A hub watchdog has no request context: every session it opens names its project_dir, and the memory
        guard's newest run is stopped in that project's agent pool, never the default or start-directory one."""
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
    async def test_stop_cancels_task(self) -> None:
        wd = _make_watchdog()
        wd.start()
        await wd.stop()
        assert wd._task is None


# ---------------------------------------------------------------------------
# Config registration test
# ---------------------------------------------------------------------------


class TestRunLoop:
    async def test_run_loop_cancellation_propagates(self) -> None:
        """CancelledError in the loop must propagate (not swallowed)."""
        wd = _make_watchdog(check_interval_seconds=3600)
        task = wd.start()
        await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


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
    def test_kill_less_than_warn_rejected(self) -> None:
        with pytest.raises(ValueError, match="no_output_kill_minutes"):
            WatchdogConfig(no_output_warn_minutes=30, no_output_kill_minutes=15)

    def test_step_kill_must_exceed_step_warn(self) -> None:
        with pytest.raises(ValueError, match="step_kill_minutes"):
            WatchdogConfig(step_warn_minutes=60, step_kill_minutes=60)


class TestConfigRegistration:
    def test_watchdog_in_nested_sections(self) -> None:
        assert "watchdog" in _NESTED_SECTIONS

    def test_watchdog_in_settings_meta(self) -> None:
        assert "agent_health" in GROUPS
        assert "agent_health" in GROUP_ORDER
        assert "watchdog.enabled" in META_BY_KEY

    def test_all_config_fields_have_meta(self) -> None:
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
        assert "memory_guard.runtime_action" in META_BY_KEY


# ---------------------------------------------------------------------------
# Runtime memory pressure check (issue #978)
# ---------------------------------------------------------------------------


def _make_watchdog_with_memory_guard(**overrides: object) -> AgentWatchdog:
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
        wd = _make_watchdog_with_memory_guard(runtime_action="warn")
        wd.reload_config(_make_config(), MemoryGuardConfig(runtime_action="stop_newest"))
        assert wd._memory_guard.runtime_action == "stop_newest"

    def test_reload_config_preserves_memory_guard_when_omitted(self) -> None:
        wd = _make_watchdog_with_memory_guard(runtime_action="stop_newest")
        wd.reload_config(_make_config())
        assert wd._memory_guard.runtime_action == "stop_newest"
