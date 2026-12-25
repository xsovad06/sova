"""Tests for the machine-wide check turn (#1749): sova.utils.check_turn and its pipeline glue sova.core.full_check."""

from __future__ import annotations

import asyncio
import os
import signal
import site
import subprocess
import sys
import textwrap
import time
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, ExitStack
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from sova.config.models import DevelopConfig, ProjectConfig, WatchdogConfig
from sova.core import full_check
from sova.core.context import ExecutionContext
from sova.core.full_check import (
    CheckQueueTimeoutError,
    agent_wait_dir,
    agent_waits_excluded,
    full_check_env,
    full_check_turn,
    parse_wait_line,
)
from sova.core.output import FULL_CHECK_LINE_PREFIX, OutputWriter
from sova.core.steps.base import BaseStep, GateCheckResult, StepResult
from sova.core.steps.develop import DevelopStep
from sova.core.steps.validate import ValidateStep
from sova.core.workflow import StepRecord, WorkflowEngine
from sova.db.models import TaskRun
from sova.db.session import get_session
from sova.llm.errors import format_check_queue_timeout
from sova.llm.models import LLMResult
from sova.supervisor.watchdog import AgentWatchdog
from sova.utils import check_turn
from sova.utils.agent_leases import LeaseUnreadableError
from sova.utils.check_turn import (
    CHECK_TURN_ENV_KEY,
    CHECK_WAIT_DIR_ENV_KEY,
    UNKNOWN_HOLDER,
    CheckTurn,
    TurnOwner,
    TurnState,
    acquire_check_turn,
    announced_wait,
    release_check_turn,
    wait_is_announced,
)
from sova.utils.env import PYTEST_WORKERS_ENV_KEY, WORKER_CAP_SOURCE_ENV_KEY
from sova.utils.shell import ShellResult
from tests.conftest import skip_in_agent_sandbox
from tests.core_helpers import _make_ctx

_REPO_ROOT = Path(__file__).resolve().parent.parent
_OWNER = TurnOwner(project="sova", run_id="7", issue="1749")


@pytest.fixture(autouse=True)
def _fast_poll(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(check_turn, "_POLL_SECONDS", 0.02)


async def _take(max_wait: float = 0) -> CheckTurn:
    return await acquire_check_turn(_OWNER, max_wait=max_wait)


def _output(ctx: ExecutionContext) -> list[str]:
    """Record the lines *ctx* writes to its run output."""
    lines: list[str] = []
    ctx.output_writer = MagicMock(write_full_check_line=lambda text: lines.append(FULL_CHECK_LINE_PREFIX + text))
    return lines


async def _check_that_must_not_start(ctx: ExecutionContext) -> None:
    async with full_check_turn(ctx, check="develop"):
        pytest.fail("the check must not start")


def _spawn(script: str, home: Path, *args: str) -> subprocess.Popen[str]:
    """Run *script* in its own Python process whose home folder, and so whose lock file, is *home*."""
    env = {key: value for key, value in os.environ.items() if key != CHECK_TURN_ENV_KEY}
    # PYTHONUSERBASE keeps packages installed with `pip --user` importable although HOME moved.
    env |= {"HOME": str(home), "PYTHONPATH": str(_REPO_ROOT), "PYTHONUSERBASE": site.getuserbase()}
    return subprocess.Popen(
        [sys.executable, "-c", textwrap.dedent(script), *args],
        env=env,
        cwd=home,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )


class TestAcquire:
    async def test_a_busy_turn_reports_its_holder_and_times_out(self) -> None:
        holder = await _take()
        reports: list[tuple[str, float]] = []
        try:
            turn = await acquire_check_turn(
                TurnOwner(project="other"), max_wait=0.1, on_wait=lambda *args: reports.append(args)
            )
        finally:
            release_check_turn(holder)

        assert turn.state is TurnState.TIMED_OUT
        assert turn.waited_seconds >= 0.1
        assert len(reports) == 1  # at once, then only about once a minute
        for text in (turn.holder, reports[0][0]):
            assert text.startswith(f"run #7 (issue 1749, sova, pid {os.getpid()}, since ")

    async def test_the_wait_is_reported_again_while_it_lasts(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(check_turn, "_REPORT_SECONDS", 0.05)
        holder = await _take()
        reports: list[float] = []
        try:
            await acquire_check_turn(_OWNER, max_wait=0.3, on_wait=lambda _holder, waited: reports.append(waited))
        finally:
            release_check_turn(holder)
        assert len(reports) >= 3
        assert reports == sorted(reports)

    async def test_a_holder_that_has_not_described_itself_yet_is_named_a_poll_later(self) -> None:
        """Two checks that start together: the waiter must not report an unknown holder for its first minute."""
        holder = await _take()
        details = check_turn._LOCK_PATH.read_text(encoding="utf-8")
        check_turn._LOCK_PATH.write_text("", encoding="utf-8")
        asyncio.get_running_loop().call_soon(lambda: check_turn._LOCK_PATH.write_text(details, encoding="utf-8"))
        reports: list[str] = []
        try:
            await acquire_check_turn(_OWNER, max_wait=0.2, on_wait=lambda name, _waited: reports.append(name))
        finally:
            release_check_turn(holder)
        assert len(reports) == 1
        assert reports[0].startswith("run #7 (issue 1749,")

    async def test_a_released_turn_goes_to_the_waiter(self) -> None:
        holder = await _take()
        waiter = asyncio.create_task(_take(max_wait=10))
        await asyncio.sleep(0.05)
        assert not waiter.done()
        release_check_turn(holder)
        turn = await waiter
        try:
            assert turn.state is TurnState.HELD
            assert turn.waited_seconds >= 0.05
        finally:
            release_check_turn(turn)
        assert check_turn._LOCK_PATH.read_text(encoding="utf-8") == ""

    async def test_a_cancelled_waiter_leaves_nothing_behind(self) -> None:
        holder = await _take()
        open_before = len(os.listdir("/dev/fd"))
        waiter = asyncio.create_task(_take(max_wait=10))
        await asyncio.sleep(0.05)
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        assert len(os.listdir("/dev/fd")) == open_before
        release_check_turn(holder)
        turn = await _take()
        assert turn.state is TurnState.HELD
        release_check_turn(turn)

    @pytest.mark.parametrize(
        "content",
        [
            pytest.param("", id="between locking and writing"),
            pytest.param('{"pid": 12', id="partial"),
            pytest.param('{"pid": 4194999, "create_time": 1.0, "name": "gone", "run_id": "3"}', id="a dead process"),
        ],
    )
    async def test_unusable_holder_details_never_decide_the_lock(self, content: str) -> None:
        holder = await _take()
        try:
            check_turn._LOCK_PATH.write_text(content, encoding="utf-8")
            turn = await _take()
        finally:
            release_check_turn(holder)
        assert (turn.state, turn.holder) == (TurnState.TIMED_OUT, UNKNOWN_HOLDER)

    async def test_a_check_inside_the_holders_check_does_not_wait_for_it(self, monkeypatch: pytest.MonkeyPatch) -> None:
        holder = await _take()
        try:
            monkeypatch.setenv(CHECK_TURN_ENV_KEY, str(os.getppid()))
            assert (await _take()).state is TurnState.INHERITED
            monkeypatch.setenv(CHECK_TURN_ENV_KEY, "4194999")  # outlived the check that marked it
            assert (await _take()).state is TurnState.TIMED_OUT
        finally:
            release_check_turn(holder)

    async def test_an_unwritable_home_is_unavailable(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        blocker = tmp_path / "file"
        blocker.write_text("", encoding="utf-8")
        monkeypatch.setattr(check_turn, "_LOCK_PATH", blocker / "check-turn.lock")
        turn = await _take(max_wait=60)
        assert turn.state is TurnState.UNAVAILABLE
        assert str(blocker) in turn.reason

    async def test_an_unsupported_lock_is_unavailable_at_once(self, monkeypatch: pytest.MonkeyPatch) -> None:
        with patch.object(check_turn.fcntl, "flock", side_effect=OSError(45, "Operation not supported")):
            turn = await asyncio.wait_for(_take(max_wait=60), timeout=5)
        assert turn.state is TurnState.UNAVAILABLE
        assert "Operation not supported" in turn.reason

        monkeypatch.setattr(check_turn, "fcntl", None)
        assert (await _take()).state is TurnState.UNAVAILABLE

    async def test_a_report_that_fails_does_not_end_the_wait(self) -> None:
        holder = await _take()

        def closed_stderr(*_args: object) -> None:
            asyncio.get_running_loop().call_later(0.05, release_check_turn, holder)
            raise BrokenPipeError("stderr is closed")

        turn = await acquire_check_turn(_OWNER, max_wait=10, on_wait=closed_stderr)
        try:
            assert turn.state is TurnState.HELD
        finally:
            release_check_turn(turn)

    async def test_the_lock_is_given_up_explicitly_although_its_text_cannot_be_cleared(self) -> None:
        """A child forked but not yet exec'd shares the open file, so closing it alone would keep the lock."""
        holder = await _take()
        assert holder._fd is not None
        shared = os.dup(holder._fd)
        try:
            with patch.object(check_turn.os, "ftruncate", side_effect=OSError(5, "Input/output error")):
                release_check_turn(holder)
            turn = await _take()
            assert turn.state is TurnState.HELD
            release_check_turn(turn)
        finally:
            os.close(shared)

    async def test_a_holder_that_cannot_be_inspected_is_unknown(self) -> None:
        holder = await _take()
        try:
            with patch.object(check_turn, "live_record_pid", side_effect=LeaseUnreadableError("denied")):
                turn = await _take()
        finally:
            release_check_turn(holder)
        assert (turn.state, turn.holder) == (TurnState.TIMED_OUT, UNKNOWN_HOLDER)

    async def test_a_holder_that_cannot_describe_itself_still_holds_the_turn(self) -> None:
        with patch.object(check_turn.os, "pwrite", side_effect=OSError(28, "No space left on device")):
            holder = await _take()
        try:
            assert holder.state is TurnState.HELD
            assert (await _take()).holder == UNKNOWN_HOLDER
        finally:
            release_check_turn(holder)


# A run of one pipeline check, as DevelopStep makes it: it starts on a line from stdin, so two of them start together.
_PIPELINE_CHECK = """
    import asyncio, sys
    from pathlib import Path
    from unittest.mock import MagicMock
    from sova.config.models import ProjectConfig
    from sova.core.context import ExecutionContext
    from sova.core.steps.develop import DevelopStep

    project, log = Path(sys.argv[1]), sys.argv[2]
    stamp = f"{sys.executable} -c 'import time; print(time.time())' >> {log}"
    ctx = ExecutionContext(
        project_dir=project, config=ProjectConfig(), adapter=MagicMock(), issue_number="1", role="developer"
    )
    print("ready", flush=True)
    sys.stdin.readline()
    run = asyncio.run(DevelopStep()._run_check(ctx, f"{stamp}; sleep 0.5; {stamp}", cycles_done=0))
    print(run.result.returncode, flush=True)
"""

_HOLDER = """
    import asyncio, subprocess, sys, time
    from sova.utils.check_turn import TurnOwner, acquire_check_turn

    turn = asyncio.run(acquire_check_turn(TurnOwner(project="killed"), max_wait=0))
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], close_fds=False)
    print(turn.state, child.pid, flush=True)
    time.sleep(60)
"""


class TestTwoProcesses:
    def test_two_pipelines_in_different_projects_run_their_checks_one_after_the_other(self, tmp_path: Path) -> None:
        runs = []
        for name in ("one", "two"):
            (tmp_path / name).mkdir()
            runs.append(_spawn(_PIPELINE_CHECK, tmp_path, str(tmp_path / name), str(tmp_path / f"{name}.log")))
        try:
            for run in runs:
                assert run.stdout is not None
                assert run.stdout.readline() == "ready\n"
            for run in runs:
                assert run.stdin is not None
                run.stdin.write("go\n")
                run.stdin.flush()
            assert [run.communicate(timeout=30)[0] for run in runs] == ["0\n", "0\n"]
        finally:
            for run in runs:
                run.kill()
                run.communicate()

        spans = sorted(
            tuple(map(float, (tmp_path / f"{name}.log").read_text(encoding="utf-8").split())) for name in ("one", "two")
        )
        (_, first_end), (second_start, _) = spans
        assert first_end <= second_start

    async def test_a_killed_holder_gives_the_turn_back_although_its_child_lives_on(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(check_turn, "_LOCK_PATH", tmp_path / ".config" / "sova" / "check-turn.lock")
        holder = _spawn(_HOLDER, tmp_path)
        child_pid = 0
        try:
            assert holder.stdout is not None
            state, child = (await asyncio.to_thread(holder.stdout.readline)).split()
            child_pid = int(child)
            assert state == "held"
            assert (await _take()).state is TurnState.TIMED_OUT

            waiter = asyncio.create_task(_take(max_wait=30))
            holder.kill()
            turn = await waiter
            os.kill(child_pid, 0)  # the child is still there
            assert turn.state is TurnState.HELD
            release_check_turn(turn)
        finally:
            holder.kill()
            if child_pid:
                os.kill(child_pid, signal.SIGKILL)
            holder.communicate()


class TestFullCheckTurn:
    async def test_the_wait_and_its_end_are_written_to_the_run_output(self, tmp_path: Path) -> None:
        ctx = _make_ctx(tmp_path)
        lines = _output(ctx)
        holder = await _take()
        asyncio.get_running_loop().call_later(0.1, release_check_turn, holder)
        async with full_check_turn(ctx, check="develop") as turn:
            assert turn.state is TurnState.HELD
        assert len(lines) == 2
        assert lines[0].startswith(
            "Full check: waiting for its turn, 0s so far. Another full check is running: run #7 (issue 1749,"
        )
        assert lines[1] == "Full check: turn taken after waiting 0s"

    async def test_a_free_turn_is_silent_and_held_for_the_block_only(self, tmp_path: Path) -> None:
        ctx = _make_ctx(tmp_path)
        lines = _output(ctx)

        async def failing_check() -> None:
            async with full_check_turn(ctx, check="develop"):
                assert (await _take()).state is TurnState.TIMED_OUT
                raise ValueError("boom")

        with pytest.raises(ValueError, match="boom"):
            await failing_check()
        assert lines == []
        turn = await _take()
        assert turn.state is TurnState.HELD
        release_check_turn(turn)

    async def test_the_bound_raises_its_own_error(self, tmp_path: Path) -> None:
        ctx = _make_ctx(tmp_path, config=ProjectConfig(develop=DevelopConfig(check_queue_timeout=1)))
        lines = _output(ctx)
        holder = await _take()
        try:
            with pytest.raises(CheckQueueTimeoutError, match=r"^check_queue_timeout \(1s\): .*waited 1s .*run #7"):
                await _check_that_must_not_start(ctx)
        finally:
            release_check_turn(holder)
        assert "not started" in lines[-1]

    async def test_without_a_lock_the_check_runs_with_a_warning_and_the_shared_worker_split(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv(PYTEST_WORKERS_ENV_KEY, raising=False)
        monkeypatch.setattr(check_turn, "fcntl", None)
        ctx = _make_ctx(tmp_path)
        lines = _output(ctx)
        with patch("sova.core.full_check.log") as log, _three_agents_on_twelve_cores():
            async with full_check_turn(ctx, check="develop") as turn:
                env = full_check_env(ctx.config, turn)
        log.warning.assert_called_once_with(
            "full_check.turn_unavailable", check="develop", reason="this platform has no file locks"
        )
        assert lines == ["Full check: running without the machine-wide turn, this platform has no file locks"]
        assert env[PYTEST_WORKERS_ENV_KEY] == "4"
        assert CHECK_TURN_ENV_KEY not in env

    async def test_a_lock_that_fails_after_a_wait_closes_the_wait_in_the_output(self, tmp_path: Path) -> None:
        ctx = _make_ctx(tmp_path)
        lines = _output(ctx)
        busy_then_broken = [BlockingIOError(), BlockingIOError(), OSError(45, "Operation not supported")]
        with (
            patch.object(check_turn, "_describe_holder", return_value="run #3"),
            patch.object(check_turn.fcntl, "flock", side_effect=busy_then_broken),
        ):
            async with full_check_turn(ctx, check="develop") as turn:
                assert turn.state is TurnState.UNAVAILABLE
                assert turn.waited_seconds > 0
        assert [parse_wait_line(line) for line in lines] == [(0, True, False), (0, False, False), None]
        assert "Operation not supported" in lines[-1]

    async def test_the_holder_gets_the_share_of_a_single_check_and_marks_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The share this process inherited when three agents were running is replaced, not kept.
        monkeypatch.setenv(PYTEST_WORKERS_ENV_KEY, "4")
        monkeypatch.setenv(WORKER_CAP_SOURCE_ENV_KEY, "computed")
        ctx = _make_ctx(tmp_path)
        with _three_agents_on_twelve_cores():
            async with full_check_turn(ctx, check="develop") as turn:
                env = full_check_env(ctx.config, turn)
        assert env[PYTEST_WORKERS_ENV_KEY] == "12"
        assert env[CHECK_TURN_ENV_KEY] == str(os.getpid())


def _three_agents_on_twelve_cores() -> AbstractContextManager[object]:
    memory = MagicMock(available=64 * 1024**3)
    return patch.multiple(
        "sova.utils.env",
        active_agent_count=lambda: 3,
        os=MagicMock(environ=os.environ, cpu_count=lambda: 12),
        psutil=MagicMock(virtual_memory=lambda: memory),
    )


class _CheckingStep(BaseStep):
    """Runs one full check through DevelopStep in execute() or in verify_output()."""

    name = "checking"
    no_artifact = True

    def __init__(self, *, in_verify: bool, cmd: str = "true") -> None:
        self._in_verify = in_verify
        self._cmd = cmd
        self.remaining: list[float | None] = []

    async def _check(self, ctx: ExecutionContext) -> None:
        self.remaining.append(ctx.step_time_remaining)
        run = await DevelopStep()._run_check(ctx, self._cmd, cycles_done=0)
        self.remaining.append(ctx.step_time_remaining)
        assert run.result is not None

    async def execute(self, ctx: ExecutionContext) -> StepResult:
        if not self._in_verify:
            await self._check(ctx)
        return StepResult(success=True, summary="ok")

    async def verify_output(self, ctx: ExecutionContext) -> GateCheckResult:
        if self._in_verify:
            await self._check(ctx)
        return GateCheckResult(passed=True)


@pytest.mark.usefixtures("reset_db_rows")
class TestWatchdogReadsTheWait:
    async def test_the_stored_wait_line_is_found_among_the_other_output(self, tmp_path: Path) -> None:
        """What full_check_turn() writes is what the watchdog looks for."""
        ctx = _make_ctx(tmp_path, config=ProjectConfig(develop=DevelopConfig(check_queue_timeout=1)))
        async with await get_session() as session, session.begin():
            run = TaskRun(issue_number="1", role="developer", status="running")
            session.add(run)
            await session.flush()
            run_id = run.id
        writer = OutputWriter(tmp_path, run_id)
        ctx.output_writer = writer
        holder = await _take()
        try:
            with pytest.raises(CheckQueueTimeoutError):
                await _check_that_must_not_start(ctx)
        finally:
            release_check_turn(holder)
        writer.write_line("Full check: waiting for its turn, 7000s so far. x")  # an agent's own words
        writer.write_line("something later")
        await writer.close()

        watchdog = AgentWatchdog(WatchdogConfig(), tmp_path)
        async with await get_session() as session:
            waits = await watchdog._get_waits(session, [run_id], datetime.now(timezone.utc))
        ((start, end),) = waits[run_id]
        assert end - start == timedelta(seconds=1)


@pytest.mark.usefixtures("reset_db_rows")
class TestStepClock:
    @pytest.mark.parametrize("in_verify", [False, True])
    async def test_a_wait_longer_than_the_step_deadline_does_not_end_the_step(
        self, tmp_path: Path, in_verify: bool
    ) -> None:
        ctx = _make_ctx(tmp_path)
        step = _CheckingStep(in_verify=in_verify)
        engine = WorkflowEngine(steps=[step], ctx=ctx)
        holder = await _take()
        asyncio.get_running_loop().call_later(1.5, release_check_turn, holder)
        with patch.object(WorkflowEngine, "_step_timeout", return_value=1):
            result = await engine.run()

        assert result.success, result.step_records
        assert 1 < ctx.check_wait_seconds < 3
        assert engine._run_elapsed_seconds() < time.monotonic() - engine._run_started_at - 1
        if not in_verify:
            before, after = step.remaining
            assert before is not None
            assert after is not None
            assert after == pytest.approx(before, abs=0.6)

    async def test_the_deadline_still_ends_a_step_after_a_wait(self, tmp_path: Path) -> None:
        ctx = _make_ctx(tmp_path)
        ctx.step_timeout_scope = None
        holder = await _take()
        asyncio.get_running_loop().call_later(0.3, release_check_turn, holder)
        engine = WorkflowEngine(steps=[], ctx=ctx)

        async def slow_check() -> None:
            async with engine._step_timeout_scope(0.2), full_check_turn(ctx, check="develop"):
                await asyncio.sleep(30)

        start = time.monotonic()
        with pytest.raises(TimeoutError):
            await slow_check()
        assert 0.45 < time.monotonic() - start < 5
        assert ctx.step_timeout_scope is None


class TestAgentWait:
    """An agent's own `sova checks turn` waits in another process; the step that started the agent pauses for it."""

    @pytest.fixture(autouse=True)
    def _fast_look(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(full_check, "_AGENT_WAIT_POLL_SECONDS", 0.02)

    @pytest.fixture
    def wait_dir(self, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
        with agent_wait_dir() as folder:
            assert folder is not None
            monkeypatch.setenv(CHECK_WAIT_DIR_ENV_KEY, str(folder))
            yield folder

    @staticmethod
    async def _agent(ctx: ExecutionContext | None, folder: Path, *, waits: float, works: float) -> None:
        """An agent with a 0.3 s deadline that waits for the turn, then works."""
        async with asyncio.timeout(0.3) as scope, agent_waits_excluded(ctx, scope, folder):
            with announced_wait():
                await asyncio.sleep(waits)
            await asyncio.sleep(works)

    async def test_the_wait_counts_against_neither_deadline(self, tmp_path: Path, wait_dir: Path) -> None:
        ctx = _make_ctx(tmp_path)
        lines = _output(ctx)
        engine = WorkflowEngine(steps=[], ctx=ctx)
        async with engine._step_timeout_scope(0.4):
            await self._agent(ctx, wait_dir, waits=0.8, works=0.1)
        assert ctx.check_wait_seconds == pytest.approx(0.8, abs=0.2)
        assert [parse_wait_line(line) for line in lines] == [(0, True, True), (0, False, True)]

    async def test_a_wait_that_starts_just_before_the_deadline_pauses_it(
        self, wait_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(full_check, "_AGENT_WAIT_POLL_SECONDS", 10)
        async with asyncio.timeout(0.5) as scope, agent_waits_excluded(None, scope, wait_dir):
            await asyncio.sleep(0.2)
            with announced_wait():
                await asyncio.sleep(0.6)

    async def test_an_open_wait_is_reported_while_it_goes_on(
        self, tmp_path: Path, wait_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(full_check, "_AGENT_WAIT_REPORT_SECONDS", 0.1)
        ctx = _make_ctx(tmp_path)
        lines = _output(ctx)
        async with asyncio.timeout(5) as scope, agent_waits_excluded(ctx, scope, wait_dir):
            with announced_wait():
                await asyncio.sleep(0.5)
                assert len(lines) > 1
                assert all(parse_wait_line(line).is_open for line in lines)

    async def test_the_deadline_still_ends_the_agents_own_work(self, wait_dir: Path) -> None:
        with pytest.raises(TimeoutError):
            await self._agent(None, wait_dir, waits=0.4, works=30)

    async def test_the_waits_of_one_agent_are_bounded_in_total(self, tmp_path: Path, wait_dir: Path) -> None:
        ctx = _make_ctx(tmp_path, config=ProjectConfig(develop=DevelopConfig(check_queue_timeout=1)))
        start = time.monotonic()
        with pytest.raises(TimeoutError):
            await self._agent(ctx, wait_dir, waits=30, works=0)
        assert 1 < time.monotonic() - start < 5

    async def test_a_failing_watcher_does_not_fail_the_agent(self, wait_dir: Path) -> None:
        with (
            patch.object(full_check, "wait_is_announced", side_effect=ValueError("boom")),
            patch.object(full_check, "log") as log,
        ):
            await self._agent(None, wait_dir, waits=0, works=0.05)
        log.warning.assert_called_once_with("full_check.agent_wait_watch_failed", error="boom")

    async def test_without_a_folder_the_agent_runs_unwatched(self) -> None:
        with patch.object(full_check.tempfile, "TemporaryDirectory", side_effect=OSError("no space")):
            with agent_wait_dir() as folder:
                assert folder is None
                async with asyncio.timeout(5) as scope, agent_waits_excluded(None, scope, folder):
                    assert len(asyncio.all_tasks()) == 1

    def test_a_killed_waiter_does_not_count_as_waiting(self, tmp_path: Path) -> None:
        (tmp_path / "4194999").touch()
        (tmp_path / "notes").touch()
        assert wait_is_announced(tmp_path) is False
        (tmp_path / str(os.getpid())).touch()
        assert wait_is_announced(tmp_path) is True
        assert wait_is_announced(tmp_path / "gone") is False

    def test_a_wait_that_cannot_be_announced_still_runs(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        blocker = tmp_path / "file"
        blocker.touch()
        monkeypatch.setenv(CHECK_WAIT_DIR_ENV_KEY, str(blocker))
        ran = False
        with announced_wait():
            ran = True
        assert ran

    def test_an_announcement_that_cannot_be_cleared_does_not_fail_the_check(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(CHECK_WAIT_DIR_ENV_KEY, str(tmp_path))
        with patch.object(Path, "unlink", side_effect=PermissionError("denied")) as unlink:
            with announced_wait():
                assert wait_is_announced(tmp_path) is True
        unlink.assert_called_once_with(missing_ok=True)


class TestDevelopCheckLoop:
    async def _loop(self, ctx: ExecutionContext, results: list[ShellResult]) -> tuple[bool, str, MagicMock]:
        step = DevelopStep()
        with (
            patch("sova.core.steps.develop.run", side_effect=results) as run,
            patch.object(step, "_resolve_and_verify_check_cmd", return_value="make check"),
            patch.object(step, "_agent_recorded_pass", return_value=None),
            patch.object(step, "_snapshot_untracked", return_value=set()),
            patch.object(step, "_record_full_pass"),
            patch.object(step, "_try_fix_cycle", return_value=None) as fix,
        ):
            passed, summary = await step._run_inner_check_loop(ctx)
        self.check_run = run
        return passed, summary, fix

    async def test_the_check_keeps_its_full_timeout_after_a_long_wait(self, tmp_path: Path) -> None:
        cfg = ProjectConfig(develop=DevelopConfig(check_timeout=100, check_queue_timeout=1000))
        ctx = _make_ctx(tmp_path, config=cfg)
        ctx.step_started_at, ctx.step_deadline_seconds = time.monotonic(), 150
        clock = _SkippingClock()
        holder = await _take()
        with clock.skip_on_sleep(500, then=lambda: release_check_turn(holder)):
            passed, _, _ = await self._loop(ctx, [ShellResult(0, "", "")])
        assert passed is True
        assert self.check_run.call_args.kwargs["timeout"] == 100
        assert ctx.check_wait_seconds >= 500

    async def test_each_wait_is_added_back_once_and_not_to_the_fix_window(self, tmp_path: Path) -> None:
        cfg = ProjectConfig(develop=DevelopConfig(max_fix_time=60, check_queue_timeout=1000))
        ctx = _make_ctx(tmp_path, config=cfg)
        holders = [await _take()]
        clock = _SkippingClock()

        async def fix_while_another_check_starts(*_args: object) -> None:
            holders.append(await _take())

        step = DevelopStep()
        results = [ShellResult(1, "FAILED test_a", ""), ShellResult(0, "", "")]
        with (
            clock.skip_on_sleep(500, then=lambda: release_check_turn(holders.pop())),
            patch("sova.core.steps.develop.run", side_effect=results),
            patch.object(step, "_resolve_and_verify_check_cmd", return_value="make check"),
            patch.object(step, "_agent_recorded_pass", return_value=None),
            patch.object(step, "_snapshot_untracked", return_value=set()),
            patch.object(step, "_record_full_pass"),
            patch.object(step, "_try_fix_cycle", side_effect=fix_while_another_check_starts),
        ):
            passed, summary = await step._run_inner_check_loop(ctx)
        assert (passed, summary) == (True, "checks passed after 1 fix cycle(s)")
        assert ctx.check_wait_seconds == pytest.approx(1000, abs=5)

    async def test_the_wait_of_the_fix_agents_own_check_does_not_use_up_the_fix_window(self, tmp_path: Path) -> None:
        cfg = ProjectConfig(develop=DevelopConfig(max_fix_time=60, max_fix_cycles=3))
        ctx = _make_ctx(tmp_path, config=cfg)
        clock = _SkippingClock()
        step = DevelopStep()

        async def fix_after_waiting(*_args: object) -> None:
            with ctx.step_clock_paused():  # as agent_waits_excluded() does
                clock.skip(500)

        results = [ShellResult(1, "FAILED test_a", ""), ShellResult(1, "FAILED test_b", ""), ShellResult(0, "", "")]
        with (
            clock.patched(),
            patch("sova.core.steps.develop.run", side_effect=results),
            patch.object(step, "_resolve_and_verify_check_cmd", return_value="make check"),
            patch.object(step, "_agent_recorded_pass", return_value=None),
            patch.object(step, "_snapshot_untracked", return_value=set()),
            patch.object(step, "_record_full_pass"),
            patch.object(step, "_try_fix_cycle", side_effect=fix_after_waiting),
        ):
            passed, summary = await step._run_inner_check_loop(ctx)
        assert (passed, summary) == (True, "checks passed after 2 fix cycle(s)")

    async def test_the_bound_ends_the_loop_without_a_fix_or_a_check(self, tmp_path: Path) -> None:
        ctx = _make_ctx(tmp_path, config=ProjectConfig(develop=DevelopConfig(check_queue_timeout=1)))
        holder = await _take()
        try:
            passed, summary, fix = await self._loop(ctx, [])
        finally:
            release_check_turn(holder)
        assert passed is False
        assert summary.startswith("check_queue_timeout (1s): ")
        self.check_run.assert_not_called()
        fix.assert_not_called()

    async def test_the_bound_is_not_retried_by_the_engine(self, tmp_path: Path) -> None:
        """A retry would run /develop again and wait for the same turn."""
        step = DevelopStep()
        error = format_check_queue_timeout(7200, 7200, "run #3")
        with (
            patch("sova.core.steps.develop.dispatch_command") as dispatch,
            patch("sova.core.steps.develop._append_implementation_notes"),
            patch.object(step, "_run_inner_check_loop", return_value=(False, error)),
        ):
            dispatch.return_value = LLMResult(text="Developed", model="m", cost_usd=Decimal("1.50"))
            result = await step.execute(_make_ctx(tmp_path))
        assert result.success is False
        assert result.error == error
        assert result.non_retryable is True

    async def test_cancelling_a_waiting_run_starts_no_check(self, tmp_path: Path) -> None:
        ctx = _make_ctx(tmp_path)
        started = tmp_path / "started"
        holder = await _take()
        task = asyncio.create_task(DevelopStep()._run_check(ctx, f"touch {started}", cycles_done=0))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        release_check_turn(holder)
        turn = await _take()
        assert turn.state is TurnState.HELD
        release_check_turn(turn)
        assert not started.exists()

    @skip_in_agent_sandbox("pgrep")
    async def test_cancelling_a_running_check_stops_it_before_the_turn_is_released(self, tmp_path: Path) -> None:
        ctx = _make_ctx(tmp_path)
        pid_file = tmp_path / "pid"
        cmd = f"sleep 60 & echo $! > {pid_file}.tmp; mv {pid_file}.tmp {pid_file}; wait"
        task = asyncio.create_task(DevelopStep()._run_check(ctx, cmd, cycles_done=0))
        while not pid_file.exists():
            await asyncio.sleep(0.02)
        reaped_at_release: list[bool] = []

        def release(turn: CheckTurn) -> None:
            reaped_at_release.append(subprocess.run(["pgrep", "-g", str(group)], capture_output=True).returncode == 1)
            release_check_turn(turn)

        group = os.getpgid(int(pid_file.read_text(encoding="utf-8")))
        with patch("sova.core.full_check.release_check_turn", side_effect=release):
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert reaped_at_release == [True]


class _SkippingClock:
    """``time.monotonic()`` for the code that measures the wait, moved forward instead of slept through."""

    def __init__(self) -> None:
        self._skipped = 0.0
        self._real = time.monotonic

    def monotonic(self) -> float:
        return self._real() + self._skipped

    def skip(self, seconds: float) -> None:
        self._skipped += seconds

    def skip_on_sleep(self, seconds: float, *, then: Callable[[], None]) -> ExitStack:
        async def sleep(_delay: float) -> None:
            self.skip(seconds)
            then()

        return _all_of(patch("sova.utils.check_turn.asyncio", MagicMock(sleep=sleep)), self.patched())

    def patched(self) -> ExitStack:
        fake_time = MagicMock(wraps=time, monotonic=self.monotonic)
        return _all_of(
            *(
                patch(f"{module}.time", fake_time)
                for module in ("sova.utils.check_turn", "sova.core.context", "sova.core.steps.develop")
            ),
        )


def _all_of(*managers: AbstractContextManager[object]) -> ExitStack:
    stack = ExitStack()
    for manager in managers:
        stack.enter_context(manager)
    return stack


class TestRegressionCheckNotMeasured:
    async def test_the_queue_bound_is_reported_not_passed_silently(self, tmp_path: Path) -> None:
        ctx = _make_ctx(tmp_path, config=ProjectConfig(test_cmd="pytest", develop=DevelopConfig(check_queue_timeout=1)))
        ctx.test_baseline_path = tmp_path / "baseline.json"
        holder = await _take()
        try:
            with patch("sova.core.steps.validate.load_baseline", return_value=MagicMock(is_per_test=True)):
                gate = await ValidateStep().verify_output(ctx)
        finally:
            release_check_turn(holder)
        assert gate.passed is True
        assert gate.reason.startswith("Regression check not measured (non-fatal): check_queue_timeout (1s): ")

    async def test_a_passing_gate_caveat_reaches_the_step_summary(self, tmp_path: Path) -> None:
        ctx = _make_ctx(tmp_path)
        step = ValidateStep()
        record = StepRecord(step_name=step.name, status="done", result=StepResult(success=True, summary="Validated"))
        engine = WorkflowEngine(steps=[step], ctx=ctx)
        caveat = GateCheckResult(passed=True, reason="Regression check not measured")
        with patch.object(step, "verify_output", return_value=caveat):
            assert await engine._verify_step_output(step, 1, record) == "done"
        assert record.result.summary == "Validated. Regression check not measured"
