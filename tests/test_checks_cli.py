"""Tests for `sova checks should-skip/record/prose/turn` (sova.cli.commands.checks).

CliRunner invokes these commands synchronously, and each command's own
implementation calls asyncio.run() internally, so these tests stay sync
(an async test here would already be inside a running loop, which
asyncio.run() rejects) and set up the fixture repo via subprocess directly.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import psutil
import pytest
from click.testing import Result
from typer.testing import CliRunner

from sova.cli.app import app
from sova.cli.commands import checks
from sova.cli.commands.checks import TURN_BUSY_EXIT_CODE
from sova.core.check_cache import PIPELINE_STAGE_ENV_KEY
from sova.utils import check_turn
from sova.utils.check_turn import (
    CHECK_TURN_ENV_KEY,
    CHECK_TURN_OWNER_ENV_KEY,
    CHECK_WAIT_DIR_ENV_KEY,
    CheckTurn,
    TurnOwner,
    acquire_check_turn,
    release_check_turn,
    wait_is_announced,
)
from sova.utils.process import is_process_alive
from tests.process_fakes import is_running

runner = CliRunner()

CHECK_CMD = "make check"


def _init_repo(tmp_path: Path) -> None:
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "commit.gpgsign", "false"], cwd=tmp_path, check=True, capture_output=True)
    (tmp_path / "file.txt").write_text("initial")
    subprocess.run(["git", "add", "file.txt"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "initial"], cwd=tmp_path, check=True, capture_output=True)


class TestShouldSkipCommand:
    def test_exit_1_when_no_marker(self, tmp_path: Path, monkeypatch) -> None:
        _init_repo(tmp_path)
        monkeypatch.setenv(PIPELINE_STAGE_ENV_KEY, "1")

        result = runner.invoke(app, ["checks", "should-skip", CHECK_CMD, "--cwd", str(tmp_path)])

        assert result.exit_code == 1

    def test_exit_0_when_marker_matches(self, tmp_path: Path, monkeypatch) -> None:
        _init_repo(tmp_path)
        monkeypatch.setenv(PIPELINE_STAGE_ENV_KEY, "1")
        runner.invoke(app, ["checks", "record", CHECK_CMD, "--passed", "--cwd", str(tmp_path)])

        result = runner.invoke(app, ["checks", "should-skip", CHECK_CMD, "--cwd", str(tmp_path)])

        assert result.exit_code == 0

    def test_exit_1_outside_pipeline_even_with_marker(self, tmp_path: Path, monkeypatch) -> None:
        _init_repo(tmp_path)
        monkeypatch.setenv(PIPELINE_STAGE_ENV_KEY, "1")
        runner.invoke(app, ["checks", "record", CHECK_CMD, "--passed", "--cwd", str(tmp_path)])
        monkeypatch.delenv(PIPELINE_STAGE_ENV_KEY, raising=False)

        result = runner.invoke(app, ["checks", "should-skip", CHECK_CMD, "--cwd", str(tmp_path)])

        assert result.exit_code == 1


class TestRecordCommand:
    def test_passed_writes_marker(self, tmp_path: Path) -> None:
        _init_repo(tmp_path)

        result = runner.invoke(app, ["checks", "record", CHECK_CMD, "--passed", "--cwd", str(tmp_path)])

        assert result.exit_code == 0
        assert (tmp_path / ".claude" / "agent-control" / "check-state.json").is_file()

    def test_failed_writes_marker_that_cannot_be_skipped(self, tmp_path: Path, monkeypatch) -> None:
        _init_repo(tmp_path)
        monkeypatch.setenv(PIPELINE_STAGE_ENV_KEY, "1")

        runner.invoke(app, ["checks", "record", CHECK_CMD, "--failed", "--cwd", str(tmp_path)])
        result = runner.invoke(app, ["checks", "should-skip", CHECK_CMD, "--cwd", str(tmp_path)])

        assert result.exit_code == 1


class TestUnexpectedFailureDegradesSafely:
    """Both subcommands sit in a chain a real check command depends on: a lookup
    failure must mean "run the check", and a bookkeeping failure must never turn
    a passing check into a failing one."""

    def test_should_skip_exits_1_when_the_lookup_raises(self, tmp_path: Path, monkeypatch) -> None:
        _init_repo(tmp_path)
        monkeypatch.setenv(PIPELINE_STAGE_ENV_KEY, "1")

        async def boom(*args, **kwargs):
            raise RuntimeError("git exploded")

        # checks.py imports should_skip inside the command body, so patch the source module.
        monkeypatch.setattr("sova.core.check_cache.should_skip", boom)

        result = runner.invoke(app, ["checks", "should-skip", CHECK_CMD, "--cwd", str(tmp_path)])

        assert result.exit_code == 1
        assert "cache lookup failed" in result.output

    def test_record_exits_0_when_recording_raises(self, tmp_path: Path, monkeypatch) -> None:
        _init_repo(tmp_path)

        async def boom(*args, **kwargs):
            raise RuntimeError("git exploded")

        # checks.py imports record_result inside the command body, so patch the source module.
        monkeypatch.setattr("sova.core.check_cache.record_result", boom)

        result = runner.invoke(app, ["checks", "record", CHECK_CMD, "--passed", "--cwd", str(tmp_path)])

        assert result.exit_code == 0
        assert "not recorded" in result.output


def _finding_lines(stdout: str) -> list[str]:
    """The finding lines, without the debug log lines the unconfigured test logger also prints to stdout."""
    return [line for line in stdout.splitlines() if line.startswith("mod.py:")]


class TestProseCommand:
    def _branch(self, tmp_path: Path, comment_lines: int) -> None:
        _init_repo(tmp_path)
        subprocess.run(["git", "checkout", "-q", "-b", "feat"], cwd=tmp_path, check=True, capture_output=True)
        comments = "".join(f"# reason {i}\n" for i in range(comment_lines))
        (tmp_path / "mod.py").write_text(f"{comments}X = 1\n", encoding="utf-8")

    def _base(self, tmp_path: Path) -> str:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=tmp_path, check=True, capture_output=True, text=True
        ).stdout.strip()

    def test_prints_one_line_per_finding_and_exits_1(self, tmp_path: Path) -> None:
        self._branch(tmp_path, 7)

        result = runner.invoke(app, ["checks", "prose", "--base", self._base(tmp_path), "--cwd", str(tmp_path)])

        assert result.exit_code == 1
        assert _finding_lines(result.stdout) == [
            "mod.py:1: [prose-comment-block] Shorten this 7-line comment block to at most 6 lines: "
            "say what the code cannot, not what it does."
        ]

    def test_exits_0_without_findings(self, tmp_path: Path) -> None:
        self._branch(tmp_path, 6)

        result = runner.invoke(app, ["checks", "prose", "--base", self._base(tmp_path), "--cwd", str(tmp_path)])

        assert result.exit_code == 0
        assert _finding_lines(result.stdout) == []

    @pytest.mark.parametrize("args", [["--base", "no-such-ref"], []])
    def test_a_usage_error_exits_2(self, tmp_path: Path, args: list[str]) -> None:
        self._branch(tmp_path, 7)

        result = runner.invoke(app, ["checks", "prose", *args, "--cwd", str(tmp_path)])

        assert result.exit_code == 2

    def test_outside_a_git_repository_exits_2(self, tmp_path: Path) -> None:
        result = runner.invoke(app, ["checks", "prose", "--base", "main", "--cwd", str(tmp_path)])

        assert result.exit_code == 2

    @pytest.mark.parametrize(
        ("target", "message"),
        [
            ("sova.core.new_code_coverage.merge_base", "no merge base between HEAD and"),
            ("sova.core.local_prose_rules.prose_findings", "git could not list the added lines"),
        ],
    )
    def test_prose_exits_2_when_git_cannot_answer(self, tmp_path: Path, target: str, message: str) -> None:
        self._branch(tmp_path, 7)

        with patch(target, AsyncMock(return_value=None)):
            result = runner.invoke(app, ["checks", "prose", "--base", self._base(tmp_path), "--cwd", str(tmp_path)])

        assert result.exit_code == 2
        assert message in result.output

    def test_prose_uses_the_default_limits_when_the_config_cannot_be_loaded(self, tmp_path: Path) -> None:
        self._branch(tmp_path, 7)

        with patch("sova.config.loader.load_config", side_effect=ValueError("bad config")):
            result = runner.invoke(app, ["checks", "prose", "--base", self._base(tmp_path), "--cwd", str(tmp_path)])

        assert result.exit_code == 1
        assert "Config not loaded (bad config); using the default limits." in result.output
        assert len(_finding_lines(result.stdout)) == 1


@pytest.fixture
def busy_turn() -> Iterator[None]:
    """Another pipeline's full check holds the machine-wide turn."""
    turn = asyncio.run(acquire_check_turn(TurnOwner(project="other", run_id="9"), max_wait=0))
    yield
    release_check_turn(turn)


def _py(code: str) -> list[str]:
    return [sys.executable, "-c", code]


class TestTurnCommand:
    def test_a_free_turn_runs_the_command_in_it_and_returns_its_exit_code(self, tmp_path: Path) -> None:
        out = tmp_path / "marker"
        code = f"import os, sys; open({str(out)!r}, 'w').write(os.environ[{CHECK_TURN_ENV_KEY!r}]); sys.exit(3)"
        result = runner.invoke(app, ["checks", "turn", "--", *_py(code)])
        assert result.exit_code == 3
        assert out.read_text(encoding="utf-8") == str(os.getpid())
        release_check_turn(asyncio.run(acquire_check_turn(TurnOwner(project="next"), max_wait=0)))

    @pytest.mark.usefixtures("busy_turn")
    def test_a_busy_turn_does_not_run_the_command_and_says_so(self, tmp_path: Path) -> None:
        out = tmp_path / "ran"
        result = runner.invoke(app, ["checks", "turn", "--max-wait", "0", "--", "touch", str(out)])
        assert result.exit_code == TURN_BUSY_EXIT_CODE
        assert not out.exists()
        assert "NOT RUN" in result.output
        assert "This is not a test failure" in result.output
        assert "run #9 (other, pid" in result.output

    def test_without_a_lock_the_command_runs_with_a_warning(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(check_turn, "fcntl", None)
        result = runner.invoke(app, ["checks", "turn", "--", "true"])
        assert result.exit_code == 0
        assert "running without the machine-wide turn" in result.output

    def test_a_command_that_cannot_start_is_an_error(self) -> None:
        result = runner.invoke(app, ["checks", "turn", "--", "no-such-command-1749"])
        assert result.exit_code == 127

    @pytest.mark.usefixtures("busy_turn")
    def test_the_wait_is_announced_to_the_step_that_started_the_agent(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(CHECK_WAIT_DIR_ENV_KEY, str(tmp_path))
        announced = threading.Event()
        ended = threading.Event()

        def watch() -> None:
            while not ended.is_set() and not announced.is_set():
                if wait_is_announced(tmp_path):
                    announced.set()
                time.sleep(0.01)

        watcher = threading.Thread(target=watch)
        watcher.start()
        try:
            result = runner.invoke(app, ["checks", "turn", "--max-wait", "2", "--", "true"])
        finally:
            ended.set()
            watcher.join()
        assert result.exit_code == TURN_BUSY_EXIT_CODE
        assert announced.is_set()
        assert list(tmp_path.iterdir()) == []

    def test_a_sigterm_stops_the_command_too(self, tmp_path: Path) -> None:
        result, _ = self._terminated(tmp_path, "echo $$ > {pid}.tmp; mv {pid}.tmp {pid}; exec sleep 60")
        assert result.exit_code == 128 + signal.SIGTERM

    def test_a_sigterm_stops_what_the_command_started_before_the_turn_is_released(self, tmp_path: Path) -> None:
        """The shell dies at SIGTERM, its child ignores it: the child must be gone when the turn is given back."""
        script = "(trap '' TERM; while :; do sleep 0.1; done) & echo $! > {pid}.tmp; mv {pid}.tmp {pid}; wait"
        result, alive_at_release = self._terminated(tmp_path, script)
        assert result.exit_code == 128 + signal.SIGTERM
        assert alive_at_release == [False]

    def test_workers_that_outlive_a_command_killed_by_a_signal_are_stopped_before_the_turn_is_released(
        self, tmp_path: Path
    ) -> None:
        """A signal to the whole group ends the command first: its exit alone must not hand the turn on."""
        pid_file = tmp_path / "pid"
        script = (
            f"(trap '' TERM; while :; do sleep 0.1; done) & echo $! > {pid_file}.tmp; mv {pid_file}.tmp {pid_file}; "
            "sleep 0.5; kill -TERM $$"
        )
        alive_at_release: list[bool] = []

        def release(turn: CheckTurn) -> None:
            alive_at_release.append(is_running(int(pid_file.read_text(encoding="utf-8"))))
            release_check_turn(turn)

        with (
            patch.object(check_turn, "release_check_turn", release),
            patch.object(checks, "_TREE_WATCH_SECONDS", 0.05),
            patch.object(checks, "_STOP_GRACE_SECONDS", 0.2),
        ):
            result = runner.invoke(app, ["checks", "turn", "--", "sh", "-c", script])
        assert result.exit_code == 128 + signal.SIGTERM
        assert alive_at_release == [False]

    def test_a_background_process_left_by_a_normal_exit_is_not_stopped(self, tmp_path: Path) -> None:
        pid_file = tmp_path / "pid"
        script = f"sleep 60 >/dev/null 2>&1 & echo $! > {pid_file}; sleep 0.3"
        with patch.object(checks, "_TREE_WATCH_SECONDS", 0.05):
            result = runner.invoke(app, ["checks", "turn", "--", "sh", "-c", script])
        pid = int(pid_file.read_text(encoding="utf-8"))
        try:
            assert result.exit_code == 0
            assert is_process_alive(pid)
        finally:
            os.kill(pid, signal.SIGKILL)

    async def test_a_sigterm_while_the_command_starts_stops_it(self) -> None:
        """The signal arrives after the fork, before the spawn call returns."""
        started: list[asyncio.subprocess.Process] = []
        spawn = asyncio.create_subprocess_exec

        async def spawn_then_signal(*command: str, env: dict[str, str]) -> asyncio.subprocess.Process:
            started.append(await spawn(*command, env=env))
            os.kill(os.getpid(), signal.SIGTERM)
            return started[0]

        previous = signal.signal(signal.SIGTERM, lambda *_: None)
        try:
            with patch("asyncio.create_subprocess_exec", spawn_then_signal):
                code = await asyncio.wait_for(checks._run_attached(["sleep", "60"], dict(os.environ)), timeout=20)
        finally:
            signal.signal(signal.SIGTERM, previous)
        assert code == 128 + signal.SIGTERM
        assert started[0].returncode == -signal.SIGTERM

    def test_the_turn_an_agents_check_holds_names_the_run_that_started_the_agent(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env: dict[str, str] = {}
        TurnOwner(project="sova", run_id="7", issue="1749").mark_env(env)
        monkeypatch.setenv(CHECK_TURN_OWNER_ENV_KEY, env[CHECK_TURN_OWNER_ENV_KEY])
        out = tmp_path / "holder"
        result = runner.invoke(app, ["checks", "turn", "--", "cp", str(check_turn._LOCK_PATH), str(out)])
        assert result.exit_code == 0
        record = json.loads(out.read_text(encoding="utf-8"))
        assert (record["project"], record["run_id"], record["issue"]) == ("sova", "7", "1749")

    @pytest.mark.parametrize("value", ["", "not json", "7", '{"project": "sova"}'])
    def test_without_a_usable_owner_the_turn_names_the_folder(
        self, monkeypatch: pytest.MonkeyPatch, value: str
    ) -> None:
        monkeypatch.setenv(CHECK_TURN_OWNER_ENV_KEY, value)
        assert TurnOwner.from_env() == TurnOwner(project=str(Path.cwd()))

    async def test_a_command_that_survives_sigkill_does_not_hold_the_turn_forever(self) -> None:
        stuck = MagicMock(pid=7, wait=asyncio.Event().wait)  # never exits
        loop = asyncio.get_running_loop()
        with (
            patch("asyncio.create_subprocess_exec", AsyncMock(return_value=stuck)),
            patch.object(loop, "add_signal_handler", side_effect=lambda _signal, stop: stop()),
            patch("sova.utils.process.ProcessTree.stop", AsyncMock(return_value=False)) as stop_tree,
            patch("sova.utils.process.psutil.Process", side_effect=psutil.NoSuchProcess(7)),
        ):
            code = await asyncio.wait_for(checks._run_attached(["stuck"], {}), timeout=10)
        assert code == 128 + signal.SIGKILL
        stop_tree.assert_awaited_once()

    async def test_a_cancelled_command_is_stopped_before_the_cancellation_goes_on(self, tmp_path: Path) -> None:
        """Ctrl-C cancels the coroutine, and the command ignores the SIGTERM it then gets."""
        pid_file = tmp_path / "pid"
        script = f"trap '' TERM; echo $$ > {pid_file}.tmp; mv {pid_file}.tmp {pid_file}; while :; do sleep 0.1; done"
        with patch.object(checks, "_STOP_GRACE_SECONDS", 0.2):
            task = asyncio.create_task(checks._run_attached(["sh", "-c", script], dict(os.environ)))
            while not pid_file.exists():
                await asyncio.sleep(0.02)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert not is_running(int(pid_file.read_text(encoding="utf-8")))

    @staticmethod
    def _terminated(tmp_path: Path, script: str) -> tuple[Result, list[bool]]:
        """Run *script* in the turn and send this process SIGTERM once it wrote a pid to ``{pid}``.

        Also returns whether that pid was alive when the turn was given back.
        """
        pid_file = tmp_path / "pid"

        def terminate_when_started() -> None:
            deadline = time.monotonic() + 20
            while not pid_file.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            os.kill(os.getpid(), signal.SIGTERM)

        alive_at_release: list[bool] = []

        def release(turn: CheckTurn) -> None:
            alive_at_release.append(is_running(int(pid_file.read_text(encoding="utf-8"))))
            release_check_turn(turn)

        # A run that ends before the signal arrives must not leave it to the test process's default handler.
        previous = signal.signal(signal.SIGTERM, lambda *_: None)
        sender = threading.Thread(target=terminate_when_started)
        sender.start()
        try:
            with patch.object(check_turn, "release_check_turn", release):
                result = runner.invoke(
                    app, ["checks", "turn", "--", "sh", "-c", script.replace("{pid}", str(pid_file))]
                )
        finally:
            sender.join()
            signal.signal(signal.SIGTERM, previous)
        return result, alive_at_release


@pytest.mark.skipif(shutil.which("make") is None, reason="needs make")
class TestCheckFastTurn:
    """`make check-fast` takes the turn only for a whole-suite run that a SOVA agent started."""

    @pytest.mark.parametrize(
        ("selected", "agent", "sova_has_turn", "expected"),
        [
            pytest.param("tests/", True, True, "turn pytest tests/", id="agent, whole suite"),
            pytest.param("tests/test_a.py", True, True, "pytest tests/test_a.py", id="agent, targeted"),
            pytest.param("tests/", False, True, "pytest tests/", id="person, whole suite"),
            pytest.param("tests/", True, False, "pytest tests/", id="agent, sova without the command"),
        ],
    )
    def test_who_takes_the_turn(
        self, tmp_path: Path, selected: str, agent: bool, sova_has_turn: bool, expected: str
    ) -> None:
        log = tmp_path / "log"
        stubs = {
            "python3": f"echo {selected}",
            "fake-pytest": f'echo "pytest $1" >> {log}',
            # `sova checks turn -- <command>`: note the turn, then run the command.
            "sova": (
                f'[ "$3" = "--help" ] && exit 0; shift 3; printf "turn " >> {log}; exec "$@"'
                if sova_has_turn
                else "exit 2"
            ),
        }
        for name, body in stubs.items():
            stub = tmp_path / name
            stub.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
            stub.chmod(0o755)
        env = {key: value for key, value in os.environ.items() if key not in ("SOVA_AGENT_RUN", "MAKEFLAGS")}
        env["PATH"] = f"{tmp_path}{os.pathsep}{env['PATH']}"
        if agent:
            env["SOVA_AGENT_RUN"] = "1"
        makefile = Path(__file__).resolve().parent.parent / "Makefile"
        result = subprocess.run(
            ["make", "-f", str(makefile), "-o", "lint", "check-fast", f"PYTEST={tmp_path / 'fake-pytest'}"],
            env=env,
            cwd=makefile.parent,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode == 0, result.stderr
        assert log.read_text(encoding="utf-8").strip() == expected
