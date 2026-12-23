"""The autouse guard in tests/conftest.py that refuses to start a real gh process (#1425)."""

from __future__ import annotations

import asyncio
import os
import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest

from tests import conftest
from tests.conftest import RealGhCallError, _real_gh_command


class TestRealGhCommand:
    @pytest.mark.parametrize(
        ("args", "shell"),
        [
            (["gh", "issue", "edit", "1", "--add-label", "agent:in-review"], False),
            (("gh", "pr", "view", "5"), False),
            (["sh", "-c", "gh issue view 1"], False),
            (["bash", "-c", "cd /tmp && gh pr list"], False),
            (["/bin/sh", "-c", "GH_TOKEN=x gh api user"], False),
            ("gh issue list", True),
            ("echo start; gh issue list | head", True),
            ("out=$(gh pr view 1)", True),
            (["bash", "-c", '"gh" issue edit 42 --add-label agent:in-review'], False),
            (["sh", "-c", "g\\h issue list"], False),
            (["sh", "-ec", "gh issue list"], False),
            (["bash", "-xc", "true; gh pr view 1"], False),
            (["bash", "-o", "pipefail", "-c", "gh pr list | head"], False),
            (["bash", "-euo", "pipefail", "-c", "gh pr list"], False),
            (["bash", "-ceo", "pipefail", "gh pr list"], False),
            (["bash", "+O", "extglob", "-c", "gh pr list"], False),
            (["bash", "--rcfile", "rc.sh", "-c", "gh pr list"], False),
            (["bash", "--norc", "--init-file", "init.sh", "-c", "gh pr list"], False),
            ('echo "$(gh pr view 1)"', True),
            ("echo `gh pr view 1`", True),
            ("if gh auth status; then echo ok; fi", True),
            ("echo hi >&2 && gh issue list", True),
            (["env", "gh", "pr", "view"], False),
            (["env", "-i", "GH_TOKEN=x", "gh", "pr", "view"], False),
            (["env", "-u", "GH_TOKEN", "gh", "pr", "view"], False),
            (["timeout", "5", "gh", "issue", "list"], False),
            (["timeout", "-k", "1", "30", "gh", "issue", "list"], False),
            (["nohup", "gh", "issue", "list"], False),
            (["rtk", "gh", "pr", "view"], False),
            (["rtk", "proxy", "gh", "pr", "view"], False),
            (["xargs", "-n", "1", "gh", "issue", "close"], False),
            (["/usr/bin/env", "bash", "-c", "gh issue list"], False),
            (["sh", "-c", "bash -c 'gh pr view 1'"], False),
            ("env -i timeout 5 gh issue list", True),
            ("nohup gh issue list &", True),
            ("exec gh pr view", True),
            (["env", "-S", "gh pr view 1"], False),
            (["env", "-i", "--split-string", "GH_TOKEN=x gh pr view 1"], False),
            (["sudo", "-u", "root", "gh", "pr", "view"], False),
            (["stdbuf", "-o", "L", "gh", "pr", "list"], False),
            (["caffeinate", "-t", "5", "gh", "pr", "list"], False),
            ("env -S 'gh pr view 1'", True),
        ],
    )
    def test_gh_is_recognised(self, args: object, shell: bool) -> None:
        assert _real_gh_command(args, shell=shell, env=None) is not None

    @pytest.mark.parametrize(
        ("args", "shell"),
        [
            (["git", "commit", "-m", "use gh pr view"], False),
            (["sh", "-c", "echo gh"], False),
            (["ghost", "run"], False),
            ("git log --grep gh", True),
            (["sh", "-c", "printf '%s\\n' 'example; gh issue list '"], False),
            ("echo '$(gh pr view 1)'", True),
            ("echo done # gh issue list", True),
            (["sh", "-e", "script.sh", "gh"], False),
            (["bash", "-euo", "pipefail", "script.sh", "gh"], False),
            (["bash", "--rcfile", "gh", "script.sh"], False),
            ([], False),
            (["env", "GH_TOKEN=x", "git", "push"], False),
            (["timeout", "5", "git", "fetch"], False),
            (["rtk", "gain"], False),
            ("command -v gh", True),
            (["env", "-S", "git log"], False),
            (["sudo", "-u", "gh", "git", "status"], False),
            ("echo $(timeout 5 git log)", True),
        ],
    )
    def test_other_commands_pass(self, args: object, shell: bool) -> None:
        assert _real_gh_command(args, shell=shell, env=None) is None

    def test_a_stub_gh_first_on_path_is_not_the_real_one(self, tmp_path: Path) -> None:
        stub = tmp_path / "gh"
        stub.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        stub.chmod(0o755)

        assert _real_gh_command(["gh", "pr", "view"], shell=False, env={"PATH": str(tmp_path)}) is None
        assert _real_gh_command([str(stub), "pr", "view"], shell=False, env=None) is None

    def test_on_a_machine_without_gh_only_an_unresolvable_gh_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stub = tmp_path / "gh"
        stub.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        stub.chmod(0o755)
        monkeypatch.setattr("tests.conftest._REAL_GH", None)

        assert _real_gh_command(["gh", "pr", "view"], shell=False, env={"PATH": str(tmp_path)}) is None
        assert _real_gh_command(["gh", "pr", "view"], shell=False, env={"PATH": str(tmp_path / "none")}) is not None


@pytest.mark.parametrize(
    "start",
    [
        lambda: subprocess.run(["gh", "issue", "list"], check=False),
        lambda: subprocess.run("true && gh issue list", shell=True, check=False),
    ],
    ids=["argv", "shell"],
)
def test_the_guard_refuses_a_real_gh_process(start: Callable[[], object], _no_real_gh: list[str]) -> None:
    with pytest.raises(RealGhCallError, match="gh issue list"):
        start()
    assert len(_no_real_gh) == 1
    _no_real_gh.clear()  # the deliberate call must not fail this test at teardown


@pytest.mark.parametrize(
    "start",
    [
        lambda: subprocess.run(["anything", "issue", "list"], executable="gh", check=False),
        # bufsize, executable, stdin, stdout, stderr, preexec_fn, close_fds, then shell
        lambda: subprocess.Popen("true && gh issue list", -1, None, None, None, None, None, True, True),
        lambda: os.system("gh issue list"),
        lambda: os.posix_spawnp("gh", ["gh", "issue", "list"], dict(os.environ)),
    ],
    ids=["executable", "positional-shell", "os-system", "posix-spawnp"],
)
def test_the_guard_covers_every_way_to_start_gh(start: Callable[[], object], _no_real_gh: list[str]) -> None:
    with pytest.raises(RealGhCallError):
        start()
    assert len(_no_real_gh) == 1
    _no_real_gh.clear()  # the deliberate call must not fail this test at teardown


async def test_the_guard_covers_asyncio_subprocesses(_no_real_gh: list[str]) -> None:
    with pytest.raises(RealGhCallError):
        await asyncio.create_subprocess_exec("gh", "pr", "view", "1")
    _no_real_gh.clear()


def test_the_guard_is_installed_for_the_whole_session() -> None:
    """Patched once in pytest_configure, so a leaked task or thread is refused between tests too."""
    assert subprocess.Popen.__init__ is conftest._guarded_popen_init


def test_a_gh_start_outside_any_test_is_refused_and_recorded(monkeypatch: pytest.MonkeyPatch) -> None:
    """Between two tests the refusal lands in the stray list, which the next test's teardown fails on."""
    monkeypatch.setattr(conftest, "_gh_attempts", conftest._STRAY_GH_ATTEMPTS)
    try:
        with pytest.raises(RealGhCallError):
            subprocess.run(["gh", "issue", "list"], check=False)
        assert [attempt.split(" (from ")[0] for attempt in conftest._STRAY_GH_ATTEMPTS] == ["gh issue list"]
    finally:
        conftest._STRAY_GH_ATTEMPTS.clear()  # the deliberate call must not fail this test at teardown


def test_the_guard_lets_other_commands_run() -> None:
    assert subprocess.run(["git", "--version"], capture_output=True, check=True).returncode == 0


class TestSessionProblemsUnderXdist:
    """A worker's print and exitstatus never reach the xdist controller, so it hands problems over (#1425)."""

    @staticmethod
    def _session(workeroutput: dict | None) -> object:
        class _Config:
            pass

        class _Session:
            exitstatus = 0

        session = _Session()
        session.config = _Config()
        if workeroutput is not None:
            session.config.workeroutput = workeroutput
        return session

    def test_a_worker_hands_a_stray_gh_start_to_the_controller(self) -> None:
        output: dict = {}
        session = self._session(output)
        conftest._STRAY_GH_ATTEMPTS.append("gh issue list")
        try:
            conftest.pytest_sessionfinish(session, 0)
        finally:
            conftest._STRAY_GH_ATTEMPTS.clear()  # the staged attempt must not fail this test at teardown

        assert output[conftest._WORKER_PROBLEMS_KEY] == [
            "A real gh process was started outside any test: gh issue list"
        ]
        assert session.exitstatus == 0  # the controller fails the run, not the worker

    def test_the_controller_fails_the_run_on_a_worker_problem(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.setattr(conftest, "_controller_problems", [])
        node = type("Node", (), {"workeroutput": {conftest._WORKER_PROBLEMS_KEY: ["worker saw a stray gh"]}})()
        conftest.pytest_testnodedown(node, None)
        session = self._session(None)

        conftest.pytest_sessionfinish(session, 0)

        assert session.exitstatus == 1
        assert "worker saw a stray gh" in capsys.readouterr().out

    @pytest.mark.parametrize("problems", [["worker saw a stray gh"], []])
    def test_the_controller_caches_problems_even_when_a_test_already_failed(
        self, monkeypatch: pytest.MonkeyPatch, problems: list[str]
    ) -> None:
        monkeypatch.setattr(conftest, "_controller_problems", problems)
        cached: dict = {}
        session = self._session(None)
        session.config.cache = type("Cache", (), {"set": staticmethod(cached.__setitem__)})()

        conftest.pytest_sessionfinish(session, 1)

        assert cached == ({"sova/session_problems": problems} if problems else {})

    def test_a_clean_session_keeps_its_exit_status(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(conftest, "_controller_problems", [])
        session = self._session(None)

        conftest.pytest_sessionfinish(session, 0)

        assert session.exitstatus == 0
