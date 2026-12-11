"""The autouse isolation in tests/conftest.py: git location variables, agent CLIs, remote pushes, network (#1680)."""

from __future__ import annotations

import os
import socket
import subprocess
import tempfile
from pathlib import Path

import pytest

from sova.utils.env import GIT_LOCATION_VARS
from tests import conftest
from tests.conftest import (
    RealAgentSpawnError,
    RealGitPushError,
    RealNetworkError,
    _git_push,
    _is_loopback,
    _is_remote_url,
    _real_program_command,
)
from tests.process_fakes import git, init_git_project


class TestGitLocationEnv:
    def test_no_git_location_variable_reaches_a_test(self, request: pytest.FixtureRequest) -> None:
        # Autouse, so every test runs it: the test below proves what it does, this one that it is wired in.
        assert "_isolate_git_location_env" in request.fixturenames
        assert GIT_LOCATION_VARS.isdisjoint(os.environ)

    def test_an_exported_git_dir_no_longer_reaches_a_tests_git_calls(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Under a hook's GIT_DIR (`git rebase --exec`), a test's `git init --bare` turned that repository bare."""
        launching = init_git_project(tmp_path / "launching")
        for key in GIT_LOCATION_VARS:
            monkeypatch.setenv(key, str(launching / ".git"))
        monkeypatch.setenv("GIT_WORK_TREE", str(launching))

        conftest._strip_git_location_env(monkeypatch)
        subprocess.run(["git", "init", "-q", "--bare", str(tmp_path / "target.git")], check=True)

        assert git(launching, "config", "core.bare") == "false"
        assert (tmp_path / "target.git" / "HEAD").is_file()
        assert GIT_LOCATION_VARS.isdisjoint(os.environ)


def _stub(directory: Path, name: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    stub = directory / name
    stub.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    stub.chmod(0o755)
    return stub


class TestRealAgentCli:
    @pytest.mark.parametrize(
        ("args", "shell"),
        [
            (["claude", "-p", "hi"], False),
            (["codex", "exec", "hi"], False),
            (["env", "-i", "claude", "--version"], False),
            ("cd /tmp && codex exec hi", True),
        ],
    )
    def test_claude_and_codex_are_recognised(self, args: object, shell: bool) -> None:
        missing = {"PATH": "/nonexistent"}
        assert _real_program_command(args, shell=shell, env=missing, is_real=conftest._is_real_agent_cli) is not None

    def test_a_stub_first_on_path_is_not_the_real_one(self, tmp_path: Path) -> None:
        stub = _stub(tmp_path, "claude")

        assert subprocess.run([str(stub)], check=True).returncode == 0
        assert subprocess.run(["claude"], env={"PATH": str(tmp_path)}, check=True).returncode == 0

    def test_a_real_start_is_refused_and_recorded(self, _no_real_side_effects: list[str]) -> None:
        with pytest.raises(RealAgentSpawnError, match="real agent CLI"):
            subprocess.run(["codex", "exec", "hi"], env={"PATH": "/nonexistent"}, check=False)
        assert len(_no_real_side_effects) == 1
        _no_real_side_effects.clear()  # the deliberate call must not fail this test at teardown

    @pytest.mark.real_agent_spawn
    def test_the_marker_opts_in(self) -> None:
        assert conftest._agent_spawn_allowed is True


class TestGitPush:
    @pytest.mark.parametrize(
        ("argv", "expected"),
        [
            (["git", "push", "origin", "main"], ("origin", None)),
            (["git", "-C", "repo", "push", "-q", "-u", "origin"], ("origin", "repo")),
            (["git", "-c", "push.default=current", "push"], (None, None)),
            (["git", "push", "--repo", "https://github.com/o/r.git"], ("https://github.com/o/r.git", None)),
            (["git", "push", "-o", "ci.skip", "upstream", "HEAD"], ("upstream", None)),
            (["git", "pull", "origin"], None),
            (["git", "-C", "push"], None),
        ],
    )
    def test_git_push(self, argv: list[str], expected: tuple | None) -> None:
        assert _git_push(argv) == expected

    @pytest.mark.parametrize(
        ("url", "remote"),
        [
            ("https://github.com/o/r.git", True),
            ("git@github.com:o/r.git", True),
            ("ssh://git@github.com/o/r.git", True),
            ("/tmp/origin.git", False),
            ("../origin.git", False),
            ("file:///tmp/origin.git", False),
        ],
    )
    def test_is_remote_url(self, url: str, remote: bool) -> None:
        assert _is_remote_url(url) is remote

    def test_a_push_to_a_local_origin_runs(self, tmp_path: Path) -> None:
        root = init_git_project(tmp_path / "project")
        git(tmp_path, "init", "-q", "--bare", "origin.git")
        git(root, "remote", "add", "origin", str(tmp_path / "origin.git"))

        subprocess.run(["git", "push", "-q", "origin", "main"], cwd=root, check=True)

        assert git(tmp_path / "origin.git", "rev-parse", "main") == git(root, "rev-parse", "main")

    def test_a_push_to_a_remote_is_refused_and_recorded(self, tmp_path: Path, _no_real_side_effects: list[str]) -> None:
        root = init_git_project(tmp_path / "project")
        git(root, "remote", "add", "origin", "https://github.com/example/never.git")

        with pytest.raises(RealGitPushError, match="github.com"):
            subprocess.run(["git", "push", "-q"], cwd=root, check=False)
        assert len(_no_real_side_effects) == 1
        _no_real_side_effects.clear()  # the deliberate call must not fail this test at teardown

    @pytest.mark.real_git_push
    def test_the_marker_opts_in(self) -> None:
        assert conftest._git_push_allowed is True


class TestNetwork:
    @pytest.mark.parametrize(
        ("address", "loopback"),
        [
            (("127.0.0.1", 80), True),
            (("::1", 80, 0, 0), True),
            (("localhost", 80), True),
            (("0.0.0.0", 80), True),
            (("::ffff:127.0.0.1", 80, 0, 0), True),
            (("192.0.2.1", 443), False),
            (("2001:db8::1", 443, 0, 0), False),
            (("api.github.com", 443), False),
        ],
    )
    def test_is_loopback(self, address: tuple, loopback: bool) -> None:
        assert _is_loopback(address) is loopback

    def test_a_non_loopback_connection_is_refused_and_recorded(self, _no_real_side_effects: list[str]) -> None:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock, pytest.raises(RealNetworkError):
            sock.connect(("192.0.2.1", 443))
        assert len(_no_real_side_effects) == 1
        _no_real_side_effects.clear()  # the deliberate call must not fail this test at teardown

    def test_loopback_and_unix_sockets_connect(self) -> None:
        with socket.create_server(("127.0.0.1", 0)) as server, socket.create_connection(server.getsockname()):
            pass
        # A short directory: tmp_path is longer than an AF_UNIX path may be on macOS.
        with (
            tempfile.TemporaryDirectory(dir="/tmp") as directory,
            socket.socket(socket.AF_UNIX) as server,
            socket.socket(socket.AF_UNIX) as client,
        ):
            path = os.path.join(directory, "s")
            server.bind(path)
            server.listen()
            client.connect(path)

    @pytest.mark.real_network
    def test_the_marker_opts_in(self) -> None:
        assert conftest._network_allowed is True
