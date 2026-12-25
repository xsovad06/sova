"""The autouse isolation in tests/conftest.py: git location variables, agent CLIs, pushes, network, leaks (#1680)."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import tempfile
import textwrap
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
    skip_in_agent_sandbox,
)
from tests.process_fakes import NO_BACKGROUND_MAINTENANCE, git, init_git_project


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


class TestCommitSigning:
    @pytest.mark.parametrize("extra", [{}, NO_BACKGROUND_MAINTENANCE], ids=["every test", "a fake helper's call"])
    def test_no_test_commit_asks_for_the_operators_key(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra: dict[str, str]
    ) -> None:
        """A machine that signs globally, with a key nothing here can read (#1766)."""
        repo = init_git_project(tmp_path / "repo")
        operator = tmp_path / "gitconfig"
        operator.write_text(
            "[commit]\n\tgpgsign = true\n[tag]\n\tgpgsign = true\n[gpg]\n\tformat = ssh\n"
            f"[user]\n\tsigningkey = {tmp_path / 'unreadable'}\n",
            encoding="utf-8",
        )
        monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(operator))

        # Not git(): that helper replaces the whole environment, the operator's config included.
        for args in (("commit", "-q", "--allow-empty", "-m", "unsigned"), ("tag", "-a", "v1", "-m", "unsigned")):
            subprocess.run(["git", *args], cwd=repo, check=True, env={**os.environ, **extra})

        assert "gpgsig" not in git(repo, "cat-file", "-p", "HEAD")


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

    @pytest.mark.parametrize(
        ("args", "shell"),
        [
            (["env", "PATH=/nonexistent", "codex", "exec", "hi"], False),
            ("PATH=/nonexistent codex exec hi", True),
            ("PATH=/nonexistent; codex exec hi", True),
            ("export PATH=/nonexistent; codex exec hi", True),
        ],
    )
    def test_a_path_the_command_sets_decides_which_cli_it_starts(
        self, tmp_path: Path, args: object, shell: bool, _no_real_side_effects: list[str]
    ) -> None:
        """A stub first on the caller's PATH proves nothing when the command looks the CLI up on another PATH."""
        _stub(tmp_path, "codex")

        with pytest.raises(RealAgentSpawnError, match="real agent CLI"):
            subprocess.run(args, shell=shell, env={"PATH": f"{tmp_path}:/usr/bin:/bin"}, check=False)
        assert len(_no_real_side_effects) == 1
        _no_real_side_effects.clear()  # the deliberate call must not fail this test at teardown

    def test_a_path_that_puts_a_stub_first_still_runs_it(self, tmp_path: Path) -> None:
        _stub(tmp_path, "codex")

        assert subprocess.run(["env", f"PATH={tmp_path}", "codex"], check=True).returncode == 0
        assert subprocess.run(f"PATH={tmp_path}; codex", shell=True, check=True).returncode == 0

    @pytest.mark.real_agent_spawn
    def test_the_marker_opts_in(self) -> None:
        assert conftest._agent_spawn_allowed is True


class TestGitPush:
    @pytest.mark.parametrize(
        ("argv", "expected"),
        [
            (["git", "push", "origin", "main"], ("origin", ())),
            (["git", "-C", "repo", "push", "-q", "-u", "origin"], ("origin", ("-C", "repo"))),
            (["git", "-c", "push.default=current", "push"], (None, ("-c", "push.default=current"))),
            (["git", "--git-dir=x/.git", "push", "origin"], ("origin", ("--git-dir=x/.git",))),
            (["git", "push", "--repo", "https://github.com/o/r.git"], ("https://github.com/o/r.git", ())),
            (["git", "push", "-o", "ci.skip", "upstream", "HEAD"], ("upstream", ())),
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

    def test_a_pushurl_set_on_the_command_line_is_refused(
        self, tmp_path: Path, _no_real_side_effects: list[str]
    ) -> None:
        """``-c remote.origin.pushurl=...`` before ``push`` changes where it goes, so the lookup must see it too."""
        root = init_git_project(tmp_path / "project")
        git(tmp_path, "init", "-q", "--bare", "origin.git")
        git(root, "remote", "add", "origin", str(tmp_path / "origin.git"))
        pushurl = "remote.origin.pushurl=https://github.com/example/never.git"

        with pytest.raises(RealGitPushError, match="github.com"):
            subprocess.run(["git", "-c", pushurl, "push", "-q", "origin", "main"], cwd=root, check=False)
        assert len(_no_real_side_effects) == 1
        _no_real_side_effects.clear()  # the deliberate call must not fail this test at teardown

    def test_an_argument_free_push_checks_only_the_remote_git_selects(self, tmp_path: Path) -> None:
        """A remote the push does not use is no reason to refuse it."""
        root = init_git_project(tmp_path / "project")
        git(tmp_path, "init", "-q", "--bare", "origin.git")
        git(root, "remote", "add", "origin", str(tmp_path / "origin.git"))
        git(root, "remote", "add", "upstream", "https://github.com/example/never.git")
        git(root, "config", "remote.pushDefault", "origin")

        subprocess.run(["git", "push", "-q", "origin", "main"], cwd=root, check=True)  # creates origin's main
        git(root, "commit", "-q", "--allow-empty", "-m", "second")
        git(root, "branch", "-q", "--set-upstream-to=origin/main")
        subprocess.run(["git", "push", "-q"], cwd=root, check=True)

        assert git(tmp_path / "origin.git", "rev-parse", "main") == git(root, "rev-parse", "main")

    def test_a_remote_name_the_lookup_cannot_resolve_is_refused(
        self, tmp_path: Path, _no_real_side_effects: list[str]
    ) -> None:
        """A shell that runs ``cd`` before the push looks the name up in the wrong directory: fail closed."""
        root = init_git_project(tmp_path / "project")
        git(root, "remote", "add", "origin", "https://github.com/example/never.git")
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()

        with pytest.raises(RealGitPushError, match="unresolved remote 'origin'"):
            subprocess.run(["sh", "-c", f"cd {root} && git push -q origin main"], cwd=elsewhere, check=False)
        assert len(_no_real_side_effects) == 1
        _no_real_side_effects.clear()  # the deliberate call must not fail this test at teardown

    def test_a_literal_path_that_git_rewrites_to_a_remote_is_refused(
        self, tmp_path: Path, _no_real_side_effects: list[str]
    ) -> None:
        """``url.<base>.pushInsteadOf`` turns an existing local path into a remote destination."""
        root = init_git_project(tmp_path / "project")
        git(tmp_path, "init", "-q", "--bare", "origin.git")
        git(root, "config", "url.https://github.com/example/.pushInsteadOf", f"{tmp_path}/")

        with pytest.raises(RealGitPushError, match="github.com/example/origin.git"):
            subprocess.run(["git", "push", "-q", str(tmp_path / "origin.git"), "main"], cwd=root, check=False)
        assert len(_no_real_side_effects) == 1
        _no_real_side_effects.clear()  # the deliberate call must not fail this test at teardown

    def test_a_literal_local_path_with_no_rewrite_runs(self, tmp_path: Path) -> None:
        root = init_git_project(tmp_path / "project")
        git(tmp_path, "init", "-q", "--bare", "origin.git")
        git(root, "config", "url.https://github.com/example/.insteadOf", "/nowhere/")

        subprocess.run(["git", "push", "-q", str(tmp_path / "origin.git"), "main"], cwd=root, check=True)

        assert git(tmp_path / "origin.git", "rev-parse", "main") == git(root, "rev-parse", "main")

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

    @skip_in_agent_sandbox("a local port and a Unix socket")
    def test_loopback_and_unix_sockets_connect(self) -> None:
        with (
            socket.create_server(("127.0.0.1", 0)) as server,
            socket.create_connection(server.getsockname()) as client,
        ):
            client.sendall(b"tcp")
            accepted, _ = server.accept()
            with accepted:
                assert accepted.recv(3) == b"tcp"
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
            client.sendall(b"unix")
            accepted, _ = server.accept()
            with accepted:
                assert accepted.recv(4) == b"unix"

    @pytest.mark.real_network
    def test_the_marker_opts_in(self) -> None:
        assert conftest._network_allowed is True


# A socket, because sqlite3 warns about an unclosed connection only from Python 3.13 on.
_LEAK_HELPERS = """
import gc, socket, sys

import pytest

gc.disable()  # only the fixtures collect, so the blame does not depend on timing


class Leak:
    \"\"\"An open connection in a reference cycle, which only the garbage collector frees.\"\"\"

    def __init__(self):
        self.me, self.connection = self, socket.socket()
"""


class TestLeakedConnectionOnCi:
    def test_a_leak_fails_its_module_or_the_workers_last_test(
        self, pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Leaks on purpose in a subprocess with ``CI`` set, so the real fixtures collect each leak (#1745)."""
        pytester.syspathinsert(Path(__file__).resolve().parent.parent)
        # pytester's throwaway HOME hides user site-packages from the subprocess.
        monkeypatch.setenv("PYTHONPATH", os.pathsep.join(p for p in sys.path if p))
        monkeypatch.setenv("CI", "true")
        pytester.makeini("[pytest]\nasyncio_default_fixture_loop_scope = function\nfilterwarnings = error\n")
        modules = {
            "test_body": """
                def test_leaks(): Leak()
                def test_last(): pass
            """,
            # A collection during the test ages the leak past the per-test one.
            "test_aged": """
                def test_leaks():
                    leak = Leak()
                    gc.collect()
                def test_last(): pass
            """,
            "test_fixture": """
                @pytest.fixture(scope="module")
                def app():
                    leak = Leak()
                    yield
                def test_first(app): pass
                def test_last(app): pass
            """,
            "test_fixture_value": """
                @pytest.fixture(scope="module")
                def app(): return Leak()
                def test_first(app): pass
                def test_last(app): pass
            """,
            # A list built at import is frozen, so the module's collection sees neither it nor what it holds.
            "test_frozen_holder": """
                HOLDERS = [[]]
                def test_leaks():
                    holder = HOLDERS.pop()
                    holder += [holder, socket.socket()]
                def test_last(): pass
            """,
            "test_outlives_its_module": """
                def test_leaks(): sys.leak = Leak()
                def test_last(): pass
            """,
            "test_drops_it_later": """
                def test_first(): del sys.leak
                def test_last(): pass
            """,
        }
        for name, body in modules.items():
            pytester.makepyfile(**{name: _LEAK_HELPERS + textwrap.dedent(body)})

        result = pytester.runpytest_subprocess("-p", "tests.conftest", *(f"{name}.py" for name in modules))

        result.assert_outcomes(passed=14, errors=5)
        assert [line.split()[1] for line in result.outlines if line.startswith("ERROR ")] == [
            "test_body.py::test_leaks",
            "test_aged.py::test_last",
            "test_fixture.py::test_last",
            "test_fixture_value.py::test_last",
            "test_drops_it_later.py::test_last",
        ]
        # Only the worker's last collection sees the last two leaks, so its last test reports both.
        result.stdout.fnmatch_lines(["*multiple unraisable exception warnings (2 sub-exceptions)*"])
