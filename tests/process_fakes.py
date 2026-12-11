"""Fakes for the process boundary: an agent runtime, its process, a ``gh`` stub on PATH and a real git project.

Behavioural tests fake only what crosses the process boundary (the coding agent, ``gh``) and run everything
between that and the test against real code, a real temporary git repository and a real SQLite database. The
fixtures that hand these out are ``fake_runtime``, ``fake_gh`` and ``git_project`` in ``tests/conftest.py``.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
from collections.abc import AsyncIterator, Callable
from decimal import Decimal
from pathlib import Path
from typing import Any

from sova.ipc.control import TerminationRecord
from sova.ipc.runtime import AgentRuntime
from sova.llm.models import LLMResult, StreamEvent
from sova.llm.provider import LLMProvider


class FakeAgentProcess:
    """An agent process that stays alive until ``finish()`` or ``stop()``, so no finalizer runs mid-test."""

    def __init__(self, pid: int = 9999, exit_code: int = 0) -> None:
        self.pid = pid
        self.returncode: int | None = None
        self._exit_code = exit_code
        self._done = asyncio.Event()
        self.stop_calls: list[dict[str, str]] = []
        # Set by stop(), as the real process wrapper does; the finalizer reads it to tell a stop from a crash.
        self.termination_record: TerminationRecord | None = None

    @property
    def is_running(self) -> bool:
        # As the real wrapper: the finalizer's cancellation handler reads it (#1680).
        return self.returncode is None

    @property
    def _proc(self) -> FakeAgentProcess:
        # The finalizer's cancellation handler terminates, waits on and kills the child through ``_proc``.
        return self

    def terminate(self) -> None:
        self.finish()

    def kill(self) -> None:
        self.finish()

    async def stdout_lines(self) -> AsyncIterator[str]:
        await self._done.wait()
        for line in ():
            yield line

    async def stderr_lines(self) -> AsyncIterator[str]:
        await self._done.wait()
        for line in ():
            yield line

    async def wait(self) -> int:
        await self._done.wait()
        return self._exit_code

    def finish(self, exit_code: int | None = None) -> None:
        if exit_code is not None:
            self._exit_code = exit_code
        self.returncode = self._exit_code
        self._done.set()

    async def stop(self, timeout: float = 10.0, *, cause: str = "", requester: str = "") -> None:
        self.stop_calls.append({"cause": cause, "requester": requester})
        self.termination_record = TerminationRecord(cause=cause, requester=requester, signal=int(signal.SIGTERM))
        self.finish()


class FakeAgentRuntime(AgentRuntime):
    """The one ``AgentRuntime`` double: records each ``spawn()`` and returns a ``FakeAgentProcess``."""

    def __init__(self, *, pid: int = 9999) -> None:
        super().__init__()
        self.pid = pid
        self.spawn_calls: list[dict[str, Any]] = []
        self.processes: list[FakeAgentProcess] = []

    @property
    def name(self) -> str:
        return "fake"

    async def spawn(self, prompt: str, cwd: str | Path, **kwargs: Any) -> FakeAgentProcess:  # type: ignore[override]
        self.spawn_calls.append({"prompt": prompt, "cwd": Path(cwd), **kwargs})
        process = FakeAgentProcess(pid=self.pid)
        self.processes.append(process)
        return process

    def parse_output(self, line: str) -> StreamEvent | None:
        return StreamEvent(type="content", text=line) if line.strip() else None

    async def check_available(self) -> tuple[bool, str]:
        return True, "fake runtime"

    @property
    def last_spawn(self) -> dict[str, Any]:
        return self.spawn_calls[-1]


class FakeLLMProvider(LLMProvider):
    """The text-only provider boundary: records each prompt and answers with a fixed result."""

    def __init__(self, *, text: str = "ok", cost_usd: str = "0.0123") -> None:
        self.text = text
        self.cost_usd = Decimal(cost_usd)
        self.calls: list[dict[str, Any]] = []

    async def invoke(self, prompt: str, **kwargs: Any) -> LLMResult:  # type: ignore[override]
        self.calls.append({"prompt": prompt, **kwargs})
        return LLMResult(text=self.text, model=kwargs.get("model") or "fake-model", cost_usd=self.cost_usd)

    async def invoke_streaming(self, prompt: str, **kwargs: Any) -> AsyncIterator[StreamEvent]:  # type: ignore[override]
        for event in ():
            yield event

    async def check_available(self) -> tuple[bool, str]:
        return True, "fake provider"


_GH_STUB = textwrap.dedent(
    """\
    #!{python}
    import json, sys, time
    from pathlib import Path

    state = Path({state_dir!r})
    args = sys.argv[1:]
    with (state / "calls.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps(args) + "\\n")
    # Only a call that names stdin as its input reads it: a bare read would block on an inherited terminal.
    if "--input" in args and args[args.index("--input") + 1 :][:1] == ["-"]:
        with (state / "stdin.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps({{"args": args, "stdin": sys.stdin.read()}}) + "\\n")
    joined = " ".join(args)
    for rule in json.loads((state / "rules.json").read_text(encoding="utf-8")):
        if all(part in joined for part in rule["match"]):
            time.sleep(rule["delay"])
            sys.stdout.write(rule["stdout"])
            sys.stderr.write(rule["stderr"])
            sys.exit(rule["returncode"])
    sys.stderr.write("fake gh: no response scripted for: " + joined + "\\n")
    sys.exit(1)
    """
)


class FakeGh:
    """A ``gh`` executable on PATH that answers from scripted rules and records every call.

    A rule matches when every ``match`` substring is in the space-joined argument list; the first
    rule added wins. A call no rule matches exits 1 with a message naming it, so a command that
    reaches for a call the test did not script fails visibly.
    """

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self._rules: list[dict[str, Any]] = []
        directory.mkdir(parents=True, exist_ok=True)
        script = directory / "gh"
        script.write_text(_GH_STUB.format(python=sys.executable, state_dir=str(directory)), encoding="utf-8")
        script.chmod(0o755)
        (directory / "calls.jsonl").write_text("", encoding="utf-8")
        (directory / "stdin.jsonl").write_text("", encoding="utf-8")
        self._flush()

    def _flush(self) -> None:
        (self.directory / "rules.json").write_text(json.dumps(self._rules), encoding="utf-8")

    def reset(self) -> None:
        """Drop every scripted response (the recorded calls stay), so a test can script a later state of GitHub."""
        self._rules = []
        self._flush()

    def respond(self, *match: str, stdout: str = "", stderr: str = "", returncode: int = 0, delay: float = 0.0) -> None:
        self._rules.append(
            {"match": list(match), "stdout": stdout, "stderr": stderr, "returncode": returncode, "delay": delay}
        )
        self._flush()

    def respond_json(self, *match: str, payload: Any) -> None:
        self.respond(*match, stdout=json.dumps(payload))

    def call_count(self, *parts: str) -> int:
        return sum(1 for call in self.calls if all(part in " ".join(call) for part in parts))

    @property
    def calls(self) -> list[list[str]]:
        text = (self.directory / "calls.jsonl").read_text(encoding="utf-8")
        return [json.loads(line) for line in text.splitlines() if line]

    def called_with(self, *parts: str) -> bool:
        return any(all(part in " ".join(call) for part in parts) for call in self.calls)

    def inputs(self, *parts: str) -> list[str]:
        """What each ``--input -`` call whose arguments contain every one of *parts* read from stdin, in order."""
        text = (self.directory / "stdin.jsonl").read_text(encoding="utf-8")
        entries = [json.loads(line) for line in text.splitlines() if line]
        return [entry["stdin"] for entry in entries if all(part in " ".join(entry["args"]) for part in parts)]


# Auto gc and `git maintenance run --auto` fork a detached process that can still be writing into a test repository
# while pytest removes it, or race the next git call for its lock (#1680). Every git call a fake helper or the
# invariant tests make passes this; a helper that hands its repository to code under test also writes it into the
# repository's own config (``disable_background_maintenance``), which that code's git calls read.
NO_BACKGROUND_MAINTENANCE = {
    "GIT_CONFIG_COUNT": "2",
    "GIT_CONFIG_KEY_0": "gc.auto",
    "GIT_CONFIG_VALUE_0": "0",
    "GIT_CONFIG_KEY_1": "maintenance.auto",
    "GIT_CONFIG_VALUE_1": "false",
}


def disable_background_maintenance(repo: Path) -> None:
    """Write ``gc.auto=0`` and ``maintenance.auto=false`` into *repo*'s own config."""
    git(repo, "config", "gc.auto", "0")
    git(repo, "config", "maintenance.auto", "false")


def add_origin(root: Path, bare: Path) -> Path:
    """Give *root* a real bare ``origin`` with ``main`` pushed, and return the bare repository's path."""
    git(root.parent, "init", "-q", "--bare", "-b", "main", str(bare))
    git(root, "remote", "add", "origin", str(bare))
    git(root, "push", "-q", "-u", "origin", "main")
    return bare


def send_signal_when(sig: signal.Signals, condition: Callable[[], bool], *, timeout: float = 20.0) -> threading.Event:
    """Deliver *sig* to this process once *condition()* holds, from a daemon thread; set the event to cancel.

    For a test that drives a command which only ends on a signal (`sova watch` on SIGINT, `sova run` on
    SIGTERM). The caller's *condition* must be true only after the command has installed its own handler,
    because a signal that arrives earlier takes the default action and ends the test run (`sova watch` has no
    handler of its own: it relies on asyncio turning SIGINT into a cancellation, so it needs the inherited
    SIGINT handler to be Python's default). Gives up quietly
    after *timeout* seconds, so a command that never reaches the condition fails on its own assertions.
    """
    cancelled = threading.Event()

    def poll() -> None:
        deadline = time.monotonic() + timeout
        while not cancelled.is_set() and time.monotonic() < deadline:
            if condition():
                os.kill(os.getpid(), sig)
                return
            time.sleep(0.02)

    threading.Thread(target=poll, daemon=True).start()
    return cancelled


def git(cwd: Path, *args: str) -> str:
    """Run a real git command in *cwd*, failing the test on a non-zero exit."""
    result = subprocess.run(
        ["git", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
        env={
            "PATH": os.environ["PATH"],
            "HOME": str(cwd),
            "GIT_AUTHOR_NAME": "Test",
            "GIT_AUTHOR_EMAIL": "test@example.com",
            "GIT_COMMITTER_NAME": "Test",
            "GIT_COMMITTER_EMAIL": "test@example.com",
            "GIT_CONFIG_GLOBAL": "/dev/null",
            "GIT_CONFIG_SYSTEM": "/dev/null",
            **NO_BACKGROUND_MAINTENANCE,
        },
    )
    return result.stdout.strip()


def init_git_project(root: Path) -> Path:
    """Create a real git repository with one commit on ``main`` and return its root."""
    root.mkdir(parents=True, exist_ok=True)
    git(root, "init", "-q", "-b", "main")
    # Repo-local identity: commands under test run git in-process (a rebase needs a committer) and CI runners
    # have no global user.name/user.email, unlike a developer machine.
    git(root, "config", "user.name", "Test")
    git(root, "config", "user.email", "test@example.com")
    disable_background_maintenance(root)
    (root / "README.md").write_text("# project\n", encoding="utf-8")
    git(root, "add", "README.md")
    git(root, "commit", "-q", "-m", "chore(docs): initial commit")
    return root


def _commit_file(cwd: Path, name: str) -> None:
    (cwd / name).write_text(f"{name}\n", encoding="utf-8")
    git(cwd, "add", name)
    git(cwd, "commit", "-q", "-m", f"chore(core): {name}")


def init_pr_repo(tmp_path: Path) -> Path:
    """A project on ``main`` pushed to a bare ``origin``, with PR branches ``feat/old`` and ``feat/new`` (one commit
    each) and ``feat/empty`` (none of its own), for the PR checkout checks of issue #1666. Returns the project."""
    project = tmp_path / "project"
    project.mkdir()
    git(project, "init", "-q", "-b", "main")
    # Repo-local config: SOVA runs git in-process with the real environment.
    git(project, "config", "user.email", "test@example.com")
    git(project, "config", "user.name", "Test User")
    git(project, "config", "commit.gpgsign", "false")
    git(project, "config", "core.hooksPath", "/dev/null")
    disable_background_maintenance(project)
    _commit_file(project, "base.txt")
    for branch in ("feat/old", "feat/new"):
        git(project, "checkout", "-q", "-b", branch, "main")
        _commit_file(project, f"{branch.split('/')[1]}.txt")
    git(project, "branch", "feat/empty", "main")
    git(project, "checkout", "-q", "main")
    git(tmp_path, "init", "-q", "--bare", "origin.git")
    git(project, "remote", "add", "origin", str(tmp_path / "origin.git"))
    git(project, "push", "-q", "origin", "main", "feat/old", "feat/new", "feat/empty")
    return project


def add_worktree(project: Path, name: str, branch: str) -> Path:
    """Check the existing *branch* out into ``.claude/worktrees/<name>`` and return its path."""
    path = project / ".claude" / "worktrees" / name
    git(project, "worktree", "add", "-q", str(path), branch)
    return path


def add_issue_worktree(root: Path, issue: str, branch: str) -> Path:
    """Create the real worktree ``.claude/worktrees/<issue>`` on a new *branch* and return its path.

    Like a real PR checkout, the branch carries a commit ahead of ``origin/main`` (recorded from ``main``), so the
    pre-spawn PR checkout check (issue #1666) accepts it.
    """
    worktree = root / ".claude" / "worktrees" / issue
    git(root, "update-ref", "refs/remotes/origin/main", "main")
    git(root, "worktree", "add", "-q", "-b", branch, str(worktree))
    (worktree / f"{issue}.txt").write_text("work\n", encoding="utf-8")
    git(worktree, "add", f"{issue}.txt")
    git(worktree, "commit", "-q", "-m", f"feat(core): work on {issue}")
    _push_branch(root, branch)
    return worktree


def _push_branch(root: Path, branch: str) -> None:
    """Push *branch* to ``origin`` (a bare repository beside the project when it has none), as a real PR's is."""
    remotes = git(root, "remote").split()
    if "origin" not in remotes:
        bare = root.parent / f"{root.name}-origin.git"
        git(root.parent, "init", "-q", "--bare", str(bare))
        git(root, "remote", "add", "origin", str(bare))
    git(root, "push", "-q", "origin", branch)
