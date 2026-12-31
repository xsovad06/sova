"""Shared pytest fixtures for the SOVA test suite.

The key fixture here is ``seed_config``, which seeds DB-backed project settings
for a test project directory. Production SOVA stores configuration in
``.claude/sova.db`` (the ``project_settings`` table), so a test that needs
configured values seeds the DB; ``seed_project_settings()`` is the same for code
that is not a fixture consumer.
"""

from __future__ import annotations

import ast
import asyncio
import functools
import gc
import inspect
import ipaddress
import json
import logging
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import threading
import types
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import psutil
import pytest
import structlog
from httpx import ASGITransport, AsyncClient
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.ext.asyncio import create_async_engine as _create_async_engine
from sqlalchemy.pool import StaticPool

import sova.db.session as _dbs
from sova.db.models import Base, CostRecord, StepExecution, TaskRun
from sova.db.session import get_session, init_db
from sova.utils.env import GIT_LOCATION_VARS, PYTEST_WORKERS_ENV_KEY
from sova.utils.memory import KernelPressure

# Enables the ``pytester`` fixture: ``tests/test_shared_db_fixture.py`` uses it to
# drive a deterministic, isolated two-test pytest run in a subprocess.
# ``tests.duration_budget`` fails a test over ``SOVA_TEST_DURATION_BUDGET`` (set in CI).
pytest_plugins = ["pytester", "tests.duration_budget", "tests.patch_target_guard"]

# LiteLLM's first import fetches its model cost map from GitHub, retrying for seconds: a network call the guard in
# _no_real_side_effects refuses. Its bundled copy is what every test prices against anyway.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

# No test commit is signed: a machine that signs globally would need a key no test can read. Command-line scope, the
# one git reads last, so it wins over the developer's global config in every git call, SOVA's own included.
os.environ.update(
    {
        "GIT_CONFIG_COUNT": "2",
        "GIT_CONFIG_KEY_0": "commit.gpgsign",
        "GIT_CONFIG_VALUE_0": "false",
        "GIT_CONFIG_KEY_1": "tag.gpgsign",
        "GIT_CONFIG_VALUE_1": "false",
    }
)


def skip_in_agent_sandbox(refused: str) -> pytest.MarkDecorator:
    """Skip a test that needs *refused* when an agent runs it inside Claude Code's sandbox (``agent.sandbox``).

    CI and SOVA's own check run outside the sandbox, so the test still runs before anything is pushed.
    """
    return pytest.mark.skipif("SANDBOX_RUNTIME" in os.environ, reason=f"Claude Code's sandbox refuses {refused}")


# The environment every per-worker template (a git tree, the migrated database) is built under: taken at import,
# before any fixture or test changes os.environ, so whichever test first needs a template cannot shape it. Stripped
# of what the autouse isolation fixtures strip from every test (the launching repository's git location, SOVA_*).
TEMPLATE_BUILD_ENV = {
    key: value for key, value in os.environ.items() if key not in GIT_LOCATION_VARS and not key.startswith("SOVA_")
}


def private_home_env(base: dict[str, str], home: Path) -> dict[str, str]:
    """*base* with HOME and every XDG base directory under *home*, so a template build never reads or writes the
    developer's real ``~/.config/sova``, caches or logs (it runs outside every autouse isolation fixture).

    ``PYTHONUSERBASE`` stays the real one, so an interpreter whose packages (sova itself, alembic) are a ``--user``
    install still imports them; nothing is written there.
    """
    import site

    return {
        **base,
        "PYTHONUSERBASE": base.get("PYTHONUSERBASE", site.getuserbase()),
        "HOME": str(home),
        "XDG_CONFIG_HOME": str(home / ".config"),
        "XDG_CACHE_HOME": str(home / ".cache"),
        "XDG_DATA_HOME": str(home / ".local" / "share"),
        "XDG_STATE_HOME": str(home / ".local" / "state"),
    }


# ``SOVA_DATABASE_URL`` is set deliberately by several test modules (at import
# time) to route ORM access to an in-memory SQLite DB, so it must survive the
# env-isolation fixture below. ``SOVA_TEST_POSTGRES_URL`` is no config key: it opts the
# PostgreSQL migration tests in, and stripping it made them fail instead of running.
_PRESERVED_ENV = frozenset({"SOVA_DATABASE_URL", "SOVA_TEST_POSTGRES_URL"})

# Paths a handful of tests still default to instead of ``tmp_path`` (see
# docs/testing-guidelines.md). Nothing should ever write through one of these
# literals: every exercised code path reaching a default is mocked. This
# records each path's mtime (or its absence) at session start and fails the
# run at session end if one changed or newly appeared, so a future test that
# stops mocking its collaborator and starts touching the shared path for real
# is caught immediately instead of silently corrupting another test's run.
#
# The snapshot covers each root *and every descendant*, because a write inside
# an already-existing directory (``/tmp/test/existing.txt`` when ``/tmp/test``
# is a pre-existing directory) leaves the root's own mtime untouched: comparing
# only the root would let exactly the write this guard exists to catch pass
# unnoticed.
_SHARED_TEST_PATHS = (Path("/tmp/test"), Path("/tmp/test-project"), Path("/tmp/worktree"))
_shared_path_snapshots: dict[Path, dict[str, float | str]] = {}

# Sentinel recorded for a path that does not exist, so "absent -> present" and
# "present -> absent" are both ordinary value changes rather than key churn.
_ABSENT = "absent"

# Cap on how many differing paths the session-end message names, so a root that
# unexpectedly holds a large tree cannot bury the failure in output.
_MAX_REPORTED_CHANGES = 20


def _snapshot_tree(root: Path) -> dict[str, float | str]:
    """Record ``root``'s mtime plus the mtime of every path beneath it."""
    snapshot: dict[str, float | str] = {}
    try:
        snapshot[str(root)] = root.stat().st_mtime
    except OSError:
        snapshot[str(root)] = _ABSENT
        return snapshot
    if not root.is_dir():
        return snapshot
    try:
        descendants = sorted(root.rglob("*"))
    except OSError:
        return snapshot
    for child in descendants:
        try:
            snapshot[str(child)] = child.stat().st_mtime
        except OSError:
            snapshot[str(child)] = _ABSENT
    return snapshot


def _worker_cap() -> int | None:
    """The ``PYTEST_XDIST_AUTO_NUM_WORKERS`` SOVA sets for a check, or None when it is unset or not a positive int."""
    try:
        cap = int(os.environ.get(PYTEST_WORKERS_ENV_KEY, ""))
    except ValueError:
        return None
    return cap if cap > 0 else None


def _lower_fixed_numprocesses(config: pytest.Config) -> None:
    """Lower a fixed ``-n`` above SOVA's worker cap to the cap, so an agent's ``-n 8`` cannot oversubscribe (#1713).

    ``-n auto`` and ``-n logical`` already resolve to the cap, and ``-n 0`` or no ``-n`` start no workers. An xdist
    worker never re-runs this: it has ``workerinput`` and no ``numprocesses``.
    """
    requested = getattr(config.option, "numprocesses", None)
    cap = _worker_cap()
    if hasattr(config, "workerinput") or not isinstance(requested, int) or cap is None or requested <= cap:
        return
    config.option.numprocesses = cap
    sys.stderr.write(f"warning: -n {requested} lowered to {cap} by {PYTEST_WORKERS_ENV_KEY} (SOVA worker cap)\n")


@pytest.hookimpl(wrapper=True)
def pytest_cmdline_main(config: pytest.Config) -> Iterator[None]:
    # A wrapper runs before xdist's own tryfirst pytest_cmdline_main, which turns numprocesses into the workers.
    _lower_fixed_numprocesses(config)
    return (yield)


def pytest_sessionstart(session: pytest.Session) -> None:
    for path in _SHARED_TEST_PATHS:
        _shared_path_snapshots[path] = _snapshot_tree(path)


# Under pytest-xdist each worker runs pytest_sessionfinish, but a worker's print and exitstatus never reach the
# controller. A worker hands its session problems to the controller through workeroutput; the controller
# collects them in pytest_testnodedown and reports them in its own pytest_sessionfinish (#1425).
_WORKER_PROBLEMS_KEY = "sova_session_problems"
_controller_problems: list[str] = []
# .github/scripts/rerun-failed-tests.sh re-runs nothing when this cache entry exists.
_SESSION_PROBLEMS_CACHE_KEY = "sova/session_problems"


def _session_problems() -> list[str]:
    """What this process saw wrong outside any test: a shared /tmp path written, or a real gh started."""
    problems = []
    changed = []
    for root, before in _shared_path_snapshots.items():
        after = _snapshot_tree(root)
        for key in sorted(set(before) | set(after)):
            prev = before.get(key, _ABSENT)
            now = after.get(key, _ABSENT)
            if prev != now:
                changed.append(f"{key} (mtime {prev!r} -> {now!r})")
    if changed:
        reported = ", ".join(changed[:_MAX_REPORTED_CHANGES])
        if len(changed) > _MAX_REPORTED_CHANGES:
            reported += f", and {len(changed) - _MAX_REPORTED_CHANGES} more"
        problems.append(
            "Shared /tmp test-default path(s) changed during this session, meaning "
            "some test wrote through a literal default instead of tmp_path: " + reported
        )
    if _STRAY_GH_ATTEMPTS:
        # Refused after the last test finished, so no test's teardown reported them (#1425).
        problems.append("A real gh process was started outside any test: " + "; ".join(_STRAY_GH_ATTEMPTS))
    if _STRAY_REFUSALS:
        problems.append(
            "A real agent CLI, remote push or network connection was refused outside any test: "
            + "; ".join(_STRAY_REFUSALS)
        )
    return problems


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    problems = _session_problems()
    worker_output = getattr(session.config, "workeroutput", None)
    if worker_output is not None:
        worker_output[_WORKER_PROBLEMS_KEY] = problems  # the controller reports and fails the run
        return
    problems.extend(_controller_problems)
    for problem in dict.fromkeys(problems):
        print(problem)
    cache = getattr(session.config, "cache", None)
    if problems and cache is not None:
        cache.set(_SESSION_PROBLEMS_CACHE_KEY, problems)
    if problems and exitstatus == 0:
        session.exitstatus = 1


def pytest_testnodedown(node: Any, error: object) -> None:
    _controller_problems.extend(getattr(node, "workeroutput", {}).get(_WORKER_PROBLEMS_KEY, []))


def configure_test_logging() -> None:
    """Render exceptions as plain tracebacks instead of rich-with-locals.

    ``tests/conftest.py`` never called ``structlog.configure()`` before this
    helper, so every ``log.debug(..., exc_info=True)`` call rendered through
    structlog's default chain, which leaves ``exc_info`` live for
    ``ConsoleRenderer`` to format with a ``RichTracebackFormatter`` (locals
    included) whenever ``rich`` is importable. That render costs about 0.43s
    per call on an M4 and more under coverage, and the suite hits it hundreds
    of times (see ``drain_feed_persist`` below for the most common trigger),
    accounting for roughly a third of CI test time.

    The chain below is production ``setup_logging()``'s own (see
    ``sova/utils/logging.py``) with colors forced off: ``format_exc_info``
    flattens the exception into a plain string before the renderer sees it,
    which is what makes the render cheap, so passing ``ConsoleRenderer`` an
    ``exception_formatter`` here would be dead config. Filtering stays at
    DEBUG (the unconfigured default lets every level through), so
    ``structlog.testing.capture_logs()`` still captures debug events: it swaps
    the configured processor list in place for its own ``LogCapture``,
    independent of whatever renderer sits ahead of it.

    ``cache_logger_on_first_use`` stays off, unlike production, which sets it:
    production configures once, whereas this helper is re-applied whenever a
    test perturbs the process-global config. Caching turns a lazy proxy into a
    bound logger on first use, freezing the wrapper class and the *identity* of
    the processor list it holds, and a later ``structlog.configure()`` installs
    a new list. Both the "swaps the list in place" guarantee above and the
    re-application below then silently stop applying to every logger already
    used: measured with structlog 26.1.0, ``capture_logs()`` sees 0 of 1 event
    from such a logger with caching on and 1 of 1 with it off. Caching buys
    nothing here either way (9 us per call measured with it both on and off).

    Exposed as a plain function, not only as the fixture below, because
    structlog's configuration is process-global and a session fixture cannot
    reinstate it: a test that calls production ``setup_logging()`` unpatched
    has to call this again afterwards (see ``tests/test_logging_rotation.py``).

    ``logger_factory`` is set explicitly, to a ``PrintLoggerFactory`` bound to
    whatever ``sys.stdout`` is live at call time, rather than left unset.
    ``sys.stdout`` (not ``stderr``, unlike production ``setup_logging()``)
    because ``tests/test_jira_adapter.py::test_unmapped_status_logs_warning``
    already asserts a structlog warning lands on ``capsys``'s ``.out``, which
    only holds with structlog's own unconfigured default
    (``PrintLoggerFactory()`` with no ``file``, which resolves to ``stdout``);
    switching the test suite's default to ``stderr`` to mirror production
    would silently break that assertion. Binding fresh at call time is what
    matters here: production binds its own ``PrintLoggerFactory`` to the
    ``sys.stderr`` object live when *it* runs, and pytest's output capture
    swaps in a fresh stream per test and closes the old one, so a test that
    calls production ``setup_logging()`` and then re-applies this helper
    (per the docstring above) would otherwise inherit that now-closed stream
    rather than falling back to a working default, and the next structlog
    write raises ``ValueError: I/O operation on closed file``.
    """
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.dev.ConsoleRenderer(colors=False),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.DEBUG),
        logger_factory=structlog.PrintLoggerFactory(file=sys.stdout),
        cache_logger_on_first_use=False,
    )


@pytest.fixture
def no_cli_provider_init(monkeypatch: pytest.MonkeyPatch) -> None:
    """Skip the CLI root callback's provider setup, which loads the config of the working directory.

    A CLI test that stubs its subcommand's ``load_config`` does not stub ``sova.cli.app``'s own binding, so without
    this the callback would build the global LLM provider and runtime from the real checkout's config.
    """
    import importlib

    # sova.cli.app names the Typer object, so the module is looked up by import.
    monkeypatch.setattr(importlib.import_module("sova.cli.app"), "_init_llm_provider", lambda: None)


@pytest.fixture(scope="session", autouse=True)
def _configure_test_logging() -> None:
    """Apply ``configure_test_logging()`` once, before the first test runs."""
    configure_test_logging()


@pytest.fixture(scope="session", autouse=True)
def _trust_test_transport_hosts() -> Iterator[None]:
    """Let ``create_app()`` trust the test transports' Host values, which production never does.

    httpx's ``ASGITransport`` sends ``Host: test`` for ``base_url="http://test"`` and Starlette's
    ``TestClient`` sends ``Host: testserver``. A test that checks the production allowlist clears
    ``HARNESS_TRUSTED_HOSTS`` itself before building its app.
    """
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("sova.dashboard.app.HARNESS_TRUSTED_HOSTS", ("test", "testserver"))
        yield


# The first function-scoped autouse fixture: torn down after every other function fixture of the test.
@pytest.fixture(autouse=True)
def _collect_garbage_on_ci(request: pytest.FixtureRequest) -> Iterator[None]:
    """On CI, collect a test's garbage after its other fixtures are torn down, so a leak fails the test that made it.

    An unclosed connection or file otherwise fails whichever later test the collector interrupts (#1680). Collects
    only the youngest objects: a full collection after every test doubled the suite's wall time.
    """
    yield
    if os.environ.get("CI"):
        request.node.funcargs.clear()  # pytest keeps these past the module's teardown, hiding a leak they hold
        gc.collect(0)


@pytest.fixture(scope="module", autouse=True)
def _collect_module_garbage_on_ci() -> Iterator[None]:
    """On CI, collect what a module's fixtures dropped, so a leak among it fails the module's last test.

    Survivors stay frozen: unfreezing here rescanned every earlier module's, 400 s per worker (#1745).
    """
    yield
    if os.environ.get("CI"):
        gc.collect()
        gc.freeze()


@pytest.fixture(scope="session", autouse=True)
def _collect_frozen_garbage_on_ci() -> Iterator[None]:
    """On CI, collect the whole heap once per worker, so a leak the module collections cannot see fails the last test.

    That is one dropped after its module ended, or one held in a cycle by an object frozen before its module ran.
    """
    yield
    if os.environ.get("CI"):
        gc.unfreeze()
        gc.collect()
        gc.freeze()


@pytest.fixture(autouse=True)
def _reset_project_scoped_backends() -> Iterator[None]:
    """Turn per-project provider and runtime resolution off, and forget the server's project, after each test.

    A multi-project ``create_app()`` lifespan switches it on process-wide, and a later test on the same
    xdist worker that injects a provider or runtime would otherwise be bypassed for a per-project one.
    """
    yield
    from sova.ipc.runtime import enable_project_scoped_runtimes
    from sova.llm.client import enable_project_scoped_providers
    from sova.runs.pool import set_server_project_dir

    enable_project_scoped_providers(False)
    enable_project_scoped_runtimes(False)
    set_server_project_dir(None)


# The real gh found on PATH when the session starts. A test may put a stub named gh first on a child's PATH;
# only a gh that resolves here (or to nothing, as on a machine without gh) is the real one.
_REAL_GH = shutil.which("gh")
# The coding agents a test could start for real, found the same way. A start costs money and touches the developer's
# own agent session, so it is refused unless the test carries the ``real_agent_spawn`` marker (#1680).
_REAL_AGENT_CLIS = {name: shutil.which(name) for name in ("claude", "codex")}
_SHELLS = frozenset({"sh", "bash", "zsh", "dash", "ksh"})
# A shell's long options that take the next argument as their value; any other long option is a flag.
_SHELL_LONG_WITH_VALUE = frozenset({"--rcfile", "--init-file"})
_ASSIGNMENT = re.compile(r"[A-Za-z_]\w*=")
# Shell words after which the next word is still a command name.
_CONTROL_WORDS = frozenset({"if", "then", "else", "elif", "while", "until", "do", "!", "{", "time"})
# Commands that run their operands as another command: the options of theirs that take a value, and how many
# operands come before that command (timeout's duration). rtk is the token-compression proxy (`rtk gh ...`).
_WRAPPERS: dict[str, tuple[frozenset[str], int]] = {
    "env": (frozenset({"-u", "--unset", "-C", "--chdir"}), 0),
    "timeout": (frozenset({"-s", "--signal", "-k", "--kill-after"}), 1),
    "nohup": (frozenset(), 0),
    "command": (frozenset(), 0),
    "exec": (frozenset({"-a"}), 0),
    "nice": (frozenset({"-n", "--adjustment"}), 0),
    "xargs": (frozenset({"-a", "-d", "-E", "-I", "-L", "-n", "-P", "-s"}), 0),
    "rtk": (frozenset(), 0),
    "sudo": (frozenset({"-u", "-g", "-h", "-p", "-C", "-D", "-R", "-T", "-U"}), 0),
    "stdbuf": (frozenset({"-i", "-o", "-e"}), 0),
    "caffeinate": (frozenset({"-t", "-w"}), 0),
}
# `command -v gh` and `command -V gh` only look gh up.
_LOOKUP_ONLY = frozenset({"-v", "-V"})
# How deep `sh -c "bash -c '...'"` nesting is followed.
_MAX_SHELL_DEPTH = 4


def _shell_script(argv: list[str]) -> str | None:
    """The script a shell argv runs with ``-c`` (or a cluster holding c, such as ``-ec``); None for any other argv.

    Each ``o`` or ``O`` in a short option cluster (``-o``, ``-euo``, ``+O``) takes the next argument as an option
    name, and ``--rcfile``/``--init-file`` take a file, so none of those values reads as the script.
    """
    if not argv or os.path.basename(argv[0]) not in _SHELLS:
        return None
    has_c = False
    rest = iter(argv[1:])
    for arg in rest:
        if arg == "--":
            return next(rest, None) if has_c else None
        if arg.startswith("--"):
            if arg in _SHELL_LONG_WITH_VALUE:
                next(rest, None)
        elif arg.startswith(("-", "+")) and len(arg) > 1:
            letters = arg[1:]
            has_c = has_c or (arg[0] == "-" and "c" in letters)
            for _ in range(letters.count("o") + letters.count("O")):
                next(rest, None)  # the option's name
        else:
            return arg if has_c else None
    return None


def _command_start(words: list[str]) -> int | None:
    """The index of the word a simple command runs; None when it runs none.

    Skips ``VAR=value`` words, :data:`_CONTROL_WORDS` and each :data:`_WRAPPERS` command with its options and
    leading operands, so ``env -i GH_TOKEN=x timeout 5 gh`` runs ``gh``. The argv and shell paths share it.
    """
    i = 0
    while i < len(words):
        word = words[i]
        if word in _CONTROL_WORDS or _ASSIGNMENT.match(word):
            i += 1
            continue
        name = os.path.basename(word)
        if name not in _WRAPPERS:
            return i
        takes_value, operands = _WRAPPERS[name]
        i += 1
        while i < len(words) and words[i].startswith("-"):
            option = words[i]
            i += 1
            if option == "--":
                break
            if name == "command" and option in _LOOKUP_ONLY:
                return None
            if option in takes_value:
                i += 1
        i += operands
        if name == "rtk" and i < len(words) and words[i] == "proxy":
            i += 1
    return None


class _ShellWords:
    """Splits a shell script into its simple commands, each a list of words with quoting removed.

    Enough of the POSIX shell grammar for the scripts tests hand to ``sh -c`` or ``shell=True``: single and
    double quotes and backslashes decide what is literal text, ``;``, ``&``, ``|`` and newlines end a command,
    ``#`` starts a comment, and ``$( )``, backticks and ``( )`` hold a nested command, the first two even inside
    double quotes. A nested command is a command of its own, and its text is left out of the word around it.
    """

    def __init__(self) -> None:
        self.commands: list[list[str]] = []
        self.words: list[str] = []  # the words of the command being read
        self.quote: str | None = None
        self.word: list[str] | None = None  # the word being read; None between words
        # Per open $( ), backtick or ( ): its closing character, and the quote, word and words to resume after it.
        self.stack: list[tuple[str, str | None, list[str] | None, list[str]]] = []

    def start_word(self) -> list[str]:
        if self.word is None:
            self.word = []
        return self.word

    def end_word(self) -> None:
        if self.word is not None:
            self.words.append("".join(self.word))
        self.word = None

    def end_command(self) -> None:
        self.end_word()
        if self.words:
            self.commands.append(self.words)
        self.words = []

    def open_nested(self, closer: str) -> None:
        self.stack.append((closer, self.quote, self.word, self.words))
        self.quote, self.word, self.words = None, None, []

    def close_nested(self) -> None:
        self.end_command()
        _, self.quote, self.word, self.words = self.stack.pop()

    def read(self, script: str) -> list[list[str]]:
        i = 0
        while i < len(script):
            i = self._step(script, i) + 1
        while self.stack:  # an unterminated $( ) or backtick still names its command
            self.close_nested()
        self.end_command()
        return self.commands

    def _step(self, script: str, i: int) -> int:
        """Read the character at *i*; returns the index of the last character consumed."""
        c, nxt = script[i], script[i + 1 : i + 2]
        closer = self.stack[-1][0] if self.stack else None
        if self.quote == "'":
            if c == "'":
                self.quote = None
            else:
                self.start_word().append(c)
        elif c == "\\" and (self.quote is None or nxt in '$`"\\\n'):
            if nxt != "\n":  # a backslash-newline is a line continuation, removed
                self.start_word().append(nxt)
            return i + 1
        elif c == "`" and closer == "`" and self.quote is None:
            self.close_nested()
        elif c == "`" or (c == "$" and nxt == "("):
            self.start_word()
            self.open_nested("`" if c == "`" else ")")
            return i if c == "`" else i + 1
        elif self.quote == '"':
            if c == '"':
                self.quote = None
            else:
                self.start_word().append(c)
        else:
            return self._step_unquoted(script, i, closer)
        return i

    def _step_unquoted(self, script: str, i: int, closer: str | None) -> int:
        c = script[i]
        if c == ")" and closer == ")":
            self.close_nested()
        elif c == "(":
            self.end_word()
            self.open_nested(")")
        elif c in " \t<>" or (c == "&" and script[i - 1 : i] in ("<", ">")):  # >&2 is a redirection
            self.end_word()
        elif c in ";&|\n)":
            self.end_command()
        elif c == "#" and self.word is None:
            end = script.find("\n", i)
            return (len(script) if end < 0 else end) - 1
        elif c in "'\"":
            self.start_word()
            self.quote = c
        else:
            self.start_word().append(c)
        return i


def _expand_env_split_string(words: list[str]) -> list[str]:
    """Replace ``env -S 'gh pr view'`` (or ``--split-string``) with the words its value splits into."""
    for i, word in enumerate(words[:-1]):
        if os.path.basename(word) != "env":
            continue
        for j in range(i + 1, len(words) - 1):
            if words[j] in ("-S", "--split-string"):
                try:
                    value = shlex.split(words[j + 1])
                except ValueError:
                    return words  # an unbalanced quote: leave it to the plain path
                return [*words[:j], *value, *words[j + 2 :]]
            if not words[j].startswith("-"):
                break
    return words


def _assigned_path(words: list[str], path: str | None) -> str | None:
    """The value of the last ``PATH=`` word in *words*, else *path*."""
    for word in words:
        if word.startswith("PATH="):
            path = word.partition("=")[2]
    return path


def _command_runs(words: list[str], depth: int = 0, path: str | None = None) -> Iterator[tuple[list[str], str | None]]:
    """Each command line *words* runs, with the PATH it looks its program up on (None: the caller's).

    A ``PATH=`` before the program (``env PATH=R codex``, ``PATH=R codex``) is that command's PATH, and when the
    command is a shell with ``-c``, every command line its script runs follows.
    """
    words = _expand_env_split_string(words)
    start = _command_start(words)
    if start is None:
        return
    command_path = _assigned_path(words[:start], path)
    yield words[start:], command_path
    script = _shell_script(words[start:])
    if script is not None and depth < _MAX_SHELL_DEPTH:
        yield from _script_runs(script, depth + 1, command_path)


def _script_runs(script: str, depth: int, path: str | None) -> Iterator[tuple[list[str], str | None]]:
    """Each command line a shell *script* runs, with its PATH: a bare or exported ``PATH=`` lasts to the end."""
    for command in _ShellWords().read(script):
        yield from _command_runs(command, depth, path)
        start = _command_start(command)
        if start is None or os.path.basename(command[start]) == "export":
            path = _assigned_path(command, path)


def _command_argvs(words: list[str], depth: int = 0) -> Iterator[list[str]]:
    """The command line *words* runs and, when that is a shell with ``-c``, every command line its script runs."""
    for argv, _path in _command_runs(words, depth):
        yield argv


def _command_names(words: list[str], depth: int = 0) -> Iterator[str]:
    """The command *words* runs and, when that is a shell with ``-c``, every command its script runs."""
    for argv in _command_argvs(words, depth):
        yield argv[0]


def _is_real_program(program: str, env: dict[str, str] | None, name: str, real: str | None) -> bool:
    """Whether *program* is the session's real *name* (found at *real*), not a stub a test put first on PATH."""
    if os.path.basename(program) != name:
        return False
    path = (env if env is not None else os.environ).get("PATH")
    resolved = program if "/" in program else shutil.which(program, path=path)
    if resolved is None:
        return True  # it would be the real program on a machine that has one
    # On a machine without the program, one that resolves can only be a test's stub.
    return real is not None and os.path.realpath(resolved) == os.path.realpath(real)


def _is_real_gh(program: str, env: dict[str, str] | None) -> bool:
    return _is_real_program(program, env, "gh", _REAL_GH)


def _is_real_agent_cli(program: str, env: dict[str, str] | None) -> bool:
    return any(_is_real_program(program, env, name, real) for name, real in _REAL_AGENT_CLIS.items())


def _popen_argv(args: object) -> list[str]:
    return [os.fsdecode(args)] if isinstance(args, (str, bytes, os.PathLike)) else [os.fsdecode(a) for a in args]


def _started_commands(argv: list[str], *, shell: bool) -> list[tuple[list[str], str | None]]:
    """Every command line Popen(*argv*) starts, directly or through a shell, with the PATH it sets for itself."""
    if not argv:
        return []
    if shell:  # argv[0] is the script; the rest are its $0 and arguments
        return list(_script_runs(argv[0], 0, None))
    return list(_command_runs(argv))


def _started_argvs(argv: list[str], *, shell: bool) -> list[list[str]]:
    """Every command line Popen(*argv*) starts, directly or through a shell."""
    return [started for started, _path in _started_commands(argv, shell=shell)]


def _env_with_path(env: dict[str, str] | None, path: str | None) -> dict[str, str] | None:
    """*env* (None: this process's) with PATH set to *path*, or *env* itself when *path* is None."""
    return env if path is None else {**(env if env is not None else os.environ), "PATH": path}


def _real_program_command(
    args: object, *, shell: bool, env: dict[str, str] | None, is_real: Callable[[str, dict[str, str] | None], bool]
) -> str | None:
    """The command line when Popen(*args*) would start a program *is_real* matches, directly or through a shell."""
    argv = _popen_argv(args)
    if any(is_real(started[0], env) for started in _started_argvs(argv, shell=shell)):
        return " ".join(argv)
    return None


def _real_gh_command(args: object, *, shell: bool, env: dict[str, str] | None) -> str | None:
    """The command line when Popen(*args*) would start the real ``gh``, directly or through a shell; else None."""
    return _real_program_command(args, shell=shell, env=env, is_real=_is_real_gh)


def _project_callers(limit: int = 4) -> str:
    """The innermost sova/ and tests/ frames of the current stack, so a swallowed refusal still names its caller."""
    import traceback

    root = str(Path(__file__).resolve().parent.parent) + os.sep
    frames = [
        f"{frame.filename[len(root) :]}:{frame.lineno} {frame.name}"
        for frame in traceback.extract_stack()
        if frame.filename.startswith(root) and not frame.filename.endswith("conftest.py")
    ]
    return " < ".join(reversed(frames[-limit:])) or "unknown"


class RealGhCallError(RuntimeError):
    """A test's code tried to start the real gh CLI."""


# Refused gh starts outside any test's _no_real_gh window: a background task or thread that outlived its test,
# a session or module fixture, or a fixture set up before the guard. The next test to finish fails on them, and
# pytest_sessionfinish on any left after the last one.
_STRAY_GH_ATTEMPTS: list[str] = []
# Where a refused start is recorded: the running test's list, or _STRAY_GH_ATTEMPTS between tests.
_gh_attempts: list[str] = _STRAY_GH_ATTEMPTS
_ORIGINAL_POPEN_INIT = subprocess.Popen.__init__
_POPEN_SIGNATURE = inspect.signature(_ORIGINAL_POPEN_INIT)
_ORIGINAL_OS_SYSTEM = os.system
_ORIGINAL_POSIX_SPAWN = getattr(os, "posix_spawn", None)
_ORIGINAL_POSIX_SPAWNP = getattr(os, "posix_spawnp", None)


def _refuse_real_gh(command: str | None) -> None:
    if command is not None:
        _gh_attempts.append(f"{command} (from {_project_callers()})")
        raise RealGhCallError(f"test started a real gh process: {command}")


def _guarded_popen_init(self: subprocess.Popen, args: object, *a: Any, **kw: Any) -> None:
    # Bound against Popen's own signature, so shell, env and executable count however they are passed.
    try:
        call = _POPEN_SIGNATURE.bind(self, args, *a, **kw).arguments
    except TypeError:
        call = {}  # Popen itself raises on these arguments below
    env = call.get("env")
    executable = call.get("executable")
    if executable is not None and _is_real_gh(os.fsdecode(executable), env):
        _refuse_real_gh(f"{os.fsdecode(executable)} (as {args!r})")
    _refuse_real_gh(_real_gh_command(args, shell=bool(call.get("shell")), env=env))
    cwd = call.get("cwd")
    _refuse_agent_spawn_or_remote_push(
        args,
        shell=bool(call.get("shell")),
        env=env,
        cwd=None if cwd is None else os.fsdecode(cwd),
        executable=executable,
    )
    _ORIGINAL_POPEN_INIT(self, args, *a, **kw)


def _guarded_os_system(command: str | bytes) -> int:
    _refuse_real_gh(_real_gh_command(command, shell=True, env=None))
    _refuse_agent_spawn_or_remote_push(command, shell=True, env=None)
    return _ORIGINAL_OS_SYSTEM(command)


def _guarded_posix_spawn(original: Callable[..., int]) -> Callable[..., int]:
    @functools.wraps(original)
    def spawn(
        path: str | bytes | os.PathLike[str], argv: list[str], env: dict[str, str] | None, *a: Any, **kw: Any
    ) -> int:
        if _is_real_gh(os.fsdecode(path), env):
            _refuse_real_gh(" ".join(os.fsdecode(arg) for arg in argv) or os.fsdecode(path))
        _refuse_real_gh(_real_gh_command(argv, shell=False, env=env))
        _refuse_agent_spawn_or_remote_push(argv, shell=False, env=env, executable=path)
        return original(path, argv, env, *a, **kw)

    return spawn


class RealAgentSpawnError(RuntimeError):
    """A test without the ``real_agent_spawn`` marker tried to start the real ``claude`` or ``codex`` CLI."""


class RealGitPushError(RuntimeError):
    """A test without the ``real_git_push`` marker tried to ``git push`` to a remote that is not a local path."""


class RealNetworkError(ConnectionRefusedError):
    """A test without the ``real_network`` marker tried to connect a socket to a non-loopback address."""


# Refused agent starts, remote pushes and network connections: the running test's list, or _STRAY_REFUSALS between
# tests, which the next test to finish reports (as _no_real_gh does for gh). The allowed flags follow the running
# test's markers.
_STRAY_REFUSALS: list[str] = []
_refusals: list[str] = _STRAY_REFUSALS
_agent_spawn_allowed = False
_git_push_allowed = False
_network_allowed = False
_ORIGINAL_SOCKET_CONNECT = socket.socket.connect
_ORIGINAL_SOCKET_CONNECT_EX = socket.socket.connect_ex
# git's global options and push's options that take the next argument as their value.
_GIT_OPTIONS_WITH_VALUE = frozenset({"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--config-env"})
_PUSH_OPTIONS_WITH_VALUE = frozenset({"-o", "--push-option", "--receive-pack", "--exec"})


def _refuse(refusal: str, error: Exception) -> None:
    _refusals.append(f"{refusal} (from {_project_callers()})")
    raise error


def _git_push(argv: list[str]) -> tuple[str | None, tuple[str, ...]] | None:
    """``(repository, global options)`` when *argv* is a ``git push`` (repository None when not given); else None.

    The global options are every word before ``push`` (``-C dir``, ``-c remote.origin.pushurl=...``), so the remote
    lookup runs with them and reads the destination the push itself would use.
    """
    if os.path.basename(argv[0]) != "git":
        return None
    options: list[str] = []
    words = iter(argv[1:])
    for word in words:
        if word in _GIT_OPTIONS_WITH_VALUE:
            options.append(word)
            value = next(words, None)
            if value is not None:
                options.append(value)
        elif word.startswith("-"):
            options.append(word)
        else:
            break
    else:
        return None
    if word != "push":
        return None
    repository = None
    for arg in words:
        if arg in _PUSH_OPTIONS_WITH_VALUE:
            next(words, None)
        elif arg == "--repo":
            repository = next(words, None)
        elif arg.startswith("--repo="):
            repository = arg.partition("=")[2]
        elif not arg.startswith("-"):
            return repository or arg, tuple(options)
    return repository, tuple(options)


def _is_remote_url(url: str) -> bool:
    """Whether *url* leaves this machine: a ``scheme://`` URL other than ``file://``, or scp-like ``host:path``."""
    if url.startswith("file://"):
        return False
    if "://" in url:
        return True
    host, separator, _ = url.partition(":")
    return bool(separator) and "/" not in host


def _remote_push_destinations(
    repository: str | None, options: tuple[str, ...], cwd: str | None, env: dict[str, str] | None
) -> list[str]:
    """Where a ``git <options> push [<repository>]`` run in *cwd* would go off this machine; empty when it stays local.

    With no repository, git's own choice: ``branch.<name>.pushRemote``, ``remote.pushDefault``,
    ``branch.<name>.remote``, then ``origin``. A name that is neither a configured remote, a URL nor an existing
    path (a shell that ran ``cd`` first, which this lookup cannot follow) fails closed: it counts as leaving the
    machine.
    """

    def git_words(*args: str) -> list[str] | None:
        try:
            result = subprocess.run(
                ["git", *options, *args], cwd=cwd, env=env, capture_output=True, text=True, check=False
            )
        except OSError:
            return None
        return result.stdout.split() if result.returncode == 0 else None

    def git_value(*args: str) -> str | None:
        words = git_words(*args)
        return words[0] if words else None

    def rewrite_for_push(url: str) -> str:
        """*url* after git's push rewriting: the longest ``pushInsteadOf`` prefix, else the longest ``insteadOf``."""
        try:
            result = subprocess.run(
                ["git", *options, "config", "-z", "--get-regexp", r"^url\..*\.(push)?insteadof$"],
                cwd=cwd,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
        except OSError:
            return url
        best: dict[str, tuple[str, str]] = {}
        for entry in result.stdout.split("\0") if result.returncode == 0 else []:
            key, _, prefix = entry.partition("\n")
            base, _, kind = key[len("url.") :].rpartition(".")
            if prefix and url.startswith(prefix) and len(prefix) > len(best.get(kind, ("", ""))[0]):
                best[kind] = (prefix, base)
        prefix, base = best.get("pushinsteadof") or best.get("insteadof") or ("", "")
        return base + url[len(prefix) :] if base else url

    if repository is None:
        branch = git_value("symbolic-ref", "--short", "-q", "HEAD")
        branch_setting = (
            (lambda key: git_value("config", "--get", f"branch.{branch}.{key}")) if branch else (lambda key: None)
        )
        repository = (
            branch_setting("pushRemote")
            or git_value("config", "--get", "remote.pushDefault")
            or branch_setting("remote")
            or "origin"
        )
    urls = git_words("remote", "get-url", "--push", "--all", repository)
    if urls is not None:
        return [url for url in urls if _is_remote_url(url)]
    rewritten = rewrite_for_push(repository)
    if rewritten != repository:
        return [rewritten] if _is_remote_url(rewritten) else []
    if _is_remote_url(repository):
        return [repository]
    base = cwd or os.getcwd()
    for flag, value in zip(options, options[1:]):
        if flag == "-C":
            base = os.path.join(base, value)
    return [] if os.path.exists(os.path.join(base, repository)) else [f"unresolved remote {repository!r}"]


def _refuse_agent_spawn_or_remote_push(
    args: object,
    *,
    shell: bool,
    env: dict[str, str] | None,
    cwd: str | None = None,
    executable: str | bytes | os.PathLike[str] | None = None,
) -> None:
    """Refuse a real ``claude``/``codex`` start or a ``git push`` off this machine, unless a marker allows it."""
    argv = _popen_argv(args)
    started = _started_commands(argv, shell=shell)
    if not _agent_spawn_allowed:
        real = executable is not None and _is_real_agent_cli(os.fsdecode(executable), env)
        if real or any(_is_real_agent_cli(words[0], _env_with_path(env, path)) for words, path in started):
            command = " ".join(argv)
            _refuse(f"agent CLI {command}", RealAgentSpawnError(f"test started a real agent CLI: {command}"))
    if _git_push_allowed:
        return
    for words, _path in started:
        push = _git_push(words)
        if push is None:
            continue
        repository, options = push
        remote = _remote_push_destinations(repository, options, cwd, env)
        if remote:
            command = " ".join(words)
            _refuse(f"git push {remote}", RealGitPushError(f"test pushed to {remote}: {command}"))


def _is_loopback(address: object) -> bool:
    """Whether an AF_INET/AF_INET6 *address* stays on this machine: loopback, unspecified or ``localhost``."""
    host = address[0] if isinstance(address, tuple) else address
    host = os.fsdecode(host) if isinstance(host, bytes) else str(host)
    if host in ("", "localhost"):
        return True
    try:
        ip = ipaddress.ip_address(host.split("%", 1)[0])
    except ValueError:
        return False  # any other host name resolves off this machine
    mapped = getattr(ip, "ipv4_mapped", None)
    return ip.is_loopback or ip.is_unspecified or (mapped is not None and mapped.is_loopback)


def _guarded_connect(original: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(original)
    def connect(self: socket.socket, address: Any) -> Any:
        if not _network_allowed and self.family in (socket.AF_INET, socket.AF_INET6) and not _is_loopback(address):
            _refuse(f"network connection to {address!r}", RealNetworkError(f"test connected to {address!r}"))
        return original(self, address)

    return connect


def pytest_configure(config: pytest.Config) -> None:
    """Refuse a real ``gh`` process for the whole session, not only inside each test's window (#1425).

    Every subprocess helper (subprocess.run, asyncio.create_subprocess_exec, ...) ends in ``Popen``, so the
    guard sits there; ``os.system`` and ``os.posix_spawn``/``os.posix_spawnp`` never reach ``Popen`` and are
    guarded too. A test that patches its ``gh`` helper or ``subprocess`` never reaches any of them. Not covered:
    ``os.exec*`` (it would replace the pytest process itself) and a name imported from ``os`` before this hook.
    """
    subprocess.Popen.__init__ = _guarded_popen_init  # type: ignore[method-assign]
    os.system = _guarded_os_system
    if _ORIGINAL_POSIX_SPAWN is not None:
        os.posix_spawn = _guarded_posix_spawn(_ORIGINAL_POSIX_SPAWN)
    if _ORIGINAL_POSIX_SPAWNP is not None:
        os.posix_spawnp = _guarded_posix_spawn(_ORIGINAL_POSIX_SPAWNP)
    # The same Popen, os.system and posix_spawn guards refuse a real claude or codex and a remote git push (#1680).
    # Sockets: every TCP or UDP client (http clients, asyncio's sock_connect, ssl) ends in connect or connect_ex.
    socket.socket.connect = _guarded_connect(_ORIGINAL_SOCKET_CONNECT)  # type: ignore[method-assign]
    socket.socket.connect_ex = _guarded_connect(_ORIGINAL_SOCKET_CONNECT_EX)  # type: ignore[method-assign]


def pytest_unconfigure(config: pytest.Config) -> None:
    subprocess.Popen.__init__ = _ORIGINAL_POPEN_INIT  # type: ignore[method-assign]
    os.system = _ORIGINAL_OS_SYSTEM
    if _ORIGINAL_POSIX_SPAWN is not None:
        os.posix_spawn = _ORIGINAL_POSIX_SPAWN
    if _ORIGINAL_POSIX_SPAWNP is not None:
        os.posix_spawnp = _ORIGINAL_POSIX_SPAWNP
    socket.socket.connect = _ORIGINAL_SOCKET_CONNECT  # type: ignore[method-assign]
    socket.socket.connect_ex = _ORIGINAL_SOCKET_CONNECT_EX  # type: ignore[method-assign]


@pytest.fixture(autouse=True)
def _no_real_gh() -> Iterator[list[str]]:
    """Fail any test whose code starts a real ``gh`` process, naming the command (#1425).

    :func:`_guarded_popen_init` refuses the call with :class:`RealGhCallError` and records it here; the test
    fails at teardown even when its code swallowed that error, and also on any start refused outside a test
    since the previous one finished. Mock the ``gh`` helper the code under test calls instead. Yields the
    command lines refused during this test.
    """
    global _gh_attempts
    attempts: list[str] = []
    _gh_attempts = attempts
    yield attempts
    _gh_attempts = _STRAY_GH_ATTEMPTS
    stray = list(_STRAY_GH_ATTEMPTS)
    _STRAY_GH_ATTEMPTS.clear()
    failures = []
    if attempts:
        failures.append("test started a real gh process (mock the gh helper the code calls): " + "; ".join(attempts))
    if stray:
        failures.append(
            "a real gh process was started outside any test before this one finished (a leaked task or thread, "
            "or a fixture): " + "; ".join(stray)
        )
    if failures:
        pytest.fail(" | ".join(failures), pytrace=False)


@pytest.fixture(autouse=True)
def _no_real_side_effects(request: pytest.FixtureRequest) -> Iterator[list[str]]:
    """Refuse a real ``claude``/``codex`` start, a remote ``git push`` and a non-loopback connection (#1680).

    A test opts in with ``@pytest.mark.real_agent_spawn``, ``real_git_push`` or ``real_network``. A push to a
    local path (the bare ``origin`` most git tests use), loopback, unspecified and ``localhost`` addresses, AF_UNIX
    sockets and the in-process ASGI transport are always allowed. A refusal raises :class:`RealAgentSpawnError`,
    :class:`RealGitPushError` or :class:`RealNetworkError`, and fails the test at teardown even when its code
    swallowed the error, as :func:`_no_real_gh` does for ``gh``. Yields the refusals of this test.
    """
    global _refusals, _agent_spawn_allowed, _git_push_allowed, _network_allowed
    refusals: list[str] = []
    _refusals = refusals
    _agent_spawn_allowed = request.node.get_closest_marker("real_agent_spawn") is not None
    _git_push_allowed = request.node.get_closest_marker("real_git_push") is not None
    _network_allowed = request.node.get_closest_marker("real_network") is not None
    yield refusals
    _refusals = _STRAY_REFUSALS
    _agent_spawn_allowed = _git_push_allowed = _network_allowed = False
    stray = list(_STRAY_REFUSALS)
    _STRAY_REFUSALS.clear()
    failures = []
    if refusals:
        failures.append(
            "test reached a real agent CLI, remote or network (fake it, or mark it real_agent_spawn, real_git_push "
            "or real_network): " + "; ".join(refusals)
        )
    if stray:
        failures.append(
            "refused outside any test before this one finished (a leaked task or thread): " + "; ".join(stray)
        )
    if failures:
        pytest.fail(" | ".join(failures), pytrace=False)


# A machine with room for every start, whatever the one running the suite has left.
_HOST_MEMORY = types.SimpleNamespace(total=64 * 1024**3, available=48 * 1024**3, percent=25.0)


@pytest.fixture(autouse=True)
def _fixed_host_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    """Answer every memory reading with ``_HOST_MEMORY``, no swap and no kernel level, whatever the host has (#1750).

    All three ``sova.utils.memory.read_memory()`` sources are replaced where every caller shares them. A test of the
    memory guard patches the same names in its body.
    """
    monkeypatch.setattr(psutil, "virtual_memory", lambda: _HOST_MEMORY)
    monkeypatch.setattr(psutil, "swap_memory", lambda: types.SimpleNamespace(used=0))
    monkeypatch.setattr("sova.utils.memory.read_kernel_pressure", lambda: KernelPressure.UNKNOWN)


@pytest.fixture(autouse=True)
def _isolate_git_location_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Strip ``GIT_LOCATION_VARS`` so no test's git call reads the repository that launched pytest (#1680).

    A git hook exports ``GIT_DIR`` (a ``rebase --exec`` or pre-push run of the suite inherits it), and every git
    call a test makes would then read, or write, that repository instead of its own temporary one. The list is
    production's own, so the two cannot drift. A test that needs one of them sets it in its body.
    """
    _strip_git_location_env(monkeypatch)


def _strip_git_location_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in GIT_LOCATION_VARS:
        monkeypatch.delenv(key, raising=False)


@pytest.fixture
def no_pr_head_gh(monkeypatch: pytest.MonkeyPatch) -> None:
    """Answer an agent start's PR head read (``gh_reads._fetch_pr_fields``) as unreadable instead of running ``gh``.

    A start tolerates it: the PR head baseline stays unrecorded.
    """
    monkeypatch.setattr("sova.runs.gh_reads._fetch_pr_fields", AsyncMock(return_value=(None, False)))


# The PR head ``stub_pr_head`` answers with, which the address-review step reads before it collects the findings.
STUB_PR_HEAD = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"


@pytest.fixture
def stub_pr_head(monkeypatch: pytest.MonkeyPatch) -> str:
    """Answer a PR head read (``sova.git.pr.get_pr_head_sha``) with ``STUB_PR_HEAD`` instead of running ``gh``."""
    monkeypatch.setattr("sova.git.pr.get_pr_head_sha", AsyncMock(return_value=STUB_PR_HEAD))
    return STUB_PR_HEAD


@pytest.fixture
def no_launch_gh(no_pr_head_gh: None, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> None:
    """Answer an agent start's tracker reads (the launch issue and the PR head) as unreadable instead of running ``gh``.

    A start tolerates both: the launch role stays unknown. A test that needs the issue requests
    ``launch_read_through_gh`` and scripts the read on ``fake_gh``.
    """
    if "launch_read_through_gh" not in request.fixturenames:
        monkeypatch.setattr("sova.runs.validation._fetch_launch_task", AsyncMock(return_value=None))


@pytest.fixture
def launch_read_through_gh(fake_gh: Any) -> Any:
    """Leave a start's launch issue read to ``gh``, which ``fake_gh`` answers, though the test uses ``no_launch_gh``."""
    return fake_gh


@pytest.fixture
def no_tracker_rollback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stub ``rollback_issue_state``, which recovery and a run downgrade call to rewrite the issue's state labels.

    Reaching the real one from a test relabels live GitHub issues (#1425).
    """
    monkeypatch.setattr("sova.runs.recovery.rollback_issue_state", AsyncMock(return_value=None))


@pytest.fixture(autouse=True)
def _reset_push_states() -> Iterator[None]:
    """Clear ``sova.ipc.notifications``' in-memory ntfy push records before and after every test.

    Any test that reaches ``_deliver_ntfy()`` (a dispatch test calling ``notify()``) records an outcome there for a
    directory without ``.claude/``; the project-backed records live in each test's own ``tmp_path``.
    """
    from sova.ipc.notifications import reset_push_states

    reset_push_states()
    yield
    reset_push_states()


@pytest.fixture(autouse=True)
def _reset_daemon_health() -> Iterator[None]:
    """Forget every daemon a loop under test recorded, so a hub health test never reads another test's dead task."""
    from sova.utils import daemon_health

    daemon_health.clear()
    yield
    daemon_health.clear()


@pytest.fixture(autouse=True)
def _reset_retention_clock() -> Iterator[None]:
    """Clear the dashboard's per-project retention clock before and after every test.

    Every lifespan test runs the startup cleanups, which advance it; a leftover entry for a reused path would make
    ``_retention_due`` False in a later test and tie its result to test order.
    """
    from sova.dashboard.services.maintenance_service import reset_retention_clock

    reset_retention_clock()
    yield
    reset_retention_clock()


@pytest.fixture(autouse=True)
def _dashboard_run_hooks() -> Iterator[None]:
    """Give run code the dashboard's hooks, as every server and CLI process has, and drop any a test installed.

    Without them a test calling ``sova.runs`` directly would see no feed line, socket event or verdict read.
    """
    from sova.dashboard.run_hooks import register_dashboard_run_hooks
    from sova.runs.hooks import clear_run_hooks

    register_dashboard_run_hooks()
    yield
    clear_run_hooks()


@pytest.fixture(autouse=True)
def _no_review_post_retry_delay(monkeypatch: pytest.MonkeyPatch) -> None:
    """A review post that fails every method retries once; skip the real pause so failure-path tests stay fast."""
    monkeypatch.setattr("sova.roles.reviewer._POST_RETRY_DELAY_SECONDS", 0)


@pytest.fixture(autouse=True)
def _no_rereview_history_lookup(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep every reviewer run from asking GitHub whether a fix cycle already ran on its PR.

    ``ReviewerRole._is_rereview()`` reads the PR's review history through ``gh`` on every review, which a
    test that exercises a whole review would otherwise run for real. The stand-in answers from the fix
    step's addressed findings alone, the method's own fallback; tests/test_review_convergence.py tests the
    real method.
    """

    async def _from_addressed(self: object, ctx: object, addressed: list[dict]) -> bool:
        return bool(addressed)

    monkeypatch.setattr("sova.roles.reviewer.ReviewerRole._is_rereview", _from_addressed)


@pytest.fixture(autouse=True)
def _no_real_ownership_lookups(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep every start path from asking GitHub who owns a PR, or which login ``gh`` acts as (#1594).

    ``start_agent()``, ``start_command()`` and ``sova doctor`` run these lookups on every call, and a test that
    mocks the config would otherwise run real ``gh`` commands with whatever login the machine has. The stand-ins
    answer "unknown", the checks' own fail-open result; tests/test_ownership.py patches them back per test.
    """

    async def _unknown_login(github_user: str | None) -> None:
        return None

    async def _no_author(*_args: object, **_kwargs: object) -> str:
        return ""

    async def _no_pr(*_args: object, **_kwargs: object) -> None:
        return None

    monkeypatch.setattr("sova.utils.gh.get_acting_gh_login", _unknown_login)
    monkeypatch.setattr("sova.core.ownership.get_pr_author", _no_author)
    monkeypatch.setattr("sova.core.ownership.find_pr_for_issue", _no_pr)


async def drain_feed_persist() -> None:
    """Await any in-flight feed-persistence tasks.

    ``FeedService.emit()`` (used via ``emit_safe()`` by ``start_agent``,
    ``start_batch``, and auto-handoff) schedules ``_persist()`` as a
    fire-and-forget background task. ``reset_db_rows`` calls this at teardown,
    so the task is not cancelled mid-commit when the test's loop closes; a test
    that queries feed rows after emitting calls it before the query. A no-op
    when nothing is pending.
    """
    from sova.work.feed import get_feed_service

    await get_feed_service().drain_persist()


@pytest.fixture(autouse=True)
def _isolate_planner_health() -> Iterator[None]:
    """Reset the in-memory planner health, which no database fixture covers, before and after the test."""
    from sova.supervisor import decisions

    decisions._planner_health.clear()
    decisions._planner_failing.clear()
    yield
    decisions._planner_health.clear()
    decisions._planner_failing.clear()


@pytest.fixture(scope="session")
def _shared_test_db_engine():
    """Initialize one in-memory DB per xdist worker, reused across every migrated test module.

    ``create_async_engine()`` doesn't need a running loop, and empirically
    aiosqlite (current version) resolves the event loop per call rather than
    binding a connection to the loop that opened it, so a connection pooled
    here under ``asyncio.run()``'s throwaway loop is reused safely by each
    test's own per-test loop later. ``asyncio.run()`` is used (not an async
    fixture) specifically so this fixture can be session-scoped without
    requiring every consuming test to opt into a session-scoped event loop.

    ``init_db()``'s own pool (the default ``AsyncAdaptedQueuePool``, sized for
    production) opens a brand-new, separately-empty ``sqlite+aiosqlite://``
    connection on every checkout beyond the first: fine for the old per-test
    pattern (one engine per test, effectively one connection ever checked
    out), but this engine is now shared and some suites
    (``test_supervisor_api.py::test_concurrent_adds_no_duplicates``, which
    fires three concurrent requests via ``asyncio.gather`` against the same
    app) legitimately hold several concurrent sessions per test, each
    demanding its own checkout from the pool, exhausting the single
    already-schema'd connection and handing out "no such table" connections
    instead. Patching ``create_async_engine`` to force ``StaticPool`` only for
    this call keeps one physical connection (and therefore one schema) for
    every checkout, without touching ``sova/db/session.py``'s production pool
    choice.

    Consequence: every session opened against this engine within a migrated
    test shares that one physical connection, and therefore one transaction,
    with every other session opened in the same test (confirmed: a write made
    by one uncommitted session is visible to a second session opened in the
    same test, and that second session's ``commit()`` persists the first
    session's uncommitted write; a later ``rollback()`` on the first session
    cannot undo it). Production never shares a connection this way (it uses
    the default queue pool over a real file). A test for commit/rollback
    semantics specifically, or for "the failure path leaves no row behind",
    cannot be migrated onto this shared engine and still assert what it
    means to assert; give it its own engine (a ``tmp_path`` file DB via
    ``init_db()``/``close_db()``, as ``tests/test_db.py`` does) instead.

    Session-scoped per worker process, not global: in-memory SQLite is
    process-local, so pytest-xdist's default per-worker-process session scope
    already gives each worker its own isolated DB with no extra configuration.

    Not autouse: only the test modules that migrated off a local
    ``init_db``/``close_db`` fixture depend on this (see ``reset_db_rows``
    below), since forcing ``SOVA_DATABASE_URL`` onto every test in the suite
    would break tests that specifically assert default DB path fallback
    behavior with that variable unset.

    Returns the ``(engine, session_factory, url)`` this fixture created, not
    ``None``: ``reset_db_rows`` re-pins ``sova.db.session``'s globals to these
    exact objects before every test, because some tests still call
    ``init_db()``/``close_db()`` themselves (``tests/test_db.py``, whose subject
    they are, and every CLI command a test invokes, which calls
    ``init_db(project_dir)``), and those calls overwrite the same module-level
    ``_engine``/``_session_factory`` globals this fixture set up. Holding the
    objects here, rather than trusting the globals to still point at them
    later, is what survives that interleaving.

    Such a ``close_db()`` disposes this engine's actual connection outright:
    ``close_db()`` disposes *every* engine in ``_engines``, not just the
    caller's own, and ``reset_db_rows`` put this one there. For true in-memory
    SQLite that is not a "lost connection", it is a lost *database*: the next
    checkout silently opens a brand-new, schema-less one. The same happens when
    a task cancelled at a test's event-loop close invalidates the connection.
    ``reset_db_rows`` below treats a missing-table error on its own delete
    sweep as exactly that signal and recreates the schema rather than failing
    the test.
    """
    mp = pytest.MonkeyPatch()
    url = "sqlite+aiosqlite://"
    mp.setenv("SOVA_DATABASE_URL", url)
    mp.setattr(
        "sova.db.session.create_async_engine",
        lambda u, **kwargs: _create_async_engine(u, **{**kwargs, "poolclass": StaticPool}),
    )
    asyncio.run(init_db(run_migrations=False))

    engine, factory = _dbs._engine, _dbs._session_factory
    # Undo immediately rather than at session teardown: this monkeypatch is only
    # needed to get ``init_db()`` to build *this* engine. Left in place for the
    # rest of the session it would pin ``SOVA_DATABASE_URL`` in ``os.environ`` for
    # every other test in the worker too, since ``mp.undo()`` only runs at the
    # very end. ``_get_database_url()`` treats that env var as taking precedence
    # over an explicit ``project_dir``, so a test calling
    # ``get_session(project_dir=tmp_path)`` after this fixture first ran would
    # silently be redirected onto this shared in-memory DB instead of its own
    # project directory (observed in ``tests/test_settings_service.py``'s
    # per-project DB tests under a full-suite run). ``reset_db_rows`` below reasserts
    # the env var and the ``create_async_engine`` call is never needed again (the
    # same ``engine``/``factory`` objects are reused directly), so nothing here
    # depends on the patch staying active past this point.
    mp.undo()
    yield (engine, factory, url)
    asyncio.run(engine.dispose())


async def _delete_all_rows() -> None:
    """Empty every table on the current engine, in FK-safe order.

    Acquired through ``async with await get_session()`` rather than a bare
    ``session = await get_session()``: ``docs/database-guidelines.md`` documents
    the latter as the leaking pattern, and this runs once per test across the
    whole suite, so a session left unclosed on the error path would be the most
    frequently executed instance of it in the repository.
    """
    async with await get_session() as session, session.begin():
        for table in reversed(Base.metadata.sorted_tables):
            await session.execute(table.delete())


@pytest.fixture
async def _dispose_project_engines(tmp_path: Path) -> AsyncIterator[None]:
    """Dispose the engines get_session(project_dir=tmp_path) opened, so no connection leaks into a later test.

    For a test that writes to a tmp_path project database and reads it back through load_config(): reset_db_rows
    does not fit there, since the sync config loader never reads the shared engine it pins.
    """
    yield
    from sova.db import session as db_session

    disposed = []
    for url in [u for u in db_session._engines if str(tmp_path) in str(u)]:
        engine, _factory = db_session._engines.pop(url)
        disposed.append(engine)
        await engine.dispose()
    # init_db(project_dir) also makes its engine the default one. Left there, the next test's get_session() reopens
    # it (a disposed engine rebuilds its pool on use), and that connection, never closed, was finalized during an
    # unrelated later test (#1680: `sova watch` in tests/test_cli_run.py, then tests/test_git.py).
    default = db_session._engine
    if default is not None and (default in disposed or str(tmp_path) in str(default.url)):
        if default not in disposed:
            await default.dispose()
        db_session._engine = None
        db_session._session_factory = None


# Run by _migrated_db_template in a fresh interpreter, so no patch, mocked logger or env change a test holds can
# reach the build. Records each alembic ``command.upgrade`` that returned, so the parent can tell a real migration
# run from the create_all fallback; the result is the last stdout line (a log line may precede it).
_MIGRATED_TEMPLATE_SCRIPT = """
import asyncio, json, sys
from pathlib import Path
from alembic import command
from sqlalchemy.ext.asyncio import create_async_engine
import sova.db.session as dbs

project = Path(sys.argv[1])
upgrades = []
real_upgrade = command.upgrade

def upgrade(config, revision, *args, **kwargs):
    real_upgrade(config, revision, *args, **kwargs)
    upgrades.append(revision)

async def build():
    engine = create_async_engine(f"sqlite+aiosqlite:///{project / 'sova.db'}")
    command.upgrade = upgrade
    try:
        await dbs._run_migrations(engine, project)
    finally:
        command.upgrade = real_upgrade
        await engine.dispose()

asyncio.run(build())
print(json.dumps({"upgrades": upgrades, "session_module": dbs.__file__}))
"""


@pytest.fixture(scope="session")
def _migrated_db_template(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """The SQLite file the real ``_run_migrations()`` brought to head, built once per xdist worker.

    Built in the fixture body, in a subprocess under ``TEMPLATE_BUILD_ENV``, so the test that first requests it
    (and whatever it patched) cannot change how it is built; only a worker that uses it pays for the migrations.
    The build must have gone through alembic's ``command.upgrade`` and stamped the script head, never the
    create_all fallback. Only ``migrated_db_from_template`` reads it, and only to copy it: no engine opens the
    template after it is built, so no test can change it, which the session-end snapshot comparison checks.
    """
    import sqlite3
    from contextlib import closing

    from alembic.config import Config
    from alembic.script import ScriptDirectory

    from tests.process_fakes import tree_snapshot

    project = tmp_path_factory.mktemp("migrated-db-template")
    template = project / "sova.db"
    home = tmp_path_factory.mktemp("migrated-db-template-home")
    result = subprocess.run(
        [sys.executable, "-c", _MIGRATED_TEMPLATE_SCRIPT, str(project)],
        # The repository root first on sys.path, so a worktree's run migrates with its own sova, not the install's.
        cwd=Path(__file__).resolve().parent.parent,
        env=private_home_env(TEMPLATE_BUILD_ENV, home),
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, f"building the migrated database template failed: {result.stderr}"
    built = json.loads(result.stdout.strip().splitlines()[-1])
    assert built["upgrades"] == ["head"], f"the template was not built by alembic command.upgrade: {built}"
    assert Path(built["session_module"]).resolve() == Path(_dbs.__file__).resolve(), built
    # A closed database: a -wal, -shm or -journal sibling left behind would mean the copy misses committed pages.
    leftovers = sorted(p.name for p in project.iterdir() if p.name not in {"sova.db", "sova.db.migrate.lock"})
    assert leftovers == [], f"migrated database template left {leftovers} beside it"
    written = sorted(str(p.relative_to(home)) for p in home.rglob("*") if not p.is_dir())
    assert written == [], f"building the migrated database template wrote {written} outside its project"
    head = ScriptDirectory.from_config(Config(str(Path(_dbs.__file__).parent / "alembic.ini"))).get_current_head()
    # immutable=1: the read takes no lock and creates no -shm or -journal file beside the template.
    with closing(sqlite3.connect(f"file:{template}?mode=ro&immutable=1", uri=True)) as conn:
        versions = [row[0] for row in conn.execute("SELECT version_num FROM alembic_version")]
    assert versions == [head], f"migrated database template is at {versions}, the scripts' head is {head}"
    snapshot = tree_snapshot(project)
    yield template
    assert tree_snapshot(project) == snapshot, "a test wrote into the migrated database template"


@pytest.fixture
def migrated_db_from_template(_migrated_db_template: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Start every new SQLite database this test opens from a copy of the migrated template.

    Running all migrations on a fresh file takes seconds; the same ``_run_migrations()`` call on a copy of a
    database already at head takes its fast path. The copy is made where the real code would build the schema: an
    empty or missing file about to be migrated. So a test still sees no database file until the code under test
    opens one, a database that already holds tables is migrated for real, and every test gets its own copy. Never
    use it in a test about the migrations themselves (``tests/test_db.py``).
    """
    real_run_migrations = _dbs._run_migrations

    async def run_migrations(engine: Any, project_dir: Path | None = None) -> bool:
        db_path = _dbs._get_db_path_from_url(str(engine.url))
        if db_path is None or not _is_new_database(db_path):
            return await real_run_migrations(engine, project_dir)
        # No connection may outlive the file's bytes changing under it; the pool reconnects on next use. Disposed
        # before the check-and-copy below, which has no await in it, so no other coroutine can interleave.
        await engine.dispose()
        if not _copy_migrated_template(_migrated_db_template, db_path):
            return await real_run_migrations(engine, project_dir)
        await real_run_migrations(engine, project_dir)
        # What a fresh build returns: the schema was created for this file (callers ignore it, but stay honest).
        return True

    monkeypatch.setattr(_dbs, "_run_migrations", run_migrations)


def _is_new_database(db_path: Path) -> bool:
    """A missing or empty file: the case where ``_run_migrations()`` would build the whole schema."""
    try:
        return db_path.stat().st_size == 0
    except FileNotFoundError:
        return True


def _copy_migrated_template(template: Path, db_path: Path) -> bool:
    """Write *template*'s bytes into *db_path* if it is still new, owner-only; True when the copy was made.

    Synchronous on purpose (no await between the check and the copy). A missing parent directory is left for the
    real code to handle, and a file another thread or process created meanwhile is copied into only while it is
    still empty.
    """
    if not db_path.parent.is_dir():
        return False
    try:
        # Owner-only, as the real code secures a database file before opening it.
        os.close(os.open(db_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
    except FileExistsError:
        pass
    if db_path.stat().st_size != 0:
        return False
    # copyfile writes into the existing file, keeping its mode.
    shutil.copyfile(template, db_path)
    return True


@pytest.fixture
async def reset_db_rows(_shared_test_db_engine: tuple, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[None]:
    """Delete every row from every table so each test starts with an empty, migrated schema.

    Thin wrapper around ``reset_shared_db_rows()``: the fixture form is what every
    migrated test module requests, and the plain-function form is what
    ``tests/test_shared_db_fixture.py`` calls directly to exercise this logic
    deterministically within a single test, since relying on two separate test
    items to land on the same pytest-xdist worker is not guaranteed under the
    default ``load`` distribution CI runs under (``-n auto`` with no ``--dist``
    flag): confirmed by running the row-isolation pair under ``-n 4`` with the
    delete sweep stubbed out, which still passed because the two tests landed on
    different workers, each with its own empty in-memory DB.

    Ordering hazard for file-specific seeding fixtures: this fixture is
    requested via ``pytest.mark.usefixtures("reset_db_rows")``, not
    ``autouse=True``, so pytest resolves it *after* any module- or
    class-level ``autouse=True`` fixture in the same file. A seeding fixture
    written the natural way, as ``@pytest.fixture(autouse=True)``, runs
    *before* this sweep and has its rows silently deleted before the test
    body ever sees them (confirmed: such a fixture inserting one ``TaskRun``
    leaves the test body with zero rows). The fix is to take this fixture as
    an explicit parameter even when the seeding fixture is itself autouse
    (``async def seed_rows(reset_db_rows): ...``), which forces pytest to
    resolve it first regardless of autouse ordering.

    Teardown awaits any feed-persistence task the test scheduled
    (``drain_feed_persist()``): pytest-asyncio cancels a task still pending when
    the test's loop closes, and a cancel mid-commit invalidates the shared
    connection, losing the in-memory DB until the next sweep recreates it. It
    then disposes every other engine the test left behind (see
    ``_dispose_other_engines``).
    """
    engine, factory, url = _shared_test_db_engine
    await reset_shared_db_rows(engine, factory, url, monkeypatch)
    yield
    await drain_feed_persist()
    await _dispose_other_engines(engine)


async def _dispose_other_engines(shared: Any) -> None:
    """Dispose every engine in ``sova.db.session`` except *shared*, and forget it.

    A CLI command under test calls ``init_db(project_dir)``, and ``get_session(project_dir)``
    opens a per-project engine; nothing closes those once tests stopped calling
    ``close_db()``. Left alone, each is garbage-collected when the next sweep overwrites
    its ``_engines`` entry, and its unclosed aiosqlite connection then warns on whichever
    test happens to be running (the ``ResourceWarning``/``PytestUnraisableExceptionWarning``
    entries ``pyproject.toml`` no longer allowlists).
    """
    stale = [e for e, _ in _dbs._engines.values() if e is not shared]
    if _dbs._engine is not None and _dbs._engine is not shared:
        stale.append(_dbs._engine)
        _dbs._engine = None
        _dbs._session_factory = None
    for url in [u for u, (e, _) in _dbs._engines.items() if e is not shared]:
        del _dbs._engines[url]
    for engine in {id(e): e for e in stale}.values():
        await engine.dispose()


async def reset_shared_db_rows(engine: Any, factory: Any, url: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Delete every row from every table so each test starts with an empty, migrated schema.

    Row deletion, not engine disposal: the shared engine above is reused for
    the whole worker process, and an ``init_db(run_migrations=False)`` plus
    ``close_db()`` cycle per test measured 22.7ms against 3.2ms for a delete
    sweep over all 26 tables (40 iterations each, matching the 23.5ms/3.5ms
    figures in issue #1189). Runs before
    the test body, not after, so a test that errors before its own cleanup
    never leaves rows for the next test to trip over. Reverse
    ``Base.metadata.sorted_tables`` order matches the dependency order
    ``create_all`` uses, so a delete never hits a row another table's FK still
    points at (SQLite does not enforce FK constraints by default here, but the
    order is kept correct regardless).

    Re-pins ``sova.db.session``'s ``_engine``/``_session_factory``/``_engines``
    and ``os.environ["SOVA_DATABASE_URL"]`` before touching the DB: an
    unmigrated file's own ``init_db()``/``close_db()`` fixture, run earlier in
    the same worker, binds those same module globals to its own private engine
    and, at its teardown, both nulls them out and unconditionally
    ``os.environ.pop("SOVA_DATABASE_URL", None)``s the exact env var
    ``_shared_test_db_engine`` set once for the whole worker session. Once
    that var is gone, the next call to ``get_session()`` resolves a completely
    different (file-backed or home-fallback) database with no schema at all,
    which is what actually produced this fixture's "no such table" failures
    under full-suite xdist runs, not a lost connection. So both the globals
    and the env var are reasserted here, every test, rather than once.

    Sets the env var through the test's own ``monkeypatch`` fixture (the same
    instance injected into the test function, since ``monkeypatch`` is
    function-scoped and every consumer within one test shares it), not a raw
    ``os.environ`` assignment: a raw assignment plus a hand-rolled "restore
    the prior value" in a ``finally`` block is not safe when the test body
    *also* calls ``monkeypatch.setenv("SOVA_DATABASE_URL", ...)`` (e.g.
    ``tests/test_roles.py``'s env-scrubbing tests), because pytest does not
    guarantee that our fixture's teardown runs after that monkeypatch
    instance's own undo. When it runs first, the test's later undo restores
    to whatever this fixture had just set, permanently pinning the shared
    in-memory URL in ``os.environ`` for every later test in the worker
    (observed: it broke ``tests/test_settings_service.py``'s per-project DB
    tests under a full-suite run, since ``_get_database_url()`` treats that
    env var as taking precedence over an explicit ``project_dir``). Routing
    both mutations through the one shared ``monkeypatch`` instance's own undo
    stack makes the two sets unwind in the correct order regardless of which
    fixture's teardown pytest happens to run first.

    Re-pinning the globals and the env var is not sufficient on its own: an
    ``OperationalError: no such table`` on the delete sweep below, confirmed
    under full-suite xdist runs, means some unmigrated file's ``close_db()``
    disposed this *exact* engine object's one physical connection (not just
    reassigned the globals away from it) before this fixture re-pinned them.
    Re-pinning the Python objects cannot undo that: for ``sqlite+aiosqlite://``
    (true in-memory, no file), a disposed engine's next checkout silently
    opens a brand-new, schema-less in-memory database rather than erroring.
    Recreating the schema on that same engine, once, self-heals it: the next
    checkout lands on the same fresh connection the disposal already produced,
    and the delete sweep (which found nothing to delete anyway, since that
    connection starts empty) is retried against it. The retry is a real second
    attempt, not a bare ``except`` that assumes the first failure was harmless:
    an ``OperationalError`` from any other cause (a locked database, say) rolls
    the first sweep's deletes back, so swallowing it would hand the test a
    half-populated DB and a silently broken isolation guarantee. Letting the
    second attempt raise fails the test loudly instead.
    """
    monkeypatch.setenv("SOVA_DATABASE_URL", url)
    _dbs._engine = engine
    _dbs._session_factory = factory
    _dbs._engines[url] = (engine, factory)
    await _free_shared_connection(engine)

    # No ``await drain_feed_persist()`` here: this runs as fixture *setup*, before
    # the test body, so it could only ever drain tasks left over from the
    # *previous* test, and ``reset_db_rows``'s teardown already drained those. A
    # migrated test that itself calls ``emit()``/``emit_safe()`` and then queries
    # feed rows must ``await drain_feed_persist()`` inside the test body, before
    # the query.
    try:
        await _delete_all_rows()
    except OperationalError:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        await _delete_all_rows()


# Connections given up on. Kept referenced: one whose worker thread died never closes, and collecting it would raise a
# ResourceWarning in whichever test is running.
_abandoned_connections: list[Any] = []


async def _serves_its_queue(driver: Any) -> bool:
    """Whether *driver*'s worker thread gets through what is queued: a live one may be about to die on its report."""
    if not driver._thread.is_alive():
        return False
    reached = threading.Event()
    driver._tx.put_nowait((None, reached.set))
    return await asyncio.to_thread(reached.wait, 1)


async def _free_shared_connection(engine: Any) -> None:
    """Make the shared connection usable from this test's event loop, replacing it when an earlier test holds it.

    SQLAlchemy's asyncio adapter serializes statements on one connection through ``_execute_mutex``, and an
    ``asyncio.Lock`` binds to the running loop the first time two coroutines contend for it. Every test runs on its
    own loop but this engine keeps one connection for the whole worker, so a test that runs queries concurrently
    (``retrieve_relevant()`` gathers its tier searches) binds the lock to its loop, and the next test that contends
    fails with "is bound to a different event loop". A lock nobody holds is therefore replaced on every test.

    A lock still held belongs to a task the previous test abandoned with a statement in flight (issue #1760). Its
    loop is closed, so it can be neither awaited nor cancelled, and the connection goes with it: ``close=False``
    drops the pool without waiting for the old worker thread, and the sweep recreates the lost in-memory schema.
    A commit or rollback takes no lock, so one abandoned in flight shows only as a worker thread that dies reporting
    to the closed loop, maybe not before this check; a query on that connection would wait forever.
    """
    record = engine.pool.__dict__.get("connection")  # reading StaticPool.connection would open one
    connection = record.dbapi_connection if record is not None else None
    if connection is None:
        return
    driver = connection.driver_connection
    if not connection._execute_mutex.locked() and await _serves_its_queue(driver):
        connection._execute_mutex = asyncio.Lock()
        return
    logging.getLogger(__name__).warning(
        "An earlier test left a query running on the shared test database; replacing its connection"
    )
    _abandoned_connections.append(driver)
    await engine.dispose(close=False)
    # stop() reports to the calling thread's event loop if it has one; a late report to a closed loop raises.
    await asyncio.to_thread(driver.stop)


_DB_URL_VAR = "SOVA_DATABASE_URL"


def _is_os_environ(node: ast.expr) -> bool:
    return isinstance(node, ast.Attribute) and node.attr == "environ" and ast.unparse(node.value) == "os"


def _is_db_url_key(node: ast.expr) -> bool:
    return isinstance(node, ast.Constant) and node.value == _DB_URL_VAR


def raw_db_url_writes(source: str) -> list[int]:
    """Line numbers where *source* assigns, deletes, pops or setdefaults ``os.environ["SOVA_DATABASE_URL"]``.

    Such a write outlives the test unless it is undone by hand, and the old per-file
    ``setup_db`` fixtures undid it with an unconditional ``pop``: that removed the
    variable ``reset_db_rows`` had set for the whole worker and sent the next test to
    a schema-less database. ``monkeypatch.setenv``/``delenv`` (or
    ``patch.dict(os.environ, ...)``) restore the previous value instead.
    """
    lines = []
    for node in ast.walk(ast.parse(source)):
        targets: list[ast.expr] = []
        if isinstance(node, ast.Assign | ast.Delete):
            targets = node.targets
        elif isinstance(node, ast.AugAssign | ast.AnnAssign):
            targets = [node.target]
        for target in targets:
            if isinstance(target, ast.Subscript) and _is_os_environ(target.value) and _is_db_url_key(target.slice):
                lines.append(node.lineno)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in {"pop", "setdefault"}
            and _is_os_environ(node.func.value)
            and node.args
            and _is_db_url_key(node.args[0])
        ):
            lines.append(node.lineno)
    return sorted(lines)


@functools.cache
def _raw_db_url_writes_in(path: Path) -> tuple[int, ...]:
    source = path.read_text(encoding="utf-8")
    return tuple(raw_db_url_writes(source)) if _DB_URL_VAR in source else ()


def pytest_runtest_setup(item: pytest.Item) -> None:
    """Fail every test of a module that writes ``SOVA_DATABASE_URL`` through ``os.environ``.

    A failure at setup rather than a ``UsageError`` at collection: raised in a pytest-xdist
    worker, the latter surfaces only as an INTERNALERROR without its message.
    """
    if item.path.suffix == ".py" and (lines := _raw_db_url_writes_in(item.path)):
        pytest.fail(
            f"{item.path.name} writes {_DB_URL_VAR} through os.environ on line(s) {', '.join(map(str, lines))}: "
            "use reset_db_rows, or monkeypatch.setenv/delenv",
            pytrace=False,
        )


@pytest.fixture(autouse=True)
def _isolate_sova_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Strip ambient ``SOVA_*`` config env vars so tests are deterministic.

    Pydantic Settings models (``TaskSourceConfig`` and friends) read
    ``SOVA_*`` env vars with higher precedence than DB/TOML/defaults. A
    developer shell that exports, e.g., ``SOVA_TASK_JIRA_API_TOKEN`` (Jira
    credentials loaded from the keychain) would otherwise leak into config
    construction and change assertions. Tests that need a specific env var set
    it explicitly via ``monkeypatch.setenv`` after this fixture runs.
    """
    _strip_sova_env(monkeypatch)


def _strip_sova_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in list(os.environ):
        if key.startswith("SOVA_") and key not in _PRESERVED_ENV:
            monkeypatch.delenv(key, raising=False)


@pytest.fixture(autouse=True)
def _isolate_provider_routing_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Strip ambient third-party provider-routing env vars and parent-session markers.

    A developer machine configured to route the Claude Code CLI through
    Vertex/Bedrock (``CLAUDE_CODE_USE_VERTEX``, ``ANTHROPIC_VERTEX_PROJECT_ID``,
    ``CLOUD_ML_REGION``, ...) exports these in every shell, including the one
    the test runner inherits. ``sova.llm.backends.detect_backend`` and
    ``sova.dashboard.services.setup_service``'s routing-warning check both read
    ``os.environ`` directly (by design: see their docstrings), so without this
    fixture a test asserting "no routing vars present" passes in CI but fails
    on exactly that kind of machine. ``PARENT_SESSION_VARS`` (``CLAUDECODE``,
    ``CLAUDE_CODE_SESSION_ID``, ``CLAUDE_CODE_MESSAGING_TOKEN``, ...) is scrubbed
    alongside it so a suite run from inside a Claude Code session matches CI.
    This is the sibling of ``_isolate_sova_env`` above, for env vars rather than
    ``SOVA_*`` config. Deliberately narrower than ``sova.utils.env.SCRUBBED_VARS``:
    that production constant also folds in ``CODEX_CREDENTIAL_VARS`` and
    ``OPENAI_CREDENTIAL_VARS``, which are real credentials a test may need to
    set and assert against, not routing/session noise to isolate from. Tests
    that need a specific var set it explicitly via ``monkeypatch.setenv`` after
    this fixture runs.
    """
    _strip_provider_routing_env(monkeypatch)


def _strip_provider_routing_env(monkeypatch: pytest.MonkeyPatch) -> None:
    from sova.utils.env import PARENT_SESSION_VARS, PROVIDER_ROUTING_VARS

    for key in PROVIDER_ROUTING_VARS | PARENT_SESSION_VARS:
        monkeypatch.delenv(key, raising=False)


@pytest.fixture(autouse=True)
def _isolate_os_keyring(monkeypatch: pytest.MonkeyPatch) -> None:
    """Report the OS keyring as unavailable so no test reaches the developer's real one.

    ``keyring_store.is_keyring_available()`` probes the real backend once per
    process. CI runners have none, so every secret falls back to its plaintext
    DB value there; a macOS machine has the Keychain, so the same tests write
    real ``sova`` entries into the developer's keychain and read back
    ``keyring_store.SENTINEL`` instead of the value they stored. Pinning the
    cached probe result to ``False`` matches CI. Tests that exercise the
    keyring path patch ``is_keyring_available`` or ``_backend_usable``
    themselves, which overrides this per test.
    """
    _disable_os_keyring(monkeypatch)


def _disable_os_keyring(monkeypatch: pytest.MonkeyPatch) -> None:
    from sova.llm import keyring_store

    monkeypatch.setattr(keyring_store, "_backend_usable", False)


@pytest.fixture(autouse=True)
def _isolate_cwd(monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory) -> None:
    """Run each test from an empty directory so the repo's own config cannot leak.

    ``load_config(None)`` falls back to ``Path.cwd()``, which under pytest is the
    repository root, so any unscoped config load reads the developer's real
    ``.claude/sova.db``. A machine with, e.g., ``llm.routing.triage`` configured
    then fails assertions that assume an unrouted task type, while CI (which has
    no such file) stays green: the same tree passes in one place and fails in the
    other, and CI cannot catch it.

    This is the sibling of ``_isolate_sova_env`` above, one layer down: that
    fixture strips ambient ``SOVA_*`` env vars for the same reason. Chdir rather
    than patching ``load_config`` keeps production semantics intact, since a
    directory with no config source legitimately yields defaults.

    Tests that need a real project directory already pass ``tmp_path`` or an
    explicit path; none depend on the process cwd being the checkout (verified by
    running the full suite from an unrelated directory: identical collection,
    zero failures).
    """
    monkeypatch.chdir(tmp_path_factory.mktemp("cwd"))


@pytest.fixture(autouse=True)
def _isolate_home_config(monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory) -> None:
    """Redirect ``~/.config/sova`` so no test can reach the developer's real global state.

    ``_get_database_url()`` (``sova/db/session.py``) falls back to
    ``Path.home() / ".config" / "sova" / "sova.db"`` whenever a test calls into DB
    code with no ``project_dir`` and no ``SOVA_DATABASE_URL``; a test that hits
    this path writes real ``task_runs``/``step_executions`` rows into the
    developer's actual database (observed: 655 polluting rows removed by hand on
    2026-10-13). ``sova.config.registry`` and ``sova.awareness.auth.google_oauth``
    have the same problem one layer worse: their ``_REGISTRY_DIR``/``_REGISTRY_FILE``
    and ``_CONFIG_DIR``/``_ALLOWED_ROOTS`` module constants are bound to the real
    ``Path.home()`` at import time, so patching ``Path.home`` after those modules
    have already been imported would not retroactively change them; they are
    monkeypatched directly here as well.

    This is the sibling of ``_isolate_cwd`` above, one layer up: that fixture
    redirects ``Path.cwd()`` fallbacks, this one redirects ``Path.home()``
    fallbacks. Function-scoped (one fake home per test, like ``_isolate_cwd``)
    rather than session-scoped, so one test's registry writes can't leak into
    another's.
    """
    _redirect_home(monkeypatch, tmp_path_factory.mktemp("home"))


def _redirect_home(monkeypatch: pytest.MonkeyPatch, fake_home: Path) -> None:
    monkeypatch.setattr(Path, "home", lambda: fake_home)
    # The isolated Claude CLI directory resolves under $XDG_CACHE_HOME first; unset, it falls back to the fake home.
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    fake_config_dir = fake_home / ".config" / "sova"

    from sova.config import registry

    monkeypatch.setattr(registry, "_REGISTRY_DIR", fake_config_dir)
    monkeypatch.setattr(registry, "_REGISTRY_FILE", fake_config_dir / "projects.json")

    # The agent lease directory sits beside the registry: a test that runs the pipeline entry point would
    # otherwise write a lease into the developer's real directory and skew every live agent's worker split.
    from sova.utils import agent_leases

    monkeypatch.setattr(agent_leases, "_LEASE_DIR", fake_config_dir / "leases")
    monkeypatch.setattr(agent_leases, "_held", {})
    monkeypatch.delenv(agent_leases.LEASE_ENV_KEY, raising=False)

    # The machine-wide check turn: the suite usually runs inside a check that holds the real one, so a test that
    # reached the real file would wait for its own parent, and the parent's marker would make it skip the lock.
    from sova.utils import check_turn

    monkeypatch.setattr(check_turn, "_LOCK_PATH", fake_config_dir / "check-turn.lock")
    monkeypatch.delenv(check_turn.CHECK_TURN_ENV_KEY, raising=False)
    monkeypatch.delenv(check_turn.CHECK_WAIT_DIR_ENV_KEY, raising=False)
    monkeypatch.delenv(check_turn.CHECK_TURN_OWNER_ENV_KEY, raising=False)

    # ``_CONFIG_DIR``, ``_ALLOWED_ROOTS``, and the ``DEFAULT_TOKEN_PATH``/
    # ``DEFAULT_CREDENTIALS_PATH`` constants derived from it are all bound to
    # the real ``Path.home()`` at import time, so a test that forgets to pass
    # an explicit ``token_path``/``credentials_path`` would otherwise read or
    # write the developer's real Google OAuth token and client secrets under
    # ``~/.config/sova`` instead of hitting the ``_ALLOWED_ROOTS`` guard.
    from sova.awareness.auth import google_oauth

    monkeypatch.setattr(google_oauth, "_CONFIG_DIR", fake_config_dir)
    monkeypatch.setattr(google_oauth, "_ALLOWED_ROOTS", frozenset({fake_config_dir}))
    monkeypatch.setattr(google_oauth, "DEFAULT_TOKEN_PATH", fake_config_dir / "google_token.pickle")
    monkeypatch.setattr(google_oauth, "DEFAULT_CREDENTIALS_PATH", fake_config_dir / "google_credentials.json")


@pytest.fixture(autouse=True)
def _reset_connectivity_tracker() -> None:
    """Start every test with the network considered healthy.

    The tracker is a process-wide singleton that gates agent spawning, and it is
    fed by ``track_rate_limit`` from every ``gh`` call site. A test that
    simulates a transport failure twice would otherwise declare an outage for
    the rest of the session and block spawns in unrelated tests. Resetting also
    decouples the suite from the developer's actual connection, which the probe
    would otherwise record.
    """
    from sova.supervisor.network_health import reset

    reset()


@pytest.fixture(autouse=True)
def _reset_log_dedup() -> None:
    """Clear sova.utils.log_dedup state so one test's warning can't suppress another's.

    Production relies on process lifetime + TTL to bound repeated-warning
    noise; tests asserting on warning calls need a clean slate regardless of
    what an earlier test already logged with the same (event, key) pair.
    """
    from sova.utils.log_dedup import reset

    reset()


@pytest.fixture(autouse=True)
def _reset_config_cache() -> Iterator[None]:
    """Start and end every test with an empty ``load_config()`` cache and no remembered DB warnings.

    The cache is process-wide and its staleness fingerprint cannot see a test that
    patches ``_try_load_from_db`` or a model default, so a result cached by one
    test would otherwise answer the next.
    """
    from sova.config import db_loader
    from sova.config.loader import invalidate_config_cache

    invalidate_config_cache()
    db_loader._warned_once.clear()
    db_loader._psycopg_available.cache_clear()
    yield
    invalidate_config_cache()
    db_loader._psycopg_available.cache_clear()


@pytest.fixture(autouse=True)
def _reset_unpriced_model_warnings() -> Iterator[None]:
    """Forget which unpriced Codex models were already logged, and a failed LiteLLM import, between tests.

    The once-per-process undeclared-billing notice starts as already logged, so a test asserting on a spawn's
    warnings does not depend on test order; a test of the notice itself patches the flag back to False.
    """
    from sova.ipc import codex, codex_runtime
    from sova.llm.models import reset_litellm_price_table

    codex._UNPRICED_MODELS_LOGGED.clear()
    # A test that hides LiteLLM leaves its failed import remembered; the next test may install a stub table.
    reset_litellm_price_table()
    with patch.object(codex_runtime, "_UNDECLARED_BILLING_LOGGED", True):
        yield
    codex._UNPRICED_MODELS_LOGGED.clear()
    reset_litellm_price_table()


@pytest.fixture(autouse=True)
def _reset_work_item_graph_state() -> None:
    """Forget the work-items poll's in-flight graph builds and recorded failures.

    ``_load_graph_or_none`` keeps one shared build per project and skips the rebuild for a
    while after a failure, both in module state. Without this reset, a test that makes the
    build fail would leave every later test on the same project key classifying as blocked.
    This only forgets the builds: it is sync, and cancelling a task needs the loop it runs on, so a
    test that leaves a build running cancels it itself (``_cancel_builds_left_running`` in the
    graph-load test classes of ``test_work_item_service.py``).
    """
    from sova.dashboard.services.work_item_service import reset_graph_load_state

    reset_graph_load_state()


@pytest.fixture(autouse=True)
def _reset_jira_ticket_cache() -> None:
    """Forget the cached Jira ticket lookups (module state keyed by Jira project), so no test reads another's."""
    from sova.dashboard.services.jira_ticket_service import clear_jira_ticket_cache

    clear_jira_ticket_cache()


@pytest.fixture(autouse=True)
def _reset_dashboard_snapshots() -> None:
    """Forget the last-result snapshots (work items, handoff), which are module state keyed by project.

    Without this, a test that reads ``/handoff`` or ``/agents/work-items`` would be answered from an earlier test's
    payload for the same project directory. Sync like the graph reset: a build left running is the test's to cancel.
    """
    from sova.dashboard.services.snapshot_service import reset_snapshots

    reset_snapshots()


# Directories seeded in the running test, read from their own database file even while ``SOVA_DATABASE_URL`` names the
# shared in-memory one: the sync bridge behind ``load_config()`` cannot read a database that lives in a connection.
_seeded_dirs: set[Path] = set()


@pytest.fixture(autouse=True)
def _config_reads_seeded_settings() -> Iterator[None]:
    from sqlalchemy.engine import URL

    from sova.config import db_loader

    resolve = db_loader._sync_url_for

    def sync_url_for(project_dir: Path | None) -> URL:
        url = resolve(project_dir)
        in_memory = url.get_backend_name() == "sqlite" and not url.database
        if in_memory and project_dir is not None and project_dir.resolve() in _seeded_dirs:
            return URL.create("sqlite", database=str(project_dir / ".claude" / "sova.db"))
        return url

    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(db_loader, "_sync_url_for", sync_url_for)
        yield
    _seeded_dirs.clear()


def seed_project_settings(project_dir: Path, values: dict[str, Any] | None = None) -> None:
    """Upsert flattened, JSON-encoded config values into ``project_settings``.

    Creates the SQLite DB and schema under ``{project_dir}/.claude/sova.db`` if
    absent. Nested dicts are flattened to dot-notation keys; flat dotted keys
    pass through unchanged. Purely synchronous so it works with or without a
    running event loop.
    """
    from sqlalchemy import create_engine

    from sova.config.db_loader import _flatten_config_dict, _write_flat_config
    from sova.config.loader import invalidate_config_cache
    from sova.db.models import Base

    values = values or {}
    flat = _flatten_config_dict(values)

    db_path = project_dir / ".claude" / "sova.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    _seeded_dirs.add(project_dir.resolve())

    engine = create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False, "timeout": 5},
    )
    try:
        Base.metadata.create_all(engine)
        with engine.begin() as conn:
            _write_flat_config(conn, values, flat)
    finally:
        engine.dispose()
    invalidate_config_cache(project_dir)


@pytest.fixture
def seed_config():
    """Seed DB-backed project settings so ``load_config`` reads them.

    Returns a callable ``seed(project_dir, values=None, **kwargs)`` that writes
    ``ProjectSetting`` rows into ``{project_dir}/.claude/sova.db``, mirroring
    production.

    Values may be provided as a mapping and/or keyword arguments. Nested dicts
    are flattened to dot-notation (``{"pipeline": {"auto_handoff": False}}`` ->
    ``pipeline.auto_handoff``); flat dotted keys (``{"pipeline.auto_handoff":
    False}``) are accepted as-is. Values are JSON-encoded to match production
    storage, so native Python types (str, int, float, bool, list) are passed
    naturally at call sites.

    Example::

        def test_something(tmp_path, seed_config):
            seed_config(tmp_path, github_repo="user/repo", pipeline={"auto_handoff": False})
            cfg = load_config(tmp_path)
            assert cfg.github_repo == "user/repo"

    Calling it with no values still creates the DB and ``project_settings``
    table, matching an empty (installed but unconfigured) project.

    Note: ``SOVA_*`` environment variables still take precedence over seeded
    values (env > DB > defaults), matching production config priority.
    """

    def _seed(project_dir: Path | str, values: dict[str, Any] | None = None, **kwargs: Any) -> None:
        merged: dict[str, Any] = {}
        if values:
            merged.update(values)
        merged.update(kwargs)
        seed_project_settings(Path(project_dir), merged)

    return _seed


@pytest.fixture
def setup_root_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Allow the setup wizard endpoints to use `tmp_path` (they only accept configured roots)."""
    monkeypatch.setenv("SOVA_DASHBOARD_SETUP_ROOTS", json.dumps([str(tmp_path)]))
    return tmp_path


def csrf_request_headers(client: Any) -> dict[str, str]:
    """Build a legitimate double-submit CSRF pair for a require_same_origin_csrf route.

    ``create_app()`` builds ``app.state.allowed_origins`` from the default
    host/port (127.0.0.1:8111), not from the test transport's base_url
    ("http://test"), so the Origin header must match that default bind rather
    than the client's own base_url. Sets the cookie on *client* (httpx persists
    cookies across requests on the same client) and returns the matching
    Origin + X-CSRF-Token headers.

    Shared here rather than copied per test module: three dashboard test files
    need the same pair, and SonarCloud's new-code duplication gate counts
    near-identical helper bodies.
    """
    from sova.utils.origin import CSRF_COOKIE_NAME, CSRF_HEADER_NAME

    token = "test-csrf-token"
    client.cookies.set(CSRF_COOKIE_NAME, token)
    return {"origin": "http://localhost:8111", CSRF_HEADER_NAME: token}


def closing_stand_in(result: Any = None, *, raises: BaseException | type[BaseException] | None = None) -> Callable:
    """Build a ``side_effect`` for a mocked ``asyncio.run``, ``wait_for`` or ``create_task`` that closes its coroutine.

    A mock of one of these with only a ``return_value``, or a ``side_effect`` exception, drops the coroutine it
    is handed without awaiting or closing it. Garbage collection finalizes it later, and its "never awaited"
    warning fails whichever test happens to be running then, not the one that leaked it. The stand-in closes
    the coroutine first, then raises ``raises`` when given and otherwise returns ``result``. An argument that
    is not a coroutine (a future, a plain value) is left alone.
    """

    def stand_in(awaitable: object, *_args: object, **_kwargs: object) -> Any:
        if inspect.iscoroutine(awaitable):
            awaitable.close()
        if raises is not None:
            # An instance is raised on every call; drop its traceback so old frames (and their locals) are freed.
            raise raises.with_traceback(None) if isinstance(raises, BaseException) else raises
        return result

    return stand_in


@pytest.fixture(scope="module")
def _module_dashboard_app(tmp_path_factory: pytest.TempPathFactory) -> tuple[Any, dict[str, Any]]:
    """Build one single-project dashboard app per test module, and record its initial ``app.state``.

    Built under the isolation the autouse fixtures give each test (an empty cwd, a fake
    home, no ambient ``SOVA_*`` or provider-routing env, no OS keyring), applied here by
    hand because a module-scoped fixture is set up before those function-scoped ones run:
    ``create_app()`` reads the config of ``Path.cwd()`` while it builds.
    """
    from sova.dashboard.app import create_app

    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(tmp_path_factory.mktemp("dashboard-app"))
        _strip_sova_env(mp)
        _strip_provider_routing_env(mp)
        _disable_os_keyring(mp)
        _redirect_home(mp, tmp_path_factory.mktemp("dashboard-app-home"))
        app = create_app(multi_project=False)
    return app, dict(app.state._state)


@pytest.fixture
def dashboard_app(_module_dashboard_app: tuple[Any, dict[str, Any]]) -> Iterator[Any]:
    """The module's shared dashboard app, reset to how ``create_app(multi_project=False)`` left it.

    ``create_app()`` mounts every router and builds a Jinja environment whose compiled
    templates it keeps, so building it per test repeated that work for each of several
    hundred tests. Between tests this clears ``dependency_overrides``, restores
    ``app.state``, empties both rate limiters' counters, and points the control and handoff
    services at this test's working directory, which ``create_app()`` would have done.
    A test that needs an app built differently (an env var or config read at build time,
    an explicit ``project_dir``, multi-project mode) calls ``create_app()`` itself.
    """
    from sova.dashboard.rate_limit import API_RATE_LIMITER_STATE
    from sova.runs import handoff_store
    from sova.runs import pool as agent_pool

    app, initial_state = _module_dashboard_app

    def reset() -> None:
        app.dependency_overrides.clear()
        app.state._state.clear()
        app.state._state.update(initial_state)
        if (limiter := initial_state.get("limiter")) is not None:
            limiter.reset()
        if (api_limiter := initial_state.get(API_RATE_LIMITER_STATE)) is not None:
            api_limiter.reset()

    reset()
    agent_pool.set_project_dir(Path.cwd().resolve())
    handoff_store.set_project_dir(Path.cwd().resolve())
    yield app
    reset()


@pytest.fixture
async def session() -> AsyncIterator[AsyncSession]:
    async with await get_session() as s:
        yield s


@pytest.fixture
async def seed_data(session: AsyncSession):
    """Populate the DB with test data."""
    now = datetime.now(timezone.utc)

    # Task runs
    run1 = TaskRun(
        issue_number="42",
        role="developer",
        status="done",
        current_step="complete",
        branch_name="feat/login",
        total_cost_usd=Decimal("1.50"),
        project_slug="myproject",
        started_at=now - timedelta(hours=2),
        ended_at=now - timedelta(hours=1),
    )
    run2 = TaskRun(
        issue_number="43",
        role="triage",
        status="failed",
        current_step="develop",
        branch_name="feat/signup",
        total_cost_usd=Decimal("0.75"),
        error_message="Tests failed",
        project_slug="myproject",
        started_at=now - timedelta(hours=1),
        ended_at=now - timedelta(minutes=30),
    )
    run3 = TaskRun(
        issue_number="44",
        role="developer",
        status="developing",
        current_step="develop",
        branch_name="feat/dashboard",
        total_cost_usd=Decimal("0.25"),
        project_slug="myproject",
        started_at=now - timedelta(minutes=10),
    )
    session.add_all([run1, run2, run3])
    await session.flush()

    # Step executions for run1
    steps = [
        StepExecution(
            task_run_id=run1.id,
            step_name="sync",
            status="done",
            cost_usd=Decimal("0.10"),
            duration_ms=5000,
            started_at=now - timedelta(hours=2),
            ended_at=now - timedelta(hours=2) + timedelta(seconds=5),
        ),
        StepExecution(
            task_run_id=run1.id,
            step_name="develop",
            status="done",
            cost_usd=Decimal("1.20"),
            duration_ms=300000,
            started_at=now - timedelta(hours=2) + timedelta(seconds=5),
            ended_at=now - timedelta(hours=2) + timedelta(minutes=5, seconds=5),
        ),
    ]
    session.add_all(steps)

    # Cost records
    costs = [
        CostRecord(
            task_run_id=run1.id,
            phase="develop",
            issue="42",
            model="opus",
            input_tokens=10000,
            output_tokens=5000,
            cost_usd=Decimal("0.80"),
            duration_ms=15000,
            recorded_at=now - timedelta(hours=1, minutes=30),
        ),
        CostRecord(
            task_run_id=run1.id,
            phase="review",
            issue="42",
            model="sonnet",
            input_tokens=5000,
            output_tokens=2000,
            cost_usd=Decimal("0.30"),
            duration_ms=8000,
            recorded_at=now - timedelta(hours=1, minutes=15),
        ),
        CostRecord(
            task_run_id=run2.id,
            phase="develop",
            issue="43",
            model="opus",
            input_tokens=8000,
            output_tokens=4000,
            cost_usd=Decimal("0.60"),
            duration_ms=12000,
            recorded_at=now - timedelta(minutes=45),
        ),
    ]
    session.add_all(costs)

    await session.commit()
    return {"runs": [run1, run2, run3], "costs": costs}


@pytest.fixture
async def client(dashboard_app):
    """Shared dashboard test client, pre-armed with a valid CSRF/origin pair.

    Router-level `require_same_origin_csrf` (#1204) now guards every mutating
    route by construction, so a mutating request needs a matching Origin header
    and CSRF cookie/header pair even for routes that were never individually
    opted in before. Setting it once here, rather than per call site, is what
    `csrf_request_headers()`'s own docstring recommends to avoid duplicating it
    across the (now much larger) set of tests that post to a guarded route; a
    GET request is unaffected since the guard no-ops for safe methods.
    """
    app = dashboard_app
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        ac.headers.update(csrf_request_headers(ac))
        yield ac


@pytest.fixture
async def client_no_raise(dashboard_app):
    """`client`, except an unhandled exception comes back as the catch-all's 500 instead of being re-raised.

    Only a test that asserts on that 500 takes this one: with the raising `client`, a real crash in any other
    test fails with its traceback instead of passing as an opaque `{"detail": "Internal error"}`.
    """
    transport = ASGITransport(app=dashboard_app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        ac.headers.update(csrf_request_headers(ac))
        yield ac


@pytest.fixture
def fake_runtime() -> Iterator[Any]:
    """The shared fake ``AgentRuntime``, installed as the process-wide runtime for the test.

    Every test that needs a coding agent (CLI tests, the dashboard's ``start_command()`` and
    ``start_agent()`` tests, core steps) takes this one rather than building a ``MagicMock`` runtime, so a
    change to the runtime contract is made in ``tests/process_fakes.py`` only. ``spawn_calls`` records each
    spawn; its processes stay alive until the test calls ``finish()``, and any left open are finished here.
    """
    import sova.ipc.runtime as runtime_module
    from tests.process_fakes import FakeAgentRuntime

    previous = runtime_module._runtime
    fake = FakeAgentRuntime()
    runtime_module.set_runtime(fake)
    yield fake
    for process in fake.processes:
        process.finish()
    runtime_module._runtime = previous


@pytest.fixture
def fake_provider() -> Iterator[Any]:
    """A fake text-only ``LLMProvider`` installed as the process-wide provider for the test."""
    from sova.llm import client
    from tests.process_fakes import FakeLLMProvider

    previous = client._provider
    fake = FakeLLMProvider()
    client.set_provider(fake)
    yield fake
    client._provider = previous


@pytest.fixture
def quiet_logs() -> Iterator[None]:
    """Keep a CLI command from rewiring process-wide logging, and send structlog output to a throwaway sink.

    The suite's logging goes to ``sys.stdout`` (see ``configure_test_logging()``), which a ``CliRunner`` captures
    into ``result.stdout``, while production logs to stderr. A test of a command whose stdout is a contract
    (`linked-issues` prints JSON, `pr-verdict` prints one word) takes this so it can assert on that stream whole;
    a test that needs a log event uses ``structlog.testing.capture_logs()``, which does not depend on the sink.

    ``sova run`` also calls production ``setup_logging()``, which reconfigures structlog for the whole process
    with ``cache_logger_on_first_use``, so every module logger first used during that run stays bound to the
    ``CliRunner``'s stderr and rotating log handler, both closed afterwards, and a later test on the same
    xdist worker fails with "I/O operation on closed file". It is replaced here by a no-op: the rotation
    behaviour it sets up is covered by ``tests/test_logging_rotation.py``.
    """
    with open(os.devnull, "w", encoding="utf-8") as sink, pytest.MonkeyPatch.context() as mp:
        mp.setattr("sova.utils.logging.setup_logging", lambda **_kwargs: None)
        structlog.configure(logger_factory=structlog.PrintLoggerFactory(file=sink))
        yield
    configure_test_logging()


@pytest.fixture
def fake_gh(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> Any:
    """A scripted ``gh`` at the front of PATH for this test only; unscripted calls exit 1 and are recorded."""
    from tests.process_fakes import FakeGh

    gh = FakeGh(tmp_path_factory.mktemp("fake-gh"))
    monkeypatch.setenv("PATH", f"{gh.directory}{os.pathsep}{os.environ.get('PATH', '')}")
    return gh


@pytest.fixture
def stub_agent_clis(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Stub ``claude`` and ``codex`` at the front of PATH, each answering ``--version`` with ``1.0.0 (stub)``.

    For a test that reaches an availability probe (``sova doctor``'s checks, the Connections catalog): the real CLIs
    are refused by ``_no_real_side_effects``, and whether one is installed must not change the result. Returns the
    stub directory.
    """
    directory = tmp_path_factory.mktemp("agent-clis")
    for name in _REAL_AGENT_CLIS:
        stub = directory / name
        stub.write_text('#!/bin/sh\necho "1.0.0 (stub)"\n', encoding="utf-8")
        stub.chmod(0o755)
    monkeypatch.setenv("PATH", f"{directory}{os.pathsep}{os.environ.get('PATH', '')}")
    return directory


@pytest.fixture
def git_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A real git repository under ``tmp_path`` on ``main`` with one commit, set as the working directory."""
    from tests.process_fakes import init_git_project

    root = init_git_project(tmp_path / "project")
    monkeypatch.chdir(root)
    return root


async def _wait_for_idle_database(timeout: float = 5.0) -> bool:
    """Wait until no connection is checked out: cancelling a task mid-query strands its aiosqlite connection.

    False when a connection is still checked out after *timeout*.
    """
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        await asyncio.sleep(0.05)
        pools = [engine.pool for engine, _factory in _dbs._engines.values()]
        if _dbs._engine is not None:
            pools.append(_dbs._engine.pool)
        if not any(getattr(pool, "checkedout", lambda: 0)() for pool in pools):
            return True
    return False


@pytest.fixture
async def project_agents(git_project: Path, fake_runtime: Any, fake_gh: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    """A real ``ProjectAgents`` for ``git_project``, registered as the dashboard's default project pool.

    ``start_agent()`` and ``start_command()`` run unpatched against it: the real project directory, git
    repository and database, with only the agent (``fake_runtime``) and ``gh`` (``fake_gh``) faked. Taking
    ``fake_runtime`` first makes its processes outlive the teardown here, which cancels the background tasks
    the start left running so no finalizer runs against a finished test.
    """
    from sova.runs import pool as agent_pool
    from sova.runs.resource import cancel_background_tasks

    pool = agent_pool.ProjectAgents(project_dir=git_project.resolve())
    monkeypatch.setitem(agent_pool._projects, agent_pool._DEFAULT_SLUG, pool)
    agent_pool.set_project_dir(git_project)
    yield pool
    idle = await _wait_for_idle_database()
    await cancel_background_tasks()
    assert idle, "database still busy at teardown: cancelling background tasks may strand a connection"


@contextmanager
def restored_default_project() -> Iterator[None]:
    """Undo what ``create_app(project_dir=...)`` leaves process-wide: the agent pool's and the handoff store's
    default project dir (including the unset case) and the default pool's project dir.

    Every test runs inside one (``pytest_runtest_protocol``), so a later test does not resolve this one's project.
    A fixture or helper needs its own only to undo the default before its test ends.
    """
    from sova.runs import handoff_store
    from sova.runs import pool as agent_pool

    pool_dir = agent_pool._default_project_dir
    handoff_dir = handoff_store._default_project_dir
    # The whole pool mapping, and each pool's project dir: create_app() may replace a slug's pool object or register
    # new slugs, and restoring only the captured object's dir would leave the dict pointing at the temp project.
    saved_projects = dict(agent_pool._projects)
    saved_dirs = {slug: pa.project_dir for slug, pa in saved_projects.items()}
    try:
        yield
    finally:
        agent_pool._default_project_dir = pool_dir
        handoff_store._default_project_dir = handoff_dir
        agent_pool._projects.clear()
        agent_pool._projects.update(saved_projects)
        for slug, pa in saved_projects.items():
            pa.project_dir = saved_dirs[slug]


# A hook, not an autouse fixture: it must end after ``monkeypatch`` is undone, which can put back a default another
# fixture set.
@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol() -> Iterator[None]:
    with restored_default_project():
        return (yield)


INVARIANTS_DIR = Path(__file__).parent.parent / "invariants"

DASHBOARD_DIR = Path(__file__).parent.parent / "sova" / "dashboard"
AGENTS_PAGE_JS_DIR = DASHBOARD_DIR / "static" / "js" / "pages" / "agents"
WORK_PAGE_JS_DIR = DASHBOARD_DIR / "static" / "js" / "pages" / "work"


@functools.cache
def agents_page_source() -> str:
    """The Work page markup (the former Agents page) followed by every ES module it loads, as one string.

    The page's script lives in `static/js/pages/agents/*.js` and `static/js/pages/work/*.js`, not inline in
    `work.html`, so a source-level assertion about its JS (there is no JS test harness) searches this.
    Cached: the files do not change during a run and a test may call it many times. Assert on
    markup (an element id) against the rendered response instead, which this string is not.
    """
    parts = [(DASHBOARD_DIR / "templates" / "work.html").read_text(encoding="utf-8")]
    parts += [p.read_text(encoding="utf-8") for p in sorted(AGENTS_PAGE_JS_DIR.glob("*.js"))]
    parts += [p.read_text(encoding="utf-8") for p in sorted(WORK_PAGE_JS_DIR.glob("*.js"))]
    return "\n".join(parts)


def page_source(page: str) -> str:
    """A page's template followed by every ES module in its `static/js/pages/<page>/` folder, as one string.

    A moved page's script lives in its modules, not inline in `<page>.html` (#1278), so a source-level assertion
    about its JS searches this. A function is still found by its `function name(` text, and each module keeps a
    function's related constants beside it. Assert on markup against the rendered response instead.
    """
    parts = [(DASHBOARD_DIR / "templates" / f"{page}.html").read_text(encoding="utf-8")]
    parts += [
        p.read_text(encoding="utf-8") for p in sorted((DASHBOARD_DIR / "static" / "js" / "pages" / page).rglob("*.js"))
    ]
    return "\n".join(parts)


# Default date for commits that stand for settled history, well outside any
# recency window an invariant applies.
INVARIANT_REPO_EPOCH = "2020-01-01T12:00:00+00:00"


class InvariantRepo:
    """A throwaway clone of a bare ``origin``, with ``main`` pushed so ``origin/main`` exists.

    The scripts under ``invariants/`` judge a branch against ``origin/main``, so
    their tests need a real remote-tracking ref rather than a single local repo.
    Global and system git config are ignored, so a developer's signing or hook
    settings cannot change the outcome. Shared here rather than copied per test
    module: every invariant test needs the same setup, and SonarCloud's new-code
    duplication gate counts near-identical helper bodies.
    """

    def __init__(self, root: Path) -> None:
        self._attach(root)
        self.git("init", "-q", "--bare", "--initial-branch=main", str(self.origin), cwd=root)
        self.git("clone", "-q", str(self.origin), str(self.dir), cwd=root)
        # Also in each repository's own config, which copies carry, for a git call made without self.env.
        for repo in (self.origin, self.dir):
            self.git("config", "gc.auto", "0", cwd=repo)
            self.git("config", "maintenance.auto", "false", cwd=repo)
        self.git("checkout", "-q", "-b", "main")
        self.write("README.md", "# project\n")
        self.land_on_main("chore(docs): init")

    def _attach(self, root: Path) -> None:
        from tests.process_fakes import NO_BACKGROUND_MAINTENANCE

        self.origin = root / "origin.git"
        self.dir = root / "work"
        # Built from os.environ, but this may run in a session or module fixture, before the function-scoped
        # _isolate_git_location_env, so the git location variables are dropped here too.
        self.env = {
            **{key: value for key, value in os.environ.items() if key not in GIT_LOCATION_VARS},
            **NO_BACKGROUND_MAINTENANCE,
            "GIT_AUTHOR_NAME": "Test",
            "GIT_AUTHOR_EMAIL": "test@example.com",
            "GIT_COMMITTER_NAME": "Test",
            "GIT_COMMITTER_EMAIL": "test@example.com",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_SYSTEM": os.devnull,
        }

    def copy_to(self, root: Path) -> InvariantRepo:
        """An independent repository at *root* with this one's history, built by copying, not by git.

        Copying two small directories costs a fraction of the git processes that built them, which
        is most of a real-git test's setup (issue #1191). The clone's ``origin`` URL is an absolute
        path, so it is pointed at the copied remote.
        """
        shutil.copytree(self.origin, root / "origin.git", symlinks=True)
        shutil.copytree(self.dir, root / "work", symlinks=True)
        copy = InvariantRepo.__new__(InvariantRepo)
        copy._attach(root)
        config = copy.dir / ".git" / "config"
        text = config.read_text(encoding="utf-8")
        relinked = re.sub(r"(?m)^(\s*url = ).*$", lambda m: m.group(1) + str(copy.origin), text)
        assert relinked != text, "the clone has no origin URL to relink"
        config.write_text(relinked, encoding="utf-8")
        # The copied index holds the originals' inode and ctime, which git's plumbing (`diff-index`,
        # `diff-files`) reads as every tracked file modified; porcelain refreshes it, plumbing does not.
        copy.git("update-index", "-q", "--refresh")
        return copy

    def git(self, *args: str, cwd: Path | None = None, when: str | None = None) -> str:
        env = dict(self.env)
        if when:
            env["GIT_AUTHOR_DATE"] = when
            env["GIT_COMMITTER_DATE"] = when
        result = subprocess.run(
            ["git", *args], cwd=cwd or self.dir, env=env, capture_output=True, text=True, check=True
        )
        return result.stdout.strip()

    def write(self, path: str, content: str) -> None:
        target = self.dir / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    def commit(self, message: str, when: str | None = None) -> str:
        self.git("add", "-A")
        self.git("commit", "-q", "-m", message, when=when)
        return self.git("rev-parse", "HEAD")

    def land_on_main(self, message: str, when: str | None = INVARIANT_REPO_EPOCH) -> str:
        """Commit on main and push it, as if another PR had just merged."""
        sha = self.commit(message, when=when)
        self.git("push", "-q", "origin", "main")
        return sha

    def move_base(self, files: dict[str, str]) -> None:
        """Land *files* on origin's main from another clone. This one learns of it only by fetching."""
        other = self.dir.parent / "other"
        if not other.exists():
            self.git("clone", "-q", str(self.origin), str(other), cwd=self.dir.parent)
        for path, content in files.items():
            (other / path).parent.mkdir(parents=True, exist_ok=True)
            (other / path).write_text(content, encoding="utf-8")
        self.git("add", "-A", cwd=other)
        self.git("commit", "-q", "-m", "feat(docs): the base moves", cwd=other)
        self.git("push", "-q", "origin", "main", cwd=other)

    def start_branch(self, name: str = "feat/work") -> None:
        self.git("checkout", "-q", "-b", name)

    def run(self, script: str, **env: str) -> subprocess.CompletedProcess[str]:
        """Run ``invariants/<script>`` against this repo, as the pre-push hook does."""
        return subprocess.run(
            ["bash", str(INVARIANTS_DIR / script), str(self.dir), "main"],
            env={**self.env, **env},
            capture_output=True,
            text=True,
        )


@pytest.fixture(scope="session", autouse=True)
def _git_templates_dir(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """Point ``process_fakes.GitTemplates`` at this worker's temporary directory and the fixed build environment.

    Building waits for first use, and runs under ``TEMPLATE_BUILD_ENV``, not the requesting test's environment. At
    session end every template this worker built must be byte for byte as built: a test that wrote into one
    would have handed its changes to every later test that copied it.
    """
    from tests.process_fakes import GitTemplates

    GitTemplates.factory = tmp_path_factory
    GitTemplates.environ = TEMPLATE_BUILD_ENV
    yield
    GitTemplates.assert_unchanged()


@pytest.fixture(scope="session")
def _invariant_repo_template(tmp_path_factory: pytest.TempPathFactory) -> InvariantRepo:
    """The fresh InvariantRepo every test starts from, built once per worker and copied per test."""
    return InvariantRepo(tmp_path_factory.mktemp("invariant-repo-template"))


@pytest.fixture
def invariant_repo(tmp_path: Path, _invariant_repo_template: InvariantRepo) -> InvariantRepo:
    return _invariant_repo_template.copy_to(tmp_path)


@pytest.fixture(scope="module")
def invariant_history(
    tmp_path_factory: pytest.TempPathFactory, _invariant_repo_template: InvariantRepo
) -> Callable[..., InvariantRepo]:
    """Build a repository history once per module, and hand each test its own copy of it.

    ``invariant_history(dest, build, *args)`` runs ``build(repo, *args)`` on a fresh
    InvariantRepo the first time the module asks for that ``(build, args)`` pair, then
    returns a copy of the result at ``dest`` (usually ``tmp_path``). Use it when several
    tests, or parametrized cases, start from the same commits: each history is built by
    git once instead of once per test. ``build``'s return value is discarded, so a test
    that needs a commit reads it back from a ref.
    """
    built: dict[tuple[object, ...], InvariantRepo] = {}

    def copy_of(dest: Path, build: Callable[..., object], *args: object) -> InvariantRepo:
        key = (build, *args)
        if key not in built:
            repo = _invariant_repo_template.copy_to(tmp_path_factory.mktemp("invariant-history"))
            build(repo, *args)
            built[key] = repo
        return built[key].copy_to(dest)

    return copy_of


def full_stash_pathspecs(
    excluded: tuple[str, ...], cwd: Path | None = None, *, timeout: float = 300
) -> tuple[str, ...]:
    """`runtime_stash_pathspecs()` when git ignores none of the runtime paths: every one is excluded."""
    from sova.git.artifact_exclusions import exclude_pathspecs

    return exclude_pathspecs(excluded)


@pytest.fixture
def stub_collision_cleanup() -> Iterator[None]:
    """Stub the untracked-file collision cleanup around mocked git calls.

    Tests of `sync_branch`, the address-review rebase and the dashboard's branch-freeing stash script `run` call by
    call; the cleanup and the stash-pathspec probe (`sova/git/untracked_collisions.py`) have their own tests and would
    consume scripted results. The probe stub excludes every runtime path, as when none of them is ignored.
    Apply it with `pytest.mark.usefixtures("stub_collision_cleanup")` to those mocked-`run` classes only: tests that
    use a real repository must run the real cleanup, so it is deliberately not autouse.
    """
    with (
        patch("sova.git.branch.clear_conflicting_runtime_files", new_callable=AsyncMock),
        patch("sova.git.branch.set_aside_conflicting_specs", new_callable=AsyncMock),
        patch("sova.git.rebase.clear_conflicting_runtime_files", new_callable=AsyncMock),
        patch("sova.runs.context.clear_conflicting_runtime_files", new_callable=AsyncMock),
        patch("sova.runs.context.set_aside_conflicting_specs", new_callable=AsyncMock),
        patch("sova.git.branch.runtime_stash_pathspecs", AsyncMock(side_effect=full_stash_pathspecs)),
        patch("sova.git.rebase.runtime_stash_pathspecs", AsyncMock(side_effect=full_stash_pathspecs)),
        patch(
            "sova.runs.context.runtime_stash_pathspecs",
            AsyncMock(side_effect=full_stash_pathspecs),
        ),
    ):
        yield


def pytest_collection_finish(session: pytest.Session) -> None:
    # On CI, the first module's collection then scans only that module's objects, not collection's.
    if os.environ.get("CI"):
        gc.collect()
        gc.freeze()
