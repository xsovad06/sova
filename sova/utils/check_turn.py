"""The machine-wide turn: one full check runs at a time per user account (issue #1749).

Two full test suites at once slow each other enough on a small machine to be killed at their timeout. Every
full check a pipeline step runs therefore takes one kernel lock first (``fcntl.flock`` on
``~/.config/sova/check-turn.lock``, beside the agent leases) and starts its own timeout only once it holds it.

The kernel drops the lock when its holder exits, however it exits, so there is no stale lock to clean up. The
file is never deleted: unlinking it would let two processes lock two different inodes. Python opens files
close-on-exec, so no child inherits the lock and a leftover test process cannot keep the turn. Any waiter may win
the next turn (there is no queue order); the caller's *max_wait* bounds the wait.

The file's content describes the holder and is for display only: it never decides who holds the turn.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path

from sova.utils.agent_leases import LeaseUnreadableError, enclosing_marker_pid, live_record_pid, process_record
from sova.utils.files import read_text_or_none
from sova.utils.logging import get_logger
from sova.utils.process import is_process_alive

try:
    import fcntl
except ImportError:  # a platform without POSIX locks: every check runs without the turn
    fcntl = None  # type: ignore[assignment]

log = get_logger(component="utils.check_turn")

_LOCK_PATH = Path.home() / ".config" / "sova" / "check-turn.lock"

# Set to the holder's pid in the environment of a check that holds the turn, so a check it starts in turn (a suite
# that calls `make check-fast`) runs inside that turn instead of waiting for its own ancestor. Honoured only while
# the pid it names is an ancestor, as LEASE_ENV_KEY is.
CHECK_TURN_ENV_KEY = "SOVA_CHECK_TURN_PID"

# Names a folder in the environment of an agent a pipeline step started. `sova checks turn` keeps a file there while
# it waits, so the step can leave that wait out of its deadlines (`agent_waits_excluded()` in sova/core/full_check.py).
CHECK_WAIT_DIR_ENV_KEY = "SOVA_CHECK_WAIT_DIR"

# Describes, in an agent's environment, the run that started it (TurnOwner as JSON), so a turn that the agent's own
# check holds names that run and not only a folder.
CHECK_TURN_OWNER_ENV_KEY = "SOVA_CHECK_TURN_OWNER"

_POLL_SECONDS = 1.0

# Seconds between two progress reports of one wait, well under the watchdog's no-output thresholds.
_REPORT_SECONDS = 60.0

UNKNOWN_HOLDER = "holder unknown"


class TurnState(StrEnum):
    """How an attempt to take the turn ended."""

    HELD = "held"
    INHERITED = "inherited"  # an ancestor's check holds it
    UNAVAILABLE = "unavailable"  # it cannot be taken here at all (no lock support, unwritable home)
    TIMED_OUT = "timed_out"  # another check still held it after max_wait


@dataclass(frozen=True)
class TurnOwner:
    """Who takes the turn, shown to the runs that wait for it. Run ids are per project, so all three are shown."""

    project: str
    run_id: str = ""
    issue: str = ""

    def mark_env(self, env: dict[str, str]) -> None:
        """Name this owner in the environment *env* of an agent it starts."""
        env[CHECK_TURN_OWNER_ENV_KEY] = json.dumps(asdict(self))

    @classmethod
    def from_env(cls) -> TurnOwner:
        """The run that started this process, or the current folder when none did."""
        try:
            record = json.loads(os.environ.get(CHECK_TURN_OWNER_ENV_KEY, ""))
            return cls(**{name: str(record[name]) for name in ("project", "run_id", "issue")})
        except (ValueError, KeyError, TypeError):
            return cls(project=str(Path.cwd()))


@dataclass
class CheckTurn:
    """The outcome of ``acquire_check_turn()``; pass it to ``release_check_turn()`` when the check has ended."""

    state: TurnState
    waited_seconds: float = 0.0
    holder: str = ""  # TIMED_OUT: the check that held it at the last look
    reason: str = ""  # UNAVAILABLE: why
    _fd: int | None = field(default=None, repr=False)

    @property
    def runs_alone(self) -> bool:
        """Whether no other full check can be running, so this one may use the worker share of a single check."""
        return self.state in (TurnState.HELD, TurnState.INHERITED)

    def mark_env(self, env: dict[str, str]) -> dict[str, str]:
        """Mark *env* (in place, and returned) for the check's subprocess when this process holds the turn."""
        if self.state is TurnState.HELD:
            env[CHECK_TURN_ENV_KEY] = str(os.getpid())
        return env


def _describe_holder() -> str:
    """The current holder in words, or ``UNKNOWN_HOLDER`` when its details are missing, partial or out of date."""
    text = read_text_or_none(_LOCK_PATH) or ""
    try:
        pid = live_record_pid(text)
    except LeaseUnreadableError:
        pid = None
    if pid is None:
        return UNKNOWN_HOLDER
    record = json.loads(text)
    details = [f"issue {record['issue']}"] if record.get("issue") else []
    details += [str(record.get("project", "")), f"pid {pid}", f"since {record.get('since', '?')}"]
    name = f"run #{record['run_id']}" if record.get("run_id") else "a check"
    return f"{name} ({', '.join(part for part in details if part)})"


def _write_holder(fd: int, owner: TurnOwner) -> None:
    """Describe *owner* in the lock file. Best effort: a failure only leaves waiters with an unknown holder."""
    record = {
        **(process_record(os.getpid()) or {}),
        "run_id": owner.run_id,
        "issue": owner.issue,
        "project": owner.project,
        "since": time.strftime("%H:%M:%S"),
    }
    try:
        os.ftruncate(fd, 0)
        os.pwrite(fd, json.dumps(record).encode("utf-8"), 0)
    except OSError:
        log.debug("check_turn.holder_write_failed", exc_info=True)


def _open_lock() -> int:
    _LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    return os.open(_LOCK_PATH, os.O_RDWR | os.O_CREAT, 0o600)


def ensure_lock_file() -> None:
    """Create the lock file: a Linux sandbox grants no write to a path that does not exist when it starts."""
    try:
        os.close(_open_lock())
    except OSError:
        log.warning("check_turn.lock_create_failed", exc_info=True)


def _try_lock(fd: int) -> bool:
    """Take the lock without blocking; False when another check holds it. Any other failure raises ``OSError``."""
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


def _report_wait(on_wait: Callable[[str, float], None], waited: float) -> bool:
    """Tell *on_wait* who holds the turn; False when it is too early to name the holder and nothing was reported.

    A report that fails (a closed stderr) must not end the wait or read as a lock failure.
    """
    holder = _describe_holder()
    # Two checks that start together: the winner may not have described itself yet, so look once more.
    if holder == UNKNOWN_HOLDER and waited < _POLL_SECONDS:
        return False
    try:
        on_wait(holder, waited)
    except Exception:  # noqa: BLE001 (progress is for display only; the caller's report may raise anything)
        log.warning("check_turn.wait_report_failed", exc_info=True)
    return True


async def _wait_for_lock(fd: int, max_wait: float, on_wait: Callable[[str, float], None] | None) -> CheckTurn:
    """Poll for the lock on *fd* until it is HELD, UNAVAILABLE or TIMED_OUT; *fd* stays the caller's to close."""
    start = time.monotonic()
    next_report = 0.0
    while True:
        waited = time.monotonic() - start
        try:
            if _try_lock(fd):
                return CheckTurn(TurnState.HELD, waited_seconds=waited)
        except OSError as exc:
            reason = f"{_LOCK_PATH} cannot be locked: {exc}"
            return CheckTurn(TurnState.UNAVAILABLE, waited_seconds=waited, reason=reason)
        if waited >= max_wait:
            return CheckTurn(TurnState.TIMED_OUT, waited_seconds=waited, holder=_describe_holder())
        if on_wait is not None and waited >= next_report and _report_wait(on_wait, waited):
            next_report = waited + _REPORT_SECONDS
        await asyncio.sleep(min(_POLL_SECONDS, max_wait - waited))


async def acquire_check_turn(
    owner: TurnOwner,
    *,
    max_wait: float,
    on_wait: Callable[[str, float], None] | None = None,
) -> CheckTurn:
    """Wait up to *max_wait* seconds for the turn and say how that ended.

    *on_wait* is called with the holder and the seconds waited so far when the turn is busy, then about once a
    minute until the wait ends. Cancelling the caller ends the wait and leaves nothing behind. A lock that cannot
    be taken for a technical reason is UNAVAILABLE at once, never retried: the check should then run without it.
    """
    if enclosing_marker_pid(CHECK_TURN_ENV_KEY) is not None:
        return CheckTurn(TurnState.INHERITED)
    if fcntl is None:
        return CheckTurn(TurnState.UNAVAILABLE, reason="this platform has no file locks")
    try:
        fd = _open_lock()
    except OSError as exc:
        return CheckTurn(TurnState.UNAVAILABLE, reason=f"{_LOCK_PATH} cannot be opened: {exc}")

    held = False
    try:
        turn = await _wait_for_lock(fd, max_wait, on_wait)
        if turn.state is TurnState.HELD:
            _write_holder(fd, owner)
            turn._fd = fd
            held = True
        return turn
    finally:
        if not held:
            os.close(fd)  # gives the lock back too, if it was taken before the failure


@contextmanager
def announced_wait() -> Iterator[None]:
    """Tell the pipeline step that started this agent, if any, that the block waits for the turn.

    Best effort: a wait that cannot be announced only keeps counting against the step's deadline.
    """
    folder = os.environ.get(CHECK_WAIT_DIR_ENV_KEY)
    if not folder:
        yield
        return
    marker = Path(folder) / str(os.getpid())
    try:
        marker.touch()
    except OSError:
        log.debug("check_turn.announce_failed", exc_info=True)
    try:
        yield
    finally:
        try:
            marker.unlink(missing_ok=True)
        except OSError:
            log.debug("check_turn.announce_clear_failed", exc_info=True)


def wait_is_announced(folder: Path) -> bool:
    """Whether a live process announces a wait in *folder*; the file of a killed one does not count."""
    try:
        names = os.listdir(folder)
    except OSError:
        return False
    return any(name.isdigit() and is_process_alive(int(name)) for name in names)


def release_check_turn(turn: CheckTurn) -> None:
    """Give the turn back; a no-op for a turn this process does not hold."""
    fd, turn._fd = turn._fd, None
    if fd is None:
        return
    with suppress(OSError):  # only the holder's description, which never decides who holds the turn
        os.ftruncate(fd, 0)
    try:
        # Not left to close() alone: a child forked but not yet exec'd still shares this open file.
        fcntl.flock(fd, fcntl.LOCK_UN)
    except OSError:
        log.warning("check_turn.release_failed", exc_info=True)
    finally:
        os.close(fd)
