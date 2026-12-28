"""In-process record of which background daemons should run, and when each last completed a cycle.

Process-local on purpose: it describes only the running process, and it stays readable while a project's database is
down. The dashboard lifespan registers what it expects to run, each loop records its own cycles, and the hub's
``/api/health`` reads ``snapshot()``. A single-project server's loops write here too, but nothing reports them.

A *project_dir* of ``None`` stands for the server itself: a daemon that exists once per process, not per project.
"""

from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import StrEnum
from pathlib import Path
from typing import TypedDict

from sova.utils.formatting import iso_utc

SUPERVISOR = "supervisor"
PR_MONITOR = "pr_monitor"
MERGE_QUEUE_MONITOR = "merge_queue_monitor"
REVIEW_REQUESTS = "review_requests"
WATCHDOG = "watchdog"
LIVENESS_SWEEP = "liveness_sweep"
RECOVERY = "recovery"
OVERSIGHT = "oversight"

# A daemon is stalled after this many intervals without a successful cycle, and never sooner than the floor, which
# absorbs a long cycle or a short external outage of a daemon that polls every few seconds.
STALE_INTERVALS = 3
STALE_FLOOR_SECONDS = 300.0


class DaemonState(StrEnum):
    OK = "ok"
    STARTING = "starting"
    STALLED = "stalled"
    OFF = "off"


class DaemonReport(TypedDict):
    """One daemon in the health payload: never exception text, paths or credentials."""

    state: str
    last_cycle_at: str | None
    interval_s: float


@dataclass(slots=True)  # slots: _update() setting a misspelled field raises
class _Daemon:
    enabled: bool
    interval_s: float
    registered_at: float
    task: asyncio.Task | None = None
    start_failed: bool = False
    last_cycle: float | None = None
    last_cycle_at: datetime | None = None
    busy_until: float = 0.0
    retry_granted: bool = False


_clock = time.monotonic  # read at call time, so a test can replace it
_lock = threading.Lock()
_daemons: dict[str | None, dict[str, _Daemon]] = {}


def _stale_after(interval_s: float) -> float:
    return max(STALE_INTERVALS * interval_s, STALE_FLOOR_SECONDS)


def daemon_state(
    *,
    enabled: bool,
    exited: bool,
    interval_s: float,
    registered_at: float,
    last_cycle: float | None,
    now: float,
    busy_until: float = 0.0,
) -> DaemonState:
    """The staleness rule; the four times are readings of one monotonic clock."""
    if not enabled:
        return DaemonState.OFF
    since = last_cycle if last_cycle is not None else registered_at
    due = since + _stale_after(interval_s)
    if exited or now > max(due, busy_until):
        return DaemonState.STALLED
    return DaemonState.STARTING if last_cycle is None else DaemonState.OK


def _state(daemon: _Daemon, now: float) -> DaemonState:
    return daemon_state(
        enabled=daemon.enabled,
        exited=daemon.start_failed or (daemon.task is not None and daemon.task.done()),
        interval_s=daemon.interval_s,
        registered_at=daemon.registered_at,
        last_cycle=daemon.last_cycle,
        now=now,
        busy_until=daemon.busy_until,
    )


def _key(project_dir: Path | None) -> str | None:
    return str(project_dir.resolve()) if project_dir is not None else None


def _put(project_dir: Path | None, name: str, *, enabled: bool, interval_s: float, task: asyncio.Task | None) -> None:
    key = _key(project_dir)
    entry = _Daemon(enabled=enabled, interval_s=interval_s, registered_at=_clock(), task=task)
    with _lock:
        _daemons.setdefault(key, {})[name] = entry


def register(project_dir: Path | None, name: str, *, enabled: bool, interval_s: float) -> None:
    """Record whether a daemon should run, before anything starts it, so one that never starts is still reported."""
    _put(project_dir, name, enabled=enabled, interval_s=interval_s, task=None)


def loop_started(project_dir: Path | None, name: str, *, interval_s: float) -> None:
    """Called by the daemon's own loop before its first cycle: from here on, its task exiting reads as stalled."""
    _put(project_dir, name, enabled=True, interval_s=interval_s, task=asyncio.current_task())


def _update(project_dir: Path | None, name: str, **changes: object) -> None:
    """Change a registered daemon; one nobody registered (or a cleared registry) is left alone."""
    key = _key(project_dir)
    with _lock:
        entry = _daemons.get(key, {}).get(name)
        if entry is not None:
            for field, value in changes.items():
                setattr(entry, field, value)


def start_failed(project_dir: Path | None, name: str) -> None:
    """The daemon's start raised: it is stalled at once, not after the startup grace."""
    _update(project_dir, name, start_failed=True)


def mark_off(project_dir: Path | None, name: str) -> None:
    """The daemon was turned off or stopped on purpose. Call it before the task is cancelled."""
    _update(project_dir, name, enabled=False)


def allow_long_cycle(project_dir: Path | None, name: str, *, seconds: float) -> None:
    """The running pass starts work that may take *seconds* by its own time limits: it is not stalled before then.

    The floor is added for the rest of the pass. The allowance ends with the pass (``record_cycle``). A daemon that is
    already stalled, or on the one retry a failed long pass gets, is given none: only a successful cycle renews it.
    """
    key = _key(project_dir)
    now = _clock()
    with _lock:
        entry = _daemons.get(key, {}).get(name)
        if entry is not None and not entry.retry_granted and _state(entry, now) is not DaemonState.STALLED:
            entry.busy_until = now + seconds + STALE_FLOOR_SECONDS


def record_cycle(
    project_dir: Path | None, name: str, *, ok: bool, interval_s: float, enabled: bool | None = None
) -> None:
    """Record one finished pass: only a successful one (*ok*) advances the last cycle time.

    *interval_s* is the loop's current interval, so a settings change shows. *enabled* is for a loop that re-reads its
    own switch; ``None`` keeps the registered value. A failed pass whose long-cycle allowance still holds leaves one
    ordinary stale window for a retry, once per successful cycle, so a single failure never reads as stalled.
    """
    key = _key(project_dir)
    now = _clock()
    with _lock:
        entry = _daemons.get(key, {}).get(name)
        if entry is None:
            return
        entry.interval_s = interval_s
        if enabled is not None:
            entry.enabled = enabled
        if ok:
            entry.last_cycle, entry.last_cycle_at = now, datetime.now(timezone.utc)
            entry.busy_until, entry.retry_granted = 0.0, False
        elif entry.busy_until > now and not entry.retry_granted:
            entry.busy_until, entry.retry_granted = now + _stale_after(interval_s), True
        else:
            entry.busy_until = 0.0


def snapshot(project_dir: Path | None) -> dict[str, DaemonReport]:
    """Every daemon registered for *project_dir*, by name; empty when there is none."""
    key = _key(project_dir)
    now = _clock()
    with _lock:
        return {
            name: DaemonReport(
                state=_state(daemon, now).value,
                last_cycle_at=iso_utc(daemon.last_cycle_at),
                interval_s=daemon.interval_s,
            )
            for name, daemon in _daemons.get(key, {}).items()
        }


def clear() -> None:
    """Forget every daemon (server shutdown, tests), so a task cancelled on the way out never reads as a fault."""
    with _lock:
        _daemons.clear()
