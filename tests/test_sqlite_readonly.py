"""Tests for sova.utils.sqlite_readonly, driven through every reader that opens another project's database with it."""

from __future__ import annotations

import asyncio
import sqlite3
import threading
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import NamedTuple
from unittest.mock import AsyncMock, MagicMock, patch

import aiosqlite
import pytest

from sova.awareness.providers.agent_runs import _safe_query  # noqa: PLC2701
from sova.config.models import FleetConfig
from sova.config.registry import ProjectEntry
from sova.dashboard.services.fleet_manager_service import FleetManagerService
from sova.oversight.fleet import FleetService
from sova.oversight.observation import ProjectSnapshot, _collect_db_data  # noqa: PLC2701
from sova.runs.pool import ProjectAgents
from sova.utils.sqlite_readonly import _close_and_join, read_only_db  # noqa: PLC2701

_LONG_TIMEOUT = 30.0


async def _read_observation(db_path: Path, timeout: float) -> None:
    await _collect_db_data(ProjectSnapshot(slug="test", path=str(db_path.parent.parent)), db_path)


async def _read_fleet(db_path: Path, timeout: float) -> None:
    config = FleetConfig().model_copy(update={"query_timeout_seconds": timeout})
    await FleetService(config)._run_project_queries([("test", db_path)])


async def _read_agent_runs(db_path: Path, timeout: float) -> None:
    with patch("sova.awareness.providers.agent_runs._QUERY_TIMEOUT_SECONDS", timeout):
        await _safe_query("test", db_path, datetime.now(timezone.utc), asyncio.Semaphore(1))


async def _read_fleet_manager(db_path: Path, timeout: float) -> None:
    project_dir = db_path.parent.parent
    with (
        patch("sova.dashboard.services.fleet_manager_service._QUERY_TIMEOUT", timeout),
        patch.object(FleetManagerService, "_read_coderabbit_limit", return_value=0),
    ):
        await FleetManagerService()._get_project_status(
            "test", ProjectEntry(path=str(project_dir)), ProjectAgents(project_dir=project_dir)
        )


@dataclass(frozen=True)
class _Reader:
    """One reader, run with its own timeout and error handling, and the events it logs for each failure."""

    module: str
    read: Callable[[Path, float], Awaitable[None]]
    open_failed: str
    timed_out: str = ""


_OBSERVATION = pytest.param(
    _Reader("sova.oversight.observation", _read_observation, "oversight.observation.db_operational_error"),
    id="observation",  # its timeout lives in the caller that also collects the GitHub data
)
_READERS_WITH_A_TIMEOUT = [
    pytest.param(
        _Reader("sova.oversight.fleet", _read_fleet, "fleet.query_failed", "fleet.query_timeout"),
        id="fleet",
    ),
    pytest.param(
        _Reader(
            "sova.awareness.providers.agent_runs",
            _read_agent_runs,
            "agent_runs.query_failed",
            "agent_runs.query_timeout",
        ),
        id="agent_runs",
    ),
    pytest.param(
        _Reader(
            "sova.dashboard.services.fleet_manager_service",
            _read_fleet_manager,
            "fleet_manager.db_error",
            "fleet_manager.db_timeout",
        ),
        id="fleet_manager",
    ),
]
_READERS = [_OBSERVATION, *_READERS_WITH_A_TIMEOUT]


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    path = tmp_path / "project" / ".claude" / "sova.db"
    path.parent.mkdir(parents=True)
    db = sqlite3.connect(path)
    db.execute(
        "CREATE TABLE task_runs (id, issue_number, role, status, pr_number, handoff_json, error_message, started_at,"
        " total_cost_usd, resumed_from_id)"
    )
    db.close()
    return path


class _Gate:
    """A point aiosqlite's worker thread stops at until the test releases it."""

    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()

    def hold(self) -> None:
        self.entered.set()
        self.release.wait(timeout=5)


def _gate_connection(
    monkeypatch: pytest.MonkeyPatch, db_path: Path, stage: str, gate: _Gate
) -> list[sqlite3.Connection]:
    """Hold the worker inside *stage* (``open``, ``query`` or ``close``) of its raw connection to *db_path*.

    Returns the live list of raw connections opened and not yet closed.
    """
    real_connect = sqlite3.connect
    unclosed: list[sqlite3.Connection] = []

    class GatedConnection(sqlite3.Connection):
        def execute(self, *args: object) -> sqlite3.Cursor:
            if stage == "query":
                gate.hold()
            return super().execute(*args)

        def close(self) -> None:
            if stage == "close":
                gate.hold()
            super().close()
            unclosed.remove(self)

    def gated_connect(database: object, *args: object, **kwargs: object) -> sqlite3.Connection:
        if not str(database).startswith(db_path.as_uri()):  # another connection is not this test's to gate
            return real_connect(database, *args, **kwargs)
        if stage == "open":
            gate.hold()
        connection = real_connect(database, *args, factory=GatedConnection, **kwargs)
        unclosed.append(connection)
        return connection

    monkeypatch.setattr(sqlite3, "connect", gated_connect)
    return unclosed


def _vanish_before_open(monkeypatch: pytest.MonkeyPatch, db_path: Path) -> None:
    """Delete *db_path* between the reader's existence check and its open, so that the open fails."""
    real_connect = sqlite3.connect

    def vanishing_connect(database: object, *args: object, **kwargs: object) -> sqlite3.Connection:
        if str(database).startswith(db_path.as_uri()):
            db_path.unlink()
        return real_connect(database, *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", vanishing_connect)


def _hold_worker_before_stop(monkeypatch: pytest.MonkeyPatch, hold: Callable[[], object]) -> list[threading.Thread]:
    """Make aiosqlite's worker run *hold* before each stop; return the list of workers told to stop."""
    stopped: list[threading.Thread] = []
    real_stop = aiosqlite.Connection.stop

    def held_stop(self: aiosqlite.Connection) -> asyncio.Future | None:
        stopped.append(self._thread)
        self._tx.put_nowait((None, hold))
        return real_stop(self)

    monkeypatch.setattr(aiosqlite.Connection, "stop", held_stop)
    return stopped


def _workers() -> set[threading.Thread]:
    return {t for t in threading.enumerate() if "_connection_worker_thread" in t.name}


class _Outcome(NamedTuple):
    """How a reader finished relative to its worker thread."""

    task: asyncio.Task[None]
    returned_early: bool  # finished while its worker was still held
    alive_at_return: set[threading.Thread]  # not exited at the moment it finished: empty when the helper joins
    outlived: set[threading.Thread]  # still alive after a grace period, so never told to stop


async def _run_past_gate(read: Awaitable[None], gate: _Gate, *, cancels: int = 0) -> _Outcome:
    """Run *read* until its worker is held, cancel it *cancels* times, then release the worker and let *read* finish."""
    others = _workers()  # another test's connection on this worker is not this one's to judge
    alive_at_return: set[threading.Thread] = set()
    task = asyncio.ensure_future(read)
    task.add_done_callback(lambda _: alive_at_return.update(_workers() - others))
    try:
        assert await asyncio.to_thread(gate.entered.wait, 5), "aiosqlite never reached the gate"
        for _ in range(cancels):
            task.cancel()
            await asyncio.sleep(0)
        await asyncio.sleep(0.05)
        returned_early = task.done()
        gate.release.set()
        await asyncio.wait({task}, timeout=5)
        # close() awaits the worker's last post, not its exit, so a stopped worker gets a moment to end. One that was
        # never stopped waits for work forever and is still alive after it.
        left = _workers() - others
        for worker in left:
            worker.join(timeout=1)
        outlived = {worker for worker in left if worker.is_alive()}
    finally:
        gate.release.set()
        for worker in _workers() - others:
            await asyncio.to_thread(worker.join, 5)
    return _Outcome(task, returned_early, alive_at_return, outlived)


@pytest.mark.parametrize("reader", _READERS)
@pytest.mark.parametrize("cancels", [0, 1, 2])
def test_a_failed_open_waits_for_its_worker_thread(
    db_path: Path, monkeypatch: pytest.MonkeyPatch, reader: _Reader, cancels: int
) -> None:
    """aiosqlite does not await the stop after a failed open, so a slow worker outlived the event loop (#1708, #1756).

    ``asyncio.run()`` closes the loop as the CLI does, which is what a worker left running would post its result to.
    """
    gate = _Gate()
    _vanish_before_open(monkeypatch, db_path)

    def hold_then_linger() -> None:
        gate.hold()
        time.sleep(0.05)  # so a reader that did not join finds its worker alive, however late it returns

    stopped = _hold_worker_before_stop(monkeypatch, hold_then_linger)

    with patch(f"{reader.module}.log") as log:
        outcome = asyncio.run(_run_past_gate(reader.read(db_path, _LONG_TIMEOUT), gate, cancels=cancels))

    assert len(stopped) == 1
    assert not outcome.returned_early
    assert outcome.alive_at_return == set()
    if cancels:
        assert outcome.task.cancelled()  # held through the cleanup, never swallowed
    else:
        assert outcome.task.exception() is None
        assert reader.open_failed in [call.args[0] for call in log.warning.call_args_list]


@pytest.mark.parametrize("reader", _READERS)
@pytest.mark.parametrize(("stage", "cancels"), [("open", 1), ("query", 1), ("close", 1), ("close", 2)])
def test_cancellation_closes_the_connection_and_its_worker_thread(
    db_path: Path, monkeypatch: pytest.MonkeyPatch, reader: _Reader, stage: str, cancels: int
) -> None:
    """#1680: a timeout at any stage leaves no open raw connection and no worker thread behind.

    A second cancellation (an inner and an outer timeout can both fire) does not cut the close short.
    """
    gate = _Gate()
    unclosed = _gate_connection(monkeypatch, db_path, stage, gate)

    outcome = asyncio.run(_run_past_gate(reader.read(db_path, _LONG_TIMEOUT), gate, cancels=cancels))

    assert not outcome.returned_early, f"the cancellation reached the caller during the {stage}"
    if stage == "open":  # the only stage whose worker is joined: elsewhere close() has awaited its last post
        assert outcome.alive_at_return == set()
    assert outcome.outlived == set()
    assert unclosed == []
    assert outcome.task.cancelled()


@pytest.mark.parametrize("reader", _READERS_WITH_A_TIMEOUT)
def test_a_timeout_during_the_open_is_reported_once_the_worker_is_gone(
    db_path: Path, monkeypatch: pytest.MonkeyPatch, reader: _Reader
) -> None:
    gate = _Gate()
    unclosed = _gate_connection(monkeypatch, db_path, "open", gate)

    with patch(f"{reader.module}.log") as log:
        outcome = asyncio.run(_run_past_gate(reader.read(db_path, 0.01), gate))

    assert not outcome.returned_early
    assert outcome.alive_at_return == set()
    assert unclosed == []
    assert outcome.task.exception() is None
    assert reader.timed_out in [call.args[0] for call in log.warning.call_args_list]


async def test_a_successful_open_needs_no_executor_slot_to_close(
    db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """close() already awaited the worker, so a busy default executor must not delay a successful collection."""
    to_thread = AsyncMock()
    monkeypatch.setattr(asyncio, "to_thread", to_thread)

    async with read_only_db(db_path) as db:
        await db.execute("SELECT id FROM task_runs")

    to_thread.assert_not_awaited()


async def test_a_failed_close_does_not_replace_the_error_in_flight(
    db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_close = aiosqlite.Connection.close

    async def failing_close(self: aiosqlite.Connection) -> None:
        await real_close(self)
        raise sqlite3.OperationalError("simulated")

    monkeypatch.setattr(aiosqlite.Connection, "close", failing_close)

    in_flight = LookupError("in flight")
    connection = read_only_db(db_path)

    with patch("sova.utils.sqlite_readonly.log") as log, pytest.raises(LookupError) as raised:
        async with connection:
            raise in_flight

    assert raised.value is in_flight
    log.debug.assert_called_once_with("sqlite_readonly.close_failed", db_path=str(db_path), exc_info=True)


async def test_close_and_join_connection_that_is_its_own_worker_thread() -> None:
    """aiosqlite 0.20 and 0.21, which the dependency range allows, have no ``_thread``: the connection is the thread."""
    db = MagicMock(spec=["close", "join"])
    db.close = AsyncMock()

    with patch("sova.utils.sqlite_readonly.log") as log:
        await _close_and_join(db, db_path=Path("project/sova.db"), join_worker=True)

    db.join.assert_called_once_with()
    log.warning.assert_not_called()


async def test_a_worker_that_cannot_be_joined_is_reported() -> None:
    """An aiosqlite release that exposes no worker thread to join must not lose the wait silently."""
    db = MagicMock(spec=["close"])
    db.close = AsyncMock()

    with patch("sova.utils.sqlite_readonly.log") as log:
        await _close_and_join(db, db_path=Path("project/sova.db"), join_worker=True)

    log.warning.assert_called_once_with(
        "sqlite_readonly.worker_join_failed", db_path=str(Path("project/sova.db")), exc_info=True
    )
