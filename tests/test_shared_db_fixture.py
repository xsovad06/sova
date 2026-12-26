"""Guards for ``tests/conftest.py``'s shared per-worker in-memory DB fixture.

Issue #1189 replaced the per-test ``init_db()``/``close_db()`` pattern with one
session-scoped engine plus a per-test row-delete sweep (``reset_db_rows``). The
whole point of that trade is that a test still sees empty tables, so the
isolation guarantee needs its own test: a bug in the sweep would otherwise
surface only as a confusing, order-dependent failure in some unrelated module.

``TestRowIsolationBetweenTests`` below drives a real, separate two-test pytest
run via the ``pytester`` fixture, in a subprocess, rather than splitting
"seed" and "assert" across two test items in *this* file: two items in this
file are not guaranteed to land on the same pytest-xdist worker under the
``load`` distribution CI runs with (``-n auto``, no ``--dist`` flag), and a
previous version of this guard that called the sweep inline inside one test
body passed even with the delete sweep stubbed into a no-op (confirmed by
patching it out and running `pytest tests/test_shared_db_fixture.py -q`: still
4 passed), because it never actually observed the sweep running *between*
two tests. The subprocess run sidesteps worker assignment by construction
(the generated two-test module always runs as a single, unparallelized
pytest invocation) while still asserting the real cross-test behavior.
"""

from __future__ import annotations

import asyncio
import os
import sys
import threading
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import func, select

import sova.db.session as _dbs
from sova.db.models import Base, TaskRun
from sova.db.session import get_session
from tests.conftest import raw_db_url_writes, reset_shared_db_rows

pytestmark = pytest.mark.usefixtures("reset_db_rows")

_ISSUE = "991189"


async def _task_run_count() -> int:
    async with await get_session() as session:
        result = await session.execute(select(func.count()).select_from(TaskRun))
        return result.scalar_one()


class TestRowIsolationBetweenTests:
    def test_fixture_is_actually_in_the_dependency_closure(self, request: pytest.FixtureRequest) -> None:
        """Catches the trivial regression: someone deletes the ``pytestmark`` line above.

        That mistake would make every other test in this module run against an
        unswept, globally-shared DB instead of failing loudly, so it gets its own
        explicit assertion rather than relying on the subprocess run to notice.
        """
        assert "reset_db_rows" in request.fixturenames

    def test_sweep_removes_a_row_inserted_between_tests(
        self, pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Drive a real two-test module through pytest, in a subprocess, to prove the sweep runs.

        ``test_a`` inserts a row and leaves it uncommitted to the next test item;
        ``test_b`` asserts the table is empty again. Both import ``tests.conftest``
        as a plugin (via ``pytest_plugins``) so they get the real
        ``_shared_test_db_engine``/``reset_db_rows`` fixtures, not a reimplementation
        of them. If ``reset_db_rows``'s delete sweep were a no-op, ``test_b`` would
        see ``test_a``'s row and fail.

        ``pytester`` points ``HOME`` at its own throwaway directory for isolation,
        which breaks discovery of anything installed into user site-packages
        (this project's own dev install included) for the subprocess it spawns:
        confirmed by probing ``sys.path`` inside that subprocess, which was
        missing the user site-packages directory present in this process's own
        ``sys.path``. Explicitly forwarding this process's own ``sys.path`` (which
        already has it, since this test module itself imports project code) as
        the subprocess's ``PYTHONPATH`` sidesteps that rather than depending on
        ``HOME``.
        """
        repo_root = Path(__file__).resolve().parent.parent
        pytester.syspathinsert(repo_root)
        monkeypatch.setenv("PYTHONPATH", os.pathsep.join(p for p in sys.path if p))
        pytester.makeini(
            """
            [pytest]
            asyncio_mode = auto
            """
        )
        pytester.makepyfile(
            test_two_test_isolation="""
            from __future__ import annotations

            import pytest
            from sqlalchemy import func, select

            from sova.db.models import TaskRun
            from sova.db.session import get_session

            pytest_plugins = ["tests.conftest"]
            pytestmark = pytest.mark.usefixtures("reset_db_rows")


            async def test_a_inserts_a_row() -> None:
                async with await get_session() as session, session.begin():
                    session.add(TaskRun(issue_number="991189", role="developer", status="running"))


            async def test_b_sees_an_empty_table() -> None:
                async with await get_session() as session:
                    result = await session.execute(select(func.count()).select_from(TaskRun))
                    assert result.scalar_one() == 0
            """
        )
        result = pytester.runpytest_subprocess()
        result.assert_outcomes(passed=2)


class TestSchemaIsUsable:
    async def test_every_orm_table_exists(self) -> None:
        """The sweep itself would mask a missing table only if that table were never queried."""
        async with await get_session() as session:
            for table in Base.metadata.sorted_tables:
                result = await session.execute(select(func.count()).select_from(table))
                assert result.scalar_one() == 0, f"{table.name} is not empty at test start"

    async def test_session_globals_point_at_the_shared_engine(self) -> None:
        """``reset_db_rows`` re-pins these every test; an unmigrated module's teardown unsets them."""
        assert _dbs._engine is not None
        assert _dbs._session_factory is not None
        assert _dbs._engines["sqlite+aiosqlite://"] == (_dbs._engine, _dbs._session_factory)


class TestSelfHealAfterEngineDisposal:
    async def test_disposal_mid_test_is_recovered_by_the_next_sweep(
        self, _shared_test_db_engine: tuple, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Dispose the shared engine mid-test, the way an unmigrated module's ``close_db()`` does.

        For ``sqlite+aiosqlite://`` that discards the database itself, so the next
        checkout opens a fresh, schema-less one. ``reset_shared_db_rows()``'s
        ``OperationalError`` branch must recreate the schema and retry the sweep
        rather than raising.
        """
        engine, factory, url = _shared_test_db_engine
        await engine.dispose()

        await reset_shared_db_rows(engine, factory, url, monkeypatch)

        assert await _task_run_count() == 0


async def _leave_lock(lock: asyncio.Lock, *, held: bool, contended: bool) -> None:
    """Leave *lock* as a test does when its event loop closes around a task using the connection."""
    await lock.acquire()
    if contended:  # what binds a lock to the running loop
        waiter = asyncio.create_task(lock.acquire())
        await asyncio.sleep(0)
        waiter.cancel()
        await asyncio.wait({waiter})
    if not held:
        lock.release()


def _future_of_a_closed_loop() -> asyncio.Future[Any]:
    loop = asyncio.new_event_loop()
    future = loop.create_future()
    loop.close()
    return future


async def _raw_connection(engine: Any) -> Any:
    async with engine.connect() as conn:
        return (await conn.get_raw_connection()).dbapi_connection


class TestRecoveryFromAnAbandonedQuery:
    """A task that outlives its test can leave the shared connection's execute lock held or bound to a closed loop."""

    @pytest.mark.parametrize(
        ("held", "contended"),
        [
            pytest.param(True, False, id="held, so a query waits forever"),
            pytest.param(True, True, id="held and bound to a closed loop"),
            pytest.param(False, True, id="released but bound to a closed loop"),
            pytest.param(False, False, id="healthy"),
        ],
    )
    async def test_the_next_sweep_leaves_a_usable_connection_and_replaces_only_a_held_one(
        self,
        _shared_test_db_engine: tuple,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        held: bool,
        contended: bool,
    ) -> None:
        engine, factory, url = _shared_test_db_engine
        before = await _raw_connection(engine)
        await asyncio.to_thread(asyncio.run, _leave_lock(before._execute_mutex, held=held, contended=contended))

        await asyncio.wait_for(reset_shared_db_rows(engine, factory, url, monkeypatch), timeout=10)

        assert (await _raw_connection(engine) is not before) == held
        assert any("replacing its connection" in message for message in caplog.messages) == held
        # Two queries at once: a lock bound to another loop fails only when it is contended.
        assert await asyncio.gather(_task_run_count(), _task_run_count()) == [0, 0]

    async def test_a_dead_worker_thread_is_replaced_though_the_lock_is_free(
        self, _shared_test_db_engine: tuple, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        engine, factory, url = _shared_test_db_engine
        driver = (await _raw_connection(engine)).driver_connection
        monkeypatch.setattr(threading, "excepthook", lambda _args: None)  # the thread's death is the premise here
        driver._tx.put_nowait((_future_of_a_closed_loop(), driver._connection.rollback))
        await asyncio.to_thread(driver._thread.join, 10)

        await asyncio.wait_for(reset_shared_db_rows(engine, factory, url, monkeypatch), timeout=10)

        assert await _task_run_count() == 0

    @pytest.mark.parametrize(
        ("lock_held", "reports_to_a_closed_loop"),
        [
            pytest.param(True, False, id="query with nothing to report"),
            pytest.param(True, True, id="query reporting to a closed loop"),
            pytest.param(False, True, id="commit reporting to a closed loop"),
        ],
    )
    async def test_a_worker_thread_that_is_still_busy_is_not_waited_for(
        self,
        _shared_test_db_engine: tuple,
        monkeypatch: pytest.MonkeyPatch,
        lock_held: bool,
        reports_to_a_closed_loop: bool,
    ) -> None:
        engine, factory, url = _shared_test_db_engine
        abandoned = await _raw_connection(engine)
        driver = abandoned.driver_connection
        worker_errors: list[type[BaseException]] = []
        monkeypatch.setattr(threading, "excepthook", lambda args: worker_errors.append(args.exc_type))
        work_done = threading.Event()
        driver._tx.put_nowait((_future_of_a_closed_loop() if reports_to_a_closed_loop else None, work_done.wait))
        if lock_held:
            await abandoned._execute_mutex.acquire()

        try:
            await asyncio.wait_for(reset_shared_db_rows(engine, factory, url, monkeypatch), timeout=10)
            assert driver._thread.is_alive()
            assert await _raw_connection(engine) is not abandoned
            assert await _task_run_count() == 0
        finally:
            work_done.set()
        await asyncio.to_thread(driver._thread.join, 10)
        assert not driver._thread.is_alive()
        # With nothing to report the worker goes on to close its connection; a late report kills it before that.
        assert worker_errors == ([RuntimeError] if reports_to_a_closed_loop else [])
        assert (driver._connection is None) == (not reports_to_a_closed_loop)
        assert await _task_run_count() == 0


class TestRawDbUrlWriteGuard:
    """``pytest_runtest_setup`` fails every test of a module writing ``SOVA_DATABASE_URL`` via ``os.environ``."""

    @pytest.mark.parametrize(
        "line",
        [
            'os.environ["SOVA_DATABASE_URL"] = "sqlite+aiosqlite://"',
            'os.environ.pop("SOVA_DATABASE_URL", None)',
            'os.environ.setdefault("SOVA_DATABASE_URL", "x")',
            'del os.environ["SOVA_DATABASE_URL"]',
        ],
    )
    def test_flags_a_direct_write(self, line: str) -> None:
        assert raw_db_url_writes(f"import os\n{line}\n") == [2]

    @pytest.mark.parametrize(
        "line",
        [
            'monkeypatch.setenv("SOVA_DATABASE_URL", "sqlite+aiosqlite://")',
            'patch.dict(os.environ, {"SOVA_DATABASE_URL": "x"})',
            'url = os.environ.get("SOVA_DATABASE_URL")',
            '"""Never os.environ.pop("SOVA_DATABASE_URL") by hand."""',
        ],
    )
    def test_allows_a_restoring_write_or_a_read(self, line: str) -> None:
        assert raw_db_url_writes(f"import os\n{line}\n") == []
