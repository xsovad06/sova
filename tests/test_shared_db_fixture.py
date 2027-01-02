"""Guards for ``tests/conftest.py``'s shared per-worker in-memory DB fixture.

One session-scoped engine plus a row-delete sweep per test replaced a fresh database per test, so the isolation
guarantee needs its own test: a bug in the sweep would surface only as an order-dependent failure in some unrelated
module.

``TestRowIsolationBetweenTests`` runs a generated two-test module in a subprocess (``pytester``). Two items of this file
need not land on the same xdist worker, and calling the sweep inline inside one test passed even with the sweep stubbed
into a no-op, because nothing ran *between* two tests.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

import sova.db.session as _dbs
from tests.conftest import raw_db_url_writes

pytestmark = pytest.mark.usefixtures("reset_db_rows")

_ISSUE = "991189"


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

        ``test_a`` inserts a row, ``test_b`` asserts the table is empty. Both load ``tests.conftest`` as a plugin, so
        they use the real fixtures. ``pytester`` points ``HOME`` at a throwaway directory, which hides the user
        site-packages from the subprocess, so this process's own ``sys.path`` is passed on as ``PYTHONPATH``.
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
    async def test_session_globals_point_at_the_shared_engine(self) -> None:
        """``reset_db_rows`` re-pins these every test; an unmigrated module's teardown unsets them."""
        assert _dbs._engine is not None
        assert _dbs._session_factory is not None
        assert _dbs._engines["sqlite+aiosqlite://"] == (_dbs._engine, _dbs._session_factory)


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
