"""Tests for sova.oversight.observation: cross-project health snapshot."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
import time
from collections.abc import Callable
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from sova.oversight.observation import (
    AgentSlotSummary,
    IssueSummary,
    OversightSnapshot,
    ProjectSnapshot,
    PRSummary,
    RunSummary,
    _close_and_join,  # noqa: PLC2701
    _collect_all_projects,  # noqa: PLC2701
    _collect_db_data,  # noqa: PLC2701
    _collect_fleet_slots,  # noqa: PLC2701
    _collect_github_data,  # noqa: PLC2701
    _collect_project,  # noqa: PLC2701
    _fetch_open_issues,  # noqa: PLC2701
    _fetch_open_prs,  # noqa: PLC2701
    build_snapshot,
)


@pytest.fixture(autouse=True)
def _clear_database_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SOVA_DATABASE_URL", raising=False)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _create_project_db(db_path: Path) -> None:
    """Create a minimal task_runs table (matching the columns observation queries)."""
    import aiosqlite as aiosqlite_mod

    db_path.parent.mkdir(parents=True, exist_ok=True)
    async with aiosqlite_mod.connect(str(db_path)) as db:
        await db.execute(
            "CREATE TABLE IF NOT EXISTS task_runs ("
            "  id TEXT PRIMARY KEY,"
            "  issue_number TEXT,"
            "  run_label TEXT NOT NULL DEFAULT '',"
            "  role TEXT NOT NULL DEFAULT 'developer',"
            "  status TEXT NOT NULL DEFAULT 'pending',"
            "  branch_name TEXT NOT NULL DEFAULT '',"
            "  worktree_path TEXT NOT NULL DEFAULT '',"
            "  project_slug TEXT NOT NULL DEFAULT '',"
            "  total_cost_usd REAL DEFAULT 0,"
            "  started_at TEXT"
            ")"
        )
        await db.commit()


async def _insert_task_run(db_path: Path, run_id: str, issue: str, status: str) -> None:
    """Insert a task_run row using raw SQL to avoid Numeric/aiosqlite type mismatch."""
    import aiosqlite as aiosqlite_mod

    async with aiosqlite_mod.connect(str(db_path)) as db:
        await db.execute(
            "INSERT INTO task_runs (id, issue_number, status) VALUES (?, ?, ?)",
            (run_id, issue, status),
        )
        await db.commit()


def _make_registry(tmp_path: Path, projects: dict[str, Path]) -> None:
    import json as json_mod

    registry_dir = tmp_path / ".config" / "sova"
    registry_dir.mkdir(parents=True, exist_ok=True)
    data = {slug: str(path) for slug, path in projects.items()}
    (registry_dir / "projects.json").write_text(json_mod.dumps(data))


# ---------------------------------------------------------------------------
# Dataclass tests
# ---------------------------------------------------------------------------


class TestDataclasses:
    def test_oversight_snapshot_defaults(self) -> None:
        snap = OversightSnapshot()
        assert snap.projects == []
        assert snap.agent_slots.total_max_slots == 0
        assert snap.partial is False
        assert snap.collected_at > 0

    def test_oversight_snapshot_to_dict(self, tmp_path: Path) -> None:
        snap = OversightSnapshot(
            projects=[ProjectSnapshot(slug="test", path=str(tmp_path))],
            agent_slots=AgentSlotSummary(total_max_slots=5, active_agents=2),
        )
        d = snap.to_dict()
        assert d["agent_slots"]["total_max_slots"] == 5
        assert len(d["projects"]) == 1
        assert d["projects"][0]["slug"] == "test"

    def test_project_snapshot_defaults(self) -> None:
        ps = ProjectSnapshot(slug="s", path="/p")
        assert ps.timed_out is False
        assert ps.runs.total == 0
        assert ps.open_prs == []
        assert ps.open_issues == []

    def test_run_summary_frozen(self) -> None:
        rs = RunSummary(total=10, running=1, done=8, failed=1)
        with pytest.raises(AttributeError):
            rs.total = 20  # type: ignore[misc]

    def test_pr_summary(self) -> None:
        pr = PRSummary(number=1, title="Fix bug", state="OPEN", draft=True)
        assert pr.draft is True

    def test_issue_summary(self) -> None:
        issue = IssueSummary(number=42, title="Add feature", labels=["enhancement"])
        assert issue.labels == ["enhancement"]


# ---------------------------------------------------------------------------
# DB collection tests
# ---------------------------------------------------------------------------


class TestCollectDbData:
    @pytest.mark.asyncio
    async def test_generic_exception_sets_timed_out(self, tmp_path: Path) -> None:
        """Cover the generic Exception handler in _collect_db_data (lines 228-230).

        Uses a non-OperationalError exception so the first except clause misses it.
        """
        import aiosqlite as aiosqlite_mod

        db_path = tmp_path / "sova.db"
        db_path.parent.mkdir(parents=True, exist_ok=True)
        # Create a valid DB so connect succeeds, then break the execute call
        async with aiosqlite_mod.connect(str(db_path)) as db:
            await db.execute("CREATE TABLE task_runs (id TEXT PRIMARY KEY, status TEXT)")
            await db.commit()

        project = ProjectSnapshot(slug="test", path=str(tmp_path))

        # Patch db.execute to raise a non-OperationalError after connect succeeds
        original_connect = aiosqlite_mod.connect

        class _BrokenConnection:
            """Context manager that raises TypeError on execute after PRAGMA."""

            def __init__(self, *args, **kwargs):
                self._real = original_connect(*args, **kwargs)
                self._conn = None
                self._call_count = 0

            async def __aenter__(self):
                self._conn = await self._real.__aenter__()
                original_execute = self._conn.execute

                def patched_execute(sql, *a, **kw):
                    self._call_count += 1
                    if self._call_count > 2:
                        raise TypeError("simulated non-OperationalError")
                    return original_execute(sql, *a, **kw)

                self._conn.execute = patched_execute
                return self._conn

            async def __aexit__(self, *args):
                return await self._real.__aexit__(*args)

        with patch("sova.oversight.observation.aiosqlite") as mock_mod:
            mock_mod.connect = lambda *a, **kw: _BrokenConnection(*a, **kw)
            mock_mod.Row = aiosqlite_mod.Row
            mock_mod.OperationalError = aiosqlite_mod.OperationalError
            await _collect_db_data(project, db_path)

        assert project.timed_out is True
        assert project.failure_reason == "error"

    @pytest.mark.asyncio
    async def test_collects_run_stats(self, tmp_path: Path) -> None:
        db_path = tmp_path / "project" / ".claude" / "sova.db"
        await _create_project_db(db_path)
        await _insert_task_run(db_path, "1", "1", "done")
        await _insert_task_run(db_path, "2", "2", "failed")
        await _insert_task_run(db_path, "3", "3", "running")

        project = ProjectSnapshot(slug="test", path=str(tmp_path / "project"))
        await _collect_db_data(project, db_path)

        assert project.runs.total == 3
        assert project.runs.done == 1
        assert project.runs.failed == 1
        assert project.runs.running == 1
        assert project.timed_out is False

    @pytest.mark.asyncio
    async def test_missing_db_file(self, tmp_path: Path) -> None:
        db_path = tmp_path / "nonexistent" / "sova.db"
        project = ProjectSnapshot(slug="test", path=str(tmp_path))
        await _collect_db_data(project, db_path)
        assert project.timed_out is True
        assert project.failure_reason == "db_error"

    @pytest.mark.asyncio
    async def test_no_task_runs_table(self, tmp_path: Path) -> None:
        """Pre-migration DB without task_runs table."""
        import aiosqlite

        db_path = tmp_path / "sova.db"
        db_path.parent.mkdir(parents=True, exist_ok=True)
        async with aiosqlite.connect(str(db_path)) as db:
            await db.execute("CREATE TABLE other (id TEXT)")
            await db.commit()

        project = ProjectSnapshot(slug="test", path=str(tmp_path))
        await _collect_db_data(project, db_path)
        assert project.runs.total == 0  # skipped gracefully

    @pytest.mark.asyncio
    async def test_empty_task_runs_table(self, tmp_path: Path) -> None:
        db_path = tmp_path / "project" / ".claude" / "sova.db"
        await _create_project_db(db_path)

        project = ProjectSnapshot(slug="test", path=str(tmp_path / "project"))
        await _collect_db_data(project, db_path)

        assert project.runs.total == 0
        assert project.runs.done == 0

    @staticmethod
    async def _cancel_inside(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str, cancels: int) -> None:
        """Cancel ``_collect_db_data`` *cancels* times while aiosqlite's worker is inside *stage*, then check cleanup.

        The worker's raw ``sqlite3.connect`` (``open``) or raw ``close()`` (``close``) blocks on an event until the
        cancellation has landed, so each case is pinned to its stage rather than to a count of loop turns.
        """
        import gc
        import warnings

        def workers() -> set[threading.Thread]:
            return {t for t in threading.enumerate() if "_connection_worker_thread" in t.name}

        db_path = tmp_path / "project" / ".claude" / "sova.db"
        await _create_project_db(db_path)
        project = ProjectSnapshot(slug="test", path=str(tmp_path / "project"))
        others = workers()  # another test's connection on this worker is not this one's to judge
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gc.collect()  # nor is an earlier test's garbage

        entered = threading.Event()
        release = threading.Event()
        real_connect = sqlite3.connect

        class GatedConnection(sqlite3.Connection):
            def close(self) -> None:
                entered.set()
                release.wait(timeout=5)
                super().close()

        def gated_connect(database: object, *args: object, **kwargs: object) -> sqlite3.Connection:
            if not str(database).startswith(db_path.as_uri()):  # another connection is not this test's to gate
                return real_connect(database, *args, **kwargs)
            if stage == "open":
                entered.set()
                release.wait(timeout=5)
                return real_connect(database, *args, **kwargs)
            return real_connect(database, *args, factory=GatedConnection, **kwargs)

        monkeypatch.setattr(sqlite3, "connect", gated_connect)

        task = asyncio.ensure_future(_collect_db_data(project, db_path))
        try:
            assert await asyncio.to_thread(entered.wait, 5), f"aiosqlite never reached its {stage}"
            for _ in range(cancels):
                task.cancel()
                await asyncio.sleep(0)
            await asyncio.sleep(0.05)
            assert not task.done(), f"the cancellation reached the caller during the {stage}"
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):  # held through the cleanup, never swallowed
            await task

        for worker in workers() - others:
            worker.join(timeout=5)
            assert not worker.is_alive()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            gc.collect()
        assert [w for w in caught if issubclass(w.category, ResourceWarning)] == []

    @pytest.mark.parametrize("stage", ["open", "close"])
    async def test_cancellation_closes_the_connection_and_its_worker_thread(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
    ) -> None:
        """#1680: a timeout during the open or the close leaves no open raw connection and no worker thread behind.

        Cancelled inside aiosqlite's connect, its worker opened a raw connection nobody closed; inside close,
        the worker outlived the event loop and failed posting to it. The cancellation waits for the stage to end.
        """
        await self._cancel_inside(tmp_path, monkeypatch, stage, cancels=1)

    async def test_a_second_cancellation_does_not_cut_the_close_short(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The per-project ``wait_for`` and the outer timeout can both fire; the close still runs to the end."""
        await self._cancel_inside(tmp_path, monkeypatch, "close", cancels=2)

    @staticmethod
    def _hold_worker_before_stop(monkeypatch: pytest.MonkeyPatch, hold: Callable[[], object]) -> list[threading.Thread]:
        """Make aiosqlite's worker run *hold* before each stop; return the list of workers told to stop."""
        import aiosqlite

        stopped: list[threading.Thread] = []
        real_stop = aiosqlite.Connection.stop

        def held_stop(self: aiosqlite.Connection) -> asyncio.Future | None:
            stopped.append(self._thread)
            self._tx.put_nowait((None, hold))
            return real_stop(self)

        monkeypatch.setattr(aiosqlite.Connection, "stop", held_stop)
        return stopped

    async def test_a_failed_open_waits_for_its_worker_thread(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """#1708: aiosqlite does not await the stop after a failed open, so a slow worker outlived the event loop."""
        stopped = self._hold_worker_before_stop(monkeypatch, lambda: time.sleep(0.05))
        project = ProjectSnapshot(slug="test", path=str(tmp_path))

        await _collect_db_data(project, tmp_path / "missing.db")

        [worker] = stopped
        outlived = worker.is_alive()
        worker.join(timeout=5)  # while the loop is open, so a failure here does not spill into the next test
        assert not outlived
        assert project.failure_reason == "db_error"

    @pytest.mark.parametrize("cancels", [1, 2])
    async def test_cancellation_after_a_failed_open_still_waits_for_the_worker_thread(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cancels: int
    ) -> None:
        entered = threading.Event()
        release = threading.Event()

        def hold() -> None:
            entered.set()
            release.wait(timeout=5)

        stopped = self._hold_worker_before_stop(monkeypatch, hold)
        project = ProjectSnapshot(slug="test", path=str(tmp_path))
        task = asyncio.ensure_future(_collect_db_data(project, tmp_path / "missing.db"))
        try:
            assert await asyncio.to_thread(entered.wait, 5), "aiosqlite never stopped its worker"
            for _ in range(cancels):
                task.cancel()
                await asyncio.sleep(0)
            await asyncio.sleep(0.05)
            returned_early = task.done()
            release.set()
            await asyncio.wait({task}, timeout=5)
            outlived = [worker.is_alive() for worker in stopped]  # before the cleanup below joins it
        finally:
            release.set()
            for worker in stopped:
                await asyncio.to_thread(worker.join, 5)
        assert not returned_early
        assert outlived == [False]
        with pytest.raises(asyncio.CancelledError):
            await task

    async def test_a_successful_open_needs_no_executor_slot_to_close(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """close() already awaited the worker, so a busy default executor must not delay a successful collection."""
        db_path = tmp_path / "sova.db"
        sqlite3.connect(db_path).close()
        to_thread = AsyncMock()
        monkeypatch.setattr(asyncio, "to_thread", to_thread)

        await _collect_db_data(ProjectSnapshot(slug="test", path=str(tmp_path)), db_path)

        to_thread.assert_not_awaited()

    async def test_a_worker_that_cannot_be_joined_is_reported(self) -> None:
        """An aiosqlite release without the private ``_thread`` must not lose the wait silently."""
        db = MagicMock(spec=["close"])
        db.close = AsyncMock()

        with patch("sova.oversight.observation.log") as log:
            await _close_and_join(db, join_worker=True)

        log.warning.assert_called_once_with("oversight.observation.db_worker_join_failed", exc_info=True)


# ---------------------------------------------------------------------------
# GitHub collection tests
# ---------------------------------------------------------------------------


class TestFetchOpenPrs:
    @pytest.mark.asyncio
    async def test_parses_pr_list(self) -> None:
        mock_result = AsyncMock()
        mock_result.success = True
        mock_result.stdout = json.dumps(
            [
                {"number": 1, "title": "Fix bug", "state": "OPEN", "isDraft": False},
                {"number": 2, "title": "WIP", "state": "OPEN", "isDraft": True},
            ]
        )

        with patch("sova.oversight.observation.run", return_value=mock_result):
            prs = await _fetch_open_prs("owner/repo")

        assert len(prs) == 2
        assert prs[0].number == 1
        assert prs[0].draft is False
        assert prs[1].draft is True

    @pytest.mark.asyncio
    async def test_gh_not_available(self) -> None:
        mock_result = AsyncMock()
        mock_result.success = False
        mock_result.returncode = 127

        with patch("sova.oversight.observation.run", return_value=mock_result):
            prs = await _fetch_open_prs("owner/repo")

        assert prs == []

    @pytest.mark.asyncio
    async def test_empty_stdout(self) -> None:
        mock_result = AsyncMock()
        mock_result.success = True
        mock_result.stdout = ""

        with patch("sova.oversight.observation.run", return_value=mock_result):
            prs = await _fetch_open_prs("owner/repo")

        assert prs == []

    @pytest.mark.asyncio
    async def test_invalid_json(self) -> None:
        mock_result = AsyncMock()
        mock_result.success = True
        mock_result.stdout = "not json"

        with patch("sova.oversight.observation.run", return_value=mock_result):
            prs = await _fetch_open_prs("owner/repo")

        assert prs == []


class TestFetchOpenIssues:
    @pytest.mark.asyncio
    async def test_parses_issue_list(self) -> None:
        mock_result = AsyncMock()
        mock_result.success = True
        mock_result.stdout = json.dumps(
            [
                {"number": 10, "title": "Bug report", "labels": [{"name": "bug"}]},
                {"number": 11, "title": "Feature", "labels": []},
            ]
        )

        with patch("sova.oversight.observation.run", return_value=mock_result):
            issues = await _fetch_open_issues("owner/repo")

        assert len(issues) == 2
        assert issues[0].labels == ["bug"]
        assert issues[1].labels == []

    @pytest.mark.asyncio
    async def test_gh_failure(self) -> None:
        mock_result = AsyncMock()
        mock_result.success = False
        mock_result.returncode = 1

        with patch("sova.oversight.observation.run", return_value=mock_result):
            issues = await _fetch_open_issues("owner/repo")

        assert issues == []


class TestCollectGithubData:
    @pytest.mark.asyncio
    async def test_both_succeed(self, tmp_path: Path) -> None:
        project = ProjectSnapshot(slug="test", path=str(tmp_path))

        async def mock_fetch_prs(repo):
            return [PRSummary(number=1, title="PR", state="OPEN")]

        async def mock_fetch_issues(repo):
            return [IssueSummary(number=10, title="Issue")]

        with (
            patch("sova.oversight.observation._fetch_open_prs", side_effect=mock_fetch_prs),
            patch("sova.oversight.observation._fetch_open_issues", side_effect=mock_fetch_issues),
        ):
            await _collect_github_data(project, "owner/repo")

        assert len(project.open_prs) == 1
        assert len(project.open_issues) == 1

    @pytest.mark.asyncio
    async def test_issue_fetch_fails_prs_succeed(self, tmp_path: Path) -> None:
        """Cover the issues exception path in _collect_github_data (line 252)."""
        project = ProjectSnapshot(slug="test", path=str(tmp_path))

        async def mock_fetch_prs(repo):
            return [PRSummary(number=1, title="PR", state="OPEN")]

        with (
            patch("sova.oversight.observation._fetch_open_prs", side_effect=mock_fetch_prs),
            patch("sova.oversight.observation._fetch_open_issues", side_effect=RuntimeError("fail")),
        ):
            await _collect_github_data(project, "owner/repo")

        assert len(project.open_prs) == 1
        assert project.open_issues == []

    @pytest.mark.asyncio
    async def test_pr_fetch_fails_issues_succeed(self, tmp_path: Path) -> None:
        project = ProjectSnapshot(slug="test", path=str(tmp_path))

        async def mock_fetch_issues(repo):
            return [IssueSummary(number=10, title="Issue")]

        with (
            patch("sova.oversight.observation._fetch_open_prs", side_effect=RuntimeError("fail")),
            patch("sova.oversight.observation._fetch_open_issues", side_effect=mock_fetch_issues),
        ):
            await _collect_github_data(project, "owner/repo")

        assert project.open_prs == []
        assert len(project.open_issues) == 1


# ---------------------------------------------------------------------------
# Fleet slots tests
# ---------------------------------------------------------------------------


class TestCollectProject:
    @pytest.mark.asyncio
    async def test_config_load_failure_returns_early(self, tmp_path: Path) -> None:
        """Cover the load_config exception path in _collect_project (lines 180-182)."""
        project_dir = tmp_path / "proj"
        project_dir.mkdir()
        db_path = project_dir / ".claude" / "sova.db"
        await _create_project_db(db_path)

        project = ProjectSnapshot(slug="proj", path=str(project_dir))

        with patch("sova.oversight.observation.load_config", side_effect=ValueError("bad config")):
            await _collect_project(project, project_dir)

        # DB data still collected, but GitHub skipped
        assert project.runs.total == 0
        assert project.open_prs == []


class TestCollectAllProjects:
    @pytest.mark.asyncio
    async def test_per_project_timeout_sets_timed_out(self, tmp_path: Path) -> None:
        """Cover per-project timeout handler in _guarded (lines 161-162)."""
        snapshot = OversightSnapshot()

        async def _slow_collect(project, path):
            await asyncio.sleep(100)

        with patch("sova.oversight.observation._collect_project", side_effect=_slow_collect):
            await _collect_all_projects({"slow": str(tmp_path / "slow")}, per_project_timeout=0.01, snapshot=snapshot)

        assert len(snapshot.projects) == 1
        assert snapshot.projects[0].timed_out is True
        assert snapshot.projects[0].failure_reason == "timeout"


class TestCollectFleetSlots:
    @pytest.mark.asyncio
    async def test_import_error_returns_default(self) -> None:
        # Block the sova.oversight.fleet module so the import inside _collect_fleet_slots raises ImportError
        import sys

        real_module = sys.modules.get("sova.oversight.fleet")
        sys.modules["sova.oversight.fleet"] = None  # type: ignore[assignment]
        try:
            result = await _collect_fleet_slots({})
            assert result == AgentSlotSummary()
        finally:
            if real_module is not None:
                sys.modules["sova.oversight.fleet"] = real_module
            else:
                sys.modules.pop("sova.oversight.fleet", None)

    @pytest.mark.asyncio
    async def test_happy_path_with_projects(self, tmp_path: Path) -> None:
        """Cover the fleet slots iteration and config load (lines 328-337)."""
        from dataclasses import dataclass

        from sova.oversight.fleet import FleetService

        @dataclass
        class FakeInsights:
            projects_scanned: list[str]
            total_runs: int

        mock_insights = FakeInsights(projects_scanned=["proj-a", "proj-b"], total_runs=3)

        mock_cfg = AsyncMock()
        mock_cfg.max_parallel_agents = 4

        with (
            patch.object(FleetService, "get_insights", return_value=mock_insights),
            patch("sova.oversight.observation.load_config", return_value=mock_cfg),
        ):
            result = await _collect_fleet_slots({"proj-a": str(tmp_path / "a"), "proj-b": str(tmp_path / "b")})

        assert result.total_max_slots == 8  # 4 + 4
        # active_agents is always 0 from _collect_fleet_slots; build_snapshot derives
        # it from per-project running counts after project collection completes.
        assert result.active_agents == 0

    @pytest.mark.asyncio
    async def test_fleet_slot_config_error_skips_project(self, tmp_path: Path) -> None:
        """Cover the per-project config error handler (lines 335-336)."""
        from dataclasses import dataclass

        from sova.oversight.fleet import FleetService

        @dataclass
        class FakeInsights:
            projects_scanned: list[str]
            total_runs: int

        mock_insights = FakeInsights(projects_scanned=["good", "bad"], total_runs=1)

        def fake_load_config(path):
            if Path(path).name == "bad":
                raise RuntimeError("config error")
            cfg = AsyncMock()
            cfg.max_parallel_agents = 2
            return cfg

        with (
            patch.object(FleetService, "get_insights", return_value=mock_insights),
            patch("sova.oversight.observation.load_config", side_effect=fake_load_config),
        ):
            result = await _collect_fleet_slots({"good": str(tmp_path / "good"), "bad": str(tmp_path / "bad")})

        assert result.total_max_slots == 2  # only "good" counted
        assert result.active_agents == 0  # derived from per-project runs in build_snapshot

    @pytest.mark.asyncio
    async def test_exception_returns_default(self) -> None:
        from sova.oversight.fleet import FleetService

        with patch.object(FleetService, "get_insights", side_effect=RuntimeError("boom")):
            result = await _collect_fleet_slots({})
        assert result == AgentSlotSummary()


# ---------------------------------------------------------------------------
# build_snapshot integration tests
# ---------------------------------------------------------------------------


class TestBuildSnapshot:
    @pytest.mark.asyncio
    async def test_empty_registry(self) -> None:
        with patch("sova.oversight.observation.list_projects", return_value={}):
            snap = await build_snapshot()

        assert snap.projects == []
        assert snap.partial is False

    @pytest.mark.asyncio
    async def test_single_project_with_db(self, tmp_path: Path) -> None:
        project_dir = tmp_path / "myproject"
        project_dir.mkdir()
        db_path = project_dir / ".claude" / "sova.db"
        await _create_project_db(db_path)
        await _insert_task_run(db_path, "r1", "1", "done")
        await _insert_task_run(db_path, "r2", "2", "done")

        # Write a minimal sova.toml so load_config works
        (project_dir / "sova.toml").write_text("")

        with (
            patch("sova.oversight.observation.list_projects", return_value={"myproject": str(project_dir)}),
            patch("sova.oversight.observation._collect_fleet_slots", return_value=AgentSlotSummary()),
            patch("sova.oversight.observation._collect_github_data", new_callable=AsyncMock),
        ):
            snap = await build_snapshot()

        assert len(snap.projects) == 1
        assert snap.projects[0].slug == "myproject"
        assert snap.projects[0].runs.total == 2
        assert snap.projects[0].runs.done == 2
        assert snap.partial is False

    @pytest.mark.asyncio
    async def test_project_timeout_sets_timed_out(self, tmp_path: Path) -> None:
        async def _slow_collect(project, path):
            import asyncio

            await asyncio.sleep(100)

        with (
            patch("sova.oversight.observation.list_projects", return_value={"slow": str(tmp_path / "slow")}),
            patch("sova.oversight.observation._collect_fleet_slots", return_value=AgentSlotSummary()),
            patch("sova.oversight.observation._collect_project", side_effect=_slow_collect),
        ):
            snap = await build_snapshot(timeout=0.1)

        assert len(snap.projects) == 0 or snap.projects[0].timed_out or snap.partial

    @pytest.mark.asyncio
    async def test_project_error_sets_timed_out(self, tmp_path: Path) -> None:
        with (
            patch("sova.oversight.observation.list_projects", return_value={"bad": str(tmp_path / "bad")}),
            patch("sova.oversight.observation._collect_fleet_slots", return_value=AgentSlotSummary()),
            patch("sova.oversight.observation._collect_project", side_effect=RuntimeError("boom")),
        ):
            snap = await build_snapshot()

        assert len(snap.projects) == 1
        assert snap.projects[0].timed_out is True
        assert snap.projects[0].failure_reason == "error"

    @pytest.mark.asyncio
    async def test_missing_github_repo_skips_github(self, tmp_path: Path) -> None:
        project_dir = tmp_path / "norepo"
        project_dir.mkdir()
        # No sova.toml: load_config returns defaults (github_repo="")
        db_path = project_dir / ".claude" / "sova.db"
        await _create_project_db(db_path)

        with (
            patch("sova.oversight.observation.list_projects", return_value={"norepo": str(project_dir)}),
            patch("sova.oversight.observation._collect_fleet_slots", return_value=AgentSlotSummary()),
        ):
            snap = await build_snapshot()

        assert len(snap.projects) == 1
        assert snap.projects[0].open_prs == []
        assert snap.projects[0].open_issues == []

    @pytest.mark.asyncio
    async def test_to_dict_is_json_serializable(self, tmp_path: Path) -> None:
        snap = OversightSnapshot(
            projects=[
                ProjectSnapshot(
                    slug="test",
                    path=str(tmp_path),
                    runs=RunSummary(total=5, running=1, done=3, failed=1),
                    open_prs=[PRSummary(number=1, title="PR", state="OPEN")],
                    open_issues=[IssueSummary(number=10, title="Issue", labels=["bug"])],
                ),
            ],
            agent_slots=AgentSlotSummary(total_max_slots=4, active_agents=2),
        )
        d = snap.to_dict()
        serialized = json.dumps(d)
        assert '"slug": "test"' in serialized


# ---------------------------------------------------------------------------
# OversightAgent integration: snapshot wiring
# ---------------------------------------------------------------------------


class TestAgentObservation:
    @pytest.mark.asyncio
    async def test_observe_returns_dict(self) -> None:
        from sova.config.models import OversightConfig
        from sova.oversight.agent import OversightAgent

        agent = OversightAgent(config=OversightConfig())

        with patch("sova.oversight.observation.list_projects", return_value={}):
            result = await agent._observe()

        assert isinstance(result, dict)
        assert result["projects"] == []

    @pytest.mark.asyncio
    async def test_observe_returns_none_on_error(self) -> None:
        from sova.config.models import OversightConfig
        from sova.oversight.agent import OversightAgent

        agent = OversightAgent(config=OversightConfig())

        with patch("sova.oversight.observation.build_snapshot", side_effect=RuntimeError("fail")):
            result = await agent._observe()

        assert result is None

    @pytest.mark.asyncio
    async def test_record_run_includes_snapshot(self) -> None:
        from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

        from sova.config.models import OversightConfig
        from sova.db.models import Base, OversightRun, OversightRunStatus
        from sova.oversight.agent import OversightAgent

        engine = create_async_engine("sqlite+aiosqlite://", echo=False)
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

        factory = async_sessionmaker(engine, expire_on_commit=False)

        async def _mock_get_session(**kwargs):
            return factory()

        cfg = OversightConfig()
        agent = OversightAgent(config=cfg)
        snapshot_data = {"collected_at": 1234567890, "projects": [], "agent_slots": {}, "partial": False}

        with patch("sova.oversight.agent.get_session", side_effect=_mock_get_session):
            await agent._record_run("snap-1", 1, OversightRunStatus.DONE, 100, snapshot=snapshot_data)

        async with factory() as session:
            from sqlalchemy import select

            result = await session.execute(select(OversightRun))
            runs = result.scalars().all()

        assert len(runs) == 1
        assert runs[0].snapshot_json is not None
        assert runs[0].snapshot_json["collected_at"] == 1234567890

        await engine.dispose()


# ---------------------------------------------------------------------------
# Migration test
# ---------------------------------------------------------------------------


class TestObservationMigration:
    def test_migration_metadata(self) -> None:
        import importlib

        mig = importlib.import_module("sova.db.migrations.versions.025_add_oversight_snapshot_json")
        assert mig.revision == "025"
        assert mig.down_revision == "024"
