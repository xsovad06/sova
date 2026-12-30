"""Handoff API route and the handoff, spec-approval and resume services behind it.

Split from tests/test_dashboard.py; see docs/testing-guidelines.md, "Test File Layout".
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import update

from sova.dashboard.app import create_app
from sova.db.models import TaskRun
from sova.db.session import get_session
from tests.conftest import agents_page_source
from tests.conftest import csrf_request_headers as _csrf_request_headers

# A pid no live process has (beyond any pid_max), for a run row whose process is gone.
_DEAD_PID = 2**31 - 2

# Uses the shared per-worker in-memory DB, emptied before each test
# (see ``tests/conftest.py:reset_db_rows``). A test here that leaves a
# background task touching the DB when its event loop closes (the real
# ``start_agent()`` calls in ``TestDuplicateAgentPrevention``) can invalidate the
# shared connection; the next test's sweep recreates the schema.
pytestmark = pytest.mark.usefixtures("reset_db_rows")


async def _run_dead_run_sweeps(*, liveness: bool = True, recovery: bool = True) -> None:
    """Run the dead-run sweeps (the 5 s liveness sweep, recover_stale_runs) on the test database, every pid dead.

    Patched like ``test_agent_lifecycle_finalize``'s ``_patch_sweep_deps``: both sweeps read the test database, the
    liveness sweep visits exactly one directory and both see every pid dead, so neither can be a silent no-op.
    ``TestDeadRunSweepHelper`` proves each one reclassifies a dead non-terminal run.
    """
    from unittest.mock import MagicMock, patch

    from sova.dashboard.app import _liveness_sweep_once
    from sova.runs.recovery import recover_stale_runs

    async def _test_get_session(project_dir: Path | None = None):  # noqa: ARG001
        return await get_session()

    with (
        patch("sova.dashboard.app.get_session", _test_get_session),
        patch("sova.dashboard.app._collect_sweep_dirs", return_value=[Path.cwd().resolve()]),
        patch("sova.runs.recovery.get_session", _test_get_session),
        patch("sova.runs.recovery.load_config", return_value=MagicMock()),
        patch("sova.runs.recovery._is_process_alive", return_value=False),
    ):
        if liveness:
            await _liveness_sweep_once(None, is_multi=False)
        if recovery:
            await recover_stale_runs()


class TestDeadRunSweepHelper:
    """Control for ``_run_dead_run_sweeps``: the race tests that use it would pass vacuously if a sweep did nothing."""

    @pytest.mark.parametrize(("liveness", "recovery"), [(True, False), (False, True)])
    @pytest.mark.parametrize("status", ["pending", "running"])
    # The researcher approval race tests rely on the sweeps acting on researcher rows too.
    @pytest.mark.parametrize("role", ["developer", "researcher"])
    async def test_each_sweep_marks_a_dead_non_terminal_run_interrupted(
        self, liveness: bool, recovery: bool, status: str, role: str
    ) -> None:
        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(issue_number="90", role=role, status=status, pid=_DEAD_PID)
                session.add(run)
            await session.commit()
            run_id = run.id

        await _run_dead_run_sweeps(liveness=liveness, recovery=recovery)

        async with await get_session() as session:
            assert (await session.get(TaskRun, run_id)).status == "interrupted"


# ---------------------------------------------------------------------------
# Per-issue handoff file I/O
# ---------------------------------------------------------------------------


class TestPerIssueHandoffFiles:
    def test_write_creates_per_issue_file(self, tmp_path: Path) -> None:
        from sova.ipc.handoff import DashboardHandoff, write_handoff_file

        h = DashboardHandoff(source="developer", status="awaiting_action", issue="113", summary="test")
        write_handoff_file(tmp_path, h)

        assert (tmp_path / ".claude" / "agent-control" / "handoff-113.json").exists()
        assert not (tmp_path / ".claude" / "agent-control" / "handoff.json").exists()

    def test_write_falls_back_to_legacy_when_no_issue(self, tmp_path: Path) -> None:
        from sova.ipc.handoff import DashboardHandoff, write_handoff_file

        h = DashboardHandoff(source="developer", status="completed", issue="", summary="test")
        write_handoff_file(tmp_path, h)

        assert (tmp_path / ".claude" / "agent-control" / "handoff.json").exists()

    def test_read_with_issue_reads_correct_file(self, tmp_path: Path) -> None:
        from sova.ipc.handoff import DashboardHandoff, read_handoff_file, write_handoff_file

        write_handoff_file(tmp_path, DashboardHandoff(source="dev", status="awaiting_action", issue="113", summary="a"))
        write_handoff_file(tmp_path, DashboardHandoff(source="dev", status="awaiting_action", issue="114", summary="b"))

        h = read_handoff_file(tmp_path, issue="113")
        assert h is not None
        assert h.issue == "113"
        assert h.summary == "a"

    def test_read_without_issue_returns_most_recent(self, tmp_path: Path) -> None:
        import os

        from sova.ipc.handoff import DashboardHandoff, read_handoff_file, write_handoff_file

        old_path = write_handoff_file(
            tmp_path, DashboardHandoff(source="dev", status="awaiting_action", issue="113", summary="old")
        )
        new_path = write_handoff_file(
            tmp_path, DashboardHandoff(source="dev", status="awaiting_action", issue="114", summary="new")
        )
        os.utime(old_path, (1_700_000_000, 1_700_000_000))
        os.utime(new_path, (1_700_000_100, 1_700_000_100))

        h = read_handoff_file(tmp_path)
        assert h is not None
        assert h.issue == "114"

    def test_read_falls_back_to_legacy(self, tmp_path: Path) -> None:
        import json

        cdir = tmp_path / ".claude" / "agent-control"
        cdir.mkdir(parents=True)
        (cdir / "handoff.json").write_text(
            json.dumps({"id": "x", "source": "dev", "status": "completed", "issue": "99", "summary": "legacy"})
        )

        from sova.ipc.handoff import read_handoff_file

        h = read_handoff_file(tmp_path, issue="99")
        assert h is not None
        assert h.issue == "99"

    def test_read_with_issue_ignores_legacy_for_different_issue(self, tmp_path: Path) -> None:
        import json

        cdir = tmp_path / ".claude" / "agent-control"
        cdir.mkdir(parents=True)
        (cdir / "handoff.json").write_text(
            json.dumps({"id": "x", "source": "dev", "status": "completed", "issue": "114", "summary": "other"})
        )

        from sova.ipc.handoff import read_handoff_file

        h = read_handoff_file(tmp_path, issue="113")
        assert h is None

    def test_read_all_returns_all_files(self, tmp_path: Path) -> None:
        from sova.ipc.handoff import DashboardHandoff, read_all_handoff_files, write_handoff_file

        for issue in ["113", "114", "115"]:
            write_handoff_file(
                tmp_path, DashboardHandoff(source="dev", status="awaiting_action", issue=issue, summary=f"#{issue}")
            )

        all_h = read_all_handoff_files(tmp_path)
        assert len(all_h) == 3
        issues = {h.issue for h in all_h}
        assert issues == {"113", "114", "115"}

    def test_parallel_writes_coexist(self, tmp_path: Path) -> None:
        from sova.ipc.handoff import DashboardHandoff, write_handoff_file

        for issue in ["113", "114", "115"]:
            write_handoff_file(
                tmp_path, DashboardHandoff(source="dev", status="awaiting_action", issue=issue, summary=f"#{issue}")
            )

        cdir = tmp_path / ".claude" / "agent-control"
        assert (cdir / "handoff-113.json").exists()
        assert (cdir / "handoff-114.json").exists()
        assert (cdir / "handoff-115.json").exists()


class TestPerIssueHandoffService:
    def test_clear_specific_issue(self, tmp_path: Path, monkeypatch) -> None:
        from sova.ipc.handoff import DashboardHandoff, write_handoff_file
        from sova.runs import handoff_store

        monkeypatch.setattr(handoff_store, "current_project_dir", lambda: tmp_path)
        handoff_store._handoff_caches.clear()

        write_handoff_file(tmp_path, DashboardHandoff(source="dev", status="awaiting_action", issue="113", summary="a"))
        write_handoff_file(tmp_path, DashboardHandoff(source="dev", status="awaiting_action", issue="114", summary="b"))

        cleared = handoff_store.clear_handoff(issue="113")
        assert cleared is True

        cdir = tmp_path / ".claude" / "agent-control"
        assert not (cdir / "handoff-113.json").exists()
        assert (cdir / "handoff-114.json").exists()

    def test_clear_all(self, tmp_path: Path, monkeypatch) -> None:
        from sova.ipc.handoff import DashboardHandoff, write_handoff_file
        from sova.runs import handoff_store

        monkeypatch.setattr(handoff_store, "current_project_dir", lambda: tmp_path)
        handoff_store._handoff_caches.clear()

        write_handoff_file(tmp_path, DashboardHandoff(source="dev", status="awaiting_action", issue="113", summary="a"))
        write_handoff_file(tmp_path, DashboardHandoff(source="dev", status="awaiting_action", issue="114", summary="b"))

        cleared = handoff_store.clear_all_handoffs()
        assert cleared is True

        cdir = tmp_path / ".claude" / "agent-control"
        assert not (cdir / "handoff-113.json").exists()
        assert not (cdir / "handoff-114.json").exists()

    def test_get_all_handoffs(self, tmp_path: Path, monkeypatch) -> None:
        from sova.ipc.handoff import DashboardHandoff, write_handoff_file
        from sova.runs import handoff_store

        monkeypatch.setattr(handoff_store, "current_project_dir", lambda: tmp_path)
        handoff_store._handoff_caches.clear()

        write_handoff_file(tmp_path, DashboardHandoff(source="dev", status="awaiting_action", issue="113", summary="a"))
        write_handoff_file(tmp_path, DashboardHandoff(source="dev", status="awaiting_action", issue="114", summary="b"))

        all_h = handoff_store.get_all_handoffs()
        assert len(all_h) == 2
        issues = {h["issue"] for h in all_h}
        assert issues == {"113", "114"}

    def test_get_handoff_with_issue(self, tmp_path: Path, monkeypatch) -> None:
        from sova.ipc.handoff import DashboardHandoff, write_handoff_file
        from sova.runs import handoff_store

        monkeypatch.setattr(handoff_store, "current_project_dir", lambda: tmp_path)
        handoff_store._handoff_caches.clear()

        write_handoff_file(tmp_path, DashboardHandoff(source="dev", status="awaiting_action", issue="113", summary="a"))
        write_handoff_file(tmp_path, DashboardHandoff(source="dev", status="awaiting_action", issue="114", summary="b"))

        h = handoff_store.get_handoff(issue="113")
        assert h is not None
        assert h["issue"] == "113"


# ---------------------------------------------------------------------------
# Handoff API
# ---------------------------------------------------------------------------


class TestHandoffAPI:
    @pytest.fixture(autouse=True)
    def _isolate_handoff(self, tmp_path, monkeypatch):
        from sova.runs import handoff_store

        monkeypatch.setattr(handoff_store, "current_project_dir", lambda: tmp_path)
        handoff_store._handoff_caches.clear()

    async def test_get_handoff_none(self, client: AsyncClient) -> None:
        resp = await client.get("/api/handoff")
        assert resp.status_code == 200
        data = resp.json()
        assert data["has_handoff"] is False

    async def test_get_handoff_with_file(self, client: AsyncClient, tmp_path) -> None:
        import json

        control_dir = tmp_path / ".claude" / "agent-control"
        control_dir.mkdir(parents=True)
        handoff_data = {
            "id": "test-123",
            "source": "integrate-pr",
            "status": "awaiting_action",
            "summary": "Test handoff",
            "created_at": "2026-04-20T10:00:00Z",
            "next_actions": [
                {
                    "id": "integrate",
                    "label": "Integrate PR",
                    "style": "approve",
                    "mode": "claude-command",
                    "command": "integrate-pr",
                },
            ],
        }
        (control_dir / "handoff.json").write_text(json.dumps(handoff_data))

        resp = await client.get("/api/handoff")
        assert resp.status_code == 200
        data = resp.json()
        assert data["has_handoff"] is True
        assert data["handoff"]["source"] == "integrate-pr"
        assert len(data["handoff"]["next_actions"]) == 1

    async def test_unreadable_handoffs_are_listed_project_wide_without_an_issue(
        self, client: AsyncClient, tmp_path
    ) -> None:
        control_dir = tmp_path / ".claude" / "agent-control"
        control_dir.mkdir(parents=True)
        (control_dir / "handoff-5.json").write_text("{not json", encoding="utf-8")
        (control_dir / "handoff-6.json").write_text("[]", encoding="utf-8")

        resp = await client.get("/api/handoff")

        assert resp.status_code == 200
        assert sorted(resp.json()["unreadable_handoffs"]) == [
            str(control_dir / "handoff-5.json"),
            str(control_dir / "handoff-6.json"),
        ]

    async def test_non_object_handoff_is_reported_not_a_500(self, client: AsyncClient, tmp_path) -> None:
        """A handoff file holding valid JSON that is not an object used to raise in the created_at sort."""
        import json

        control_dir = tmp_path / ".claude" / "agent-control"
        control_dir.mkdir(parents=True)
        good = {"id": "g", "source": "developer", "status": "completed", "summary": "ok", "issue": "1"}
        (control_dir / "handoff-1.json").write_text(json.dumps(good), encoding="utf-8")
        (control_dir / "handoff-2.json").write_text("[]", encoding="utf-8")

        resp = await client.get("/api/handoff")

        assert resp.status_code == 200
        data = resp.json()
        assert data["handoff"]["issue"] == "1"
        assert data["unreadable_handoffs"] == [str(control_dir / "handoff-2.json")]

    async def test_issue_filter_narrows_unreadable_handoffs_to_that_issue(self, client: AsyncClient, tmp_path) -> None:
        control_dir = tmp_path / ".claude" / "agent-control"
        control_dir.mkdir(parents=True)
        (control_dir / "handoff-5.json").write_text("{not json", encoding="utf-8")
        (control_dir / "handoff-6.json").write_text("{not json", encoding="utf-8")
        (control_dir / "handoff.json").write_text("{not json", encoding="utf-8")

        resp = await client.get("/api/handoff", params={"issue": "5"})

        assert resp.status_code == 200
        data = resp.json()
        assert data["has_handoff"] is False
        assert sorted(data["unreadable_handoffs"]) == [
            str(control_dir / "handoff-5.json"),
            str(control_dir / "handoff.json"),
        ]

    async def test_schema_invalid_handoff_is_rendered_and_listed_separately(
        self, client: AsyncClient, tmp_path
    ) -> None:
        """The dashboard renders legacy shapes, but the pipeline skips them, so the response names them."""
        import json

        control_dir = tmp_path / ".claude" / "agent-control"
        control_dir.mkdir(parents=True)
        good = {"id": "g", "source": "developer", "status": "completed", "summary": "ok", "issue": "1"}
        (control_dir / "handoff-1.json").write_text(json.dumps(good), encoding="utf-8")
        (control_dir / "handoff-15.json").write_text('{"issue": "15", "source": "reviewer"}', encoding="utf-8")

        resp = await client.get("/api/handoff")

        assert resp.status_code == 200
        data = resp.json()
        assert sorted(h["issue"] for h in data["handoffs"]) == ["1", "15"]
        assert data["unreadable_handoffs"] == []
        assert data["schema_invalid_handoffs"] == [str(control_dir / "handoff-15.json")]

    async def test_issue_filter_narrows_schema_invalid_handoffs_to_that_issue(
        self, client: AsyncClient, tmp_path
    ) -> None:
        control_dir = tmp_path / ".claude" / "agent-control"
        control_dir.mkdir(parents=True)
        (control_dir / "handoff-5.json").write_text('{"issue": "5"}', encoding="utf-8")
        (control_dir / "handoff-6.json").write_text('{"issue": "6"}', encoding="utf-8")

        resp = await client.get("/api/handoff", params={"issue": "5"})

        assert resp.status_code == 200
        data = resp.json()
        assert data["has_handoff"] is True
        assert data["schema_invalid_handoffs"] == [str(control_dir / "handoff-5.json")]

    async def test_clear_handoff_no_file(self, client: AsyncClient) -> None:
        resp = await client.post("/api/handoff/clear")
        assert resp.status_code == 200
        data = resp.json()
        assert data["cleared"] is False

    async def test_clear_handoff_with_file(self, client: AsyncClient, tmp_path) -> None:
        import json

        control_dir = tmp_path / ".claude" / "agent-control"
        control_dir.mkdir(parents=True)
        (control_dir / "handoff.json").write_text(
            json.dumps(
                {
                    "id": "test-456",
                    "source": "test",
                    "status": "completed",
                    "summary": "Done",
                    "created_at": "2026-04-20T10:00:00Z",
                }
            )
        )

        resp = await client.post("/api/handoff/clear")
        assert resp.status_code == 200
        data = resp.json()
        assert data["cleared"] is True

        # File should be gone
        assert not (control_dir / "handoff.json").exists()
        # Archive should exist
        assert (control_dir / "handoff-archive").exists()

    @pytest.mark.parametrize(
        ("body", "cleared"), [({"issue": ""}, False), ({"issue": "#"}, False), ({"issue": None}, False), ({}, True)]
    )
    async def test_only_a_missing_issue_clears_every_handoff(
        self, client: AsyncClient, tmp_path, body: dict, cleared: bool
    ) -> None:
        control_dir = tmp_path / ".claude" / "agent-control"
        control_dir.mkdir(parents=True)
        files = [control_dir / "handoff-1.json", control_dir / "handoff.json"]
        for f in files:
            f.write_text('{"source": "test", "status": "awaiting_action"}', encoding="utf-8")

        resp = await client.post("/api/handoff/clear", json=body)

        assert resp.json()["cleared"] is cleared
        assert [f.exists() for f in files] == [not cleared, not cleared]

    @staticmethod
    def _write_four_handoffs(tmp_path: Path) -> Path:
        control_dir = tmp_path / ".claude" / "agent-control"
        control_dir.mkdir(parents=True)
        for name, data in {
            "handoff-pr-12.json": {"pr_number": 12},
            "handoff-pr-120.json": {"pr_number": 120},
            "handoff-12.json": {"issue": "12", "pr_number": 12},
            "handoff.json": {"issue": "", "pr_number": 7},
        }.items():
            (control_dir / name).write_text(json.dumps({"status": "awaiting_action", **data}), encoding="utf-8")
        return control_dir

    @pytest.mark.parametrize(
        ("body", "gone"),
        [
            pytest.param({"pr_number": 12}, {"handoff-pr-12.json"}, id="its own file"),
            pytest.param({"issue": "", "pr_number": 12}, {"handoff-pr-12.json"}, id="with an empty issue"),
            pytest.param({"pr_number": 7}, {"handoff.json"}, id="the shared file naming the PR"),
            pytest.param({"issue": "12", "pr_number": None}, {"handoff-12.json"}, id="an issue and a null PR"),
            pytest.param({"pr_number": 99}, set(), id="no such PR"),
            pytest.param({"pr_number": None}, set(), id="null PR"),
            pytest.param({"issue": "", "pr_number": None}, set(), id="empty issue and null PR"),
        ],
    )
    async def test_a_pr_number_clears_only_that_prs_issueless_handoff(
        self, client: AsyncClient, tmp_path, body: dict, gone: set[str]
    ) -> None:
        control_dir = self._write_four_handoffs(tmp_path)
        before = {p.name for p in control_dir.glob("*.json")}

        resp = await client.post("/api/handoff/clear", json=body)

        assert (resp.status_code, resp.json()) == (200, {"cleared": bool(gone)})
        assert before - {p.name for p in control_dir.glob("*.json")} == gone

    @pytest.mark.parametrize(
        "body",
        [
            {"pr_number": 0},
            {"pr_number": -12},
            {"pr_number": True},
            {"pr_number": "x"},
            {"issue": "12", "pr_number": 12},
        ],
    )
    async def test_an_invalid_or_ambiguous_clear_is_rejected_and_clears_nothing(
        self, client: AsyncClient, tmp_path, body: dict
    ) -> None:
        control_dir = self._write_four_handoffs(tmp_path)

        resp = await client.post("/api/handoff/clear", json=body)

        assert resp.status_code == 422
        assert len(list(control_dir.glob("*.json"))) == 4

    async def test_a_pr_clear_of_an_unreadable_file_is_a_conflict(self, client: AsyncClient, tmp_path) -> None:
        hf = self._write_four_handoffs(tmp_path) / "handoff-pr-99.json"
        hf.write_text("{not json", encoding="utf-8")

        resp = await client.post("/api/handoff/clear", json={"pr_number": 99})

        assert (resp.status_code, resp.json()["detail"]) == (409, "The PR's handoff file is unreadable and was kept")
        assert hf.exists()

    async def test_an_issue_that_names_none_is_not_a_second_target(self, client: AsyncClient, tmp_path) -> None:
        self._write_four_handoffs(tmp_path)

        resp = await client.post("/api/handoff/clear", json={"issue": " #", "pr_number": 12})

        assert (resp.status_code, resp.json()) == (200, {"cleared": True})

    @pytest.mark.parametrize(
        ("details", "status", "listed"),
        [
            pytest.param({"merged": True}, "awaiting_action", ("completed", []), id="merged"),
            pytest.param({"merged": True}, "failed", ("failed", [{"id": "go"}]), id="merged but failed"),
            pytest.param({"merged": False}, "awaiting_action", ("awaiting_action", [{"id": "go"}]), id="not merged"),
            pytest.param({"merged": "true"}, "awaiting_action", ("awaiting_action", [{"id": "go"}]), id="text"),
            pytest.param(["merged"], "awaiting_action", ("awaiting_action", [{"id": "go"}]), id="not an object"),
        ],
    )
    async def test_a_merged_handoff_still_awaiting_action_is_listed_as_completed(
        self, client: AsyncClient, tmp_path, monkeypatch, details: object, status: str, listed: tuple[str, list]
    ) -> None:
        from unittest.mock import AsyncMock

        control_dir = tmp_path / ".claude" / "agent-control"
        control_dir.mkdir(parents=True)
        stored = {"status": status, "pr_number": 9, "details": details, "next_actions": [{"id": "go"}]}
        path = control_dir / "handoff-pr-9.json"
        path.write_text(json.dumps(stored), encoding="utf-8")
        synthesized = AsyncMock(return_value={"source": "pr-review-state", "status": "awaiting_action"})
        monkeypatch.setattr("sova.runs.handoff_store.get_synthesized_handoff", synthesized)

        handoffs = (await client.get("/api/handoff")).json()["handoffs"]

        assert [(h["status"], h["next_actions"]) for h in handoffs] == [listed]
        # Nothing takes the completed handoff's place, and listing writes nothing.
        synthesized.assert_not_awaited()
        assert json.loads(path.read_text(encoding="utf-8")) == stored

    async def test_execute_no_handoff(self, client: AsyncClient) -> None:
        resp = await client.post(
            "/api/handoff/execute",
            json={"action_id": "merge"},
        )
        assert resp.status_code == 404
        data = resp.json()
        assert "not found" in data["detail"]

    async def test_execute_action_not_found(self, client: AsyncClient, tmp_path) -> None:
        import json

        control_dir = tmp_path / ".claude" / "agent-control"
        control_dir.mkdir(parents=True)
        (control_dir / "handoff.json").write_text(
            json.dumps(
                {
                    "id": "test-789",
                    "source": "test",
                    "status": "awaiting_action",
                    "summary": "Test",
                    "created_at": "2026-04-20T10:00:00Z",
                    "next_actions": [{"id": "merge", "label": "Merge"}],
                }
            )
        )

        resp = await client.post(
            "/api/handoff/execute",
            json={"action_id": "nonexistent"},
        )
        assert resp.status_code == 404
        data = resp.json()
        assert "not found" in data["detail"]

    async def test_execute_agent_action_passes_pr_number(self, client: AsyncClient, tmp_path) -> None:
        """Executing an agent-mode handoff action should pass pr_number to start_agent."""
        import json
        from unittest.mock import AsyncMock, patch

        from sova.runs import lifecycle as agent_lifecycle

        control_dir = tmp_path / ".claude" / "agent-control"
        control_dir.mkdir(parents=True)
        (control_dir / "handoff.json").write_text(
            json.dumps(
                {
                    "id": "test-pr",
                    "source": "reviewer",
                    "status": "awaiting_action",
                    "issue": "16",
                    "pr_number": 67,
                    "summary": "5 findings",
                    "created_at": "2026-05-02T22:00:00Z",
                    "next_actions": [
                        {
                            "id": "address_review",
                            "label": "Address Review",
                            "mode": "agent",
                            "args": {"issue": "16", "pr": 67, "role": "developer"},
                            "auto_execute": True,
                        }
                    ],
                }
            )
        )

        with patch.object(
            agent_lifecycle,
            "start_agent",
            new_callable=AsyncMock,
            return_value={"status": "started", "run_id": 1, "pid": 123},
        ) as mock_start:
            resp = await client.post("/api/handoff/execute", json={"action_id": "address_review"})

        assert resp.status_code == 200
        mock_start.assert_awaited_once()
        call_kwargs = mock_start.call_args
        assert call_kwargs.kwargs["pr_number"] == 67
        assert call_kwargs.args[0] == "16"

    async def test_execute_finds_a_pr_only_handoff_by_its_pr_ref(self, client: AsyncClient, tmp_path) -> None:
        """The activity feed posts ``pr:N`` as the issue for a PR with no issue, and that finds the PR's handoff."""
        import json
        from unittest.mock import AsyncMock, patch

        from sova.runs import lifecycle as agent_lifecycle

        control_dir = tmp_path / ".claude" / "agent-control"
        control_dir.mkdir(parents=True)
        base = {"source": "reviewer", "status": "awaiting_action", "created_at": "2026-05-02T22:00:00Z"}
        (control_dir / "handoff.json").write_text(
            json.dumps(
                {
                    **base,
                    "id": "pr-only",
                    "pr_number": 67,
                    "next_actions": [
                        {"id": "merge", "label": "Merge", "mode": "agent", "args": {"issue": "", "pr": 67}}
                    ],
                }
            )
        )
        with patch.object(
            agent_lifecycle,
            "start_agent",
            new_callable=AsyncMock,
            return_value={"status": "started", "run_id": 1, "pid": 123},
        ) as mock_start:
            wrong = await client.post("/api/handoff/execute", json={"action_id": "merge", "issue": "pr:68"})
            right = await client.post("/api/handoff/execute", json={"action_id": "merge", "issue": "pr:67"})

        assert wrong.status_code == 404
        assert right.status_code == 200
        assert right.json()["status"] == "started"
        mock_start.assert_awaited_once()
        call = mock_start.await_args
        # The agent starts against the PR, not against the raw ``pr:67`` ref passed off as an issue.
        assert call.kwargs["pr_number"] == 67
        assert call.args[0] == ""

    @pytest.mark.parametrize("ref", ["pr:", "pr:abc", "pr:67x", "pr:-1", "pr: 67", "PR:67"])
    async def test_a_malformed_pr_ref_matches_no_handoff_and_starts_nothing(
        self, client: AsyncClient, tmp_path, ref: str
    ) -> None:
        import json
        from unittest.mock import AsyncMock, patch

        from sova.runs import lifecycle as agent_lifecycle

        control_dir = tmp_path / ".claude" / "agent-control"
        control_dir.mkdir(parents=True)
        (control_dir / "handoff.json").write_text(
            json.dumps(
                {
                    "id": "pr-only",
                    "source": "reviewer",
                    "status": "awaiting_action",
                    "pr_number": 67,
                    "created_at": "2026-05-02T22:00:00Z",
                    "next_actions": [
                        {"id": "merge", "label": "Merge", "mode": "agent", "args": {"issue": "", "pr": 67}}
                    ],
                }
            )
        )
        with patch.object(agent_lifecycle, "start_agent", new_callable=AsyncMock) as mock_start:
            resp = await client.post("/api/handoff/execute", json={"action_id": "merge", "issue": ref})

        assert resp.status_code == 404
        mock_start.assert_not_awaited()

    async def test_a_pr_ref_runs_the_handoff_that_carries_that_pr_not_another_one_offering_the_same_action(
        self, client: AsyncClient, tmp_path
    ) -> None:
        """Two handoffs: one for issue 16 (with PR 67) and one for PR 68 alone, both offering ``merge``. A ``pr:N``
        ref picks the handoff carrying that PR, never another one that offers the same action."""
        import json
        from unittest.mock import AsyncMock, patch

        from sova.runs import lifecycle as agent_lifecycle

        control_dir = tmp_path / ".claude" / "agent-control"
        control_dir.mkdir(parents=True)
        base = {"source": "reviewer", "status": "awaiting_action", "created_at": "2026-05-02T22:00:00Z"}
        (control_dir / "handoff-16.json").write_text(
            json.dumps(
                {
                    **base,
                    "id": "with-issue",
                    "issue": "16",
                    "pr_number": 67,
                    "next_actions": [
                        {"id": "merge", "label": "Merge", "mode": "agent", "args": {"issue": "16", "pr": 67}}
                    ],
                }
            )
        )
        # A handoff with no issue lives in the legacy file (``handoff_filename`` of no issue).
        (control_dir / "handoff.json").write_text(
            json.dumps(
                {
                    **base,
                    "id": "pr-only",
                    "pr_number": 68,
                    "next_actions": [
                        {"id": "merge", "label": "Merge", "mode": "agent", "args": {"issue": "", "pr": 68}}
                    ],
                }
            )
        )
        with patch.object(
            agent_lifecycle,
            "start_agent",
            new_callable=AsyncMock,
            return_value={"status": "started", "run_id": 1, "pid": 123},
        ) as mock_start:
            # The PR of an issue-backed handoff finds it (the PR is the same work), and clears only that issue's file.
            by_pr = await client.post("/api/handoff/execute", json={"action_id": "merge", "issue": "pr:67"})
            assert by_pr.status_code == 200
            assert mock_start.await_args.kwargs["pr_number"] == 67
            assert mock_start.await_args.args[0] == "16"
            pr_only = await client.post("/api/handoff/execute", json={"action_id": "merge", "issue": "pr:68"})
            assert pr_only.status_code == 200
            assert mock_start.await_args.kwargs["pr_number"] == 68
            assert mock_start.await_args.args[0] == ""
        assert mock_start.await_count == 2

    async def test_agents_page_has_interrupted_banner(self, client: AsyncClient) -> None:
        resp = await client.get("/work")
        assert resp.status_code == 200
        assert 'id="interrupted-banner"' in resp.text
        assert "checkInterrupted" in agents_page_source()
        assert "dismissInterrupted" in agents_page_source()

    async def test_agents_page_has_status_filter(self, client: AsyncClient) -> None:
        from sova.core.state import TASK_RUN_TERMINAL

        resp = await client.get("/work")
        assert resp.status_code == 200
        assert 'id="filter-status"' in resp.text
        for status in TASK_RUN_TERMINAL:
            assert f'<option value="{status}">' in resp.text

    async def test_agents_page_history_filters_are_rendered(self, client: AsyncClient) -> None:
        """The filter bar's controls; tests/test_dashboard_run_history.py drives them under Node and checks
        each one reaches the /work/history query."""
        resp = await client.get("/work")
        assert resp.status_code == 200
        for element_id in ("filter-action", "filter-number", "history-from", "history-to", "history-clear"):
            assert f'id="{element_id}"' in resp.text, element_id
        for preset in ("today", "7d", "30d", "all", "custom"):
            assert f'id="history-range-{preset}"' in resp.text, preset
        seven_days = resp.text[resp.text.index('id="history-range-7d"') :]
        assert 'aria-pressed="true"' in seven_days[: seven_days.index(">")], "Last 7 days is the default range"
        assert 'id="filter-role"' not in resp.text

    async def test_agents_page_history_rerun_button_carries_run_id(self, client: AsyncClient) -> None:
        """The history re-run button must thread data-run-id through so the delegated
        click handler can auto-dismiss the originating interrupted run, matching the
        banner's own re-run button (source-level check, same pattern as above)."""
        resp = await client.get("/work")
        assert resp.status_code == 200
        idx = agents_page_source().find("function _rerunButton(")
        assert idx != -1, "_rerunButton() not found in the history module"
        body = agents_page_source()[idx : idx + 800]
        assert "data-run-id=" in body

    async def test_agents_page_has_pr_summary_strip(self, client: AsyncClient) -> None:
        resp = await client.get("/work")
        assert resp.status_code == 200
        assert 'id="pr-summary-strip"' in resp.text
        assert "renderPrSummary" in agents_page_source()

    async def test_pr_summary_strip_js_constants_and_structure(self, client: AsyncClient) -> None:
        """Verify JS constants, metric labels, and stale threshold for renderPrSummary."""
        resp = await client.get("/work")
        assert resp.status_code == 200
        html = agents_page_source()
        # Stale threshold: 7 days in seconds
        assert "_STALE_THRESHOLD_SECONDS = 7 * 86400" in html
        # Caching key mechanism
        assert "_lastPrSummaryKey" in html
        # All six metric labels present in the metrics array
        for label in ("Open", "Review", "Changes", "CI Fail", "Ready", "Stale"):
            assert f"label: '{label}'" in html
        # Avg Age fallback label when stale count is zero
        assert "'Avg Age'" in html
        # Error handling: try-catch wraps the function body
        assert "console.error('PR summary render failed:'" in html

    async def test_pr_summary_strip_state_counting_logic(self, client: AsyncClient) -> None:
        """Verify JS logic counts the correct computed_state values for each metric."""
        resp = await client.get("/work")
        assert resp.status_code == 200
        html = agents_page_source()
        # awaiting_review state counted
        assert "st === 'awaiting_review'" in html
        # changes_requested state counted
        assert "st === 'changes_requested'" in html
        # Only approved_ci_green counted for Ready metric
        assert "st === 'approved_ci_green'" in html
        # CI fail detection via ci_status field
        assert "pr.ci_status === 'failed'" in html

    async def test_pr_summary_strip_visible_when_collapsed(self, client: AsyncClient) -> None:
        """Verify the summary strip stays visible when the tracker list is collapsed."""
        resp = await client.get("/work")
        assert resp.status_code == 200
        html = agents_page_source()
        # Strip starts hidden (empty data, not collapsed state)
        assert 'id="pr-summary-strip" class="hidden"' in resp.text
        # togglePrTracker only hides the list, not the strip
        assert "list.classList.toggle('hidden', _prTrackerCollapsed)" in html
        # Strip becomes visible via classList.remove('hidden') when data arrives
        assert "strip.classList.remove('hidden')" in html

    async def test_pr_summary_strip_dynamic_grid_cols(self, client: AsyncClient) -> None:
        """Verify grid-cols is computed from metrics.length, not hardcoded."""
        resp = await client.get("/work")
        assert resp.status_code == 200
        html = agents_page_source()
        assert "grid-cols-' + metrics.length + '" in html

    async def test_pr_api_provides_fields_for_metrics(self, client: AsyncClient, monkeypatch) -> None:
        """Verify /api/prs/open returns all fields needed by renderPrSummary."""
        from unittest.mock import AsyncMock

        mock_prs = [
            {
                "number": 1,
                "title": "Test PR",
                "computed_state": "awaiting_review",
                "age_seconds": 700000,
                "ci_status": "failed",
            },
            {
                "number": 2,
                "title": "Old PR",
                "computed_state": "approved",
                "age_seconds": 100,
                "ci_status": "passed",
            },
        ]
        monkeypatch.setattr(
            "sova.dashboard.routers.prs.list_open_prs_with_state",
            AsyncMock(return_value=mock_prs),
        )
        resp = await client.get("/api/prs/open")
        assert resp.status_code == 200
        prs = resp.json()["prs"]
        assert len(prs) == 2
        # All fields required by renderPrSummary are present
        for pr in prs:
            assert "computed_state" in pr
            assert "age_seconds" in pr
            assert "ci_status" in pr

    async def test_pr_summary_ready_counts_only_approved_ci_green(self, client: AsyncClient) -> None:
        """Ready metric must count only approved_ci_green, not plain approved."""
        resp = await client.get("/work")
        assert resp.status_code == 200
        html = agents_page_source()
        # The approved counter increments only for approved_ci_green
        assert "st === 'approved_ci_green') approved++" in html
        # Plain 'approved' without ci_green must NOT increment the counter
        assert "st === 'approved') approved++" not in html

    async def test_pr_summary_empty_array_hides_strip(self, client: AsyncClient) -> None:
        """When PR data is empty, the strip is hidden and cache key is cleared."""
        resp = await client.get("/work")
        assert resp.status_code == 200
        html = agents_page_source()
        # Empty-array guard: hide strip and clear key
        assert "if (!prs.length)" in html
        assert "_lastPrSummaryKey = null" in html

    async def test_pr_summary_avg_age_fallback(self, client: AsyncClient) -> None:
        """When stale count is zero, the Stale cell shows avg age instead."""
        resp = await client.get("/work")
        assert resp.status_code == 200
        html = agents_page_source()
        # Stale cell toggles between stale count and avg age
        assert "m.label === 'Stale' && m.value === 0 ? avgAge : String(m.value)" in html
        assert "m.label === 'Stale' && m.value === 0 ? 'Avg Age' : m.label" in html

    async def test_pr_summary_cache_key_includes_all_metrics(self, client: AsyncClient) -> None:
        """Cache key must include all metric values to detect any change."""
        resp = await client.get("/work")
        assert resp.status_code == 200
        html = agents_page_source()
        # Key joins all six computed values plus ageHours
        assert "[total, awaitingReview, changesRequested, ciFailing, approved, stale, ageHours].join(',')" in html

    async def test_pr_summary_strip_not_hidden_on_collapse_in_toggle(self, client: AsyncClient) -> None:
        """togglePrTracker must not hide the summary strip."""
        resp = await client.get("/work")
        assert resp.status_code == 200
        html = agents_page_source()
        # The toggle function should NOT contain strip visibility logic
        # (strip stays visible regardless of collapse state)
        assert "strip.classList.toggle('hidden'" not in html


# ---------------------------------------------------------------------------
# Synthesize PR actions
# ---------------------------------------------------------------------------


class TestHandoffFallback:
    @pytest.fixture(autouse=True)
    def _isolate(self, tmp_path, monkeypatch):
        from sova.runs import handoff_store

        monkeypatch.setattr(handoff_store, "current_project_dir", lambda: tmp_path)
        handoff_store._handoff_caches.clear()

    async def test_get_handoff_falls_back_to_synthesized(self, client: AsyncClient, monkeypatch) -> None:
        from unittest.mock import AsyncMock

        synthesized = {
            "source": "pr-review-state",
            "status": "awaiting_action",
            "issue": "42",
            "pr_number": 99,
            "summary": "Actions synthesized from PR review state",
            "next_actions": [
                {
                    "id": "address_review",
                    "label": "Address Review",
                    "mode": "agent",
                    "args": {"issue": "42", "pr": 99, "role": "developer"},
                },
            ],
        }
        monkeypatch.setattr(
            "sova.runs.handoff_store.get_synthesized_handoff",
            AsyncMock(return_value=synthesized),
        )

        resp = await client.get("/api/handoff")
        assert resp.status_code == 200
        data = resp.json()
        assert data["has_handoff"] is True
        assert data["handoff"]["source"] == "pr-review-state"
        assert len(data["handoff"]["next_actions"]) == 1

    async def test_file_handoff_takes_precedence(self, client: AsyncClient, tmp_path, monkeypatch) -> None:
        import json
        from unittest.mock import AsyncMock

        control_dir = tmp_path / ".claude" / "agent-control"
        control_dir.mkdir(parents=True)
        (control_dir / "handoff.json").write_text(
            json.dumps(
                {
                    "id": "file-handoff",
                    "source": "reviewer",
                    "status": "awaiting_action",
                    "summary": "From file",
                    "created_at": "2026-04-20T10:00:00Z",
                    "next_actions": [{"id": "integrate", "label": "Integrate"}],
                }
            )
        )

        mock_synth = AsyncMock(return_value={"source": "pr-review-state", "next_actions": []})
        monkeypatch.setattr(
            "sova.runs.handoff_store.get_synthesized_handoff",
            mock_synth,
        )

        resp = await client.get("/api/handoff")
        data = resp.json()
        assert data["has_handoff"] is True
        assert data["handoff"]["source"] == "reviewer"
        # Synthesized should not have been called
        mock_synth.assert_not_awaited()

    async def test_no_handoff_and_no_synthesis(self, client: AsyncClient, monkeypatch) -> None:
        from unittest.mock import AsyncMock

        monkeypatch.setattr(
            "sova.runs.handoff_store.get_synthesized_handoff",
            AsyncMock(return_value=None),
        )

        resp = await client.get("/api/handoff")
        data = resp.json()
        assert data["has_handoff"] is False


# ---------------------------------------------------------------------------
# _summarize_ci_checks
# ---------------------------------------------------------------------------


class TestExecuteHandoffAction:
    @pytest.fixture(autouse=True)
    def _isolate(self, tmp_path, monkeypatch):
        from sova.runs import handoff_store

        monkeypatch.setattr(handoff_store, "current_project_dir", lambda: tmp_path)
        handoff_store._handoff_caches.clear()

    async def test_execute_synthesized_handoff_action(self, client: AsyncClient, monkeypatch) -> None:
        from unittest.mock import AsyncMock, MagicMock

        synthesized = {
            "source": "pr-review-state",
            "status": "awaiting_action",
            "issue": "42",
            "pr_number": 99,
            "summary": "Synthesized",
            "next_actions": [
                {
                    "id": "address_review",
                    "label": "Address Review",
                    "description": "Address review findings",
                    "style": "approve",
                    "mode": "agent",
                    "command": "",
                    "args": {"issue": "42", "pr": 99, "role": "developer"},
                    "auto_execute": False,
                },
            ],
        }
        monkeypatch.setattr(
            "sova.runs.handoff_store.get_synthesized_handoff",
            AsyncMock(return_value=synthesized),
        )
        monkeypatch.setattr(
            "sova.runs.lifecycle.start_agent",
            AsyncMock(return_value={"status": "started", "run_id": 1}),
        )
        mock_invalidate = MagicMock()
        monkeypatch.setattr(
            "sova.runs.handoff_store.invalidate_synthesis_cache",
            mock_invalidate,
        )

        resp = await client.post("/api/handoff/execute", json={"action_id": "address_review"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["action"] == "Address Review"
        mock_invalidate.assert_called_once_with("42", 99)

    async def test_execute_action_not_found(self, client: AsyncClient, monkeypatch) -> None:
        from unittest.mock import AsyncMock

        monkeypatch.setattr(
            "sova.runs.handoff_store.get_synthesized_handoff",
            AsyncMock(
                return_value={
                    "source": "pr-review-state",
                    "next_actions": [{"id": "integrate", "label": "Integrate"}],
                }
            ),
        )

        resp = await client.post("/api/handoff/execute", json={"action_id": "nonexistent"})
        assert resp.status_code == 404

    async def test_execute_no_handoff(self, client: AsyncClient, monkeypatch) -> None:
        from unittest.mock import AsyncMock

        monkeypatch.setattr(
            "sova.runs.handoff_store.get_synthesized_handoff",
            AsyncMock(return_value=None),
        )

        resp = await client.post("/api/handoff/execute", json={"action_id": "anything"})
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Spec action execution via handoff endpoint
# ---------------------------------------------------------------------------


class TestExecuteSpecActions:
    """Test that synthesized spec actions (approve/reject) are executable."""

    @pytest.fixture(autouse=True)
    def _isolate(self, tmp_path, monkeypatch):
        from sova.runs import handoff_store

        monkeypatch.setattr(handoff_store, "current_project_dir", lambda: tmp_path)
        handoff_store._handoff_caches.clear()

    async def test_approve_spec_calls_resume_from_approval(self, client: AsyncClient, monkeypatch) -> None:
        from unittest.mock import AsyncMock

        monkeypatch.setattr(
            "sova.runs.handoff_store.get_synthesized_handoff",
            AsyncMock(return_value=None),
        )
        monkeypatch.setattr(
            "sova.runs.handoff_store.find_awaiting_approval_run",
            AsyncMock(return_value=42),
        )
        monkeypatch.setattr(
            "sova.runs.approval.resume_from_approval",
            AsyncMock(return_value={"run_id": 100, "resumed_from": 42, "issue": "258", "role": "researcher"}),
        )

        resp = await client.post("/api/handoff/execute", json={"action_id": "approve-spec", "issue": "258"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["action"] == "Approve Spec"
        assert data["run_id"] == 100

    async def test_reject_spec_calls_reject_spec(self, client: AsyncClient, monkeypatch) -> None:
        from unittest.mock import AsyncMock

        monkeypatch.setattr(
            "sova.runs.handoff_store.get_synthesized_handoff",
            AsyncMock(return_value=None),
        )
        monkeypatch.setattr(
            "sova.runs.handoff_store.find_awaiting_approval_run",
            AsyncMock(return_value=42),
        )
        monkeypatch.setattr(
            "sova.runs.approval.reject_spec",
            AsyncMock(return_value={"run_id": 42, "issue": "258", "status": "rejected"}),
        )

        resp = await client.post("/api/handoff/execute", json={"action_id": "reject-spec", "issue": "258"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["action"] == "Reject"
        assert data["status"] == "rejected"

    async def test_spec_action_no_awaiting_run_returns_404(self, client: AsyncClient, monkeypatch) -> None:
        from unittest.mock import AsyncMock

        monkeypatch.setattr(
            "sova.runs.handoff_store.get_synthesized_handoff",
            AsyncMock(return_value=None),
        )
        monkeypatch.setattr(
            "sova.runs.handoff_store.find_awaiting_approval_run",
            AsyncMock(return_value=None),
        )

        resp = await client.post("/api/handoff/execute", json={"action_id": "approve-spec", "issue": "258"})
        assert resp.status_code == 404

    async def test_spec_action_conflict_returns_409(self, client: AsyncClient, monkeypatch) -> None:
        from unittest.mock import AsyncMock

        monkeypatch.setattr(
            "sova.runs.handoff_store.get_synthesized_handoff",
            AsyncMock(return_value=None),
        )
        monkeypatch.setattr(
            "sova.runs.handoff_store.find_awaiting_approval_run",
            AsyncMock(return_value=42),
        )
        monkeypatch.setattr(
            "sova.runs.approval.resume_from_approval",
            AsyncMock(return_value={"error": "conflict", "detail": "Already claimed"}),
        )

        resp = await client.post("/api/handoff/execute", json={"action_id": "approve-spec", "issue": "258"})
        assert resp.status_code == 409


# ---------------------------------------------------------------------------
# reject_spec (DB-level)
# ---------------------------------------------------------------------------


class TestRejectSpec:
    """DB-level tests for the reject_spec service function."""

    async def test_reject_success(self) -> None:
        from sova.runs.approval import reject_spec

        async with await get_session() as session, session.begin():
            run = TaskRun(issue_number="80", role="researcher", status="awaiting_approval")
            session.add(run)
        await session.commit()
        run_id = run.id

        result = await reject_spec(run_id)
        assert result["status"] == "rejected"
        assert result["run_id"] == run_id
        assert result["issue"] == "80"

        async with await get_session() as session, session.begin():
            updated = await session.get(TaskRun, run_id)
        assert updated.status == "rejected"

    async def test_reject_not_found(self) -> None:
        from sova.runs.approval import reject_spec

        result = await reject_spec(999999)
        assert result["error"] == "not_found"

    async def test_reject_wrong_status(self) -> None:
        from sova.runs.approval import reject_spec

        async with await get_session() as session, session.begin():
            run = TaskRun(issue_number="81", role="researcher", status="done")
            session.add(run)
        await session.commit()
        run_id = run.id

        result = await reject_spec(run_id)
        assert result["error"] == "conflict"
        assert "done" in result["detail"]


# ---------------------------------------------------------------------------
# _find_awaiting_approval_run (DB-level)
# ---------------------------------------------------------------------------


class TestFindAwaitingApprovalRun:
    """DB-level tests for the handoff router helper."""

    async def test_finds_most_recent(self) -> None:
        from sova.runs.handoff_store import find_awaiting_approval_run

        async with await get_session() as session, session.begin():
            older = TaskRun(issue_number="90", role="researcher", status="awaiting_approval")
            newer = TaskRun(issue_number="90", role="researcher", status="awaiting_approval")
            session.add_all([older, newer])
        await session.commit()

        result = await find_awaiting_approval_run("90")
        assert result == newer.id

    async def test_returns_none_when_no_match(self) -> None:
        from sova.runs.handoff_store import find_awaiting_approval_run

        result = await find_awaiting_approval_run("nonexistent")
        assert result is None

    async def test_ignores_non_awaiting_runs(self) -> None:
        from sova.runs.handoff_store import find_awaiting_approval_run

        async with await get_session() as session, session.begin():
            run = TaskRun(issue_number="91", role="researcher", status="done")
            session.add(run)
        await session.commit()

        result = await find_awaiting_approval_run("91")
        assert result is None


# ---------------------------------------------------------------------------
# invalidate_synthesis_cache
# ---------------------------------------------------------------------------


class TestExecuteHandoffActionBranches:
    @pytest.fixture(autouse=True)
    def _isolate(self, tmp_path, monkeypatch):
        from sova.runs import handoff_store

        monkeypatch.setattr(handoff_store, "current_project_dir", lambda: tmp_path)
        handoff_store._handoff_caches.clear()

    async def test_execute_claude_command_action(self, client: AsyncClient, monkeypatch) -> None:
        from unittest.mock import AsyncMock

        synthesized = {
            "source": "pr-review-state",
            "issue": "42",
            "pr_number": 99,
            "next_actions": [
                {
                    "id": "integrate",
                    "label": "Integrate PR",
                    "mode": "claude-command",
                    "command": "/integrate-pr 99",
                    "args": {"issue": "42", "pr": 99},
                },
            ],
        }
        monkeypatch.setattr(
            "sova.runs.handoff_store.get_synthesized_handoff",
            AsyncMock(return_value=synthesized),
        )
        start = AsyncMock(return_value={"status": "started", "run_id": 2})
        monkeypatch.setattr("sova.runs.lifecycle.start_command", start)
        monkeypatch.setattr(
            "sova.runs.handoff_store.invalidate_synthesis_cache",
            lambda *a: None,
        )

        resp = await client.post("/api/handoff/execute", json={"action_id": "integrate"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["action"] == "Integrate PR"
        # The stored slash form reaches start_command() as the catalog name it validates.
        start.assert_awaited_once_with(
            "integrate-pr", {"issue": "42", "pr": 99}, autonomous=False, _skip_handoff_clear=True
        )

    async def test_execute_unknown_claude_command_is_refused(
        self, client: AsyncClient, monkeypatch, project_agents, fake_runtime
    ) -> None:
        from unittest.mock import AsyncMock

        synthesized = {
            "source": "pr-review-state",
            "issue": "42",
            "pr_number": 99,
            "next_actions": [
                {
                    "id": "next",
                    "label": "Next step",
                    "mode": "claude-command",
                    "command": "/not-a-real-command 99",
                    "args": {"issue": "42", "pr": 99},
                },
            ],
        }
        monkeypatch.setattr(
            "sova.runs.handoff_store.get_synthesized_handoff",
            AsyncMock(return_value=synthesized),
        )

        resp = await client.post("/api/handoff/execute", json={"action_id": "next"})

        # The same input refusal is a 400 here as on /agents/command.
        assert resp.status_code == 400
        assert "not-a-real-command" in resp.json()["detail"]
        assert fake_runtime.spawn_calls == []

    async def test_execute_shell_action_rejected(self, client: AsyncClient, monkeypatch) -> None:
        from unittest.mock import AsyncMock

        synthesized = {
            "source": "test",
            "next_actions": [
                {"id": "shell_action", "label": "Run Shell", "mode": "shell", "command": "echo hi", "args": {}},
            ],
        }
        monkeypatch.setattr(
            "sova.runs.handoff_store.get_synthesized_handoff",
            AsyncMock(return_value=synthesized),
        )

        resp = await client.post("/api/handoff/execute", json={"action_id": "shell_action"})
        assert resp.status_code == 400
        assert "Shell mode not yet supported" in resp.json()["detail"]

    async def test_execute_unknown_mode_rejected(self, client: AsyncClient, monkeypatch) -> None:
        from unittest.mock import AsyncMock

        synthesized = {
            "source": "test",
            "next_actions": [
                {"id": "weird", "label": "Weird", "mode": "unknown_mode", "command": "x", "args": {}},
            ],
        }
        monkeypatch.setattr(
            "sova.runs.handoff_store.get_synthesized_handoff",
            AsyncMock(return_value=synthesized),
        )

        resp = await client.post("/api/handoff/execute", json={"action_id": "weird"})
        assert resp.status_code == 400
        assert "Unknown execution type" in resp.json()["detail"]


# ---------------------------------------------------------------------------
# Resume from approval: POST /api/agents/{run_id}/resume-from-approval
# ---------------------------------------------------------------------------


class TestApprovalRollbackHelpers:
    """The failure branches of the approval rollback helpers (#1663)."""

    async def test_a_rollback_that_raised_is_logged_when_the_task_was_cancelled_meanwhile(self) -> None:
        import asyncio
        from unittest.mock import patch

        from sova.runs import approval

        gate = asyncio.Event()

        async def rollback() -> None:
            await gate.wait()
            raise RuntimeError("rollback broke")

        async def run() -> None:
            await approval._finish_despite_cancellation(rollback())

        task = asyncio.ensure_future(run())
        await asyncio.sleep(0)
        task.cancel()
        await asyncio.sleep(0)
        with patch.object(approval, "log") as log:
            gate.set()
            with pytest.raises(asyncio.CancelledError):
                await task

        assert log.warning.call_args.args == ("approval.rollback_raised",)

    async def test_a_cancelled_spec_lookup_puts_the_claimed_run_back(self) -> None:
        import asyncio
        from unittest.mock import AsyncMock, patch

        from sova.runs import approval

        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(issue_number="71", role="researcher", status="awaiting_approval")
                session.add(run)
            await session.commit()
            run_id = run.id

        with (
            patch.object(approval, "_approval_project_dir", return_value=None),
            patch.object(approval, "_spec_exists", new=AsyncMock(side_effect=asyncio.CancelledError)),
            pytest.raises(asyncio.CancelledError),
        ):
            await approval.resume_from_approval(run_id)

        async with await get_session() as session:
            assert (await session.get(TaskRun, run_id)).status == "awaiting_approval"

    async def test_a_failing_spec_lookup_puts_the_claimed_run_back(self) -> None:
        from unittest.mock import AsyncMock, patch

        from sova.runs import approval

        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(issue_number="72", role="researcher", status="awaiting_approval")
                session.add(run)
            await session.commit()
            run_id = run.id

        with (
            patch.object(approval, "_approval_project_dir", return_value=None),
            patch.object(approval, "_spec_exists", new=AsyncMock(side_effect=OSError("disk"))),
        ):
            result = await approval.resume_from_approval(run_id)

        assert result["error"] == "start_failed"
        async with await get_session() as session:
            assert (await session.get(TaskRun, run_id)).status == "awaiting_approval"

    async def test_a_refused_start_whose_restore_is_unconfirmed_says_so(self) -> None:
        from unittest.mock import AsyncMock, patch

        from sova.runs import approval

        with (
            patch("sova.runs.lifecycle.start_agent", new=AsyncMock(return_value={"error": "busy", "detail": "No."})),
            patch.object(approval, "_latest_run_id", new=AsyncMock(return_value=0)),
            patch.object(approval, "_restore_awaiting_approval", new=AsyncMock(return_value=True)),
        ):
            result = await approval._resume_claimed_run(1, "73", "developer", None, None)

        assert result["error"] == "busy"
        assert result["restore_unconfirmed"] is True
        assert "could not be put back" in result["detail"]

    async def test_no_baseline_means_no_run_is_the_starts_own(self) -> None:
        from sova.runs import approval

        assert await approval._spawned_run_id("71", "developer", None) is None

    async def test_a_restore_that_cannot_reach_the_database_is_retried_then_logged(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from unittest.mock import patch

        from sqlalchemy.exc import SQLAlchemyError

        from sova.runs import approval

        monkeypatch.setattr(approval, "_RESTORE_RETRY_DELAY_SECONDS", 0)
        with (
            patch.object(approval, "get_session", side_effect=SQLAlchemyError("db down")),
            patch.object(approval, "log") as log,
        ):
            unconfirmed = await approval._restore_awaiting_approval(1, None, caller="test")

        assert unconfirmed is True
        assert log.warning.call_count == approval._RESTORE_ATTEMPTS
        assert log.warning.call_args.args == ("approval.run_restore_db_failed",)
        log.error.assert_called_once_with(
            "approval.run_restore_failed", run_id=1, caller="test", found=None, unconfirmed=True
        )

    async def test_a_baseline_lookup_failure_returns_none(self) -> None:
        from unittest.mock import patch

        from sqlalchemy.exc import SQLAlchemyError

        from sova.runs import approval

        with patch.object(approval, "get_session", side_effect=SQLAlchemyError("db down")):
            assert await approval._latest_run_id("71") is None

    async def test_a_live_run_lookup_failure_returns_none(self) -> None:
        from unittest.mock import patch

        from sqlalchemy.exc import SQLAlchemyError

        from sova.runs import approval

        with patch.object(approval, "get_session", side_effect=SQLAlchemyError("db down")):
            assert await approval._live_run_id("71", after_id=0) is None

    async def test_a_second_undo_returns_its_error_without_reversing_anything(self) -> None:
        from unittest.mock import patch

        from sova.runs import approval

        changes = approval._SpecApprovalChanges(run_id=1, issue="71", undone=True)

        with patch.object(approval, "_finish_despite_cancellation") as finish:
            result = await changes.undo({"error": "again"})

        assert result == {"error": "again"}
        finish.assert_not_called()

    async def test_a_spec_undo_whose_restore_is_unconfirmed_says_so(self) -> None:
        """A researcher approval's rollback must report a restore that may not have landed, as the generic path does."""
        from unittest.mock import AsyncMock, patch

        from sova.runs import approval

        changes = approval._SpecApprovalChanges(run_id=1, issue="71")

        with (
            patch.object(approval, "_adopt_live_developer", new=AsyncMock(return_value=None)),
            patch.object(approval, "_restore_awaiting_approval", new=AsyncMock(return_value=True)),
        ):
            result = await changes.undo({"error": "tracker", "detail": "Failed to move."})

        assert result["error"] == "tracker"
        assert result["restore_unconfirmed"] is True
        assert "could not be put back" in result["detail"]


class TestResumeFromApproval:
    """Tests for the approval resume endpoint and service function."""

    async def test_resume_success(self) -> None:
        """Successful resume spawns a new agent with resume_run_id."""
        from unittest.mock import AsyncMock, patch

        from sova.runs.approval import resume_from_approval

        # Seed a TaskRun with awaiting_approval status
        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(
                    issue_number="50",
                    role="developer",
                    status="awaiting_approval",
                    pr_number=10,
                )
                session.add(run)
            await session.commit()
            run_id = run.id

        with patch(
            "sova.runs.lifecycle.start_agent",
            new_callable=AsyncMock,
            return_value={"status": "started", "pid": 999, "run_id": run_id + 1},
        ) as mock_start:
            result = await resume_from_approval(run_id)

        assert result["run_id"] == run_id + 1
        assert result["resumed_from"] == run_id
        assert result["issue"] == "50"
        assert result["role"] == "developer"
        mock_start.assert_awaited_once()
        call_kwargs = mock_start.call_args
        assert call_kwargs.kwargs["resume_run_id"] == run_id
        assert call_kwargs.kwargs["pr_number"] == 10
        assert call_kwargs.kwargs["force"] is True

    async def test_resume_not_found(self) -> None:
        """Resuming a non-existent run returns not_found error."""
        from sova.runs.approval import resume_from_approval

        result = await resume_from_approval(999999)
        assert result["error"] == "not_found"

    async def test_resume_wrong_status(self) -> None:
        """Resuming a run with wrong status returns conflict error."""
        from sova.runs.approval import resume_from_approval

        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(
                    issue_number="51",
                    role="developer",
                    status="done",
                )
                session.add(run)
            await session.commit()
            run_id = run.id

        result = await resume_from_approval(run_id)
        assert result["error"] == "conflict"
        assert "done" in result["detail"]

    async def test_resume_clears_handoff(self) -> None:
        """Successful resume clears the handoff file for the issue."""
        from unittest.mock import AsyncMock, patch

        from sova.runs.approval import resume_from_approval

        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(
                    issue_number="52",
                    role="developer",
                    status="awaiting_approval",
                )
                session.add(run)
            await session.commit()
            run_id = run.id

        with (
            patch(
                "sova.runs.lifecycle.start_agent",
                new_callable=AsyncMock,
                return_value={"status": "started", "pid": 111, "run_id": run_id + 1},
            ),
            patch(
                "sova.runs.handoff_store.clear_handoff",
            ) as mock_clear,
        ):
            result = await resume_from_approval(run_id)

        assert "error" not in result
        mock_clear.assert_called_once_with(project_dir=None, issue="52")

    async def test_resume_endpoint_404(self) -> None:
        """The router endpoint returns 404 for missing run."""

        app = create_app()
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post("/api/agents/999999/resume-from-approval", headers=_csrf_request_headers(client))
        assert resp.status_code == 404

    async def test_resume_endpoint_409(self) -> None:
        """The router endpoint returns 409 for wrong status."""

        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(
                    issue_number="53",
                    role="developer",
                    status="done",
                )
                session.add(run)
            await session.commit()
            run_id = run.id

        app = create_app()
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                f"/api/agents/{run_id}/resume-from-approval", headers=_csrf_request_headers(client)
            )
        assert resp.status_code == 409

    async def test_resume_spawn_failure_reverts_status(self) -> None:
        """When start_agent fails, the TaskRun status reverts to awaiting_approval."""
        from unittest.mock import AsyncMock, patch

        from sova.runs.approval import resume_from_approval

        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(
                    issue_number="54",
                    role="developer",
                    status="awaiting_approval",
                    pr_number=11,
                )
                session.add(run)
            await session.commit()
            run_id = run.id

        with patch(
            "sova.runs.lifecycle.start_agent",
            new_callable=AsyncMock,
            return_value={"error": "Maximum concurrent agents reached (1)", "running": 1},
        ):
            result = await resume_from_approval(run_id)

        assert "error" in result
        # Verify status was reverted so the approval button reappears
        async with await get_session() as session:
            async with session.begin():
                reverted = await session.get(TaskRun, run_id)
        assert reverted.status == "awaiting_approval"

    async def test_resume_spawn_failure_preserves_handoff(self) -> None:
        """When start_agent fails, the handoff file is NOT cleared."""
        from unittest.mock import AsyncMock, patch

        from sova.runs.approval import resume_from_approval

        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(
                    issue_number="55",
                    role="developer",
                    status="awaiting_approval",
                )
                session.add(run)
            await session.commit()
            run_id = run.id

        with (
            patch(
                "sova.runs.lifecycle.start_agent",
                new_callable=AsyncMock,
                return_value={"error": "spawn failed"},
            ),
            patch(
                "sova.runs.handoff_store.clear_handoff",
            ) as mock_clear,
        ):
            result = await resume_from_approval(run_id)

        assert "error" in result
        mock_clear.assert_not_called()

    @staticmethod
    async def _paused_run(issue: str, role: str = "developer") -> int:
        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(issue_number=issue, role=role, status="awaiting_approval", pid=_DEAD_PID)
                session.add(run)
            await session.commit()
            return run.id

    @staticmethod
    async def _status(run_id: int) -> str:
        async with await get_session() as session:
            return (await session.get(TaskRun, run_id)).status

    async def test_the_resumed_run_is_done_not_swept_while_the_new_agent_starts(self) -> None:
        """A claimed run left pending with its dead pid was marked interrupted by a sweep or the start's own conflict
        check, so it showed in the Interrupted banner and `sova run --resume` refused a pending run (#1663)."""
        from unittest.mock import patch

        from sova.runs.approval import resume_from_approval

        run_id = await self._paused_run("57")
        seen: list[str] = []

        async def start(*_args: object, **_kwargs: object) -> dict:
            await _run_dead_run_sweeps()
            seen.append(await self._status(run_id))
            return {"status": "started", "run_id": run_id + 1}

        with patch("sova.runs.lifecycle.start_agent", side_effect=start):
            result = await resume_from_approval(run_id)

        assert result["run_id"] == run_id + 1
        assert seen == ["done"]
        assert await self._status(run_id) == "done"

    async def test_a_start_that_raises_brings_the_approve_button_back(self) -> None:
        from unittest.mock import patch

        from sova.runs.approval import resume_from_approval

        run_id = await self._paused_run("58")

        with patch("sova.runs.lifecycle.start_agent", side_effect=OSError("worktree setup failed")):
            result = await resume_from_approval(run_id)

        assert result["error"] == "start_failed"
        assert await self._status(run_id) == "awaiting_approval"

    async def test_a_start_that_spawned_before_raising_keeps_the_claim(self) -> None:
        """A live run of the role newer than the start's baseline is the resumed agent: no second Approve button."""
        from unittest.mock import patch

        from sova.runs.approval import resume_from_approval

        older = await self._paused_run("59")  # an earlier developer run on the issue never counts
        run_id = await self._paused_run("59")
        async with await get_session() as session, session.begin():
            await session.execute(update(TaskRun).where(TaskRun.id == older).values(status="done"))
        spawned: list[int] = []

        async def spawn_then_raise(*_args: object, **_kwargs: object) -> dict:
            async with await get_session() as session:
                async with session.begin():
                    agent = TaskRun(issue_number="59", role="developer", status="running", pid=os.getpid())
                    session.add(agent)
                await session.commit()
                spawned.append(agent.id)
            raise OSError("handoff bookkeeping failed after spawn")

        with (
            patch("sova.runs.lifecycle.start_agent", side_effect=spawn_then_raise),
            patch("sova.runs.approval._clear_handoff_for_issue") as clear,
        ):
            result = await resume_from_approval(run_id)

        assert result == {"run_id": spawned[0], "resumed_from": run_id, "issue": "59", "role": "developer"}
        assert await self._status(run_id) == "done"
        clear.assert_called_once()

    async def test_a_cancelled_resume_brings_the_approve_button_back(self) -> None:
        import asyncio
        from unittest.mock import patch

        from sova.runs.approval import resume_from_approval

        run_id = await self._paused_run("60")

        with (
            patch("sova.runs.lifecycle.start_agent", side_effect=asyncio.CancelledError()),
            pytest.raises(asyncio.CancelledError),
        ):
            await resume_from_approval(run_id)

        assert await self._status(run_id) == "awaiting_approval"

    async def test_a_cancellation_during_the_claim_commit_brings_the_approve_button_back(self) -> None:
        """The commit can apply and the cancel still escape before the caller has the claim: its own rollback runs."""
        import asyncio
        from unittest.mock import patch

        from sova.runs import approval

        run_id = await self._paused_run("64")
        real_get_session = approval.get_session
        calls = 0

        class _CancelAfterCommit:
            def __init__(self, inner) -> None:
                self._inner = inner

            async def __aenter__(self):
                return await self._inner.__aenter__()

            async def __aexit__(self, *exc: object) -> None:
                await self._inner.__aexit__(*exc)
                raise asyncio.CancelledError

        async def get_session(*args: object, **kwargs: object):
            nonlocal calls
            calls += 1
            inner = await real_get_session(*args, **kwargs)
            return _CancelAfterCommit(inner) if calls == 2 else inner  # the claim's own session

        with (
            patch.object(approval, "get_session", side_effect=get_session),
            pytest.raises(asyncio.CancelledError),
        ):
            await approval.resume_from_approval(run_id)

        assert await self._status(run_id) == "awaiting_approval"

    async def test_a_cancellation_during_the_baseline_lookup_brings_the_approve_button_back(self) -> None:
        import asyncio
        from unittest.mock import AsyncMock, patch

        from sova.runs import approval

        run_id = await self._paused_run("65")

        with (
            patch.object(approval, "_latest_run_id", new=AsyncMock(side_effect=asyncio.CancelledError)),
            patch("sova.runs.lifecycle.start_agent", new_callable=AsyncMock) as start,
            pytest.raises(asyncio.CancelledError),
        ):
            await approval.resume_from_approval(run_id)

        start.assert_not_called()
        assert await self._status(run_id) == "awaiting_approval"

    async def test_a_restore_retries_a_transient_database_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from sova.runs import approval

        monkeypatch.setattr(approval, "_RESTORE_RETRY_DELAY_SECONDS", 0)
        run_id = await self._paused_run("66")
        run_data, error = await approval._claim_awaiting_approval(run_id, "done")
        assert error is None
        real_get_session = approval.get_session
        failures = [OSError("database is locked")]

        async def flaky(*args: object, **kwargs: object):
            if failures:
                raise failures.pop()
            return await real_get_session(*args, **kwargs)

        monkeypatch.setattr(approval, "get_session", flaky)
        await approval._restore_awaiting_approval(run_id, run_data["claimed_at"], caller="test")

        assert failures == []
        assert await self._status(run_id) == "awaiting_approval"

    async def test_a_second_cancellation_during_the_resume_rollback_cannot_strand_the_run(self) -> None:
        import asyncio
        from unittest.mock import patch

        from sova.runs.approval import resume_from_approval

        run_id = await self._paused_run("62")
        started, rollback_started, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def hang(*_args: object, **_kwargs: object) -> dict:
            started.set()
            await asyncio.Event().wait()
            return {}

        async def slow_spawn_check(*_args: object, **_kwargs: object) -> None:
            rollback_started.set()
            await release.wait()

        with (
            patch("sova.runs.lifecycle.start_agent", side_effect=hang),
            patch("sova.runs.approval._spawned_run_id", side_effect=slow_spawn_check),
        ):
            task = asyncio.create_task(resume_from_approval(run_id))
            await asyncio.wait_for(started.wait(), timeout=5)
            task.cancel()
            await asyncio.wait_for(rollback_started.wait(), timeout=5)
            task.cancel()
            await asyncio.sleep(0)
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5)

        assert await self._status(run_id) == "awaiting_approval"

    async def test_a_resume_cannot_restore_a_done_another_writer_stamped(self) -> None:
        from datetime import datetime, timedelta, timezone
        from unittest.mock import patch

        from sova.runs.approval import resume_from_approval

        run_id = await self._paused_run("61")

        async def other_done_then_fail(*_args: object, **_kwargs: object) -> dict:
            async with await get_session() as session, session.begin():
                (await session.get(TaskRun, run_id)).ended_at = datetime.now(timezone.utc) + timedelta(seconds=1)
            return {"error": "spawn_failed", "detail": "Agent process died"}

        with patch("sova.runs.lifecycle.start_agent", side_effect=other_done_then_fail):
            result = await resume_from_approval(run_id)

        assert result["error"] == "spawn_failed"
        assert await self._status(run_id) == "done"

    async def test_the_claimed_done_run_is_a_source_sova_run_resume_accepts(self) -> None:
        """The agent's --resume validates the source run's status; the claim leaves it done, which it must accept."""
        from unittest.mock import patch

        from sova.cli.commands.run import _load_checkpoint
        from sova.db.models import StepExecution
        from sova.runs.approval import resume_from_approval

        run_id = await self._paused_run("62")
        async with await get_session() as session, session.begin():
            session.add(StepExecution(task_run_id=run_id, step_name="develop", status="passed"))
            session.add(StepExecution(task_run_id=run_id, step_name="approve", status="awaiting_approval"))
        checkpoints: list[dict] = []

        async def start(*_args: object, resume_run_id: int, **_kwargs: object) -> dict:
            # What the spawned `sova run --resume <id>` does first, against the run as the claim left it.
            checkpoints.append(await _load_checkpoint(resume_run_id, "62"))
            return {"status": "started", "run_id": run_id + 1}

        with patch("sova.runs.lifecycle.start_agent", side_effect=start):
            result = await resume_from_approval(run_id)

        assert result["run_id"] == run_id + 1
        assert "error" not in checkpoints[0]
        # The paused step is not a completed one, so the resumed run carries on from it.
        assert checkpoints[0]["completed_steps"] == {"develop"}

    async def test_resume_endpoint_500_when_the_start_raises(self, client: AsyncClient) -> None:
        """A raising start is no longer an unhandled error: the router still answers 500, and the run goes back."""
        from unittest.mock import AsyncMock, patch

        run_id = await self._paused_run("63")

        with patch(
            "sova.runs.lifecycle.start_agent", new_callable=AsyncMock, side_effect=OSError("worktree setup failed")
        ):
            resp = await client.post(f"/api/agents/{run_id}/resume-from-approval")

        assert resp.status_code == 500
        assert resp.json()["detail"] == "Failed to start the developer for issue #63"
        assert await self._status(run_id) == "awaiting_approval"

    async def test_resume_endpoint_500_on_spawn_error(self) -> None:
        """The router returns 500 for generic spawn errors (not 404/409)."""
        from unittest.mock import AsyncMock, patch

        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(
                    issue_number="56",
                    role="developer",
                    status="awaiting_approval",
                )
                session.add(run)
            await session.commit()
            run_id = run.id

        app = create_app()
        transport = ASGITransport(app=app)

        with patch(
            "sova.runs.lifecycle.start_agent",
            new_callable=AsyncMock,
            return_value={"error": "spawn_failed", "detail": "Agent process died"},
        ):
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                resp = await client.post(
                    f"/api/agents/{run_id}/resume-from-approval", headers=_csrf_request_headers(client)
                )

        assert resp.status_code == 500
        assert "Agent process died" in resp.json()["detail"]

    async def test_resume_idempotent_double_call(self) -> None:
        """Two concurrent resume calls: second one gets conflict due to CAS."""
        from unittest.mock import AsyncMock, patch

        from sova.runs.approval import resume_from_approval

        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(
                    issue_number="57",
                    role="developer",
                    status="awaiting_approval",
                )
                session.add(run)
            await session.commit()
            run_id = run.id

        call_count = 0

        async def mock_start(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            return {"status": "started", "pid": 999, "run_id": run_id + call_count}

        with patch(
            "sova.runs.lifecycle.start_agent",
            new_callable=AsyncMock,
            side_effect=mock_start,
        ):
            result1 = await resume_from_approval(run_id)
            result2 = await resume_from_approval(run_id)

        # First call succeeds
        assert "error" not in result1
        # Second call gets conflict (status already changed by CAS)
        assert result2["error"] == "conflict"

    async def test_resume_start_agent_error_budget_exceeded(self) -> None:
        """When start_agent returns a budget/concurrent error, resume propagates it."""
        from unittest.mock import AsyncMock, patch

        from sova.runs.approval import resume_from_approval

        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(
                    issue_number="60",
                    role="developer",
                    status="awaiting_approval",
                )
                session.add(run)
            await session.commit()
            run_id = run.id

        with patch(
            "sova.runs.lifecycle.start_agent",
            new_callable=AsyncMock,
            return_value={"error": "budget_exceeded", "detail": "Run budget exceeded"},
        ):
            result = await resume_from_approval(run_id)

        assert result["error"] == "budget_exceeded"
        # Status should be reverted
        async with await get_session() as session:
            async with session.begin():
                reverted = await session.get(TaskRun, run_id)
        assert reverted.status == "awaiting_approval"

    async def test_resume_issueless_run(self) -> None:
        """Resuming a run with no issue_number still works (skips handoff clear)."""
        from unittest.mock import AsyncMock, patch

        from sova.runs.approval import resume_from_approval

        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(
                    issue_number="",
                    role="developer",
                    status="awaiting_approval",
                )
                session.add(run)
            await session.commit()
            run_id = run.id

        with (
            patch(
                "sova.runs.lifecycle.start_agent",
                new_callable=AsyncMock,
                return_value={"status": "started", "pid": 222, "run_id": run_id + 1},
            ),
            patch(
                "sova.runs.handoff_store.clear_handoff",
            ) as mock_clear,
        ):
            result = await resume_from_approval(run_id)

        assert "error" not in result
        assert result["run_id"] == run_id + 1
        # clear_handoff should NOT be called when issue is empty
        mock_clear.assert_not_called()

    async def test_resume_clear_handoff_exception(self) -> None:
        """When clear_handoff raises, resume still succeeds (non-fatal)."""
        from unittest.mock import AsyncMock, patch

        from sova.runs.approval import resume_from_approval

        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(
                    issue_number="61",
                    role="developer",
                    status="awaiting_approval",
                )
                session.add(run)
            await session.commit()
            run_id = run.id

        with (
            patch(
                "sova.runs.lifecycle.start_agent",
                new_callable=AsyncMock,
                return_value={"status": "started", "pid": 333, "run_id": run_id + 1},
            ),
            patch(
                "sova.runs.handoff_store.clear_handoff",
                side_effect=OSError("disk full"),
            ),
        ):
            result = await resume_from_approval(run_id)

        # Should succeed despite clear_handoff failure
        assert "error" not in result
        assert result["run_id"] == run_id + 1


class TestApproveResearcherSpec:
    """Approving a researcher's paused run approves the spec it paused on and starts the developer.

    Resuming the run instead re-ran SpecStep, which asked the model for a new spec, overwrote the one the person
    approved and paused again, often on a question the approved spec never had (#1426, #1064 on 2026-12-04).
    """

    _SPEC = "# Spec: Widen the model column\n\n**Status**: draft\n**Complexity**: moderate\n\n## Solution\n\nDo it.\n"

    @pytest.fixture
    def spec_file(self, tmp_path: Path):
        from unittest.mock import patch

        specs = tmp_path / ".claude" / "specs"
        specs.mkdir(parents=True)
        path = specs / "70-widen-the-model-column.md"
        path.write_text(self._SPEC, encoding="utf-8")
        # The one project dir an approval resolves and passes to every spec, tracker and config call.
        with patch("sova.runs.approval._approval_project_dir", return_value=tmp_path):
            yield path

    @staticmethod
    async def _paused_researcher_run(issue: str = "70", *, pid: int | None = None) -> int:
        async with await get_session() as session:
            async with session.begin():
                run = TaskRun(issue_number=issue, role="researcher", status="awaiting_approval", pid=pid)
                session.add(run)
            await session.commit()
            return run.id

    @staticmethod
    async def _status(run_id: int) -> str:
        async with await get_session() as session:
            return (await session.get(TaskRun, run_id)).status

    @staticmethod
    def _approve(
        run_id: int,
        *,
        start_result: dict | None = None,
        start_error: Exception | Callable[..., Any] | None = None,
        tracker_error: Exception | None = None,
        prior_state: str = "triaged",
    ):
        from contextlib import ExitStack
        from unittest.mock import AsyncMock, MagicMock, patch

        from sova.adapters.base import TaskState
        from sova.runs.approval import resume_from_approval

        tracker = MagicMock()
        tracker.get_state = AsyncMock(return_value=TaskState(prior_state))
        tracker.transition_state = AsyncMock(side_effect=tracker_error)
        # An exception raises; a coroutine function runs in place of the start (a spawn that then raises).
        start = AsyncMock(return_value=start_result or {}, side_effect=start_error)

        async def run() -> dict:
            with ExitStack() as stack:
                stack.enter_context(patch("sova.runs.approval.load_config", return_value=MagicMock()))
                stack.enter_context(patch("sova.adapters.create_adapter", return_value=tracker))
                stack.enter_context(patch("sova.runs.lifecycle.start_agent", start))
                stack.enter_context(patch("sova.core.steps.spec.invoke", side_effect=AssertionError("spec rewritten")))
                return await resume_from_approval(run_id)

        return run, start, tracker

    async def test_approval_keeps_the_spec_and_starts_the_developer(self, spec_file: Path) -> None:
        from sova.adapters.base import TaskState

        run_id = await self._paused_researcher_run()
        run, start, tracker = self._approve(run_id, start_result={"status": "started", "run_id": run_id + 1})

        result = await run()

        assert result == {"run_id": run_id + 1, "resumed_from": run_id, "issue": "70", "role": "developer"}
        assert spec_file.read_text(encoding="utf-8") == self._SPEC.replace("draft", "approved")
        tracker.transition_state.assert_awaited_once_with("70", TaskState.RESEARCHED)
        assert start.call_args.args == ("70",)
        assert start.call_args.kwargs == {"role": "developer", "autonomous": False, "_skip_handoff_clear": True}
        assert await self._status(run_id) == "done"

    async def test_a_developer_that_cannot_start_puts_the_spec_and_run_back(self, spec_file: Path) -> None:
        run_id = await self._paused_researcher_run()
        run, _, _ = self._approve(run_id, start_result={"error": "Maximum concurrent agents reached (1)"})

        result = await run()

        assert result == {"error": "start_failed", "detail": "Maximum concurrent agents reached (1)"}
        assert spec_file.read_text(encoding="utf-8") == self._SPEC
        assert await self._status(run_id) == "awaiting_approval"

    async def test_a_tracker_failure_starts_nothing_and_puts_the_spec_and_run_back(self, spec_file: Path) -> None:
        from sova.adapters.base import AdapterError

        run_id = await self._paused_researcher_run()
        run, start, _ = self._approve(run_id, start_result={}, tracker_error=AdapterError("gh down"))

        result = await run()

        assert result["error"] == "tracker"
        start.assert_not_awaited()
        assert spec_file.read_text(encoding="utf-8") == self._SPEC
        assert await self._status(run_id) == "awaiting_approval"

    async def test_a_statusless_spec_reads_as_a_draft_and_is_approved(self, spec_file: Path) -> None:
        """parse_spec() shows a statusless spec as a draft, so approving it must work, not fail on every retry."""
        spec_file.write_text("# Spec: x\n\n**Complexity**: moderate\n\n## Solution\n\nDo it.\n", encoding="utf-8")
        run_id = await self._paused_researcher_run()
        run, start, _ = self._approve(run_id, start_result={"status": "started", "run_id": run_id + 1})

        result = await run()

        assert result["role"] == "developer"
        start.assert_awaited_once()
        assert spec_file.read_text(encoding="utf-8").startswith("# Spec: x\n\n**Status**: approved\n")
        assert await self._status(run_id) == "done"

    async def test_a_failed_tracker_move_of_an_unlisted_kind_still_puts_everything_back(self, spec_file: Path) -> None:
        """Not only AdapterError: a KeyError or an adapter's own HTTP error must not strand the run as PENDING."""
        run_id = await self._paused_researcher_run()
        run, start, _ = self._approve(run_id, start_result={}, tracker_error=KeyError("labels"))

        result = await run()

        assert result["error"] == "tracker"
        start.assert_not_awaited()
        assert spec_file.read_text(encoding="utf-8") == self._SPEC
        assert await self._status(run_id) == "awaiting_approval"

    async def test_a_spec_read_that_raises_puts_the_run_back(self, spec_file: Path) -> None:
        from unittest.mock import patch

        run_id = await self._paused_researcher_run()
        run, start, _ = self._approve(run_id, start_result={})

        with patch("sova.core.spec_utils.read_spec", side_effect=LookupError("boom")):
            result = await run()

        assert result["error"] == "spec"
        start.assert_not_awaited()
        assert spec_file.read_text(encoding="utf-8") == self._SPEC
        assert await self._status(run_id) == "awaiting_approval"

    async def test_a_failed_start_moves_the_issue_back_to_its_earlier_tracker_state(self, spec_file: Path) -> None:
        from sova.adapters.base import TaskState

        run_id = await self._paused_researcher_run()
        run, _, tracker = self._approve(run_id, start_result={"error": "Maximum concurrent agents reached (1)"})

        await run()

        assert [c.args for c in tracker.transition_state.await_args_list] == [
            ("70", TaskState.RESEARCHED),
            ("70", TaskState.TRIAGED),
        ]

    async def test_an_issue_already_researched_is_left_researched_when_the_start_fails(self, spec_file: Path) -> None:
        run_id = await self._paused_researcher_run()
        run, _, tracker = self._approve(
            run_id, start_result={"error": "Maximum concurrent agents reached (1)"}, prior_state="researched"
        )

        await run()

        tracker.transition_state.assert_awaited_once()

    async def test_an_already_approved_spec_is_accepted_and_left_approved_when_the_start_fails(
        self, spec_file: Path
    ) -> None:
        """A retry after a failed rollback (or the spec page's Approve) must not strand the run awaiting approval."""
        approved = self._SPEC.replace("draft", "approved")
        spec_file.write_text(approved, encoding="utf-8")
        run_id = await self._paused_researcher_run()
        run, start, _ = self._approve(run_id, start_result={"error": "Maximum concurrent agents reached (1)"})

        result = await run()

        assert result["error"] == "start_failed"
        start.assert_awaited_once()
        assert spec_file.read_text(encoding="utf-8") == approved
        assert await self._status(run_id) == "awaiting_approval"

    async def test_an_already_approved_spec_starts_the_developer(self, spec_file: Path) -> None:
        spec_file.write_text(self._SPEC.replace("draft", "approved"), encoding="utf-8")
        run_id = await self._paused_researcher_run()
        run, _, _ = self._approve(run_id, start_result={"status": "started", "run_id": run_id + 1})

        result = await run()

        assert result["role"] == "developer"
        assert await self._status(run_id) == "done"

    async def test_a_start_that_raises_before_spawning_puts_the_spec_and_run_back(self, spec_file: Path) -> None:
        run_id = await self._paused_researcher_run()
        run, _, _ = self._approve(run_id, start_error=OSError("worktree setup failed"))

        result = await run()

        assert result["error"] == "start_failed"
        assert spec_file.read_text(encoding="utf-8") == self._SPEC
        assert await self._status(run_id) == "awaiting_approval"

    async def test_a_start_that_raises_after_spawning_keeps_the_spec_and_the_finished_run(
        self, spec_file: Path
    ) -> None:
        spawned: list[int] = []

        async def spawn_then_raise(*_args: object, **_kwargs: object) -> dict:
            async with await get_session() as session:
                async with session.begin():
                    developer = TaskRun(issue_number="70", role="developer", status="running", pid=os.getpid())
                    session.add(developer)
                await session.commit()
                spawned.append(developer.id)
            raise RuntimeError("bookkeeping failed after spawn")

        run_id = await self._paused_researcher_run()
        run, _, _ = self._approve(run_id, start_error=spawn_then_raise)

        result = await run()

        assert result == {"run_id": spawned[0], "resumed_from": run_id, "issue": "70", "role": "developer"}
        assert spec_file.read_text(encoding="utf-8") == self._SPEC.replace("draft", "approved")
        assert await self._status(run_id) == "done"

    async def test_a_developer_run_that_predates_the_approval_is_not_taken_for_its_start(self, spec_file: Path) -> None:
        """An orphaned ``running`` row from a crashed process must not make a failed start look like a success."""
        async with await get_session() as session:
            async with session.begin():
                session.add(TaskRun(issue_number="70", role="developer", status="running", pid=_DEAD_PID))
            await session.commit()
        run_id = await self._paused_researcher_run()
        run, _, _ = self._approve(run_id, start_error=RuntimeError("failed before spawning"))

        result = await run()

        assert result["error"] == "start_failed"
        assert spec_file.read_text(encoding="utf-8") == self._SPEC
        assert await self._status(run_id) == "awaiting_approval"

    async def test_the_run_is_already_done_while_the_spec_and_tracker_are_written(self, spec_file: Path) -> None:
        """The claim is the done write: no committed state between claim and start is a non-terminal run (#1663)."""
        run_id = await self._paused_researcher_run(pid=_DEAD_PID)
        run, start, tracker = self._approve(run_id, start_result={"status": "started", "run_id": run_id + 1})
        seen: list[str] = []

        async def record_status(*_args: object, **_kwargs: object) -> dict:
            seen.append(await self._status(run_id))
            return {"status": "started", "run_id": run_id + 1}

        tracker.transition_state.side_effect = record_status
        start.side_effect = record_status

        await run()

        assert seen == ["done", "done"]

    async def test_a_dead_run_sweep_during_the_approval_cannot_fail_it(self, spec_file: Path) -> None:
        """Both sweeps reclassify a non-terminal run with a dead pid; the researcher's pid is dead by the approval.

        On 2026-12-08 the liveness sweep marked the claimed run interrupted mid-approval, the done write then matched
        nothing, and Approve and start failed with "Failed to mark run N done before starting the developer".
        """
        run_id = await self._paused_researcher_run(pid=_DEAD_PID)
        run, start, tracker = self._approve(run_id, start_result={"status": "started", "run_id": run_id + 1})

        async def sweep(*_args: object) -> None:
            await _run_dead_run_sweeps()

        tracker.transition_state.side_effect = sweep

        result = await run()

        assert result == {"run_id": run_id + 1, "resumed_from": run_id, "issue": "70", "role": "developer"}
        start.assert_awaited_once()
        assert await self._status(run_id) == "done"

    async def test_a_failed_start_after_a_sweep_still_brings_the_approve_button_back(self, spec_file: Path) -> None:
        run_id = await self._paused_researcher_run(pid=_DEAD_PID)
        run, _, tracker = self._approve(run_id, start_result={"error": "Maximum concurrent agents reached (1)"})

        async def sweep(*_args: object) -> None:
            await _run_dead_run_sweeps()

        tracker.transition_state.side_effect = sweep

        result = await run()

        assert result["error"] == "start_failed"
        assert spec_file.read_text(encoding="utf-8") == self._SPEC
        assert await self._status(run_id) == "awaiting_approval"

    async def test_a_run_moved_by_someone_else_is_left_alone_and_logged(self, spec_file: Path) -> None:
        """The restore only moves the run back from done: a status another writer set is kept and reported."""
        from unittest.mock import patch

        run_id = await self._paused_researcher_run()

        async def stop_the_run(*_args: object, **_kwargs: object) -> dict:
            async with await get_session() as session, session.begin():
                (await session.get(TaskRun, run_id)).status = "stopped"
            return {"error": "Maximum concurrent agents reached (1)"}

        run, _, _ = self._approve(run_id, start_error=stop_the_run)
        with patch("sova.runs.approval.log") as log:
            result = await run()

        assert result["error"] == "start_failed"
        assert await self._status(run_id) == "stopped"
        log.error.assert_any_call(
            "approval.run_restore_failed", run_id=run_id, caller="approve_spec", found="stopped", unconfirmed=False
        )

    async def test_a_pending_row_left_by_a_start_that_raised_is_no_developer(self, spec_file: Path) -> None:
        """start_agent inserts its row pending and can raise before spawning: no pid, so nothing was started."""

        async def insert_then_raise(*_args: object, **_kwargs: object) -> dict:
            async with await get_session() as session:
                async with session.begin():
                    session.add(TaskRun(issue_number="70", role="developer", status="pending"))
                await session.commit()
            raise OSError("worktree setup failed")

        run_id = await self._paused_researcher_run()
        run, _, _ = self._approve(run_id, start_error=insert_then_raise)

        result = await run()

        assert result["error"] == "start_failed"
        assert spec_file.read_text(encoding="utf-8") == self._SPEC
        assert await self._status(run_id) == "awaiting_approval"

    async def test_a_developer_already_running_is_adopted_not_started_twice(self, spec_file: Path) -> None:
        """The spec page's Approve started a developer but had not completed this run: no second developer."""
        async with await get_session() as session:
            async with session.begin():
                developer = TaskRun(issue_number="70", role="developer", status="running", pid=os.getpid())
                session.add(developer)
            await session.commit()
            developer_id = developer.id
        run_id = await self._paused_researcher_run()
        run, start, tracker = self._approve(run_id, start_result={})

        result = await run()

        assert result == {"run_id": developer_id, "resumed_from": run_id, "issue": "70", "role": "developer"}
        start.assert_not_awaited()
        tracker.transition_state.assert_not_awaited()
        assert spec_file.read_text(encoding="utf-8") == self._SPEC
        assert await self._status(run_id) == "done"

    async def test_the_spec_pages_approval_landing_during_a_failed_start_is_kept(self, spec_file: Path) -> None:
        """The spec page's Approve finished the run and started a developer while this approval's start failed.

        Its done is not this claim's (another ended_at) and a developer is running: no Approve button comes back,
        the spec stays approved and the running developer is returned.
        """
        from datetime import datetime, timedelta, timezone

        run_id = await self._paused_researcher_run()
        developer_ids: list[int] = []

        async def spec_page_approves_then_start_fails(*_args: object, **_kwargs: object) -> dict:
            async with await get_session() as session:
                async with session.begin():
                    (await session.get(TaskRun, run_id)).ended_at = datetime.now(timezone.utc) + timedelta(seconds=1)
                    developer = TaskRun(issue_number="70", role="developer", status="running", pid=os.getpid())
                    session.add(developer)
                await session.commit()
                developer_ids.append(developer.id)
            return {"error": "Issue #70 already has a running developer"}

        run, _, _ = self._approve(run_id, start_error=spec_page_approves_then_start_fails)

        result = await run()

        assert result == {"run_id": developer_ids[0], "resumed_from": run_id, "issue": "70", "role": "developer"}
        assert spec_file.read_text(encoding="utf-8") == self._SPEC.replace("draft", "approved")
        assert await self._status(run_id) == "done"

    async def test_a_done_another_writer_stamped_is_not_restored(self, spec_file: Path) -> None:
        """A done with an ended_at this claim did not stamp is someone else's: the rollback leaves it and logs it."""
        from datetime import datetime, timedelta, timezone
        from unittest.mock import patch

        run_id = await self._paused_researcher_run()

        async def other_done_then_fail(*_args: object, **_kwargs: object) -> dict:
            async with await get_session() as session, session.begin():
                (await session.get(TaskRun, run_id)).ended_at = datetime.now(timezone.utc) + timedelta(seconds=1)
            return {"error": "Maximum concurrent agents reached (1)"}

        run, _, _ = self._approve(run_id, start_error=other_done_then_fail)
        with patch("sova.runs.approval.log") as log:
            result = await run()

        assert result["error"] == "start_failed"
        assert await self._status(run_id) == "done"
        log.error.assert_any_call(
            "approval.run_restore_failed", run_id=run_id, caller="approve_spec", found="done", unconfirmed=False
        )

    async def test_a_cancelled_approval_puts_the_spec_and_run_back(self, spec_file: Path) -> None:
        """A cancelled request must not strand the run finished, with no developer and no Approve button."""
        import asyncio

        run_id = await self._paused_researcher_run()
        run, _, _ = self._approve(run_id, start_error=asyncio.CancelledError())

        with pytest.raises(asyncio.CancelledError):
            await run()

        assert spec_file.read_text(encoding="utf-8") == self._SPEC
        assert await self._status(run_id) == "awaiting_approval"

    @pytest.mark.parametrize("failing", ["_approval_project_dir", "_spec_exists"])
    async def test_a_lookup_that_raises_after_the_claim_brings_the_button_back(
        self, spec_file: Path, failing: str
    ) -> None:
        """The run is already claimed done: an exception resolving the project or the spec must put it back."""
        from unittest.mock import patch

        run_id = await self._paused_researcher_run()
        run, start, _ = self._approve(run_id, start_result={})

        with patch(f"sova.runs.approval.{failing}", side_effect=OSError("disk gone")):
            result = await run()

        assert result["error"] == "start_failed"
        start.assert_not_awaited()
        assert spec_file.read_text(encoding="utf-8") == self._SPEC
        assert await self._status(run_id) == "awaiting_approval"

    async def test_an_unexpected_exception_mid_approval_puts_the_spec_and_run_back(self, spec_file: Path) -> None:
        from unittest.mock import patch

        run_id = await self._paused_researcher_run()
        run, _, _ = self._approve(run_id, start_result={})

        with patch("sova.runs.approval._start_developer_after_approval", side_effect=RuntimeError("bug")):
            result = await run()

        assert result["error"] == "start_failed"
        assert spec_file.read_text(encoding="utf-8") == self._SPEC
        assert await self._status(run_id) == "awaiting_approval"

    async def test_a_second_cancellation_during_the_rollback_cannot_strand_the_run(self, spec_file: Path) -> None:
        """A real task cancelled mid-start, then again while its rollback runs: the rollback still finishes."""
        import asyncio

        from sova.adapters.base import TaskState

        run_id = await self._paused_researcher_run()
        started, rollback_started, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def hang(*_args: object, **_kwargs: object) -> dict:
            started.set()
            await asyncio.Event().wait()
            return {}

        run, _, tracker = self._approve(run_id, start_error=hang)

        async def transition(_issue: str, state: TaskState) -> None:
            if state != TaskState.RESEARCHED:  # the rollback's move back to the earlier state
                rollback_started.set()
                await release.wait()

        tracker.transition_state.side_effect = transition
        task = asyncio.create_task(run())
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        await asyncio.wait_for(rollback_started.wait(), timeout=5)
        task.cancel()
        await asyncio.sleep(0)
        release.set()

        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=5)

        assert spec_file.read_text(encoding="utf-8") == self._SPEC
        assert await self._status(run_id) == "awaiting_approval"

    async def test_an_undo_runs_once_when_a_cancellation_follows_an_inner_undo(self, spec_file: Path) -> None:
        """The start's own undo ran; the outer cancellation handler must not repeat it (a second unapprove errs)."""
        import asyncio
        from unittest.mock import patch

        from sova.core import spec_utils
        from sova.runs import approval

        run_id = await self._paused_researcher_run()
        run, _, tracker = self._approve(run_id, start_result={"error": "spawn failed"})
        real_restore = approval._restore_awaiting_approval

        async def restore_then_cancelled(*args: object, **kwargs: object) -> None:
            await real_restore(*args, **kwargs)
            raise asyncio.CancelledError

        with (
            patch.object(approval, "_restore_awaiting_approval", side_effect=restore_then_cancelled),
            patch.object(spec_utils, "unapprove_spec", wraps=spec_utils.unapprove_spec) as unapprove,
            pytest.raises(asyncio.CancelledError),
        ):
            await run()

        unapprove.assert_called_once()
        assert tracker.transition_state.await_count == 2  # the move, and one move back
        assert spec_file.read_text(encoding="utf-8") == self._SPEC
        assert await self._status(run_id) == "awaiting_approval"

    async def test_a_cancellation_during_the_tracker_move_puts_the_tracker_state_back(self, spec_file: Path) -> None:
        """The adapter writes the state label before it moves the board item, so an interrupted move may have landed."""
        import asyncio

        from sova.adapters.base import TaskState

        run_id = await self._paused_researcher_run()
        run, _, tracker = self._approve(run_id, start_result={"status": "started", "run_id": run_id + 1})

        async def transition(_issue: str, state: TaskState) -> None:
            if state == TaskState.RESEARCHED:
                raise asyncio.CancelledError

        tracker.transition_state.side_effect = transition

        with pytest.raises(asyncio.CancelledError):
            await run()

        assert [call.args[1] for call in tracker.transition_state.await_args_list] == [
            TaskState.RESEARCHED,
            TaskState.TRIAGED,
        ]
        assert spec_file.read_text(encoding="utf-8") == self._SPEC
        assert await self._status(run_id) == "awaiting_approval"

    async def test_a_spec_write_still_running_when_the_approval_is_cancelled_is_put_back(self, spec_file: Path) -> None:
        """The worker thread outlives the cancelled await: the rollback waits for its write, then reads the spec."""
        import asyncio
        import threading
        from unittest.mock import patch

        from sova.core import spec_utils

        run_id = await self._paused_researcher_run()
        run, _, _ = self._approve(run_id, start_result={"status": "started", "run_id": run_id + 1})
        entered, release = threading.Event(), threading.Event()
        real_approve = spec_utils.approve_spec

        def slow_approve(*args: object, **kwargs: object) -> dict:
            entered.set()
            release.wait(timeout=5)
            return real_approve(*args, **kwargs)

        with patch.object(spec_utils, "approve_spec", slow_approve):
            task = asyncio.create_task(run())
            while not entered.is_set():
                await asyncio.sleep(0.01)
            task.cancel()
            asyncio.get_running_loop().call_later(0.2, release.set)
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5)

        assert spec_file.read_text(encoding="utf-8") == self._SPEC
        assert await self._status(run_id) == "awaiting_approval"

    async def test_the_spec_pages_approval_marks_the_run_approved_too(self, spec_file: Path) -> None:
        from sova.db.models import APPROVAL_CLAIMED_KEY
        from sova.runs.approval import complete_awaiting_approval_by_issue

        run_id = await self._paused_researcher_run()

        assert await complete_awaiting_approval_by_issue("70", "done") == run_id

        async with await get_session() as session:
            run = await session.get(TaskRun, run_id)
            assert run.status == "done"
            assert run.assessment_json == {APPROVAL_CLAIMED_KEY: True}

    async def test_the_claim_marks_the_run_approved_so_its_exit_summary_stays_silent(self, spec_file: Path) -> None:
        """A paused process exiting after the approval finds the marker and sends no extra finish notice (#1663)."""
        from sova.db.models import APPROVAL_CLAIMED_KEY

        run_id = await self._paused_researcher_run()
        run, _, _ = self._approve(run_id, start_result={"status": "started", "run_id": run_id + 1})

        await run()

        async with await get_session() as session:
            assert (await session.get(TaskRun, run_id)).assessment_json == {APPROVAL_CLAIMED_KEY: True}

    async def test_a_missing_spec_resumes_the_run_so_a_spec_gets_written(self, spec_file: Path) -> None:
        """No spec to approve: approving can never succeed, so resume (SpecStep writes one) instead of a dead button."""
        spec_file.unlink()
        run_id = await self._paused_researcher_run()
        run, start, tracker = self._approve(run_id, start_result={"status": "started", "run_id": run_id + 1})

        result = await run()

        assert result["run_id"] == run_id + 1
        assert start.call_args.kwargs["resume_run_id"] == run_id
        tracker.transition_state.assert_not_awaited()

    async def test_an_issue_past_researched_is_not_moved_back(self, spec_file: Path) -> None:
        run_id = await self._paused_researcher_run()
        run, start, tracker = self._approve(
            run_id, start_result={"status": "started", "run_id": run_id + 1}, prior_state="in_progress"
        )

        result = await run()

        assert result["role"] == "developer"
        tracker.transition_state.assert_not_awaited()
        start.assert_awaited_once()

    async def test_an_unreadable_tracker_state_aborts_before_anything_moves(self, spec_file: Path) -> None:
        run_id = await self._paused_researcher_run()
        run, start, tracker = self._approve(run_id, start_result={})
        tracker.get_state.side_effect = RuntimeError("tracker down")

        result = await run()

        assert result["error"] == "tracker"
        tracker.transition_state.assert_not_awaited()
        start.assert_not_awaited()
        assert spec_file.read_text(encoding="utf-8") == self._SPEC
        assert await self._status(run_id) == "awaiting_approval"

    async def test_an_approve_that_raises_before_writing_does_not_unapprove_a_draft(self, spec_file: Path) -> None:
        from unittest.mock import patch

        run_id = await self._paused_researcher_run()
        run, _, _ = self._approve(run_id, start_result={})

        with (
            patch("sova.core.spec_utils.approve_spec", side_effect=RuntimeError("boom")),
            patch("sova.core.spec_utils.unapprove_spec") as unapprove,
        ):
            result = await run()

        assert result["error"] == "spec"
        unapprove.assert_not_called()
        assert await self._status(run_id) == "awaiting_approval"

    async def test_every_error_carries_a_code_and_a_detail(self, spec_file: Path) -> None:
        run_id = await self._paused_researcher_run()
        run, _, _ = self._approve(run_id, start_result={"error": "Maximum concurrent agents reached (1)"})

        result = await run()

        assert set(result) == {"error", "detail"}


class TestSpecStatusMove:
    def test_a_fenced_status_example_in_the_body_is_never_matched(self, tmp_path: Path) -> None:
        """The quoted example is neither read nor rewritten: the spec reads as a draft and gains its own line."""
        from sova.core.spec_utils import approve_spec

        specs = tmp_path / ".claude" / "specs"
        specs.mkdir(parents=True)
        path = specs / "9-x.md"
        text = "# Spec: x\n\n**Complexity**: simple\n\n## Notes\n\n```\n**Status**: approved\n```\n"
        path.write_text(text, encoding="utf-8")

        result = approve_spec("9", project_dir=tmp_path)

        assert result["status"] == "approved"
        assert path.read_text(encoding="utf-8") == text.replace("# Spec: x\n", "# Spec: x\n\n**Status**: approved\n", 1)

    def test_the_spec_page_reads_status_from_the_frontmatter_only(self, tmp_path: Path) -> None:
        from sova.core.spec_utils import parse_spec

        text = "# Spec: x\n\n## Notes\n\n```\n**Status**: approved\n```\n"

        assert parse_spec(text, tmp_path / "9-x.md", "9")["status"] == "draft"

    def test_unapproving_a_statusless_spec_is_refused(self, tmp_path: Path) -> None:
        from sova.core.spec_utils import unapprove_spec

        specs = tmp_path / ".claude" / "specs"
        specs.mkdir(parents=True)
        (specs / "9-x.md").write_text("# Spec: x\n\n## Notes\n", encoding="utf-8")

        assert unapprove_spec("9", project_dir=tmp_path) is False

    def test_a_second_approval_of_the_same_spec_is_refused(self, tmp_path: Path) -> None:
        from sova.core.spec_utils import approve_spec

        specs = tmp_path / ".claude" / "specs"
        specs.mkdir(parents=True)
        (specs / "9-x.md").write_text("# Spec: x\n\n**Status**: draft\n", encoding="utf-8")

        assert "error" not in approve_spec("9", project_dir=tmp_path)
        assert "already 'approved'" in approve_spec("9", project_dir=tmp_path)["error"]


class TestHandoffIssueFilter:
    async def test_handoff_filter_by_issue(self, client: AsyncClient) -> None:
        from unittest.mock import patch

        handoffs = [
            {
                "source": "planner",
                "status": "awaiting_action",
                "issue": "planner",
                "summary": "Proposed 3 tasks",
                "details": {"planned_tasks": []},
                "next_actions": [],
            },
            {
                "source": "developer",
                "status": "awaiting_action",
                "issue": "42",
                "summary": "PR ready",
                "next_actions": [],
            },
        ]

        with patch("sova.runs.handoff_store.get_all_handoffs", return_value=handoffs):
            resp = await client.get("/api/handoff?issue=planner")

        assert resp.status_code == 200
        data = resp.json()
        assert data["has_handoff"] is True
        assert len(data["handoffs"]) == 1
        assert data["handoff"]["issue"] == "planner"

    async def test_handoff_filter_no_match(self, client: AsyncClient) -> None:
        from unittest.mock import patch

        handoffs = [
            {
                "source": "developer",
                "status": "awaiting_action",
                "issue": "42",
                "summary": "PR ready",
                "next_actions": [],
            },
        ]

        with patch("sova.runs.handoff_store.get_all_handoffs", return_value=handoffs):
            resp = await client.get("/api/handoff?issue=planner")

        assert resp.status_code == 200
        data = resp.json()
        assert data["has_handoff"] is False
        assert data["handoffs"] == []
