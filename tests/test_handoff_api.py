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


# ---------------------------------------------------------------------------
# Per-issue handoff file I/O
# ---------------------------------------------------------------------------


class TestPerIssueHandoffFiles:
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


class TestPerIssueHandoffService:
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


# ---------------------------------------------------------------------------
# _summarize_ci_checks
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# invalidate_synthesis_cache
# ---------------------------------------------------------------------------


class TestExecuteHandoffActionBranches:
    @pytest.fixture(autouse=True)
    def _isolate(self, tmp_path, monkeypatch):
        from sova.runs import handoff_store

        monkeypatch.setattr(handoff_store, "current_project_dir", lambda: tmp_path)
        handoff_store._handoff_caches.clear()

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

    async def test_resume_not_found(self) -> None:
        """Resuming a non-existent run returns not_found error."""
        from sova.runs.approval import resume_from_approval

        result = await resume_from_approval(999999)
        assert result["error"] == "not_found"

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
