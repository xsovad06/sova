"""Work API route and the work, queue and spec-status services behind it.

Split from tests/test_dashboard.py; see docs/testing-guidelines.md, "Test File Layout".
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from sova.db.models import StepExecution, TaskRun
from sova.db.session import get_session
from tests.conftest import DASHBOARD_DIR

# Uses the shared per-worker in-memory DB, emptied before each test
# (see ``tests/conftest.py:reset_db_rows``). A test here that leaves a
# background task touching the DB when its event loop closes (the real
# ``start_agent()`` calls in ``TestDuplicateAgentPrevention``) can invalidate the
# shared connection; the next test's sweep recreates the schema.
pytestmark = pytest.mark.usefixtures("reset_db_rows")


# ---------------------------------------------------------------------------
# Recovery: merge-role runs check PR merged
# ---------------------------------------------------------------------------


class TestQueueServicePrLookup:
    async def test_pr_number_from_latest_run(self) -> None:
        """When latest run has pr_number, it should be used directly."""
        from sova.dashboard.services.queue_service import _get_last_runs_by_issue

        session = await get_session()
        async with session.begin():
            session.add(TaskRun(issue_number="113", role="developer", status="done", pr_number=130))

        result = await _get_last_runs_by_issue(None)
        assert result["113"]["pr_number"] == 130

    async def test_unreadable_run_history_is_none_not_empty(self) -> None:
        """No runs and could-not-read differ: the board marks an in-review issue with no run as having no PR."""
        from sova.dashboard.services.queue_service import _get_last_runs_by_issue

        with patch("sova.dashboard.services.queue_service.get_session", side_effect=OSError("db gone")):
            assert await _get_last_runs_by_issue(None) is None


class TestQueuePage:
    _ITEMS = [
        {"issue": "1", "created_at": "2026-12-01T00:00:00Z"},
        {"issue": "2", "created_at": ""},
        {"issue": "3", "created_at": "2026-12-05T10:00:00+00:00"},
        {"issue": "4", "created_at": "2026-11-01T00:00:00Z"},
    ]

    def test_page_queue_since_leaves_out_an_unreadable_creation_time(self) -> None:
        from sova.dashboard.services.queue_service import page_queue

        items = [{"issue": "5", "created_at": "not a date"}, {"issue": "6", "created_at": "2026-12-02T00:00:00Z"}]
        page = page_queue(items, limit=10, since=datetime(2026, 12, 1, tzinfo=timezone.utc))
        assert [item["issue"] for item in page["queue"]] == ["6"]

    async def test_route_pages_the_built_queue(self, client: AsyncClient) -> None:
        with patch("sova.dashboard.routers.queue.get_priority_queue", new_callable=AsyncMock, return_value=self._ITEMS):
            paged = await client.get("/api/queue?limit=1&since=2026-11-15T00:00:00Z")
            too_big = await client.get("/api/queue?limit=501")
        assert paged.json() == {"queue": [self._ITEMS[0]], "truncated": True}
        assert too_big.status_code == 422


def test_the_queue_page_asks_for_exactly_the_server_ceiling() -> None:
    """The Queue page requests ``LIST_LIMIT_MAX`` rows: a lowered ceiling would turn its request into a 422."""
    import re

    from sova.db.limits import LIST_LIMIT_MAX

    source = (DASHBOARD_DIR / "static" / "js" / "pages" / "queue" / "queue.js").read_text(encoding="utf-8")
    limits = re.findall(r"/queue\?limit=(\d+)", source)
    assert limits, "the Queue page no longer requests a limit: update this test"
    assert {int(limit) for limit in limits} == {LIST_LIMIT_MAX}


class TestQueueServiceEnrichment:
    """Tests for NEEDS_SPEC inclusion and recommended actions in queue_service."""

    def test_needs_spec_in_actionable_states(self) -> None:
        from sova.adapters.base import TaskState
        from sova.dashboard.services.queue_service import _ACTIONABLE_STATES

        assert TaskState.NEEDS_SPEC in _ACTIONABLE_STATES

    def test_needs_spec_has_state_priority(self) -> None:
        from sova.adapters.base import TaskState
        from sova.dashboard.services.queue_service import _STATE_PRIORITY

        assert TaskState.NEEDS_SPEC in _STATE_PRIORITY
        assert _STATE_PRIORITY[TaskState.NEEDS_SPEC] > _STATE_PRIORITY[TaskState.BACKLOG]

    def test_needs_spec_recommended_action(self) -> None:
        from sova.adapters.base import TaskState
        from sova.dashboard.services.queue_service import _RECOMMENDED_ACTION, VALID_STATES_FOR_ACTION

        # The researcher only accepts TRIAGED, so a parked NEEDS_SPEC issue exits through harden.
        assert _RECOMMENDED_ACTION[TaskState.NEEDS_SPEC] == "harden"
        assert TaskState.NEEDS_SPEC in VALID_STATES_FOR_ACTION["harden"]

    def test_researched_default_action_is_review_spec(self) -> None:
        from sova.adapters.base import TaskState
        from sova.dashboard.services.queue_service import _RECOMMENDED_ACTION

        assert _RECOMMENDED_ACTION[TaskState.RESEARCHED] == "review_spec"


class TestEnrichSpecStatus:
    """Tests for _enrich_spec_status spec-aware action resolution."""

    @pytest.mark.parametrize(
        ("spec", "expected_status", "expected_action"),
        [
            pytest.param(None, "missing", "develop", id="missing-spec-gets-develop"),
            pytest.param({"status": "approved"}, "approved", "develop", id="approved-spec-gets-develop"),
            pytest.param({"status": "draft"}, "draft", "review_spec", id="draft-spec-gets-review-spec"),
            pytest.param({"status": "rejected"}, "rejected", "review_spec", id="rejected-spec-gets-review-spec"),
            pytest.param({"complexity": "medium"}, "draft", "review_spec", id="no-status-field-defaults-to-draft"),
        ],
    )
    async def test_researched_spec_action(
        self, tmp_path: Path, spec: dict[str, str] | None, expected_status: str, expected_action: str
    ) -> None:
        from sova.dashboard.services.queue_service import _enrich_spec_status

        queue = [{"state": "researched", "issue": "10", "action": "review_spec"}]
        with patch("sova.core.spec_utils.read_spec", return_value=spec):
            await _enrich_spec_status(queue, tmp_path)
        assert queue[0]["spec_status"] == expected_status
        assert queue[0]["action"] == expected_action

    async def test_read_spec_exception_falls_back_to_missing(self, tmp_path: Path) -> None:
        from unittest.mock import patch

        from sova.dashboard.services.queue_service import _enrich_spec_status

        queue = [{"state": "researched", "issue": "14", "action": "review_spec"}]
        with patch(
            "sova.core.spec_utils.read_spec",
            side_effect=OSError("permission denied"),
        ):
            await _enrich_spec_status(queue, tmp_path)
        assert queue[0]["spec_status"] == "missing"
        assert queue[0]["action"] == "develop"


class TestWorkAPI:
    """Tests for the new work API endpoints."""

    async def test_work_active_empty(self, client: AsyncClient) -> None:
        resp = await client.get("/api/work/active")
        assert resp.status_code == 200
        data = resp.json()
        assert "tasks" in data
        assert isinstance(data["tasks"], list)

    async def test_work_summary(self, client: AsyncClient) -> None:
        resp = await client.get("/api/work/summary")
        assert resp.status_code == 200
        data = resp.json()
        assert "total" in data
        assert "done" in data
        assert "failed" in data
        assert "active" in data

    async def test_work_detail_not_found(self, client: AsyncClient) -> None:
        resp = await client.get("/api/work/999")
        assert resp.status_code == 404
        data = resp.json()
        assert "detail" in data

    async def test_work_mark_failed_not_found(self, client: AsyncClient) -> None:
        resp = await client.post("/api/work/999/mark-failed")
        assert resp.status_code == 404
        data = resp.json()
        assert "detail" in data

    async def test_work_mark_failed_stops_agent(self, client: AsyncClient, session: AsyncSession) -> None:
        """Mark-failed should call stop_agent before updating the DB."""
        from unittest.mock import AsyncMock, patch

        now = datetime.now(timezone.utc)
        run = TaskRun(issue_number="99", role="developer", status="running", started_at=now)
        session.add(run)
        await session.flush()
        run_id = run.id

        with patch("sova.runs.lifecycle.stop_agent", new_callable=AsyncMock) as mock_stop:
            mock_stop.return_value = {"status": "not_found"}
            resp = await client.post(f"/api/work/{run_id}/mark-failed")

        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "failed"
        mock_stop.assert_awaited_once_with(run_id=run_id)

    async def test_work_issue_rebase_endpoint(self, client: AsyncClient) -> None:
        """The rebase-trigger endpoint answers at once and runs attempt_auto_rebase in the background.

        The outcome is recorded on the issue's action, so the card shows it when the rebase ends.
        """
        import asyncio
        from unittest.mock import AsyncMock, patch

        from sova.dashboard.routers import work as work_router
        from sova.dashboard.services import action_registry

        action_registry.reset_actions()
        expected = {"status": "success", "pr_number": 123, "conflicts_resolved": 2}
        with patch(
            "sova.supervisor.rebase.attempt_auto_rebase", new_callable=AsyncMock, return_value=expected
        ) as mock_rebase:
            resp = await client.post("/api/work/issue/42/rebase")
            assert resp.status_code == 202
            body = resp.json()
            assert body["status"] == "started"
            await asyncio.gather(*list(work_router._rebase_tasks))

        mock_rebase.assert_awaited_once()
        assert mock_rebase.call_args.args[0] == 42
        actions = (await client.get("/api/work/actions")).json()["actions"]
        assert [(a["id"], a["issue"], a["status"], a["message"]) for a in actions] == [
            (body["action_id"], 42, "done", "Rebased")
        ]
        action_registry.reset_actions()

    async def test_active_grouped_excludes_paused_runs(self, client: AsyncClient, session: AsyncSession) -> None:
        """Paused runs are terminal and should not appear in Active."""
        now = datetime.now(timezone.utc)
        session.add(
            TaskRun(
                issue_number="99",
                role="developer",
                status="paused",
                current_step="develop",
                started_at=now - timedelta(hours=1),
            )
        )
        await session.commit()

        resp = await client.get("/api/work/active-grouped")
        data = resp.json()
        issue_numbers = [g["issue_number"] for g in data.get("issues", [])]
        assert "99" not in issue_numbers

    async def test_work_detail_researcher_variant(self, client: AsyncClient, session: AsyncSession) -> None:
        """get_work_detail detects researcher variant from step history."""
        now = datetime.now(timezone.utc)
        run = TaskRun(
            issue_number="78",
            role="researcher",
            status="running",
            current_step="research",
            total_cost_usd=Decimal("0.10"),
            started_at=now,
        )
        session.add(run)
        await session.flush()

        step = StepExecution(
            task_run_id=run.id,
            step_name="research",
            status="running",
            cost_usd=Decimal("0.05"),
            started_at=now,
        )
        session.add(step)
        await session.commit()

        resp = await client.get(f"/api/work/{run.id}")
        assert resp.status_code == 200
        data = resp.json()
        assert data["pipeline"]["pipeline_variant"] == "researcher"

    async def test_work_detail_address_review_variant(self, client: AsyncClient, session: AsyncSession) -> None:
        """get_work_detail detects address_review variant from step history."""
        now = datetime.now(timezone.utc)
        run = TaskRun(
            issue_number="79",
            role="developer",
            status="running",
            current_step="address_review",
            pr_number=42,
            total_cost_usd=Decimal("0.10"),
            started_at=now,
        )
        session.add(run)
        await session.flush()

        step = StepExecution(
            task_run_id=run.id,
            step_name="address_review",
            status="running",
            cost_usd=Decimal("0.05"),
            started_at=now,
        )
        session.add(step)
        await session.commit()

        resp = await client.get(f"/api/work/{run.id}")
        assert resp.status_code == 200
        data = resp.json()
        assert data["pipeline"]["pipeline_variant"] == "address_review"

    async def test_work_history_failed_run_has_rerun_fields(self, client: AsyncClient, session: AsyncSession) -> None:
        """Failed runs in history include issue_number, role, and pr_number for re-run."""
        now = datetime.now(timezone.utc)
        run = TaskRun(
            issue_number="90",
            role="researcher",
            status="failed",
            current_step="spec",
            pr_number=None,
            total_cost_usd=Decimal("0.50"),
            error_message="Expected .claude/specs/{issue}-*.md",
            started_at=now - timedelta(minutes=10),
            ended_at=now,
        )
        session.add(run)
        await session.commit()

        resp = await client.get("/api/work/history?status=failed")
        assert resp.status_code == 200
        data = resp.json()
        failed_task = next(t for t in data["tasks"] if t["issue_number"] == "90")
        assert failed_task["status"] == "failed"
        assert failed_task["role"] == "researcher"
        assert failed_task["error_message"] == "Expected .claude/specs/{issue}-*.md"
        assert "issue_number" in failed_task
        assert "pr_number" in failed_task


# ---------------------------------------------------------------------------
# Work Service: direct service tests
# ---------------------------------------------------------------------------


class TestWorkServiceDirect:
    """Direct tests for work_service functions, bypassing the API layer."""

    async def test_work_history_endpoint_pagination(self, client: AsyncClient) -> None:
        resp = await client.get("/api/work/history?limit=15&offset=0")
        assert resp.status_code == 200
        data = resp.json()
        assert "tasks" in data
        assert "total" in data

    async def test_get_work_summary_active_is_not_capped_by_the_list_limit(self, session: AsyncSession) -> None:
        from sova.dashboard.services.work_service import get_active_work, get_active_work_grouped, get_work_summary
        from sova.db.limits import LIST_LIMIT_DEFAULT

        now = datetime.now(timezone.utc)
        async with session.begin():
            session.add_all(
                TaskRun(issue_number=str(i), role="dev", status="developing", started_at=now)
                for i in range(LIST_LIMIT_DEFAULT + 1)
            )

        # The service default is a capped page like every list read; the grouping (like the Work board) opts out.
        assert len(await get_active_work(session)) == LIST_LIMIT_DEFAULT
        assert len(await get_active_work(session, limit=None)) == LIST_LIMIT_DEFAULT + 1
        assert len(await get_active_work_grouped(session)) == LIST_LIMIT_DEFAULT + 1
        assert (await get_work_summary(session))["active"] == LIST_LIMIT_DEFAULT + 1

    async def test_get_work_summary_active_matches_the_grouping(self, session: AsyncSession) -> None:
        """Superseded issues drop out, and the issue-less runs count once, as get_active_work_grouped() groups them."""
        from sova.dashboard.services.work_service import get_active_work_grouped, get_work_summary

        now = datetime.now(timezone.utc)
        async with session.begin():
            session.add(TaskRun(issue_number="7", role="dev", status="developing", started_at=now))
            session.add(TaskRun(issue_number="7", role="dev", status="developing", started_at=now))
            session.add(TaskRun(issue_number="8", role="dev", status="developing", started_at=now))
            session.add(TaskRun(issue_number="8", role="dev", status="done", started_at=now, ended_at=now))
            session.add(TaskRun(issue_number=None, role="command:x", status="running", started_at=now))
            session.add(TaskRun(issue_number=None, role="command:y", status="running", started_at=now))
            # A resumed run: the higher id has the older started_at and is terminal, so the issue is superseded
            # (latest by id, never by started_at).
            session.add(TaskRun(issue_number="9", role="dev", status="developing", started_at=now))
            session.add(
                TaskRun(issue_number="9", role="dev", status="done", started_at=now - timedelta(hours=2), ended_at=now)
            )

        assert (await get_work_summary(session))["active"] == len(await get_active_work_grouped(session)) == 2

    async def test_mark_run_failed(self, session: AsyncSession) -> None:
        from sova.dashboard.services.work_service import mark_run_failed

        async with session.begin():
            run = TaskRun(issue_number="1", role="dev", status="developing")
            session.add(run)
            await session.flush()
            run_id = run.id

        result = await mark_run_failed(session, run_id, "Manually stopped")
        assert result is not None
        assert result["status"] == "failed"
        assert result["error_message"] == "Manually stopped"

    async def test_mark_run_failed_rejects_terminal(self, session: AsyncSession) -> None:
        from sova.dashboard.services.work_service import mark_run_failed

        async with session.begin():
            run = TaskRun(issue_number="1", role="dev", status="done")
            session.add(run)
            await session.flush()
            run_id = run.id

        result = await mark_run_failed(session, run_id)
        assert result is not None
        assert "error" in result
        assert "already done" in result["error"]

    async def test_mark_run_failed_returns_none_for_missing(self, session: AsyncSession) -> None:
        from sova.dashboard.services.work_service import mark_run_failed

        result = await mark_run_failed(session, 999)
        assert result is None

    async def test_list_runs_status_filter(self, session: AsyncSession) -> None:
        from sova.dashboard.services.work_service import list_runs

        now = datetime.now(timezone.utc)
        async with session.begin():
            session.add(TaskRun(issue_number="1", role="dev", status="done", started_at=now))
            session.add(TaskRun(issue_number="2", role="dev", status="running", started_at=now))

        result = await list_runs(session, status="running")
        assert len(result) == 1
        assert result[0]["status"] == "running"

    async def test_get_runs_for_issue_keeps_the_newest_within_limit(self, session: AsyncSession) -> None:
        from sova.dashboard.services.work_service import get_runs_for_issue

        now = datetime.now(timezone.utc)
        async with session.begin():
            for age in (3, 1, 2):
                session.add(
                    TaskRun(issue_number="42", role=f"dev{age}", status="done", started_at=now - timedelta(hours=age))
                )

        result = await get_runs_for_issue(session, "42", limit=2)
        assert [r["role"] for r in result] == ["dev1", "dev2"]

    async def test_terminal_set_includes_interrupted(self) -> None:
        from sova.dashboard.services.work_service import _TERMINAL

        assert "interrupted" in _TERMINAL
        assert "done" in _TERMINAL
        assert "failed" in _TERMINAL
        assert "rejected" in _TERMINAL
        assert "developing" not in _TERMINAL

    async def test_get_run_steps_deduplicates(self, session: AsyncSession) -> None:
        from sova.dashboard.services.work_service import get_run_steps

        now = datetime.now(timezone.utc)
        async with session.begin():
            run = TaskRun(issue_number="11", role="developer", status="done", started_at=now, ended_at=now)
            session.add(run)
            await session.flush()
            session.add(
                StepExecution(
                    id=10,
                    task_run_id=run.id,
                    step_name="push",
                    status="failed",
                    retry_count=0,
                    started_at=now,
                )
            )
            session.add(
                StepExecution(
                    id=11,
                    task_run_id=run.id,
                    step_name="push",
                    status="done",
                    retry_count=1,
                    started_at=now,
                )
            )

        steps = await get_run_steps(session, run.id)
        assert len(steps) == 1
        assert steps[0]["step_name"] == "push"
        assert steps[0]["retry_count"] == 1

        # Non-deduplicated path returns all retry attempts
        all_steps = await get_run_steps(session, run.id, deduplicate=False)
        assert len(all_steps) == 2
        assert all_steps[0]["retry_count"] == 0
        assert all_steps[0]["status"] == "failed"
        assert all_steps[1]["retry_count"] == 1
        assert all_steps[1]["status"] == "done"


class TestAgentsPageRefreshWiring:
    """The Work page must refetch its board on agent exit, not only on a poll (#1149)."""

    def _board(self) -> str:
        return (DASHBOARD_DIR / "static" / "js" / "pages" / "work" / "board.js").read_text(encoding="utf-8")

    def _live_status(self) -> str:
        return (DASHBOARD_DIR / "static" / "js" / "pages" / "agents" / "live-status.js").read_text(encoding="utf-8")

    def test_handles_agent_finished_event(self) -> None:
        source = self._board()
        start = source.index("function _handleMessage(msg)")
        handler = source[start : source.index("return;", start)]
        assert "msg.type === 'agent_finished'" in handler
        assert "loadBoard()" in handler

    def test_agent_finished_debounces_agents_refresh_too(self) -> None:
        """A parallel batch finishing fires one agent_finished per agent; an undebounced
        loadAgents() per event costs one unthrottled request per exit (#1162 review).
        """
        source = self._live_status()
        start = source.index("msg.type === 'agent_finished'")
        handler = source[start : source.index("return;", start)]
        assert "_scheduleAgentsRefresh()" in handler
        assert "loadAgents()" not in handler

    def test_status_update_patches_in_place_and_leaves_the_reload_to_the_server(self) -> None:
        """A changed set of runs reaches the board as work_items_changed once its snapshot is rebuilt (#1534):
        reloading on the status_update itself would fetch the snapshot from before the change."""
        source = self._board()
        start = source.index("msg.type === 'status_update' && Array.isArray(msg.runs)")
        handler = source[start : source.index("_patchRunActivity();", start)]
        assert "loadBoard()" not in handler


class TestWorkItemAwaitingApprovalFallback:
    """Tests for awaiting_approval fallback in _build_task_item."""

    def test_awaiting_approval_no_handoff_synthesizes_spec_actions(self) -> None:
        """When handoff file is missing, synthesize approve/reject actions for the UI."""
        from sova.dashboard.services.work_item_service import _build_task_item
        from sova.work.state import WorkItemState

        task = {
            "issue": 258,
            "state": "in_progress",
            "title": "Spec review task",
            "url": "",
            "last_run": {"id": 572, "status": "awaiting_approval"},
        }
        item = _build_task_item(task, pr_data=None, running=None, handoff=None)
        assert item["state"] == WorkItemState.SPEC_REVIEW
        action_ids = [a["id"] for a in item["handoff_actions"]]
        assert "approve-spec" in action_ids
        assert "reject-spec" in action_ids
        approve = next(a for a in item["handoff_actions"] if a["id"] == "approve-spec")
        assert approve["args"]["issue"] == "258"

    def test_awaiting_approval_with_handoff_uses_handoff_actions(self) -> None:
        """When handoff file exists, use its actions instead of synthesized ones."""
        from sova.dashboard.services.work_item_service import _build_task_item
        from sova.work.state import WorkItemState

        task = {
            "issue": 99,
            "state": "in_progress",
            "title": "Test task",
            "url": "",
            "last_run": {"id": 1, "status": "awaiting_approval"},
        }
        handoff = {"status": "awaiting_action", "next_actions": [{"id": "approve-spec", "label": "Custom Approve"}]}
        item = _build_task_item(task, pr_data=None, running=None, handoff=handoff)
        assert item["state"] == WorkItemState.SPEC_REVIEW
        assert item["handoff_actions"][0]["label"] == "Custom Approve"


# ---------------------------------------------------------------------------
# Complexity endpoint
# ---------------------------------------------------------------------------


class TestComplexityEndpoint:
    """Tests for GET /api/agents/issue/{issue}/complexity."""

    @pytest.fixture(autouse=True)
    def _no_gh_task_fetch(self) -> Iterator[None]:
        """Answer the launch modal's tracker fetch with no issue instead of a real `gh issue view`.

        Tests that need a task patch ``sova.adapters.create_adapter`` themselves, which takes precedence.
        """
        from unittest.mock import AsyncMock, patch

        adapter = AsyncMock()
        adapter.get_task = AsyncMock(return_value=None)
        with patch("sova.adapters.create_adapter", return_value=adapter):
            yield

    async def test_complexity_from_db_assessment(self, client: AsyncClient, session: AsyncSession) -> None:
        from sova.db.models import TaskAssessmentRecord

        record = TaskAssessmentRecord(
            issue_number="99",
            suitability="suitable",
            confidence=Decimal("0.8"),
            reasoning="test",
            estimated_complexity="complex",
        )
        session.add(record)
        await session.commit()

        resp = await client.get("/api/agents/issue/99/complexity")
        assert resp.status_code == 200
        data = resp.json()
        assert data["complexity"] == "complex"
        assert data["suggested_model"] == "opus"
        # The launch modal's Model select is fed by runtime-layer discovery
        # (#1039); the per-tier option list this endpoint used to return has no
        # consumer left.
        assert "model_options" not in data

    async def test_complexity_suggestion_id_falls_back_to_alias_on_resolve_failure(self, client: AsyncClient) -> None:
        from unittest.mock import AsyncMock, patch

        mock_adapter = AsyncMock()
        mock_adapter.get_task = AsyncMock(side_effect=RuntimeError("API error"))

        with (
            patch("sova.adapters.create_adapter", return_value=mock_adapter),
            patch("sova.llm.client.resolve_alias", side_effect=ValueError("bad alias map")),
        ):
            resp = await client.get("/api/agents/issue/97/complexity")
        assert resp.status_code == 200
        assert resp.json()["suggested_model_id"] == "sonnet"

    async def test_complexity_fallback_to_adapter(self, client: AsyncClient) -> None:
        from unittest.mock import AsyncMock, patch

        from sova.adapters.base import Task

        mock_task = Task(
            id="100",
            title="Refactor the authentication module",
            body="Large refactor across multiple files",
            labels=["complex"],
        )

        mock_adapter = AsyncMock()
        mock_adapter.get_task = AsyncMock(return_value=mock_task)

        with patch("sova.adapters.create_adapter", return_value=mock_adapter):
            resp = await client.get("/api/agents/issue/100/complexity")

        assert resp.status_code == 200
        data = resp.json()
        assert data["complexity"] == "complex"
        assert data["suggested_model"] == "opus"

    async def test_complexity_survives_a_failed_assessment_lookup(self, client: AsyncClient) -> None:
        """With the issue unreadable, a database failure on the stored-assessment lookup costs the fallback, not
        the launch modal: the tier is moderate."""
        from unittest.mock import AsyncMock, patch

        from sqlalchemy.exc import OperationalError

        with patch(
            "sova.dashboard.services.llm_suggestion_service.get_session",
            new_callable=AsyncMock,
            side_effect=OperationalError("select", {}, Exception("db is locked")),
        ) as mock_get_session:
            resp = await client.get("/api/agents/issue/102/complexity")

        mock_get_session.assert_awaited_once()
        assert resp.status_code == 200
        assert resp.json()["complexity"] == "moderate"

    async def test_unreadable_issue_takes_the_spec_rating_before_the_stored_assessment(
        self, client: AsyncClient, session: AsyncSession
    ) -> None:
        from unittest.mock import patch

        from sova.db.models import TaskAssessmentRecord
        from sova.llm.complexity import ComplexityTier

        session.add(
            TaskAssessmentRecord(
                issue_number="104",
                suitability="suitable",
                confidence=Decimal("0.8"),
                reasoning="test",
                estimated_complexity="complex",
            )
        )
        await session.commit()

        with patch("sova.core.issue_tier.spec_tier", return_value=ComplexityTier.SIMPLE) as spec_tier:
            resp = await client.get("/api/agents/issue/104/complexity")

        assert spec_tier.call_args.args[0] == "104"
        assert resp.json()["complexity"] == "simple"


class TestWorkItemReasonChainPayload:
    """Every work item payload carries the resolver's rendered reason chain (#992)."""

    @staticmethod
    def _task(state: str = "in_review") -> dict:
        return {"issue": 992, "state": state, "title": "Reason chain", "url": "", "labels": []}

    @staticmethod
    def _pr(**overrides: object) -> dict:
        pr = {
            "number": 1030,
            "state": "OPEN",
            "mergeable": "MERGEABLE",
            "ci_status": "passed",
            "head_sha": "sha-head",
            "thread_total": 0,
            "thread_resolved": 0,
        }
        pr.update(overrides)
        return pr

    def _build(self, **kwargs: object) -> dict:
        from sova.dashboard.services.work_item_service import _build_task_item

        return _build_task_item(self._task(), **kwargs)  # type: ignore[arg-type]

    def test_standing_sova_revise_verdict_is_named(self) -> None:
        verdict = {"has_sova_review": True, "verdict": "revise", "review_head_sha": "sha-head"}
        item = self._build(pr_data=self._pr(), running=None, handoff=None, sova_verdict=verdict)
        assert item["state"] == "pr_sova_changes"
        assert "revise" in item["matched_reason"]
        assert item["reason_chain"][0] == "no agent is currently running"

    def test_external_changes_requested_is_named(self) -> None:
        verdict = {"has_sova_review": True, "verdict": "approve", "review_head_sha": "sha-head"}
        item = self._build(
            pr_data=self._pr(computed_state="changes_requested"),
            running=None,
            handoff=None,
            sova_verdict=verdict,
        )
        assert item["state"] == "pr_external_changes"
        assert "external reviewer" in item["matched_reason"]

    def test_unknown_thread_signal_says_unknown(self) -> None:
        verdict = {"has_sova_review": True, "verdict": "approve", "review_head_sha": "sha-head"}
        item = self._build(
            pr_data=self._pr(thread_total=None, thread_resolved=None),
            running=None,
            handoff=None,
            sova_verdict=verdict,
        )
        assert item["state"] == "pr_external_changes"
        assert "unknown" in item["matched_reason"]
