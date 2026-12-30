"""Agents, batch and planner API routes.

Split from tests/test_dashboard.py; see docs/testing-guidelines.md, "Test File Layout".
"""

from __future__ import annotations

from pathlib import Path

import pytest
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from sova.db.models import TaskRun

# Uses the shared per-worker in-memory DB, emptied before each test
# (see ``tests/conftest.py:reset_db_rows``). A test here that leaves a
# background task touching the DB when its event loop closes (the real
# ``start_agent()`` calls in ``TestDuplicateAgentPrevention``) can invalidate the
# shared connection; the next test's sweep recreates the schema.
pytestmark = pytest.mark.usefixtures("reset_db_rows")


# ---------------------------------------------------------------------------
# Control API
# ---------------------------------------------------------------------------


class TestAgentsInterruptedAPI:
    async def test_dismiss_interrupted_ignores_non_interrupted_run(
        self, client: AsyncClient, session: AsyncSession
    ) -> None:
        """Dismissing a run id that isn't actually interrupted must not mark it failed."""
        run = TaskRun(issue_number="80", role="developer", status="done")
        async with session.begin():
            session.add(run)

        resp = await client.post("/api/agents/interrupted/dismiss", json={"run_ids": [run.id]})
        assert resp.status_code == 200
        assert resp.json()["dismissed"] == 0

    async def test_dismiss_interrupted_db_error_returns_503(
        self, client: AsyncClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A swallowed DB error must not be reported as a 200 no-op success."""

        async def _fail(*a, **kw):
            return -1

        monkeypatch.setattr(
            "sova.runs.recovery.dismiss_interrupted_runs",
            _fail,
        )
        resp = await client.post("/api/agents/interrupted/dismiss", json={"run_ids": [1]})
        assert resp.status_code == 503


class TestBatchAPI:
    """Tests for the batch queue API endpoints."""

    async def test_start_batch_rejects_non_numeric_issue(self, client: AsyncClient) -> None:
        resp = await client.post(
            "/api/queue/batch",
            json={"issues": ["abc"], "action": "triage"},
        )

        assert resp.status_code == 422
        detail = resp.json()["detail"]
        assert detail[0]["loc"][-1] == "issues"

    async def test_batch_status_not_found(self, client: AsyncClient) -> None:
        resp = await client.get("/api/queue/batch/nonexistent/status")
        assert resp.status_code == 404
        data = resp.json()
        assert "detail" in data

    async def test_start_batch_invalid_action(self, client: AsyncClient) -> None:
        resp = await client.post(
            "/api/queue/batch",
            json={"issues": ["1"], "action": "invalid_action"},
        )

        assert resp.status_code == 422
        detail = resp.json()["detail"]
        assert detail[0]["loc"][-1] == "action"

    async def test_cancel_nonexistent_batch(self, client: AsyncClient) -> None:
        resp = await client.post("/api/queue/batch/nonexistent/cancel")
        assert resp.status_code == 200
        data = resp.json()
        assert data["cancelled"] is False

    async def test_active_batch_none(self, client: AsyncClient) -> None:
        resp = await client.get("/api/queue/batch/active")
        assert resp.status_code == 200
        data = resp.json()
        assert data["active"] is False

    async def test_active_batch_returns_running(self, client: AsyncClient) -> None:
        from sova.dashboard.services.batch_service import BatchJob, _active_batches
        from sova.runs import pool as agent_pool

        # Another project's batch goes in first: an endpoint that ignored the project and returned the first
        # running batch would answer with it.
        _active_batches["other"] = BatchJob(
            batch_id="other", action="triage", status="running", results=[], project_dir=Path("/elsewhere")
        )
        _active_batches["test_active"] = BatchJob(
            batch_id="test_active",
            action="triage",
            status="running",
            results=[],
            project_dir=agent_pool.get_default_project_dir(),
        )
        try:
            resp = await client.get("/api/queue/batch/active")
            assert resp.status_code == 200
            data = resp.json()
            assert data["active"] is True
            assert data["batch"]["batch_id"] == "test_active"
        finally:
            _active_batches.pop("test_active", None)
            _active_batches.pop("other", None)

    async def test_start_from_queue_rejects_empty_role(self, client: AsyncClient) -> None:
        resp = await client.post(
            "/api/queue/start/123",
            json={"role": "   "},
        )
        assert resp.status_code == 422
        detail = resp.json()["detail"]
        assert detail[0]["loc"][-1] == "role"


class TestAgentsAPI:
    """Tests for the new agents API endpoints."""

    async def test_start_agent_rejects_non_numeric_issue(self, client: AsyncClient) -> None:
        resp = await client.post(
            "/api/agents/start",
            json={"issue": "abc"},
        )

        assert resp.status_code == 422
        detail = resp.json()["detail"]
        assert detail[0]["loc"][-1] == "issue"

    async def test_start_agent_rejects_empty_role(self, client: AsyncClient) -> None:
        resp = await client.post(
            "/api/agents/start",
            json={"issue": "123", "role": "   "},
        )

        assert resp.status_code == 422
        detail = resp.json()["detail"]
        assert detail[0]["loc"][-1] == "role"

    @pytest.mark.parametrize(
        ("extra", "message"),
        [
            ({}, "Started the reviewer agent"),
            ({"notice": "Removed human-only from #42"}, "Started the reviewer agent. Removed human-only from #42"),
        ],
    )
    async def test_a_start_reports_the_label_it_removed(
        self, client: AsyncClient, extra: dict[str, str], message: str
    ) -> None:
        """The notice reaches the caller and the card's success line, and a start that removed nothing has none."""
        from unittest.mock import AsyncMock, patch

        from sova.dashboard.services import action_registry

        action_registry.reset_actions()
        started = {"run_id": 1, "status": "started", "pid": 4242, "role": "reviewer", **extra}
        with patch("sova.runs.lifecycle.start_agent", AsyncMock(return_value=started)):
            resp = await client.post("/api/agents/start", json={"issue": "42", "role": "reviewer"})

        assert resp.json() == started
        assert [a["message"] for a in action_registry.list_actions(None)] == [message]

    async def test_work_items_returns_unified_payload(self, client: AsyncClient) -> None:
        from unittest.mock import AsyncMock, patch

        mock_result = {
            "items": [{"issue_number": "42", "state": "triaged"}],
            "running_count": 0,
            "slots_available": 3,
            "max_concurrent": 3,
            "agents_running": 0,
            "github_user": "",
            "owner_check_user": "",
            "jira_display_name": "",
            "api_health": {"status": "ok"},
            "graph": None,
        }
        with patch(
            "sova.dashboard.services.work_item_service.get_work_items",
            new_callable=AsyncMock,
            return_value=mock_result,
        ):
            resp = await client.get("/api/agents/work-items")
            assert resp.status_code == 200
            data = resp.json()
            assert "items" in data
            assert data["items"][0]["issue_number"] == "42"
            assert data["running_count"] == 0
            assert data["max_concurrent"] == 3

    async def test_next_tasks_config_failure_is_503_not_an_empty_list(self, client: AsyncClient) -> None:
        from unittest.mock import AsyncMock, patch

        from sova.dashboard.services.work_item_service import GraphConfigError

        with patch(
            "sova.dashboard.services.work_item_service.get_next_tasks",
            new_callable=AsyncMock,
            side_effect=GraphConfigError("bad config"),
        ):
            resp = await client.get("/api/agents/next-tasks")
        assert resp.status_code == 503
        assert "tasks" not in resp.json()

    async def test_agents_active_empty(self, client: AsyncClient) -> None:
        resp = await client.get("/api/agents/active")
        assert resp.status_code == 200
        data = resp.json()
        assert "agents" in data
        assert "completed" in data
        assert "max_concurrent" in data
        assert "slots_available" in data
        assert isinstance(data["agents"], list)
        assert data["agents"] == []

    async def test_agents_active_zero_cost_same_precision_running_and_completed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A zero-cost running agent and a zero-cost completed agent must serialize cost_usd
        with the same precision. Before #1051's shared _format_cost_usd() helper, the running
        branch's pool-tracked-float fallback produced "0" (via Decimal(str(0))) while the
        completed branch produced the same "0", but either could drift independently of the
        DB-column branch's "0.000000" (a Numeric(10,6) read via decimal_to_json()) since all
        three were serialized by hand at each call site.
        """
        from unittest.mock import MagicMock

        from sova.runs import lifecycle as agent_lifecycle
        from sova.runs.pool import AgentState, CompletedAgent, ProjectAgents

        mock_process = MagicMock()
        mock_process.pid = 88888
        agent = AgentState(run_id=8001, issue="800", role="developer", process=mock_process, last_result_cost=0.0)

        pa = ProjectAgents()
        pa.agents[8001] = agent
        pa.recently_completed.append(
            CompletedAgent(run_id=8002, issue="801", role="developer", status="done", cost=0.0)
        )

        monkeypatch.setattr(agent_lifecycle, "get_project_agents", lambda slug=None: pa)

        result = await agent_lifecycle.get_all_agents()
        assert result["agents"][0]["cost_usd"] == "0.000000"
        assert result["completed"][0]["cost_usd"] == "0.000000"

    async def test_agents_interrupted_empty(self, client: AsyncClient) -> None:
        resp = await client.get("/api/agents/interrupted")
        assert resp.status_code == 200
        data = resp.json()
        assert "interrupted" in data

    async def test_agents_pipeline(self, client: AsyncClient) -> None:
        resp = await client.get("/api/agents/pipeline")
        assert resp.status_code == 200
        data = resp.json()
        assert "steps" in data
        assert "sync" in data["steps"]
        assert "handoff_to_reviewer" in data["steps"]

    async def test_agents_output_not_found(self, client: AsyncClient) -> None:
        resp = await client.get("/api/agents/999/output?since=0")
        assert resp.status_code == 200
        data = resp.json()
        assert data["lines"] == []

    async def test_pr_status_no_project_dir(self, client: AsyncClient) -> None:
        resp = await client.get("/api/agents/issue/42/pr-status")
        assert resp.status_code == 200
        data = resp.json()
        assert data["has_pr"] is False

    async def test_pr_status_with_pr(self, client: AsyncClient, tmp_path: Path) -> None:
        from dataclasses import dataclass
        from unittest.mock import AsyncMock, patch

        @dataclass
        class FakePRInfo:
            number: int = 10
            url: str = "https://github.com/test/repo/pull/10"

        @dataclass
        class FakePRStatus:
            number: int = 10
            state: str = "OPEN"
            mergeable: str = "MERGEABLE"
            review_decision: str = "APPROVED"
            url: str = "https://github.com/test/repo/pull/10"
            title: str = "Test PR"
            is_approved: bool = True
            is_mergeable: bool = True

        @dataclass
        class FakeConfig:
            github_repo: str = "test/repo"
            github_user: str = "testuser"

        with (
            patch("sova.config.context.get_project_dir", return_value=str(tmp_path)),
            patch("sova.runs.recovery.load_config", return_value=FakeConfig()),
            patch("sova.git.operations.find_pr_for_issue", new_callable=AsyncMock, return_value=FakePRInfo()),
            patch("sova.git.operations.get_pr_status", new_callable=AsyncMock, return_value=FakePRStatus()),
            patch("sova.git.operations.get_ci_checks", new_callable=AsyncMock, return_value=[]),
            patch("sova.git.operations.get_pr_head_sha", new_callable=AsyncMock, return_value=""),
            patch("sova.git.pr.get_pr_review_data", new_callable=AsyncMock, return_value={}),
        ):
            resp = await client.get("/api/agents/issue/42/pr-status")

        assert resp.status_code == 200
        data = resp.json()
        assert data["has_pr"] is True
        assert data["pr_number"] == 10
        assert data["is_approved"] is True
        assert data["ci_status"] == "none"
        assert data["review_decision"] == "APPROVED"

    async def test_pr_status_no_pr_found(self, client: AsyncClient, tmp_path: Path) -> None:
        from dataclasses import dataclass
        from unittest.mock import AsyncMock, patch

        @dataclass
        class FakeConfig:
            github_repo: str = "test/repo"
            github_user: str = "testuser"

        with (
            patch("sova.config.context.get_project_dir", return_value=str(tmp_path)),
            patch("sova.runs.recovery.load_config", return_value=FakeConfig()),
            patch("sova.git.operations.find_pr_for_issue", new_callable=AsyncMock, return_value=None),
        ):
            resp = await client.get("/api/agents/issue/99/pr-status")

        assert resp.status_code == 200
        assert resp.json()["has_pr"] is False

    async def test_run_command_notice_is_on_the_cards_success_line(self, client: AsyncClient) -> None:
        """A start that ran SOVA's current recipe over a stale copy says so on the card (#1516)."""
        from unittest.mock import AsyncMock, patch

        from sova.dashboard.services import action_registry
        from sova.runs import lifecycle as agent_lifecycle

        action_registry.reset_actions()
        notice = "Ran SOVA's current /integrate-pr; this project's copy is older."
        started = {"status": "started", "run_id": 1, "pid": 123, "notice": notice}
        with patch.object(agent_lifecycle, "start_command", new_callable=AsyncMock, return_value=started):
            resp = await client.post("/api/agents/command", json={"command": "integrate-pr", "args": {"pr": 73}})

        assert resp.status_code == 200
        assert resp.json()["notice"] == notice
        assert [a["message"] for a in action_registry.list_actions(None)] == [f"Started /integrate-pr. {notice}"]

    @pytest.mark.parametrize(
        "body",
        [
            {"command": "../../etc/passwd"},
            {"command": "standup", "args": {"model": "other"}},
            {"command": "standup", "args": {"issue": ["42"]}},
        ],
    )
    async def test_run_command_rejects_invalid_input(self, client: AsyncClient, fake_runtime, body: dict) -> None:
        """An unknown command name or a non-allowlisted argument is a 400, and nothing starts.

        _resolve_command_prompt falls back to sending a bare "/{command}" to the
        headless agent for anything it cannot resolve to a real file, and the
        same unvalidated string is also used to build a filesystem path, so an
        unknown value is both a prompt-injection and a path-traversal vector.
        start_command() validates both, so the route answers from its refusal.
        """
        from sova.dashboard.services import action_registry

        action_registry.reset_actions()
        resp = await client.post("/api/agents/command", json=body)

        assert resp.status_code == 400
        assert fake_runtime.spawn_calls == []
        # Rejected before tracked_action(), so bad input is not a failed action in the history.
        assert action_registry.list_actions(None) == []


# ---------------------------------------------------------------------------
# _detect_variant / _detect_variant_from_steps: command role coverage
# ---------------------------------------------------------------------------


class TestDetectVariantCommandRoles:
    """Tests for command/standalone role detection in work_service."""

    @pytest.mark.parametrize(
        "kwargs",
        [
            pytest.param({"role": "command:integrate-pr"}, id="command-integrate"),
            pytest.param({"role": "command:review-pr"}, id="command-review-pr"),
            pytest.param({"role": "reviewer"}, id="reviewer-standalone"),
            pytest.param({"role": "reviewer", "pr_number": 42}, id="reviewer-with-pr"),
        ],
    )
    def test_detect_variant_is_command(self, kwargs: dict[str, object]) -> None:
        from sova.dashboard.services.work_service import _detect_variant

        assert _detect_variant(None, **kwargs) == "command"

    @pytest.mark.parametrize(
        "role",
        [
            pytest.param("command:integrate-pr", id="command-role"),
            pytest.param("reviewer", id="reviewer"),
        ],
    )
    def test_detect_variant_from_steps_is_command(self, role: str) -> None:
        from sova.dashboard.services.work_service import _detect_variant_from_steps

        assert _detect_variant_from_steps([], None, role=role) == "command"


# ---------------------------------------------------------------------------
# Planner create-issues endpoint
# ---------------------------------------------------------------------------


class TestPlannerCreateIssues:
    async def test_create_issues_empty_list(self, client: AsyncClient) -> None:
        resp = await client.post(
            "/api/agents/planner/create-issues",
            json={"tasks": []},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["created"] == []

    async def test_create_issues_jira_project_sends_priority_natively_and_no_labels(self, client: AsyncClient) -> None:
        """Jira rejects any label containing a space; a Jira-configured project
        must not forward the GitHub-style 'area: x' / 'priority: y' strings
        the client used to build itself. The priority goes to Jira's native field instead.
        """
        from unittest.mock import AsyncMock, patch

        from sova.adapters.base import Task, TaskState
        from sova.config.models import ProjectConfig

        cfg = ProjectConfig()
        cfg.task_source.type = "jira"

        mock_adapter = AsyncMock()
        mock_adapter.create_issue.return_value = Task(id="200", title="feat(cli): new cmd", state=TaskState.BACKLOG)

        with (
            patch("sova.dashboard.services.planner_issue_service.load_config", return_value=cfg),
            patch("sova.adapters.create_adapter", return_value=mock_adapter),
        ):
            resp = await client.post(
                "/api/agents/planner/create-issues",
                json={
                    "tasks": [
                        {
                            "title": "feat(cli): new cmd",
                            "description": "A new command",
                            "component": "cli",
                            "priority": "high",
                        },
                    ]
                },
            )

        assert resp.status_code == 200
        assert mock_adapter.create_issue.call_count == 1
        _, kwargs = mock_adapter.create_issue.call_args
        assert kwargs["labels"] is None
        assert kwargs["priority"] == "high"


class TestPlannerTaskLabels:
    """Direct unit tests for planner_task_labels(), the function that turns
    a planner-proposed task into GitHub label strings. Only the endpoint-level
    behavior (Jira sends no labels) was covered before; these pin the
    GitHub-side label construction and its validation against the catalog.
    """

    def test_github_component_and_priority(self) -> None:
        from sova.dashboard.routers.agents import PlannedTaskRequest
        from sova.dashboard.services.planner_issue_service import planner_task_labels

        task = PlannedTaskRequest(title="t", component="dashboard", priority="high")
        assert planner_task_labels(task, is_github=True) == ["area: dashboard", "priority: high"]

    @pytest.mark.parametrize(
        ("component", "priority", "expected"),
        [
            # A component outside the catalog's area vocabulary (e.g. the planner LLM echoing a prompt example that
            # isn't a real area) is dropped and logged rather than becoming a label gh rejects the whole issue over.
            pytest.param("orchestrator", "high", ["priority: high"], id="unknown-component-dropped"),
            pytest.param("dashboard", "urgent", ["area: dashboard"], id="unknown-priority-dropped"),
        ],
    )
    def test_github_unknown_value_dropped(self, component: str, priority: str, expected: list[str]) -> None:
        from sova.dashboard.routers.agents import PlannedTaskRequest
        from sova.dashboard.services.planner_issue_service import planner_task_labels

        task = PlannedTaskRequest(title="t", component=component, priority=priority)
        assert planner_task_labels(task, is_github=True) == expected

    @pytest.mark.parametrize(
        ("priority", "expected"),
        [("High ", "high"), ("undefined", "undefined"), ("", "undefined"), (" ", "undefined"), ("urgent", "undefined")],
    )
    def test_priority_for_jiras_native_field(self, priority: str, expected: str) -> None:
        from sova.dashboard.routers.agents import PlannedTaskRequest
        from sova.dashboard.services.planner_issue_service import planner_task_priority

        assert planner_task_priority(PlannedTaskRequest(title="t", priority=priority)) == expected
