"""Suitability check on a manual launch (issue #1231).

`start_agent(enforce_suitability=True)` refuses an epic or human-only issue unless
`override_suitability` is set; the dashboard routers turn the refusal into a structured 409, and
`sova run` applies the same check to an issue typed on the command line.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterator
from contextlib import ExitStack, asynccontextmanager, contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

from sova.adapters.base import Task, TaskState
from sova.config.models import DashboardConfig, LLMConfig, ProjectConfig, RolesConfig
from sova.dashboard.services.batch_service import start_batch_run
from sova.runs import approval as agent_approval
from sova.runs import lifecycle as agent_lifecycle
from sova.runs import validation as agent_validation
from sova.runs.lifecycle import start_agent
from sova.runs.pool import ProjectAgents
from sova.runs.validation import (
    check_issue_suitability,
    classify_issue_suitability,
    pin_override_role,
    suitability_blocked_detail,
)
from sova.supervisor.dependency_graph import DependencyGraph
from tests.conftest import csrf_request_headers as _csrf_request_headers

pytestmark = pytest.mark.usefixtures("no_pr_head_gh", "migrated_db_from_template")

_BLOCKED = {
    "code": "suitability_blocked",
    "error": "Issue #7 is classified epic (label: type: epic) and is not meant for an agent.",
    "mode": "epic",
    "reasons": [{"source": "label", "value": "type: epic"}],
}


@pytest.fixture(autouse=True)
def _no_active_agent_on_the_issue():
    """/revise peeks at the process-wide agent registry, which an earlier test's agent can still occupy."""
    from unittest.mock import AsyncMock, patch

    from sova.runs import lifecycle as agent_lifecycle

    with patch.object(agent_lifecycle, "issue_conflict", new=AsyncMock(return_value=None)):
        yield


@asynccontextmanager
async def _no_session(*_args: object, **_kwargs: object) -> AsyncIterator[MagicMock]:
    yield MagicMock()


@contextmanager
def _patch_load_config(cfg: object) -> Iterator[MagicMock]:
    """Patch ``load_config`` where the suitability check and the complexity endpoint each bind it.

    Yields the endpoint's mock, so a test can count the loads the endpoint itself makes.
    """
    with (
        patch("sova.runs.validation.load_config", return_value=cfg),
        patch("sova.dashboard.services.llm_suggestion_service.load_config", return_value=cfg) as endpoint_load,
    ):
        yield endpoint_load


def _tracker(
    labels: list[str],
    *,
    local: str | None = None,
    fail: bool = False,
    nicknames: dict[str, str] | None = None,
    assessment: AsyncMock | None = None,
    state: TaskState = TaskState.BACKLOG,
) -> tuple[Any, Any, Any, Any]:
    """Patch the tracker, config and local-assessment lookups `check_issue_suitability` reads."""
    adapter = MagicMock()
    adapter.get_state = AsyncMock(return_value=state)
    if fail:
        adapter.get_task = AsyncMock(side_effect=RuntimeError("tracker down"))
    else:
        adapter.get_task = AsyncMock(return_value=Task(id="7", title="t", labels=labels, state=state))
    record = MagicMock(suitability=local) if local else None
    # Real llm and dashboard sections: the complexity endpoint's typed response carries their string values.
    cfg = MagicMock(
        github_repo="o/r", roles=RolesConfig(nicknames=nicknames or {}), llm=LLMConfig(), dashboard=DashboardConfig()
    )
    return (
        _patch_load_config(cfg),
        patch("sova.adapters.create_adapter", return_value=adapter),
        patch(
            "sova.runs.validation.get_session",
            new=AsyncMock(side_effect=lambda **_: _no_session()),
        ),
        patch(
            "sova.knowledge.assessments.get_latest_assessment",
            new=assessment if assessment is not None else AsyncMock(return_value=record),
        ),
    )


async def _check(labels: list[str], role: str | None = "developer", **kw: object) -> dict | None:
    p1, p2, p3, p4 = _tracker(labels, **kw)  # type: ignore[arg-type]
    with p1, p2, p3, p4:
        return await check_issue_suitability("7", role, Path("/tmp"))


class TestCheckIssueSuitability:
    @pytest.mark.parametrize("state", [TaskState.BACKLOG, TaskState.IN_REVIEW])
    async def test_no_role_on_a_state_the_dispatcher_triages_or_reviews_is_not_blocked(self, state: TaskState) -> None:
        assert await _check(["type: epic"], role=None, state=state) is None

    async def test_no_issue_skips_the_check(self) -> None:
        with patch("sova.runs.validation.classify_issue_suitability") as classify:
            assert await check_issue_suitability("", "developer", Path("/tmp")) is None
        classify.assert_not_called()

    @pytest.mark.parametrize("nickname", ["rev", "tri"])
    async def test_nickname_of_an_exempt_role_is_never_blocked(self, nickname: str) -> None:
        result = await _check(["type: epic"], role=nickname, nicknames={"rev": "reviewer", "tri": "triage"})
        assert result is None

    async def test_nickname_of_a_gated_role_is_still_blocked(self) -> None:
        assert await _check(["type: epic"], role="dev", nicknames={"dev": "developer"}) is not None

    async def test_unreadable_config_still_gates_and_classifies(self) -> None:
        p1, p2, p3, p4 = _tracker(["type: epic"])
        with (
            p2,
            p3,
            p4,
            patch(
                "sova.runs.validation.load_config",
                side_effect=[RuntimeError("bad config"), MagicMock(github_repo="o/r")],
            ) as load,
            patch("sova.runs.validation.log") as log,
        ):
            result = await check_issue_suitability("7", "developer", Path("/tmp"))
        assert result is not None
        # Both loads happen in agent_validation: the failing one, then the one the classification reads.
        assert load.call_count == 2
        assert log.warning.call_args_list[0].args[0] == "issue_suitability_check.config_failed"

    async def test_assessment_under_the_typed_id_is_still_found(self) -> None:
        records = {"007": MagicMock(suitability="human_only")}
        lookup = AsyncMock(side_effect=lambda _s, *, issue_number, project_slug: records.get(issue_number))
        p1, p2, p3, p4 = _tracker([], assessment=lookup)
        with p1, p2, p3, p4:
            result = await check_issue_suitability("007", "developer", Path("/tmp"))
        assert result is not None
        assert [c.kwargs["issue_number"] for c in lookup.call_args_list] == ["7", "007"]

    async def test_stalled_classification_times_out_and_fails_open(self) -> None:
        async def _stall(*_args: object, **_kwargs: object) -> None:
            await asyncio.sleep(10)

        with (
            patch.object(agent_validation, "_SUITABILITY_CHECK_TIMEOUT_S", 0.01),
            patch.object(agent_validation, "_read_issue_suitability", _stall),
            patch.object(agent_validation, "log") as log,
        ):
            assert await check_issue_suitability("7", "developer", Path("/tmp")) is None
        assert log.warning.call_args.args[0] == "issue_suitability_check.timed_out"
        assert log.warning.call_args.kwargs == {"issue": "7", "timeout_s": 0.01}

    async def test_open_dependency_is_read_only_when_a_graph_is_passed(self) -> None:
        graph = DependencyGraph(
            [
                Task(id="7", title="t", body="## Dependencies\n\n- #3\n", state=TaskState.TRIAGED),
                Task(id="3", title="dep", state=TaskState.IN_PROGRESS),
            ]
        )
        p1, p2, p3, p4 = _tracker([], state=TaskState.TRIAGED)
        with p1, p2, p3, p4:
            without = await classify_issue_suitability("7", Path("/tmp"))
            with_graph = await classify_issue_suitability("7", Path("/tmp"), graph=graph)
        assert without is not None
        assert without.mode.value == "unclassified"
        assert with_graph is not None
        assert with_graph.mode.value == "blocked"
        assert with_graph.reasons == [{"source": "dependency", "value": 3}]


class TestStartAgentSuitability:
    def _patches(self, pa: ProjectAgents, check: AsyncMock) -> tuple[Any, ...]:
        return (
            patch.object(agent_lifecycle, "get_project_agents", return_value=pa),
            patch.object(agent_lifecycle, "check_issue_suitability", check),
            patch.object(agent_lifecycle, "_recover_last_pr_number", new_callable=AsyncMock, return_value=None),
            patch.object(agent_lifecycle, "_resolve_issue_worktree", new_callable=AsyncMock),
            patch.object(agent_lifecycle, "_resolve_branch_name", new_callable=AsyncMock, return_value=""),
            patch.object(agent_lifecycle, "_create_task_run", new_callable=AsyncMock, return_value=5),
            patch.object(agent_lifecycle, "spawn_direct", new_callable=AsyncMock),
            patch.object(agent_lifecycle, "fetch_launch_task", new_callable=AsyncMock, return_value=None),
        )

    async def _run(
        self, check: AsyncMock, project_dir: Path | None = None, **kwargs: object
    ) -> tuple[dict, ProjectAgents, tuple]:
        pa = ProjectAgents() if project_dir is None else ProjectAgents(project_dir=project_dir)
        patches = self._patches(pa, check)
        with ExitStack() as stack:
            mocks = [stack.enter_context(patch_) for patch_ in patches]
            result = await start_agent("7", role="developer", **kwargs)  # type: ignore[arg-type]
        return result, pa, (mocks[3], mocks[5], mocks[6])

    async def test_enforced_unblocked_issue_proceeds_to_later_checks(self) -> None:
        check = AsyncMock(return_value=None)
        with patch.object(agent_lifecycle, "check_issue_budget", new_callable=AsyncMock, return_value={"error": "x"}):
            result, *_ = await self._run(check, enforce_suitability=True)
        check.assert_awaited_once()
        assert result == {"error": "x"}


class TestResumeSuitability:
    """A resume inherits how the resumed run's suitability check went, so an overridden run can be resumed."""

    async def _resume(self, prior: str | None) -> tuple[dict, AsyncMock, Any, Any]:
        check = AsyncMock(return_value=_BLOCKED)
        pa = ProjectAgents()
        with (
            patch.object(agent_lifecycle, "_load_suitability_check", new=AsyncMock(return_value=prior)),
            patch.object(agent_lifecycle, "_check_issue_conflict", new_callable=AsyncMock, return_value=None),
            patch.object(agent_lifecycle, "check_issue_budget", new_callable=AsyncMock, return_value=None),
            patch.object(agent_lifecycle, "_resolve_project_gh_env", new_callable=AsyncMock, return_value={}),
            patch("sova.runs.context.merge_mcp_env", return_value={}),
            patch.object(agent_lifecycle, "_finalize_orphaned_run", new_callable=AsyncMock),
            ExitStack() as stack,
        ):
            mocks = [stack.enter_context(patch_) for patch_ in TestStartAgentSuitability()._patches(pa, check)]
            mocks[6].side_effect = RuntimeError("no spawn in tests")
            result = await start_agent(
                "7",
                role="developer",
                force=True,
                enforce_suitability=True,
                resume_run_id=4,
                _skip_handoff_clear=True,
            )
        return result, check, mocks[5], mocks[6]

    async def test_resume_of_an_overridden_run_is_not_refused_and_stays_overridden(self) -> None:
        result, check, create, spawn = await self._resume("overridden")
        assert "Failed to spawn" in result["error"]  # got past the suitability check to the spawn
        check.assert_not_called()
        cmd_parts = spawn.call_args.args[0]
        assert "--override-suitability" in cmd_parts  # the developer state gate still needs it
        assert cmd_parts[cmd_parts.index("--resume") + 1] == "4"
        assert create.call_args.kwargs["assessment"] == {"suitability_check": "overridden"}

    async def test_resume_of_an_autonomous_run_is_not_refused(self) -> None:
        result, check, create, spawn = await self._resume("skipped")
        assert "Failed to spawn" in result["error"]
        check.assert_not_called()
        assert "--override-suitability" not in spawn.call_args.args[0]
        assert create.call_args.kwargs["assessment"] == {"suitability_check": "skipped"}

    @pytest.mark.parametrize("prior", [None, "enforced"])
    async def test_resume_of_a_run_that_was_checked_is_checked_again(self, prior: str | None) -> None:
        result, check, create, spawn = await self._resume(prior)
        assert result is _BLOCKED
        check.assert_awaited_once()
        create.assert_not_called()
        spawn.assert_not_called()

    async def test_an_enforced_launch_that_passed_records_nothing(self) -> None:
        pa = ProjectAgents()
        with (
            patch.object(agent_lifecycle, "_check_issue_conflict", new_callable=AsyncMock, return_value=None),
            patch.object(agent_lifecycle, "check_issue_budget", new_callable=AsyncMock, return_value=None),
            patch.object(agent_lifecycle, "_resolve_project_gh_env", new_callable=AsyncMock, return_value={}),
            patch("sova.runs.context.merge_mcp_env", return_value={}),
            patch.object(agent_lifecycle, "_finalize_orphaned_run", new_callable=AsyncMock),
            ExitStack() as stack,
        ):
            mocks = [
                stack.enter_context(patch_)
                for patch_ in TestStartAgentSuitability()._patches(pa, AsyncMock(return_value=None))
            ]
            mocks[6].side_effect = RuntimeError("no spawn in tests")
            await start_agent("7", role="developer", force=True, enforce_suitability=True, _skip_handoff_clear=True)
        assert mocks[5].call_args.kwargs["assessment"] is None

    async def test_marker_round_trips_through_the_task_run(self, tmp_path: Path) -> None:
        from sova.db.session import init_db
        from sova.runs.db import _create_task_run, _load_suitability_check

        await init_db(project_dir=tmp_path)
        overridden = await _create_task_run("7", "developer", tmp_path, assessment={"suitability_check": "overridden"})
        plain = await _create_task_run("8", "developer", tmp_path)
        assert overridden is not None
        assert plain is not None
        assert await _load_suitability_check(overridden, tmp_path) == "overridden"
        assert await _load_suitability_check(plain, tmp_path) is None
        assert await _load_suitability_check(9999, tmp_path) is None


class TestOverrideRolePin:
    """An override with no role on a HUMAN_ONLY issue names a role: dispatch() has none for that state."""

    @pytest.mark.parametrize(
        ("state", "expected"),
        [(TaskState.HUMAN_ONLY, "developer"), (TaskState.BACKLOG, None), (TaskState.IN_REVIEW, None)],
    )
    async def test_pin_follows_the_tracker_state(self, state: TaskState, expected: str | None) -> None:
        p1, p2, p3, p4 = _tracker([], state=state)
        with p1, p2, p3, p4:
            assert await pin_override_role("7", None, Path("/tmp")) == expected

    async def test_an_explicit_role_is_kept_without_reading_the_tracker(self) -> None:
        with patch("sova.adapters.create_adapter") as create_adapter:
            assert await pin_override_role("7", "researcher", Path("/tmp")) == "researcher"
        create_adapter.assert_not_called()

    async def test_start_agent_refuses_a_roleless_override_when_the_state_is_unreadable(self) -> None:
        pa = ProjectAgents()
        with ExitStack() as stack:
            stack.enter_context(patch.object(agent_lifecycle, "load_config", return_value=ProjectConfig()))
            mocks = [
                stack.enter_context(patch_)
                for patch_ in TestStartAgentSuitability()._patches(pa, AsyncMock(return_value=None))
            ]
            result = await start_agent(
                "7", force=True, enforce_suitability=True, override_suitability=True, _skip_handoff_clear=True
            )
        assert result["code"] == "suitability_role_unresolved"
        assert "explicit role" in result["error"]
        mocks[5].assert_not_called()  # no TaskRun
        mocks[6].assert_not_called()  # nothing spawned, so no command without --role

    async def test_start_agent_spawns_a_named_role_for_a_roleless_human_only_override(self) -> None:
        pa = ProjectAgents()
        with (
            patch.object(agent_lifecycle, "load_config", return_value=ProjectConfig()),
            patch.object(agent_validation, "load_config", return_value=ProjectConfig()),
            patch.object(agent_lifecycle, "_check_issue_conflict", new_callable=AsyncMock, return_value=None),
            patch.object(agent_lifecycle, "check_issue_budget", new_callable=AsyncMock, return_value=None),
            patch.object(agent_lifecycle, "_resolve_project_gh_env", new_callable=AsyncMock, return_value={}),
            patch("sova.runs.context.merge_mcp_env", return_value={}),
            patch.object(agent_lifecycle, "_finalize_orphaned_run", new_callable=AsyncMock),
            ExitStack() as stack,
        ):
            mocks = [
                stack.enter_context(patch_)
                for patch_ in TestStartAgentSuitability()._patches(pa, AsyncMock(return_value=None))
            ]
            mocks[6].side_effect = RuntimeError("no spawn in tests")
            mocks[7].return_value = Task("7", "Human-owned task", state=TaskState.HUMAN_ONLY)
            await start_agent(
                "7", force=True, enforce_suitability=True, override_suitability=True, _skip_handoff_clear=True
            )
        cmd_parts = mocks[6].call_args.args[0]
        assert cmd_parts[cmd_parts.index("--role") + 1] == "developer"
        assert "--override-suitability" in cmd_parts
        mocks[7].assert_awaited_once_with("7", pa.project_dir)


class TestDeveloperStateCheck:
    """A developer start on an issue its Gate 3 would refuse is refused before the spawn (#1418)."""

    async def _check(
        self, state: TaskState, *, fail: bool = False, override: bool = False, role: str | None = "developer"
    ) -> dict | None:
        p1, p2, p3, p4 = _tracker([], state=state, fail=fail)
        with p1, p2, p3, p4:
            return await agent_validation.check_developer_state(
                "7", Path("/tmp/project"), role=role, override_suitability=override
            )

    async def test_a_state_no_agent_handles_has_no_next_role(self) -> None:
        result = await self._check(TaskState.NEEDS_SPEC)

        assert result is not None
        assert result["next_role"] is None
        assert "No agent handles it" in result["error"]

    async def test_an_unreadable_issue_fails_open_to_the_roles_own_gate(self) -> None:
        assert await self._check(TaskState.TRIAGED, fail=True) is None


def _refused() -> dict:
    """A fresh refusal per test: a dict shared across tests would carry one test's mutation into the next."""
    return {
        "code": agent_validation.STATE_NOT_READY,
        "error": "Issue #7 is triaged, not ready for development.",
        "state": "triaged",
        "next_role": "researcher",
    }


class TestStartAgentDeveloperState:
    async def _run(
        self,
        check: AsyncMock,
        *,
        developer_pr: int | None = None,
        recovered_pr: int | None = None,
        state: TaskState | None = TaskState.RESEARCHED,
        **kwargs: object,
    ) -> tuple[dict, dict[str, Any]]:
        """Run start_agent with every collaborator patched by name; the budget check passes, so a start the
        state check lets through reaches create and spawn. *state* is the tracker state the one launch read finds
        (None: unreadable)."""
        launch_task = Task(id="7", title="t", state=state) if state is not None else None
        pa = ProjectAgents()
        patches = {
            "project_agents": patch.object(agent_lifecycle, "get_project_agents", return_value=pa),
            "suitability": patch.object(agent_lifecycle, "check_issue_suitability", AsyncMock(return_value=None)),
            "recover_pr": patch.object(
                agent_lifecycle, "_recover_last_pr_number", new_callable=AsyncMock, return_value=recovered_pr
            ),
            "worktree": patch.object(agent_lifecycle, "_resolve_issue_worktree", new_callable=AsyncMock),
            "branch": patch.object(agent_lifecycle, "_resolve_branch_name", new_callable=AsyncMock, return_value=""),
            "budget": patch.object(agent_lifecycle, "check_issue_budget", new_callable=AsyncMock, return_value=None),
            "memory": patch.object(agent_lifecycle, "check_memory_pressure", return_value=(None, None)),
            "network": patch.object(agent_lifecycle, "check_network_connectivity", return_value=(None, None)),
            "create": patch.object(agent_lifecycle, "_create_task_run", new_callable=AsyncMock, return_value=5),
            "spawn": patch.object(agent_lifecycle, "spawn_direct", new_callable=AsyncMock),
            "check": patch.object(agent_lifecycle, "check_developer_state", check),
            "fetch": patch.object(
                agent_lifecycle, "fetch_launch_task", new_callable=AsyncMock, return_value=launch_task
            ),
            "pr_number": patch.object(
                agent_lifecycle, "_developer_pr_number", new_callable=AsyncMock, return_value=developer_pr
            ),
            "transition": patch.object(agent_lifecycle, "_transition_to_in_progress", new_callable=AsyncMock),
        }
        with ExitStack() as stack:
            mocks = {name: stack.enter_context(patch_) for name, patch_ in patches.items()}
            mocks["spawn"].side_effect = RuntimeError("no spawn in tests")
            result = await start_agent("7", **kwargs)  # type: ignore[arg-type]
        return result, mocks

    @pytest.mark.parametrize("role", ["developer", None])
    async def test_a_refused_development_start_spawns_nothing_and_moves_no_label(self, role: str | None) -> None:
        """A role-less start counts as a development start, so the same pre-check refuses it."""
        check = AsyncMock(return_value=_refused())
        result, mocks = await self._run(check, role=role)

        assert result == _refused()
        check.assert_awaited_once()
        assert check.await_args.kwargs["role"] == "developer"
        mocks["create"].assert_not_called()
        mocks["spawn"].assert_not_called()
        mocks["transition"].assert_not_called()

    async def test_a_role_less_start_with_a_recovered_pr_skips_the_check(self) -> None:
        check = AsyncMock(return_value=_refused())
        _result, mocks = await self._run(check, role=None, recovered_pr=70)

        check.assert_not_called()
        mocks["create"].assert_awaited()
        mocks["spawn"].assert_awaited()


@pytest.fixture
async def client(dashboard_app) -> AsyncIterator[AsyncClient]:
    app = dashboard_app
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        ac.headers.update(_csrf_request_headers(ac))
        yield ac


class TestRouters:
    async def test_agents_start_enforces_on_a_resume_from_the_run_page(self, client: AsyncClient) -> None:
        # The run page's resumeRun() (pages/run_detail/controls.js) sends exactly this body: force does not imply
        # the override.
        start = AsyncMock(return_value=_BLOCKED)
        with patch("sova.runs.lifecycle.start_agent", start):
            resp = await client.post(
                "/api/agents/start", json={"issue": "7", "role": None, "force": True, "resume_run_id": 1}
            )
        assert resp.status_code == 409
        assert resp.json()["detail"] == suitability_blocked_detail(_BLOCKED)
        assert start.call_args.kwargs["enforce_suitability"] is True
        assert start.call_args.kwargs["override_suitability"] is False
        assert start.call_args.kwargs["resume_run_id"] == 1

    async def test_agents_start_budget_409_is_structured(self, client: AsyncClient) -> None:
        budget = {"error": "over", "code": "budget_exceeded", "total_cost_usd": "5", "max_issue_budget": "4"}
        with patch("sova.runs.lifecycle.start_agent", AsyncMock(return_value=budget)):
            resp = await client.post("/api/agents/start", json={"issue": "7"})
        assert resp.status_code == 409
        assert resp.json()["detail"] == {
            "code": "budget_exceeded",
            "message": "over",
            "total_cost_usd": "5",
            "max_issue_budget": "4",
        }

    async def test_agents_start_state_refusal_is_a_structured_409(self, client: AsyncClient) -> None:
        refused = {
            "code": agent_validation.STATE_NOT_READY,
            "error": "Issue #7 is triaged, not ready for development. It has no research or spec yet.",
            "state": "triaged",
            "next_role": "researcher",
        }
        with patch("sova.runs.lifecycle.start_agent", AsyncMock(return_value=refused)):
            resp = await client.post("/api/agents/start", json={"issue": "7", "role": "developer"})

        assert resp.status_code == 409
        assert resp.json()["detail"] == {
            "code": agent_validation.STATE_NOT_READY,
            "message": refused["error"],
            "state": "triaged",
            "next_role": "researcher",
        }

    async def test_agents_start_without_issue_or_role_is_a_400(self, client: AsyncClient) -> None:
        start = AsyncMock()
        with patch("sova.runs.lifecycle.start_agent", start):
            resp = await client.post("/api/agents/start", json={})
        assert resp.status_code == 400
        start.assert_not_called()

    async def test_agents_start_other_409_keeps_its_shape(self, client: AsyncClient) -> None:
        start = AsyncMock(return_value={"error": "Issue #7 already has a running agent"})
        with patch("sova.runs.lifecycle.start_agent", start):
            resp = await client.post("/api/agents/start", json={"issue": "7"})
        assert resp.status_code == 409
        assert resp.json()["detail"] == "Issue #7 already has a running agent"

    async def test_queue_start_maps_the_block_and_offers_no_override(self, client: AsyncClient) -> None:
        start = AsyncMock(return_value=_BLOCKED)
        with patch("sova.dashboard.routers.queue.start_agent", start):
            resp = await client.post("/api/queue/start/7", json={"role": None, "override_suitability": True})
        assert resp.status_code == 409
        assert resp.json()["detail"]["message"] == _BLOCKED["error"]
        assert start.call_args.kwargs["enforce_suitability"] is True
        assert "override_suitability" not in start.call_args.kwargs


class TestComplexityEndpointSuitability:
    @pytest.fixture(autouse=True)
    def _no_graph(self) -> Any:
        # The shared graph build would call the mocked adapter's list_tasks; no graph is the tracker-down case.
        with patch(
            "sova.dashboard.services.llm_suggestion_service.load_classification_graph", new=AsyncMock(return_value=None)
        ) as m:
            self.load_graph = m
            yield

    async def test_gated_role_still_gets_the_warning(self, client: AsyncClient) -> None:
        p1, p2, p3, p4 = _tracker(["type: epic"], state=TaskState.TRIAGED)
        with p1, p2, p3, p4:
            resp = await client.get("/api/agents/issue/7/complexity?role=researcher")
        assert resp.json()["suitability"]["mode"] == "epic"

    async def test_stored_assessment_waits_on_a_slow_tracker_only_for_the_display_timeout(
        self, client: AsyncClient
    ) -> None:
        # Both the tier and the warning wait on the tracker for the display timeout only: the warning is dropped
        # and the tier falls back to the stored assessment (no spec file here). The tracker never answers, so the
        # response arriving at all, after the stall began, shows nothing waited past that timeout (no wall clock).
        stalled = asyncio.Event()

        async def _stall(*_args: object, **_kwargs: object) -> Task:
            stalled.set()
            await asyncio.Event().wait()
            raise AssertionError("unreachable")

        p1, p2, p3, p4 = _tracker(["type: epic"], state=TaskState.TRIAGED)
        with (
            p1,
            p2,
            p3,
            p4,
            patch("sova.dashboard.services.llm_suggestion_service._SUITABILITY_DISPLAY_TIMEOUT_S", 0.05),
            patch("sova.dashboard.services.llm_suggestion_service._fetch_task_or_none", _stall),
            patch(
                "sova.dashboard.services.llm_suggestion_service.get_session",
                new=AsyncMock(side_effect=lambda *_a, **_k: _stored()),
            ),
        ):
            resp = await client.get("/api/agents/issue/7/complexity")
        assert stalled.is_set(), "the tracker was asked, and the response did not wait for its answer"
        assert resp.status_code == 200
        assert resp.json()["suitability"] is None
        assert resp.json()["complexity"] == "simple"


@asynccontextmanager
async def _stored() -> AsyncIterator[MagicMock]:
    """A session whose assessment lookup finds a stored complexity."""
    session = MagicMock()
    result = MagicMock()
    result.scalar_one_or_none.return_value = "simple"
    session.execute = AsyncMock(return_value=result)
    yield session


class TestBatchRun:
    async def test_blocked_issue_is_a_failed_entry_and_the_rest_continue(self, tmp_path: Path) -> None:
        start = AsyncMock(side_effect=[_BLOCKED, {"status": "started"}])
        with patch("sova.runs.lifecycle.start_agent", start):
            result = await start_batch_run(["7", "8", "9"], tmp_path)
        assert result["started"] == "8"
        assert result["remaining"] == ["9"]
        assert result["failed"] == [{"issue": "7", "error": _BLOCKED["error"]}]
        assert start.call_args.kwargs == {"issue": "8", "enforce_suitability": True, "autonomous": False}

    async def test_ordinary_launch_error_is_failed_and_nothing_is_started(self, tmp_path: Path) -> None:
        budget = {"error": "Issue #8 is over budget", "code": "budget_exceeded"}
        start = AsyncMock(side_effect=[_BLOCKED, budget])
        with patch("sova.runs.lifecycle.start_agent", start):
            result = await start_batch_run(["7", "8", "9"], tmp_path)
        assert result["started"] is None
        assert result["remaining"] == ["9"]
        assert result["agent_result"] is budget
        assert result["failed"] == [
            {"issue": "7", "error": _BLOCKED["error"]},
            {"issue": "8", "error": "Issue #8 is over budget"},
        ]
        assert start.await_count == 2

    async def test_status_error_without_text_gets_a_fallback_message(self, tmp_path: Path) -> None:
        start = AsyncMock(return_value={"status": "error"})
        with patch("sova.runs.lifecycle.start_agent", start):
            result = await start_batch_run(["7"], tmp_path)
        assert result["started"] is None
        assert result["failed"] == [{"issue": "7", "error": "Agent start failed"}]

    async def test_every_issue_blocked_starts_nothing(self, tmp_path: Path) -> None:
        start = AsyncMock(return_value=_BLOCKED)
        with patch("sova.runs.lifecycle.start_agent", start):
            result = await start_batch_run(["7", "8"], tmp_path)
        assert result["started"] is None
        assert [f["issue"] for f in result["failed"]] == ["7", "8"]


class TestRunCli:
    async def _run(
        self, tmp_path: Path, dispatch: AsyncMock | None = None, role_name: str | None = "developer", **kwargs: object
    ) -> AsyncMock:
        from sova.cli.commands.run import _run_workflow
        from sova.config.models import ProjectConfig
        from sova.roles.base import RoleResult

        role = MagicMock()
        role.name = "developer"
        if dispatch is None:
            dispatch = AsyncMock(return_value=(role, RoleResult(success=True, summary="done")))
        with (
            patch("sova.cli.commands.run.load_config", return_value=ProjectConfig()),
            patch("sova.adapters.create_adapter", return_value=MagicMock()),
            patch("sova.db.session.init_db", new=AsyncMock()),
            patch("sova.utils.logging.setup_logging"),
            patch("sova.roles.dispatcher.dispatch", dispatch),
            patch("sova.cli.commands.run._install_sigterm_handler"),
            patch("sova.cli.commands.run._persist_run_cost", new=AsyncMock()),
        ):
            await _run_workflow("7", project_dir=tmp_path, role_name=role_name, force=False, **kwargs)  # type: ignore[arg-type]
        return dispatch

    async def test_no_role_reaches_the_check_as_none_not_the_configured_default(self, tmp_path: Path) -> None:
        check = AsyncMock(return_value=None)
        with patch("sova.runs.validation.check_issue_suitability", check):
            await self._run(tmp_path, role_name=None)
        assert check.call_args.args[:2] == ("7", None)

    async def test_override_flag_reaches_the_execution_context(self, tmp_path: Path) -> None:
        dispatch = await self._run(tmp_path, override_suitability=True)
        assert dispatch.call_args.args[0].override_suitability is True

    @pytest.mark.parametrize("kwargs", [{"task_run_id": 3}, {"resume_run_id": 3}])
    async def test_dashboard_spawned_and_resumed_runs_are_not_rechecked(
        self, tmp_path: Path, kwargs: dict[str, int]
    ) -> None:
        check = AsyncMock(return_value=_BLOCKED)
        with (
            patch("sova.runs.validation.check_issue_suitability", check),
            patch("sova.cli.commands.run._load_checkpoint", new=AsyncMock(return_value={})),
        ):
            await self._run(tmp_path, **kwargs)
        check.assert_not_called()


class TestDeveloperStateGateOverride:
    """`override_suitability` lets the developer gate accept a human-only issue, and nothing else."""

    def _role(self) -> Any:
        from sova.roles.developer import DeveloperRole

        return DeveloperRole()

    def test_human_only_is_accepted_with_the_override(self) -> None:
        task = Task(id="7", title="t", state=TaskState.HUMAN_ONLY)
        assert self._role().validate_preconditions(task, override_suitability=True) is True


class TestFetchTaskStateGateOverride:
    """`FetchTaskStep` (the researcher pipeline's state gate) honours `override_suitability` like the developer."""

    async def _fetch(self, state: TaskState, **ctx_kwargs: Any) -> Any:
        from sova.core.context import ExecutionContext
        from sova.core.steps.fetch_task import FetchTaskStep

        adapter = MagicMock()
        adapter.get_task = AsyncMock(return_value=Task(id="7", title="t", state=state))
        ctx = ExecutionContext(
            project_dir=Path("/tmp"),
            config=MagicMock(),
            adapter=adapter,
            issue_number="7",
            allowed_input_states=frozenset({TaskState.TRIAGED}),
            **ctx_kwargs,
        )
        return await FetchTaskStep().execute(ctx)

    async def test_human_only_is_refused_without_the_override(self) -> None:
        result = await self._fetch(TaskState.HUMAN_ONLY)
        assert result.success is False

    async def test_force_still_bypasses_the_gate(self) -> None:
        assert (await self._fetch(TaskState.BACKLOG, force=True)).success is True


def _assert_not_enforced(start: AsyncMock) -> None:
    start.assert_awaited()
    kwargs = start.call_args.kwargs
    assert kwargs.get("enforce_suitability", False) is False
    assert kwargs.get("override_suitability", False) is False


class TestHumanOnlyOverrideConfirmText:
    """The override replaces the human-only label (the run moves the issue on), so both confirms must say so."""

    @pytest.mark.parametrize(
        "path",
        [
            "sova/dashboard/static/js/pages/agents/launch-modal.js",
            "sova/dashboard/static/js/pages/supervisor/drawer.js",
        ],
    )
    def test_confirm_warns_that_the_human_only_label_is_replaced(self, path: str) -> None:
        text = (Path(__file__).resolve().parent.parent / path).read_text(encoding="utf-8")
        assert "agent:human-only label is replaced once the run moves the issue on" in text
        assert "mode === 'human'" in text


class TestNonEnforcingCallers:
    async def test_resume_from_approval_does_not_enforce(self) -> None:

        # A developer run: a researcher's approval starts the developer afresh (TestApproveResearcherSpec).
        run = {"issue_number": "7", "role": "developer", "pr_number": None}
        start = AsyncMock(return_value={"run_id": 2})
        with (
            patch.object(agent_approval, "_claim_awaiting_approval", new=AsyncMock(return_value=(run, None))),
            patch.object(agent_approval, "_clear_handoff_for_issue"),
            patch("sova.runs.lifecycle.start_agent", start),
        ):
            result = await agent_approval.resume_from_approval(5)
        assert result["resumed_from"] == 5
        _assert_not_enforced(start)
