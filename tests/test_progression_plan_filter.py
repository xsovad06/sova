"""Tests for plan filtering in TaskProgressionEngine.evaluate_all()."""

from __future__ import annotations

import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from sova.adapters.base import Task, TaskState
from sova.config.models import ProjectConfig, SupervisorConfig
from sova.supervisor.planner import PlannedAction, PlanResult
from sova.supervisor.progression import (
    BlockReason,
    ProgressionAction,
    ProgressionDecision,
    TaskProgressionEngine,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _task(
    issue_id: int,
    state: TaskState = TaskState.RESEARCHED,
    labels: list[str] | None = None,
) -> Task:
    return Task(
        id=str(issue_id),
        title=f"Issue #{issue_id}",
        body="",
        state=state,
        labels=labels or [],
    )


def _make_engine(
    config: SupervisorConfig | None = None,
    max_parallel_agents: int = 2,
) -> TaskProgressionEngine:
    supervisor_cfg = config or SupervisorConfig(auto_develop=True, auto_research=True, auto_integrate=True)
    cfg = ProjectConfig(supervisor=supervisor_cfg, max_parallel_agents=max_parallel_agents)
    return TaskProgressionEngine(
        config=cfg,
        adapter=AsyncMock(),
        project_dir=Path(tempfile.mkdtemp()),
        session_factory=MagicMock(),
    )


def _decision(
    issue: int,
    action: ProgressionAction,
    reason: str = "",
    blocked_by: tuple[BlockReason, ...] = (),
    pr_number: int | None = None,
) -> ProgressionDecision:
    return ProgressionDecision(
        issue_number=issue,
        action=action,
        reason=reason,
        blocked_by=blocked_by,
        pr_number=pr_number,
    )


# ---------------------------------------------------------------------------
# Plan filtering tests (unit-level: test the filtering logic directly)
# ---------------------------------------------------------------------------


class TestPlanFiltering:
    """Test the plan filtering logic that runs at the end of evaluate_all()."""

    async def _evaluate_with_plan(
        self,
        decisions: list[ProgressionDecision],
        plan: PlanResult | None,
    ) -> list[ProgressionDecision]:
        """Run evaluate_all with mocked internals, returning filtered decisions."""
        issue_ids_list = sorted(d.issue_number for d in decisions)
        engine = _make_engine(
            SupervisorConfig(
                auto_develop=True,
                auto_research=True,
                auto_integrate=True,
                task_queue=issue_ids_list,
            ),
            max_parallel_agents=10,
        )

        # Mock all the internals so evaluate_all just returns our decisions
        with (
            patch("sova.supervisor.progression.check_github_rate_limit_gate", return_value=None),
            patch("sova.supervisor.progression.build_dependency_graph", new_callable=AsyncMock) as mock_graph,
            patch("sova.supervisor.progression.check_memory_pressure_gate", return_value=None),
            patch("sova.supervisor.progression.check_ci_budget_gate", new_callable=AsyncMock, return_value=None),
            patch("sova.supervisor.progression.get_alive_count", new_callable=AsyncMock, return_value=0),
        ):
            # Build a mock graph that returns our tasks
            graph = MagicMock()
            issue_ids = {d.issue_number for d in decisions}
            graph.nodes = issue_ids
            graph.get_task.side_effect = lambda nid: _task(nid)
            mock_graph.return_value = graph

            # Mock _evaluate_single to return our pre-built decisions
            decision_map = {d.issue_number: d for d in decisions}
            engine._evaluate_single = AsyncMock(side_effect=lambda issue, *args, **kwargs: decision_map[issue])

            return await engine.evaluate_all(plan=plan)

    async def test_plan_preserves_wait_decisions(self) -> None:
        decisions = [
            _decision(1, ProgressionAction.WAIT, "no transition"),
            _decision(2, ProgressionAction.CHECKPOINT_NEEDED, "needs approval"),
        ]
        plan = PlanResult(
            reasoning="empty plan",
            actions=(),
        )
        result = await self._evaluate_with_plan(decisions, plan=plan)
        actions = {d.issue_number: d.action for d in result}
        assert actions[1] == ProgressionAction.WAIT
        assert actions[2] == ProgressionAction.CHECKPOINT_NEEDED

    async def test_action_type_mismatch_filters_out(self) -> None:
        decisions = [
            _decision(1, ProgressionAction.SPAWN_RESEARCHER, "triaged"),
        ]
        plan = PlanResult(
            reasoning="approve developer for issue 1",
            actions=(PlannedAction(action="spawn_developer", issue=1, priority=1, reason="dev"),),
        )
        result = await self._evaluate_with_plan(decisions, plan=plan)
        assert result[0].action == ProgressionAction.WAIT
        assert "spawn_researcher" in result[0].reason

    async def test_plan_about_other_issues_does_not_stall_the_fleet(self) -> None:
        """A plan naming only issues the engine never offered must not veto everything.

        Observed in production: the engine had #777 spawn_developer ready while
        the planner approved address_review on #935, an issue outside the
        evaluated set. Every ready action was filtered to WAIT and the project
        idled through every cycle.
        """
        decisions = [
            _decision(777, ProgressionAction.SPAWN_DEVELOPER, "ready"),
            _decision(913, ProgressionAction.SPAWN_RESEARCHER, "triaged"),
        ]
        plan = PlanResult(
            reasoning="address review on an issue the engine did not offer",
            actions=(PlannedAction(action="spawn_address_review", issue=935, priority=1, reason="pr"),),
        )
        result = await self._evaluate_with_plan(decisions, plan=plan)
        actions = {d.issue_number: d.action for d in result}
        assert actions[777] == ProgressionAction.SPAWN_DEVELOPER
        assert actions[913] == ProgressionAction.SPAWN_RESEARCHER

    async def test_plan_preserves_pr_number_on_filtered(self) -> None:
        decisions = [
            _decision(1, ProgressionAction.SPAWN_INTEGRATE, "merge", pr_number=100),
        ]
        plan = PlanResult(reasoning="defer merge", actions=())
        result = await self._evaluate_with_plan(decisions, plan=plan)
        assert result[0].pr_number == 100
        assert result[0].action == ProgressionAction.WAIT


# ---------------------------------------------------------------------------
# Supervisor service plan reasoning tests
# ---------------------------------------------------------------------------
