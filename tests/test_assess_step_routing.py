"""Tests for complexity-based model routing in AssessStep."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from sova.adapters.base import Task, TaskState
from sova.config.models import RolesConfig
from sova.core.context import ExecutionContext
from sova.core.steps.assess import AssessStep
from sova.llm.complexity import ComplexityTier, tier_timeout


@pytest.fixture
def mock_config() -> MagicMock:
    """Create a mock ProjectConfig."""
    config = MagicMock()
    config.github_repo = "owner/repo"
    config.github_user = "testuser"
    config.base_branch = "main"
    config.agent.max_budget = Decimal("10")
    config.roles = RolesConfig()
    config.llm.routing = {}
    return config


@pytest.fixture
def mock_adapter() -> AsyncMock:
    """Create a mock TaskAdapter."""
    adapter = AsyncMock()
    adapter.get_task = AsyncMock()
    adapter.get_state = AsyncMock(return_value=TaskState.RESEARCHED)
    return adapter


@pytest.fixture
def execution_context(mock_config: MagicMock, mock_adapter: AsyncMock, tmp_path: Path) -> ExecutionContext:
    """Create a test ExecutionContext."""
    return ExecutionContext(
        project_dir=tmp_path,
        config=mock_config,
        adapter=mock_adapter,
        issue_number="123",
        role="developer",
        run_label="test-run",
    )


class TestAssessStepComplexityRouting:
    """Tests for complexity assessment and model routing in AssessStep."""

    @pytest.mark.asyncio
    async def test_assess_explicit_complexity_floor_does_not_downgrade_epic(
        self, execution_context: ExecutionContext, mock_adapter: AsyncMock
    ) -> None:
        """Issue #1260 review finding #17/#1/#11: a bug-labelled, EPIC-strength
        body carrying triage's own coarse "moderate" assessment line must
        still route to the EPIC tier (and its longer step timeout), not be
        silently downgraded to MODERATE."""
        task = Task(
            id="123",
            title="Refactor entire pipeline",
            body=(
                "This requires a full rewrite spanning multiple systems with "
                "breaking changes across the whole API surface.\n\n"
                "## Triage Assessment\n**Complexity**: moderate\n"
            ),
            labels=["type: bug"],
            state=TaskState.RESEARCHED,
        )
        mock_adapter.get_task.return_value = task

        with patch("sova.core.steps.assess.find_pr_for_issue", new_callable=AsyncMock) as mock_find:
            mock_find.return_value = None

            step = AssessStep()
            result = await step.execute(execution_context)

            assert result.success
            assert execution_context.complexity == ComplexityTier.EPIC
            assert tier_timeout(execution_context.complexity, normal=2400, complex_tier=3600) == 3600

    @pytest.mark.asyncio
    async def test_assess_takes_researchs_tier_over_the_keyword_vote(
        self, execution_context: ExecutionContext, mock_adapter: AsyncMock
    ) -> None:
        """Issue #1373: triage said complex and the research text says "No migration", which the keyword heuristic
        reads as a migration; research's moderate is the tier, so the develop model is Sonnet, not Opus."""
        mock_adapter.get_task.return_value = Task(
            id="123",
            title="Store only a resumed run's own spend",
            body=(
                "## Triage Assessment\n**Complexity**: complex\n\n"
                "## Research\n\n**Issue**: Store only a resumed run's own spend\n**Complexity**: moderate\n\n"
                "None required. No migration, no backfill.\n"
            ),
            state=TaskState.RESEARCHED,
        )

        with patch("sova.core.steps.assess.find_pr_for_issue", new_callable=AsyncMock, return_value=None):
            result = await AssessStep().execute(execution_context)

        assert result.success
        assert (execution_context.complexity, execution_context.complexity_source) == (
            ComplexityTier.MODERATE,
            "research",
        )
        assert execution_context.resolved_model == "sonnet"

    @pytest.mark.asyncio
    async def test_can_skip_reruns_when_routing_state_missing(self, execution_context: ExecutionContext) -> None:
        """AssessStep re-runs when routing state is missing on resume."""
        step = AssessStep()
        execution_context.completed_steps = frozenset({"assess"})
        execution_context.resolved_model = None
        execution_context.model_selection_reason = None

        # Should NOT skip when routing state is missing
        can_skip = await step.can_skip(execution_context)
        assert not can_skip

    @pytest.mark.asyncio
    async def test_can_skip_allows_when_routing_state_present(self, execution_context: ExecutionContext) -> None:
        """AssessStep skips when routing state exists on resume."""
        step = AssessStep()
        execution_context.completed_steps = frozenset({"assess"})
        execution_context.resolved_model = "sonnet"
        execution_context.model_selection_reason = "complexity:moderate->sonnet"

        # Should skip when routing state is present
        can_skip = await step.can_skip(execution_context)
        assert can_skip
