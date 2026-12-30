"""Tests for sova.core.steps.base.resolve_fix_attempt_route: the escalation
decision ValidateStep and MonitorCIStep's fix loops share (issue #780)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock

from sova.config.models import AgentConfig, LLMConfig, ProjectConfig
from sova.core.context import ExecutionContext
from sova.core.steps.base import resolve_fix_attempt_route


def _ctx(
    tmp_path: Path, *, routing: dict[str, str] | None = None, agent_model: str = "claude-opus-4-6"
) -> ExecutionContext:
    cfg = ProjectConfig(
        llm=LLMConfig(routing=routing or {}, resolve_tier_aliases=False),
        agent=AgentConfig(model=agent_model),
    )
    return ExecutionContext(
        project_dir=tmp_path,
        config=cfg,
        adapter=AsyncMock(),
        issue_number="1",
        role="developer",
        run_label="test",
    )


class TestResolveFixAttemptRoute:
    def test_attempt_one_carries_the_routed_task_type(self, tmp_path: Path) -> None:
        ctx = _ctx(tmp_path, routing={"validate": "haiku"})

        model, task_type = resolve_fix_attempt_route(ctx, "validate", 1)

        assert model == "claude-opus-4-6"
        assert task_type == "validate"
        assert ctx.step_model_selection_reason is None
