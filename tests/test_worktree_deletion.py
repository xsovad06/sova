"""Tests for worktree deletion handling (issue #838)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from sova.config.models import ProjectConfig
from sova.core.context import ExecutionContext
from sova.core.steps.base import BaseStep, GateCheckResult, StepResult
from sova.core.workflow import WorkflowEngine


@pytest.fixture
def mock_adapter() -> MagicMock:
    """Create a mock TaskAdapter for tests."""
    adapter = MagicMock()
    adapter.repo = "test/repo"
    return adapter


async def _setup_git_repo(tmp_path: Path) -> ProjectConfig:
    """Initialize a git repo with minimal config and return loaded config."""
    from sova.config.loader import load_config
    from sova.utils.shell import run

    await run("git", "init", cwd=tmp_path)
    await run("git", "config", "user.email", "test@example.com", cwd=tmp_path)
    await run("git", "config", "user.name", "Test User", cwd=tmp_path)

    (tmp_path / "sova.toml").write_text("github_repo = 'test/repo'\n")
    return load_config(tmp_path)


class TestGateCheckTimeout:
    """Test that gate checks run within the step timeout scope."""

    @pytest.fixture
    async def ctx(self, tmp_path: Path, mock_adapter: MagicMock) -> ExecutionContext:
        cfg = await _setup_git_repo(tmp_path)
        return ExecutionContext(
            project_dir=tmp_path,
            config=cfg,
            adapter=mock_adapter,
            issue_number="123",
            role="developer",
        )

    async def test_gate_check_times_out(self, ctx: ExecutionContext) -> None:
        """When validate_output hangs, it times out instead of blocking forever."""

        class SlowGateStep(BaseStep):
            name = "slow_gate"

            async def execute(self, ctx: ExecutionContext) -> StepResult:
                return StepResult(success=True, summary="Executed")

            async def validate_output(self, ctx: ExecutionContext) -> GateCheckResult:
                # Hang indefinitely
                await asyncio.sleep(1000)
                return GateCheckResult(passed=True)

        # Set a very short timeout
        with patch.object(WorkflowEngine, "_step_timeout", return_value=0.1):
            engine = WorkflowEngine(steps=[SlowGateStep()], ctx=ctx)
            result = await engine.run()

        assert result.success is False
        assert result.steps_failed == 1


pytestmark = pytest.mark.usefixtures("migrated_db_from_template")
