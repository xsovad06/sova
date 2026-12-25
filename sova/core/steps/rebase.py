"""Step: Rebase. Rebase feature branch onto latest base, resolving conflicts via LLM."""

from __future__ import annotations

import asyncio
from pathlib import Path

from sova.core.context import ExecutionContext
from sova.core.steps.base import BaseStep, GateCheckResult, StepResult
from sova.git.operations import rebase_with_conflict_resolution
from sova.git.worktree import ensure_claude_artifacts
from sova.utils.logging import get_logger
from sova.utils.shell import run

log = get_logger(component="step.rebase")


class RebaseStep(BaseStep):
    name = "rebase"
    max_retries = 0

    async def execute(self, ctx: ExecutionContext) -> StepResult:
        log.info("step.rebase", branch=ctx.branch_name, base=ctx.base_branch)

        try:
            result, cost = await rebase_with_conflict_resolution(
                ctx.base_branch,
                cwd=ctx.working_dir,
                project_dir=ctx.project_dir,
                run_config=ctx.config,
                model=ctx.config.agent.model,
                max_budget_usd=ctx.config.agent.max_budget - ctx.cost_usd,
            )
        except RuntimeError as exc:
            return StepResult(success=False, summary="Rebase failed", error=str(exc))

        ctx.add_cost(cost)

        if result.success:
            if ctx.project_dir and ctx.working_dir != ctx.project_dir:
                await asyncio.to_thread(ensure_claude_artifacts, ctx.project_dir, ctx.working_dir)
            summary = f"Rebased onto {ctx.base_branch}"
            if result.conflicts_resolved:
                summary += f" ({result.conflicts_resolved} conflicts resolved)"
            return StepResult(success=True, summary=summary, cost_usd=cost)

        return StepResult(success=False, summary="Rebase failed", error=result.error)

    async def validate_output(self, ctx: ExecutionContext) -> GateCheckResult:
        """Gate: no rebase-in-progress markers should remain.

        Uses ``git rev-parse --git-dir`` to locate the actual git directory,
        which may differ from ``.git`` in worktrees (where ``.git`` is a file).
        """
        result = await run("git", "rev-parse", "--git-dir", cwd=ctx.working_dir)
        if not result.success:
            return GateCheckResult(passed=False, reason="Cannot determine git directory")

        git_dir = Path(result.stdout.strip())
        if not git_dir.is_absolute():
            git_dir = ctx.working_dir / git_dir

        rebase_dir = git_dir / "rebase-merge"
        rebase_apply = git_dir / "rebase-apply"
        if rebase_dir.exists() or rebase_apply.exists():
            return GateCheckResult(passed=False, reason="Rebase still in progress")
        return GateCheckResult(passed=True)

    async def can_skip(self, ctx: ExecutionContext) -> bool:
        return self.name in ctx.completed_steps
