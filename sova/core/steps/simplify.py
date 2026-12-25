"""Step 5: Simplify. Code quality pass via Claude CLI."""

from __future__ import annotations

from sova.core.agent_dispatch import dispatch_command
from sova.core.context import BUDGET_SKIP_OPTIONAL_THRESHOLD, ExecutionContext
from sova.core.steps.base import BaseStep, GateCheckResult, StepResult
from sova.utils.logging import get_logger
from sova.utils.shell import run

log = get_logger(component="step.simplify")


class SimplifyStep(BaseStep):
    name = "simplify"
    TASK_TYPE = "simplify"
    requires_tools = True
    agent_outside_sandbox = True  # the recipe fetches the base branch first

    async def can_skip(self, ctx: ExecutionContext) -> bool:
        if self.name in ctx.completed_steps:
            return True
        if ctx.resource_remaining_fraction < BUDGET_SKIP_OPTIONAL_THRESHOLD:
            log.warning("step.simplify.budget_skip", fraction=ctx.resource_remaining_fraction)
            return True
        return False

    async def execute(self, ctx: ExecutionContext) -> StepResult:
        log.info("step.simplify", cwd=str(ctx.working_dir))

        try:
            result = await dispatch_command(
                self,
                "/simplify",
                model=ctx.resolved_model or ctx.config.agent.model,
                fallback_model=ctx.get_cli_fallback_model(),
                task_type=ctx.routing_task_type(self.TASK_TYPE),
                cwd=ctx.working_dir,
                max_budget_usd=ctx.config.agent.max_budget - ctx.cost_usd,
                timeout=ctx.config.agent.step_timeout,
                ctx=ctx,
            )
            ctx.add_usage(result)
            return StepResult(success=True, summary="Simplification pass completed", cost_usd=result.cost_usd)
        except RuntimeError as exc:
            return StepResult(success=False, summary="Simplification failed", error=str(exc))

    async def validate_output(self, ctx: ExecutionContext) -> GateCheckResult:
        """Gate: changes must still exist after simplification."""
        diff_result = await run("git", "diff", "--stat", "HEAD", cwd=ctx.working_dir)
        # Allow both staged and unstaged changes
        staged = await run("git", "diff", "--cached", "--stat", cwd=ctx.working_dir)
        has_changes = bool(
            (diff_result.success and diff_result.stdout.strip()) or (staged.success and staged.stdout.strip())
        )
        # Also check commits ahead of base
        log_result = await run("git", "log", f"{ctx.config.base_branch}..HEAD", "--oneline", cwd=ctx.working_dir)
        has_commits = bool(log_result.success and log_result.stdout.strip())
        # Also check for untracked new files: Claude often writes new modules without staging them.
        # git diff and git log are blind to untracked files, so they miss this case entirely.
        status_result = await run("git", "status", "--porcelain", cwd=ctx.working_dir)
        has_untracked = bool(
            status_result.success and any(line.startswith("??") for line in status_result.stdout.splitlines())
        )

        if has_changes or has_commits or has_untracked:
            return GateCheckResult(passed=True)
        return GateCheckResult(passed=False, reason="All changes were reverted during simplification")
