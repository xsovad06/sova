"""Step 2: Assess. Verify the issue is ready for development.

Refuses an issue that is not in the "Researched" state, so no agent starts on an underspecified one.

An open PR of the issue is adopted into ctx.pr_number and ctx.branch_name, so no duplicate PR is made. That does NOT
switch to the address-review pipeline: DeveloperRole picks the variant before any step runs, from the --pr given at
spawn time.
"""

from __future__ import annotations

from sova.adapters.base import TaskState
from sova.core.context import ExecutionContext
from sova.core.issue_tier import resolve_issue_tier
from sova.core.steps.base import BaseStep, StepResult
from sova.git.operations import DivergenceStatus, check_branch_divergence
from sova.git.pr import find_pr_for_issue, get_pr_branch
from sova.llm.client import resolve_model
from sova.utils.logging import get_logger

log = get_logger(component="step.assess")

_READY_STATES = frozenset({TaskState.RESEARCHED, TaskState.IN_PROGRESS})


class AssessStep(BaseStep):
    name = "assess"
    no_artifact = True

    async def execute(self, ctx: ExecutionContext) -> StepResult:
        unenforceable_budget = self._check_unenforceable_codex_budget(ctx)
        if unenforceable_budget is not None:
            return unenforceable_budget

        if ctx.branch_name:
            if ctx.worktree_dir:
                diverged = await self._check_divergence(ctx)
                if diverged is not None:
                    return diverged
            else:
                # working_dir falls back to project_dir without a worktree (a resumed run whose worktree is gone). The
                # check would then compare the PR branch with the main checkout's HEAD, so skip it rather than guess.
                log.warning(
                    "step.assess.divergence_check_skipped_no_worktree",
                    issue=ctx.issue_number,
                    branch=ctx.branch_name,
                )

        task = await ctx.adapter.get_task(ctx.issue_number)
        ctx.task = task
        state = await ctx.adapter.get_state(ctx.issue_number)

        # The spec's or research's tier, else the keyword heuristic's (sova.core.issue_tier): the same answer the
        # Work board's spec card and the launch modal show for this issue.
        resolved_tier = resolve_issue_tier(
            ctx.issue_number,
            title=task.title,
            body=task.body,
            labels=task.labels,
            project_dir=ctx.project_dir,
            log_unrated=True,
        )
        complexity = resolved_tier.tier
        ctx.complexity = complexity
        ctx.complexity_source = resolved_tier.source.value

        resolved = resolve_model(
            role=ctx.role,
            roles_config=ctx.config.roles,
            complexity=complexity,
            llm_config=ctx.config.llm,
            agent_model=ctx.config.agent.model,
        )
        if resolved:
            ctx.resolved_model, ctx.model_selection_reason = resolved
        else:
            # Fallback to default model when no complexity-based routing applies
            ctx.resolved_model = ctx.config.agent.model
            ctx.model_selection_reason = "default (no complexity override)"

        log.info(
            "step.assess.model_routing",
            issue=ctx.issue_number,
            complexity=complexity.value,
            complexity_source=ctx.complexity_source,
            model=ctx.resolved_model,
            reason=ctx.model_selection_reason,
        )

        log.info("step.assess", issue=ctx.issue_number, tracker_state=state, complexity=complexity.value)

        if state not in _READY_STATES:
            return StepResult(
                success=False,
                summary=f"Issue #{ctx.issue_number} is in {state} state, not ready for development",
                error=f"Issue must be in {', '.join(_READY_STATES)} state (current: {state})",
            )

        if not ctx.pr_number and not ctx.force:
            existing_pr = await find_pr_for_issue(
                ctx.issue_number,
                repo=ctx.repo,
                github_user=ctx.config.github_user,
            )
            if existing_pr:
                log.info(
                    "step.assess.adopting_existing_pr",
                    issue=ctx.issue_number,
                    pr=existing_pr.number,
                )
                ctx.pr_number = existing_pr.number
                branch = existing_pr.branch or await get_pr_branch(
                    existing_pr.number,
                    repo=ctx.repo,
                    github_user=ctx.config.github_user,
                )
                if branch:
                    ctx.branch_name = branch
                return StepResult(
                    success=True,
                    summary=(
                        f"Adopted existing PR #{existing_pr.number} for issue #{ctx.issue_number} "
                        "(address-review pipeline)"
                    ),
                )

        return StepResult(success=True, summary=f"Issue #{ctx.issue_number} is in {state} state")

    @staticmethod
    def _check_unenforceable_codex_budget(ctx: ExecutionContext) -> StepResult | None:
        """Fail fast when ``agent.runtime = "codex"`` cannot enforce a budget cap.

        ``CodexRuntime.spawn()`` refuses for the same reason, but only in the first tool-using step, after the worktree
        and the baseline were set up. ``agent.max_budget`` is always positive, so that refusal is certain.
        """
        if ctx.config.agent.runtime != "codex" or ctx.config.codex.allow_unenforced_budget:
            return None
        return StepResult(
            success=False,
            summary="Codex runtime cannot enforce a budget cap",
            error=(
                "sova_configuration_error: Codex CLI cannot enforce a budget cap "
                f"(configured agent.max_budget=${ctx.config.agent.max_budget}); set "
                "codex.allow_unenforced_budget = true to run Codex with cost unbounded"
            ),
        )

    async def _check_divergence(self, ctx: ExecutionContext) -> StepResult | None:
        """Fail fast when local HEAD has diverged from origin/{branch}.

        Somebody else pushed to the branch, so developing on top of it would waste the step. Only a confirmed divergence
        fails the run; recovery is left to a person or the supervisor.
        """
        divergence = await check_branch_divergence(ctx.branch_name, cwd=ctx.working_dir)
        if divergence.status != DivergenceStatus.DIVERGED:
            return None

        log.warning(
            "step.assess.branch_diverged",
            issue=ctx.issue_number,
            branch=ctx.branch_name,
            remote_sha=divergence.remote_sha,
            head_sha=divergence.head_sha,
        )
        return StepResult(
            success=False,
            summary=f"Branch {ctx.branch_name} has diverged from origin",
            error=(
                f"Local HEAD ({divergence.head_sha}) is not a descendant of "
                f"origin/{ctx.branch_name} ({divergence.remote_sha}). Another push has moved "
                "the remote branch; rebase or resolve manually before continuing."
            ),
        )

    async def can_skip(self, ctx: ExecutionContext) -> bool:
        # Re-run assessment if routing state is missing on resume (unless force/no-issue)
        if ctx.resolved_model is None and not (ctx.force or not ctx.has_issue):
            return False
        return self.name in ctx.completed_steps or ctx.force or not ctx.has_issue
