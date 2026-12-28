"""Developer role: implement features and fixes via TDD workflow.

Enforces Gate 3: only picks up RESEARCHED or IN_PROGRESS issues.
Uses the full developer step pipeline via the WorkflowEngine.

Two pipeline variants:
- Development pipeline: full TDD cycle, ends with handoff to Reviewer
- Address-review pipeline: fix review findings, ends with handoff to user
"""

from __future__ import annotations

from pathlib import Path

from sova.adapters.base import Task, TaskState
from sova.core.context import ExecutionContext
from sova.core.state import TaskStatus
from sova.core.steps import (
    build_configured_pipeline,
    get_address_review_step_names,
    get_developer_step_names,
    get_developer_steps,
)
from sova.core.steps.base import BaseStep
from sova.core.steps.create_worktree import start_fresh_after_closed_pr
from sova.core.steps.post_review_summary import post_pre_push_summary
from sova.core.workflow import WorkflowEngine
from sova.git.operations import get_pr_branch
from sova.git.pr import PROpenState, get_pr_open_state
from sova.git.worktree import find_worktree_by_branch
from sova.roles.base import AgentRole, RoleResult, TaskAssessment
from sova.supervisor.labels import is_on_hold
from sova.utils.logging import get_logger

log = get_logger(component="role.developer")


def _pipeline_config_error(exc: ValueError) -> RoleResult:
    """Turn an invalid [pipelines] config into a failed run instead of a crash."""
    log.error("developer.pipeline_config_invalid", error=str(exc), exc_info=True)
    return RoleResult(success=False, summary="Invalid pipeline configuration", error=str(exc))


_ADDRESS_REVIEW_BLOCKED_STATES = frozenset({TaskState.DONE, TaskState.HUMAN_ONLY})


def _address_review_blocked_by(task: Task) -> str | None:
    """Why an open PR's review must not be addressed for this issue, or None when it may be."""
    if task.state in _ADDRESS_REVIEW_BLOCKED_STATES:
        return str(task.state)
    if is_on_hold(task.labels or []):
        return "on hold"
    return None


class DeveloperRole(AgentRole):
    name = "developer"
    description = "Develop features and fixes using TDD workflow"
    allowed_input_states = frozenset({TaskState.RESEARCHED, TaskState.IN_PROGRESS, TaskState.IN_REVIEW})
    output_state = TaskState.IN_REVIEW
    creates_own_task_run = True

    async def assess_task(self, task: Task) -> TaskAssessment:
        return TaskAssessment(
            suitability="ready",
            confidence=0.7,
            reasoning="Task is ready for development.",
            estimated_complexity="moderate",
            suggested_role="developer",
        )

    def get_steps(self) -> list[BaseStep]:
        """Return the built-in pipeline.

        execute() builds from ctx.config.pipelines instead, so this reflects
        the default only and is not the pipeline a configured run executes.
        """
        return get_developer_steps()

    async def execute(self, ctx: ExecutionContext) -> RoleResult:
        # Address-review mode: respawned to fix reviewer findings.
        # Use pr_number (set by handoff) as primary signal: task.state is
        # unreliable because the dashboard may transition it before we read it.
        if ctx.pr_number and await self._pr_not_open(ctx):
            log.info(
                "developer.pr_not_open",
                issue=ctx.issue_number,
                pr=ctx.pr_number,
                message=f"PR #{ctx.pr_number} is merged or closed: dropped the PR number, running development",
            )
            start_fresh_after_closed_pr(ctx, ctx.pr_number)
        if ctx.pr_number:
            # Gate 3 guards starting development, not addressing an open PR's review:
            # a PR opened outside the pipeline, or one only "Part of" its issue, leaves
            # the issue triaged, and the gate would refuse the run before it read the PR.
            # A narrower check still refuses an issue a human closed off from agents.
            if ctx.has_issue and not ctx.force:
                task = await ctx.adapter.get_task(ctx.issue_number)
                if (reason := _address_review_blocked_by(task)) is not None:
                    return RoleResult(
                        success=False,
                        summary=f"Issue #{ctx.issue_number} is closed off from address-review",
                        error=f"Gate 3: PR #{ctx.pr_number} is open but the issue is {reason}. Use --force to bypass.",
                    )
            return await self._execute_address_review(ctx)

        if ctx.has_issue:
            task = await ctx.adapter.get_task(ctx.issue_number)

            if not self.validate_preconditions(task, force=ctx.force, override_suitability=ctx.override_suitability):
                return RoleResult(
                    success=False,
                    summary=f"Issue #{ctx.issue_number} not ready for development",
                    error=f"Gate 3: issue must be in researched, in_progress, or in_review state "
                    f"(current: {task.state}). Run triage and research first, "
                    f"or use --force to bypass.",
                )

        return await self._execute_development(ctx)

    async def _pr_not_open(self, ctx: ExecutionContext) -> bool:
        """True only when GitHub confirms ctx.pr_number is no longer open (merged or closed).

        A merged PR must not route the run into address-review. An unconfirmed state (no repo, lookup
        failure) is not "not open", so routing stays as it was.
        """
        if not ctx.repo:
            return False
        state = await get_pr_open_state(ctx.pr_number, repo=ctx.repo, github_user=ctx.config.github_user)
        return state is PROpenState.NOT_OPEN

    async def _execute_development(self, ctx: ExecutionContext) -> RoleResult:
        log.info("developer.start", label=ctx.display_label)

        # Build before the state transition: a misconfigured [pipelines] section
        # must not leave the issue stuck in IN_PROGRESS with no agent running.
        try:
            steps = build_configured_pipeline(get_developer_step_names(), ctx.config.pipelines.developer)
        except ValueError as exc:
            return _pipeline_config_error(exc)

        if ctx.has_issue:
            await ctx.adapter.transition_state(ctx.issue_number, TaskState.IN_PROGRESS)

        engine = WorkflowEngine(steps=steps, ctx=ctx)
        workflow_result = await engine.run()

        if workflow_result.success:
            log.info("developer.done", label=ctx.display_label)
            return RoleResult(
                success=True,
                summary=f"{ctx.display_label} developed, PR created, handed off to Reviewer",
                output_state=TaskState.IN_REVIEW,
            )

        if workflow_result.final_status == TaskStatus.AWAITING_APPROVAL:
            # A step stopped the run in a handoff: paused, not failed.
            log.info("developer.awaiting_approval", label=ctx.display_label)
            return RoleResult(
                success=False,
                summary=f"{ctx.display_label} awaiting the operator after a handoff",
                awaiting_approval=True,
            )

        log.error("developer.failed", label=ctx.display_label, error=workflow_result.error)
        return RoleResult(
            success=False,
            summary=f"Development failed at step: {workflow_result.final_status}",
            error=workflow_result.error,
        )

    async def _execute_address_review(self, ctx: ExecutionContext) -> RoleResult:
        try:
            await self._discover_address_review_context(ctx)
        except RuntimeError as exc:
            log.error("developer.address_review.discovery_failed", error=str(exc), exc_info=True)
            return RoleResult(success=False, summary="Address-review context discovery failed", error=str(exc))

        log.info(
            "developer.address_review.start",
            issue=ctx.issue_number,
            pr=ctx.pr_number,
            branch=ctx.branch_name,
            worktree=ctx.worktree_dir,
        )

        try:
            steps = build_configured_pipeline(get_address_review_step_names(), ctx.config.pipelines.address_review)
        except ValueError as exc:
            return _pipeline_config_error(exc)

        ctx.pipeline_variant = "address_review"
        if "develop" in ctx.completed_steps:
            # A developer run stopped after its PR opened. Its address_review fixed the pre-push review, not the PR's,
            # unless a later address cycle of this run already finished its own.
            # The same goes for every step the two pipelines share: the developer run's push did not push these fixes.
            if not ctx.address_fix_done:
                ctx.completed_steps -= {step.name for step in steps}
            await post_pre_push_summary(ctx)
        engine = WorkflowEngine(steps=steps, ctx=ctx)
        workflow_result = await engine.run()

        if workflow_result.success:
            log.info("developer.address_review.done", label=ctx.display_label)
            return RoleResult(
                success=True,
                summary=f"Review findings addressed for PR #{ctx.pr_number}, handed off for re-review",
                output_state=TaskState.IN_REVIEW,
            )

        log.error("developer.address_review.failed", label=ctx.display_label, error=workflow_result.error)
        return RoleResult(
            success=False,
            summary=f"Address review failed at step: {workflow_result.final_status}",
            error=workflow_result.error,
        )

    async def _discover_address_review_context(self, ctx: ExecutionContext) -> None:
        """Self-discover branch_name and worktree_dir when missing.

        The auto-handoff chain (developer -> reviewer -> developer) may not
        propagate branch_name, leaving the address-review pipeline unable to
        find the feature branch. Look it up from the PR's headRefName and
        check for an existing worktree.
        """
        if not ctx.branch_name and ctx.pr_number:
            try:
                branch = await get_pr_branch(
                    ctx.pr_number,
                    repo=ctx.repo,
                    github_user=ctx.config.github_user,
                )
                if branch:
                    ctx.branch_name = branch
                    log.info("developer.discovered_branch", branch=branch, pr=ctx.pr_number)
            except (RuntimeError, OSError):
                log.warning("developer.branch_discovery_failed", exc_info=True)

        if ctx.worktree_dir is None:
            wt_base = ctx.project_dir / ".claude" / "worktrees"
            candidates: list[Path] = []
            if ctx.has_issue:
                issue_num = ctx.issue_number.lstrip("#").strip()
                candidates.append(wt_base / issue_num)
            if ctx.pr_number:
                candidates.append(wt_base / f"pr-{ctx.pr_number}")
            for candidate in candidates:
                if candidate.exists():
                    ctx.worktree_dir = candidate
                    log.info("developer.discovered_worktree", path=str(candidate))
                    break

        if ctx.worktree_dir is None and ctx.branch_name:
            try:
                wt_path = await find_worktree_by_branch(ctx.branch_name, cwd=ctx.project_dir)
                if wt_path is not None and wt_path.resolve() != ctx.project_dir.resolve():
                    ctx.worktree_dir = wt_path
                    log.info("developer.discovered_worktree_by_branch", branch=ctx.branch_name, path=str(wt_path))
            except (RuntimeError, OSError):
                log.debug("developer.branch_worktree_lookup_failed", exc_info=True)

        if not ctx.branch_name:
            raise RuntimeError(
                f"Cannot resolve branch_name for address-review pipeline (pr={ctx.pr_number}, issue={ctx.issue_number})"
            )
