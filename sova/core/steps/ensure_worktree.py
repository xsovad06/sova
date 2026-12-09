"""Step: Ensure worktree exists for the address-review pipeline.

Unlike WorktreeStep (which creates a new branch), this step verifies that
a worktree exists for an already-existing PR branch and creates one if missing.
Before the rebase and every edit after it, the chosen worktree must hold the PR's
branch, carry commits ahead of the base and hold the pushed PR head
(``sova.git.pr_checkout``, issue #1666). A clean checkout strictly behind that head
is fast-forwarded; nothing else is ever changed to make a worktree pass.
"""

from __future__ import annotations

from pathlib import Path

from sova.core.context import ExecutionContext
from sova.core.steps.base import BaseStep, GateCheckResult, StepResult
from sova.git.pr_checkout import (
    PRCheckout,
    PRCheckoutCheck,
    check_pr_checkout,
    current_branch,
    free_worktree_id,
    verify_checkout,
)
from sova.git.worktree import WORKTREE_DIR, create_worktree, find_worktree_by_branch
from sova.utils.logging import get_logger
from sova.utils.shell import run

log = get_logger(component="step.ensure_worktree")


def _is_project_dir(path: Path | None, project_dir: Path) -> bool:
    """Return True if *path* resolves to *project_dir* (not isolated)."""
    if path is None:
        return False
    try:
        return path.resolve() == project_dir.resolve()
    except OSError:
        return False


def _is_isolated(path: Path | None, project_dir: Path) -> bool:
    """Return True if *path* is an existing directory other than *project_dir*."""
    return path is not None and path.exists() and not _is_project_dir(path, project_dir)


async def _worktree_id(ctx: ExecutionContext) -> str:
    """The directory name for a new worktree on ``ctx.branch_name``, or ``""`` when none is free.

    Tried in order: the issue number, the PR, the branch name. A directory holding another branch (another PR
    on the same issue) or a leftover directory is skipped, since ``create_worktree()`` would force-remove it.
    """
    candidates: list[str] = []
    if ctx.has_issue:
        candidates.append(ctx.issue_number.lstrip("#").strip())
    if ctx.pr_number:
        candidates.append(f"pr-{ctx.pr_number}")
    candidates.append(ctx.branch_name.replace("/", "-").replace(" ", "-")[:50])
    return await free_worktree_id(ctx.project_dir, ctx.branch_name, candidates)


async def _check(ctx: ExecutionContext, worktree: Path) -> PRCheckoutCheck:
    return await check_pr_checkout(worktree, ctx.branch_name, ctx.base_branch, pr_head=True)


async def _verify(ctx: ExecutionContext, worktree: Path, check: PRCheckoutCheck | None = None) -> PRCheckoutCheck:
    """The checkout state of *worktree*, after fast-forwarding a clean one that is strictly behind the PR head."""
    return await verify_checkout(worktree, ctx.branch_name, ctx.base_branch, check)


def _refuse(ctx: ExecutionContext, check: PRCheckoutCheck) -> StepResult:
    """Fail before any rebase or edit; the worktree is left exactly as it is."""
    log.error("step.ensure_worktree.refused", state=check.state.value, reason=check.reason, pr=ctx.pr_number)
    pr = f"PR #{ctx.pr_number}" if ctx.pr_number else f"branch {ctx.branch_name}"
    return StepResult(
        success=False,
        summary=f"Worktree is not checked out on {pr}",
        error=f"{check.reason}. SOVA does not reset or discard a worktree: fix the checkout by hand and retry.",
    )


class EnsureWorktreeStep(BaseStep):
    name = "ensure_worktree"

    def __init__(self) -> None:
        super().__init__()
        # can_skip()'s check, reused by the execute() right after it so a resume fetches the PR head once.
        self._skip_check: tuple[Path, PRCheckoutCheck] | None = None

    def _take_skip_check(self, worktree: Path) -> PRCheckoutCheck | None:
        cached, self._skip_check = self._skip_check, None
        if cached is not None and cached[0] == worktree:
            return cached[1]
        return None

    async def execute(self, ctx: ExecutionContext) -> StepResult:
        if not ctx.branch_name:
            return StepResult(
                success=False,
                summary="No branch name available",
                error="EnsureWorktreeStep requires branch_name to be set (from PR metadata or handoff)",
            )

        if _is_isolated(ctx.worktree_dir, ctx.project_dir):
            check = await _verify(ctx, ctx.worktree_dir, self._take_skip_check(ctx.worktree_dir))
            if check.ready:
                return StepResult(success=True, summary=f"Worktree already exists at {ctx.worktree_dir}")
            if check.state is not PRCheckout.OTHER_BRANCH:
                return _refuse(ctx, check)
            # It holds another branch (another PR on the same issue): leave it untouched and use this PR's own.
            log.warning(
                "step.ensure_worktree.other_branch",
                path=str(ctx.worktree_dir),
                branch=ctx.branch_name,
                reason=check.reason,
            )
        ctx.worktree_dir = None

        wt_path: Path | None = None
        try:
            found = await find_worktree_by_branch(ctx.branch_name, cwd=ctx.project_dir)
            if found is not None and not _is_project_dir(found, ctx.project_dir):
                wt_path = found
                log.info("step.ensure_worktree.found", branch=ctx.branch_name, path=str(found))
        except (RuntimeError, OSError):
            log.debug("step.ensure_worktree.lookup_failed", branch=ctx.branch_name, exc_info=True)

        summary = f"Found existing worktree at {wt_path}"
        if wt_path is None:
            wt_path, summary = await self._new_worktree(ctx)
            if wt_path is None:
                return summary

        check = await _verify(ctx, wt_path)
        if not check.ready:
            return _refuse(ctx, check)
        ctx.worktree_dir = wt_path
        return StepResult(success=True, summary=summary)

    async def _new_worktree(self, ctx: ExecutionContext) -> tuple[Path, str] | tuple[None, StepResult]:
        """A worktree for ``ctx.branch_name`` in a free directory, or the failure to return.

        A directory already on the branch (a lookup by branch failed to find it) is used as it is: creating over
        it would force-remove it, uncommitted work included.
        """
        wt_id = await _worktree_id(ctx)
        if not wt_id:
            return None, StepResult(
                success=False,
                summary="Cannot determine worktree ID",
                error=(
                    f"No valid and free worktree ID: issue={ctx.issue_number}, pr={ctx.pr_number}, "
                    f"branch={ctx.branch_name}. SOVA does not remove a directory holding another branch."
                ),
            )

        existing = ctx.project_dir / WORKTREE_DIR / wt_id
        if existing.exists() and await current_branch(existing) == ctx.branch_name:
            log.info("step.ensure_worktree.reused", wt_id=wt_id, path=str(existing))
            return existing, f"Found existing worktree at {existing}"

        base_branch = await self._resolve_base_branch(ctx.branch_name, ctx.project_dir)
        try:
            info = await create_worktree(
                issue_id=wt_id,
                branch=ctx.branch_name,
                base_branch=base_branch,
                project_dir=ctx.project_dir,
            )
        except RuntimeError as exc:
            return None, StepResult(success=False, summary="Failed to create worktree", error=str(exc))
        log.info("step.ensure_worktree.created", wt_id=wt_id, path=str(info.path))
        return info.path, f"Created worktree at {info.path}"

    async def validate_output(self, ctx: ExecutionContext) -> GateCheckResult:
        if ctx.worktree_dir and ctx.worktree_dir.exists() and not _is_project_dir(ctx.worktree_dir, ctx.project_dir):
            return GateCheckResult(passed=True)
        return GateCheckResult(passed=False, reason="Worktree directory does not exist or is the project root")

    async def can_skip(self, ctx: ExecutionContext) -> bool:
        # A resumed run's checkpoint worktree may hold another branch by now: only a verified one is done.
        if not ctx.branch_name or not _is_isolated(ctx.worktree_dir, ctx.project_dir):
            return False
        check = await _check(ctx, ctx.worktree_dir)
        if not check.ready:
            # Only a refusal is reused by the execute() right after: a READY answer that was skipped on must not
            # outlive this call, or a later execute() on the same path would trust it without a fresh check.
            self._skip_check = (ctx.worktree_dir, check)
        return check.ready

    @staticmethod
    async def _resolve_base_branch(branch_name: str, project_dir: Path) -> str:
        """Resolve a verified local or remote ref for the PR branch.

        Checks local branch first, then remote tracking branch. Falls back
        to the branch name itself (which create_worktree handles via
        git worktree add <path> <branch> for existing branches).
        """
        result = await run("git", "rev-parse", "--verify", branch_name, cwd=project_dir)
        if result.success:
            return branch_name

        result = await run("git", "rev-parse", "--verify", f"origin/{branch_name}", cwd=project_dir)
        if result.success:
            return f"origin/{branch_name}"

        return branch_name
