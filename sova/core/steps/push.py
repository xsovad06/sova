"""Step 6: Push. Push branch to remote after validating."""

from __future__ import annotations

from sova.core.context import BUDGET_SKIP_HOOKS_THRESHOLD, ExecutionContext
from sova.core.steps.base import BaseStep, GateCheckResult, StepResult
from sova.git import operations as git_ops
from sova.git.branch import base_refs
from sova.git.operations import DivergenceCheck, DivergenceStatus
from sova.utils.logging import get_logger
from sova.utils.retry import retry_async
from sova.utils.shell import run

log = get_logger(component="step.push")

_MAX_LOGGED_DROPPED_COMMITS = 20
_PUSH_ATTEMPTS = 2


class _RemoteMovedError(Exception):
    """The remote branch moved between a rejected force push and its retry. Not a RuntimeError, so never retried."""


def _capped_commit_list(dropped: list[str]) -> list[str]:
    """Cap a dropped-commit list before it reaches a log line or feed event.

    A significantly diverged branch can produce an unbounded commit list;
    this mirrors the truncation convention used elsewhere for log payloads
    (e.g. agent output tail capping).
    """
    if len(dropped) <= _MAX_LOGGED_DROPPED_COMMITS:
        return dropped
    remaining = len(dropped) - _MAX_LOGGED_DROPPED_COMMITS
    return [*dropped[:_MAX_LOGGED_DROPPED_COMMITS], f"... and {remaining} more"]


class PushStep(BaseStep):
    name = "push"
    max_retries = 1

    async def execute(self, ctx: ExecutionContext) -> StepResult:
        log.info("step.push", branch=ctx.branch_name, cwd=str(ctx.working_dir))

        if not ctx.branch_name:
            return StepResult(success=False, summary="Push failed", error="Cannot push: branch_name is empty")

        # The dollar budget only: wall-clock or call-count pressure must never skip the pre-push hook and push code that
        # failed validation. The same threshold as CommitStep's.
        no_verify = ctx.budget_remaining_fraction < BUDGET_SKIP_HOOKS_THRESHOLD
        if no_verify:
            log.warning("step.push.budget_skip_hooks", fraction=ctx.budget_remaining_fraction)

        # A rejected push is tried again only when it was a forced one and the fresh lease is still the one the first
        # attempt saw: then the rejection was transient. A lease that moved means somebody landed a commit in between,
        # and a new force would be satisfied by that very commit and discard it, so it must surface as an error. For the
        # same reason a rejected plain push never becomes a forced one
        # (docs/architecture/branch-force-push-reachability.md).
        leases: list[str | None] = []  # the lease each attempt observed, the first one included
        forced = False

        async def _attempt() -> DivergenceCheck | None:
            nonlocal forced
            force, lease_sha, divergence = await self._resolve_force(ctx)
            if leases and lease_sha != leases[0]:
                raise _RemoteMovedError(
                    f"origin/{ctx.branch_name} moved during push retry "
                    f"({leases[0]} -> {lease_sha}); refusing to force-push over a concurrent writer"
                )
            leases.append(lease_sha)
            forced = force
            await self._push(ctx, force=force, lease_sha=lease_sha, no_verify=no_verify)
            return divergence if force else None

        def _log_retry(_attempt: int, exc: BaseException, _delay: float) -> None:
            log.warning("step.push.rejected_retrying", branch=ctx.branch_name, error=str(exc)[:200])

        try:
            divergence = await retry_async(
                _attempt,
                attempts=_PUSH_ATTEMPTS,
                base_delay=0,
                retry_on=RuntimeError,
                retry_if=lambda exc: forced and git_ops.is_push_rejection(str(exc)),
                on_retry=_log_retry,
            )
        except (RuntimeError, _RemoteMovedError) as exc:
            return StepResult(success=False, summary="Push failed", error=str(exc))

        # Only announce dropped commits once the push has actually taken
        # effect: emitting on the decision instead of the outcome would
        # report discards for a push a concurrent writer just rejected.
        if divergence is not None:
            await self._log_dropped_commits(ctx, divergence)
        return StepResult(success=True, summary=f"Pushed {ctx.branch_name}")

    async def _resolve_force(self, ctx: ExecutionContext) -> tuple[bool, str | None, DivergenceCheck | None]:
        """Decide whether this push needs --force-with-lease.

        Only a confirmed divergence forces, and always with a lease SHA, so a concurrent writer is never overwritten. An
        absent remote ref or a failed check means a plain push. Logs nothing: that must wait until the push has
        succeeded.
        """
        divergence = await git_ops.check_branch_divergence(ctx.branch_name, cwd=ctx.working_dir)
        if divergence.status != DivergenceStatus.DIVERGED:
            return False, None, None

        return True, divergence.remote_sha, divergence

    async def _push(self, ctx: ExecutionContext, *, force: bool, lease_sha: str | None, no_verify: bool) -> None:
        await git_ops.push(
            ctx.branch_name,
            force=force,
            lease_sha=lease_sha,
            set_upstream=True,
            cwd=ctx.working_dir,
            no_verify=no_verify,
            github_user=ctx.config.github_user,
            config=ctx.config,
        )

    async def _log_dropped_commits(self, ctx: ExecutionContext, divergence: DivergenceCheck) -> None:
        dropped: list[str] = []
        if divergence.remote_sha and divergence.head_sha:
            dropped = await git_ops.list_dropped_commits(
                divergence.head_sha, divergence.remote_sha, cwd=ctx.working_dir
            )

        log.warning(
            "step.push.force_with_lease",
            branch=ctx.branch_name,
            remote_sha=divergence.remote_sha,
            head_sha=divergence.head_sha,
            dropped_commits=_capped_commit_list(dropped),
        )

        from sova.work.feed import FeedEventSeverity, emit_safe

        emit_safe(
            f"Force-pushing {ctx.branch_name}",
            severity=FeedEventSeverity.warning if dropped else FeedEventSeverity.info,
            detail=(
                f"{len(dropped)} remote commit(s) not reachable from local HEAD will be discarded: "
                + "; ".join(_capped_commit_list(dropped))
                if dropped
                else "Remote branch diverged from local HEAD; no commits are being discarded."
            ),
            category="agent",
            metadata={
                "issue": ctx.issue_number,
                "branch": ctx.branch_name,
                "remote_sha": divergence.remote_sha,
                "head_sha": divergence.head_sha,
                "dropped_commit_count": len(dropped),
            },
        )

    async def validate_output(self, ctx: ExecutionContext) -> GateCheckResult:
        """Gate: branch must have commits ahead of base."""
        base = await base_refs(ctx.working_dir, ctx.base_branch)
        result = await run("git", "rev-list", "--count", "HEAD", "--not", *base, cwd=ctx.working_dir)
        if not result.success:
            return GateCheckResult(passed=False, reason="Failed to count commits ahead of base")

        try:
            count = int(result.stdout.strip() or "0")
        except ValueError:
            return GateCheckResult(passed=False, reason=f"Unexpected rev-list output: {result.stdout[:100]}")
        if count == 0:
            return GateCheckResult(passed=False, reason="No commits ahead of base branch")
        return GateCheckResult(passed=True)
