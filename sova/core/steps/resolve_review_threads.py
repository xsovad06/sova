"""Step: Resolve review threads (reply to and resolve the addressed threads, post the address summary after push).

Runs directly after ``push`` and before CI, never waits on CI (it reads the head's CI state only to state it in
the summary) and calls no LLM. A pushed fix is
what answers a finding, not a green build: ``resolve_next_action()`` ranks ``ci_failed`` above every
thread and verdict rule, so resolving early cannot make a red PR look ready, and putting the step
ahead of ``monitor_ci`` means a CI timeout can no longer strand the threads or the cycle record. The replies,
resolutions and summary go through ``sova.adapters.review_threads``, the same helpers ``sova finish-address`` uses.
"""

from __future__ import annotations

from sova.adapters.review_threads import finish_address_cycle
from sova.core.context import ExecutionContext
from sova.core.steps.base import BaseStep, GateCheckResult, StepResult
from sova.git.head_ci import read_head_ci_state
from sova.utils.gh import resolve_gh_env
from sova.utils.logging import get_logger
from sova.utils.shell import run

log = get_logger(component="step.resolve_review_threads")


async def _local_head(ctx: ExecutionContext) -> str | None:
    """The worktree's HEAD, or None when it cannot be read.

    A pruned or never-created ``working_dir`` makes the spawn itself raise (FileNotFoundError on the
    cwd), which would abort the step entirely. The commit anchor is cosmetic for the summary, so the
    caller degrades to an unanchored one instead of losing the cycle.
    """
    try:
        head = await run("git", "rev-parse", "HEAD", cwd=ctx.working_dir)
    except OSError:
        log.warning("step.resolve_review_threads.head_lookup_failed", cwd=str(ctx.working_dir), exc_info=True)
        return None
    return (head.stdout.strip() or None) if head.success else None


async def _remote_tip(ctx: ExecutionContext) -> str | None:
    """The tip of the PR branch on origin, or None when it cannot be determined."""
    if not ctx.branch_name:
        return None
    try:
        # The same identity push() authenticates as; a bare ls-remote on a private HTTPS remote can fail or
        # use another account's credentials, which would read as "not moved" and strand every thread.
        github_user = ctx.config.github_user
        env = await resolve_gh_env(github_user) if github_user else None
        result = await run("git", "ls-remote", "origin", f"refs/heads/{ctx.branch_name}", cwd=ctx.working_dir, env=env)
    except OSError:
        log.warning("step.resolve_review_threads.remote_lookup_failed", exc_info=True)
        return None
    if not result.success:
        log.warning("step.resolve_review_threads.remote_lookup_failed", stderr=result.stderr[:200])
        return None
    fields = result.stdout.split()
    return fields[0] if fields else None


async def _content_changed(ctx: ExecutionContext, base: str) -> bool:
    """True when HEAD's tree differs from the cycle base's tree. A failed lookup counts as unchanged.

    ``rearrange_commits`` runs between ``address_review`` and ``push`` and can reword, squash or re-sign
    commits, which gives HEAD a new SHA over the identical tree. Only a different tree shows a fix landed.
    """
    try:
        result = await run("git", "diff", "--quiet", base, "HEAD", cwd=ctx.working_dir)
    except OSError:
        log.warning("step.resolve_review_threads.diff_failed", exc_info=True)
        return False
    # git diff --quiet: 0 = identical, 1 = differs, anything else = the comparison itself failed.
    return result.returncode == 1


async def _head_moved(ctx: ExecutionContext, head_sha: str | None) -> bool:
    """True when this cycle's fixes are on the remote branch: HEAD's content left the cycle's base and origin has it.

    A successful ``push`` is not proof, because pushing an unchanged branch also succeeds. Only a HEAD that
    differs from the one ``address_review`` started from, whose tree differs too (a history rewrite alone
    changes the SHA but no code), and that the remote branch now points at, shows the cycle's fixes were
    published. A rebase before ``address_review`` is already part of the base.
    """
    base = ctx.address_cycle_base_head
    if not head_sha or not base or head_sha == base:
        return False
    if not await _content_changed(ctx, base):
        return False
    return await _remote_tip(ctx) == head_sha


async def _ci_line(ctx: ExecutionContext, head_sha: str | None) -> str | None:
    """The summary's sentence on the pushed head's CI state at posting time, or None when the head is unknown.

    Called only for a head the remote branch points at (``_head_moved``), the verified head of the cycle.
    """
    if not head_sha:
        return None
    try:
        state = await read_head_ci_state(head_sha, repo=ctx.repo, github_user=ctx.config.github_user)
    except Exception:  # noqa: BLE001 (the CI line is informational; the summary must still post)
        log.warning("step.resolve_review_threads.ci_state_failed", exc_info=True)
        return None
    return state.describe(head_sha)


async def finish_cycle_for_context(ctx: ExecutionContext) -> StepResult:
    """Map the pipeline's context onto the shared ``finish_address_cycle()`` helper.

    Shared by ``ResolveReviewThreadsStep`` (right after ``push``) and ``ResolveExternalReviewsStep``, which
    runs it as a fallback for a persisted ``[pipelines] address_review`` override that predates this step.
    """
    if ctx.pipeline_variant != "address_review":
        # A non-default configured pipeline can include this step outside the address-review pipeline;
        # posting sova-addressed there would let review history count a cycle that never ran the
        # address-review flow and could mark an older verdict as addressed.
        return StepResult(success=True, summary="Not an address-review run")
    if ctx.pr_number is None:
        return StepResult(success=True, summary="No PR to resolve review threads for")
    if not ctx.address_cycle_recorded:
        # A resume that skipped address_review with no persisted record (a run that predates the record):
        # an empty summary here would claim "no findings were pending" over fixes made before the resume.
        log.info("step.resolve_review_threads.no_cycle_recorded", pr=ctx.pr_number)
        return StepResult(success=True, summary="No address cycle recorded; nothing to resolve")

    log.info("step.resolve_review_threads", pr=ctx.pr_number, threads=len(ctx.addressed_review_thread_ids))

    head_sha = await _local_head(ctx)
    head_moved = await _head_moved(ctx, head_sha)
    if not head_moved:
        log.info("step.resolve_review_threads.head_unmoved", pr=ctx.pr_number, head=(head_sha or "")[:7])

    result = await finish_address_cycle(
        adapter=ctx.adapter,
        repo=ctx.repo,
        pr_number=ctx.pr_number,
        github_user=ctx.config.github_user,
        head_sha=head_sha,
        head_moved=head_moved,
        thread_ids=list(ctx.addressed_review_thread_ids),
        findings=list(ctx.addressed_review_findings),
        summary_already_posted=ctx.address_summary_posted,
        # A summary an earlier attempt posted is not posted again, so its CI line is never read. An unmoved
        # head was never pushed, so it is no verified PR head: its "No changes were pushed" summary states no CI.
        ci_line=None if ctx.address_summary_posted or not head_moved else await _ci_line(ctx, head_sha),
    )
    if result.summary_posted:
        ctx.address_summary_posted = True
    return StepResult(success=result.success, summary=result.summary)


class ResolveReviewThreadsStep(BaseStep):
    name = "resolve_review_threads"
    max_retries = 0

    async def execute(self, ctx: ExecutionContext) -> StepResult:
        return await finish_cycle_for_context(ctx)

    async def validate_output(self, ctx: ExecutionContext) -> GateCheckResult:
        return GateCheckResult(passed=True)

    async def can_skip(self, ctx: ExecutionContext) -> bool:
        if self.name in ctx.completed_steps:
            return True
        return not ctx.pr_number
