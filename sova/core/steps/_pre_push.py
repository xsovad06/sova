"""Git state shared by the steps that review and fix a branch before its first push.

Every fix ends up inside the branch's own commits, so the first push carries no fix-on-fix commit.
"""

from __future__ import annotations

from sova.core.context import ExecutionContext
from sova.core.steps._commit_fold import (
    _head_sha,
    _resolve_base_ref,
    _status_or_none,
    amend_branch_tip,
    fold_fix_into_branch,
    has_unresolved_marker_commits,
)
from sova.core.steps.commit import is_agent_artifact
from sova.core.steps.rearrange_commits import RearrangeCommitsStep
from sova.git.artifact_exclusions import RUNTIME_STATE_PATHS
from sova.utils.logging import get_logger
from sova.utils.shell import run

log = get_logger(component="step._pre_push")


async def _edited_tracked_files(ctx: ExecutionContext) -> list[str] | None:
    """Tracked files that differ from HEAD, staged or not; None when git could not list them."""
    diff = await run(
        "git", "-c", "core.quotePath=false", "diff", "--name-only", "--no-renames", "-z", "HEAD", cwd=ctx.working_dir
    )
    if not diff.success:
        log.warning("step.pre_push.edited_files_unreadable", stderr=diff.stderr[:200])
        return None
    return [name for name in diff.stdout.split("\0") if name]


async def has_tracked_changes(ctx: ExecutionContext) -> bool:
    """True when a tracked file differs from HEAD, SOVA's own runtime state aside (no fold commits it).

    An unreadable worktree counts as changed.
    """
    names = await _edited_tracked_files(ctx)
    return names is None or any(not name.startswith(RUNTIME_STATE_PATHS) for name in names)


async def abort_interrupted_operation(ctx: ExecutionContext) -> str:
    """Abort a rebase or merge a stopped run left half done. Returns why it could not, or ""."""
    aborted, _, _ = await RearrangeCommitsStep._abort_in_progress(ctx.working_dir)
    return "an interrupted git operation could not be aborted" if aborted is False else ""


async def own_agent_files(ctx: ExecutionContext) -> frozenset[str] | None:
    """Files in an agent folder the branch has to carry, SOVA's own runtime state aside.

    Those are the edited ones git tracks (a rules document), since the mirror never writes over a tracked file, and
    the ones SOVA's render changed (``ctx.rendered_paths``), which may be new. Those can include a file with no pending
    change, or one that is gone: use the set only to filter the changes git reports, never as pathspecs. None when git
    could not list the edits: a caller must not go on as if there were none.
    """
    names = await _edited_tracked_files(ctx)
    if names is None:
        return None
    return frozenset(
        n for n in {*names, *ctx.rendered_paths} if is_agent_artifact(n) and not n.startswith(RUNTIME_STATE_PATHS)
    )


async def settle_branch(ctx: ExecutionContext) -> str:
    """Fold every pending edit and marker commit into the branch's own commits. Returns why it could not, or "".

    An edit no single commit can take cleanly goes into the branch tip.
    """
    cwd = ctx.working_dir
    if reason := await abort_interrupted_operation(ctx):
        return reason
    status = await _status_or_none(cwd)
    if status is None:
        return "git status failed"
    own_files = await own_agent_files(ctx)
    if own_files is None:
        return "the edited files in agent folders could not be listed"
    pending = any(path in own_files or not is_agent_artifact(path) for path in status.changed)
    if not pending and not await has_unresolved_marker_commits(cwd, ctx.base_branch):
        return ""
    if await fold_fix_into_branch(cwd, ctx.base_branch, own_files):
        return ""
    log.warning("step.pre_push.fold_failed", branch=ctx.branch_name, fallback="amend the branch tip")
    amended = await amend_branch_tip(ctx, own_files)
    if not amended.success:
        return amended.error or amended.summary
    if await has_unresolved_marker_commits(cwd, ctx.base_branch):
        return "a fixup commit could not be folded into the branch"
    return ""


async def unwind_to(ctx: ExecutionContext, sha: str) -> str:
    """Turn every commit made on top of *sha* back into staged changes, for the next fold.

    Covers a commit the fix agent made itself and the partial work a timeout committed, also on top of a tip it
    rewrote. A rewrite that added no commit (a finished fold) is left alone. Returns why the commits could not be
    unwound, or "".
    """
    cwd = ctx.working_dir
    if not sha or await _head_sha(cwd) == sha:
        return ""
    ancestry = await run("git", "merge-base", "--is-ancestor", sha, "HEAD", cwd=cwd)
    if ancestry.returncode == 1:
        added = await _added_commits(ctx, sha)
        if added is None:
            return f"the rewritten branch could not be compared with {sha[:12]}"
        if not added:
            return ""
    elif not ancestry.success:
        return f"the history since {sha[:12]} could not be read"
    log.info("step.pre_push.commits_unwound", to=sha[:12])
    reset = await run("git", "reset", "--soft", sha, cwd=cwd)
    if not reset.success:
        log.warning("step.pre_push.unwind_failed", to=sha[:12], stderr=reset.stderr[:200])
        return f"the commits on top of {sha[:12]} could not be unwound"
    return ""


async def _added_commits(ctx: ExecutionContext, sha: str) -> bool | None:
    """Whether the rewritten branch holds more commits than it did at *sha*, on the same merge base.

    False when it holds no more. None when git cannot tell, or when the merge base moved: a reset to *sha* would
    then pull the base's own changes into the branch.
    """
    cwd = ctx.working_dir
    base_ref = await _resolve_base_ref(cwd, ctx.base_branch)
    if base_ref is None:
        return None
    counts, bases = [], []
    for tip in (sha, "HEAD"):
        count = await run("git", "rev-list", "--count", f"{base_ref}..{tip}", cwd=cwd)
        base = await run("git", "merge-base", base_ref, tip, cwd=cwd)
        if not (count.success and base.success and count.stdout.strip().isdigit()):
            return None
        counts.append(int(count.stdout))
        bases.append(base.stdout.strip())
    if counts[1] <= counts[0]:
        return False
    return True if bases[0] == bases[1] else None
