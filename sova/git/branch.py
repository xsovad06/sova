"""Branch management, commit, and push operations."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING

from sova.git.artifact_exclusions import (
    RUNTIME_STATE_PATHS,
    STASH_EXCLUDED_PATHS,
    unstage_command,
)
from sova.git.safety import unstage_suspicious_files
from sova.git.untracked_collisions import (
    clear_conflicting_runtime_files,
    runtime_stash_pathspecs,
    set_aside_conflicting_specs,
    stage_all_except,
    staged_removals,
)
from sova.utils.env import scrub_check_env
from sova.utils.gh import resolve_gh_env
from sova.utils.logging import get_logger
from sova.utils.shell import run, run_checked, subprocess_error

if TYPE_CHECKING:
    from sova.config.models import ProjectConfig

log = get_logger(component="git.branch")

_NO_REMOTE_REF_MARKERS = ("couldn't find remote ref",)
# Deliberately excludes the bare word "rejected": a push can be refused for
# reasons unrelated to divergence (a pre-receive hook declining it for
# secret scanning or branch protection commonly phrases its message with
# "rejected" too), and misclassifying that as a fast-forward/lease conflict
# would trigger a wasted divergence re-check and an unwarranted retry. Each
# remaining marker is specific to git's own fast-forward/lease rejection
# phrasing, including the untagged "contains work" hint git emits for a
# plain non-fast-forward rejection alongside the "(fetch first)" annotation.
_REJECTION_MARKERS = (
    "non-fast-forward",
    "fetch first",
    "stale info",
    "updates were rejected because the remote contains work",
)


async def base_refs(cwd: Path, base_branch: str) -> tuple[str, ...]:
    """The local base and ``origin/<base>``, whichever exist: ``HEAD --not <refs>`` is what the branch itself added.

    Either one alone can miss commits: a rebase onto ``origin/<base>`` leaves the local base behind, and a local base
    a branch was cut from can hold commits that were never pushed.
    """
    refs = (f"refs/heads/{base_branch}", f"refs/remotes/origin/{base_branch}")
    try:
        found = await run("git", "for-each-ref", "--format=%(refname)", *refs, cwd=cwd)
    except OSError:
        return (base_branch,)
    existing = found.stdout.splitlines() if found.success else []
    # Without either, git's own error for the plain name is what the caller's next command reports.
    return tuple(ref for ref in refs if ref in existing) or (base_branch,)


async def fork_point(cwd: Path, base_branch: str) -> str:
    """The newest commit the branch shares with its base, local or on origin. "" when git finds none."""
    try:
        found = await run("git", "merge-base", "HEAD", *await base_refs(cwd, base_branch), cwd=cwd)
    except OSError:
        return ""
    return found.stdout.strip() if found.success else ""


async def get_current_branch(cwd: Path | None = None) -> str:
    """Get the name of the currently checked-out branch."""
    result = await run("git", "rev-parse", "--abbrev-ref", "HEAD", cwd=cwd)
    if not result.success:
        raise RuntimeError(f"Failed to get current branch: {result.stderr[:200]}")
    return result.stdout.strip()


async def create_branch(name: str, base: str, cwd: Path | None = None) -> None:
    """Create a new branch from a base branch."""
    log.info("git.create_branch", name=name, base=base)
    await run_checked("git", "checkout", base, cwd=cwd)
    await run_checked("git", "checkout", "-b", name, cwd=cwd)


async def _restore_stash(stashed: bool, cwd: Path | None = None) -> None:
    """Pop the stash if we stashed earlier; log a warning on failure."""
    if not stashed:
        return
    pop_result = await run("git", "stash", "pop", cwd=cwd)
    if not pop_result.success:
        log.warning("git.sync_branch.stash_pop_failed", stderr=(pop_result.stderr or "")[:200])


async def sync_branch(branch: str, cwd: Path | None = None) -> None:
    """Fetch from origin and reset the local base branch to match origin.

    Stashes the operator's uncommitted changes before checkout and restores them
    after, leaving SOVA's own runtime files (database, log, agent state) in
    place: stashing the live database out from under the running process is
    destructive. A failed stash raises before checkout, since the reset below
    would otherwise run over unstashed work.

    Resets with ``git reset --keep`` instead of pull because this only targets
    the base branch (e.g. main) which should always match origin. ``--keep``
    rather than ``--hard``: it aborts instead of discarding a local change to a
    tracked file that origin also changed.

    An untracked runtime file that origin tracks is cleared first (``.sova/``) or reported by name (anything
    else), and an untracked spec that origin tracks is deleted when identical or moved to
    ``.sova/displaced-specs/`` when it differs, so neither the reset nor the stash pop can collide with it.
    """
    log.info("git.sync_branch", branch=branch)
    await run_checked("git", "fetch", "origin", branch, cwd=cwd)

    # Unstage the excluded paths first (contents stay on disk): see unstage_command().
    unstage = await run(*unstage_command(STASH_EXCLUDED_PATHS), cwd=cwd)
    if not unstage.success:
        log.warning("git.sync_branch.unstage_failed", stderr=(unstage.stderr or "")[:200])

    # Untracked files the target ref also tracks would abort the checkout or reset (runtime files, which stay out of
    # the stash) or the stash pop (specs, which go into it). Clear them now; nothing is stashed yet if this raises.
    await clear_conflicting_runtime_files(f"origin/{branch}", cwd)
    await set_aside_conflicting_specs(f"origin/{branch}", cwd)

    stash_cmd = ("git", "stash", "--include-untracked", "--", *await runtime_stash_pathspecs(STASH_EXCLUDED_PATHS, cwd))
    stash_result = await run(*stash_cmd, cwd=cwd)
    if not stash_result.success:
        raise subprocess_error(stash_cmd, stash_result)
    stashed = "No local changes to save" not in stash_result.stdout

    checkout_result = await run("git", "checkout", branch, cwd=cwd)
    if not checkout_result.success:
        stderr = checkout_result.stderr
        if "already used by worktree" in stderr:
            # Branch is actively checked out in the primary worktree (not a
            # stale worktree). Update the local ref directly via fetch refspec
            # so downstream rebase/merge ops see an up-to-date local branch.
            log.warning("git.sync_branch.active_worktree", branch=branch)
            fetch_ref = await run("git", "fetch", "origin", f"{branch}:{branch}", cwd=cwd)
            if not fetch_ref.success:
                # Non-fast-forward or other failure: local ref stays as-is but
                # origin/{branch} was updated by the first fetch, which is
                # sufficient for rebase steps that target origin/{branch}.
                log.warning("git.sync_branch.ref_update_failed", branch=branch, stderr=(fetch_ref.stderr or "")[:200])
            await _restore_stash(stashed, cwd)
            return

        if "already checked out" in stderr:
            from sova.git.worktree import resolve_worktree_conflict

            log.warning("git.sync_branch.worktree_conflict", branch=branch)
            try:
                await resolve_worktree_conflict(branch, cwd=cwd)
            except RuntimeError as exc:
                log.warning("git.sync_branch.resolve_failed", branch=branch, error=str(exc))
                fetch_ref = await run("git", "fetch", "origin", f"{branch}:{branch}", cwd=cwd)
                if not fetch_ref.success:
                    stderr = (fetch_ref.stderr or "")[:200]
                    log.warning("git.sync_branch.ref_update_failed", branch=branch, stderr=stderr)
                await _restore_stash(stashed, cwd)
                return
            checkout_result = await run("git", "checkout", branch, cwd=cwd)

        if not checkout_result.success:
            await _restore_stash(stashed, cwd)
            raise subprocess_error(
                ("git", "checkout", branch),
                checkout_result,
            )

    try:
        await run_checked("git", "reset", "--keep", f"origin/{branch}", cwd=cwd)
    except RuntimeError:
        await _restore_stash(stashed, cwd)
        raise

    await _restore_stash(stashed, cwd)


async def rebase(base: str, cwd: Path | None = None) -> None:
    """Rebase the current branch onto a base branch."""
    log.info("git.rebase", base=base)
    await run_checked("git", "rebase", base, cwd=cwd)


async def commit(
    message: str,
    files: list[str] | None = None,
    cwd: Path | None = None,
    no_verify: bool = False,
    config: ProjectConfig | None = None,
    leave_untracked: tuple[str, ...] = (),
) -> None:
    """Stage files and create a commit.

    *config* is the caller's project config, which the pre-commit hook's pytest worker cap is read from.
    *leave_untracked* names untracked, non-ignored files (relative to *cwd*) a whole-tree commit leaves out.
    """
    log.info("git.commit", message=message[:80])

    if files:
        await run_checked("git", "add", *files, cwd=cwd)
    else:
        # Never SOVA's runtime state (the live database can hold credentials, and `mcp_secret` is one), whether or
        # not `sova install` wrote ignore rules for it. The rest of `.claude/` (specs) is staged.
        replaced = await staged_removals(cwd) if leave_untracked else frozenset()
        extra = tuple(f":(exclude,literal){path}" for path in leave_untracked if path not in replaced)
        await stage_all_except(RUNTIME_STATE_PATHS, cwd, extra=extra)

    scan = await unstage_suspicious_files(cwd)
    if not scan.checked:
        raise RuntimeError("Cannot verify staged files are free of suspicious paths; refusing to commit")
    bad = scan.unstaged + scan.still_staged
    if bad:
        raise RuntimeError(f"Refusing to commit suspicious files: {', '.join(bad)}")

    args = ["git", "commit", "-m", message]
    if no_verify:
        args.append("--no-verify")
    # The project's pre-commit hook runs here: keep the orchestrator's database URL out of it.
    await run_checked(*args, cwd=cwd, env=scrub_check_env(config=config, quiet=True))


async def push(
    branch: str,
    *,
    force: bool = False,
    lease_sha: str | None = None,
    set_upstream: bool = False,
    cwd: Path | None = None,
    no_verify: bool = False,
    github_user: str | None = None,
    config: ProjectConfig | None = None,
) -> None:
    """Push a branch to origin.

    When ``force`` is set and ``lease_sha`` is provided, pushes with
    ``--force-with-lease=<branch>:<lease_sha>`` so a concurrent writer that
    has moved origin past the observed SHA causes the push to be refused
    instead of silently overwritten. Without a ``lease_sha``, falls back to
    a bare ``--force-with-lease``.

    When *github_user* is given, resolves its GH_TOKEN via ``resolve_gh_env``
    and passes it as the subprocess env, so the actual push authenticates as
    the same identity ``check_push_permission()`` preflighted in SyncStep
    (relevant for HTTPS remotes using gh's git-credential helper, which
    honors GH_TOKEN; a no-op for SSH remotes and CLI invocations that don't
    already carry a matching GH_TOKEN in the ambient env otherwise).
    """
    if not branch:
        raise RuntimeError("Cannot push: branch name is empty")

    log.info("git.push", branch=branch, force=force, lease_sha=lease_sha)

    args = ["git", "push", "origin", branch]
    if force:
        if lease_sha:
            args.append(f"--force-with-lease={branch}:{lease_sha}")
        else:
            args.append("--force-with-lease")
    if set_upstream:
        args.insert(2, "-u")
    if no_verify:
        args.append("--no-verify")

    try:
        env = await resolve_gh_env(github_user) if github_user else None
    except OSError:
        # gh not installed: fall back to the ambient env rather than
        # blocking a push that could still succeed via an independently
        # configured HTTPS credential helper or SSH key. Callers only
        # catch RuntimeError from this function, so an uncaught OSError
        # here would crash the step instead of falling through to git's
        # own auth.
        log.debug("git.push_gh_env_resolve_failed", branch=branch, exc_info=True)
        env = None
    # The project's pre-push hook runs here: keep the orchestrator's database URL out of it
    # (scrubs the resolved GH_TOKEN env when there is one, the ambient env otherwise).
    await run_checked(*args, cwd=cwd, env=scrub_check_env(env, config=config, quiet=True))


class DivergenceStatus(StrEnum):
    """Result of comparing local HEAD against a branch's fetched remote tip."""

    NO_REMOTE_REF = "no_remote_ref"
    ANCESTOR = "ancestor"
    DIVERGED = "diverged"
    ERROR = "error"


@dataclass
class DivergenceCheck:
    """Outcome of :func:`check_branch_divergence`."""

    status: DivergenceStatus
    remote_sha: str | None = None
    head_sha: str | None = None
    detail: str = ""


def is_push_rejection(detail: str) -> bool:
    """Whether a push failure message describes a non-fast-forward rejection.

    Git phrases this differently across versions and push types (a plain
    non-fast-forward rejection vs. a force-with-lease "stale info" refusal),
    so this matches case-insensitively against a set of known substrings
    rather than one exact phrase.
    """
    lower = detail.lower()
    return any(marker in lower for marker in _REJECTION_MARKERS)


async def check_branch_divergence(branch: str, cwd: Path | None = None) -> DivergenceCheck:
    """Check whether local HEAD is a descendant of origin/{branch}.

    Fetches the branch fresh rather than trusting a possibly-stale
    remote-tracking ref, then asks ``merge-base --is-ancestor`` whether the
    fetched remote tip is reachable from HEAD. Used to decide whether a push
    needs ``--force-with-lease`` (:class:`~sova.core.steps.push.PushStep`)
    and to fail a doomed run early instead of discovering the conflict at
    push time (:class:`~sova.core.steps.assess.AssessStep`).

    The comparison is always against HEAD directly, not the branch ref, so
    this is well-defined even in a detached-HEAD worktree.
    """
    fetch_result = await run("git", "fetch", "origin", branch, cwd=cwd)
    if not fetch_result.success:
        stderr_lower = fetch_result.stderr.lower()
        if any(marker in stderr_lower for marker in _NO_REMOTE_REF_MARKERS):
            return DivergenceCheck(status=DivergenceStatus.NO_REMOTE_REF)
        log.warning(
            "git.check_branch_divergence.fetch_failed",
            branch=branch,
            stderr=fetch_result.stderr[:200],
        )
        return DivergenceCheck(status=DivergenceStatus.ERROR, detail=fetch_result.stderr[:200])

    remote_sha_result, head_sha_result = await asyncio.gather(
        run("git", "rev-parse", "FETCH_HEAD", cwd=cwd),
        run("git", "rev-parse", "HEAD", cwd=cwd),
    )
    if not remote_sha_result.success or not head_sha_result.success:
        log.warning("git.check_branch_divergence.rev_parse_failed", branch=branch)
        return DivergenceCheck(status=DivergenceStatus.ERROR, detail="Failed to resolve FETCH_HEAD or HEAD")

    remote_sha = remote_sha_result.stdout.strip()
    head_sha = head_sha_result.stdout.strip()

    ancestor_result = await run("git", "merge-base", "--is-ancestor", remote_sha, "HEAD", cwd=cwd)
    if ancestor_result.returncode == 0:
        return DivergenceCheck(status=DivergenceStatus.ANCESTOR, remote_sha=remote_sha, head_sha=head_sha)
    if ancestor_result.returncode == 1:
        return DivergenceCheck(status=DivergenceStatus.DIVERGED, remote_sha=remote_sha, head_sha=head_sha)

    log.warning(
        "git.check_branch_divergence.merge_base_failed",
        branch=branch,
        returncode=ancestor_result.returncode,
        stderr=ancestor_result.stderr[:200],
    )
    return DivergenceCheck(
        status=DivergenceStatus.ERROR,
        remote_sha=remote_sha,
        head_sha=head_sha,
        detail=ancestor_result.stderr[:200],
    )


async def list_dropped_commits(head_sha: str, remote_sha: str, cwd: Path | None = None) -> list[str]:
    """List commits reachable from ``remote_sha`` but not ``head_sha``.

    These are the commits a force-with-lease push against ``remote_sha``
    would discard from the branch's remote history.
    """
    result = await run("git", "log", "--oneline", f"{head_sha}..{remote_sha}", cwd=cwd)
    if not result.success:
        log.warning("git.list_dropped_commits.failed", stderr=result.stderr[:200])
        return []
    return [line for line in result.stdout.strip().splitlines() if line]
