"""Whether a worktree is checked out on a PR's head branch with commits of its own.

A worktree is picked by its directory name (``.claude/worktrees/<issue>``) or by the branch it holds. With two
PRs on one issue the issue-named directory can hold the other PR's branch, and a checkout reset to the base
commit carries none of the PR's work, and one behind or diverged from the pushed PR head edits code the PR has
moved past: editing any of them changes the wrong code (issue #1666). Callers run this check before any rebase or
edit, and an answer other than ``READY`` means the worktree must not be used.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from sova.git.worktree import WORKTREE_DIR
from sova.utils.logging import get_logger
from sova.utils.shell import ShellResult, run

log = get_logger(component="git.pr_checkout")

# Local git calls; the fetch talks to the remote, so it gets longer but is still bounded.
_GIT_TIMEOUT = 30
_FETCH_TIMEOUT = 60


class PRCheckout(StrEnum):
    READY = "ready"
    OTHER_BRANCH = "other_branch"
    AT_BASE = "at_base"
    BEHIND_HEAD = "behind_head"
    DIVERGED = "diverged"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class PRCheckoutCheck:
    state: PRCheckout
    reason: str = ""

    @property
    def ready(self) -> bool:
        return self.state is PRCheckout.READY


async def current_branch(worktree: Path) -> str | None:
    """The branch checked out in *worktree*, or None when HEAD is detached or git cannot read it.

    A directory without its own ``.git`` marker is None too: git would otherwise walk up to the enclosing
    primary checkout and report that checkout's branch.
    """
    try:
        if not (worktree / ".git").exists():
            return None
        result = await run("git", "symbolic-ref", "--quiet", "--short", "HEAD", cwd=worktree, timeout=_GIT_TIMEOUT)
    except OSError:
        return None
    branch = result.stdout.strip() if result.success else ""
    return branch or None


async def check_pr_checkout(
    worktree: Path, branch: str, base_branch: str = "", *, pr_head: bool = False, fetch: bool = True
) -> PRCheckoutCheck:
    """Check that *worktree* holds *branch* and, when *base_branch* is given, is not sitting on ``origin/<base>``.

    With *pr_head* the PR's pushed head is fetched into ``origin/<branch>`` (skipped when *fetch* is False) and
    compared with the checkout: equal or with local commits on top is ``READY``, strictly behind it is
    ``BEHIND_HEAD`` (``fast_forward()`` can catch a clean checkout up), and diverged from it is ``READY`` only when
    the local branch once held that pushed head (a local amend or rebase of it, as ``RearrangeCommitsStep`` does) or
    still holds each of its commits by patch. Otherwise the pushed head has work the checkout never had:
    ``DIVERGED``. Nothing in the worktree is reset to catch it up.

    Anything git cannot answer (a detached HEAD, a failed ``git`` call, a missing ``origin/<base>``, a PR head that
    cannot be fetched) is ``UNKNOWN``, never ``READY``.
    """
    checked_out = await current_branch(worktree)
    if checked_out is None:
        return PRCheckoutCheck(PRCheckout.UNKNOWN, f"cannot read the branch checked out in {worktree} (detached HEAD?)")
    if checked_out != branch:
        return PRCheckoutCheck(PRCheckout.OTHER_BRANCH, f"{worktree} is on {checked_out}, not {branch}")
    if base_branch:
        base_ref = f"origin/{base_branch}"
        cannot_compare = PRCheckoutCheck(PRCheckout.UNKNOWN, f"cannot compare {branch} with {base_ref} in {worktree}")
        try:
            on_base = await run(
                "git", "merge-base", "--is-ancestor", "HEAD", base_ref, cwd=worktree, timeout=_GIT_TIMEOUT
            )
        except OSError:
            return cannot_compare
        if on_base.success:
            return PRCheckoutCheck(PRCheckout.AT_BASE, f"{branch} in {worktree} has no commits ahead of {base_ref}")
        if on_base.returncode != 1:
            return cannot_compare
    if pr_head:
        return await _check_pr_head(worktree, branch, fetch=fetch)
    return PRCheckoutCheck(PRCheckout.READY)


async def _is_ancestor(worktree: Path, ancestor: str, descendant: str) -> bool | None:
    """Whether *ancestor* is reachable from *descendant*; None when git cannot tell."""
    result = await run("git", "merge-base", "--is-ancestor", ancestor, descendant, cwd=worktree, timeout=_GIT_TIMEOUT)
    if result.success:
        return True
    return False if result.returncode == 1 else None


async def _branch_once_held(worktree: Path, branch: str, sha: str) -> bool:
    """Whether the local *branch*'s reflog records it at *sha*: a later amend or rebase rewrote that commit."""
    reflog = await run(
        "git", "log", "-g", "--format=%H", f"refs/heads/{branch}", "--", cwd=worktree, timeout=_GIT_TIMEOUT
    )
    return reflog.success and sha in reflog.stdout.split()


async def _fetch_head(cwd: Path, branch: str) -> ShellResult:
    """Fetch the pushed *branch* into ``origin/<branch>``."""
    return await run(
        "git",
        "fetch",
        "origin",
        f"+refs/heads/{branch}:refs/remotes/origin/{branch}",
        cwd=cwd,
        timeout=_FETCH_TIMEOUT,
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
    )


async def _check_pr_head(worktree: Path, branch: str, *, fetch: bool = True) -> PRCheckoutCheck:
    """Compare the checkout with the pushed ``origin/<branch>``; see ``check_pr_checkout()``."""
    head_ref = f"origin/{branch}"
    cannot_compare = PRCheckoutCheck(PRCheckout.UNKNOWN, f"cannot compare {branch} with {head_ref} in {worktree}")
    try:
        if fetch and not (await _fetch_head(worktree, branch)).success:
            return PRCheckoutCheck(PRCheckout.UNKNOWN, f"cannot fetch the pushed head of {branch} into {head_ref}")
        shas = await run("git", "rev-parse", "HEAD", head_ref, cwd=worktree, timeout=_GIT_TIMEOUT)
        if not shas.success or len(shas.stdout.split()) != 2:
            return cannot_compare
        local, pushed = shas.stdout.split()
        if local == pushed:
            return PRCheckoutCheck(PRCheckout.READY)
        pushed_in_local = await _is_ancestor(worktree, pushed, "HEAD")
        if pushed_in_local is None:
            return cannot_compare
        if pushed_in_local:
            return PRCheckoutCheck(PRCheckout.READY)
        local_in_pushed = await _is_ancestor(worktree, "HEAD", head_ref)
        if local_in_pushed is None:
            return cannot_compare
        if local_in_pushed:
            return PRCheckoutCheck(
                PRCheckout.BEHIND_HEAD, f"{branch} in {worktree} is behind the pushed PR head {head_ref}"
            )
        if await _branch_once_held(worktree, branch, pushed):
            return PRCheckoutCheck(PRCheckout.READY)
        missing = await run(
            "git",
            "rev-list",
            "--cherry-pick",
            "--right-only",
            "--no-merges",
            f"HEAD...{head_ref}",
            cwd=worktree,
            timeout=_GIT_TIMEOUT,
        )
    except OSError:
        return cannot_compare
    if not missing.success:
        return cannot_compare
    lacking = len(missing.stdout.split())
    if lacking:
        return PRCheckoutCheck(
            PRCheckout.DIVERGED,
            f"{branch} in {worktree} has diverged from the pushed PR head {head_ref}, "
            f"which has {lacking} commit(s) this checkout never held",
        )
    return PRCheckoutCheck(PRCheckout.READY)


async def fast_forward(worktree: Path, branch: str) -> bool:
    """Fast-forward a clean *worktree* to the fetched ``origin/<branch>``; False (nothing changed) otherwise.

    Only for a ``BEHIND_HEAD`` checkout: a fast-forward moves the branch to a descendant and touches no local work,
    and a dirty tree (untracked files included) is never merged into.
    """
    try:
        status = await run("git", "status", "--porcelain", cwd=worktree, timeout=_GIT_TIMEOUT)
        if not status.success or status.stdout.strip():
            return False
        merged = await run("git", "merge", "--ff-only", f"origin/{branch}", cwd=worktree, timeout=_GIT_TIMEOUT)
    except OSError:
        return False
    return merged.success


async def verify_checkout(
    worktree: Path, branch: str, base_branch: str = "", check: PRCheckoutCheck | None = None
) -> PRCheckoutCheck:
    """The full checkout state of *worktree* (base and pushed head), after fast-forwarding a clean strictly-behind one.

    The PR head moves without this run (GitHub's "Update branch", a human push), and a worktree built from a stale
    local branch starts behind it. A fast-forward of a clean tree discards nothing; a dirty or diverged one is
    returned as it is for the caller to refuse. *check* is an answer already computed with ``pr_head=True``.
    """
    if check is None:
        check = await check_pr_checkout(worktree, branch, base_branch, pr_head=True)
    if check.state is PRCheckout.BEHIND_HEAD and await fast_forward(worktree, branch):
        check = await check_pr_checkout(worktree, branch, base_branch, pr_head=True, fetch=False)
    return check


async def branch_start_point(project_dir: Path, branch: str, *, local_timeout: float = _GIT_TIMEOUT) -> str | None:
    """The ref a new worktree for *branch* starts from: the local branch, else ``origin/<branch>`` (fetched when not
    yet known), or None when neither is found. *local_timeout* bounds each local git call.

    A git call that cannot run or times out raises OSError: it is no proof that the branch is new. A PR branch must
    never be created from the base branch or the primary checkout's HEAD, which hold none of the PR's commits.
    """
    for ref in (branch, f"origin/{branch}"):
        known = await run("git", "rev-parse", "--verify", "--quiet", ref, cwd=project_dir, timeout=local_timeout)
        if known.success:
            return ref
    return f"origin/{branch}" if (await _fetch_head(project_dir, branch)).success else None


async def free_worktree_id(project_dir: Path, branch: str, candidates: Iterable[str]) -> str:
    """The first of *candidates* whose worktree directory is free for *branch*, else ``""``.

    A directory is free when it does not exist or already holds *branch*. ``create_worktree()`` force-removes a
    directory holding anything else, which would delete another branch's uncommitted work, so such a directory is
    never picked. A candidate that is empty once its dashes are stripped is skipped.
    """
    for wt_id in candidates:
        if not wt_id.strip("-"):
            continue
        path = project_dir / WORKTREE_DIR / wt_id
        try:
            exists = path.exists()
        except OSError:
            continue
        if not exists or await current_branch(path) == branch:
            return wt_id
    return ""
