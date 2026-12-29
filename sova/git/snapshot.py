"""Record a worktree's state, compare two states, and put one back.

Everything is built through throwaway copies of the index, so a snapshot touches neither the index nor the files. It
covers tracked and untracked files that git does not ignore. SOVA's runtime state (``RUNTIME_STATE_PATHS``: the live
database, its log) is left out: a server may be writing it, and restoring an old copy would corrupt it.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import shutil
import tempfile
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path

from sova.git.artifact_exclusions import RUNTIME_STATE_PATHS
from sova.git.untracked_collisions import stage_all_except
from sova.utils.env import scrub_orchestrator_env
from sova.utils.logging import get_logger
from sova.utils.shell import run, run_checked

log = get_logger(component="git.snapshot")

# One ref per snapshot, named after its commit: every worktree of a repository shares these refs.
_PIN_REF_PREFIX = "refs/sova/snapshot"


@dataclass(frozen=True)
class WorktreeSnapshot:
    """A worktree's HEAD commit, the ref HEAD is on ("" when detached), and the trees of its index and its files."""

    head: str
    branch: str
    index: str
    tree: str


@dataclass(frozen=True)
class PathChange:
    """How a path differs between two trees: git's status letter (A, D, M or T) and the blob on each side."""

    status: str
    old_blob: str
    new_blob: str


@contextlib.asynccontextmanager
async def _scratch_index(cwd: Path) -> AsyncIterator[dict[str, str]]:
    """The environment for git commands that work on a throwaway copy of the worktree's index."""
    located = await run_checked("git", "rev-parse", "--git-path", "index", cwd=cwd)
    source = cwd / located.stdout.strip()
    with tempfile.TemporaryDirectory(prefix="sova-index-") as scratch:
        copy = Path(scratch) / "index"
        if source.exists():
            # copy2 keeps the timestamp git compares with a file's to notice an edit made in the same instant.
            await asyncio.to_thread(shutil.copy2, source, copy)
        yield scrub_orchestrator_env({**os.environ, "GIT_INDEX_FILE": str(copy)})


async def _content_tree(cwd: Path, env: dict[str, str]) -> str:
    """Stage every file into the scratch index of *env* and return its tree. Raises when git cannot."""
    await stage_all_except(RUNTIME_STATE_PATHS, cwd, env=env)
    return (await run_checked("git", "write-tree", cwd=cwd, env=env)).stdout.strip()


async def capture_snapshot(cwd: Path) -> WorktreeSnapshot | None:
    """The state of the worktree at *cwd*, or None when git cannot record it, as with unresolved conflicts."""
    try:
        head = await run_checked("git", "rev-parse", "--verify", "HEAD", cwd=cwd)
        branch = await run("git", "symbolic-ref", "-q", "HEAD", cwd=cwd)
        # 1 is a detached HEAD; anything else must not be recorded as one.
        if branch.returncode not in (0, 1):
            raise RuntimeError(f"HEAD could not be read: {branch.stderr[:200]}")
        async with _scratch_index(cwd) as env:
            index = await run_checked("git", "write-tree", cwd=cwd, env=env)
            tree = await _content_tree(cwd, env)
    except (RuntimeError, OSError) as exc:
        log.warning("git.snapshot.capture_failed", cwd=str(cwd), error=str(exc)[:300])
        return None
    return WorktreeSnapshot(head.stdout.strip(), branch.stdout.strip(), index.stdout.strip(), tree)


async def changed_paths(cwd: Path, old: str, new: str) -> dict[str, PathChange] | None:
    """Every path whose content, type or executable bit differs between two trees or commits, None when git fails.

    A rename is a D and an A.
    """
    if old == new:
        return {}
    diff = await run("git", "diff-tree", "-r", "-z", "--no-renames", "--raw", old, new, cwd=cwd)
    if not diff.success:
        log.warning("git.snapshot.diff_failed", stderr=(diff.stderr or "")[:200])
        return None
    fields = diff.stdout.split("\0")
    changes: dict[str, PathChange] = {}
    for meta, path in zip(fields[::2], fields[1::2], strict=False):
        _old_mode, _new_mode, old_blob, new_blob, status = meta.split()
        changes[path] = PathChange(status, old_blob, new_blob)
    return changes


async def restore_snapshot(cwd: Path, snapshot: WorktreeSnapshot) -> str:
    """Put HEAD, the index and the files back as *snapshot* has them. Returns why that failed, or "".

    Only files that differ are written. A file the snapshot does not list is deleted, unless git ignores it.
    """
    try:
        # HEAD first: a content tree takes the runtime paths from HEAD, which must not make them differ.
        await _move_head(cwd, snapshot)
        async with _scratch_index(cwd) as env:
            current = await _content_tree(cwd, env)
        await run_checked("git", "read-tree", "--reset", snapshot.index, cwd=cwd)
        # Before anything is deleted: the ignore files among these decide which files count as new.
        await _write_changed_files(cwd, current, snapshot.tree)
        async with _scratch_index(cwd) as env:
            current = await _content_tree(cwd, env)
            if current != snapshot.tree:
                await run_checked("git", "read-tree", "-m", "-u", current, snapshot.tree, cwd=cwd, env=env)
                current = await _content_tree(cwd, env)
        # After the last write, so that plumbing commands do not report restored files as changed.
        await run("git", "update-index", "-q", "--refresh", cwd=cwd)
    except (RuntimeError, OSError) as exc:
        log.error("git.snapshot.restore_failed", cwd=str(cwd), head=snapshot.head, error=str(exc)[:500])
        return "git could not put the files back"
    if current != snapshot.tree:
        log.error("git.snapshot.restore_incomplete", cwd=str(cwd), expected=snapshot.tree, found=current)
        return "some files still differ from their recorded state"
    return ""


async def _move_head(cwd: Path, snapshot: WorktreeSnapshot) -> None:
    if snapshot.branch:
        await run_checked("git", "symbolic-ref", "HEAD", snapshot.branch, cwd=cwd)
    detached = () if snapshot.branch else ("--no-deref",)
    message = ("-m", "sova: restore the recorded state")
    await run_checked("git", "update-ref", *message, *detached, "HEAD", snapshot.head, cwd=cwd)


async def _write_changed_files(cwd: Path, current: str, wanted: str) -> None:
    changes = await changed_paths(cwd, current, wanted)
    if changes is None:
        raise RuntimeError("the current files could not be compared with the recorded ones")
    paths = "".join(f"{path}\0" for path, change in changes.items() if change.status != "D")
    if not paths:
        return
    async with _scratch_index(cwd) as env:
        await run_checked("git", "read-tree", "--reset", wanted, cwd=cwd, env=env)
        # Unchecked: restore_snapshot() compares the result with the recorded state.
        await run("git", "checkout-index", "-f", "-q", "-z", "--stdin", cwd=cwd, env=env, stdin=paths)


async def pin_snapshot(cwd: Path, snapshot: WorktreeSnapshot, reason: str) -> str | None:
    """Keep *snapshot* from garbage collection until ``unpin_snapshot()``. Returns the ref, or None when git fails.

    The ref's commit holds the files and its second parent the index, as in a stash entry.
    """
    # Its own identity: a machine with no user.name must still be able to keep the work.
    env = scrub_orchestrator_env(
        {
            **os.environ,
            "GIT_AUTHOR_NAME": "sova",
            "GIT_AUTHOR_EMAIL": "sova@localhost",
            "GIT_COMMITTER_NAME": "sova",
            "GIT_COMMITTER_EMAIL": "sova@localhost",
        }
    )
    try:
        parent = ("-p", snapshot.head)
        # The path keeps apart two worktrees that hold the same files in the same second.
        message = f"sova: {reason}\n\n{cwd}"
        index = await run_checked("git", "commit-tree", snapshot.index, *parent, "-m", message, cwd=cwd, env=env)
        parents = (*parent, "-p", index.stdout.strip())
        files = await run_checked("git", "commit-tree", snapshot.tree, *parents, "-m", message, cwd=cwd, env=env)
        commit = files.stdout.strip()
        ref = f"{_PIN_REF_PREFIX}/{commit[:16]}"
        await run_checked("git", "update-ref", ref, commit, cwd=cwd)
    except (RuntimeError, OSError) as exc:
        log.warning("git.snapshot.pin_failed", cwd=str(cwd), error=str(exc)[:300])
        return None
    return ref


async def unpin_snapshot(cwd: Path, ref: str) -> None:
    """Let git collect a snapshot that is no longer needed."""
    result = await run("git", "update-ref", "-d", ref, cwd=cwd)
    if not result.success:
        log.warning("git.snapshot.unpin_failed", ref=ref, stderr=(result.stderr or "")[:200])
