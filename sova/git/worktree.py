"""Git worktree lifecycle management for SOVA."""

from __future__ import annotations

import asyncio
import json
import re
import shutil
import subprocess
import time
from collections.abc import Collection
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from sqlalchemy.exc import SQLAlchemyError

from sova.commands.manifest import file_hash, read_manifest
from sova.config.loader import load_config
from sova.db.session import get_session
from sova.git.artifact_exclusions import RUNTIME_ARTIFACT_PREFIXES
from sova.git.safety import SUSPICIOUS_PATHS, unstage_suspicious_files
from sova.git.untracked_collisions import (
    stage_all_except,
    stage_tracked_note_edits,
    staged_moves_into_note_paths,
)
from sova.utils.env import scrub_check_env
from sova.utils.files import read_text_or_none
from sova.utils.gh import resolve_gh_env
from sova.utils.logging import get_logger
from sova.utils.process import is_process_alive
from sova.utils.shell import ShellResult, run, run_checked, subprocess_error

if TYPE_CHECKING:
    from sova.agents.base import RuntimeAdapter
    from sova.config.models import ProjectConfig

log = get_logger(component="git.worktree")

WORKTREE_DIR = ".claude/worktrees"
# Line prefixes of `git worktree list --porcelain` output.
_PORCELAIN_WORKTREE = "worktree "
_PORCELAIN_BRANCH = "branch refs/heads/"


def _exclude_anywhere(name: str) -> str:
    """Pathspec excluding *name* (file or directory, with its contents) at any depth."""
    return f":(exclude,glob)**/{name}"


# Keeps `git add -A` from ever staging a suspicious path or an agent file (a large `.venv` the project does not ignore),
# rather than cleaning up afterward: none of that is partial work (#1260). stage_all_except() drops the excludes git
# refuses for an ignored path; stage_tracked_note_edits() then adds back edits to tracked files and staged moves under a
# note name.
_PRESERVE_EXCLUDED_PREFIXES: tuple[str, ...] = tuple(sorted(RUNTIME_ARTIFACT_PREFIXES))
_PRESERVE_SUSPICIOUS_PATHSPECS: tuple[str, ...] = tuple(
    pattern
    for name in sorted(SUSPICIOUS_PATHS)
    for pattern in (_exclude_anywhere(name), _exclude_anywhere(f"{name}/**"))
)


_PRESERVE_SUBJECT = ": preserve partial work from "
# Every subject preserve_partial_work() writes, whatever the run: the reasons are `sova run`'s SIGTERM handler's and the
# ones of preserve_step_partial_work(). Matched in full, so that a person's commit quoting one is never taken for one.
_PRESERVE_SUBJECT_RE = re.compile(
    rf"[^\s:()]+(?:\([^()]+\))?{re.escape(_PRESERVE_SUBJECT)}(?:sigterm|[\w-]+ \((?:timeout|failed)\))"
)
_PRESERVE_TRAILER = "Sova-Preserve"
# What git keeps in its directory while an operation is unfinished (`rebase-apply` is `git am`'s too), and its name.
_UNFINISHED_OPERATIONS = {
    "MERGE_HEAD": "merge",
    "CHERRY_PICK_HEAD": "cherry-pick",
    "REVERT_HEAD": "revert",
    "rebase-merge": "rebase",
    "rebase-apply": "rebase",
}
# A fetch refspec that gives every branch of its remote a ref under refs/remotes.
_ALL_BRANCHES_REFSPEC = re.compile(r"\+?refs/heads/\*:refs/remotes/\S+")
_UNWIND_UNSAFE_EVENT = "worktree.partial_work.unwind_unsafe"


def _preserve_trailer(run_id: int | None, step_name: str) -> str:
    """The trailer naming the run and step behind a preserve commit, or "" when either is unknown."""
    return f"{_PRESERVE_TRAILER}: run={run_id} step={step_name}" if run_id is not None and step_name else ""


async def _pushes_leave_a_tracking_ref(work_dir: Path) -> bool:
    """Whether every remote maps all its branches under refs/remotes, so that a pushed commit always shows there.

    With a narrower fetch refspec (a single-branch clone) a push succeeds without leaving a local trace.
    """
    remotes = await run("git", "remote", cwd=work_dir)
    if not remotes.success:
        return False
    for remote in remotes.stdout.splitlines():
        fetch = await run("git", "config", "--get-all", f"remote.{remote}.fetch", cwd=work_dir)
        refspecs = fetch.stdout.split()
        if not fetch.success or any(refspec.startswith("^") for refspec in refspecs):
            return False
        if not any(_ALL_BRANCHES_REFSPEC.fullmatch(refspec) for refspec in refspecs):
            return False
    return True


async def unfinished_operation(work_dir: Path) -> str | None:
    """The merge, rebase or the like that is unfinished in *work_dir*, "" for none, None when git cannot tell."""
    git_paths = [arg for name in _UNFINISHED_OPERATIONS for arg in ("--git-path", name)]
    located = await run("git", "rev-parse", *git_paths, cwd=work_dir)
    if not located.success:
        return None
    markers = zip(_UNFINISHED_OPERATIONS.values(), located.stdout.splitlines(), strict=False)
    return next((operation for operation, path in markers if (work_dir / path).exists()), "")


async def branch_can_move(work_dir: Path) -> bool:
    """Whether HEAD is on a branch with no merge, rebase or the like unfinished. A git call that fails reads as "no"."""
    if not (await run("git", "symbolic-ref", "-q", "HEAD", cwd=work_dir)).success:
        return False
    return await unfinished_operation(work_dir) == ""


async def _head_is_own_preserve(work_dir: Path, trailer: str) -> bool:
    """Whether HEAD is an unpushed preserve commit carrying *trailer*, the only commit SOVA may amend here.

    "Unpushed" is judged from remote-tracking refs alone, so a push made by URL is not seen. A git call that fails
    reads as "no", as does a remote whose pushes leave no local ref.
    """
    if not trailer:
        return False
    message = await run("git", "log", "-1", "--no-show-signature", "--format=%B", "HEAD", cwd=work_dir)
    subject, *body = message.stdout.splitlines() or [""]
    if not message.success or _PRESERVE_SUBJECT not in subject or trailer not in body:
        return False
    if not await branch_can_move(work_dir):
        return False
    pushed = await run("git", "for-each-ref", "--count=1", "--contains", "HEAD", "refs/remotes", cwd=work_dir)
    return pushed.success and not pushed.stdout.strip() and await _pushes_leave_a_tracking_ref(work_dir)


async def _warn_about_buried_preserves(work_dir: Path, buried: list[str], base_branch: str) -> None:
    """Name the preserve commits a regular commit sits on top of: the project's guard may still reject those.

    Without a remote, *buried* also holds the ones merged into the base branch long ago, which no guard judges here.
    """
    # --ignore-missing: a clone need not have a local base branch.
    args = ("--ignore-missing", "HEAD", "--not", "--remotes", f"refs/heads/{base_branch}")
    own = await run("git", "rev-list", *args, cwd=work_dir)
    if own.success:
        on_branch = set(own.stdout.split())
        buried = [sha for sha in buried if sha in on_branch]
    if buried:
        log.warning(
            "worktree.partial_work.preserve_commit_left", commits=[sha[:12] for sha in buried[:10]], count=len(buried)
        )


async def preserve_unwind_target(work_dir: Path, base_branch: str) -> str | None:
    """The commit to soft-reset to so that no unpushed preserve commit is left at the branch head.

    Counts preserve commits of any run and step, down to the first commit that is not one, is pushed (judged without a
    fetch), is a merge or has no parent. "" when there is nothing to unwind, None with a warning when git cannot tell
    whether unwinding is safe. *base_branch* only keeps its own commits out of the warning about preserve commits left
    in place.
    """
    if not (work_dir / ".git").exists():
        return ""
    try:
        args = ("--no-show-signature", "--format=%H%x00%P%x00%s", "HEAD", "--not", "--remotes")
        unpushed = await run_checked("git", "log", *args, cwd=work_dir)
        # split("\n"), not splitlines(): a subject may hold a character that only the latter takes for a line end.
        lines = [line.split("\0") for line in unpushed.stdout.split("\n") if line]
        commits = [(sha, parents, subject) for sha, parents, subject in lines]
    except (RuntimeError, OSError, ValueError):
        log.warning(_UNWIND_UNSAFE_EVENT, reason="the unpushed commits could not be read", exc_info=True)
        return None

    target, count = "", 0
    for _, parents, subject in commits:
        if not _PRESERVE_SUBJECT_RE.fullmatch(subject) or len(parents.split()) != 1:
            break
        target, count = parents, count + 1
    if buried := [sha for sha, _, subject in commits[count:] if _PRESERVE_SUBJECT_RE.fullmatch(subject)]:
        await _warn_about_buried_preserves(work_dir, buried, base_branch)
    if not target:
        return ""
    if not await branch_can_move(work_dir):
        log.warning(_UNWIND_UNSAFE_EVENT, reason="HEAD is detached or a merge or rebase is unfinished")
        return None
    if not await _pushes_leave_a_tracking_ref(work_dir):
        log.warning(_UNWIND_UNSAFE_EVENT, reason="a push may have left no remote-tracking ref")
        return None
    return target


async def unstage_vanished_additions(work_dir: Path, preserved: str) -> None:
    """Unstage files HEAD lacks that are gone from the worktree and still staged as *preserved* holds them.

    A file with other staged content is left alone: the index may hold its only copy.
    """
    args = ("--no-renames", "--name-only", "-z")
    try:
        added, deleted, restaged = [
            set((await run_checked("git", *command, *args, cwd=work_dir)).stdout.split("\0")) - {""}
            for command in (
                ("diff-index", "--cached", "--diff-filter=A", "HEAD"),
                ("diff-files", "--diff-filter=D"),
                ("diff-index", "--cached", preserved),
            )
        ]
        if gone := sorted((added & deleted) - restaged):
            # On stdin: a preserved build directory can hold more paths than a command line takes.
            paths = "".join(f"{path}\0" for path in gone)
            await run_checked("git", "update-index", "-z", "--force-remove", "--stdin", cwd=work_dir, stdin=paths)
    except (RuntimeError, OSError):
        log.warning("worktree.partial_work.unstage_vanished_failed", exc_info=True)


async def _reset_index(work_dir: Path, reason: str) -> None:
    """Unstage everything after a failed staging step, logging when even that fails (the index may stay unsafe)."""
    try:
        result = await run("git", "reset", "HEAD", cwd=work_dir)
    except OSError:
        log.error("worktree.partial_work.reset_failed", reason=reason, exc_info=True)
        return
    if not result.success:
        log.error("worktree.partial_work.reset_failed", reason=reason, error=(result.stderr or "")[:300])


async def preserve_partial_work(
    work_dir: Path | None,
    reason: str,
    *,
    run_id: int | None = None,
    step_name: str = "",
    commit_type: str = "chore",
    scope: str = "core",
    config: ProjectConfig | None = None,
) -> bool:
    """Stage and commit changes (tracked and new) in *work_dir*, if any; True when something was committed.

    For the engine's step timeout and the ``sova run`` SIGTERM handler. Committed rather than only staged, so the work
    survives worktree cleanup and the stash cycles of the next attempt. The caller resolves *commit_type* and *scope*
    from the project's own convention, since this module has no context to read it from; the defaults are SOVA's.

    When HEAD is already an unpushed preserve commit of the same *run_id* and *step_name* it is amended, so work one
    timeout added and the next removed leaves no trace. Without a *run_id* every call adds a commit.
    """
    # Lazy, since sova.core.steps imports this module.
    from sova.core.steps.commit_convention import format_type_scope

    if not work_dir:
        log.debug("worktree.partial_work.no_working_dir", reason=reason)
        return False

    if not (work_dir / ".git").exists():
        log.debug("worktree.partial_work.not_a_git_repo", reason=reason)
        return False

    try:
        try:
            moved = await staged_moves_into_note_paths(work_dir, _PRESERVE_SUSPICIOUS_PATHSPECS)
            await stage_all_except(_PRESERVE_EXCLUDED_PREFIXES, work_dir, extra=_PRESERVE_SUSPICIOUS_PATHSPECS)
            await stage_tracked_note_edits(work_dir, moved, _PRESERVE_SUSPICIOUS_PATHSPECS)
        except RuntimeError as exc:
            log.warning("worktree.partial_work.add_failed", reason=reason, error=str(exc)[:500])
            await _reset_index(work_dir, reason)
            return False

        # Defense in depth, as in branch.commit(): a path the excludes do not know (or one that came through a
        # submodule) is still unstaged here.
        scan = await unstage_suspicious_files(work_dir)
        if not scan.checked:
            log.warning("worktree.partial_work.suspicious_scan_failed", reason=reason)
            await _reset_index(work_dir, reason)
            return False
        if scan.still_staged:
            log.error(
                "worktree.partial_work.suspicious_files_still_staged",
                reason=reason,
                files=list(scan.still_staged),
            )
            # Can't verify the index is clean: fail closed by unstaging
            # everything rather than reporting preserved work that may still
            # carry a secret.
            await _reset_index(work_dir, reason)
            return False
        if scan.unstaged:
            log.warning("worktree.partial_work.suspicious_files_unstaged", reason=reason, files=list(scan.unstaged))

        # Exit code 0 from `git diff --cached --quiet` means no staged changes.
        diff_result = await run("git", "diff", "--cached", "--quiet", cwd=work_dir)
        if diff_result.returncode == 0:
            log.debug("worktree.partial_work.no_staged_changes", reason=reason)
            return False

        message_args = ["-m", f"{format_type_scope(commit_type, scope)}{_PRESERVE_SUBJECT}{reason}"]
        trailer = _preserve_trailer(run_id, step_name)
        if trailer:
            message_args += ["-m", trailer]
        amend = await _head_is_own_preserve(work_dir, trailer)
        # --allow-empty: this preserve can undo the earlier one completely, and the next pass still continues from it.
        amend_args = ("--amend", "--allow-empty") if amend else ()
        commit_result = await run(
            "git", "commit", *amend_args, *message_args, cwd=work_dir, env=scrub_check_env(config=config, quiet=True)
        )
        if not commit_result.success:
            log.warning("worktree.partial_work.commit_failed", reason=reason, amend=amend, error=commit_result.stderr)
            return False

        log.info("worktree.partial_work.committed", reason=reason, amend=amend)
        return True
    except (RuntimeError, OSError):
        log.warning("worktree.partial_work.failed", reason=reason, exc_info=True)
        return False


@dataclass
class WorktreeInfo:
    """Information about a created worktree."""

    path: Path
    branch: str
    issue_id: str
    created_at: float = field(default_factory=time.time)


async def _prune_worktrees(project_dir: Path) -> None:
    """Run ``git worktree prune``, logging (but not raising) on failure."""
    result = await run("git", "worktree", "prune", cwd=project_dir)
    if not result.success:
        log.warning("worktree.prune_before_create_failed", stderr=result.stderr[:200])


async def _add_worktree(worktree_path: Path, branch: str, base_branch: str, project_dir: Path) -> ShellResult:
    """Run ``git worktree add <path> -b <branch> <base_branch>``."""
    return await run(
        "git",
        "worktree",
        "add",
        str(worktree_path),
        "-b",
        branch,
        base_branch,
        cwd=project_dir,
    )


async def create_worktree(
    *,
    issue_id: str,
    branch: str,
    base_branch: str,
    project_dir: Path,
    copy_files: list[str] | None = None,
) -> WorktreeInfo:
    """Create a git worktree for an issue in ``<project_dir>/.claude/worktrees/<issue_id>``, from *base_branch*.

    A branch that already exists is checked out instead of created. *copy_files* are copied from the project root
    (``.env``).
    """
    if ".." in issue_id or "/" in issue_id or issue_id.startswith(("/", "\\")):
        raise ValueError(f"Invalid issue_id (path traversal): {issue_id!r}")

    worktree_path = project_dir / WORKTREE_DIR / issue_id
    worktree_path.parent.mkdir(parents=True, exist_ok=True)

    log.info("worktree.create", issue=issue_id, path=str(worktree_path), branch=branch)

    # If the worktree directory already exists, check if it's valid and reusable
    if worktree_path.exists():
        head = await run("git", "rev-parse", "--abbrev-ref", "HEAD", cwd=worktree_path)
        if head.success and head.stdout.strip() == branch:
            ahead = await run(
                "git",
                "rev-list",
                "--count",
                f"origin/{branch}..HEAD",
                cwd=worktree_path,
            )
            if ahead.success and ahead.stdout.strip() not in ("", "0"):
                log.warning(
                    "worktree.reuse_ahead_of_origin",
                    path=str(worktree_path),
                    branch=branch,
                    commits_ahead=ahead.stdout.strip(),
                )
            log.info("worktree.reuse", path=str(worktree_path), branch=branch)
            await asyncio.to_thread(ensure_claude_artifacts, project_dir, worktree_path)
            return WorktreeInfo(path=worktree_path, branch=branch, issue_id=issue_id)
        # Stale or wrong-branch worktree: remove and recreate
        log.info("worktree.stale_remove", path=str(worktree_path))
        await cleanup_worktree(worktree_path, cwd=project_dir)

    # Layer 1: proactively clear stale worktree registrations before creating
    await _prune_worktrees(project_dir)
    result = await _add_worktree(worktree_path, branch, base_branch, project_dir)

    if not result.success and "missing but already registered" in result.stderr:
        # Layer 2: a directory was cleaned up between prune and add. Prune
        # again to clear the newly-stale registration and retry once.
        await _prune_worktrees(project_dir)
        result = await _add_worktree(worktree_path, branch, base_branch, project_dir)
        if result.success:
            log.info("worktree.stale_registration_recovered", path=str(worktree_path), branch=branch)

    if not result.success:
        stderr = result.stderr
        if "a branch named" in stderr and "already exists" in stderr:
            # Branch exists from a previous run: check it out into the worktree
            log.info("worktree.existing_branch", branch=branch)
            await run_checked(
                "git",
                "worktree",
                "add",
                str(worktree_path),
                branch,
                cwd=project_dir,
            )
        else:
            if "is already checked out at" in stderr or "is already used by worktree" in stderr:
                log.warning("worktree.branch_checked_out_elsewhere", branch=branch, stderr=stderr[:200])
            raise subprocess_error(
                ("git", "worktree", "add", str(worktree_path), "-b", branch, base_branch),
                result,
            )

    if copy_files:
        _copy_worktree_files(project_dir, worktree_path, copy_files)

    await asyncio.to_thread(ensure_claude_artifacts, project_dir, worktree_path)
    _ensure_compose_project_name(project_dir, worktree_path)

    return WorktreeInfo(
        path=worktree_path,
        branch=branch,
        issue_id=issue_id,
    )


async def find_worktree_by_branch(branch: str, *, cwd: Path | None = None) -> Path | None:
    """Find the worktree path where a branch is checked out.

    Parses ``git worktree list --porcelain`` output to build a branch-to-path
    mapping.  Returns the worktree path if found, or ``None``.
    """
    result = await run("git", "worktree", "list", "--porcelain", cwd=cwd)
    if not result.success:
        return None

    current_path: str | None = None
    for line in result.stdout.splitlines():
        if line.startswith(_PORCELAIN_WORKTREE):
            current_path = line[len(_PORCELAIN_WORKTREE) :]
        elif line.startswith(_PORCELAIN_BRANCH) and current_path is not None:
            wt_branch = line[len(_PORCELAIN_BRANCH) :]
            if wt_branch == branch:
                return Path(current_path)

    return None


async def resolve_worktree_conflict(
    branch: str,
    *,
    cwd: Path | None = None,
) -> Path | None:
    """Remove the stale worktree that holds *branch*, so the branch can be checked out elsewhere; its path, or None.

    Broken references are pruned first, always.
    """
    prune_result = await run("git", "worktree", "prune", cwd=cwd)
    if not prune_result.success:
        log.warning("worktree.prune_failed", stderr=prune_result.stderr[:200])

    wt_path = await find_worktree_by_branch(branch, cwd=cwd)
    if wt_path is None:
        return None

    # Guard: never remove the main worktree (would destroy the repo)
    toplevel = await run("git", "rev-parse", "--show-toplevel", cwd=cwd)
    if not toplevel.success:
        log.error("worktree.toplevel_check_failed", branch=branch, stderr=toplevel.stderr[:200])
        raise RuntimeError(
            f"Cannot verify repository root for branch {branch!r}. Refusing to remove worktree {wt_path} (fail-closed)."
        )

    repo_root = Path(toplevel.stdout.strip()).resolve()
    if repo_root == wt_path.resolve():
        log.warning("worktree.conflict_is_main", branch=branch, path=str(wt_path))
        raise RuntimeError(
            f"Branch {branch!r} is checked out in the main worktree ({wt_path}). "
            "Cannot auto-resolve: switch branches manually."
        )

    log.info("worktree.conflict_detected", branch=branch, path=str(wt_path))

    # If the directory doesn't exist, prune already cleaned it up
    if not wt_path.exists():
        log.info("worktree.conflict_stale_ref", branch=branch, path=str(wt_path))
        return wt_path

    # Guard: check if an agent is actively using this worktree
    active_pid = await check_worktree_active_agent(wt_path, project_dir=repo_root)
    if active_pid is not None:
        msg = f"Cannot remove worktree {wt_path}: agent with PID {active_pid} is actively using it"
        log.error("worktree.conflict_active_agent", path=str(wt_path), pid=active_pid)
        raise RuntimeError(msg)

    await cleanup_worktree(wt_path, cwd=cwd)
    log.info("worktree.conflict_resolved", branch=branch, path=str(wt_path))
    return wt_path


# A TaskRun in one of these states has no agent process behind it.
_TERMINAL_RUN_STATES = frozenset({"done", "failed", "rejected", "interrupted", "paused", "stopped"})


async def active_agent_worktrees(*, project_dir: Path | None = None) -> dict[str, int]:
    """Map each worktree a live agent runs in (resolved path) to that agent's PID.

    Raises ``RuntimeError`` when the database cannot be read: a caller deciding whether a worktree is safe to change
    must not read "no agent" from a failed query.
    """
    from sqlalchemy import select

    from sova.db.models import TaskRun

    active: dict[str, int] = {}
    try:
        async with await get_session(project_dir=project_dir) as session:
            stmt = select(TaskRun).where(
                TaskRun.worktree_path != "",
                TaskRun.worktree_path.isnot(None),
                TaskRun.status.notin_(_TERMINAL_RUN_STATES),
                TaskRun.pid.isnot(None),
            )
            result = await session.execute(stmt)
            for run_record in result.scalars().all():
                if run_record.pid and is_process_alive(run_record.pid):
                    active.setdefault(str(Path(run_record.worktree_path).resolve()), run_record.pid)
    except (OSError, RuntimeError, SQLAlchemyError) as exc:
        log.warning("worktree.active_agent_check_failed", exc_info=True)
        raise RuntimeError(f"Cannot read which worktrees have a running agent: {exc}") from exc
    return active


async def check_worktree_active_agent(worktree_path: Path, *, project_dir: Path | None = None) -> int | None:
    """The PID of the live agent using a worktree, or ``None``. Raises ``RuntimeError`` when that cannot be read."""
    try:
        active = await active_agent_worktrees(project_dir=project_dir)
    except RuntimeError:
        raise RuntimeError(
            f"Cannot verify worktree safety for {worktree_path}: DB query failed. Refusing to remove (fail-closed)."
        ) from None
    return active.get(str(worktree_path.resolve()))


async def cleanup_worktree(worktree_path: Path, *, cwd: Path | None = None) -> None:
    """Remove a git worktree and clean up its directory."""
    log.info("worktree.cleanup", path=str(worktree_path))

    result = await run("git", "worktree", "remove", str(worktree_path), "--force", cwd=cwd)

    if not result.success:
        log.warning("worktree.cleanup.git_failed", stderr=result.stderr[:200])
        # Fall back to manual removal if git worktree remove fails
        if worktree_path.exists():
            shutil.rmtree(worktree_path)
            await run("git", "worktree", "prune", cwd=cwd)


async def list_worktrees(*, cwd: Path | None = None) -> list[str]:
    """List all git worktrees as raw output lines."""
    result = await run("git", "worktree", "list", cwd=cwd)
    if not result.success:
        return []

    return [line for line in result.stdout.strip().splitlines() if line.strip()]


async def cleanup_stale_worktrees(
    *,
    project_dir: Path,
    ttl_days: int = 3,
) -> int:
    """Remove worktrees older than *ttl_days*; returns how many."""
    worktrees_dir = project_dir / WORKTREE_DIR
    if not worktrees_dir.exists():
        return 0

    now = time.time()
    removed = 0

    for entry in worktrees_dir.iterdir():
        if not entry.is_dir():
            continue

        age_days = (now - entry.stat().st_mtime) / 86400

        if age_days > ttl_days:
            log.info("worktree.stale", path=str(entry), age_days=round(age_days, 1))
            await cleanup_worktree(entry, cwd=project_dir)
            removed += 1

    return removed


def _ensure_compose_project_name(project_dir: Path, worktree_path: Path) -> None:
    """Ensure Docker Compose uses the same project name in worktrees.

    If the project has a docker-compose.yml without an explicit ``name:``
    directive, inject ``COMPOSE_PROJECT_NAME`` into the worktree's ``.env``
    to prevent port collisions between the main repo and worktree containers.
    """
    compose_file = worktree_path / "docker-compose.yml"
    if not compose_file.exists():
        return

    # Check if compose file already has an explicit name. Only scanned, so a stray non-UTF-8 byte must not abort it.
    content = compose_file.read_text(encoding="utf-8", errors="replace")
    for line in content.splitlines():
        if line.strip().startswith("name:"):
            return

    # Derive project name from the main repo directory (matches Docker Compose default)
    project_name = project_dir.name.lower().replace("-", "_")
    env_file = worktree_path / ".env"

    # Append or create .env with COMPOSE_PROJECT_NAME. Handled as bytes: a copied .env may be in a legacy
    # encoding, and decoding it would raise after git created the worktree (a retry then reuses it and
    # skips this function) or, with errors="replace", rewrite the user's own variables on the way back.
    existing = env_file.read_bytes() if env_file.exists() else b""
    if b"COMPOSE_PROJECT_NAME" not in existing:
        separator = b"\n" if existing and not existing.endswith(b"\n") else b""
        line = f"COMPOSE_PROJECT_NAME={project_name}\n".encode()
        env_file.write_bytes(existing + separator + line)
        log.info("worktree.compose_project_name", project_name=project_name)


_CLAUDE_DIRS = ("commands", "rules", "guidance", "agent-memory", "skills")
# The subset SOVA renders from its own templates, refreshed on every reuse. Rules, agent-memory and settings are not: an
# agent or a person may have written to the worktree's copy.
_SOVA_RENDERED_CLAUDE_DIRS = ("commands", "guidance", "skills")
# CLAUDE.md lives at the project root, not under .claude/, and is handled
# separately (root_claude_md) in both ensure_claude_artifacts() and
# missing_claude_artifacts(); this tuple only covers files under .claude/.
_CLAUDE_FILES = ("settings.local.json", "settings.json")
_LS_FILES_TIMEOUT_SECONDS = 10
_NOT_A_REPO_RE = re.compile(r"not a git repository", re.IGNORECASE)

# The artifacts whose absence blocks worktree reuse (``ensure_worktree_usable`` returns ``None``): an agent can work
# without rules, skills or settings, but not without slash commands. Anything else still missing after a repopulate is
# only logged.
_CRITICAL_CLAUDE_ARTIFACTS = frozenset({".claude/commands"})


def _copy2_skip_identical(src: str, dst: str, *, follow_symlinks: bool = True) -> str:
    """Like ``shutil.copy2``, but a no-op when *src* and *dst* are already the same file.

    Some ``.claude/commands`` entries are symlinks to a file shared across projects, and when the worktree's copy
    resolves to the same one, ``shutil.copy2`` raises ``SameFileError``.
    """
    try:
        return shutil.copy2(src, dst, follow_symlinks=follow_symlinks)
    except shutil.SameFileError:
        return dst


def tracked_paths(worktree_path: Path, pathspec: str = ".claude") -> set[str]:
    """Return paths under *pathspec* that the worktree's branch tracks, which must not be overwritten.

    The empty set when git fails, so everything is copied rather than a worktree's setup silently skipped.
    :func:`git_tracked_paths` tells the two apart.
    """
    found = git_tracked_paths(worktree_path, pathspec)
    return found if found is not None else set()


def git_tracked_paths(worktree_path: Path, pathspec: str = ".claude") -> set[str] | None:
    """Like :func:`tracked_paths`, but ``None`` when git failed to answer.

    A directory that is not a git repository still answers with the empty set:
    nothing is tracked there, which is a fact rather than a fault.
    """
    try:
        result = subprocess.run(
            ["git", "ls-files", "-z", "--", pathspec],
            cwd=worktree_path,
            capture_output=True,
            text=True,
            timeout=_LS_FILES_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        log.warning("worktree.ls_files.failed", worktree=str(worktree_path), exc_info=True)
        return None
    if result.returncode != 0:
        # Expected, not a fault: the caller copies into a plain directory, where nothing is tracked.
        stderr = result.stderr.strip()
        if _NOT_A_REPO_RE.search(stderr):
            log.debug("worktree.ls_files.not_a_repo", worktree=str(worktree_path))
            return set()
        log.warning("worktree.ls_files.failed", worktree=str(worktree_path), stderr=stderr[:200])
        return None
    return {entry for entry in result.stdout.split("\0") if entry}


def _drop_retired_guidance(project_dir: Path, worktree_path: Path, tracked: Collection[str]) -> None:
    """Delete a worktree's untouched, untracked guidance file that the primary checkout's last sync removed."""
    source = project_dir / ".claude" / "guidance"
    target = worktree_path / ".claude" / "guidance"
    manifest = read_manifest(target)
    if manifest is None or read_manifest(source) is None:
        return
    for name, entry in manifest.commands.items():
        path = target / name
        if not entry.managed or (source / name).exists() or f".claude/guidance/{name}" in tracked:
            continue
        content = read_text_or_none(path)
        if content is None or file_hash(content) != entry.hash:
            continue
        try:
            path.unlink()
        except OSError:
            log.warning("worktree.retired_guidance_not_removed", path=str(path), exc_info=True)


def ensure_claude_artifacts(
    project_dir: Path,
    worktree_path: Path,
    *,
    dirs: tuple[str, ...] = _CLAUDE_DIRS,
    files: tuple[str, ...] = _CLAUDE_FILES,
) -> list[str]:
    """Copy .claude/ artifacts that are gitignored but needed by agents, returning the ones that failed to copy.

    Projects that gitignore ``.claude/`` end up with worktrees missing slash commands, rules, skills, and config. Only
    that subset is copied: never the database, the worktrees or agent state.

    A destination the worktree's branch **tracks** is never overwritten: the branch may have changed it on purpose.
    Overwriting spread a dirty primary checkout into every worktree, where it read as the agent's own uncommitted work,
    and silently reverted committed rules the agent then committed as its own change (#1090,
    docs/architecture/worktree-inherited-claude-state.md).

    Safe to call repeatedly. ``dirs`` and ``files`` narrow what is copied. An empty list means every copy succeeded.
    """
    failed: list[str] = []
    root_claude_md = project_dir / "CLAUDE.md"
    wt_claude_md = worktree_path / "CLAUDE.md"
    if root_claude_md.is_file() and not wt_claude_md.is_file():
        try:
            shutil.copy2(root_claude_md, wt_claude_md)
        except OSError:
            log.warning("worktree.copy_claude_md.failed", exc_info=True)
            failed.append("CLAUDE.md")

    claude_src = project_dir / ".claude"
    if not claude_src.is_dir():
        return failed

    claude_dst = worktree_path / ".claude"
    claude_dst.mkdir(exist_ok=True)

    tracked = tracked_paths(worktree_path)
    if "guidance" in dirs:
        # Before the copy, which replaces the manifest that says what SOVA put here.
        _drop_retired_guidance(project_dir, worktree_path, tracked)

    def _ignore_tracked(directory: str, names: list[str]) -> set[str]:
        """copytree ignore callback: skip entries the worktree tracks AND still has.

        A tracked destination missing from disk is deliberately NOT skipped: there is nothing to preserve, and copying
        it is the repair the caller asked for. Skipping it would make the gap permanent, and a missing
        ``.claude/commands`` sends the agent to the primary checkout (#976, #1090).
        """
        skipped: set[str] = set()
        base = Path(directory).relative_to(claude_src.parent)
        dest_dir = worktree_path / base
        for name in names:
            if (base / name).as_posix() in tracked and (dest_dir / name).exists():
                skipped.add(name)
        return skipped

    for dirname in dirs:
        src = claude_src / dirname
        if src.is_dir():
            try:
                shutil.copytree(
                    src,
                    claude_dst / dirname,
                    dirs_exist_ok=True,
                    copy_function=_copy2_skip_identical,
                    ignore=_ignore_tracked,
                )
            except OSError:
                log.warning("worktree.copy_claude_dir.failed", dir=dirname, exc_info=True)
                failed.append(dirname)

    for filename in files:
        src = claude_src / filename
        if src.is_file():
            # Same rule as _ignore_tracked: tracked and present means the branch
            # owns it, tracked but absent means there is nothing to preserve.
            if f".claude/{filename}" in tracked and (claude_dst / filename).exists():
                continue
            try:
                shutil.copy2(src, claude_dst / filename)
            except OSError:
                log.warning("worktree.copy_claude_file.failed", file=filename, exc_info=True)
                failed.append(filename)

    if not _mirror_runtime_skills(project_dir, worktree_path):
        failed.append("runtime-skills")
    return failed


_copy_claude_artifacts = ensure_claude_artifacts


def _active_runtime_skills_dirs(project_dir: Path) -> tuple[Path, RuntimeAdapter] | None:
    """Resolve the configured runtime's skills source directory and adapter.

    ``None`` when the runtime has no directory of its own, or it is ``.claude/skills``, which the main copy loop covers.
    """
    from sova.agents.claude_code import ClaudeCodeAdapter
    from sova.agents.registry import create_runtime_adapter

    try:
        cfg = load_config(project_dir)
    except (FileNotFoundError, ValueError, KeyError, RuntimeError):
        log.debug("worktree.runtime_skills.config_load_failed", project_dir=str(project_dir), exc_info=True)
        return None

    adapter = create_runtime_adapter(cfg.agent.runtime)
    src = adapter.skills_dir(project_dir)
    if src is None or src == ClaudeCodeAdapter().skills_dir(project_dir):
        return None
    return src, adapter


def _mirror_runtime_skills(project_dir: Path, worktree_path: Path) -> bool:
    """Mirror the active runtime adapter's own skills directory into the worktree; False when the copy failed.

    Codex reads ``.agents/skills/``, and in a project that gitignores it every worktree agent would otherwise have no
    skills. A copy the branch tracks is never overwritten, as for ``.claude/`` above.
    """
    resolved = _active_runtime_skills_dirs(project_dir)
    if resolved is None:
        return True
    src, adapter = resolved
    if not src.is_dir():
        return True

    dst = adapter.skills_dir(worktree_path)
    if dst is None:
        return True
    dst.mkdir(parents=True, exist_ok=True)

    root_name = src.relative_to(project_dir).parts[0]
    tracked = tracked_paths(worktree_path, pathspec=root_name)

    def _ignore_tracked(directory: str, names: list[str]) -> set[str]:
        skipped: set[str] = set()
        base = Path(directory).relative_to(project_dir)
        dest_dir = worktree_path / base
        for name in names:
            if (base / name).as_posix() in tracked and (dest_dir / name).exists():
                skipped.add(name)
        return skipped

    try:
        shutil.copytree(
            src,
            dst,
            dirs_exist_ok=True,
            copy_function=_copy2_skip_identical,
            ignore=_ignore_tracked,
        )
    except OSError:
        log.warning("worktree.copy_runtime_skills.failed", runtime=adapter.name, exc_info=True)
        return False
    return True


def _is_file_safe(path: Path) -> bool:
    """``Path.is_file()`` that treats any ``OSError`` (permission, broken mount) as ``False``."""
    try:
        return path.is_file()
    except OSError:
        log.debug("worktree.artifact_probe_failed", path=str(path), exc_info=True)
        return False


def _is_dir_safe(path: Path) -> bool:
    """``Path.is_dir()`` that treats any ``OSError`` (permission, broken mount) as ``False``."""
    try:
        return path.is_dir()
    except OSError:
        log.debug("worktree.artifact_probe_failed", path=str(path), exc_info=True)
        return False


def _exists_safe(path: Path) -> bool:
    """``Path.exists()`` that treats any ``OSError`` (permission, broken mount) as ``False``."""
    try:
        return path.exists()
    except OSError:
        log.debug("worktree.artifact_probe_failed", path=str(path), exc_info=True)
        return False


def _dir_entry_names(path: Path) -> set[str] | None:
    """Return the entry names in *path*, or ``None`` if it isn't a readable directory.

    A broken symlink is left out, so it counts as missing in ``missing_claude_artifacts()``, as ``_is_file_safe`` treats
    one.
    """
    try:
        if not path.is_dir():
            return None
        names: set[str] = set()
        for entry in path.iterdir():
            try:
                if entry.is_symlink() and not entry.exists():
                    continue
            except OSError:
                continue
            names.add(entry.name)
        return names
    except OSError:
        log.debug("worktree.artifact_probe_failed", path=str(path), exc_info=True)
        return None


def missing_claude_artifacts(project_dir: Path, worktree_path: Path) -> list[str]:
    """Return the required ``.claude`` artifacts absent from *worktree_path*.

    Required is only what exists and is readable in *project_dir*, the runtime's own skills directory included. A
    directory is compared by entry name, not just non-emptiness, so a worktree created before a new command file was
    added is flagged too. A valid symlink counts as present, a broken one as missing, and so does anything on the
    *worktree* side that cannot be read, which errs toward a repopulate (docs/architecture/worktree-reuse-check.md).
    """
    missing: list[str] = []

    root_claude_md = project_dir / "CLAUDE.md"
    if _is_file_safe(root_claude_md) and not _is_file_safe(worktree_path / "CLAUDE.md"):
        missing.append("CLAUDE.md")

    resolved = _active_runtime_skills_dirs(project_dir)
    if resolved is not None:
        src, adapter = resolved
        src_names = _dir_entry_names(src)
        if src_names is not None:
            dst = adapter.skills_dir(worktree_path)
            dst_names = _dir_entry_names(dst) if dst is not None else None
            if dst_names is None or not src_names.issubset(dst_names):
                missing.append(src.relative_to(project_dir).as_posix())

    claude_src = project_dir / ".claude"
    try:
        claude_src_is_dir = claude_src.is_dir()
    except OSError:
        log.debug("worktree.artifact_probe_failed", path=str(claude_src), exc_info=True)
        claude_src_is_dir = False
    if not claude_src_is_dir:
        return missing

    claude_dst = worktree_path / ".claude"
    for dirname in _CLAUDE_DIRS:
        src_names = _dir_entry_names(claude_src / dirname)
        if src_names is None:
            continue
        dst_names = _dir_entry_names(claude_dst / dirname)
        if dst_names is None or not src_names.issubset(dst_names):
            missing.append(f".claude/{dirname}")

    for filename in _CLAUDE_FILES:
        src = claude_src / filename
        if not _is_file_safe(src):
            continue
        dst = claude_dst / filename
        if not _is_file_safe(dst):
            missing.append(f".claude/{filename}")

    return missing


async def ensure_worktree_usable(
    project_dir: Path,
    worktree_path: Path,
    *,
    branch: str = "",
    base_branch: str = "HEAD",
) -> Path | None:
    """Verify a worktree about to be reused is actually usable, repairing it if not; ``None`` when that fails.

    It must exist, still be a live git worktree, and carry the ``.claude`` artifacts an agent needs. Missing artifacts
    are repopulated in place, and the SOVA-rendered ones the branch does not track are refreshed on every reuse. A
    missing directory or broken git linkage needs :func:`create_worktree` and so a known branch. Only a missing
    ``.claude/commands`` that cannot be repaired makes the worktree unusable (:data:`_CRITICAL_CLAUDE_ARTIFACTS`).

    ``create_worktree`` always builds at ``<project_dir>/.claude/worktrees/<name>``. A worktree found elsewhere
    (:func:`find_worktree_by_branch`) is therefore cleaned up first and its move logged: :func:`cleanup_stale_worktrees`
    scans only the canonical directory and would never reclaim the old one.
    """
    needs_recreate = not _is_dir_safe(worktree_path)
    if not needs_recreate:
        # Checked directly: git searches upward for a repository, and this directory lies inside project_dir, so a
        # worktree without its ``.git`` file would resolve to the *primary* checkout and look healthy.
        needs_recreate = not _exists_safe(worktree_path / ".git")
    if not needs_recreate:
        probe = await run("git", "rev-parse", "--git-dir", cwd=worktree_path)
        needs_recreate = not probe.success

    if needs_recreate:
        if not branch:
            log.error("worktree.reuse_unusable_no_branch", path=str(worktree_path))
            return None
        log.warning("worktree.reuse_unusable", path=str(worktree_path), branch=branch)

        canonical_path = project_dir / WORKTREE_DIR / worktree_path.name
        if worktree_path.resolve() != canonical_path.resolve():
            log.warning(
                "worktree.reuse_relocating",
                old_path=str(worktree_path),
                new_path=str(canonical_path),
                branch=branch,
            )
            try:
                await cleanup_worktree(worktree_path, cwd=project_dir)
            except OSError:
                log.warning("worktree.reuse_relocate_cleanup_failed", path=str(worktree_path), exc_info=True)

        try:
            info = await create_worktree(
                issue_id=worktree_path.name,
                branch=branch,
                base_branch=base_branch,
                project_dir=project_dir,
            )
        except (RuntimeError, OSError, ValueError):
            log.error("worktree.reuse_recreate_failed", path=str(worktree_path), branch=branch, exc_info=True)
            return None
        log.info("worktree.reuse_recreated", path=str(info.path), branch=branch)
        return info.path

    missing = missing_claude_artifacts(project_dir, worktree_path)
    if missing:
        log.info("worktree.reuse_missing_artifacts", path=str(worktree_path), missing=missing)
        dirs, files = _CLAUDE_DIRS, _CLAUDE_FILES
    else:
        # Also when nothing is missing: in a project that gitignores .claude/ the copy may be as old as the worktree,
        # which would then run outdated recipes. Only the SOVA-rendered subset, and never what the branch tracks.
        dirs, files = _SOVA_RENDERED_CLAUDE_DIRS, ()
    try:
        # Off the event loop: the copy can be large, and the caller may hold a lock that serializes spawns.
        await asyncio.to_thread(ensure_claude_artifacts, project_dir, worktree_path, dirs=dirs, files=files)
    except OSError:
        if missing:
            log.error("worktree.reuse_repopulate_failed", path=str(worktree_path), exc_info=True)
            return None
        # Nothing was missing, so the worktree is usable with its existing copies; start_command() replaces a stale one
        # with the current recipe. Only the mkdir of .claude/ can raise here: ensure_claude_artifacts() logs its own
        # copy failures.
        log.warning("worktree.reuse_refresh_failed", path=str(worktree_path), exc_info=True)
    if missing:
        still_missing = missing_claude_artifacts(project_dir, worktree_path)
        if still_missing:
            critical_missing = [m for m in still_missing if m in _CRITICAL_CLAUDE_ARTIFACTS]
            if critical_missing:
                log.error(
                    "worktree.reuse_artifacts_unrepairable",
                    path=str(worktree_path),
                    missing=still_missing,
                    critical=critical_missing,
                )
                return None
            log.warning(
                "worktree.reuse_missing_noncritical_artifacts",
                path=str(worktree_path),
                missing=still_missing,
            )

    return worktree_path


def _copy_worktree_files(project_dir: Path, worktree_path: Path, files: list[str]) -> None:
    """Copy files from the project root into a worktree.

    Files are copied; directories are symlinked (e.g. ``.venv``).
    """
    resolved_project = project_dir.resolve()
    resolved_worktree = worktree_path.resolve()
    for filename in files:
        src = (project_dir / filename).resolve()
        if not src.is_relative_to(resolved_project):
            log.warning("worktree.copy_file.path_traversal", file=filename)
            continue
        if not src.exists():
            continue
        dst_raw = worktree_path / filename
        dst_resolved = dst_raw.resolve()
        if not dst_resolved.is_relative_to(resolved_worktree):
            log.warning("worktree.copy_file.path_traversal", file=filename)
            continue
        dst_raw.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            if dst_raw.is_symlink() or dst_raw.is_dir():
                log.debug("worktree.symlink_dir.exists", file=filename)
            elif dst_raw.exists():
                raise FileExistsError(
                    f"Cannot symlink directory '{filename}': a regular file already exists at {dst_raw}"
                )
            else:
                dst_raw.symlink_to(src)
                log.debug("worktree.symlink_dir", file=filename)
        else:
            shutil.copy2(src, dst_raw)
            log.debug("worktree.copy_file", file=filename)


VENV_DIR = ".venv"


async def _exclude_venv_link(worktree_path: Path) -> bool:
    """Make git ignore a root ``.venv`` symlink in *worktree_path*; True when it is (or already was) ignored.

    A ``.venv/`` pattern matches only a directory, so the symlink would show as untracked and ``commit()`` would refuse
    it. Git has no per-worktree exclude file, so ``/.venv`` lands in the repository-wide ``info/exclude``. That is
    acceptable: the line is root-anchored, written only once, never committed, and names a path SOVA never commits.
    """
    if (await run("git", "check-ignore", "-q", VENV_DIR, cwd=worktree_path)).success:
        return True
    result = await run("git", "rev-parse", "--git-path", "info/exclude", cwd=worktree_path)
    git_path = result.stdout.strip() if result.success else ""
    if not git_path:
        log.warning("worktree.venv_exclude.no_git_path", path=str(worktree_path))
        return False
    exclude_path = worktree_path / git_path
    try:
        exclude_path.parent.mkdir(parents=True, exist_ok=True)
        with exclude_path.open("a", encoding="utf-8") as fh:
            fh.write(f"\n/{VENV_DIR}\n")
    except OSError:
        log.warning("worktree.venv_exclude.write_failed", path=str(exclude_path), exc_info=True)
        return False
    log.info("worktree.venv_exclude.added", path=str(exclude_path))
    return True


async def link_worktree_env(project_dir: Path, worktree_path: Path, copy_files: list[str]) -> None:
    """Supply the worktree's missing ``copy_files`` entries and the project's ``.venv`` link.

    A project whose list omits ``.venv`` would otherwise run its tests without the environment. An entry that is present
    is kept as it is, a missing source is skipped, and one failure does not stop the others. A ``.venv`` the caller did
    not ask for is skipped when git cannot be made to ignore it, since ``commit()`` would refuse it.
    """
    names = list(dict.fromkeys(copy_files))
    # Checked also when ``copy_files`` already names it: that link is just as visible to ``git add``.
    if await _venv_link_wanted(project_dir, worktree_path) and VENV_DIR not in names:
        names.append(VENV_DIR)

    if _link_missing_entries(project_dir, worktree_path, names):
        # A freshly copied ``.env`` lacks the override create_worktree() added to its own copy.
        try:
            _ensure_compose_project_name(project_dir, worktree_path)
        except OSError:
            log.warning("worktree.link_env.compose_project_name_failed", exc_info=True)


async def _venv_link_wanted(project_dir: Path, worktree_path: Path) -> bool:
    """True when the project's ``.venv`` may be linked into the worktree and git ignores the link."""
    venv_link = worktree_path / VENV_DIR
    if not (project_dir / VENV_DIR).is_dir():
        return False
    if not (venv_link.is_symlink() or not venv_link.exists()):
        return False
    return await _exclude_venv_link(worktree_path)


def _link_missing_entries(project_dir: Path, worktree_path: Path, names: list[str]) -> bool:
    """Link or copy each entry of *names* absent from the worktree; True when at least one was added."""
    copied = False
    for name in names:
        dst = worktree_path / name
        if dst.is_symlink() or dst.exists():
            continue
        try:
            _copy_worktree_files(project_dir, worktree_path, [name])
        except OSError:
            log.warning("worktree.link_env.entry_failed", file=name, exc_info=True)
            continue
        copied = copied or dst.is_symlink() or dst.exists()
    return copied


async def find_primary_worktree_root(cwd: Path) -> Path | None:
    """``get_primary_worktree_root()`` for a caller that must not fall back to *cwd*: None when git fails."""
    result = await run("git", "rev-parse", "--git-common-dir", cwd=cwd)
    if not result.success:
        return None
    common_path = Path(result.stdout.strip())
    # Absolute path indicates we are inside a linked worktree.
    return common_path.parent if common_path.is_absolute() else cwd


async def get_primary_worktree_root(cwd: Path | None = None) -> Path:
    """Return the primary (main) worktree root, even when called from a linked worktree; ``cwd`` when git cannot say."""
    effective_cwd = cwd or Path.cwd()
    return await find_primary_worktree_root(effective_cwd) or effective_cwd


_ISSUE_BRANCH_RE = re.compile(
    r"^(?:feat|fix|refactor|chore|test|docs)/"
    r"(?:issue-(?P<gh_number>\d+)|(?P<jira_key>[A-Z][A-Z0-9]+-\d+))"
)

_JIRA_KEY_RE = re.compile(r"^[A-Z][A-Z0-9]+-\d+$")


@dataclass(frozen=True)
class GCEntry:
    """One worktree or local branch the collection removed, would remove (dry run) or skipped, and why.

    ``path`` is empty for a branch-only entry; ``branch`` is empty when a worktree's branch could not be read.
    """

    path: str
    branch: str
    reason: str


@dataclass
class GCResult:
    """Result of an issue-aware garbage collection run.

    Every target is a named entry: a skip carries its reason rather than being a silent missing count.
    """

    removed_worktrees: list[GCEntry] = field(default_factory=list)
    removed_branches: list[GCEntry] = field(default_factory=list)
    skipped: list[GCEntry] = field(default_factory=list)
    stashes_found: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def worktrees_removed(self) -> int:
        return len(self.removed_worktrees)

    @property
    def branches_removed(self) -> int:
        return len(self.removed_branches)


def extract_issue_from_branch(branch: str) -> tuple[str | None, str | None]:
    """Extract issue number or JIRA key from a branch name."""
    m = _ISSUE_BRANCH_RE.search(branch)
    if not m:
        return None, None
    return m.group("gh_number"), m.group("jira_key")


async def _fetch_closed_issues(project_dir: Path) -> set[str]:
    """Batch-fetch closed GitHub issue numbers."""
    result = await run(
        "gh",
        "issue",
        "list",
        "--state",
        "closed",
        "--limit",
        "200",
        "--json",
        "number",
        "--jq",
        ".[].number",
        cwd=project_dir,
    )
    if not result.success:
        log.warning("gc.fetch_closed_issues_failed", stderr=result.stderr[:200])
        return set()
    return {line.strip() for line in result.stdout.splitlines() if line.strip()}


async def _list_local_branches(project_dir: Path) -> list[str]:
    """List local branch names (excluding current)."""
    result = await run("git", "branch", "--format=%(refname:short)", cwd=project_dir)
    if not result.success:
        return []
    current = await run("git", "branch", "--show-current", cwd=project_dir)
    if not current.success:
        return []
    current_branch = current.stdout.strip()
    return [b.strip() for b in result.stdout.splitlines() if b.strip() and b.strip() != current_branch]


async def _has_gone_upstream(branch: str, project_dir: Path) -> bool:
    """True only when the branch tracked a remote that no longer exists."""
    result = await run(
        "git",
        "for-each-ref",
        "--format=%(upstream)|%(upstream:track)",
        f"refs/heads/{branch}",
        cwd=project_dir,
    )
    if not result.success:
        return False
    upstream, _, track = result.stdout.strip().partition("|")
    return bool(upstream) and "gone" in track


async def _list_stashes(project_dir: Path) -> list[str]:
    """List git stash entries."""
    result = await run("git", "stash", "list", cwd=project_dir)
    if not result.success:
        return []
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


@dataclass(frozen=True)
class _GhScope:
    """The configured repository and the configured user's gh environment for an issue-scoped collection."""

    repo: str = ""
    env: dict[str, str] | None = None

    @property
    def repo_args(self) -> tuple[str, ...]:
        return ("--repo", self.repo) if self.repo else ()


@dataclass(frozen=True)
class _MergedPRBranches:
    """Branches with a merged same-repository pull request: ``verified`` when the local tip is that pull request's
    head commit (merged as it stands, even by squash or rebase), ``diverged`` when the tip moved past it."""

    verified: set[str] = field(default_factory=set)
    diverged: set[str] = field(default_factory=set)


_DIVERGED_REASON = "it has local commits after its merged pull request"
_UNMERGED_REASON = "it is not merged where git branch -d checks (it may have been squash merged)"


def _merged_heads(stdout: str) -> set[str] | None:
    """The head commits of the merged same-repository pull requests in ``gh pr list --json`` output, None if
    unparseable. A fork's pull request that reused the branch name is not this branch's, so it is left out."""
    try:
        prs = json.loads(stdout or "[]")
    except ValueError:
        return None
    if not isinstance(prs, list):
        return None
    return {
        str(pr["headRefOid"])
        for pr in prs
        if isinstance(pr, dict) and pr.get("headRefOid") and not pr.get("isCrossRepository")
    }


async def _merged_pr_branches(
    project_dir: Path, branches: set[str], scope: _GhScope, gc_result: GCResult
) -> _MergedPRBranches:
    """Which ``branches`` are the head of a merged pull request (an integrate run that merged, then failed).

    The merge proof is the pull request's head commit equalling the local branch tip, never the branch name alone:
    a stale merged pull request from an earlier attempt that reused the name proves nothing about the commits on
    the branch now. A lookup that fails is recorded as an error rather than read as "not merged".
    """
    found = _MergedPRBranches()
    for branch in sorted(branches):
        result = await run(
            "gh", "pr", "list", *scope.repo_args, "--state", "merged", "--head", branch,
            "--json", "headRefOid,isCrossRepository", cwd=project_dir, env=scope.env,
        )  # fmt: skip
        heads = _merged_heads(result.stdout) if result.success else None
        if heads is None:
            log.warning("gc.merged_pr_lookup_failed", branch=branch, stderr=result.stderr[:200])
            gc_result.errors.append(f"Could not check for a merged pull request of {branch}")
            continue
        if not heads:
            continue
        tip = await run("git", "rev-parse", "--verify", "--quiet", f"refs/heads/{branch}^{{commit}}", cwd=project_dir)
        if tip.success and tip.stdout.strip() in heads:
            found.verified.add(branch)
        else:
            log.info("gc.branch_diverged_from_merged_pr", branch=branch)
            found.diverged.add(branch)
    return found


def _is_issue_number(text: str) -> bool:
    """A plain ASCII decimal number: ``str.isdigit()`` also accepts "²", which gh cannot look up."""
    return text.isascii() and text.isdecimal()


async def _closed_issue_ids(project_dir: Path, issue: str | None, gc_result: GCResult, scope: _GhScope) -> set[str]:
    """Closed GitHub issue numbers: the batch list, or just ``issue`` when scoped to one and it is closed.

    A scoped read that fails is recorded as an error, so an unreadable state never reads as "nothing to clean".
    A JIRA key is never in the set (no gh API for JIRA): its targets go by the gone-upstream rule instead.
    The scoped read uses the configured repository and user (``scope``), never only what the checkout resolves.
    """
    if issue is None:
        return await _fetch_closed_issues(project_dir)
    if _JIRA_KEY_RE.match(issue):
        return set()
    if not _is_issue_number(issue):
        gc_result.errors.append(f"Not an issue number or JIRA key: {issue!r}")
        return set()
    result = await run(
        "gh", "issue", "view", issue, *scope.repo_args, "--json", "state", "--jq", ".state",
        cwd=project_dir, env=scope.env,
    )  # fmt: skip
    if not result.success:
        log.warning("gc.fetch_issue_state_failed", issue=issue, stderr=result.stderr[:200])
        gc_result.errors.append(f"Could not read the state of issue #{issue}: {result.stderr.strip()[:200]}")
        return set()
    return {issue} if result.stdout.strip().upper() == "CLOSED" else set()


def _parse_worktree_branches(porcelain: str) -> dict[Path, str]:
    """Map each worktree path in ``git worktree list --porcelain`` output to its checked-out branch."""
    branches: dict[Path, str] = {}
    path: Path | None = None
    for line in porcelain.splitlines():
        if line.startswith(_PORCELAIN_WORKTREE):
            path = Path(line[len(_PORCELAIN_WORKTREE) :]).resolve()
        elif line.startswith(_PORCELAIN_BRANCH) and path is not None:
            branches[path] = line[len(_PORCELAIN_BRANCH) :]
    return branches


async def _worktree_skip_reason(entry: Path, project_dir: Path) -> str | None:
    """Why a worktree must be left alone (an active agent, uncommitted changes, unreadable status), else None."""
    active_pid = await check_worktree_active_agent(entry, project_dir=project_dir)
    if active_pid is not None:
        log.info("gc.worktree_skipped_active", path=str(entry), pid=active_pid)
        return f"an agent (PID {active_pid}) is running in it"
    dirty = await run("git", "status", "--porcelain", cwd=entry)
    if not dirty.success:
        log.info("gc.worktree_skipped_status_unknown", path=str(entry), stderr=dirty.stderr[:200])
        return "its git status could not be read"
    if dirty.stdout.strip():
        log.info("gc.worktree_skipped_dirty", path=str(entry))
        return "it has uncommitted changes"
    return None


async def _worktree_eligibility(entry: Path, branch: str, targets: _GCTargets, project_dir: Path) -> tuple[str, str]:
    """(reason it may be removed or "" when it may not, its branch) for one worktree directory."""
    issue_id = entry.name
    if issue_id in targets.closed_issues:
        return f"issue #{issue_id} is closed", branch
    if branch and branch in targets.merged_branches:
        return f"the pull request of {branch} is merged", branch
    if not _JIRA_KEY_RE.match(issue_id):
        return "", branch
    branch_result = await run("git", "branch", "--show-current", cwd=entry)
    branch = branch_result.stdout.strip() if branch_result.success else ""
    if branch and await _has_gone_upstream(branch, project_dir):
        return f"the upstream of {branch} is gone", branch
    return "", branch


def _scoped_worktrees(project_dir: Path, issue: str | None) -> list[Path]:
    """The worktree directories a collection considers: all of them, or only ``issue``'s."""
    worktrees_dir = project_dir / WORKTREE_DIR
    if not worktrees_dir.exists():
        return []
    return [e for e in sorted(worktrees_dir.iterdir()) if e.is_dir() and (issue is None or e.name == issue)]


async def _collect_worktrees(
    project_dir: Path,
    targets: _GCTargets,
    wt_branches: dict[Path, str],
    *,
    issue: str | None,
    dry_run: bool,
    gc_result: GCResult,
) -> set[str]:
    """Remove (or, in a dry run, list) eligible worktrees; returns the branches no longer checked out."""
    freed: set[str] = set()
    for entry in _scoped_worktrees(project_dir, issue):
        branch = await _collect_worktree(
            entry,
            wt_branches.get(entry.resolve(), ""),
            targets,
            project_dir,
            dry_run=dry_run,
            gc_result=gc_result,
        )
        if branch:
            freed.add(branch)
    return freed


async def _collect_worktree(
    entry: Path, branch: str, targets: _GCTargets, project_dir: Path, *, dry_run: bool, gc_result: GCResult
) -> str | None:
    """Remove (or, in a dry run, list) one worktree when eligible and safe; its freed branch, else None."""
    reason, branch = await _worktree_eligibility(entry, branch, targets, project_dir)
    if not reason:
        if branch and branch in targets.diverged_branches:
            gc_result.skipped.append(
                GCEntry(path=str(entry), branch=branch, reason=f"its branch {_DIVERGED_REASON.removeprefix('it ')}")
            )
        return None
    skip_reason = await _worktree_skip_reason(entry, project_dir)
    if skip_reason is not None:
        gc_result.skipped.append(GCEntry(path=str(entry), branch=branch, reason=skip_reason))
        return None
    if targets.only is not None and str(entry) not in targets.only:
        # Eligible now but not on the confirmed list (it became eligible after the preview): left alone.
        return None
    log.info("gc.worktree_closed_issue", path=str(entry), issue=entry.name)
    if not dry_run:
        try:
            await cleanup_worktree(entry, cwd=project_dir)
        except (RuntimeError, OSError) as exc:
            log.warning("gc.worktree_remove_failed", path=str(entry), exc_info=True)
            gc_result.errors.append(f"Failed to remove worktree {entry}: {exc}")
            return None
    gc_result.removed_worktrees.append(GCEntry(path=str(entry), branch=branch, reason=reason))
    return branch or None


def _branch_in_scope(branch: str, issue: str | None) -> bool:
    gh_num, jira_key = extract_issue_from_branch(branch)
    return issue is None or issue in (gh_num, jira_key)


async def _branch_removal_reason(branch: str, targets: _GCTargets, issue: str | None, project_dir: Path) -> str:
    """Why a local branch may be deleted, or "" when it may not (or is outside the issue scope)."""
    gh_num, jira_key = extract_issue_from_branch(branch)
    if not _branch_in_scope(branch, issue):
        return ""
    if gh_num and gh_num in targets.closed_issues:
        return f"issue #{gh_num} is closed"
    if branch in targets.merged_branches:
        return f"the pull request of {branch} is merged"
    if jira_key and await _has_gone_upstream(branch, project_dir):
        return f"the upstream of {branch} is gone"
    return ""


async def _collect_branches(
    project_dir: Path,
    targets: _GCTargets,
    checked_out: set[str],
    *,
    issue: str | None,
    dry_run: bool,
    gc_result: GCResult,
) -> None:
    """Delete (or, in a dry run, list) eligible local branches that no kept worktree has checked out."""
    for branch in await _list_local_branches(project_dir):
        if issue is None and branch in checked_out:
            continue
        reason = await _branch_removal_reason(branch, targets, issue, project_dir)
        if not reason:
            continue
        skip_reason = await _branch_skip_reason(branch, checked_out, targets, project_dir=project_dir)
        if skip_reason:
            gc_result.skipped.append(GCEntry(path="", branch=branch, reason=skip_reason))
            continue
        if targets.only is not None and branch not in targets.only:
            continue  # eligible now but not on the confirmed list
        log.info("gc.branch_cleanup", branch=branch, reason=reason)
        error = "" if dry_run else await _delete_branch(branch, targets, project_dir)
        if error:
            gc_result.errors.append(error)
            continue
        gc_result.removed_branches.append(GCEntry(path="", branch=branch, reason=reason))


async def _delete_branch(branch: str, targets: _GCTargets, project_dir: Path) -> str:
    """Delete one local branch, returning the error to report or ``""`` when it was deleted."""
    # A verified merged pull request is the merge proof (a squash merge leaves no ancestry for -d to find).
    delete_flag = "-D" if branch in targets.merged_branches else "-d"
    del_result = await run("git", "branch", delete_flag, branch, cwd=project_dir)
    if del_result.success:
        return ""
    return f"Failed to delete branch {branch}: {del_result.stderr.strip()}"


async def _branch_skip_reason(branch: str, checked_out: set[str], targets: _GCTargets, *, project_dir: Path) -> str:
    """Why an otherwise eligible branch must be kept, or ``""`` when it may be deleted.

    The same rules apply in a dry run and a real one, so a preview's skip is a skip on confirm too, not an error.
    A branch whose tip is a merged pull request's head needs no ancestry check (it is deleted with -D); any other
    must be merged where ``git branch -d`` looks. A gone upstream alone is never a merge proof.
    """
    if branch in checked_out:
        return "a kept worktree has it checked out"
    if branch in targets.merged_branches:
        return ""
    if not await _branch_merged(branch, project_dir):
        # `git branch -d` refuses an unmerged branch, so neither the preview nor the run may count it as removed.
        return _DIVERGED_REASON if branch in targets.diverged_branches else _UNMERGED_REASON
    return ""


async def _branch_merged(branch: str, project_dir: Path) -> bool:
    """Whether ``git branch -d`` would accept *branch*: merged into its upstream, or into HEAD when it has none.

    An upstream ref that no longer resolves (a gone remote branch) falls back to HEAD, as git does.
    """
    upstream = await run("git", "merge-base", "--is-ancestor", branch, f"{branch}@{{upstream}}", cwd=project_dir)
    if upstream.returncode in (0, 1):
        return upstream.returncode == 0
    head = await run("git", "merge-base", "--is-ancestor", branch, "HEAD", cwd=project_dir)
    return head.returncode == 0


# "stash@{0}: WIP on <branch>: <sha> <subject>" or "stash@{0}: On <branch>: <message>"; a ref cannot contain ":".
_STASH_BRANCH_RE = re.compile(r"^stash@\{\d+\}:\s*(?:WIP on|On) (?P<branch>[^:]+):")


def _stashes_for(stashes: list[str], branches: set[str]) -> list[str]:
    """The stash lines whose header names one of ``branches``, matched on the branch field, never the message."""
    matches = (_STASH_BRANCH_RE.match(line) for line in stashes)
    return [line for line, m in zip(stashes, matches, strict=True) if m and m.group("branch") in branches]


@dataclass(frozen=True)
class _GCTargets:
    """What one collection may remove: closed issues, merged-PR branches (scoped only; ``diverged_branches`` have a
    merged pull request but local commits after it) and an optional allow-list."""

    closed_issues: set[str]
    merged_branches: set[str] = field(default_factory=set)
    only: frozenset[str] | None = None
    diverged_branches: set[str] = field(default_factory=set)


async def _scoped_merged_branches(
    project_dir: Path, issue: str, wt_branches: dict[Path, str], scope: _GhScope, gc_result: GCResult
) -> _MergedPRBranches:
    """The branches of ``issue`` (its worktree's and its local ones) with a merged pull request."""
    candidates = {wt_branches.get(e.resolve(), "") for e in _scoped_worktrees(project_dir, issue)}
    candidates |= {b for b in await _list_local_branches(project_dir) if _branch_in_scope(b, issue)}
    return await _merged_pr_branches(project_dir, candidates - {""}, scope, gc_result)


async def cleanup_by_issue_state(
    *,
    project_dir: Path,
    dry_run: bool = False,
    include_branches: bool = True,
    issue: str | None = None,
    repo: str = "",
    github_user: str = "",
    only: Collection[str] | None = None,
) -> GCResult:
    """Remove worktrees (and, unless disabled, branches) for closed issues.

    Every worktree removal needs two checks: no live agent uses it, and its working tree is clean. A closed issue's
    worktree can still hold a running pipeline or uncommitted work, which a forced removal would silently destroy. JIRA
    issues are never in ``closed_issues``, so theirs go only when the remote tracking branch is gone. Stashes are
    reported but never dropped.

    ``include_branches=False`` removes only worktrees. ``issue`` limits everything to that issue, whose state is read on
    its own from ``repo`` as ``github_user``. A branch of it whose local tip is the head of a merged same-repository
    pull request may go even while the issue is open, with ``git branch -D``, since a squash merge leaves no ancestry
    for ``-d``; one with commits after its merge is skipped with that reason. ``only`` limits removal to those paths and
    branch names, so a confirmed preview removes exactly what it listed. Every target, skipped ones included, is a named
    entry.
    """
    gc_result = GCResult()
    scope = _GhScope(repo, await resolve_gh_env(github_user)) if issue is not None else _GhScope()
    closed_issues = await _closed_issue_ids(project_dir, issue, gc_result, scope)

    wt_result = await run("git", "worktree", "list", "--porcelain", cwd=project_dir)
    wt_branches = _parse_worktree_branches(wt_result.stdout) if wt_result.success else {}

    merged = _MergedPRBranches()
    # Closed or open: a pull request merged by squash or rebase leaves no ancestry, so its head is the merge proof.
    if issue is not None and _is_issue_number(issue) and not gc_result.errors:
        merged = await _scoped_merged_branches(project_dir, issue, wt_branches, scope, gc_result)
    targets = _GCTargets(closed_issues, merged.verified, frozenset(only) if only is not None else None, merged.diverged)

    freed = await _collect_worktrees(
        project_dir, targets, wt_branches, issue=issue, dry_run=dry_run, gc_result=gc_result
    )
    if include_branches and not wt_result.success:
        # Without the checkout inventory a branch checked out elsewhere would look deletable.
        gc_result.errors.append(
            f"Could not list worktrees, so no branch was considered: {wt_result.stderr.strip()[:200]}"
        )
    elif include_branches:
        checked_out = set(wt_branches.values()) - freed
        await _collect_branches(project_dir, targets, checked_out, issue=issue, dry_run=dry_run, gc_result=gc_result)

    stashes = await _list_stashes(project_dir)
    if issue is not None:
        entries = (*gc_result.removed_worktrees, *gc_result.removed_branches, *gc_result.skipped)
        stashes = _stashes_for(stashes, {entry.branch for entry in entries} - {""})
    gc_result.stashes_found = stashes

    return gc_result
