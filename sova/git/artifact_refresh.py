"""Bring every idle worktree's rendered commands, skills and technology guidance up to the primary's after a sync.

``sova commands update`` and the Settings sync write only the primary
checkout's ``.claude/``. A worktree got a copy when it was created and a
refresh when a run reused it, so between those an interactive session there
kept following recipes the sync had already replaced. :func:`refresh_worktree_artifacts`
runs right after a sync and copies the SOVA-rendered subset (commands,
skills and the technology guidance file) into every worktree under ``.claude/worktrees/`` through
``ensure_claude_artifacts()``, which never overwrites a file the branch
tracks. A worktree with a live agent is left alone (its next reuse refreshes
it), and a branch that tracks its own copies is named, since only a rebase
onto a base that carries the synced copies changes those.
"""

from __future__ import annotations

import asyncio
import filecmp
from dataclasses import dataclass, field
from pathlib import Path

from sova.git.worktree import (
    _SOVA_RENDERED_CLAUDE_DIRS,
    _active_runtime_skills_dirs,
    _parse_worktree_branches,
    _scoped_worktrees,
    active_agent_worktrees,
    ensure_claude_artifacts,
    git_tracked_paths,
)
from sova.utils.logging import get_logger
from sova.utils.shell import run

log = get_logger(component="git.artifact_refresh")

_AGENT_LIST_ERROR = "the running agents could not be read"


@dataclass
class WorktreeRefresh:
    """What a post-sync refresh did, each list naming worktrees by branch (or directory, when detached).

    ``refreshed``: the rendered copies were brought up to date. ``busy``: a
    live agent runs there, so it was left alone. ``committed_copy``: the branch
    tracks a rendered file that differs from the primary checkout's,
    which stays until the branch is rebased. ``failed``: a copy, or the git
    lookup behind ``committed_copy``, failed (logged). ``error``: no worktree
    was touched because the running agents could not be read.
    """

    refreshed: list[str] = field(default_factory=list)
    busy: list[str] = field(default_factory=list)
    committed_copy: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    error: str | None = None

    def payload(self) -> dict[str, object]:
        return {
            "refreshed": self.refreshed,
            "busy": self.busy,
            "committed_copy": self.committed_copy,
            "failed": self.failed,
            "error": self.error,
            "summary": self.summary(),
        }

    def summary(self) -> str:
        """One plain line for a CLI or a status line (``Worktrees: 2 refreshed, 1 busy.``); empty with no worktrees."""
        if self == WorktreeRefresh():
            return ""
        if self.error is not None:
            return f"Worktrees were not refreshed: {self.error}"
        parts = [f"{len(self.refreshed)} refreshed"]
        if self.busy:
            parts.append(f"{len(self.busy)} busy")
        if self.failed:
            parts.append(f"{len(self.failed)} failed")
        line = "Worktrees: " + ", ".join(parts) + "."
        if self.committed_copy:
            count = len(self.committed_copy)
            noun = "branch keeps" if count == 1 else "branches keep"
            line += f" {count} {noun} a committed copy until rebased: {', '.join(self.committed_copy)}."
        return line


async def refresh_worktree_artifacts(project_dir: Path) -> WorktreeRefresh:
    """Refresh the rendered commands, skills and technology guidance in every idle worktree of ``project_dir``."""
    result = WorktreeRefresh()
    worktrees = [entry for entry in _scoped_worktrees(project_dir, None) if (entry / ".git").exists()]
    if not worktrees:
        return result

    try:
        active = await active_agent_worktrees(project_dir=project_dir)
    except RuntimeError:
        # active_agent_worktrees() already logged the cause; a client never sees database text.
        result.error = _AGENT_LIST_ERROR
        return result

    branches = await _worktree_branches(project_dir)
    for entry in worktrees:
        resolved = entry.resolve()
        name = branches.get(resolved) or entry.name
        if str(resolved) in active:
            result.busy.append(name)
            continue
        if await asyncio.to_thread(_refresh_one, project_dir, entry):
            result.refreshed.append(name)
        else:
            result.failed.append(name)
            continue
        committed = await asyncio.to_thread(_has_committed_copy, project_dir, entry)
        if committed is None:
            result.failed.append(name)
        elif committed:
            result.committed_copy.append(name)

    log.info("worktree.artifacts_refreshed", project=str(project_dir), **result.payload())
    return result


def _refresh_one(project_dir: Path, worktree: Path) -> bool:
    """Copy the rendered subset into ``worktree``; whether every copy succeeded.

    Fails closed when git cannot say which files the branch tracks: ``ensure_claude_artifacts()`` reads that
    as "nothing tracked" and would overwrite a branch's own command, which a later check cannot undo.
    """
    if git_tracked_paths(worktree, pathspec=".claude") is None:
        log.warning("worktree.artifact_refresh_untracked_unknown", path=str(worktree))
        return False
    try:
        failed = ensure_claude_artifacts(project_dir, worktree, dirs=_SOVA_RENDERED_CLAUDE_DIRS, files=())
    except OSError:
        log.warning("worktree.artifact_refresh_failed", path=str(worktree), exc_info=True)
        return False
    return not failed


def _has_committed_copy(project_dir: Path, worktree: Path) -> bool | None:
    """Whether the branch tracks a rendered file that differs from the primary's; ``None`` when git cannot say.

    Covers ``.claude/commands``, ``.claude/guidance`` and ``.claude/skills``, and the configured runtime's own
    skills directory (``.agents/skills`` under Codex), which ``ensure_claude_artifacts()`` mirrors under the same rule.
    """
    tracked = git_tracked_paths(worktree, pathspec=".claude")
    if tracked is None:
        return None
    prefixes = tuple(f".claude/{name}/" for name in _SOVA_RENDERED_CLAUDE_DIRS)
    candidates = {path for path in tracked if path.startswith(prefixes)}
    resolved = _active_runtime_skills_dirs(project_dir)
    if resolved is not None:
        runtime_root = resolved[0].relative_to(project_dir)
        runtime_tracked = git_tracked_paths(worktree, pathspec=runtime_root.parts[0])
        if runtime_tracked is None:
            return None
        runtime_prefix = f"{runtime_root.as_posix()}/"
        candidates.update(path for path in runtime_tracked if path.startswith(runtime_prefix))
    for relative in sorted(candidates):
        theirs, ours = worktree / relative, project_dir / relative
        try:
            if not ours.is_file() or not filecmp.cmp(theirs, ours, shallow=False):
                return True
        except OSError:
            return True
    return False


async def _worktree_branches(project_dir: Path) -> dict[Path, str]:
    """Each worktree's resolved path mapped to its branch; empty when git cannot list them (names fall back)."""
    listing = await run("git", "worktree", "list", "--porcelain", cwd=project_dir)
    if not listing.success:
        log.warning("worktree.list_failed", project=str(project_dir), stderr=listing.stderr[:200])
        return {}
    return _parse_worktree_branches(listing.stdout)
