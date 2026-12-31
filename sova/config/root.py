"""Resolve the checkout that owns a directory's configuration.

A linked git worktree carries no config of its own: ``.claude/sova.db`` is gitignored. Both the LLM client and
``load_config()`` resolve a worktree to its primary checkout through this one helper, so the settings database and the
Keychain entry scoped to it always name the same directory.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from sova.utils.files import read_text_or_none


def _has_stored_config(directory: Path) -> bool:
    """Whether *directory* has a settings database or is registered (a PostgreSQL project has no database file)."""
    from sova.config.registry import find_slug_for_path

    return (directory / ".claude" / "sova.db").exists() or find_slug_for_path(directory) is not None


def is_project_dir(directory: Path) -> bool:
    """Whether a SOVA project lives at *directory* itself: stored config, or an old config file not imported yet."""
    from sova.config.legacy_toml import has_legacy_config

    return _has_stored_config(directory) or has_legacy_config(directory)


def _linked_worktree_root(directory: Path) -> Path | None:
    """The root of the linked worktree *directory* lies in, or None; the nearest ``.git`` above it decides.

    A submodule's ``.git`` is a file too, and is not one.
    """
    root = next((candidate for candidate in (directory, *directory.parents) if (candidate / ".git").exists()), None)
    if root is None:
        return None
    git_dir = (read_text_or_none(root / ".git") or "").removeprefix("gitdir:").strip()
    return root if Path(git_dir).parent.name == "worktrees" else None


@lru_cache(maxsize=256)
def resolve_config_root(start: Path) -> Path:
    """The checkout that owns *start*'s config: itself when it holds a config source, else the primary checkout.

    A project installed inside a monorepo subtree keeps resolving to itself, and its copy in a linked worktree to the
    same subtree of the primary checkout: a worktree's checkout of a tracked old config file is not a source. Cached,
    since ``_resolve_primary_root`` shells out to git and config is loaded once per LLM call; bounded, since worktree
    paths are ephemeral. A source created after the first lookup is picked up on the next
    ``invalidate_config_cache()`` or restart.
    """
    from sova.config.legacy_toml import has_legacy_config

    if _has_stored_config(start):
        return start
    worktree = _linked_worktree_root(start)
    if worktree is None and has_legacy_config(start):
        return start

    from sova.llm.provider import _resolve_primary_root

    primary = _resolve_primary_root(start)
    if primary is None:
        return start
    if worktree is not None and is_project_dir(primary / start.relative_to(worktree)):
        return primary / start.relative_to(worktree)
    return primary


def owning_config_dir(project_dir: Path) -> Path:
    """The directory whose config *project_dir* uses: itself, or its primary checkout's inside a linked worktree.

    Only a directory in a linked worktree pays for the config-source probe and git lookup; every other one is
    returned untouched.
    """
    project_dir = project_dir.resolve()
    if _linked_worktree_root(project_dir) is None:
        return project_dir
    return resolve_config_root(project_dir)
