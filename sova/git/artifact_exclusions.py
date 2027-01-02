"""Shared git pathspec/regex helpers for excluding agent files.

The one definition of what is not the task's work: inherited ``.claude/``, ``.sova/`` and runtime-skills mirror churn,
and an agent's own notes. A leaf module (only ``sova.agents.registry``), so every step and git helper can use it.
"""

from __future__ import annotations

import re

from sova.agents.registry import artifact_exclusion_prefixes

# SOVA's per-project state dir (the test baseline lives here).
SOVA_STATE_DIR = ".sova/"

# Mirrored into every worktree, so even an edit to a tracked file there is not the task's work: `.claude/` and `.sova/`
# (ensure_claude_artifacts), plus each registered runtime's own directories.
MIRRORED_PREFIXES = frozenset({".claude/", SOVA_STATE_DIR}) | artifact_exclusion_prefixes()

# These name an agent's file only while it is untracked (`.agent-summary.md`): a project may track files under them.
AGENT_NOTE_PREFIXES = frozenset({".agents/", ".agent-", ".sova-"})

# The one list of agent files, read by the commit steps (`is_agent_artifact()`) and by the gates, so a file one of them
# leaves behind is never "untracked work" to the other. One intended difference: `is_agent_artifact()` lets
# `.claude/specs/` through, so specs are committed.
RUNTIME_ARTIFACT_PREFIXES = MIRRORED_PREFIXES | AGENT_NOTE_PREFIXES

IGNORABLE_UNTRACKED_RE = re.compile("|".join(rf"^{re.escape(prefix)}" for prefix in sorted(RUNTIME_ARTIFACT_PREFIXES)))


def pathspec_include(prefix: str) -> str:
    """Build a git pathspec matching *prefix*.

    A bare name-prefix (``.agents/skills/sova-``) needs a trailing ``*``, which git's default wildcard matches across
    ``/`` too.
    """
    return prefix if prefix.endswith("/") else f"{prefix}*"


def pathspec_exclude(prefix: str) -> str:
    """Build a git pathspec excluding *prefix* (see ``pathspec_include``)."""
    return f":(exclude){pathspec_include(prefix)}"


# Pathspecs excluded from the tracked half of "did the agent leave work uncommitted?" checks;
# IGNORABLE_UNTRACKED_RE above covers untracked files.
EXCLUDED_PATHSPECS = tuple(pathspec_exclude(prefix) for prefix in sorted(MIRRORED_PREFIXES))


# SOVA's own runtime files, git-ignored in SOVA's own repository; `sova install` writes the ignorable ones into
# `.git/info/exclude` for other projects. Prefixes without a trailing `/` are name prefixes (`.claude/sova.db` covers
# `sova.db-wal` too).
RUNTIME_STATE_PATHS = (
    SOVA_STATE_DIR,
    ".claude/sova.db",
    # The config cache's settings stamp (`db_loader.SETTINGS_STAMP_SUFFIX`, a literal so this module stays a leaf;
    # tests/test_artifact_exclusions.py checks they agree). `exclude_pathspecs()` emits nothing for it: the `sova.db`
    # exclude or its `.*` glob covers it, and git would refuse a literal exclude for an ignored stamp created after the
    # probe. The entry is for INFO_EXCLUDE_ENTRIES, for a project whose ignore list names only `sova.db` (#1522).
    ".claude/sova.db.settings-stamp",
    ".claude/sova.log",
    # Where the old config file goes after its import (`legacy_toml.ARCHIVE_PATH`, a literal for the same reason as
    # above): it can hold a plaintext token.
    ".claude/sova.toml.old",
    ".claude/agent-control/",
    ".claude/agent-output/",
    ".claude/worktrees/",
    ".claude/mcp_secret",
    # Migration 044's one-time dump of the removed memory tables: free-text agent output that must never be
    # committed or pushed from a target project (a name prefix, so it covers `memories-export-<timestamp>.json`).
    ".claude/memories-export-",
)

# Only the runtime state stays put while `sync_branch()` stashes the operator's work. `.claude/specs/` is
# stashed with the rest: an untracked spec that origin has since merged would otherwise make the checkout
# and reset abort with "untracked working tree file would be overwritten".
STASH_EXCLUDED_PATHS = RUNTIME_STATE_PATHS


def exclude_pathspecs(
    excluded: tuple[str, ...],
    ignored: frozenset[str] = frozenset(),
    keep: tuple[str, ...] = (),
    extra: tuple[str, ...] = (),
) -> tuple[str, ...]:
    """The pathspecs for a whole-tree ``git add -A`` or ``git stash --include-untracked`` that skips *excluded*.

    git refuses the command for an exclude whose literal part is an ignored path or lies under one, so those in
    *ignored* (what git reported, see ``untracked_collisions``) are dropped. *keep* names files a dropped exclude still
    has to leave out, each by its literal path. *extra* is appended as is, so it holds only pathspecs git never refuses.

    A dropped name prefix whose directory is not ignored itself also gets ``<prefix>-*`` and ``<prefix>.*`` globs, which
    git accepts and which cover a sidecar (``sova.db-wal``) created after *keep* was listed. A prefix another one
    already covers that way gets no pathspec: a literal exclude of its own could be refused if the file appears after
    the probe.

    ``:/`` (repo root) rather than ``.``, which would narrow the command to the cwd subtree
    (docs/architecture/rebase-sync-branch-stash.md).
    """
    excluded = tuple(prefix for prefix in excluded if not _covered_by_sidecar_prefix(prefix, excluded))
    return (
        ":/",
        *(pathspec_exclude(prefix) for prefix in excluded if not is_under_any(prefix.rstrip("/"), ignored)),
        *(
            f":(exclude,glob){prefix}{separator}*"
            for prefix in excluded
            if _needs_sidecar_exclude(prefix, ignored)
            for separator in "-."
        ),
        *(f":(exclude,literal){path}" for path in keep),
        *extra,
    )


def _covered_by_sidecar_prefix(prefix: str, excluded: tuple[str, ...]) -> bool:
    """Whether another name prefix in *excluded* covers *prefix* as a sidecar (``<other>-*`` or ``<other>.*``)."""
    return any(
        prefix.startswith((f"{other}-", f"{other}."))
        for other in excluded
        if other != prefix and not other.endswith("/")
    )


def _needs_sidecar_exclude(prefix: str, ignored: frozenset[str]) -> bool:
    """Whether a dropped name-prefix exclude still needs sidecar globs (``<prefix>-*``, ``<prefix>.*``)."""
    if prefix.endswith("/") or not is_under_any(prefix, ignored):
        return False
    parent = prefix.rpartition("/")[0]
    return not (parent and is_under_any(parent, ignored))


def is_under_any(path: str, dirs: frozenset[str]) -> bool:
    """Whether *path* is one of *dirs* or lies under one of them."""
    return any(path == d or path.startswith(f"{d}/") for d in dirs)


def unstage_command(paths: tuple[str, ...]) -> tuple[str, ...]:
    """The ``git reset`` argv that drops *paths* from the index and leaves their contents on disk.

    Before a pathspec stash that excludes *paths*: the stash records the whole index, so a staged excluded file would
    make a later ``git stash pop`` abort and strand the operator's work. After a ``git add -A`` that excludes them: it
    drops a tracked file under an ignored directory, which no exclude can keep out.
    """
    return ("git", "reset", "-q", "--", *(pathspec_include(prefix) for prefix in paths))


# Only the runtime state stays in place; `.claude/specs/` is stashed with the rest, since a tracked spec with
# uncommitted edits would make `git rebase` refuse to run. A name of its own, so a later change to what `git add -A`
# skips does not silently change what the rebase stash moves.
WORKTREE_STASH_EXCLUDED_PATHS = RUNTIME_STATE_PATHS

# Lines `sova install` appends to `.git/info/exclude` (gitignore syntax, so the name prefixes become globs).
# Anchored with a leading `/` so they match only the project's own paths, like the pathspecs above, and not a
# same-named directory deeper in the tree (`vendor/x/.sova/`).
INFO_EXCLUDE_ENTRIES = tuple(f"/{pathspec_include(p)}" for p in RUNTIME_STATE_PATHS)
