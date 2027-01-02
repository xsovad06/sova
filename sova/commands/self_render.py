"""Render the canonical ``sova/commands/data/commands/`` templates into this repo's ``.claude/commands/``.

``make commands-render`` also renders the technology guidance file into ``.claude/guidance/``.

This repository is both the canonical source of the distributable slash commands
and a sync target for them. ``sova/commands/data/commands/*.md`` carry ``{{ var }}`` placeholders
that :func:`~sova.commands.templates.render_command` substitutes at install
time, while ``.claude/commands/`` holds the rendered copy Claude Code actually
loads. Claude Code has no templating of its own, so an unrendered
``{{ check_cmd }}`` reaches the agent verbatim instead of ``make check``.

Because the rendered tree is checked in, it can drift from canonical in either
direction. A later ``sova commands sync`` then overwrites that drift and leaves
the primary checkout dirty; ``ensure_claude_artifacts()`` mirrors the dirt into
every worktree, where ``RearrangeCommitsStep``'s gate reads it as the agent's own
uncommitted work and pauses the run. ``render_self()`` is the single
regeneration path, shared by ``make commands-render`` and the drift guard in
``tests/test_command_render_drift.py``, so the two trees cannot diverge silently.

The variable values are pinned in :data:`SELF_VARIABLES` rather than read from
``load_config()`` on purpose: the rendered tree is a checked-in build artifact
and must be reproducible from the repository alone. ``load_config()`` resolves
``check_cmd`` from ``.claude/sova.db``, which does not exist in CI, so the same
canonical template would render as ``make check`` locally and as the
``lint_cmd && test_cmd`` fallback on a clean checkout.
"""

from __future__ import annotations

import re
from pathlib import Path

from sova.commands.catalog import get_canonical_dir
from sova.commands.distribution import InstallResult, UpdateResult, install_commands
from sova.commands.manifest import drop_hashes
from sova.commands.tech_guidance import GUIDANCE_SUBDIR, sync_tech_guidance
from sova.config.models import ProjectConfig
from sova.utils.logging import get_logger

log = get_logger(component="commands.self_render")

# Template variable values for this repository. Every ``{{ var }}`` placeholder
# used anywhere in ``sova/commands/data/commands/`` must have a value here, or
# ``test_every_used_placeholder_is_pinned`` fails rather than letting an
# unsubstituted placeholder ship to agents. A pinned value no command uses yet is
# harmless: ``build_variables()`` passes the whole set to ``render_command()``,
# which only substitutes placeholders it actually finds.
SELF_VARIABLES: dict[str, str] = {
    "check_cmd": "make check",
    # The linters plus only the tests the branch's changes select (scripts/affected_tests.py, #1695). An agent
    # runs this in /develop, /simplify, /review and /address-pr; the whole suite runs once in DevelopStep's own
    # gate, in /pr and in CI, all through check_cmd.
    "fast_check_cmd": "make check-fast",
    # Derived by build_variables(), which ignores these two; pinned only so the placeholders count as known.
    "check_cmd_q": "'make check'",
    "fast_check_cmd_q": "'make check-fast'",
    "test_cmd": "make test",
    "lint_cmd": "make lint",
    "format_cmd": "make format",
    "github_repo": "xsovad06/sova",
    # Pinned independently of github_repo: the real repo slug is lowercase
    # ("sova"), but the brand name used in prose is "SOVA".
    "project_name": "SOVA",
    # Claude Code's own literal substitution token (see
    # sova.commands.templates.build_variables()); pinned here too so
    # test_every_used_placeholder_is_pinned recognizes it as a known
    # placeholder, exactly like every other SELF_VARIABLES entry.
    "arguments": "$ARGUMENTS",
}

# Matches the same placeholder shape render_command() substitutes: a bare word
# only, so documentation examples such as ``{{ icon("x", "w-5") }}`` in
# design.md are correctly left alone.
PLACEHOLDER_RE = re.compile(r"\{\{\s*(\w+)\s*\}\}")

# Pinned like SELF_VARIABLES, so a change to the detector cannot swap the checked-in file.
SELF_PROJECT_TYPE = "fastapi"

CANONICAL_SUBDIR = "commands"
RENDERED_SUBDIR = ".claude/commands"


def repo_root() -> Path:
    """Return the SOVA repository root (the parent of the ``sova`` package)."""
    return Path(__file__).resolve().parent.parent.parent


def self_config() -> ProjectConfig:
    """Build the pinned ProjectConfig used to render this repo's own commands."""
    return ProjectConfig(**SELF_VARIABLES)


def render_self(root: Path | None = None, target_dir: Path | None = None) -> InstallResult:
    """Render canonical commands into ``target_dir`` (default: this repo's rendered tree).

    Delegates to :func:`install_commands` so the regeneration exercises the same
    code path a real ``sova install`` takes. That recreates ``.sova-manifest.json``
    from scratch, listing exactly the canonical commands; project-only commands
    living alongside them are left on disk and stay absent from the manifest,
    which is what marks them unmanaged and keeps a later sync from touching them.
    """
    # An explicit root is a synthetic repo layout (tests), not SOVA's own
    # packaged canonical commands.
    base = root if root is not None else repo_root()
    canonical = root / CANONICAL_SUBDIR if root is not None else get_canonical_dir()
    target = target_dir if target_dir is not None else base / RENDERED_SUBDIR

    result = install_commands(canonical, target, self_config())
    drop_hashes(target)
    log.info("commands.self_rendered", target=str(target), installed=result.installed)
    return result


def render_self_guidance(root: Path | None = None) -> UpdateResult:
    """Bring ``.claude/guidance/`` under *root* (default: this repository) up to the packaged file for SOVA's own type.

    Checked in because nothing installs guidelines into this repository, so its agents would never get one.
    """
    base = root if root is not None else repo_root()
    result = sync_tech_guidance(base, self_config().model_copy(update={"project_type": SELF_PROJECT_TYPE}), force=True)
    if result is None:
        raise OSError(f"Could not read the technology guidance under {base}")
    drop_hashes(base / GUIDANCE_SUBDIR)
    return result


def main() -> None:
    """Entry point for ``make commands-render``."""
    result = render_self()
    print(f"Rendered {result.installed} commands into {RENDERED_SUBDIR}/")
    render_self_guidance()
    print(f"Rendered {SELF_PROJECT_TYPE} guidance into {GUIDANCE_SUBDIR.as_posix()}/")


if __name__ == "__main__":
    main()
