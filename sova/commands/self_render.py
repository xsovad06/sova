"""Render the canonical ``sova/commands/data/commands/`` templates into this repo's ``.claude/commands/``.

``make commands-render`` also renders the technology guidance file into ``.claude/guidance/``.

``render_self()`` is the only regeneration path, shared with the drift guard in ``tests/test_command_render_drift.py``.
Values are pinned in :data:`SELF_VARIABLES`, not read from ``load_config()``: the rendered tree is checked in, and CI
has no ``.claude/sova.db`` (docs/architecture/command-copies-are-rendered.md).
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

# Every ``{{ var }}`` used in ``sova/commands/data/commands/`` needs a value here, or
# ``test_every_used_placeholder_is_pinned`` fails. A value no command uses is harmless.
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
    # Claude Code's own substitution token, pinned so test_every_used_placeholder_is_pinned knows the placeholder.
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

    Goes through :func:`install_commands`, the path a real ``sova install`` takes. The manifest it writes lists only the
    canonical commands, so project-only ones stay unmanaged and a later sync leaves them alone.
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
