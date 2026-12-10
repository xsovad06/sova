"""The project directory a CLI command acts on."""

from __future__ import annotations

from pathlib import Path


def resolve_cli_project(project: Path | None) -> Path:
    """The ``--project`` argument, else the current working directory, as an absolute resolved path.

    The one fallback every CLI command that takes an optional project directory uses. Commands with a different
    deliberate fallback (the primary worktree root for ``sova run`` and ``sova retro``, the git root found from the
    working directory for ``sova audit`` and ``sova board``) resolve their project themselves.
    """
    return (project if project is not None else Path.cwd()).resolve()
