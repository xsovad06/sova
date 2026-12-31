"""The project directory a CLI command acts on, and its database."""

from __future__ import annotations

from pathlib import Path

import typer


def resolve_cli_project(project: Path | None) -> Path:
    """The ``--project`` argument, else the current working directory, as an absolute resolved path.

    The one fallback every CLI command that takes an optional project directory uses. Commands with a different
    deliberate fallback (the primary worktree root for ``sova run`` and ``sova retro``, the git root found from the
    working directory for ``sova audit`` and ``sova board``) resolve their project themselves.
    """
    return (project if project is not None else Path.cwd()).resolve()


def import_legacy_config_or_exit(project_dir: Path) -> bool:
    """Import an old config file into the project's database; True when this call did, exit code 1 when it fails."""
    from sova.config.legacy_toml import ImportStatus, LegacyConfigError, import_legacy_config

    try:
        return import_legacy_config(project_dir).status is ImportStatus.IMPORTED
    except LegacyConfigError as exc:
        typer.echo(f"Configuration error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


async def init_project_db(project_dir: Path) -> None:
    """``init_db()``, then the import of an old config file, which a config load before the database existed skipped."""
    from sova.db.session import init_db

    await init_db(project_dir)
    import_legacy_config_or_exit(project_dir)
