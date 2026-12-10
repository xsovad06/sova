"""CLI commands: sova db status/backup/restore."""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.table import Table

from sova.cli._project import resolve_cli_project
from sova.config.loader import load_config

app = typer.Typer(name="db", help="Inspect, back up and restore the SOVA database.", no_args_is_help=True)

console = Console(stderr=True)


@app.command()
def status(
    project: Annotated[Optional[Path], typer.Option("--project", "-p", help="Project directory.")] = None,
) -> None:
    """Show the current migration revision, the head revision, and any schema drift."""
    asyncio.run(_status(project_dir=project))


async def _status(*, project_dir: Path | None) -> None:
    from sova.db import session as db_session

    inspection = await db_session.inspect_schema(resolve_cli_project(project_dir))

    if inspection.state == "no_file":
        console.print("[yellow]Database is not initialized (no database file found).[/yellow]")
        return
    if inspection.state == "no_tables":
        console.print("[yellow]Database is not initialized (no database tables found).[/yellow]")
        return

    if inspection.legacy:
        console.print(
            "[yellow]Database has application tables but no alembic_version table "
            "(legacy, unversioned database). Continuing with diagnostics.[/yellow]"
        )

    table = Table(title="SOVA Database Status", show_header=True)
    table.add_column("Field", style="cyan")
    table.add_column("Value", style="white")
    current_label = "[red]unversioned (legacy)[/red]" if inspection.legacy else "[red]unknown[/red]"
    table.add_row("Current revision", inspection.current or current_label)
    table.add_row("Head revision", inspection.head or "[red]unknown[/red]")
    table.add_row("At head", "[green]yes[/green]" if inspection.at_head else "[yellow]no[/yellow]")
    table.add_row("Missing ORM columns", str(len(inspection.missing)) if inspection.missing else "none")
    console.print(table)

    if inspection.missing:
        console.print("[red]Schema drift: the database is missing columns the ORM declares:[/red]")
        for item in inspection.missing:
            console.print(f"  - {item}")


@app.command()
def backup(
    project: Annotated[Optional[Path], typer.Option("--project", "-p", help="Project directory.")] = None,
) -> None:
    """Write a WAL-consistent backup of the SQLite database."""
    asyncio.run(_backup(project_dir=project))


async def _backup(*, project_dir: Path | None) -> None:
    from sova.db import session as db_session

    resolved_dir = resolve_cli_project(project_dir)
    url = db_session._get_database_url(resolved_dir, create_dirs=False)

    db_path = db_session._get_db_path_from_url(url)
    if db_path is None:
        console.print(
            "[yellow]Backup is only supported for SQLite; this project's database uses a different backend.[/yellow]"
        )
        raise typer.Exit(1)

    # Check existence before acquiring the migration lock: lock acquisition
    # creates the lock file's parent directory, which must not happen for a
    # project that has no database to back up yet.
    if not db_path.exists() or db_path.stat().st_size == 0:
        console.print("[yellow]Nothing to back up: no database file exists yet, or it is empty.[/yellow]")
        raise typer.Exit(1)

    # Its own slots: a manual backup must never rotate the pre-migration copies ``_run_migrations()`` keeps.
    async with db_session._migration_lock(url):
        path = await db_session._backup_db(url, backup_suffix=db_session.MANUAL_BACKUP_SUFFIX)
    if path is None:
        console.print("[yellow]Nothing to back up: no database file exists yet, or it is empty.[/yellow]")
        raise typer.Exit(1)

    console.print(f"[green]Backup written to {path}[/green]")


@app.command()
def restore(
    source: Annotated[Path, typer.Argument(help="Backup file to restore (e.g. .claude/sova.db.daily).")],
    project: Annotated[Optional[Path], typer.Option("--project", "-p", help="Project directory.")] = None,
    yes: Annotated[
        bool,
        typer.Option(
            "--yes", "-y", help="Restore a backup from a newer schema, or one with no SOVA migration history."
        ),
    ] = False,
) -> None:
    """Replace the SQLite database with a backup, keeping the current one as sova.db.pre-restore.

    Refuses while a SOVA server is running. The server migrates a backup from an older schema on its next start.
    """
    asyncio.run(_restore(source=source, project_dir=project, yes=yes))


def _running_server_pid(project_dir: Path) -> int | str | None:
    """The PID of a SOVA server that may have this project's database open, its address when only a port answers.

    Looks for this project's own server and for the multi-project hub (which serves every registered project).
    """
    from sova.scheduler.server import _is_port_listening, locate_running_server

    try:
        config = load_config(project_dir)
    except Exception:  # noqa: BLE001 (a damaged database is a reason to restore; the default PID paths still apply)
        config = None
    _, pid = locate_running_server(config, project_dir, False, fallback=True)
    if pid is not None:
        return pid
    host = config.server.host if config is not None else "127.0.0.1"
    port = config.server.port if config is not None else 8111
    return f"{host}:{port}" if _is_port_listening(host, port) else None


async def _restore(*, source: Path, project_dir: Path | None, yes: bool) -> None:
    from sova.db import backup as db_backup
    from sova.db import session as db_session

    resolved_dir = resolve_cli_project(project_dir)
    url = db_session._get_database_url(resolved_dir, create_dirs=False)
    if db_session._get_db_path_from_url(url) is None:
        console.print(
            "[yellow]Restore is only supported for SQLite; this project's database uses a different backend.[/yellow]"
        )
        raise typer.Exit(1)

    running = _running_server_pid(resolved_dir)
    # load_config() may have opened the database; close it before the file is replaced underneath.
    await db_session.close_db()
    if running is not None:
        what = f"PID {running}" if isinstance(running, int) else f"listening on {running}"
        console.print(f"[red]A SOVA server is running ({what}). Stop it first: sova server stop[/red]")
        raise typer.Exit(1)

    try:
        info = db_backup.inspect_backup(source)
    except db_backup.RestoreError as exc:
        console.print(f"[red]Cannot restore: {exc}[/red]")
        raise typer.Exit(1) from None

    relation = db_backup.classify_revision(info.revision)
    if relation == "newer":
        console.print(
            f"[yellow]The backup is at migration {info.revision}, which this code does not know: it was written by "
            "a newer SOVA. This checkout cannot migrate it and may fail to read it.[/yellow]"
        )
        if not yes:
            console.print("[yellow]Pass --yes to restore it anyway.[/yellow]")
            raise typer.Exit(1)
    elif relation == "unversioned":
        console.print(
            "[yellow]The backup has no SOVA migration history (no alembic_version table): it may not be a SOVA "
            "database at all, such as another application's SQLite file.[/yellow]"
        )
        if not yes:
            console.print("[yellow]Pass --yes to restore it anyway.[/yellow]")
            raise typer.Exit(1)

    try:
        pre_restore = await db_backup.restore_backup(resolved_dir, info.path)
    except db_backup.RestoreError as exc:
        console.print(f"[red]Cannot restore: {exc}[/red]")
        raise typer.Exit(1) from None
    except sqlite3.OperationalError as exc:
        busy = (getattr(exc, "sqlite_errorcode", 0) or 0) & 0xFF in (
            sqlite3.SQLITE_BUSY,
            sqlite3.SQLITE_LOCKED,
        ) or "locked" in str(exc)
        advice = "Stop any agent using it and retry." if busy else "Check the disk and the file's permissions."
        console.print(
            f"[red]Cannot restore: the live database could not be copied aside ({type(exc).__name__}: {exc}); "
            f"the live database file was not replaced. {advice}[/red]"
        )
        raise typer.Exit(1) from None
    except (sqlite3.Error, OSError) as exc:
        console.print(
            f"[red]Cannot restore: the restore failed ({type(exc).__name__}: {exc}). Check that the database file "
            f"is intact before retrying; {resolved_dir / '.claude'} may hold a *.pre-restore copy.[/red]"
        )
        raise typer.Exit(1) from None

    console.print(f"[green]Restored the database from {info.path}[/green]")
    if pre_restore is not None:
        console.print(f"The previous database is kept at {pre_restore}")
    if relation == "older":
        console.print("The backup predates the current schema; the next server start migrates it to head.")
