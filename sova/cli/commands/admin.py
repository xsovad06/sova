"""CLI commands: sova status, sova costs, sova cleanup."""

from __future__ import annotations

import asyncio
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Optional

import typer
from rich.console import Console
from rich.table import Table
from sqlalchemy import func, select

from sova.cli._project import resolve_cli_project
from sova.config.loader import load_config
from sova.db.session import get_session

if TYPE_CHECKING:
    from sova.git.worktree import GCResult

console = Console(stderr=True)


def status(
    project: Annotated[Optional[Path], typer.Option("--project", "-p", help="Project directory.")] = None,
) -> None:
    """Show agent status and recent task runs."""
    asyncio.run(_status(project_dir=project))


async def _status(*, project_dir: Path | None) -> None:
    from sova.db.models import TaskRun
    from sova.db.session import init_db

    resolved_dir = resolve_cli_project(project_dir)
    await init_db(resolved_dir)

    async with await get_session() as session:
        async with session.begin():
            result = await session.execute(select(TaskRun).order_by(TaskRun.started_at.desc()).limit(10))
            runs = list(result.scalars().all())

    if not runs:
        console.print("[yellow]No task runs found.[/yellow]")
        return

    table = Table(title="Recent Task Runs", show_header=True)
    table.add_column("ID", style="cyan", width=5)
    table.add_column("Issue", style="white")
    table.add_column("Role", style="green")
    table.add_column("Status", style="yellow")
    table.add_column("Cost", style="magenta")
    table.add_column("Started", style="dim")

    for run in runs:
        status_style = {
            "done": "green",
            "failed": "red",
            "pending": "yellow",
            "running": "blue",
        }.get(run.status, "white")

        table.add_row(
            str(run.id),
            f"#{run.issue_number}",
            run.role,
            f"[{status_style}]{run.status}[/{status_style}]",
            f"${run.total_cost_usd:.4f}",
            run.started_at.strftime("%Y-%m-%d %H:%M") if run.started_at else "",
        )

    console.print(table)


def costs(
    project: Annotated[Optional[Path], typer.Option("--project", "-p", help="Project directory.")] = None,
) -> None:
    """Show cost tracking summary."""
    asyncio.run(_costs(project_dir=project))


async def _costs(*, project_dir: Path | None) -> None:
    from sova.db.models import CostRecord
    from sova.db.session import init_db

    resolved_dir = resolve_cli_project(project_dir)
    await init_db(resolved_dir)

    async with await get_session() as session:
        async with session.begin():
            total_result = await session.execute(select(func.sum(CostRecord.cost_usd)))
            total_cost = total_result.scalar() or Decimal("0")

            model_result = await session.execute(
                select(CostRecord.model, func.sum(CostRecord.cost_usd), func.count())
                .group_by(CostRecord.model)
                .order_by(func.sum(CostRecord.cost_usd).desc())
            )
            by_model = list(model_result.all())

            recent_result = await session.execute(select(CostRecord).order_by(CostRecord.recorded_at.desc()).limit(10))
            recent = list(recent_result.scalars().all())

    console.print(f"\n[bold]Total cost: ${total_cost:.4f}[/bold]\n")

    if by_model:
        model_table = Table(title="Cost by Model", show_header=True)
        model_table.add_column("Model", style="cyan")
        model_table.add_column("Total Cost", style="green")
        model_table.add_column("Invocations", style="yellow")

        for model, cost, count in by_model:
            model_table.add_row(model, f"${cost:.4f}", str(count))

        console.print(model_table)

    if recent:
        recent_table = Table(title="\nRecent Invocations", show_header=True)
        recent_table.add_column("Phase", style="cyan")
        recent_table.add_column("Issue", style="white")
        recent_table.add_column("Model", style="green")
        recent_table.add_column("Cost", style="magenta")
        recent_table.add_column("Tokens", style="dim")

        for rec in recent:
            tokens = f"{rec.input_tokens}in/{rec.output_tokens}out"
            recent_table.add_row(rec.phase, f"#{rec.issue}", rec.model, f"${rec.cost_usd:.4f}", tokens)

        console.print(recent_table)


def cleanup(
    project: Annotated[Optional[Path], typer.Option("--project", "-p", help="Project directory.")] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Show what would be cleaned up.")] = False,
    logs: Annotated[bool, typer.Option("--logs", help="Also clean up old agent output lines from the DB.")] = False,
    all_: Annotated[bool, typer.Option("--all", help="Also delete local branches for closed issues.")] = False,
) -> None:
    """Remove worktrees for closed issues (issue-aware, skips active/dirty ones), optionally old output logs
    and, with --all, local branches for those closed issues too."""
    asyncio.run(_cleanup(project_dir=project, dry_run=dry_run, clean_logs=logs, run_all=all_))


def _print_gc_entries(gc: GCResult) -> None:
    """Print each named cleanup target, stash and error as literal text: a path or branch is never Rich markup."""
    for entry in gc.removed_worktrees:
        console.print(f"  worktree {entry.path} ({entry.branch or 'no branch'}): {entry.reason}", markup=False)
    for entry in gc.removed_branches:
        console.print(f"  branch {entry.branch}: {entry.reason}", markup=False)
    for entry in gc.skipped:
        console.print(f"  skipped {entry.path or entry.branch}: {entry.reason}", markup=False, style="yellow")
    if gc.stashes_found:
        console.print(f"Found {len(gc.stashes_found)} stash(es) (not auto-dropped):", style="yellow")
        for stash in gc.stashes_found:
            console.print(f"  {stash}", markup=False)
    for err in gc.errors:
        console.print(err, markup=False, style="red")


async def _cleanup(*, project_dir: Path | None, dry_run: bool, clean_logs: bool, run_all: bool = False) -> None:
    from sova.git.worktree import cleanup_by_issue_state

    resolved_dir = resolve_cli_project(project_dir)

    # Worktree removal always goes through the issue-aware, safety-checked path:
    # a worktree is only removed once its issue is confirmed closed, no agent
    # PID is actively using it, and its working tree is clean. `--all` additionally
    # deletes local branches for those closed issues (a more aggressive action
    # than removing a worktree checkout, so it stays opt-in).
    gc = await cleanup_by_issue_state(project_dir=resolved_dir, dry_run=dry_run, include_branches=run_all)
    if dry_run:
        console.print(
            f"[yellow]Would remove {gc.worktrees_removed} worktree(s)"
            f" and {gc.branches_removed} branch(es) for closed issues.[/yellow]"
        )
    elif gc.worktrees_removed or gc.branches_removed:
        console.print(
            f"[green]Removed {gc.worktrees_removed} worktree(s)"
            f" and {gc.branches_removed} branch(es) for closed issues.[/green]"
        )
    else:
        console.print("[green]No stale worktrees or branches for closed issues.[/green]")
    _print_gc_entries(gc)
    if gc.errors:
        raise typer.Exit(code=1)

    if clean_logs and not dry_run:
        from sova.core.output import cleanup_old_output
        from sova.db.session import init_db

        await init_db(resolved_dir)
        cfg = load_config(resolved_dir)
        deleted = await cleanup_old_output(resolved_dir, cfg.output.retention_days)
        if deleted is None:
            console.print("[yellow]Old output cleanup failed; see the log.[/yellow]")
        else:
            console.print(f"[green]Cleaned up {deleted} old output line(s).[/green]")
