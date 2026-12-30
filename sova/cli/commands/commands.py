"""CLI commands: sova commands list/diff/update/drift/backport (command distribution management)."""

from __future__ import annotations

import asyncio
import difflib
from pathlib import Path
from typing import Annotated, Callable, Optional

import typer
from rich.console import Console
from rich.table import Table

from sova.agents.claude_code import ClaudeCodeAdapter
from sova.agents.sync import report_runtime_skills_sync, sync_runtime_skills, warn_orphaned_runtime_artifacts
from sova.cli._project import resolve_cli_project
from sova.commands.catalog import get_canonical_dir, get_guidelines_dir, get_skills_dir
from sova.commands.distribution import (
    DiffResult,
    ReverseDiffResult,
    UpdateResult,
    canonical_command_names,
    diff_commands,
    diff_guidelines,
    diff_skills,
    find_skill_debris,
    list_commands,
    reverse_diff_commands,
    reverse_diff_guidelines,
    reverse_diff_skills,
    update_commands,
    update_skills,
)
from sova.commands.manifest import read_manifest
from sova.commands.tech_guidance import (
    GUIDANCE_SUBDIR,
    UNDETERMINED_NOTE,
    diff_tech_guidance,
    get_tech_guidelines_dir,
    guidance_managed,
    reverse_diff_tech_guidance,
)
from sova.commands.templates import build_variables, reverse_render
from sova.config.loader import load_config, persist_commit_lists
from sova.config.models import ProjectConfig
from sova.config.registry import list_projects
from sova.git.artifact_refresh import refresh_worktree_artifacts
from sova.utils.logging import get_logger

app = typer.Typer(
    name="commands",
    help="Manage SOVA command distribution.",
    no_args_is_help=True,
)

console = Console(stderr=True)
log = get_logger(component="cli.commands")

_COMMANDS_SUBDIR = Path(".claude") / "commands"
_RULES_SUBDIR = Path(".claude") / "rules"


@app.command(name="list")
def list_cmd(
    project: Annotated[Optional[Path], typer.Option("--project", "-p", help="Project directory.")] = None,
) -> None:
    """List installed commands (managed vs local)."""
    project_dir = resolve_cli_project(project)
    target_dir = project_dir / _COMMANDS_SUBDIR

    listing = list_commands(target_dir)

    table = Table(title="Installed Commands", show_header=True)
    table.add_column("Command", style="cyan")
    table.add_column("Type", style="green")

    for entry in listing.managed:
        table.add_row(entry.filename, "managed (SOVA)")
    for entry in listing.local:
        table.add_row(entry.filename, "local (project)")

    console.print(table)
    console.print(f"\n  Managed: {len(listing.managed)}  |  Local: {len(listing.local)}")


@app.command(name="diff")
def diff_cmd(
    project: Annotated[Optional[Path], typer.Option("--project", "-p", help="Project directory.")] = None,
) -> None:
    """Show which commands and guidelines changed since last install."""
    project_dir = resolve_cli_project(project)
    cfg = load_config(project_dir)

    commands = diff_commands(get_canonical_dir(), project_dir / _COMMANDS_SUBDIR, cfg)
    _print_diff("commands", commands, apply_with="sova commands update")

    # A project without a guidelines manifest never took them, so nothing there is out of date.
    rules_dir = project_dir / _RULES_SUBDIR
    if read_manifest(rules_dir) is not None:
        guidelines = diff_guidelines(get_guidelines_dir(), rules_dir, cfg)
        _print_diff("guidelines", guidelines, apply_with="sova install --update")
    if guidance_managed(project_dir):
        guidance = diff_tech_guidance(project_dir, cfg)
        if guidance is None:
            console.print(f"[yellow]{UNDETERMINED_NOTE}[/yellow]")
        elif guidance.changed or guidance.new or guidance.removed:
            _print_diff(
                "technology guidance", guidance, apply_with="sova install --update", removed_title="No longer used"
            )


def _print_diff(
    kind: str, result: DiffResult, *, apply_with: str, removed_title: str = "Removed from canonical"
) -> None:
    """Print the pending changes of one kind of installed file and the command that applies them."""
    if not result.changed and not result.new and not result.removed:
        console.print(f"[green]All {kind} are up to date.[/green]")
        return

    if result.new:
        console.print(f"[bold]New {kind} available:[/bold]")
        for name in result.new:
            console.print(f"  + {name}", style="green")

    if result.changed:
        console.print(f"[bold]Changed {kind}:[/bold]")
        for name in result.changed:
            console.print(f"  ~ {name}", style="yellow")

    if result.removed:
        console.print(f"[bold]{removed_title}:[/bold]")
        for name in result.removed:
            console.print(f"  - {name}", style="red")

    console.print(f"[dim]Apply with: {apply_with}[/dim]")


@app.command(name="update")
def update_cmd(
    project: Annotated[Optional[Path], typer.Option("--project", "-p", help="Project directory.")] = None,
    include_autonomous: Annotated[bool, typer.Option("--autonomous", help="Include autonomous agent commands.")] = True,
    force: Annotated[bool, typer.Option("--force", help="Overwrite customized commands without prompting.")] = False,
) -> None:
    """Sync commands to latest canonical versions."""
    project_dir = resolve_cli_project(project)
    target_dir = project_dir / _COMMANDS_SUBDIR
    # Store the commit types/scopes this project's docs or history define (best-effort: lists resolve lazily)
    try:
        persist_commit_lists(project_dir)
    except Exception:  # noqa: BLE001 (best-effort convenience step must not block the command sync)
        log.warning("commands.commit_lists_failed", project_dir=str(project_dir), exc_info=True)
    cfg = load_config(project_dir)
    canonical_dir = get_canonical_dir()

    target_dir.mkdir(parents=True, exist_ok=True)
    adapter = ClaudeCodeAdapter()

    result = update_commands(
        canonical_dir,
        target_dir,
        cfg,
        include_autonomous=include_autonomous,
        force=force,
        adapter=adapter,
        prune_stale=True,
    )

    console.print(f"[green]Updated: {result.updated}[/green]")
    console.print(f"[dim]Skipped (unchanged): {result.skipped}[/dim]")
    if result.removed:
        console.print(f"[dim]Removed (retired upstream): {', '.join(result.removed)}[/dim]")

    if result.conflicts:
        console.print(f"\n[yellow]Conflicts ({len(result.conflicts)}):[/yellow]")
        current = canonical_command_names(canonical_dir, adapter)
        for name in result.conflicts:
            reason = "source also changed" if name in current else "retired upstream (--force deletes it)"
            console.print(f"  ! {name}: locally modified, {reason}")
        console.print("[dim]Use --force to overwrite, or manually merge.[/dim]")

    _refresh_worktrees_and_report(project_dir)


def _refresh_worktrees_and_report(project_dir: Path, *, prefix: str = "") -> None:
    """Bring idle worktrees' rendered files up to the just-synced primary checkout, and report it."""
    refresh = asyncio.run(refresh_worktree_artifacts(project_dir))
    if not refresh.summary():
        return  # no worktrees
    style = "yellow" if refresh.error or refresh.failed or refresh.committed_copy else "dim"
    console.print(f"[{style}]{prefix}{refresh.summary()}[/{style}]")


def _sync_across_projects(
    subdir: Path,
    run_update: Callable[[Path, ProjectConfig], UpdateResult],
    *,
    after: Callable[[Path, ProjectConfig], None] | None = None,
    conflict_note: Callable[[str], str] | None = None,
) -> None:
    """Apply run_update to subdir in every registered project, printing a per-project and summary report.

    ``after``, when given, runs once per project right after ``run_update``,
    reusing the already-resolved ``project_dir``/``cfg`` from this same loop
    rather than requiring a second pass that re-globs ``list_projects()`` and
    re-calls the blocking ``load_config()`` per project.

    ``conflict_note``, when given, maps a conflicting filename to a reason
    printed beside it in the summary (empty string for none).
    """
    projects = list_projects()
    if not projects:
        console.print("[yellow]No projects registered. Run 'sova install' first.[/yellow]")
        return

    total_updated = 0
    total_skipped = 0
    all_conflicts: list[tuple[str, str]] = []

    for slug, path_str in projects.items():
        project_dir = Path(path_str)
        if not project_dir.is_dir():
            console.print(f"  [red]{slug}[/red]: directory not found ({path_str})")
            continue

        target_dir = project_dir / subdir
        try:
            cfg = load_config(project_dir)
        except Exception:  # noqa: BLE001 (one project must not abort the sync loop)
            log.warning("commands.sync_load_config_failed", slug=slug, exc_info=True)
            console.print(f"  [red]{slug}[/red]: failed to load config")
            continue

        target_dir.mkdir(parents=True, exist_ok=True)
        result = run_update(target_dir, cfg)

        total_updated += result.updated
        total_skipped += result.skipped
        for name in result.conflicts:
            all_conflicts.append((slug, name))

        status = f"[green]+{result.updated}[/green]" if result.updated else "[dim]+0[/dim]"
        console.print(f"  {slug}: {status} updated, {result.skipped} unchanged")
        if result.removed:
            console.print(f"  [dim]{slug}: removed (retired upstream): {', '.join(result.removed)}[/dim]")

        for skill_name, extras in find_skill_debris(target_dir).items():
            console.print(
                f"  [yellow]{slug}: {subdir}/{skill_name}/ has leftover file(s) from a prior layout: "
                f"{', '.join(extras)}: remove them[/yellow]"
            )

        if after is not None:
            try:
                after(project_dir, cfg)
            except (OSError, UnicodeDecodeError, ValueError):
                # update_skills() -> _update_files() reads canonical files with
                # read_text(encoding="utf-8") (UnicodeDecodeError on a non-UTF-8
                # file) and _write_rendered() raises ValueError on a containment
                # violation, neither of which is an OSError. Catching only OSError
                # let one bad file abort the sync for every remaining project.
                log.warning("commands.sync_after_hook_failed", slug=slug, exc_info=True)
                console.print(f"  [yellow]{slug}: runtime skills sync failed (see logs)[/yellow]")

    console.print(
        f"\n[bold]Summary[/bold]: {total_updated} updated, {total_skipped} unchanged across {len(projects)} project(s)"
    )
    if all_conflicts:
        console.print(f"[yellow]Conflicts ({len(all_conflicts)}):[/yellow]")
        for slug, name in all_conflicts:
            note = conflict_note(name) if conflict_note is not None else ""
            console.print(f"  ! {slug}/{name}" + (f": {note}" if note else ""))


@app.command(name="sync")
def sync_cmd(
    include_autonomous: Annotated[bool, typer.Option("--autonomous", help="Include autonomous agent commands.")] = True,
    force: Annotated[bool, typer.Option("--force", help="Overwrite customized commands.")] = False,
) -> None:
    """Sync commands across all registered projects.

    ``--force`` overwrites locally modified current commands but never
    deletes a locally modified retired one in this bulk path: that file is
    reported as a conflict for ``sova commands update --force`` in its own
    project to clear, so one flag cannot discard edits across every project.
    """
    canonical_dir = get_canonical_dir()
    adapter = ClaudeCodeAdapter()
    current = canonical_command_names(canonical_dir, adapter)
    _sync_across_projects(
        _COMMANDS_SUBDIR,
        lambda target_dir, cfg: update_commands(
            canonical_dir,
            target_dir,
            cfg,
            include_autonomous=include_autonomous,
            force=force,
            adapter=adapter,
            prune_stale=True,
            prune_force=False,
        ),
        after=lambda project_dir, _cfg: _refresh_worktrees_and_report(project_dir, prefix="  "),
        conflict_note=lambda name: (
            ""
            if name in current
            else "locally modified, retired upstream (delete it, or run 'sova commands update --force' there)"
        ),
    )


_SKILLS_SUBDIR = Path(".claude") / "skills"


@app.command(name="skills-list")
def skills_list_cmd(
    project: Annotated[Optional[Path], typer.Option("--project", "-p", help="Project directory.")] = None,
) -> None:
    """List installed skills."""
    project_dir = resolve_cli_project(project)
    target_dir = project_dir / _SKILLS_SUBDIR

    if not target_dir.is_dir():
        console.print("[yellow]No skills installed.[/yellow]")
        return

    for child in sorted(target_dir.iterdir()):
        if child.is_dir() and (child / "SKILL.md").is_file():
            console.print(f"  {child.name}")


@app.command(name="skills-diff")
def skills_diff_cmd(
    project: Annotated[Optional[Path], typer.Option("--project", "-p", help="Project directory.")] = None,
) -> None:
    """Show what changed since last skills install."""
    project_dir = resolve_cli_project(project)
    target_dir = project_dir / _SKILLS_SUBDIR
    cfg = load_config(project_dir)
    skills_dir = get_skills_dir()

    result = diff_skills(skills_dir, target_dir, cfg)

    if not result.changed and not result.new and not result.removed:
        console.print("[green]All skills are up to date.[/green]")
        return

    if result.new:
        console.print("[bold]New skills available:[/bold]")
        for name in result.new:
            console.print(f"  + {name}", style="green")

    if result.changed:
        console.print("[bold]Changed skills:[/bold]")
        for name in result.changed:
            console.print(f"  ~ {name}", style="yellow")

    if result.removed:
        console.print("[bold]Removed from canonical:[/bold]")
        for name in result.removed:
            console.print(f"  - {name}", style="red")


def _sync_runtime_skills_and_report(
    project_dir: Path, cfg: ProjectConfig, *, force: bool = False, indent: str = ""
) -> None:
    """Mirror canonical skills into the configured runtime's own directory (e.g. Codex's .agents/skills/).

    No-op for the default claude-code runtime, whose .claude/skills/ is kept
    current by the caller's own update_skills() call above.
    """
    skills_dir = get_skills_dir()
    result = sync_runtime_skills(skills_dir, project_dir, cfg, force=force)
    report_runtime_skills_sync(console, result, cfg, warn_orphaned_runtime_artifacts(project_dir, cfg), indent=indent)


@app.command(name="skills-update")
def skills_update_cmd(
    project: Annotated[Optional[Path], typer.Option("--project", "-p", help="Project directory.")] = None,
    force: Annotated[bool, typer.Option("--force", help="Overwrite customized skills without prompting.")] = False,
) -> None:
    """Sync skills to latest canonical versions."""
    project_dir = resolve_cli_project(project)
    target_dir = project_dir / _SKILLS_SUBDIR
    cfg = load_config(project_dir)
    skills_dir = get_skills_dir()

    result = update_skills(skills_dir, target_dir, cfg, force=force)

    console.print(f"[green]Updated: {result.updated}[/green]")
    console.print(f"[dim]Skipped (unchanged): {result.skipped}[/dim]")

    if result.conflicts:
        console.print(f"\n[yellow]Conflicts ({len(result.conflicts)}):[/yellow]")
        for name in result.conflicts:
            console.print(f"  ! {name}: locally modified, source also changed")
        console.print("[dim]Use --force to overwrite, or manually merge.[/dim]")

    for skill_name, extras in find_skill_debris(target_dir).items():
        console.print(
            f"[yellow]Warning: .claude/skills/{skill_name}/ has leftover file(s) from a prior layout: "
            f"{', '.join(extras)}: remove them[/yellow]"
        )

    try:
        _sync_runtime_skills_and_report(project_dir, cfg, force=force)
    except (OSError, UnicodeDecodeError, ValueError):
        # See the matching comment in _sync_across_projects: a non-UTF-8 canonical
        # file or a containment violation isn't an OSError and must not crash here.
        log.warning("commands.runtime_skills_sync_failed", project_dir=str(project_dir), exc_info=True)
        console.print(f"[yellow]Warning: runtime skills sync failed for {cfg.agent.runtime!r} (see logs)[/yellow]")


@app.command(name="skills-sync")
def skills_sync_cmd(
    force: Annotated[bool, typer.Option("--force", help="Overwrite customized skills.")] = False,
) -> None:
    """Sync skills across all registered projects."""
    skills_dir = get_skills_dir()
    _sync_across_projects(
        _SKILLS_SUBDIR,
        lambda target_dir, cfg: update_skills(skills_dir, target_dir, cfg, force=force),
        after=lambda project_dir, cfg: _sync_runtime_skills_and_report(project_dir, cfg, force=force, indent="  "),
    )


def _print_drift_section(title: str, result: ReverseDiffResult, *, show_diff: bool) -> bool:
    """Print a drift section for commands, guidelines, or skills. Returns True if any drift found."""
    if not result.modified and not result.deleted and not result.unmanaged:
        return False

    console.print(f"\n[bold]{title}[/bold]")

    if result.modified:
        console.print("[bold]Locally modified (candidates for back-port):[/bold]")
        for entry in result.modified:
            marker = " [yellow](upstream also changed)[/yellow]" if entry.upstream_also_changed else ""
            console.print(f"  ~ {entry.filename}{marker}", style="yellow")

            if show_diff:
                diff_lines = difflib.unified_diff(
                    entry.canonical_content.splitlines(keepends=True),
                    entry.local_content.splitlines(keepends=True),
                    fromfile=f"canonical/{entry.filename}",
                    tofile=f"local/{entry.filename}",
                    n=3,
                )
                for line in diff_lines:
                    line = line.rstrip("\n")
                    if line.startswith("+") and not line.startswith("+++"):
                        console.print(f"    {line}", style="green")
                    elif line.startswith("-") and not line.startswith("---"):
                        console.print(f"    {line}", style="red")
                    elif line.startswith("@@"):
                        console.print(f"    {line}", style="cyan")
                    else:
                        console.print(f"    {line}", style="dim")

    if result.deleted:
        console.print("[bold]Managed files deleted locally:[/bold]")
        for name in result.deleted:
            console.print(f"  - {name}", style="red")

    if result.unmanaged:
        console.print("[bold]Unmanaged files (project-local, not tracked by SOVA):[/bold]")
        for name in result.unmanaged:
            console.print(f"  ? {name}", style="dim")

    return True


@app.command(name="drift")
def drift_cmd(
    project: Annotated[Optional[Path], typer.Option("--project", "-p", help="Project directory.")] = None,
    show_diff: Annotated[bool, typer.Option("--show-diff/--no-show-diff", "-d", help="Show unified diff.")] = True,
    skills: Annotated[bool, typer.Option("--skills", help="Include skills in drift check.")] = False,
) -> None:
    """Show local modifications to installed commands and guidelines (reverse diff).

    Detects files you changed after SOVA installed them. Useful for identifying
    improvements to back-port to the canonical source.
    """
    project_dir = resolve_cli_project(project)
    cfg = load_config(project_dir)

    has_drift = False

    commands_dir = project_dir / _COMMANDS_SUBDIR
    if commands_dir.is_dir():
        result = reverse_diff_commands(get_canonical_dir(), commands_dir, cfg)
        if _print_drift_section("Commands", result, show_diff=show_diff):
            has_drift = True

    rules_dir = project_dir / _RULES_SUBDIR
    if rules_dir.is_dir():
        result = reverse_diff_guidelines(get_guidelines_dir(), rules_dir, cfg)
        if _print_drift_section("Guidelines", result, show_diff=show_diff):
            has_drift = True

    guidance = reverse_diff_tech_guidance(project_dir, cfg)
    if guidance is None:
        console.print(f"[yellow]{UNDETERMINED_NOTE}[/yellow]")
    elif _print_drift_section("Technology guidance", guidance, show_diff=show_diff):
        has_drift = True

    if skills:
        skills_target = project_dir / _SKILLS_SUBDIR
        if skills_target.is_dir():
            result = reverse_diff_skills(get_skills_dir(), skills_target, cfg)
            if _print_drift_section("Skills", result, show_diff=show_diff):
                has_drift = True

    if not has_drift:
        console.print("[green]No local drift detected. All installed files match their canonical versions.[/green]")


@app.command(name="backport")
def backport_cmd(
    filename: Annotated[str, typer.Argument(help="Filename to back-port (e.g. develop.md).")],
    project: Annotated[Optional[Path], typer.Option("--project", "-p", help="Project directory.")] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Show what would be written without writing.")] = False,
    kind: Annotated[str, typer.Option("--kind", "-k", help="File kind: commands, guidelines, or skills.")] = "commands",
) -> None:
    """Copy a locally modified file back to the canonical source, reversing template variables.

    Use 'sova commands drift' first to identify candidates for back-porting.
    """
    project_dir = resolve_cli_project(project)
    cfg = load_config(project_dir)
    variables = build_variables(cfg)

    if kind == "commands":
        source_dir = project_dir / _COMMANDS_SUBDIR
        canonical_dir = get_canonical_dir()
    elif kind == "guidelines" and (get_tech_guidelines_dir() / filename).is_file():
        source_dir = project_dir / GUIDANCE_SUBDIR
        canonical_dir = get_tech_guidelines_dir()
    elif kind == "guidelines":
        source_dir = project_dir / _RULES_SUBDIR
        canonical_dir = get_guidelines_dir()
    elif kind == "skills":
        source_dir = project_dir / _SKILLS_SUBDIR
        canonical_dir = get_skills_dir()
    else:
        console.print(f"[red]Unknown kind: {kind}. Use commands, guidelines, or skills.[/red]")
        raise typer.Exit(1)

    source_path = source_dir / filename
    if not source_path.is_file():
        console.print(f"[red]File not found: {source_path}[/red]")
        raise typer.Exit(1)

    local_content = source_path.read_text(encoding="utf-8")
    reversed_content = reverse_render(local_content, variables)

    target_path = canonical_dir / filename
    if dry_run:
        console.print(f"[bold]Would write to:[/bold] {target_path}")
        console.print("[bold]Content:[/bold]")
        console.print(reversed_content)
        return

    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(reversed_content, encoding="utf-8")
    console.print(f"[green]Back-ported {filename} to {target_path}[/green]")
    console.print("[dim]Review the result and commit when satisfied.[/dim]")
