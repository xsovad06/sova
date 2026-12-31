"""CLI commands: sova install, sova setup, sova uninstall (project lifecycle)."""

from __future__ import annotations

import asyncio
import re
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Optional

if TYPE_CHECKING:
    from sova.config.models import AtlassianMCPConfig, ProjectConfig

import typer
from rich.console import Console
from sqlalchemy.exc import SQLAlchemyError

from sova.adapters import create_adapter
from sova.adapters.starter_milestones import DEFAULT_PHASE_TITLES, create_starter_milestones
from sova.cli._project import import_legacy_config_or_exit, resolve_cli_project
from sova.config.loader import config_source_findings, invalidate_config_cache, load_config, persist_commit_lists
from sova.db.session import get_session
from sova.git.artifact_exclusions import INFO_EXCLUDE_ENTRIES
from sova.utils.git_exclude import append_exclude_entries, escape_gitignore
from sova.utils.logging import get_logger
from sova.utils.shell import check_git_identity, run

log = get_logger(component="cli.project")
console = Console(stderr=True)


def install(
    path: Annotated[Optional[Path], typer.Argument(help="Project directory to install into.")] = None,
    no_dashboard: Annotated[bool, typer.Option("--no-dashboard", help="Skip dashboard setup.")] = False,
    update: Annotated[bool, typer.Option("--update", help="Quick sync (commands, guidelines, skills).")] = False,
) -> None:
    """Install SOVA into a project directory."""
    asyncio.run(_install(path=path, no_dashboard=no_dashboard, update=update))


async def _install(*, path: Path | None, no_dashboard: bool, update: bool) -> None:
    project_dir = resolve_cli_project(path)

    if not project_dir.is_dir():
        console.print(f"[red]Directory not found: {project_dir}[/red]")
        raise typer.Exit(code=1)

    claude_dir = project_dir / ".claude"
    claude_dir.mkdir(exist_ok=True)

    # Stage 1: Config (write defaults to DB; skip if DB rows already exist)
    from sova.config.db_loader import read_stored_settings, save_config_to_db

    _exit_if_config_db_unreadable(project_dir)
    await _import_legacy_config(project_dir)

    # An empty table only: None is a failed read, and defaults written after one could shadow what is stored.
    if not update and read_stored_settings(project_dir) == {}:
        try:
            from sova.db.session import init_db

            await init_db(project_dir)
            async with await get_session(project_dir=project_dir) as session:
                async with session.begin():
                    await save_config_to_db(session, _default_config())
            invalidate_config_cache(project_dir)
            console.print("[green]Default configuration saved to database.[/green]")
        except Exception:  # noqa: BLE001 (best-effort early save; the setup wizard retries this in stage 3)
            log.debug("setup.early_config_save_failed", project_dir=str(project_dir), exc_info=True)

    # Stage 2: Git hooks (non-fatal)
    try:
        await _configure_git_hooks(project_dir)
    except Exception as exc:  # noqa: BLE001 (setup stage is non-fatal; any failure is reported and setup continues)
        log.warning("setup.git_hooks_failed", project_dir=str(project_dir), exc_info=True)
        console.print(f"[yellow]Warning: git hooks configuration failed: {exc}[/yellow]")

    # Keep SOVA's runtime files out of `git add -A` and `git status` (non-fatal)
    try:
        await _exclude_runtime_files(project_dir)
    except OSError as exc:
        log.warning("install.info_exclude_failed", project_dir=str(project_dir), exc_info=True)
        console.print(f"[yellow]Warning: could not update .git/info/exclude: {exc}[/yellow]")

    # Git identity check (non-fatal warning)
    try:
        identity = await check_git_identity(cwd=project_dir)
        if not identity.valid:
            _ = ", ".join(identity.missing_fields)
            console.print(
                f"[yellow]Warning: git identity incomplete (missing {_}). "
                f"Agents need this to commit. Set with: git config user.name / user.email[/yellow]"
            )
    except (RuntimeError, OSError):
        log.debug("install.git_identity_check_failed", exc_info=True)

    # Stage 3: Database
    failed_stages: list[str] = []
    try:
        from sova.db.session import init_db

        await init_db(project_dir)
        console.print("[green]Database initialized.[/green]")

        # If Stage 1's init_db failed but Stage 3 succeeded, config was never
        # populated. Backfill defaults now.
        if not update and read_stored_settings(project_dir) == {}:
            try:
                async with await get_session(project_dir=project_dir) as session:
                    async with session.begin():
                        await save_config_to_db(session, _default_config())
                invalidate_config_cache(project_dir)
                console.print("[green]Default configuration saved to database.[/green]")
            except (OSError, RuntimeError, SQLAlchemyError):
                log.warning("Failed to backfill default config after init_db", exc_info=True)
    except Exception as exc:  # noqa: BLE001 (setup stage is non-fatal; any failure is reported and setup continues)
        log.warning("setup.database_init_failed", project_dir=str(project_dir), exc_info=True)
        console.print(f"[red]Database initialization failed: {exc}[/red]")
        failed_stages.append("database")

    # Store the commit types/scopes this project's docs or history define, so Settings shows them (non-fatal)
    try:
        persist_commit_lists(project_dir)
    except Exception:  # noqa: BLE001 (setup stage is non-fatal; lists resolve lazily when unstored)
        log.warning("setup.commit_lists_failed", project_dir=str(project_dir), exc_info=True)

    if not update and "database" not in failed_stages:
        await _apply_model_profile(project_dir)

    # Load config once: used by Stage 4 (commands) and Stage 5 (RTK)
    cfg = load_config(project_dir)

    # Stage 3.5: Agent permissions (non-fatal)
    try:
        _configure_agent_permissions(claude_dir, update=update)
    except Exception as exc:  # noqa: BLE001 (setup stage is non-fatal; any failure is reported and setup continues)
        log.warning("setup.agent_permissions_failed", project_dir=str(project_dir), exc_info=True)
        console.print(f"[yellow]Warning: agent permission setup failed: {exc}[/yellow]")

    # Stage 4: Commands, guidelines, and skills
    try:
        from sova.agents.claude_code import ClaudeCodeAdapter
        from sova.commands.catalog import get_canonical_dir, get_guidelines_dir, get_skills_dir
        from sova.commands.distribution import canonical_command_names, canonical_guideline_names, find_skill_debris
        from sova.commands.distribution import install_commands as install_cmds
        from sova.commands.distribution import install_guidelines as install_guides
        from sova.commands.distribution import install_skills as install_sk
        from sova.commands.distribution import update_commands as update_cmds
        from sova.commands.distribution import update_guidelines as update_guides
        from sova.commands.distribution import update_skills as update_sk

        claude_adapter = ClaudeCodeAdapter()
        canonical_dir = get_canonical_dir()
        guidelines_dir = get_guidelines_dir()
        skills_src_dir = get_skills_dir()
        commands_dir = claude_adapter.commands_dir(project_dir)
        commands_dir.mkdir(exist_ok=True)
        rules_dir = claude_dir / "rules"
        rules_dir.mkdir(exist_ok=True)
        skills_target = claude_adapter.skills_dir(project_dir)

        if update:
            cmd_result = update_cmds(canonical_dir, commands_dir, cfg, adapter=claude_adapter, prune_stale=True)
            console.print(f"[green]Commands updated: {cmd_result.updated}, unchanged: {cmd_result.skipped}[/green]")
            if cmd_result.removed:
                console.print(f"[dim]Commands removed (retired upstream): {', '.join(cmd_result.removed)}[/dim]")
            current_cmds = canonical_command_names(canonical_dir, claude_adapter)
            for name in cmd_result.conflicts:
                console.print(f"  [yellow]! {name}: {_conflict_reason(name, current_cmds)}[/yellow]")
            guide_result = update_guides(guidelines_dir, rules_dir, cfg, prune_stale=True)
            console.print(
                f"[green]Guidelines updated: {guide_result.updated}, unchanged: {guide_result.skipped}[/green]"
            )
            if guide_result.removed:
                console.print(f"[dim]Guidelines removed (retired upstream): {', '.join(guide_result.removed)}[/dim]")
            current_guides = canonical_guideline_names(guidelines_dir)
            for name in guide_result.conflicts:
                console.print(f"  [yellow]! {name}: {_conflict_reason(name, current_guides)}[/yellow]")
            _sync_tech_guidance(project_dir, cfg)
            sk_result = update_sk(skills_src_dir, skills_target, cfg)
            console.print(f"[green]Skills updated: {sk_result.updated}, unchanged: {sk_result.skipped}[/green]")
            if sk_result.conflicts:
                for name in sk_result.conflicts:
                    console.print(f"  [yellow]! {name}: locally modified, skipped[/yellow]")
        else:
            cmd_result = install_cmds(canonical_dir, commands_dir, cfg, adapter=claude_adapter)
            console.print(f"[green]Commands installed: {cmd_result.installed}[/green]")
            guide_result = install_guides(guidelines_dir, rules_dir, cfg)
            console.print(f"[green]Guidelines installed: {guide_result.installed}[/green]")
            _sync_tech_guidance(project_dir, cfg)
            sk_result = install_sk(skills_src_dir, skills_target, cfg)
            console.print(f"[green]Skills installed: {sk_result.installed}[/green]")

        for skill_name, extras in find_skill_debris(skills_target).items():
            console.print(
                f"[yellow]Warning: .claude/skills/{skill_name}/ has leftover file(s) from a prior layout: "
                f"{', '.join(extras)}: remove them[/yellow]"
            )
    except Exception as exc:  # noqa: BLE001 (setup stage is non-fatal; any failure is reported and setup continues)
        log.warning("setup.command_install_failed", project_dir=str(project_dir), exc_info=True)
        console.print(f"[red]Command installation failed: {exc}[/red]")
        failed_stages.append("commands")

    # Stage 4.5: Runtime skills mirror (additive, non-fatal). Mirrors skills
    # into whatever non-Claude runtime adapter agent.runtime names (e.g.
    # Codex's .agents/skills/). Claude's .claude/skills/ above is installed
    # unconditionally since it's also read by the interactive session, not
    # only by agent.runtime. Kept in its own try/except, separate from Stage
    # 4: a failure here is not a command-installation failure (commands,
    # guidelines, and Claude's own skills may have all installed fine), so it
    # must not be folded into "commands" failed_stages reporting.
    try:
        from sova.agents.sync import report_runtime_skills_sync, sync_runtime_skills, warn_orphaned_runtime_artifacts
        from sova.commands.catalog import get_skills_dir

        runtime_sk_result = sync_runtime_skills(get_skills_dir(), project_dir, cfg)
        report_runtime_skills_sync(console, runtime_sk_result, cfg, warn_orphaned_runtime_artifacts(project_dir, cfg))
    except Exception as exc:  # noqa: BLE001 (setup stage is non-fatal; any failure is reported and setup continues)
        log.warning("setup.runtime_skills_sync_failed", project_dir=str(project_dir), exc_info=True)
        console.print(f"[yellow]Warning: runtime skills sync failed: {exc}[/yellow]")

    # Stage 5: RTK hook injection (non-fatal)
    try:
        _configure_rtk(cfg, claude_dir)
    except Exception as exc:  # noqa: BLE001 (setup stage is non-fatal; any failure is reported and setup continues)
        log.warning("setup.rtk_failed", project_dir=str(project_dir), exc_info=True)
        console.print(f"[yellow]Warning: RTK setup failed: {exc}[/yellow]")

    # Stage 6: MCP auto-configuration (non-fatal)
    try:
        _configure_mcp_servers(project_dir, claude_dir, cfg)
    except Exception as exc:  # noqa: BLE001 (setup stage is non-fatal; any failure is reported and setup continues)
        log.warning("setup.mcp_config_failed", project_dir=str(project_dir), exc_info=True)
        console.print(f"[yellow]Warning: MCP auto-configuration failed: {exc}[/yellow]")

    # Stage 7: Agent memory (non-fatal)
    if not update:
        try:
            _create_agent_memory(claude_dir)
        except Exception as exc:  # noqa: BLE001 (setup stage is non-fatal; any failure is reported and setup continues)
            log.warning("setup.agent_memory_failed", project_dir=str(project_dir), exc_info=True)
            console.print(f"[yellow]Warning: agent memory setup failed: {exc}[/yellow]")

    # Verify and report
    problems, install_warnings = _verify_install(project_dir, update=update)
    if "commands" in failed_stages:
        problems.append("commands/guidelines installation failed")
    if install_warnings:
        for warning in install_warnings:
            console.print(f"  [yellow]Warning: {warning}[/yellow]")
    if problems:
        console.print("\n[red]Installation incomplete: the following are missing:[/red]")
        for problem in problems:
            console.print(f"  [red]- {problem}[/red]")
        console.print("[dim]Re-run 'sova install' to retry.[/dim]")
        raise typer.Exit(code=1)

    if failed_stages:
        console.print(f"\n[yellow]Installed with warnings (failed: {', '.join(failed_stages)})[/yellow]")
    elif update:
        console.print("[green]Quick sync complete.[/green]")
    else:
        console.print(f"[green]SOVA installed in {project_dir}[/green]")

    if not no_dashboard and not update:
        console.print("[dim]Dashboard available via: sova dashboard[/dim]")


async def _apply_model_profile(project_dir: Path) -> None:
    """Fill the model settings this project has no row for from the user's saved profile (non-fatal)."""
    from sova.settings.model_profile import apply_model_profile

    result = await apply_model_profile(project_dir)
    if "error" in result:
        console.print(f"[yellow]Warning: {result['error']}[/yellow]")
        return
    if result.get("warning"):
        console.print(f"[yellow]Warning: {result['warning']}[/yellow]")
    if result["applied"]:
        console.print(f"[green]Applied the default model profile: {', '.join(result['applied'])}.[/green]")


async def _configure_git_hooks(project_dir: Path) -> None:
    """Configure core.hooksPath if .githooks/ exists."""
    githooks_dir = project_dir / ".githooks"
    if not githooks_dir.is_dir():
        return

    hooks_result = await run("git", "config", "--get", "core.hooksPath", cwd=str(project_dir))
    current = hooks_result.stdout.strip() if hooks_result.success else ""
    if current != ".githooks":
        config_result = await run("git", "config", "core.hooksPath", ".githooks", cwd=str(project_dir))
        if config_result.success:
            console.print("[green]Configured git hooks: core.hooksPath = .githooks[/green]")
        else:
            console.print("[yellow]Warning: failed to configure git hooks[/yellow]")


def _conflict_reason(name: str, current: set[str]) -> str:
    """Why a locally modified file was skipped: a retired one is never updated again, so say to delete it."""
    if name in current:
        return "locally modified, skipped"
    return "locally modified, retired upstream (delete it, or run 'sova commands update --force')"


def _sync_tech_guidance(project_dir: Path, cfg: ProjectConfig) -> None:
    """Install or update the technology guidance file and print what changed; nothing for a project that has none."""
    from sova.commands.tech_guidance import UNDETERMINED_NOTE, guidance_files, sync_tech_guidance

    result = sync_tech_guidance(project_dir, cfg)
    if result is None:
        console.print(f"  [yellow]! {UNDETERMINED_NOTE}[/yellow]")
        return
    if result.updated_files:
        console.print(f"[green]Technology guidance installed: {', '.join(result.updated_files)}[/green]")
    if result.removed:
        console.print(f"[dim]Technology guidance removed: {', '.join(result.removed)}[/dim]")
    # Detection can walk the whole tree, so it runs a second time only to word a conflict.
    current = {name for name, _ in guidance_files(project_dir, cfg)} if result.conflicts else set()
    for name in result.conflicts:
        reason = "locally modified, skipped" if name in current else "locally modified, no longer used (delete it)"
        console.print(f"  [yellow]! {name}: {reason}[/yellow]")


async def _exclude_runtime_files(project_dir: Path) -> None:
    """Append SOVA's runtime paths to the repository's ``.git/info/exclude``, skipping entries already there.

    The exclude file is local and untracked, so it never dirties the working tree or touches the project's
    ``.gitignore``. ``--git-path`` resolves to the common git dir, so a worktree writes the shared file.
    Its patterns are relative to the repository root, so a project nested below that root gets entries
    carrying its own path (``/sub/.claude/sova.db*``). An exclude file that exists but cannot be read is
    left alone with a warning rather than treated as empty, which would append the entries on every install.
    """
    result = await run("git", "rev-parse", "--git-path", "info/exclude", "--show-prefix", cwd=str(project_dir))
    lines = result.stdout.splitlines() if result.success else []
    git_path = lines[0].strip() if lines else ""
    if not git_path:
        console.print("[yellow]Warning: not a git repository; skipped .git/info/exclude update[/yellow]")
        return
    project_prefix = escape_gitignore(lines[1]) if len(lines) > 1 else ""

    exclude_path = project_dir / git_path
    wanted = [f"/{project_prefix}{entry.removeprefix('/')}" for entry in INFO_EXCLUDE_ENTRIES]
    added = append_exclude_entries(exclude_path, wanted)
    if added is None:
        log.warning("install.info_exclude_unreadable", path=str(exclude_path))
        console.print(f"[yellow]Warning: could not read {exclude_path}; skipped .git/info/exclude update[/yellow]")
    elif added:
        log.info("install.info_exclude_updated", path=str(exclude_path), added=added)


def _configure_agent_permissions(claude_dir: Path, *, update: bool) -> None:
    """Inject agent permissions into .claude/settings.json."""
    from sova.utils.permissions import check_agent_permissions, inject_agent_permissions

    has_all, missing = check_agent_permissions(claude_dir)

    if has_all:
        if not update:
            console.print("[dim]Agent permissions already configured.[/dim]")
        return

    if inject_agent_permissions(claude_dir):
        console.print("[green]Agent permissions configured.[/green]")
    else:
        has_all_after, still_missing = check_agent_permissions(claude_dir)
        if not has_all_after:
            console.print(f"[yellow]Warning: missing permissions: {', '.join(still_missing)}[/yellow]")


def _configure_rtk(cfg: ProjectConfig, claude_dir: Path) -> None:
    """Inject RTK PreToolUse hook if RTK is available and config allows it."""
    from sova.utils.rtk import inject_rtk_hook, is_rtk_available

    if not cfg.rtk.enabled:
        return

    if not is_rtk_available():
        return

    if inject_rtk_hook(claude_dir):
        console.print("[green]RTK compression hook configured.[/green]")


_PATTERNFLY_MCP_NAME = "patternfly-mcp"
_PATTERNFLY_MCP_CONFIG = {
    "command": "npx",
    "args": ["-y", "@patternfly/patternfly-mcp@latest"],
}


def _configure_mcp_servers(project_dir: Path, claude_dir: Path, cfg: ProjectConfig) -> None:
    """Auto-detect tech stack and inject relevant MCP server configs into .mcp.json."""
    from sova.utils.mcp_config import MCPWriteResult, inject_mcp_server, set_project_mcp_approval
    from sova.utils.package_json import has_dependency

    if has_dependency(project_dir, "@patternfly/react-core"):
        result = inject_mcp_server(project_dir, _PATTERNFLY_MCP_NAME, _PATTERNFLY_MCP_CONFIG)
        if result is MCPWriteResult.CHANGED:
            console.print("[green]PatternFly MCP server configured.[/green]")
        elif result is MCPWriteResult.UNCHANGED:
            console.print("[dim]PatternFly MCP server already configured.[/dim]")
        else:
            console.print("[red]Failed to configure PatternFly MCP server; see logs.[/red]")
        if result is not MCPWriteResult.ERROR:
            approval = set_project_mcp_approval(claude_dir, _PATTERNFLY_MCP_NAME, approved=True)
            if approval is MCPWriteResult.ERROR:
                console.print("[red]Failed to approve PatternFly MCP server in settings.json; see logs.[/red]")

    if cfg.mcp.atlassian.enabled:
        _configure_atlassian_mcp(project_dir, claude_dir, cfg.mcp.atlassian)
    else:
        _remove_atlassian_mcp(project_dir, claude_dir)


def _remove_atlassian_mcp(project_dir: Path, claude_dir: Path) -> None:
    """Remove a previously configured Atlassian MCP sidecar entry and its approval, if any.

    Without this, disabling ``mcp.atlassian.enabled`` (or letting its config
    drift into an invalid state) leaves a stale, still-approved sidecar entry
    (including any embedded token) available to agents.
    """
    from sova.utils.mcp_config import ATLASSIAN_MCP_NAME, remove_mcp_server, set_project_mcp_approval

    remove_mcp_server(project_dir, ATLASSIAN_MCP_NAME)
    set_project_mcp_approval(claude_dir, ATLASSIAN_MCP_NAME, approved=False)


def _configure_atlassian_mcp(project_dir: Path, claude_dir: Path, atlassian: AtlassianMCPConfig) -> None:
    """Inject the mcp-atlassian sidecar, removing any stale entry when the config is incomplete."""
    from sova.utils.mcp_config import (
        ATLASSIAN_MCP_NAME,
        MCPWriteResult,
        atlassian_config_problems,
        atlassian_token_inlined,
        build_atlassian_mcp_server_config,
        inject_mcp_server,
        set_project_mcp_approval,
    )

    problems = atlassian_config_problems(atlassian)
    if problems:
        console.print("[yellow]Atlassian MCP sidecar skipped (incomplete config):[/yellow]")
        for problem in problems:
            console.print(f"  [yellow]- {problem}[/yellow]")
        _remove_atlassian_mcp(project_dir, claude_dir)
        return

    server_config = build_atlassian_mcp_server_config(atlassian)
    embeds_token = atlassian_token_inlined(atlassian)
    result = inject_mcp_server(project_dir, ATLASSIAN_MCP_NAME, server_config, private=embeds_token)
    if result is MCPWriteResult.CHANGED:
        console.print("[green]Atlassian MCP sidecar configured in .mcp.json.[/green]")
        if embeds_token:
            console.print(
                "[yellow]Note: .mcp.json holds the Atlassian token in plaintext (file mode 600). "
                "Keep it out of version control, or clear mcp.atlassian.token and export "
                "SOVA_MCP_ATLASSIAN_TOKEN instead.[/yellow]"
            )
    elif result is MCPWriteResult.UNCHANGED:
        console.print("[dim]Atlassian MCP sidecar already up to date.[/dim]")
    else:
        console.print("[red]Failed to configure Atlassian MCP sidecar; see logs.[/red]")
        return
    approval = set_project_mcp_approval(claude_dir, ATLASSIAN_MCP_NAME, approved=True)
    if approval is MCPWriteResult.ERROR:
        console.print("[red]Failed to approve Atlassian MCP sidecar in settings.json; see logs.[/red]")
    if shutil.which("uvx") is None:
        console.print("[yellow]Note: 'uvx' not found on PATH; install uv for the sidecar to start.[/yellow]")


def _create_agent_memory(claude_dir: Path) -> None:
    """Create agent memory directory with starter files."""
    memory_dir = claude_dir / "agent-memory"
    memory_dir.mkdir(exist_ok=True)

    for name in ["MEMORY.md", "learnings.md", "review-feedback.md", "common-mistakes.md"]:
        mem_file = memory_dir / name
        if not mem_file.exists():
            mem_file.write_text(f"# {name.replace('.md', '').replace('-', ' ').title()}\n", encoding="utf-8")


async def _import_legacy_config(project_dir: Path) -> None:
    """Import an old config file before any default is stored, so its values win; exits when that is not possible.

    A database that cannot be opened ends the install too: a later stage would store defaults the file cannot replace.
    """
    from sova.config.legacy_toml import LEGACY_CONFIG_FILE, has_legacy_config
    from sova.db.session import init_db

    if not has_legacy_config(project_dir):
        return
    try:
        await init_db(project_dir)
    except Exception as exc:  # noqa: BLE001 (any failure to open the database ends the install with a clear message)
        log.warning("install.legacy_import_database_failed", project_dir=str(project_dir), exc_info=True)
        console.print(
            f"[red]Could not import {project_dir / LEGACY_CONFIG_FILE}: "
            f"the settings database cannot be opened ({type(exc).__name__})[/red]"
        )
        raise typer.Exit(code=1) from exc
    if import_legacy_config_or_exit(project_dir):
        console.print("[green]Settings of the old config file imported into the database.[/green]")


def _verify_install(project_dir: Path, *, update: bool = False) -> tuple[list[str], list[str]]:
    """Check that a SOVA installation has all critical artifacts.

    Returns (problems, warnings) where problems are fatal and warnings are advisory.
    """
    from sova.commands.catalog import get_canonical_dir
    from sova.utils.permissions import check_agent_permissions

    problems: list[str] = []
    warnings: list[str] = []

    try:
        for finding in config_source_findings(project_dir):
            if not finding.passed:
                (problems if finding.check == "config" else warnings).append(f"{finding.check}: {finding.detail}")

        commands_dir = project_dir / ".claude" / "commands"
        command_count = len(list(commands_dir.glob("*.md"))) if commands_dir.is_dir() else 0
        if command_count == 0 and get_canonical_dir().is_dir():
            problems.append(".claude/commands/ has no commands")

        if not update:
            memory_dir = project_dir / ".claude" / "agent-memory"
            if not memory_dir.is_dir():
                problems.append(".claude/agent-memory/ directory missing")

        # Agent permissions are advisory (non-fatal)
        claude_dir = project_dir / ".claude"
        has_all, missing = check_agent_permissions(claude_dir)
        if not has_all:
            warnings.append(f"agent permissions missing: {', '.join(missing)}")
    except OSError as exc:
        problems.append(f"cannot verify installation: {exc}")

    return (problems, warnings)


def uninstall(
    path: Annotated[Optional[Path], typer.Argument(help="Project directory to uninstall from.")] = None,
    remove_commands: Annotated[bool, typer.Option("--remove-commands", help="Remove SOVA-managed commands.")] = False,
    remove_rules: Annotated[bool, typer.Option("--remove-rules", help="Remove SOVA-managed guidelines/rules.")] = False,
    remove_memory: Annotated[bool, typer.Option("--remove-memory", help="Remove agent memory data.")] = False,
) -> None:
    """Remove SOVA from a project directory.

    By default keeps commands, rules, and memory. Use --remove-* flags to opt in to deleting them.
    The database, the copy of an old config file imported into it, and ephemeral files (worktrees, agent-control)
    are always removed.
    """
    _uninstall(
        path=path,
        remove_commands=remove_commands,
        remove_rules=remove_rules,
        remove_memory=remove_memory,
    )


def _uninstall_commands_step(claude_dir: Path) -> tuple[list[str], list[str]]:
    """Step 1: managed commands (opt-in removal)."""
    removed: list[str] = []
    failed: list[str] = []
    try:
        commands_dir = claude_dir / "commands"
        if commands_dir.is_dir():
            managed_count = _remove_managed_commands(commands_dir)
            if managed_count > 0:
                removed.append(f"{managed_count} managed commands")
            if not any(commands_dir.iterdir()):
                commands_dir.rmdir()
                removed.append(".claude/commands/ (empty)")
    except OSError as exc:
        failed.append(f"commands: {exc}")
    return removed, failed


def _uninstall_rules_step(claude_dir: Path) -> tuple[list[str], list[str]]:
    """Step 2: managed rules/guidelines, the technology guidance file included (opt-in removal)."""
    removed: list[str] = []
    failed: list[str] = []
    for name, label in (("rules", "managed rules"), ("guidance", "technology guidance file")):
        target = claude_dir / name
        try:
            if target.is_dir():
                managed_count = _remove_managed_commands(target)
                if managed_count > 0:
                    removed.append(f"{managed_count} {label}")
                if not any(target.iterdir()):
                    target.rmdir()
                    removed.append(f".claude/{name}/ (empty)")
        except OSError as exc:
            failed.append(f"{name}: {exc}")
    return removed, failed


def _uninstall_database_files_step(claude_dir: Path) -> tuple[list[str], list[str]]:
    """Step 3: database files and the imported config file, a copy of the same settings (always removed)."""
    from sova.config.legacy_toml import ARCHIVE_PATH

    removed: list[str] = []
    failed: list[str] = []
    for db_name in ("sova.db", "sova.db.bak", Path(ARCHIVE_PATH).name):
        db_file = claude_dir / db_name
        try:
            if db_file.is_file():
                db_file.unlink()
                removed.append(f".claude/{db_name}")
        except OSError as exc:
            failed.append(f".claude/{db_name}: {exc}")
    return removed, failed


def _uninstall_ephemeral_dirs_step(claude_dir: Path) -> tuple[list[str], list[str]]:
    """Step 4: ephemeral directories (always removed)."""
    removed: list[str] = []
    failed: list[str] = []
    for dir_name in ("worktrees", "agent-control"):
        target = claude_dir / dir_name
        try:
            if target.is_dir():
                shutil.rmtree(target)
                removed.append(f".claude/{dir_name}/")
        except OSError as exc:
            failed.append(f".claude/{dir_name}/: {exc}")
    return removed, failed


def _uninstall_rtk_hook_step(claude_dir: Path, project_dir: Path) -> tuple[list[str], list[str]]:
    """Step 5: RTK hook (always removed, SOVA-managed)."""
    removed: list[str] = []
    failed: list[str] = []
    try:
        from sova.utils.rtk import HookRemovalResult, remove_rtk_hook

        result = remove_rtk_hook(claude_dir)
        if result is HookRemovalResult.REMOVED:
            removed.append("RTK hook from .claude/settings.json")
        elif result is HookRemovalResult.ERROR:
            failed.append("RTK hook: failed to update .claude/settings.json")
    except Exception as exc:  # noqa: BLE001 (uninstall continues past any single step; failures are reported to the user)
        log.debug("uninstall.rtk_hook_failed", project_dir=str(project_dir), exc_info=True)
        failed.append(f"RTK hook: {exc}")
    return removed, failed


def _uninstall_mcp_servers_step(claude_dir: Path, project_dir: Path) -> tuple[list[str], list[str]]:
    """Step 6: MCP servers (always removed, SOVA-managed)."""
    removed: list[str] = []
    failed: list[str] = []
    try:
        from sova.utils.mcp_config import (
            ATLASSIAN_MCP_NAME,
            remove_mcp_server,
            remove_settings_mcp_server,
            set_project_mcp_approval,
        )

        labels = {_PATTERNFLY_MCP_NAME: "PatternFly MCP server", ATLASSIAN_MCP_NAME: "Atlassian MCP sidecar"}
        for name, label in labels.items():
            if remove_mcp_server(project_dir, name):
                removed.append(f"{label} from .mcp.json")
            if remove_settings_mcp_server(claude_dir, name):
                removed.append(f"{label} from .claude/settings.json (legacy)")
            set_project_mcp_approval(claude_dir, name, approved=False)
    except Exception as exc:  # noqa: BLE001 (uninstall continues past any single step; failures are reported to the user)
        log.debug("uninstall.mcp_servers_failed", project_dir=str(project_dir), exc_info=True)
        failed.append(f"MCP servers: {exc}")
    return removed, failed


def _uninstall_permissions_step(claude_dir: Path, project_dir: Path) -> tuple[list[str], list[str]]:
    """Step 6b: agent permission entries SOVA added (always removed, SOVA-managed)."""
    removed: list[str] = []
    failed: list[str] = []
    try:
        from sova.utils.permissions import PermissionRemovalResult, remove_agent_permissions

        result = remove_agent_permissions(claude_dir)
        if result is PermissionRemovalResult.CHANGED:
            removed.append("agent permissions from .claude/settings.json")
        elif result is PermissionRemovalResult.ERROR:
            failed.append("agent permissions: failed to update .claude/settings.json")
    except Exception as exc:  # noqa: BLE001 (uninstall continues past any single step; failures are reported to the user)
        log.debug("uninstall.permissions_failed", project_dir=str(project_dir), exc_info=True)
        failed.append(f"agent permissions: {exc}")
    return removed, failed


def _uninstall_agent_memory_step(claude_dir: Path) -> tuple[list[str], list[str]]:
    """Step 7: agent memory (opt-in removal)."""
    removed: list[str] = []
    failed: list[str] = []
    try:
        memory_dir = claude_dir / "agent-memory"
        if memory_dir.is_dir():
            shutil.rmtree(memory_dir)
            removed.append(".claude/agent-memory/")
    except OSError as exc:
        failed.append(f"agent memory: {exc}")
    return removed, failed


def _uninstall_empty_claude_dir_step(claude_dir: Path) -> list[str]:
    """Step 8: remove .claude/ if empty."""
    removed: list[str] = []
    try:
        if claude_dir.is_dir() and not any(claude_dir.iterdir()):
            claude_dir.rmdir()
            removed.append(".claude/ (empty)")
    except OSError:
        pass
    return removed


def _uninstall_registry_entry_step(project_dir: Path) -> tuple[list[str], list[str]]:
    """Step 9: unregister from project registry."""
    removed: list[str] = []
    failed: list[str] = []
    try:
        from sova.config.registry import list_projects, unregister_project

        for slug, reg_path in list_projects().items():
            if Path(reg_path).resolve() == project_dir:
                unregister_project(slug)
                removed.append(f"registry entry ({slug})")
                break
    except Exception as exc:  # noqa: BLE001 (uninstall continues past any single step; failures are reported to the user)
        log.debug("uninstall.registry_failed", project_dir=str(project_dir), exc_info=True)
        failed.append(f"registry: {exc}")
    return removed, failed


def _uninstall(
    *,
    path: Path | None,
    remove_commands: bool = False,
    remove_rules: bool = False,
    remove_memory: bool = False,
) -> list[str]:
    project_dir = resolve_cli_project(path)

    if not project_dir.is_dir():
        console.print(f"[red]Directory not found: {project_dir}[/red]")
        raise typer.Exit(code=1)

    claude_dir = project_dir / ".claude"
    removed: list[str] = []
    failed: list[str] = []

    opt_in_steps: list[tuple[bool, Callable[[], tuple[list[str], list[str]]]]] = [
        (remove_commands, lambda: _uninstall_commands_step(claude_dir)),
        (remove_rules, lambda: _uninstall_rules_step(claude_dir)),
    ]
    always_steps: list[Callable[[], tuple[list[str], list[str]]]] = [
        lambda: _uninstall_database_files_step(claude_dir),
        lambda: _uninstall_ephemeral_dirs_step(claude_dir),
        lambda: _uninstall_rtk_hook_step(claude_dir, project_dir),
        lambda: _uninstall_mcp_servers_step(claude_dir, project_dir),
        lambda: _uninstall_permissions_step(claude_dir, project_dir),
    ]
    trailing_opt_in_steps: list[tuple[bool, Callable[[], tuple[list[str], list[str]]]]] = [
        (remove_memory, lambda: _uninstall_agent_memory_step(claude_dir)),
    ]

    for enabled, step in opt_in_steps:
        if enabled:
            step_removed, step_failed = step()
            removed.extend(step_removed)
            failed.extend(step_failed)

    for step in always_steps:
        step_removed, step_failed = step()
        removed.extend(step_removed)
        failed.extend(step_failed)

    for enabled, step in trailing_opt_in_steps:
        if enabled:
            step_removed, step_failed = step()
            removed.extend(step_removed)
            failed.extend(step_failed)

    removed.extend(_uninstall_empty_claude_dir_step(claude_dir))

    registry_removed, registry_failed = _uninstall_registry_entry_step(project_dir)
    removed.extend(registry_removed)
    failed.extend(registry_failed)

    if removed:
        console.print(f"[green]SOVA uninstalled from {project_dir}[/green]")
        for item in removed:
            console.print(f"  [dim]- {item}[/dim]")
    else:
        console.print("[yellow]No SOVA artifacts found to remove.[/yellow]")

    if failed:
        for item in failed:
            console.print(f"  [red]Failed: {item}[/red]")

    return failed


def _remove_managed_commands(commands_dir: Path) -> int:
    """Remove SOVA-managed commands, leaving local ones. Returns count removed."""
    from sova.commands.manifest import MANIFEST_FILENAME, read_manifest

    manifest = read_manifest(commands_dir)
    if manifest is None:
        return 0

    count = 0
    base_dir = commands_dir.resolve()
    for filename, entry in manifest.commands.items():
        if entry.managed:
            cmd_file = (commands_dir / filename).resolve()
            if not cmd_file.is_relative_to(base_dir):
                continue
            if cmd_file.exists():
                cmd_file.unlink()
                count += 1

    manifest_file = commands_dir / MANIFEST_FILENAME
    if manifest_file.exists():
        manifest_file.unlink()

    return count


def setup(
    path: Annotated[Optional[Path], typer.Argument(help="Project directory.")] = None,
) -> None:
    """Run the interactive setup wizard."""
    asyncio.run(_setup(path=path))


async def _detect_github_repo(project_dir: Path) -> str:
    """Detect the GitHub owner/repo from git remote origin."""
    try:
        result = await run("git", "remote", "get-url", "origin", cwd=project_dir)
    except OSError:
        return ""
    if not result.success:
        return ""
    origin = result.stdout.strip()
    # Handles SSH aliases like github.com-personal.
    # Anchored to match only github.com hosts (not e.g. notgithub.com).
    m = re.search(r"(?:^|@|//)github\.com[^:/]*[:/](.+?)(?:\.git)?$", origin)
    return m.group(1) if m else ""


async def _detect_github_user(repo: str) -> str:
    """Detect the GitHub user from repo owner, verifying gh auth."""
    if not repo or "/" not in repo:
        return ""
    candidate = repo.split("/")[0]
    try:
        check = await run("gh", "auth", "token", "--user", candidate)
    except OSError:
        return ""
    if check.success and check.stdout.strip():
        return candidate
    return ""


def _detect_test_command(project_dir: Path) -> str:
    """Detect the appropriate test command for the project."""
    if (project_dir / "package.json").exists():
        return "npm test"
    if (project_dir / "Cargo.toml").exists():
        return "cargo test"
    if (project_dir / "go.mod").exists():
        return "go test ./..."
    return "make test"


async def _setup(*, path: Path | None) -> None:
    project_dir = resolve_cli_project(path)

    if not project_dir.is_dir():
        console.print(f"[red]Directory not found: {project_dir}[/red]")
        raise typer.Exit(code=1)

    repo = await _detect_github_repo(project_dir)
    github_user = await _detect_github_user(repo)

    console.print("[bold]SOVA Setup Wizard[/bold]\n")
    console.print(f"Project: {project_dir}")
    if repo:
        console.print(f"Detected repo: {repo}")
    if github_user:
        console.print(f"Detected GitHub user: {github_user}")

    test_cmd = _detect_test_command(project_dir)

    _exit_if_config_db_unreadable(project_dir)

    # Initialize DB and save config
    try:
        from sova.db.session import init_db

        await init_db(project_dir)
    except (OSError, SQLAlchemyError) as exc:
        console.print(f"[red]Database initialization failed: {exc}[/red]")
        raise typer.Exit(code=1)

    config = _default_config(repo=repo, test_cmd=test_cmd, github_user=github_user)
    import_legacy_config_or_exit(project_dir)
    try:
        from sova.config.db_loader import save_setup_config

        async with await get_session(project_dir=project_dir) as session:
            async with session.begin():
                # What an old config file set wins over these detected defaults.
                saved = await save_setup_config(session, config, stored_wins=True)
        invalidate_config_cache(project_dir)
        if saved.written:
            console.print("\n[green]Configuration saved to database.[/green]")
        else:
            console.print("\nThe stored configuration was not changed.")
        if saved.kept:
            # Names only: a stored value can be a secret.
            console.print(
                f"[yellow]Kept stored values for: {', '.join(saved.kept)} (change with sova config set)[/yellow]"
            )
    except Exception as exc:  # noqa: BLE001 (any save failure aborts the wizard with a clear message)
        console.print(f"[red]Failed to save configuration: {exc}[/red]")
        raise typer.Exit(code=1)

    # Run install
    await _install(path=project_dir, no_dashboard=False, update=False)

    # Offer to create starter phase milestones
    await _offer_starter_milestones(project_dir)


def _exit_if_config_db_unreadable(project_dir: Path) -> None:
    """Exit 1 when settings written to this project's database could not be read back by load_config()."""
    from sova.config.db_loader import config_db_unreadable_reason

    reason = config_db_unreadable_reason(project_dir)
    if reason is not None:
        console.print(f"[red]Configuration not saved: {reason}[/red]")
        raise typer.Exit(code=1)


async def _offer_starter_milestones(project_dir: Path) -> None:
    """Offer to create default phase milestones on the tracker."""
    try:
        cfg = load_config(project_dir)
    except (FileNotFoundError, ValueError, KeyError):
        return

    if not cfg.task_source.type:
        return
    if cfg.task_source.type == "github" and not cfg.github_repo:
        return

    try:
        create_adapter(cfg)
    except ValueError:
        return

    console.print("\n[bold]Phase Milestones[/bold]")
    console.print("SOVA uses milestones to organize work into phases:")
    for title in DEFAULT_PHASE_TITLES:
        console.print(f"  - {title}")

    create = typer.confirm("Create these milestones on the tracker?", default=True)
    if not create:
        console.print("[dim]Skipped milestone creation.[/dim]")
        return

    result = await create_starter_milestones(project_dir)
    if result.get("status") == "error":
        console.print(f"[red]Failed: {result.get('detail', 'Unknown error')}[/red]")
        return

    created = result.get("created", [])
    skipped = result.get("skipped", [])
    failed = result.get("failed", [])

    if created:
        console.print(f"[green]Created {len(created)} milestones: {', '.join(created)}[/green]")
    if skipped:
        console.print(f"[yellow]Skipped {len(skipped)} (already exist): {', '.join(skipped)}[/yellow]")
    if failed:
        for f in failed:
            console.print(f"[red]Failed: {f['title']}: {f['error']}[/red]")


def _default_config(repo: str = "", test_cmd: str = "make test", github_user: str = "") -> dict:
    """Return default config as a dict for DB storage."""
    return {
        "github_repo": repo,
        "github_user": github_user,
        "base_branch": "main",
        "test_cmd": test_cmd,
        "lint_cmd": "make lint",
        "check_cmd": "",
        "task_source": {"type": "github"},
        # No agent.model row: the built-in default (opus) applies, and a saved model profile may fill it in.
        "agent": {"max_budget": "10.00"},
        "review": {"enabled": True},
        "triage": {"auto_label": True, "min_confidence": 0.7},
        "roles": {"default": "developer"},
    }
