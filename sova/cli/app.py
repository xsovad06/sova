"""SOVA CLI entry point."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console

from sova.cli._project import import_legacy_config_or_exit
from sova.cli.commands.admin import cleanup, costs, status
from sova.cli.commands.assess import app as assess_app
from sova.cli.commands.audit import app as audit_app
from sova.cli.commands.board import app as board_app
from sova.cli.commands.briefing import briefing
from sova.cli.commands.checks import app as checks_app
from sova.cli.commands.commands import app as commands_app
from sova.cli.commands.config import config_app
from sova.cli.commands.db import app as db_app
from sova.cli.commands.doctor import doctor
from sova.cli.commands.finish_address import finish_address
from sova.cli.commands.harden import harden
from sova.cli.commands.mcp import app as mcp_app
from sova.cli.commands.pr import (
    address_pr,
    handoff_summary,
    linked_issues,
    maintain_pr,
    merge_subject,
    pr_verdict,
    review_pr,
)
from sova.cli.commands.pr_phases import app as pr_phases_app
from sova.cli.commands.project import install, setup, uninstall
from sova.cli.commands.retro import app as retro_app
from sova.cli.commands.run import parallel, run_issue, watch
from sova.cli.commands.server import app as server_app
from sova.cli.commands.supervisor import app as supervisor_app
from sova.cli.commands.triage import triage
from sova.config.loader import load_config

app = typer.Typer(
    name="sova",
    help="SOVA: an autonomous AI development crew.",
    no_args_is_help=True,
    rich_markup_mode="rich",
)

# Core workflow
app.command(name="run")(run_issue)
app.command(name="watch")(watch)
app.command(name="parallel")(parallel)

# Triage
app.command(name="triage")(triage)
app.command(name="harden")(harden)

# Project
app.command(name="install")(install)
app.command(name="setup")(setup)
app.command(name="uninstall")(uninstall)

# PR
app.command(name="address-pr")(address_pr)
app.command(name="maintain-pr")(maintain_pr)
app.command(name="review-pr")(review_pr)
app.command(name="linked-issues")(linked_issues)
app.command(name="pr-verdict")(pr_verdict)
app.command(name="merge-subject")(merge_subject)
app.command(name="handoff-summary")(handoff_summary)
app.command(name="finish-address")(finish_address)

# Configuration
app.add_typer(config_app, name="config")

# Admin
app.command(name="status")(status)
app.command(name="costs")(costs)
app.command(name="cleanup")(cleanup)
app.command(name="doctor")(doctor)
app.command(name="briefing")(briefing)

# MCP (subcommand group)
app.add_typer(mcp_app)

# Commands (subcommand group)
app.add_typer(commands_app)

# Server (subcommand group)
app.add_typer(server_app)

# Supervisor (subcommand group)
app.add_typer(supervisor_app)

# Assess (subcommand group)
app.add_typer(assess_app)

# Database (subcommand group)
app.add_typer(db_app)

# Checks cache (subcommand group)
app.add_typer(checks_app)

# Project board (subcommand group)
app.add_typer(board_app)

# Health-audit gate verdicts (subcommand group)
app.add_typer(audit_app)

# Review retrospective: repeats of recorded rules per merged PR (subcommand group)
app.add_typer(retro_app)

# Mechanical /pr and /integrate-pr phases, one verdict line each (subcommand group)
app.add_typer(pr_phases_app)

console = Console(stderr=True)


# Commands that must still run when the project config is unloadable. `sova
# doctor` exists to diagnose exactly that state and already reports config
# failures as failed checks rather than crashing; `sova config set` is how the
# operator repairs the offending key, so it must not be aborted by it either.
# `sova audit`, `sova board` and `sova pr` back the distributed health-audit command's gates
# and never use the LLM provider, so a broken provider setting must not block them.
_CONFIG_TOLERANT_COMMANDS = frozenset({"doctor", "config"})

# Commands that never use the LLM provider, so the callback skips provider setup for them entirely. Catching the
# config errors is not enough: load_config() can also raise OSError, sqlite3.Error or SQLAlchemyError (an unreadable
# or locked database), which would escape the callback as a traceback and take both health-audit gates down.
_LLM_FREE_COMMANDS = frozenset({"audit", "board", "checks", "pr"})


def _init_llm_provider() -> None:
    """Initialize the global LLM provider and agent runtime from project config."""
    from sova.ipc.runtime import reload_runtime
    from sova.llm.client import reload_provider

    cfg = load_config()
    reload_provider(cfg)
    reload_runtime(cfg)


def version_callback(value: bool) -> None:
    if value:
        from sova.utils.version import get_git_sha, get_version

        git_sha = get_git_sha()
        suffix = f" ({git_sha})" if git_sha else ""
        typer.echo(f"sova {get_version()}{suffix}")
        raise typer.Exit()


@app.callback()
def main(
    ctx: typer.Context,
    version: Annotated[
        Optional[bool],
        typer.Option("--version", "-v", callback=version_callback, is_eager=True, help="Show version and exit."),
    ] = None,
) -> None:
    """SOVA: an autonomous AI development crew."""
    from sova.dashboard.run_hooks import register_dashboard_run_hooks

    # Every command may host runs (a standalone supervisor), and run code announces what it did through hooks the
    # dashboard provides.
    register_dashboard_run_hooks()
    if ctx.invoked_subcommand in _LLM_FREE_COMMANDS:
        return
    try:
        _init_llm_provider()
    except (RuntimeError, ValueError, ImportError) as exc:
        # RuntimeError: load_config() rejected the merged config. ValueError:
        # unknown provider or runtime type. ImportError: the provider's
        # optional extra (litellm, anthropic) is not installed. All three are
        # configuration problems, so none of them should surface a traceback.
        typer.echo(f"Configuration error: {exc}", err=True)
        if ctx.invoked_subcommand in _CONFIG_TOLERANT_COMMANDS:
            typer.echo(f"Continuing: 'sova {ctx.invoked_subcommand}' runs without an LLM provider.", err=True)
            return
        raise typer.Exit(code=1) from exc


@app.command(name="init-db")
def init_db_cmd(
    project: Annotated[Optional[Path], typer.Option("--project", "-p", help="Project directory.")] = None,
) -> None:
    """Initialize the SOVA database."""
    import asyncio

    from sova.db.session import init_db

    asyncio.run(init_db(project))
    if project is not None:
        import_legacy_config_or_exit(project.resolve())
    console.print("[green]Database initialized successfully.[/green]")


@app.command()
def dashboard(
    project: Annotated[Optional[Path], typer.Option("--project", "-p", help="Project directory.")] = None,
    host: Annotated[str, typer.Option("--host", help="Host to bind to.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", help="Port to serve on.")] = 8111,
    reload: Annotated[bool, typer.Option("--reload", help="Auto-reload on source changes.")] = False,
    verbose: Annotated[
        bool, typer.Option("--verbose", "-v", help="Show every log event, not only what matters.")
    ] = False,
) -> None:
    """Start the SOVA dashboard web UI."""
    import uvicorn

    console.print(f"[cyan]Starting SOVA dashboard at http://{host}:{port}[/cyan]")

    if reload:
        import os

        if project:
            os.environ["SOVA_DASHBOARD_PROJECT"] = str(project.resolve())
        os.environ["SOVA_DASHBOARD_HOST"] = host
        os.environ["SOVA_DASHBOARD_PORT"] = str(port)
        if verbose:
            os.environ["SOVA_DASHBOARD_VERBOSE"] = "1"
        sova_root = Path(__file__).resolve().parent.parent
        # Watch only dashboard and CLI modules to avoid triggering reloads on core logic changes.
        # Core modules (ipc, core, roles) require full restart to maintain agent state integrity.
        reload_dirs = [
            str(sova_root / "dashboard"),
            str(sova_root / "cli"),
        ]
        console.print("[dim]Watching dashboard and CLI modules for changes[/dim]")
        uvicorn.run(
            "sova.dashboard.app:create_app",
            factory=True,
            host=host,
            port=port,
            log_level="info",
            access_log=False,
            reload=True,
            reload_dirs=reload_dirs,
            timeout_graceful_shutdown=5,
        )
    else:
        from sova.dashboard.app import create_app

        app = create_app(project_dir=project, host=host, port=port, verbose_log=verbose)
        # log_config=None: uvicorn's own messages go through SOVA's readable console instead of a second format.
        uvicorn.run(app, host=host, port=port, log_level="info", log_config=None, access_log=False)
