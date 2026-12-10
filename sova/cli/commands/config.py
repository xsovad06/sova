"""Show and edit DB-backed project configuration.

`sova config` prints a summary; `sova config get KEY` prints one value;
`sova config set KEY VALUE` writes one registered setting. All three are
config-tolerant (`config` is registered in `_CONFIG_TOLERANT_COMMANDS`, which
covers its subcommands): `set` is the documented way to repair a config that no
longer loads, so an unloadable config must not abort it.

Writes go through `sova.settings.store.update_config()`, the same validated path
the dashboard uses, so the CLI cannot persist a value the UI would reject.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Optional

import typer
from rich.console import Console
from rich.table import Table

from sova.cli._project import resolve_cli_project
from sova.config.loader import load_config

if TYPE_CHECKING:
    from sova.config.settings_meta import SettingMeta

console = Console(stderr=True)

config_app = typer.Typer(no_args_is_help=False, help="Show or edit project configuration.")

_PROJECT_OPTION = typer.Option("--project", "-p", help="Project directory.")


def _echo_config_error(exc: Exception) -> None:
    """Report an unloadable config, and the two ways to repair it, on stderr.

    Reaching here means the config is unloadable, which `sova config set`
    exists to fix for a database-backed value. `load_config()` applies
    environment overrides after the database, so an invalid `SOVA_*`-prefixed
    env var needs correcting or removing instead.
    """
    typer.echo(f"Configuration error: {exc}", err=True)
    typer.echo("Repair a database-backed key with: sova config set <key> <value>", err=True)
    typer.echo("If a SOVA_* environment variable is set, correct or unset it instead.", err=True)


def _show_config(project: Path | None) -> None:
    """Print a summary of the most commonly inspected settings."""
    try:
        cfg = load_config(project)
    except Exception as exc:  # noqa: BLE001 (a rejected config, unreadable TOML and a bad DB row all land here)
        _echo_config_error(exc)
        raise typer.Exit(code=1) from exc

    table = Table(title="SOVA Configuration", show_header=True)
    table.add_column("Setting", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("github_repo", cfg.github_repo or "(not set)")
    table.add_row("github_user", cfg.github_user or "(not set)")
    table.add_row("base_branch", cfg.base_branch)
    table.add_row("task_source", cfg.task_source.type)
    table.add_row("agent.model", cfg.agent.model)
    table.add_row("agent.max_budget", str(cfg.agent.max_budget))
    table.add_row("review.enabled", str(cfg.review.enabled))
    table.add_row("review.revise_severity", str(cfg.review.revise_severity))
    table.add_row("review.rereview_revise_severity", str(cfg.review.rereview_revise_severity))
    table.add_row("review.block_severity", str(cfg.review.block_severity))
    table.add_row("roles.default", cfg.roles.default)
    table.add_row("commit.format", cfg.commit.format)
    table.add_row("triage.auto_label", str(cfg.triage.auto_label))

    console.print(table)


@config_app.callback(invoke_without_command=True)
def config(
    ctx: typer.Context,
    project: Annotated[Optional[Path], _PROJECT_OPTION] = None,
) -> None:
    """Show the current configuration."""
    if ctx.invoked_subcommand is not None:
        return
    _show_config(project)


@config_app.command("get")
def get_setting(
    key: Annotated[str, typer.Argument(help="Dotted setting key, e.g. task_source.jira_jql_filter")],
    project: Annotated[Optional[Path], _PROJECT_OPTION] = None,
) -> None:
    """Print one configuration value, resolved through `load_config()`.

    Reuses the settings registry's `META_BY_KEY` key universe and
    `sova.settings.store`'s `flatten_dict()` and `get_config()` masking, so
    `get` and `set` cannot drift apart on which keys exist or which of them
    are credentials.
    """
    from sova.config.settings_meta import META_BY_KEY
    from sova.settings.store import flatten_dict, get_config, routing_task

    # Both checks that depend only on the key run before the config is loaded,
    # so an unknown key reports itself as such even when the config is
    # unloadable (this command is config-tolerant), and a secret never needs a
    # load at all.
    step = routing_task(key)
    meta = META_BY_KEY.get(key)
    if meta is None and step is None:
        typer.echo(f"Unknown setting: '{key}'", err=True)
        raise typer.Exit(code=1)

    if meta is not None and meta.value_type == "secret":
        typer.echo("(secret)")
        return

    # Loaded here rather than through `_get_raw_config()`, which collapses every
    # failure into "No configuration found": the actual validation error is what
    # tells the operator which key to repair.
    try:
        cfg = load_config(resolve_cli_project(project))
    except Exception as exc:  # noqa: BLE001 (a rejected config, unreadable TOML and a bad DB row all land here)
        _echo_config_error(exc)
        raise typer.Exit(code=1) from exc

    if step is not None:
        _echo_route(key, step, cfg.llm.routing)
        return

    flat: dict = {}
    flatten_dict("", cfg.model_dump(), flat)
    # Read the value back through the settings store's own masking helper, so the
    # `secret` return above is an optimization rather than the only thing
    # standing between a credential and stdout.
    value = get_config(raw=flat).get(key)
    if value is None:
        typer.echo("")
    elif isinstance(value, (list, dict)):
        typer.echo(json.dumps(value))
    else:
        typer.echo(str(value))


def _echo_route(key: str, step: str, routing: dict[str, str]) -> None:
    """Print one route of the routing table; an unset or unknown step exits 1, so it never reads as an empty value."""
    from sova.llm.routing import ROUTING_KEYS

    model = routing.get(step)
    if model is None:
        reason = "is not set" if step in ROUTING_KEYS else "is not a routing key"
        typer.echo(f"{key} {reason}", err=True)
        raise typer.Exit(code=1)
    typer.echo(model)


@config_app.command("set")
def set_setting(
    key: Annotated[str, typer.Argument(help="Setting key, e.g. awareness.providers")],
    value: Annotated[
        str,
        typer.Argument(
            help="New value. Lists accept JSON or comma-separated text. For a secret, '-' reads it from stdin."
        ),
    ],
    project: Annotated[Optional[Path], _PROJECT_OPTION] = None,
) -> None:
    """Set one configuration value in the project database."""
    import asyncio

    from sova.config.settings_meta import META_BY_KEY
    from sova.settings.store import update_config

    meta = META_BY_KEY.get(key)
    if value == "-" and meta is not None and meta.value_type == "secret":
        # A secret passed as an argument is visible to every user in the process list while this runs.
        import sys

        value = sys.stdin.read().rstrip("\r\n")

    project_dir = resolve_cli_project(project)
    result = asyncio.run(update_config(project_dir, key=key, value=value))

    error = result.get("error")
    if error:
        typer.echo(error, err=True)
        raise typer.Exit(code=1)

    if result.get("unchanged"):
        console.print(f"[yellow]{key} unchanged.[/yellow]")
        return

    if meta is not None and meta.value_type == "secret":
        console.print(f"[green]{key} = (secret, updated)[/green]")
        warning = result.get("warning")
        if warning:
            console.print(f"[yellow]{warning}[/yellow]")
        return

    console.print(f"[green]{key} cleared.[/green]" if result.get("cleared") else f"[green]{key} = {value}[/green]")
    if result.get("warning"):
        console.print(f"[yellow]{result['warning']}[/yellow]")
    _warn_if_reload_required(key, meta)


def _warn_if_reload_required(key: str, meta: SettingMeta | None) -> None:
    """Warn when a running `sova server`/dashboard will not pick up this change.

    Unlike the dashboard's `POST /settings/config`, this command runs in its own
    process and has no way to dispatch a reload into an already-running server:
    the daemons, the LLM provider singleton, and the agent runtime all live in
    that other process's memory. Reuses the reload classification in
    `sova.config.settings_meta` that the dashboard dispatches on (never a
    second copy of it), so this warning cannot drift from what the dashboard
    actually treats as live-reloadable.
    """
    from sova.config.settings_meta import RESTART_REQUIRED_PREFIXES, match_reload_target

    requires_restart = (meta is not None and meta.requires_restart) or any(
        key == prefix.rstrip(".") or key.startswith(prefix) for prefix in RESTART_REQUIRED_PREFIXES
    )
    if requires_restart:
        console.print(
            "[yellow]Restart a running `sova server`/dashboard for this project for this to take effect.[/yellow]"
        )
    elif match_reload_target(key) is not None or key == "max_parallel_agents":
        console.print(
            "[yellow]If `sova server`/dashboard is running for this project, restart it (or use the dashboard "
            "settings page instead) for this change to take effect immediately.[/yellow]"
        )
