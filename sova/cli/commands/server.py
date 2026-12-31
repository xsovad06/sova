"""CLI commands: sova server start/stop/status."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console

from sova.cli._project import resolve_cli_project
from sova.config.loader import load_config
from sova.db.session import get_session

app = typer.Typer(
    name="server",
    help="Manage the SOVA server daemon (dashboard + scheduler).",
    no_args_is_help=True,
)

console = Console(stderr=True)

# PrivateTmp=true in the generated systemd unit gives it its own /tmp, isolated
# from these host roots (see install_service()). A module-level tuple, not an
# inline literal, so tests can patch it: pytest's own tmp_path fixture lives
# under the host's real /tmp on Linux, which would otherwise make this check
# fire on unrelated test fixtures that have nothing to do with it.
# S5443 flags any literal /tmp or /var/tmp reference as an unsafe write to a
# publicly writable directory; these two are read-only comparison roots this
# module never writes through, so nothing here is subject to that risk.
_PRIVATE_TMP_ROOTS = (Path("/tmp").resolve(), Path("/var/tmp").resolve())  # NOSONAR

# launchd starts a LaunchAgent with PATH=/usr/bin:/bin:/usr/sbin:/sbin (measured on macOS 26.7), which misses
# ~/.local/bin and /opt/homebrew/bin, where sova, claude and gh usually live. The server finds these by name
# (shutil.which, and a bare `sova run` for pipeline agents), so the generated plist sets PATH to the directory
# of each one found at install time, ahead of that default. Each tool's directory comes before the sova binary's
# so a same-named copy beside sova never shadows the one the installer chose. `node` is listed because an
# npm-installed claude has a `#!/usr/bin/env node` shebang. Directories are not symlink-resolved: a Homebrew
# binary resolves into a versioned Cellar directory that the next upgrade removes.
_LAUNCHD_DEFAULT_PATH = ("/usr/bin", "/bin", "/usr/sbin", "/sbin")
_LAUNCHD_PATH_TOOLS = ("claude", "node", "gh", "git", "codex", "terminal-notifier", "uvx")


def _launchd_path(sova_bin: str) -> str:
    """PATH for the launchd plist: each resolved tool's directory, the sova binary's, then launchd's default."""
    import shutil

    dirs = []
    for tool in _LAUNCHD_PATH_TOOLS:
        found = shutil.which(tool)
        if found:
            dirs.append(str(Path(found).parent))
    dirs.append(str(Path(sova_bin).parent))
    dirs.extend(_LAUNCHD_DEFAULT_PATH)
    return ":".join(dict.fromkeys(dirs))


def _start_server(
    project: Path | None, host: str, port: int, no_scheduler: bool, multi: bool | None, *, verbose: bool = False
) -> None:
    """Common server startup logic."""
    from sova.scheduler.server import SOVAServer, resolve_multi_mode

    resolved_dir = resolve_cli_project(project)
    config = load_config(resolved_dir)

    multi = resolve_multi_mode(project, multi)
    if multi:
        from sova.config.registry import SharedDatabaseError, check_database_isolation

        try:
            check_database_isolation()
        except SharedDatabaseError as exc:
            console.print(f"[red]Error: {exc}[/red]")
            raise typer.Exit(code=1) from exc

    if no_scheduler:
        config.server.scheduler_enabled = False

    config.server.host = host
    config.server.port = port

    console.print(f"[cyan]Starting SOVA server at http://{host}:{port}[/cyan]")
    if multi:
        console.print("[cyan]Mode: multi-project[/cyan]")
    if config.server.scheduler_enabled and not multi:
        console.print("[cyan]Scheduler: enabled[/cyan]")
    elif not multi:
        console.print(
            "[dim]Scheduler: disabled (to pick up issues automatically: "
            "sova config set server.scheduler_enabled true)[/dim]"
        )

    server = SOVAServer(
        config=config,
        project_dir=resolved_dir if not multi else None,
        host=host,
        port=port,
        multi_project=multi,
        verbose_log=verbose,
    )
    server.run()


@app.command()
def start(
    project: Annotated[Optional[Path], typer.Option("--project", "-p", help="Project directory.")] = None,
    host: Annotated[str, typer.Option("--host", help="Host to bind to.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", help="Port to serve on.")] = 8111,
    no_scheduler: Annotated[bool, typer.Option("--no-scheduler", help="Start dashboard only, no watch loop.")] = False,
    multi: Annotated[
        Optional[bool],
        typer.Option("--multi/--no-multi", help="Multi-project mode. Auto-detected when omitted."),
    ] = None,
    verbose: Annotated[
        bool, typer.Option("--verbose", "-v", help="Show every log event, not only what matters.")
    ] = False,
) -> None:
    """Start the SOVA server (dashboard + scheduler)."""
    from sova.scheduler.server import _is_port_listening, locate_running_server, resolve_multi_mode

    resolved_dir = resolve_cli_project(project)
    config = load_config(resolved_dir)

    # Refusing to start stops nothing, so the lookup always reaches the other mode's PID file too.
    primary_multi = resolve_multi_mode(project, multi)
    found_multi, existing_pid = locate_running_server(config, resolved_dir, primary_multi, fallback=True)
    # A named --project or --multi/--no-multi may deliberately run a second server on another port, so a
    # server found only through the fallback blocks it when it holds this host:port (uvicorn runs the
    # lifespan, and so the scheduler, before it binds: a same-port start must fail here, not there).
    named = project is not None or multi is not None
    if existing_pid is not None and (not named or found_multi == primary_multi or _is_port_listening(host, port)):
        console.print(f"[yellow]Server already running (PID {existing_pid}).[/yellow]")
        raise typer.Exit(code=1)

    _start_server(project, host, port, no_scheduler, multi, verbose=verbose)


@app.command()
def stop(
    project: Annotated[Optional[Path], typer.Option("--project", "-p", help="Project directory.")] = None,
    multi: Annotated[
        Optional[bool],
        typer.Option("--multi/--no-multi", help="Stop only the multi-project hub (or only a single-project server)."),
    ] = None,
) -> None:
    """Stop the running SOVA server."""
    from sova.scheduler.server import (
        StopResult,
        _is_port_listening,
        locate_running_server,
        pid_scope_dir,
        resolve_multi_mode,
        stop_server,
    )

    resolved_dir = resolve_cli_project(project)
    config = load_config(resolved_dir)

    # A named mode (--project or --multi/--no-multi) reads only that mode's PID file, so it never stops a server it
    # did not address; the hub's service unit passes --multi for that reason.
    found_multi, _ = locate_running_server(
        config, resolved_dir, resolve_multi_mode(project, multi), fallback=project is None and multi is None
    )
    result = stop_server(config, project_dir=pid_scope_dir(resolved_dir, found_multi))
    if result is StopResult.STOPPED:
        console.print("[green]Server stopped.[/green]")
    elif result is StopResult.FAILED:
        console.print("[red]Server did not stop; the process may still be alive.[/red]")
        raise typer.Exit(code=1)
    elif _is_port_listening(config.server.host, config.server.port):
        console.print(f"[red]Server did not stop; still listening on {config.server.host}:{config.server.port}.[/red]")
        raise typer.Exit(code=1)
    else:
        console.print("[yellow]Server is not running.[/yellow]")


@app.command()
def status(
    project: Annotated[Optional[Path], typer.Option("--project", "-p", help="Project directory.")] = None,
) -> None:
    """Show the SOVA server status."""
    from sova.scheduler.server import _is_port_listening, locate_running_server, resolve_multi_mode

    resolved_dir = resolve_cli_project(project)
    config = load_config(resolved_dir)
    _, pid = locate_running_server(config, resolved_dir, resolve_multi_mode(project), fallback=project is None)

    if pid is not None:
        console.print(f"[green]Server is running (PID {pid}).[/green]")
    elif _is_port_listening(config.server.host, config.server.port):
        console.print(
            f"[yellow]Server appears to be running on {config.server.host}:{config.server.port}, "
            "but no PID file was found (orphaned).[/yellow]"
        )
    else:
        console.print("[dim]Server is not running.[/dim]")


@app.command()
def restart(
    project: Annotated[Optional[Path], typer.Option("--project", "-p", help="Project directory.")] = None,
    host: Annotated[str, typer.Option("--host", help="Host to bind to.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", help="Port to serve on.")] = 8111,
    no_scheduler: Annotated[bool, typer.Option("--no-scheduler", help="Start dashboard only, no watch loop.")] = False,
    multi: Annotated[
        Optional[bool],
        typer.Option("--multi/--no-multi", help="Multi-project mode. Auto-detected when omitted."),
    ] = None,
    verbose: Annotated[
        bool, typer.Option("--verbose", "-v", help="Show every log event, not only what matters.")
    ] = False,
) -> None:
    """Restart the SOVA server (stop, then start)."""
    from sova.scheduler.server import (
        StopResult,
        _is_port_listening,
        locate_running_server,
        pid_scope_dir,
        resolve_multi_mode,
        stop_server,
    )

    resolved_dir = resolve_cli_project(project)
    config = load_config(resolved_dir)

    # Restart in the mode of the server it stops, unless the caller named a mode explicitly. A multi-project
    # server is adopted only while the mode is still inferable as multi-project (no --project, a registry):
    # a single-project server from before #1423 wrote the global file, and must not come back as multi.
    found_multi, _ = locate_running_server(
        config, resolved_dir, resolve_multi_mode(project, multi), fallback=project is None and multi is None
    )
    if multi is None:
        multi = found_multi and resolve_multi_mode(project)
    result = stop_server(config, project_dir=pid_scope_dir(resolved_dir, found_multi))
    if result is StopResult.STOPPED:
        console.print("[yellow]Stopped running server.[/yellow]")
    elif result is StopResult.FAILED:
        console.print("[red]Could not stop the running server; the process may still be alive. Aborting restart.[/red]")
        raise typer.Exit(code=1)
    elif _is_port_listening(host, port):
        console.print(
            f"[red]Could not stop the running server; still listening on {host}:{port}. Aborting restart.[/red]"
        )
        raise typer.Exit(code=1)
    else:
        console.print("[dim]No server was running.[/dim]")

    _start_server(project, host, port, no_scheduler, multi, verbose=verbose)


@app.command()
def digest(
    project: Annotated[Optional[Path], typer.Option("--project", "-p", help="Project directory.")] = None,
    hours: Annotated[int, typer.Option("--hours", help="Time window in hours.")] = 24,
) -> None:
    """Print a summary of task activity and costs."""
    import asyncio
    from datetime import UTC, datetime, timedelta

    from sova.scheduler.server import query_digest_stats

    resolved_dir = resolve_cli_project(project)
    cutoff = datetime.now(UTC) - timedelta(hours=hours)

    async def fetch_digest() -> dict:
        session = await get_session(resolved_dir)
        try:
            completed, failed, in_progress, total_cost = await query_digest_stats(session, cutoff)
            return {
                "completed": completed,
                "failed": failed,
                "in_progress": in_progress,
                "cost": round(total_cost, 2),
            }
        finally:
            await session.close()

    data = asyncio.run(fetch_digest())

    console.print(f"[bold]SOVA Digest (last {hours}h)[/bold]")
    console.print(f"  Tasks completed: {data['completed']}")
    console.print(f"  Tasks failed: {data['failed']}")
    console.print(f"  Tasks in progress: {data['in_progress']}")
    console.print(f"  Total cost: ${data['cost']:.2f}")


def _generate_newsyslog_config(log_dir: Path, project_dir: Path, *, multi: bool = False) -> None:
    """Write a path-substituted newsyslog.d config for the launchd service's log files.

    launchd does not rotate StandardOutPath/StandardErrorPath on its own, and
    holds those descriptors open across a newsyslog rotation: the service
    keeps writing into the rotated-away inode until launchd actually restarts
    the job and reopens the paths fresh. Generate the real config (see
    deploy/com.sova.server.newsyslog.conf for the reference template) but
    never write into /etc/newsyslog.d/ ourselves: that is a system-wide change
    the operator must opt into.

    Each entry's [/pid_file sig_num] fields point newsyslog at the server's own
    PID file and SIGHUP, which the server handles by reopening the files named by
    SOVA_SERVER_LOG and SOVA_SERVER_ERR_LOG (set in the plist), so a rotation no
    longer restarts the server or takes the agents it launched with it. The
    signal number is read from Python's signal module rather than hardcoded.

    newsyslog.conf is whitespace-delimited with no quoting or escaping mechanism
    at all, so a home directory containing a space (/Users/Jane Doe) can only
    produce an entry newsyslog silently ignores. Say so instead of writing one,
    the same way the systemd branch of install_service() refuses.

    For the hub (``multi``), ``project_dir`` is its working directory, whose config may name a PID file, and
    the PID file is otherwise the global one the hub writes.
    """
    import signal

    from sova.scheduler.server import _resolve_pid_path, pid_scope_dir

    newsyslog_dir = Path.home() / ".config" / "sova"
    newsyslog_file = newsyslog_dir / "sova-server.newsyslog.conf"
    pid_path = _resolve_pid_path(load_config(project_dir), pid_scope_dir(project_dir, multi))
    if any(c.isspace() for c in str(log_dir)) or any(c.isspace() for c in str(pid_path)):
        console.print(f"\n[yellow]Log or PID path contains whitespace: {log_dir} / {pid_path}[/yellow]")
        console.print("[yellow]newsyslog.conf cannot quote paths, so no rotation config was generated.[/yellow]")
        console.print("[yellow]Move the log directory or rotate these files another way.[/yellow]")
        return

    sig_hup = signal.SIGHUP.value
    try:
        newsyslog_dir.mkdir(parents=True, exist_ok=True)
        newsyslog_file.write_text(
            "# logfilename                [owner:group]  mode  count  size(KB)  when  flags  [pid_file]  [sig_num]\n"
            f"{log_dir}/sova-server.log   644   5   10240   *   J   {pid_path}   {sig_hup}\n"
            f"{log_dir}/sova-server.err   644   5   10240   *   J   {pid_path}   {sig_hup}\n",
            encoding="utf-8",
        )
    except OSError as exc:
        # The service itself is already installed; losing the optional rotation
        # helper must not fail the whole command.
        console.print(f"[yellow]Could not write {newsyslog_file}: {exc}[/yellow]")
        console.print("[yellow]See deploy/com.sova.server.newsyslog.conf to install rotation by hand.[/yellow]")
        return

    console.print("\n[cyan]Log rotation (newsyslog):[/cyan]")
    console.print(f"  Generated: {newsyslog_file}")
    console.print(f"  sudo cp {newsyslog_file} /etc/newsyslog.d/sova-server.conf")
    console.print(
        "  [dim]Rotation sends SIGHUP to the PID in "
        f"{pid_path}; the server reopens its log files in place, without a restart.[/dim]"
    )


def _hub_project_dirs() -> list[Path]:
    """Registered project directories the hub's systemd unit must be able to write; a missing one is skipped."""
    from sova.config.registry import _REGISTRY_FILE, list_projects, registry_readable

    # list_projects() reads an unreadable registry as empty, which would write a unit with no writable project.
    if not registry_readable():
        console.print(f"[red]The project registry {_REGISTRY_FILE} is unreadable or malformed; fix or remove it.[/red]")
        raise typer.Exit(code=1)
    dirs: list[Path] = []
    for slug, path_str in list_projects().items():
        path = Path(path_str).resolve()
        if path.is_dir():
            dirs.append(path)
        else:
            console.print(f"[yellow]Skipping registered project '{slug}': {path} does not exist.[/yellow]")
    return dirs


@app.command()
def install_service(
    service_type: Annotated[str, typer.Option("--type", help="Service type (systemd|launchd).")],
    project: Annotated[Optional[Path], typer.Option("--project", "-p", help="Project directory.")] = None,
    force: Annotated[bool, typer.Option("--force", help="Overwrite existing service file.")] = False,
    multi: Annotated[
        bool, typer.Option("--multi", help="Install the multi-project hub (every registered project) instead.")
    ] = False,
    workdir: Annotated[
        Optional[Path],
        typer.Option(
            "--workdir",
            help="Hub working directory (--multi only), whose config supplies hub-wide settings. Default: home.",
        ),
    ] = None,
) -> None:
    """Install SOVA server as a system service (systemd or launchd)."""
    import html
    import shutil

    if multi and project is not None:
        console.print("[red]Error: --project selects a single-project server; use --workdir with --multi.[/red]")
        raise typer.Exit(code=1)
    if workdir is not None and not multi:
        console.print("[red]Error: --workdir applies only with --multi.[/red]")
        raise typer.Exit(code=1)

    # The hub starts from a fixed working directory chosen here, so the settings it reads from the directory it
    # starts in (dashboard.proxy_origins, the PID file) never depend on where launchd or systemd happened to run it.
    dir_label = "working directory" if multi else "project directory"
    resolved_dir = (workdir or Path.home()).resolve() if multi else resolve_cli_project(project)
    if not resolved_dir.is_dir():
        console.print(f"[red]Error: {dir_label} does not exist: {resolved_dir}[/red]")
        raise typer.Exit(code=1)

    # Find sova binary location
    sova_bin = shutil.which("sova")
    if not sova_bin:
        console.print("[red]Error: sova binary not found in PATH.[/red]")
        raise typer.Exit(code=1)

    if service_type == "systemd":
        # Environment=, ExecStart= and ReadWritePaths= are all whitespace-split by
        # systemd, so a path with a space in it renders a unit that silently fails
        # at start (ReadWritePaths would name two nonexistent paths). Refuse here
        # rather than write one: the launchd plist is unaffected, since every path
        # there is its own XML <string>.
        # sova_bin is interpolated into the same whitespace-split ExecStart=/ExecStop=
        # lines, so it has to clear the same bar as the project path.
        # Whitespace is not the only character systemd reads as syntax in these
        # lines: a trailing backslash continues the value onto the next line
        # (and any backslash starts an escape sequence), and a percent sign
        # introduces a specifier such as the %h this unit already relies on. A
        # path carrying either renders a unit that fails at start, or one that
        # quietly points somewhere other than the directory asked for.
        unsafe_chars = (
            ("\\", "a backslash (systemd line continuation or escape sequence)"),
            ("%", "a percent sign (systemd specifier expansion)"),
        )
        # The hub unit lists every registered project in ReadWritePaths=, so each one clears the same bar.
        hub_dirs = _hub_project_dirs() if multi else []
        path_checks = [
            ("working directory" if multi else "project path", resolved_dir),
            *(("registered project path", d) for d in hub_dirs),
        ]
        for label, path in (*path_checks, ("sova binary path", sova_bin)):
            candidate = str(path)
            if any(c.isspace() for c in candidate):
                reason = "whitespace"
            else:
                reason = next((desc for char, desc in unsafe_chars if char in candidate), "")
            if not reason:
                continue
            console.print(f"[red]Error: {label} contains {reason}: {candidate}[/red]")
            console.print(
                "[yellow]systemd splits Environment=/ExecStart=/ReadWritePaths= on whitespace and "
                "interprets backslashes and percent signs as syntax.[/yellow]"
            )
            console.print("[yellow]Adapt deploy/sova-server.service by hand with quoted paths instead.[/yellow]")
            raise typer.Exit(code=1)

        # PrivateTmp=true below gives this unit its own /tmp mount namespace, detached
        # from the host's. ReadWritePaths= does not restore visibility into the host's
        # /tmp from inside that namespace, so a project or sova binary living there
        # would install successfully but be unreachable once the service starts.
        for label, candidate in (*path_checks, ("sova binary path", Path(sova_bin).resolve())):
            if any(candidate.is_relative_to(root) for root in _PRIVATE_TMP_ROOTS):
                console.print(f"[red]Error: {label} is under /tmp: {candidate}[/red]")
                console.print(
                    "[yellow]PrivateTmp=true isolates this unit's /tmp from the host's, so a path "
                    "under /tmp is unreachable once the service starts.[/yellow]"
                )
                console.print(
                    "[yellow]Move it outside /tmp, or adapt deploy/sova-server.service by hand "
                    "without PrivateTmp=true.[/yellow]"
                )
                raise typer.Exit(code=1)

        target_dir = Path.home() / ".config" / "systemd" / "user"
        target_file = target_dir / "sova-server.service"

        # The whole project directory must be writable, not just its .claude/:
        # agents commit from linked worktrees, so git writes {project}/.git as
        # well as {project}/.claude. %h/.claude stays listed too, since the
        # spawned coding-agent CLI keeps its own state there. The "-" prefix on %h/.claude.json and
        # %h/.codex lets a host without one still start the unit. KillMode=process, Type=notify,
        # WatchdogSec and WatchdogSignal are explained in deploy/sova-server.service.
        # The hub has no --project: it starts from WorkingDirectory= and must write every registered project
        # (a project registered later needs a re-install with --force). Its working directory is listed too,
        # unless it is the home directory, whose .claude/ is already writable and which must stay read-only.
        if multi:
            description = "SOVA Server (Multi-Project Hub)"
            location_line = f"WorkingDirectory={resolved_dir}"
            start_args = "--multi"
            stop_args = " --multi"
            rw_dirs = [d for d in dict.fromkeys([resolved_dir, *hub_dirs]) if d != Path.home().resolve()]
        else:
            description = "SOVA Server (Dashboard + Scheduler)"
            location_line = f"Environment=SOVA_PROJECT_DIR={resolved_dir}"
            start_args = f"--project {resolved_dir}"
            stop_args = f" --project {resolved_dir}"
            rw_dirs = [resolved_dir]
        rw_suffix = "".join(f" {d}" for d in rw_dirs)
        template = f"""[Unit]
Description={description}
Documentation=https://github.com/xsovad06/sova
After=network.target

[Service]
Type=notify
WatchdogSec=60
WatchdogSignal=SIGTERM
TimeoutStartSec=300
KillMode=process
Environment=HOME=%h
{location_line}
ExecStart={sova_bin} server start --host 127.0.0.1 --port 8111 {start_args}
ExecStop={sova_bin} server stop{stop_args}
StandardOutput=journal
StandardError=journal
Restart=on-failure
RestartSec=10

NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=strict
ProtectHome=read-only
ReadWritePaths=%h/.config/sova %h/.claude -%h/.claude.json -%h/.codex{rw_suffix}

[Install]
WantedBy=default.target
"""

    elif service_type == "launchd":
        target_dir = Path.home() / "Library" / "LaunchAgents"
        target_file = target_dir / "com.sova.server.plist"
        log_dir = Path.home() / "Library" / "Logs" / "sova"

        # XML-escape paths to handle special characters
        sova_bin_escaped = html.escape(str(sova_bin))
        resolved_dir_escaped = html.escape(str(resolved_dir))
        log_dir_escaped = html.escape(str(log_dir))
        path_escaped = html.escape(_launchd_path(sova_bin))
        if multi:
            target_args = "        <string>--multi</string>"
            working_dir = f"\n    <key>WorkingDirectory</key>\n    <string>{resolved_dir_escaped}</string>\n"
            project_env = ""
        else:
            target_args = f"        <string>--project</string>\n        <string>{resolved_dir_escaped}</string>"
            working_dir = ""
            project_env = f"        <key>SOVA_PROJECT_DIR</key>\n        <string>{resolved_dir_escaped}</string>\n"

        template = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>com.sova.server</string>

    <key>ProgramArguments</key>
    <array>
        <string>{sova_bin_escaped}</string>
        <string>server</string>
        <string>start</string>
        <string>--host</string>
        <string>127.0.0.1</string>
        <string>--port</string>
        <string>8111</string>
{target_args}
    </array>
{working_dir}
    <key>EnvironmentVariables</key>
    <dict>
        <key>PATH</key>
        <string>{path_escaped}</string>
{project_env}        <key>SOVA_SERVER_LOG</key>
        <string>{log_dir_escaped}/sova-server.log</string>
        <key>SOVA_SERVER_ERR_LOG</key>
        <string>{log_dir_escaped}/sova-server.err</string>
    </dict>

    <key>RunAtLoad</key>
    <true/>

    <key>KeepAlive</key>
    <dict>
        <key>SuccessfulExit</key>
        <false/>
    </dict>

    <key>StandardOutPath</key>
    <string>{log_dir_escaped}/sova-server.log</string>

    <key>StandardErrorPath</key>
    <string>{log_dir_escaped}/sova-server.err</string>

    <key>ProcessType</key>
    <string>Background</string>
</dict>
</plist>
"""

    else:
        console.print(f"[red]Error: Unknown service type '{service_type}'. Use 'systemd' or 'launchd'.[/red]")
        raise typer.Exit(code=1)

    # Check if file exists
    if target_file.exists() and not force:
        console.print(f"[yellow]Service file already exists: {target_file}[/yellow]")
        console.print("[yellow]Use --force to overwrite.[/yellow]")
        raise typer.Exit(code=1)

    # Create target directory
    target_dir.mkdir(parents=True, exist_ok=True)

    # Create log directory for launchd
    if service_type == "launchd":
        log_dir.mkdir(parents=True, exist_ok=True)

    # Write service file
    target_file.write_text(template, encoding="utf-8")
    console.print(f"[green]Service file installed: {target_file}[/green]")

    # Print post-install instructions
    if service_type == "systemd":
        console.print("\n[cyan]Next steps:[/cyan]")
        console.print("  systemctl --user enable sova-server")
        console.print("  systemctl --user start sova-server")
        console.print("  systemctl --user status sova-server")
        if multi:
            console.print(
                "\n[yellow]ReadWritePaths= lists the projects registered now: after registering another, "
                "re-run install-service --multi --force and restart the service.[/yellow]"
            )
        console.print(
            "\n[yellow]Unverified (tracked in #1241): the Claude CLI rewrites ~/.claude.json through a temp file "
            "and a rename, which the single-file ReadWritePaths entry under ProtectHome=read-only may not "
            "allow. If agents cannot save state, set ProtectHome=false in the unit's [Service] section, "
            "then run systemctl --user daemon-reload and restart the service.[/yellow]"
        )
    elif service_type == "launchd":
        console.print("\n[cyan]Next steps:[/cyan]")
        console.print(f"  launchctl load {target_file}")
        console.print("  launchctl start com.sova.server")
        console.print("  launchctl list | grep sova")

        _generate_newsyslog_config(log_dir, resolved_dir, multi=multi)
