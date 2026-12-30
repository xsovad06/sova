"""CLI commands: sova mcp serve."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

app = typer.Typer(
    name="mcp",
    help="SOVA MCP server (provider-agnostic agent tools).",
    no_args_is_help=True,
)

console = Console(stderr=True)


class Transport(StrEnum):
    """MCP transport protocols accepted by ``sova mcp serve``.

    An Enum rather than ``click_type=click.Choice(...)``: Typer 0.29 removed the
    ``click_type`` parameter, and an Enum choice works across the supported range.
    """

    STDIO = "stdio"
    SSE = "sse"


@app.command()
def serve(
    transport: Annotated[
        Transport,
        typer.Option(
            "--transport",
            "-t",
            help="Transport protocol: stdio or sse.",
            case_sensitive=False,
        ),
    ] = Transport.STDIO,
    project: Annotated[
        str,
        typer.Option("--project", "-p", help="Path to the project directory to bind the server to."),
    ] = "",
    read_only: Annotated[
        bool,
        typer.Option(
            "--read-only",
            help=(
                "Register only the read tools (sova_status, sova_pending, sova_explain_issue, sova_list_files, "
                "sova_search_files, sova_read_file); "
                "with --conversation, also sova_propose_action."
            ),
        ),
    ] = False,
    conversation: Annotated[
        int | None,
        typer.Option(
            "--conversation",
            min=1,
            help="With --read-only, also register sova_propose_action bound to this feed conversation id.",
        ),
    ] = None,
) -> None:
    """Start the SOVA MCP server.

    Exposes SOVA tools (develop, review, test, simplify, etc.) via MCP
    so any compliant agent runtime can discover and invoke them.

    Default transport is stdio (for local tool integration).
    """
    import asyncio

    from sova.mcp.server import create_server

    project_dir: Path | None = None
    if project:
        project_dir = Path(project).resolve()
        if not project_dir.is_dir():
            console.print(f"[red]Project directory not found: {project_dir}[/red]")
            raise typer.Exit(code=1)

    if conversation is not None and not read_only:
        console.print("[red]--conversation needs --read-only[/red]")
        raise typer.Exit(code=2)
    server = create_server(project_dir=project_dir, read_only=read_only, conversation_id=conversation)

    console.print(f"[cyan]Starting SOVA MCP server (transport={transport.value})[/cyan]")

    try:
        if transport is Transport.STDIO:
            asyncio.run(server.run_stdio_async())
        else:
            asyncio.run(server.run_sse_async())
    except KeyboardInterrupt:
        console.print("[yellow]Server stopped by user[/yellow]")
