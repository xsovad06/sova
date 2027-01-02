"""MCP server factory for SOVA."""

from __future__ import annotations

from pathlib import Path

from mcp.server.mcpserver import MCPServer

from sova.mcp.operator import register_operator_tools
from sova.mcp.tools import register_tools


def create_server(
    *, project_dir: Path | None = None, read_only: bool = False, conversation_id: int | None = None
) -> MCPServer:
    """Create the SOVA MCP server.

    *project_dir* binds every tool to that directory, with path-traversal protection. *read_only* registers only the
    read tools, for a feed-panel conversation turn; *conversation_id* then adds sova_propose_action bound to that
    conversation (``conversation_mcp_command()`` starts such a server).
    """
    server = MCPServer(
        name="sova",
        instructions=(
            "SOVA (Software Orchestration Via Agents) provides tools for "
            "autonomous software development: TDD implementation, code review, "
            "testing, and project context reading. The operator tools (sova_status, "
            "sova_pending, sova_explain_issue, sova_start_run, sova_stop_run, sova_resume_run, "
            "sova_handoff_dismiss, sova_handoff_action, sova_plan_decision) drive "
            "the running 'sova server' instead: what runs, what waits on a human, "
            "and starting, stopping or approving work through its own checks."
        ),
    )
    if not read_only:
        register_tools(server, project_dir=project_dir)
    register_operator_tools(server, project_dir=project_dir, read_only=read_only, conversation_id=conversation_id)
    return server
