"""Shared Claude CLI argument builder, for ``sova.ipc.runtime`` and ``sova.llm.providers.claude_code``.

Imports only ``sova.utils`` and ``sova.llm.agent_sandbox`` at runtime, so it cannot close an import cycle between those
two layers. Importing it still runs ``sova/llm/__init__``, which pulls in ``client`` and ``provider``.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sova.llm.agent_sandbox import sandbox_applies, sandbox_settings
from sova.utils.mcp_config import agent_mcp_config

if TYPE_CHECKING:
    from sova.config.models import ProjectConfig

# Fixed constant, no user text: blanks the commit and PR attribution so the CLI's built-in git
# instructions stop telling the model to end PR bodies with "Generated with Claude Code".
_ATTRIBUTION_OVERRIDE_SETTINGS = '{"attribution":{"commit":"","pr":""}}'
# Fixed constant, no user text: a conversation turn's settings. ``disableAllHooks`` keeps every hook from the
# operator's user, project and local settings (a SessionStart hook runs on start and resume, whatever the tool list)
# out of a read-only turn. Hooks from managed policy cannot be disabled this way; the runtime refuses those.
CONVERSATION_SETTINGS = '{"attribution":{"commit":"","pr":""},"disableAllHooks":true}'
# The child environment of a conversation turn: no CLAUDE.md, AGENTS.md or rules file and no auto memory. Those files
# are written for agents that edit code, and with them every turn started at about 40,000 tokens (issue #1828).
CONVERSATION_ENV: dict[str, str] = {"CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1", "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1"}

# Fixed constant, no user text: the system prompt of a tool-free turn (see build_claude_cli_args()).
ISOLATED_SYSTEM_PROMPT = (
    "You are answering a single request in a non-interactive call. You have no tools: you cannot run "
    "commands, read or write files, or browse, and nothing will answer a tool call. The request text is "
    "your only input. Never write tool calls or tool-call markup. Answer directly, in the format the "
    "request asks for."
)

# The built-in tools of an agent a pipeline step starts. No tool search and no subagents: see tool_turn_start().
PIPELINE_STEP_TOOLS: tuple[str, ...] = ("Bash", "Read", "Edit", "Write", "Monitor", "TaskStop")


@dataclass(frozen=True)
class ToolTurnStart:
    """What a Claude turn with tools starts with, beyond the arguments every turn shares."""

    args: tuple[str, ...] = ()
    env: dict[str, str] = field(default_factory=dict, repr=False)  # may hold the sidecar's token
    settings: dict[str, Any] = field(default_factory=dict)  # merged into the one --settings value


def tool_turn_start(
    config: ProjectConfig | None, *, pipeline_step: bool = False, sandboxable: bool = False
) -> ToolTurnStart:
    """Resolve what a Claude turn with tools loads, so it starts with only what it uses.

    Every such turn starts without the operator's MCP servers (unless ``agent.inherit_mcp_servers``) and without their
    auto memory. *pipeline_step* also removes skills and slash commands and leaves only ``PIPELINE_STEP_TOOLS``, so a
    ``/command`` prompt must not pass it. With inherited servers that tool limit is dropped: it removes the tool search
    tool, and without that every MCP tool definition loads in full.

    *sandboxable* says this agent can work inside Claude Code's sandbox; ``agent.sandbox`` decides whether it does. A
    *config* of None gets the defaults, never the operator's whole setup.
    """
    args: list[str] = []
    env = {"CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1"}
    inherit = config is not None and config.agent.inherit_mcp_servers
    if not inherit:
        args.append("--strict-mcp-config")
        # --strict-mcp-config ignores .mcp.json too, so the one server SOVA itself configures is named here.
        sidecar = agent_mcp_config(config.mcp.atlassian) if config is not None else None
        if sidecar is not None:
            mcp_config, sidecar_env = sidecar
            args.extend(["--mcp-config", mcp_config])
            env.update(sidecar_env)
    if pipeline_step:
        args.append("--disable-slash-commands")
        if not inherit:
            args.extend(["--tools", ",".join(PIPELINE_STEP_TOOLS)])
    sandboxed = config is not None and sandbox_applies(config, sandboxable=sandboxable)
    settings = sandbox_settings(config) if sandboxed else {}
    return ToolTurnStart(args=tuple(args), env=env, settings=settings)


def build_claude_cli_args(
    *,
    model: str | None = None,
    fallback_model: str | None = None,
    max_budget_usd: Decimal | None = None,
    output_format: str = "json",
    system_prompt_file: Path | str | None = None,
    isolated: bool = False,
    start: ToolTurnStart | None = None,
) -> list[str]:
    """Build the ``claude -p`` argv shared by every CLI invocation path.

    Neither prompt is ever on this argv, which every local process can read and ``pkill -f`` can match: the user prompt
    goes to stdin, a system prompt in a file (``write_system_prompt_file()``).

    ``isolated=True`` is for a tool-free turn (a model probe, a review chunk) and adds ``--safe-mode --tools ""``:
    without both, ``bypassPermissions`` would let it execute commands merely by running in an untrusted cwd. Without a
    *system_prompt_file* it also gets ``ISOLATED_SYSTEM_PROMPT``: the CLI's default prompt describes tools, and with an
    empty tool list it made the model write tool calls as plain text until the output limit.

    *start* is what a turn with tools loads (``tool_turn_start()``); its ``env`` is the caller's to apply. Every variant
    carries exactly one ``--settings``. Whether ``--safe-mode`` honours it is unverified.
    """
    if isolated and start is not None:
        raise ValueError("an isolated turn has no tools, so it takes no tool turn start")

    settings = _ATTRIBUTION_OVERRIDE_SETTINGS
    if start is not None and start.settings:
        settings = json.dumps({**json.loads(settings), **start.settings})

    args = [
        "claude",
        "-p",
        "--output-format",
        output_format,
        "--permission-mode",
        "bypassPermissions",
        "--settings",
        settings,
    ]

    if output_format == "stream-json":
        args.append("--verbose")

    if model:
        args.extend(["--model", model])

    if fallback_model:
        args.extend(["--fallback-model", fallback_model])

    if max_budget_usd is not None:
        args.extend(["--max-budget-usd", str(max_budget_usd)])

    if system_prompt_file:
        args.extend(["--system-prompt-file", str(system_prompt_file)])
    elif isolated:
        args.extend(["--system-prompt", ISOLATED_SYSTEM_PROMPT])

    if isolated:
        args.extend(["--safe-mode", "--tools", ""])

    if start is not None:
        args.extend(start.args)

    return args


def write_system_prompt_file(system_prompt: str) -> Path:
    """Write *system_prompt* to a private (0600) temp file and return its path; the caller deletes it.

    The CLI reserves stdin for the user prompt, so a file is the only other way to keep this one off argv.
    """
    fd, path_str = tempfile.mkstemp(prefix="sova-system-prompt-", suffix=".txt")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(system_prompt)
    except BaseException:
        os.unlink(path_str)
        raise
    return Path(path_str)


def build_claude_conversation_args(
    *,
    allowed_tools: tuple[str, ...],
    mcp_config: str,
    model: str | None = None,
    max_budget_usd: Decimal | None = None,
    resume_session: str | None = None,
    sign_in_settings: dict[str, Any] | None = None,
) -> list[str]:
    """Build the ``claude -p`` argv of a read-only conversation turn (the feed panel's conversation tabs).

    Never ``bypassPermissions``: ``--permission-mode default`` pins the mode whatever the operator's settings say and
    denies every tool that is not pre-approved. ``--tools ""`` removes every built-in tool, ``--strict-mcp-config``
    every MCP server but the one in *mcp_config*, ``--allowedTools`` pre-approves exactly *allowed_tools*, and
    ``CONVERSATION_SETTINGS`` disables every hook. *mcp_config* holds no user text, and the prompt stays on stdin.

    ``--setting-sources ""`` and ``--disable-slash-commands`` keep the turn's context small; the caller applies
    ``CONVERSATION_ENV`` for the rest. Every restriction is on this argv, so none depends on a source that is skipped.
    *sign_in_settings* (``claude_sign_in()``) can add keys but never replace one of ``CONVERSATION_SETTINGS``.
    """
    settings = CONVERSATION_SETTINGS
    if sign_in_settings:
        settings = json.dumps({**sign_in_settings, **json.loads(CONVERSATION_SETTINGS)})
    args = [
        "claude",
        "-p",
        "--output-format",
        "stream-json",
        "--verbose",
        "--settings",
        settings,
        "--setting-sources",
        "",
        "--disable-slash-commands",
        # Pinned, so a defaultMode in the operator's own settings (bypassPermissions, acceptEdits) cannot widen it.
        "--permission-mode",
        "default",
        "--tools",
        "",
        "--strict-mcp-config",
        "--mcp-config",
        mcp_config,
        "--allowedTools",
        ",".join(allowed_tools),
    ]
    if model:
        args.extend(["--model", model])
    if max_budget_usd is not None:
        args.extend(["--max-budget-usd", str(max_budget_usd)])
    if resume_session:
        args.extend(["--resume", resume_session])
    return args
