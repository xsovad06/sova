"""MCP server configuration management for .mcp.json and .claude/settings.json.

The Claude Code CLI reads project-scope servers only from ``<project>/.mcp.json`` and ignores an ``mcpServers`` key in
``.claude/settings.json``. Their approval is that file's ``enabledMcpjsonServers`` list, which headless agents need
since they never see the approval prompt.
"""

from __future__ import annotations

import json
import os
import tempfile
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sova.utils.logging import get_logger

if TYPE_CHECKING:
    from sova.config.models import AtlassianMCPConfig

log = get_logger(component="utils.mcp_config")
# No warning in this module passes ``exc_info=True``: these frames hold the config being written, which can inline an
# Atlassian token, and a renderer that shows frame locals would print it. The exception's own message names the cause
# without it.

MCP_JSON_FILENAME = ".mcp.json"
ATLASSIAN_MCP_NAME = "atlassian-mcp"
ATLASSIAN_TOKEN_ENV = "SOVA_MCP_ATLASSIAN_TOKEN"


class MCPWriteResult(str, Enum):
    """Outcome of an attempted write to a project's MCP server config.

    CHANGED and UNCHANGED mean "a verified matching entry exists", ERROR "do not proceed". Never collapse them into a
    bool: a failed write would then still get the server approved in settings.json.
    """

    CHANGED = "changed"
    UNCHANGED = "unchanged"
    ERROR = "error"


def mcp_json_path(project_dir: Path) -> Path:
    """Path of the project-scope MCP server file the Claude CLI reads."""
    return project_dir / MCP_JSON_FILENAME


def _read_json_dict(path: Path) -> dict[str, Any] | None:
    """Read a JSON object. Returns {} when the file is absent, None when unusable."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        log.warning("mcp_config.malformed", path=str(path), error=str(exc))
        return None
    except OSError as exc:
        log.warning("mcp_config.read_failed", path=str(path), error=str(exc))
        return None

    if not isinstance(data, dict):
        log.warning("mcp_config.unexpected_top_level_type", path=str(path))
        return None
    return data


def _write_json_dict(path: Path, data: dict[str, Any], *, private: bool = False) -> bool:
    """Write a JSON object, optionally restricting the file to owner-only (0600).

    *private* writes a mode-0600 temp file and moves it into place: a ``chmod`` after the write would leave a credential
    readable at the destination for a moment.
    """
    content = json.dumps(data, indent=2) + chr(10)
    try:
        if private:
            fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    handle.write(content)
                os.replace(tmp_name, path)
            except OSError:
                Path(tmp_name).unlink(missing_ok=True)
                raise
        else:
            # NOSONAR: S2083 flags this as path traversal because `content` (the
            # JSON payload) is tainted, not `path`. `path` is a fixed filename
            # under an operator-chosen project directory, never attacker-supplied
            # input, so writing tainted payload bytes to it cannot traverse paths.
            path.write_text(content, encoding="utf-8")  # NOSONAR
        return True
    except OSError as exc:
        log.warning("mcp_config.write_failed", path=str(path), error=str(exc))
        return False


def _servers_map(data: dict[str, Any], path: Path) -> dict[str, Any] | None:
    """Return the ``mcpServers`` map, creating it when missing. None when malformed."""
    servers = data.setdefault("mcpServers", {})
    if not isinstance(servers, dict):
        log.warning("mcp_config.unexpected_servers_type", path=str(path))
        return None
    return servers


def inject_mcp_server(
    project_dir: Path,
    server_name: str,
    server_config: dict[str, Any],
    *,
    private: bool = False,
) -> MCPWriteResult:
    """Add or update a server entry in ``<project_dir>/.mcp.json``, keeping every other one.

    A changed config (rotated token, new URL) overwrites the entry, so re-running ``sova install`` after a settings
    change propagates it. Set *private* when the config embeds a credential: the file is then restricted to its owner.

    On ERROR no verified entry exists, so the caller must not approve the server in settings.json.
    """
    path = mcp_json_path(project_dir)

    data = _read_json_dict(path)
    if data is None:
        return MCPWriteResult.ERROR

    servers = _servers_map(data, path)
    if servers is None:
        return MCPWriteResult.ERROR

    if servers.get(server_name) == server_config:
        log.debug("mcp_config.server_already_current", server=server_name, path=str(path))
        if private:
            try:
                path.chmod(0o600)
            except OSError as exc:
                log.warning("mcp_config.chmod_failed", path=str(path), error=str(exc))
                return MCPWriteResult.ERROR
        return MCPWriteResult.UNCHANGED

    servers[server_name] = server_config
    if _write_json_dict(path, data, private=private):
        return MCPWriteResult.CHANGED
    return MCPWriteResult.ERROR


def remove_mcp_server(project_dir: Path, server_name: str) -> bool:
    """Remove a server entry from ``<project_dir>/.mcp.json``, and the file when nothing else is left in it.

    Returns True if a server was removed, False if not found or error.
    """
    path = mcp_json_path(project_dir)
    return _remove_server_entry(path, server_name, delete_when_empty=True)


def remove_settings_mcp_server(claude_dir: Path, server_name: str) -> bool:
    """Remove a stale ``mcpServers`` entry from ``.claude/settings.json``, where SOVA once wrote them.

    Returns True if a server was removed, False if not found or error.
    """
    return _remove_server_entry(claude_dir / "settings.json", server_name, delete_when_empty=False)


def _remove_server_entry(path: Path, server_name: str, *, delete_when_empty: bool) -> bool:
    """Delete ``server_name`` from the ``mcpServers`` map of a JSON config file."""
    if not path.exists():
        return False

    data = _read_json_dict(path)
    if not data:
        return False

    servers = data.get("mcpServers", {})
    if not isinstance(servers, dict) or server_name not in servers:
        return False

    del servers[server_name]

    if not servers:
        del data["mcpServers"]
        if delete_when_empty and not data:
            try:
                path.unlink()
                return True
            except OSError as exc:
                log.warning("mcp_config.remove_failed", path=str(path), error=str(exc))
                return False

    return _write_json_dict(path, data)


def set_project_mcp_approval(claude_dir: Path, server_name: str, *, approved: bool) -> MCPWriteResult:
    """Add or drop ``server_name`` in settings.json's ``enabledMcpjsonServers``.

    A headless agent never sees the approval prompt, so the approval has to be stored. On ERROR the server may be
    unusable by agents although its ``.mcp.json`` entry is in place.
    """
    settings_path = claude_dir / "settings.json"

    data = _read_json_dict(settings_path)
    if data is None:
        return MCPWriteResult.ERROR

    enabled = data.get("enabledMcpjsonServers", [])
    if not isinstance(enabled, list):
        log.warning("mcp_config.unexpected_enabled_servers_type", path=str(settings_path))
        return MCPWriteResult.ERROR

    if approved == (server_name in enabled):
        return MCPWriteResult.UNCHANGED

    if approved:
        enabled = [*enabled, server_name]
    else:
        enabled = [name for name in enabled if name != server_name]

    if enabled:
        data["enabledMcpjsonServers"] = enabled
    else:
        data.pop("enabledMcpjsonServers", None)

    if _write_json_dict(settings_path, data):
        return MCPWriteResult.CHANGED
    return MCPWriteResult.ERROR


def atlassian_token_inlined(cfg: AtlassianMCPConfig) -> bool:
    """Whether the built config embeds the literal token rather than a placeholder.

    ``cfg.token`` also resolves from ``SOVA_MCP_ATLASSIAN_TOKEN``, so the two are compared: a token already in the
    environment is referenced, never copied onto disk.
    """
    if not cfg.token:
        return False
    return cfg.token != os.environ.get(ATLASSIAN_TOKEN_ENV)


def build_atlassian_mcp_server_config(cfg: AtlassianMCPConfig, *, inline_token: bool = True) -> dict[str, Any]:
    """Build the ``.mcp.json`` entry for the mcp-atlassian sidecar (Confluence + Jira).

    Credentials are env vars of the child, never on its command line. Only a configured URL gets its auth variables,
    since mcp-atlassian treats an unset URL as "product disabled".

    Without a literal token, or with *inline_token* False, the entry holds a ``${SOVA_MCP_ATLASSIAN_TOKEN}`` placeholder
    the Claude CLI expands at launch, which keeps the secret off disk.
    """
    token = cfg.token if inline_token and atlassian_token_inlined(cfg) else f"${{{ATLASSIAN_TOKEN_ENV}}}"
    env: dict[str, str] = {"READ_ONLY_MODE": "true" if cfg.read_only else "false"}

    for product, url in (("JIRA", cfg.jira_url), ("CONFLUENCE", cfg.confluence_url)):
        if not url:
            continue
        env[f"{product}_URL"] = url
        if cfg.auth_type == "pat":
            env[f"{product}_PERSONAL_TOKEN"] = token
        else:
            env[f"{product}_USERNAME"] = cfg.email
            env[f"{product}_API_TOKEN"] = token

    if cfg.toolsets:
        env["TOOLSETS"] = ",".join(cfg.toolsets)

    return {"command": "uvx", "args": ["mcp-atlassian"], "env": env}


def atlassian_config_problems(cfg: AtlassianMCPConfig) -> list[str]:
    """Return human-readable reasons the Atlassian sidecar cannot be configured; empty when it can start.

    Checked before the entry is written, since an incomplete one fails to start with no sign on SOVA's side. A URL must
    be HTTPS: the sidecar sends the token with it.
    """
    problems: list[str] = []

    if not cfg.jira_url and not cfg.confluence_url:
        problems.append("set mcp.atlassian.jira_url and/or mcp.atlassian.confluence_url")
    for field, url in (("jira_url", cfg.jira_url), ("confluence_url", cfg.confluence_url)):
        if url and not url.startswith("https://"):
            problems.append(f"mcp.atlassian.{field} must use https (credentials are sent alongside it)")
    if not cfg.token and not os.environ.get(ATLASSIAN_TOKEN_ENV):
        problems.append(f"set mcp.atlassian.token or export {ATLASSIAN_TOKEN_ENV}")
    if cfg.auth_type == "api_token" and not cfg.email:
        problems.append("set mcp.atlassian.email (required when auth_type is api_token)")

    return problems


def agent_mcp_config(cfg: AtlassianMCPConfig) -> tuple[str, dict[str, str]] | None:
    """The Atlassian sidecar for a spawned agent as (``--mcp-config`` JSON, environment it needs).

    None when it is off or could not start. The JSON goes on the command line, which any process on the machine can
    read, so it names the token only as a placeholder; the token travels in the agent's environment.
    """
    if not cfg.enabled:
        return None
    problems = atlassian_config_problems(cfg)
    if problems:
        log.warning("mcp_config.agent_sidecar_skipped", server=ATLASSIAN_MCP_NAME, problems=problems)
        return None
    server = build_atlassian_mcp_server_config(cfg, inline_token=False)
    token_env = {ATLASSIAN_TOKEN_ENV: cfg.token} if cfg.token else {}
    return json.dumps({"mcpServers": {ATLASSIAN_MCP_NAME: server}}), token_env
