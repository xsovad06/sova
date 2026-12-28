"""Command catalog service: the discovered commands with their content and project drift, for the Commands page."""

from __future__ import annotations

import time
from pathlib import Path

from sova.commands.catalog import CommandEntry, discover, get_canonical_dir
from sova.utils.files import read_text_or_none
from sova.utils.logging import get_logger

log = get_logger(component="dashboard.command_catalog")

_CMD_CACHE_TTL = 30  # seconds
_cmd_cache: dict[str | None, tuple[float, list[dict]]] = {}


def get_available_commands(project_dir: str | None = None) -> list[dict]:
    """Return all discovered commands with content, install path, and drift metadata.

    Results are cached per ``project_dir`` with a 30-second TTL so edits to
    command files on disk are reflected without a server restart.
    """
    now = time.monotonic()
    cached = _cmd_cache.get(project_dir)
    if cached and (now - cached[0]) < _CMD_CACHE_TTL:
        return cached[1]

    commands_dir = get_canonical_dir()
    entries = discover(commands_dir)

    installed_content = _read_installed_commands(Path(project_dir)) if project_dir else {}
    result = [_command_entry_to_dict(e, installed_content) for e in entries]
    _cmd_cache[project_dir] = (now, result)
    return result


def _read_installed_commands(project_dir: Path) -> dict[str, str]:
    """The text of each command file installed in *project_dir*, by command name; a symlink is never followed."""
    installed_dir = project_dir / ".claude" / "commands"
    # resolve() raises on a self-referential symlink, which is_dir() reports as no directory.
    if not installed_dir.is_dir():
        return {}
    resolved_root = installed_dir.resolve()
    installed: dict[str, str] = {}
    for md in installed_dir.glob("*.md"):
        if md.is_symlink() or not md.resolve().is_relative_to(resolved_root):
            continue
        body = read_text_or_none(md)
        if body is None:
            log.warning("commands.installed_unreadable", path=str(md))
        else:
            installed[md.stem] = body
    return installed


def get_command_detail(name: str, project_dir: str | None = None) -> dict | None:
    """Return a single command by *name*, or ``None`` if not found.

    Rejects names containing path separators or traversal sequences.
    """
    if "/" in name or "\\" in name or ".." in name:
        return None
    commands = get_available_commands(project_dir)
    for cmd in commands:
        if cmd["name"] == name:
            return cmd
    return None


def _command_entry_to_dict(entry: CommandEntry, installed_content: dict[str, str] | None = None) -> dict:
    """Convert a ``CommandEntry`` to an API-friendly dict with content and drift metadata."""
    installed_content = installed_content or {}

    canonical_body = read_text_or_none(entry.path) or ""
    local_body = installed_content.get(entry.name)
    if local_body is not None:
        content = local_body
        has_local_drift = local_body != canonical_body
        installed_path = f".claude/commands/{entry.name}.md"
    else:
        content = canonical_body
        has_local_drift = False
        installed_path = None

    return {
        "name": entry.name,
        "description": entry.description,
        "category": entry.category,
        "user_invocable": entry.user_invocable,
        "inputs": entry.inputs,
        "outputs": entry.outputs,
        "content": content,
        "installed_path": installed_path,
        "has_local_drift": has_local_drift,
    }
