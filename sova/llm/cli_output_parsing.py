"""Shared Claude CLI stdout/stderr failure-detail parsing.

For both users of the CLI, ``sova.llm.providers.claude_code`` and ``sova.core.agent_dispatch``. The CLI writes its real
error to stdout as JSON, while stderr often carries only an incidental warning: stdout's structured error wins, and
stderr is a fallback without its leading warning lines (docs/architecture/llm-failure-prefers-stdout.md).
"""

from __future__ import annotations

import json


def strip_leading_warnings(stderr: str) -> str:
    """Strip a contiguous prefix of ``Warning:`` lines from stderr.

    Claude CLI writes incidental warnings (e.g. model-availability notices)
    to stderr regardless of the configured model. Only the leading run of
    warning lines is removed, so a real error following a warning is kept.
    """
    lines = stderr.splitlines()
    idx = 0
    while idx < len(lines) and lines[idx].strip().lower().startswith("warning:"):
        idx += 1
    return "\n".join(lines[idx:]).strip()


def parse_stdout_error(stdout: str) -> tuple[list[str], str | None]:
    """Parse stdout for a structured Claude CLI error payload, as ``(parts, raw_fallback)``.

    Without one, ``parts`` is empty and ``raw_fallback`` holds the truncated stdout text (None if stdout is empty).
    """
    if not stdout.strip():
        return [], None

    try:
        data = json.loads(stdout)
    except json.JSONDecodeError:
        data = None

    if not isinstance(data, dict):
        return [], stdout[:500]

    parts: list[str] = []
    if data.get("terminal_reason"):
        parts.append(f"terminal_reason={data['terminal_reason']}")
    if data.get("is_error"):
        parts.append("is_error=true")
    if data.get("result"):
        parts.append(str(data["result"])[:300])
    return parts, stdout[:500]


def extract_claude_cli_failure_detail(*, stdout: str, stderr: str) -> str:
    """Return the best available error detail from a failed Claude CLI run (see the module docstring)."""
    stdout_parts, stdout_raw_fallback = parse_stdout_error(stdout)
    if stdout_parts:
        return "; ".join(stdout_parts)[:500]

    stripped_stderr = strip_leading_warnings(stderr)
    if stripped_stderr:
        return stripped_stderr[:500]

    if stdout_raw_fallback is not None:
        return stdout_raw_fallback

    if stderr.strip():
        return "(no error detail captured beyond warnings)"

    return "(no error detail captured)"
