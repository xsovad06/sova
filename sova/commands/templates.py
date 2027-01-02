"""Template rendering for command files.

Replaces ``{{ var }}`` placeholders in command content with project-specific
values from SOVA config / ProjectConfig using regex substitution.
"""

from __future__ import annotations

import re
import shlex

from sova.config.models import ProjectConfig

_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
# An inline code span (kept as written) or a prose separator.
_CODE_SPAN_OR_DASH_RE = re.compile(r"(?P<code>(?<!`)(?P<tick>`+)(?!`).+?(?<!`)(?P=tick)(?!`))| -{2} ")


def split_fenced_lines(text: str) -> list[tuple[bool, str]]:
    """Pair each line of ``text`` with whether it is inside (or delimiting) a fenced code block.

    Follows CommonMark: a closing fence uses the opening fence's character and is at least as long. A plain toggle would
    close a ``~~~`` block at a ```` ``` ```` line inside it and read the rest as prose.
    """
    in_fence = False
    fence_char = ""
    fence_len = 0
    paired: list[tuple[bool, str]] = []
    for line in text.split("\n"):
        match = _FENCE_RE.match(line)
        if match:
            marker = match.group(1)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len:
                in_fence = False
            paired.append((True, line))
            continue
        paired.append((in_fence, line))
    return paired


def dedash_prose(text: str) -> str:
    """Replace space-dash-dash-space prose separators (AGENTS.md forbids them, see invariants/no-double-dash.sh).

    Code fences and inline code spans stay untouched, where ``--`` is a real shell flag. The canonical command bodies
    predate the invariant, so every renderer of distributable text needs this.
    """
    return "\n".join(
        line if fenced else _CODE_SPAN_OR_DASH_RE.sub(lambda m: m["code"] or ": ", line)
        for fenced, line in split_fenced_lines(text)
    )


def workflow_reference_re(name: str) -> re.Pattern[str]:
    """Match the provider-neutral ``name`` workflow cross-reference syntax (e.g. "the `test` workflow").

    ``sova.commands.distribution`` renders a match back to Claude's `/test`, ``sova.commands.skill_render`` to a Codex
    skill reference.
    """
    return re.compile(rf"`{re.escape(name)}`\s+workflow\b")


def render_command(content: str, variables: dict[str, str]) -> str:
    """Render template variables in command content.

    Replaces ``{{ var_name }}`` patterns with values from the variables dict.
    Unknown variables are left as-is (preserving the original ``{{ ... }}``).
    """
    if not variables:
        return content

    def _replace(match: re.Match[str]) -> str:
        key = match.group(1).strip()
        if key in variables:
            return variables[key]
        return match.group(0)

    return re.sub(r"\{\{\s*(\w+)\s*\}\}", _replace, content)


def reverse_render(content: str, variables: dict[str, str]) -> str:
    """Replace known variable values in ``content`` with their ``{{ var_name }}`` placeholders.

    Longer values go first, and sentinels protect a placeholder already inserted: ``project_name="repo"`` would
    otherwise corrupt ``{{ github_repo }}``. A ``_q`` variable is restored only as a ``sova checks`` argument, where it
    goes first: for a single-word command its value equals the unquoted one.
    """
    if not variables:
        return content

    # Pass 1: split on the sentinels of placeholders already inserted, so later replacements touch only unprotected
    # segments.
    _SENTINEL_L = "\x00\x01"
    _SENTINEL_R = "\x00\x02"

    # Start with the full content as a single unprotected segment.
    segments: list[str] = [content]

    for key, value in sorted(variables.items(), key=lambda kv: (not kv[0].endswith("_q"), -len(kv[1]))):
        if not value:
            continue
        pattern = re.escape(value)
        if key.endswith("_q"):
            pattern = rf"(?<=sova checks should-skip ){pattern}(?=;)|(?<=sova checks record ){pattern}(?= --passed)"
        placeholder = f"{_SENTINEL_L} {key} {_SENTINEL_R}"
        new_segments: list[str] = []
        for seg in segments:
            if _SENTINEL_L in seg:
                # Already-protected segment: pass through unchanged.
                new_segments.append(seg)
            else:
                # Unprotected segment: replace and interleave with placeholder.
                parts = re.split(pattern, seg)
                for i, part in enumerate(parts):
                    new_segments.append(part)
                    if i < len(parts) - 1:
                        new_segments.append(placeholder)
        segments = new_segments

    # Pass 2: join and replace sentinels with actual Jinja2 delimiters.
    result = "".join(segments)
    return result.replace(_SENTINEL_L, "{{").replace(_SENTINEL_R, "}}")


def build_variables(cfg: ProjectConfig) -> dict[str, str]:
    """Extract template variables from a ProjectConfig.

    Returns a dict of variable names to their values, suitable for
    passing to render_command().
    """
    # A whitespace-only value counts as unset: rendered into a command chain it is a bash syntax error.
    check_cmd = (cfg.check_cmd or "").strip() or f"{cfg.lint_cmd} && {cfg.test_cmd}"
    fast_check_cmd = (cfg.fast_check_cmd or "").strip() or check_cmd
    variables: dict[str, str] = {
        "test_cmd": cfg.test_cmd,
        "lint_cmd": cfg.lint_cmd,
        "format_cmd": cfg.format_cmd,
        "check_cmd": check_cmd,
        "fast_check_cmd": fast_check_cmd,
        # One shell word each, for passing the command as an argument: it may hold quotes of its own.
        "check_cmd_q": shlex.quote(check_cmd),
        "fast_check_cmd_q": shlex.quote(fast_check_cmd),
        "base_branch": cfg.base_branch,
        "github_repo": cfg.github_repo,
        "github_user": cfg.github_user,
        "project_name": _derive_project_name(cfg),
        # Claude Code replaces this token with the caller's arguments at runtime. Codex never sees it:
        # sova.commands.skill_render turns {{ arguments }} into prose first.
        "arguments": "$ARGUMENTS",
    }

    # Scopes: derived from commit config or default
    variables["scopes"] = _derive_scopes(cfg)

    return variables


def _derive_project_name(cfg: ProjectConfig) -> str:
    """Derive a human-readable project name from config.

    ``cfg.project_name`` wins when set: this repo's slug ("sova") and its brand name in prose ("SOVA") differ.
    """
    if cfg.project_name:
        return cfg.project_name
    repo = (cfg.github_repo or "").strip().strip("/")
    if "/" in repo:
        return repo.rsplit("/", 1)[-1] or "project"
    return repo or "project"


def _derive_scopes(cfg: ProjectConfig) -> str:
    """Derive commit scopes from project config.

    If the project has a persona_map configured, use that to hint at scopes.
    Otherwise, provide a generic default.
    """
    if cfg.persona_map:
        return cfg.persona_map
    return "core, tests, docs, config"
