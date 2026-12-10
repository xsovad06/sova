"""Helpers shared by the command and skill render drift tests."""

from __future__ import annotations

from pathlib import Path

from sova.commands.self_render import PLACEHOLDER_RE


def used_placeholders(directory: Path, pattern: str = "*.md") -> set[str]:
    """Return every placeholder name appearing in templates matching *pattern* under *directory*.

    ``pattern`` defaults to the flat ``sova/commands/data/commands/*.md`` shape; callers scanning
    the standalone ``sova/commands/data/skills/*/SKILL.md`` tree pass ``"*/SKILL.md"``.
    """
    names: set[str] = set()
    for path in sorted(directory.glob(pattern)):
        names.update(PLACEHOLDER_RE.findall(path.read_text(encoding="utf-8")))
    return names
