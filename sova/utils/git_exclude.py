"""Appending to a repository's ``info/exclude``, the local, untracked ignore list."""

from __future__ import annotations

import re
from pathlib import Path

from sova.utils.files import read_text_or_none


def escape_gitignore(text: str) -> str:
    """Backslash-escape the gitignore glob metacharacters in a literal path."""
    return re.sub(r"([\\*?\[\]])", r"\\\1", text)


def append_exclude_entries(exclude_path: Path, entries: list[str]) -> int | None:
    """Append the anchored *entries* not yet listed; how many, or None when the existing file cannot be read.

    An unanchored line an earlier install or the operator wrote counts as listed. Raises ``OSError`` on a failed write.
    """
    existing = read_text_or_none(exclude_path)
    if existing is None:
        if exclude_path.exists():
            return None
        existing = ""
    present = {line.strip() for line in existing.splitlines()}
    missing = [entry for entry in entries if entry not in present and entry.removeprefix("/") not in present]
    if not missing:
        return 0
    exclude_path.parent.mkdir(parents=True, exist_ok=True)
    prefix = "" if not existing or existing.endswith("\n") else "\n"
    with exclude_path.open("a", encoding="utf-8") as fh:
        fh.write(prefix + "\n".join(missing) + "\n")
    return len(missing)
