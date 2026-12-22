"""Unified diff parsing utilities."""

from __future__ import annotations

import re

_HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


def parse_diff_lines(diff: str) -> dict[str, set[int]]:
    """Parse a unified diff and return valid line positions for inline PR comments.

    Returns a mapping of file path -> set of new-side line numbers that appear
    in the diff. These are the only lines where GitHub accepts inline review
    comments (context lines and additions on the RIGHT side).
    """
    result: dict[str, set[int]] = {}
    current_file: str | None = None
    line_num = 0

    for raw_line in diff.splitlines():
        if raw_line.startswith("diff --git "):
            current_file = None
            continue

        if raw_line.startswith("+++ b/"):
            current_file = raw_line[6:]
            result.setdefault(current_file, set())
            continue

        if raw_line.startswith("+++ /dev/null"):
            current_file = None
            continue

        m = _HUNK_RE.match(raw_line)
        if m:
            line_num = int(m.group(1))
            continue

        if current_file is None:
            continue

        if raw_line.startswith("+"):
            result[current_file].add(line_num)
            line_num += 1
        elif not raw_line.startswith(("-", "\\")):
            if raw_line.startswith(("index ", "--- ")):
                continue
            result[current_file].add(line_num)
            line_num += 1

    return result


class DiffParseError(ValueError):
    """A diff header this parser cannot read: the added lines are unknown, not empty."""


# The single-character escapes git uses in a C-quoted path (core.quotePath), besides three-digit octal bytes.
_C_ESCAPES = {"a": 7, "b": 8, "t": 9, "n": 10, "v": 11, "f": 12, "r": 13, '"': 34, "\\": 92}


def _unquote_c_path(quoted: str) -> str:
    """Decode a path git C-quoted (``"b/caf\\303\\251.py"``, quotes already stripped) into text."""
    out = bytearray()
    i = 0
    while i < len(quoted):
        ch = quoted[i]
        if ch != "\\":
            out += ch.encode("utf-8")
            i += 1
            continue
        nxt = quoted[i + 1 : i + 2]
        octal = quoted[i + 1 : i + 4]
        if nxt in _C_ESCAPES:
            out.append(_C_ESCAPES[nxt])
            i += 2
        elif len(octal) == 3 and all(c in "01234567" for c in octal):
            out.append(int(octal, 8))
            i += 4
        else:
            raise DiffParseError(f"unknown escape in quoted path: {quoted!r}")
    try:
        return out.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise DiffParseError(f"quoted path is not UTF-8: {quoted!r}") from exc


def _new_side_path(header: str) -> str | None:
    """The path a ``+++`` header names, or ``None`` for ``+++ /dev/null`` (a deleted file).

    Expects git's default ``b/`` prefix (``--dst-prefix=b/`` pins it against
    ``diff.noprefix`` and ``diff.mnemonicPrefix``); a C-quoted path is decoded,
    and the TAB git appends to a path with a space is dropped. Any other header
    raises :class:`DiffParseError` rather than reading as a deleted file.
    """
    rest = header[4:].rstrip("\t")
    if rest == "/dev/null":
        return None
    if len(rest) >= 2 and rest.startswith('"') and rest.endswith('"'):
        rest = _unquote_c_path(rest[1:-1])
    if not rest.startswith("b/") or len(rest) == 2:
        raise DiffParseError(f"unrecognised new-side header: {header!r}")
    return rest[2:]


def parse_added_lines(diff: str) -> dict[str, set[int]]:
    """Parse a unified diff and return the new-side line numbers each file adds.

    Only ``+`` lines count, so a zero-context diff (``git diff -U0``) and a
    full-context one give the same answer. A deleted file (``+++ /dev/null``)
    is left out, and a renamed one is keyed by its new path. A file the diff
    lists with no added line (a pure deletion hunk) maps to an empty set; a
    mode-only or binary entry, which has no ``+++`` header, is not listed, and
    neither is a combined (``diff --cc``) entry. Raises :class:`DiffParseError`
    on a ``+++`` header without the ``b/`` prefix.
    """
    result: dict[str, set[int]] = {}
    current_file: str | None = None
    in_header = False
    line_num = 0

    for raw_line in diff.splitlines():
        hunk = _HUNK_RE.match(raw_line)
        if raw_line.startswith("diff "):
            # Only a two-way ``diff --git`` entry is read; a combined one is skipped to its next entry.
            current_file, in_header = None, raw_line.startswith("diff --git ")
        elif in_header and raw_line.startswith("+++ "):
            current_file = _new_side_path(raw_line)
            if current_file is not None:
                result.setdefault(current_file, set())
        elif hunk:
            in_header = False
            line_num = int(hunk.group(1))
        elif in_header or current_file is None:
            continue
        elif raw_line.startswith("+"):
            result[current_file].add(line_num)
            line_num += 1
        elif raw_line.startswith(" "):
            line_num += 1

    return result


def parse_renames(name_status: str) -> dict[str, str]:
    """New path -> old path for every rename or copy in ``git diff --name-status -z`` output."""
    fields = name_status.split("\0")
    renames: dict[str, str] = {}
    i = 0
    while i < len(fields):
        status = fields[i]
        if not status:
            i += 1
            continue
        if status[0] in "RC" and i + 2 < len(fields):
            renames[fields[i + 2]] = fields[i + 1]
            i += 3
        else:
            i += 2
    return renames
