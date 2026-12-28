"""Unified diff parsing utilities."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
_FILE_HEADER = "diff --git "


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
        if raw_line.startswith(_FILE_HEADER):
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
            current_file, in_header = None, raw_line.startswith(_FILE_HEADER)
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


# A hunk header's old start and count, then its new start and count.
_HUNK_RANGES_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def changed_diff_lines(diff: str) -> list[str]:
    """A diff's file headers and its added and removed lines, each with its line number on its own side.

    Neither depends on how much context the diff shows, so two renderings of one change compare equal, while the
    same edit made at another position does not.
    """
    changed: list[str] = []
    old = new = 0
    in_hunk = False
    for line in diff.split("\n"):
        if line.startswith(_FILE_HEADER):
            in_hunk = False
            changed.append(line)
        elif hunk := _HUNK_RANGES_RE.match(line):
            old, new = int(hunk.group(1)), int(hunk.group(3))
            in_hunk = True
        elif not in_hunk:
            if line.startswith(("+", "-")):
                changed.append(line)
        elif line.startswith("-"):
            changed.append(f"-{old}:{line[1:]}")
            old += 1
        elif line.startswith("+"):
            changed.append(f"+{new}:{line[1:]}")
            new += 1
        elif line.startswith(" "):
            old += 1
            new += 1
    return changed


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


# How far from a changed line a review finding still counts as being about the change (#1736).
NEAR_CHANGE_LINES = 10

# Pinned against the user's git config (diff.interHunkContext, diff.submodule, textconv drivers and the prefixes),
# any of which would change what a -U0 section states or drop its ``diff --git`` header.
_DIFF_ARGS = (
    "--no-color",
    "--no-ext-diff",
    "--no-textconv",
    "--submodule=short",
    "--ignore-submodules=none",
    "--inter-hunk-context=0",
    "--no-renames",
    "--diff-algorithm=myers",
    "--src-prefix=a/",
    "--dst-prefix=b/",
)


def _without_line_suffix(path: str) -> str:
    """``path`` minus any trailing ``:42`` or ``:42-50``."""
    head, sep, tail = path.rpartition(":")
    while sep and all(part.isdigit() for part in tail.split("-", 1)):
        path = head
        head, sep, tail = path.rpartition(":")
    return path


def _path_spellings(path: str) -> tuple[str, ...]:
    """The repository paths a model-written finding path may stand for (``./``, ``b/`` or ``:42`` removed)."""
    cleaned = _without_line_suffix(path.strip().strip("`")).removeprefix("./")
    if cleaned.startswith(("a/", "b/")):
        return (cleaned, cleaned[2:])
    return (cleaned,) if cleaned else ()


@dataclass(frozen=True)
class PatchChanges:
    """How a PR's own patch changed between two of its commits (:func:`compare_pr_patches`).

    ``files`` is every file whose patch against its merge base differs between the two commits, one the newer
    commit deleted included. ``lines`` maps a file to the line numbers that differ: the new-side lines added (a
    deletion marks the lines on both sides of it) and the old-side lines removed, so a finding citing removed code
    by its old number is near too. ``line_count`` is the added plus removed lines between the two, or None when a
    binary file or a submodule pointer changed, whose size no line count states.
    """

    files: frozenset[str]
    lines: dict[str, frozenset[int]]
    line_count: int | None

    def near_change(self, path: str, line: int | None) -> bool:
        """True when ``path`` changed and ``line`` is within ``NEAR_CHANGE_LINES`` of a change.

        A finding with no line (None, or the 0 a model writes for one) is near any change to its file. ``path``
        may be prefixed or only the end of a changed file's path (:func:`_path_spellings`).
        """
        names = _path_spellings(path)
        matched = [f for f in self.files if any(f == name or f.endswith(f"/{name}") for name in names)]
        if not matched:
            return False
        if not line:
            return True
        return any(abs(line - changed) <= NEAR_CHANGE_LINES for f in matched for changed in self.lines.get(f, ()))


@dataclass(frozen=True)
class PatchUnreadable:
    """The two patches could not be compared (a missing commit, a failing git): never read as "nothing changed"."""

    reason: str


def _file_sections(patch: str) -> dict[str, list[str]]:
    """The lines of each file's section of a ``--no-renames`` diff, keyed by path.

    The path comes from the ``diff --git`` header, which every section has (a mode change, a binary or an empty
    file has no ``+++`` line); without renames both of its sides name the same path, so its middle is the split.
    """
    sections: dict[str, list[str]] = {}
    body: list[str] = []
    for line in patch.split("\n"):
        if line.startswith(_FILE_HEADER):
            names = line.removeprefix(_FILE_HEADER)
            path = _new_side_path("+++ " + names[len(names) // 2 + 1 :])
            if path is None:
                raise DiffParseError(f"unrecognised diff header: {line!r}")
            body = sections.setdefault(path, [])
        elif line:
            body.append(line)
    return sections


def _is_binary(section: list[str]) -> bool:
    return any(line.startswith("Binary files ") for line in section)


def _is_unsized(section: list[str]) -> bool:
    """True for a change whose size no line count states: a binary file, or a moved submodule pointer."""
    return _is_binary(section) or any(
        line.startswith(("+Subproject commit ", "-Subproject commit ")) for line in section
    )


def _patch_text(section: list[str]) -> list[str]:
    """A ``-U0`` section without its line numbers and blob ids, so the same change on two bases compares equal.

    A binary file's section states its change only through the blob ids, so it keeps them.
    """
    keep_index = _is_binary(section)
    return ["@@" if _HUNK_RE.match(line) else line for line in section if keep_index or not line.startswith("index ")]


def _changed_lines(section: list[str]) -> tuple[set[int], int]:
    """The changed new-side line numbers of one file's ``-U0`` section, and its added plus removed line count."""
    changed: set[int] = set()
    count = 0
    for line in section:
        m = _HUNK_RANGES_RE.match(line)
        if m is None:
            continue
        old_start = int(m.group(1))
        removed = int(m.group(2)) if m.group(2) is not None else 1
        start = int(m.group(3))
        added = int(m.group(4)) if m.group(4) is not None else 1
        count += removed + added
        changed.update(range(start, start + added) if added else (start, start + 1))
        changed.update(range(old_start, old_start + removed))
    return changed, count


def _interdiff_changes(interdiff: str, files: frozenset[str]) -> PatchChanges:
    """What the ``-U0`` diff of two commits changed in ``files``."""
    sections = {path: section for path, section in _file_sections(interdiff).items() if path in files}
    lines: dict[str, frozenset[int]] = {}
    count = 0
    for path, section in sections.items():
        changed, size = _changed_lines(section)
        lines[path] = frozenset(changed)
        count += size
    return PatchChanges(
        files=files,
        lines=lines,
        line_count=None if any(_is_unsized(section) for section in sections.values()) else count,
    )


async def _git_out(cwd: Path, *args: str) -> str | None:
    """Stdout of a git command, or None when it fails."""
    from sova.utils.shell import run

    try:
        result = await run("git", *args, cwd=cwd, timeout=60)
    except OSError:
        return None
    return result.stdout if result.success else None


async def _merge_base(cwd: Path, base_ref: str, sha: str) -> str | None:
    """The commit a PR's own patch at ``sha`` is taken against, or None when unreadable."""
    return (await _git_out(cwd, "merge-base", base_ref, sha) or "").strip() or None


async def _pr_patch(cwd: Path, merge_base: str | None, sha: str, *extra: str) -> str | None:
    """The PR's own patch at ``sha``: ``sha`` against its ``merge_base``, or None when unreadable."""
    return await _git_out(cwd, "diff", *_DIFF_ARGS, *extra, merge_base, sha) if merge_base else None


async def _moved_hunks(
    cwd: Path, bases: tuple[str, str], heads: tuple[str, str], paths: set[str]
) -> frozenset[str] | None:
    """The ``paths`` whose unchanged patch text sits elsewhere on the new base, or None when git fails.

    Where the patch stayed in place, the two heads differ by exactly what the two bases differ by.
    """
    if not paths:
        return frozenset()
    sections = []
    for old, new in (bases, heads):
        diff = await _git_out(cwd, "--literal-pathspecs", "diff", *_DIFF_ARGS, "-U0", old, new, "--", *sorted(paths))
        if diff is None:
            return None
        sections.append(_file_sections(diff))
    by_base, by_head = sections
    return frozenset(p for p in paths if _patch_text(by_base.get(p, [])) != _patch_text(by_head.get(p, [])))


async def compare_pr_patches(cwd: Path, base_ref: str, old_sha: str, new_sha: str) -> PatchChanges | PatchUnreadable:
    """What changed in the PR's own patch from ``old_sha`` to ``new_sha``, each taken against its merge base.

    A rebase onto a moved base with the same patch is no change; on the same merge base the line numbers count too,
    so a block moved within its file is one. The changed lines come from the direct diff of
    the two commits, limited to the files whose patch changed, so a moved base inside such a file can only add
    lines, never hide one. Returns :class:`PatchUnreadable` when a commit is missing or git fails.
    """
    for sha in (old_sha, new_sha):
        if not sha or await _git_out(cwd, "cat-file", "-e", f"{sha}^{{commit}}") is None:
            return PatchUnreadable(f"commit {sha[:7] or '(none)'} is not in the checkout")
    old_base, new_base = await _merge_base(cwd, base_ref, old_sha), await _merge_base(cwd, base_ref, new_sha)
    old_patch = await _pr_patch(cwd, old_base, old_sha, "-U0")
    new_patch = await _pr_patch(cwd, new_base, new_sha, "-U0")
    if old_patch is None or new_patch is None:
        return PatchUnreadable(f"the PR patch against {base_ref} could not be read")
    try:
        old_sections, new_sections = _file_sections(old_patch), _file_sections(new_patch)
        comparable = list if old_base == new_base else _patch_text
        files = frozenset(
            path
            for path in old_sections.keys() | new_sections.keys()
            if comparable(old_sections.get(path, [])) != comparable(new_sections.get(path, []))
        )
        if old_base != new_base:
            same = (old_sections.keys() | new_sections.keys()) - files
            moved = await _moved_hunks(cwd, (old_base, new_base), (old_sha, new_sha), same)
            if moved is None:
                return PatchUnreadable("the diff between the two commits could not be read")
            files |= moved
        if not files:
            return PatchChanges(files=files, lines={}, line_count=0)
        interdiff = await _git_out(
            cwd, "--literal-pathspecs", "diff", *_DIFF_ARGS, "-U0", old_sha, new_sha, "--", *sorted(files)
        )
        if interdiff is None:
            return PatchUnreadable("the diff between the two commits could not be read")
        return _interdiff_changes(interdiff, files)
    except DiffParseError as exc:
        return PatchUnreadable(str(exc))


async def pr_patch(cwd: Path, base_ref: str, head_sha: str) -> str | None:
    """The branch's patch at ``head_sha`` against its merge base, renames detected, or None when unreadable."""
    merge_base = await _merge_base(cwd, base_ref, head_sha)
    return await _pr_patch(cwd, merge_base, head_sha, "--find-renames")


async def function_context_diff(cwd: Path, base_ref: str, head_sha: str) -> str | None:
    """The PR's patch at ``head_sha`` with whole-function context (``git diff -W``), or None when unreadable.

    Renames are detected, as in the ``gh pr diff`` text this stands in for.
    """
    if not head_sha or await _git_out(cwd, "cat-file", "-e", f"{head_sha}^{{commit}}") is None:
        return None
    merge_base = await _merge_base(cwd, base_ref, head_sha)
    return await _pr_patch(cwd, merge_base, head_sha, "--find-renames", "--function-context")
