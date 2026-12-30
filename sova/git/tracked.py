"""List, search and read what a project has committed: the reads behind a conversation's file tools (#1837).

Every answer comes from the tree of ``HEAD``, resolved to a commit id once per call, and never from the working tree,
the index or another revision: a file that is only on disk (``.env``, ``.claude/sova.db``) does not exist here. The
caller's directory bounds each call, also when it is a subdirectory of its repository.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field
from enum import StrEnum
from itertools import batched, islice
from pathlib import Path, PurePosixPath
from typing import Any

from sova.git.safety import _is_suspicious
from sova.utils.env import GIT_LOCATION_VARS
from sova.utils.logging import get_logger
from sova.utils.shell import ShellResult, run

log = get_logger(component="git.tracked")

MAX_LISTED_ENTRIES = 500
MAX_SEARCH_MATCHES = 100
MAX_READ_LINES = 400
MAX_LINE_CHARS = 500
MAX_RESULT_BYTES = 32 * 1024
MAX_FILE_BYTES = 1024 * 1024
# What one search may read and redact, however many files contain the text.
MAX_SEARCH_FILES = 200
MAX_SEARCH_BYTES = 10 * MAX_FILE_BYTES
MAX_QUERY_CHARS = 200
MAX_PATH_BYTES = 1024
# One deadline for a whole call: a search runs one git process per file it reads, a few at a time.
DEADLINE_S = 30.0
_SEARCH_CONCURRENCY = 8
# The part of MAX_RESULT_BYTES kept for the path, the message and the other fields around the lines.
_ENVELOPE_BYTES = 3 * 1024

_GIT_ERROR_RE = re.compile(r"^(?:error|fatal):", re.MULTILINE)
_CUT = "[...]"

# Replaces the secrets in a whole file's text. It must keep every newline, so a line keeps its committed number.
Redactor = Callable[[str], str]


class TrackedStatus(StrEnum):
    OK = "ok"
    NOT_FOUND = "not_found"
    REFUSED = "refused"
    NO_COMMIT = "no_commit"
    GIT_FAILED = "git_failed"


@dataclass(frozen=True)
class TrackedResult:
    """One answer. *message* says why there is none, or what was cut or left out of it."""

    status: TrackedStatus
    message: str = ""
    commit: str = ""
    truncated: bool = False
    data: dict[str, Any] = field(default_factory=dict)


class _NoAnswerError(Exception):
    def __init__(self, status: TrackedStatus, message: str) -> None:
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class _Tree:
    """The committed tree of one project directory; *prefix* is that directory inside its repository."""

    cwd: Path
    commit: str
    prefix: str

    def is_flagged(self, path: str) -> bool:
        return _is_suspicious(self.prefix + path)

    def answer(self, notes: list[str], *, truncated: bool, **data: Any) -> TrackedResult:
        message = " ".join(f"{note}." for note in notes)
        return TrackedResult(TrackedStatus.OK, message, self.commit[:12], truncated, data)


@dataclass(frozen=True)
class _Entry:
    path: str
    mode: str
    oid: str
    size: int

    @property
    def is_file(self) -> bool:
        return self.mode.startswith("100")

    @property
    def is_dir(self) -> bool:
        return self.mode.startswith("04")


async def list_tracked_files(project_dir: Path, path: str = "", *, start_after: str = "") -> TrackedResult:
    """The committed files at or below *path*, or one directory level when there are too many.

    *start_after* is the last name of a cut result: the listing goes on behind it.
    """
    return await _answer(_list(project_dir, path, start_after))


async def search_tracked_files(project_dir: Path, text: str, *, redact: Redactor, path: str = "") -> TrackedResult:
    """The committed lines that contain *text* literally, at or below *path*.

    A line counts only when it still contains *text* after *redact*, so a search for part of a secret gives the same
    result as a search for text that is not there. The exception: the search limits count files before redaction, so
    a search that hits them says so even when every hit is redacted.
    """
    return await _answer(_search(project_dir, text, path, redact))


async def read_tracked_file(
    project_dir: Path, path: str, *, redact: Redactor, start_line: int = 1, end_line: int | None = None
) -> TrackedResult:
    """Numbered lines of one committed file, redacted as a whole before the range is taken."""
    return await _answer(_read(project_dir, path, start_line, end_line, redact))


async def _answer(work: Coroutine[Any, Any, TrackedResult]) -> TrackedResult:
    try:
        async with asyncio.timeout(DEADLINE_S):
            return await work
    except _NoAnswerError as e:
        return TrackedResult(e.status, str(e))
    except TimeoutError:
        log.warning("git.tracked.deadline", seconds=DEADLINE_S)
        return TrackedResult(TrackedStatus.GIT_FAILED, f"Not finished within {DEADLINE_S:g}s; give a narrower path")


async def _list(project_dir: Path, raw_path: str, start_after: str) -> TrackedResult:
    path = _clean_path(raw_path)
    tree = await _open_tree(project_dir)
    files, notes = await _files_under(tree, path)
    names = [file.path for file in files]
    # git lists in byte order, which is also the order of the strings, so a name marks a place in the listing.
    rest = [name for name in names if name > start_after]
    shown = _fit(rest[:MAX_LISTED_ENTRIES], path)
    truncated = len(_fit(names[:MAX_LISTED_ENTRIES], path)) < len(names)
    if truncated:
        notes.append(
            f"{len(files)} files are too many to list, so this is one level: a name ending in / is a directory. "
            "Give it as path to see what is in it"
        )
        rest = [name for name in _one_level(names, path) if name > start_after]
        shown = _fit(rest[:MAX_LISTED_ENTRIES], path)
        if len(shown) < len(rest):
            notes.append(
                f"That level is cut too, at {len(shown)} of {len(rest)} names; continue with start_after {shown[-1]!r}"
            )
    return tree.answer(notes, truncated=truncated, path=path, entries=shown)


async def _search(project_dir: Path, text: str, raw_path: str, redact: Redactor) -> TrackedResult:
    # git grep takes a newline as "or", so a search over two lines would match either one.
    if not text or len(text) > MAX_QUERY_CHARS or "\n" in text or "\0" in text or not _is_encodable(text):
        raise _NoAnswerError(
            TrackedStatus.REFUSED, f"Give one line of text to find, at most {MAX_QUERY_CHARS} characters"
        )
    path = _clean_path(raw_path)
    tree = await _open_tree(project_dir)
    files, notes = await _files_under(tree, path)
    searchable = {file.path: file for file in files if file.size <= MAX_FILE_BYTES}
    if len(searchable) < len(files):
        notes.append(f"Files over 1 MB, not searched: {len(files) - len(searchable)}")

    matches: list[dict[str, Any]] = []
    found = await _files_containing(tree, text, path, searchable)
    candidates = _within_search_limits(found)
    truncated = len(candidates) < len(found)
    for batch in batched(candidates, _SEARCH_CONCURRENCY):
        contents = await asyncio.gather(*(_text_of(tree, file) for file in batch))
        for file, content in zip(batch, contents, strict=True):
            if content is not None:
                matches += await asyncio.to_thread(_matching_lines, file.path, content, text, redact)
        if len(matches) > MAX_SEARCH_MATCHES:
            break
    if truncated:
        notes.append("Too many files contain this text to read them all; give a narrower path or a longer text")

    shown = _fit(matches[:MAX_SEARCH_MATCHES], path)
    if len(shown) < len(matches):
        truncated = True
        notes.append(f"Cut at {len(shown)} matches; give a narrower path or a longer text")
    truncated |= _note_cut_lines([match["text"] for match in shown], notes)
    return tree.answer(notes, truncated=truncated, path=path, matches=shown)


async def _read(
    project_dir: Path, raw_path: str, start_line: int, end_line: int | None, redact: Redactor
) -> TrackedResult:
    path = _clean_path(raw_path)
    if not path:
        raise _NoAnswerError(TrackedStatus.REFUSED, "Give the path of the file to read")
    if start_line < 1 or (end_line is not None and end_line < start_line):
        raise _NoAnswerError(
            TrackedStatus.REFUSED, "Lines count from 1, and the end line cannot be before the start line"
        )
    tree = await _open_tree(project_dir)
    entry = await _entry_at(tree, path)
    if entry.is_dir:
        raise _NoAnswerError(TrackedStatus.REFUSED, f"{path!r} is a directory; list it instead")
    if entry.size > MAX_FILE_BYTES:
        raise _NoAnswerError(TrackedStatus.REFUSED, f"{path!r} is over 1 MB, which is too large to read here")
    content = await _text_of(tree, entry)
    if content is None:
        raise _NoAnswerError(TrackedStatus.REFUSED, f"{path!r} is binary, so it cannot be shown")
    lines = await asyncio.to_thread(_redacted_lines, content, redact)
    if start_line > max(len(lines), 1):
        raise _NoAnswerError(TrackedStatus.REFUSED, f"{path!r} has only {len(lines)} lines")

    wanted_end = len(lines) if end_line is None else min(end_line, len(lines))
    clipped = [_clip(line) for line in lines[start_line - 1 : min(wanted_end, start_line - 1 + MAX_READ_LINES)]]
    shown = _fit([f"{number}: {line}" for number, line in enumerate(clipped, start_line)], path)
    last = start_line + len(shown) - 1
    notes: list[str] = []
    truncated = last < wanted_end
    if truncated:
        notes.append(f"Cut after line {last}; continue with start line {last + 1}")
    truncated |= _note_cut_lines(clipped[: len(shown)], notes)
    return tree.answer(
        notes, truncated=truncated, path=path, start_line=start_line, end_line=last, total_lines=len(lines), lines=shown
    )


def _within_search_limits(files: list[_Entry]) -> list[_Entry]:
    """The leading *files* that one search may read."""
    read_bytes = 0
    for index, file in enumerate(files):
        read_bytes += file.size
        if index == MAX_SEARCH_FILES or read_bytes > MAX_SEARCH_BYTES:
            return files[:index]
    return files


def _is_encodable(text: str) -> bool:
    """Whether *text* can be a process argument: a lone surrogate from a JSON escape cannot."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _clean_path(path: str) -> str:
    """*path* in its plain relative form ("" is the project directory), refused before git runs when it could leave."""
    parts = PurePosixPath(path).parts
    if path.startswith("/") or ".." in parts or "\\" in path or "\0" in path or not _is_encodable(path):
        raise _NoAnswerError(
            TrackedStatus.REFUSED, "Give a path relative to the project directory, with / separators and no '..'"
        )
    if len(path.encode("utf-8")) > MAX_PATH_BYTES:
        raise _NoAnswerError(TrackedStatus.REFUSED, "That path is too long")
    return "/".join(parts)


async def _run_git(cwd: Path, *args: str) -> ShellResult:
    env = {key: value for key, value in os.environ.items() if key not in GIT_LOCATION_VARS}
    # A partial clone would otherwise fetch a missing object. Messages are read below, so they must be English.
    env |= {"GIT_NO_LAZY_FETCH": "1", "LC_ALL": "C"}
    options = ("--literal-pathspecs", "--no-replace-objects")
    try:
        return await run("git", *options, *args, cwd=cwd, env=env, timeout=DEADLINE_S)
    except OSError as e:
        log.warning("git.tracked.not_started", command=args[0], error=str(e))
        raise _NoAnswerError(TrackedStatus.GIT_FAILED, "git could not be started in the project directory") from e


async def _git(cwd: Path, *args: str, ok: tuple[int, ...] = (0,)) -> str:
    """The output of one git command, which either succeeded or raises: a failure is never an empty output."""
    result = await _run_git(cwd, *args)
    # git grep names an object it cannot read on stderr only, and exits as it does for no match.
    if result.returncode not in ok or _GIT_ERROR_RE.search(result.stderr):
        log.warning("git.tracked.failed", command=args[0], code=result.returncode, stderr=result.stderr[:200])
        raise _NoAnswerError(
            TrackedStatus.GIT_FAILED, f"git {args[0]} failed, so this says nothing about what the project contains"
        )
    return result.stdout


async def _open_tree(project_dir: Path) -> _Tree:
    # Not HEAD^{commit}: a commit object git cannot read would exit 1 there, as a HEAD without a commit does. Without
    # the peel its id comes back, and the ls-tree every call runs next fails.
    result = await _run_git(project_dir, "rev-parse", "--show-prefix", "--verify", "-q", "HEAD")
    # A broken repository says "not a git repository: <path>" instead, and that is a failure.
    if result.returncode == 1 and await _has_damaged_ref(project_dir):
        raise _NoAnswerError(TrackedStatus.GIT_FAILED, "git could not read the project's last commit")
    if result.returncode == 1 or "not a git repository (or any" in result.stderr:
        raise _NoAnswerError(TrackedStatus.NO_COMMIT, "This project is not a git repository, or HEAD has no commit yet")
    if not result.success:
        log.warning("git.tracked.failed", command="rev-parse", code=result.returncode, stderr=result.stderr[:200])
        raise _NoAnswerError(TrackedStatus.GIT_FAILED, "git could not read the project's last commit")
    prefix, _, commit = result.stdout.removesuffix("\n").rpartition("\n")
    return _Tree(project_dir, commit, prefix)


async def _has_damaged_ref(cwd: Path) -> bool:
    """Whether HEAD names a branch whose ref is broken, which ``rev-parse`` reports like a branch without a commit."""
    ref = (await _git(cwd, "symbolic-ref", "-q", "HEAD", ok=(0, 1))).strip()
    if not ref:
        return False
    result = await _run_git(cwd, "for-each-ref", ref)
    return not result.success or "broken ref" in result.stderr


async def _ls_tree(tree: _Tree, mode: str, *paths: str) -> list[_Entry]:
    entries: list[_Entry] = []
    output = await _git(tree.cwd, "ls-tree", mode, "-l", "-z", tree.commit, "--", *paths)
    for line in filter(None, output.split("\0")):
        meta, _, path = line.partition("\t")
        file_mode, _type, oid, size = meta.split()
        entries.append(_Entry(path, file_mode, oid, int(size) if size.isdigit() else 0))
    return entries


async def _entry_at(tree: _Tree, path: str) -> _Entry:
    """The committed file or directory at *path*, which must not be flagged, a link or reached through one."""
    steps = [str(parent) for parent in reversed(PurePosixPath(path).parents)][1:] + [path]
    found = {entry.path: entry for entry in await _ls_tree(tree, "-t", *steps)}
    for step in steps:
        if step in found and not (found[step].is_file or found[step].is_dir):
            raise _NoAnswerError(
                TrackedStatus.REFUSED, f"{step!r} is a symlink or a submodule, which is never followed"
            )
    if path not in found:
        raise _NoAnswerError(TrackedStatus.NOT_FOUND, f"{path!r} is not a committed file or directory of this project")
    if tree.is_flagged(path):
        raise _NoAnswerError(TrackedStatus.REFUSED, f"{path!r} is withheld: its name marks a secret or local state")
    return found[path]


async def _files_under(tree: _Tree, path: str) -> tuple[list[_Entry], list[str]]:
    """The files that may be shown at or below *path*, and notes on what was left out."""
    if path:
        await _entry_at(tree, path)
    entries = await _ls_tree(tree, "-r", *filter(None, [path]))
    files = [entry for entry in entries if entry.is_file]
    allowed = [file for file in files if not tree.is_flagged(file.path)]
    notes: list[str] = []
    if len(allowed) < len(files):
        notes.append(f"Files withheld because their names mark secrets or local state: {len(files) - len(allowed)}")
    if len(files) < len(entries):
        notes.append(f"Symlinks and submodules left out: {len(entries) - len(files)}")
    return allowed, notes


async def _files_containing(tree: _Tree, text: str, path: str, searchable: dict[str, _Entry]) -> list[_Entry]:
    # Each flag pins what the repository's own git config could change. --text because the check for a binary file
    # would read .gitattributes from the working tree; _text_of() drops those files instead.
    flags = ("-l", "-z", "-F", "--text", "--no-textconv", "--no-color", "--no-recurse-submodules", "--full-name")
    paths = filter(None, [path])
    output = await _git(tree.cwd, "grep", *flags, "-e", text, tree.commit, "--", *paths, ok=(0, 1))
    lead = f"{tree.commit}:{tree.prefix}"
    names = (name.removeprefix(lead) for name in output.split("\0"))
    return [searchable[name] for name in names if name in searchable]


async def _text_of(tree: _Tree, file: _Entry) -> str | None:
    """The committed content of *file*, with U+FFFD for bytes that are not UTF-8, or ``None`` when it is binary."""
    content = await _git(tree.cwd, "cat-file", "blob", file.oid)
    return content if "\0" not in content else None


def _redacted_lines(content: str, redact: Redactor) -> list[str]:
    lines = redact(content).split("\n")
    if len(lines) != content.count("\n") + 1:
        raise ValueError("The redactor changed the number of lines")
    if not content or content.endswith("\n"):
        lines.pop()
    return lines


def _matching_lines(path: str, content: str, text: str, redact: Redactor) -> list[dict[str, Any]]:
    pairs = zip(content.split("\n"), _redacted_lines(content, redact), strict=False)
    hits = (
        {"path": path, "line": number, "text": _clip(shown, shown.index(text))}
        for number, (committed, shown) in enumerate(pairs, 1)
        if text in committed and text in shown
    )
    return list(islice(hits, MAX_SEARCH_MATCHES + 1))


def _clip(line: str, at: int = 0) -> str:
    """*line* up to ``MAX_LINE_CHARS``, from *at* when that is too far in. Only a cut line is longer than the limit."""
    line = line.removesuffix("\r")
    if len(line) <= MAX_LINE_CHARS:
        return line
    start = 0 if at + MAX_QUERY_CHARS <= MAX_LINE_CHARS else min(at, len(line) - MAX_LINE_CHARS)
    end = start + MAX_LINE_CHARS
    return (_CUT if start else "") + line[start:end] + (_CUT if end < len(line) else "")


def _note_cut_lines(lines: list[str], notes: list[str]) -> bool:
    if not any(len(line) > MAX_LINE_CHARS for line in lines):
        return False
    notes.append(f"Lines over {MAX_LINE_CHARS} characters are cut at {_CUT}; search for a text in one to see that part")
    return True


def _one_level(names: list[str], path: str) -> list[str]:
    base = f"{path}/" if path else ""
    return list(dict.fromkeys(base + "".join(name.removeprefix(base).partition("/")[:2]) for name in names))


def _json_bytes(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False).encode("utf-8"))


def _fit(items: list[Any], path: str) -> list[Any]:
    """The leading *items* that fit into one result as JSON, next to the *path* it repeats."""
    left = MAX_RESULT_BYTES - _ENVELOPE_BYTES - _json_bytes(path)
    for index, item in enumerate(items):
        left -= _json_bytes(item) + len(", ")
        if left < 0:
            return items[:index]
    return items
