"""The open questions `/decisions` prepared: one prompt file each, shown on every Work card its `ref` names.

Only the frontmatter is used here; the body is for the session that opens the file. Nothing is cached, so a new or
deleted file shows on the next board build.
"""

from __future__ import annotations

import asyncio
import codecs
import json
import os
import re
import stat
from collections import defaultdict
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path

from sova.commands.catalog import parse_frontmatter
from sova.utils.dedup_log import FileVersion, warn_once_per_version
from sova.utils.formatting import truncate
from sova.utils.logging import get_logger
from sova.utils.shell import run

log = get_logger(component="dashboard.decision_files")

_FOLDER = ".claude/agent-control/decisions"
# The name goes into the line the owner pastes into a session, so nothing outside this form is ever offered.
_NAME_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*\.md")
_MAX_NAME_CHARS = 120
_REF_RE = re.compile(r"(pr:)?(\d{1,18})", re.ASCII)
_MAX_QUESTION_CHARS = 300
_MAX_CHECKED_CHARS = 60
_READ_BYTES = 64 * 1024
_LOOKUP_FAILED = "decisions.checkout_lookup_failed"
_FOLDER_UNREADABLE = "decisions.folder_unreadable"

# The board is polled, so a broken file is warned about once per version of it, not on every build.
_warned: dict[str, FileVersion] = {}
# The (event, path) failures with no file version to go by, reported once until the lookup or read succeeds again.
_failing: set[tuple[str, str]] = set()


def reset_warnings() -> None:
    """Forget which broken files were reported. Test-only, like ``reset_board_cache()``."""
    _warned.clear()
    _failing.clear()


def _warn_once(event: str, path: Path, **fields: object) -> None:
    key = (event, str(path))
    (log.debug if key in _failing else log.warning)(event, path=str(path), **fields)
    _failing.add(key)


@dataclass
class DecisionIndex:
    """The readable prompt files as card payloads, by the numbers they name.

    Each has ``file, question, checked, copy, open_in``. ``open_in`` is the checkout the session has to start in when
    that is not the dashboard's own project, else empty.
    """

    by_issue: dict[int, list[dict[str, str]]] = field(default_factory=lambda: defaultdict(list))
    by_pr: dict[int, list[dict[str, str]]] = field(default_factory=lambda: defaultdict(list))

    def for_card(self, issue: int | None, pr: int | None) -> list[dict[str, str]]:
        """The decisions naming a card's issue or its PR, each once, ordered by file name."""
        found = [] if issue is None else self.by_issue.get(issue, [])
        found = found + ([] if pr is None else self.by_pr.get(pr, []))
        by_file = {decision["file"]: decision for decision in found}
        return [by_file[name] for name in sorted(by_file)]


async def load_decisions(project_dir: Path) -> DecisionIndex | None:
    """``read_decisions()`` for *project_dir*'s folder in the primary checkout, when it is in a linked worktree."""
    root = project_dir
    # A project can sit below the top of its checkout. An ordinary checkout has a `.git` directory: no git call.
    top = next((folder for folder in (project_dir, *project_dir.parents) if (folder / ".git").exists()), None)
    if top is not None and (top / ".git").is_file():
        primary = await _primary_root(top)
        if primary is None:
            return None
        root = primary / project_dir.relative_to(top)
    # The copied line's path is relative, so it only works in a session started where the file is.
    return await asyncio.to_thread(read_decisions, root, "" if root == project_dir else str(root))


async def _primary_root(checkout: Path) -> Path | None:
    """The primary checkout of *checkout*, itself unless a linked worktree; ``None``, logged, when git cannot say."""
    try:
        result = await run("git", "rev-parse", "--path-format=absolute", "--git-dir", "--git-common-dir", cwd=checkout)
    except OSError:
        _warn_once(_LOOKUP_FAILED, checkout, exc_info=True)
        return None
    lines = result.stdout.strip().splitlines()
    # A git older than `--path-format` echoes the flag back and still exits 0.
    if not result.success or len(lines) != 2:
        _warn_once(_LOOKUP_FAILED, checkout, reason=result.stderr.strip() or "unexpected git output")
        return None
    _failing.discard((_LOOKUP_FAILED, str(checkout)))
    git_dir, common = lines
    # A submodule or a `--separate-git-dir` checkout has a `.git` file but no second git dir. A worktree of one, or of
    # a bare clone, has no primary checkout to derive, so it keeps its own folder.
    if git_dir == common or Path(common).name != ".git":
        return checkout
    return Path(common).parent


def read_decisions(root: Path, open_in: str = "") -> DecisionIndex | None:
    """Index the prompt files under *root*; ``None`` when the folder exists but could not be read.

    A project with no folder has an empty index. A file that is broken, or whose name does not fit the format, is
    logged and left out, and the others still load. A symlink could point anywhere, so it is not followed.
    """
    folder = root / _FOLDER
    try:
        paths = _prompt_files(folder)
    except FileNotFoundError:
        paths = []
    except OSError:
        _warn_once(_FOLDER_UNREADABLE, folder, exc_info=True)
        return None
    _failing.discard((_FOLDER_UNREADABLE, str(folder)))
    index = DecisionIndex()
    for path in paths:
        try:
            issues, prs, decision = _parse(path.name, _read_head(path))
        except FileNotFoundError:
            continue  # deleted since the listing: the question was settled
        except (OSError, ValueError) as exc:  # a UnicodeError is a ValueError
            warn_once_per_version(log, "decisions.file_skipped", path, _warned, reason=str(exc), exc_info=True)
            continue
        decision["open_in"] = open_in
        for number in issues:
            index.by_issue[number].append(decision)
        for number in prs:
            index.by_pr[number].append(decision)
    return index


def _prompt_files(folder: Path) -> list[Path]:
    """The regular ``.md`` files in *folder* by name; ``OSError`` when it cannot be listed or entered."""
    paths = []
    for name in sorted(os.listdir(folder)):
        path = folder / name
        if not name.endswith(".md"):
            continue
        # An lstat needs no access to the file itself, so any other failure here is the folder's.
        with suppress(FileNotFoundError):
            if stat.S_ISREG(path.lstat().st_mode):
                paths.append(path)
    return paths


def _read_head(path: Path) -> str:
    """The start of a prompt file: enough for its frontmatter, however long the body is."""
    with path.open("rb") as handle:
        data = handle.read(_READ_BYTES + 1)
    # Not final when the read was cut, so a character split by the cut is dropped instead of failing the file.
    return codecs.getincrementaldecoder("utf-8")().decode(data[:_READ_BYTES], final=len(data) <= _READ_BYTES)


def _parse(name: str, text: str) -> tuple[set[int], set[int], dict[str, str]]:
    """The issues and PRs a prompt file names, and its card payload; ``ValueError`` when it does not fit the format."""
    if len(name) > _MAX_NAME_CHARS:
        raise ValueError(f"the file name is longer than {_MAX_NAME_CHARS} characters")
    if not _NAME_RE.fullmatch(name):
        raise ValueError("the file name is not lowercase words or digits joined by single hyphens")
    parsed = parse_frontmatter(text)
    if parsed is None:
        raise ValueError("no frontmatter")
    fields = {}
    for key in ("ref", "question", "checked"):
        value = parsed[0].get(key)
        fields[key] = " ".join(_unquote(value).split()) if isinstance(value, str) else ""
        if not fields[key]:
            raise ValueError(f"no {key}")
        # A quoted value can hold a lone surrogate escape, which would fail the whole board response.
        fields[key].encode("utf-8")
    issues: set[int] = set()
    prs: set[int] = set()
    for part in fields["ref"].split(","):
        match = _REF_RE.fullmatch(part.strip())
        if match is None:
            raise ValueError("ref is not a list of issue numbers and pr:<number>")
        (prs if match[1] else issues).add(int(match[2]))
    decision = {
        "file": name,
        "question": truncate(fields["question"], _MAX_QUESTION_CHARS),
        "checked": truncate(fields["checked"], _MAX_CHECKED_CHARS),
        "copy": f"Read {_FOLDER}/{name} and start from there.",
    }
    return issues, prs, decision


def _unquote(value: str) -> str:
    """A YAML scalar without its quotes, which ``parse_frontmatter()`` keeps."""
    if len(value) < 2 or value[0] != value[-1] or value[0] not in "\"'":
        return value
    if value[0] == "'":
        return value[1:-1].replace("''", "'")
    try:
        return str(json.loads(value))
    except ValueError:
        return value[1:-1]
