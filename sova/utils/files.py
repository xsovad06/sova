"""File reading utilities."""

from __future__ import annotations

import json
import os
import secrets
import shutil
import time
from pathlib import Path
from typing import Any


def read_text_or_none(path: Path, *, newline: str | None = None) -> str | None:
    """Read a file's UTF-8 text content, returning None if missing, unreadable or not UTF-8.

    *newline* is ``open()``'s: the default translates every line ending to ``\\n``, and ``""`` keeps them as stored, for
    a caller that writes the text back.
    """
    if not path.is_file():
        return None
    try:
        if newline is None:
            return path.read_text(encoding="utf-8")
        with path.open(encoding="utf-8", newline=newline) as handle:
            return handle.read()
    except (OSError, UnicodeDecodeError):
        return None


def read_json_or_none(path: Path) -> Any | None:
    """Read and parse a file's JSON content, returning None if missing, unreadable, or invalid.

    The JSON literal ``null`` is None too, so use this only where "no usable value" is the whole answer. A caller that
    must log which failure it hit, or must not read a corrupt file as an empty one (``rtk.py``, ``permissions.py``, the
    dependency manifest scanners), keeps its own ``try``/``except`` on purpose.
    """
    text = read_text_or_none(path)
    if text is None:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def write_text_atomic(path: Path, content: str) -> None:
    """Write UTF-8 text so a concurrent reader sees the old file or the new one, never a partial one.

    Writes a temp file beside the destination and ``os.replace()``s it. Its name starts with a dot, so a
    ``glob("name-*.json")`` over the directory never lists it. It is ``fsync``ed before the rename, or a power loss
    could leave an empty destination; the directory entry is not, so after a crash either version is there.

    An existing destination keeps its permission bits. A new one gets ``0o666`` minus the umask, as from
    ``write_text()``: ``mkstemp()``'s 0600 would hide a handoff from another local reader, and reading ``os.umask()``
    changes it for every other thread for a moment.

    Errors propagate as ``OSError`` with the temp file removed. One left by a killed process is swept by
    ``remove_stale_temp_files()``.
    """
    tmp_path = path.with_name(f".{path.name}.{secrets.token_hex(8)}.tmp")
    fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        try:
            handle = os.fdopen(fd, "w", encoding="utf-8")
        except BaseException:
            # fdopen() did not take ownership of the descriptor, so close it here or it leaks.
            os.close(fd)
            raise
        with handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        if path.exists():
            shutil.copymode(path, tmp_path)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def remove_stale_temp_files(directory: Path, pattern: str, *, max_age_seconds: float = 300.0) -> int:
    """Delete files in *directory* matching *pattern* that were last modified over *max_age_seconds* ago.

    Sweeps the dot-prefixed ``.name.<token>.tmp`` files ``write_text_atomic()`` leaves when a
    process dies mid-write. The age floor keeps a writer that is mid-write right now safe.
    Best effort: a file that cannot be stat'ed or removed is skipped. Returns the number removed.
    """
    cutoff = time.time() - max_age_seconds
    removed = 0
    for tmp in directory.glob(pattern):
        try:
            if tmp.stat().st_mtime < cutoff:
                tmp.unlink(missing_ok=True)
                removed += 1
        except OSError:
            continue
    return removed
