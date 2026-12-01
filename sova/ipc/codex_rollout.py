"""Read a Codex session's cumulative token usage from its rollout file (issue #1395).

Codex writes every session to ``$CODEX_HOME/sessions/YYYY/MM/DD/rollout-<timestamp>-<session id>.jsonl`` as it
runs. Each ``event_msg`` line of payload type ``token_count`` carries ``info.total_token_usage``, a running total for
the whole session, so the last such event is what the session spent up to the moment it stopped writing. That is
the only usage record a spawn killed before ``turn.completed`` leaves behind.

The path is built only from the Codex home (``CODEX_HOME``, default ``~/.codex``) and a session id SOVA parsed from
the spawn's own ``thread.started`` event, validated here, never from run output or a handoff; the resolved file must
also stay inside the Codex home, or inside its ``sessions`` directory when that is a symlink to another disk.

``read_rollout_usage()`` returns ``None`` for "no usable data" (an unsafe id, a missing or unreadable file, or no
usable ``token_count`` event), never a zero-token reading, so a caller cannot mistake a lost session for a free
one. A line that is not valid JSON or UTF-8 (a final line cut off mid-write, even inside a multi-byte character,
by a killed process) is skipped and the last complete total is used: it is an exact
reading of the spend up to that event, while the cut line can never become readable. The file is read backward
from its end, at most ``MAX_SCAN_BYTES`` of it.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

from sova.utils.logging import get_logger

log = get_logger(component="ipc.codex_rollout")

# A Codex thread id is a UUID today. Allow any id of letters, digits, '-' and '_' so a format change does not
# silently stop recovery, while keeping out every path separator, '.', and glob metacharacter.
_SESSION_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{7,127}")
_ROLLOUT_GLOB = "sessions/*/*/*/rollout-*-{session_id}.jsonl"
# The glob's '*' can also absorb the head of a longer id ending in "-<session id>", so a candidate's name must be
# exactly the timestamp Codex writes followed by the id.
_ROLLOUT_NAME = r"rollout-\d{{4}}-\d{{2}}-\d{{2}}T\d{{2}}-\d{{2}}-\d{{2}}-{session_id}\.jsonl"
# Block size of the backward scan, and the most of a rollout's tail it reads. A session's last token_count
# event is near the end of its file; a rollout with none in its last MAX_SCAN_BYTES reads as no data.
_SCAN_CHUNK_BYTES = 64 * 1024
MAX_SCAN_BYTES = 16 * 1024 * 1024


@dataclass(frozen=True)
class RolloutUsage:
    """The last cumulative ``total_token_usage`` in one rollout file.

    Mapped like ``CodexStreamParser`` maps ``turn.completed`` usage: ``cached_input_tokens`` is the cache read
    figure. A field the event did not report is ``None``, a reported zero stays 0.
    """

    input_tokens: int
    output_tokens: int
    cache_read_tokens: int | None
    reasoning_tokens: int | None
    model: str


def codex_home(env: Mapping[str, str] | None = None) -> Path:
    """The Codex home a spawn with *env* writes to: ``CODEX_HOME``, else ``~/.codex``.

    ``None`` reads this process's environment, which is what ``agent_dispatch`` copies into the Codex child's.
    """
    source = os.environ if env is None else env
    raw = source.get("CODEX_HOME", "").strip()
    return Path(raw).expanduser() if raw else Path.home() / ".codex"


def valid_session_id(session_id: object) -> str | None:
    """*session_id* when it is a string safe to build a rollout file name from, else ``None``."""
    if isinstance(session_id, str) and _SESSION_ID_RE.fullmatch(session_id):
        return session_id
    return None


def find_rollout(session_id: str, home: Path) -> Path | None:
    """The rollout file of *session_id* under *home*, or ``None`` when there is none.

    A resumed session can leave several files with the same id; the newest by name (the name starts with its
    timestamp) is chosen, so the choice is deterministic.
    """
    sid = valid_session_id(session_id)
    if sid is None:
        log.warning("codex_rollout.invalid_session_id")
        return None
    name_re = re.compile(_ROLLOUT_NAME.format(session_id=re.escape(sid)))
    try:
        # A sessions directory symlinked elsewhere (another disk) is the operator's own choice of where Codex
        # writes, so its target counts as inside the Codex home too.
        roots = (home.resolve(), (home / "sessions").resolve())
        candidates = sorted(
            (path for path in home.glob(_ROLLOUT_GLOB.format(session_id=sid)) if name_re.fullmatch(path.name)),
            key=lambda p: p.name,
        )
    except OSError:
        log.warning("codex_rollout.search_failed", session_id=sid, exc_info=True)
        return None
    if not candidates:
        return None
    newest = candidates[-1]
    try:
        resolved = newest.resolve()
    except OSError:
        log.warning("codex_rollout.resolve_failed", session_id=sid, exc_info=True)
        return None
    if not any(resolved.is_relative_to(root) for root in roots):
        log.warning("codex_rollout.outside_codex_home", session_id=sid)
        return None
    return resolved


def _usage_int(usage: dict[str, Any], key: str) -> int | None:
    """A non-negative int field of *usage*, ``None`` when absent or not a usable integer."""
    value = usage.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _total_usage(payload: dict[str, Any]) -> dict[str, Any] | None:
    """A ``token_count`` payload's ``total_token_usage``, when it carries integer input and output totals."""
    info = payload.get("info")
    total = info.get("total_token_usage") if isinstance(info, dict) else None
    if not isinstance(total, dict):
        return None
    if _usage_int(total, "input_tokens") is None or _usage_int(total, "output_tokens") is None:
        return None
    return total


def _rollout_event(line: str) -> tuple[object, dict[str, Any]] | None:
    """One rollout line's ``(type, payload)``, ``None`` for a blank line or one without a payload object.

    Raises ``ValueError`` for a line that is not valid JSON (a line cut off mid-write).
    """
    if not line.strip():
        return None
    data = json.loads(line)
    if not isinstance(data, dict):
        return None
    payload = data.get("payload")
    if not isinstance(payload, dict):
        return None
    return data.get("type"), payload


@dataclass
class _RolloutScan:
    """What a backward pass over a rollout file has found so far.

    Lines arrive newest first, so the first usable total and the first ``turn_context`` model seen are the last
    ones the file records.
    """

    last_total: dict[str, Any] | None = None
    model: str = ""
    skipped: int = 0

    @property
    def done(self) -> bool:
        """Both the last total and the last model are known, so no older line can change the reading."""
        return self.last_total is not None and bool(self.model)

    def feed(self, line: str) -> None:
        try:
            event = _rollout_event(line)
        except ValueError:
            self.skipped += 1
            return
        if event is None:
            return
        kind, payload = event
        if kind == "turn_context" and not self.model and isinstance(payload.get("model"), str):
            self.model = payload["model"]
        elif kind == "event_msg" and self.last_total is None and payload.get("type") == "token_count":
            self.last_total = _total_usage(payload)


def _lines_from_end(fh: BinaryIO, limit: int) -> Iterator[bytes]:
    """The lines of *fh*, newest first, from at most its last *limit* bytes.

    Read in ``_SCAN_CHUNK_BYTES`` blocks from the end, so finding the last event of a long session costs a few
    blocks, not a parse of the whole file. A line the byte limit cuts through is not yielded.
    """
    end = fh.seek(0, os.SEEK_END)
    floor = max(0, end - limit)
    pos = end
    head = b""
    while pos > floor:
        size = min(_SCAN_CHUNK_BYTES, pos - floor)
        pos -= size
        fh.seek(pos)
        lines = (fh.read(size) + head).split(b"\n")
        # The first piece may be the tail end of a line that starts in an earlier block.
        head = lines[0]
        yield from reversed(lines[1:])
    if floor == 0:
        yield head


def read_rollout_usage(session_id: str, *, home: Path | None = None) -> RolloutUsage | None:
    """The last cumulative token usage *session_id*'s rollout file records, or ``None`` when it has none.

    The file is scanned backward from its end and only up to ``MAX_SCAN_BYTES``, so a long session's large
    rollout cannot keep the reading thread (``asyncio.to_thread()``, which a timeout cannot stop) busy for long.
    Every "no data" case (unsafe id, no file, unreadable, no ``token_count`` event with integer input and output
    totals in the scanned range) logs a warning and returns ``None``.
    """
    if valid_session_id(session_id) is None:
        log.warning("codex_rollout.invalid_session_id")
        return None
    codex_dir = home if home is not None else codex_home()
    path = find_rollout(session_id, codex_dir)
    if path is None:
        log.warning("codex_rollout.missing", session_id=session_id, codex_home=str(codex_dir))
        return None

    scan = _RolloutScan()
    try:
        with path.open("rb") as fh:
            for raw in _lines_from_end(fh, MAX_SCAN_BYTES):
                try:
                    line = raw.decode("utf-8")
                except UnicodeDecodeError:
                    # A process killed mid-write can cut its last line inside a multi-byte character: skip it like
                    # a cut-off JSON line and keep the last complete total.
                    scan.skipped += 1
                    continue
                scan.feed(line)
                if scan.done:
                    break
    except OSError:
        log.warning("codex_rollout.unreadable", session_id=session_id, path=str(path), exc_info=True)
        return None

    if scan.skipped:
        log.warning("codex_rollout.unparsable_lines", session_id=session_id, path=str(path), count=scan.skipped)
    last_total = scan.last_total
    if last_total is None:
        log.warning("codex_rollout.no_token_count", session_id=session_id, path=str(path))
        return None
    return RolloutUsage(
        input_tokens=last_total["input_tokens"],
        output_tokens=last_total["output_tokens"],
        cache_read_tokens=_usage_int(last_total, "cached_input_tokens"),
        reasoning_tokens=_usage_int(last_total, "reasoning_output_tokens"),
        model=scan.model,
    )
