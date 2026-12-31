"""The server's readable terminal log: one plain sentence per thing that happened.

``ReadableConsole`` is the last structlog processor of a server (``setup_logging(console=...)``) and also renders
what third-party libraries log through ``ReadableStdlibHandler``. What a line says is ``sova.utils.log_sentences``'s;
this module lays it out, and tells a repeated problem once an hour with a count. ``.claude/sova.log`` keeps every event.
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
import sys
import textwrap
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, MutableMapping
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import structlog

from sova.utils.formatting import strip_ansi
from sova.utils.log_sentences import SOURCES, Sentence, generic, sentence_for

REPEAT_WINDOW_S = 3600.0
# How long a failure's own event speaks for the callers it reaches. Longer than the 30 s in which a failed PR listing
# is not asked again, whose callers fail with nothing new logged.
_SAME_FAILURE_S = 60.0
_MAX_REMEMBERED = 500
_PROJECT_WIDTH = 16
_TAG_WIDTH = 6
_MIN_TEXT_WIDTH = 30
_SERVER_LABEL = "server"
# The levels of a problem, and the word each is shown with.
_LEVEL_TAGS = {"warning": "WARN", "error": "ERROR", "critical": "ERROR"}
# A "Planner: ..." line repeats as "Planner: same problem, ..."; a longer opening is no subject.
_SUBJECT_MAX = 24

_RESET, _DIM, _CYAN = "\033[0m", "\033[2m", "\033[36m"
_TAG_COLORS = {"WARN": "\033[33m", "ERROR": "\033[1;31m", "FAILED": "\033[1;31m"}

# uvicorn logs its own plain texts; these become events with a sentence, and its other info lines stay out.
_UVICORN_EVENTS = (
    ("Uvicorn running on", "uvicorn.listening"),
    ("Shutting down", "uvicorn.stopping"),
    ("Finished server process", "uvicorn.stopped"),
)
_URL = re.compile(r"https?://\S+")
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


@dataclass
class _Told:
    """When a problem was last told, and how often it came back since."""

    at: float
    last: float
    clock: str
    topic: str
    more: int = 0


def _printable(text: str) -> str:
    """*text* without what could steer the terminal: it can quote a request path, a PR title or a command's stderr."""
    return _CONTROL.sub("", strip_ansi(text))


def mark_told(exc: BaseException) -> None:
    """Keep the terminal from telling *exc* again: Starlette re-raises what the catch-all route handler answered, and
    uvicorn then logs it a second time."""
    with contextlib.suppress(AttributeError):
        exc.sova_told = True  # type: ignore[attr-defined]


def project_label(event: MutableMapping[str, Any]) -> str:
    """The project a line belongs to: the one bound to the running work, else the one its own fields name."""
    for key in ("project", "project_dir", "slug", "repo"):
        if value := event.get(key):
            return Path(str(value)).name
    # A failed request is logged outside the project middleware; its path still names the project ("/p/<slug>/...").
    parts = str(event.get("route") or "").split("/")
    return parts[2] if len(parts) > 2 and parts[1] == "p" and parts[2] else _SERVER_LABEL


def _project_identity(event: MutableMapping[str, Any], label: str) -> str:
    """What tells two projects apart: two checkouts may share the folder name that is shown."""
    return str(event.get("project_path") or event.get("project_dir") or label)


def _clean(text: str) -> str:
    return _printable(" ".join(text.split()))


def _local_time(timestamp: object) -> datetime:
    try:
        return datetime.fromisoformat(str(timestamp)).astimezone()
    except ValueError:
        return datetime.now().astimezone()


class ReadableConsole:
    """Render an event as its terminal line, or drop it (``structlog.DropEvent``) when it has nothing to say.

    *verbose* shows every event, repeats and tracebacks included. *show_project* adds the project column, for a server
    of several projects. On a terminal a line carries the time, colours and wraps under its own text; anywhere else (a
    service's log file) it carries the date as well and stays on one line.
    """

    def __init__(
        self,
        *,
        verbose: bool = False,
        show_project: bool = False,
        terminal: bool | None = None,
        width: Callable[[], int] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._verbose = verbose
        self._show_project = show_project
        self._terminal = sys.stderr.isatty() if terminal is None else terminal
        self._width = width or _terminal_width
        self._clock = clock
        self._told: OrderedDict[tuple[str, str], _Told] = OrderedDict()
        self._sources_at: dict[tuple[str, str], float] = {}
        self._lock = threading.Lock()

    def __call__(self, _logger: object, _method: str, event: MutableMapping[str, Any]) -> str:
        level = str(event.get("level", "info")).lower()
        name = str(event.get("event", ""))
        problem = level in _LEVEL_TAGS
        sentence = self._sentence(name, event, problem=problem)
        when = _local_time(event.get("timestamp"))
        project = _SERVER_LABEL if sentence.server_wide else _printable(project_label(event))
        text = sentence.text
        extra = [f"Fix: {sentence.fix}"] if sentence.fix else []
        extra += [sentence.note] if sentence.note else []
        if not self._verbose:
            identity = project if sentence.server_wide else _project_identity(event, project)
            self._drop_if_told_by_source(name, sentence, identity)
            repeated = self._repeated(sentence, identity, problem=problem, clock_text=f"{when:%H:%M}")
            if repeated is not None:
                text, extra = repeated, []
        line = self._layout(when, project, sentence.tag or _LEVEL_TAGS.get(level, ""), text, extra)
        if self._verbose and event.get("exception"):
            line += "\n" + _printable(str(event["exception"]))
        return line

    def _sentence(self, name: str, event: MutableMapping[str, Any], *, problem: bool) -> Sentence:
        """What to say for *event*, made safe for the terminal; raises ``DropEvent`` when there is nothing to say."""
        sentence = sentence_for(name, event, problem=problem)
        if sentence is None or (self._verbose and not sentence.text):
            if not self._verbose:
                raise structlog.DropEvent
            sentence = generic(name, event)
        return replace(sentence, text=_clean(sentence.text), fix=_clean(sentence.fix), note=_clean(sentence.note))

    def _drop_if_told_by_source(self, name: str, sentence: Sentence, project: str) -> None:
        """Raise ``DropEvent`` for a caller's line about a failure whose own event was logged just before."""
        now = self._clock()
        if name in SOURCES:
            self._sources_at[(project, name)] = now
        seen = [self._sources_at.get((project, source)) for source in sentence.told_by]
        if any(at is not None and now - at < _SAME_FAILURE_S for at in seen):
            raise structlog.DropEvent

    def _repeated(self, sentence: Sentence, project: str, *, problem: bool, clock_text: str) -> str | None:
        """The text of a problem told before and due again, or None to tell *sentence* in full.

        Raises ``DropEvent`` while the same problem was told within the last hour.
        """
        with self._lock:
            if sentence.resolves:
                self._forget(project, sentence.resolves)
            if not sentence.text:
                raise structlog.DropEvent
            if sentence.once and sentence.topic:  # a newer state of the topic: the older one is news if it returns
                self._forget(project, sentence.topic, keep=sentence.text)
            if not (problem or sentence.once):
                return None
            key, now = (project, sentence.text), self._clock()
            told = self._told.get(key)
            if told is not None and now - told.at < REPEAT_WINDOW_S:
                told.more += 1
                told.last = now
                raise structlog.DropEvent
            if told is not None and now - told.last >= REPEAT_WINDOW_S:
                told = None  # it stayed away for the whole window, so it is told in full again
            self._told[key] = _Told(now, now, clock_text, sentence.topic)
            self._told.move_to_end(key)
            while len(self._told) > _MAX_REMEMBERED:
                self._told.popitem(last=False)
        if told is None or not told.more:
            return None
        times = f"{told.more + 1} more times since {told.clock}"  # the dropped ones and this one
        subject, separator, _rest = sentence.text.partition(": ")
        if separator and len(subject) <= _SUBJECT_MAX:
            return f"{subject}: same problem, {times}"
        return f"{sentence.text.rstrip('.')} ({times})"

    def _forget(self, project: str, topic: str, *, keep: str | None = None) -> None:
        """Drop what *project* was told about *topic*, except the text *keep*. The caller holds the lock."""
        stale = [k for k, told in self._told.items() if told.topic == topic and k[0] == project and k[1] != keep]
        for key in stale:
            del self._told[key]

    def _layout(self, when: datetime, project: str, tag: str, text: str, extra: list[str]) -> str:
        columns = [(f"{when:%H:%M:%S}" if self._terminal else f"{when:%Y-%m-%d %H:%M:%S}", _DIM)]
        if self._show_project:
            shown = project if len(project) <= _PROJECT_WIDTH else project[: _PROJECT_WIDTH - 1] + "~"
            columns.append((f"{shown:<{_PROJECT_WIDTH}}", _CYAN))
        columns.append((f"{tag:<{_TAG_WIDTH}}", _TAG_COLORS.get(tag, "")))
        head = "  ".join(column for column, _color in columns) + " "
        if not self._terminal:
            opening = text if text.endswith((".", "!", "?")) or not extra else f"{text}."
            return " ".join([head + opening, *extra])
        width = max(self._width() - len(head), _MIN_TEXT_WIDTH)
        lines = [
            line
            for part in [text, *extra]
            for line in textwrap.wrap(part, width, break_long_words=False, break_on_hyphens=False)
        ] or [""]
        colored = "  ".join(f"{color}{column}{_RESET}" if color else column for column, color in columns) + " "
        return "\n".join([colored + lines[0], *(" " * len(head) + line for line in lines[1:])])


def _terminal_width() -> int:
    try:
        return os.get_terminal_size(sys.stderr.fileno()).columns
    except (OSError, ValueError):
        return 120


class ReadableStdlibHandler(logging.Handler):
    """Shows what uvicorn, asyncio and other libraries log in the same form as SOVA's own events."""

    def __init__(self, console: ReadableConsole, to_event: Callable[[logging.LogRecord], dict[str, Any]]) -> None:
        super().__init__(logging.INFO)
        self._console = console
        self._to_event = to_event

    def emit(self, record: logging.LogRecord) -> None:
        try:
            if record.exc_info and getattr(record.exc_info[1], "sova_told", False):
                return
            event = self._to_event(record)
            if record.name.startswith("uvicorn"):
                text = str(event["event"])
                event["event"] = next((name for opening, name in _UVICORN_EVENTS if text.startswith(opening)), text)
                if url := _URL.search(text):
                    event["url"] = url.group()
            print(self._console(None, record.levelname.lower(), event), file=sys.stderr, flush=True)
        except structlog.DropEvent:
            return
        except Exception:  # noqa: BLE001 (logging's own contract: a handler reports a failure through handleError())
            self.handleError(record)
