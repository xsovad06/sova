"""Size-capping for text injected into an LLM prompt.

``trim_payload()`` cuts every capped payload (hook output, CI logs, spec context)
the same way, marks it the same way, and logs its before and after size.
``trim_check_output()`` cuts a failed command's two streams, where the failure
message can sit anywhere, and marks its cuts with headings instead. Callers redact before trimming: a cut made first
could split a secret in a way the redaction pattern no longer matches.
"""

from __future__ import annotations

import re
from collections import Counter
from itertools import accumulate
from typing import Literal

from sova.utils.formatting import strip_ansi
from sova.utils.logging import get_logger

log = get_logger(component="llm.payload")

TRUNCATION_MARKER = "...(truncated)"

KeepDirection = Literal["tail", "head"]


def trim_payload(text: str, limit: int, *, label: str, keep: KeepDirection = "tail") -> str:
    """Trim *text* to *limit* preserved characters, marking the cut.

    ``keep="tail"`` (default) keeps the end, where errors and stack traces live,
    and prefixes the marker. ``keep="head"`` keeps the start (a spec's Solution
    section) and suffixes the marker. The marker is added on top of *limit*, not
    counted against it. Text at or under *limit* (and empty text) is returned
    untouched with no log.

    The cut can land mid-line or mid-token; it is deliberately not realigned,
    so the result size stays predictable. Lengths count characters, so a
    multibyte code point is never split.

    Trimming an already-trimmed value never stacks a second marker: the existing
    marker is set aside, the payload is measured without it, and a payload that
    now fits is returned as it came in.

    *label* names the payload in the ``llm.payload.trimmed`` log event.
    """
    marker = f"{TRUNCATION_MARKER}\n" if keep == "tail" else f"\n{TRUNCATION_MARKER}"
    body = text.removeprefix(marker) if keep == "tail" else text.removesuffix(marker)
    limit = max(limit, 0)
    if len(body) <= limit:
        return text

    kept = body[len(body) - limit :] if keep == "tail" else body[:limit]
    log.info("llm.payload.trimmed", label=label, keep=keep, original_chars=len(body), kept_chars=len(kept), limit=limit)
    return f"{marker}{kept}" if keep == "tail" else f"{kept}{marker}"


# Shown where lines between two excerpts are left out.
_EXCERPT_GAP = "[...]"

# Lines quoted around a failure marker: more after it, since a check prints its details below the message.
_EXCERPT_LINES_BEFORE = 3
_EXCERPT_LINES_AFTER = 10

# A longer line is clipped around its marker.
_EXCERPT_LINE_CHARS = 400


# Not after a letter: pytest's XFAIL is an expected failure.
_FAIL_MARKER = re.compile(r"(?<![A-Za-z])FAIL")

# Lowercase "error" counts only as compilers and linters print it, not in prose: "error:" (mypy, gcc),
# "error[E0308]" (rustc), "error TS2322" (tsc), and eslint's column, padded with two spaces.
# The last alternatives are what pre-commit, git, Go, Rust, Python tracebacks and ruff's summary print.
_ERROR_MARKER = re.compile(
    r"Error|\bERRORS?\b|\berror(?=:|\[| {2}| [A-Z]+\d)"
    r"|Failed\b|\bfatal:|\bpanic(?:ked\b|:)|^Traceback \(|\bFound \d+ errors?\b"
)


def _find_marker(line: str) -> tuple[int, int] | None:
    """(tier, offset) of the failure marker in *line*, tier 0 being the most telling, or None without one."""
    if match := _FAIL_MARKER.search(line):
        return (0 if match.start() == 0 else 1), match.start()
    if match := _ERROR_MARKER.search(line):
        return 2, match.start()
    return None


class _Stream:
    """One output stream of a failed command: the lines picked as excerpts, and the tail shown whole."""

    def __init__(self, name: str, text: str, line_chars: int) -> None:
        self.text = text
        self.lines = text.split("\n")
        self.line_starts = list(accumulate((len(line) + 1 for line in self.lines), initial=0))
        self.markers = {i: marker for i, line in enumerate(self.lines) if (marker := _find_marker(line)) is not None}
        self.keys = self._repeat_keys()
        self.picked: set[int] = set()
        self.tail_start = len(text)
        self._line_chars = max(line_chars, 1)
        self._excerpt_heading = f"[failure lines in {name}]"
        self._tail_heading = f"[last lines of {name}, earlier output omitted]"
        self._whole_heading = f"[{name}]"

    def _repeat_keys(self) -> dict[int, tuple[str, str]]:
        """Each marker line with the next different non-blank line, so a bare repeat does not hide its details."""
        keys: dict[int, tuple[str, str]] = {}
        nearest, second = "", ""
        for i in range(len(self.lines) - 1, -1, -1):
            line = self.lines[i]
            if i in self.markers:
                keys[i] = (line, second if line == nearest else nearest)
            if line.strip() and line != nearest:
                nearest, second = line, nearest
        return keys

    @property
    def overhead(self) -> int:
        """The most characters this stream's headings and line breaks take up."""
        excerpts = len(self._excerpt_heading) + 1 if self.markers else 0
        return excerpts + len(self._tail_heading) + 2

    def grow_tail(self, extra: int) -> int:
        """Extend the tail by at most *extra* characters, to a line start when one is near; return the growth."""
        before = self.tail_start
        start = max(before - extra, 0)
        if start > 0 and self.text[start - 1] != "\n":
            line_end = self.text.find("\n", start, start + _EXCERPT_LINE_CHARS)
            start = start if line_end == -1 else line_end + 1
        self.tail_start = min(start, before)
        return before - self.tail_start

    def in_tail(self, marker_line: int) -> bool:
        return self.line_starts[marker_line] + self.markers[marker_line][1] >= self.tail_start

    def pick(self, marker_line: int, room: int, shown: set[tuple[str, str]]) -> int:
        """Pick *marker_line* and the lines around it while they fit *room*; return the characters that adds.

        A marker line whose key is already in *shown* is a repeat and is left out, as context too.
        """
        if marker_line not in self.picked and self._is_repeat(marker_line, shown):
            return 0
        after = range(marker_line, min(marker_line + _EXCERPT_LINES_AFTER + 1, len(self.lines)))
        before = range(marker_line - 1, max(marker_line - _EXCERPT_LINES_BEFORE, 0) - 1, -1)
        used = self._pick_run(after, room, shown)
        if marker_line in self.picked:
            used += self._pick_run(before, room - used, shown)
        return used

    def _pick_run(self, run: range, room: int, shown: set[tuple[str, str]]) -> int:
        """Pick the lines of *run* in order until one reaches the tail or no longer fits *room*; return their cost."""
        used = 0
        for i in run:
            if i in self.picked:
                continue
            if self.line_starts[i] >= self.tail_start:
                break
            if self._is_repeat(i, shown):
                continue
            cost = self._cost(i)
            if used + cost > room:
                break
            self.picked.add(i)
            used += cost
            if i in self.markers:
                shown.add(self.keys[i])
        return used

    def _is_repeat(self, i: int, shown: set[tuple[str, str]]) -> bool:
        return i in self.markers and self.keys[i] in shown

    def _cost(self, i: int) -> int:
        """The characters picking line *i* adds."""
        # Each separate block of lines is charged one gap line, and a line that joins two blocks refunds one.
        blocks = 1 - (i - 1 in self.picked) - (i + 1 in self.picked)
        return len(self._clipped(i)) + 1 + blocks * (len(_EXCERPT_GAP) + 1)

    def render(self) -> list[str]:
        parts: list[str] = []
        if self.picked:
            parts.append(self._excerpt_heading)
            previous: int | None = None
            for i in sorted(self.picked):
                if previous is not None and i != previous + 1:
                    parts.append(_EXCERPT_GAP)
                parts.append(self._clipped(i))
                previous = i
        if self.tail_start < len(self.text):
            parts.append(self._whole_heading if self.tail_start == 0 else self._tail_heading)
            parts.append(self.text[self.tail_start :])
        return parts

    def _clipped(self, i: int) -> str:
        line = self.lines[i]
        if len(line) <= self._line_chars:
            return line
        kept = max(self._line_chars - 6, 1)
        at = self.markers[i][1] if i in self.markers else 0
        start = max(min(at - kept // 4, len(line) - kept), 0)
        end = start + kept
        return f"{'...' if start else ''}{line[start:end]}{'...' if end < len(line) else ''}"


def _pick_excerpts(streams: list[_Stream], room: int, most: int) -> int:
    """Pick the marker lines to quote from what the tails leave out, and return the characters they take.

    Each stream's most telling marker goes first. Then the most telling tier, and within one the latest line of
    each stream in turn, so a noisy stream cannot crowd out the other. No excerpt gets more than *most* characters
    until every other had its turn.
    """
    shown: set[tuple[str, str]] = set()
    ranked: list[tuple[bool, int, int, int, int]] = []
    for number, stream in enumerate(streams):
        stream.picked = set()
        ranks: Counter[int] = Counter()
        best_tier = min((tier for i, (tier, _) in stream.markers.items() if not stream.in_tail(i)), default=0)
        for i in reversed(stream.markers):
            if stream.in_tail(i):
                shown.add(stream.keys[i])
                continue
            tier = stream.markers[i][0]
            reserved = tier == best_tier and ranks[tier] == 0
            ranked.append((not reserved, tier, ranks[tier], number, i))
            ranks[tier] += 1
    ranked.sort()
    used = 0
    for cap in (most, room):
        for *_order, number, i in ranked:
            used += streams[number].pick(i, min(cap, room - used), shown)
    return used


def trim_check_output(stdout: str, stderr: str, limit: int, *, label: str) -> str:
    """Fit a failed command's output into *limit* characters: the lines around failure markers, then each stream's end.

    A check can print its failure to stdout and then run on in stderr, so the end alone can miss the reason. Each tail
    first gets a quarter of the room and excerpts the rest, and what one leaves unused goes to the others. Headings
    count toward *limit*. Output that fits is returned whole, without terminal colour codes, and logs nothing.
    """
    limit = max(limit, 0)
    named = (("stdout", strip_ansi(stdout).strip()), ("stderr", strip_ansi(stderr).strip()))
    texts = [(name, text) for name, text in named if text]
    whole = "\n".join(text for _, text in texts)
    if len(whole) <= limit:
        return whole

    most = limit // 6
    line_chars = min(_EXCERPT_LINE_CHARS, most - len(_EXCERPT_GAP) - 2)
    streams = [_Stream(name, text, line_chars) for name, text in texts]
    room = limit - sum(stream.overhead for stream in streams)
    if room < limit // 2:
        # Headings would take most of so small a limit.
        keep = "tail"
        kept = whole[len(whole) - limit :]
    else:
        keep = "excerpts"
        for stream in streams:
            stream.grow_tail(room // 4)
        grown = 1
        while grown:
            # A tail that grows over an excerpt frees its room, so pick again until nothing is left to hand out.
            left = room - sum(len(stream.text) - stream.tail_start for stream in streams)
            left -= _pick_excerpts(streams, left, most)
            grown = 0
            for turns, stream in enumerate(sorted(streams, key=lambda s: s.tail_start)):
                grown += stream.grow_tail((left - grown) // (len(streams) - turns))
        kept = "\n".join(part for stream in streams for part in stream.render())
    log.info(
        "llm.payload.trimmed",
        label=label,
        keep=keep,
        original_chars=len(whole),
        kept_chars=len(kept),
        limit=limit,
    )
    return kept
