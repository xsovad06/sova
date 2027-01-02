"""Markdown utilities: section extraction and structural helpers."""

from __future__ import annotations

import re

_FENCE_OPEN_RE = re.compile(r"^(`{3,}|~{3,})")


def mask_fenced_blocks(text: str) -> str:
    """Replace fenced code block contents with spaces, keeping every character position.

    The result always has the length of *text*, so a caller may use an offset found in it to slice the original.

    Follows GFM: backtick and tilde fences, closed by the same character at least as long as the opener.
    """
    lines = text.split("\n")
    flags, _ = _scan_fences(lines)
    return "\n".join(" " * len(line) if fenced else line for line, fenced in zip(lines, flags, strict=True))


def _scan_fences(lines: list[str]) -> tuple[list[bool], str]:
    """Flag each line that belongs to a fenced block (fence lines included), per GFM rules.

    Also returns the opener of a fence still open after the last line, leading indentation
    included, or ``""`` when every fence is closed, so :func:`close_unterminated_fence` can
    terminate it inside the same container (a list item) the fence was opened in.
    """
    flags: list[bool] = []
    opener = ""
    for line in lines:
        if not opener:
            body = line.lstrip()
            match = _FENCE_OPEN_RE.match(body)
            if match:
                opener = line[: len(line) - len(body)] + match.group(1)
            flags.append(bool(match))
            continue
        stripped = line.strip()
        fence = opener.lstrip()
        if stripped and set(stripped) == {fence[0]} and len(stripped) >= len(fence):
            opener = ""
        flags.append(True)
    return flags, opener


def fenced_line_flags(lines: list[str]) -> list[bool]:
    """Flag each of *lines* that belongs to a fenced code block (fence lines included), per GFM rules."""
    return _scan_fences(lines)[0]


def close_unterminated_fence(text: str) -> str:
    """Append a closing fence when *text* ends inside a fenced code block.

    Anything appended after an open fence renders as code, and every helper here masks it. The closing fence keeps the
    opener's indentation: at column 0 it would end a list item, and the fence in it, and so open a new block that
    swallows what follows.
    """
    _, opener = _scan_fences(text.split("\n"))
    if not opener:
        return text
    return text.rstrip("\n") + "\n" + opener


# Kept for callers that imported the pre-rename private name.
_strip_fenced_blocks = mask_fenced_blocks


def section_span(text: str, heading: str, *, ignore_case: bool = False) -> tuple[int, int] | None:
    """Return the ``[start, end)`` offsets of a ``## heading`` section's body in *text*, or ``None``.

    The body runs from the end of the heading line to the next ``## `` heading or EOF, with
    its surrounding whitespace included, so a caller can splice a new body in and leave every
    other byte of *text* as it was. Boundaries follow :func:`extract_section`.
    """
    # Build a "mask" with code fences blanked out for boundary detection
    masked = mask_fenced_blocks(text)

    pattern = rf"^##[ \t]+{re.escape(heading)}[ \t\r]*$"
    flags = re.MULTILINE | (re.IGNORECASE if ignore_case else 0)
    match = re.search(pattern, masked, flags)
    if not match:
        return None
    start = match.end()
    next_heading = re.search(r"^##[ \t]", masked[start:], re.MULTILINE)
    # Positions found in the masked text index the original text directly
    return start, start + next_heading.start() if next_heading else len(text)


def extract_section(text: str, heading: str, *, ignore_case: bool = False) -> str:
    """Extract the content of a markdown section (between ## heading and next ## or EOF).

    ``## `` lines inside fenced code blocks are no boundary. The separator is ``[ \\t]+``, not ``\\s+``, which also
    matches a newline and would let a bare ``##`` line borrow the next line as its heading.
    """
    span = section_span(text, heading, ignore_case=ignore_case)
    if span is None:
        return ""
    return text[span[0] : span[1]].strip()


def replace_section_body(text: str, span: tuple[int, int], content: str) -> str:
    """Replace the section body at *span* of *text* with *content*, leaving its heading line as spelled."""
    start, end = span
    replaced = f"{text[:start].rstrip()}\n\n{content.strip()}\n"
    if end < len(text):
        # Preserve the blank line that separated this section from the next
        # heading, rather than splicing the new content directly against it.
        replaced += "\n"
    return (replaced + text[end:].lstrip("\n")).strip() + "\n"


def upsert_section(text: str, heading: str, content: str) -> str:
    """Replace the body of a ``## heading`` section with *content*, or append the section when there is none.

    Boundaries come from :func:`section_span`, so the helpers agree on what counts as the same heading.
    """
    span = section_span(text, heading)
    if span is None:
        sep = "\n\n" if text.strip() else ""
        return f"{text.rstrip()}{sep}## {heading}\n\n{content.strip()}\n".strip() + "\n"
    return replace_section_body(text, span, content)


def _strip_glued_closing_fence(line: str, width: int) -> str:
    """Drop a closing fence run glued to the end of *line*, leaving an inline code span's delimiters alone.

    The run must be at least *width* backticks, the opening fence's length. An even number of such runs means the line
    ends in a closed inline span, not a fence. An odd number of backtick runs before the last one leaves a span open,
    whose own closing delimiter is part of that run: ``use `x````` under a three-backtick opener is ``use `x`` plus a
    fence, so only the fence is dropped.
    """
    runs = re.findall(rf"`{{{width},}}", line)
    if len(runs) % 2 == 0 or not line.endswith("`" * width):
        return line
    body = line.rstrip("`")
    trailing = len(line) - len(body)
    body_runs = re.findall(r"`+", body)
    if len(body_runs) % 2 == 1 and trailing - len(body_runs[-1]) >= width:
        return body + body_runs[-1]
    return body


# A language tag in front of the content of a one-line fence: glued to a bracket (json{"a": 1}) or, for
# the JSON family, separated from it by blanks. Any other word before a space stays content, so a one-line
# fenced sentence such as "see [docs]" keeps its first word.
_ONE_LINE_INFO_STRING_RE = re.compile(r"[A-Za-z][\w+-]*(?=[\[{])|(?i:jsonc?|json5)[ \t]+(?=[\[{])")


def strip_code_fences(text: str) -> str:
    """Strip leading/trailing markdown code fences if present.

    A last line of only backticks (three or more) closes the wrapper whatever width the opener had: LLMs mismatch fence
    lengths, and a stray closing line would reach the output. The width counts only for a fence glued to the end of a
    content line (a four-backtick wrapper loses all four).
    """
    stripped = text.strip()
    opening = re.match(r"`{3,}", stripped)
    if opening is None:
        return stripped
    width = len(opening.group())
    if "\n" not in stripped:
        # Opening and closing fence on the same line (e.g. "```foo```"):
        # the line-based split below would discard the content entirely.
        body = _strip_glued_closing_fence(stripped[width:], width).strip()
        return _ONE_LINE_INFO_STRING_RE.sub("", body, count=1) if _ONE_LINE_INFO_STRING_RE.match(body) else body
    lines = stripped.split("\n")[1:]
    if lines and re.fullmatch(r"[ \t]*`{3,}[ \t]*", lines[-1]):
        lines = lines[:-1]
    elif lines:
        # Closing fence glued to the last content line (e.g. '{"a": 1}```').
        lines[-1] = _strip_glued_closing_fence(lines[-1], width)
    return "\n".join(lines).strip()


def _is_atx_heading(line: str) -> bool:
    """Return True if *line* is a valid ATX heading (requires space after ``#``)."""
    if not line.startswith("#"):
        return False
    hashes = line.lstrip("#")
    # Bare "#" with nothing after is a valid (empty) heading
    if not hashes:
        return True
    # ATX spec: one or more '#' followed by a space
    return hashes[0] == " "


def strip_preamble(text: str) -> str:
    """Strip LLM reasoning ("Now I have all the context needed...") before the first markdown heading.

    Returns the original text when no heading is found outside a fenced code block.
    """
    lines = text.split("\n")
    in_fence = False
    first_heading_idx = None

    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if not in_fence and _is_atx_heading(line):
            first_heading_idx = i
            break

    if first_heading_idx is None or first_heading_idx == 0:
        return text

    return "\n".join(lines[first_heading_idx:])
