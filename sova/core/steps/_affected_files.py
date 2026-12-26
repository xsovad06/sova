"""Research's Affected Files entries that the spec does not already name, quoted for the develop prompt.

Allowed imports: sova.config.models (types only), sova.core.issue_tier, sova.core.spec_utils, sova.llm.guard,
sova.utils.
"""

from __future__ import annotations

import re
from itertools import pairwise
from typing import TYPE_CHECKING, NamedTuple

from sova.core.issue_tier import RESEARCH_SECTION_RE
from sova.core.spec_utils import _normalize_spec_path
from sova.llm.guard import guard_hit
from sova.utils.logging import get_logger
from sova.utils.markdown import extract_section, mask_fenced_blocks
from sova.utils.prompt_quoting import TRACKER_TEXT_NOTE, quote_block

if TYPE_CHECKING:
    from sova.config.models import SecurityConfig

log = get_logger(component="step.affected_files")

_SUBSECTION_RE = re.compile(r"^###[ \t]+Affected Files[ \t\r]*$", re.MULTILINE)
_SUBSECTION_END_RE = re.compile(r"^#{1,3}[ \t]", re.MULTILINE)
_LIST_ITEM_RE = re.compile(r"([ \t]*)(?:[-*+]|\d+[.)])[ \t]+")
# A line that opens a block of its own, so it cannot lazily continue the item above it.
_BLOCK_START_RE = re.compile(r" {0,3}(?:#{1,6}(?:[ \t]|$)|[>|<]|```|~~~|(?:(?:[-*_][ \t]*){3,}$))")
# Where a nested item or a lazy continuation line (indented one space at most) starts: each lists its paths by itself.
_ENTRY_PART_RE = re.compile(r"\n(?=[ \t]+(?:[-*+]|\d+[.)])[ \t]| ?\S)")
_WORD_RE = re.compile(r"`([^`\n]+)`|[^\s`]+")
# Tells a file from a symbol such as ``ctx.task`` or from prose such as ``and/or``.
_FILE_NAME_RE = re.compile(
    r"(?:\.(?:py|pyi|md|js|mjs|ts|tsx|jsx|html|css|sh|toml|ya?ml|json|txt|ini|cfg|conf|lock|sql|xml|plist|service"
    r"|j2|mako|go|mod|sum|rs|java|kt|rb|c|h|cpp)"
    r"|(?:^|/)(?:Makefile|Dockerfile|Containerfile|Procfile|Gemfile|Rakefile|LICENSE|NOTICE|CODEOWNERS|\.\w+ignore))$"
)
# What joins the next name of a list to the one before it, past any bold markers.
_SEPARATOR_RE = re.compile(r"(?:[,;&+]|\b(?:and|or))[\s*_]*\Z")
_GLOB_RE = re.compile(r"[*{\[]")
# ``run()`` or ``resp.json()``, never ``a.py::run()``, which names a file.
_CALL_RE = re.compile(r"[\w.]+\(\)[,;.]*")
# Code spans and parentheses can hold a colon that does not open the entry's description.
_ASIDE_RE = re.compile(r"`[^`\n]*`|\((?:`[^`\n]*`|[^()`])*\)")
# The bold in ``**`a.py`:** text`` closes after the colon.
_COLON_RE = re.compile(r":(?=\*{0,2}(?:[\s`]|$))")

FILES_HEADING = "## Other Files From Research"
_QUOTE_TAG = "research_affected_files"
_WITHHELD_ENTRY = (
    "- [withheld: this entry's text matched a prompt-injection pattern; a person can read it in the issue]"
)
_DESCRIPTION = f"The research found these files and the spec above does not list them.\n\n{TRACKER_TEXT_NOTE}"


def _list_items(subsection: str) -> list[str]:
    """Split *subsection* into its list items, each with its indented and lazy continuation lines."""
    items: list[list[str]] = []
    base: int | None = None
    current: list[str] | None = None
    in_paragraph = False
    for line, masked in zip(subsection.split("\n"), mask_fenced_blocks(subsection).split("\n"), strict=True):
        line = line.rstrip()
        lazy = in_paragraph and _BLOCK_START_RE.match(line) is None
        in_paragraph = bool(masked.strip()) and _BLOCK_START_RE.match(line) is None
        indent = len(line) - len(line.lstrip())
        marker = _LIST_ITEM_RE.match(masked)
        if marker and (base is None or len(marker.group(1)) <= base):
            base = len(marker.group(1))
            current = [line]
            items.append(current)
        elif current is not None and (not line or indent > (base or 0) or (lazy and masked.strip())):
            current.append(line)
        else:
            current = None
    return ["\n".join(item).rstrip() for item in items]


def _mask_asides(entry: str) -> str:
    """Overwrite each code span with backticks and each parenthesis with spaces, keeping the offsets."""
    return _ASIDE_RE.sub(lambda aside: (" " if aside.group()[0] == "(" else "`") * len(aside.group()), entry)


def _as_path(word: str) -> str | None:
    """Normalize *word*, also accepting ``a.py:47,103`` and globs, which the spec path rule rejects."""
    path = _normalize_spec_path(word)
    bare = word.split(":", 1)[0]
    if path is not None or not ("/" in bare or _FILE_NAME_RE.search(bare)):
        return path
    return _normalize_spec_path(bare) or (bare if _GLOB_RE.search(bare) else None)


class _Word(NamedTuple):
    start: int
    path: str
    is_file: bool  # False when it may as well be a symbol (`run`) or prose (and/or)
    is_call: bool
    in_parens: bool
    quoted: bool


def _path_words(entry: str, masked: str) -> list[_Word]:
    """Return the path-shaped words of *entry*: any in backticks, elsewhere only with a slash or a file name."""
    words: list[_Word] = []
    for match in _WORD_RE.finditer(entry):
        code: str | None = match.group(1)
        for word in (code or match.group()).split():
            path = _as_path(word)
            if path is None:
                continue
            is_name, has_slash = _FILE_NAME_RE.search(path) is not None, "/" in path
            if code or is_name or (has_slash and path.lower() != "n/a"):
                is_call = _CALL_RE.fullmatch(word) is not None
                is_file = not is_call and (is_name or (has_slash and code is not None))
                in_parens = masked[match.start()] == " "
                words.append(_Word(match.start(), path, is_file, is_call, in_parens, code is not None))
    return words


def _follows_separator(word: _Word, masked: str) -> bool:
    return _SEPARATOR_RE.search(masked, 0, word.start) is not None


def _listed_words(item: str) -> list[_Word]:
    """Return the paths one list item lists before its description, which opens at the first ``: `` after a path.

    Every file in the item counts when nothing tells where the list ends, since repeating a file is safer than
    hiding one: no such colon (``- `a.py` - like `b.py```), a label before the first path (``Tests: `a.py`,
    `b.py```) or a symbol in its place (``Callers of `run`: `a.py```). A word that may not be a file counts
    only when a list separator joins it to a counted one, so ``- `a.py` `Step```  lists no symbol.
    """
    masked = _mask_asides(item)
    words = _path_words(item, masked)
    # A call is never a path, so it counts only in an item that names nothing else.
    words = [word for word in words if not word.is_call] or words
    # Slashed prose before the path (``New/changed `a.py```) is not the path, unless a list joins the two.
    while any(word.is_file for word in words[1:]) and not (
        words[0].is_file or words[0].quoted or _follows_separator(words[1], masked)
    ):
        words = words[1:]
    if not words:
        return []
    first = words[0]
    colon = _COLON_RE.search(masked)
    if colon is not None and colon.start() > first.start and first.is_file:
        words = [word for word in words if word.start < colon.start()]
    listed = [first]
    for previous, word in pairwise(words):
        joined = previous is listed[-1] and not word.in_parens and _follows_separator(word, masked)
        if word.is_file or joined:
            listed.append(word)
    return listed


def _entry_paths(entry: str) -> list[str]:
    """Return the paths *entry*, its nested items and its unindented lines list, not those only a description names.

    Below a part that lists a path, only files count: a nested symbol (``- `run`: moved``) describes that path.
    """
    paths: list[str] = []
    for item in _ENTRY_PART_RE.split(entry):
        paths += [word.path for word in _listed_words(item) if word.is_file or not paths]
    return paths


def _is_mentioned(path: str, text: str) -> bool:
    """True when *text* names *path* as a whole path, not as part of a longer one."""
    pattern = rf"(?<![\w@+/.-])(?:\./)?{re.escape(path)}(?![\w@+-]|/|\.\w)"
    return re.search(pattern, text) is not None


def unmentioned_entries(body: str, spec_text: str) -> list[str]:
    """Return the Research ``### Affected Files`` entries of *body* naming a path *spec_text* does not.

    The last ``## Research`` section counts, as in ``research_tier()``: a re-research appends a newer one.
    Only identical entries are merged: two that describe one path differently are both kept, so neither
    description is lost.
    """
    headings = list(RESEARCH_SECTION_RE.finditer(mask_fenced_blocks(body)))
    research = extract_section(body[headings[-1].start() :], "Research") if headings else ""
    masked = mask_fenced_blocks(research)
    heading = _SUBSECTION_RE.search(masked)
    if heading is None:
        return []
    end = _SUBSECTION_END_RE.search(masked, heading.end())
    entries: list[str] = []
    for entry in _list_items(research[heading.end() : end.start() if end else len(research)]):
        if entry not in entries and not all(_is_mentioned(path, spec_text) for path in _entry_paths(entry)):
            entries.append(entry)
    return entries


def withhold_flagged(entries: list[str], security: SecurityConfig) -> list[str]:
    """Replace each entry that alone trips the prompt guard with a placeholder.

    The guard rejects the whole develop prompt, so one flagged entry of this optional list would otherwise fail
    the step on every retry. Each entry is scanned as it is sent, quoted.
    """
    screened: list[str] = []
    for entry in entries:
        hit = guard_hit(quote_block(_QUOTE_TAG, entry), security=security)
        if hit is not None:
            log.warning("step.develop.affected_file_withheld", risk=hit.risk_score, flags=hit.flags)
        screened.append(entry if hit is None else _WITHHELD_ENTRY)
    return screened


def fit_files_block(entries: list[str], budget: int) -> str:
    """Render *entries* within *budget* characters, dropping whole entries from the end; "" when none fits."""
    for kept in range(len(entries), 0, -1):
        block = quote_block(_QUOTE_TAG, "\n".join(entries[:kept]))
        text = f"{FILES_HEADING}\n{_DESCRIPTION}\n\n{block}"
        omitted = len(entries) - kept
        if omitted:
            text += f"\n({omitted} more omitted for length)"
        if len(text) <= budget:
            if omitted:
                log.info("step.develop.affected_files_trimmed", kept=kept, omitted=omitted)
            return text
    if entries:
        log.info("step.develop.affected_files_trimmed", kept=0, omitted=len(entries))
    return ""
