"""Enforces the "unconditionally-loaded instruction surface" character budget.

Per issue #1131, the surface is defined as CLAUDE.md + AGENTS.md + every
`.claude/rules/**/*.md` file (none of them path-scoped today, so every file in
that directory tree counts, subfolders included). Each file also has a cap of its
own, so one file cannot absorb the whole allowance. Issues #1338 and #1787 lowered
both to just above the sizes they left behind. On-demand reference material (`docs/*.md`,
`.claude/agent-memory/`) is excluded by construction: relocating narrative and
incident history there is the intended mechanism for staying under budget,
not a loophole for this test to flag. What stays behind is a short rule line
with a `(full entry: docs/X.md, "Title")` pointer, and every such pointer must
resolve to a real heading or entry in that doc.

The architecture entries are one file each under `docs/architecture/` (issue #1883), so
that two pull requests meet there only when they edit the same entry. No checked-in file
lists them: the folder is the index, which is why its names and shape are checked here.

The six distributable guideline templates in `sova/commands/data/guidelines/`
are always loaded too, in every project SOVA installs into (they carry no
`paths:` frontmatter), so they get caps of their own.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import pytest

from sova.utils.files import read_text_or_none

_REPO_ROOT = Path(__file__).resolve().parent.parent
_BUDGET_CHARS = 43_000
_ARCHITECTURE_RULES = _REPO_ROOT / ".claude" / "rules" / "architecture.md"
_ENTRIES_DIR = _REPO_ROOT / "docs" / "architecture"
_GUIDELINES_DIR = _REPO_ROOT / "sova" / "commands" / "data" / "guidelines"

# Per-file caps (issue #1338). A `.claude/rules/**/*.md` file not listed here gets
# _DEFAULT_RULES_CAP, so a new rules file cannot grow unchecked either.
_FILE_CAPS = {
    "CLAUDE.md": 8_000,
    "AGENTS.md": 15_000,
    ".claude/rules/architecture.md": 7_000,
    ".claude/rules/bash-patterns.md": 5_500,
    ".claude/rules/workflow.md": 7_700,
}
_DEFAULT_RULES_CAP = 8_000
_GUIDELINE_FILE_CAP = 3_500
_GUIDELINES_BUDGET_CHARS = 20_000

# Matches an index bullet like "- **Topic name**: rest of the sentence" or
# "- Topic name" in a "grep this file for a topic" list.
_INDEX_BULLET_RE = re.compile(r"^- (?:\*\*(?P<bold>[^*]+)\*\*|(?P<plain>[^\n]+))", re.MULTILINE)

# A pointer left behind by a move: "full entry: docs/X.md" with an optional
# ', "Title"'. Without a title, the pointer names the one entry of a docs/architecture/
# file, and in any other doc the entry its own bullet's bold label names.
_POINTER_RE = re.compile(r'full entry: (?P<doc>docs/[\w./-]+\.md)(?:, "(?P<title>[^"]+)")?')
_BOLD_LABEL_RE = re.compile(r"^\s*- \*\*(?P<label>.+?)\*\*", re.MULTILINE)
_TOP_LEVEL_BOLD_LABEL_RE = re.compile(r"^- \*\*(?P<label>.+?)\*\*", re.MULTILINE)
_DOC_PATH_RE = re.compile(r"docs/[\w./-]+\.md")

_ENTRY_NAME_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+){1,5}\.md")
_ENTRY_NAME_MAX_CHARS = 60
# How the folder is used. It is about the entries, not one of them.
_ENTRIES_NOTE = "README.md"


def _unconditional_surface_files(root: Path = _REPO_ROOT) -> list[Path]:
    # Claude Code loads rules files from subfolders of .claude/rules/ as well, so the walk is recursive.
    rules_dir = root / ".claude" / "rules"
    return [root / "CLAUDE.md", root / "AGENTS.md", *sorted(rules_dir.rglob("*.md"))]


def _rel(path: Path) -> str:
    return path.relative_to(_REPO_ROOT).as_posix()


def _read(path: Path) -> str:
    """The file's text; a missing or undecodable file fails the test rather than reading as empty."""
    text = read_text_or_none(path)
    assert text is not None, f"{path} is missing or not valid UTF-8"
    return text


def test_unconditional_instruction_surface_under_budget() -> None:
    files = _unconditional_surface_files()
    sizes = {_rel(p): len(_read(p)) for p in files}
    total = sum(sizes.values())
    assert total <= _BUDGET_CHARS, (
        f"Always-loaded instruction surface is {total} chars (budget: {_BUDGET_CHARS}): {sizes}. "
        "Relocate narrative/cookbook-style content into docs/ (see docs/architecture/README.md "
        "for the established pattern: a short rule line with a `(full entry: docs/X.md)` pointer "
        "stays in the always-loaded file, the full entry moves to the on-demand doc) instead of "
        "growing these files further."
    )


def test_each_surface_file_is_under_its_own_cap() -> None:
    over = {}
    for path in _unconditional_surface_files():
        rel = _rel(path)
        cap = _FILE_CAPS.get(rel, _DEFAULT_RULES_CAP)
        size = len(_read(path))
        if size > cap:
            over[rel] = (size, cap)
    assert not over, (
        f"Always-loaded files over their cap, as {{file: (size, cap)}}: {over}. Move incident history "
        "and narrative to a docs/*.md file and leave a pointer line behind."
    )


def test_every_capped_file_exists() -> None:
    """A renamed or deleted file must not silently drop out of its cap."""
    missing = [rel for rel in _FILE_CAPS if not (_REPO_ROOT / rel).is_file()]
    assert not missing, f"_FILE_CAPS names files that no longer exist: {missing}"


def test_surface_includes_rules_files_in_subfolders(tmp_path: Path) -> None:
    """Claude Code loads `.claude/rules/**/*.md`, so a nested file must count toward the budget and its cap."""
    nested = tmp_path / ".claude" / "rules" / "dashboard" / "design.md"
    nested.parent.mkdir(parents=True)
    nested.write_text("# nested rule\n", encoding="utf-8")
    flat = tmp_path / ".claude" / "rules" / "flat.md"
    flat.write_text("# flat rule\n", encoding="utf-8")

    surface = _unconditional_surface_files(tmp_path)

    assert nested in surface
    assert flat in surface


def test_distributable_guideline_templates_under_budget() -> None:
    templates = sorted(_GUIDELINES_DIR.glob("*.md"))
    assert templates, f"no guideline templates found in {_GUIDELINES_DIR}"
    sizes = {p.name: len(_read(p)) for p in templates}
    over = {name: size for name, size in sizes.items() if size > _GUIDELINE_FILE_CAP}
    assert not over, f"Guideline templates over {_GUIDELINE_FILE_CAP} chars each: {over}"
    total = sum(sizes.values())
    assert total <= _GUIDELINES_BUDGET_CHARS, (
        f"Guideline templates total {total} chars (budget: {_GUIDELINES_BUDGET_CHARS}): {sizes}. "
        "These are written into every target project's .claude/rules/ and always loaded there."
    )


def _index_topics(text: str) -> list[str]:
    topics = []
    for match in _INDEX_BULLET_RE.finditer(text):
        label = match.group("bold") or match.group("plain")
        topics.append(label.strip().rstrip(":"))
    return topics


def _entry_files(folder: Path) -> list[Path]:
    return [path for path in sorted(folder.rglob("*")) if path.is_file() and path != folder / _ENTRIES_NOTE]


def _entry_title(text: str) -> str | None:
    """The title on an entry's first line: its bold label, or the heading of an entry that is a whole section."""
    first = text.split("\n", 1)[0]
    label = _TOP_LEVEL_BOLD_LABEL_RE.match(first)
    if label:
        return label.group("label")
    return first.removeprefix("## ") if first.startswith("## ") else None


def _entry_problems(folder: Path) -> list[str]:
    """What keeps a file of *folder* from being one entry that a listing of the folder can find."""
    problems = []
    for path in _entry_files(folder):
        name = path.relative_to(folder).as_posix()
        if not _ENTRY_NAME_RE.fullmatch(name) or len(name) > _ENTRY_NAME_MAX_CHARS:
            problems.append(
                f"{name}: not two to six lower-case words joined by hyphens, {_ENTRY_NAME_MAX_CHARS} at most"
            )
            continue
        text = _read(path)
        title = _entry_title(text)
        if title is None:
            problems.append(f"{name}: the first line is not the entry's `- **Title**`")
        elif text.startswith("- ") and len(_TOP_LEVEL_BOLD_LABEL_RE.findall(text)) > 1:
            problems.append(f"{name}: holds more than one entry")
    return problems


def test_each_architecture_entry_is_a_file_of_its_own() -> None:
    assert _entry_files(_ENTRIES_DIR), f"no entries found in {_ENTRIES_DIR}"
    assert not _entry_problems(_ENTRIES_DIR)


@pytest.mark.parametrize(
    ("name", "text", "problem"),
    [
        pytest.param("widget-cache.md", "- **Widgets are cached**: why.\n\n  - a detail\n", None, id="new-entry"),
        pytest.param("widget-layout.md", "## Widget layout\n\n- **One**: a\n- **Two**: b\n", None, id="whole-section"),
        pytest.param("widgets.md", "- **Widgets**: why.\n", "not two to six", id="one-word"),
        pytest.param("Widget-Cache.md", "- **Widgets**: why.\n", "not two to six", id="upper-case"),
        pytest.param("caches/widget-cache.md", "- **Widgets**: why.\n", "not two to six", id="in-a-subfolder"),
        pytest.param(f"widget-{'x' * 51}.md", "- **Widgets**: why.\n", "not two to six", id="61-characters"),
        pytest.param("widget-cache.md", "Widgets are cached.\n", "first line", id="no-title"),
        pytest.param("widget-cache.md", "- **One**: a\n- **Two**: b\n", "more than one entry", id="two-entries"),
    ],
)
def test_adding_an_entry_needs_only_its_own_file(tmp_path: Path, name: str, text: str, problem: str | None) -> None:
    folder = tmp_path / "architecture"
    shutil.copytree(_ENTRIES_DIR, folder)
    (folder / name).parent.mkdir(exist_ok=True)
    (folder / name).write_text(text, encoding="utf-8")

    found = _entry_problems(folder)

    if problem is None:
        assert not found
    else:
        assert len(found) == 1
        assert found[0].startswith(f"{name}: ")
        assert problem in found[0]


def test_no_two_entries_share_a_title() -> None:
    """A title is what other documents and issues cite, so a search for it must end at one file."""
    by_title: dict[str | None, list[str]] = {}
    for path in _entry_files(_ENTRIES_DIR):
        by_title.setdefault(_entry_title(_read(path)), []).append(path.name)
    assert not {title: names for title, names in by_title.items() if len(names) > 1}


def test_supporting_module_topics_resolve_to_entries() -> None:
    """architecture.md lists titles to look up in the folder, and a listed topic with no entry leads nowhere."""
    architecture_text = _read(_ARCHITECTURE_RULES)
    marker = "Each topic below is the title of one file there:"
    assert marker in architecture_text, "architecture.md lost its Supporting Modules index"
    topics = _index_topics(architecture_text.split(marker, 1)[1].split("\n## ", 1)[0])
    assert topics, "the Supporting Modules index has no topics"

    titles = [_entry_title(_read(path)) or "" for path in _entry_files(_ENTRIES_DIR)]
    missing = [topic for topic in topics if not any(title.startswith(topic) for title in titles)]
    assert not missing, f"Supporting Modules topics with no entry in {_rel(_ENTRIES_DIR)}: {missing}"


def _resolves(doc_text: str, title: str) -> bool:
    """True when the title is a heading's text (optionally followed by a parenthetical) or an entry's bold label."""
    for line in doc_text.splitlines():
        heading = re.match(r"^#{1,6} (.+)$", line)
        if heading:
            text = heading.group(1).strip()
            if text == title or text.startswith(f"{title} ("):
                return True
        if line.lstrip().startswith(f"- **{title}**"):
            return True
    return False


def _check_pointers(root: Path) -> tuple[int, list[str]]:
    """How many pointers the always-loaded files of *root* hold, and those that lead to no entry."""
    pointers = 0
    broken: list[str] = []
    for path in _unconditional_surface_files(root):
        rel = path.relative_to(root).as_posix()
        for line in _read(path).splitlines():
            for match in _POINTER_RE.finditer(line):
                pointers += 1
                doc = root / match.group("doc")
                title = match.group("title")
                if not doc.is_file():
                    broken.append(f"{rel}: {match.group('doc')} does not exist")
                    continue
                if title is None:
                    if doc.parent == root / "docs" / "architecture":
                        continue
                    label = _BOLD_LABEL_RE.match(line)
                    if label is None:
                        broken.append(f"{rel}: untitled pointer outside a bold-labelled bullet: {line[:80]}")
                        continue
                    title = label.group("label")
                if not _resolves(_read(doc), title):
                    broken.append(f"{rel}: {title!r} is not a heading or entry in {match.group('doc')}")
    return pointers, broken


def test_every_surface_pointer_resolves_to_a_doc_entry() -> None:
    """Each "(full entry: docs/X.md[, "Title"])" pointer names a real heading or entry.

    Issue #1338 moved about 50,000 characters out of the always-loaded files,
    leaving one pointer per moved block. A pointer that no longer resolves
    (the entry renamed, the doc moved) sends an agent looking for a rule's
    detail to nothing, with no other signal that the text was lost.
    """
    pointers, broken = _check_pointers(_REPO_ROOT)
    assert pointers, "no pointers found: _POINTER_RE no longer matches the surface files' pointer format"
    assert not broken, "Unresolvable pointers:\n" + "\n".join(broken)


@pytest.mark.parametrize(
    ("pointer", "broken"),
    [
        pytest.param("docs/architecture/widget-cache.md", None, id="entry-file"),
        pytest.param("docs/architecture/widget-gone.md", "does not exist", id="missing-entry-file"),
        pytest.param('docs/architecture/widget-cache.md, "Gadgets"', "'Gadgets' is not", id="wrong-title"),
        pytest.param('docs/guide.md, "Widgets"', None, id="titled-heading"),
        pytest.param("docs/guide.md", "'Rule' is not", id="label-with-no-heading"),
    ],
)
def test_a_pointer_to_a_missing_entry_is_reported(tmp_path: Path, pointer: str, broken: str | None) -> None:
    for rel, text in {
        "CLAUDE.md": f"- **Rule**: short (full entry: {pointer}).\n",
        "AGENTS.md": "",
        "docs/guide.md": "## Widgets\n",
        "docs/architecture/widget-cache.md": "- **Widgets are cached**: why.\n",
    }.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text, encoding="utf-8")

    pointers, found = _check_pointers(tmp_path)

    assert pointers == 1
    assert [broken in line for line in found] == ([] if broken is None else [True])


def test_every_doc_path_named_in_the_surface_exists() -> None:
    missing = sorted(
        {
            f"{_rel(path)}: {doc}"
            for path in _unconditional_surface_files()
            for doc in _DOC_PATH_RE.findall(_read(path))
            if not (_REPO_ROOT / doc).is_file()
        }
    )
    assert not missing, f"Always-loaded files name docs that do not exist: {missing}"
