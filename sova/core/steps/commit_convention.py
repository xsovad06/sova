"""Shared validation of a ``type(scope): subject`` line against a project's ``commit.types``/``commit.scopes``.

For ``CommitStep`` (commit subject) and ``CreatePRStep`` (PR title) (docs/architecture/commit-convention-config.md).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from fnmatch import fnmatchcase
from pathlib import Path

from sova.utils.files import read_text_or_none
from sova.utils.logging import get_logger

log = get_logger(component="step.commit_convention")

MAX_LINE_LENGTH = 72

# "ci" is scopeless (invariants/commit-format.sh: "ci: is allowed without
# scope, repo-wide infrastructure"); every other type requires one.
_SCOPELESS_TYPE = "ci"
# Public name for callers that describe the scope-optional type (an error hint), without reaching for a private.
SCOPELESS_TYPE = _SCOPELESS_TYPE

_LINE_RE = re.compile(r"^(?P<type>[a-z][a-z0-9]*)(?:\((?P<scope>[^)]+)\))?:\s*(?P<subject>\S.*)$")


def commit_line_problem(
    line: str,
    *,
    types: list[str] | frozenset[str],
    scopes: list[str] | frozenset[str],
    require_scope: bool = True,
) -> str | None:
    """Name what is wrong with *line* as a ``type(scope): subject`` line, or None when it is valid.

    The text names the failing part, so a caller can report it; :func:`is_valid_commit_line` is the boolean form. With
    *require_scope* False a missing scope is accepted on every type, as on ``"ci"``; one that is present must still be
    configured. An empty *scopes* allows any scope.
    """
    candidate = line.strip()
    if not candidate:
        return "the line is empty"
    if len(candidate) > MAX_LINE_LENGTH:
        return f"the line is {len(candidate)} characters, over the {MAX_LINE_LENGTH} character limit"

    match = _LINE_RE.match(candidate)
    if not match:
        return "the line is not in 'type(scope): subject' form (lowercase type, then a subject)"

    commit_type = match.group("type")
    scope = match.group("scope")
    subject = match.group("subject")

    if commit_type not in types:
        return f"unknown type '{commit_type}'"

    if scopes:
        if commit_type == _SCOPELESS_TYPE or not require_scope:
            # Scope-optional, not scope-forbidden: invariants/commit-format.sh accepts both "ci: subject" and
            # "ci(scope): subject".
            if scope is not None and scope not in scopes:
                return f"unknown scope '{scope}'"
        elif not scope:
            return "missing scope"
        elif scope not in scopes:
            return f"unknown scope '{scope}'"
    # An empty *scopes* is no restriction: any scope, or none, is accepted.

    # An all-caps opening word (e.g. "LLM provider abstraction") is an
    # acronym lowercase_first_letter() deliberately leaves alone; reject
    # only a subject starting with an isolated capitalized word.
    if subject[0].isupper() and not (len(subject) > 1 and subject[1].isupper()):
        return "the subject starts with a capitalized word (use lowercase)"
    return None


def is_valid_commit_line(line: str, *, types: list[str] | frozenset[str], scopes: list[str] | frozenset[str]) -> bool:
    """Return True if *line* is a valid ``type(scope): subject`` line (see :func:`commit_line_problem`)."""
    return commit_line_problem(line, types=types, scopes=scopes) is None


# A Jira PR title carries its ticket key in front of the conventional line ("[PROJ-123] type(scope): subject").
# The key charset matches the project keys setup_service accepts ("MY_PROJ-12" is valid).
_JIRA_PREFIX_RE = re.compile(r"^\[[A-Z][A-Z0-9_]*-\d+\]\s+")


def build_merge_subject(
    title: str,
    pr_number: int,
    *,
    types: list[str] | frozenset[str],
    scopes: list[str] | frozenset[str],
    conventional: bool = True,
    jira: bool = False,
) -> str:
    """Validate a PR *title* and return the squash-merge subject ``"<title> (#<pr_number>)"``.

    :func:`commit_line_problem`'s rules apply to the title alone: the suffix does not count toward the 72 characters (a
    Jira ticket key does, as in ``create_pr``) and is not appended twice. With *jira* a leading ticket key is kept but
    not validated, and the scope is optional; for any other project a bracketed prefix is a malformed title. With
    *conventional* False (``commit.pr_title_format = "freeform"``) the convention is not checked. Raises ``ValueError``
    naming the failing part; an empty title or one of several lines fails whatever *conventional* is.
    """
    cleaned = title.strip()
    if "\n" in cleaned or "\r" in cleaned:
        raise ValueError("the title spans several lines")
    suffix = f" (#{pr_number})"
    # Tolerate a hand-typed suffix ("(#42)" with no space, or extra spaces) so it is neither counted toward the
    # limit nor appended a second time.
    cleaned = re.sub(rf"\s*\(#{pr_number}\)$", "", cleaned)
    if not cleaned:
        raise ValueError("the title is empty")
    if not conventional:
        return f"{cleaned}{suffix}"
    key = _JIRA_PREFIX_RE.match(cleaned) if jira else None
    line = cleaned[key.end() :] if key else cleaned
    if key and len(cleaned) > MAX_LINE_LENGTH:
        # create_pr budgets a Jira title with its ticket key, so the limit counts the key too.
        raise ValueError(f"the line is {len(cleaned)} characters, over the {MAX_LINE_LENGTH} character limit")
    problem = commit_line_problem(line, types=types, scopes=scopes, require_scope=not key)
    if problem:
        raise ValueError(problem)
    return f"{cleaned}{suffix}"


def resolve_default_scope(scopes: list[str] | frozenset[str] | tuple[str, ...], *, preferred: str = "core") -> str:
    """Pick a safe fallback scope from *scopes* for a deterministic builder.

    *preferred* only when it is configured, else the first configured one: a project whose list omits "core" rejects it.
    "" for an empty *scopes*, which :func:`format_type_scope` renders as no scope at all.
    """
    if not scopes:
        return ""
    if preferred in scopes:
        return preferred
    return next(iter(scopes))


def resolve_default_type(types: list[str] | frozenset[str] | tuple[str, ...], *, preferred: str = "feat") -> str:
    """Pick a safe fallback commit type from *types* for a deterministic builder.

    *preferred* only when it is configured, else the first configured type other than "ci", which takes no scope and
    would drop the caller's. A list with only "ci" gives "ci", an empty one *preferred*.
    """
    if not types:
        return preferred
    if preferred in types:
        return preferred
    for candidate in types:
        if candidate != _SCOPELESS_TYPE:
            return candidate
    return next(iter(types))


def format_type_scope(commit_type: str, scope: str) -> str:
    """Return ``"type(scope)"``, or bare ``"type"`` when *commit_type* is scopeless or *scope* is empty.

    Every builder of such a line asks here instead of appending ``(scope)`` itself, which would give "ci" one.
    """
    if commit_type == _SCOPELESS_TYPE or not scope:
        return commit_type
    return f"{commit_type}({scope})"


def match_type_prefix(subject: str, types: list[str] | frozenset[str] | tuple[str, ...]) -> re.Match[str] | None:
    """Match a configured ``type:``/``type(scope):`` prefix at the start of *subject*.

    Built from the configured *types*, longest first so none shadows another: with a fixed list, a project's own prefix
    would go unrecognized and get a second one in front.
    """
    if not types:
        return None
    alternation = "|".join(re.escape(t) for t in sorted(types, key=len, reverse=True))
    pattern = re.compile(rf"^(?P<type>{alternation})(?:\([^)]*\))?:\s*")
    return pattern.match(subject)


def strip_type_prefix(subject: str, types: list[str] | frozenset[str] | tuple[str, ...]) -> str:
    """Remove one leading configured ``type:``/``type(scope):`` prefix from *subject*."""
    match = match_type_prefix(subject, types)
    return subject[match.end() :] if match else subject


def _path_segments(path: str) -> list[str]:
    return [p for p in path.strip().split("/") if p]


def _match_scope_segment(path: str, scopes: list[str] | frozenset[str] | tuple[str, ...]) -> str | None:
    """Return the configured scope *path* belongs to, or None when it names none.

    Every directory before the filename is checked. The filename itself counts only right below a single directory
    (``app/billing.py``): deeper down it is incidental, and ``sova/utils/db.py`` would match scope "db", which names
    ``sova/db/``.
    """
    parts = _path_segments(path)
    if not parts:
        return None
    for segment in parts[:-1]:
        if segment in scopes:
            return segment
    if len(parts) > 2:
        return None
    last = parts[-1]
    stem = last.rsplit(".", 1)[0]
    if stem in scopes:
        return stem
    if last in scopes:
        return last
    return None


def infer_scope_from_paths(
    changed_files: list[str] | None,
    scopes: list[str] | frozenset[str] | tuple[str, ...],
    *,
    preferred: str = "core",
) -> str:
    """Infer a conventional-commit scope from *changed_files* against *scopes*.

    The most-touched configured scope, the first seen on a tie. One path that names no configured scope makes the change
    "mixed", which falls back to :func:`resolve_default_scope`, so a PR that is mostly one scope but also touches a
    README is never mislabeled.
    """
    default_scope = resolve_default_scope(scopes, preferred=preferred)
    if not changed_files:
        return default_scope

    counts: dict[str, int] = {}
    order: list[str] = []
    for path in changed_files:
        match = _match_scope_segment(path, scopes)
        if match is None:
            return default_scope
        if match not in counts:
            order.append(match)
        counts[match] = counts.get(match, 0) + 1

    if not counts:
        return default_scope
    return max(order, key=lambda s: (counts[s], -order.index(s)))


# The silent-revert guard's scope-to-path map; invariants/silent-revert-guard.sh:scope_paths() is the authority, and
# tests/test_commit_convention.py fails when the two differ. "*" marks a scope too wide to judge by path. On a squash
# the guard judges the whole PR as one commit titled with the PR title, so the title's scope must own every file the PR
# deletes a threshold's worth of lines from (#1650).
_DASHBOARD_PATH = "sova/dashboard/"
SCOPE_PATHS: dict[str, tuple[str, ...]] = {
    "core": ("*",),
    "dashboard": ("*",),
    "adapters": ("sova/adapters/",),
    "awareness": ("sova/awareness/",),
    "cli": (
        "sova/cli/",
        "sova/commands/data/commands/",
        ".claude/commands/",
        ".agents/skills/",
        "plugins/sova/",
        ".github/",
    ),
    "commands": (".claude/commands/", ".agents/", "plugins/", "sova/commands/", ".claude-plugin/"),
    "config": ("sova/config/", "sova/settings/", _DASHBOARD_PATH, "sova/llm/"),
    "db": ("sova/db/",),
    "deps": ("pyproject.toml", "uv.lock"),
    "docs": ("docs/",),
    "invariants": ("invariants/", ".githooks/"),
    "ipc": ("sova/ipc/", _DASHBOARD_PATH),
    "knowledge": (".claude/", "knowledge/", "docs/", "sova/commands/data/personas/"),
    "mcp": ("sova/mcp/", _DASHBOARD_PATH),
    "monitoring": ("sova/monitoring/",),
    "oversight": ("sova/oversight/", _DASHBOARD_PATH),
    "personas": ("sova/commands/data/personas/",),
    "roles": ("sova/roles/", _DASHBOARD_PATH),
    "runs": ("sova/runs/", _DASHBOARD_PATH),
    "scheduler": ("sova/scheduler/",),
    "supervisor": ("sova/supervisor/", _DASHBOARD_PATH),
    "work": ("sova/work/", _DASHBOARD_PATH),
}
_WIDE_SCOPE = "*"
# The guard SCOPE_PATHS mirrors. Another project's scope names (a "core" or "docs" of its own) mean other paths, and a
# port of the guard can keep the file name, so a title is fitted to the map only where the guard's own map equals it.
GUARD_PATH = Path("invariants") / "silent-revert-guard.sh"
# The guard's check (1) counting basis: its per-file thresholds, the paths every scope may touch, and the
# generated files it never judges.
DELETION_THRESHOLD = 50
PROSE_DELETION_THRESHOLD = 400
COMPANION_PATHS = ("tests/",)
# invariants/silent-revert-guard.sh:CI_PATHS, the paths a "ci"-typed commit owns on top of its scope's.
CI_PATHS = (".github/", ".githooks/", "invariants/", "Makefile", "pyproject.toml", "deploy/")
EXEMPT_PATTERNS = (
    "sova/dashboard/static/tailwind.min.css",
    "package-lock.json",
    "poetry.lock",
    "uv.lock",
    "requirements*.txt",
)


def numstat_command(base_ref: str) -> tuple[str, ...]:
    """The ``git diff`` that counts what the branch deletes from *base_ref*, per file: the guard's check (1) basis.

    ``--numstat -z`` keeps every path verbatim (no C-style quoting of spaces or non-ASCII names, no ``a/`` or
    ``b/`` prefix a ``diff.noPrefix`` setting could drop), ``-M`` keys a rename by its destination as the guard's
    own numstat does, and ``--no-ext-diff``/``--no-color`` keep a user's diff driver and colour out of it.
    """
    return ("git", "diff", "--numstat", "-z", "-M", "--no-ext-diff", "--no-color", f"{base_ref}...HEAD")


def deletions_from_numstat(output: str) -> dict[str, int]:
    """Deleted lines per file from :func:`numstat_command`'s output, keyed by the post-image path.

    Each record is ``added<TAB>deleted<TAB>path<NUL>``, or for a rename ``added<TAB>deleted<TAB><NUL>old<NUL>new<NUL>``;
    a binary file (``-`` counts) has no lines to count.
    """
    deletions: dict[str, int] = {}
    fields = iter(output.split("\0"))
    for record in fields:
        if not record.strip():
            continue
        parts = record.lstrip("\n").split("\t", 2)
        if len(parts) != 3:
            continue
        _added, deleted, path = parts
        if not path:
            next(fields, "")
            path = next(fields, "")
        if deleted.isdigit() and path:
            deletions[path] = deletions.get(path, 0) + int(deleted)
    return deletions


def _under(path: str, prefixes: tuple[str, ...]) -> bool:
    return any(prefix == _WIDE_SCOPE or path.startswith(prefix) for prefix in prefixes)


def flagged_deletions(deletions: Mapping[str, int]) -> list[str]:
    """The files whose deleted lines reach the guard's check (1) threshold outside the paths every scope may touch."""
    flagged = []
    for path, deleted in deletions.items():
        if _under(path, COMPANION_PATHS) or any(fnmatchcase(path, p) for p in EXEMPT_PATTERNS):
            continue
        threshold = PROSE_DELETION_THRESHOLD if fnmatchcase(path, "docs/*.md") else DELETION_THRESHOLD
        if deleted >= threshold:
            flagged.append(path)
    return flagged


# Searched anywhere in a line, so a redefinition after a command separator (":; scope_paths() ...") counts too.
_SCOPE_PATHS_DEFINITION_RE = re.compile(r"\bfunction[ \t]+scope_paths\b|(?<!function )\bscope_paths[ \t]*\(")
_COMMENT_LINE_RE = re.compile(r"^[ \t]*#.*$", re.M)
_SCOPE_PATHS_BODY_RE = re.compile(r"^scope_paths\(\) \{\n(.*?)^\}[ \t]*$", re.M | re.S)
_SCOPE_ARM_RE = re.compile(r'^(?P<names>(?:[a-z]+|\*)(?: *\| *(?:[a-z]+|\*))*)\) echo "(?P<paths>[^"]*)" ;;$')


def parse_scope_paths(guard_text: str) -> dict[str, tuple[str, ...]] | None:
    """The map in *guard_text*'s ``scope_paths()`` function, its catch-all included as ``"*"``.

    None, never a partial map, when the function is missing or defined twice, its closing line holds more than
    the brace, a scope has two arms, an arm follows the catch-all, or the body holds anything but comments and one
    ``case "$1" in`` of ``names) echo "paths" ;;`` arms.
    """
    # Counted first: the body search rescans the whole text from every unclosed header.
    if len(_SCOPE_PATHS_DEFINITION_RE.findall(_COMMENT_LINE_RE.sub("", guard_text))) != 1:
        return None
    body = _SCOPE_PATHS_BODY_RE.search(guard_text)
    if body is None:
        return None
    lines = [line.strip() for line in body.group(1).splitlines()]
    code = [line for line in lines if line and not line.startswith("#")]
    if len(code) < 2 or code[0] != 'case "$1" in' or code[-1] != "esac":
        return None
    scope_map: dict[str, tuple[str, ...]] = {}
    for line in code[1:-1]:
        arm = _SCOPE_ARM_RE.match(line)
        # Bash takes the first matching arm, so an arm after the catch-all never runs.
        if arm is None or _WIDE_SCOPE in scope_map:
            return None
        for name in arm.group("names").split("|"):
            if name.strip() in scope_map:
                return None
            scope_map[name.strip()] = tuple(arm.group("paths").split())
    return scope_map


def runs_scope_guard(root: Path) -> bool:
    """True when the checkout at *root* has a silent-revert guard whose scope map equals :data:`SCOPE_PATHS`."""
    guard = root / GUARD_PATH
    text = read_text_or_none(guard)
    if text is None:
        return False
    matches = parse_scope_paths(text) == {**SCOPE_PATHS, _WIDE_SCOPE: ()}
    if not matches:
        log.debug("commit_convention.scope_guard_map_differs", guard=str(guard))
    return matches


def scope_covers(scope: str, files: list[str]) -> bool:
    """True when the guard's map gives *scope* every one of *files*."""
    paths = SCOPE_PATHS.get(scope)
    return paths is not None and all(_under(f, paths) for f in files)


def rank_scopes(scopes: list[str] | frozenset[str] | tuple[str, ...]) -> list[str]:
    """The configured *scopes* the guard knows, narrowest first: fewest owned paths, the wide ones last, "core"
    first among those. The scope name breaks any other tie, so the choice never depends on the order (or the
    hashing) of the collection passed in."""
    known = [s for s in scopes if s in SCOPE_PATHS]
    return sorted(known, key=lambda s: (_WIDE_SCOPE in SCOPE_PATHS[s], len(SCOPE_PATHS[s]), s != "core", s))


def covering_scope(files: list[str], scopes: list[str] | frozenset[str] | tuple[str, ...]) -> str | None:
    """The narrowest configured scope that covers every one of *files*, or None when no configured scope does."""
    return next((s for s in rank_scopes(scopes) if scope_covers(s, files)), None)


def apply_covering_scope(
    title: str,
    deletions: Mapping[str, int],
    *,
    types: list[str] | frozenset[str],
    scopes: list[str] | frozenset[str],
) -> str:
    """Give *title* the narrowest configured scope that covers every file it deletes a threshold's worth from.

    *deletions* maps each changed path to its deleted lines (:func:`deletions_from_numstat`). The title stays as it is
    when it is not a valid line, has no scope or one the guard does not know, already covers the flagged files, or no
    configured scope does. Only the scope changes, and never into an invalid line.
    """
    if not scopes or not is_valid_commit_line(title, types=types, scopes=scopes):
        return title
    match = _LINE_RE.match(title.strip())
    if match is None:
        return title
    scope = match.group("scope")
    if scope not in SCOPE_PATHS:
        return title
    flagged = flagged_deletions(deletions)
    if match.group("type") == "ci":
        # The guard gives a "ci" commit the infrastructure paths besides its scope's own.
        flagged = [f for f in flagged if not _under(f, CI_PATHS)]
    if not flagged or scope_covers(scope, flagged):
        return title
    cover = covering_scope(flagged, scopes)
    if cover is None:
        return title
    candidate = truncate_commit_line(f"{match.group('type')}({cover}): {match.group('subject')}")
    return candidate if is_valid_commit_line(candidate, types=types, scopes=scopes) else title


# Project-agnostic top-level directory names recognized as docs/test-only,
# since a project's documentation or tests need not live under SOVA's own
# "docs"/"tests" layout.
_DOCS_DIR_NAMES = frozenset({"docs", "documentation", "doc"})
_TEST_DIR_NAMES = frozenset({"tests", "test", "spec", "specs", "__tests__"})


def _is_docs_only_path(path: str) -> bool:
    parts = _path_segments(path)
    return bool(parts) and parts[0] in _DOCS_DIR_NAMES


def _is_test_only_path(path: str) -> bool:
    """Return True for a path a non-Python project would still recognize as test-only.

    A top-level test directory, a nested ``__tests__`` (JS/TS), or a test file's name in Python, Go or JS/TS.
    """
    parts = _path_segments(path)
    if not parts:
        return False
    if parts[0] in _TEST_DIR_NAMES or "__tests__" in parts:
        return True
    name = parts[-1]
    stem = name.rsplit(".", 1)[0]
    return (
        name.startswith("test_")
        or name.endswith("_test.py")
        or stem.endswith("_test")
        or stem.endswith(".test")
        or stem.endswith(".spec")
    )


def infer_type_from_paths(
    changed_files: list[str] | None,
    types: list[str] | frozenset[str] | tuple[str, ...],
    *,
    preferred: str = "feat",
) -> str:
    """Infer "docs" or "test" when every changed path belongs to it and the project configures that type.

    Anything else gets :func:`resolve_default_type`.
    """
    if changed_files:
        if "docs" in types and all(_is_docs_only_path(p) for p in changed_files):
            return "docs"
        if "test" in types and all(_is_test_only_path(p) for p in changed_files):
            return "test"
    return resolve_default_type(types, preferred=preferred)


def describe_line_form(scopes: list[str] | frozenset[str] | tuple[str, ...]) -> str:
    """The line form for an LLM prompt: scope required (bar "ci") when *scopes* is set, optional when empty."""
    if scopes:
        return '"type(scope): subject" (or "type: subject" only when type is "ci")'
    return '"type: subject" or "type(scope): subject"'


def describe_scope_choice(scopes: list[str] | frozenset[str] | tuple[str, ...]) -> str:
    """The scope rule for an LLM prompt: the configured list, or a free choice when the project has none."""
    if scopes:
        return f"one of: {', '.join(scopes)}"
    return "a short lowercase name for the area the paths belong to, or omitted when none fits"


def lowercase_first_letter(text: str) -> str:
    """Lowercase only the first character of *text*, leaving the rest untouched.

    An all-caps opening word is left alone: "LLM provider abstraction" is an
    acronym, and lowercasing just its first character would yield the
    nonsense "lLM provider abstraction" rather than a lowercase subject.
    """
    if not text:
        return text
    if len(text) > 1 and text[0].isupper() and text[1].isupper():
        return text
    return text[0].lower() + text[1:]


def truncate_commit_line(line: str, limit: int = MAX_LINE_LENGTH) -> str:
    """Trim a ``type(scope): subject`` line to *limit* characters, at a word boundary where one fits.

    Only the subject is cut: the commit-format invariant parses the prefix.
    """
    if len(line) <= limit:
        return line

    head, sep, subject = line.partition(": ")
    room = limit - len(head) - len(sep)
    if not sep or room < 1:
        # No parseable prefix, or no room for a subject: a hard cut is all
        # that is left, and a caller's own format check will reject it if it
        # is no longer valid, rather than an over-long line reaching git.
        return line[:limit].rstrip()

    clipped = subject[:room].rstrip()
    # Only a cut inside a word is trimmed back: one that lands on a word boundary keeps its whole last word.
    cuts_mid_word = room < len(subject) and not subject[room].isspace()
    if cuts_mid_word and " " in clipped:
        clipped = clipped.rsplit(" ", 1)[0].rstrip()
    return f"{head}{sep}{clipped or subject[:room]}"
