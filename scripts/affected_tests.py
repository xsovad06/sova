#!/usr/bin/env python3
"""Select the test files a change touches, for ``make check-fast`` (#1695).

Prints the pytest targets for the files this branch changed against its merge base with ``--base``
(committed, staged, unstaged and untracked), one per line: ``tests/`` when the whole suite must run, nothing
when no test is involved. Why each target was chosen goes to stderr.

A changed file selects tests by the first rule that applies:

- Any ``conftest.py`` or package marker under ``tests/`` (``__init__.py``), ``pyproject.toml``, ``uv.lock``, ``Makefile``, a pytest or coverage config file
  (``pytest.ini``, ``setup.cfg``, ``tox.ini``, ``.coveragerc``) or a workflow file changes how every test runs:
  the whole suite.
- A test file selects itself.
- A ``sova/`` module selects every test file that imports it or names it in a dotted string (a ``patch()``
  target). A module no test refers to selects the tests of the modules that import it, and the whole suite
  when those have none either.
- Another file under ``tests/`` (a helper module, a fixture file) selects the test files that name it, and the
  whole suite when none does.
- Documentation selects the test files that name it, and selecting none is fine: a doc no test names runs no
  test, while one a test checks (an instruction file's size cap, a doc's required headings) runs that test.
  Documentation means what ``.github/scripts/detect-code-changes.sh`` means by it: markdown outside a commands,
  skills, personas, guidelines or plugins directory.
- Any other file (a template, a script, a command file) selects the test files that name it, and the whole
  suite when none does.

A test file names a file when the file's name, or two adjacent parts of its path, appear in the test file or in
a ``tests/`` helper module the test file imports (by its dotted name or a relative import, and the helpers those
helpers import). ``"a" / "b"`` path joins are read as ``a/b``. This script's own test file is left out of name
matching, since its miniature repository spells out made-up paths that would match real ones: only a change to
this script selects it by name.

This is the inner-loop check, not the gate. It does not follow a change through the modules that call the
changed one, so the whole suite still runs once per change: in the develop step's own gate (``make check``) and
in CI before the merge. When the change cannot be read at all (no base ref, a git failure) the whole suite is selected: a
failure never selects nothing.

``--files`` reads the changed paths from a file, one per line, instead of asking git. CI's test job uses it on a
pull request without the full-suite label: with the pull request's changed paths (#1746), or, on a
documentation-only change, with the markdown paths the docs-only detector judged (#1679). An unreadable file
selects the whole suite.

``--backtest`` replays the commits on the base branch since ``--since`` against the current tree: for each
commit that changed both tests and other files, it asks whether the other files alone select the test files
that changed with them, and how much of the suite they select (by time when ``--junit`` names a JUnit report
of a full run, by file count otherwise). A file that has since been moved or deleted cannot be judged against
the current tree, so it is left out of its commit.

Standard library only, and Python 3.9 or newer (``MIN_PYTHON``), so the system ``python3`` of macOS and Debian
runs it: an older interpreter exits 1 with a message saying so rather than failing partway. Exit codes: 0 success,
1 error, 2 usage error.
"""

from __future__ import annotations

import argparse
import os
import re
import statistics
import subprocess
import sys
import xml.etree.ElementTree as ElementTree
from collections.abc import Container
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

# What the code needs (str.removesuffix), not the project's own minimum: the Makefile runs it with the system python3.
MIN_PYTHON = (3, 9)
WHOLE_SUITE_TARGET = "tests/"
DEFAULT_BASE = "origin/main"

_SUITE_FILES = frozenset(
    {"pyproject.toml", "uv.lock", "Makefile", "pytest.ini", "setup.cfg", "tox.ini", ".coveragerc"}
)
# A test file whose text is full of made-up paths (a fixture tree) matches by name only the file it covers.
_NAMED_ONLY_BY = {"tests/test_affected_tests.py": "scripts/affected_tests.py"}
_SUITE_PREFIXES = (".github/workflows/",)
# Tests that find their docs at run time, through a "(full entry: docs/X.md, ...)" pointer, so their text names no
# doc file: a change to any doc under docs/ selects them, since a renamed heading breaks a pointer to it.
_DOC_POINTER_TESTS = frozenset({"tests/test_instruction_surface_budget.py"})
# Markdown under one of these path segments is agent behaviour, not documentation (detect-code-changes.sh).
_BEHAVIOUR_SEGMENTS = frozenset({"commands", "skills", "personas", "guidelines", "plugins"})
# Git reads these before -C, so an inherited value (a hook, a rebase --exec) would point every call elsewhere.
_GIT_LOCATION_VARS = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_COMMON_DIR",
    "GIT_PREFIX",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
)

_DOTTED = re.compile(r"\bsova(?:\.\w+)+")
_FROM_IMPORT = re.compile(r"^[ \t]*from[ \t]+(sova(?:\.\w+)*)[ \t]+import[ \t]+(\([^)]*\)|[^\n]*)", re.MULTILINE)
# Any from-import, relative ones included ("from .helpers import x", "from . import helpers").
_ANY_FROM_IMPORT = re.compile(r"^[ \t]*from[ \t]+(\.*[\w.]*)[ \t]+import[ \t]+(\([^)]*\)|[^\n]*)", re.MULTILINE)
_PATH_JOIN = re.compile(r"""["']\s*/\s*f?["']""")
_COMMENT = re.compile(r"#[^\n]*")


@dataclass
class Selection:
    """The tests a set of changed files selects."""

    # Why everything must run ("" when it need not): "<changed file> <reason>".
    whole_suite: str = ""
    # Test file to the changed file that selected it first.
    tests: dict[str, str] = field(default_factory=dict)
    # Changed files that select no test (documentation, a deleted test file).
    untested: list[str] = field(default_factory=list)

    def targets(self) -> list[str]:
        """The pytest targets: the whole suite, the selected files, or nothing."""
        if self.whole_suite:
            return [WHOLE_SUITE_TARGET]
        return sorted(self.tests)


def is_documentation(path: str) -> bool:
    """True for markdown that changes no behaviour, by the rule CI's docs-only detection uses."""
    parts = PurePosixPath(path).parts
    return path.endswith(".md") and not _BEHAVIOUR_SEGMENTS.intersection(parts[:-1])


def _imported_names(text: str, pattern: re.Pattern[str] = _FROM_IMPORT) -> list[tuple[str, str]]:
    """Each ``from sova.x import name`` in *text* as (module, name), parenthesized and aliased forms included."""
    found: list[tuple[str, str]] = []
    for module, names in pattern.findall(text):
        for part in _COMMENT.sub("", names).strip("()").split(","):
            name = part.split(" as ")[0].strip()
            if name.isidentifier():
                found.append((module, name))
    return found


def _dotted(rel: str) -> str:
    """The dotted module name of the repository path *rel* (``tests/a/b.py`` is ``tests.a.b``)."""
    return rel[: -len(".py")].replace("/", ".").removesuffix(".__init__")


def _imported_modules(rel: str, text: str) -> set[str]:
    """The dotted modules the file *rel* imports with ``from ... import``, relative imports resolved.

    The module is returned for every from-import (a star import included), and ``module.name`` for each
    imported name, since the name may itself be a submodule.
    """
    package = _dotted(rel).split(".")[:-1]

    def resolve(module: str) -> str:
        dots = len(module) - len(module.lstrip("."))
        if not dots:
            return module
        parent = package[: len(package) - dots + 1]
        return ".".join([*parent, *([module[dots:]] if module[dots:] else [])])

    found = {resolve(module) for module, _names in _ANY_FROM_IMPORT.findall(text)}
    for module, name in _imported_names(text, _ANY_FROM_IMPORT):
        found.add(f"{resolve(module)}.{name}")
    return found


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return ""


class Index:
    """What every test file under *root* refers to: ``sova`` modules, and files by name."""

    def __init__(self, root: Path) -> None:
        self._selected: dict[str, tuple[set[str] | None, str]] = {}
        # Dotted module name to its repository path ("sova.runs" maps to sova/runs/__init__.py).
        self.modules: dict[str, str] = {}
        source_text: dict[str, str] = {}
        for file in sorted((root / "sova").rglob("*.py")):
            rel = file.relative_to(root).as_posix()
            self.modules[_dotted(rel)] = rel
            source_text[rel] = _read(file)

        # Source module to the source modules that import it.
        self.importers: dict[str, set[str]] = {}
        for rel, text in source_text.items():
            for imported in self._referenced_modules(text):
                if imported != rel:
                    self.importers.setdefault(imported, set()).add(rel)

        tests_dir = root / "tests"
        # Helper module by repository path, so two helpers sharing a file name in different directories stay apart.
        helpers: dict[str, str] = {}
        test_text: dict[str, str] = {}
        for file in sorted(tests_dir.rglob("*.py")) if tests_dir.is_dir() else []:
            rel = file.relative_to(root).as_posix()
            if file.name.startswith("test_"):
                test_text[rel] = _read(file)
            elif file.name not in ("conftest.py", "__init__.py"):
                helpers[rel] = _read(file)
        helper_names = {_dotted(rel): rel for rel in helpers}
        # Helper to the helpers it imports, so a test reaches a helper through another one.
        helper_imports = {rel: self._helpers_imported(rel, text, helper_names) for rel, text in helpers.items()}

        # Test file to the text it is searched by: its own, plus the helper modules it imports.
        self.tests: dict[str, str] = {}
        # Source module to the test files that refer to it.
        self.references: dict[str, set[str]] = {}
        for rel, text in test_text.items():
            used: set[str] = set()
            pending = self._helpers_imported(rel, text, helper_names)
            while pending:
                helper = pending.pop()
                if helper not in used:
                    used.add(helper)
                    pending |= helper_imports[helper] - used
            combined = "\n".join([text, *(helpers[helper] for helper in sorted(used))])
            self.tests[rel] = _PATH_JOIN.sub("/", combined)
            for module in self._referenced_modules(combined):
                self.references.setdefault(module, set()).add(rel)

    @staticmethod
    def _helpers_imported(rel: str, text: str, helper_names: dict[str, str]) -> set[str]:
        """The helper modules (by path) the file *rel* imports, by dotted name or a relative import."""
        imported = _imported_modules(rel, text)
        return {
            path
            for name, path in helper_names.items()
            if path != rel and (name in imported or re.search(rf"\b{re.escape(name)}\b", text))
        }

    def _resolve(self, dotted: str) -> str | None:
        """The module the longest leading part of *dotted* names, or None."""
        parts = dotted.split(".")
        while len(parts) > 1:
            path = self.modules.get(".".join(parts))
            if path is not None:
                return path
            parts.pop()
        return None

    def _referenced_modules(self, text: str) -> set[str]:
        """The modules *text* imports or names in a dotted string."""
        found = {path for path in map(self._resolve, set(_DOTTED.findall(text))) if path is not None}
        for module, name in _imported_names(text):
            # "from sova.runs import pool" names the submodule; the dotted scan above only saw "sova.runs".
            submodule = self.modules.get(f"{module}.{name}")
            if submodule is not None:
                found.add(submodule)
        return found

    def _naming(self, path: str) -> set[str]:
        """The test files that name *path*: by file name, or by two adjacent parts of its path."""
        pure = PurePosixPath(path)
        candidates = {test: text for test, text in self.tests.items() if _NAMED_ONLY_BY.get(test, path) == path}
        if path.startswith("tests/") and path.endswith(".py"):
            pattern = re.compile(rf"\b{re.escape(pure.stem)}\b")
            return {test for test, text in candidates.items() if pattern.search(text)}
        parts = pure.parts
        # "sova/<package>" names a whole package, not this file, so the pairs start one level down.
        first = 1 if parts[0] == "sova" else 0
        keys = {pure.name, *("/".join(parts[i : i + 2]) for i in range(first, len(parts) - 2))}
        return {test for test, text in candidates.items() if any(key in text for key in keys)}

    def tests_for(self, path: str) -> tuple[set[str] | None, str]:
        """The test files *path* selects (None for the whole suite) and why."""
        if path not in self._selected:
            self._selected[path] = self._tests_for(path)
        return self._selected[path]

    def _tests_for(self, path: str) -> tuple[set[str] | None, str]:
        name = PurePosixPath(path).name
        test_package_marker = path.startswith("tests/") and name == "__init__.py"
        if path in _SUITE_FILES or path.startswith(_SUITE_PREFIXES) or name == "conftest.py" or test_package_marker:
            return None, "changes how every test runs"
        if path.startswith("tests/"):
            if name.startswith("test_") and name.endswith(".py"):
                return ({path} if path in self.tests else set()), "is a test file"
            named = self._naming(path)
            return (named or None), ("is named by these tests" if named else "is a test helper no test file names")
        if path.startswith("sova/") and path.endswith(".py"):
            direct = self.references.get(path, set())
            if direct:
                return set(direct), "is referred to by these tests"
            through: set[str] = set()
            for importer in self.importers.get(path, ()):
                through |= self.references.get(importer, set())
            if through:
                return through, "is imported by modules these tests refer to"
            return None, "is a module no test refers to, directly or through an importer"
        named = self._naming(path)
        if is_documentation(path):
            if path.startswith("docs/"):
                named |= _DOC_POINTER_TESTS.intersection(self.tests)
            return named, "is documentation"
        return (named or None), ("is named by these tests" if named else "is a file no test names")


def select(changed: list[str], index: Index) -> Selection:
    """Map changed files to the tests they select."""
    selection = Selection()
    for path in sorted(set(changed)):
        picked, reason = index.tests_for(path)
        if picked is None:
            selection.whole_suite = selection.whole_suite or f"{path} {reason}"
            continue
        if not picked:
            selection.untested.append(path)
        for test in sorted(picked):
            selection.tests.setdefault(test, path)
    return selection


def _git(root: Path, *args: str) -> str | None:
    """Run git in *root* and return its stdout, or None when it fails."""
    env = {key: value for key, value in os.environ.items() if key not in _GIT_LOCATION_VARS}
    try:
        result = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, env=env, check=False)
    except OSError:
        return None
    return result.stdout if result.returncode == 0 else None


def changed_files(root: Path, base: str) -> list[str] | None:
    """Files changed against the merge base with *base*, untracked ones included; None when git cannot tell."""
    merge_base = _git(root, "merge-base", "HEAD", base)
    if merge_base is None or not merge_base.strip():
        return None
    diff = _git(root, "diff", "--name-only", "--no-renames", "-z", merge_base.strip())
    untracked = _git(root, "ls-files", "--others", "--exclude-standard", "-z")
    if diff is None or untracked is None:
        return None
    return sorted({path for path in (diff + untracked).split("\0") if path})


def listed_files(path: Path) -> list[str] | None:
    """The paths listed in *path*, one per line; None when the file cannot be read."""
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    return sorted({line.strip() for line in text.splitlines() if line.strip()})


def _test_file(classname: str, tests: Container[str]) -> str:
    """The test file a JUnit ``classname`` (``tests.sub.test_x.TestY``) belongs to: its longest dotted prefix
    that is a test file in *tests*, else the classname read as a path."""
    parts = classname.split(".")
    for end in range(len(parts), 0, -1):
        candidate = "/".join(parts[:end]) + ".py"
        if candidate in tests:
            return candidate
    return "/".join(parts) + ".py"


def _durations(junit: Path, tests: Container[str]) -> dict[str, float]:
    """Seconds per test file from a JUnit report of a full run, *tests* naming the test files to attribute to."""
    seconds: dict[str, float] = {}
    for case in ElementTree.parse(junit).getroot().iter("testcase"):
        file = case.get("file") or _test_file(case.get("classname") or "", tests)
        seconds[file] = seconds.get(file, 0.0) + float(case.get("time") or 0)
    return seconds


def backtest(root: Path, base: str, since: str, index: Index, junit: Path | None) -> str | None:
    """Replay the commits on *base* since *since*; None when git cannot list them."""
    log = _git(root, "log", base, f"--since={since}", "--first-parent", "--no-renames", "--format=@%h", "--name-only")
    if log is None:
        return None
    commits: list[list[str]] = []
    for line in log.splitlines():
        if line.startswith("@"):
            commits.append([])
        elif line.strip() and commits:
            commits[-1].append(line.strip())

    weight = _durations(junit, index.tests) if junit is not None else {}
    total = sum(weight.get(test, 0.0) for test in index.tests) if weight else float(len(index.tests))
    shares: list[float] = []
    whole = with_tests = hit = wanted = 0
    for files in commits:
        others = [path for path in files if not path.startswith("tests/") and (root / path).is_file()]
        if not others:
            continue
        selection = select(others, index)
        if selection.whole_suite:
            whole += 1
            shares.append(1.0)
            continue
        picked = set(selection.tests)
        selected = sum(weight.get(test, 0.0) for test in picked) if weight else float(len(picked))
        shares.append(selected / total if total else 0.0)
        co_changed = [path for path in files if path in index.tests]
        if co_changed:
            with_tests += 1
            wanted += len(co_changed)
            hit += sum(1 for path in co_changed if path in picked)

    if not shares:
        return f"No commit on {base} since {since} changed a file outside tests/ that still exists."
    ordered = sorted(shares)
    unit = "suite time" if weight else "test files"
    recall = f"{hit}/{wanted} ({hit / wanted:.0%})" if wanted else "none to check"
    return "\n".join(
        [
            f"Commits on {base} since {since} that change a file outside tests/ that still exists: {len(shares)}",
            f"Whole suite selected: {whole} ({whole / len(shares):.0%})",
            f"Share of {unit} selected: median {statistics.median(ordered):.0%}, "
            f"mean {statistics.fmean(ordered):.0%}, 75th percentile {ordered[int(len(ordered) * 0.75)]:.0%}",
            f"Test files changed in the same commit that the other files alone select "
            f"(over {with_tests} commits, whole-suite ones left out): {recall}",
        ]
    )


def _report(selection: Selection, changed: list[str]) -> str:
    lines: list[str] = []
    if selection.whole_suite:
        lines.append(f"check-fast: whole suite ({selection.whole_suite})")
    elif selection.tests:
        lines.append(f"check-fast: {len(selection.tests)} test file(s) for {len(changed)} changed file(s)")
        lines.extend(f"  {test}  <- {source}" for test, source in sorted(selection.tests.items()))
    else:
        lines.append(f"check-fast: no test file selected for {len(changed)} changed file(s)")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    if sys.version_info < MIN_PYTHON:
        found = ".".join(map(str, sys.version_info[:3]))
        wanted = ".".join(map(str, MIN_PYTHON))
        print(f"affected_tests: needs Python {wanted} or newer, {sys.executable} is {found}", file=sys.stderr)
        return 1
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--base", default=DEFAULT_BASE, help=f"ref to compare the branch with (default {DEFAULT_BASE})")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent, help="repository root")
    parser.add_argument("--backtest", action="store_true", help="replay recent commits instead of selecting")
    parser.add_argument("--since", default="30 days ago", help="how far back --backtest looks (default 30 days ago)")
    parser.add_argument("--junit", type=Path, help="JUnit report of a full run, to weigh --backtest by time")
    parser.add_argument("--files", type=Path, help="read the changed paths from this file instead of from git")
    args = parser.parse_args(argv)

    index = Index(args.root)
    if args.backtest:
        try:
            summary = backtest(args.root, args.base, args.since, index, args.junit)
        except (OSError, ElementTree.ParseError) as exc:
            print(f"affected_tests: cannot read {args.junit}: {exc}", file=sys.stderr)
            return 1
        if summary is None:
            print(f"affected_tests: git cannot list the commits on {args.base}", file=sys.stderr)
            return 1
        print(summary)
        return 0

    changed = changed_files(args.root, args.base) if args.files is None else listed_files(args.files)
    if changed is None:
        source = args.base if args.files is None else str(args.files)
        selection = Selection(whole_suite=f"the change against {source} cannot be read")
        changed = []
    else:
        selection = select(changed, index)
    print(_report(selection, changed), file=sys.stderr)
    for target in selection.targets():
        print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
