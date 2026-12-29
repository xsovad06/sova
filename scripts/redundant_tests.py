#!/usr/bin/env python3
"""Report the tests that add no coverage of their own, for ``make test-redundancy`` (#1816).

Reads what that target recorded in RUN_DIR, ``coverage.db`` (branch coverage with one context per test and phase)
and ``junit.xml`` (each test's outcome, time and place in the source), and writes ``report.md`` beside them.

The unit is the test function, all its parametrized cases together, since that is what can be deleted. A function is
redundant when every line and every jump between lines it ran under ``sova/`` was also run by another test function
of the same file. Setup and teardown count, so the only user of a fixture is not redundant. Jumps are compared as
recorded, which includes the jump an exception makes: a test that alone takes an error path is not redundant.

Two tests that cover the same code are each redundant, but only one of them can go. So the report also picks the
candidates: functions that could all go at once without losing a line or jump of the file, longest first. The files
are ranked by the lines their candidates take up. Coverage says what a test ran, not what it checked, so whether a
candidate states a behaviour of its own is for the reader to decide.

A function is not judged when a case of it did not pass (what it covers is then unknown, so it does not count as
covering for the others either), or when its body ran no line under ``sova/``: a test of a shell script, a
stylesheet or JavaScript measures nothing here, and only the shared fixtures around it would look covered. A test
file that was skipped whole or failed to import counts as one function that did not pass. A method that several classes
of a file inherit is one function, since only its one definition can be deleted.

The source lines are read from disk, so a test file changed since the run started is refused.

Standard library only. Exit codes: 0 report written, 1 the run cannot be reported on, 2 usage error.
"""

from __future__ import annotations

import argparse
import ast
import sqlite3
import sys
import xml.etree.ElementTree as ElementTree
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

COVERAGE_NAME = "coverage.db"
JUNIT_NAME = "junit.xml"
REPORT_NAME = "report.md"
SUMMARY_FILES = 10


class ReportError(Exception):
    """The recorded run cannot be reported on; the message says why."""


@dataclass
class Function:
    """One test function, its parametrized cases together."""

    name: str
    lines: int | None  # None: no function starts where junit.xml says this one does.
    cases: int = 0
    seconds: float = 0.0
    passed: bool = True
    crashed: bool = False
    # The test body, not only the fixtures around it, ran a line under sova/.
    measured: bool = False
    covered: set[int] = field(default_factory=set)
    redundant: bool = False
    # Could go together with the file's other candidates without losing coverage.
    candidate: bool = False
    # The one remaining test that covers all of this one, "" when it takes several.
    covered_by: str = ""

    @property
    def size(self) -> int:
        """Lines to count and rank by, nothing when the length is unknown."""
        return 0 if self.lines is None else self.lines

    @property
    def judged(self) -> bool:
        return self.passed and self.measured


@dataclass
class SuiteFile:
    """One test file and its functions by qualified name (``TestX::test_y``); an inherited method has several."""

    path: str
    lines: int
    functions: dict[str, Function] = field(default_factory=dict)

    @property
    def distinct(self) -> list[Function]:
        """Each function once, however many names it has."""
        return list({id(function): function for function in self.functions.values()}.values())

    @property
    def seconds(self) -> float:
        return sum(function.seconds for function in self.distinct)

    @property
    def redundant(self) -> list[Function]:
        return [function for function in self.distinct if function.redundant]

    @property
    def candidates(self) -> list[Function]:
        return [function for function in self.distinct if function.candidate]

    @property
    def candidate_lines(self) -> int:
        return sum(function.size for function in self.candidates)


class Sources:
    """The test files on disk: their length and where each function in them starts and ends."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.started_at: float | None = None  # When the run started; a later change to a test file is an error.
        self._functions: dict[str, dict[int, int]] = {}
        self._test_files: dict[str, tuple[str, list[str]]] = {}

    def _text(self, path: str) -> str:
        try:
            changed_at = (self.root / path).stat().st_mtime
            if self.started_at is not None and changed_at > self.started_at:
                raise ReportError(f"{path} changed after the run started: run make test-redundancy again")
            return (self.root / path).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise ReportError(f"cannot read {path}: {exc}") from exc

    def length(self, path: str) -> int:
        return len(self._text(path).splitlines())

    def function_length(self, path: str, first_line: int) -> int | None:
        """Lines of the function that starts at *first_line*, decorators included; None when none does."""
        if path not in self._functions:
            try:
                tree = ast.parse(self._text(path))
            except SyntaxError as exc:
                version = ".".join(map(str, sys.version_info[:2]))
                raise ReportError(f"Python {version} cannot parse {path}: {exc}") from exc
            lengths = {}
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    start = min([node.lineno, *(decorator.lineno for decorator in node.decorator_list)])
                    lengths[start] = (node.end_lineno or node.lineno) - start + 1
            self._functions[path] = lengths
        return self._functions[path].get(first_line)

    def split_classname(self, classname: str) -> tuple[str, list[str]]:
        """A JUnit ``tests.test_a.TestX`` as the test file it names and the classes inside it."""
        if classname not in self._test_files:
            parts = classname.split(".")
            for end in range(len(parts), 0, -1):
                path = "/".join(parts[:end]) + ".py"
                if (self.root / path).is_file():
                    self._test_files[classname] = (path, parts[end:])
                    break
            else:
                raise ReportError(f"{JUNIT_NAME} names {classname!r}, which is no test file under {self.root}")
        return self._test_files[classname]


def read_tests(junit: Path, sources: Sources) -> dict[str, SuiteFile]:
    """Every test of the run, by test file."""
    try:
        tree = ElementTree.parse(junit)
        cases = list(tree.iter("testcase"))
        # Not the file's mtime: pytest writes it at the end, and a test file can be edited during a slow run.
        started = [datetime.fromisoformat(s.get("timestamp", "")).timestamp() for s in tree.iter("testsuite")]
        sources.started_at = min(started, default=None)
    except (OSError, ElementTree.ParseError, ValueError) as exc:
        raise ReportError(f"cannot read {junit}: {exc}") from exc
    if not cases:
        raise ReportError(f"{junit} holds no test")
    files: dict[str, SuiteFile] = {}
    definitions: dict[tuple[str, str, str], Function] = {}  # by test file, source file and first line
    for case in cases:
        source, line, classname = case.get("file"), case.get("line"), case.get("classname")
        if source is None:
            raise ReportError(f"{junit} names no source files: record it with -o junit_family=xunit1")
        # A file skipped whole or failing to import is one case, with the file's name and no class name.
        path, classes = sources.split_classname(classname or case.get("name", ""))
        if path not in files:
            files[path] = SuiteFile(path, sources.length(path))
        name = "::".join([*classes, case.get("name", "").partition("[")[0]])
        functions = files[path].functions
        if name not in functions:
            # pytest counts a file's lines from 0. A file's own case has none, nor has a test that crashed its worker.
            length = 0 if line is None else sources.function_length(source, int(line) + 1)
            function = Function(name, length)
            functions[name] = function if line is None else definitions.setdefault((path, source, line), function)
        function = functions[name]
        # xdist's message: a collection error on a test class has no source line either.
        outcomes = [*case.findall("failure"), *case.findall("error")]
        function.crashed |= any("crashed while running" in f"{o.get('message')}{o.text}" for o in outcomes)
        function.cases += 1
        function.seconds += float(case.get("time", 0))
        if any(case.find(outcome) is not None for outcome in ("failure", "error", "skipped")):
            function.passed = False
    return files


def judge(functions: list[Function]) -> None:
    """Mark the redundant functions among *functions* (one file's), and the candidates that could go together."""
    judged = [function for function in functions if function.judged]
    covering = Counter(jump for function in judged for jump in function.covered)

    def repeated(function: Function) -> bool:
        return all(covering[jump] > 1 for jump in function.covered)

    redundant = [function for function in judged if repeated(function)]
    for function in sorted(redundant, key=lambda f: (-f.size, f.name)):
        function.redundant = True
        if repeated(function):
            function.candidate = True
            covering.subtract(function.covered)
    # Smallest first, so the test named is the closest match.
    kept = sorted((f for f in judged if not f.candidate), key=lambda f: (len(f.covered), f.name))
    for function in redundant:
        if function.candidate:
            function.covered_by = next((k.name for k in kept if function.covered <= k.covered), "")


def judge_coverage(database: Path, files: dict[str, SuiteFile]) -> None:
    """Judge every file's functions by the coverage recorded for them."""
    if not database.is_file():  # sqlite3.connect() would create it
        raise ReportError(f"no coverage data at {database}")
    try:
        with closing(sqlite3.connect(database)) as db:
            _judge_coverage(db, database, files)
    except sqlite3.Error as exc:
        raise ReportError(f"cannot read {database}: {exc}") from exc


def _judge_coverage(db: sqlite3.Connection, database: Path, files: dict[str, SuiteFile]) -> None:
    if db.execute("SELECT value FROM meta WHERE key = 'has_arcs'").fetchone() != ("1",):
        raise ReportError(f"{database} has no branch data: record it with --cov-branch")
    # pytest-cov names a context "<node id>|<setup, run or teardown>"; "" is what ran while importing.
    contexts: defaultdict[str, list[tuple[int, Function, str]]] = defaultdict(list)
    for context_id, context in db.execute("SELECT id, context FROM context WHERE context <> ''"):
        node_id, _, phase = context.rpartition("|")
        path, _, name = node_id.partition("[")[0].partition("::")
        if path in files and name in files[path].functions:
            contexts[path].append((context_id, files[path].functions[name], phase))
    if not contexts:
        raise ReportError(f"{database} records no test of this run: record it with --cov-context=test")
    db.execute("CREATE INDEX IF NOT EXISTS redundancy_by_context ON arc (context_id)")
    # One file at a time: the whole suite's coverage does not fit in memory comfortably.
    for path, recorded in contexts.items():
        jumps: dict[tuple[int, int, int], int] = {}
        for context_id, function, phase in recorded:
            rows = db.execute("SELECT file_id, fromno, tono FROM arc WHERE context_id = ?", (context_id,))
            ran = {jumps.setdefault(row, len(jumps)) for row in rows}
            function.covered |= ran
            function.measured |= phase == "run" and bool(ran)
        functions = files[path].distinct
        judge(functions)
        for function in functions:
            function.covered.clear()


def ranked(files: dict[str, SuiteFile]) -> list[SuiteFile]:
    """The files by the lines of their candidates, most first."""
    return sorted(files.values(), key=lambda f: (-f.candidate_lines, -len(f.redundant), f.path))


def summary(files: list[SuiteFile]) -> str:
    functions = [function for file in files for function in file.distinct]
    candidates = [function for function in functions if function.candidate]
    failed = sum(not function.passed for function in functions)
    unmeasured = sum(function.passed and not function.measured for function in functions)
    crashed = sum(function.crashed for function in functions)
    lines = [
        f"{len(files)} test files, {sum(f.lines for f in files)} lines, {len(functions)} test functions "
        f"({sum(f.cases for f in functions)} cases), {sum(f.seconds for f in functions):.0f} s of test time.",
        f"Redundant: {sum(f.redundant for f in functions)}. Of those, {len(candidates)} candidates, "
        f"{sum(f.size for f in candidates)} lines, could go together without losing coverage.",
        f"Not judged: {unmeasured} whose body ran no line under `sova/`, {failed} that did not pass.",
    ]
    if crashed:
        lines.append(
            f"Incomplete: {crashed} crashed the worker process, which lost the coverage of every test it had run "
            "before. Fix or leave out what crashed and record again before acting on this report."
        )
    return "\n".join(lines)


def ranking_table(files: list[SuiteFile]) -> str:
    rows = [
        "| Test file | Lines | Seconds | Functions | Not judged | Redundant | Candidates | Candidate lines |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for file in files:
        not_judged = sum(not function.judged for function in file.distinct)
        rows.append(
            f"| {file.path} | {file.lines} | {file.seconds:.1f} | {len(file.distinct)} | {not_judged} "
            f"| {len(file.redundant)} | {len(file.candidates)} | {file.candidate_lines} |"
        )
    return "\n".join(rows)


def file_section(file: SuiteFile) -> str:
    rows = [
        f"## {file.path}",
        "",
        "| Candidate | Lines | Cases | Seconds | Covered by |",
        "|---|---:|---:|---:|---|",
    ]
    for function in sorted(file.candidates, key=lambda f: (-f.size, f.name)):
        length = "unknown" if function.lines is None else function.lines
        covered_by = f"`{function.covered_by}`" if function.covered_by else "several tests"
        rows.append(f"| `{function.name}` | {length} | {function.cases} | {function.seconds:.2f} | {covered_by} |")
    needed = sorted(f"`{function.name}`" for function in file.redundant if not function.candidate)
    if needed:
        rows += ["", f"Redundant today, but needed once the candidates are gone: {', '.join(needed)}."]
    return "\n".join(rows)


def render(files: list[SuiteFile]) -> str:
    sections = [
        "# Test redundancy report",
        summary(files),
        'How to read it: docs/testing-guidelines.md, "Redundancy Report".',
        ranking_table(files),
        *(file_section(file) for file in files if file.candidates),
    ]
    return "\n\n".join(sections) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("run_dir", type=Path, help=f"directory holding {COVERAGE_NAME} and {JUNIT_NAME}")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent, help="repository root")
    args = parser.parse_args(argv)

    report = args.run_dir / REPORT_NAME
    try:
        tests = read_tests(args.run_dir / JUNIT_NAME, Sources(args.root))
        judge_coverage(args.run_dir / COVERAGE_NAME, tests)
        files = ranked(tests)
        report.write_text(render(files), encoding="utf-8")
    except (ReportError, OSError) as exc:
        print(f"redundant_tests: {exc}", file=sys.stderr)
        return 1
    print(summary(files))
    print()
    print(ranking_table(files[:SUMMARY_FILES]))
    print(f"\nFull report: {report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
