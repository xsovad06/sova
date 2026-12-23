"""Share of a change's added lines that its own test run covered, read from a Cobertura report.

The report is the ``coverage.xml`` the pipeline's ``make check`` already wrote
(pytest-cov's ``--cov-report=xml``): nothing here runs a test. SonarCloud's
new-code coverage is ``(covered conditions + covered lines) / (conditions +
lines)`` over the added lines, and this module counts the same way: a line
the report lists is an executable line, and its ``condition-coverage`` adds
its conditions when the report measured branches. A report without branch
data (``--cov-branch`` off, as in SOVA's own CI) reduces both to line coverage,
which is what SonarCloud reads from that same report.

Added lines come from a zero-context diff against the merge base, working
tree and untracked files included, so the check works before the change is
committed. Only files the report measures count (SOVA's ``--cov=sova`` makes
that ``sova/``), and an added line the report does not list (blank, comment,
docstring) is neither covered nor uncovered, as in SonarCloud.

A report that is missing, unreadable, older than a changed Python file, or
rewritten after the pipeline's own check run (a targeted test run the agent
made later, in a project whose pytest writes the report on every run) is a
state of its own, never a coverage figure: such a report says nothing about
the change as a whole.
"""

from __future__ import annotations

import os
import re
import shutil
import tempfile
import xml.etree.ElementTree as ET
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from decimal import ROUND_FLOOR, Decimal
from enum import StrEnum
from pathlib import Path

from sova.git.diff import DiffParseError, parse_added_lines, parse_renames
from sova.utils.files import read_text_or_none
from sova.utils.logging import get_logger
from sova.utils.shell import run

log = get_logger(component="core.new_code_coverage")

COVERAGE_REPORT = "coverage.xml"

# A changed file this much newer than the report still counts as covered by it: filesystem timestamps
# and the report's own millisecond timestamp are not taken at the same instant.
_STALE_TOLERANCE_SECONDS = 2.0

_CONDITIONS_RE = re.compile(r"\((\d+)/(\d+)\)")


class CoverageState(StrEnum):
    """What the check could say about the change's added lines."""

    MET = "met"
    BELOW = "below"
    # No added line the report measures (a docs-only or test-only change).
    NOTHING_TO_COVER = "nothing_to_cover"
    NO_REPORT = "no_report"
    # Empty, malformed or non-UTF-8.
    UNREADABLE = "unreadable"
    # Older than a Python file the change touched.
    STALE = "stale"
    # Not the report the pipeline's check run wrote: something rewrote it since.
    REPLACED = "replaced"
    # No check run of the pipeline wrote it (develop reused the agent's recorded pass), so a targeted test run
    # after that pass may have rewritten it with a partial report, and nothing can tell.
    UNVERIFIED = "unverified"
    # git could not list the added lines.
    DIFF_FAILED = "diff_failed"


@dataclass(frozen=True)
class LineHits:
    """One line of the report: whether it ran, and its covered and total conditions (0, 0 without branch data)."""

    hit: bool
    conditions_covered: int = 0
    conditions: int = 0


@dataclass(frozen=True)
class FileGap:
    """Added lines of one file the report shows as not run, or run with an uncovered condition."""

    path: str
    uncovered: tuple[int, ...]
    partial: tuple[int, ...] = ()


@dataclass(frozen=True)
class NewCodeCoverage:
    """The check's result: its state, the counts behind the share, and the gaps per file."""

    state: CoverageState
    threshold: Decimal
    covered: int = 0
    total: int = 0
    gaps: tuple[FileGap, ...] = field(default_factory=tuple)
    detail: str = ""

    @property
    def share(self) -> Decimal | None:
        """Percentage covered, rounded down so a share below the threshold never prints as equal to it.

        ``None`` when there is nothing measured.
        """
        if self.total == 0:
            return None
        return (Decimal(self.covered) * 100 / Decimal(self.total)).quantize(Decimal("0.1"), rounding=ROUND_FLOOR)

    def summary(self) -> str:
        if self.state in (CoverageState.MET, CoverageState.BELOW):
            relation = ">=" if self.state == CoverageState.MET else "<"
            return f"new-code coverage {self.share}% {relation} {self.threshold}% ({self.covered}/{self.total})"
        text = {
            CoverageState.NOTHING_TO_COVER: "no added line the coverage report measures; nothing to cover",
            CoverageState.NO_REPORT: f"no {COVERAGE_REPORT} to read; new-code coverage not checked",
            CoverageState.UNREADABLE: f"{COVERAGE_REPORT} could not be read; new-code coverage not checked",
            CoverageState.STALE: f"{COVERAGE_REPORT} predates the latest edits; new-code coverage not checked",
            CoverageState.REPLACED: (
                f"{COVERAGE_REPORT} was rewritten after the pipeline's check run; new-code coverage not checked"
            ),
            CoverageState.UNVERIFIED: (
                f"{COVERAGE_REPORT} did not come from the pipeline's own check run; new-code coverage not checked"
            ),
            CoverageState.DIFF_FAILED: "could not list the added lines; new-code coverage not checked",
        }[self.state]
        return f"{text} ({self.detail})" if self.detail else text


def parse_cobertura(text: str, root: Path) -> tuple[dict[str, dict[int, LineHits]], float | None] | None:
    """Parse a Cobertura report into repo-relative path -> line -> hits, plus its timestamp in seconds.

    Returns ``None`` for a report that is not Cobertura XML. A class filename
    is resolved against each ``<source>`` (absolute, or relative to *root*);
    a source outside *root* (a report copied from another checkout) falls
    back to the source directory's own name, so ``/elsewhere/sova`` plus
    ``core/x.py`` still maps to ``sova/core/x.py``.
    """
    try:
        tree = ET.fromstring(text)
    except ET.ParseError:
        return None
    if tree.tag != "coverage":
        return None
    sources = [s.text.strip() for s in tree.iter("source") if s.text and s.text.strip()]
    report: dict[str, dict[int, LineHits]] = {}
    for cls in tree.iter("class"):
        filename = cls.get("filename")
        if not filename:
            continue
        path = _repo_relative(filename, sources, root)
        lines = report.setdefault(path, {})
        for line in cls.iter("line"):
            hits = _line_hits(line)
            number = line.get("number", "")
            if hits is not None and number.isdigit():
                lines[int(number)] = hits
    return report, _report_timestamp(tree)


def _line_hits(line: ET.Element) -> LineHits | None:
    try:
        hit = int(line.get("hits", "0")) > 0
    except ValueError:
        return None
    match = _CONDITIONS_RE.search(line.get("condition-coverage", "")) if line.get("branch") == "true" else None
    if match:
        return LineHits(hit, int(match.group(1)), int(match.group(2)))
    return LineHits(hit)


def _report_timestamp(tree: ET.Element) -> float | None:
    raw = tree.get("timestamp", "")
    return int(raw) / 1000 if raw.isdigit() else None


def _repo_relative(filename: str, sources: list[str], root: Path) -> str:
    """*filename* as a path relative to *root*, under the ``<source>`` that holds it.

    With several sources (more than one ``--cov``), the first one the file
    exists under wins; only when it exists under none is the first in-root
    candidate taken, so a file of the second source is never mapped under the first.
    """
    root_resolved = root.resolve()
    in_root: list[tuple[Path, str]] = []
    for source in sources:
        base = Path(source)
        candidate = ((base if base.is_absolute() else root / base) / filename).resolve()
        try:
            in_root.append((candidate, candidate.relative_to(root_resolved).as_posix()))
        except ValueError:
            continue
    existing = next((relative for candidate, relative in in_root if candidate.is_file()), None)
    if existing is not None:
        return existing
    if in_root:
        return in_root[0][1]
    if sources:
        return (Path(Path(sources[0]).name) / filename).as_posix()
    return Path(filename).as_posix()


async def merge_base(cwd: Path, base_ref: str) -> str | None:
    """The commit HEAD forked from *base_ref* at, or ``None`` when git cannot say."""
    result = await run("git", "merge-base", "HEAD", base_ref, cwd=cwd)
    sha = result.stdout.strip() if result.success else ""
    return sha or None


# Untracked paths added to the throwaway index per git call, so a huge change cannot exceed the argument limit.
_ADD_CHUNK = 200

# Pins what the diff parser reads against the user's git config: diff.noprefix and diff.mnemonicPrefix change the
# b/ prefix, and core.quotePath (on by default) octal-escapes every non-ASCII path.
_DIFF_ARGS = (
    "git",
    "-c",
    "core.quotePath=false",
    "diff",
    "--src-prefix=a/",
    "--dst-prefix=b/",
    "-M",
    "--no-color",
    "--no-ext-diff",
    # A textconv filter runs a configured command and renumbers the lines.
    "--no-textconv",
)


@asynccontextmanager
async def _index_with_untracked(cwd: Path) -> AsyncIterator[dict[str, str] | None]:
    """The environment of a throwaway index that also lists the untracked Python files, or ``None``.

    A diff against the base commit sees an untracked file as new, and a file
    the agent moved with a plain ``mv`` (before ``git add``) as a deletion plus
    an unrelated addition: ``-M`` pairs files only when both sides are in the
    index. Listing them there as intent-to-add lets git detect the move, so the
    moved file is not read as wholly new code. The repository's own index is
    never touched. ``None`` when the throwaway index could not be built.
    """
    untracked = await run("git", "ls-files", "--others", "--exclude-standard", "-z", cwd=cwd)
    index = await run("git", "rev-parse", "--git-path", "index", cwd=cwd)
    if not (untracked.success and index.success):
        yield None
        return
    paths = [path for path in untracked.stdout.split("\0") if path.endswith(".py")]
    with tempfile.TemporaryDirectory(prefix="sova-index-") as tmp:
        copy = Path(tmp) / "index"
        real = cwd / index.stdout.strip()
        try:
            # Without the repository's index to start from, the throwaway one would list only the new files.
            if not real.is_file():
                yield None
                return
            shutil.copyfile(real, copy)
        except OSError:
            yield None
            return
        env = {**os.environ, "GIT_INDEX_FILE": str(copy)}
        for start in range(0, len(paths), _ADD_CHUNK):
            added = await run("git", "add", "-N", "--", *paths[start : start + _ADD_CHUNK], cwd=cwd, env=env)
            if not added.success:
                log.warning("core.new_code_coverage.intent_to_add_failed", stderr=added.stderr[:300])
                yield None
                return
        yield env


async def added_lines(cwd: Path, base_sha: str) -> dict[str, set[int]] | None:
    """Lines the change adds since *base_sha*, committed or not, by repo-relative path.

    Untracked Python files count as added (other untracked files are left
    out: nothing reads their lines), and one that is a moved tracked file
    only by the lines it changed. Returns ``None`` when git cannot answer or
    prints a diff header the parser cannot read, never an empty mapping that
    would read as "nothing added".
    """
    async with _index_with_untracked(cwd) as env:
        if env is None:
            return None
        diff = await run(*_DIFF_ARGS, "-U0", base_sha, "--", cwd=cwd, env=env)
    if not diff.success:
        return None
    try:
        return parse_added_lines(diff.stdout)
    except DiffParseError as exc:
        log.warning("core.new_code_coverage.diff_unparsed", error=str(exc)[:300])
        return None


async def renamed_paths(cwd: Path, base_sha: str) -> dict[str, str]:
    """New path -> path at *base_sha* for every file the change renamed or copied; empty when git cannot say."""
    async with _index_with_untracked(cwd) as env:
        result = await run(*_DIFF_ARGS, "--name-status", "-z", base_sha, "--", cwd=cwd, env=env)
    if not result.success:
        log.warning("core.new_code_coverage.renames_unread", stderr=result.stderr[:300])
        return {}
    return parse_renames(result.stdout)


async def changed_python_files(
    cwd: Path, base_sha: str, added: dict[str, set[int]]
) -> AsyncIterator[tuple[str, set[int], str, str | None]]:
    """Yield (path, added lines, text, base text or ``None``) for every Python file the change adds lines to.

    A renamed or moved file's base text is read at its old path, so its old content is not taken for new.
    """
    renames: dict[str, str] | None = None
    for path, lines in sorted(added.items()):
        if not path.endswith(".py") or not lines:
            continue
        text = read_text_or_none(cwd / path)
        if text is None:
            continue
        base_text, renames = await _base_text(cwd, base_sha, path, renames)
        yield path, lines, text, base_text


async def _base_text(
    cwd: Path, base_sha: str, path: str, renames: dict[str, str] | None
) -> tuple[str | None, dict[str, str] | None]:
    """*path*'s text at *base_sha* (at its old path when renamed), plus the rename map, read only when needed."""
    base = await run("git", "show", f"{base_sha}:{path}", cwd=cwd)
    if base.success:
        return base.stdout, renames
    if renames is None:
        renames = await renamed_paths(cwd, base_sha)
    if path not in renames:
        return None, renames
    base = await run("git", "show", f"{base_sha}:{renames[path]}", cwd=cwd)
    return (base.stdout if base.success else None), renames


def report_stamp(cwd: Path) -> str:
    """An identity for the report in *cwd* (modification time and size), or ``""`` when there is none."""
    try:
        stat = (cwd / COVERAGE_REPORT).stat()
    except OSError:
        return ""
    return f"{stat.st_mtime_ns}:{stat.st_size}"


def _stale_files(cwd: Path, paths: list[str], report_time: float) -> list[str]:
    stale = []
    for path in paths:
        try:
            if os.stat(cwd / path).st_mtime > report_time + _STALE_TOLERANCE_SECONDS:
                stale.append(path)
        except OSError:
            continue  # deleted since the diff was taken: nothing of it to measure
    return stale


def _load_report(cwd: Path, threshold: Decimal) -> tuple[dict[str, dict[int, LineHits]], float] | NewCodeCoverage:
    """The parsed report and the time it was written, or the state that says why there is none."""
    report_path = cwd / COVERAGE_REPORT
    if not report_path.is_file():
        return NewCodeCoverage(CoverageState.NO_REPORT, threshold)
    text = read_text_or_none(report_path)
    parsed = parse_cobertura(text, cwd) if text and text.strip() else None
    if parsed is None:
        return NewCodeCoverage(CoverageState.UNREADABLE, threshold)
    report, timestamp = parsed
    return report, timestamp if timestamp is not None else report_path.stat().st_mtime


def _file_gap(path: str, added: set[int], measured: dict[int, LineHits]) -> tuple[int, int, FileGap | None]:
    """Covered and total lines plus conditions over *added*, and the file's gap when it has one."""
    covered = total = 0
    uncovered: list[int] = []
    partial: list[int] = []
    for number in sorted(added & measured.keys()):
        hits = measured[number]
        total += 1 + hits.conditions
        covered += int(hits.hit) + hits.conditions_covered
        if not hits.hit:
            uncovered.append(number)
        elif hits.conditions_covered < hits.conditions:
            partial.append(number)
    gap = FileGap(path, tuple(uncovered), tuple(partial)) if uncovered or partial else None
    return covered, total, gap


def measure(
    cwd: Path,
    added: dict[str, set[int]],
    threshold: Decimal,
    *,
    expected_stamp: str = "",
    provenance_unknown: bool = False,
) -> NewCodeCoverage:
    """Measure the share of *added* lines the report in *cwd* covers, against *threshold* percent.

    *expected_stamp* is :func:`report_stamp` taken right after the pipeline's
    own check run wrote the report; a report that no longer matches it is
    ``REPLACED``. Without one (no check run recorded) only staleness is checked.
    *provenance_unknown* (no stamp: develop ran no check, or reused a record that stored none)
    reads any report as ``UNVERIFIED``: what wrote it last cannot be told.
    """
    python_added = {path: lines for path, lines in added.items() if path.endswith(".py") and lines}
    if not python_added:
        return NewCodeCoverage(CoverageState.NOTHING_TO_COVER, threshold, detail="no added Python lines")
    if provenance_unknown:
        return NewCodeCoverage(CoverageState.UNVERIFIED, threshold, detail="no record of which run wrote the report")

    loaded = _load_report(cwd, threshold)
    if isinstance(loaded, NewCodeCoverage):
        return loaded
    report, report_time = loaded
    if expected_stamp and report_stamp(cwd) != expected_stamp:
        return NewCodeCoverage(CoverageState.REPLACED, threshold)

    stale = _stale_files(cwd, sorted(python_added), report_time)
    if stale:
        detail = ", ".join(stale[:5]) + (f" and {len(stale) - 5} more" if len(stale) > 5 else "")
        return NewCodeCoverage(CoverageState.STALE, threshold, detail=f"changed after it: {detail}")

    covered = total = 0
    gaps: list[FileGap] = []
    for path in sorted(python_added):
        file_covered, file_total, gap = _file_gap(path, python_added[path], report.get(path, {}))
        covered += file_covered
        total += file_total
        if gap is not None:
            gaps.append(gap)

    if total == 0:
        return NewCodeCoverage(CoverageState.NOTHING_TO_COVER, threshold)
    state = CoverageState.MET if Decimal(covered) * 100 / Decimal(total) >= threshold else CoverageState.BELOW
    return NewCodeCoverage(state, threshold, covered, total, tuple(gaps))


def _ranges(numbers: tuple[int, ...]) -> str:
    """``(1, 2, 3, 7)`` -> ``"1-3, 7"``."""
    spans: list[str] = []
    start = prev = None
    for number in numbers:
        if start is None:
            start = prev = number
        elif number == prev + 1:
            prev = number
        else:
            spans.append(f"{start}-{prev}" if start != prev else str(start))
            start = prev = number
    if start is not None:
        spans.append(f"{start}-{prev}" if start != prev else str(start))
    return ", ".join(spans)


def format_gaps(result: NewCodeCoverage, limit: int = 30) -> str:
    """Render each file's uncovered added lines for the fix prompt, capped at *limit* files."""
    lines: list[str] = []
    for gap in result.gaps[:limit]:
        parts = []
        if gap.uncovered:
            parts.append(f"not run: {_ranges(gap.uncovered)}")
        if gap.partial:
            parts.append(f"branch not taken: {_ranges(gap.partial)}")
        lines.append(f"- {gap.path}: {'; '.join(parts)}")
    if len(result.gaps) > limit:
        lines.append(f"- ... and {len(result.gaps) - limit} more file(s)")
    return "\n".join(lines)
