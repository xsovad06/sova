#!/usr/bin/env python3
"""Generate CHANGELOG.md and the next release version from conventional commits.

Two subcommands:

- ``next-version`` prints the version the commits since the latest ``vX.Y.Z`` tag call for: a breaking
  change (``type!:`` or a ``BREAKING CHANGE:`` footer) bumps major, a ``feat`` bumps minor, anything else
  bumps patch. Before 1.0 a breaking change bumps minor instead, since 0.x makes no compatibility promise.
  With no tag yet, the first release is 0.1.0. The maintainer may still release under another number:
  pass it to ``changelog --release``, and tag that.
- ``changelog`` writes CHANGELOG.md: one section per tag, newest first, with the commits after the latest
  tag under "Unreleased" (or under ``--release X.Y.Z`` when cutting that release, which must be newer
  than the latest tag). Only ``feat`` and ``fix`` commits are listed, plus any breaking change, since the
  rest (docs, tests, chores, CI, refactors) does not change what a user installs. A subject that carries
  no information (``issue 314``, an agent's ``developer-<n>`` placeholder, a pre-push fixup) is dropped,
  a repeated entry is listed once, and a subject wrapped in a second prefix (``feat(#167): fix(x): ...``)
  is classified by the inner one. A released section is dated by its tag (an annotated tag's own date).
  Between the release commit and its tag (the release procedure tags after the CHANGELOG commit lands),
  a plain ``make changelog`` keeps the pending release heading the file already has, rather than turning
  it back into "Unreleased"; regenerate once the tag exists to date the section by it.

The commit conventions this relies on are enforced by invariants/commit-format.sh. Standard library only.
Exit codes: 0 success, 1 error (no commits to release, git failure), 2 usage error.
"""

from __future__ import annotations

import argparse
import datetime
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

INITIAL_VERSION = (0, 1, 0)
SECTIONS = (("feat", "Features"), ("fix", "Fixes"))
BREAKING_HEADING = "Breaking Changes"
_TAG_RE = re.compile(r"v(\d+)\.(\d+)\.(\d+)")
# The conventional commit types; a nested prefix is only recognized for one of these, so a subject like
# `feat(dashboard): supervisor: show x` stays a feature instead of becoming type `supervisor`.
# It is also only unwrapped under an issue-reference scope (`feat(#167): fix(x): ...`) or a scopeless outer type
# in front of a scoped inner one (`feat: feat(core): ...`), and never under `revert`, so a description that merely
# starts with a type word (`fix(ci): test: retry flaky job`) keeps its own type.
_TYPES = frozenset({"feat", "fix", "docs", "chore", "ci", "refactor", "test", "perf", "build", "style", "revert"})
_SUBJECT_RE = re.compile(r"(?P<type>[a-z]+)(?:\((?P<scope>[^)]+)\))?(?P<bang>!)?: (?P<description>.+)")
_ISSUE_SCOPE_RE = re.compile(r"#\d+")
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ", re.MULTILINE)
_RELEASE_RE = re.compile(r"(\d+)\.(\d+)\.(\d+)")
_RELEASE_HEADING_RE = re.compile(r"^## (?P<version>\d+\.\d+\.\d+) \((?P<date>\d{4}-\d{2}-\d{2})\)$", re.MULTILINE)
# Subjects that say nothing a reader of the changelog could use.
_LOW_INFORMATION_RE = re.compile(
    r"(?:issue #?\d+|developer-\d+|address (?:the )?pre-push hook violations?)", re.IGNORECASE
)
# The repo's prose rule (invariants/no-double-dash.sh) applies to CHANGELOG.md too; a handful of older
# commit subjects predate it.
_DOUBLE_DASH = " " + "-" * 2 + " "
_FIELD = "\x1f"
_RECORD = "\x1e"

Version = tuple[int, int, int]


@dataclass(frozen=True)
class Commit:
    type: str
    scope: str | None
    description: str
    breaking: bool


def parse_commit(subject: str, body: str = "") -> Commit | None:
    """Parse a conventional commit subject; None for a subject that does not follow the convention."""
    match = _SUBJECT_RE.fullmatch(subject.strip())
    if match is None:
        return None
    breaking = bool(match.group("bang")) or bool(_BREAKING_FOOTER_RE.search(body))
    inner = parse_commit(match.group("description")) if match.group("type") != "revert" else None
    scope = match.group("scope")
    wrapper = scope is None or _ISSUE_SCOPE_RE.fullmatch(scope) is not None
    if inner is not None and inner.type in _TYPES and wrapper and (scope is not None or inner.scope is not None):
        # `feat(#167): fix(dashboard): ...` is a dashboard fix
        return Commit(inner.type, inner.scope, inner.description, breaking or inner.breaking)
    return Commit(match.group("type"), match.group("scope"), match.group("description").strip(), breaking)


def is_low_information(commit: Commit) -> bool:
    return bool(_LOW_INFORMATION_RE.fullmatch(commit.description))


def format_version(version: Version) -> str:
    return ".".join(str(part) for part in version)


def next_version(current: Version | None, commits: list[Commit]) -> Version:
    """Return the version the given commits call for after ``current`` (None: nothing released yet)."""
    if current is None:
        return INITIAL_VERSION
    major, minor, patch = current
    if any(commit.breaking for commit in commits):
        return (major, minor + 1, 0) if major == 0 else (major + 1, 0, 0)
    if any(commit.type == "feat" for commit in commits):
        return (major, minor + 1, 0)
    return (major, minor, patch + 1)


def _entry(commit: Commit) -> str:
    scope = f"**{commit.scope}**: " if commit.scope else ""
    return f"- {scope}{commit.description.replace(_DOUBLE_DASH, ': ')}"


def render_section(title: str, commits: list[Commit]) -> str:
    """Render one release (or the unreleased commits) as a markdown section, newest commit first.

    The groups are bold labels rather than headings: every release repeats them, and a repeated heading
    makes GitHub number its anchors (docs/invariants.md, "Unique Markdown Headings").
    """
    lines = [f"## {title}", ""]
    groups = [(BREAKING_HEADING, [commit for commit in commits if commit.breaking])]
    groups += [(heading, [c for c in commits if c.type == kind and not c.breaking]) for kind, heading in SECTIONS]
    listed = False
    for heading, entries in groups:
        rendered = list(dict.fromkeys(_entry(commit) for commit in entries if not is_low_information(commit)))
        if rendered:
            lines += [f"**{heading}**", "", *rendered, ""]
            listed = True
    if not listed:
        lines += ["No user-facing changes.", ""]
    return "\n".join(lines)


def render_changelog(releases: list[tuple[str, list[Commit]]]) -> str:
    """Render the whole file; ``releases`` is newest first, each a (section title, commits) pair."""
    header = (
        "# Changelog\n\n"
        "Generated from the conventional commits by `make changelog` (scripts/changelog.py); do not edit by hand.\n"
        "Lists features, fixes and breaking changes; the full history is `git log`.\n\n"
    )
    return header + "\n".join(render_section(title, commits) for title, commits in releases).rstrip() + "\n"


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, encoding="utf-8", check=False)
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout


def release_tags(repo: Path) -> list[tuple[str, Version]]:
    """Every ``vX.Y.Z`` tag, oldest version first."""
    tags = []
    for name in _git(repo, "tag", "--list", "v*").split():
        match = _TAG_RE.fullmatch(name)
        if match:
            tags.append((name, (int(match[1]), int(match[2]), int(match[3]))))
    return sorted(tags, key=lambda tag: tag[1])


def commits_between(repo: Path, start: str | None, end: str) -> list[Commit]:
    """Conventional commits in ``start..end`` (all of ``end``'s history when start is None), newest first."""
    revision = f"{start}..{end}" if start else end
    log = _git(repo, "log", "--no-merges", f"--format=%s{_FIELD}%b{_RECORD}", revision)
    commits = []
    for record in log.split(_RECORD):
        subject, _, body = record.strip("\n").partition(_FIELD)
        commit = parse_commit(subject, body)
        if commit is not None:
            commits.append(commit)
    return commits


def _tag_date(repo: Path, tag: str) -> str:
    """The tag's creation date: an annotated tag's own date, a lightweight tag's commit date."""
    return _git(repo, "for-each-ref", "--format=%(creatordate:short)", f"refs/tags/{tag}").strip()


def _parse_version(text: str) -> Version | None:
    match = _RELEASE_RE.fullmatch(text)
    return (int(match[1]), int(match[2]), int(match[3])) if match else None


def pending_release(changelog_text: str, latest_tag: Version | None) -> tuple[str, str] | None:
    """The (version, date) of the file's newest release heading when no tag for it exists yet."""
    match = _RELEASE_HEADING_RE.search(changelog_text)
    if match is None:
        return None
    version = _parse_version(match["version"])
    if version is None or (latest_tag is not None and version <= latest_tag):
        return None
    return match["version"], match["date"]


def build_releases(repo: Path, release: str | None, date: str) -> list[tuple[str, list[Commit]]]:
    tags = release_tags(repo)
    releases = []
    previous: str | None = None
    for name, version in tags:
        releases.append((f"{format_version(version)} ({_tag_date(repo, name)})", commits_between(repo, previous, name)))
        previous = name
    unreleased = commits_between(repo, previous, "HEAD")
    if release is not None:
        releases.append((f"{release} ({date})", unreleased))
    elif unreleased:
        releases.append(("Unreleased", unreleased))
    return list(reversed(releases))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Changelog and next release version from conventional commits.")
    parser.add_argument("--repo", type=Path, default=Path.cwd(), help="git repository (default: current directory)")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("next-version", help="print the next release version the commits call for")
    changelog = commands.add_parser("changelog", help="write CHANGELOG.md")
    changelog.add_argument("--release", help="title the unreleased commits as this version (when cutting a release)")
    changelog.add_argument("--date", default=datetime.date.today().isoformat(), help="release date for --release")
    changelog.add_argument("--output", type=Path, default=Path("CHANGELOG.md"), help="file to write")
    args = parser.parse_args(argv)

    release: Version | None = None
    if args.command == "changelog" and args.release is not None:
        release = _parse_version(args.release)
        if release is None:
            parser.error(f"--release must be X.Y.Z, got {args.release!r}")

    try:
        tags = release_tags(args.repo)
        latest_tag, latest = tags[-1] if tags else (None, None)
        if args.command == "next-version":
            commits = commits_between(args.repo, latest_tag, "HEAD")
            if latest_tag is not None and not commits:
                print(f"changelog: no conventional commits since {latest_tag}; nothing to release", file=sys.stderr)
                return 1
            print(format_version(next_version(latest, commits)))
            return 0

        if release is not None and latest is not None and release <= latest:
            parser.error(f"--release {args.release} must be newer than the latest tag {latest_tag}")
        output = args.output if args.output.is_absolute() else args.repo / args.output
        title, date = args.release, args.date
        if title is None and output.is_file():
            pending = pending_release(output.read_text(encoding="utf-8"), latest)
            if pending is not None:
                title, date = pending
        releases = build_releases(args.repo, title, date)
        output.write_text(render_changelog(releases), encoding="utf-8")
    except (RuntimeError, OSError, UnicodeDecodeError) as exc:
        print(f"changelog: {exc}", file=sys.stderr)
        return 1
    print(f"changelog: wrote {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
