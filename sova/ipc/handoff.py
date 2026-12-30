"""Handoff protocol for inter-agent context passing.

Agents are ephemeral: they spawn, work, write a handoff, and die.
The handoff carries enough context for a fresh agent to pick up
without re-reading the entire codebase.

Two handoff types:
- AgentHandoff: DB-backed, used by orchestrator/scheduler for history.
- DashboardHandoff: file-based, used by dashboard for actionable UI panels.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, ValidationError

from sova.db.models import TaskRun
from sova.db.session import get_session
from sova.utils.dedup_log import (
    FileVersion,
    file_version,
    forget,
    forget_unless_unchanged,
    prune_directory,
    warn_once_per_version,
)
from sova.utils.files import write_text_atomic
from sova.utils.logging import get_logger

if TYPE_CHECKING:
    from collections.abc import Iterable

log = get_logger(component="ipc.handoff")

_PER_ISSUE_GLOB = "handoff-*.json"


# ---------------------------------------------------------------------------
# Action model (used by dashboard handoff panels)
# ---------------------------------------------------------------------------


class HandoffAction(BaseModel):
    """A single action button rendered in the dashboard handoff panel."""

    id: str
    label: str
    description: str = ""
    style: Literal["approve", "neutral", "danger"] = "neutral"
    mode: Literal["agent", "claude-command", "shell", "dashboard-only"] = "claude-command"
    command: str = ""
    args: dict = Field(default_factory=dict)
    auto_execute: bool = False


# ---------------------------------------------------------------------------
# Dashboard handoff (file-based, for actionable UI)
# ---------------------------------------------------------------------------


class DashboardHandoff(BaseModel):
    """Handoff written to disk for dashboard action panels.

    This is the file-based handoff that the dashboard polls and renders
    as action buttons. Separate from the DB-backed AgentHandoff which
    stores history for the orchestrator.
    """

    id: str = Field(default_factory=lambda: str(uuid4()))
    source: str
    status: Literal["awaiting_action", "completed", "failed"]
    issue: str = ""
    pr_number: int | None = None
    branch: str = ""
    summary: str
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    details: dict = Field(default_factory=dict)
    next_actions: list[HandoffAction] = Field(default_factory=list)


_SAFE_ISSUE_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def handoff_filename(issue: str | None) -> str:
    """Return the handoff filename for an issue, or the legacy name."""
    if issue:
        safe = issue.lstrip("#").strip()
        if safe and _SAFE_ISSUE_RE.fullmatch(safe):
            return f"handoff-{safe}.json"
        if safe:
            log.warning("handoff_file.invalid_issue", issue=issue)
    return "handoff.json"


def pr_handoff_filename(pr_number: int) -> str:
    """The file a command's closing summary goes to for a PR with no issue."""
    return f"handoff-pr-{pr_number}.json"


def normalize_issue(issue: object) -> str:
    """An issue ref as handoffs are matched by it, without its ``#`` and surrounding space; "" for none."""
    return str(issue or "").strip().lstrip("#").strip()


def _named_pr(data: dict[str, Any]) -> str:
    """The PR a handoff names, as text (an older file may hold ``"7"`` instead of ``7``); "" for none."""
    return str(data.get("pr_number") or "")


def is_handoff_of(data: dict[str, Any], *, issue: str, pr_number: int) -> bool:
    """Whether *data* is *issue*'s handoff for PR *pr_number* or, with an empty issue, that PR's naming no issue.

    With an issue, a handoff naming no PR matches too. Without one only the PR says whose it is, because every
    issue-less handoff may share the legacy file.
    """
    if normalize_issue(data.get("issue")) != normalize_issue(issue):
        return False
    named = _named_pr(data)
    return named == str(pr_number) or bool(normalize_issue(issue) and not named)


def _control_dir(project_dir: Path) -> Path:
    return project_dir / ".claude" / "agent-control"


def write_handoff_file(project_dir: Path, handoff: DashboardHandoff) -> Path:
    """Write a DashboardHandoff to a per-issue file in agent-control."""
    cdir = _control_dir(project_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    filename = handoff_filename(handoff.issue)
    if filename == "handoff.json":
        log.warning("handoff_file.no_issue", source=handoff.source)
    path = cdir / filename
    # Atomic, not write_text(): the dashboard polls these files every few seconds, and a read
    # that caught a truncated file would report a healthy handoff as unreadable.
    write_text_atomic(path, json.dumps(handoff.model_dump(), indent=2))
    log.info("handoff_file.written", path=str(path), source=handoff.source, issue=handoff.issue)
    return path


class UnreadableHandoffError(ValueError):
    """A handoff file exists but holds no valid handoff, which must not read as "no handoff"."""


def _parse_present(path: Path) -> DashboardHandoff | None:
    """Parse *path*. None only when it is gone by now: the auto-handoff may clear it at any time."""
    parsed = _parse_handoff(path)
    if parsed is None and path.exists():
        raise UnreadableHandoffError(f"Unreadable handoff file {path.name}")
    return parsed


def read_handoff_file(project_dir: Path, issue: str | None = None) -> DashboardHandoff | None:
    """Read a DashboardHandoff for a specific issue, or the most recent one. None when there is none.

    With issue: reads handoff-{issue}.json directly.
    Without issue: finds the most recently modified per-issue file,
    falling back to the legacy handoff.json.

    Raises :class:`UnreadableHandoffError` when that file is there but cannot be used. An unreadable legacy file
    never counts for an issue: the runs without one share it, so it does not say whose handoff it was.
    """
    cdir = _control_dir(project_dir)
    if not cdir.exists():
        return None

    if issue:
        path = cdir / handoff_filename(issue)
        if not path.exists():
            legacy = cdir / "handoff.json"
            if legacy.exists():
                parsed = _parse_handoff(legacy)
                if parsed and parsed.issue == issue:
                    return parsed
            return None
        return _parse_present(path)

    candidates = list(cdir.glob(_PER_ISSUE_GLOB))
    legacy = cdir / "handoff.json"
    if legacy.exists():
        candidates.append(legacy)
    if not candidates:
        return None

    # A candidate can be cleared between the glob and here (the auto-handoff clears a handoff before it
    # spawns the next agent), so a vanished file drops out instead of raising from stat().
    versions = [(version[0], p) for p in candidates if (version := file_version(p)) is not None]
    if not versions:
        return None
    newest = max(versions, key=lambda item: item[0])[1]
    return _parse_present(newest)


def handoff_findings(handoff: DashboardHandoff) -> list[dict]:
    """The reviewer findings a handoff carries: ``pending_findings``, or the legacy ``findings`` key.

    The legacy key is read only when ``pending_findings`` is absent or None: an explicitly empty pending list means
    nothing is pending, never "fall back to the older list".
    """
    found = handoff.details.get("pending_findings")
    if found is None:
        found = handoff.details.get("findings")
    return [item for item in found if isinstance(item, dict)] if isinstance(found, list) else []


def read_pr_handoff(
    project_dir: Path, pr_number: int, *, sources: Iterable[str] | None = None
) -> DashboardHandoff | None:
    """The most recently written handoff file that names *pr_number* (and, with *sources*, that one of those
    roles wrote), or None.

    For a caller that knows the PR but not the issue (``sova finish-address``): a handoff for another PR, or one
    naming no PR, is never read as this PR's. *sources* lets a reader of the reviewer's findings skip a newer
    handoff another role wrote for the same PR (the developer's, after an address cycle) and keep looking.
    """
    cdir = _control_dir(project_dir)
    if not cdir.exists():
        return None
    candidates = [*cdir.glob(_PER_ISSUE_GLOB), cdir / "handoff.json"]
    versions = [(version[0], p) for p in candidates if (version := file_version(p)) is not None]
    wanted = set(sources or ())
    for _, path in sorted(versions, key=lambda item: item[0], reverse=True):
        handoff = _parse_handoff(path)
        if handoff is None or handoff.pr_number != pr_number:
            continue
        if sources is None or handoff.source in wanted:
            return handoff
    return None


def read_owned_handoff(
    project_dir: Path, issue: str | None, *, pr_number: int | None = None
) -> tuple[DashboardHandoff, dict[str, Any]] | None:
    """Read the handoff *issue* owns, with the raw file contents that identify that version of it.

    With an issue: its own file, or the legacy ``handoff.json`` when that names the issue, as
    ``read_handoff_file()`` does. Without one: only the legacy ``handoff.json``, and only while it names no
    issue and carries *pr_number*. Every PR-only handoff shares that one file, so a PR-only run for PR 7 must not
    read, run and clear the handoff PR 9's run wrote. Unlike ``read_handoff_file(issue=None)`` this never falls
    through to the newest per-issue file, so an issue-less run cannot act on, or clear, another issue's handoff.
    The raw dict lets a caller clear exactly this version later and leave a replacement written in the meantime
    pending.
    """
    cdir = _control_dir(project_dir)
    key = normalize_issue(issue)
    own = cdir / handoff_filename(key or None)
    if key and own.name != "handoff.json" and own.exists():
        return _parse_handoff_with_data(own)
    legacy = cdir / "handoff.json"
    parsed = _parse_handoff_with_data(legacy) if legacy.exists() else None
    if parsed is None or normalize_issue(parsed[0].issue) != key:
        return None
    if not key and parsed[0].pr_number != pr_number:
        return None
    return parsed


class ClosingSummaryError(ValueError):
    """The closing summary could not be recorded (a bad argument, or a file that belongs to another issue or PR)."""


# The details key naming the command that wrote the closing summary. A command's summary is the run's result, so
# the run history prefers it over per-run counters an earlier pipeline run left in the same merged file.
SUMMARY_SOURCE_KEY = "summary_source"
COMMAND_SOURCE_PREFIX = "command:"


def _closing_handoff_path(cdir: Path, issue: str, pr_number: int) -> Path:
    """The file a command's closing summary goes to: the issue's file, else one keyed by the PR.

    A PR with no issue (a Dependabot merge) gets its own ``handoff-pr-<n>.json``: the shared legacy file would hold
    whichever PR wrote it last, and every later no-issue PR would be refused for it.
    """
    return cdir / (handoff_filename(issue) if issue else pr_handoff_filename(pr_number))


def _closing_handoff_data(cdir: Path, path: Path, source: str, issue: str, pr_number: int) -> dict:
    """The handoff data a closing summary merges into: the keyed file, this run's legacy file, else a fresh one."""
    data = _read_json_object(path)
    if data is not None:
        return data
    # A handoff written before the keyed file existed: keep its next actions when it is this run's.
    legacy = _read_json_object(cdir / "handoff.json")
    if legacy is not None and is_handoff_of(legacy, issue=issue, pr_number=pr_number):
        return legacy
    return {"source": source, "status": "completed", "issue": issue, "pr_number": pr_number}


def _mark_completed(data: dict[str, Any]) -> None:
    data["status"] = "completed"
    data["next_actions"] = []


def _complete_legacy_handoff(cdir: Path, issue: str, pr_number: int) -> None:
    """Complete the merged PR's handoff in the legacy file: the keyed file starts as a copy, so both are listed."""
    path = cdir / "handoff.json"
    legacy = _read_json_object(path)
    if legacy is None or legacy.get("status") != "awaiting_action":
        return
    if not is_handoff_of(legacy, issue=issue, pr_number=pr_number):
        return
    _mark_completed(legacy)
    write_text_atomic(path, json.dumps(legacy, indent=2))


def record_closing_summary(
    project_dir: Path,
    *,
    source: str,
    issue: str,
    pr_number: int,
    summary: str,
    merged: bool | None = None,
) -> Path:
    """Merge a command's closing one-line ``summary`` into its handoff file, creating one when there is none.

    The run history shows ``details.summary`` as the run's result, and ``details.merged`` (when given) says whether
    an Integrate run merged. The file keeps everything else it holds (``next_actions``, ``status``, the reviewer's
    findings), so a next action already there survives, unless *merged* is true: nothing is left to act on then, so
    the handoff becomes ``completed`` with no next actions, unless the issue's file names another PR: that one
    takes ``details.summary`` only, keeps its own top-level ``summary``, and a warning is logged. A keyed file may
    start from the legacy ``handoff.json`` when ``is_handoff_of()`` this target. Raises
    ``ClosingSummaryError`` for a bad argument or a file that belongs to another issue or PR.
    """
    issue = normalize_issue(issue)
    if issue and not _SAFE_ISSUE_RE.fullmatch(issue):
        raise ClosingSummaryError(f"Closing summary not recorded: {issue!r} is not an issue number or key")
    if pr_number <= 0:
        raise ClosingSummaryError(f"Closing summary not recorded: {pr_number} is not a PR number")
    summary = " ".join(summary.split())
    if not summary:
        raise ClosingSummaryError("Closing summary not recorded: the summary is empty")

    cdir = _control_dir(project_dir)
    path = _closing_handoff_path(cdir, issue, pr_number)
    data = _closing_handoff_data(cdir, path, source, issue, pr_number)
    if normalize_issue(data.get("issue")) != issue:
        raise ClosingSummaryError("Closing summary not recorded: the handoff file belongs to another issue")
    other_pr = _named_pr(data) not in ("", str(pr_number))
    if other_pr and not issue:
        raise ClosingSummaryError("Closing summary not recorded: the handoff file belongs to another PR")

    earlier = data.get("details")
    details = {**(earlier if isinstance(earlier, dict) else {}), "summary": summary, SUMMARY_SOURCE_KEY: source}
    # An issue's file may name a later PR of that issue: its actions stay pending, and no merged marker goes on it.
    if merged is not None and not other_pr:
        details["merged"] = merged
    # The waiting list shows the top-level summary, which stays the other PR's; the run history reads details.
    if not other_pr:
        data["summary"] = summary
    elif merged is not None:
        log.warning("handoff_file.other_pr_kept", pr_number=pr_number, named_pr=_named_pr(data), merged=merged)
    data["details"] = details
    if merged:
        if not other_pr:
            _mark_completed(data)
        # Before the keyed file: a run with no issue reads the newest file as its result.
        _complete_legacy_handoff(cdir, issue, pr_number)
    cdir.mkdir(parents=True, exist_ok=True)
    write_text_atomic(path, json.dumps(data, indent=2))
    log.info("handoff_file.closing_summary", path=str(path), source=source, issue=issue, pr_number=pr_number)
    return path


def read_all_handoff_files(project_dir: Path) -> list[DashboardHandoff]:
    """Read all active handoff files (per-issue + legacy)."""
    cdir = _control_dir(project_dir)
    if not cdir.exists():
        return []

    candidates = list(cdir.glob(_PER_ISSUE_GLOB))
    legacy = cdir / "handoff.json"
    if legacy.exists():
        candidates.append(legacy)

    prune_unreadable_warnings(cdir, candidates)

    handoffs = []
    for path in candidates:
        h = _parse_handoff(path)
        if h is not None:
            handoffs.append(h)

    handoffs.sort(key=lambda h: h.created_at, reverse=True)
    return handoffs


# resolved path -> (mtime, size) of the unreadable version already warned about
_warned_unreadable: dict[str, FileVersion] = {}


def _note_unreadable(path: Path, **fields: Any) -> None:
    """Log that *path* cannot be used as a handoff: a warning once per version, debug on repeats.

    Handoffs are read on recurring paths (the dashboard's poll, the supervisor, every
    agent exit), so one corrupt file would otherwise log a warning on every cycle. A
    new write is a new version; see ``sova.utils.dedup_log``.
    """
    warn_once_per_version(log, "handoff_file.unreadable", path, _warned_unreadable, **fields)


def _short_error(exc: Exception) -> str:
    """Describe *exc* in one short line without the file's content.

    A traceback is not logged for an unreadable handoff: a ``json.loads`` frame holds the whole file
    text and a ``ValidationError`` carries the offending input values, and handoff summaries can embed
    issue or PR text and command output. A validation error is reduced to its field locations and messages.
    """
    if isinstance(exc, ValidationError):
        detail = "; ".join(
            f"{'.'.join(str(part) for part in err['loc'])}: {err['msg']}"
            for err in exc.errors(include_url=False, include_input=False, include_context=False)
        )
    else:
        detail = str(exc)
    return f"{type(exc).__name__}: {detail}"[:200]


def _read_json_object(path: Path) -> dict[str, Any] | None:
    """Parse *path* as a JSON object, or log it as unreadable and return None.

    A file that is valid JSON but not an object (``[]``, ``"x"``, ``1``, ``null``) is
    unreadable too: every consumer indexes the result by key, so returning it would
    turn one corrupt file into an ``AttributeError`` for the whole poll.

    A file that vanished between a directory listing and this read is not unreadable: the
    auto-handoff clears a handoff before it spawns the next agent, so that race is normal.
    It returns None without a warning, and callers that list unreadable paths check
    ``path.exists()`` before reporting one.

    A merged PR's handoff that still awaits action (an older version's closing summary kept the status) is returned
    as ``completed`` with no next actions, for every reader alike; the file is not rewritten.
    """
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (json.JSONDecodeError, OSError, UnicodeDecodeError) as exc:
        _note_unreadable(path, error=_short_error(exc))
        return None
    if not isinstance(data, dict):
        _note_unreadable(path, reason=f"top-level JSON value is {type(data).__name__}, not an object")
        return None
    details = data.get("details")
    if data.get("status") == "awaiting_action" and isinstance(details, dict) and details.get("merged") is True:
        _mark_completed(data)
    return data


def read_handoff_json(path: Path) -> dict[str, Any] | None:
    """Read a handoff file as a plain dict, or return None (and log once per version) when unreadable.

    This is the dashboard's reader and checks only that the file is a JSON object. It
    deliberately does not validate ``DashboardHandoff``: the dashboard renders legacy shapes
    too (an action keyed by ``action`` rather than ``id``, a file with no ``summary``).
    ``_parse_handoff()`` is the pipeline's reader and also checks the schema, so a file this
    function accepts can still be one the pipeline has warned about. A success here therefore
    drops a warned-version entry only once the file has changed since it was recorded;
    clearing the entry of the unchanged version would let the pipeline's next read warn again,
    and in the combined server process the two readers alternate on every poll.
    """
    data = _read_json_object(path)
    if data is not None:
        forget_unless_unchanged(path, _warned_unreadable)
    return data


def prune_unreadable_warnings(control_dir: Path, live: list[Path]) -> None:
    """Drop warned-version entries for files in *control_dir* that are not in *live*.

    An entry otherwise leaves only when its own path is later read successfully, so a
    corrupt handoff that was archived, cleared or deleted by hand would keep its entry
    for the life of the process.
    """
    prune_directory(control_dir, live, _warned_unreadable)


def _parse_handoff_with_data(path: Path) -> tuple[DashboardHandoff, dict[str, Any]] | None:
    data = _read_json_object(path)
    if data is None:
        return None
    try:
        handoff = DashboardHandoff.model_validate(data)
    except ValidationError as exc:
        _note_unreadable(path, error=_short_error(exc))
        return None
    forget(path, _warned_unreadable)
    return handoff, data


def _parse_handoff(path: Path) -> DashboardHandoff | None:
    parsed = _parse_handoff_with_data(path)
    return parsed[0] if parsed is not None else None


def is_schema_valid(data: dict[str, Any]) -> bool:
    """Whether *data* validates as a ``DashboardHandoff``, which is what the pipeline reader requires.

    The dashboard renders any JSON object (legacy shapes included) and uses this to report the ones
    the pipeline will skip, so that disagreement is visible instead of silent.
    """
    try:
        DashboardHandoff.model_validate(data)
    except ValidationError:
        return False
    return True


# ---------------------------------------------------------------------------
# Agent handoff (DB-backed, for orchestrator history)
# ---------------------------------------------------------------------------


class AgentHandoff(BaseModel):
    """Context passed between agent spawns."""

    # Who wrote this
    role: str
    phase: str

    # What happened
    summary: str
    key_decisions: list[str] = Field(default_factory=list)
    files_changed: list[str] = Field(default_factory=list)
    tests_added: list[str] = Field(default_factory=list)

    # What's next
    next_action: str
    pending_findings: list[dict] = Field(default_factory=list)
    addressed_findings: list[dict] = Field(default_factory=list)
    blockers: list[str] = Field(default_factory=list)
    needs_human: bool = False
    human_message: str | None = None

    # Structured metadata (finding summaries, severity breakdowns, etc.)
    metadata: dict = Field(default_factory=dict)

    # References
    pr_number: int | None = None
    branch_name: str
    commit_shas: list[str] = Field(default_factory=list)


async def write_handoff(task_run_id: int, handoff: AgentHandoff) -> None:
    """Persist a handoff to the TaskRun record."""
    async with await get_session() as session:
        task_run = await session.get(TaskRun, task_run_id)
        if task_run:
            task_run.handoff_json = handoff.model_dump()
            await session.commit()
            log.info("handoff.written", run_id=task_run_id, role=handoff.role, next_action=handoff.next_action)


async def read_handoff(task_run_id: int) -> AgentHandoff | None:
    """Read the most recent handoff from a TaskRun record."""
    async with await get_session() as session:
        task_run = await session.get(TaskRun, task_run_id)
        if not task_run or not task_run.handoff_json:
            return None
        return AgentHandoff.model_validate(task_run.handoff_json)
