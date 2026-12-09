"""Queue service: priority-sorted open issues from the task adapter."""

from __future__ import annotations

import time
from collections.abc import Awaitable, Collection
from dataclasses import dataclass
from datetime import datetime
from itertools import takewhile
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

from sqlalchemy.exc import SQLAlchemyError

from sova.adapters.base import Task, TaskState
from sova.adapters.milestone import extract_phase_order
from sova.config.loader import load_config
from sova.db.session import get_session
from sova.utils.formatting import as_utc, iso_utc
from sova.utils.logging import get_logger
from sova.work.state import state_color, state_label

if TYPE_CHECKING:
    from sova.config.models import ProjectConfig

log = get_logger(component="dashboard.queue")

# Priority mapping (lower = higher priority), same as scheduler
_STATE_PRIORITY: dict[TaskState, int] = {
    TaskState.IN_REVIEW: -1,
    TaskState.RESEARCHED: 0,
    TaskState.IN_PROGRESS: 1,
    TaskState.TRIAGED: 2,
    TaskState.BACKLOG: 3,
    TaskState.NEEDS_SPEC: 4,
    TaskState.HUMAN_ONLY: 5,
}

_ACTIONABLE_STATES = frozenset(
    {
        TaskState.BACKLOG,
        TaskState.TRIAGED,
        TaskState.RESEARCHED,
        TaskState.IN_PROGRESS,
        TaskState.IN_REVIEW,
        TaskState.NEEDS_SPEC,
        TaskState.HUMAN_ONLY,
    }
)

VALID_STATES_FOR_ACTION: dict[str, frozenset[TaskState]] = {
    "triage": frozenset({TaskState.BACKLOG}),
    "harden": frozenset({TaskState.BACKLOG, TaskState.TRIAGED, TaskState.NEEDS_SPEC}),
    "run": frozenset({TaskState.RESEARCHED, TaskState.IN_PROGRESS}),
}

# Recommended action per state (RESEARCHED resolved dynamically based on spec status)
_RECOMMENDED_ACTION: dict[TaskState, str] = {
    TaskState.BACKLOG: "triage",
    TaskState.TRIAGED: "research",
    TaskState.RESEARCHED: "review_spec",
    TaskState.IN_PROGRESS: "resume",
    TaskState.IN_REVIEW: "review",
    TaskState.NEEDS_SPEC: "harden",
    TaskState.HUMAN_ONLY: "triage",
}


def _milestone_badge(milestone: str) -> str:
    """Extract short badge label from milestone title (e.g. 'P3: v0.1 ...' -> 'P3')."""
    if not milestone:
        return "--"
    return milestone.split(":")[0].strip()[:8]


_QUEUE_CACHE_TTL = 120  # seconds
# Caches only the adapter's sorted task list (the GitHub/Jira round trip). The
# local enrichment (last_run from the DB, spec_status from spec files) is
# rebuilt on every call: baking it into the cached entry hid a just-finished
# run's status (e.g. awaiting_approval) for up to the full TTL (#1149).
_queue_cache: dict[str, tuple[float, list[Task]]] = {}
# Per-key generation counter, bumped on every invalidation and never reset.
# A fetch in flight when invalidation fires can still land afterward; it
# compares its captured generation before caching so it can't resurrect the
# pre-invalidation result and undo the invalidation for the rest of the TTL.
_queue_cache_generation: dict[str, int] = {}


def _queue_cache_key(project_dir: Path | None) -> str:
    """The key of a project's entries in the queue caches: the path as the caller passed it, "" for none."""
    return str(project_dir) if project_dir is not None else ""


@dataclass(frozen=True)
class _TaskRead:
    """The adapter's actionable tasks, and whether the tracker read failed (the list is then empty, not known empty)."""

    tasks: list[Task]
    failed: bool = False


def invalidate_queue_cache(project_dir: Path) -> None:
    """Drop the cached task list for a project so the next call refetches it.

    Called when an agent finishes, since an agent often changes the labels the
    queue's states come from. Cache keys are whatever path the caller passed
    (or "" when none), while agents carry a resolved path, so entries are
    matched by resolved path and the "" single-project entry is always dropped.
    """
    target = project_dir.resolve()
    keys = set(_queue_cache) | set(_queue_cache_generation)
    for key in keys:
        if key:
            try:
                if Path(key).resolve() != target:
                    continue
            except (OSError, RuntimeError):
                continue
        _queue_cache.pop(key, None)
        _queue_cache_generation[key] = _queue_cache_generation.get(key, 0) + 1


async def get_priority_queue(
    project_dir: Path | None = None,
    *,
    open_prs: Awaitable[list[dict] | None] | None = None,
    cfg: ProjectConfig | None = None,
) -> list[dict]:
    """Fetch open issues and return a priority-sorted queue.

    Uses the GitHub adapter via the project's SOVA config.
    Returns a list of dicts with: priority, issue, title, state, action, labels, url, last_run.
    The adapter's task list is cached for 120 seconds per project to reduce API
    calls; last_run and spec_status are local reads, refreshed on every call.
    ``open_prs`` is an open-PR fetch the caller already started (``None`` result: it failed); without
    it the queue reads the cached open-PR list itself, and only when a run carries a PR number.
    ``cfg`` is the config the caller already loaded; without it the queue loads its own, and only when
    a run carries a PR number.
    """
    actionable = await _get_actionable_tasks(project_dir)
    if not actionable:
        return []

    queued = {t.id for t in actionable}
    fetched_runs = await _get_last_runs_by_issue(project_dir, queued)
    last_runs = {issue: run for issue, run in (fetched_runs or {}).items() if issue in queued}
    await _drop_closed_pr_numbers(last_runs, project_dir, open_prs, cfg)

    queue = []
    for t in actionable:
        priority = _STATE_PRIORITY.get(t.state, 99)
        phase_order = extract_phase_order(t.milestone)
        queue.append(
            {
                "issue": t.id,
                "title": t.title,
                "state": t.state.value,
                "state_label": state_label(t.state.value),
                "state_color": state_color(t.state.value),
                "priority": priority,
                "priority_label": _milestone_badge(t.milestone),
                "issue_priority": t.priority.value,
                "phase_order": phase_order,
                "action": _RECOMMENDED_ACTION.get(t.state, "triage"),
                # Copied, not aliased: t.labels/assignees/components are the
                # cached Task's own lists, and a caller mutating the queue
                # result in place would otherwise corrupt later cache hits.
                "labels": list(t.labels),
                "url": t.url,
                "last_run": last_runs.get(t.id),
                # The run history could not be read, so a None last_run says nothing about whether SOVA ran.
                "runs_unknown": fetched_runs is None,
                "created_at": t.metadata.get("created_at", ""),
                "assignees": list(t.assignees),
                "issue_type": t.issue_type,
                "jira_status": t.metadata.get("status", ""),
                "jira_priority": t.metadata.get("jira_priority", ""),
                "jira_key": t.metadata.get("key", ""),
                "story_points": t.story_points,
                "sprint": t.sprint,
                "components": list(t.components),
                "updated_at": t.metadata.get("updated_at", ""),
            }
        )

    await _enrich_spec_status(queue, project_dir)
    return queue


class QueuePage(TypedDict):
    """``GET /queue``: one page of the queue, and whether the limit left matching issues out.

    No ``total`` count: the list views carry no pagination envelope, so a cut page says only that it was cut.
    """

    queue: list[dict]
    truncated: bool


def page_queue(items: list[dict], *, limit: int, since: datetime | None = None) -> QueuePage:
    """The first ``limit`` queue items in queue order, keeping only issues created at or after ``since``.

    Applied to the built queue, after each issue's run history is reduced to its latest run, so a limit never
    drops an issue's latest run. With ``since``, an issue whose creation time is unknown is left out. A page the
    limit cut says so (``truncated``) instead of passing for the whole queue.
    """
    if since is not None:
        cutoff = as_utc(since)
        items = [item for item in items if (created := _parse_created_at(item.get("created_at"))) and created >= cutoff]
    page = items[:limit]
    return {"queue": page, "truncated": len(page) < len(items)}


def _parse_created_at(value: object) -> datetime | None:
    """A tracker's ISO 8601 creation time as an aware UTC datetime, or None when absent or unreadable."""
    if not isinstance(value, str) or not value:
        return None
    try:
        return as_utc(datetime.fromisoformat(value))
    except ValueError:
        return None


async def _get_actionable_tasks(project_dir: Path | None) -> list[Task]:
    """Return the priority-sorted actionable tasks from the adapter, cached per project (empty when unreadable)."""
    return (await _read_actionable_tasks(project_dir)).tasks


async def untriaged_issues(project_dir: Path | None) -> list[dict] | None:
    """The queue's backlog issues in queue order, as ``{issue, title}``, or None when the tracker could not be read.

    Reads only the cached adapter list (no run history, PR or spec lookups), so the Work page's Triage all count
    stays cheap to refresh. None is not an empty backlog: nothing could be read.
    """
    read = await _read_actionable_tasks(project_dir)
    if read.failed:
        return None
    return [{"issue": t.id, "title": t.title} for t in read.tasks if t.state == TaskState.BACKLOG]


async def _read_actionable_tasks(project_dir: Path | None) -> _TaskRead:
    """Read the actionable tasks (cached per project), returning the failure with them rather than in module state."""
    cache_key = _queue_cache_key(project_dir)
    now = time.monotonic()
    cached = _queue_cache.get(cache_key)
    if cached and (now - cached[0]) < _QUEUE_CACHE_TTL:
        return _TaskRead(cached[1])
    # setdefault, not get: the key must exist in the dict *before* the await
    # below so a concurrent invalidate_queue_cache() can see and bump it.
    generation = _queue_cache_generation.setdefault(cache_key, 0)

    from sova.adapters import create_adapter

    try:
        cfg = load_config(project_dir)
    except Exception:  # noqa: BLE001 (queue is empty rather than broken when config cannot be loaded)
        log.debug("queue.config_load_failed", exc_info=True)
        return _TaskRead([], failed=True)

    if cfg.task_source.type == "github" and not cfg.github_repo:
        # No repository to read: the empty queue says nothing about the tracker.
        return _TaskRead([], failed=True)

    from sova.adapters.base import TaskFilters

    try:
        adapter = create_adapter(cfg)
        tasks = await adapter.list_tasks(TaskFilters(paginate=True))
    except Exception as e:  # noqa: BLE001 (adapter construction and task listing each fail differently)
        log.warning("queue.fetch_tasks_failed", error=str(e), exc_info=True)
        _queue_cache.pop(cache_key, None)
        return _TaskRead([], failed=True)

    from sova.supervisor.github_quota import get_github_quota_tracker

    if not tasks and get_github_quota_tracker(cfg.github_user).should_skip():
        log.warning("queue.empty_due_to_rate_limit")
        _queue_cache.pop(cache_key, None)
        return _TaskRead([], failed=True)

    actionable = [t for t in tasks if t.state in _ACTIONABLE_STATES]
    actionable.sort(
        key=lambda t: (
            _STATE_PRIORITY.get(t.state, 99),
            extract_phase_order(t.milestone),
            t.priority.rank,
            t.metadata.get("created_at", "9999"),
        )
    )

    # Only cache if no invalidation landed while this fetch was in flight;
    # otherwise the fetch predates the invalidation trigger and caching it
    # would resurrect stale data for the rest of the TTL.
    if _queue_cache_generation.get(cache_key, 0) == generation:
        _queue_cache[cache_key] = (time.monotonic(), actionable)
    return _TaskRead(actionable)


async def _enrich_spec_status(queue: list[dict], project_dir: Path | None) -> None:
    """Add spec_status and resolve action for RESEARCHED issues.

    Reads spec files to determine approval state. Updates the action
    field so RESEARCHED issues with an approved spec show "develop"
    while those with a draft spec show "review_spec".

    Runs synchronous file I/O via asyncio.to_thread to avoid blocking
    the event loop.
    """
    import asyncio

    def _enrich_sync() -> None:
        from sova.core.spec_utils import read_spec

        for item in queue:
            if item["state"] != "researched":
                item["spec_status"] = None
                continue

            try:
                spec = read_spec(item["issue"], project_dir=project_dir)
            except (OSError, ValueError):
                log.warning("Failed to read spec for issue %s", item["issue"], exc_info=True)
                item["spec_status"] = "missing"
                item["action"] = "develop"
                continue

            if spec is None:
                item["spec_status"] = "missing"
                item["action"] = "develop"
            else:
                item["spec_status"] = spec.get("status", "draft")
                if item["spec_status"] == "approved":
                    item["action"] = "develop"
                else:
                    item["action"] = "review_spec"

    await asyncio.to_thread(_enrich_sync)


# Issues bound per IN (...) clause: well under SQLite's 999 bound-variable cap on builds older than 3.32.
_ISSUE_SCOPE_CHUNK = 400


async def _get_last_runs_by_issue(
    project_dir: Path | None, issues: Collection[str] | None = None
) -> dict[str, dict] | None:
    """Get the most recent TaskRun for each issue number, or None when the run history cannot be read.

    Uses a subquery to find max(id) per issue, avoiding loading all rows: the reduction to each issue's latest
    run happens in the query, so no bound can swap an issue's newest run for a stale one. ``issues`` bounds the read
    to those issues (the queue's own), so it grows with the queue rather than with the whole run history; it is
    bound in chunks of ``_ISSUE_SCOPE_CHUNK`` so a large queue stays under SQLite's bound-variable cap.
    Also collects the PR numbers of ALL the issue's runs (reviewer runs often lack it) as
    ``pr_candidates``: the run's own first, then the rest highest first. ``pr_number`` is the first
    of them until ``_drop_closed_pr_numbers()`` skips the ones the open-PR list proves closed.
    """
    try:
        from sqlalchemy import func, select

        from sova.db.models import TaskRun

        if issues is None:
            scopes: list[list] = [[]]
        else:
            ordered = sorted(set(issues))
            scopes = [
                [TaskRun.issue_number.in_(ordered[i : i + _ISSUE_SCOPE_CHUNK])]
                for i in range(0, len(ordered), _ISSUE_SCOPE_CHUNK)
            ]
        runs: list[TaskRun] = []
        prs_by_issue: dict[str, list[int]] = {}
        async with await get_session(project_dir=project_dir) as session:
            async with session.begin():
                # Each issue falls in exactly one chunk, so the chunks' results merge without overlap.
                for scope in scopes:
                    latest_ids = (
                        select(func.max(TaskRun.id).label("max_id"))
                        .where(*scope)
                        .group_by(TaskRun.issue_number)
                        .subquery()
                    )
                    stmt = select(TaskRun).where(TaskRun.id.in_(select(latest_ids.c.max_id)))
                    runs.extend((await session.execute(stmt)).scalars().all())

                    pr_stmt = (
                        select(TaskRun.issue_number, TaskRun.pr_number)
                        .where(TaskRun.pr_number.isnot(None), *scope)
                        .distinct()
                    )
                    for row in await session.execute(pr_stmt):
                        prs_by_issue.setdefault(row.issue_number, []).append(row.pr_number)

        last_runs = {}
        for r in runs:
            others = sorted((pr for pr in prs_by_issue.get(r.issue_number, []) if pr != r.pr_number), reverse=True)
            candidates = [r.pr_number, *others] if r.pr_number else others
            last_runs[r.issue_number] = {
                "id": r.id,
                "status": r.status,
                "role": r.role,
                "pr_number": candidates[0] if candidates else None,
                "pr_candidates": candidates,
                "ended_at": iso_utc(r.ended_at),
                "started_at": iso_utc(r.started_at),
            }
        return last_runs
    except (OSError, RuntimeError, SQLAlchemyError):
        log.debug("Failed to fetch last runs for queue enrichment", exc_info=True)
        return None


_MAX_PR_CANDIDATES_PER_ISSUE = 3  # bounds the direct lookups a queue poll can make for an issue's PR history


async def _fetch_open_prs(project_dir: Path | None, open_prs: Awaitable[list[dict] | None] | None) -> list[dict] | None:
    """Await the caller's open-PR listing, or fetch it; ``None`` when the fetch failed (open state unknown)."""
    if open_prs is not None:
        return await open_prs
    from sova.runs.pool import get_default_project_dir
    from sova.work.pr_state import list_open_prs_with_state

    try:
        return await list_open_prs_with_state(
            project_dir, raise_on_error=True, default_project_dir=get_default_project_dir()
        )
    except Exception:  # noqa: BLE001 (a failed listing leaves the open state unknown, never "all closed")
        log.warning("queue.open_prs_failed", exc_info=True)
        return None


async def _drop_closed_pr_numbers(
    last_runs: dict[str, dict],
    project_dir: Path | None,
    open_prs: Awaitable[list[dict] | None] | None,
    cfg: ProjectConfig | None = None,
) -> None:
    """Point each run's ``pr_number`` at its first candidate the open-PR list does not prove closed.

    Settled from the cached open-PR list; ``confirm_open_pr_numbers()`` looks up only a PR newer than
    that list. When the open state is unknown (failed fetch, truncated list, no repo) every run keeps
    its own PR or the issue's highest one, as before. A run left with no PR gets ``closed_pr_number``, its
    first candidate, so a run that never had a PR stays distinguishable. Removes ``pr_candidates`` from every
    run. Only the newest ``_MAX_PR_CANDIDATES_PER_ISSUE`` candidates of each (queued) issue are considered.
    """
    candidates_by_issue = {
        issue: run.pop("pr_candidates", [])[:_MAX_PR_CANDIDATES_PER_ISSUE] for issue, run in last_runs.items()
    }
    if not any(candidates_by_issue.values()):
        return

    from sova.work.pr_state import confirm_open_pr_numbers, known_open_pr_numbers

    if cfg is None:
        try:
            cfg = load_config(project_dir)
        except Exception:  # noqa: BLE001 (keeps every PR number, as when the open state is unknown)
            log.debug("queue.config_load_failed", exc_info=True)
            return
    if not cfg.github_repo:
        return
    listed = known_open_pr_numbers(await _fetch_open_prs(project_dir, open_prs), cfg)
    if listed is None:
        return
    # A candidate after one the list shows open can never be chosen, so it is never looked up.
    reachable = [pr for prs in candidates_by_issue.values() for pr in takewhile(lambda p: p not in listed, prs)]
    open_numbers = await confirm_open_pr_numbers(listed, reachable, cfg)

    for issue, candidates in candidates_by_issue.items():
        run = last_runs[issue]
        current = next((pr for pr in candidates if pr in open_numbers), None)
        if current != run["pr_number"]:
            log.debug("queue.closed_pr_number_dropped", issue=issue, pr=run["pr_number"], current=current)
            run["pr_number"] = current
        if current is None and candidates:
            run["closed_pr_number"] = candidates[0]
