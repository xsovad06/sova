"""Work item service: unified state model for the agents dashboard.

Merges four state sources (GitHub labels, PR status, handoff files, running agents)
into a single computed state per issue/PR. The task browser renders from this state
instead of computing actions independently.

Priority cascade: running agent > PR state (SOVA-verdict adjusted) > GitHub label.

Split into focused modules:
- sova/work/state.py:   state enum, constants, compute_work_item_state, actions, sort
- sova/work/verdict.py: verdict cache, verdict fetching, GitHub review parsing
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from collections.abc import Awaitable, Callable, Collection
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, NotRequired, TypedDict

from sova.adapters.base import Task, TaskState
from sova.adapters.priority import Priority
from sova.config.loader import load_config
from sova.core.ownership import assignees_are_logins, issue_owned_by_other, pr_owned_by_other
from sova.core.state import TaskStatus
from sova.dashboard.services.snapshot_service import SnapshotMeta
from sova.git.pr import PROpenState, pr_open_state_from_list
from sova.supervisor.suitability import (
    RankedTask,
    assess_suitability,
    issue_lane,
    lane_payload,
    rank_and_count_next_tasks,
    rank_next_tasks,
    suitability_payload,
)
from sova.utils.log_dedup import warn_once
from sova.utils.logging import get_logger
from sova.utils.review_markers import waiting_row_version
from sova.work.pr_state import confirm_open_pr_numbers, known_open_pr_numbers
from sova.work.state import (
    PRFacts,
    Resolution,
    WorkItemState,
    build_action,
    compute_work_item_resolution,
    describe_reason_chain,
    final_fix_pass_limit,
    get_actions,
    run_action,
    sort_items,
    state_color,
    state_label,
    waiting_on_operator,
)
from sova.work.verdict import UNRESOLVED_KEY, fetch_sova_verdicts, resolve_verdict_for_pr

if TYPE_CHECKING:
    from sova.config.models import ProjectConfig
    from sova.runs.pool import ProjectAgents
    from sova.supervisor.dependency_graph import DependencyGraph

log = get_logger(component="dashboard.work_item")


class WorkItemsApiHealth(TypedDict):
    """The tracker and network banner: ``status`` is ``ok``, ``unreachable`` or ``rate_limited``."""

    status: str
    detail: NotRequired[str]
    down_seconds: NotRequired[int]  # unreachable only
    cooldown_seconds: NotRequired[int]  # rate_limited only
    hits: NotRequired[int]  # rate_limited only


class GraphAgeMeta(TypedDict):
    """``graph_age_meta()``: how old the held dependency graph is and whether its latest rebuild failed."""

    graph_age_seconds: float
    graph_refresh_failed: bool


class WorkItemsPayload(TypedDict):
    """``get_work_items()``: the payload the work-items snapshot stores.

    An item is the open-ended row ``_build_item()`` assembles and later helpers extend (merge blockers on an
    action, for one), so it stays a plain mapping rather than a declared shape that would drop a key.
    """

    items: list[dict[str, Any]]
    running_count: int
    slots_available: int
    max_concurrent: int
    agents_running: int
    github_user: str
    owner_check_user: str
    jira_display_name: str
    api_health: WorkItemsApiHealth
    graph: GraphAgeMeta | None


class WorkItemsResponse(WorkItemsPayload):
    """``GET /agents/work-items``: the snapshot payload plus its ``snapshot`` age metadata."""

    snapshot: SnapshotMeta


# Handoff helpers -------------------------------------------------------------

_HANDOFF_STATES = frozenset({WorkItemState.SPEC_REVIEW})


def _extract_handoff_actions(handoff: dict | None, state: WorkItemState) -> list[dict]:
    if handoff and state in _HANDOFF_STATES:
        return handoff.get("next_actions", [])
    return []


def _extract_handoff_summary(handoff: dict | None, state: WorkItemState) -> str:
    if handoff and state in _HANDOFF_STATES:
        return handoff.get("summary", "")
    return ""


def _reason_chain_payload(resolution: Resolution, facts: PRFacts | None) -> list[str]:
    """Render a Resolution's reason_chain to one sentence per rule, for the item payload.

    The last sentence is the rule that matched; the client displays it and shows
    the full chain on hover. Empty when facts is None (label-only item, spec-review
    override: the ladder never ran, so there is no PR-routing decision to explain).
    """
    if facts is None:
        return []
    return describe_reason_chain(resolution.reason_chain, facts)


def _waiting_findings_payload(sova_verdict: dict | None, pr_data: dict | None) -> list[dict]:
    """What the PR's last address cycle left for the operator: the findings :func:`waiting_on_operator` still counts.

    Each row is plain text. ``ref`` and ``version`` name the finding and the question a decision is about
    (``finding_decisions``), ``answer`` is what the operator answered while no run has acted on it yet, and ``url``
    shows the finding on GitHub, or the PR itself when nothing there shows it (a reviewer handoff's entry).
    """
    if not sova_verdict or not pr_data:
        return []
    pr_url = pr_data.get("url") or ""
    return [
        {
            "ref": row["refs"][0],
            "version": waiting_row_version(sova_verdict.get("waiting_sha"), row),
            "finding": row["finding"],
            "question": row["question"],
            "answer": row["answer"],
            "url": f"{pr_url}#{row['anchor']}" if pr_url and row["anchor"] else pr_url,
        }
        for row in waiting_on_operator(sova_verdict, pr_data) or []
    ]


def _synthesize_spec_actions(issue_number: str) -> list[dict]:
    """Reconstruct spec handoff actions when the handoff file is missing."""
    return [
        {
            "id": "approve-spec",
            "label": "Approve Spec",
            "description": "Accept the spec and proceed to development",
            "style": "approve",
            "mode": "agent",
            "args": {"issue": issue_number, "role": "developer"},
        },
        {
            "id": "reject-spec",
            "label": "Reject",
            "description": "Reject spec and mark issue as needs_spec",
            "style": "danger",
            "mode": "shell",
            "args": {"issue": issue_number},
        },
    ]


# Dependency graph ------------------------------------------------------------


class GraphConfigError(Exception):
    """Raised when project config or adapter creation fails, so no dependency graph can be built."""


async def load_dependency_graph(project_dir: Path | None, milestone: str = "") -> DependencyGraph:
    """Build the project's dependency graph through ``build_dependency_graph()``.

    Never touches the graph cache directly, so its TTL and the agent-spawn and
    epic-close invalidations apply unchanged. A config or adapter failure raises
    ``GraphConfigError``; a failure while fetching issues propagates as-is.
    """
    from sova.adapters import create_adapter
    from sova.supervisor.dependency_graph import build_dependency_graph

    try:
        cfg = load_config(project_dir)
        adapter = create_adapter(cfg)
    except Exception as exc:  # noqa: BLE001 (config load and adapter construction fail in many ways; translated to GraphConfigError)
        raise GraphConfigError(str(exc)) from exc
    return await build_dependency_graph(adapter, milestone=milestone)


# A graph build lists up to 500 issues plus every older open issue and fetches each missing dependency,
# so no caller waits on one while a recent previous graph exists: it answers from that graph and the rebuild runs
# in the background (``_previous_graph_refreshing()``). With no previous graph, the work-items poll waits
# only this long before classifying as blocked, while the build keeps running and warms the next poll.
_GRAPH_WAIT_SECONDS = 3.0
# Cap on the background build itself, so a hung tracker call cannot leave every later poll waiting on it.
_GRAPH_BUILD_TIMEOUT_SECONDS = 120.0
# After a failed build, polls skip the rebuild for this long instead of re-fetching the whole tracker each time.
_GRAPH_FAILURE_BACKOFF_SECONDS = 30.0


@dataclass(frozen=True)
class _KnownGraph:
    """A finished build's graph with what a response needs to say how old it is."""

    graph: DependencyGraph
    built_at: float  # time.monotonic() when the graph was fetched (``DependencyGraph.fetched_at``), not when read
    digest: str  # what a ranking or classification reads, so a rebuild that changed none of it stays quiet
    refresh_failed: bool = False  # the latest rebuild after this one failed, so the graph is older than it should be


_graph_builds: dict[str, asyncio.Task[DependencyGraph]] = {}  # project -> the build in flight, shared by every caller
_graph_failures: dict[str, tuple[float, BaseException]] = {}  # project -> (monotonic time, error) of its last failure
_last_graphs: dict[str, _KnownGraph] = {}  # project -> its last build, kept through any number of failed rebuilds
# Projects whose graph forget_graph() dropped: the next build that lands owes open boards a reload notice, since
# it replaces a graph they showed (or ranked from) and there is no previous digest left to compare it with.
_graph_notice_owed: set[str] = set()
# Builds forget_graph() retired while still running: no longer shared or cached from, but still cancelled at shutdown.
_retired_graph_builds: set[asyncio.Task[DependencyGraph]] = set()
# Change notifications in flight, held by reference so they are not collected mid-send and cancelled at shutdown.
_graph_notify_tasks: set[asyncio.Task[None]] = set()
GraphChangeListener = Callable[[Path], Awaitable[None]]
_graph_change_listener: GraphChangeListener | None = None


def set_graph_change_listener(listener: GraphChangeListener | None) -> None:
    """Register the coroutine called as ``listener(project_dir)`` when a rebuild replaced a graph with a different one.

    This is how the status socket learns to tell open boards to reload: a board answered from the previous
    graph while the rebuild ran, and nothing else would tell it the new graph has landed.
    """
    global _graph_change_listener
    _graph_change_listener = listener


def reset_graph_load_state() -> None:
    """Forget in-flight builds, recorded failures and last graphs. Test-only, like ``log_dedup.reset()``."""
    _graph_builds.clear()
    _graph_failures.clear()
    _last_graphs.clear()
    _graph_notice_owed.clear()
    _retired_graph_builds.clear()
    _graph_notify_tasks.clear()


def _graph_key(project_dir: Path | None) -> str:
    """The key every graph map is stored under: the resolved project, so one project has one build and one graph.

    Callers pass the project differently (the board resolves it, a work-items request passes its own value,
    ``None`` outside multi-project mode). Keyed by that value, one project would run two full builds at once
    and keep two previous graphs that refresh at different times.
    """
    from sova.config.context import resolve_project_dir
    from sova.runs.pool import get_default_project_dir

    return str(resolve_project_dir(project_dir, default_project_dir=get_default_project_dir()))


def forget_graph(project_dir: Path | None) -> None:
    """Drop the project's shared build, last graph and recorded failure, so the next ranking fetches afresh.

    For a change that makes the graph stale before its cache expires (an issue's priority). A build in
    flight is not cancelled, since other callers still wait on it, but nothing it fetches is kept. It stays
    tracked in ``_retired_graph_builds`` until it finishes, so ``cancel_graph_builds()`` still stops it.
    """
    key = _graph_key(project_dir)
    retired = _graph_builds.pop(key, None)
    if retired is not None and not retired.done():
        _retired_graph_builds.add(retired)
    _graph_failures.pop(key, None)
    if _last_graphs.pop(key, None) is not None:
        _graph_notice_owed.add(key)


def request_graph_rebuild(project_dir: Path | None) -> None:
    """Start a fresh shared build behind the project's previous graph, which keeps answering until it lands.

    For a change seen on the tracker (the GitHub probe found the issue list changed, #1534): unlike
    ``forget_graph()`` no caller waits, but the ranking must not keep the old graph until its own refresh. A build
    already in flight may have read the issues before the change, so it is retired (its result is not kept) and a
    new one starts. A rebuilt graph that differs tells the status socket (``_on_graph_build_done()``), which rebuilds
    the board snapshots. A project with no graph yet is left to its first ranking, and within the failure backoff
    nothing starts. The caller drops the tracker-level cache first (``invalidate_graph_cache()``), or the new
    build would answer from it.
    """
    key = _graph_key(project_dir)
    if key not in _last_graphs or _recent_graph_failure(key) is not None:
        return
    retired = _graph_builds.pop(key, None)
    if retired is not None and not retired.done():
        _retired_graph_builds.add(retired)
    _shared_graph_build(key)


async def cancel_graph_builds() -> None:
    """Cancel every graph build and change notification in flight, retired builds included, at lifespan shutdown."""
    builds = [*_graph_builds.values(), *_retired_graph_builds, *_graph_notify_tasks]
    for build in builds:
        build.cancel()
    if builds:
        await asyncio.gather(*builds, return_exceptions=True)
    _graph_builds.clear()
    _retired_graph_builds.clear()
    _graph_notify_tasks.clear()


async def _build_graph_bounded(project_dir: Path | None) -> DependencyGraph:
    return await asyncio.wait_for(load_dependency_graph(project_dir), timeout=_GRAPH_BUILD_TIMEOUT_SECONDS)


def _graph_digest(graph: DependencyGraph) -> str:
    """A digest of what a board or ranking reads from a graph, independent of listing order.

    Per node: state, priority, labels, milestone (the ranking's phase and the milestone grouping), assignees
    (the Mine filter), title and issue type (cards and epics). Plus the edges (unblock counts, blockers).
    """
    nodes = []
    for number in sorted(graph.nodes):
        task = graph.get_task(number)
        if task is not None:
            nodes.append(
                (
                    number,
                    str(task.state),
                    str(task.priority),
                    sorted(task.labels),
                    task.milestone,
                    sorted(task.assignees),
                    task.title,
                    task.issue_type,
                )
            )
    edges = sorted(tuple(edge) for edge in graph.edges)
    return hashlib.sha256(json.dumps([nodes, edges], default=str).encode("utf-8")).hexdigest()


async def _notify_graph_changed(project_dir: Path) -> None:
    listener = _graph_change_listener
    if listener is None:
        return
    try:
        await listener(project_dir)
    except Exception:  # noqa: BLE001 (a failed notification only delays an open board's reload to its next event)
        log.warning("work_items.graph_change_notify_failed", exc_info=True)


def _schedule_graph_change_notice(key: str) -> None:
    if _graph_change_listener is None:
        return
    task = asyncio.get_running_loop().create_task(_notify_graph_changed(Path(key)))
    _graph_notify_tasks.add(task)
    task.add_done_callback(_graph_notify_tasks.discard)


def _on_graph_build_done(key: str, build: asyncio.Task[DependencyGraph]) -> None:
    """Forget a finished build, and remember its graph or how it failed.

    A failure keeps the previous graph, marked as having a failed refresh: one transient tracker error must not
    turn every card to blocked, and an older graph is still better than none (its age is reported, never hidden).
    The status socket hears of every change a board can show: a rebuild that replaced a different graph, one
    that landed after ``forget_graph()`` dropped the graph, and a refresh that started or stopped failing, so an
    open board (which does not poll) reloads onto the new graph or shows how old its ranking is. Reading the
    exception marks it retrieved, so a build whose waiters all timed out and walked away does not log "Task
    exception was never retrieved".
    """
    is_current = _graph_builds.get(key) is build
    if is_current:
        del _graph_builds[key]
    _retired_graph_builds.discard(build)
    if build.cancelled():
        return
    failure = build.exception()
    if not is_current:
        return  # forget_graph() replaced it: what it fetched predates the change that caused that
    previous = _last_graphs.get(key)
    if failure is not None:
        _graph_failures[key] = (time.monotonic(), failure)
        if previous is not None and not previous.refresh_failed:
            _last_graphs[key] = replace(previous, refresh_failed=True)
            _schedule_graph_change_notice(key)  # the board now has to say its ranking is old
        return
    _graph_failures.pop(key, None)
    graph = build.result()
    owed = key in _graph_notice_owed
    _graph_notice_owed.discard(key)
    if previous is not None and previous.graph is graph:
        # The graph cache answered with the graph already held: same graph, same age, nothing to hash again.
        _last_graphs[key] = replace(previous, refresh_failed=False)
        changed = previous.refresh_failed
    else:
        digest = _graph_digest(graph)
        _last_graphs[key] = _KnownGraph(graph=graph, built_at=graph.fetched_at, digest=digest)
        changed = previous is None or previous.digest != digest or previous.refresh_failed
    if owed or (previous is not None and changed):
        _schedule_graph_change_notice(key)


def _recent_graph_failure(key: str) -> BaseException | None:
    """The error of the project's last build while it is within ``_GRAPH_FAILURE_BACKOFF_SECONDS``."""
    recorded = _graph_failures.get(key)
    if recorded is not None and time.monotonic() - recorded[0] < _GRAPH_FAILURE_BACKOFF_SECONDS:
        return recorded[1]
    return None


def _backoff_error(failure: BaseException) -> GraphConfigError | RuntimeError:
    """A new exception for a caller within the backoff, chained to the recorded ``failure``.

    Raising the recorded object itself would append every caller's frames to its one shared
    ``__traceback__``, so a later log line would print the stacks of unrelated requests.
    ``GraphConfigError`` keeps its type because the routers map it to 503. The chain is set here
    (``__cause__`` is what ``raise ... from`` assigns), so a caller just raises the result.
    """
    error = (
        GraphConfigError(str(failure))
        if isinstance(failure, GraphConfigError)
        else RuntimeError(f"dependency graph build failed recently: {failure}")
    )
    error.__cause__ = failure
    return error


def _shared_graph_build(key: str) -> asyncio.Task[DependencyGraph]:
    """The project's build in flight, started when there is none. ``key`` is ``_graph_key(project_dir)``.

    The one build every caller of the unfiltered graph shares, so a work-items poll and a
    next-tasks request on a cold cache run one full fetch between them. Callers await it
    through ``asyncio.shield()``, so one of them leaving does not cancel it for the rest.
    ``cancel_graph_builds()`` is the only thing that cancels it.
    """
    build = _graph_builds.get(key)
    if build is None:
        build = asyncio.create_task(_build_graph_bounded(Path(key)))
        _graph_builds[key] = build
        build.add_done_callback(partial(_on_graph_build_done, key))
    return build


def _build_hit_its_cap(build: asyncio.Task[DependencyGraph]) -> bool:
    """Whether ``build`` ended on ``_GRAPH_BUILD_TIMEOUT_SECONDS``, as opposed to a caller's wait running out.

    Both reach a waiter as ``TimeoutError`` (the build's through ``asyncio.shield()``).
    """
    return build.done() and not build.cancelled() and isinstance(build.exception(), TimeoutError)


def _previous_graph_refreshing(key: str) -> DependencyGraph | None:
    """The project's previous graph, with the shared rebuild started (or joined) behind it; None without one.

    Callers answer from it at once instead of awaiting the rebuild, so the 180s graph cache expiring never
    makes a request wait on the tracker. The rebuild's graph answers the next call, and a rebuild that changed
    the graph tells the status socket (``_on_graph_build_done()``), so an open board reloads onto it. The
    previous graph answers whatever its age, through failed rebuilds too, and ``graph_age_meta()`` reports how
    old it is; it is gone only after ``forget_graph()``, so a priority change still waits for a fresh ranking.
    Within the failure backoff no rebuild starts, but the previous graph still answers.
    """
    known = _last_graphs.get(key)
    if known is None:
        return None
    if _recent_graph_failure(key) is None:
        _shared_graph_build(key)
    return known.graph


def graph_age_meta(project_dir: Path | None) -> GraphAgeMeta | None:
    """How old the graph a board or work-items response may have used is, or None when no graph is held.

    ``graph_age_seconds`` is the age of the graph a caller is answered from while a rebuild runs, and
    ``graph_refresh_failed`` says the latest rebuild failed, so a client can show that its data is older than
    the refresh interval instead of looking current.
    """
    known = _last_graphs.get(_graph_key(project_dir))
    if known is None:
        return None
    return {
        "graph_age_seconds": round(time.monotonic() - known.built_at, 1),
        "graph_refresh_failed": known.refresh_failed,
    }


async def _load_graph_or_none(project_dir: Path | None) -> DependencyGraph | None:
    """Load the dependency graph for work item classification; None when it is unavailable.

    A previous graph answers at once while the rebuild runs in the background
    (``_previous_graph_refreshing()``), even within the failure backoff. Without one, waits at most
    ``_GRAPH_WAIT_SECONDS``. Concurrent callers share one build per project, the build outlives a caller that
    stops waiting (it is shielded), and a failed build is not retried for ``_GRAPH_FAILURE_BACKOFF_SECONDS``.
    A failure, a backoff, or no build finished within the wait all return None, so every queue task
    classifies as blocked rather than the response stalling or the tracker being hit on every poll.
    """
    key = _graph_key(project_dir)
    previous = _previous_graph_refreshing(key)
    if previous is not None:
        return previous
    if _recent_graph_failure(key) is not None:
        return None
    build = _shared_graph_build(key)
    try:
        return await asyncio.wait_for(asyncio.shield(build), timeout=_GRAPH_WAIT_SECONDS)
    except TimeoutError:
        if _build_hit_its_cap(build):
            log.warning("work_items.graph_failed", exc_info=True)
            return None
        warn_once(log, "work_items.graph_timeout", key, ttl_seconds=60.0, wait_seconds=_GRAPH_WAIT_SECONDS)
        return None
    except Exception:  # noqa: BLE001 (work items must keep rendering; each classifies as blocked without a graph)
        log.warning("work_items.graph_failed", exc_info=True)
        return None


async def load_classification_graph(project_dir: Path | None) -> DependencyGraph | None:
    """The dependency graph for classifying one issue, or None when it is unavailable within the short wait.

    The public form of ``_load_graph_or_none()``: the same shared build, wait limit and failure backoff as
    the work-items poll, so a caller outside this module (the launch modal's suitability warning) cannot
    start a second build or stall on a slow tracker.
    """
    return await _load_graph_or_none(project_dir)


async def load_ranking_graph(project_dir: Path | None, milestone: str = "") -> DependencyGraph:
    """The dependency graph the "Up next" ranking reads. A failure raises: it must not look like an empty list.

    Without ``milestone``, a previous graph answers at once while the shared rebuild runs in the
    background (``_previous_graph_refreshing()``). Without one, this awaits the same shared build as
    the work-items poll, with no wait limit of its own (the build is capped by
    ``_GRAPH_BUILD_TIMEOUT_SECONDS``), so concurrent cold-cache callers run one fetch. Within
    ``_GRAPH_FAILURE_BACKOFF_SECONDS`` of a failed build it raises a new error chained to that failure
    instead of fetching again. A milestone-filtered graph is a rare, manual build that bypasses the
    graph cache, so it is built on its own.
    """
    if milestone:
        return await load_dependency_graph(project_dir, milestone)
    key = _graph_key(project_dir)
    previous = _previous_graph_refreshing(key)
    if previous is not None:
        return previous
    failure = _recent_graph_failure(key)
    if failure is not None:
        raise _backoff_error(failure)
    return await asyncio.shield(_shared_graph_build(key))


def _classified_task(task: dict, graph: DependencyGraph | None) -> Task:
    """The ``Task`` a queue task is classified from: the dependency graph's own, else one with the queue's labels.

    The graph's is preferred so labels, state and dependencies come from one snapshot with the graph node, even
    while the queue cache (120s) and the graph cache (180s) briefly disagree.
    """
    issue = str(task["issue"])
    number = _parse_issue_number(issue)
    known = graph.get_task(number) if graph is not None and number is not None else None
    if known is not None:
        return known
    state = task.get("state")
    return Task(
        # The parsed number, so "#4" reads as the issue it names rather than as a non-numeric id.
        id=str(number) if number is not None else issue,
        title=task.get("title", ""),
        state=TaskState(state) if state in list(TaskState) else TaskState.BACKLOG,
        labels=list(task.get("labels", [])),
    )


def _classify_queue_item(task: dict, graph: DependencyGraph | None, classified: Task | None = None) -> dict:
    """Classify a queue task from the dependency graph's own snapshot of it (``_classified_task()``).

    Without a graph, or for an issue the graph lacks, the classifier fails closed to ``blocked``
    rather than guessing ``autonomous``; label-driven modes (epic, human, on-hold) still take precedence.

    The classifier reports both gaps as ``{"source": "graph", "value": "unavailable"}``. This
    function, which alone knows whether a graph exists, refines the case of a graph that was
    built but lacks a numeric issue to ``missing``: an issue created since the graph was cached,
    or a closed issue outside the closed-issue window. A reader can then tell a tracker outage
    from a gap in a healthy graph. The build lists every open issue on its own, so an open
    issue is normally a node and ``missing`` clears on the next rebuild.
    """
    number = _parse_issue_number(str(task["issue"]))
    graph_lacks_issue = graph is not None and number is not None and not graph.has_task(number)
    if classified is None:
        classified = _classified_task(task, graph)
    payload = suitability_payload(assess_suitability(classified, graph))
    if graph_lacks_issue and payload["reasons"] == [{"source": "graph", "value": "unavailable"}]:
        payload["reasons"] = [{"source": "graph", "value": "missing"}]
    return payload


# Item builders ---------------------------------------------------------------


def _resolve_spec_review_override(
    *,
    state: WorkItemState,
    running: dict | None,
    pr_data: dict | None,
    last_run: dict | None,
    last_run_status: str | None,
    handoff: dict | None,
    issue_num: str,
    pr_number: str | None,
) -> tuple[WorkItemState, dict, list, list]:
    """Override to SPEC_REVIEW when a spec run awaits approval; otherwise resolve normal actions."""
    if running or pr_data is not None or not last_run or last_run_status != TaskStatus.AWAITING_APPROVAL:
        primary, secondary = get_actions(state, issue_number=issue_num, pr_number=pr_number)
        return state, primary, secondary, []

    primary = build_action(
        "resume-approval",
        "Approve & Resume",
        "success",
        "resume_from_approval",
        {"run_id": last_run["id"]},
    )
    spec_handoff_actions = _synthesize_spec_actions(issue_num) if not handoff else []
    return WorkItemState.SPEC_REVIEW, primary, [], spec_handoff_actions


# A finished item takes no action, and a running one shows its run: neither names an owner.
_OWNER_EXEMPT_STATES = frozenset({WorkItemState.MERGED, WorkItemState.DONE, WorkItemState.AGENT_RUNNING})


def _item_owner(
    state: WorkItemState, facts: PRFacts | None, assignees: list[str], *, github_user: str, compare_assignees: bool
) -> str:
    """The other login(s) owning an item, ``""`` when it is *github_user*'s, nobody's or unknown.

    A PR is owned by its author. An issue with no PR, or whose PR author is unknown, is owned by others when it
    is assigned only to them (never on Jira, whose assignee is not a GitHub login): the same order as
    ``check_ownership()``. The owner is a note on the card, not a lock: a person's button runs as *github_user*
    whoever owns the item, and only autonomous work leaves it alone (``check_write_ownership()``). *github_user*
    is empty while ``supervisor.respect_ownership`` is off, which names no owner: checked here, not left to how
    ``pr_owned_by_other()`` and ``issue_owned_by_other()`` treat an empty login.
    """
    if not github_user or state in _OWNER_EXEMPT_STATES:
        return ""
    author = facts.pr_author if facts is not None else ""
    if author:
        return author if pr_owned_by_other(author, github_user) else ""
    if compare_assignees and issue_owned_by_other(assignees, github_user):
        return ", ".join(assignees)
    return ""


def _task_pr_numbers(
    issue_num: str,
    pr_data: dict | None,
    last_run: dict | None,
    open_pr_numbers: Collection[int] | None,
) -> tuple[int | None, int | None]:
    """Return ``(pr_number, closed_pr_number)`` for a queue task.

    A linked PR wins. Otherwise the last run's PR is kept unless ``open_pr_numbers`` proves it is no
    longer open, in which case it becomes ``closed_pr_number`` (else the queue's own ``closed_pr_number``).
    """
    if pr_data:
        return pr_data.get("number"), None
    if not last_run:
        return None, None
    pr_number = last_run.get("pr_number")
    if not pr_number:
        closed = last_run.get("closed_pr_number")
        # The queue result is cached longer than the open list: a PR it recorded as closed may have reopened.
        if closed is not None and pr_open_state_from_list(closed, open_pr_numbers) is PROpenState.OPEN:
            return None, None
        return None, closed
    if pr_open_state_from_list(pr_number, open_pr_numbers) is PROpenState.NOT_OPEN:
        log.debug("work_items.stale_pr_number_dropped", issue=issue_num, pr=pr_number)
        return None, pr_number
    return pr_number, last_run.get("closed_pr_number")


def _build_task_item(
    task: dict,
    pr_data: dict | None,
    running: dict | None,
    handoff: dict | None,
    sova_verdict: dict | None = None,
    *,
    external_reviews_enabled: bool = True,
    max_address_cycles: int = 0,
    suitability: dict | None = None,
    open_pr_numbers: Collection[int] | None = None,
    github_user: str = "",
    compare_assignees: bool = True,
    linked_by_open_pr: bool = False,
    final_fix_pass_max_lines: int | None = None,
) -> dict:
    """Build a work item from a queue task and its linked PR/handoff/agent.

    ``open_pr_numbers`` is the fetched open-PR list, or ``None`` when that fetch failed. A PR number
    carried over from the last run is dropped only when that list proves the PR is no longer open;
    that PR, or the one the queue already proved closed, is passed on as ``closed_pr_number``.
    ``linked_by_open_pr`` says an open PR links the issue even when ``pr_data`` is another issue's PR.
    """
    issue_num = str(task["issue"])
    last_run = task.get("last_run")
    pr_number, closed_pr_number = _task_pr_numbers(issue_num, pr_data, last_run, open_pr_numbers)

    resolution, facts = compute_work_item_resolution(
        task_state=task.get("state"),
        pr_data=pr_data,
        running_agent=running,
        sova_verdict=sova_verdict if pr_data else None,
        external_reviews_enabled=external_reviews_enabled,
        max_address_cycles=max_address_cycles,
        final_fix_pass_max_lines=final_fix_pass_max_lines,
        closed_pr_number=closed_pr_number,
        # "No PR exists" needs proof: the open-PR list was read and no PR links the issue (a PR's second linked
        # issue too), and the run history was read and holds no run or handoff (an agent's own record of one).
        label_unbacked=(
            open_pr_numbers is not None
            and not linked_by_open_pr
            and last_run is None
            and handoff is None
            and not task.get("runs_unknown")
        ),
    )
    last_run_status = last_run.get("status") if last_run else None
    state, primary, secondary, spec_handoff_actions = _resolve_spec_review_override(
        state=resolution.state,
        running=running,
        pr_data=pr_data,
        last_run=last_run,
        last_run_status=last_run_status,
        handoff=handoff,
        issue_num=issue_num,
        pr_number=pr_number,
    )
    reason_chain = _reason_chain_payload(resolution, facts)
    if state is WorkItemState.PR_MERGED_ISSUE_OPEN:
        reason_chain = [f"PR #{closed_pr_number} is no longer open, but the issue is still labeled in review"]
    elif state is WorkItemState.IN_REVIEW_NO_PR:
        reason_chain = ["The issue is labeled in review, but no PR exists and SOVA has not run on it"]
    matched_reason = reason_chain[-1] if reason_chain else ""
    primary, secondary = _drop_integrate_while_bot_rereview(primary, secondary, facts)
    _attach_merge_blockers(primary, secondary, resolution, facts)
    _confirm_address_rerun(secondary, state, facts)
    owner = _item_owner(
        state,
        facts if pr_data else None,
        task.get("assignees", []),
        github_user=github_user,
        compare_assignees=compare_assignees,
    )
    handoff_actions = spec_handoff_actions or _extract_handoff_actions(handoff, state)

    return _build_item(
        issue_number=issue_num,
        pr_number=pr_number,
        owner=owner,
        title=task.get("title", ""),
        url=task.get("url", ""),
        state=state,
        primary_action=primary,
        secondary_actions=secondary,
        handoff_actions=handoff_actions,
        handoff_summary=_extract_handoff_summary(handoff, state),
        running_agent=_format_running_agent(running) if running else None,
        pr_details=_format_pr_details(pr_data) if pr_data else None,
        sova_context=_format_sova_context(sova_verdict if pr_data else None),
        waiting_findings=_waiting_findings_payload(sova_verdict, pr_data),
        reason_chain=reason_chain,
        matched_reason=matched_reason,
        labels=task.get("labels", []),
        priority=task.get("priority", 99),
        priority_label=task.get("priority_label", ""),
        issue_priority=task.get("issue_priority", Priority.UNDEFINED.value),
        last_run=task.get("last_run"),
        created_at=task.get("created_at", ""),
        assignees=task.get("assignees", []),
        jira_key=task.get("jira_key", ""),
        issue_type=task.get("issue_type", ""),
        last_failed=bool(task.get("last_run") and task["last_run"].get("status") == "failed"),
        story_points=task.get("story_points"),
        sprint=task.get("sprint", ""),
        components=task.get("components", []),
        jira_status=task.get("jira_status", ""),
        jira_priority=task.get("jira_priority", ""),
        updated_at=task.get("updated_at", ""),
        suitability=suitability,
    )


def _build_pr_item(
    pr: dict,
    running: dict | None,
    handoff: dict | None,
    issue_num: str | None,
    sova_verdict: dict | None = None,
    *,
    external_reviews_enabled: bool = True,
    max_address_cycles: int = 0,
    github_user: str = "",
    final_fix_pass_max_lines: int | None = None,
) -> dict:
    """Build a work item from a standalone or unlinked PR."""
    resolution, facts = compute_work_item_resolution(
        task_state=None,
        pr_data=pr,
        running_agent=running,
        sova_verdict=sova_verdict,
        external_reviews_enabled=external_reviews_enabled,
        max_address_cycles=max_address_cycles,
        final_fix_pass_max_lines=final_fix_pass_max_lines,
    )
    state = resolution.state
    reason_chain = _reason_chain_payload(resolution, facts)
    matched_reason = reason_chain[-1] if reason_chain else ""
    primary, secondary = get_actions(state, issue_number=issue_num, pr_number=pr["number"])
    primary, secondary = _drop_integrate_while_bot_rereview(primary, secondary, facts)
    _attach_merge_blockers(primary, secondary, resolution, facts)
    _confirm_address_rerun(secondary, state, facts)
    owner = _item_owner(state, facts, [], github_user=github_user, compare_assignees=False)
    handoff_actions = _extract_handoff_actions(handoff, state)

    return _build_item(
        issue_number=issue_num,
        pr_number=pr["number"],
        owner=owner,
        title=pr.get("title", ""),
        url=pr.get("url", ""),
        state=state,
        primary_action=primary,
        secondary_actions=secondary,
        handoff_actions=handoff_actions,
        handoff_summary=_extract_handoff_summary(handoff, state),
        running_agent=_format_running_agent(running) if running else None,
        pr_details=_format_pr_details(pr),
        sova_context=_format_sova_context(sova_verdict),
        waiting_findings=_waiting_findings_payload(sova_verdict, pr),
        reason_chain=reason_chain,
        matched_reason=matched_reason,
        labels=pr.get("labels", []),
        priority=-2,
        priority_label="",
        issue_priority=Priority.from_labels(pr.get("labels", [])).value,
        last_run=None,
        created_at="",
        assignees=pr.get("assignees", []),
        jira_key=pr.get("linked_jira_key", ""),
        issue_type="",
        last_failed=False,
        story_points=None,
        sprint="",
        components=[],
        jira_status="",
        jira_priority="",
        updated_at=pr.get("updated_at", ""),
    )


# Standalone PR items ---------------------------------------------------------


def _append_standalone_pr_items(
    items: list[dict],
    prs: list[dict],
    linked_issue_numbers: set[str],
    running_by_issue: dict[str, dict],
    handoffs_by_issue: dict[str, dict],
    verdicts_by_issue: dict[str, dict] | None = None,
    graph: DependencyGraph | None = None,
    jira_base_url: str = "",
    is_jira: bool = False,
    *,
    jira_tickets: dict[str, Task] | None = None,
    settings: _ItemSettings | None = None,
) -> None:
    """Add work items for PRs not already covered by a queue task.

    On a Jira project a linked ticket outside the queue fills the row from the tracker: the dependency
    graph's copy, else ``jira_tickets`` (looked up by key, see ``jira_ticket_service``). Only a row neither
    resolves keeps its PR-label priority. A row for an issue carries the issue's own assignees, or None when they
    are not known: the PR's are in ``pr_details``.
    """
    settings = settings if settings is not None else _ItemSettings()
    for pr in prs:
        issue_num = str(pr.get("linked_issue", "")) if pr.get("linked_issue") else None
        if issue_num and issue_num in linked_issue_numbers:
            continue
        if issue_num:
            linked_issue_numbers.add(issue_num)
        pr_key = issue_num if issue_num else f"pr:{pr['number']}"
        running = running_by_issue.get(pr_key)
        handoff = handoffs_by_issue.get(pr_key) if not issue_num else handoffs_by_issue.get(issue_num)
        if verdicts_by_issue is not None:
            if issue_num:
                verdict = verdicts_by_issue.get(issue_num)
            else:
                verdict = verdicts_by_issue.get(f"pr:{pr['number']}")
        else:
            verdict = None
        item = _build_pr_item(
            pr,
            running,
            handoff,
            issue_num,
            sova_verdict=verdict,
            external_reviews_enabled=settings.external_reviews_enabled,
            max_address_cycles=settings.max_address_cycles,
            github_user=settings.owner_check_user,
            final_fix_pass_max_lines=settings.final_fix_pass_max_lines,
        )
        # A linked issue outside the actionable queue still has its own tracker title and URL.
        task = graph.get_task(int(issue_num)) if graph is not None and issue_num and issue_num.isdigit() else None
        jira_key = str(item.get("jira_key") or "").strip().upper()
        if task is None and is_jira and jira_tickets and jira_key:
            task = jira_tickets.get(jira_key)
        if task is not None:
            item.update(lane_payload(issue_lane(task)))
        if issue_num or jira_key:
            item["assignees"] = list(task.assignees) if task is not None else None
        if task is not None and is_jira:
            item.update(
                title=task.title,
                url=task.url,
                issue_priority=task.priority.value,
                jira_key=task.metadata.get("key", ""),
                jira_status=task.metadata.get("status", ""),
                jira_priority=task.metadata.get("jira_priority", ""),
            )
        elif item["jira_key"] and jira_base_url:
            item["url"] = f"{jira_base_url.rstrip('/')}/browse/{item['jira_key']}"
        items.append(item)


# Merge blockers -------------------------------------------------------------


def _drop_integrate_while_bot_rereview(
    primary_action: dict | None,
    secondary_actions: list[dict],
    facts: PRFacts | None,
) -> tuple[dict | None, list[dict]]:
    """Remove every Integrate action while a bot's stale change request stands (#1358).

    /integrate-pr refuses to merge over it, so an Integrate button could only fail. The resolver keeps
    Integrate out of the primary slot; this covers the states that list it as a secondary action
    (PR_REVIEW_ADDRESSED right after an address cycle, before a fresh SOVA review lands, among them).
    """
    if facts is None or not facts.bot_rereview_pending:
        return primary_action, secondary_actions
    if primary_action is not None and primary_action.get("id") == "integrate":
        primary_action = None
    return primary_action, [a for a in secondary_actions if a.get("id") != "integrate"]


def _attach_merge_blockers(
    primary_action: dict | None,
    secondary_actions: list[dict],
    resolution: Resolution,
    facts: PRFacts | None,
) -> None:
    """Attach merge_blockers to every Integrate action for the confirm-before-proceeding UX.

    The "primary Integrate never prompts" guarantee is structural, not incidental to
    which slot get_actions() happens to put "integrate" in: it is keyed off
    resolution.action_id == "integrate", the exact condition under which
    resolve_next_action() assigns Integrate as the state's one primary action
    (PR_READY_TO_MERGE once merge conditions are satisfied, PR_REVIEW_EXHAUSTED once
    the address-review budget forces a human decision either way). Both
    primary_action and secondary_actions are still scanned when that condition is
    false, so a future state that maps "integrate" into either slot gets the confirm
    by default rather than losing it by default.

    facts is None when no PR data could be resolved at all (e.g. a label-only item
    whose last-run PR reference didn't resolve): attach an explicit blocker rather
    than an empty list, since an empty list claims the PR is known to be mergeable.
    """
    if resolution.action_id == "integrate":
        return
    blockers = list(resolution.merge_blockers)
    if facts is None:
        blockers = ["The PR's state could not be loaded, so whether it can merge is unknown."]
    actions = list(secondary_actions)
    if primary_action is not None:
        actions.append(primary_action)
    for action in actions:
        if action.get("id") == "integrate":
            action["merge_blockers"] = blockers


def _confirm_address_rerun(actions: list[dict], state: WorkItemState, facts: PRFacts | None) -> None:
    """Make Address PR ask first on a PR that waits for the operator: the last cycle stopped there on purpose.

    Not once they answered every finding: the run then has what the last one missed.
    """
    if state is not WorkItemState.PR_NEEDS_DECISION or facts is None:
        return
    count = (facts.waiting_findings or 0) - facts.answered_findings
    if not count:
        return
    left = "a finding" if count == 1 else f"{count} findings"
    for action in actions:
        if action.get("id") == "address_pr":
            action["confirm"] = {
                "title": "Address this PR again?",
                "message": f"The last address cycle left {left} for you on purpose: only you can decide. "
                f"Until you do, another run is likely to stop there again. {_next_cycle(facts)}",
                "confirm_text": "Address PR anyway",
            }


def _next_cycle(facts: PRFacts) -> str:
    """Which cycle of the PR's address budget one more run uses, as a sentence."""
    return rerun_note(facts.address_cycles - facts.pre_push_cycles, facts.max_address_cycles)


def rerun_note(used: int, cap: int, *, ends_reviews: bool = False) -> str:
    """Which address cycle one more run is, of the ``cap`` a PR may use, as a sentence.

    With ``ends_reviews`` it also says when no automatic review follows the run: past its last cycle the PR goes to
    Integrate (``review_budget_exhausted``), and only a person starts another review.
    """
    cycle = used + 1
    if cap <= 0:
        return f"A run that pushes a change is address cycle {cycle} of this PR; no limit is set."
    tail = ", and no automatic review follows it" if ends_reviews and cycle >= cap else ""
    if cycle > cap:
        return f"The limit of {cap} address cycles is used up: a run that pushes a change is cycle {cycle}{tail}."
    return f"A run that pushes a change is address cycle {cycle} of {cap} of this PR{tail}."


def verdict_rerun_note(verdict: dict | None, cfg: ProjectConfig | None) -> str:
    """:func:`rerun_note` for a PR's resolved verdict, or "" when its cycles or the limit are not known."""
    if not verdict or cfg is None or verdict.get(UNRESOLVED_KEY):
        return ""
    used = int(verdict.get("address_cycles") or 0) - int(verdict.get("pre_push_cycles") or 0)
    # The Codex address run is SOVA's own pipeline, which hands over to a review of its own at the end.
    ends_reviews = cfg.agent.runtime != "codex"
    return rerun_note(used, cfg.pipeline.max_address_review_cycles, ends_reviews=ends_reviews)


# Main entry point ------------------------------------------------------------


@dataclass(frozen=True)
class _ItemSettings:
    """The config values ``get_work_items()`` reads, with the defaults it falls back to when config is unavailable."""

    external_reviews_enabled: bool = True
    # 0 disables the review_budget_exhausted rule: fail open to the
    # pre-budget-cap routing rather than inventing an exhausted state.
    max_address_cycles: int = 0
    # None keeps the final fix pass off (review.final_fix_pass), as without config.
    final_fix_pass_max_lines: int | None = None
    # Empty turns the owner note off, as supervisor.respect_ownership=false turns the gate off.
    owner_check_user: str = ""
    github_user: str = ""
    is_jira: bool = False
    compare_assignees: bool = True
    jira_project_key: str = ""
    jira_base_url: str = ""
    jira_display_name: str = ""
    max_parallel_agents: int = 3

    @classmethod
    def from_config(cls, cfg: ProjectConfig | None) -> _ItemSettings:
        if cfg is None:
            return cls()
        source = cfg.task_source
        is_jira = source.type == "jira"
        return cls(
            external_reviews_enabled=cfg.external_reviews.enabled,
            max_address_cycles=cfg.pipeline.max_address_review_cycles,
            final_fix_pass_max_lines=final_fix_pass_limit(cfg),
            owner_check_user=cfg.github_user if cfg.supervisor.respect_ownership else "",
            github_user=cfg.github_user,
            is_jira=is_jira,
            compare_assignees=assignees_are_logins(source.type),
            jira_project_key=(source.jira_project_key or "") if is_jira else "",
            jira_base_url=source.jira_base_url if is_jira else "",
            jira_display_name=source.jira_display_name,
            max_parallel_agents=cfg.max_parallel_agents,
        )


def _load_config_or_none(project_dir: Path | None) -> ProjectConfig | None:
    """The project's config, or None when it cannot be loaded (work items then render with default settings)."""
    try:
        return load_config(project_dir)
    except Exception:  # noqa: BLE001 (work items still render with default settings when config is unavailable)
        log.warning("work_items.config_load_failed", project_dir=str(project_dir), exc_info=True)
        return None


def _api_health(github_user: str) -> WorkItemsApiHealth:
    """The tracker and network banner: unreachable before rate limited, ok when neither (or unreadable)."""
    try:
        from sova.supervisor.github_quota import get_github_quota_status
        from sova.supervisor.network_health import get_connectivity_status

        # Unreachable is checked first: an outage supersedes throttling, and
        # during one the rate-limit cooldown is not what the operator needs to
        # know about. A throttled call reached GitHub; an unreachable one did not.
        net_status = get_connectivity_status()
        gh_status = get_github_quota_status(github_user)
        if net_status.is_down:
            return {
                "status": "unreachable",
                "detail": "No connection to GitHub or the LLM provider. Agent spawning is paused.",
                "down_seconds": round(net_status.down_for_seconds),
            }
        if gh_status.is_limited:
            return {
                "status": "rate_limited",
                "detail": "GitHub API rate limit exceeded. Data may be stale.",
                "cooldown_seconds": round(gh_status.cooldown_remaining_seconds),
                "hits": gh_status.hits_in_window,
            }
    except Exception:  # noqa: BLE001 (quota banner is optional context)
        log.debug("work_items.quota_status_failed", exc_info=True)
    return {"status": "ok"}


async def get_pr_work_state(
    issue: str, pr_number: int, *, running: bool, cfg: ProjectConfig, project_dir: Path | None
) -> dict | None:
    """Where the Work board has one open PR and why: ``{state, state_label, reasons, waiting_findings}``.

    Built from the same PR row, verdict and resolver as the PR's card, so a conversation about it cannot say something
    else. None when the PR is not open. Raises when the open PRs could not be read.
    """
    from sova.work.pr_state import list_open_prs_with_state

    rows = await list_open_prs_with_state(project_dir, raise_on_error=True)
    pr = next((row for row in rows if row.get("number") == pr_number), None)
    if pr is None:
        return None
    verdict = await resolve_verdict_for_pr(issue, pr_number=pr_number, project_dir=project_dir, config=cfg)
    settings = _ItemSettings.from_config(cfg)
    resolution, facts = compute_work_item_resolution(
        task_state=None,
        pr_data=pr,
        running_agent={} if running else None,
        sova_verdict=verdict,
        external_reviews_enabled=settings.external_reviews_enabled,
        max_address_cycles=settings.max_address_cycles,
        github_user=settings.owner_check_user,
        final_fix_pass_max_lines=settings.final_fix_pass_max_lines,
    )
    return {
        "state": resolution.state.value,
        "state_label": state_label(resolution.state),
        "reasons": _reason_chain_payload(resolution, facts),
        "waiting_findings": _waiting_findings_payload(verdict, pr),
    }


async def get_work_items(project_dir: Path | None = None) -> WorkItemsPayload:
    """Assemble unified work items from all state sources.

    Returns: {items, running_count, slots_available, max_concurrent, agents_running, github_user, jira_display_name,
    api_health}
    api_health: {status: "ok"}, {status: "unreachable", detail, down_seconds},
    or {status: "rate_limited", detail, cooldown_seconds, hits}
    """
    from sova.config.context import resolve_project_dir
    from sova.runs.pool import get_default_project_dir, get_project_agents

    project_dir = resolve_project_dir(project_dir, default_project_dir=get_default_project_dir())

    slug = None
    if project_dir:
        slug = project_dir.name

    cfg = _load_config_or_none(project_dir)
    settings = _ItemSettings.from_config(cfg)

    (queue, fetched_prs, handoffs, agents_data), graph = await asyncio.gather(
        _fetch_all_sources(project_dir=project_dir, slug=slug, cfg=cfg),
        _load_graph_or_none(project_dir),
    )
    last_run_prs = [pr for task in queue if (pr := (task.get("last_run") or {}).get("pr_number"))]
    open_pr_numbers = await confirm_open_pr_numbers(known_open_pr_numbers(fetched_prs, cfg), last_run_prs, cfg)
    prs = fetched_prs if fetched_prs is not None else []
    if settings.jira_project_key:
        prs = _jira_project_prs(prs, settings.jira_project_key)

    running_by_issue = _index_running_agents(agents_data)
    handoffs_by_issue = _index_handoffs(handoffs)
    prs_by_issue = _index_prs_by_issue(prs)

    unlinked_prs = [pr for pr in prs if not pr.get("linked_issue")]
    verdicts_by_issue = await fetch_sova_verdicts(prs_by_issue, unlinked_prs=unlinked_prs, project_dir=project_dir)

    issues_with_open_pr = _issues_linked_by_prs(prs)
    items: list[dict] = []
    linked_issue_numbers: set[str] = set()
    for task in queue:
        issue_num = str(task["issue"])
        classified = _classified_task(task, graph)
        pr_data = prs_by_issue.get(issue_num)
        if pr_data:
            linked_issue_numbers.add(issue_num)
        item = _build_task_item(
            task,
            pr_data,
            running_by_issue.get(issue_num),
            handoffs_by_issue.get(issue_num),
            sova_verdict=verdicts_by_issue.get(issue_num) if pr_data else None,
            external_reviews_enabled=settings.external_reviews_enabled,
            max_address_cycles=settings.max_address_cycles,
            final_fix_pass_max_lines=settings.final_fix_pass_max_lines,
            suitability=_classify_queue_item(task, graph, classified),
            open_pr_numbers=open_pr_numbers,
            github_user=settings.owner_check_user,
            compare_assignees=settings.compare_assignees,
            linked_by_open_pr=issue_num in issues_with_open_pr,
        )
        by_label = assess_suitability(classified, consider_dependencies=False)
        item.update(
            label_suitability=suitability_payload(by_label),
            **lane_payload(issue_lane(classified, by_label)),
        )
        items.append(item)

    jira_tickets = await _lookup_outside_queue_tickets(cfg, prs, queue, graph)
    _append_standalone_pr_items(
        items,
        prs,
        linked_issue_numbers,
        running_by_issue,
        handoffs_by_issue,
        verdicts_by_issue=verdicts_by_issue,
        graph=graph,
        jira_base_url=settings.jira_base_url,
        is_jira=settings.is_jira,
        jira_tickets=jira_tickets,
        settings=settings,
    )

    for item in items:
        if item["waiting_findings"]:
            key = item["issue_number"] or f"pr:{item['pr_number']}"
            item["rerun_note"] = verdict_rerun_note(verdicts_by_issue.get(key), cfg)

    sort_items(items)

    running_count = sum(1 for i in items if i["state"] == WorkItemState.AGENT_RUNNING)
    max_concurrent, agents_running = _pool_limit_and_running(
        get_project_agents(slug), running_count, settings.max_parallel_agents
    )

    return {
        "items": items,
        "running_count": running_count,
        "slots_available": max(0, max_concurrent - agents_running),
        "max_concurrent": max_concurrent,
        "agents_running": agents_running,
        "github_user": settings.github_user,
        # The login the owner note compares assignees with: "" while it is off or on Jira (#1594).
        "owner_check_user": "" if settings.is_jira else settings.owner_check_user,
        "jira_display_name": settings.jira_display_name,
        "api_health": _api_health(settings.github_user),
        # How old the graph the classification came from is, and whether its rebuild failed (None without one).
        "graph": graph_age_meta(project_dir),
    }


async def _lookup_outside_queue_tickets(
    cfg: ProjectConfig | None, prs: list[dict], queue: list[dict], graph: DependencyGraph | None
) -> dict[str, Task]:
    """The Jira tickets of PR rows no queue task or graph task covers, by upper-cased key (none off Jira)."""
    if cfg is None or not cfg.task_source.is_jira:
        return {}
    from sova.dashboard.services.jira_ticket_service import lookup_jira_tickets

    queued = {str(task["issue"]) for task in queue}

    def covered(issue: str) -> bool:
        # Only a numeric issue can be a graph task (``_append_standalone_pr_items`` applies the same guard).
        if issue in queued:
            return True
        return graph is not None and issue.isdigit() and graph.get_task(int(issue)) is not None

    keys = set()
    for pr in prs:
        issue = str(pr.get("linked_issue") or "")
        jira_key = str(pr.get("linked_jira_key") or "").strip()
        if issue and jira_key and not covered(issue):
            keys.add(jira_key)
    return await lookup_jira_tickets(cfg, keys)


async def build_work_items(project_dir: Path | None) -> WorkItemsPayload:
    """One full build of the work items: the snapshot service's builder (``get_work_items`` under another name)."""
    return await get_work_items(project_dir)


# Fields that advance with the clock rather than with a change, so they stay out of the change digest: a
# rebuild whose only difference is an age must not tell every client to refetch.
_VOLATILE_ITEM_KEYS = ("elapsed_seconds", "age_seconds", "graph_age_seconds")
_VOLATILE_API_HEALTH_KEYS = ("down_seconds", "cooldown_seconds")


def normalize_work_items_for_digest(payload: dict) -> dict:
    """A copy of a ``get_work_items()`` payload without its clock-driven fields, for change detection only."""

    def strip(value: object) -> object:
        if isinstance(value, dict):
            return {k: strip(v) for k, v in value.items() if k not in _VOLATILE_ITEM_KEYS}
        if isinstance(value, list):
            return [strip(v) for v in value]
        return value

    out: dict = strip(payload)  # type: ignore[assignment]  # a dict in, so a dict out
    health = out.get("api_health")
    if isinstance(health, dict):
        out["api_health"] = {k: v for k, v in health.items() if k not in _VOLATILE_API_HEALTH_KEYS}
    return out


# Next tasks ------------------------------------------------------------------


class RankedTaskEntry(TypedDict):
    """One ranked "Up next" entry (``ranked_task_payload()``), shared by ``/agents/next-tasks`` and
    ``/dependencies/ready``. ``why`` is ``RankedTask.why``, its machine-readable explanation."""

    id: int
    title: str
    state: str
    state_label: str
    state_color: str
    milestone: str | None
    url: str | None
    priority: str
    mode: str
    rank: int
    why: list[str]


class NextTasksResponse(TypedDict):
    """``GET /agents/next-tasks``: the ranked "Up next" entries, best first, and how many unclassified issues in
    the ranker's pool would join them once they gain ``agent:ready``."""

    tasks: list[RankedTaskEntry]
    unclassified_count: int


def ranked_task_payload(ranked: RankedTask) -> RankedTaskEntry:
    """The entry shape shared by ``/agents/next-tasks`` and ``/dependencies/ready``."""
    task = ranked.task
    state = task.state.value
    return {
        "id": int(task.id),
        "title": task.title,
        "state": state,
        "state_label": state_label(state),
        "state_color": state_color(state),
        "milestone": task.milestone,
        "url": task.url,
        "priority": task.priority.value,
        "mode": ranked.mode.value,
        "rank": ranked.rank,
        "why": ranked.why,
    }


def _graph_tasks(graph: DependencyGraph) -> list[Task]:
    """The candidate pool for ranking: the issues the graph was built for.

    A milestone-filtered graph also holds the out-of-milestone dependencies it fetched
    individually (so blockers classify), and those are not part of the requested milestone.
    The graph records what its fetch returned, so no milestone string is compared here: the
    adapter decides what a milestone value matches (a number or a title, in any case).
    """
    return [task for issue in graph.requested_issues if (task := graph.get_task(issue)) is not None]


def rank_graph_entries(
    graph: DependencyGraph,
    *,
    running: Collection[int],
    open_prs: Collection[int],
    limit: int | None = None,
) -> list[RankedTaskEntry]:
    """Ranked next-task entries for the issues ``graph`` was built for (``limit=None`` is unbounded).

    For a milestone-filtered graph the pool is that milestone's issues, but ``unblocks`` still
    counts dependents over the graph given, which is that milestone's subgraph, so it can be
    lower than the same issue's count in the full graph.
    """
    ranked = rank_next_tasks(_graph_tasks(graph), graph, running=running, open_prs=open_prs, limit=limit)
    return [ranked_task_payload(r) for r in ranked]


def _parse_issue_number(raw: object) -> int | None:
    """An issue reference such as ``507``, ``"507"`` or ``"#507"`` as an int; None when it is not one."""
    text = "" if raw is None else str(raw).strip().removeprefix("#")
    return int(text) if text.isascii() and text.isdigit() else None


def _running_issues(agents_data: dict) -> set[int]:
    """Every issue a running agent works on, however its issue string is written."""
    numbers = (_parse_issue_number(agent.get("issue")) for agent in agents_data.get("agents", []))
    return {n for n in numbers if n is not None}


def _open_pr_issues(prs: list[dict]) -> set[int]:
    """Every issue an open PR links to, not only its primary ``linked_issue``.

    A PR closing several issues covers all of them, so none may be offered as "Up next".
    """
    issues: set[int] = set()
    for pr in prs:
        issues.update(pr.get("linked_issues") or [])
        if pr.get("linked_issue") is not None:
            issues.add(pr["linked_issue"])
    return issues


def _jira_project_prs(prs: list[dict], project_key: str) -> list[dict]:
    """Keep PRs with this Jira project's full key and use that key as their issue link.

    A shared GitHub repository may contain PRs for several Jira projects. A numeric suffix or an
    unlinked PR cannot identify the project, so neither can become a card or exclude an Up next issue.
    """
    prefix = f"{project_key.upper()}-"
    scoped = []
    for pr in prs:
        key = (pr.get("linked_jira_key") or "").upper()
        if not key.startswith(prefix):
            continue
        suffix = key.removeprefix(prefix)
        if not suffix.isascii() or not suffix.isdigit() or len(suffix) > 100:
            continue
        issue = int(suffix)
        scoped.append({**pr, "linked_issue": issue, "linked_issues": [issue]})
    return scoped


async def next_task_exclusions(project_dir: Path | None) -> tuple[set[int], set[int]]:
    """The issues the ranker must skip: ``(running, open_prs)``, from the explicit project.

    The one source both ``GET /agents/next-tasks`` and ``GET /dependencies/ready`` read, so
    only the shared ranker decides what they return. Both lookups fail open (any error
    degrades to no exclusions and is logged), leaving the ``triaged``/``researched`` state
    filter as the only exclusion.
    """
    running, open_prs, _by_issue = await board_exclusions(project_dir)
    return running, open_prs


async def board_exclusions(project_dir: Path | None) -> tuple[set[int], set[int], dict[int, set[int]] | None]:
    """``next_task_exclusions()`` plus each issue's open PR numbers, from one open-PR fetch.

    The third item counts every issue a PR links (a work item carries only the PR of its primary
    ``linked_issue``), and is ``None`` when the PR source is down, so a lookup that failed never reads as
    "no open PRs". The Work board's Done today settlement reads it; sharing the fetch keeps the exclusion
    set and that map from disagreeing within one board build.
    """
    from sova.config.context import resolve_project_dir
    from sova.runs.pool import get_default_project_dir

    project_dir = resolve_project_dir(project_dir, default_project_dir=get_default_project_dir())
    slug = project_dir.name
    prs, agents_data = await asyncio.gather(_scoped_open_prs(project_dir), _safe_agents(slug))
    return _running_issues(agents_data), _open_pr_issues(prs or []), _open_prs_by_issue(prs)


def _open_prs_by_issue(prs: list[dict] | None) -> dict[int, set[int]] | None:
    """Each issue's open PR numbers, counting every issue a PR links; ``None`` when *prs* is ``None``."""
    if prs is None:
        return None
    by_issue: dict[int, set[int]] = {}
    for pr in prs:
        if pr.get("number") is None:
            continue
        for issue in _open_pr_issues([pr]):
            by_issue.setdefault(issue, set()).add(pr["number"])
    return by_issue


async def _scoped_open_prs(project_dir: Path) -> list[dict] | None:
    """Open PRs scoped to a Jira project's own keys when the tracker is Jira; ``None`` when unavailable."""
    prs = await _safe_prs(project_dir)
    try:
        cfg = load_config(project_dir)
        if prs is not None and cfg.task_source.type == "jira" and cfg.task_source.jira_project_key:
            prs = _jira_project_prs(prs, cfg.task_source.jira_project_key)
    except Exception:  # noqa: BLE001 (open PR lookups fail open when config is unavailable)
        log.warning("work_items.exclusions_config_failed", exc_info=True)
        return None
    return prs


async def get_next_tasks(project_dir: Path | None = None, *, limit: int | None = None) -> NextTasksResponse:
    """Rank the issues an agent should pick up next: ``{tasks, unclassified_count}``.

    ``unclassified_count`` covers the unclassified issues in the ranker's own pool
    (triaged or researched, no running agent, no open PR), the ones that join
    ``tasks`` once they gain ``agent:ready``. Local assessment records are not read.

    A graph failure raises (``GraphConfigError`` for config or adapter problems):
    an empty list means "nothing to do", so a failure must not look like one. The
    graph is the build the work-items poll shares (see ``load_ranking_graph()``). The
    running-agent and open-PR sources fail open, degrading to state-only filtering.
    """
    graph = await load_ranking_graph(project_dir)
    running, open_prs = await next_task_exclusions(project_dir)
    ranked, unclassified_count = rank_and_count_next_tasks(
        _graph_tasks(graph), graph, running=running, open_prs=open_prs, limit=limit
    )
    return {"tasks": [ranked_task_payload(r) for r in ranked], "unclassified_count": unclassified_count}


# Fetch helpers ---------------------------------------------------------------


async def _safe_prs(project_dir: Path | None) -> list[dict] | None:
    """Open PRs with computed state; an unavailable source degrades to ``None``, not an empty list.

    ``None`` keeps a failed fetch apart from "no open PRs", so a caller never reads an outage as
    every PR having been merged. Callers that only need the PRs treat ``None`` as no PRs.
    """
    from sova.runs.pool import get_default_project_dir
    from sova.work.pr_state import list_open_prs_with_state

    try:
        return await list_open_prs_with_state(
            project_dir, raise_on_error=True, default_project_dir=get_default_project_dir()
        )
    except Exception:  # noqa: BLE001 (aggregate endpoint must not fail if one source is down)
        log.warning("work_items.prs_failed", exc_info=True)
        return None


async def _safe_agents(slug: str | None) -> dict:
    """Running and completed agents; an unavailable source degrades to none."""
    from sova.runs.lifecycle import get_unified_agents

    try:
        return await get_unified_agents(slug)
    except Exception:  # noqa: BLE001 (aggregate endpoint must not fail if one source is down)
        log.warning("work_items.agents_failed", exc_info=True)
        return {"agents": [], "completed": []}


async def _fetch_all_sources(
    *,
    project_dir: Path | None,
    slug: str | None,
    cfg: "ProjectConfig | None" = None,
) -> tuple[list[dict], list[dict] | None, list[dict], dict]:
    """Fetch queue, PRs (``None`` when unavailable), handoffs, and running agents concurrently."""
    from sova.dashboard.services.queue_service import get_priority_queue
    from sova.runs.handoff_store import get_all_handoffs

    async def safe_queue() -> list[dict]:
        try:
            return await get_priority_queue(project_dir, open_prs=prs_task, cfg=cfg)
        except Exception:  # noqa: BLE001 (aggregate endpoint must not fail if one source is down)
            log.warning("work_items.queue_failed", exc_info=True)
            return []

    def safe_handoffs() -> list[dict]:
        try:
            return get_all_handoffs(project_dir)
        except Exception:  # noqa: BLE001 (aggregate endpoint must not fail if one source is down)
            log.warning("work_items.handoffs_failed", exc_info=True)
            return []

    # The queue awaits this same fetch to judge last-run PR numbers, so one poll lists open PRs once.
    prs_task = asyncio.create_task(_safe_prs(project_dir))
    queue_task = asyncio.create_task(safe_queue())
    agents_task = asyncio.create_task(_safe_agents(slug))

    handoffs = safe_handoffs()
    queue = await queue_task
    prs = await prs_task
    agents_data = await agents_task

    return queue, prs, handoffs, agents_data


def _index_running_agents(agents_data: dict) -> dict[str, dict]:
    """Index running agents by issue number (or pr:<number> for standalone PRs)."""
    result: dict[str, dict] = {}
    for agent in agents_data.get("agents", []):
        issue = str(agent.get("issue") or "")
        if issue and issue.isdigit():
            result[issue] = agent
        pr_num = agent.get("pr_number")
        if pr_num is not None:
            result[f"pr:{pr_num}"] = agent
    return result


def _index_handoffs(handoffs: list[dict]) -> dict[str, dict]:
    """Index handoffs by issue number (or pr:<number> for standalone PRs), keeping only awaiting_action."""
    result: dict[str, dict] = {}
    for h in handoffs:
        if h.get("status") != "awaiting_action":
            continue
        issue = str(h.get("issue", ""))
        if issue and issue.isdigit():
            result[issue] = h
        pr_num = h.get("pr_number")
        if pr_num:
            result[f"pr:{pr_num}"] = h
    return result


def _pool_limit_and_running(pa: ProjectAgents | None, running_count: int, configured_limit: int = 3) -> tuple[int, int]:
    """Return the agent limit and the pool's running count, the number start_agent() compares with the limit and
    the resource widget shows. Without a pool, the limit is the configured ``max_parallel_agents`` (3 when no config
    loaded) and the count is the items in AGENT_RUNNING; the stepper seeds from this, so it must be the stored value."""
    if pa is None:
        return configured_limit, running_count
    return pa.max_concurrent, len(pa.agents)


def _index_prs_by_issue(prs: list[dict]) -> dict[str, dict]:
    """Index PRs by linked issue number."""
    result: dict[str, dict] = {}
    for pr in prs:
        linked = pr.get("linked_issue")
        if linked is not None:
            result[str(linked)] = pr
    return result


def _issues_linked_by_prs(prs: list[dict]) -> set[str]:
    """Every issue an open PR links, not only the one :func:`_index_prs_by_issue` keys it under.

    Includes each PR's ``linked_issue`` too, so a PR dict without a ``linked_issues`` list still proves its
    primary issue has a PR and that issue can never read as "no PR exists".
    """
    issues: set[str] = set()
    for pr in prs:
        if (linked := pr.get("linked_issue")) is not None:
            issues.add(str(linked))
        issues.update(str(n) for n in pr.get("linked_issues") or ())
    return issues


# Formatters ------------------------------------------------------------------


def _format_running_agent(agent: dict) -> dict:
    role = agent.get("role", "")
    return {
        "run_id": agent.get("run_id"),
        "role": role,
        "role_label": run_action(role, agent.get("pipeline_variant")).running,
        "elapsed_seconds": agent.get("elapsed_seconds", 0),
    }


def _format_sova_context(sova_verdict: dict | None) -> dict:
    """Extract the SOVA review context needed by the LLM suggestion service."""
    if not sova_verdict:
        return {"has_sova_review": False, "verdict": None}
    ctx: dict = {
        "has_sova_review": bool(sova_verdict.get("has_sova_review", False)),
        "verdict": sova_verdict.get("verdict"),
    }
    finding_summary = sova_verdict.get("finding_summary")
    if finding_summary is not None:
        ctx["finding_summary"] = finding_summary
    return ctx


def _format_pr_details(pr: dict) -> dict:
    computed = pr.get("computed_state", "")
    return {
        "number": pr.get("number"),
        "computed_state": computed,
        "ci_status": pr.get("ci_status", ""),
        "review_decision": pr.get("review_decision", ""),
        # A PR with no computed state has no label to show: "Unknown" here would read as a real state.
        "state_label": state_label(computed) if computed else "",
        "state_color": state_color(computed) if computed else "",
        "url": pr.get("url", ""),
        "mergeable": pr.get("mergeable", ""),
        "merge_state": pr.get("merge_state", ""),
        "author": pr.get("author", ""),
        "age_seconds": pr.get("age_seconds", 0),
        "is_draft": pr.get("is_draft", False),
        "additions": pr.get("additions", 0),
        "deletions": pr.get("deletions", 0),
        "changed_files": pr.get("changed_files", 0),
        "thread_total": pr.get("thread_total", 0),
        "thread_resolved": pr.get("thread_resolved", 0),
        "review_logins": pr.get("review_logins", []),
        "assignees": pr.get("assignees", []),
        "updated_at": pr.get("updated_at", ""),
        "commit_count": pr.get("commit_count", 0),
    }


def _build_item(**kwargs: object) -> dict:
    state: WorkItemState = kwargs["state"]  # type: ignore[assignment]
    owner = str(kwargs.get("owner") or "")
    return {
        "issue_number": kwargs["issue_number"],
        "pr_number": kwargs["pr_number"],
        "title": kwargs["title"],
        "url": kwargs["url"],
        "state": state.value,
        "state_label": state_label(state),
        "state_color": state_color(state),
        "primary_action": kwargs["primary_action"],
        "secondary_actions": kwargs["secondary_actions"],
        "handoff_actions": kwargs["handoff_actions"],
        "handoff_summary": kwargs.get("handoff_summary", ""),
        "running_agent": kwargs["running_agent"],
        "pr_details": kwargs["pr_details"],
        "sova_context": kwargs.get("sova_context") or {"has_sova_review": False, "verdict": None},
        "waiting_findings": kwargs.get("waiting_findings") or [],
        "reason_chain": kwargs.get("reason_chain") or [],
        "matched_reason": kwargs.get("matched_reason") or "",
        "labels": kwargs["labels"],
        "priority": kwargs["priority"],
        "priority_label": kwargs["priority_label"],
        "issue_priority": kwargs["issue_priority"],
        "last_run": kwargs["last_run"],
        "created_at": kwargs["created_at"],
        "assignees": kwargs["assignees"],
        "jira_key": kwargs["jira_key"],
        "issue_type": kwargs.get("issue_type", ""),
        "last_failed": kwargs.get("last_failed", False),
        "story_points": kwargs.get("story_points"),
        "sprint": kwargs.get("sprint", ""),
        "components": kwargs.get("components", []),
        "jira_status": kwargs.get("jira_status", ""),
        "jira_priority": kwargs.get("jira_priority", ""),
        "updated_at": kwargs.get("updated_at", ""),
        # None for a standalone PR item: there is no issue to classify.
        "suitability": kwargs.get("suitability"),
        # Both set by the caller that knows the issue's Task. `label_suitability` (the classification with dependencies
        # left out) is set for queue items only: a PR item outside the queue gets a lane and keeps None here.
        "label_suitability": None,
        **lane_payload(None),
        # The other login(s) owning the item, "" when it is writable: the page shows it read-only (#1594).
        "owner": owner,
    }
