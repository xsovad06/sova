"""Unified suitability classifier: tracker labels + local assessment + dependency graph.

The one answer to whether an issue is fit for autonomous agent work: the graph, the queue maintenance and the
human-involvement gate all go through `assess_suitability()` (docs/architecture/suitability-one-classifier.md).
`rank_next_tasks()` orders the autonomous ones for "Up next", and `rank_and_count_next_tasks()` also counts those that
still need a classification, from the same candidates.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Collection, Iterable, Iterator
from dataclasses import asdict, dataclass, field, replace
from enum import StrEnum
from typing import TYPE_CHECKING

from sova.adapters.base import Task, TaskState
from sova.adapters.milestone import UNPHASED, extract_phase_order
from sova.knowledge.assessments import SUITABILITY_SHORTHANDS
from sova.supervisor.labels import is_epic, is_human_only, is_interactive_recommended, is_on_hold, is_ready
from sova.work.display import LANE_LABELS

if TYPE_CHECKING:
    from sova.supervisor.dependency_graph import DependencyGraph

# Pinned to their sole writer (`sova/knowledge/assessments.py`), never bare strings: after a rename there this module
# would silently match nothing, and a local `human_only` record would stop blocking.
_LOCAL_READY = SUITABILITY_SHORTHANDS["ready"]
_LOCAL_INTERACTIVE = SUITABILITY_SHORTHANDS["interactive"]
_LOCAL_HUMAN_ONLY = SUITABILITY_SHORTHANDS["human-only"]

# The `graph` reason for an issue whose native tracker relationships (GitHub `blocked_by`, sub-issues)
# could not be read: its blockers are unknown, which holds it like an open dependency would.
RELATIONSHIPS_UNVERIFIED = "native relationships unverified"
# Prefix of the `graph` reason for an open native blocker in another repository, followed by `owner/repo#N`:
# no graph node stands for it, but it is known to be open, so it holds the issue.
CROSS_REPO_BLOCKER = "cross-repo blocker"


class SuitabilityMode(StrEnum):
    """How an issue may (or may not) be picked up for autonomous agent work."""

    EPIC = "epic"
    HUMAN = "human"
    BLOCKED = "blocked"
    INTERACTIVE = "interactive"
    AUTONOMOUS = "autonomous"
    UNCLASSIFIED = "unclassified"


# The two modes an issue may be scheduled for autonomous work in: either it is
# explicitly cleared (`autonomous`) or nothing says otherwise (`unclassified`).
# Every other mode (`epic`/`human`/`interactive`/`blocked`) withholds it.
AGENT_ELIGIBLE_MODES: frozenset[SuitabilityMode] = frozenset({SuitabilityMode.AUTONOMOUS, SuitabilityMode.UNCLASSIFIED})


@dataclass(frozen=True, slots=True)
class Suitability:
    """Result of classifying an issue's fitness for autonomous agent work."""

    mode: SuitabilityMode
    reasons: list[dict] = field(default_factory=list)
    blocked_by: list[int] = field(default_factory=list)


def unsatisfied_dependencies(issue: int, graph: DependencyGraph | None) -> list[int] | None:
    """Return open non-epic dependency ids for `issue`, or None if dependency data is unavailable.

    An epic is a tracking container, not a blocker; a missing reference blocks (fail-closed). The one walk shared by
    `assess_suitability()` and `check_dependency_gate()`, so their rules cannot drift.
    """
    if graph is None or not graph.has_task(issue):
        return None
    blocked_by: list[int] = []
    for dep in sorted(graph.get_dependencies(issue)):
        dep_task = graph.get_task(dep)
        if dep_task is None:
            blocked_by.append(dep)
            continue
        if is_epic(dep_task.labels):
            continue
        if dep_task.state != TaskState.DONE:
            blocked_by.append(dep)
    return blocked_by


def _unsatisfied_dependencies(task: Task, graph: DependencyGraph | None) -> list[int] | None:
    """Resolve `task`'s numeric id and delegate to `unsatisfied_dependencies()`."""
    try:
        tid = int(task.id)
    # A non-numeric tracker id (Jira) can never be a `DependencyGraph` node,
    # so dependency data is unavailable rather than empty.
    except (TypeError, ValueError):
        return None
    return unsatisfied_dependencies(tid, graph)


def _dependency_block(task: Task, graph: DependencyGraph | None) -> Suitability | None:
    """The `blocked` classification `task`'s dependencies impose, or None when nothing holds it.

    Unavailable dependency data, an open dependency, unverified native relationships
    and an open cross-repository blocker each hold the issue (see `assess_suitability()`).
    """
    blocked_by = _unsatisfied_dependencies(task, graph)
    if blocked_by is None:
        return Suitability(mode=SuitabilityMode.BLOCKED, reasons=[{"source": "graph", "value": "unavailable"}])
    reasons: list[dict] = [{"source": "dependency", "value": dep} for dep in blocked_by]
    if graph is not None:
        if graph.relationships_unverified(int(task.id)):
            reasons.append({"source": "graph", "value": RELATIONSHIPS_UNVERIFIED})
        reasons.extend(
            {"source": "graph", "value": f"{CROSS_REPO_BLOCKER} {ref}"} for ref in graph.external_blockers(int(task.id))
        )
    if not reasons:
        return None
    return Suitability(mode=SuitabilityMode.BLOCKED, reasons=reasons, blocked_by=blocked_by)


def assess_suitability(
    task: Task,
    graph: DependencyGraph | None = None,
    local_assessment: str | None = None,
    *,
    consider_dependencies: bool = True,
) -> Suitability:
    """Classify a task's fitness for autonomous agent work.

    Precedence: epic > human > blocked > interactive > autonomous > unclassified.

    `blocked` has two causes. `agent:on-hold` outranks `agent:ready` and is read even with
    `consider_dependencies=False`; it stays until a person removes it. An open dependency clears when the blocker
    closes: a `## Dependencies` reference, a native tracker relationship, one the graph could not read (never read as
    free), or a blocker in another repository.

    A tracker label wins over a conflicting `local_assessment`, in both directions. One exception changes only the
    reported source: a local `human_only` record outranks `agent:interactive-recommended`, and both block.

    `consider_dependencies=False` (the human-involvement gate) skips the dependencies, so `graph` is irrelevant.
    Otherwise a missing graph, or one without `task`, fails closed to `blocked`, never to `autonomous`.
    """
    labels = task.labels

    if is_epic(labels):
        return Suitability(mode=SuitabilityMode.EPIC, reasons=[{"source": "label", "value": "type: epic"}])

    ready_label = is_ready(labels)

    if is_human_only(labels):
        return Suitability(mode=SuitabilityMode.HUMAN, reasons=[{"source": "label", "value": "agent:human-only"}])
    if not ready_label and local_assessment == _LOCAL_HUMAN_ONLY:
        return Suitability(mode=SuitabilityMode.HUMAN, reasons=[{"source": "local_assessment", "value": "human_only"}])

    if is_on_hold(labels):
        return Suitability(mode=SuitabilityMode.BLOCKED, reasons=[{"source": "label", "value": "agent:on-hold"}])

    if consider_dependencies:
        dependency_block = _dependency_block(task, graph)
        if dependency_block is not None:
            return dependency_block

    if is_interactive_recommended(labels):
        return Suitability(
            mode=SuitabilityMode.INTERACTIVE,
            reasons=[{"source": "label", "value": "agent:interactive-recommended"}],
        )
    if not ready_label and local_assessment == _LOCAL_INTERACTIVE:
        return Suitability(
            mode=SuitabilityMode.INTERACTIVE,
            reasons=[{"source": "local_assessment", "value": "interactive_recommended"}],
        )

    if ready_label:
        return Suitability(mode=SuitabilityMode.AUTONOMOUS, reasons=[{"source": "label", "value": "agent:ready"}])
    if local_assessment == _LOCAL_READY:
        return Suitability(
            mode=SuitabilityMode.AUTONOMOUS,
            reasons=[{"source": "local_assessment", "value": "ready"}],
        )

    return Suitability(mode=SuitabilityMode.UNCLASSIFIED)


def suitability_payload(suitability: Suitability) -> dict:
    """The API shape of a classification: exactly `mode`, `reasons` and `blocked_by`.

    There is deliberately no schedulability flag: `mode` reflects labels and
    dependencies alone and ignores the task's state, as `DependencyGraph.to_dict()`
    documents for the graph node this mirrors.
    """
    return asdict(suitability)


def issue_lane(task: Task, by_label: Suitability | None = None) -> SuitabilityMode | None:
    """The lane an open issue belongs in (`autonomous`, `interactive` or `human`), None for one that has none.

    For display only: it leaves dependencies out, so it never says an agent may start the issue. An epic and a closed
    issue have none. The human_only state is the human lane whatever the labels say, on hold included, since a Jira
    status mapped to it sets no label. Any other issue on hold or without a suitability label has none. `by_label` is
    the dependency-free classification a caller already holds.
    """
    if task.state == TaskState.DONE:
        return None
    mode = (by_label if by_label is not None else assess_suitability(task, consider_dependencies=False)).mode
    if task.state == TaskState.HUMAN_ONLY and mode is not SuitabilityMode.EPIC:
        return SuitabilityMode.HUMAN
    return mode if mode in LANE_LABELS else None


def lane_payload(lane: SuitabilityMode | None) -> dict[str, str | None]:
    """The `lane` and `lane_label` fields a board entry and a graph node both carry."""
    if lane is None:
        return {"lane": None, "lane_label": None}
    return {"lane": lane.value, "lane_label": LANE_LABELS[lane]}


# The two tracker states an issue can be picked up from: triaged (no spec yet) or
# researched (spec written). Earlier states still need triage or a spec, and later
# ones already have an agent or a PR.
_NEXT_TASK_STATES: frozenset[TaskState] = frozenset({TaskState.TRIAGED, TaskState.RESEARCHED})


@dataclass(frozen=True, slots=True)
class RankedTask:
    """One entry of the ranked "Up next" list.

    `rank` is the 1-based position in the full ordering, also in a limited result. `why` explains it:
    `priority:<level>`, `unblocks:<n>` (only when n > 0), `phase:<n>` (only when the milestone parses) and
    `state:<state>`, in that order.
    """

    task: Task
    rank: int
    unblocks: int
    phase: int
    mode: SuitabilityMode
    why: list[str]


def _candidates(
    tasks: Iterable[Task],
    graph: DependencyGraph,
    running: Collection[int],
    open_prs: Collection[int],
) -> Iterator[tuple[int, Task, Suitability]]:
    """Yield `(issue id, task, suitability)` for every issue that could be picked up next.

    The one pool behind the ranking and the unclassified count, so they cannot disagree: triaged or researched, no
    running agent, no open PR, classified as the graph node is (no local record). An id that is no issue number can
    never be a node and is skipped.
    """
    for task in tasks:
        try:
            issue = int(task.id)
        except (TypeError, ValueError):
            continue
        if task.state not in _NEXT_TASK_STATES or issue in running or issue in open_prs:
            continue
        yield issue, task, assess_suitability(task, graph)


def unblock_count(issue: int, graph: DependencyGraph) -> int:
    """Count the open, non-epic issues that transitively depend on `issue`.

    An epic is a container and a DONE issue has nothing left to unblock, so neither is counted and the walk stops there.
    The visited set ends a dependency cycle.
    """
    seen = {issue}
    pending = deque([issue])
    count = 0
    while pending:
        for dependent in graph.get_dependents(pending.popleft()):
            if dependent in seen:
                continue
            seen.add(dependent)
            dependent_task = graph.get_task(dependent)
            if dependent_task is None or dependent_task.state == TaskState.DONE or is_epic(dependent_task.labels):
                continue
            count += 1
            pending.append(dependent)
    return count


def _why(task: Task, unblocks: int, phase: int) -> list[str]:
    why = [f"priority:{task.priority.value}"]
    if unblocks > 0:
        why.append(f"unblocks:{unblocks}")
    # Phase 0 is a real phase, so presence is an identity check, never truthiness.
    if phase != UNPHASED:
        why.append(f"phase:{phase}")
    why.append(f"state:{task.state.value}")
    return why


def _rank_candidates(
    candidates: Iterable[tuple[int, Task, Suitability]],
    graph: DependencyGraph,
    limit: int | None,
) -> list[RankedTask]:
    unranked = []
    for issue, task, suitability in candidates:
        if suitability.mode != SuitabilityMode.AUTONOMOUS:
            continue
        unblocks = unblock_count(issue, graph)
        phase = extract_phase_order(task.milestone)
        unranked.append(
            RankedTask(
                task=task,
                rank=0,
                unblocks=unblocks,
                phase=phase,
                mode=suitability.mode,
                why=_why(task, unblocks, phase),
            )
        )
    unranked.sort(key=lambda r: (r.task.priority.rank, -r.unblocks, r.phase, int(r.task.id)))
    ranked = [replace(r, rank=position) for position, r in enumerate(unranked, start=1)]
    return ranked if limit is None else ranked[:limit]


def _count_unclassified(candidates: Iterable[tuple[int, Task, Suitability]]) -> int:
    return sum(1 for _issue, _task, suitability in candidates if suitability.mode == SuitabilityMode.UNCLASSIFIED)


def rank_next_tasks(
    tasks: Iterable[Task],
    graph: DependencyGraph,
    *,
    running: Collection[int],
    open_prs: Collection[int],
    limit: int | None = None,
) -> list[RankedTask]:
    """Order the issues an agent should pick up next. Pure and LLM-free.

    Only `autonomous` issues of the candidate pool (`unclassified` is deliberately left out), by priority rank, then
    most dependents unblocked, then milestone phase (`UNPHASED` last), then issue number, which makes the order total.

    `limit=None` is unbounded; `0` is an empty result. A negative `limit` is the caller's bug.
    """
    return _rank_candidates(_candidates(tasks, graph, running, open_prs), graph, limit)


def rank_and_count_next_tasks(
    tasks: Iterable[Task],
    graph: DependencyGraph,
    *,
    running: Collection[int],
    open_prs: Collection[int],
    limit: int | None = None,
) -> tuple[list[RankedTask], int]:
    """`rank_next_tasks()` plus the count of candidates that no label has classified yet, from one classification pass.

    An unclassified candidate joins the ranking once it gains `agent:ready`. `limit` truncates the ranking only, never
    the count.
    """
    candidates = list(_candidates(tasks, graph, running, open_prs))
    return _rank_candidates(candidates, graph, limit), _count_unclassified(candidates)
