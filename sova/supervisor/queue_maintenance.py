"""Deterministic queue maintenance for the supervisor daemon: prune done issues, append ready ones, persist.

Runs once per poll cycle, after the quota sync and before progression. The LLM planner may further prune or reorder.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from sova.adapters.base import Task, TaskState
from sova.adapters.priority import Priority
from sova.knowledge.assessments import get_latest_assessments
from sova.supervisor.dependency_graph import DependencyGraph, build_dependency_graph
from sova.supervisor.gates.connectivity import check_connectivity_gate
from sova.supervisor.gates.rate_limit import check_github_rate_limit_gate
from sova.supervisor.labels import local_assessment_applies
from sova.supervisor.suitability import AGENT_ELIGIBLE_MODES, assess_suitability
from sova.utils.log_dedup import log_once
from sova.utils.logging import get_logger

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import async_sessionmaker

    from sova.adapters.base import TaskAdapter
    from sova.config.models import NetworkGuardConfig, SupervisorConfig

log = get_logger(component="supervisor.queue_maintenance")

_DONE_STATES = frozenset({TaskState.DONE, TaskState.HUMAN_ONLY})
_READY_STATES = frozenset({TaskState.RESEARCHED})
_AGENT_IN_FLIGHT_STATES = frozenset({TaskState.IN_PROGRESS, TaskState.IN_REVIEW, TaskState.ON_QA})


@dataclass(frozen=True, slots=True)
class QueueMaintenanceResult:
    """Summary of a single maintenance pass."""

    previous: tuple[int, ...]
    current: tuple[int, ...]
    removed: tuple[int, ...] = field(default_factory=tuple)
    added: tuple[int, ...] = field(default_factory=tuple)
    changed: bool = False


async def maintain_queue(
    adapter: TaskAdapter,
    config: SupervisorConfig,
    project_dir: Path,
    network_guard: NetworkGuardConfig | None = None,
    *,
    session_factory: async_sessionmaker | None = None,
    project_slug: str = "",
) -> QueueMaintenanceResult:
    """Run deterministic queue maintenance: prune done, discover ready, persist. Never writes a partial queue.

    A failed ``list_tasks()`` leaves the queue unchanged, and so does an empty answer while the queue is not empty (a
    query filter issue, a transient backend problem). A failed dependency graph build does not: new issues are then
    judged by their labels alone. The connectivity and rate-limit gates run first, in `evaluate_all()`'s order.

    `session_factory` and `project_slug` resolve the local `task_assessments` fallback, as in
    `check_human_involvement_gate()`. They are passed in, since a test's project_dir rarely has a real database.

    Queued entries are re-checked too (`_prune_unsuitable`): one that became unsuitable would otherwise be blocked by
    the gate on every cycle while holding a slot. A dependency-blocked entry is exempt: withholding it is
    `check_dependency_gate`'s job.
    """
    previous = tuple(config.task_queue)

    if network_guard is not None:
        connectivity_block = check_connectivity_gate(network_guard)
        if connectivity_block is not None:
            log.info("queue_maintenance.skipped_network_unreachable", detail=connectivity_block.detail)
            return QueueMaintenanceResult(previous=previous, current=previous)
    else:
        log.debug("queue_maintenance.network_guard_not_configured")

    rate_limit_block = check_github_rate_limit_gate(adapter.github_user)
    if rate_limit_block is not None:
        log.info("queue_maintenance.skipped_rate_limited", detail=rate_limit_block.detail)
        return QueueMaintenanceResult(previous=previous, current=previous)

    try:
        tasks = await adapter.list_tasks()
    except Exception:  # noqa: BLE001 (adapter raises AdapterError/ValueError too; stay fail-open)
        log.warning("queue_maintenance.list_tasks_failed", exc_info=True)
        return QueueMaintenanceResult(previous=previous, current=previous)

    if not tasks and previous:
        log.warning(
            "queue_maintenance.empty_list_guard",
            message="Adapter returned empty list but queue is non-empty; skipping maintenance to prevent data loss",
            queue_size=len(previous),
        )
        return QueueMaintenanceResult(previous=previous, current=previous)

    task_map: dict[int, TaskState] = {}
    task_objects: dict[int, Task] = {}
    for task in tasks:
        try:
            issue_id = int(task.id)
            task_map[issue_id] = task.state
            task_objects[issue_id] = task
        except (ValueError, TypeError):
            continue

    pruned = _prune_done(list(previous), task_map)
    pruned_set = set(pruned)
    removed_done = tuple(i for i in previous if i not in pruned_set)

    candidate_ids = _ready_candidate_ids(pruned, task_map)
    remaining = _remaining_capacity(config.max_queue_size, len(pruned))

    # Queued issues are re-checked in the same pass as new candidates, so the capacity a prune frees is usable this
    # cycle. Not only RESEARCHED ones: an epic or interactive-recommended entry usually sits in BACKLOG or TRIAGED.
    prune_recheck_ids = [i for i in pruned if task_map.get(i) not in _AGENT_IN_FLIGHT_STATES]

    # From `build_dependency_graph()`, never from `tasks`: that lists open issues only, so a dependency that is closed
    # *because it is done* would be missing and hold its issue forever. Cached per repo, so the supervisor's later build
    # in this cycle reuses it.
    #
    # Skipped when `supervisor.respect_dependencies` is off, or that switch would not do what it says, and when there is
    # no candidate to classify: `_prune_unsuitable` never considers dependencies.
    graph: DependencyGraph | None = None
    if config.respect_dependencies and remaining != 0 and candidate_ids:
        try:
            graph = await build_dependency_graph(adapter)
        except Exception:  # noqa: BLE001 (fail-open: graph build spans adapter and GitHub API calls)
            log.warning("queue_maintenance.graph_build_failed", exc_info=True)
            graph = None

    # For new candidates (only while there is, or a prune could free, capacity) and for every queued entry to be
    # re-checked, and only where no label decides already: a record that cannot apply is not worth a query.
    discovery_ids = candidate_ids if (remaining != 0 or prune_recheck_ids) else []
    assessment_ids = sorted(
        {
            issue_id
            for issue_id in {*discovery_ids, *prune_recheck_ids}
            if issue_id in task_objects and local_assessment_applies(task_objects[issue_id].labels)
        }
    )
    local_assessments = await _resolve_local_assessments(session_factory, project_slug, assessment_ids)

    suitable_queue = _prune_unsuitable(pruned, task_map, task_objects, graph, local_assessments)
    suitable_set = set(suitable_queue)
    pruned_unsuitable = tuple(i for i in pruned if i not in suitable_set)
    removed = removed_done + pruned_unsuitable

    added_issues = _discover_ready(
        suitable_queue, task_map, config.max_queue_size, task_objects, graph, local_assessments
    )

    current = suitable_queue + list(added_issues)
    changed = tuple(current) != previous

    if changed:
        from sova.config.db_loader import save_task_queue

        try:
            # Rebased onto the stored queue: an edit saved while the tracker was being read (a dashboard add,
            # a post-merge prune) is kept rather than overwritten from `previous`.
            current = await save_task_queue(project_dir, current, based_on=previous)
            config.task_queue = current
            log.info(
                "queue_maintenance.updated",
                removed=list(removed),
                added=list(added_issues),
                queue_size=len(current),
            )
        except Exception:  # noqa: BLE001 (queue is reverted in memory on any persistence failure)
            log.warning("queue_maintenance.persist_failed_reverting", exc_info=True)
            current = list(previous)
            changed = False
    else:
        log.debug("queue_maintenance.no_changes", queue_size=len(current))

    return QueueMaintenanceResult(
        previous=previous,
        current=tuple(current),
        removed=removed,
        added=added_issues,
        changed=changed,
    )


def prune_closed(queue: list[int], task_map: dict[int, TaskState]) -> list[int]:
    """Remove issues that are closed or absent from `task_map`, keeping the order of the rest.

    An absent id reads as "no longer on the tracker", so a caller whose `task_map` can be partial must
    pass only the ids it has evidence for. An entry that is not an int cannot name an issue and is dropped.
    """
    result: list[int] = []
    for issue_id in queue:
        if type(issue_id) is not int:
            log.warning("queue_maintenance.pruned_malformed", entry=repr(issue_id))
            continue
        state = task_map.get(issue_id)
        if state is None:
            log.info("queue_maintenance.pruned_missing", issue=issue_id)
            continue
        if state is TaskState.DONE:
            log.info("queue_maintenance.pruned_done", issue=issue_id, state=state.value)
            continue
        result.append(issue_id)
    return result


def _prune_done(queue: list[int], task_map: dict[int, TaskState]) -> list[int]:
    """Remove issues that are done, human-only or no longer exist on the tracker."""
    result: list[int] = []
    for issue_id in prune_closed(queue, task_map):
        if task_map[issue_id] in _DONE_STATES:
            log.info("queue_maintenance.pruned_done", issue=issue_id, state=task_map[issue_id].value)
            continue
        result.append(issue_id)
    return result


def _remaining_capacity(max_queue_size: int, current_queue_len: int) -> int | None:
    """Slots left in the queue, or None when `max_queue_size` is unlimited (<=0)."""
    if max_queue_size > 0:
        return max(0, max_queue_size - current_queue_len)
    return None


def _ready_candidate_ids(queue: list[int], task_map: dict[int, TaskState]) -> list[int]:
    """RESEARCHED issue ids outside `queue`.

    Used (alongside already-queued RESEARCHED entries) to decide whether
    building the dependency graph, and resolving local suitability records,
    are worth their cost at all.
    """
    existing = set(queue)
    return [issue_id for issue_id, state in task_map.items() if state in _READY_STATES and issue_id not in existing]


async def _resolve_local_assessments(
    session_factory: async_sessionmaker | None,
    project_slug: str,
    candidate_ids: list[int],
) -> dict[int, str]:
    """Fetch the latest local `task_assessments` record for each id in `candidate_ids`, if any.

    Without it an issue with a local `human_only` record would be queued as `unclassified` and then blocked by the gate
    forever, holding a slot. One batched query, since this runs on every poll cycle. Without a `session_factory`, or on
    a read error, there is no local data and the queue fills on labels alone.
    """
    if not candidate_ids or session_factory is None:
        return {}
    try:
        async with session_factory() as session:
            records = await get_latest_assessments(
                session, issue_numbers=[str(issue_id) for issue_id in candidate_ids], project_slug=project_slug
            )
        return {int(issue_number): record.suitability for issue_number, record in records.items()}
    except Exception:  # noqa: BLE001 (fail open on local-store read failure, matching the gate)
        log.warning("queue_maintenance.local_assessment_lookup_failed", exc_info=True)
        return {}


def _prune_unsuitable(
    queue: list[int],
    task_map: dict[int, TaskState],
    task_objects: dict[int, Task],
    graph: DependencyGraph | None,
    local_assessments: dict[int, str],
) -> list[int]:
    """Remove already-queued issues `assess_suitability` would no longer admit.

    Issues in `_AGENT_IN_FLIGHT_STATES` are skipped: one an agent is developing must never be pulled because its
    suitability drifted. Every other state is re-checked, or an issue that gained a blocking label or record would hold
    its slot forever. An id without a task object is kept (fail open).
    """
    result: list[int] = []
    for issue_id in queue:
        if task_map.get(issue_id) in _AGENT_IN_FLIGHT_STATES:
            result.append(issue_id)
            continue
        task = task_objects.get(issue_id)
        if task is None:
            result.append(issue_id)
            continue
        local_assessment = local_assessments.get(issue_id)
        if local_assessment is not None and not local_assessment_applies(task.labels):
            local_assessment = None
        # Dependency blocking of an already-queued entry is check_dependency_gate's job;
        # pruning it here would discard a deliberately queued, dependency-waiting issue.
        suitability = assess_suitability(task, local_assessment=local_assessment, consider_dependencies=False)
        if suitability.mode not in AGENT_ELIGIBLE_MODES:
            log_once(
                log,
                "queue_maintenance.pruned_unsuitable",
                key=f"{issue_id}:{suitability.mode.value}",
                level="info",
                issue=issue_id,
                mode=suitability.mode.value,
                reasons=suitability.reasons,
                blocked_by=suitability.blocked_by,
            )
            continue
        result.append(issue_id)
    return result


def _discover_ready(
    current_queue: list[int],
    task_map: dict[int, TaskState],
    max_queue_size: int,
    task_objects: dict[int, Task] | None = None,
    graph: DependencyGraph | None = None,
    local_assessments: dict[int, str] | None = None,
) -> tuple[int, ...]:
    """Find issues in RESEARCHED state not already in the queue, by priority and then by issue number.

    Only `autonomous` and `unclassified` ones qualify. Every exclusion is logged once per issue and mode, so a dropped
    issue is never silently missing.

    Without `task_objects` an issue is included on state alone. Without `graph`, or for an issue it lacks, labels count
    but dependencies do not: a missing graph must not stop the queue filling. A dependency the graph cannot resolve
    fails closed, as in `DependencyGraph.get_ready_tasks()`. A local record counts only when
    `local_assessment_applies()`, checked here too, so a map with a stale record is still handled.
    """
    existing = set(current_queue)
    capacity = _remaining_capacity(max_queue_size, len(current_queue))

    if capacity == 0:
        return ()

    local_assessments = local_assessments or {}
    candidates: list[int] = []
    for issue_id, state in task_map.items():
        if state not in _READY_STATES or issue_id in existing:
            continue
        task = task_objects.get(issue_id) if task_objects else None
        if task is not None:
            local_assessment = local_assessments.get(issue_id)
            if local_assessment is not None and not local_assessment_applies(task.labels):
                local_assessment = None
            has_graph_data = graph is not None and graph.has_task(issue_id)
            suitability = assess_suitability(
                task,
                graph,
                local_assessment=local_assessment,
                consider_dependencies=has_graph_data,
            )
            if suitability.mode not in AGENT_ELIGIBLE_MODES:
                log_once(
                    log,
                    "queue_maintenance.skipped_unsuitable",
                    key=f"{issue_id}:{suitability.mode.value}",
                    level="info",
                    issue=issue_id,
                    mode=suitability.mode.value,
                    reasons=suitability.reasons,
                    blocked_by=suitability.blocked_by,
                )
                continue
        candidates.append(issue_id)

    def _sort_key(issue_id: int) -> tuple[int, int]:
        if task_objects and issue_id in task_objects:
            rank = task_objects[issue_id].priority.rank
        else:
            rank = Priority.UNDEFINED.rank
        return (rank, issue_id)

    candidates.sort(key=_sort_key)

    if capacity is not None:
        candidates = candidates[:capacity]

    return tuple(candidates)


async def apply_planner_queue_changes(
    config: SupervisorConfig,
    project_dir: Path,
    *,
    removals: list[int] | None = None,
    reorder: list[int] | None = None,
) -> list[int]:
    """Apply LLM planner queue suggestions (prune/reorder only, never add).

    Returns the updated queue. Persists to DB if changed.
    """
    current = list(config.task_queue)
    changed = False

    if removals:
        before_len = len(current)
        remove_set = set(removals)
        current = [i for i in current if i not in remove_set]
        if len(current) != before_len:
            changed = True
            removed = remove_set & set(config.task_queue)
            log.info("queue_maintenance.planner_removed", removed=sorted(removed))

    if reorder:
        remove_set = set(removals) if removals else set()
        normalized = [i for i in reorder if i not in remove_set]
        if len(normalized) != len(set(normalized)):
            log.warning("queue_maintenance.planner_reorder_has_duplicates", reorder=reorder)
            normalized = list(dict.fromkeys(normalized))
        reorder_set = set(normalized)
        current_set = set(current)
        if reorder_set == current_set:
            current = normalized
            changed = True
            log.info("queue_maintenance.planner_reordered", new_order=current)
        elif reorder_set <= current_set:
            reordered_subset = [i for i in normalized if i in current_set]
            remainder = [i for i in current if i not in reorder_set]
            current = reordered_subset + remainder
            changed = True
            log.info("queue_maintenance.planner_partial_reorder", new_order=current)

    if changed:
        from sova.config.db_loader import save_task_queue

        try:
            current = await save_task_queue(project_dir, current, based_on=config.task_queue)
            config.task_queue = current
        except Exception:  # noqa: BLE001 (queue is reverted in memory on any persistence failure)
            log.warning("queue_maintenance.planner_persist_failed", exc_info=True)
            return list(config.task_queue)

    return current
