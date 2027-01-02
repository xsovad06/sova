"""Dependency gate: blocks tasks whose non-epic dependencies are not DONE."""

from __future__ import annotations

from sova.supervisor.dependency_graph import DependencyGraph
from sova.supervisor.gates import BlockReason
from sova.supervisor.suitability import unsatisfied_dependencies
from sova.utils.logging import get_logger

log = get_logger(component="supervisor.gates.dependency")


def check_dependency_gate(issue: int, graph: DependencyGraph) -> BlockReason | None:
    """Check if all non-epic dependencies are DONE (no I/O: reads in-memory graph only).

    `unsatisfied_dependencies()` does the walk for this gate and for the classifier, so their rules cannot drift. Its
    `None` (the issue is not in `graph`) fails OPEN here, unlike in `assess_suitability()`: building the graph is the
    caller's job, not a reason to withhold a spawn. It is handled apart from `[]` only so that it is logged.

    An issue whose native relationships could not be read is blocked, since its blockers are unknown, not absent. So is
    one with an open blocker in another repository, which no graph node stands for.
    """
    blocked_by = unsatisfied_dependencies(issue, graph)
    if blocked_by is None:
        log.debug("dependency_gate.data_unavailable", issue=issue)
        return None
    if not blocked_by:
        if graph.relationships_unverified(issue):
            return BlockReason(
                gate="dependency",
                detail="Native blocked-by and sub-issue relationships could not be read (unverified)",
            )
        external = graph.external_blockers(issue)
        if external:
            return BlockReason(gate="dependency", detail=f"Blocked by {external[0]} (open, in another repository)")
        return None

    dep_id = blocked_by[0]
    dep_task = graph.get_task(dep_id)
    if dep_task is None:
        return BlockReason(
            gate="dependency",
            detail=f"Dependency #{dep_id} not found (missing reference)",
        )
    return BlockReason(
        gate="dependency",
        detail=f"Blocked by #{dep_id} (state: {dep_task.state.value})",
    )
