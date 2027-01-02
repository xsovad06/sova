"""Human involvement gate: blocks epic, human-only, on-hold and interactive-recommended issues."""

from __future__ import annotations

from sqlalchemy.ext.asyncio import async_sessionmaker

from sova.adapters.base import Task
from sova.knowledge.assessments import get_latest_assessment
from sova.supervisor.gates import BlockReason
from sova.supervisor.labels import local_assessment_applies
from sova.supervisor.suitability import SuitabilityMode, assess_suitability
from sova.utils.logging import get_logger

log = get_logger(component="supervisor.gates.human_involvement")

# The only candidates a local suitability record may block: everything before a PR exists. Nothing ever clears such a
# record, so it must never stop work a person already started from being finished.
_PRE_DEVELOPMENT_CANDIDATES = frozenset({"spawn_triage", "spawn_researcher", "spawn_developer"})


# The modes this gate blocks on. `blocked` can only come from the `agent:on-hold` label here, since the gate classifies
# with `consider_dependencies=False`; dependency blocking is `check_dependency_gate`'s job. Explicit, so a mode that
# becomes blocking later cannot fall through `_BLOCKS.get()`'s `None` into "allow".
_BLOCKING_MODES: frozenset[SuitabilityMode] = frozenset(
    {SuitabilityMode.EPIC, SuitabilityMode.HUMAN, SuitabilityMode.BLOCKED, SuitabilityMode.INTERACTIVE}
)

# (suitability mode, came from the local record) -> (log event, detail template).
_BLOCKS: dict[tuple[SuitabilityMode, bool], tuple[str, str]] = {
    (SuitabilityMode.EPIC, False): (
        "human_involvement_gate.blocked_epic",
        "Issue #{issue} is labeled type: epic (tracking container, not agent work)",
    ),
    (SuitabilityMode.HUMAN, False): (
        "human_involvement_gate.blocked_human_only",
        "Issue #{issue} is labeled agent:human-only",
    ),
    (SuitabilityMode.HUMAN, True): (
        "human_involvement_gate.blocked_human_only_local",
        "Issue #{issue} has a local human-only suitability assessment (clear with `sova assess clear {issue}`)",
    ),
    (SuitabilityMode.BLOCKED, False): (
        "human_involvement_gate.blocked_on_hold",
        "Issue #{issue} is labeled agent:on-hold (held by a lead or an unanswered question)",
    ),
    (SuitabilityMode.INTERACTIVE, False): (
        "human_involvement_gate.blocked_interactive_recommended",
        "Issue #{issue} is labeled agent:interactive-recommended (manual start only)",
    ),
    (SuitabilityMode.INTERACTIVE, True): (
        "human_involvement_gate.blocked_interactive_recommended_local",
        "Issue #{issue} has a local interactive-recommended suitability assessment "
        "(manual start only; clear with `sova assess clear {issue}`)",
    ),
}


async def check_human_involvement_gate(
    issue: int | str,
    labels: list[str],
    *,
    session_factory: async_sessionmaker | None = None,
    project_slug: str = "",
    candidate: str = "",
) -> BlockReason | None:
    """Block issues classified `epic`, `human`, `blocked` or `interactive` by `assess_suitability`.

    human-only, `agent:on-hold` and an epic are deliberately not scoped by `candidate`: a label added after a PR exists
    stops every later stage too. interactive-recommended stops only autonomous scheduling, since a manual start bypasses
    the progression engine.

    `consider_dependencies=False` on purpose: `blocked` outranks `interactive`, so a real graph would report an
    interactive issue with an open dependency as `blocked`. Holding on a dependency is `check_dependency_gate`'s job,
    with a setting of its own; here only `agent:on-hold` gives `blocked`
    (docs/architecture/suitability-one-classifier.md).

    Without a suitability label the local `task_assessments` record decides, for tickets that never get one. A label
    always wins over it, in both directions. Unlike a label it never clears itself, so it counts only for the
    pre-development *candidate*s, and not once a pipeline-state label says the issue has moved on
    (docs/architecture/suitability-local-record.md).

    `issue` may be a Jira-style string id: this gate never builds a `DependencyGraph`, which takes numbers only.
    """
    task = Task(id=str(issue), title="", labels=labels)

    local_assessment: str | None = None
    # When a label already decides, the record could not change the outcome, so skip the query. The predicate is shared
    # with `queue_maintenance`, so the two cannot apply a stale record under different conditions.
    if session_factory is not None and candidate in _PRE_DEVELOPMENT_CANDIDATES and local_assessment_applies(labels):
        try:
            async with session_factory() as session:
                record = await get_latest_assessment(session, issue_number=str(issue), project_slug=project_slug)
            local_assessment = record.suitability if record is not None else None
        # An unreadable local record must fail open on this layer only: a
        # label-based block must still apply regardless of local store health.
        except Exception:  # noqa: BLE001 (unreadable local store must fail open, not block)
            log.warning("human_involvement_gate.local_lookup_failed", issue=issue, exc_info=True)

    suitability = assess_suitability(task, consider_dependencies=False, local_assessment=local_assessment)
    from_local = any(reason.get("source") == "local_assessment" for reason in suitability.reasons)

    block = _BLOCKS.get((suitability.mode, from_local))
    if block is None:
        if suitability.mode not in _BLOCKING_MODES:
            return None
        log.warning(
            "human_involvement_gate.unmapped_blocking_mode",
            issue=issue,
            mode=suitability.mode.value,
            from_local=from_local,
            reasons=suitability.reasons,
        )
        return BlockReason(
            gate="human_involvement",
            detail=f"Issue #{issue} classified as {suitability.mode.value} with no mapped block message "
            f"(reasons: {suitability.reasons})",
        )
    event, detail = block
    log.info(event, issue=issue)
    return BlockReason(gate="human_involvement", detail=detail.format(issue=issue))
