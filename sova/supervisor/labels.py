"""Label helpers shared by `dependency_graph.py` and `suitability.py`.

A leaf module, so those two can import each other's helpers without a cycle. Priority parsing is in
`sova.adapters.priority`.
"""

from __future__ import annotations

from sova.config.models import EXCLUSIVE_LABELS_BY_KEY


def is_epic(labels: list[str]) -> bool:
    """Return True if labels include 'type: epic' (case-insensitive).

    Epics are tracking containers that group related work. They should not be
    assigned to agents (excluded from ready tasks) and render with visual
    distinction in the dependency graph.
    """
    return any(label.lower().strip() == "type: epic" for label in labels)


def is_human_only(labels: list[str]) -> bool:
    """Return True if labels include 'agent:human-only' (case-insensitive)."""
    return any(label.lower().strip() == "agent:human-only" for label in labels)


def is_needs_spec(labels: list[str]) -> bool:
    """Return True if labels include 'agent:needs-spec' (case-insensitive).

    In progress and in review outrank it in the tracker state, so an issue may carry it without reading as needs_spec.
    """
    return any(label.lower().strip() == "agent:needs-spec" for label in labels)


def is_interactive_recommended(labels: list[str]) -> bool:
    """Return True if labels include 'agent:interactive-recommended' (case-insensitive)."""
    return any(label.lower().strip() == "agent:interactive-recommended" for label in labels)


def is_on_hold(labels: list[str]) -> bool:
    """Return True if labels include 'agent:on-hold' (case-insensitive).

    A non-state label: a held ticket keeps its real pipeline state, and only the
    suitability classifier reads this, reporting `blocked`.
    """
    return any(label.lower().strip() == "agent:on-hold" for label in labels)


def is_ready(labels: list[str]) -> bool:
    """Return True if labels include 'agent:ready' (case-insensitive)."""
    return any(label.lower().strip() == "agent:ready" for label in labels)


# Three answers to one question, who works on the issue, so an issue carries at most one of them.
EXCLUSIVE_LABELS: tuple[str, ...] = tuple(EXCLUSIVE_LABELS_BY_KEY.values())


def labels_replaced_by(label: str) -> list[str]:
    """The labels an issue must lose when *label* is added to it: the other two exclusive ones, or none."""
    name = label.lower().strip()
    return [other for other in EXCLUSIVE_LABELS if other != name] if name in EXCLUSIVE_LABELS else []


# Pipeline-state labels that mean the issue has moved past the point where a local suitability record applies, so that
# the record needs no `sova assess clear`.
_PAST_PRE_DEVELOPMENT_LABELS = frozenset(
    {"agent:triaged", "agent:researched", "agent:in-progress", "agent:in-review", "agent:on-qa"}
)


def is_past_pre_development(labels: list[str]) -> bool:
    """Return True if labels include a pipeline-state label past pre-development."""
    normalized = {label.lower().strip() for label in labels}
    return bool(normalized & _PAST_PRE_DEVELOPMENT_LABELS)


def local_assessment_applies(labels: list[str]) -> bool:
    """Return True if a local `task_assessments` record could still change this issue's classification.

    False once any tracker label decides on its own. Shared by the human-involvement gate and the queue maintenance, so
    they cannot apply the same record under different conditions. On GitHub RESEARCHED comes from a label, so this is
    False for every such issue there; it matters for a tracker whose state is no label (Jira).
    """
    return (
        not is_ready(labels)
        and not is_past_pre_development(labels)
        and not is_human_only(labels)
        and not is_interactive_recommended(labels)
        and not is_on_hold(labels)
        and not is_epic(labels)
    )
