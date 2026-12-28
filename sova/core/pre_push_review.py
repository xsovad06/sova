"""The record of the review a developer run makes of its own diff before the first push, and of what became of it.

Kept apart from the ``address_*`` fields of the context, which describe a cycle on an open PR: the steps that finish
such a cycle must never pick up decisions made before there was one.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum

# Key in TaskRun.assessment_json holding the record and the commit the pre-push hook last passed at.
PRE_PUSH_REVIEW_KEY = "pre_push_review"


class ReviewOutcome(StrEnum):
    """How the review ended. ``UNAVAILABLE`` is never read as clean: the reviewer after CI reviews as a first review."""

    NOT_RUN = "not_run"
    UNAVAILABLE = "unavailable"
    CLEAN = "clean"
    FINDINGS = "findings"


@dataclass
class PrePushReview:
    """One pre-push review: its outcome, its findings, and the fix agent's decision on each."""

    outcome: ReviewOutcome
    reason: str = ""
    # The run that reviewed: a resume posts under it, so the summary is found again.
    run_id: int | None = None
    # The branch reviewed: only its own PR gets the summary.
    branch: str = ""
    reviewed_sha: str = ""
    # The tip no review fix sits on top of, stored before the fix agent runs and after a fold.
    settled_sha: str = ""
    # Part of the diff went unreviewed, so the reviewer after CI must not treat this commit as reviewed.
    partial: bool = False
    # Each with the ``ref``, ``fingerprint`` and ``followup`` its decision is matched by.
    findings: list[dict] = field(default_factory=list)
    decisions: list[dict] = field(default_factory=list)
    decision_errors: list[str] = field(default_factory=list)
    # The fix step finished and its decisions are on this record; a resume without it runs the fix step again.
    decided: bool = False
    # Refs whose text the prompt guard kept from the fix agent.
    withheld: list[str] = field(default_factory=list)
    summary_posted: bool = False
    # Refs the posted summary reports as fixed; empty until it is posted.
    addressed_refs: list[str] = field(default_factory=list)

    @property
    def addressed(self) -> list[dict]:
        """The findings the PR's summary reports as fixed, for the handoff to the reviewer."""
        return [f for f in self.findings if f.get("ref") in self.addressed_refs]

    @property
    def has_findings(self) -> bool:
        return self.outcome is ReviewOutcome.FINDINGS

    def to_dict(self) -> dict:
        return {**asdict(self), "outcome": self.outcome.value}

    @classmethod
    def from_dict(cls, state: object) -> PrePushReview | None:
        """The stored record, or None when it is missing or malformed (then no review counts as having run)."""
        if not isinstance(state, dict):
            return None
        try:
            outcome = ReviewOutcome(state.get("outcome"))
        except ValueError:
            return None
        run_id = state.get("run_id")
        stored = state.get("findings")
        findings = _only(stored, dict)
        if outcome is ReviewOutcome.FINDINGS and (not findings or len(findings) != len(stored)):
            return None
        partial = state.get("partial")
        return cls(
            outcome=outcome,
            reason=str(state.get("reason") or ""),
            run_id=run_id if isinstance(run_id, int) and not isinstance(run_id, bool) else None,
            branch=str(state.get("branch") or ""),
            reviewed_sha=str(state.get("reviewed_sha") or ""),
            settled_sha=str(state.get("settled_sha") or ""),
            # Anything but a stored False is read as partly unreviewed.
            partial=partial if isinstance(partial, bool) else True,
            findings=findings,
            decisions=_only(state.get("decisions"), dict),
            decision_errors=_only(state.get("decision_errors"), str),
            decided=state.get("decided") is True,
            withheld=_only(state.get("withheld"), str),
            summary_posted=state.get("summary_posted") is True,
            addressed_refs=_only(state.get("addressed_refs"), str),
        )


def _only(value: object, kind: type) -> list:
    return [item for item in value if isinstance(item, kind)] if isinstance(value, list) else []
