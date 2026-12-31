"""What the Planner role plans from: typed facts about the open work, gathered above ``sova.roles``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from sova.adapters.label_catalog import REQUIRED_LABELS
from sova.adapters.priority import Priority

# The planner always assigns an explicit priority, so UNDEFINED ("no priority label present") is excluded by
# design here, not by omission in the prompt.
PLANNER_PRIORITY_CHOICES: tuple[str, ...] = tuple(p.value for p in Priority if p is not Priority.UNDEFINED)
# No epic: a proposal is work for one pull request, and nobody can start an epic.
PLANNER_TYPE_CHOICES: tuple[str, ...] = tuple(
    label["name"].removeprefix("type: ")
    for label in REQUIRED_LABELS
    if label["name"].startswith("type: ") and label["name"] != "type: epic"
)

MAX_GOAL_CHARS = 2000

# Why an issue waits, as the plan card counts it: work in flight, a hold someone set, something it cannot start
# before, an issue the planner left out, or anything else (an epic, the planner's own reason).
WaitingKind = Literal["progress", "hold", "blocked", "unplaced", "other"]


def normalize_goal(goal: str | None) -> str:
    """The operator's goal without surrounding space, "" for none; ``ValueError`` when it is too long."""
    # The goal travels as one process argument, which cannot hold a NUL.
    text = (goal or "").replace("\x00", "").strip()
    if len(text) > MAX_GOAL_CHARS:
        raise ValueError(f"The planner goal is limited to {MAX_GOAL_CHARS} characters")
    return text


@dataclass(frozen=True, slots=True)
class IssueFacts:
    """One open issue. Its dependencies are only those still open."""

    number: int
    title: str
    # The issue_lane() value ("autonomous", "interactive", "human"), None for an issue that has none.
    lane: str | None = None
    priority: str = Priority.UNDEFINED.value
    open_dependencies: tuple[int, ...] = ()
    # Open pull requests named as dependencies, rather than issues.
    pr_dependencies: tuple[int, ...] = ()
    # None when nothing says which files the issue touches: its overlaps are unknown then, not absent.
    expected_files: tuple[str, ...] | None = None
    # Issues with no open PR that are expected to touch the same files, and open PRs that do.
    overlaps: tuple[int, ...] = ()
    pr_overlaps: tuple[int, ...] = ()
    # The role of the agent running on the issue, "" for none.
    agent: str = ""
    # The role of a run on the issue that waits for the operator's approval, "" for none.
    awaiting_approval: str = ""
    open_prs: tuple[int, ...] = ()
    # Why nobody can start the issue whatever its place in the plan (an epic, a hold, an outside blocker).
    held: str = ""
    # The kind of wait `held` is, None while `held` is empty.
    held_kind: WaitingKind | None = None

    @property
    def in_flight(self) -> bool:
        return bool(self.agent or self.awaiting_approval or self.open_prs)


@dataclass(frozen=True, slots=True)
class PullRequestFacts:
    """One open pull request. ``files_known`` is False when its changed files could not be read."""

    number: int
    title: str
    files_known: bool = True


@dataclass(frozen=True, slots=True)
class PlannerFacts:
    """Everything one planner run plans from."""

    # ISO time the gathering began: of two plans, the one gathered later is the newer.
    started_at: str
    issues: tuple[IssueFacts, ...] = ()
    pull_requests: tuple[PullRequestFacts, ...] = ()
    # The supervisor queue as read, which a queue write made from the plan names as its base.
    queue: tuple[int, ...] = ()
