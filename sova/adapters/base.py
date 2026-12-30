"""Base adapter protocol for task source integrations."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import NamedTuple

from sova.adapters.priority import Priority
from sova.config.loader import load_config
from sova.config.models import EXCLUSIVE_LABELS_BY_KEY
from sova.llm.egress import EgressMode, filter_egress
from sova.utils.logging import get_logger

log = get_logger(component="adapter.base")

_EGRESS_BLOCKED = "egress.blocked"


class AdapterError(Exception):
    """Raised when a task source adapter fails an API operation.

    Callers can catch this to distinguish adapter failures (network errors,
    rate limiting, auth issues) from programming errors.
    """


class IssueChangeRefusedError(AdapterError):
    """Raised when the tracker cannot take a requested value for an issue; the issue does not have it.

    The message is written by the adapter (the issue, the value and what the tracker allows), never taken from a
    tracker response body, so ``user_message`` is what a route may show a client as a 400.
    """

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.user_message = message


class PriorityUnavailableError(IssueChangeRefusedError):
    """Raised when the tracker has no equivalent of a requested priority level; nothing was changed."""


class AssigneeUnavailableError(IssueChangeRefusedError):
    """Raised when the tracker has no such person, or does not let them be assigned to the issue."""


class LabelUnavailableError(IssueChangeRefusedError):
    """Raised when the tracker has no such label, or cannot have one with that name."""


class TaskState(StrEnum):
    """Issue lifecycle states managed by agents on the tracker."""

    BACKLOG = "backlog"
    TRIAGED = "triaged"
    RESEARCHED = "researched"
    IN_PROGRESS = "in_progress"
    IN_REVIEW = "in_review"
    ON_QA = "on_qa"
    DONE = "done"
    NEEDS_SPEC = "needs_spec"
    HUMAN_ONLY = "human_only"


# States from which an open PR moves its issue forward to IN_REVIEW (mark_pr_issues_in_review() for ``/pr``, and the
# reviewer).
# HUMAN_ONLY and NEEDS_SPEC are a person's call and ON_QA and DONE are past review;
# transition_state() replaces every state label, so moving those would erase that call.
IN_REVIEW_FROM = frozenset({TaskState.BACKLOG, TaskState.TRIAGED, TaskState.RESEARCHED, TaskState.IN_PROGRESS})

# The states a person sets to keep SOVA from starting on an issue, the one that decides first.
PERSONS_CALL_STATES = (TaskState.HUMAN_ONLY, TaskState.NEEDS_SPEC)
# The labels that decide what an issue is owed after review: the person's calls and the suitability verdicts.
REVIEW_RETURN_LABELS = frozenset(EXCLUSIVE_LABELS_BY_KEY.values()) | {"agent:needs-spec"}


class ReviewReturn(NamedTuple):
    """What an issue is owed once it leaves review, and what the read behind that saw."""

    # The ``PERSONS_CALL_STATES`` to put back, in that order.
    owed: tuple[TaskState, ...] = ()
    # The ``REVIEW_RETURN_LABELS`` the issue carried, so a writer can tell that one changed since.
    carried: frozenset[str] = frozenset()


@dataclass
class Task:
    """A task retrieved from a tracker."""

    id: str
    title: str
    body: str = ""
    state: TaskState = TaskState.BACKLOG
    labels: list[str] = field(default_factory=list)
    assignees: list[str] = field(default_factory=list)
    url: str = ""
    milestone: str = ""
    metadata: dict = field(default_factory=dict)
    # Rich metadata (optional, populated by adapters that support them)
    issue_type: str = ""
    story_points: float | None = None
    sprint: str = ""
    components: list[str] = field(default_factory=list)
    fix_versions: list[str] = field(default_factory=list)
    priority: Priority = Priority.UNDEFINED
    # Who opened the issue: the login, and its relation to the repository (GitHub's ``authorAssociation``: OWNER,
    # MEMBER, COLLABORATOR, CONTRIBUTOR, NONE, ...). Empty is unknown: the GitHub adapter reads the association only
    # for a listing that asks for it (``TaskFilters.with_origin``), and other trackers have none.
    author: str = ""
    author_association: str = ""


@dataclass
class TaskFilters:
    """Filters for listing tasks.

    *with_origin* asks the adapter to fill each task's ``author_association`` too, which can cost a tracker call
    of its own; only automatic pickup needs it.
    """

    milestone: str = ""
    labels: list[str] = field(default_factory=list)
    state: str = "open"
    limit: int = 100
    paginate: bool = False
    with_origin: bool = False


@dataclass(frozen=True)
class OriginCheck:
    """Whether an issue comes from someone trusted to hand work to an agent, and why (``reason`` is for the log)."""

    trusted: bool
    reason: str


@dataclass
class PRReview:
    """A single review on a pull request."""

    reviewer: str
    state: str  # APPROVED | CHANGES_REQUESTED | COMMENTED | DISMISSED
    body: str
    submitted_at: str  # ISO 8601 UTC timestamp (YYYY-MM-DDTHH:MM:SSZ); lexicographic comparison assumed
    is_bot: bool


@dataclass
class Milestone:
    """A milestone (GitHub) or fix version (Jira) on the tracker."""

    title: str
    state: str = "open"  # open | closed
    description: str = ""


@dataclass(frozen=True)
class NativeRelationships:
    """A tracker's own blocking relationships, read for a batch of issues.

    ``blockers`` maps every issue whose read succeeded to the open issues blocking it (open ``blocked_by``
    issues and open sub-issues); an empty set there is the only "no native blockers" answer. ``unverified``
    names the issues whose read failed, was skipped or was truncated: their blockers are unknown, not absent.
    ``external`` maps an issue whose read succeeded to the open blockers it has in another repository
    (``owner/repo#N``): no graph node can stand for them, but they still hold the issue.
    """

    blockers: dict[int, frozenset[int]] = field(default_factory=dict)
    unverified: frozenset[int] = frozenset()
    external: dict[int, frozenset[str]] = field(default_factory=dict)


def _get_egress_mode() -> EgressMode:
    """Load egress mode from config (no cache: supports multi-project mode)."""
    try:
        return load_config().egress.mode
    except Exception:  # noqa: BLE001 (egress filter defaults to warn mode when config is unavailable)
        log.warning("egress.config_load_failed", exc_info=True)
        return "warn"


class TaskAdapter(ABC):
    """Abstract base for task source adapters.

    Each adapter connects to a tracker (GitHub, Jira Cloud) and provides
    both read access and state management. Agents own the issue lifecycle
    on the tracker: every state transition is visible to humans.

    Outbound text methods use the Template Method pattern: the public method
    runs the egress filter, then delegates to the ``_do_*`` abstract method.
    Subclasses implement ``_do_*`` instead of the public method.
    """

    # True when ``edit_body(get_task(...).body)`` returns the body unchanged in substance. Jira is not: its
    # description is read back as flattened text (links, code, emphasis dropped) and written as plain paragraphs,
    # so restoring a snapshot through ``edit_body`` would degrade a description it is meant to protect.
    lossless_body: bool = True

    # Distinguishes issue listings within the same repository or tracker project for dependency graph reads.
    graph_cache_scope: str = ""

    def __init__(self, repo: str, github_user: str = "") -> None:
        self.repo = repo
        self.github_user = github_user

    # Async without awaiting: the default answers at once, but callers await every adapter's override.
    async def get_native_relationships(  # NOSONAR(S7503)
        self,
        issue_ids: Collection[int],
        *,
        should_skip: Callable[[], bool] | None = None,
    ) -> NativeRelationships | None:
        """Read the tracker's native blocking relationships for *issue_ids*.

        ``None`` (this default) means the tracker has no such read, which is not a failed one. *should_skip*,
        checked before each request, lets the caller withhold the read (an API cooldown); the issues it
        skips come back in ``unverified``.
        """
        return None

    # Async without awaiting: the default answers at once, but callers await every adapter's override.
    async def check_origin(self, task: Task, *, accept_label: str) -> OriginCheck:  # NOSONAR(S7503)
        """Whether *task* comes from a trusted origin, so automatic pickup may hand it to an agent.

        A tracker that cannot say who opened an issue is untrusted (this default): automatic pickup fails closed.
        *accept_label* is the label with which a maintainer accepts an issue from an outsider (empty: none).
        """
        return OriginCheck(trusted=False, reason="the tracker reports no issue origin")

    # Async without awaiting: the default answers at once, but callers await every adapter's override.
    async def states_taken_by_review(self, task_id: str) -> ReviewReturn | None:  # NOSONAR(S7503)
        """The ``PERSONS_CALL_STATES`` the task is owed once it leaves review; None when unreadable.

        A person's start on the task's PR replaces such a state with IN_REVIEW; one a person has since given up is
        not owed. Empty by default: only a GitHub issue is moved that way.
        """
        return ReviewReturn()

    @abstractmethod
    async def list_tasks(self, filters: TaskFilters | None = None) -> list[Task]:
        """List open tasks, optionally filtered.

        Raises:
            AdapterError: on API failure (network, rate limit, auth).
                Returns empty list only when the tracker genuinely has
                no matching issues.
        """

    @abstractmethod
    async def get_task(self, task_id: str) -> Task:
        """Get full task details by ID."""

    @abstractmethod
    async def transition_state(self, task_id: str, new_state: TaskState) -> None:
        """Move a task to a new lifecycle state on the tracker."""

    async def transition_state_if(
        self,
        task_id: str,
        new_state: TaskState,
        eligible: Callable[[Task], bool],
        *,
        read_deadline: float | None = None,
    ) -> tuple[Task, bool]:
        """Move a task only when *eligible* accepts it as read for this write; returns that read and whether it moved.

        For a caller whose own check of the task may be out of date by the time it writes. An adapter whose write
        is built from a read of its own overrides this to check that read, and may fill only the task's id, state
        and labels. *read_deadline* (event loop time) bounds what precedes the write, raising TimeoutError with
        nothing written; the write itself is never cancelled by it.
        """
        async with asyncio.timeout_at(read_deadline):
            task = await self.get_task(task_id)
        if not eligible(task):
            return task, False
        await self.transition_state(task_id, new_state)
        return task, True

    @abstractmethod
    async def assign(self, task_id: str, agent_role: str) -> bool:
        """Assign the task to an agent role."""

    @abstractmethod
    async def assign_to_user(self, task_id: str, username: str) -> None:
        """Assign the task to a specific person (distinct from role-labeling via ``assign``)."""

    @abstractmethod
    async def set_assignee(self, task_id: str, name: str) -> None:
        """Make *name* the task's only assignee, or clear the assignees when it is empty.

        *name* is spelled as ``Task.assignees`` spells it (a GitHub login, a Jira display name). Unlike
        ``assign_to_user`` this always replaces who is assigned, and raises when the tracker does not do it:
        ``AssigneeUnavailableError`` for a person it cannot assign.
        """

    @abstractmethod
    async def add_reviewer(self, task_id: str, pr_number: int, username: str) -> None:
        """Request a specific person as a reviewer on the task's pull request."""

    @abstractmethod
    async def add_label(self, task_id: str, label: str) -> None:
        """Add a label to the task."""

    @abstractmethod
    async def remove_label(self, task_id: str, label: str) -> None:
        """Remove a label from the task."""

    @abstractmethod
    async def change_labels(self, task_id: str, *, add: Sequence[str] = (), remove: Sequence[str] = ()) -> None:
        """Add the labels in *add*, then remove those in *remove*, for a person editing the task.

        Every other label stays, one in *remove* the task does not carry is no error, and unlike ``remove_label`` a
        write the tracker does not do raises: ``LabelUnavailableError`` for a label it cannot give the task. Only a
        label SOVA owns is ever created on the tracker for it, except on Jira, whose free-text labels come into
        being on first use.
        """

    # Egress-filtered methods (Template Method pattern) -------------------

    async def post_comment(self, task_id: str, body: str) -> None:
        """Post a comment on the task (egress-filtered)."""
        filtered = filter_egress(body, mode=_get_egress_mode(), destination="post_comment")
        if filtered is None:
            log.warning(_EGRESS_BLOCKED, method="post_comment", task_id=task_id)
            return
        await self._do_post_comment(task_id, filtered)

    @abstractmethod
    async def _do_post_comment(self, task_id: str, body: str) -> None:
        """Post a comment on the task (implementation)."""

    async def post_pr_comment(self, pr_number: int, body: str) -> bool:
        """Post a comment on a pull request (egress-filtered). False when the egress filter blocked it."""
        filtered = filter_egress(body, mode=_get_egress_mode(), destination="post_pr_comment")
        if filtered is None:
            log.warning(_EGRESS_BLOCKED, method="post_pr_comment", pr=pr_number)
            return False
        await self._do_post_pr_comment(pr_number, filtered)
        return True

    @abstractmethod
    async def _do_post_pr_comment(self, pr_number: int, body: str) -> None:
        """Post a comment on a pull request (implementation)."""

    async def post_pr_review(
        self,
        pr_number: int,
        body: str,
        event: str,
        comments: list[dict],
        fallback_body: str | None = None,
    ) -> bool:
        """Post a review on a pull request with optional inline comments (egress-filtered).

        Returns False when the egress filter blocked the post (nothing was sent), True once it was posted.

        ``fallback_body`` is used instead of ``body`` if the implementation needs to
        retry without inline comments (e.g. GitHub rejecting a comment's line/position):
        ``body`` may have collapsed finding text into "see inline comment above" stubs
        that only make sense when the inline comments are actually posted alongside it.
        """
        mode = _get_egress_mode()
        filtered_body = filter_egress(body, mode=mode, destination="post_pr_review.body")
        if filtered_body is None:
            log.warning(_EGRESS_BLOCKED, method="post_pr_review", pr=pr_number)
            return False

        filtered_fallback_body = filtered_body
        if fallback_body is not None and fallback_body != body:
            filtered_fallback_body = filter_egress(fallback_body, mode=mode, destination="post_pr_review.fallback_body")
            if filtered_fallback_body is None:
                log.warning(_EGRESS_BLOCKED, method="post_pr_review.fallback_body", pr=pr_number)
                return False

        filtered_comments = []
        for comment in comments:
            comment_body = comment.get("body", "")
            filtered_comment_body = filter_egress(comment_body, mode=mode, destination="post_pr_review.comment")
            if filtered_comment_body is None:
                log.warning(_EGRESS_BLOCKED, method="post_pr_review.comment", pr=pr_number)
                return False
            filtered_comments.append({**comment, "body": filtered_comment_body})

        await self._do_post_pr_review(
            pr_number, filtered_body, event, filtered_comments, fallback_body=filtered_fallback_body
        )
        return True

    @abstractmethod
    async def _do_post_pr_review(
        self,
        pr_number: int,
        body: str,
        event: str,
        comments: list[dict],
        fallback_body: str | None = None,
    ) -> None:
        """Post a review on a pull request (implementation)."""

    async def edit_body(self, task_id: str, body: str) -> None:
        """Update the issue body/description on the tracker (egress-filtered)."""
        filtered = filter_egress(body, mode=_get_egress_mode(), destination="edit_body")
        if filtered is None:
            log.warning(_EGRESS_BLOCKED, method="edit_body", task_id=task_id)
            return
        await self._do_edit_body(task_id, filtered)

    @abstractmethod
    async def _do_edit_body(self, task_id: str, body: str) -> None:
        """Update the issue body/description (implementation)."""

    @abstractmethod
    async def get_state(self, task_id: str) -> TaskState:
        """Read the current lifecycle state from the tracker."""

    @abstractmethod
    async def link_pr(self, task_id: str, pr_url: str) -> None:
        """Associate a pull request with the task."""

    @abstractmethod
    async def get_pr_reviews(self, pr_number: int) -> list[PRReview]:
        """Fetch all reviews on a pull request."""

    async def create_issue(
        self,
        title: str,
        body: str = "",
        labels: list[str] | None = None,
        issue_type: str = "",
        parent_key: str = "",
        priority: Priority = Priority.UNDEFINED,
    ) -> Task:
        """Create a new issue/task on the tracker (egress-filtered).

        Args:
            title: Issue title/summary.
            body: Issue body/description (markdown for GitHub, plain text for Jira ADF).
            labels: Labels to apply to the new issue.
            issue_type: Issue type name (e.g. "Task", "Bug", "Sub-task"). Adapter-specific.
            parent_key: Parent issue key for sub-task creation (Jira only).
            priority: Priority for the tracker's native priority field (Jira only; GitHub carries
                priority as a label, so the caller passes it in ``labels``). UNDEFINED leaves the
                tracker's default.

        Returns:
            The created Task with populated fields.
        """
        mode = _get_egress_mode()
        filtered_title = filter_egress(title, mode=mode, destination="create_issue.title")
        if filtered_title is None:
            raise RuntimeError("Egress filter blocked issue title")
        filtered_body = filter_egress(body, mode=mode, destination="create_issue.body") if body else body
        if filtered_body is None:
            raise RuntimeError("Egress filter blocked issue body")
        return await self._do_create_issue(
            filtered_title, filtered_body, labels, issue_type, parent_key, priority=priority
        )

    @abstractmethod
    async def _do_create_issue(
        self,
        title: str,
        body: str = "",
        labels: list[str] | None = None,
        issue_type: str = "",
        parent_key: str = "",
        priority: Priority = Priority.UNDEFINED,
    ) -> Task:
        """Create a new issue/task on the tracker (implementation)."""

    @abstractmethod
    async def get_comments(self, task_id: str) -> list[str]:
        """Fetch comment bodies for a task, newest first."""

    @abstractmethod
    async def get_available_transitions(self, task_id: str) -> list[dict[str, str]]:
        """Discover valid workflow transitions for a task.

        Returns a list of transition dicts, each with keys: id, name, to_status.
        For trackers without workflow transitions (e.g. GitHub), returns an empty list.
        """

    @abstractmethod
    async def list_milestones(self, state: str = "open") -> list[Milestone]:
        """List milestones/fix versions on the tracker."""

    @abstractmethod
    async def create_milestone(self, title: str, description: str = "") -> Milestone:
        """Create a milestone/fix version on the tracker."""

    @abstractmethod
    async def set_milestone(self, task_id: str, milestone_title: str) -> None:
        """Assign a milestone/fix version to a task by title."""

    @abstractmethod
    async def set_priority(self, task_id: str, priority: Priority) -> None:
        """Set a task's priority to a level of the ``priority:`` label taxonomy, replacing its current one.

        Raises ``PriorityUnavailableError`` when the tracker has no equivalent of the level, leaving the
        task unchanged.
        """
