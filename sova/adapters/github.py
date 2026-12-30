"""GitHub Issues adapter for SOVA."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import NamedTuple
from urllib.parse import quote

from sova.adapters.base import (
    PERSONS_CALL_STATES,
    REVIEW_RETURN_LABELS,
    AdapterError,
    AssigneeUnavailableError,
    LabelUnavailableError,
    Milestone,
    NativeRelationships,
    OriginCheck,
    PRReview,
    ReviewReturn,
    Task,
    TaskAdapter,
    TaskFilters,
    TaskState,
)
from sova.adapters.label_catalog import LABEL_CATALOG, REQUIRED_LABELS
from sova.adapters.priority import Priority
from sova.config.models import EXCLUSIVE_LABELS_BY_KEY
from sova.utils.gh import TRUSTED_AUTHOR_ASSOCIATIONS, is_bot_author, resolve_gh_env, same_login
from sova.utils.logging import get_logger
from sova.utils.shell import ShellResult, run

log = get_logger(component="adapter.github")

_COL_TODO = "to do"  # with space; "todo" (no space) is a separate board column name
_COL_BACKLOG = "backlog"
_COL_READY = "ready"

# Labels the not-found retry in `_do_create_issue()`, and a person's
# `change_labels()`, is permitted to mint on the repo: SOVA's own priority levels plus the settings page's required
# taxonomy. Anything else (e.g. the planner's free-text `area: <component>`)
# is dropped from the retry instead of being created, since the repo's label
# set must never be mutated by unvalidated caller-supplied text.
_AUTO_CREATABLE_LABELS: frozenset[str] = frozenset(
    {p.github_label for p in Priority} | {label["name"] for label in REQUIRED_LABELS}
)

# Matches the label name gh reports as missing, e.g. "label 'X' not found" or
# "could not add label: 'X' not found".
_LABEL_NOT_FOUND_RE = re.compile(r"'([^']+)' not found", re.IGNORECASE)

# Maps TaskState to the GitHub label used to represent it.
_STATE_LABELS: dict[TaskState, str] = {
    TaskState.TRIAGED: "agent:triaged",
    TaskState.RESEARCHED: "agent:researched",
    TaskState.IN_PROGRESS: "agent:in-progress",
    TaskState.IN_REVIEW: "agent:in-review",
    TaskState.ON_QA: "agent:on-qa",
    TaskState.NEEDS_SPEC: "agent:needs-spec",
    TaskState.HUMAN_ONLY: "agent:human-only",
}

# Reverse map: label -> state (for reading state from labels).
_LABEL_TO_STATE: dict[str, TaskState] = {v: k for k, v in _STATE_LABELS.items()}

# Maps TaskState to candidate board column names (case-insensitive match).
_STATE_TO_BOARD_NAMES: dict[TaskState, list[str]] = {
    TaskState.BACKLOG: [_COL_BACKLOG, "todo", _COL_TODO],
    TaskState.TRIAGED: ["triaged", _COL_READY, "todo", _COL_TODO],
    TaskState.RESEARCHED: ["researched", _COL_READY, "todo", _COL_TODO],
    TaskState.IN_PROGRESS: ["in progress", "doing"],
    TaskState.IN_REVIEW: ["in review", "review", "verification"],
    TaskState.ON_QA: ["on qa", "qa", "verification"],
    TaskState.DONE: ["done", "completed"],
    TaskState.NEEDS_SPEC: ["todo", _COL_TODO, _COL_BACKLOG],
    TaskState.HUMAN_ONLY: ["todo", _COL_TODO, _COL_BACKLOG],
}

# ``gh issue view`` also accepts pull request numbers.  Dependency references
# can therefore resolve to a merged PR even though ``gh issue list`` correctly
# excludes PRs.  Both tracker states are terminal from SOVA's perspective.
_TERMINAL_TASK_STATES = {"CLOSED", "MERGED"}

# The fields every issue read asks ``gh`` for (``_parse_issue()`` reads them). ``gh`` has no author association field.
_ISSUE_FIELDS = "number,title,body,state,labels,assignees,author,milestone,url,createdAt"
# Issues one paginated read returns at most (gh's own ceiling for --limit); reaching it is logged, not silent.
_PAGINATE_LIMIT = 5000
# Issues per author association query (one GraphQL alias each, one scalar field per alias).
_ORIGIN_CHUNK = 100
# Label events read per page of an issue's history, newest page first.
_LABEL_EVENT_PAGE = 100
# Pages of label events read before the answer is reported unreadable (held, retried), never guessed.
_LABEL_EVENT_MAX_PAGES = 10
# GitHub stamps the two events of one label write with the same second or the next one (353 of 353 state moves on
# this repository). A person who removes a label and then opens a PR takes longer than this.
_ONE_LABEL_WRITE = timedelta(seconds=5)
# Repository roles that may label an existing issue, so a label one of them applied is a maintainer's decision.
_LABELING_ROLES = frozenset({"admin", "maintain", "write", "triage"})

# Issues per native relationship query (one GraphQL alias each), and relationships read per issue and kind.
# A longer relationship list is not paged: its issue is reported unverified rather than cut to one page.
_NATIVE_RELATIONSHIP_CHUNK = 25
_NATIVE_RELATIONSHIP_PAGE = 100
# Chunks read at once, so a repository with many open issues does not pay one round trip per chunk in series.
_NATIVE_RELATIONSHIP_CONCURRENCY = 4
# The issue's own relationship lists the query reads: the issues blocking it, and its sub-issues (an open
# child blocks its parent).
_NATIVE_RELATIONSHIP_FIELDS = ("blockedBy", "subIssues")
# An epic is a tracking container whose children list it under `## Dependencies` (child depends on epic), so
# its sub-issues are not blockers: the reverse edge would form a cycle. Its `blockedBy` edges are kept.
# A deliberate departure from the #1347 spec, which kept epic sub-issue edges for `validate()` to report.
# Mirrors `is_epic()` in sova/supervisor/labels.py, which this layer cannot import; `_is_epic_label()` uses
# the same matching rule, and tests/test_adapters.py pins the two together.
_EPIC_LABEL = "type: epic"
_NATIVE_LABEL_PAGE = 100
# One issue's open native blockers: those in this repository by number, those elsewhere as `owner/repo#N`.
_NativeBlockers = tuple[frozenset[int], frozenset[str]]


class _LabelEvent(NamedTuple):
    """One change of an issue's labels: *label* was added, or removed."""

    at: datetime
    added: bool
    label: str


@dataclass
class _ProjectBoardMeta:
    """Cached metadata for a GitHub Projects V2 board."""

    project_id: str
    status_field_id: str
    options: dict[str, str] = field(default_factory=dict)


# One lock per (repository, issue) for a whole priority update. The dashboard builds an adapter per request, so
# the per-instance label lock cannot order two requests; this one is shared by every instance in the process.
_PRIORITY_LOCKS: dict[tuple[str, str], asyncio.Lock] = {}


def _priority_lock(repo: str, task_id: str) -> asyncio.Lock:
    return _PRIORITY_LOCKS.setdefault((repo, task_id), asyncio.Lock())


def _is_permission_refusal(error: str) -> bool:
    """Whether gh's error text says the account may not do this. A rate limit is a 403 too, and is not that."""
    text = error.lower()
    return "rate limit" not in text and ("http 403" in text or "does not have the correct permissions" in text)


@contextmanager
def _label_refusal_explained(task_id: str) -> Iterator[None]:
    """Turn a permission failure of a label write into a refusal that carries the reason."""
    try:
        yield
    except RuntimeError as e:
        if not _is_permission_refusal(str(e)):
            raise
        raise LabelUnavailableError(
            f"GitHub did not change the labels of #{task_id}: this project's GitHub account may not edit them"
        ) from e


class GitHubAdapter(TaskAdapter):
    """Task adapter backed by GitHub Issues and the ``gh`` CLI."""

    def __init__(
        self, repo: str, github_user: str = "", project_number: int = 0, *, require_configured_auth: bool = False
    ) -> None:
        super().__init__(repo=repo, github_user=github_user)
        self.project_number = project_number
        self._require_configured_auth = require_configured_auth
        self._board_meta: _ProjectBoardMeta | None = None
        self._label_locks: dict[str, asyncio.Lock] = {}

    def _label_lock(self, task_id: str) -> asyncio.Lock:
        """Per-issue lock serializing this instance's label read-modify-write calls.

        ``_set_state_label`` reads the full label list, then PATCHes a
        replacement array computed from that snapshot; a concurrent
        ``_add_label`` call landing between the read and the PATCH is
        invisible to the snapshot, so the PATCH silently drops it. The same
        applies in reverse to ``remove_label``: a removal that completes
        inside that window is reversed when the PATCH writes back the
        stale, pre-removal label from its snapshot. GitHub's REST API has no
        conditional/If-Match support for this endpoint (unsafe methods do not
        support conditional requests), so the read-then-write window cannot be
        closed by a single API call. Serializing all three methods on this
        lock closes it for calls made through this adapter instance; it does
        not protect against another process, another SOVA instance, or a
        human editing labels in the GitHub UI concurrently. Never evicted,
        matching the identity-keyed tracker pattern used elsewhere (e.g.
        ``github_quota.py``) since the memory cost per issue is negligible.
        """
        return self._label_locks.setdefault(task_id, asyncio.Lock())

    async def _gh(self, *args: str, **kwargs: object) -> ShellResult:
        """Run a ``gh`` CLI command with per-project auth."""
        env = await resolve_gh_env(self.github_user)
        if self._require_configured_auth and self.github_user and env is None:
            raise AdapterError(f"Could not resolve the GitHub token for {self.github_user!r}")
        result = await run("gh", *args, env=env, **kwargs)
        self._track_rate_limit(result)
        return result

    def _track_rate_limit(self, result: ShellResult) -> None:
        from sova.supervisor.github_quota import track_rate_limit

        track_rate_limit(result, self.github_user)

    async def list_tasks(self, filters: TaskFilters | None = None) -> list[Task]:
        filters = filters or TaskFilters()

        args = [
            "issue",
            "list",
            "--repo",
            self.repo,
            "--state",
            filters.state,
            "--json",
            _ISSUE_FIELDS,
        ]

        if filters.paginate:
            args.append("--limit")
            args.append(str(_PAGINATE_LIMIT))
        else:
            args.append("--limit")
            args.append(str(filters.limit))

        if filters.milestone:
            args.extend(["--milestone", filters.milestone])
        if filters.labels:
            args.extend(["--label", ",".join(filters.labels)])

        result = await self._gh(*args)
        if not result.success:
            event = "list_tasks.rate_limited" if result.is_rate_limited else "list_tasks.failed"
            log.warning(event, stderr=result.stderr[:200])
            msg = f"Failed to fetch issues from {self.repo}: {result.stderr[:200]}"
            raise AdapterError(msg)

        try:
            issues = json.loads(result.stdout)
        except json.JSONDecodeError as e:
            log.warning("list_tasks.bad_json", stdout=result.stdout[:200])
            msg = f"Failed to parse issue list from {self.repo}: {e}"
            raise AdapterError(msg) from e

        if filters.paginate and len(issues) >= _PAGINATE_LIMIT:
            log.warning("list_tasks.paginate_ceiling", repo=self.repo, limit=_PAGINATE_LIMIT)
        tasks = [_parse_issue(issue) for issue in issues]
        if filters.with_origin and tasks:
            await self._fill_author_associations(tasks)
        return tasks

    async def _fill_author_associations(self, tasks: list[Task]) -> None:
        """Set each task's ``author_association``; one that cannot be read stays empty (unknown), and is logged."""
        owner, name = self._owner_and_name()
        by_number = {int(t.id): t for t in tasks if t.id.isdigit()}
        numbers = sorted(by_number)
        for start in range(0, len(numbers), _ORIGIN_CHUNK):
            chunk = numbers[start : start + _ORIGIN_CHUNK]
            aliases = " ".join(f"i{n}: issue(number: {n}) {{ authorAssociation }}" for n in chunk)
            query = (
                f"query($owner: String!, $name: String!) {{ repository(owner: $owner, name: $name) {{ {aliases} }} }}"
            )
            result = await self._gh(
                "api", "graphql", "-f", f"query={query}", "-f", f"owner={owner}", "-f", f"name={name}"
            )
            repository = _graphql_repository(result)
            if repository is None:
                log.warning("author_association.failed", issues=len(chunk), stderr=(result.stderr or "")[:200])
                continue
            for number in chunk:
                node = repository.get(f"i{number}")
                association = node.get("authorAssociation") if isinstance(node, dict) else None
                if isinstance(association, str):
                    by_number[number].author_association = association

    def _owner_and_name(self) -> tuple[str, str]:
        return self.repo.split("/", 1) if "/" in self.repo else (self.github_user, self.repo)

    async def check_origin(self, task: Task, *, accept_label: str) -> OriginCheck:
        """Trusted when the author is ``github_user`` or an OWNER, MEMBER or COLLABORATOR, or a maintainer applied
        *accept_label*.

        Only an account with triage access or higher can label an existing issue, except through an issue
        template, which applies its labels in the author's name: so the label counts only when its latest
        ``labeled`` event was made by ``github_user`` or by an account that holds such a role. Anything that
        cannot be read is untrusted.
        """
        if task.author and self.github_user and same_login(task.author, self.github_user):
            return OriginCheck(trusted=True, reason="opened by github_user")
        association = task.author_association or "unknown"
        if association in TRUSTED_AUTHOR_ASSOCIATIONS:
            return OriginCheck(trusted=True, reason=f"author_association={association}")
        untrusted = OriginCheck(trusted=False, reason=f"author_association={association}")
        wanted = accept_label.casefold()
        if not wanted or wanted not in {label.casefold() for label in task.labels}:
            return untrusted
        actor = await self._label_actor(task.id, accept_label)
        if actor is None:
            return OriginCheck(
                trusted=False, reason=f"{untrusted.reason}, {accept_label} applier could not be read (held, retried)"
            )
        if not actor:
            return OriginCheck(
                trusted=False, reason=f"{untrusted.reason}, {accept_label} applied by an unknown account"
            )
        if self.github_user and same_login(actor, self.github_user):
            return OriginCheck(trusted=True, reason=f"{accept_label} applied by {actor}")
        can_label = await self._can_label(actor)
        if can_label is None:
            return OriginCheck(
                trusted=False,
                reason=f"{untrusted.reason}, {actor}'s role could not be read (held, retried)",
            )
        if can_label:
            return OriginCheck(trusted=True, reason=f"{accept_label} applied by {actor}")
        return OriginCheck(trusted=False, reason=f"{untrusted.reason}, {accept_label} applied by {actor}")

    async def _label_actor(self, task_id: str, label: str) -> str | None:
        """The login that last applied *label* to issue *task_id*: ``""`` if no event names it, None if unreadable.

        Reads the labeled events newest page first and stops at the first page that names the label, so an issue
        with more labeled events than one page still finds the acceptance event.
        """
        wanted = label.casefold()
        cursor = ""
        for _ in range(_LABEL_EVENT_MAX_PAGES):
            page = await self._label_event_page(task_id, "LABELED_EVENT", cursor)
            if page is None:
                return None
            nodes, cursor = page
            for node in reversed(nodes):
                if _event_label(node) == wanted:
                    return str((node.get("actor") or {}).get("login") or "")
            if not cursor:
                return ""
        log.warning("label_actor.too_many_events", issue=task_id)
        return None

    async def _label_event_page(self, task_id: str, item_types: str, before: str) -> tuple[list, str] | None:
        """One page of an issue's label events, oldest first, and the cursor of the page before it.

        *before* is that cursor (``""`` for the newest page), and an empty one says there is no older page. None
        when the page cannot be read.
        """
        owner, name = self._owner_and_name()
        query = (
            "query($owner: String!, $name: String!, $number: Int!, $before: String) {"
            " repository(owner: $owner, name: $name) { issue(number: $number) {"
            f" timelineItems(itemTypes: [{item_types}], last: {_LABEL_EVENT_PAGE}, before: $before) {{"
            " pageInfo { hasPreviousPage startCursor } nodes { __typename"
            " ... on LabeledEvent { createdAt label { name } actor { login } }"
            " ... on UnlabeledEvent { createdAt label { name } } } } } } }"
        )
        args = ["api", "graphql", "-f", f"query={query}", "-f", f"owner={owner}", "-f", f"name={name}"]
        args += ["-F", f"number={task_id}"]
        if before:
            args += ["-f", f"before={before}"]
        result = await self._gh(*args)
        repository = _graphql_repository(result)
        issue = repository.get("issue") if repository else None
        timeline = issue.get("timelineItems") if isinstance(issue, dict) else None
        nodes = timeline.get("nodes") if isinstance(timeline, dict) else None
        if not isinstance(nodes, list):
            log.warning("label_events.failed", issue=task_id, stderr=(result.stderr or "")[:200])
            return None
        page_info = timeline.get("pageInfo")
        older = page_info.get("hasPreviousPage") if isinstance(page_info, dict) else None
        cursor = str(page_info.get("startCursor") or "") if older else ""
        if not isinstance(older, bool) or (older and not cursor):
            log.warning("label_events.bad_page_info", issue=task_id)
            return None
        return nodes, cursor

    async def _label_events(self, task_id: str) -> list[_LabelEvent] | None:
        """Every label added to or removed from the issue, oldest first. None when any part is unreadable."""
        events: list[_LabelEvent] = []
        cursor = ""
        for _ in range(_LABEL_EVENT_MAX_PAGES):
            page = await self._label_event_page(task_id, "LABELED_EVENT, UNLABELED_EVENT", cursor)
            if page is None:
                return None
            nodes, cursor = page
            try:
                events[:0] = [
                    _LabelEvent(datetime.fromisoformat(node["createdAt"]), node["__typename"] == "LabeledEvent", label)
                    for node in nodes
                    if (label := _event_label(node))
                ]
            except (KeyError, TypeError, ValueError):
                log.warning("label_events.bad_event", issue=task_id, exc_info=True)
                return None
            if not cursor:
                return events
        log.warning("label_events.too_many", issue=task_id)
        return None

    async def states_taken_by_review(self, task_id: str) -> ReviewReturn | None:
        """See the base method. The issue's label history is the record, so nothing is stored when a start moves it."""
        events = await self._label_events(task_id)
        if events is None:
            return None
        last = {label: _last_change(label, events) for label in REVIEW_RETURN_LABELS}
        return ReviewReturn(
            owed=tuple(state for state in PERSONS_CALL_STATES if _owed_after_review(_STATE_LABELS[state], events)),
            carried=frozenset(label for label, change in last.items() if change and change.added),
        )

    async def _can_label(self, login: str) -> bool | None:
        """Whether *login* holds a repository role that may label an issue; None when it cannot be read."""
        result = await self._gh("api", f"repos/{self.repo}/collaborators/{quote(login, safe='')}/permission")
        try:
            role = str(json.loads(result.stdout).get("role_name") or "") if result.success else ""
        except (json.JSONDecodeError, AttributeError):
            role = ""
        if not role:
            log.warning("label_actor.permission_unreadable", login=login, stderr=(result.stderr or "")[:200])
            return None
        return role in _LABELING_ROLES

    async def get_task(self, task_id: str) -> Task:
        result = await self._gh(
            "issue",
            "view",
            task_id,
            "--repo",
            self.repo,
            "--json",
            _ISSUE_FIELDS,
        )
        if not result.success:
            raise RuntimeError(f"Failed to fetch issue #{task_id}: {result.stderr[:200]}")

        try:
            issue = json.loads(result.stdout)
        except json.JSONDecodeError as e:
            log.warning("get_task.bad_json", issue=task_id, stdout=result.stdout[:200])
            raise RuntimeError(f"Failed to parse issue #{task_id} from {self.repo}: {e}") from e
        return _parse_issue(issue)

    async def get_native_relationships(
        self,
        issue_ids: Collection[int],
        *,
        should_skip: Callable[[], bool] | None = None,
    ) -> NativeRelationships:
        """Read the open ``blocked_by`` issues and open sub-issues of *issue_ids*, one GraphQL query per chunk.

        Every issue comes back either in ``blockers`` or in ``unverified``: a failed, rate-limited,
        partial or truncated answer for an issue makes it unverified, never an issue without blockers.
        """
        ids = sorted({int(i) for i in issue_ids})
        chunks = [
            ids[start : start + _NATIVE_RELATIONSHIP_CHUNK] for start in range(0, len(ids), _NATIVE_RELATIONSHIP_CHUNK)
        ]
        semaphore = asyncio.Semaphore(_NATIVE_RELATIONSHIP_CONCURRENCY)

        async def read_chunk(chunk: list[int]) -> dict[int, _NativeBlockers]:
            async with semaphore:
                # Checked as each chunk starts, so a cooldown beginning mid-build holds every chunk not yet sent.
                if should_skip is not None and should_skip():
                    log.warning("native_relationships.skipped", reason="github_cooldown", issues=len(chunk))
                    return {}
                try:
                    return await self._read_native_relationship_chunk(chunk)
                except Exception:  # noqa: BLE001 (a failed chunk holds only its own issues; other chunks keep theirs)
                    log.warning("native_relationships.chunk_failed", issues=len(chunk), exc_info=True)
                    return {}

        reads = await asyncio.gather(*(read_chunk(chunk) for chunk in chunks))
        blockers: dict[int, frozenset[int]] = {}
        external: dict[int, frozenset[str]] = {}
        unverified: set[int] = set()
        for chunk, read in zip(chunks, reads, strict=True):
            for issue, (local, remote) in read.items():
                blockers[issue] = local
                if remote:
                    external[issue] = remote
            unverified.update(issue for issue in chunk if issue not in read)
        return NativeRelationships(blockers=blockers, unverified=frozenset(unverified), external=external)

    async def _read_native_relationship_chunk(self, chunk: list[int]) -> dict[int, _NativeBlockers]:
        """Open blockers per issue of *chunk*; an issue missing from the result could not be read."""
        owner, name = self.repo.split("/", 1) if "/" in self.repo else (self.github_user, self.repo)
        page = (
            f"(first: {_NATIVE_RELATIONSHIP_PAGE}) "
            "{ pageInfo { hasNextPage } nodes { number state repository { nameWithOwner } } }"
        )
        labels = f"labels(first: {_NATIVE_LABEL_PAGE}) {{ pageInfo {{ hasNextPage }} nodes {{ name }} }}"
        fields = " ".join(f + page for f in _NATIVE_RELATIONSHIP_FIELDS)
        aliases = " ".join(f"i{issue}: issue(number: {issue}) {{ {labels} {fields} }}" for issue in chunk)
        query = f"query($owner: String!, $name: String!) {{ repository(owner: $owner, name: $name) {{ {aliases} }} }}"
        # Compared against each blocker's repository, so a bare configured repo name still matches its own issues.
        repo_name = f"{owner}/{name}"
        result = await self._gh("api", "graphql", "-f", f"query={query}", "-f", f"owner={owner}", "-f", f"name={name}")
        if result.is_rate_limited:
            log.warning("native_relationships.rate_limited", issues=len(chunk))
            return {}
        # A partial answer (one alias not found) exits non-zero but still prints the data for the other aliases.
        try:
            data = json.loads(result.stdout)
        except (json.JSONDecodeError, TypeError):
            data = None
        repository = (data.get("data") or {}).get("repository") if isinstance(data, dict) else None
        if not isinstance(repository, dict):
            log.warning("native_relationships.failed", issues=len(chunk), stderr=(result.stderr or "")[:200])
            return {}
        errored = _errored_aliases(data.get("errors"))
        if errored is None:
            log.warning("native_relationships.unattributed_error", issues=len(chunk), errors=str(data["errors"])[:200])
            return {}
        read: dict[int, _NativeBlockers] = {}
        for issue in chunk:
            alias = f"i{issue}"
            found = None if alias in errored else _open_native_blockers(issue, repository.get(alias), repo_name)
            if found is None:
                log.warning("native_relationships.issue_unverified", issue=issue)
            else:
                read[issue] = found
        return read

    async def transition_state(self, task_id: str, new_state: TaskState) -> None:
        log.info("transition_state", issue=task_id, new_state=str(new_state), repo=self.repo)
        if new_state == TaskState.DONE:
            result = await self._gh("issue", "close", task_id, "--repo", self.repo)
            if not result.success:
                raise RuntimeError(f"Failed to close issue #{task_id}: {result.stderr[:200]}")
            await self._move_on_board(task_id, new_state)
            return

        label = _STATE_LABELS.get(new_state)
        if label:
            await self._set_state_label(task_id, label)

        await self._move_on_board(task_id, new_state)

    async def transition_state_if(
        self,
        task_id: str,
        new_state: TaskState,
        eligible: Callable[[Task], bool],
        *,
        read_deadline: float | None = None,
    ) -> tuple[Task, bool]:
        """See the base method: *eligible* judges the very labels the PATCH replaces.

        A state with no label only moves the board, as in ``transition_state()``, and no issue is closed here.
        """
        new_label = _STATE_LABELS.get(new_state)
        # The deadline covers the wait for the label lock and the read, then is lifted for the write.
        async with asyncio.timeout_at(read_deadline) as deadline, self._label_lock(task_id):
            data = await self._read_for_label_write(task_id, "number,labels,state")
            deadline.reschedule(None)
            task = _parse_issue(data)
            if not eligible(task):
                return task, False
            if new_label:
                await self._write_state_label(task_id, data, new_label)
        log.info("transition_state", issue=task_id, new_state=str(new_state), repo=self.repo)
        await self._move_on_board(task_id, new_state)
        return task, True

    async def assign(self, task_id: str, agent_role: str) -> bool:
        # GitHub assignees are users, not roles. Assign the configured
        # github_user and add the role as a label.
        if not self.github_user:
            log.warning("assign.no_user_configured", issue=task_id)
            return False
        result = await self._gh(
            "issue",
            "edit",
            task_id,
            "--repo",
            self.repo,
            "--add-assignee",
            self.github_user,
        )
        if not result.success:
            log.warning(
                "assign.failed",
                issue=task_id,
                user=self.github_user,
                stderr=result.stderr[:200],
            )
            return False
        await self._add_label(task_id, f"role:{agent_role}")
        log.info("assign.completed", issue=task_id, user=self.github_user, role=agent_role, repo=self.repo)
        return True

    async def assign_to_user(self, task_id: str, username: str) -> None:
        log.info("assign_to_user", issue=task_id, user=username, repo=self.repo)
        result = await self._gh(
            "issue",
            "edit",
            task_id,
            "--repo",
            self.repo,
            "--add-assignee",
            username,
        )
        if not result.success:
            log.warning("assign_to_user.failed", issue=task_id, user=username, stderr=result.stderr[:200])

    async def set_assignee(self, task_id: str, name: str) -> None:
        """See the base method. One PATCH replaces the whole set, so the issue is never left between two people.

        GitHub drops an assignee it does not accept without an error (no push access), so the answer is checked.
        """
        wanted = [name] if name else []
        result = await self._gh(
            "api",
            f"repos/{self.repo}/issues/{task_id}",
            "--method",
            "PATCH",
            "--input",
            "-",
            stdin=json.dumps({"assignees": wanted}),
        )
        refused = (
            f"GitHub did not assign #{task_id} to {name}: they, or this project's GitHub account, "
            f"may lack access to {self.repo}"
        )
        unchanged = (
            f"GitHub did not change the assignees of #{task_id}: this project's GitHub account "
            f"may lack write access to {self.repo}"
        )
        if not result.success:
            if _is_permission_refusal(result.stderr):
                raise AssigneeUnavailableError(unchanged)
            if name and "http 422" in result.stderr.lower():
                raise AssigneeUnavailableError(refused)
            raise RuntimeError(f"Failed to set the assignee of issue #{task_id}: {result.stderr[:200]}")
        try:
            assigned = [a["login"] for a in json.loads(result.stdout)["assignees"]]
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            raise RuntimeError(f"Failed to parse the assignees of issue #{task_id}: {e}") from e
        if name and not any(same_login(login, name) for login in assigned):
            raise AssigneeUnavailableError(refused)
        if len(assigned) != len(wanted):
            log.warning("set_assignee.not_changed", issue=task_id, assigned=assigned, repo=self.repo)
            raise AssigneeUnavailableError(unchanged)
        log.info("set_assignee", issue=task_id, user=name, repo=self.repo)

    async def add_reviewer(self, task_id: str, pr_number: int, username: str) -> None:
        log.info("add_reviewer", issue=task_id, pr=pr_number, user=username, repo=self.repo)
        result = await self._gh(
            "pr",
            "edit",
            str(pr_number),
            "--repo",
            self.repo,
            "--add-reviewer",
            username,
        )
        if not result.success:
            log.warning("add_reviewer.failed", pr=pr_number, user=username, stderr=result.stderr[:200])

    async def add_label(self, task_id: str, label: str) -> None:
        await self._add_label(task_id, label)

    async def remove_label(self, task_id: str, label: str) -> None:
        """Remove a label from an issue.

        Serialized on the same per-issue lock as ``_set_state_label`` so a
        removal that completes inside that method's read-then-PATCH window is
        never reversed by the PATCH restoring the label from its now-stale
        ``final_labels`` snapshot (see ``_label_lock``).
        """
        log.info("remove_label", issue=task_id, label=label, repo=self.repo)
        async with self._label_lock(task_id):
            await self._gh(
                "issue",
                "edit",
                task_id,
                "--repo",
                self.repo,
                "--remove-label",
                label,
            )

    async def change_labels(self, task_id: str, *, add: Sequence[str] = (), remove: Sequence[str] = ()) -> None:
        with _label_refusal_explained(task_id):
            carried: dict[str, str] = {}
            if add and remove:
                async with self._label_lock(task_id):
                    data = await self._read_for_label_write(task_id, "labels")
                carried = {lbl["name"].casefold(): lbl["name"] for lbl in data.get("labels", [])}
                remove = [label for label in remove if label.casefold() in carried]
            for label in add:
                await self._add_label(task_id, label, create_missing=label in _AUTO_CREATABLE_LABELS)
            removed: list[str] = []
            try:
                for label in remove:
                    await self._delete_label(task_id, label)
                    removed.append(label)
            except RuntimeError:
                await self._undo_label_change(task_id, add, removed, carried)
                raise
        log.info("change_labels", issue=task_id, added=list(add), removed=list(remove), repo=self.repo)

    async def _undo_label_change(
        self, task_id: str, added: Sequence[str], removed: Sequence[str], carried: dict[str, str]
    ) -> None:
        """Put a half-done swap back: restore what it removed and take back what it added. Failures are logged."""
        for label in removed:
            if name := carried.get(label.casefold()):
                try:
                    await self._add_label(task_id, name, create_missing=False)
                except (RuntimeError, LabelUnavailableError):
                    log.warning("change_labels.rollback_failed", issue=task_id, label=name, exc_info=True)
        for label in added:
            if label.casefold() not in carried:
                try:
                    await self._delete_label(task_id, label)
                except RuntimeError:
                    log.warning("change_labels.rollback_failed", issue=task_id, label=label, exc_info=True)

    async def _do_post_comment(self, task_id: str, body: str) -> None:
        log.info("post_comment", issue=task_id, body_len=len(body), repo=self.repo)
        await self._gh(
            "issue",
            "comment",
            task_id,
            "--repo",
            self.repo,
            "--body",
            body,
        )

    async def _do_post_pr_comment(self, pr_number: int, body: str) -> None:
        log.info("post_pr_comment", pr=pr_number, body_len=len(body), repo=self.repo)
        result = await self._gh(
            "pr",
            "comment",
            str(pr_number),
            "--repo",
            self.repo,
            "--body",
            body,
        )
        if not result.success:
            raise RuntimeError(f"Failed to post PR comment on #{pr_number}: {result.stderr[:300]}")

    async def _do_post_pr_review(
        self,
        pr_number: int,
        body: str,
        event: str,
        comments: list[dict],
        fallback_body: str | None = None,
    ) -> None:
        payload = json.dumps({"body": body, "event": event, "comments": comments})
        result = await self._gh(
            "api",
            f"repos/{self.repo}/pulls/{pr_number}/reviews",
            "--method",
            "POST",
            "--input",
            "-",
            stdin=payload,
        )
        posted_comment_count = len(comments)
        if not result.success and comments:
            log.warning(
                "post_pr_review.inline_failed_retrying_body_only",
                pr=pr_number,
                comment_count=len(comments),
                stderr=result.stderr[:200],
            )
            body_payload = json.dumps({"body": fallback_body or body, "event": event, "comments": []})
            result = await self._gh(
                "api",
                f"repos/{self.repo}/pulls/{pr_number}/reviews",
                "--method",
                "POST",
                "--input",
                "-",
                stdin=body_payload,
            )
            posted_comment_count = 0
        if not result.success:
            raise RuntimeError(f"Failed to post PR review on #{pr_number}: {result.stderr[:300]}")
        log.info(
            "post_pr_review",
            pr=pr_number,
            review_event=event,
            body_len=len(body),
            comment_count=posted_comment_count,
            repo=self.repo,
        )

    async def _do_edit_body(self, task_id: str, body: str) -> None:
        result = await self._gh(
            "issue",
            "edit",
            task_id,
            "--repo",
            self.repo,
            "--body",
            body,
        )
        if not result.success:
            raise RuntimeError(f"Failed to edit body of issue #{task_id}: {result.stderr[:200]}")
        log.info("edit_body", issue=task_id, body_len=len(body), repo=self.repo)

    async def get_state(self, task_id: str) -> TaskState:
        result = await self._gh(
            "issue",
            "view",
            task_id,
            "--repo",
            self.repo,
            "--json",
            "state,labels",
        )
        if not result.success:
            raise RuntimeError(f"Failed to get state for issue #{task_id}: {result.stderr[:200]}")

        try:
            data = json.loads(result.stdout)
        except json.JSONDecodeError as e:
            log.warning("get_state.bad_json", issue=task_id, stdout=result.stdout[:200])
            raise RuntimeError(f"Failed to parse state for issue #{task_id}: {e}") from e

        if data.get("state") in _TERMINAL_TASK_STATES:
            return TaskState.DONE

        return _state_from_labels(lbl["name"] for lbl in data.get("labels", []))

    async def link_pr(self, task_id: str, pr_url: str) -> None:
        # GitHub auto-links via "Closes #N" in PR body. Post a comment
        # as a secondary reference for visibility.
        log.info("link_pr", issue=task_id, pr_url=pr_url, repo=self.repo)
        await self._gh(
            "issue",
            "comment",
            task_id,
            "--repo",
            self.repo,
            "--body",
            f"Linked PR: {pr_url}",
        )

    async def get_pr_reviews(self, pr_number: int) -> list[PRReview]:
        result = await self._gh(
            "api",
            f"repos/{self.repo}/pulls/{pr_number}/reviews",
            "--paginate",
        )
        if not result.success:
            log.warning("get_pr_reviews.failed", pr=pr_number, stderr=result.stderr[:200])
            return []

        try:
            reviews = json.loads(result.stdout)
        except json.JSONDecodeError:
            log.warning("get_pr_reviews.bad_json", pr=pr_number, stdout=result.stdout[:200], exc_info=True)
            return []

        if not isinstance(reviews, list):
            log.warning("get_pr_reviews.unexpected_type", pr=pr_number, type=type(reviews).__name__)
            return []

        from sova.llm.guard import sanitize_external_input

        parsed: list[PRReview] = []
        for r in reviews:
            if not isinstance(r, dict):
                continue
            reviewer = r.get("user", {}).get("login", "")
            state = r.get("state", "")
            submitted_at = r.get("submitted_at", "")
            if not reviewer or not state or not submitted_at:
                log.warning("get_pr_reviews.malformed_entry", pr=pr_number, reviewer=reviewer, state=state)
                continue
            parsed.append(
                PRReview(
                    reviewer=reviewer,
                    state=state,
                    body=sanitize_external_input(r.get("body", "") or "", source="github_pr_review"),
                    submitted_at=submitted_at,
                    is_bot=is_bot_author(r.get("user")),
                )
            )
        return parsed

    async def get_comments(self, task_id: str) -> list[str]:
        result = await self._gh(
            "issue",
            "view",
            task_id,
            "--repo",
            self.repo,
            "--json",
            "comments",
        )
        if not result.success:
            log.warning("get_comments.failed", issue=task_id, stderr=result.stderr[:200])
            return []
        try:
            data = json.loads(result.stdout)
        except json.JSONDecodeError:
            log.warning("get_comments.json_decode_error", issue=task_id)
            return []
        from sova.llm.guard import sanitize_external_input

        comments = data.get("comments") or []
        return [
            sanitize_external_input(c.get("body", ""), source="github_comment")
            for c in reversed(comments)
            if c.get("body")
        ]

    def _build_create_issue_args(self, title: str, body: str, labels: list[str]) -> list[str]:
        args = [
            "issue",
            "create",
            "--repo",
            self.repo,
            "--title",
            title,
        ]
        if body:
            args.extend(["--body", body])
        for label in labels:
            # One --label flag per label, never a comma-joined value: gh's
            # StringSlice flag re-splits a joined value on commas, so a label
            # containing a comma (e.g. the planner's free-text component)
            # would silently become two labels gh never received as written.
            args.extend(["--label", label])
        return args

    async def _do_create_issue(
        self,
        title: str,
        body: str = "",
        labels: list[str] | None = None,
        issue_type: str = "",
        parent_key: str = "",
        priority: Priority = Priority.UNDEFINED,
    ) -> Task:
        # priority is unused: GitHub has no native priority field, so callers put it in labels.
        labels = labels or []
        applied = list(labels)
        dropped: list[str] = []
        args = self._build_create_issue_args(title, body, applied)
        result = await self._gh(*args)
        # A failed create whose stdout already carries an issue URL means gh
        # created the issue and only failed resolving a label afterwards (the
        # "could not add label" stderr reads like a post-creation failure,
        # not a create-time abort). Retrying in that case would create a
        # second, orphaned issue and return the wrong one, so the retry loop
        # below only runs when there is no URL to fall through to.
        already_created = result.stdout.strip().startswith("https://github.com/")
        if not result.success and applied and not already_created:
            # gh issue create resolves every label before creating and aborts
            # the whole creation on the first one the repo doesn't already have
            # (e.g. a caller-supplied 'priority: blocker' label that predates
            # this repo's label set). Auto-create the missing label and retry
            # if it's one SOVA owns; otherwise drop it from the retry rather
            # than minting unvalidated caller-supplied text (e.g. the
            # planner's free-text component) as a permanent repo label.
            # Bounded by len(labels) so a persistent unrelated failure cannot
            # loop forever.
            attempted: set[str] = set()
            for _ in labels:
                match = _LABEL_NOT_FOUND_RE.search(result.stderr)
                if match is None:
                    break
                reported = match.group(1)
                missing = next(
                    (lbl for lbl in applied if lbl.lower() == reported.lower() and lbl not in attempted),
                    None,
                )
                if missing is None:
                    break
                attempted.add(missing)
                if missing in _AUTO_CREATABLE_LABELS:
                    try:
                        await self._create_label(missing)
                    except RuntimeError:
                        log.warning("create_issue.label_auto_create_failed", label=missing, exc_info=True)
                        break
                else:
                    log.warning("create_issue.unknown_label_dropped", label=missing, repo=self.repo)
                    applied.remove(missing)
                    dropped.append(missing)
                args = self._build_create_issue_args(title, body, applied)
                result = await self._gh(*args)
                if result.success:
                    break

        if not result.success and not already_created:
            raise RuntimeError(f"Failed to create issue: {result.stderr[:200]}")

        # gh issue create outputs the issue URL; extract the number and fetch full details.
        url = result.stdout.strip()
        if not url or not url.startswith("https://github.com/"):
            raise RuntimeError(f"Failed to parse issue URL from gh output: {url!r}")
        issue_number = url.rstrip("/").split("/")[-1]
        if not issue_number.isdigit():
            raise RuntimeError(f"Failed to parse issue number from URL: {url!r}")

        if not Priority.has_label(applied):
            # Checked against `applied` (the labels the issue actually ended up
            # with), not the originally requested `labels`: the retry loop above
            # can drop a priority-prefixed label that was never recognized or
            # was removed as unknown, in which case a default must still apply.
            # Applied after creation, through the tolerant _add_label path (which
            # auto-creates the label if the repo doesn't have it yet), rather than
            # passed to `gh issue create --label`, which aborts the whole creation
            # on any label the repo doesn't already have.
            try:
                await self._add_label(issue_number, Priority.UNDEFINED.github_label)
            except Exception:  # noqa: BLE001 (the issue already exists; a label failure must not lose it)
                log.warning("create_issue.default_priority_label_failed", issue=issue_number, exc_info=True)

        task = await self.get_task(issue_number)
        if dropped:
            task.metadata["dropped_labels"] = dropped
        return task

    async def get_available_transitions(self, task_id: str) -> list[dict[str, str]]:
        # GitHub uses labels for state, not workflow transitions.
        return []

    async def list_milestones(self, state: str = "open") -> list[Milestone]:
        # GitHub API only supports state=open|closed, not "all".
        # For "all", fetch both open and closed milestones.
        if state == "all":
            open_ms = await self._fetch_milestones("open")
            closed_ms = await self._fetch_milestones("closed")
            return open_ms + closed_ms
        return await self._fetch_milestones(state)

    async def _fetch_milestones(self, state: str) -> list[Milestone]:
        result = await self._gh(
            "api",
            f"repos/{self.repo}/milestones",
            "--method",
            "GET",
            "-f",
            f"state={state}",
            "-f",
            "per_page=100",
            "--paginate",
        )
        if not result.success:
            log.warning("list_milestones.failed", stderr=result.stderr[:200])
            return []

        try:
            data = json.loads(result.stdout)
        except json.JSONDecodeError:
            log.warning("list_milestones.bad_json", stdout=result.stdout[:200])
            return []

        if not isinstance(data, list):
            return []

        return [
            Milestone(
                title=m.get("title", ""),
                state=m.get("state", "open"),
                description=m.get("description", "") or "",
            )
            for m in data
            if isinstance(m, dict) and m.get("title")
        ]

    async def create_milestone(self, title: str, description: str = "") -> Milestone:
        payload = json.dumps({"title": title, "description": description})
        result = await self._gh(
            "api",
            f"repos/{self.repo}/milestones",
            "--method",
            "POST",
            "--input",
            "-",
            stdin=payload,
        )
        if not result.success:
            raise RuntimeError(f"Failed to create milestone '{title}': {result.stderr[:200]}")

        try:
            data = json.loads(result.stdout)
        except json.JSONDecodeError:
            raise RuntimeError(f"Failed to parse milestone creation response: {result.stdout[:200]}")

        return Milestone(
            title=data.get("title", title),
            state=data.get("state", "open"),
            description=data.get("description", "") or "",
        )

    async def set_milestone(self, task_id: str, milestone_title: str) -> None:
        result = await self._gh(
            "issue",
            "edit",
            task_id,
            "--repo",
            self.repo,
            "--milestone",
            milestone_title,
        )
        if not result.success:
            raise RuntimeError(
                f"Failed to set milestone '{milestone_title}' on issue #{task_id}: {result.stderr[:200]}"
            )

    async def set_priority(self, task_id: str, priority: Priority) -> None:
        """Leave the issue with exactly one ``priority:`` label, the one for ``priority``.

        Every priority label other than the target (any spacing or case, recognized or not) is dropped and the
        target added, by label rather than by replacing the whole set: the target is added first
        (``_add_label``), then each stale label is deleted on its own (``_delete_label``). A full-array PATCH
        computed from a read would restore any label another writer changed after the read (another adapter
        instance, another process, a human), such as a workflow state label, and no lock can cover writers in
        other processes. Adding before deleting means a reader never sees the issue without a priority label;
        between the two it can see both, which ``Priority.from_labels()`` resolves to the more urgent. An issue
        that already carries only the target is untouched. The whole read, add and delete runs under one lock per
        repository and issue shared by every adapter instance in the process (the dashboard builds one per
        request), so two requests cannot interleave and delete each other's target; a writer in another process
        is not covered.
        """
        async with _priority_lock(self.repo, task_id):
            await self._set_priority_locked(task_id, priority)

    async def _set_priority_locked(self, task_id: str, priority: Priority) -> None:
        target = priority.github_label
        result = await self._gh("issue", "view", task_id, "--repo", self.repo, "--json", "labels")
        if not result.success:
            raise RuntimeError(f"Failed to read labels for issue #{task_id}: {result.stderr[:200]}")
        try:
            current = [lbl["name"] for lbl in json.loads(result.stdout).get("labels", [])]
        except (json.JSONDecodeError, KeyError, TypeError, AttributeError) as e:
            raise RuntimeError(f"Failed to parse labels for issue #{task_id}: {e}") from e

        # GitHub matches label names without case sensitivity, so "Priority: High" is the target "priority: high":
        # treating it as stale would add the target (a no-op on the same label) and then delete it.
        target_key = target.casefold()
        stale = [name for name in current if name.casefold() != target_key and Priority.has_label([name])]
        has_target = any(name.casefold() == target_key for name in current)
        if not stale and has_target:
            return
        if not has_target:
            await self._add_label(task_id, target)
        for name in stale:
            await self._delete_label(task_id, name)
        log.info("set_priority", issue=task_id, priority=priority.value, removed=stale)

    async def _delete_label(self, task_id: str, label: str) -> None:
        """Remove one label from an issue through the REST endpoint, raising on failure.

        Unlike ``remove_label`` this checks the result. A label already gone (404) counts as removed. Held on
        the per-issue label lock, so the delete never lands inside ``_set_state_label``'s read-then-PATCH window.
        """
        async with self._label_lock(task_id):
            result = await self._gh(
                "api", f"repos/{self.repo}/issues/{task_id}/labels/{quote(label, safe='')}", "--method", "DELETE"
            )
        if result.success or "http 404" in result.stderr.lower():
            return
        raise RuntimeError(f"Failed to remove label '{label}' from issue #{task_id}: {result.stderr[:200]}")

    async def _add_label(self, task_id: str, label: str, *, create_missing: bool = True) -> None:
        """Add a label to an issue, creating the label on the repo if it doesn't exist (``create_missing``).

        Serialized on the same per-issue lock as ``_set_state_label`` so this
        add can never land inside that method's read-then-PATCH window (see
        ``_label_lock`` for why the window exists and what the lock does and
        does not protect).
        """
        # gh reads --add-label as a CSV list, and a label name may hold a comma.
        quoted = label.replace('"', '""')
        value = f'"{quoted}"' if "," in label or '"' in label else label
        async with self._label_lock(task_id):
            result = await self._gh(
                "issue",
                "edit",
                task_id,
                "--repo",
                self.repo,
                "--add-label",
                value,
            )
            if result.success:
                return

            # Match label-specific "not found" errors. gh outputs either
            # "label 'X' not found" or "'X' not found" depending on version.
            stderr_lower = result.stderr.lower()
            label_lower = label.lower()
            if "not found" in stderr_lower and label_lower in stderr_lower:
                if not create_missing:
                    raise LabelUnavailableError(f"{self.repo} has no label '{label}'")
                await self._create_label(label)
                result = await self._gh(
                    "issue",
                    "edit",
                    task_id,
                    "--repo",
                    self.repo,
                    "--add-label",
                    value,
                )
                if result.success:
                    return

            raise RuntimeError(f"Failed to add label '{label}' to issue #{task_id}: {result.stderr[:200]}")

    async def _create_label(self, label: str) -> None:
        """Create a label on the repo, used as a not-found retry fallback.

        Treats "already exists" as success rather than raising: a concurrent
        transition_state() call for the same issue can race this same
        not-found-retry path and create the label first. Since the caller only
        needs the label to exist before its own retry, that outcome is
        equivalent to this call having created it. ``--force`` is deliberately
        not used, since it would overwrite the color/description a concurrent
        creator (or a human) set.
        """
        log.info("label.auto_create", label=label, repo=self.repo)
        # Minted labels reuse the catalog's own color/description when this is
        # a catalog-owned name, so a label this path auto-creates (e.g. the
        # first time the planner picks a priority or area not yet on the
        # repo) looks identical to one created via the settings page, rather
        # than permanently grey with no description.
        catalog_entry = LABEL_CATALOG.get(label, {})
        create = await self._gh(
            "label",
            "create",
            label,
            "--repo",
            self.repo,
            "--description",
            catalog_entry.get("description", ""),
            "--color",
            catalog_entry.get("color", "ededed"),
        )
        if create.success:
            return
        if "already exists" in create.stderr.lower():
            return
        raise RuntimeError(f"Failed to create label '{label}': {create.stderr[:200]}")

    async def _set_state_label(self, task_id: str, new_label: str) -> None:
        """Atomically swap the issue's state label via a single full-array PATCH.

        ``gh issue edit --add-label/--remove-label`` issues two separate
        GraphQL mutations under the hood, even when both flags are passed to
        one invocation, leaving a window where a concurrent reader observes
        zero state labels (or, if two transitions interleave, two conflicting
        ones). GitHub's REST ``PATCH .../issues/{n}`` endpoint replaces the
        entire label set in a single HTTP request, closing that window.

        Serialized on the per-issue lock shared with ``_add_label`` (see
        ``_label_lock``): the read and the PATCH below are computed from one
        snapshot, so a non-state label added by a concurrent ``_add_label``
        call between them would otherwise be silently dropped from the
        replacement array.
        """
        async with self._label_lock(task_id):
            data = await self._read_for_label_write(task_id, "labels")
            await self._write_state_label(task_id, data, new_label)

    async def _read_for_label_write(self, task_id: str, fields: str) -> dict:
        """The issue's *fields* (``labels`` among them), read under the caller's ``_label_lock``."""
        result = await self._gh("issue", "view", task_id, "--repo", self.repo, "--json", fields)
        if not result.success:
            raise RuntimeError(f"Failed to read labels for issue #{task_id}: {result.stderr[:200]}")
        try:
            return json.loads(result.stdout)
        except json.JSONDecodeError as e:
            raise RuntimeError(f"Failed to parse labels for issue #{task_id}: {e}") from e

    async def _write_state_label(self, task_id: str, data: dict, new_label: str) -> None:
        """Replace the state labels in *data*, read under the same ``_label_lock``, with *new_label*."""
        current_labels = [lbl["name"] for lbl in data.get("labels", [])]
        final_labels = [lbl for lbl in current_labels if lbl not in _LABEL_TO_STATE]
        final_labels.append(new_label)

        # Every label already on the issue is known to exist repo-wide; only
        # the newly-added state label can be missing, so it is the only one
        # worth an auto-create retry (mirrors _add_label()'s fallback).
        await self._patch_labels(task_id, final_labels, retry_label=new_label)

    async def _patch_labels(self, task_id: str, labels: list[str], retry_label: str) -> None:
        """Replace an issue's full label set via one REST PATCH call."""
        payload = json.dumps({"labels": labels})
        result = await self._gh(
            "api",
            f"repos/{self.repo}/issues/{task_id}",
            "--method",
            "PATCH",
            "--input",
            "-",
            stdin=payload,
        )
        if result.success:
            return

        stderr_lower = result.stderr.lower()
        if "not found" in stderr_lower and retry_label.lower() in stderr_lower:
            await self._create_label(retry_label)
            result = await self._gh(
                "api",
                f"repos/{self.repo}/issues/{task_id}",
                "--method",
                "PATCH",
                "--input",
                "-",
                stdin=payload,
            )
            if result.success:
                return

        raise RuntimeError(f"Failed to set labels on issue #{task_id}: {result.stderr[:200]}")

    # Project board integration -----------------------------------------------

    async def _move_on_board(self, task_id: str, new_state: TaskState) -> None:
        """Move an issue to the matching column on the GitHub Projects V2 board."""
        if not self.project_number:
            return

        meta = await self._get_board_meta()
        if meta is None:
            return

        option_id = self._resolve_board_option(new_state, meta)
        if option_id is None:
            log.debug("board.no_matching_option", state=str(new_state))
            return

        item_id = await self._get_issue_item_id(task_id, meta.project_id)
        if item_id is None:
            log.debug("board.issue_not_on_board", issue=task_id)
            return

        mutation = """
        mutation($projectId: ID!, $itemId: ID!, $fieldId: ID!, $optionId: String!) {
          updateProjectV2ItemFieldValue(input: {
            projectId: $projectId
            itemId: $itemId
            fieldId: $fieldId
            value: { singleSelectOptionId: $optionId }
          }) { projectV2Item { id } }
        }
        """
        result = await self._gh(
            "api",
            "graphql",
            "-f",
            f"query={mutation}",
            "-f",
            f"projectId={meta.project_id}",
            "-f",
            f"itemId={item_id}",
            "-f",
            f"fieldId={meta.status_field_id}",
            "-f",
            f"optionId={option_id}",
        )
        if result.success:
            log.info("board.moved", issue=task_id, state=str(new_state))
        else:
            log.warning("board.move_failed", issue=task_id, stderr=result.stderr[:200])

    async def _get_board_meta(self) -> _ProjectBoardMeta | None:
        """Fetch and cache project ID, status field ID, and option IDs."""
        if self._board_meta is not None:
            return self._board_meta

        owner = self.repo.split("/")[0] if "/" in self.repo else self.github_user
        if not owner:
            return None

        query = """
        query($owner: String!, $number: Int!) {
          user(login: $owner) {
            projectV2(number: $number) {
              id
              field(name: "Status") {
                ... on ProjectV2SingleSelectField {
                  id
                  options { id name }
                }
              }
            }
          }
        }
        """
        result = await self._gh(
            "api",
            "graphql",
            "-f",
            f"query={query}",
            "-f",
            f"owner={owner}",
            "-F",
            f"number={self.project_number}",
        )
        if not result.success:
            log.warning("board.meta_fetch_failed", stderr=result.stderr[:200])
            return None

        try:
            data = json.loads(result.stdout)
            project = data["data"]["user"]["projectV2"]
            field_data = project["field"]
            options = {opt["name"].lower(): opt["id"] for opt in field_data["options"]}
            self._board_meta = _ProjectBoardMeta(
                project_id=project["id"],
                status_field_id=field_data["id"],
                options=options,
            )
            return self._board_meta
        except (json.JSONDecodeError, KeyError, TypeError):
            log.warning("board.meta_parse_failed", exc_info=True)
            return None

    async def _get_issue_item_id(self, task_id: str, project_id: str) -> str | None:
        """Find the project item ID for an issue on the board."""
        owner, name = self.repo.split("/", 1) if "/" in self.repo else (self.github_user, self.repo)
        query = """
        query($owner: String!, $name: String!, $number: Int!) {
          repository(owner: $owner, name: $name) {
            issue(number: $number) {
              projectItems(first: 10) {
                nodes { id project { id } }
              }
            }
          }
        }
        """
        result = await self._gh(
            "api",
            "graphql",
            "-f",
            f"query={query}",
            "-f",
            f"owner={owner}",
            "-f",
            f"name={name}",
            "-F",
            f"number={task_id}",
        )
        if not result.success:
            return None

        try:
            data = json.loads(result.stdout)
            items = data["data"]["repository"]["issue"]["projectItems"]["nodes"]
            for item in items:
                if item["project"]["id"] == project_id:
                    return item["id"]
        except (json.JSONDecodeError, KeyError, TypeError):
            pass
        return None

    @staticmethod
    def _resolve_board_option(state: TaskState, meta: _ProjectBoardMeta) -> str | None:
        """Match a TaskState to a board status option ID."""
        candidates = _STATE_TO_BOARD_NAMES.get(state, [])
        for name in candidates:
            option_id = meta.options.get(name)
            if option_id:
                return option_id
        return None


def _open_native_blockers(issue: int, node: object, repo: str) -> _NativeBlockers | None:
    """The open issues blocking *issue* in one alias's answer, or None if it is unreadable.

    Returns the blockers in *repo* by number, and those in another repository as ``owner/repo#N``.
    """
    if not isinstance(node, dict):
        return None
    epic = _is_epic_node(issue, node.get("labels"))
    if epic is None:
        return None
    relationships = ("blockedBy",) if epic else _NATIVE_RELATIONSHIP_FIELDS
    blockers: set[int] = set()
    external: set[str] = set()
    for relationship in relationships:
        related_nodes = _complete_connection_nodes(issue, relationship, node.get(relationship))
        found = None if related_nodes is None else _open_related_issues(issue, related_nodes, repo)
        if found is None:
            return None
        blockers.update(found[0])
        external.update(found[1])
    return frozenset(blockers), frozenset(external)


def _complete_connection_nodes(issue: int, relationship: str, connection: object) -> list | None:
    """One relationship connection's ``nodes``, or None if the answer is unreadable or truncated."""
    if not isinstance(connection, dict) or not isinstance(connection.get("nodes"), list):
        return None
    if (connection.get("pageInfo") or {}).get("hasNextPage") is not False:
        log.warning("native_relationships.truncated", issue=issue, relationship=relationship)
        return None
    return connection["nodes"]


def _open_related_issues(issue: int, related_nodes: list, repo: str) -> _NativeBlockers | None:
    """The open issues among one connection's *related_nodes*, or None if any node is unreadable.

    Closed issues and *issue* itself are dropped; split as in :func:`_open_native_blockers`.
    """
    blockers: set[int] = set()
    external: set[str] = set()
    for related in related_nodes:
        if not isinstance(related, dict) or not isinstance(related.get("number"), int):
            return None
        if related.get("state") == "CLOSED":
            continue
        related_repo = (related.get("repository") or {}).get("nameWithOwner")
        if not isinstance(related_repo, str) or not related_repo:
            return None
        if related_repo.lower() == repo.lower():
            # Only a same-repository node can be *issue* itself: another repository's #N is a real blocker.
            if related["number"] != issue:
                blockers.add(related["number"])
            continue
        # No node in this repository's graph can stand for it, but it is known to be open: it still holds.
        log.info(
            "native_relationships.cross_repo_blocker",
            issue=issue,
            related=related["number"],
            related_repo=related_repo,
        )
        external.add(f"{related_repo}#{related['number']}")
    return frozenset(blockers), frozenset(external)


def _is_epic_node(issue: int, labels: object) -> bool | None:
    """Whether one alias's ``labels`` answer carries the epic label, or None if it is unreadable or truncated."""
    if not isinstance(labels, dict) or not isinstance(labels.get("nodes"), list):
        return None
    if (labels.get("pageInfo") or {}).get("hasNextPage") is not False:
        log.warning("native_relationships.labels_truncated", issue=issue)
        return None
    epic = False
    for label in labels["nodes"]:
        name = label.get("name") if isinstance(label, dict) else None
        if not isinstance(name, str):
            return None
        epic = epic or _is_epic_label(name)
    return epic


def _is_epic_label(name: str) -> bool:
    """Whether one label name is the epic label, by the rule `is_epic()` in sova/supervisor/labels.py uses."""
    return name.lower().strip() == _EPIC_LABEL


def _event_label(node: object) -> str:
    """The label a timeline event names, casefolded; ``""`` for none (the label was deleted from the repository)."""
    return str((node.get("label") or {}).get("name") or "").casefold() if isinstance(node, dict) else ""


def _last_change(label: str, events: list[_LabelEvent]) -> _LabelEvent | None:
    """The newest change of *label* in *events*, listed oldest first: of two in one second, the later listed."""
    return max((event for event in reversed(events) if event.label == label), key=lambda event: event.at, default=None)


def _owed_after_review(label: str, events: list[_LabelEvent]) -> bool:
    """Whether an issue in review is owed *label*: it still carries it, or the move to in review took it.

    A label removed any other way was given up: by hand, by "Launch anyway" (which writes in progress), because the
    issue went back to work SOVA picks up (triaged, researched) after the review that took it, or because it now
    carries a newer one of the exclusive labels *label* belongs to.
    """
    last = _last_change(label, events)
    if last is None or last.added:
        return last is not None
    added = [event for event in events if event.added]
    # The state label added closest to the removal is the write that took it; in review wins a tie.
    in_review = _STATE_LABELS[TaskState.IN_REVIEW]
    took = min(
        (e for e in added if e.label in _STATE_LABELS.values() and abs(e.at - last.at) <= _ONE_LABEL_WRITE),
        key=lambda e: (abs(e.at - last.at), e.label != in_review),
        default=None,
    )
    by_review = took is not None and took.label == in_review
    handed_over = (_STATE_LABELS[TaskState.TRIAGED], _STATE_LABELS[TaskState.RESEARCHED])
    if not by_review or any(event.label in handed_over and event.at > last.at for event in added):
        return False
    exclusive = EXCLUSIVE_LABELS_BY_KEY.values()
    rivals = [_last_change(rival, events) for rival in exclusive] if label in exclusive else []
    return not any(rival and rival.added and rival.at > last.at for rival in rivals)


def _graphql_repository(result: ShellResult) -> dict | None:
    """The ``data.repository`` object of a ``gh api graphql`` answer, or None when there is none.

    A partial answer (one alias not found) exits non-zero but still carries the data for the other aliases.
    """
    try:
        data = json.loads(result.stdout)
    except (json.JSONDecodeError, TypeError):
        return None
    repository = (data.get("data") or {}).get("repository") if isinstance(data, dict) else None
    return repository if isinstance(repository, dict) else None


def _errored_aliases(errors: object) -> set[str] | None:
    """The query aliases a GraphQL ``errors`` list names, or None when an error names no alias."""
    if errors is None:
        return set()
    if not isinstance(errors, list):
        # An error the response signalled in a shape that names no alias: the whole chunk is held.
        return None
    aliases: set[str] = set()
    for error in errors:
        path = error.get("path") if isinstance(error, dict) else None
        if not isinstance(path, list) or len(path) < 2 or not isinstance(path[1], str):
            return None
        aliases.add(path[1])
    return aliases


# Which state an open issue carrying several state labels is in. HUMAN_ONLY wins, so a progress label cannot
# override a blocking one; ON_QA comes before the in-review label a merge may have left behind.
_STATE_LABEL_PRIORITY = (
    TaskState.HUMAN_ONLY,
    TaskState.ON_QA,
    TaskState.IN_REVIEW,
    TaskState.IN_PROGRESS,
    TaskState.NEEDS_SPEC,
    TaskState.RESEARCHED,
    TaskState.TRIAGED,
)


def _state_from_labels(labels: Iterable[str]) -> TaskState:
    """The state an open issue's labels put it in; BACKLOG when none is a state label."""
    present = set(labels)
    return next((state for state in _STATE_LABEL_PRIORITY if _STATE_LABELS[state] in present), TaskState.BACKLOG)


def _parse_issue(data: dict) -> Task:
    """Parse a GitHub issue JSON object into a Task."""
    from sova.llm.guard import sanitize_external_input

    labels = [lbl["name"] for lbl in data.get("labels", [])]
    assignees = [a["login"] for a in data.get("assignees", [])]

    milestone_data = data.get("milestone")
    milestone = milestone_data["title"] if milestone_data else ""
    author = str((data.get("author") or {}).get("login") or "")

    # Closed issues and merged PR dependency references are DONE regardless of labels.
    if data.get("state") in _TERMINAL_TASK_STATES:
        state = TaskState.DONE
    else:
        state = _state_from_labels(labels)

    metadata: dict = {}
    if data.get("createdAt"):
        metadata["created_at"] = data["createdAt"]

    body = sanitize_external_input(data.get("body", "") or "", source="github_issue")

    return Task(
        id=str(data["number"]),
        title=data.get("title", ""),
        body=body,
        state=state,
        labels=labels,
        assignees=assignees,
        url=data.get("url", ""),
        milestone=milestone,
        metadata=metadata,
        priority=Priority.from_labels(labels),
        author=author,
    )
