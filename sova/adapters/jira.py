"""Jira Cloud adapter for SOVA task management."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import itertools
import json
import math
import re
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from urllib.parse import quote

import httpx

from sova.adapters.base import (
    AdapterError,
    AssigneeUnavailableError,
    LabelUnavailableError,
    Milestone,
    OriginCheck,
    PriorityUnavailableError,
    PRReview,
    Task,
    TaskAdapter,
    TaskFilters,
    TaskState,
)
from sova.adapters.priority import Priority
from sova.utils.log_dedup import log_once
from sova.utils.logging import get_logger

log = get_logger(component="adapter.jira")

_MAX_USER_SEARCH_RESULTS = 10

# Jira's bulk fetch endpoint returns at most 100 issues per request.
MAX_BULK_FETCH_KEYS = 100

# ADF node types that end a line when flattened to text. Inline nodes
# (text, emoji, mention, hardBreak) are excluded so they stay on their line.
_ADF_BLOCK_TYPES = frozenset({"heading", "paragraph", "listItem", "taskItem", "blockquote", "codeBlock"})

# ADF node types that carry a list marker and indent their nested content.
# taskItem is what Jira's editor emits for its checkbox control, which is the
# usual way an "## Acceptance Criteria" section is written in the rich editor.
_ADF_LIST_ITEM_TYPES = frozenset({"listItem", "taskItem"})

# Inline ADF nodes whose display text lives in attrs rather than a child text
# node: a mention renders as "@Name" and an emoji as ":thumbsup:".
_ADF_ATTR_TEXT_TYPES = frozenset({"mention", "emoji"})

# A list item whose own text already opens with a bullet, ordered, or checkbox
# marker, which Jira's rich editor produces when the author typed it by hand.
_LIST_MARKER_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s")

# Indent applied per level of list nesting, so a nested list reads as nested
# markdown rather than flattening into its parent.
_ADF_LIST_INDENT = "  "

# Marker emitted for a taskItem, keyed by its attrs.state. Jira uses DONE for a
# ticked box; anything else (TODO, or a value this does not recognize) is open.
_ADF_TASK_MARKERS = {"DONE": "- [x] "}
_ADF_TASK_MARKER_DEFAULT = "- [ ] "

# Depth ceiling for the ADF walk. Real Jira content nests a handful of levels;
# this only stops a malformed or hostile payload from exhausting the stack,
# since the document is untrusted input from an external system.
_ADF_MAX_DEPTH = 100

# Emitted in place of a subtree the depth cap refused to walk, so a truncated
# body is distinguishable from a short one by whoever reads it downstream.
_ADF_TRUNCATION_NOTICE = "[content truncated: ADF nesting depth exceeded]"

# ADF's own heading node only ever carries 1 through 6, matching HTML h1-h6.
# Anything else is a malformed payload rather than a real heading level.
_ADF_MIN_HEADING_LEVEL = 1
_ADF_MAX_HEADING_LEVEL = 6

# Page size and page ceiling for the paginated create-metadata endpoints. The ceiling only bounds a
# misbehaving server that never reports a last page; real schemes fit in one or two pages.
_CREATEMETA_PAGE_SIZE = 200
_CREATEMETA_MAX_PAGES = 50


class _CreateMetaUnavailableError(Exception):
    """Create metadata could not be read (request failed or unreadable), as opposed to read and lacking an entry."""


def _is_last_createmeta_page(data: dict, page_len: int, next_start: int) -> bool:
    """Report whether a create-metadata page is the last one, trusting the server's own signals first.

    Jira clamps ``maxResults`` (the create-metadata endpoints commonly to 50), so a page shorter than the size
    asked for is not proof of the end: ``isLast`` decides when present, else ``total``, and only a response
    carrying neither falls back to a short or empty page.
    """
    is_last = data.get("isLast")
    if isinstance(is_last, bool):
        return is_last or page_len == 0
    total = data.get("total")
    if isinstance(total, int) and not isinstance(total, bool):
        return next_start >= total or page_len == 0
    return page_len < _CREATEMETA_PAGE_SIZE


def _starts_with_marker(parts: list[str], start: int) -> bool:
    """Report whether the text from ``start`` onward opens with a list marker."""
    for part in itertools.islice(parts, start, None):
        if not part:
            continue
        return bool(_LIST_MARKER_RE.match(part))
    return False


def _coerce_text(value: object) -> str:
    """Return ``value`` if it is a string, else ``""``.

    ADF is untrusted input from an external system: a ``text`` or ``attrs.text``
    field can be ``null`` (or any other non-string JSON value) despite the key
    being present, which ``dict.get(key, default)`` does not catch since the
    default only applies when the key is missing. An unguarded ``None`` here
    does not fail at the eventual ``"".join(parts)`` as it first appears: the
    very next node's ``end_line()`` call reads ``parts[-1].endswith("\\n")`` and
    raises ``AttributeError`` on ``None`` before ``join`` is ever reached.
    """
    return value if isinstance(value, str) else ""


def _coerce_heading_level(value: object) -> int:
    """Return ``value`` clamped to ADF's 1-6 heading range, or 1 if unusable.

    ``bool`` is excluded even though it is an ``int`` subclass: a heading level
    of ``True``/``False`` is not a real ADF value and would otherwise silently
    pass the ``isinstance(value, int)`` check.
    """
    if isinstance(value, int) and not isinstance(value, bool):
        return max(_ADF_MIN_HEADING_LEVEL, min(_ADF_MAX_HEADING_LEVEL, value))
    return _ADF_MIN_HEADING_LEVEL


@contextmanager
def _lost_connection_as_adapter_error(action: str) -> Iterator[None]:
    """A caller of the adapter handles ``AdapterError`` and does not know the HTTP client behind it."""
    try:
        yield
    except httpx.HTTPError as e:
        raise AdapterError(f"Failed to {action}: {e}") from e


def _is_exact_identity_match(query: str, result: dict) -> bool:
    """Check whether a Jira ``/user/search`` result is an exact identity match for ``query``.

    ``/user/search`` matches on a prefix basis, so this narrows a possibly broad
    candidate list down to results that exactly equal the query (case-insensitive)
    on email, email local-part, or display name, closing off collisions where the
    query is a substring of an unrelated user's identity.
    """
    query_norm = query.strip().lower()
    if not query_norm:
        return False
    email = str(result.get("emailAddress") or "").lower()
    email_local = email.split("@", 1)[0]
    display_name = str(result.get("displayName") or "").lower()
    return query_norm in {email, email_local, display_name} - {""}


_STATE_LABELS: dict[TaskState, str] = {
    TaskState.TRIAGED: "agent:triaged",
    TaskState.RESEARCHED: "agent:researched",
    TaskState.IN_PROGRESS: "agent:in-progress",
    TaskState.IN_REVIEW: "agent:in-review",
    TaskState.ON_QA: "agent:on-qa",
    TaskState.NEEDS_SPEC: "agent:needs-spec",
    TaskState.HUMAN_ONLY: "agent:human-only",
}

_LABEL_TO_STATE: dict[str, TaskState] = {v: k for k, v in _STATE_LABELS.items()}

_JIRA_STATUS_TO_STATE: dict[str, TaskState] = {
    "To Do": TaskState.BACKLOG,
    "Backlog": TaskState.BACKLOG,
    "Open": TaskState.BACKLOG,
    "Refinement": TaskState.NEEDS_SPEC,
    "New": TaskState.NEEDS_SPEC,
    "In Progress": TaskState.IN_PROGRESS,
    "Code Review": TaskState.IN_REVIEW,
    "Review": TaskState.IN_REVIEW,
    "On QA": TaskState.ON_QA,
    "QA": TaskState.ON_QA,
}

_DEFAULT_TRANSITIONS: dict[TaskState, list[str]] = {
    TaskState.BACKLOG: ["To Do", "Backlog", "Open"],
    TaskState.IN_PROGRESS: ["In Progress", "Start Progress"],
    TaskState.IN_REVIEW: ["In Review", "Review"],
    TaskState.ON_QA: ["On QA", "QA", "Verification", "Ready for QA"],
    TaskState.DONE: ["Done", "Closed", "Resolved", "Close"],
}


def _build_adf_doc(text: str) -> dict:
    """Build an Atlassian Document Format (ADF) document from plain text.

    Splits on double newlines for multi-paragraph support.
    """
    paragraphs = text.split("\n\n") if text else [""]
    content = [{"type": "paragraph", "content": [{"type": "text", "text": p}]} for p in paragraphs if p.strip()]
    if not content:
        content = [{"type": "paragraph", "content": [{"type": "text", "text": ""}]}]
    return {"type": "doc", "version": 1, "content": content}


class JiraAdapter(TaskAdapter):
    """Task adapter backed by Jira Cloud REST API v3."""

    # get_task flattens the ADF description to text and edit_body writes plain paragraphs back.
    lossless_body = False

    def __init__(
        self,
        base_url: str,
        email: str,
        api_token: str,
        project_key: str,
        component: str = "",
        jql_filter: str = "",
        state_transitions: dict[str, str] | None = None,
        status_mapping: dict[str, str] | None = None,
        priority_mapping: dict[str, str] | None = None,
        pr_forge: TaskAdapter | None = None,
    ) -> None:
        # pr_forge is the GitHub adapter for the repository holding this project's pull requests: Jira tracks
        # the issues, but reviews, PR comments and reviewers live on GitHub. None when github_repo names no
        # GitHub repository (a GitLab project), which leaves PR writes with nowhere to go.
        # jql_filter is appended verbatim to queries: callers own validation.
        # component is sanitized; jql_filter is not because it may contain
        # operators, functions, and nested clauses that sanitization would break.
        super().__init__(repo="", github_user="")
        self.base_url = base_url.rstrip("/")
        self.email = email
        self.project_key = project_key
        self.component = component
        self.jql_filter = jql_filter
        self._pr_forge = pr_forge
        self._state_transitions = state_transitions or {}

        effective: dict[str, TaskState] = dict(_JIRA_STATUS_TO_STATE)
        if status_mapping:
            for jira_status, state_str in status_mapping.items():
                effective[jira_status] = TaskState(state_str)
        self._status_mapping = effective
        self._priority_mapping = priority_mapping or {}

        # Two SOVA projects can share a Jira project key but see different issues or interpret their fields
        # differently. Keep credentials and JQL out of the cache key itself.
        # Priority.lookup_jira uses the first matching override, so its mapping order is significant.
        scope = (
            self.base_url,
            email,
            api_token,
            component,
            jql_filter,
            sorted(effective.items()),
            self._priority_mapping,
        )
        self.graph_cache_scope = hashlib.sha256(json.dumps(scope).encode("utf-8")).hexdigest()

        credentials = base64.b64encode(f"{email}:{api_token}".encode()).decode()
        self._headers = {
            "Authorization": f"Basic {credentials}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        self._client: httpx.AsyncClient | None = None
        self._version_cache: dict[str, str] | None = None
        self._create_priority_names: dict[str, list[str] | None] = {}
        self._create_priority_lock = asyncio.Lock()
        self._label_locks: dict[str, asyncio.Lock] = {}

    def _label_lock(self, issue_key: str) -> asyncio.Lock:
        """Per-issue lock serializing this instance's ``_set_state_label`` calls.

        ``_set_state_label`` computes its remove/add ops from a GET snapshot
        of the current labels. Two concurrent calls that both read the same
        stale state label each queue a remove for it and an add for their own
        new label; Jira applies both PUTs against its live state, so the
        second call's removal becomes a no-op and both new state labels
        survive. Serializing on this lock makes the second call's read see
        the first call's already-applied write, closing that window for calls
        made through this adapter instance (not across processes or other
        Jira clients).
        """
        return self._label_locks.setdefault(issue_key, asyncio.Lock())

    @property
    def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=f"{self.base_url}/rest/api/3",
                headers=self._headers,
                timeout=30.0,
            )
        return self._client

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    @staticmethod
    def _sanitize_jql_value(value: str) -> str:
        """Remove characters that could break JQL quoting."""
        return re.sub(r'["\\\x00-\x1f]', "", value)

    _SEARCH_FIELDS = [
        "summary",
        "description",
        "status",
        "labels",
        "assignee",
        "fixVersions",
        "key",
        "issuetype",
        "priority",
        "created",
        "story_points",
        "customfield_10028",
        "sprint",
        "components",
        "updated",
    ]

    _MAX_PAGINATED_ISSUES = 2000

    def _build_jql(self, filters: TaskFilters) -> str:
        safe_key = self._sanitize_jql_value(self.project_key)
        jql_parts = [f'project = "{safe_key}"']

        if filters.state == "open":
            jql_parts.append("statusCategory != Done")
        elif filters.state == "closed":
            jql_parts.append("statusCategory = Done")

        if self.component:
            jql_parts.append(f'component = "{self._sanitize_jql_value(self.component)}"')

        if self.jql_filter:
            jql_parts.append(f"({self.jql_filter})")

        if filters.labels:
            for label in filters.labels:
                jql_parts.append(f'labels = "{self._sanitize_jql_value(label)}"')

        if filters.milestone:
            jql_parts.append(f'fixVersion = "{self._sanitize_jql_value(filters.milestone)}"')

        return " AND ".join(jql_parts)

    async def check_origin(self, task: Task, *, accept_label: str) -> OriginCheck:  # NOSONAR(S7503)
        """Trusted: filing an issue in a Jira project already takes an account its site admits (operator's choice)."""
        return OriginCheck(trusted=True, reason="jira project issues need a site account")

    async def list_tasks(self, filters: TaskFilters | None = None) -> list[Task]:
        filters = filters or TaskFilters()
        body = {"jql": self._build_jql(filters), "maxResults": 50, "fields": self._SEARCH_FIELDS}
        all_tasks: list[Task] = []
        seen_tokens: set[str] = set()
        while len(all_tasks) < self._MAX_PAGINATED_ISSUES:
            response = await self._http.post("/search/jql", json=body)
            if response.status_code != 200:
                log.warning("list_tasks.failed", status=response.status_code, issues_so_far=len(all_tasks))
                raise AdapterError(f"Failed to fetch issues from Jira: HTTP {response.status_code}")

            data = response.json()
            if not isinstance(data, dict) or not isinstance(issues := data.get("issues"), list):
                raise AdapterError("Failed to fetch issues from Jira: unreadable issue list")
            all_tasks.extend(self._parse_issue(issue) for issue in issues)

            next_page_token = data.get("nextPageToken")
            if not filters.paginate or not next_page_token or not issues:
                break
            if next_page_token in seen_tokens:
                raise AdapterError("Failed to fetch issues from Jira: repeated page cursor")
            seen_tokens.add(next_page_token)
            body["nextPageToken"] = next_page_token

        return all_tasks

    async def get_task(self, task_id: str) -> Task:
        issue_key = self._resolve_key(task_id)
        response = await self._http.get(self._issue_path(issue_key))
        if response.status_code != 200:
            msg = f"Failed to fetch issue {issue_key}: {response.text[:200]}"
            raise RuntimeError(msg)
        return self._parse_issue(response.json())

    def _resolve_state(self, labels: list[str], status: dict, issue_key: str) -> TaskState:
        state = TaskState.BACKLOG
        for label in labels:
            if label in _LABEL_TO_STATE:
                state = _LABEL_TO_STATE[label]
                break

        is_done_category = status.get("statusCategory", {}).get("name") == "Done"
        if is_done_category:
            state = TaskState.DONE
        elif state == TaskState.BACKLOG:
            status_name = status.get("name", "")
            if status_name in self._status_mapping:
                state = self._status_mapping[status_name]
            elif status_name:
                log.warning(
                    "status.unmapped",
                    status=status_name,
                    issue=issue_key,
                    hint="Add task_source.jira_status_mapping via the dashboard settings page or SOVA_ env vars",
                )

        return state

    async def get_state(self, task_id: str) -> TaskState:
        issue_key = self._resolve_key(task_id)
        response = await self._http.get(
            self._issue_path(issue_key),
            params={"fields": "status,labels"},
        )
        if response.status_code != 200:
            msg = f"Failed to get state for {issue_key}: {response.text[:200]}"
            raise RuntimeError(msg)

        fields = response.json().get("fields", {})
        return self._resolve_state(
            fields.get("labels", []),
            fields.get("status", {}),
            issue_key,
        )

    async def transition_state(self, task_id: str, new_state: TaskState) -> None:
        """Move the issue to *new_state* on both tracks SOVA reads state from.

        The ``agent:*`` label is SOVA's own state record and is independent of
        Jira's workflow status: several ``TaskState`` values (``TRIAGED``,
        ``RESEARCHED``, ``NEEDS_SPEC``, ``HUMAN_ONLY``) have no corresponding
        Jira status by design, so ``_trigger_transition`` legitimately finds no
        match for them and returns ``False``. Gating the label update on that
        result meant those states could never be recorded at all: the
        researcher-approves-spec handoff silently left the issue's label at
        its previous state, and the next Gate 3 check on the developer read
        the stale label and refused a legitimately-ready issue. The label
        update is therefore always attempted, and the Jira status transition
        is a best-effort addition layered on top when a matching status exists.
        """
        issue_key = self._resolve_key(task_id)

        await self._trigger_transition(issue_key, new_state)

        await self._set_state_label(issue_key, new_state)

    async def transition_state_if(
        self,
        task_id: str,
        new_state: TaskState,
        eligible: Callable[[Task], bool],
        *,
        read_deadline: float | None = None,
    ) -> tuple[Task, bool]:
        """See the base method: *eligible* judges the very labels the PUT's operations are built from.

        Raises AdapterError when the label write fails, so it never reads as moved. The label is written first, so a
        refused write leaves the workflow status alone. The lock serializes this instance's writers only: a label
        removed in Jira between the read and the PUT can still be written back.
        """
        issue_key = self._resolve_key(task_id)
        # The deadline covers the wait for the label lock and the read, then is lifted for the write.
        async with asyncio.timeout_at(read_deadline) as deadline, self._label_lock(issue_key):
            task = await self.get_task(task_id)
            deadline.reschedule(None)
            if not eligible(task):
                return task, False
            if not await self._write_state_label(issue_key, task.labels, new_state):
                raise AdapterError(f"Could not write the state label of {issue_key}")
        try:
            await self._trigger_transition(issue_key, new_state)
        except (httpx.HTTPError, ValueError):
            # The label, SOVA's own state record, is already written: the workflow status is best effort.
            log.warning("transition.failed", issue=issue_key, state=str(new_state), exc_info=True)
        return task, True

    async def assign(self, task_id: str, agent_role: str) -> bool:
        await self.add_label(task_id, f"role:{agent_role}")
        return True

    async def assign_to_user(self, task_id: str, username: str) -> None:
        issue_key = self._resolve_key(task_id)
        try:
            account_id = await self._resolve_account_id(username)
        except (httpx.HTTPError, RuntimeError):
            log.warning("assign_to_user.lookup_failed", issue=issue_key, user=username, exc_info=True)
            return
        if account_id is None:
            log.warning("assign_to_user.user_not_found", issue=issue_key, user=username)
            return
        response = await self._http.put(
            self._issue_path(issue_key),
            json={"fields": {"assignee": {"accountId": account_id}}},
        )
        if response.status_code not in (200, 204):
            log.warning("assign_to_user.failed", issue=issue_key, user=username, status=response.status_code)

    async def set_assignee(self, task_id: str, name: str) -> None:
        issue_key = self._resolve_key(task_id)
        with _lost_connection_as_adapter_error(f"set the assignee of issue {issue_key}"):
            account_id = await self._resolve_account_id(name) if name else None
            if name and account_id is None:
                raise AssigneeUnavailableError(f"Could not find exactly one Jira user named '{name}'")
            response = await self._http.put(
                self._issue_path(issue_key),
                json={"fields": {"assignee": {"accountId": account_id} if account_id else None}},
            )
        if response.status_code == 400:
            raise AssigneeUnavailableError(
                f"Jira did not assign {issue_key} to {name}: they may not be assignable in this project"
                if name
                else f"Jira did not clear the assignee of {issue_key}: this project may not allow unassigned issues"
            )
        if response.status_code == 403:
            raise AssigneeUnavailableError(
                f"Jira did not change the assignee of {issue_key}: this account may not edit the issue"
            )
        if response.status_code not in (200, 204):
            raise RuntimeError(f"Failed to set the assignee of issue {issue_key}: {response.text[:200]}")

    async def _resolve_account_id(self, query: str) -> str | None:
        """Resolve a Jira Cloud accountId from a username, display name, or email.

        Jira Cloud's REST API v3 identifies users by ``accountId`` only (the
        legacy ``name`` field was removed as part of the GDPR-driven user
        privacy API migration), so the assignee field must be set via a
        resolved accountId rather than the raw identifier passed in.

        ``/user/search`` matches on a prefix basis, so a partial or colliding
        query can return an unrelated user. Requesting multiple candidates and
        keeping only exact matches (against email local-part, full email, or
        display name) rejects an ambiguous result instead of silently
        assigning the first prefix match.

        None means the search found no single match; a search that failed raises.
        """
        response = await self._http.get("/user/search", params={"query": query, "maxResults": _MAX_USER_SEARCH_RESULTS})
        if response.status_code != 200:
            raise RuntimeError(f"Jira user search failed (HTTP {response.status_code})")
        try:
            results = response.json()
        except ValueError as e:
            raise RuntimeError("Jira user search returned an unreadable answer") from e
        exact_matches = [r for r in results if _is_exact_identity_match(query, r)]
        if len(exact_matches) != 1:
            log.warning(
                "resolve_account_id.ambiguous_or_no_exact_match",
                query=query,
                candidate_count=len(results),
                exact_match_count=len(exact_matches),
            )
            return None
        return exact_matches[0]["accountId"]

    async def add_reviewer(self, task_id: str, pr_number: int, username: str) -> None:
        # The Jira key is only logged by the forge: the request goes to *pr_number* on its GitHub repository.
        await self._require_pr_forge("request a reviewer", pr_number).add_reviewer(task_id, pr_number, username)

    async def add_label(self, task_id: str, label: str) -> None:
        issue_key = self._resolve_key(task_id)
        response = await self._http.put(
            self._issue_path(issue_key),
            json={"update": {"labels": [{"add": label}]}},
        )
        if response.status_code not in (200, 204):
            # Raised, as GitHubAdapter does: a swallowed failure let the reviewer log its verdict label as
            # written. Jira's message is kept because an expired token reads as anonymous and fails every write
            # with a bare 400, which the status alone does not explain.
            raise RuntimeError(
                f"Failed to add label '{label}' to {issue_key}: HTTP {response.status_code} {response.text[:200]}"
            )

    async def remove_label(self, task_id: str, label: str) -> None:
        issue_key = self._resolve_key(task_id)
        response = await self._http.put(
            self._issue_path(issue_key),
            json={"update": {"labels": [{"remove": label}]}},
        )
        if response.status_code not in (200, 204):
            log.warning(
                "remove_label.failed",
                issue=issue_key,
                label=label,
                status=response.status_code,
                detail=response.text[:200],
            )

    async def change_labels(self, task_id: str, *, add: Sequence[str] = (), remove: Sequence[str] = ()) -> None:
        """See the base method. One request carries every change, so Jira does all of them or none.

        Jira labels are free text that comes into being on first use, so any label without a space is accepted. They
        are case-sensitive, so a removal names every spelling the issue carries.
        """
        issue_key = self._resolve_key(task_id)
        if spaced := [label for label in add if any(char.isspace() for char in label)]:
            raise LabelUnavailableError(f"A Jira label cannot contain a space: '{spaced[0]}'")
        with _lost_connection_as_adapter_error(f"change the labels of issue {issue_key}"):
            if remove:
                remove = await self._spellings_of(issue_key, remove)
            changes = [{"add": label} for label in add] + [{"remove": label} for label in remove]
            response = await self._http.put(self._issue_path(issue_key), json={"update": {"labels": changes}})
        if response.status_code == 400:
            raise LabelUnavailableError(
                f"Jira did not change the labels of {issue_key}: the labels field may not be editable in this project"
            )
        if response.status_code == 403:
            raise LabelUnavailableError(
                f"Jira did not change the labels of {issue_key}: this account may not edit the issue"
            )
        if response.status_code not in (200, 204):
            raise RuntimeError(f"Failed to change the labels of issue {issue_key}: {response.text[:200]}")

    async def _spellings_of(self, issue_key: str, labels: Sequence[str]) -> list[str]:
        """*labels* plus every other spelling of them the issue carries."""
        response = await self._http.get(self._issue_path(issue_key), params={"fields": "labels"})
        if response.status_code != 200:
            raise RuntimeError(f"Failed to read the labels of issue {issue_key}: HTTP {response.status_code}")
        try:
            carried = response.json()["fields"]["labels"]
        except (ValueError, KeyError, TypeError) as e:
            raise RuntimeError(f"Failed to parse the labels of issue {issue_key}") from e
        wanted = {label.casefold() for label in labels}
        return list(dict.fromkeys([*labels, *(name for name in carried if name.casefold() in wanted)]))

    async def _do_post_comment(self, task_id: str, body: str) -> None:
        issue_key = self._resolve_key(task_id)
        response = await self._http.post(
            f"{self._issue_path(issue_key)}/comment",
            json={"body": _build_adf_doc(body)},
        )
        if response.status_code not in (200, 201):
            log.warning("post_comment.failed", issue=issue_key, status=response.status_code)

    def _require_pr_forge(self, operation: str, pr_number: int) -> TaskAdapter:
        """The GitHub adapter for this project's PRs, or a raised error naming why the write cannot happen.

        A PR write that returned normally without one read as delivered: the reviewer logged a posted review
        and labelled the issue while nothing reached the PR.
        """
        if self._pr_forge is None:
            raise RuntimeError(
                f"Cannot {operation} on PR #{pr_number}: github_repo does not name a GitHub repository (owner/repo)"
            )
        return self._pr_forge

    async def _do_post_pr_comment(self, pr_number: int, body: str) -> None:
        # The body was already egress-filtered by TaskAdapter.post_pr_comment(), so the forge's own
        # unfiltered write is called rather than its public method, which would filter it again.
        await self._require_pr_forge("comment", pr_number)._do_post_pr_comment(pr_number, body)

    async def _do_post_pr_review(
        self,
        pr_number: int,
        body: str,
        event: str,
        comments: list[dict],
        fallback_body: str | None = None,
    ) -> None:
        forge = self._require_pr_forge("post a review", pr_number)
        await forge._do_post_pr_review(pr_number, body, event, comments, fallback_body=fallback_body)

    async def _do_edit_body(self, task_id: str, body: str) -> None:
        issue_key = self._resolve_key(task_id)
        response = await self._http.put(
            self._issue_path(issue_key),
            json={"fields": {"description": _build_adf_doc(body)}},
        )
        if response.status_code not in (200, 204):
            msg = f"Failed to edit body for {issue_key}: {response.text[:200]}"
            raise RuntimeError(msg)

    async def get_pr_reviews(self, pr_number: int) -> list[PRReview]:
        # Raised rather than an empty list without a forge: [] reads as "no prior reviews", so a re-review
        # would be taken for a first one and fail only later, at post time.
        return await self._require_pr_forge("read reviews", pr_number).get_pr_reviews(pr_number)

    async def get_comments(self, task_id: str) -> list[str]:
        issue_key = self._resolve_key(task_id)
        response = await self._http.get(f"{self._issue_path(issue_key)}/comment", params={"orderBy": "-created"})
        if response.status_code != 200:
            log.warning("get_comments.failed", issue=issue_key, status=response.status_code)
            return []
        bodies: list[str] = []
        for comment in response.json().get("comments", []):
            text = self._extract_text(comment.get("body"), issue_key=issue_key)
            if text:
                bodies.append(text)
        return bodies

    async def link_pr(self, task_id: str, pr_url: str) -> None:
        issue_key = self._resolve_key(task_id)
        pr_id = pr_url.rstrip("/").split("/")[-1]
        response = await self._http.post(
            f"{self._issue_path(issue_key)}/remotelink",
            json={
                "object": {
                    "url": pr_url,
                    "title": f"Pull Request: #{pr_id}",
                },
            },
        )
        if response.status_code not in (200, 201):
            log.warning("link_pr.failed", issue=issue_key, status=response.status_code)

    async def list_milestones(self, state: str = "open") -> list[Milestone]:
        response = await self._http.get(f"/project/{self.project_key}/versions")
        if response.status_code != 200:
            log.warning("list_milestones.failed", status=response.status_code, body=response.text[:200])
            return []

        milestones: list[Milestone] = []
        for v in response.json():
            released = v.get("released", False)
            archived = v.get("archived", False)
            version_state = "closed" if released or archived else "open"
            if state != "all" and version_state != state:
                continue
            milestones.append(
                Milestone(
                    title=v.get("name", ""),
                    state=version_state,
                    description=v.get("description", "") or "",
                )
            )
        return milestones

    async def create_milestone(self, title: str, description: str = "") -> Milestone:
        payload: dict = {
            "name": title,
            "project": self.project_key,
        }
        if description:
            payload["description"] = description

        response = await self._http.post(
            "/version",
            json=payload,
        )
        if response.status_code == 403:
            raise PermissionError("Insufficient permissions to create versions. Requires project admin role.")
        if response.status_code not in (200, 201):
            raise RuntimeError(f"Failed to create version '{title}': {response.text[:200]}")

        self._version_cache = None  # invalidate cache after creation

        data = response.json()
        return Milestone(
            title=data.get("name", title),
            state="open",
            description=data.get("description", "") or "",
        )

    async def _get_version_map(self) -> dict[str, str]:
        """Return cached {name: id} map of project versions."""
        if self._version_cache is not None:
            return self._version_cache

        resp = await self._http.get(f"/project/{self.project_key}/versions")
        if resp.status_code != 200:
            raise RuntimeError(f"Failed to list versions: {resp.text[:200]}")

        self._version_cache = {v.get("name", ""): v.get("id", "") for v in resp.json()}
        return self._version_cache

    async def set_milestone(self, task_id: str, milestone_title: str) -> None:
        issue_key = self._resolve_key(task_id)

        version_map = await self._get_version_map()
        version_id = version_map.get(milestone_title)

        if version_id is None:
            raise RuntimeError(f"Fix version '{milestone_title}' not found in project {self.project_key}")

        update_resp = await self._http.put(
            self._issue_path(issue_key),
            json={"update": {"fixVersions": [{"add": {"id": version_id}}]}},
        )
        if update_resp.status_code not in (200, 204):
            raise RuntimeError(
                f"Failed to set milestone '{milestone_title}' on issue {issue_key}: {update_resp.text[:200]}"
            )

    async def set_priority(self, task_id: str, priority: Priority) -> None:
        issue_key = self._resolve_key(task_id)
        with _lost_connection_as_adapter_error(f"set the priority of issue {issue_key}"):
            name = await self._priority_name_for(issue_key, priority)
            update_resp = await self._http.put(
                self._issue_path(issue_key), json={"fields": {"priority": {"name": name}}}
            )
        if update_resp.status_code not in (200, 204):
            raise RuntimeError(f"Failed to set priority '{name}' on issue {issue_key}: {update_resp.text[:200]}")

    async def _priority_name_for(self, issue_key: str, level: Priority) -> str:
        """The name for ``level`` among the priorities the issue's project allows; never an invented one.

        The allowed names come from the issue's edit metadata (``GET /issue/{key}/editmeta``), which applies the
        project's priority scheme. The global ``GET /priority`` list spans every scheme, so a name picked from it
        can be one this project rejects (``High`` where the scheme offers only its alias ``Major``). Several
        names can map to one level (Highest and Critical, Major and High): the name spelled like the level wins,
        else the first the issue allows. An issue whose edit screen has no priority field, or whose scheme has no
        name for the level, raises ``PriorityUnavailableError``. ``UNDEFINED`` has no Jira equivalent, since an
        unrecognized name also resolves to it.
        """
        resp = await self._http.get(f"{self._issue_path(issue_key)}/editmeta")
        if resp.status_code != 200:
            raise RuntimeError(f"Failed to read edit metadata for issue {issue_key}: {resp.text[:200]}")
        data = resp.json()
        fields = data.get("fields") if isinstance(data, dict) else None
        field = fields.get("priority") if isinstance(fields, dict) else None
        if not isinstance(field, dict):
            raise PriorityUnavailableError(f"Issue {issue_key} has no editable priority field")
        allowed = field.get("allowedValues")
        names = [v["name"] for v in allowed or [] if isinstance(v, dict) and v.get("name")]
        name = self._pick_priority_name(names, level)
        if name is None:
            raise PriorityUnavailableError(
                f"Issue {issue_key} allows no priority for '{level.value}' (available: {', '.join(names) or 'none'})"
            )
        return name

    def _pick_priority_name(self, names: list[str], level: Priority) -> str | None:
        """The allowed name for ``level``: the one spelled like the level, else the first that maps to it."""
        if level is Priority.UNDEFINED:
            return None
        candidates = [n for n in names if Priority.from_jira(n, self._priority_mapping) is level]
        if not candidates:
            return None
        return next((n for n in candidates if n.strip().lower() == level.value), candidates[0])

    async def _create_priority_name(self, issue_type: str, level: Priority) -> str | None:
        """The priority name to send when creating an ``issue_type`` issue at ``level``, or None to omit the field.

        The allowed names come from the project's create metadata for that issue type, so the name is one its
        priority scheme accepts; an invented one would make Jira reject the whole create with a 400. A create
        screen without a priority field, a scheme with no name for the level, or unreadable metadata all omit
        the field (logged), leaving Jira's default priority: ticket creation must still succeed.
        """
        if level is Priority.UNDEFINED:
            return None
        type_key = issue_type.strip().lower()
        # The planner creates several issues concurrently: one fetch per issue type, not one per issue.
        async with self._create_priority_lock:
            if type_key in self._create_priority_names:
                names = self._create_priority_names[type_key]
            else:
                try:
                    names = await self._fetch_create_priority_names(issue_type)
                except _CreateMetaUnavailableError:
                    # Not cached: a lookup that failed is not a scheme without a priority field, so the
                    # next create retries it once Jira recovers.
                    log.warning("createmeta.fetch_failed", project=self.project_key, exc_info=True)
                    names = None
                else:
                    self._create_priority_names[type_key] = names
        name = self._pick_priority_name(names, level) if names is not None else None
        if name is None:
            log.warning(
                "create_issue.priority_omitted",
                project=self.project_key,
                issue_type=issue_type,
                priority=level.value,
                available=names,
            )
        return name

    async def _fetch_create_priority_names(self, issue_type: str) -> list[str] | None:
        """Priority names the create screen allows for ``issue_type``; None when it has no priority field.

        Raises ``_CreateMetaUnavailableError`` when the metadata could not be read, so the caller can tell a
        failed lookup (retry later) from a scheme that genuinely has no priority field (cacheable).
        """
        base = f"/issue/createmeta/{quote(self.project_key, safe='')}/issuetypes"
        type_name = issue_type.strip().lower()
        issue_type_entry = await self._find_createmeta_entry(
            base, "issueTypes", lambda t: str(t.get("name", "")).strip().lower() == type_name
        )
        type_id = issue_type_entry.get("id") if issue_type_entry else None
        if not type_id:
            return None
        field = await self._find_createmeta_entry(
            f"{base}/{quote(str(type_id), safe='')}", "fields", lambda f: f.get("fieldId") == "priority"
        )
        if field is None:
            return None
        return [v["name"] for v in field.get("allowedValues") or [] if isinstance(v, dict) and v.get("name")]

    async def _find_createmeta_entry(self, path: str, list_key: str, match: Callable[[dict], bool]) -> dict | None:
        """Page through a create-metadata listing until an entry matches; None once every page is read.

        Both create-metadata endpoints are paginated, so an entry missing from the first page may still be on
        a later one. Raises ``_CreateMetaUnavailableError`` on a failed or unreadable page.
        """
        start = 0
        for _ in range(_CREATEMETA_MAX_PAGES):
            data = await self._fetch_createmeta_page(path, start)
            entries = [e for e in data.get(list_key) or data.get("values") or [] if isinstance(e, dict)]
            hit = next((e for e in entries if match(e)), None)
            if hit is not None:
                return hit
            start += len(entries)
            if _is_last_createmeta_page(data, len(entries), start):
                return None
        log.warning("createmeta.page_limit", project=self.project_key, path=path, pages=_CREATEMETA_MAX_PAGES)
        return None

    async def _fetch_createmeta_page(self, path: str, start: int) -> dict:
        """One page of a create-metadata listing; raises ``_CreateMetaUnavailableError`` when unreadable."""
        try:
            resp = await self._http.get(path, params={"startAt": start, "maxResults": _CREATEMETA_PAGE_SIZE})
        except httpx.HTTPError as e:
            raise _CreateMetaUnavailableError(f"{path}: {e}") from e
        if resp.status_code != 200:
            raise _CreateMetaUnavailableError(f"{path}: HTTP {resp.status_code}")
        try:
            data = resp.json()
        except ValueError as e:
            raise _CreateMetaUnavailableError(f"{path}: unreadable response") from e
        if not isinstance(data, dict):
            raise _CreateMetaUnavailableError(f"{path}: unexpected response shape")
        return data

    _ISSUE_KEY_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]+-\d+$")

    def _resolve_key(self, task_id: str) -> str:
        key = task_id if "-" in task_id else f"{self.project_key}-{task_id}"
        if not self._ISSUE_KEY_RE.match(key):
            raise ValueError(f"Invalid Jira issue key: {key!r}")
        return key

    @staticmethod
    def _issue_path(issue_key: str) -> str:
        return f"/issue/{quote(issue_key, safe='')}"

    def _parse_issue(self, data: dict) -> Task:
        fields = data.get("fields", {})
        labels = fields.get("labels", [])
        assignee = fields.get("assignee")
        fix_versions = fields.get("fixVersions", [])

        key = data.get("key", "")
        status = fields.get("status", {})
        state = self._resolve_state(labels, status, key or "?")

        issue_type = (fields.get("issuetype") or {}).get("name", "")
        priority_name = (fields.get("priority") or {}).get("name", "")
        created = fields.get("created", "")

        milestone = fix_versions[0].get("name", "") if fix_versions else ""
        fix_version_names = [fv.get("name", "") for fv in fix_versions]
        number = key.split("-")[-1] if "-" in key else key

        # Story points: try standard field name, then common custom field
        story_points_raw = fields.get("story_points")
        if story_points_raw is None:
            story_points_raw = fields.get("customfield_10028")
        story_points: float | None = None
        if story_points_raw is not None:
            try:
                story_points = float(story_points_raw)
            except (TypeError, ValueError):
                pass

        sprint_data = fields.get("sprint")
        sprint_name = ""
        if isinstance(sprint_data, dict):
            sprint_name = sprint_data.get("name", "")

        components_data = fields.get("components", [])
        component_names = [c["name"] for c in components_data if isinstance(c, dict) and "name" in c]

        return Task(
            id=number,
            title=fields.get("summary", ""),
            body=self._extract_text(fields.get("description"), issue_key=key),
            state=state,
            labels=labels,
            assignees=[assignee["displayName"]] if assignee else [],
            url=f"{self.base_url}/browse/{key}",
            milestone=milestone,
            metadata={
                "key": key,
                "status": status.get("name", ""),
                "jira_priority": priority_name,
                "created_at": created,
                "updated_at": fields.get("updated", ""),
            },
            issue_type=issue_type,
            story_points=story_points,
            sprint=sprint_name,
            components=component_names,
            fix_versions=fix_version_names,
            priority=self._resolve_priority(priority_name),
        )

    def _resolve_priority(self, priority_name: str) -> Priority:
        """Map an issue's priority name to a level, logging an unrecognized name once per process."""
        found = Priority.lookup_jira(priority_name, self._priority_mapping)
        if found is None:
            log_once(
                log,
                "priority.unmapped",
                priority_name.strip().lower(),
                ttl_seconds=math.inf,
                priority=priority_name,
                hint="Add task_source.jira_priority_mapping via the dashboard settings page or sova config set",
            )
            return Priority.UNDEFINED
        return found

    async def get_tasks_by_keys(self, keys: Iterable[str]) -> list[Task]:
        """Fetch the issues with these keys in one bulk request, regardless of the queue's JQL filter.

        Keys are trimmed, upper-cased and deduplicated, and a malformed one is dropped before the request.
        At most ``MAX_BULK_FETCH_KEYS`` keys are fetched: the caller bounds the batch. A key Jira cannot find,
        or one the user cannot see, is simply absent from the result. A failed request raises
        ``AdapterError``, so a failure is never mistaken for "no such issue".
        """
        wanted = list(dict.fromkeys(k.strip().upper() for k in keys))
        valid = [k for k in wanted if self._ISSUE_KEY_RE.match(k)][:MAX_BULK_FETCH_KEYS]
        if not valid:
            return []
        # Bulk fetch rather than a ``key in (...)`` search: Jira rejects a whole JQL query naming a key that does
        # not exist or the user cannot see, while bulk fetch just leaves that key out. Like ``/search/jql`` (the
        # queue's endpoint) it is part of the Cloud REST v3 API this adapter speaks.
        try:
            response = await self._http.post(
                "/issue/bulkfetch",
                json={"issueIdsOrKeys": valid, "fields": self._SEARCH_FIELDS},
            )
        except httpx.HTTPError as e:
            raise AdapterError(f"Failed to fetch issues from Jira: {e}") from e
        if response.status_code != 200:
            log.warning("bulk_fetch.failed", status=response.status_code, body=response.text[:200])
            raise AdapterError(f"Failed to fetch issues from Jira: HTTP {response.status_code}")
        try:
            issues = response.json().get("issues", [])
        except (ValueError, AttributeError) as e:
            raise AdapterError(f"Failed to fetch issues from Jira: unreadable response ({e})") from e
        if not isinstance(issues, list):
            raise AdapterError("Failed to fetch issues from Jira: unreadable response (issues is not a list)")
        tasks: list[Task] = []
        for issue in issues:
            if not isinstance(issue, dict):
                continue
            # One malformed issue is skipped (its row keeps its label-derived values), not the whole batch.
            try:
                tasks.append(self._parse_issue(issue))
            except (AttributeError, KeyError, TypeError, ValueError, IndexError):
                log.warning("bulk_fetch.unparseable_issue", key=str(issue.get("key", "?")), exc_info=True)
        return tasks

    @staticmethod
    def _extract_text(description: dict | None, issue_key: str = "") -> str:
        """Flatten an ADF document to plain text.

        Walks the node tree recursively: ADF nests list content several levels
        deep (``bulletList`` -> ``listItem`` -> ``paragraph`` -> ``text``), so a
        single-level scan silently drops every list, which on a bullet-heavy
        ticket is most of the body.

        ``issue_key`` is used only to identify the ticket in the depth-cap
        warning, so an operator seeing one can tell which ticket lost content.
        """
        if not description:
            return ""

        parts: list[str] = []

        def end_line() -> None:
            """Terminate the current line, collapsing a run of blank lines.

            A block node whose last child was itself a block has already had a
            newline emitted on its behalf, so appending unconditionally would
            leave a stray blank line after every nested list and multi-paragraph
            list item.
            """
            if parts and parts[-1].endswith("\n"):
                return
            parts.append("\n")

        def walk(node: dict, depth: int, list_depth: int) -> None:
            if depth > _ADF_MAX_DEPTH:
                log.warning("jira.adf_depth_exceeded", max_depth=_ADF_MAX_DEPTH, issue_key=issue_key)
                end_line()
                parts.append(_ADF_TRUNCATION_NOTICE)
                end_line()
                return

            node_type = node.get("type")
            attrs = node.get("attrs") or {}
            marker_at = -1
            child_list_depth = list_depth

            if node_type == "heading":
                parts.append("#" * _coerce_heading_level(attrs.get("level")) + " ")
            elif node_type in _ADF_LIST_ITEM_TYPES:
                # Indent by nesting level so a nested list still reads as nested
                # markdown instead of flattening into its parent's level.
                marker_at = len(parts)
                marker = (
                    _ADF_TASK_MARKERS.get(attrs.get("state"), _ADF_TASK_MARKER_DEFAULT)
                    if node_type == "taskItem"
                    else "- "
                )
                parts.append(_ADF_LIST_INDENT * list_depth + marker)
                child_list_depth = list_depth + 1
            elif node_type == "text":
                parts.append(_coerce_text(node.get("text")))
            elif node_type == "hardBreak":
                parts.append("\n")
            elif node_type in _ADF_ATTR_TEXT_TYPES:
                # mention and emoji carry their display text in attrs, not in a
                # child text node, so skipping them drops the name outright.
                parts.append(_coerce_text(attrs.get("text")))

            for child in node.get("content") or []:
                if isinstance(child, dict):
                    walk(child, depth + 1, child_list_depth)

            # Jira's rich editor turns a typed "- [ ] x" into a list item whose
            # text still reads "- [ ] x". Re-prefixing would yield "- - [ ] x",
            # so keep only the indent when the item already supplies a marker.
            if marker_at >= 0 and _starts_with_marker(parts, marker_at + 1):
                parts[marker_at] = _ADF_LIST_INDENT * list_depth

            # Block-level nodes terminate a line; inline nodes never do.
            if node_type in _ADF_BLOCK_TYPES:
                end_line()

        for block in description.get("content") or []:
            if isinstance(block, dict):
                walk(block, 1, 0)
        return "".join(parts).strip()

    async def _set_state_label(self, issue_key: str, new_state: TaskState) -> bool:
        """Swap the issue's state label via one ``labels`` PUT. False when the read or the write was refused.

        One PUT leaves a concurrent reader no window without a state label. The ``_label_lock`` keeps two calls
        from building their operations off the same stale read, which would leave both new labels on the issue.
        """
        async with self._label_lock(issue_key):
            response = await self._http.get(
                self._issue_path(issue_key),
                params={"fields": "labels"},
            )
            if response.status_code != 200:
                log.warning("set_state_label.read_failed", issue=issue_key, status=response.status_code)
                return False

            labels = response.json().get("fields", {}).get("labels", [])
            return await self._write_state_label(issue_key, labels, new_state)

    async def _write_state_label(self, issue_key: str, labels: list[str], new_state: TaskState) -> bool:
        """Replace the state labels among *labels*, read under the caller's ``_label_lock``. False when refused."""
        ops = [{"remove": label} for label in labels if label in _LABEL_TO_STATE]

        new_label = _STATE_LABELS.get(new_state)
        if new_state != TaskState.DONE and new_label:
            ops.append({"add": new_label})

        if not ops:
            return True

        resp = await self._http.put(
            self._issue_path(issue_key),
            json={"update": {"labels": ops}},
        )
        if resp.status_code not in (200, 204):
            log.warning("set_state_label.failed", issue=issue_key, status=resp.status_code)
            return False
        return True

    async def _do_create_issue(
        self,
        title: str,
        body: str = "",
        labels: list[str] | None = None,
        issue_type: str = "",
        parent_key: str = "",
        priority: Priority = Priority.UNDEFINED,
    ) -> Task:
        effective_type = issue_type or "Task"
        fields: dict = {
            "project": {"key": self.project_key},
            "summary": title,
            "issuetype": {"name": effective_type},
            "description": _build_adf_doc(body),
        }
        if labels:
            fields["labels"] = labels
        if parent_key:
            if not re.fullmatch(r"[A-Z][A-Z0-9_]{0,255}-\d+", parent_key):
                raise ValueError(f"Invalid parent key format: {parent_key!r}")
            fields["parent"] = {"key": parent_key}
        priority_name = await self._create_priority_name(effective_type, priority)
        if priority_name:
            fields["priority"] = {"name": priority_name}

        response = await self._http.post("/issue", json={"fields": fields})
        if response.status_code not in (200, 201):
            msg = f"Failed to create issue: {response.text[:200]}"
            raise RuntimeError(msg)

        created = response.json()
        issue_key = created.get("key")
        if not issue_key:
            raise RuntimeError(f"Jira API response missing issue key: {created}")
        return await self.get_task(issue_key)

    async def get_available_transitions(self, task_id: str) -> list[dict[str, str]]:
        issue_key = self._resolve_key(task_id)
        response = await self._http.get(f"{self._issue_path(issue_key)}/transitions")
        if response.status_code != 200:
            log.warning("transitions.fetch_failed", issue=issue_key, status=response.status_code)
            return []

        result: list[dict[str, str]] = []
        for t in response.json().get("transitions", []):
            to_status = t.get("to", {})
            result.append(
                {
                    "id": t.get("id", ""),
                    "name": t.get("name", ""),
                    "to_status": to_status.get("name", ""),
                }
            )
        return result

    async def _trigger_transition(self, issue_key: str, target_state: TaskState) -> bool:
        transitions = await self.get_available_transitions(issue_key)
        if not transitions:
            log.warning(
                "transition.no_transitions",
                issue=issue_key,
                state=str(target_state),
            )
            return False

        target_names = list(_DEFAULT_TRANSITIONS.get(target_state, []))
        config_name = self._state_transitions.get(target_state.value)
        if config_name:
            target_names.insert(0, config_name)

        # Auto-derive additional candidates from read-side status mapping
        existing_lower = {name.lower() for name in target_names}
        for jira_status, state in _JIRA_STATUS_TO_STATE.items():
            if state == target_state and jira_status.lower() not in existing_lower:
                target_names.append(jira_status)
                existing_lower.add(jira_status.lower())

        # Case-insensitive matching with set for O(1) lookup
        target_names_lower = {name.lower() for name in target_names}

        for transition in transitions:
            transition_name = transition["name"]
            if transition_name.lower() in target_names_lower:
                resp = await self._http.post(
                    f"{self._issue_path(issue_key)}/transitions",
                    json={"transition": {"id": transition["id"]}},
                )
                if resp.status_code not in (200, 204):
                    log.warning(
                        "transition.post_failed",
                        issue=issue_key,
                        transition=transition_name,
                        status=resp.status_code,
                    )
                    return False
                log.info("transition.triggered", issue=issue_key, transition=transition_name)
                return True

        # Several TaskState values (TRIAGED, RESEARCHED, NEEDS_SPEC, HUMAN_ONLY)
        # have no entry in _DEFAULT_TRANSITIONS by design: they are SOVA label
        # states with no Jira workflow status counterpart, so finding no match
        # for them is the expected, correct outcome, not a misconfiguration.
        # Logging that at warning would page on every such transition on every
        # Jira project. It is only a genuine warning-worthy miss when the
        # target had real candidates (a default list or an explicit config
        # override) and none of them matched what the board actually offers.
        has_candidates = bool(_DEFAULT_TRANSITIONS.get(target_state)) or bool(config_name)
        log_fn = log.warning if has_candidates else log.info
        log_fn(
            "transition.no_match",
            issue=issue_key,
            state=str(target_state),
            available=[t["name"] for t in transitions],
        )
        return False
