"""Tests for the Jira task source adapter."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from unittest.mock import AsyncMock, patch

import httpx
import pytest
import respx
from httpx import Response
from structlog.testing import capture_logs

from sova.adapters.base import (
    AdapterError,
    AssigneeUnavailableError,
    LabelUnavailableError,
    PriorityUnavailableError,
    TaskFilters,
    TaskState,
)
from sova.adapters.jira import (
    _DEFAULT_TRANSITIONS,
    _JIRA_STATUS_TO_STATE,
    _LABEL_TO_STATE,
    _STATE_LABELS,
    JiraAdapter,
)
from sova.adapters.priority import Priority


def _adapter_with_forge(forge: object) -> JiraAdapter:
    return JiraAdapter(
        base_url="https://test.atlassian.net",
        email="test@example.com",
        api_token="test-token",
        project_key="TEST",
        pr_forge=forge,  # type: ignore[arg-type]
    )


def _adapter(
    base_url: str = "https://test.atlassian.net",
    project_key: str = "TEST",
    state_transitions: dict[str, str] | None = None,
    status_mapping: dict[str, str] | None = None,
    priority_mapping: dict[str, str] | None = None,
) -> JiraAdapter:
    return JiraAdapter(
        base_url=base_url,
        email="test@example.com",
        api_token="test-token",
        project_key=project_key,
        state_transitions=state_transitions,
        status_mapping=status_mapping,
        priority_mapping=priority_mapping,
    )


def _paragraph(text: str) -> dict:
    """Build an ADF paragraph node wrapping a single text node."""
    return {"type": "paragraph", "content": [{"type": "text", "text": text}]}


def _bullet_list(*items: str, ordered: bool = False) -> dict:
    """Build an ADF bulletList/orderedList, one paragraph per list item."""
    return {
        "type": "orderedList" if ordered else "bulletList",
        "content": [{"type": "listItem", "content": [_paragraph(item)]} for item in items],
    }


def _issue_json(
    key: str = "TEST-42",
    summary: str = "Fix the login bug",
    status_name: str = "To Do",
    status_category: str = "To Do",
    labels: list[str] | None = None,
    description: dict | None = None,
    issue_type: str = "Task",
    priority: str = "Major",
    assignee_name: str | None = None,
    created: str = "2024-01-15T10:00:00.000+0000",
) -> dict:
    return {
        "key": key,
        "fields": {
            "summary": summary,
            "description": description,
            "status": {
                "name": status_name,
                "statusCategory": {"name": status_category},
            },
            "labels": labels or [],
            "assignee": {"displayName": assignee_name} if assignee_name else None,
            "fixVersions": [],
            "issuetype": {"name": issue_type},
            "priority": {"name": priority},
            "created": created,
        },
    }


# ---------------------------------------------------------------------------
# Constructor and helpers
# ---------------------------------------------------------------------------


class TestJiraAdapterInit:
    def test_resolve_key_with_number_only(self) -> None:
        adapter = _adapter(project_key="MYPROJ")
        assert adapter._resolve_key("42") == "MYPROJ-42"

    def test_resolve_key_rejects_path_traversal(self) -> None:
        adapter = _adapter()
        with pytest.raises(ValueError, match="Invalid Jira issue key"):
            adapter._resolve_key("../admin")


class TestClose:
    async def test_close_clears_client(self) -> None:
        adapter = _adapter()
        _ = adapter._http  # initialize the client
        assert adapter._client is not None
        await adapter.close()
        assert adapter._client is None

    async def test_close_noop_when_no_client(self) -> None:
        adapter = _adapter()
        assert adapter._client is None
        await adapter.close()
        assert adapter._client is None


class TestExtractText:
    def test_none_description(self) -> None:
        assert JiraAdapter._extract_text(None) == ""

    def test_heading_prefix(self) -> None:
        adf = {
            "type": "doc",
            "version": 1,
            "content": [
                {
                    "type": "heading",
                    "attrs": {"level": 2},
                    "content": [{"type": "text", "text": "Acceptance Criteria"}],
                },
            ],
        }
        assert JiraAdapter._extract_text(adf) == "## Acceptance Criteria"

    def test_ordered_marker_inside_list_item_is_not_double_prefixed(self) -> None:
        adf = {
            "type": "doc",
            "version": 1,
            "content": [_bullet_list("1. first", ordered=True)],
        }
        result = JiraAdapter._extract_text(adf)
        assert "1. first" in result
        assert "- 1. first" not in result

    def test_plain_list_item_still_gets_a_marker(self) -> None:
        adf = {
            "type": "doc",
            "version": 1,
            "content": [_bullet_list("plain item")],
        }
        assert "- plain item" in JiraAdapter._extract_text(adf)

    def test_hard_break_becomes_a_newline(self) -> None:
        """A hardBreak is an intentional line break, not a word join."""
        adf = {
            "type": "doc",
            "version": 1,
            "content": [
                {
                    "type": "paragraph",
                    "content": [
                        {"type": "text", "text": "first"},
                        {"type": "hardBreak"},
                        {"type": "text", "text": "second"},
                    ],
                },
            ],
        }
        result = JiraAdapter._extract_text(adf)
        assert "firstsecond" not in result
        assert "first\nsecond" in result

    def test_emoji_keeps_its_shortcode(self) -> None:
        adf = {
            "type": "doc",
            "version": 1,
            "content": [
                {"type": "paragraph", "content": [{"type": "emoji", "attrs": {"text": ":tada:"}}]},
            ],
        }
        assert ":tada:" in JiraAdapter._extract_text(adf)

    def test_nested_list_does_not_emit_blank_lines(self) -> None:
        """A block whose last child was a block must not add a second newline."""
        adf = {
            "type": "doc",
            "version": 1,
            "content": [
                {
                    "type": "bulletList",
                    "content": [
                        {
                            "type": "listItem",
                            "content": [_paragraph("Outer A"), _bullet_list("A1", "A2")],
                        },
                        {"type": "listItem", "content": [_paragraph("Outer B")]},
                    ],
                },
            ],
        }
        result = JiraAdapter._extract_text(adf)
        assert "\n\n" not in result
        assert result == "- Outer A\n  - A1\n  - A2\n- Outer B"

    def test_depth_cap_emits_a_visible_truncation_notice(self) -> None:
        """A truncated body must be distinguishable from a short one."""
        node: dict = _paragraph("deep")
        for _ in range(150):
            node = {"type": "bulletList", "content": [{"type": "listItem", "content": [node]}]}
        result = JiraAdapter._extract_text({"type": "doc", "content": [node]}, issue_key="PROJ-1")
        assert "truncated" in result
        assert "deep" not in result

    def test_string_heading_level_does_not_raise(self) -> None:
        adf = {
            "type": "doc",
            "content": [
                {"type": "heading", "attrs": {"level": "2"}, "content": [{"type": "text", "text": "h"}]},
            ],
        }
        assert JiraAdapter._extract_text(adf) == "# h"

    def test_out_of_range_heading_level_is_clamped(self) -> None:
        adf = {
            "type": "doc",
            "content": [
                {"type": "heading", "attrs": {"level": 99}, "content": [{"type": "text", "text": "h"}]},
            ],
        }
        assert JiraAdapter._extract_text(adf) == "###### h"


class TestParseIssue:
    def test_done_status_category(self) -> None:
        adapter = _adapter()
        task = adapter._parse_issue(_issue_json(status_category="Done"))
        assert task.state == TaskState.DONE

    def test_url_constructed(self) -> None:
        adapter = _adapter()
        task = adapter._parse_issue(_issue_json(key="TEST-99"))
        assert task.url == "https://test.atlassian.net/browse/TEST-99"

    def test_issue_type_field(self) -> None:
        adapter = _adapter()
        task = adapter._parse_issue(_issue_json(issue_type="Bug"))
        assert task.issue_type == "Bug"


class TestJiraStatusMapping:
    def test_refinement_maps_to_needs_spec(self) -> None:
        adapter = _adapter()
        task = adapter._parse_issue(_issue_json(status_name="Refinement"))
        assert task.state == TaskState.NEEDS_SPEC


class TestOnQaMappings:
    def test_state_labels_contains_on_qa(self) -> None:
        assert TaskState.ON_QA in _STATE_LABELS
        assert _STATE_LABELS[TaskState.ON_QA] == "agent:on-qa"

    def test_label_to_state_contains_on_qa(self) -> None:
        assert "agent:on-qa" in _LABEL_TO_STATE
        assert _LABEL_TO_STATE["agent:on-qa"] == TaskState.ON_QA

    def test_default_transitions_contains_on_qa(self) -> None:
        assert TaskState.ON_QA in _DEFAULT_TRANSITIONS
        names = _DEFAULT_TRANSITIONS[TaskState.ON_QA]
        assert "On QA" in names
        assert "QA" in names
        assert "Verification" in names
        assert "Ready for QA" in names

    def test_jira_status_to_state_contains_on_qa(self) -> None:
        assert _JIRA_STATUS_TO_STATE["On QA"] == TaskState.ON_QA
        assert _JIRA_STATUS_TO_STATE["QA"] == TaskState.ON_QA


class TestConfigurableStatusMapping:
    def test_unmapped_status_logs_warning(self, capsys: pytest.CaptureFixture[str]) -> None:
        adapter = _adapter()
        adapter._parse_issue(_issue_json(status_name="Weird Custom Status"))
        captured = capsys.readouterr()
        assert "Weird Custom Status" in captured.out
        assert "status.unmapped" in captured.out


# ---------------------------------------------------------------------------
# API methods
# ---------------------------------------------------------------------------


class TestListTasks:
    @respx.mock
    async def test_list_open_tasks(self) -> None:
        adapter = _adapter()
        route = respx.post(
            "https://test.atlassian.net/rest/api/3/search/jql",
        ).mock(
            return_value=Response(200, json={"issues": [_issue_json(), _issue_json(key="TEST-43")]}),
        )
        tasks = await adapter.list_tasks(TaskFilters(state="open"))
        assert len(tasks) == 2
        assert route.called
        body = json.loads(route.calls[0].request.content)
        assert "statusCategory" in body["jql"]
        assert "Done" in body["jql"]

    @respx.mock
    async def test_list_tasks_api_error(self) -> None:
        from sova.adapters.base import AdapterError

        adapter = _adapter()
        respx.post("https://test.atlassian.net/rest/api/3/search/jql").mock(
            return_value=Response(500, text="Server error"),
        )
        with pytest.raises(AdapterError, match="Failed to fetch issues from Jira"):
            await adapter.list_tasks()


class TestListTasksFiltering:
    @respx.mock
    @pytest.mark.parametrize(("milestone", "expected"), [("v2", True), ("", False)])
    async def test_milestone_filter_becomes_a_fix_version_predicate(self, milestone: str, expected: bool) -> None:
        adapter = JiraAdapter(
            base_url="https://test.atlassian.net",
            email="test@example.com",
            api_token="test-token",
            project_key="TEST",
        )
        route = respx.post("https://test.atlassian.net/rest/api/3/search/jql").mock(
            return_value=Response(200, json={"issues": []}),
        )
        await adapter.list_tasks(TaskFilters(state="open", milestone=milestone))
        body = json.loads(route.calls[0].request.content)
        assert ('fixVersion = "v2"' in body["jql"]) is expected

    @respx.mock
    async def test_component_filter_in_jql(self) -> None:
        adapter = JiraAdapter(
            base_url="https://test.atlassian.net",
            email="test@example.com",
            api_token="test-token",
            project_key="TEST",
            component="Backend",
        )
        route = respx.post("https://test.atlassian.net/rest/api/3/search/jql").mock(
            return_value=Response(200, json={"issues": []}),
        )
        await adapter.list_tasks(TaskFilters(state="open"))
        body = json.loads(route.calls[0].request.content)
        assert 'component = "Backend"' in body["jql"]

    @respx.mock
    async def test_jql_filter_appended(self) -> None:
        adapter = JiraAdapter(
            base_url="https://test.atlassian.net",
            email="test@example.com",
            api_token="test-token",
            project_key="TEST",
            jql_filter="assignee = currentUser()",
        )
        route = respx.post("https://test.atlassian.net/rest/api/3/search/jql").mock(
            return_value=Response(200, json={"issues": []}),
        )
        await adapter.list_tasks(TaskFilters(state="open"))
        body = json.loads(route.calls[0].request.content)
        assert "(assignee = currentUser())" in body["jql"]


class TestListTasksPagination:
    @pytest.mark.parametrize("paginate", [False, True])
    @respx.mock
    async def test_missing_issue_list_is_a_read_failure(self, paginate: bool) -> None:
        respx.post("https://test.atlassian.net/rest/api/3/search/jql").mock(return_value=Response(200, json={}))
        with pytest.raises(AdapterError, match="unreadable issue list"):
            await _adapter().list_tasks(TaskFilters(paginate=paginate))

    @respx.mock
    async def test_paginate_stops_on_no_token(self) -> None:
        adapter = _adapter()
        page = [_issue_json(key=f"TEST-{i}") for i in range(30)]
        route = respx.post("https://test.atlassian.net/rest/api/3/search/jql").mock(
            return_value=Response(200, json={"issues": page}),
        )
        tasks = await adapter.list_tasks(TaskFilters(paginate=True))
        assert len(tasks) == 30
        assert route.call_count == 1

    @respx.mock
    async def test_paginate_rejects_a_repeated_cursor(self) -> None:
        adapter = _adapter()
        page = [_issue_json(key=f"TEST-{i}") for i in range(50)]
        route = respx.post("https://test.atlassian.net/rest/api/3/search/jql").mock(
            return_value=Response(200, json={"issues": page, "nextPageToken": "stuck-token"}),
        )
        with pytest.raises(AdapterError, match="repeated.*cursor"):
            await adapter.list_tasks(TaskFilters(paginate=True))
        assert route.call_count == 2


class TestGetState:
    @respx.mock
    async def test_state_from_label(self) -> None:
        adapter = _adapter()
        respx.get("https://test.atlassian.net/rest/api/3/issue/TEST-1").mock(
            return_value=Response(200, json=_issue_json(key="TEST-1", labels=["agent:researched"])),
        )
        state = await adapter.get_state("1")
        assert state == TaskState.RESEARCHED


class TestLabels:
    @respx.mock
    async def test_add_label(self) -> None:
        adapter = _adapter()
        route = respx.put("https://test.atlassian.net/rest/api/3/issue/TEST-1").mock(
            return_value=Response(204),
        )
        await adapter.add_label("1", "agent:triaged")
        assert route.called
        body = route.calls[0].request.content
        assert b"add" in body
        assert b"agent:triaged" in body

    @respx.mock
    async def test_add_label_failure_raises_with_jira_message(self) -> None:
        # An expired token reads as anonymous and fails every write with a bare 400: Jira's own message is
        # what explains it, and a swallowed failure let the reviewer log its verdict label as written.
        adapter = _adapter()
        respx.put("https://test.atlassian.net/rest/api/3/issue/TEST-1").mock(
            return_value=Response(400, text='{"errorMessages":["Field labels cannot be set"]}'),
        )
        with pytest.raises(RuntimeError, match=r"sova:revise.*HTTP 400.*cannot be set"):
            await adapter.add_label("1", "sova:revise")

    @respx.mock
    async def test_remove_label_failure_logs_jira_message_without_raising(self) -> None:
        adapter = _adapter()
        respx.put("https://test.atlassian.net/rest/api/3/issue/TEST-1").mock(
            return_value=Response(400, text="label update rejected"),
        )
        with capture_logs() as logs:
            await adapter.remove_label("1", "sova:approved")

        [event] = [e for e in logs if e["event"] == "remove_label.failed"]
        assert event["status"] == 400
        assert event["detail"] == "label update rejected"


class TestAssignToUser:
    @respx.mock
    async def test_assign_to_user_failure_is_non_fatal(self) -> None:
        adapter = _adapter()
        respx.get("https://test.atlassian.net/rest/api/3/user/search").mock(
            return_value=Response(
                200, json=[{"accountId": "acc-123", "emailAddress": "jdoe@example.com", "displayName": "Jane Doe"}]
            ),
        )
        respx.put("https://test.atlassian.net/rest/api/3/issue/TEST-1").mock(
            return_value=Response(400, text="Bad request"),
        )
        with capture_logs() as logs:
            await adapter.assign_to_user("1", "jdoe")

        assert [e["event"] for e in logs if e["log_level"] == "warning"] == ["assign_to_user.failed"]

    @respx.mock
    @pytest.mark.parametrize("answer", [{"return_value": Response(503)}, {"side_effect": httpx.ConnectError("down")}])
    async def test_assign_to_user_failed_people_search_is_non_fatal(self, answer: dict) -> None:
        respx.get("https://test.atlassian.net/rest/api/3/user/search").mock(**answer)
        route = respx.put("https://test.atlassian.net/rest/api/3/issue/TEST-1")

        with capture_logs() as logs:
            await _adapter().assign_to_user("1", "jdoe")

        assert [e["event"] for e in logs if e["log_level"] == "warning"] == ["assign_to_user.lookup_failed"]
        assert not route.called

    @respx.mock
    async def test_assign_to_user_multiple_exact_matches_is_non_fatal(self) -> None:
        """Two exact matches for the same query is a collision: reject, do not guess."""
        adapter = _adapter()
        respx.get("https://test.atlassian.net/rest/api/3/user/search").mock(
            return_value=Response(
                200,
                json=[
                    {"accountId": "acc-1", "emailAddress": "jdoe@example.com", "displayName": "Jane Doe"},
                    {"accountId": "acc-2", "emailAddress": "other@example.com", "displayName": "jdoe"},
                ],
            ),
        )
        route = respx.put("https://test.atlassian.net/rest/api/3/issue/TEST-1")
        await adapter.assign_to_user("1", "jdoe")  # should not raise
        assert not route.called


class TestSetAssignee:
    _SEARCH = "https://test.atlassian.net/rest/api/3/user/search"
    _ISSUE = "https://test.atlassian.net/rest/api/3/issue/TEST-1"

    @respx.mock
    async def test_a_display_name_is_sent_as_its_account_and_an_empty_one_clears_the_field(self) -> None:
        respx.get(self._SEARCH).mock(
            return_value=Response(200, json=[{"accountId": "acc-123", "displayName": "Jane Doe"}])
        )
        route = respx.put(self._ISSUE).mock(return_value=Response(204))
        adapter = _adapter()

        await adapter.set_assignee("1", "Jane Doe")
        await adapter.set_assignee("1", "")

        assert [json.loads(call.request.content) for call in route.calls] == [
            {"fields": {"assignee": {"accountId": "acc-123"}}},
            {"fields": {"assignee": None}},
        ]

    @respx.mock
    @pytest.mark.parametrize(
        ("name", "reason"),
        [
            ("Jane Doe", "Jane Doe: they may not be assignable"),
            ("", "may not allow unassigned issues"),
        ],
    )
    async def test_a_refused_change_says_why(self, name: str, reason: str) -> None:
        respx.get(self._SEARCH).mock(
            return_value=Response(200, json=[{"accountId": "acc-123", "displayName": "Jane Doe"}])
        )
        respx.put(self._ISSUE).mock(return_value=Response(400, text="refused"))
        adapter = _adapter()

        with pytest.raises(AssigneeUnavailableError, match=reason):
            await adapter.set_assignee("1", name)

    @respx.mock
    async def test_a_forbidden_change_says_why(self) -> None:
        respx.put(self._ISSUE).mock(return_value=Response(403, text="Forbidden"))
        adapter = _adapter()

        with pytest.raises(AssigneeUnavailableError, match="may not edit"):
            await adapter.set_assignee("1", "")

    @respx.mock
    async def test_an_unknown_person_raises_and_changes_nothing(self) -> None:
        respx.get(self._SEARCH).mock(return_value=Response(200, json=[]))
        route = respx.put(self._ISSUE)

        adapter = _adapter()

        with pytest.raises(AssigneeUnavailableError, match="ghost"):
            await adapter.set_assignee("1", "ghost")

        assert not route.called

    @respx.mock
    @pytest.mark.parametrize("answer", [Response(503), Response(200, text="not json")])
    async def test_a_failed_people_search_is_not_reported_as_an_unknown_person(self, answer: Response) -> None:
        respx.get(self._SEARCH).mock(return_value=answer)
        route = respx.put(self._ISSUE)

        adapter = _adapter()

        with pytest.raises(RuntimeError, match="user search"):
            await adapter.set_assignee("1", "Jane Doe")

        assert not route.called

    @respx.mock
    @pytest.mark.parametrize(
        "change",
        [
            pytest.param(lambda adapter: adapter.set_assignee("1", ""), id="assignee"),
            pytest.param(lambda adapter: adapter.set_assignee("1", "Jane Doe"), id="people search"),
            pytest.param(lambda adapter: adapter.set_priority("1", Priority.HIGH), id="priority"),
            pytest.param(lambda adapter: adapter.change_labels("1", add=["backend"]), id="labels"),
        ],
    )
    async def test_a_lost_connection_is_an_adapter_error(
        self, change: Callable[[JiraAdapter], Awaitable[None]]
    ) -> None:
        respx.route(host="test.atlassian.net").mock(side_effect=httpx.ConnectError("down"))

        adapter = _adapter()

        with pytest.raises(AdapterError, match="TEST-1"):
            await change(adapter)

    @respx.mock
    async def test_a_rejected_update_raises(self) -> None:
        respx.put(self._ISSUE).mock(return_value=Response(500, text="Bad request"))
        adapter = _adapter()

        with pytest.raises(RuntimeError, match="TEST-1"):
            await adapter.set_assignee("1", "")


class TestChangeLabels:
    _ISSUE = "https://test.atlassian.net/rest/api/3/issue/TEST-1"

    @respx.mock
    async def test_one_request_carries_every_change(self) -> None:
        route = respx.put(self._ISSUE).mock(return_value=Response(204))

        respx.get(self._ISSUE).mock(return_value=Response(200, json={"fields": {"labels": ["Agent:Human-Only"]}}))

        await _adapter().change_labels("1", add=["agent:ready"], remove=["agent:human-only"])

        [call] = route.calls
        removals = [{"remove": "agent:human-only"}, {"remove": "Agent:Human-Only"}]
        assert json.loads(call.request.content) == {"update": {"labels": [{"add": "agent:ready"}, *removals]}}

    @respx.mock
    @pytest.mark.parametrize(
        ("status", "error", "reason"),
        [
            (400, LabelUnavailableError, "may not be editable"),
            (403, LabelUnavailableError, "may not edit"),
            (500, RuntimeError, "Failed to change the labels of issue TEST-1"),
        ],
    )
    async def test_a_rejected_update_raises(self, status: int, error: type[Exception], reason: str) -> None:
        respx.get(self._ISSUE).mock(return_value=Response(200, json={"fields": {"labels": []}}))
        respx.put(self._ISSUE).mock(return_value=Response(status, text="Bad request"))
        adapter = _adapter()

        with pytest.raises(error, match=reason):
            await adapter.change_labels("1", remove=["agent:ready"])

    @respx.mock
    async def test_a_label_with_a_space_is_refused_before_the_request(self) -> None:
        route = respx.put(self._ISSUE)

        adapter = _adapter()

        with pytest.raises(LabelUnavailableError, match="area: core"):
            await adapter.change_labels("1", add=["area: core"])

        assert not route.called


class TestAddReviewer:
    async def test_add_reviewer_delegates_to_forge(self) -> None:
        forge = AsyncMock()
        await _adapter_with_forge(forge).add_reviewer("1", 42, "jdoe")

        forge.add_reviewer.assert_awaited_once_with("1", 42, "jdoe")


class TestPostComment:
    @respx.mock
    async def test_post_comment(self) -> None:
        adapter = _adapter()
        route = respx.post("https://test.atlassian.net/rest/api/3/issue/TEST-1/comment").mock(
            return_value=Response(201, json={}),
        )
        await adapter.post_comment("1", "SOVA analysis complete")
        assert route.called
        body = route.calls[0].request.content
        assert b"SOVA analysis complete" in body


class TestPrOperations:
    """Jira tracks the issue, but the PR lives on GitHub: PR writes go to the GitHub forge.

    A review that returned normally without reaching GitHub read as posted, so a write with no forge raises.
    """

    async def test_post_pr_review_delegates_to_forge(self) -> None:
        forge = AsyncMock()
        comments = [{"path": "a.py", "line": 3, "body": "x"}]
        await _adapter_with_forge(forge).post_pr_review(42, "body", "COMMENT", comments, fallback_body="full")

        forge._do_post_pr_review.assert_awaited_once_with(42, "body", "COMMENT", comments, fallback_body="full")

    async def test_post_pr_comment_delegates_to_forge(self) -> None:
        forge = AsyncMock()
        await _adapter_with_forge(forge).post_pr_comment(42, "review")

        forge._do_post_pr_comment.assert_awaited_once_with(42, "review")

    async def test_get_pr_reviews_delegates_to_forge(self) -> None:
        forge = AsyncMock()
        forge.get_pr_reviews.return_value = ["review"]

        assert await _adapter_with_forge(forge).get_pr_reviews(42) == ["review"]

    @respx.mock
    async def test_post_pr_review_without_forge_raises(self) -> None:
        adapter = _adapter()
        with pytest.raises(RuntimeError, match="Cannot post a review on PR #42"):
            await adapter.post_pr_review(42, "body", "APPROVE", [])
        assert respx.calls.call_count == 0


class TestEditBody:
    @respx.mock
    async def test_edit_body_success(self) -> None:
        adapter = _adapter()
        route = respx.put("https://test.atlassian.net/rest/api/3/issue/TEST-1").mock(
            return_value=Response(204),
        )
        await adapter.edit_body("1", "Updated description")

        assert route.call_count == 1
        assert b"Updated description" in route.calls[0].request.content

    @respx.mock
    async def test_edit_body_failure(self) -> None:
        adapter = _adapter()
        respx.put("https://test.atlassian.net/rest/api/3/issue/TEST-1").mock(
            return_value=Response(400, text="Bad request"),
        )
        with pytest.raises(RuntimeError, match="Failed to edit body"):
            await adapter.edit_body("1", "bad")


class TestGetComments:
    @respx.mock
    async def test_get_comments_success(self) -> None:
        adapter = _adapter()
        respx.get("https://test.atlassian.net/rest/api/3/issue/TEST-1/comment").mock(
            return_value=Response(
                200,
                json={
                    "comments": [
                        {
                            "body": {
                                "type": "doc",
                                "version": 1,
                                "content": [
                                    {"type": "paragraph", "content": [{"type": "text", "text": "## Research"}]},
                                ],
                            }
                        },
                        {
                            "body": {
                                "type": "doc",
                                "version": 1,
                                "content": [
                                    {"type": "paragraph", "content": [{"type": "text", "text": "Just a note"}]},
                                ],
                            }
                        },
                    ]
                },
            ),
        )
        comments = await adapter.get_comments("1")
        assert len(comments) == 2
        assert "## Research" in comments[0]

    @respx.mock
    async def test_get_comments_empty(self) -> None:
        adapter = _adapter()
        respx.get("https://test.atlassian.net/rest/api/3/issue/TEST-1/comment").mock(
            return_value=Response(200, json={"comments": []}),
        )
        comments = await adapter.get_comments("1")
        assert comments == []

    @respx.mock
    async def test_get_comments_failure_returns_empty(self) -> None:
        adapter = _adapter()
        respx.get("https://test.atlassian.net/rest/api/3/issue/TEST-1/comment").mock(
            return_value=Response(500, text="Server error"),
        )
        comments = await adapter.get_comments("1")
        assert comments == []


class TestLinkPR:
    @respx.mock
    async def test_link_pr(self) -> None:
        adapter = _adapter()
        route = respx.post("https://test.atlassian.net/rest/api/3/issue/TEST-1/remotelink").mock(
            return_value=Response(201, json={}),
        )
        await adapter.link_pr("1", "https://github.com/org/repo/pull/42")
        assert route.called
        body = route.calls[0].request.content
        assert b"Pull Request" in body


class TestTransitionState:
    @respx.mock
    async def test_transition_with_config_override(self) -> None:
        adapter = _adapter(state_transitions={"in_progress": "Start Work"})
        respx.get("https://test.atlassian.net/rest/api/3/issue/TEST-1").mock(
            return_value=Response(200, json=_issue_json(key="TEST-1")),
        )
        respx.put("https://test.atlassian.net/rest/api/3/issue/TEST-1").mock(
            return_value=Response(204),
        )
        respx.get("https://test.atlassian.net/rest/api/3/issue/TEST-1/transitions").mock(
            return_value=Response(
                200,
                json={"transitions": [{"id": "5", "name": "Start Work"}, {"id": "31", "name": "In Progress"}]},
            ),
        )
        route = respx.post("https://test.atlassian.net/rest/api/3/issue/TEST-1/transitions").mock(
            return_value=Response(204),
        )
        await adapter.transition_state("1", TaskState.IN_PROGRESS)
        assert route.called
        body = route.calls[0].request.content
        assert b'"5"' in body

    @respx.mock
    async def test_transition_state_combines_remove_and_add_into_single_put(self) -> None:
        """The removal of the stale state label and the addition of the new one
        must be sent as one PUT, not two separate calls: otherwise a
        concurrent reader can observe a window with zero state labels."""
        adapter = _adapter()
        respx.get("https://test.atlassian.net/rest/api/3/issue/TEST-1").mock(
            return_value=Response(200, json=_issue_json(key="TEST-1", labels=["agent:triaged"])),
        )
        put_issue = respx.put("https://test.atlassian.net/rest/api/3/issue/TEST-1").mock(
            return_value=Response(204),
        )
        respx.get("https://test.atlassian.net/rest/api/3/issue/TEST-1/transitions").mock(
            return_value=Response(200, json={"transitions": [{"id": "31", "name": "In Progress"}]}),
        )
        respx.post("https://test.atlassian.net/rest/api/3/issue/TEST-1/transitions").mock(
            return_value=Response(204),
        )

        await adapter.transition_state("1", TaskState.IN_PROGRESS)

        assert put_issue.call_count == 1
        body = json.loads(put_issue.calls[0].request.content)
        assert body["update"]["labels"] == [{"remove": "agent:triaged"}, {"add": "agent:in-progress"}]


class TestTriggerTransitionEdgeCases:
    @respx.mock
    async def test_no_transitions_available(self) -> None:
        adapter = _adapter()
        respx.get("https://test.atlassian.net/rest/api/3/issue/TEST-1/transitions").mock(
            return_value=Response(200, json={"transitions": []}),
        )
        post_route = respx.post("https://test.atlassian.net/rest/api/3/issue/TEST-1/transitions").mock(
            return_value=Response(204),
        )
        await adapter._trigger_transition("TEST-1", TaskState.IN_PROGRESS)
        assert not post_route.called

    @respx.mock
    async def test_no_match_logs_warning_when_candidates_existed(self) -> None:
        """IN_PROGRESS has real _DEFAULT_TRANSITIONS candidates, so a board that
        offers none of them is a genuine miss worth a warning, not an expected
        no-op. Issue #1040 acceptance criteria.
        """
        adapter = _adapter()
        respx.get("https://test.atlassian.net/rest/api/3/issue/TEST-1/transitions").mock(
            return_value=Response(200, json={"transitions": [{"id": "99", "name": "Unrelated Action"}]}),
        )
        with patch("sova.adapters.jira.log") as mock_log:
            await adapter._trigger_transition("TEST-1", TaskState.IN_PROGRESS)
        mock_log.warning.assert_called_once()
        assert mock_log.warning.call_args[0][0] == "transition.no_match"
        mock_log.info.assert_not_called()

    @respx.mock
    async def test_no_match_logs_info_when_no_candidates_by_design(self) -> None:
        """TRIAGED has no _DEFAULT_TRANSITIONS entry and no config override, so
        finding nothing to match is the expected outcome on every Jira project,
        not a misconfiguration, and it must not warn. Issue #1040 acceptance
        criteria.
        """
        adapter = _adapter()
        respx.get("https://test.atlassian.net/rest/api/3/issue/TEST-1/transitions").mock(
            return_value=Response(200, json={"transitions": [{"id": "99", "name": "Unrelated Action"}]}),
        )
        with patch("sova.adapters.jira.log") as mock_log:
            await adapter._trigger_transition("TEST-1", TaskState.TRIAGED)
        mock_log.info.assert_called_once()
        assert mock_log.info.call_args[0][0] == "transition.no_match"
        mock_log.warning.assert_not_called()

    @respx.mock
    async def test_transition_post_failure(self) -> None:
        adapter = _adapter()
        respx.get("https://test.atlassian.net/rest/api/3/issue/TEST-1/transitions").mock(
            return_value=Response(200, json={"transitions": [{"id": "31", "name": "In Progress"}]}),
        )
        respx.post("https://test.atlassian.net/rest/api/3/issue/TEST-1/transitions").mock(
            return_value=Response(500, json={"error": "Internal Server Error"}),
        )
        with capture_logs() as logs:
            result = await adapter._trigger_transition("TEST-1", TaskState.IN_PROGRESS)

        assert result is False
        assert [e["event"] for e in logs if e["log_level"] == "warning"] == ["transition.post_failed"]


class TestCreateIssue:
    @respx.mock
    async def test_create_issue_with_parent_key(self) -> None:
        adapter = _adapter()
        route = respx.post("https://test.atlassian.net/rest/api/3/issue").mock(
            return_value=Response(201, json={"id": "10043", "key": "TEST-43"}),
        )
        respx.get("https://test.atlassian.net/rest/api/3/issue/TEST-43").mock(
            return_value=Response(200, json=_issue_json(key="TEST-43", issue_type="Sub-task")),
        )
        task = await adapter.create_issue("Sub-task title", "body", issue_type="Sub-task", parent_key="TEST-42")
        assert task.id == "43"
        body = json.loads(route.calls[0].request.content)
        assert body["fields"]["parent"]["key"] == "TEST-42"
        assert body["fields"]["issuetype"]["name"] == "Sub-task"

    @respx.mock
    async def test_create_issue_with_labels(self) -> None:
        adapter = _adapter()
        route = respx.post("https://test.atlassian.net/rest/api/3/issue").mock(
            return_value=Response(201, json={"key": "TEST-44"}),
        )
        respx.get("https://test.atlassian.net/rest/api/3/issue/TEST-44").mock(
            return_value=Response(200, json=_issue_json(key="TEST-44")),
        )
        await adapter.create_issue("Title", labels=["bug", "priority:high"])
        body = json.loads(route.calls[0].request.content)
        assert body["fields"]["labels"] == ["bug", "priority:high"]

    @respx.mock
    async def test_create_issue_failure_raises(self) -> None:
        adapter = _adapter()
        respx.post("https://test.atlassian.net/rest/api/3/issue").mock(
            return_value=Response(400, text="Bad request"),
        )
        with pytest.raises(RuntimeError, match="Failed to create issue"):
            await adapter.create_issue("Bad issue")


class TestGetAvailableTransitions:
    @respx.mock
    async def test_returns_empty_on_api_error(self) -> None:
        adapter = _adapter()
        respx.get("https://test.atlassian.net/rest/api/3/issue/TEST-1/transitions").mock(
            return_value=Response(403, text="Forbidden"),
        )
        result = await adapter.get_available_transitions("1")
        assert result == []


class TestParseIssueRichMetadata:
    def test_story_points_from_standard_field(self) -> None:
        adapter = _adapter()
        raw = _issue_json()
        raw["fields"]["story_points"] = 5.0
        task = adapter._parse_issue(raw)
        assert task.story_points == 5.0

    def test_sprint_name_extracted(self) -> None:
        adapter = _adapter()
        raw = _issue_json()
        raw["fields"]["sprint"] = {"id": 1, "name": "Sprint 5", "state": "active"}
        task = adapter._parse_issue(raw)
        assert task.sprint == "Sprint 5"

    def test_components_extracted(self) -> None:
        adapter = _adapter()
        raw = _issue_json()
        raw["fields"]["components"] = [{"name": "Backend"}, {"name": "API"}]
        task = adapter._parse_issue(raw)
        assert task.components == ["Backend", "API"]

    def test_fix_versions_extracted(self) -> None:
        adapter = _adapter()
        raw = _issue_json()
        raw["fields"]["fixVersions"] = [{"name": "v1.0"}, {"name": "v1.1"}]
        task = adapter._parse_issue(raw)
        assert task.fix_versions == ["v1.0", "v1.1"]
        assert task.milestone == "v1.0"


class TestStateLabelMappings:
    def test_all_mappable_states_have_labels(self) -> None:
        for state in (TaskState.TRIAGED, TaskState.RESEARCHED, TaskState.IN_PROGRESS, TaskState.IN_REVIEW):
            assert state in _STATE_LABELS

    def test_reverse_mapping_consistent(self) -> None:
        for state, label in _STATE_LABELS.items():
            assert _LABEL_TO_STATE[label] == state


# ---------------------------------------------------------------------------
# Milestone methods
# ---------------------------------------------------------------------------


class TestListMilestones:
    @respx.mock
    async def test_list_milestones_open(self) -> None:
        adapter = _adapter()
        respx.get("https://test.atlassian.net/rest/api/3/project/TEST/versions").mock(
            return_value=Response(
                200,
                json=[
                    {"name": "Phase 1: Now", "released": False, "archived": False, "description": "Current"},
                    {"name": "Phase 2: Next", "released": False, "archived": False, "description": ""},
                    {"name": "Old Release", "released": True, "archived": False, "description": "Done"},
                ],
            ),
        )

        from sova.adapters.base import Milestone

        milestones = await adapter.list_milestones(state="open")
        assert len(milestones) == 2
        assert milestones[0] == Milestone(title="Phase 1: Now", state="open", description="Current")
        assert milestones[1].title == "Phase 2: Next"

    @respx.mock
    async def test_list_milestones_api_error(self) -> None:
        adapter = _adapter()
        respx.get("https://test.atlassian.net/rest/api/3/project/TEST/versions").mock(
            return_value=Response(500, text="Internal error"),
        )
        milestones = await adapter.list_milestones()
        assert milestones == []


class TestCreateMilestone:
    @respx.mock
    async def test_create_milestone_success(self) -> None:
        adapter = _adapter()
        route = respx.post("https://test.atlassian.net/rest/api/3/version").mock(
            return_value=Response(201, json={"name": "Phase 1: Now", "id": "10001"}),
        )

        from sova.adapters.base import Milestone

        milestone = await adapter.create_milestone("Phase 1: Now", "Current work")
        assert milestone == Milestone(title="Phase 1: Now", state="open", description="")
        assert route.called
        body = json.loads(route.calls[0].request.content)
        assert body["name"] == "Phase 1: Now"
        assert body["project"] == "TEST"

    @respx.mock
    async def test_create_milestone_permission_error(self) -> None:
        adapter = _adapter()
        respx.post("https://test.atlassian.net/rest/api/3/version").mock(
            return_value=Response(403, text="Forbidden"),
        )
        with pytest.raises(PermissionError, match="Insufficient permissions"):
            await adapter.create_milestone("Phase 1: Now")

    @respx.mock
    async def test_create_milestone_other_error(self) -> None:
        adapter = _adapter()
        respx.post("https://test.atlassian.net/rest/api/3/version").mock(
            return_value=Response(400, text="Bad request"),
        )
        with pytest.raises(RuntimeError, match="Failed to create version"):
            await adapter.create_milestone("Bad")


class TestSetMilestone:
    _VERSION_JSON = [
        {"name": "Phase 1: Now", "id": "10001", "released": False, "archived": False},
    ]

    @respx.mock
    async def test_set_milestone_success(self) -> None:
        adapter = _adapter()
        respx.get("https://test.atlassian.net/rest/api/3/project/TEST/versions").mock(
            return_value=Response(200, json=self._VERSION_JSON),
        )
        route = respx.put("https://test.atlassian.net/rest/api/3/issue/TEST-42").mock(
            return_value=Response(204),
        )

        await adapter.set_milestone("42", "Phase 1: Now")
        assert route.called
        body = json.loads(route.calls[0].request.content)
        assert body["update"]["fixVersions"] == [{"add": {"id": "10001"}}]

    @respx.mock
    async def test_set_milestone_not_found(self) -> None:
        adapter = _adapter()
        respx.get("https://test.atlassian.net/rest/api/3/project/TEST/versions").mock(
            return_value=Response(200, json=[]),
        )
        with pytest.raises(RuntimeError, match="not found"):
            await adapter.set_milestone("42", "Nonexistent")

    @respx.mock
    async def test_set_milestone_list_versions_failure(self) -> None:
        adapter = _adapter()
        respx.get("https://test.atlassian.net/rest/api/3/project/TEST/versions").mock(
            return_value=Response(500, text="Internal server error"),
        )
        with pytest.raises(RuntimeError, match="Failed to list versions"):
            await adapter.set_milestone("42", "Phase 1: Now")

    @respx.mock
    async def test_set_milestone_update_failure_raises(self) -> None:
        adapter = _adapter()
        respx.get("https://test.atlassian.net/rest/api/3/project/TEST/versions").mock(
            return_value=Response(200, json=self._VERSION_JSON),
        )
        respx.put("https://test.atlassian.net/rest/api/3/issue/TEST-42").mock(
            return_value=Response(400, text="Bad request"),
        )
        with pytest.raises(RuntimeError, match="Failed to set milestone"):
            await adapter.set_milestone("42", "Phase 1: Now")


class TestSetPriority:
    _PRIORITIES = [{"id": "1", "name": "Highest"}, {"id": "2", "name": "High"}, {"id": "3", "name": "Low"}]
    _URL = "https://test.atlassian.net/rest/api/3"
    _EDITMETA = f"{_URL}/issue/TEST-42/editmeta"

    @classmethod
    def _editmeta(cls, allowed: list[dict]) -> Response:
        return Response(200, json={"fields": {"priority": {"allowedValues": allowed}}})

    @respx.mock
    @pytest.mark.parametrize("level", [Priority.BLOCKER, Priority.UNDEFINED])
    async def test_a_level_the_project_lacks_raises_and_changes_nothing(self, level: Priority) -> None:
        respx.get(self._EDITMETA).mock(return_value=self._editmeta(self._PRIORITIES))
        route = respx.put(f"{self._URL}/issue/TEST-42").mock(return_value=Response(204))
        adapter = _adapter()

        with pytest.raises(PriorityUnavailableError, match="Highest"):
            await adapter.set_priority("42", level)

        assert not route.called

    @respx.mock
    async def test_the_name_spelled_like_the_level_wins_over_an_alias(self) -> None:
        respx.get(self._EDITMETA).mock(return_value=self._editmeta([{"name": "Major"}, {"name": "High"}]))
        route = respx.put(f"{self._URL}/issue/TEST-42").mock(return_value=Response(204))

        await _adapter().set_priority("42", Priority.HIGH)

        assert json.loads(route.calls[0].request.content)["fields"]["priority"]["name"] == "High"

    @respx.mock
    @pytest.mark.parametrize(
        "body",
        [
            pytest.param({"fields": {}}, id="no priority field"),
            pytest.param({"fields": None}, id="null fields"),
            pytest.param([], id="not an object"),
        ],
    )
    async def test_no_editable_priority_field_raises_and_changes_nothing(self, body: object) -> None:
        respx.get(self._EDITMETA).mock(return_value=Response(200, json=body))
        route = respx.put(f"{self._URL}/issue/TEST-42").mock(return_value=Response(204))
        adapter = _adapter()

        with pytest.raises(PriorityUnavailableError, match="no editable priority"):
            await adapter.set_priority("42", Priority.HIGH)

        assert not route.called

    @respx.mock
    async def test_editmeta_failure_raises(self) -> None:
        respx.get(self._EDITMETA).mock(return_value=Response(404, text="Issue does not exist"))
        adapter = _adapter()

        with pytest.raises(RuntimeError, match="Failed to read edit metadata"):
            await adapter.set_priority("42", Priority.HIGH)

    @respx.mock
    async def test_update_failure_raises(self) -> None:
        respx.get(self._EDITMETA).mock(return_value=self._editmeta(self._PRIORITIES))
        respx.put(f"{self._URL}/issue/TEST-42").mock(return_value=Response(400, text="Bad request"))
        adapter = _adapter()

        with pytest.raises(RuntimeError, match="Failed to set priority"):
            await adapter.set_priority("42", Priority.HIGH)


class TestTransitionStateIf:
    URL = "https://test.atlassian.net/rest/api/3/issue/TEST-1"

    @pytest.mark.parametrize(
        ("read", "write", "error"), [(500, 204, RuntimeError), (200, 500, AdapterError)], ids=["read", "write"]
    )
    async def test_a_refused_read_or_label_write_raises_and_leaves_the_workflow(
        self, read: int, write: int, error: type[Exception]
    ) -> None:
        adapter = _adapter()
        with respx.mock, patch.object(adapter, "_trigger_transition", AsyncMock()) as transition:
            respx.get(self.URL).mock(return_value=httpx.Response(read, json=_issue_json(key="TEST-1")))
            respx.put(self.URL).mock(return_value=httpx.Response(write))
            with pytest.raises(error):
                await adapter.transition_state_if("TEST-1", TaskState.TRIAGED, lambda _task: True)

        transition.assert_not_awaited()

    async def test_an_ineligible_task_is_not_written(self) -> None:
        adapter = _adapter()
        with respx.mock, patch.object(adapter, "_trigger_transition", AsyncMock()) as transition:
            respx.get(self.URL).mock(return_value=httpx.Response(200, json=_issue_json(key="TEST-1")))
            put = respx.put(self.URL)
            _, moved = await adapter.transition_state_if("TEST-1", TaskState.TRIAGED, lambda _task: False)

        assert moved is False
        transition.assert_not_awaited()
        assert not put.called

    async def test_a_failing_workflow_transition_keeps_the_written_label(self) -> None:
        adapter = _adapter()
        failing = AsyncMock(side_effect=httpx.ConnectError("down"))
        with respx.mock, patch.object(adapter, "_trigger_transition", failing):
            respx.get(self.URL).mock(return_value=httpx.Response(200, json=_issue_json(key="TEST-1")))
            put = respx.put(self.URL).mock(return_value=httpx.Response(204))
            _, moved = await adapter.transition_state_if("TEST-1", TaskState.TRIAGED, lambda _task: True)

        assert moved is True
        assert put.called
        failing.assert_awaited_once()


class TestTransitionWithAutoDerivedNames:
    @respx.mock
    async def test_auto_derived_transition_from_status_mapping(self) -> None:
        """Test that transitions auto-derived from _JIRA_STATUS_TO_STATE are tried."""
        adapter = _adapter()
        respx.get("https://test.atlassian.net/rest/api/3/issue/TEST-1").mock(
            return_value=Response(200, json=_issue_json(key="TEST-1")),
        )
        respx.put("https://test.atlassian.net/rest/api/3/issue/TEST-1").mock(
            return_value=Response(204),
        )
        respx.get("https://test.atlassian.net/rest/api/3/issue/TEST-1/transitions").mock(
            return_value=Response(
                200,
                json={"transitions": [{"id": "51", "name": "Refinement", "to": {"name": "Refinement"}}]},
            ),
        )
        route = respx.post("https://test.atlassian.net/rest/api/3/issue/TEST-1/transitions").mock(
            return_value=Response(204),
        )
        await adapter.transition_state("1", TaskState.NEEDS_SPEC)
        assert route.called
        body = route.calls[0].request.content
        assert b'"51"' in body

    @respx.mock
    async def test_duplicate_cased_transitions_select_first_match(self) -> None:
        """When JIRA offers transitions with the same name in different casing, the first match wins."""
        adapter = _adapter()
        respx.get("https://test.atlassian.net/rest/api/3/issue/TEST-1").mock(
            return_value=Response(200, json=_issue_json(key="TEST-1")),
        )
        respx.put("https://test.atlassian.net/rest/api/3/issue/TEST-1").mock(
            return_value=Response(204),
        )
        respx.get("https://test.atlassian.net/rest/api/3/issue/TEST-1/transitions").mock(
            return_value=Response(
                200,
                json={
                    "transitions": [
                        {"id": "1", "name": "Done", "to": {"name": "Done"}},
                        {"id": "2", "name": "done", "to": {"name": "Done"}},
                    ]
                },
            ),
        )
        route = respx.post("https://test.atlassian.net/rest/api/3/issue/TEST-1/transitions").mock(
            return_value=Response(204),
        )
        await adapter.transition_state("1", TaskState.DONE)
        assert route.called
        body = route.calls[0].request.content
        # First match (id "1") is selected consistently
        assert b'"1"' in body


class TestPriorityResolution:
    def test_operator_override_wins_over_the_built_in_name(self) -> None:
        task = _adapter(priority_mapping={"major": "blocker"})._parse_issue(_issue_json(priority="Major"))
        assert task.priority is Priority.BLOCKER

    def test_unmapped_name_resolves_undefined_and_logs_once(self) -> None:
        adapter = _adapter()
        with capture_logs() as logs:
            first = adapter._parse_issue(_issue_json(priority="Showstopper"))
            adapter._parse_issue(_issue_json(key="TEST-43", priority="Showstopper"))
        assert first.priority is Priority.UNDEFINED
        assert first.metadata["jira_priority"] == "Showstopper"
        assert [e["priority"] for e in logs if e["event"] == "priority.unmapped"] == ["Showstopper"]


class TestGetTasksByKeys:
    _URL = "https://test.atlassian.net/rest/api/3/issue/bulkfetch"

    @respx.mock
    async def test_no_valid_key_makes_no_request(self) -> None:
        route = respx.post(self._URL).mock(return_value=Response(200, json={"issues": []}))
        assert await _adapter().get_tasks_by_keys(["", "bad key"]) == []
        assert not route.called

    @pytest.mark.parametrize(
        "response",
        [Response(503, text="unavailable"), Response(200, text="<html>proxy login</html>")],
        ids=["http-error", "unreadable-body"],
    )
    @respx.mock
    async def test_a_failed_request_raises_rather_than_reporting_no_issues(self, response: Response) -> None:
        respx.post(self._URL).mock(return_value=response)
        adapter = _adapter()
        with pytest.raises(AdapterError):
            await adapter.get_tasks_by_keys(["TEST-1"])

    @respx.mock
    async def test_a_malformed_issue_is_skipped_not_the_batch(self) -> None:
        broken = {"key": "TEST-2", "fields": {"fixVersions": "not-a-list", "labels": []}}
        respx.post(self._URL).mock(return_value=Response(200, json={"issues": [broken, _issue_json(key="TEST-1")]}))

        with capture_logs() as logs:
            tasks = await _adapter().get_tasks_by_keys(["TEST-1", "TEST-2"])

        assert [t.metadata["key"] for t in tasks] == ["TEST-1"]
        assert any(e["event"] == "bulk_fetch.unparseable_issue" for e in logs)


class TestCreateIssuePriority:
    _URL = "https://test.atlassian.net/rest/api/3"
    _TYPES = f"{_URL}/issue/createmeta/TEST/issuetypes"

    def _mock_create(self) -> respx.Route:
        respx.get(f"{self._URL}/issue/TEST-50").mock(return_value=Response(200, json=_issue_json(key="TEST-50")))
        return respx.post(f"{self._URL}/issue").mock(return_value=Response(201, json={"key": "TEST-50"}))

    @respx.mock
    async def test_a_create_screen_without_priority_omits_the_field_and_still_creates(self) -> None:
        respx.get(self._TYPES).mock(return_value=Response(200, json={"values": [{"id": "10", "name": "Task"}]}))
        respx.get(f"{self._TYPES}/10").mock(return_value=Response(200, json={"values": [{"fieldId": "summary"}]}))
        route = self._mock_create()

        with capture_logs() as logs:
            task = await _adapter().create_issue("Title", priority=Priority.HIGH)

        assert task.id == "50"
        assert "priority" not in json.loads(route.calls[0].request.content)["fields"]
        assert any(e["event"] == "create_issue.priority_omitted" for e in logs)

    _PRIORITY_FIELDS = {"fields": [{"fieldId": "priority", "allowedValues": [{"name": "High"}]}]}

    @respx.mock
    async def test_a_failed_metadata_lookup_is_retried_on_the_next_create(self) -> None:
        types = respx.get(self._TYPES).mock(
            side_effect=[
                Response(503, text="unavailable"),
                Response(200, json={"issueTypes": [{"id": "10", "name": "Task"}]}),
            ]
        )
        respx.get(f"{self._TYPES}/10").mock(return_value=Response(200, json=self._PRIORITY_FIELDS))
        route = self._mock_create()
        adapter = _adapter()

        with capture_logs() as logs:
            await adapter.create_issue("First", priority=Priority.HIGH)
        await adapter.create_issue("Second", priority=Priority.HIGH)

        assert types.call_count == 2
        assert any(e["event"] == "createmeta.fetch_failed" for e in logs)
        assert "priority" not in json.loads(route.calls[0].request.content)["fields"]
        assert json.loads(route.calls[1].request.content)["fields"]["priority"] == {"name": "High"}

    @respx.mock
    async def test_a_screen_without_priority_is_looked_up_once(self) -> None:
        types = respx.get(self._TYPES).mock(
            return_value=Response(200, json={"issueTypes": [{"id": "10", "name": "Task"}]})
        )
        respx.get(f"{self._TYPES}/10").mock(return_value=Response(200, json={"fields": [{"fieldId": "summary"}]}))
        self._mock_create()
        adapter = _adapter()

        await adapter.create_issue("First", priority=Priority.HIGH)
        await adapter.create_issue("Second", priority=Priority.HIGH)

        assert types.call_count == 1

    @respx.mock
    async def test_a_server_clamped_page_is_not_mistaken_for_the_last(self) -> None:
        """Jira may answer 50 entries when 200 were asked for; ``isLast: false`` still means more pages follow."""
        clamped = [{"id": str(n), "name": f"Type {n}"} for n in range(50)]

        def respond(request):
            start = int(request.url.params.get("startAt", "0"))
            if start == 0:
                return Response(200, json={"issueTypes": clamped, "isLast": False, "total": 51})
            return Response(200, json={"issueTypes": [{"id": "10", "name": "Task"}], "isLast": True})

        types = respx.get(self._TYPES).mock(side_effect=respond)
        respx.get(f"{self._TYPES}/10").mock(return_value=Response(200, json=self._PRIORITY_FIELDS))
        route = self._mock_create()

        await _adapter().create_issue("Title", priority=Priority.HIGH)

        assert types.call_count == 2
        assert types.calls[1].request.url.params["startAt"] == "50"
        assert json.loads(route.calls[0].request.content)["fields"]["priority"] == {"name": "High"}

    @pytest.mark.parametrize(
        "response",
        [Response(200, text="<html>proxy login</html>"), Response(200, json=["not", "a", "page"])],
        ids=["unreadable-body", "wrong-shape"],
    )
    @respx.mock
    async def test_an_unreadable_metadata_page_omits_the_field_and_still_creates(self, response: Response) -> None:
        respx.get(self._TYPES).mock(return_value=response)
        route = self._mock_create()
        adapter = _adapter()

        await adapter.create_issue("Title", priority=Priority.HIGH)

        assert "priority" not in json.loads(route.calls[0].request.content)["fields"]
        assert adapter._create_priority_names == {}

    @respx.mock
    async def test_a_transport_error_omits_the_field_and_still_creates(self) -> None:
        respx.get(self._TYPES).mock(side_effect=httpx.ConnectError("down"))
        route = self._mock_create()

        await _adapter().create_issue("Title", priority=Priority.HIGH)

        assert "priority" not in json.loads(route.calls[0].request.content)["fields"]

    @respx.mock
    async def test_a_server_that_never_ends_its_pages_is_bounded(self) -> None:
        from sova.adapters.jira import _CREATEMETA_MAX_PAGES, _CREATEMETA_PAGE_SIZE

        filler = {"issueTypes": [{"id": str(n), "name": f"Type {n}"} for n in range(_CREATEMETA_PAGE_SIZE)]}
        types = respx.get(self._TYPES).mock(return_value=Response(200, json=filler))
        self._mock_create()

        with capture_logs() as logs:
            await _adapter().create_issue("Title", priority=Priority.HIGH)

        assert types.call_count == _CREATEMETA_MAX_PAGES
        assert any(e["event"] == "createmeta.page_limit" for e in logs)


class TestIsLastCreatemetaPage:
    @pytest.mark.parametrize(
        ("data", "page_len", "next_start", "expected"),
        [
            ({"isLast": False, "total": 10}, 50, 50, False),
            ({"isLast": True}, 200, 200, True),
            ({"isLast": False}, 0, 0, True),
            ({"total": 120}, 50, 50, False),
            ({"total": 120}, 50, 120, True),
            ({}, 50, 50, True),
            ({}, 200, 200, False),
        ],
        ids=[
            "islast-false-wins",
            "islast-true",
            "empty-page",
            "total-ahead",
            "total-reached",
            "short-no-signal",
            "full-no-signal",
        ],
    )
    def test_server_signals_decide_before_page_length(
        self, data: dict, page_len: int, next_start: int, expected: bool
    ) -> None:
        from sova.adapters.jira import _is_last_createmeta_page

        assert _is_last_createmeta_page(data, page_len, next_start) is expected
