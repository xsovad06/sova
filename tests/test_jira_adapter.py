"""Tests for the Jira task source adapter."""

from __future__ import annotations

import asyncio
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
from sova.roles.triage import compute_quality_score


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


def _task_list(*items: tuple[str, str]) -> dict:
    """Build an ADF taskList, one (state, text) pair per taskItem."""
    return {
        "type": "taskList",
        "content": [
            {"type": "taskItem", "attrs": {"state": state}, "content": [{"type": "text", "text": text}]}
            for state, text in items
        ],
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
    def test_base_url_trailing_slash_stripped(self) -> None:
        adapter = _adapter(base_url="https://test.atlassian.net/")
        assert adapter.base_url == "https://test.atlassian.net"

    def test_resolve_key_with_full_key(self) -> None:
        adapter = _adapter()
        assert adapter._resolve_key("PROJ-123") == "PROJ-123"

    def test_resolve_key_with_number_only(self) -> None:
        adapter = _adapter(project_key="MYPROJ")
        assert adapter._resolve_key("42") == "MYPROJ-42"

    def test_resolve_key_rejects_path_traversal(self) -> None:
        adapter = _adapter()
        with pytest.raises(ValueError, match="Invalid Jira issue key"):
            adapter._resolve_key("../admin")

    def test_resolve_key_rejects_empty(self) -> None:
        adapter = _adapter()
        with pytest.raises(ValueError, match="Invalid Jira issue key"):
            adapter._resolve_key("")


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

    def test_simple_paragraph(self) -> None:
        adf = {
            "type": "doc",
            "version": 1,
            "content": [
                {
                    "type": "paragraph",
                    "content": [{"type": "text", "text": "Hello world"}],
                },
            ],
        }
        assert JiraAdapter._extract_text(adf) == "Hello world"

    def test_multiple_paragraphs(self) -> None:
        adf = {
            "type": "doc",
            "version": 1,
            "content": [
                {"type": "paragraph", "content": [{"type": "text", "text": "Line 1"}]},
                {"type": "paragraph", "content": [{"type": "text", "text": "Line 2"}]},
            ],
        }
        result = JiraAdapter._extract_text(adf)
        assert "Line 1" in result
        assert "Line 2" in result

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

    def test_bullet_list(self) -> None:
        adf = {
            "type": "doc",
            "version": 1,
            "content": [_bullet_list("First item", "Second item")],
        }
        result = JiraAdapter._extract_text(adf)
        assert "First item" in result
        assert "Second item" in result

    def test_ordered_list(self) -> None:
        adf = {
            "type": "doc",
            "version": 1,
            "content": [_bullet_list("Step one", "Step two", ordered=True)],
        }
        result = JiraAdapter._extract_text(adf)
        assert "Step one" in result
        assert "Step two" in result

    def test_heading_followed_by_bullet_list(self) -> None:
        """The common shape of a Scope or Acceptance Criteria section."""
        adf = {
            "type": "doc",
            "version": 1,
            "content": [
                {
                    "type": "heading",
                    "attrs": {"level": 2},
                    "content": [{"type": "text", "text": "Scope"}],
                },
                _bullet_list("In scope item", "Out of scope item"),
            ],
        }
        result = JiraAdapter._extract_text(adf)
        assert "## Scope" in result
        assert "In scope item" in result
        assert "Out of scope item" in result
        # The heading must not be glued onto the first list item.
        assert "ScopeIn scope item" not in result

    def test_nested_list_inside_list_item(self) -> None:
        """A list nested inside a listItem must not be dropped either."""
        adf = {
            "type": "doc",
            "version": 1,
            "content": [
                {
                    "type": "bulletList",
                    "content": [
                        {
                            "type": "listItem",
                            "content": [
                                _paragraph("Outer item"),
                                _bullet_list("Inner item"),
                            ],
                        },
                    ],
                },
            ],
        }
        result = JiraAdapter._extract_text(adf)
        assert "Outer item" in result
        assert "Inner item" in result

    def test_list_items_are_separated(self) -> None:
        """Adjacent items must not run together into one unreadable token."""
        adf = {
            "type": "doc",
            "version": 1,
            "content": [_bullet_list("alpha", "beta")],
        }
        assert "alphabeta" not in JiraAdapter._extract_text(adf)

    def test_multi_paragraph_list_item(self) -> None:
        adf = {
            "type": "doc",
            "version": 1,
            "content": [
                {
                    "type": "bulletList",
                    "content": [
                        {
                            "type": "listItem",
                            "content": [_paragraph("First para"), _paragraph("Second para")],
                        },
                    ],
                },
            ],
        }
        result = JiraAdapter._extract_text(adf)
        assert "First para" in result
        assert "Second para" in result

    def test_list_item_with_existing_marker_is_not_double_prefixed(self) -> None:
        """Jira's rich editor keeps a hand-typed marker inside the listItem."""
        adf = {
            "type": "doc",
            "version": 1,
            "content": [_bullet_list("- [ ] a criterion")],
        }
        result = JiraAdapter._extract_text(adf)
        assert "- [ ] a criterion" in result
        assert "- - [ ]" not in result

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

    def test_block_without_content_key(self) -> None:
        """A childless block (rule, mediaSingle) must not raise."""
        adf = {
            "type": "doc",
            "version": 1,
            "content": [
                {"type": "rule"},
                _paragraph("After the rule"),
            ],
        }
        assert "After the rule" in JiraAdapter._extract_text(adf)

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

    def test_mention_keeps_the_display_name(self) -> None:
        """A mention carries its text in attrs, not in a child text node."""
        adf = {
            "type": "doc",
            "version": 1,
            "content": [
                {
                    "type": "paragraph",
                    "content": [
                        {"type": "text", "text": "cc "},
                        {"type": "mention", "attrs": {"text": "@Damian"}},
                        {"type": "text", "text": " please review"},
                    ],
                },
            ],
        }
        assert "cc @Damian please review" in JiraAdapter._extract_text(adf)

    def test_emoji_keeps_its_shortcode(self) -> None:
        adf = {
            "type": "doc",
            "version": 1,
            "content": [
                {"type": "paragraph", "content": [{"type": "emoji", "attrs": {"text": ":tada:"}}]},
            ],
        }
        assert ":tada:" in JiraAdapter._extract_text(adf)

    def test_table_cell_content_is_preserved(self) -> None:
        """Jira tables are common in specs; their cells must not be dropped."""
        adf = {
            "type": "doc",
            "version": 1,
            "content": [
                {
                    "type": "table",
                    "content": [
                        {
                            "type": "tableRow",
                            "content": [
                                {
                                    "type": "tableCell",
                                    "content": [_paragraph("Method")],
                                },
                                {
                                    "type": "tableCell",
                                    "content": [_paragraph("GET")],
                                },
                            ],
                        },
                    ],
                },
            ],
        }
        result = JiraAdapter._extract_text(adf)
        assert "Method" in result
        assert "GET" in result

    def test_deeply_nested_document_does_not_raise(self) -> None:
        """A malformed or hostile payload must degrade, not exhaust the stack."""
        node: dict = _paragraph("deep")
        for _ in range(500):
            node = {"type": "bulletList", "content": [{"type": "listItem", "content": [node]}]}
        result = JiraAdapter._extract_text({"type": "doc", "content": [node]})
        assert isinstance(result, str)

    def test_non_dict_child_is_skipped(self) -> None:
        """A malformed content entry must not crash the walk."""
        adf = {
            "type": "doc",
            "version": 1,
            "content": [
                {"type": "paragraph", "content": ["not-a-node", {"type": "text", "text": "kept"}]},
            ],
        }
        assert "kept" in JiraAdapter._extract_text(adf)

    def test_null_content_is_tolerated(self) -> None:
        """An explicit null content value must be treated as no children."""
        adf = {
            "type": "doc",
            "version": 1,
            "content": [
                {"type": "paragraph", "content": None},
                _paragraph("Survivor"),
            ],
        }
        assert "Survivor" in JiraAdapter._extract_text(adf)

    def test_task_list_items_get_checkbox_markers(self) -> None:
        """Jira's editor checkbox control emits taskList, not bulletList.

        Without a marker the items concatenate into one token and the quality
        scorer's acceptance-criteria check fails, which is the same data loss
        the bulletList fix addresses.
        """
        adf = {
            "type": "doc",
            "version": 1,
            "content": [_task_list(("TODO", "first criterion"), ("DONE", "second criterion"))],
        }
        result = JiraAdapter._extract_text(adf)
        assert "- [ ] first criterion" in result
        assert "- [x] second criterion" in result
        assert "criterionsecond" not in result

    def test_task_list_acceptance_criteria_satisfies_the_scorer(self) -> None:
        """The end-to-end shape an author writes with the checkbox control."""
        adf = {
            "type": "doc",
            "version": 1,
            "content": [
                {
                    "type": "heading",
                    "attrs": {"level": 2},
                    "content": [{"type": "text", "text": "Acceptance Criteria"}],
                },
                _task_list(("TODO", "a criterion"), ("TODO", "another criterion")),
            ],
        }
        assert compute_quality_score(JiraAdapter._extract_text(adf)).has_acceptance_criteria

    def test_task_item_without_state_is_treated_as_open(self) -> None:
        """A missing or unrecognized attrs.state must not lose the marker."""
        adf = {
            "type": "doc",
            "version": 1,
            "content": [
                {
                    "type": "taskList",
                    "content": [{"type": "taskItem", "content": [{"type": "text", "text": "no state"}]}],
                },
            ],
        }
        assert "- [ ] no state" in JiraAdapter._extract_text(adf)

    def test_nested_list_is_indented_one_level(self) -> None:
        """A nested list must read as nested markdown, not flatten into its parent."""
        adf = {
            "type": "doc",
            "version": 1,
            "content": [
                {
                    "type": "bulletList",
                    "content": [
                        {
                            "type": "listItem",
                            "content": [_paragraph("Outer"), _bullet_list("Inner")],
                        },
                    ],
                },
            ],
        }
        result = JiraAdapter._extract_text(adf)
        assert "- Outer" in result
        assert "  - Inner" in result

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

    def test_indented_item_with_typed_marker_keeps_its_indent(self) -> None:
        """Dropping the generated marker must not also drop the nesting indent."""
        adf = {
            "type": "doc",
            "version": 1,
            "content": [
                {
                    "type": "bulletList",
                    "content": [
                        {
                            "type": "listItem",
                            "content": [_paragraph("Outer"), _bullet_list("- [ ] typed")],
                        },
                    ],
                },
            ],
        }
        result = JiraAdapter._extract_text(adf)
        assert "  - [ ] typed" in result
        assert "- - [ ]" not in result

    def test_depth_cap_emits_a_visible_truncation_notice(self) -> None:
        """A truncated body must be distinguishable from a short one."""
        node: dict = _paragraph("deep")
        for _ in range(150):
            node = {"type": "bulletList", "content": [{"type": "listItem", "content": [node]}]}
        result = JiraAdapter._extract_text({"type": "doc", "content": [node]}, issue_key="PROJ-1")
        assert "truncated" in result
        assert "deep" not in result

    def test_null_heading_level_does_not_raise(self) -> None:
        """An explicit null level must not crash the multiply in the heading marker.

        dict.get(key, default) only applies the default when the key is
        missing, so a present-but-null "level" reaches the string multiply
        unguarded unless it is coerced first.
        """
        adf = {
            "type": "doc",
            "content": [
                {"type": "heading", "attrs": {"level": None}, "content": [{"type": "text", "text": "h"}]},
            ],
        }
        assert JiraAdapter._extract_text(adf) == "# h"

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

    def test_boolean_heading_level_is_not_mistaken_for_an_int(self) -> None:
        """bool is an int subclass in Python; True/False are not real ADF levels."""
        adf = {
            "type": "doc",
            "content": [
                {"type": "heading", "attrs": {"level": True}, "content": [{"type": "text", "text": "h"}]},
            ],
        }
        assert JiraAdapter._extract_text(adf) == "# h"

    def test_null_text_node_does_not_raise(self) -> None:
        """A present-but-null text value must not crash the walk or drop siblings.

        The failure is not only the eventual "".join(parts): the very next
        node's end_line() call reads parts[-1] and raises AttributeError on
        None before join is ever reached.
        """
        adf = {
            "type": "doc",
            "content": [
                {"type": "paragraph", "content": [{"type": "text", "text": None}]},
                _paragraph("Survivor"),
            ],
        }
        result = JiraAdapter._extract_text(adf)
        assert "Survivor" in result

    def test_null_mention_text_does_not_raise(self) -> None:
        """attrs.text can be null the same way a text node's text can."""
        adf = {
            "type": "doc",
            "content": [
                {
                    "type": "paragraph",
                    "content": [
                        {"type": "mention", "attrs": {"text": None}},
                        {"type": "text", "text": "after"},
                    ],
                },
            ],
        }
        result = JiraAdapter._extract_text(adf)
        assert "after" in result


class TestParseIssue:
    def test_basic_issue(self) -> None:
        adapter = _adapter()
        task = adapter._parse_issue(_issue_json())
        assert task.id == "42"
        assert task.title == "Fix the login bug"
        assert task.state == TaskState.BACKLOG

    def test_done_status_category(self) -> None:
        adapter = _adapter()
        task = adapter._parse_issue(_issue_json(status_category="Done"))
        assert task.state == TaskState.DONE

    def test_agent_label_determines_state(self) -> None:
        adapter = _adapter()
        task = adapter._parse_issue(_issue_json(labels=["agent:triaged"]))
        assert task.state == TaskState.TRIAGED

    def test_done_overrides_label(self) -> None:
        adapter = _adapter()
        task = adapter._parse_issue(
            _issue_json(labels=["agent:in-progress"], status_category="Done"),
        )
        assert task.state == TaskState.DONE

    def test_url_constructed(self) -> None:
        adapter = _adapter()
        task = adapter._parse_issue(_issue_json(key="TEST-99"))
        assert task.url == "https://test.atlassian.net/browse/TEST-99"

    def test_metadata_includes_key(self) -> None:
        adapter = _adapter()
        task = adapter._parse_issue(_issue_json(key="TEST-7"))
        assert task.metadata["key"] == "TEST-7"

    def test_issue_type_field(self) -> None:
        adapter = _adapter()
        task = adapter._parse_issue(_issue_json(issue_type="Bug"))
        assert task.issue_type == "Bug"

    def test_jira_priority_in_metadata(self) -> None:
        adapter = _adapter()
        task = adapter._parse_issue(_issue_json(priority="Critical"))
        assert task.metadata["jira_priority"] == "Critical"

    def test_jira_priority_maps_to_priority_field(self) -> None:
        adapter = _adapter()
        task = adapter._parse_issue(_issue_json(priority="Critical"))
        assert task.priority == Priority.CRITICAL

    def test_created_at_in_metadata(self) -> None:
        adapter = _adapter()
        task = adapter._parse_issue(_issue_json(created="2024-06-01T12:00:00.000+0000"))
        assert task.metadata["created_at"] == "2024-06-01T12:00:00.000+0000"

    def test_assignee_extracted(self) -> None:
        adapter = _adapter()
        task = adapter._parse_issue(_issue_json(assignee_name="Jane Doe"))
        assert task.assignees == ["Jane Doe"]

    def test_missing_issuetype_defaults_empty(self) -> None:
        adapter = _adapter()
        raw = _issue_json()
        del raw["fields"]["issuetype"]
        task = adapter._parse_issue(raw)
        assert task.issue_type == ""

    def test_missing_priority_defaults_empty(self) -> None:
        adapter = _adapter()
        raw = _issue_json()
        del raw["fields"]["priority"]
        task = adapter._parse_issue(raw)
        assert task.metadata["jira_priority"] == ""
        assert task.priority == Priority.UNDEFINED

    def test_null_priority_defaults_empty(self) -> None:
        adapter = _adapter()
        raw = _issue_json()
        raw["fields"]["priority"] = None
        task = adapter._parse_issue(raw)
        assert task.metadata["jira_priority"] == ""
        assert task.priority == Priority.UNDEFINED


class TestJiraStatusMapping:
    def test_refinement_maps_to_needs_spec(self) -> None:
        adapter = _adapter()
        task = adapter._parse_issue(_issue_json(status_name="Refinement"))
        assert task.state == TaskState.NEEDS_SPEC

    def test_new_maps_to_needs_spec(self) -> None:
        adapter = _adapter()
        task = adapter._parse_issue(_issue_json(status_name="New"))
        assert task.state == TaskState.NEEDS_SPEC

    def test_in_progress_maps_to_in_progress(self) -> None:
        adapter = _adapter()
        task = adapter._parse_issue(
            _issue_json(status_name="In Progress", status_category="In Progress"),
        )
        assert task.state == TaskState.IN_PROGRESS

    def test_code_review_maps_to_in_review(self) -> None:
        adapter = _adapter()
        task = adapter._parse_issue(
            _issue_json(status_name="Code Review", status_category="In Progress"),
        )
        assert task.state == TaskState.IN_REVIEW

    def test_agent_label_overrides_jira_status(self) -> None:
        adapter = _adapter()
        task = adapter._parse_issue(
            _issue_json(status_name="Refinement", labels=["agent:triaged"]),
        )
        assert task.state == TaskState.TRIAGED

    def test_done_overrides_jira_status_mapping(self) -> None:
        adapter = _adapter()
        task = adapter._parse_issue(
            _issue_json(status_name="Refinement", status_category="Done"),
        )
        assert task.state == TaskState.DONE

    def test_unknown_status_falls_to_backlog(self) -> None:
        adapter = _adapter()
        task = adapter._parse_issue(_issue_json(status_name="Custom Status"))
        assert task.state == TaskState.BACKLOG

    def test_on_qa_status_maps_to_on_qa(self) -> None:
        adapter = _adapter()
        task = adapter._parse_issue(
            _issue_json(status_name="On QA", status_category="In Progress"),
        )
        assert task.state == TaskState.ON_QA

    def test_qa_status_maps_to_on_qa(self) -> None:
        adapter = _adapter()
        task = adapter._parse_issue(
            _issue_json(status_name="QA", status_category="In Progress"),
        )
        assert task.state == TaskState.ON_QA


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
    def test_custom_mapping_overrides_default(self) -> None:
        adapter = _adapter(status_mapping={"New": "triaged"})
        task = adapter._parse_issue(_issue_json(status_name="New"))
        assert task.state == TaskState.TRIAGED

    def test_custom_mapping_extends_defaults(self) -> None:
        adapter = _adapter(status_mapping={"ON_QA": "done"})
        task = adapter._parse_issue(_issue_json(status_name="ON_QA"))
        assert task.state == TaskState.DONE

    def test_defaults_still_work_without_config(self) -> None:
        adapter = _adapter()
        task = adapter._parse_issue(_issue_json(status_name="Refinement"))
        assert task.state == TaskState.NEEDS_SPEC

    def test_unmentioned_defaults_preserved(self) -> None:
        adapter = _adapter(status_mapping={"ON_QA": "done"})
        task = adapter._parse_issue(
            _issue_json(status_name="In Progress", status_category="In Progress"),
        )
        assert task.state == TaskState.IN_PROGRESS

    def test_done_category_overrides_custom_mapping(self) -> None:
        adapter = _adapter(status_mapping={"Closed": "backlog"})
        task = adapter._parse_issue(
            _issue_json(status_name="Closed", status_category="Done"),
        )
        assert task.state == TaskState.DONE

    def test_agent_label_wins_over_custom_mapping(self) -> None:
        adapter = _adapter(status_mapping={"In Progress": "done"})
        task = adapter._parse_issue(
            _issue_json(status_name="In Progress", labels=["agent:researched"]),
        )
        assert task.state == TaskState.RESEARCHED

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
    async def test_paginate_fetches_multiple_pages(self) -> None:
        adapter = _adapter()
        page1 = [_issue_json(key=f"TEST-{i}") for i in range(50)]
        page2 = [_issue_json(key=f"TEST-{50 + i}") for i in range(10)]
        route = respx.post("https://test.atlassian.net/rest/api/3/search/jql")
        route.side_effect = [
            Response(200, json={"issues": page1, "nextPageToken": "token-page2"}),
            Response(200, json={"issues": page2}),
        ]
        tasks = await adapter.list_tasks(TaskFilters(paginate=True))
        assert len(tasks) == 60
        assert route.call_count == 2
        body1 = json.loads(route.calls[0].request.content)
        assert "nextPageToken" not in body1
        body2 = json.loads(route.calls[1].request.content)
        assert body2["nextPageToken"] == "token-page2"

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
    async def test_paginate_caps_at_max_issues(self) -> None:
        adapter = _adapter()
        page_count = 40
        responses = []
        for page_idx in range(page_count):
            offset = page_idx * 50
            page = [_issue_json(key=f"TEST-{offset + i}") for i in range(50)]
            token = f"token-page{page_idx + 1}" if page_idx < page_count - 1 else "final"
            responses.append(Response(200, json={"issues": page, "nextPageToken": token}))
        route = respx.post("https://test.atlassian.net/rest/api/3/search/jql")
        route.side_effect = responses
        tasks = await adapter.list_tasks(TaskFilters(paginate=True))
        assert route.call_count == page_count
        assert len(tasks) == 2000
        all_keys = [t.id for t in tasks]
        assert len(all_keys) == len(set(all_keys))
        for call in route.calls:
            body = json.loads(call.request.content)
            assert "startAt" not in body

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

    @respx.mock
    async def test_paginate_stops_on_empty_page(self) -> None:
        adapter = _adapter()
        page1 = [_issue_json(key=f"TEST-{i}") for i in range(50)]
        route = respx.post("https://test.atlassian.net/rest/api/3/search/jql")
        route.side_effect = [
            Response(200, json={"issues": page1, "nextPageToken": "token-page2"}),
            Response(200, json={"issues": [], "nextPageToken": "token-page3"}),
        ]
        tasks = await adapter.list_tasks(TaskFilters(paginate=True))
        assert route.call_count == 2
        assert len(tasks) == 50

    @respx.mock
    async def test_paginate_reports_a_mid_pagination_failure(self) -> None:
        adapter = _adapter()
        page1 = [_issue_json(key=f"TEST-{i}") for i in range(50)]
        route = respx.post("https://test.atlassian.net/rest/api/3/search/jql")
        route.side_effect = [
            Response(200, json={"issues": page1, "nextPageToken": "page2"}),
            Response(500, json={"error": "Internal Server Error"}),
        ]
        with pytest.raises(AdapterError, match="HTTP 500"):
            await adapter.list_tasks(TaskFilters(paginate=True))
        assert route.call_count == 2

    @respx.mock
    async def test_non_paginate_single_request(self) -> None:
        adapter = _adapter()
        route = respx.post("https://test.atlassian.net/rest/api/3/search/jql").mock(
            return_value=Response(200, json={"issues": [_issue_json()]}),
        )
        tasks = await adapter.list_tasks(TaskFilters(state="open"))
        assert len(tasks) == 1
        assert route.call_count == 1


class TestGetTask:
    @respx.mock
    async def test_get_task_success(self) -> None:
        adapter = _adapter()
        respx.get("https://test.atlassian.net/rest/api/3/issue/TEST-42").mock(
            return_value=Response(200, json=_issue_json()),
        )
        task = await adapter.get_task("42")
        assert task.id == "42"
        assert task.title == "Fix the login bug"

    @respx.mock
    async def test_get_task_not_found(self) -> None:
        adapter = _adapter()
        respx.get("https://test.atlassian.net/rest/api/3/issue/TEST-999").mock(
            return_value=Response(404, text="Not found"),
        )
        with pytest.raises(RuntimeError, match="Failed to fetch"):
            await adapter.get_task("999")


class TestGetState:
    @respx.mock
    async def test_state_from_label(self) -> None:
        adapter = _adapter()
        respx.get("https://test.atlassian.net/rest/api/3/issue/TEST-1").mock(
            return_value=Response(200, json=_issue_json(key="TEST-1", labels=["agent:researched"])),
        )
        state = await adapter.get_state("1")
        assert state == TaskState.RESEARCHED

    @respx.mock
    async def test_state_done_from_category(self) -> None:
        adapter = _adapter()
        respx.get("https://test.atlassian.net/rest/api/3/issue/TEST-1").mock(
            return_value=Response(200, json=_issue_json(key="TEST-1", status_category="Done")),
        )
        state = await adapter.get_state("1")
        assert state == TaskState.DONE

    @respx.mock
    async def test_state_default_backlog(self) -> None:
        adapter = _adapter()
        respx.get("https://test.atlassian.net/rest/api/3/issue/TEST-1").mock(
            return_value=Response(200, json=_issue_json(key="TEST-1")),
        )
        state = await adapter.get_state("1")
        assert state == TaskState.BACKLOG

    @respx.mock
    async def test_state_from_jira_status_refinement(self) -> None:
        adapter = _adapter()
        respx.get("https://test.atlassian.net/rest/api/3/issue/TEST-1").mock(
            return_value=Response(200, json=_issue_json(key="TEST-1", status_name="Refinement")),
        )
        state = await adapter.get_state("1")
        assert state == TaskState.NEEDS_SPEC

    @respx.mock
    async def test_state_from_jira_status_code_review(self) -> None:
        adapter = _adapter()
        respx.get("https://test.atlassian.net/rest/api/3/issue/TEST-1").mock(
            return_value=Response(
                200,
                json=_issue_json(key="TEST-1", status_name="Code Review", status_category="In Progress"),
            ),
        )
        state = await adapter.get_state("1")
        assert state == TaskState.IN_REVIEW

    @respx.mock
    async def test_state_done_overrides_jira_status(self) -> None:
        adapter = _adapter()
        respx.get("https://test.atlassian.net/rest/api/3/issue/TEST-1").mock(
            return_value=Response(
                200,
                json=_issue_json(key="TEST-1", status_name="Refinement", status_category="Done"),
            ),
        )
        state = await adapter.get_state("1")
        assert state == TaskState.DONE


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
    async def test_remove_label(self) -> None:
        adapter = _adapter()
        route = respx.put("https://test.atlassian.net/rest/api/3/issue/TEST-1").mock(
            return_value=Response(204),
        )
        await adapter.remove_label("1", "agent:triaged")
        assert route.called
        body = route.calls[0].request.content
        assert b"remove" in body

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
    async def test_assign_to_user_success(self) -> None:
        adapter = _adapter()
        respx.get("https://test.atlassian.net/rest/api/3/user/search").mock(
            return_value=Response(
                200, json=[{"accountId": "acc-123", "emailAddress": "jdoe@example.com", "displayName": "Jane Doe"}]
            ),
        )
        route = respx.put("https://test.atlassian.net/rest/api/3/issue/TEST-1").mock(
            return_value=Response(204),
        )
        await adapter.assign_to_user("1", "jdoe")
        assert route.called
        body = route.calls[0].request.content
        assert b"acc-123" in body
        assert b"jdoe" not in body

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
    async def test_assign_to_user_unresolvable_account_is_non_fatal(self) -> None:
        adapter = _adapter()
        respx.get("https://test.atlassian.net/rest/api/3/user/search").mock(
            return_value=Response(200, json=[]),
        )
        route = respx.put("https://test.atlassian.net/rest/api/3/issue/TEST-1")
        await adapter.assign_to_user("1", "ghost")  # should not raise
        assert not route.called

    @respx.mock
    async def test_assign_to_user_ambiguous_prefix_match_is_non_fatal(self) -> None:
        """A prefix-matched query with no exact identity match must not assign anyone.

        /user/search matches on a prefix basis, so a query like "jdoe" can return
        an unrelated "jdoe2" or "jdoerner" account. Only an exact match on email,
        email local-part, or display name is trusted.
        """
        adapter = _adapter()
        respx.get("https://test.atlassian.net/rest/api/3/user/search").mock(
            return_value=Response(
                200,
                json=[
                    {"accountId": "acc-collision", "emailAddress": "jdoerner@example.com", "displayName": "J Doerner"}
                ],
            ),
        )
        route = respx.put("https://test.atlassian.net/rest/api/3/issue/TEST-1")
        await adapter.assign_to_user("1", "jdoe")  # should not raise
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
    @respx.mock
    async def test_add_reviewer_without_forge_raises(self) -> None:
        # A request that returned normally without a forge read as delivered.
        adapter = _adapter()
        with pytest.raises(RuntimeError, match="Cannot request a reviewer on PR #42"):
            await adapter.add_reviewer("1", 42, "jdoe")
        assert respx.calls.call_count == 0

    async def test_add_reviewer_sends_the_pr_number_and_never_the_jira_key_to_github(self) -> None:
        """The Jira key reaches the GitHub forge only as a log field: gh is called for the PR alone."""
        from sova.adapters.github import GitHubAdapter
        from sova.utils.shell import ShellResult

        forge = GitHubAdapter(repo="owner/repo", github_user="me")
        with patch.object(forge, "_gh", AsyncMock(return_value=ShellResult(0, "", ""))) as gh:
            await _adapter_with_forge(forge).add_reviewer("TEST-123", 42, "jdoe")

        gh.assert_awaited_once_with("pr", "edit", "42", "--repo", "owner/repo", "--add-reviewer", "jdoe")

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

    @respx.mock
    async def test_post_pr_comment_without_forge_raises(self) -> None:
        adapter = _adapter()
        with pytest.raises(RuntimeError, match="Cannot comment on PR #42"):
            await adapter.post_pr_comment(42, "review")
        assert respx.calls.call_count == 0

    @respx.mock
    async def test_get_pr_reviews_without_forge_raises(self) -> None:
        # An empty list read as "no prior reviews", so a re-review was taken for a first one.
        adapter = _adapter()
        with pytest.raises(RuntimeError, match="Cannot read reviews on PR #42"):
            await adapter.get_pr_reviews(42)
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
    async def test_transition_clears_old_labels_and_sets_new(self) -> None:
        adapter = _adapter()
        respx.get("https://test.atlassian.net/rest/api/3/issue/TEST-1").mock(
            return_value=Response(200, json=_issue_json(key="TEST-1", labels=["agent:triaged"])),
        )
        labels_route = respx.put("https://test.atlassian.net/rest/api/3/issue/TEST-1").mock(
            return_value=Response(204),
        )
        respx.get("https://test.atlassian.net/rest/api/3/issue/TEST-1/transitions").mock(
            return_value=Response(200, json={"transitions": [{"id": "31", "name": "In Progress"}]}),
        )
        transition_route = respx.post("https://test.atlassian.net/rest/api/3/issue/TEST-1/transitions").mock(
            return_value=Response(204),
        )
        await adapter.transition_state("1", TaskState.IN_PROGRESS)

        assert json.loads(transition_route.calls[0].request.content) == {"transition": {"id": "31"}}
        label_ops = json.loads(labels_route.calls[0].request.content)["update"]["labels"]
        assert label_ops == [{"remove": "agent:triaged"}, {"add": "agent:in-progress"}]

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
    async def test_transition_to_on_qa(self) -> None:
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
                json={"transitions": [{"id": "41", "name": "On QA", "to": {"name": "On QA"}}]},
            ),
        )
        route = respx.post("https://test.atlassian.net/rest/api/3/issue/TEST-1/transitions").mock(
            return_value=Response(204),
        )
        await adapter.transition_state("1", TaskState.ON_QA)
        assert route.called
        body = route.calls[0].request.content
        assert b'"41"' in body

    @respx.mock
    async def test_transition_to_on_qa_with_config_override(self) -> None:
        adapter = _adapter(state_transitions={"on_qa": "Move to QA"})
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
                        {"id": "50", "name": "Move to QA", "to": {"name": "QA"}},
                        {"id": "41", "name": "On QA", "to": {"name": "On QA"}},
                    ]
                },
            ),
        )
        route = respx.post("https://test.atlassian.net/rest/api/3/issue/TEST-1/transitions").mock(
            return_value=Response(204),
        )
        await adapter.transition_state("1", TaskState.ON_QA)
        assert route.called
        body = route.calls[0].request.content
        assert b'"50"' in body

    @respx.mock
    async def test_transition_no_match_still_updates_labels(self) -> None:
        """The agent:* label is SOVA's own state record, independent of Jira's
        workflow status. Several TaskState values (TRIAGED, RESEARCHED,
        NEEDS_SPEC, HUMAN_ONLY) have no corresponding Jira status by design, so
        the transition lookup legitimately finds no match for them, and that
        must not block the label update, or those states can never be recorded.
        """
        adapter = _adapter()
        respx.get("https://test.atlassian.net/rest/api/3/issue/TEST-1").mock(
            return_value=Response(200, json=_issue_json(key="TEST-1", labels=["agent:triaged"])),
        )
        put_issue = respx.put("https://test.atlassian.net/rest/api/3/issue/TEST-1").mock(
            return_value=Response(204),
        )
        respx.get("https://test.atlassian.net/rest/api/3/issue/TEST-1/transitions").mock(
            return_value=Response(200, json={"transitions": [{"id": "99", "name": "Unrelated Step"}]}),
        )
        await adapter.transition_state("1", TaskState.ON_QA)
        assert put_issue.called
        bodies = [json.loads(call.request.content) for call in put_issue.calls]
        assert any({"remove": "agent:triaged"} in b.get("update", {}).get("labels", []) for b in bodies)
        assert any({"add": "agent:on-qa"} in b.get("update", {}).get("labels", []) for b in bodies)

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

    @respx.mock
    async def test_transition_state_concurrent_calls_never_expose_zero_or_dual_labels(self) -> None:
        """Two concurrent transition_state() calls on the same issue must never let a
        reader observe zero state labels, nor leave two conflicting state labels stuck.

        A plain ``respx`` side effect with no real delay lets both calls'
        GET+PUT sequences run back to back without ever truly overlapping,
        which would pass even without the fix and prove nothing. A sleep
        inside the PUT handler widens the window enough that, without
        ``JiraAdapter._label_lock`` serializing ``_set_state_label`` per
        issue, the second call's GET fires while the first call's PUT is
        still in flight and both new state labels survive (verified
        empirically: removing the lock produces
        ``final_state_labels == ["agent:in-progress", "agent:in-review"]``
        against this exact test body). With the lock, the second call's GET
        cannot start until the first call's PUT has completed.
        """
        adapter = _adapter()
        store = {"labels": ["agent:researched"]}
        call_order: list[str] = []

        async def get_side_effect(request):  # noqa: ANN001, ANN202
            call_order.append("get")
            return Response(200, json=_issue_json(key="TEST-1", labels=list(store["labels"])))

        async def put_side_effect(request):  # noqa: ANN001, ANN202
            call_order.append("put-start")
            await asyncio.sleep(0.02)
            payload = json.loads(request.content)
            ops = payload.get("update", {}).get("labels", [])
            labels = set(store["labels"])
            for op in ops:
                if "remove" in op:
                    labels.discard(op["remove"])
                if "add" in op:
                    labels.add(op["add"])
            store["labels"] = list(labels)
            call_order.append("put-end")
            return Response(204)

        respx.get("https://test.atlassian.net/rest/api/3/issue/TEST-1").mock(side_effect=get_side_effect)
        respx.put("https://test.atlassian.net/rest/api/3/issue/TEST-1").mock(side_effect=put_side_effect)
        respx.get("https://test.atlassian.net/rest/api/3/issue/TEST-1/transitions").mock(
            return_value=Response(200, json={"transitions": []}),
        )

        await asyncio.gather(
            adapter.transition_state("1", TaskState.IN_PROGRESS),
            adapter.transition_state("1", TaskState.IN_REVIEW),
        )

        # The lock forces the second call's GET+PUT to wait for the first
        # call's to fully complete: never interleaved.
        assert call_order == ["get", "put-start", "put-end", "get", "put-start", "put-end"]
        final_state_labels = [lbl for lbl in store["labels"] if lbl in _LABEL_TO_STATE]
        assert len(final_state_labels) == 1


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
    async def test_no_matching_transition_name(self) -> None:
        adapter = _adapter()
        respx.get("https://test.atlassian.net/rest/api/3/issue/TEST-1/transitions").mock(
            return_value=Response(200, json={"transitions": [{"id": "99", "name": "Unrelated Action"}]}),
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
    async def test_create_issue_basic(self) -> None:
        adapter = _adapter()
        route = respx.post("https://test.atlassian.net/rest/api/3/issue").mock(
            return_value=Response(201, json={"id": "10042", "key": "TEST-42", "self": "..."}),
        )
        respx.get("https://test.atlassian.net/rest/api/3/issue/TEST-42").mock(
            return_value=Response(200, json=_issue_json(key="TEST-42", summary="New task")),
        )
        task = await adapter.create_issue("New task", "Description text")
        assert task.id == "42"
        assert task.title == "New task"
        body = json.loads(route.calls[0].request.content)
        # No priority label is injected here: GitHub's "priority: undefined" default
        # is GitHub-canonical (space-containing) and Jira rejects labels with spaces;
        # Jira derives priority from its native priority field instead.
        assert "labels" not in body["fields"]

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

    @respx.mock
    async def test_create_issue_multi_paragraph_body(self) -> None:
        adapter = _adapter()
        route = respx.post("https://test.atlassian.net/rest/api/3/issue").mock(
            return_value=Response(201, json={"key": "TEST-45"}),
        )
        respx.get("https://test.atlassian.net/rest/api/3/issue/TEST-45").mock(
            return_value=Response(200, json=_issue_json(key="TEST-45")),
        )
        await adapter.create_issue("Title", "Para 1\n\nPara 2\n\nPara 3")
        body = json.loads(route.calls[0].request.content)
        adf_content = body["fields"]["description"]["content"]
        assert len(adf_content) == 3
        assert adf_content[0]["content"][0]["text"] == "Para 1"
        assert adf_content[2]["content"][0]["text"] == "Para 3"


class TestGetAvailableTransitions:
    @respx.mock
    async def test_returns_transitions(self) -> None:
        adapter = _adapter()
        respx.get("https://test.atlassian.net/rest/api/3/issue/TEST-1/transitions").mock(
            return_value=Response(
                200,
                json={
                    "transitions": [
                        {"id": "11", "name": "To Do", "to": {"name": "To Do", "id": "1"}},
                        {"id": "21", "name": "In Progress", "to": {"name": "In Progress", "id": "2"}},
                        {"id": "31", "name": "Done", "to": {"name": "Done", "id": "3"}},
                    ],
                },
            ),
        )
        result = await adapter.get_available_transitions("1")
        assert len(result) == 3
        assert result[0] == {"id": "11", "name": "To Do", "to_status": "To Do"}
        assert result[1] == {"id": "21", "name": "In Progress", "to_status": "In Progress"}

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

    def test_story_points_from_custom_field(self) -> None:
        adapter = _adapter()
        raw = _issue_json()
        raw["fields"]["customfield_10028"] = 3
        task = adapter._parse_issue(raw)
        assert task.story_points == 3.0

    def test_story_points_zero_is_valid(self) -> None:
        adapter = _adapter()
        raw = _issue_json()
        raw["fields"]["story_points"] = 0
        task = adapter._parse_issue(raw)
        assert task.story_points == 0.0

    def test_story_points_zero_not_overridden_by_custom_field(self) -> None:
        adapter = _adapter()
        raw = _issue_json()
        raw["fields"]["story_points"] = 0
        raw["fields"]["customfield_10028"] = 5
        task = adapter._parse_issue(raw)
        assert task.story_points == 0.0

    def test_story_points_none_when_missing(self) -> None:
        adapter = _adapter()
        task = adapter._parse_issue(_issue_json())
        assert task.story_points is None

    def test_sprint_name_extracted(self) -> None:
        adapter = _adapter()
        raw = _issue_json()
        raw["fields"]["sprint"] = {"id": 1, "name": "Sprint 5", "state": "active"}
        task = adapter._parse_issue(raw)
        assert task.sprint == "Sprint 5"

    def test_sprint_empty_when_missing(self) -> None:
        adapter = _adapter()
        task = adapter._parse_issue(_issue_json())
        assert task.sprint == ""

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

    def test_issue_type_as_first_class_field(self) -> None:
        adapter = _adapter()
        task = adapter._parse_issue(_issue_json(issue_type="Bug"))
        assert task.issue_type == "Bug"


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
    async def test_list_milestones_all(self) -> None:
        adapter = _adapter()
        respx.get("https://test.atlassian.net/rest/api/3/project/TEST/versions").mock(
            return_value=Response(
                200,
                json=[
                    {"name": "Phase 1", "released": False, "archived": False},
                    {"name": "Old", "released": True, "archived": False},
                ],
            ),
        )
        milestones = await adapter.list_milestones(state="all")
        assert len(milestones) == 2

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
    @pytest.mark.parametrize(
        ("level", "expected"),
        [
            (Priority.CRITICAL, "Highest"),
            (Priority.HIGH, "High"),
            (Priority.LOW, "Low"),
        ],
    )
    async def test_sets_the_instances_own_name(self, level: Priority, expected: str) -> None:
        respx.get(self._EDITMETA).mock(return_value=self._editmeta(self._PRIORITIES))
        route = respx.put(f"{self._URL}/issue/TEST-42").mock(return_value=Response(204))

        await _adapter().set_priority("42", level)

        assert json.loads(route.calls[0].request.content) == {"fields": {"priority": {"name": expected}}}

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
    async def test_only_the_projects_allowed_names_are_considered(self) -> None:
        # The instance-wide list has High, but this project's scheme allows only its alias Major.
        respx.get(f"{self._URL}/priority").mock(return_value=Response(200, json=[{"name": "High"}, {"name": "Major"}]))
        respx.get(self._EDITMETA).mock(return_value=self._editmeta([{"name": "Major"}, {"name": "Low"}]))
        route = respx.put(f"{self._URL}/issue/TEST-42").mock(return_value=Response(204))

        await _adapter().set_priority("42", Priority.HIGH)

        assert json.loads(route.calls[0].request.content)["fields"]["priority"]["name"] == "Major"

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

    async def test_the_label_write_replaces_only_the_labels_that_were_judged(self) -> None:
        adapter = _adapter()
        judged = _issue_json(key="TEST-1", labels=["agent:in-progress"])
        later = _issue_json(key="TEST-1", labels=["agent:in-progress", "agent:needs-spec"])
        with respx.mock, patch.object(adapter, "_trigger_transition", AsyncMock(return_value=False)):
            get = respx.get(self.URL).mock(
                side_effect=[httpx.Response(200, json=judged), httpx.Response(200, json=later)]
            )
            put = respx.put(self.URL).mock(return_value=httpx.Response(204))
            _, moved = await adapter.transition_state_if("TEST-1", TaskState.TRIAGED, lambda _task: True)

        assert moved is True
        assert get.call_count == 1
        assert json.loads(put.calls.last.request.content) == {
            "update": {"labels": [{"remove": "agent:in-progress"}, {"add": "agent:triaged"}]}
        }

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
    async def test_case_insensitive_transition_matching(self) -> None:
        """Test that case-insensitive matching works for transition names."""
        adapter = _adapter()
        respx.get("https://test.atlassian.net/rest/api/3/issue/TEST-1").mock(
            return_value=Response(200, json=_issue_json(key="TEST-1")),
        )
        respx.put("https://test.atlassian.net/rest/api/3/issue/TEST-1").mock(
            return_value=Response(204),
        )
        # JIRA API returns "on qa" (all lowercase) but default mapping has "On QA"
        respx.get("https://test.atlassian.net/rest/api/3/issue/TEST-1/transitions").mock(
            return_value=Response(
                200,
                json={"transitions": [{"id": "61", "name": "on qa", "to": {"name": "QA"}}]},
            ),
        )
        route = respx.post("https://test.atlassian.net/rest/api/3/issue/TEST-1/transitions").mock(
            return_value=Response(204),
        )
        await adapter.transition_state("1", TaskState.ON_QA)
        assert route.called
        body = route.calls[0].request.content
        assert b'"61"' in body

    @respx.mock
    async def test_config_override_takes_precedence(self) -> None:
        """Test that config overrides still take precedence over auto-derived names."""
        adapter = _adapter(state_transitions={"needs_spec": "Custom Refinement"})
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
                        {"id": "99", "name": "Custom Refinement", "to": {"name": "Needs Spec"}},
                        {"id": "51", "name": "Refinement", "to": {"name": "Refinement"}},
                    ]
                },
            ),
        )
        route = respx.post("https://test.atlassian.net/rest/api/3/issue/TEST-1/transitions").mock(
            return_value=Response(204),
        )
        await adapter.transition_state("1", TaskState.NEEDS_SPEC)
        assert route.called
        body = route.calls[0].request.content
        assert b'"99"' in body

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

    @pytest.mark.parametrize("fields_priority", [None, {"name": "Unprioritized"}])
    def test_no_priority_set_is_undefined_without_an_unmapped_log(self, fields_priority: dict | None) -> None:
        data = _issue_json()
        data["fields"]["priority"] = fields_priority
        with capture_logs() as logs:
            task = _adapter()._parse_issue(data)
        assert task.priority is Priority.UNDEFINED
        assert not [e for e in logs if e["event"] == "priority.unmapped"]


class TestGetTasksByKeys:
    _URL = "https://test.atlassian.net/rest/api/3/issue/bulkfetch"

    @respx.mock
    async def test_one_request_with_normalized_deduplicated_valid_keys(self) -> None:
        route = respx.post(self._URL).mock(
            return_value=Response(
                200,
                json={
                    "issues": [_issue_json(key="TEST-1", priority="P1 - Critical")],
                    "issueErrors": [{"errorMessages": ["Issue TEST-2 does not exist"]}],
                },
            )
        )

        tasks = await _adapter().get_tasks_by_keys([" test-1 ", "TEST-1", "TEST-2", 'X-1") OR (1=1', "nodash"])

        assert route.call_count == 1
        assert json.loads(route.calls[0].request.content)["issueIdsOrKeys"] == ["TEST-1", "TEST-2"]
        assert [(t.metadata["key"], t.priority) for t in tasks] == [("TEST-1", Priority.CRITICAL)]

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
    async def test_tasks_carry_the_status_and_priority_names_the_work_page_reads(self) -> None:
        respx.post(self._URL).mock(
            return_value=Response(
                200, json={"issues": [_issue_json(key="TEST-1", status_name="In Progress", priority="P1 - Critical")]}
            )
        )

        [task] = await _adapter().get_tasks_by_keys(["TEST-1"])

        assert task.metadata["key"] == "TEST-1"
        assert task.metadata["status"] == "In Progress"
        assert task.metadata["jira_priority"] == "P1 - Critical"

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
    async def test_sends_the_schemes_name_for_the_planner_priority(self) -> None:
        respx.get(self._TYPES).mock(
            return_value=Response(200, json={"issueTypes": [{"id": "3", "name": "Bug"}, {"id": "10", "name": "Task"}]})
        )
        respx.get(f"{self._TYPES}/10").mock(
            return_value=Response(
                200,
                json={
                    "fields": [
                        {"fieldId": "summary"},
                        {"fieldId": "priority", "allowedValues": [{"name": "Major"}, {"name": "P1 - Critical"}]},
                    ]
                },
            )
        )
        route = self._mock_create()

        await _adapter().create_issue("Title", priority=Priority.CRITICAL)

        assert json.loads(route.calls[0].request.content)["fields"]["priority"] == {"name": "P1 - Critical"}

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
    async def test_reads_later_metadata_pages_to_find_the_type_and_the_priority_field(self) -> None:
        from sova.adapters.jira import _CREATEMETA_PAGE_SIZE

        filler_types = [{"id": str(n), "name": f"Type {n}"} for n in range(_CREATEMETA_PAGE_SIZE)]
        filler_fields = [{"fieldId": f"customfield_{n}"} for n in range(_CREATEMETA_PAGE_SIZE)]

        def _page(first: list[dict], second: list[dict], key: str):
            def respond(request):
                start = int(request.url.params.get("startAt", "0"))
                entries = first if start == 0 else second
                return Response(200, json={key: entries, "startAt": start, "total": len(first) + len(second)})

            return respond

        types = respx.get(self._TYPES).mock(
            side_effect=_page(filler_types, [{"id": "10", "name": "Task"}], "issueTypes")
        )
        fields = respx.get(f"{self._TYPES}/10").mock(
            side_effect=_page(filler_fields, self._PRIORITY_FIELDS["fields"], "fields")
        )
        route = self._mock_create()

        await _adapter().create_issue("Title", priority=Priority.HIGH)

        assert types.call_count == 2
        assert fields.call_count == 2
        assert fields.calls[1].request.url.params["startAt"] == str(_CREATEMETA_PAGE_SIZE)
        assert json.loads(route.calls[0].request.content)["fields"]["priority"] == {"name": "High"}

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

    @respx.mock
    async def test_undefined_priority_reads_no_metadata_and_sends_no_field(self) -> None:
        meta = respx.get(self._TYPES).mock(return_value=Response(200, json={"issueTypes": []}))
        route = self._mock_create()

        await _adapter().create_issue("Title")

        assert not meta.called
        assert "priority" not in json.loads(route.calls[0].request.content)["fields"]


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
