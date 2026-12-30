"""Tests for SOVA task adapters."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, patch

import pytest
from structlog.testing import capture_logs

from sova.adapters import create_adapter
from sova.adapters.base import (
    AdapterError,
    AssigneeUnavailableError,
    LabelUnavailableError,
    Milestone,
    Task,
    TaskAdapter,
    TaskFilters,
    TaskState,
)
from sova.adapters.github import (
    _NATIVE_RELATIONSHIP_CHUNK,
    _STATE_LABELS,
    _STATE_TO_BOARD_NAMES,
    GitHubAdapter,
    _parse_issue,
    _ProjectBoardMeta,
)
from sova.adapters.jira import JiraAdapter
from sova.adapters.priority import Priority
from sova.config.models import _VALID_TASK_STATES, ProjectConfig, TaskSourceConfig
from sova.supervisor import github_quota
from sova.supervisor.github_quota import get_github_quota_tracker
from sova.utils.shell import ShellResult

# ---------------------------------------------------------------------------
# TaskState enum
# ---------------------------------------------------------------------------


class TestTaskState:
    def test_all_states_exist(self) -> None:
        states = {s.value for s in TaskState}
        assert states == {
            "backlog",
            "triaged",
            "researched",
            "in_progress",
            "in_review",
            "on_qa",
            "done",
            "needs_spec",
            "human_only",
        }

    def test_string_value(self) -> None:
        assert TaskState.IN_PROGRESS == "in_progress"
        assert str(TaskState.DONE) == "done"

    def test_on_qa_state_exists(self) -> None:
        assert TaskState.ON_QA == "on_qa"

    def test_valid_task_states_matches_enum(self) -> None:
        enum_values = {s.value for s in TaskState}
        assert _VALID_TASK_STATES == enum_values


class TestGitHubOnQaMappings:
    def test_state_labels_contains_on_qa(self) -> None:
        assert TaskState.ON_QA in _STATE_LABELS
        assert _STATE_LABELS[TaskState.ON_QA] == "agent:on-qa"

    def test_board_names_contains_on_qa(self) -> None:
        assert TaskState.ON_QA in _STATE_TO_BOARD_NAMES
        names = _STATE_TO_BOARD_NAMES[TaskState.ON_QA]
        assert "on qa" in names
        assert "qa" in names


# ---------------------------------------------------------------------------
# Task dataclass
# ---------------------------------------------------------------------------


class TestTask:
    def test_create_task(self) -> None:
        task = Task(
            id="42",
            title="Fix login bug",
            body="The login page crashes",
            state=TaskState.BACKLOG,
            labels=["bug", "critical"],
            assignees=[],
            url="https://github.com/user/repo/issues/42",
        )
        assert task.id == "42"
        assert task.title == "Fix login bug"
        assert task.state == TaskState.BACKLOG
        assert "bug" in task.labels

    def test_task_defaults(self) -> None:
        task = Task(id="1", title="Test")
        assert task.body == ""
        assert task.state == TaskState.BACKLOG
        assert task.labels == []
        assert task.assignees == []
        assert task.url == ""
        assert task.milestone == ""
        assert task.metadata == {}
        assert task.issue_type == ""
        assert task.story_points is None
        assert task.sprint == ""
        assert task.components == []
        assert task.fix_versions == []

    def test_task_rich_metadata(self) -> None:
        task = Task(
            id="1",
            title="Test",
            issue_type="Bug",
            story_points=5.0,
            sprint="Sprint 3",
            components=["Backend", "API"],
            fix_versions=["v1.0", "v1.1"],
        )
        assert task.issue_type == "Bug"
        assert task.story_points == 5.0
        assert task.sprint == "Sprint 3"
        assert task.components == ["Backend", "API"]
        assert task.fix_versions == ["v1.0", "v1.1"]


# ---------------------------------------------------------------------------
# Milestone dataclass
# ---------------------------------------------------------------------------


class TestMilestone:
    def test_create_milestone(self) -> None:
        m = Milestone(title="Phase 1: Now", state="open", description="Current work")
        assert m.title == "Phase 1: Now"
        assert m.state == "open"
        assert m.description == "Current work"

    def test_milestone_defaults(self) -> None:
        m = Milestone(title="Test")
        assert m.state == "open"
        assert m.description == ""


# ---------------------------------------------------------------------------
# TaskAdapter (abstract: verify interface)
# ---------------------------------------------------------------------------


class TestTaskAdapterInterface:
    def test_cannot_instantiate_abstract(self) -> None:
        with pytest.raises(TypeError):
            TaskAdapter(repo="user/repo")  # type: ignore[abstract]

    def test_subclass_must_implement_methods(self) -> None:
        required_methods = [
            "list_tasks",
            "get_task",
            "transition_state",
            "assign",
            "assign_to_user",
            "set_assignee",
            "add_reviewer",
            "add_label",
            "remove_label",
            "change_labels",
            "post_comment",
            "post_pr_comment",
            "edit_body",
            "get_state",
            "link_pr",
            "get_pr_reviews",
            "create_issue",
            "get_available_transitions",
            "list_milestones",
            "create_milestone",
            "set_milestone",
            "set_priority",
        ]

        class IncompleteAdapter(TaskAdapter):
            pass

        with pytest.raises(TypeError):
            IncompleteAdapter(repo="user/repo")  # type: ignore[abstract]

        # Verify the ABC has the methods defined
        for method in required_methods:
            assert hasattr(TaskAdapter, method)


# ---------------------------------------------------------------------------
# GitHubAdapter: unit tests with mocked shell calls
# ---------------------------------------------------------------------------


# Helpers for creating mock shell results
def _shell_result(stdout: str = "", stderr: str = "", returncode: int = 0):
    """Create a mock ShellResult."""
    return ShellResult(returncode=returncode, stdout=stdout, stderr=stderr)


def _gh_issues_json() -> str:
    """Sample gh issue list JSON output."""
    return json.dumps(
        [
            {
                "number": 42,
                "title": "Fix login bug",
                "body": "Login crashes on submit",
                "state": "OPEN",
                "labels": [{"name": "bug"}, {"name": "agent:ready"}],
                "assignees": [{"login": "dev-bot"}],
                "milestone": {"title": "v1.0"},
                "url": "https://github.com/user/repo/issues/42",
            },
            {
                "number": 15,
                "title": "Add dark mode",
                "body": "Implement dark theme",
                "state": "OPEN",
                "labels": [{"name": "feature"}],
                "assignees": [],
                "milestone": None,
                "url": "https://github.com/user/repo/issues/15",
            },
        ]
    )


class TestGitHubAdapter:
    def setup_method(self) -> None:
        self.adapter = GitHubAdapter(repo="user/repo")

    @pytest.fixture
    def mock_run(self):
        with (
            patch("sova.adapters.github.run", new_callable=AsyncMock) as mock,
            patch("sova.adapters.github.resolve_gh_env", new_callable=AsyncMock, return_value=None),
        ):
            yield mock

    # list_tasks

    async def test_list_tasks_with_milestone_filter(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result(stdout="[]")

        await self.adapter.list_tasks(filters=TaskFilters(milestone="v1.0"))

        call_args = mock_run.call_args[0]
        assert "--milestone" in call_args
        assert "v1.0" in call_args

    async def test_list_tasks_with_labels_filter(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result(stdout="[]")

        await self.adapter.list_tasks(filters=TaskFilters(labels=["bug", "critical"]))

        call_args = mock_run.call_args[0]
        assert "--label" in call_args
        assert "bug,critical" in call_args

    async def test_list_tasks_gh_failure_raises(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result(returncode=1, stderr="API error")

        with pytest.raises(AdapterError, match="Failed to fetch issues"):
            await self.adapter.list_tasks()

    async def test_list_tasks_bad_json_raises(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result(stdout="not valid json {{{")

        with pytest.raises(AdapterError, match="Failed to parse issue list"):
            await self.adapter.list_tasks()

    async def test_list_tasks_paginate_uses_high_limit(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result(stdout="[]")

        await self.adapter.list_tasks(filters=TaskFilters(paginate=True))

        call_args = mock_run.call_args[0]
        assert "--limit" in call_args
        limit_idx = call_args.index("--limit")
        assert call_args[limit_idx + 1] == "5000"

    async def test_list_tasks_paginate_ceiling_is_logged(self, mock_run: AsyncMock) -> None:
        issues = [{"number": n, "title": "t", "body": "", "state": "OPEN", "labels": []} for n in range(1, 5001)]
        mock_run.return_value = _shell_result(stdout=json.dumps(issues))

        with patch("sova.adapters.github.log") as log:
            await self.adapter.list_tasks(filters=TaskFilters(paginate=True))

        log.warning.assert_any_call("list_tasks.paginate_ceiling", repo=self.adapter.repo, limit=5000)

    async def test_list_tasks_default_limit_without_paginate(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result(stdout="[]")

        await self.adapter.list_tasks(filters=TaskFilters(limit=100))

        call_args = mock_run.call_args[0]
        assert "--limit" in call_args
        limit_idx = call_args.index("--limit")
        assert call_args[limit_idx + 1] == "100"

        # get_task

    async def test_get_task_not_found(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result(returncode=1, stderr="not found")

        with pytest.raises(RuntimeError, match="Failed to fetch"):
            await self.adapter.get_task("999")

    # transition_state

    async def test_transition_state_in_progress_adds_label(self, mock_run: AsyncMock) -> None:
        # First call: read current labels. Second call: single PATCH that
        # replaces the full label array (the atomic swap).
        mock_run.side_effect = [
            _shell_result(stdout='{"labels": []}'),
            _shell_result(),
        ]

        await self.adapter.transition_state("42", TaskState.IN_PROGRESS)

        assert mock_run.call_count == 2
        patch_args, patch_kwargs = mock_run.call_args_list[1]
        assert "PATCH" in patch_args
        assert "repos/user/repo/issues/42" in patch_args
        payload = json.loads(patch_kwargs["stdin"])
        assert payload["labels"] == ["agent:in-progress"]

    async def test_transition_state_preserves_non_state_labels(self, mock_run: AsyncMock) -> None:
        mock_run.side_effect = [
            _shell_result(stdout=json.dumps({"labels": [{"name": "bug"}, {"name": "agent:researched"}]})),
            _shell_result(),
        ]

        await self.adapter.transition_state("42", TaskState.IN_PROGRESS)

        _patch_args, patch_kwargs = mock_run.call_args_list[1]
        payload = json.loads(patch_kwargs["stdin"])
        assert sorted(payload["labels"]) == sorted(["bug", "agent:in-progress"])

    async def test_transition_state_auto_creates_missing_state_label(self, mock_run: AsyncMock) -> None:
        mock_run.side_effect = [
            _shell_result(stdout='{"labels": []}'),
            _shell_result(returncode=1, stderr="label 'agent:in-progress' not found"),
            _shell_result(),  # label create succeeds
            _shell_result(),  # retry PATCH succeeds
        ]

        await self.adapter.transition_state("42", TaskState.IN_PROGRESS)

        assert mock_run.call_count == 4
        create_args = mock_run.call_args_list[2][0]
        assert "label" in create_args
        assert "create" in create_args
        assert "agent:in-progress" in create_args

    @pytest.mark.parametrize(
        ("read", "error"),
        [({"returncode": 1, "stderr": "boom"}, "Failed to read labels"), ({"stdout": "{"}, "Failed to parse labels")],
    )
    async def test_transition_state_if_never_writes_on_an_unreadable_issue(
        self, mock_run: AsyncMock, read: dict, error: str
    ) -> None:
        mock_run.return_value = _shell_result(**read)

        with pytest.raises(RuntimeError, match=error):
            await self.adapter.transition_state_if("42", TaskState.IN_REVIEW, lambda _task: True)

        assert mock_run.await_count == 1

    @pytest.mark.parametrize("hang", ["read", "write"])
    async def test_transition_state_if_deadline_bounds_the_read_and_not_the_write(
        self, mock_run: AsyncMock, hang: str
    ) -> None:
        issue = {"number": 42, "state": "OPEN", "labels": [{"name": "agent:human-only"}]}
        calls: list[str] = []

        async def gh(*args: object, **_kwargs: object) -> ShellResult:
            kind = "read" if "view" in args else "write"
            calls.append(kind)
            if kind == hang:
                await asyncio.sleep(0.2)
            return _shell_result(stdout=json.dumps(issue))

        mock_run.side_effect = gh
        deadline = asyncio.get_running_loop().time() + 0.05
        move = self.adapter.transition_state_if("42", TaskState.IN_REVIEW, lambda _task: True, read_deadline=deadline)

        if hang == "read":
            with pytest.raises(TimeoutError):
                await move
            assert calls == ["read"]
        else:
            assert (await move)[1] is True
            assert calls == ["read", "write"]

    # assign

    async def test_assign(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result()
        self.adapter.github_user = "testuser"

        result = await self.adapter.assign("42", "developer")

        assert result is True
        call_args = mock_run.call_args[0]
        assert "issue" in call_args
        assert "edit" in call_args

    # assign_to_user / add_reviewer

    async def test_assign_to_user_failure_is_non_fatal(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result(returncode=1, stderr="not found")

        with capture_logs() as logs:
            await self.adapter.assign_to_user("42", "jdoe")

        assert [e["event"] for e in logs if e["log_level"] == "warning"] == ["assign_to_user.failed"]

    @pytest.mark.parametrize(("name", "sent"), [("jdoe", ["jdoe"]), ("", [])])
    async def test_set_assignee_replaces_the_whole_set_in_one_call(
        self, mock_run: AsyncMock, name: str, sent: list[str]
    ) -> None:
        mock_run.return_value = _shell_result(stdout=json.dumps({"assignees": [{"login": n.title()} for n in sent]}))

        await self.adapter.set_assignee("42", name)

        [call] = mock_run.await_args_list
        assert "repos/user/repo/issues/42" in call.args
        assert "PATCH" in call.args
        assert json.loads(call.kwargs["stdin"]) == {"assignees": sent}

    @pytest.mark.parametrize(
        ("name", "result", "error"),
        [
            pytest.param("jdoe", {"stdout": '{"assignees": []}'}, AssigneeUnavailableError, id="silently dropped"),
            pytest.param(
                "jdoe", {"returncode": 1, "stderr": "gh: Invalid (HTTP 422)"}, AssigneeUnavailableError, id="rejected"
            ),
            pytest.param("jdoe", {"returncode": 1, "stderr": "gh: (HTTP 500)"}, RuntimeError, id="failed"),
            pytest.param(
                "jdoe",
                {"returncode": 1, "stderr": "gh: Forbidden (HTTP 403)"},
                AssigneeUnavailableError,
                id="forbidden",
            ),
            pytest.param(
                "", {"returncode": 1, "stderr": "gh: Forbidden (HTTP 403)"}, AssigneeUnavailableError, id="no clearing"
            ),
            pytest.param(
                "", {"returncode": 1, "stderr": "API rate limit exceeded (HTTP 403)"}, RuntimeError, id="rate limited"
            ),
            pytest.param("jdoe", {"stdout": "not json"}, RuntimeError, id="unreadable answer"),
            pytest.param(
                "", {"stdout": '{"assignees": [{"login": "old"}]}'}, AssigneeUnavailableError, id="not cleared"
            ),
        ],
    )
    async def test_set_assignee_raises_when_github_did_not_do_it(
        self, mock_run: AsyncMock, name: str, result: dict, error: type[Exception]
    ) -> None:
        mock_run.return_value = _shell_result(**result)

        with pytest.raises(error):
            await self.adapter.set_assignee("42", name)

    async def test_add_reviewer_failure_is_non_fatal(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result(returncode=1, stderr="not found")

        with capture_logs() as logs:
            await self.adapter.add_reviewer("42", 7, "jdoe")

        assert [e["event"] for e in logs if e["log_level"] == "warning"] == ["add_reviewer.failed"]

    # add_label / remove_label

    async def test_add_label_auto_create_fails_raises(self, mock_run: AsyncMock) -> None:
        """When label create itself fails, raise RuntimeError."""
        mock_run.side_effect = [
            _shell_result(returncode=1, stderr="label 'x' not found"),
            _shell_result(returncode=1, stderr="Permission denied"),
        ]

        with pytest.raises(RuntimeError, match="Failed to create label"):
            await self.adapter.add_label("42", "x")

    async def test_add_label_create_already_exists_still_retries(self, mock_run: AsyncMock) -> None:
        """A concurrent caller may create the label first: _create_label() must
        treat "already exists" as success and let the retry add-label proceed,
        rather than raising and aborting before the retry.
        """
        mock_run.side_effect = [
            _shell_result(returncode=1, stderr="label 'agent:custom' not found"),
            _shell_result(returncode=1, stderr='label with name "agent:custom" already exists'),
            _shell_result(),  # retry add-label succeeds
        ]

        await self.adapter.add_label("42", "agent:custom")

        assert mock_run.call_count == 3

    async def test_add_label_retry_after_create_fails_raises(self, mock_run: AsyncMock) -> None:
        """When retry after label create also fails, raise RuntimeError."""
        mock_run.side_effect = [
            _shell_result(returncode=1, stderr="label 'x' not found"),
            _shell_result(),  # label create succeeds
            _shell_result(returncode=1, stderr="Unexpected error"),
        ]

        with pytest.raises(RuntimeError, match="Failed to add label"):
            await self.adapter.add_label("42", "x")

    async def test_change_labels_adds_before_it_removes(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result(stdout='{"labels": [{"name": "agent:human-only"}, {"name": "a/b"}]}')

        await self.adapter.change_labels("42", add=["agent:ready"], remove=["agent:human-only", "a/b"])

        _read, add, *deletes = [call.args for call in mock_run.await_args_list]
        assert add[-2:] == ("--add-label", "agent:ready")
        assert [args[-3:] for args in deletes] == [
            ("repos/user/repo/issues/42/labels/agent%3Ahuman-only", "--method", "DELETE"),
            ("repos/user/repo/issues/42/labels/a%2Fb", "--method", "DELETE"),
        ]

    async def test_change_labels_raises_when_github_refuses_a_removal(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result(returncode=1, stderr="gh: Forbidden (HTTP 403)")

        with pytest.raises(LabelUnavailableError, match="may not edit"):
            await self.adapter.change_labels("42", remove=["agent:ready"])

    @pytest.mark.parametrize(
        "stderr",
        ["gh: Forbidden (HTTP 403)", "GraphQL: u does not have the correct permissions to execute `AddLabels`"],
    )
    async def test_change_labels_says_why_github_refused_an_addition(self, mock_run: AsyncMock, stderr: str) -> None:
        mock_run.return_value = _shell_result(returncode=1, stderr=stderr)

        with pytest.raises(LabelUnavailableError, match="may not edit"):
            await self.adapter.change_labels("42", add=["agent:ready"])

    async def test_change_labels_keeps_a_label_the_issue_already_had(self, mock_run: AsyncMock) -> None:
        mock_run.side_effect = [
            _shell_result(stdout='{"labels": [{"name": "agent:ready"}, {"name": "agent:human-only"}]}'),
            _shell_result(),
            _shell_result(returncode=1, stderr="gh: Forbidden (HTTP 403)"),
        ]

        with pytest.raises(LabelUnavailableError):
            await self.adapter.change_labels("42", add=["agent:ready"], remove=["agent:human-only"])

        assert mock_run.await_count == 3

    async def test_change_labels_adds_a_name_with_a_comma_as_one_label(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result()

        await self.adapter.change_labels("42", add=['area: "a", b'])

        assert mock_run.await_args.args[-2:] == ("--add-label", '"area: ""a"", b"')

    async def test_change_labels_takes_an_absent_label_as_removed(self, mock_run: AsyncMock) -> None:
        mock_run.side_effect = [
            _shell_result(
                stdout='{"labels": [{"name": "agent:interactive-recommended"}, {"name": "agent:human-only"}]}'
            ),
            _shell_result(),
            _shell_result(returncode=1, stderr="gh: Label does not exist (HTTP 404)"),
            _shell_result(),
        ]

        await self.adapter.change_labels(
            "42", add=["agent:ready"], remove=["agent:interactive-recommended", "agent:human-only"]
        )

        assert [call.args[-1] for call in mock_run.await_args_list].count("DELETE") == 2

    async def test_change_labels_takes_back_its_addition_when_a_removal_fails(self, mock_run: AsyncMock) -> None:
        mock_run.side_effect = [
            _shell_result(stdout='{"labels": [{"name": "agent:human-only"}]}'),
            _shell_result(),
            _shell_result(returncode=1, stderr="gh: Forbidden (HTTP 403)"),
            _shell_result(),
        ]

        with pytest.raises(LabelUnavailableError, match="may not edit"):
            await self.adapter.change_labels("42", add=["agent:ready"], remove=["agent:human-only"])

        assert mock_run.await_args_list[-1].args[-3] == "repos/user/repo/issues/42/labels/agent%3Aready"

    async def test_change_labels_deletes_only_what_the_issue_carries(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result(stdout='{"labels": [{"name": "agent:ready"}]}')

        await self.adapter.change_labels(
            "42", add=["agent:human-only"], remove=["agent:ready", "agent:interactive-recommended"]
        )

        deletes = [call.args for call in mock_run.await_args_list if call.args[-1] == "DELETE"]
        assert [args[-3] for args in deletes] == ["repos/user/repo/issues/42/labels/agent%3Aready"]

    async def test_change_labels_restores_a_removed_label_when_a_later_removal_fails(self, mock_run: AsyncMock) -> None:
        mock_run.side_effect = [
            _shell_result(stdout='{"labels": [{"name": "Agent:Ready"}, {"name": "agent:interactive-recommended"}]}'),
            _shell_result(),
            _shell_result(),
            _shell_result(returncode=1, stderr="gh: Forbidden (HTTP 403)"),
            _shell_result(),
            _shell_result(),
        ]

        with pytest.raises(LabelUnavailableError, match="may not edit"):
            await self.adapter.change_labels(
                "42", add=["agent:human-only"], remove=["agent:ready", "agent:interactive-recommended"]
            )

        restore, take_back = [call.args for call in mock_run.await_args_list[-2:]]
        assert restore[-2:] == ("--add-label", "Agent:Ready")
        assert take_back[-3] == "repos/user/repo/issues/42/labels/agent%3Ahuman-only"

    async def test_change_labels_creates_only_a_label_sova_owns(self, mock_run: AsyncMock) -> None:
        mock_run.side_effect = [_shell_result(returncode=1, stderr="'my own' not found")]
        with pytest.raises(LabelUnavailableError, match="user/repo has no label 'my own'"):
            await self.adapter.change_labels("42", add=["my own"])

        mock_run.reset_mock()
        missing = _shell_result(returncode=1, stderr="'agent:ready' not found")
        mock_run.side_effect = [missing, _shell_result(), _shell_result()]
        await self.adapter.change_labels("42", add=["agent:ready"])

        assert mock_run.await_args_list[1].args[1:4] == ("label", "create", "agent:ready")

    async def test_remove_label(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result()

        await self.adapter.remove_label("42", "agent:ready")

        call_args = mock_run.call_args[0]
        assert "--remove-label" in call_args
        assert "agent:ready" in call_args

    # edit_body

    async def test_edit_body(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result()

        await self.adapter.edit_body("42", "Updated body content")

        call_args = mock_run.call_args[0]
        assert "issue" in call_args
        assert "edit" in call_args
        assert "42" in call_args
        assert "--body" in call_args
        assert "Updated body content" in call_args

    async def test_edit_body_failure_raises(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result(returncode=1, stderr="Permission denied")

        with pytest.raises(RuntimeError, match="Failed to edit body"):
            await self.adapter.edit_body("42", "content")

    # transition_state error handling

    # post_comment

    async def test_post_comment(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result()

        await self.adapter.post_comment("42", "Assessment complete.")

        call_args = mock_run.call_args[0]
        assert "issue" in call_args
        assert "comment" in call_args
        assert "42" in call_args

    # post_pr_comment

    async def test_post_pr_comment_raises_when_gh_fails(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result(returncode=1, stderr="boom")

        with pytest.raises(RuntimeError, match="Failed to post PR comment"):
            await self.adapter.post_pr_comment(82, "Review findings here.")

    # post_pr_review

    async def test_post_pr_review_fails_immediately_without_comments(self, mock_run: AsyncMock) -> None:
        """When no inline comments, don't retry: fail immediately."""
        mock_run.return_value = _shell_result(returncode=1, stderr="Validation Failed")

        with pytest.raises(RuntimeError, match="Failed to post PR review"):
            await self.adapter.post_pr_review(82, "body", "COMMENT", [])

        assert mock_run.call_count == 1

    async def test_post_pr_review_retry_uses_fallback_body(self, mock_run: AsyncMock) -> None:
        """The body-only retry must post `fallback_body`, not the collapsed `body`, when given one."""
        comments = [{"path": "foo.py", "line": 999, "side": "RIGHT", "body": "Bad line ref"}]
        mock_run.side_effect = [
            _shell_result(returncode=1, stderr="Validation Failed: line 999 not in diff"),
            _shell_result(stdout='{"id": 456}'),
        ]

        await self.adapter.post_pr_review(
            82, "see inline comment above.", "COMMENT", comments, fallback_body="Full finding text: Issue"
        )

        assert mock_run.call_count == 2
        retry_stdin = mock_run.call_args_list[1][1].get("stdin", "")
        retry_payload = json.loads(retry_stdin)
        assert retry_payload["body"] == "Full finding text: Issue"
        assert retry_payload["comments"] == []

    async def test_post_pr_review_logs_zero_comments_after_fallback(self, mock_run: AsyncMock) -> None:
        """After a body-only retry succeeds, the completion log must report 0 comments, not the original count."""
        comments = [{"path": "foo.py", "line": 999, "side": "RIGHT", "body": "Bad line ref"}]
        mock_run.side_effect = [
            _shell_result(returncode=1, stderr="Validation Failed: line 999 not in diff"),
            _shell_result(stdout='{"id": 456}'),
        ]

        with patch("sova.adapters.github.log") as mock_log:
            await self.adapter.post_pr_review(82, "Summary", "COMMENT", comments)

        mock_log.info.assert_any_call(
            "post_pr_review",
            pr=82,
            review_event="COMMENT",
            body_len=len("Summary"),
            comment_count=0,
            repo="user/repo",
        )

    # get_state

    async def test_get_state_closed_is_done(self, mock_run: AsyncMock) -> None:
        issue_json = json.dumps({"state": "CLOSED", "labels": []})
        mock_run.return_value = _shell_result(stdout=issue_json)

        state = await self.adapter.get_state("42")
        assert state == TaskState.DONE

    # link_pr

    async def test_link_pr(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result()

        await self.adapter.link_pr("42", "https://github.com/user/repo/pull/99")

        call_args = mock_run.call_args[0]
        assert "comment" in call_args

    # create_issue

    async def test_create_issue_missing_label_match_is_exact_not_substring(self, mock_run: AsyncMock) -> None:
        """When one supplied label is a substring of another (e.g. 'high' and
        'priority: high'), the retry must create the label gh actually
        reported, not whichever one happens to match first in caller order.
        """
        view_json = json.dumps(
            {
                "number": 99,
                "title": "New issue",
                "body": "",
                "state": "OPEN",
                "labels": [{"name": "priority: high"}],
                "assignees": [],
                "milestone": None,
                "url": "https://github.com/user/repo/issues/99",
            }
        )
        mock_run.side_effect = [
            _shell_result(returncode=1, stderr="could not add label: 'priority: high' not found"),
            _shell_result(),  # label create succeeds
            _shell_result(stdout="https://github.com/user/repo/issues/99\n"),  # retried create succeeds
            _shell_result(stdout=view_json),
        ]

        task = await self.adapter.create_issue("New issue", "", ["high", "priority: high"])

        assert task.id == "99"
        label_create_args = mock_run.call_args_list[1][0]
        assert "priority: high" in label_create_args
        assert "high" not in label_create_args

    async def test_create_issue_label_auto_create_failure_surfaces_original_error(self, mock_run: AsyncMock) -> None:
        """A _create_label() failure during the retry (e.g. no write access)
        must not mask the original gh issue create error.
        """
        mock_run.side_effect = [
            _shell_result(returncode=1, stderr="could not add label: 'priority: blocker' not found"),
            _shell_result(returncode=1, stderr="Permission denied"),  # label create fails
        ]

        with pytest.raises(RuntimeError, match="Failed to create issue"):
            await self.adapter.create_issue("New issue", "", ["priority: blocker"])

    async def test_create_issue_default_priority_label_failure_does_not_lose_issue(self, mock_run: AsyncMock) -> None:
        """A persistent failure to apply the default priority label must not
        abort issue creation: the issue itself already exists on the tracker.
        """
        view_json = json.dumps(
            {
                "number": 99,
                "title": "New issue",
                "body": "",
                "state": "OPEN",
                "labels": [],
                "assignees": [],
                "milestone": None,
                "url": "https://github.com/user/repo/issues/99",
            }
        )
        mock_run.side_effect = [
            _shell_result(stdout="https://github.com/user/repo/issues/99\n"),
            _shell_result(returncode=1, stderr="Network timeout"),
            _shell_result(stdout=view_json),
        ]

        task = await self.adapter.create_issue("New issue", "", [])

        assert task.id == "99"

    async def test_create_issue_failure_raises(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result(returncode=1, stderr="Permission denied")

        with pytest.raises(RuntimeError, match="Failed to create issue"):
            await self.adapter.create_issue("Test", "body")

    def test_build_create_issue_args_uses_one_flag_per_label(self) -> None:
        """gh (cobra StringSlice) re-splits a comma-joined --label value on
        commas, so a label containing a comma (e.g. the planner's free-text
        component) must never be joined into one flag with the others.
        """
        args = self.adapter._build_create_issue_args("Title", "", ["area: dashboard, cli", "priority: high"])

        assert args.count("--label") == 2
        assert "area: dashboard, cli" in args
        assert "priority: high" in args

    async def test_create_issue_skips_retry_when_issue_already_created(self, mock_run: AsyncMock) -> None:
        """A failed create whose stdout already carries an issue URL means gh
        created the issue and only failed resolving a label afterward. Retrying
        would create a second, orphaned issue.
        """
        view_json = json.dumps(
            {
                "number": 99,
                "title": "New issue",
                "body": "",
                "state": "OPEN",
                "labels": [{"name": "priority: blocker"}],
                "assignees": [],
                "milestone": None,
                "url": "https://github.com/user/repo/issues/99",
            }
        )
        mock_run.side_effect = [
            _shell_result(
                returncode=1,
                stdout="https://github.com/user/repo/issues/99\n",
                stderr="could not add label: 'priority: blocker' not found",
            ),
            _shell_result(stdout=view_json),
        ]

        task = await self.adapter.create_issue("New issue", "", ["priority: blocker"])

        assert task.id == "99"
        assert mock_run.call_count == 2
        # Only one `gh issue create` call: no retry despite the label error.
        create_calls = [c for c in mock_run.call_args_list if "create" in c[0] and "issue" in c[0]]
        assert len(create_calls) == 1

    async def test_create_issue_default_applies_when_requested_priority_label_dropped(
        self, mock_run: AsyncMock
    ) -> None:
        """The default-priority check must read the labels the issue actually
        ended up with, not the originally requested ones: a priority-prefixed
        label that gets dropped as unknown (e.g. an unrecognized value) must
        not be mistaken for an existing priority.
        """
        view_json = json.dumps(
            {
                "number": 99,
                "title": "New issue",
                "body": "",
                "state": "OPEN",
                "labels": [],
                "assignees": [],
                "milestone": None,
                "url": "https://github.com/user/repo/issues/99",
            }
        )
        mock_run.side_effect = [
            _shell_result(returncode=1, stderr="could not add label: 'priority: urgent' not found"),
            _shell_result(stdout="https://github.com/user/repo/issues/99\n"),  # retried create, label dropped
            _shell_result(),  # default priority label add-label
            _shell_result(stdout=view_json),
        ]

        task = await self.adapter.create_issue("New issue", "", ["priority: urgent"])

        assert task.id == "99"
        assert task.metadata["dropped_labels"] == ["priority: urgent"]
        add_label_args = mock_run.call_args_list[2][0]
        assert "--add-label" in add_label_args
        assert "priority: undefined" in add_label_args

    # get_available_transitions

    async def test_get_available_transitions_returns_empty(self, mock_run: AsyncMock) -> None:
        result = await self.adapter.get_available_transitions("42")
        assert result == []
        mock_run.assert_not_called()

    # list_milestones

    async def test_list_milestones_empty_on_failure(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result(returncode=1, stderr="Not found")

        milestones = await self.adapter.list_milestones()
        assert milestones == []

    async def test_list_milestones_empty_on_bad_json(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result(stdout="not json")

        milestones = await self.adapter.list_milestones()
        assert milestones == []

    async def test_list_milestones_all_fetches_open_and_closed(self, mock_run: AsyncMock) -> None:
        open_json = json.dumps([{"title": "Phase 1", "state": "open", "description": ""}])
        closed_json = json.dumps([{"title": "Phase 0", "state": "closed", "description": ""}])
        mock_run.side_effect = [
            _shell_result(stdout=open_json),
            _shell_result(stdout=closed_json),
        ]

        milestones = await self.adapter.list_milestones(state="all")

        assert len(milestones) == 2
        assert milestones[0].title == "Phase 1"
        assert milestones[1].title == "Phase 0"
        assert mock_run.call_count == 2
        # First call should request state=open, second state=closed
        first_args = mock_run.call_args_list[0][0]
        second_args = mock_run.call_args_list[1][0]
        assert "state=open" in " ".join(str(a) for a in first_args)
        assert "state=closed" in " ".join(str(a) for a in second_args)

    # create_milestone

    async def test_create_milestone(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result(
            stdout=json.dumps({"title": "Phase 1: Now", "state": "open", "description": "Current", "number": 1})
        )

        from sova.adapters.base import Milestone

        milestone = await self.adapter.create_milestone("Phase 1: Now", "Current")

        assert milestone == Milestone(title="Phase 1: Now", state="open", description="Current")
        call_args = mock_run.call_args[0]
        assert "repos/user/repo/milestones" in call_args
        assert "--method" in call_args
        assert "POST" in call_args

    async def test_create_milestone_failure_raises(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result(returncode=1, stderr="Validation Failed")

        with pytest.raises(RuntimeError, match="Failed to create milestone"):
            await self.adapter.create_milestone("Bad")

    # set_milestone

    async def test_set_milestone_failure_raises(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result(returncode=1, stderr="not found")

        with pytest.raises(RuntimeError, match="Failed to set milestone"):
            await self.adapter.set_milestone("42", "Nonexistent")

    # set_priority

    @staticmethod
    def _labels_json(*names: str) -> str:
        return json.dumps({"labels": [{"name": n} for n in names]})

    async def test_set_priority_same_level_again_is_a_noop(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result(stdout=self._labels_json("bug", "priority: high"))

        await self.adapter.set_priority("42", Priority.HIGH)

        assert mock_run.await_count == 1  # the read only

    async def test_set_priority_read_failure_raises(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result(returncode=1, stderr="boom")

        with pytest.raises(RuntimeError, match="Failed to read labels"):
            await self.adapter.set_priority("42", Priority.HIGH)

    async def test_set_priority_unparsable_labels_raise(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result(stdout="not json")

        with pytest.raises(RuntimeError, match="Failed to parse labels"):
            await self.adapter.set_priority("42", Priority.HIGH)

    async def test_set_priority_add_failure_raises_before_any_delete(self, mock_run: AsyncMock) -> None:
        mock_run.side_effect = [
            _shell_result(stdout=self._labels_json("priority: low")),
            _shell_result(returncode=1, stderr="boom"),
        ]

        with pytest.raises(RuntimeError, match="Failed to add label"):
            await self.adapter.set_priority("42", Priority.HIGH)

        assert mock_run.await_count == 2

    async def test_set_priority_label_already_gone_counts_as_removed(self, mock_run: AsyncMock) -> None:
        mock_run.side_effect = [
            _shell_result(stdout=self._labels_json("priority: high", "priority: low")),
            _shell_result(returncode=1, stderr="gh: Label does not exist (HTTP 404)"),
        ]

        await self.adapter.set_priority("42", Priority.HIGH)

        assert mock_run.await_count == 2

    # get_pr_reviews

    async def test_get_pr_reviews_parses_reviews(self, mock_run: AsyncMock) -> None:
        reviews_json = json.dumps(
            [
                {
                    "id": 1,
                    "user": {"login": "alice", "type": "User"},
                    "state": "APPROVED",
                    "body": "LGTM",
                    "submitted_at": "2026-01-01T10:00:00Z",
                },
                {
                    "id": 2,
                    "user": {"login": "coderabbit[bot]", "type": "Bot"},
                    "state": "CHANGES_REQUESTED",
                    "body": "Found issues",
                    "submitted_at": "2026-01-01T11:00:00Z",
                },
            ]
        )
        mock_run.return_value = _shell_result(stdout=reviews_json)

        from sova.adapters.base import PRReview

        reviews = await self.adapter.get_pr_reviews(99)

        assert len(reviews) == 2
        assert reviews[0] == PRReview(
            reviewer="alice",
            state="APPROVED",
            body="LGTM",
            submitted_at="2026-01-01T10:00:00Z",
            is_bot=False,
        )
        assert reviews[1].reviewer == "coderabbit[bot]"
        assert reviews[1].is_bot is True
        assert reviews[1].state == "CHANGES_REQUESTED"

    async def test_get_pr_reviews_empty_on_failure(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result(stderr="API error", returncode=1)

        reviews = await self.adapter.get_pr_reviews(99)
        assert reviews == []

    async def test_get_pr_reviews_empty_on_bad_json(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result(stdout="not json")

        reviews = await self.adapter.get_pr_reviews(99)
        assert reviews == []

    async def test_get_pr_reviews_non_list_response(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result(stdout='{"error": "not a list"}')

        reviews = await self.adapter.get_pr_reviews(99)
        assert reviews == []

    async def test_get_pr_reviews_skips_non_dict_items(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result(
            stdout=json.dumps(
                [
                    "not-a-dict",
                    {
                        "user": {"login": "alice", "type": "User"},
                        "state": "APPROVED",
                        "body": "ok",
                        "submitted_at": "2026-01-01T10:00:00Z",
                    },
                ]
            )
        )

        reviews = await self.adapter.get_pr_reviews(99)
        assert len(reviews) == 1
        assert reviews[0].reviewer == "alice"

    async def test_get_pr_reviews_skips_malformed_entries(self, mock_run: AsyncMock) -> None:
        ts = "2026-01-01T10:00:00Z"
        mock_run.return_value = _shell_result(
            stdout=json.dumps(
                [
                    {"user": {"login": "", "type": "User"}, "state": "APPROVED", "submitted_at": ts},
                    {"user": {"login": "bob", "type": "User"}, "state": "", "submitted_at": ts},
                    {"user": {"login": "carol", "type": "User"}, "state": "APPROVED", "submitted_at": ""},
                ]
            )
        )

        reviews = await self.adapter.get_pr_reviews(99)
        assert reviews == []

    # get_comments

    async def test_get_comments_success(self, mock_run: AsyncMock) -> None:
        comments_json = json.dumps(
            {
                "comments": [
                    {"body": "First comment"},
                    {"body": "## Research\n\nFindings here"},
                    {"body": ""},
                ]
            }
        )
        mock_run.return_value = _shell_result(stdout=comments_json)

        comments = await self.adapter.get_comments("42")

        assert len(comments) == 2
        assert comments[0] == "## Research\n\nFindings here"
        assert comments[1] == "First comment"

    async def test_get_comments_empty(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result(stdout=json.dumps({"comments": []}))

        comments = await self.adapter.get_comments("42")
        assert comments == []

    async def test_get_comments_failure_returns_empty(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result(returncode=1, stderr="API error")

        comments = await self.adapter.get_comments("42")
        assert comments == []

    async def test_get_comments_bad_json_returns_empty(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result(stdout="not json")

        comments = await self.adapter.get_comments("42")
        assert comments == []


# ---------------------------------------------------------------------------
# GitHub auth threading
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Adapter factory
# ---------------------------------------------------------------------------


class TestAdapterFactory:
    def test_create_github_adapter(self) -> None:
        config = ProjectConfig(github_repo="user/repo")
        adapter = create_adapter(config)
        assert isinstance(adapter, GitHubAdapter)
        assert adapter.project_number == 0

    def test_create_jira_adapter(self) -> None:
        config = ProjectConfig(
            task_source=TaskSourceConfig(
                type="jira",
                jira_base_url="https://test.atlassian.net",
                jira_email="test@example.com",
                jira_api_token="token",
                jira_project_key="TEST",
            ),
        )
        adapter = create_adapter(config)
        assert isinstance(adapter, JiraAdapter)
        assert adapter.project_key == "TEST"

    @pytest.mark.parametrize(
        ("github_repo", "has_forge"),
        [
            ("acme-org/service-api", True),
            ("https://gitlab.example.com/service/deploy-config", False),
            ("", False),
            ("owner/repo\n", False),  # a trailing newline once passed the $-anchored match
            ("owner/r\u00e9po", False),  # \w is ASCII only: gh rejects a non-ASCII name anyway
        ],
    )
    def test_create_jira_adapter_builds_github_pr_forge(self, github_repo: str, has_forge: bool) -> None:
        # Jira tracks the issue, GitHub holds the PR: the reviewer's review must reach the PR's repository.
        from sova.adapters import create_adapter

        config = ProjectConfig(
            github_repo=github_repo,
            github_user="someone",
            task_source=TaskSourceConfig(
                type="jira",
                jira_base_url="https://test.atlassian.net",
                jira_email="test@example.com",
                jira_api_token="token",
                jira_project_key="TEST",
            ),
        )
        forge = create_adapter(config)._pr_forge
        if has_forge:
            assert isinstance(forge, GitHubAdapter)
            assert (forge.repo, forge.github_user) == (github_repo, "someone")
            # Built on the GitHub project's construction path, so the settings the two pass cannot drift.
            sentinel = object()
            with patch("sova.adapters._github_adapter", return_value=sentinel) as build:
                assert create_adapter(config)._pr_forge is sentinel
            build.assert_called_once_with(config)
        else:
            assert forge is None

    def test_create_jira_adapter_missing_config_raises(self) -> None:
        config = ProjectConfig(task_source=TaskSourceConfig(type="jira"))
        with pytest.raises(ValueError, match="jira_base_url"):
            create_adapter(config)

    def test_create_jira_adapter_missing_email_raises(self) -> None:
        config = ProjectConfig(
            task_source=TaskSourceConfig(
                type="jira",
                jira_base_url="https://test.atlassian.net",
            ),
        )
        with pytest.raises(ValueError, match="jira_email"):
            create_adapter(config)

    def test_create_jira_adapter_missing_api_token_raises(self) -> None:
        config = ProjectConfig(
            task_source=TaskSourceConfig(
                type="jira",
                jira_base_url="https://test.atlassian.net",
                jira_email="test@example.com",
            ),
        )
        with pytest.raises(ValueError, match="jira_api_token"):
            create_adapter(config)

    def test_create_jira_adapter_missing_project_key_raises(self) -> None:
        config = ProjectConfig(
            task_source=TaskSourceConfig(
                type="jira",
                jira_base_url="https://test.atlassian.net",
                jira_email="test@example.com",
                jira_api_token="token",
            ),
        )
        with pytest.raises(ValueError, match="jira_project_key"):
            create_adapter(config)


# ---------------------------------------------------------------------------
# Project board integration
# ---------------------------------------------------------------------------


class TestProjectBoard:
    def setup_method(self) -> None:
        self.adapter = GitHubAdapter(repo="user/repo", project_number=1)

    @pytest.fixture
    def mock_run(self):
        with (
            patch("sova.adapters.github.run", new_callable=AsyncMock) as mock,
            patch("sova.adapters.github.resolve_gh_env", new_callable=AsyncMock, return_value=None),
        ):
            yield mock

    def test_resolve_board_option_returns_none_for_no_match(self) -> None:
        meta = _ProjectBoardMeta(
            project_id="PVT_123",
            status_field_id="PVTSSF_456",
            options={"custom column": "opt1"},
        )
        result = GitHubAdapter._resolve_board_option(TaskState.IN_PROGRESS, meta)
        assert result is None

    async def test_move_on_board_calls_graphql_mutation(self, mock_run: AsyncMock) -> None:
        self.adapter._board_meta = _ProjectBoardMeta(
            project_id="PVT_123",
            status_field_id="PVTSSF_456",
            options={"in progress": "opt_ip"},
        )
        item_response = json.dumps(
            {
                "data": {
                    "repository": {
                        "issue": {"projectItems": {"nodes": [{"id": "PVTI_789", "project": {"id": "PVT_123"}}]}}
                    }
                }
            }
        )
        mock_run.side_effect = [
            _shell_result(stdout=item_response),
            _shell_result(),
        ]

        await self.adapter._move_on_board("42", TaskState.IN_PROGRESS)

        assert mock_run.call_count == 2
        mutation_call_args = mock_run.call_args[0]
        assert "api" in mutation_call_args
        assert "graphql" in mutation_call_args

    async def test_get_board_meta_parses_response(self, mock_run: AsyncMock) -> None:
        response = json.dumps(
            {
                "data": {
                    "user": {
                        "projectV2": {
                            "id": "PVT_abc",
                            "field": {
                                "id": "PVTSSF_def",
                                "options": [
                                    {"id": "opt1", "name": "Todo"},
                                    {"id": "opt2", "name": "In Progress"},
                                    {"id": "opt3", "name": "Done"},
                                ],
                            },
                        }
                    }
                }
            }
        )
        mock_run.return_value = _shell_result(stdout=response)

        meta = await self.adapter._get_board_meta()

        assert meta is not None
        assert meta.project_id == "PVT_abc"
        assert meta.status_field_id == "PVTSSF_def"
        assert meta.options == {"todo": "opt1", "in progress": "opt2", "done": "opt3"}

    async def test_transition_state_calls_move_on_board(self, mock_run: AsyncMock) -> None:
        mock_run.side_effect = [
            _shell_result(stdout='{"labels": []}'),
            _shell_result(),
        ]

        with patch.object(self.adapter, "_move_on_board", new_callable=AsyncMock) as mock_move:
            await self.adapter.transition_state("42", TaskState.IN_PROGRESS)
            mock_move.assert_called_once_with("42", TaskState.IN_PROGRESS)

    async def test_transition_state_done_calls_move_on_board(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result()

        with patch.object(self.adapter, "_move_on_board", new_callable=AsyncMock) as mock_move:
            await self.adapter.transition_state("42", TaskState.DONE)
            mock_move.assert_called_once_with("42", TaskState.DONE)


# ---------------------------------------------------------------------------
# Native relationships (blocked_by, sub-issues)
# ---------------------------------------------------------------------------


def _relation(number: int, state: str = "OPEN", repo: str = "user/repo") -> dict:
    return {"number": number, "state": state, "repository": {"nameWithOwner": repo}}


def _connection(*nodes: dict, more: bool = False) -> dict:
    return {"pageInfo": {"hasNextPage": more}, "nodes": list(nodes)}


def _labels(*names: str, more: bool = False) -> dict:
    return {"pageInfo": {"hasNextPage": more}, "nodes": [{"name": name} for name in names]}


def _issue_node(blocked_by: dict | None = None, sub_issues: dict | None = None, labels: dict | None = None) -> dict:
    return {
        "labels": labels or _labels(),
        "blockedBy": blocked_by or _connection(),
        "subIssues": sub_issues or _connection(),
    }


def _graphql(repository: dict | None, errors: list[dict] | None = None, returncode: int = 0):
    body: dict = {"data": {"repository": repository}}
    if errors:
        body["errors"] = errors
    return _shell_result(stdout=json.dumps(body), returncode=returncode)


class TestNativeRelationships:
    def setup_method(self) -> None:
        self.adapter = GitHubAdapter(repo="user/repo")

    @pytest.fixture
    def mock_run(self):
        with (
            patch("sova.adapters.github.run", new_callable=AsyncMock) as mock,
            patch("sova.adapters.github.resolve_gh_env", new_callable=AsyncMock, return_value=None),
            patch.dict(github_quota._trackers, {}, clear=True),
            # A rate-limit hit emits a feed event, whose DB write would outlive the test.
            patch.object(github_quota.GitHubQuotaTracker, "_emit_hit_event"),
        ):
            yield mock

    async def test_open_blocked_by_and_open_sub_issues_are_blockers(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _graphql(
            {
                "i10": _issue_node(
                    blocked_by=_connection(_relation(5), _relation(6, state="CLOSED"), _relation(10)),
                    sub_issues=_connection(_relation(11), _relation(12, state="CLOSED")),
                ),
                "i20": _issue_node(),
            }
        )

        result = await self.adapter.get_native_relationships([20, 10])

        assert result.blockers == {10: frozenset({5, 11}), 20: frozenset()}
        assert result.unverified == frozenset()
        query = next(a for a in mock_run.await_args.args if a.startswith("query="))
        assert "i10: issue(number: 10)" in query
        assert "i20: issue(number: 20)" in query

    async def test_an_epic_parent_keeps_its_blockers_but_not_its_sub_issues(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _graphql(
            {
                "i10": _issue_node(
                    blocked_by=_connection(_relation(5)),
                    sub_issues=_connection(_relation(11)),
                    labels=_labels("area: agent", " Type: Epic"),
                ),
                "i20": _issue_node(sub_issues=_connection(_relation(21)), labels=_labels("type: task")),
            }
        )

        result = await self.adapter.get_native_relationships([10, 20])

        assert result.blockers == {10: frozenset({5}), 20: frozenset({21})}
        query = next(a for a in mock_run.await_args.args if a.startswith("query="))
        assert "labels(first: 100)" in query

    async def test_a_cross_repository_blocker_sharing_the_issue_number_is_not_a_self_reference(
        self, mock_run: AsyncMock
    ) -> None:
        mock_run.return_value = _graphql(
            {"i10": _issue_node(blocked_by=_connection(_relation(10, repo="other/repo"), _relation(10)))}
        )

        result = await self.adapter.get_native_relationships([10])

        assert result.blockers == {10: frozenset()}
        assert result.external == {10: frozenset({"other/repo#10"})}
        assert result.unverified == frozenset()

    async def test_a_chunk_that_raises_leaves_only_its_issues_unverified(self, mock_run: AsyncMock) -> None:
        ids = list(range(1, _NATIVE_RELATIONSHIP_CHUNK + 2))
        mock_run.side_effect = [_graphql({f"i{i}": _issue_node() for i in ids}), RuntimeError("boom")]

        result = await self.adapter.get_native_relationships(ids)

        assert set(result.blockers) == set(ids[:_NATIVE_RELATIONSHIP_CHUNK])
        assert result.unverified == frozenset(ids[_NATIVE_RELATIONSHIP_CHUNK:])

    @pytest.mark.parametrize(
        "answer",
        [
            pytest.param(_shell_result(stderr="HTTP 502", returncode=1), id="failed"),
            pytest.param(_shell_result(stdout="not json"), id="bad-json"),
            pytest.param(_shell_result(stdout=None, stderr=None, returncode=1), id="no-output"),  # type: ignore[arg-type]
            pytest.param(_graphql({"i10": _issue_node(labels=_labels("a", more=True))}), id="labels-truncated"),
            pytest.param(_graphql({"i10": {**_issue_node(), "labels": None}}), id="no-labels"),
            pytest.param(_graphql(None, errors=[{"message": "Field 'blockedBy' doesn't exist"}]), id="no-data"),
            pytest.param(
                _graphql({"i10": _issue_node()}, errors=[{"message": "something", "path": None}]),
                id="unattributed-error",
            ),
            pytest.param(
                _shell_result(
                    stdout=json.dumps(
                        {"data": {"repository": {"i10": _issue_node()}}, "errors": {"message": "something"}}
                    )
                ),
                id="non-list-errors",
            ),
            pytest.param(
                _graphql({"i10": _issue_node(sub_issues=_connection(_relation(5), more=True))}), id="truncated"
            ),
            pytest.param(_graphql({"i10": {"blockedBy": _connection()}}), id="missing-relationship"),
            pytest.param(_graphql({"i10": _issue_node(blocked_by=_connection({"state": "OPEN"}))}), id="no-number"),
            pytest.param(
                _graphql({"i10": _issue_node(blocked_by=_connection({"number": 5, "state": "OPEN"}))}),
                id="no-repository",
            ),
        ],
    )
    async def test_an_unreadable_answer_leaves_the_issue_unverified(self, mock_run: AsyncMock, answer) -> None:
        mock_run.return_value = answer

        result = await self.adapter.get_native_relationships([10])

        assert result.blockers == {}
        assert result.unverified == frozenset({10})

    async def test_a_partial_answer_keeps_the_good_aliases(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _graphql(
            {"i10": _issue_node(blocked_by=_connection(_relation(5))), "i20": None},
            errors=[{"type": "NOT_FOUND", "path": ["repository", "i20"], "message": "Could not resolve"}],
            returncode=1,
        )

        result = await self.adapter.get_native_relationships([10, 20])

        assert result.blockers == {10: frozenset({5})}
        assert result.unverified == frozenset({20})

    async def test_a_rate_limited_answer_is_tracked_and_leaves_the_chunk_unverified(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result(stderr="API rate limit exceeded", returncode=1)

        result = await self.adapter.get_native_relationships([10, 20])

        assert result.blockers == {}
        assert result.unverified == frozenset({10, 20})
        assert get_github_quota_tracker().should_skip()

    async def test_a_cooldown_skips_the_read(self, mock_run: AsyncMock) -> None:
        result = await self.adapter.get_native_relationships([10, 20], should_skip=lambda: True)

        mock_run.assert_not_called()
        assert result.blockers == {}
        assert result.unverified == frozenset({10, 20})


# ---------------------------------------------------------------------------
# Issue origin: who opened an issue, for the watch loop's automatic pickup (#1673)
# ---------------------------------------------------------------------------


def _repository_answer(data: dict) -> str:
    return json.dumps({"data": {"repository": data}})


def _labeled_by(*events: tuple[str, str]) -> str:
    nodes = [{"label": {"name": label}, "actor": {"login": login}} for label, login in events]
    timeline = {"pageInfo": {"hasPreviousPage": False}, "nodes": nodes}
    return _repository_answer({"issue": {"timelineItems": timeline}})


def _permission(role_name: str) -> str:
    return json.dumps({"permission": "read", "role_name": role_name})


def _origin_task(association: str, labels: list[str] | None = None, author: str = "stranger") -> Task:
    return Task(id="42", title="t", labels=labels or [], author=author, author_association=association)


_HUMAN, _SPEC, _REVIEW = "agent:human-only", "agent:needs-spec", "agent:in-review"


def _label_history(*events: tuple[int, str, str], previous: str = "") -> str:
    """A label history page of (second, "+" or "-", label) events; *previous* is the cursor of an older page."""
    start = datetime(2026, 12, 30, 20, 0, tzinfo=timezone.utc)
    nodes = [
        {
            "__typename": "LabeledEvent" if change == "+" else "UnlabeledEvent",
            "createdAt": (start + timedelta(seconds=second)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "label": {"name": label},
        }
        for second, change, label in events
    ]
    page_info = {"hasPreviousPage": bool(previous), "startCursor": previous}
    return _repository_answer({"issue": {"timelineItems": {"pageInfo": page_info, "nodes": nodes}}})


class TestStatesTakenByReview:
    """Which person's call (human-only, needs-spec) an issue's move to in review took from it (#1863)."""

    @pytest.fixture
    def mock_run(self) -> Iterator[AsyncMock]:
        with (
            patch("sova.adapters.github.run", new_callable=AsyncMock) as mock,
            patch("sova.adapters.github.resolve_gh_env", new_callable=AsyncMock, return_value=None),
        ):
            yield mock

    @staticmethod
    async def _taken() -> tuple[TaskState, ...] | None:
        history = await GitHubAdapter(repo="user/repo").states_taken_by_review("42")
        return None if history is None else history.owed

    @pytest.mark.parametrize(
        ("events", "expected"),
        [
            pytest.param([(0, "+", _HUMAN), (900, "-", _HUMAN), (900, "+", _REVIEW)], ["human_only"], id="one-write"),
            pytest.param([(900, "-", _SPEC), (901, "+", _REVIEW)], ["needs_spec"], id="one-write-over-two-seconds"),
            pytest.param([(900, "+", _REVIEW), (900, "-", _HUMAN)], ["human_only"], id="listed-the-other-way-round"),
            pytest.param(
                [(900, "-", _SPEC), (900, "-", _HUMAN), (900, "+", _REVIEW)], ["human_only", "needs_spec"], id="both"
            ),
            pytest.param(
                [
                    (900, "-", _HUMAN),
                    (900, "+", _REVIEW),
                    (950, "-", _REVIEW),
                    (950, "+", "agent:in-progress"),
                    (1900, "-", "agent:in-progress"),
                    (1900, "+", _REVIEW),
                ],
                ["human_only"],
                id="an-address-run-in-between",
            ),
            pytest.param([(900, "+", _REVIEW), (950, "+", _SPEC)], ["needs_spec"], id="set-during-the-review"),
            pytest.param([(900, "-", _SPEC), (900, "+", _SPEC)], ["needs_spec"], id="put-back-in-the-same-second"),
            pytest.param([(900, "+", _SPEC), (900, "-", _SPEC)], [], id="taken-back-in-the-same-second"),
            pytest.param([(0, "+", "bug"), (900, "+", _REVIEW)], [], id="never-a-persons-call"),
            pytest.param([], [], id="no-label-events"),
            pytest.param([(900, "-", _HUMAN), (960, "+", _REVIEW)], [], id="removed-by-hand-before-the-pr"),
            pytest.param(
                [(900, "-", _HUMAN), (900, "+", "agent:in-progress"), (1900, "+", _REVIEW)], [], id="launched-anyway"
            ),
            pytest.param(
                [(900, "-", _HUMAN), (900, "+", _REVIEW), (950, "+", "agent:triaged"), (1900, "+", _REVIEW)],
                [],
                id="handed-to-sova-after-that-review",
            ),
            pytest.param(
                [(900, "-", _HUMAN), (900, "+", _REVIEW), (950, "+", "agent:researched"), (1900, "+", _REVIEW)],
                [],
                id="researched-after-that-review",
            ),
            pytest.param(
                [(900, "-", _HUMAN), (900, "+", "agent:in-progress"), (904, "+", _REVIEW)],
                [],
                id="launched-anyway-then-quickly-in-review",
            ),
            pytest.param(
                [(900, "-", _HUMAN), (900, "+", _REVIEW), (1900, "+", _HUMAN), (2000, "-", _HUMAN)],
                [],
                id="put-back-then-removed-by-hand",
            ),
            pytest.param(
                [(900, "-", _HUMAN), (900, "-", _SPEC), (900, "+", _REVIEW), (950, "+", "agent:ready")],
                ["needs_spec"],
                id="a-person-then-chose-ready",
            ),
            pytest.param(
                [(900, "-", _HUMAN), (900, "+", _REVIEW), (950, "+", "agent:ready"), (960, "-", "agent:ready")],
                ["human_only"],
                id="chose-ready-and-took-it-back",
            ),
            pytest.param(
                [(0, "+", "agent:interactive-recommended"), (900, "-", _HUMAN), (900, "+", _REVIEW)],
                ["human_only"],
                id="carried-another-choice-all-along",
            ),
        ],
    )
    async def test_the_label_history_decides(
        self, mock_run: AsyncMock, events: list[tuple[int, str, str]], expected: list[str]
    ) -> None:
        mock_run.return_value = _shell_result(stdout=_label_history(*events))

        assert await self._taken() == tuple(TaskState(state) for state in expected)

    async def test_it_says_which_persons_call_labels_the_issue_still_carries(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result(
            stdout=_label_history((900, "-", _HUMAN), (900, "+", _REVIEW), (950, "+", _SPEC))
        )

        history = await GitHubAdapter(repo="user/repo").states_taken_by_review("42")

        assert history is not None
        assert history.carried == frozenset({_SPEC})

    async def test_an_older_page_of_events_counts(self, mock_run: AsyncMock) -> None:
        """The two events of one write can land on either side of a page break."""
        mock_run.side_effect = [
            _shell_result(stdout=_label_history((900, "+", _REVIEW), (950, "+", "bug"), previous="CUR1")),
            _shell_result(stdout=_label_history((0, "+", _HUMAN), (900, "-", _HUMAN))),
        ]

        assert await self._taken() == (TaskState.HUMAN_ONLY,)
        assert "before=CUR1" in mock_run.call_args_list[1][0]

    @pytest.mark.parametrize(
        "answer",
        [
            pytest.param(_shell_result(returncode=1, stderr="boom"), id="gh-failed"),
            pytest.param(_shell_result(stdout=_repository_answer({"issue": None})), id="no-issue"),
            pytest.param(
                _shell_result(stdout=_label_history((900, "-", _HUMAN)).replace("2026-12-30T", "?")), id="no-date"
            ),
            pytest.param(_shell_result(stdout=_label_history((900, "+", "bug"), previous="CUR")), id="endless-history"),
            pytest.param(
                _shell_result(stdout=_repository_answer({"issue": {"timelineItems": {"nodes": []}}})), id="no-page-info"
            ),
            pytest.param(
                _shell_result(
                    stdout=_repository_answer(
                        {"issue": {"timelineItems": {"pageInfo": {"hasPreviousPage": True}, "nodes": []}}}
                    )
                ),
                id="older-page-without-a-cursor",
            ),
        ],
    )
    async def test_a_history_it_cannot_read_is_unknown_not_empty(
        self, mock_run: AsyncMock, answer: ShellResult
    ) -> None:
        mock_run.return_value = answer

        assert await self._taken() is None


class TestGitHubIssueOrigin:
    def setup_method(self) -> None:
        self.adapter = GitHubAdapter(repo="user/repo", github_user="operator")

    @pytest.fixture
    def mock_run(self):
        with (
            patch("sova.adapters.github.run", new_callable=AsyncMock) as mock,
            patch("sova.adapters.github.resolve_gh_env", new_callable=AsyncMock, return_value=None),
        ):
            yield mock

    def test_parse_issue_without_an_author_leaves_it_empty(self) -> None:
        task = _parse_issue({"number": 1, "title": "t", "state": "OPEN", "author": None})

        assert task.author == ""

    async def test_list_tasks_without_origin_makes_one_call(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result(stdout=_gh_issues_json())

        tasks = await self.adapter.list_tasks()

        assert mock_run.call_count == 1
        assert [t.author_association for t in tasks] == ["", ""]

    async def test_list_tasks_with_origin_fills_the_author_association(self, mock_run: AsyncMock) -> None:
        associations = _repository_answer({"i42": {"authorAssociation": "OWNER"}, "i15": {"authorAssociation": "NONE"}})
        mock_run.side_effect = [_shell_result(stdout=_gh_issues_json()), _shell_result(stdout=associations)]

        tasks = await self.adapter.list_tasks(TaskFilters(with_origin=True))

        assert {t.id: t.author_association for t in tasks} == {"42": "OWNER", "15": "NONE"}
        query = next(a for a in mock_run.call_args[0] if a.startswith("query="))
        assert "i42: issue(number: 42)" in query
        assert "authorAssociation" in query

    async def test_an_unreadable_origin_leaves_the_association_unknown(self, mock_run: AsyncMock) -> None:
        mock_run.side_effect = [_shell_result(stdout=_gh_issues_json()), _shell_result(returncode=1, stderr="boom")]

        with capture_logs() as logs:
            tasks = await self.adapter.list_tasks(TaskFilters(with_origin=True))

        assert [t.author_association for t in tasks] == ["", ""]
        assert any(e["event"] == "author_association.failed" for e in logs)

    @pytest.mark.parametrize("association", ["OWNER", "MEMBER", "COLLABORATOR"])
    async def test_a_trusted_association_is_trusted_without_a_call(self, mock_run: AsyncMock, association: str) -> None:
        check = await self.adapter.check_origin(_origin_task(association), accept_label="sova:accepted")

        assert check.trusted is True
        mock_run.assert_not_called()

    async def test_the_operators_own_issue_is_trusted(self, mock_run: AsyncMock) -> None:
        check = await self.adapter.check_origin(_origin_task("NONE", author="Operator"), accept_label="")

        assert check.trusted is True

    async def test_an_unknown_association_is_untrusted(self, mock_run: AsyncMock) -> None:
        check = await self.adapter.check_origin(_origin_task(""), accept_label="sova:accepted")

        assert check.trusted is False
        assert "unknown" in check.reason

    async def test_the_acceptance_event_is_found_on_an_earlier_page_of_label_events(self, mock_run: AsyncMock) -> None:
        def page(nodes: str, has_previous: bool, cursor: str) -> str:
            data = json.loads(nodes)
            data["data"]["repository"]["issue"]["timelineItems"]["pageInfo"] = {
                "hasPreviousPage": has_previous,
                "startCursor": cursor,
            }
            return json.dumps(data)

        mock_run.side_effect = [
            _shell_result(stdout=page(_labeled_by(("bug", "x")), True, "CUR1")),
            _shell_result(stdout=page(_labeled_by(("sova:accepted", "operator")), False, "")),
        ]

        check = await self.adapter.check_origin(
            _origin_task("NONE", labels=["sova:accepted"]), accept_label="sova:accepted"
        )

        assert check.trusted is True
        assert mock_run.call_count == 2
        assert "before=CUR1" in mock_run.call_args_list[1][0]

    async def test_the_label_applied_by_its_author_does_not_accept_it(self, mock_run: AsyncMock) -> None:
        """An issue template applies its labels in the author's name, so the label alone proves nothing."""
        mock_run.side_effect = [
            _shell_result(stdout=_labeled_by(("sova:accepted", "stranger"))),
            _shell_result(stdout=_permission("read")),
        ]

        check = await self.adapter.check_origin(
            _origin_task("NONE", labels=["sova:accepted"]), accept_label="sova:accepted"
        )

        assert check.trusted is False

    @pytest.mark.parametrize(
        "responses",
        [
            [_shell_result(returncode=1, stderr="boom")],
            [_shell_result(stdout=_labeled_by(("bug", "maint")))],
            [_shell_result(stdout=_labeled_by(("sova:accepted", "maint"))), _shell_result(returncode=1)],
        ],
        ids=["timeline_unreadable", "no_labeled_event", "permission_unreadable"],
    )
    async def test_an_unverifiable_label_does_not_accept(self, mock_run: AsyncMock, responses: list) -> None:
        mock_run.side_effect = responses

        check = await self.adapter.check_origin(
            _origin_task("NONE", labels=["sova:accepted"]), accept_label="sova:accepted"
        )

        assert check.trusted is False

    async def test_the_accept_label_matches_without_case_sensitivity(self, mock_run: AsyncMock) -> None:
        mock_run.side_effect = [
            _shell_result(stdout=_labeled_by(("SOVA:Accepted", "maint"))),
            _shell_result(stdout=_permission("triage")),
        ]

        check = await self.adapter.check_origin(
            _origin_task("NONE", labels=["SOVA:Accepted"]), accept_label="sova:accepted"
        )

        assert check.trusted is True


class TestTrackerOriginDefaults:
    async def test_a_tracker_without_an_origin_read_is_untrusted(self) -> None:
        check = await TaskAdapter.check_origin(AsyncMock(), Task(id="1", title="t"), accept_label="x")

        assert check.trusted is False

    async def test_jira_is_trusted(self) -> None:
        adapter = JiraAdapter(base_url="https://t.atlassian.net", email="e@x", api_token="t", project_key="TEST")

        check = await adapter.check_origin(Task(id="TEST-1", title="t"), accept_label="sova:accepted")

        assert check.trusted is True
