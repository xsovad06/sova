"""Tests for SOVA task adapters."""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, patch
from urllib.parse import unquote

import pytest
from structlog.testing import capture_logs

from sova.adapters.base import (
    AssigneeUnavailableError,
    LabelUnavailableError,
    Milestone,
    Task,
    TaskAdapter,
    TaskFilters,
    TaskState,
)
from sova.adapters.github import _STATE_LABELS, _STATE_TO_BOARD_NAMES, GitHubAdapter, _parse_issue
from sova.adapters.priority import Priority
from sova.config.models import _VALID_TASK_STATES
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
    from sova.utils.shell import ShellResult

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


def _gh_issue_view_json() -> str:
    """Sample gh issue view JSON output."""
    return json.dumps(
        {
            "number": 42,
            "title": "Fix login bug",
            "body": "Login crashes on submit\n\n## Acceptance Criteria\n- Fix the bug",
            "state": "OPEN",
            "labels": [{"name": "bug"}, {"name": "agent:ready"}],
            "assignees": [{"login": "dev-bot"}],
            "milestone": {"title": "v1.0"},
            "url": "https://github.com/user/repo/issues/42",
        }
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

    async def test_list_tasks_basic(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result(stdout=_gh_issues_json())

        tasks = await self.adapter.list_tasks()

        assert len(tasks) == 2
        assert tasks[0].id == "42"
        assert tasks[0].title == "Fix login bug"
        assert "bug" in tasks[0].labels
        assert tasks[0].assignees == ["dev-bot"]
        assert tasks[0].milestone == "v1.0"
        assert tasks[1].id == "15"
        assert tasks[1].milestone == ""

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

    async def test_list_tasks_empty(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result(stdout="[]")

        tasks = await self.adapter.list_tasks()
        assert tasks == []

    async def test_list_tasks_gh_failure_raises(self, mock_run: AsyncMock) -> None:
        from sova.adapters.base import AdapterError

        mock_run.return_value = _shell_result(returncode=1, stderr="API error")

        with pytest.raises(AdapterError, match="Failed to fetch issues"):
            await self.adapter.list_tasks()

    async def test_list_tasks_rate_limited_raises(self, mock_run: AsyncMock) -> None:
        from sova.adapters.base import AdapterError

        mock_run.return_value = _shell_result(returncode=1, stderr="rate limit exceeded")

        with pytest.raises(AdapterError, match="Failed to fetch issues"):
            await self.adapter.list_tasks()

    async def test_list_tasks_bad_json_raises(self, mock_run: AsyncMock) -> None:
        from sova.adapters.base import AdapterError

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

    async def test_get_task(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result(stdout=_gh_issue_view_json())

        task = await self.adapter.get_task("42")

        assert task.id == "42"
        assert task.title == "Fix login bug"
        assert "Acceptance Criteria" in task.body

    async def test_get_task_not_found(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result(returncode=1, stderr="not found")

        with pytest.raises(RuntimeError, match="Failed to fetch"):
            await self.adapter.get_task("999")

    # transition_state

    async def test_transition_state_done_closes_issue(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result()

        await self.adapter.transition_state("42", TaskState.DONE)

        call_args = mock_run.call_args[0]
        assert "issue" in call_args
        assert "close" in call_args
        assert "42" in call_args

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

    async def test_transition_state_needs_spec(self, mock_run: AsyncMock) -> None:
        mock_run.side_effect = [
            _shell_result(stdout='{"labels": []}'),
            _shell_result(),
        ]

        await self.adapter.transition_state("42", TaskState.NEEDS_SPEC)

        _patch_args, patch_kwargs = mock_run.call_args_list[1]
        payload = json.loads(patch_kwargs["stdin"])
        assert payload["labels"] == ["agent:needs-spec"]

    async def test_transition_state_preserves_non_state_labels(self, mock_run: AsyncMock) -> None:
        mock_run.side_effect = [
            _shell_result(stdout=json.dumps({"labels": [{"name": "bug"}, {"name": "agent:researched"}]})),
            _shell_result(),
        ]

        await self.adapter.transition_state("42", TaskState.IN_PROGRESS)

        _patch_args, patch_kwargs = mock_run.call_args_list[1]
        payload = json.loads(patch_kwargs["stdin"])
        assert sorted(payload["labels"]) == sorted(["bug", "agent:in-progress"])

    async def test_transition_state_never_uses_edit_remove_add_labels(self, mock_run: AsyncMock) -> None:
        """The two-call gh issue edit --add-label/--remove-label path must not be used."""
        mock_run.side_effect = [
            _shell_result(stdout='{"labels": []}'),
            _shell_result(),
        ]

        await self.adapter.transition_state("42", TaskState.IN_PROGRESS)

        for call in mock_run.call_args_list:
            args = call[0]
            assert "--remove-label" not in args
            assert "--add-label" not in args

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

    @pytest.mark.parametrize("accepted", [True, False])
    async def test_transition_state_if_judges_the_labels_the_patch_replaces(
        self, mock_run: AsyncMock, accepted: bool
    ) -> None:
        issue = {"number": 42, "state": "OPEN", "labels": [{"name": "agent:human-only"}, {"name": "bug"}]}
        mock_run.side_effect = [_shell_result(stdout=json.dumps(issue)), _shell_result()]
        judged: list[tuple[TaskState, list[str]]] = []

        def eligible(task: Task) -> bool:
            judged.append((task.state, task.labels))
            return accepted

        task, moved = await self.adapter.transition_state_if("42", TaskState.IN_REVIEW, eligible)

        assert judged == [(TaskState.HUMAN_ONLY, ["agent:human-only", "bug"])]
        assert (task.id, moved) == ("42", accepted)
        writes = [json.loads(call.kwargs["stdin"]) for call in mock_run.call_args_list[1:]]
        assert writes == ([{"labels": ["bug", "agent:in-review"]}] if accepted else [])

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

    async def test_transition_state_if_to_a_state_with_no_label_writes_no_label(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result(stdout=json.dumps({"number": 42, "state": "OPEN", "labels": []}))

        _, moved = await self.adapter.transition_state_if("42", TaskState.BACKLOG, lambda _task: True)

        assert moved is True
        assert not any("PATCH" in call.args for call in mock_run.call_args_list)

    async def test_the_default_transition_state_if_deadline_ends_a_stalled_read(self) -> None:
        async def stall(_task_id: str) -> Task:
            await asyncio.sleep(60)
            raise AssertionError("unreachable")

        adapter = AsyncMock(spec=TaskAdapter)
        adapter.get_task.side_effect = stall
        deadline = asyncio.get_running_loop().time() + 0.05

        with pytest.raises(TimeoutError):
            await TaskAdapter.transition_state_if(
                adapter, "42", TaskState.IN_REVIEW, lambda _task: True, read_deadline=deadline
            )

        adapter.transition_state.assert_not_awaited()

    @pytest.mark.parametrize("accepted", [True, False])
    async def test_the_default_transition_state_if_reads_checks_then_moves(self, accepted: bool) -> None:
        """What a tracker without its own override (Jira) gets."""
        task = Task(id="42", title="t", state=TaskState.HUMAN_ONLY)
        adapter = AsyncMock(spec=TaskAdapter)
        adapter.get_task.return_value = task

        result = await TaskAdapter.transition_state_if(adapter, "42", TaskState.IN_REVIEW, lambda _task: accepted)

        assert result == (task, accepted)
        assert adapter.transition_state.await_count == int(accepted)

    async def test_transition_state_concurrent_calls_never_expose_zero_or_dual_labels(self) -> None:
        """Two concurrent transition_state() calls on the same issue must never let a
        reader observe zero state labels, nor leave two conflicting state labels stuck.

        ``_set_state_label`` serializes on a per-issue ``asyncio.Lock`` (see
        ``GitHubAdapter._label_lock``), so the second call's view+PATCH cannot
        start until the first call's view+PATCH has fully completed: the two
        never interleave, and the second call's read reflects the first call's
        write rather than a stale snapshot from before it.
        """
        store = {"labels": ["agent:researched"]}
        state_label_values = set(_STATE_LABELS.values())
        patch_label_counts: list[int] = []
        call_order: list[str] = []

        async def fake_run(*args: str, **kwargs: object):
            if "view" in args:
                call_order.append("view")
                data = json.dumps({"labels": [{"name": lbl} for lbl in store["labels"]]})
                # Force a suspension point so an absent lock would let the
                # second task's view interleave here, on the stale snapshot.
                await asyncio.sleep(0)
                return _shell_result(stdout=data)
            if "PATCH" in args:
                payload = json.loads(kwargs["stdin"])
                patch_label_counts.append(sum(1 for lbl in payload["labels"] if lbl in state_label_values))
                store["labels"] = payload["labels"]
                call_order.append("patch")
                return _shell_result()
            return _shell_result()

        with (
            patch("sova.adapters.github.run", new=AsyncMock(side_effect=fake_run)),
            patch("sova.adapters.github.resolve_gh_env", new_callable=AsyncMock, return_value=None),
        ):
            await asyncio.gather(
                self.adapter.transition_state("42", TaskState.IN_PROGRESS),
                self.adapter.transition_state("42", TaskState.IN_REVIEW),
            )

        # The per-issue lock forces the second transition's view+PATCH to wait
        # for the first's to fully complete: never interleaved.
        assert call_order == ["view", "patch", "view", "patch"]
        # Every write replaced the label set with exactly one state label:
        # never zero, never two.
        assert patch_label_counts == [1, 1]
        final_state_labels = [lbl for lbl in store["labels"] if lbl in state_label_values]
        assert len(final_state_labels) == 1

    async def test_transition_state_serializes_with_concurrent_add_label(self) -> None:
        """A non-state label added concurrently with a state transition on the
        same issue must never be dropped by the transition's full-array PATCH.

        ``_set_state_label`` computes its replacement label array from a GET
        snapshot; a concurrent ``_add_label`` call landing between that read
        and the PATCH would otherwise be invisible to the snapshot and get
        silently overwritten. ``_add_label`` and ``_set_state_label`` share a
        per-issue lock (``GitHubAdapter._label_lock``) precisely to make that
        window impossible: this test deliberately tries to slot the add in
        right after the transition's read (the exact vulnerable point) and
        asserts it is forced to wait until after the write instead.
        """
        store = {"labels": ["agent:researched"]}
        state_label_values = set(_STATE_LABELS.values())
        call_order: list[str] = []
        view_started = asyncio.Event()

        async def fake_run(*args: str, **kwargs: object):
            if "view" in args:
                call_order.append("view")
                data = json.dumps({"labels": [{"name": lbl} for lbl in store["labels"]]})
                view_started.set()
                await asyncio.sleep(0)
                return _shell_result(stdout=data)
            if "PATCH" in args:
                call_order.append("patch")
                payload = json.loads(kwargs["stdin"])
                store["labels"] = payload["labels"]
                return _shell_result()
            if "edit" in args and "--add-label" in args:
                call_order.append("add-label")
                label = args[args.index("--add-label") + 1]
                if label not in store["labels"]:
                    store["labels"].append(label)
                return _shell_result()
            return _shell_result()

        async def add_label_after_view() -> None:
            await view_started.wait()
            await self.adapter._add_label("42", "priority:high")

        with (
            patch("sova.adapters.github.run", new=AsyncMock(side_effect=fake_run)),
            patch("sova.adapters.github.resolve_gh_env", new_callable=AsyncMock, return_value=None),
        ):
            await asyncio.gather(
                self.adapter.transition_state("42", TaskState.IN_PROGRESS),
                add_label_after_view(),
            )

        # add_label_after_view() waits for the transition's view to start (the
        # vulnerable moment), but the shared lock keeps it from acquiring
        # until the transition's PATCH has already landed.
        assert call_order == ["view", "patch", "add-label"]
        final_state_labels = [lbl for lbl in store["labels"] if lbl in state_label_values]
        assert len(final_state_labels) == 1
        assert "priority:high" in store["labels"]

    async def test_transition_state_serializes_with_concurrent_remove_label(self) -> None:
        """A label removed concurrently with a state transition on the same
        issue must never be restored by the transition's full-array PATCH.

        ``_set_state_label`` computes its replacement label array from a GET
        snapshot; a concurrent ``remove_label`` call landing between that read
        and the PATCH would otherwise be invisible to the snapshot, so the
        PATCH's ``final_labels`` still carries the (by then removed) label and
        writes it back. ``remove_label`` and ``_set_state_label`` share a
        per-issue lock (``GitHubAdapter._label_lock``) precisely to make that
        window impossible: this test deliberately tries to slot the removal in
        right after the transition's read (the exact vulnerable point) and
        asserts it is forced to wait until after the write instead.
        """
        store = {"labels": ["agent:researched", "priority:high"]}
        state_label_values = set(_STATE_LABELS.values())
        call_order: list[str] = []
        view_started = asyncio.Event()

        async def fake_run(*args: str, **kwargs: object):
            if "view" in args:
                call_order.append("view")
                data = json.dumps({"labels": [{"name": lbl} for lbl in store["labels"]]})
                view_started.set()
                await asyncio.sleep(0)
                return _shell_result(stdout=data)
            if "PATCH" in args:
                call_order.append("patch")
                payload = json.loads(kwargs["stdin"])
                store["labels"] = payload["labels"]
                return _shell_result()
            if "edit" in args and "--remove-label" in args:
                call_order.append("remove-label")
                label = args[args.index("--remove-label") + 1]
                if label in store["labels"]:
                    store["labels"].remove(label)
                return _shell_result()
            return _shell_result()

        async def remove_label_after_view() -> None:
            await view_started.wait()
            await self.adapter.remove_label("42", "priority:high")

        with (
            patch("sova.adapters.github.run", new=AsyncMock(side_effect=fake_run)),
            patch("sova.adapters.github.resolve_gh_env", new_callable=AsyncMock, return_value=None),
        ):
            await asyncio.gather(
                self.adapter.transition_state("42", TaskState.IN_PROGRESS),
                remove_label_after_view(),
            )

        # remove_label_after_view() waits for the transition's view to start
        # (the vulnerable moment), but the shared lock keeps it from acquiring
        # until the transition's PATCH has already landed.
        assert call_order == ["view", "patch", "remove-label"]
        final_state_labels = [lbl for lbl in store["labels"] if lbl in state_label_values]
        assert len(final_state_labels) == 1
        assert "priority:high" not in store["labels"]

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

    async def test_assign_to_user(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result()

        await self.adapter.assign_to_user("42", "jdoe")

        call_args = mock_run.call_args[0]
        assert "issue" in call_args
        assert "edit" in call_args
        assert "--add-assignee" in call_args
        assert "jdoe" in call_args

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

    async def test_add_reviewer(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result()

        await self.adapter.add_reviewer("42", 7, "jdoe")

        call_args = mock_run.call_args[0]
        assert "pr" in call_args
        assert "edit" in call_args
        assert "7" in call_args
        assert "--add-reviewer" in call_args
        assert "jdoe" in call_args

    async def test_add_reviewer_failure_is_non_fatal(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result(returncode=1, stderr="not found")

        with capture_logs() as logs:
            await self.adapter.add_reviewer("42", 7, "jdoe")

        assert [e["event"] for e in logs if e["log_level"] == "warning"] == ["add_reviewer.failed"]

    # add_label / remove_label

    async def test_add_label(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result()

        await self.adapter.add_label("42", "agent:ready")

        call_args = mock_run.call_args[0]
        assert "--add-label" in call_args
        assert "agent:ready" in call_args

    async def test_add_label_auto_creates_missing_label(self, mock_run: AsyncMock) -> None:
        """When label doesn't exist, auto-create it and retry."""
        mock_run.side_effect = [
            _shell_result(returncode=1, stderr="label 'agent:custom' not found"),
            _shell_result(),  # label create succeeds
            _shell_result(),  # retry add-label succeeds
        ]

        await self.adapter.add_label("42", "agent:custom")

        assert mock_run.call_count == 3
        # Second call should be label create
        create_args = mock_run.call_args_list[1][0]
        assert "label" in create_args
        assert "create" in create_args
        assert "agent:custom" in create_args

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

    async def test_add_label_non_notfound_error_raises(self, mock_run: AsyncMock) -> None:
        """When first add-label fails with non-'not found' error, raise immediately."""
        mock_run.return_value = _shell_result(returncode=1, stderr="Network timeout")

        with pytest.raises(RuntimeError, match="Failed to add label"):
            await self.adapter.add_label("42", "agent:ready")

        assert mock_run.call_count == 1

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

    async def test_transition_state_done_failure_raises(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result(returncode=1, stderr="Not found")

        with pytest.raises(RuntimeError, match="Failed to close issue"):
            await self.adapter.transition_state("42", TaskState.DONE)

    # post_comment

    async def test_post_comment(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result()

        await self.adapter.post_comment("42", "Assessment complete.")

        call_args = mock_run.call_args[0]
        assert "issue" in call_args
        assert "comment" in call_args
        assert "42" in call_args

    # post_pr_comment

    async def test_post_pr_comment(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result()

        await self.adapter.post_pr_comment(82, "Review findings here.")

        call_args = mock_run.call_args[0]
        assert "pr" in call_args
        assert "comment" in call_args
        assert "82" in call_args

    async def test_post_pr_comment_raises_when_gh_fails(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result(returncode=1, stderr="boom")

        with pytest.raises(RuntimeError, match="Failed to post PR comment"):
            await self.adapter.post_pr_comment(82, "Review findings here.")

    # post_pr_review

    async def test_post_pr_review(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result(stdout='{"id": 123}')

        comments = [{"path": "foo.py", "line": 10, "side": "RIGHT", "body": "Issue here"}]
        await self.adapter.post_pr_review(82, "Summary", "COMMENT", comments)

        call_args = mock_run.call_args[0]
        assert "api" in call_args
        assert "repos/user/repo/pulls/82/reviews" in call_args
        assert "--method" in call_args
        assert "POST" in call_args
        assert "--input" in call_args
        # Verify JSON was passed via stdin kwarg
        stdin_data = mock_run.call_args[1].get("stdin", "")
        assert "Summary" in stdin_data
        assert "COMMENT" in stdin_data
        assert "foo.py" in stdin_data

    async def test_post_pr_review_fails_immediately_without_comments(self, mock_run: AsyncMock) -> None:
        """When no inline comments, don't retry: fail immediately."""
        mock_run.return_value = _shell_result(returncode=1, stderr="Validation Failed")

        with pytest.raises(RuntimeError, match="Failed to post PR review"):
            await self.adapter.post_pr_review(82, "body", "COMMENT", [])

        assert mock_run.call_count == 1

    async def test_post_pr_review_retries_without_comments_on_failure(self, mock_run: AsyncMock) -> None:
        """When inline comments cause a 422, retry with body-only review."""
        comments = [{"path": "foo.py", "line": 999, "side": "RIGHT", "body": "Bad line ref"}]
        mock_run.side_effect = [
            _shell_result(returncode=1, stderr="Validation Failed: line 999 not in diff"),
            _shell_result(stdout='{"id": 456}'),
        ]

        await self.adapter.post_pr_review(82, "Summary", "COMMENT", comments)

        assert mock_run.call_count == 2
        retry_stdin = mock_run.call_args_list[1][1].get("stdin", "")
        retry_payload = json.loads(retry_stdin)
        assert retry_payload["comments"] == []
        assert retry_payload["body"] == "Summary"
        assert retry_payload["event"] == "COMMENT"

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

    async def test_post_pr_review_raises_when_retry_also_fails(self, mock_run: AsyncMock) -> None:
        """When both inline and body-only attempts fail, raise RuntimeError."""
        comments = [{"path": "foo.py", "line": 10, "side": "RIGHT", "body": "Issue"}]
        mock_run.side_effect = [
            _shell_result(returncode=1, stderr="Inline failed"),
            _shell_result(returncode=1, stderr="Body-only also failed"),
        ]

        with pytest.raises(RuntimeError, match="Failed to post PR review"):
            await self.adapter.post_pr_review(82, "body", "COMMENT", comments)

        assert mock_run.call_count == 2

    # get_state

    @pytest.mark.parametrize(
        ("labels", "expected"),
        [
            (["agent:in-progress"], TaskState.IN_PROGRESS),
            (["agent:on-qa"], TaskState.ON_QA),
            (["agent:in-review", "agent:on-qa"], TaskState.ON_QA),
            (["agent:on-qa", "agent:human-only"], TaskState.HUMAN_ONLY),
        ],
    )
    async def test_state_from_labels(self, mock_run: AsyncMock, labels: list[str], expected: TaskState) -> None:
        """``get_state()`` and a parsed issue read the same state from the same labels."""
        issue = {"number": 42, "title": "t", "state": "OPEN", "labels": [{"name": name} for name in labels]}
        mock_run.return_value = _shell_result(stdout=json.dumps(issue))

        assert await self.adapter.get_state("42") == expected
        assert _parse_issue(issue).state == expected

    async def test_get_state_closed_is_done(self, mock_run: AsyncMock) -> None:
        issue_json = json.dumps({"state": "CLOSED", "labels": []})
        mock_run.return_value = _shell_result(stdout=issue_json)

        state = await self.adapter.get_state("42")
        assert state == TaskState.DONE

    async def test_get_state_merged_pr_dependency_is_done(self, mock_run: AsyncMock) -> None:
        issue_json = json.dumps(
            {
                "state": "MERGED",
                "labels": [{"name": "agent:in-review"}],
            }
        )
        mock_run.return_value = _shell_result(stdout=issue_json)

        state = await self.adapter.get_state("251")
        assert state == TaskState.DONE

    async def test_get_state_open_no_labels_is_backlog(self, mock_run: AsyncMock) -> None:
        issue_json = json.dumps({"state": "OPEN", "labels": []})
        mock_run.return_value = _shell_result(stdout=issue_json)

        state = await self.adapter.get_state("42")
        assert state == TaskState.BACKLOG

    def test_parse_issue_sets_priority_from_label(self) -> None:
        task = _parse_issue(
            {
                "number": 591,
                "title": "Blocking issue",
                "state": "OPEN",
                "labels": [{"name": "priority: blocker"}],
                "url": "https://github.com/example/repo/issues/591",
            }
        )
        assert task.priority == Priority.BLOCKER

    def test_parse_issue_defaults_priority_to_undefined(self) -> None:
        task = _parse_issue(
            {
                "number": 592,
                "title": "No priority label",
                "state": "OPEN",
                "labels": [],
                "url": "https://github.com/example/repo/issues/592",
            }
        )
        assert task.priority == Priority.UNDEFINED

    def test_merged_pr_dependency_is_done_despite_stale_label(self) -> None:
        task = _parse_issue(
            {
                "number": 590,
                "title": "Merged dependency PR",
                "state": "MERGED",
                "labels": [{"name": "agent:triaged"}],
                "url": "https://github.com/example/repo/pull/590",
            }
        )

        assert task.state == TaskState.DONE

    # link_pr

    async def test_link_pr(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result()

        await self.adapter.link_pr("42", "https://github.com/user/repo/pull/99")

        call_args = mock_run.call_args[0]
        assert "comment" in call_args

    # create_issue

    async def test_create_issue(self, mock_run: AsyncMock) -> None:
        view_json = json.dumps(
            {
                "number": 99,
                "title": "New issue",
                "body": "Issue body",
                "state": "OPEN",
                "labels": [{"name": "bug"}],
                "assignees": [],
                "milestone": None,
                "url": "https://github.com/user/repo/issues/99",
            }
        )
        # First call: gh issue create returns the issue URL
        # Second call: gh issue edit --add-label for the default priority label
        # Third call: gh issue view returns full JSON
        mock_run.side_effect = [
            _shell_result(stdout="https://github.com/user/repo/issues/99\n"),
            _shell_result(),
            _shell_result(stdout=view_json),
        ]

        task = await self.adapter.create_issue("New issue", "Issue body", ["bug"])

        assert task.id == "99"
        assert task.title == "New issue"
        create_args = mock_run.call_args_list[0][0]
        assert "issue" in create_args
        assert "create" in create_args
        assert "--title" in create_args
        assert "New issue" in create_args
        assert "--label" in create_args
        # The default priority label is never part of the create call: `gh issue
        # create` aborts the whole creation on any label the repo doesn't
        # already have, so it is applied afterward via the tolerant add-label path.
        label_arg = create_args[create_args.index("--label") + 1]
        assert label_arg.split(",") == ["bug"]
        add_label_args = mock_run.call_args_list[1][0]
        assert "--add-label" in add_label_args
        assert "priority: undefined" in add_label_args

    async def test_create_issue_with_explicit_priority_label_skips_default(self, mock_run: AsyncMock) -> None:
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
            _shell_result(stdout="https://github.com/user/repo/issues/99\n"),
            _shell_result(stdout=view_json),
        ]

        await self.adapter.create_issue("New issue", "", ["priority: high"])

        # No default-label add-label call: only create + view.
        assert mock_run.call_count == 2

    async def test_create_issue_with_missing_explicit_label_auto_creates_and_retries(self, mock_run: AsyncMock) -> None:
        """An explicit caller-supplied label (e.g. 'priority: blocker', 'area: x')
        that doesn't exist on the repo yet must not abort the whole creation:
        gh issue create aborts on the first unknown label, so the adapter
        auto-creates it and retries the create call, mirroring _add_label()'s
        own not-found retry fallback.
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
            _shell_result(returncode=1, stderr="could not add label: 'priority: blocker' not found"),
            _shell_result(),  # label create succeeds
            _shell_result(stdout="https://github.com/user/repo/issues/99\n"),  # retried create succeeds
            _shell_result(stdout=view_json),
        ]

        task = await self.adapter.create_issue("New issue", "", ["priority: blocker"])

        assert task.id == "99"
        assert mock_run.call_count == 4
        label_create_args = mock_run.call_args_list[1][0]
        assert "label" in label_create_args
        assert "create" in label_create_args
        assert "priority: blocker" in label_create_args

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

    async def test_create_issue_unknown_label_dropped_instead_of_created(self, mock_run: AsyncMock) -> None:
        """A label outside SOVA's own taxonomy (e.g. a planner free-text
        component) must never be minted on the repo: it is dropped from the
        retry and the issue is still created with the surviving labels.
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
            _shell_result(returncode=1, stderr="could not add label: 'area: made-up-component' not found"),
            _shell_result(stdout="https://github.com/user/repo/issues/99\n"),  # retried create, label dropped
            _shell_result(),  # default priority label add-label succeeds
            _shell_result(stdout=view_json),
        ]

        task = await self.adapter.create_issue("New issue", "", ["area: made-up-component"])

        assert task.id == "99"
        assert mock_run.call_count == 4
        for call in mock_run.call_args_list:
            args = call[0]
            assert not ("label" in args and "create" in args), f"unexpected label create call: {args}"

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

    async def test_create_issue_default_priority_label_missing_on_repo(self, mock_run: AsyncMock) -> None:
        """The repo may not yet have the 'priority: undefined' label (e.g. an
        existing install that predates the new taxonomy). The add-label call
        must auto-create it rather than losing the issue.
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
            _shell_result(returncode=1, stderr="label 'priority: undefined' not found"),
            _shell_result(),  # label create succeeds
            _shell_result(),  # retry add-label succeeds
            _shell_result(stdout=view_json),
        ]

        task = await self.adapter.create_issue("New issue", "", [])

        assert task.id == "99"
        assert mock_run.call_count == 5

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

    async def test_create_label_uses_catalog_color_and_description(self, mock_run: AsyncMock) -> None:
        """An auto-created label must reuse the catalog's own color and
        description, so it looks identical to one created via the settings
        page instead of permanently grey with no description.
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
            _shell_result(returncode=1, stderr="could not add label: 'priority: blocker' not found"),
            _shell_result(),  # label create succeeds
            _shell_result(stdout="https://github.com/user/repo/issues/99\n"),  # retried create succeeds
            _shell_result(stdout=view_json),
        ]

        await self.adapter.create_issue("New issue", "", ["priority: blocker"])

        label_create_args = mock_run.call_args_list[1][0]
        assert "--color" in label_create_args
        assert "5319e7" in label_create_args
        assert "Blocks all other work" in label_create_args

    # get_available_transitions

    async def test_get_available_transitions_returns_empty(self, mock_run: AsyncMock) -> None:
        result = await self.adapter.get_available_transitions("42")
        assert result == []
        mock_run.assert_not_called()

    # list_milestones

    async def test_list_milestones(self, mock_run: AsyncMock) -> None:
        milestones_json = json.dumps(
            [
                {"title": "Phase 1: Now", "state": "open", "description": "Current work", "number": 1},
                {"title": "Phase 2: Next", "state": "open", "description": "", "number": 2},
            ]
        )
        mock_run.return_value = _shell_result(stdout=milestones_json)

        from sova.adapters.base import Milestone

        milestones = await self.adapter.list_milestones()

        assert len(milestones) == 2
        assert milestones[0] == Milestone(title="Phase 1: Now", state="open", description="Current work")
        assert milestones[1].title == "Phase 2: Next"
        assert milestones[1].description == ""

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

    async def test_set_milestone(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result()

        await self.adapter.set_milestone("42", "Phase 1: Now")

        call_args = mock_run.call_args[0]
        assert "issue" in call_args
        assert "edit" in call_args
        assert "--milestone" in call_args
        assert "Phase 1: Now" in call_args

    async def test_set_milestone_failure_raises(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result(returncode=1, stderr="not found")

        with pytest.raises(RuntimeError, match="Failed to set milestone"):
            await self.adapter.set_milestone("42", "Nonexistent")

    # set_priority

    @staticmethod
    def _labels_json(*names: str) -> str:
        return json.dumps({"labels": [{"name": n} for n in names]})

    @staticmethod
    def _added_label(call: object) -> str:
        args, _kwargs = call  # type: ignore[misc]
        assert "--add-label" in args
        return args[args.index("--add-label") + 1]

    @staticmethod
    def _deleted_label_path(call: object) -> str:
        args, _kwargs = call  # type: ignore[misc]
        assert "DELETE" in args
        return args[2]

    async def test_set_priority_adds_the_target_then_deletes_each_stale_label(self, mock_run: AsyncMock) -> None:
        mock_run.side_effect = [
            _shell_result(stdout=self._labels_json("bug", "priority: low", "priority:medium")),
            _shell_result(),  # add
            _shell_result(),  # delete priority: low
            _shell_result(),  # delete priority:medium
        ]

        await self.adapter.set_priority("42", Priority.HIGH)

        calls = mock_run.await_args_list
        assert self._added_label(calls[1]) == "priority: high"
        assert self._deleted_label_path(calls[2]) == "repos/user/repo/issues/42/labels/priority%3A%20low"
        assert self._deleted_label_path(calls[3]) == "repos/user/repo/issues/42/labels/priority%3Amedium"

    async def test_set_priority_never_replaces_the_whole_label_set(self, mock_run: AsyncMock) -> None:
        mock_run.side_effect = [
            _shell_result(stdout=self._labels_json("agent:researched", "priority: low")),
            _shell_result(),
            _shell_result(),
        ]

        await self.adapter.set_priority("42", Priority.HIGH)

        # A PATCH of the full array would write back the agent: label read above, undoing a concurrent transition.
        assert not any("PATCH" in call[0] for call in mock_run.await_args_list)

    async def test_set_priority_same_level_again_is_a_noop(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result(stdout=self._labels_json("bug", "priority: high"))

        await self.adapter.set_priority("42", Priority.HIGH)

        assert mock_run.await_count == 1  # the read only

    async def test_set_priority_matches_the_target_label_without_regard_to_case(self, mock_run: AsyncMock) -> None:
        # GitHub treats "Priority: High" and "priority: high" as one label: adding then deleting would drop it.
        mock_run.side_effect = [
            _shell_result(stdout=self._labels_json("Priority: High", "priority: low")),
            _shell_result(),  # delete priority: low only
        ]

        await self.adapter.set_priority("42", Priority.HIGH)

        assert mock_run.await_count == 2
        assert self._deleted_label_path(mock_run.await_args_list[1]).endswith("/labels/priority%3A%20low")

    async def test_set_priority_calls_for_one_issue_do_not_interleave_across_adapter_instances(
        self, mock_run: AsyncMock
    ) -> None:
        from sova.adapters.github import GitHubAdapter

        other = GitHubAdapter(repo="user/repo", github_user="testuser")
        state = {"labels": ["priority: low"]}

        async def fake(*args: str, **_kwargs: object) -> object:
            await asyncio.sleep(0)  # a suspension point at every call, so an unlocked pair would interleave
            if args[1:3] == ("issue", "view"):
                return _shell_result(stdout=self._labels_json(*state["labels"]))
            if "--add-label" in args:
                state["labels"].append(args[args.index("--add-label") + 1])
            else:
                state["labels"].remove(unquote(args[2].rsplit("/", 1)[1]))
            return _shell_result()

        mock_run.side_effect = fake

        async def later() -> None:
            await asyncio.sleep(0)  # one tick late: the second call's read lands between the first's add and delete
            await other.set_priority("42", Priority.LOW)

        await asyncio.gather(self.adapter.set_priority("42", Priority.HIGH), later())

        # Unlocked, the second call reads both labels and deletes the first's target while the first deletes the
        # second's: none remains. Locked, the calls run one after the other and exactly one label remains.
        assert len(state["labels"]) == 1

    async def test_set_priority_same_level_with_a_stale_one_deletes_only_the_stale(self, mock_run: AsyncMock) -> None:
        mock_run.side_effect = [
            _shell_result(stdout=self._labels_json("priority: high", "priority:low")),
            _shell_result(),
        ]

        await self.adapter.set_priority("42", Priority.HIGH)

        assert mock_run.await_count == 2
        assert self._deleted_label_path(mock_run.await_args_list[1]).endswith("/labels/priority%3Alow")

    async def test_set_priority_creates_a_missing_label_and_retries(self, mock_run: AsyncMock) -> None:
        mock_run.side_effect = [
            _shell_result(stdout=self._labels_json()),
            _shell_result(returncode=1, stderr="'priority: critical' not found"),
            _shell_result(),  # label create
            _shell_result(),  # retried add
        ]

        await self.adapter.set_priority("42", Priority.CRITICAL)

        assert "create" in mock_run.await_args_list[2][0]
        assert self._added_label(mock_run.await_args_list[3]) == "priority: critical"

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

    async def test_set_priority_delete_failure_raises(self, mock_run: AsyncMock) -> None:
        mock_run.side_effect = [
            _shell_result(stdout=self._labels_json("priority: high", "priority: low")),
            _shell_result(returncode=1, stderr="gh: Server Error (HTTP 500)"),
        ]

        with pytest.raises(RuntimeError, match="Failed to remove label"):
            await self.adapter.set_priority("42", Priority.HIGH)

    async def test_set_priority_label_already_gone_counts_as_removed(self, mock_run: AsyncMock) -> None:
        mock_run.side_effect = [
            _shell_result(stdout=self._labels_json("priority: high", "priority: low")),
            _shell_result(returncode=1, stderr="gh: Label does not exist (HTTP 404)"),
        ]

        await self.adapter.set_priority("42", Priority.HIGH)

        assert mock_run.await_count == 2

    async def test_set_priority_deletes_under_the_label_lock(self, mock_run: AsyncMock) -> None:
        held: list[bool] = []

        async def run(*args: str, **kwargs: object) -> object:
            if "DELETE" in args:
                held.append(self.adapter._label_lock("42").locked())
                return _shell_result()
            return _shell_result(stdout=self._labels_json("priority: high", "priority: low"))

        mock_run.side_effect = run
        await self.adapter.set_priority("42", Priority.HIGH)

        assert held == [True]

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

    async def test_get_pr_reviews_calls_paginate(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result(stdout="[]")

        await self.adapter.get_pr_reviews(42)

        call_args = mock_run.call_args[0]
        assert "repos/user/repo/pulls/42/reviews" in " ".join(str(a) for a in call_args)
        assert "--paginate" in call_args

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


class TestGitHubAdapterAuth:
    @pytest.mark.asyncio
    async def test_gh_passes_env_from_resolve(self) -> None:
        """Verify _gh() calls resolve_gh_env and passes the result to run()."""
        adapter = GitHubAdapter(repo="user/repo", github_user="xsovad06")
        fake_env = {"GH_TOKEN": "test_token", "PATH": "/usr/bin"}

        with (
            patch("sova.adapters.github.resolve_gh_env", new_callable=AsyncMock, return_value=fake_env) as mock_resolve,
            patch("sova.adapters.github.run", new_callable=AsyncMock) as mock_run,
        ):
            mock_run.return_value = _shell_result(stdout="[]")
            await adapter._gh("issue", "list")

            mock_resolve.assert_called_once_with("xsovad06")
            mock_run.assert_called_once_with("gh", "issue", "list", env=fake_env)

    @pytest.mark.asyncio
    async def test_gh_no_user_passes_none_env(self) -> None:
        """When github_user is empty, resolve_gh_env returns None."""
        adapter = GitHubAdapter(repo="user/repo")

        with (
            patch("sova.adapters.github.resolve_gh_env", new_callable=AsyncMock, return_value=None) as mock_resolve,
            patch("sova.adapters.github.run", new_callable=AsyncMock) as mock_run,
        ):
            mock_run.return_value = _shell_result(stdout="[]")
            await adapter._gh("issue", "list")

            mock_resolve.assert_called_once_with("")
            mock_run.assert_called_once_with("gh", "issue", "list", env=None)


# ---------------------------------------------------------------------------
# Adapter factory
# ---------------------------------------------------------------------------


class TestAdapterFactory:
    def test_create_github_adapter(self) -> None:
        from sova.adapters import create_adapter
        from sova.config.models import ProjectConfig

        config = ProjectConfig(github_repo="user/repo")
        adapter = create_adapter(config)
        assert isinstance(adapter, GitHubAdapter)
        assert adapter.project_number == 0

    def test_create_github_adapter_with_user(self) -> None:
        from sova.adapters import create_adapter
        from sova.config.models import ProjectConfig

        config = ProjectConfig(github_repo="user/repo", github_user="testuser")
        adapter = create_adapter(config)
        assert isinstance(adapter, GitHubAdapter)
        assert adapter.github_user == "testuser"

    def test_create_github_adapter_with_project_number(self) -> None:
        from sova.adapters import create_adapter
        from sova.config.models import ProjectConfig, TaskSourceConfig

        config = ProjectConfig(
            github_repo="user/repo",
            task_source=TaskSourceConfig(github_project_number=1),
        )
        adapter = create_adapter(config)
        assert isinstance(adapter, GitHubAdapter)
        assert adapter.project_number == 1

    def test_create_jira_adapter(self) -> None:
        from sova.adapters import create_adapter
        from sova.adapters.jira import JiraAdapter
        from sova.config.models import ProjectConfig, TaskSourceConfig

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
        from sova.adapters.github import GitHubAdapter
        from sova.config.models import ProjectConfig, TaskSourceConfig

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
        from sova.adapters import create_adapter
        from sova.config.models import ProjectConfig, TaskSourceConfig

        config = ProjectConfig(task_source=TaskSourceConfig(type="jira"))
        with pytest.raises(ValueError, match="jira_base_url"):
            create_adapter(config)

    def test_create_jira_adapter_missing_email_raises(self) -> None:
        from sova.adapters import create_adapter
        from sova.config.models import ProjectConfig, TaskSourceConfig

        config = ProjectConfig(
            task_source=TaskSourceConfig(
                type="jira",
                jira_base_url="https://test.atlassian.net",
            ),
        )
        with pytest.raises(ValueError, match="jira_email"):
            create_adapter(config)

    def test_create_jira_adapter_missing_api_token_raises(self) -> None:
        from sova.adapters import create_adapter
        from sova.config.models import ProjectConfig, TaskSourceConfig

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
        from sova.adapters import create_adapter
        from sova.config.models import ProjectConfig, TaskSourceConfig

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

    def test_create_unknown_adapter_raises(self) -> None:
        from sova.adapters import create_adapter
        from sova.config.models import ProjectConfig, TaskSourceConfig

        ts = TaskSourceConfig()
        ts.type = "unknown"  # type: ignore[assignment]
        config = ProjectConfig(task_source=ts)
        with pytest.raises(ValueError, match="Unknown adapter type"):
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

    def test_resolve_board_option_matches_in_progress(self) -> None:
        from sova.adapters.github import _ProjectBoardMeta

        meta = _ProjectBoardMeta(
            project_id="PVT_123",
            status_field_id="PVTSSF_456",
            options={"todo": "opt1", "in progress": "opt2", "done": "opt3"},
        )
        result = GitHubAdapter._resolve_board_option(TaskState.IN_PROGRESS, meta)
        assert result == "opt2"

    def test_resolve_board_option_matches_verification_for_in_review(self) -> None:
        from sova.adapters.github import _ProjectBoardMeta

        meta = _ProjectBoardMeta(
            project_id="PVT_123",
            status_field_id="PVTSSF_456",
            options={"todo": "opt1", "in progress": "opt2", "verification": "opt3", "done": "opt4"},
        )
        result = GitHubAdapter._resolve_board_option(TaskState.IN_REVIEW, meta)
        assert result == "opt3"

    def test_resolve_board_option_returns_none_for_no_match(self) -> None:
        from sova.adapters.github import _ProjectBoardMeta

        meta = _ProjectBoardMeta(
            project_id="PVT_123",
            status_field_id="PVTSSF_456",
            options={"custom column": "opt1"},
        )
        result = GitHubAdapter._resolve_board_option(TaskState.IN_PROGRESS, meta)
        assert result is None

    async def test_move_on_board_skipped_when_project_number_zero(self, mock_run: AsyncMock) -> None:
        adapter = GitHubAdapter(repo="user/repo", project_number=0)
        await adapter._move_on_board("42", TaskState.IN_PROGRESS)
        mock_run.assert_not_called()

    async def test_move_on_board_calls_graphql_mutation(self, mock_run: AsyncMock) -> None:
        from sova.adapters.github import _ProjectBoardMeta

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

    async def test_get_board_meta_caches_result(self, mock_run: AsyncMock) -> None:
        from sova.adapters.github import _ProjectBoardMeta

        cached = _ProjectBoardMeta(project_id="PVT_cached", status_field_id="F_1", options={})
        self.adapter._board_meta = cached

        result = await self.adapter._get_board_meta()

        assert result is cached
        mock_run.assert_not_called()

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
        from sova.supervisor import github_quota

        with (
            patch("sova.adapters.github.run", new_callable=AsyncMock) as mock,
            patch("sova.adapters.github.resolve_gh_env", new_callable=AsyncMock, return_value=None),
            patch.dict(github_quota._trackers, {}, clear=True),
            # A rate-limit hit emits a feed event, whose DB write would outlive the test.
            patch.object(github_quota.GitHubQuotaTracker, "_emit_hit_event"),
        ):
            yield mock

    async def test_jira_keeps_the_not_supported_default(self) -> None:
        from sova.adapters.jira import JiraAdapter

        jira = JiraAdapter.__new__(JiraAdapter)  # the default reads nothing, so no client is needed

        assert await jira.get_native_relationships([10]) is None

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

    async def test_an_open_cross_repository_blocker_is_external(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _graphql(
            {
                "i10": _issue_node(
                    blocked_by=_connection(
                        _relation(5, repo="other/repo"),
                        _relation(7, state="CLOSED", repo="other/repo"),
                        _relation(6, repo="User/Repo"),
                    ),
                    sub_issues=_connection(_relation(8, repo="other/child")),
                ),
                "i20": _issue_node(blocked_by=_connection(_relation(9, state="CLOSED", repo="other/repo"))),
            }
        )

        result = await self.adapter.get_native_relationships([10, 20])

        assert result.blockers == {10: frozenset({6}), 20: frozenset()}
        assert result.external == {10: frozenset({"other/repo#5", "other/child#8"})}
        assert result.unverified == frozenset()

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

    @pytest.mark.parametrize(
        "label",
        ["type: epic", "Type: Epic", "  TYPE: EPIC  ", "type:epic", "type: epics", "epic", "type: task", ""],
    )
    def test_the_epic_label_rule_matches_is_epic(self, label: str) -> None:
        from sova.adapters.github import _is_epic_label
        from sova.supervisor.labels import is_epic

        assert _is_epic_label(label) is is_epic([label])

    async def test_chunks_are_read_concurrently_within_the_bound(self, mock_run: AsyncMock) -> None:
        import asyncio

        from sova.adapters.github import _NATIVE_RELATIONSHIP_CHUNK, _NATIVE_RELATIONSHIP_CONCURRENCY

        ids = list(range(1, _NATIVE_RELATIONSHIP_CHUNK * (_NATIVE_RELATIONSHIP_CONCURRENCY + 2) + 1))
        in_flight = 0
        peak = 0

        async def answer(*args, **kwargs):
            nonlocal in_flight, peak
            in_flight += 1
            peak = max(peak, in_flight)
            await asyncio.sleep(0.01)
            in_flight -= 1
            query = next(a for a in args if a.startswith("query="))
            return _graphql({f"i{i}": _issue_node() for i in ids if f"i{i}: issue(" in query})

        mock_run.side_effect = answer

        result = await self.adapter.get_native_relationships(ids)

        assert peak == _NATIVE_RELATIONSHIP_CONCURRENCY
        assert set(result.blockers) == set(ids)
        assert result.unverified == frozenset()

    async def test_a_bare_repo_name_still_keeps_its_own_blockers(self, mock_run: AsyncMock) -> None:
        adapter = GitHubAdapter(repo="repo", github_user="user")
        mock_run.return_value = _graphql({"i10": _issue_node(blocked_by=_connection(_relation(5)))})

        result = await adapter.get_native_relationships([10])

        assert result.blockers == {10: frozenset({5})}

    async def test_a_cooldown_starting_between_chunks_leaves_only_the_rest_unverified(
        self, mock_run: AsyncMock
    ) -> None:
        from sova.adapters.github import _NATIVE_RELATIONSHIP_CHUNK

        ids = list(range(1, _NATIVE_RELATIONSHIP_CHUNK + 2))
        mock_run.return_value = _graphql({f"i{i}": _issue_node() for i in ids})
        checks = iter([False, True])

        result = await self.adapter.get_native_relationships(ids, should_skip=lambda: next(checks))

        assert mock_run.await_count == 1
        assert set(result.blockers) == set(ids[:_NATIVE_RELATIONSHIP_CHUNK])
        assert result.unverified == frozenset(ids[_NATIVE_RELATIONSHIP_CHUNK:])

    async def test_a_chunk_that_raises_leaves_only_its_issues_unverified(self, mock_run: AsyncMock) -> None:
        from sova.adapters.github import _NATIVE_RELATIONSHIP_CHUNK

        ids = list(range(1, _NATIVE_RELATIONSHIP_CHUNK + 2))
        mock_run.side_effect = [_graphql({f"i{i}": _issue_node() for i in ids}), RuntimeError("boom")]

        result = await self.adapter.get_native_relationships(ids)

        assert set(result.blockers) == set(ids[:_NATIVE_RELATIONSHIP_CHUNK])
        assert result.unverified == frozenset(ids[_NATIVE_RELATIONSHIP_CHUNK:])

    async def test_issues_are_read_in_chunks(self, mock_run: AsyncMock) -> None:
        from sova.adapters.github import _NATIVE_RELATIONSHIP_CHUNK

        ids = list(range(1, _NATIVE_RELATIONSHIP_CHUNK + 2))

        async def answer(*args, **kwargs):
            query = next(a for a in args if a.startswith("query="))
            return _graphql({f"i{i}": _issue_node() for i in ids if f"i{i}: issue(" in query})

        mock_run.side_effect = answer

        result = await self.adapter.get_native_relationships(ids)

        assert mock_run.await_count == 2
        assert set(result.blockers) == set(ids)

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
        from sova.supervisor.github_quota import get_github_quota_tracker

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
    return _repository_answer({"issue": {"timelineItems": {"nodes": nodes}}})


def _permission(role_name: str) -> str:
    return json.dumps({"permission": "read", "role_name": role_name})


def _origin_task(association: str, labels: list[str] | None = None, author: str = "stranger") -> Task:
    return Task(id="42", title="t", labels=labels or [], author=author, author_association=association)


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

    def test_parse_issue_reads_the_author(self) -> None:
        task = _parse_issue({"number": 1, "title": "t", "state": "OPEN", "author": {"login": "alice"}})

        assert task.author == "alice"
        assert task.author_association == ""

    def test_parse_issue_without_an_author_leaves_it_empty(self) -> None:
        task = _parse_issue({"number": 1, "title": "t", "state": "OPEN", "author": None})

        assert task.author == ""

    async def test_list_tasks_and_get_task_request_the_author(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result(stdout="[]")
        await self.adapter.list_tasks()
        list_fields = mock_run.call_args[0][mock_run.call_args[0].index("--json") + 1]

        mock_run.return_value = _shell_result(stdout=_gh_issue_view_json())
        await self.adapter.get_task("42")
        view_fields = mock_run.call_args[0][mock_run.call_args[0].index("--json") + 1]

        assert "author" in list_fields.split(",")
        assert "author" in view_fields.split(",")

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

    @pytest.mark.parametrize("association", ["NONE", "CONTRIBUTOR", "FIRST_TIME_CONTRIBUTOR", "FIRST_TIMER"])
    async def test_an_outside_author_without_the_label_is_untrusted(
        self, mock_run: AsyncMock, association: str
    ) -> None:
        check = await self.adapter.check_origin(_origin_task(association), accept_label="sova:accepted")

        assert check.trusted is False
        assert association in check.reason
        mock_run.assert_not_called()

    async def test_an_unknown_association_is_untrusted(self, mock_run: AsyncMock) -> None:
        check = await self.adapter.check_origin(_origin_task(""), accept_label="sova:accepted")

        assert check.trusted is False
        assert "unknown" in check.reason

    async def test_the_label_applied_by_a_maintainer_accepts_an_outside_issue(self, mock_run: AsyncMock) -> None:
        mock_run.side_effect = [
            _shell_result(stdout=_labeled_by(("sova:accepted", "stranger"), ("bug", "x"), ("sova:accepted", "maint"))),
            _shell_result(stdout=_permission("triage")),
        ]

        check = await self.adapter.check_origin(
            _origin_task("NONE", labels=["sova:accepted"]), accept_label="sova:accepted"
        )

        assert check.trusted is True
        assert "maint" in check.reason
        assert "repos/user/repo/collaborators/maint/permission" in mock_run.call_args[0]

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

    async def test_the_label_applied_by_the_operator_needs_no_permission_read(self, mock_run: AsyncMock) -> None:
        mock_run.return_value = _shell_result(stdout=_labeled_by(("sova:accepted", "operator")))

        check = await self.adapter.check_origin(
            _origin_task("NONE", labels=["sova:accepted"]), accept_label="sova:accepted"
        )

        assert check.trusted is True
        assert mock_run.call_count == 1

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

    @pytest.mark.parametrize(
        "responses",
        [
            [_shell_result(returncode=1, stderr="boom")],
            [_shell_result(stdout=_labeled_by(("sova:accepted", "maint"))), _shell_result(returncode=1)],
        ],
        ids=["timeline_unreadable", "permission_unreadable"],
    )
    async def test_an_unreadable_origin_is_held_with_its_own_reason(self, mock_run: AsyncMock, responses: list) -> None:
        mock_run.side_effect = responses

        check = await self.adapter.check_origin(
            _origin_task("NONE", labels=["sova:accepted"]), accept_label="sova:accepted"
        )

        assert check.trusted is False
        assert "could not be read" in check.reason

    async def test_no_accept_label_configured_ignores_labels(self, mock_run: AsyncMock) -> None:
        check = await self.adapter.check_origin(_origin_task("NONE", labels=["sova:accepted"]), accept_label="")

        assert check.trusted is False
        mock_run.assert_not_called()


class TestTrackerOriginDefaults:
    async def test_a_tracker_without_an_origin_read_is_untrusted(self) -> None:
        check = await TaskAdapter.check_origin(AsyncMock(), Task(id="1", title="t"), accept_label="x")

        assert check.trusted is False

    async def test_jira_is_trusted(self) -> None:
        from sova.adapters.jira import JiraAdapter

        adapter = JiraAdapter(base_url="https://t.atlassian.net", email="e@x", api_token="t", project_key="TEST")

        check = await adapter.check_origin(Task(id="TEST-1", title="t"), accept_label="sova:accepted")

        assert check.trusted is True
