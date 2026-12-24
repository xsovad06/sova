"""Tests for issue state rollback on agent failure."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy.ext.asyncio import AsyncSession
from structlog.testing import capture_logs

from sova.adapters.base import AdapterError, TaskAdapter, TaskState
from sova.db.models import TaskRun
from sova.db.session import get_session

# Uses the shared per-worker in-memory DB, emptied before each test
# (see ``tests/conftest.py:reset_db_rows``).
pytestmark = pytest.mark.usefixtures("reset_db_rows")


@pytest.fixture
async def session() -> AsyncIterator[AsyncSession]:
    async with await get_session() as s:
        yield s


@pytest.fixture
async def mock_adapter():
    """Mock adapter with transition_state, and get_task reporting the in-progress state a development run sets."""
    adapter = MagicMock()
    adapter.transition_state = AsyncMock()
    adapter.get_task = AsyncMock(return_value=MagicMock(state=TaskState.IN_PROGRESS))
    # The base method, so the write goes through get_task and transition_state above.
    adapter.transition_state_if = partial(TaskAdapter.transition_state_if, adapter)
    return adapter


@pytest.fixture
async def mock_config(tmp_path):
    """Mock config loader."""
    config = MagicMock()
    config.github_repo = "user/repo"
    config.github_user = "testuser"
    return config


class TestRollbackIssueState:
    """Tests for rollback_issue_state helper."""

    async def test_rollback_developer_to_researched(self, session, mock_adapter, mock_config, tmp_path):
        """Developer role without PR restores the state the run moved the issue out of (researched here)."""
        from sova.runs.recovery import rollback_issue_state

        task_run = TaskRun(
            issue_number="42",
            role="developer",
            status="failed",
            pr_number=None,
            assessment_json={"prior_state": "researched"},
            started_at=datetime.now(timezone.utc),
        )
        session.add(task_run)
        await session.commit()

        with patch("sova.runs.recovery.load_config", return_value=mock_config):
            with patch("sova.adapters.create_adapter", return_value=mock_adapter):
                moved = await rollback_issue_state(task_run.id, tmp_path)

        mock_adapter.transition_state.assert_awaited_once_with("42", TaskState.RESEARCHED)
        assert moved is True

    @pytest.mark.parametrize("state", [TaskState.TRIAGED, TaskState.BACKLOG, TaskState.RESEARCHED])
    async def test_rollback_developer_leaves_a_state_it_is_no_longer_in(
        self, session, mock_adapter, mock_config, tmp_path, state
    ):
        """The tracker no longer shows in progress (something moved the issue since): nothing to undo."""
        from sova.runs.recovery import rollback_issue_state

        mock_adapter.get_task.return_value = MagicMock(state=state)
        task_run = TaskRun(
            issue_number="42",
            role="developer",
            status="failed",
            pr_number=None,
            assessment_json={"prior_state": "researched"},
            started_at=datetime.now(timezone.utc),
        )
        session.add(task_run)
        await session.commit()

        with patch("sova.runs.recovery.load_config", return_value=mock_config):
            with patch("sova.adapters.create_adapter", return_value=mock_adapter):
                moved = await rollback_issue_state(task_run.id, tmp_path)

        mock_adapter.transition_state.assert_not_awaited()
        assert moved is False

    @pytest.mark.parametrize(
        ("assessment", "why"),
        [
            ({"prior_state": "in_progress"}, "a recorded in-progress prior state is not one to restore"),
            ({"prior_state": "no-such-state"}, "an unrecognized prior state is not guessed at"),
        ],
    )
    async def test_rollback_developer_leaves_an_issue_the_run_never_moved(
        self, session, mock_adapter, mock_config, tmp_path, assessment, why
    ):
        """A Resume on an issue already in progress is a failed run whose tracker state reads in progress too, but
        this run never set it: its failure must not move the issue back to researched."""
        from sova.runs.recovery import rollback_issue_state

        task_run = TaskRun(
            issue_number="42",
            role="developer",
            status="failed",
            pr_number=None,
            assessment_json=assessment,
            started_at=datetime.now(timezone.utc),
        )
        session.add(task_run)
        await session.commit()

        with patch("sova.runs.recovery.load_config", return_value=mock_config):
            with patch("sova.adapters.create_adapter", return_value=mock_adapter):
                await rollback_issue_state(task_run.id, tmp_path)

        mock_adapter.transition_state.assert_not_awaited()

    @pytest.mark.parametrize(
        ("tracker_state", "surfaced"),
        [(TaskState.IN_PROGRESS, True), (TaskState.RESEARCHED, False)],
    )
    async def test_a_developer_run_with_no_recorded_state_leaves_the_issue_and_surfaces_a_stranded_one(
        self, session, mock_adapter, mock_config, tmp_path, tracker_state, surfaced
    ):
        """A run launched before the record existed (or whose state was unreadable at launch) is never guessed at:
        the issue is left alone, and when it reads in progress that is said in the feed, not only in a log."""
        from sova.runs.recovery import rollback_issue_state

        mock_adapter.get_task.return_value = MagicMock(state=tracker_state)
        task_run = TaskRun(
            issue_number="42",
            role="developer",
            status="failed",
            pr_number=None,
            assessment_json=None,
            started_at=datetime.now(timezone.utc),
        )
        session.add(task_run)
        await session.commit()

        with patch("sova.runs.recovery.load_config", return_value=mock_config):
            with patch("sova.adapters.create_adapter", return_value=mock_adapter):
                with patch("sova.work.feed.emit_safe") as emit:
                    await rollback_issue_state(task_run.id, tmp_path)

        mock_adapter.transition_state.assert_not_awaited()
        assert emit.called is surfaced

    async def test_rollback_restores_a_force_started_runs_triaged_prior_state(
        self, session, mock_adapter, mock_config, tmp_path
    ):
        """A force-started developer on a triaged issue moved it to in progress; its failure puts it back to
        triaged, not to researched (the #1418 promotion)."""
        from sova.runs.recovery import rollback_issue_state

        task_run = TaskRun(
            issue_number="42",
            role="developer",
            status="failed",
            pr_number=None,
            assessment_json={"prior_state": "triaged"},
            started_at=datetime.now(timezone.utc),
        )
        session.add(task_run)
        await session.commit()

        with patch("sova.runs.recovery.load_config", return_value=mock_config):
            with patch("sova.adapters.create_adapter", return_value=mock_adapter):
                await rollback_issue_state(task_run.id, tmp_path)

        mock_adapter.transition_state.assert_awaited_once_with("42", TaskState.TRIAGED)

    @pytest.mark.parametrize(
        ("role", "status", "pr_number"),
        [
            ("developer", "failed", None),
            ("developer", "stopped", 123),
            ("reviewer", "failed", 123),
            ("researcher", "interrupted", None),
            ("triage", "failed", None),
            ("command:address-pr", "stopped", 123),
            ("command:integrate-pr", "interrupted", 123),
        ],
    )
    @pytest.mark.parametrize(
        ("state", "label"),
        [
            (TaskState.HUMAN_ONLY, "agent:human-only"),
            (TaskState.NEEDS_SPEC, "agent:needs-spec"),
            (TaskState.ON_QA, "agent:on-qa"),
            (TaskState.DONE, ""),
        ],
    )
    async def test_a_protected_state_is_left_alone_whatever_the_role(
        self,
        session: AsyncSession,
        mock_adapter: MagicMock,
        mock_config: MagicMock,
        tmp_path: Path,
        role: str,
        status: str,
        pr_number: int | None,
        state: TaskState,
        label: str,
    ) -> None:
        """These states are a person's call or past review: a run that ended badly must not undo them (#1748)."""
        from sova.runs.recovery import rollback_issue_state

        mock_adapter.remove_label = AsyncMock()
        mock_adapter.get_task.return_value = MagicMock(state=state, labels=[label] if label else [])
        task_run = TaskRun(
            issue_number="42",
            role=role,
            status=status,
            pr_number=pr_number,
            assessment_json={"prior_state": "researched"},
            started_at=datetime.now(timezone.utc),
        )
        session.add(task_run)
        await session.commit()

        with patch("sova.runs.recovery.load_config", return_value=mock_config):
            with patch("sova.adapters.create_adapter", return_value=mock_adapter):
                moved = await rollback_issue_state(task_run.id, tmp_path)

        assert moved is False
        mock_adapter.transition_state.assert_not_awaited()
        mock_adapter.remove_label.assert_not_awaited()

    @pytest.mark.parametrize("answer", ["error", "sentinel", "hang"])
    async def test_an_unreadable_state_is_left_alone_and_logged(
        self,
        session: AsyncSession,
        mock_adapter: MagicMock,
        mock_config: MagicMock,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        answer: str,
    ) -> None:
        from sova.runs import recovery

        async def hang(_issue: str) -> None:
            await asyncio.sleep(60)

        monkeypatch.setattr(recovery, "_STATE_READ_RETRY_DELAY_S", 0)
        monkeypatch.setattr(recovery, "_STATE_READ_TIMEOUT_S", 0.01)
        if answer == "sentinel":
            mock_adapter.get_task.return_value = MagicMock(state=None, labels=[])
        else:
            mock_adapter.get_task.side_effect = RuntimeError("HTTP 502") if answer == "error" else hang
        task_run = TaskRun(
            issue_number="42", role="reviewer", status="failed", pr_number=123, started_at=datetime.now(timezone.utc)
        )
        session.add(task_run)
        await session.commit()

        with (
            patch("sova.runs.recovery.load_config", return_value=mock_config),
            patch("sova.adapters.create_adapter", return_value=mock_adapter),
            capture_logs() as logs,
        ):
            moved = await recovery.rollback_issue_state(task_run.id, tmp_path)

        assert moved is False
        mock_adapter.transition_state.assert_not_awaited()
        [skipped] = [e for e in logs if e["event"] == "rollback.skipped_state_unknown"]
        assert (skipped["log_level"], skipped["issue"], skipped["run_id"]) == ("warning", "42", task_run.id)

    async def test_rollback_developer_unreadable_state_is_retried_once_then_surfaced(
        self, session, mock_adapter, mock_config, tmp_path, monkeypatch
    ):
        """A tracker read failure is not "in progress": the read is retried once, then the rollback changes nothing
        and the stranded issue is surfaced as a feed event rather than only a log line."""
        from sova.runs import recovery as agent_recovery
        from sova.runs.recovery import rollback_issue_state

        monkeypatch.setattr(agent_recovery, "_STATE_READ_RETRY_DELAY_S", 0)
        mock_adapter.get_task.side_effect = RuntimeError("Failed to fetch issue #42")
        task_run = TaskRun(
            issue_number="42",
            role="developer",
            status="failed",
            pr_number=None,
            assessment_json={"prior_state": "researched"},
            started_at=datetime.now(timezone.utc),
        )
        session.add(task_run)
        await session.commit()

        with patch("sova.runs.recovery.load_config", return_value=mock_config):
            with patch("sova.adapters.create_adapter", return_value=mock_adapter):
                with patch("sova.work.feed.emit_safe") as emit:
                    await rollback_issue_state(task_run.id, tmp_path)

        mock_adapter.transition_state.assert_not_awaited()
        assert mock_adapter.get_task.await_count == 2, "read once, then once more"
        emit.assert_called_once()
        assert "#42" in emit.call_args.args[0]

    async def test_rollback_developer_recovers_when_the_retry_reads(
        self, session, mock_adapter, mock_config, tmp_path, monkeypatch
    ):
        from sova.runs import recovery as agent_recovery
        from sova.runs.recovery import rollback_issue_state

        monkeypatch.setattr(agent_recovery, "_STATE_READ_RETRY_DELAY_S", 0)
        in_progress = MagicMock(state=TaskState.IN_PROGRESS)
        mock_adapter.get_task.side_effect = [RuntimeError("blip"), in_progress, in_progress]
        task_run = TaskRun(
            issue_number="42",
            role="developer",
            status="failed",
            pr_number=None,
            assessment_json={"prior_state": "researched"},
            started_at=datetime.now(timezone.utc),
        )
        session.add(task_run)
        await session.commit()

        with patch("sova.runs.recovery.load_config", return_value=mock_config):
            with patch("sova.adapters.create_adapter", return_value=mock_adapter):
                await rollback_issue_state(task_run.id, tmp_path)

        mock_adapter.transition_state.assert_awaited_once_with("42", TaskState.RESEARCHED)

    async def test_rollback_developer_with_pr_to_in_review(self, session, mock_adapter, mock_config, tmp_path):
        """Developer role with PR rolls back to in_review."""
        from sova.runs.recovery import rollback_issue_state

        task_run = TaskRun(
            issue_number="42",
            role="developer",
            status="failed",
            pr_number=123,
            started_at=datetime.now(timezone.utc),
        )
        session.add(task_run)
        await session.commit()

        with patch("sova.runs.recovery.load_config", return_value=mock_config):
            with patch("sova.adapters.create_adapter", return_value=mock_adapter):
                await rollback_issue_state(task_run.id, tmp_path)

        mock_adapter.transition_state.assert_awaited_once_with("42", TaskState.IN_REVIEW)

    async def test_rollback_researcher_to_triaged(self, session, mock_adapter, mock_config, tmp_path):
        """Researcher role rolls back to triaged."""
        from sova.runs.recovery import rollback_issue_state

        task_run = TaskRun(
            issue_number="42",
            role="researcher",
            status="failed",
            started_at=datetime.now(timezone.utc),
        )
        session.add(task_run)
        await session.commit()

        with patch("sova.runs.recovery.load_config", return_value=mock_config):
            with patch("sova.adapters.create_adapter", return_value=mock_adapter):
                await rollback_issue_state(task_run.id, tmp_path)

        mock_adapter.transition_state.assert_awaited_once_with("42", TaskState.TRIAGED)

    async def test_rollback_reviewer_to_in_review(self, session, mock_adapter, mock_config, tmp_path):
        """Reviewer role rolls back to in_review."""
        from sova.runs.recovery import rollback_issue_state

        task_run = TaskRun(
            issue_number="42",
            role="reviewer",
            status="failed",
            pr_number=123,
            started_at=datetime.now(timezone.utc),
        )
        session.add(task_run)
        await session.commit()

        with patch("sova.runs.recovery.load_config", return_value=mock_config):
            with patch("sova.adapters.create_adapter", return_value=mock_adapter):
                await rollback_issue_state(task_run.id, tmp_path)

        mock_adapter.transition_state.assert_awaited_once_with("42", TaskState.IN_REVIEW)

    async def test_rollback_triage_removes_all_agent_labels(self, session, mock_adapter, mock_config, tmp_path):
        """Triage role removes all agent: labels instead of transitioning."""
        from sova.runs.recovery import rollback_issue_state

        task_run = TaskRun(
            issue_number="42",
            role="triage",
            status="failed",
            started_at=datetime.now(timezone.utc),
        )
        session.add(task_run)
        await session.commit()

        mock_adapter.remove_label = AsyncMock()
        mock_adapter.get_task = AsyncMock(
            return_value=MagicMock(
                state=TaskState.TRIAGED, labels=["agent:triaged", "type:feature", "agent:in-progress"]
            )
        )

        with patch("sova.runs.recovery.load_config", return_value=mock_config):
            with patch("sova.adapters.create_adapter", return_value=mock_adapter):
                await rollback_issue_state(task_run.id, tmp_path)

        assert mock_adapter.transition_state.call_count == 0
        assert mock_adapter.remove_label.call_count == 2
        mock_adapter.remove_label.assert_any_call("42", "agent:triaged")
        mock_adapter.remove_label.assert_any_call("42", "agent:in-progress")

    @pytest.mark.parametrize(
        ("labels", "remove_effect", "moved"),
        [
            pytest.param(["type:feature"], None, False, id="nothing-to-remove"),
            pytest.param(["agent:triaged", "agent:ready"], None, True, id="all-removed"),
            pytest.param(["agent:triaged", "agent:ready"], [None, RuntimeError("HTTP 502")], False, id="partial"),
            pytest.param(["agent:triaged"], [RuntimeError("HTTP 502")], False, id="none-removed"),
        ],
    )
    async def test_rollback_triage_reports_whether_it_moved_the_issue(
        self,
        session: AsyncSession,
        mock_adapter: MagicMock,
        mock_config: MagicMock,
        tmp_path: Path,
        labels: list[str],
        remove_effect: list | None,
        moved: bool,
    ) -> None:
        from sova.runs.recovery import rollback_issue_state

        task_run = TaskRun(issue_number="42", role="triage", status="failed", started_at=datetime.now(timezone.utc))
        session.add(task_run)
        await session.commit()
        mock_adapter.remove_label = AsyncMock(side_effect=remove_effect)
        mock_adapter.get_task = AsyncMock(return_value=MagicMock(state=TaskState.TRIAGED, labels=labels))

        with patch("sova.runs.recovery.load_config", return_value=mock_config):
            with patch("sova.adapters.create_adapter", return_value=mock_adapter):
                assert await rollback_issue_state(task_run.id, tmp_path) is moved

    @pytest.mark.parametrize(
        ("state", "removed", "kept"),
        [
            (TaskState.TRIAGED, "agent:ready", "agent:on-hold"),
            (TaskState.IN_PROGRESS, "agent:in-progress", "agent:needs-spec"),
        ],
    )
    async def test_rollback_triage_keeps_a_persons_label(
        self,
        session: AsyncSession,
        mock_adapter: MagicMock,
        mock_config: MagicMock,
        tmp_path: Path,
        state: TaskState,
        removed: str,
        kept: str,
    ) -> None:
        """Both say a person has to act first, so a failed triage run must not lift them."""
        from sova.runs.recovery import rollback_issue_state

        task_run = TaskRun(
            issue_number="42",
            role="triage",
            status="failed",
            started_at=datetime.now(timezone.utc),
        )
        session.add(task_run)
        await session.commit()

        mock_adapter.remove_label = AsyncMock()
        mock_adapter.get_task = AsyncMock(return_value=MagicMock(state=state, labels=[removed, kept]))

        with patch("sova.runs.recovery.load_config", return_value=mock_config):
            with patch("sova.adapters.create_adapter", return_value=mock_adapter):
                await rollback_issue_state(task_run.id, tmp_path)

        mock_adapter.remove_label.assert_awaited_once_with("42", removed)

    @pytest.mark.parametrize(
        ("role", "pr_number", "state", "target"),
        [
            ("developer", None, TaskState.IN_PROGRESS, TaskState.NEEDS_SPEC),
            ("command:address-pr", 123, TaskState.IN_PROGRESS, TaskState.NEEDS_SPEC),
            ("researcher", None, TaskState.IN_PROGRESS, TaskState.NEEDS_SPEC),
            ("developer", 123, TaskState.IN_REVIEW, None),
            ("reviewer", 123, TaskState.IN_REVIEW, None),
        ],
    )
    async def test_a_needs_spec_label_the_state_hides_is_kept(
        self,
        session: AsyncSession,
        mock_adapter: MagicMock,
        mock_config: MagicMock,
        tmp_path: Path,
        role: str,
        pr_number: int | None,
        state: TaskState,
        target: TaskState | None,
    ) -> None:
        """Added during a run, the label is outranked by the state. A left-over in-progress would stay stuck: the
        supervisor's stale reset goes through this same rollback."""
        from sova.runs.recovery import rollback_issue_state

        hiding = f"agent:{state.value.replace('_', '-')}"
        mock_adapter.get_task.return_value = MagicMock(state=state, labels=[hiding, "agent:needs-spec"])
        task_run = TaskRun(
            issue_number="42",
            role=role,
            status="failed",
            pr_number=pr_number,
            assessment_json={"prior_state": "researched"},
            started_at=datetime.now(timezone.utc),
        )
        session.add(task_run)
        await session.commit()

        with patch("sova.runs.recovery.load_config", return_value=mock_config):
            with patch("sova.adapters.create_adapter", return_value=mock_adapter):
                moved = await rollback_issue_state(task_run.id, tmp_path)

        assert moved is (target is not None)
        assert [c.args for c in mock_adapter.transition_state.await_args_list] == ([("42", target)] if target else [])

    @pytest.mark.parametrize(
        ("protected", "label"),
        [(TaskState.HUMAN_ONLY, "agent:human-only"), (TaskState.NEEDS_SPEC, "agent:needs-spec")],
    )
    async def test_rollback_triage_leaves_a_state_set_after_its_first_read(
        self,
        session: AsyncSession,
        mock_adapter: MagicMock,
        mock_config: MagicMock,
        tmp_path: Path,
        protected: TaskState,
        label: str,
    ) -> None:
        """The label removal reads the issue again, so a protected state set in between keeps every label."""
        from sova.runs.recovery import rollback_issue_state

        task_run = TaskRun(issue_number="42", role="triage", status="failed", started_at=datetime.now(timezone.utc))
        session.add(task_run)
        await session.commit()

        mock_adapter.remove_label = AsyncMock()
        mock_adapter.get_task = AsyncMock(
            side_effect=[
                MagicMock(state=TaskState.TRIAGED, labels=["agent:triaged"]),
                MagicMock(state=protected, labels=[label]),
            ]
        )

        with patch("sova.runs.recovery.load_config", return_value=mock_config):
            with patch("sova.adapters.create_adapter", return_value=mock_adapter):
                assert await rollback_issue_state(task_run.id, tmp_path) is False

        assert mock_adapter.get_task.await_count == 2
        mock_adapter.remove_label.assert_not_awaited()

    async def test_rollback_command_integrate_pr(self, session, mock_adapter, mock_config, tmp_path):
        """Command integrate-pr rolls back to in_review."""
        from sova.runs.recovery import rollback_issue_state

        task_run = TaskRun(
            issue_number="42",
            role="command:integrate-pr",
            status="failed",
            pr_number=123,
            started_at=datetime.now(timezone.utc),
        )
        session.add(task_run)
        await session.commit()

        with patch("sova.runs.recovery.load_config", return_value=mock_config):
            with patch("sova.adapters.create_adapter", return_value=mock_adapter):
                await rollback_issue_state(task_run.id, tmp_path)

        mock_adapter.transition_state.assert_awaited_once_with("42", TaskState.IN_REVIEW)

    async def test_rollback_command_address_pr(self, session, mock_adapter, mock_config, tmp_path):
        """Command address-pr rolls back to in_review."""
        from sova.runs.recovery import rollback_issue_state

        task_run = TaskRun(
            issue_number="42",
            role="command:address-pr",
            status="failed",
            pr_number=123,
            started_at=datetime.now(timezone.utc),
        )
        session.add(task_run)
        await session.commit()

        with patch("sova.runs.recovery.load_config", return_value=mock_config):
            with patch("sova.adapters.create_adapter", return_value=mock_adapter):
                await rollback_issue_state(task_run.id, tmp_path)

        mock_adapter.transition_state.assert_awaited_once_with("42", TaskState.IN_REVIEW)

    async def test_rollback_skips_when_concurrent_run_exists(self, session, mock_adapter, mock_config, tmp_path):
        """Rollback skips when another non-terminal run exists for the same issue."""
        from sova.runs.recovery import rollback_issue_state

        task_run1 = TaskRun(
            issue_number="42",
            role="developer",
            status="failed",
            started_at=datetime.now(timezone.utc),
        )
        task_run2 = TaskRun(
            issue_number="42",
            role="developer",
            status="running",
            started_at=datetime.now(timezone.utc),
        )
        session.add_all([task_run1, task_run2])
        await session.commit()

        with patch("sova.runs.recovery.load_config", return_value=mock_config):
            with patch("sova.adapters.create_adapter", return_value=mock_adapter):
                await rollback_issue_state(task_run1.id, tmp_path)

        mock_adapter.transition_state.assert_not_called()

    async def test_rollback_skips_when_issue_number_missing(self, session, mock_adapter, mock_config, tmp_path):
        """Rollback logs and skips when issue_number is None."""
        from sova.runs.recovery import rollback_issue_state

        task_run = TaskRun(
            issue_number=None,
            role="developer",
            status="failed",
            started_at=datetime.now(timezone.utc),
        )
        session.add(task_run)
        await session.commit()

        with patch("sova.runs.recovery.load_config", return_value=mock_config):
            with patch("sova.adapters.create_adapter", return_value=mock_adapter):
                await rollback_issue_state(task_run.id, tmp_path)

        mock_adapter.transition_state.assert_not_called()

    @pytest.mark.parametrize(
        ("role", "pr_number", "first_labels", "changed_to", "labels"),
        [
            ("reviewer", None, [], TaskState.HUMAN_ONLY, []),
            ("developer", 88, [], TaskState.ON_QA, []),
            ("developer", None, [], TaskState.IN_REVIEW, []),
            ("developer", None, [], TaskState.IN_PROGRESS, ["agent:in-progress", "agent:needs-spec"]),
            ("reviewer", None, ["agent:needs-spec"], TaskState.IN_PROGRESS, ["agent:in-progress"]),
        ],
    )
    async def test_rollback_leaves_a_state_set_after_its_first_read(
        self, session, mock_adapter, mock_config, tmp_path, role, pr_number, first_labels, changed_to, labels
    ):
        """The write checks the issue again, so a label set between the two reads stays."""
        from sova.runs.recovery import rollback_issue_state

        task_run = TaskRun(
            issue_number="42",
            role=role,
            pr_number=pr_number,
            status="failed",
            assessment_json={"prior_state": "researched"},
            started_at=datetime.now(timezone.utc),
        )
        session.add(task_run)
        await session.commit()
        mock_adapter.get_task.side_effect = [
            MagicMock(state=TaskState.IN_PROGRESS, labels=first_labels),
            MagicMock(state=changed_to, labels=labels),
        ]

        with patch("sova.runs.recovery.load_config", return_value=mock_config):
            with patch("sova.adapters.create_adapter", return_value=mock_adapter):
                with patch("sova.runs.recovery.hooks.emit_feed") as emit_feed:
                    assert await rollback_issue_state(task_run.id, tmp_path) is False

        assert emit_feed.called is (changed_to is TaskState.IN_PROGRESS)

        assert mock_adapter.get_task.await_count == 2
        mock_adapter.transition_state.assert_not_awaited()

    async def test_rollback_keeps_a_needs_spec_issue_moved_to_review_before_the_write(
        self, session, mock_adapter, mock_config, tmp_path
    ):
        from sova.runs.recovery import rollback_issue_state

        task_run = TaskRun(issue_number="42", role="reviewer", status="failed", started_at=datetime.now(timezone.utc))
        session.add(task_run)
        await session.commit()
        mock_adapter.get_task.side_effect = [
            MagicMock(state=TaskState.IN_PROGRESS, labels=["agent:needs-spec"]),
            MagicMock(state=TaskState.IN_REVIEW, labels=["agent:needs-spec"]),
        ]

        with patch("sova.runs.recovery.load_config", return_value=mock_config):
            with patch("sova.adapters.create_adapter", return_value=mock_adapter):
                assert await rollback_issue_state(task_run.id, tmp_path) is False

        mock_adapter.transition_state.assert_not_awaited()

    async def test_a_failed_write_surfaces_the_stranded_issue(self, session, mock_adapter, mock_config, tmp_path):
        from sova.runs.recovery import rollback_issue_state

        task_run = TaskRun(issue_number="42", role="researcher", status="failed", started_at=datetime.now(timezone.utc))
        session.add(task_run)
        await session.commit()
        mock_adapter.get_task.return_value = MagicMock(state=TaskState.IN_PROGRESS, labels=[])
        mock_adapter.transition_state.side_effect = AdapterError("write refused")

        with patch("sova.runs.recovery.load_config", return_value=mock_config):
            with patch("sova.adapters.create_adapter", return_value=mock_adapter):
                with patch("sova.runs.recovery._emit_rollback_stranded_event") as stranded:
                    assert await rollback_issue_state(task_run.id, tmp_path) is False

        stranded.assert_called_once_with(task_run.id, "42", "the tracker state could not be written")

    async def test_rollback_is_non_fatal_on_api_error(self, session, mock_adapter, mock_config, tmp_path):
        """Rollback logs and continues on GitHub API error."""
        from sova.runs.recovery import rollback_issue_state

        task_run = TaskRun(
            issue_number="42",
            role="developer",
            status="failed",
            assessment_json={"prior_state": "researched"},
            started_at=datetime.now(timezone.utc),
        )
        session.add(task_run)
        await session.commit()

        mock_adapter.transition_state.side_effect = Exception("API rate limit exceeded")

        with patch("sova.runs.recovery.load_config", return_value=mock_config):
            with patch("sova.adapters.create_adapter", return_value=mock_adapter):
                with patch("sova.runs.recovery.log") as mock_log:
                    await rollback_issue_state(task_run.id, tmp_path)

        mock_adapter.transition_state.assert_awaited_once()
        mock_log.warning.assert_called_once_with("rollback.failed", run_id=task_run.id, exc_info=True)


class TestTransitionToInProgress:
    """`_transition_to_in_progress` only moves the label: the state to restore is recorded with the run at launch."""

    async def _run(self, mock_adapter, mock_config, tmp_path) -> None:
        from sova.runs.validation import _transition_to_in_progress

        with patch("sova.runs.validation.load_config", return_value=mock_config):
            with patch("sova.adapters.create_adapter", return_value=mock_adapter):
                await _transition_to_in_progress("42", tmp_path)

    async def test_the_issue_is_moved_to_in_progress_without_reading_its_state(
        self, mock_adapter, mock_config, tmp_path
    ):
        mock_adapter.get_state = AsyncMock(side_effect=AssertionError("the state is recorded at launch"))

        await self._run(mock_adapter, mock_config, tmp_path)

        mock_adapter.transition_state.assert_awaited_once_with("42", TaskState.IN_PROGRESS)
        mock_adapter.get_state.assert_not_awaited()

    async def test_a_tracker_failure_is_swallowed(self, mock_adapter, mock_config, tmp_path):
        mock_adapter.transition_state = AsyncMock(side_effect=RuntimeError("tracker down"))

        await self._run(mock_adapter, mock_config, tmp_path)

        mock_adapter.transition_state.assert_awaited_once_with("42", TaskState.IN_PROGRESS)
