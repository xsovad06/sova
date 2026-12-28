"""Tests for merge queue monitor and merge queue entry management."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy.exc import SQLAlchemyError
from structlog.testing import capture_logs

from sova.adapters.github import GitHubAdapter
from sova.config.models import IntegrationConfig, NotificationConfig
from sova.dashboard.services.merge_queue_monitor import (
    MergeQueueMonitor,
    _load_queued_entries,
    _update_entry_status,
    create_monitors_for_merge_queue,
)
from sova.db.models import MergeQueueEntry
from sova.db.session import get_session
from sova.git.merge import MergeQueueStatus
from sova.ipc.notifications import NotificationKind
from sova.runs.merge_queue import create_merge_queue_entry
from sova.utils.shell import ShellResult

# Uses the shared per-worker in-memory DB, emptied before each test
# (see ``tests/conftest.py:reset_db_rows``).
pytestmark = pytest.mark.usefixtures("reset_db_rows")


@pytest.fixture
def project_dir(tmp_path: Path) -> Path:
    worktree_dir = tmp_path / ".claude" / "worktrees"
    worktree_dir.mkdir(parents=True)
    return tmp_path


def _make_monitor(project_dir: Path, **overrides: object) -> MergeQueueMonitor:
    defaults = {
        "project_dir": project_dir,
        "repo": "owner/repo",
        "github_user": "testuser",
        "integration_config": IntegrationConfig(merge_queue_poll_interval=1),
        "notification_config": NotificationConfig(desktop=True),
    }
    defaults.update(overrides)
    return MergeQueueMonitor(**defaults)


def _make_entry(**overrides: object) -> dict:
    defaults: dict = {
        "id": 1,
        "pr_number": 42,
        "repo": "owner/repo",
        "github_user": "user1",
        "issue_number": "10",
        "branch_name": "feat/test",
        "enqueued_at": datetime.now(timezone.utc),
    }
    defaults.update(overrides)
    return defaults


# ---------------------------------------------------------------------------
# create_merge_queue_entry
# ---------------------------------------------------------------------------


class TestCreateMergeQueueEntry:
    @pytest.mark.asyncio
    async def test_creates_entry(self, project_dir: Path) -> None:
        entry_id = await create_merge_queue_entry(
            pr_number=42,
            repo="owner/repo",
            project_dir=project_dir,
            issue_number="10",
            task_run_id=None,
            github_user="user1",
            branch_name="feat/test",
        )
        assert entry_id is not None

        entries = await _load_queued_entries(project_dir)
        assert len(entries) == 1
        assert entries[0]["pr_number"] == 42
        assert entries[0]["repo"] == "owner/repo"
        assert entries[0]["issue_number"] == "10"
        assert entries[0]["github_user"] == "user1"
        assert entries[0]["branch_name"] == "feat/test"

    @pytest.mark.asyncio
    async def test_duplicate_returns_none(self, project_dir: Path) -> None:
        first = await create_merge_queue_entry(
            pr_number=42,
            repo="owner/repo",
            project_dir=project_dir,
        )
        assert first is not None

        second = await create_merge_queue_entry(
            pr_number=42,
            repo="owner/repo",
            project_dir=project_dir,
        )
        assert second is None

        entries = await _load_queued_entries(project_dir)
        assert len(entries) == 1

    @pytest.mark.asyncio
    async def test_different_pr_creates_separate_entries(self, project_dir: Path) -> None:
        await create_merge_queue_entry(pr_number=42, repo="owner/repo", project_dir=project_dir)
        await create_merge_queue_entry(pr_number=43, repo="owner/repo", project_dir=project_dir)

        entries = await _load_queued_entries(project_dir)
        assert len(entries) == 2


# ---------------------------------------------------------------------------
# _load_queued_entries / _update_entry_status
# ---------------------------------------------------------------------------


class TestLoadAndUpdateEntries:
    @pytest.mark.asyncio
    async def test_empty_db_returns_empty(self, project_dir: Path) -> None:
        entries = await _load_queued_entries(project_dir)
        assert entries == []

    @pytest.mark.asyncio
    async def test_update_status_changes_entry(self, project_dir: Path) -> None:
        entry_id = await create_merge_queue_entry(
            pr_number=42,
            repo="owner/repo",
            project_dir=project_dir,
        )
        assert entry_id is not None

        assert await _update_entry_status(entry_id, "merged", project_dir) is True

        entries = await _load_queued_entries(project_dir)
        assert len(entries) == 0

        async with await get_session(project_dir=project_dir) as session:
            from sqlalchemy import select

            result = await session.execute(select(MergeQueueEntry).where(MergeQueueEntry.id == entry_id))
            e = result.scalars().first()
            assert e is not None
            assert e.status == "merged"
            assert e.resolved_at is not None

    @pytest.mark.asyncio
    async def test_update_nonexistent_entry_is_noop(self, project_dir: Path) -> None:
        assert await _update_entry_status(9999, "merged", project_dir) is True

        async with await get_session(project_dir=project_dir) as session:
            from sqlalchemy import select

            result = await session.execute(select(MergeQueueEntry))
            assert result.scalars().all() == []


# ---------------------------------------------------------------------------
# MergeQueueMonitor._poll_cycle
# ---------------------------------------------------------------------------


class TestPollCycle:
    @pytest.mark.asyncio
    async def test_skips_when_rate_limited(self, project_dir: Path) -> None:
        monitor = _make_monitor(project_dir)

        tracker = MagicMock()
        tracker.should_skip.return_value = True
        with patch(
            "sova.supervisor.github_quota.get_github_quota_tracker",
            return_value=tracker,
        ):
            assert await monitor._poll_cycle() is True

        tracker.should_skip.assert_called_once()

    @pytest.mark.asyncio
    async def test_noop_when_no_entries(self, project_dir: Path) -> None:
        monitor = _make_monitor(project_dir)

        tracker = MagicMock()
        tracker.should_skip.return_value = False
        with (
            patch(
                "sova.supervisor.github_quota.get_github_quota_tracker",
                return_value=tracker,
            ),
            patch.object(monitor, "_check_entry", new_callable=AsyncMock) as mock_check,
        ):
            assert await monitor._poll_cycle() is True

        tracker.should_skip.assert_called_once()
        mock_check.assert_not_awaited()

    @pytest.mark.parametrize("failing", ["read", "check"])
    async def test_a_failed_read_or_check_fails_the_pass(self, project_dir: Path, failing: str) -> None:
        """Both are swallowed so the loop goes on; the pass must not read as a good one with nothing to do."""
        monitor = _make_monitor(project_dir)
        entries = [{"id": 1, "pr_number": 1}, {"id": 2, "pr_number": 2}]
        load = AsyncMock(return_value=None if failing == "read" else entries)
        check = AsyncMock(side_effect=[RuntimeError("boom"), True])
        with (
            patch("sova.supervisor.github_quota.get_github_quota_tracker") as tracker,
            patch("sova.dashboard.services.merge_queue_monitor._load_queued_entries", load),
            patch.object(monitor, "_check_entry", check),
        ):
            tracker.return_value.should_skip.return_value = False
            assert await monitor._poll_cycle() is False

        assert check.await_count == (0 if failing == "read" else 2)

    @pytest.mark.asyncio
    async def test_calls_check_entry_for_each(self, project_dir: Path) -> None:
        await create_merge_queue_entry(pr_number=1, repo="owner/repo", project_dir=project_dir)
        await create_merge_queue_entry(pr_number=2, repo="owner/repo", project_dir=project_dir)

        monitor = _make_monitor(project_dir)

        tracker = MagicMock()
        tracker.should_skip.return_value = False

        with (
            patch(
                "sova.supervisor.github_quota.get_github_quota_tracker",
                return_value=tracker,
            ),
            patch.object(monitor, "_check_entry", new_callable=AsyncMock) as mock_check,
        ):
            await monitor._poll_cycle()

        assert mock_check.call_count == 2


# ---------------------------------------------------------------------------
# MergeQueueMonitor._check_entry
# ---------------------------------------------------------------------------


class TestCheckEntry:
    @pytest.mark.asyncio
    async def test_merged_triggers_handle_merged(self, project_dir: Path) -> None:
        monitor = _make_monitor(project_dir)
        entry = {
            "id": 1,
            "pr_number": 42,
            "repo": "owner/repo",
            "github_user": "user1",
            "issue_number": "10",
            "branch_name": "feat/test",
            "enqueued_at": datetime.now(timezone.utc),
        }

        merged_status = MergeQueueStatus(in_queue=False, state="MERGED", position=None, estimated_time="")
        with (
            patch("sova.git.merge.get_merge_queue_status", new_callable=AsyncMock, return_value=merged_status),
            patch.object(monitor, "_handle_merged", new_callable=AsyncMock) as mock_merged,
        ):
            await monitor._check_entry(entry)

        mock_merged.assert_called_once_with(entry)

    @pytest.mark.asyncio
    async def test_failed_triggers_handle_ejected(self, project_dir: Path) -> None:
        monitor = _make_monitor(project_dir)
        entry = {
            "id": 1,
            "pr_number": 42,
            "repo": "owner/repo",
            "github_user": "user1",
            "issue_number": "10",
            "branch_name": "feat/test",
            "enqueued_at": datetime.now(timezone.utc),
        }

        failed_status = MergeQueueStatus(in_queue=True, state="UNMERGEABLE", position=2, estimated_time="")
        with (
            patch("sova.git.merge.get_merge_queue_status", new_callable=AsyncMock, return_value=failed_status),
            patch.object(monitor, "_handle_ejected", new_callable=AsyncMock) as mock_ejected,
        ):
            await monitor._check_entry(entry)

        mock_ejected.assert_called_once_with(entry, "UNMERGEABLE")

    @pytest.mark.asyncio
    async def test_timeout_triggers_handle_timeout(self, project_dir: Path) -> None:
        monitor = _make_monitor(
            project_dir,
            integration_config=IntegrationConfig(merge_queue_timeout=10, merge_queue_poll_interval=1),
        )
        entry = {
            "id": 1,
            "pr_number": 42,
            "repo": "owner/repo",
            "github_user": "user1",
            "issue_number": "10",
            "branch_name": "feat/test",
            "enqueued_at": datetime.now(timezone.utc) - timedelta(seconds=20),
        }

        queued_status = MergeQueueStatus(in_queue=True, state="QUEUED", position=3, estimated_time="5m")
        with (
            patch("sova.git.merge.get_merge_queue_status", new_callable=AsyncMock, return_value=queued_status),
            patch.object(monitor, "_handle_timeout", new_callable=AsyncMock) as mock_timeout,
        ):
            await monitor._check_entry(entry)

        mock_timeout.assert_called_once_with(entry)

    @pytest.mark.asyncio
    async def test_still_queued_does_not_act(self, project_dir: Path) -> None:
        monitor = _make_monitor(
            project_dir,
            integration_config=IntegrationConfig(merge_queue_timeout=3600, merge_queue_poll_interval=1),
        )
        entry = {
            "id": 1,
            "pr_number": 42,
            "repo": "owner/repo",
            "github_user": "user1",
            "issue_number": "10",
            "branch_name": "feat/test",
            "enqueued_at": datetime.now(timezone.utc),
        }

        queued_status = MergeQueueStatus(in_queue=True, state="QUEUED", position=1, estimated_time="2m")
        with (
            patch("sova.git.merge.get_merge_queue_status", new_callable=AsyncMock, return_value=queued_status),
            patch.object(monitor, "_handle_merged", new_callable=AsyncMock) as mock_merged,
            patch.object(monitor, "_handle_ejected", new_callable=AsyncMock) as mock_ejected,
            patch.object(monitor, "_handle_timeout", new_callable=AsyncMock) as mock_timeout,
        ):
            assert await monitor._check_entry(entry) is True

        mock_merged.assert_not_called()
        mock_ejected.assert_not_called()
        mock_timeout.assert_not_called()

    @pytest.mark.parametrize(("waited_s", "timed_out"), [(5, False), (20, True)])
    async def test_a_naive_enqueue_time_is_read_as_utc(self, project_dir: Path, waited_s: int, timed_out: bool) -> None:
        """SQLite returns the column without a timezone; the wait must still count from UTC."""
        monitor = _make_monitor(project_dir, integration_config=IntegrationConfig(merge_queue_timeout=10))
        enqueued_at = (datetime.now(timezone.utc) - timedelta(seconds=waited_s)).replace(tzinfo=None)
        entry = _make_entry(enqueued_at=enqueued_at)
        queued = MergeQueueStatus(in_queue=True, state="QUEUED", position=None, estimated_time="")
        with (
            patch("sova.git.merge.get_merge_queue_status", new_callable=AsyncMock, return_value=queued),
            patch.object(monitor, "_handle_timeout", new_callable=AsyncMock) as mock_timeout,
        ):
            assert await monitor._check_entry(entry) is True

        assert mock_timeout.await_count == int(timed_out)

    async def test_an_unreadable_queue_status_fails_the_pass(self, project_dir: Path) -> None:
        """GitHub not answering reads as "still queued", so nothing is ejected, but the entry was not checked."""
        monitor = _make_monitor(project_dir, integration_config=IntegrationConfig(merge_queue_timeout=3600))
        load = AsyncMock(return_value=[_make_entry(id=1), _make_entry(id=2)])
        failed = ShellResult(returncode=1, stdout="", stderr="HTTP 401")
        answered = ShellResult(
            returncode=0,
            stdout=json.dumps({"data": {"repository": {"pullRequest": {"mergeQueueEntry": {"state": "QUEUED"}}}}}),
            stderr="",
        )
        with (
            patch("sova.supervisor.github_quota.get_github_quota_tracker") as tracker,
            patch("sova.dashboard.services.merge_queue_monitor._load_queued_entries", load),
            patch("sova.git.merge.resolve_gh_env", new=AsyncMock(return_value={})),
            patch("sova.git.merge.run", new=AsyncMock(side_effect=[failed, answered, answered, answered])),
        ):
            tracker.return_value.should_skip.return_value = False
            assert await monitor._poll_cycle() is False
            assert await monitor._poll_cycle() is True

    @pytest.mark.parametrize(
        ("state", "waited_s"),
        [("MERGED", 0), ("UNMERGEABLE", 0), ("NOT_QUEUED", 0), ("QUEUED", 20)],
        ids=["merged", "ejected", "left-the-queue", "timeout"],
    )
    async def test_an_outcome_that_cannot_be_saved_fails_the_pass(
        self, project_dir: Path, state: str, waited_s: int
    ) -> None:
        """The entry stays queued and is handled again, so the pass must not count as a good one."""
        monitor = _make_monitor(project_dir, integration_config=IntegrationConfig(merge_queue_timeout=10))
        entry = _make_entry(enqueued_at=datetime.now(timezone.utc) - timedelta(seconds=waited_s))
        status = MergeQueueStatus(in_queue=state == "QUEUED", state=state, position=None, estimated_time="")
        module = "sova.dashboard.services.merge_queue_monitor"
        with (
            patch("sova.supervisor.github_quota.get_github_quota_tracker") as tracker,
            patch(f"{module}._load_queued_entries", AsyncMock(return_value=[entry])),
            patch(f"{module}.get_session", AsyncMock(side_effect=SQLAlchemyError("database is locked"))) as write,
            patch("sova.git.merge.get_merge_queue_status", AsyncMock(return_value=status)),
            patch("sova.git.merge.delete_remote_branch", AsyncMock()),
            patch("sova.work.feed.emit_safe"),
            patch.object(monitor, "_check_pr_merged_directly", AsyncMock(return_value=False)),
            patch.object(monitor, "_transition_issue_state", AsyncMock(return_value=[])),
            patch.object(monitor, "_notify"),
        ):
            tracker.return_value.should_skip.return_value = False
            assert await monitor._poll_cycle() is False

        write.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_not_queued_merged_directly(self, project_dir: Path) -> None:
        monitor = _make_monitor(project_dir)
        entry = _make_entry()

        not_queued = MergeQueueStatus(in_queue=False, state="NOT_QUEUED", position=None, estimated_time="")
        with (
            patch("sova.git.merge.get_merge_queue_status", new_callable=AsyncMock, return_value=not_queued),
            patch.object(monitor, "_check_pr_merged_directly", new_callable=AsyncMock, return_value=True),
            patch.object(monitor, "_handle_merged", new_callable=AsyncMock) as mock_merged,
            patch.object(monitor, "_handle_ejected", new_callable=AsyncMock) as mock_ejected,
        ):
            await monitor._check_entry(entry)

        mock_merged.assert_called_once_with(entry)
        mock_ejected.assert_not_called()

    @pytest.mark.asyncio
    async def test_not_queued_not_merged_triggers_ejected(self, project_dir: Path) -> None:
        monitor = _make_monitor(project_dir)
        entry = _make_entry()

        not_queued = MergeQueueStatus(in_queue=False, state="NOT_QUEUED", position=None, estimated_time="")
        with (
            patch("sova.git.merge.get_merge_queue_status", new_callable=AsyncMock, return_value=not_queued),
            patch.object(monitor, "_check_pr_merged_directly", new_callable=AsyncMock, return_value=False),
            patch.object(monitor, "_handle_merged", new_callable=AsyncMock) as mock_merged,
            patch.object(monitor, "_handle_ejected", new_callable=AsyncMock) as mock_ejected,
        ):
            await monitor._check_entry(entry)

        mock_ejected.assert_called_once_with(entry, "NOT_QUEUED")
        mock_merged.assert_not_called()


# ---------------------------------------------------------------------------
# MergeQueueMonitor._handle_merged
# ---------------------------------------------------------------------------


class TestHandleMerged:
    @pytest.mark.asyncio
    async def test_deletes_branch_and_transitions_issue(self, project_dir: Path) -> None:
        entry_id = await create_merge_queue_entry(
            pr_number=42,
            repo="owner/repo",
            project_dir=project_dir,
            issue_number="10",
            branch_name="feat/test",
            github_user="user1",
        )
        assert entry_id is not None

        entries = await _load_queued_entries(project_dir)
        entry = entries[0]

        monitor = _make_monitor(project_dir)

        with (
            patch("sova.git.merge.delete_remote_branch", new_callable=AsyncMock) as mock_delete,
            patch.object(monitor, "_transition_issue_state", new_callable=AsyncMock) as mock_transition,
            patch.object(monitor, "_cleanup_local_worktree", new_callable=AsyncMock) as mock_cleanup,
            patch("sova.work.feed.emit_safe") as mock_emit,
            patch.object(monitor, "_notify"),
        ):
            await monitor._handle_merged(entry)

        mock_delete.assert_called_once_with("feat/test", repo="owner/repo", github_user="user1")
        mock_transition.assert_called_once_with(42, "10", "owner/repo", "user1")
        mock_cleanup.assert_called_once()
        mock_emit.assert_called_once()

        resolved_entries = await _load_queued_entries(project_dir)
        assert len(resolved_entries) == 0

    @pytest.mark.asyncio
    async def test_no_branch_skips_delete(self, project_dir: Path) -> None:
        await create_merge_queue_entry(
            pr_number=42,
            repo="owner/repo",
            project_dir=project_dir,
            issue_number="10",
        )
        entries = await _load_queued_entries(project_dir)
        entry = entries[0]

        monitor = _make_monitor(project_dir)

        with (
            patch("sova.git.merge.delete_remote_branch", new_callable=AsyncMock) as mock_delete,
            patch.object(monitor, "_transition_issue_state", new_callable=AsyncMock),
            patch.object(monitor, "_cleanup_local_worktree", new_callable=AsyncMock),
            patch("sova.work.feed.emit_safe"),
            patch.object(monitor, "_notify"),
        ):
            await monitor._handle_merged(entry)

        mock_delete.assert_not_called()

    @pytest.mark.asyncio
    async def test_no_entry_issue_still_transitions_from_the_pr(self, project_dir: Path) -> None:
        """On GitHub the PR body names the issues, so an entry without one still gets them handled."""
        await create_merge_queue_entry(
            pr_number=42,
            repo="owner/repo",
            project_dir=project_dir,
            branch_name="feat/test",
        )
        entries = await _load_queued_entries(project_dir)
        entry = entries[0]

        monitor = _make_monitor(project_dir)

        with (
            patch("sova.git.merge.delete_remote_branch", new_callable=AsyncMock),
            patch.object(monitor, "_transition_issue_state", new_callable=AsyncMock) as mock_transition,
            patch.object(monitor, "_cleanup_local_worktree", new_callable=AsyncMock),
            patch("sova.work.feed.emit_safe"),
            patch.object(monitor, "_notify"),
        ):
            await monitor._handle_merged(entry)

        mock_transition.assert_called_once_with(42, None, "owner/repo", monitor.github_user)

    @pytest.mark.asyncio
    async def test_adapter_construction_failure_still_marks_merged(self, project_dir: Path) -> None:
        """A ValueError from create_adapter() must not abort cleanup or leave the entry queued."""
        entry_id = await create_merge_queue_entry(
            pr_number=42,
            repo="owner/repo",
            project_dir=project_dir,
            issue_number="10",
            branch_name="feat/test",
            github_user="user1",
        )
        assert entry_id is not None

        entries = await _load_queued_entries(project_dir)
        entry = entries[0]

        monitor = _make_monitor(project_dir)

        with (
            patch("sova.git.merge.delete_remote_branch", new_callable=AsyncMock),
            patch.object(monitor, "_transition_issue_state", new_callable=AsyncMock, side_effect=ValueError("boom")),
            patch.object(monitor, "_cleanup_local_worktree", new_callable=AsyncMock) as mock_cleanup,
            patch("sova.work.feed.emit_safe"),
            patch.object(monitor, "_notify"),
        ):
            await monitor._handle_merged(entry)

        mock_cleanup.assert_called_once()

        resolved_entries = await _load_queued_entries(project_dir)
        assert len(resolved_entries) == 0


# ---------------------------------------------------------------------------
# MergeQueueMonitor._handle_ejected
# ---------------------------------------------------------------------------


class TestHandleEjected:
    @pytest.mark.asyncio
    async def test_updates_status_and_emits(self, project_dir: Path) -> None:
        await create_merge_queue_entry(
            pr_number=42,
            repo="owner/repo",
            project_dir=project_dir,
        )
        entries = await _load_queued_entries(project_dir)
        entry = entries[0]

        monitor = _make_monitor(project_dir)

        with (
            patch("sova.work.feed.emit_safe") as mock_emit,
            patch.object(monitor, "_notify") as mock_notify,
        ):
            await monitor._handle_ejected(entry, "UNMERGEABLE")

        mock_emit.assert_called_once()
        assert mock_notify.call_args.kwargs["kind"] is NotificationKind.INFO
        args = mock_emit.call_args
        assert "UNMERGEABLE" in args[0][0]

        remaining = await _load_queued_entries(project_dir)
        assert len(remaining) == 0


# ---------------------------------------------------------------------------
# MergeQueueMonitor._handle_timeout
# ---------------------------------------------------------------------------


class TestHandleTimeout:
    @pytest.mark.asyncio
    async def test_updates_status_and_emits(self, project_dir: Path) -> None:
        await create_merge_queue_entry(
            pr_number=42,
            repo="owner/repo",
            project_dir=project_dir,
        )
        entries = await _load_queued_entries(project_dir)
        entry = entries[0]

        monitor = _make_monitor(project_dir)

        with (
            patch("sova.work.feed.emit_safe") as mock_emit,
            patch.object(monitor, "_notify") as mock_notify,
        ):
            await monitor._handle_timeout(entry)

        mock_emit.assert_called_once()
        assert mock_notify.call_args.kwargs["kind"] is NotificationKind.INFO

        remaining = await _load_queued_entries(project_dir)
        assert len(remaining) == 0


# ---------------------------------------------------------------------------
# MergeQueueMonitor._cleanup_local_worktree
# ---------------------------------------------------------------------------


class TestCleanupLocalWorktree:
    @pytest.mark.asyncio
    async def test_removes_worktree_if_exists(self, project_dir: Path) -> None:
        worktree_path = project_dir / ".claude" / "worktrees" / "10"
        worktree_path.mkdir(parents=True)

        monitor = _make_monitor(project_dir)
        entry = {"issue_number": "10"}

        with patch(
            "sova.git.worktree.cleanup_worktree",
            new_callable=AsyncMock,
        ) as mock_cleanup:
            await monitor._cleanup_local_worktree(entry)

        mock_cleanup.assert_called_once_with(worktree_path, cwd=project_dir)

    @pytest.mark.asyncio
    async def test_noop_if_no_issue(self, project_dir: Path) -> None:
        monitor = _make_monitor(project_dir)
        entry = {"issue_number": None}

        with patch(
            "sova.git.worktree.cleanup_worktree",
            new_callable=AsyncMock,
        ) as mock_cleanup:
            await monitor._cleanup_local_worktree(entry)

        mock_cleanup.assert_not_called()

    @pytest.mark.asyncio
    async def test_noop_if_worktree_missing(self, project_dir: Path) -> None:
        monitor = _make_monitor(project_dir)
        entry = {"issue_number": "99"}

        with patch(
            "sova.git.worktree.cleanup_worktree",
            new_callable=AsyncMock,
        ) as mock_cleanup:
            await monitor._cleanup_local_worktree(entry)

        mock_cleanup.assert_not_called()


# ---------------------------------------------------------------------------
# MergeQueueMonitor.run_loop
# ---------------------------------------------------------------------------


class TestRunLoop:
    @pytest.mark.asyncio
    async def test_stops_on_event(self, project_dir: Path) -> None:
        monitor = _make_monitor(project_dir)

        call_count = 0

        async def counting_poll():
            nonlocal call_count
            call_count += 1
            if call_count >= 2:
                monitor.stop()

        with patch.object(monitor, "_poll_cycle", side_effect=counting_poll):
            await monitor.run_loop()

        assert call_count == 2

    @pytest.mark.asyncio
    async def test_continues_on_poll_error(self, project_dir: Path) -> None:
        monitor = _make_monitor(project_dir)

        call_count = 0

        async def failing_then_stopping():
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise RuntimeError("test error")
            monitor.stop()

        with patch.object(monitor, "_poll_cycle", side_effect=failing_then_stopping):
            await monitor.run_loop()

        assert call_count == 2


# ---------------------------------------------------------------------------
# MergeQueueMonitor._notify
# ---------------------------------------------------------------------------


class TestNotify:
    def test_sends_notification_when_configured(self, project_dir: Path) -> None:
        monitor = _make_monitor(project_dir)

        with patch("sova.ipc.notifications.notify") as mock_notify:
            monitor._notify(pr_number=7, kind=NotificationKind.FAILED, subtitle="Test", message="Hello")

        mock_notify.assert_called_once()
        assert mock_notify.call_args.kwargs["kind"] is NotificationKind.FAILED
        assert mock_notify.call_args.kwargs["pr_number"] == 7

    def test_noop_when_no_config(self, project_dir: Path) -> None:
        monitor = _make_monitor(project_dir, notification_config=None)

        with patch("sova.ipc.notifications.notify") as mock_notify:
            monitor._notify(pr_number=7, kind=NotificationKind.INFO, subtitle="Test", message="Hello")

        mock_notify.assert_not_called()


# ---------------------------------------------------------------------------
# _check_merge_queue_marker_file
# ---------------------------------------------------------------------------


class TestCheckMergeQueueMarkerFile:
    @pytest.mark.asyncio
    async def test_creates_entry_from_marker(self, project_dir: Path) -> None:
        from sova.runs.finalize import _check_merge_queue_marker_file

        agent_control = project_dir / ".claude" / "agent-control"
        agent_control.mkdir(parents=True)
        marker = agent_control / "merge-queue.json"
        marker.write_text(
            json.dumps(
                {
                    "pr_number": 42,
                    "repo": "owner/repo",
                    "issue_number": "10",
                    "branch_name": "feat/test",
                    "github_user": "user1",
                }
            )
        )

        agent = MagicMock()
        agent.cwd = str(project_dir)
        agent.project_dir = project_dir

        with (
            patch(
                "sova.runs.merge_queue.create_merge_queue_entry",
                new_callable=AsyncMock,
                return_value=1,
            ) as mock_create,
            patch("sova.work.feed.emit_safe"),
        ):
            await _check_merge_queue_marker_file(agent, run_id=100)

        mock_create.assert_called_once_with(
            pr_number=42,
            repo="owner/repo",
            project_dir=project_dir,
            issue_number="10",
            task_run_id=100,
            github_user="user1",
            branch_name="feat/test",
        )
        assert not marker.exists()

    @pytest.mark.asyncio
    async def test_noop_when_no_marker(self, project_dir: Path) -> None:
        from sova.runs.finalize import _check_merge_queue_marker_file

        agent = MagicMock()
        agent.cwd = str(project_dir)
        agent.project_dir = project_dir

        with patch(
            "sova.runs.merge_queue.create_merge_queue_entry",
            new_callable=AsyncMock,
        ) as mock_create:
            await _check_merge_queue_marker_file(agent, run_id=100)

        mock_create.assert_not_called()

    @pytest.mark.asyncio
    async def test_noop_when_no_cwd(self) -> None:
        from sova.runs.finalize import _check_merge_queue_marker_file

        agent = MagicMock()
        agent.cwd = None
        agent.project_dir = None

        with patch(
            "sova.runs.merge_queue.create_merge_queue_entry",
            new_callable=AsyncMock,
        ) as mock_create:
            await _check_merge_queue_marker_file(agent, run_id=100)

        mock_create.assert_not_called()

    @pytest.mark.asyncio
    async def test_noop_when_missing_pr_number(self, project_dir: Path) -> None:
        from sova.runs.finalize import _check_merge_queue_marker_file

        agent_control = project_dir / ".claude" / "agent-control"
        agent_control.mkdir(parents=True)
        marker = agent_control / "merge-queue.json"
        marker.write_text(json.dumps({"repo": "owner/repo"}))

        agent = MagicMock()
        agent.cwd = str(project_dir)
        agent.project_dir = project_dir

        with patch(
            "sova.runs.merge_queue.create_merge_queue_entry",
            new_callable=AsyncMock,
        ) as mock_create:
            await _check_merge_queue_marker_file(agent, run_id=100)

        mock_create.assert_not_called()


# ---------------------------------------------------------------------------
# _check_merge_queue_on_failure
# ---------------------------------------------------------------------------


class TestCheckMergeQueueOnFailure:
    @pytest.mark.asyncio
    async def test_creates_entry_when_in_queue(self, project_dir: Path) -> None:
        from sova.runs.finalize import _check_merge_queue_on_failure

        agent = MagicMock()
        agent.project_dir = project_dir
        agent.pr_number = 42
        agent.issue = "10"

        queued_status = MergeQueueStatus(in_queue=True, state="QUEUED", position=3, estimated_time="5m")

        with (
            patch("sova.runs.finalize.load_config") as mock_cfg,
            patch("sova.git.merge.get_merge_queue_status", new_callable=AsyncMock, return_value=queued_status),
            patch(
                "sova.runs.merge_queue.create_merge_queue_entry",
                new_callable=AsyncMock,
                return_value=1,
            ),
            patch("sova.work.feed.emit_safe"),
            patch("sova.utils.gh.resolve_gh_env", new_callable=AsyncMock, return_value={}),
            patch(
                "sova.utils.shell.run",
                new_callable=AsyncMock,
                return_value=MagicMock(success=True, stdout="feat/test\n"),
            ),
        ):
            cfg = MagicMock()
            cfg.github_repo = "owner/repo"
            cfg.github_user = "testuser"
            mock_cfg.return_value = cfg

            status, exit_code = await _check_merge_queue_on_failure(
                agent,
                run_id=100,
                status="failed",
                exit_code=1,
            )

        assert status == "done"
        assert exit_code == 0

    @pytest.mark.asyncio
    async def test_returns_unchanged_when_not_in_queue(self, project_dir: Path) -> None:
        from sova.runs.finalize import _check_merge_queue_on_failure

        agent = MagicMock()
        agent.project_dir = project_dir
        agent.pr_number = 42
        agent.issue = "10"

        not_queued = MergeQueueStatus(in_queue=False, state="NOT_QUEUED", position=None, estimated_time="")

        with (
            patch("sova.runs.finalize.load_config") as mock_cfg,
            patch("sova.git.merge.get_merge_queue_status", new_callable=AsyncMock, return_value=not_queued),
        ):
            cfg = MagicMock()
            cfg.github_repo = "owner/repo"
            cfg.github_user = "testuser"
            mock_cfg.return_value = cfg

            status, exit_code = await _check_merge_queue_on_failure(
                agent,
                run_id=100,
                status="failed",
                exit_code=1,
            )

        assert status == "failed"
        assert exit_code == 1

    @pytest.mark.asyncio
    async def test_returns_unchanged_when_no_repo(self, project_dir: Path) -> None:
        from sova.runs.finalize import _check_merge_queue_on_failure

        agent = MagicMock()
        agent.project_dir = project_dir
        agent.pr_number = 42

        with patch("sova.runs.finalize.load_config") as mock_cfg:
            cfg = MagicMock()
            cfg.github_repo = ""
            mock_cfg.return_value = cfg

            status, exit_code = await _check_merge_queue_on_failure(
                agent,
                run_id=100,
                status="failed",
                exit_code=1,
            )

        assert status == "failed"
        assert exit_code == 1


# ---------------------------------------------------------------------------
# MergeQueueEntry DB model
# ---------------------------------------------------------------------------


class TestMergeQueueEntryModel:
    @pytest.mark.asyncio
    async def test_model_fields(self, tmp_path: Path) -> None:
        entry = MergeQueueEntry(
            pr_number=42,
            repo="owner/repo",
            issue_number="10",
            project_dir=str(tmp_path),
            enqueued_at=datetime.now(timezone.utc),
            github_user="user1",
            branch_name="feat/test",
        )
        assert entry.pr_number == 42
        assert entry.status is None or entry.status == "queued"
        assert entry.resolved_at is None

    @pytest.mark.asyncio
    async def test_roundtrip(self, project_dir: Path) -> None:
        async with await get_session(project_dir=project_dir) as session:
            async with session.begin():
                entry = MergeQueueEntry(
                    pr_number=42,
                    repo="owner/repo",
                    issue_number="10",
                    project_dir=str(project_dir),
                    enqueued_at=datetime.now(timezone.utc),
                    github_user="user1",
                    branch_name="feat/test",
                    status="queued",
                )
                session.add(entry)

        async with await get_session(project_dir=project_dir) as session:
            from sqlalchemy import select

            result = await session.execute(select(MergeQueueEntry))
            e = result.scalars().first()
            assert e is not None
            assert e.pr_number == 42
            assert e.repo == "owner/repo"
            assert e.status == "queued"
            assert e.branch_name == "feat/test"


# ---------------------------------------------------------------------------
# create_monitors_for_merge_queue
# ---------------------------------------------------------------------------


class TestCreateMonitorsForMergeQueue:
    def test_creates_monitors_for_eligible_projects(self, project_dir: Path) -> None:
        with (
            patch(
                "sova.config.registry.list_projects",
                return_value={"test": str(project_dir)},
            ),
            patch("sova.dashboard.services.merge_queue_monitor.load_config") as mock_cfg,
        ):
            cfg = MagicMock()
            cfg.integration = IntegrationConfig(merge_queue_enabled="auto")
            cfg.github_repo = "owner/repo"
            cfg.github_user = "testuser"
            cfg.notification = NotificationConfig(desktop=True)
            mock_cfg.return_value = cfg

            monitors = create_monitors_for_merge_queue()

        assert len(monitors) == 1
        assert monitors[0].repo == "owner/repo"

    def test_skips_disabled_projects(self, project_dir: Path) -> None:
        with (
            patch(
                "sova.config.registry.list_projects",
                return_value={"test": str(project_dir)},
            ),
            patch("sova.dashboard.services.merge_queue_monitor.load_config") as mock_cfg,
        ):
            cfg = MagicMock()
            cfg.integration = IntegrationConfig(merge_queue_enabled="false")
            cfg.github_repo = "owner/repo"
            cfg.github_user = "testuser"
            mock_cfg.return_value = cfg

            monitors = create_monitors_for_merge_queue()

        assert len(monitors) == 0

    def test_skips_projects_without_repo(self, project_dir: Path) -> None:
        with (
            patch(
                "sova.config.registry.list_projects",
                return_value={"test": str(project_dir)},
            ),
            patch("sova.dashboard.services.merge_queue_monitor.load_config") as mock_cfg,
        ):
            cfg = MagicMock()
            cfg.integration = IntegrationConfig(merge_queue_enabled="auto")
            cfg.github_repo = ""
            cfg.github_user = "testuser"
            mock_cfg.return_value = cfg

            monitors = create_monitors_for_merge_queue()

        assert len(monitors) == 0


# ---------------------------------------------------------------------------
# MergeQueueMonitor._transition_issue_state
# ---------------------------------------------------------------------------


class TestTransitionIssueState:
    """Only the issues the merged PR body closes move to post_merge_state (#1340)."""

    @pytest.mark.asyncio
    async def test_jira_calls_handle_post_merge_state_for_the_entry_ticket(self, project_dir: Path) -> None:
        """A Jira PR body carries no GitHub closing keyword, so the entry's ticket is the one moved.

        handle_merged_pr_issues (and its gh label strip, #1425) is GitHub only.
        """
        monitor = _make_monitor(project_dir)

        with (
            patch("sova.dashboard.services.merge_queue_monitor.load_config") as mock_cfg,
            patch("sova.adapters.create_adapter") as mock_adapter_factory,
            patch("sova.git.merge.handle_post_merge_state", new_callable=AsyncMock) as mock_handle,
            patch("sova.git.merge.handle_merged_pr_issues", new_callable=AsyncMock) as mock_merged,
        ):
            cfg = MagicMock()
            cfg.task_source.type = "jira"
            mock_cfg.return_value = cfg
            mock_adapter = MagicMock()
            mock_adapter_factory.return_value = mock_adapter

            await monitor._transition_issue_state(42, "PROJ-10", "owner/repo", "user1")

        mock_merged.assert_not_awaited()
        mock_handle.assert_called_once_with(
            "PROJ-10",
            post_merge_state=monitor.integration_config.post_merge_state,
            repo="owner/repo",
            github_user="user1",
            adapter=mock_adapter,
            project_dir=project_dir,
        )

    @staticmethod
    def _pr_body(body: str) -> AsyncMock:
        return AsyncMock(return_value=ShellResult(returncode=0, stdout=json.dumps({"body": body}), stderr=""))

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("pr_body", "closed"), [("## Issue\nCloses #10", True), ("## Issue\nPart of #10", False)])
    async def test_calls_real_create_adapter_with_config(self, project_dir: Path, pr_body: str, closed: bool) -> None:
        """Exercises the real create_adapter(cfg), handle_merged_pr_issues and adapter call paths.

        Only the gh calls are stubbed (the PR body read and GitHubAdapter._gh), so this
        reaches the real GitHubAdapter.transition_state() and verifies the default "done"
        post-merge state closes the issue a closing keyword names, and only that one.
        """
        monitor = _make_monitor(project_dir)

        with (
            patch("sova.dashboard.services.merge_queue_monitor.load_config") as mock_cfg,
            patch.object(GitHubAdapter, "_gh", new_callable=AsyncMock) as mock_gh,
            patch("sova.git.merge.run", new=self._pr_body(pr_body)),
            patch("sova.git.merge.resolve_gh_env", new_callable=AsyncMock, return_value={}),
        ):
            cfg = MagicMock()
            cfg.task_source.type = "github"
            cfg.task_source.github_project_number = None
            cfg.github_repo = "owner/repo"
            cfg.github_user = "user1"
            cfg.model_copy.return_value = cfg
            mock_cfg.return_value = cfg
            mock_gh.return_value = MagicMock(success=True)

            await monitor._transition_issue_state(42, "10", "owner/repo", "user1")

        if closed:
            mock_gh.assert_awaited_once_with("issue", "close", "10", "--repo", "owner/repo")
        else:
            mock_gh.assert_not_awaited()

    @staticmethod
    def _cfg(task_source: str) -> MagicMock:
        cfg = MagicMock()
        cfg.task_source.type = task_source
        return cfg

    @pytest.mark.asyncio
    async def test_github_reads_the_pr_body_not_the_entry_issue(self, project_dir: Path) -> None:
        from sova.git.merge import MergedIssues

        monitor = _make_monitor(project_dir)
        merged = MergedIssues(transitioned=["10"])
        with (
            patch("sova.dashboard.services.merge_queue_monitor.load_config", return_value=self._cfg("github")),
            patch("sova.adapters.create_adapter", return_value=MagicMock()),
            patch("sova.git.merge.handle_merged_pr_issues", new_callable=AsyncMock, return_value=merged) as handle,
            patch("sova.git.merge.handle_post_merge_state", new_callable=AsyncMock) as single,
        ):
            actions = await monitor._transition_issue_state(42, "10", "owner/repo", "user1")

        handle.assert_awaited_once()
        assert handle.await_args.args == (42,)
        single.assert_not_awaited()
        assert actions == ["issue #10 moved to done"]

    @pytest.mark.asyncio
    async def test_github_reports_a_workflow_label_left_on_a_closed_issue(self, project_dir: Path) -> None:
        """The feed event names the label the strip could not remove (#1425)."""
        from sova.git.merge import MergedIssues

        monitor = _make_monitor(project_dir)
        merged = MergedIssues(transitioned=["10"], labels_left={"10": ("agent:in-review",)})
        with (
            patch("sova.dashboard.services.merge_queue_monitor.load_config", return_value=self._cfg("github")),
            patch("sova.adapters.create_adapter", return_value=MagicMock()),
            patch("sova.git.merge.handle_merged_pr_issues", new_callable=AsyncMock, return_value=merged),
        ):
            actions = await monitor._transition_issue_state(42, "10", "owner/repo", "user1")

        assert actions == ["issue #10 moved to done", "issue #10 still labeled agent:in-review: remove by hand"]

    @pytest.mark.asyncio
    async def test_github_unreadable_body_is_reported(self, project_dir: Path) -> None:
        monitor = _make_monitor(project_dir)
        with (
            patch("sova.dashboard.services.merge_queue_monitor.load_config", return_value=self._cfg("github")),
            patch("sova.adapters.create_adapter", return_value=MagicMock()),
            patch("sova.git.merge.handle_merged_pr_issues", new_callable=AsyncMock, return_value=None),
        ):
            actions = await monitor._transition_issue_state(42, "10", "owner/repo", "user1")

        assert actions == ["issues not updated: the body of PR #42 could not be read"]

    @pytest.mark.asyncio
    async def test_jira_without_a_ticket_does_nothing(self, project_dir: Path) -> None:
        monitor = _make_monitor(project_dir)
        with (
            patch("sova.dashboard.services.merge_queue_monitor.load_config", return_value=self._cfg("jira")),
            patch("sova.adapters.create_adapter", return_value=MagicMock()),
            patch("sova.git.merge.handle_post_merge_state", new_callable=AsyncMock) as single,
        ):
            assert await monitor._transition_issue_state(42, None, "owner/repo", "user1") == []

        single.assert_not_awaited()


# ---------------------------------------------------------------------------
# MergeQueueMonitor._check_pr_merged_directly
# ---------------------------------------------------------------------------


class TestCheckPrMergedDirectly:
    @pytest.mark.asyncio
    async def test_returns_true_when_merged(self, project_dir: Path) -> None:
        monitor = _make_monitor(project_dir)

        mock_status = MagicMock()
        mock_status.state = "MERGED"

        with patch("sova.git.pr.get_pr_status", new_callable=AsyncMock, return_value=mock_status):
            result = await monitor._check_pr_merged_directly(42, "owner/repo", "user1")

        assert result is True

    @pytest.mark.asyncio
    async def test_returns_false_when_open(self, project_dir: Path) -> None:
        monitor = _make_monitor(project_dir)

        mock_status = MagicMock()
        mock_status.state = "OPEN"

        with patch("sova.git.pr.get_pr_status", new_callable=AsyncMock, return_value=mock_status):
            result = await monitor._check_pr_merged_directly(42, "owner/repo", "user1")

        assert result is False

    @pytest.mark.asyncio
    async def test_returns_false_on_error(self, project_dir: Path) -> None:
        monitor = _make_monitor(project_dir)

        with patch("sova.git.pr.get_pr_status", new_callable=AsyncMock, side_effect=RuntimeError("API error")):
            result = await monitor._check_pr_merged_directly(42, "owner/repo", "user1")

        assert result is False


# ---------------------------------------------------------------------------
# Recovery helpers
# ---------------------------------------------------------------------------


class TestRecoveryHelpers:
    def test_get_recovery_config_returns_repo_and_user(self, project_dir: Path) -> None:
        from sova.runs.recovery import _get_recovery_config

        with patch("sova.runs.recovery.load_config") as mock_cfg:
            cfg = MagicMock()
            cfg.github_repo = "owner/repo"
            cfg.github_user = "testuser"
            mock_cfg.return_value = cfg

            repo, user = _get_recovery_config(project_dir)

        assert repo == "owner/repo"
        assert user == "testuser"

    def test_get_recovery_config_returns_empty_on_error(self) -> None:
        from sova.runs.recovery import _get_recovery_config

        with patch("sova.runs.recovery.load_config", side_effect=RuntimeError("no config")):
            repo, user = _get_recovery_config(None)

        assert repo == ""
        assert user == ""


# ---------------------------------------------------------------------------
# MergeQueueMonitor._check_entry edge cases
# ---------------------------------------------------------------------------


class TestCheckEntryEdgeCases:
    @pytest.mark.asyncio
    async def test_uses_entry_github_user_over_monitor_default(self, project_dir: Path) -> None:
        monitor = _make_monitor(project_dir)
        entry = _make_entry(github_user="entry-user")

        queued_status = MergeQueueStatus(in_queue=True, state="QUEUED", position=1, estimated_time="2m")
        with (
            patch(
                "sova.git.merge.get_merge_queue_status",
                new_callable=AsyncMock,
                return_value=queued_status,
            ) as mock_status,
            patch.object(monitor, "_handle_merged", new_callable=AsyncMock),
            patch.object(monitor, "_handle_ejected", new_callable=AsyncMock),
            patch.object(monitor, "_handle_timeout", new_callable=AsyncMock),
        ):
            await monitor._check_entry(entry)

        call_kwargs = mock_status.call_args
        assert call_kwargs[1]["github_user"] == "entry-user"

    @pytest.mark.asyncio
    async def test_falls_back_to_monitor_github_user(self, project_dir: Path) -> None:
        monitor = _make_monitor(project_dir)
        entry = _make_entry(github_user="")

        queued_status = MergeQueueStatus(in_queue=True, state="QUEUED", position=1, estimated_time="2m")
        with (
            patch(
                "sova.git.merge.get_merge_queue_status",
                new_callable=AsyncMock,
                return_value=queued_status,
            ) as mock_status,
            patch.object(monitor, "_handle_merged", new_callable=AsyncMock),
            patch.object(monitor, "_handle_ejected", new_callable=AsyncMock),
            patch.object(monitor, "_handle_timeout", new_callable=AsyncMock),
        ):
            await monitor._check_entry(entry)

        call_kwargs = mock_status.call_args
        assert call_kwargs[1]["github_user"] == "testuser"

    @pytest.mark.asyncio
    async def test_naive_enqueued_at_gets_utc_timezone(self, project_dir: Path) -> None:
        monitor = _make_monitor(
            project_dir,
            integration_config=IntegrationConfig(merge_queue_timeout=3600, merge_queue_poll_interval=1),
        )
        naive_dt = datetime(2026, 1, 1, 12, 0, 0)
        entry = _make_entry(enqueued_at=naive_dt)

        queued_status = MergeQueueStatus(in_queue=True, state="QUEUED", position=1, estimated_time="2m")
        with (
            patch("sova.git.merge.get_merge_queue_status", new_callable=AsyncMock, return_value=queued_status),
            patch.object(monitor, "_handle_merged", new_callable=AsyncMock),
            patch.object(monitor, "_handle_ejected", new_callable=AsyncMock),
            patch.object(monitor, "_handle_timeout", new_callable=AsyncMock) as mock_timeout,
        ):
            await monitor._check_entry(entry)

        # The 2026-01-01 entry is long past the 3600 s timeout once read as UTC; a naive datetime would raise
        # TypeError on the subtraction instead of reaching the timeout handler.
        mock_timeout.assert_awaited_once_with(entry)


# ---------------------------------------------------------------------------
# _load_queued_entries / _update_entry_status edge cases
# ---------------------------------------------------------------------------


class TestEntryEdgeCases:
    @pytest.mark.asyncio
    async def test_load_entries_filters_by_project_dir(self, project_dir: Path) -> None:
        other_dir = project_dir / "other"
        other_dir.mkdir()

        await create_merge_queue_entry(pr_number=42, repo="owner/repo", project_dir=project_dir)
        await create_merge_queue_entry(pr_number=43, repo="owner/repo", project_dir=other_dir)

        entries = await _load_queued_entries(project_dir)
        assert len(entries) == 1
        assert entries[0]["pr_number"] == 42

    @pytest.mark.asyncio
    async def test_update_sets_resolved_at(self, project_dir: Path) -> None:
        entry_id = await create_merge_queue_entry(pr_number=42, repo="owner/repo", project_dir=project_dir)
        assert entry_id is not None

        await _update_entry_status(entry_id, "ejected", project_dir)

        async with await get_session(project_dir=project_dir) as session:
            from sqlalchemy import select

            result = await session.execute(select(MergeQueueEntry).where(MergeQueueEntry.id == entry_id))
            e = result.scalars().first()
            assert e is not None
            assert e.status == "ejected"
            assert e.resolved_at is not None


# ---------------------------------------------------------------------------
# Cleanup error handling
# ---------------------------------------------------------------------------


class TestCleanupErrorHandling:
    @pytest.mark.asyncio
    async def test_worktree_cleanup_handles_exception(self, project_dir: Path) -> None:
        worktree_path = project_dir / ".claude" / "worktrees" / "10"
        worktree_path.mkdir(parents=True)

        monitor = _make_monitor(project_dir)
        entry = {"issue_number": "10"}

        with (
            capture_logs() as logs,
            patch(
                "sova.git.worktree.cleanup_worktree",
                new_callable=AsyncMock,
                side_effect=RuntimeError("cleanup failed"),
            ),
        ):
            await monitor._cleanup_local_worktree(entry)

        warnings = [e for e in logs if e["log_level"] == "warning"]
        assert [e["event"] for e in warnings] == ["merge_queue_monitor.worktree_cleanup_failed"]
        assert warnings[0]["path"] == str(worktree_path)

    @pytest.mark.asyncio
    async def test_branch_delete_failure_does_not_block_merge(self, project_dir: Path) -> None:
        entry_id = await create_merge_queue_entry(
            pr_number=42,
            repo="owner/repo",
            project_dir=project_dir,
            issue_number="10",
            branch_name="feat/test",
            github_user="user1",
        )
        assert entry_id is not None

        entries = await _load_queued_entries(project_dir)
        entry = entries[0]

        monitor = _make_monitor(project_dir)

        with (
            patch(
                "sova.git.merge.delete_remote_branch",
                new_callable=AsyncMock,
                side_effect=RuntimeError("branch delete failed"),
            ),
            patch.object(monitor, "_transition_issue_state", new_callable=AsyncMock) as mock_transition,
            patch.object(monitor, "_cleanup_local_worktree", new_callable=AsyncMock),
            patch("sova.work.feed.emit_safe"),
            patch.object(monitor, "_notify"),
        ):
            await monitor._handle_merged(entry)

        mock_transition.assert_called_once()

        resolved_entries = await _load_queued_entries(project_dir)
        assert len(resolved_entries) == 0

    @pytest.mark.asyncio
    async def test_issue_transition_failure_does_not_block_merge(self, project_dir: Path) -> None:
        entry_id = await create_merge_queue_entry(
            pr_number=42,
            repo="owner/repo",
            project_dir=project_dir,
            issue_number="10",
            branch_name="feat/test",
            github_user="user1",
        )
        assert entry_id is not None

        entries = await _load_queued_entries(project_dir)
        entry = entries[0]

        monitor = _make_monitor(project_dir)

        with (
            patch("sova.git.merge.delete_remote_branch", new_callable=AsyncMock) as mock_delete,
            patch.object(
                monitor,
                "_transition_issue_state",
                new_callable=AsyncMock,
                side_effect=RuntimeError("transition failed"),
            ),
            patch.object(monitor, "_cleanup_local_worktree", new_callable=AsyncMock),
            patch("sova.work.feed.emit_safe"),
            patch.object(monitor, "_notify"),
        ):
            await monitor._handle_merged(entry)

        mock_delete.assert_called_once()

        resolved_entries = await _load_queued_entries(project_dir)
        assert len(resolved_entries) == 0
