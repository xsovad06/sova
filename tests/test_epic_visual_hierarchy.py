"""Tests for epic visual hierarchy (issue #558)."""

from __future__ import annotations

from unittest.mock import AsyncMock, Mock, patch

import pytest

from sova.adapters.base import Task, TaskState
from sova.adapters.priority import Priority
from sova.supervisor.dependency_graph import DependencyGraph


def _task(
    issue_id: int,
    title: str = "",
    body: str = "",
    state: TaskState = TaskState.BACKLOG,
    labels: list[str] | None = None,
) -> Task:
    labels = labels or []
    return Task(
        id=str(issue_id),
        title=title or f"Issue #{issue_id}",
        body=body,
        state=state,
        labels=labels,
        priority=Priority.from_labels(labels),
    )


class TestEpicAutoClose:
    """Test that epics are auto-closed when all children are done."""

    @pytest.mark.asyncio
    async def test_epic_not_closed_when_child_open(self) -> None:
        """Epic remains open when any child is not DONE."""
        from sova.supervisor.progression import TaskProgressionEngine

        tasks = [
            _task(1, labels=["type: epic"], state=TaskState.TRIAGED, body=""),
            _task(2, state=TaskState.DONE, body="## Dependencies\n- #1\n"),
            _task(3, state=TaskState.IN_PROGRESS, body="## Dependencies\n- #1\n"),
        ]

        mock_adapter = AsyncMock()
        mock_adapter.transition_state = AsyncMock()

        engine = TaskProgressionEngine(
            config=Mock(),
            adapter=mock_adapter,
            project_dir=Mock(),
            session_factory=Mock(),
        )

        with patch("sova.supervisor.progression.build_dependency_graph") as mock_build:
            mock_build.return_value = DependencyGraph(tasks)
            results = await engine.auto_close_epics()

        assert len(results) == 0
        mock_adapter.transition_state.assert_not_called()

    @pytest.mark.asyncio
    async def test_epic_without_children_not_closed(self) -> None:
        """Epic with no children is never auto-closed."""
        from sova.supervisor.progression import TaskProgressionEngine

        tasks = [_task(1, labels=["type: epic"], state=TaskState.TRIAGED, body="")]

        mock_adapter = AsyncMock()
        mock_adapter.transition_state = AsyncMock()

        engine = TaskProgressionEngine(
            config=Mock(),
            adapter=mock_adapter,
            project_dir=Mock(),
            session_factory=Mock(),
        )

        with patch("sova.supervisor.progression.build_dependency_graph") as mock_build:
            mock_build.return_value = DependencyGraph(tasks)
            results = await engine.auto_close_epics()

        assert len(results) == 0
        mock_adapter.transition_state.assert_not_called()

    @pytest.mark.asyncio
    async def test_already_closed_epic_skipped(self) -> None:
        """Epic that is already DONE is not re-closed."""
        from sova.supervisor.progression import TaskProgressionEngine

        tasks = [
            _task(1, labels=["type: epic"], state=TaskState.DONE, body=""),
            _task(2, state=TaskState.DONE, body="## Dependencies\n- #1\n"),
        ]

        mock_adapter = AsyncMock()
        mock_adapter.transition_state = AsyncMock()

        engine = TaskProgressionEngine(
            config=Mock(),
            adapter=mock_adapter,
            project_dir=Mock(),
            session_factory=Mock(),
        )

        with patch("sova.supervisor.progression.build_dependency_graph") as mock_build:
            mock_build.return_value = DependencyGraph(tasks)
            results = await engine.auto_close_epics()

        assert len(results) == 0
        mock_adapter.transition_state.assert_not_called()

    @pytest.mark.asyncio
    async def test_epic_closed_with_unmilestoned_children(self) -> None:
        """Epic is closed when all unmilestoned children are DONE.

        This tests the fix for issue #558 where unmilestoned DONE children
        were being filtered out of the dependency graph, causing epics to
        never auto-close.
        """
        from sova.supervisor.progression import TaskProgressionEngine

        # Epic #1 with unmilestoned DONE children #2 and #3
        tasks = [
            _task(1, labels=["type: epic"], state=TaskState.TRIAGED, body=""),
            _task(2, state=TaskState.DONE, body="## Dependencies\n- #1\n"),
            _task(3, state=TaskState.DONE, body="## Dependencies\n- #1\n"),
        ]

        mock_adapter = AsyncMock()
        mock_adapter.list_tasks = AsyncMock(return_value=tasks)
        mock_adapter.get_task = AsyncMock(
            side_effect=lambda issue_id: next((t for t in tasks if t.id == issue_id), None)
        )
        mock_adapter.transition_state = AsyncMock()

        engine = TaskProgressionEngine(
            config=Mock(),
            adapter=mock_adapter,
            project_dir=Mock(),
            session_factory=Mock(),
        )

        # Don't mock build_dependency_graph to test the actual filtering logic
        results = await engine.auto_close_epics()

        assert len(results) == 1
        assert results[0]["issue"] == 1
        assert results[0]["closed"] is True
        mock_adapter.transition_state.assert_called_once_with("1", TaskState.DONE)

    @pytest.mark.asyncio
    async def test_epic_close_transition_failure(self) -> None:
        """Epic transition failure is logged but doesn't raise."""
        from sova.supervisor.progression import TaskProgressionEngine

        tasks = [
            _task(1, labels=["type: epic"], state=TaskState.TRIAGED, body=""),
            _task(2, state=TaskState.DONE, body="## Dependencies\n- #1\n"),
        ]

        mock_adapter = AsyncMock()
        mock_adapter.transition_state = AsyncMock(side_effect=Exception("API error"))

        engine = TaskProgressionEngine(
            config=Mock(),
            adapter=mock_adapter,
            project_dir=Mock(),
            session_factory=Mock(),
        )

        with patch("sova.supervisor.progression.build_dependency_graph") as mock_build:
            mock_build.return_value = DependencyGraph(tasks)
            results = await engine.auto_close_epics()

        assert len(results) == 1
        assert results[0]["issue"] == 1
        assert results[0]["closed"] is False
        mock_adapter.transition_state.assert_called_once()

    @pytest.mark.asyncio
    async def test_epic_graph_build_failure_returns_empty(self) -> None:
        """Graph build failure fails open with empty result list."""
        from sova.supervisor.progression import TaskProgressionEngine

        mock_adapter = AsyncMock()

        engine = TaskProgressionEngine(
            config=Mock(),
            adapter=mock_adapter,
            project_dir=Mock(),
            session_factory=Mock(),
        )

        with patch("sova.supervisor.progression.build_dependency_graph") as mock_build:
            mock_build.side_effect = Exception("Graph build failed")
            results = await engine.auto_close_epics()

        assert results == []
