"""Tests for sova.supervisor.queue_maintenance."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from sova.adapters.base import AdapterError, Task, TaskState
from sova.adapters.priority import Priority
from sova.config.models import NetworkGuardConfig, SupervisorConfig
from sova.supervisor.dependency_graph import invalidate_graph_cache
from sova.supervisor.gates import BlockReason
from sova.supervisor.queue_maintenance import (
    _discover_ready,
    _prune_done,
    _prune_unsuitable,
    apply_planner_queue_changes,
    maintain_queue,
    prune_closed,
)


def _echo_save() -> AsyncMock:
    """A ``save_task_queue`` stand-in that reports saving exactly the queue it was given."""
    return AsyncMock(side_effect=lambda _project_dir, queue, **_kwargs: list(queue))


@pytest.fixture(autouse=True)
def _clear_graph_cache():
    """`build_dependency_graph` caches per repo for 180s; the fake adapters all
    share one repo name, so without this a graph built by one test answers for
    the next."""
    invalidate_graph_cache()
    yield
    invalidate_graph_cache()


@pytest.fixture
def config() -> SupervisorConfig:
    return SupervisorConfig(
        enabled=True,
        task_queue=[10, 20, 30],
        max_queue_size=10,
    )


@pytest.fixture
def adapter() -> AsyncMock:
    mock = AsyncMock()
    mock.repo = "test/repo"
    return mock


def _make_tasks(
    state_map: dict[int, TaskState],
    labels_map: dict[int, list[str]] | None = None,
) -> list[Task]:
    labels_map = labels_map or {}
    return [
        Task(
            id=str(issue_id),
            title=f"Task #{issue_id}",
            state=state,
            labels=labels_map.get(issue_id, []),
            priority=Priority.from_labels(labels_map.get(issue_id, [])),
        )
        for issue_id, state in state_map.items()
    ]


def _make_task_objects(
    state_map: dict[int, TaskState],
    labels_map: dict[int, list[str]] | None = None,
) -> dict[int, Task]:
    tasks = _make_tasks(state_map, labels_map)
    return {int(t.id): t for t in tasks}


class TestPruneDone:
    def test_removes_missing_issues(self) -> None:
        task_map = {20: TaskState.RESEARCHED}
        result = _prune_done([10, 20], task_map)
        assert result == [20]


class TestPruneClosed:
    def test_malformed_entry_is_dropped_without_crashing(self) -> None:
        task_map = {10: TaskState.RESEARCHED}
        assert prune_closed([10, "10", None, [1], True], task_map) == [10]  # type: ignore[list-item]

    def test_prune_done_is_prune_closed_plus_human_only(self) -> None:
        task_map = {10: TaskState.DONE, 20: TaskState.HUMAN_ONLY, 30: TaskState.RESEARCHED}
        assert _prune_done([10, 20, 30], task_map) == [30]


class TestPruneUnsuitable:
    """Already-queued entries must be re-checked, not just new candidates (issue #1227 follow-up)."""

    def test_epic_entry_queued_before_the_label_was_added_is_pruned(self) -> None:
        task_map = {10: TaskState.RESEARCHED}
        task_objects = {10: Task(id="10", title="x", state=TaskState.RESEARCHED, labels=["type: epic"])}

        result = _prune_unsuitable([10], task_map, task_objects, graph=None, local_assessments={})
        assert result == []

    def test_missing_task_object_fails_open(self) -> None:
        task_map = {10: TaskState.RESEARCHED}
        result = _prune_unsuitable([10], task_map, task_objects={}, graph=None, local_assessments={})
        assert result == [10]

    def test_pipeline_state_label_supersedes_local_record_and_is_kept(self) -> None:
        task_map = {10: TaskState.RESEARCHED}
        task_objects = {10: Task(id="10", title="x", state=TaskState.RESEARCHED, labels=["agent:researched"])}

        result = _prune_unsuitable([10], task_map, task_objects, graph=None, local_assessments={10: "human_only"})
        assert result == [10]


class TestDiscoverReady:
    def test_respects_max_queue_size(self) -> None:
        task_map = {i: TaskState.RESEARCHED for i in range(1, 20)}
        result = _discover_ready([100, 200], task_map, max_queue_size=5)
        assert len(result) == 3  # 5 - 2 existing = 3 capacity

    def test_zero_max_queue_size_means_unlimited(self) -> None:
        task_map = {i: TaskState.RESEARCHED for i in range(1, 50)}
        result = _discover_ready([], task_map, max_queue_size=0)
        assert len(result) == 49

    def test_queue_at_capacity(self) -> None:
        task_map = {10: TaskState.RESEARCHED}
        result = _discover_ready([1, 2, 3, 4, 5], task_map, max_queue_size=5)
        assert result == ()

    def test_sorted_by_issue_number_when_no_priority(self) -> None:
        task_map = {30: TaskState.RESEARCHED, 10: TaskState.RESEARCHED, 20: TaskState.RESEARCHED}
        result = _discover_ready([], task_map, max_queue_size=10)
        assert result == (10, 20, 30)

    def test_priority_ordering_selects_higher_priority_first(self) -> None:
        task_map = {100: TaskState.RESEARCHED, 10: TaskState.RESEARCHED, 50: TaskState.RESEARCHED}
        task_objects = _make_task_objects(
            task_map,
            labels_map={
                100: ["priority: critical"],
                10: ["priority: low"],
                50: ["priority: high"],
            },
        )
        result = _discover_ready([], task_map, max_queue_size=10, task_objects=task_objects)
        assert result == (100, 50, 10)

    def test_sort_key_reads_task_priority_field_not_labels(self) -> None:
        """The sort key reads Task.priority directly (set at the origin
        adapter), never Priority.from_labels(task.labels) itself. A Task
        built with labels but a default-constructed (UNDEFINED) priority
        field must sort as undefined even though its labels say otherwise:
        this is the realistic regression for any Task built outside the
        GitHub/Jira adapters (e.g. a Task that forgets to set priority)."""
        task_objects = {
            10: Task(id="10", title="Low via field", state=TaskState.RESEARCHED, labels=["priority: low"]),
            20: Task(
                id="20",
                title="Looks blocker but priority field left default",
                state=TaskState.RESEARCHED,
                labels=["priority: blocker"],
            ),
        }
        task_map = {10: TaskState.RESEARCHED, 20: TaskState.RESEARCHED}
        assert task_objects[20].priority == Priority.UNDEFINED
        result = _discover_ready([], task_map, max_queue_size=10, task_objects=task_objects)
        # 20's labels claim 'blocker', but its priority field defaulted to
        # UNDEFINED, so it sorts after 10 (low), not before it.
        assert result == (10, 20)

    def test_unavailable_graph_does_not_withhold_the_issue(self) -> None:
        """A failed graph build must fail open, not silently stop the queue filling."""
        task_map = {20: TaskState.RESEARCHED}
        blocked = Task(id="20", title="blocked", body="## Dependencies\n- #10\n", state=TaskState.RESEARCHED)
        result = _discover_ready([], task_map, max_queue_size=10, task_objects={20: blocked}, graph=None)
        assert result == (20,)

    def test_local_human_only_record_excludes_candidate(self) -> None:
        """The local `task_assessments` fallback must apply here too, not just in the gate.

        `labels=[]` here stands for a tracker (e.g. Jira) whose RESEARCHED
        state is not itself label-derived, so no pipeline-state label is
        present to supersede the local record.
        """
        task_map = {10: TaskState.RESEARCHED}
        task_objects = {10: Task(id="10", title="x", state=TaskState.RESEARCHED, labels=[])}

        result = _discover_ready(
            [], task_map, max_queue_size=10, task_objects=task_objects, local_assessments={10: "human_only"}
        )
        assert result == ()

    def test_label_wins_over_conflicting_local_ready_record(self) -> None:
        task_map = {10: TaskState.RESEARCHED}
        task_objects = {10: Task(id="10", title="x", state=TaskState.RESEARCHED, labels=["agent:human-only"])}

        result = _discover_ready(
            [], task_map, max_queue_size=10, task_objects=task_objects, local_assessments={10: "ready"}
        )
        assert result == ()


class TestMaintainQueueDependencyData:
    """`maintain_queue` must resolve dependencies against open *and* closed issues."""

    @staticmethod
    def _adapter_with_closed_dependency() -> AsyncMock:
        """An adapter whose default (open-only) listing hides the DONE dependency.

        ``get_task`` has to be configured explicitly: ``build_dependency_graph``
        drops a DONE issue that is in no active milestone and lists no
        dependencies of its own, so #10 is re-fetched individually. Left as a
        bare ``AsyncMock``, that call returns a mock whose ``body`` is not a
        string, ``build_dependency_graph`` raises ``TypeError``, and the test
        would pass through the graph-unavailable fail-open branch instead of
        the closed-dependency resolution it is meant to cover.
        """
        blocked = Task(
            id="20",
            title="blocked",
            body="## Dependencies\n- #10\n",
            state=TaskState.RESEARCHED,
        )
        done_dep = Task(id="10", title="dep", state=TaskState.DONE)

        async def _list_tasks(filters=None):
            if filters is not None and filters.state == "all":
                return [done_dep, blocked]
            return [blocked]

        async def _get_task(task_id):
            return done_dep if str(task_id) == "10" else None

        mock = AsyncMock()
        mock.repo = "test/repo"
        mock.list_tasks.side_effect = _list_tasks
        mock.get_task.side_effect = _get_task
        return mock

    async def test_graph_build_failure_falls_back_to_labels_only(self, tmp_path: Path) -> None:
        adapter = self._adapter_with_closed_dependency()
        config = SupervisorConfig(enabled=True, task_queue=[], max_queue_size=10)

        with (
            patch(
                "sova.supervisor.queue_maintenance.build_dependency_graph",
                new_callable=AsyncMock,
                side_effect=AdapterError("rate limited"),
            ),
            patch("sova.config.db_loader.save_task_queue", new_callable=_echo_save),
        ):
            result = await maintain_queue(adapter, config, tmp_path)

        assert result.added == (20,)


class TestMaintainQueueCostControlGates:
    """Rate-limit/connectivity short-circuits and the lazy dependency-graph build guard."""

    async def test_rate_limited_skips_entire_pass(
        self, adapter: AsyncMock, config: SupervisorConfig, tmp_path: Path
    ) -> None:
        with patch(
            "sova.supervisor.queue_maintenance.check_github_rate_limit_gate",
            return_value=BlockReason(gate="rate_limit", detail="cooling down"),
        ):
            result = await maintain_queue(adapter, config, tmp_path)

        adapter.list_tasks.assert_not_called()
        assert result.current == result.previous == tuple(config.task_queue)
        assert result.changed is False

    async def test_network_unreachable_skips_entire_pass(
        self, adapter: AsyncMock, config: SupervisorConfig, tmp_path: Path
    ) -> None:
        guard = NetworkGuardConfig(enabled=True, block_spawns=True)

        with patch(
            "sova.supervisor.queue_maintenance.check_connectivity_gate",
            return_value=BlockReason(gate="connectivity", detail="network down"),
        ):
            result = await maintain_queue(adapter, config, tmp_path, guard)

        adapter.list_tasks.assert_not_called()
        assert result.changed is False

    async def test_graph_not_built_when_queue_already_at_capacity(self, adapter: AsyncMock, tmp_path: Path) -> None:
        cfg = SupervisorConfig(enabled=True, task_queue=[10, 20], max_queue_size=2)
        adapter.list_tasks.return_value = [
            Task(id="10", title="x", state=TaskState.IN_PROGRESS),
            Task(id="20", title="y", state=TaskState.IN_PROGRESS),
            Task(id="30", title="z", state=TaskState.RESEARCHED),
        ]

        with (
            patch("sova.supervisor.queue_maintenance.build_dependency_graph", new_callable=AsyncMock) as mock_build,
            patch("sova.config.db_loader.save_task_queue", new_callable=_echo_save),
        ):
            await maintain_queue(adapter, cfg, tmp_path)

        mock_build.assert_not_called()

    async def test_graph_not_built_when_no_researched_candidates(self, adapter: AsyncMock, tmp_path: Path) -> None:
        cfg = SupervisorConfig(enabled=True, task_queue=[], max_queue_size=10)
        adapter.list_tasks.return_value = [Task(id="10", title="x", state=TaskState.IN_PROGRESS)]

        with (
            patch("sova.supervisor.queue_maintenance.build_dependency_graph", new_callable=AsyncMock) as mock_build,
            patch("sova.config.db_loader.save_task_queue", new_callable=_echo_save),
        ):
            await maintain_queue(adapter, cfg, tmp_path)

        mock_build.assert_not_called()

    async def test_session_factory_not_called_when_queue_already_at_capacity(
        self, adapter: AsyncMock, tmp_path: Path
    ) -> None:
        """Mirrors `test_graph_not_built_when_queue_already_at_capacity`: resolving
        local suitability records must be gated on there being something to
        resolve them for, just like building the dependency graph."""
        cfg = SupervisorConfig(enabled=True, task_queue=[10, 20], max_queue_size=2)
        adapter.list_tasks.return_value = [
            Task(id="10", title="x", state=TaskState.IN_PROGRESS),
            Task(id="20", title="y", state=TaskState.IN_PROGRESS),
            Task(id="30", title="z", state=TaskState.RESEARCHED),
        ]

        # A raising factory would be swallowed by the fail-open lookup, so assert on the call record instead.
        session_factory = MagicMock(side_effect=AssertionError("must not be called when there is nothing to resolve"))

        with patch("sova.config.db_loader.save_task_queue", new_callable=_echo_save):
            await maintain_queue(adapter, cfg, tmp_path, session_factory=session_factory, project_slug="test/repo")

        session_factory.assert_not_called()


class TestMaintainQueueLocalAssessment:
    """`maintain_queue` must honour the local `task_assessments` fallback end to end."""

    @pytest.fixture
    async def session_factory(self, tmp_path: Path):
        from sova.db.session import close_db, get_session_factory, init_db

        await init_db(tmp_path, run_migrations=False)
        yield await get_session_factory(tmp_path)
        await close_db()

    async def test_local_human_only_record_excludes_candidate_from_queue(
        self, adapter: AsyncMock, session_factory, tmp_path: Path
    ) -> None:
        """`labels=[]` stands for a tracker whose RESEARCHED state is not
        itself label-derived (see `test_pipeline_state_label_does_not_exclude_...`
        for the GitHub-realistic case where a pipeline-state label is present)."""
        from sova.knowledge.assessments import set_assessment

        async with session_factory() as session:
            await set_assessment(
                session, issue_number="40", project_slug="test/repo", suitability="human_only", reasoning="test"
            )

        cfg = SupervisorConfig(enabled=True, task_queue=[], max_queue_size=10)
        adapter.list_tasks.return_value = [Task(id="40", title="x", state=TaskState.RESEARCHED, labels=[])]

        with patch("sova.config.db_loader.save_task_queue", new_callable=_echo_save):
            result = await maintain_queue(
                adapter, cfg, tmp_path, session_factory=session_factory, project_slug="test/repo"
            )

        assert result.added == ()


class TestMaintainQueuePrunesPreExistingUnsuitable:
    """An already-queued entry that drifted unsuitable must be pruned, not just excluded at discovery time."""

    async def test_pre_existing_epic_entry_is_pruned(self, adapter: AsyncMock, tmp_path: Path) -> None:
        cfg = SupervisorConfig(enabled=True, task_queue=[10], max_queue_size=10)
        adapter.list_tasks.return_value = [Task(id="10", title="x", state=TaskState.RESEARCHED, labels=["type: epic"])]

        with patch("sova.config.db_loader.save_task_queue", new_callable=_echo_save):
            result = await maintain_queue(adapter, cfg, tmp_path)

        assert 10 in result.removed
        assert 10 not in result.current

    async def test_in_progress_entry_is_not_pruned_for_suitability(self, adapter: AsyncMock, tmp_path: Path) -> None:
        """An issue already picked up by an agent must stay queued regardless
        of its current suitability verdict."""
        cfg = SupervisorConfig(enabled=True, task_queue=[10], max_queue_size=10)
        adapter.list_tasks.return_value = [Task(id="10", title="x", state=TaskState.IN_PROGRESS, labels=["type: epic"])]

        with patch("sova.config.db_loader.save_task_queue", new_callable=_echo_save):
            result = await maintain_queue(adapter, cfg, tmp_path)

        assert 10 in result.current
        assert 10 not in result.removed


class TestMaintainQueue:
    async def test_list_tasks_failure_skips_maintenance(
        self, adapter: AsyncMock, config: SupervisorConfig, tmp_path: Path
    ) -> None:
        adapter.list_tasks.side_effect = RuntimeError("rate limited")

        result = await maintain_queue(adapter, config, tmp_path)

        assert result.changed is False
        assert result.current == (10, 20, 30)


class TestApplyPlannerQueueChanges:
    async def test_removals(self, tmp_path: Path) -> None:
        cfg = SupervisorConfig(enabled=True, task_queue=[10, 20, 30])

        with patch("sova.config.db_loader.save_task_queue", new_callable=_echo_save):
            result = await apply_planner_queue_changes(cfg, tmp_path, removals=[20])

        assert result == [10, 30]
        assert cfg.task_queue == [10, 30]

    async def test_reorder_partial(self, tmp_path: Path) -> None:
        cfg = SupervisorConfig(enabled=True, task_queue=[10, 20, 30, 40])

        with patch("sova.config.db_loader.save_task_queue", new_callable=_echo_save):
            result = await apply_planner_queue_changes(cfg, tmp_path, reorder=[30, 10])

        assert result == [30, 10, 20, 40]

    async def test_no_changes(self, tmp_path: Path) -> None:
        cfg = SupervisorConfig(enabled=True, task_queue=[10, 20])

        with patch("sova.config.db_loader.save_task_queue", new_callable=_echo_save) as mock_save:
            result = await apply_planner_queue_changes(cfg, tmp_path)

        assert result == [10, 20]
        mock_save.assert_not_called()

    async def test_reorder_with_duplicates_deduplicates(self, tmp_path: Path) -> None:
        """Duplicate values in reorder list are deduplicated (first occurrence wins)."""
        cfg = SupervisorConfig(enabled=True, task_queue=[10, 20, 30])

        with patch("sova.config.db_loader.save_task_queue", new_callable=_echo_save):
            result = await apply_planner_queue_changes(cfg, tmp_path, reorder=[30, 10, 30, 20])

        assert result == [30, 10, 20]

    async def test_persist_failure_reverts_config(self, tmp_path: Path) -> None:
        """When persistence fails, in-memory config stays unchanged."""
        cfg = SupervisorConfig(enabled=True, task_queue=[10, 20, 30])
        fail = AsyncMock(side_effect=Exception("persist failed"))

        with patch("sova.config.db_loader.save_task_queue", fail):
            result = await apply_planner_queue_changes(cfg, tmp_path, removals=[20])

        assert result == [10, 20, 30]
        assert cfg.task_queue == [10, 20, 30]


class TestMaintainQueuePersistenceFailure:
    async def test_persist_failure_reverts_changes(self, adapter: AsyncMock, tmp_path: Path) -> None:
        cfg = SupervisorConfig(enabled=True, task_queue=[10, 20], max_queue_size=10)
        adapter.list_tasks.return_value = _make_tasks(
            {
                10: TaskState.DONE,
                20: TaskState.RESEARCHED,
                30: TaskState.RESEARCHED,
            }
        )
        fail = AsyncMock(side_effect=Exception("persist failed"))

        with patch("sova.config.db_loader.save_task_queue", fail):
            result = await maintain_queue(adapter, cfg, tmp_path)

        assert result.changed is False
        assert result.current == (10, 20)
        assert cfg.task_queue == [10, 20]


class TestMaintainQueueEmptyListGuard:
    """Test the empty-list defense guard that prevents queue pruning on API failures."""

    async def test_empty_list_with_non_empty_queue_returns_unchanged(self, adapter: AsyncMock, tmp_path: Path) -> None:
        """When API returns [] but queue is non-empty, return queue unchanged."""
        cfg = SupervisorConfig(enabled=True, task_queue=[10, 20, 30], max_queue_size=10)
        adapter.list_tasks.return_value = []

        result = await maintain_queue(adapter, cfg, tmp_path)

        assert result.changed is False
        assert result.current == (10, 20, 30)
        assert cfg.task_queue == [10, 20, 30]

    async def test_empty_list_with_empty_queue_returns_empty(self, adapter: AsyncMock, tmp_path: Path) -> None:
        """When API returns [] and queue is already empty, no guard triggers."""
        cfg = SupervisorConfig(enabled=True, task_queue=[], max_queue_size=10)
        adapter.list_tasks.return_value = []

        with patch("sova.config.db_loader.save_task_queue", new_callable=_echo_save) as mock_save:
            result = await maintain_queue(adapter, cfg, tmp_path)

        assert result.changed is False
        assert result.current == ()
        mock_save.assert_not_called()
