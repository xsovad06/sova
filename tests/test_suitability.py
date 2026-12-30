"""Tests for sova.supervisor.suitability: the unified suitability classifier."""

from __future__ import annotations

from sova.adapters.base import Task, TaskState
from sova.adapters.priority import Priority
from sova.supervisor.dependency_graph import DependencyGraph
from sova.supervisor.labels import labels_replaced_by
from sova.supervisor.suitability import (
    AGENT_ELIGIBLE_MODES,
    CROSS_REPO_BLOCKER,
    RankedTask,
    SuitabilityMode,
    assess_suitability,
    rank_and_count_next_tasks,
    rank_next_tasks,
    unsatisfied_dependencies,
)


def _task(
    issue_id: int,
    labels: list[str] | None = None,
    body: str = "",
    state: TaskState = TaskState.BACKLOG,
) -> Task:
    return Task(id=str(issue_id), title=f"Issue #{issue_id}", body=body, state=state, labels=labels or [])


# ---------------------------------------------------------------------------
# assess_suitability: precedence and label-based modes
# ---------------------------------------------------------------------------


class TestAssessSuitabilityLabels:
    def test_interactive_recommended_label(self) -> None:
        task = _task(1, labels=["agent:interactive-recommended"])
        graph = DependencyGraph([task])
        result = assess_suitability(task, graph)
        assert result.mode == "interactive"


# ---------------------------------------------------------------------------
# assess_suitability: dependency-based blocking
# ---------------------------------------------------------------------------


class TestAssessSuitabilityDependencies:
    def test_done_dependency_does_not_block(self) -> None:
        tasks = [
            _task(1, state=TaskState.DONE),
            _task(2, body="## Dependencies\n- #1\n", state=TaskState.BACKLOG),
        ]
        graph = DependencyGraph(tasks)
        result = assess_suitability(graph.get_task(2), graph)
        assert result.mode == "unclassified"
        assert result.blocked_by == []

    def test_blocked_precedes_unclassified(self) -> None:
        tasks = [
            _task(1, state=TaskState.BACKLOG),
            _task(2, body="## Dependencies\n- #1\n", state=TaskState.BACKLOG),
        ]
        graph = DependencyGraph(tasks)
        result = assess_suitability(graph.get_task(2), graph)
        assert result.mode == "blocked"


class TestAssessSuitabilityNativeRelationships:
    def test_an_open_cross_repository_blocker_blocks_with_its_own_reason(self) -> None:
        graph = DependencyGraph([_task(2, labels=["agent:ready"])], external_blockers={2: {"b/repo#9", "a/repo#3"}})
        result = assess_suitability(graph.get_task(2), graph)
        assert result.mode == "blocked"
        assert result.blocked_by == []
        assert result.reasons == [
            {"source": "graph", "value": f"{CROSS_REPO_BLOCKER} a/repo#3"},
            {"source": "graph", "value": f"{CROSS_REPO_BLOCKER} b/repo#9"},
        ]


class TestAssessSuitabilityOnHold:
    """`agent:on-hold` is a non-state label: it reports `blocked` without any open dependency."""

    def test_on_hold_label_is_case_insensitive(self) -> None:
        task = _task(1, labels=["Agent:On-Hold"])
        result = assess_suitability(task, DependencyGraph([task]))
        assert result.mode == "blocked"


# ---------------------------------------------------------------------------
# assess_suitability: local assessment fallback
# ---------------------------------------------------------------------------


class TestAssessSuitabilityLocalAssessment:
    def test_local_interactive_recommended_blocks_when_no_label(self) -> None:
        task = _task(1)
        graph = DependencyGraph([task])
        result = assess_suitability(task, graph, local_assessment="interactive_recommended")
        assert result.mode == "interactive"

    def test_local_ready_is_autonomous(self) -> None:
        task = _task(1)
        graph = DependencyGraph([task])
        result = assess_suitability(task, graph, local_assessment="ready")
        assert result.mode == "autonomous"
        assert result.reasons == [{"source": "local_assessment", "value": "ready"}]


# ---------------------------------------------------------------------------
# consider_dependencies=False: the escape hatch for callers with no dependency data
# ---------------------------------------------------------------------------


class TestSuitabilityMode:
    def test_agent_eligible_modes_are_exactly_autonomous_and_unclassified(self) -> None:
        assert AGENT_ELIGIBLE_MODES == {SuitabilityMode.AUTONOMOUS, SuitabilityMode.UNCLASSIFIED}

    def test_non_numeric_task_id_is_blocked_not_crashing(self) -> None:
        """A Jira-style id can never be a graph node, so dependency data is unavailable."""
        task = Task(id="PROJ-42", title="x", labels=[])
        assert assess_suitability(task, DependencyGraph([])).mode == SuitabilityMode.BLOCKED


class TestUnsatisfiedDependenciesSharedWithDependencyGate:
    """`unsatisfied_dependencies()` is the one walk shared with `check_dependency_gate()`."""

    def test_epic_dependency_is_skipped(self) -> None:
        tasks = [_task(1, labels=["type: epic"], state=TaskState.BACKLOG), _task(2, body="## Dependencies\n- #1\n")]
        graph = DependencyGraph(tasks)
        assert unsatisfied_dependencies(2, graph) == []


class TestLocalAssessmentValuesMatchStorage:
    def test_local_assessment_literals_pinned_to_sole_writer(self) -> None:
        """A rename of a stored `task_assessments.suitability` value must fail

        CI here rather than silently falling through to `unclassified` (every
        unmatched `local_assessment` value fails open, since it stops
        blocking the issue).
        """
        from sova.knowledge.assessments import SUITABILITY_SHORTHANDS
        from sova.supervisor.suitability import _LOCAL_HUMAN_ONLY, _LOCAL_INTERACTIVE, _LOCAL_READY

        assert set(SUITABILITY_SHORTHANDS.values()) == {_LOCAL_READY, _LOCAL_INTERACTIVE, _LOCAL_HUMAN_ONLY}


# ---------------------------------------------------------------------------
# rank_next_tasks: the ranked "Up next" list
# ---------------------------------------------------------------------------


def _ranked_task(
    issue_id: int,
    *,
    labels: list[str] | None = None,
    state: TaskState = TaskState.RESEARCHED,
    body: str = "",
    milestone: str = "",
    ready: bool = True,
) -> Task:
    all_labels = list(labels or [])
    if ready:
        all_labels.append("agent:ready")
    return Task(
        id=str(issue_id),
        title=f"Issue #{issue_id}",
        body=body,
        state=state,
        labels=all_labels,
        milestone=milestone,
        priority=Priority.from_labels(all_labels),
    )


def _rank(
    tasks: list[Task],
    *,
    running: set[int] | None = None,
    open_prs: set[int] | None = None,
    limit: int | None = None,
) -> list[RankedTask]:
    graph = DependencyGraph(tasks)
    return rank_next_tasks(tasks, graph, running=running or set(), open_prs=open_prs or set(), limit=limit)


def _ids(ranked: list[RankedTask]) -> list[int]:
    return [int(r.task.id) for r in ranked]


class TestRankNextTasksPool:
    def test_non_numeric_tracker_id_is_skipped(self) -> None:
        jira = Task(id="PROJ-7", title="Jira", state=TaskState.RESEARCHED, labels=["agent:ready"])
        numeric = _ranked_task(1)
        graph = DependencyGraph([numeric])
        assert _ids(rank_next_tasks([jira, numeric], graph, running=set(), open_prs=set())) == [1]


class TestRankNextTasksOrdering:
    def test_multiple_priority_labels_resolve_to_the_most_urgent(self) -> None:
        tasks = [
            _ranked_task(1, labels=["priority: medium"]),
            _ranked_task(2, labels=["priority: low", "priority: critical"]),
        ]
        assert _ids(_rank(tasks)) == [2, 1]


class TestRankNextTasksLimit:
    def test_limit_truncates_but_keeps_full_ordering_ranks(self) -> None:
        ranked = _rank([_ranked_task(n) for n in range(1, 8)], limit=3)
        assert _ids(ranked) == [1, 2, 3]
        assert [r.rank for r in ranked] == [1, 2, 3]


class TestUnblockCount:
    def _unblocks(self, tasks: list[Task], issue: int) -> int:
        ranked = {int(r.task.id): r for r in _rank(tasks)}
        return ranked[issue].unblocks

    def test_a_shared_dependent_is_counted_once(self) -> None:
        tasks = [
            _ranked_task(1),
            _ranked_task(2, state=TaskState.BACKLOG, ready=False, body="## Dependencies\n- #1\n"),
            _ranked_task(3, state=TaskState.BACKLOG, ready=False, body="## Dependencies\n- #1\n"),
            _ranked_task(4, state=TaskState.BACKLOG, ready=False, body="## Dependencies\n- #2\n- #3\n"),
        ]
        assert self._unblocks(tasks, 1) == 3


class TestWhy:
    def test_priority_unblocks_and_state_in_fixed_order(self) -> None:
        tasks = [
            _ranked_task(1, labels=["priority: high"]),
            _ranked_task(2, state=TaskState.BACKLOG, ready=False, body="## Dependencies\n- #1\n"),
            _ranked_task(3, state=TaskState.BACKLOG, ready=False, body="## Dependencies\n- #1\n"),
            _ranked_task(4, state=TaskState.BACKLOG, ready=False, body="## Dependencies\n- #2\n"),
        ]
        assert _rank(tasks)[0].why == ["priority:high", "unblocks:3", "state:researched"]

    def test_unblocks_token_is_omitted_at_zero(self) -> None:
        assert _rank([_ranked_task(1, labels=["priority: low"])])[0].why == ["priority:low", "state:researched"]

    def test_phase_zero_keeps_its_token(self) -> None:
        assert "phase:0" in _rank([_ranked_task(1, milestone="Phase 0: Bootstrap")])[0].why


class TestUnclassifiedCount:
    """The count half of `rank_and_count_next_tasks()`."""

    @staticmethod
    def _count(tasks: list[Task], *, running: set[int] | None = None, open_prs: set[int] | None = None) -> int:
        _ranked, unclassified = rank_and_count_next_tasks(
            tasks, DependencyGraph(tasks), running=running or set(), open_prs=open_prs or set()
        )
        return unclassified

    def test_running_and_open_pr_issues_are_not_counted(self) -> None:
        tasks = [_ranked_task(n, ready=False) for n in (1, 2, 3)]
        assert self._count(tasks, running={1}, open_prs={2}) == 1


class TestLabelsReplacedBy:
    def test_the_suitability_labels_replace_each_other_and_no_other_label(self) -> None:
        names = {"agent:ready", "agent:interactive-recommended", "agent:human-only"}
        for label in names:
            assert sorted(labels_replaced_by(label)) == sorted(names - {label})
        assert labels_replaced_by("Agent:Ready") == labels_replaced_by("agent:ready"), "label names ignore case"
        assert labels_replaced_by("agent:on-hold") == []
