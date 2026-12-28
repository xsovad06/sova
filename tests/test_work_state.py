"""work_stage(): the one stage an issue gets on the Work board, and the precedence between stages."""

from __future__ import annotations

import itertools

import pytest

from sova.adapters.base import Task, TaskState
from sova.core.state import TaskStatus
from sova.supervisor.dependency_graph import DependencyGraph
from sova.supervisor.suitability import SuitabilityMode, assess_suitability
from sova.work.state import WorkItemState, WorkStage, work_stage

_STATES = sorted({*(s.value for s in WorkItemState), *(s.value for s in TaskState), "not_a_state", ""})
_MODES = [None, *(m.value for m in SuitabilityMode), "not_a_mode"]
_RUN_STATUSES = [None, *(s.value for s in TaskStatus), "not_a_status"]


@pytest.mark.parametrize("state", _STATES)
def test_every_input_gets_exactly_one_stage(state: str) -> None:
    for mode, run_status, queued in itertools.product(_MODES, _RUN_STATUSES, (False, True)):
        assert work_stage(state, mode, run_status, queued=queued) in set(WorkStage), (state, mode, run_status, queued)


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        # 1. done outranks everything
        (
            {"state": "merged", "mode": "unclassified", "run_status": "failed", "queued": True, "active_run": True},
            "done",
        ),
        ({"state": "on_qa", "mode": "human"}, "done"),
        # 2. running outranks review, needs and the lanes
        ({"state": "agent_running", "mode": "epic", "run_status": "failed", "queued": True}, "running"),
        ({"state": "in_progress"}, "running"),
        ({"state": "in_progress", "run_status": "done"}, "running"),
        # an in-progress issue whose latest run failed has no agent: it needs the user (Resume), not Running
        ({"state": "in_progress", "run_status": "failed"}, "needs"),
        ({"state": "agent_running", "run_status": "failed"}, "running"),
        ({"state": "pr_conflicted", "active_run": True}, "running"),
        # 3. review outranks a failed run and the queue
        ({"state": "pr_ci_failed", "run_status": "failed", "queued": True}, "review"),
        ({"state": "in_review", "mode": "unclassified"}, "review"),
        # 4. needs: merge-ready PR, spec awaiting approval, exhausted budget, stale in-review label or failed latest run
        ({"state": "pr_ready_to_merge", "mode": "interactive", "queued": True}, "needs"),
        ({"state": "spec_review", "mode": "autonomous"}, "needs"),
        ({"state": "pr_review_exhausted"}, "needs"),
        ({"state": "pr_merged_issue_open", "mode": "autonomous", "queued": True}, "needs"),
        ({"state": "in_review_no_pr", "mode": "autonomous", "queued": True}, "needs"),
        ({"state": "triaged", "mode": "autonomous", "run_status": "failed", "queued": True}, "needs"),
        ({"state": "triaged", "mode": "unclassified", "run_status": "failed"}, "needs"),
        # a later successful run replaces the latest run, so it is no failure
        ({"state": "triaged", "mode": "autonomous", "run_status": "done"}, "next"),
        # an interactive issue a dependency blocks stays in the column a run, a PR or a failed run puts it in
        ({"state": "agent_running", "mode": "blocked", "label_mode": "interactive"}, "running"),
        ({"state": "pr_ci_running", "mode": "blocked", "label_mode": "interactive"}, "review"),
        ({"state": "triaged", "mode": "blocked", "label_mode": "interactive", "run_status": "failed"}, "needs"),
        # 5. the issues not cleared for an agent outrank blocked and queued
        ({"state": "triaged", "mode": "unclassified", "queued": True}, "unsorted"),
        ({"state": "triaged", "mode": "human", "queued": True}, "human"),
        ({"state": "researched", "mode": "interactive", "queued": True}, "interactive"),
        ({"state": "researched", "mode": "blocked", "label_mode": "interactive", "queued": True}, "interactive"),
        ({"state": "triaged", "mode": "blocked", "label_mode": "unclassified", "queued": True}, "unsorted"),
        ({"state": "human_only", "mode": "blocked", "label_mode": "unclassified"}, "human"),
        ({"state": "human_only", "mode": "blocked", "label_mode": "interactive"}, "human"),
        ({"state": "human_only", "mode": "blocked"}, "human"),
        ({"state": "human_only"}, "human"),
        ({"state": "human_only", "mode": "epic"}, "unsorted"),
        # an unlabeled issue a dependency blocks stays in the column a failed run puts it in
        ({"state": "triaged", "mode": "blocked", "label_mode": "unclassified", "run_status": "failed"}, "needs"),
        # 6. blocked outranks queued
        ({"state": "triaged", "mode": "blocked", "label_mode": "autonomous", "queued": True}, "blocked"),
        ({"state": "triaged", "mode": "blocked", "queued": True}, "blocked"),
        # 7. queued, then 8. next
        ({"state": "researched", "mode": "autonomous", "queued": True}, "queued"),
        ({"state": "researched", "mode": "autonomous"}, "next"),
        ({"state": "backlog", "mode": None}, "next"),
        ({"state": "never_heard_of_it", "mode": "never_heard_of_it"}, "next"),
    ],
)
def test_precedence(kwargs: dict, expected: str) -> None:
    assert (
        work_stage(
            kwargs["state"],
            kwargs.get("mode"),
            kwargs.get("run_status"),
            queued=kwargs.get("queued", False),
            active_run=kwargs.get("active_run", False),
            label_mode=kwargs.get("label_mode"),
        )
        == expected
    )


# (labels, stage with nothing open to wait for, stage with an open dependency), at least one row per mode.
_STAGE_BY_LABELS = [
    pytest.param(["agent:ready"], "next", "blocked", id="autonomous"),
    pytest.param(["agent:interactive-recommended"], "interactive", "interactive", id="interactive"),
    pytest.param(["agent:human-only"], "human", "human", id="human"),
    pytest.param(["type: epic"], "unsorted", "unsorted", id="epic"),
    pytest.param(["type: epic", "agent:interactive-recommended"], "unsorted", "unsorted", id="labeled-epic"),
    pytest.param([], "unsorted", "unsorted", id="unclassified"),
    pytest.param(["agent:on-hold", "agent:ready"], "blocked", "blocked", id="autonomous-on-hold"),
    pytest.param(["agent:on-hold", "agent:interactive-recommended"], "blocked", "blocked", id="interactive-on-hold"),
]


def _classified_stage(labels: list[str], *, waits: bool) -> tuple[SuitabilityMode, WorkStage]:
    """The mode and stage the real classifier gives a triaged issue with these labels."""
    task = Task(
        id="1", title="x", state=TaskState.TRIAGED, labels=labels, body="## Dependencies\n- #2\n" if waits else ""
    )
    graph = DependencyGraph([task, Task(id="2", title="blocker", state=TaskState.TRIAGED)])
    mode = assess_suitability(task, graph).mode
    return mode, work_stage(task.state, mode, label_mode=assess_suitability(task, consider_dependencies=False).mode)


@pytest.mark.parametrize(("labels", "free", "waiting"), _STAGE_BY_LABELS)
def test_stage_of_every_mode_with_and_without_an_open_dependency(labels: list[str], free: str, waiting: str) -> None:
    assert _classified_stage(labels, waits=False)[1] == free
    assert _classified_stage(labels, waits=True)[1] == waiting


def test_the_stage_table_covers_every_mode() -> None:
    rows = [param.values[0] for param in _STAGE_BY_LABELS]
    assert {_classified_stage(labels, waits=waits)[0] for labels in rows for waits in (False, True)} == set(
        SuitabilityMode
    )


def test_stage_order_is_the_board_column_order() -> None:
    assert [s.value for s in WorkStage] == [
        "next",
        "queued",
        "running",
        "review",
        "needs",
        "interactive",
        "human",
        "unsorted",
        "blocked",
        "done",
    ]


class TestStartAction:
    """start_action(): the run a card's Start button launches is the one the issue's stage calls for (#1418)."""

    @pytest.mark.parametrize(
        ("state", "role", "label"),
        [
            ("backlog", "triage", "Triage"),
            ("triaged", "researcher", "Research"),
            ("researched", "developer", "Develop"),
            ("in_progress", "developer", "Resume"),
        ],
    )
    def test_a_pre_pr_state_starts_the_agent_its_stage_needs(self, state: str, role: str, label: str) -> None:
        from sova.work.state import start_action

        action = start_action(state, 1418)

        assert action is not None
        assert action["handler"] == "start_agent"
        assert action["handler_args"] == {"role": role, "issue": "1418"}
        assert action["label"] == label

    @pytest.mark.parametrize(
        "state", ["needs_spec", "human_only", "done", "agent_running", "pr_ci_running", "pr_ready_to_merge", "", "?"]
    )
    def test_no_run_starts_from_a_parked_pr_or_unknown_state(self, state: str) -> None:
        from sova.work.state import start_action

        assert start_action(state, 7) is None
