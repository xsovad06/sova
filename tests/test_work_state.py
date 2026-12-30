"""work_stage(): the one stage an issue gets on the Work board, and the precedence between stages."""

from __future__ import annotations

import pytest

from sova.adapters.base import Task, TaskState
from sova.supervisor.dependency_graph import DependencyGraph
from sova.supervisor.suitability import SuitabilityMode, assess_suitability
from sova.work.state import WorkStage, work_stage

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
