"""Tests for sova.supervisor.dependency_graph: DAG engine and API endpoints."""

from __future__ import annotations

import asyncio
import json
import re
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

from sova.adapters.base import AdapterError, NativeRelationships, Task, TaskState
from sova.adapters.jira import JiraAdapter
from sova.adapters.priority import Priority
from sova.supervisor.dependency_graph import (
    _GRAPH_ISSUE_LIMIT,
    DependencyGraph,
    _get_spec_meta,
    _graph_cache,
    _graph_cache_generation,
    build_dependency_graph,
    invalidate_graph_cache,
    is_human_only,
    is_interactive_recommended,
    is_ready,
    parse_dependencies,
)
from sova.supervisor.labels import is_on_hold
from sova.supervisor.suitability import (
    CROSS_REPO_BLOCKER,
    RELATIONSHIPS_UNVERIFIED,
    Suitability,
    SuitabilityMode,
    assess_suitability,
    rank_next_tasks,
)


@pytest.fixture(autouse=True)
def _clear_graph_cache():
    """Prevent graph cache leaking between tests."""
    _graph_cache.clear()
    _graph_cache_generation.clear()
    yield
    _graph_cache.clear()
    _graph_cache_generation.clear()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _task(
    issue_id: int,
    title: str = "",
    body: str = "",
    state: TaskState = TaskState.BACKLOG,
    milestone: str = "",
    labels: list[str] | None = None,
) -> Task:
    labels = labels or []
    return Task(
        id=str(issue_id),
        title=title or f"Issue #{issue_id}",
        body=body,
        state=state,
        milestone=milestone,
        labels=labels,
        priority=Priority.from_labels(labels),
    )


# ---------------------------------------------------------------------------
# parse_dependencies
# ---------------------------------------------------------------------------


class TestParseDependencies:
    @pytest.mark.parametrize(
        ("body", "expected"),
        [
            pytest.param("", set(), id="no-body"),
            pytest.param("## Summary\nSome text\n## Tasks\n- Do stuff", set(), id="no-dependencies-section"),
            pytest.param("## Dependencies\n\n## Next Section\nStuff", set(), id="empty-dependencies-section"),
            pytest.param("## Dependencies\n- #100\n", {100}, id="single-dep"),
            pytest.param("## Dependencies\n- #100\n- #101\n- #102\n", {100, 101, 102}, id="multiple-deps"),
            pytest.param("## Dependencies\n- Depends on #100 and #101\n", {100, 101}, id="inline-refs"),
            pytest.param("## Dependencies\n- #100\n## Other\n- #200\n", {100}, id="stops-at-next-heading"),
            pytest.param(
                "## Dependencies\n- depends on issue 100\n- see number 200\n", set(), id="malformed-refs-ignored"
            ),
            pytest.param("## dependencies\n- #42\n", {42}, id="case-insensitive-heading"),
            pytest.param(
                "## Dependencies\n- #10\n## Other\ntext\n## Dependencies\n- #20\n",
                {10},
                id="multiple-sections-uses-first",
            ),
            pytest.param(
                "## Dependencies\n- #100 (blocker)\n- see issue 200\n- #300\n",
                {100, 300},
                id="mixed-valid-and-invalid",
            ),
            # '## Code Dependencies' (code-level) must not match the issue-level parser.
            pytest.param(
                "## Code Dependencies\n- utils.parse_dependencies()\n- models.Task\n",
                set(),
                id="code-dependencies-not-matched",
            ),
            # Both sections coexist: only '## Dependencies' is parsed for issue refs.
            pytest.param(
                "## Code Dependencies\n- utils.module\n\n## Dependencies\n- #42\n",
                {42},
                id="code-dependencies-does-not-interfere",
            ),
            # Parser is order-agnostic: Dependencies before Code Dependencies works too.
            pytest.param(
                "## Dependencies\n- #42\n\n## Code Dependencies\n- utils.module\n",
                {42},
                id="code-dependencies-does-not-interfere-reversed-order",
            ),
        ],
    )
    def test_parses(self, body: str, expected: set[int]) -> None:
        assert parse_dependencies(body) == expected

    def test_self_reference_excluded(self) -> None:
        body = "## Dependencies\n- #50\n- #100\n"
        assert parse_dependencies(body, exclude_self=50) == {100}

    def test_multiple_sections_logs_warning(self) -> None:
        body = "## Dependencies\n- #10\n## Other\ntext\n## Dependencies\n- #20\n"
        with patch("sova.supervisor.dependency_graph.log") as mock_log:
            result = parse_dependencies(body)
        assert result == {10}
        mock_log.warning.assert_called_once()
        assert mock_log.warning.call_args[0][0] == "dependency_graph.multiple_dependencies_sections"

    def test_spec_template_uses_code_dependencies_heading(self) -> None:
        """Spec templates must use '## Code Dependencies' to avoid collision."""
        from sova.commands.catalog import get_canonical_dir

        repo_root = Path(__file__).resolve().parent.parent
        for template_path in [
            get_canonical_dir() / "spec.md",
            repo_root / ".claude" / "commands" / "spec.md",
        ]:
            content = template_path.read_text(encoding="utf-8")
            assert "## Code Dependencies" in content, f"{template_path.name} still uses '## Dependencies'"
            assert re.search(r"^## Dependencies\s*$", content, re.MULTILINE | re.IGNORECASE) is None, (
                f"{template_path.name} has bare '## Dependencies' heading"
            )


# ---------------------------------------------------------------------------
# DependencyGraph
# ---------------------------------------------------------------------------


class TestDependencyGraph:
    def test_empty_graph(self) -> None:
        graph = DependencyGraph([])
        assert graph.nodes == []
        assert graph.edges == []
        assert graph.validate().valid is True
        assert graph.get_ready_tasks() == []
        assert graph.get_parallel_groups() == []

    def test_single_task_no_deps(self) -> None:
        graph = DependencyGraph([_task(1)])
        assert graph.nodes == [1]
        assert graph.edges == []
        assert graph.get_ready_tasks() == [1]
        assert graph.validate().valid is True

    def test_linear_chain(self) -> None:
        # 3 depends on 2, 2 depends on 1
        tasks = [
            _task(1, body=""),
            _task(2, body="## Dependencies\n- #1\n"),
            _task(3, body="## Dependencies\n- #2\n"),
        ]
        graph = DependencyGraph(tasks)
        assert graph.edges == [(2, 1), (3, 2)]
        assert graph.get_dependencies(3) == {2}
        assert graph.get_dependencies(2) == {1}
        assert graph.get_dependents(1) == {2}
        assert graph.get_dependents(2) == {3}

    def test_ready_tasks_all_deps_open(self) -> None:
        tasks = [
            _task(1, state=TaskState.BACKLOG),
            _task(2, body="## Dependencies\n- #1\n", state=TaskState.BACKLOG),
        ]
        graph = DependencyGraph(tasks)
        # Only task 1 is ready (no deps)
        assert graph.get_ready_tasks() == [1]

    def test_ready_tasks_dep_done(self) -> None:
        tasks = [
            _task(1, state=TaskState.DONE),
            _task(2, body="## Dependencies\n- #1\n", state=TaskState.BACKLOG),
        ]
        graph = DependencyGraph(tasks)
        # Task 1 is done (excluded), task 2 is ready
        assert graph.get_ready_tasks() == [2]

    def test_ready_tasks_missing_dep_blocks(self) -> None:
        # Task 2 depends on #999 which is not in the graph
        tasks = [
            _task(2, body="## Dependencies\n- #999\n", state=TaskState.BACKLOG),
        ]
        graph = DependencyGraph(tasks)
        # Missing dep blocks readiness (fail-closed)
        assert graph.get_ready_tasks() == []

    def test_done_tasks_excluded_from_ready(self) -> None:
        tasks = [_task(1, state=TaskState.DONE)]
        graph = DependencyGraph(tasks)
        assert graph.get_ready_tasks() == []

    def test_in_progress_excluded_from_ready(self) -> None:
        tasks = [_task(1, state=TaskState.IN_PROGRESS)]
        graph = DependencyGraph(tasks)
        assert graph.get_ready_tasks() == []

    def test_on_qa_excluded_from_ready(self) -> None:
        graph = DependencyGraph([_task(1, state=TaskState.ON_QA)])
        assert graph.get_ready_tasks() == []

    def test_in_review_excluded_from_ready(self) -> None:
        tasks = [_task(1, state=TaskState.IN_REVIEW)]
        graph = DependencyGraph(tasks)
        assert graph.get_ready_tasks() == []

    def test_human_only_excluded_from_ready(self) -> None:
        tasks = [_task(1, state=TaskState.HUMAN_ONLY)]
        graph = DependencyGraph(tasks)
        assert graph.get_ready_tasks() == []

    def test_epic_excluded_from_ready(self) -> None:
        """Epics should never be included in ready tasks, regardless of state."""
        tasks = [_task(1, state=TaskState.BACKLOG, labels=["type: epic"])]
        graph = DependencyGraph(tasks)
        assert graph.get_ready_tasks() == []

    def test_triaged_included_in_ready(self) -> None:
        tasks = [_task(1, state=TaskState.TRIAGED)]
        graph = DependencyGraph(tasks)
        assert graph.get_ready_tasks() == [1]

    def test_mixed_states_ready_filtering(self) -> None:
        tasks = [
            _task(1, state=TaskState.DONE),
            _task(2, state=TaskState.IN_PROGRESS),
            _task(3, state=TaskState.BACKLOG),
            _task(4, state=TaskState.IN_REVIEW),
            _task(5, state=TaskState.TRIAGED),
        ]
        graph = DependencyGraph(tasks)
        assert graph.get_ready_tasks() == [3, 5]

    def test_cycle_detection(self) -> None:
        tasks = [
            _task(1, body="## Dependencies\n- #2\n"),
            _task(2, body="## Dependencies\n- #1\n"),
        ]
        graph = DependencyGraph(tasks)
        result = graph.validate()
        assert result.valid is False
        assert sorted(result.cycle_members) == [1, 2]

    def test_three_node_cycle(self) -> None:
        tasks = [
            _task(1, body="## Dependencies\n- #3\n"),
            _task(2, body="## Dependencies\n- #1\n"),
            _task(3, body="## Dependencies\n- #2\n"),
        ]
        graph = DependencyGraph(tasks)
        result = graph.validate()
        assert result.valid is False
        assert sorted(result.cycle_members) == [1, 2, 3]

    def test_missing_refs_detected(self) -> None:
        tasks = [
            _task(1, body="## Dependencies\n- #999\n"),
        ]
        graph = DependencyGraph(tasks)
        result = graph.validate()
        assert result.valid is False
        assert result.missing_refs == [999]

    def test_chain_linear(self) -> None:
        tasks = [
            _task(1),
            _task(2, body="## Dependencies\n- #1\n"),
            _task(3, body="## Dependencies\n- #2\n"),
        ]
        graph = DependencyGraph(tasks)
        chain = graph.get_chain(3)
        assert chain == [1, 2, 3]

    def test_chain_diamond(self) -> None:
        # 4 depends on 2 and 3; both 2 and 3 depend on 1
        tasks = [
            _task(1),
            _task(2, body="## Dependencies\n- #1\n"),
            _task(3, body="## Dependencies\n- #1\n"),
            _task(4, body="## Dependencies\n- #2\n- #3\n"),
        ]
        graph = DependencyGraph(tasks)
        chain = graph.get_chain(4)
        # 1 must come before 2 and 3, all before 4
        assert chain[0] == 1
        assert chain[-1] == 4
        assert set(chain) == {1, 2, 3, 4}

    def test_chain_single_node(self) -> None:
        graph = DependencyGraph([_task(5)])
        assert graph.get_chain(5) == [5]

    def test_parallel_groups_linear(self) -> None:
        tasks = [
            _task(1),
            _task(2, body="## Dependencies\n- #1\n"),
            _task(3, body="## Dependencies\n- #2\n"),
        ]
        graph = DependencyGraph(tasks)
        groups = graph.get_parallel_groups()
        assert len(groups) == 3
        assert groups[0].tier == 0
        assert groups[0].task_ids == [1]
        assert groups[1].tier == 1
        assert groups[1].task_ids == [2]
        assert groups[2].tier == 2
        assert groups[2].task_ids == [3]

    def test_parallel_groups_wide(self) -> None:
        # 3 independent tasks
        tasks = [_task(1), _task(2), _task(3)]
        graph = DependencyGraph(tasks)
        groups = graph.get_parallel_groups()
        assert len(groups) == 1
        assert groups[0].tier == 0
        assert groups[0].task_ids == [1, 2, 3]

    def test_parallel_groups_diamond(self) -> None:
        tasks = [
            _task(1),
            _task(2, body="## Dependencies\n- #1\n"),
            _task(3, body="## Dependencies\n- #1\n"),
            _task(4, body="## Dependencies\n- #2\n- #3\n"),
        ]
        graph = DependencyGraph(tasks)
        groups = graph.get_parallel_groups()
        assert len(groups) == 3
        assert groups[0].task_ids == [1]
        assert sorted(groups[1].task_ids) == [2, 3]
        assert groups[2].task_ids == [4]

    def test_to_dict_structure(self) -> None:
        tasks = [
            _task(1, title="Base", state=TaskState.DONE),
            _task(2, title="Feature", body="## Dependencies\n- #1\n"),
        ]
        graph = DependencyGraph(tasks)
        d = graph.to_dict()
        assert "nodes" in d
        assert "edges" in d
        assert "ready" in d
        assert "parallel_groups" in d
        assert "validation" in d
        assert len(d["nodes"]) == 2
        assert d["edges"] == [{"from": 2, "to": 1}]
        assert d["ready"] == [2]
        assert d["validation"]["valid"] is True

    def test_to_dict_node_has_body_excerpt(self) -> None:
        """Each node should include a short body excerpt for the action drawer."""
        long_body = "x" * 200
        tasks = [_task(1, body=long_body)]
        graph = DependencyGraph(tasks)
        node = graph.to_dict()["nodes"][0]
        assert "body_excerpt" in node
        assert len(node["body_excerpt"]) <= 100

    def test_to_dict_node_body_excerpt_strips_deps_section(self) -> None:
        """body_excerpt should not include the Dependencies header noise."""
        body = "Fix the login page.\n\n## Dependencies\n- #2\n"
        tasks = [_task(1, body=body)]
        node = DependencyGraph(tasks).to_dict()["nodes"][0]
        assert node["body_excerpt"].startswith("Fix")

    def test_to_dict_node_body_excerpt_empty_body(self) -> None:
        tasks = [_task(1, body="")]
        node = DependencyGraph(tasks).to_dict()["nodes"][0]
        assert node["body_excerpt"] == ""

    def test_to_dict_node_has_available_actions(self) -> None:
        """Each node should expose the actions available given its current state."""
        tasks = [
            _task(0, state=TaskState.BACKLOG),
            _task(1, state=TaskState.TRIAGED),
            _task(2, state=TaskState.RESEARCHED),
            _task(3, state=TaskState.IN_REVIEW),
            _task(4, state=TaskState.IN_PROGRESS),
            _task(5, state=TaskState.DONE),
            _task(6, state=TaskState.NEEDS_SPEC),
            _task(7, state=TaskState.ON_QA),
        ]
        d = DependencyGraph(tasks).to_dict()
        by_id = {n["id"]: n["available_actions"] for n in d["nodes"]}
        assert any(a["role"] == "triage" for a in by_id[0])
        assert any(a["role"] == "researcher" for a in by_id[1])
        assert any(a["role"] == "developer" for a in by_id[2])
        assert any(a["role"] == "integrate-pr" for a in by_id[3])
        assert by_id[4] == []
        assert by_id[5] == []
        # NEEDS_SPEC is a parked hand-off state: the researcher only accepts TRIAGED, so no researcher action.
        assert by_id[6] == []
        assert by_id[7] == []

    def test_backlog_node_has_triage_action(self) -> None:
        """BACKLOG nodes should expose a Triage action."""
        tasks = [_task(1, state=TaskState.BACKLOG)]
        d = DependencyGraph(tasks).to_dict()
        node = d["nodes"][0]
        actions = node["available_actions"]
        assert len(actions) == 1
        assert actions[0]["id"] == "triage"
        assert actions[0]["label"] == "Triage"
        assert actions[0]["role"] == "triage"

    def test_to_dict_no_pr_map_backward_compatible(self) -> None:
        """to_dict without pr_map returns nodes without PR fields."""
        tasks = [_task(1, state=TaskState.IN_REVIEW)]
        node = DependencyGraph(tasks).to_dict()["nodes"][0]
        assert "pr_number" not in node
        assert "pr_state" not in node

    def test_to_dict_pr_enrichment(self) -> None:
        """Nodes with linked PRs include pr_number, pr_url, pr_state, pr_state_label."""
        tasks = [_task(1, state=TaskState.IN_REVIEW), _task(2, state=TaskState.BACKLOG)]
        pr_map = {
            1: {
                "pr_number": 42,
                "pr_url": "https://github.com/test/pull/42",
                "pr_state": "approved_ci_green",
                "pr_state_label": "Ready to Merge",
            },
        }
        d = DependencyGraph(tasks).to_dict(pr_map=pr_map)
        by_id = {n["id"]: n for n in d["nodes"]}
        assert by_id[1]["pr_number"] == 42
        assert by_id[1]["pr_state"] == "approved_ci_green"
        assert by_id[1]["pr_url"] == "https://github.com/test/pull/42"
        # Node without PR should not have PR fields
        assert "pr_number" not in by_id[2]

    def test_to_dict_pr_state_overrides_actions_for_in_review(self) -> None:
        """IN_REVIEW nodes with PR state get PR-aware actions."""
        tasks = [_task(1, state=TaskState.IN_REVIEW)]
        pr_map = {1: {"pr_number": 42, "pr_url": "", "pr_state": "approved_ci_green", "pr_state_label": ""}}
        pr_actions = {
            "approved_ci_green": [{"id": "integrate-pr", "label": "Integrate PR", "role": "integrate-pr"}],
            "changes_requested": [{"id": "address-pr", "label": "Address PR", "role": "address-pr"}],
        }
        d = DependencyGraph(tasks).to_dict(pr_map=pr_map, pr_state_actions=pr_actions)
        node = d["nodes"][0]
        assert len(node["available_actions"]) == 1
        assert node["available_actions"][0]["role"] == "integrate-pr"

    def test_to_dict_pr_state_action_url_substitutes_issue_id(self) -> None:
        """An action's "{issue}" URL placeholder is filled with the node's own
        issue id, so the rebase button posts to the right issue's endpoint."""
        tasks = [_task(30, state=TaskState.IN_REVIEW)]
        pr_map = {30: {"pr_number": 7, "pr_url": "", "pr_state": "conflicted", "pr_state_label": ""}}
        pr_actions = {
            "conflicted": [
                {"id": "trigger-rebase", "label": "Rebase", "type": "api", "url": "/work/issue/{issue}/rebase"}
            ],
        }
        d = DependencyGraph(tasks).to_dict(pr_map=pr_map, pr_state_actions=pr_actions)
        node = d["nodes"][0]
        assert node["available_actions"][0]["url"] == "/work/issue/30/rebase"

    def test_to_dict_pr_state_no_override_for_non_in_review(self) -> None:
        """Nodes not IN_REVIEW keep state-based actions even if PR is linked."""
        tasks = [_task(1, state=TaskState.IN_PROGRESS)]
        pr_map = {1: {"pr_number": 42, "pr_url": "", "pr_state": "ci_running", "pr_state_label": ""}}
        pr_actions = {"ci_running": []}
        d = DependencyGraph(tasks).to_dict(pr_map=pr_map, pr_state_actions=pr_actions)
        node = d["nodes"][0]
        # IN_PROGRESS has no static actions, and PR should not override
        assert node["available_actions"] == []

    def test_self_reference_filtered(self) -> None:
        tasks = [_task(5, body="## Dependencies\n- #5\n- #10\n")]
        graph = DependencyGraph(tasks)
        assert graph.get_dependencies(5) == {10}

    def test_parallel_groups_with_cycle(self) -> None:
        # Cycle between 1 and 2; node 3 depends on 1
        tasks = [
            _task(1, body="## Dependencies\n- #2\n"),
            _task(2, body="## Dependencies\n- #1\n"),
            _task(3),
        ]
        graph = DependencyGraph(tasks)
        groups = graph.get_parallel_groups()
        # Only node 3 (no deps) should appear; cycle nodes are skipped
        assert len(groups) == 1
        assert groups[0].task_ids == [3]

    def test_build_in_degree(self) -> None:
        tasks = [
            _task(1),
            _task(2, body="## Dependencies\n- #1\n"),
        ]
        graph = DependencyGraph(tasks)
        in_deg = graph._build_in_degree({1, 2})
        assert in_deg[1] == 0
        assert in_deg[2] == 1

    def test_collect_transitive_deps(self) -> None:
        tasks = [
            _task(1),
            _task(2, body="## Dependencies\n- #1\n"),
            _task(3, body="## Dependencies\n- #2\n"),
            _task(4),  # unrelated
        ]
        graph = DependencyGraph(tasks)
        visited = graph._collect_transitive_deps(3)
        assert visited == {1, 2, 3}

    def test_topo_sort(self) -> None:
        tasks = [
            _task(1),
            _task(2, body="## Dependencies\n- #1\n"),
        ]
        graph = DependencyGraph(tasks)
        node_ids = {1, 2}
        in_deg = graph._build_in_degree(node_ids)
        order = graph._topo_sort(node_ids, in_deg)
        assert order == [1, 2]

    def test_get_ready_tasks_partial_deps_done(self) -> None:
        # Task 3 depends on 1 (done) and 2 (not done): not ready
        tasks = [
            _task(1, state=TaskState.DONE),
            _task(2, state=TaskState.BACKLOG),
            _task(3, body="## Dependencies\n- #1\n- #2\n", state=TaskState.BACKLOG),
        ]
        graph = DependencyGraph(tasks)
        assert graph.get_ready_tasks() == [2]

    def test_epic_dependency_does_not_block_children(self) -> None:
        """Children of an epic should be ready even when the epic is not DONE."""
        tasks = [
            _task(99, state=TaskState.HUMAN_ONLY, labels=["type: epic", "agent:human-only"]),
            _task(1, body="## Dependencies\n- Part of #99\n", state=TaskState.BACKLOG),
            _task(2, body="## Dependencies\n- Part of #99\n", state=TaskState.BACKLOG),
        ]
        graph = DependencyGraph(tasks)
        assert graph.get_ready_tasks() == [1, 2]

    def test_epic_dependency_mixed_with_real_dependency(self) -> None:
        """Epic dep is skipped but a real non-done dep still blocks."""
        tasks = [
            _task(99, state=TaskState.HUMAN_ONLY, labels=["type: epic"]),
            _task(10, state=TaskState.BACKLOG),
            _task(1, body="## Dependencies\n- #99\n- #10\n", state=TaskState.BACKLOG),
        ]
        graph = DependencyGraph(tasks)
        assert 1 not in graph.get_ready_tasks()

    def test_has_task(self) -> None:
        graph = DependencyGraph([_task(42)])
        assert graph.has_task(42) is True
        assert graph.has_task(99) is False

    def test_get_task_none(self) -> None:
        graph = DependencyGraph([_task(1)])
        assert graph.get_task(1) is not None
        assert graph.get_task(99) is None

    def test_to_dict_agent_enrichment(self) -> None:
        tasks = [_task(1, state=TaskState.IN_PROGRESS), _task(2, state=TaskState.BACKLOG)]
        agent_map = {1: {"run_id": 42, "role": "developer", "status": "running", "elapsed_seconds": 120}}
        d = DependencyGraph(tasks).to_dict(agent_map=agent_map)
        by_id = {n["id"]: n for n in d["nodes"]}
        assert by_id[1]["agent_running"] is True
        assert by_id[1]["agent_run_id"] == 42
        assert by_id[1]["agent_role"] == "developer"
        assert by_id[1]["agent_elapsed_seconds"] == 120
        assert "agent_running" not in by_id[2]

    def test_to_dict_handoff_enrichment(self) -> None:
        tasks = [_task(1, state=TaskState.IN_REVIEW), _task(2, state=TaskState.BACKLOG)]
        handoff_map = {1: {"next_action": "Address PR"}}
        d = DependencyGraph(tasks).to_dict(handoff_map=handoff_map)
        by_id = {n["id"]: n for n in d["nodes"]}
        assert by_id[1]["handoff_pending"] is True
        assert by_id[1]["handoff_action"] == "Address PR"
        assert "handoff_pending" not in by_id[2]

    def test_to_dict_last_run_enrichment(self) -> None:
        tasks = [_task(1, state=TaskState.BACKLOG), _task(2, state=TaskState.BACKLOG)]
        last_run_map = {1: {"run_id": 99, "status": "failed"}}
        d = DependencyGraph(tasks).to_dict(last_run_map=last_run_map)
        by_id = {n["id"]: n for n in d["nodes"]}
        assert by_id[1]["last_run_status"] == "failed"
        assert by_id[1]["last_run_id"] == 99
        assert "last_run_status" not in by_id[2]

    def test_to_dict_no_enrichment_maps_backward_compatible(self) -> None:
        tasks = [_task(1, state=TaskState.IN_PROGRESS)]
        node = DependencyGraph(tasks).to_dict()["nodes"][0]
        assert "agent_running" not in node
        assert "handoff_pending" not in node
        assert "last_run_status" not in node

    def test_to_dict_all_enrichments_combined(self) -> None:
        tasks = [_task(1, state=TaskState.IN_PROGRESS)]
        pr_map = {1: {"pr_number": 10, "pr_url": "", "pr_state": "ci_running", "pr_state_label": ""}}
        agent_map = {1: {"run_id": 5, "role": "developer", "status": "running", "elapsed_seconds": 60}}
        handoff_map = {1: {"next_action": "Review"}}
        last_run_map = {1: {"run_id": 3, "status": "done"}}
        d = DependencyGraph(tasks).to_dict(
            pr_map=pr_map,
            agent_map=agent_map,
            handoff_map=handoff_map,
            last_run_map=last_run_map,
        )
        node = d["nodes"][0]
        assert node["pr_number"] == 10
        assert node["agent_running"] is True
        assert node["agent_elapsed_seconds"] == 60
        assert node["handoff_pending"] is True
        assert node["last_run_status"] == "done"


# ---------------------------------------------------------------------------
# _get_spec_meta
# ---------------------------------------------------------------------------


class TestRequestedIssues:
    def test_every_node_when_the_graph_was_not_filtered(self) -> None:
        graph = DependencyGraph([_task(3), _task(1), _task(2)])
        assert graph.requested_issues == [1, 2, 3]

    def test_only_the_requested_nodes_for_a_filtered_graph(self) -> None:
        graph = DependencyGraph([_task(1), _task(2), _task(3)], requested=[3, 2])
        assert graph.requested_issues == [2, 3]
        assert graph.nodes == [1, 2, 3]

    def test_a_requested_id_without_a_node_is_ignored(self) -> None:
        graph = DependencyGraph([_task(1)], requested=[1, 99])
        assert graph.requested_issues == [1]

    def test_an_empty_request_is_not_every_node(self) -> None:
        """Falsy-default trap: an empty milestone must stay empty, not widen to the whole graph."""
        graph = DependencyGraph([_task(1)], requested=[])
        assert graph.requested_issues == []

    def test_accepts_any_iterable(self) -> None:
        graph = DependencyGraph([_task(1), _task(2)], requested=iter([2]))
        assert graph.requested_issues == [2]


class TestGetSpecMeta:
    @pytest.fixture(autouse=True)
    def _dummy_project_dir(self, tmp_path: Path) -> None:
        self._dummy_dir = tmp_path / "project"

    def test_returns_none_when_no_spec_file(self) -> None:
        """Returns None when read_spec finds no file for the issue."""
        with patch("sova.core.spec_utils.read_spec", return_value=None):
            result = _get_spec_meta(42, project_dir=self._dummy_dir)
        assert result is None

    def test_returns_none_when_project_dir_is_none(self) -> None:
        """Returns None when project_dir is None (multi-project mode)."""
        result = _get_spec_meta(42, project_dir=None)
        assert result is None

    def test_returns_meta_dict_when_spec_exists(self) -> None:
        """Returns a dict with url, status, complexity, open_questions when spec found."""
        spec = {
            "status": "draft",
            "complexity": "medium",
            "open_questions": [{"id": 0, "text": "Q1", "answer": ""}],
        }
        with patch("sova.core.spec_utils.read_spec", return_value=spec):
            result = _get_spec_meta(42, project_dir=self._dummy_dir)
        assert result is not None
        assert result["url"] == "/spec/42"
        assert result["status"] == "draft"
        assert result["complexity"] == "medium"
        assert result["open_questions"] == 1

    def test_open_questions_count_zero_when_none(self) -> None:
        """open_questions is 0 when spec has no open questions."""
        spec = {"status": "approved", "complexity": "low", "open_questions": []}
        with patch("sova.core.spec_utils.read_spec", return_value=spec):
            result = _get_spec_meta(7, project_dir=self._dummy_dir)
        assert result is not None
        assert result["open_questions"] == 0

    def test_passes_project_dir_to_read_spec(self) -> None:
        """project_dir is forwarded to spec_utils.read_spec."""
        sentinel = Path("/custom/project")
        with patch("sova.core.spec_utils.read_spec", return_value=None) as mock_read:
            _get_spec_meta(10, project_dir=sentinel)
        mock_read.assert_called_once_with("10", sentinel)

    def test_defaults_to_approved_status(self) -> None:
        """Status defaults to 'draft' when spec dict has no status key."""
        spec = {"complexity": "high", "open_questions": []}
        with patch("sova.core.spec_utils.read_spec", return_value=spec):
            result = _get_spec_meta(1, project_dir=self._dummy_dir)
        assert result is not None
        assert result["status"] == "draft"


# ---------------------------------------------------------------------------
# DependencyGraph.to_dict: RESEARCHED node spec enrichment
# ---------------------------------------------------------------------------


class TestToDict_SpecEnrichment:
    @pytest.fixture(autouse=True)
    def _dummy_project_dir(self, tmp_path: Path) -> None:
        self._dummy_dir = tmp_path / "project"

    def test_researched_without_spec_keeps_developer_action(self) -> None:
        """RESEARCHED node with no spec file keeps the default 'Run Developer' action."""
        tasks = [_task(1, state=TaskState.RESEARCHED)]
        with patch("sova.core.spec_utils.read_spec", return_value=None):
            d = DependencyGraph(tasks).to_dict(project_dir=self._dummy_dir)
        node = d["nodes"][0]
        assert any(a.get("role") == "developer" for a in node["available_actions"])
        assert "spec_meta" not in node

    def test_researched_with_spec_replaces_actions(self) -> None:
        """RESEARCHED node with a spec file gets three spec-aware actions instead of developer."""
        tasks = [_task(1, state=TaskState.RESEARCHED)]
        spec = {"status": "draft", "complexity": "medium", "open_questions": []}
        with patch("sova.core.spec_utils.read_spec", return_value=spec):
            d = DependencyGraph(tasks).to_dict(project_dir=self._dummy_dir)
        node = d["nodes"][0]
        action_ids = [a["id"] for a in node["available_actions"]]
        assert "view-spec" in action_ids
        assert "approve-spec" in action_ids
        assert "revise-spec" in action_ids
        assert not any(a.get("role") == "developer" for a in node["available_actions"])

    def test_researched_with_spec_adds_spec_meta_to_node(self) -> None:
        """Node dict includes spec_meta when a spec exists for the issue."""
        tasks = [_task(5, state=TaskState.RESEARCHED)]
        spec = {
            "status": "approved",
            "complexity": "high",
            "open_questions": [{"id": 0, "text": "something?", "answer": ""}],
        }
        with patch("sova.core.spec_utils.read_spec", return_value=spec):
            d = DependencyGraph(tasks).to_dict(project_dir=self._dummy_dir)
        node = d["nodes"][0]
        assert "spec_meta" in node
        assert node["spec_meta"]["status"] == "approved"
        assert node["spec_meta"]["complexity"] == "high"
        assert node["spec_meta"]["open_questions"] == 1
        assert node["spec_meta"]["url"] == "/spec/5"

    def test_spec_meta_absent_for_non_researched_states(self) -> None:
        """spec_meta is not added for nodes in states other than RESEARCHED."""
        for state in (TaskState.TRIAGED, TaskState.IN_PROGRESS, TaskState.IN_REVIEW, TaskState.DONE):
            tasks = [_task(1, state=state)]
            spec = {"status": "draft", "complexity": "low", "open_questions": []}
            with patch("sova.core.spec_utils.read_spec", return_value=spec):
                d = DependencyGraph(tasks).to_dict(project_dir=self._dummy_dir)
            node = d["nodes"][0]
            assert "spec_meta" not in node, f"spec_meta should be absent for state {state}"

    def test_researched_spec_meta_error_falls_back_gracefully(self) -> None:
        """If _get_spec_meta raises, the node falls back to the default developer action."""
        tasks = [_task(1, state=TaskState.RESEARCHED)]
        with patch(
            "sova.core.spec_utils.read_spec",
            side_effect=RuntimeError("disk error"),
        ):
            d = DependencyGraph(tasks).to_dict(project_dir=self._dummy_dir)
        node = d["nodes"][0]
        assert any(a.get("role") == "developer" for a in node["available_actions"])
        assert "spec_meta" not in node

    def test_spec_action_urls_include_issue_id(self) -> None:
        """View-spec link URL and API action URLs contain the correct issue ID."""
        tasks = [_task(99, state=TaskState.RESEARCHED)]
        spec = {"status": "draft", "complexity": "low", "open_questions": []}
        with patch("sova.core.spec_utils.read_spec", return_value=spec):
            d = DependencyGraph(tasks).to_dict(project_dir=self._dummy_dir)
        node = d["nodes"][0]
        actions_by_id = {a["id"]: a for a in node["available_actions"]}
        assert actions_by_id["view-spec"]["url"] == "/spec/99"
        assert actions_by_id["view-spec"]["type"] == "link"
        assert actions_by_id["approve-spec"]["url"] == "/spec/99/approve"
        assert actions_by_id["approve-spec"]["type"] == "api"
        assert actions_by_id["revise-spec"]["url"] == "/spec/99/revise"
        assert actions_by_id["revise-spec"]["type"] == "api"


# ---------------------------------------------------------------------------
# build_dependency_graph (async)
# ---------------------------------------------------------------------------


def _builds(adapter: AsyncMock) -> int:
    """How many graph builds ran against *adapter*: each starts with one ``state=all`` window listing."""
    return sum(1 for call in adapter.list_tasks.await_args_list if call.args[0].state == "all")


class TestBuildDependencyGraph:
    @pytest.mark.asyncio
    async def test_fetches_missing_deps(self) -> None:
        adapter = AsyncMock()
        adapter.list_tasks.return_value = [
            _task(10, body="## Dependencies\n- #5\n"),
        ]
        adapter.get_task.return_value = _task(5, state=TaskState.DONE)

        graph = await build_dependency_graph(adapter)

        adapter.get_task.assert_called_once_with("5")
        assert 5 in graph._tasks
        assert graph.get_ready_tasks() == [10]

    @pytest.mark.asyncio
    async def test_missing_dep_fetch_failure(self) -> None:
        adapter = AsyncMock()
        adapter.list_tasks.return_value = [
            _task(10, body="## Dependencies\n- #999\n"),
        ]
        adapter.get_task.side_effect = Exception("Not found")

        graph = await build_dependency_graph(adapter)

        # Missing dep still shows in validation
        result = graph.validate()
        assert 999 in result.missing_refs

    @pytest.mark.asyncio
    async def test_milestone_filter_passed(self) -> None:
        adapter = AsyncMock()
        adapter.list_tasks.return_value = []

        await build_dependency_graph(adapter, milestone="Phase 7")

        call_args = adapter.list_tasks.call_args
        filters = call_args[0][0] if call_args[0] else call_args[1].get("filters")
        assert filters is not None
        assert filters.milestone == "Phase 7"

    @pytest.mark.asyncio
    async def test_unfiltered_build_requests_every_node(self) -> None:
        adapter = AsyncMock()
        adapter.repo = ""
        adapter.list_tasks.return_value = [_task(10, body="## Dependencies\n- #5\n")]
        adapter.get_task.return_value = _task(5)

        graph = await build_dependency_graph(adapter)

        assert graph.nodes == [5, 10]
        assert graph.requested_issues == [5, 10]

    @pytest.mark.asyncio
    async def test_milestone_build_requests_only_what_the_fetch_returned(self) -> None:
        """The dependency fetched one by one is a node (so it classifies the blocker) but was not requested."""
        adapter = AsyncMock()
        adapter.list_tasks.return_value = [
            _task(10, milestone="Phase 1: Ship It", body="## Dependencies\n- #5\n"),
            _task(11, milestone="Phase 1: Ship It"),
        ]
        adapter.get_task.return_value = _task(5, milestone="Phase 2")

        graph = await build_dependency_graph(adapter, milestone="3")

        assert graph.nodes == [5, 10, 11]
        assert graph.requested_issues == [10, 11]

    @pytest.mark.asyncio
    async def test_milestone_build_requests_nothing_when_the_fetch_returns_nothing(self) -> None:
        adapter = AsyncMock()
        adapter.list_tasks.return_value = []

        graph = await build_dependency_graph(adapter, milestone="Phase 9")

        assert graph.requested_issues == []

    @pytest.mark.asyncio
    async def test_cache_returns_same_graph(self) -> None:
        """Second call within TTL should return the cached graph."""
        adapter = AsyncMock()
        adapter.repo = "owner/repo"
        adapter.list_tasks.return_value = [_task(1)]
        adapter.get_task = AsyncMock()

        g1 = await build_dependency_graph(adapter)
        g2 = await build_dependency_graph(adapter)

        assert g1 is g2
        assert _builds(adapter) == 1

    @pytest.mark.asyncio
    async def test_cache_bypassed_for_milestone(self) -> None:
        """Milestone-filtered builds should bypass the cache."""
        adapter = AsyncMock()
        adapter.repo = "owner/repo"
        adapter.list_tasks.return_value = [_task(1)]
        adapter.get_task = AsyncMock()

        await build_dependency_graph(adapter)
        await build_dependency_graph(adapter, milestone="P1")

        assert _builds(adapter) == 2

    @pytest.mark.asyncio
    async def test_invalidate_cache(self) -> None:
        """invalidate_graph_cache should force a fresh build."""
        adapter = AsyncMock()
        adapter.repo = "owner/repo"
        adapter.list_tasks.return_value = [_task(1)]
        adapter.get_task = AsyncMock()

        await build_dependency_graph(adapter)
        invalidate_graph_cache("owner/repo")
        await build_dependency_graph(adapter)

        assert _builds(adapter) == 2

    @pytest.mark.asyncio
    async def test_invalidate_cache_all_repos(self) -> None:
        """invalidate_graph_cache with no repo clears entire cache."""
        adapter1 = AsyncMock()
        adapter1.repo = "org/repo-a"
        adapter1.list_tasks.return_value = [_task(1)]
        adapter1.get_task = AsyncMock()

        adapter2 = AsyncMock()
        adapter2.repo = "org/repo-b"
        adapter2.list_tasks.return_value = [_task(2)]
        adapter2.get_task = AsyncMock()

        await build_dependency_graph(adapter1)
        await build_dependency_graph(adapter2)

        invalidate_graph_cache()

        await build_dependency_graph(adapter1)
        await build_dependency_graph(adapter2)

        assert _builds(adapter1) == 2
        assert _builds(adapter2) == 2

    @pytest.mark.asyncio
    async def test_cache_keyed_by_repo(self) -> None:
        """Different repos should have independent cache entries."""
        adapter1 = AsyncMock()
        adapter1.repo = "org/repo-a"
        adapter1.list_tasks.return_value = [_task(1)]
        adapter1.get_task = AsyncMock()

        adapter2 = AsyncMock()
        adapter2.repo = "org/repo-b"
        adapter2.list_tasks.return_value = [_task(2)]
        adapter2.get_task = AsyncMock()

        await build_dependency_graph(adapter1)
        await build_dependency_graph(adapter2)

        assert _builds(adapter1) == 1
        assert _builds(adapter2) == 1
        assert "org/repo-a" in _graph_cache
        assert "org/repo-b" in _graph_cache

    @pytest.mark.parametrize(
        "scope",
        [
            {"component": "Turnpike"},
            {"jql_filter": 'component = "Turnpike"'},
            {"base_url": "https://other.atlassian.net"},
            {"email": "other@example.test"},
            {"api_token": "other-token"},
            {"status_mapping": {"New": "triaged"}},
            {"priority_mapping": {"Major": "high"}},
            {"priority_mapping": {"Urgent": "high", "P1 - Urgent": "critical"}},
        ],
    )
    async def test_jira_graph_cache_separates_issue_views(self, scope: dict[str, object]) -> None:
        settings = dict(
            base_url="https://example.atlassian.net",
            email="user@example.test",
            api_token="test-token",
            priority_mapping={"P1 - Urgent": "critical", "Urgent": "high"},
        )
        first = JiraAdapter(project_key="RHCLOUD", **settings)
        second = JiraAdapter(project_key="RHCLOUD", **(settings | scope))
        same_view = JiraAdapter(project_key="RHCLOUD", **settings)
        with (
            patch.object(first, "list_tasks", AsyncMock(return_value=[_task(1)])),
            patch.object(second, "list_tasks", AsyncMock(return_value=[_task(2)])),
            patch.object(same_view, "list_tasks", AsyncMock(side_effect=AssertionError("unexpected fetch"))),
        ):
            first_graph = await build_dependency_graph(first)
            second_graph = await build_dependency_graph(second)
            assert first_graph.nodes == [1]
            assert second_graph.nodes == [2]
            # Dashboard reads construct a fresh adapter from the same settings each time.
            assert await build_dependency_graph(same_view) is first_graph
            assert await build_dependency_graph(second) is second_graph

            invalidate_graph_cache("RHCLOUD")
            assert await build_dependency_graph(first) is not first_graph
            assert await build_dependency_graph(second) is not second_graph


class TestGraphCacheInvalidationRace:
    """A build already fetching when the cache is invalidated must not re-cache its stale snapshot."""

    @staticmethod
    def _gated_adapter(repo: str):
        adapter = AsyncMock()
        adapter.repo = repo
        entered = asyncio.Event()
        release = asyncio.Event()
        listings: list[str] = []

        async def list_tasks(filters):
            listings.append(filters.state)
            if filters.state == "all" and not entered.is_set():
                entered.set()
                await release.wait()
            return [_task(1)]

        adapter.list_tasks.side_effect = list_tasks
        adapter.get_task = AsyncMock()
        return adapter, entered, release

    @pytest.mark.asyncio
    async def test_a_build_in_flight_across_an_invalidation_returns_its_graph_but_does_not_cache_it(self) -> None:
        adapter, entered, release = self._gated_adapter("owner/repo")

        build = asyncio.create_task(build_dependency_graph(adapter))
        await entered.wait()
        invalidate_graph_cache("owner/repo")
        release.set()
        graph = await build

        assert graph.has_task(1)
        assert "owner/repo" not in _graph_cache
        await build_dependency_graph(adapter)
        assert _builds(adapter) == 2

    @pytest.mark.asyncio
    async def test_invalidating_every_repo_also_covers_a_build_in_flight(self) -> None:
        adapter, entered, release = self._gated_adapter("owner/repo")

        build = asyncio.create_task(build_dependency_graph(adapter))
        await entered.wait()
        invalidate_graph_cache()
        release.set()
        await build

        assert "owner/repo" not in _graph_cache

    @pytest.mark.asyncio
    async def test_invalidating_another_repo_does_not_stop_the_build_being_cached(self) -> None:
        adapter, entered, release = self._gated_adapter("owner/repo")

        build = asyncio.create_task(build_dependency_graph(adapter))
        await entered.wait()
        invalidate_graph_cache("owner/other")
        release.set()
        await build

        assert "owner/repo" in _graph_cache


class TestNativeRelationshipEdges:
    def test_native_blockers_are_edges_beside_the_body_ones(self) -> None:
        graph = DependencyGraph(
            [_task(1), _task(2), _task(3, body="## Dependencies\n- #1\n")],
            native_blockers={3: {1, 2, 3}},
        )

        assert graph.edges == [(3, 1), (3, 2)]  # the duplicate collapses, the self reference is dropped
        assert graph.get_dependents(2) == {3}
        assert graph.to_dict()["nodes"][2]["dependencies"] == [1, 2]

    def test_a_cycle_through_a_native_edge_is_reported(self) -> None:
        graph = DependencyGraph([_task(1, body="## Dependencies\n- #2\n"), _task(2)], native_blockers={2: {1}})

        assert graph.validate().cycle_members == [1, 2]

    def test_only_the_named_issues_are_unverified(self) -> None:
        graph = DependencyGraph([_task(1), _task(2)], unverified={1})

        assert graph.relationships_unverified(1)
        assert not graph.relationships_unverified(2)


def _native_tracker(tasks: list[Task], relationships: object) -> AsyncMock:
    """A tracker stub listing *tasks*, whose native relationship read returns (or raises) *relationships*."""
    adapter = AsyncMock()
    adapter.repo = ""
    adapter.github_user = "bot"
    adapter.list_tasks.return_value = tasks
    if isinstance(relationships, Exception):
        adapter.get_native_relationships.side_effect = relationships
    else:
        adapter.get_native_relationships.return_value = relationships
    return adapter


class TestBuildDependencyGraphNativeRelationships:
    @pytest.mark.asyncio
    async def test_only_open_issues_are_read(self) -> None:
        tasks = [_task(10, milestone="M"), _task(5), _task(7, state=TaskState.DONE, milestone="M")]
        adapter = _native_tracker(tasks, NativeRelationships(blockers={5: frozenset(), 10: frozenset()}))

        graph = await build_dependency_graph(adapter)

        assert graph.has_task(7)
        assert adapter.get_native_relationships.await_args.args[0] == [5, 10]

    @pytest.mark.parametrize(("blocker_state", "ready"), [(TaskState.TRIAGED, [5]), (TaskState.DONE, [10])])
    @pytest.mark.asyncio
    async def test_a_native_blocker_holds_the_issue_until_it_closes(self, blocker_state: TaskState, ready) -> None:
        adapter = _native_tracker(
            [_task(10, state=TaskState.TRIAGED), _task(5, state=blocker_state, milestone="M"), _task(6, milestone="M")],
            NativeRelationships(blockers={10: frozenset({5}), 5: frozenset(), 6: frozenset()}),
        )
        adapter.get_task.return_value = _task(5, state=blocker_state, milestone="M")

        graph = await build_dependency_graph(adapter)

        assert (10, 5) in graph.edges
        assert [i for i in graph.get_ready_tasks() if i != 6] == ready

    @pytest.mark.asyncio
    async def test_a_native_blocker_listed_done_is_fetched_again(self) -> None:
        # The native read reports only open blockers, so a DONE one in the listing reopened in between.
        adapter = _native_tracker(
            [
                _task(10, state=TaskState.TRIAGED),
                _task(5, state=TaskState.DONE, milestone="M"),
                _task(6, milestone="M"),
            ],
            NativeRelationships(blockers={10: frozenset({5}), 6: frozenset()}),
        )
        adapter.get_task.return_value = _task(5, state=TaskState.TRIAGED, milestone="M")

        graph = await build_dependency_graph(adapter)

        adapter.get_task.assert_awaited_once_with("5")
        assert assess_suitability(graph.get_task(10), graph).blocked_by == [5]

    @pytest.mark.asyncio
    async def test_a_native_blocker_listed_done_whose_refetch_fails_still_blocks(self) -> None:
        adapter = _native_tracker(
            [
                _task(10, state=TaskState.TRIAGED),
                _task(5, state=TaskState.DONE, milestone="M"),
                _task(6, milestone="M"),
            ],
            NativeRelationships(blockers={10: frozenset({5}), 6: frozenset()}),
        )
        adapter.get_task.side_effect = RuntimeError("boom")

        graph = await build_dependency_graph(adapter)

        assert graph.validate().missing_refs == [5]
        assert 10 not in graph.get_ready_tasks()

    @pytest.mark.asyncio
    async def test_a_blocker_outside_the_listing_is_fetched_on_its_own(self) -> None:
        adapter = _native_tracker([_task(10)], NativeRelationships(blockers={10: frozenset({50})}))
        adapter.get_task.return_value = _task(50, state=TaskState.TRIAGED)

        graph = await build_dependency_graph(adapter)

        adapter.get_task.assert_awaited_once_with("50")
        assert assess_suitability(graph.get_task(10), graph).blocked_by == [50]

    @pytest.mark.asyncio
    async def test_a_blocker_that_cannot_be_fetched_blocks_as_a_missing_reference(self) -> None:
        adapter = _native_tracker([_task(10)], NativeRelationships(blockers={10: frozenset({50})}))
        adapter.get_task.side_effect = RuntimeError("not found")

        graph = await build_dependency_graph(adapter)

        assert graph.validate().missing_refs == [50]
        assert graph.get_ready_tasks() == []

    @pytest.mark.asyncio
    async def test_an_open_node_the_fetch_adds_gets_its_own_read(self) -> None:
        adapter = _native_tracker([_task(10)], None)
        adapter.get_native_relationships.side_effect = [
            NativeRelationships(blockers={10: frozenset({50})}),
            NativeRelationships(blockers={50: frozenset({60})}),
        ]
        adapter.get_task.side_effect = lambda tid: _task(int(tid), state=TaskState.TRIAGED) if tid == "50" else None

        graph = await build_dependency_graph(adapter)

        assert [c.args[0] for c in adapter.get_native_relationships.await_args_list] == [[10], [50]]
        assert graph.get_dependencies(50) == {60}
        # The second read's blocker is not fetched again: it stays a missing reference, which blocks.
        assert graph.validate().missing_refs == [60]
        assert graph.get_ready_tasks() == []

    @pytest.mark.asyncio
    async def test_an_open_node_the_fetch_adds_is_unverified_when_its_read_fails(self) -> None:
        adapter = _native_tracker([_task(10)], None)
        adapter.get_native_relationships.side_effect = [
            NativeRelationships(blockers={10: frozenset({50})}),
            RuntimeError("boom"),
        ]
        adapter.get_task.return_value = _task(50, state=TaskState.TRIAGED)

        graph = await build_dependency_graph(adapter)

        assert graph.relationships_unverified(50)
        assert not graph.relationships_unverified(10)
        assert assess_suitability(graph.get_task(50), graph).reasons == [
            {"source": "graph", "value": RELATIONSHIPS_UNVERIFIED}
        ]

    @pytest.mark.asyncio
    async def test_a_closed_node_the_fetch_adds_is_not_read(self) -> None:
        adapter = _native_tracker([_task(10)], NativeRelationships(blockers={10: frozenset()}))
        adapter.list_tasks.return_value = [_task(10, body="## Dependencies\n- #50\n")]
        adapter.get_task.return_value = _task(50, state=TaskState.DONE)

        graph = await build_dependency_graph(adapter)

        assert adapter.get_native_relationships.await_count == 1
        assert graph.get_ready_tasks() == [10]

    @pytest.mark.asyncio
    async def test_an_open_cross_repository_blocker_holds_the_issue(self) -> None:
        adapter = _native_tracker(
            [_task(10), _task(20)],
            NativeRelationships(
                blockers={10: frozenset(), 20: frozenset()}, external={10: frozenset({"other/repo#5"})}
            ),
        )

        graph = await build_dependency_graph(adapter)

        assert graph.external_blockers(10) == ["other/repo#5"]
        assert graph.get_ready_tasks() == [20]
        assert assess_suitability(graph.get_task(10), graph).reasons == [
            {"source": "graph", "value": f"{CROSS_REPO_BLOCKER} other/repo#5"}
        ]

    @pytest.mark.asyncio
    async def test_an_answer_for_an_issue_not_asked_about_is_dropped(self) -> None:
        adapter = _native_tracker(
            [_task(10)],
            NativeRelationships(blockers={10: frozenset(), 99: frozenset({10})}, external={99: frozenset({"o/r#1"})}),
        )

        graph = await build_dependency_graph(adapter)

        assert graph.get_dependents(10) == set()
        assert graph.external_blockers(99) == []

    @pytest.mark.parametrize(
        ("relationships", "ready"),
        [
            pytest.param(RuntimeError("boom"), [], id="raised"),
            pytest.param(NativeRelationships(unverified=frozenset({10, 20})), [], id="unverified"),
            pytest.param(NativeRelationships(blockers={20: frozenset()}), [20], id="not-answered"),
            pytest.param(
                NativeRelationships(blockers={10: frozenset(), 20: frozenset()}, unverified=frozenset({10})),
                [20],
                id="answered-and-unverified",
            ),
        ],
    )
    @pytest.mark.asyncio
    async def test_an_unread_issue_is_held_and_the_graph_still_builds(self, relationships: object, ready) -> None:
        adapter = _native_tracker([_task(10), _task(20)], relationships)

        graph = await build_dependency_graph(adapter)

        assert graph.nodes == [10, 20]
        assert graph.relationships_unverified(10)
        assert graph.get_ready_tasks() == ready
        assert assess_suitability(graph.get_task(10), graph).reasons == [
            {"source": "graph", "value": RELATIONSHIPS_UNVERIFIED}
        ]

    @pytest.mark.asyncio
    async def test_a_tracker_without_native_relationships_holds_nothing(self) -> None:
        adapter = _native_tracker([_task(10)], None)

        graph = await build_dependency_graph(adapter)

        assert not graph.relationships_unverified(10)
        assert graph.get_ready_tasks() == [10]

    @pytest.mark.asyncio
    async def test_the_read_is_withheld_during_the_github_cooldown(self) -> None:
        from sova.supervisor import github_quota

        adapter = _native_tracker([_task(10)], NativeRelationships(blockers={10: frozenset()}))
        with (
            patch.dict(github_quota._trackers, {}, clear=True),
            patch.object(github_quota.GitHubQuotaTracker, "_emit_hit_event"),
        ):
            await build_dependency_graph(adapter)
            should_skip = adapter.get_native_relationships.await_args.kwargs["should_skip"]
            assert should_skip() is False
            github_quota.get_github_quota_tracker("bot").record_rate_limit_hit()
            assert should_skip() is True

    @pytest.mark.asyncio
    async def test_an_invalidation_during_the_read_keeps_the_graph_out_of_the_cache(self) -> None:
        adapter = _native_tracker([_task(10)], None)
        adapter.repo = "owner/repo"

        async def read(issue_ids, **kwargs):
            invalidate_graph_cache("owner/repo")
            return NativeRelationships(blockers={10: frozenset()})

        adapter.get_native_relationships.side_effect = read

        await build_dependency_graph(adapter)

        assert "owner/repo" not in _graph_cache


class TestBuildDependencyGraphIssueWindow:
    """``state=all, limit=500`` cuts by recency, so an older open issue must still become a node."""

    @staticmethod
    def _tracker(recent: list[Task], open_issues: list[Task]):
        """A tracker stub: the ``state=all`` listing returns *recent*, the ``state=open`` listing *open_issues*."""
        adapter = AsyncMock()
        adapter.repo = ""
        adapter.project_key = ""

        async def list_tasks(filters):
            return list(recent if filters.state == "all" else open_issues)

        adapter.list_tasks.side_effect = list_tasks
        adapter.get_task = AsyncMock()
        return adapter

    @staticmethod
    def _full_window() -> list[Task]:
        """The newest ``_GRAPH_ISSUE_LIMIT`` issues, all closed: context the build then drops."""
        return [_task(1000 - n, state=TaskState.DONE) for n in range(_GRAPH_ISSUE_LIMIT)]

    @pytest.mark.asyncio
    async def test_an_open_issue_older_than_a_full_window_is_a_node_and_is_ranked(self) -> None:
        old_ready = _task(5, state=TaskState.RESEARCHED, labels=["agent:ready"])
        adapter = self._tracker(self._full_window(), [old_ready])

        graph = await build_dependency_graph(adapter)

        assert graph.has_task(5)
        assert graph.requested_issues == [5]
        pool = [graph.get_task(i) for i in graph.requested_issues]
        assert [r.task.id for r in rank_next_tasks(pool, graph, running=set(), open_prs=set())] == ["5"]

    @pytest.mark.asyncio
    async def test_the_open_listing_is_unbounded_and_follows_the_milestone(self) -> None:
        adapter = self._tracker(self._full_window(), [])

        await build_dependency_graph(adapter, milestone="Phase 1")

        window_filters, open_filters = (call.args[0] for call in adapter.list_tasks.await_args_list)
        assert (window_filters.state, window_filters.limit) == ("all", _GRAPH_ISSUE_LIMIT)
        assert (open_filters.state, open_filters.paginate, open_filters.milestone) == ("open", True, "Phase 1")

    @pytest.mark.asyncio
    async def test_an_open_issue_a_short_window_left_out_is_still_a_node_and_is_ranked(self) -> None:
        """Jira returns at most 50 issues whatever limit is asked for, so a short window is no proof it is whole."""
        old_ready = _task(5, state=TaskState.RESEARCHED, labels=["agent:ready"])
        short_window = [_task(1000 - n, state=TaskState.DONE) for n in range(50)]
        adapter = self._tracker([_task(900, state=TaskState.TRIAGED), *short_window], [old_ready])
        assert len(short_window) < _GRAPH_ISSUE_LIMIT

        graph = await build_dependency_graph(adapter)

        assert graph.has_task(5)
        pool = [graph.get_task(i) for i in graph.requested_issues]
        assert "5" in [r.task.id for r in rank_next_tasks(pool, graph, running=set(), open_prs=set())]

    @pytest.mark.asyncio
    async def test_the_open_listing_runs_on_every_build(self) -> None:
        adapter = self._tracker([_task(1000 - n, state=TaskState.DONE) for n in range(3)], [])

        await build_dependency_graph(adapter)

        assert [call.args[0].state for call in adapter.list_tasks.await_args_list] == ["all", "open"]

    @pytest.mark.asyncio
    async def test_an_empty_open_listing_beside_open_issues_in_the_window_fails_the_build(self) -> None:
        """An adapter that swallows a failed page returns ``[]``; that must not read as "nothing is open"."""
        adapter = self._tracker([_task(7, state=TaskState.RESEARCHED), _task(8, state=TaskState.DONE)], [])
        adapter.repo = "owner/repo"

        with pytest.raises(AdapterError, match="came back empty"):
            await build_dependency_graph(adapter)

        assert "owner/repo" not in _graph_cache

    @pytest.mark.asyncio
    async def test_an_empty_open_listing_is_fine_when_the_window_holds_only_closed_issues(self) -> None:
        adapter = self._tracker([_task(8, state=TaskState.DONE, milestone="Phase 1")], [])

        graph = await build_dependency_graph(adapter)

        assert not graph.has_task(8)  # closed, and its milestone has no open issue left

    @pytest.mark.asyncio
    async def test_an_open_issue_the_window_already_holds_is_kept_once(self) -> None:
        in_window = _task(900, state=TaskState.RESEARCHED, labels=["agent:ready"])
        recent = [in_window, *self._full_window()[1:]]
        adapter = self._tracker(recent, [in_window, _task(5, state=TaskState.TRIAGED)])

        graph = await build_dependency_graph(adapter)

        assert graph.nodes == [5, 900]

    @pytest.mark.asyncio
    async def test_a_failed_open_listing_fails_the_build_and_caches_nothing(self) -> None:
        adapter = self._tracker(self._full_window(), [])
        adapter.repo = "owner/repo"

        async def list_tasks(filters):
            if filters.state == "open":
                raise RuntimeError("rate limited")
            return self._full_window()

        adapter.list_tasks.side_effect = list_tasks

        with pytest.raises(RuntimeError, match="rate limited"):
            await build_dependency_graph(adapter)

        assert "owner/repo" not in _graph_cache


# ---------------------------------------------------------------------------
# Dashboard API endpoints
# ---------------------------------------------------------------------------


@contextmanager
def _patch_graph_config(mock_cfg):
    """Patch ``load_config`` where the graph endpoint and the work-item service each bind it."""
    with (
        patch("sova.dashboard.routers.dependencies.load_config", return_value=mock_cfg),
        patch("sova.dashboard.services.work_item_service.load_config", return_value=mock_cfg),
    ):
        yield


def _mock_graph_context(tasks: list[Task]):
    """Return context managers that patch config+adapter+build for API tests."""
    from unittest.mock import MagicMock

    mock_cfg = MagicMock()

    async def _build(adapter, *, milestone=""):
        return DependencyGraph(tasks)

    return (
        _patch_graph_config(mock_cfg),
        patch("sova.adapters.create_adapter", return_value=AsyncMock()),
        patch("sova.supervisor.dependency_graph.build_dependency_graph", side_effect=_build),
    )


def _mock_fetch_context(pr_map=None):
    """Return context managers that patch all fetch functions for graph API tests."""

    async def _agent_map():
        return {}

    async def _last_run_map(_project_dir):
        return {}

    return (
        patch("sova.dashboard.routers.dependencies._fetch_pr_map", return_value=pr_map or {}),
        patch("sova.dashboard.routers.dependencies._fetch_agent_map", side_effect=_agent_map),
        patch("sova.dashboard.routers.dependencies._fetch_handoff_map", return_value={}),
        patch("sova.dashboard.routers.dependencies._fetch_last_run_map", side_effect=_last_run_map),
    )


def _mock_ready_sources(prs=None, agents=None):
    """Patch the PR and agent lookups behind `next_task_exclusions()`, which `/ready` and `/agents/next-tasks` share."""
    return (
        patch(
            "sova.dashboard.services.work_item_service._safe_prs",
            new_callable=AsyncMock,
            return_value=prs or [],
        ),
        patch(
            "sova.dashboard.services.work_item_service._safe_agents",
            new_callable=AsyncMock,
            return_value={"agents": agents or [], "completed": []},
        ),
    )


def _milestone_adapter(by_milestone: dict[str, list[Task]], individually: dict[int, Task]):
    """A tracker stub: ``list_tasks`` answers per milestone value, ``get_task`` serves the out-of-milestone issues.

    Every spelling of a milestone that the real tracker resolves to the same milestone (its number, its
    title in any case) is a key of ``by_milestone`` with the same tasks, so the stub does not pretend the
    value equals the task's own ``milestone`` field.
    """
    adapter = AsyncMock()
    adapter.repo = ""
    adapter.project_key = ""

    async def list_tasks(filters):
        return list(by_milestone.get(filters.milestone, []))

    async def get_task(task_id):
        return individually[int(task_id)]

    adapter.list_tasks.side_effect = list_tasks
    adapter.get_task.side_effect = get_task
    return adapter


@pytest.fixture
async def client(reset_db_rows, dashboard_app):

    app = dashboard_app
    # The app's catch-all handler answers an unexpected failure with a 500, and Starlette re-raises it after.
    transport = ASGITransport(app=app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


class TestBuildGraphConfigError:
    @pytest.mark.asyncio
    async def test_config_load_failure_raises_config_error(self, tmp_path: Path) -> None:
        from sova.dashboard.routers.dependencies import _build_graph, _ConfigError

        with patch(
            "sova.dashboard.services.work_item_service.load_config", side_effect=FileNotFoundError("no sova.toml")
        ):
            with pytest.raises(_ConfigError, match="no sova.toml"):
                await _build_graph(tmp_path / "fake")

    @pytest.mark.asyncio
    async def test_adapter_creation_failure_raises_config_error(self, tmp_path: Path) -> None:
        from unittest.mock import MagicMock

        from sova.dashboard.routers.dependencies import _build_graph, _ConfigError

        with (
            patch("sova.dashboard.services.work_item_service.load_config", return_value=MagicMock()),
            patch("sova.adapters.create_adapter", side_effect=ValueError("missing repo")),
        ):
            with pytest.raises(_ConfigError, match="missing repo"):
                await _build_graph(tmp_path / "fake")


class TestFetchPrMapUnknownState:
    @pytest.mark.asyncio
    async def test_unknown_computed_state_falls_back_to_awaiting_review(self) -> None:
        from sova.dashboard.routers.dependencies import _fetch_pr_map

        mock_prs = [
            {"number": 1, "url": "", "computed_state": "totally_unknown", "state_label": "", "linked_issues": [10]},
        ]
        with patch("sova.work.pr_state.list_open_prs_with_state", return_value=mock_prs) as listing:
            result = await _fetch_pr_map(Path("/project"))
        listing.assert_awaited_once_with(Path("/project"))

        assert result[10]["pr_state"] == "awaiting_review"

    @pytest.mark.asyncio
    async def test_missing_computed_state_label_follows_the_awaiting_review_fallback(self) -> None:
        """pr_state falls back to awaiting_review; the label and dot must not say "Unknown" beside it."""
        from sova.dashboard.routers.dependencies import _fetch_pr_map
        from sova.work.state import state_color, state_label

        mock_prs = [{"number": 1, "url": "", "linked_issues": [10]}]
        with patch("sova.work.pr_state.list_open_prs_with_state", return_value=mock_prs) as listing:
            result = await _fetch_pr_map(Path("/project"))
        listing.assert_awaited_once()

        assert result[10]["pr_state"] == "awaiting_review"
        assert result[10]["pr_state_label"] == state_label("awaiting_review") != "Unknown"
        assert result[10]["pr_state_color"] == state_color("awaiting_review")

    @pytest.mark.asyncio
    async def test_none_linked_issues_treated_as_empty(self) -> None:
        from sova.dashboard.routers.dependencies import _fetch_pr_map

        mock_prs = [
            {"number": 1, "url": "", "computed_state": "draft", "state_label": "", "linked_issues": None},
        ]
        with patch("sova.work.pr_state.list_open_prs_with_state", return_value=mock_prs) as listing:
            result = await _fetch_pr_map(Path("/project"))
        listing.assert_awaited_once()

        assert result == {}


class TestFetchPrMap:
    @pytest.mark.asyncio
    async def test_builds_issue_to_pr_mapping(self) -> None:
        from sova.dashboard.routers.dependencies import _fetch_pr_map

        mock_prs = [
            {
                "number": 42,
                "url": "https://github.com/test/pull/42",
                "computed_state": "approved_ci_green",
                "state_label": "Ready to Merge",
                "linked_issues": [10],
            },
            {
                "number": 43,
                "url": "https://github.com/test/pull/43",
                "computed_state": "ci_running",
                "state_label": "CI Running",
                "linked_issues": [20],
            },
        ]
        with patch("sova.work.pr_state.list_open_prs_with_state", return_value=mock_prs) as listing:
            result = await _fetch_pr_map(Path("/project"))
        listing.assert_awaited_once()

        assert 10 in result
        assert result[10]["pr_number"] == 42
        assert result[10]["pr_state"] == "approved_ci_green"
        assert 20 in result
        assert result[20]["pr_state"] == "ci_running"

    @pytest.mark.asyncio
    async def test_conflicted_state_maps_through(self) -> None:
        """A merge-conflicted PR must not fall back to 'awaiting_review': that
        silently drops its red graph color and its Address PR action (issue #990)."""
        from sova.dashboard.routers.dependencies import _fetch_pr_map

        mock_prs = [
            {"number": 7, "url": "", "computed_state": "conflicted", "state_label": "Conflicts", "linked_issues": [30]},
        ]
        with patch("sova.work.pr_state.list_open_prs_with_state", return_value=mock_prs) as listing:
            result = await _fetch_pr_map(Path("/project"))
        listing.assert_awaited_once()

        assert result[30]["pr_state"] == "conflicted"

    def test_conflicted_has_a_real_graph_action(self) -> None:
        """The router's actual action table (not a test-local stand-in) must
        surface something actionable for a conflicted PR, not the [] used for
        merely-informational states like ci_running/draft. It must route to the
        rebase endpoint (attempt_auto_rebase), not address-pr: that command
        addresses review findings and CI failures, never merge conflicts."""
        from sova.dashboard.routers.dependencies import _PR_STATE_ACTIONS, _PR_STATE_MAP
        from sova.work.pr_state import ComputedPRState

        assert _PR_STATE_MAP[ComputedPRState.CONFLICTED] == "conflicted"
        actions = _PR_STATE_ACTIONS["conflicted"]
        assert actions != []
        assert actions[0]["type"] == "api"
        assert actions[0]["url"] == "/work/issue/{issue}/rebase"

    @pytest.mark.asyncio
    async def test_multiple_prs_per_issue_keeps_highest_number(self) -> None:
        from sova.dashboard.routers.dependencies import _fetch_pr_map

        mock_prs = [
            {"number": 10, "url": "", "computed_state": "ci_failed", "state_label": "", "linked_issues": [5]},
            {"number": 20, "url": "", "computed_state": "approved_ci_green", "state_label": "", "linked_issues": [5]},
        ]
        with patch("sova.work.pr_state.list_open_prs_with_state", return_value=mock_prs) as listing:
            result = await _fetch_pr_map(Path("/project"))
        listing.assert_awaited_once()

        assert result[5]["pr_number"] == 20

    @pytest.mark.asyncio
    async def test_pr_fetch_failure_returns_empty(self) -> None:
        from sova.dashboard.routers.dependencies import _fetch_pr_map

        with patch(
            "sova.work.pr_state.list_open_prs_with_state",
            side_effect=RuntimeError("API error"),
        ):
            result = await _fetch_pr_map(Path("/project"))

        assert result == {}

    @pytest.mark.asyncio
    async def test_no_linked_issues_skipped(self) -> None:
        from sova.dashboard.routers.dependencies import _fetch_pr_map

        mock_prs = [{"number": 42, "url": "", "computed_state": "draft", "state_label": "", "linked_issues": []}]
        with patch("sova.work.pr_state.list_open_prs_with_state", return_value=mock_prs) as listing:
            result = await _fetch_pr_map(Path("/project"))
        listing.assert_awaited_once()

        assert result == {}


class TestParseIssueInt:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            pytest.param("507", 507, id="plain-number"),
            pytest.param("#507", 507, id="hash-prefix"),
            pytest.param("  42 ", 42, id="whitespace"),
        ],
    )
    def test_parses_valid(self, raw: str, expected: int) -> None:
        from sova.dashboard.routers.dependencies import _parse_issue_int

        assert _parse_issue_int(raw) == expected

    @pytest.mark.parametrize(
        "raw",
        [
            pytest.param(None, id="none"),
            pytest.param("", id="empty-string"),
            pytest.param("abc", id="malformed"),
        ],
    )
    def test_returns_none_for_invalid(self, raw: str | None) -> None:
        from sova.dashboard.routers.dependencies import _parse_issue_int

        assert _parse_issue_int(raw) is None


class TestFetchAgentMap:
    @pytest.mark.asyncio
    async def test_builds_agent_map(self) -> None:
        from sova.dashboard.routers.dependencies import _fetch_agent_map

        mock_data = {
            "agents": [
                {"issue": "10", "run_id": 5, "role": "developer", "status": "running", "elapsed_seconds": 90},
            ]
        }
        with patch("sova.runs.lifecycle.get_unified_agents", return_value=mock_data):
            result = await _fetch_agent_map()
        assert result[10]["run_id"] == 5
        assert result[10]["role"] == "developer"
        assert result[10]["elapsed_seconds"] == 90

    @pytest.mark.asyncio
    async def test_multiple_agents_same_issue_keeps_highest_run_id(self) -> None:
        from sova.dashboard.routers.dependencies import _fetch_agent_map

        mock_data = {
            "agents": [
                {"issue": "10", "run_id": 3, "role": "developer", "status": "running"},
                {"issue": "10", "run_id": 7, "role": "developer", "status": "running"},
            ]
        }
        with patch("sova.runs.lifecycle.get_unified_agents", return_value=mock_data):
            result = await _fetch_agent_map()
        assert result[10]["run_id"] == 7

    @pytest.mark.asyncio
    async def test_agent_fetch_failure_returns_empty(self) -> None:
        from sova.dashboard.routers.dependencies import _fetch_agent_map

        with patch("sova.runs.lifecycle.get_unified_agents", side_effect=RuntimeError("fail")):
            result = await _fetch_agent_map()
        assert result == {}

    @pytest.mark.asyncio
    async def test_skips_agents_without_issue(self) -> None:
        from sova.dashboard.routers.dependencies import _fetch_agent_map

        mock_data = {"agents": [{"issue": None, "run_id": 1, "role": "dev", "status": "running"}]}
        with patch("sova.runs.lifecycle.get_unified_agents", return_value=mock_data):
            result = await _fetch_agent_map()
        assert result == {}

    @pytest.mark.asyncio
    async def test_handles_hash_prefix(self) -> None:
        from sova.dashboard.routers.dependencies import _fetch_agent_map

        mock_data = {"agents": [{"issue": "#42", "run_id": 1, "role": "dev", "status": "running"}]}
        with patch("sova.runs.lifecycle.get_unified_agents", return_value=mock_data):
            result = await _fetch_agent_map()
        assert 42 in result


class TestFetchHandoffMap:
    def test_builds_handoff_map(self) -> None:
        from sova.dashboard.routers.dependencies import _fetch_handoff_map

        mock_handoffs = [
            {
                "issue": "10",
                "status": "awaiting_action",
                "next_actions": [{"label": "Address PR", "role": "address-pr"}],
            },
            {
                "issue": "20",
                "status": "awaiting_action",
                "next_actions": [{"label": "Integrate PR", "role": "integrate-pr"}],
            },
        ]
        with patch("sova.runs.handoff_store.get_all_handoffs", return_value=mock_handoffs):
            result = _fetch_handoff_map(Path("/project"))
        assert result[10]["next_action"] == "Address PR"
        assert result[20]["next_action"] == "Integrate PR"

    def test_empty_next_actions(self) -> None:
        from sova.dashboard.routers.dependencies import _fetch_handoff_map

        mock_handoffs = [{"issue": "10", "status": "awaiting_action", "next_actions": []}]
        with patch("sova.runs.handoff_store.get_all_handoffs", return_value=mock_handoffs):
            result = _fetch_handoff_map(Path("/project"))
        assert result[10]["next_action"] == ""

    def test_handoff_fetch_failure_returns_empty(self) -> None:
        from sova.dashboard.routers.dependencies import _fetch_handoff_map

        with patch("sova.runs.handoff_store.get_all_handoffs", side_effect=OSError("fail")):
            result = _fetch_handoff_map(Path("/project"))
        assert result == {}

    def test_skips_handoffs_without_issue(self) -> None:
        from sova.dashboard.routers.dependencies import _fetch_handoff_map

        mock_handoffs = [{"issue": None, "status": "awaiting_action", "next_actions": [{"label": "test"}]}]
        with patch("sova.runs.handoff_store.get_all_handoffs", return_value=mock_handoffs):
            result = _fetch_handoff_map(Path("/project"))
        assert result == {}

    def test_handles_hash_prefix(self) -> None:
        from sova.dashboard.routers.dependencies import _fetch_handoff_map

        mock_handoffs = [{"issue": "#42", "status": "awaiting_action", "next_actions": [{"label": "Review"}]}]
        with patch("sova.runs.handoff_store.get_all_handoffs", return_value=mock_handoffs):
            result = _fetch_handoff_map(Path("/project"))
        assert 42 in result

    def test_filters_out_non_awaiting_action_status(self) -> None:
        from sova.dashboard.routers.dependencies import _fetch_handoff_map

        mock_handoffs = [
            {"issue": "10", "status": "awaiting_action", "next_actions": [{"label": "Review"}]},
            {"issue": "20", "status": "completed", "next_actions": [{"label": "Address PR"}]},
            {"issue": "30", "status": "failed", "next_actions": [{"label": "Retry"}]},
        ]
        with patch("sova.runs.handoff_store.get_all_handoffs", return_value=mock_handoffs):
            result = _fetch_handoff_map(Path("/project"))
        assert 10 in result
        assert 20 not in result
        assert 30 not in result


class TestFetchLastRunMap:
    @pytest.mark.asyncio
    async def test_last_run_fetch_failure_returns_empty(self, tmp_path: Path) -> None:
        from sova.dashboard.routers.dependencies import _fetch_last_run_map

        with patch("sova.dashboard.routers.dependencies.get_session", side_effect=RuntimeError("no project")):
            result = await _fetch_last_run_map(tmp_path)
        assert result == {}

    @pytest.mark.asyncio
    async def test_returns_newest_terminal_run_per_issue(self, reset_db_rows, tmp_path: Path) -> None:
        from sova.dashboard.routers.dependencies import _fetch_last_run_map
        from sova.db.models import TaskRun
        from sova.db.session import get_session

        project_dir = str(tmp_path)

        async with await get_session(project_dir=project_dir) as session:
            async with session.begin():
                session.add(TaskRun(id=1, issue_number="42", status="failed", role="developer"))
                session.add(TaskRun(id=2, issue_number="42", status="done", role="developer"))
                session.add(TaskRun(id=3, issue_number="42", status="running", role="developer"))
                session.add(TaskRun(id=4, issue_number="99", status="interrupted", role="researcher"))

        result = await _fetch_last_run_map(project_dir)

        assert 42 in result
        assert result[42]["run_id"] == 2
        assert result[42]["status"] == "done"
        assert 99 in result
        assert result[99]["run_id"] == 4
        assert result[99]["status"] == "interrupted"


class TestDependencyAPI:
    @pytest.mark.asyncio
    async def test_graph_endpoint(self, client: AsyncClient) -> None:
        tasks = [
            _task(1, title="Base", state=TaskState.DONE),
            _task(2, title="Feature", body="## Dependencies\n- #1\n"),
        ]
        p1, p2, p3 = _mock_graph_context(tasks)
        f1, f2, f3, f4 = _mock_fetch_context()
        with p1, p2, p3, f1, f2, f3, f4:
            resp = await client.get("/api/dependencies/graph")
        assert resp.status_code == 200
        data = resp.json()
        assert "nodes" in data
        assert "edges" in data
        assert "validation" in data

    @pytest.mark.asyncio
    async def test_graph_endpoint_reads_config_through_both_bound_sites(self, client: AsyncClient) -> None:
        """``_patch_graph_config`` patches two bindings; a dead one would silently hit the real config."""
        tasks = [_task(1, title="Base", state=TaskState.DONE)]
        _, p2, p3 = _mock_graph_context(tasks)
        f1, f2, f3, f4 = _mock_fetch_context()
        router_cfg = MagicMock()
        service_cfg = MagicMock()
        with (
            patch("sova.dashboard.routers.dependencies.load_config", return_value=router_cfg) as router_load,
            patch("sova.dashboard.services.work_item_service.load_config", return_value=service_cfg) as service_load,
            p2,
            p3,
            f1,
            f2,
            f3,
            f4,
        ):
            resp = await client.get("/api/dependencies/graph")
        assert resp.status_code == 200
        router_load.assert_called()
        service_load.assert_called()

    @pytest.mark.asyncio
    async def test_graph_endpoint_with_pr_enrichment(self, client: AsyncClient) -> None:
        tasks = [_task(1, title="In Review", state=TaskState.IN_REVIEW)]
        pr_map = {
            1: {
                "pr_number": 99,
                "pr_url": "https://github.com/test/pull/99",
                "pr_state": "approved_ci_green",
                "pr_state_label": "Ready to Merge",
            }
        }
        p1, p2, p3 = _mock_graph_context(tasks)
        f1, f2, f3, f4 = _mock_fetch_context(pr_map=pr_map)
        with p1, p2, p3, f1, f2, f3, f4:
            resp = await client.get("/api/dependencies/graph")
        assert resp.status_code == 200
        node = resp.json()["nodes"][0]
        assert node["pr_number"] == 99
        assert node["pr_state"] == "approved_ci_green"
        # PR-state-aware action override: approved_ci_green -> integrate-pr only
        assert len(node["available_actions"]) == 1
        assert node["available_actions"][0]["role"] == "integrate-pr"

    @pytest.mark.asyncio
    async def test_graph_endpoint_pr_fetch_failure(self, client: AsyncClient) -> None:
        """PR fetch failure should not break the graph endpoint (fail-open)."""
        tasks = [_task(1, title="Feature")]
        p1, p2, p3 = _mock_graph_context(tasks)
        f1, f2, f3, f4 = _mock_fetch_context()
        with p1, p2, p3, f1, f2, f3, f4:
            resp = await client.get("/api/dependencies/graph")
        assert resp.status_code == 200
        node = resp.json()["nodes"][0]
        assert "pr_number" not in node

    @pytest.mark.asyncio
    async def test_ready_endpoint(self, client: AsyncClient) -> None:
        tasks = [
            _task(1, title="Ready Task", state=TaskState.RESEARCHED, labels=["agent:ready", "priority: high"]),
        ]
        p1, p2, p3 = _mock_graph_context(tasks)
        s1, s2 = _mock_ready_sources()
        with p1, p2, p3, s1, s2:
            resp = await client.get("/api/dependencies/ready")
        assert resp.status_code == 200
        data = resp.json()
        assert data["ready"] == [
            {
                "id": 1,
                "title": "Ready Task",
                "state": "researched",
                "state_label": "Researched",
                "state_color": "purple",
                "milestone": "",
                "url": "",
                "priority": "high",
                "mode": "autonomous",
                "rank": 1,
                "why": ["priority:high", "state:researched"],
            }
        ]

    @pytest.mark.asyncio
    async def test_ready_endpoint_ranks_by_priority_then_unblocks_then_phase(self, client: AsyncClient) -> None:
        tasks = [
            _task(1, state=TaskState.RESEARCHED, labels=["agent:ready", "priority: low"]),
            _task(2, state=TaskState.TRIAGED, labels=["agent:ready", "priority: high"], milestone="Phase 2"),
            _task(3, state=TaskState.TRIAGED, labels=["agent:ready", "priority: high"], milestone="Phase 1"),
            _task(4, state=TaskState.RESEARCHED, labels=["agent:ready", "priority: high"], milestone="Phase 1"),
            _task(5, state=TaskState.BACKLOG, body="## Dependencies\n- #4\n"),
        ]
        p1, p2, p3 = _mock_graph_context(tasks)
        s1, s2 = _mock_ready_sources()
        with p1, p2, p3, s1, s2:
            resp = await client.get("/api/dependencies/ready")
        ready = resp.json()["ready"]
        assert [r["id"] for r in ready] == [4, 3, 2, 1]
        assert [r["rank"] for r in ready] == [1, 2, 3, 4]
        assert ready[0]["why"] == ["priority:high", "unblocks:1", "phase:1", "state:researched"]

    @pytest.mark.asyncio
    async def test_ready_endpoint_is_autonomous_only(self, client: AsyncClient) -> None:
        """The old endpoint also listed `unclassified` issues in any non-excluded state."""
        tasks = [
            _task(1, state=TaskState.RESEARCHED),
            _task(2, state=TaskState.BACKLOG, labels=["agent:ready"]),
            _task(3, state=TaskState.RESEARCHED, labels=["agent:ready", "agent:human-only"]),
            _task(4, state=TaskState.RESEARCHED, labels=["agent:ready"]),
        ]
        p1, p2, p3 = _mock_graph_context(tasks)
        s1, s2 = _mock_ready_sources()
        with p1, p2, p3, s1, s2:
            resp = await client.get("/api/dependencies/ready")
        assert [r["id"] for r in resp.json()["ready"]] == [4]

    @pytest.mark.asyncio
    async def test_ready_endpoint_excludes_running_and_open_pr_issues(self, client: AsyncClient) -> None:
        tasks = [_task(n, state=TaskState.RESEARCHED, labels=["agent:ready"]) for n in (1, 2, 3, 4)]
        p1, p2, p3 = _mock_graph_context(tasks)
        s1, s2 = _mock_ready_sources(
            prs=[{"number": 9, "linked_issue": 2}, {"number": 10, "linked_issue": 3, "linked_issues": [3, 4]}],
            agents=[{"issue": "1", "run_id": 5}],
        )
        with p1, p2, p3, s1, s2:
            resp = await client.get("/api/dependencies/ready")
        assert resp.json()["ready"] == []

    @pytest.mark.asyncio
    async def test_ready_endpoint_excludes_an_agent_issue_written_with_a_hash(self, client: AsyncClient) -> None:
        tasks = [_task(n, state=TaskState.RESEARCHED, labels=["agent:ready"]) for n in (1, 2)]
        p1, p2, p3 = _mock_graph_context(tasks)
        s1, s2 = _mock_ready_sources(agents=[{"issue": "#1", "run_id": 5}])
        with p1, p2, p3, s1, s2:
            resp = await client.get("/api/dependencies/ready")
        assert [r["id"] for r in resp.json()["ready"]] == [2]

    @pytest.mark.asyncio
    async def test_ready_and_next_tasks_return_the_same_entries(self, client: AsyncClient) -> None:
        """Both endpoints read one exclusion helper and one ranker, so they cannot drift apart."""
        tasks = [
            _task(1, state=TaskState.RESEARCHED, labels=["agent:ready", "priority: low"]),
            _task(2, state=TaskState.TRIAGED, labels=["agent:ready", "priority: high"], milestone="Phase 1"),
            _task(3, state=TaskState.RESEARCHED, labels=["agent:ready"]),
            _task(4, state=TaskState.RESEARCHED, labels=["agent:ready"]),
        ]
        prs = [{"number": 9, "linked_issue": 3}]
        agents = [{"issue": "#4", "run_id": 5}]
        p1, p2, p3 = _mock_graph_context(tasks)
        s1, s2 = _mock_ready_sources(prs=prs, agents=agents)
        with p1, p2, p3, s1, s2:
            ready = (await client.get("/api/dependencies/ready")).json()["ready"]
            next_tasks = (await client.get("/api/agents/next-tasks?limit=50")).json()["tasks"]
        assert [r["id"] for r in ready] == [2, 1]
        assert ready == next_tasks

    @pytest.mark.asyncio
    @pytest.mark.parametrize("milestone", ["Phase 1: Ship It", "phase 1: ship it", "3"])
    async def test_ready_milestone_lists_only_the_issues_the_fetch_returned(
        self, client: AsyncClient, milestone: str
    ) -> None:
        """`gh issue list --milestone` takes a number or a title in any case; nodes carry the canonical title.

        The out-of-milestone dependency (#1) is fetched to classify #2's blocker but is never offered, and
        no spelling of the milestone makes the endpoint answer with an empty list.
        """
        outside = _task(1, state=TaskState.RESEARCHED, labels=["agent:ready"], milestone="Phase 2")
        members = [
            _task(
                2,
                state=TaskState.RESEARCHED,
                labels=["agent:ready"],
                milestone="Phase 1: Ship It",
                body="## Dependencies\n- #1\n",
            ),
            _task(3, state=TaskState.RESEARCHED, labels=["agent:ready"], milestone="Phase 1: Ship It"),
        ]
        adapter = _milestone_adapter({milestone: members}, {1: outside})
        s1, s2 = _mock_ready_sources()
        with (
            patch("sova.dashboard.services.work_item_service.load_config"),
            patch("sova.adapters.create_adapter", return_value=adapter),
            s1,
            s2,
        ):
            filtered = (await client.get("/api/dependencies/ready", params={"milestone": milestone})).json()["ready"]
        assert [r["id"] for r in filtered] == [3]
        assert [r["rank"] for r in filtered] == [1]

    @pytest.mark.asyncio
    async def test_ready_milestone_lists_every_issue_of_the_milestone_regardless_of_dependencies(
        self, client: AsyncClient
    ) -> None:
        a = _task(5, state=TaskState.RESEARCHED, labels=["agent:ready"], milestone="Phase 1: Ship It")
        b = _task(6, state=TaskState.TRIAGED, labels=["agent:ready"], milestone="Phase 1: Ship It")
        adapter = _milestone_adapter({"3": [a, b]}, {})
        s1, s2 = _mock_ready_sources()
        with (
            patch("sova.dashboard.services.work_item_service.load_config"),
            patch("sova.adapters.create_adapter", return_value=adapter),
            s1,
            s2,
        ):
            ready = (await client.get("/api/dependencies/ready?milestone=3")).json()["ready"]
        assert [r["id"] for r in ready] == [5, 6]

    @pytest.mark.asyncio
    async def test_ready_milestone_matching_nothing_is_an_empty_list(self, client: AsyncClient) -> None:
        adapter = _milestone_adapter({}, {})
        s1, s2 = _mock_ready_sources()
        with (
            patch("sova.dashboard.services.work_item_service.load_config"),
            patch("sova.adapters.create_adapter", return_value=adapter),
            s1,
            s2,
        ):
            resp = await client.get("/api/dependencies/ready?milestone=Phase 9")
        assert resp.status_code == 200
        assert resp.json() == {"ready": []}

    @pytest.mark.asyncio
    async def test_ready_endpoint_pr_source_failure_degrades_instead_of_a_500(self, client: AsyncClient) -> None:
        """Any error from the PR source fails open here, exactly as it does for `/agents/next-tasks`."""
        tasks = [_task(1, state=TaskState.RESEARCHED, labels=["agent:ready"])]
        p1, p2, p3 = _mock_graph_context(tasks)
        with (
            p1,
            p2,
            p3,
            patch(
                "sova.work.pr_state.list_open_prs_with_state",
                new_callable=AsyncMock,
                side_effect=KeyError("linked_issues"),
            ),
            patch(
                "sova.runs.lifecycle.get_unified_agents",
                new_callable=AsyncMock,
                return_value={"agents": [], "completed": []},
            ),
        ):
            resp = await client.get("/api/dependencies/ready")
        assert resp.status_code == 200
        assert [r["id"] for r in resp.json()["ready"]] == [1]

    @pytest.mark.asyncio
    async def test_ready_endpoint_empty_pool_is_an_empty_list_with_200(self, client: AsyncClient) -> None:
        p1, p2, p3 = _mock_graph_context([])
        s1, s2 = _mock_ready_sources()
        with p1, p2, p3, s1, s2:
            resp = await client.get("/api/dependencies/ready")
        assert resp.status_code == 200
        assert resp.json() == {"ready": []}

    @pytest.mark.asyncio
    async def test_chain_endpoint(self, client: AsyncClient) -> None:
        tasks = [
            _task(1, title="Base"),
            _task(2, title="Middle", body="## Dependencies\n- #1\n"),
            _task(3, title="Top", body="## Dependencies\n- #2\n"),
        ]
        p1, p2, p3 = _mock_graph_context(tasks)
        with p1, p2, p3:
            resp = await client.get("/api/dependencies/chain/3")
        assert resp.status_code == 200
        data = resp.json()
        assert data["issue"] == 3
        assert len(data["chain"]) == 3

    @pytest.mark.asyncio
    async def test_chain_unknown_issue(self, client: AsyncClient) -> None:
        p1, p2, p3 = _mock_graph_context([])
        with p1, p2, p3:
            resp = await client.get("/api/dependencies/chain/999")
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_graph_endpoint_error(self, client: AsyncClient) -> None:
        f1, f2, f3, f4 = _mock_fetch_context()
        with (
            patch(
                "sova.dashboard.routers.dependencies._build_graph",
                side_effect=RuntimeError("boom"),
            ),
            f1,
            f2,
            f3,
            f4,
        ):
            resp = await client.get("/api/dependencies/graph")
        assert resp.status_code == 500
        assert resp.json() == {"detail": "Internal error"}

    @pytest.mark.asyncio
    async def test_graph_endpoint_config_error(self, client: AsyncClient) -> None:
        from sova.dashboard.routers.dependencies import _ConfigError

        f1, f2, f3, f4 = _mock_fetch_context()
        with (
            patch(
                "sova.dashboard.routers.dependencies._build_graph",
                side_effect=_ConfigError("bad config"),
            ),
            f1,
            f2,
            f3,
            f4,
        ):
            resp = await client.get("/api/dependencies/graph")
        assert resp.status_code == 503

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("target", "url"),
        [
            pytest.param("load_ranking_graph", "/api/dependencies/ready", id="ready"),
            pytest.param("_build_graph", "/api/dependencies/chain/1", id="chain"),
        ],
    )
    @pytest.mark.parametrize(
        ("config_error", "status"),
        [
            pytest.param(False, 500, id="error"),
            pytest.param(True, 503, id="config-error"),
        ],
    )
    async def test_endpoint_error_status(
        self, client: AsyncClient, target: str, url: str, config_error: bool, status: int
    ) -> None:
        from sova.dashboard.routers.dependencies import _ConfigError

        error = _ConfigError("bad config") if config_error else RuntimeError("boom")
        with patch(f"sova.dashboard.routers.dependencies.{target}", side_effect=error):
            resp = await client.get(url)
        assert resp.status_code == status

    @pytest.mark.asyncio
    async def test_graph_endpoint_queue_position_enrichment(self, client: AsyncClient) -> None:
        """Nodes in the task queue get queue_position; others do not."""
        from unittest.mock import MagicMock

        tasks = [
            _task(1, title="Queued First"),
            _task(2, title="Queued Second"),
            _task(3, title="Not Queued"),
        ]
        mock_cfg = MagicMock()
        mock_cfg.supervisor.task_queue = [2, 1]
        p1 = _patch_graph_config(mock_cfg)
        p2 = patch("sova.adapters.create_adapter", return_value=AsyncMock())

        async def _build(adapter, *, milestone=""):
            return DependencyGraph(tasks)

        p3 = patch("sova.supervisor.dependency_graph.build_dependency_graph", side_effect=_build)
        f1, f2, f3, f4 = _mock_fetch_context()
        with p1, p2, p3, f1, f2, f3, f4:
            resp = await client.get("/api/dependencies/graph")
        assert resp.status_code == 200
        nodes = {n["id"]: n for n in resp.json()["nodes"]}
        assert nodes[1].get("queue_position") == 2
        assert nodes[2].get("queue_position") == 1
        assert "queue_position" not in nodes[3]

    @pytest.mark.asyncio
    async def test_graph_endpoint_queue_position_empty_queue(self, client: AsyncClient) -> None:
        """Empty queue leaves nodes without queue_position."""
        from unittest.mock import MagicMock

        tasks = [_task(1, title="Feature")]
        mock_cfg = MagicMock()
        mock_cfg.supervisor.task_queue = []
        p1 = _patch_graph_config(mock_cfg)
        p2 = patch("sova.adapters.create_adapter", return_value=AsyncMock())

        async def _build(adapter, *, milestone=""):
            return DependencyGraph(tasks)

        p3 = patch("sova.supervisor.dependency_graph.build_dependency_graph", side_effect=_build)
        f1, f2, f3, f4 = _mock_fetch_context()
        with p1, p2, p3, f1, f2, f3, f4:
            resp = await client.get("/api/dependencies/graph")
        assert resp.status_code == 200
        assert "queue_position" not in resp.json()["nodes"][0]


class TestEnrichWithQueuePosition:
    def test_adds_queue_position_to_matching_nodes(self) -> None:
        from unittest.mock import MagicMock

        from sova.dashboard.routers.dependencies import _enrich_with_queue_position

        mock_cfg = MagicMock()
        mock_cfg.supervisor.task_queue = [5, 3]
        graph_dict = {"nodes": [{"id": 3}, {"id": 5}, {"id": 7}]}
        with patch("sova.dashboard.routers.dependencies.load_config", return_value=mock_cfg):
            _enrich_with_queue_position(graph_dict, Path("/fake"))
        assert graph_dict["nodes"][0]["queue_position"] == 2
        assert graph_dict["nodes"][1]["queue_position"] == 1
        assert "queue_position" not in graph_dict["nodes"][2]

    def test_empty_queue_skips_enrichment(self) -> None:
        from unittest.mock import MagicMock

        from sova.dashboard.routers.dependencies import _enrich_with_queue_position

        mock_cfg = MagicMock()
        mock_cfg.supervisor.task_queue = []
        graph_dict = {"nodes": [{"id": 1}]}
        with patch("sova.dashboard.routers.dependencies.load_config", return_value=mock_cfg):
            _enrich_with_queue_position(graph_dict, Path("/fake"))
        assert "queue_position" not in graph_dict["nodes"][0]

    def test_config_failure_is_silent(self) -> None:
        from sova.dashboard.routers.dependencies import _enrich_with_queue_position

        graph_dict = {"nodes": [{"id": 1}]}
        with patch("sova.dashboard.routers.dependencies.load_config", side_effect=RuntimeError("nope")):
            _enrich_with_queue_position(graph_dict, Path("/fake"))
        assert "queue_position" not in graph_dict["nodes"][0]

    def test_malformed_node_without_id_is_skipped(self) -> None:
        from unittest.mock import MagicMock

        from sova.dashboard.routers.dependencies import _enrich_with_queue_position

        mock_cfg = MagicMock()
        mock_cfg.supervisor.task_queue = [1, 2]
        graph_dict = {"nodes": [{"id": 1}, {"no_id_key": 2}, {"id": 2}]}
        with patch("sova.dashboard.routers.dependencies.load_config", return_value=mock_cfg):
            _enrich_with_queue_position(graph_dict, Path("/fake"))
        assert graph_dict["nodes"][0]["queue_position"] == 1
        assert "queue_position" not in graph_dict["nodes"][1]
        assert graph_dict["nodes"][2]["queue_position"] == 2


# ---------------------------------------------------------------------------
# Priority extraction
# ---------------------------------------------------------------------------


class TestNodePriorityField:
    def test_no_labels_node_has_undefined_priority(self) -> None:
        task = _task(1)
        graph = DependencyGraph([task])
        data = graph.to_dict()
        assert data["nodes"][0]["priority"] == "undefined"

    @pytest.mark.parametrize(
        ("labels", "expected"),
        [
            pytest.param(["priority: critical"], "critical", id="critical"),
            pytest.param(["priority: high"], "high", id="high"),
            pytest.param(["priority: medium"], "medium", id="medium"),
            pytest.param(["priority: low"], "low", id="low"),
            pytest.param(["area: dashboard", "priority: low", "type: feature"], "low", id="mixed-labels"),
        ],
    )
    def test_label_sets_priority(self, labels: list[str], expected: str) -> None:
        task = _task(1, labels=labels)
        assert DependencyGraph([task]).to_dict()["nodes"][0]["priority"] == expected

    def test_priority_field_present_when_unlabelled(self) -> None:
        task = _task(5, labels=["area: dashboard"])
        node = DependencyGraph([task]).to_dict()["nodes"][0]
        assert "priority" in node
        assert node["priority"] == "undefined"


# ---------------------------------------------------------------------------
# is_human_only / is_interactive_recommended / is_ready label helpers
# ---------------------------------------------------------------------------


class TestIsHumanOnly:
    @pytest.mark.parametrize(
        ("labels", "expected"),
        [
            pytest.param([], False, id="no-labels"),
            pytest.param(["agent:human-only"], True, id="exact-match"),
            pytest.param(["Agent:Human-Only"], True, id="case-insensitive"),
            pytest.param(["  agent:human-only  "], True, id="with-spaces"),
            pytest.param(["area: dashboard", "priority: high"], False, id="unrelated-labels"),
            pytest.param(["type: feature", "agent:human-only", "priority: low"], True, id="among-other-labels"),
        ],
    )
    def test_detects_label(self, labels: list[str], expected: bool) -> None:
        assert is_human_only(labels) is expected


class TestIsInteractiveRecommended:
    @pytest.mark.parametrize(
        ("labels", "expected"),
        [
            pytest.param([], False, id="no-labels"),
            pytest.param(["agent:interactive-recommended"], True, id="exact-match"),
            pytest.param(["Agent:Interactive-Recommended"], True, id="case-insensitive"),
            pytest.param(["  agent:interactive-recommended  "], True, id="with-spaces"),
            pytest.param(["area: dashboard", "agent:human-only"], False, id="unrelated-labels"),
        ],
    )
    def test_detects_label(self, labels: list[str], expected: bool) -> None:
        assert is_interactive_recommended(labels) is expected


class TestIsOnHold:
    @pytest.mark.parametrize(
        ("labels", "expected"),
        [
            pytest.param([], False, id="no-labels"),
            pytest.param(["agent:on-hold"], True, id="exact-match"),
            pytest.param(["Agent:On-Hold"], True, id="case-insensitive"),
            pytest.param(["  agent:on-hold  "], True, id="with-spaces"),
            pytest.param(["area: dashboard", "agent:human-only"], False, id="unrelated-labels"),
            pytest.param(["agent:on-hold-forever"], False, id="prefix-is-not-a-match"),
        ],
    )
    def test_detects_label(self, labels: list[str], expected: bool) -> None:
        assert is_on_hold(labels) is expected


class TestIsReady:
    @pytest.mark.parametrize(
        ("labels", "expected"),
        [
            pytest.param([], False, id="no-labels"),
            pytest.param(["agent:ready"], True, id="exact-match"),
            pytest.param(["Agent:Ready"], True, id="case-insensitive"),
            pytest.param(["  agent:ready  "], True, id="with-spaces"),
            pytest.param(["area: dashboard", "priority: high"], False, id="unrelated-labels"),
            pytest.param(["type: feature", "agent:ready", "priority: low"], True, id="among-other-labels"),
            pytest.param(["agent:ready-for-review"], False, id="prefix-is-not-a-match"),
        ],
    )
    def test_detects_label(self, labels: list[str], expected: bool) -> None:
        assert is_ready(labels) is expected


class TestLocalAssessmentApplies:
    """Shared predicate: `check_human_involvement_gate()` and `queue_maintenance`
    must agree on when a local `task_assessments` record still applies."""

    def test_no_labels_applies(self) -> None:
        from sova.supervisor.labels import local_assessment_applies

        assert local_assessment_applies([]) is True

    @pytest.mark.parametrize(
        "label",
        [
            pytest.param("agent:ready", id="ready"),
            pytest.param("agent:human-only", id="human-only"),
            pytest.param("agent:interactive-recommended", id="interactive-recommended"),
            pytest.param("type: epic", id="epic"),
            # A stale local `ready` record must never be applied over (or skip the check of) a hold label.
            pytest.param("agent:on-hold", id="on-hold"),
            "agent:triaged",
            "agent:researched",
            "agent:in-progress",
            "agent:in-review",
            "agent:on-qa",
        ],
    )
    def test_label_does_not_apply(self, label: str) -> None:
        from sova.supervisor.labels import local_assessment_applies

        assert local_assessment_applies([label]) is False

    def test_unrelated_labels_apply(self) -> None:
        from sova.supervisor.labels import local_assessment_applies

        assert local_assessment_applies(["area: dashboard", "priority: high"]) is True


# ---------------------------------------------------------------------------
# to_dict: is_human_only / is_interactive_recommended fields
# ---------------------------------------------------------------------------


class TestToDictHumanInvolvementFlags:
    @pytest.mark.parametrize(
        ("labels", "human_only", "interactive"),
        [
            pytest.param(None, False, False, id="no-labels-both-false"),
            pytest.param(["agent:human-only"], True, False, id="human-only-label-sets-flag"),
            pytest.param(["agent:interactive-recommended"], False, True, id="interactive-recommended-label-sets-flag"),
            pytest.param(
                ["agent:human-only", "agent:interactive-recommended"],
                True,
                False,
                id="both-labels-human-only-takes-precedence",
            ),
        ],
    )
    def test_flags(self, labels: list[str] | None, human_only: bool, interactive: bool) -> None:
        tasks = [_task(1, labels=labels)]
        node = DependencyGraph(tasks).to_dict()["nodes"][0]
        assert node["is_human_only"] is human_only
        assert node["is_interactive_recommended"] is interactive

    def test_flags_present_alongside_existing_fields(self) -> None:
        tasks = [_task(1, labels=["type: epic", "agent:human-only", "priority: high"])]
        node = DependencyGraph(tasks).to_dict()["nodes"][0]
        assert node["is_epic"] is True
        assert node["is_human_only"] is True
        assert node["priority"] == "high"


class TestNodeSuitabilityField:
    """Every graph node carries the shared classifier's verdict (issue #1227)."""

    def test_every_node_has_a_suitability_object(self) -> None:
        graph = DependencyGraph([_task(1), _task(2)])
        for node in graph.to_dict()["nodes"]:
            assert set(node["suitability"]) == {"mode", "reasons", "blocked_by", "eligible"}

    def test_unlabelled_node_is_unclassified(self) -> None:
        node = DependencyGraph([_task(1)]).to_dict()["nodes"][0]
        assert node["suitability"]["mode"] == "unclassified"
        assert node["suitability"]["blocked_by"] == []

    def test_epic_node_mode(self) -> None:
        task = Task(id="1", title="epic", labels=["type: epic"])
        assert DependencyGraph([task]).to_dict()["nodes"][0]["suitability"]["mode"] == "epic"

    def test_blocked_node_lists_the_open_dependency(self) -> None:
        blocker = Task(id="1", title="blocker", state=TaskState.BACKLOG)
        blocked = Task(id="2", title="blocked", body="## Dependencies\n- #1\n", state=TaskState.BACKLOG)
        nodes = {n["id"]: n for n in DependencyGraph([blocker, blocked]).to_dict()["nodes"]}
        assert nodes[2]["suitability"]["mode"] == "blocked"
        assert nodes[2]["suitability"]["blocked_by"] == [1]

    def test_mode_serializes_as_a_plain_json_string(self) -> None:
        task = Task(id="1", title="ready", labels=["agent:ready"])
        payload = json.loads(json.dumps(DependencyGraph([task]).to_dict()))
        assert payload["nodes"][0]["suitability"]["mode"] == "autonomous"

    def test_human_only_label_and_mode_agree(self) -> None:
        task = Task(id="1", title="x", labels=["agent:human-only", "agent:interactive-recommended"])
        node = DependencyGraph([task]).to_dict()["nodes"][0]
        assert node["suitability"]["mode"] == "human"
        assert node["is_human_only"] is True
        assert node["is_interactive_recommended"] is False

    def test_interactive_label_and_blocked_mode_disagree_by_design(self) -> None:
        """The legacy booleans are label-only; `suitability` alone applies the
        full precedence chain, where `blocked` outranks `interactive`. An
        interactive-recommended issue with an open dependency therefore shows
        `is_interactive_recommended=True` (label present) alongside
        `suitability.mode="blocked"` (the verdict): a consumer must read
        `suitability.eligible`, not the legacy booleans or the bare mode, to
        know whether the issue is actually schedulable.
        """
        blocker = Task(id="1", title="blocker", state=TaskState.BACKLOG)
        blocked = Task(
            id="2",
            title="blocked",
            labels=["agent:interactive-recommended"],
            body="## Dependencies\n- #1\n",
            state=TaskState.BACKLOG,
        )
        nodes = {n["id"]: n for n in DependencyGraph([blocker, blocked]).to_dict()["nodes"]}
        assert nodes[2]["is_interactive_recommended"] is True
        assert nodes[2]["suitability"]["mode"] == "blocked"
        assert nodes[2]["suitability"]["eligible"] is False

    def test_done_node_with_ready_label_is_not_eligible(self) -> None:
        """`assess_suitability` never looks at `task.state`, so a DONE node
        with `agent:ready` still classifies `mode="autonomous"`; `eligible`
        is where state exclusion is folded in for this payload.
        """
        task = Task(id="1", title="done", labels=["agent:ready"], state=TaskState.DONE)
        node = DependencyGraph([task]).to_dict()["nodes"][0]
        assert node["suitability"]["mode"] == "autonomous"
        assert node["suitability"]["eligible"] is False

    def test_unclassified_backlog_node_is_eligible(self) -> None:
        task = Task(id="1", title="x", state=TaskState.BACKLOG)
        node = DependencyGraph([task]).to_dict()["nodes"][0]
        assert node["suitability"]["mode"] == "unclassified"
        assert node["suitability"]["eligible"] is True


class TestNodeLane:
    """A node carries the issue's lane, the one its Work board entry carries (issue #1798)."""

    _DEPENDS_ON_1 = "## Dependencies\n- #1\n"

    def test_a_closed_node_has_no_lane(self) -> None:
        task = _task(1, labels=["agent:ready"], state=TaskState.DONE)
        node = DependencyGraph([task]).to_dict()["nodes"][0]

        assert (node["lane"], node["lane_label"]) == (None, None)

    @pytest.mark.usefixtures("reset_db_rows")
    async def test_the_node_and_the_board_entry_agree(self) -> None:
        """Both read the graph's own task, so a queue listing with older labels cannot give the board another lane."""
        from sova.dashboard.services import work_board_service, work_item_service

        labels = {
            1: ["agent:ready"],
            2: ["agent:ready"],
            3: ["agent:interactive-recommended"],
            4: ["agent:human-only"],
            5: ["agent:on-hold", "agent:interactive-recommended"],
            6: ["type: epic", "agent:ready"],
            7: [],
        }
        tasks = [
            _task(n, labels=names, state=TaskState.TRIAGED, body="" if n == 1 else self._DEPENDS_ON_1)
            for n, names in labels.items()
        ]
        graph = DependencyGraph(tasks)
        queue = [{"issue": str(n), "title": "", "state": "triaged", "labels": [], "priority": 0} for n in labels]
        fetched = (queue, [], [], {"agents": [], "completed": []})
        with (
            patch.object(work_item_service, "_fetch_all_sources", AsyncMock(return_value=fetched)),
            patch.object(work_item_service, "fetch_sova_verdicts", AsyncMock(return_value={})),
            patch.object(work_item_service, "_load_graph_or_none", AsyncMock(return_value=graph)),
            patch.object(work_board_service, "load_ranking_graph", AsyncMock(return_value=graph)),
            patch.object(work_board_service, "board_exclusions", AsyncMock(return_value=(set(), set(), {}))),
            patch.object(work_board_service, "load_task_queue", AsyncMock(return_value=[])),
            patch.object(work_board_service, "load_hidden_issues", AsyncMock(return_value=[])),
            patch.object(work_board_service, "_active_runs", AsyncMock(return_value={})),
            patch.object(work_board_service, "_done_today", AsyncMock(return_value=[])),
        ):
            board = await work_board_service.build_board(Path("/tmp/lane-test-project"))

        on_board = {
            entry["number"]: (entry["lane"], entry["lane_label"])
            for column in board["columns"]
            for entry in board[column["entries"]]
        }
        on_graph = {node["id"]: (node["lane"], node["lane_label"]) for node in graph.to_dict()["nodes"]}
        assert on_board == on_graph
        assert on_graph == {
            1: ("autonomous", "SOVA work"),
            2: ("autonomous", "SOVA work"),
            3: ("interactive", "Interactive"),
            4: ("human", "Human only"),
            5: (None, None),
            6: (None, None),
            7: (None, None),
        }


class TestNodeActionsFollowMode:
    """The drawer's actions are decided server-side from the real classifier verdict (issue #1233)."""

    @staticmethod
    def _node(labels: list[str] | None, state: TaskState = TaskState.TRIAGED, body: str = "") -> dict:
        return DependencyGraph([_task(1, labels=labels, state=state, body=body)]).to_dict()["nodes"][0]

    @pytest.mark.parametrize(
        ("labels", "mode"),
        [
            pytest.param(["agent:human-only"], "human", id="human"),
            pytest.param(["type: epic"], "epic", id="epic"),
        ],
    )
    @pytest.mark.parametrize("state", [TaskState.TRIAGED, TaskState.RESEARCHED])
    def test_human_and_epic_offer_no_researcher_or_developer(
        self, labels: list[str], mode: str, state: TaskState
    ) -> None:
        node = self._node(labels, state=state)
        assert node["suitability"]["mode"] == mode
        assert node["available_actions"] == []

    def test_human_and_epic_keep_triage(self) -> None:
        for labels in (["agent:human-only"], ["type: epic"]):
            assert [a["id"] for a in self._node(labels, state=TaskState.BACKLOG)["available_actions"]] == ["triage"]

    def test_held_ticket_offers_no_researcher_or_developer(self) -> None:
        """A held ticket is dimmed and badged BLOCKED, so one click must not start a researcher or developer."""
        for state in (TaskState.TRIAGED, TaskState.RESEARCHED):
            node = self._node(["agent:on-hold"], state=state)
            assert node["suitability"]["mode"] == "blocked"
            assert node["suitability"]["reasons"] == [{"source": "label", "value": "agent:on-hold"}]
            assert node["available_actions"] == []

    def test_held_backlog_ticket_keeps_triage(self) -> None:
        node = self._node(["agent:on-hold"], state=TaskState.BACKLOG)
        assert [a["id"] for a in node["available_actions"]] == ["triage"]

    def test_dependency_blocked_ticket_offers_no_launch(self) -> None:
        blocker = _task(1, state=TaskState.BACKLOG)
        waiting = _task(2, body="## Dependencies\n- #1\n", state=TaskState.TRIAGED)
        node = {n["id"]: n for n in DependencyGraph([blocker, waiting]).to_dict()["nodes"]}[2]
        assert node["suitability"]["mode"] == "blocked"
        assert node["available_actions"] == []

    @pytest.mark.parametrize(
        ("labels", "expected"),
        [
            pytest.param(["agent:human-only"], ["view-spec"], id="human"),
            pytest.param(["type: epic"], ["view-spec"], id="epic"),
            pytest.param(["agent:interactive-recommended"], ["copy-command", "view-spec"], id="interactive"),
        ],
    )
    def test_spec_actions_that_start_an_agent_follow_the_mode(
        self, tmp_path: Path, labels: list[str], expected: list[str]
    ) -> None:
        """Approve & Develop runs the developer and Revise Spec re-runs the researcher, so both are launches."""
        task = _task(1, labels=labels, state=TaskState.RESEARCHED)
        spec = {"status": "draft", "complexity": "medium", "open_questions": []}
        with patch("sova.core.spec_utils.read_spec", return_value=spec):
            node = DependencyGraph([task]).to_dict(project_dir=tmp_path)["nodes"][0]
        assert [a["id"] for a in node["available_actions"]] == expected
        if "copy-command" in expected:
            assert node["available_actions"][0]["command"] == "/develop-full 1"

    def test_on_hold_ticket_keeps_its_pr_actions(self) -> None:
        task = _task(1, labels=["agent:on-hold"], state=TaskState.IN_REVIEW)
        pr_actions = {"awaiting_review": [{"id": "integrate-pr", "label": "Integrate PR", "role": "integrate-pr"}]}
        pr_map = {1: {"pr_number": 5, "pr_state": "awaiting_review"}}
        node = DependencyGraph([task]).to_dict(pr_map=pr_map, pr_state_actions=pr_actions)["nodes"][0]
        assert [a["id"] for a in node["available_actions"]] == ["integrate-pr"]

    def test_autonomous_and_unclassified_keep_the_state_actions(self) -> None:
        for labels in (["agent:ready"], []):
            assert [a["id"] for a in self._node(labels)["available_actions"]] == ["researcher"]

    def test_interactive_swaps_the_launch_for_a_copy_command(self) -> None:
        node = self._node(["agent:interactive-recommended"], state=TaskState.RESEARCHED)
        assert node["suitability"]["mode"] == "interactive"
        assert node["available_actions"] == [
            {"id": "copy-command", "label": "Copy command", "type": "copy", "command": "/develop-full 1"}
        ]

    def test_interactive_with_no_launch_action_gets_no_copy_command(self) -> None:
        assert self._node(["agent:interactive-recommended"], state=TaskState.NEEDS_SPEC)["available_actions"] == []

    def test_hold_on_a_dependency_blocked_ticket_stays_blocked(self) -> None:
        blocker = _task(1, state=TaskState.BACKLOG)
        held = _task(2, labels=["agent:on-hold"], body="## Dependencies\n- #1\n", state=TaskState.TRIAGED)
        node = {n["id"]: n for n in DependencyGraph([blocker, held]).to_dict()["nodes"]}[2]
        assert node["suitability"]["mode"] == "blocked"
        assert node["suitability"]["eligible"] is False
        # The classifier reports only the hold; to_dict() adds the open dependency so the drawer shows both.
        assert node["suitability"]["reasons"] == [
            {"source": "label", "value": "agent:on-hold"},
            {"source": "dependency", "value": 1},
        ]

    def test_held_ticket_is_not_eligible_and_lifting_the_hold_makes_it_eligible(self) -> None:
        assert self._node(["agent:on-hold"])["suitability"]["eligible"] is False
        assert self._node([])["suitability"]["eligible"] is True


class TestGetReadyTasksPrecomputedSuitabilities:
    """`get_ready_tasks(suitabilities=...)` must actually use the precomputed map."""

    def test_precomputed_entry_is_honoured_over_recomputing(self) -> None:
        """A deliberately wrong precomputed verdict must be trusted, proving
        the map is read rather than ignored."""
        task = _task(1, state=TaskState.BACKLOG)
        graph = DependencyGraph([task])
        wrong = Suitability(mode=SuitabilityMode.HUMAN, reasons=[{"source": "label", "value": "x"}])
        assert graph.get_ready_tasks({1: wrong}) == []

    def test_partial_map_falls_back_per_id_instead_of_crashing(self) -> None:
        """An id missing from the map must be classified fresh, not looked up
        with `[]` and crash with `KeyError`."""
        task1 = _task(1, state=TaskState.BACKLOG)
        task2 = _task(2, labels=["agent:human-only"], state=TaskState.BACKLOG)
        graph = DependencyGraph([task1, task2])
        ready = graph.get_ready_tasks({1: Suitability(mode=SuitabilityMode.AUTONOMOUS)})
        assert ready == [1]
