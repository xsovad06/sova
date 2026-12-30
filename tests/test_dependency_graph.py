"""Tests for sova.supervisor.dependency_graph: DAG engine and API endpoints."""

from __future__ import annotations

import asyncio
import re
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import AsyncMock, patch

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
    parse_dependencies,
)
from sova.supervisor.suitability import (
    RELATIONSHIPS_UNVERIFIED,
    assess_suitability,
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
    def test_single_task_no_deps(self) -> None:
        graph = DependencyGraph([_task(1)])
        assert graph.nodes == [1]
        assert graph.edges == []
        assert graph.get_ready_tasks() == [1]
        assert graph.validate().valid is True

    def test_ready_tasks_missing_dep_blocks(self) -> None:
        # Task 2 depends on #999 which is not in the graph
        tasks = [
            _task(2, body="## Dependencies\n- #999\n", state=TaskState.BACKLOG),
        ]
        graph = DependencyGraph(tasks)
        # Missing dep blocks readiness (fail-closed)
        assert graph.get_ready_tasks() == []

    def test_epic_excluded_from_ready(self) -> None:
        """Epics should never be included in ready tasks, regardless of state."""
        tasks = [_task(1, state=TaskState.BACKLOG, labels=["type: epic"])]
        graph = DependencyGraph(tasks)
        assert graph.get_ready_tasks() == []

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

    def test_to_dict_node_body_excerpt_strips_deps_section(self) -> None:
        """body_excerpt should not include the Dependencies header noise."""
        body = "Fix the login page.\n\n## Dependencies\n- #2\n"
        tasks = [_task(1, body=body)]
        node = DependencyGraph(tasks).to_dict()["nodes"][0]
        assert node["body_excerpt"].startswith("Fix")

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


# ---------------------------------------------------------------------------
# _get_spec_meta
# ---------------------------------------------------------------------------


class TestRequestedIssues:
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

    def test_open_questions_count_zero_when_none(self) -> None:
        """open_questions is 0 when spec has no open questions."""
        spec = {"status": "approved", "complexity": "low", "open_questions": []}
        with patch("sova.core.spec_utils.read_spec", return_value=spec):
            result = _get_spec_meta(7, project_dir=self._dummy_dir)
        assert result is not None
        assert result["open_questions"] == 0


# ---------------------------------------------------------------------------
# DependencyGraph.to_dict: RESEARCHED node spec enrichment
# ---------------------------------------------------------------------------


class TestToDict_SpecEnrichment:
    @pytest.fixture(autouse=True)
    def _dummy_project_dir(self, tmp_path: Path) -> None:
        self._dummy_dir = tmp_path / "project"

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


# ---------------------------------------------------------------------------
# build_dependency_graph (async)
# ---------------------------------------------------------------------------


def _builds(adapter: AsyncMock) -> int:
    """How many graph builds ran against *adapter*: each starts with one ``state=all`` window listing."""
    return sum(1 for call in adapter.list_tasks.await_args_list if call.args[0].state == "all")


class TestBuildDependencyGraph:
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
    async def test_invalidating_every_repo_also_covers_a_build_in_flight(self) -> None:
        adapter, entered, release = self._gated_adapter("owner/repo")

        build = asyncio.create_task(build_dependency_graph(adapter))
        await entered.wait()
        invalidate_graph_cache()
        release.set()
        await build

        assert "owner/repo" not in _graph_cache


class TestNativeRelationshipEdges:
    def test_native_blockers_are_edges_beside_the_body_ones(self) -> None:
        graph = DependencyGraph(
            [_task(1), _task(2), _task(3, body="## Dependencies\n- #1\n")],
            native_blockers={3: {1, 2, 3}},
        )

        assert graph.edges == [(3, 1), (3, 2)]  # the duplicate collapses, the self reference is dropped
        assert graph.get_dependents(2) == {3}
        assert graph.to_dict()["nodes"][2]["dependencies"] == [1, 2]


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
    async def test_a_blocker_that_cannot_be_fetched_blocks_as_a_missing_reference(self) -> None:
        adapter = _native_tracker([_task(10)], NativeRelationships(blockers={10: frozenset({50})}))
        adapter.get_task.side_effect = RuntimeError("not found")

        graph = await build_dependency_graph(adapter)

        assert graph.validate().missing_refs == [50]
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
    async def test_an_answer_for_an_issue_not_asked_about_is_dropped(self) -> None:
        adapter = _native_tracker(
            [_task(10)],
            NativeRelationships(blockers={10: frozenset(), 99: frozenset({10})}, external={99: frozenset({"o/r#1"})}),
        )

        graph = await build_dependency_graph(adapter)

        assert graph.get_dependents(10) == set()
        assert graph.external_blockers(99) == []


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
    async def test_the_open_listing_is_unbounded_and_follows_the_milestone(self) -> None:
        adapter = self._tracker(self._full_window(), [])

        await build_dependency_graph(adapter, milestone="Phase 1")

        window_filters, open_filters = (call.args[0] for call in adapter.list_tasks.await_args_list)
        assert (window_filters.state, window_filters.limit) == ("all", _GRAPH_ISSUE_LIMIT)
        assert (open_filters.state, open_filters.paginate, open_filters.milestone) == ("open", True, "Phase 1")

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


@pytest.fixture
async def client(reset_db_rows, dashboard_app):

    app = dashboard_app
    # The app's catch-all handler answers an unexpected failure with a 500, and Starlette re-raises it after.
    transport = ASGITransport(app=app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


class TestFetchPrMapUnknownState:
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


class TestFetchPrMap:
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
    async def test_pr_fetch_failure_returns_empty(self) -> None:
        from sova.dashboard.routers.dependencies import _fetch_pr_map

        with patch(
            "sova.work.pr_state.list_open_prs_with_state",
            side_effect=RuntimeError("API error"),
        ):
            result = await _fetch_pr_map(Path("/project"))

        assert result == {}


class TestParseIssueInt:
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


# ---------------------------------------------------------------------------
# is_human_only / is_interactive_recommended / is_ready label helpers
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# to_dict: is_human_only / is_interactive_recommended fields
# ---------------------------------------------------------------------------


class TestNodeSuitabilityField:
    """Every graph node carries the shared classifier's verdict (issue #1227)."""

    def test_epic_node_mode(self) -> None:
        task = Task(id="1", title="epic", labels=["type: epic"])
        assert DependencyGraph([task]).to_dict()["nodes"][0]["suitability"]["mode"] == "epic"

    def test_human_only_label_and_mode_agree(self) -> None:
        task = Task(id="1", title="x", labels=["agent:human-only", "agent:interactive-recommended"])
        node = DependencyGraph([task]).to_dict()["nodes"][0]
        assert node["suitability"]["mode"] == "human"
        assert node["is_human_only"] is True
        assert node["is_interactive_recommended"] is False


class TestNodeActionsFollowMode:
    """The drawer's actions are decided server-side from the real classifier verdict (issue #1233)."""

    @staticmethod
    def _node(labels: list[str] | None, state: TaskState = TaskState.TRIAGED, body: str = "") -> dict:
        return DependencyGraph([_task(1, labels=labels, state=state, body=body)]).to_dict()["nodes"][0]

    def test_on_hold_ticket_keeps_its_pr_actions(self) -> None:
        task = _task(1, labels=["agent:on-hold"], state=TaskState.IN_REVIEW)
        pr_actions = {"awaiting_review": [{"id": "integrate-pr", "label": "Integrate PR", "role": "integrate-pr"}]}
        pr_map = {1: {"pr_number": 5, "pr_state": "awaiting_review"}}
        node = DependencyGraph([task]).to_dict(pr_map=pr_map, pr_state_actions=pr_actions)["nodes"][0]
        assert [a["id"] for a in node["available_actions"]] == ["integrate-pr"]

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
