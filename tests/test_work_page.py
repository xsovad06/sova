"""The Work page (#1470) and the action state behind its buttons (#1146). Covers the page route and the /agents
redirect, the board columns coming from GET /api/work/board with no state-to-column table in the page, the fields
the cards and drawer read, the board refreshing only from the shared socket, Start falling back to the queue when no
slot is free, the server's list of running actions (rebase in the background, the Stop answer for a run the
dashboard did not start), and the core helper (core/action-state.js) that shows an action's running state and result
on its card. The page modules run under node against stubs: there is no browser in the test suite, so the look of
the page was checked by hand against the mockup.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import shutil
import subprocess
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

from sova.adapters.base import Task, TaskState
from sova.adapters.priority import Priority
from sova.config.models import ProjectConfig
from sova.dashboard.services import action_registry, work_board_service
from sova.supervisor.dependency_graph import DependencyGraph
from sova.work.display import LANE_LABELS
from sova.work.state import WorkItemState, WorkStage, get_actions, stage_color, stage_label
from tests.conftest import DASHBOARD_DIR, csrf_request_headers
from tests.core_js import NODE_CORE_JS_READER

_STATIC = DASHBOARD_DIR / "static"
_WORK_JS = _STATIC / "js" / "pages" / "work"
_TEMPLATES = DASHBOARD_DIR / "templates"
PROJECT = Path("/tmp/work-page-test-project")


def _require_node() -> None:
    if shutil.which("node") is None:
        if os.environ.get("CI"):
            pytest.fail("node is required in CI to run the Work page modules")
        pytest.skip("node is required to run the Work page modules")


def _work_sources() -> dict[str, str]:
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(_WORK_JS.glob("*.js"))}


@pytest.fixture
async def client(dashboard_app) -> AsyncIterator[AsyncClient]:
    async with AsyncClient(transport=ASGITransport(app=dashboard_app), base_url="http://test") as ac:
        ac.headers.update(csrf_request_headers(ac))
        yield ac


@pytest.fixture(autouse=True)
def _fresh_state() -> Iterator[None]:
    action_registry.reset_actions()
    work_board_service.reset_board_cache()
    yield
    action_registry.reset_actions()
    work_board_service.reset_board_cache()


# Page, redirect, sidebar ----------------------------------------------------


def _task_read(tasks: list[Task], *, failed: bool = False) -> object:
    from sova.dashboard.services.queue_service import _TaskRead

    return _TaskRead(tasks, failed=failed)


def _tracker(queue_service: object, case: str, *, tasks: list[Task] | None = None) -> contextlib.ExitStack:
    """Patch the queue service's tracker read: `config`, `no_repo`, `adapter` and `rate_limited` fail, `read` works."""
    cfg = MagicMock()
    cfg.task_source.type = "github"
    cfg.github_repo = "" if case == "no_repo" else "o/r"
    adapter = MagicMock()
    adapter.list_tasks = AsyncMock(
        side_effect=RuntimeError("gh down") if case == "adapter" else None, return_value=list(tasks or [])
    )
    quota = MagicMock()
    quota.should_skip.return_value = case == "rate_limited"
    load = MagicMock(side_effect=OSError("db") if case == "config" else None, return_value=cfg)
    stack = contextlib.ExitStack()
    stack.enter_context(patch.object(queue_service, "load_config", load))
    stack.enter_context(patch("sova.adapters.create_adapter", return_value=adapter))
    stack.enter_context(patch("sova.supervisor.github_quota.get_github_quota_tracker", return_value=quota))
    return stack


class TestPage:
    async def test_work_serves_the_page_with_header_board_chains_and_drawer(self, client: AsyncClient) -> None:
        resp = await client.get("/work")

        assert resp.status_code == 200
        for marker in ('id="work-header"', 'id="work-board"', 'id="work-chains"', 'id="work-drawer"'):
            assert marker in resp.text
        assert "<title>Work - SOVA</title>" in resp.text

    async def test_agents_redirects_to_work(self, client: AsyncClient) -> None:
        resp = await client.get("/agents", follow_redirects=False)

        assert resp.status_code == 301
        assert resp.headers["location"] == "/work"

    async def test_the_sidebar_names_the_page_work(self, client: AsyncClient) -> None:
        html = (await client.get("/work")).text

        assert 'href="/work"' in html
        assert 'aria-label="Work"' in html
        assert 'aria-label="Agents"' not in html

    def test_the_old_task_list_and_kanban_are_gone_everywhere(self) -> None:
        agents_dir = _STATIC / "js" / "pages" / "agents"
        assert not (agents_dir / "work-items.js").exists()
        assert not (agents_dir / "kanban.js").exists()
        sources = [*_TEMPLATES.glob("*.html"), *(_STATIC / "js").rglob("*.js")]
        for path in sources:
            text = path.read_text(encoding="utf-8")
            assert "work-items.js" not in text, path.name
            assert "kanban.js" not in text, path.name
            assert "switch-agent-view" not in text, path.name

    async def test_the_header_offers_triage_all_beside_run_planner_disabled_until_it_has_a_count(
        self, client: AsyncClient
    ) -> None:
        html = (await client.get("/work")).text

        actions = re.search(
            r'<h2 class="text-2xl font-semibold">Work</h2>\s*<div class="flex items-center gap-2">(.*?)</div>\s*</div>',
            html,
            re.DOTALL,
        )
        assert actions, "the Work header's action group"
        group = actions.group(1)
        button = re.search(r'<button[^>]*id="triage-all-btn"[^>]*>', group).group(0)
        assert "sova-btn-warning" in button
        assert " disabled" in button
        assert '<span id="triage-all-count" class="sova-inline-count tabular-nums">--</span>' in group
        assert re.search(r'id="triage-all-btn".*?</button>\s*<button[^>]*id="run-planner-btn"', group, re.DOTALL), (
            "Triage all sits directly before Run Planner in the same action group"
        )

    async def test_the_untriaged_endpoint_lists_the_backlog_issues_for_triage_all(self, client: AsyncClient) -> None:
        tasks = [
            Task(id="7", title="Seven", state=TaskState.TRIAGED),
            Task(id="9", title="Nine", state=TaskState.BACKLOG),
            Task(id="3", title="Three", state=TaskState.BACKLOG),
        ]
        read = _task_read(tasks)
        with patch("sova.dashboard.services.queue_service._read_actionable_tasks", AsyncMock(return_value=read)):
            body = (await client.get("/api/queue/untriaged")).json()

        assert body == {"untriaged": [{"issue": "9", "title": "Nine"}, {"issue": "3", "title": "Three"}]}, (
            "the backlog issues, in queue order"
        )

    async def test_a_failed_tracker_read_reports_untriaged_as_unknown(self, client: AsyncClient) -> None:
        """An empty read the tracker could not answer is no count, not a count of 0."""
        read = _task_read([], failed=True)
        with patch("sova.dashboard.services.queue_service._read_actionable_tasks", AsyncMock(return_value=read)):
            body = (await client.get("/api/queue/untriaged")).json()

        assert body == {"untriaged": None}

    async def test_a_github_source_without_a_repo_reports_untriaged_as_unknown(
        self, client: AsyncClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from sova.dashboard.services import queue_service

        monkeypatch.setattr(queue_service, "_queue_cache", {})
        cfg = MagicMock()
        cfg.task_source.type = "github"
        cfg.github_repo = ""
        with patch.object(queue_service, "load_config", return_value=cfg):
            body = (await client.get("/api/queue/untriaged")).json()

        assert body == {"untriaged": None}

    @pytest.mark.parametrize(
        ("case", "failed"),
        [("config", True), ("no_repo", True), ("adapter", True), ("rate_limited", True), ("read", False)],
    )
    async def test_the_queue_service_returns_whether_its_tracker_read_failed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str, failed: bool
    ) -> None:
        from sova.dashboard.services import queue_service

        monkeypatch.setattr(queue_service, "_queue_cache", {})
        with _tracker(queue_service, case):
            read = await queue_service._read_actionable_tasks(tmp_path)

        assert read.tasks == []
        assert read.failed is failed

    async def test_a_good_read_after_a_failed_one_is_not_a_failure(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The failure travels with each read: a failed one never sticks to the project's later reads."""
        from sova.dashboard.services import queue_service

        monkeypatch.setattr(queue_service, "_queue_cache", {})
        with _tracker(queue_service, "adapter"):
            assert await queue_service.untriaged_issues(tmp_path) is None
        with _tracker(queue_service, "read", tasks=[Task(id="5", title="Five", state=TaskState.BACKLOG)]):
            assert await queue_service.untriaged_issues(tmp_path) == [{"issue": "5", "title": "Five"}]
        assert (await queue_service._read_actionable_tasks(tmp_path)).failed is False, "a cache hit is a good read"

    async def test_a_failed_read_with_an_expired_cache_entry_is_unknown(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A stale cached list is dropped, not served, when the refetch fails: the backlog is then unknown."""
        from sova.dashboard.services import queue_service

        stale = [Task(id="5", title="Five", state=TaskState.BACKLOG)]
        expired = queue_service.time.monotonic() - queue_service._QUEUE_CACHE_TTL - 1
        monkeypatch.setattr(queue_service, "_queue_cache", {str(tmp_path): (expired, stale)})
        with _tracker(queue_service, "adapter"):
            assert await queue_service.untriaged_issues(tmp_path) is None
        assert str(tmp_path) not in queue_service._queue_cache

    def test_triage_all_counts_confirms_and_starts_one_triage_batch(self, tmp_path: Path) -> None:
        out = _run_node(tmp_path, "triage-all")

        assert out["beforeRead"] == ["--", True], "no count yet is not a count of zero"
        assert out["failedRead"] == ["--", True], "a failed read is not an empty backlog"
        assert out["goodRead"] == ["10", False]
        assert out["laterFailureKeeps"] == ["10", False]
        assert out["unknownKeeps"] == ["10", False], "an unreadable tracker is not an empty backlog"
        confirm = out["confirm"]
        assert confirm["message"].startswith("Triage 10 backlog issues.")
        assert confirm["opts"]["title"] == "Triage all"
        assert confirm["opts"]["confirmText"] == "Triage 10"
        assert confirm["opts"]["details"][0] == "#100 Issue 0"
        assert confirm["opts"]["details"][-1] == "and 2 more", "eight listed, the rest counted"
        assert out["cancelledRequests"] == []
        assert out["batchRequest"] == [{"issues": [str(100 + i) for i in range(10)], "action": "triage", "options": {}}]
        assert out["started"] == [["b1", "triage", 10]]
        assert out["whileRunning"] is True
        assert out["afterBatch"] == ["0", True, ["GET /api/queue/untriaged"]], "a finished batch re-reads the count"
        assert out["disabledDuringConfirm"] is True
        assert out["disabledDuringPost"] == [True, "function"], "disabled while the batch request is in flight"
        assert out["doubleClick"] == {"confirms": 1, "posts": 1, "started": 1}, "repeated clicks start one batch"
        assert out["batchStartedDuringConfirm"] == [0, [["A batch is already running: nothing was sent", "info"]]], (
            "a batch that started during the confirm is not collided with, and the user is told"
        )
        assert out["shrunkRequest"] == [["101", "102"]], "only confirmed issues still in the backlog are sent"
        assert out["backlogGoneDuringConfirm"] == [
            0,
            [["These issues are no longer in the backlog: nothing was sent", "info"]],
        ]
        toasts, disabled, started = out["refused"]
        assert toasts == [["A batch is already running", "error"]]
        assert disabled is False
        assert started == 0

    def test_the_supervisor_page_links_to_work_instead_of_its_queue_panel(self) -> None:
        html = (_TEMPLATES / "supervisor.html").read_text(encoding="utf-8")

        assert 'id="queue-list"' not in html
        assert "function renderQueue" not in html
        assert "/work" in html


# Columns come from the API --------------------------------------------------


def _item(number: int, state: str, **extra: object) -> dict:
    label_mode = str(extra.get("label_mode") or extra.get("mode", "autonomous"))
    return {
        "issue_number": str(number),
        "pr_number": extra.get("pr_number"),
        "title": f"Issue {number}",
        "url": f"https://example.test/{number}",
        "state": state,
        "issue_priority": "medium",
        "last_run": extra.get("last_run"),
        "suitability": {
            "mode": extra.get("mode", "autonomous"),
            "reasons": extra.get("reasons", []),
            "blocked_by": extra.get("blocked_by", []),
        },
        # The classification without dependencies: the same one unless an open dependency makes the mode `blocked`.
        "label_suitability": {"mode": label_mode, "reasons": extra.get("reasons", [])},
        "lane": label_mode if label_mode in LANE_LABELS else None,
        "lane_label": LANE_LABELS.get(label_mode),
        "pr_details": extra.get("pr_details"),
        "running_agent": extra.get("running_agent"),
        "created_at": extra.get("created_at", ""),
        "primary_action": extra.get("primary_action"),
        "secondary_actions": extra.get("secondary_actions", []),
    }


def _task(number: int, *, depends_on: list[int] | None = None, milestone: str = "") -> Task:
    body = "## Dependencies\n" + "".join(f"- #{dep}\n" for dep in depends_on) if depends_on else ""
    return Task(
        id=str(number),
        title=f"Issue {number}",
        state=TaskState.TRIAGED,
        labels=["agent:ready"],
        priority=Priority.MEDIUM,
        body=body,
        milestone=milestone,
        url=f"https://example.test/{number}",
    )


async def _build(
    items: list[dict],
    tasks: list[Task],
    *,
    agents: dict | None = None,
    queue: list[int] | None = None,
    project: Path = PROJECT,
) -> dict:
    graph = DependencyGraph(tasks)
    items_data = {"items": items, **(agents or {"agents_running": 1, "max_concurrent": 3})}
    with (
        patch.object(work_board_service, "load_ranking_graph", AsyncMock(return_value=graph)),
        patch.object(work_board_service, "get_work_items", AsyncMock(return_value=items_data)),
        patch.object(work_board_service, "board_exclusions", AsyncMock(return_value=(set(), set(), {}))),
        patch.object(work_board_service, "load_task_queue", AsyncMock(return_value=list(queue or []))),
        patch.object(work_board_service, "load_hidden_issues", AsyncMock(return_value=[])),
        patch.object(work_board_service, "_active_runs", AsyncMock(return_value={})),
        patch.object(work_board_service, "_done_today", AsyncMock(return_value=[])),
    ):
        return await work_board_service.build_board(project)


class TestSpecFacts:
    """A spec card says what Approve and start leads to: the issue's size, the open questions, the develop model."""

    @staticmethod
    def _spec_item(number: int) -> dict:
        return _item(number, WorkItemState.SPEC_REVIEW.value, last_run={"id": 31, "role": "researcher"})

    @staticmethod
    def _sized_task(number: int, complexity: str) -> Task:
        task = _task(number)
        task.body = f"## Research\n\n**Complexity**: {complexity}\n"
        return task

    @staticmethod
    def _spec(questions: list[tuple[str, str]]) -> dict:
        return {"open_questions": [{"id": i, "text": q, "answer": a} for i, (q, a) in enumerate(questions)]}

    async def _board(self, tasks: list[Task], spec: dict | None, **config: object) -> dict:
        cfg = ProjectConfig(agent={"model": "claude-sonnet-5-5"}, **config)
        with (
            patch.object(work_board_service, "load_config", MagicMock(return_value=cfg)),
            patch("sova.core.spec_utils.read_spec", MagicMock(return_value=spec)),
            patch("sova.dashboard.services.settings_service.runtime_honours_model", MagicMock(return_value=True)),
        ):
            return await _build([self._spec_item(7)], tasks)

    async def test_the_card_carries_the_size_the_questions_and_the_develop_model(self) -> None:
        spec = self._spec([("Which port?", ""), ("Keep the flag?", "Yes"), ("Rename it?", "")])
        board = await self._board([self._sized_task(7, "complex")], spec)

        (entry,) = board["needs"]
        assert entry["kind"] == "spec"
        assert entry["spec"]["complexity"] == "complex"
        assert (entry["spec"]["open_questions"], entry["spec"]["unanswered"]) == (3, 2)
        model = entry["spec"]["develop_model"]
        assert (model["runs_as"], model["source"]) == ("claude-opus-5-6", "size")
        assert "spec_facts" not in board["unavailable"]

    async def test_the_size_is_the_one_the_developer_run_will_read(self) -> None:
        """The same resolve_issue_tier() call AssessStep makes, so the card's model is the model the run gets."""
        from sova.core.issue_tier import resolve_issue_tier

        task = self._sized_task(7, "trivial")
        board = await self._board([task], self._spec([]))

        facts = board["needs"][0]["spec"]
        expected = resolve_issue_tier("7", title=task.title, body=task.body, labels=task.labels, project_dir=PROJECT)
        assert (facts["complexity"], facts["complexity_source"]) == (expected.tier.value, expected.source.value)
        assert facts["complexity_source"] == "research"
        assert facts["develop_model"]["runs_as"] == "claude-haiku-5-5"
        assert (facts["open_questions"], facts["unanswered"]) == (0, 0)

    async def test_the_spec_rating_outranks_research_and_names_its_source(self) -> None:
        """The card shows the tier the spec page shows: a spec's moderate wins over research's complex."""
        from sova.llm.complexity import ComplexityTier

        with patch("sova.core.issue_tier.spec_tier", MagicMock(return_value=ComplexityTier.MODERATE)):
            board = await self._board([self._sized_task(7, "complex")], self._spec([]))

        facts = board["needs"][0]["spec"]
        assert (facts["complexity"], facts["complexity_source"]) == ("moderate", "spec")
        assert facts["develop_model"]["runs_as"] == "claude-sonnet-5-5"

    async def test_a_step_setting_decides_the_model_whatever_the_size(self) -> None:
        board = await self._board(
            [self._sized_task(7, "trivial")], self._spec([]), llm={"routing": {"develop": "claude-opus-5-5"}}
        )

        model = board["needs"][0]["spec"]["develop_model"]
        assert (model["runs_as"], model["source"], model["why"]) == ("claude-opus-5-5", "route", "Set for this step")

    async def test_a_missing_spec_and_issue_are_unknown_never_zero(self) -> None:
        board = await self._board([], None)

        assert board["needs"][0]["spec"] == {
            "complexity": None,
            "complexity_source": None,
            "open_questions": None,
            "unanswered": None,
            "develop_model": None,
        }
        assert "spec_facts" not in board["unavailable"], "a fact that is not there is not a failure"

    async def test_a_readable_issue_keeps_its_size_and_model_without_a_spec(self) -> None:
        facts = (await self._board([self._sized_task(7, "complex")], None))["needs"][0]["spec"]

        assert facts["complexity"] == "complex"
        assert facts["develop_model"]["runs_as"] == "claude-opus-5-6"
        assert (facts["open_questions"], facts["unanswered"]) == (None, None)

    async def test_a_readable_spec_keeps_its_questions_without_the_issue(self) -> None:
        spec = self._spec([("Which port?", ""), ("Keep the flag?", "Yes")])
        facts = (await self._board([], spec))["needs"][0]["spec"]

        assert (facts["open_questions"], facts["unanswered"]) == (2, 1)
        assert (facts["complexity"], facts["develop_model"]) == (None, None)

    async def test_a_blank_or_missing_answer_is_unanswered(self) -> None:
        spec = {
            "open_questions": [
                {"id": 0, "text": "Which port?", "answer": " "},
                {"id": 1, "text": "Keep the flag?"},
                {"id": 2, "text": "Rename it?", "answer": None},
                {"id": 3, "text": "Ship it?", "answer": "Yes"},
            ]
        }
        facts = (await self._board([_task(7)], spec))["needs"][0]["spec"]

        assert (facts["open_questions"], facts["unanswered"]) == (4, 3)

    async def test_an_unreadable_spec_leaves_the_issue_facts_and_names_the_failure(self) -> None:
        with (
            patch.object(work_board_service, "load_config", MagicMock(return_value=ProjectConfig())),
            patch("sova.dashboard.services.settings_service.runtime_honours_model", MagicMock(return_value=True)),
            patch("sova.core.spec_utils.read_spec", MagicMock(side_effect=RuntimeError("boom"))),
        ):
            board = await _build([self._spec_item(7)], [self._sized_task(7, "complex")])

        (entry,) = board["needs"]
        assert entry["spec"]["complexity"] == "complex", "only the failed fact is lost"
        assert entry["spec"]["develop_model"] is not None
        assert (entry["spec"]["open_questions"], entry["spec"]["unanswered"]) == (None, None)
        assert entry["run_id"] == 31, "Approve and start still has its run"
        assert "spec_facts" in board["unavailable"]

    async def test_a_failed_size_leaves_the_question_counts(self) -> None:
        spec = self._spec([("Which port?", "")])
        with patch("sova.core.issue_tier.resolve_issue_tier", MagicMock(side_effect=RuntimeError("boom"))):
            board = await self._board([_task(7)], spec)

        facts = board["needs"][0]["spec"]
        assert (facts["complexity"], facts["develop_model"]) == (None, None)
        assert (facts["open_questions"], facts["unanswered"]) == (1, 1)
        assert "spec_facts" in board["unavailable"]

    async def test_one_failing_card_does_not_take_the_others_facts(self) -> None:
        def read_spec(number: str, _project_dir: object) -> dict:
            if number == "7":
                raise RuntimeError("boom")
            return self._spec([("Which port?", "")])

        cfg = ProjectConfig(agent={"model": "claude-sonnet-5-5"})
        with (
            patch.object(work_board_service, "load_config", MagicMock(return_value=cfg)),
            patch("sova.core.spec_utils.read_spec", MagicMock(side_effect=read_spec)),
            patch("sova.dashboard.services.settings_service.runtime_honours_model", MagicMock(return_value=True)),
        ):
            board = await _build([self._spec_item(7), self._spec_item(8)], [_task(7), _task(8)])

        facts = {entry["number"]: entry["spec"] for entry in board["needs"]}
        assert facts[7]["open_questions"] is None
        assert (facts[8]["open_questions"], facts[8]["unanswered"]) == (1, 1), "a later card keeps its facts"
        assert "spec_facts" in board["unavailable"]

    async def test_an_unloadable_config_leaves_only_the_develop_model_unknown_and_the_card_whole(self) -> None:
        with (
            patch.object(work_board_service, "load_config", MagicMock(side_effect=RuntimeError("boom"))),
            patch("sova.core.spec_utils.read_spec", MagicMock(return_value=self._spec([("Which port?", "")]))),
        ):
            board = await _build([self._spec_item(7)], [_task(7)])

        (entry,) = board["needs"]
        assert entry["spec"]["develop_model"] is None, "only the fact that needs the config is unknown"
        assert entry["spec"]["complexity"] is not None
        assert (entry["spec"]["open_questions"], entry["spec"]["unanswered"]) == (1, 1)
        assert entry["run_id"] == 31, "Approve and start still has its run"
        assert "spec_facts" in board["unavailable"]

    async def test_only_a_spec_card_gets_the_facts(self) -> None:
        failed = _item(8, TaskState.RESEARCHED.value, last_run={"id": 9, "role": "developer", "status": "failed"})
        with patch("sova.core.spec_utils.read_spec", MagicMock(side_effect=AssertionError("not read"))):
            board = await _build([failed], [_task(8)])

        assert all("spec" not in entry for entry in board["needs"])
        assert "spec_facts" not in board["unavailable"]


class TestColumns:
    async def test_columns_follow_the_stage_order_with_the_server_labels_and_colors(self) -> None:
        board = await _build([], [])

        assert [c["stage"] for c in board["columns"]] == [stage.value for stage in WorkStage]
        assert [c["stage"] for c in board["columns"]] == board["stages"]
        for column in board["columns"]:
            stage = WorkStage(column["stage"])
            assert column["label"] == stage_label(stage)
            assert column["color"] == stage_color(stage)
            assert column["entries"] in board, f"{column['entries']} names a payload key"

    async def test_the_payload_carries_the_whole_saved_queue_order(self) -> None:
        """A card's Move up and Move down read its place in the saved order, not in the Queued column."""
        board = await _build([], [_task(1), _task(2), _task(3)], queue=[3, 1, 2])

        assert board["queue_order"] == [3, 1, 2]

    async def test_an_empty_board_keeps_the_lanes_but_not_not_sorted_and_blocked_has_no_column(self) -> None:
        board = await _build([], [])
        placement = {c["stage"]: c["column"] for c in board["columns"]}

        assert placement["interactive"] == placement["human"] == "needs"
        assert placement["unsorted"] is None
        assert placement["blocked"] is None
        assert all(placement[s] == s for s in ("next", "queued", "running", "needs", "done"))

    async def test_in_review_and_interactive_are_open_sections_so_the_board_is_five_columns(self) -> None:
        """Five columns fit a desktop window; the page draws both sections under Needs you's cards, never collapsed."""
        board = await _build([_item(1, "backlog", mode="unclassified")], [_task(1)])
        by_stage = {c["stage"]: c for c in board["columns"]}

        assert by_stage["review"]["column"] == by_stage["interactive"]["column"] == "needs"
        assert by_stage["review"]["group"] == by_stage["interactive"]["group"] == "section"
        assert by_stage["human"]["group"] == by_stage["unsorted"]["group"] == "collapsed"
        assert [c["stage"] for c in board["columns"] if c["column"] == c["stage"]] == [
            "next",
            "queued",
            "running",
            "needs",
            "done",
        ]
        assert all(by_stage[s]["group"] is None for s in ("next", "queued", "running", "needs", "done", "blocked"))

    def test_no_page_module_maps_a_state_to_a_column(self) -> None:
        """The modules may name stages (the API's own values) but never a work-item or tracker state."""
        stages = {stage.value for stage in WorkStage}
        states = ({s.value for s in WorkItemState} | {s.value for s in TaskState}) - stages
        for name, source in _work_sources().items():
            for state in sorted(states):
                assert not re.search(rf"""['"]{re.escape(state)}['"]""", source), f"{name} names the state {state!r}"

    def test_the_board_draws_its_columns_from_the_payload(self) -> None:
        source = (_WORK_JS / "board.js").read_text(encoding="utf-8")

        assert "_board.columns" in source
        assert "col.label" in source
        assert "col.color" in source
        assert "_board[col.entries]" in source


class TestEntryFields:
    async def test_running_and_needs_cards_carry_the_run_their_buttons_act_on(self) -> None:
        items = [
            _item(1, "agent_running", running_agent={"run_id": 70, "role": "developer", "elapsed_seconds": 5}),
            _item(2, "triaged", last_run={"id": 80, "status": "failed", "role": "researcher"}),
        ]
        board = await _build(items, [_task(1), _task(2)])

        assert board["running"][0]["run_id"] == 70
        failed = board["needs"][0]
        assert (failed["kind"], failed["run_id"], failed["role"]) == ("failed_run", 80, "researcher")
        assert failed["last_run"]["run_id"] == 80

    async def test_a_card_with_an_open_pr_carries_what_its_pr_line_shows(self) -> None:
        """Size, files, threads, draft and a base that moved on: the old task list's PR details, kept on the card."""
        pr = {
            "number": 9,
            "url": "https://example.test/pull/9",
            "computed_state": "pr_review_exhausted",
            "ci_status": "passed",
            "mergeable": "MERGEABLE",
            "merge_state": "BEHIND",
            "is_draft": True,
            "thread_resolved": 6,
            "thread_total": 7,
            "additions": 900,
            "deletions": 300,
            "changed_files": 12,
            "author": "octocat",
            "assignees": ["dsova"],
        }
        items = [_item(1, "pr_review_exhausted", pr_number=9, pr_details=pr, created_at="2026-11-01T10:00:00Z")]
        board = await _build(items, [_task(1)])

        entry = board["needs"][0]
        assert entry["created_at"] == "2026-11-01T10:00:00Z"
        assert entry["pr"] == {
            "number": 9,
            "url": "https://example.test/pull/9",
            "state": "pr_review_exhausted",
            "state_label": "",
            "state_color": "",
            "ci_state": "passed",
            "mergeable": "MERGEABLE",
            "merge_state": "BEHIND",
            "is_draft": True,
            "threads_resolved": 6,
            "threads_total": 7,
            "additions": 900,
            "deletions": 300,
            "changed_files": 12,
            "author": "octocat",
            "assignees": ["dsova"],
        }

    async def test_an_entry_carries_its_work_items_runnable_actions_primary_first(self) -> None:
        """The drawer offers the work item's other actions (Address PR beside Integrate), as the server lists them."""
        integrate = {
            "id": "integrate",
            "label": "Integrate",
            "style": "success",
            "handler": "run_command",
            "handler_args": {"command": "integrate-pr", "issue": "1", "pr": 9},
            "merge_blockers": ["1 review thread unresolved"],
        }
        address = {
            "id": "address_pr",
            "label": "Address PR",
            "style": "neutral",
            "handler": "run_command",
            "handler_args": {"command": "address-pr", "issue": "1", "pr": 9},
        }
        unknown = {"id": "x", "label": "X", "style": "neutral", "handler": "open_modal", "handler_args": {}}
        items = [
            _item(1, "pr_review_exhausted", pr_number=9, primary_action=integrate, secondary_actions=[address, unknown])
        ]
        board = await _build(items, [_task(1)])

        assert board["needs"][0]["actions"] == [integrate, address]

    def test_the_drawer_lists_only_the_actions_its_card_buttons_do_not_offer(self) -> None:
        board = (_WORK_JS / "board.js").read_text(encoding="utf-8")
        drawer = (_WORK_JS / "drawer.js").read_text(encoding="utf-8")
        actions = (_WORK_JS / "actions.js").read_text(encoding="utf-8")

        assert "covers: covers" in board
        assert "covered.indexOf(actionSignature(a)) === -1" in drawer
        assert "'work-run-action'" in actions
        assert "merge_blockers" in actions  # an Integrate on a PR not fully ready asks first

    def test_cards_show_priority_as_its_icon_and_the_pr_size_as_a_letter(self) -> None:
        source = (_WORK_JS / "board.js").read_text(encoding="utf-8")

        assert "priorityIconUrl(entry.priority)" in source
        assert "diffSizeLabel(pr.additions, pr.deletions)" in source
        assert "formatRole(last.role)" in source

    async def test_every_card_says_what_it_waits_for_and_what_waits_for_it(self) -> None:
        tasks = [_task(1), _task(2, depends_on=[1]), _task(3, depends_on=[2])]
        items = [
            _item(1, "triaged"),
            _item(2, "triaged", mode="blocked"),
            _item(3, "triaged", mode="blocked"),
        ]
        board = await _build(items, tasks)
        entries = {e["number"]: e for col in board["columns"] for e in board[col["entries"]] if e["number"]}

        assert entries[1]["dependents"] == [2]
        assert entries[2]["depends_on"] == [1]
        assert entries[2]["dependents"] == [3]
        assert entries[3]["depends_on"] == [2]

    async def test_interactive_work_says_why_agents_skip_it(self) -> None:
        reasons = [{"source": "label", "value": "agent:interactive-recommended"}]
        board = await _build([_item(7, "triaged", mode="interactive", reasons=reasons)], [_task(7)])

        assert board["interactive"][0]["reason"] == "agent:interactive-recommended"

    async def test_the_board_names_its_milestones_and_agent_slots(self) -> None:
        board = await _build([], [_task(1, milestone="M1"), _task(2, milestone="M2"), _task(3)])

        assert board["milestones"] == ["M1", "M2"]
        assert board["agents"] == {"running": 1, "limit": 3}


# No polling: the board refreshes from the socket ------------------------------


class TestNoPolling:
    def test_no_work_module_starts_a_timer_of_its_own(self) -> None:
        for name, source in _work_sources().items():
            assert "setInterval(" not in source, name
            assert "visibilityAwarePoll(" not in source, name

    def test_the_board_subscribes_to_the_shared_socket(self) -> None:
        source = (_WORK_JS / "board.js").read_text(encoding="utf-8")

        assert "subscribeSovaSocket(" in source
        assert "'work_items_changed'" in source
        assert "new WebSocket(" not in source


# Node harness ------------------------------------------------------------------

_HARNESS = (
    r"""
import { pathToFileURL } from 'node:url';
import fs from 'node:fs';
import path from 'node:path';

const [, , staticDir, scenario] = process.argv;
const docListeners = [];
const proxy = () => new Proxy(function () {}, {
  get(t, p) {
    if (p === 'classList') return { add() {}, remove() {}, toggle() {}, contains: () => false };
    if (p === 'style' || p === 'dataset') return {};
    if (p === 'children' || p === 'childNodes') return [];
    if (p === 'value') return '';
    if (p === 'querySelectorAll') return () => [];
    if (p === 'addEventListener') return () => {};
    if (typeof p === 'symbol') return undefined;
    return () => proxy();
  },
  set() { return true; },
});
globalThis.window = globalThis;
globalThis.document = {
  hidden: false,
  getElementById: () => proxy(),
  querySelector: () => null, querySelectorAll: () => [], createElement: () => proxy(),
  addEventListener: (type, fn) => docListeners.push([type, fn]), removeEventListener() {},
  body: {
    addEventListener() {}, classList: { toggle() {}, add() {}, remove() {} }, attrs: {},
    setAttribute(k, v) { this.attrs[k] = String(v); }, removeAttribute(k) { delete this.attrs[k]; },
    getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; },
    style: { setProperty() {}, removeProperty() {} },
  },
  documentElement: { clientWidth: 1506 },
};
// A side panel element (components/side-panel.js): attributes, listeners and the box the drawer measures. `open` is
// whether the shared panel shows it (data-open).
function panelStub(extra) {
  const el = Object.assign({
    innerHTML: '', attrs: {}, offsetWidth: 416, querySelector: () => null, contains: () => false,
    setAttribute(k, v) { this.attrs[k] = String(v); }, removeAttribute(k) { delete this.attrs[k]; },
    hasAttribute(k) { return k in this.attrs; }, getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; },
    addEventListener() {},
  }, extra || {});
  Object.defineProperty(el, 'open', { get() { return 'data-open' in el.attrs; } });
  return el;
}
globalThis.localStorage = { getItem: () => null, setItem() {}, removeItem() {} };
globalThis.sessionStorage = globalThis.localStorage;
globalThis.addEventListener = () => {};

const appSrc = readCoreJs(fs, path, staticDir);
const names = [...appSrc.matchAll(/^(?:async )?function (\w+)|^(?:var|let|const) (\w+)/gm)].map(m => m[1] || m[2]);
for (const n of names) if (!(n in globalThis)) globalThis[n] = () => '';
function real(name, prefix = 'function ') {
  const start = appSrc.indexOf(prefix + name + '(');
  new Function(appSrc.slice(start, appSrc.indexOf('\n}\n', start) + 2) + '; globalThis.' + name + ' = ' + name + ';')();
}
real('escapeHtml');
real('getErrorDetail', 'async function ');
real('pageUrl');
real('githubAvatarUrl');
globalThis.apiUrl = (p) => '/api' + p;
globalThis.runActivityFacts = () => [];
globalThis.jsonCsrfHeaders = () => ({ 'Content-Type': 'application/json' });
globalThis.safeStorageGet = () => '';
globalThis.settingSaveCount = () => 0;

// fetch: each scenario answers by "METHOD /path"; every request is logged.
const requests = [];
let routes = {};
const response = (status, body) => ({
  ok: status >= 200 && status < 300, status,
  json: async () => body, clone() { return response(status, body); },
});
globalThis.fetch = async (url, opts) => {
  const key = ((opts && opts.method) || 'GET') + ' ' + url.split('?')[0];
  requests.push({ key, url, body: opts && opts.body ? JSON.parse(opts.body) : null });
  const answer = routes[key];
  if (!answer) return response(404, { detail: 'no route ' + key });
  return response(answer[0], answer[1]);
};
globalThis.fetchAPI = async (url, opts) => (await globalThis.fetch(url, opts)).json();
const tick = () => new Promise((resolve) => setTimeout(resolve, 0));
const out = {};
const work = (n) => import(pathToFileURL(path.join(staticDir, 'js', 'pages', 'work', n + '.js')).href);

if (scenario === 'start-no-slot') {
  const actions = await work('actions');
  routes = {
    'POST /api/agents/start': [409, {
      detail: { code: 'no_free_slot', message: 'Maximum concurrent agents reached (3)' },
    }],
    'POST /api/supervisor/queue': [201, { queue: [5, 42] }],
  };
  out.message = await actions.startOrQueue(42, 'developer');
  out.requests = requests.map(r => r.key);
  out.queued = requests.find(r => r.key === 'POST /api/supervisor/queue').body;

  routes['POST /api/agents/start'] = [200, { run_id: 9 }];
  requests.length = 0;
  out.startedMessage = await actions.startOrQueue(43, 'developer');
  out.startedRequests = requests.map(r => r.key);

  routes['POST /api/agents/start'] = [409, {
    detail: { code: 'suitability_blocked', message: 'Epic: not for an agent' },
  }];
  requests.length = 0;
  try { await actions.startOrQueue(44, 'developer'); out.otherError = null; } catch (e) { out.otherError = e.message; }
  out.otherRequests = requests.map(r => r.key);

  // A developer start refused for the issue's state is not a full pool: queueing it would reproduce #1418
  // through the supervisor, so it is reported (naming the agent the issue needs) and never queued.
  routes['POST /api/agents/start'] = [409, {
    detail: {
      code: 'state_not_ready', state: 'triaged', next_role: 'researcher',
      message: 'Issue #45 is triaged, not ready for development. '
        + 'It has no research or spec yet: run the researcher first.',
    },
  }];
  requests.length = 0;
  try {
    await actions.startOrQueue(45, 'developer');
    out.notReadyError = null;
  } catch (e) { out.notReadyError = e.message; }
  out.notReadyRequests = requests.map(r => r.key);

  // Another login's issue is never queued: the supervisor's drain is automatic work and would leave it alone.
  routes['POST /api/agents/start'] = [409, {
    detail: { code: 'no_free_slot', message: 'Maximum concurrent agents reached (3)' },
  }];
  requests.length = 0;
  try {
    await actions.startOrQueue(46, 'developer', 'bob');
    out.ownedError = null;
  } catch (e) { out.ownedError = e.message; }
  out.ownedRequests = requests.map(r => r.key);
} else if (scenario === 'start-notice') {
  // The real click dispatcher and the launch modal's direct start, with the server removing a label or not.
  const listeners = [];
  document.body.addEventListener = (type, fn) => listeners.push(fn);
  globalThis.sovaOutputStream = globalThis.sovaOutputRenderer = () => proxy();  // the log panel is not under test
  // The reload after a start schedules refresh timers, which must not keep Node alive.
  const realSetTimeout = globalThis.setTimeout;
  globalThis.setTimeout = (fn, ms, ...args) => {
    const timer = realSetTimeout(fn, ms, ...args);
    return ms ? timer.unref() : timer;
  };
  const shared = await import(pathToFileURL(path.join(staticDir, 'js', 'components', 'actions.js')).href);
  const modal = await import(pathToFileURL(path.join(staticDir, 'js', 'pages', 'agents', 'launch-modal.js')).href);
  const actions = await work('actions');
  shared.init();
  actions.init();
  const toasts = [];
  globalThis.showToast = (message, type) => toasts.push([message, type]);
  globalThis.blockedByConnectivity = () => false;
  let result = null;
  globalThis.runTrackedAction = async (key, label, fn) => { result = await fn(); return result; };
  const click = (name, args) => {
    const attrs = { 'data-action': name, 'data-args': JSON.stringify(args) };
    const el = { getAttribute: (k) => attrs[k] };
    listeners.forEach((fn) => fn({ target: { closest: () => el } }));
  };
  const settle = async () => { for (let i = 0; i < 20; i++) await tick(); };
  for (const [name, extra] of [['removed', { notice: 'Removed human-only from #42' }], ['plain', {}]]) {
    routes = {
      'POST /api/agents/start': [200, { run_id: 9, status: 'started', role: 'reviewer', ...extra }],
      'POST /api/agents/command': [200, { run_id: 9, status: 'started', ...extra }],
      'GET /api/agents/issue/42/complexity': [200, { confirm_model: 'never' }],
      'GET /api/agents/active': [200, { agents: [], completed: [], max_concurrent: 3, slots_available: 3 }],
    };
    out[name] = { start: await actions.startOrQueue(42, 'reviewer') };
    click('work-review', [42, 7]);
    await settle();
    out[name].review = result;
    click('work-address', [42, 7]);
    await settle();
    out[name].address = result;
    toasts.length = 0;
    modal.showLaunchModal('42', 'reviewer', false, 7);
    await settle();
    out[name].modal = toasts.slice();
  }
} else if (scenario === 'card-start') {
  document.getElementById = () => null;  // no icon template: buttons render their labels alone
  const board = await work('board');
  const start = (role, label) => ({ id: label.toLowerCase(), label, style: 'primary', handler: 'start_agent',
    handler_args: { role, issue: '1418' } });
  const research = start('researcher', 'Research');
  const develop = start('developer', 'Develop');
  out.nextTriaged = board.cardParts({ number: 1418, rank: 1, start: research }, 'next');
  out.nextNoStart = board.cardParts({ number: 7, rank: 2, start: null }, 'next');
  out.queuedResearched = board.cardParts({ number: 1418, start: develop }, 'queued');
  const failed = (next, retry) => ({ number: 1418, kind: 'failed_run', role: 'developer', run_id: 5, start: next,
    retry_allowed: retry });
  out.failedRefused = board.cardParts(failed(research, false), 'needs');
  out.failedSame = board.cardParts(failed(develop, true), 'needs');
  out.failedWithheld = board.cardParts(failed(null, false), 'needs');
  out.failedWithheldAccepted = board.cardParts(failed(null, true), 'needs');
  const stale = { number: 1029, kind: 'stale_label', reason: 'PR no longer open, issue still labeled in review' };
  out.longReason = board.cardParts(stale, 'needs').body;
  out.rebaseRunning = board.cardParts({ number: 1066, role: 'supervisor:rebase', run_id: 7 }, 'running').buttons;
  // The PR state keys come from the server's ComputedPRState (STATE_CONFLICTED, STATE_DRAFT), never a literal here.
  const flagged = { mergeable: 'CONFLICTING', is_draft: true, merge_state: 'BEHIND' };
  flagged.state = process.env.STATE_CONFLICTED;
  out.flagsAll = board.prFlags(flagged);
  out.flagsBesideStateTag = board.prFlags(flagged, { stateShown: true, end: true });
  out.flagsBesideOtherState = board.prFlags(Object.assign({}, flagged, { state: 'ci_failed' }), { stateShown: true });
  const draftState = Object.assign({}, flagged, { state: process.env.STATE_DRAFT });
  out.flagsBesideDraftState = board.prFlags(draftState, { stateShown: true });
  const pr = { number: 7, url: 'https://github.com/o/r/pull/7', state_label: 'Draft', state_color: 'gray' };
  out.prPill = board.prPill(pr);
  const retry = { id: 'rebase', label: 'Retry rebase', style: 'warning', handler: 'trigger_rebase',
    handler_args: { issue: '1066' } };
  real('actionKey');
  const failedState = { status: 'failed', message: 'Rebase failed', fix: retry };
  globalThis.actionStateFor = (key) => (key === 'issue:1066' ? failedState : null);
  out.failedWithFix = board.cardParts({ number: 1066 }, 'review').buttons;
  out.otherCard = board.cardParts({ number: 7, rank: 2, start: null }, 'next').buttons;
  globalThis.actionStateFor = () => '';
  // The copy action shares the card's action key, so a copy during a pending start would overwrite its status.
  const session = { number: 7, kind: 'failed_run', retry_allowed: true,
    decisions: [{ file: '7-q.md', question: 'Q?', checked: 'today', copy: 'Read 7-q.md' }] };
  out.copyIdle = board.cardParts(session, 'needs').buttons;
  globalThis.actionIsRunning = () => true;
  out.copyPending = board.cardParts(session, 'needs').buttons;
  globalThis.actionIsRunning = () => false;
  // A page link takes the hub prefix from pageUrl() (core/api.js) at render time, so a slug set after load counts.
  out.specLinkSingle = board.cardParts({ number: 1620, kind: 'spec' }, 'needs').buttons;
  window.SOVA_PROJECT_SLUG = 'proj-1';
  out.specLinkHub = board.cardParts({ number: 1620, kind: 'spec' }, 'needs').buttons;
  window.SOVA_PROJECT_SLUG = '';
} else if (scenario === 'card-facts-registry') {
  // The real registry reader and token classes (core/colors.js) over the server's own registry (display_payload()).
  document.getElementById = () => null;
  globalThis.advanceRunStatus = (run) => run;
  globalThis.liveElapsed = (s) => 'live:' + s;
  globalThis.runActivityFacts = () => [];
  window.SOVA_DISPLAY = JSON.parse(process.env.SOVA_DISPLAY_JSON);
  new Function(fs.readFileSync(path.join(staticDir, 'js', 'core', 'colors.js'), 'utf8') +
    '; globalThis.displayRow = displayRow; globalThis.displayEntry = displayEntry;' +
    ' globalThis.tokenClasses = tokenClasses;')();
  const board = await work('board');
  out.spec = board.cardParts({ number: 9, kind: 'spec', run_id: 4, reason: 'Spec awaiting approval',
    spec: { complexity: 'complex', open_questions: 0, unanswered: 0, develop_model: null } }, 'needs').body;
} else if (scenario === 'card-facts') {
  // A card's facts: a spec card's size, open questions and develop model, and a running card's timers, each a label
  // and a value in a fixed place; a chip never wider than its card.
  document.getElementById = () => null;
  globalThis.liveElapsed = (s) => 'live:' + s;
  // A registry lookup and its token's classes (core/colors.js), each marked so the card shows which it used.
  // An unregistered value is gray, so the registry never hands back a colour built from the value.
  globalThis.displayEntry = (table, value) => ({
    label: table + ':' + value, color: /^[a-z]+$/.test(value) ? 'token-' + value : 'gray' });
  // Every key the real tokenClasses() returns, so a card reading a renamed key fails rather than printing undefined.
  globalThis.tokenClasses = (token) => ({ bg: 'bg-' + token, text: 'text-' + token, dot: 'dot-' + token,
    border: 'border-' + token, ring: 'ring-' + token, badge: 'badge-' + token, hex: '#' + token });
  globalThis.runActivityFacts = (run) => (run
    ? [['In step', 'live:' + run.step], ['Since output', 'live:' + run.quiet]] : []);
  globalThis.advanceRunStatus = (run) => run;
  const board = await work('board');
  const specEntry = (facts) => ({ number: 9, kind: 'spec', run_id: 4, reason: 'Spec awaiting approval', spec: facts });
  const spec = (facts) => board.cardParts(specEntry(facts), 'needs').body;
  out.specFull = spec({ complexity: 'complex', open_questions: 3, unanswered: 2,
    develop_model: {
      model: 'opus', runs_as: 'claude-opus-x', source: 'size', why: 'Picked by issue size (complex)' } });
  out.specAnswered = spec({ complexity: 'simple', open_questions: 2, unanswered: 0, develop_model: null });
  out.specNoQuestions = spec({ complexity: null, open_questions: 0, unanswered: 0,
    develop_model: { model: null, runs_as: null, source: 'provider_default', why: '' } });
  out.specUnread = spec({ complexity: null, open_questions: null, unanswered: null, develop_model: null });
  out.specUnknownUnanswered = spec({ complexity: 'simple', open_questions: 3, unanswered: null, develop_model: null });
  out.specPartial = spec({ complexity: 'complex', open_questions: null, unanswered: null,
    develop_model: { model: 'opus', runs_as: 'claude-opus-x', source: 'size', why: 'Picked by size (complex)' } });
  out.specMissing = spec(null);
  out.specHostile = spec({ complexity: '<img src=x>', open_questions: 1, unanswered: 1,
    develop_model: { model: '<b>m</b>', runs_as: '', source: 'role', why: '<i>why</i>' } });
  const failedRun = { number: 9, kind: 'failed_run', run_id: 4, spec: { complexity: 'simple' } };
  out.failedRunHasNoFacts = board.cardParts(failedRun, 'needs').body;
  const runningEntry = { number: 8, run_id: 77, role: 'developer', elapsed_seconds: 65, cost_usd: '1.5' };
  out.running = board.cardParts(runningEntry, 'running').body;
  out.runningBare = board.cardParts({ number: 8, run_id: null }, 'running').body;
  const longEntry = {
    number: 7, rank: 1, milestone: 'A very long milestone name', state_label: 'A long state', state_color: 'gray' };
  out.longChip = board.cardParts(longEntry, 'next').body;
} else if (scenario === 'board-sections') {
  // In review and Interactive are sections of the Needs you column at 768 px and wider, and stages of their own on a
  // phone.
  let phone = false;
  // Each query's change listener is kept, so the test crosses 768 px the way a browser does: by firing it.
  const listeners = {};
  globalThis.matchMedia = (q) => ({
    matches: q.includes('max-width') ? phone : false,
    addEventListener(type, fn) { (listeners[q] = listeners[q] || []).push([type, fn]); },
  });
  const crossWidth = () => Object.keys(listeners).filter((q) => q.includes('max-width'))
    .forEach((q) => listeners[q].forEach(([type, fn]) => { if (type === 'change') fn(); }));
  const host = {
    innerHTML: '', scrollLeft: 0, style: { height: '' }, contains: () => false, addEventListener() {},
    querySelectorAll: () => [], scrollTo() {},
  };
  const chips = {
    kids: [], replaceChildren(...kids) { this.kids = kids; }, querySelectorAll: () => chips.kids,
    contains: () => false, scrollTo() {},
  };
  document.createElement = () => ({
    attrs: {}, children: [], className: '', textContent: '',
    setAttribute(k, v) { this.attrs[k] = String(v); },
    getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; },
    appendChild(c) { this.children.push(c); return c; },
  });
  const els = {
    'work-board': host, 'work-stage-chips': chips,
    'work-board-error': { textContent: '', classList: { toggle() {} } },
  };
  document.getElementById = (id) => els[id] || null;
  real('actionKey');
  routes = {
    'GET /api/work/board': [200, {
      columns: [
        { stage: 'running', column: 'running', group: null, label: 'Running', color: 'yellow', entries: 'running' },
        { stage: 'review', column: 'needs', group: 'section', label: 'In review', color: 'purple', entries: 'review',
          description: 'Open PRs' },
        { stage: 'needs', column: 'needs', group: null, label: 'Needs you', color: 'peach', entries: 'needs' },
        { stage: 'interactive', column: 'needs', group: 'section', label: 'Interactive', color: 'teal',
          entries: 'interactive' },
        { stage: 'human', column: 'needs', group: 'collapsed', label: 'Human only', color: 'gray', entries: 'human' },
        { stage: 'unsorted', column: null, group: null, label: 'Not sorted', color: 'gray', entries: 'unsorted' },
        { stage: 'blocked', column: null, group: null, label: 'Blocked', color: 'gray', entries: 'blocked' },
      ],
      running: [], other_runs: [], review: [{ number: 11, title: 'Eleven', pr_number: 3 }],
      needs: [{ number: 12, title: 'Twelve', kind: 'spec' }], human: [{ number: 13, title: 'Thirteen' }],
      interactive: [{ number: 15, title: 'Fifteen' }], unsorted: [],
      blocked: [{ number: 14, title: 'Fourteen' }], agents: { running: 0, limit: 2 },
    }],
    'GET /api/work/actions': [200, { actions: [] }],
  };
  const board = await work('board');
  board.init();
  await board.loadBoard();
  const stagesOf = (html) => [...html.matchAll(/data-stage-col="([^"]+)"/g)].map((m) => m[1]);
  const chipStages = () => chips.kids.map((c) => JSON.parse(c.getAttribute('data-args'))[0]);
  out.desktopColumns = stagesOf(host.innerHTML);
  out.desktopChips = chipStages();
  out.desktopBoard = host.innerHTML;
  phone = true;
  crossWidth();
  out.phoneColumns = stagesOf(host.innerHTML);
  out.phoneChips = chipStages();
  out.phoneBoard = host.innerHTML;
  phone = false;
  crossWidth();
  out.backToDesktopColumns = stagesOf(host.innerHTML);
  out.backToDesktopBoard = host.innerHTML;
} else if (scenario === 'pr-card') {
  const els = {
    'work-board': { innerHTML: '', scrollLeft: 0, contains: () => false, querySelectorAll: () => [] },
    'work-drawer': panelStub(),
    'work-board-error': { textContent: '', classList: { toggle() {} } },
  };
  document.getElementById = (id) => els[id] || null;
  const command = (name) => ({
    id: name, label: name, style: 'neutral', handler: 'run_command', handler_args: { command: name, pr: 1495 },
  });
  const prEntry = {
    number: null, pr_number: 1495, title: 'A PR with no issue',
    state: 'pr_sova_changes', state_label: 'Changes Requested',
    pr: {
      number: 1495, url: 'https://github.com/o/r/pull/1495', ci_state: 'passed', threads_total: 8, threads_resolved: 2,
    },
    actions: [command('review-pr'), command('address-pr')],
  };
  routes = { 'GET /api/work/board': [200, {
    columns: [{ stage: 'review', label: 'In review', color: 'purple', entries: 'review', column: 'review' }],
    review: [prEntry], chains: [], hidden: [],
  }] };
  const selection = await work('selection');
  const board = await work('board');
  const drawer = await work('drawer');
  drawer.init();
  await board.loadBoard();
  out.boardHtml = els['work-board'].innerHTML;
  out.key = selection.selectionKey(prEntry);
  selection.select(out.key);
  out.selected = selection.getSelected();
  out.drawerOpen = els['work-drawer'].open;
  out.drawerHtml = els['work-drawer'].innerHTML;
  out.selectedAgain = selection.isSelected('pr:1495');
  const parts = board.cardParts(prEntry, 'review');
  out.reviewButtons = parts.buttons;
  out.reviewCovers = parts.covers;
  const issueCard = (pr) => ({ number: 7, pr_number: 70, pr: Object.assign({ number: 70 }, pr), actions: [] });
  out.fallbackButtons = board.cardParts(issueCard({ threads_total: 3, threads_resolved: 1 }), 'review').buttons;
  const resolved = board.cardParts(issueCard({ threads_total: 3, threads_resolved: 3 }), 'review');
  out.resolvedButtons = resolved.buttons;
  out.resolvedCovers = resolved.covers;
  out.noThreadsButtons = board.cardParts(issueCard({ threads_total: 0, threads_resolved: 0 }), 'review').buttons;
  // A PR title is the tracker's text: the PR-only drawer header must escape it.
  const hostile = Object.assign({}, prEntry, { pr_number: 1496, title: '<img src=x onerror=alert(1)>',
    pr: Object.assign({}, prEntry.pr, { number: 1496, url: 'https://github.com/o/r/pull/1496' }) });
  routes['GET /api/work/board'][1].review = [hostile];
  await board.loadBoard();
  selection.select('pr:1496');
  out.hostilePrDrawer = els['work-drawer'].innerHTML;
} else if (scenario === 'linked-card') {
  // The feed's `?card=N` link: the board compares the wanted key with each card's real `data-args`, so this renders
  // real cards (an issue and a PR with no issue) and loads one board per link (the link is applied once per load).
  const els = {
    'work-board': { innerHTML: '', scrollLeft: 0, contains: () => false, querySelectorAll: () => [] },
    'work-board-error': { textContent: '', classList: { toggle() {} } },
  };
  document.getElementById = (id) => els[id] || null;
  const scrolled = [];
  document.querySelectorAll = () => [...els['work-board'].innerHTML.matchAll(
    /data-action="work-select" data-args="([^"]*)"/g)].map((m) => ({
    getAttribute: (k) => (k === 'data-args' ? m[1].replace(/&quot;/g, '"').replace(/&amp;/g, '&') : null),
    scrollIntoView() { scrolled.push(m[1]); },
  }));
  const toasts = [];
  globalThis.showToast = (message) => { toasts.push(message); };
  const missing = [];
  document.dispatchEvent = (event) => {
    if (event.type === 'sova:linked-card-missing') missing.push(event.detail.number);
  };
  const replaced = [];
  globalThis.history = { replaceState: (...args) => { replaced.push(args[2]); } };
  routes = { 'GET /api/work/board': [200, {
    columns: [{ stage: 'review', label: 'In review', color: 'purple', entries: 'review', column: 'review' }],
    review: [
      { number: 7, title: 'An issue', state: 'pr_awaiting_review', state_label: 'In review', actions: [],
        pr: { number: 70, url: 'https://github.com/o/r/pull/70', ci_state: 'passed' } },
      { number: null, pr_number: 44, title: 'A PR with no issue', state: 'pr_awaiting_review',
        state_label: 'In review', actions: [],
        pr: { number: 44, url: 'https://github.com/o/r/pull/44', ci_state: 'passed' } },
    ],
    chains: [], hidden: [],
  }] };
  const selection = await work('selection');
  out.cases = {};
  let version = 0;
  for (const wanted of ['7', 'pr:44', '99', 'pr:99', 'abc']) {
    globalThis.location = { pathname: '/work', search: '?card=' + wanted + '&number=3', hash: '' };
    selection.select(null);
    toasts.length = 0;
    replaced.length = 0;
    scrolled.length = 0;
    missing.length = 0;
    const boardUrl = pathToFileURL(path.join(staticDir, 'js', 'pages', 'work', 'board.js')).href;
    const board = await import(boardUrl + '?v=' + (++version));
    await board.loadBoard();
    out.cases[wanted] = {
      selected: selection.getSelected(), toasts: toasts.length, replaced: replaced.slice(), scrolled: scrolled.length,
      missing: missing.slice(),
    };
  }
} else if (scenario === 'owner-filter') {
  const els = {
    'work-board': { innerHTML: '', scrollLeft: 0, contains: () => false, querySelectorAll: () => [] },
    'work-board-error': { textContent: '', classList: { toggle() {} } },
  };
  document.getElementById = (id) => els[id] || null;
  const entries = [
    { number: 42, jira_key: 'ARVAC-42', title: 'Assigned Jira issue', assignees: ['Damian Sova'],
      pr: { number: 100, author: 'teammate' } },
    { number: 43, title: 'My PR', assignees: [], pr: { number: 101, author: 'dsova' } },
    { number: 44, title: 'Unrelated', assignees: ['teammate'], pr: { number: 102, author: 'teammate' } },
  ];
  routes = { 'GET /api/work/board': [200, {
    columns: [{ stage: 'review', column: 'review', label: 'In review', color: 'purple', entries: 'review' }],
    review: entries, github_user: 'dsova', jira_display_name: 'Damian Sova',
  }] };
  const board = await work('board');
  await board.loadBoard();
  out.allHtml = els['work-board'].innerHTML;
  board.setOwnerFilter('mine');
  await board.loadBoard();
  out.mineHtml = els['work-board'].innerHTML;
  out.mineRequest = requests.filter(r => r.key === 'GET /api/work/board').at(-1).url;
} else if (scenario === 'owner-filter-race') {
  const els = {
    'work-board': { innerHTML: '', scrollLeft: 0, contains: () => false, querySelectorAll: () => [] },
    'work-board-error': { textContent: '', classList: { toggle() {} } },
  };
  document.getElementById = (id) => els[id] || null;
  // A failed load arms a 15 s retry: unreferenced here, so a pending one never keeps Node alive.
  const realSetTimeout = globalThis.setTimeout;
  globalThis.setTimeout = (fn, ms, ...rest) => {
    const handle = realSetTimeout(fn, ms, ...rest);
    if (ms === 15000 && handle && handle.unref) handle.unref();
    return handle;
  };
  let releaseAll;
  let calls = 0;
  globalThis.fetch = async (url) => {
    calls++;
    if (calls === 1) return new Promise((resolve) => { releaseAll = () => resolve(response(200, {
      columns: [{ stage: 'review', column: 'review', label: 'In review', color: 'purple', entries: 'review' }],
      review: [{ number: 1, title: 'All only', mine: false }], github_user: 'dsova',
    })); });
    if (url.includes('owner=mine')) return response(200, {
      columns: [{ stage: 'review', column: 'review', label: 'In review', color: 'purple', entries: 'review' }],
      review: [{ number: 2, title: 'Mine only', mine: true }], github_user: 'dsova',
    });
    return response(500, { detail: 'offline' });
  };
  const board = await work('board');
  const first = board.loadBoard();
  await tick();
  board.setOwnerFilter('mine');
  releaseAll();
  await first;
  out.mineHtml = els['work-board'].innerHTML;
  board.setOwnerFilter('all');
  out.loadingHtml = els['work-board'].innerHTML;
  await board.loadBoard();
  out.afterFailure = els['work-board'].innerHTML;
  out.error = els['work-board-error'].textContent;
} else if (scenario === 'triage-all') {
  // Triage all: the count from GET /queue/untriaged, disabled before a good read, at zero and while a batch runs;
  // a confirm, then one triage batch whose progress the global batch bar shows.
  const btn = { disabled: false, listeners: {}, addEventListener(t, fn) { this.listeners[t] = fn; } };
  const count = { textContent: '' };
  document.getElementById = (id) => (id === 'triage-all-btn' ? btn : id === 'triage-all-count' ? count : proxy());
  globalThis.setText = (id, text) => { if (id === 'triage-all-count') count.textContent = text; };
  let running = false;
  globalThis.globalBatchRunning = () => running;
  const started = [];
  globalThis.startGlobalBatch = (...args) => started.push(args);
  let answer = false;
  const confirms = [];
  let confirmGate = null;  // when set, the confirm resolves only once the scenario calls it
  globalThis.sovaConfirm = (message, opts) => {
    confirms.push({ message, opts });
    if (!confirmGate) return Promise.resolve(answer);
    return new Promise((resolve) => { const gate = confirmGate; confirmGate = null; gate.resolve = resolve; });
  };
  globalThis.fetchAPI = async (url) => {
    const res = await globalThis.fetch(url);
    if (!res.ok) throw new Error('API error: ' + res.status);
    return res.json();
  };
  const toasts = [];
  globalThis.showToast = (message, type) => toasts.push([message, type]);
  let socket = null;
  globalThis.subscribeSovaSocket = (handlers) => { socket = handlers; return { unsubscribe() {} }; };
  const batchChange = () => docListeners.filter(([t]) => t === 'sova:batch-change').map(([, fn]) => fn);
  const header = await work('header');
  header.init();
  out.beforeRead = [count.textContent, btn.disabled];
  routes = { 'GET /api/queue/untriaged': [500, {}] };
  socket.onOpen();
  await tick(); await tick();
  out.failedRead = [count.textContent, btn.disabled];
  const issues = Array.from({ length: 10 }, (_, i) => ({ issue: String(100 + i), title: 'Issue ' + i }));
  // Entries with no issue number are not counted, listed or sent.
  const malformed = [null, { title: 'No number' }, { issue: null, title: 'Null' }, { issue: '', title: 'Empty' }];
  routes = { 'GET /api/queue/untriaged': [200, { untriaged: issues.concat(malformed) }] };
  socket.onMessage({ type: 'agent_finished' });
  await tick(); await tick();
  out.goodRead = [count.textContent, btn.disabled];
  routes = { 'GET /api/queue/untriaged': [500, {}] };
  socket.onFallbackPoll();
  await tick(); await tick();
  out.laterFailureKeeps = [count.textContent, btn.disabled];
  // The server answered but could not read the tracker (`untriaged` null): no count, so the last good one stays.
  routes = { 'GET /api/queue/untriaged': [200, { untriaged: null }] };
  socket.onFallbackPoll();
  await tick(); await tick();
  out.unknownKeeps = [count.textContent, btn.disabled];
  // Cancelled confirm: no request.
  routes['POST /api/queue/batch'] = [200, { batch_id: 'b1', status: 'started', count: 10 }];
  requests.length = 0;
  await btn.listeners.click();
  out.confirm = confirms[0];
  out.cancelledRequests = requests.map((r) => r.key);
  // Confirmed: one triage batch of every untriaged issue, followed in the global bar.
  answer = true;
  await btn.listeners.click();
  out.batchRequest = requests.filter((r) => r.key === 'POST /api/queue/batch').map((r) => r.body);
  out.started = started.slice();
  // A running batch disables it; its end re-reads the count.
  running = true;
  batchChange().forEach((fn) => fn({ detail: { running: true } }));
  out.whileRunning = btn.disabled;
  running = false;
  routes['GET /api/queue/untriaged'] = [200, { untriaged: [] }];
  requests.length = 0;
  batchChange().forEach((fn) => fn({ detail: { running: false } }));
  await tick(); await tick();
  out.afterBatch = [count.textContent, btn.disabled, requests.map((r) => r.key)];
  // A second click while the confirm is open, or while the batch request is in flight, starts nothing more.
  routes['GET /api/queue/untriaged'] = [200, { untriaged: issues.slice(0, 3) }];
  socket.onOpen();
  await tick(); await tick();
  const gate = {};
  confirmGate = gate;
  confirms.length = 0;
  requests.length = 0;
  started.length = 0;
  const realFetch = globalThis.fetch;
  let releasePost = null;
  globalThis.fetch = (url, opts) => {
    const reply = realFetch(url, opts);
    if (!(opts && opts.method === 'POST')) return reply;
    return new Promise((resolve) => { releasePost = () => resolve(reply); });
  };
  const firstClick = btn.listeners.click();
  const secondClick = btn.listeners.click();
  out.disabledDuringConfirm = btn.disabled;
  gate.resolve(true);
  await tick();
  out.disabledDuringPost = [btn.disabled, typeof releasePost];
  const thirdClick = btn.listeners.click();
  releasePost();
  globalThis.fetch = realFetch;
  await Promise.all([firstClick, secondClick, thirdClick]);
  out.doubleClick = {
    confirms: confirms.length,
    posts: requests.filter((r) => r.key === 'POST /api/queue/batch').length,
    started: started.length,
  };
  // A batch that started, or a backlog that changed, while the confirm was open: re-checked after it.
  const staleGate = {};
  confirmGate = staleGate;
  requests.length = 0;
  started.length = 0;
  const staleClick = btn.listeners.click();
  running = true;
  staleGate.resolve(true);
  await staleClick;
  out.batchStartedDuringConfirm = [requests.filter((r) => r.key === 'POST /api/queue/batch').length,
    toasts.splice(0)];
  running = false;
  const shrinkGate = {};
  confirmGate = shrinkGate;
  const shrinkClick = btn.listeners.click();
  routes['GET /api/queue/untriaged'] = [200, { untriaged: [issues[1], issues[2], issues[5]] }];
  socket.onFallbackPoll();
  await tick(); await tick();
  shrinkGate.resolve(true);
  await shrinkClick;
  out.shrunkRequest = requests.filter((r) => r.key === 'POST /api/queue/batch').map((r) => r.body.issues);
  // Every confirmed issue left the backlog while the confirm was open: nothing is sent, and the user is told.
  const goneGate = {};
  confirmGate = goneGate;
  requests.length = 0;
  const goneClick = btn.listeners.click();
  routes['GET /api/queue/untriaged'] = [200, { untriaged: [issues[7]] }];
  socket.onFallbackPoll();
  await tick(); await tick();
  goneGate.resolve(true);
  await goneClick;
  out.backlogGoneDuringConfirm = [requests.filter((r) => r.key === 'POST /api/queue/batch').length, toasts.splice(0)];
  // A refused start shows the server's reason and leaves the button usable.
  routes['GET /api/queue/untriaged'] = [200, { untriaged: [issues[0]] }];
  socket.onOpen();
  await tick(); await tick();
  started.length = 0;
  routes['POST /api/queue/batch'] = [409, { detail: 'A batch is already running' }];
  toasts.length = 0;
  await btn.listeners.click();
  out.refused = [toasts, btn.disabled, started.length];
} else if (scenario === 'drawer-redraw') {
  // The drawer's priority picker is "busy" while its menu is open or its save runs: a board refresh must not
  // replace it then, and the redraw lands once the picker is idle again.
  let busy = false;
  let writes = 0;
  let html = '';
  const drawerEl = panelStub({ querySelector: () => (busy ? {} : null) });
  Object.defineProperty(drawerEl, 'innerHTML', { get: () => html, set(v) { html = v; writes += 1; } });
  const els = {
    'work-board': { innerHTML: '', scrollLeft: 0, contains: () => false, querySelectorAll: () => [] },
    'work-drawer': drawerEl,
    'work-board-error': { textContent: '', classList: { toggle() {} } },
  };
  document.getElementById = (id) => els[id] || null;
  const entry = (title) => ({ number: 7, title, state: 'triaged', priority: 'high', actions: [] });
  const serve = (title) => {
    routes = { 'GET /api/work/board': [200, {
      columns: [{ stage: 'next', label: 'Next', color: 'gray', entries: 'up_next', column: 'next' }],
      up_next: [entry(title)], chains: [], hidden: [],
    }] };
  };
  const selection = await work('selection');
  const board = await work('board');
  const drawer = await work('drawer');
  drawer.init();
  serve('First title');
  await board.loadBoard();
  selection.select(7);
  out.drawnFirst = html.includes('First title');
  const before = writes;
  busy = true;
  serve('Second title');
  await board.loadBoard();
  out.heldWrites = writes - before;
  out.heldHtmlKept = html.includes('First title');
  busy = false;
  serve('Third title');
  await board.loadBoard();
  out.idleRedrawn = html.includes('Third title');
} else if (scenario === 'drawer-modes') {
  // Each issue's drawer over a board payload the real service built.
  let html = '';
  const drawerEl = panelStub();
  Object.defineProperty(drawerEl, 'innerHTML', { get: () => html, set(v) { html = v; } });
  const els = {
    'work-board': { innerHTML: '', scrollLeft: 0, contains: () => false, querySelectorAll: () => [] },
    'work-drawer': drawerEl,
    'work-board-error': { textContent: '', classList: { toggle() {} } },
  };
  document.getElementById = (id) => els[id] || null;
  routes = { 'GET /api/work/board': [200, JSON.parse(process.env.BOARD_JSON)] };
  const selection = await work('selection');
  const board = await work('board');
  const drawer = await work('drawer');
  drawer.init();
  await board.loadBoard();
  out.board = els['work-board'].innerHTML;
  for (const number of JSON.parse(process.env.NUMBERS)) {
    selection.select(number);
    out[number] = html;
  }
} else if (scenario === 'decision-cards') {
  // The buttons of an interactive card in every stage a person or an agent can be in, with and without a PR, the card
  // of a run no other card shows, and a click on a rendered copy button.
  const listeners = [];
  document.body.addEventListener = (type, fn) => listeners.push(fn);
  const host = {
    innerHTML: '', scrollLeft: 0, contains: () => false, querySelectorAll: () => [], addEventListener() {},
  };
  const els = { 'work-board': host, 'work-board-error': { textContent: '', classList: { toggle() {} } } };
  document.getElementById = (id) => els[id] || null;
  real('actionKey');
  const shared = await import(pathToFileURL(path.join(staticDir, 'js', 'components', 'actions.js')).href);
  const board = await work('board');
  const actions = await work('actions');
  shared.init();
  actions.init();
  const fix = { id: 'rebase', label: 'Retry rebase', style: 'warning', handler: 'trigger_rebase', handler_args: {} };
  globalThis.actionStateFor = () => ({ status: 'failed', message: 'Rebase failed', fix });
  const line = 'Read .claude/agent-control/decisions/7-q.md and start from there.';
  const decisions = [{ file: '7-q.md', question: 'Q?', checked: 'today', copy: line }];
  const pr = { number: 70, mergeable: 'CONFLICTING', threads_total: 2, threads_resolved: 0 };
  const cards = [
    ['review', {}],
    ['review', { pr_number: 70, pr }],
    ['needs', { kind: 'merge', pr_number: 70, pr }],
    ['needs', { kind: 'review_budget', pr_number: 70, pr }],
    ['needs', { kind: 'spec', run_id: 5, approve_allowed: false }],
    ['needs', { kind: 'failed_run', run_id: 5, role: 'developer', retry_allowed: false }],
    ['running', { run_id: 5, role: 'reviewer' }],
    ['interactive', { mode: 'interactive' }],
    ['hidden', {}],
    ['', {}],
  ];
  const labels = (html) => [...html.matchAll(/<(?:button|a)\b[^>]*>(.*?)<\/(?:button|a)>/g)].map((m) => m[1]);
  const entry = { number: 7, lane: 'interactive', start: null, actions: [], decisions };
  out.buttons = cards.map(([stage, extra]) => [stage + ':' + (extra.kind || ''),
    labels(board.cardParts(Object.assign({}, entry, extra), stage).buttons)]);
  globalThis.actionStateFor = () => '';
  const silent = { number: 7, lane: 'interactive', url: 'https://example.test/7', decisions: [] };
  out.noPrompt = board.decisionsHtml(silent);
  out.noPromptWithPr = board.decisionsHtml({ ...silent, pr });
  const two = decisions.concat([{ file: '7-r.md', question: 'R?', checked: 'today', copy: 'Read 7-r.md' }]);
  out.two = labels(board.cardParts({ number: 7, lane: 'autonomous', decisions: two }, 'done').buttons);
  out.twoQuestions = board.decisionsHtml({ number: 7, decisions: two });
  routes = { 'GET /api/work/board': [200, {
    columns: [{ stage: 'running', label: 'Running', color: 'yellow', entries: 'running', column: 'running' }],
    running: [], other_runs: [{ run_id: 9, issue_number: null, pr_number: 70, role: 'reviewer', decisions }],
  }] };
  await board.loadBoard();
  out.otherRun = host.innerHTML;
  const copyArgs = () =>
    /data-action="work-copy-prompt" data-args="([^"]*)"/.exec(host.innerHTML)[1].replace(/&quot;/g, '"');
  let args = copyArgs();
  const copied = [];
  const setClipboard = (clipboard) =>
    Object.defineProperty(globalThis, 'navigator', { value: { clipboard }, configurable: true });
  globalThis.runTrackedAction = async (key, label, fn) => {
    try { out.click = { key, message: await fn() }; } catch (e) { out.click = { key, error: e.message }; }
    return out.click;
  };
  const click = async () => {
    const attrs = { 'data-action': 'work-copy-prompt', 'data-args': args };
    listeners.forEach((fn) => fn({ target: { closest: () => ({ getAttribute: (k) => attrs[k] }) } }));
    for (let i = 0; i < 20; i++) await tick();
    return out.click;
  };
  setClipboard({ writeText: async (text) => { copied.push(text); } });
  out.clicked = await click();
  out.copied = copied;
  setClipboard(undefined);
  out.clickedWithoutClipboard = await click();
  setClipboard({ writeText: async () => { throw new Error('denied'); } });
  out.clickedRefused = await click();
  decisions[0].open_in = '/repo/primary';
  await board.loadBoard();
  args = copyArgs();
  out.elsewhereWithoutClipboard = await click();
  setClipboard({ writeText: async (text) => { copied.push(text); } });
  out.elsewhere = await click();
} else if (scenario === 'waiting-decision') {
  // The card and the drawer of a PR that waits for the user's decision, over a board the real service built, then a
  // click on each of its buttons: Address PR asks first, Ask SOVA starts a bound conversation and opens the panel.
  const listeners = [];
  document.body.addEventListener = (type, fn) => listeners.push(fn);
  let html = '';
  const drawerEl = panelStub();
  Object.defineProperty(drawerEl, 'innerHTML', { get: () => html, set(v) { html = v; } });
  const feedEl = panelStub();
  const els = {
    'work-board': {
      innerHTML: '', scrollLeft: 0, contains: () => false, querySelectorAll: () => [], addEventListener() {},
    },
    'work-drawer': drawerEl, 'feed-panel': feedEl,
    'work-board-error': { textContent: '', classList: { toggle() {} } },
  };
  document.getElementById = (id) => els[id] || null;
  real('actionKey');
  routes = { 'GET /api/work/board': [200, JSON.parse(process.env.BOARD_JSON)] };
  const js = (...parts) => import(pathToFileURL(path.join(staticDir, 'js', ...parts)).href);
  const shared = await js('components', 'actions.js');
  const panel = await js('feed', 'panel.js');
  const conversations = await js('feed', 'conversations.js');
  const selection = await work('selection');
  const board = await work('board');
  const drawer = await work('drawer');
  const actions = await work('actions');
  shared.init();
  actions.init();
  drawer.init();
  panel.init();
  await board.loadBoard();
  out.board = els['work-board'].innerHTML;
  for (const key of JSON.parse(process.env.NUMBERS)) {
    selection.select(key);
    out[key] = html;
  }
  selection.select(3);
  const runs = [];
  globalThis.runTrackedAction = async (key, label, fn) => {
    const run = { key, label };
    runs.push(run);
    try { run.message = await fn(); } catch (e) { run.error = e.message; }
    return run;
  };
  const confirms = [];
  let answer = false;
  globalThis.sovaConfirm = async (message, opts) => { confirms.push({ message, opts }); return answer; };
  const click = async (action) => {
    const args = new RegExp('data-action="' + action + '" data-args="([^"]*)"').exec(out['3'])[1]
      .replace(/&quot;/g, '"').replace(/&amp;/g, '&');
    const attrs = { 'data-action': action, 'data-args': args };
    listeners.forEach((fn) => fn({ target: { closest: () => ({ getAttribute: (k) => attrs[k] }) } }));
    for (let i = 0; i < 20; i++) await tick();
  };
  const posted = () => requests.filter((r) => r.key.startsWith('POST'));
  await click('work-run-action');
  out.cancelled = { confirms: confirms.slice(), posts: posted().length, runs: runs.length };
  answer = true;
  routes['POST /api/agents/command'] = [200, {}];
  await click('work-run-action');
  out.confirmed = posted().map((r) => [r.key, r.body]);
  requests.length = 0;
  runs.length = 0;
  routes['POST /api/conversations'] = [409, { detail: 'Two conversations already run' }];
  await click('work-ask');
  out.refused = { run: runs[0], open: feedEl.open, tab: conversations.activeTab() };
  const turn = { user_message: { id: 1, role: 'user', content: 'q', status: 'done' },
                 assistant_message: { id: 2, role: 'assistant', content: '', status: 'running' } };
  routes['POST /api/conversations'] = [200, { conversation: { id: 12, title: 'q', issue_number: '3' }, turn }];
  requests.length = 0;
  await click('work-ask');
  out.asked = {
    posts: posted().map((r) => [r.key, r.body]), run: runs[1], open: feedEl.open, tab: conversations.activeTab(),
    boardReloads: requests.filter((r) => r.key === 'GET /api/work/board').length,
  };
} else if (scenario === 'drawer-close') {
  // The drawer is a shared side panel: its outside-click rules are the panel's, with the drawer's keepOpen list.
  const drawerEl = panelStub({ contains: (t) => !!(t && t.inDrawer) });
  const els = {
    'work-board': { innerHTML: '', scrollLeft: 0, contains: () => false, querySelectorAll: () => [] },
    'work-drawer': drawerEl,
    'work-board-error': { textContent: '', classList: { toggle() {} } },
  };
  document.getElementById = (id) => els[id] || null;
  routes = { 'GET /api/work/board': [200, {
    columns: [{ stage: 'next', label: 'Next', color: 'gray', entries: 'up_next', column: 'next' }],
    up_next: [{ number: 5, title: 'Five', state: 'triaged', actions: [] }], chains: [], hidden: [],
  }] };
  const selection = await work('selection');
  const board = await work('board');
  const drawer = await work('drawer');
  drawer.init();
  await board.loadBoard();
  // A fake event target: `matches` lists the selectors closest() finds it inside.
  const target = (matches, opts = {}) => ({
    isConnected: opts.detached ? false : true,
    inDrawer: !!opts.inDrawer,
    closest(sel) { return sel.split(',').some((s) => matches.includes(s.trim())) ? this : null; },
  });
  const fire = (type, t) => docListeners.filter(([kind]) => kind === type).forEach(([, fn]) => fn({ target: t }));
  const click = (t, pressTarget) => { fire('pointerdown', pressTarget || t); fire('click', t); };
  const after = (t, pressTarget) => { selection.select(5); click(t, pressTarget); return selection.getSelected(); };
  out.outside = after(target([]));
  out.card = after(target(['[data-action="work-select"]']));
  out.search = after(target(['#work-search']));
  out.dialog = after(target(['.sova-modal-backdrop']));
  out.logViewer = after(target(['#log-viewer']));
  out.toast = after(target(['.sova-toast']));
  out.ariaDialog = after(target(['[role="dialog"]']));
  out.optIn = after(target(['[data-keeps-panel]']));
  out.inside = after(target(['#work-drawer'], { inDrawer: true }));
  out.detached = after(target([], { detached: true }));
  out.pressBeganInside = after(target([]), target(['#work-drawer'], { inDrawer: true }));
  out.closeButton = after(target(['[data-panel-close]', '#work-drawer'], { inDrawer: true }));
  out.closeButtonClosed = !drawerEl.open;
  selection.select(null);
  click(target([]));
  out.nothingSelected = selection.getSelected();
} else if (scenario === 'drawer-reveal') {
  // The drawer lies over the board without narrowing it: selecting a card it covers scrolls the board sideways
  // until the card clears the drawer's left edge (1rem short of it); a card already clear stays put. The real
  // board redraws the cards on a selection, and each redraw replaces the card elements: a replaced element
  // measures as empty, so only a reveal that measures the redrawn card scrolls. It must work whichever of the
  // drawer and the board registers its listeners first (REVEAL_BOARD_FIRST), and a reload must not scroll again.
  globalThis.subscribeSovaSocket = () => ({ unsubscribe() {} });
  globalThis.visibilityAwarePoll = () => ({ id: null });
  const realSetInterval = globalThis.setInterval;
  globalThis.setInterval = () => realSetInterval(() => {}, 1e9);
  // The drawer's settled left edge: the window's width (documentElement.clientWidth, 1506) less its own (416).
  let drawerLeft = 1090;
  const room = new Set();
  const drawerEl = panelStub();
  Object.defineProperty(drawerEl, 'offsetWidth', { get: () => 1506 - drawerLeft });
  let generation = 0;
  const empty = { left: 0, right: 0, width: 0 };
  const rect = (gen, left, right) => (gen === generation ? { left, right, width: right - left } : empty);
  let cardsPresent = true;
  const el = (key, box) => {
    const gen = generation;
    return {
      getAttribute: (name) => (name === 'data-args' ? JSON.stringify([key]) : null),
      getBoundingClientRect: () => rect(gen, box[0], box[1]),
    };
  };
  const scrolls = [];
  const events = [];
  const hostListeners = [];
  const TRACK = 2400;
  const ROOM = 416;
  const host = {
    scrollLeft: 0, clientWidth: 1186,
    classList: { toggle: (name, on) => (on ? room.add(name) : room.delete(name)) },
    addEventListener: (type, fn) => hostListeners.push([type, fn]),
    contains: () => false,
    getBoundingClientRect: () => ({ left: 262, right: 1448 }),
    // A chain node for the same issue comes first in the document but is not a column card.
    querySelectorAll: (selector) => {
      const cards = cardsPresent ? [el(1213, [738, 932]), el(1422, [1234, 1428]), el('pr:1495', [956, 1150])] : [];
      return selector.includes('data-work-card') ? cards : [el(1422, [0, 0])].concat(cards);
    },
    scrollBy: (opts) => { events.push('scroll'); scrolls.push(opts); },
  };
  // The track scrolls a drawer's width further only while the drawer is open (the room class).
  Object.defineProperty(host, 'scrollWidth', { get: () => TRACK + (room.has('sova-work-board-room') ? ROOM : 0) });
  Object.defineProperty(host, 'innerHTML', { get: () => '', set() { generation += 1; events.push('render'); } });
  document.getElementById = (id) => (id === 'work-drawer' ? drawerEl : id === 'work-board' ? host : null);
  let reduce = false;
  globalThis.matchMedia = () => ({ matches: reduce });
  routes = {
    'GET /api/work/board': [200, {
      columns: [{ stage: 'next', label: 'Up next', color: 'blue', entries: 'up_next', column: 'next' }],
      up_next: [{ number: 1422, title: 'One', state: 'researched', actions: [] }], chains: [], hidden: [],
    }],
    'GET /api/work/actions': [200, { actions: [] }],
  };
  const selection = await work('selection');
  const board = await work('board');
  const drawer = await work('drawer');
  if (process.env.REVEAL_BOARD_FIRST) {
    board.init();
    drawer.init();
  } else {
    drawer.init();
    board.init();
  }
  await board.loadBoard();
  // Starts from a closed drawer scrolled to `from`; closing redraws the board, which would undo a position set earlier.
  const scrollFor = (key, from = 0) => {
    selection.select(null);
    host.scrollLeft = from;
    scrolls.length = 0;
    events.length = 0;
    selection.select(key);
    return scrolls.slice();
  };
  out.covered = scrollFor(1422);
  // The reveal runs after the board's redraw in either listener order, never before it: a redraw after the scroll
  // restores the board's own position and turns the smooth scroll into a jump.
  out.coveredOrder = events.slice();
  // A reload after the reveal redraws the cards but never scrolls again.
  scrolls.length = 0;
  await board.loadBoard();
  out.reload = scrolls.slice();
  // The smooth scroll is still on its way (the stub never moves): the redraw restores its target, not where it is.
  out.reloadScrollLeft = host.scrollLeft;
  // The user takes the scroll over (a wheel turn) or the animation ends (scrollend): the hold is released, and a
  // redraw keeps wherever the board is.
  for (const type of ['wheel', 'scrollend']) {
    scrollFor(1422);
    host.scrollLeft = 200;
    hostListeners.filter(([t]) => t === type).forEach(([, fn]) => fn({}));
    await board.loadBoard();
    out['scrollAfter_' + type] = host.scrollLeft;
  }
  // A selection nothing could show (no card yet) is handled all the same: a card that appears at a later reload,
  // or in an expanded group, never scrolls the board on its own.
  cardsPresent = false;
  scrollFor(1422);
  cardsPresent = true;
  scrolls.length = 0;
  await board.loadBoard();
  out.lateCard = scrolls.slice();
  out.clear = scrollFor(1213);
  out.prOnly = scrollFor('pr:1495');
  reduce = true;
  out.reducedMotion = scrollFor(1422);
  reduce = false;
  // The board is scrolled to the end of its own columns: while the drawer is open it has a drawer's width more,
  // so the card is still brought clear of the drawer.
  out.atEnd = scrollFor(1422, TRACK - host.clientWidth);
  // Only 100px of the room is left: the scroll is capped to it.
  out.nearEnd = scrollFor(1422, TRACK + ROOM - host.clientWidth - 100);
  // Scrolled to the very end, with the room used up: nothing to animate.
  out.roomUsed = scrollFor(1422, TRACK + ROOM - host.clientWidth);
  out.roomWhileOpen = room.has('sova-work-board-room');
  drawerLeft = 300;
  out.drawerCoversBoard = scrollFor(1422);
  drawerLeft = 1090;
  out.deselected = scrollFor(null);
  out.roomAfterClose = room.has('sova-work-board-room');
} else if (scenario === 'drawer-offboard') {
  // The search's entry stands in for a card only while it is current: another selection, a column of the board
  // showing the issue, or a re-read from the search replaces it, so its `start` never outlives its state.
  let html = '';
  const drawerEl = { hidden: true, querySelector: () => null,
    get innerHTML() { return html; }, set innerHTML(v) { html = v; } };
  const els = {
    'work-board': { innerHTML: '', scrollLeft: 0, contains: () => false, querySelectorAll: () => [] },
    'work-drawer': drawerEl,
    'work-board-error': { textContent: '', classList: { toggle() {} } },
  };
  document.getElementById = (id) => els[id] || null;
  const action = (label) => ({ id: label, label, style: 'primary', handler: 'start_agent',
    handler_args: { role: label.toLowerCase(), issue: '2' } });
  const searched = (label) => ({
    number: 2, title: 'Searched two', state: 'triaged', start: action(label), actions: [action(label)],
  });
  const nextEntry = (n) => ({
    number: n, title: 'Next ' + n, state: 'researched', priority: 'high', start: null, actions: [],
  });
  const serve = (upNext) => {
    routes['GET /api/work/board'] = [200, {
      columns: [{ stage: 'next', label: 'Next', color: 'gray', entries: 'up_next', column: 'next' }],
      up_next: upNext, chains: [{ issues: [{ number: 2, title: 'Chain two', stage: 'blocked' }] }], hidden: [],
    }];
  };
  const selection = await work('selection');
  const board = await work('board');
  const drawer = await work('drawer');
  drawer.init();
  serve([nextEntry(1)]);
  await board.loadBoard();

  drawer.showOffBoard(searched('Research'));
  selection.select(2);
  out.shownWhileSelected = html.includes('Research');

  selection.select(1);
  selection.select(2);
  out.droppedOnOtherSelection = !html.includes('Research');
  out.chainShownInstead = html.includes('Chain two');

  drawer.showOffBoard(searched('Research'));
  selection.select(null);
  selection.select(2);
  serve([nextEntry(1), nextEntry(2)]);
  await board.loadBoard();
  await tick();
  out.droppedWhenBoardShowsIt = !html.includes('Research');
  out.boardEntryShownInstead = html.includes('Next 2');

  serve([nextEntry(1)]);
  await board.loadBoard();
  drawer.showOffBoard(searched('Research'));
  selection.select(null);
  selection.select(2);
  routes['GET /api/work/search'] = [200, { results: [searched('Develop')], more: 0 }];
  await board.loadBoard();
  await tick();
  await tick();
  out.refreshedFromSearch = html.includes('Develop') && !html.includes('Research');

  routes['GET /api/work/search'] = [200, { results: [], more: 0 }];
  await board.loadBoard();
  await tick();
  await tick();
  out.droppedWhenSearchNoLongerReturnsIt = !html.includes('Develop');
  out.chainShownAfterSearchDrops = html.includes('Chain two');
  drawer.showOffBoard(searched('Research'));
  out.savedPriorityReachesTheEntry = drawer.applySaved(2, { priority: 'low' }).priority;
  out.savedPriorityOfAnotherIssueIgnored = drawer.applySaved(9, { priority: 'low' });
} else if (scenario === 'drawer-assignee') {
  // The real drawer and pickers in a parsed DOM: open the menu, pick a person, and see what is sent and shown.
  const { createRequire } = await import('node:module');
  const { Document, clickOn } = createRequire(import.meta.url)(
    path.join(staticDir, '..', '..', '..', 'tests', 'fixtures', 'fake_dom.cjs'));
  const doc = new Document();
  doc.documentElement = { clientWidth: 1506 };
  globalThis.document = doc;
  doc.body.innerHTML = '<aside id="work-drawer"></aside>';
  const entry = (n, extra) => ({ number: n, title: 'Issue ' + n, state: 'researched', priority: 'high', ...extra });
  const serve = (entries) => {
    routes['GET /api/work/board'] = [200, {
      columns: [{ stage: 'next', label: 'Next', color: 'gray', entries: 'up_next', column: 'next' }],
      github_user: 'octo-me', jira_display_name: 'Damian Sova', people: ['octo-other', 'Octo-Me'],
      label_choices: ['agent:ready', 'agent:human-only', 'agent:interactive-recommended'],
      up_next: entries, chains: [{ issues: [{ number: 4, title: 'Unknown assignee' }] }], hidden: [],
    }];
  };
  const selection = await work('selection');
  const board = await work('board');
  const drawer = await work('drawer');
  drawer.init();
  const picker = () => doc.getElementById('work-drawer-assignee');
  const button = () => picker().querySelector('.sova-option-picker-btn');
  const options = () => picker().querySelectorAll('[role="option"]');
  // An option's name and note, without the avatar's fallback letter.
  const name = (o) => [...o.querySelectorAll('.break-words'), ...o.querySelectorAll('.text-xs')]
    .map((s) => s.textContent).join(' ');
  const buttonText = () => button().querySelector('.truncate').textContent;
  const pick = async (text) => {
    clickOn(button());
    clickOn(options().find((o) => name(o) === text));
    for (let i = 0; i < 5; i++) await tick();
  };
  const shown = () => ({
    text: buttonText(),
    avatars: button().querySelectorAll('img').map((i) => i.getAttribute('src') || i.src),
    error: picker().querySelector('[role="alert"]').textContent,
  });
  const show = (n) => { selection.select(null); selection.select(n); };

  serve([entry(1, { assignees: [] })]);
  await board.loadBoard();
  show(1);
  out.unassigned = shown();
  clickOn(button());
  out.choices = options().map(name);
  clickOn(button());
  routes['PUT /api/issues/1/assignee'] = [200, { issue: 1, assignee: 'Octo-Me' }];
  serve([entry(1, { assignees: ['Octo-Me'] })]);
  clickOn(button());
  clickOn(options()[0]);
  out.saving = { text: buttonText(), disabled: button().disabled };
  for (let i = 0; i < 5; i++) await tick();
  out.sent = requests.filter((r) => r.key.startsWith('PUT')).map((r) => [r.key, r.body]);
  out.assigned = shown();

  routes['PUT /api/issues/1/assignee'] = [400, { detail: 'GitHub did not assign #1' }];
  await pick('octo-other');
  out.refused = shown();
  await board.loadBoard();
  out.refusedAfterReload = shown();
  show(1);
  out.refusedAfterReopen = shown();
  routes['PUT /api/issues/1/assignee'] = [200, { issue: 1, assignee: '' }];
  serve([entry(1, { assignees: [] })]);
  await pick('Unassigned');
  out.clearedBody = requests.filter((r) => r.key.startsWith('PUT')).at(-1).body;
  out.cleared = shown();

  serve([entry(2, { assignees: ['octo-other', 'third'] }), entry(3, { assignees: [], jira_key: 'PROJ-3' })]);
  await board.loadBoard();
  show(2);
  out.several = shown();
  clickOn(button());
  out.severalChoices = options().map((o) => [name(o), o.getAttribute('aria-selected')]);
  clickOn(button());
  show(3);
  routes['PUT /api/issues/3/assignee'] = [200, { issue: 3, assignee: 'Damian Sova' }];
  serve([entry(3, { assignees: ['Damian Sova'], jira_key: 'PROJ-3' })]);
  await pick('Damian Sova you');
  out.jira = shown();
  const priority = doc.getElementById('work-drawer-priority');
  routes['PUT /api/issues/3/priority'] = [200, { issue: 3, priority: 'low' }];
  clickOn(priority.querySelector('.sova-option-picker-btn'));
  clickOn(priority.querySelectorAll('[role="option"]').find((o) => o.getAttribute('data-value') === 'low'));
  for (let i = 0; i < 5; i++) await tick();
  out.prioritySent = requests.filter((r) => r.key.startsWith('PUT')).map((r) => [r.key, r.body]).at(-1);
  show(4);
  out.unknownHasPicker = !!picker();
  out.unknownLabelsHavePicker = !!doc.getElementById('work-drawer-labels');

  // The label field: the same picker holding several values.
  let labels = () => doc.getElementById('work-drawer-labels');
  const labelButton = () => labels().querySelector('.sova-option-picker-btn');
  const labelOptions = () => labels().querySelectorAll('[role="option"]');
  const labelState = () => ({
    chips: labels().querySelectorAll('.rounded-full').map((c) => c.textContent),
    button: labelButton().querySelector('.truncate').textContent,
    name: labelButton().getAttribute('aria-label'),
    error: labels().querySelector('[role="alert"]').textContent,
  });
  const toggle = async (text) => {
    clickOn(labelButton());
    clickOn(labelOptions().find((o) => o.getAttribute('data-value') === text));
    const saving = labelButton().querySelector('.truncate').textContent;
    for (let i = 0; i < 5; i++) await tick();
    return saving;
  };
  const lastPut = () => requests.filter((r) => r.key.startsWith('PUT')).map((r) => [r.key, r.body]).at(-1);
  const talk = 'agent:interactive-recommended';
  serve([entry(5, { labels: [talk, 'own'] }), entry(6, { labels: [] })]);
  await board.loadBoard();
  show(5);
  out.labels = labelState();
  clickOn(labelButton());
  out.labelMenu = labelOptions().map((o) => [o.getAttribute('data-value'), o.getAttribute('aria-selected')]);
  out.labelMenuTakesSeveral = labels().querySelector('[role="listbox"]').getAttribute('aria-multiselectable');
  clickOn(labelButton());
  routes['PUT /api/issues/5/labels'] = [200, { issue: 5, added: [], removed: [talk] }];
  serve([entry(5, { labels: ['own'] }), entry(6, { labels: [] })]);
  await toggle(talk);
  out.labelsAfterReload = { sent: lastPut(), ...labelState() };
  show(6);
  out.noLabels = labelState();
  // A picker of its own, with no board to redraw it: what it shows after a save is what the save answered.
  const pickers = await work('issue-pickers');
  const alone = pickers.createLabelPicker([talk, 'own'], ['agent:ready'], { issue: 5 });
  doc.body.appendChild(alone);
  labels = () => alone;
  routes['PUT /api/issues/5/labels'] = [200, { issue: 5, added: ['agent:ready'], removed: [talk, 'agent:human-only'] }];
  out.labelSaving = await toggle('agent:ready');
  out.labelAdded = { sent: lastPut(), ...labelState() };
  routes['PUT /api/issues/5/labels'] = [200, { issue: 5, added: [], removed: ['agent:ready'] }];
  await toggle('agent:ready');
  out.labelRemoved = { sent: lastPut(), ...labelState() };
  routes['PUT /api/issues/5/labels'] = [400, { detail: "owner/repo has no label 'agent:ready'" }];
  await toggle('agent:ready');
  out.labelRefused = labelState();
} else if (scenario === 'drawer-entry') {
  const drawer = await work('drawer');
  const board = { entry: { number: 1, start: 'board' }, stage: 'next' };
  const chain = { entry: { number: 2, stage: 'blocked' }, stage: 'blocked', chain: true };
  const index = new Map([[1, board], [2, chain]]);
  const searched = (n) => ({ number: n, start: 'search', priority: 'high' });
  out.boardWins = drawer.resolveEntry(index, 1, searched(1));
  out.chainReplaced = drawer.resolveEntry(index, 2, searched(2));
  out.chainKeptForOther = drawer.resolveEntry(index, 2, searched(9));
  out.offBoardAlone = drawer.resolveEntry(index, 3, searched(3));
  out.nothing = drawer.resolveEntry(index, 4, null);
} else if (scenario === 'search-input') {
  const listeners = {};
  const input = {
    value: '', hasAttribute: () => false,
    addEventListener(type, fn) { listeners[type] = fn; }, setAttribute() {}, removeAttribute() {},
  };
  const list = { hidden: true, innerHTML: '', addEventListener() {}, querySelectorAll: () => [] };
  document.getElementById = (id) => (id === 'work-search-input' ? input : id === 'work-search-results' ? list : null);
  document.querySelector = () => null;
  const selection = await work('selection');
  const search = await work('search');
  search.init();
  const answers = [];
  globalThis.fetchAPI = () => new Promise((resolve) => answers.push(resolve));
  const type = (text) => { input.value = text; listeners.input(); };
  const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const settle = () => wait(search.debounceMs() + 50);
  type('123');
  await settle();
  answers[0]({ results: [{ number: 123, title: 'Old search', state: 'triaged' }], more: 0 });
  await tick();
  out.shown = !list.hidden;
  type('456');
  out.hiddenOnEdit = list.hidden;
  out.clearedOnEdit = list.innerHTML;
  listeners.keydown({ key: 'Enter', preventDefault() {}, stopPropagation() {} });
  out.selectedAfterEnter = selection.getSelected();
  type('789');
  await settle();
  type('78');
  answers[1]({ results: [{ number: 789, title: 'Late answer', state: 'triaged' }], more: 0 });
  await tick();
  out.hiddenAfterLateAnswer = list.hidden;
  out.htmlAfterLateAnswer = list.innerHTML;
  // Two requests in flight, the older one answered last.
  await settle();
  type('7890');
  await settle();
  const older = answers.length - 1;
  type('7891');
  await settle();
  const newer = answers.length - 1;
  answers[newer]({
    results: [{ number: 7891, jira_key: 'PROJ-7891', title: 'Newer answer', state: 'triaged' }], more: 0,
  });
  await tick();
  answers[older]({ results: [{ number: 7890, title: 'Older answer', state: 'triaged' }], more: 0 });
  await tick();
  out.raceHidden = list.hidden;
  out.raceHtml = list.innerHTML;
  // A title is the tracker's text, so anyone who can open an issue controls it.
  type('hostile');
  await settle();
  answers[answers.length - 1]({
    results: [{ number: 5, title: '<img src=x onerror=alert(1)>', state: 'triaged' }], more: 0,
  });
  await tick();
  out.hostileResults = list.innerHTML;
} else if (scenario === 'search-index-once') {
  const listeners = {};
  const input = {
    value: '', hasAttribute: () => false,
    addEventListener(type, fn) { listeners[type] = fn; }, setAttribute() {}, removeAttribute() {},
  };
  const list = { hidden: true, innerHTML: '', addEventListener() {}, querySelectorAll: () => [] };
  document.getElementById = (id) => (id === 'work-search-input' ? input : id === 'work-search-results' ? list : null);
  document.querySelector = () => null;
  routes['GET /api/work/board'] = [200, {
    columns: [{ stage: 'next', label: 'Up next', color: 'blue', entries: 'up_next', column: 'next' }],
    up_next: [{ number: 1, title: 'One', state: 'researched', actions: [] }], chains: [], hidden: [],
  }];
  const board = await work('board');
  const search = await work('search');
  await board.loadBoard();
  let builds = 0;
  // The board's index reads `hidden` once per build.
  Object.defineProperty(board.getBoard(), 'hidden', { get() { builds += 1; return []; } });
  search.init();
  globalThis.fetchAPI = async () => ({
    results: [1, 2, 3, 4].map((n) => ({ number: n, title: 'Issue ' + n, state: 'triaged' })), more: 0,
  });
  input.value = '12';
  listeners.input();
  await new Promise((resolve) => setTimeout(resolve, search.debounceMs() + 50));
  out.builds = builds;
  out.rows = (list.innerHTML.match(/data-search-index=/g) || []).length;
  out.onBoardPill = list.innerHTML.includes('Up next');
  out.offBoardNote = list.innerHTML.includes('not on the board');
} else if (scenario === 'board-socket') {
  const subs = [];
  globalThis.subscribeSovaSocket = (o) => { subs.push(o); return { unsubscribe() {} }; };
  const timers = [];
  globalThis.visibilityAwarePoll = (fn, ms) => { timers.push(['poll', ms]); return { id: null }; };
  const realSetInterval = globalThis.setInterval;
  globalThis.setInterval = (fn, ms) => { timers.push(['interval', ms]); return realSetInterval(() => {}, 1e9); };
  routes = {
    'GET /api/work/board': [200, {
      columns: [], stages: [], agents: {}, up_next: [], queued: [], needs: [], interactive: [],
    }],
    'GET /api/work/actions': [200, { actions: [] }],
  };
  const sent = [];
  const hadSend = Object.prototype.hasOwnProperty.call(globalThis, 'sendSovaSocket');
  const previousSend = globalThis.sendSovaSocket;
  const hadWindowListener = Object.prototype.hasOwnProperty.call(globalThis, 'addEventListener');
  const previousWindowListener = globalThis.addEventListener;
  const windowListeners = [];
  globalThis.sendSovaSocket = (message) => { sent.push(message); return true; };
  globalThis.addEventListener = (type, fn) => windowListeners.push([type, fn]);
  try {
    const board = await work('board');
    board.init();
    out.subscribers = subs.length;
    const sub = subs[0];
    const boardFetches = () => requests.filter(r => r.key === 'GET /api/work/board').length;
    sub.onOpen(); await tick(); await tick();
    out.afterOpen = boardFetches();
    // Hidden, then shown again: each change is reported on the socket, as is every open; a repeat sends nothing.
    const fireVisibility = () => docListeners.filter(([type]) => type === 'visibilitychange').forEach(([, fn]) => fn());
    document.hidden = true;
    fireVisibility();
    fireVisibility();
    document.hidden = false;
    fireVisibility();
    await tick(); await tick();
    out.visibility = sent.slice();
    // Showing the tab again reloads nothing by itself: a hidden tab's socket closes, and the reopened socket's
    // onOpen catch-up (below) is what loads the board, so a visibility event alone would only double the load.
    out.afterShown = boardFetches();
    // A reconnect reports the visibility again, since the new socket starts with none on the server.
    sub.onOpen(); await tick(); await tick();
    out.visibilityAfterReopen = sent.slice(out.visibility.length);
    out.afterReopen = boardFetches();
    sub.onMessage({ type: 'work_items_changed' }); await tick(); await tick();
    out.afterChange = boardFetches();
    sub.onMessage({ type: 'feed', event: {} }); await tick(); await tick();
    out.afterFeed = boardFetches();
    // A run moving step reloads nothing here: the server sends work_items_changed once its rebuilt board differs.
    sub.onMessage({ type: 'status_update', runs: [{ run_id: 1, status: 'running', current_step: 'develop' }] });
    sub.onMessage({ type: 'status_update', runs: [{ run_id: 1, status: 'running', current_step: 'validate' }] });
    await tick(); await tick();
    out.afterStepChange = boardFetches();
    // A running card's activity slot is patched in place from each push, with no board reload.
    globalThis.advanceRunStatus = (run) => run;
    globalThis.runActivityFacts = (run) => (run ? [['Since output', run.last_output_age_seconds + 's']] : []);
    const slot = { innerHTML: '', getAttribute: (a) => (a === 'data-run-activity' ? '1' : null) };
    const gone = { innerHTML: '', getAttribute: (a) => (a === 'data-run-activity' ? '9' : null) };
    document.querySelectorAll = (sel) => (sel === '[data-run-activity]' ? [slot, gone] : []);
    sub.onMessage({ type: 'status_update', runs: [
      { run_id: 1, status: 'running', current_step: 'validate', last_output_age_seconds: 42 }] });
    await tick(); await tick();
    out.activity = slot.innerHTML;
    out.finishedActivity = gone.innerHTML;
    out.afterActivity = boardFetches();
    // The first handoff after an open only records (the open's catch-up loaded the board), an identical resend
    // reloads nothing, and a handoff whose content changed reloads the board.
    sub.onMessage({ type: 'handoff', data: { pending: [1], waiting: [{ age_seconds: 5 }] } });
    await tick(); await tick();
    out.afterFirstHandoff = boardFetches();
    sub.onMessage({ type: 'handoff', data: { pending: [1], waiting: [{ age_seconds: 5 }] } });
    await tick(); await tick();
    out.afterSameHandoff = boardFetches();
    // Only a clock-driven field moved (the server pushes this too, and its own digest ignores it): no reload.
    sub.onMessage({ type: 'handoff', data: { pending: [1], waiting: [{ age_seconds: 8 }] } });
    await tick(); await tick();
    out.afterClockOnlyHandoff = boardFetches();
    sub.onMessage({ type: 'handoff', data: { pending: [1, 2] } }); await tick(); await tick();
    out.afterChangedHandoff = boardFetches();
    out.timers = timers;
    out.fallbackIsTheHubs = typeof sub.onFallbackPoll === 'function';
    // Leaving the page reports it hidden before the socket closes.
    const before = sent.length;
    windowListeners.filter(([type]) => type === 'pagehide').forEach(([, fn]) => fn());
    out.visibilityOnPageHide = sent.slice(before);
    // A reconnect while the tab is hidden reports hidden, so it never turns the GitHub probe back on.
    document.hidden = true;
    const beforeHidden = sent.length;
    sub.onOpen(); await tick(); await tick();
    out.visibilityOnHiddenReopen = sent.slice(beforeHidden);
  } finally {
    if (hadSend) globalThis.sendSovaSocket = previousSend;
    else delete globalThis.sendSovaSocket;
    if (hadWindowListener) globalThis.addEventListener = previousWindowListener;
    else delete globalThis.addEventListener;
    document.hidden = false;
  }
} else if (scenario === 'board-refresh') {
  // The board host and its error line record what loadBoard() leaves on screen.
  const els = {};
  const el = (id) => els[id] || (els[id] = {
    id, innerHTML: '', textContent: '', scrollLeft: 0, hiddenClass: true,
    classList: {
      toggle(c, on) { if (c === 'hidden') el(id).hiddenClass = !!on; }, add() {}, remove() {}, contains: () => false,
    },
  });
  // Every other element (icons, header tiles) is absent, which the modules handle.
  const shown = ['work-board', 'work-board-error', 'work-board-status', 'work-board-stale'];
  document.getElementById = (id) => shown.includes(id) ? el(id) : null;
  // The real age marker from core/socket.js, so what the user reads is what is asserted. Its 5 s refresh
  // tick is not needed here, and a real interval would keep Node alive.
  real('formatElapsed');
  globalThis.setInterval = () => 0;
  const markStart = appSrc.indexOf('var _refreshMarks = {};');
  const markEnd = appSrc.indexOf('\n}\n', appSrc.indexOf('function _renderRefreshMark(', markStart)) + 2;
  new Function(appSrc.slice(markStart, markEnd) + '; globalThis.markRefresh = markRefresh;')();
  let graph = null;
  const good = {
    columns: [{ stage: 'next', column: 'next', label: 'Up next', color: 'blue', entries: 'up_next' }],
    up_next: [{ number: 5, title: 'Five' }], queued: [], needs: [], interactive: [], agents: {},
  };
  let mode = 'fail';
  let boardFetches = 0;
  const gates = [];
  globalThis.fetch = (url, opts) => {
    if (!url.startsWith('/api/work/board')) return Promise.resolve(response(200, { actions: [] }));
    boardFetches += 1;
    if (mode === 'fail') return Promise.resolve(response(500, { detail: 'boom' }));
    if (mode === 'hang') {
      return new Promise((resolve, reject) => opts.signal.addEventListener('abort', () => {
        const e = new Error('aborted'); e.name = 'AbortError'; reject(e);
      }));
    }
    if (mode === 'gate') return new Promise((resolve) => gates.push(() => resolve(response(200, good))));
    return Promise.resolve(response(200, { ...good, graph }));
  };
  // The board's 30 s request timeout fires at once while a request hangs. Every delay asked for is recorded. The
  // board's 15 s retry is held here instead of scheduled, so a test fires it (or finds it cancelled) on demand.
  const realSetTimeout = globalThis.setTimeout;
  const realClearTimeout = globalThis.clearTimeout;
  const delays = [];
  const retries = [];
  globalThis.setTimeout = (fn, ms, ...rest) => {
    delays.push(ms);
    if (ms === 15000) {
      const retry = { fn, live: true };
      retries.push(retry);
      return retry;
    }
    return realSetTimeout(fn, mode === 'hang' && ms === 30000 ? 0 : ms, ...rest);
  };
  globalThis.clearTimeout = (handle) => {
    if (handle && typeof handle === 'object' && 'live' in handle) handle.live = false;
    else realClearTimeout(handle);
  };
  const pendingRetries = () => retries.filter((r) => r.live).length;
  const board = await work('board');
  const host = el('work-board');
  const error = el('work-board-error');
  const line = el('work-board-status');
  const stale = el('work-board-stale');

  await board.loadBoard();
  out.emptyHost = host.innerHTML;
  out.emptyError = error.textContent;
  out.pendingRetriesAfterFirstFailure = pendingRetries();

  mode = 'hang';
  await board.loadBoard();
  out.timeoutError = error.textContent;
  out.pendingRetriesAfterSecondFailure = pendingRetries();  // a failure while one is pending adds none
  mode = 'ok';
  const before = boardFetches;
  await board.loadBoard();
  out.nextLoadFetched = boardFetches - before;
  out.pendingRetriesAfterSuccess = pendingRetries();
  out.loadedHost = host.innerHTML;
  out.errorHiddenAfterLoad = line.hiddenClass;
  out.staleMarkerHiddenAfterLoad = stale.hiddenClass;
  out.loadError = error.textContent;

  mode = 'gate';
  const start = boardFetches;
  const first = board.loadBoard();
  const second = board.loadBoard();
  const third = board.loadBoard();
  out.sharedPromise = first === second && second === third;
  out.inFlight = boardFetches - start;
  gates.shift()();
  while (!gates.length) await tick();
  gates.shift()();
  await first;
  out.coalescedFetches = boardFetches - start;

  mode = 'fail';
  await board.loadBoard();
  out.keptHost = host.innerHTML;
  out.staleError = error.textContent;
  out.lineShownAfterFailure = !line.hiddenClass;
  out.staleMarkerAfterFailure = { hidden: stale.hiddenClass, text: stale.textContent };

  // The retry reloads the board once when it fires, and a retry that fails arms the next one.
  const retry = retries.find((r) => r.live);
  const fetchesBeforeRetry = boardFetches;
  retry.live = false;
  retry.fn();
  while (!retries.some((r) => r.live)) await tick();
  out.retryFetched = boardFetches - fetchesBeforeRetry;
  out.pendingRetriesAfterFailedRetry = pendingRetries();
  mode = 'ok';
  retries.find((r) => r.live).fn();  // a retry that fires after a success is harmless: it just reloads
  await tick(); await tick();

  // A ranking whose tracker refresh failed is named on the board, with its age.
  mode = 'ok';
  graph = { graph_age_seconds: 400, graph_refresh_failed: true };
  await board.loadBoard();
  out.graphNotice = error.textContent;
  out.graphNoticeShown = !line.hiddenClass;
  graph = { graph_age_seconds: 4, graph_refresh_failed: false };
  await board.loadBoard();
  out.freshGraphNotice = error.textContent;

  // The marker is bookkeeping: one that throws or is missing must not turn a rendered board into a failure.
  globalThis.markRefresh = () => { throw new Error('marker broke'); };
  await board.loadBoard();
  out.throwingMarkerError = error.textContent;
  delete globalThis.markRefresh;
  await board.loadBoard();
  out.missingMarkerError = error.textContent;
  out.missingMarkerHost = host.innerHTML;
  out.delays = [...new Set(delays.filter((ms) => ms !== 0))].sort((a, b) => a - b);  // 0 is this harness's own tick()
} else if (scenario === 'action-state') {
  // The real #1146 helper, core/action-state.js.
  const actionState = fs.readFileSync(path.join(staticDir, 'js', 'core', 'action-state.js'), 'utf8');
  const exportsList = [
    'runTrackedAction', 'actionStateFor', 'actionIsRunning', 'actionStatusHtml', 'setServerActions', 'actionKey',
    'dismissActionState', 'onActionStateChange', 'ACTION_SUCCESS_SHOW_MS',
  ];
  new Function(actionState + exportsList.map(n => 'globalThis.' + n + ' = ' + n + ';').join(''))();
  // A simulated clock: Date.now reads `clock`, and setTimeout holds its callback until the scenario moves the clock
  // past it, so a success's scheduled redraw neither keeps Node alive for its 6 s nor costs a real wait. Each timer
  // has its own id, clearTimeout cancels it as a browser would, and its extra arguments reach its callback.
  let clock = Date.now();
  Date.now = () => clock;
  const timers = [];
  let nextTimerId = 0;
  globalThis.setTimeout = (fn, ms, ...args) => {
    nextTimerId += 1;
    timers.push({ id: nextTimerId, fn, args, at: clock + (ms || 0) });
    return nextTimerId;
  };
  globalThis.clearTimeout = (id) => {
    const i = timers.findIndex((t) => t.id === id);
    if (i >= 0) timers.splice(i, 1);
  };
  // Runs due timers one at a time, earliest first (then by id), so a callback's clearTimeout reaches a timer that is
  // due in the same batch, as in a browser.
  const runDueTimers = () => {
    for (;;) {
      const due = timers.filter((t) => t.at <= clock).sort((a, b) => a.at - b.at || a.id - b.id);
      if (!due.length) return;
      timers.splice(timers.indexOf(due[0]), 1);
      due[0].fn(...due[0].args);
    }
  };
  // Each step that compares times moves the clock on, so the ordering checks below see distinct timestamps, not ties.
  const tick = (ms = 1) => { clock += ms; };
  let release;
  const pending = runTrackedAction('issue:5', 'Rebasing', () => new Promise((resolve) => { release = resolve; }));
  out.runningState = actionStateFor('issue:5').status;
  out.runningDisabled = actionIsRunning('issue:5');
  out.runningHtml = actionStatusHtml('issue:5');
  release('Rebased');
  out.result = await pending;
  out.doneState = actionStateFor('issue:5').status;
  tick();
  out.failed = await runTrackedAction('issue:6', 'Stopping', async () => {
    throw new Error('Run 3 was started outside the dashboard');
  });
  out.failedHtml = actionStatusHtml('issue:6');
  tick();
  // A failure longer than one sentence: the first on the row, the rest behind "Details", which a redraw keeps open.
  await runTrackedAction('issue:8', 'Starting /address-pr', async () => {
    throw new Error("Could not load the current /address-pr recipe. SOVA's packaged recipe for /address-pr could " +
      'not be read (disk gone). The older copy in this project was not run.');
  });
  out.longFailedHtml = actionStatusHtml('issue:8');
  // The owned-issue refusal's second sentence starts with an issue number, and a version number never splits.
  await runTrackedAction('issue:10', 'Starting', async () => {
    throw new Error('No free slot. #46 is owned by bob, so it was left alone.');
  });
  out.issueNumberFailedHtml = actionStatusHtml('issue:10');
  await runTrackedAction('issue:11', 'Starting', async () => { throw new Error('Needs Python 3.12 or newer.'); });
  out.versionFailedHtml = actionStatusHtml('issue:11');
  const summary = { getAttribute: () => 'issue:8', parentElement: { open: false } };
  let stopped = false;
  docListeners.filter(([t]) => t === 'click').forEach(([, fn]) => fn({
    target: { closest: (sel) => (sel === '[data-sova-action-details]' ? summary : null) },
    stopPropagation: () => { stopped = true; },
  }));
  out.detailsClickStopped = stopped;
  out.reopenedHtml = actionStatusHtml('issue:8');
  tick();
  setServerActions([{
    id: 'a1', issue: 7, pr: null, kind: 'rebase', label: 'Rebasing', status: 'running', started_at: Date.now() / 1000,
  }]);
  out.serverRunning = actionIsRunning('issue:7');
  out.serverHtml = actionStatusHtml('issue:7');
  out.prKey = actionKey(null, 12);
  tick();
  // A rebase: the click's own result ("Rebase started") is newer than the server's running action, which wins.
  setServerActions([{
    id: 'r1', issue: 5, pr: null, kind: 'rebase', label: 'Rebasing', status: 'running',
    started_at: (Date.now() - 60000) / 1000,
  }]);
  out.serverRunningBeatsLocalDone = actionIsRunning('issue:5');
  // A click whose response was lost fails locally (stamped when it ended); the server's rebase then succeeds
  // later. The later result wins, though the server's start time is the earlier of the two.
  out.runKey = actionKey(null, null, 31);
  tick(10);
  const lost = await runTrackedAction('issue:9', 'Rebasing', async () => { throw new Error('response lost'); });
  tick(10);
  const afterLost = Date.now();
  setServerActions([{
    id: 'r9', issue: 9, pr: null, kind: 'rebase', label: 'Rebasing', status: 'done', message: 'Rebased',
    started_at: (afterLost - 5000) / 1000, ended_at: (afterLost + 1000) / 1000,
  }]);
  out.laterServerResultWins = actionStateFor('issue:9').status;
  // Two failures on one row: one Dismiss deletes both.
  const deleted = [];
  globalThis.fetch = async (url) => { deleted.push(url); return response(200, {}); };
  setServerActions([
    { id: 'f1', issue: 8, pr: null, status: 'failed', label: 'Stopping', started_at: 1, ended_at: 2 },
    { id: 'f2', issue: 8, pr: null, status: 'failed', label: 'Stopping', started_at: 3, ended_at: 4 },
  ]);
  await dismissActionState('issue:8');
  out.dismissed = deleted.sort();
  // A success leaves its row on its own: the redraw runTrackedAction schedules finds it expired and clears it.
  // Every earlier success's redraw runs first, so the only timer left is the one issue:10's success schedules, and a
  // redraw seen below can only be that one.
  clock += ACTION_SUCCESS_SHOW_MS + 1000;
  runDueTimers();
  out.timersLeftBeforeSuccess = timers.length;
  await runTrackedAction('issue:10', 'Starting', async () => 'Started');
  const endedAt = clock;
  out.successHtml = actionStatusHtml('issue:10');
  out.successTimers = timers.length;
  // Moved to the instant the captured timer is due, not to a copy of action-state.js's own delay.
  const redrawAt = timers.length ? timers[0].at : null;
  out.redrawDelay = redrawAt === null ? null : redrawAt - endedAt;
  const redraws = [];
  onActionStateChange(() => redraws.push(actionStatusHtml('issue:10')));
  clock = endedAt + ACTION_SUCCESS_SHOW_MS - 1;
  runDueTimers();
  out.shownUntilExpiry = actionStatusHtml('issue:10');
  out.redrawsBeforeExpiry = redraws.length;
  if (redrawAt !== null) clock = Math.max(clock, redrawAt);
  runDueTimers();
  out.redrawsAfterExpiry = redraws;
  out.timersLeft = timers.length;
  out.successShowMs = ACTION_SUCCESS_SHOW_MS;
} else if (scenario === 'phone-stages') {
  // Under 768 px (#1565): a chip per stage with its count, one stage on screen, a chip tap and a swipe moving it, the
  // board as tall as that stage; on a touch screen no card is draggable and nothing says to drag. `phone` and `touch`
  // answer the two media queries board.js asks.
  let phone = true;
  let touch = true;
  globalThis.matchMedia = (q) => ({
    matches: q.includes('max-width') ? phone : (q.includes('hover: none') ? touch : false), addEventListener() {},
  });
  const COL_WIDTH = 374;
  const heights = { next: 300, queued: 64, running: 220, done: 140 };
  const hostListeners = {};
  const scrolls = [];
  const cols = () => [...host.innerHTML.matchAll(/data-stage-col="([^"]+)"/g)].map((m, i) => ({
    getAttribute: (k) => (k === 'data-stage-col' ? m[1] : null), offsetLeft: i * COL_WIDTH, offsetHeight: heights[m[1]],
  }));
  const host = {
    innerHTML: '', scrollLeft: 0, style: { height: '' }, contains: () => false,
    addEventListener: (type, fn) => { (hostListeners[type] = hostListeners[type] || []).push(fn); },
    querySelectorAll: (sel) => (sel === '[data-stage-col]' ? cols() : []),
    scrollTo: (opts) => { scrolls.push(opts); host.scrollLeft = opts.left; },
  };
  // The chips are built with DOM calls (no innerHTML): a created element keeps its attributes, text and children.
  const created = (tag) => ({
    tag, attrs: {}, children: [], className: '', textContent: '', offsetLeft: 0, offsetWidth: 80,
    setAttribute(k, v) { this.attrs[k] = String(v); },
    getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; },
    appendChild(c) { this.children.push(c); return c; },
    focus(opts) {
      focused.push({ stage: JSON.parse(this.attrs['data-args'])[0], preventScroll: !!(opts && opts.preventScroll) });
    },
  });
  const focused = [];
  document.createElement = created;
  const chips = {
    kids: [], scrollLeft: 0, clientWidth: 358,
    replaceChildren(...kids) { this.kids = kids; },
    querySelectorAll: () => chips.kids,
    contains: (el) => chips.kids.includes(el),
    scrollTo() {},
  };
  // Each chip as {stage, pressed, label, count}.
  const chipState = () => chips.kids.map((c) => ({
    stage: JSON.parse(c.getAttribute('data-args'))[0], pressed: c.getAttribute('aria-pressed'),
    action: c.getAttribute('data-action'), cls: c.className,
    label: c.children[0].textContent.trim(), count: c.children[0].children[0].textContent,
  }));
  const pressed = () => chipState().filter((c) => c.pressed === 'true').map((c) => c.stage);
  const els = {
    'work-board': host, 'work-stage-chips': chips,
    'work-board-error': { textContent: '', classList: { toggle() {} } },
  };
  document.getElementById = (id) => els[id] || null;
  real('actionKey');
  routes = {
    'GET /api/work/board': [200, {
      columns: [
        { stage: 'next', column: 'next', label: 'Up next', color: 'blue', entries: 'up_next' },
        { stage: 'queued', column: 'queued', label: 'Queued', color: 'gray', entries: 'queued' },
        { stage: 'running', column: 'running', label: 'Running', color: 'yellow', entries: 'running' },
        { stage: 'done', column: 'done', label: 'Done today', color: 'green', entries: 'done_today' },
        { stage: 'human', column: 'done', label: 'Human only', color: 'purple', entries: 'human' },
      ],
      up_next: [{ number: 5, title: 'Five', rank: 1, actions: [],
        start: { label: 'Develop', handler: 'start_agent', handler_args: { role: 'developer' } } }],
      queued: [], running: [], other_runs: [{ run_id: 9, role: 'planner' }], done_today: [{ number: 6, title: 'Six' }],
      human: [{ number: 7, title: 'Seven' }], agents: { running: 1, limit: 4 },
    }],
    'GET /api/work/actions': [200, { actions: [] }],
  };
  // A ResizeObserver that records what it observes and lets the test fire it, as the browser does when a column's
  // height changes.
  let fireResize = () => {};
  const observed = [];
  globalThis.ResizeObserver = class {
    constructor(callback) { fireResize = () => callback([]); }
    observe(el) { observed.push(el.getAttribute('data-stage-col')); }
    disconnect() { observed.length = 0; }
  };
  const board = await work('board');
  board.init();
  await board.loadBoard();
  out.chips = chipState();
  out.touchBoard = host.innerHTML;
  out.heightOnLoad = host.style.height;
  // A chip's tap: its stage's column comes on screen and the board takes its height.
  board.showStage('running');
  out.chipScroll = scrolls.slice();
  out.pressedAfterChip = pressed();
  out.heightAfterChip = host.style.height;
  // A swipe: the board's own scroll settles on the last column, and the chip and the height follow it.
  host.scrollLeft = 3 * COL_WIDTH + 10;
  (hostListeners.scroll || []).forEach((fn) => fn({}));
  out.pressedMidSwipe = pressed();
  await new Promise((r) => setTimeout(r, 150));
  out.pressedAfterSwipe = pressed();
  out.heightAfterSwipe = host.style.height;
  // A redraw keeps the stage on screen pressed.
  board.renderBoard();
  out.pressedAfterRedraw = pressed();
  // A redraw rebuilds the chip row: the chip the keyboard is on is focused again (and one nothing is on is not).
  out.focusedWithoutAChip = focused.length;
  document.activeElement = chips.kids[2];
  board.renderBoard();
  out.focusedAfterRedraw = focused.slice();
  document.activeElement = null;
  // Every stage column is observed on the phone layout, and a change of the stage on screen's height (a resize, a
  // status push that patches a running card's line) refits the board without a redraw.
  out.observedOnPhone = observed.slice();
  heights.done = 180;
  fireResize();
  out.heightAfterResize = host.style.height;
  // A message in the columns' place (switching to Mine shows one until its board arrives) is not cut to a stage.
  board.setOwnerFilter('mine');
  out.heightWithMessage = host.style.height;
  out.messageBoard = host.innerHTML;
  board.setOwnerFilter('all');
  await tick(); await tick();
  // 768 px and wider with a mouse: draggable cards, drop targets, the board's own height.
  phone = false;
  touch = false;
  board.renderBoard();
  out.observedOnDesktop = observed.slice();
  out.desktopBoard = host.innerHTML;
  out.desktopHeight = host.style.height;
  // A desktop scroll is no stage change.
  const before = JSON.stringify(chipState());
  host.scrollLeft = 0;
  (hostListeners.scroll || []).forEach((fn) => fn({}));
  await new Promise((r) => setTimeout(r, 150));
  out.desktopScrollChangedChips = JSON.stringify(chipState()) !== before;

  // A tap on a card's button runs that button's action and never opens the card's details; a tap on the card does.
  // The card's markup runs through the shared click dispatcher (agents/actions.js) in a parsed DOM (fake_dom.cjs).
  phone = true;
  touch = true;
  board.renderBoard();
  const { createRequire } = await import('node:module');
  const { Document, clickOn } = createRequire(import.meta.url)(
    path.join(staticDir, '..', '..', '..', 'tests', 'fixtures', 'fake_dom.cjs'));
  let bodyClick = null;
  document.body.addEventListener = (type, fn) => { if (type === 'click') bodyClick = fn; };
  globalThis.runTrackedAction = async (key, label, fn) => {
    try { return { ok: true, message: await fn() }; } catch (e) { return { ok: false, message: e.message }; }
  };
  routes['POST /api/supervisor/queue'] = [201, { queue: [5] }];
  const agentActions = await import(pathToFileURL(path.join(staticDir, 'js', 'pages', 'agents', 'actions.js')).href);
  agentActions.init();
  const selection = await work('selection');
  (await work('actions')).init();
  const dom = new Document();
  dom.body.innerHTML = host.innerHTML;
  dom.body.addEventListener('click', bodyClick);
  const card = dom.body.querySelector('[data-work-card]');
  const queueBtn = card.querySelectorAll('button').find((b) => b.textContent.trim() === 'Queue');
  requests.length = 0;
  clickOn(queueBtn);
  await tick(); await tick();
  out.buttonRequests = requests.map((r) => r.key);
  out.selectedAfterButton = selection.getSelected();
  clickOn(card.querySelector('.text-sm'));
  out.selectedAfterCard = selection.getSelected();
}
process.stdout.write(JSON.stringify(out));
"""
    + NODE_CORE_JS_READER
)


def _run_node(tmp_path: Path, scenario: str, env: dict[str, str] | None = None) -> dict:
    _require_node()
    script = tmp_path / "work_page.mjs"
    script.write_text(_HARNESS, encoding="utf-8")
    proc = subprocess.run(
        ["node", str(script), str(_STATIC), scenario],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        env={**os.environ, **(env or {})},
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def _pr_state_env() -> dict[str, str]:
    """The server's PR state keys, for a scenario that must not hard-code them."""
    from sova.work.pr_state import ComputedPRState

    return {"STATE_CONFLICTED": ComputedPRState.CONFLICTED.value, "STATE_DRAFT": ComputedPRState.DRAFT.value}


class TestCardFacts:
    """A card's facts sit in fixed places: a label at the left, its value at the right edge, one fact per row."""

    def test_a_spec_card_names_the_size_the_open_questions_and_the_develop_model(self, tmp_path: Path) -> None:
        body = _run_node(tmp_path, "card-facts")["specFull"]

        assert 'class="sova-work-facts"' in body
        assert '<span class="sova-work-fact-label">Complexity</span>' in body
        assert 'class="px-1.5 rounded badge-token-complex">complexities:complex</span>' in body
        assert '<span class="sova-work-fact-label">Open questions</span>' in body
        assert '<span class="text-accent-peach">2 of 3 unanswered</span>' in body, "two of three still unanswered"
        assert '<span class="sova-work-fact-label">Develop model</span>' in body
        assert ">claude-opus-x</span>" in body, "the ID the model runs as, not the short name"
        assert '<div class="sova-work-fact-note">Picked by issue size (complex)</div>' in body

    def test_a_spec_card_shows_the_registry_s_own_label_and_badge_for_its_size(self, tmp_path: Path) -> None:
        """The real registry and core/colors.js, not stubs: a complexity reads as every other page shows it."""
        from sova.work.display import COMPLEXITIES, display_payload

        env = {"SOVA_DISPLAY_JSON": json.dumps(display_payload())}
        body = _run_node(tmp_path, "card-facts-registry", env)["spec"]

        label = COMPLEXITIES["complex"].label
        color = COMPLEXITIES["complex"].color
        assert f'class="px-1.5 rounded bg-accent-{color}/20 text-accent-{color}">{label}</span>' in body
        assert "undefined" not in body

    def test_answered_and_absent_questions_are_told_apart(self, tmp_path: Path) -> None:
        out = _run_node(tmp_path, "card-facts")

        assert "<span>0 of 2 unanswered</span>" in out["specAnswered"], "every question answered: no warning color"
        assert "text-accent-peach" not in out["specAnswered"].split("sova-work-facts")[1]
        assert '<span class="sova-work-fact-value">No questions</span>' in out["specNoQuestions"]
        assert "Develop model" not in out["specAnswered"], "an unread model is left out, not shown empty"
        assert ">Provider default</span>" in out["specNoQuestions"], "no model set anywhere: the provider picks"

    def test_a_fact_the_server_could_not_read_is_left_out(self, tmp_path: Path) -> None:
        out = _run_node(tmp_path, "card-facts")

        for key in ("specUnread", "specMissing", "failedRunHasNoFacts"):
            assert "sova-work-fact" not in out[key], key

    def test_an_unknown_unanswered_count_shows_the_total_alone(self, tmp_path: Path) -> None:
        """Null is unknown, never a confident "0 of 3"."""
        body = _run_node(tmp_path, "card-facts")["specUnknownUnanswered"]

        label = '<span class="sova-work-fact-label">Open questions</span>'
        assert label + '<span class="sova-work-fact-value">3</span>' in body
        assert " of 3" not in body

    def test_the_facts_that_were_read_show_beside_one_that_was_not(self, tmp_path: Path) -> None:
        body = _run_node(tmp_path, "card-facts")["specPartial"]

        assert "Complexity" in body
        assert ">claude-opus-x</span>" in body
        assert "Open questions" not in body, "an unread spec leaves only its own row out"

    def test_spec_facts_are_escaped(self, tmp_path: Path) -> None:
        body = _run_node(tmp_path, "card-facts")["specHostile"]

        assert "<img" not in body
        assert "<b>" not in body
        assert "<i>" not in body

    def test_a_running_cards_timers_are_one_fact_each(self, tmp_path: Path) -> None:
        """A sentence of timers changed width with every tick and re-wrapped; a label and a value do not."""
        out = _run_node(tmp_path, "card-facts")
        body = out["running"]

        for label, value in (
            ("Running", "live:65"),
            ("Cost so far", "$1.50"),
        ):
            assert (
                f'<span class="sova-work-fact-label">{label}</span><span class="sova-work-fact-value">{value}</span>'
                in body
            )
        assert '<div class="contents" data-run-activity="77">' in body, "the pushed timers join the same grid"
        assert "data-run-activity" not in out["runningBare"]
        assert "flex-wrap" not in body.split("sova-work-facts")[1], "no row of the facts wraps"

    def test_a_chip_is_never_wider_than_its_card(self, tmp_path: Path) -> None:
        body = _run_node(tmp_path, "card-facts")["longChip"]

        assert 'max-w-full truncate bg-surface-hover text-gray-400">A very long milestone name</span>' in body
        assert body.count("max-w-full truncate") == 2, "the state pill too"
        assert "whitespace-nowrap" not in body

    def test_the_card_styles_keep_everything_inside(self) -> None:
        css = (_STATIC / "style.css").read_text(encoding="utf-8")

        card = _css_declarations(css, ".sova-work-card > *")
        assert (card["min-width"], card["max-width"]) == ("0", "100%")
        elapsed = _css_declarations(css, ".sova-status-elapsed")
        assert (elapsed["font-variant-numeric"], elapsed["white-space"]) == ("tabular-nums", "nowrap")
        facts = _css_declarations(css, ".sova-work-facts")
        assert facts["grid-template-columns"] == "repeat(auto-fill, minmax(min(100%, 9.5rem), 1fr))", (
            "columns follow the card's width alone"
        )

    def test_the_cards_right_note_clips_instead_of_covering_the_ref(self) -> None:
        source = (_STATIC / "js" / "pages" / "work" / "board.js").read_text(encoding="utf-8")

        assert "ml-auto flex items-center justify-end gap-1.5 text-xs text-gray-500 min-w-0 overflow-hidden" in source


class TestBoardSections:
    """In review and Interactive sit under Needs you on a desktop (five columns fit the window) and are stages of
    their own on a phone."""

    def test_at_desktop_width_in_review_and_interactive_are_sections_of_needs_you(self, tmp_path: Path) -> None:
        out = _run_node(tmp_path, "board-sections")

        assert out["desktopColumns"] == ["running", "needs"]
        assert out["desktopChips"] == ["running", "needs"]
        needs = out["desktopBoard"].split('data-stage-col="needs"', 1)[1]
        section = needs.split('data-stage-section="review"', 1)[1]
        assert needs.index("#12") < needs.index('data-stage-section="review"'), "its cards come under the column's own"
        open_part, toggle, rest = section.partition("work-toggle-group")
        assert "In review" in open_part
        assert "#11" in open_part, "an open section shows its cards with no toggle to click"
        assert toggle, "the collapsed group stays"
        interactive = open_part.split('data-stage-section="interactive"', 1)[1]
        assert "#15" in interactive, "Interactive is open too, after In review"
        assert "Human only" in rest, "after the sections"
        assert "Not sorted" not in out["desktopBoard"], "a stage the server gives no column is not drawn"
        assert "#13" not in out["desktopBoard"], "and stays collapsed"
        assert "#14" not in out["desktopBoard"], "a stage with no column draws nothing"

    def test_on_a_phone_in_review_and_interactive_are_stages_of_their_own(self, tmp_path: Path) -> None:
        """Crossing 768 px redraws the board through the media query's change listener, both ways."""
        out = _run_node(tmp_path, "board-sections")

        assert out["phoneColumns"] == ["running", "review", "needs", "interactive"]
        assert out["phoneChips"] == ["running", "review", "needs", "interactive"]
        assert "data-stage-section" not in out["phoneBoard"]
        assert out["backToDesktopColumns"] == ["running", "needs"]
        assert 'data-stage-section="review"' in out["backToDesktopBoard"]

    def test_a_section_card_is_drawn_once_in_either_layout(self, tmp_path: Path) -> None:
        out = _run_node(tmp_path, "board-sections")

        for key in ("desktopBoard", "phoneBoard", "backToDesktopBoard"):
            assert out[key].count("#11<") == 1, key
            assert out[key].count("#15<") == 1, key

    def test_the_board_track_fits_five_columns_on_a_desktop(self) -> None:
        css = (_STATIC / "style.css").read_text(encoding="utf-8")

        assert _css_declarations(css, ".sova-work-track")["grid-auto-columns"] == "minmax(11rem, 1fr)"


class TestStartRunsTheAgentTheStageNeeds:
    """Start, Start now and a failed card's button run the issue's `start` action, not always a developer (#1418)."""

    def test_start_is_named_for_and_runs_the_stages_agent(self, tmp_path: Path) -> None:
        out = _run_node(tmp_path, "card-start")

        triaged = out["nextTriaged"]
        assert "Research</button>" in triaged["buttons"]
        assert 'data-args="[1418,&quot;researcher&quot;,&quot;&quot;]"' in triaged["buttons"]
        assert triaged["covers"] == ["start_agent:researcher"]
        assert "Develop now</button>" in out["queuedResearched"]["buttons"]

    def test_the_copy_button_is_disabled_while_the_card_has_a_pending_action(self, tmp_path: Path) -> None:
        out = _run_node(tmp_path, "card-start")

        def copy_tag(buttons: str) -> str:
            return buttons[: buttons.index("Copy starting prompt</button>")].rsplit("<button", 1)[1]

        assert " disabled" not in copy_tag(out["copyIdle"])
        assert " disabled" in copy_tag(out["copyPending"])

    def test_a_failed_action_with_a_fix_shows_its_button(self, tmp_path: Path) -> None:
        """A failed rebase's card offers the action that fixes it, and only that card does."""
        out = _run_node(tmp_path, "card-start")

        assert "Retry rebase</button>" in out["failedWithFix"]
        assert "work-run-action" in out["failedWithFix"]
        assert "Retry rebase" not in out["otherCard"]

    def test_a_card_with_no_run_for_its_state_has_no_start(self, tmp_path: Path) -> None:
        out = _run_node(tmp_path, "card-start")

        assert "work-start" not in out["nextNoStart"]["buttons"]
        assert "Queue</button>" in out["nextNoStart"]["buttons"]

    def test_a_failed_run_of_the_wrong_agent_offers_the_right_one_instead_of_retry(self, tmp_path: Path) -> None:
        out = _run_node(tmp_path, "card-start")

        refused = out["failedRefused"]
        assert "Research</button>" in refused["buttons"]
        assert "Retry" not in refused["buttons"]
        assert "View log" in refused["buttons"]
        assert sorted(refused["covers"]) == ["start_agent:developer", "start_agent:researcher"]

    def test_a_failed_run_of_the_right_agent_still_offers_retry(self, tmp_path: Path) -> None:
        out = _run_node(tmp_path, "card-start")

        assert "Retry</button>" in out["failedSame"]["buttons"]
        assert "work-start" not in out["failedSame"]["buttons"]

    def test_with_the_right_agent_withheld_retry_shows_only_where_the_state_accepts_it(self, tmp_path: Path) -> None:
        out = _run_node(tmp_path, "card-start")

        refused = out["failedWithheld"]
        assert "Retry" not in refused["buttons"]
        assert "View log" in refused["buttons"]
        assert refused["covers"] == []
        assert "Retry</button>" in out["failedWithheldAccepted"]["buttons"]
        assert out["failedWithheldAccepted"]["covers"] == ["start_agent:developer"]

    def test_a_long_reason_wraps_inside_the_card(self, tmp_path: Path) -> None:
        body = _run_node(tmp_path, "card-start")["longReason"]

        assert "PR no longer open, issue still labeled in review" in body
        assert "break-words" in body
        assert "whitespace-nowrap" not in body

    def test_a_rebase_run_has_its_log_without_an_unavailable_stop_button(self, tmp_path: Path) -> None:
        buttons = _run_node(tmp_path, "card-start")["rebaseRunning"]

        assert "View log" in buttons
        assert "Stop" not in buttons

    def test_a_spec_card_links_under_the_project_prefix_in_hub_mode(self, tmp_path: Path) -> None:
        """The Read spec link goes through pageUrl(), so a hub page links to its own project's spec (#1620)."""
        out = _run_node(tmp_path, "card-start")

        assert 'href="/spec/1620"' in out["specLinkSingle"]
        assert 'href="/p/proj-1/spec/1620"' in out["specLinkHub"]


class TestPrOnlyCards:
    """A PR with no issue opens the drawer like an issue does, and In review cards offer Address PR."""

    def test_a_pr_with_no_issue_selects_by_its_pr_and_opens_a_pr_drawer(self, tmp_path: Path) -> None:
        out = _run_node(tmp_path, "pr-card")

        assert out["key"] == "pr:1495"
        assert 'data-action="work-select" data-args="[&quot;pr:1495&quot;]"' in out["boardHtml"]
        assert 'role="button"' in out["boardHtml"]
        assert out["selected"] == "pr:1495"
        assert out["selectedAgain"] is True, "a second click on the card toggles it off through isSelected()"
        assert out["drawerOpen"] is True
        drawer = out["drawerHtml"]
        assert "PR #1495" in drawer
        assert "A PR with no issue" in drawer
        assert "https://github.com/o/r/pull/1495" in drawer, "the header links the PR when there is no issue URL"
        for issue_only in ("Priority", "Waits for", "Unblocks", "Milestone", "Context"):
            assert issue_only not in drawer, issue_only

    def test_review_cards_offer_address_pr_through_the_server_action_or_the_command(self, tmp_path: Path) -> None:
        out = _run_node(tmp_path, "pr-card")

        assert "Review</button>" in out["reviewButtons"]
        assert "Address PR</button>" in out["reviewButtons"]
        assert 'data-action="work-run-action"' in out["reviewButtons"], "the work item's own action when it has one"
        assert "run_command:address-pr" in out["reviewCovers"], "so the drawer does not list it twice"
        assert 'data-action="work-address" data-args="[7,70]"' in out["fallbackButtons"]

    @pytest.mark.parametrize(
        ("wanted", "selected", "found"),
        [("7", 7, True), ("pr:44", "pr:44", True), ("99", None, False), ("pr:99", None, False), ("abc", None, False)],
    )
    def test_a_card_link_selects_the_real_card_with_that_key_and_toasts_only_for_a_missing_one(
        self, tmp_path: Path, wanted: str, selected: object, found: bool
    ) -> None:
        """The key the feed sends (an issue number, or ``pr:N``) must equal the key a rendered card carries in its
        ``data-args``: a mismatch of type or form would turn every link into the "not on the board" toast."""
        case = _run_node(tmp_path, "linked-card")["cases"][wanted]

        assert case["selected"] == selected
        assert case["toasts"] == (0 if found else 1)
        assert case["scrolled"] == (1 if found else 0)
        # A card that is not on the board narrows the run history to the item (the link carries no `number`).
        assert case["missing"] == ([] if found or wanted == "abc" else ["99"])
        # Applied once and the parameter dropped, but only that one: the rest of the query stays.
        assert case["replaced"] == ["/work?number=3"]

    def test_the_fallback_address_pr_needs_an_unresolved_review_thread(self, tmp_path: Path) -> None:
        """A click spends a full agent run, so a PR with every thread resolved (or none) is not offered one."""
        out = _run_node(tmp_path, "pr-card")

        assert "Address PR" not in out["resolvedButtons"]
        assert "Address PR" not in out["noThreadsButtons"]
        assert "run_command:address-pr" not in out["resolvedCovers"], "so the drawer can still list a server action"


class TestBoardOwnerFilter:
    def test_mine_shows_the_jira_assignee_and_github_pr_author_with_avatars(self, tmp_path: Path) -> None:
        out = _run_node(tmp_path, "owner-filter")

        assert "Unrelated" in out["allHtml"]
        assert "Assigned Jira issue" in out["mineHtml"]
        assert "ARVAC-42" in out["mineHtml"]
        assert "My PR" in out["mineHtml"]
        assert "avatars.githubusercontent.com/dsova" in out["mineHtml"]
        assert "Unrelated" not in out["mineHtml"]
        assert "owner=mine" in out["mineRequest"]

    def test_filter_change_during_first_load_and_failed_refresh_never_mislabels_cards(self, tmp_path: Path) -> None:
        out = _run_node(tmp_path, "owner-filter-race")

        assert "Mine only" in out["mineHtml"]
        assert "All only" not in out["mineHtml"]
        assert "Loading all work" in out["loadingHtml"]
        assert "Mine only" not in out["afterFailure"]
        assert "offline" in out["error"]


class TestDrawerHoldsARedrawWhileThePriorityPickerIsBusy:
    def test_a_board_refresh_waits_for_an_open_picker_and_lands_when_it_is_idle(self, tmp_path: Path) -> None:
        out = _run_node(tmp_path, "drawer-redraw")

        assert out["drawnFirst"] is True
        assert out["heldWrites"] == 0, "a refresh must not replace a picker whose menu is open or save is running"
        assert out["heldHtmlKept"] is True
        assert out["idleRedrawn"] is True, "an idle picker lets the refreshed board redraw the drawer"


class TestDrawerLaunchesByMode:
    async def test_each_mode_offers_its_own_buttons(self, tmp_path: Path) -> None:
        def item(number: int, mode: str, **extra: object) -> dict:
            state = str(extra.pop("state", "triaged"))
            primary, _ = get_actions(WorkItemState(state), issue_number=str(number), pr_number=None)
            return _item(number, state, mode=mode, primary_action=primary, **extra)

        failed = {"id": 5, "role": "developer", "status": "failed"}
        items = [
            item(1, "interactive"),
            item(2, "blocked"),
            item(3, "autonomous"),
            item(4, "unclassified"),
            item(5, "interactive", last_run=failed),
            item(6, "blocked", last_run=failed),
            item(7, "interactive", state="in_progress"),
            item(8, "interactive", state="in_progress", last_run=failed),
            item(9, "blocked", state="in_progress", last_run=failed),
            item(10, "interactive", state="spec_review", last_run=failed),
            item(11, "blocked", state="spec_review", last_run=failed),
            item(12, "autonomous", state="spec_review", last_run=failed),
        ]
        payload = await _build(items, [_task(n) for n in range(1, 13)])
        env = {"BOARD_JSON": json.dumps(payload), "NUMBERS": json.dumps(list(range(1, 13)))}

        out = _run_node(tmp_path, "drawer-modes", env)

        launches = ("Research</button>", "Develop</button>", "Resume</button>")
        for number in ("1", "2", "5", "6", "7", "8", "9"):
            assert not any(label in out[number] for label in launches), number
        for number in ("10", "11"):
            assert "Approve and start" not in out[number], number
            assert "Read spec</a>" in out[number], number
        assert "Approve and start" in out["12"]
        for number in ("1", "5", "7", "8", "10"):
            assert out[number].count("No prompt is prepared.") == 1, number
        assert "sova-work-drawer-actions" not in out["2"], "no empty action area on a blocked issue"
        assert "It is on hold, or it waits for something" in out["2"], "no open dependency to name"
        assert "Research</button>" in out["3"]
        assert "Research</button>" in out["4"]
        assert "Triage</button>" in out["4"]
        for number in ("5", "6"):
            assert "Retry" not in out[number], "a triaged issue refuses the developer that failed on it"
            assert "View log</button>" in out[number], number
        assert "Retry" not in out["8"], "an interactive issue is not retried from its card"
        assert "Retry</button>" in out["9"], "an in-progress issue accepts the developer again"


class TestBlockerNote:
    async def test_the_card_and_the_drawer_name_what_an_interactive_issue_waits_for(self, tmp_path: Path) -> None:
        reasons = [{"source": "label", "value": "agent:interactive-recommended"}]
        items = [
            _item(1, "triaged", mode="blocked", label_mode="interactive", reasons=reasons, blocked_by=[12, 15]),
            _item(2, "triaged", mode="interactive", reasons=reasons),
        ]
        payload = await _build(items, [_task(1), _task(2)])
        env = {"BOARD_JSON": json.dumps(payload), "NUMBERS": "[1, 2]"}

        out = _run_node(tmp_path, "drawer-modes", env)

        assert out["board"].count("Work waits for") == 1
        assert ">Work waits for #12, #15</span>" in out["board"]
        assert "Agents skip it: agent:interactive-recommended. Work waits for #12, #15." in out["1"]
        assert "Work waits for" not in out["2"], "nothing open blocks it any more"
        for number in ("1", "2"):
            assert "Lane</dt>" in out[number]

    async def test_a_blocker_in_another_repository_is_named(self, tmp_path: Path) -> None:
        reasons = [{"source": "graph", "value": "cross-repo blocker other/repo#2"}]
        items = [_item(1, "triaged", mode="blocked", label_mode="interactive", reasons=reasons)]
        env = {"BOARD_JSON": json.dumps(await _build(items, [_task(1)])), "NUMBERS": "[1]"}

        out = _run_node(tmp_path, "drawer-modes", env)

        assert ">Work waits for other/repo#2</span>" in out["board"]
        assert ">other/repo#2</p>" in out["1"]
        assert "Nothing open." not in out["1"]

    async def test_a_waiting_unlabeled_issue_offers_triage_and_an_epic_does_not(self, tmp_path: Path) -> None:
        items = [
            _item(1, "triaged", mode="blocked", label_mode="unclassified", blocked_by=[12]),
            _item(2, "triaged", mode="epic"),
        ]
        payload = await _build(items, [_task(1), _task(2)])
        env = {"BOARD_JSON": json.dumps(payload), "NUMBERS": "[1, 2]"}

        out = _run_node(tmp_path, "drawer-modes", env)

        assert "Agents skip it: unclassified. Work waits for #12." in out["1"]
        assert out["1"].count("Triage</button>") == 1
        assert "Research</button>" not in out["1"], "it still waits"
        assert "Triage</button>" not in out["2"]
        assert "No prompt is prepared" not in out["board"] + out["1"] + out["2"], "neither is an interactive issue"


def _decide(project: Path, name: str, ref: str, question: str = '"Which one?"') -> None:
    path = project / ".claude" / "agent-control" / "decisions" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'---\nref: "{ref}"\nquestion: {question}\nchecked: 2026-12-27\n---\nBody.\n', encoding="utf-8")


def _button_labels(html: str) -> list[str]:
    return re.findall(r"<button\b[^>]*>(?:<span[^>]*></span>)?([^<]*)</button>", html)


class TestDecisionCards:
    """The question a prompt file asks, on its cards and in the drawer, and the line its button copies (#1799)."""

    async def _render(self, tmp_path: Path, items: list[dict]) -> dict:
        numbers = [int(item["issue_number"]) for item in items]
        payload = await _build(items, [_task(n) for n in numbers], project=tmp_path)
        env = {"BOARD_JSON": json.dumps(payload), "NUMBERS": json.dumps(numbers)}
        return _run_node(tmp_path, "drawer-modes", env)

    async def test_an_interactive_card_shows_its_question_or_that_none_is_prepared(self, tmp_path: Path) -> None:
        _decide(tmp_path, "1-q.md", "1")
        items = [_item(1, "triaged", mode="interactive"), _item(2, "triaged", mode="interactive")]

        out = await self._render(tmp_path, items)

        for html in (out["board"], out["1"]):
            assert html.count("Which one?</p>") == 1
            assert html.count("Checked 2026-12-27</p>") == 1
            assert html.count("Copy starting prompt</button>") == 1
        for html in (out["board"], out["2"]):
            assert html.count("No prompt is prepared.") == 1
            assert 'No prompt is prepared. <a href="https://example.test/2"' in html
        assert "No prompt is prepared" not in out["1"]
        assert "Copy starting prompt" not in out["2"]

    async def test_an_unreadable_folder_never_reads_as_no_prompt(self, tmp_path: Path) -> None:
        folder = tmp_path / ".claude" / "agent-control" / "decisions"
        folder.parent.mkdir(parents=True)
        folder.write_text("a file where the folder belongs", encoding="utf-8")

        out = await self._render(tmp_path, [_item(1, "triaged", mode="interactive"), _item(2, "triaged")])

        assert out["board"].count("The prepared prompts could not be read.") == 1
        assert "No prompt is prepared" not in out["board"] + out["1"]
        assert "could not be read" not in out["2"]

    async def test_another_card_keeps_its_buttons_and_gains_the_copy_button_last(self, tmp_path: Path) -> None:
        pr = {"number": 20, "thread_total": 2, "thread_resolved": 0}
        integrate, _ = get_actions(WorkItemState.PR_READY_TO_MERGE, issue_number="2", pr_number=20)
        items = [
            _item(1, "triaged"),
            _item(2, "pr_ready_to_merge", pr_number=20, pr_details=pr, primary_action=integrate),
            _item(3, "pr_sova_changes", pr_number=20, pr_details=pr),
            _item(4, "triaged", mode="human"),
        ]
        before = await self._render(tmp_path, items)
        _decide(tmp_path, "all-q.md", "1, 2, 3, 4")
        after = await self._render(tmp_path, items)

        for number in ("1", "2", "3", "4"):
            header, _, _ = after[number].partition("sova-work-drawer-body")
            plain, _, _ = before[number].partition("sova-work-drawer-body")
            assert _button_labels(header) == [*_button_labels(plain), "Copy starting prompt"], number
            assert "No prompt is prepared" not in before[number], number
        assert integrate is not None
        assert integrate["label"] in _button_labels(after["2"].partition("sova-work-drawer-body")[0])

    async def test_the_question_is_escaped_in_text_and_attributes(self, tmp_path: Path) -> None:
        _decide(tmp_path, "1-q.md", "1", '"<img src=x onerror=alert(1)> \\"a\\" \'b\' `c`\\nd"')

        out = await self._render(tmp_path, [_item(1, "triaged", mode="interactive")])

        escaped = "&lt;img src=x onerror=alert(1)&gt; &quot;a&quot; &#39;b&#39; `c` d"
        for html in (out["board"], out["1"]):
            assert "<img src=x" not in html
            assert f">{escaped}</p>" in html
            assert f'aria-label="Copy starting prompt: {escaped}"' in html

    def test_an_interactive_card_has_an_agent_or_a_verdict_only_on_its_pr(self, tmp_path: Path) -> None:
        out = _run_node(tmp_path, "decision-cards")

        copy = "Copy starting prompt"
        retry = "Retry rebase"  # the fix of the card's failed action
        assert out["buttons"] == [
            ["review:", [copy]],
            ["review:", [retry, "Review", "Address PR", "Rebase", copy]],
            ["needs:merge", [retry, "Integrate", copy]],
            ["needs:review_budget", [retry, "Integrate", copy]],
            ["needs:spec", ["Read spec", copy]],
            ["needs:failed_run", ["View log", copy]],
            ["running:", ["Stop", "View log", copy]],
            ["interactive:", [copy]],
            ["hidden:", ["Unhide", copy]],
            [":", [copy]],
        ]

    def test_a_card_with_a_pr_does_not_ask_for_a_prompt(self, tmp_path: Path) -> None:
        out = _run_node(tmp_path, "decision-cards")

        assert "No prompt is prepared" in out["noPrompt"]
        assert out["noPromptWithPr"] == "", "the conversation is over once it has opened a PR"

    def test_several_questions_are_numbered_like_their_buttons(self, tmp_path: Path) -> None:
        out = _run_node(tmp_path, "decision-cards")

        assert out["two"] == ["Copy starting prompt 1", "Copy starting prompt 2"]
        assert out["twoQuestions"].index(">1. Q?</p>") < out["twoQuestions"].index(">2. R?</p>")

    def test_the_button_copies_the_servers_line_and_answers_on_its_own_card(self, tmp_path: Path) -> None:
        out = _run_node(tmp_path, "decision-cards")

        line = "Read .claude/agent-control/decisions/7-q.md and start from there."
        assert "Q?</p>" in out["otherRun"], "a run no other card shows has its PR's question too"
        assert out["copied"] == [line, line]
        assert out["clicked"]["key"] == "pr:70", "a card of a PR with no issue shows the result itself"
        assert out["clicked"]["message"] == "Copied. Paste it into a new session in this project."
        assert out["clickedWithoutClipboard"]["error"].endswith(line), "a browser that cannot copy still shows the line"
        destination = "a new session in this project is: "
        assert out["clickedRefused"]["error"].endswith(destination + line), "a refused write says where to paste"
        assert out["elsewhere"]["message"] == "Copied. Paste it into a new session in /repo/primary."
        assert "a new session in /repo/primary" in out["elsewhereWithoutClipboard"]["error"]
        assert out["elsewhereWithoutClipboard"]["error"].endswith(line), "the line itself stays the server's text"


class TestWaitingForADecision:
    """A PR whose last address cycle left findings for the user: the card, the drawer and both buttons (#1717)."""

    _URL = "https://github.com/o/r/pull/7#discussion_r991"
    _WAITING = [
        {"finding": "docs/x.md:201: the <b>target</b>", "question": "Widen the scope, or lower it?", "url": _URL},
        {"finding": "a.py:3: the port", "question": "", "url": "javascript:alert(1)"},
    ]

    async def _render(self, tmp_path: Path) -> dict:
        _, secondary = get_actions(WorkItemState.PR_NEEDS_DECISION, issue_number="3", pr_number=7)
        confirm = {"title": "Address this PR again?", "message": "Cycle 3 of 3.", "confirm_text": "Address PR anyway"}
        actions = [{**a, "confirm": confirm} if a["id"] == "address_pr" else a for a in secondary]
        pr = {"number": 7, "url": "https://github.com/o/r/pull/7", "thread_total": 5, "thread_resolved": 3}
        waiting = {"waiting_findings": self._WAITING, "secondary_actions": actions, "pr_number": 7, "pr_details": pr}
        items = [
            {**_item(3, "pr_needs_decision"), **waiting},
            {**_item(4, "pr_needs_decision", mode="interactive"), **waiting},
            {**_item(0, "pr_needs_decision"), **waiting, "issue_number": None, "suitability": None},
        ]
        payload = await _build(items, [_task(3), _task(4)], project=tmp_path)
        env = {"BOARD_JSON": json.dumps(payload), "NUMBERS": json.dumps([3, 4, "pr:7"])}
        return _run_node(tmp_path, "waiting-decision", env)

    @staticmethod
    def _actions(drawer: str) -> list[str]:
        """The labels of the drawer's own buttons, its icon-only close button left out."""
        return [label for label in _button_labels(drawer.partition("sova-work-drawer-body")[0]) if label]

    async def test_the_card_names_how_many_wait_and_the_drawer_lists_each(self, tmp_path: Path) -> None:
        out = await self._render(tmp_path)

        assert out["board"].count("2 findings wait for your decision</span>") == 3
        first, interactive, pr_only = out["board"].split("data-work-card")[1:4]
        assert _button_labels(first) == ["Ask SOVA", "Address PR"]
        ask, address = first.split("<button")[1:]
        assert "sova-btn-primary" in ask
        assert "sova-btn-primary" not in address
        ask_args = re.search(r'data-action="work-ask" data-args="[^"]*"', ask)
        assert ask_args
        assert ask_args[0] in out["3"]
        assert _button_labels(interactive) == ["Ask SOVA", "Address PR"]
        assert "Ask SOVA" not in _button_labels(pr_only)
        header, _, body = out["3"].partition("sova-work-drawer-body")
        assert self._actions(out["3"]) == ["Ask SOVA", "Address PR", "Review PR", "Integrate PR"]
        assert "sova-btn-primary" in header.partition("Ask SOVA")[0].rpartition("<button")[2]
        assert body.count("data-waiting") == 2
        assert ">1. Widen the scope, or lower it?</p>" in body
        assert ">2. The agent gave no question for this finding.</p>" in body
        assert f'href="{self._URL}"' in body
        assert "the &lt;b&gt;target&lt;/b&gt;" in body
        assert "javascript:" not in body

    async def test_an_interactive_pr_keeps_its_actions_and_a_pr_with_no_issue_cannot_ask(self, tmp_path: Path) -> None:
        """A conversation is bound to an issue, and an interactive issue with a PR is a PR like any other."""
        out = await self._render(tmp_path)

        assert self._actions(out["4"]) == ["Ask SOVA", "Address PR", "Review PR", "Integrate PR"]
        assert self._actions(out["pr:7"]) == ["Address PR", "Review PR", "Integrate PR"]

    async def test_address_pr_runs_only_after_its_confirmation(self, tmp_path: Path) -> None:
        out = await self._render(tmp_path)

        (asked,) = out["cancelled"]["confirms"]
        assert asked["message"] == "Cycle 3 of 3."
        assert (asked["opts"]["title"], asked["opts"]["confirmText"]) == ("Address this PR again?", "Address PR anyway")
        assert (out["cancelled"]["posts"], out["cancelled"]["runs"]) == (0, 0)
        command = {"command": "address-pr", "args": {"issue": "3", "pr": 7}}
        assert out["confirmed"] == [["POST /api/agents/command", command]]

    async def test_ask_sova_sends_the_first_question_in_a_bound_conversation(self, tmp_path: Path) -> None:
        out = await self._render(tmp_path)

        question = (
            "PR #7 waits for my decision on 2 findings. What happened, what are my options for each, "
            "and what do you recommend?"
        )
        assert out["asked"]["posts"] == [["POST /api/conversations", {"issue": "3", "message": question}]]
        assert (out["asked"]["open"], out["asked"]["tab"]) == (True, 12)
        assert out["asked"]["run"]["key"] == "issue:3"
        assert out["asked"]["boardReloads"] == 0
        # A refusal shows on the card and opens nothing.
        assert out["refused"]["run"]["error"] == "Two conversations already run"
        assert (out["refused"]["open"], out["refused"]["tab"]) == (False, "activity")


class TestDrawerClosesOnAClickOutside:
    def test_only_a_click_outside_the_drawer_and_its_keep_open_targets_closes_it(self, tmp_path: Path) -> None:
        out = _run_node(tmp_path, "drawer-close")

        assert out["outside"] is None, "a click on the page outside the drawer closes it"
        assert out["closeButton"] is None
        assert out["closeButtonClosed"] is True
        assert out["card"] == 5, "a card click selects instead (the card's own handler toggles)"
        assert out["search"] == 5
        assert out["dialog"] == 5, "a confirm the drawer opened must not close it"
        assert out["logViewer"] == 5, "the log viewer View log opens is part of the drawer's work"
        assert out["toast"] == 5, "a toast's dismiss button must not close the drawer behind it"
        assert out["ariaDialog"] == 5
        assert out["optIn"] == 5, "an overlay marked data-keeps-panel keeps it open"
        assert out["inside"] == 5
        assert out["detached"] == 5, "a target a redraw removed was inside the drawer"
        assert out["pressBeganInside"] == 5, "a text selection released outside is not a click outside"
        assert out["nothingSelected"] is None


def _css_declarations(css: str, selector: str) -> dict[str, str]:
    """The declarations of the one rule with exactly this selector, as a property to value mapping."""
    match = re.search(r"^" + re.escape(selector) + r"\s*\{([^}]*)\}", css, re.MULTILINE)
    assert match, f"no rule for {selector}"
    body = re.sub(r"/\*.*?\*/", "", match.group(1), flags=re.DOTALL)
    pairs = (part.split(":", 1) for part in body.split(";") if ":" in part)
    return {name.strip(): value.strip() for name, value in pairs}


class TestDrawerOverlaysTheBoard:
    def test_the_page_never_narrows_for_the_drawer(self) -> None:
        css = (_STATIC / "style.css").read_text(encoding="utf-8")
        selection = (_WORK_JS / "selection.js").read_text(encoding="utf-8")

        assert "sova-work-drawer-open" not in css, "the board keeps its full width; the drawer covers its right side"
        assert "sova-work-drawer-open" not in selection

    @pytest.mark.parametrize("board_first", [False, True], ids=["drawer_first", "board_first"])
    def test_selecting_a_card_the_drawer_covers_scrolls_the_board_until_it_is_clear(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, board_first: bool
    ) -> None:
        if board_first:
            monkeypatch.setenv("REVEAL_BOARD_FIRST", "1")
        out = _run_node(tmp_path, "drawer-reveal")

        assert out["covered"] == [{"left": 1428 - (1090 - 16), "behavior": "smooth"}], (
            "the reveal measures the redrawn column card, not a chain node with the same key ahead of it, "
            "whichever of the drawer and the board registered its listener first"
        )
        assert out["coveredOrder"] == ["render", "scroll"], (
            "the reveal waits for the board's redraw of the selection, whichever listener was registered first"
        )
        assert out["reload"] == [], "a reload redraws the cards but the selection was already revealed"
        assert out["reloadScrollLeft"] == 354, "a redraw mid-animation restores the scroll's target, not its progress"
        assert out["scrollAfter_wheel"] == 200, "the user taking the scroll over releases the hold"
        assert out["scrollAfter_scrollend"] == 200, "the end of the animation releases the hold"
        assert out["lateCard"] == [], "a card that appears at a later reload does not scroll the board by itself"
        assert out["clear"] == [], "a card left of the drawer stays where it is"
        assert out["prOnly"] == [{"left": 1150 - (1090 - 16), "behavior": "smooth"}], "a PR card selects by pr:N"
        assert out["reducedMotion"] == [{"left": 354, "behavior": "auto"}]
        assert out["atEnd"] == [{"left": 354, "behavior": "smooth"}], (
            "the drawer adds scroll room, so a card at the end of the columns is still cleared"
        )
        assert out["nearEnd"] == [{"left": 100, "behavior": "smooth"}], "the scroll is capped to the room left"
        assert out["roomUsed"] == [], "a board scrolled to its very end has nothing left to animate"
        assert out["roomWhileOpen"] is True
        assert out["drawerCoversBoard"] == [], "no room beside a drawer covering the board: nothing to scroll to"
        assert out["deselected"] == []
        assert out["roomAfterClose"] is False, "the scroll room goes with the drawer"

    def test_the_board_track_carries_the_drawers_scroll_room_without_reflowing_its_columns(self) -> None:
        css = (_STATIC / "style.css").read_text(encoding="utf-8")
        board = (_WORK_JS / "board.js").read_text(encoding="utf-8")

        assert 'class="sova-work-track"' in board, "the columns live in a track the spacer can extend"
        track = _css_declarations(css, ".sova-work-track")
        assert track["display"] == "grid" and track["position"] == "relative"
        assert track["width"] == "fit-content" and track["min-width"] == "100%", (
            "sized to its columns when they overflow, so the spacer's left: 100% lands past the last one"
        )
        spacer = _css_declarations(css, ".sova-work-board-room .sova-work-track::after")
        assert spacer["position"] == "absolute" and spacer["left"] == "100%", "past the track's end, out of its flow"

    def test_no_rule_pads_or_resizes_anything_for_the_open_drawer(self) -> None:
        """Opening the drawer changes no element's size or position outside it: it covers the header and the search
        row as it covers the board. No rule may reach the open drawer from outside it (a `body:has(...)`, a sibling
        or a state qualifier on another element) and set a layout property, whatever the value or wrapper."""
        css = (_STATIC / "style.css").read_text(encoding="utf-8")
        layout = re.compile(
            r"^(padding|margin|width|min-width|max-width|position|inset|top|left|right|bottom|transform)"
        )  # noqa: E501 (one property list)

        outside_rules = []
        for match in re.finditer(r"([^{}]+)\{([^{}]*)\}", css):
            selector = match.group(1).strip().rsplit("*/", 1)[-1].strip()
            outside = [
                part.strip()
                for part in re.split(r",(?![^()]*\))", selector)
                if "sova-work-drawer" in part and not part.strip().startswith(".sova-work-drawer")
            ]
            if outside:
                outside_rules.append((match.start(), outside, match.group(2)))

        for start, parts, body in outside_rules:
            props = [decl.split(":", 1)[0].strip() for decl in body.split(";") if ":" in decl]
            assert not [prop for prop in props if layout.match(prop)], f"{parts} sets {props} for the open drawer"
            depth = css[:start].count("{") - css[:start].count("}")
            assert depth == 0, f"{parts} sits inside an at-rule (media query), so it resizes the page at some widths"
        assert not re.search(r"padding-right[^;}]*27rem", css)

    def test_the_drawer_body_never_scrolls_sideways_and_its_tooltips_stay_inside_it(self) -> None:
        css = (_STATIC / "style.css").read_text(encoding="utf-8")
        drawer = (_WORK_JS / "drawer.js").read_text(encoding="utf-8")

        assert "sova-work-drawer-body" in drawer
        body = _css_declarations(css, ".sova-work-drawer-body")
        assert body["overflow-x"] == "hidden"
        assert body["overflow-y"] == "auto"
        start = _css_declarations(css, ".sova-work-drawer-body [data-tooltip]:not([data-tooltip-pos])::after")
        assert start["left"] == "0", "a tooltip grows rightward from the element's left edge by default"
        assert start["transform"] == "none"
        assert start["white-space"] == "normal" and start["max-width"] == "13rem", "a bubble wraps inside the body"
        end = _css_declarations(css, ".sova-work-drawer-body [data-tooltip-end]:not([data-tooltip-pos])::after")
        assert end == {"left": "auto", "right": "0"}, "a right-hand pill grows its tooltip leftward"

    def test_a_pr_flag_repeating_the_state_tag_beside_it_is_left_out(self, tmp_path: Path) -> None:
        out = _run_node(tmp_path, "card-start", env=_pr_state_env())

        assert out["flagsAll"].count(">Conflicts<") == 1
        assert ">Draft<" in out["flagsAll"]
        assert ">Conflicts<" not in out["flagsBesideStateTag"], "the drawer's Conflicts state tag already says it"
        assert ">Draft<" in out["flagsBesideStateTag"]
        assert ">Behind base<" in out["flagsBesideStateTag"], "no PR state repeats a base that moved on"
        assert ">Conflicts<" in out["flagsBesideOtherState"], "the flag stays when the state tag says something else"
        assert ">Draft<" not in out["flagsBesideDraftState"], "the drawer's Draft state tag already says it"
        assert ">Conflicts<" in out["flagsBesideDraftState"]

    def test_the_server_emits_the_state_key_the_duplicate_is_matched_on(self) -> None:
        from sova.dashboard.services.work_board_service import _pr_summary
        from sova.work.pr_state import ComputedPRState

        for state in (ComputedPRState.CONFLICTED, ComputedPRState.DRAFT):
            summary = _pr_summary({"pr_details": {"number": 3, "computed_state": state.value, "state_label": "x"}})
            assert summary is not None
            assert summary["state"] == state.value, "the board payload carries the state key, not only its label"

    def test_the_pr_row_flags_anchor_their_tooltips_at_their_right_edge(self, tmp_path: Path) -> None:
        out = _run_node(tmp_path, "card-start", env=_pr_state_env())

        assert out["flagsAll"].count("data-tooltip-end") == 0, "a board card has no use for the drawer's anchoring"
        assert out["flagsBesideStateTag"].count("data-tooltip-end") == 1, "the drawer's Behind base carries a tooltip"
        assert "data-tooltip-end" not in out["prPill"], "the first pill grows its tooltip rightward from its left edge"


class TestDrawerOffBoardEntryStaysCurrent:
    def test_the_search_entry_is_dropped_or_refreshed_instead_of_outliving_its_state(self, tmp_path: Path) -> None:
        out = _run_node(tmp_path, "drawer-offboard")

        assert out["shownWhileSelected"] is True
        assert out["droppedOnOtherSelection"] is True, "another selection clears it"
        assert out["chainShownInstead"] is True, "and the chain's own record takes over, not an empty drawer"
        assert out["droppedWhenBoardShowsIt"] is True, "a column of the board is authoritative"
        assert out["boardEntryShownInstead"] is True, "and its board entry is what the drawer shows"
        assert out["refreshedFromSearch"] is True, "an issue only a chain shows is re-read on a board reload"
        assert out["droppedWhenSearchNoLongerReturnsIt"] is True
        assert out["chainShownAfterSearchDrops"] is True, "what the board still knows of it is drawn"

    def test_a_priority_saved_for_the_searched_issue_updates_its_entry(self, tmp_path: Path) -> None:
        out = _run_node(tmp_path, "drawer-offboard")

        assert out["savedPriorityReachesTheEntry"] == "low"
        assert out["savedPriorityOfAnotherIssueIgnored"] is None


@pytest.fixture(scope="module")
def assignee_out(tmp_path_factory: pytest.TempPathFactory) -> dict:
    return _run_node(tmp_path_factory.mktemp("assignee"), "drawer-assignee")


class TestDrawerAssignee:
    def test_the_menu_offers_me_first_then_nobody_then_the_projects_people(self, assignee_out: dict) -> None:
        assert assignee_out["unassigned"] == {"text": "Unassigned", "avatars": [], "error": ""}
        assert assignee_out["choices"] == ["Octo-Me you", "Unassigned", "octo-other"], (
            "one entry per login, whatever its case"
        )

    def test_picking_me_saves_it_and_shows_my_avatar(self, assignee_out: dict) -> None:
        assert assignee_out["sent"] == [["PUT /api/issues/1/assignee", {"assignee": "Octo-Me"}]]
        assert assignee_out["saving"] == {"text": "Saving...", "disabled": True}
        assert assignee_out["assigned"]["text"] == "Octo-Me"
        assert assignee_out["assigned"]["avatars"] == ["https://avatars.githubusercontent.com/Octo-Me?size=32"]

    def test_a_refused_change_returns_to_the_stored_person_and_its_reason_survives_a_redraw(
        self, assignee_out: dict
    ) -> None:
        for state in (assignee_out["refused"], assignee_out["refusedAfterReload"]):
            assert state["text"] == "Octo-Me"
            assert state["error"] == "GitHub did not assign #1"

    def test_reopening_the_drawer_forgets_an_earlier_refusal(self, assignee_out: dict) -> None:
        assert assignee_out["refusedAfterReopen"]["error"] == ""

    def test_unassigned_clears_the_assignee(self, assignee_out: dict) -> None:
        assert assignee_out["clearedBody"] == {"assignee": ""}
        assert assignee_out["cleared"] == {"text": "Unassigned", "avatars": [], "error": ""}

    def test_several_assignees_show_together_as_the_current_choice(self, assignee_out: dict) -> None:
        assert len(assignee_out["several"]["avatars"]) == 2
        assert assignee_out["severalChoices"][0] == ["octo-other, third", "true"]
        assert [selected for _text, selected in assignee_out["severalChoices"]].count("true") == 1

    def test_a_jira_issue_offers_the_jira_name_and_no_github_avatar(self, assignee_out: dict) -> None:
        assert assignee_out["jira"]["text"] == "Damian Sova"
        assert assignee_out["jira"]["avatars"] == []

    def test_the_priority_beside_it_saves_through_the_same_picker(self, assignee_out: dict) -> None:
        assert assignee_out["prioritySent"] == ["PUT /api/issues/3/priority", {"priority": "low"}]

    def test_an_issue_with_no_known_assignee_shows_no_picker(self, assignee_out: dict) -> None:
        assert assignee_out["unknownHasPicker"] is False, "unknown must not read as unassigned"


class TestDrawerLabels:
    def test_the_labels_stand_beside_an_edit_button(self, assignee_out: dict) -> None:
        assert assignee_out["labels"] == {
            "chips": ["agent:interactive-recommended", "own"],
            "button": "Edit",
            "name": "Labels of #5: agent:interactive-recommended, own",
            "error": "",
        }
        assert assignee_out["noLabels"]["chips"] == []
        assert assignee_out["noLabels"]["name"] == "Labels of #6: No labels"

    def test_the_menu_checks_the_current_labels_and_keeps_one_the_project_does_not_list(
        self, assignee_out: dict
    ) -> None:
        assert assignee_out["labelMenu"] == [
            ["agent:human-only", "false"],
            ["agent:interactive-recommended", "true"],
            ["agent:ready", "false"],
            ["own", "true"],
        ]
        assert assignee_out["labelMenuTakesSeveral"] == "true"

    def test_the_drawer_shows_the_change_without_a_reload(self, assignee_out: dict) -> None:
        after = assignee_out["labelsAfterReload"]

        assert after["sent"][1] == {"label": "agent:interactive-recommended", "present": False}
        assert after["chips"] == ["own"]

    def test_choosing_a_label_adds_it_and_drops_what_it_replaces(self, assignee_out: dict) -> None:
        added = assignee_out["labelAdded"]

        assert assignee_out["labelSaving"] == "Saving..."
        assert added["sent"] == ["PUT /api/issues/5/labels", {"label": "agent:ready", "present": True}]
        assert added["chips"] == ["agent:ready", "own"]

    def test_choosing_a_current_label_removes_it(self, assignee_out: dict) -> None:
        removed = assignee_out["labelRemoved"]

        assert removed["sent"] == ["PUT /api/issues/5/labels", {"label": "agent:ready", "present": False}]
        assert removed["chips"] == ["own"]

    def test_a_refused_change_keeps_the_labels_and_gives_the_reason(self, assignee_out: dict) -> None:
        assert assignee_out["labelRefused"]["chips"] == ["own"]
        assert assignee_out["labelRefused"]["error"] == "owner/repo has no label 'agent:ready'"

    def test_an_issue_with_unknown_labels_shows_no_picker(self, assignee_out: dict) -> None:
        assert assignee_out["unknownLabelsHavePicker"] is False, "unknown must not read as no labels"


class TestSearchIndexesTheBoardOnce:
    def test_the_results_share_one_board_lookup(self, tmp_path: Path) -> None:
        out = _run_node(tmp_path, "search-index-once")

        assert out["rows"] == 4
        assert out["builds"] == 1, "the board is indexed once per render, then asked for each row"
        assert out["onBoardPill"] is True, "a result the board shows names its column"
        assert out["offBoardNote"] is True, "one it does not show says so"


class TestDrawerEntryChoice:
    def test_a_chain_entry_gives_way_to_the_search_entry_that_carries_the_stage_action(self, tmp_path: Path) -> None:
        out = _run_node(tmp_path, "drawer-entry")

        assert out["boardWins"]["entry"]["start"] == "board", "a board entry stays the first choice"
        assert out["chainReplaced"]["entry"]["start"] == "search"
        assert out["chainReplaced"]["stage"] == "blocked", "the chain's stage is kept"
        assert "start" not in out["chainKeptForOther"]["entry"], "a search entry for another issue is ignored"
        assert out["offBoardAlone"]["entry"]["start"] == "search"
        assert out["nothing"] is None


class TestSearchRetiresStaleAnswers:
    def test_an_edit_drops_the_earlier_results_and_refuses_a_late_reply(self, tmp_path: Path) -> None:
        out = _run_node(tmp_path, "search-input")

        assert out["shown"] is True
        assert out["hiddenOnEdit"] is True, "the old results are not selectable while the new text is pending"
        assert out["selectedAfterEnter"] is None, "Enter cannot open an issue from the earlier search"
        assert out["hiddenAfterLateAnswer"] is True, "a reply to text that has since changed is refused"
        assert "Late answer" not in out["htmlAfterLateAnswer"]

    def test_the_newest_request_wins_when_an_older_reply_lands_after_it(self, tmp_path: Path) -> None:
        out = _run_node(tmp_path, "search-input")

        assert out["raceHidden"] is False
        assert "Newer answer" in out["raceHtml"]
        assert "PROJ-7891" in out["raceHtml"]
        assert "Older answer" not in out["raceHtml"], "two requests in flight: the older reply must not overwrite"

    def test_a_title_from_the_tracker_is_escaped_in_the_results_and_the_pr_drawer(self, tmp_path: Path) -> None:
        search = _run_node(tmp_path, "search-input")
        pr = _run_node(tmp_path, "pr-card")

        assert "&lt;img" in search["hostileResults"]
        assert "<img" not in search["hostileResults"]
        assert "&lt;img" in pr["hostilePrDrawer"]
        assert "<img" not in pr["hostilePrDrawer"]


class TestBoardRefreshUnderNode:
    def test_the_board_reloads_on_socket_events_and_starts_no_timer(self, tmp_path: Path) -> None:
        out = _run_node(tmp_path, "board-socket")

        assert out["subscribers"] == 1
        assert out["afterOpen"] == 1
        assert out["afterReopen"] == 2, "a reconnect catches up"
        assert out["afterChange"] == 3, "work_items_changed reloads the board"
        assert out["afterFeed"] == 3, "an unrelated message does not"
        assert out["afterStepChange"] == 3, "a run moving step does not: the server's rebuilt snapshot says so"
        assert "Since output" in out["activity"], "each push patches the running card's last output"
        assert "42s" in out["activity"]
        assert out["finishedActivity"] == "", "a run the push no longer lists shows nothing"
        assert out["afterActivity"] == 3, "and does not reload the board"
        assert out["afterShown"] == out["afterOpen"], "showing the tab leaves the load to the reopened socket"
        assert out["afterFirstHandoff"] == 3, "the first handoff after an open only records"
        assert out["afterSameHandoff"] == 3, "an identical handoff reloads nothing"
        assert out["afterClockOnlyHandoff"] == 3, "a handoff where only age_seconds moved reloads nothing"
        assert out["afterChangedHandoff"] == 4, "a handoff whose content changed reloads the board"
        assert out["visibilityOnPageHide"] == [{"type": "work_visible", "visible": False}]
        assert out["visibilityOnHiddenReopen"] == [{"type": "work_visible", "visible": False}]
        assert out["visibility"] == [
            {"type": "work_visible", "visible": True},
            {"type": "work_visible", "visible": False},
            {"type": "work_visible", "visible": True},
        ], "open, hidden, shown again; the repeated hidden event sends nothing"
        assert out["visibilityAfterReopen"] == [{"type": "work_visible", "visible": True}]
        assert out["timers"] == []
        assert out["fallbackIsTheHubs"] is True

    def test_the_board_survives_failed_hung_and_overlapping_refreshes(self, tmp_path: Path) -> None:
        out = _run_node(tmp_path, "board-refresh")

        assert "boom" in out["emptyHost"], "with nothing loaded yet, the board shows the failure"
        assert out["emptyError"] == "boom"
        assert out["timeoutError"] == "Loading the board timed out"
        assert out["nextLoadFetched"] == 1, "a hung request ends as a failure and does not block the next load"
        assert "#5" in out["loadedHost"]
        assert out["loadError"] == ""
        assert out["errorHiddenAfterLoad"] is True, "a good load clears the error line"
        assert out["sharedPromise"] is True, "a load asked for while one runs joins it"
        assert out["inFlight"] == 1
        assert out["coalescedFetches"] == 2, "three overlapping asks cost one extra fetch, not two"
        assert "#5" in out["keptHost"], "a failed refresh keeps the last good board on screen"
        assert out["staleError"] == "boom. Showing the last board loaded."

    def test_a_failed_refresh_shows_the_age_of_the_board_and_only_then(self, tmp_path: Path) -> None:
        """Criterion 13 of #1459: the real marker (core/socket.js) shows the age after a failure, never on a fresh
        board.
        """
        out = _run_node(tmp_path, "board-refresh")

        assert out["staleMarkerHiddenAfterLoad"] is True, "a freshly rendered board shows no age marker"
        assert out["lineShownAfterFailure"] is True
        assert out["staleMarkerAfterFailure"]["hidden"] is False
        assert re.fullmatch(r"Updated .+ ago, retrying", out["staleMarkerAfterFailure"]["text"])

    def test_a_failed_load_arms_one_retry_that_a_success_cancels(self, tmp_path: Path) -> None:
        """The marker says "retrying", so a failed load is retried once, not left until the next change message."""
        out = _run_node(tmp_path, "board-refresh")

        assert out["pendingRetriesAfterFirstFailure"] == 1
        assert out["pendingRetriesAfterSecondFailure"] == 1, "at most one retry is pending, however often loads fail"
        assert out["pendingRetriesAfterSuccess"] == 0
        assert out["retryFetched"] == 1, "the retry reloads the board once"
        assert out["pendingRetriesAfterFailedRetry"] == 1, "a retry that fails arms the next one"

    def test_the_only_timers_a_board_load_starts_are_its_request_timeout_and_the_retry(self, tmp_path: Path) -> None:
        out = _run_node(tmp_path, "board-refresh")

        assert out["delays"] == [15000, 30000]

    def test_a_ranking_with_a_failed_refresh_is_named_with_its_age(self, tmp_path: Path) -> None:
        out = _run_node(tmp_path, "board-refresh")

        assert out["graphNotice"] == "The ranking is 6m 40s old: refreshing it from the tracker failed"
        assert out["graphNoticeShown"] is True
        assert out["freshGraphNotice"] == ""

    def test_a_broken_age_marker_does_not_turn_a_rendered_board_into_a_failure(self, tmp_path: Path) -> None:
        out = _run_node(tmp_path, "board-refresh")

        assert out["throwingMarkerError"] == ""
        assert out["missingMarkerError"] == ""
        assert "#5" in out["missingMarkerHost"]


class TestRunsWithNoCard:
    def test_a_running_run_no_card_shows_is_listed_with_what_stop_needs(self) -> None:
        planner = {
            "id": 7,
            "issue_number": "",
            "pr_number": None,
            "role": "planner",
            "status": "running",
            "current_step": "scan_project",
            "elapsed_seconds": 30,
            "started_at": "2026-11-17T10:00:00Z",
        }
        on_card = {"id": 8, "issue_number": "42", "role": "developer", "status": "running", "started_at": "x"}
        paused = {"id": 9, "issue_number": "43", "role": "developer", "status": "paused", "started_at": "y"}
        runs = {"run:7": planner, "issue:": planner, "run:8": on_card, "issue:42": on_card, "run:9": paused}

        others = work_board_service._other_runs(runs, [{"number": 42, "run_id": 8}])

        assert [(r["run_id"], r["issue_number"], r["role"], r["step_name"]) for r in others] == [
            (7, None, "planner", "scan_project")
        ]

    def test_the_running_column_draws_them_with_view_log_and_stop(self) -> None:
        source = (_WORK_JS / "board.js").read_text(encoding="utf-8")
        card = source[source.index("function _otherRunCard(run)") : source.index("function _columnFooter(col)")]

        assert "'work-stop', [run.run_id" in card
        assert "'work-view-log', [run.run_id, 'running']" in card
        assert "_board.other_runs" in source


class TestStartNotice:
    def test_the_board_and_the_launch_modal_show_the_removed_label(self, tmp_path: Path) -> None:
        """A start that removed human-only or needs-spec says so (#1748); any other start says nothing extra."""
        out = _run_node(tmp_path, "start-notice")

        assert out["removed"] == {
            "start": "Started the reviewer agent on #42. Removed human-only from #42",
            "review": "Started the reviewer agent. Removed human-only from #42",
            "address": "Started /address-pr for PR #7. Removed human-only from #42",
            "modal": [["Agent started: #42", "success"], ["Removed human-only from #42", "info"]],
        }
        assert out["plain"] == {
            "start": "Started the reviewer agent on #42",
            "review": "Started the reviewer agent",
            "address": "Started /address-pr for PR #7",
            "modal": [["Agent started: #42", "success"]],
        }


class TestStartWithNoFreeSlot:
    def test_start_queues_the_issue_and_says_so(self, tmp_path: Path) -> None:
        out = _run_node(tmp_path, "start-no-slot")

        assert out["requests"] == ["POST /api/agents/start", "POST /api/supervisor/queue"]
        assert out["queued"] == {"issue_number": 42}
        assert "No free slot" in out["message"]
        assert "#42 is queued at position 2" in out["message"]

    def test_a_start_with_a_free_slot_does_not_queue(self, tmp_path: Path) -> None:
        out = _run_node(tmp_path, "start-no-slot")

        assert out["startedRequests"] == ["POST /api/agents/start"]
        assert out["startedMessage"] == "Started the developer agent on #43"

    def test_any_other_refusal_is_reported_and_does_not_queue(self, tmp_path: Path) -> None:
        out = _run_node(tmp_path, "start-no-slot")

        assert out["otherError"] == "Epic: not for an agent"
        assert out["otherRequests"] == ["POST /api/agents/start"]

    def test_a_state_not_ready_refusal_names_the_agent_and_never_queues(self, tmp_path: Path) -> None:
        out = _run_node(tmp_path, "start-no-slot")

        assert "run the researcher first" in out["notReadyError"]
        assert out["notReadyRequests"] == ["POST /api/agents/start"], "queueing a developer reproduces #1418"

    def test_another_logins_issue_is_never_queued(self, tmp_path: Path) -> None:
        """The supervisor drains the queue as automatic work, which leaves another login's issue alone."""
        out = _run_node(tmp_path, "start-no-slot")

        assert "owned by bob" in out["ownedError"]
        assert out["ownedRequests"] == ["POST /api/agents/start"]

    async def test_the_server_marks_a_full_pool_refusal_with_its_code(self, client: AsyncClient) -> None:
        refused = {"error": "Maximum concurrent agents reached (3)", "code": "no_free_slot", "running": 3}
        with patch("sova.runs.lifecycle.start_agent", AsyncMock(return_value=refused)):
            resp = await client.post("/api/agents/start", json={"issue": "42", "role": "developer"})

        assert resp.status_code == 409
        assert resp.json()["detail"] == {
            "code": "no_free_slot",
            "message": "Maximum concurrent agents reached (3)",
            "running": 3,
        }
        # The page queues the issue instead, so no failure is left on its card.
        assert action_registry.list_actions(None) == []


@pytest.fixture(scope="class")
def action_state(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """The action-state scenario's results, run once for every check in the class."""
    return _run_node(tmp_path_factory.mktemp("action-state"), "action-state")


class TestActionStateHelper:
    def test_an_action_shows_running_then_its_result_and_an_error_stays(self, action_state: dict) -> None:
        out = action_state

        assert out["runningState"] == "running"
        assert out["runningDisabled"] is True
        assert "Rebasing..." in out["runningHtml"]
        assert out["result"] == {"ok": True, "message": "Rebased"}
        assert out["doneState"] == "done"
        assert out["failed"]["ok"] is False
        assert "started outside the dashboard" in out["failedHtml"]
        assert "data-sova-dismiss-action" in out["failedHtml"]

    def test_a_long_failure_shows_its_first_sentence_and_the_rest_behind_details(self, action_state: dict) -> None:
        out = action_state
        first, rest = out["longFailedHtml"].split("<details", 1)

        assert "Could not load the current /address-pr recipe." in first
        assert "packaged recipe" not in first
        assert ">Details</summary>" in rest
        assert "The older copy in this project was not run." in rest
        assert "<details" not in out["failedHtml"], "a one-sentence failure has nothing to hide"

    def test_a_failure_whose_second_sentence_starts_with_an_issue_number_still_splits(self, action_state: dict) -> None:
        out = action_state
        first, rest = out["issueNumberFailedHtml"].split("<details", 1)

        assert "No free slot." in first
        assert "#46" not in first
        assert "#46 is owned by bob" in rest
        assert "<details" not in out["versionFailedHtml"], "a decimal is not a sentence end"

    def test_open_details_stay_open_across_a_redraw_and_the_click_stays_off_the_card(self, action_state: dict) -> None:
        out = action_state

        assert '<details class="mt-0.5">' in out["longFailedHtml"]
        assert '<details class="mt-0.5" open>' in out["reopenedHtml"]
        assert out["detailsClickStopped"] is True

    def test_a_running_server_action_survives_a_reload(self, action_state: dict) -> None:
        out = action_state

        assert out["serverRunning"] is True
        assert "Rebasing..." in out["serverHtml"]
        assert out["prKey"] == "pr:12"

    def test_a_running_server_action_outranks_the_clicks_own_result(self, action_state: dict) -> None:
        out = action_state

        assert out["serverRunningBeatsLocalDone"] is True, "the card stays running while the rebase runs"

    def test_the_later_result_wins_on_the_same_time_basis_and_a_planner_run_has_a_key(self, action_state: dict) -> None:
        out = action_state

        assert out["laterServerResultWins"] == "done", "a lost response's local failure must not outlast the rebase"
        assert out["runKey"] == "run:31"

    def test_one_dismiss_clears_every_failure_on_the_row(self, action_state: dict) -> None:
        out = action_state

        assert out["dismissed"] == ["/api/work/actions/f1", "/api/work/actions/f2"]

    def test_a_success_leaves_the_row_when_its_scheduled_redraw_runs(self, action_state: dict) -> None:
        out = action_state

        assert out["timersLeftBeforeSuccess"] == 0, "earlier successes' redraws must not be mistaken for this one"
        assert "Started" in out["successHtml"]
        assert out["successTimers"] == 1, "the success schedules exactly one redraw"
        assert out["redrawDelay"] >= out["successShowMs"], "the redraw is due once the success has expired"
        assert "Started" in out["shownUntilExpiry"], "the success shows for its full time"
        assert out["redrawsBeforeExpiry"] == 0
        assert out["redrawsAfterExpiry"] == [""], "the scheduled redraw clears the success message"
        assert out["timersLeft"] == 0

    def test_a_pr_only_cards_actions_are_keyed_by_its_pr(self) -> None:
        source = (_WORK_JS / "actions.js").read_text(encoding="utf-8")

        assert "runTrackedAction(actionKey(issue, pr, run), label, fn)" in source
        assert "}, prNumber);" in source
        assert "}, args.pr);" in source

    def test_a_run_with_neither_issue_nor_pr_is_keyed_by_the_run(self) -> None:
        actions = (_WORK_JS / "actions.js").read_text(encoding="utf-8")
        board = (_WORK_JS / "board.js").read_text(encoding="utf-8")

        assert "}, pr, runId);" in actions, "a planner's Stop keeps its pending state and its refusal"
        assert "actionKey(run.issue_number, run.pr_number, run.run_id)" in board

    def test_an_action_that_ends_reloads_the_board(self) -> None:
        source = (_WORK_JS / "board.js").read_text(encoding="utf-8")
        start = source.index("async function _loadActions()")
        body = source[start : source.index("\n}\n", start)]

        assert "if (finished.length) loadBoard();" in body
        assert "_reportedFinishedIds" in body, "each finished action reloads the board once, seen running or not"

    def test_a_superseded_action_list_response_is_dropped(self) -> None:
        source = (_WORK_JS / "board.js").read_text(encoding="utf-8")
        start = source.index("async function _loadActions()")
        body = source[start : source.index("\n}\n", start)]

        assert body.index("if (request !== _actionsRequest) return;") < body.index("setServerActions(actions)")


# The server's list of actions (#1146) -----------------------------------------


class TestActionRegistry:
    async def test_a_tracked_action_runs_then_records_its_result(self) -> None:
        async with action_registry.tracked_action(PROJECT, kind="start", label="Starting", issue=5) as action:
            assert action_registry.list_actions(PROJECT)[0]["status"] == "running"
            action.message = "Started"

        [entry] = action_registry.list_actions(PROJECT)
        assert (entry["status"], entry["message"], entry["issue"]) == ("done", "Started", 5)

    async def test_a_failure_keeps_the_http_detail_until_dismissed(self) -> None:
        from fastapi import HTTPException

        with pytest.raises(HTTPException):
            async with action_registry.tracked_action(PROJECT, kind="stop", label="Stopping", issue=6):
                raise HTTPException(status_code=409, detail="Run 3 was started outside the dashboard")

        [entry] = action_registry.list_actions(PROJECT)
        assert entry["status"] == "failed"
        assert entry["message"] == "Run 3 was started outside the dashboard"
        assert await action_registry.dismiss(PROJECT, entry["id"]) is True
        assert action_registry.list_actions(PROJECT) == []

    async def test_a_failure_that_is_not_an_http_error_shows_no_exception_text(self) -> None:
        with pytest.raises(RuntimeError):
            async with action_registry.tracked_action(PROJECT, kind="stop", label="Stopping", issue=6):
                raise RuntimeError("database is locked at /home/op/.claude/sova.db")

        [entry] = action_registry.list_actions(PROJECT)
        assert (entry["status"], entry["message"]) == ("failed", "Internal error")

    async def test_a_success_leaves_the_list_after_its_time(self) -> None:
        action_id = await action_registry.begin(PROJECT, kind="start", label="Starting", issue=5)
        await action_registry.finish(PROJECT, action_id, ok=True, message="Started")
        later = action_registry.time.time() + action_registry.SUCCESS_TTL_SECONDS + 1

        with patch.object(action_registry.time, "time", return_value=later):
            assert action_registry.list_actions(PROJECT) == []

    async def test_an_action_with_no_project_belongs_to_the_default_project_and_reaches_its_sockets(self) -> None:
        # Single-project mode: an unprefixed request names no project, and the status socket is keyed under the
        # default project dir, so the registry must key and broadcast there too.
        broadcast = AsyncMock()
        with (
            patch("sova.runs.pool.get_default_project_dir", return_value=PROJECT),
            patch("sova.dashboard.routers.agents._ws_manager.broadcast_event", broadcast),
        ):
            await action_registry.begin(None, kind="rebase", label="Rebasing", issue=5)

            assert [a["issue"] for a in action_registry.list_actions(PROJECT)] == [5]
        broadcast.assert_awaited_once_with("actions_changed", PROJECT)

    async def test_a_forgotten_refusal_leaves_nothing_on_the_card(self) -> None:
        from fastapi import HTTPException

        with pytest.raises(HTTPException):
            async with action_registry.tracked_action(PROJECT, kind="start", label="Starting", issue=7) as action:
                action.forget = True
                raise HTTPException(status_code=409, detail="Maximum concurrent agents reached (3)")

        assert action_registry.list_actions(PROJECT) == []

    async def test_a_block_left_without_an_exception_of_its_own_never_stays_running(self) -> None:
        manager = action_registry.tracked_action(PROJECT, kind="start", label="Starting", issue=9)
        await manager.__aenter__()
        await manager.__aexit__(GeneratorExit, GeneratorExit(), None)

        [entry] = action_registry.list_actions(PROJECT)
        assert entry["status"] == "failed"

    async def test_a_registration_cancelled_while_announcing_is_recorded_as_failed(self) -> None:
        with patch.object(action_registry, "_notify", AsyncMock(side_effect=asyncio.CancelledError)):
            with pytest.raises(asyncio.CancelledError):
                await action_registry.begin(PROJECT, kind="rebase", label="Rebasing", issue=5)

        [entry] = action_registry.list_actions(PROJECT)
        assert entry["status"] == "failed"
        assert action_registry.running_action(PROJECT, "rebase", 5) is None, "a retry is not blocked"

    async def test_a_running_action_cannot_be_dismissed(self) -> None:
        action_id = await action_registry.begin(PROJECT, kind="rebase", label="Rebasing", issue=5)

        assert await action_registry.dismiss(PROJECT, action_id) is False
        assert action_registry.running_action(PROJECT, "rebase", 5)["id"] == action_id


class TestRebaseInTheBackground:
    async def test_the_request_returns_at_once_and_the_action_runs_until_the_rebase_ends(
        self, client: AsyncClient
    ) -> None:
        gate = asyncio.Event()

        async def slow_rebase(issue: int, _project: object, _factory: object, *, retry_failed: bool = False) -> dict:
            assert retry_failed is True
            await gate.wait()
            return {"status": "success", "pr_number": 40}

        invalidate = MagicMock()
        with (
            patch("sova.supervisor.rebase.attempt_auto_rebase", slow_rebase),
            patch("sova.db.session.get_session_factory", AsyncMock(return_value=MagicMock())),
            patch("sova.dashboard.services.work_refresh_service.invalidate_work_item_caches", invalidate),
        ):
            resp = await client.post("/api/work/issue/5/rebase")
            assert resp.status_code == 202
            assert resp.json()["status"] == "started"

            running = (await client.get("/api/work/actions")).json()["actions"]
            assert [(a["issue"], a["status"], a["label"]) for a in running] == [(5, "running", "Rebasing")]
            again = await client.post("/api/work/issue/5/rebase")
            assert again.json()["status"] == "running", "a second click gets the running action back"

            gate.set()
            for _ in range(50):
                await asyncio.sleep(0.01)
                actions = (await client.get("/api/work/actions")).json()["actions"]
                if actions and actions[0]["status"] != "running":
                    break

        assert [(a["status"], a["message"]) for a in actions] == [("done", "Rebased")]
        invalidate.assert_called_once()

    async def test_the_rebase_runs_in_the_resolved_default_project_not_the_working_directory(
        self, client: AsyncClient
    ) -> None:
        # Single-project mode: the request names no project, yet the database, the git commands and the cache
        # invalidation must all use the default project, never None (the global database, the server's cwd).
        factory = AsyncMock(return_value=MagicMock())
        rebase = AsyncMock(return_value={"status": "success", "pr_number": 40})
        invalidate = MagicMock()
        with (
            patch("sova.runs.pool.get_default_project_dir", return_value=PROJECT),
            patch("sova.supervisor.rebase.attempt_auto_rebase", rebase),
            patch("sova.db.session.get_session_factory", factory),
            patch("sova.dashboard.services.work_refresh_service.invalidate_work_item_caches", invalidate),
        ):
            await client.post("/api/work/issue/5/rebase")
            for _ in range(50):
                await asyncio.sleep(0.01)
                if rebase.await_count:
                    break

        factory.assert_awaited_once_with(PROJECT)
        assert rebase.await_args.args[1] == PROJECT
        invalidate.assert_called_once_with(PROJECT, 40)

    async def test_no_project_is_an_error_and_schedules_nothing(self, client: AsyncClient) -> None:
        rebase = AsyncMock()
        with (
            patch("sova.runs.pool.get_default_project_dir", return_value=None),
            patch("sova.supervisor.rebase.attempt_auto_rebase", rebase),
        ):
            resp = await client.post("/api/work/issue/5/rebase")

        # ActiveProject refuses before the route runs: a single-project server without a project is a 503.
        assert (resp.status_code, resp.json()) == (503, {"detail": "No project is configured for this dashboard"})
        rebase.assert_not_awaited()
        assert (await client.get("/api/work/actions")).json()["actions"] == []

    async def _finished_actions(self, client: AsyncClient, rebase: AsyncMock) -> list[dict]:
        with (
            patch("sova.supervisor.rebase.attempt_auto_rebase", rebase),
            patch("sova.db.session.get_session_factory", AsyncMock(return_value=MagicMock())),
            patch("sova.dashboard.services.work_refresh_service.invalidate_work_item_caches", MagicMock()),
        ):
            await client.post("/api/work/issue/5/rebase")
            for _ in range(50):
                await asyncio.sleep(0.01)
                actions = (await client.get("/api/work/actions")).json()["actions"]
                if actions and actions[0]["status"] != "running":
                    break
        return actions

    async def test_a_failed_rebase_says_why_and_offers_the_fix(self, client: AsyncClient) -> None:
        failed = AsyncMock(
            return_value={
                "status": "failed",
                "pr_number": 12,
                "error": "Unresolved conflicts after 2 attempts: app.py",
                "cause": "conflicts",
                "unresolved_files": ["app.py"],
            }
        )
        [action] = await self._finished_actions(client, failed)

        assert action["status"] == "failed"
        assert action["message"].startswith("Rebase failed: SOVA could not resolve the conflicts in app.py.")
        assert action["fix"]["label"] == "Address PR"
        assert action["fix"]["handler_args"] == {"command": "address-pr", "pr": 12, "issue": "5"}

    async def test_a_rebase_that_raises_shows_no_exception_text_and_offers_a_retry(self, client: AsyncClient) -> None:
        crashed = AsyncMock(side_effect=RuntimeError("sqlite3.OperationalError: /home/op/.claude/sova.db locked"))
        [action] = await self._finished_actions(client, crashed)

        assert action["status"] == "failed"
        assert "sqlite" not in action["message"]
        assert "server log" in action["message"]
        assert action["fix"]["handler"] == "trigger_rebase"

    async def test_a_skip_names_its_reason_and_has_no_fix(self, client: AsyncClient) -> None:
        skipped = AsyncMock(return_value={"status": "skipped", "reason": "Branch HEAD changed during rebase"})
        [action] = await self._finished_actions(client, skipped)

        assert (action["status"], action["message"]) == ("done", "Rebase skipped: Branch HEAD changed during rebase")
        assert "fix" not in action


class TestStopARunTheDashboardDidNotStart:
    async def test_stop_says_the_run_was_started_elsewhere(self, client: AsyncClient) -> None:
        run = MagicMock(status="running", issue_number="5", pr_number=None)
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        session.get = AsyncMock(return_value=run)
        not_held = {"status": "not_found", "message": "No agent with run_id 3"}
        with (
            patch("sova.runs.lifecycle.stop_agent", AsyncMock(return_value=not_held)),
            patch("sova.dashboard.routers.agents.get_session", AsyncMock(return_value=session)),
        ):
            resp = await client.post("/api/agents/3/stop")

        assert resp.status_code == 409
        assert "started outside the dashboard" in resp.json()["detail"]
        [entry] = [a for project in action_registry._actions.values() for a in project.values()]
        assert entry.status == "failed"

    async def test_stop_of_an_ended_run_says_it_ended(self, client: AsyncClient) -> None:
        run = MagicMock(status="done", issue_number="5", pr_number=None)
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        session.get = AsyncMock(return_value=run)
        not_held = {"status": "not_found", "message": "No agent with run_id 3"}
        with (
            patch("sova.runs.lifecycle.stop_agent", AsyncMock(return_value=not_held)),
            patch("sova.dashboard.routers.agents.get_session", AsyncMock(return_value=session)),
        ):
            resp = await client.post("/api/agents/3/stop")

        assert resp.status_code == 409
        assert resp.json()["detail"] == "Run 3 has already ended (done)"


# The option picker holds nothing page-specific --------------------------------


class TestOptionPicker:
    def test_the_picker_module_holds_no_page_specific_code(self) -> None:
        source = (_STATIC / "js" / "components" / "option-picker.js").read_text(encoding="utf-8")

        assert "import " not in source, "it depends on no page module"
        assert "work-" not in source, "it names no Work page element or action"
        assert "getErrorDetail(" in source, "a failed save shows the API's own message"

    def test_each_level_shows_its_priority_icon_not_a_native_select(self) -> None:
        source = (_STATIC / "js" / "components" / "option-picker.js").read_text(encoding="utf-8")
        pickers = (_WORK_JS / "issue-pickers.js").read_text(encoding="utf-8")
        drawer = (_WORK_JS / "drawer.js").read_text(encoding="utf-8")

        assert "createElement('select')" not in source, "a native select cannot show the icons"
        assert "priorityIconUrl(level)" in pickers
        assert "role', 'listbox'" in source
        assert "role', 'option'" in source
        assert "'Escape'" in source, "Escape closes the menu"
        assert "[data-open]" in drawer, "the drawer holds a redraw while the menu is open"
        assert "[data-saving]" in drawer, "the drawer holds a redraw while a save is in flight"


class TestStatToneBeatsTheNeutralDetailColour:
    def test_the_tone_rules_are_scoped_deeper_than_the_detail_rule_and_follow_it(self) -> None:
        """`.sova-stat-detail` sets a colour and loads after Tailwind, so a Tailwind colour class on the same
        element lost (a worse week rendered grey). The tone sits on a child span under explicit, more specific
        rules that come after the detail rule, so neither stylesheet order nor specificity can hide it."""
        css = (_STATIC / "style.css").read_text(encoding="utf-8")

        # Every rule that names the detail line, descendants included (`.sova-stat-detail span`), must come first.
        detail = max(m.start() for m in re.finditer(r"^[^{}\n]*\.sova-stat-detail[^{}\n]*\{", css, re.MULTILINE))
        for tone, token in (("good", "--ctp-green"), ("bad", "--ctp-peach")):
            rule = _css_declarations(css, f".sova-work-stat .sova-tone-{tone}")
            assert rule["color"] == f"var({token})"
            assert css.index(f".sova-work-stat .sova-tone-{tone}") > detail

    def test_each_toned_figure_has_a_span_of_its_own_inside_the_detail_line(self) -> None:
        template = (_TEMPLATES / "work.html").read_text(encoding="utf-8")

        for tile in ("success-detail", "merged-detail", "merged-count", "spend-detail"):
            assert f'id="hdr-{tile}-trend"' in template, f"{tile}: the comparison phrase needs its own span"
            assert f'id="hdr-{tile}-text"' in template, f"{tile}: the counts and amounts stay in a neutral span"

    def test_the_tone_spans_sit_inside_a_tile_and_only_they_are_toned(self) -> None:
        """`.sova-work-stat .sova-tone-*` only applies below a tile, and a count or amount beside the comparison
        (the `-text` span) must stay neutral, so header.js may tone nothing but a `-trend` span."""
        from html.parser import HTMLParser

        template = (_TEMPLATES / "work.html").read_text(encoding="utf-8")
        void = {"br", "img", "input", "hr", "meta", "link"}
        found: dict[str, bool] = {}

        class _Ancestry(HTMLParser):
            def __init__(self) -> None:
                super().__init__()
                self.stack: list[tuple[str, set[str]]] = []

            def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
                attr = dict(attrs)
                classes = set((attr.get("class") or "").split())
                element_id = attr.get("id") or ""
                if re.fullmatch(r"hdr-[a-z-]+-trend", element_id):
                    found[element_id] = any("sova-work-stat" in cls for _tag, cls in self.stack)
                if tag not in void:
                    self.stack.append((tag, classes))

            def handle_endtag(self, tag: str) -> None:
                for index in range(len(self.stack) - 1, -1, -1):
                    if self.stack[index][0] == tag:
                        del self.stack[index:]
                        break

        _Ancestry().feed(template)
        assert set(found) >= {"hdr-success-detail-trend", "hdr-merged-detail-trend", "hdr-spend-detail-trend"}
        assert all(found.values()), f"a trend span outside a .sova-work-stat tile renders grey: {found}"

        header = (_WORK_JS / "header.js").read_text(encoding="utf-8")
        calls = [line for line in header.splitlines() if "_setTone(" in line and "function _setTone" not in line]
        assert calls
        assert all("-trend" in line for line in calls), calls
        assert "-text', " not in "".join(line for line in header.splitlines() if "classList" in line)
        assert header.count("sova-tone-") == 2, "the tone classes are named once, in _TONE_CLASSES"


class TestPhoneBoard:
    """Under 768 px the board shows one stage at a time with a chip row, and a touch screen drags nothing (#1565)."""

    def test_a_chip_per_column_with_its_count_and_the_first_stage_pressed(self, tmp_path: Path) -> None:
        out = _run_node(tmp_path, "phone-stages")
        assert [(c["label"], c["count"], c["pressed"]) for c in out["chips"]] == [
            ("Up next", "1", "true"),
            ("Queued", "0", "false"),
            ("Running", "1", "false"),
            ("Done today", "1", "false"),
        ], "a group inside a column (Human only) gets no chip; Running counts the run no card shows"
        assert {(c["action"], c["cls"]) for c in out["chips"]} == {("work-stage", "sova-stage-chip")}
        assert out["heightOnLoad"] == "300px", "the board is as tall as the stage on screen"

    def test_a_chip_brings_its_stage_on_screen(self, tmp_path: Path) -> None:
        out = _run_node(tmp_path, "phone-stages")
        assert [s["left"] for s in out["chipScroll"]] == [2 * 374]
        assert out["pressedAfterChip"] == ["running"]
        assert out["heightAfterChip"] == "220px"

    def test_a_swipe_moves_the_pressed_chip_and_the_height_once_it_settles(self, tmp_path: Path) -> None:
        out = _run_node(tmp_path, "phone-stages")
        assert out["pressedMidSwipe"] == ["running"], "nothing changes while the board still moves"
        assert out["pressedAfterSwipe"] == ["done"]
        assert out["heightAfterSwipe"] == "140px"
        assert out["pressedAfterRedraw"] == ["done"], "a redraw keeps the stage on screen pressed"

    def test_a_redraw_keeps_the_keyboard_on_its_chip(self, tmp_path: Path) -> None:
        out = _run_node(tmp_path, "phone-stages")
        assert out["focusedWithoutAChip"] == 0, "no chip had focus, so none is given it"
        assert out["focusedAfterRedraw"] == [{"stage": "running", "preventScroll": True}]

    def test_the_height_follows_a_resized_stage_and_drops_for_a_message(self, tmp_path: Path) -> None:
        out = _run_node(tmp_path, "phone-stages")
        assert out["observedOnPhone"] == ["next", "queued", "running", "done"], "every stage column is observed"
        assert out["heightAfterResize"] == "180px", "a column that grows must not leave its last cards cut off"
        assert out["observedOnDesktop"] == [], "nothing is observed at 768 px and wider"
        assert "Loading" in out["messageBoard"] or "Set the project" in out["messageBoard"]
        assert out["heightWithMessage"] == "", "a message takes its own height, not the last stage's"

    def test_a_touch_screen_drags_nothing_and_is_not_told_to(self, tmp_path: Path) -> None:
        out = _run_node(tmp_path, "phone-stages")
        assert 'draggable="true"' not in out["touchBoard"]
        assert "data-drop=" not in out["touchBoard"]
        assert "drag here" not in out["touchBoard"]
        assert "Press Queue on an Up next card." in out["touchBoard"]
        assert "Drag" not in out["touchBoard"]

    def test_wider_than_a_phone_the_board_is_as_it_was(self, tmp_path: Path) -> None:
        out = _run_node(tmp_path, "phone-stages")
        assert 'draggable="true" data-drag-issue="5"' in out["desktopBoard"]
        assert 'data-drop="queued"' in out["desktopBoard"]
        assert 'data-drop="running"' in out["desktopBoard"]
        assert "drag here" in out["desktopBoard"]
        assert out["desktopHeight"] == ""
        assert out["desktopScrollChangedChips"] is False

    def test_a_cards_button_acts_without_opening_the_card(self, tmp_path: Path) -> None:
        out = _run_node(tmp_path, "phone-stages")
        assert out["buttonRequests"] == ["POST /api/supervisor/queue", "GET /api/work/board"], "queued, then reloaded"
        assert out["selectedAfterButton"] is None
        assert out["selectedAfterCard"] == 5

    def test_every_drop_has_a_card_button(self) -> None:
        """A drop on Queued queues the card and a drop on Running starts its stage's agent: the Up next card offers
        both as buttons, so a touch screen, which drags nothing, loses no action."""
        actions = (_WORK_JS / "actions.js").read_text(encoding="utf-8")
        board = (_WORK_JS / "board.js").read_text(encoding="utf-8")
        drop = actions[actions.index("host.addEventListener('drop'") :]
        assert "_queue(issue)" in drop
        assert "_start(issue," in drop
        next_stage = board[board.index("if (stage === 'next') {") : board.index("} else if (stage === 'queued')")]
        assert "_startBtn(entry" in next_stage
        assert "'work-queue'" in next_stage
