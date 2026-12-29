"""Work board routes: GET /api/work/board, the hide and unhide routes, PUT /api/issues/{n}/priority, /assignee and
/labels."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.exc import OperationalError

from sova.adapters.base import (
    AdapterError,
    AssigneeUnavailableError,
    LabelUnavailableError,
    PriorityUnavailableError,
    Task,
    TaskState,
)
from sova.adapters.priority import Priority
from sova.dashboard.services import work_board_service, work_item_service
from sova.dashboard.services.work_item_service import GraphConfigError
from sova.supervisor.dependency_graph import invalidate_graph_cache
from tests.conftest import csrf_request_headers

NO_CSRF = {"origin": "", "x-csrf-token": ""}


@pytest.fixture
async def client(dashboard_app) -> AsyncIterator[AsyncClient]:
    async with AsyncClient(transport=ASGITransport(app=dashboard_app), base_url="http://test") as ac:
        ac.headers.update(csrf_request_headers(ac))
        yield ac


@pytest.fixture
async def error_client(dashboard_app) -> AsyncIterator[AsyncClient]:
    """A client for tests that assert a 500: the catch-all answers, then Starlette re-raises, which this ignores."""
    async with AsyncClient(
        transport=ASGITransport(app=dashboard_app, raise_app_exceptions=False), base_url="http://test"
    ) as ac:
        ac.headers.update(csrf_request_headers(ac))
        yield ac


@pytest.fixture(autouse=True)
def _clean_caches():
    work_item_service.reset_graph_load_state()
    work_board_service.reset_board_cache()
    invalidate_graph_cache()
    yield
    work_item_service.reset_graph_load_state()
    work_board_service.reset_board_cache()
    invalidate_graph_cache()


class TestBoardRoute:
    async def test_board_is_not_parsed_as_a_run_id(self, client: AsyncClient) -> None:
        payload = {"up_next": [], "stages": []}
        with patch.object(work_board_service, "build_board", AsyncMock(return_value=payload)) as build:
            resp = await client.get("/api/work/board", params={"milestone": "M1"})

        assert resp.status_code == 200
        body = resp.json()
        assert body.pop("snapshot")["refresh_failed"] is False
        assert body == payload
        assert build.await_args.args[1] == "M1"

    async def test_board_passes_mine_filter_to_the_service(self, client: AsyncClient) -> None:
        with patch.object(work_board_service, "build_board", AsyncMock(return_value={})) as build:
            resp = await client.get("/api/work/board", params={"owner": "mine"})

        assert resp.status_code == 200
        assert build.await_args.kwargs["owner"] == "mine"

    async def test_a_graph_config_failure_is_a_503_not_an_empty_board(self, client: AsyncClient) -> None:
        with patch.object(work_board_service, "build_board", AsyncMock(side_effect=GraphConfigError("no repo"))):
            resp = await client.get("/api/work/board")

        assert resp.status_code == 503

    async def test_any_other_failure_is_a_500(self, error_client: AsyncClient) -> None:
        with patch.object(work_board_service, "build_board", AsyncMock(side_effect=RuntimeError("boom"))):
            resp = await error_client.get("/api/work/board")

        assert resp.status_code == 500
        assert resp.json() == {"detail": "Internal error"}


class TestSearchRoute:
    async def test_search_is_not_parsed_as_a_run_id(self, client: AsyncClient) -> None:
        payload = {"results": [{"number": 1418}], "more": 0}
        with patch.object(work_board_service, "search_issues", AsyncMock(return_value=payload)) as search:
            resp = await client.get("/api/work/search", params={"q": "#1418"})

        assert resp.status_code == 200
        assert resp.json() == payload
        assert search.await_args.args[1] == "#1418"

    async def test_a_missing_or_empty_q_is_an_empty_result_without_a_search(self, client: AsyncClient) -> None:
        empty = {"results": [], "more": 0}
        with patch.object(work_board_service, "search_issues", AsyncMock(return_value=empty)) as search:
            missing = await client.get("/api/work/search")
            blank = await client.get("/api/work/search", params={"q": ""})

        assert missing.status_code == blank.status_code == 200
        assert missing.json() == blank.json() == empty
        assert [call.args[1] for call in search.await_args_list] == ["", ""]

    async def test_an_over_long_q_is_a_422_and_reads_nothing(self, client: AsyncClient) -> None:
        with patch.object(
            work_board_service, "search_issues", AsyncMock(return_value={"results": [], "more": 0})
        ) as search:
            at_limit = await client.get("/api/work/search", params={"q": "x" * 200})
            too_long = await client.get("/api/work/search", params={"q": "x" * 201})

        assert at_limit.status_code == 200
        assert too_long.status_code == 422
        assert search.await_count == 1

    async def test_a_graph_config_failure_is_a_503(self, client: AsyncClient) -> None:
        with patch.object(work_board_service, "search_issues", AsyncMock(side_effect=GraphConfigError("no repo"))):
            resp = await client.get("/api/work/search", params={"q": "x"})

        assert resp.status_code == 503

    async def test_any_other_failure_is_a_500_not_an_empty_list(self, error_client: AsyncClient) -> None:
        with patch.object(work_board_service, "search_issues", AsyncMock(side_effect=RuntimeError("boom"))):
            resp = await error_client.get("/api/work/search", params={"q": "x"})

        assert resp.status_code == 500
        assert resp.json() == {"detail": "Internal error"}


class TestHiddenRoutes:
    async def test_hide_and_unhide_return_the_new_list_and_are_idempotent(self, client: AsyncClient) -> None:
        saved: list[int] = []

        async def fake_set(_project, number: int, *, hidden: bool) -> list[int]:
            if hidden and number not in saved:
                saved.append(number)
            if not hidden and number in saved:
                saved.remove(number)
            return list(saved)

        with patch("sova.dashboard.routers.work.set_issue_hidden", fake_set):
            assert (await client.post("/api/work/hidden/5")).json() == {"hidden": [5]}
            assert (await client.post("/api/work/hidden/5")).json() == {"hidden": [5]}
            assert (await client.delete("/api/work/hidden/9")).json() == {"hidden": [5]}
            assert (await client.delete("/api/work/hidden/5")).json() == {"hidden": []}

    @pytest.mark.parametrize(
        "failure",
        [
            OperationalError("stmt", {}, Exception("database is locked")),
            OSError("disk full"),
        ],
        ids=["sqlalchemy", "oserror"],
    )
    async def test_a_save_failure_is_a_fixed_503(self, error_client: AsyncClient, failure: Exception) -> None:
        with patch("sova.dashboard.routers.work.set_issue_hidden", AsyncMock(side_effect=failure)):
            resp = await error_client.post("/api/work/hidden/5")

        assert resp.status_code == 503
        assert resp.json() == {"detail": "Failed to save hidden issues"}
        assert "locked" not in resp.text
        assert "disk full" not in resp.text

    async def test_an_unexpected_save_failure_reaches_the_catch_all(self, error_client: AsyncClient) -> None:
        with patch("sova.dashboard.routers.work.set_issue_hidden", AsyncMock(side_effect=RuntimeError("db"))):
            resp = await error_client.post("/api/work/hidden/5")

        assert resp.status_code == 500
        assert resp.json() == {"detail": "Internal error"}
        assert "db" not in resp.json()["detail"]

    @pytest.mark.parametrize("number", ["0", "-3", "abc"])
    async def test_a_number_that_is_not_an_issue_is_rejected(self, client: AsyncClient, number: str) -> None:
        assert (await client.post(f"/api/work/hidden/{number}")).status_code == 422

    @pytest.mark.usefixtures("reset_db_rows")
    async def test_hiding_persists_through_the_real_setting(self, client: AsyncClient, tmp_path, monkeypatch) -> None:
        monkeypatch.setattr("sova.config.context.get_project_dir", lambda: tmp_path)
        assert (await client.post("/api/work/hidden/12")).json() == {"hidden": [12]}
        # a fresh read of the stored value, as after a restart
        from sova.config.db_loader import get_setting
        from sova.db.session import get_session

        async with await get_session(project_dir=tmp_path) as session:
            assert await get_setting(session, "dashboard.hidden_issues") == [12]
        assert (await client.delete("/api/work/hidden/12")).json() == {"hidden": []}


class TestMutatingRoutesRequireCsrf:
    @pytest.mark.parametrize(
        ("method", "path", "body"),
        [
            ("POST", "/api/work/hidden/5", None),
            ("DELETE", "/api/work/hidden/5", None),
            ("PUT", "/api/issues/5/priority", {"priority": "high"}),
            ("PUT", "/api/issues/5/assignee", {"assignee": "octo"}),
            ("PUT", "/api/issues/5/labels", {"label": "agent:ready", "present": True}),
        ],
    )
    async def test_a_request_without_the_csrf_pair_is_rejected(
        self, client: AsyncClient, method: str, path: str, body: dict | None
    ) -> None:
        client.cookies.clear()
        resp = await client.request(method, path, json=body, headers=NO_CSRF)

        assert resp.status_code == 403


class _FakeTracker:
    """An adapter whose priority labels, assignees and labels live in dicts, standing in for the tracker."""

    repo = "owner/repo"

    def __init__(self, priorities: dict[int, Priority]) -> None:
        self.priorities = priorities
        self.assignees: dict[int, str] = {}
        self.labels: dict[int, list[str]] = {n: ["agent:ready"] for n in priorities}
        self.fail: Exception | None = None
        self.closed = 0
        self.close_fail: Exception | None = None

    async def close(self) -> None:
        self.closed += 1
        if self.close_fail is not None:
            raise self.close_fail

    async def set_priority(self, task_id: str, priority: Priority) -> None:
        if self.fail is not None:
            raise self.fail
        self.priorities[int(task_id)] = priority

    async def set_assignee(self, task_id: str, name: str) -> None:
        if self.fail is not None:
            raise self.fail
        self.assignees[int(task_id)] = name

    async def change_labels(self, task_id: str, *, add: list[str], remove: list[str]) -> None:
        if self.fail is not None:
            raise self.fail
        self.labels[int(task_id)] = [name for name in self.labels[int(task_id)] if name not in remove] + add

    async def list_tasks(self, _filters: object = None) -> list[Task]:
        return [
            Task(
                id=str(n),
                title=f"Issue {n}",
                state=TaskState.RESEARCHED,
                labels=[*self.labels[n], p.github_label],
                priority=p,
                assignees=[name] if (name := self.assignees.get(n)) else [],
            )
            for n, p in sorted(self.priorities.items())
        ]


@pytest.fixture
def tracker() -> Iterator[_FakeTracker]:
    tracker = _FakeTracker({1: Priority.LOW, 2: Priority.MEDIUM})
    with (
        patch("sova.adapters.create_adapter", return_value=tracker),
        patch("sova.dashboard.routers.issues.load_config", return_value=SimpleNamespace()),
        patch("sova.dashboard.services.work_item_service.load_config", return_value=SimpleNamespace()),
    ):
        yield tracker


@pytest.fixture
def empty_board_sources() -> Iterator[None]:
    """Every board source but the tracker's graph answers empty."""
    with (
        patch.object(work_board_service, "get_work_items", AsyncMock(return_value={"items": []})),
        patch.object(work_board_service, "board_exclusions", AsyncMock(return_value=(set(), set(), {}))),
        patch.object(work_board_service, "load_task_queue", AsyncMock(return_value=[])),
        patch.object(work_board_service, "load_hidden_issues", AsyncMock(return_value=[])),
        patch.object(work_board_service, "_active_runs", AsyncMock(return_value={})),
        patch.object(work_board_service, "_done_today", AsyncMock(return_value=[])),
    ):
        yield


class TestAssigneeRoute:
    @pytest.mark.usefixtures("empty_board_sources")
    async def test_the_next_board_shows_the_new_assignee_and_lists_them(
        self, client: AsyncClient, tracker: _FakeTracker
    ) -> None:
        before = (await client.get("/api/work/board")).json()
        resp = await client.put("/api/issues/1/assignee", json={"assignee": " octo "})
        after = (await client.get("/api/work/board")).json()

        assert before["people"] == []
        assert (resp.status_code, resp.json()) == (200, {"issue": 1, "assignee": "octo"})
        assert {e["number"]: e["assignees"] for e in after["up_next"]} == {1: ["octo"], 2: []}
        assert after["people"] == ["octo"]
        assert tracker.closed == 1

    async def test_a_finished_issues_cached_assignee_is_dropped(
        self, client: AsyncClient, tracker: _FakeTracker
    ) -> None:
        cache = work_board_service._done_assignees_cache
        cache[("/project", "PROJ-1")] = (0.0, ["before"])

        await client.put("/api/issues/1/assignee", json={"assignee": "octo"})

        assert cache == {}

    async def test_an_empty_name_clears_the_assignee(self, client: AsyncClient, tracker: _FakeTracker) -> None:
        tracker.assignees[1] = "octo"

        assert (await client.put("/api/issues/1/assignee", json={"assignee": ""})).status_code == 200
        assert tracker.assignees[1] == ""

    @pytest.mark.parametrize(
        ("fail", "status", "detail"),
        [
            pytest.param(AssigneeUnavailableError("no such person"), 400, "no such person", id="refused"),
            pytest.param(RuntimeError("gh exploded"), 502, "Failed to update the issue assignee", id="tracker"),
            pytest.param(AdapterError("down"), 502, "Failed to update the issue assignee", id="adapter"),
        ],
    )
    async def test_a_failure_says_what_happened_without_the_trackers_own_text(
        self, client: AsyncClient, tracker: _FakeTracker, fail: Exception, status: int, detail: str
    ) -> None:
        tracker.fail = fail

        resp = await client.put("/api/issues/1/assignee", json={"assignee": "octo"})

        assert (resp.status_code, resp.json()) == (status, {"detail": detail})


class TestLabelRoute:
    @pytest.mark.usefixtures("empty_board_sources")
    async def test_the_next_board_shows_the_label_and_offers_it_as_a_choice(
        self, client: AsyncClient, tracker: _FakeTracker
    ) -> None:
        before = (await client.get("/api/work/board")).json()
        resp = await client.put("/api/issues/1/labels", json={"label": " team: infra ", "present": True})
        after = (await client.get("/api/work/board")).json()

        assert "team: infra" not in before["label_choices"]
        assert (resp.status_code, resp.json()) == (200, {"issue": 1, "added": ["team: infra"], "removed": []})
        assert {e["number"]: e["labels"] for e in after["up_next"]} == {
            1: ["agent:ready", "team: infra"],
            2: ["agent:ready"],
        }
        assert "team: infra" in after["label_choices"]
        assert tracker.closed == 1

    async def test_removing_a_label_leaves_the_others(self, client: AsyncClient, tracker: _FakeTracker) -> None:
        tracker.labels[1] = ["agent:interactive-recommended", "area: core"]

        resp = await client.put(
            "/api/issues/1/labels", json={"label": "agent:interactive-recommended", "present": False}
        )

        assert resp.json() == {"issue": 1, "added": [], "removed": ["agent:interactive-recommended"]}
        assert tracker.labels[1] == ["area: core"]

    async def test_a_suitability_label_replaces_the_other_two(self, client: AsyncClient, tracker: _FakeTracker) -> None:
        resp = await client.put(
            "/api/issues/1/labels", json={"label": "agent:interactive-recommended", "present": True}
        )

        assert resp.json()["removed"] == ["agent:ready", "agent:human-only"]
        assert tracker.labels[1] == ["agent:interactive-recommended"]

    async def test_a_priority_label_is_rejected(self, client: AsyncClient, tracker: _FakeTracker) -> None:
        resp = await client.put("/api/issues/1/labels", json={"label": "priority: high", "present": True})

        assert resp.status_code == 400
        assert tracker.labels[1] == ["agent:ready"]

    async def test_a_failed_change_still_refreshes_the_boards(
        self, client: AsyncClient, tracker: _FakeTracker, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        refreshed: list[object] = []
        monkeypatch.setattr("sova.dashboard.services.work_board_service.refresh_board_snapshots", refreshed.append)
        tracker.fail = RuntimeError("half done")

        resp = await client.put("/api/issues/1/labels", json={"label": "area: core", "present": True})

        assert (resp.status_code, len(refreshed)) == (502, 1)

    async def test_a_blank_label_is_rejected(self, client: AsyncClient, tracker: _FakeTracker) -> None:
        resp = await client.put("/api/issues/1/labels", json={"label": "  ", "present": True})

        assert resp.status_code == 422
        assert tracker.labels[1] == ["agent:ready"]

    @pytest.mark.parametrize(
        ("fail", "status", "detail"),
        [
            pytest.param(LabelUnavailableError("no such label"), 400, "no such label", id="refused"),
            pytest.param(RuntimeError("gh exploded"), 502, "Failed to update the issue labels", id="tracker"),
            pytest.param(AdapterError("down"), 502, "Failed to update the issue labels", id="adapter"),
        ],
    )
    async def test_a_failure_says_what_happened_without_the_trackers_own_text(
        self, client: AsyncClient, tracker: _FakeTracker, fail: Exception, status: int, detail: str
    ) -> None:
        tracker.fail = fail

        resp = await client.put("/api/issues/1/labels", json={"label": "area: core", "present": True})

        assert (resp.status_code, resp.json()) == (status, {"detail": detail})


class TestPriorityRoute:
    async def test_success_sets_the_priority(self, client: AsyncClient, tracker: _FakeTracker) -> None:
        resp = await client.put("/api/issues/1/priority", json={"priority": "blocker"})

        assert resp.status_code == 200
        assert resp.json() == {"issue": 1, "priority": "blocker"}
        assert tracker.priorities[1] is Priority.BLOCKER

    async def test_a_failed_board_wait_after_the_write_is_not_an_error(
        self, client: AsyncClient, tracker: _FakeTracker
    ) -> None:
        with patch(
            "sova.dashboard.services.work_board_service.board_rebuilds_settled",
            AsyncMock(side_effect=RuntimeError("github is down")),
        ):
            resp = await client.put("/api/issues/1/priority", json={"priority": "blocker"})

        assert resp.status_code == 200
        assert tracker.priorities[1] is Priority.BLOCKER

    async def test_a_failed_board_refresh_after_the_write_is_not_an_error(
        self, client: AsyncClient, tracker: _FakeTracker
    ) -> None:
        with patch(
            "sova.dashboard.services.work_board_service.refresh_board_snapshots",
            side_effect=RuntimeError("no default project"),
        ):
            resp = await client.put("/api/issues/1/priority", json={"priority": "blocker"})

        assert resp.status_code == 200
        assert tracker.priorities[1] is Priority.BLOCKER

    async def test_a_level_the_tracker_lacks_is_a_400_with_the_message(
        self, client: AsyncClient, tracker: _FakeTracker
    ) -> None:
        tracker.fail = PriorityUnavailableError("Jira has no priority for 'blocker' (available: High, Low)")

        resp = await client.put("/api/issues/1/priority", json={"priority": "blocker"})

        assert resp.status_code == 400
        assert "Jira has no priority for 'blocker'" in resp.json()["detail"]
        assert tracker.priorities[1] is Priority.LOW

    async def test_a_tracker_failure_is_a_502(self, client: AsyncClient, tracker: _FakeTracker) -> None:
        tracker.fail = RuntimeError("gh exploded")

        assert (await client.put("/api/issues/1/priority", json={"priority": "high"})).status_code == 502

    @pytest.mark.parametrize(
        ("fail", "status"),
        [
            pytest.param(None, 200, id="success"),
            pytest.param(PriorityUnavailableError("no such level"), 400, id="unavailable"),
            pytest.param(RuntimeError("gh exploded"), 502, id="tracker failure"),
        ],
    )
    async def test_the_request_owned_adapter_is_closed_on_every_exit_path(
        self, client: AsyncClient, tracker: _FakeTracker, fail: Exception | None, status: int
    ) -> None:
        tracker.fail = fail

        resp = await client.put("/api/issues/1/priority", json={"priority": "high"})

        assert resp.status_code == status
        assert tracker.closed == 1

    async def test_a_close_failure_does_not_change_the_response(
        self, client: AsyncClient, tracker: _FakeTracker
    ) -> None:
        tracker.close_fail = RuntimeError("socket gone")

        resp = await client.put("/api/issues/1/priority", json={"priority": "high"})

        assert resp.status_code == 200
        assert tracker.priorities[1] is Priority.HIGH

    async def test_an_adapter_without_close_is_fine(self, client: AsyncClient) -> None:
        tracker = SimpleNamespace(repo="owner/repo", set_priority=AsyncMock())
        with (
            patch("sova.adapters.create_adapter", return_value=tracker),
            patch("sova.dashboard.routers.issues.load_config", return_value=SimpleNamespace()),
        ):
            resp = await client.put("/api/issues/1/priority", json={"priority": "high"})

        assert resp.status_code == 200

    async def test_an_unknown_level_is_a_422(self, client: AsyncClient, tracker: _FakeTracker) -> None:
        assert (await client.put("/api/issues/1/priority", json={"priority": "urgent"})).status_code == 422

    async def test_a_config_failure_is_a_503(self, client: AsyncClient) -> None:
        with patch("sova.dashboard.routers.issues.load_config", side_effect=OSError("no config")):
            resp = await client.put("/api/issues/1/priority", json={"priority": "high"})

        assert resp.status_code == 503

    async def test_the_next_board_ranks_with_the_new_priority_despite_the_graph_caches(
        self, client: AsyncClient, tracker: _FakeTracker
    ) -> None:
        """The first board warms the graph cache and the shared build; the PUT must drop both."""
        items = {
            "items": [
                {
                    "issue_number": str(n),
                    "state": "researched",
                    "title": f"Issue {n}",
                    "suitability": {"mode": "autonomous", "reasons": [], "blocked_by": []},
                    "issue_priority": "x",
                    "last_run": None,
                }
                for n in (1, 2)
            ]
        }
        with (
            patch.object(work_board_service, "get_work_items", AsyncMock(return_value=items)),
            patch.object(work_board_service, "board_exclusions", AsyncMock(return_value=(set(), set(), {}))),
            patch.object(work_board_service, "load_task_queue", AsyncMock(return_value=[])),
            patch.object(work_board_service, "load_hidden_issues", AsyncMock(return_value=[])),
            patch.object(work_board_service, "_active_runs", AsyncMock(return_value={})),
            patch.object(work_board_service, "_done_today", AsyncMock(return_value=[])),
        ):
            before = (await client.get("/api/work/board")).json()
            assert [e["number"] for e in before["up_next"]] == [2, 1]  # medium outranks low

            assert (await client.put("/api/issues/1/priority", json={"priority": "critical"})).status_code == 200
            after = (await client.get("/api/work/board")).json()

        assert [e["number"] for e in after["up_next"]] == [1, 2]
        assert after["up_next"][0]["priority"] == "critical"
