"""Work board routes: GET /api/work/board, the hide and unhide routes, PUT /api/issues/{n}/priority, /assignee and
/labels."""

from __future__ import annotations

import os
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
from sova.adapters.review_threads import DECLINED_MARKER
from sova.dashboard.services import action_registry, finding_decisions, work_board_service, work_item_service
from sova.dashboard.services.work_item_service import GraphConfigError
from sova.db.models import TaskRun
from sova.db.session import get_session
from sova.runs.pool import ProjectAgents
from sova.supervisor.dependency_graph import invalidate_graph_cache
from sova.utils.review_markers import OPERATOR_ANSWER_MARKER
from sova.work.verdict import declined_findings
from tests.conftest import csrf_request_headers
from tests.finding_decision_helpers import ME, PR, FakePr, install_starts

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
    action_registry.reset_actions()
    yield
    work_item_service.reset_graph_load_state()
    work_board_service.reset_board_cache()
    invalidate_graph_cache()
    action_registry.reset_actions()


class TestBoardRoute:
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
    async def test_a_graph_config_failure_is_a_503(self, client: AsyncClient) -> None:
        with patch.object(work_board_service, "search_issues", AsyncMock(side_effect=GraphConfigError("no repo"))):
            resp = await client.get("/api/work/search", params={"q": "x"})

        assert resp.status_code == 503


class TestHiddenRoutes:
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


@pytest.mark.usefixtures("reset_db_rows")
class TestFindingDecisionRoute:
    """The operator settles or answers a finding an address cycle left for them (#1718)."""

    _URL = f"/api/work/pr/{PR}/decision"

    @pytest.fixture
    def pr(self, project_agents: ProjectAgents, monkeypatch: pytest.MonkeyPatch) -> FakePr:
        monkeypatch.setenv("SOVA_GITHUB_REPO", "o/r")
        monkeypatch.setenv("SOVA_GITHUB_USER", ME)
        fake = FakePr()
        fake.install(monkeypatch)
        return fake

    @staticmethod
    def _body(pr: FakePr, ref: str, decision: str = "accept", **extra: object) -> dict:
        version = pr.version(ref) if ref in pr.rows() else "gone"
        return {"ref": ref, "version": version, "decision": decision, "text": "Fine @bob", "issue": 42, **extra}

    async def test_a_reply_since_sova_asked_refuses_an_accept_but_takes_an_answer(
        self, client: AsyncClient, pr: FakePr
    ) -> None:
        reply = {"databaseId": 99, "body": "no, 18%", "author": {"login": "human"}, "createdAt": "2027"}
        pr.threads["T1"]["lastComment"]["nodes"].append(reply)
        response = await client.post(self._URL, json=self._body(pr, "thread:T1"))

        assert (response.status_code, pr.writes) == (409, [])
        assert response.json()["detail"].startswith("Someone replied on the review thread after SOVA asked")
        assert (await client.post(self._URL, json=self._body(pr, "thread:T1", "answer"))).status_code == 200

    async def test_accepting_replies_resolves_and_settles_only_that_row(self, client: AsyncClient, pr: FakePr) -> None:
        response = await client.post(self._URL, json=self._body(pr, "thread:T1"))

        assert response.status_code == 200, response.text
        assert pr.writes == ["reply T1", "resolve T1", "summary 5"]
        (reply,) = pr.comments("T1")
        assert "Fine @\u200bbob" in reply
        assert reply.endswith(DECLINED_MARKER)
        assert set(pr.rows()) == {"thread:T2", FakePr.CLAIM}
        assert "Fixed in aaaaaaa." in pr.body
        assert pr.body.count("sova-addressed:") == 1, "no new address cycle is counted"
        (declined,) = declined_findings(
            [{"state": "COMMENTED", "body": pr.body, "submitted_at": "2026", "author": ME}], trusted_login=ME
        )
        assert declined["reason"] == "Declined by the operator: Fine @\u200bbob"

    async def test_a_claim_with_no_thread_is_decided_in_its_row_alone(
        self, client: AsyncClient, pr: FakePr, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        started = install_starts(monkeypatch)
        response = await client.post(self._URL, json=self._body(pr, FakePr.CLAIM))

        assert response.status_code == 200, response.text
        assert pr.writes == ["summary 5"]
        assert FakePr.CLAIM not in pr.rows()

        # Accepting the rest too, with no answer given earlier, starts no run.
        for ref in ("thread:T1", "thread:T2"):
            response = await client.post(self._URL, json=self._body(pr, ref))
            assert response.status_code == 200, response.text
        assert (started, pr.rows(), response.json()["run_id"]) == ([], {}, None)

    async def test_an_answer_starts_one_run_as_the_operator_and_is_posted_once(
        self, client: AsyncClient, pr: FakePr, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        install_starts(monkeypatch, spawn_error="Failed to spawn runtime")
        body = self._body(pr, "thread:T1", "answer", rerun=True, text="Use 16%.")
        response = await client.post(self._URL, json=body)

        assert response.status_code == 502
        assert response.json()["detail"].startswith("Your answer is posted, but the rerun did not start: Failed to")
        assert pr.rows()["thread:T1"]["answer"] == "Use 16%."
        assert not pr.threads["T1"]["isResolved"]

        started = install_starts(monkeypatch)
        response = await client.post(self._URL, json=body)

        assert response.status_code == 200, response.text
        assert response.json()["run_id"] == 31
        assert started == [{"command": "address-pr", "args": {"pr": PR, "issue": "42"}, "autonomous": False}]
        (reply,) = pr.comments("T1")
        assert reply.endswith(OPERATOR_ANSWER_MARKER)
        assert pr.writes == ["reply T1", "summary 5"]

    async def test_an_answer_alone_starts_nothing(
        self, client: AsyncClient, pr: FakePr, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        started = install_starts(monkeypatch)
        response = await client.post(self._URL, json=self._body(pr, "thread:T1", "answer"))

        assert response.status_code == 200, response.text
        assert (started, pr.writes) == ([], ["reply T1", "summary 5"])

        # Accepting the last undecided findings starts the one run that answer is still owed.
        for ref in ("thread:T2", FakePr.CLAIM):
            assert started == []
            response = await client.post(self._URL, json=self._body(pr, ref))
            assert response.status_code == 200, response.text
        assert started == [{"command": "address-pr", "args": {"pr": PR, "issue": "42"}, "autonomous": False}]
        assert response.json()["run_id"] == 31
        assert "started for your earlier answers" in response.json()["message"]

    @pytest.mark.parametrize(
        ("change", "body", "reason"),
        [
            ({}, {"text": " <!-- sova-reply --> "}, "Write why it is fine as it is first."),
            ({}, {"text": "x" * 2001}, "The text is longer than 2000 characters."),
            ({}, {"version": "older"}, "The question changed since you opened it: read it again."),
            ({}, {"ref": "thread:T9"}, "This finding does not wait for your decision any more."),
            ({"head": "b" * 40}, {}, "The PR has new commits since SOVA asked, so this question may be out of date."),
            ({"state": "MERGED"}, {}, "PR #7 is not open any more."),
            ({"resolved": True}, {}, "The review thread of this finding is already resolved."),
            ({"padding": 64_000}, {}, "The address summary has no room for a text this long: shorten it."),
        ],
        ids=["empty", "too-long", "other-question", "not-waiting", "head-moved", "merged", "settled", "summary-full"],
    )
    async def test_what_cannot_be_decided_is_refused_and_writes_nothing(
        self, client: AsyncClient, pr: FakePr, monkeypatch: pytest.MonkeyPatch, change: dict, body: dict, reason: str
    ) -> None:
        started = install_starts(monkeypatch)
        request = {**self._body(pr, "thread:T1"), **body}
        pr.head, pr.state = change.get("head", pr.head), change.get("state", pr.state)
        pr.threads["T1"]["isResolved"] = change.get("resolved", False)
        pr.body += "x" * change.get("padding", 0)
        for decision, rerun in (("accept", False), ("answer", True)):
            response = await client.post(self._URL, json={**request, "decision": decision, "rerun": rerun})
            assert response.status_code == 409, response.text
            expected = "Write your answer first." if decision == "answer" and "Write why" in reason else reason
            assert response.json()["detail"] == f"{expected} Nothing was posted."
        assert (started, pr.writes) == ([], [])

    @pytest.mark.parametrize(("issue_number", "pr_number"), [("", PR), ("42", None)], ids=["by-pr", "by-issue"])
    async def test_a_run_active_on_the_pr_holds_every_decision_back(
        self, client: AsyncClient, pr: FakePr, monkeypatch: pytest.MonkeyPatch, issue_number: str, pr_number: int | None
    ) -> None:
        """Found by its PR (a run on a PR with no issue names none) or by the issue the card names."""
        started = install_starts(monkeypatch)
        async with await get_session() as session, session.begin():
            run = TaskRun(
                issue_number=issue_number,
                role="command:address-pr",
                status="running",
                pr_number=pr_number,
                pid=os.getpid(),
            )
            session.add(run)
            await session.flush()
            reason = f"PR #7 already has an active agent (run {run.id})"

        for extra in ({"decision": "accept"}, {"decision": "answer"}, {"decision": "answer", "rerun": True}):
            response = await client.post(self._URL, json={**self._body(pr, "thread:T1"), **extra})
            detail = response.json()["detail"]
            assert response.status_code == 409, detail
            assert detail.endswith("Nothing was posted."), detail
            assert detail == f"{reason}. Nothing was posted." if pr_number else "42" in detail
        assert (started, pr.writes) == ([], [])

    async def test_a_run_that_ends_while_the_pr_is_read_still_holds_the_decision_back(
        self, client: AsyncClient, pr: FakePr, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """It may have rewritten the summary after the read, and the decision would write the older one back."""
        active = ["PR #7 already has an active agent (run 9)"]

        async def refusal(*_: object) -> str:
            return active[0]

        async def status(*_: object, **__: object) -> SimpleNamespace:
            active[0] = ""
            return SimpleNamespace(state="OPEN")

        monkeypatch.setattr("sova.runs.validation.active_run_refusal", refusal)
        monkeypatch.setattr(finding_decisions, "get_pr_status", status)
        response = await client.post(self._URL, json=self._body(pr, "thread:T1"))

        assert (response.status_code, pr.writes) == (409, [])
        assert response.json()["detail"] == "PR #7 already has an active agent (run 9). Nothing was posted."

    async def test_a_push_while_the_pool_lock_is_awaited_refuses_an_accept(
        self, client: AsyncClient, pr: FakePr, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(finding_decisions, "get_pr_head_sha", AsyncMock(side_effect=[pr.head, "b" * 40]))
        response = await client.post(self._URL, json=self._body(pr, "thread:T1"))

        assert (response.status_code, pr.writes) == (409, [])
        assert response.json()["detail"].startswith("The PR has new commits since SOVA asked")

    async def test_a_thread_left_closed_by_a_half_failed_accept_is_not_said_to_wait(
        self, client: AsyncClient, pr: FakePr
    ) -> None:
        pr.failing = {"summary", "unresolve"}
        response = await client.post(self._URL, json=self._body(pr, "thread:T1"))

        assert response.status_code == 502
        assert response.json()["detail"].endswith("GitHub did not take the change to the address summary.")
        assert pr.threads["T1"]["isResolved"]

        pr.failing = set()
        response = await client.post(self._URL, json=self._body(pr, "thread:T1"))

        assert response.status_code == 200, response.text
        assert "thread:T1" not in pr.rows()
        assert len(pr.comments("T1")) == 1

    async def test_a_start_the_checks_refuse_posts_nothing(
        self, client: AsyncClient, pr: FakePr, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        install_starts(monkeypatch, refusal="Maximum concurrent agents reached (2)")
        response = await client.post(self._URL, json=self._body(pr, "thread:T1", "answer", rerun=True))

        assert response.status_code == 409
        assert response.json()["detail"] == "Maximum concurrent agents reached (2). Nothing was posted."
        assert pr.writes == []

    @pytest.mark.parametrize(
        ("decision", "failing"),
        [("accept", "reply"), ("accept", "resolve"), ("accept", "summary"), ("answer", "reply"), ("answer", "summary")],
    )
    async def test_a_refused_write_is_a_failure_on_the_card_and_the_finding_still_waits(
        self, client: AsyncClient, pr: FakePr, monkeypatch: pytest.MonkeyPatch, decision: str, failing: str
    ) -> None:
        started = install_starts(monkeypatch)
        body = self._body(pr, "thread:T1", decision, rerun=decision == "answer")
        pr.failing = {failing}
        response = await client.post(self._URL, json=body)

        assert response.status_code == 502
        assert "The finding still waits for you" in response.json()["detail"]
        assert started == []
        assert not pr.threads["T1"]["isResolved"]
        assert pr.rows()["thread:T1"]["answer"] == ""
        (action,) = [a for a in (await client.get("/api/work/actions")).json()["actions"] if a["kind"] == "decision"]
        assert (action["status"], action["issue"]) == ("failed", 42)

        # The retry repeats nothing that already landed.
        pr.failing = set()
        assert (await client.post(self._URL, json=body)).status_code == 200
        assert len(pr.comments("T1")) == 1
        if decision == "accept":
            assert "thread:T1" not in pr.rows()
            assert pr.threads["T1"]["isResolved"]
            assert started == []
        else:
            assert pr.rows()["thread:T1"]["answer"] == "Fine @bob"
            assert len(started) == 1

    async def test_an_unreadable_pr_is_a_failure_that_posts_nothing(
        self, client: AsyncClient, pr: FakePr, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        body = self._body(pr, "thread:T1")
        monkeypatch.setattr(finding_decisions, "get_pr_status", AsyncMock(side_effect=RuntimeError("gh down")))
        response = await client.post(self._URL, json=body)

        assert (response.status_code, pr.writes) == (502, [])
        assert response.json()["detail"] == "PR #7 could not be read from GitHub. Nothing was posted."
