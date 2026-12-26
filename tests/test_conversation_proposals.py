"""Proposed conversation actions over HTTP (issue #1545): a running turn proposes, the user confirms or dismisses.

A fake runtime holds a turn open, since only a running turn of the conversation may propose. The registry itself
(validation, previews, execution) is covered in ``test_conversation_actions.py``; these tests cover storage, the
routes and the boundary between proposing and executing.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Coroutine
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from httpx import AsyncClient, Response
from sqlalchemy import func, select

from sova.dashboard.services import conversation_proposals as svc_proposals
from sova.dashboard.services import conversation_service as svc
from sova.db.models import ConversationProposal
from sova.db.session import get_session
from tests.conversation_helpers import FakeProcess, FakeRuntime, drop_live_turns

pytestmark = pytest.mark.usefixtures("reset_db_rows")

_START = {"kind": "start_run", "params": {"issue": 42}, "reason": "The issue waits with nothing running"}


@pytest.fixture(autouse=True)
async def _runtime(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[dict[str, Any]]:
    hold = asyncio.Event()
    held = FakeRuntime(continues=False, script=lambda n: FakeProcess([], hold=hold))
    state: dict[str, Any] = {"hold": hold, "runtime": held}

    async def runtime_for(_project_dir: Path | None) -> Any:
        return state["runtime"]

    monkeypatch.setattr(svc, "runtime_for_async", runtime_for)
    await drop_live_turns()
    yield state
    hold.set()
    await drop_live_turns()


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """Every ``conversation`` socket message the routes broadcast."""
    from sova.dashboard.routers import agents

    messages: list[dict] = []

    async def broadcast(kind: str, _project_dir: Path, payload: dict) -> None:
        messages.append({"type": kind, **payload})

    monkeypatch.setattr(agents._ws_manager, "broadcast_event", broadcast)
    return messages


async def _running_conversation(client: AsyncClient) -> tuple[int, int]:
    """A conversation whose first turn is held running: (conversation id, the running answer's message id)."""
    created = (await client.post("/api/conversations", json={"message": "Why did #42 stop?"})).json()
    return created["conversation"]["id"], created["turn"]["assistant_message"]["id"]


async def _stored() -> int:
    async with await get_session() as session:
        return (await session.execute(select(func.count()).select_from(ConversationProposal))).scalar() or 0


class TestPropose:
    async def test_a_valid_proposal_is_stored_with_its_preview_and_executes_nothing(
        self, client: AsyncClient, sent: list[dict]
    ) -> None:
        cid, message_id = await _running_conversation(client)

        with patch("sova.runs.lifecycle.start_agent", new_callable=AsyncMock) as start:
            response = await client.post(f"/api/conversations/{cid}/proposals", json=_START)

        assert response.status_code == 200, response.text
        proposal = response.json()["proposal"]
        assert proposal["status"] == "pending"
        assert proposal["kind"] == "start_run"
        assert proposal["label"] == "Start"
        assert proposal["message_id"] == message_id
        assert proposal["params"] == {"issue": 42, "role": "developer"}
        assert proposal["preview"]["summary"] == "Start the developer agent on #42"
        assert proposal["preview"]["fingerprint"]
        start.assert_not_called()
        detail = (await client.get(f"/api/conversations/{cid}")).json()
        assert [p["id"] for p in detail["proposals"]] == [proposal["id"]]
        assert [m for m in sent if m.get("event") == "proposal"] == [
            {"type": "conversation", "event": "proposal", "conversation_id": cid, "proposal": proposal}
        ]

    @pytest.mark.parametrize(
        ("body", "reason"),
        [
            pytest.param({"kind": "rm_rf", "params": {}, "reason": "x"}, "Unknown action kind", id="unknown kind"),
            pytest.param({"kind": "start_run", "params": {"issue": -1}, "reason": "x"}, "issue must be", id="bad id"),
            pytest.param(
                {"kind": "start_run", "params": {"issue": 42, "force": True}, "reason": "x"},
                "Unknown parameter(s): force",
                id="force",
            ),
            pytest.param(
                {"kind": "start_run", "params": {"issue": 42}, "reason": " "}, "reason is required", id="no reason"
            ),
        ],
    )
    async def test_an_invalid_proposal_is_refused_with_its_reason_and_stores_nothing(
        self, client: AsyncClient, body: dict, reason: str
    ) -> None:
        cid, _ = await _running_conversation(client)

        response = await client.post(f"/api/conversations/{cid}/proposals", json=body)

        assert response.status_code == 422
        assert reason in response.json()["detail"]
        assert await _stored() == 0

    async def test_a_conversation_with_no_running_turn_cannot_propose(
        self, client: AsyncClient, _runtime: dict[str, Any]
    ) -> None:
        cid, _ = await _running_conversation(client)
        await client.post(f"/api/conversations/{cid}/stop")

        response = await client.post(f"/api/conversations/{cid}/proposals", json=_START)

        assert response.status_code == 409
        assert "running turn" in response.json()["detail"]
        assert await _stored() == 0

    async def test_an_unknown_conversation_is_404(self, client: AsyncClient) -> None:
        assert (await client.post("/api/conversations/999/proposals", json=_START)).status_code == 404

    async def test_an_identical_pending_proposal_is_refused(self, client: AsyncClient) -> None:
        cid, _ = await _running_conversation(client)
        first = (await client.post(f"/api/conversations/{cid}/proposals", json=_START)).json()["proposal"]

        again = await client.post(f"/api/conversations/{cid}/proposals", json={**_START, "reason": "Other words"})

        assert again.status_code == 409
        assert f"#{first['id']}" in again.json()["detail"]
        assert await _stored() == 1

    async def test_two_identical_proposals_at_once_store_one(self, client: AsyncClient) -> None:
        cid, _ = await _running_conversation(client)
        real_propose = svc_proposals.propose_action

        async def slow_propose(*args: Any, **kwargs: Any) -> Any:
            # A slow preview (gh searches) is where two concurrent calls would both pass the duplicate check.
            result = await real_propose(*args, **kwargs)
            await asyncio.sleep(0.05)
            return result

        with patch.object(svc_proposals, "propose_action", slow_propose):
            first, second = await asyncio.gather(
                client.post(f"/api/conversations/{cid}/proposals", json=_START),
                client.post(f"/api/conversations/{cid}/proposals", json=_START),
            )

        assert sorted([first.status_code, second.status_code]) == [200, 409]
        assert await _stored() == 1

    async def test_a_slow_preview_in_one_conversation_does_not_hold_another_conversations_proposal(
        self, client: AsyncClient
    ) -> None:
        first_cid, _ = await _running_conversation(client)
        second_cid, _ = await _running_conversation(client)
        real_propose = svc_proposals.propose_action
        gate = asyncio.Event()

        async def gated(kind: str, params: Any, reason: Any, ctx: Any) -> Any:
            if params == {"issue": 1}:
                await gate.wait()  # a tracker search that takes its time
            return await real_propose(kind, params, reason, ctx)

        slow_post = client.post(f"/api/conversations/{first_cid}/proposals", json={**_START, "params": {"issue": 1}})
        with patch.object(svc_proposals, "propose_action", gated):
            async with _in_background(slow_post, release=gate) as slow:
                await asyncio.sleep(0.05)
                other = await asyncio.wait_for(
                    client.post(f"/api/conversations/{second_cid}/proposals", json={**_START, "params": {"issue": 2}}),
                    timeout=5,
                )
                assert other.status_code == 200, other.text
                assert not slow.done()
                gate.set()
                assert (await slow).status_code == 200

    async def test_one_turn_proposes_at_most_the_cap(self, client: AsyncClient) -> None:
        from sova.dashboard.services.conversation_proposals import MAX_PROPOSALS_PER_TURN

        cid, _ = await _running_conversation(client)
        for issue in range(1, MAX_PROPOSALS_PER_TURN + 1):
            body = {**_START, "params": {"issue": issue}}
            assert (await client.post(f"/api/conversations/{cid}/proposals", json=body)).status_code == 200

        over = await client.post(f"/api/conversations/{cid}/proposals", json={**_START, "params": {"issue": 99}})

        assert over.status_code == 409
        assert await _stored() == MAX_PROPOSALS_PER_TURN

    async def test_the_route_is_csrf_guarded(self, dashboard_app: Any) -> None:
        import httpx

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=dashboard_app), base_url="http://127.0.0.1:8111"
        ) as bare:
            response = await bare.post("/api/conversations/1/proposals", json=_START)
        assert response.status_code == 403


_ACTIONS = "sova.dashboard.services.conversation_actions"


async def _proposed(client: AsyncClient, body: dict | None = None) -> tuple[int, dict]:
    cid, _ = await _running_conversation(client)
    response = await client.post(f"/api/conversations/{cid}/proposals", json=body or _START)
    assert response.status_code == 200, response.text
    return cid, response.json()["proposal"]


def _confirm(client: AsyncClient, cid: int, proposal: dict, fingerprint: str | None = None) -> Any:
    url = f"/api/conversations/{cid}/proposals/{proposal['id']}/confirm"
    return client.post(url, json={"fingerprint": fingerprint or proposal["preview"]["fingerprint"]})


@pytest.fixture
def started() -> Any:
    """The start service the start_run kind calls, answering a started run; plus the Activity line emitter."""
    with (
        patch("sova.runs.lifecycle.start_agent", new_callable=AsyncMock) as start,
        patch(f"{_ACTIONS}._require_request_project"),
        patch(f"{_ACTIONS}.emit_safe") as emit,
    ):
        start.return_value = {"status": "started", "run_id": 9}
        start.emit = emit
        yield start


@pytest.fixture
def github_user_octo(monkeypatch: pytest.MonkeyPatch) -> Any:
    """The configured github_user is octo for this test only (the cached config is dropped on both sides)."""
    from sova.config.loader import invalidate_config_cache

    monkeypatch.setenv("SOVA_GITHUB_USER", "octo")
    invalidate_config_cache()
    yield
    # monkeypatch restores the variable after this teardown, so the cache is dropped again once it is gone.
    invalidate_config_cache()


class TestConfirm:
    async def test_confirm_executes_once_stores_the_outcome_and_emits_one_activity_line(
        self, client: AsyncClient, started: Any, sent: list[dict], github_user_octo: None
    ) -> None:
        cid, proposal = await _proposed(client)

        response = await _confirm(client, cid, proposal)

        assert response.status_code == 200, response.text
        body = response.json()
        assert body["outcome"] == "executed"
        assert body["proposal"]["status"] == "executed"
        assert body["proposal"]["result"] == {"run_id": 9}
        assert body["proposal"]["decided_by"] == "octo"
        started.assert_awaited_once()
        assert started.call_args.kwargs["enforce_suitability"] is True
        started.emit.assert_called_once()
        assert started.emit.call_args.args[0] == "Done from a conversation: Start the developer agent on #42"
        assert sent[-1]["proposal"]["status"] == "executed"

        again = await _confirm(client, cid, proposal)
        assert again.status_code == 409
        started.assert_awaited_once()
        stored = (await client.get(f"/api/conversations/{cid}")).json()["proposals"]
        assert [p["status"] for p in stored] == ["executed"]

    async def test_two_confirms_at_once_execute_once(self, client: AsyncClient, started: Any) -> None:
        cid, proposal = await _proposed(client)

        async def slow_start(*_a: Any, **_kw: Any) -> dict:
            await asyncio.sleep(0.05)
            return {"status": "started", "run_id": 9}

        started.side_effect = slow_start
        first, second = await asyncio.gather(_confirm(client, cid, proposal), _confirm(client, cid, proposal))

        assert sorted([first.status_code, second.status_code]) == [200, 409]
        started.assert_awaited_once()

    async def test_a_changed_preview_executes_nothing_and_the_card_gets_the_new_one(
        self, client: AsyncClient, started: Any
    ) -> None:
        cid, proposal = await _proposed(client)

        with patch(f"{_ACTIONS}._active_run_detail", new_callable=AsyncMock, return_value="Run #3 already runs #42"):
            changed = (await _confirm(client, cid, proposal)).json()

            assert changed["outcome"] == "changed"
            assert changed["proposal"]["status"] == "pending"
            assert changed["proposal"]["preview"]["blocked"] == "Run #3 already runs #42"
            assert changed["proposal"]["preview"]["fingerprint"] != proposal["preview"]["fingerprint"]
            assert "changed" in changed["proposal"]["notice"]

            # Confirming the new, blocked preview is refused and still runs nothing.
            refused = (await _confirm(client, cid, changed["proposal"])).json()
            assert refused["outcome"] == "refused"
            assert refused["proposal"]["status"] == "pending"

        started.assert_not_awaited()
        started.emit.assert_not_called()

    async def test_a_fingerprint_the_card_never_showed_executes_nothing(
        self, client: AsyncClient, started: Any
    ) -> None:
        cid, proposal = await _proposed(client)

        response = await _confirm(client, cid, proposal, fingerprint="0" * 64)

        assert response.json()["outcome"] == "changed"
        started.assert_not_awaited()

    async def test_a_failed_action_shows_the_servers_reason_and_the_conversation_stays_usable(
        self, client: AsyncClient, started: Any, _runtime: dict[str, Any]
    ) -> None:
        cid, proposal = await _proposed(client)
        started.return_value = {"error": "Budget exceeded for #42"}

        failed = (await _confirm(client, cid, proposal)).json()

        assert failed["outcome"] == "failed"
        assert failed["proposal"]["status"] == "failed"
        assert failed["proposal"]["outcome"] == "Budget exceeded for #42"
        # A confirmed action that failed is still one Activity line, worded and marked as failed.
        started.emit.assert_called_once()
        assert started.emit.call_args.args[0] == (
            "Failed from a conversation: Start the developer agent on #42. Budget exceeded for #42"
        )
        assert started.emit.call_args.kwargs["metadata"]["outcome"] == "failed"
        _runtime["hold"].set()
        await _settle()
        assert (await client.post(f"/api/conversations/{cid}/messages", json={"text": "What now?"})).status_code == 200

    async def test_a_preview_that_cannot_be_rebuilt_runs_nothing_and_leaves_the_card_pending(
        self, client: AsyncClient, started: Any
    ) -> None:
        cid, proposal = await _proposed(client)

        with patch(f"{_ACTIONS}._active_run_detail", new_callable=AsyncMock, side_effect=RuntimeError("db down")):
            body = (await _confirm(client, cid, proposal)).json()

        assert body["proposal"]["status"] == "pending"
        assert "could not be checked" in body["proposal"]["notice"]
        assert body["proposal"]["preview"]["lines"] == proposal["preview"]["lines"]
        started.assert_not_awaited()

    async def test_a_running_confirm_records_who_confirmed_it_and_blocks_deleting_its_conversation(
        self, client: AsyncClient, started: Any, github_user_octo: None
    ) -> None:
        cid, proposal = await _proposed(client)
        entered = asyncio.Event()
        release = asyncio.Event()

        async def slow_start(*_a: Any, **_kw: Any) -> dict:
            entered.set()
            await release.wait()
            return {"status": "started", "run_id": 9}

        started.side_effect = slow_start
        async with _in_background(_confirm(client, cid, proposal), release=release) as confirm:
            await _wait_until_entered(entered, confirm)
            async with await get_session() as session:
                row = await session.get(ConversationProposal, proposal["id"])
            assert row is not None
            assert row.status == "executing"
            # The claim itself records the audit, so a restart while the action runs still knows who confirmed it.
            assert row.decided_by == "octo"
            assert row.decided_at is not None

            refused = await client.delete(f"/api/conversations/{cid}")

            assert refused.status_code == 409
            assert "still running" in refused.json()["detail"]
            release.set()
            assert (await confirm).json()["proposal"]["status"] == "executed"
        stored = (await client.get(f"/api/conversations/{cid}")).json()["proposals"]
        assert [(p["status"], p["decided_by"]) for p in stored] == [("executed", "octo")]
        assert (await client.delete(f"/api/conversations/{cid}")).json() == {"deleted": True}

    async def test_an_outcome_write_that_fails_once_is_retried(
        self, client: AsyncClient, started: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from sqlalchemy.exc import OperationalError

        cid, proposal = await _proposed(client)
        real_write = svc_proposals._write_outcome
        calls: list[int] = []

        async def flaky(*args: Any) -> Any:
            calls.append(1)
            if len(calls) == 1:
                raise OperationalError("UPDATE", {}, Exception("database is locked"))
            return await real_write(*args)

        monkeypatch.setattr(svc_proposals, "_FINISH_BACKOFF_SECONDS", 0)
        monkeypatch.setattr(svc_proposals, "_write_outcome", flaky)

        body = (await _confirm(client, cid, proposal)).json()

        assert len(calls) == 2
        assert body["proposal"]["status"] == "executed"
        stored = (await client.get(f"/api/conversations/{cid}")).json()["proposals"]
        assert stored[0]["status"] == "executed"

    async def test_an_outcome_that_cannot_be_stored_is_answered_as_unsaved_not_a_500(
        self, client: AsyncClient, started: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from sqlalchemy.exc import OperationalError

        cid, proposal = await _proposed(client)
        monkeypatch.setattr(svc_proposals, "_FINISH_BACKOFF_SECONDS", 0)
        monkeypatch.setattr(
            svc_proposals,
            "_write_outcome",
            AsyncMock(side_effect=OperationalError("UPDATE", {}, Exception("database is locked"))),
        )

        response = await _confirm(client, cid, proposal)

        assert response.status_code == 200, response.text
        body = response.json()
        assert body["outcome"] == "executed"
        assert body["proposal"]["status"] == "executed"
        assert body["proposal"]["result"] == {"run_id": 9}
        assert "could not be stored" in body["proposal"]["warning"]
        assert svc_proposals._write_outcome.await_count == svc_proposals._FINISH_ATTEMPTS
        started.assert_awaited_once()

    async def test_an_outcome_whose_row_is_gone_is_answered_not_reported_missing(
        self, client: AsyncClient, started: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cid, proposal = await _proposed(client)
        monkeypatch.setattr(svc_proposals, "_write_outcome", AsyncMock(return_value=None))

        response = await _confirm(client, cid, proposal)

        assert response.status_code == 200, response.text
        assert response.json()["proposal"]["status"] == "executed"

    async def test_an_unknown_or_foreign_proposal_is_404(self, client: AsyncClient) -> None:
        cid, proposal = await _proposed(client)
        other = (await client.post("/api/conversations", json={})).json()["conversation"]["id"]

        assert (await _confirm(client, other, proposal)).status_code == 404
        assert (await client.post(f"/api/conversations/{cid}/proposals/999/dismiss")).status_code == 404

    @pytest.mark.parametrize("action", ["confirm", "dismiss"])
    async def test_the_decision_routes_are_csrf_guarded(self, dashboard_app: Any, action: str) -> None:
        import httpx

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=dashboard_app), base_url="http://127.0.0.1:8111"
        ) as bare:
            response = await bare.post(f"/api/conversations/1/proposals/1/{action}", json={"fingerprint": "x"})
        assert response.status_code == 403


class TestDismiss:
    async def test_dismiss_records_the_refusal_and_runs_nothing(
        self, client: AsyncClient, started: Any, sent: list[dict]
    ) -> None:
        cid, proposal = await _proposed(client)

        response = await client.post(f"/api/conversations/{cid}/proposals/{proposal['id']}/dismiss")

        assert response.status_code == 200
        assert response.json()["proposal"]["status"] == "dismissed"
        assert sent[-1]["proposal"]["status"] == "dismissed"
        assert (await _confirm(client, cid, proposal)).status_code == 409
        assert (await client.post(f"/api/conversations/{cid}/proposals/{proposal['id']}/dismiss")).status_code == 409
        started.assert_not_awaited()
        started.emit.assert_not_called()


class TestNextTurn:
    async def test_the_agent_sees_each_decision_on_its_next_turn(
        self, client: AsyncClient, started: Any, _runtime: dict[str, Any]
    ) -> None:
        cid, proposal = await _proposed(client)
        await _confirm(client, cid, proposal)
        second = (
            await client.post(f"/api/conversations/{cid}/proposals", json={**_START, "params": {"issue": 43}})
        ).json()["proposal"]
        await client.post(f"/api/conversations/{cid}/proposals/{second['id']}/dismiss")
        _runtime["hold"].set()
        await _settle()

        await client.post(f"/api/conversations/{cid}/messages", json={"text": "Did it work?"})
        await _settle()

        prompt = _runtime["runtime"].calls[-1]["prompt"]
        assert "Actions proposed in this conversation" in prompt
        assert f"#{proposal['id']} start_run" in prompt
        assert "Status: executed" in prompt
        assert f"#{second['id']} start_run" in prompt
        assert "Status: dismissed" in prompt


class TestProposalAdmission:
    async def test_params_over_the_size_cap_are_refused_before_anything_is_stored(self, client: AsyncClient) -> None:
        cid, _message_id = await _running_conversation(client)
        body = {"kind": "file_issue", "params": {"title": "t", "body": "x" * 70000}, "reason": "r"}

        response = await client.post(f"/api/conversations/{cid}/proposals", json=body)

        assert response.status_code == 422
        assert await _stored() == 0

    async def test_a_turn_that_ended_while_the_preview_was_built_stores_nothing(self, client: AsyncClient) -> None:
        cid, message_id = await _running_conversation(client)
        # The route reads the running answer before the preview and again under the admission lock.
        with patch.object(svc, "running_answer_id", side_effect=[message_id, None]):
            response = await client.post(f"/api/conversations/{cid}/proposals", json=_START)

        assert response.status_code == 409
        assert "only a running turn" in response.json()["detail"]
        assert await _stored() == 0


class TestOutcomeValues:
    def _result(self, *, ran: bool) -> Any:
        from sova.dashboard.services.conversation_actions import ConfirmResult, Preview

        preview = Preview("start_run", "Start", (), "", {}, "fp")  # a kind whose normal preview has no lines
        return ConfirmResult("failed", preview, reason="boom", ran=ran)

    def test_a_failure_while_executing_ends_failed_even_when_its_preview_has_no_lines(self) -> None:
        values = svc_proposals._outcome_values(self._result(ran=True), {}, "me")

        assert values["status"] == "failed"
        assert values["outcome"] == "boom"

    def test_a_failure_before_the_service_ran_waits_again(self) -> None:
        values = svc_proposals._outcome_values(self._result(ran=False), {"summary": "s"}, "me")

        assert values["status"] == "pending"
        assert values["decided_by"] == ""
        assert values["preview"]["blocked"] == "boom"


class TestRestart:
    async def test_another_projects_executing_confirm_is_left_alone(self, client: AsyncClient) -> None:
        from sova.db.models import Conversation

        async with await get_session() as session:
            other = Conversation(project_dir="/somewhere/else", title="other")
            session.add(other)
            await session.flush()
            row = ConversationProposal(conversation_id=other.id, kind="start_run", status="executing")
            session.add(row)
            await session.commit()
            row_id = row.id

        await svc.mark_interrupted_turns(Path.cwd())

        async with await get_session() as session:
            assert (await session.get(ConversationProposal, row_id)).status == "executing"

    async def test_a_confirm_left_executing_by_a_restart_ends_failed(self, client: AsyncClient) -> None:
        from sqlalchemy import update

        cid, proposal = await _proposed(client)
        async with await get_session() as session:
            await session.execute(
                update(ConversationProposal).where(ConversationProposal.id == proposal["id"]).values(status="executing")
            )
            await session.commit()

        await svc.mark_interrupted_turns(Path.cwd())

        stored = (await client.get(f"/api/conversations/{cid}")).json()["proposals"][0]
        assert stored["status"] == "failed"
        assert "check the state" in stored["outcome"]


@asynccontextmanager
async def _in_background(
    request: Coroutine[Any, Any, Response], *, release: asyncio.Event
) -> AsyncIterator[asyncio.Task[Response]]:
    """Run *request*, which waits on *release*, as a task that has ended when the block is left, however it is left.

    A task outliving its test would keep the worker's shared database connection busy for every later test.
    """
    task = asyncio.create_task(request)
    try:
        yield task
    finally:
        release.set()
        await asyncio.wait({task}, timeout=5)
        task.cancel()
        # The block's own error is the one to report; whatever the task raised is collected, not raised over it.
        await asyncio.gather(task, return_exceptions=True)


async def _wait_until_entered(entered: asyncio.Event, confirm: asyncio.Task[Response]) -> None:
    """Return once *entered* is set; fails at once, with the reason, when *confirm* ends before that.

    Waits without querying: every session shares one connection, so a read's closing rollback could undo the claim
    *confirm* has not committed yet.
    """
    waiter = asyncio.create_task(entered.wait())
    try:
        done, _ = await asyncio.wait({waiter, confirm}, timeout=30, return_when=asyncio.FIRST_COMPLETED)
    finally:
        waiter.cancel()
    if waiter in done:
        return
    if confirm in done:
        answer = confirm.result()
        raise AssertionError(f"confirm answered {answer.status_code} without starting the action: {answer.text}")
    raise AssertionError("confirm never started the action")


async def _settle() -> None:
    for _ in range(300):
        if not svc._turns:
            return
        await asyncio.sleep(0.01)
    raise AssertionError("turn never finished")


class _FakeTracker:
    def __init__(self) -> None:
        self.created: list[dict] = []
        self.comments: list[tuple[str, str]] = []

    async def create_issue(self, *, title: str, body: str, labels: list[str]) -> Any:
        from sova.adapters.base import Task, TaskState

        self.created.append({"title": title, "labels": labels})
        return Task(id="77", title=title, body=body, state=TaskState.BACKLOG, url="https://github.com/a/b/issues/77")

    async def post_comment(self, task_id: str, body: str) -> None:
        self.comments.append((task_id, body))


_DRAFT = {
    "kind": "file_issue",
    "params": {"title": "Fix gc", "body": "## Objective\nFix `sova/git/worktree.py`.", "labels": ["type: bug"]},
    "reason": "The run failed on this",
}


@pytest.fixture
def tracker() -> Any:
    """A GitHub project whose open issue #9 names the draft's file, and a fake tracker adapter."""
    from sova.config.models import ProjectConfig

    fake = _FakeTracker()

    async def gh_json(_project_dir: Path, *args: str) -> Any:
        if args[:2] == ("issue", "view"):
            return {"state": "OPEN"}
        return [{"number": 9, "title": "Worktree gc is slow"}]

    cfg = ProjectConfig()
    cfg = cfg.model_copy(update={"triage": cfg.triage.model_copy(update={"min_quality_score": 1})})
    with (
        # Every load_config the request path reaches: the route, the conversation service and the registry.
        patch(f"{_ACTIONS}.load_config", return_value=cfg),
        patch("sova.dashboard.routers.conversations.load_config", return_value=cfg),
        patch("sova.dashboard.services.conversation_service.load_config", return_value=cfg),
        patch(f"{_ACTIONS}._gh_json", gh_json),
        patch(f"{_ACTIONS}.emit_safe"),
        patch("sova.adapters.create_adapter", return_value=fake),
        patch("sova.git.board.add_issues_to_board", new_callable=AsyncMock, return_value=[]),
    ):
        yield fake


class TestCommentInstead:
    async def test_add_to_an_overlapping_issue_posts_the_comment_and_creates_nothing(
        self, client: AsyncClient, tracker: _FakeTracker
    ) -> None:
        cid, proposal = await _proposed(client, _DRAFT)
        assert "Overlaps open issue #9: Worktree gc is slow" in proposal["preview"]["lines"]

        url = f"/api/conversations/{cid}/proposals/{proposal['id']}/confirm"
        response = await client.post(url, json={"fingerprint": proposal["preview"]["fingerprint"], "comment_on": 9})

        body = response.json()
        assert body["outcome"] == "executed", body
        assert body["proposal"]["result"] == {"commented_on": 9}
        assert body["proposal"]["preview"]["summary"] == "Comment on #9"
        assert tracker.comments == [("9", _DRAFT["params"]["body"])]
        assert tracker.created == []

    async def test_a_stale_card_posts_no_comment(self, client: AsyncClient, tracker: _FakeTracker) -> None:
        cid, proposal = await _proposed(client, _DRAFT)

        url = f"/api/conversations/{cid}/proposals/{proposal['id']}/confirm"
        response = await client.post(url, json={"fingerprint": "0" * 64, "comment_on": 9})

        body = response.json()
        assert body["outcome"] == "changed"
        assert body["proposal"]["status"] == "pending"
        assert body["proposal"]["preview"]["fingerprint"] == proposal["preview"]["fingerprint"]
        assert tracker.comments == []
        assert tracker.created == []

    async def test_a_draft_whose_preview_changed_posts_no_comment_and_shows_the_new_one(
        self, client: AsyncClient, tracker: _FakeTracker
    ) -> None:
        cid, proposal = await _proposed(client, _DRAFT)

        async def no_overlap(_project_dir: Path, *args: str) -> Any:
            return {"state": "OPEN"} if args[:2] == ("issue", "view") else []

        url = f"/api/conversations/{cid}/proposals/{proposal['id']}/confirm"
        with patch(f"{_ACTIONS}._gh_json", no_overlap):
            response = await client.post(url, json={"fingerprint": proposal["preview"]["fingerprint"], "comment_on": 9})

        body = response.json()
        assert body["outcome"] == "changed"
        assert body["proposal"]["status"] == "pending"
        assert body["proposal"]["decided_by"] == ""
        assert body["proposal"]["preview"]["fingerprint"] != proposal["preview"]["fingerprint"]
        assert not any("Overlaps open issue #9" in line for line in body["proposal"]["preview"]["lines"])
        assert tracker.comments == []

    @pytest.mark.parametrize(
        ("body", "comment_on", "reason"),
        [
            pytest.param(_DRAFT, 12, "#12 is not an open issue this draft overlaps", id="not listed"),
            pytest.param(_START, 9, "Only a drafted issue", id="not a draft"),
        ],
    )
    async def test_a_comment_target_the_card_did_not_offer_is_refused(
        self, client: AsyncClient, tracker: _FakeTracker, started: Any, body: dict, comment_on: int, reason: str
    ) -> None:
        cid, proposal = await _proposed(client, body)

        url = f"/api/conversations/{cid}/proposals/{proposal['id']}/confirm"
        response = await client.post(
            url, json={"fingerprint": proposal["preview"]["fingerprint"], "comment_on": comment_on}
        )

        assert response.status_code == 422
        assert reason in response.json()["detail"]
        stored = (await client.get(f"/api/conversations/{cid}")).json()["proposals"][0]
        assert stored["status"] == "pending"
        assert tracker.comments == []
        assert tracker.created == []
        started.assert_not_awaited()


class TestSupersede:
    async def test_a_revised_draft_replaces_the_pending_one(
        self, client: AsyncClient, tracker: _FakeTracker, sent: list[dict]
    ) -> None:
        cid, first = await _proposed(client, _DRAFT)
        revised = {**_DRAFT, "params": {**_DRAFT["params"], "body": _DRAFT["params"]["body"] + "\n## Out of Scope\nX"}}

        response = await client.post(f"/api/conversations/{cid}/proposals", json=revised)

        assert response.status_code == 200, response.text
        second = response.json()["proposal"]
        stored = {p["id"]: p for p in (await client.get(f"/api/conversations/{cid}")).json()["proposals"]}
        assert stored[second["id"]]["status"] == "pending"
        assert stored[first["id"]]["status"] == "dismissed"
        assert stored[first["id"]]["outcome"] == f"Superseded by #{second['id']}"
        # The old card is told before the new one appears.
        announced = [(m["proposal"]["id"], m["proposal"]["status"]) for m in sent if m.get("event") == "proposal"]
        assert announced[-2:] == [(first["id"], "dismissed"), (second["id"], "pending")]
        assert (await _confirm(client, cid, first)).status_code == 409

    async def test_a_comment_proposal_and_other_kinds_supersede_nothing(
        self, client: AsyncClient, tracker: _FakeTracker
    ) -> None:
        cid, draft = await _proposed(client, _DRAFT)
        comment = {**_DRAFT, "params": {**_DRAFT["params"], "comment_on": 9}}

        assert (await client.post(f"/api/conversations/{cid}/proposals", json=comment)).status_code == 200
        assert (await client.post(f"/api/conversations/{cid}/proposals", json=_START)).status_code == 200

        stored = (await client.get(f"/api/conversations/{cid}")).json()["proposals"]
        assert [p["status"] for p in stored] == ["pending", "pending", "pending"]
        assert stored[0]["id"] == draft["id"]
