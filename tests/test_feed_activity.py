"""The activity feed as narration (#1543): ``GET /feed/activity`` builds today's lines, what needs the user, the
background counts and the past periods from ``task_runs`` and today's feed events, with every sentence from the fixed
templates in ``feed_narration``."""

from __future__ import annotations

import inspect
import re
from collections.abc import AsyncIterator
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from types import SimpleNamespace

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from sova.core.state import TASK_RUN_TERMINAL
from sova.dashboard.services import (
    feed_activity_service,
    feed_narration,
    snapshot_service,
    work_history_service,
    work_service,
)
from sova.dashboard.services.feed_activity_service import build_activity, resolve_zone
from sova.db.models import FeedEventRecord, StepExecution, TaskRun
from sova.db.session import get_session
from sova.work.state import HistoryState

pytestmark = pytest.mark.usefixtures("reset_db_rows")

NOW = datetime(2026, 11, 23, 12, 0, tzinfo=timezone.utc)
MERGED = {"merged": True}


@pytest.fixture
async def session() -> AsyncIterator[AsyncSession]:
    async with await get_session() as s:
        yield s


@pytest.fixture
async def client(dashboard_app) -> AsyncIterator[AsyncClient]:
    async with AsyncClient(transport=ASGITransport(app=dashboard_app), base_url="http://test") as ac:
        yield ac


@pytest.fixture(autouse=True)
def _isolated(monkeypatch: pytest.MonkeyPatch) -> None:
    """No tracker is reached, and no snapshot or cached period survives from another test."""
    feed_activity_service.reset_activity_cache()
    snapshot_service.reset_snapshots()

    async def no_titles(*_a: object, **_k: object) -> tuple[dict, dict]:
        return {}, {}

    monkeypatch.setattr(work_history_service, "resolve_titles", no_titles)


async def add_run(
    session: AsyncSession,
    *,
    role: str = "developer",
    status: str = "done",
    at: datetime = NOW - timedelta(hours=2),
    issue: str | None = None,
    pr: int | None = None,
    cost: str = "0",
    error: str | None = None,
    handoff: dict | None = None,
    steps: tuple[str, ...] = (),
) -> TaskRun:
    run = TaskRun(
        role=role,
        status=status,
        issue_number=issue,
        pr_number=pr,
        total_cost_usd=Decimal(cost),
        current_step="complete",
        started_at=at,
        ended_at=None if status == "running" else at + timedelta(minutes=10),
        error_message=error,
        handoff_json=handoff,
    )
    session.add(run)
    await session.flush()
    for name in steps:
        session.add(StepExecution(task_run_id=run.id, step_name=name, status="done", started_at=at))
    await session.commit()
    return run


async def add_event(
    session: AsyncSession, category: str, *, at: datetime = NOW - timedelta(hours=1), **meta: object
) -> None:
    session.add(
        FeedEventRecord(
            severity="info", title=f"{category} event", category=category, metadata_json=meta, created_at=at
        )
    )
    await session.commit()


def by_key(payload: dict, section: str = "today") -> dict[str, dict]:
    return {entry["key"]: entry for entry in payload[section]}


class TestNarration:
    @pytest.mark.parametrize(
        ("review", "address", "expected"),
        [
            (0, 0, "Merged."),
            (2, 1, "Merged. 2 review and 1 address round."),
            (1, 2, "Merged. 1 review and 2 address rounds."),
            (0, 2, "Merged after 2 address rounds."),
            (1, 0, "Merged after 1 review round."),
        ],
    )
    def test_merged_says_how_many_rounds_it_took(self, review: int, address: int, expected: str) -> None:
        assert feed_narration.merged(review, address) == expected

    @pytest.mark.parametrize(
        ("action", "minutes", "expected"),
        [
            ("research", 12, "Researching it now, 12 min in."),
            ("develop", 0, "Working on it now, just started."),
            ("review", 65, "Reviewing it now, 1 h 5 min in."),
            ("review", 120, "Reviewing it now, 2 h in."),
            ("health-audit", 3, "Running a task on it now, 3 min in."),
        ],
    )
    def test_a_running_line_names_the_work_and_the_elapsed_time(self, action: str, minutes: int, expected: str) -> None:
        assert feed_narration.running(action, minutes) == expected

    @pytest.mark.parametrize(
        ("action", "pr", "expected"),
        [
            ("develop", 60, "Opened PR #60."),
            ("develop", None, "Developed it."),
            ("rebase", 60, "Rebased it."),
            ("integrate", 60, "Finished a run."),
        ],
    )
    def test_a_kept_line_says_what_the_run_did_not_where_the_issue_stands(
        self, action: str, pr: int | None, expected: str
    ) -> None:
        assert feed_narration.did(action, pr) == expected

    def test_a_failure_with_no_reason_still_asks_for_the_user(self) -> None:
        assert feed_narration.failed("") == "I need you: it failed."

    def test_no_sentence_has_an_emoji_or_a_double_dash(self) -> None:
        sentences = [
            *(feed_narration.settled(s, 7, 1, 1) for s in HistoryState),
            feed_narration.failed("boom"),
            feed_narration.failed("x" * 400),
            feed_narration.did("develop", 3),
            feed_narration.did("rebase", None),
            feed_narration.needs_approval(),
            feed_narration.review_exhausted(),
            feed_narration.needs_decision(1, 0),
            feed_narration.needs_decision(2, 2),
            feed_narration.watchdog_kill("no_output"),
            feed_narration.running("develop", 4),
            feed_narration.nothing_today(),
            feed_narration.background_line("rate_limit", 2),
            feed_narration.background_line("whatever", 1),
            feed_narration.period("Yesterday", 5, 3, 1, 4.2),
            feed_narration.background_summary(1),
            feed_narration.background_summary(4),
            *feed_narration.labels().values(),
        ]
        for sentence in sentences:
            assert "--" not in sentence
            assert re.fullmatch(r"[\x20-\x7e]+", sentence), sentence


class TestPeriodLabels:
    def test_every_period_label_is_worded_in_the_narration_module(self) -> None:
        assert feed_narration.period_label("yesterday") == "Yesterday"
        assert feed_narration.period_label("this_week") == "Earlier this week"
        assert feed_narration.period_label("weeks", weeks=1) == "Last week"
        assert feed_narration.period_label("weeks", weeks=3) == "3 weeks ago"
        assert feed_narration.period_label("month", month=6) == "June"
        assert feed_narration.period_label("month", month=12, year=2025) == "December 2025"


class TestActionWording:
    def test_an_offered_action_carries_its_own_words(self) -> None:
        offered = feed_activity_service._offered_action({"id": "merge", "label": "Merge", "style": "danger"}, "pr:3")
        assert offered is not None
        assert offered["confirm_text"] == "Merge on PR #3?"
        assert offered["started_text"] == "Merge started"
        assert offered["failed_text"] == "Could not run Merge"


class TestZone:
    @pytest.mark.parametrize("name", [None, "", "Nope/Zone", "../../etc/passwd", "x" * 500])
    def test_a_missing_or_unknown_zone_reads_as_utc(self, name: str | None) -> None:
        assert resolve_zone(name) is timezone.utc


class TestToday:
    async def test_an_issue_with_several_runs_is_one_entry_following_its_newest_state(
        self, session: AsyncSession
    ) -> None:
        await add_run(session, issue="7", pr=70, at=NOW - timedelta(hours=5))
        await add_run(
            session, role="reviewer", issue="7", at=NOW - timedelta(hours=4), handoff={"next_action": "address_review"}
        )
        await add_run(session, issue="7", pr=70, at=NOW - timedelta(hours=3), steps=("address_review",))
        payload = await build_activity(None, "UTC", now=NOW)
        assert [e["key"] for e in payload["today"]] == ["issue:7"]
        assert payload["today"][0]["state"] == "waiting_review"
        assert payload["today"][0]["text"] == "PR #70 is up and waiting for review."
        assert payload["attention"] == []

    async def test_a_review_that_asked_for_changes_with_no_address_run_after_it_is_waiting_for_fixes(
        self, session: AsyncSession
    ) -> None:
        await add_run(session, issue="7", pr=70, at=NOW - timedelta(hours=5))
        await add_run(
            session, role="reviewer", issue="7", at=NOW - timedelta(hours=4), handoff={"next_action": "address_review"}
        )
        payload = await build_activity(None, "UTC", now=NOW)
        entry = by_key(payload)["issue:7"]
        assert entry["state"] == "waiting_fixes"
        assert entry["text"] == "The review asked for changes. Fixing them is next."
        assert payload["attention"] == []

    async def test_a_review_that_failed_or_stopped_is_not_a_round(self, session: AsyncSession) -> None:
        earlier = NOW - timedelta(days=2)
        await add_run(session, issue="9", pr=90, at=earlier)
        await add_run(session, role="reviewer", issue="9", status="failed", at=earlier + timedelta(hours=1))
        await add_run(session, role="reviewer", issue="9", status="stopped", at=earlier + timedelta(hours=2))
        await add_run(session, role="command:address-pr", issue="9", status="failed", at=earlier + timedelta(hours=3))
        await add_run(session, role="reviewer", issue="9", at=earlier + timedelta(hours=4))
        await add_run(session, role="command:integrate-pr", issue="9", at=NOW - timedelta(hours=1), handoff=MERGED)
        assert by_key(await build_activity(None, "UTC", now=NOW))["issue:9"]["text"] == "Merged after 1 review round."

    async def test_a_run_still_going_reads_as_in_progress_with_the_elapsed_time(self, session: AsyncSession) -> None:
        await add_run(session, role="researcher", status="running", issue="3", at=NOW - timedelta(minutes=12))
        payload = await build_activity(None, "UTC", now=NOW)
        entry = by_key(payload)["issue:3"]
        assert entry["text"] == "Researching it now, 12 min in."
        assert entry["running"] is True
        assert entry["state"] == "agent_running"
        assert entry["cost_usd"] is None
        assert entry["started_at"].startswith("2026-11-23T11:48")
        assert len(payload["today"]) == 1

    async def test_a_run_with_no_issue_is_one_entry_keyed_by_its_pr(self, session: AsyncSession) -> None:
        await add_run(session, role="command:integrate-pr", pr=55, handoff=MERGED)
        entry = by_key(await build_activity(None, "UTC", now=NOW))["pr:55"]
        assert (entry["issue_number"], entry["pr_number"], entry["number"]) == (None, 55, "55")


class TestAttention:
    async def test_a_failed_run_is_attention_only(self, session: AsyncSession) -> None:
        run = await add_run(session, issue="6", status="failed", error="Tests failed. See the log.")
        payload = await build_activity(None, "UTC", now=NOW)
        assert payload["today"] == []
        [item] = payload["attention"]
        assert (item["kind"], item["identity"], item["number"]) == ("failed", f"failed:issue:6:run:{run.id}", "6")
        assert item["text"] == "I need you: it failed, tests failed."
        assert item["action"] is None

    async def test_a_waiting_handoff_action_becomes_the_items_button(
        self, session: AsyncSession, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        await add_run(session, role="researcher", status="awaiting_approval", issue="8")
        handoffs = [
            {"issue": "99", "next_actions": [{"id": "other", "label": "Other"}]},
            {
                "issue": "8",
                "next_actions": [
                    {"id": "shell-thing", "label": "Shell", "mode": "shell"},
                    {"id": "approve-spec", "label": "Approve spec", "style": "approve", "mode": "agent"},
                ],
            },
        ]
        monkeypatch.setattr(
            feed_activity_service,
            "peek_snapshot",
            lambda kind, _dir: SimpleNamespace(payload={"handoffs": handoffs}) if kind == "handoff" else None,
        )
        [item] = (await build_activity(None, "UTC", now=NOW))["attention"]
        assert item["action"] == {
            "id": "approve-spec",
            "label": "Approve spec",
            "ref": "8",
            "confirm": False,
            "confirm_text": "Approve spec on #8?",
            "started_text": "Approve spec started",
            "failed_text": "Could not run Approve spec",
        }

    async def test_a_malformed_handoff_snapshot_gives_no_button_and_does_not_raise(
        self, session: AsyncSession, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        await add_run(session, status="failed", issue="2")
        monkeypatch.setattr(
            feed_activity_service,
            "peek_snapshot",
            lambda kind, _d: SimpleNamespace(payload={"handoffs": ["junk", {"issue": "2", "next_actions": "no"}]}),
        )
        [item] = (await build_activity(None, "UTC", now=NOW))["attention"]
        assert item["action"] is None

    async def test_a_review_budget_that_ran_out_comes_from_the_work_items_snapshot(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self.work_items(
            monkeypatch,
            [
                {"issue_number": 31, "pr_number": 310, "state": "pr_review_exhausted"},
                {"issue_number": 32, "pr_number": 320, "state": "pr_awaiting_review"},
            ],
        )
        [item] = (await build_activity(None, "UTC", now=NOW))["attention"]
        assert (item["kind"], item["key"], item["pr_number"]) == ("review_exhausted", "issue:31", 310)
        assert item["identity"] == "review_exhausted:issue:31:pr:310"
        assert item["text"] == "I need you: the review budget ran out."

    @pytest.mark.parametrize(
        ("answers", "text"),
        [
            (["Lower it.", ""], "I need you: 1 finding waits for your decision."),
            (["Lower it."], "I need you: your answer waits for a rerun."),
        ],
    )
    async def test_findings_left_for_the_user_say_what_is_still_owed(
        self, monkeypatch: pytest.MonkeyPatch, answers: list[str], text: str
    ) -> None:
        rows = [{"answer": answer} for answer in answers]
        item = {"issue_number": 33, "pr_number": 330, "state": "pr_needs_decision", "waiting_findings": rows}
        self.work_items(monkeypatch, [item])
        [need] = (await build_activity(None, "UTC", now=NOW))["attention"]
        assert (need["kind"], need["text"]) == ("needs_decision", text)

    @staticmethod
    def work_items(monkeypatch: pytest.MonkeyPatch, items: list[dict] | None) -> None:
        """Make the last work-items snapshot ``items``, or absent (None)."""
        monkeypatch.setattr(
            feed_activity_service,
            "peek_snapshot",
            lambda kind, _d: SimpleNamespace(payload={"items": items}) if kind == "work_items" and items else None,
        )

    async def test_a_killed_group_has_no_today_line_that_restates_the_kill(self, session: AsyncSession) -> None:
        run = await add_run(session, issue="14", status="stopped")
        await add_event(session, "watchdog", run_id=run.id, signal="no_output", action="kill")
        payload = await build_activity(None, "UTC", now=NOW)
        assert [a["kind"] for a in payload["attention"]] == ["watchdog_kill"]
        assert payload["today"] == []

    async def test_an_exhausted_group_with_a_run_going_is_in_progress_not_attention(
        self, session: AsyncSession, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        await add_run(session, role="command:address-pr", status="running", issue="31", at=NOW - timedelta(minutes=3))
        self.work_items(monkeypatch, [{"issue_number": 31, "pr_number": 310, "state": "pr_review_exhausted"}])
        payload = await build_activity(None, "UTC", now=NOW)
        assert payload["attention"] == []
        assert [e["running"] for e in payload["today"]] == [True]

    async def test_an_exhausted_pr_with_no_issue_joins_the_issue_its_runs_belong_to(
        self, session: AsyncSession, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        await add_run(session, issue="50", pr=500, status="failed", at=NOW - timedelta(hours=2))
        self.work_items(monkeypatch, [{"issue_number": None, "pr_number": 500, "state": "pr_review_exhausted"}])
        [item] = (await build_activity(None, "UTC", now=NOW))["attention"]
        assert (item["kind"], item["key"], item["issue_number"], item["pr_number"]) == (
            "review_exhausted",
            "issue:50",
            "50",
            500,
        )

    async def test_an_exhausted_pr_nothing_links_to_an_issue_is_keyed_by_the_pr(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self.work_items(monkeypatch, [{"issue_number": None, "pr_number": 501, "state": "pr_review_exhausted"}])
        [item] = (await build_activity(None, "UTC", now=NOW))["attention"]
        assert (item["key"], item["issue_number"]) == ("pr:501", None)

    async def test_a_watchdog_kill_is_attention_and_replaces_the_plain_failure(self, session: AsyncSession) -> None:
        run = await add_run(session, issue="14", status="failed", error="killed")
        await add_event(session, "watchdog", run_id=run.id, signal="no_output", action="kill")
        payload = await build_activity(None, "UTC", now=NOW)
        [item] = payload["attention"]
        assert item["kind"] == "watchdog_kill"
        assert item["text"] == "I need you: I stopped a stuck run, no output."
        assert item["issue_number"] == "14"


class TestKillAttention:
    async def test_a_kill_from_before_midnight_whose_run_ended_stopped_is_still_attention(
        self, session: AsyncSession
    ) -> None:
        run = await add_run(session, issue="14", status="stopped", at=NOW - timedelta(hours=26))
        await add_event(session, "watchdog", at=NOW - timedelta(hours=25), run_id=run.id, signal="x", action="kill")
        [item] = (await build_activity(None, "UTC", now=NOW))["attention"]
        assert (item["kind"], item["key"]) == ("watchdog_kill", "issue:14")

    async def test_a_kill_of_a_non_terminal_row_with_an_older_finished_success_is_still_shown(
        self, session: AsyncSession
    ) -> None:
        await add_run(session, issue="14", status="done", at=NOW - timedelta(hours=6))
        killed = await add_run(session, issue="14", status="running", at=NOW - timedelta(hours=2))
        await add_event(session, "watchdog", run_id=killed.id, signal="no_output", action="kill")
        [item] = (await build_activity(None, "UTC", now=NOW))["attention"]
        assert item["kind"] == "watchdog_kill"

    async def test_a_kill_of_a_non_terminal_row_is_settled_by_a_later_finished_run(self, session: AsyncSession) -> None:
        killed = await add_run(session, issue="14", status="running", at=NOW - timedelta(hours=5))
        await add_event(session, "watchdog", run_id=killed.id, signal="no_output", action="kill")
        await add_run(session, issue="14", status="done", at=NOW - timedelta(hours=1))
        assert (await build_activity(None, "UTC", now=NOW))["attention"] == []

    async def test_a_kill_naming_its_run_by_a_string_id_is_judged_like_any_other(self, session: AsyncSession) -> None:
        killed = await add_run(session, issue="14", status="stopped", at=NOW - timedelta(hours=5))
        await add_event(session, "watchdog", run_id=str(killed.id), signal="no_output", action="kill")
        [item] = (await build_activity(None, "UTC", now=NOW))["attention"]
        assert (item["key"], item["identity"]) == ("issue:14", f"watchdog_kill:issue:14:run:{killed.id}")
        await add_run(session, issue="14", status="done", at=NOW - timedelta(hours=1))
        assert (await build_activity(None, "UTC", now=NOW))["attention"] == []

    async def test_a_kill_with_no_run_expires_sooner_than_one_a_later_run_can_settle(
        self, session: AsyncSession
    ) -> None:
        await add_event(session, "watchdog", at=NOW - timedelta(days=1), signal="x", action="kill")
        await add_event(session, "watchdog", at=NOW - timedelta(days=5), signal="x", action="kill")
        [item] = (await build_activity(None, "UTC", now=NOW))["attention"]
        assert item["kind"] == "watchdog_kill"


class TestOneDefinitionOfFinished:
    def test_the_history_and_the_feed_share_one_terminal_set(self) -> None:
        assert work_service._TERMINAL == TASK_RUN_TERMINAL
        assert "awaiting_approval" in TASK_RUN_TERMINAL


class TestStaleAndMergedStates:
    async def test_a_days_old_running_row_is_not_working_and_does_not_hide_the_failure(
        self, session: AsyncSession
    ) -> None:
        await add_run(session, issue="9", status="failed", at=NOW - timedelta(hours=40), error="boom")
        await add_run(session, issue="9", status="running", at=NOW - timedelta(hours=30))
        payload = await build_activity(None, "UTC", now=NOW)
        assert [a["kind"] for a in payload["attention"]] == ["failed"]
        assert all(not e["running"] for e in payload["today"])

    async def test_a_recent_running_row_still_hides_the_failure(self, session: AsyncSession) -> None:
        await add_run(session, issue="9", status="failed", at=NOW - timedelta(hours=3), error="boom")
        await add_run(session, issue="9", status="running", at=NOW - timedelta(minutes=5))
        payload = await build_activity(None, "UTC", now=NOW)
        assert payload["attention"] == []
        assert [e["running"] for e in payload["today"]] == [True]

    async def test_an_exhausted_item_of_a_group_that_merged_is_dropped_and_forgotten(
        self, session: AsyncSession, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        items = [{"issue_number": 31, "pr_number": 310, "state": "pr_review_exhausted"}]
        TestAttention.work_items(monkeypatch, items)
        [before] = (await build_activity(None, "UTC", now=NOW))["attention"]
        assert before["kind"] == "review_exhausted"
        # The merge write drops the snapshot, and the group has merged since.
        await add_run(session, role="command:integrate-pr", issue="31", pr=310, handoff=MERGED)
        TestAttention.work_items(monkeypatch, None)
        payload = await build_activity(None, "UTC", now=NOW)
        assert payload["attention"] == []
        assert by_key(payload)["issue:31"]["text"] == "Merged."
        # Forgotten: with the snapshot still absent, a later read has no budget left to offer.
        assert (await build_activity(None, "UTC", now=NOW))["attention"] == []

    async def test_the_exhausted_identity_survives_an_unrelated_later_run(
        self, session: AsyncSession, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        await add_run(session, role="command:address-pr", issue="31", pr=310, at=NOW - timedelta(hours=3))
        TestAttention.work_items(monkeypatch, [{"issue_number": 31, "pr_number": 310, "state": "pr_review_exhausted"}])
        [before] = (await build_activity(None, "UTC", now=NOW))["attention"]
        await add_run(session, role="command:rebase", issue="31", pr=310, at=NOW - timedelta(hours=1))
        [after] = (await build_activity(None, "UTC", now=NOW))["attention"]
        assert after["identity"] == before["identity"]
        assert before["identity"].startswith("review_exhausted:issue:31:pr:310:run:")


class TestNoModelCalls:
    def test_the_modules_do_not_import_a_provider_or_runtime(self) -> None:
        """A module that bound ``get_provider`` by name would bypass the patches below, so the imports are checked."""
        for module in (feed_activity_service, feed_narration):
            source = inspect.getsource(module)
            assert not re.search(r"^\s*(from|import)\s+sova\.(llm|core\.agent_dispatch)", source, re.MULTILINE)
            assert not {"get_provider", "get_runtime", "dispatch_prompt"} & set(vars(module))


class TestBackground:
    async def test_events_are_counted_by_kind_and_a_warning_is_not_a_kill(self, session: AsyncSession) -> None:
        await add_event(session, "rate_limit")
        await add_event(session, "rate_limit")
        await add_event(session, "watchdog", run_id=1, signal="slow_step", action="warn")
        payload = await build_activity(None, "UTC", now=NOW)
        assert payload["attention"] == []
        assert {b["kind"]: (b["count"], b["text"]) for b in payload["background"]} == {
            "rate_limit": (2, "2 GitHub rate limit events."),
            "watchdog": (1, "1 watchdog warning."),
        }

    async def test_each_confirmed_conversation_action_is_its_own_today_line(self, session: AsyncSession) -> None:
        # Each record is what the confirm path emits for its kind: the issue comes from the params, never the kind.
        for title, kind, params, outcome, at in (
            (
                "Done from a conversation: Clean up after #42",
                "cleanup_after_run",
                {"issue": "42"},
                "executed",
                NOW - timedelta(hours=3),
            ),
            ("Done from a conversation: Stop run #7", "stop_run", {"run_id": 7}, "executed", NOW - timedelta(hours=2)),
            (
                "Failed from a conversation: Start the developer agent on #43. Budget exceeded for #43",
                "start_run",
                {"issue": 43, "role": "developer"},
                "failed",
                NOW - timedelta(hours=1),
            ),
        ):
            session.add(
                FeedEventRecord(
                    severity="error" if outcome == "failed" else "info",
                    title=title,
                    category="conversation",
                    metadata_json={"kind": kind, "params": params, "confirmed_by": "octo", "outcome": outcome},
                    created_at=at,
                )
            )
        await session.commit()

        payload = await build_activity(None, "UTC", now=NOW)

        assert payload["background"] == []
        lines = [entry for entry in payload["today"] if entry["key"].startswith("event:")]
        assert [(e["text"], e["issue_number"], e["state"]) for e in lines] == [
            ("Failed from a conversation: Start the developer agent on #43. Budget exceeded for #43", "43", "failed"),
            ("Done from a conversation: Stop run #7", None, "finished"),
            ("Done from a conversation: Clean up after #42", "42", "finished"),
        ]

    async def test_events_that_narrate_a_run_and_yesterdays_events_are_not_background(
        self, session: AsyncSession
    ) -> None:
        await add_event(session, "agent")
        await add_event(session, "handoff")
        await add_event(session, "rate_limit", at=NOW - timedelta(days=1))
        assert (await build_activity(None, "UTC", now=NOW))["background"] == []


class TestPeriods:
    async def test_past_days_weeks_and_months_come_from_runs_older_than_the_feed_retention(
        self, session: AsyncSession
    ) -> None:
        # NOW is Monday 23 Nov 2026.
        await add_run(
            session,
            role="command:integrate-pr",
            issue="1",
            at=datetime(2026, 11, 22, 10, tzinfo=timezone.utc),
            handoff=MERGED,
            cost="1.5",
        )
        await add_run(session, issue="2", status="failed", at=datetime(2026, 11, 22, 11, tzinfo=timezone.utc), cost="2")
        await add_run(session, issue="3", at=datetime(2026, 11, 18, 10, tzinfo=timezone.utc))
        await add_run(session, issue="4", at=datetime(2026, 6, 3, 10, tzinfo=timezone.utc), cost="0.25")
        payload = await build_activity(None, "UTC", now=NOW)
        lines = {p["key"]: (p["text"], p["from"], p["to"]) for p in payload["periods"]}
        assert lines == {
            "yesterday": (
                "Yesterday: I worked on 2 issues and merged 1, 1 run failed, $3.50.",
                "2026-11-22",
                "2026-11-22",
            ),
            "week-1": ("Last week: I worked on 1 issue and merged nothing, $0.00.", "2026-11-16", "2026-11-21"),
            "month-2026-06": ("June: I worked on 1 issue and merged nothing, $0.25.", "2026-06-01", "2026-06-30"),
        }

    async def test_a_period_counts_an_issue_once_however_many_runs_it_had(self, session: AsyncSession) -> None:
        yesterday = NOW - timedelta(days=1)
        await add_run(session, issue="5", pr=50, at=yesterday)
        await add_run(session, role="reviewer", issue="5", at=yesterday + timedelta(minutes=30))
        await add_run(session, role="command:address-pr", pr=50, at=yesterday + timedelta(hours=1))
        [line] = (await build_activity(None, "UTC", now=NOW))["periods"]
        assert line["text"] == "Yesterday: I worked on 1 issue and merged nothing, $0.00."

    async def test_a_second_request_inside_the_ttl_reuses_the_period_lines(self, session: AsyncSession) -> None:
        await add_run(session, issue="1", at=NOW - timedelta(days=1))
        first = await build_activity(None, "UTC", now=NOW)
        await add_run(session, issue="2", at=NOW - timedelta(days=1))
        assert (await build_activity(None, "UTC", now=NOW))["periods"] == first["periods"]
        feed_activity_service.reset_activity_cache()
        assert (await build_activity(None, "UTC", now=NOW))["periods"] != first["periods"]

    async def test_a_past_days_entries_are_evicted_when_a_new_one_is_stored(self, session: AsyncSession) -> None:
        await add_run(session, issue="1", at=NOW - timedelta(days=1))
        await build_activity(None, "UTC", now=NOW)
        await build_activity(None, "Europe/Bratislava", now=NOW)
        assert len(feed_activity_service._periods_cache) == 2
        await build_activity(None, "UTC", now=NOW + timedelta(days=1))
        assert {key[2] for key in feed_activity_service._periods_cache} == {(NOW + timedelta(days=1)).date()}

    async def test_period_lines_with_no_ranges_runs_no_query(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(feed_activity_service, "_period_ranges", lambda *_a: [])
        # A session that would fail on any use proves the guard returns before querying.
        assert await feed_activity_service._period_lines(None, NOW.date(), resolve_zone("UTC")) == []  # type: ignore[arg-type]


class TestHandoffMatching:
    def test_matches_handoff_rejects_a_non_dict_entry(self) -> None:
        assert not feed_activity_service._matches_handoff(["#1"], "1", None)

    def test_matches_handoff_by_issue_ignores_the_pr(self) -> None:
        assert feed_activity_service._matches_handoff({"issue": "#7", "pr_number": 9}, "7", 3)
        assert not feed_activity_service._matches_handoff({"issue": "8", "pr_number": 3}, "7", 3)

    def test_matches_handoff_by_pr_only_without_an_issue(self) -> None:
        assert feed_activity_service._matches_handoff({"pr_number": 3}, None, 3)
        assert not feed_activity_service._matches_handoff({"pr_number": 3}, None, None)

    @pytest.mark.parametrize("pr_number", [70, "70"])
    async def test_an_issue_keyed_item_falls_back_to_a_handoff_started_from_the_pr(
        self, session: AsyncSession, monkeypatch: pytest.MonkeyPatch, pr_number: object
    ) -> None:
        await add_run(session, role="researcher", status="awaiting_approval", issue="8", pr=70)
        handoffs = [{"pr_number": pr_number, "next_actions": [{"id": "address-review", "label": "Address review"}]}]
        monkeypatch.setattr(
            feed_activity_service,
            "peek_snapshot",
            lambda kind, _dir: SimpleNamespace(payload={"handoffs": handoffs}) if kind == "handoff" else None,
        )
        [item] = (await build_activity(None, "UTC", now=NOW))["attention"]
        assert item["key"] == "issue:8"
        assert item["action"]["ref"] == "pr:70"
        assert item["action"]["confirm_text"] == "Address review on PR #70?"

    def test_offered_action_asks_to_confirm_an_integrate_command(self) -> None:
        offered = feed_activity_service._offered_action({"id": "merge", "command": "/integrate-pr 5"}, "pr:5")
        assert offered is not None
        assert {k: offered[k] for k in ("id", "label", "ref", "confirm")} == {
            "id": "merge",
            "label": "merge",
            "ref": "pr:5",
            "confirm": True,
        }


class TestTitles:
    async def test_a_title_reaches_the_entry_and_a_failed_lookup_leaves_the_bare_number(
        self, session: AsyncSession, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        await add_run(session, issue="1", pr=10)
        await add_run(session, issue="2", pr=20)

        async def titles(_dir: object, issues: object, _prs: object) -> tuple[dict, dict]:
            return {"1": "Add the thing"}, {}

        monkeypatch.setattr(work_history_service, "resolve_titles", titles)
        payload = await build_activity(None, "UTC", now=NOW)
        assert {k: e["title"] for k, e in by_key(payload).items()} == {"issue:1": "Add the thing", "issue:2": None}


class TestEndpoint:
    @pytest.mark.parametrize("tz", [None, "Nope/Zone"])
    async def test_a_missing_or_unknown_zone_is_not_a_client_error(self, client: AsyncClient, tz: str | None) -> None:
        res = await client.get("/api/feed/activity", params={"tz": tz} if tz else None)
        assert res.status_code == 200
        assert res.json()["tz"] == "UTC"
