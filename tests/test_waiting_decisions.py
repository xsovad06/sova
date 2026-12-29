"""A PR whose address cycle left findings for the operator waits on their decision, not on another cycle (#1717).

PR #1715: two findings were left for the operator after round 2, the card said "Changes Requested" with Address PR
first, and the two reruns stopped on the same findings. The state comes from SOVA's own summary markers and the open
thread ids of the batched PR query only; no model decides it and no extra GitHub call is made for it.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from sova.config.models import ProjectConfig, SupervisorConfig
from sova.core.steps.post_review_summary import _action
from sova.dashboard.services.work_item_service import _build_pr_item
from sova.git.pr import get_pr_review_data
from sova.supervisor.progression import PRInfo, ProgressionAction, TaskProgressionEngine
from sova.utils.review_markers import QUESTION_LABEL, RESOLVED_QUESTION_LABEL, format_address_summary
from sova.work.pr_state import _enrich_pr
from sova.work.state import (
    WorkItemState,
    WorkStage,
    build_pr_facts,
    describe_reason_chain,
    get_actions,
    resolve_next_action,
    waiting_on_operator,
    work_stage,
)
from sova.work.verdict import TRUNCATED_KEY, UNRESOLVED_KEY, parse_review_history

_ME = "sova-bot"
_HEAD = "a" * 40
_OLD = "b" * 40
_QUESTION = "Widen the scope to reach 20%, or accept 16% and lower the target?"


def _row(ref: str, *, question: str = _QUESTION, comment_id: int | None = 991) -> dict:
    return {
        "file": "docs/x.md",
        "line": 201,
        "description": "The 20% target is not met",
        "action": f"Needs input (open): {question}",
        "waiting": [(ref, comment_id)],
    }


def _summary(*rows: dict, head: str = _HEAD, at: str = "2026-12-18T10:00:00Z", author: str = _ME, **extra) -> dict:
    body = format_address_summary(list(rows), head_sha=head)
    return {"state": "COMMENTED", "body": body, "submitted_at": at, "author": author, **extra}


def _verdict_review(verdict: str, *, at: str, head: str = _HEAD) -> dict:
    body = f"<!-- sova-review: {verdict} sha={head} -->\nFindings"
    return {"state": "COMMENTED", "body": body, "submitted_at": at, "author": _ME}


def _pr(*open_threads: str, **overrides: object) -> dict:
    return {
        "number": 7,
        "state": "OPEN",
        "mergeable": "MERGEABLE",
        "merge_state": "CLEAN",
        "ci_status": "passed",
        "head_sha": _HEAD,
        "computed_state": "awaiting_review",
        "thread_total": 5,
        "thread_resolved": 5 - len(open_threads),
        "unresolved_thread_ids": list(open_threads),
        **overrides,
    }


def _resolve(pr: dict, reviews: list[dict], **facts: object):
    verdict = parse_review_history(reviews, trusted_login=_ME)
    return resolve_next_action(build_pr_facts(pr, verdict, external_reviews_enabled=False, **facts))


class TestWaitingFindingsOfTheHistory:
    def test_the_newest_summary_names_what_waits_and_on_which_head(self) -> None:
        reviews = [
            _summary(_row("thread:T9"), head=_OLD, at="2026-12-17T10:00:00Z"),
            _summary({"description": "fixed one", "action": "Fixed in abc1234."}, _row("thread:T1")),
        ]
        verdict = parse_review_history(reviews, trusted_login=_ME)

        assert verdict["waiting_sha"] == _HEAD
        (row,) = verdict["waiting_findings"]
        assert row["thread_ids"] == ["T1"]
        assert row["question"] == _QUESTION
        assert row["finding"] == "docs/x.md:201: The 20% target is not met"

    def test_a_newer_summary_with_nothing_left_clears_it(self) -> None:
        reviews = [
            _summary(_row("thread:T1"), at="2026-12-17T10:00:00Z"),
            _summary({"description": "d", "action": "Fixed in abc1234."}, at="2026-12-18T10:00:00Z"),
        ]
        assert parse_review_history(reviews, trusted_login=_ME)["waiting_findings"] == []

    def test_it_outlives_a_later_review(self) -> None:
        """A re-review of the same head answers nobody's question, whatever its verdict."""
        reviews = [_summary(_row("thread:T1")), _verdict_review("approve", at="2026-12-19T10:00:00Z")]
        verdict = parse_review_history(reviews, trusted_login=_ME)

        assert verdict["verdict"] == "approve"
        assert len(verdict["waiting_findings"]) == 1

    @pytest.mark.parametrize(
        ("review", "trusted"),
        [
            (_summary(_row("thread:T1"), author="outsider"), _ME),
            (_summary(_row("thread:T1"), state="DISMISSED"), _ME),
            (_summary(_row("thread:T1")), ""),
            (
                {
                    "state": "COMMENTED",
                    "body": "As SOVA wrote:\n" + _summary(_row("thread:T1"))["body"],
                    "submitted_at": "2026-12-18T10:00:00Z",
                    "author": _ME,
                },
                _ME,
            ),
        ],
        ids=["another-author", "dismissed", "no-trusted-login", "quoted-in-a-review"],
    )
    def test_only_sovas_own_summary_counts(self, review: dict, trusted: str) -> None:
        assert parse_review_history([review], trusted_login=trusted)["waiting_findings"] == []


class TestWaitingOnOperator:
    @pytest.mark.parametrize(
        ("pr", "waiting"),
        [
            (_pr("T1", "T2"), 2),
            (_pr("T1"), 1),
            (_pr(), 0),
            (_pr("T1", "T2", "T3"), 0),
            (_pr("T1", head_sha=_OLD), 0),
            (_pr("T1", unresolved_thread_ids=None), None),
        ],
        ids=["both-open", "one-resolved", "all-resolved", "a-new-thread", "a-new-head", "threads-unread"],
    )
    def test_what_still_waits(self, pr: dict, waiting: int | None) -> None:
        verdict = parse_review_history([_summary(_row("thread:T1"), _row("thread:T2"))], trusted_login=_ME)
        found = waiting_on_operator(verdict, pr)
        assert (None if found is None else len(found)) == waiting

    def test_one_resolved_and_one_new_thread_leave_the_count_the_same_and_still_yield(self) -> None:
        verdict = parse_review_history([_summary(_row("thread:T1"), _row("thread:T2"))], trusted_login=_ME)
        before, after = _pr("T1", "T2"), _pr("T1", "T3")

        assert before["thread_resolved"] == after["thread_resolved"]
        assert len(waiting_on_operator(verdict, before)) == 2
        assert waiting_on_operator(verdict, after) == []

    def test_a_claim_with_no_thread_waits_until_the_head_moves(self) -> None:
        verdict = parse_review_history([_summary(_row("comment:9@abcdef12", comment_id=None))], trusted_login=_ME)
        assert len(waiting_on_operator(verdict, _pr())) == 1
        assert waiting_on_operator(verdict, _pr(head_sha=_OLD)) == []

    def test_a_report_restating_its_thread_settles_with_it(self) -> None:
        row = _row("thread:T1")
        row["waiting"].append(("comment:9#f_1a", None))
        verdict = parse_review_history([_summary(row)], trusted_login=_ME)

        assert len(waiting_on_operator(verdict, _pr("T1"))) == 1
        assert waiting_on_operator(verdict, _pr()) == []


class TestResolution:
    _REVISED = _verdict_review("revise", at="2026-12-17T09:00:00Z", head=_OLD)

    def test_a_pr_left_for_the_operator_needs_their_decision(self) -> None:
        pr, reviews = _pr("T1", "T2"), [self._REVISED, _summary(_row("thread:T1"), _row("thread:T2"))]
        resolution = _resolve(pr, reviews, max_address_cycles=3)

        assert resolution.state is WorkItemState.PR_NEEDS_DECISION
        assert resolution.action_id is None
        assert "2 findings wait for your decision." in resolution.merge_blockers

    @pytest.mark.parametrize("cycles", [3, 5])
    def test_it_outranks_a_spent_budget(self, cycles: int) -> None:
        review = _verdict_review("revise", at="2026-12-10T10:00:00Z", head=_OLD)
        history = [review, *(_summary(head=_OLD, at=f"2026-12-1{n}T10:00:00Z") for n in range(1, cycles))]
        settled = {"description": "The 20% target is not met", "action": "Declined: out of scope"}

        spent = _resolve(_pr("T1"), [*history, _summary(settled)], max_address_cycles=3)
        assert spent.state is WorkItemState.PR_REVIEW_EXHAUSTED
        waiting = _resolve(_pr("T1"), [*history, _summary(_row("thread:T1"))], max_address_cycles=3)
        assert waiting.state is WorkItemState.PR_NEEDS_DECISION

    @pytest.mark.parametrize(
        ("pr", "later", "state"),
        [
            (_pr("T1", ci_status="failed"), [], WorkItemState.PR_CI_FAILED),
            (_pr("T1", ci_status="pending"), [], WorkItemState.PR_CI_RUNNING),
            (_pr("T1", mergeable="CONFLICTING"), [], WorkItemState.PR_CONFLICTED),
            (_pr("T1", is_draft=True), [], WorkItemState.PR_DRAFT),
            (_pr("T1", computed_state="changes_requested"), [], WorkItemState.PR_EXTERNAL_CHANGES),
            (_pr("T1", "T3"), [], WorkItemState.PR_EXTERNAL_CHANGES),
            (_pr("T1"), [_verdict_review("revise", at="2026-12-19T10:00:00Z")], WorkItemState.PR_SOVA_CHANGES),
            (_pr("T1"), [_verdict_review("approve", at="2026-12-19T10:00:00Z")], WorkItemState.PR_NEEDS_DECISION),
            (_pr("T1", head_sha=_OLD), [], WorkItemState.PR_EXTERNAL_CHANGES),
            (_pr(), [], WorkItemState.PR_REVIEW_ADDRESSED),
            (_pr("T1", unresolved_thread_ids=None), [], WorkItemState.PR_AWAITING_REVIEW),
        ],
        ids=[
            "ci-failed",
            "ci-running",
            "conflicts",
            "draft",
            "external-change-request",
            "a-finding-raised-since",
            "sova-asks-for-changes-since",
            "sova-approves-since",
            "a-new-head",
            "every-thread-resolved",
            "threads-unread",
        ],
    )
    def test_what_it_yields_to(self, pr: dict, later: list[dict], state: WorkItemState) -> None:
        resolution = _resolve(pr, [self._REVISED, _summary(_row("thread:T1")), *later], max_address_cycles=3)
        assert resolution.state is state

    def test_a_cycle_that_pushed_nothing_still_needs_the_decision(self) -> None:
        """The revise verdict and the later summary sit on the same head."""
        reviews = [_verdict_review("revise", at="2026-12-17T09:00:00Z"), _summary(_row("thread:T1"))]
        assert _resolve(_pr("T1"), reviews, max_address_cycles=3).state is WorkItemState.PR_NEEDS_DECISION

    def test_unread_threads_hold_the_pr_and_say_so(self) -> None:
        verdict = parse_review_history([_summary(_row("thread:T1"))], trusted_login=_ME)
        facts = build_pr_facts(_pr("T1", unresolved_thread_ids=None), verdict, external_reviews_enabled=False)
        resolution = resolve_next_action(facts)

        assert resolution.action_id is None
        assert "Could not check whether findings wait for your decision." in resolution.merge_blockers
        assert describe_reason_chain(resolution.reason_chain, facts)[-1].startswith("could not check whether")

    @pytest.mark.parametrize(
        ("truncated", "state"),
        [(False, WorkItemState.PR_AWAITING_REVIEW), (True, WorkItemState.PR_EXTERNAL_CHANGES)],
        ids=["unread", "past-the-window"],
    )
    def test_an_unread_history_is_unknown_with_no_budget(self, truncated: bool, state: WorkItemState) -> None:
        verdict = {UNRESOLVED_KEY: True, TRUNCATED_KEY: truncated}
        facts = build_pr_facts(_pr("T1"), verdict, external_reviews_enabled=False, max_address_cycles=0)
        resolution = resolve_next_action(facts)

        assert facts.waiting_findings == (0 if truncated else None)
        assert resolution.state is state
        if not truncated:
            assert resolution.action_id is None

    def test_the_pipelines_question_row_reads_back_as_asked(self) -> None:
        question = "widen the scope, or lower the target."
        row = _row("thread:T1")
        row["action"] = _action({"ref": "thread:T1"}, {"status": "needs_input", "reply": question}, [], MagicMock())
        (found,) = parse_review_history([_summary(row)], trusted_login=_ME)["waiting_findings"]

        assert found["question"] == question

    @pytest.mark.parametrize("label", [QUESTION_LABEL, RESOLVED_QUESTION_LABEL])
    def test_a_finish_address_question_row_reads_back_as_asked(self, label: str) -> None:
        row = {**_row("thread:T1"), "action": f"{label}: {_QUESTION}"}
        (found,) = parse_review_history([_summary(row)], trusted_login=_ME)["waiting_findings"]

        assert found["question"] == _QUESTION

    def test_a_bots_standing_change_request_keeps_its_own_state(self) -> None:
        """/integrate-pr refuses while it stands, so only the bot's re-review moves the PR on."""
        reviews = [_verdict_review("approve", at="2026-12-19T10:00:00Z"), _summary(_row("comment:9@abcdef12"))]
        resolution = _resolve(_pr(computed_state="awaiting_bot_rereview"), reviews)
        assert resolution.state is WorkItemState.PR_AWAITING_BOT_REREVIEW

    def test_the_reason_names_how_many_wait(self) -> None:
        verdict = parse_review_history([_summary(_row("thread:T1"))], trusted_login=_ME)
        facts = build_pr_facts(_pr("T1"), verdict, external_reviews_enabled=False)
        resolution = resolve_next_action(facts)

        reasons = describe_reason_chain(resolution.reason_chain, facts)
        assert reasons[-1] == "1 finding waits for your decision: the address cycle left it on purpose (head aaaaaaa)"

    def test_no_agent_is_the_primary_action(self) -> None:
        primary, secondary = get_actions(WorkItemState.PR_NEEDS_DECISION, issue_number="5", pr_number=7)

        assert primary is None
        assert [a["id"] for a in secondary] == ["address_pr", "review_pr", "integrate"]
        assert work_stage(WorkItemState.PR_NEEDS_DECISION) is WorkStage.NEEDS


class TestTheCard:
    def _item(self, *, cycles: int, cap: int, url: str = "https://github.com/o/r/pull/7") -> dict:
        earlier = [_summary(head=_OLD, at=f"2026-12-1{n}T10:00:00Z") for n in range(1, cycles)]
        review = _verdict_review("revise", at="2026-12-10T10:00:00Z", head=_OLD)
        rows = [_row("thread:T1"), _row("comment:9@abcdef12", question="Which name?", comment_id=None)]
        verdict = parse_review_history([review, *earlier, _summary(*rows)], trusted_login=_ME)
        return _build_pr_item(_pr("T1", url=url), None, None, "5", sova_verdict=verdict, max_address_cycles=cap)

    def test_it_lists_each_finding_with_its_question_and_link(self) -> None:
        item = self._item(cycles=1, cap=3)

        assert (item["state"], item["state_label"]) == ("pr_needs_decision", "Needs your decision")
        finding = "docs/x.md:201: The 20% target is not met"
        assert item["waiting_findings"] == [
            {"finding": finding, "question": _QUESTION, "url": "https://github.com/o/r/pull/7#discussion_r991"},
            {"finding": finding, "question": "Which name?", "url": "https://github.com/o/r/pull/7#issuecomment-9"},
        ]
        assert item["matched_reason"].startswith("2 findings wait for your decision")

    @pytest.mark.parametrize(
        ("cycles", "cap", "sentence"),
        [
            (2, 3, "uses cycle 3 of 3 of this PR's address budget."),
            (3, 3, "This PR's address budget (3) is used up; a run that pushes a change is cycle 4."),
            (2, 0, "is this PR's address cycle 3 (no limit is set)."),
        ],
    )
    def test_address_pr_asks_first_and_names_the_cycle(self, cycles: int, cap: int, sentence: str) -> None:
        item = self._item(cycles=cycles, cap=cap)

        assert item["primary_action"] is None
        by_id = {a["id"]: a for a in item["secondary_actions"]}
        confirm = by_id["address_pr"]["confirm"]
        assert "left 2 findings for you on purpose" in confirm["message"]
        assert confirm["message"].endswith(sentence)
        assert "confirm" not in by_id["review_pr"]
        # Integrate keeps its own prompt, which names what is still open.
        assert "2 findings wait for your decision." in by_id["integrate"]["merge_blockers"]


class TestBatchedThreadIds:
    async def test_the_batched_query_reads_the_open_thread_ids(self, monkeypatch: pytest.MonkeyPatch) -> None:
        threads = {
            "totalCount": 2,
            "nodes": [{"id": "T1", "isResolved": True}, {"id": "T2", "isResolved": False}],
        }
        payload = {"data": {"repository": {"pr7": {"headRefOid": _HEAD, "reviewThreads": threads}}}}
        gh = AsyncMock(return_value=MagicMock(success=True, stdout=json.dumps(payload)))
        monkeypatch.setattr("sova.git.pr.run", gh)
        monkeypatch.setattr("sova.git.pr.resolve_gh_env", AsyncMock(return_value=None))

        data = await get_pr_review_data([7], repo="owner/repo")

        assert data[7].unresolved_thread_ids == ["T2"]
        gh.assert_awaited_once()
        assert "nodes { id isResolved }" in gh.await_args.args[-1]

    async def test_a_truncated_page_reads_as_unknown(self, monkeypatch: pytest.MonkeyPatch) -> None:
        threads = {"totalCount": 101, "pageInfo": {"hasNextPage": True}, "nodes": [{"id": "T1", "isResolved": False}]}
        payload = {"data": {"repository": {"pr7": {"headRefOid": _HEAD, "reviewThreads": threads}}}}
        gh = AsyncMock(return_value=MagicMock(success=True, stdout=json.dumps(payload)))
        monkeypatch.setattr("sova.git.pr.run", gh)
        monkeypatch.setattr("sova.git.pr.resolve_gh_env", AsyncMock(return_value=None))

        data = await get_pr_review_data([7], repo="owner/repo")

        # No partial id list: an unknown page resolves like unread threads (TestResolution "threads-unread").
        assert data[7] is None

    @pytest.mark.parametrize(("ids", "listed"), [(["T2"], ["T2"]), ([], []), (None, None)])
    def test_the_pr_row_carries_them_and_unread_is_not_none_open(self, ids: list | None, listed: list | None) -> None:
        raw = {"number": 7, "_thread_counts": None if ids is None else (2, 1), "_unresolved_thread_ids": ids}
        assert _enrich_pr(raw, 0.0)["unresolved_thread_ids"] == listed


class TestSupervisorParks:
    @pytest.mark.parametrize(
        ("open_threads", "spawned"),
        [(("T1",), False), (("T1", "T3"), True), (None, False)],
        ids=["waiting", "new-thread", "threads-unread"],
    )
    async def test_it_starts_no_run_on_a_pr_that_waits(
        self, tmp_path: Path, open_threads: tuple[str, ...] | None, spawned: bool
    ) -> None:
        """Every automatic action is on: only the new state keeps the supervisor off the PR."""
        supervisor = SupervisorConfig(auto_address_review=True, auto_integrate=True)
        engine = TaskProgressionEngine(
            config=ProjectConfig(supervisor=supervisor),
            adapter=AsyncMock(),
            project_dir=tmp_path,
            session_factory=MagicMock(),
        )
        engine._find_pr_for_issue = AsyncMock(return_value=PRInfo(number=7, url=""))
        pr = _pr(unresolved_thread_ids=None) if open_threads is None else _pr(*open_threads)
        engine._fetch_enriched_pr = AsyncMock(return_value=pr)
        verdict = parse_review_history([_summary(_row("thread:T1"))], trusted_login=_ME)
        with patch("sova.supervisor.progression.resolve_sova_verdict", new=AsyncMock(return_value=verdict)):
            action, _ = await engine._refine_in_review_action(42)

        assert action is (ProgressionAction.SPAWN_ADDRESS_PR if spawned else ProgressionAction.CHECKPOINT_NEEDED)
