"""A PR whose address cycle left findings for the operator waits on their decision, not on another cycle (#1717).

PR #1715: two findings were left for the operator after round 2, the card said "Changes Requested" with Address PR
first, and the two reruns stopped on the same findings. The state comes from SOVA's own summary markers and the open
thread ids of the batched PR query only; no model decides it and no extra GitHub call is made for it.
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from sova.config.models import ProjectConfig
from sova.core.steps.post_review_summary import _action
from sova.dashboard.services.work_item_service import _build_pr_item, verdict_rerun_note
from sova.git.pr import get_pr_review_data
from sova.utils.review_markers import decide_waiting_row, format_address_summary
from sova.work.state import (
    WorkItemState,
    build_pr_facts,
    describe_reason_chain,
    resolve_next_action,
    waiting_on_operator,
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
    def test_it_outlives_a_later_review(self) -> None:
        """A re-review of the same head answers nobody's question, whatever its verdict."""
        reviews = [_summary(_row("thread:T1")), _verdict_review("approve", at="2026-12-19T10:00:00Z")]
        verdict = parse_review_history(reviews, trusted_login=_ME)

        assert verdict["verdict"] == "approve"
        assert len(verdict["waiting_findings"]) == 1


class TestWaitingOnOperator:
    def test_a_claim_with_no_thread_waits_until_the_head_moves(self) -> None:
        verdict = parse_review_history([_summary(_row("comment:9@abcdef12", comment_id=None))], trusted_login=_ME)
        assert len(waiting_on_operator(verdict, _pr())) == 1
        assert waiting_on_operator(verdict, _pr(head_sha=_OLD)) == []


class TestResolution:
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
        url = "https://github.com/o/r/pull/7"
        versions = [w.pop("version") for w in item["waiting_findings"]]
        assert len(set(versions)) == 2
        assert item["waiting_findings"] == [
            {
                "ref": "thread:T1",
                "finding": finding,
                "question": _QUESTION,
                "answer": "",
                "url": f"{url}#discussion_r991",
            },
            {
                "ref": "comment:9@abcdef12",
                "finding": finding,
                "question": "Which name?",
                "answer": "",
                "url": f"{url}#issuecomment-9",
            },
        ]
        assert item["matched_reason"].startswith("2 findings wait for your decision")

    @pytest.mark.parametrize(
        ("cycles", "cap", "sentence"),
        [
            (2, 3, "A run that pushes a change is address cycle 3 of 3 of this PR."),
            (3, 3, "The limit of 3 address cycles is used up: a run that pushes a change is cycle 4."),
            (2, 0, "A run that pushes a change is address cycle 3 of this PR; no limit is set."),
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


class TestAfterTheOperatorDecided:
    def _resolution(self, *, accept: bool, open_threads: tuple[str, ...]):
        summary = _summary(_row("thread:T1"))
        summary["body"] = decide_waiting_row(summary["body"], "thread:T1", "Lower the target.", accept=accept)
        approved = _verdict_review("approve", at="2026-12-19T10:00:00Z")
        return _resolve(_pr(*open_threads), [approved, summary])

    def test_the_last_accepted_finding_takes_the_pr_out_of_the_waiting_state(self) -> None:
        assert self._resolution(accept=True, open_threads=()).state is WorkItemState.PR_READY_TO_MERGE

    def test_an_answered_finding_waits_until_a_run_acts_on_it(self) -> None:
        assert self._resolution(accept=False, open_threads=("T1",)).state is WorkItemState.PR_NEEDS_DECISION

    @pytest.mark.parametrize(
        ("answered", "says", "asks_first"),
        [
            (1, "1 finding waits for your decision", True),
            (2, "Your answers wait for a rerun", False),
        ],
    )
    def test_every_text_says_what_is_still_owed(self, answered: int, says: str, asks_first: bool) -> None:
        summary = _summary(_row("thread:T1"), _row("thread:T2", question="Which name?"))
        for ref in ("thread:T1", "thread:T2")[:answered]:
            summary["body"] = decide_waiting_row(summary["body"], ref, "Lower it.", accept=False)
        verdict = parse_review_history([summary], trusted_login=_ME)
        item = _build_pr_item(_pr("T1", "T2"), None, None, "5", sova_verdict=verdict, max_address_cycles=3)

        assert item["matched_reason"].startswith(says)
        assert ("on purpose" in item["matched_reason"]) is asks_first
        by_id = {a["id"]: a for a in item["secondary_actions"]}
        assert f"{says}." in by_id["integrate"]["merge_blockers"]
        assert ("confirm" in by_id["address_pr"]) is asks_first

    @pytest.mark.parametrize(
        ("cycles", "runtime", "note"),
        [
            (0, "claude-code", "A run that pushes a change is address cycle 1 of 2 of this PR."),
            (
                1,
                "claude-code",
                "A run that pushes a change is address cycle 2 of 2 of this PR, and no automatic review follows it.",
            ),
            (
                2,
                "claude-code",
                "The limit of 2 address cycles is used up: a run that pushes a change is cycle 3, "
                "and no automatic review follows it.",
            ),
            # The Codex address run is SOVA's pipeline, which ends by handing over to a review.
            (2, "codex", "The limit of 2 address cycles is used up: a run that pushes a change is cycle 3."),
        ],
    )
    def test_the_rerun_note_says_when_no_review_follows(self, cycles: int, runtime: str, note: str) -> None:
        config = ProjectConfig.model_validate(
            {"agent": {"runtime": runtime}, "pipeline": {"max_address_review_cycles": 2}}
        )
        assert verdict_rerun_note({"address_cycles": cycles + 1, "pre_push_cycles": 1}, config) == note

    def test_an_unread_history_gives_no_note(self) -> None:
        assert verdict_rerun_note({UNRESOLVED_KEY: True}, ProjectConfig()) == ""
