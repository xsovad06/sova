"""An /address-pr run that stops on findings only the operator can decide ends as done, and says so (#1717).

On PR #1715 two such runs pushed nothing, rewrote the summary already on that head, and were recorded as failed
("address-pr completed without pushing changes").
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from sova.adapters.review_threads import (
    ReviewSnapshot,
    RoundContext,
    apply_dispositions,
    build_findings,
    claim_fingerprint,
    verify_decisions,
)
from sova.config.models import ProjectConfig
from sova.core.state import TaskStatus
from sova.git.pr import PRReviewData
from sova.ipc.notifications import NotificationKind
from sova.runs.finalize import _downgrade_unproven_run, _notify_exit
from sova.runs.outcome import OutcomeValidation, _validate_address_pr
from sova.runs.pool import AgentState
from sova.utils.review_markers import format_address_summary

_ME = "sova-bot"
_HEAD = "0123456789abcdef0123456789abcdef01234567"
_OTHER = "f" * 40
_START = datetime(2026, 12, 17, 21, 30, tzinfo=UTC)
_BEFORE, _DURING = "2026-12-17T21:10:14Z", "2026-12-17T21:53:04Z"
_NO_PUSH = "address-pr completed without pushing changes"

_ASKED = {"description": "the target", "action": "Needs input (open): Which one?", "waiting": [("thread:T1", 1)]}
_ALREADY = {"description": "a nit", "action": "Already fixed at 0123456."}
_FIXED = {"description": "a bug", "action": "Fixed in 0123456."}
_DECLINED = {"description": "a bug", "action": "Declined: not reachable"}


def _summary(*rows: dict, head: str = _HEAD, at: str = _DURING, edited: str = "", author: str = _ME) -> dict:
    body = format_address_summary(list(rows), head_sha=head)
    return {"state": "COMMENTED", "body": body, "submitted_at": at, "edited_at": edited, "author": author}


def _agent(tmp_path: Path) -> AgentState:
    process = MagicMock()
    return AgentState(
        run_id=1,
        issue="1695",
        role="command:address-pr",
        process=process,
        pr_number=1715,
        pre_run_sha=_HEAD,
        project_dir=tmp_path,
        started_at_utc=_START,
    )


@pytest.fixture(autouse=True)
def _no_retry_delay() -> Iterator[None]:
    with patch("sova.runs.outcome._SUMMARY_RETRY_DELAY_SECONDS", 0):
        yield


async def _unpushed_summary() -> dict:
    """The summary SOVA's own writer posts for a cycle that reported one fix, asked one question and pushed nothing."""
    threads = [
        {
            "id": tid,
            "isResolved": False,
            "path": f"{tid}.py",
            "comments": {"nodes": [{"body": f"claim {tid}", "author": {"login": "reviewer"}}]},
        }
        for tid in ("T1", "T2")
    ]
    findings = build_findings(threads, [], sova_login=_ME)
    snapshot = ReviewSnapshot(findings, {t["id"]: t for t in threads}, [], sova_login=_ME, head_sha=_HEAD)
    tree = "3" * 40
    decisions = [
        {
            "ref": finding.ref,
            "status": status,
            "evidence": "T1.py:3 guards it",
            "reply": "Which one?",
            "fingerprint": claim_fingerprint(finding),
            "checked_head": _HEAD,
            "checked_tree": tree,
        }
        for finding, status in zip(findings, ("fixed", "needs_input"), strict=True)
    ]
    valid, pending = verify_decisions(
        decisions, snapshot, head_sha=_HEAD, local_head=_HEAD, local_tree=tree, pushed=False
    )
    adapter = AsyncMock()
    adapter.get_pr_reviews.return_value = []
    with patch("sova.adapters.external_reviews.reply_to_review_thread", new=AsyncMock(return_value=True)):
        await apply_dispositions(
            adapter=adapter,
            repo="owner/repo",
            pr_number=1715,
            github_user=_ME,
            head_sha=_HEAD,
            snapshot=snapshot,
            dispositions=valid,
            ci_line="",
            ci={},
            round_ctx=RoundContext(pushed=False, new_round=True, pending=pending),
        )
    body = adapter.post_pr_review.call_args.kwargs["body"]
    return {"state": "COMMENTED", "body": body, "submitted_at": _DURING, "edited_at": "", "author": _ME}


async def _validate(
    agent: AgentState,
    reviews: list[dict] | None,
    *,
    pushed: bool = False,
    repo: str = "owner/repo",
    login: str = _ME,
    unread_first: bool = False,
) -> OutcomeValidation:
    data = None if reviews is None else PRReviewData(0, 0, _HEAD, review_history=reviews)
    reads = [{1715: None}, {1715: data}] if unread_first else [{1715: data}] * 2
    config = ProjectConfig(github_repo=repo, github_user=login)
    with (
        patch("sova.runs.outcome._fetch_output_lines", new=AsyncMock(return_value=["output"])),
        patch("sova.runs.outcome._check_pr_pushed_via_sha", new=AsyncMock(return_value=(pushed, False))),
        patch("sova.runs.outcome._check_address_summary", new=AsyncMock(return_value=(True, False))),
        patch("sova.runs.outcome._check_pr_diff_guard", new=AsyncMock(return_value=OutcomeValidation(None))),
        patch("sova.runs.outcome.load_config", return_value=config),
        patch("sova.git.pr.get_pr_review_data", new=AsyncMock(side_effect=reads)),
        patch("sova.utils.gh.get_active_gh_user", new=AsyncMock(return_value="")),
    ):
        return await _validate_address_pr(1, agent)


class TestARunThatPushedNothing:
    @pytest.mark.parametrize(
        "review",
        [
            _summary(_ASKED),
            _summary(_ASKED, at=_BEFORE, edited=_DURING),
            _summary(_ASKED, _ALREADY, _DECLINED),
        ],
        ids=["posted-during-the-run", "rewrote-the-summary-on-this-head", "beside-settled-findings"],
    )
    async def test_it_is_done_when_it_left_a_finding_for_the_operator(self, tmp_path: Path, review: dict) -> None:
        assert await _validate(_agent(tmp_path), [review]) == OutcomeValidation(None, decisions_left=1)

    @pytest.mark.parametrize(
        "reviews",
        [
            [],
            [_summary(_ASKED, at=_BEFORE)],
            [_summary(_ASKED, at=_BEFORE, edited=_BEFORE)],
            [_summary(_ASKED, head=_OTHER)],
            [_summary(_ASKED, _FIXED)],
            [_summary(_ALREADY, _DECLINED)],
            [_summary(_ASKED, author="outsider")],
            [_summary(_ASKED, at=_BEFORE, edited=_DURING), _summary(_DECLINED, at="2026-12-17T21:55:00Z")],
        ],
        ids=[
            "no-summary",
            "summary-from-before-the-run",
            "last-edited-before-the-run",
            "summary-of-another-head",
            "claims-a-fix",
            "leaves-nothing-to-decide",
            "another-authors-marker",
            "a-newer-summary-leaves-nothing",
        ],
    )
    async def test_it_still_fails_otherwise(self, tmp_path: Path, reviews: list[dict]) -> None:
        assert await _validate(_agent(tmp_path), reviews) == OutcomeValidation(_NO_PUSH)

    async def test_an_unreadable_history_is_unknown_not_a_failure(self, tmp_path: Path) -> None:
        result = await _validate(_agent(tmp_path), None)
        assert result.network_blocked
        assert "could not be read" in result.failure_reason

    async def test_a_fix_reported_but_never_pushed_is_a_claimed_fix(self, tmp_path: Path) -> None:
        review = await _unpushed_summary()
        assert "Open: reported fixed, but no change was pushed." in review["body"]
        assert "Needs input (open): Which one?" in review["body"]
        assert await _validate(_agent(tmp_path), [review]) == OutcomeValidation(_NO_PUSH)

    async def test_an_unknown_login_is_unknown_not_a_failure(self, tmp_path: Path) -> None:
        """No login tells SOVA's own summary apart, so whether this run left one is not known."""
        result = await _validate(_agent(tmp_path), [_summary(_ASKED)], login="")
        assert result.network_blocked
        assert "could not be read" in result.failure_reason

    async def test_one_failed_read_is_tried_again(self, tmp_path: Path) -> None:
        result = await _validate(_agent(tmp_path), [_summary(_ASKED)], unread_first=True)
        assert result == OutcomeValidation(None, decisions_left=1)

    async def test_a_project_with_no_repo_has_no_summary_to_go_by(self, tmp_path: Path) -> None:
        assert await _validate(_agent(tmp_path), [_summary(_ASKED)], repo="") == OutcomeValidation(_NO_PUSH)


class TestARunThatPushed:
    @pytest.mark.parametrize(
        ("reviews", "left"),
        [([_summary(_FIXED, _ASKED)], 1), ([_summary(_FIXED)], 0), (None, None)],
        ids=["left-one", "left-none", "unreadable"],
    )
    async def test_it_reports_what_it_left_beside_its_fixes(
        self, tmp_path: Path, reviews: list[dict] | None, left: int | None
    ) -> None:
        result = await _validate(_agent(tmp_path), reviews, pushed=True)
        assert result == OutcomeValidation(None, decisions_left=left)


class TestTheNotification:
    @pytest.mark.parametrize(
        ("left", "kind", "text"),
        [
            (0, NotificationKind.FINISHED, None),
            (1, NotificationKind.NEEDS_HUMAN, "1 finding waits for your decision"),
            (2, NotificationKind.NEEDS_HUMAN, "2 findings wait for your decision"),
            (None, NotificationKind.NEEDS_HUMAN, "Could not check whether findings wait for your decision"),
        ],
    )
    async def test_a_run_that_left_findings_asks_for_a_person(
        self, tmp_path: Path, left: int | None, kind: NotificationKind, text: str | None
    ) -> None:
        agent = _agent(tmp_path)
        validation = AsyncMock(return_value=OutcomeValidation(None, decisions_left=left))
        with (
            patch("sova.runs.finalize._validate_command_outcome", new=validation),
            patch("sova.runs.finalize._validate_pipeline_outcome", new=AsyncMock(return_value=None)),
            patch("sova.runs.finalize._outcome_already_announced", new=AsyncMock(return_value=False)),
            patch("sova.runs.finalize.load_config", return_value=ProjectConfig()),
            patch("sova.ipc.notifications.notify") as notify,
        ):
            assert await _downgrade_unproven_run(agent) is None
            await _notify_exit(
                agent, TaskStatus.DONE, exit_code=0, cost=1.5, outcome_downgraded=False, status_changed=True
            )

        assert notify.call_args.kwargs["kind"] == kind
        message = notify.call_args.args[2]
        assert (text in message) if text else ("your decision" not in message)
        assert notify.call_args.kwargs["pr_number"] == 1715
