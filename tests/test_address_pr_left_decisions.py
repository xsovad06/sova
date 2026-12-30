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

from sova.config.models import ProjectConfig
from sova.core.state import TaskStatus
from sova.git.pr import PRReviewData
from sova.ipc.notifications import NotificationKind
from sova.runs.finalize import _downgrade_unproven_run, _notify_exit
from sova.runs.outcome import OutcomeValidation, _validate_address_pr
from sova.runs.pool import AgentState
from sova.utils.review_markers import decide_waiting_row, format_address_summary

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


def _answered_as_the_run_started() -> dict:
    """The operator's answer is written into the summary just before the run starts, within its first second."""
    summary = _summary(_ASKED, at=_BEFORE, edited="2026-12-17T21:30:00Z")
    return {**summary, "body": decide_waiting_row(summary["body"], "thread:T1", "The first.", accept=False)}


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
            [_answered_as_the_run_started()],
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
            "still-the-operators-answer-it-was-started-on",
        ],
    )
    async def test_it_still_fails_otherwise(self, tmp_path: Path, reviews: list[dict]) -> None:
        assert await _validate(_agent(tmp_path), reviews) == OutcomeValidation(_NO_PUSH)

    @pytest.mark.parametrize(("head", "done"), [(_HEAD, True), (_OTHER, False)], ids=["on-the-head", "of-another-head"])
    async def test_declining_as_the_operator_answered_is_done(self, tmp_path: Path, head: str, done: bool) -> None:
        body = format_address_summary([_DECLINED], head_sha=head, answer_kept=True)
        result = await _validate(_agent(tmp_path), [{**_summary(), "body": body}])
        assert result == (OutcomeValidation(None, decisions_left=0) if done else OutcomeValidation(_NO_PUSH))

    async def test_an_unreadable_history_is_unknown_not_a_failure(self, tmp_path: Path) -> None:
        result = await _validate(_agent(tmp_path), None)
        assert result.network_blocked
        assert "could not be read" in result.failure_reason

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
