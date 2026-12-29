"""Tests for CodeRabbit review requests that wait for a free slot while the PR and the run go on."""

from __future__ import annotations

import asyncio
import os
import time
from collections.abc import AsyncIterator, Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import ModuleType
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

from sova.config.models import (
    CodeRabbitConfig,
    CodeRabbitQuotaConfig,
    ExternalReviewsConfig,
    PRMonitorConfig,
    ProjectConfig,
)
from sova.core.coderabbit_requests import (
    REQUEST_PENDING,
    REQUEST_POSTED,
    claim_request,
    heartbeat_path,
    pending_requests,
    queue_review_request,
    request_loop_alive,
    review_request_queued_at,
)
from sova.db.models import CodeRabbitEvent
from sova.db.session import get_session
from sova.git.pr import PROpenState
from sova.supervisor import review_requests
from sova.supervisor.coderabbit_quota import get_quota_status
from sova.supervisor.review_requests import ReviewRequestLoop, post_next_request
from sova.utils.shell import ShellResult

pytestmark = pytest.mark.usefixtures("reset_db_rows")

_REPO = "o/r"


def _config(*, quota: bool = True, trigger: bool = True, tools: list[str] | None = None) -> ProjectConfig:
    return ProjectConfig(
        github_repo=_REPO,
        coderabbit_quota=CodeRabbitQuotaConfig(enabled=quota, reviews_per_hour=1),
        external_reviews=ExternalReviewsConfig(
            enabled=True, tools=tools or ["coderabbit"], coderabbit=CodeRabbitConfig(trigger_review=trigger)
        ),
    )


def _beat(project_dir: Path, *, age: float = 0) -> None:
    path = heartbeat_path(project_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    os.utime(path, (time.time() - age, time.time() - age))


@pytest.fixture
def served(tmp_path: Path) -> Path:
    """A project whose review request loop is running in some server."""
    _beat(tmp_path)
    return tmp_path


async def _add(pr: int, kind: str, *, minutes_ago: float, review_id: str | None = None, slug: str = _REPO) -> None:
    async with await get_session() as session, session.begin():
        session.add(
            CodeRabbitEvent(
                pr_number=pr,
                event_type=kind,
                review_id=review_id if review_id is not None else f"{kind}-{pr}-{minutes_ago}",
                recorded_at=datetime.now(timezone.utc) - timedelta(minutes=minutes_ago),
                project_slug=slug,
            )
        )


async def _events() -> list[tuple[int, str]]:
    async with await get_session() as session:
        rows = await session.execute(
            select(CodeRabbitEvent.pr_number, CodeRabbitEvent.event_type).order_by(CodeRabbitEvent.id)
        )
        return [(pr, kind) for pr, kind in rows]


class _GitHub:
    """Answers the open-state lookup from *states* and records each ``gh pr comment``."""

    def __init__(self, states: dict[int, PROpenState], *, comment: ShellResult | None = None) -> None:
        self.states = states
        self.comment = comment if comment is not None else ShellResult(0, "", "")
        self.posted: list[int] = []

    async def open_state(self, pr_number: int, *, repo: str, github_user: str) -> PROpenState:
        assert repo == _REPO
        return self.states[pr_number]

    async def run(self, *args: str, **_kwargs: object) -> ShellResult:
        assert args[:3] == ("gh", "pr", "comment")
        assert args[-1] == "@coderabbitai review"
        self.posted.append(int(args[3]))
        return self.comment


@pytest.fixture
def github(monkeypatch: pytest.MonkeyPatch) -> Callable[..., _GitHub]:
    monkeypatch.setattr(review_requests, "sync_from_github", AsyncMock(return_value=0))
    # The process-wide tracker may still hold a rate limit another test recorded.
    tracker = MagicMock(should_skip=MagicMock(return_value=False))
    monkeypatch.setattr(review_requests, "get_github_quota_tracker", lambda _user: tracker)

    def _install(states: dict[int, PROpenState], **kwargs: ShellResult) -> _GitHub:
        fake = _GitHub(states, **kwargs)
        monkeypatch.setattr(review_requests, "get_pr_open_state", fake.open_state)
        monkeypatch.setattr(review_requests, "run", fake.run)
        return fake

    return _install


class TestQueueReviewRequest:
    async def test_stores_one_pending_request_per_pull_request(self, served: Path) -> None:
        for _ in range(2):
            assert await queue_review_request(_config(), 7, project_dir=served) is True
        assert await _events() == [(7, REQUEST_PENDING)]

    async def test_a_posted_request_does_not_stop_a_new_one(self, served: Path) -> None:
        await queue_review_request(_config(), 7, project_dir=served)
        async with await get_session() as session, session.begin():
            assert await claim_request(session, 7, _REPO) is not None
        assert await queue_review_request(_config(), 7, project_dir=served) is True
        assert await _events() == [(7, REQUEST_POSTED), (7, REQUEST_PENDING)]

    async def test_the_quota_off_stores_nothing(self, served: Path) -> None:
        assert await queue_review_request(_config(quota=False), 7, project_dir=served) is False
        assert await _events() == []

    @pytest.mark.parametrize("age", [None, 3600.0])
    async def test_no_running_loop_stores_nothing(self, tmp_path: Path, age: float | None) -> None:
        """Nobody would post it: a missing heartbeat, or one a crashed server left behind."""
        if age is not None:
            _beat(tmp_path, age=age)
        assert request_loop_alive(tmp_path) is False
        assert await queue_review_request(_config(), 7, project_dir=tmp_path) is False
        assert await _events() == []

    async def test_a_failed_write_is_reported_not_raised(self, served: Path) -> None:
        with patch("sova.core.coderabbit_requests.get_session", AsyncMock(side_effect=SQLAlchemyError("locked"))):
            assert await queue_review_request(_config(), 7, project_dir=served) is False
            assert await review_request_queued_at(_config(), 7, project_dir=served) is None

    async def test_a_claimed_request_cannot_be_claimed_again(self, served: Path) -> None:
        await queue_review_request(_config(), 7, project_dir=served)
        async with await get_session() as session, session.begin():
            assert await claim_request(session, 7, _REPO) is not None
        async with await get_session() as session, session.begin():
            assert await claim_request(session, 7, _REPO) is None


class TestCreatePRNeverWaitsForASlot:
    async def test_the_pr_opens_and_the_run_goes_on_with_no_slot_free(self, served: Path) -> None:
        from sova.core.context import ExecutionContext
        from sova.core.steps.create_pr import CreatePRStep
        from sova.git.pr import PRInfo

        await _add(3, "review", minutes_ago=1)
        ctx = ExecutionContext(
            project_dir=served, issue_number="42", config=_config(), adapter=AsyncMock(), branch_name="feat/42"
        )
        step = CreatePRStep()
        pr = PRInfo(number=10, url="https://github.com/o/r/pull/10")
        with (
            patch.object(step, "_try_adopt_existing_pr", AsyncMock(return_value=None)),
            patch.object(step, "_resolve_task_title", AsyncMock(return_value="test")),
            patch.object(step, "_resolve_changed_files", AsyncMock(return_value=[])),
            patch.object(step, "_generate_pr_body", AsyncMock(return_value=("body", "feat(core): test"))),
            patch("sova.core.steps.create_pr.git_ops.create_pr", AsyncMock(return_value=pr)),
            patch("asyncio.sleep", AsyncMock(side_effect=AssertionError("create_pr must not wait"))),
        ):
            result = await step.execute(ctx)

        assert result.success is True
        assert ctx.pr_number == 10
        ctx.adapter.post_pr_comment.assert_not_awaited()
        assert await review_request_queued_at(ctx.config, 10, project_dir=served) is not None

    @pytest.mark.parametrize("loop_running", [True, False])
    async def test_the_comment_is_posted_directly_when_nothing_stores_it(
        self, tmp_path: Path, loop_running: bool
    ) -> None:
        from sova.core.steps.base import trigger_coderabbit_review

        if loop_running:
            _beat(tmp_path)
        ctx = MagicMock(config=_config(quota=not loop_running), project_dir=tmp_path, adapter=AsyncMock())
        await trigger_coderabbit_review(ctx, 10, step="create_pr")
        ctx.adapter.post_pr_comment.assert_awaited_once_with(10, "@coderabbitai review")
        assert await _events() == []

    async def test_a_direct_post_drops_the_request_a_stopped_server_left(self, tmp_path: Path) -> None:
        from sova.core.steps.base import trigger_coderabbit_review

        await _add(10, REQUEST_PENDING, minutes_ago=1, review_id="request-10")
        ctx = MagicMock(config=_config(), project_dir=tmp_path, adapter=AsyncMock())
        await trigger_coderabbit_review(ctx, 10, step="create_pr")
        ctx.adapter.post_pr_comment.assert_awaited_once()
        assert await _events() == []


class TestPostNextRequest:
    async def test_posts_the_oldest_request_and_only_one_per_slot(
        self, tmp_path: Path, github: Callable[..., _GitHub]
    ) -> None:
        # Both older than the window: the slot is counted from the post, not from the queueing.
        await _add(8, REQUEST_PENDING, minutes_ago=80, review_id="request-8")
        await _add(7, REQUEST_PENDING, minutes_ago=90, review_id="request-7")
        gh = github({7: PROpenState.OPEN, 8: PROpenState.OPEN})

        assert await post_next_request(tmp_path, _config()) == 7
        # The review of PR 7 has not arrived, so its request still holds the only slot.
        assert await post_next_request(tmp_path, _config()) is None
        assert gh.posted == [7]
        async with await get_session() as session:
            assert await pending_requests(session, _REPO) == [8]

    async def test_waits_while_no_slot_is_free(self, tmp_path: Path, github: Callable[..., _GitHub]) -> None:
        await _add(3, "review", minutes_ago=10)
        await _add(7, REQUEST_PENDING, minutes_ago=5, review_id="request-7")
        gh = github({7: PROpenState.OPEN})
        assert await post_next_request(tmp_path, _config()) is None
        assert gh.posted == []
        assert (7, REQUEST_PENDING) in await _events()

    @pytest.mark.parametrize(
        ("state", "left"),
        [
            (PROpenState.NOT_OPEN, [(8, REQUEST_POSTED)]),
            (PROpenState.UNKNOWN, [(7, REQUEST_PENDING), (8, REQUEST_POSTED)]),
        ],
    )
    async def test_a_pull_request_that_is_not_open_leaves_the_slot_to_the_next(
        self, tmp_path: Path, github: Callable[..., _GitHub], state: PROpenState, left: list[tuple[int, str]]
    ) -> None:
        """A closed one loses its request, one GitHub could not answer for keeps it."""
        await _add(7, REQUEST_PENDING, minutes_ago=9, review_id="request-7")
        await _add(8, REQUEST_PENDING, minutes_ago=5, review_id="request-8")
        gh = github({7: state, 8: PROpenState.OPEN})
        assert await post_next_request(tmp_path, _config()) == 8
        assert gh.posted == [8]
        assert await _events() == left

    @pytest.mark.parametrize(
        ("stderr", "left"),
        [("error connecting to api.github.com", [(7, REQUEST_PENDING)]), ("the conversation is locked", [])],
    )
    async def test_a_failed_post_frees_the_slot_and_is_dropped_only_when_the_refusal_is_permanent(
        self, served: Path, github: Callable[..., _GitHub], stderr: str, left: list[tuple[int, str]]
    ) -> None:
        await _add(7, REQUEST_PENDING, minutes_ago=9, review_id="request-7")
        github({7: PROpenState.OPEN}, comment=ShellResult(1, "", stderr))
        assert await post_next_request(served, _config()) is None
        assert await _events() == left

    async def test_a_post_that_raises_goes_back_to_the_queue(
        self, served: Path, github: Callable[..., _GitHub], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        await _add(7, REQUEST_PENDING, minutes_ago=9, review_id="request-7")
        github({7: PROpenState.OPEN})
        monkeypatch.setattr(review_requests, "run", AsyncMock(side_effect=asyncio.CancelledError))
        config = _config()
        with pytest.raises(asyncio.CancelledError):
            await post_next_request(served, config)
        assert await _events() == [(7, REQUEST_PENDING)]

    @pytest.mark.parametrize(
        "result",
        [
            ShellResult(1, "", "HTTP 502: Bad Gateway (https://api.github.com/graphql)"),
            ShellResult(-1, "", "Command timed out after 300s", timed_out=True),
            ShellResult(1, "", "GraphQL: was submitted too quickly (addComment)"),
            ShellResult(1, "", "HTTP 401: Bad credentials"),
        ],
    )
    async def test_a_server_fault_is_retried_behind_the_others(
        self, served: Path, github: Callable[..., _GitHub], result: ShellResult
    ) -> None:
        await _add(7, REQUEST_PENDING, minutes_ago=9, review_id="request-7")
        await _add(8, REQUEST_PENDING, minutes_ago=5, review_id="request-8")
        github({7: PROpenState.OPEN}, comment=result)
        assert await post_next_request(served, _config()) is None
        async with await get_session() as session:
            assert await pending_requests(session, _REPO) == [8, 7]

    async def test_a_failing_give_back_does_not_swallow_the_cancellation(
        self, served: Path, github: Callable[..., _GitHub], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        await _add(7, REQUEST_PENDING, minutes_ago=9, review_id="request-7")
        github({7: PROpenState.OPEN})
        monkeypatch.setattr(review_requests, "run", AsyncMock(side_effect=asyncio.CancelledError))
        release = AsyncMock(side_effect=SQLAlchemyError("locked"))
        monkeypatch.setattr(review_requests, "release_claim", release)
        config = _config()
        with pytest.raises(asyncio.CancelledError):
            await post_next_request(served, config)
        release.assert_awaited_once()

    async def test_a_requeued_request_keeps_its_place(self, served: Path, github: Callable[..., _GitHub]) -> None:
        await _add(7, REQUEST_PENDING, minutes_ago=9, review_id="request-7")
        await _add(8, REQUEST_PENDING, minutes_ago=5, review_id="request-8")
        github({7: PROpenState.OPEN}, comment=ShellResult(1, "", "error connecting to api.github.com"))
        assert await post_next_request(served, _config()) is None
        async with await get_session() as session:
            assert await pending_requests(session, _REPO) == [7, 8]

    async def test_trigger_review_off_drops_stored_requests(self, served: Path, github: Callable[..., _GitHub]) -> None:
        await _add(7, REQUEST_PENDING, minutes_ago=9, review_id="request-7")
        gh = github({7: PROpenState.OPEN})
        assert await post_next_request(served, _config(trigger=False)) is None
        assert gh.posted == []
        assert await _events() == []

    async def test_another_projects_requests_are_left_alone(
        self, tmp_path: Path, github: Callable[..., _GitHub]
    ) -> None:
        await _add(7, REQUEST_PENDING, minutes_ago=9, review_id="request-7", slug="other/repo")
        gh = github({7: PROpenState.OPEN})
        assert await post_next_request(tmp_path, _config()) is None
        assert gh.posted == []


class TestUsedSlots:
    @staticmethod
    async def _status(limit: int = 1) -> tuple[int, bool, float | None]:
        config = CodeRabbitQuotaConfig(enabled=True, reviews_per_hour=limit)
        async with await get_session() as session:
            status = await get_quota_status(session, config, project_slug=_REPO)
        return status.reviews_in_window, status.slot_free, status.next_available_minutes

    async def test_a_posted_request_holds_a_slot_until_its_review_arrives(self) -> None:
        await _add(7, REQUEST_POSTED, minutes_ago=10)
        assert (await self._status(limit=2))[:2] == (1, True)
        await _add(8, "review", minutes_ago=5)
        assert (await self._status(limit=2))[:2] == (2, False), "another PR's review is not the answer"
        await _add(7, "review", minutes_ago=2)
        assert (await self._status(limit=3))[:2] == (2, True), "the request and its review are one slot"

    async def test_a_review_before_the_request_is_not_its_answer(self) -> None:
        await _add(7, "review", minutes_ago=20)
        await _add(7, REQUEST_POSTED, minutes_ago=10)
        assert (await self._status(limit=3))[0] == 2

    async def test_a_pending_request_and_an_old_one_use_no_slot(self) -> None:
        await _add(7, REQUEST_PENDING, minutes_ago=5)
        await _add(8, REQUEST_POSTED, minutes_ago=61)
        assert await self._status() == (0, True, None)

    async def test_the_next_slot_opens_when_enough_reviews_left_the_window(self) -> None:
        """Two reviews in the window of a one-an-hour limit: the older one leaving is not enough."""
        await _add(7, "review", minutes_ago=50)
        await _add(8, "review", minutes_ago=20)
        used, free, minutes = await self._status()
        assert (used, free) == (2, False)
        assert minutes == pytest.approx(40, abs=1)


class TestWaitForExternalReviews:
    @staticmethod
    async def _run(
        project_dir: Path, tools: list[str], polls: list[list[bool]], *, timeout: int | None = None
    ) -> tuple[str, list[list[str]]]:
        """Run the step on *polls* (completed flags per tool), returning its summary and the tools of each poll."""
        from sova.adapters.external_reviews import ExternalCheckStatus
        from sova.core.steps.wait_for_external_reviews import WaitForExternalReviewsStep

        asked: list[list[str]] = []

        async def _statuses(_pr: int, *, tools: list[str], **_kwargs: object) -> list[ExternalCheckStatus]:
            done = polls[min(len(asked), len(polls) - 1)]
            asked.append(tools)
            return [ExternalCheckStatus(name=t, completed=d, passed=d) for t, d in zip(tools, done)]

        step = WaitForExternalReviewsStep()
        config = _config(tools=tools)
        if timeout is not None:
            config.external_reviews.timeout = timeout
        ctx = MagicMock(config=config, pr_number=10, project_dir=project_dir, repo=_REPO)
        with (
            patch("sova.core.steps.wait_for_external_reviews.get_check_statuses", side_effect=_statuses),
            patch.object(step, "_sleep_between_polls", AsyncMock()),
        ):
            result = await step.execute(ctx)
        assert result.success is True
        return result.summary, asked

    async def test_stops_waiting_for_coderabbit_when_its_request_has_no_slot(self, tmp_path: Path) -> None:
        await _add(10, REQUEST_PENDING, minutes_ago=1, review_id="request-10")
        summary, asked = await self._run(tmp_path, ["coderabbit"], [[False]])
        assert "no free review slot" in summary
        assert len(asked) == 4, "two passes of the server's loop, at a 30 s poll"

    async def test_an_old_request_is_not_waited_for_at_all(self, tmp_path: Path) -> None:
        await _add(10, REQUEST_PENDING, minutes_ago=9, review_id="request-10")
        summary, asked = await self._run(tmp_path, ["coderabbit"], [[False]])
        assert "no free review slot" in summary
        assert asked == []

    async def test_a_wait_shorter_than_the_grace_still_checks(self, tmp_path: Path) -> None:
        await _add(10, REQUEST_PENDING, minutes_ago=0, review_id="request-10")
        summary, asked = await self._run(tmp_path, ["coderabbit"], [[False]], timeout=1)
        assert "no free review slot" in summary
        assert len(asked) == 1

    async def test_still_waits_for_the_other_tools(self, tmp_path: Path) -> None:
        await _add(10, REQUEST_PENDING, minutes_ago=1, review_id="request-10")
        polls = [[False, False]] * 4 + [[False], [True]]
        summary, asked = await self._run(tmp_path, ["sonarcloud", "coderabbit"], polls)
        assert summary == "External reviews completed: sonarcloud"
        assert asked[-2:] == [["sonarcloud"], ["sonarcloud"]]

    async def test_waits_for_coderabbit_once_its_request_was_posted(self, tmp_path: Path) -> None:
        await _add(10, REQUEST_POSTED, minutes_ago=1)
        summary, asked = await self._run(tmp_path, ["coderabbit"], [[False]] * 6 + [[True]])
        assert summary == "External reviews completed: coderabbit"
        assert len(asked) == 7


class TestMonitorFollowsUpARefusal:
    """CodeRabbit leaves its refusal on the PR after the limit ended, so the refusal itself queues the next request."""

    @staticmethod
    async def _transition(project_dir: Path, *, quota: bool, was: bool, now: bool, retry: bool = True) -> AsyncMock:
        from sova.config.models import NotificationConfig
        from sova.supervisor.pr_monitor import PRMonitor, PRSnapshot

        monitor = PRMonitor(
            project_dir=project_dir,
            monitor_config=PRMonitorConfig(auto_retry_coderabbit=retry),
            notification_config=NotificationConfig(),
            repo=_REPO,
            github_user="",
        )
        with (
            patch("sova.supervisor.pr_monitor.load_config", return_value=_config(quota=quota)),
            patch.object(monitor, "_retry_coderabbit_review", AsyncMock()) as post,
        ):
            await monitor._handle_transition(
                PRSnapshot(7, "awaiting_review", "t", rate_limited=was),
                PRSnapshot(7, "awaiting_review", "t", rate_limited=now),
            )
        return post

    async def test_a_refusal_queues_one_request(self, served: Path) -> None:
        (await self._transition(served, quota=True, was=False, now=True)).assert_not_awaited()
        async with await get_session() as session, session.begin():
            assert await claim_request(session, 7, _REPO) is not None
        (await self._transition(served, quota=True, was=True, now=True)).assert_not_awaited()
        (await self._transition(served, quota=True, was=True, now=False)).assert_not_awaited()
        assert await _events() == [(7, REQUEST_POSTED)]

    @pytest.mark.parametrize("kind", [REQUEST_POSTED, "review"])
    @pytest.mark.parametrize(("minutes_ago", "queued"), [(5, False), (61, True)])
    async def test_a_refusal_still_showing_is_asked_again_once_the_window_has_passed(
        self, served: Path, kind: str, minutes_ago: int, queued: bool
    ) -> None:
        """A repeated refusal has no new edge, and a restarted server sees an old one as new."""
        await _add(7, kind, minutes_ago=minutes_ago)
        await self._transition(served, quota=True, was=True, now=True)
        assert ((7, REQUEST_PENDING) in await _events()) is queued

    async def test_a_request_that_could_not_be_stored_is_tried_on_the_next_poll(self, tmp_path: Path) -> None:
        await self._transition(tmp_path, quota=True, was=False, now=True)
        assert await _events() == []
        _beat(tmp_path)
        await self._transition(tmp_path, quota=True, was=True, now=True)
        assert await _events() == [(7, REQUEST_PENDING)]

    async def test_without_the_quota_it_still_posts_when_the_refusal_is_gone(self, served: Path) -> None:
        (await self._transition(served, quota=False, was=False, now=True)).assert_not_awaited()
        (await self._transition(served, quota=False, was=True, now=False)).assert_awaited_once_with(7)
        assert await _events() == []

    async def test_with_no_loop_running_it_posts_when_the_refusal_is_gone(self, tmp_path: Path) -> None:
        (await self._transition(tmp_path, quota=True, was=False, now=True)).assert_not_awaited()
        (await self._transition(tmp_path, quota=True, was=True, now=False)).assert_awaited_once_with(7)
        assert await _events() == []

    async def test_the_retry_setting_turns_it_off(self, served: Path) -> None:
        await self._transition(served, quota=True, was=False, now=True, retry=False)
        assert await _events() == []


class TestReviewRequestLoop:
    async def test_the_heartbeat_lasts_as_long_as_the_loop(self, tmp_path: Path) -> None:
        loop = ReviewRequestLoop(tmp_path)
        passed = asyncio.Event()

        async def _pass(*_args: object) -> None:
            assert request_loop_alive(tmp_path) is True
            passed.set()

        with (
            patch.object(review_requests, "load_config", return_value=_config()),
            patch.object(review_requests, "post_next_request", side_effect=_pass),
        ):
            task = asyncio.create_task(loop.run())
            await asyncio.wait_for(passed.wait(), timeout=5)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        assert request_loop_alive(tmp_path) is False

    async def test_a_pass_that_never_yields_still_finds_the_heartbeat(self, tmp_path: Path) -> None:
        loop = ReviewRequestLoop(tmp_path)
        alive: list[bool] = []

        async def _pass() -> bool:
            alive.append(request_loop_alive(tmp_path))
            return True

        with patch.object(loop, "_cycle", _pass):
            task = asyncio.create_task(loop.run())
            await asyncio.sleep(0)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        assert alive == [True]

    async def test_a_slow_pass_renews_the_heartbeat(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(review_requests, "LOOP_INTERVAL_SECONDS", 0.01)
        loop = ReviewRequestLoop(tmp_path)
        renewed = asyncio.Event()

        async def _pass() -> bool:
            os.utime(heartbeat_path(tmp_path), (0, 0))
            assert request_loop_alive(tmp_path) is False
            while not request_loop_alive(tmp_path):
                await asyncio.sleep(0.01)
            renewed.set()
            return True

        with patch.object(loop, "_cycle", _pass):
            task = asyncio.create_task(loop.run())
            try:
                await asyncio.wait_for(renewed.wait(), timeout=5)
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    async def test_repeated_failures_take_the_heartbeat_away_until_a_pass_succeeds(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(review_requests, "LOOP_INTERVAL_SECONDS", 0)
        loop = ReviewRequestLoop(tmp_path)
        failing = review_requests._MAX_FAILED_CYCLES
        alive: list[bool] = []
        done = asyncio.Event()

        async def _pass() -> bool:
            alive.append(request_loop_alive(tmp_path))
            if len(alive) == failing + 2:
                done.set()
            return len(alive) > failing

        with patch.object(loop, "_cycle", _pass):
            task = asyncio.create_task(loop.run())
            try:
                await asyncio.wait_for(done.wait(), timeout=5)
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        assert alive[: failing + 2] == [True] * failing + [False, True]

    async def test_one_failing_cycle_does_not_end_the_loop(self, tmp_path: Path) -> None:
        loop = ReviewRequestLoop(tmp_path)
        second = asyncio.Event()
        calls = 0

        async def _pass(*_args: object) -> None:
            nonlocal calls
            calls += 1
            if calls == 1:
                loop.wake()
                raise SQLAlchemyError("locked")
            second.set()

        with (
            patch.object(review_requests, "load_config", return_value=_config()),
            patch.object(review_requests, "post_next_request", side_effect=_pass),
        ):
            task = asyncio.create_task(loop.run())
            await asyncio.wait_for(second.wait(), timeout=5)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        assert calls == 2

    async def test_unreadable_settings_post_nothing(self, tmp_path: Path) -> None:
        with (
            patch.object(review_requests, "load_config", return_value=MagicMock(lacks_stored_settings=True)),
            patch.object(review_requests, "post_next_request", AsyncMock()) as post,
        ):
            assert await ReviewRequestLoop(tmp_path)._cycle() is False
        post.assert_not_awaited()


@pytest.fixture
async def clean_registry(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[ModuleType]:
    """The app module with an empty component registry; stops any loop a test started."""
    from sova.dashboard import app as app_module
    from sova.dashboard.services import daemon_registry

    monkeypatch.setattr(review_requests, "post_next_request", AsyncMock())
    previous = daemon_registry.get_daemon_components()
    daemon_registry.set_daemon_components({})
    daemon_registry._review_request_tasks.clear()
    yield app_module
    tasks = list(daemon_registry._review_request_tasks)
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    daemon_registry._review_request_tasks.clear()
    daemon_registry.set_daemon_components(previous)


class TestStartReviewRequestLoops:
    """Each project is judged by its own coderabbit_quota, never the root config's."""

    @staticmethod
    def _projects(tmp_path: Path, *names: str) -> dict[str, str]:
        for name in names:
            (tmp_path / name).mkdir()
        return {name: str(tmp_path / name) for name in names}

    async def test_a_project_gets_one_loop(self, tmp_path: Path, clean_registry: ModuleType) -> None:
        assert clean_registry.ensure_review_request_loop(tmp_path, _config()) is True
        assert clean_registry.ensure_review_request_loop(tmp_path / ".", _config()) is False
        assert len(clean_registry.get_review_request_tasks()) == 1

    async def test_the_quota_off_starts_nothing(self, tmp_path: Path, clean_registry: ModuleType) -> None:
        clean_registry._start_review_request_loops(tmp_path, _config(quota=False), is_multi=False)
        assert clean_registry.get_review_request_tasks() == []

    async def test_a_hub_starts_only_the_projects_that_track_the_quota(
        self, tmp_path: Path, clean_registry: ModuleType
    ) -> None:
        projects = self._projects(tmp_path, "on", "off", "broken")
        projects["gone"] = str(tmp_path / "does-not-exist")
        configs = {projects["on"]: _config(), projects["off"]: _config(quota=False), projects["broken"]: None}
        with (
            patch.object(clean_registry, "list_projects", return_value=projects),
            patch.object(clean_registry, "_try_load_config", side_effect=lambda p: configs[str(p)]),
        ):
            clean_registry._start_review_request_loops(tmp_path, _config(quota=False), is_multi=True)
        started = {k for k, v in clean_registry.get_daemon_components().items() if "review_requests" in v}
        assert started == {str((tmp_path / "on").resolve())}
