"""Tests for SOVA merge operations module."""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from sova.adapters.base import TaskState
from sova.config.models import IntegrationConfig
from sova.git.merge import (
    _MERGED_STRIP_LABELS,
    MergedIssues,
    MergeQueueStatus,
    OpenedPrIssues,
    _build_merge_args,
    _get_pr_base_branch,
    delete_remote_branch,
    detect_merge_queue,
    get_merge_queue_status,
    handle_merged_pr_issues,
    handle_post_merge_state,
    mark_pr_issues_in_review,
    merge_pr,
    poll_merge_queue,
    resolve_merge_method,
    should_use_merge_queue,
    squash_is_sole_merge_method,
)
from sova.utils.shell import ShellResult


def _shell_ok(stdout: str = "", stderr: str = "") -> ShellResult:
    return ShellResult(returncode=0, stdout=stdout, stderr=stderr)


def _shell_fail(stderr: str = "error", returncode: int = 1) -> ShellResult:
    return ShellResult(returncode=returncode, stdout="", stderr=stderr)


class TestMergeQueueStatus:
    def test_is_merged(self) -> None:
        s = MergeQueueStatus(in_queue=False, state="MERGED", position=None, estimated_time="")
        assert s.is_merged
        assert not s.is_failed

    def test_is_failed_unmergeable(self) -> None:
        s = MergeQueueStatus(in_queue=True, state="UNMERGEABLE", position=2, estimated_time="")
        assert s.is_failed
        assert not s.is_merged

    def test_is_failed_locked(self) -> None:
        s = MergeQueueStatus(in_queue=True, state="LOCKED", position=None, estimated_time="")
        assert s.is_failed

    def test_queued_not_merged_or_failed(self) -> None:
        s = MergeQueueStatus(in_queue=True, state="QUEUED", position=3, estimated_time="5m")
        assert not s.is_merged
        assert not s.is_failed


class TestBuildMergeArgs:
    def test_squash_no_queue(self) -> None:
        cfg = IntegrationConfig(merge_method="squash", delete_branch=True)
        args = _build_merge_args(42, repo="owner/repo", cfg=cfg, use_queue=False)
        assert "--squash" in args
        assert "--delete-branch" in args
        assert "42" in args

    def test_rebase_no_queue(self) -> None:
        cfg = IntegrationConfig(merge_method="rebase", delete_branch=True)
        args = _build_merge_args(42, repo="owner/repo", cfg=cfg, use_queue=False)
        assert "--rebase" in args
        assert "--delete-branch" in args

    def test_merge_no_queue(self) -> None:
        cfg = IntegrationConfig(merge_method="merge", delete_branch=False)
        args = _build_merge_args(42, repo="owner/repo", cfg=cfg, use_queue=False)
        assert "--merge" in args
        assert "--delete-branch" not in args

    def test_auto_no_queue_no_strategy_flag(self) -> None:
        cfg = IntegrationConfig(merge_method="auto", delete_branch=True)
        args = _build_merge_args(42, repo="owner/repo", cfg=cfg, use_queue=False)
        assert "--squash" not in args
        assert "--rebase" not in args
        assert "--merge" not in args
        assert "--delete-branch" in args

    def test_queue_omits_strategy_and_delete(self) -> None:
        cfg = IntegrationConfig(merge_method="squash", delete_branch=True)
        args = _build_merge_args(42, repo="owner/repo", cfg=cfg, use_queue=True)
        assert "--squash" not in args
        assert "--rebase" not in args
        assert "--merge" not in args
        assert "--delete-branch" not in args
        assert "42" in args


class TestBuildMergeArgsSubject:
    @pytest.mark.parametrize(
        ("method", "use_queue", "expect_subject"),
        [
            pytest.param("squash", False, True, id="squash-passes-subject"),
            pytest.param("rebase", False, False, id="rebase-unchanged"),
            pytest.param("merge", False, False, id="merge-commit-unchanged"),
            pytest.param("auto", False, False, id="auto-needs-an-explicit-strategy"),
            pytest.param("squash", True, False, id="queue-unchanged"),
        ],
    )
    def test_subject_only_on_a_direct_squash(self, method: str, use_queue: bool, expect_subject: bool) -> None:
        cfg = IntegrationConfig(merge_method=method)
        subject = 'feat(core): a "quoted" `title` $HOME (#42)'
        args = _build_merge_args(42, repo="o/r", cfg=cfg, use_queue=use_queue, subject=subject)
        if expect_subject:
            assert args[args.index("--subject") + 1] == subject
        else:
            assert "--subject" not in args

    def test_no_subject_by_default(self) -> None:
        args = _build_merge_args(42, repo="o/r", cfg=IntegrationConfig(merge_method="squash"), use_queue=False)
        assert "--subject" not in args


class TestSquashIsSoleMergeMethod:
    @pytest.mark.parametrize(
        ("stdout", "expected"),
        [
            pytest.param(
                json.dumps({"rebaseMergeAllowed": False, "squashMergeAllowed": True, "mergeCommitAllowed": False}),
                True,
                id="only-squash",
            ),
            pytest.param(
                json.dumps({"rebaseMergeAllowed": True, "squashMergeAllowed": True, "mergeCommitAllowed": False}),
                False,
                id="several-methods",
            ),
            pytest.param("not json", None, id="unparseable"),
            pytest.param("{}", None, id="missing-fields"),
            pytest.param(
                json.dumps({"rebaseMergeAllowed": False, "squashMergeAllowed": False, "mergeCommitAllowed": False}),
                None,
                id="no-method-is-unknown",
            ),
        ],
    )
    async def test_reads_allowed_methods(self, stdout: str, expected: bool | None) -> None:
        with (
            patch("sova.git.merge.run", new_callable=AsyncMock, return_value=_shell_ok(stdout=stdout)),
            patch("sova.git.merge.resolve_gh_env", return_value={}),
        ):
            assert await squash_is_sole_merge_method(repo="o/r") is expected

    async def test_gh_failure_is_unknown_not_false(self) -> None:
        with (
            patch("sova.git.merge.run", new_callable=AsyncMock, return_value=_shell_fail()),
            patch("sova.git.merge.resolve_gh_env", return_value={}),
        ):
            assert await squash_is_sole_merge_method(repo="o/r") is None


def _allowed(merge: object, rebase: object, squash: object) -> str:
    return json.dumps({"mergeCommitAllowed": merge, "rebaseMergeAllowed": rebase, "squashMergeAllowed": squash})


class TestResolveMergeMethod:
    @pytest.mark.parametrize(
        ("stdout", "method", "allowed"),
        [
            pytest.param(_allowed(False, False, True), "squash", None, id="sole-squash"),
            pytest.param(_allowed(False, True, False), "rebase", None, id="sole-rebase"),
            pytest.param(_allowed(True, False, False), "merge", None, id="sole-merge"),
            pytest.param(_allowed(True, True, True), "", ("merge", "rebase", "squash"), id="several-stable-order"),
            pytest.param(_allowed(False, True, True), "", ("rebase", "squash"), id="two"),
        ],
    )
    async def test_auto_takes_the_one_allowed_method(
        self, stdout: str, method: str, allowed: tuple[str, ...] | None
    ) -> None:
        with patch("sova.git.merge.run", new_callable=AsyncMock, return_value=_shell_ok(stdout=stdout)):
            choice = await resolve_merge_method(IntegrationConfig(merge_method="auto"), repo="o/r", env=None)
        assert (choice.method, choice.allowed, choice.unreadable) == (method, allowed, False)

    async def test_several_methods_name_them_and_the_setting(self) -> None:
        with patch("sova.git.merge.run", new_callable=AsyncMock, return_value=_shell_ok(_allowed(True, True, False))):
            choice = await resolve_merge_method(IntegrationConfig(merge_method="auto"), repo="o/r", env=None)
        assert "(merge, rebase)" in choice.refusal("o/r")
        assert "integration.merge_method" in choice.refusal("o/r")

    @pytest.mark.parametrize(
        "answer",
        [
            pytest.param(_shell_fail(), id="gh-error"),
            pytest.param(_shell_ok("not json"), id="junk"),
            pytest.param(_shell_ok("{}"), id="missing-fields"),
            pytest.param(_shell_ok(_allowed("true", False, False)), id="not-a-bool"),
            pytest.param(_shell_ok(_allowed(False, False, False)), id="none-allowed"),
        ],
    )
    async def test_unreadable_allowed_methods_are_never_a_guess(self, answer: ShellResult) -> None:
        with patch("sova.git.merge.run", new_callable=AsyncMock, return_value=answer):
            choice = await resolve_merge_method(IntegrationConfig(merge_method="auto"), repo="o/r", env=None)
        assert choice.unreadable
        assert choice.method == ""

    @pytest.mark.parametrize("method", ["squash", "rebase", "merge"])
    async def test_an_explicit_method_is_kept_without_a_lookup(self, method: str) -> None:
        with patch("sova.git.merge.run", new_callable=AsyncMock) as gh:
            choice = await resolve_merge_method(IntegrationConfig(merge_method=method), repo="o/r", env=None)
        assert choice.method == method
        gh.assert_not_called()


class TestDetectMergeQueue:
    async def test_queue_configured(self) -> None:
        response = json.dumps({"data": {"repository": {"mergeQueue": {"configuration": {"mergeMethod": "SQUASH"}}}}})
        with (
            patch("sova.git.merge.run", new_callable=AsyncMock) as mock_run,
            patch("sova.git.merge.resolve_gh_env", return_value={}),
        ):
            mock_run.return_value = _shell_ok(stdout=response)
            result = await detect_merge_queue(repo="owner/repo", base_branch="main")
        assert result is True

    async def test_queue_not_configured(self) -> None:
        response = json.dumps({"data": {"repository": {"mergeQueue": {"configuration": None}}}})
        with (
            patch("sova.git.merge.run", new_callable=AsyncMock) as mock_run,
            patch("sova.git.merge.resolve_gh_env", return_value={}),
        ):
            mock_run.return_value = _shell_ok(stdout=response)
            result = await detect_merge_queue(repo="owner/repo", base_branch="main")
        assert result is False

    async def test_no_merge_queue_field(self) -> None:
        response = json.dumps({"data": {"repository": {"mergeQueue": None}}})
        with (
            patch("sova.git.merge.run", new_callable=AsyncMock) as mock_run,
            patch("sova.git.merge.resolve_gh_env", return_value={}),
        ):
            mock_run.return_value = _shell_ok(stdout=response)
            result = await detect_merge_queue(repo="owner/repo")
        assert result is False

    async def test_api_failure_returns_none(self) -> None:
        with (
            patch("sova.git.merge.run", new_callable=AsyncMock) as mock_run,
            patch("sova.git.merge.resolve_gh_env", return_value={}),
        ):
            mock_run.return_value = _shell_fail(stderr="network error")
            result = await detect_merge_queue(repo="owner/repo")
        assert result is None

    async def test_bad_json_returns_none(self) -> None:
        with (
            patch("sova.git.merge.run", new_callable=AsyncMock) as mock_run,
            patch("sova.git.merge.resolve_gh_env", return_value={}),
        ):
            mock_run.return_value = _shell_ok(stdout="not json")
            result = await detect_merge_queue(repo="owner/repo")
        assert result is None


class TestShouldUseMergeQueue:
    async def test_forced_true(self) -> None:
        cfg = IntegrationConfig(merge_queue_enabled="true")
        result = await should_use_merge_queue(cfg, repo="owner/repo")
        assert result is True

    async def test_forced_false(self) -> None:
        cfg = IntegrationConfig(merge_queue_enabled="false")
        result = await should_use_merge_queue(cfg, repo="owner/repo")
        assert result is False

    async def test_auto_detected(self) -> None:
        cfg = IntegrationConfig(merge_queue_enabled="auto")
        with patch("sova.git.merge.detect_merge_queue", new_callable=AsyncMock) as mock_detect:
            mock_detect.return_value = True
            result = await should_use_merge_queue(cfg, repo="owner/repo")
        assert result is True

    async def test_auto_not_detected(self) -> None:
        cfg = IntegrationConfig(merge_queue_enabled="auto")
        with patch("sova.git.merge.detect_merge_queue", new_callable=AsyncMock) as mock_detect:
            mock_detect.return_value = False
            result = await should_use_merge_queue(cfg, repo="owner/repo")
        assert result is False

    async def test_auto_detection_failure_fallback(self) -> None:
        cfg = IntegrationConfig(merge_queue_enabled="auto")
        with patch("sova.git.merge.detect_merge_queue", new_callable=AsyncMock) as mock_detect:
            mock_detect.return_value = None
            result = await should_use_merge_queue(cfg, repo="owner/repo")
        assert result is False


class TestMergePR:
    async def test_direct_merge_success(self) -> None:
        cfg = IntegrationConfig(merge_method="squash", merge_queue_enabled="false")
        with (
            patch("sova.git.merge.should_use_merge_queue", new_callable=AsyncMock) as mock_q,
            patch("sova.git.merge.run", new_callable=AsyncMock) as mock_run,
            patch("sova.git.merge.resolve_gh_env", return_value={}),
        ):
            mock_q.return_value = False
            mock_run.return_value = _shell_ok(stdout="Merged")
            result = await merge_pr(42, repo="owner/repo", cfg=cfg)
        assert result.success
        assert result.merged
        assert not result.enqueued
        assert not result.needs_poll

    async def test_merge_failure(self) -> None:
        cfg = IntegrationConfig(merge_queue_enabled="false")
        with (
            patch("sova.git.merge.should_use_merge_queue", new_callable=AsyncMock) as mock_q,
            patch("sova.git.merge.run", new_callable=AsyncMock) as mock_run,
            patch("sova.git.merge.resolve_gh_env", return_value={}),
        ):
            mock_q.return_value = False
            mock_run.return_value = _shell_fail(stderr="merge conflict")
            result = await merge_pr(42, repo="owner/repo", cfg=cfg)
        assert not result.success
        assert not result.merged
        assert "merge conflict" in result.message

    async def test_queue_enqueue(self) -> None:
        cfg = IntegrationConfig(merge_queue_enabled="true")
        with (
            patch("sova.git.merge.should_use_merge_queue", new_callable=AsyncMock) as mock_q,
            patch("sova.git.merge.run", new_callable=AsyncMock) as mock_run,
            patch("sova.git.merge.resolve_gh_env", return_value={}),
        ):
            mock_q.return_value = True
            mock_run.return_value = _shell_ok(stdout="Added to merge queue")
            result = await merge_pr(42, repo="owner/repo", cfg=cfg)
        assert result.success
        assert not result.merged
        assert result.enqueued
        assert result.needs_poll

    async def test_already_queued_detection(self) -> None:
        cfg = IntegrationConfig(merge_queue_enabled="false")
        with (
            patch("sova.git.merge.should_use_merge_queue", new_callable=AsyncMock) as mock_q,
            patch("sova.git.merge.run", new_callable=AsyncMock) as mock_run,
            patch("sova.git.merge.resolve_gh_env", return_value={}),
        ):
            mock_q.return_value = False
            mock_run.return_value = _shell_ok(stdout="Pull request is already queued to merge")
            result = await merge_pr(42, repo="owner/repo", cfg=cfg)
        assert result.success
        assert result.enqueued
        assert result.needs_poll


class TestGetMergeQueueStatus:
    async def test_pr_merged(self) -> None:
        response = json.dumps({"data": {"repository": {"pullRequest": {"merged": True, "mergeQueueEntry": None}}}})
        with (
            patch("sova.git.merge.run", new_callable=AsyncMock) as mock_run,
            patch("sova.git.merge.resolve_gh_env", return_value={}),
        ):
            mock_run.return_value = _shell_ok(stdout=response)
            status = await get_merge_queue_status(42, repo="owner/repo")
        assert status.is_merged
        assert not status.in_queue

    async def test_pr_in_queue(self) -> None:
        entry = {"state": "QUEUED", "position": 3, "estimatedTimeToMerge": "5m"}
        response = json.dumps({"data": {"repository": {"pullRequest": {"merged": False, "mergeQueueEntry": entry}}}})
        with (
            patch("sova.git.merge.run", new_callable=AsyncMock) as mock_run,
            patch("sova.git.merge.resolve_gh_env", return_value={}),
        ):
            mock_run.return_value = _shell_ok(stdout=response)
            status = await get_merge_queue_status(42, repo="owner/repo")
        assert status.in_queue
        assert status.state == "QUEUED"
        assert status.position == 3

    async def test_pr_not_queued(self) -> None:
        response = json.dumps({"data": {"repository": {"pullRequest": {"merged": False, "mergeQueueEntry": None}}}})
        with (
            patch("sova.git.merge.run", new_callable=AsyncMock) as mock_run,
            patch("sova.git.merge.resolve_gh_env", return_value={}),
        ):
            mock_run.return_value = _shell_ok(stdout=response)
            status = await get_merge_queue_status(42, repo="owner/repo")
        assert not status.in_queue
        assert status.state == "NOT_QUEUED"

    async def test_api_failure_returns_unknown(self) -> None:
        with (
            patch("sova.git.merge.run", new_callable=AsyncMock) as mock_run,
            patch("sova.git.merge.resolve_gh_env", return_value={}),
        ):
            mock_run.return_value = _shell_fail(stderr="error")
            status = await get_merge_queue_status(42, repo="owner/repo")
        assert status.in_queue
        assert status.state == "UNKNOWN"


class TestPollMergeQueue:
    async def test_immediate_merge(self) -> None:
        cfg = IntegrationConfig(merge_queue_poll_interval=1, merge_queue_timeout=30)
        merged = MergeQueueStatus(in_queue=False, state="MERGED", position=None, estimated_time="")
        with patch("sova.git.merge.get_merge_queue_status", new_callable=AsyncMock) as mock_status:
            mock_status.return_value = merged
            result = await poll_merge_queue(42, repo="owner/repo", cfg=cfg)
        assert result.is_merged

    async def test_ejection(self) -> None:
        cfg = IntegrationConfig(merge_queue_poll_interval=1, merge_queue_timeout=30)
        ejected = MergeQueueStatus(in_queue=True, state="UNMERGEABLE", position=2, estimated_time="")
        with patch("sova.git.merge.get_merge_queue_status", new_callable=AsyncMock) as mock_status:
            mock_status.return_value = ejected
            result = await poll_merge_queue(42, repo="owner/repo", cfg=cfg)
        assert result.is_failed
        assert result.state == "UNMERGEABLE"

    async def test_timeout(self) -> None:
        cfg = IntegrationConfig(merge_queue_poll_interval=1, merge_queue_timeout=2)
        queued = MergeQueueStatus(in_queue=True, state="QUEUED", position=5, estimated_time="10m")
        call_count = 0

        def advancing_time():
            nonlocal call_count
            call_count += 1
            return float(call_count)

        mock_loop = AsyncMock()
        mock_loop.time = advancing_time
        with (
            patch("sova.git.merge.get_merge_queue_status", new_callable=AsyncMock) as mock_status,
            patch("asyncio.sleep", new_callable=AsyncMock),
            patch("asyncio.get_event_loop", return_value=mock_loop),
        ):
            mock_status.return_value = queued
            result = await poll_merge_queue(42, repo="owner/repo", cfg=cfg)
        assert result.state == "TIMEOUT"

    async def test_timeout_with_large_interval(self) -> None:
        cfg = IntegrationConfig(merge_queue_poll_interval=100, merge_queue_timeout=30)
        queued = MergeQueueStatus(in_queue=True, state="QUEUED", position=5, estimated_time="10m")
        time_values = iter([0.0, 0.0, 0.5, 29.0, 31.0])

        mock_loop = AsyncMock()
        mock_loop.time = lambda: next(time_values)
        sleep_durations = []

        async def capture_sleep(duration):
            sleep_durations.append(duration)

        with (
            patch("sova.git.merge.get_merge_queue_status", new_callable=AsyncMock) as mock_status,
            patch("asyncio.sleep", side_effect=capture_sleep),
            patch("asyncio.get_event_loop", return_value=mock_loop),
        ):
            mock_status.return_value = queued
            result = await poll_merge_queue(42, repo="owner/repo", cfg=cfg)
        assert result.state == "TIMEOUT"
        for d in sleep_durations:
            assert d <= 30, f"Sleep duration {d} exceeded timeout of 30"

    async def test_consecutive_api_failures_early_exit(self) -> None:
        cfg = IntegrationConfig(merge_queue_poll_interval=1, merge_queue_timeout=600)
        unknown = MergeQueueStatus(in_queue=True, state="UNKNOWN", position=None, estimated_time="")
        time_val = [0.0]

        def advancing_time():
            time_val[0] += 0.1
            return time_val[0]

        mock_loop = AsyncMock()
        mock_loop.time = advancing_time
        with (
            patch("sova.git.merge.get_merge_queue_status", new_callable=AsyncMock) as mock_status,
            patch("asyncio.sleep", new_callable=AsyncMock),
            patch("asyncio.get_event_loop", return_value=mock_loop),
        ):
            mock_status.return_value = unknown
            result = await poll_merge_queue(42, repo="owner/repo", cfg=cfg)
        assert result.state == "TIMEOUT"
        assert mock_status.call_count == 5

    async def test_intermittent_api_failures(self) -> None:
        cfg = IntegrationConfig(merge_queue_poll_interval=1, merge_queue_timeout=600)
        queued = MergeQueueStatus(in_queue=True, state="QUEUED", position=3, estimated_time="5m")
        unknown = MergeQueueStatus(in_queue=True, state="UNKNOWN", position=None, estimated_time="")
        merged = MergeQueueStatus(in_queue=False, state="MERGED", position=None, estimated_time="")
        time_val = [0.0]

        def advancing_time():
            time_val[0] += 0.1
            return time_val[0]

        mock_loop = AsyncMock()
        mock_loop.time = advancing_time
        with (
            patch("sova.git.merge.get_merge_queue_status", new_callable=AsyncMock) as mock_status,
            patch("asyncio.sleep", new_callable=AsyncMock),
            patch("asyncio.get_event_loop", return_value=mock_loop),
        ):
            mock_status.side_effect = [queued, unknown, queued, merged]
            result = await poll_merge_queue(42, repo="owner/repo", cfg=cfg)
        assert result.is_merged
        assert mock_status.call_count == 4


class TestDeleteRemoteBranch:
    async def test_success(self) -> None:
        with (
            patch("sova.git.merge.run", new_callable=AsyncMock) as mock_run,
            patch("sova.git.merge.resolve_gh_env", return_value={}),
        ):
            mock_run.return_value = _shell_ok()
            result = await delete_remote_branch("feat/branch", repo="owner/repo")
        assert result is True

    async def test_failure(self) -> None:
        with (
            patch("sova.git.merge.run", new_callable=AsyncMock) as mock_run,
            patch("sova.git.merge.resolve_gh_env", return_value={}),
        ):
            mock_run.return_value = _shell_fail(stderr="not found")
            result = await delete_remote_branch("feat/branch", repo="owner/repo")
        assert result is False


class TestHandlePostMergeState:
    async def test_done_closes_issue(self) -> None:
        with (
            patch("sova.git.merge.run", new_callable=AsyncMock) as mock_run,
            patch("sova.git.merge.resolve_gh_env", return_value={}),
        ):
            mock_run.return_value = _shell_ok()
            await handle_post_merge_state(42, post_merge_state="done", repo="owner/repo")
        mock_run.assert_called_once()
        args = mock_run.call_args[0]
        assert "close" in args

    async def test_on_qa_adds_label(self) -> None:
        with (
            patch("sova.git.merge.run", new_callable=AsyncMock) as mock_run,
            patch("sova.git.merge.resolve_gh_env", return_value={}),
        ):
            mock_run.return_value = _shell_ok()
            await handle_post_merge_state(42, post_merge_state="on_qa", repo="owner/repo")
        args = mock_run.call_args[0]
        assert "agent:on-qa" in args
        assert "edit" in args

    async def test_no_issue_is_noop(self) -> None:
        with patch("sova.git.merge.run", new_callable=AsyncMock) as mock_run:
            await handle_post_merge_state(None, post_merge_state="done", repo="owner/repo")
        mock_run.assert_not_called()

    async def test_unknown_state_skips(self) -> None:
        with (
            patch("sova.git.merge.run", new_callable=AsyncMock) as mock_run,
            patch("sova.git.merge.resolve_gh_env", return_value={}),
        ):
            await handle_post_merge_state(42, post_merge_state="custom_qa", repo="owner/repo")
        mock_run.assert_not_called()


class TestHandlePostMergeStateWithAdapter:
    async def test_adapter_done_delegates_to_transition_state(self) -> None:
        adapter = AsyncMock()
        await handle_post_merge_state(42, post_merge_state="done", repo="owner/repo", adapter=adapter)
        adapter.transition_state.assert_awaited_once_with("42", TaskState.DONE)

    async def test_adapter_on_qa_delegates_to_transition_state(self) -> None:
        adapter = AsyncMock()
        await handle_post_merge_state(42, post_merge_state="on_qa", repo="owner/repo", adapter=adapter)
        adapter.transition_state.assert_awaited_once_with("42", TaskState.ON_QA)

    async def test_adapter_invalid_state_logs_warning(self) -> None:
        adapter = AsyncMock()
        await handle_post_merge_state(42, post_merge_state="invalid_state", repo="owner/repo", adapter=adapter)
        adapter.transition_state.assert_not_awaited()

    async def test_adapter_rejects_unsupported_lifecycle_state(self) -> None:
        adapter = AsyncMock()
        await handle_post_merge_state(42, post_merge_state="in_progress", repo="owner/repo", adapter=adapter)
        adapter.transition_state.assert_not_awaited()

    async def test_adapter_no_issue_is_noop(self) -> None:
        adapter = AsyncMock()
        await handle_post_merge_state(None, post_merge_state="done", repo="owner/repo", adapter=adapter)
        adapter.transition_state.assert_not_awaited()

    async def test_no_adapter_falls_back_to_gh_cli(self) -> None:
        with (
            patch("sova.git.merge.run", new_callable=AsyncMock) as mock_run,
            patch("sova.git.merge.resolve_gh_env", return_value={}),
        ):
            mock_run.return_value = _shell_ok()
            await handle_post_merge_state(42, post_merge_state="done", repo="owner/repo")
        mock_run.assert_called_once()
        args = mock_run.call_args[0]
        assert "close" in args

    async def test_adapter_string_issue_number(self) -> None:
        adapter = AsyncMock()
        await handle_post_merge_state("PROJ-123", post_merge_state="on_qa", repo="owner/repo", adapter=adapter)
        adapter.transition_state.assert_awaited_once_with("PROJ-123", TaskState.ON_QA)

    @pytest.mark.parametrize("post_merge_state", ["done", "on_qa"])
    async def test_a_jira_ticket_gets_no_gh_label_call(self, post_merge_state: str) -> None:
        """Jira callers use this, never handle_merged_pr_issues, so no gh label strip runs for them (#1425)."""
        with patch("sova.git.merge.run", new_callable=AsyncMock) as mock_run:
            moved = await handle_post_merge_state(
                "PROJ-123", post_merge_state=post_merge_state, repo="owner/repo", adapter=AsyncMock()
            )

        assert moved is True
        mock_run.assert_not_awaited()


class TestHandlePostMergeStateQueuePrune:
    """A closed issue leaves supervisor.task_queue with the supervisor off; nothing else does."""

    @pytest.mark.parametrize(
        ("state", "pruned"),
        [("done", True), ("on_qa", False)],
    )
    async def test_only_a_closed_issue_is_pruned(self, tmp_path, state: str, pruned: bool) -> None:
        adapter = AsyncMock()
        with patch("sova.config.db_loader.remove_from_task_queue", AsyncMock(return_value=[42])) as remove:
            await handle_post_merge_state(
                42, post_merge_state=state, repo="owner/repo", adapter=adapter, project_dir=tmp_path
            )
        if pruned:
            remove.assert_awaited_once_with(tmp_path, [42])
        else:
            remove.assert_not_awaited()

    async def test_gh_fallback_close_prunes_too(self, tmp_path) -> None:
        with (
            patch("sova.git.merge.run", new_callable=AsyncMock, return_value=_shell_ok()),
            patch("sova.git.merge.resolve_gh_env", return_value={}),
            patch("sova.config.db_loader.remove_from_task_queue", AsyncMock(return_value=[42])) as remove,
        ):
            assert await handle_post_merge_state(42, post_merge_state="done", repo="owner/repo", project_dir=tmp_path)
        remove.assert_awaited_once_with(tmp_path, [42])

    async def test_failed_transition_is_not_pruned(self, tmp_path) -> None:
        with (
            patch("sova.git.merge.run", new_callable=AsyncMock, return_value=_shell_fail()),
            patch("sova.git.merge.resolve_gh_env", return_value={}),
            patch("sova.config.db_loader.remove_from_task_queue", AsyncMock()) as remove,
        ):
            assert not await handle_post_merge_state(
                42, post_merge_state="done", repo="owner/repo", project_dir=tmp_path
            )
        remove.assert_not_awaited()

    async def test_prune_failure_does_not_change_the_result(self, tmp_path) -> None:
        adapter = AsyncMock()
        with patch("sova.config.db_loader.remove_from_task_queue", AsyncMock(side_effect=RuntimeError("db"))):
            moved = await handle_post_merge_state(
                42, post_merge_state="done", repo="owner/repo", adapter=adapter, project_dir=tmp_path
            )
        assert moved is True

    async def test_a_jira_key_is_not_a_queue_entry(self, tmp_path) -> None:
        adapter = AsyncMock()
        with patch("sova.config.db_loader.remove_from_task_queue", AsyncMock()) as remove:
            moved = await handle_post_merge_state(
                "PROJ-7", post_merge_state="done", repo="owner/repo", adapter=adapter, project_dir=tmp_path
            )
        assert moved is True
        remove.assert_not_awaited()

    async def test_without_a_project_dir_nothing_is_pruned(self) -> None:
        adapter = AsyncMock()
        with patch("sova.config.db_loader.remove_from_task_queue", AsyncMock()) as remove:
            await handle_post_merge_state(42, post_merge_state="done", repo="owner/repo", adapter=adapter)
        remove.assert_not_awaited()


class TestHandlePostMergeStateResult:
    """The return value says whether the issue moved, so a skip or a failure never reads as success."""

    async def test_adapter_transition_returns_true(self) -> None:
        assert await handle_post_merge_state(42, post_merge_state="done", repo="o/r", adapter=AsyncMock()) is True

    async def test_adapter_unsupported_state_returns_false(self) -> None:
        assert (
            await handle_post_merge_state(42, post_merge_state="in_progress", repo="o/r", adapter=AsyncMock()) is False
        )

    async def test_gh_close_failure_returns_false(self) -> None:
        with (
            patch("sova.git.merge.run", new_callable=AsyncMock, return_value=_shell_fail()),
            patch("sova.git.merge.resolve_gh_env", return_value={}),
        ):
            assert await handle_post_merge_state(42, post_merge_state="done", repo="o/r") is False

    async def test_gh_unknown_state_returns_false(self) -> None:
        with (
            patch("sova.git.merge.run", new_callable=AsyncMock),
            patch("sova.git.merge.resolve_gh_env", return_value={}),
        ):
            assert await handle_post_merge_state(42, post_merge_state="custom_qa", repo="o/r") is False


_FakeRun = Callable[..., Awaitable[ShellResult]]


def _fake_gh(
    pr_body: str,
    *,
    failing: tuple[str, ...] = (),
    not_json: tuple[str, ...] = (),
    labels: dict[str, list[str]] | None = None,
    delete_errors: dict[str, str] | None = None,
) -> tuple[_FakeRun, list[tuple[str, ...]]]:
    """A stand-in for sova.git.merge.run that answers the gh calls handle_merged_pr_issues makes.

    *failing* names the calls that fail, as "pr view", "issue close <n>" or "issue view <n>". *not_json* names
    the view calls ("pr view") that succeed but print something that is not JSON. *labels* gives each issue's
    labels (none when absent), and *delete_errors* the stderr of a label removal that fails, by label name.
    """
    calls: list[tuple[str, ...]] = []

    async def fake_run(*args: str, **_kwargs: object) -> ShellResult:
        calls.append(args)
        key = " ".join(args[1:3]) if args[1] == "pr" else " ".join(args[1:4])
        if key in failing:
            return _shell_fail()
        if key in not_json:
            return _shell_ok("not json")
        if args[1:3] == ("pr", "view"):
            return _shell_ok(json.dumps({"body": pr_body}))
        if args[1:3] == ("issue", "view"):
            names = (labels or {}).get(args[3], [])
            return _shell_ok(json.dumps({"labels": [{"name": n} for n in names]}))
        if args[1] == "api" and args[-1].split("/labels/")[-1] in (delete_errors or {}):
            return _shell_fail(stderr=(delete_errors or {})[args[-1].split("/labels/")[-1]])
        return _shell_ok()

    return fake_run, calls


def _removed_labels(calls: list[tuple[str, ...]]) -> list[tuple[str, str]]:
    """(issue, label) for each label removal the fake saw, in call order."""
    removed = []
    for call in calls:
        if call[1] == "api" and "DELETE" in call:
            path = call[-1].split("/")
            removed.append((path[-3], path[-1].replace("%3A", ":")))
    return removed


async def _handle(fake_run: _FakeRun, *, post_merge_state: str = "done") -> MergedIssues | None:
    with (
        patch("sova.git.merge.run", new=fake_run),
        patch("sova.git.merge.resolve_gh_env", new_callable=AsyncMock, return_value={}),
    ):
        return await handle_merged_pr_issues(884, post_merge_state=post_merge_state, repo="o/r")


class TestHandleMergedPrIssues:
    async def test_part_of_is_left_alone(self) -> None:
        """The #1340 incident, and its replacement: a "Part of" body (hand-written or older) merges with
        no comment, no label change and no close, so the only gh call is the body read."""
        fake_run, calls = _fake_gh("## Issue\nPart of #779\n\nNot done in this PR:\n- host checks")
        outcome = await _handle(fake_run)

        assert outcome == MergedIssues(part_of=["779"])
        assert calls == [("gh", "pr", "view", "884", "--repo", "o/r", "--json", "body")]

    async def test_closing_keyword_closes_the_issue(self) -> None:
        fake_run, calls = _fake_gh("## Issue\nCloses #1340")
        outcome = await _handle(fake_run)

        assert outcome == MergedIssues(transitioned=["1340"], failed=[])
        assert ("gh", "issue", "close", "1340", "--repo", "o/r") in calls

    async def test_on_qa_applies_to_closing_issues_only(self) -> None:
        fake_run, calls = _fake_gh("Fixes #5\n\n## Issue\nPart of #6")
        outcome = await _handle(fake_run, post_merge_state="on_qa")

        assert outcome == MergedIssues(transitioned=["5"], part_of=["6"])
        edits = [c for c in calls if c[1:3] == ("issue", "edit")]
        assert [e[3] for e in edits] == ["5"]

    async def test_bare_reference_is_left_alone(self) -> None:
        fake_run, calls = _fake_gh("Related: #12, and see #13.")
        outcome = await _handle(fake_run)

        assert outcome == MergedIssues()
        assert len(calls) == 1  # the PR body read, nothing else

    async def test_unreadable_pr_body_returns_none(self) -> None:
        fake_run, calls = _fake_gh("Closes #1", failing=("pr view",))

        assert await _handle(fake_run) is None
        assert len(calls) == 1

    async def test_unparseable_pr_body_returns_none(self) -> None:
        """A body that cannot be parsed is "could not tell", never "nothing linked"."""
        fake_run, calls = _fake_gh("Closes #1", not_json=("pr view",))

        assert await _handle(fake_run) is None
        assert len(calls) == 1

    async def test_failures_are_reported_per_issue(self) -> None:
        fake_run, _ = _fake_gh("Closes #1, closes #2", failing=("issue close 1",))
        outcome = await _handle(fake_run)

        assert outcome == MergedIssues(transitioned=["2"], failed=["1"])

    @pytest.mark.parametrize("error", [RuntimeError("boom"), KeyError("name")])
    async def test_adapter_error_is_a_failure_not_an_abort(self, error: Exception) -> None:
        """Any error from one issue's transition (even a malformed gh payload) must not lose the result."""
        fake_run, _ = _fake_gh("Closes #1, closes #2")
        adapter = AsyncMock()
        adapter.transition_state.side_effect = [error, None]
        with (
            patch("sova.git.merge.run", new=fake_run),
            patch("sova.git.merge.resolve_gh_env", new_callable=AsyncMock, return_value={}),
        ):
            outcome = await handle_merged_pr_issues(884, post_merge_state="done", repo="o/r", adapter=adapter)

        assert outcome == MergedIssues(transitioned=["2"], failed=["1"])

    def test_describe_lists_every_outcome(self) -> None:
        outcome = MergedIssues(
            transitioned=["1", "2", "4"], failed=["3"], part_of=["7"], labels_left={"2": ("sova:block",), "4": None}
        )
        assert outcome.describe("done") == [
            "issue #1 moved to done",
            "issue #2 moved to done",
            "issue #4 moved to done",
            "issue #3 not updated (see log)",
            "issue #2 still labeled sova:block: remove by hand",
            "issue #4 labels unreadable: workflow labels may remain, remove them by hand",
            "issue #7 left open (Part of): unchanged",
        ]
        assert outcome.has_failures


_CARRIED = ["agent:in-review", "agent:in-progress", "sova:revise", "sova:block", "agent:ready", "sova:approved"]
_WORKFLOW = ["agent:in-review", "agent:in-progress", "sova:revise", "sova:block"]


class TestMergedIssueLabelCleanup:
    """A closing issue moved to done or on_qa loses its workflow labels (#1425); nothing else is touched."""

    @pytest.mark.parametrize("post_merge_state", ["done", "on_qa"])
    @pytest.mark.parametrize("via_adapter", [False, True], ids=["gh-fallback", "adapter"])
    async def test_workflow_labels_are_removed(self, post_merge_state: str, via_adapter: bool) -> None:
        fake_run, calls = _fake_gh("Closes #5", labels={"5": [*_CARRIED, "agent:on-qa"]})
        with (
            patch("sova.git.merge.run", new=fake_run),
            patch("sova.git.merge.resolve_gh_env", new_callable=AsyncMock, return_value={}),
        ):
            outcome = await handle_merged_pr_issues(
                884, post_merge_state=post_merge_state, repo="o/r", adapter=AsyncMock() if via_adapter else None
            )

        assert outcome == MergedIssues(transitioned=["5"])
        assert not outcome.has_failures
        assert _removed_labels(calls) == [("5", label) for label in _WORKFLOW]

    async def test_only_carried_labels_are_removed(self) -> None:
        """A repo that never created sova:block must not error on it."""
        fake_run, calls = _fake_gh("Closes #5", labels={"5": ["agent:in-review", "agent:ready"]})
        outcome = await _handle(fake_run)

        assert outcome == MergedIssues(transitioned=["5"])
        assert _removed_labels(calls) == [("5", "agent:in-review")]

    async def test_an_issue_with_no_workflow_label_is_a_no_op(self) -> None:
        fake_run, calls = _fake_gh("Closes #5", labels={"5": ["agent:on-hold"]})

        assert await _handle(fake_run) == MergedIssues(transitioned=["5"])
        assert _removed_labels(calls) == []

    async def test_a_partial_removal_reports_the_labels_left(self) -> None:
        fake_run, calls = _fake_gh(
            "Closes #5",
            labels={"5": ["agent:in-review", "sova:revise"]},
            delete_errors={"sova%3Arevise": "HTTP 502: Bad Gateway"},
        )
        outcome = await _handle(fake_run)

        assert outcome == MergedIssues(transitioned=["5"], labels_left={"5": ("sova:revise",)})
        assert outcome.has_failures
        assert ("gh", "issue", "close", "5", "--repo", "o/r") in calls

    async def test_a_label_already_gone_counts_as_removed(self) -> None:
        """Another path (or a person) removing the label first is not a failure."""
        fake_run, _ = _fake_gh(
            "Closes #5",
            labels={"5": ["sova:revise"]},
            delete_errors={"sova%3Arevise": "gh: Label does not exist (HTTP 404)"},
        )

        assert await _handle(fake_run) == MergedIssues(transitioned=["5"])

    async def test_a_404_for_anything_but_the_label_is_a_label_left(self) -> None:
        """GitHub also answers 404 for a missing issue or repo, or one the token cannot see: the label stays."""
        fake_run, _ = _fake_gh(
            "Closes #5", labels={"5": ["sova:revise"]}, delete_errors={"sova%3Arevise": "gh: Not Found (HTTP 404)"}
        )
        outcome = await _handle(fake_run)

        assert outcome == MergedIssues(transitioned=["5"], labels_left={"5": ("sova:revise",)})
        assert outcome.has_failures

    async def test_unreadable_labels_are_a_failure(self) -> None:
        fake_run, _ = _fake_gh("Closes #5", failing=("issue view 5",))

        assert await _handle(fake_run) == MergedIssues(transitioned=["5"], labels_left={"5": None})

    @pytest.mark.parametrize(
        "view_stdout",
        ["not json", json.dumps({"labels": None}), json.dumps({"labels": [{"color": "red"}]}), json.dumps([])],
        ids=["not-json", "null-labels", "entry-without-name", "not-an-object"],
    )
    async def test_labels_that_cannot_be_parsed_are_a_failure(self, view_stdout: str) -> None:
        """The read succeeded but its output is unusable: unreadable labels, never "none left"."""
        fake_run, calls = _fake_gh("Closes #5", labels={"5": _WORKFLOW})

        async def unparseable_view(*args: str, **kwargs: object) -> ShellResult:
            if args[1:3] == ("issue", "view"):
                calls.append(args)
                return _shell_ok(view_stdout)
            return await fake_run(*args, **kwargs)

        outcome = await _handle(unparseable_view)

        assert outcome == MergedIssues(transitioned=["5"], labels_left={"5": None})
        assert _removed_labels(calls) == []

    async def test_a_label_strip_error_reads_as_unreadable_and_spares_the_other_issues(self) -> None:
        fake_run, calls = _fake_gh("Closes #5, closes #6", labels={"5": _WORKFLOW, "6": _WORKFLOW})
        with patch(
            "sova.git.merge._strip_workflow_labels",
            new_callable=AsyncMock,
            side_effect=[RuntimeError("boom"), ()],
        ):
            outcome = await _handle(fake_run)

        assert outcome == MergedIssues(transitioned=["5", "6"], labels_left={"5": None})
        assert ("gh", "issue", "close", "6", "--repo", "o/r") in calls

    async def test_a_removal_that_raises_lists_that_label_and_tries_the_rest(self) -> None:
        """One DELETE raising is that label left, never "labels unreadable" for labels that were read."""
        fake_run, calls = _fake_gh("Closes #5", labels={"5": _WORKFLOW})

        async def raising_run(*args: str, **kwargs: object) -> ShellResult:
            if args[1] == "api" and args[-1].endswith("/sova%3Arevise"):
                calls.append(args)
                raise RuntimeError("boom")
            return await fake_run(*args, **kwargs)

        outcome = await _handle(raising_run)

        assert outcome == MergedIssues(transitioned=["5"], labels_left={"5": ("sova:revise",)})
        assert outcome.describe("done")[-1] == "issue #5 still labeled sova:revise: remove by hand"
        assert _removed_labels(calls) == [("5", label) for label in _WORKFLOW]

    async def test_an_issue_that_was_not_moved_keeps_its_labels(self) -> None:
        fake_run, calls = _fake_gh("Closes #5", failing=("issue close 5",), labels={"5": _WORKFLOW})

        assert await _handle(fake_run) == MergedIssues(failed=["5"])
        assert not any(call[1:3] == ("issue", "view") for call in calls)

    def test_part_of_only_is_described_so_it_reads_as_deliberate(self) -> None:
        assert MergedIssues(part_of=["7"]).describe("done") == ["issue #7 left open (Part of): unchanged"]


_REPO_ROOT = Path(__file__).resolve().parent.parent


class TestMergedStripLabelsProse:
    """The commands that run `sova linked-issues --apply` name exactly the labels it removes (#1425).

    Checked in the canonical command and in both rendered copies an agent actually loads.
    """

    @pytest.mark.parametrize(
        "command",
        [
            f"{source}/{name}"
            for name in ("after-merge", "integrate-pr")
            for source in ("sova/commands/data/commands", ".claude/commands", ".agents/skills")
        ],
    )
    def test_command_names_the_labels_the_code_removes(self, command: str) -> None:
        source, name = command.rsplit("/", 1)
        path = f"{source}/sova-{name}/SKILL.md" if source == ".agents/skills" else f"{command}.md"
        text = (_REPO_ROOT / path).read_text(encoding="utf-8")
        clauses = [clause for clause in re.findall(r"\bloses\b([^.]*)", text) if "`agent:in-review`" in clause]

        assert len(clauses) == 1, f"{command} should describe the post-merge label strip once"
        assert tuple(re.findall(r"`((?:agent|sova):[\w-]+)`", clauses[0])) == _MERGED_STRIP_LABELS


class TestMarkPrIssuesInReview:
    """An opened PR moves its linked issues to in_review, never over a person's call or past it."""

    @staticmethod
    def _adapter(states: dict[str, TaskState]) -> AsyncMock:
        adapter = AsyncMock()
        adapter.get_state.side_effect = lambda issue: states[issue]
        return adapter

    @staticmethod
    async def _mark(body: str, adapter: AsyncMock, *, failing: tuple[str, ...] = ()) -> OpenedPrIssues | None:
        fake_run, _ = _fake_gh(body, failing=failing)
        with (
            patch("sova.git.merge.run", new=fake_run),
            patch("sova.git.merge.resolve_gh_env", new_callable=AsyncMock, return_value={}),
        ):
            return await mark_pr_issues_in_review(884, repo="o/r", adapter=adapter)

    @pytest.mark.parametrize(
        "state", [TaskState.BACKLOG, TaskState.TRIAGED, TaskState.RESEARCHED, TaskState.IN_PROGRESS]
    )
    async def test_closing_and_part_of_issues_move_forward(self, state: TaskState) -> None:
        """The #1281 incident: a Part of merge stripped the state label, so the next PR's issue read as backlog."""
        adapter = self._adapter({"1": state, "2": state})
        outcome = await self._mark("Closes #1\n\n## Issue\nPart of #2", adapter)

        assert outcome == OpenedPrIssues(moved=["1", "2"])
        assert [c.args for c in adapter.transition_state.await_args_list] == [
            ("1", TaskState.IN_REVIEW),
            ("2", TaskState.IN_REVIEW),
        ]

    @pytest.mark.parametrize("state", [TaskState.HUMAN_ONLY, TaskState.NEEDS_SPEC, TaskState.ON_QA, TaskState.DONE])
    async def test_a_state_that_is_not_behind_review_is_left_alone(self, state: TaskState) -> None:
        """transition_state() replaces every state label, so moving would drop agent:human-only or agent:needs-spec."""
        adapter = self._adapter({"1": state})
        outcome = await self._mark("Closes #1", adapter)

        assert outcome == OpenedPrIssues(left=[("1", state)])
        adapter.transition_state.assert_not_awaited()

    async def test_an_issue_already_in_review_is_not_rewritten(self) -> None:
        adapter = self._adapter({"1": TaskState.IN_REVIEW})
        assert await self._mark("Closes #1", adapter) == OpenedPrIssues(already=["1"])
        adapter.transition_state.assert_not_awaited()

    async def test_a_failure_is_recorded_and_the_next_issue_still_moves(self) -> None:
        adapter = AsyncMock()
        adapter.get_state.side_effect = [RuntimeError("gh down"), TaskState.RESEARCHED, TaskState.TRIAGED]
        adapter.transition_state.side_effect = [KeyError("labels"), None]
        outcome = await self._mark("Closes #1, closes #2, closes #3", adapter)

        assert outcome == OpenedPrIssues(moved=["3"], failed=["1", "2"])

    async def test_a_bare_reference_is_left_alone(self) -> None:
        adapter = AsyncMock()
        assert await self._mark("Related: #12", adapter) == OpenedPrIssues()
        adapter.get_state.assert_not_awaited()

    async def test_unreadable_pr_body_returns_none(self) -> None:
        adapter = AsyncMock()
        assert await self._mark("Closes #1", adapter, failing=("pr view",)) is None
        adapter.get_state.assert_not_awaited()

    def test_describe_lists_every_outcome(self) -> None:
        outcome = OpenedPrIssues(moved=["1"], already=["2"], left=[("3", TaskState.HUMAN_ONLY)], failed=["4"])
        assert outcome.describe() == [
            "issue #1 moved to in_review",
            "issue #2 already in_review",
            "issue #3 left at human_only (not moved)",
            "issue #4 not updated (see log)",
        ]


class TestIntegrationConfigDefaults:
    def test_default_values(self) -> None:
        cfg = IntegrationConfig()
        assert cfg.merge_method == "auto"
        assert cfg.delete_branch is True
        assert cfg.merge_queue_enabled == "auto"
        assert cfg.merge_queue_poll_interval == 30
        assert cfg.merge_queue_timeout == 1800
        assert cfg.post_merge_state == "done"

    def test_custom_values(self) -> None:
        cfg = IntegrationConfig(
            merge_method="squash",
            delete_branch=False,
            merge_queue_enabled="true",
            merge_queue_poll_interval=60,
            merge_queue_timeout=900,
            post_merge_state="on_qa",
        )
        assert cfg.merge_method == "squash"
        assert cfg.delete_branch is False
        assert cfg.merge_queue_enabled == "true"
        assert cfg.post_merge_state == "on_qa"


class TestGetPrBaseBranch:
    async def test_success(self) -> None:
        with (
            patch("sova.git.merge.run", new_callable=AsyncMock) as mock_run,
            patch("sova.git.merge.resolve_gh_env", return_value={}),
        ):
            mock_run.return_value = _shell_ok(stdout="develop\n")
            result = await _get_pr_base_branch(42, repo="owner/repo")
        assert result == "develop"

    async def test_fallback_on_failure(self) -> None:
        with (
            patch("sova.git.merge.run", new_callable=AsyncMock) as mock_run,
            patch("sova.git.merge.resolve_gh_env", return_value={}),
        ):
            mock_run.return_value = _shell_fail(stderr="not found")
            result = await _get_pr_base_branch(42, repo="owner/repo")
        assert result == "main"

    async def test_fallback_on_empty_stdout(self) -> None:
        with (
            patch("sova.git.merge.run", new_callable=AsyncMock) as mock_run,
            patch("sova.git.merge.resolve_gh_env", return_value={}),
        ):
            mock_run.return_value = _shell_ok(stdout="")
            result = await _get_pr_base_branch(42, repo="owner/repo")
        assert result == "main"


class TestMergePrBaseBranch:
    async def test_auto_detects_base_branch(self) -> None:
        cfg = IntegrationConfig(merge_method="squash", merge_queue_enabled="false")
        with (
            patch("sova.git.merge._get_pr_base_branch", new_callable=AsyncMock) as mock_base,
            patch("sova.git.merge.should_use_merge_queue", new_callable=AsyncMock) as mock_q,
            patch("sova.git.merge.run", new_callable=AsyncMock) as mock_run,
            patch("sova.git.merge.resolve_gh_env", return_value={}),
        ):
            mock_base.return_value = "develop"
            mock_q.return_value = False
            mock_run.return_value = _shell_ok(stdout="Merged")
            result = await merge_pr(42, repo="owner/repo", cfg=cfg)
        mock_base.assert_called_once()
        mock_q.assert_called_once()
        assert mock_q.call_args.kwargs["base_branch"] == "develop"
        assert result.success

    async def test_explicit_base_branch_skips_lookup(self) -> None:
        cfg = IntegrationConfig(merge_method="squash", merge_queue_enabled="false")
        with (
            patch("sova.git.merge._get_pr_base_branch", new_callable=AsyncMock) as mock_base,
            patch("sova.git.merge.should_use_merge_queue", new_callable=AsyncMock) as mock_q,
            patch("sova.git.merge.run", new_callable=AsyncMock) as mock_run,
            patch("sova.git.merge.resolve_gh_env", return_value={}),
        ):
            mock_q.return_value = False
            mock_run.return_value = _shell_ok(stdout="Merged")
            result = await merge_pr(42, repo="owner/repo", cfg=cfg, base_branch="master")
        mock_base.assert_not_called()
        assert mock_q.call_args.kwargs["base_branch"] == "master"
        assert result.success
