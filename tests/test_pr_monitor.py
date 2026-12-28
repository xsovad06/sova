"""Tests for PR monitor: state change detection, notifications, CodeRabbit retry."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from sova.config.models import NotificationConfig, PRMonitorConfig, ProjectConfig, SupervisorConfig
from sova.supervisor.pr_monitor import PRMonitor, PRSnapshot, _is_coderabbit_rate_limited
from sova.utils.shell import ShellResult
from sova.work.pr_state import ComputedPRState


@pytest.fixture(autouse=True)
def _clear_rate_limit_trackers() -> None:
    """Ensure rate limit tracker state does not leak between tests."""
    from sova.supervisor import github_quota
    from sova.supervisor.pr_monitor import _rate_check_cache

    github_quota._trackers.clear()
    _rate_check_cache.clear()


def _make_monitor(tmp_path: Path, **overrides: object) -> PRMonitor:
    defaults = {
        "project_dir": tmp_path,
        "monitor_config": PRMonitorConfig(enabled=True),
        "notification_config": NotificationConfig(desktop=True),
        "repo": "owner/repo",
        "github_user": "testuser",
    }
    defaults.update(overrides)
    return PRMonitor(**defaults)


def _make_pr(number: int, state: str = "awaiting_review", title: str = "Test PR", **fields: object) -> dict:
    return {
        "number": number,
        "computed_state": state,
        "title": title,
        "branch": "feat/test",
        "url": f"https://github.com/owner/repo/pull/{number}",
        "state": "OPEN",
        **fields,
    }


# ---------------------------------------------------------------------------
# Config model tests
# ---------------------------------------------------------------------------


class TestPRMonitorConfig:
    def test_defaults(self) -> None:
        cfg = PRMonitorConfig()
        assert cfg.enabled is False
        assert cfg.poll_interval == 120
        assert cfg.notify_on_approval is True
        assert cfg.notify_on_changes_requested is True
        assert cfg.notify_on_ci_failure is True
        assert cfg.notify_on_ready_to_merge is True
        assert cfg.auto_retry_coderabbit is True

    def test_custom_interval(self) -> None:
        cfg = PRMonitorConfig(poll_interval=60)
        assert cfg.poll_interval == 60


# ---------------------------------------------------------------------------
# First cycle suppression
# ---------------------------------------------------------------------------


class TestFirstCycleSuppression:
    @pytest.mark.asyncio
    async def test_first_cycle_no_notifications(self, tmp_path: Path) -> None:
        monitor = _make_monitor(tmp_path)
        prs = [_make_pr(1, ComputedPRState.APPROVED)]

        with (
            patch(
                "sova.work.pr_state.list_open_prs_with_state",
                new_callable=AsyncMock,
                return_value=prs,
            ),
            patch(
                "sova.supervisor.pr_monitor._is_coderabbit_rate_limited",
                new_callable=AsyncMock,
                return_value=False,
            ),
            patch("sova.ipc.notifications.notify") as mock_notify,
        ):
            await monitor._poll_cycle()

        mock_notify.assert_not_called()
        assert monitor._initialized is True
        assert 1 in monitor._last_state

    @pytest.mark.asyncio
    async def test_second_cycle_fires_notification(self, tmp_path: Path) -> None:
        monitor = _make_monitor(tmp_path)

        prs_initial = [_make_pr(1, ComputedPRState.AWAITING_REVIEW)]
        prs_changed = [_make_pr(1, ComputedPRState.APPROVED)]

        with (
            patch(
                "sova.work.pr_state.list_open_prs_with_state",
                new_callable=AsyncMock,
                side_effect=[prs_initial, prs_changed],
            ),
            patch(
                "sova.supervisor.pr_monitor._is_coderabbit_rate_limited",
                new_callable=AsyncMock,
                return_value=False,
            ),
            patch("sova.ipc.notifications.notify") as mock_notify,
        ):
            await monitor._poll_cycle()  # first: populate
            await monitor._poll_cycle()  # second: detect change

        mock_notify.assert_called_once()
        call_kwargs = mock_notify.call_args.kwargs
        assert call_kwargs["subtitle"] == "PR #1 Approved"
        assert call_kwargs["group"] == "sova-pr-1"
        assert call_kwargs["kind"] == "info"
        assert call_kwargs["pr_number"] == 1
        assert monitor._last_state[1].computed_state == ComputedPRState.APPROVED

    @pytest.mark.asyncio
    async def test_ready_to_merge_is_sent_as_needs_human(self, tmp_path: Path) -> None:
        monitor = _make_monitor(tmp_path)
        snapshot = PRSnapshot(number=2, computed_state=ComputedPRState.APPROVED_CI_GREEN, title="T")

        with patch("sova.ipc.notifications.notify") as mock_notify:
            monitor._maybe_notify(snapshot)

        assert mock_notify.call_args.kwargs["kind"] == "needs_human"


# ---------------------------------------------------------------------------
# State transition notifications
# ---------------------------------------------------------------------------


class TestStateTransitionNotifications:
    @pytest.mark.asyncio
    async def test_approval_notification(self, tmp_path: Path) -> None:
        monitor = _make_monitor(tmp_path)
        monitor._initialized = True
        monitor._last_state = {
            1: PRSnapshot(number=1, computed_state=ComputedPRState.AWAITING_REVIEW, title="Test"),
        }

        prs = [_make_pr(1, ComputedPRState.APPROVED)]
        with (
            patch(
                "sova.work.pr_state.list_open_prs_with_state",
                new_callable=AsyncMock,
                return_value=prs,
            ),
            patch(
                "sova.supervisor.pr_monitor._is_coderabbit_rate_limited",
                new_callable=AsyncMock,
                return_value=False,
            ),
            patch("sova.ipc.notifications.notify") as mock_notify,
        ):
            await monitor._poll_cycle()

        mock_notify.assert_called_once()
        assert mock_notify.call_args.kwargs["subtitle"] == "PR #1 Approved"
        assert monitor._last_state[1].computed_state == ComputedPRState.APPROVED

    @pytest.mark.asyncio
    async def test_sova_changes_state_sends_no_notification_and_does_not_repeat(self, tmp_path: Path) -> None:
        """A PR in SOVA_CHANGES (a revise on its head) sends no notification, on entry or on re-poll."""
        monitor = _make_monitor(tmp_path)
        monitor._initialized = True
        monitor._last_state = {
            1: PRSnapshot(number=1, computed_state=ComputedPRState.AWAITING_REVIEW, title="Test"),
        }

        prs = [_make_pr(1, ComputedPRState.SOVA_CHANGES)]
        with (
            patch(
                "sova.work.pr_state.list_open_prs_with_state",
                new_callable=AsyncMock,
                return_value=prs,
            ),
            patch(
                "sova.supervisor.pr_monitor._is_coderabbit_rate_limited",
                new_callable=AsyncMock,
                return_value=False,
            ),
            patch("sova.ipc.notifications.notify") as mock_notify,
        ):
            await monitor._poll_cycle()
            await monitor._poll_cycle()

        mock_notify.assert_not_called()
        assert monitor._last_state[1].computed_state == ComputedPRState.SOVA_CHANGES

    @pytest.mark.asyncio
    async def test_ci_failure_notification(self, tmp_path: Path) -> None:
        monitor = _make_monitor(tmp_path)
        monitor._initialized = True
        monitor._last_state = {
            1: PRSnapshot(number=1, computed_state=ComputedPRState.CI_RUNNING, title="Test"),
        }

        prs = [_make_pr(1, ComputedPRState.CI_FAILED)]
        with (
            patch(
                "sova.work.pr_state.list_open_prs_with_state",
                new_callable=AsyncMock,
                return_value=prs,
            ),
            patch(
                "sova.supervisor.pr_monitor._is_coderabbit_rate_limited",
                new_callable=AsyncMock,
                return_value=False,
            ),
            patch("sova.ipc.notifications.notify") as mock_notify,
        ):
            await monitor._poll_cycle()

        mock_notify.assert_called_once()
        assert mock_notify.call_args.kwargs["subtitle"] == "PR #1 CI Failed"
        assert monitor._last_state[1].computed_state == ComputedPRState.CI_FAILED

    @pytest.mark.asyncio
    async def test_ready_to_merge_notification(self, tmp_path: Path) -> None:
        monitor = _make_monitor(tmp_path)
        monitor._initialized = True
        monitor._last_state = {
            1: PRSnapshot(number=1, computed_state=ComputedPRState.CI_RUNNING, title="Test"),
        }

        prs = [_make_pr(1, ComputedPRState.APPROVED_CI_GREEN)]
        with (
            patch(
                "sova.work.pr_state.list_open_prs_with_state",
                new_callable=AsyncMock,
                return_value=prs,
            ),
            patch(
                "sova.supervisor.pr_monitor._is_coderabbit_rate_limited",
                new_callable=AsyncMock,
                return_value=False,
            ),
            patch("sova.ipc.notifications.notify") as mock_notify,
        ):
            await monitor._poll_cycle()

        mock_notify.assert_called_once()
        assert mock_notify.call_args.kwargs["subtitle"] == "PR #1 Ready to Merge"
        assert monitor._last_state[1].computed_state == ComputedPRState.APPROVED_CI_GREEN

    @pytest.mark.asyncio
    async def test_ci_less_approved_pr_fires_ready_to_merge_not_approval(self, tmp_path: Path) -> None:
        """An approved, mergeable PR with no CI configured (ci_status="none") computes to
        APPROVED_CI_GREEN (see TestComputePrState.test_approved_with_no_ci_is_green in
        test_pr_state.py), which must fire notify_on_ready_to_merge, not notify_on_approval.
        """
        from sova.work.pr_state import compute_pr_state

        computed_state = compute_pr_state(
            is_draft=False,
            review_decision="APPROVED",
            ci_status="none",
            mergeable="MERGEABLE",
        )
        assert computed_state == ComputedPRState.APPROVED_CI_GREEN

        # notify_on_approval alone must NOT fire for this transition.
        cfg_approval_only = PRMonitorConfig(enabled=True, notify_on_approval=True, notify_on_ready_to_merge=False)
        monitor = _make_monitor(tmp_path, monitor_config=cfg_approval_only)
        monitor._initialized = True
        monitor._last_state = {
            1: PRSnapshot(number=1, computed_state=ComputedPRState.AWAITING_REVIEW, title="Test"),
        }
        prs = [_make_pr(1, computed_state)]
        with (
            patch(
                "sova.work.pr_state.list_open_prs_with_state",
                new_callable=AsyncMock,
                return_value=prs,
            ),
            patch(
                "sova.supervisor.pr_monitor._is_coderabbit_rate_limited",
                new_callable=AsyncMock,
                return_value=False,
            ),
            patch("sova.ipc.notifications.notify") as mock_notify,
        ):
            await monitor._poll_cycle()
        mock_notify.assert_not_called()

        # notify_on_ready_to_merge alone MUST fire for this transition.
        cfg_ready_only = PRMonitorConfig(enabled=True, notify_on_approval=False, notify_on_ready_to_merge=True)
        monitor = _make_monitor(tmp_path, monitor_config=cfg_ready_only)
        monitor._initialized = True
        monitor._last_state = {
            1: PRSnapshot(number=1, computed_state=ComputedPRState.AWAITING_REVIEW, title="Test"),
        }
        with (
            patch(
                "sova.work.pr_state.list_open_prs_with_state",
                new_callable=AsyncMock,
                return_value=prs,
            ),
            patch(
                "sova.supervisor.pr_monitor._is_coderabbit_rate_limited",
                new_callable=AsyncMock,
                return_value=False,
            ),
            patch("sova.ipc.notifications.notify") as mock_notify,
        ):
            await monitor._poll_cycle()
        mock_notify.assert_called_once()
        assert mock_notify.call_args.kwargs["subtitle"] == "PR #1 Ready to Merge"
        assert monitor._last_state[1].computed_state == ComputedPRState.APPROVED_CI_GREEN

    @pytest.mark.asyncio
    async def test_blocked_ci_less_approved_pr_does_not_fire_ready_to_merge(self, tmp_path: Path) -> None:
        """An approved, CI-less, mergeable PR whose GitHub mergeStateStatus is BLOCKED (e.g.
        branch protection awaiting a required review) must compute to APPROVED, not
        APPROVED_CI_GREEN, so it never fires notify_on_ready_to_merge while GitHub itself
        still blocks the merge (CodeRabbit, PR #1114)."""
        from sova.work.pr_state import compute_pr_state

        computed_state = compute_pr_state(
            is_draft=False,
            review_decision="APPROVED",
            ci_status="none",
            mergeable="MERGEABLE",
            merge_state="BLOCKED",
        )
        assert computed_state == ComputedPRState.APPROVED

        cfg = PRMonitorConfig(enabled=True, notify_on_approval=False, notify_on_ready_to_merge=True)
        monitor = _make_monitor(tmp_path, monitor_config=cfg)
        monitor._initialized = True
        monitor._last_state = {
            1: PRSnapshot(number=1, computed_state=ComputedPRState.AWAITING_REVIEW, title="Test"),
        }
        prs = [_make_pr(1, computed_state)]
        with (
            patch(
                "sova.work.pr_state.list_open_prs_with_state",
                new_callable=AsyncMock,
                return_value=prs,
            ),
            patch(
                "sova.supervisor.pr_monitor._is_coderabbit_rate_limited",
                new_callable=AsyncMock,
                return_value=False,
            ),
            patch("sova.ipc.notifications.notify") as mock_notify,
        ):
            await monitor._poll_cycle()
        mock_notify.assert_not_called()

    @pytest.mark.asyncio
    async def test_no_notification_when_disabled(self, tmp_path: Path) -> None:
        cfg = PRMonitorConfig(enabled=True, notify_on_approval=False)
        monitor = _make_monitor(tmp_path, monitor_config=cfg)
        monitor._initialized = True
        monitor._last_state = {
            1: PRSnapshot(number=1, computed_state=ComputedPRState.AWAITING_REVIEW, title="Test"),
        }

        prs = [_make_pr(1, ComputedPRState.APPROVED)]
        with (
            patch(
                "sova.work.pr_state.list_open_prs_with_state",
                new_callable=AsyncMock,
                return_value=prs,
            ),
            patch(
                "sova.supervisor.pr_monitor._is_coderabbit_rate_limited",
                new_callable=AsyncMock,
                return_value=False,
            ),
            patch("sova.ipc.notifications.notify") as mock_notify,
        ):
            await monitor._poll_cycle()

        mock_notify.assert_not_called()

    @pytest.mark.asyncio
    async def test_no_notification_for_same_state(self, tmp_path: Path) -> None:
        monitor = _make_monitor(tmp_path)
        monitor._initialized = True
        monitor._last_state = {
            1: PRSnapshot(number=1, computed_state=ComputedPRState.APPROVED, title="Test"),
        }

        prs = [_make_pr(1, ComputedPRState.APPROVED)]
        with (
            patch(
                "sova.work.pr_state.list_open_prs_with_state",
                new_callable=AsyncMock,
                return_value=prs,
            ),
            patch(
                "sova.supervisor.pr_monitor._is_coderabbit_rate_limited",
                new_callable=AsyncMock,
                return_value=False,
            ),
            patch("sova.ipc.notifications.notify") as mock_notify,
        ):
            await monitor._poll_cycle()

        mock_notify.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "new_state",
        [
            ComputedPRState.CI_RUNNING,
            # A stale bot CHANGES_REQUESTED still blocks /integrate-pr: never a ready-to-merge notification (#1358).
            ComputedPRState.AWAITING_BOT_REREVIEW,
        ],
    )
    async def test_no_notification_for_non_notifiable_transition(
        self, tmp_path: Path, new_state: ComputedPRState
    ) -> None:
        """Transitions to states not in _NOTIFY_STATES should not notify."""
        monitor = _make_monitor(tmp_path)
        monitor._initialized = True
        monitor._last_state = {
            1: PRSnapshot(number=1, computed_state=ComputedPRState.AWAITING_REVIEW, title="Test"),
        }

        prs = [_make_pr(1, new_state)]
        with (
            patch(
                "sova.work.pr_state.list_open_prs_with_state",
                new_callable=AsyncMock,
                return_value=prs,
            ),
            patch(
                "sova.supervisor.pr_monitor._is_coderabbit_rate_limited",
                new_callable=AsyncMock,
                return_value=False,
            ),
            patch("sova.ipc.notifications.notify") as mock_notify,
        ):
            await monitor._poll_cycle()

        mock_notify.assert_not_called()


# ---------------------------------------------------------------------------
# CodeRabbit auto-retry
# ---------------------------------------------------------------------------


class TestCodeRabbitAutoRetry:
    @pytest.mark.asyncio
    async def test_retry_when_rate_limit_clears(self, tmp_path: Path) -> None:
        monitor = _make_monitor(tmp_path)
        monitor._initialized = True
        monitor._last_state = {
            1: PRSnapshot(
                number=1,
                computed_state=ComputedPRState.AWAITING_REVIEW,
                title="Test",
                rate_limited=True,
            ),
        }

        prs = [_make_pr(1, ComputedPRState.AWAITING_REVIEW)]
        with (
            patch(
                "sova.work.pr_state.list_open_prs_with_state",
                new_callable=AsyncMock,
                return_value=prs,
            ),
            patch(
                "sova.supervisor.pr_monitor._is_coderabbit_rate_limited",
                new_callable=AsyncMock,
                return_value=False,
            ),
            patch.object(monitor, "_retry_coderabbit_review", new_callable=AsyncMock) as mock_retry,
        ):
            await monitor._poll_cycle()

        mock_retry.assert_called_once_with(1)

    @pytest.mark.asyncio
    async def test_no_retry_when_still_rate_limited(self, tmp_path: Path) -> None:
        monitor = _make_monitor(tmp_path)
        monitor._initialized = True
        monitor._last_state = {
            1: PRSnapshot(
                number=1,
                computed_state=ComputedPRState.AWAITING_REVIEW,
                title="Test",
                rate_limited=True,
            ),
        }

        prs = [_make_pr(1, ComputedPRState.AWAITING_REVIEW)]
        with (
            patch(
                "sova.work.pr_state.list_open_prs_with_state",
                new_callable=AsyncMock,
                return_value=prs,
            ),
            patch(
                "sova.supervisor.pr_monitor._is_coderabbit_rate_limited",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch.object(monitor, "_retry_coderabbit_review", new_callable=AsyncMock) as mock_retry,
        ):
            await monitor._poll_cycle()

        mock_retry.assert_not_called()

    @pytest.mark.asyncio
    async def test_no_retry_when_auto_retry_disabled(self, tmp_path: Path) -> None:
        cfg = PRMonitorConfig(enabled=True, auto_retry_coderabbit=False)
        monitor = _make_monitor(tmp_path, monitor_config=cfg)
        monitor._initialized = True
        monitor._last_state = {
            1: PRSnapshot(
                number=1,
                computed_state=ComputedPRState.AWAITING_REVIEW,
                title="Test",
                rate_limited=True,
            ),
        }

        prs = [_make_pr(1, ComputedPRState.AWAITING_REVIEW)]
        with (
            patch(
                "sova.work.pr_state.list_open_prs_with_state",
                new_callable=AsyncMock,
                return_value=prs,
            ),
            patch(
                "sova.supervisor.pr_monitor._is_coderabbit_rate_limited",
                new_callable=AsyncMock,
                return_value=False,
            ),
            patch.object(monitor, "_retry_coderabbit_review", new_callable=AsyncMock) as mock_retry,
        ):
            await monitor._poll_cycle()

        mock_retry.assert_not_called()

    @pytest.mark.asyncio
    async def test_retry_posts_comment(self, tmp_path: Path) -> None:
        monitor = _make_monitor(tmp_path)
        success = ShellResult(returncode=0, stdout="", stderr="")

        with (
            patch("sova.utils.shell.run", new_callable=AsyncMock, return_value=success) as mock_run,
            patch("sova.utils.gh.resolve_gh_env", new_callable=AsyncMock, return_value=None),
        ):
            await monitor._retry_coderabbit_review(42)

        mock_run.assert_called_once()
        args = mock_run.call_args.args
        assert "42" in args
        assert "@coderabbitai review" in args

    @pytest.mark.asyncio
    async def test_retry_logs_warning_on_failure(self, tmp_path: Path) -> None:
        monitor = _make_monitor(tmp_path)
        failure = ShellResult(returncode=1, stdout="", stderr="gh: command failed")

        with (
            patch("sova.utils.shell.run", new_callable=AsyncMock, return_value=failure),
            patch("sova.utils.gh.resolve_gh_env", new_callable=AsyncMock, return_value=None),
            patch("sova.supervisor.pr_monitor.log") as mock_log,
        ):
            await monitor._retry_coderabbit_review(7)

        mock_log.warning.assert_called_once()
        assert mock_log.warning.call_args.args[0] == "pr_monitor.retry_coderabbit_failed"


# ---------------------------------------------------------------------------
# Another login's PR (supervisor.respect_ownership)
# ---------------------------------------------------------------------------


def _set_respect_ownership(project_dir: Path, value: bool) -> None:
    (project_dir / "sova.toml").write_text(
        f"[supervisor]\nrespect_ownership = {str(value).lower()}\n", encoding="utf-8"
    )


async def _poll_with_gh(monitor: PRMonitor, prs: list[dict], *, limited: bool) -> list[tuple[str, str]]:
    """Run one poll cycle and return its ``gh pr`` calls as (subcommand, PR number)."""
    from sova.supervisor.pr_monitor import _rate_check_cache

    _rate_check_cache.clear()
    body = "## Review limit reached" if limited else "Here is my review."
    comments = json.dumps({"comments": [{"author": {"login": "coderabbitai"}, "body": body}]})
    calls: list[tuple[str, str]] = []

    async def _run(*args: str, **_kwargs: object) -> ShellResult:
        calls.append((args[2], args[3]))
        return ShellResult(returncode=0, stdout=comments if args[2] == "view" else "", stderr="")

    with (
        patch("sova.work.pr_state.list_open_prs_with_state", new_callable=AsyncMock, return_value=prs),
        patch("sova.utils.shell.run", side_effect=_run),
        patch("sova.utils.gh.resolve_gh_env", new_callable=AsyncMock, return_value=None),
    ):
        await monitor._poll_cycle()
    return calls


class TestAnotherLoginsPR:
    @pytest.mark.parametrize(
        ("fields", "github_user", "respect", "retried"),
        [
            pytest.param({"author": "bob"}, "alice", True, False, id="another-login"),
            pytest.param({"author": "app/dependabot"}, "alice", True, False, id="bot"),
            pytest.param({"author": "alice"}, "alice", True, True, id="own"),
            pytest.param({"author": "Alice"}, "aLICE", True, True, id="own-other-case"),
            pytest.param({"author": ""}, "alice", True, True, id="empty-author"),
            pytest.param({"author": None}, "alice", True, True, id="null-author"),
            pytest.param({"author": "bob"}, "", True, True, id="no-github-user"),
            pytest.param({"author": "bob"}, "alice", False, True, id="ownership-off"),
        ],
    )
    @pytest.mark.asyncio
    async def test_lookup_and_retry_follow_the_owner(
        self, tmp_path: Path, fields: dict, github_user: str, respect: bool, retried: bool
    ) -> None:
        _set_respect_ownership(tmp_path, respect)
        monitor = _make_monitor(tmp_path, github_user=github_user)
        prs = [_make_pr(1, **fields)]

        while_limited = await _poll_with_gh(monitor, prs, limited=True)
        once_cleared = await _poll_with_gh(monitor, prs, limited=False)

        assert while_limited == ([("view", "1")] if retried else [])
        assert once_cleared == ([("view", "1"), ("comment", "1")] if retried else [])

    @pytest.mark.asyncio
    async def test_a_setting_change_applies_on_the_next_cycle(self, tmp_path: Path) -> None:
        """A PR tracked as limited before the setting went on must not read as cleared."""
        monitor = _make_monitor(tmp_path, github_user="alice")
        prs = [_make_pr(1, author="bob")]

        _set_respect_ownership(tmp_path, False)
        assert await _poll_with_gh(monitor, prs, limited=True) == [("view", "1")]

        _set_respect_ownership(tmp_path, True)
        assert await _poll_with_gh(monitor, prs, limited=False) == []
        assert await _poll_with_gh(monitor, prs, limited=False) == []

        _set_respect_ownership(tmp_path, False)
        assert await _poll_with_gh(monitor, prs, limited=True) == [("view", "1")]
        assert await _poll_with_gh(monitor, prs, limited=False) == [("view", "1"), ("comment", "1")]

    @pytest.mark.asyncio
    async def test_state_notifications_go_out_for_every_owner(self, tmp_path: Path) -> None:
        """One cycle with both owners: each PR notifies, and only the own PR is looked up and retried."""
        monitor = _make_monitor(tmp_path, github_user="alice")
        monitor._initialized = True
        monitor._last_state = {
            number: PRSnapshot(number, ComputedPRState.AWAITING_REVIEW, "Test PR", rate_limited=True)
            for number in (1, 2)
        }
        prs = [
            _make_pr(1, ComputedPRState.CI_FAILED, author="bob"),
            _make_pr(2, ComputedPRState.CI_FAILED, author="alice"),
        ]

        with patch("sova.ipc.notifications.notify") as mock_notify:
            calls = await _poll_with_gh(monitor, prs, limited=False)

        assert [call.kwargs["subtitle"] for call in mock_notify.call_args_list] == [
            "PR #1 CI Failed",
            "PR #2 CI Failed",
        ]
        assert calls == [("view", "2"), ("comment", "2")]

    @pytest.mark.asyncio
    async def test_an_unreadable_setting_posts_nothing_and_keeps_the_last_state(self, tmp_path: Path) -> None:
        monitor = _make_monitor(tmp_path, github_user="alice")
        monitor._initialized = True
        tracked = PRSnapshot(1, ComputedPRState.AWAITING_REVIEW, "Test PR", rate_limited=True)
        monitor._last_state = {1: tracked}
        prs = [_make_pr(1, author="bob")]

        with (
            patch("sova.supervisor.pr_monitor.load_config", side_effect=ValueError("bad config")),
            patch.object(monitor, "_retry_coderabbit_review", new_callable=AsyncMock) as mock_retry,
            pytest.raises(ValueError, match="bad config"),
        ):
            await _poll_with_gh(monitor, prs, limited=False)

        mock_retry.assert_not_called()
        assert monitor._last_state == {1: tracked}
        assert tracked.rate_limited is True

    @pytest.mark.parametrize("fallback", [True, False])
    @pytest.mark.asyncio
    async def test_missing_stored_settings_hold_only_another_logins_retry(self, tmp_path: Path, fallback: bool) -> None:
        """Without the database, the setting is a fallback, not the operator's value: PR 1 waits, PR 2 does not."""
        _set_respect_ownership(tmp_path, False)
        monitor = _make_monitor(tmp_path, github_user="alice")
        prs = [_make_pr(1, author="bob"), _make_pr(2, author="alice")]
        assert await _poll_with_gh(monitor, prs, limited=True) == [("view", "1"), ("view", "2")]

        degraded = ProjectConfig(supervisor=SupervisorConfig(respect_ownership=fallback))
        degraded.mark_stored_settings_missing()
        with patch("sova.supervisor.pr_monitor.load_config", return_value=degraded):
            assert await _poll_with_gh(monitor, prs, limited=False) == [("view", "2"), ("comment", "2")]
        assert {number: pr.rate_limited for number, pr in monitor._last_state.items()} == {1: True, 2: False}

        calls = await _poll_with_gh(monitor, prs, limited=False)
        assert calls == [("view", "1"), ("view", "2"), ("comment", "1")]

    @pytest.mark.asyncio
    async def test_a_failed_listing_keeps_the_last_state(self, tmp_path: Path) -> None:
        """Read as "no open PRs", a failed listing would notify every PR again and drop its tracked limit."""
        monitor = _make_monitor(tmp_path)
        monitor._initialized = True
        tracked = PRSnapshot(1, ComputedPRState.CI_FAILED, "Test PR", rate_limited=True)
        monitor._last_state = {1: tracked}

        with (
            patch("sova.work.pr_state.load_config", side_effect=ValueError("bad config")),
            pytest.raises(ValueError, match="bad config"),
        ):
            await monitor._poll_cycle()

        assert monitor._last_state == {1: tracked}


# ---------------------------------------------------------------------------
# run_loop
# ---------------------------------------------------------------------------


class TestRunLoop:
    @pytest.mark.asyncio
    async def test_run_loop_calls_poll_cycle_and_sleeps(self, tmp_path: Path) -> None:
        monitor = _make_monitor(tmp_path)
        call_count = 0

        async def _poll_then_cancel() -> None:
            nonlocal call_count
            call_count += 1
            if call_count >= 2:
                raise asyncio.CancelledError

        with (
            patch.object(monitor, "_poll_cycle", side_effect=_poll_then_cancel),
            patch.object(monitor, "_interruptible_sleep", new_callable=AsyncMock),
        ):
            with pytest.raises(asyncio.CancelledError):
                await monitor.run_loop()

        assert call_count == 2

    @pytest.mark.asyncio
    async def test_run_loop_catches_exceptions_and_continues(self, tmp_path: Path) -> None:
        monitor = _make_monitor(tmp_path)
        call_count = 0

        async def _error_then_cancel() -> None:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise RuntimeError("transient failure")
            raise asyncio.CancelledError

        with (
            patch.object(monitor, "_poll_cycle", side_effect=_error_then_cancel),
            patch.object(monitor, "_interruptible_sleep", new_callable=AsyncMock),
            patch("sova.supervisor.pr_monitor.log") as mock_log,
        ):
            with pytest.raises(asyncio.CancelledError):
                await monitor.run_loop()

        assert call_count == 2
        mock_log.warning.assert_called()
        assert mock_log.warning.call_args.args[0] == "pr_monitor.cycle_error"


# ---------------------------------------------------------------------------
# Rate limit detection
# ---------------------------------------------------------------------------


class TestRateLimitDetection:
    @pytest.mark.asyncio
    async def test_detects_rate_limit_comment(self) -> None:
        gh_output = json.dumps(
            {
                "comments": [
                    {
                        "author": {"login": "coderabbitai"},
                        "body": "<!-- This is an auto-generated comment: rate limited by coderabbit.ai -->",
                    },
                ]
            }
        )
        result = ShellResult(returncode=0, stdout=gh_output, stderr="")

        with (
            patch("sova.utils.shell.run", new_callable=AsyncMock, return_value=result),
            patch("sova.utils.gh.resolve_gh_env", new_callable=AsyncMock, return_value=None),
        ):
            assert await _is_coderabbit_rate_limited(1, repo="o/r") is True

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("body", "limited"),
        [
            ("> [!WARNING]\n> ## Review limit reached\n> Next review available in 12 minutes.", True),
            ("<!-- This is an auto-generated comment: summarize by coderabbit.ai -->\nAdds a rate limit.", False),
            ("The walkthrough covers the hourly quota, the usage limit and 'Review limit reached'.", False),
        ],
    )
    async def test_only_the_refusal_notice_reads_as_a_refusal(self, body: str, limited: bool) -> None:
        gh_output = json.dumps({"comments": [{"author": {"login": "coderabbitai"}, "body": body}]})
        result = ShellResult(returncode=0, stdout=gh_output, stderr="")

        with (
            patch("sova.utils.shell.run", new_callable=AsyncMock, return_value=result),
            patch("sova.utils.gh.resolve_gh_env", new_callable=AsyncMock, return_value=None),
        ):
            assert await _is_coderabbit_rate_limited(1, repo="o/r") is limited

    @pytest.mark.asyncio
    async def test_no_rate_limit_normal_comment(self) -> None:
        gh_output = json.dumps(
            {
                "comments": [
                    {
                        "author": {"login": "coderabbitai"},
                        "body": "Here is my review of your changes.",
                    },
                ]
            }
        )
        result = ShellResult(returncode=0, stdout=gh_output, stderr="")

        with (
            patch("sova.utils.shell.run", new_callable=AsyncMock, return_value=result),
            patch("sova.utils.gh.resolve_gh_env", new_callable=AsyncMock, return_value=None),
        ):
            assert await _is_coderabbit_rate_limited(1, repo="o/r") is False

    @pytest.mark.asyncio
    async def test_ignores_non_coderabbit_rate_limit_comment(self) -> None:
        gh_output = json.dumps(
            {
                "comments": [
                    {
                        "author": {"login": "someuser"},
                        "body": "We hit a rate limit on the API.",
                    },
                ]
            }
        )
        result = ShellResult(returncode=0, stdout=gh_output, stderr="")

        with (
            patch("sova.utils.shell.run", new_callable=AsyncMock, return_value=result),
            patch("sova.utils.gh.resolve_gh_env", new_callable=AsyncMock, return_value=None),
        ):
            assert await _is_coderabbit_rate_limited(1, repo="o/r") is False

    @pytest.mark.asyncio
    async def test_no_comments(self) -> None:
        result = ShellResult(returncode=0, stdout=json.dumps({"comments": []}), stderr="")

        with (
            patch("sova.utils.shell.run", new_callable=AsyncMock, return_value=result),
            patch("sova.utils.gh.resolve_gh_env", new_callable=AsyncMock, return_value=None),
        ):
            assert await _is_coderabbit_rate_limited(1, repo="o/r") is False

    @pytest.mark.asyncio
    async def test_gh_command_failure_is_unknown(self) -> None:
        result = ShellResult(returncode=1, stdout="", stderr="error")

        with (
            patch("sova.utils.shell.run", new_callable=AsyncMock, return_value=result),
            patch("sova.utils.gh.resolve_gh_env", new_callable=AsyncMock, return_value=None),
        ):
            assert await _is_coderabbit_rate_limited(1, repo="o/r") is None

    @pytest.mark.asyncio
    async def test_malformed_json_is_unknown(self) -> None:
        result = ShellResult(returncode=0, stdout="not valid json{", stderr="")

        with (
            patch("sova.utils.shell.run", new_callable=AsyncMock, return_value=result),
            patch("sova.utils.gh.resolve_gh_env", new_callable=AsyncMock, return_value=None),
        ):
            assert await _is_coderabbit_rate_limited(1, repo="o/r") is None

    @pytest.mark.parametrize(
        "failure",
        [
            pytest.param({"return_value": ShellResult(returncode=1, stdout="", stderr="error")}, id="gh-exit"),
            pytest.param({"return_value": ShellResult(returncode=0, stdout="not json{", stderr="")}, id="bad-json"),
            pytest.param({"side_effect": OSError("no gh")}, id="raised"),
        ],
    )
    @pytest.mark.asyncio
    async def test_a_failed_lookup_is_not_a_cleared_limit(self, tmp_path: Path, failure: dict) -> None:
        """The flag survives the failure, so the retry goes out once a lookup confirms the limit cleared."""
        monitor = _make_monitor(tmp_path)
        prs = [_make_pr(1), _make_pr(2)]
        monitor._initialized = True
        monitor._last_state = {1: PRSnapshot(1, ComputedPRState.AWAITING_REVIEW, "Test PR", rate_limited=True)}

        with (
            patch("sova.work.pr_state.list_open_prs_with_state", new_callable=AsyncMock, return_value=prs),
            patch("sova.utils.shell.run", new_callable=AsyncMock, **failure),
            patch("sova.utils.gh.resolve_gh_env", new_callable=AsyncMock, return_value=None),
            patch.object(monitor, "_retry_coderabbit_review", new_callable=AsyncMock) as mock_retry,
        ):
            await monitor._poll_cycle()

        mock_retry.assert_not_called()
        assert {number: pr.rate_limited for number, pr in monitor._last_state.items()} == {1: True, 2: False}
        assert await _poll_with_gh(monitor, prs, limited=False) == [("view", "1"), ("view", "2"), ("comment", "1")]

    @pytest.mark.asyncio
    async def test_a_quota_hit_during_the_lookups_ends_the_cycle(self, tmp_path: Path) -> None:
        """The cycle stops before any transition, so the next one still sees the state change and the limit."""
        monitor = _make_monitor(tmp_path)
        monitor._initialized = True
        tracked = PRSnapshot(1, ComputedPRState.AWAITING_REVIEW, "Test PR", rate_limited=True)
        monitor._last_state = {1: tracked}
        prs = [_make_pr(1, ComputedPRState.CI_FAILED)]
        quota_hit = ShellResult(returncode=1, stdout="", stderr="API rate limit exceeded")

        with (
            patch("sova.work.pr_state.list_open_prs_with_state", new_callable=AsyncMock, return_value=prs),
            patch("sova.utils.shell.run", new_callable=AsyncMock, return_value=quota_hit) as mock_run,
            patch("sova.utils.gh.resolve_gh_env", new_callable=AsyncMock, return_value=None),
            patch("sova.ipc.notifications.notify") as mock_notify,
        ):
            assert await monitor._poll_cycle() is True

        mock_run.assert_awaited_once()
        mock_notify.assert_not_called()
        assert monitor._last_state == {1: tracked}
        assert tracked.rate_limited is True


# ---------------------------------------------------------------------------
# Exception isolation
# ---------------------------------------------------------------------------


class TestExceptionIsolation:
    @pytest.mark.asyncio
    async def test_failing_pr_does_not_block_others(self, tmp_path: Path) -> None:
        monitor = _make_monitor(tmp_path)
        monitor._initialized = True
        monitor._last_state = {}

        prs = [
            _make_pr(1, ComputedPRState.APPROVED),
            _make_pr(2, ComputedPRState.APPROVED),
        ]

        call_count = 0

        async def _rate_limit_side_effect(pr_number: int, **kwargs: object) -> bool:
            nonlocal call_count
            call_count += 1
            if pr_number == 1:
                raise RuntimeError("API error")
            return False

        with (
            patch(
                "sova.work.pr_state.list_open_prs_with_state",
                new_callable=AsyncMock,
                return_value=prs,
            ),
            patch(
                "sova.supervisor.pr_monitor._is_coderabbit_rate_limited",
                new_callable=AsyncMock,
                side_effect=_rate_limit_side_effect,
            ),
            patch("sova.ipc.notifications.notify"),
        ):
            await monitor._poll_cycle()

        # PR 2 should still be processed despite PR 1 failing
        assert 2 in monitor._last_state

    @pytest.mark.asyncio
    async def test_transition_error_does_not_block_state_update(self, tmp_path: Path) -> None:
        """If _handle_transition raises for one PR, others still get processed."""
        monitor = _make_monitor(tmp_path)
        monitor._initialized = True
        monitor._last_state = {
            1: PRSnapshot(number=1, computed_state=ComputedPRState.AWAITING_REVIEW, title="A"),
            2: PRSnapshot(number=2, computed_state=ComputedPRState.AWAITING_REVIEW, title="B"),
        }

        prs = [
            _make_pr(1, ComputedPRState.APPROVED),
            _make_pr(2, ComputedPRState.APPROVED),
        ]

        original_handle = monitor._handle_transition
        call_order: list[int] = []

        async def _failing_handle(prev: PRSnapshot | None, curr: PRSnapshot) -> None:
            call_order.append(curr.number)
            if curr.number == 1:
                raise RuntimeError("oops")
            await original_handle(prev, curr)

        with (
            patch(
                "sova.work.pr_state.list_open_prs_with_state",
                new_callable=AsyncMock,
                return_value=prs,
            ),
            patch(
                "sova.supervisor.pr_monitor._is_coderabbit_rate_limited",
                new_callable=AsyncMock,
                return_value=False,
            ),
            patch.object(monitor, "_handle_transition", side_effect=_failing_handle),
            patch("sova.ipc.notifications.notify"),
        ):
            assert await monitor._poll_cycle() is False

        assert 1 in monitor._last_state
        assert 2 in monitor._last_state


# ---------------------------------------------------------------------------
# Empty PR list
# ---------------------------------------------------------------------------


class TestEmptyPRList:
    @pytest.mark.asyncio
    async def test_no_prs(self, tmp_path: Path) -> None:
        monitor = _make_monitor(tmp_path)

        with (
            patch(
                "sova.work.pr_state.list_open_prs_with_state",
                new_callable=AsyncMock,
                return_value=[],
            ),
            patch("sova.ipc.notifications.notify") as mock_notify,
        ):
            await monitor._poll_cycle()

        assert monitor._initialized is True
        assert len(monitor._last_state) == 0
        mock_notify.assert_not_called()


# ---------------------------------------------------------------------------
# New PR detection (PR appears after initialization)
# ---------------------------------------------------------------------------


class TestNewPRDetection:
    @pytest.mark.asyncio
    async def test_new_pr_with_notifiable_state(self, tmp_path: Path) -> None:
        """A new PR appearing in a notifiable state should trigger notification."""
        monitor = _make_monitor(tmp_path)
        monitor._initialized = True
        monitor._last_state = {}

        prs = [_make_pr(5, ComputedPRState.CI_FAILED, title="Broken build")]

        with (
            patch(
                "sova.work.pr_state.list_open_prs_with_state",
                new_callable=AsyncMock,
                return_value=prs,
            ),
            patch(
                "sova.supervisor.pr_monitor._is_coderabbit_rate_limited",
                new_callable=AsyncMock,
                return_value=False,
            ),
            patch("sova.ipc.notifications.notify") as mock_notify,
        ):
            await monitor._poll_cycle()

        mock_notify.assert_called_once()
        call_kwargs = mock_notify.call_args.kwargs
        assert call_kwargs["subtitle"] == "PR #5 CI Failed"
        assert call_kwargs["message"] == "Broken build"
        assert monitor._last_state[5].computed_state == ComputedPRState.CI_FAILED


# ---------------------------------------------------------------------------
# resolve_gh_env failure handling
# ---------------------------------------------------------------------------


class TestGhEnvFailure:
    @pytest.mark.asyncio
    async def test_retry_handles_gh_env_failure(self, tmp_path: Path) -> None:
        """_retry_coderabbit_review should not crash if resolve_gh_env raises."""
        monitor = _make_monitor(tmp_path)

        with (
            patch(
                "sova.utils.gh.resolve_gh_env",
                new_callable=AsyncMock,
                side_effect=RuntimeError("auth failed"),
            ),
            patch("sova.utils.shell.run", new_callable=AsyncMock) as mock_run,
        ):
            await monitor._retry_coderabbit_review(1)

        mock_run.assert_not_called()


# ---------------------------------------------------------------------------
# Multi-project PR monitor lifespan
# ---------------------------------------------------------------------------


class TestMultiProjectMonitor:
    def test_failing_project_config_does_not_block_others(self, tmp_path: Path) -> None:
        """One project failing config load should not prevent other monitors."""
        from sova.config.models import NotificationConfig as _NC
        from sova.config.models import PRMonitorConfig as _PMC
        from sova.config.models import ProjectConfig
        from sova.supervisor.pr_monitor import create_monitors_for_projects

        good_cfg = ProjectConfig(
            github_repo="owner/good",
            github_user="user1",
            pr_monitor=_PMC(enabled=True),
            notification=_NC(),
        )

        def _load_config(path: Path) -> ProjectConfig:
            if Path(path).name == "bad":
                raise RuntimeError("config load failed")
            return good_cfg

        with (
            patch(
                "sova.config.registry.list_projects",
                return_value={"good": str(tmp_path / "good"), "bad": str(tmp_path / "bad")},
            ),
            patch("sova.supervisor.pr_monitor.load_config", side_effect=_load_config),
            patch("pathlib.Path.is_dir", return_value=True),
        ):
            monitors = create_monitors_for_projects()

        assert len(monitors) == 1
        assert monitors[0].repo == "owner/good"

    def test_skips_disabled_and_unconfigured_projects(self, tmp_path: Path) -> None:
        """Projects with pr_monitor disabled or no github_repo are skipped."""
        from sova.config.models import NotificationConfig as _NC
        from sova.config.models import PRMonitorConfig as _PMC
        from sova.config.models import ProjectConfig
        from sova.supervisor.pr_monitor import create_monitors_for_projects

        disabled_cfg = ProjectConfig(
            github_repo="owner/disabled",
            github_user="user1",
            pr_monitor=_PMC(enabled=False),
            notification=_NC(),
        )
        no_repo_cfg = ProjectConfig(
            github_repo="",
            github_user="user1",
            pr_monitor=_PMC(enabled=True),
            notification=_NC(),
        )

        disabled_dir = str(tmp_path / "disabled")
        norepo_dir = str(tmp_path / "norepo")
        configs = {disabled_dir: disabled_cfg, norepo_dir: no_repo_cfg}

        with (
            patch(
                "sova.config.registry.list_projects",
                return_value={"disabled": disabled_dir, "norepo": norepo_dir},
            ),
            patch("sova.supervisor.pr_monitor.load_config", side_effect=lambda p: configs[str(p)]),
            patch("pathlib.Path.is_dir", return_value=True),
        ):
            monitors = create_monitors_for_projects()

        assert len(monitors) == 0


# ---------------------------------------------------------------------------
# _NOTIFY_STATES validation
# ---------------------------------------------------------------------------


class TestNotifyStatesValidation:
    def test_all_notify_states_map_to_real_config_fields(self) -> None:
        """Every value in _NOTIFY_STATES must be a valid PRMonitorConfig field."""
        from sova.supervisor.pr_monitor import _NOTIFY_STATES

        for state, flag in _NOTIFY_STATES.items():
            assert flag in PRMonitorConfig.model_fields, f"_NOTIFY_STATES[{state!r}] references unknown field {flag!r}"


# ---------------------------------------------------------------------------
# GitHub API rate limit gate in PR monitor
# ---------------------------------------------------------------------------


class TestPRMonitorRateLimitGate:
    @pytest.mark.asyncio
    async def test_poll_cycle_skips_when_rate_limited(self, tmp_path: Path) -> None:
        """PR monitor should skip its entire poll cycle when the GitHub API is rate limited."""
        from sova.supervisor.github_quota import get_github_quota_tracker

        tracker = get_github_quota_tracker("testuser")
        with patch.object(tracker, "_emit_hit_event"):
            tracker.record_rate_limit_hit()

        monitor = _make_monitor(tmp_path)

        with patch(
            "sova.work.pr_state.list_open_prs_with_state",
            new_callable=AsyncMock,
        ) as mock_list:
            assert await monitor._poll_cycle() is True

        mock_list.assert_not_called()

    @pytest.mark.asyncio
    async def test_poll_cycle_runs_when_not_rate_limited(self, tmp_path: Path) -> None:
        """PR monitor should run normally when the GitHub API is not rate limited."""
        monitor = _make_monitor(tmp_path)

        with (
            patch(
                "sova.work.pr_state.list_open_prs_with_state",
                new_callable=AsyncMock,
                return_value=[],
            ) as mock_list,
        ):
            assert await monitor._poll_cycle() is True

        mock_list.assert_called_once()
        assert monitor._initialized is True


class TestRateCheckCache:
    """Tests for the per-PR CodeRabbit rate-limit check cache."""

    @pytest.mark.asyncio
    async def test_cached_result_skips_api(self) -> None:
        """Second call within TTL should return cached result without API call."""
        rate_limited_comment = {
            "author": {"login": "coderabbitai"},
            "body": "## Review limit reached",
        }
        gh_result = ShellResult(
            stdout='{"comments": [' + json.dumps(rate_limited_comment) + "]}",
            stderr="",
            returncode=0,
        )

        call_count = 0

        async def mock_run(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            return gh_result

        with (
            patch("sova.utils.shell.run", side_effect=mock_run),
            patch("sova.utils.gh.resolve_gh_env", new_callable=AsyncMock, return_value=None),
        ):
            result1 = await _is_coderabbit_rate_limited(42, repo="o/r", github_user="u")
            assert result1 is True
            assert call_count == 1

            result2 = await _is_coderabbit_rate_limited(42, repo="o/r", github_user="u")
            assert result2 is True
            assert call_count == 1  # no additional API call

    @pytest.mark.asyncio
    async def test_different_prs_cached_independently(self) -> None:
        """Cache entries are per-PR, not global."""
        from sova.supervisor.pr_monitor import _rate_check_cache

        gh_result = ShellResult(stdout='{"comments": []}', stderr="", returncode=0)

        with (
            patch("sova.utils.shell.run", new_callable=AsyncMock, return_value=gh_result),
            patch("sova.utils.gh.resolve_gh_env", new_callable=AsyncMock, return_value=None),
        ):
            await _is_coderabbit_rate_limited(10, repo="o/r")
            await _is_coderabbit_rate_limited(20, repo="o/r")

        assert ("o/r", 10) in _rate_check_cache
        assert ("o/r", 20) in _rate_check_cache

    @pytest.mark.asyncio
    async def test_expired_cache_calls_api_again(self) -> None:
        """Expired cache entries should trigger a fresh API call."""
        import time

        from sova.supervisor.pr_monitor import _rate_check_cache

        _rate_check_cache[("o/r", 99)] = (time.monotonic() - 500, False)  # expired

        gh_result = ShellResult(stdout='{"comments": []}', stderr="", returncode=0)
        with (
            patch("sova.utils.shell.run", new_callable=AsyncMock, return_value=gh_result),
            patch("sova.utils.gh.resolve_gh_env", new_callable=AsyncMock, return_value=None),
        ):
            result = await _is_coderabbit_rate_limited(99, repo="o/r")
        assert result is False
        assert _rate_check_cache[("o/r", 99)][1] is False

    @pytest.mark.asyncio
    async def test_same_pr_different_repos_cached_independently(self) -> None:
        """Same PR number in different repos should have independent cache entries."""
        from sova.supervisor.pr_monitor import _rate_check_cache

        gh_result = ShellResult(stdout='{"comments": []}', stderr="", returncode=0)

        with (
            patch("sova.utils.shell.run", new_callable=AsyncMock, return_value=gh_result),
            patch("sova.utils.gh.resolve_gh_env", new_callable=AsyncMock, return_value=None),
        ):
            await _is_coderabbit_rate_limited(1, repo="org/repo-a")
            await _is_coderabbit_rate_limited(1, repo="org/repo-b")

        assert ("org/repo-a", 1) in _rate_check_cache
        assert ("org/repo-b", 1) in _rate_check_cache
