"""Tests for the connectivity tracker and DNS probe (network outage resilience)."""

from __future__ import annotations

import asyncio
from unittest.mock import patch

import pytest

from sova.supervisor import network_health
from sova.supervisor.network_health import ConnectivityTracker, probe_connectivity, track_connectivity
from sova.utils.shell import ShellResult


@pytest.fixture(autouse=True)
def _silence_feed():
    # The tracker emits feed events on every transition; the import is lazy and
    # inside a try/except, but patching keeps the tests off the feed service.
    with patch("sova.work.feed.emit_safe"):
        yield


def _unreachable() -> ShellResult:
    return ShellResult(returncode=1, stdout="", stderr="error connecting to api.github.com")


class TestFailureThreshold:
    def test_second_consecutive_failure_declares_outage(self) -> None:
        tracker = ConnectivityTracker()
        tracker.record_failure("github")
        tracker.record_failure("github")
        assert tracker.is_down() is True

    def test_success_resets_the_streak(self) -> None:
        tracker = ConnectivityTracker()
        tracker.record_failure("github")
        tracker.record_success("github")
        tracker.record_failure("github")
        assert tracker.is_down() is False


class TestRecovery:
    def test_success_clears_the_outage(self) -> None:
        tracker = ConnectivityTracker()
        tracker.record_failure("probe", decisive=True)
        tracker.record_success("github")
        assert tracker.is_down() is False

    def test_healthy_for_seconds_is_zero_while_down(self) -> None:
        tracker = ConnectivityTracker()
        tracker.record_failure("probe", decisive=True)
        assert tracker.healthy_for_seconds() == 0.0

    def test_healthy_for_seconds_restarts_at_recovery(self) -> None:
        # The self-heal pass uses this as its flap guard, so a connection that
        # just came back must not report a long healthy streak.
        tracker = ConnectivityTracker()
        tracker.record_failure("probe", decisive=True)
        tracker.record_success("github")
        assert tracker.healthy_for_seconds() < 1.0


class TestEmitOnTransition:
    def test_repeated_flaps_each_emit_their_own_transition(self) -> None:
        with patch("sova.work.feed.emit_safe") as mock_emit:
            tracker = ConnectivityTracker()
            for _ in range(3):
                tracker.record_failure("probe", decisive=True)
                tracker.record_success("github")

        titles = [call.args[0] for call in mock_emit.call_args_list]
        assert titles == ["Network connection lost", "Network connection restored"] * 3


class TestTrackConnectivity:
    def test_unreachable_result_records_failure(self) -> None:
        tracker = ConnectivityTracker()
        with patch.object(network_health, "_tracker", tracker):
            track_connectivity(_unreachable())
            track_connectivity(_unreachable())
        assert tracker.is_down() is True


class TestProbe:
    async def test_first_resolvable_host_reports_reachable(self) -> None:
        tracker = ConnectivityTracker()
        with (
            patch.object(network_health, "_tracker", tracker),
            patch.object(network_health, "_PROBE_HOSTS", ("a.invalid", "b.invalid")),
            patch("asyncio.get_running_loop") as mock_loop,
        ):
            mock_loop.return_value.getaddrinfo = lambda *a, **k: asyncio.sleep(0, result=[("x",)])
            assert await probe_connectivity() is True
        assert tracker.is_down() is False

    async def test_all_hosts_failing_declares_outage(self) -> None:
        tracker = ConnectivityTracker()

        async def _boom(*_args, **_kwargs):
            raise OSError("Name or service not known")

        with (
            patch.object(network_health, "_tracker", tracker),
            patch.object(network_health, "_PROBE_HOSTS", ("a.invalid", "b.invalid")),
            patch("asyncio.get_running_loop") as mock_loop,
        ):
            mock_loop.return_value.getaddrinfo = _boom
            assert await probe_connectivity() is False
        # Decisive: one probe pass is enough, no second observation needed.
        assert tracker.is_down() is True
