"""Tests for the shared network-outage predicate.

The positive cases are the verbatim ``TaskRun.error_message`` values recorded
during a real 20-minute home-internet outage on 2026-10-01 (Gwym project runs
1610-1613, plus the dashboard's own queue-fetch failure from the same window).
Keeping them byte-exact is the point: a reworded pattern table that no longer
matches the text SOVA actually persists would silently stop detecting outages.
"""

from __future__ import annotations

from sova.utils.network import looks_like_network_outage
from sova.utils.shell import ShellResult


class TestFalsePositiveGuards:
    def test_errno_matching_is_word_bounded(self) -> None:
        # Both halves of one trap, kept as a pair so neither can regress alone:
        # Python's FileNotFoundError lowercases to "fil-enotfound-error", so a
        # plain substring test on the errno code reports a missing CLI binary as
        # an outage, while the real Claude CLI message parenthesizes the code.
        assert looks_like_network_outage("FileNotFoundError: [Errno 2] No such file") is False
        assert looks_like_network_outage("API Error: check your internet or DNS (ENOTFOUND)") is True


class TestShellResultProperty:
    def test_detects_outage_in_stderr(self) -> None:
        result = ShellResult(returncode=1, stdout="", stderr="error connecting to api.github.com")
        assert result.is_network_unreachable is True

    def test_successful_command_is_never_unreachable(self) -> None:
        # Guards the same way is_rate_limited does: a command that succeeded
        # cannot have failed for transport reasons, whatever its output says.
        result = ShellResult(returncode=0, stdout="", stderr="error connecting to api.github.com")
        assert result.is_network_unreachable is False

    def test_rate_limited_is_not_unreachable(self) -> None:
        # A throttled call reached the API; an unreachable one never left the
        # machine. The two states must not alias.
        result = ShellResult(returncode=1, stdout="", stderr="API rate limit exceeded for user")
        assert result.is_rate_limited is True
        assert result.is_network_unreachable is False
