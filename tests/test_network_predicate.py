"""Tests for the shared network-outage predicate.

The positive cases are the verbatim ``TaskRun.error_message`` values of a real 20-minute home-internet outage. Keep them
byte-exact: a pattern table that no longer matches the text SOVA persists would silently stop detecting outages.
"""

from __future__ import annotations

from sova.utils.network import looks_like_network_outage
from sova.utils.shell import ShellResult


class TestFalsePositiveGuards:
    def test_errno_matching_is_word_bounded(self) -> None:
        # Two halves of one trap: FileNotFoundError lowercases to "fil-enotfound-error", so a substring test reports a
        # missing CLI binary as an outage, while the real Claude CLI message has the code in parentheses.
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
