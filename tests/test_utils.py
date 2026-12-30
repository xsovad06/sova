"""Tests for SOVA utility functions."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from sova.utils.formatting import branch_name, decimal_to_float, truncate


def test_branch_name_default() -> None:
    assert branch_name(42, "Add login page") == "agent/feat/42-add-login-page"


def test_truncate_short() -> None:
    assert truncate("short", 200) == "short"


def test_decimal_to_float_converts_inside_a_tuple() -> None:
    assert decimal_to_float({"pair": (Decimal("1.5"), "x")}) == {"pair": [1.5, "x"]}


# ---------------------------------------------------------------------------
# markdown utilities
# ---------------------------------------------------------------------------


class TestSectionOffsetsAfterAFence:
    """A fenced ``## Research`` before the real section must not shift offsets taken on the masked copy.

    ``mask_fenced_blocks`` blanks fence content in place (same length, same line count), so a position
    found on the masked text indexes the original directly; these pin that through the section helpers.
    """

    _PREFIX = (
        "## Intro\n"
        "Hello.\n\n"
        "```markdown\n"
        "## Research\n"
        "fake section inside the fence\n"
        "```\n\n"
        "More intro text that must survive.\n\n"
    )

    def test_upsert_replaces_the_real_section_before_a_following_heading(self) -> None:
        from sova.utils.markdown import upsert_section

        text = self._PREFIX + "## Research\nReal findings.\n\n## Next\nOther stuff that must survive.\n"
        assert upsert_section(text, "Research", "New findings.") == (
            self._PREFIX + "## Research\n\nNew findings.\n\n## Next\nOther stuff that must survive.\n"
        )


# ---------------------------------------------------------------------------
# resolve_gh_env tests
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# check_push_permission
# ---------------------------------------------------------------------------


class TestCheckPushPermission:
    @pytest.fixture(autouse=True)
    def _clear_push_permission_cache(self):
        from sova.utils.gh import _push_permission_cache

        _push_permission_cache.clear()
        yield
        _push_permission_cache.clear()

    @pytest.mark.asyncio
    async def test_returns_unknown_when_no_repo(self) -> None:
        from sova.utils.gh import PushPermission, check_push_permission

        result = await check_push_permission("")
        assert result.permission is PushPermission.UNKNOWN
        assert result.checked_as is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("returncode", "stdout", "stderr", "expected"),
        [
            pytest.param(0, "false\n", "", "DENIED", id="push-false-is-denied"),
            pytest.param(1, "", "HTTP 404: Not Found", "DENIED", id="http-404-is-denied"),
            pytest.param(1, "", "network error", "UNKNOWN", id="other-api-failure-is-unknown"),
            # --jq on a permissions object missing "push" emits nothing to stdout but exits 0.
            pytest.param(0, "\n", "", "UNKNOWN", id="missing-permissions-key-is-unknown"),
            # A jq/query error mentioning 'not found' in unrelated prose must not be misread as a definitive
            # denial (the fail-open guarantee's weakest link): only gh's literal 'HTTP 404' shape is a 404.
            pytest.param(
                1, "", 'jq: error: "push" key not found in object', "UNKNOWN", id="not-found-prose-is-not-a-404"
            ),
        ],
    )
    @patch("sova.utils.gh.run", new_callable=AsyncMock)
    async def test_reads_permission_from_api_result(
        self, mock_run: AsyncMock, returncode: int, stdout: str, stderr: str, expected: str
    ) -> None:
        from sova.utils.gh import PushPermission, check_push_permission
        from sova.utils.shell import ShellResult

        mock_run.return_value = ShellResult(returncode=returncode, stdout=stdout, stderr=stderr)

        result = await check_push_permission("owner/repo")
        assert result.permission is PushPermission[expected]

    @pytest.mark.asyncio
    @patch("sova.utils.gh.run", new_callable=AsyncMock)
    async def test_returns_unknown_when_gh_not_installed(self, mock_run: AsyncMock) -> None:
        from sova.utils.gh import PushPermission, check_push_permission

        mock_run.side_effect = FileNotFoundError("gh not found")

        result = await check_push_permission("owner/repo")
        assert result.permission is PushPermission.UNKNOWN

    @pytest.mark.asyncio
    @patch("sova.utils.gh.run", new_callable=AsyncMock)
    async def test_skips_api_call_for_ssh_remote(self, mock_run: AsyncMock, tmp_path: Path) -> None:
        """check_push_permission() verifies a GitHub REST API token, which has no
        bearing on SSH push auth. Skip the API call entirely for an SSH remote
        rather than reporting a verdict for an auth path the real push won't use."""
        from sova.utils.gh import PushPermission, check_push_permission
        from sova.utils.shell import ShellResult

        def fake_run(*args: str, **kwargs: object) -> ShellResult:
            if args[:3] == ("git", "remote", "get-url"):
                return ShellResult(returncode=0, stdout="git@github.com:owner/repo.git\n", stderr="")
            raise AssertionError(f"unexpected call: {args}")

        mock_run.side_effect = fake_run

        result = await check_push_permission("owner/repo", cwd=str(tmp_path / "repo"))

        assert result.permission is PushPermission.UNKNOWN
        mock_run.assert_called_once()

    @pytest.mark.asyncio
    @patch("sova.utils.gh.run", new_callable=AsyncMock)
    async def test_checks_api_for_https_remote(self, mock_run: AsyncMock, tmp_path: Path) -> None:
        from sova.utils.gh import PushPermission, check_push_permission
        from sova.utils.shell import ShellResult

        def fake_run(*args: str, **kwargs: object) -> ShellResult:
            if args[:3] == ("git", "remote", "get-url"):
                return ShellResult(returncode=0, stdout="https://github.com/owner/repo.git\n", stderr="")
            return ShellResult(returncode=0, stdout="true\n", stderr="")

        mock_run.side_effect = fake_run

        result = await check_push_permission("owner/repo", cwd=str(tmp_path / "repo"))

        assert result.permission is PushPermission.ALLOWED
        assert mock_run.call_count == 2

    @pytest.mark.asyncio
    @patch("sova.utils.gh.resolve_gh_env", new_callable=AsyncMock)
    @patch("sova.utils.gh.run", new_callable=AsyncMock)
    async def test_caches_confirmed_result_across_calls(self, mock_run: AsyncMock, mock_env: AsyncMock) -> None:
        """Caching applies once an identity is actually confirmed (checked_as
        is not None); see test_does_not_cache_ambient_result below for the
        unresolved-identity case, where caching must be skipped instead."""
        from sova.utils.gh import PushPermission, check_push_permission
        from sova.utils.shell import ShellResult

        mock_env.return_value = {"GH_TOKEN": "abc"}
        mock_run.return_value = ShellResult(returncode=0, stdout="false\n", stderr="")

        first = await check_push_permission("owner/repo", github_user="xsovad06")
        second = await check_push_permission("owner/repo", github_user="xsovad06")

        assert first.permission is PushPermission.DENIED
        assert second.permission is PushPermission.DENIED
        mock_run.assert_called_once()

    @pytest.mark.asyncio
    @patch("sova.utils.gh.run", new_callable=AsyncMock)
    async def test_does_not_cache_ambient_result(self, mock_run: AsyncMock) -> None:
        """CodeRabbit: when checked_as is None (no user configured, or a
        configured user whose token couldn't be resolved), the API call runs
        under whatever gh account is ambient-active. That account can change
        between calls (a human running `gh auth switch`, a different CI job
        on a shared runner), so a confirmed result must never be cached
        under an unresolved identity: doing so risks a later check silently
        reusing a different account's verdict."""
        from sova.utils.gh import PushPermission, check_push_permission
        from sova.utils.shell import ShellResult

        mock_run.return_value = ShellResult(returncode=0, stdout="false\n", stderr="")

        first = await check_push_permission("owner/repo")
        second = await check_push_permission("owner/repo")

        assert first.permission is PushPermission.DENIED
        assert second.permission is PushPermission.DENIED
        assert mock_run.call_count == 2

    @pytest.mark.asyncio
    @patch("sova.utils.gh.resolve_gh_env", new_callable=AsyncMock)
    async def test_returns_unknown_when_gh_not_installed_for_configured_user(self, mock_env: AsyncMock) -> None:
        """resolve_gh_env(github_user) itself raises OSError (gh binary
        missing) before the API-call try/except is ever reached. This must
        still fail open like every other gh-unavailable path, not propagate
        out of check_push_permission and crash SyncStep."""
        from sova.utils.gh import PushPermission, check_push_permission

        mock_env.side_effect = FileNotFoundError("gh")

        result = await check_push_permission("owner/repo", github_user="xsovad06")

        assert result.permission is PushPermission.UNKNOWN
        assert result.checked_as is None

    @pytest.mark.asyncio
    @patch("sova.supervisor.github_quota.track_rate_limit")
    @patch("sova.utils.gh.resolve_gh_env", new_callable=AsyncMock)
    @patch("sova.utils.gh.run", new_callable=AsyncMock)
    async def test_rate_limit_tracked_under_checked_identity_not_configured_user(
        self, mock_run: AsyncMock, mock_env: AsyncMock, mock_track: AsyncMock
    ) -> None:
        """When token resolution for a configured github_user fails, the API call
        actually runs under the ambient account, so the quota hit must not be
        credited to the unexercised configured identity (the same misattribution
        bug this PR fixed for the user-facing error message)."""
        from sova.utils.gh import check_push_permission
        from sova.utils.shell import ShellResult

        mock_env.return_value = None
        mock_run.return_value = ShellResult(returncode=0, stdout="true\n", stderr="")

        await check_push_permission("owner/repo", github_user="xsovad06")

        mock_track.assert_called_once()
        _, identity = mock_track.call_args.args
        assert identity == ""


# ---------------------------------------------------------------------------
# check_git_identity
# ---------------------------------------------------------------------------


class TestCheckGitIdentity:
    @pytest.mark.asyncio
    @patch("sova.utils.shell.run", new_callable=AsyncMock)
    async def test_both_configured(self, mock_run: AsyncMock) -> None:
        from sova.utils.shell import ShellResult, check_git_identity

        mock_run.side_effect = [
            ShellResult(returncode=0, stdout="Test User\n", stderr=""),
            ShellResult(returncode=0, stdout="test@example.com\n", stderr=""),
        ]
        result = await check_git_identity()
        assert result.valid
        assert result.name == "Test User"
        assert result.email == "test@example.com"
        assert result.missing_fields == []

    @pytest.mark.asyncio
    @patch("sova.utils.shell.run", new_callable=AsyncMock)
    async def test_oserror_returns_empty_identity(self, mock_run: AsyncMock) -> None:
        from sova.utils.shell import check_git_identity

        mock_run.side_effect = OSError("No such file or directory")
        result = await check_git_identity()
        assert not result.valid
        assert result.missing_fields == ["user.name", "user.email"]
