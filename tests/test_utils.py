"""Tests for SOVA utility functions."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from sova.utils.formatting import branch_name, decimal_to_float, decimal_to_json, slugify, truncate


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        pytest.param("Add user authentication", "add-user-authentication", id="basic"),
        pytest.param("Fix bug #42: NullPointer!", "fix-bug-42-nullpointer", id="special-chars"),
        pytest.param("Implementar funcionalidad", "implementar-funcionalidad", id="unicode"),
    ],
)
def test_slugify(title: str, expected: str) -> None:
    assert slugify(title) == expected


def test_slugify_max_length() -> None:
    result = slugify("This is a very long title that should be truncated", max_length=20)
    assert len(result) <= 20
    assert not result.endswith("-")


def test_branch_name_default() -> None:
    assert branch_name(42, "Add login page") == "agent/feat/42-add-login-page"


def test_branch_name_fix_prefix() -> None:
    assert branch_name(10, "Fix crash on startup", prefix="fix") == "agent/fix/10-fix-crash-on-startup"


def test_truncate_short() -> None:
    assert truncate("short", 200) == "short"


def test_truncate_long() -> None:
    result = truncate("a" * 300, 200)
    assert len(result) == 200
    assert result.endswith("...")


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        pytest.param(None, "0.00", id="none"),
        pytest.param(Decimal("1.23"), "1.23", id="value"),
        pytest.param(Decimal("0"), "0", id="zero"),
    ],
)
def test_decimal_to_json(value: Decimal | None, expected: str) -> None:
    assert decimal_to_json(value) == expected


def test_decimal_to_float_converts_nested_values_and_leaves_the_rest() -> None:
    value = {"total": Decimal("1.5"), "days": [Decimal("2"), 3, "x"], "none": None, "nested": {"d": Decimal("0.25")}}
    assert decimal_to_float(value) == {"total": 1.5, "days": [2.0, 3, "x"], "none": None, "nested": {"d": 0.25}}
    assert isinstance(decimal_to_float(Decimal("2")), float)


def test_decimal_to_float_converts_inside_a_tuple() -> None:
    assert decimal_to_float({"pair": (Decimal("1.5"), "x")}) == {"pair": [1.5, "x"]}


@pytest.mark.parametrize("value", ["NaN", "sNaN", "Infinity", "-Infinity"])
def test_decimal_to_float_maps_a_non_finite_decimal_to_none(value: str) -> None:
    result = decimal_to_float({"v": Decimal(value)})
    assert result == {"v": None}
    json.dumps(result, allow_nan=False)


# ---------------------------------------------------------------------------
# markdown utilities
# ---------------------------------------------------------------------------


class TestExtractSection:
    @pytest.mark.parametrize(
        ("text", "heading", "expected"),
        [
            pytest.param(
                "## Intro\nHello\n\n## Body\nContent here.\n\n## End\nBye.", "Body", "Content here.", id="basic"
            ),
            pytest.param("## Intro\nHello\n\n## End\nBye.", "End", "Bye.", id="last-section"),
            pytest.param("## Intro\nHello.", "Missing", "", id="missing-section"),
            pytest.param(
                "## acceptance criteria\nDo the thing.\n", "Acceptance Criteria", "", id="case-sensitive-by-default"
            ),
            pytest.param(
                "##  Acceptance Criteria\nDo the thing.\n",
                "Acceptance Criteria",
                "Do the thing.",
                id="extra-whitespace-after-hashes",
            ),
            # A bare "##" line has nothing after it, so it must never start a section whose heading
            # text actually lives on the next line.
            pytest.param(
                "Intro\n##\nAcceptance Criteria\n- [ ] fake\n\n## Real\nx\n",
                "Acceptance Criteria",
                "",
                id="bare-hashes-do-not-borrow-next-line",
            ),
            # The boundary search must tolerate the same "##" + tab separator as the heading match, or a
            # following heading written with a tab is invisible and its content leaks into this section.
            pytest.param(
                "## Acceptance Criteria\n- [ ] A\n\n##\tOut of Scope\n- [ ] not a criterion\n",
                "Acceptance Criteria",
                "- [ ] A",
                id="tab-separated-following-heading-ends-section",
            ),
            # A body edited in the GitHub web UI uses CRLF, so the heading line ends in "\r" before the
            # "\n" that re.MULTILINE's "$" anchors to.
            pytest.param(
                "## Acceptance Criteria\r\n- [ ] A\r\n\r\n## Out of Scope\r\n- [ ] not a criterion\r\n",
                "Acceptance Criteria",
                "- [ ] A",
                id="heading-with-trailing-carriage-return",
            ),
        ],
    )
    def test_extracts(self, text: str, heading: str, expected: str) -> None:
        from sova.utils.markdown import extract_section

        assert extract_section(text, heading) == expected

    @pytest.mark.parametrize(
        ("text", "heading", "fragments"),
        [
            # The fenced "## This is a comment" must NOT split the section.
            pytest.param(
                "## Solution\n"
                "Do this.\n\n"
                "```python\n"
                "## This is a comment\n"
                "x = 1\n"
                "```\n\n"
                "More solution text.\n\n"
                "## Next Section\n"
                "Other stuff.\n",
                "Solution",
                ["More solution text.", "x = 1"],
                id="python-fence",
            ),
            pytest.param(
                "## Details\n"
                "Some details.\n\n"
                "```bash\n"
                "## heading inside bash\n"
                "echo hello\n"
                "```\n\n"
                "After fence.\n\n"
                "## Other\nEnd.\n",
                "Details",
                ["After fence.", "echo hello"],
                id="bash-fence-with-language-tag",
            ),
        ],
    )
    def test_ignores_headings_inside_code_fence(self, text: str, heading: str, fragments: list[str]) -> None:
        from sova.utils.markdown import extract_section

        result = extract_section(text, heading)
        for fragment in fragments:
            assert fragment in result

    def test_ignore_case_matches_differently_cased_heading(self) -> None:
        from sova.utils.markdown import extract_section

        text = "## acceptance criteria\nDo the thing.\n"
        assert extract_section(text, "Acceptance Criteria", ignore_case=True) == "Do the thing."


class TestRemoveSection:
    def test_removes_section_through_next_heading(self) -> None:
        from sova.utils.markdown import remove_section

        text = "## Intro\nHello.\n\n## Research\nFindings.\n\n## Next\nOther stuff.\n"
        result = remove_section(text, "Research")
        assert "Findings." not in result
        assert "## Intro\nHello." in result
        assert "## Next\nOther stuff." in result

    def test_missing_section_returns_unchanged(self) -> None:
        from sova.utils.markdown import remove_section

        text = "## Intro\nHello."
        assert remove_section(text, "Missing") == text

    def test_heading_inside_fenced_block_does_not_corrupt_offsets(self) -> None:
        """A fenced example containing a literal "## Research" line, placed before
        the real "## Research" section, must not shift the removal offsets:
        ``_strip_fenced_blocks`` masks fence *content* in place (same length,
        same line count) rather than shortening it, so positions found on the
        masked copy still land correctly on the original text."""
        from sova.utils.markdown import remove_section

        text = (
            "## Intro\n"
            "Hello.\n\n"
            "```markdown\n"
            "## Research\n"
            "fake section inside the fence\n"
            "```\n\n"
            "More intro text that must survive.\n\n"
            "## Research\n"
            "Real findings to remove.\n\n"
            "## Next\n"
            "Other stuff that must survive.\n"
        )
        result = remove_section(text, "Research")
        assert "fake section inside the fence" in result
        assert "More intro text that must survive." in result
        assert "Real findings to remove." not in result
        assert "Other stuff that must survive." in result
        assert result.count("## Research") == 1

    def test_removes_final_section_with_preceding_fence(self) -> None:
        """When the removed section has no following ``## `` heading (EOF), the
        preceding prose, including an earlier fenced block, must survive
        byte-for-byte. Exercises the ``end = len(masked)`` branch (no next
        heading found) together with a fence earlier in the text, pinning the
        in-place-masking length invariant ``_strip_fenced_blocks`` depends on."""
        from sova.utils.markdown import remove_section

        text = (
            "## Intro\n"
            "Hello.\n\n"
            "```markdown\n"
            "## Research\n"
            "fake section inside the fence\n"
            "```\n\n"
            "More intro text that must survive.\n\n"
            "## Research\n"
            "Real findings to remove, with no heading after this one.\n"
        )
        result = remove_section(text, "Research")
        assert "fake section inside the fence" in result
        assert "More intro text that must survive." in result
        assert "Real findings to remove" not in result
        assert result.count("## Research") == 1
        assert result == (
            "## Intro\n"
            "Hello.\n\n"
            "```markdown\n"
            "## Research\n"
            "fake section inside the fence\n"
            "```\n\n"
            "More intro text that must survive."
        )

    def test_missing_section_is_stripped_like_the_removed_path(self) -> None:
        """The no-heading-found path and the found-and-removed path must apply the
        same whitespace normalization, so a caller cannot observe different
        behavior depending on whether a section actually existed."""
        from sova.utils.markdown import remove_section

        text = "\n\n## Intro\nHello.\n\n"
        assert remove_section(text, "Missing") == text.strip()


class TestUpsertSection:
    def test_appends_when_heading_missing(self) -> None:
        from sova.utils.markdown import upsert_section

        text = "## Intro\nHello."
        result = upsert_section(text, "Confidence Score", "**80/100**")
        assert "## Intro\nHello." in result
        assert result.endswith("## Confidence Score\n\n**80/100**\n")

    def test_replaces_existing_section_in_place(self) -> None:
        from sova.utils.markdown import upsert_section

        text = "## Intro\nHello.\n\n## Confidence Score\n\nOld: 40/100\n\n## Footer\nBye."
        result = upsert_section(text, "Confidence Score", "New: 90/100")
        assert "Old: 40/100" not in result
        assert "New: 90/100" in result
        assert "## Intro" in result
        assert "## Footer\nBye." in result

    def test_idempotent_on_repeated_calls(self) -> None:
        from sova.utils.markdown import upsert_section

        text = "## Summary\nStuff."
        once = upsert_section(text, "Confidence Score", "**50/100**")
        twice = upsert_section(once, "Confidence Score", "**50/100**")
        assert once == twice
        assert twice.count("## Confidence Score") == 1

    @pytest.mark.parametrize(
        "text",
        [
            pytest.param(
                "## Confidence Score\n\n```markdown\n## Confidence Score\nfake\n```\n\nreal content\n",
                id="backtick-fence",
            ),
            pytest.param(
                "## Confidence Score\n\n~~~markdown\n## Confidence Score\nfake\n~~~\n\nreal content\n", id="tilde-fence"
            ),
        ],
    )
    def test_ignores_heading_inside_code_fence(self, text: str) -> None:
        from sova.utils.markdown import upsert_section

        result = upsert_section(text, "Confidence Score", "updated")
        assert "fake" not in result
        assert "updated" in result

    def test_ignores_heading_inside_longer_backtick_fence(self) -> None:
        from sova.utils.markdown import upsert_section

        # A real heading precedes a fence opened with four backticks that nests
        # a triple-backtick block; the inner "## Confidence Score" line must not
        # be treated as closing the fence early (which would unmask it as a
        # false section boundary and leave the fenced "fake" content behind).
        text = (
            "## Confidence Score\n\nOld: 40/100\n\n"
            "````markdown\n"
            "```\n"
            "## Confidence Score\nfake\n"
            "```\n"
            "````\n\n"
            "real content\n"
        )
        result = upsert_section(text, "Confidence Score", "updated")
        assert "fake" not in result
        assert "Old: 40/100" not in result
        assert "updated" in result
        assert result.count("## Confidence Score") == 1

    def test_tab_separated_following_heading_does_not_lose_its_section(self) -> None:
        """The boundary search must tolerate a "##" + tab following heading,
        matching the heading-match pattern's own tolerance: otherwise the
        following section is treated as part of this one's body and
        overwritten wholesale instead of being left untouched."""
        from sova.utils.markdown import upsert_section

        text = "## Summary\nold\n\n##\tConfidence Score\n\n**85/100**\n"
        result = upsert_section(text, "Summary", "new")
        assert "new" in result
        assert "Confidence Score" in result
        assert "**85/100**" in result

    def test_preserves_blank_line_before_the_next_heading(self) -> None:
        """Splicing new content in must not glue it directly against the
        next heading: the blank line that separated the two sections is part
        of the document's formatting, not something upsert_section owns."""
        from sova.utils.markdown import upsert_section

        text = "## Summary\nold\n\n## Confidence Score\n\n**85/100**\n"
        result = upsert_section(text, "Summary", "new")
        assert "new\n\n## Confidence Score" in result

    def test_replaces_existing_section_with_trailing_carriage_return(self) -> None:
        """A body edited in the GitHub web UI uses CRLF line endings; the
        existing heading must still be found and replaced in place rather
        than appended as a duplicate."""
        from sova.utils.markdown import upsert_section

        text = "## Intro\r\nHello.\r\n\r\n## Confidence Score\r\n\r\nOld: 40/100\r\n\r\n## Footer\r\nBye."
        result = upsert_section(text, "Confidence Score", "New: 90/100")
        assert "Old: 40/100" not in result
        assert "New: 90/100" in result
        assert result.count("## Confidence Score") == 1


class TestStripFencedBlocks:
    @pytest.mark.parametrize(
        "text",
        [
            pytest.param("before\n```\n## Heading\ncode\n```\nafter", id="backtick-fence"),
            pytest.param("before\n~~~\n## Heading\ncode\n~~~\nafter", id="tilde-fence"),
        ],
    )
    def test_masks_fence_content(self, text: str) -> None:
        from sova.utils.markdown import _strip_fenced_blocks

        result = _strip_fenced_blocks(text)
        assert "## Heading" not in result
        assert "before" in result
        assert "after" in result

    def test_preserves_byte_offsets(self) -> None:
        from sova.utils.markdown import _strip_fenced_blocks

        text = "a\n```\nb\nc\nd\n```\ne"
        result = _strip_fenced_blocks(text)
        assert len(result) == len(text)
        assert result.count("\n") == text.count("\n")

    def test_no_fences(self) -> None:
        from sova.utils.markdown import _strip_fenced_blocks

        text = "just plain text\nwith lines"
        assert _strip_fenced_blocks(text) == text

    def test_longer_backtick_fence_containing_triple_backticks(self) -> None:
        from sova.utils.markdown import _strip_fenced_blocks

        text = "before\n````\n## Heading\n```\nstill inside\n````\nafter"
        result = _strip_fenced_blocks(text)
        assert "## Heading" not in result
        assert "still inside" not in result
        assert "before" in result
        assert "after" in result

    def test_closing_fence_must_match_opening_type(self) -> None:
        from sova.utils.markdown import _strip_fenced_blocks

        # A tilde line cannot close a backtick fence: content stays masked
        # through EOF since no valid closer appears.
        text = "before\n```\n## Heading\n~~~\nafter"
        result = _strip_fenced_blocks(text)
        assert "## Heading" not in result
        assert "after" not in result
        assert "before" in result


class TestCloseUnterminatedFence:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            pytest.param("a\n```python\nx = 1\n", "a\n```python\nx = 1\n```", id="backtick"),
            pytest.param("a\n~~~~\nx\n```", "a\n~~~~\nx\n```\n~~~~", id="tilde-with-inner-backticks"),
            pytest.param("a\n```\n", "a\n```\n```", id="trailing-newline-after-open-fence"),
            pytest.param("a\n```python", "a\n```python\n```", id="info-string-without-trailing-newline"),
            pytest.param("a\n````\nx\n```\ny", "a\n````\nx\n```\ny\n````", id="four-backtick-opener-inner-three"),
            pytest.param("a\n  ```\nx", "a\n  ```\nx\n  ```", id="indented-opener"),
            pytest.param(
                "- item\n  ```python\n  x = 1",
                "- item\n  ```python\n  x = 1\n  ```",
                id="fence-inside-list-item",
            ),
        ],
    )
    def test_closes_open_fence_with_its_opener(self, text: str, expected: str) -> None:
        from sova.utils.markdown import close_unterminated_fence

        assert close_unterminated_fence(text) == expected

    @pytest.mark.parametrize(
        "text",
        [
            pytest.param("plain\ntext", id="no-fence"),
            pytest.param("a\n```\nx\n```\nb", id="closed-fence"),
            pytest.param("a\n````\nx\n```\ny\n````", id="four-backtick-fence-closed-by-four"),
            pytest.param("a\n~~~\nx\n~~~\n", id="closed-tilde-fence-with-trailing-newline"),
        ],
    )
    def test_closed_text_is_unchanged(self, text: str) -> None:
        from sova.utils.markdown import close_unterminated_fence

        assert close_unterminated_fence(text) == text


# ---------------------------------------------------------------------------
# resolve_gh_env tests
# ---------------------------------------------------------------------------


class TestResolveGhEnv:
    @pytest.mark.asyncio
    async def test_returns_none_when_no_user(self) -> None:
        from sova.utils.gh import resolve_gh_env

        assert await resolve_gh_env("") is None
        assert await resolve_gh_env(None) is None

    @pytest.mark.asyncio
    @patch("sova.utils.gh.run", new_callable=AsyncMock)
    async def test_returns_env_with_token(self, mock_run: AsyncMock) -> None:
        from sova.utils.gh import resolve_gh_env
        from sova.utils.shell import ShellResult

        mock_run.return_value = ShellResult(returncode=0, stdout="gho_test_token_123\n", stderr="")

        env = await resolve_gh_env("xsovad06")

        assert env is not None
        assert env["GH_TOKEN"] == "gho_test_token_123"
        mock_run.assert_called_once_with("gh", "auth", "token", "--user", "xsovad06")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("returncode", "stderr", "user"),
        [
            pytest.param(1, "no such user", "nonexistent", id="auth-token-fails"),
            pytest.param(0, "", "emptyuser", id="empty-token"),
        ],
    )
    @patch("sova.utils.gh.run", new_callable=AsyncMock)
    async def test_returns_none_without_a_token(
        self, mock_run: AsyncMock, returncode: int, stderr: str, user: str
    ) -> None:
        from sova.utils.gh import resolve_gh_env
        from sova.utils.shell import ShellResult

        mock_run.return_value = ShellResult(returncode=returncode, stdout="", stderr=stderr)

        assert await resolve_gh_env(user) is None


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
    @patch("sova.utils.gh.run", new_callable=AsyncMock)
    async def test_returns_allowed_when_push_true(self, mock_run: AsyncMock) -> None:
        from sova.utils.gh import PushPermission, check_push_permission
        from sova.utils.shell import ShellResult

        mock_run.return_value = ShellResult(returncode=0, stdout="true\n", stderr="")

        result = await check_push_permission("owner/repo")

        assert result.permission is PushPermission.ALLOWED
        mock_run.assert_called_once_with(
            "gh", "api", "repos/owner/repo", "--jq", ".permissions.push", env=None, timeout=15
        )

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
    @patch("sova.utils.gh.resolve_gh_env", new_callable=AsyncMock)
    @patch("sova.utils.gh.run", new_callable=AsyncMock)
    async def test_uses_resolved_env_for_github_user(self, mock_run: AsyncMock, mock_env: AsyncMock) -> None:
        from sova.utils.gh import check_push_permission
        from sova.utils.shell import ShellResult

        mock_env.return_value = {"GH_TOKEN": "abc"}
        mock_run.return_value = ShellResult(returncode=0, stdout="true\n", stderr="")

        result = await check_push_permission("owner/repo", github_user="xsovad06")

        mock_env.assert_called_once_with("xsovad06")
        assert result.checked_as == "xsovad06"

    @pytest.mark.asyncio
    @patch("sova.utils.gh.resolve_gh_env", new_callable=AsyncMock)
    @patch("sova.utils.gh.run", new_callable=AsyncMock)
    async def test_checked_as_none_when_token_resolution_fails(self, mock_run: AsyncMock, mock_env: AsyncMock) -> None:
        """A github_user is configured but resolve_gh_env can't get a token for it
        (never `gh auth login`'d on this machine, expired/revoked cached token). The
        API call then runs under whatever env it was given (None -> ambient-active gh
        account), so checked_as must NOT report the configured user as having been
        checked."""
        from sova.utils.gh import PushPermission, check_push_permission
        from sova.utils.shell import ShellResult

        mock_env.return_value = None
        mock_run.return_value = ShellResult(returncode=0, stdout="false\n", stderr="")

        result = await check_push_permission("owner/repo", github_user="xsovad06")

        mock_run.assert_called_once_with(
            "gh", "api", "repos/owner/repo", "--jq", ".permissions.push", env=None, timeout=15
        )
        assert result.permission is PushPermission.DENIED
        assert result.checked_as is None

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
    @patch("sova.utils.gh.run", new_callable=AsyncMock)
    async def test_does_not_cache_unknown_result(self, mock_run: AsyncMock) -> None:
        from sova.utils.gh import PushPermission, check_push_permission
        from sova.utils.shell import ShellResult

        mock_run.return_value = ShellResult(returncode=1, stdout="", stderr="network error")

        first = await check_push_permission("owner/repo")
        second = await check_push_permission("owner/repo")

        assert first.permission is PushPermission.UNKNOWN
        assert second.permission is PushPermission.UNKNOWN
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
    @patch("sova.utils.gh.resolve_gh_env", new_callable=AsyncMock)
    @patch("sova.utils.gh.run", new_callable=AsyncMock)
    async def test_cache_keyed_by_checked_identity_not_requested_user(
        self, mock_run: AsyncMock, mock_env: AsyncMock
    ) -> None:
        """A confirmed result for an unresolved configured user must be
        cached under the ambient identity's key, not the configured
        (unexercised) user's key: otherwise a later call for that same
        configured user, made after its credentials actually resolve, could
        incorrectly reuse a verdict that reflects a different account."""
        from sova.utils.gh import PushPermission, check_push_permission
        from sova.utils.shell import ShellResult

        mock_env.return_value = None
        mock_run.return_value = ShellResult(returncode=0, stdout="false\n", stderr="")

        first = await check_push_permission("owner/repo", github_user="xsovad06")
        assert first.permission is PushPermission.DENIED
        assert first.checked_as is None
        assert mock_run.call_count == 1

        # Same configured user, now resolving successfully: must not reuse
        # the ambient-identity cache entry from the call above.
        mock_env.return_value = {"GH_TOKEN": "abc"}
        mock_run.return_value = ShellResult(returncode=0, stdout="true\n", stderr="")

        second = await check_push_permission("owner/repo", github_user="xsovad06")
        assert second.permission is PushPermission.ALLOWED
        assert second.checked_as == "xsovad06"
        assert mock_run.call_count == 2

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
    @pytest.mark.parametrize(
        ("name_result", "email_result", "missing"),
        [
            pytest.param((1, ""), (1, ""), ["user.name", "user.email"], id="both-missing"),
            pytest.param((0, "  \n"), (0, "test@example.com\n"), ["user.name"], id="empty-string-treated-as-missing"),
            pytest.param((0, "Test User\n"), (1, ""), ["user.email"], id="email-only-missing"),
        ],
    )
    @patch("sova.utils.shell.run", new_callable=AsyncMock)
    async def test_reports_missing_fields(
        self,
        mock_run: AsyncMock,
        name_result: tuple[int, str],
        email_result: tuple[int, str],
        missing: list[str],
    ) -> None:
        from sova.utils.shell import ShellResult, check_git_identity

        mock_run.side_effect = [
            ShellResult(returncode=name_result[0], stdout=name_result[1], stderr=""),
            ShellResult(returncode=email_result[0], stdout=email_result[1], stderr=""),
        ]
        result = await check_git_identity()
        assert not result.valid
        assert result.missing_fields == missing

    @pytest.mark.asyncio
    @patch("sova.utils.shell.run", new_callable=AsyncMock)
    async def test_passes_cwd(self, mock_run: AsyncMock) -> None:
        from pathlib import Path

        from sova.utils.shell import ShellResult, check_git_identity

        mock_run.return_value = ShellResult(returncode=0, stdout="value\n", stderr="")
        await check_git_identity(cwd=Path("/some/project"))
        for call in mock_run.call_args_list:
            assert call.kwargs.get("cwd") == Path("/some/project")

    @pytest.mark.asyncio
    @patch("sova.utils.shell.run", new_callable=AsyncMock)
    async def test_oserror_returns_empty_identity(self, mock_run: AsyncMock) -> None:
        from sova.utils.shell import check_git_identity

        mock_run.side_effect = OSError("No such file or directory")
        result = await check_git_identity()
        assert not result.valid
        assert result.missing_fields == ["user.name", "user.email"]
