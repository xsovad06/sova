"""Tests for the egress filter (sova/llm/egress.py)."""

from __future__ import annotations

import re
import time
from unittest.mock import AsyncMock, patch

import pytest
from pydantic import ValidationError

from sova.adapters.base import Task, TaskAdapter, _get_egress_mode
from sova.config.models import EgressConfig
from sova.llm import egress
from sova.llm.egress import scan_and_redact

# ---------------------------------------------------------------------------
# scan_and_redact: pattern detection
# ---------------------------------------------------------------------------


class TestScanAndRedactPatterns:
    # Each sample is caught by its own table entry only, so an entry that is dropped or narrowed fails here. Tokens
    # are assembled from parts to keep secret scanners quiet.
    @pytest.mark.parametrize(
        ("category", "text", "secret"),
        [
            ("aws_access_key", "id {}", "AKIA" + "Q3EGRM7NX2LPVT5D"),
            ("aws_secret_key", "aws_secret = {}", "wJalrXUtnFEMI/K7MDENG" + "/bPxRfiCYabcdefghij"),
            ("api_key", "api_key={}", "abcd1234" + "efgh"),
            ("sk_api_key", "use {}", "sk-" + "a1B2c3D4e5" * 2),
            ("sk_api_key", "use {}", "sk-" + "proj-a1B2c3D4e5_f6-" + "a1B2c3D4e5"),
            ("sk_api_key", "use {}", "sk-" + "ant-api03-a1B2c3D4e5_f6-g7H8i9J0"),
            ("github_token", "use {}", "ghp_" + "a1B2" * 9),
            ("slack_token", "use {}", "xoxb-" + "123456789012-abcdefghij"),
            ("slack_app_token", "use {}", "xapp-" + "1-A111-222-abcdef"),
            ("bearer_token", "Bearer {}", "abcd1234" + "efgh"),
            ("generic_token", "token: {}", "abcd1234" + "efgh"),
            ("generic_secret", "secret: {}", "abcd1234" + "efgh"),
            ("password", "password={}", "hunter" + "22"),
            ("connection_string", "postgresql://admin:{}@db/app", "hunter" + "22"),
            ("jwt", "use {}", "eyJhbGciOiJSUzI1NiJ9" + ".eyJzdWIiOiIxMjM0NTY3In0" + ".SflKxwRJSMeKKF2QT4fw"),
        ],
    )
    def test_each_kind_of_secret_is_redacted(self, category: str, text: str, secret: str) -> None:
        result = scan_and_redact(text.format(secret))
        assert result.flags == [category]
        assert secret not in result.redacted_text

    @pytest.mark.parametrize("unit", ["redis://", "-eyJ"])
    def test_a_long_run_of_one_prefix_is_scanned_quickly(self, unit: str) -> None:
        started = time.perf_counter()
        assert scan_and_redact(unit * (320_000 // len(unit))).clean
        assert time.perf_counter() - started < 10

    def test_private_key_block(self) -> None:
        text = "-----BEGIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEA..."
        result = scan_and_redact(text)
        assert not result.clean
        assert "private_key" in result.flags

    _RSA_BLOCK = "-----BEGIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEA\nabcdef\n-----END RSA PRIVATE KEY-----"

    def test_private_key_full_block_is_redacted_whole(self) -> None:
        result = scan_and_redact(f"before\n{self._RSA_BLOCK}\nafter")
        assert result.redacted_text == "before\n[REDACTED:private_key]\nafter"

    @pytest.mark.parametrize(
        ("text", "redacted"),
        [
            (f"before\n{_RSA_BLOCK}\nafter", "before\n[REDACTED:private_key]\n\n\n\nafter"),
            ("password:\n  hunter22\nafter", "[REDACTED:password]\n\nafter"),
            ("redis://user:hunter22@db\nafter", "redis://[REDACTED]@db\nafter"),
            (f"secret: {_RSA_BLOCK}\nafter", "secret: [REDACTED:private_key]\n\n\n\nafter"),
            (f'password = """{_RSA_BLOCK}"""\nafter', '[REDACTED:password]\n\n\n"""\nafter'),
            (
                "-----BEGIN ENCRYPTED PRIVATE KEY-----\nMIIFHDBOBgkq\nab==\n-----END ENCRYPTED PRIVATE KEY-----\nafter",
                "[REDACTED:private_key]\n\n\n\nafter",
            ),
            (
                "-----BEGIN RSA PRIVATE KEY-----\n" + "MIIEpAIBAAKCAQEA\n" * 700 + "after it",
                "[REDACTED:private_key]" + "\n" * 701 + "after it",
            ),
        ],
        ids=[
            "key block",
            "value on the next line",
            "one line",
            "key block behind secret",
            "key block behind password",
            "encrypted key",
            "over-long key",
        ],
    )
    def test_keep_lines_leaves_every_later_line_its_number(self, text: str, redacted: str) -> None:
        assert scan_and_redact(text, keep_lines=True).redacted_text == redacted

    def test_keep_lines_expands_group_references(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(egress, "_SENSITIVE_PATTERNS", [(re.compile(r"(id)=\d+"), "id", r"\1=[REDACTED]")])

        assert scan_and_redact("id=42", keep_lines=True).redacted_text == "id=[REDACTED]"


# ---------------------------------------------------------------------------
# filter_egress: mode behavior
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Template Method integration (adapter ABC)
# ---------------------------------------------------------------------------


class TestAdapterEgressIntegration:
    """Test that the adapter ABC's Template Method pattern filters egress."""

    @pytest.fixture()
    def mock_adapter(self) -> AsyncMock:
        """Create a mock adapter with _do_* methods."""
        adapter = AsyncMock(spec=TaskAdapter)
        adapter.repo = "owner/repo"
        adapter.github_user = "testuser"
        # Use real post_comment/post_pr_comment from ABC
        adapter.post_comment = TaskAdapter.post_comment.__get__(adapter)
        adapter.post_pr_comment = TaskAdapter.post_pr_comment.__get__(adapter)
        adapter.post_pr_review = TaskAdapter.post_pr_review.__get__(adapter)
        adapter.edit_body = TaskAdapter.edit_body.__get__(adapter)
        adapter.create_issue = TaskAdapter.create_issue.__get__(adapter)
        return adapter

    async def test_post_comment_blocks_in_block_mode(self, mock_adapter: AsyncMock) -> None:
        with patch("sova.adapters.base._get_egress_mode", return_value="block"):
            await mock_adapter.post_comment("42", "api_key=sk-abcdef1234567890")
            mock_adapter._do_post_comment.assert_not_called()

    async def test_post_comment_passes_in_off_mode(self, mock_adapter: AsyncMock) -> None:
        with patch("sova.adapters.base._get_egress_mode", return_value="off"):
            await mock_adapter.post_comment("42", "api_key=sk-abcdef1234567890")
            mock_adapter._do_post_comment.assert_called_once_with("42", "api_key=sk-abcdef1234567890")

    async def test_post_pr_review_filters_inline_comments(self, mock_adapter: AsyncMock) -> None:
        comments = [
            {"path": "main.py", "line": 10, "body": "Fix: password=hunter2abc"},
            {"path": "config.py", "line": 5, "body": "This looks fine"},
        ]
        with patch("sova.adapters.base._get_egress_mode", return_value="warn"):
            assert await mock_adapter.post_pr_review(1, "Review body", "COMMENT", comments) is True
            mock_adapter._do_post_pr_review.assert_called_once()
            call_comments = mock_adapter._do_post_pr_review.call_args[0][3]
            assert "hunter2abc" not in call_comments[0]["body"]
            assert call_comments[1]["body"] == "This looks fine"

    async def test_post_pr_review_blocks_if_comment_has_secret(self, mock_adapter: AsyncMock) -> None:
        comments = [{"path": "main.py", "line": 10, "body": "password=hunter2abc"}]
        with patch("sova.adapters.base._get_egress_mode", return_value="block"):
            assert await mock_adapter.post_pr_review(1, "Clean body", "COMMENT", comments) is False
            mock_adapter._do_post_pr_review.assert_not_called()

    async def test_post_pr_comment_blocks_in_block_mode(self, mock_adapter: AsyncMock) -> None:
        with patch("sova.adapters.base._get_egress_mode", return_value="block"):
            await mock_adapter.post_pr_comment(1, "api_key=sk-abcdef1234567890")
            mock_adapter._do_post_pr_comment.assert_not_called()

    async def test_post_pr_review_blocks_if_body_has_secret(self, mock_adapter: AsyncMock) -> None:
        with patch("sova.adapters.base._get_egress_mode", return_value="block"):
            assert await mock_adapter.post_pr_review(1, "password=hunter2abc", "COMMENT", []) is False
            mock_adapter._do_post_pr_review.assert_not_called()

    async def test_edit_body_blocks_in_block_mode(self, mock_adapter: AsyncMock) -> None:
        with patch("sova.adapters.base._get_egress_mode", return_value="block"):
            await mock_adapter.edit_body("42", "password=mysecretvalue")
            mock_adapter._do_edit_body.assert_not_called()

    async def test_create_issue_filters_body(self, mock_adapter: AsyncMock) -> None:
        mock_adapter._do_create_issue.return_value = Task(id="1", title="Test")
        with patch("sova.adapters.base._get_egress_mode", return_value="warn"):
            await mock_adapter.create_issue("New task", body="password=secret123")
            call_body = mock_adapter._do_create_issue.call_args[0][1]
            assert "secret123" not in call_body

    async def test_create_issue_blocks_title_raises(self, mock_adapter: AsyncMock) -> None:
        with patch("sova.adapters.base._get_egress_mode", return_value="block"):
            with pytest.raises(RuntimeError, match="Egress filter blocked issue title"):
                await mock_adapter.create_issue("api_key=sk-abcdef1234567890", body="clean body")

    async def test_create_issue_blocked_body_raises(self, mock_adapter: AsyncMock) -> None:
        with patch("sova.adapters.base._get_egress_mode", return_value="block"):
            with pytest.raises(RuntimeError, match="Egress filter blocked issue body"):
                await mock_adapter.create_issue("Clean title", body="password=hunter2abc")


# ---------------------------------------------------------------------------
# _get_egress_mode caching
# ---------------------------------------------------------------------------


class TestGetEgressMode:
    def test_falls_back_to_warn_on_config_error(self) -> None:
        with patch("sova.adapters.base.load_config", side_effect=RuntimeError("no config")):
            result = _get_egress_mode()
            assert result == "warn"


# ---------------------------------------------------------------------------
# Config integration
# ---------------------------------------------------------------------------


class TestEgressConfig:
    def test_default_mode_is_warn(self) -> None:
        cfg = EgressConfig()
        assert cfg.mode == "warn"

    def test_mode_validation(self) -> None:
        for valid in ("off", "warn", "block"):
            cfg = EgressConfig(mode=valid)
            assert cfg.mode == valid

    def test_unknown_key_rejected(self) -> None:
        """EgressConfig uses extra='forbid' to catch typos that would silently weaken the filter."""
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            EgressConfig(mdoe="block")
