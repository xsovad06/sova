"""Tests for GmailProvider (Gmail awareness via Google API)."""

from __future__ import annotations

import base64
from unittest.mock import MagicMock, patch

import pytest

from sova.awareness.base import ItemCategory
from sova.awareness.providers.gmail import (
    GmailProvider,
    _build_item,
    _categorize,
    _decode_base64,
    _extract_body,
    _is_automated_sender,
    _is_ci_related,
    _parse_date,
)
from sova.config.models import AwarenessConfig


@pytest.fixture
def awareness_config() -> AwarenessConfig:
    return AwarenessConfig(
        enabled=True,
        providers=["gmail"],
        gmail_lookback_hours=24,
        gmail_ignore_labels=["SPAM", "TRASH"],
    )


@pytest.fixture
def gmail_provider(awareness_config: AwarenessConfig) -> GmailProvider:
    return GmailProvider(awareness_config)


def _b64(text: str) -> str:
    """Encode text as URL-safe base64 (matching Gmail API format)."""
    return base64.urlsafe_b64encode(text.encode()).decode()


def _make_message(
    msg_id: str = "msg1",
    thread_id: str = "thread1",
    sender: str = "Alice <alice@example.com>",
    to: str = "me@example.com",
    cc: str = "",
    subject: str = "Test Subject",
    date: str = "Mon, 28 Jul 2026 10:00:00 +0000",
    body_text: str = "Hello world",
    body_html: str = "",
    label_ids: list[str] | None = None,
    mime_type: str = "text/plain",
) -> dict:
    """Build a Gmail API message dict for testing."""
    if label_ids is None:
        label_ids = ["INBOX", "UNREAD"]

    headers = [
        {"name": "From", "value": sender},
        {"name": "To", "value": to},
        {"name": "Subject", "value": subject},
        {"name": "Date", "value": date},
    ]
    if cc:
        headers.append({"name": "Cc", "value": cc})

    if body_html and body_text:
        payload = {
            "mimeType": "multipart/alternative",
            "headers": headers,
            "parts": [
                {"mimeType": "text/plain", "body": {"data": _b64(body_text)}},
                {"mimeType": "text/html", "body": {"data": _b64(body_html)}},
            ],
        }
    elif body_html:
        payload = {
            "mimeType": "text/html",
            "headers": headers,
            "body": {"data": _b64(body_html)},
        }
    else:
        payload = {
            "mimeType": mime_type,
            "headers": headers,
            "body": {"data": _b64(body_text)},
        }

    return {
        "id": msg_id,
        "threadId": thread_id,
        "labelIds": label_ids,
        "payload": payload,
    }


# ---------------------------------------------------------------------------
# is_configured()
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@patch("sova.awareness.providers.gmail._HAS_GOOGLE", False)
async def test_is_configured_no_google_libs(gmail_provider: GmailProvider) -> None:
    assert await gmail_provider.is_configured() is False


@pytest.mark.asyncio
@patch("sova.awareness.providers.gmail._HAS_GOOGLE", True)
@patch("sova.awareness.providers.gmail.authenticate_google")
async def test_is_configured_valid_creds(mock_auth: MagicMock, gmail_provider: GmailProvider) -> None:
    mock_auth.return_value = MagicMock()
    assert await gmail_provider.is_configured() is True


@pytest.mark.asyncio
@patch("sova.awareness.providers.gmail._HAS_GOOGLE", True)
@patch("sova.awareness.providers.gmail.authenticate_google", side_effect=FileNotFoundError("no creds"))
async def test_is_configured_auth_fails(mock_auth: MagicMock, gmail_provider: GmailProvider) -> None:
    assert await gmail_provider.is_configured() is False


@pytest.mark.asyncio
@patch("sova.awareness.providers.gmail._HAS_GOOGLE", True)
@patch("sova.awareness.providers.gmail.authenticate_google")
async def test_is_configured_never_starts_consent_flow(mock_auth: MagicMock, gmail_provider: GmailProvider) -> None:
    """A probe (sova doctor, dashboard status) must not open the browser."""
    mock_auth.return_value = MagicMock()

    await gmail_provider.is_configured()

    assert mock_auth.call_args.kwargs["interactive"] is False


# ---------------------------------------------------------------------------
# fetch_items()
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@patch("sova.awareness.providers.gmail._HAS_GOOGLE", False)
async def test_fetch_no_google_libs(gmail_provider: GmailProvider) -> None:
    items = await gmail_provider.fetch_items()
    assert items == []


@pytest.mark.asyncio
@patch("sova.awareness.providers.gmail._HAS_GOOGLE", True)
@patch("sova.awareness.providers.gmail.authenticate_google", side_effect=Exception("auth fail"))
async def test_fetch_auth_failure(mock_auth: MagicMock, gmail_provider: GmailProvider) -> None:
    items = await gmail_provider.fetch_items()
    assert items == []


@pytest.mark.asyncio
@patch("sova.awareness.providers.gmail._HAS_GOOGLE", True)
@patch("sova.awareness.providers.gmail.build_service")
@patch("sova.awareness.providers.gmail.authenticate_google")
async def test_fetch_read_email_is_dismissed(
    mock_auth: MagicMock, mock_build: MagicMock, gmail_provider: GmailProvider
) -> None:
    """Mail read in Gmail is handled at the source, so it auto-dismisses (UC-7, issue #390)."""
    mock_auth.return_value = MagicMock()
    service = MagicMock()
    mock_build.return_value = service

    msg = _make_message(label_ids=["INBOX"])
    service.users().messages().list().execute.return_value = {"messages": [{"id": "msg1", "threadId": "thread1"}]}
    service.users().messages().get().execute.return_value = msg

    items = await gmail_provider.fetch_items()

    assert len(items) == 1
    assert items[0].category == ItemCategory.DISMISSED
    assert items[0].metadata["is_unread"] is False


@pytest.mark.asyncio
@patch("sova.awareness.providers.gmail._HAS_GOOGLE", True)
@patch("sova.awareness.providers.gmail.build_service")
@patch("sova.awareness.providers.gmail.authenticate_google")
async def test_fetch_thread_dedup(mock_auth: MagicMock, mock_build: MagicMock, gmail_provider: GmailProvider) -> None:
    mock_auth.return_value = MagicMock()
    service = MagicMock()
    mock_build.return_value = service

    service.users().messages().list().execute.return_value = {
        "messages": [
            {"id": "msg1", "threadId": "thread1"},
            {"id": "msg2", "threadId": "thread1"},
            {"id": "msg3", "threadId": "thread2"},
        ]
    }

    msg1 = _make_message(msg_id="msg1", thread_id="thread1")
    msg3 = _make_message(msg_id="msg3", thread_id="thread2", subject="Other thread")

    def get_message_side_effect(*args, **kwargs):
        mock = MagicMock()
        call_msg_id = kwargs.get("id") or (args[0] if args else None)
        if call_msg_id == "msg1":
            mock.execute.return_value = msg1
        elif call_msg_id == "msg3":
            mock.execute.return_value = msg3
        return mock

    service.users().messages().get.side_effect = get_message_side_effect

    items = await gmail_provider.fetch_items()

    assert len(items) == 2


@pytest.mark.asyncio
@patch("sova.awareness.providers.gmail._HAS_GOOGLE", True)
@patch("sova.awareness.providers.gmail.build_service")
@patch("sova.awareness.providers.gmail.authenticate_google")
async def test_fetch_message_error_skipped(
    mock_auth: MagicMock, mock_build: MagicMock, gmail_provider: GmailProvider
) -> None:
    mock_auth.return_value = MagicMock()
    service = MagicMock()
    mock_build.return_value = service

    service.users().messages().list().execute.return_value = {"messages": [{"id": "msg1", "threadId": "thread1"}]}
    service.users().messages().get().execute.side_effect = Exception("API error")

    items = await gmail_provider.fetch_items()

    assert items == []


@pytest.mark.asyncio
@patch("sova.awareness.providers.gmail._HAS_GOOGLE", True)
@patch("sova.awareness.providers.gmail.build_service")
@patch("sova.awareness.providers.gmail.authenticate_google")
async def test_fetch_list_error_returns_empty(
    mock_auth: MagicMock, mock_build: MagicMock, gmail_provider: GmailProvider
) -> None:
    mock_auth.return_value = MagicMock()
    service = MagicMock()
    mock_build.return_value = service

    service.users().messages().list().execute.side_effect = Exception("API error")

    items = await gmail_provider.fetch_items()

    assert items == []


# ---------------------------------------------------------------------------
# Header extraction
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# MIME body extraction
# ---------------------------------------------------------------------------


def test_extract_body_multipart_html_fallback() -> None:
    payload = {
        "mimeType": "multipart/alternative",
        "parts": [
            {"mimeType": "text/html", "body": {"data": _b64("<p>HTML only</p>")}},
        ],
    }
    result = _extract_body(payload)
    assert "HTML only" in result


def test_extract_body_nested_multipart() -> None:
    payload = {
        "mimeType": "multipart/mixed",
        "parts": [
            {
                "mimeType": "multipart/alternative",
                "parts": [
                    {"mimeType": "text/plain", "body": {"data": _b64("Nested plain")}},
                ],
            },
            {"mimeType": "application/pdf", "body": {"data": ""}},
        ],
    }
    assert _extract_body(payload) == "Nested plain"


def test_extract_body_empty_payload() -> None:
    assert _extract_body({}) == ""


def test_extract_body_no_parts_with_data() -> None:
    payload = {
        "mimeType": "application/octet-stream",
        "body": {"data": _b64("raw data")},
    }
    assert _extract_body(payload) == "raw data"


# ---------------------------------------------------------------------------
# Base64 / HTML helpers
# ---------------------------------------------------------------------------


def test_decode_base64_empty() -> None:
    assert _decode_base64("") == ""


def test_decode_base64_invalid() -> None:
    assert _decode_base64("!!!invalid!!!") == ""


# ---------------------------------------------------------------------------
# Date parsing
# ---------------------------------------------------------------------------


def test_parse_date_empty() -> None:
    assert _parse_date("") is None


def test_parse_date_invalid() -> None:
    assert _parse_date("not a date") is None


def test_parse_date_naive_gets_utc() -> None:
    dt = _parse_date("Mon, 28 Jul 2026 10:00:00 -0000")
    assert dt is not None
    assert dt.tzinfo is not None


# ---------------------------------------------------------------------------
# Automated sender detection
# ---------------------------------------------------------------------------


def test_automated_notifications_prefix() -> None:
    assert _is_automated_sender("notifications@example.com") is True


def test_automated_empty() -> None:
    assert _is_automated_sender("") is False


def test_automated_subdomain_match() -> None:
    assert _is_automated_sender("GitHub <notifications@sub.github.com>") is True
    assert _is_automated_sender("JIRA <bot@mail.atlassian.net>") is True


# ---------------------------------------------------------------------------
# Categorization
# ---------------------------------------------------------------------------


def test_categorize_unread_human() -> None:
    result = _categorize(is_unread=True, is_automated=False)
    assert result is not None
    cat, urgency, hint = result
    assert cat == ItemCategory.NEEDS_ATTENTION
    assert urgency == 1
    assert hint != ""


def test_categorize_automated() -> None:
    result = _categorize(is_unread=True, is_automated=True)
    assert result is not None
    cat, urgency, hint = result
    assert cat == ItemCategory.INFORMATIONAL
    assert urgency == 0


def test_categorize_read_human_is_dismissed() -> None:
    result = _categorize(is_unread=False, is_automated=False)
    assert result == (ItemCategory.DISMISSED, 0, "")


# ---------------------------------------------------------------------------
# CI-related detection
# ---------------------------------------------------------------------------


def test_ci_related_github_notifications() -> None:
    assert _is_ci_related("GitHub <notifications@github.com>", "Review requested") is True


def test_ci_related_coderabbit_in_subject() -> None:
    assert _is_ci_related("someone@example.com", "CodeRabbit Review: repo/pr#1") is True


# ---------------------------------------------------------------------------
# _build_item() direct tests
# ---------------------------------------------------------------------------


def test_build_item_empty_id() -> None:
    assert _build_item({}) is None
    assert _build_item({"id": ""}) is None


def test_build_item_ci_email_filtered() -> None:
    msg = _make_message(
        sender="GitHub <noreply@github.com>",
        subject="[org/repo] CI passed",
    )
    assert _build_item(msg) is None


def test_build_item_human_unread() -> None:
    msg = _make_message(
        msg_id="abc123",
        sender="Alice Smith <alice@example.com>",
        subject="Meeting notes",
        label_ids=["INBOX", "UNREAD"],
    )
    item = _build_item(msg)
    assert item is not None
    assert item.id == "gmail:abc123"
    assert item.provider == "gmail"
    assert item.category == ItemCategory.NEEDS_ATTENTION
    assert item.urgency == 1
    assert "Alice Smith" in item.title
    assert "Meeting notes" in item.title
    assert item.metadata["is_unread"] is True
    assert item.metadata["is_automated"] is False


def test_build_item_automated_sender() -> None:
    msg = _make_message(
        sender="Slack <notifications@slack.com>",
        subject="New messages",
        label_ids=["INBOX", "UNREAD"],
    )
    item = _build_item(msg)
    assert item is not None
    assert item.category == ItemCategory.INFORMATIONAL
    assert item.metadata["is_automated"] is True
