"""Tests for the ntfy notification backend, the per-kind filter and the notify() kind guard."""

from __future__ import annotations

import ast
import asyncio
import json
import os
import stat
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from sova.config.models import NotificationConfig
from sova.ipc import notifications as notifications_mod
from sova.ipc.notifications import (
    NotificationKind,
    SendOutcome,
    build_item_url,
    notify,
    send_ntfy_notification,
    send_webhook_notification,
)
from sova.llm import keyring_store
from sova.runs.outcome import OutcomeValidation

pytestmark = pytest.mark.usefixtures("migrated_db_from_template")

SOVA_ROOT = Path(__file__).resolve().parent.parent / "sova"
TOKEN = "tk_secret_value"


def _ntfy_config(**overrides: object) -> NotificationConfig:
    values: dict[str, object] = {"ntfy_url": "https://ntfy.example.com", "ntfy_topic": "sova"}
    values.update(overrides)
    return NotificationConfig(**values)


def _mock_http(response: MagicMock | None = None) -> tuple[MagicMock, MagicMock]:
    """Patch httpx.AsyncClient in the notifications module; returns (client_cls, client)."""
    client = MagicMock()
    client.post = AsyncMock(return_value=response or MagicMock(status_code=200))
    patcher = patch("sova.ipc.notifications.httpx.AsyncClient")
    client_cls = patcher.start()
    client_cls.return_value.__aenter__.return_value = client
    return patcher, client


@pytest.fixture
def http_client():
    patcher, client = _mock_http()
    yield client
    patcher.stop()


@pytest.fixture(autouse=True)
def _no_keyring():
    with patch.object(keyring_store, "get_secret", return_value=None):
        yield


def _notify_message(call: object) -> str:
    """The ``message`` a ``notify()`` call carried, whether passed by keyword or as the third positional argument."""
    args, kwargs = call.args, call.kwargs  # type: ignore[attr-defined]
    return kwargs["message"] if "message" in kwargs else args[2]


async def _drain() -> None:
    await asyncio.sleep(0)
    await asyncio.sleep(0)


class TestBuildItemUrl:
    @pytest.mark.parametrize(
        ("base", "run_id", "expected"),
        [
            ("https://sova.example.com", 7, "https://sova.example.com/work/7"),
            ("https://sova.example.com/", 7, "https://sova.example.com/work/7"),
            ("https://sova.example.com//", None, "https://sova.example.com/work"),
            ("https://sova.example.com", 0, "https://sova.example.com/work/0"),
            ("", 7, ""),
            ("   ", None, ""),
        ],
    )
    def test_build_item_url(self, base: str, run_id: int | None, expected: str) -> None:
        assert build_item_url(base, run_id) == expected

    def test_link_paths_are_real_dashboard_pages(self) -> None:
        """A route rename must break this test, not every notification link (a 404 or a redirect hop)."""
        from sova.ipc.notifications import RUN_PAGE_PATH, WORK_PAGE_PATH

        source = (SOVA_ROOT / "dashboard" / "app.py").read_text(encoding="utf-8")
        run_route = RUN_PAGE_PATH.format(run_id="{run_id}")
        assert f'@app.get("{run_route}")' in source
        assert f'@app.get("{WORK_PAGE_PATH}")' in source
        # The run page must render the run detail template, not redirect (/runs/{id} only redirects).
        run_handler = source.split(f'@app.get("{run_route}")', 1)[1].split("@app.", 1)[0]
        assert "run_detail.html" in run_handler


class TestNtfyDispatch:
    @pytest.mark.parametrize(
        ("kind", "events", "sent"),
        [
            (NotificationKind.NEEDS_HUMAN, ["needs_human", "failed"], True),
            (NotificationKind.FAILED, ["needs_human", "failed"], True),
            (NotificationKind.FINISHED, ["needs_human", "failed"], False),
            (NotificationKind.INFO, ["needs_human", "failed"], False),
            (NotificationKind.FINISHED, ["finished"], True),
            (NotificationKind.NEEDS_HUMAN, [], False),
            ("failed", ["failed"], True),
            ("FAILED", ["failed"], True),
            (" failed ", ["failed"], True),
            (" Needs_Human", ["needs_human"], True),
            ("not-a-kind", ["info"], True),
            ("not-a-kind", ["failed"], False),
        ],
    )
    async def test_kind_filter(self, kind: str, events: list[str], sent: bool) -> None:
        config = _ntfy_config(ntfy_events=events)
        with patch(
            "sova.ipc.notifications.send_ntfy_notification", new_callable=AsyncMock, return_value=SendOutcome.SENT
        ) as mock_ntfy:
            notify(config, "SOVA", "Body", kind=kind)
            await _drain()
        assert mock_ntfy.await_count == (1 if sent else 0)

    @pytest.mark.parametrize(("url", "topic"), [("", "sova"), ("https://ntfy.example.com", ""), ("", "")])
    async def test_skipped_when_url_or_topic_empty(self, url: str, topic: str) -> None:
        config = _ntfy_config(ntfy_url=url, ntfy_topic=topic)
        with patch(
            "sova.ipc.notifications.send_ntfy_notification", new_callable=AsyncMock, return_value=SendOutcome.SENT
        ) as mock_ntfy:
            notify(config, "SOVA", "Body", kind=NotificationKind.FAILED)
            await _drain()
        mock_ntfy.assert_not_awaited()

    async def test_unknown_event_entries_are_ignored_not_raised(self) -> None:
        config = _ntfy_config(ntfy_events=["bogus", "failed"])
        with patch(
            "sova.ipc.notifications.send_ntfy_notification", new_callable=AsyncMock, return_value=SendOutcome.SENT
        ) as mock_ntfy:
            notify(config, "SOVA", "Body", kind=NotificationKind.FAILED)
            await _drain()
        assert mock_ntfy.await_count == 1

    async def test_unknown_event_warns_once_per_process(self) -> None:
        from sova.ipc import notifications

        notifications._warned_unknown_events.clear()
        config = _ntfy_config(ntfy_events=["bogus", "failed"])
        with (
            patch(
                "sova.ipc.notifications.send_ntfy_notification", new_callable=AsyncMock, return_value=SendOutcome.SENT
            ),
            patch("sova.ipc.notifications.log") as mock_log,
        ):
            for _ in range(3):
                notify(config, "SOVA", "Body", kind=NotificationKind.FAILED)
            await _drain()

        unknown_warnings = [c for c in mock_log.warning.call_args_list if c.args[0] == "notify.ntfy_unknown_events"]
        assert len(unknown_warnings) == 1
        assert unknown_warnings[0].kwargs["events"] == ["bogus"]

    async def test_other_channels_receive_every_kind(self) -> None:
        config = _ntfy_config(ntfy_events=["failed"], webhook_url="https://hooks.example.com/sova")
        with (
            patch("sova.ipc.notifications.send_webhook_notification", new_callable=AsyncMock) as mock_webhook,
            patch(
                "sova.ipc.notifications.send_ntfy_notification", new_callable=AsyncMock, return_value=SendOutcome.SENT
            ) as mock_ntfy,
        ):
            notify(config, "SOVA", "Body", kind=NotificationKind.INFO)
            await _drain()
        assert mock_webhook.await_count == 1
        mock_ntfy.assert_not_awaited()

    async def test_each_call_posts_once_without_dedup(self) -> None:
        config = _ntfy_config()
        with patch(
            "sova.ipc.notifications.send_ntfy_notification", new_callable=AsyncMock, return_value=SendOutcome.SENT
        ) as mock_ntfy:
            for _ in range(2):
                notify(config, "SOVA", "Body", kind=NotificationKind.NEEDS_HUMAN, issue="9", run_id=3)
            await _drain()
        assert mock_ntfy.await_count == 2

    @pytest.mark.parametrize(
        ("subtitle", "expected_title"),
        [("Developer failed #12", "Developer failed #12"), ("", "SOVA")],
    )
    async def test_ntfy_title_is_the_subtitle_when_there_is_one(self, subtitle: str, expected_title: str) -> None:
        """The subtitle names the event, so it leads; without one the title stays, and the body is never merged."""
        config = _ntfy_config()
        with patch(
            "sova.ipc.notifications.send_ntfy_notification", new_callable=AsyncMock, return_value=SendOutcome.SENT
        ) as mock_ntfy:
            notify(config, "SOVA", "proj | boom", kind=NotificationKind.FAILED, subtitle=subtitle)
            await _drain()
        assert mock_ntfy.call_args.args[1] == expected_title
        assert mock_ntfy.call_args.args[2] == "proj | boom"

    async def test_click_url_passed_to_ntfy(self) -> None:
        config = _ntfy_config(link_base_url="https://sova.example.com/")
        with patch(
            "sova.ipc.notifications.send_ntfy_notification", new_callable=AsyncMock, return_value=SendOutcome.SENT
        ) as mock_ntfy:
            notify(config, "SOVA", "Body", kind=NotificationKind.FAILED, run_id=12)
            await _drain()
        assert mock_ntfy.call_args.kwargs["click_url"] == "https://sova.example.com/work/12"


class TestNtfyTagNames:
    def test_every_tag_is_a_name_ntfy_renders_as_an_emoji(self) -> None:
        """A name outside ntfy's emoji list shows no symbol (``raised_hand`` shipped that way), so pin the names."""
        from sova.ipc.notifications import _NTFY_TAGS

        # Names checked against https://docs.ntfy.sh/emojis/ on 2026-11-24.
        known = {"bell", "warning", "white_check_mark", "information_source"}
        assert {tag for tags in _NTFY_TAGS.values() for tag in tags} <= known
        assert set(_NTFY_TAGS) == set(NotificationKind)


class TestSendNtfy:
    async def test_posts_json_to_server_root(self, http_client: MagicMock) -> None:
        config = _ntfy_config(ntfy_url="https://ntfy.example.com/", ntfy_token=TOKEN)
        await send_ntfy_notification(
            config, "SOVA", "Body", kind=NotificationKind.NEEDS_HUMAN, click_url="https://sova.example.com/agents"
        )

        http_client.post.assert_awaited_once()
        call = http_client.post.call_args
        assert call.args[0] == "https://ntfy.example.com/"
        assert call.kwargs["json"] == {
            "topic": "sova",
            "title": "SOVA",
            "message": "Body",
            "priority": 4,
            "tags": ["bell"],
            "click": "https://sova.example.com/agents",
        }
        assert call.kwargs["headers"] == {"Authorization": f"Bearer {TOKEN}"}
        assert TOKEN not in str(call.kwargs["json"])
        assert TOKEN not in call.args[0]

    async def test_default_priority_and_no_click_without_link(self, http_client: MagicMock) -> None:
        await send_ntfy_notification(_ntfy_config(), "SOVA", "Body", kind=NotificationKind.FAILED)

        payload = http_client.post.call_args.kwargs["json"]
        assert payload["priority"] == 3
        assert payload["tags"] == ["warning"]
        assert "click" not in payload

    async def test_long_message_truncated_to_ntfy_limit(self, http_client: MagicMock) -> None:
        await send_ntfy_notification(_ntfy_config(), "SOVA", "\u00e9" * 5000)

        message = http_client.post.call_args.kwargs["json"]["message"]
        assert len(message.encode("utf-8")) <= 4096
        assert message == "\u00e9" * 2048

    async def test_no_authorization_header_without_token(self, http_client: MagicMock) -> None:
        await send_ntfy_notification(_ntfy_config(), "SOVA", "Body")

        assert http_client.post.call_args.kwargs["headers"] == {}

    async def test_keyring_token_wins_over_database_value(self, http_client: MagicMock, tmp_path: Path) -> None:
        with patch.object(keyring_store, "get_secret", return_value="from-keyring"):
            await send_ntfy_notification(
                _ntfy_config(ntfy_token="keyring:stored"), "SOVA", "Body", project_dir=tmp_path
            )

        assert http_client.post.call_args.kwargs["headers"] == {"Authorization": "Bearer from-keyring"}

    async def test_env_token_overrides_keyring_entry(
        self, http_client: MagicMock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Rotating a token via the environment must replace a stale keyring entry."""
        monkeypatch.setenv(keyring_store.NTFY_TOKEN_ENV, "from-env")
        with patch.object(keyring_store, "get_secret", return_value="stale-keyring"):
            await send_ntfy_notification(_ntfy_config(ntfy_token="from-env"), "SOVA", "Body", project_dir=tmp_path)

        assert http_client.post.call_args.kwargs["headers"] == {"Authorization": "Bearer from-env"}

    async def test_blank_env_token_falls_back_to_keyring(
        self, http_client: MagicMock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(keyring_store.NTFY_TOKEN_ENV, "   ")
        with patch.object(keyring_store, "get_secret", return_value="from-keyring"):
            await send_ntfy_notification(_ntfy_config(), "SOVA", "Body", project_dir=tmp_path)

        assert http_client.post.call_args.kwargs["headers"] == {"Authorization": "Bearer from-keyring"}

    async def test_empty_url_or_topic_sends_nothing(self, http_client: MagicMock) -> None:
        await send_ntfy_notification(_ntfy_config(ntfy_topic=""), "SOVA", "Body")

        http_client.post.assert_not_awaited()

    async def test_non_2xx_is_logged_without_token_and_not_raised(self) -> None:
        request = httpx.Request("POST", "https://ntfy.example.com/")
        response = httpx.Response(401, request=request)
        mock_response = MagicMock()
        mock_response.raise_for_status.side_effect = httpx.HTTPStatusError("401", request=request, response=response)
        patcher, _client = _mock_http(mock_response)
        try:
            with patch("sova.ipc.notifications.log") as mock_log:
                await send_ntfy_notification(_ntfy_config(ntfy_token=TOKEN), "SOVA", "Body")
        finally:
            patcher.stop()

        mock_log.warning.assert_called_once()
        args, kwargs = mock_log.warning.call_args
        assert "exc_info" not in kwargs
        assert kwargs["error"] == "HTTPStatusError"
        assert kwargs["host"] == "ntfy.example.com"
        assert kwargs["status"] == 401
        assert kwargs["topic"] == "sova"
        assert TOKEN not in str(args) + str(kwargs)

    async def test_network_error_is_logged_not_raised(self, http_client: MagicMock) -> None:
        http_client.post.side_effect = httpx.ConnectError("refused")

        with patch("sova.ipc.notifications.log") as mock_log:
            await send_ntfy_notification(_ntfy_config(), "SOVA", "Body")

        kwargs = mock_log.warning.call_args.kwargs
        assert kwargs["status"] is None
        assert "exc_info" not in kwargs
        assert kwargs["error"] == "ConnectError"
        assert kwargs["host"] == "ntfy.example.com"

    async def test_url_userinfo_is_never_logged(self, http_client: MagicMock) -> None:
        """An ntfy_url with credentials, or one httpx rejects (its message quotes the URL), logs only the host."""
        http_client.post.side_effect = httpx.InvalidURL("Invalid port: 'x' in https://user:pw@ntfy.example.com:x/")

        with patch("sova.ipc.notifications.log") as mock_log:
            await send_ntfy_notification(_ntfy_config(ntfy_url="https://user:pw@ntfy.example.com"), "SOVA", "Body")

        args, kwargs = mock_log.warning.call_args
        assert kwargs["host"] == "ntfy.example.com"
        assert kwargs["error"] == "InvalidURL"
        assert "pw" not in str(args) + str(kwargs)


def _status_error(status: int) -> MagicMock:
    request = httpx.Request("POST", "https://ntfy.example.com/")
    response = MagicMock()
    response.raise_for_status.side_effect = httpx.HTTPStatusError(
        str(status), request=request, response=httpx.Response(status, request=request)
    )
    return response


@pytest.fixture
def push_states():
    """The in-memory push records; conftest's autouse ``_reset_push_states`` clears them around every test."""
    from sova.ipc import notifications

    return notifications._push_states


class TestNtfyRetry:
    @pytest.mark.parametrize(
        ("response", "side_effect", "expected"),
        [
            (MagicMock(status_code=200), None, SendOutcome.SENT),
            (_status_error(503), None, SendOutcome.RETRYABLE),
            (_status_error(429), None, SendOutcome.RETRYABLE),
            (_status_error(401), None, SendOutcome.REJECTED),
            (_status_error(404), None, SendOutcome.REJECTED),
            (None, httpx.ConnectError("refused"), SendOutcome.RETRYABLE),
            (None, httpx.ReadTimeout("slow"), SendOutcome.RETRYABLE),
            (None, httpx.InvalidURL("bad port"), SendOutcome.REJECTED),
            (None, httpx.UnsupportedProtocol("ftp"), SendOutcome.REJECTED),
        ],
    )
    async def test_one_attempt_classifies_its_failure(
        self, response: MagicMock | None, side_effect: Exception | None, expected: SendOutcome
    ) -> None:
        patcher, client = _mock_http(response)
        client.post.side_effect = side_effect
        try:
            assert await send_ntfy_notification(_ntfy_config(), "SOVA", "Body") is expected
        finally:
            patcher.stop()
        assert client.post.call_args.kwargs["timeout"] == notifications_mod._NTFY_ATTEMPT_TIMEOUT_SECONDS

    @pytest.mark.parametrize(
        ("outcomes", "delivered", "failures", "sleeps"),
        [
            ([SendOutcome.SENT], True, 0, []),
            ([SendOutcome.RETRYABLE, SendOutcome.RETRYABLE, SendOutcome.SENT], True, 0, [1.0, 2.0]),
            ([SendOutcome.RETRYABLE] * 3, False, 1, [1.0, 2.0]),
            ([SendOutcome.REJECTED], False, 1, []),
            ([SendOutcome.RETRYABLE, SendOutcome.REJECTED], False, 1, [1.0]),
        ],
    )
    async def test_retries_only_a_retryable_failure_and_counts_the_final_outcome(
        self, push_states: dict, tmp_path: Path, outcomes: list, delivered: bool, failures: int, sleeps: list
    ) -> None:
        from sova.ipc.notifications import _deliver_ntfy, push_status

        send = AsyncMock(side_effect=outcomes)
        with (
            patch("sova.ipc.notifications.send_ntfy_notification", new=send),
            patch("sova.ipc.notifications.asyncio.sleep", new_callable=AsyncMock) as sleep,
        ):
            result = await _deliver_ntfy(
                _ntfy_config(), "T", "Body", kind=NotificationKind.FAILED, click_url="", project_dir=tmp_path
            )

        assert result is delivered
        assert send.await_count == len(outcomes)
        assert [c.args[0] for c in sleep.await_args_list] == sleeps
        status = push_status(tmp_path, _ntfy_config())
        assert status["consecutive_failures"] == failures
        assert (status["last_success_at"] is not None) is delivered
        assert (status["last_failure_at"] is not None) is not delivered

    async def test_success_resets_the_failure_count_and_projects_are_kept_apart(
        self, push_states: dict, tmp_path: Path
    ) -> None:
        from sova.ipc.notifications import push_status, record_push_result

        alpha, beta = tmp_path / "alpha", tmp_path / "beta"
        assert [record_push_result(alpha, False) for _ in range(2)] == [1, 2]
        record_push_result(beta, True)
        assert push_status(alpha, _ntfy_config())["consecutive_failures"] == 2
        assert push_status(beta, _ntfy_config())["consecutive_failures"] == 0
        assert record_push_result(alpha, True) == 0
        status = push_status(alpha, _ntfy_config())
        assert status["consecutive_failures"] == 0
        assert status["last_success_at"] is not None
        assert status["last_failure_at"] is not None

    async def test_unconfigured_ntfy_reports_nothing_and_records_nothing(
        self, push_states: dict, tmp_path: Path
    ) -> None:
        from sova.ipc.notifications import _deliver_ntfy, push_status

        config = _ntfy_config(ntfy_topic="")
        assert not await _deliver_ntfy(
            config, "T", "Body", kind=NotificationKind.FAILED, click_url="", project_dir=tmp_path
        )
        assert push_states == {}
        assert push_status(tmp_path, config) == {
            "configured": False,
            "last_success_at": None,
            "last_failure_at": None,
            "consecutive_failures": 0,
        }

    @pytest.mark.parametrize(("desktop", "banners"), [(True, 1), (False, 0)])
    async def test_desktop_fallback_once_per_run_of_failures_where_configured(
        self, push_states: dict, tmp_path: Path, desktop: bool, banners: int
    ) -> None:
        """notify() already put each event on the desktop, so the fallback only says the phone is missing alerts."""
        from sova.ipc.notifications import _deliver_ntfy

        config = _ntfy_config(desktop=desktop)
        send = AsyncMock(return_value=SendOutcome.REJECTED)
        with (
            patch("sova.ipc.notifications.send_ntfy_notification", new=send),
            patch("sova.ipc.notifications.send_desktop_notification", new_callable=AsyncMock) as banner,
        ):
            for _ in range(2):
                await _deliver_ntfy(
                    config,
                    "Developer failed #12",
                    "Body",
                    kind=NotificationKind.FAILED,
                    click_url="",
                    project_dir=tmp_path,
                )

        assert banner.await_count == banners
        if banners:
            assert "Developer failed #12" in banner.await_args.args[1]

    async def test_a_success_re_arms_the_desktop_fallback_for_the_next_outage(
        self, push_states: dict, tmp_path: Path
    ) -> None:
        """Fail, fail, succeed, fail: one banner per run of failures, so two in all."""
        from sova.ipc.notifications import _deliver_ntfy

        config = _ntfy_config(desktop=True)
        outcomes = [SendOutcome.REJECTED, SendOutcome.REJECTED, SendOutcome.SENT, SendOutcome.REJECTED]
        send = AsyncMock(side_effect=outcomes)
        with (
            patch("sova.ipc.notifications.send_ntfy_notification", new=send),
            patch("sova.ipc.notifications.send_desktop_notification", new_callable=AsyncMock) as banner,
        ):
            for _ in outcomes:
                await _deliver_ntfy(
                    config, "T", "Body", kind=NotificationKind.FAILED, click_url="", project_dir=tmp_path
                )

        assert banner.await_count == 2

    async def test_a_hanging_desktop_banner_is_cut_off_at_its_budget(self, push_states: dict, tmp_path: Path) -> None:
        """The fallback shares the drain window, so a stuck notifier must not outlast its allowance."""
        from sova.ipc.notifications import _deliver_ntfy

        async def hang(*_args: object, **_kwargs: object) -> None:
            await asyncio.sleep(60)

        with (
            patch("sova.ipc.notifications.send_ntfy_notification", new=AsyncMock(return_value=SendOutcome.REJECTED)),
            patch("sova.ipc.notifications.send_desktop_notification", new=hang),
            patch.object(notifications_mod, "_DESKTOP_FALLBACK_BUDGET_SECONDS", 0.05),
        ):
            async with asyncio.timeout(5):
                delivered = await _deliver_ntfy(
                    _ntfy_config(desktop=True),
                    "T",
                    "Body",
                    kind=NotificationKind.FAILED,
                    click_url="",
                    project_dir=tmp_path,
                )

        assert delivered is False

    async def test_drain_waits_for_the_whole_retry_sequence(self, push_states: dict, tmp_path: Path) -> None:
        from sova.ipc.notifications import drain_notifications, push_status

        send = AsyncMock(side_effect=[SendOutcome.RETRYABLE, SendOutcome.RETRYABLE, SendOutcome.SENT])
        with (
            patch("sova.ipc.notifications.send_ntfy_notification", new=send),
            patch.object(notifications_mod, "_NTFY_RETRY_DELAYS_SECONDS", (0.01, 0.01)),
        ):
            notify(_ntfy_config(), "SOVA", "Body", kind=NotificationKind.FAILED, project_dir=tmp_path)
            assert await drain_notifications()

        assert send.await_count == 3
        assert push_status(tmp_path, _ntfy_config())["last_success_at"] is not None

    async def test_a_hanging_post_is_bounded_end_to_end_and_retried(self, tmp_path: Path) -> None:
        """httpx's timeout is per phase; a trickling server must still end each attempt at the attempt bound."""
        from sova.ipc.notifications import _deliver_ntfy, push_status

        async def hang(*_args: object, **_kwargs: object) -> None:
            await asyncio.sleep(60)

        patcher, client = _mock_http(None)
        client.post.side_effect = hang
        try:
            with (
                patch.object(notifications_mod, "_NTFY_ATTEMPT_TIMEOUT_SECONDS", 0.05),
                patch.object(notifications_mod, "_NTFY_RETRY_DELAYS_SECONDS", (0.01, 0.01)),
            ):
                async with asyncio.timeout(5):
                    delivered = await _deliver_ntfy(
                        _ntfy_config(), "T", "Body", kind=NotificationKind.FAILED, click_url="", project_dir=tmp_path
                    )
        finally:
            patcher.stop()

        assert delivered is False
        assert client.post.await_count == notifications_mod._NTFY_ATTEMPTS
        assert push_status(tmp_path, _ntfy_config())["consecutive_failures"] == 1

    def test_another_processes_push_outcome_is_visible_here(self, tmp_path: Path) -> None:
        """An agent's own `sova run` process records into the project's shared file, which the server reads."""
        import subprocess
        import sys

        from sova.ipc.notifications import PUSH_STATE_FILENAME, push_status

        (tmp_path / ".claude").mkdir()
        script = (
            "import sys; from pathlib import Path; from sova.ipc.notifications import record_push_result; "
            "[record_push_result(Path(sys.argv[1]), False) for _ in range(2)]"
        )
        repo_root = str(Path(__file__).resolve().parent.parent)
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [repo_root, os.environ.get("PYTHONPATH")]))}
        subprocess.run([sys.executable, "-c", script, str(tmp_path)], check=True, timeout=60, env=env)

        status = push_status(tmp_path, _ntfy_config())
        assert status["consecutive_failures"] == 2
        assert status["last_failure_at"] is not None
        state_file = tmp_path / ".claude" / "agent-control" / PUSH_STATE_FILENAME
        assert stat.S_IMODE(state_file.stat().st_mode) == 0o600

    def test_a_failed_credentialed_push_in_another_process_leaves_no_credentials_in_the_state_file(
        self, tmp_path: Path
    ) -> None:
        """Drive the real delivery path with a URL, topic and token, and a failing send, in a separate process."""
        import subprocess
        import sys

        from sova.ipc.notifications import PUSH_STATE_FILENAME

        (tmp_path / ".claude").mkdir()
        script = (
            "import asyncio, sys\n"
            "from pathlib import Path\n"
            "from unittest.mock import AsyncMock, patch\n"
            "from sova.config.models import NotificationConfig\n"
            "from sova.ipc import notifications as n\n"
            "cfg = NotificationConfig(ntfy_url='https://user:pw@ntfy.example.com', ntfy_topic='secret-topic',\n"
            "                         ntfy_token='tk_secret_value', desktop=False)\n"
            "async def main():\n"
            "    with patch.object(n, 'send_ntfy_notification', new=AsyncMock(return_value=n.SendOutcome.REJECTED)):\n"
            "        await n._deliver_ntfy(cfg, 'T', 'B', kind=n.NotificationKind.FAILED, click_url='',\n"
            "                              project_dir=Path(sys.argv[1]))\n"
            "asyncio.run(main())\n"
        )
        repo_root = str(Path(__file__).resolve().parent.parent)
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [repo_root, os.environ.get("PYTHONPATH")]))}
        subprocess.run([sys.executable, "-c", script, str(tmp_path)], check=True, timeout=60, env=env)

        content = (tmp_path / ".claude" / "agent-control" / PUSH_STATE_FILENAME).read_text(encoding="utf-8")
        assert json.loads(content)["consecutive_failures"] == 1
        for secret in ("ntfy.example.com", "pw", "secret-topic", "tk_secret_value"):
            assert secret not in content

    def test_a_newer_failure_from_another_process_beats_this_processs_older_success(self, tmp_path: Path) -> None:
        """The server records a success itself; agents then write newer failures to the file: the outage shows."""
        import subprocess
        import sys

        from sova.ipc.notifications import push_status, record_push_result

        (tmp_path / ".claude").mkdir()
        with patch("sova.ipc.notifications._record_in_file", side_effect=PermissionError("read-only")):
            record_push_result(tmp_path, True)  # kept in this process's memory only
        script = (
            "import sys; from pathlib import Path; from sova.ipc.notifications import record_push_result; "
            "[record_push_result(Path(sys.argv[1]), False) for _ in range(3)]"
        )
        repo_root = str(Path(__file__).resolve().parent.parent)
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [repo_root, os.environ.get("PYTHONPATH")]))}
        subprocess.run([sys.executable, "-c", script, str(tmp_path)], check=True, timeout=60, env=env)

        status = push_status(tmp_path, _ntfy_config())
        assert status["consecutive_failures"] == 3
        assert status["last_failure_at"] > status["last_success_at"]

    @pytest.mark.parametrize(
        "content",
        [
            b'{"consecutive_failures": Infinity}',
            b'{"consecutive_failures": 2, "last_failure_at": "2026-01-01T00:00:00"}',
        ],
        ids=["infinite-count", "naive-timestamp"],
    )
    def test_oddly_damaged_state_files_never_raise(self, tmp_path: Path, content: bytes) -> None:
        from sova.ipc.notifications import PUSH_STATE_FILENAME, push_status, record_push_result

        state_file = tmp_path / ".claude" / "agent-control" / PUSH_STATE_FILENAME
        state_file.parent.mkdir(parents=True)
        state_file.write_bytes(content)
        with patch("sova.ipc.notifications._record_in_file", side_effect=PermissionError("read-only")):
            record_push_result(tmp_path, True)  # an aware in-memory stamp to merge against the file's

        status = push_status(tmp_path, _ntfy_config())

        assert isinstance(status["consecutive_failures"], int)
        assert record_push_result(tmp_path, False) >= 1

    def test_a_held_state_file_lock_times_out_instead_of_blocking(self, tmp_path: Path) -> None:
        import fcntl

        from sova.ipc.notifications import PUSH_STATE_FILENAME, record_push_result

        state_file = tmp_path / ".claude" / "agent-control" / PUSH_STATE_FILENAME
        state_file.parent.mkdir(parents=True)
        with state_file.open("wb") as holder:
            fcntl.flock(holder.fileno(), fcntl.LOCK_EX)
            with patch.object(notifications_mod, "_STATE_LOCK_TIMEOUT_SECONDS", 0.1):
                # The lock stays held until the call returns, so returning at all shows it gave up rather than
                # blocked (no wall clock). The outcome falls back to this process's memory, so the caller still
                # gets a count.
                assert record_push_result(tmp_path, False) == 1

    async def test_a_state_write_that_outlasts_its_budget_does_not_hold_the_delivery(self, tmp_path: Path) -> None:
        import threading

        from sova.ipc.notifications import _deliver_ntfy

        release = threading.Event()
        written = threading.Event()

        def blocked_write(*_args: object) -> int:
            release.wait()  # the state file is held until the test releases it
            written.set()
            return 0

        config = _ntfy_config(desktop=True)
        try:
            with (
                patch("sova.ipc.notifications.send_ntfy_notification", new=AsyncMock(return_value=SendOutcome.SENT)),
                patch("sova.ipc.notifications.record_push_result", side_effect=blocked_write),
                patch.object(notifications_mod, "_STATE_FILE_BUDGET_SECONDS", 0.05),
            ):
                delivered = await _deliver_ntfy(
                    config, "T", "Body", kind=NotificationKind.FAILED, click_url="", project_dir=tmp_path
                )
                write_still_blocked = not written.is_set()
        finally:
            release.set()

        assert delivered is True
        assert write_still_blocked, "the delivery returned only once the state write had finished"

    def test_a_damaged_state_file_starts_the_record_over(self, tmp_path: Path) -> None:
        from sova.ipc.notifications import PUSH_STATE_FILENAME, push_status, record_push_result

        state_file = tmp_path / ".claude" / "agent-control" / PUSH_STATE_FILENAME
        state_file.parent.mkdir(parents=True)
        state_file.write_text("{not json", encoding="utf-8")

        assert push_status(tmp_path, _ntfy_config())["consecutive_failures"] == 0
        assert record_push_result(tmp_path, False) == 1

    def test_concurrent_writers_never_lose_a_count(self, tmp_path: Path) -> None:
        """Every agent process records into one file; two failing at once must both count (the flock)."""
        import subprocess
        import sys

        from sova.ipc.notifications import push_status

        (tmp_path / ".claude").mkdir()
        script = (
            "import sys; from pathlib import Path; from sova.ipc.notifications import record_push_result; "
            "[record_push_result(Path(sys.argv[1]), False) for _ in range(10)]"
        )
        repo_root = str(Path(__file__).resolve().parent.parent)
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [repo_root, os.environ.get("PYTHONPATH")]))}
        workers = [subprocess.Popen([sys.executable, "-c", script, str(tmp_path)], env=env) for _ in range(4)]
        for worker in workers:
            assert worker.wait(timeout=120) == 0

        assert push_status(tmp_path, _ntfy_config())["consecutive_failures"] == 40

    def test_a_state_file_that_is_not_utf8_starts_the_record_over(self, tmp_path: Path) -> None:
        """The writer decodes like the reader: a corrupt byte must not freeze the counters or skip the fallback."""
        from sova.ipc.notifications import PUSH_STATE_FILENAME, push_status, record_push_result

        state_file = tmp_path / ".claude" / "agent-control" / PUSH_STATE_FILENAME
        state_file.parent.mkdir(parents=True)
        state_file.write_bytes(b"\xff\xfe")

        assert push_status(tmp_path, _ntfy_config())["consecutive_failures"] == 0
        assert record_push_result(tmp_path, False) == 1
        assert push_status(tmp_path, _ntfy_config())["consecutive_failures"] == 1
        assert json.loads(state_file.read_text(encoding="utf-8"))["consecutive_failures"] == 1

    def test_an_unwritable_state_file_still_shows_this_processs_failures(
        self, push_states: dict, tmp_path: Path
    ) -> None:
        """The outcome kept in memory must reach health and the phone page, not the stale file contents."""
        from sova.ipc.notifications import PUSH_STATE_FILENAME, push_status, record_push_result

        state_file = tmp_path / ".claude" / "agent-control" / PUSH_STATE_FILENAME
        state_file.parent.mkdir(parents=True)
        assert record_push_result(tmp_path, True) == 0
        with patch("sova.ipc.notifications._record_in_file", side_effect=PermissionError("read-only")):
            assert record_push_result(tmp_path, False) == 1
            assert record_push_result(tmp_path, False) == 2

        status = push_status(tmp_path, _ntfy_config())
        assert status["consecutive_failures"] == 2
        assert status["last_failure_at"] is not None
        assert status["last_success_at"] is not None

    def test_worst_case_retry_sequence_fits_the_default_drain_wait(self) -> None:
        """A short-lived command drains before exiting; the whole task must fit, banner and state file included."""
        from sova.ipc.notifications import (
            _DESKTOP_FALLBACK_BUDGET_SECONDS,
            _DRAIN_TIMEOUT_SECONDS,
            _NTFY_ATTEMPT_TIMEOUT_SECONDS,
            _NTFY_ATTEMPTS,
            _NTFY_RETRY_DELAYS_SECONDS,
            _NTFY_WORST_CASE_SECONDS,
            _STATE_FILE_BUDGET_SECONDS,
            _STATE_LOCK_TIMEOUT_SECONDS,
        )

        assert _NTFY_WORST_CASE_SECONDS == _NTFY_ATTEMPTS * _NTFY_ATTEMPT_TIMEOUT_SECONDS + sum(
            _NTFY_RETRY_DELAYS_SECONDS
        )
        assert _STATE_LOCK_TIMEOUT_SECONDS < _STATE_FILE_BUDGET_SECONDS
        worst = _NTFY_WORST_CASE_SECONDS + _STATE_FILE_BUDGET_SECONDS + _DESKTOP_FALLBACK_BUDGET_SECONDS
        assert worst < _DRAIN_TIMEOUT_SECONDS


class TestTokenAbsentFromRenderedLogs:
    """Run the failure branch through the project's real logging config and inspect the rendered output.

    A mocked ``log.warning`` only proves the arguments are clean; a rendered traceback would hold the
    Authorization header in httpx/httpcore frame locals, so the failure is logged without one.
    """

    @pytest.fixture(autouse=True)
    def _restore_logging(self):
        yield
        from tests.conftest import configure_test_logging

        configure_test_logging()

    @pytest.mark.parametrize("json_output", [False, True])
    @pytest.mark.parametrize("failure", ["401", "connect_error"])
    async def test_token_never_appears_in_rendered_output(
        self, capsys: pytest.CaptureFixture[str], json_output: bool, failure: str
    ) -> None:
        import structlog

        from sova.utils.logging import setup_logging

        def handler(request: httpx.Request) -> httpx.Response:
            assert request.headers["Authorization"] == f"Bearer {TOKEN}"
            if failure == "connect_error":
                raise httpx.ConnectError("refused", request=request)
            return httpx.Response(401, request=request)

        real_client = httpx.AsyncClient

        def client_with_mock_transport(*args: object, **kwargs: object) -> httpx.AsyncClient:
            return real_client(*args, transport=httpx.MockTransport(handler), **kwargs)

        setup_logging(json_output=json_output, level="DEBUG")
        with (
            patch("sova.ipc.notifications.httpx.AsyncClient", side_effect=client_with_mock_transport),
            patch("sova.ipc.notifications.log", structlog.get_logger()),
        ):
            await send_ntfy_notification(_ntfy_config(ntfy_token=TOKEN), "SOVA", "Body")

        captured = capsys.readouterr()
        rendered = captured.out + captured.err
        assert "notify.ntfy_failed" in rendered
        assert "Traceback" not in rendered
        assert TOKEN not in rendered


class TestWebhookPayload:
    async def test_item_fields_are_additive(self, http_client: MagicMock) -> None:
        item = {"kind": "failed", "issue": "42", "pr_number": 5, "run_id": 3, "url": None}
        await send_webhook_notification("https://hooks.example.com", "", "SOVA", "Body", item=item)

        assert http_client.post.call_args.kwargs["json"] == {"title": "SOVA", "message": "Body", **item}

    async def test_notify_sends_null_url_without_link_base(self) -> None:
        config = NotificationConfig(webhook_url="https://hooks.example.com")
        with patch("sova.ipc.notifications.send_webhook_notification", new_callable=AsyncMock) as mock_webhook:
            notify(config, "SOVA", "Body", kind="bogus", issue=42)
            await _drain()

        assert mock_webhook.call_args.kwargs["item"] == {
            "kind": "info",
            "issue": "42",
            "pr_number": None,
            "run_id": None,
            "url": None,
        }


class TestNtfyConfig:
    def test_defaults(self) -> None:
        assert NotificationConfig().ntfy_events == ["needs_human", "failed"]

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("needs_human,failed", ["needs_human", "failed"]),
            (" failed , finished ", ["failed", "finished"]),
            ('["info"]', ["info"]),
            ("failed", ["failed"]),
        ],
    )
    def test_events_env_override_accepts_comma_text_or_json(
        self, monkeypatch: pytest.MonkeyPatch, raw: str, expected: list[str]
    ) -> None:
        monkeypatch.setenv("SOVA_NOTIFICATION_NTFY_EVENTS", raw)

        assert NotificationConfig().ntfy_events == expected

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            (["Failed", " needs_human", "", "  "], ["failed", "needs_human"]),
            (("FINISHED",), ["finished"]),
            ("Failed, NEEDS_HUMAN", ["failed", "needs_human"]),
            ('["Failed", " Info "]', ["failed", "info"]),
            ("[needs_human", ["needs_human"]),
            ("[needs_human, failed", ["needs_human", "failed"]),
            ('[1, "failed"]', ["1", "failed"]),
            ("[1]", ["1"]),
            ("[]", []),
            ("", []),
            (None, []),
            (7, ["7"]),
        ],
    )
    def test_events_are_normalized_and_never_raise(self, raw: object, expected: list[str]) -> None:
        assert NotificationConfig(ntfy_events=raw).ntfy_events == expected

    @pytest.mark.parametrize("raw", ["[needs_human", '[1, "failed"]', "[1]"])
    def test_malformed_env_events_do_not_break_load(self, monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
        monkeypatch.setenv("SOVA_NOTIFICATION_NTFY_EVENTS", raw)

        assert isinstance(NotificationConfig().ntfy_events, list)

    async def test_padded_mixed_case_events_still_fire(self) -> None:
        config = _ntfy_config(ntfy_events=["Failed", " needs_human"])
        with patch(
            "sova.ipc.notifications.send_ntfy_notification", new_callable=AsyncMock, return_value=SendOutcome.SENT
        ) as mock_ntfy:
            notify(config, "SOVA", "Body", kind=NotificationKind.FAILED)
            await _drain()

        mock_ntfy.assert_awaited_once()

    def test_events_accepts_comma_text_as_init_value(self) -> None:
        assert NotificationConfig(ntfy_events="needs_human, failed").ntfy_events == ["needs_human", "failed"]

    def test_token_excluded_from_repr(self) -> None:
        assert TOKEN not in repr(NotificationConfig(ntfy_token=TOKEN))

    def test_token_is_keyring_resolved(self) -> None:
        assert "notification.ntfy_token" in keyring_store.RESOLVED_SECRET_KEYS

    async def test_token_write_goes_to_ntfy_scoped_keyring_entry(self, tmp_path: Path) -> None:
        from sova.config.db_loader import get_setting
        from sova.db.session import get_session
        from sova.settings.store import update_config

        with (
            patch.object(keyring_store, "is_keyring_available", return_value=True),
            patch.object(keyring_store, "set_secret", return_value=True) as mock_set,
        ):
            result = await update_config(tmp_path, key="notification.ntfy_token", value=TOKEN)

        assert result.get("status") == "ok"
        assert TOKEN not in result["value"]
        expected = keyring_store.scoped_secret_name("notification.ntfy_token", tmp_path, "ntfy")
        mock_set.assert_called_once_with(expected, TOKEN)
        async with await get_session(project_dir=tmp_path) as session:
            assert await get_setting(session, "notification.ntfy_token") == keyring_store.SENTINEL


class TestNtfyEventsSettingsWrite:
    """`sova config set notification.ntfy_events` (update_config) stores a JSON array whichever form it is given."""

    @pytest.mark.parametrize("value", ["needs_human,failed", "needs_human, failed", '["needs_human","failed"]'])
    async def test_list_forms_store_valid_json_and_round_trip(self, tmp_path: Path, value: str) -> None:
        import json

        from sova.config.db_loader import get_setting
        from sova.config.loader import load_config
        from sova.db.session import get_session
        from sova.settings.store import update_config

        result = await update_config(tmp_path, key="notification.ntfy_events", value=value)

        assert result.get("status") == "ok"
        async with await get_session(project_dir=tmp_path) as session:
            stored = await get_setting(session, "notification.ntfy_events")
        # Read back as the raw stored value: a comma string stored verbatim would not be a list.
        assert (json.loads(stored) if isinstance(stored, str) else stored) == ["needs_human", "failed"]
        assert load_config(tmp_path).notification.ntfy_events == ["needs_human", "failed"]

    async def test_emptying_the_list_disables_ntfy_events(self, tmp_path: Path) -> None:
        from sova.config.loader import load_config
        from sova.settings.store import update_config

        await update_config(tmp_path, key="notification.ntfy_events", value="failed")
        result = await update_config(tmp_path, key="notification.ntfy_events", value="")

        assert result.get("status") == "ok"
        assert load_config(tmp_path).notification.ntfy_events == []


class TestHandoffKind:
    @pytest.mark.parametrize(
        ("needs_human", "awaiting_approval", "expected"),
        [
            (True, False, "needs_human"),
            (False, False, "info"),
            # The engine announces an approval pause on every channel (#1663): the step sends nothing of its own.
            (False, True, None),
            (True, True, None),
        ],
    )
    async def test_kind(self, tmp_path: Path, needs_human: bool, awaiting_approval: bool, expected: str | None) -> None:
        from sova.core.steps._handoff_helpers import HandoffSpec, write_step_handoff

        ctx = MagicMock(
            task_run_id=None,
            project_dir=tmp_path,
            notification_item={},
            addressed_external_findings=[],
            addressed_review_findings=[],
            pr_number=None,
            branch_name="b",
            issue_number="1",
            cost_usd=0,
        )
        with (
            patch("sova.core.steps._handoff_helpers.write_handoff_file"),
            patch("sova.core.steps._handoff_helpers.notify") as mock_notify,
        ):
            await write_step_handoff(
                ctx,
                HandoffSpec(
                    role="r",
                    phase="p",
                    summary="s",
                    next_action="n",
                    actions=(),
                    notification_message="m",
                    notification_subtitle="t",
                    result_summary="rs",
                    needs_human=needs_human,
                    awaiting_approval=awaiting_approval,
                ),
            )

        if expected is None:
            mock_notify.assert_not_called()
        else:
            assert mock_notify.call_args.kwargs["kind"] == expected


_NOTIFICATIONS_MODULE = "sova.ipc.notifications"


def _notify_aliases(tree: ast.AST) -> tuple[set[str], set[str]]:
    """Names bound to ``notify`` and to the notifications module by this file's import statements."""
    function_names: set[str] = set()
    module_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.module == _NOTIFICATIONS_MODULE:
                # ``import *`` binds ``notify`` under its own name, so it is treated like a plain import of it.
                function_names.update(a.asname or "notify" for a in node.names if a.name in ("notify", "*"))
            elif node.module == "sova.ipc":
                module_names.update(a.asname or a.name for a in node.names if a.name == "notifications")
        elif isinstance(node, ast.Import):
            # ``import a.b.c`` without an alias binds the full dotted path as the call receiver.
            module_names.update(a.asname or a.name for a in node.names if a.name == _NOTIFICATIONS_MODULE)
    return function_names, module_names


def _dotted_name(node: ast.expr) -> str | None:
    """``a.b.c`` for a Name or an attribute chain of Names, otherwise None."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted_name(node.value)
        return f"{base}.{node.attr}" if base else None
    return None


def _notify_calls_missing_kind_in(source: str, label: str) -> list[str]:
    """Calls to sova.ipc.notifications.notify in *source* (aliases resolved) with no explicit ``kind=``.

    Only files that import ``notify`` are inspected, so an unrelated ``condition.notify()`` is ignored. ``kind``
    must be a named keyword: one hidden inside ``**kwargs`` cannot be checked, so it does not count.
    """
    tree = ast.parse(source)
    function_names, module_names = _notify_aliases(tree)
    missing: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        is_notify = (isinstance(func, ast.Name) and func.id in function_names) or (
            isinstance(func, ast.Attribute) and func.attr == "notify" and _dotted_name(func.value) in module_names
        )
        if is_notify and not any(kw.arg == "kind" for kw in node.keywords):
            missing.append(f"{label}:{node.lineno}")
    return missing


def _notify_calls_missing_kind() -> list[str]:
    missing: list[str] = []
    for path in sorted(SOVA_ROOT.rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        missing.extend(_notify_calls_missing_kind_in(source, str(path.relative_to(SOVA_ROOT.parent))))
    return missing


def test_every_notify_call_passes_kind() -> None:
    """A new notify() call that omits kind would default to info and never reach ntfy: fail it here."""
    assert _notify_calls_missing_kind() == []


class TestNotifyKindGuardChecker:
    """The guard must catch aliases and kwargs-hidden kinds, and ignore unrelated ``.notify()`` calls."""

    @pytest.mark.parametrize(
        "source",
        [
            "from sova.ipc.notifications import notify\nnotify(c, 't', 'm')\n",
            "from sova.ipc.notifications import notify as send\nsend(c, 't', 'm')\n",
            "from sova.ipc import notifications\nnotifications.notify(c, 't', 'm')\n",
            "from sova.ipc import notifications as n\nn.notify(c, 't', 'm')\n",
            "import sova.ipc.notifications as n\nn.notify(c, 't', 'm')\n",
            "from sova.ipc.notifications import notify\nnotify(c, 't', 'm', **extra)\n",
            "import sova.ipc.notifications\nsova.ipc.notifications.notify(c, 't', 'm')\n",
            "from sova.ipc.notifications import *\nnotify(c, 't', 'm')\n",
            "def f():\n    from sova.ipc.notifications import notify\n    notify(c, 't', 'm')\n",
        ],
    )
    def test_flags_call_without_explicit_kind(self, source: str) -> None:
        assert _notify_calls_missing_kind_in(source, "x.py") != []

    @pytest.mark.parametrize(
        "source",
        [
            "from sova.ipc.notifications import notify\nnotify(c, 't', 'm', kind=K.FAILED)\n",
            "from sova.ipc.notifications import notify as send\nsend(c, 't', 'm', kind=K.INFO, **item)\n",
            "import asyncio\ncondition.notify()\ncondition.notify(2)\n",
            "def notify(*a):\n    pass\nnotify(1)\n",
        ],
    )
    def test_accepts_explicit_kind_and_unrelated_notify(self, source: str) -> None:
        assert _notify_calls_missing_kind_in(source, "x.py") == []


class TestExecutionContextNotificationItem:
    def test_notification_item_identifies_the_run(self, tmp_path: Path) -> None:
        from sova.config.models import ProjectConfig
        from sova.core.context import ExecutionContext

        ctx = ExecutionContext(
            project_dir=tmp_path,
            config=ProjectConfig(),
            adapter=AsyncMock(),
            issue_number="42",
            pr_number=7,
            task_run_id=3,
        )

        assert ctx.notification_item == {"issue": "42", "pr_number": 7, "run_id": 3, "project_dir": tmp_path}

    def test_notification_item_empty_issue_becomes_none(self, tmp_path: Path) -> None:
        from sova.config.models import ProjectConfig
        from sova.core.context import ExecutionContext

        ctx = ExecutionContext(project_dir=tmp_path, config=ProjectConfig(), adapter=AsyncMock())

        assert ctx.notification_item == {"issue": None, "pr_number": None, "run_id": None, "project_dir": tmp_path}


class TestBudgetExhaustedNotification:
    def _agent(self, tmp_path: Path, **overrides: object):
        from sova.runs.pool import AgentState

        values: dict[str, object] = {
            "run_id": 11,
            "issue": "42",
            "role": "developer",
            "process": MagicMock(),
            "project_dir": tmp_path,
            "pr_number": 9,
        }
        values.update(overrides)
        return AgentState(**values)

    def test_notify_budget_exhausted_sends_needs_human_with_item(self, tmp_path: Path) -> None:
        from sova.runs.handoff import _notify_budget_exhausted

        with (
            patch("sova.runs.handoff.load_config", return_value=MagicMock(notification=_ntfy_config())),
            patch("sova.ipc.notifications.notify") as mock_notify,
        ):
            _notify_budget_exhausted(self._agent(tmp_path), "42", "budget spent", headline="review budget exhausted")

        kwargs = mock_notify.call_args.kwargs
        assert kwargs["kind"] == NotificationKind.NEEDS_HUMAN
        assert kwargs["subtitle"] == "Review budget exhausted #42"
        assert kwargs["group"] == "sova-42"
        assert (kwargs["issue"], kwargs["pr_number"], kwargs["run_id"]) == ("42", 9, 11)
        assert kwargs["project_dir"] == tmp_path

    def test_notify_budget_exhausted_without_issue_uses_generic_group(self, tmp_path: Path) -> None:
        from sova.runs.handoff import _notify_budget_exhausted

        with (
            patch("sova.runs.handoff.load_config", return_value=MagicMock(notification=_ntfy_config())),
            patch("sova.ipc.notifications.notify") as mock_notify,
        ):
            _notify_budget_exhausted(self._agent(tmp_path, issue=""), "", "budget spent", headline="budget unknown")

        kwargs = mock_notify.call_args.kwargs
        assert kwargs["issue"] is None
        assert kwargs["group"] == "sova"
        assert kwargs["subtitle"] == "Budget unknown Agent"

    def test_notify_budget_exhausted_swallows_config_load_failure(self, tmp_path: Path) -> None:
        from sova.runs.handoff import _notify_budget_exhausted

        with (
            patch("sova.runs.handoff.load_config", side_effect=RuntimeError("db locked")),
            patch("sova.ipc.notifications.notify") as mock_notify,
        ):
            _notify_budget_exhausted(self._agent(tmp_path), "42", "budget spent", headline="budget exhausted")

        mock_notify.assert_not_called()


# _wait_and_finalize() opens a per-project engine for tmp_path; reset_db_rows disposes it at teardown, or its unclosed
# connection warns on whichever test runs when it is collected (conftest.py, _dispose_other_engines()).
@pytest.mark.usefixtures("reset_db_rows")
class TestFinalizeNotificationKind:
    async def _finalize(
        self,
        tmp_path: Path,
        exit_code: int,
        *,
        notify_side_effect: object = None,
        db_status: str | None = None,
        status_changed: bool = True,
        failure_reason: str = "",
        engine_announced: bool | Exception = False,
        engine_finished: bool = False,
        engine_paused: bool = True,
        role: str = "developer",
    ) -> MagicMock:
        from sova.runs import finalize as agent_finalize
        from sova.runs.pool import AgentState, ProjectAgents

        agent = AgentState(run_id=5, issue="77", role=role, process=MagicMock(), project_dir=tmp_path)
        pa = ProjectAgents(project_dir=tmp_path)
        pa.agents[5] = agent
        marker_lookup = (
            AsyncMock(side_effect=engine_announced)
            if isinstance(engine_announced, Exception)
            else AsyncMock(return_value=engine_announced)
        )

        with (
            patch.object(agent_finalize, "_wait_with_terminal_check", new=AsyncMock(return_value=exit_code)),
            patch.object(agent_finalize, "_finalize_task_run", new=AsyncMock(return_value=status_changed)),
            patch.object(
                agent_finalize,
                "_validate_command_outcome",
                new=AsyncMock(return_value=OutcomeValidation(failure_reason, network_blocked=False)),
            ),
            patch.object(agent_finalize, "_validate_pipeline_outcome", new=AsyncMock(return_value="")),
            patch.object(agent_finalize, "_downgrade_to_failed", new=AsyncMock()),
            patch("sova.runs.resource._finalize_resource_monitoring", new=AsyncMock()),
            patch.object(agent_finalize, "_get_task_run_status", new=AsyncMock(return_value=db_status)),
            patch.object(agent_finalize, "_engine_announced_failure", new=marker_lookup),
            patch.object(agent_finalize, "_engine_announced_finish", new=AsyncMock(return_value=engine_finished)),
            patch.object(agent_finalize, "_engine_announced_pause", new=AsyncMock(return_value=engine_paused)),
            patch.object(agent_finalize, "_announce_agent_finished", new=AsyncMock()),
            patch("sova.runs.approval._finalize_lifecycle_phase", new=AsyncMock()),
            patch(
                "sova.runs.finalize.load_config",
                return_value=MagicMock(notification=_ntfy_config()),
            ),
            patch(
                "sova.dashboard.services.work_refresh_service.load_config",
                return_value=MagicMock(notification=_ntfy_config()),
            ),
            patch("sova.ipc.notifications.notify", side_effect=notify_side_effect) as mock_notify,
            patch("sova.runs.handoff._process_auto_handoff", new=AsyncMock()),
        ):
            await asyncio.wait_for(agent_finalize._wait_and_finalize(pa, agent), timeout=10)
        return mock_notify

    async def test_wait_and_finalize_failed_exit_sends_failed_kind(self, tmp_path: Path) -> None:
        mock_notify = await self._finalize(tmp_path, 1)

        mock_notify.assert_called_once()
        kwargs = mock_notify.call_args.kwargs
        assert kwargs["kind"] == NotificationKind.FAILED
        assert kwargs["subtitle"] == "Developer failed #77"
        assert (kwargs["issue"], kwargs["pr_number"], kwargs["run_id"]) == ("77", None, 5)
        assert kwargs["project_dir"] == tmp_path
        assert "Exit code 1" in _notify_message(mock_notify.call_args)

    async def test_wait_and_finalize_clean_exit_sends_finished_kind(self, tmp_path: Path) -> None:
        mock_notify = await self._finalize(tmp_path, 0)

        kwargs = mock_notify.call_args.kwargs
        assert kwargs["kind"] == NotificationKind.FINISHED
        assert kwargs["subtitle"] == "Developer finished #77"
        assert (kwargs["issue"], kwargs["run_id"], kwargs["project_dir"]) == ("77", 5, tmp_path)

    @pytest.mark.parametrize("exit_code", [0, 1])
    async def test_paused_run_sends_info_not_failed_or_finished(self, tmp_path: Path, exit_code: int) -> None:
        mock_notify = await self._finalize(tmp_path, exit_code, db_status="paused", status_changed=False)

        assert mock_notify.call_args.kwargs["kind"] == NotificationKind.INFO

    @pytest.mark.parametrize("role", ["researcher", "developer", "command:address-pr"])
    async def test_run_awaiting_approval_sends_nothing(self, tmp_path: Path, role: str) -> None:
        """The engine's approval pause announced awaiting_approval on every channel (#1663).

        It is the only first writer of that status; the other, a failed approval's rollback, only restores a run its
        claim took from awaiting_approval (a CAS on the claim's own ``done``), so that pause was announced too.
        """
        mock_notify = await self._finalize(tmp_path, 0, db_status="awaiting_approval", status_changed=False, role=role)

        mock_notify.assert_not_called()

    async def test_a_pause_the_engine_never_announced_is_announced_here_as_needs_human(self, tmp_path: Path) -> None:
        """A worker that died after writing awaiting_approval and before its notice left no marker (#1663)."""
        mock_notify = await self._finalize(
            tmp_path, 0, db_status="awaiting_approval", status_changed=False, engine_paused=False
        )

        mock_notify.assert_called_once()
        kwargs = mock_notify.call_args.kwargs
        assert kwargs["kind"] == NotificationKind.NEEDS_HUMAN
        assert kwargs["subtitle"] == "Developer paused #77"
        assert "Awaiting approval" in mock_notify.call_args.args[2]

    async def test_a_paused_run_whose_process_exits_abnormally_is_logged(self, tmp_path: Path) -> None:
        """The pause was announced, so no second notice, but the abnormal exit must not vanish everywhere."""
        from sova.runs import finalize as agent_finalize

        with patch.object(agent_finalize, "log") as log:
            mock_notify = await self._finalize(tmp_path, 3, db_status="awaiting_approval", status_changed=False)

        mock_notify.assert_not_called()
        log.warning.assert_any_call(
            "agent.abnormal_exit_after_announced_outcome", run_id=5, exit_code=3, status="awaiting_approval"
        )

    async def test_a_paused_run_exiting_cleanly_logs_no_abnormal_exit(self, tmp_path: Path) -> None:
        from sova.runs import finalize as agent_finalize

        with patch.object(agent_finalize, "log") as log:
            await self._finalize(tmp_path, 0, db_status="awaiting_approval", status_changed=False)

        assert all(c.args[0] != "agent.abnormal_exit_after_announced_outcome" for c in log.warning.call_args_list)

    async def test_a_researcher_approved_before_its_process_exited_sends_nothing(self, tmp_path: Path) -> None:
        """Approval claims the paused run straight to done (no engine finish) and leaves APPROVAL_CLAIMED_KEY.

        The pause notice was the announcement and the approval the person's own act: an exit summary after it would
        ring the desktop again (#1663). ``_engine_announced_finish`` reads that marker
        (``test_an_approval_claim_counts_as_an_announced_finish``).
        """
        mock_notify = await self._finalize(
            tmp_path, 0, db_status="done", status_changed=False, engine_finished=True, role="researcher"
        )

        mock_notify.assert_not_called()

    @pytest.mark.parametrize("exit_code", [0, 1])
    async def test_failed_run_with_engine_failure_notice_on_record_sends_nothing(
        self, tmp_path: Path, exit_code: int
    ) -> None:
        """The engine's FAILED notice went to every channel: a second one only rings the desktop again."""
        mock_notify = await self._finalize(
            tmp_path, exit_code, db_status="failed", status_changed=False, engine_announced=True
        )

        mock_notify.assert_not_called()

    @pytest.mark.parametrize("exit_code", [0, 1])
    async def test_failed_run_without_engine_failure_notice_is_failed(self, tmp_path: Path, exit_code: int) -> None:
        """A run marked failed by a path other than the engine's step failure (setup error, top-level handler)."""
        mock_notify = await self._finalize(
            tmp_path, exit_code, db_status="failed", status_changed=False, engine_announced=False
        )

        assert mock_notify.call_args.kwargs["kind"] == NotificationKind.FAILED

    @pytest.mark.parametrize("exit_code", [1, 143])
    async def test_user_stopped_run_sends_info(self, tmp_path: Path, exit_code: int) -> None:
        mock_notify = await self._finalize(tmp_path, exit_code, db_status="stopped", status_changed=True)

        assert mock_notify.call_args.kwargs["kind"] == NotificationKind.INFO

    async def test_interrupted_run_is_failed(self, tmp_path: Path) -> None:
        mock_notify = await self._finalize(tmp_path, 137, db_status="interrupted", status_changed=True)

        assert mock_notify.call_args.kwargs["kind"] == NotificationKind.FAILED

    async def test_done_written_by_this_finalize_is_finished(self, tmp_path: Path) -> None:
        """A command run with no engine: nothing else announced it, so the exit summary is the FINISHED push."""
        mock_notify = await self._finalize(tmp_path, 0, db_status="done", status_changed=True)

        assert mock_notify.call_args.kwargs["kind"] == NotificationKind.FINISHED

    @pytest.mark.parametrize("role", ["developer", "researcher", "planner", "command:address-pr"])
    async def test_done_already_announced_by_the_engine_sends_nothing(self, tmp_path: Path, role: str) -> None:
        """The engine's _finalize sent FINISHED on every channel already: a second one rings the desktop twice.

        Keyed on the engine's own marker, never the role: any role run through the engine carries it.
        """
        mock_notify = await self._finalize(
            tmp_path, 0, db_status="done", status_changed=False, engine_finished=True, role=role
        )

        mock_notify.assert_not_called()

    @pytest.mark.parametrize("role", ["developer", "command:address-pr"])
    async def test_done_without_the_engine_finish_marker_is_info(self, tmp_path: Path, role: str) -> None:
        """A done the engine did not announce (a command run, an engine that stopped using it) still goes out."""
        mock_notify = await self._finalize(tmp_path, 0, db_status="done", status_changed=False, role=role)

        assert mock_notify.call_args.kwargs["kind"] == NotificationKind.INFO

    async def test_marker_lookup_error_is_swallowed_with_the_notification(self, tmp_path: Path) -> None:
        """The marker read only picks a kind: whatever it raises is best-effort and must not abort the finalize."""
        mock_notify = await self._finalize(
            tmp_path, 1, db_status="failed", status_changed=False, engine_announced=RuntimeError("session down")
        )

        mock_notify.assert_not_called()

    async def test_crash_the_engine_could_not_report_stays_failed(self, tmp_path: Path) -> None:
        mock_notify = await self._finalize(tmp_path, 137, db_status="failed", status_changed=True)

        assert mock_notify.call_args.kwargs["kind"] == NotificationKind.FAILED

    @pytest.mark.parametrize("engine_announced", [False, True])
    async def test_a_validation_failure_the_engine_never_saw_is_always_announced(
        self, tmp_path: Path, engine_announced: bool
    ) -> None:
        """A non-empty failure_reason downgrades the outcome, so no engine notice on record suppresses it.

        Validation runs only on exit 0 (a run the engine finished, not failed), so an engine FAILED notice and a
        validation reason never describe the same outcome: the reason is news, and goes out as FAILED.
        """
        mock_notify = await self._finalize(
            tmp_path,
            0,
            db_status="failed",
            status_changed=False,
            failure_reason="no review posted",
            engine_announced=engine_announced,
        )

        mock_notify.assert_called_once()
        assert mock_notify.call_args.kwargs["kind"] == NotificationKind.FAILED

    async def test_wait_and_finalize_swallows_notify_failure(self, tmp_path: Path) -> None:
        mock_notify = await self._finalize(tmp_path, 1, notify_side_effect=RuntimeError("notifier down"))

        mock_notify.assert_called_once()


class _OutcomeStep:
    """Minimal step whose execute() result is fixed; built lazily so BaseStep imports stay local."""

    @staticmethod
    def make(name: str, result_kwargs: dict[str, object]):
        from sova.core.steps.base import BaseStep, GateCheckResult, StepResult

        class Step(BaseStep):
            async def execute(self, ctx):  # type: ignore[no-untyped-def]
                return StepResult(**result_kwargs)

            async def validate_output(self, ctx):  # type: ignore[no-untyped-def]
                return GateCheckResult(passed=True)

        Step.name = name
        return Step()


class TestWorkflowEngineKinds:
    """The engine's notify() call sites carry the kind that matches what happened to the run."""

    @pytest.fixture
    async def engine_parts(self, tmp_path: Path, reset_db_rows):
        from sova.config.loader import load_config
        from sova.core.context import ExecutionContext
        from sova.utils.shell import run

        await run("git", "init", cwd=tmp_path)
        (tmp_path / "sova.toml").write_text("github_repo = 'test/repo'\n", encoding="utf-8")
        ctx = ExecutionContext(
            project_dir=tmp_path,
            config=load_config(tmp_path),
            adapter=MagicMock(repo="test/repo"),
            issue_number="42",
            role="developer",
            pr_number=7,
        )
        return ctx, tmp_path

    async def _run(self, ctx, steps):
        from sova.core.workflow import WorkflowEngine

        with patch("sova.core.workflow.notify") as mock_notify:
            result = await WorkflowEngine(steps=steps, ctx=ctx).run()
        return result, mock_notify

    async def test_failed_step_sends_one_failed_notice_and_no_finished(self, engine_parts) -> None:
        ctx, tmp_path = engine_parts
        step = _OutcomeStep.make("boom", {"success": False, "error": "it broke"})

        with patch("asyncio.sleep", new_callable=AsyncMock):
            result, mock_notify = await self._run(ctx, [step])

        assert result.success is False
        assert mock_notify.call_count == 1
        kwargs = mock_notify.call_args.kwargs
        assert kwargs["kind"] is NotificationKind.FAILED
        assert (kwargs["issue"], kwargs["pr_number"]) == ("42", 7)
        assert kwargs["run_id"] == result.task_run_id
        assert kwargs["project_dir"] == tmp_path

    async def test_gate_failure_is_reported_as_failed(self, engine_parts) -> None:
        from sova.core.steps.base import BaseStep, GateCheckResult, StepResult

        ctx, _ = engine_parts

        class GatedStep(BaseStep):
            name = "gated"

            async def execute(self, ctx):  # type: ignore[no-untyped-def]
                return StepResult(success=True, summary="ok")

            async def validate_output(self, ctx):  # type: ignore[no-untyped-def]
                return GateCheckResult(passed=False, reason="nothing changed")

        with patch("asyncio.sleep", new_callable=AsyncMock):
            result, mock_notify = await self._run(ctx, [GatedStep()])

        assert result.success is False
        assert [c.kwargs["kind"] for c in mock_notify.call_args_list] == [NotificationKind.FAILED]

    async def test_approval_pause_sends_only_needs_human(self, engine_parts) -> None:
        ctx, _ = engine_parts
        step = _OutcomeStep.make("approve", {"success": True, "summary": "wait", "awaiting_approval": True})

        result, mock_notify = await self._run(ctx, [step])

        assert result.success is False
        assert [c.kwargs["kind"] for c in mock_notify.call_args_list] == [NotificationKind.NEEDS_HUMAN]
        assert mock_notify.call_args.kwargs["run_id"] == result.task_run_id

    async def test_a_step_handoff_approval_pause_is_announced_once_with_the_steps_reason(self, engine_parts) -> None:
        """SpecStep's handoff notice and the engine's pause notice both went to the desktop (#1663): one remains."""
        from sova.core.steps._handoff_helpers import HandoffSpec, write_step_handoff
        from sova.core.steps.base import BaseStep, GateCheckResult

        ctx, _ = engine_parts

        class SpecLikeStep(BaseStep):
            name = "spec"

            async def execute(self, ctx):  # type: ignore[no-untyped-def]
                return await write_step_handoff(
                    ctx,
                    HandoffSpec(
                        role="researcher",
                        phase="spec",
                        summary="Spec written",
                        next_action="approve-spec",
                        actions=(),
                        notification_message="Spec for #42 ready for review (2 open questions)",
                        notification_subtitle="Researcher finished #42",
                        result_summary="Spec awaiting approval (2 open questions)",
                        awaiting_approval=True,
                    ),
                )

            async def validate_output(self, ctx):  # type: ignore[no-untyped-def]
                return GateCheckResult(passed=True)

        with (
            patch("sova.core.workflow.notify") as mock_notify,
            patch("sova.core.steps._handoff_helpers.notify", mock_notify),
        ):
            from sova.core.workflow import WorkflowEngine

            await WorkflowEngine(steps=[SpecLikeStep()], ctx=ctx).run()

        assert mock_notify.call_count == 1
        assert mock_notify.call_args.kwargs["kind"] is NotificationKind.NEEDS_HUMAN
        # The step's own notice, richer than its result summary, is the one the pause carries.
        assert "Spec for #42 ready for review (2 open questions)" in _notify_message(mock_notify.call_args)

    @pytest.mark.parametrize("exit_code", [0, 1])
    async def test_real_spec_pause_rings_each_channel_once_through_the_exit_summary(
        self, engine_parts, exit_code: int
    ) -> None:
        """SpecStep, the engine and the dashboard's exit summary together: one desktop notice, one ntfy push (#1663).

        The real SpecStep (only its model call mocked) pauses the researcher through WorkflowEngine, then the
        dashboard finalizes the exited process. Counted at the channel senders below notify(), so a notify() a
        future change adds to any of the three shows up here.
        """
        from decimal import Decimal

        from sova.adapters.base import Task, TaskState
        from sova.core.steps.spec import SpecStep
        from sova.core.workflow import WorkflowEngine
        from sova.llm.models import LLMResult
        from sova.runs import finalize as agent_finalize
        from sova.runs.pool import AgentState, ProjectAgents

        ctx, tmp_path = engine_parts
        cfg = _ntfy_config(desktop=True, ntfy_events=["needs_human", "failed", "finished", "info"])
        ctx.config.notification = cfg
        ctx.role = "researcher"
        ctx.pr_number = None
        ctx.task = Task(id="42", title="Add widget", body="Add a widget.", state=TaskState.TRIAGED)
        spec_text = (
            "# Spec: Add widget\n\n**Status**: draft\n**Complexity**: moderate\n\n"
            "## Solution\n\nAdd the widget.\n\n## Open Questions\n\n1. Which color?\n"
        )
        llm_result = LLMResult(
            text=spec_text, model="test-model", cost_usd=Decimal("0.05"), input_tokens=10, output_tokens=20
        )

        with (
            patch("sova.ipc.notifications.send_desktop_notification", new_callable=AsyncMock) as desktop,
            patch(
                "sova.ipc.notifications.send_ntfy_notification", new_callable=AsyncMock, return_value=SendOutcome.SENT
            ) as ntfy,
        ):
            with patch("sova.core.steps.spec.invoke", new_callable=AsyncMock, return_value=llm_result):
                result = await WorkflowEngine(steps=[SpecStep()], ctx=ctx).run()
            assert result.final_status == "awaiting_approval"

            agent = AgentState(
                run_id=result.task_run_id, issue="42", role="researcher", process=MagicMock(), project_dir=tmp_path
            )
            pa = ProjectAgents(project_dir=tmp_path)
            pa.agents[result.task_run_id] = agent
            with (
                patch.object(agent_finalize, "_wait_with_terminal_check", new=AsyncMock(return_value=exit_code)),
                # The run is already terminal (awaiting_approval), so finalize changes nothing.
                patch.object(agent_finalize, "_finalize_task_run", new=AsyncMock(return_value=False)),
                patch.object(agent_finalize, "_validate_pipeline_outcome", new=AsyncMock(return_value="")),
                patch("sova.runs.resource._finalize_resource_monitoring", new=AsyncMock()),
                patch.object(agent_finalize, "_announce_agent_finished", new=AsyncMock()),
                patch("sova.runs.approval._finalize_lifecycle_phase", new=AsyncMock()),
                patch("sova.runs.finalize.load_config", return_value=MagicMock(notification=cfg)),
                patch(
                    "sova.dashboard.services.work_refresh_service.load_config",
                    return_value=MagicMock(notification=cfg),
                ),
                patch("sova.runs.handoff._process_auto_handoff", new=AsyncMock()),
            ):
                await asyncio.wait_for(agent_finalize._wait_and_finalize(pa, agent), timeout=10)
            await _drain()

        assert desktop.await_count == 1
        assert ntfy.await_count == 1  # needs_human is opted in, so exactly one push
        assert "Spec for #42 ready for review (open questions)" in desktop.await_args.args[1]

    async def test_a_real_finish_rings_each_channel_once_through_the_exit_summary(self, engine_parts) -> None:
        """The engine's FINISHED notice and the dashboard's exit summary together: one desktop notice (#1663).

        Mirrors the spec-pause test for a successful run: the engine writes its finish marker for real and the exit
        summary reads it for real, counted at the channel senders below notify().
        """
        from sova.runs import finalize as agent_finalize
        from sova.runs.pool import AgentState, ProjectAgents

        ctx, tmp_path = engine_parts
        cfg = _ntfy_config(desktop=True, ntfy_events=["needs_human", "failed", "finished", "info"])
        ctx.config.notification = cfg
        step = _OutcomeStep.make("fine", {"success": True, "summary": "done"})

        from sova.core.workflow import WorkflowEngine

        with (
            patch("sova.ipc.notifications.send_desktop_notification", new_callable=AsyncMock) as desktop,
            patch(
                "sova.ipc.notifications.send_ntfy_notification", new_callable=AsyncMock, return_value=SendOutcome.SENT
            ) as ntfy,
        ):
            result = await WorkflowEngine(steps=[step], ctx=ctx).run()
            assert result.final_status == "done"

            agent = AgentState(
                run_id=result.task_run_id, issue="42", role="developer", process=MagicMock(), project_dir=tmp_path
            )
            pa = ProjectAgents(project_dir=tmp_path)
            pa.agents[result.task_run_id] = agent
            with (
                patch.object(agent_finalize, "_wait_with_terminal_check", new=AsyncMock(return_value=0)),
                # The engine already recorded done, so finalize changes nothing.
                patch.object(agent_finalize, "_finalize_task_run", new=AsyncMock(return_value=False)),
                patch.object(
                    agent_finalize,
                    "_validate_command_outcome",
                    new=AsyncMock(return_value=OutcomeValidation("", network_blocked=False)),
                ),
                patch.object(agent_finalize, "_validate_pipeline_outcome", new=AsyncMock(return_value="")),
                patch("sova.runs.resource._finalize_resource_monitoring", new=AsyncMock()),
                patch.object(agent_finalize, "_announce_agent_finished", new=AsyncMock()),
                patch("sova.runs.approval._finalize_lifecycle_phase", new=AsyncMock()),
                patch("sova.runs.finalize.load_config", return_value=MagicMock(notification=cfg)),
                patch(
                    "sova.dashboard.services.work_refresh_service.load_config",
                    return_value=MagicMock(notification=cfg),
                ),
                patch("sova.runs.handoff._process_auto_handoff", new=AsyncMock()),
            ):
                await asyncio.wait_for(agent_finalize._wait_and_finalize(pa, agent), timeout=10)
            await _drain()

        assert desktop.await_count == 1
        assert ntfy.await_count == 1  # finished is opted in, so exactly one push

    async def test_finalize_runs_only_on_success_and_sends_finished(self, engine_parts) -> None:
        ctx, _ = engine_parts
        step = _OutcomeStep.make("fine", {"success": True, "summary": "done"})

        result, mock_notify = await self._run(ctx, [step])

        assert result.success is True
        assert [c.kwargs["kind"] for c in mock_notify.call_args_list] == [NotificationKind.FINISHED]
        assert mock_notify.call_args.kwargs["issue"] == "42"

    async def test_finalize_is_not_reached_after_a_failure(self, engine_parts) -> None:
        """_finalize() marks the run successful itself, so it must never follow a failed or paused step."""
        from sova.core.workflow import WorkflowEngine

        ctx, _ = engine_parts
        steps = [
            _OutcomeStep.make("boom", {"success": False, "error": "x"}),
            _OutcomeStep.make("never", {"success": True}),
        ]
        with (
            patch("sova.core.workflow.notify"),
            patch.object(WorkflowEngine, "_finalize", new_callable=AsyncMock) as mock_finalize,
            patch("asyncio.sleep", new_callable=AsyncMock),
        ):
            await WorkflowEngine(steps=steps, ctx=ctx).run()

        mock_finalize.assert_not_awaited()

    async def test_step_failure_leaves_the_announced_marker_the_dashboard_reads(self, engine_parts) -> None:
        from sova.runs.db import _engine_announced_failure

        ctx, tmp_path = engine_parts
        step = _OutcomeStep.make("boom", {"success": False, "error": "it broke"})

        with patch("asyncio.sleep", new_callable=AsyncMock):
            result, _ = await self._run(ctx, [step])

        assert await _engine_announced_failure(result.task_run_id, tmp_path) is True

    async def test_success_leaves_the_finish_marker_the_dashboard_reads(self, engine_parts) -> None:
        """The exit summary skips a done the engine announced by this marker, not by the run's role (#1663)."""
        from sova.runs.db import _engine_announced_finish

        ctx, tmp_path = engine_parts
        ctx.role = "planner"
        step = _OutcomeStep.make("fine", {"success": True, "summary": "done"})

        result, mock_notify = await self._run(ctx, [step])

        assert result.success is True
        assert [c.kwargs["kind"] for c in mock_notify.call_args_list] == [NotificationKind.FINISHED]
        assert await _engine_announced_finish(result.task_run_id, tmp_path) is True

    async def test_an_approval_claim_counts_as_an_announced_finish(self, engine_parts) -> None:
        """A researcher run a person approved straight to done carries APPROVAL_CLAIMED_KEY, not the engine's marker."""
        from sova.db.models import APPROVAL_CLAIMED_KEY, TaskRun
        from sova.db.session import get_session
        from sova.runs.db import _engine_announced_finish

        ctx, tmp_path = engine_parts
        step = _OutcomeStep.make("approve", {"success": True, "summary": "wait", "awaiting_approval": True})
        result, _ = await self._run(ctx, [step])
        assert await _engine_announced_finish(result.task_run_id, tmp_path) is False

        async with await get_session(project_dir=tmp_path) as session, session.begin():
            run = await session.get(TaskRun, result.task_run_id)
            run.status = "done"
            run.assessment_json = {**(run.assessment_json or {}), APPROVAL_CLAIMED_KEY: True}

        assert await _engine_announced_finish(result.task_run_id, tmp_path) is True

    async def test_the_finish_marker_is_written_only_after_the_finished_notice(self, engine_parts) -> None:
        """A crash between the done write and the notice must cost a duplicate, never a finish announced by nobody."""
        from sova.core.workflow import WorkflowEngine
        from sova.runs.db import _engine_announced_finish

        ctx, tmp_path = engine_parts
        step = _OutcomeStep.make("fine", {"success": True, "summary": "done"})
        order: list[str] = []
        record = WorkflowEngine._record_announced

        async def record_marker(engine: WorkflowEngine, *args: str) -> None:
            order.append("marker")
            await record(engine, *args)

        with (
            patch("sova.core.workflow.notify", side_effect=lambda *_a, **_k: order.append("notify")),
            patch.object(WorkflowEngine, "_record_announced", record_marker),
        ):
            result = await WorkflowEngine(steps=[step], ctx=ctx).run()

        assert order == ["notify", "marker"]
        assert await _engine_announced_finish(result.task_run_id, tmp_path) is True

    async def test_an_unwritable_finish_marker_is_logged_not_raised(self, engine_parts) -> None:
        """A failed marker write errs toward a duplicate notice and must never fail the finished run."""
        from sqlalchemy.exc import SQLAlchemyError

        from sova.core.workflow import WorkflowEngine
        from sova.db.models import FINISH_ANNOUNCED_KEY

        ctx, _ = engine_parts
        engine = WorkflowEngine(steps=[], ctx=ctx)
        engine._task_run_id = 1

        with (
            patch("sova.core.workflow.get_session", side_effect=SQLAlchemyError("db down")),
            patch("sova.core.workflow.log") as log,
        ):
            await engine._record_announced(FINISH_ANNOUNCED_KEY, "workflow.finish_notice_not_delivered")

        assert log.warning.call_args.args == ("workflow.announced_marker_write_failed",)

    async def test_a_send_that_did_not_finish_leaves_no_finish_marker(self, engine_parts) -> None:
        """A queued send cancelled at process exit must leave the dashboard to announce the finish."""
        from sova.core.workflow import WorkflowEngine
        from sova.db.models import FINISH_ANNOUNCED_KEY

        ctx, _ = engine_parts
        engine = WorkflowEngine(steps=[], ctx=ctx)
        engine._task_run_id = 1

        with (
            patch("sova.core.workflow.drain_notifications", new=AsyncMock(return_value=False)),
            patch("sova.core.workflow.get_session") as get_session,
            patch("sova.core.workflow.log") as log,
        ):
            await engine._record_announced(FINISH_ANNOUNCED_KEY, "workflow.finish_notice_not_delivered")

        get_session.assert_not_called()
        assert log.warning.call_args.args == ("workflow.finish_notice_not_delivered",)

    async def test_an_approval_pause_leaves_the_pause_marker_after_its_notice(self, engine_parts) -> None:
        """The exit summary announces an awaiting_approval run itself unless the engine's notice was sent (#1663)."""
        from sova.runs.db import _engine_announced_pause

        ctx, tmp_path = engine_parts
        step = _OutcomeStep.make("approve", {"success": True, "summary": "wait", "awaiting_approval": True})

        result, _ = await self._run(ctx, [step])

        assert result.final_status == "awaiting_approval"
        assert await _engine_announced_pause(result.task_run_id, tmp_path) is True

    async def test_a_pause_send_that_did_not_finish_leaves_no_pause_marker(self, engine_parts) -> None:
        from sova.runs.db import _engine_announced_pause

        ctx, tmp_path = engine_parts
        step = _OutcomeStep.make("approve", {"success": True, "summary": "wait", "awaiting_approval": True})

        with patch("sova.core.workflow.drain_notifications", new=AsyncMock(return_value=False)):
            result, _ = await self._run(ctx, [step])

        assert await _engine_announced_pause(result.task_run_id, tmp_path) is False

    @pytest.mark.parametrize("drained", [True, False])
    async def test_a_failed_step_drains_its_push_before_the_run_returns(self, engine_parts, drained: bool) -> None:
        """The failure is already marked announced, so its push must finish its retries before `sova run` exits."""
        from sova.core.workflow import WorkflowEngine

        ctx, _ = engine_parts
        step = _OutcomeStep.make("boom", {"success": False, "error": "it broke"})
        order: list[str] = []

        async def drain() -> bool:
            order.append("drain")
            return drained

        with (
            patch("asyncio.sleep", new_callable=AsyncMock),
            patch("sova.core.workflow.notify", side_effect=lambda *_a, **_k: order.append("notify")),
            patch("sova.core.workflow.drain_notifications", new=drain),
            patch("sova.core.workflow.log") as log,
        ):
            result = await WorkflowEngine(steps=[step], ctx=ctx).run()

        assert result.final_status == "failed"
        assert order[:2] == ["notify", "drain"]
        undrained = [c for c in log.warning.call_args_list if c.args[:1] == ("workflow.failure_notice_undrained",)]
        assert bool(undrained) is not drained

    async def test_an_unreadable_pause_marker_reads_as_not_announced(self, tmp_path: Path) -> None:
        from sqlalchemy.exc import SQLAlchemyError

        from sova.runs.db import _engine_announced_pause

        with patch("sova.runs.db.get_session", side_effect=SQLAlchemyError("db down")):
            assert await _engine_announced_pause(1, tmp_path) is False

    async def test_drain_waits_for_queued_sends_and_reports_a_timeout(self) -> None:
        from sova.ipc import notifications

        assert await notifications.drain_notifications() is True

        gate = asyncio.Event()
        task = asyncio.ensure_future(gate.wait())
        notifications._background_tasks.add(task)
        try:
            with patch.object(notifications, "_DRAIN_TIMEOUT_SECONDS", 0.01):
                assert await notifications.drain_notifications() is False
            assert not task.done(), "a timed-out drain must leave the queued send running"
            gate.set()
            assert await notifications.drain_notifications() is True
        finally:
            notifications._background_tasks.discard(task)
            task.cancel()

    async def test_an_unreadable_finish_marker_reads_as_not_announced(self, tmp_path: Path) -> None:
        """An unreadable DB costs a possible duplicate notice, never a silent finish."""
        from sqlalchemy.exc import SQLAlchemyError

        from sova.runs.db import _engine_announced_finish

        with patch("sova.runs.db.get_session", side_effect=SQLAlchemyError("db down")):
            assert await _engine_announced_finish(1, tmp_path) is False

    async def test_failure_leaves_no_finish_marker(self, engine_parts) -> None:
        from sova.runs.db import _engine_announced_finish

        ctx, tmp_path = engine_parts
        step = _OutcomeStep.make("boom", {"success": False, "error": "it broke"})

        with patch("asyncio.sleep", new_callable=AsyncMock):
            result, _ = await self._run(ctx, [step])

        assert await _engine_announced_finish(result.task_run_id, tmp_path) is False

    async def test_failure_recorded_without_a_push_has_no_marker(self, engine_parts) -> None:
        """A worktree deleted mid-run marks the run failed with no engine notice, so the dashboard must announce it."""
        from sova.runs.db import _engine_announced_failure

        ctx, tmp_path = engine_parts
        ctx.worktree_dir = tmp_path / "gone"
        step = _OutcomeStep.make("fine", {"success": True})

        result, mock_notify = await self._run(ctx, [step])

        assert result.success is False
        mock_notify.assert_not_called()
        assert await _engine_announced_failure(result.task_run_id, tmp_path) is False

    async def test_gate_failure_ends_paused_and_leaves_no_marker(self, engine_parts) -> None:
        """A gate failure is announced but ends "paused", so it must not read as an announced failed run."""
        from sova.core.steps.base import BaseStep, GateCheckResult, StepResult
        from sova.runs.db import _engine_announced_failure

        ctx, tmp_path = engine_parts

        class GatedStep(BaseStep):
            name = "gated"

            async def execute(self, ctx):  # type: ignore[no-untyped-def]
                return StepResult(success=True, summary="ok")

            async def validate_output(self, ctx):  # type: ignore[no-untyped-def]
                return GateCheckResult(passed=False, reason="nothing changed")

        with patch("asyncio.sleep", new_callable=AsyncMock):
            result, _ = await self._run(ctx, [GatedStep()])

        assert await _engine_announced_failure(result.task_run_id, tmp_path) is False

    async def test_only_the_newest_failure_record_counts(self, engine_parts) -> None:
        """An announced failure followed by a later unannounced one: the run's last failure was never pushed."""
        from sova.db.models import FailureRecord
        from sova.db.session import get_session
        from sova.runs.db import _engine_announced_failure

        ctx, tmp_path = engine_parts
        step = _OutcomeStep.make("boom", {"success": False, "error": "it broke"})
        with patch("asyncio.sleep", new_callable=AsyncMock):
            result, _ = await self._run(ctx, [step])
        assert await _engine_announced_failure(result.task_run_id, tmp_path) is True

        async with await get_session(tmp_path) as session, session.begin():
            session.add(
                FailureRecord(
                    task_run_id=result.task_run_id, step_name="x", failure_type="exception", message="later", context={}
                )
            )

        assert await _engine_announced_failure(result.task_run_id, tmp_path) is False

    async def test_adopting_a_run_for_resume_clears_the_stale_marker(self, engine_parts) -> None:
        """Announced failure, then the same run is resumed and crashes without a push: it must read as unannounced."""
        from sova.core.workflow import WorkflowEngine
        from sova.runs.db import _engine_announced_failure

        ctx, tmp_path = engine_parts
        step = _OutcomeStep.make("boom", {"success": False, "error": "it broke"})
        with patch("asyncio.sleep", new_callable=AsyncMock):
            result, _ = await self._run(ctx, [step])
        assert await _engine_announced_failure(result.task_run_id, tmp_path) is True

        ctx.task_run_id = result.task_run_id
        engine = WorkflowEngine(steps=[step], ctx=ctx)
        engine._task_run_id = result.task_run_id
        await engine._adopt_task_run()

        assert await _engine_announced_failure(result.task_run_id, tmp_path) is False

    async def test_unknown_run_has_no_marker(self, tmp_path: Path) -> None:
        from sova.runs.db import _engine_announced_failure

        assert await _engine_announced_failure(999, tmp_path) is False


class TestNeedsHumanHandoffEndToEnd:
    async def test_needs_human_handoff_posts_one_complete_ntfy_message(
        self, http_client: MagicMock, tmp_path: Path
    ) -> None:
        """A real notify() with ntfy and link_base_url set yields exactly one POST carrying all five fields."""
        from sova.core.steps._handoff_helpers import HandoffSpec, write_step_handoff
        from sova.ipc import notifications

        config = _ntfy_config(link_base_url="https://sova.example.com/", ntfy_token=TOKEN)
        ctx = MagicMock(
            task_run_id=None,
            project_dir=tmp_path,
            config=MagicMock(notification=config),
            notification_group="sova-42",
            notification_item={"issue": "42", "pr_number": 7, "run_id": 3, "project_dir": tmp_path},
            addressed_external_findings=[],
            addressed_review_findings=[],
            pr_number=7,
            branch_name="b",
            issue_number="42",
            cost_usd=0,
        )

        with patch("sova.core.steps._handoff_helpers.write_handoff_file"):
            await write_step_handoff(
                ctx,
                HandoffSpec(
                    role="developer",
                    phase="p",
                    summary="s",
                    next_action="n",
                    actions=(),
                    notification_message="needs your review",
                    notification_subtitle="Developer needs you",
                    result_summary="rs",
                    needs_human=True,
                ),
            )
        # The token lookup runs in a thread, so wait for the sends rather than yielding a fixed number of ticks.
        await asyncio.gather(*notifications._background_tasks)

        assert http_client.post.await_count == 1
        call = http_client.post.call_args
        assert call.args[0] == "https://ntfy.example.com/"
        payload = call.kwargs["json"]
        assert payload["topic"] == "sova"
        assert payload["title"] == "Developer needs you"
        assert payload["message"] == f"{tmp_path.name} | needs your review"
        assert payload["priority"] == 4
        assert payload["click"] == "https://sova.example.com/work/3"
        assert call.kwargs["headers"] == {"Authorization": f"Bearer {TOKEN}"}
