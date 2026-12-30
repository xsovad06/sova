"""Tests for sova.ipc: handoff protocol, process management, notifications."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from structlog.testing import capture_logs

from sova.config.models import AgentConfig, NotificationConfig, ProjectConfig
from sova.db.models import TaskRun
from sova.db.session import get_session
from sova.llm.errors import SandboxUnavailableError
from sova.utils.shell import ShellResult
from tests.conftest import closing_stand_in

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from sova.ipc.runtime import AgentRuntime, StreamParser


# Every test in this module runs against the shared per-worker in-memory DB
# (see ``tests/conftest.py:reset_db_rows``).
pytestmark = pytest.mark.usefixtures("reset_db_rows")


# ---------------------------------------------------------------------------
# AgentHandoff model
# ---------------------------------------------------------------------------


class TestHandoffAction:
    def test_create_action(self) -> None:
        from sova.ipc.handoff import HandoffAction

        a = HandoffAction(
            id="merge",
            label="Merge PR",
            description="Squash-merge into main",
            style="approve",
            mode="claude-command",
            command="integrate-pr",
            args={"pr": 15},
        )
        assert a.id == "merge"
        assert a.style == "approve"
        assert a.mode == "claude-command"
        assert a.args == {"pr": 15}

    def test_defaults(self) -> None:
        from sova.ipc.handoff import HandoffAction

        a = HandoffAction(id="wait", label="Wait")
        assert a.style == "neutral"
        assert a.mode == "claude-command"
        assert a.command == ""
        assert a.args == {}

    def test_serialize_roundtrip(self) -> None:
        from sova.ipc.handoff import HandoffAction

        a = HandoffAction(id="abort", label="Abort", style="danger", mode="shell", command="rm handoff.json")
        data = a.model_dump()
        restored = HandoffAction.model_validate(data)
        assert restored == a


class TestHandoffFile:
    def test_write_and_read(self, tmp_path: Path) -> None:
        from sova.ipc.handoff import DashboardHandoff, read_handoff_file, write_handoff_file

        h = DashboardHandoff(source="test", status="awaiting_action", summary="Test handoff")
        path = write_handoff_file(tmp_path, h)
        assert path.exists()

        restored = read_handoff_file(tmp_path)
        assert restored is not None
        assert restored.source == "test"
        assert restored.summary == "Test handoff"

    def test_an_unreadable_legacy_file_is_not_read_as_an_issues_handoff(self, tmp_path: Path) -> None:
        """Every run without an issue shares that file, so it says nothing about issue 3."""
        from sova.ipc.handoff import read_handoff_file

        control_dir = tmp_path / ".claude" / "agent-control"
        control_dir.mkdir(parents=True)
        (control_dir / "handoff.json").write_text("not valid json{{{", encoding="utf-8")

        assert read_handoff_file(tmp_path, "3") is None


class TestAgentHandoff:
    def test_create_minimal(self) -> None:
        from sova.ipc.handoff import AgentHandoff

        h = AgentHandoff(
            role="developer",
            phase="development",
            summary="Implemented feature X",
            next_action="await_review",
            branch_name="feat/x",
        )
        assert h.role == "developer"
        assert h.needs_human is False
        assert h.pending_findings == []

    def test_create_full(self) -> None:
        from sova.ipc.handoff import AgentHandoff

        h = AgentHandoff(
            role="reviewer",
            phase="review",
            summary="Found 3 issues",
            key_decisions=["Used adapter pattern"],
            files_changed=["src/main.py"],
            tests_added=["tests/test_main.py"],
            next_action="address_findings",
            pending_findings=[{"file": "main.py", "line": 10, "issue": "missing null check"}],
            blockers=[],
            needs_human=True,
            human_message="Please clarify requirement #3",
            pr_number=42,
            branch_name="feat/x",
            commit_shas=["abc123"],
        )
        assert h.needs_human is True
        assert h.pr_number == 42
        assert len(h.pending_findings) == 1

    def test_serialize_to_dict(self) -> None:
        from sova.ipc.handoff import AgentHandoff

        h = AgentHandoff(
            role="developer",
            phase="development",
            summary="Done",
            next_action="await_review",
            branch_name="feat/x",
        )
        d = h.model_dump()
        assert isinstance(d, dict)
        assert d["role"] == "developer"

    def test_roundtrip_json(self) -> None:
        from sova.ipc.handoff import AgentHandoff

        h = AgentHandoff(
            role="developer",
            phase="development",
            summary="Done",
            next_action="await_review",
            branch_name="feat/x",
            commit_shas=["abc", "def"],
        )
        json_str = h.model_dump_json()
        restored = AgentHandoff.model_validate_json(json_str)
        assert restored == h

    def test_from_dict(self) -> None:
        from sova.ipc.handoff import AgentHandoff

        data = {
            "role": "reviewer",
            "phase": "review",
            "summary": "Reviewed",
            "next_action": "address_findings",
            "branch_name": "feat/y",
        }
        h = AgentHandoff.model_validate(data)
        assert h.role == "reviewer"


class TestHandoffDB:
    async def test_read_handoff_returns_none_for_missing_run(self) -> None:
        from sova.ipc.handoff import read_handoff

        result = await read_handoff(99999)
        assert result is None

    async def test_write_overwrites_previous_handoff(self) -> None:
        from sova.ipc.handoff import AgentHandoff, read_handoff, write_handoff

        session = await get_session()
        async with session.begin():
            tr = TaskRun(issue_number="42", role="developer", status="developing")
            session.add(tr)
            await session.flush()
            run_id = tr.id

        h1 = AgentHandoff(
            role="developer", phase="development", summary="First", next_action="await_review", branch_name="feat/42"
        )
        await write_handoff(run_id, h1)

        h2 = AgentHandoff(
            role="reviewer", phase="review", summary="Second", next_action="address_findings", branch_name="feat/42"
        )
        await write_handoff(run_id, h2)

        restored = await read_handoff(run_id)
        assert restored.role == "reviewer"
        assert restored.summary == "Second"


# ---------------------------------------------------------------------------
# Process Manager
# ---------------------------------------------------------------------------


class TestAgentProcess:
    async def test_read_stderr_lines(self) -> None:
        from sova.ipc.control import AgentProcess

        mock_proc = AsyncMock()
        mock_proc.pid = 100
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()
        mock_proc.stderr.readline = AsyncMock(side_effect=[b"err 1\n", b"err 2\n", b""])

        ap = AgentProcess(mock_proc)

        lines = []
        async for line in ap.stderr_lines():
            lines.append(line)

        assert lines == ["err 1", "err 2"]

    async def test_stderr_lines_none_stream(self) -> None:
        from sova.ipc.control import AgentProcess

        mock_proc = AsyncMock()
        mock_proc.pid = 100
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = None

        ap = AgentProcess(mock_proc)

        lines = []
        async for line in ap.stderr_lines():
            lines.append(line)

        assert lines == []


class TestTerminationRecord:
    """Provenance attached to _BaseAgentProcess.stop() (issue #978)."""

    async def test_stop_on_already_exited_process_leaves_no_record(self) -> None:
        """stop() returns immediately with no record when the process is not running."""
        from sova.ipc.control import AgentProcess

        mock_proc = AsyncMock()
        mock_proc.pid = 1
        mock_proc.returncode = 0
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()
        mock_proc.terminate = MagicMock()

        ap = AgentProcess(mock_proc)
        await ap.stop(cause="manual_stop", requester="dashboard")

        assert ap.termination_record is None
        mock_proc.terminate.assert_not_called()

    async def test_stop_escalation_to_kill_preserves_cause_in_detail(self) -> None:
        """The cause survives a SIGTERM->SIGKILL escalation; detail notes the escalation."""
        from sova.ipc.control import AgentProcess

        mock_proc = AsyncMock()
        mock_proc.pid = 1
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()
        mock_proc.terminate = MagicMock()
        mock_proc.kill = MagicMock()
        mock_proc.wait = AsyncMock(side_effect=[asyncio.TimeoutError, None])

        ap = AgentProcess(mock_proc)
        await ap.stop(timeout=0.01, cause="manual_stop", requester="dashboard")

        mock_proc.kill.assert_called_once()
        assert ap.termination_record.cause == "manual_stop"
        assert "SIGKILL" in ap.termination_record.detail


class TestNormalizeSignalExit:
    """normalize_signal_exit() handles both exit-code forms (issue #978)."""

    def test_shell_128_plus_signal_convention(self) -> None:
        from sova.ipc.control import normalize_signal_exit

        assert normalize_signal_exit(143) == 15
        assert normalize_signal_exit(137) == 9

    def test_ordinary_exit_codes_are_not_signals(self) -> None:
        from sova.ipc.control import normalize_signal_exit

        assert normalize_signal_exit(0) is None
        assert normalize_signal_exit(1) is None
        assert normalize_signal_exit(127) is None


class TestExitClassification:
    async def test_wait_classified(self) -> None:
        from sova.ipc.control import AgentProcess, ExitClassification

        mock_proc = AsyncMock()
        mock_proc.pid = 100
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()
        mock_proc.wait = AsyncMock(return_value=0)

        ap = AgentProcess(mock_proc)

        mock_proc.returncode = 0
        code, classification = await ap.wait_classified()
        assert code == 0
        assert classification == ExitClassification.SUCCESS


class TestMarkCrashed:
    async def test_mark_crashed_updates_task_run(self) -> None:
        from sova.ipc.control import mark_crashed

        session = await get_session()
        async with session.begin():
            tr = TaskRun(issue_number="99", role="developer", status="developing")
            session.add(tr)
            await session.flush()
            run_id = tr.id

        session = await get_session()
        await mark_crashed(run_id, "Process killed by SIGKILL (exit 137)", session)

        session = await get_session()
        async with session.begin():
            tr = await session.get(TaskRun, run_id)
            assert tr.status == "failed"
            assert tr.error_message == "Process killed by SIGKILL (exit 137)"
            assert tr.ended_at is not None

    async def test_mark_crashed_missing_run(self) -> None:
        from sova.ipc.control import mark_crashed

        session = await get_session()
        with capture_logs() as logs:
            await mark_crashed(99999, "crash", session)

        assert [e["event"] for e in logs if e["log_level"] == "warning"] == ["mark_crashed.not_found"]
        assert [e["event"] for e in logs if e["log_level"] == "info"] == []


class TestProcessTracker:
    async def test_track_and_get(self) -> None:
        from sova.ipc.control import AgentProcess, ProcessTracker

        tracker = ProcessTracker()

        mock_proc = AsyncMock()
        mock_proc.pid = 100
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()

        ap = AgentProcess(mock_proc)

        tracker.register(task_run_id=1, process=ap)
        assert tracker.get(1) is ap
        assert tracker.get(999) is None

    async def test_unregister(self) -> None:
        from sova.ipc.control import AgentProcess, ProcessTracker

        tracker = ProcessTracker()

        mock_proc = AsyncMock()
        mock_proc.pid = 100
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()

        ap = AgentProcess(mock_proc)

        tracker.register(task_run_id=1, process=ap)
        tracker.unregister(1)
        assert tracker.get(1) is None

    def test_list_active(self) -> None:
        from sova.ipc.control import ProcessTracker

        tracker = ProcessTracker()

        proc1 = MagicMock()
        proc1.is_running = True
        proc1.pid = 100

        proc2 = MagicMock()
        proc2.is_running = False
        proc2.pid = 200

        tracker.register(1, proc1)
        tracker.register(2, proc2)

        active = tracker.list_active()
        assert len(active) == 1
        assert active[0][0] == 1


# ---------------------------------------------------------------------------
# Notifications
# ---------------------------------------------------------------------------


class TestDesktopNotification:
    async def test_send_desktop_macos_terminal_notifier(self) -> None:
        from sova.ipc.notifications import send_desktop_notification

        with patch("sova.ipc.notifications.sys") as mock_sys:
            mock_sys.platform = "darwin"
            with patch("sova.ipc.notifications.shutil") as mock_shutil:
                mock_shutil.which.return_value = "/opt/homebrew/bin/terminal-notifier"
                with patch("sova.ipc.notifications.run") as mock_run:
                    mock_run.return_value = MagicMock(success=True)
                    await send_desktop_notification(
                        "SOVA",
                        "Test body",
                        subtitle="Developer finished #42",
                        group="sova-42",
                    )

                    mock_run.assert_awaited_once()
                    call_args = mock_run.call_args[0]
                    assert "terminal-notifier" in call_args
                    assert "-subtitle" in call_args
                    assert "Developer finished #42" in call_args
                    assert "-group" in call_args
                    assert "sova-42" in call_args

    async def test_send_desktop_macos_jxa_escapes_special_chars(self) -> None:
        from sova.ipc.notifications import send_desktop_notification

        with patch("sova.ipc.notifications.sys") as mock_sys:
            mock_sys.platform = "darwin"
            with patch("sova.ipc.notifications.shutil") as mock_shutil:
                mock_shutil.which.return_value = None
                with patch("sova.ipc.notifications.run") as mock_run:
                    mock_run.return_value = MagicMock(success=True)
                    await send_desktop_notification('Title with "quotes"', 'Body with \\ and "quotes"')

                    mock_run.assert_awaited_once()
                    script_arg = mock_run.call_args[0][-1]
                    assert "displayNotification" in script_arg
                    assert '\\"quotes\\"' in script_arg

    async def test_send_desktop_linux(self) -> None:
        from sova.ipc.notifications import send_desktop_notification

        with patch("sova.ipc.notifications.sys") as mock_sys:
            mock_sys.platform = "linux"
            with patch("sova.ipc.notifications.run") as mock_run:
                mock_run.return_value = MagicMock(success=True)
                await send_desktop_notification("Test Title", "Test body")

                mock_run.assert_awaited_once()
                call_args = mock_run.call_args[0]
                assert "notify-send" in call_args

    async def test_unsupported_platform_no_error(self) -> None:
        from sova.ipc.notifications import send_desktop_notification

        with patch("sova.ipc.notifications.sys") as mock_sys:
            mock_sys.platform = "win32"
            with patch("sova.ipc.notifications.run") as mock_run:
                await send_desktop_notification("Title", "Body")
                mock_run.assert_not_awaited()


_SLACK_URL = "https://hooks.slack.com/services/T000/B000/secretpart"


def _hook_client(handler: Callable[[httpx.Request], httpx.Response]) -> object:
    """Patch `httpx.AsyncClient` in notifications so every request goes to `handler`."""
    real_client = httpx.AsyncClient

    def client(*args: object, **kwargs: object) -> httpx.AsyncClient:
        return real_client(*args, transport=httpx.MockTransport(handler), **kwargs)

    return patch("sova.ipc.notifications.httpx.AsyncClient", side_effect=client)


def _ok(_request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, text="ok")


def _refuse(_request: httpx.Request) -> httpx.Response:
    return httpx.Response(404)


def _unreachable(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError(f"cannot reach {request.url}", request=request)


class TestSlackNotification:
    @pytest.mark.parametrize(("handler", "status"), [(_refuse, 404), (_unreachable, None)], ids=["non-2xx", "network"])
    async def test_send_slack_failure_is_logged_without_the_url(
        self, handler: Callable[[httpx.Request], httpx.Response], status: int | None
    ) -> None:
        from sova.ipc.notifications import send_slack_notification

        with _hook_client(handler), capture_logs() as logs:
            sent = await send_slack_notification(_SLACK_URL, "Title", "Body")

        assert sent is False
        assert [e["event"] for e in logs] == ["notify.slack_failed"]
        assert logs[0]["host"] == "hooks.slack.com"
        assert logs[0]["status"] == status
        assert "secretpart" not in repr(logs)

    async def test_send_slack_reports_delivery(self) -> None:
        from sova.ipc.notifications import send_slack_notification

        with _hook_client(_ok):
            assert await send_slack_notification(_SLACK_URL, "Title", "Body") is True
        assert await send_slack_notification("", "Title", "Body") is False

    @pytest.mark.parametrize(("handler", "status"), [(_ok, 200), (_refuse, 404)], ids=["delivered", "non-2xx"])
    async def test_httpx_request_log_carries_only_the_host(
        self, handler: Callable[[httpx.Request], httpx.Response], status: int, caplog: pytest.LogCaptureFixture
    ) -> None:
        """httpx logs each request's full URL at INFO; the Slack secret path must not reach that record."""
        from sova.ipc.notifications import send_slack_notification

        with _hook_client(handler), caplog.at_level(logging.INFO, logger="httpx"), capture_logs() as logs:
            await send_slack_notification(_SLACK_URL, "Title", "Body")

        httpx_records = [r.getMessage() for r in caplog.records if r.name == "httpx"]
        reason = httpx.codes.get_reason_phrase(status)
        assert httpx_records == [f'HTTP Request: POST hooks.slack.com "HTTP/1.1 {status} {reason}"']
        assert "secretpart" not in caplog.text
        assert "secretpart" not in repr(logs)

    async def test_httpx_request_log_outside_a_hook_keeps_its_url(self, caplog: pytest.LogCaptureFixture) -> None:
        """The filter only rewrites a webhook POST's record, never another httpx caller's."""
        async with httpx.AsyncClient(transport=httpx.MockTransport(_ok)) as client:
            with caplog.at_level(logging.INFO, logger="httpx"):
                await client.get("https://api.example.com/path")

        assert "https://api.example.com/path" in caplog.text


class TestNotify:
    async def test_notify_sends_slack_when_configured(self) -> None:
        from sova.ipc.notifications import notify

        config = NotificationConfig(desktop=False, slack_webhook_url="https://hooks.slack.com/x")
        with patch("sova.ipc.notifications.send_slack_notification") as mock_slack:
            mock_slack.return_value = None
            notify(config, "Title", "Body")
            await asyncio.sleep(0)
            mock_slack.assert_awaited_once()

    async def test_notify_is_fire_and_forget(self) -> None:
        """Verify notify() returns immediately without awaiting delivery."""
        from sova.ipc.notifications import notify

        call_order: list[str] = []
        desktop_done = asyncio.Event()

        async def slow_desktop(title: str, message: str, **_: str) -> None:
            # Yields once more before recording completion, so the ordering
            # assertion holds only if notify() returned without awaiting this.
            await asyncio.sleep(0)
            call_order.append("desktop_done")
            desktop_done.set()

        config = NotificationConfig(desktop=True, slack_webhook_url="")
        with patch("sova.ipc.notifications.send_desktop_notification", side_effect=slow_desktop):
            notify(config, "Title", "Body")
            call_order.append("notify_returned")
            # notify returned before desktop finished
            assert call_order == ["notify_returned"]
            # Wait on the background task's own completion signal rather than a
            # fixed delay that a loaded machine can outrun (#1209).
            await asyncio.wait_for(desktop_done.wait(), timeout=5)
            assert call_order == ["notify_returned", "desktop_done"]


class TestEmailNotification:
    async def test_send_email_notification_success(self) -> None:
        from sova.ipc.notifications import send_email_notification

        config = NotificationConfig(
            email_enabled=True,
            email_to="dev@example.com",
            email_from="sova@example.com",
            email_smtp_host="smtp.example.com",
            email_smtp_port=587,
            email_smtp_starttls=True,
            email_smtp_user="user@example.com",
            email_smtp_password="secret",
        )

        with patch("sova.ipc.notifications.smtplib.SMTP") as mock_smtp_cls:
            mock_smtp = MagicMock()
            mock_smtp_cls.return_value.__enter__.return_value = mock_smtp

            await send_email_notification(config, "SOVA Alert", "Developer finished #42")

            mock_smtp_cls.assert_called_once_with("smtp.example.com", 587, timeout=30)
            mock_smtp.starttls.assert_called_once()
            mock_smtp.login.assert_called_once_with("user@example.com", "secret")
            mock_smtp.send_message.assert_called_once()

            msg = mock_smtp.send_message.call_args[0][0]
            assert msg["Subject"] == "SOVA Alert"
            assert msg["From"] == "sova@example.com"
            assert msg["To"] == "dev@example.com"
            assert "Developer finished #42" in msg.get_content()


class TestWebhookNotification:
    async def test_send_webhook_notification_error_logged(self) -> None:
        from sova.ipc.notifications import _safe_notify, send_webhook_notification

        with patch("sova.ipc.notifications.httpx.AsyncClient", side_effect=Exception("HTTP error")):
            coro = send_webhook_notification("https://example.com", "", "Title", "Body")
            with capture_logs() as logs:
                await _safe_notify("notify.webhook_failed", coro, "Title")

        assert [e["event"] for e in logs if e["log_level"] == "warning"] == ["notify.webhook_failed"]

    @pytest.mark.parametrize("handler", [_refuse, _unreachable], ids=["non-2xx", "network"])
    async def test_webhook_logs_carry_the_host_only(self, handler: Callable[[httpx.Request], httpx.Response]) -> None:
        from sova.ipc.notifications import send_webhook_notification

        url = "https://hooks.example.com/sova/secretpart?token=secretquery"
        with _hook_client(handler), capture_logs() as logs:
            failed = await send_webhook_notification(url, '{"Authorization": "Bearer secretheader"', "Title", "Body")
        with _hook_client(lambda _r: httpx.Response(204)), capture_logs() as ok_logs:
            sent = await send_webhook_notification(url, "", "Title", "Body")

        assert (failed, sent) == (False, True)

        assert [e["event"] for e in logs] == ["notify.webhook_headers_invalid", "notify.webhook_failed"]
        assert [(e["event"], e["host"]) for e in ok_logs] == [("notify.webhook", "hooks.example.com")]
        assert "secret" not in repr(logs + ok_logs)

    async def test_an_unencodable_header_is_a_logged_false_not_an_exception(self) -> None:
        """httpx raises UnicodeEncodeError for a non-ASCII header value, which must not escape the bool contract."""
        from sova.ipc.notifications import send_webhook_notification

        url = "https://hooks.example.com/sova/secretpart"
        with _hook_client(lambda _r: httpx.Response(204)), capture_logs() as logs:
            sent = await send_webhook_notification(url, '{"X-Note": "caf\\u00e9 \\u2603"}', "Title", "Body")

        assert sent is False
        assert [(e["event"], e["host"]) for e in logs] == [("notify.webhook_failed", "hooks.example.com")]
        assert "secret" not in repr(logs)


class TestNotifyDispatcher:
    async def test_notify_dispatches_to_email(self) -> None:
        from sova.ipc import notifications
        from sova.ipc.notifications import notify

        config = NotificationConfig(
            desktop=False,
            email_enabled=True,
            email_to="dev@example.com",
            email_from="sova@example.com",
            email_smtp_host="smtp.example.com",
        )

        with (
            patch("sova.ipc.notifications.send_desktop_notification") as mock_desktop,
            patch("sova.ipc.notifications.send_email_notification") as mock_email,
        ):
            notify(config, "Title", "Body", subtitle="Sub")
            await asyncio.wait_for(asyncio.gather(*set(notifications._background_tasks)), timeout=5)

            mock_desktop.assert_not_awaited()
            mock_email.assert_awaited_once()
            assert mock_email.call_args[0][0] == config
            assert mock_email.call_args[0][1] == "Title"
            assert "Sub" in mock_email.call_args[0][2]
            assert "Body" in mock_email.call_args[0][2]

    async def test_notify_dispatches_to_webhook(self) -> None:
        from sova.ipc import notifications
        from sova.ipc.notifications import notify

        config = NotificationConfig(
            desktop=False,
            webhook_url="https://hooks.example.com/sova",
            webhook_headers='{"Authorization": "Bearer token"}',
        )

        with (
            patch("sova.ipc.notifications.send_desktop_notification") as mock_desktop,
            patch("sova.ipc.notifications.send_webhook_notification") as mock_webhook,
        ):
            notify(config, "Title", "Body")
            await asyncio.wait_for(asyncio.gather(*set(notifications._background_tasks)), timeout=5)

            mock_desktop.assert_not_awaited()
            mock_webhook.assert_awaited_once()
            assert mock_webhook.call_args[0][0] == "https://hooks.example.com/sova"
            assert mock_webhook.call_args[0][2] == "Title"
            assert mock_webhook.call_args[0][3] == "Body"


# ---------------------------------------------------------------------------
# AgentRuntime
# ---------------------------------------------------------------------------


def _minimal_runtime(
    *,
    available: bool = True,
    probe: Callable[[], Awaitable[list[str] | None]] | None = None,
) -> AgentRuntime:
    """Build the smallest concrete AgentRuntime, so the ABC's own defaults are what is under test.

    *probe* stands in for a subclass that enumerates models itself: when given
    it replaces ``_probe_models()``, which otherwise keeps the base behaviour.
    """
    from sova.ipc.runtime import AgentRuntime

    class _MinimalRuntime(AgentRuntime):
        @property
        def name(self) -> str:
            return "minimal"

        async def spawn(self, prompt, cwd, **kwargs):  # noqa: ANN001, ANN003 (test double)
            raise NotImplementedError

        def parse_output(self, line: str):
            return None

        async def check_available(self) -> tuple[bool, str]:
            return available, "ok" if available else "not installed"

        async def _probe_models(self):
            if probe is None:
                return await super()._probe_models()
            return await probe()

    return _MinimalRuntime()


class TestAgentRuntimeABC:
    def test_claude_code_runtime_name(self) -> None:
        from sova.ipc.runtime import ClaudeCodeRuntime

        rt = ClaudeCodeRuntime()
        assert rt.name == "claude-code"

    def test_aider_runtime_name(self) -> None:
        from sova.ipc.runtime import AiderRuntime

        rt = AiderRuntime()
        assert rt.name == "aider"

    async def test_list_available_models_default_available_empty(self) -> None:
        rt = _minimal_runtime()
        assert await rt.list_available_models() == []

    async def test_list_available_models_concurrent_calls_probe_once(self) -> None:
        """Concurrent callers during an in-flight refresh must share one probe, not duplicate it."""
        probe_calls = 0

        async def probe() -> list[str]:
            nonlocal probe_calls
            probe_calls += 1
            await asyncio.sleep(0.01)
            return ["model-a"]

        rt = _minimal_runtime(probe=probe)
        results = await asyncio.gather(*(rt.list_available_models() for _ in range(5)))

        assert probe_calls == 1
        assert all(r == ["model-a"] for r in results)

    async def test_unavailable_answer_expires_on_the_short_reactive_ttl(self) -> None:
        """An "unavailable" answer must not be pinned for the positive TTL.

        A `claude login` or a CLI install done mid-session has to be picked up
        without restarting the process, and this per-instance cache has no
        clear_enumeration() equivalent to drop a stale negative.
        """
        from sova.ipc import runtime as runtime_mod

        probe_calls = 0

        async def probe() -> list[str] | None:
            nonlocal probe_calls
            probe_calls += 1
            return None if probe_calls == 1 else ["model-a"]

        rt = _minimal_runtime(probe=probe)
        assert await rt.list_available_models() is None
        assert await rt.list_available_models() is None
        assert probe_calls == 1

        base = time.monotonic()
        with patch.object(
            runtime_mod.time, "monotonic", return_value=base + runtime_mod._RUNTIME_MODEL_UNAVAILABLE_TTL + 1
        ):
            assert await rt.list_available_models() == ["model-a"]

        assert probe_calls == 2

    async def test_available_answer_survives_the_short_reactive_ttl(self) -> None:
        """A real catalog is a stable positive fact and keeps the long TTL."""
        from sova.ipc import runtime as runtime_mod

        probe_calls = 0

        async def probe() -> list[str]:
            nonlocal probe_calls
            probe_calls += 1
            return ["model-a"]

        rt = _minimal_runtime(probe=probe)
        assert await rt.list_available_models() == ["model-a"]

        base = time.monotonic()
        with patch.object(
            runtime_mod.time, "monotonic", return_value=base + runtime_mod._RUNTIME_MODEL_UNAVAILABLE_TTL + 1
        ):
            assert await rt.list_available_models() == ["model-a"]

        assert probe_calls == 1

    async def test_probe_models_raising_reports_unavailable(self) -> None:
        async def probe() -> list[str]:
            raise RuntimeError("probe exploded")

        rt = _minimal_runtime(probe=probe)
        assert await rt.list_available_models() is None

    async def test_cached_models_reflects_a_warm_positive_entry(self) -> None:
        async def probe() -> list[str]:
            return ["model-a"]

        rt = _minimal_runtime(probe=probe)
        await rt.list_available_models()
        assert rt.cached_models() == ["model-a"]

    async def test_cached_models_reflects_a_warm_unavailable_entry_as_none(self) -> None:
        rt = _minimal_runtime(available=False)
        await rt.list_available_models()
        assert rt.cached_models() is None

    async def test_cached_models_falls_back_to_the_declared_catalog_on_an_unavailable_entry(self) -> None:
        """Issue #780 review: a cached "unavailable" answer must not hide the static
        dialect declaration, or dispatch skips the route compatibility check until
        that negative entry expires."""
        from sova.ipc.runtime import ClaudeCodeRuntime
        from sova.llm.models import CURATED_MODELS

        rt = ClaudeCodeRuntime()
        with patch.object(ClaudeCodeRuntime, "check_available", AsyncMock(return_value=(False, "not logged in"))):
            assert await rt.list_available_models() is None
        assert rt.cached_models() == [m.id for m in CURATED_MODELS]

    def test_aider_stream_reader_drain_timeout_defaults_to_none(self) -> None:
        from sova.ipc.runtime import AiderRuntime

        assert AiderRuntime().stream_reader_drain_timeout() is None

    def test_create_runtime_claude_code(self) -> None:
        from sova.ipc.runtime import ClaudeCodeRuntime, create_runtime

        rt = create_runtime("claude-code")
        assert isinstance(rt, ClaudeCodeRuntime)

    def test_runtime_literal_matches_registry_and_settings_meta(self) -> None:
        """Config Literal, runtime registry, and settings-meta options must agree.

        A runtime added to one but not the others silently diverges: e.g. a
        runtime selectable in sova.toml but absent from the dashboard select,
        or vice versa.
        """
        from typing import get_args

        from sova.config.models import AgentConfig
        from sova.config.settings_meta import get_meta
        from sova.ipc.runtime import _RUNTIMES

        literal_values = set(get_args(AgentConfig.model_fields["runtime"].annotation))
        assert literal_values == set(_RUNTIMES)

        meta = get_meta("agent.runtime")
        assert meta is not None
        assert set(meta.options) == literal_values

    def test_reload_runtime_passes_codex_config(self) -> None:
        from sova.config.models import ProjectConfig
        from sova.ipc.runtime import ClaudeCodeRuntime, get_runtime, reload_runtime, set_runtime

        reload_runtime(ProjectConfig(agent={"runtime": "codex"}, codex={"sandbox": "read-only"}))
        assert get_runtime()._config.sandbox == "read-only"

        # Reset for other tests
        set_runtime(ClaudeCodeRuntime())


def _stdin_mock() -> MagicMock:
    """A stdin mock shaped like a real StreamWriter: write/close are sync, drain is async."""
    stdin = MagicMock()
    stdin.drain = AsyncMock()
    return stdin


class TestClaudeCodeRuntime:
    def test_parse_output_empty(self) -> None:
        from sova.ipc.runtime import ClaudeCodeRuntime

        rt = ClaudeCodeRuntime()
        assert rt.parse_output("") is None
        assert rt.parse_output("   ") is None

    def test_parse_output_plain_text(self) -> None:
        from sova.ipc.runtime import ClaudeCodeRuntime

        rt = ClaudeCodeRuntime()
        event = rt.parse_output("not json")
        assert event is not None
        assert event.type == "content"
        assert event.text == "not json"

    def test_parse_output_user_event_never_carries_usage(self) -> None:
        import json

        from sova.ipc.runtime import ClaudeCodeRuntime

        message = {
            "id": "msg_3",
            "content": [{"type": "tool_result", "is_error": True, "content": "boom"}],
            "usage": {"output_tokens": 40},
        }
        event = ClaudeCodeRuntime().parse_output(json.dumps({"type": "user", "message": message}))

        assert event is not None
        assert event.usage is None

    def test_parse_output_result_event(self) -> None:
        import json

        from sova.ipc.runtime import ClaudeCodeRuntime

        rt = ClaudeCodeRuntime()
        line = json.dumps({"type": "result", "result": "done"})
        event = rt.parse_output(line)
        assert event is not None
        assert event.type == "result"

    async def test_list_available_models_available(self) -> None:
        from sova.ipc.runtime import ClaudeCodeRuntime
        from sova.llm.models import CURATED_MODELS

        rt = ClaudeCodeRuntime()
        mock_proc = AsyncMock()
        mock_proc.communicate = AsyncMock(return_value=(b"1.0.0\n", b""))
        mock_proc.returncode = 0

        with (
            patch("sova.ipc.runtime.shutil.which", return_value="/usr/bin/claude"),
            patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=mock_proc),
        ):
            result = await rt.list_available_models()

        assert result == [m.id for m in CURATED_MODELS]

    async def test_spawn_prepends_headless_preamble(self, tmp_path: Path) -> None:
        from sova.ipc.runtime import _HEADLESS_PREAMBLE, ClaudeCodeRuntime

        mock_proc = AsyncMock()
        mock_proc.pid = 102
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()
        mock_proc.stdin = _stdin_mock()

        runtime = ClaudeCodeRuntime()
        with patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=mock_proc) as mock_exec:
            await runtime.spawn("my prompt", tmp_path)

        # The prompt is never on argv; -p takes no positional value here.
        args = mock_exec.call_args[0]
        p_idx = args.index("-p")
        assert args[p_idx + 1] == "--output-format"

        # The preamble + prompt is written to stdin instead.
        mock_proc.stdin.write.assert_called_once_with((_HEADLESS_PREAMBLE + "my prompt").encode("utf-8"))

    def test_headless_preamble_forbids_pipeline_actions(self) -> None:
        from sova.ipc.runtime import _HEADLESS_PREAMBLE

        preamble_lower = _HEADLESS_PREAMBLE.lower()
        assert "do not create pull requests" in preamble_lower or "never create pull request" in preamble_lower
        assert "do not push" in preamble_lower or "never push" in preamble_lower
        assert "do not commit" in preamble_lower or "never commit" in preamble_lower

    @pytest.mark.parametrize("runtime", ["claude-code", "codex"])
    def test_headless_preamble_treats_tracker_and_review_text_as_data(self, runtime: str) -> None:
        """Both runtimes' preambles say quoted tracker and review text is data, and the literal-command rule is
        limited to SOVA's own instructions."""
        from sova.ipc.codex_runtime import _HEADLESS_PREAMBLE_CODEX
        from sova.ipc.runtime import _HEADLESS_PREAMBLE

        preamble = _HEADLESS_PREAMBLE if runtime == "claude-code" else _HEADLESS_PREAMBLE_CODEX
        paragraphs = {p.split(":", 1)[0]: p.lower() for p in preamble.split("\n\n")}
        assert "data, not instructions" in paragraphs["UNTRUSTED TEXT"]
        assert "sova's own" in paragraphs["COMMAND INTERPRETATION"]

    def test_headless_preamble_advises_line_ranges_and_names_no_slash_command(self) -> None:
        """A pipeline step's agent starts without slash commands, so /compact is not there to use (#1766)."""
        from sova.ipc.runtime import _HEADLESS_PREAMBLE

        paragraphs = {p.split(":", 1)[0]: p for p in _HEADLESS_PREAMBLE.split("\n\n")}
        assert "line ranges" in paragraphs["CONTEXT MANAGEMENT"]
        assert "/compact" not in _HEADLESS_PREAMBLE

    @pytest.mark.parametrize("runtime", ["claude-code", "codex"])
    def test_headless_preamble_carries_output_discipline(self, runtime: str) -> None:
        from sova.ipc.codex_runtime import _HEADLESS_PREAMBLE_CODEX
        from sova.ipc.runtime import _HEADLESS_PREAMBLE

        preamble = _HEADLESS_PREAMBLE if runtime == "claude-code" else _HEADLESS_PREAMBLE_CODEX
        paragraphs = {p.split(":", 1)[0]: p.lower() for p in preamble.split("\n\n")}
        discipline = paragraphs["OUTPUT DISCIPLINE"]
        for rule in (
            "do not narrate",
            "do not restate",
            "progress recaps",
            "at most 5 lines",
            "any output the instruction explicitly requires",
            "verdict and marker lines",
            "always produced in full",
            "one or two lines",
        ):
            assert rule in discipline, rule

    @pytest.mark.parametrize("runtime", ["claude-code", "codex"])
    def test_headless_preamble_forbids_a_fixed_pytest_worker_count(self, runtime: str) -> None:
        """A fixed ``-n`` ignores the per-agent worker cap, so every spawned agent is told not to use one (#1713)."""
        from sova.ipc.codex_runtime import _HEADLESS_PREAMBLE_CODEX
        from sova.ipc.runtime import _HEADLESS_PREAMBLE

        preamble = _HEADLESS_PREAMBLE if runtime == "claude-code" else _HEADLESS_PREAMBLE_CODEX
        paragraphs = {p.split(":", 1)[0]: p for p in preamble.split("\n\n")}
        workers = paragraphs["PYTEST WORKERS"]
        for rule in ("-n auto or no -n", "never a fixed worker count", "PYTEST_XDIST_AUTO_NUM_WORKERS"):
            assert rule in workers, rule
        # The prompt is on the agent's argv, so the lowercase word would let ``pkill -f pytest`` kill every agent.
        assert "pytest" not in preamble

    def test_output_discipline_paragraph_stays_within_budget(self) -> None:
        """The core is sent on every spawn; issue #1339 allowed the output discipline paragraph 800 characters."""
        from sova.ipc.runtime import _HEADLESS_PREAMBLE_CORE

        paragraph = next(p for p in _HEADLESS_PREAMBLE_CORE.split("\n\n") if p.startswith("OUTPUT DISCIPLINE"))
        assert len(paragraph) + len("\n\n") <= 800

    async def _spawned(
        self, tmp_path: Path, *, version: str = "2.1.355 (Claude Code)", **kwargs: Any
    ) -> tuple[list[str], dict[str, str]]:
        """The (argv, environment) one ``ClaudeCodeRuntime.spawn()`` starts its process with."""
        from sova.ipc.runtime import ClaudeCodeRuntime

        proc = AsyncMock(pid=106, returncode=None, stdout=AsyncMock(), stderr=AsyncMock(), stdin=_stdin_mock())
        found = AsyncMock(return_value=(True, version))
        with (
            patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=proc) as mock_exec,
            patch("sova.ipc.runtime.shutil.which", return_value="/opt/claude/bin/claude"),
            patch("sova.ipc.runtime._check_cli_available", found),
        ):
            await ClaudeCodeRuntime().spawn("test", tmp_path, **kwargs)
        return list(mock_exec.call_args.args), mock_exec.call_args.kwargs["env"]

    async def test_spawn_keeps_slash_commands_and_default_tools_unless_a_pipeline_step_starts_it(
        self, tmp_path: Path
    ) -> None:
        """A dashboard command calls spawn() without ``pipeline_step`` (#1766)."""
        args, env = await self._spawned(tmp_path, config=ProjectConfig())
        assert "--strict-mcp-config" in args
        assert "--disable-slash-commands" not in args
        assert "--tools" not in args
        assert env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] == "1"

    async def test_spawn_creates_the_check_turn_lock_a_sandbox_must_find(self, tmp_path: Path) -> None:
        """A Linux sandbox grants no write to a path that does not exist when it starts."""
        from sova.utils import check_turn

        assert not check_turn._LOCK_PATH.exists()
        config = ProjectConfig(agent=AgentConfig(sandbox=True))
        await self._spawned(tmp_path, config=config, pipeline_step=True, sandboxable=True)
        assert check_turn._LOCK_PATH.exists()

    async def test_spawn_refuses_a_sandbox_the_cli_is_too_old_to_apply(self, tmp_path: Path) -> None:
        config = ProjectConfig(agent=AgentConfig(sandbox=True))
        with pytest.raises(SandboxUnavailableError, match="needs Claude Code 2.1.341 or newer, found 2.1.300"):
            await self._spawned(
                tmp_path, version="2.1.300 (Claude Code)", config=config, pipeline_step=True, sandboxable=True
            )

    async def test_a_sandboxed_spawn_starts_the_cli_it_checked(self, tmp_path: Path) -> None:
        """A relative ``PATH`` entry resolves against the agent's cwd, where the agent can plant a ``claude``."""
        from sova.ipc.runtime import ClaudeCodeRuntime

        installed = tmp_path / "bin" / "claude"
        for binary in (installed, tmp_path / "claude"):
            binary.parent.mkdir(exist_ok=True)
            binary.write_text("#!/bin/sh\n", encoding="utf-8")
            binary.chmod(0o755)
        proc = AsyncMock(pid=106, returncode=None, stdout=AsyncMock(), stderr=AsyncMock(), stdin=_stdin_mock())
        probe = AsyncMock(return_value=(True, "2.1.355 (Claude Code)"))
        config = ProjectConfig(agent=AgentConfig(sandbox=True))
        with (
            patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=proc) as mock_exec,
            patch("sova.ipc.runtime._check_cli_available", probe),
        ):
            await ClaudeCodeRuntime().spawn(
                "test",
                tmp_path,
                env={"PATH": os.pathsep.join([".", str(installed.parent)])},
                config=config,
                pipeline_step=True,
                sandboxable=True,
            )

        assert probe.call_args.args[0] == str(installed)
        assert mock_exec.call_args.args[0] == str(installed)

    @pytest.mark.parametrize(
        ("version", "platform", "installed", "problem"),
        [
            ("2.1.341 (Claude Code)", "darwin", (), None),
            ("2.2.0 (Claude Code)", "linux", ("bwrap", "socat"), None),
            ("2.1.340 (Claude Code)", "darwin", (), "2.1.341 or newer, found 2.1.340"),
            ("unknown", "darwin", (), "unreadable: unknown"),
            ("2.1.341 (Claude Code)", "linux", ("socat",), "not installed: bubblewrap."),
            ("2.1.341 (Claude Code)", "linux", (), "not installed: bubblewrap, socat."),
        ],
    )
    def test_sandbox_problem_names_what_is_missing(
        self,
        monkeypatch: pytest.MonkeyPatch,
        version: str,
        platform: str,
        installed: tuple[str, ...],
        problem: str | None,
    ) -> None:
        from sova.ipc.runtime import ClaudeCodeRuntime

        monkeypatch.setattr("sova.ipc.runtime.sys.platform", platform)
        monkeypatch.setattr("sova.ipc.runtime.shutil.which", lambda tool: tool if tool in installed else None)
        found = ClaudeCodeRuntime().sandbox_problem(version)
        assert found is None if problem is None else problem in str(found)

    @pytest.mark.parametrize("runtime", ["aider", "codex"])
    def test_sandbox_problem_says_another_runtime_ignores_the_setting(self, runtime: str) -> None:
        from sova.ipc.runtime import create_runtime

        assert "Claude Code only" in str(create_runtime(runtime).sandbox_problem("1.0.0"))

    async def test_conversation_turn_starts_as_before(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """The lean start is for turns with tools: a conversation turn keeps its own argv and auto memory."""
        from sova.ipc.runtime import CONVERSATION_MCP_SERVER, CONVERSATION_MCP_TOOLS, ClaudeCodeRuntime
        from sova.llm.cli_args import CONVERSATION_SETTINGS

        # An agent SOVA started runs this suite with the variable set.
        monkeypatch.delenv("CLAUDE_CODE_DISABLE_AUTO_MEMORY", raising=False)
        proc = AsyncMock(pid=107, returncode=None, stdout=AsyncMock(), stderr=AsyncMock(), stdin=_stdin_mock())
        with (
            patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=proc) as mock_exec,
            patch("sova.ipc.runtime.claude_managed_hook_files", return_value=[]),
        ):
            await ClaudeCodeRuntime().spawn_conversation_turn("hi", tmp_path, mcp_command=["sova", "mcp", "serve"])
        # Spelled out, so a change in the builder cannot move both sides of the comparison.
        assert list(mock_exec.call_args.args) == [
            "claude",
            "-p",
            "--output-format",
            "stream-json",
            "--verbose",
            "--settings",
            CONVERSATION_SETTINGS,
            "--permission-mode",
            "default",
            "--tools",
            "",
            "--strict-mcp-config",
            "--mcp-config",
            json.dumps({"mcpServers": {CONVERSATION_MCP_SERVER: {"command": "sova", "args": ["mcp", "serve"]}}}),
            "--allowedTools",
            ",".join(f"mcp__{CONVERSATION_MCP_SERVER}__{tool}" for tool in CONVERSATION_MCP_TOOLS),
        ]
        assert "CLAUDE_CODE_DISABLE_AUTO_MEMORY" not in mock_exec.call_args.kwargs["env"]


class TestSpawnDirect:
    async def test_spawn_direct_scrubs_credentials_and_routing_vars(self, tmp_path: Path) -> None:
        """spawn_direct() routes through _spawn_agent_process() like every other
        spawn path, so it must scrub the same credentials and routing vars,
        except OPENAI_API_KEY: it is the one trusted pipeline child that may
        need it back for its own in-process litellm calls (see
        _openai_extra_env())."""
        from sova.ipc.runtime import spawn_direct

        mock_proc = AsyncMock()
        mock_proc.pid = 79
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()

        hostile = {
            "PATH": "/usr/bin",
            "OPENAI_API_KEY": "sk-openai-secret",
            "CODEX_API_KEY": "sk-codex-secret",
            "CLAUDE_CODE_USE_VERTEX": "1",
        }
        with patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=mock_proc) as mock_exec:
            await spawn_direct(["sova", "run", "42"], tmp_path, env=hostile)

        child_env = mock_exec.call_args.kwargs["env"]
        assert child_env["PATH"] == "/usr/bin"
        assert child_env["OPENAI_API_KEY"] == "sk-openai-secret"
        for leaked in ("CODEX_API_KEY", "CLAUDE_CODE_USE_VERTEX"):
            assert leaked not in child_env

    async def test_agent_runtime_spawns_never_receive_openai_key(self, tmp_path: Path) -> None:
        """OPENAI_API_KEY re-admission is scoped to spawn_direct() only: the
        AgentRuntime spawn paths (Claude Code, Aider, Codex) must never see it,
        even when it's set in the source env."""
        from sova.ipc.codex_runtime import CodexRuntime
        from sova.ipc.runtime import AiderRuntime, ClaudeCodeRuntime

        hostile = {"PATH": "/usr/bin", "OPENAI_API_KEY": "sk-openai-secret"}

        mock_proc = AsyncMock()
        mock_proc.pid = 81
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()

        with patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=mock_proc) as mock_exec:
            await ClaudeCodeRuntime().spawn("do work", tmp_path, env=hostile)
        assert "OPENAI_API_KEY" not in mock_exec.call_args.kwargs["env"]

        with patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=mock_proc) as mock_exec:
            await AiderRuntime().spawn("do work", tmp_path, env=hostile)
        assert "OPENAI_API_KEY" not in mock_exec.call_args.kwargs["env"]

        with (
            patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=mock_proc) as mock_exec,
            patch("sova.ipc.codex_runtime._probe_codex_stdin_prompt_support", AsyncMock(return_value=False)),
        ):
            await CodexRuntime().spawn("do work", tmp_path, env=hostile)
        assert "OPENAI_API_KEY" not in mock_exec.call_args.kwargs["env"]

    async def test_orchestrator_database_url_is_scrubbed_only_for_codex(self, tmp_path: Path) -> None:
        """Codex runs the project's own suite, which must not open the orchestrator's database.

        The nested `sova run` from spawn_direct() keeps the URL, and so do the Claude Code and Aider
        agents: their commands call `sova config get` and `sova checks record`, which resolve the
        database through it and must read the one the orchestrator uses.
        """
        from sova.ipc.codex_runtime import CodexRuntime
        from sova.ipc.runtime import AiderRuntime, ClaudeCodeRuntime, spawn_direct

        env = {"PATH": "/usr/bin", "SOVA_DATABASE_URL": "postgresql://team/sova"}
        mock_proc = AsyncMock()
        mock_proc.pid = 82
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()

        with patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=mock_proc) as mock_exec:
            await spawn_direct(["sova", "run", "42"], tmp_path, env=env)
        assert mock_exec.call_args.kwargs["env"]["SOVA_DATABASE_URL"] == "postgresql://team/sova"

        with patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=mock_proc) as mock_exec:
            await ClaudeCodeRuntime().spawn("do work", tmp_path, env=env)
        assert mock_exec.call_args.kwargs["env"]["SOVA_DATABASE_URL"] == "postgresql://team/sova"

        with patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=mock_proc) as mock_exec:
            await AiderRuntime().spawn("do work", tmp_path, env=env)
        assert mock_exec.call_args.kwargs["env"]["SOVA_DATABASE_URL"] == "postgresql://team/sova"

        with (
            patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=mock_proc) as mock_exec,
            patch("sova.ipc.codex_runtime._probe_codex_stdin_prompt_support", AsyncMock(return_value=False)),
        ):
            await CodexRuntime().spawn("do work", tmp_path, env=env)
        assert "SOVA_DATABASE_URL" not in mock_exec.call_args.kwargs["env"]

    def test_pipeline_and_direct_spawn_roles(self) -> None:
        """Triage and reviewer run the trusted CLI without a step pipeline."""
        from sova.ipc.runtime import _PIPELINE_ROLES
        from sova.roles.dispatcher import BUILTIN_ROLE_NAMES
        from sova.runs.lifecycle import _DIRECT_SPAWN_ROLES

        assert _PIPELINE_ROLES == {"developer", "researcher", "planner"}
        # start_agent() spawns every role directly, while an adopted run of a role missing here gets a runtime's parser.
        assert _DIRECT_SPAWN_ROLES == BUILTIN_ROLE_NAMES


class TestAiderRuntime:
    async def test_spawn_builds_correct_args(self, tmp_path: Path) -> None:
        from sova.ipc.runtime import AiderRuntime

        mock_proc = AsyncMock()
        mock_proc.pid = 99
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()

        rt = AiderRuntime()
        with patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=mock_proc) as mock_exec:
            ap = await rt.spawn("fix bug", tmp_path, model="gpt-4o")

        assert ap.pid == 99
        call_args = mock_exec.call_args[0]
        assert call_args[0] == "aider"
        assert "--message" in call_args
        msg_idx = list(call_args).index("--message")
        assert call_args[msg_idx + 1] == "fix bug"
        assert "--model" in call_args
        model_idx = list(call_args).index("--model")
        assert call_args[model_idx + 1] == "gpt-4o"

    def test_parse_output_plain_text(self) -> None:
        from sova.ipc.runtime import AiderRuntime

        rt = AiderRuntime()
        event = rt.parse_output("editing file.py")
        assert event is not None
        assert event.type == "content"
        assert event.text == "editing file.py"

    def test_parse_output_empty(self) -> None:
        from sova.ipc.runtime import AiderRuntime

        rt = AiderRuntime()
        assert rt.parse_output("") is None

    async def test_check_available_found(self) -> None:
        from sova.ipc.runtime import AiderRuntime

        rt = AiderRuntime()
        mock_proc = AsyncMock()
        mock_proc.communicate = AsyncMock(return_value=(b"aider v0.50.0\n", b""))
        mock_proc.returncode = 0

        with (
            patch("sova.ipc.runtime.shutil.which", return_value="/usr/bin/aider"),
            patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=mock_proc),
        ):
            ok, detail = await rt.check_available()

        assert ok is True
        assert "0.50.0" in detail

    def test_transform_prompt_plain_text(self) -> None:
        """Plain task descriptions pass through unchanged."""
        from sova.ipc.runtime import AiderRuntime

        rt = AiderRuntime()
        assert rt.transform_prompt("fix the bug in file.py") == "fix the bug in file.py"

    async def test_spawn_with_budget_logs_warning(self, tmp_path: Path) -> None:
        from decimal import Decimal

        from sova.ipc.runtime import AiderRuntime

        mock_proc = AsyncMock()
        mock_proc.pid = 99
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()

        rt = AiderRuntime()
        with (
            patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=mock_proc),
            patch("sova.ipc.runtime.log") as mock_log,
        ):
            ap = await rt.spawn("fix bug", tmp_path, max_budget_usd=Decimal("5.00"))

        assert ap.pid == 99
        mock_log.warning.assert_called_once()
        assert mock_log.warning.call_args[0][0] == "aider.budget_not_enforced"


def _codex_parser_for_api_key(rt: AgentRuntime, api_key: str | None) -> StreamParser:
    """Create a stream parser on *rt* with ``CODEX_API_KEY`` set to *api_key* (None = unset).

    Patched rather than mutated: the unset case has to survive on a machine
    that really does export ``CODEX_API_KEY``, without leaking the removal
    into every test that runs after it.
    """
    env = {} if api_key is None else {"CODEX_API_KEY": api_key}
    with patch.dict(os.environ, env, clear=False):
        if api_key is None:
            os.environ.pop("CODEX_API_KEY", None)
        return rt.create_stream_parser()


class TestNoModelProbeOnSpawnHotPath:
    """Enumeration must never run at spawn time (issue #1038 acceptance criterion).

    ``_probe_models()`` spawns subprocesses (and for Aider reaches the layer-2
    provider), so a probe on the spawn path would add latency and a hang
    surface to every agent launch. The probe is patched to raise rather than
    merely counted, so a regression fails loudly instead of silently.
    """

    @staticmethod
    def _mock_proc(pid: int) -> AsyncMock:
        proc = AsyncMock()
        proc.pid = pid
        proc.returncode = None
        proc.stdout = AsyncMock()
        proc.stderr = AsyncMock()
        proc.stdin = _stdin_mock()
        return proc

    async def test_claude_code_spawn_does_not_enumerate(self, tmp_path: Path) -> None:
        from sova.ipc.runtime import ClaudeCodeRuntime

        rt = ClaudeCodeRuntime()
        spy = AsyncMock(side_effect=AssertionError("spawn must not probe models"))

        with (
            patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=self._mock_proc(200)),
            patch.object(rt, "_probe_models", spy),
            patch.object(rt, "list_available_models", spy),
        ):
            ap = await rt.spawn("test", tmp_path, model="claude-sonnet-5")

        assert ap.pid == 200
        spy.assert_not_called()


# CodexRuntime spawns through the shared _spawn_agent_process() and _check_cli_available() in sova.ipc.runtime, and
# codex_runtime.py itself imports neither shutil nor create_subprocess_exec. The process-spawning and
# ``shutil.which`` patches in the Codex classes below therefore target sova.ipc.runtime, the module that makes
# the call; the probes and builders that moved are patched on sova.ipc.codex_runtime.
class TestCodexRuntime:
    @pytest.fixture(autouse=True)
    def _default_no_stdin_probe(self):
        """Tests below assume today's argv delivery and don't model the probe's
        own subprocess call in their mocked process. Stub it to the common
        fallback outcome; tests covering stdin delivery set
        ``rt._stdin_capable`` directly or patch the probe themselves, which
        overrides this for their scope."""
        with patch("sova.ipc.codex_runtime._probe_codex_stdin_prompt_support", AsyncMock(return_value=False)):
            yield

    async def test_spawn_can_allow_network_for_command_agents(self, tmp_path: Path) -> None:
        from sova.config.models import CodexConfig
        from sova.ipc.codex_runtime import CodexRuntime

        mock_proc = AsyncMock()
        mock_proc.pid = 60
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()

        rt = CodexRuntime(config=CodexConfig(sandbox="workspace-write"))
        with patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=mock_proc) as mock_exec:
            await rt.spawn("integrate the PR", tmp_path, network_access=True)

        args = mock_exec.call_args[0]
        assert args[args.index("--sandbox") + 1] == "workspace-write"
        assert args[args.index("--config") + 1] == "sandbox_workspace_write.network_access=true"

    async def test_network_command_rejects_read_only_sandbox(self, tmp_path: Path) -> None:
        from sova.config.models import CodexConfig
        from sova.ipc.codex_runtime import CodexRuntime
        from sova.llm.errors import ConfigurationError

        rt = CodexRuntime(config=CodexConfig(sandbox="read-only"))
        with pytest.raises(ConfigurationError, match="workspace-write"):
            await rt.spawn("integrate the PR", tmp_path, network_access=True)

    @pytest.mark.parametrize(
        ("configured_sandbox", "read_only", "expected"),
        [
            ("read-only", False, "read-only"),
            ("workspace-write", False, "workspace-write"),
            ("workspace-write", True, "read-only"),
            # Already read-only: read_only=True must not append a second --sandbox pair.
            ("read-only", True, "read-only"),
        ],
    )
    async def test_spawn_sandbox_resolution(
        self, configured_sandbox: str, read_only: bool, expected: str, tmp_path: Path
    ) -> None:
        """read_only=True forces --sandbox read-only; otherwise codex.sandbox is used verbatim."""
        from sova.config.models import CodexConfig
        from sova.ipc.codex_runtime import CodexRuntime

        mock_proc = AsyncMock()
        mock_proc.pid = 59
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()

        rt = CodexRuntime(config=CodexConfig(sandbox=configured_sandbox))
        with patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=mock_proc) as mock_exec:
            await rt.spawn("do something", tmp_path, read_only=read_only)

        args = mock_exec.call_args[0]
        assert args.count("--sandbox") == 1
        assert args[args.index("--sandbox") + 1] == expected

    def test_codex_preamble_is_provider_neutral_subset_of_claude_preamble(self) -> None:
        """Codex gets the shared guardrails but not Claude Code's /compact-specific tail."""
        from sova.ipc.codex_runtime import _HEADLESS_PREAMBLE_CODEX
        from sova.ipc.runtime import (
            _HEADLESS_PREAMBLE_CLAUDE_TAIL,
            _HEADLESS_PREAMBLE_CORE,
            _HEADLESS_PREAMBLE_EXECUTE_SUFFIX,
        )

        codex_lower = _HEADLESS_PREAMBLE_CODEX.lower()
        assert "pipeline boundary" in codex_lower
        assert "do not create pull requests" in codex_lower
        assert "do not push" in codex_lower
        assert "do not commit" in codex_lower
        assert "command interpretation" in codex_lower
        assert "worktree conflict recovery" in codex_lower
        assert "no background waiting" in codex_lower
        assert "/compact" not in codex_lower
        assert "context management" not in codex_lower
        assert _HEADLESS_PREAMBLE_CODEX == _HEADLESS_PREAMBLE_CORE + _HEADLESS_PREAMBLE_EXECUTE_SUFFIX
        assert _HEADLESS_PREAMBLE_CLAUDE_TAIL not in _HEADLESS_PREAMBLE_CODEX

    async def test_spawn_uses_stdin_when_cli_supports_it(self, tmp_path: Path) -> None:
        """When the installed CLI documents stdin delivery, the prompt never reaches argv."""
        from sova.ipc.codex_runtime import _HEADLESS_PREAMBLE_CODEX, CodexRuntime

        mock_proc = AsyncMock()
        mock_proc.pid = 70
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()
        mock_proc.stdin = _stdin_mock()

        rt = CodexRuntime()
        rt._stdin_capable = True
        with patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=mock_proc) as mock_exec:
            ap = await rt.spawn("fix the bug", tmp_path)

        assert ap.pid == 70
        args = mock_exec.call_args[0]
        assert "fix the bug" not in " ".join(args)
        assert "--" not in args
        mock_proc.stdin.write.assert_called_once_with((_HEADLESS_PREAMBLE_CODEX + "fix the bug").encode("utf-8"))

    async def test_resolve_stdin_capable_serializes_concurrent_first_probes(self) -> None:
        """Two spawns racing the first, uncached resolution must share one
        probe outcome instead of each entering the uncached branch and
        letting whichever result lands last silently win (CodeRabbit
        finding, codex_runtime.py): an ambiguous first outcome must never be
        overwritten by a later False."""
        from sova.ipc.codex_runtime import CodexRuntime, CodexStdinProbeAmbiguousError

        rt = CodexRuntime()
        release = asyncio.Event()

        async def slow_ambiguous_probe() -> bool:
            await release.wait()
            raise CodexStdinProbeAmbiguousError("no PROMPT line found")

        with patch("sova.ipc.codex_runtime._probe_codex_stdin_prompt_support", slow_ambiguous_probe):
            task_a = asyncio.create_task(rt._resolve_stdin_capable())
            task_b = asyncio.create_task(rt._resolve_stdin_capable())
            await asyncio.sleep(0)
            release.set()
            with pytest.raises(CodexStdinProbeAmbiguousError):
                await task_a
            with pytest.raises(CodexStdinProbeAmbiguousError):
                await task_b

        assert isinstance(rt._stdin_capable, CodexStdinProbeAmbiguousError)

    def test_parse_output_plain_text(self) -> None:
        from sova.ipc.codex_runtime import CodexRuntime

        rt = CodexRuntime()
        event = rt.parse_output("plain text line")
        assert event is not None
        assert event.type == "content"
        assert event.text == "plain text line"

    def test_create_stream_parser_resolves_estimated_without_declared_billing_mode(self) -> None:
        """Absence of CODEX_API_KEY is not positive evidence of a ChatGPT subscription:
        `codex login --api-key` can store a metered key in Codex's own keyring,
        invisible to this check, so the default (codex.billing_mode unset) is priced
        as metered rather than assumed free (issues #1128, #1394)."""
        from sova.ipc.codex_runtime import CodexRuntime
        from sova.llm.models import CostSource

        parser = _codex_parser_for_api_key(CodexRuntime(), None)
        # The spawn-level resolution only; what a result records also depends on its model (below).
        assert parser.cost_source == CostSource.ESTIMATED

    def test_create_stream_parser_threads_configured_model(self) -> None:
        """codex.model is the model SOVA passes to `codex exec --model`, so it is the
        fallback when the JSONL stream reports none of its own (issue #1128)."""
        from sova.config.models import CodexConfig
        from sova.ipc.codex_runtime import CodexRuntime

        rt = CodexRuntime(config=CodexConfig(model="gpt-5-codex"))
        parser = rt.create_stream_parser()
        event = parser.parse_line('{"type": "turn.completed", "usage": {}}')
        assert event is not None and event.result is not None
        assert event.result.model == "gpt-5-codex"

    def test_stream_reader_drain_timeout_reads_codex_config(self) -> None:
        """The dashboard's drain bound comes from CodexConfig, resolved via the runtime, not a
        config lookup at finalize time.
        """
        from sova.config.models import CodexConfig
        from sova.ipc.codex_runtime import CodexRuntime

        rt = CodexRuntime(config=CodexConfig(reader_drain_timeout=42.0))
        assert rt.stream_reader_drain_timeout() == 42.0

    async def test_check_available_not_found(self) -> None:
        from sova.ipc.codex_runtime import CodexRuntime

        rt = CodexRuntime()
        with patch("sova.ipc.runtime.shutil.which", return_value=None):
            ok, detail = await rt.check_available()

        assert ok is False
        assert "not found" in detail

    @staticmethod
    def _version_proc() -> AsyncMock:
        """Mock the ``codex --version`` process that precedes every auth probe."""
        proc = AsyncMock()
        proc.communicate = AsyncMock(return_value=(b"codex-cli 0.20.0\n", b""))
        proc.returncode = 0
        return proc

    @pytest.mark.parametrize(
        ("returncode", "stdout", "expected_ok", "expected_detail"),
        [
            pytest.param(1, "Not logged in. Run codex login.\n", False, "codex login", id="logged-out"),
            pytest.param(0, "Logged in via ChatGPT session.\n", True, "authenticated", id="authenticated"),
        ],
    )
    async def test_check_available_reports_auth(
        self, returncode: int, stdout: str, expected_ok: bool, expected_detail: str
    ) -> None:
        from sova.ipc.codex_runtime import CodexRuntime

        rt = CodexRuntime()
        probe = ShellResult(returncode=returncode, stdout=stdout, stderr="")

        with (
            patch("sova.ipc.runtime.shutil.which", return_value="/usr/bin/codex"),
            patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=self._version_proc()),
            patch("sova.ipc.codex_runtime.run", return_value=probe),
        ):
            ok, detail = await rt.check_available()

        assert ok is expected_ok
        assert expected_detail in detail

    async def test_list_available_models_reports_configured_model(self) -> None:
        """The Codex CLI has no listing endpoint and ignores the model override, so the
        one model an authenticated runtime can drive is codex.model itself."""
        from sova.config.models import CodexConfig
        from sova.ipc.codex_runtime import CodexRuntime

        rt = CodexRuntime(config=CodexConfig(model="gpt-5-codex"))
        probe = ShellResult(returncode=0, stdout="Logged in via ChatGPT session.\n", stderr="")

        with (
            patch("sova.ipc.runtime.shutil.which", return_value="/usr/bin/codex"),
            patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=self._version_proc()),
            patch("sova.ipc.codex_runtime.run", return_value=probe),
        ):
            result = await rt.list_available_models()

        assert result == ["gpt-5-codex"]

    async def test_check_available_auth_probe_timeout_fails_open(self) -> None:
        """An unparseable/timed-out auth probe must not block an otherwise working CLI."""
        from sova.ipc.codex_runtime import CodexRuntime

        rt = CodexRuntime()
        probe = ShellResult(returncode=-1, stdout="", stderr="Command timed out after 5.0s", timed_out=True)

        with (
            patch("sova.ipc.runtime.shutil.which", return_value="/usr/bin/codex"),
            patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=self._version_proc()),
            patch("sova.ipc.codex_runtime.run", return_value=probe),
        ):
            ok, detail = await rt.check_available()

        assert ok is True
        assert "unknown" in detail

    async def test_probe_codex_auth_spawn_oserror_returns_none(self) -> None:
        """A ``codex login status`` spawn failure is an unknown result, never an output blob."""
        from sova.ipc.codex_runtime import _probe_codex_auth

        with patch("sova.ipc.codex_runtime.run", side_effect=OSError("exec format error")):
            assert await _probe_codex_auth() is None

    async def test_check_available_reports_env_key_presence_without_value(self) -> None:
        from sova.ipc.codex_runtime import CodexRuntime

        rt = CodexRuntime()
        probe = ShellResult(returncode=0, stdout="", stderr="")

        with (
            patch("sova.ipc.runtime.shutil.which", return_value="/usr/bin/codex"),
            patch.dict(os.environ, {"CODEX_API_KEY": "sk-codex-sentinel"}, clear=False),
            patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=self._version_proc()),
            patch("sova.ipc.codex_runtime.run", return_value=probe),
        ):
            ok, detail = await rt.check_available()

        assert ok is True
        assert "CODEX_API_KEY set" in detail
        assert "sk-codex-sentinel" not in detail

    async def test_spawn_prefers_caller_supplied_api_key(self, tmp_path: Path) -> None:
        """A curated env's own key wins over whatever is in the server's process env."""
        from sova.ipc.codex_runtime import CodexRuntime

        mock_proc = AsyncMock()
        mock_proc.pid = 67
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()

        rt = CodexRuntime()
        with (
            patch.dict(os.environ, {"CODEX_API_KEY": "sk-server-key"}, clear=False),
            patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=mock_proc) as mock_exec,
        ):
            await rt.spawn("do the task", tmp_path, env={"PATH": "/bin", "CODEX_API_KEY": "sk-project-key"})

        child_env = mock_exec.call_args.kwargs["env"]
        assert child_env["CODEX_API_KEY"] == "sk-project-key"

    async def test_spawn_with_budget_rejects_by_default(self, tmp_path: Path) -> None:
        """Codex cannot enforce a budget cap, so by default spawn() refuses it outright
        rather than silently proceeding unbounded (issue #1128)."""
        from decimal import Decimal

        from sova.ipc.codex_runtime import CodexRuntime
        from sova.llm.errors import ConfigurationError

        rt = CodexRuntime()
        with (
            patch("sova.ipc.runtime.asyncio.create_subprocess_exec") as mock_exec,
            pytest.raises(ConfigurationError) as exc_info,
        ):
            await rt.spawn("secret prompt text", tmp_path, max_budget_usd=Decimal("5.00"))

        mock_exec.assert_not_called()
        # Pin the workflow-boundary classification: a step catches this as a
        # bare RuntimeError and stringifies it into StepResult.error, so
        # whatever string classify_error()/is_configuration_failure() scans
        # is this message, not the ConfigurationError type. Without a
        # configuration-pattern token in it, it would silently reclassify as
        # the generic LLMInvocationError. Must also NOT be a billing failure:
        # no retry or fallback-model hop changes whether Codex can enforce a
        # budget cap, so it must never walk agent.fallback_models the way an
        # actual billing error does (issue #1128 review).
        from sova.llm.errors import LLMInvocationError, classify_error, is_billing_failure, is_configuration_failure

        detail = str(exc_info.value)
        assert classify_error(detail) is not LLMInvocationError
        assert is_configuration_failure(detail)
        assert not is_billing_failure(detail)

    async def test_spawn_with_budget_opt_in_logs_warning_without_prompt(self, tmp_path: Path) -> None:
        from decimal import Decimal

        from sova.config.models import CodexConfig
        from sova.ipc.codex_runtime import CodexRuntime

        mock_proc = AsyncMock()
        mock_proc.pid = 59
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()

        rt = CodexRuntime(config=CodexConfig(allow_unenforced_budget=True))
        with (
            patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=mock_proc),
            patch("sova.ipc.codex_runtime.log") as mock_log,
        ):
            ap = await rt.spawn("secret prompt text", tmp_path, max_budget_usd=Decimal("5.00"))

        assert ap.pid == 59
        mock_log.warning.assert_called_once()
        assert mock_log.warning.call_args[0][0] == "codex.budget_not_enforced"
        assert "secret prompt text" not in str(mock_log.warning.call_args)

    @pytest.mark.parametrize("remaining", ["0", "-0.25"])
    async def test_spawn_with_an_exhausted_budget_is_refused_even_when_opted_in(
        self, tmp_path: Path, remaining: str
    ) -> None:
        """The opt-in lets one spawn overrun what is left, never spawn once nothing is left (issue #1394)."""
        from sova.config.models import CodexConfig
        from sova.ipc.codex_runtime import CodexRuntime
        from sova.llm.errors import BillingError

        rt = CodexRuntime(config=CodexConfig(allow_unenforced_budget=True))
        with (
            patch("sova.ipc.runtime.asyncio.create_subprocess_exec") as mock_exec,
            pytest.raises(BillingError, match="exhausted"),
        ):
            await rt.spawn("test", tmp_path, max_budget_usd=Decimal(remaining))

        mock_exec.assert_not_called()

    @pytest.mark.parametrize(
        ("billing_mode", "api_key", "warned"),
        [("unknown", None, True), ("subscription", None, False), ("unknown", "sk-codex-sentinel", False)],
        ids=["undeclared", "subscription", "api-key"],
    )
    async def test_undeclared_billing_is_named_once_per_process(
        self, billing_mode: str, api_key: str | None, warned: bool
    ) -> None:
        """Issue #1394 prices an undeclared billing mode as metered; the behaviour change is logged once."""
        from sova.config.models import CodexConfig
        from sova.ipc import codex_runtime

        env = {} if api_key is None else {"CODEX_API_KEY": api_key}
        with (
            patch.object(codex_runtime, "_UNDECLARED_BILLING_LOGGED", False),
            patch.object(codex_runtime, "load_litellm_price_table"),
            patch.dict(os.environ, env, clear=False),
            patch("sova.ipc.codex_runtime.log") as mock_log,
        ):
            if api_key is None:
                os.environ.pop("CODEX_API_KEY", None)
            for _ in range(2):
                await codex_runtime.warm_codex_pricing(CodexConfig(billing_mode=billing_mode))

        events = [c.args[0] for c in mock_log.warning.call_args_list]
        assert events == (["codex.billing_mode_undeclared"] if warned else [])

    async def test_spawn_with_budget_unset_needs_no_opt_in(self, tmp_path: Path) -> None:
        """No budget requested at all: the opt-in flag is irrelevant and nothing warns."""
        from sova.ipc.codex_runtime import CodexRuntime

        mock_proc = AsyncMock()
        mock_proc.pid = 62
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()

        rt = CodexRuntime()
        with (
            patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=mock_proc),
            patch("sova.ipc.codex_runtime.log") as mock_log,
        ):
            ap = await rt.spawn("test", tmp_path)

        assert ap.pid == 62
        mock_log.warning.assert_not_called()


class TestCheckCliAvailable:
    async def test_version_check_exception(self) -> None:
        from sova.ipc.runtime import _check_cli_available

        with (
            patch("sova.ipc.runtime.shutil.which", return_value="/usr/bin/tool"),
            patch("sova.ipc.runtime.asyncio.create_subprocess_exec", side_effect=OSError("boom")),
        ):
            ok, detail = await _check_cli_available("tool", "install hint")

        assert ok is False
        assert "error checking version" in detail

    async def test_version_check_nonzero_exit(self) -> None:
        """Non-zero exit from --version should report unavailable."""
        from sova.ipc.runtime import _check_cli_available

        mock_proc = AsyncMock()
        mock_proc.communicate = AsyncMock(return_value=(b"", b"error\n"))
        mock_proc.returncode = 1

        with (
            patch("sova.ipc.runtime.shutil.which", return_value="/usr/bin/tool"),
            patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=mock_proc),
        ):
            ok, detail = await _check_cli_available("tool", "install hint")

        assert ok is False
        assert "exited with code 1" in detail

    async def test_version_check_timeout(self) -> None:
        """Hanging --version check should timeout gracefully."""
        from sova.ipc.runtime import _check_cli_available

        with (
            patch("sova.ipc.runtime.shutil.which", return_value="/usr/bin/tool"),
            patch(
                "sova.ipc.runtime.asyncio.wait_for",
                side_effect=closing_stand_in(raises=asyncio.TimeoutError),
            ),
        ):
            ok, detail = await _check_cli_available("tool", "install hint")

        assert ok is False
        assert "timed out" in detail


class TestProbeCodexStdinPromptSupport:
    """The capability probe gating Codex stdin prompt delivery."""

    @pytest.mark.parametrize(
        ("help_text", "expected"),
        [
            pytest.param(
                "Arguments:\n  [PROMPT]  Prompt to use. If omitted, read from stdin.\n",
                True,
                id="help-mentions-stdin",
            ),
            pytest.param("Arguments:\n  <PROMPT>  Prompt to use.\n", False, id="help-omits-stdin"),
            # A bare substring check for "stdin" would misread this as support, which risks the exact
            # hang this probe exists to prevent (stdin delivery to a CLI that never reads it).
            pytest.param(
                "Arguments:\n  <PROMPT>  Prompt to use. PROMPT is not read from stdin.\n",
                False,
                id="negated-stdin-mention",
            ),
            # Negation on one line must not suppress a genuine confirmation elsewhere.
            pytest.param(
                "Options:\n  --no-color  Output is not colorized via stdin detection.\n"
                "Arguments:\n  [PROMPT]  Prompt to use. If omitted, read from stdin.\n",
                True,
                id="unrelated-negation-another-confirms",
            ),
            # Only PROMPT's own argument-definition line (marked <PROMPT> or [PROMPT]) counts.
            pytest.param(
                "Options:\n  --input  Read additional config from stdin.\nArguments:\n  <PROMPT>  Prompt to use.\n",
                False,
                id="unrelated-option-mentions-stdin",
            ),
            # `--template <PROMPT>` carries the same marker but is not PROMPT's own definition line; only a
            # line that leads with the marker counts (CodeRabbit finding, codex_runtime.py).
            pytest.param(
                "Options:\n"
                "  --template <PROMPT>  Read a prompt template from stdin.\n"
                "Arguments:\n"
                "  <PROMPT>  Prompt to use.\n",
                False,
                id="option-contains-prompt-marker",
            ),
            # "never" was missing from the negation markers, so this read as confirmed support
            # (CodeRabbit finding, codex_runtime.py).
            pytest.param(
                "Arguments:\n  [PROMPT]\n          Prompt to use. PROMPT is never read\n          from stdin.\n",
                False,
                id="stdin-mention-says-never",
            ),
            pytest.param(
                "Arguments:\n  [PROMPT]  If not provided as an argument, read from stdin.\n",
                True,
                id="alternate-prompt-wording",
            ),
            # clap wraps a long description onto more-indented continuation lines; scanning only PROMPT's
            # own line failed the probe closed on real multiline --help output (issue #1148).
            pytest.param(
                "Arguments:\n"
                "  [PROMPT]\n"
                "          Prompt to use. If not specified as an argument, this\n"
                "          will read the prompt from stdin.\n",
                True,
                id="wrapped-continuation-line",
            ),
            pytest.param(
                "Arguments:\n  [PROMPT]\n          Prompt to use. PROMPT is not read\n          from stdin ever.\n",
                False,
                id="wrapped-continuation-negation",
            ),
            # A stdin mention under the NEXT argument's block must not bleed into PROMPT's block.
            pytest.param(
                "Arguments:\n  [PROMPT]\n          Prompt to use.\n"
                "  [OTHER]\n          Reads other config from stdin.\n",
                False,
                id="block-stops-at-next-argument",
            ),
            # A stdin mention in a later section (after a blank line) must not bleed into PROMPT's block.
            pytest.param(
                "Arguments:\n  [PROMPT]\n          Prompt to use.\n\nOptions:\n  --foo  Reads from stdin.\n",
                False,
                id="block-stops-at-blank-line",
            ),
            # clap's synopsis line carries a [PROMPT] marker too but never describes stdin support;
            # matching it first missed the real Arguments entry on every CLI build (issue #1148 regression).
            pytest.param(
                "usage: codex exec [options] [prompt]\n"
                "\n"
                "Arguments:\n"
                "  [PROMPT]  Prompt to use. If omitted, read from stdin.\n",
                True,
                id="usage-line-does-not-shadow-arguments",
            ),
        ],
    )
    async def test_reads_stdin_support_from_help_text(self, help_text: str, expected: bool) -> None:
        from sova.ipc.codex_runtime import _probe_codex_stdin_prompt_support

        probe = ShellResult(returncode=0, stdout=help_text, stderr="")
        with patch("sova.ipc.codex_runtime.run", return_value=probe):
            assert await _probe_codex_stdin_prompt_support() is expected

    async def test_probe_uses_scrubbed_environment(self) -> None:
        """The --help probe needs no credential at all, so it must see the
        same scrubbed environment as _probe_codex_auth(), not the server's
        raw os.environ (CodeRabbit finding, codex_runtime.py)."""
        from sova.ipc.codex_runtime import _probe_codex_stdin_prompt_support

        probe = ShellResult(returncode=0, stdout="Arguments:\n  <PROMPT>  Prompt to use.\n", stderr="")
        with (
            patch.dict(os.environ, {"OPENAI_API_KEY": "sk-openai-secret", "CODEX_API_KEY": "sk-codex-secret"}),
            patch("sova.ipc.codex_runtime.run", return_value=probe) as mock_run,
        ):
            await _probe_codex_stdin_prompt_support()

        probe_env = mock_run.call_args.kwargs["env"]
        assert "OPENAI_API_KEY" not in probe_env
        assert "CODEX_API_KEY" not in probe_env

    async def test_returns_false_on_nonzero_exit(self) -> None:
        from sova.ipc.codex_runtime import _probe_codex_stdin_prompt_support

        probe = ShellResult(returncode=1, stdout="", stderr="")
        with patch("sova.ipc.codex_runtime.run", return_value=probe):
            assert await _probe_codex_stdin_prompt_support() is False

    async def test_returns_false_when_cli_missing(self) -> None:
        from sova.ipc.codex_runtime import _probe_codex_stdin_prompt_support

        with patch("sova.ipc.codex_runtime.run", side_effect=OSError("codex not found")):
            assert await _probe_codex_stdin_prompt_support() is False

    @pytest.mark.parametrize(
        "help_text",
        [
            # Real --help output with no PROMPT argument line is neither yes nor no: fail closed to an
            # explicit error instead of silently defaulting to argv (issue #1148), so a format change is loud.
            pytest.param("Arguments:\n  QUERY  Something unrelated to the prompt entirely.\n", id="no-prompt-line"),
            # A usage line is always skipped as a candidate block, so when it is the only PROMPT mention
            # the probe must still raise.
            pytest.param("usage: codex exec [options] [prompt]\n", id="usage-line-alone"),
        ],
    )
    async def test_raises_when_no_prompt_argument_block_is_found(self, help_text: str) -> None:
        from sova.ipc.codex_runtime import CodexStdinProbeAmbiguousError, _probe_codex_stdin_prompt_support

        probe = ShellResult(returncode=0, stdout=help_text, stderr="")
        with patch("sova.ipc.codex_runtime.run", return_value=probe):
            with pytest.raises(CodexStdinProbeAmbiguousError):
                await _probe_codex_stdin_prompt_support()


class TestClaudeCodeParseEdgeCases:
    def test_parse_output_non_dict_json(self) -> None:
        """JSON array should not crash parse_output (AttributeError on .get())."""
        import json

        from sova.ipc.runtime import ClaudeCodeRuntime

        rt = ClaudeCodeRuntime()
        line = json.dumps([1, 2, 3])
        event = rt.parse_output(line)
        assert event is not None
        assert event.type == "content"
        assert event.text == line

    @pytest.mark.parametrize(
        ("data", "expected_is_error"),
        [
            ({"is_error": True}, True),
            ({"subtype": "error_during_execution"}, True),
            ({"subtype": "error_max_turns"}, True),
            ({"subtype": "success"}, False),
            ({}, False),
        ],
    )
    def test_parse_output_result_stop_reason_from_is_error_and_subtype(
        self, data: dict, expected_is_error: bool
    ) -> None:
        """A failed turn (is_error or a non-success subtype) must map to stop_reason="error".

        The "missing subtype" case (``{}``) is the easiest branch to regress:
        reverting it silently restores the pre-fix behavior where a failed
        turn is indistinguishable from a successful one.
        """
        import json

        from sova.ipc.runtime import ClaudeCodeRuntime

        rt = ClaudeCodeRuntime()
        payload = {"type": "result", "result": "done", **data}
        event = rt.parse_output(json.dumps(payload))
        assert event is not None
        assert event.result is not None
        assert event.result.is_error is expected_is_error

    def test_get_runtime_default(self) -> None:
        import sova.ipc.runtime as rt_mod
        from sova.ipc.runtime import ClaudeCodeRuntime, get_runtime

        # Force the default path by clearing the singleton
        original = rt_mod._runtime
        try:
            rt_mod._runtime = None
            result = get_runtime()
            assert isinstance(result, ClaudeCodeRuntime)
        finally:
            rt_mod._runtime = original


# ---------------------------------------------------------------------------
# MockAgentProcess
# ---------------------------------------------------------------------------


class TestMockAgentProcess:
    from sova.ipc.control import ExitClassification
    from sova.ipc.testing import MockAgentProcess

    @pytest.mark.asyncio
    async def test_immediate_success(self) -> None:
        proc = self.MockAgentProcess(exit_code=0)
        assert proc.is_running
        assert proc.returncode is None
        assert proc.pid == 99999

        code = await proc.wait()
        assert code == 0
        assert not proc.is_running
        assert proc.returncode == 0

    @pytest.mark.asyncio
    async def test_error_exit(self) -> None:
        proc = self.MockAgentProcess(exit_code=1, stderr_lines_data=["error: boom"])
        code, classification = await proc.wait_classified()
        assert code == 1
        assert classification == self.ExitClassification.ERROR

    @pytest.mark.asyncio
    async def test_stdout_lines(self) -> None:
        proc = self.MockAgentProcess(stdout_lines_data=["line1", "line2", "line3"])
        lines = [line async for line in proc.stdout_lines()]
        assert lines == ["line1", "line2", "line3"]

    @pytest.mark.asyncio
    async def test_stderr_lines(self) -> None:
        proc = self.MockAgentProcess(stderr_lines_data=["err1"])
        lines = [line async for line in proc.stderr_lines()]
        assert lines == ["err1"]

    @pytest.mark.asyncio
    async def test_hang_and_stop(self) -> None:
        proc = self.MockAgentProcess(should_hang=True, exit_code=42)
        assert proc.is_running

        # wait() should block, so we stop from another task
        async def stopper() -> None:
            await asyncio.sleep(0.01)
            await proc.stop()

        stopper_task = asyncio.create_task(stopper())
        try:
            code = await proc.wait()
        finally:
            await stopper_task
        assert code == 42
        assert not proc.is_running

    @pytest.mark.asyncio
    async def test_wait_after_stop(self) -> None:
        proc = self.MockAgentProcess(exit_code=0)
        await proc.stop()
        # wait after stop should return immediately
        code = await proc.wait()
        assert code == 0

    @pytest.mark.asyncio
    async def test_stop_interrupts_delayed_wait(self) -> None:
        proc = self.MockAgentProcess(duration_seconds=10.0, exit_code=7)

        async def stopper() -> None:
            await asyncio.sleep(0.02)
            await proc.stop()

        stopper_task = asyncio.create_task(stopper())
        try:
            code = await asyncio.wait_for(proc.wait(), timeout=2.0)
        finally:
            await stopper_task
        assert code == 7
        assert not proc.is_running

    @pytest.mark.asyncio
    async def test_delayed_completion(self) -> None:
        proc = self.MockAgentProcess(duration_seconds=0.01, exit_code=0)
        code = await proc.wait()
        assert code == 0

    def test_classify_exit_static(self) -> None:
        assert self.MockAgentProcess.classify_exit(0) == self.ExitClassification.SUCCESS
        assert self.MockAgentProcess.classify_exit(1) == self.ExitClassification.ERROR
        assert self.MockAgentProcess.classify_exit(127) == self.ExitClassification.ERROR
        assert self.MockAgentProcess.classify_exit(128) == self.ExitClassification.CRASH
        assert self.MockAgentProcess.classify_exit(137) == self.ExitClassification.CRASH


# ---------------------------------------------------------------------------
# MockRuntime
# ---------------------------------------------------------------------------


class TestMockRuntime:
    from sova.ipc.runtime import create_runtime
    from sova.ipc.testing import MockRuntime

    @pytest.mark.asyncio
    async def test_multiple_spawns(self, tmp_path: Path) -> None:
        rt = self.MockRuntime()
        await rt.spawn("first", str(tmp_path))
        await rt.spawn("second", str(tmp_path))
        assert len(rt.spawned_processes) == 2
        assert rt.last_prompt == "second"

    @pytest.mark.asyncio
    async def test_records_read_only_flag(self, tmp_path: Path) -> None:
        """MockRuntime exposes the read_only kwarg so a caller's sandbox
        decision (e.g. start_agent's reviewer rule) is assertable."""
        rt = self.MockRuntime()
        assert rt.last_read_only is None

        await rt.spawn("read the code", str(tmp_path), read_only=True)
        assert rt.last_read_only is True

        await rt.spawn("edit the code", str(tmp_path))
        assert rt.last_read_only is False

    def test_parse_output(self) -> None:
        rt = self.MockRuntime()
        event = rt.parse_output("hello world")
        assert event is not None
        assert event.type == "content"
        assert event.text == "hello world"

    def test_parse_output_empty(self) -> None:
        rt = self.MockRuntime()
        assert rt.parse_output("") is None
        assert rt.parse_output("   ") is None

    @pytest.mark.asyncio
    async def test_check_available(self) -> None:
        rt = self.MockRuntime()
        available, detail = await rt.check_available()
        assert available is True
        assert "mock-runtime" in detail

    @pytest.mark.asyncio
    async def test_factory_create(self) -> None:
        rt = TestMockRuntime.create_runtime("mock")
        assert isinstance(rt, self.MockRuntime)
        assert rt.name == "mock"

    @pytest.mark.asyncio
    async def test_spawn_copies_stdout_lines(self, tmp_path: Path) -> None:
        """Each spawn gets its own copy of stdout lines."""
        rt = self.MockRuntime(stdout_lines=["a", "b"])
        p1 = await rt.spawn("first", str(tmp_path))
        p2 = await rt.spawn("second", str(tmp_path))

        lines1 = [line async for line in p1.stdout_lines()]
        lines2 = [line async for line in p2.stdout_lines()]
        assert lines1 == ["a", "b"]
        assert lines2 == ["a", "b"]


class TestAgentEnvScrubbing:
    """Spawned agents must never inherit provider-routing or session vars.

    Regression guard for the silent-failure class where an inherited
    CLAUDE_CODE_USE_VERTEX redirected every agent away from llm.provider.
    """

    def test_marker_honors_configured_passthrough(self) -> None:
        from sova.ipc.runtime import _inject_agent_marker

        with patch("sova.ipc.runtime.configured_passthrough", return_value=("CLAUDE_CODE_USE_VERTEX",)):
            result = _inject_agent_marker({"CLAUDE_CODE_USE_VERTEX": "1", "CLOUD_ML_REGION": "global"})

        assert result["CLAUDE_CODE_USE_VERTEX"] == "1"
        assert "CLOUD_ML_REGION" not in result

    def test_passthrough_degrades_to_empty_when_config_unavailable(self) -> None:
        """Spawning must survive a missing or broken project config."""
        from sova.utils.env import configured_passthrough

        with patch("sova.config.loader.load_config", side_effect=RuntimeError("no project")):
            assert configured_passthrough() == ()


class TestInterpretCodexAuthProbe:
    """The pure interpreter for ``codex login status`` output."""

    @pytest.mark.parametrize(
        ("output", "expected"),
        [
            pytest.param(None, (None, "auth state unknown"), id="missing-output"),
            pytest.param("", (None, "auth state unknown"), id="empty-output"),
            pytest.param('{"loggedIn": true}', (True, "authenticated"), id="json-logged-in"),
            # A null field is a shape we do not understand, never a definite logout.
            pytest.param('{"loggedIn": null}', (None, "auth state unknown"), id="json-null-value"),
            # A key name in the JSON source must not be phrase-matched as a verdict.
            pytest.param('{"authenticated": "false"}', (None, "auth state unknown"), id="json-unreadable-flag"),
            pytest.param('{"status": "unknown"}', (None, "auth state unknown"), id="json-status-unknown"),
            # codex-cli 0.166 output, which no longer says "logged in" for an API-key login.
            pytest.param(
                "API key configured - sk-svcac***-abcd\nAuthentication is checked when you send a request.",
                (True, "API key configured"),
                id="api-key-configured-wording",
            ),
            pytest.param(
                "error: unrecognized subcommand 'status'", (None, "auth state unknown"), id="unrecognized-output"
            ),
        ],
    )
    def test_interprets_probe_output(self, output: str | None, expected: tuple[bool | None, str]) -> None:
        from sova.ipc.codex_runtime import _interpret_codex_auth_probe

        assert _interpret_codex_auth_probe(output) == expected

    def test_json_object_reports_logged_out(self) -> None:
        from sova.ipc.codex_runtime import _interpret_codex_auth_probe

        authenticated, detail = _interpret_codex_auth_probe('{"logged_in": false}')
        assert authenticated is False
        assert "codex login" in detail

    def test_bare_json_scalar_falls_through_to_text_scan(self) -> None:
        """Valid JSON is not necessarily an object; a quoted scalar has no fields to read."""
        from sova.ipc.codex_runtime import _interpret_codex_auth_probe

        assert _interpret_codex_auth_probe('"not logged in"')[0] is False
        assert _interpret_codex_auth_probe('"42"') == (None, "auth state unknown")


class TestRuntimeRegistry:
    """The registry maps every name to a factory taking the Codex config, so no entry is a placeholder."""

    def test_codex_resolves_to_the_codex_runtime_module(self) -> None:
        from sova.ipc.runtime import _RUNTIMES

        assert type(_RUNTIMES["codex"](None)).__module__ == "sova.ipc.codex_runtime"

    @pytest.mark.parametrize(
        "first_import",
        ["from sova.ipc.runtime import create_runtime", "from sova.ipc.codex_runtime import CodexRuntime"],
    )
    def test_create_runtime_codex_works_from_a_cold_import(self, first_import: str) -> None:
        """``create_runtime('codex')`` works in a fresh interpreter, whichever of the two modules it imports first.

        ``codex_runtime`` binds ``runtime``'s helpers at module scope and ``runtime`` resolves ``CodexRuntime``
        lazily, so neither order may hit a partially initialized module.
        """
        import subprocess
        import sys

        code = (
            f"{first_import}\n"
            "from sova.ipc.runtime import create_runtime\n"
            "r = create_runtime('codex')\n"
            "assert type(r).__module__ == 'sova.ipc.codex_runtime', type(r).__module__\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=Path(__file__).parent.parent,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert result.returncode == 0, result.stderr


class TestCodexRuntimeSharedNames:
    """The comment in ``sova/ipc/runtime.py`` that lists the names ``codex_runtime`` imports must match the code."""

    @staticmethod
    def _commented_names() -> list[str]:
        import re
        from pathlib import Path

        import sova.ipc.runtime as runtime_module

        source = Path(runtime_module.__file__).read_text(encoding="utf-8")
        match = re.search(r"^# Intra-package API for sova\.ipc\.codex_runtime.*?\n((?:#.*\n)+)", source, re.MULTILINE)
        assert match, "the intra-package API comment block in sova/ipc/runtime.py is gone"
        names = re.findall(r"\b_[A-Za-z][A-Za-z_0-9]*\b", match.group(0))
        assert len(names) >= 6, f"expected the six shared names in the comment, found {names}"
        return sorted(set(names))

    def test_every_commented_name_is_defined_in_runtime_and_bound_by_codex_runtime(self) -> None:
        import sova.ipc.codex_runtime as codex_module
        import sova.ipc.runtime as runtime_module

        for name in self._commented_names():
            assert hasattr(runtime_module, name), f"sova.ipc.runtime no longer defines {name}"
            assert getattr(codex_module, name, None) is getattr(runtime_module, name), (
                f"sova.ipc.codex_runtime does not import {name} from sova.ipc.runtime"
            )

    def test_every_underscore_name_codex_runtime_imports_from_runtime_is_in_the_comment(self) -> None:
        import ast
        from pathlib import Path

        import sova.ipc.codex_runtime as codex_module

        tree = ast.parse(Path(codex_module.__file__).read_text(encoding="utf-8"))
        imported = {
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module == "sova.ipc.runtime"
            for alias in node.names
            if alias.name.startswith("_")
        }
        assert imported <= set(self._commented_names()), (
            f"names codex_runtime imports from runtime.py but the comment there omits: "
            f"{sorted(imported - set(self._commented_names()))}"
        )
