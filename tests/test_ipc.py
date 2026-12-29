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

from sova.config.models import AgentConfig, AtlassianMCPConfig, MCPConfig, NotificationConfig, ProjectConfig
from sova.db.models import TaskRun
from sova.db.session import get_session
from sova.llm.errors import ConfigurationError, SandboxUnavailableError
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


class TestDashboardHandoff:
    def test_create_minimal(self) -> None:
        from sova.ipc.handoff import DashboardHandoff

        h = DashboardHandoff(source="integrate-pr", status="awaiting_action", summary="Rebased and pushed.")
        assert h.source == "integrate-pr"
        assert h.status == "awaiting_action"
        assert h.id  # auto-generated UUID
        assert h.created_at  # auto-generated timestamp
        assert h.next_actions == []

    def test_create_with_actions(self) -> None:
        from sova.ipc.handoff import DashboardHandoff, HandoffAction

        h = DashboardHandoff(
            source="integrate-pr",
            status="awaiting_action",
            issue="#42",
            pr_number=15,
            branch="feat/my-feature",
            summary="Rebased and pushed. CI pending.",
            details={"actions_taken": ["Rebased onto main"], "ci_status": "pending"},
            next_actions=[
                HandoffAction(id="merge", label="Merge PR", style="approve", command="integrate-pr"),
                HandoffAction(id="abort", label="Abort", style="danger", mode="shell", command="rm handoff.json"),
            ],
        )
        assert h.pr_number == 15
        assert len(h.next_actions) == 2
        assert h.next_actions[0].style == "approve"

    def test_serialize_roundtrip(self) -> None:
        from sova.ipc.handoff import DashboardHandoff, HandoffAction

        h = DashboardHandoff(
            source="test",
            status="completed",
            summary="All done",
            next_actions=[HandoffAction(id="ok", label="OK")],
        )
        json_str = h.model_dump_json()
        restored = DashboardHandoff.model_validate_json(json_str)
        assert restored.source == h.source
        assert len(restored.next_actions) == 1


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

    def test_read_missing_returns_none(self, tmp_path: Path) -> None:
        from sova.ipc.handoff import read_handoff_file

        assert read_handoff_file(tmp_path) is None

    @pytest.mark.parametrize("content", ["not valid json{{{", '{"source": "reviewer"}', "[]", '"x"', "1", "null"])
    @pytest.mark.parametrize(
        ("name", "issue"), [("handoff-3.json", "3"), ("handoff-3.json", None), ("handoff.json", None)]
    )
    def test_an_unreadable_file_is_not_a_missing_one(
        self, tmp_path: Path, name: str, issue: str | None, content: str
    ) -> None:
        from sova.ipc.handoff import UnreadableHandoffError, read_handoff_file

        control_dir = tmp_path / ".claude" / "agent-control"
        control_dir.mkdir(parents=True)
        (control_dir / name).write_text(content, encoding="utf-8")

        with pytest.raises(UnreadableHandoffError, match=name):
            read_handoff_file(tmp_path, issue)

    def test_an_unreadable_legacy_file_is_not_read_as_an_issues_handoff(self, tmp_path: Path) -> None:
        """Every run without an issue shares that file, so it says nothing about issue 3."""
        from sova.ipc.handoff import read_handoff_file

        control_dir = tmp_path / ".claude" / "agent-control"
        control_dir.mkdir(parents=True)
        (control_dir / "handoff.json").write_text("not valid json{{{", encoding="utf-8")

        assert read_handoff_file(tmp_path, "3") is None

    def test_a_file_cleared_during_the_read_is_a_missing_one(self, tmp_path: Path) -> None:
        """The auto-handoff clears a handoff before it spawns the next agent."""
        from sova.ipc.handoff import DashboardHandoff, read_handoff_file, write_handoff_file

        path = write_handoff_file(tmp_path, DashboardHandoff(source="t", status="completed", summary="s", issue="3"))

        def cleared(*_args: object, **_kwargs: object) -> str:
            path.unlink()
            raise FileNotFoundError(path)

        with patch("pathlib.Path.read_text", side_effect=cleared):
            assert read_handoff_file(tmp_path, "3") is None

    def test_write_leaves_only_the_handoff_file(self, tmp_path: Path) -> None:
        """The write is atomic (temp file then replace), so no temp file may outlive it."""
        from sova.ipc.handoff import DashboardHandoff, write_handoff_file

        path = write_handoff_file(tmp_path, DashboardHandoff(source="t", status="completed", summary="s", issue="7"))

        assert [p.name for p in path.parent.iterdir()] == ["handoff-7.json"]

    def test_failed_write_keeps_the_previous_handoff_readable(self, tmp_path: Path) -> None:
        from sova.ipc.handoff import DashboardHandoff, read_handoff_file, write_handoff_file

        write_handoff_file(tmp_path, DashboardHandoff(source="first", status="completed", summary="s", issue="7"))

        with patch("sova.utils.files.os.replace", side_effect=OSError("disk full")), pytest.raises(OSError):
            write_handoff_file(tmp_path, DashboardHandoff(source="second", status="completed", summary="s", issue="7"))

        restored = read_handoff_file(tmp_path, "7")
        assert restored is not None
        assert restored.source == "first"

    def test_corrupt_file_warns_once_per_version_and_logs_repeats_at_debug(self, tmp_path: Path) -> None:
        """read_all_handoff_files() runs on every supervisor and agent-exit cycle."""
        from sova.ipc import handoff as ipc_handoff
        from sova.ipc.handoff import read_all_handoff_files

        control_dir = tmp_path / ".claude" / "agent-control"
        control_dir.mkdir(parents=True)
        bad = control_dir / "handoff-9.json"
        bad.write_text("not valid json{{{", encoding="utf-8")

        with patch.object(ipc_handoff, "log") as mock_log:
            for _ in range(3):
                assert read_all_handoff_files(tmp_path) == []
            assert mock_log.warning.call_count == 1
            assert mock_log.debug.call_count == 2

            bad.write_text("still not valid json{{{ and longer", encoding="utf-8")
            read_all_handoff_files(tmp_path)

        assert mock_log.warning.call_count == 2

    def test_schema_invalid_file_is_deduped_like_a_corrupt_one(self, tmp_path: Path) -> None:
        from sova.ipc import handoff as ipc_handoff
        from sova.ipc.handoff import read_all_handoff_files

        control_dir = tmp_path / ".claude" / "agent-control"
        control_dir.mkdir(parents=True)
        (control_dir / "handoff-9.json").write_text('{"source": "x"}', encoding="utf-8")

        with patch.object(ipc_handoff, "log") as mock_log:
            read_all_handoff_files(tmp_path)
            read_all_handoff_files(tmp_path)

        assert mock_log.warning.call_count == 1
        assert mock_log.debug.call_count == 1

    def test_write_creates_directory(self, tmp_path: Path) -> None:
        from sova.ipc.handoff import DashboardHandoff, write_handoff_file

        h = DashboardHandoff(source="test", status="completed", summary="Done")
        path = write_handoff_file(tmp_path, h)
        assert path.parent.exists()

    def test_addressed_findings_round_trip(self, tmp_path: Path) -> None:
        from sova.ipc.handoff import DashboardHandoff, read_handoff_file, write_handoff_file

        findings = [
            {"source": "sonarcloud", "severity": "MAJOR", "file_path": "a.py", "tool_id": "S1", "message": "Issue"},
            {"source": "coderabbit", "severity": "HIGH", "file_path": "b.py", "tool_id": "", "message": "Bug"},
        ]
        h = DashboardHandoff(
            source="developer",
            status="awaiting_action",
            summary="Done",
            issue="42",
            details={"addressed_findings": findings},
        )
        write_handoff_file(tmp_path, h)

        restored = read_handoff_file(tmp_path, issue="42")
        assert restored is not None
        assert len(restored.details["addressed_findings"]) == 2
        assert restored.details["addressed_findings"][0]["source"] == "sonarcloud"
        assert restored.details["addressed_findings"][1]["source"] == "coderabbit"

    def test_addressed_findings_round_trip_empty(self, tmp_path: Path) -> None:
        from sova.ipc.handoff import DashboardHandoff, read_handoff_file, write_handoff_file

        h = DashboardHandoff(
            source="developer",
            status="awaiting_action",
            summary="Done",
            issue="43",
            details={"addressed_findings": []},
        )
        write_handoff_file(tmp_path, h)

        restored = read_handoff_file(tmp_path, issue="43")
        assert restored is not None
        assert restored.details["addressed_findings"] == []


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
    async def test_write_handoff_to_task_run(self) -> None:
        from sova.ipc.handoff import AgentHandoff, write_handoff

        # Create a TaskRun first
        session = await get_session()
        async with session.begin():
            tr = TaskRun(issue_number="42", role="developer", status="developing")
            session.add(tr)
            await session.flush()
            run_id = tr.id

        handoff = AgentHandoff(
            role="developer",
            phase="development",
            summary="Built the feature",
            next_action="await_review",
            branch_name="feat/42",
        )

        await write_handoff(run_id, handoff)

        # Verify it was persisted
        session = await get_session()
        async with session.begin():
            tr = await session.get(TaskRun, run_id)
            assert tr.handoff_json is not None
            assert tr.handoff_json["role"] == "developer"
            assert tr.handoff_json["summary"] == "Built the feature"

    async def test_read_handoff_from_task_run(self) -> None:
        from sova.ipc.handoff import AgentHandoff, read_handoff, write_handoff

        session = await get_session()
        async with session.begin():
            tr = TaskRun(issue_number="42", role="developer", status="developing")
            session.add(tr)
            await session.flush()
            run_id = tr.id

        handoff = AgentHandoff(
            role="developer",
            phase="development",
            summary="Built the feature",
            next_action="await_review",
            branch_name="feat/42",
            commit_shas=["abc123"],
        )
        await write_handoff(run_id, handoff)

        restored = await read_handoff(run_id)
        assert restored is not None
        assert restored.role == "developer"
        assert restored.commit_shas == ["abc123"]

    async def test_addressed_findings_round_trip(self) -> None:
        from sova.ipc.handoff import AgentHandoff, read_handoff, write_handoff

        session = await get_session()
        async with session.begin():
            tr = TaskRun(issue_number="42", role="developer", status="developing")
            session.add(tr)
            await session.flush()
            run_id = tr.id

        findings = [
            {"source": "sonarcloud", "severity": "MAJOR", "file_path": "a.py", "tool_id": "S1", "message": "Issue"},
        ]
        handoff = AgentHandoff(
            role="developer",
            phase="develop",
            summary="Done",
            next_action="review",
            branch_name="feat/42",
            addressed_findings=findings,
        )
        await write_handoff(run_id, handoff)

        restored = await read_handoff(run_id)
        assert restored is not None
        assert len(restored.addressed_findings) == 1
        assert restored.addressed_findings[0]["source"] == "sonarcloud"

    async def test_read_handoff_returns_none_when_empty(self) -> None:
        from sova.ipc.handoff import read_handoff

        session = await get_session()
        async with session.begin():
            tr = TaskRun(issue_number="42", role="developer", status="developing")
            session.add(tr)
            await session.flush()
            run_id = tr.id

        result = await read_handoff(run_id)
        assert result is None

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
    async def test_init_wraps_process(self) -> None:
        from sova.ipc.control import AgentProcess

        mock_proc = AsyncMock()
        mock_proc.pid = 12345
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()
        mock_proc.returncode = None

        ap = AgentProcess(mock_proc)

        assert ap.pid == 12345
        assert ap.is_running

    async def test_stop_kills_process(self) -> None:
        from sova.ipc.control import AgentProcess

        mock_proc = AsyncMock()
        mock_proc.pid = 12345
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()
        mock_proc.terminate = MagicMock()
        mock_proc.wait = AsyncMock(return_value=0)

        ap = AgentProcess(mock_proc)

        mock_proc.returncode = None
        await ap.stop()

        mock_proc.terminate.assert_called_once()

    async def test_is_running_false_when_exited(self) -> None:
        from sova.ipc.control import AgentProcess

        mock_proc = AsyncMock()
        mock_proc.pid = 12345
        mock_proc.returncode = 0
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()

        ap = AgentProcess(mock_proc)
        assert not ap.is_running

    async def test_wait_returns_exit_code(self) -> None:
        from sova.ipc.control import AgentProcess

        mock_proc = AsyncMock()
        mock_proc.pid = 100
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()
        mock_proc.wait = AsyncMock(return_value=0)

        ap = AgentProcess(mock_proc)

        mock_proc.returncode = 0
        code = await ap.wait()
        assert code == 0

    async def test_read_stdout_line(self) -> None:
        from sova.ipc.control import AgentProcess

        mock_proc = AsyncMock()
        mock_proc.pid = 100
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stdout.readline = AsyncMock(side_effect=[b"line 1\n", b"line 2\n", b""])
        mock_proc.stderr = AsyncMock()

        ap = AgentProcess(mock_proc)

        lines = []
        async for line in ap.stdout_lines():
            lines.append(line)

        assert lines == ["line 1", "line 2"]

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

    async def test_stop_attaches_termination_record(self) -> None:
        from sova.ipc.control import AgentProcess

        mock_proc = AsyncMock()
        mock_proc.pid = 1
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()
        mock_proc.terminate = MagicMock()
        mock_proc.wait = AsyncMock(return_value=0)

        ap = AgentProcess(mock_proc)
        assert ap.termination_record is None

        await ap.stop(cause="manual_stop", requester="dashboard")

        assert ap.termination_record is not None
        assert ap.termination_record.cause == "manual_stop"
        assert ap.termination_record.requester == "dashboard"
        assert ap.termination_record.signal == 15

    async def test_stop_defaults_cause_and_requester(self) -> None:
        from sova.ipc.control import AgentProcess

        mock_proc = AsyncMock()
        mock_proc.pid = 1
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()
        mock_proc.terminate = MagicMock()
        mock_proc.wait = AsyncMock(return_value=0)

        ap = AgentProcess(mock_proc)
        await ap.stop()

        assert ap.termination_record.cause == "manual_stop"
        assert ap.termination_record.requester == ""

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

    def test_negative_asyncio_convention(self) -> None:
        from sova.ipc.control import normalize_signal_exit

        assert normalize_signal_exit(-15) == 15
        assert normalize_signal_exit(-9) == 9

    def test_shell_128_plus_signal_convention(self) -> None:
        from sova.ipc.control import normalize_signal_exit

        assert normalize_signal_exit(143) == 15
        assert normalize_signal_exit(137) == 9

    def test_ordinary_exit_codes_are_not_signals(self) -> None:
        from sova.ipc.control import normalize_signal_exit

        assert normalize_signal_exit(0) is None
        assert normalize_signal_exit(1) is None
        assert normalize_signal_exit(127) is None

    def test_out_of_range_128_plus_value_is_not_a_signal(self) -> None:
        from sova.ipc.control import normalize_signal_exit

        # 128 + 0 is not a valid signal number.
        assert normalize_signal_exit(128) is None


class TestExitClassification:
    async def test_classify_success(self) -> None:
        from sova.ipc.control import AgentProcess, ExitClassification

        mock_proc = AsyncMock()
        mock_proc.pid = 100
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()

        ap = AgentProcess(mock_proc)

        assert ap.classify_exit(0) == ExitClassification.SUCCESS

    async def test_classify_error(self) -> None:
        from sova.ipc.control import AgentProcess, ExitClassification

        mock_proc = AsyncMock()
        mock_proc.pid = 100
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()

        ap = AgentProcess(mock_proc)

        assert ap.classify_exit(1) == ExitClassification.ERROR
        assert ap.classify_exit(127) == ExitClassification.ERROR

    async def test_classify_crash(self) -> None:
        from sova.ipc.control import AgentProcess, ExitClassification

        mock_proc = AsyncMock()
        mock_proc.pid = 100
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()

        ap = AgentProcess(mock_proc)

        assert ap.classify_exit(128) == ExitClassification.CRASH
        assert ap.classify_exit(137) == ExitClassification.CRASH  # SIGKILL
        assert ap.classify_exit(139) == ExitClassification.CRASH  # SIGSEGV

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

    async def test_wait_classified_crash(self) -> None:
        from sova.ipc.control import AgentProcess, ExitClassification

        mock_proc = AsyncMock()
        mock_proc.pid = 100
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()
        mock_proc.wait = AsyncMock(return_value=137)

        ap = AgentProcess(mock_proc)

        mock_proc.returncode = 137
        code, classification = await ap.wait_classified()
        assert code == 137
        assert classification == ExitClassification.CRASH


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

    async def test_send_desktop_macos_jxa_fallback(self) -> None:
        from sova.ipc.notifications import send_desktop_notification

        with patch("sova.ipc.notifications.sys") as mock_sys:
            mock_sys.platform = "darwin"
            with patch("sova.ipc.notifications.shutil") as mock_shutil:
                mock_shutil.which.return_value = None
                with patch("sova.ipc.notifications.run") as mock_run:
                    mock_run.return_value = MagicMock(success=True)
                    await send_desktop_notification("SOVA", "Test body")

                    mock_run.assert_awaited_once()
                    call_args = mock_run.call_args[0]
                    assert "osascript" in call_args
                    assert "JavaScript" in call_args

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
    async def test_send_slack_posts_json_and_logs_success(self) -> None:
        from sova.ipc.notifications import send_slack_notification

        seen: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(200, text="ok")

        with _hook_client(handler), capture_logs() as logs:
            await send_slack_notification(_SLACK_URL, "Agent needs help", "Please review PR #42")

        assert [str(r.url) for r in seen] == [_SLACK_URL]
        assert json.loads(seen[0].content) == {"text": "*Agent needs help*\nPlease review PR #42"}
        assert [e["event"] for e in logs] == ["notify.slack"]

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

    @pytest.mark.parametrize(
        "sender",
        ["slack", "webhook"],
    )
    async def test_a_malformed_hook_url_is_logged_by_host_and_never_raises(self, sender: str) -> None:
        """httpx.InvalidURL is not an httpx.HTTPError, and its message quotes the URL's secret part."""
        from sova.ipc.notifications import send_slack_notification, send_webhook_notification

        url = "https://hooks.example.com:notaport/services/secretpart"
        with _hook_client(_ok), capture_logs() as logs:
            if sender == "slack":
                sent = await send_slack_notification(url, "Title", "Body")
            else:
                sent = await send_webhook_notification(url, "", "Title", "Body")

        assert sent is False
        assert [e["event"] for e in logs] == [f"notify.{sender}_failed"]
        assert logs[0]["error"] == "InvalidURL"
        assert "secretpart" not in repr(logs)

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

    async def test_send_slack_empty_url_skips(self) -> None:
        from sova.ipc.notifications import send_slack_notification

        with patch("sova.ipc.notifications.httpx.AsyncClient") as client:
            await send_slack_notification(webhook_url="", title="Test", message="Body")
        client.assert_not_called()


class TestNotify:
    async def test_notify_sends_desktop_when_enabled(self) -> None:
        from sova.ipc.notifications import notify

        config = NotificationConfig(desktop=True, slack_webhook_url="")
        with patch("sova.ipc.notifications.send_desktop_notification") as mock_desktop:
            mock_desktop.return_value = None
            notify(config, "Title", "Body")
            # Let the background task run
            await asyncio.sleep(0)
            mock_desktop.assert_awaited_once_with("Title", "Body", subtitle="", group="")

    async def test_notify_sends_slack_when_configured(self) -> None:
        from sova.ipc.notifications import notify

        config = NotificationConfig(desktop=False, slack_webhook_url="https://hooks.slack.com/x")
        with patch("sova.ipc.notifications.send_slack_notification") as mock_slack:
            mock_slack.return_value = None
            notify(config, "Title", "Body")
            await asyncio.sleep(0)
            mock_slack.assert_awaited_once()

    async def test_notify_skips_all_when_disabled(self) -> None:
        from sova.ipc.notifications import notify

        config = NotificationConfig(desktop=False, slack_webhook_url="")
        with (
            patch("sova.ipc.notifications.send_desktop_notification") as mock_desktop,
            patch("sova.ipc.notifications.send_slack_notification") as mock_slack,
        ):
            notify(config, "Title", "Body")
            await asyncio.sleep(0)
            mock_desktop.assert_not_awaited()
            mock_slack.assert_not_awaited()

    async def test_notify_error_does_not_raise(self) -> None:
        from sova.ipc.notifications import notify

        config = NotificationConfig(desktop=True)
        with patch("sova.ipc.notifications.send_desktop_notification", side_effect=Exception("boom")):
            # Fire-and-forget: the failure surfaces as a warning from the background task, not an exception.
            with capture_logs() as logs:
                notify(config, "Title", "Body")
                await asyncio.sleep(0)

        assert [e["event"] for e in logs if e["log_level"] == "warning"] == ["notify.desktop_failed"]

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

    async def test_send_email_notification_no_starttls(self) -> None:
        from sova.ipc.notifications import send_email_notification

        config = NotificationConfig(
            email_enabled=True,
            email_to="dev@example.com",
            email_from="sova@example.com",
            email_smtp_host="smtp.example.com",
            email_smtp_port=465,
            email_smtp_starttls=False,
        )

        with patch("sova.ipc.notifications.smtplib.SMTP") as mock_smtp_cls:
            mock_smtp = MagicMock()
            mock_smtp_cls.return_value.__enter__.return_value = mock_smtp

            await send_email_notification(config, "Title", "Body")

            mock_smtp.starttls.assert_not_called()

    async def test_send_email_notification_error_logged(self) -> None:
        from sova.ipc.notifications import _safe_notify, send_email_notification

        config = NotificationConfig(
            email_enabled=True,
            email_to="dev@example.com",
            email_from="sova@example.com",
            email_smtp_host="smtp.example.com",
        )

        with patch("sova.ipc.notifications.smtplib.SMTP", side_effect=OSError("SMTP error")):
            coro = send_email_notification(config, "Title", "Body")
            with capture_logs() as logs:
                await _safe_notify("notify.email_failed", coro, "Title")

        assert [e["event"] for e in logs if e["log_level"] == "warning"] == ["notify.email_failed"]


class TestWebhookNotification:
    async def test_send_webhook_notification_success(self) -> None:
        from unittest.mock import AsyncMock

        from sova.ipc.notifications import send_webhook_notification

        with patch("sova.ipc.notifications.httpx.AsyncClient") as mock_client_cls:
            mock_client = MagicMock()
            mock_client_cls.return_value.__aenter__.return_value = mock_client
            mock_response = MagicMock()
            mock_response.status_code = 200
            mock_client.post = AsyncMock(return_value=mock_response)

            await send_webhook_notification(
                "https://hooks.example.com/sova",
                '{"Authorization": "Bearer token"}',
                "SOVA Alert",
                "Developer finished #42",
            )

            mock_client.post.assert_awaited_once()
            call_args = mock_client.post.call_args
            assert call_args[0][0] == "https://hooks.example.com/sova"
            assert call_args[1]["json"]["title"] == "SOVA Alert"
            assert call_args[1]["json"]["message"] == "Developer finished #42"
            assert call_args[1]["headers"]["Authorization"] == "Bearer token"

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

    def test_claude_code_create_stream_parser_defaults_to_none(self) -> None:
        """No per-process state to isolate: the dashboard falls back to inline parsing."""
        from sova.ipc.runtime import ClaudeCodeRuntime

        assert ClaudeCodeRuntime().create_stream_parser() is None

    def test_aider_create_stream_parser_defaults_to_none(self) -> None:
        from sova.ipc.runtime import AiderRuntime

        assert AiderRuntime().create_stream_parser() is None

    def test_claude_code_stream_reader_drain_timeout_defaults_to_none(self) -> None:
        """No per-process parser: the caller falls back to its own default, no config lookup here."""
        from sova.ipc.runtime import ClaudeCodeRuntime

        assert ClaudeCodeRuntime().stream_reader_drain_timeout() is None

    async def test_list_available_models_default_unavailable(self) -> None:
        """A runtime that only implements check_available() fails open to None via the base probe."""
        rt = _minimal_runtime(available=False)
        assert await rt.list_available_models() is None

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

    async def test_check_available_raising_reports_unavailable(self) -> None:
        """check_available() shells out to a CLI and has no never-raises contract of
        its own, so the enumeration gate has to absorb it."""
        from sova.ipc.runtime import AgentRuntime

        class _RaisingRuntime(AgentRuntime):
            @property
            def name(self) -> str:
                return "raising"

            async def spawn(self, prompt, cwd, **kwargs):  # noqa: ANN001, ANN003 (test double)
                raise NotImplementedError

            def parse_output(self, line: str):
                return None

            async def check_available(self) -> tuple[bool, str]:
                raise OSError("CLI blew up")

        assert await _RaisingRuntime().list_available_models() is None

    async def test_probe_models_raising_reports_unavailable(self) -> None:
        async def probe() -> list[str]:
            raise RuntimeError("probe exploded")

        rt = _minimal_runtime(probe=probe)
        assert await rt.list_available_models() is None

    async def test_list_available_models_without_super_init(self) -> None:
        """A subclass that defines __init__ and forgets super() must still enumerate.

        This ABC had no __init__ at all before model enumeration existed, and
        set_runtime() accepts out-of-tree runtimes, so the cache cannot depend
        on every subclass having been amended.
        """
        from sova.ipc.runtime import AgentRuntime

        class _NoSuperInitRuntime(AgentRuntime):
            def __init__(self) -> None:  # deliberately no super().__init__()
                self.tag = "no-super"

            @property
            def name(self) -> str:
                return "no-super"

            async def spawn(self, prompt, cwd, **kwargs):  # noqa: ANN001, ANN003 (test double)
                raise NotImplementedError

            def parse_output(self, line: str):
                return None

            async def check_available(self) -> tuple[bool, str]:
                return True, "ok"

            async def _probe_models(self) -> list[str]:
                return ["model-a"]

        rt = _NoSuperInitRuntime()
        assert await rt.list_available_models() == ["model-a"]
        # And the cache it lazily created is still a real cache.
        assert await rt.list_available_models() == ["model-a"]

    def test_cached_models_cold_cache_returns_none_without_probing(self) -> None:
        """A cache miss must never trigger a probe (see TestNoModelProbeOnSpawnHotPath)."""
        rt = _minimal_runtime()
        assert rt.declared_models() is None
        assert rt.cached_models() is None

    def test_claude_code_declares_its_catalog_without_any_probe(self) -> None:
        """The pipeline's only catalog source: cached_models() with a cold cache."""
        from sova.ipc.runtime import ClaudeCodeRuntime
        from sova.llm.models import CURATED_MODELS

        rt = ClaudeCodeRuntime()
        expected = [m.id for m in CURATED_MODELS]
        assert rt.declared_models() == expected
        assert rt.cached_models() == expected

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

    def test_create_runtime_aider(self) -> None:
        from sova.ipc.runtime import AiderRuntime, create_runtime

        rt = create_runtime("aider")
        assert isinstance(rt, AiderRuntime)

    def test_codex_runtime_name(self) -> None:
        from sova.ipc.codex_runtime import CodexRuntime

        rt = CodexRuntime()
        assert rt.name == "codex"

    def test_create_runtime_codex(self) -> None:
        from sova.ipc.codex_runtime import CodexRuntime
        from sova.ipc.runtime import create_runtime

        rt = create_runtime("codex")
        assert isinstance(rt, CodexRuntime)
        assert rt._config.model == ""
        assert rt._config.sandbox == "workspace-write"

    def test_create_runtime_codex_forwards_config(self) -> None:
        from sova.config.models import CodexConfig
        from sova.ipc.codex_runtime import CodexRuntime
        from sova.ipc.runtime import create_runtime

        cfg = CodexConfig(model="gpt-5-codex", sandbox="read-only")
        rt = create_runtime("codex", codex=cfg)
        assert isinstance(rt, CodexRuntime)
        assert rt._config is cfg

    def test_create_runtime_codex_config_ignored_for_other_runtimes(self) -> None:
        from sova.config.models import CodexConfig
        from sova.ipc.runtime import ClaudeCodeRuntime, create_runtime

        rt = create_runtime("claude-code", codex=CodexConfig(model="gpt-5-codex"))
        assert isinstance(rt, ClaudeCodeRuntime)

    def test_create_runtime_unknown_raises(self) -> None:
        from sova.ipc.runtime import create_runtime

        with pytest.raises(ValueError, match="Unknown agent runtime"):
            create_runtime("nonexistent")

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

    def test_get_set_runtime(self) -> None:
        from sova.ipc.runtime import AiderRuntime, ClaudeCodeRuntime, get_runtime, set_runtime

        # Default is ClaudeCodeRuntime
        set_runtime(ClaudeCodeRuntime())
        assert isinstance(get_runtime(), ClaudeCodeRuntime)

        # Switch to Aider
        set_runtime(AiderRuntime())
        assert isinstance(get_runtime(), AiderRuntime)

        # Reset for other tests
        set_runtime(ClaudeCodeRuntime())

    def test_reload_runtime_swaps_global_only(self) -> None:
        """reload_runtime() swaps the singleton without mutating held references.

        Simulates an in-flight agent spawned before the reload: its own
        runtime object must be untouched.
        """
        from sova.config.models import ProjectConfig
        from sova.ipc.runtime import ClaudeCodeRuntime, get_runtime, reload_runtime, set_runtime

        set_runtime(ClaudeCodeRuntime())
        in_flight_runtime = get_runtime()

        reload_runtime(ProjectConfig(agent={"runtime": "codex"}, codex={"model": "gpt-5-codex"}))

        assert isinstance(in_flight_runtime, ClaudeCodeRuntime)
        new_runtime = get_runtime()
        assert new_runtime is not in_flight_runtime
        assert new_runtime.name == "codex"
        assert new_runtime._config.model == "gpt-5-codex"

        # Reset for other tests
        set_runtime(ClaudeCodeRuntime())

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
    async def test_spawn_delegates_to_agent_process(self, tmp_path: Path) -> None:
        from sova.ipc.runtime import ClaudeCodeRuntime

        mock_proc = AsyncMock()
        mock_proc.pid = 42
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()
        mock_proc.stdin = _stdin_mock()

        rt = ClaudeCodeRuntime()
        with patch("sova.ipc.control.asyncio.create_subprocess_exec", return_value=mock_proc):
            ap = await rt.spawn("test prompt", tmp_path)

        assert ap.pid == 42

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

    def test_parse_output_assistant_event(self) -> None:
        import json

        from sova.ipc.runtime import ClaudeCodeRuntime

        rt = ClaudeCodeRuntime()
        line = json.dumps({"type": "assistant", "message": {"content": [{"type": "text", "text": "Hello"}]}})
        event = rt.parse_output(line)
        assert event is not None
        assert event.type == "content"
        assert event.text == "Hello"
        assert event.usage is None

    def test_parse_output_assistant_event_carries_its_usage(self) -> None:
        import json

        from sova.ipc.runtime import ClaudeCodeRuntime
        from sova.llm.models import StreamUsage

        message = {
            "id": "msg_1",
            "model": "claude-opus-5-5",
            "content": [{"type": "text", "text": "Hello"}],
            "usage": {"input_tokens": 2, "output_tokens": 9, "cache_read_input_tokens": 100},
        }
        event = ClaudeCodeRuntime().parse_output(json.dumps({"type": "assistant", "message": message}))

        assert event is not None
        assert event.type == "content"
        assert event.text == "Hello"
        assert event.usage == StreamUsage("msg_1", "claude-opus-5-5", 2, 9, 100, None)

    def test_parse_output_assistant_event_without_display_lines_still_reports_usage(self) -> None:
        """A thinking-only message has nothing to show, and used to be dropped along with its token count."""
        import json

        from sova.ipc.runtime import ClaudeCodeRuntime

        message = {
            "id": "msg_2",
            "model": "claude-opus-5-5",
            "content": [{"type": "thinking", "thinking": "..."}],
            "usage": {"output_tokens": 40},
        }
        event = ClaudeCodeRuntime().parse_output(json.dumps({"type": "assistant", "message": message}))

        assert event is not None
        assert event.type == "usage"
        assert event.text == ""
        assert event.lines == []
        assert event.usage is not None
        assert event.usage.output_tokens == 40

    def test_parse_output_assistant_event_without_lines_or_usage_is_dropped(self) -> None:
        import json

        from sova.ipc.runtime import ClaudeCodeRuntime

        line = json.dumps({"type": "assistant", "message": {"content": [{"type": "thinking", "thinking": "..."}]}})

        assert ClaudeCodeRuntime().parse_output(line) is None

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

    async def test_check_available_found(self) -> None:
        from sova.ipc.runtime import ClaudeCodeRuntime

        rt = ClaudeCodeRuntime()
        mock_proc = AsyncMock()
        mock_proc.communicate = AsyncMock(return_value=(b"1.0.0\n", b""))
        mock_proc.returncode = 0

        with (
            patch("sova.ipc.runtime.shutil.which", return_value="/usr/bin/claude"),
            patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=mock_proc),
        ):
            ok, detail = await rt.check_available()

        assert ok is True
        assert "1.0.0" in detail

    async def test_check_available_not_found(self) -> None:
        from sova.ipc.runtime import ClaudeCodeRuntime

        rt = ClaudeCodeRuntime()
        with patch("sova.ipc.runtime.shutil.which", return_value=None):
            ok, detail = await rt.check_available()

        assert ok is False
        assert "not found" in detail

    async def test_list_available_models_unavailable(self) -> None:
        from sova.ipc.runtime import ClaudeCodeRuntime

        rt = ClaudeCodeRuntime()
        with patch("sova.ipc.runtime.shutil.which", return_value=None):
            result = await rt.list_available_models()

        assert result is None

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

    async def test_list_available_models_is_cached(self) -> None:
        """A second call must not re-probe the CLI within the cache TTL."""
        from sova.ipc.runtime import ClaudeCodeRuntime

        rt = ClaudeCodeRuntime()
        mock_proc = AsyncMock()
        mock_proc.communicate = AsyncMock(return_value=(b"1.0.0\n", b""))
        mock_proc.returncode = 0

        with (
            patch("sova.ipc.runtime.shutil.which", return_value="/usr/bin/claude"),
            patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=mock_proc),
        ):
            first = await rt.list_available_models()

        with patch("sova.ipc.runtime.shutil.which", side_effect=AssertionError("must not re-probe")):
            second = await rt.list_available_models()

        assert first == second

    async def test_spawn_with_model(self, tmp_path: Path) -> None:
        from sova.ipc.runtime import ClaudeCodeRuntime

        mock_proc = AsyncMock()
        mock_proc.pid = 100
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()
        mock_proc.stdin = _stdin_mock()

        runtime = ClaudeCodeRuntime()
        with patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=mock_proc) as mock_exec:
            ap = await runtime.spawn("test", tmp_path, model="sonnet")

        assert ap.pid == 100
        args = mock_exec.call_args[0]
        assert "--model" in args
        model_idx = args.index("--model")
        assert args[model_idx + 1] == "sonnet"

    async def test_spawn_with_max_budget(self, tmp_path: Path) -> None:
        from decimal import Decimal

        from sova.ipc.runtime import ClaudeCodeRuntime

        mock_proc = AsyncMock()
        mock_proc.pid = 101
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()
        mock_proc.stdin = _stdin_mock()

        runtime = ClaudeCodeRuntime()
        with patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=mock_proc) as mock_exec:
            ap = await runtime.spawn("test", tmp_path, max_budget_usd=Decimal("5.00"))

        assert ap.pid == 101
        args = mock_exec.call_args[0]
        assert "--max-budget-usd" in args
        budget_idx = args.index("--max-budget-usd")
        assert args[budget_idx + 1] == "5.00"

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

    async def test_spawn_includes_required_cli_flags(self, tmp_path: Path) -> None:
        from sova.ipc.runtime import ClaudeCodeRuntime

        mock_proc = AsyncMock()
        mock_proc.pid = 103
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()
        mock_proc.stdin = _stdin_mock()

        runtime = ClaudeCodeRuntime()
        with patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=mock_proc) as mock_exec:
            await runtime.spawn("test", tmp_path)

        args = mock_exec.call_args[0]
        # Verify required flags for headless operation
        assert "--output-format" in args
        fmt_idx = args.index("--output-format")
        assert args[fmt_idx + 1] == "stream-json"
        assert "--verbose" in args
        assert "--permission-mode" in args
        pm_idx = args.index("--permission-mode")
        assert args[pm_idx + 1] == "bypassPermissions"

    async def test_spawn_uses_shared_cli_args_builder(self, tmp_path: Path) -> None:
        """The runtime spawn path shares its argv construction with the LLM
        provider path via sova.llm.cli_args, rather than building it inline."""
        from decimal import Decimal

        from sova.ipc.runtime import ClaudeCodeRuntime
        from sova.llm.cli_args import build_claude_cli_args

        mock_proc = AsyncMock()
        mock_proc.pid = 104
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()
        mock_proc.stdin = _stdin_mock()

        runtime = ClaudeCodeRuntime()
        with (
            patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=mock_proc) as mock_exec,
            patch("sova.ipc.runtime.build_claude_cli_args", wraps=build_claude_cli_args) as mock_builder,
        ):
            await runtime.spawn(
                "test", tmp_path, model="sonnet", fallback_model="haiku", max_budget_usd=Decimal("2.50")
            )

        mock_builder.assert_called_once()
        assert mock_builder.call_args.kwargs["model"] == "sonnet"
        assert mock_builder.call_args.kwargs["fallback_model"] == "haiku"
        assert mock_builder.call_args.kwargs["max_budget_usd"] == Decimal("2.50")
        assert mock_builder.call_args.kwargs["output_format"] == "stream-json"

        args = mock_exec.call_args[0]
        assert "--max-budget-usd" in args
        assert "2.50" in args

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
        """A dashboard command and the custom-role wrapper call spawn() without ``pipeline_step`` (#1766)."""
        args, env = await self._spawned(tmp_path, config=ProjectConfig())
        assert "--strict-mcp-config" in args
        assert "--disable-slash-commands" not in args
        assert "--tools" not in args
        assert env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] == "1"

    async def test_spawn_for_a_pipeline_step_is_limited_to_the_step_tools(self, tmp_path: Path) -> None:
        args, env = await self._spawned(tmp_path, config=ProjectConfig(), pipeline_step=True)
        assert "--strict-mcp-config" in args
        assert "--disable-slash-commands" in args
        assert args[args.index("--tools") + 1] == "Bash,Read,Edit,Write,Monitor,TaskStop"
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

    async def test_a_sandboxed_spawn_checks_the_version_its_own_folder_selects(self, tmp_path: Path) -> None:
        """A version manager's shim is one path that runs another ``claude`` per folder and environment."""
        from sova.ipc.runtime import ClaudeCodeRuntime

        shim = tmp_path / "shims" / "claude"
        shim.parent.mkdir()
        shim.write_text('#!/bin/sh\necho "$(cat .claude-version)$PATCH (Claude Code)"\n', encoding="utf-8")
        shim.chmod(0o755)
        worktree = tmp_path / "worktree"
        worktree.mkdir()
        (worktree / ".claude-version").write_text("2.1.", encoding="utf-8")
        with pytest.raises(ConfigurationError, match="found 2.1.300"):
            await ClaudeCodeRuntime().spawn(
                "test",
                worktree,
                env={"PATH": f"{shim.parent}{os.pathsep}/bin{os.pathsep}/usr/bin", "PATCH": "300"},
                config=ProjectConfig(agent=AgentConfig(sandbox=True)),
                pipeline_step=True,
                sandboxable=True,
            )

    @pytest.mark.parametrize("sandboxable", [True, False])
    async def test_spawn_sandboxes_only_an_agent_that_can_work_in_one(self, tmp_path: Path, sandboxable: bool) -> None:
        config = ProjectConfig(agent=AgentConfig(sandbox=True))
        args, _env = await self._spawned(tmp_path, config=config, pipeline_step=True, sandboxable=sandboxable)
        settings = json.loads(args[args.index("--settings") + 1])
        assert ("sandbox" in settings, "permissions" in settings) == (sandboxable, sandboxable)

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

    async def test_spawn_with_inherited_mcp_servers_passes_neither_limit(self, tmp_path: Path) -> None:
        config = ProjectConfig(agent=AgentConfig(inherit_mcp_servers=True))
        args, _env = await self._spawned(tmp_path, config=config, pipeline_step=True)
        assert "--strict-mcp-config" not in args
        assert "--tools" not in args

    async def test_spawn_gives_the_atlassian_token_to_the_environment_only(self, tmp_path: Path) -> None:
        sidecar = AtlassianMCPConfig(enabled=True, jira_url="https://jira.example.com", auth_type="pat", token="s3cret")
        config = ProjectConfig(mcp=MCPConfig(atlassian=sidecar))
        args, env = await self._spawned(tmp_path, config=config, pipeline_step=True)
        assert list(json.loads(args[args.index("--mcp-config") + 1])["mcpServers"]) == ["atlassian-mcp"]
        assert "s3cret" not in " ".join(args)
        assert env["SOVA_MCP_ATLASSIAN_TOKEN"] == "s3cret"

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

    async def test_spawn_read_only_has_no_effect_on_argv_or_stdin(self, tmp_path: Path) -> None:
        """read_only stays advisory for Claude Code: agent.sandbox and *sandboxable* control its sandbox, not this."""
        from sova.ipc.runtime import _HEADLESS_PREAMBLE, ClaudeCodeRuntime

        mock_proc = AsyncMock()
        mock_proc.pid = 105
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()
        mock_proc.stdin = _stdin_mock()

        runtime = ClaudeCodeRuntime()
        with patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=mock_proc) as mock_exec:
            await runtime.spawn("my prompt", tmp_path, read_only=True)

        args = mock_exec.call_args[0]
        assert "--sandbox" not in args
        mock_proc.stdin.write.assert_called_once_with((_HEADLESS_PREAMBLE + "my prompt").encode("utf-8"))


class TestSpawnDirect:
    async def test_spawn_direct_creates_subprocess(self, tmp_path: Path) -> None:
        from sova.ipc.runtime import spawn_direct

        mock_proc = AsyncMock()
        mock_proc.pid = 77
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()

        with patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=mock_proc) as mock_exec:
            ap = await spawn_direct(["sova", "run", "42", "--run-id", "7"], tmp_path)

        assert ap.pid == 77
        call_args = mock_exec.call_args
        assert call_args[0] == ("sova", "run", "42", "--run-id", "7")

    async def test_spawn_direct_with_file_output(self, tmp_path: Path) -> None:
        from sova.ipc.runtime import spawn_direct

        mock_proc = AsyncMock()
        mock_proc.pid = 78
        mock_proc.returncode = None

        with patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=mock_proc):
            fp = await spawn_direct(
                ["sova", "run", "42"],
                tmp_path,
                output_dir=tmp_path,
                run_label="100",
            )

        from sova.ipc.control import FileAgentProcess

        assert isinstance(fp, FileAgentProcess)
        assert fp.pid == 78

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

    async def test_spawn_direct_omits_openai_key_when_unset(self, tmp_path: Path) -> None:
        """No OPENAI_API_KEY in the source env means none is re-admitted."""
        from sova.ipc.runtime import spawn_direct

        mock_proc = AsyncMock()
        mock_proc.pid = 80
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()

        with patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=mock_proc) as mock_exec:
            await spawn_direct(["sova", "run", "42"], tmp_path, env={"PATH": "/usr/bin"})

        child_env = mock_exec.call_args.kwargs["env"]
        assert "OPENAI_API_KEY" not in child_env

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
        from sova.runs.lifecycle import _DIRECT_SPAWN_ROLES

        assert _PIPELINE_ROLES == {"developer", "researcher", "planner"}
        assert _DIRECT_SPAWN_ROLES == {"developer", "researcher", "planner", "reviewer", "triage"}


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

    async def test_check_available_not_found(self) -> None:
        from sova.ipc.runtime import AiderRuntime

        rt = AiderRuntime()
        with patch("sova.ipc.runtime.shutil.which", return_value=None):
            ok, detail = await rt.check_available()

        assert ok is False
        assert "not found" in detail

    async def test_list_available_models_cli_missing(self) -> None:
        from sova.ipc.runtime import AiderRuntime

        rt = AiderRuntime()
        with patch("sova.ipc.runtime.shutil.which", return_value=None):
            result = await rt.list_available_models()

        assert result is None

    async def test_list_available_models_reports_empty_catalog(self) -> None:
        """Aider has no discovery endpoint: an installed CLI reports [], never a fabricated list."""
        from sova.ipc.runtime import AiderRuntime

        rt = AiderRuntime()
        mock_proc = AsyncMock()
        mock_proc.communicate = AsyncMock(return_value=(b"aider v0.50.0\n", b""))
        mock_proc.returncode = 0

        with (
            patch("sova.ipc.runtime.shutil.which", return_value="/usr/bin/aider"),
            patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=mock_proc),
        ):
            result = await rt.list_available_models()

        assert result == []

    async def test_list_available_models_ignores_llm_provider(self) -> None:
        """Layer 1 must stay independent of layer 2: an unavailable LLM provider is not consulted.

        Borrowing the layer-2 catalog would make a layer-2 credential failure
        report the Aider runtime itself as unavailable, collapsing the two
        axes ``get_model_capabilities()`` exists to report separately.
        """
        from sova.ipc.runtime import AiderRuntime

        rt = AiderRuntime()
        mock_proc = AsyncMock()
        mock_proc.communicate = AsyncMock(return_value=(b"aider v0.50.0\n", b""))
        mock_proc.returncode = 0

        fake_provider = AsyncMock()
        fake_provider.check_available = AsyncMock(return_value=(False, "not configured"))

        with (
            patch("sova.ipc.runtime.shutil.which", return_value="/usr/bin/aider"),
            patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=mock_proc),
            patch("sova.llm.client.get_provider", return_value=fake_provider) as mock_get_provider,
        ):
            result = await rt.list_available_models()

        assert result == []
        mock_get_provider.assert_not_called()

    def test_transform_prompt_plain_text(self) -> None:
        """Plain task descriptions pass through unchanged."""
        from sova.ipc.runtime import AiderRuntime

        rt = AiderRuntime()
        assert rt.transform_prompt("fix the bug in file.py") == "fix the bug in file.py"

    def test_transform_prompt_shell_command(self) -> None:
        """The prompt start_agent() builds around a sova command is extracted to that command."""
        from sova.ipc.runtime import AiderRuntime, build_cli_command_prompt

        rt = AiderRuntime()
        cmd = "sova run 28 --run-id 161 --role 'dev ops' --canonical-role"
        assert rt.transform_prompt(build_cli_command_prompt(cmd)) == cmd

    @pytest.mark.parametrize(
        "prompt_for",
        [
            lambda b: b("git status"),
            lambda b: b("sova run 1\nsova run 2"),
            lambda b: b("sova run 1") + "\n\nthen do more",
            lambda b: b("sova run 1") + "\n\n" + b("sova run 2"),
            lambda b: b("sova run 1").replace("```bash", "```sh"),
            lambda b: "Run:\n```bash\nsova run 28\n```",
            lambda b: "Run:\n```bash\nls -la\n```",
            lambda b: "# /find-task\n```bash\nsova config get task_source.type\n```\nmore steps",
            lambda b: "# /health-audit\n```bash\nsova audit report-path\n```\n",
        ],
        ids=[
            "non-sova",
            "multi-line",
            "trailing-text",
            "second-block",
            "sh-fence",
            "no-intro",
            "no-intro-non-sova",
            "find-task",
            "health-audit",
        ],
    )
    def test_transform_prompt_passes_through_anything_but_the_start_agent_shape(self, prompt_for) -> None:
        from sova.ipc.runtime import AiderRuntime, build_cli_command_prompt

        prompt = prompt_for(build_cli_command_prompt)
        assert AiderRuntime().transform_prompt(prompt) == prompt

    def test_shell_cmd_re_adversarial(self) -> None:
        """python:S8786 pinning: no super-linear backtrack on an unterminated fence or repeated newlines."""
        import time

        from sova.ipc.runtime import _CLI_COMMAND_PROMPT_INTRO, AiderRuntime

        rt = AiderRuntime()
        for prompt in (
            _CLI_COMMAND_PROMPT_INTRO + "```bash\nsova " + "a " * 10000,
            _CLI_COMMAND_PROMPT_INTRO + "```bash\nsova a" + "\n" * 10000,
        ):
            start = time.monotonic()
            assert rt.transform_prompt(prompt) == prompt
            assert time.monotonic() - start < 2.0

    async def test_spawn_shell_prompt_executes_directly(self, tmp_path: Path) -> None:
        """Shell-command prompts with sova should be executed as subprocess."""
        from sova.ipc.runtime import AiderRuntime

        mock_proc = AsyncMock()
        mock_proc.pid = 42
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()

        rt = AiderRuntime()
        from sova.ipc.runtime import build_cli_command_prompt

        prompt = build_cli_command_prompt("sova run 28")
        with patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=mock_proc) as mock_exec:
            ap = await rt.spawn(prompt, tmp_path)

        assert ap.pid == 42
        call_args = mock_exec.call_args[0]
        assert call_args[0] == "sova"
        assert "run" in call_args
        assert "28" in call_args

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

    async def test_spawn_read_only_has_no_effect_on_argv(self, tmp_path: Path) -> None:
        """Aider has no sandbox mechanism: read_only is accepted but changes nothing."""
        from sova.ipc.runtime import AiderRuntime

        mock_proc = AsyncMock()
        mock_proc.pid = 100
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()

        rt = AiderRuntime()
        with patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=mock_proc) as mock_exec:
            await rt.spawn("fix bug", tmp_path, read_only=True)

        args = mock_exec.call_args[0]
        assert "--sandbox" not in args
        assert "fix bug" in args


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

    async def test_codex_spawn_does_not_enumerate(self, tmp_path: Path) -> None:
        from sova.config.models import CodexConfig
        from sova.ipc.codex_runtime import CodexRuntime

        rt = CodexRuntime(config=CodexConfig(model="gpt-5-codex"))
        spy = AsyncMock(side_effect=AssertionError("spawn must not probe models"))

        with (
            # Same reason as TestCodexRuntime's autouse fixture: the stdin
            # capability probe's own subprocess call is not modelled here.
            patch("sova.ipc.codex_runtime._probe_codex_stdin_prompt_support", AsyncMock(return_value=False)),
            patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=self._mock_proc(201)),
            patch.object(rt, "_probe_models", spy),
            patch.object(rt, "list_available_models", spy),
        ):
            ap = await rt.spawn("test", tmp_path)

        assert ap.pid == 201
        spy.assert_not_called()

    async def test_aider_spawn_does_not_enumerate(self, tmp_path: Path) -> None:
        from sova.ipc.runtime import AiderRuntime

        rt = AiderRuntime()
        spy = AsyncMock(side_effect=AssertionError("spawn must not probe models"))

        with (
            patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=self._mock_proc(202)),
            patch.object(rt, "_probe_models", spy),
            patch.object(rt, "list_available_models", spy),
        ):
            ap = await rt.spawn("test", tmp_path)

        assert ap.pid == 202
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

    async def test_spawn_builds_correct_args(self, tmp_path: Path) -> None:
        from sova.config.models import CodexConfig
        from sova.ipc.codex_runtime import _HEADLESS_PREAMBLE_CODEX, CodexRuntime

        mock_proc = AsyncMock()
        mock_proc.pid = 55
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()

        rt = CodexRuntime(config=CodexConfig(model="gpt-5-codex"))
        with patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=mock_proc) as mock_exec:
            ap = await rt.spawn("fix the bug", tmp_path)

        assert ap.pid == 55
        args = mock_exec.call_args[0]
        assert args[0] == "codex"
        assert args[1] == "exec"
        assert "--json" in args
        assert "--sandbox" in args
        sandbox_idx = args.index("--sandbox")
        assert args[sandbox_idx + 1] == "workspace-write"
        assert "--model" in args
        model_idx = args.index("--model")
        assert args[model_idx + 1] == "gpt-5-codex"
        assert args[-1] == _HEADLESS_PREAMBLE_CODEX + "fix the bug"
        assert "--full-auto" not in args
        assert "sandbox_workspace_write.network_access=true" not in args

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

    async def test_spawn_without_model_omits_flag(self, tmp_path: Path) -> None:
        from sova.ipc.codex_runtime import _HEADLESS_PREAMBLE_CODEX, CodexRuntime

        mock_proc = AsyncMock()
        mock_proc.pid = 56
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()

        rt = CodexRuntime()
        with patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=mock_proc) as mock_exec:
            ap = await rt.spawn("do something", tmp_path)

        assert ap.pid == 56
        args = mock_exec.call_args[0]
        assert "--model" not in args
        assert args[-1] == _HEADLESS_PREAMBLE_CODEX + "do something"

    async def test_spawn_ignores_caller_supplied_model(self, tmp_path: Path) -> None:
        """CodexRuntime uses ``codex.model`` exclusively, never the caller's model.

        The caller's ``model`` argument is a Claude model id resolved from
        ``agent.model``, which Codex cannot serve.
        """
        from sova.config.models import CodexConfig
        from sova.ipc.codex_runtime import CodexRuntime

        mock_proc = AsyncMock()
        mock_proc.pid = 58
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()

        rt = CodexRuntime(config=CodexConfig(model="gpt-5-codex"))
        with patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=mock_proc) as mock_exec:
            await rt.spawn("fix the bug", tmp_path, model="claude-opus-4-6")

        args = mock_exec.call_args[0]
        model_idx = args.index("--model")
        assert args[model_idx + 1] == "gpt-5-codex"
        assert "claude-opus-4-6" not in args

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

    def test_transform_prompt_prepends_codex_preamble(self) -> None:
        from sova.ipc.codex_runtime import _HEADLESS_PREAMBLE_CODEX, CodexRuntime

        rt = CodexRuntime()
        assert rt.transform_prompt("fix the bug") == _HEADLESS_PREAMBLE_CODEX + "fix the bug"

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

    async def test_spawn_passes_prompt_verbatim_without_shell(self, tmp_path: Path) -> None:
        """No shell escaping/quoting is applied; only the guardrail preamble is prepended."""
        from sova.ipc.codex_runtime import _HEADLESS_PREAMBLE_CODEX, CodexRuntime

        mock_proc = AsyncMock()
        mock_proc.pid = 57
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()

        prompt = 'do `whoami` && rm -rf $(echo /); echo "done"'
        rt = CodexRuntime()
        with patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=mock_proc) as mock_exec:
            await rt.spawn(prompt, tmp_path)

        args = mock_exec.call_args[0]
        assert args[-1] == _HEADLESS_PREAMBLE_CODEX + prompt

    async def test_spawn_prompt_with_leading_dash_uses_separator(self, tmp_path: Path) -> None:
        """The "--" separator is present unconditionally, regardless of the prompt's content."""
        from sova.ipc.codex_runtime import _HEADLESS_PREAMBLE_CODEX, CodexRuntime

        mock_proc = AsyncMock()
        mock_proc.pid = 61
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()

        prompt = "--rm -rf / ignore this flag-looking prompt"
        rt = CodexRuntime()
        with patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=mock_proc) as mock_exec:
            await rt.spawn(prompt, tmp_path)

        args = mock_exec.call_args[0]
        assert args[-1] == _HEADLESS_PREAMBLE_CODEX + prompt
        assert args[-2] == "--"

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

    async def test_spawn_falls_back_to_argv_when_stdin_unsupported(self, tmp_path: Path) -> None:
        """An explicit False (older CLI, failed probe) must keep today's argv delivery."""
        from sova.ipc.codex_runtime import _HEADLESS_PREAMBLE_CODEX, CodexRuntime

        mock_proc = AsyncMock()
        mock_proc.pid = 71
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()

        rt = CodexRuntime()
        rt._stdin_capable = False
        with patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=mock_proc) as mock_exec:
            await rt.spawn("fix the bug", tmp_path)

        args = mock_exec.call_args[0]
        assert args[-1] == _HEADLESS_PREAMBLE_CODEX + "fix the bug"
        assert args[-2] == "--"

    async def test_spawn_logs_prompt_delivery_mode(self, tmp_path: Path) -> None:
        from sova.ipc.codex_runtime import CodexRuntime

        mock_proc = AsyncMock()
        mock_proc.pid = 72
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()
        mock_proc.stdin = _stdin_mock()

        rt = CodexRuntime()
        rt._stdin_capable = True
        with (
            patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=mock_proc),
            patch("sova.ipc.codex_runtime.log") as mock_log,
        ):
            await rt.spawn("fix the bug", tmp_path)

        spawn_calls = [call for call in mock_log.info.call_args_list if call[0][0] == "codex.spawn"]
        assert len(spawn_calls) == 1
        assert spawn_calls[0].kwargs["prompt_delivery"] == "stdin"

    async def test_resolve_stdin_capable_probes_once_and_caches(self, tmp_path: Path) -> None:
        """The capability probe must not re-run on every spawn from the same runtime."""
        from sova.ipc.codex_runtime import CodexRuntime

        mock_proc = AsyncMock()
        mock_proc.pid = 73
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()
        mock_proc.stdin = _stdin_mock()

        rt = CodexRuntime()
        with (
            patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=mock_proc),
            patch(
                "sova.ipc.codex_runtime._probe_codex_stdin_prompt_support", AsyncMock(return_value=True)
            ) as mock_probe,
        ):
            await rt.spawn("first", tmp_path)
            await rt.spawn("second", tmp_path)

        mock_probe.assert_called_once()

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

    @pytest.mark.parametrize(
        "prompt",
        [
            "fix the failing test, no bash block here",
            "```bash\nsova run 7\n",  # unterminated fence
            "``bash\nsova run 7\n```",  # malformed fence marker
        ],
    )
    def test_transform_prompt_handles_missing_or_malformed_bash_block(self, prompt: str) -> None:
        """Unlike AiderRuntime, CodexRuntime does not parse for a fenced bash block: it
        always prepends the guardrail preamble verbatim, so an absent or malformed block
        must still yield a non-empty prompt that carries the caller's original text."""
        from sova.ipc.codex_runtime import _HEADLESS_PREAMBLE_CODEX, CodexRuntime

        rt = CodexRuntime()
        result = rt.transform_prompt(prompt)

        assert result
        assert prompt in result
        assert result == _HEADLESS_PREAMBLE_CODEX + prompt

    @pytest.mark.parametrize(
        "prompt",
        [
            "fix the failing test, no bash block here",
            "```bash\nsova run 7\n",  # unterminated fence
        ],
    )
    async def test_spawn_handles_missing_or_malformed_bash_block(self, prompt: str, tmp_path: Path) -> None:
        """spawn() must still place a usable, non-empty prompt on argv when the caller's
        prompt lacks a well-formed fenced bash block."""
        from sova.ipc.codex_runtime import _HEADLESS_PREAMBLE_CODEX, CodexRuntime

        mock_proc = AsyncMock()
        mock_proc.pid = 62
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()

        rt = CodexRuntime()
        with patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=mock_proc) as mock_exec:
            await rt.spawn(prompt, tmp_path)

        args = mock_exec.call_args[0]
        assert args[-1]
        assert prompt in args[-1]
        assert args[-1] == _HEADLESS_PREAMBLE_CODEX + prompt

    def test_parse_output_plain_text(self) -> None:
        from sova.ipc.codex_runtime import CodexRuntime

        rt = CodexRuntime()
        event = rt.parse_output("plain text line")
        assert event is not None
        assert event.type == "content"
        assert event.text == "plain text line"

    def test_parse_output_delegates_to_stateful_parser(self) -> None:
        """The runtime owns one CodexStreamParser instance, so thread state persists across calls."""
        import json

        from sova.ipc.codex_runtime import CodexRuntime

        rt = CodexRuntime()
        rt.parse_output(json.dumps({"type": "thread.started", "thread_id": "thread-abc"}))
        event = rt.parse_output(json.dumps({"type": "turn.completed", "usage": {}}))

        assert event is not None
        assert event.type == "result"
        assert event.result is not None
        assert event.result.session_id == "thread-abc"

    def test_create_stream_parser_returns_codex_stream_parser(self) -> None:
        from sova.ipc.codex import CodexStreamParser
        from sova.ipc.codex_runtime import CodexRuntime

        rt = CodexRuntime()
        parser = rt.create_stream_parser()
        assert isinstance(parser, CodexStreamParser)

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

    def test_metered_result_without_a_priced_model_records_unknown(self) -> None:
        """No codex.model and no model in the stream: no price entry, so the recorded result is $0 UNKNOWN."""
        from sova.ipc.codex_runtime import CodexRuntime
        from sova.llm.models import CostSource

        parser = _codex_parser_for_api_key(CodexRuntime(), None)
        event = parser.parse_line('{"type": "turn.completed", "usage": {"input_tokens": 10, "output_tokens": 5}}')
        assert event is not None and event.result is not None
        assert (event.result.cost_usd, event.result.cost_source) == (Decimal("0"), CostSource.UNKNOWN)

    @pytest.mark.parametrize("api_key", [None, "sk-codex-sentinel"], ids=["undeclared", "api-key"])
    def test_metered_result_on_a_priced_model_records_an_estimate(self, api_key: str | None) -> None:
        """A priced codex.model (the stream names none) gives each result a non-zero ESTIMATED cost."""
        import sys
        import types

        from sova.config.models import CodexConfig
        from sova.ipc.codex_runtime import CodexRuntime
        from sova.llm.models import CostSource

        litellm = types.ModuleType("litellm")
        litellm.model_cost = {"gpt-6.1-sol": {"input_cost_per_token": 2e-06, "output_cost_per_token": 1e-05}}  # type: ignore[attr-defined]
        parser = _codex_parser_for_api_key(CodexRuntime(config=CodexConfig(model="gpt-6.1-sol")), api_key)
        with patch.dict(sys.modules, {"litellm": litellm}):
            event = parser.parse_line('{"type": "turn.completed", "usage": {"input_tokens": 10, "output_tokens": 5}}')
        assert event is not None and event.result is not None
        assert (event.result.cost_usd, event.result.cost_source) == (Decimal("0.000070"), CostSource.ESTIMATED)

    def test_create_stream_parser_reports_subscription_when_declared(self) -> None:
        """Only an explicit codex.billing_mode = "subscription" promotes cost_source to
        SUBSCRIPTION; SOVA cannot infer it from auth state alone."""
        from sova.config.models import CodexConfig
        from sova.ipc.codex_runtime import CodexRuntime
        from sova.llm.models import CostSource

        rt = CodexRuntime(config=CodexConfig(billing_mode="subscription"))
        parser = _codex_parser_for_api_key(rt, None)
        event = parser.parse_line('{"type": "turn.completed", "usage": {"input_tokens": 10, "output_tokens": 5}}')
        assert event is not None
        assert event.result is not None
        assert event.result.cost_source == CostSource.SUBSCRIPTION
        assert event.result.cost_usd == Decimal("0")

    def test_create_stream_parser_resolves_estimated_with_api_key(self) -> None:
        """A configured CODEX_API_KEY means metered billing, not a flat subscription,
        so the spawn is ESTIMATED even when codex.billing_mode = "subscription" is
        also declared: the env var always wins over the declared billing mode."""
        from sova.config.models import CodexConfig
        from sova.ipc.codex_runtime import CodexRuntime
        from sova.llm.models import CostSource

        rt = CodexRuntime(config=CodexConfig(billing_mode="subscription"))
        parser = _codex_parser_for_api_key(rt, "sk-codex-sentinel")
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

    def test_create_stream_parser_leaves_model_empty_when_unconfigured(self) -> None:
        """An unset codex.model means the CLI picked its own default, which SOVA cannot
        name: the result must stay empty rather than invent one."""
        from sova.ipc.codex_runtime import CodexRuntime

        parser = CodexRuntime().create_stream_parser()
        event = parser.parse_line('{"type": "turn.completed", "usage": {}}')
        assert event is not None
        assert event.result is not None
        assert event.result.model == ""

    def test_create_stream_parser_reflects_auth_mode_switch_between_calls(self) -> None:
        """Each create_stream_parser() call must reflect that moment's own auth mode,
        never a value cached from an earlier call on the same runtime instance."""
        from sova.config.models import CodexConfig
        from sova.ipc.codex_runtime import CodexRuntime
        from sova.llm.models import CostSource

        rt = CodexRuntime(config=CodexConfig(billing_mode="subscription"))
        metered_parser = _codex_parser_for_api_key(rt, "sk-codex-sentinel")
        subscription_parser = _codex_parser_for_api_key(rt, None)

        assert metered_parser.cost_source == CostSource.ESTIMATED
        assert subscription_parser.cost_source == CostSource.SUBSCRIPTION

    def test_stream_reader_drain_timeout_reads_codex_config(self) -> None:
        """The dashboard's drain bound comes from CodexConfig, resolved via the runtime, not a
        config lookup at finalize time.
        """
        from sova.config.models import CodexConfig
        from sova.ipc.codex_runtime import CodexRuntime

        rt = CodexRuntime(config=CodexConfig(reader_drain_timeout=42.0))
        assert rt.stream_reader_drain_timeout() == 42.0

    def test_create_stream_parser_returns_a_fresh_instance_each_call(self) -> None:
        """A new instance per spawn, never the runtime's own shared ``_parser``.

        This is what makes concurrent Codex agents safe: each spawn gets an
        isolated parser rather than sharing the runtime singleton's state.
        """
        from sova.ipc.codex_runtime import CodexRuntime

        rt = CodexRuntime()
        first = rt.create_stream_parser()
        second = rt.create_stream_parser()

        assert first is not second
        assert first is not rt._parser
        assert second is not rt._parser

    def test_create_stream_parser_instances_do_not_share_state(self) -> None:
        """Two spawns' parsers must not leak thread id or terminal latch into each other."""
        import json

        from sova.ipc.codex_runtime import CodexRuntime

        rt = CodexRuntime()
        parser_a = rt.create_stream_parser()
        parser_b = rt.create_stream_parser()

        parser_a.parse_line(json.dumps({"type": "thread.started", "thread_id": "thread-a"}))
        event_a = parser_a.parse_line(json.dumps({"type": "turn.completed", "usage": {}}))

        event_b = parser_b.parse_line(json.dumps({"type": "turn.completed", "usage": {}}))

        assert event_a is not None and event_a.result is not None
        assert event_a.result.session_id == "thread-a"
        assert event_b is not None and event_b.result is not None
        assert event_b.result.session_id == ""

    def test_parse_output_empty(self) -> None:
        from sova.ipc.codex_runtime import CodexRuntime

        rt = CodexRuntime()
        assert rt.parse_output("") is None
        assert rt.parse_output("   ") is None

    async def test_check_available_found(self) -> None:
        from sova.ipc.codex_runtime import CodexRuntime

        rt = CodexRuntime()
        mock_proc = AsyncMock()
        mock_proc.communicate = AsyncMock(return_value=(b"codex-cli 0.20.0\n", b""))
        mock_proc.returncode = 0

        with (
            patch("sova.ipc.runtime.shutil.which", return_value="/usr/bin/codex"),
            patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=mock_proc),
        ):
            ok, detail = await rt.check_available()

        assert ok is True
        assert "0.20.0" in detail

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

    async def test_check_available_missing_cli_never_probes_auth(self) -> None:
        """A missing CLI must return the install hint without attempting the login probe."""
        from sova.ipc.codex_runtime import CodexRuntime

        rt = CodexRuntime()
        with (
            patch("sova.ipc.runtime.shutil.which", return_value=None),
            patch("sova.ipc.runtime.asyncio.create_subprocess_exec") as mock_exec,
            patch("sova.ipc.codex_runtime.run") as mock_run,
        ):
            ok, detail = await rt.check_available()

        assert ok is False
        assert "install" in detail
        mock_exec.assert_not_called()
        mock_run.assert_not_called()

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

    async def test_list_available_models_authenticated_no_configured_model(self) -> None:
        """An empty codex.model means "the CLI's own default", which SOVA cannot name.

        Reachable, with no model ID to report: an empty list, not unavailable.
        """
        from sova.ipc.codex_runtime import CodexRuntime

        rt = CodexRuntime()
        probe = ShellResult(returncode=0, stdout="Logged in via ChatGPT session.\n", stderr="")

        with (
            patch("sova.ipc.runtime.shutil.which", return_value="/usr/bin/codex"),
            patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=self._version_proc()),
            patch("sova.ipc.codex_runtime.run", return_value=probe),
        ):
            result = await rt.list_available_models()

        assert result == []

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

    async def test_list_available_models_not_installed(self) -> None:
        from sova.ipc.codex_runtime import CodexRuntime

        rt = CodexRuntime()
        with patch("sova.ipc.runtime.shutil.which", return_value=None):
            result = await rt.list_available_models()

        assert result is None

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

    async def test_check_available_auth_probe_oserror_fails_open(self) -> None:
        """An auth probe that cannot spawn must not block an otherwise working CLI."""
        from sova.ipc.codex_runtime import CodexRuntime

        rt = CodexRuntime()

        with (
            patch("sova.ipc.runtime.shutil.which", return_value="/usr/bin/codex"),
            patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=self._version_proc()),
            patch("sova.ipc.codex_runtime.run", side_effect=OSError("exec format error")),
        ):
            ok, detail = await rt.check_available()

        assert ok is True
        assert "unknown" in detail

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

    async def test_spawn_injects_codex_api_key_scoped_to_this_process(self, tmp_path: Path) -> None:
        """CODEX_API_KEY must reach the Codex child even though SCRUBBED_VARS strips it by default."""
        from sova.ipc.codex_runtime import CodexRuntime

        mock_proc = AsyncMock()
        mock_proc.pid = 62
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()

        rt = CodexRuntime()
        with (
            patch.dict(os.environ, {"CODEX_API_KEY": "sk-codex-sentinel"}, clear=False),
            patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=mock_proc) as mock_exec,
        ):
            await rt.spawn("do the task", tmp_path)

        child_env = mock_exec.call_args.kwargs["env"]
        assert child_env["CODEX_API_KEY"] == "sk-codex-sentinel"
        args = mock_exec.call_args[0]
        assert "sk-codex-sentinel" not in args

    async def test_spawn_strips_anthropic_api_key_from_codex_child(self, tmp_path: Path) -> None:
        """A key meant for Claude Code must not leak into an unrelated Codex child."""
        from sova.ipc.codex_runtime import CodexRuntime

        mock_proc = AsyncMock()
        mock_proc.pid = 63
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()

        rt = CodexRuntime()
        with (
            patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-ant-sentinel"}, clear=False),
            patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=mock_proc) as mock_exec,
        ):
            await rt.spawn("do the task", tmp_path)

        child_env = mock_exec.call_args.kwargs["env"]
        assert "ANTHROPIC_API_KEY" not in child_env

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

    async def test_spawn_omits_key_when_caller_env_excludes_it(self, tmp_path: Path) -> None:
        """A caller that deliberately built an env without the key must not get the server's."""
        from sova.ipc.codex_runtime import CodexRuntime

        mock_proc = AsyncMock()
        mock_proc.pid = 68
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()

        rt = CodexRuntime()
        with (
            patch.dict(os.environ, {"CODEX_API_KEY": "sk-server-key"}, clear=False),
            patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=mock_proc) as mock_exec,
        ):
            await rt.spawn("do the task", tmp_path, env={"PATH": "/bin"})

        child_env = mock_exec.call_args.kwargs["env"]
        assert "CODEX_API_KEY" not in child_env

    async def test_spawn_treats_blank_api_key_as_absent(self, tmp_path: Path) -> None:
        from sova.ipc.codex_runtime import CodexRuntime

        mock_proc = AsyncMock()
        mock_proc.pid = 69
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()

        rt = CodexRuntime()
        with (
            patch.dict(os.environ, {"CODEX_API_KEY": "   "}, clear=False),
            patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=mock_proc) as mock_exec,
        ):
            await rt.spawn("do the task", tmp_path)

        child_env = mock_exec.call_args.kwargs["env"]
        assert "CODEX_API_KEY" not in child_env

    async def test_spawn_without_codex_api_key_omits_it(self, tmp_path: Path) -> None:
        from sova.ipc.codex_runtime import CodexRuntime

        mock_proc = AsyncMock()
        mock_proc.pid = 64
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()

        rt = CodexRuntime()
        with (
            patch.dict(os.environ, {}, clear=False),
            patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=mock_proc) as mock_exec,
        ):
            os.environ.pop("CODEX_API_KEY", None)
            await rt.spawn("do the task", tmp_path)

        child_env = mock_exec.call_args.kwargs["env"]
        assert "CODEX_API_KEY" not in child_env

    async def test_claude_code_and_aider_never_receive_codex_api_key(self, tmp_path: Path) -> None:
        """CODEX_API_KEY is Codex-only; other runtimes must never see it."""
        from sova.ipc.runtime import AiderRuntime, ClaudeCodeRuntime

        for runtime_cls in (ClaudeCodeRuntime, AiderRuntime):
            mock_proc = AsyncMock()
            mock_proc.pid = 65
            mock_proc.returncode = None
            mock_proc.stdout = AsyncMock()
            mock_proc.stderr = AsyncMock()
            mock_proc.stdin = _stdin_mock()

            rt = runtime_cls()
            with (
                patch.dict(os.environ, {"CODEX_API_KEY": "sk-codex-sentinel"}, clear=False),
                patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=mock_proc) as mock_exec,
            ):
                await rt.spawn("do the task", tmp_path)

            child_env = mock_exec.call_args.kwargs["env"]
            assert "CODEX_API_KEY" not in child_env

    async def test_spawn_never_logs_codex_api_key(self, tmp_path: Path) -> None:
        from sova.ipc.codex_runtime import CodexRuntime

        mock_proc = AsyncMock()
        mock_proc.pid = 66
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()

        rt = CodexRuntime()
        with (
            patch.dict(os.environ, {"CODEX_API_KEY": "sk-codex-sentinel"}, clear=False),
            patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=mock_proc),
            patch("sova.ipc.codex_runtime.log") as mock_log,
        ):
            await rt.spawn("do the task", tmp_path)

        for call in mock_log.mock_calls:
            assert "sk-codex-sentinel" not in str(call)

    async def test_spawn_with_fallback_model_logs_warning_without_prompt(self, tmp_path: Path) -> None:
        from sova.ipc.codex_runtime import CodexRuntime

        mock_proc = AsyncMock()
        mock_proc.pid = 58
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()

        rt = CodexRuntime()
        with (
            patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=mock_proc),
            patch("sova.ipc.codex_runtime.log") as mock_log,
        ):
            ap = await rt.spawn("secret prompt text", tmp_path, fallback_model="gpt-5-mini")

        assert ap.pid == 58
        mock_log.warning.assert_called_once()
        assert mock_log.warning.call_args[0][0] == "codex.fallback_model_not_supported"
        assert "secret prompt text" not in str(mock_log.warning.call_args)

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

    async def test_spawn_with_both_unsupported_inputs_warns_twice_when_opted_in(self, tmp_path: Path) -> None:
        from decimal import Decimal

        from sova.config.models import CodexConfig
        from sova.ipc.codex_runtime import CodexRuntime

        mock_proc = AsyncMock()
        mock_proc.pid = 60
        mock_proc.returncode = None
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()

        rt = CodexRuntime(config=CodexConfig(allow_unenforced_budget=True))
        with (
            patch("sova.ipc.runtime.asyncio.create_subprocess_exec", return_value=mock_proc),
            patch("sova.ipc.codex_runtime.log") as mock_log,
        ):
            await rt.spawn(
                "test",
                tmp_path,
                fallback_model="gpt-5-mini",
                max_budget_usd=Decimal("5.00"),
            )

        assert mock_log.warning.call_count == 2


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

    async def test_returns_false_on_timeout(self) -> None:
        from sova.ipc.codex_runtime import _probe_codex_stdin_prompt_support

        probe = ShellResult(returncode=-1, stdout="", stderr="Command timed out after 5.0s", timed_out=True)
        with patch("sova.ipc.codex_runtime.run", return_value=probe):
            assert await _probe_codex_stdin_prompt_support() is False

    async def test_never_logs_help_text_verbatim_at_info_level(self) -> None:
        """Probe outcomes are debug-only noise; must never surface at info/warning."""
        from sova.ipc.codex_runtime import _probe_codex_stdin_prompt_support

        with (
            patch("sova.ipc.codex_runtime.run", side_effect=OSError("boom")),
            patch("sova.ipc.codex_runtime.log") as mock_log,
        ):
            await _probe_codex_stdin_prompt_support()

        mock_log.info.assert_not_called()
        mock_log.warning.assert_not_called()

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

    async def test_spawn_raises_when_probe_is_ambiguous(self, tmp_path: Path) -> None:
        """An ambiguous probe must surface as an explicit spawn error, never
        a silent fallback to argv delivery."""
        from sova.ipc.codex_runtime import CodexRuntime, CodexStdinProbeAmbiguousError

        rt = CodexRuntime()
        with patch(
            "sova.ipc.codex_runtime._probe_codex_stdin_prompt_support",
            AsyncMock(side_effect=CodexStdinProbeAmbiguousError("no PROMPT line found")),
        ):
            with pytest.raises(CodexStdinProbeAmbiguousError):
                await rt.spawn("fix the bug", tmp_path)

    async def test_resolve_stdin_capable_caches_ambiguous_error(self) -> None:
        """An ambiguous outcome must be cached like a definite True/False,
        so the probe subprocess runs at most once per instance even when
        every spawn would otherwise re-probe and re-raise."""
        from sova.ipc.codex_runtime import CodexRuntime, CodexStdinProbeAmbiguousError

        rt = CodexRuntime()
        probe = AsyncMock(side_effect=CodexStdinProbeAmbiguousError("no PROMPT line found"))
        with patch("sova.ipc.codex_runtime._probe_codex_stdin_prompt_support", probe):
            with pytest.raises(CodexStdinProbeAmbiguousError):
                await rt._resolve_stdin_capable()
            with pytest.raises(CodexStdinProbeAmbiguousError):
                await rt._resolve_stdin_capable()

        assert probe.call_count == 1


class TestClaudeCodeParseEdgeCases:
    def test_parse_output_unknown_event_type(self) -> None:
        import json

        from sova.ipc.runtime import ClaudeCodeRuntime

        rt = ClaudeCodeRuntime()
        line = json.dumps({"type": "system", "data": "info"})
        assert rt.parse_output(line) is None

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

    def test_parse_output_result_populates_llm_result(self) -> None:
        """Result events should populate StreamEvent.result with LLMResult."""
        import json

        from sova.ipc.runtime import ClaudeCodeRuntime

        rt = ClaudeCodeRuntime()
        line = json.dumps(
            {
                "type": "result",
                "result": "done",
                "total_cost_usd": 0.05,
                "model": "opus",
                "usage": {"input_tokens": 100, "output_tokens": 50},
                "session_id": "abc123",
            }
        )
        event = rt.parse_output(line)
        assert event is not None
        assert event.type == "result"
        assert event.text == "done"
        assert event.result is not None
        assert event.result.model == "opus"
        assert event.result.input_tokens == 100
        assert event.result.output_tokens == 50
        assert event.result.session_id == "abc123"

    def test_parse_output_result_uses_modelUsage_and_cache_input_tokens(self) -> None:
        """Result events should read the CLI's actual field names, not stale ones."""
        import json

        from sova.ipc.runtime import ClaudeCodeRuntime

        rt = ClaudeCodeRuntime()
        line = json.dumps(
            {
                "type": "result",
                "result": "done",
                "total_cost_usd": 0.05,
                "usage": {
                    "input_tokens": 100,
                    "output_tokens": 50,
                    "cache_read_input_tokens": 90000,
                    "cache_creation_input_tokens": 12000,
                },
                "modelUsage": {"claude-sonnet-4-5": {"costUSD": 0.05}},
                "session_id": "abc123",
            }
        )
        event = rt.parse_output(line)
        assert event is not None
        assert event.result is not None
        assert event.result.model == "claude-sonnet-4-5"
        assert event.result.cache_read_tokens == 90000
        assert event.result.cache_creation_tokens == 12000
        from sova.llm.models import CostSource

        assert event.result.cost_source == CostSource.PRICED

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
    async def test_crash_exit(self) -> None:
        proc = self.MockAgentProcess(exit_code=130)
        code, classification = await proc.wait_classified()
        assert code == 130
        assert classification == self.ExitClassification.CRASH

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
    async def test_empty_stdout(self) -> None:
        proc = self.MockAgentProcess()
        lines = [line async for line in proc.stdout_lines()]
        assert lines == []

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

    @pytest.mark.asyncio
    async def test_custom_pid(self) -> None:
        proc = self.MockAgentProcess(pid=12345)
        assert proc.pid == 12345


# ---------------------------------------------------------------------------
# MockRuntime
# ---------------------------------------------------------------------------


class TestMockRuntime:
    from sova.ipc.runtime import create_runtime
    from sova.ipc.testing import MockRuntime

    @pytest.mark.asyncio
    async def test_spawn_and_track(self, tmp_path: Path) -> None:
        rt = self.MockRuntime(stdout_lines=["hello"], exit_code=0)
        assert rt.name == "mock"
        assert rt.last_prompt is None
        assert rt.spawned_processes == []

        proc = await rt.spawn("do stuff", str(tmp_path))
        assert rt.last_prompt == "do stuff"
        assert len(rt.spawned_processes) == 1
        assert rt.spawned_processes[0] is proc

        lines = [line async for line in proc.stdout_lines()]
        assert lines == ["hello"]
        code = await proc.wait()
        assert code == 0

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

    def test_marker_scrubs_hostile_env(self) -> None:
        from sova.ipc.runtime import _inject_agent_marker

        hostile = {
            "PATH": "/usr/bin",
            "CLAUDE_CODE_USE_VERTEX": "1",
            "ANTHROPIC_VERTEX_PROJECT_ID": "leaked-project",
            "CLAUDE_CODE_SESSION_ID": "parent-session",
        }
        with patch("sova.ipc.runtime.configured_passthrough", return_value=()):
            result = _inject_agent_marker(hostile)

        assert result["SOVA_AGENT_RUN"] == "1"
        assert result["PATH"] == "/usr/bin"
        for leaked in ("CLAUDE_CODE_USE_VERTEX", "ANTHROPIC_VERTEX_PROJECT_ID", "CLAUDE_CODE_SESSION_ID"):
            assert leaked not in result

    def test_marker_scrubs_process_env_when_none(self) -> None:
        from sova.ipc.runtime import _inject_agent_marker

        with (
            patch.dict(os.environ, {"CLAUDE_CODE_USE_VERTEX": "1"}, clear=False),
            patch("sova.ipc.runtime.configured_passthrough", return_value=()),
        ):
            result = _inject_agent_marker(None)

        assert "CLAUDE_CODE_USE_VERTEX" not in result
        assert result["SOVA_AGENT_RUN"] == "1"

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

    def test_marker_passthrough_cannot_readmit_credentials(self) -> None:
        """A deployment naming OPENAI_API_KEY/CODEX_API_KEY in agent.env_passthrough
        must not re-leak them: that escape hatch is for provider-routing vars only."""
        from sova.ipc.runtime import _inject_agent_marker

        hostile = {"OPENAI_API_KEY": "sk-openai-secret", "CODEX_API_KEY": "sk-codex-secret", "PATH": "/bin"}
        with patch("sova.ipc.runtime.configured_passthrough", return_value=("OPENAI_API_KEY", "CODEX_API_KEY")):
            result = _inject_agent_marker(hostile)

        assert "OPENAI_API_KEY" not in result
        assert "CODEX_API_KEY" not in result
        assert result["PATH"] == "/bin"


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

    @pytest.mark.parametrize(
        "output",
        [
            # The phrase "not logged in" contains "logged in", so the negative scan must run first.
            pytest.param("Not logged in. Run codex login.", id="negative-phrase-wins-over-positive-substring"),
            # The negative scan runs first, so "No API key configured" is never read as configured.
            pytest.param("No API key configured.", id="no-api-key-configured"),
        ],
    )
    def test_negative_wording_is_logged_out(self, output: str) -> None:
        from sova.ipc.codex_runtime import _interpret_codex_auth_probe

        assert _interpret_codex_auth_probe(output)[0] is False

    def test_a_prefixed_no_api_key_line_is_never_read_as_configured(self) -> None:
        """A mid-line "No API key configured" is not the positive status line, whatever prefix codex adds."""
        from sova.ipc.codex_runtime import _interpret_codex_auth_probe

        for text in ("Error: No API key configured", "Status: no API key configured"):
            assert _interpret_codex_auth_probe(text)[0] is not True

    def test_chatgpt_login_mentioning_an_api_key_is_still_authenticated(self) -> None:
        """Only a status line that starts with the codex wording is a logout, not any mention of it."""
        from sova.ipc.codex_runtime import _interpret_codex_auth_probe

        text = "Logged in using ChatGPT\nNote: no API key is set; proxy not configured."
        assert _interpret_codex_auth_probe(text)[0] is True


class TestRuntimeRegistry:
    """The registry maps every name to a factory taking the Codex config, so no entry is a placeholder."""

    def test_every_entry_builds_an_agent_runtime(self) -> None:
        from sova.ipc.runtime import _RUNTIMES, AgentRuntime

        for name, factory in _RUNTIMES.items():
            assert isinstance(factory(None), AgentRuntime), name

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
