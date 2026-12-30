"""agent output: step progress, output service, stream parsing and readers.

Split from tests/test_dashboard.py; see docs/testing-guidelines.md, "Test File Layout".
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from sova.db.models import TaskRun

# Uses the shared per-worker in-memory DB, emptied before each test
# (see ``tests/conftest.py:reset_db_rows``). A test here that leaves a
# background task touching the DB when its event loop closes (the real
# ``start_agent()`` calls in ``TestDuplicateAgentPrevention``) can invalidate the
# shared connection; the next test's sweep recreates the schema.
pytestmark = pytest.mark.usefixtures("reset_db_rows")


class TestStepProgress:
    """Tests for get_step_progress pipeline variant detection."""

    @pytest.mark.parametrize(
        ("step", "kwargs", "variant", "step_index", "total_steps"),
        [
            pytest.param(
                None,
                {"role": "developer", "pr_number": 147},
                "address_review",
                0,
                12,
                id="none-step-with-pr-number-is-address-review",
            ),
            pytest.param(None, {"role": "command:integrate-pr"}, "command", 0, 1, id="command-role-is-command"),
            pytest.param(None, {"role": "reviewer"}, "command", 0, 1, id="reviewer-role-is-command"),
            pytest.param("capture_baseline", {}, "developer", 3, 21, id="capture-baseline-in-developer-pipeline"),
            pytest.param("ensure_worktree", {}, "address_review", 0, 12, id="ensure-worktree-in-address-review"),
        ],
    )
    async def test_variant_index_and_total(
        self, step: str | None, kwargs: dict[str, object], variant: str, step_index: int, total_steps: int
    ) -> None:
        from sova.runs.progress import get_step_progress

        result = await get_step_progress(step, **kwargs)
        assert result["pipeline_variant"] == variant
        assert result["step_index"] == step_index
        assert result["total_steps"] == total_steps

    async def test_configured_pipeline_overrides_builtin(self, tmp_path: Path) -> None:
        """A [pipelines] override in sova.toml drives the progress bar, not the built-in list."""
        from sova.runs import progress as agent_progress

        (tmp_path / "sova.toml").write_text('[pipelines]\ndeveloper = ["sync", "develop", "commit", "push"]\n')
        agent_progress._pipeline_cache.clear()
        try:
            result = await agent_progress.get_step_progress("commit", role="developer", project_dir=tmp_path)
            assert result["steps"] == ["sync", "develop", "commit", "push"]
            assert result["step_index"] == 2
            assert result["total_steps"] == 4
        finally:
            agent_progress._pipeline_cache.clear()

    async def test_unreadable_config_falls_back_to_builtin_pipeline(self, tmp_path: Path) -> None:
        """A broken sova.toml must not break the run listing."""
        from sova.runs import progress as agent_progress

        (tmp_path / "sova.toml").write_text("[pipelines\nnot valid toml")
        agent_progress._pipeline_cache.clear()
        try:
            result = await agent_progress.get_step_progress("develop", role="developer", project_dir=tmp_path)
            assert result["steps"] == agent_progress.DEVELOPER_PIPELINE
        finally:
            agent_progress._pipeline_cache.clear()

    async def test_researcher_role_unaffected_by_command_check(self) -> None:
        from sova.runs.progress import get_step_progress

        result = await get_step_progress(None, role="researcher")
        assert result["pipeline_variant"] == "researcher"

    async def test_planner_role_returns_planner_variant(self) -> None:
        from sova.runs.progress import get_step_progress

        result = await get_step_progress(None, role="planner")
        assert result["pipeline_variant"] == "planner"
        assert result["total_steps"] == 3


# ---------------------------------------------------------------------------
# Output service: OutputWriter and read_lines
# ---------------------------------------------------------------------------


class TestOutputService:
    """Tests for the DB-backed output persistence layer."""

    async def _create_run(self, session: AsyncSession, run_id: int) -> None:
        """Create a TaskRun record for FK constraint."""
        async with session.begin():
            session.add(TaskRun(id=run_id, role="developer", status="running"))

    @pytest.mark.asyncio
    async def test_flush_threshold(self, session, tmp_path: Path) -> None:
        from sova.core.output import OutputWriter

        await self._create_run(session, 4)
        writer = OutputWriter(tmp_path / "fake", run_id=4, flush_threshold=3)
        writer.write_line("A")
        writer.write_line("B")
        assert not writer.should_flush()
        writer.write_line("C")
        assert writer.should_flush()
        await writer.close()

    @pytest.mark.asyncio
    async def test_closed_writer_ignores_writes(self, session, tmp_path: Path) -> None:
        from sova.core.output import OutputWriter, read_lines

        await self._create_run(session, 5)
        writer = OutputWriter(tmp_path / "fake", run_id=5)
        writer.write_line("Before close")
        await writer.close()
        writer.write_line("After close")

        lines, _times, total = await read_lines(tmp_path / "fake", run_id=5)
        assert total == 1
        assert lines == ["Before close"]

    @pytest.mark.asyncio
    async def test_new_writer_continues_after_the_stored_maximum(self, session, tmp_path: Path) -> None:
        from sova.core.output import OutputWriter, read_lines

        await self._create_run(session, 8)
        first = OutputWriter(tmp_path / "fake", run_id=8)
        first.write_line("one")
        first.write_line("two")
        await first.close()
        resumed = OutputWriter(tmp_path / "fake", run_id=8)
        resumed.write_line("three")
        await resumed.close()

        lines, _times, total = await read_lines(tmp_path / "fake", run_id=8, since=2)
        assert (lines, total) == (["three"], 3)

    @pytest.mark.asyncio
    async def test_cleanup_old_output(self, session, tmp_path: Path) -> None:
        from sova.core.output import OutputWriter, cleanup_old_output, read_lines

        async with session.begin():
            session.add(
                TaskRun(
                    id=100,
                    role="developer",
                    status="done",
                    ended_at=datetime.now(timezone.utc) - timedelta(days=60),
                )
            )

        writer = OutputWriter(tmp_path / "fake", run_id=100)
        writer.write_line("old output")
        await writer.close()

        deleted = await cleanup_old_output(tmp_path / "fake", retention_days=30)
        assert deleted == 1

        lines, _times, total = await read_lines(tmp_path / "fake", run_id=100)
        assert total == 0

    @pytest.mark.asyncio
    async def test_cleanup_preserves_recent_output(self, session, tmp_path: Path) -> None:
        from sova.core.output import OutputWriter, cleanup_old_output, read_lines

        async with session.begin():
            session.add(
                TaskRun(
                    id=101,
                    role="developer",
                    status="done",
                    ended_at=datetime.now(timezone.utc) - timedelta(days=5),
                )
            )

        writer = OutputWriter(tmp_path / "fake", run_id=101)
        writer.write_line("recent output")
        await writer.close()

        deleted = await cleanup_old_output(tmp_path / "fake", retention_days=30)
        assert deleted == 0

        lines, _times, total = await read_lines(tmp_path / "fake", run_id=101)
        assert total == 1

    @pytest.mark.asyncio
    async def test_step_cleanup_prunes_only_old_finished_runs_in_batches(self, session, tmp_path: Path) -> None:
        from sqlalchemy import select

        from sova.core.output import cleanup_old_step_executions
        from sova.db.models import StepExecution

        old = datetime.now(timezone.utc) - timedelta(days=60)
        runs = {
            200: ("done", old),
            201: ("failed", old),
            202: ("done", datetime.now(timezone.utc) - timedelta(days=5)),
            203: ("paused", old),
            204: ("awaiting_approval", old),
            205: ("running", None),
        }
        async with session.begin():
            for run_id, (status, ended_at) in runs.items():
                session.add(TaskRun(id=run_id, role="developer", status=status, ended_at=ended_at))
                session.add_all(
                    StepExecution(task_run_id=run_id, step_name=name, status="done") for name in ("sync", "develop")
                )

        deleted = await cleanup_old_step_executions(tmp_path / "fake", retention_days=30, batch_size=3)

        assert deleted == 4
        kept = (await session.execute(select(StepExecution.task_run_id))).scalars().all()
        assert sorted(set(kept)) == [202, 203, 204, 205]

    @pytest.mark.asyncio
    async def test_step_cleanup_pages_runs_and_records_their_completed_steps(self, session, tmp_path: Path) -> None:
        """One run per batch still reaches every run, and a resume of a pruned run skips the steps it finished."""
        from sova.cli.commands.run import _load_checkpoint
        from sova.core.output import PRUNED_COMPLETED_STEPS_KEY, cleanup_old_step_executions
        from sova.db.models import StepExecution

        old = datetime.now(timezone.utc) - timedelta(days=60)
        async with session.begin():
            session.add(TaskRun(id=210, role="developer", status="failed", ended_at=old, assessment_json={"x": 1}))
            session.add(TaskRun(id=211, role="developer", status="done", ended_at=old))
            session.add(TaskRun(id=212, role="developer", status="stopped", ended_at=old))
            # An interrupted run is resumable from the Agents page banner (only within 24 hours): an old one is
            # pruned like any finished run, and its resume still skips what it completed.
            session.add(TaskRun(id=213, role="developer", status="interrupted", ended_at=old))
            session.add_all(
                [
                    StepExecution(task_run_id=210, step_name="sync", status="done"),
                    StepExecution(task_run_id=210, step_name="develop", status="passed"),
                    StepExecution(task_run_id=210, step_name="commit", status="failed"),
                    StepExecution(task_run_id=211, step_name="sync", status="done"),
                    StepExecution(task_run_id=212, step_name="sync", status="failed"),
                    StepExecution(task_run_id=213, step_name="sync", status="done"),
                    StepExecution(task_run_id=213, step_name="develop", status="done"),
                    StepExecution(task_run_id=213, step_name="commit", status="running"),
                ]
            )

        assert await cleanup_old_step_executions(tmp_path / "fake", retention_days=30, batch_size=1) == 8

        session.expire_all()
        assert (await session.get(TaskRun, 210)).assessment_json == {
            "x": 1,
            PRUNED_COMPLETED_STEPS_KEY: ["develop", "sync"],
        }
        assert (await session.get(TaskRun, 211)).assessment_json == {PRUNED_COMPLETED_STEPS_KEY: ["sync"]}
        assert PRUNED_COMPLETED_STEPS_KEY not in ((await session.get(TaskRun, 212)).assessment_json or {})
        assert (await _load_checkpoint(210, ""))["completed_steps"] == {"sync", "develop"}
        assert (await session.get(TaskRun, 213)).assessment_json == {PRUNED_COMPLETED_STEPS_KEY: ["develop", "sync"]}
        assert (await _load_checkpoint(213, ""))["completed_steps"] == {"sync", "develop"}
        assert await cleanup_old_step_executions(tmp_path / "fake", retention_days=30, batch_size=1) == 0

    @pytest.mark.asyncio
    async def test_step_cleanup_failure_is_not_a_zero_count(self, tmp_path: Path) -> None:
        from unittest.mock import patch

        from sova.core.output import cleanup_old_step_executions

        with patch("sova.core.output.get_session", side_effect=RuntimeError("db down")):
            assert await cleanup_old_step_executions(tmp_path, retention_days=30) is None

    @pytest.mark.asyncio
    async def test_legacy_file_read(self, tmp_path) -> None:
        from sova.core.output import read_lines_from_file

        log_file = tmp_path / "42.log"
        log_file.write_text("line one\nline two\nline three\n")

        lines, times, total = read_lines_from_file(log_file)
        assert total == 3
        assert lines == ["line one", "line two", "line three"]
        assert times == [None, None, None]

        lines, _times, total = read_lines_from_file(log_file, since=1)
        assert total == 3
        assert lines == ["line two", "line three"]

    @pytest.mark.asyncio
    async def test_double_close_is_noop(self, session, tmp_path: Path) -> None:
        from sova.core.output import OutputWriter, read_lines

        await self._create_run(session, 6)
        writer = OutputWriter(tmp_path / "fake", run_id=6)
        writer.write_line("data")
        await writer.close()
        await writer.close()  # second close is a no-op

        lines, _times, total = await read_lines(tmp_path / "fake", run_id=6)
        assert total == 1
        assert lines == ["data"]

    @pytest.mark.asyncio
    async def test_cleanup_old_output_exception(self, tmp_path: Path) -> None:
        from unittest.mock import patch

        from sova.core.output import cleanup_old_output

        with patch("sova.core.output.get_session", side_effect=Exception("db error")):
            deleted = await cleanup_old_output(tmp_path / "fake", retention_days=30)
        assert deleted is None

    @pytest.mark.asyncio
    async def test_read_lines_exception(self, tmp_path: Path) -> None:
        from unittest.mock import patch

        from sova.core.output import read_lines

        with patch("sova.core.output.get_session", side_effect=Exception("db error")):
            lines, _times, total = await read_lines(tmp_path / "fake", run_id=999)
        assert lines == []
        assert total == 0

    def test_legacy_file_read_oserror(self, tmp_path) -> None:
        from unittest.mock import patch

        from sova.core.output import read_lines_from_file

        log_file = tmp_path / "broken.log"
        log_file.write_text("data")
        with patch("builtins.open", side_effect=OSError("permission denied")):
            lines, _times, total = read_lines_from_file(log_file)
        assert lines == []
        assert total == 0


# ---------------------------------------------------------------------------
# Agent Output: stream-json parsing
# ---------------------------------------------------------------------------


class TestBufferLine:
    """_buffer_line() keeps the live buffer, the stream and the stored rows numbered alike."""

    @pytest.mark.asyncio
    async def test_ansi_only_line_changes_nothing_and_publishes_nothing(self) -> None:
        from collections import deque
        from unittest.mock import MagicMock, patch

        from sova.runs.output import _buffer_line
        from sova.runs.pool import AgentState

        agent = MagicMock()
        agent.output_lines = deque()
        agent.output_times = deque()
        agent.output_seq = 0
        agent.buffer = lambda text, stamp: AgentState.buffer(agent, text, stamp)
        agent.run_id = 1
        agent.output_writer = MagicMock()
        agent.output_writer.should_flush.return_value = False
        stream = MagicMock()
        with patch("sova.runs.output.get_output_stream_service", return_value=stream):
            await _buffer_line(agent, "\x1b[2K\x1b[0m\n")
            assert (list(agent.output_lines), agent.output_seq) == ([], 0)
            stream.publish.assert_not_called()
            agent.output_writer.write_line.assert_not_called()

            await _buffer_line(agent, "\x1b[31mred\x1b[0m")
        assert (list(agent.output_lines), agent.output_seq) == (["red"], 1)
        stream.publish.assert_called_once_with(1, "red", agent.output_times[0])
        agent.output_writer.write_line.assert_called_once_with("red")


class TestParseStreamLine:
    """Tests for _parse_stream_line in agent_output.py."""

    def _agent(self):
        from unittest.mock import MagicMock

        a = MagicMock()
        a.last_result_cost = None
        a.stream_parser = None
        return a

    def test_empty_line(self) -> None:
        from sova.runs.output import _parse_stream_line

        assert _parse_stream_line("", self._agent()) == ""
        assert _parse_stream_line("   ", self._agent()) == ""

    def test_plain_text_passthrough(self) -> None:
        from sova.runs.output import _parse_stream_line

        assert _parse_stream_line("not json", self._agent()) == "not json"

    def test_content_block_delta(self) -> None:
        import json

        from sova.runs.output import _parse_stream_line

        line = json.dumps(
            {
                "type": "content_block_delta",
                "delta": {"type": "text_delta", "text": "world"},
            }
        )
        assert _parse_stream_line(line, self._agent()) == "world"

    def test_result_captures_cost(self) -> None:
        import json

        from sova.runs.output import _parse_stream_line

        agent = self._agent()
        line = json.dumps({"type": "result", "total_cost_usd": 1.23})
        result = _parse_stream_line(line, agent)
        assert "$1.23" in result
        assert agent.last_result_cost == 1.23

    def test_unknown_type_returns_empty(self) -> None:
        import json

        from sova.runs.output import _parse_stream_line

        line = json.dumps({"type": "system", "data": {}})
        assert _parse_stream_line(line, self._agent()) == ""


class TestParseStreamLineRuntimeParser:
    """Tests for the agent.stream_parser delegation path in _parse_stream_line (Codex, etc.)."""

    def _agent(self, stream_parser):
        from unittest.mock import MagicMock

        a = MagicMock()
        a.last_result_cost = None
        a.stream_parser = stream_parser
        a.runtime_session_id = None
        a.runtime_model = None
        a.stream_failure = None
        return a

    def test_terminal_failure_sets_stream_failure(self) -> None:
        from decimal import Decimal
        from unittest.mock import MagicMock

        from sova.llm.models import CostSource, LLMResult, StreamEvent
        from sova.runs.output import _parse_stream_line

        parser = MagicMock()
        result = LLMResult(
            text="sandbox denied write access",
            model="",
            cost_usd=Decimal("0"),
            cost_source=CostSource.UNKNOWN,
            session_id="thread-xyz",
            stop_reason="error",
        )
        parser.parse_line.return_value = StreamEvent(type="result", text=result.text, result=result)
        agent = self._agent(parser)

        out = _parse_stream_line("turn.failed line", agent)

        assert agent.stream_failure == "sandbox denied write access"
        assert agent.runtime_session_id == "thread-xyz"
        assert "sandbox denied write access" in out

    def test_successful_result_marker_reports_token_usage(self) -> None:
        from decimal import Decimal
        from unittest.mock import MagicMock

        from sova.llm.models import CostSource, LLMResult, StreamEvent
        from sova.runs.output import _parse_stream_line

        parser = MagicMock()
        result = LLMResult(
            text="done",
            model="",
            cost_usd=Decimal("0"),
            cost_source=CostSource.UNKNOWN,
            input_tokens=1200,
            output_tokens=340,
            stop_reason="end_turn",
        )
        parser.parse_line.return_value = StreamEvent(type="result", text=result.text, result=result)

        out = _parse_stream_line("turn.completed line", self._agent(parser))

        assert out == "\n--- Result [tokens: 1200 in / 340 out] ---"

    def test_successful_result_event_records_model(self) -> None:
        """The runtime-reported model must reach agent.runtime_model, so a later
        cost record can attribute spend to the model that actually ran instead of
        hardcoding the Claude Code default (issue #1128 review)."""
        from decimal import Decimal
        from unittest.mock import MagicMock

        from sova.llm.models import CostSource, LLMResult, StreamEvent
        from sova.runs.output import _parse_stream_line

        parser = MagicMock()
        result = LLMResult(
            text="done",
            model="gpt-5-codex",
            cost_usd=Decimal("0"),
            cost_source=CostSource.UNKNOWN,
            stop_reason="end_turn",
        )
        parser.parse_line.return_value = StreamEvent(type="result", text=result.text, result=result)
        agent = self._agent(parser)

        _parse_stream_line("turn.completed line", agent)

        assert agent.runtime_model == "gpt-5-codex"

    def test_multiple_turns_accumulate_token_usage(self) -> None:
        """A thread that runs several turns reports each turn's own usage, not a
        thread-cumulative total (CodexStreamParser._reset_for_turn lifts the terminal
        latch for exactly this reason), so a second turn.completed must add to the
        running total rather than overwrite the first turn's usage (issue #1128 review)."""
        from sova.ipc.codex import CodexStreamParser
        from sova.runs.output import _parse_stream_line
        from sova.runs.pool import AgentState

        parser = CodexStreamParser(model="")
        agent = AgentState(run_id=1, issue="700", role="developer", process=None, stream_parser=parser)

        _parse_stream_line('{"type": "turn.completed", "usage": {"input_tokens": 10, "output_tokens": 5}}', agent)
        _parse_stream_line('{"type": "turn.started"}', agent)
        _parse_stream_line('{"type": "turn.completed", "usage": {"input_tokens": 7, "output_tokens": 3}}', agent)

        assert agent.last_result_input_tokens == 17
        assert agent.last_result_output_tokens == 8

    def test_an_unpriced_turn_keeps_the_summed_estimate_unknown(self) -> None:
        """Issue #1394: each metered turn adds its own estimate, and one turn on a model with no
        price entry marks the sum unknown even when a priced turn comes after it."""
        import json
        import sys
        import types
        from decimal import Decimal
        from unittest.mock import patch

        from sova.ipc.codex import CodexStreamParser
        from sova.llm.models import CostSource
        from sova.runs.output import _parse_stream_line
        from sova.runs.pool import AgentState

        litellm = types.ModuleType("litellm")
        litellm.model_cost = {  # type: ignore[attr-defined]
            "gpt-6.1-sol": {"input_cost_per_token": 2e-06, "output_cost_per_token": 1e-05}
        }
        parser = CodexStreamParser(cost_source=CostSource.ESTIMATED, model="gpt-6.1-sol")
        agent = AgentState(run_id=1, issue="1394", role="developer", process=None, stream_parser=parser)

        with patch.dict(sys.modules, {"litellm": litellm}):
            for model in ("gpt-unpriced", "gpt-6.1-sol"):
                _parse_stream_line(json.dumps({"type": "turn.started"}), agent)
                usage = {"input_tokens": 1_000_000, "output_tokens": 0}
                _parse_stream_line(json.dumps({"type": "turn.completed", "model": model, "usage": usage}), agent)

        assert Decimal(str(agent.last_result_cost)) == Decimal("2")
        assert agent.last_result_cost_source == CostSource.UNKNOWN


# ---------------------------------------------------------------------------
# Output reader resilience
# ---------------------------------------------------------------------------


class TestReadOutputResilience:
    """_read_output and _read_stderr must log and surface errors instead of dying silently."""

    async def test_read_output_logs_exception_and_writes_error_line(self) -> None:
        """When stdout_lines raises, the error should be logged and written to the output file."""
        from collections import deque
        from unittest.mock import AsyncMock, MagicMock, patch

        from sova.runs.output import _read_output
        from sova.runs.pool import AgentState

        mock_process = AsyncMock()

        async def exploding_lines():
            yield '{"type":"assistant","message":{"content":[{"type":"text","text":"hello"}]}}'
            raise RuntimeError("pipe broken")

        mock_process.stdout_lines = exploding_lines

        mock_writer = MagicMock()
        mock_writer.should_flush.return_value = False
        mock_writer.flush = AsyncMock()
        agent = AgentState(
            run_id=1,
            issue="10",
            role="developer",
            process=mock_process,
            output_writer=mock_writer,
            output_lines=deque(maxlen=5000),
        )

        with patch("sova.runs.output.log") as mock_log:
            await _read_output(agent)

        assert len(agent.output_lines) >= 1
        assert "hello" in agent.output_lines[0]
        assert any("output reader crashed" in line.lower() for line in agent.output_lines)
        mock_log.exception.assert_called_once()
        error_writes = [call for call in mock_writer.write_line.call_args_list if "output reader" in str(call).lower()]
        assert len(error_writes) == 1

    async def test_read_stderr_logs_exception(self) -> None:
        """When stderr_lines raises, the error should be logged."""
        from collections import deque
        from unittest.mock import AsyncMock, MagicMock, patch

        from sova.runs.output import _read_stderr
        from sova.runs.pool import AgentState

        mock_process = AsyncMock()

        async def exploding_stderr():
            yield "some warning"
            raise RuntimeError("stderr pipe broken")

        mock_process.stderr_lines = exploding_stderr

        mock_writer = MagicMock()
        mock_writer.should_flush.return_value = False
        mock_writer.flush = AsyncMock()
        agent = AgentState(
            run_id=2,
            issue="11",
            role="developer",
            process=mock_process,
            output_writer=mock_writer,
            output_lines=deque(maxlen=5000),
        )

        with patch("sova.runs.output.log") as mock_log:
            await _read_stderr(agent)

        mock_log.exception.assert_called_once()


class TestOutputReaderWriteLineFallback:
    """Cover the write_line error path in the output reader crash handler."""

    async def test_write_line_oserror_is_caught(self) -> None:
        """When write_line raises OSError during error handling, it should be caught."""
        from collections import deque
        from unittest.mock import AsyncMock, MagicMock, patch

        from sova.runs.output import _read_output
        from sova.runs.pool import AgentState

        mock_process = AsyncMock()

        async def exploding_stdout():
            yield "line1"
            raise RuntimeError("pipe broken")

        mock_process.stdout_lines = exploding_stdout

        mock_writer = MagicMock()
        mock_writer.should_flush.return_value = False
        mock_writer.flush = AsyncMock()
        # First write_line call succeeds (for "line1"), second fails (for error message)
        mock_writer.write_line.side_effect = [None, OSError("disk full")]

        agent = AgentState(
            run_id=70,
            issue="300",
            role="developer",
            process=mock_process,
            output_writer=mock_writer,
            output_lines=deque(maxlen=5000),
        )

        with patch("sova.runs.output.log") as mock_log:
            await _read_output(agent)

        # Error message should still be in the in-memory deque
        assert any("output reader crashed" in line.lower() for line in agent.output_lines)
        mock_log.exception.assert_called_once()
        mock_log.debug.assert_called_once()


class TestGetOutputBranches:
    """Cover get_output fallback branches in agent_output.py."""

    async def test_endpoint_degrades_to_null_times_when_the_buffers_drifted_apart(self, tmp_path: Path) -> None:
        """A writer that bypassed AgentState.buffer() must not turn the output read into a 500."""
        from collections import deque
        from unittest.mock import MagicMock, patch

        from sova.dashboard.routers.agents import get_agent_output

        agent = MagicMock()
        agent.output_lines = deque(["a", "b", "c"], maxlen=5000)
        agent.output_times = deque([], maxlen=5000)
        agent.output_seq = 3
        mock_pa = MagicMock()
        mock_pa.agents = {203: agent}
        mock_pa.project_dir = tmp_path

        with patch("sova.runs.pool.get_project_agents", return_value=mock_pa):
            body = await get_agent_output(run_id=203, since=1)
        assert body["lines"] == ["b", "c"]
        assert body["times"] == [None, None]

    async def test_endpoint_times_are_null_for_a_line_with_no_recorded_time_among_timed_ones(self) -> None:
        from unittest.mock import MagicMock, patch

        from sova.dashboard.routers.agents import get_agent_output

        stamp = datetime(2026, 11, 1, 12, 0, 0, tzinfo=timezone.utc)
        mock_pa = MagicMock()
        mock_pa.agents = {}
        with (
            patch("sova.runs.pool.get_project_agents", return_value=mock_pa),
            patch("sova.core.output.read_lines", return_value=(["a", "b"], [stamp, None], 2)),
        ):
            body = await get_agent_output(run_id=204, since=0)
        assert body["times"] == [stamp.isoformat(), None]
        assert len(body["times"]) == len(body["lines"])

    async def test_misalignment_is_sticky_and_logged_once(self) -> None:
        """Once the buffers drifted, equal lengths do not bring the times back and the log is not repeated."""
        from collections import deque
        from unittest.mock import MagicMock, patch

        from sova.runs import output as agent_output
        from sova.runs.pool import AgentState

        agent = AgentState.__new__(AgentState)
        agent.output_lines = deque(["a", "b"], maxlen=2)
        agent.output_times = deque([], maxlen=2)
        agent.output_seq = 2
        mock_pa = MagicMock()
        mock_pa.agents = {8: agent}

        with (
            patch("sova.runs.pool.get_project_agents", return_value=mock_pa),
            patch.object(agent_output, "log") as mock_log,
        ):
            _, first = await agent_output.get_output(since=0, run_id=8)
            agent.output_times.extend([datetime(2026, 11, 1, tzinfo=timezone.utc)] * 2)  # equal lengths again
            _, second = await agent_output.get_output(since=0, run_id=8)

        assert first == [None, None]
        assert second == [None, None]
        assert agent.times_misaligned is True
        mock_log.warning.assert_called_once()


class TestReadStderrFlushTrigger:
    """Cover _read_stderr flush threshold path."""

    async def test_stderr_triggers_flush(self) -> None:
        from collections import deque
        from unittest.mock import AsyncMock, MagicMock

        from sova.runs.output import _read_stderr
        from sova.runs.pool import AgentState

        mock_process = AsyncMock()

        async def stderr_lines():
            yield "warning line"

        mock_process.stderr_lines = stderr_lines

        mock_writer = MagicMock()
        mock_writer.should_flush.return_value = True
        mock_writer.flush = AsyncMock()
        agent = AgentState(
            run_id=80,
            issue="400",
            role="developer",
            process=mock_process,
            output_writer=mock_writer,
            output_lines=deque(maxlen=5000),
        )

        await _read_stderr(agent)

        mock_writer.write_line.assert_called_once()
        mock_writer.flush.assert_awaited_once()
        assert any("stderr" in line for line in agent.output_lines)


class TestEngineRunStderrPersistence:
    """A run whose engine persists its output still keeps its process stderr: it is stored at finalization."""

    async def test_stderr_of_a_run_without_a_writer_is_kept_for_finalization(self) -> None:
        from unittest.mock import AsyncMock

        from sova.runs.output import _read_stderr
        from sova.runs.pool import AgentState

        mock_process = AsyncMock()

        async def stderr_lines():
            yield "Traceback (most recent call last):\n"
            yield "   \n"
            yield "ImportError: boom"

        mock_process.stderr_lines = stderr_lines
        agent = AgentState(run_id=81, issue="400", role="developer", process=mock_process)

        await _read_stderr(agent)

        assert list(agent.stderr_tail) == ["[stderr] Traceback (most recent call last):", "[stderr] ImportError: boom"]

    async def test_finalize_appends_stderr_after_the_engines_rows(self, session, tmp_path: Path) -> None:
        from unittest.mock import AsyncMock

        from sova.core.output import OutputWriter, read_lines
        from sova.runs.finalize import _persist_stderr_tail
        from sova.runs.pool import AgentState

        async with session.begin():
            session.add(TaskRun(id=201, role="developer", status="running"))
        project = tmp_path / "fake"
        engine_writer = OutputWriter(project, run_id=201)
        engine_writer.write_line("=== Workflow started ===")
        await engine_writer.close()

        agent = AgentState(run_id=201, issue="1", role="developer", process=AsyncMock(), project_dir=project)
        agent.stderr_tail.extend(["[stderr] Traceback", "[stderr] ImportError: boom"])

        await _persist_stderr_tail(agent, 201)

        lines, _times, total = await read_lines(project, 201)
        assert lines == ["=== Workflow started ===", "[stderr] Traceback", "[stderr] ImportError: boom"]
        assert total == 3


class TestMakeOutputWriter:
    """A run's engine persists its own output, so the dashboard adds a second persisting writer only without one."""

    @pytest.mark.parametrize("role", ["reviewer", "planner", "command:review"])
    def test_other_roles_get_a_writer(self, tmp_path: Path, role: str) -> None:
        from sova.core.output import OutputWriter
        from sova.runs.lifecycle import make_output_writer

        writer = make_output_writer(tmp_path, 7, role)
        assert isinstance(writer, OutputWriter)
        assert writer.run_id == 7


class TestEngineWriterRolesMatchTheEngine:
    """ENGINE_WRITER_ROLES is hand-kept, so a role that gains or loses a WorkflowEngine must change it too."""

    def test_set_equals_the_roles_that_construct_a_workflow_engine(self) -> None:
        import sova.roles
        from sova.runs.lifecycle import ENGINE_WRITER_ROLES

        roles_dir = Path(sova.roles.__file__).parent
        engine_roles = {
            path.stem for path in roles_dir.glob("*.py") if "WorkflowEngine(" in path.read_text(encoding="utf-8")
        }

        assert engine_roles == set(ENGINE_WRITER_ROLES)

    async def test_start_command_always_gives_a_command_run_a_writer(self) -> None:
        import inspect

        from sova.runs import lifecycle as agent_lifecycle

        source = inspect.getsource(agent_lifecycle.start_command)

        assert "make_output_writer" not in source
        assert "OutputWriter(project_dir, run_id)" in source
