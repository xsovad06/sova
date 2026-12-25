"""Tests for SOVA LLM interaction layer."""

from __future__ import annotations

import asyncio
import json
import os
from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import respx

from sova.llm import ComplexityTier, assess_complexity
from sova.llm.models import BatchRequest, CostSource, LLMResult, StreamEvent, resolve_model_alias

# ---------------------------------------------------------------------------
# LLMResult dataclass
# ---------------------------------------------------------------------------


class TestLLMResult:
    def test_create_result(self) -> None:
        result = LLMResult(
            text="Hello world",
            model="claude-sonnet-4-5",
            cost_usd=Decimal("0.05"),
            input_tokens=100,
            output_tokens=50,
            cache_read_tokens=0,
            cache_creation_tokens=0,
            duration_ms=5000,
            session_id="abc-123",
            stop_reason="end_turn",
        )
        assert result.text == "Hello world"
        assert result.model == "claude-sonnet-4-5"
        assert result.cost_usd == Decimal("0.05")
        assert result.input_tokens == 100
        assert result.output_tokens == 50
        assert result.total_tokens == 150

    def test_defaults(self) -> None:
        result = LLMResult(text="ok", model="opus")
        assert result.cost_usd == Decimal("0")
        assert result.input_tokens == 0
        assert result.output_tokens == 0
        assert result.cache_read_tokens == 0
        assert result.cache_creation_tokens is None
        assert result.duration_ms == 0
        assert result.session_id == ""
        assert result.stop_reason == ""

    def test_is_error(self) -> None:
        ok = LLMResult(text="fine", model="opus", stop_reason="end_turn")
        assert not ok.is_error

        err = LLMResult(text="", model="opus", stop_reason="error")
        assert err.is_error


class TestAccumulateLLMResult:
    def test_first_result_passes_through(self) -> None:
        from sova.llm.models import accumulate_llm_result

        first = LLMResult(text="done", model="gpt-5-codex", input_tokens=10, output_tokens=5)
        assert accumulate_llm_result(None, first) is first

    def test_second_turn_sums_tokens_and_cost(self) -> None:
        """A thread that runs several turns (Codex) reports each turn's own usage,
        not a thread-cumulative total, so a later turn.completed must add to the
        running total rather than drop the earlier turn's spend (issue #1128 review)."""
        from decimal import Decimal

        from sova.llm.models import accumulate_llm_result

        first = LLMResult(
            text="turn one",
            model="gpt-5-codex",
            cost_usd=Decimal("0"),
            input_tokens=10,
            output_tokens=5,
            cache_read_tokens=2,
        )
        second = LLMResult(
            text="turn two",
            model="gpt-5-codex",
            cost_usd=Decimal("0"),
            input_tokens=7,
            output_tokens=3,
            cache_read_tokens=1,
        )

        merged = accumulate_llm_result(first, second)

        assert merged.input_tokens == 17
        assert merged.output_tokens == 8
        assert merged.cache_read_tokens == 3
        # Descriptive fields describe what just happened, not a running total.
        assert merged.text == "turn two"

    def test_duration_and_compression_counters_are_summed_not_last_wins(self) -> None:
        """duration_ms and the compression counters (tokens_saved,
        pre_compression_input_tokens) must sum across turns like every other
        counter: no multi-turn source populates them today, but taking them
        from latest alone would silently under-report the moment one does
        (issue #1128 review, round 4)."""
        from sova.llm.models import accumulate_llm_result

        first = LLMResult(
            text="turn one",
            model="gpt-5-codex",
            duration_ms=100,
            tokens_saved=20,
            pre_compression_input_tokens=120,
        )
        second = LLMResult(
            text="turn two",
            model="gpt-5-codex",
            duration_ms=50,
            tokens_saved=5,
            pre_compression_input_tokens=30,
        )

        merged = accumulate_llm_result(first, second)

        assert merged.duration_ms == 150
        assert merged.tokens_saved == 25
        assert merged.pre_compression_input_tokens == 150

    @pytest.mark.parametrize(
        ("first", "second", "expected"),
        [
            (CostSource.UNKNOWN, CostSource.ESTIMATED, CostSource.UNKNOWN),
            (CostSource.ESTIMATED, CostSource.UNKNOWN, CostSource.UNKNOWN),
            (CostSource.ESTIMATED, CostSource.ESTIMATED, CostSource.ESTIMATED),
        ],
    )
    def test_cost_source_is_combined_not_last_wins(
        self, first: CostSource, second: CostSource, expected: CostSource
    ) -> None:
        """An unpriced turn (a model with no price entry) keeps the summed cost a lower bound,
        whichever turn came last (issue #1394)."""
        from sova.llm.models import accumulate_llm_result

        merged = accumulate_llm_result(
            LLMResult(text="one", model="gpt-6.1-sol", cost_source=first),
            LLMResult(text="two", model="gpt-6.1-sol", cost_source=second),
        )

        assert merged.cost_source == expected

    @pytest.mark.parametrize("other", [source for source in CostSource if source != CostSource.UNKNOWN])
    def test_estimated_wins_over_every_known_source_in_either_order(self, other: CostSource) -> None:
        """combine_cost_sources: UNKNOWN > ESTIMATED > everything else, whichever argument comes first."""
        from sova.llm.models import combine_cost_sources

        expected = CostSource.ESTIMATED
        assert combine_cost_sources(other, CostSource.ESTIMATED) == expected
        assert combine_cost_sources(CostSource.ESTIMATED, other) == expected

    def test_unreported_cache_write_stays_none_across_turns(self) -> None:
        from sova.llm.models import accumulate_llm_result

        first = LLMResult(text="turn one", model="gpt-5-codex", cache_creation_tokens=None)
        second = LLMResult(text="turn two", model="gpt-5-codex", cache_creation_tokens=None)

        merged = accumulate_llm_result(first, second)

        assert merged.cache_creation_tokens is None


class TestStreamEvent:
    def test_content_event(self) -> None:
        event = StreamEvent(type="content", text="partial output")
        assert event.type == "content"
        assert event.text == "partial output"

    def test_result_event(self) -> None:
        event = StreamEvent(type="result", text="final", result=LLMResult(text="final", model="opus"))
        assert event.result is not None
        assert event.result.text == "final"


# ---------------------------------------------------------------------------
# Client: invoke()
# ---------------------------------------------------------------------------


def _make_cli_json(
    result_text: str = "Hello",
    cost: float = 0.05,
    input_tokens: int = 100,
    output_tokens: int = 50,
    cache_read: int = 0,
    cache_creation: int = 200,
    duration_ms: int = 5000,
    model_id: str = "claude-sonnet-4-5@20250929",
) -> str:
    """Build a realistic Claude CLI JSON output."""
    return json.dumps(
        {
            "type": "result",
            "subtype": "success",
            "is_error": False,
            "duration_ms": duration_ms,
            "result": result_text,
            "stop_reason": "end_turn",
            "session_id": "test-session-id",
            "total_cost_usd": cost,
            "usage": {
                "input_tokens": input_tokens,
                "cache_creation_input_tokens": cache_creation,
                "cache_read_input_tokens": cache_read,
                "output_tokens": output_tokens,
            },
            "modelUsage": {
                model_id: {
                    "inputTokens": input_tokens,
                    "outputTokens": output_tokens,
                    "cacheReadInputTokens": cache_read,
                    "cacheCreationInputTokens": cache_creation,
                    "costUSD": cost,
                }
            },
        }
    )


def _make_error_json() -> str:
    return json.dumps(
        {
            "type": "result",
            "subtype": "error_max_turns",
            "is_error": True,
            "duration_ms": 1000,
            "result": "Max turns reached",
            "stop_reason": "error",
            "session_id": "err-session",
            "total_cost_usd": 0.01,
            "usage": {
                "input_tokens": 10,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
                "output_tokens": 5,
            },
            "modelUsage": {},
        }
    )


@pytest.fixture(autouse=True)
def _reset_provider():
    """Reset the global provider between tests to avoid state leakage."""
    from sova.llm.client import reset_provider

    reset_provider()
    yield
    reset_provider()


class TestInvoke:
    @pytest.fixture
    def mock_run(self):
        with patch("sova.llm.providers.claude_code.run", new_callable=AsyncMock) as mock:
            yield mock

    async def test_invoke_basic(self, mock_run: AsyncMock) -> None:
        from sova.llm.client import invoke
        from sova.utils.shell import ShellResult

        mock_run.return_value = ShellResult(
            returncode=0,
            stdout=_make_cli_json(),
            stderr="",
        )

        result = await invoke("Say hello")

        assert result.text == "Hello"
        assert result.cost_usd == Decimal("0.05")
        assert result.input_tokens == 100
        assert result.output_tokens == 50
        assert result.session_id == "test-session-id"

        # Verify CLI args: prompt is sent via stdin, never on argv
        call_args = mock_run.call_args[0]
        assert "claude" in call_args
        assert "-p" in call_args
        assert "Say hello" not in call_args
        assert "--output-format" in call_args
        assert "json" in call_args
        assert mock_run.call_args.kwargs.get("stdin") == "Say hello"

    async def test_invoke_with_model(self, mock_run: AsyncMock) -> None:
        from sova.llm.client import invoke
        from sova.utils.shell import ShellResult

        mock_run.return_value = ShellResult(
            returncode=0,
            stdout=_make_cli_json(),
            stderr="",
        )

        await invoke("Hello", model="sonnet")

        # "sonnet" is resolved by SOVA itself on the firstParty backend
        # (issue #1033), not sent to the CLI bare.
        call_args = mock_run.call_args[0]
        assert "--model" in call_args
        assert resolve_model_alias("sonnet") in call_args

    async def test_invoke_with_cwd(self, mock_run: AsyncMock, tmp_path: Path) -> None:
        from sova.llm.client import invoke
        from sova.utils.shell import ShellResult

        mock_run.return_value = ShellResult(
            returncode=0,
            stdout=_make_cli_json(),
            stderr="",
        )

        await invoke("Hello", cwd=tmp_path, tools=True)

        assert mock_run.call_args[1].get("cwd") == tmp_path

    async def test_invoke_with_max_budget(self, mock_run: AsyncMock) -> None:
        from sova.llm.client import invoke
        from sova.utils.shell import ShellResult

        mock_run.return_value = ShellResult(
            returncode=0,
            stdout=_make_cli_json(),
            stderr="",
        )

        await invoke("Hello", max_budget_usd=Decimal("5.00"))

        call_args = mock_run.call_args[0]
        assert "--max-budget-usd" in call_args
        assert "5.00" in call_args

    @pytest.mark.parametrize(
        ("returncode", "stdout", "stderr", "match"),
        [
            pytest.param(1, "", "claude: command not found", "Claude CLI failed", id="cli-failure"),
            # Exit code 1 with unparseable stdout and empty stderr falls through to the error.
            pytest.param(1, "not valid json {{{", "", "Claude CLI failed", id="exit-1-invalid-json"),
            pytest.param(0, "", "", "produced no output", id="success-with-empty-output"),
            # When stdout carries a structured error, it wins even if stderr is non-empty.
            pytest.param(
                1,
                '{"result": "the real cause"}',
                "Warning: Opus: Opus 5 not available, using configured fallback",
                "the real cause",
                id="structured-stdout-beats-stderr",
            ),
            # When stdout has no structured error, stderr is used as the fallback.
            pytest.param(1, "", "actual error message", "actual error message", id="stderr-without-structured-stdout"),
        ],
    )
    async def test_invoke_failure_raises(
        self, mock_run: AsyncMock, returncode: int, stdout: str, stderr: str, match: str
    ) -> None:
        from sova.llm.client import invoke
        from sova.utils.shell import ShellResult

        mock_run.return_value = ShellResult(returncode=returncode, stdout=stdout, stderr=stderr)

        with pytest.raises(RuntimeError, match=match):
            await invoke("Hello")

    async def test_invoke_error_result(self, mock_run: AsyncMock) -> None:
        from sova.llm.client import invoke
        from sova.utils.shell import ShellResult

        mock_run.return_value = ShellResult(
            returncode=0,
            stdout=_make_error_json(),
            stderr="",
        )

        result = await invoke("Hello")
        assert result.is_error
        assert result.stop_reason == "error"

    async def test_invoke_cli_failure_extracts_stdout_json(self, mock_run: AsyncMock) -> None:
        """When stderr is empty, error detail should come from stdout JSON."""
        from sova.llm.client import invoke
        from sova.utils.shell import ShellResult

        error_json = json.dumps(
            {
                "is_error": True,
                "terminal_reason": "budget_exceeded",
                "result": "Max budget of $2.00 exceeded",
            }
        )
        mock_run.return_value = ShellResult(
            returncode=1,
            stdout=error_json,
            stderr="",
        )

        with pytest.raises(RuntimeError, match="budget_exceeded") as exc_info:
            await invoke("Hello")
        assert "is_error=true" in str(exc_info.value)

    async def test_invoke_cli_exit_1_with_valid_output(self, mock_run: AsyncMock) -> None:
        """Exit code 1 with valid JSON and empty stderr should return result."""
        from sova.llm.client import invoke
        from sova.utils.shell import ShellResult

        mock_run.return_value = ShellResult(
            returncode=1,
            stdout=_make_cli_json(),
            stderr="",
        )
        result = await invoke("Hello")
        assert result.text == "Hello"
        assert not result.is_error

    async def test_invoke_cli_failure_raises_typed_error(self, mock_run: AsyncMock) -> None:
        """A model availability rejection classifies as ModelUnavailableError."""
        from sova.llm.client import invoke
        from sova.llm.errors import ModelUnavailableError
        from sova.utils.shell import ShellResult

        mock_run.return_value = ShellResult(
            returncode=1,
            stdout="",
            stderr="claude-opus-5 is not available on your vertex deployment",
        )

        with pytest.raises(ModelUnavailableError, match="Claude CLI failed"):
            await invoke("Hello")

    async def test_invoke_cli_failure_unknown_detail_is_invocation_error(self, mock_run: AsyncMock) -> None:
        """An unclassifiable failure falls back to LLMInvocationError, not a fallback-eligible type."""
        from sova.llm.client import invoke
        from sova.llm.errors import LLMInvocationError, is_fallback_eligible
        from sova.utils.shell import ShellResult

        mock_run.return_value = ShellResult(returncode=1, stdout="not valid json {{{", stderr="")

        with pytest.raises(LLMInvocationError) as exc_info:
            await invoke("Hello")
        assert not is_fallback_eligible(exc_info.value)

    async def test_invoke_shell_timeout_is_timeout_error(self, mock_run: AsyncMock) -> None:
        """run() returns a timeout ShellResult rather than raising; it must not read as billing."""
        from sova.core.workflow import _is_billing_failure
        from sova.llm.client import invoke
        from sova.llm.errors import LLMTimeoutError
        from sova.utils.shell import ShellResult

        mock_run.return_value = ShellResult(returncode=-1, stdout="", stderr="Command timed out after 30s")

        with pytest.raises(LLMTimeoutError) as exc_info:
            await invoke("Hello")
        assert not _is_billing_failure(str(exc_info.value))

    async def test_invoke_success_empty_output_is_invocation_error(self, mock_run: AsyncMock) -> None:
        """A structural provider fault is typed directly, never fallback-eligible."""
        from sova.llm.client import invoke
        from sova.llm.errors import LLMInvocationError
        from sova.utils.shell import ShellResult

        mock_run.return_value = ShellResult(returncode=0, stdout="", stderr="")

        with pytest.raises(LLMInvocationError, match="produced no output"):
            await invoke("Hello")

    async def test_invoke_cli_exit_1_with_valid_output_never_classifies(self, mock_run: AsyncMock) -> None:
        """R15: the CLI's own internal fallback exits nonzero but still produced a usable result."""
        from sova.llm.client import invoke
        from sova.utils.shell import ShellResult

        mock_run.return_value = ShellResult(returncode=1, stdout=_make_cli_json(), stderr="")

        with patch("sova.llm.providers.claude_code.classify_error") as mock_classify:
            result = await invoke("Hello")

        assert result.text == "Hello"
        mock_classify.assert_not_called()


# ---------------------------------------------------------------------------
# _extract_failure_detail
# ---------------------------------------------------------------------------


class TestExtractFailureDetail:
    @pytest.mark.parametrize(
        ("stdout", "stderr", "expected"),
        [
            pytest.param("", "real error", "real error", id="prefers-stderr"),
            pytest.param("", "", "(no error detail captured)", id="empty-stdout-and-stderr"),
            pytest.param('["a", "b"]', "", '["a", "b"]', id="non-dict-json-stdout"),
            pytest.param(
                "",
                "Warning: Opus: Opus 5 not available, using configured fallback\n",
                "(no error detail captured beyond warnings)",
                id="warning-only-stderr",
            ),
            pytest.param(
                "",
                "Warning: Opus: Opus 5 not available\nreal error line",
                "real error line",
                id="leading-warning-stripped",
            ),
            pytest.param(
                "", "  warning: something\nreal error", "real error", id="indented-lowercase-warning-stripped"
            ),
        ],
    )
    def test_exact_detail(self, stdout: str, stderr: str, expected: str) -> None:
        from sova.llm.providers.claude_code import _extract_failure_detail
        from sova.utils.shell import ShellResult

        result = ShellResult(returncode=1, stdout=stdout, stderr=stderr)
        assert _extract_failure_detail(result) == expected

    def test_extracts_terminal_reason_from_stdout_json(self) -> None:
        from sova.llm.providers.claude_code import _extract_failure_detail
        from sova.utils.shell import ShellResult

        stdout = json.dumps(
            {
                "terminal_reason": "budget_exceeded",
                "is_error": True,
                "result": "Budget limit reached",
            }
        )
        result = ShellResult(returncode=1, stdout=stdout, stderr="")
        detail = _extract_failure_detail(result)
        assert "terminal_reason=budget_exceeded" in detail
        assert "is_error=true" in detail
        assert "Budget limit reached" in detail

    def test_handles_stdout_json_with_only_result(self) -> None:
        from sova.llm.providers.claude_code import _extract_failure_detail
        from sova.utils.shell import ShellResult

        stdout = json.dumps({"result": "Something went wrong"})
        result = ShellResult(returncode=1, stdout=stdout, stderr="")
        detail = _extract_failure_detail(result)
        assert "Something went wrong" in detail

    def test_handles_invalid_json_stdout(self) -> None:
        from sova.llm.providers.claude_code import _extract_failure_detail
        from sova.utils.shell import ShellResult

        result = ShellResult(returncode=1, stdout="not json {{{", stderr="")
        detail = _extract_failure_detail(result)
        assert "not json" in detail

    def test_truncates_long_result(self) -> None:
        from sova.llm.providers.claude_code import _extract_failure_detail
        from sova.utils.shell import ShellResult

        long_text = "x" * 500
        stdout = json.dumps({"result": long_text})
        result = ShellResult(returncode=1, stdout=stdout, stderr="")
        detail = _extract_failure_detail(result)
        assert len(detail) <= 310

    def test_truncates_long_terminal_reason(self) -> None:
        from sova.llm.providers.claude_code import _extract_failure_detail
        from sova.utils.shell import ShellResult

        stdout = json.dumps({"terminal_reason": "x" * 1000})
        result = ShellResult(returncode=1, stdout=stdout, stderr="")
        detail = _extract_failure_detail(result)
        assert len(detail) <= 500

    def test_structured_stdout_wins_over_warning_stderr(self) -> None:
        from sova.llm.providers.claude_code import _extract_failure_detail
        from sova.utils.shell import ShellResult

        stdout = json.dumps({"is_error": True, "terminal_reason": "budget_exceeded", "result": "billing limit reached"})
        result = ShellResult(
            returncode=1,
            stdout=stdout,
            stderr="Warning: Opus: Opus 5 not available, using configured fallback",
        )
        detail = _extract_failure_detail(result)
        assert "budget_exceeded" in detail
        assert "billing limit reached" in detail
        assert "Warning" not in detail


# ---------------------------------------------------------------------------
# Client: invoke_command()
# ---------------------------------------------------------------------------


class TestInvokeCommand:
    @pytest.fixture
    def mock_run(self):
        with patch("sova.llm.providers.claude_code.run", new_callable=AsyncMock) as mock:
            yield mock

    async def test_invoke_command(self, mock_run: AsyncMock) -> None:
        from sova.llm.client import invoke_command
        from sova.utils.shell import ShellResult

        mock_run.return_value = ShellResult(
            returncode=0,
            stdout=_make_cli_json(result_text="Command output"),
            stderr="",
        )

        result = await invoke_command("/develop", args="42")

        assert result.text == "Command output"

        call_args = mock_run.call_args[0]
        assert "claude" in call_args
        assert "-p" in call_args
        # The prompt is sent via stdin, never on argv, and should contain the command
        stdin_prompt = mock_run.call_args.kwargs.get("stdin")
        assert stdin_prompt is not None
        assert "/develop" in stdin_prompt
        assert "42" in stdin_prompt

    async def test_invoke_command_no_args(self, mock_run: AsyncMock) -> None:
        from sova.llm.client import invoke_command
        from sova.utils.shell import ShellResult

        mock_run.return_value = ShellResult(
            returncode=0,
            stdout=_make_cli_json(),
            stderr="",
        )

        await invoke_command("/review")

        assert "/review" in mock_run.call_args.kwargs.get("stdin", "")

    async def test_invoke_command_timeout(self, mock_run: AsyncMock) -> None:
        """Test that asyncio.timeout context manager enforces timeout."""
        import asyncio

        from sova.llm.client import invoke_command

        async def slow_operation(*_args: str, **_kwargs: object) -> None:
            await asyncio.sleep(10)

        mock_run.side_effect = slow_operation

        with pytest.raises(TimeoutError):
            await invoke_command("/develop", timeout=0.1)

    async def test_invoke_command_uses_resolved_timeout(self, mock_run: AsyncMock) -> None:
        """Test that _resolve_timeout is called and used."""
        from sova.llm.client import invoke_command
        from sova.utils.shell import ShellResult

        mock_run.return_value = ShellResult(
            returncode=0,
            stdout=_make_cli_json(),
            stderr="",
        )

        # Explicit timeout should be used
        await invoke_command("/review", timeout=300.0)

        assert mock_run.call_args[1]["timeout"] == 300.0

    async def test_invoke_command_routes_by_task_type(self) -> None:
        from sova.config.models import AgentConfig, LLMConfig, ProjectConfig
        from sova.llm import client

        provider = MagicMock()
        provider.invoke_command = AsyncMock(return_value=LLMResult(text="ok", model="test"))
        cfg = ProjectConfig(llm=LLMConfig(routing={"develop": "haiku"}), agent=AgentConfig(model="opus"))
        with (
            patch.object(client, "get_provider", return_value=provider),
            patch.object(client, "_try_load_config", return_value=cfg),
        ):
            await client.invoke_command("/develop", args="42", model="opus", task_type="develop")

        # The route picks "haiku"; resolve_alias then resolves it to a
        # concrete, servable ID on the firstParty backend (issue #1033).
        assert provider.invoke_command.call_args.kwargs["model"] == resolve_model_alias("haiku")

    async def test_invoke_routes_by_task_type_over_explicit_model(self) -> None:
        from sova.config.models import AgentConfig, LLMConfig, ProjectConfig
        from sova.llm import client

        provider = MagicMock()
        provider.invoke = AsyncMock(return_value=LLMResult(text="ok", model="test"))
        cfg = ProjectConfig(llm=LLMConfig(routing={"triage": "haiku"}), agent=AgentConfig(model="opus"))
        with (
            patch.object(client, "get_provider", return_value=provider),
            patch.object(client, "_try_load_config", return_value=cfg),
        ):
            await client.invoke("hello", model="opus", task_type="triage")

        assert provider.invoke.call_args.kwargs["model"] == resolve_model_alias("haiku")

    async def test_invoke_command_without_route_keeps_model(self) -> None:
        from sova.config.models import AgentConfig, LLMConfig, ProjectConfig
        from sova.llm import client

        provider = MagicMock()
        provider.invoke_command = AsyncMock(return_value=LLMResult(text="ok", model="test"))
        cfg = ProjectConfig(llm=LLMConfig(routing={}), agent=AgentConfig(model="opus"))
        with (
            patch.object(client, "get_provider", return_value=provider),
            patch.object(client, "_try_load_config", return_value=cfg),
        ):
            await client.invoke_command("/develop", args="42", model="opus", task_type="develop")

        # No route configured: the explicit model wins over routing (unchanged
        # by #1033), but tier-alias resolution still runs on top of it.
        assert provider.invoke_command.call_args.kwargs["model"] == resolve_model_alias("opus")


# ---------------------------------------------------------------------------
# Client: _resolve_timeout()
# ---------------------------------------------------------------------------


class TestResolveTimeout:
    def test_explicit_timeout_returned(self) -> None:
        from sova.llm.client import _resolve_timeout

        assert _resolve_timeout(120.0) == 120.0

    def test_config_timeout_used_when_none(self, tmp_path: Path) -> None:
        from sova.llm.client import _resolve_timeout

        toml_file = tmp_path / "sova.toml"
        toml_file.write_text("[llm]\ncli_timeout = 600\n")

        result = _resolve_timeout(None, cwd=tmp_path)
        assert result == 600.0

    def test_fallback_when_config_load_fails(self) -> None:
        from sova.llm.client import _resolve_timeout

        # No config file, should use hardcoded fallback
        result = _resolve_timeout(None, cwd=Path("/nonexistent"))
        assert result == 900.0

    def test_fallback_when_config_invalid(self, tmp_path: Path) -> None:
        from sova.llm.client import _resolve_timeout

        # Invalid TOML should fall back to default
        toml_file = tmp_path / "sova.toml"
        toml_file.write_text("[llm]\ncli_timeout = invalid\n")

        result = _resolve_timeout(None, cwd=tmp_path)
        assert result == 900.0


# ---------------------------------------------------------------------------
# Client: invoke_batch()
# ---------------------------------------------------------------------------


class TestInvokeBatch:
    async def test_empty_requests_returns_empty(self) -> None:
        from sova.llm.client import invoke_batch

        result = await invoke_batch([])
        assert result == []

    async def test_invoke_batch_uses_batch_provider(self) -> None:
        from sova.llm.client import invoke_batch
        from sova.llm.models import BatchRequest, BatchResult, LLMResult

        req = BatchRequest(custom_id="req-1", prompt="hello")
        mock_batch_result = [
            BatchResult(
                request=req,
                result=LLMResult(text="response 1", model="opus"),
            )
        ]

        with patch("sova.llm.providers.anthropic_batch.create_batch_provider") as mock_create:
            mock_provider = AsyncMock()
            mock_provider.invoke_batch = AsyncMock(return_value=mock_batch_result)
            mock_create.return_value = mock_provider

            result = await invoke_batch([req], gcs_bucket="test-bucket")

            assert result == mock_batch_result
            mock_create.assert_called_once_with(gcs_bucket="test-bucket", gcs_prefix="sova-batch")
            mock_provider.invoke_batch.assert_awaited_once_with([req], poll_interval=60, timeout=86400)

    async def test_invoke_batch_falls_back_to_provider(self) -> None:
        from sova.llm.client import invoke_batch
        from sova.llm.models import BatchRequest, BatchResult, LLMResult

        req = BatchRequest(custom_id="req-1", prompt="hello")
        mock_result = [
            BatchResult(
                request=req,
                result=LLMResult(text="sequential response", model="sonnet"),
            )
        ]

        with (
            patch("sova.llm.providers.anthropic_batch.create_batch_provider", return_value=None),
            patch("sova.llm.client.get_provider") as mock_get_provider,
        ):
            mock_provider = AsyncMock()
            mock_provider.invoke_batch = AsyncMock(return_value=mock_result)
            mock_get_provider.return_value = mock_provider

            result = await invoke_batch([req])

            assert result == mock_result
            mock_get_provider.assert_called_once_with()
            mock_provider.invoke_batch.assert_awaited_once_with([req], poll_interval=60, timeout=86400)

    @staticmethod
    async def _models_sent(
        req: BatchRequest,
        *,
        task_type: str | None = None,
        routing: dict[str, str] | None = None,
        batch_provider: bool = True,
    ) -> list[str]:
        """Run invoke_batch and return the models the receiving provider saw.

        Both provider sources resolve to the same mock, so *batch_provider*
        only selects which path invoke_batch takes to reach it.
        """
        from sova.config.models import SecurityConfig
        from sova.llm.client import invoke_batch

        provider = AsyncMock()
        provider.invoke_batch = AsyncMock(return_value=[])
        with (
            patch(
                "sova.llm.providers.anthropic_batch.create_batch_provider",
                return_value=provider if batch_provider else None,
            ),
            patch("sova.llm.client.get_provider", return_value=provider),
            patch("sova.llm.client._try_load_config") as mock_cfg,
        ):
            mock_cfg.return_value.llm.routing = routing or {}
            mock_cfg.return_value.llm.model_aliases = {}
            mock_cfg.return_value.compression.enabled = False
            mock_cfg.return_value.runaway.max_llm_calls = 0
            mock_cfg.return_value.security = SecurityConfig()
            await invoke_batch([req], task_type=task_type)

        return [r.model for r in provider.invoke_batch.await_args.args[0]]

    @pytest.mark.parametrize(
        ("model", "task_type", "routing", "expected"),
        [
            # A bare family alias becomes a full model ID before the batch API sees it.
            ("sonnet", None, None, "claude-sonnet-5-6"),
            ("claude-opus-5", None, None, "claude-opus-5"),
            # No model and no task_type leaves the provider default in charge.
            ("", None, None, ""),
            ("", "triage", {"triage": "haiku"}, "claude-haiku-5-5"),
            # An explicit request model outranks task_type routing.
            ("opus", "triage", {"triage": "haiku"}, "claude-opus-5-6"),
        ],
    )
    async def test_model_resolved_before_provider(
        self, model: str, task_type: str | None, routing: dict[str, str] | None, expected: str
    ) -> None:
        req = BatchRequest(custom_id="req-1", prompt="hello", model=model)

        assert await self._models_sent(req, task_type=task_type, routing=routing) == [expected]
        # The caller's own request object is never mutated.
        assert req.model == model

    async def test_sequential_fallback_also_normalizes(self) -> None:
        """The non-batch provider path gets the same resolved model."""
        req = BatchRequest(custom_id="req-1", prompt="hello", model="cheap")

        assert await self._models_sent(req, batch_provider=False) == ["claude-haiku-5-5"]

    async def test_config_load_failure_does_not_retry_routing_per_request(self) -> None:
        """A failed config load is not retried once per request in the batch.

        _resolve_task_type_model() reloads config itself when passed cfg=None,
        so without a short-circuit a batch of N requests with unset models would
        call _try_load_config N+1 times (once upfront, then once per request).
        """
        from sova.llm.client import invoke_batch

        reqs = [BatchRequest(custom_id=f"req-{i}", prompt="hello") for i in range(5)]
        provider = AsyncMock()
        provider.invoke_batch = AsyncMock(return_value=[])

        with (
            patch("sova.llm.providers.anthropic_batch.create_batch_provider", return_value=None),
            patch("sova.llm.client.get_provider", return_value=provider),
            patch("sova.llm.client._try_load_config", return_value=None) as mock_load,
        ):
            await invoke_batch(reqs, task_type="triage")

        mock_load.assert_called_once()


# ---------------------------------------------------------------------------
# Client: resolve_model()
# ---------------------------------------------------------------------------


class TestResolveModel:
    def test_resolve_from_roles_config(self) -> None:
        from sova.config.models import RolesConfig
        from sova.llm.client import resolve_model

        roles = RolesConfig(researcher_model="opus", triage_model="haiku")
        assert resolve_model("researcher", roles) == ("opus", "role:researcher->opus")
        assert resolve_model("triage", roles) == ("haiku", "role:triage->haiku")

    def test_resolve_developer_uses_default(self) -> None:
        from sova.config.models import RolesConfig
        from sova.llm.client import resolve_model

        roles = RolesConfig(default="developer")
        # developer has no explicit model config, returns None
        assert resolve_model("developer", roles) is None

    def test_resolve_unknown_role(self) -> None:
        from sova.config.models import RolesConfig
        from sova.llm.client import resolve_model

        roles = RolesConfig()
        assert resolve_model("unknown_role", roles) is None

    def test_complexity_fallback_when_no_role_model(self) -> None:
        from sova.config.models import RolesConfig
        from sova.llm.client import resolve_model

        roles = RolesConfig()
        result_trivial = resolve_model("developer", roles, complexity=ComplexityTier.TRIVIAL)
        assert result_trivial == ("haiku", "complexity:trivial->haiku")
        result_complex = resolve_model("developer", roles, complexity=ComplexityTier.COMPLEX)
        assert result_complex == ("opus", "complexity:complex->opus")

    def test_mapped_role_falls_back_to_complexity_when_model_unset(self) -> None:
        """A mapped role (researcher) with no explicit model unset falls back to complexity routing."""
        from sova.config.models import RolesConfig
        from sova.llm.client import resolve_model

        roles = RolesConfig(researcher_model="")
        result = resolve_model("researcher", roles, complexity=ComplexityTier.TRIVIAL)
        assert result == ("haiku", "complexity:trivial->haiku")

    def test_role_model_takes_priority_over_complexity(self) -> None:
        from sova.config.models import RolesConfig
        from sova.llm.client import resolve_model

        roles = RolesConfig(researcher_model="sonnet")
        result = resolve_model("researcher", roles, complexity=ComplexityTier.EPIC)
        assert result == ("sonnet", "role:researcher->sonnet")

    def test_complexity_with_llm_config_override(self) -> None:
        from sova.config.models import LLMConfig, RolesConfig
        from sova.llm.client import resolve_model

        llm_cfg = LLMConfig(routing={"moderate": "opus"})
        roles = RolesConfig()
        result = resolve_model("developer", roles, complexity=ComplexityTier.MODERATE, llm_config=llm_cfg)
        assert result == ("opus", "config:override->opus")

    def test_no_complexity_returns_none(self) -> None:
        from sova.config.models import RolesConfig
        from sova.llm.client import resolve_model

        roles = RolesConfig()
        assert resolve_model("developer", roles) is None


# ---------------------------------------------------------------------------
# route_model()
# ---------------------------------------------------------------------------


class TestRouteModel:
    def test_default_routing_all_tiers(self) -> None:
        from sova.llm.routing import route_model

        assert route_model(ComplexityTier.TRIVIAL) == ("haiku", "complexity:trivial->haiku")
        assert route_model(ComplexityTier.SIMPLE) == ("sonnet", "complexity:simple->sonnet")
        assert route_model(ComplexityTier.MODERATE) == ("sonnet", "complexity:moderate->sonnet")
        assert route_model(ComplexityTier.COMPLEX) == ("opus", "complexity:complex->opus")
        assert route_model(ComplexityTier.EPIC) == ("opus", "complexity:epic->opus")

    def test_partial_config_override(self) -> None:
        from sova.config.models import LLMConfig
        from sova.llm.routing import route_model

        llm_cfg = LLMConfig(routing={"moderate": "opus"})
        assert route_model(ComplexityTier.MODERATE, llm_config=llm_cfg) == ("opus", "config:override->opus")
        # Unspecified tiers use defaults
        assert route_model(ComplexityTier.TRIVIAL, llm_config=llm_cfg) == ("haiku", "complexity:trivial->haiku")
        assert route_model(ComplexityTier.SIMPLE, llm_config=llm_cfg) == ("sonnet", "complexity:simple->sonnet")

    def test_full_config_override(self) -> None:
        from sova.config.models import LLMConfig
        from sova.llm.routing import route_model

        llm_cfg = LLMConfig(
            routing={
                "trivial": "sonnet",
                "simple": "sonnet",
                "moderate": "opus",
                "complex": "opus",
                "epic": "opus",
            }
        )
        assert route_model(ComplexityTier.TRIVIAL, llm_config=llm_cfg) == ("sonnet", "config:override->sonnet")
        assert route_model(ComplexityTier.MODERATE, llm_config=llm_cfg) == ("opus", "config:override->opus")

    def test_empty_config_uses_defaults(self) -> None:
        from sova.config.models import LLMConfig
        from sova.llm.routing import route_model

        llm_cfg = LLMConfig(routing={})
        assert route_model(ComplexityTier.TRIVIAL, llm_config=llm_cfg) == ("haiku", "complexity:trivial->haiku")
        assert route_model(ComplexityTier.EPIC, llm_config=llm_cfg) == ("opus", "complexity:epic->opus")

    def test_invalid_keys_accepted_and_ignored(self) -> None:
        from sova.config.models import LLMConfig
        from sova.llm.routing import route_model

        llm_cfg = LLMConfig(routing={"nonexistent": "haiku", "trivial": "opus"})
        # Unknown keys are accepted in config but ignored during lookup
        assert "nonexistent" in llm_cfg.routing
        assert route_model(ComplexityTier.TRIVIAL, llm_config=llm_cfg) == ("opus", "config:override->opus")
        # Unrecognized key has no effect on any tier
        assert route_model(ComplexityTier.SIMPLE, llm_config=llm_cfg) == ("sonnet", "complexity:simple->sonnet")

    def test_empty_string_override_falls_back(self) -> None:
        from sova.config.models import LLMConfig
        from sova.llm.routing import route_model

        llm_cfg = LLMConfig(routing={"trivial": ""})
        # Empty string is a valid override value (not None), returned as-is
        assert route_model(ComplexityTier.TRIVIAL, llm_config=llm_cfg) == ("", "config:override->")

    def test_unknown_complexity_tier_falls_back_to_sonnet(self) -> None:
        from unittest.mock import MagicMock

        from sova.llm.routing import route_model

        # Simulate a future ComplexityTier member not in _DEFAULT_ROUTING
        fake_tier = MagicMock()
        fake_tier.value = "hypothetical"
        assert route_model(fake_tier) == ("sonnet", "complexity:hypothetical->sonnet")

    def test_none_llm_config_uses_defaults(self) -> None:
        from sova.llm.routing import route_model

        assert route_model(ComplexityTier.COMPLEX, llm_config=None) == ("opus", "complexity:complex->opus")

    def test_task_type_routing_takes_priority(self) -> None:
        from sova.config.models import LLMConfig
        from sova.llm.routing import route_model

        llm_cfg = LLMConfig(routing={"triage": "ollama/qwen3:8b", "trivial": "haiku"})
        result = route_model(ComplexityTier.TRIVIAL, task_type="triage", llm_config=llm_cfg)
        assert result == ("ollama/qwen3:8b", "task_type:triage->ollama/qwen3:8b")

    def test_task_type_falls_through_to_complexity(self) -> None:
        from sova.config.models import LLMConfig
        from sova.llm.routing import route_model

        llm_cfg = LLMConfig(routing={"trivial": "haiku"})
        result = route_model(ComplexityTier.TRIVIAL, task_type="extraction", llm_config=llm_cfg)
        assert result == ("haiku", "config:override->haiku")

    def test_task_type_no_config_uses_defaults(self) -> None:
        from sova.llm.routing import route_model

        result = route_model(ComplexityTier.MODERATE, task_type="triage")
        assert result == ("sonnet", "complexity:moderate->sonnet")

    @pytest.mark.parametrize("task_type", [pytest.param(None, id="none"), pytest.param("", id="empty-string")])
    def test_missing_task_type_ignored(self, task_type: str | None) -> None:
        from sova.config.models import LLMConfig
        from sova.llm.routing import route_model

        llm_cfg = LLMConfig(routing={"triage": "ollama/qwen3:8b"})
        result = route_model(ComplexityTier.MODERATE, task_type=task_type, llm_config=llm_cfg)
        assert result == ("sonnet", "complexity:moderate->sonnet")

    def test_mixed_routing_keys(self) -> None:
        from sova.config.models import LLMConfig
        from sova.llm.routing import route_model

        llm_cfg = LLMConfig(routing={"trivial": "haiku", "triage": "ollama/qwen3:8b"})
        # Task-type key should work
        assert route_model(ComplexityTier.TRIVIAL, task_type="triage", llm_config=llm_cfg) == (
            "ollama/qwen3:8b",
            "task_type:triage->ollama/qwen3:8b",
        )
        # Complexity key should work when no task_type match
        assert route_model(ComplexityTier.TRIVIAL, task_type="extraction", llm_config=llm_cfg) == (
            "haiku",
            "config:override->haiku",
        )

    def test_task_type_route_pins_to_same_family_agent_model(self) -> None:
        from sova.config.models import LLMConfig
        from sova.llm.routing import route_model

        llm_cfg = LLMConfig(routing={"review": "haiku"})
        result = route_model(
            ComplexityTier.COMPLEX,
            task_type="review",
            llm_config=llm_cfg,
            agent_model="claude-haiku-4-5-20251001",
        )
        assert result == (
            "claude-haiku-4-5-20251001",
            "task_type:review->haiku,pinned->claude-haiku-4-5-20251001",
        )

    def test_task_type_route_does_not_pin_across_families(self) -> None:
        from sova.config.models import LLMConfig
        from sova.llm.routing import route_model

        llm_cfg = LLMConfig(routing={"review": "haiku"})
        result = route_model(
            ComplexityTier.COMPLEX, task_type="review", llm_config=llm_cfg, agent_model="claude-opus-4-6"
        )
        assert result == ("haiku", "task_type:review->haiku")

    def test_task_type_route_to_local_model_is_never_pinned(self) -> None:
        from sova.config.models import LLMConfig
        from sova.llm.routing import route_model

        llm_cfg = LLMConfig(routing={"triage": "ollama/qwen3:8b"})
        result = route_model(
            ComplexityTier.TRIVIAL,
            task_type="triage",
            llm_config=llm_cfg,
            agent_model="claude-haiku-4-5-20251001",
        )
        assert result == ("ollama/qwen3:8b", "task_type:triage->ollama/qwen3:8b")


class TestTaskTypeKeys:
    def test_disjoint_from_complexity_tiers(self) -> None:
        from sova.llm.routing import TASK_TYPE_KEYS

        complexity_keys = {t.value for t in ComplexityTier}
        overlap = TASK_TYPE_KEYS & complexity_keys
        assert not overlap, f"Overlapping keys: {overlap}"

    def test_known_keys_present(self) -> None:
        from sova.llm.routing import TASK_TYPE_KEYS

        for key in (
            "triage",
            "extraction",
            "pr_body",
            "commit_message",
            "develop",
            "develop_fix",
            "simplify",
            "review",
            "review_panel",
            "self_review",
            "validate",
            "monitor_ci",
            "rebase",
            "address_review",
            "rearrange_commits",
            "research",
            "spec",
            "harden",
            "generate_tasks",
            "planner",
        ):
            assert key in TASK_TYPE_KEYS

    def test_every_tagged_step_key_is_registered(self) -> None:
        from sova.core.steps import (
            get_address_review_steps,
            get_developer_steps,
            get_planner_steps,
            get_researcher_steps,
        )
        from sova.llm.routing import TASK_TYPE_KEYS

        steps = [
            *get_developer_steps(),
            *get_address_review_steps(),
            *get_researcher_steps(),
            *get_planner_steps(),
        ]
        tagged = {step.TASK_TYPE for step in steps if step.TASK_TYPE}
        assert tagged, "no step declares a TASK_TYPE"
        assert tagged <= TASK_TYPE_KEYS, f"unregistered task types: {tagged - TASK_TYPE_KEYS}"


class TestResolveTaskTypeModel:
    def test_unrouted_task_type_keeps_model(self) -> None:
        """No cfg passed: the sentinel path loads config, finds no route, keeps the model.

        ``load_config`` is patched rather than left to resolve on its own. Without
        the patch this reads whatever ``.claude/sova.db`` the cwd resolves to, so a
        developer with ``llm.routing.triage`` configured got that route back and the
        assertion failed while CI passed (issue #1092). The patch keeps the
        ``_CFG_UNSET`` loading branch under test without depending on the machine.
        """
        from sova.config.models import ProjectConfig
        from sova.llm.client import _resolve_task_type_model

        with patch("sova.llm.client.load_config", return_value=ProjectConfig()):
            assert _resolve_task_type_model("opus", "triage") == "opus"

    def test_no_task_type_returns_model(self) -> None:
        from sova.llm.client import _resolve_task_type_model

        assert _resolve_task_type_model(None, None) is None

    def test_task_type_resolves_from_config(self) -> None:
        from sova.llm.client import _resolve_task_type_model

        with patch("sova.llm.client.load_config") as mock_cfg:
            mock_cfg.return_value.llm.routing = {"triage": "ollama/qwen3:8b"}
            result = _resolve_task_type_model(None, "triage")
            assert result == "ollama/qwen3:8b"

    def test_task_type_not_in_config_returns_none(self) -> None:
        from sova.llm.client import _resolve_task_type_model

        with patch("sova.llm.client.load_config") as mock_cfg:
            mock_cfg.return_value.llm.routing = {"triage": "ollama/qwen3:8b"}
            result = _resolve_task_type_model(None, "extraction")
            assert result is None

    def test_config_load_failure_returns_model(self) -> None:
        from sova.llm.client import _resolve_task_type_model

        with patch("sova.llm.client.load_config", side_effect=FileNotFoundError):
            result = _resolve_task_type_model(None, "triage")
            assert result is None

    def test_empty_routing_returns_model(self) -> None:
        from sova.llm.client import _resolve_task_type_model

        with patch("sova.llm.client.load_config") as mock_cfg:
            mock_cfg.return_value.llm.routing = {}
            result = _resolve_task_type_model(None, "triage")
            assert result is None

    @pytest.mark.parametrize(
        ("routing", "agent_model", "task_type", "expected"),
        [
            pytest.param({"develop": "opus"}, "sonnet", "develop", "opus", id="configured-route-beats-explicit-model"),
            pytest.param({}, "sonnet", "develop", "sonnet", id="unconfigured-route-keeps-explicit-model"),
            pytest.param(
                {"review": "haiku"},
                "claude-haiku-4-5-20251001",
                "review",
                "claude-haiku-4-5-20251001",
                id="pins-to-same-family-agent-model",
            ),
            pytest.param({"review": "haiku"}, "claude-opus-4-6", "review", "haiku", id="no-pin-across-families"),
            pytest.param(
                {"develop": "ollama/qwen3:8b"},
                "claude-haiku-4-5-20251001",
                "develop",
                "ollama/qwen3:8b",
                id="local-model-route-verbatim",
            ),
        ],
    )
    def test_route_resolution(self, routing: dict[str, str], agent_model: str, task_type: str, expected: str) -> None:
        from sova.config.models import AgentConfig, LLMConfig, ProjectConfig
        from sova.llm.client import _resolve_task_type_model

        cfg = ProjectConfig(llm=LLMConfig(routing=routing), agent=AgentConfig(model=agent_model))
        assert _resolve_task_type_model("sonnet", task_type, cfg=cfg) == expected

    def test_empty_task_type_falls_through(self) -> None:
        from sova.config.models import LLMConfig, ProjectConfig
        from sova.llm.client import _resolve_task_type_model

        cfg = ProjectConfig(llm=LLMConfig(routing={"": "haiku"}))
        assert _resolve_task_type_model("sonnet", "", cfg=cfg) == "sonnet"

    def test_config_load_failure_keeps_explicit_model(self) -> None:
        from sova.llm.client import _resolve_task_type_model

        with patch("sova.llm.client.load_config", side_effect=FileNotFoundError):
            assert _resolve_task_type_model("sonnet", "develop") == "sonnet"

    def test_caller_supplied_none_cfg_is_not_reloaded_from_process_cwd(self) -> None:
        """A caller whose own load failed passes cfg=None; reloading it here would
        pick up whatever project the process happens to be sitting in."""
        from sova.llm.client import _resolve_task_type_model

        with patch("sova.llm.client.load_config") as mock_load:
            assert _resolve_task_type_model("sonnet", "develop", cfg=None) == "sonnet"

        mock_load.assert_not_called()

    def test_resolve_timeout_does_not_reload_when_caller_cfg_is_none(self) -> None:
        from sova.llm.client import _resolve_timeout

        with patch("sova.llm.client.load_config") as mock_load:
            assert _resolve_timeout(None, cfg=None) == 900.0

        mock_load.assert_not_called()


class TestConfigRoot:
    """Config lookups must survive the linked worktree every pipeline step runs in."""

    def setup_method(self) -> None:
        from sova.llm.client import reset_config_root_cache

        reset_config_root_cache()

    teardown_method = setup_method

    def test_directory_with_own_toml_resolves_to_itself(self, tmp_path: Path) -> None:
        from sova.llm.client import _config_root

        (tmp_path / "sova.toml").write_text("")
        assert _config_root(tmp_path) == tmp_path

    def test_directory_with_own_db_resolves_to_itself(self, tmp_path: Path) -> None:
        from sova.llm.client import _config_root

        (tmp_path / ".claude").mkdir()
        (tmp_path / ".claude" / "sova.db").write_text("")
        assert _config_root(tmp_path) == tmp_path

    def test_worktree_without_config_resolves_to_primary_checkout(self, tmp_path: Path) -> None:
        from sova.llm.client import _config_root

        primary = tmp_path / "primary"
        worktree = tmp_path / "primary" / ".claude" / "worktrees" / "913"
        worktree.mkdir(parents=True)
        with patch("sova.llm.provider._resolve_primary_root", return_value=primary):
            assert _config_root(worktree) == primary

    def test_falls_back_to_cwd_outside_a_repo(self, tmp_path: Path) -> None:
        from sova.llm.client import _config_root

        with patch("sova.llm.provider._resolve_primary_root", return_value=None):
            assert _config_root(tmp_path) == tmp_path

    def test_unset_cwd_stays_unset(self) -> None:
        """None and "" both mean "process default", as load_config expects."""
        from sova.llm.client import _config_root

        assert _config_root(None) is None
        assert _config_root("") is None

    def test_resolution_is_cached_per_directory(self, tmp_path: Path) -> None:
        from sova.llm.client import _config_root

        primary = tmp_path / "primary"
        primary.mkdir()
        with patch("sova.llm.provider._resolve_primary_root", return_value=primary) as mock_resolve:
            assert _config_root(tmp_path) == primary
            assert _config_root(tmp_path) == primary
        assert mock_resolve.call_count == 1

    def test_worktree_route_matches_primary_config(self, tmp_path: Path) -> None:
        """The end-to-end gap: a route configured at the primary checkout must
        still apply when the step passes its worktree as cwd."""
        from sova.config.models import AgentConfig, LLMConfig, ProjectConfig
        from sova.llm.client import _resolve_task_type_model

        primary = tmp_path / "primary"
        worktree = primary / ".claude" / "worktrees" / "913"
        worktree.mkdir(parents=True)
        cfg = ProjectConfig(llm=LLMConfig(routing={"develop": "haiku"}), agent=AgentConfig(model="opus"))

        with (
            patch("sova.llm.provider._resolve_primary_root", return_value=primary),
            patch("sova.llm.client.load_config", return_value=cfg) as mock_load,
        ):
            assert _resolve_task_type_model("opus", "develop", cwd=worktree) == "haiku"

        assert mock_load.call_args.args[0] == primary


class TestTryLoadConfigAsync:
    """Config resolution may shell out to git (``_resolve_primary_root``) on a
    worktree cwd; the async wrapper must offload that to a worker thread so it
    never blocks the event loop."""

    def setup_method(self) -> None:
        from sova.llm.client import reset_config_root_cache

        reset_config_root_cache()

    teardown_method = setup_method

    async def test_returns_same_result_as_sync_variant(self, tmp_path: Path) -> None:
        from sova.llm.client import _try_load_config, _try_load_config_async

        (tmp_path / "sova.toml").write_text("")
        assert await _try_load_config_async(tmp_path) == _try_load_config(tmp_path)

    async def test_offloads_to_a_worker_thread_without_blocking_the_loop(self, tmp_path: Path) -> None:
        import asyncio
        import threading

        from sova.llm.client import _try_load_config_async

        worktree = tmp_path / "primary" / ".claude" / "worktrees" / "913"
        worktree.mkdir(parents=True)

        tick_ran = threading.Event()
        ran_concurrently: bool | None = None

        def _slow_resolve(start):
            nonlocal ran_concurrently
            # Only a running event loop can set this; if the resolve blocked
            # the loop, the wait times out instead.
            ran_concurrently = tick_ran.wait(timeout=5)
            return tmp_path / "primary"

        async def _tick_while_waiting() -> None:
            await asyncio.sleep(0)
            tick_ran.set()

        with patch("sova.llm.provider._resolve_primary_root", side_effect=_slow_resolve):
            await asyncio.gather(_try_load_config_async(worktree), _tick_while_waiting())

        # Fails if asyncio.to_thread in _try_load_config_async is ever reverted
        # to a direct blocking call, with no wall-clock bound to flake on.
        assert ran_concurrently is True


# ---------------------------------------------------------------------------
# Provider: _parse_result()
# ---------------------------------------------------------------------------


class TestParseResult:
    def test_parse_success(self) -> None:
        from sova.llm.providers.claude_code import _parse_result

        raw = json.loads(
            _make_cli_json(
                result_text="Parsed output",
                cost=0.123,
                input_tokens=500,
                output_tokens=200,
                cache_read=100,
                cache_creation=300,
                duration_ms=8000,
            )
        )
        result = _parse_result(raw)

        assert result.text == "Parsed output"
        assert result.cost_usd == Decimal("0.123")
        assert result.input_tokens == 500
        assert result.output_tokens == 200
        assert result.cache_read_tokens == 100
        assert result.cache_creation_tokens == 300
        assert result.duration_ms == 8000
        assert result.session_id == "test-session-id"
        assert result.stop_reason == "end_turn"

    def test_parse_extracts_model_from_usage(self) -> None:
        from sova.llm.providers.claude_code import _parse_result

        raw = json.loads(_make_cli_json(model_id="claude-opus-4-6@20260401"))
        result = _parse_result(raw)
        assert result.model == "claude-opus-4-6@20260401"

    def test_parse_missing_fields_defaults(self) -> None:
        from sova.llm.providers.claude_code import _parse_result

        raw = {"result": "ok", "type": "result"}
        result = _parse_result(raw)
        assert result.text == "ok"
        assert result.cost_usd == Decimal("0")
        assert result.input_tokens == 0

    @pytest.mark.parametrize("usage", ["not-a-dict", [1, 2, 3], 42])
    def test_parse_survives_truthy_non_dict_usage(self, usage: object) -> None:
        from sova.llm.providers.claude_code import _parse_result

        raw = {"result": "ok", "type": "result", "usage": usage, "modelUsage": usage}
        result = _parse_result(raw)
        assert result.text == "ok"
        assert result.input_tokens == 0
        assert result.output_tokens == 0
        assert result.model == ""


# ---------------------------------------------------------------------------
# Cost tracking: record_cost()
# ---------------------------------------------------------------------------


# Uses the shared per-worker in-memory DB (see ``tests/conftest.py:reset_db_rows``).
@pytest.mark.usefixtures("reset_db_rows")
class TestRecordCost:
    async def test_record_cost_creates_entry(self) -> None:
        from sqlalchemy import select

        from sova.db.models import CostRecord
        from sova.db.session import get_session
        from sova.llm.cost import record_cost
        from sova.llm.models import LLMResult

        result = LLMResult(
            text="output",
            model="claude-opus-4-6",
            cost_usd=Decimal("1.50"),
            input_tokens=5000,
            output_tokens=2000,
            cache_read_tokens=100,
            cache_creation_tokens=500,
            duration_ms=15000,
        )

        record = await record_cost(
            result=result,
            phase="develop",
            issue="42",
            task_run_id=1,
        )

        assert record.model == "claude-opus-4-6"
        assert record.cost_usd == Decimal("1.50")
        assert record.input_tokens == 5000
        assert record.output_tokens == 2000
        assert record.cache_tokens == 600  # read + creation
        assert record.cache_read_tokens == 100
        assert record.cache_write_tokens == 500
        assert record.duration_ms == 15000
        assert record.task_run_id == 1
        assert record.phase == "develop"
        assert record.issue == "42"

        # Verify it was persisted
        async with await get_session() as session:
            stmt = select(CostRecord).where(CostRecord.issue == "42")
            rows = (await session.execute(stmt)).scalars().all()
            assert len(rows) == 1
            assert rows[0].cost_usd == Decimal("1.50")

    async def test_record_cost_persists_cost_source_and_reasoning_tokens(self) -> None:
        """record_cost() is the third CostRecord writer (TriageRole's sole caller);
        it must set cost_source/reasoning_tokens like the other two writers
        (WorkflowEngine._update_step_execution, agent_db._record_cost) or an
        unpriced triage run on litellm/ollama persists cost_usd=0 with NULL
        provenance, indistinguishable from legacy pre-#1128 data (issue #1128
        review, round 4)."""
        from sova.db.session import get_session
        from sova.llm.cost import record_cost
        from sova.llm.models import CostSource, LLMResult

        result = LLMResult(
            text="output",
            model="ollama/qwen3",
            cost_usd=Decimal("0"),
            cost_source=CostSource.FREE_LOCAL,
            input_tokens=100,
            output_tokens=50,
            reasoning_output_tokens=12,
        )

        record = await record_cost(result=result, phase="triage", issue="99")

        assert record.cost_source == "free_local"
        assert record.reasoning_tokens == 12

        async with await get_session() as session:
            refreshed = await session.get(type(record), record.id)
            assert refreshed.cost_source == "free_local"
            assert refreshed.reasoning_tokens == 12

    async def test_record_cost_without_task_run(self) -> None:
        from sova.llm.cost import record_cost
        from sova.llm.models import LLMResult

        result = LLMResult(text="output", model="sonnet", cost_usd=Decimal("0.01"))

        record = await record_cost(result=result, phase="triage", issue="10")

        assert record.task_run_id is None
        assert record.phase == "triage"

    async def test_record_cost_with_model_selection_reason(self) -> None:
        from sova.llm.cost import record_cost
        from sova.llm.models import LLMResult

        result = LLMResult(text="output", model="haiku", cost_usd=Decimal("0.005"))

        record = await record_cost(
            result=result,
            phase="triage",
            issue="55",
            model_selection_reason="role:triage->haiku",
        )

        assert record.model_selection_reason == "role:triage->haiku"

    async def test_record_cost_reason_defaults_to_none(self) -> None:
        from sova.llm.cost import record_cost
        from sova.llm.models import LLMResult

        result = LLMResult(text="output", model="opus", cost_usd=Decimal("0.50"))

        record = await record_cost(result=result, phase="develop", issue="56")

        assert record.model_selection_reason is None

    async def test_record_cost_cache_breakdown_zero_stored_as_zero(self) -> None:
        from sova.llm.cost import record_cost
        from sova.llm.models import LLMResult

        result = LLMResult(text="output", model="haiku", cost_usd=Decimal("0.01"), cache_creation_tokens=0)

        record = await record_cost(result=result, phase="triage", issue="57")

        assert record.cache_tokens == 0
        assert record.cache_read_tokens == 0
        assert record.cache_write_tokens == 0

    async def test_record_cost_cache_breakdown_partial_data(self) -> None:
        from sova.llm.cost import record_cost
        from sova.llm.models import LLMResult

        result = LLMResult(
            text="output",
            model="sonnet",
            cost_usd=Decimal("0.05"),
            cache_read_tokens=100,
            cache_creation_tokens=0,
        )

        record = await record_cost(result=result, phase="develop", issue="58")

        assert record.cache_tokens == 100
        assert record.cache_read_tokens == 100
        assert record.cache_write_tokens == 0

    async def test_record_cost_normalizes_prefixed_issue(self) -> None:
        from sqlalchemy import select

        from sova.db.models import CostRecord
        from sova.db.session import get_session
        from sova.llm.cost import record_cost
        from sova.llm.models import LLMResult

        result = LLMResult(text="output", model="sonnet", cost_usd=Decimal("0.10"))

        record = await record_cost(result=result, phase="develop", issue="#42")

        assert record.issue == "42"

        async with await get_session() as session:
            stmt = select(CostRecord).where(CostRecord.issue == "42")
            rows = (await session.execute(stmt)).scalars().all()
            assert any(r.cost_usd == Decimal("0.10") for r in rows)

    async def test_record_cost_persists_compression_savings(self) -> None:
        from sova.llm.cost import record_cost
        from sova.llm.models import LLMResult

        result = LLMResult(
            text="output",
            model="sonnet",
            cost_usd=Decimal("0.01"),
            input_tokens=1000,
            pre_compression_input_tokens=1075,
            tokens_saved=75,
        )

        record = await record_cost(result=result, phase="develop", issue="60")

        assert record.pre_compression_input_tokens == 1075
        assert record.tokens_saved == 75

    async def test_record_cost_compression_columns_default_null(self) -> None:
        from sova.llm.cost import record_cost
        from sova.llm.models import LLMResult

        result = LLMResult(text="output", model="sonnet", cost_usd=Decimal("0.01"))

        record = await record_cost(result=result, phase="develop", issue="61")

        assert record.pre_compression_input_tokens is None
        assert record.tokens_saved is None


# ---------------------------------------------------------------------------
# Streaming: invoke_streaming()
# ---------------------------------------------------------------------------


class TestInvokeStreaming:
    async def test_invoke_streaming_yields_events(self) -> None:
        from sova.llm.client import invoke_streaming

        stream_lines = [
            json.dumps({"type": "assistant", "message": {"content": [{"type": "text", "text": "Hello "}]}}),
            json.dumps({"type": "assistant", "message": {"content": [{"type": "text", "text": "Hello world"}]}}),
            json.dumps(
                {
                    "type": "result",
                    "subtype": "success",
                    "is_error": False,
                    "duration_ms": 3000,
                    "result": "Hello world",
                    "stop_reason": "end_turn",
                    "session_id": "stream-session",
                    "total_cost_usd": 0.03,
                    "usage": {
                        "input_tokens": 50,
                        "output_tokens": 20,
                        "cache_creation_input_tokens": 0,
                        "cache_read_input_tokens": 0,
                    },
                    "modelUsage": {"claude-sonnet-4-5@20250929": {"costUSD": 0.03}},
                }
            ),
        ]

        async def mock_readline():
            if stream_lines:
                line = stream_lines.pop(0)
                return (line + "\n").encode()
            return b""

        mock_proc = AsyncMock()
        mock_proc.stdout.readline = mock_readline
        mock_proc.returncode = 0
        mock_proc.wait = AsyncMock()

        with patch("sova.llm.providers.claude_code._start_streaming_process", return_value=mock_proc):
            events = []
            async for event in invoke_streaming("Say hello"):
                events.append(event)

        # Should have content events and a final result event
        assert any(e.type == "content" for e in events)
        result_events = [e for e in events if e.type == "result"]
        assert len(result_events) == 1
        assert result_events[0].result is not None
        assert result_events[0].result.text == "Hello world"
        assert result_events[0].result.cost_usd == Decimal("0.03")

    async def test_invoke_streaming_gates_budget_for_non_cap_provider(self) -> None:
        """A provider that cannot enforce max_budget_usd natively must not be called
        when the remaining budget is already exhausted."""
        from sova.llm import client
        from sova.llm.errors import BillingError
        from sova.llm.provider import LLMProvider

        class _NoCapProvider(LLMProvider):
            async def invoke(self, prompt, **kwargs):
                raise AssertionError("should not be called")

            async def invoke_streaming(self, prompt, **kwargs):
                raise AssertionError("should not be called")
                yield  # pragma: no cover

            async def check_available(self):
                return True, "ok"

        client.set_provider(_NoCapProvider())
        with pytest.raises(BillingError):
            async for _event in client.invoke_streaming("Say hello", max_budget_usd=Decimal("0")):
                pass


# ---------------------------------------------------------------------------
# Provider abstraction
# ---------------------------------------------------------------------------


class TestLLMProvider:
    def test_abc_cannot_instantiate(self) -> None:
        from sova.llm.provider import LLMProvider

        with pytest.raises(TypeError):
            LLMProvider()  # type: ignore[abstract]

    def test_create_provider_default(self) -> None:
        from sova.config.models import LLMConfig
        from sova.llm.provider import create_provider
        from sova.llm.providers.claude_code import ClaudeCodeProvider

        provider = create_provider(LLMConfig())
        assert isinstance(provider, ClaudeCodeProvider)

    def test_create_provider_unknown(self) -> None:
        from sova.config.models import LLMConfig
        from sova.llm.provider import create_provider

        # model_construct bypasses the provider Literal so the defensive
        # ValueError branch stays reachable from a test.
        with pytest.raises(ValueError, match="Unknown LLM provider") as exc_info:
            create_provider(LLMConfig.model_construct(provider="nonexistent"))
        message = str(exc_info.value)
        for name in ("claude-code", "litellm", "hybrid", "anthropic", "openai", "ollama", "vertex"):
            assert name in message

    def test_create_provider_hybrid(self) -> None:
        from sova.config.models import LLMConfig
        from sova.llm.provider import create_provider

        with patch.dict("sys.modules", {"litellm": MagicMock(__version__="1.0.0")}):
            import sova.llm.litellm_provider as llm_mod

            llm_mod._HAS_LITELLM = True
            llm_mod.litellm = MagicMock()
            from sova.llm.litellm_provider import LiteLLMProvider

            provider = create_provider(LLMConfig(provider="hybrid"))
            assert isinstance(provider, LiteLLMProvider)

    @pytest.mark.parametrize(
        ("provider_type", "model"),
        [
            ("openai", "gpt-5"),
            ("ollama", "ollama/llama3.1"),
            ("vertex", "vertex_ai/gemini-2.5-pro"),
        ],
    )
    def test_create_provider_vendor_types(self, provider_type: str, model: str) -> None:
        from sova.config.models import LLMConfig
        from sova.llm.provider import create_provider

        with patch.dict("sys.modules", {"litellm": MagicMock(__version__="1.0.0")}):
            import sova.llm.litellm_provider as llm_mod

            llm_mod._HAS_LITELLM = True
            llm_mod.litellm = MagicMock()
            from sova.llm.litellm_provider import LiteLLMProvider

            provider = create_provider(LLMConfig(provider=provider_type, model=model))
            assert isinstance(provider, LiteLLMProvider)
            assert provider.model == model

    def test_create_provider_vendor_type_requires_model(self) -> None:
        from sova.config.models import LLMConfig

        with pytest.raises(ValueError, match="requires an explicit llm.model"):
            LLMConfig(provider="ollama")

    def test_create_provider_openai_never_mutates_process_environment(self) -> None:
        """A resolved openai credential must reach LiteLLM via api_key=, never os.environ (#1148).

        Mutating os.environ["OPENAI_API_KEY"] would leak the credential to
        every other subprocess SOVA spawns (including sandboxed coding-agent
        runtimes), not just the LiteLLM call it was resolved for.
        """
        from sova.config.models import LLMConfig
        from sova.llm.provider import create_provider

        with (
            patch.dict(os.environ, {}, clear=True),
            patch.dict("sys.modules", {"litellm": MagicMock(__version__="1.0.0")}),
            patch("sova.llm.keyring_store.get_secret", return_value="sk-resolved-openai-key"),
        ):
            import sova.llm.litellm_provider as llm_mod

            llm_mod._HAS_LITELLM = True
            llm_mod.litellm = MagicMock()

            provider = create_provider(LLMConfig(provider="openai", model="gpt-5"))

            assert "OPENAI_API_KEY" not in os.environ
        assert provider.api_key == "sk-resolved-openai-key"

    def test_create_provider_openai_api_key_scoped_to_project_and_provider(self, tmp_path: Path) -> None:
        """The keyring lookup for openai's api_key must use a (project, provider)-scoped name."""
        from sova.config.models import LLMConfig
        from sova.llm.provider import create_provider

        with (
            patch.dict("sys.modules", {"litellm": MagicMock(__version__="1.0.0")}),
            patch("sova.llm.keyring_store.get_secret") as mock_get_secret,
        ):
            import sova.llm.litellm_provider as llm_mod

            llm_mod._HAS_LITELLM = True
            llm_mod.litellm = MagicMock()
            mock_get_secret.return_value = None

            create_provider(LLMConfig(provider="openai", model="gpt-5"), project_dir=tmp_path / "proj-a")

        scoped_call = mock_get_secret.call_args_list[0]
        name = scoped_call.args[0]
        # Exact match: tmp_path's directory is named after this test, which
        # itself contains "openai", so a substring check could never fail.
        assert name == f"llm.api_key:openai:{(tmp_path / 'proj-a').resolve()}"

    def test_create_provider_two_projects_do_not_share_openai_key_lookup(self, tmp_path: Path) -> None:
        """Two projects must resolve distinct scoped keyring names for the same provider."""
        from sova.config.models import LLMConfig
        from sova.llm.provider import create_provider

        with (
            patch.dict("sys.modules", {"litellm": MagicMock(__version__="1.0.0")}),
            patch("sova.llm.keyring_store.get_secret", return_value=None) as mock_get_secret,
        ):
            import sova.llm.litellm_provider as llm_mod

            llm_mod._HAS_LITELLM = True
            llm_mod.litellm = MagicMock()

            create_provider(LLMConfig(provider="openai", model="gpt-5"), project_dir=tmp_path / "proj-a")
            name_a = mock_get_secret.call_args_list[0].args[0]
            mock_get_secret.reset_mock()
            create_provider(LLMConfig(provider="openai", model="gpt-5"), project_dir=tmp_path / "proj-b")
            name_b = mock_get_secret.call_args_list[0].args[0]

        assert name_a != name_b

    def test_get_provider_default(self) -> None:
        from sova.llm.client import get_provider
        from sova.llm.providers.claude_code import ClaudeCodeProvider

        provider = get_provider()
        assert isinstance(provider, ClaudeCodeProvider)

    def test_set_provider(self) -> None:
        from sova.llm.client import get_provider, set_provider
        from sova.llm.provider import LLMProvider

        class FakeProvider(LLMProvider):
            async def invoke(self, prompt, **kwargs):
                return LLMResult(text="fake", model="fake")

            async def invoke_streaming(self, prompt, **kwargs):
                yield StreamEvent(type="result", text="fake")

            async def check_available(self):
                return True, "fake"

        fake = FakeProvider()
        set_provider(fake)
        assert get_provider() is fake

    def test_normalize_model_name_claude_code(self) -> None:
        from sova.llm.providers.claude_code import ClaudeCodeProvider

        p = ClaudeCodeProvider()
        assert p.normalize_model_name("fast") == "sonnet"
        assert p.normalize_model_name("smart") == "opus"
        assert p.normalize_model_name("cheap") == "haiku"
        assert p.normalize_model_name("opus") == "opus"

    async def test_check_available_claude_found(self) -> None:
        from sova.llm.providers.claude_code import ClaudeCodeProvider
        from sova.utils.shell import ShellResult

        p = ClaudeCodeProvider()
        with (
            patch("sova.llm.providers.claude_code.shutil.which", return_value="/usr/local/bin/claude"),
            patch(
                "sova.llm.providers.claude_code.run",
                new_callable=AsyncMock,
                return_value=ShellResult(returncode=0, stdout="1.0.0\n", stderr=""),
            ),
        ):
            available, detail = await p.check_available()
            assert available is True
            assert "1.0.0" in detail

    async def test_check_available_claude_not_found(self) -> None:
        from sova.llm.providers.claude_code import ClaudeCodeProvider

        p = ClaudeCodeProvider()
        with patch("sova.llm.providers.claude_code.shutil.which", return_value=None):
            available, detail = await p.check_available()
            assert available is False
            assert "not found" in detail

    def test_normalize_model_name_base_default(self) -> None:
        from sova.llm.provider import LLMProvider

        class MinimalProvider(LLMProvider):
            async def invoke(self, prompt, **kwargs):
                return LLMResult(text="", model="")

            async def invoke_streaming(self, prompt, **kwargs):
                yield StreamEvent(type="result", text="")

            async def check_available(self):
                return True, ""

        p = MinimalProvider()
        assert p.normalize_model_name("opus") == "opus"
        assert p.normalize_model_name("anything") == "anything"

    def test_capabilities_default_conservative(self) -> None:
        """A provider that doesn't override capabilities is assumed unreliable."""
        from sova.llm.provider import LLMProvider, ProviderCapabilities

        class MinimalProvider(LLMProvider):
            async def invoke(self, prompt, **kwargs):
                return LLMResult(text="", model="")

            async def invoke_streaming(self, prompt, **kwargs):
                yield StreamEvent(type="result", text="")

            async def check_available(self):
                return True, ""

        p = MinimalProvider()
        assert p.capabilities == ProviderCapabilities(
            supports_cli_fallback=False,
            supports_budget_cap=False,
            reports_cost=False,
            dynamic_models=False,
            runs_commands_with_tools=False,
        )

    async def test_check_available_version_fails(self) -> None:
        from sova.llm.providers.claude_code import ClaudeCodeProvider
        from sova.utils.shell import ShellResult

        p = ClaudeCodeProvider()
        with (
            patch("sova.llm.providers.claude_code.shutil.which", return_value="/usr/local/bin/claude"),
            patch(
                "sova.llm.providers.claude_code.run",
                new_callable=AsyncMock,
                return_value=ShellResult(returncode=1, stdout="", stderr="error"),
            ),
        ):
            available, detail = await p.check_available()
            assert available is False
            assert "failed" in detail

    def test_parse_json_output_invalid_json(self) -> None:
        from sova.llm.providers.claude_code import _parse_json_output

        with pytest.raises(RuntimeError, match="Failed to parse Claude CLI JSON"):
            _parse_json_output("not valid json {{{")

    def test_build_args_is_shared_cli_args_builder(self) -> None:
        """The provider re-exports the shared builder under its historical name.

        Behaviour of the builder itself is covered in tests/test_cli_args.py;
        this identity assertion is what makes that coverage apply here too.
        """
        from sova.llm.cli_args import build_claude_cli_args
        from sova.llm.providers.claude_code import _build_args

        assert _build_args is build_claude_cli_args

    async def test_invoke_command_delegates_to_invoke(self) -> None:
        from sova.llm.provider import LLMProvider

        class TrackingProvider(LLMProvider):
            def __init__(self):
                self.last_prompt = ""

            async def invoke(self, prompt, **kwargs):
                self.last_prompt = prompt
                return LLMResult(text="ok", model="test")

            async def invoke_streaming(self, prompt, **kwargs):
                yield StreamEvent(type="result", text="ok")

            async def check_available(self):
                return True, "test"

        p = TrackingProvider()
        result = await p.invoke_command("/develop", args="42")
        assert p.last_prompt == "/develop 42"
        assert result.text == "ok"


# ---------------------------------------------------------------------------
# get_model_capabilities (layer-1 + layer-2 composition, issue #1038)
# ---------------------------------------------------------------------------


class TestGetModelCapabilities:
    async def test_both_layers_available(self) -> None:
        from sova.llm.models import ModelFamily, ModelInfo
        from sova.llm.provider import get_model_capabilities

        fake_runtime = AsyncMock()
        fake_runtime.list_available_models = AsyncMock(return_value=["claude-opus-5"])

        fake_provider = AsyncMock()
        fake_provider.check_available = AsyncMock(return_value=(True, "ok"))
        fake_provider.list_available_models = AsyncMock(
            return_value=[
                ModelInfo(
                    id="claude-sonnet-5", family=ModelFamily.ANTHROPIC, tier="", display_name="", source="curated"
                )
            ]
        )

        with (
            patch("sova.ipc.runtime.get_runtime", return_value=fake_runtime),
            patch("sova.llm.client.get_provider", return_value=fake_provider),
        ):
            caps = await get_model_capabilities()

        assert caps == {"layer1": ["claude-opus-5"], "layer2": ["claude-sonnet-5"]}

    async def test_layer1_unavailable_layer2_available(self) -> None:
        """A bare API key (layer2 works) with no coding-agent runtime installed (layer1 does not)."""
        from sova.llm.models import ModelFamily, ModelInfo
        from sova.llm.provider import get_model_capabilities

        fake_runtime = AsyncMock()
        fake_runtime.list_available_models = AsyncMock(return_value=None)

        fake_provider = AsyncMock()
        fake_provider.check_available = AsyncMock(return_value=(True, "ok"))
        fake_provider.list_available_models = AsyncMock(
            return_value=[
                ModelInfo(
                    id="claude-sonnet-5", family=ModelFamily.ANTHROPIC, tier="", display_name="", source="curated"
                )
            ]
        )

        with (
            patch("sova.ipc.runtime.get_runtime", return_value=fake_runtime),
            patch("sova.llm.client.get_provider", return_value=fake_provider),
        ):
            caps = await get_model_capabilities()

        assert caps == {"layer1": "unavailable", "layer2": ["claude-sonnet-5"]}

    async def test_both_layers_unavailable(self) -> None:
        from sova.llm.provider import get_model_capabilities

        fake_runtime = AsyncMock()
        fake_runtime.list_available_models = AsyncMock(return_value=None)

        fake_provider = AsyncMock()
        fake_provider.check_available = AsyncMock(return_value=(False, "not configured"))

        with (
            patch("sova.ipc.runtime.get_runtime", return_value=fake_runtime),
            patch("sova.llm.client.get_provider", return_value=fake_provider),
        ):
            caps = await get_model_capabilities()

        assert caps == {"layer1": "unavailable", "layer2": "unavailable"}

    async def test_layer2_failure_does_not_hide_layer1(self) -> None:
        """One layer raising must degrade that layer only, never the whole view."""
        from sova.llm.provider import get_model_capabilities

        fake_runtime = AsyncMock()
        fake_runtime.list_available_models = AsyncMock(return_value=["claude-opus-5"])

        fake_provider = AsyncMock()
        fake_provider.check_available = AsyncMock(side_effect=ValueError("unknown provider type"))

        with (
            patch("sova.ipc.runtime.get_runtime", return_value=fake_runtime),
            patch("sova.llm.client.get_provider", return_value=fake_provider),
        ):
            caps = await get_model_capabilities()

        assert caps == {"layer1": ["claude-opus-5"], "layer2": "unavailable"}

    async def test_layer1_failure_does_not_hide_layer2(self) -> None:
        from sova.llm.models import ModelFamily, ModelInfo
        from sova.llm.provider import get_model_capabilities

        fake_runtime = AsyncMock()
        fake_runtime.list_available_models = AsyncMock(side_effect=RuntimeError("probe exploded"))

        fake_provider = AsyncMock()
        fake_provider.check_available = AsyncMock(return_value=(True, "ok"))
        fake_provider.list_available_models = AsyncMock(
            return_value=[
                ModelInfo(
                    id="claude-sonnet-5", family=ModelFamily.ANTHROPIC, tier="", display_name="", source="curated"
                )
            ]
        )

        with (
            patch("sova.ipc.runtime.get_runtime", return_value=fake_runtime),
            patch("sova.llm.client.get_provider", return_value=fake_provider),
        ):
            caps = await get_model_capabilities()

        assert caps == {"layer1": "unavailable", "layer2": ["claude-sonnet-5"]}

    async def test_hanging_layer_times_out_as_unavailable(self) -> None:
        """Neither layer's enumeration has an internal timeout, so this view bounds both."""
        from sova.llm import provider as provider_mod
        from sova.llm.provider import get_model_capabilities

        async def never_returns() -> list[str]:
            await asyncio.sleep(60)
            return ["never"]

        fake_runtime = AsyncMock()
        fake_runtime.list_available_models = never_returns

        fake_provider = AsyncMock()
        fake_provider.check_available = AsyncMock(return_value=(False, "not configured"))

        with (
            patch.object(provider_mod, "CAPABILITY_PROBE_TIMEOUT", 0.01),
            patch("sova.ipc.runtime.get_runtime", return_value=fake_runtime),
            patch("sova.llm.client.get_provider", return_value=fake_provider),
        ):
            caps = await get_model_capabilities()

        assert caps == {"layer1": "unavailable", "layer2": "unavailable"}


# ---------------------------------------------------------------------------
# _assert_command_exists
# ---------------------------------------------------------------------------


class TestAssertCommandExists:
    def test_valid_command_exists(self, tmp_path: Path) -> None:
        from sova.llm.provider import _assert_command_exists

        cmd_dir = tmp_path / ".claude" / "commands"
        cmd_dir.mkdir(parents=True)
        (cmd_dir / "develop.md").write_text("# develop")

        assert _assert_command_exists("/develop", tmp_path) == cmd_dir / "develop.md"

    def test_command_file_missing(self, tmp_path: Path) -> None:
        from sova.llm.provider import _assert_command_exists

        cmd_dir = tmp_path / ".claude" / "commands"
        cmd_dir.mkdir(parents=True)
        with pytest.raises(RuntimeError, match="not found"):
            _assert_command_exists("/develop", tmp_path)

    @pytest.mark.parametrize(
        "command",
        [
            pytest.param("/", id="empty-name"),
            pytest.param("/../../etc/passwd", id="path-traversal"),
            pytest.param("/foo/bar", id="slash-in-name"),
            pytest.param("/foo\\bar", id="backslash-in-name"),
        ],
    )
    def test_invalid_name_rejected(self, tmp_path: Path, command: str) -> None:
        from sova.llm.provider import _assert_command_exists

        with pytest.raises(RuntimeError, match="Invalid slash command"):
            _assert_command_exists(command, tmp_path)

    def test_missing_command_restored_from_primary_root(self, tmp_path: Path) -> None:
        from sova.llm.provider import _assert_command_exists

        cwd = tmp_path / "worktree"
        cwd.mkdir()
        cmd_dir = cwd / ".claude" / "commands"
        cmd_dir.mkdir(parents=True)

        primary = tmp_path / "primary"
        primary.mkdir()
        primary_cmd_dir = primary / ".claude" / "commands"
        primary_cmd_dir.mkdir(parents=True)
        (primary_cmd_dir / "develop.md").write_text("# develop")

        def fake_ensure(project_root: Path, wt: Path) -> None:
            src = project_root / ".claude" / "commands" / "develop.md"
            dst = wt / ".claude" / "commands" / "develop.md"
            if src.is_file():
                dst.write_text(src.read_text())

        with patch("sova.llm.provider._resolve_primary_root", return_value=primary):
            with patch("sova.git.worktree.ensure_claude_artifacts", side_effect=fake_ensure):
                restored = _assert_command_exists("/develop", cwd)

        assert restored == cmd_dir / "develop.md"
        assert restored.read_text() == "# develop"

    def test_missing_command_restoration_fails_still_raises(self, tmp_path: Path) -> None:
        from sova.llm.provider import _assert_command_exists

        cwd = tmp_path / "worktree"
        cwd.mkdir()
        cmd_dir = cwd / ".claude" / "commands"
        cmd_dir.mkdir(parents=True)

        with patch("sova.llm.provider._resolve_primary_root", return_value=tmp_path / "primary"):
            with patch("sova.git.worktree.ensure_claude_artifacts", side_effect=OSError("fail")):
                with pytest.raises(RuntimeError, match="not found"):
                    _assert_command_exists("/develop", cwd)

    def test_missing_command_no_primary_root_raises(self, tmp_path: Path) -> None:
        from sova.llm.provider import _assert_command_exists

        cwd = tmp_path / "worktree"
        cwd.mkdir()
        cmd_dir = cwd / ".claude" / "commands"
        cmd_dir.mkdir(parents=True)

        with patch("sova.llm.provider._resolve_primary_root", return_value=None):
            with pytest.raises(RuntimeError, match="not found"):
                _assert_command_exists("/develop", cwd)


class TestResolvePrimaryRoot:
    def test_returns_root_from_absolute_git_common_dir(self, tmp_path: Path) -> None:
        from sova.llm.provider import _resolve_primary_root

        primary_root = tmp_path / "primary"
        primary_root.mkdir()
        common_dir = primary_root / ".git"
        common_dir.mkdir()

        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=0, stdout=str(common_dir) + "\n")
            result = _resolve_primary_root(tmp_path / "worktree")

        assert result == primary_root

    def test_returns_root_from_relative_git_common_dir(self, tmp_path: Path) -> None:
        from sova.llm.provider import _resolve_primary_root

        cwd = tmp_path / "worktree"
        cwd.mkdir()
        primary_root = tmp_path / "primary"
        primary_root.mkdir()
        git_dir = primary_root / ".git"
        git_dir.mkdir()

        rel_path = os.path.relpath(git_dir, cwd)
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=0, stdout=rel_path + "\n")
            result = _resolve_primary_root(cwd)

        assert result == primary_root

    def test_returns_none_when_root_equals_cwd(self, tmp_path: Path) -> None:
        from sova.llm.provider import _resolve_primary_root

        cwd = tmp_path / "repo"
        cwd.mkdir()
        git_dir = cwd / ".git"
        git_dir.mkdir()

        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=0, stdout=str(git_dir) + "\n")
            result = _resolve_primary_root(cwd)

        assert result is None

    def test_returns_none_on_git_failure(self, tmp_path: Path) -> None:
        from sova.llm.provider import _resolve_primary_root

        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=128, stdout="")
            result = _resolve_primary_root(tmp_path)

        assert result is None

    def test_returns_none_on_exception(self, tmp_path: Path) -> None:
        from sova.llm.provider import _resolve_primary_root

        with patch("subprocess.run", side_effect=OSError("git not found")):
            result = _resolve_primary_root(tmp_path)

        assert result is None


# ---------------------------------------------------------------------------
# Config: LLMConfig
# ---------------------------------------------------------------------------


class TestLLMConfig:
    def test_default_provider(self) -> None:
        from sova.config.models import LLMConfig

        cfg = LLMConfig()
        assert cfg.provider == "claude-code"
        assert cfg.model == ""
        assert cfg.fallback_model == ""
        assert cfg.api_base == ""

    def test_project_config_has_llm(self) -> None:
        from sova.config.models import LLMConfig, ProjectConfig

        cfg = ProjectConfig()
        assert isinstance(cfg.llm, LLMConfig)
        assert cfg.llm.provider == "claude-code"

    def test_load_from_toml(self, tmp_path: Path) -> None:
        from sova.config.loader import load_config

        toml_file = tmp_path / "sova.toml"
        toml_file.write_text('[llm]\nprovider = "claude-code"\n')
        cfg = load_config(tmp_path)
        assert cfg.llm.provider == "claude-code"

    def test_litellm_config(self) -> None:
        from sova.config.models import LLMConfig

        cfg = LLMConfig(
            provider="litellm",
            model="gpt-4o",
            fallback_model="ollama/qwen3-coder:32b",
            api_base="http://localhost:4000",
        )
        assert cfg.provider == "litellm"
        assert cfg.model == "gpt-4o"
        assert cfg.fallback_model == "ollama/qwen3-coder:32b"

    def test_litellm_defaults_model(self) -> None:
        from sova.config.models import LLMConfig

        cfg = LLMConfig(provider="litellm")
        assert cfg.model == "claude-sonnet-4-6"


# ---------------------------------------------------------------------------
# Module exports
# ---------------------------------------------------------------------------


class TestProviderInitFromConfig:
    def test_init_provider_from_config(self, tmp_path: Path) -> None:
        """Provider is initialized from config when _init_llm_provider is called."""
        from sova.cli.app import _init_llm_provider
        from sova.llm.client import get_provider
        from sova.llm.providers.claude_code import ClaudeCodeProvider

        toml_file = tmp_path / "sova.toml"
        toml_file.write_text('[llm]\nprovider = "claude-code"\n')

        with patch("sova.cli.app.load_config") as mock_load:
            from sova.config.models import ProjectConfig

            mock_load.return_value = ProjectConfig(llm={"provider": "claude-code"})
            _init_llm_provider()

        provider = get_provider()
        assert isinstance(provider, ClaudeCodeProvider)

    def test_init_provider_unknown_raises(self, tmp_path: Path) -> None:
        """Unknown provider type raises ValueError (not silently swallowed)."""
        from sova.config.models import LLMConfig
        from sova.llm.provider import create_provider

        with pytest.raises(ValueError, match="Unknown LLM provider"):
            create_provider(LLMConfig.model_construct(provider="nonexistent"))

    def test_init_llm_provider_makes_no_network_calls(self) -> None:
        """Regression guard for R7: startup init must stay network-call-free.

        _init_llm_provider only constructs objects (load_config is a local DB
        read, create_provider/create_runtime build lazy objects). If a future
        change adds a live availability probe here, this test fails loudly
        instead of the probe silently running on every command.
        """
        import socket

        from sova.cli.app import _init_llm_provider
        from sova.config.models import ProjectConfig

        with (
            patch("sova.cli.app.load_config", return_value=ProjectConfig(llm={"provider": "claude-code"})),
            patch.object(socket.socket, "connect") as connect,
        ):
            _init_llm_provider()

        connect.assert_not_called()

    async def test_spawn_direct_makes_no_network_calls_before_exec(self, tmp_path: Path) -> None:
        """Regression guard for R7: spawn_direct must not probe the network.

        The subprocess boundary (asyncio.create_subprocess_exec) is a local
        exec, not a network call; only a live socket connection would
        indicate a regression toward startup availability probing.
        """
        import socket

        from sova.ipc.runtime import spawn_direct

        with patch.object(socket.socket, "connect") as connect:
            proc = await spawn_direct(["true"], cwd=str(tmp_path))
        await proc.stop()

        connect.assert_not_called()


class TestReloadProviderCapabilityWarning:
    """reload_provider is the single chokepoint (CLI callback, dashboard lifespan,
    settings hot-reload) that must warn when the active provider can't be trusted
    to report real cost, since that makes the dollar-based budget guard blind (R6).
    """

    def test_warns_when_reports_cost_false(self) -> None:
        """A provider declaring reports_cost=False must warn at the chokepoint.

        Stubs create_provider rather than standing up LiteLLM: the concrete
        capability values are asserted in TestLiteLLMProvider.test_capabilities,
        and mutating litellm_provider's module globals here would leak an
        import-guard override into every later test in the session.
        """
        from sova.config.models import ProjectConfig
        from sova.llm import ProviderCapabilities
        from sova.llm.client import reload_provider, reset_provider_warning_state

        stub = MagicMock(capabilities=ProviderCapabilities(reports_cost=False))
        reset_provider_warning_state()
        with (
            patch("sova.llm.client.create_provider", return_value=stub),
            patch("sova.llm.client.log") as mock_log,
        ):
            reload_provider(ProjectConfig(llm={"provider": "litellm"}))

        mock_log.warning.assert_called_once()
        assert mock_log.warning.call_args[0][0] == "llm.provider_reports_cost_false"
        assert mock_log.warning.call_args[1]["provider"] == "litellm"

    def test_warning_suppressed_on_repeat_call_same_provider_type(self) -> None:
        """A second reload_provider() with the same reports_cost=False provider type must not re-warn."""
        from sova.config.models import ProjectConfig
        from sova.llm import ProviderCapabilities
        from sova.llm.client import reload_provider, reset_provider_warning_state

        stub = MagicMock(capabilities=ProviderCapabilities(reports_cost=False))
        reset_provider_warning_state()
        with (
            patch("sova.llm.client.create_provider", return_value=stub),
            patch("sova.llm.client.log") as mock_log,
        ):
            reload_provider(ProjectConfig(llm={"provider": "litellm"}))
            reload_provider(ProjectConfig(llm={"provider": "litellm"}))

        mock_log.warning.assert_called_once()

    def test_no_warning_when_reports_cost_true(self) -> None:
        from sova.config.models import ProjectConfig
        from sova.llm.client import reload_provider, reset_provider_warning_state

        reset_provider_warning_state()
        with patch("sova.llm.client.log") as mock_log:
            reload_provider(ProjectConfig(llm={"provider": "claude-code"}))

        mock_log.warning.assert_not_called()


class TestModuleExports:
    def test_imports(self) -> None:
        from sova.llm import (
            LLMProvider,
            LLMResult,
            ProviderCapabilities,
            StreamEvent,
            create_provider,
            get_provider,
            invoke,
            invoke_command,
            invoke_streaming,
            record_cost,
            reset_provider,
            set_provider,
        )

        assert callable(invoke)
        assert callable(invoke_command)
        assert callable(invoke_streaming)
        assert callable(record_cost)
        assert callable(reset_provider)
        assert callable(create_provider)
        assert callable(get_provider)
        assert callable(set_provider)
        assert LLMResult is not None
        assert StreamEvent is not None
        assert LLMProvider is not None
        # A third-party provider overriding LLMProvider.capabilities needs the
        # return type from the same package it imports the ABC from.
        assert ProviderCapabilities is not None


# ---------------------------------------------------------------------------
# ClaudeCodeProvider
# ---------------------------------------------------------------------------


class TestClaudeCodeProvider:
    @pytest.fixture
    def mock_run(self):
        with patch("sova.llm.providers.claude_code.run", new_callable=AsyncMock) as mock:
            yield mock

    def test_capabilities(self) -> None:
        from sova.llm.providers.claude_code import ClaudeCodeProvider

        caps = ClaudeCodeProvider().capabilities
        assert caps.supports_cli_fallback is True
        assert caps.supports_budget_cap is True
        assert caps.reports_cost is True
        assert caps.dynamic_models is True

    async def test_invoke(self, mock_run: AsyncMock) -> None:
        from sova.llm.providers.claude_code import ClaudeCodeProvider
        from sova.utils.shell import ShellResult

        mock_run.return_value = ShellResult(
            returncode=0,
            stdout=_make_cli_json(result_text="Provider output"),
            stderr="",
        )

        provider = ClaudeCodeProvider()
        result = await provider.invoke("Hello")

        assert result.text == "Provider output"
        assert result.cost_usd == Decimal("0.05")

    async def test_invoke_with_model(self, mock_run: AsyncMock) -> None:
        from sova.llm.providers.claude_code import ClaudeCodeProvider
        from sova.utils.shell import ShellResult

        mock_run.return_value = ShellResult(
            returncode=0,
            stdout=_make_cli_json(),
            stderr="",
        )

        provider = ClaudeCodeProvider()
        await provider.invoke("Hello", model="sonnet")

        call_args = mock_run.call_args[0]
        assert "--model" in call_args
        assert "sonnet" in call_args

    async def test_invoke_sends_prompt_via_stdin_not_argv(self, mock_run: AsyncMock) -> None:
        """The prompt must never appear on argv; it is sent over stdin instead."""
        from sova.llm.providers.claude_code import ClaudeCodeProvider
        from sova.utils.shell import ShellResult

        mock_run.return_value = ShellResult(
            returncode=0,
            stdout=_make_cli_json(),
            stderr="",
        )

        provider = ClaudeCodeProvider()
        await provider.invoke("secret prompt text")

        call_args = mock_run.call_args[0]
        assert "secret prompt text" not in call_args
        assert mock_run.call_args.kwargs.get("stdin") == "secret prompt text"

    async def test_invoke_with_system_prompt_writes_temp_file_not_argv(
        self, mock_run: AsyncMock, tmp_path: Path
    ) -> None:
        """The system prompt must never appear on argv either; it goes to a temp file."""
        from sova.llm.providers.claude_code import ClaudeCodeProvider
        from sova.utils.shell import ShellResult

        mock_run.return_value = ShellResult(returncode=0, stdout=_make_cli_json(), stderr="")

        sp_path = tmp_path / "sova-system-prompt-test.txt"
        with patch("sova.llm.providers.claude_code.write_system_prompt_file", return_value=sp_path) as mock_write:
            provider = ClaudeCodeProvider()
            await provider.invoke("Hello", system_prompt="Be a planner")

        mock_write.assert_called_once_with("Be a planner")
        call_args = mock_run.call_args[0]
        assert "--system-prompt-file" in call_args
        idx = call_args.index("--system-prompt-file")
        assert call_args[idx + 1] == str(sp_path)
        assert "--system-prompt" not in call_args
        assert "Be a planner" not in call_args

    async def test_invoke_deletes_system_prompt_temp_file_after_call(self, mock_run: AsyncMock, tmp_path: Path) -> None:
        from sova.llm.providers.claude_code import ClaudeCodeProvider
        from sova.utils.shell import ShellResult

        mock_run.return_value = ShellResult(returncode=0, stdout=_make_cli_json(), stderr="")

        sp_path = tmp_path / "sova-system-prompt-cleanup.txt"
        sp_path.write_text("temp", encoding="utf-8")
        with patch("sova.llm.providers.claude_code.write_system_prompt_file", return_value=sp_path):
            provider = ClaudeCodeProvider()
            await provider.invoke("Hello", system_prompt="Be a planner")

        assert not sp_path.exists()

    async def test_invoke_deletes_system_prompt_temp_file_even_on_failure(
        self, mock_run: AsyncMock, tmp_path: Path
    ) -> None:
        from sova.llm.providers.claude_code import ClaudeCodeProvider

        mock_run.side_effect = RuntimeError("boom")

        sp_path = tmp_path / "sova-system-prompt-fail.txt"
        sp_path.write_text("temp", encoding="utf-8")
        with patch("sova.llm.providers.claude_code.write_system_prompt_file", return_value=sp_path):
            provider = ClaudeCodeProvider()
            with pytest.raises(RuntimeError):
                await provider.invoke("Hello", system_prompt="Be a planner")

        assert not sp_path.exists()

    async def test_invoke_without_system_prompt_does_not_write_temp_file(self, mock_run: AsyncMock) -> None:
        from sova.llm.providers.claude_code import ClaudeCodeProvider
        from sova.utils.shell import ShellResult

        mock_run.return_value = ShellResult(returncode=0, stdout=_make_cli_json(), stderr="")

        with patch("sova.llm.providers.claude_code.write_system_prompt_file") as mock_write:
            provider = ClaudeCodeProvider()
            await provider.invoke("Hello")

        mock_write.assert_not_called()

    async def test_isolated_invoke_replaces_the_agent_system_prompt(self, mock_run: AsyncMock) -> None:
        """An isolated call with no system prompt of its own gets the tool-free one, not the CLI default (#1547)."""
        from sova.llm.cli_args import ISOLATED_SYSTEM_PROMPT
        from sova.llm.providers.claude_code import ClaudeCodeProvider
        from sova.utils.shell import ShellResult

        mock_run.return_value = ShellResult(returncode=0, stdout=_make_cli_json(), stderr="")

        await ClaudeCodeProvider().invoke("Review this diff", tools=False)

        call_args = mock_run.call_args[0]
        assert call_args[call_args.index("--system-prompt") + 1] == ISOLATED_SYSTEM_PROMPT
        assert "--tools" in call_args

    async def test_isolated_invoke_spawns_in_one_fixed_neutral_directory(
        self, mock_run: AsyncMock, tmp_path: Path
    ) -> None:
        """Every isolated call runs from the same empty non-git directory, never the caller's checkout (#1549)."""
        from sova.llm.providers.claude_code import ClaudeCodeProvider
        from sova.utils.shell import ShellResult

        mock_run.return_value = ShellResult(returncode=0, stdout=_make_cli_json(), stderr="")
        checkout = tmp_path / "checkout"
        checkout.mkdir()

        await ClaudeCodeProvider().invoke("Review this diff", cwd=checkout, tools=False)
        await ClaudeCodeProvider().invoke("Review this diff", cwd=None, tools=False)

        spawn_dirs = [Path(call.kwargs["cwd"]) for call in mock_run.call_args_list]
        assert spawn_dirs[0] == spawn_dirs[1]
        neutral = spawn_dirs[0]
        # conftest redirects Path.home() to a per-test fake home and unsets XDG_CACHE_HOME.
        assert neutral == Path.home() / ".cache" / "sova" / "isolated-cwd"
        assert neutral.is_dir()
        assert list(neutral.iterdir()) == []
        assert checkout not in neutral.parents
        assert not any((d / ".git").exists() for d in (neutral, *neutral.parents))

    async def test_isolated_invoke_fails_when_the_neutral_directory_cannot_be_created(
        self, mock_run: AsyncMock, tmp_path: Path
    ) -> None:
        """An uncreatable directory raises instead of quietly spawning in the caller's checkout."""
        from sova.llm.errors import ConfigurationError
        from sova.llm.providers.claude_code import ClaudeCodeProvider

        blocked_home = tmp_path / "home"
        blocked_home.mkdir()
        (blocked_home / ".cache").write_text("not a directory", encoding="utf-8")

        with (
            patch.object(Path, "home", return_value=blocked_home),
            pytest.raises(ConfigurationError, match="Cannot create the isolated Claude CLI working directory"),
        ):
            await ClaudeCodeProvider().invoke("Review this diff", cwd=tmp_path, tools=False)

        mock_run.assert_not_called()

    async def test_isolated_invoke_fails_when_the_neutral_directory_is_inside_a_git_worktree(
        self, mock_run: AsyncMock, tmp_path: Path
    ) -> None:
        """A home kept under Git would make the fixed directory report that repository, so it raises instead."""
        from sova.llm.errors import ConfigurationError
        from sova.llm.providers.claude_code import ClaudeCodeProvider

        git_home = tmp_path / "home"
        (git_home / ".git").mkdir(parents=True)

        with (
            patch.object(Path, "home", return_value=git_home),
            pytest.raises(ConfigurationError, match="inside the Git worktree.*XDG_CACHE_HOME"),
        ):
            await ClaudeCodeProvider().invoke("Review this diff", cwd=tmp_path, tools=False)

        mock_run.assert_not_called()

    async def test_isolated_invoke_reports_an_unreadable_git_ancestry_distinctly(
        self, mock_run: AsyncMock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A failed ancestry check is not reported as a failed mkdir: the directory itself was created."""
        from sova.llm.errors import ConfigurationError
        from sova.llm.providers.claude_code import ClaudeCodeProvider

        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

        with (
            patch.object(Path, "resolve", side_effect=PermissionError("denied")),
            pytest.raises(ConfigurationError, match="Cannot check whether"),
        ):
            await ClaudeCodeProvider().invoke("Review this diff", cwd=tmp_path, tools=False)

        assert (tmp_path / "cache" / "sova" / "isolated-cwd").is_dir()
        mock_run.assert_not_called()

    async def test_isolated_invoke_uses_an_absolute_xdg_cache_home(
        self, mock_run: AsyncMock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """XDG_CACHE_HOME relocates the directory (the override for a Git-tracked cache); a relative one is ignored."""
        from sova.llm.providers.claude_code import ClaudeCodeProvider
        from sova.utils.shell import ShellResult

        mock_run.return_value = ShellResult(returncode=0, stdout=_make_cli_json(), stderr="")

        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg-cache"))
        await ClaudeCodeProvider().invoke("Review this diff", tools=False)
        monkeypatch.setenv("XDG_CACHE_HOME", "relative/cache")
        await ClaudeCodeProvider().invoke("Review this diff", tools=False)

        spawn_dirs = [Path(call.kwargs["cwd"]) for call in mock_run.call_args_list]
        assert spawn_dirs == [
            tmp_path / "xdg-cache" / "sova" / "isolated-cwd",
            Path.home() / ".cache" / "sova" / "isolated-cwd",
        ]

    async def test_isolated_invoke_drops_inherited_git_location_vars(
        self, mock_run: AsyncMock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A GIT_DIR from a hook that launched SOVA would point the CLI back at that repository (#1549)."""
        from sova.llm.providers.claude_code import ClaudeCodeProvider
        from sova.utils.env import GIT_LOCATION_VARS
        from sova.utils.shell import ShellResult

        mock_run.return_value = ShellResult(returncode=0, stdout=_make_cli_json(), stderr="")
        monkeypatch.setenv("GIT_DIR", str(tmp_path / "repo" / ".git"))
        monkeypatch.setenv("GIT_WORK_TREE", str(tmp_path / "repo"))

        await ClaudeCodeProvider().invoke("Review this diff", cwd=tmp_path, tools=False)
        await ClaudeCodeProvider().invoke("Review this diff", cwd=tmp_path, tools=True)

        isolated_env, plain_env = (call.kwargs["env"] for call in mock_run.call_args_list)
        assert not GIT_LOCATION_VARS & isolated_env.keys()
        assert plain_env["GIT_DIR"] == str(tmp_path / "repo" / ".git")

    async def test_a_slash_command_starts_lean_and_keeps_its_skills(self, mock_run: AsyncMock, tmp_path: Path) -> None:
        """``/research`` runs through invoke_command(): no operator MCP server or auto memory, but every command."""
        from sova.llm.providers.claude_code import ClaudeCodeProvider
        from sova.utils.shell import ShellResult

        mock_run.return_value = ShellResult(returncode=0, stdout=_make_cli_json(), stderr="")
        commands = tmp_path / ".claude" / "commands"
        commands.mkdir(parents=True)
        (commands / "research.md").write_text("Research it.", encoding="utf-8")

        await ClaudeCodeProvider().invoke_command("/research", "42", cwd=tmp_path)

        args = mock_run.call_args.args
        assert mock_run.call_args.kwargs["stdin"] == "/research 42"
        assert "--strict-mcp-config" in args
        assert "--disable-slash-commands" not in args
        assert "--tools" not in args
        assert mock_run.call_args.kwargs["env"]["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] == "1"

    async def test_a_turn_with_tools_follows_the_project_of_its_cwd(self, mock_run: AsyncMock, tmp_path: Path) -> None:
        from sova.config.models import AgentConfig, ProjectConfig
        from sova.llm.providers.claude_code import ClaudeCodeProvider
        from sova.utils.shell import ShellResult

        mock_run.return_value = ShellResult(returncode=0, stdout=_make_cli_json(), stderr="")
        load = AsyncMock(return_value=ProjectConfig(agent=AgentConfig(inherit_mcp_servers=True)))
        with patch("sova.llm.providers.claude_code._try_load_config_async", load):
            await ClaudeCodeProvider().invoke("Edit it", cwd=tmp_path, tools=True)

        load.assert_awaited_once_with(tmp_path)
        assert "--strict-mcp-config" not in mock_run.call_args.args

    async def test_a_tool_free_turn_starts_as_before(
        self, mock_run: AsyncMock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from sova.llm.cli_args import ISOLATED_SYSTEM_PROMPT
        from sova.llm.providers.claude_code import ClaudeCodeProvider
        from sova.utils.shell import ShellResult

        # An agent SOVA started runs this suite with the variable set.
        monkeypatch.delenv("CLAUDE_CODE_DISABLE_AUTO_MEMORY", raising=False)
        mock_run.return_value = ShellResult(returncode=0, stdout=_make_cli_json(), stderr="")
        await ClaudeCodeProvider().invoke("Review this diff", cwd=tmp_path)

        # Spelled out, so a change in the builder cannot move both sides of the comparison.
        assert list(mock_run.call_args.args) == [
            "claude",
            "-p",
            "--output-format",
            "json",
            "--permission-mode",
            "bypassPermissions",
            "--settings",
            '{"attribution":{"commit":"","pr":""}}',
            "--system-prompt",
            ISOLATED_SYSTEM_PROMPT,
            "--safe-mode",
            "--tools",
            "",
        ]
        assert "--strict-mcp-config" not in mock_run.call_args.args
        assert "CLAUDE_CODE_DISABLE_AUTO_MEMORY" not in mock_run.call_args.kwargs["env"]

    async def test_isolated_invoke_resolves_routing_and_fallbacks_from_the_caller_cwd(
        self, mock_run: AsyncMock, tmp_path: Path
    ) -> None:
        """Only the subprocess cwd moves: the project's llm.routing and agent.fallback_models still apply."""
        from sova.config.models import AgentConfig, LLMConfig, ProjectConfig
        from sova.llm import client
        from sova.utils.shell import ShellResult

        project = tmp_path / "project"
        project.mkdir()
        cfg = ProjectConfig(
            llm=LLMConfig(routing={"develop": "claude-haiku-5-5"}),
            agent=AgentConfig(model="claude-opus-5-5", fallback_models=["claude-sonnet-5-5"]),
        )
        mock_run.side_effect = [
            ShellResult(returncode=1, stdout="", stderr="rate_limit exceeded"),
            ShellResult(returncode=0, stdout=_make_cli_json(), stderr=""),
        ]

        client.reset_availability_cache()
        try:
            with patch.object(client, "_try_load_config", return_value=cfg) as mock_load:
                await client.invoke("Review this diff", task_type="develop", cwd=project, tools=False)
        finally:
            client.reset_availability_cache()

        assert {Path(call.args[0]) for call in mock_load.call_args_list} == {project}
        models = [call.args[call.args.index("--model") + 1] for call in mock_run.call_args_list]
        assert models == ["claude-haiku-5-5", "claude-sonnet-5-5"]
        assert {call.kwargs["cwd"] for call in mock_run.call_args_list} == {
            Path.home() / ".cache" / "sova" / "isolated-cwd"
        }

    async def test_invoke_streaming(self, mock_run: AsyncMock) -> None:
        from sova.llm.providers.claude_code import ClaudeCodeProvider

        stream_lines = [
            json.dumps({"type": "assistant", "message": {"content": [{"type": "text", "text": "Hi"}]}}),
            json.dumps(
                {
                    "type": "result",
                    "result": "Hi",
                    "stop_reason": "end_turn",
                    "session_id": "s1",
                    "total_cost_usd": 0.01,
                    "usage": {
                        "input_tokens": 10,
                        "output_tokens": 5,
                        "cache_creation_input_tokens": 0,
                        "cache_read_input_tokens": 0,
                    },
                    "modelUsage": {"sonnet": {"costUSD": 0.01}},
                    "duration_ms": 500,
                }
            ),
        ]

        async def mock_readline():
            if stream_lines:
                return (stream_lines.pop(0) + "\n").encode()
            return b""

        mock_proc = AsyncMock()
        mock_proc.stdout.readline = mock_readline
        mock_proc.wait = AsyncMock()

        with patch(
            "sova.llm.providers.claude_code._start_streaming_process",
            return_value=mock_proc,
        ):
            provider = ClaudeCodeProvider()
            events = []
            async for event in provider.invoke_streaming("Hello"):
                events.append(event)

        assert any(e.type == "content" for e in events)
        assert any(e.type == "result" for e in events)

    async def test_invoke_streaming_failure_raises_typed_error(self) -> None:
        """The streaming raise site classifies from the same redacted stderr as invoke()."""
        from sova.llm.errors import ModelUnavailableError
        from sova.llm.providers.claude_code import ClaudeCodeProvider

        mock_proc = AsyncMock()
        mock_proc.stdout.readline = AsyncMock(return_value=b"")
        mock_proc.stderr.read = AsyncMock(return_value=b"claude-opus-5 is not available on your vertex deployment")
        mock_proc.wait = AsyncMock()
        mock_proc.returncode = 1

        with patch(
            "sova.llm.providers.claude_code._start_streaming_process",
            return_value=mock_proc,
        ):
            provider = ClaudeCodeProvider()
            with pytest.raises(ModelUnavailableError, match="Claude CLI streaming failed"):
                async for _ in provider.invoke_streaming("Hello"):
                    pass

    async def test_start_streaming_process_includes_verbose(self) -> None:
        """Regression: streaming previously omitted --verbose, which the CLI requires
        alongside -p plus --output-format stream-json."""
        from sova.llm.providers.claude_code import _start_streaming_process

        mock_proc = AsyncMock()
        mock_proc.stdin = MagicMock()
        mock_proc.stdin.drain = AsyncMock()
        with patch(
            "sova.llm.providers.claude_code.asyncio.create_subprocess_exec",
            new_callable=AsyncMock,
            return_value=mock_proc,
        ) as mock_exec:
            await _start_streaming_process("hello")

        call_args = mock_exec.call_args[0]
        assert "--verbose" in call_args
        assert "--output-format" in call_args
        assert "stream-json" in call_args

    async def test_a_streaming_turn_starts_lean_too(self, tmp_path: Path) -> None:
        """It has every built-in tool, so it follows the same rule as invoke(tools=True) (#1766)."""
        from sova.config.models import AtlassianMCPConfig, MCPConfig, ProjectConfig
        from sova.llm.providers.claude_code import _start_streaming_process

        mock_proc = AsyncMock(stdin=MagicMock(drain=AsyncMock()))
        sidecar = AtlassianMCPConfig(enabled=True, jira_url="https://jira.example.com", auth_type="pat", token="s3cret")
        load = AsyncMock(return_value=ProjectConfig(mcp=MCPConfig(atlassian=sidecar)))
        with (
            patch("sova.llm.providers.claude_code._try_load_config_async", load),
            patch(
                "sova.llm.providers.claude_code.asyncio.create_subprocess_exec", AsyncMock(return_value=mock_proc)
            ) as mock_exec,
        ):
            await _start_streaming_process("hello", cwd=tmp_path)

        load.assert_awaited_once_with(tmp_path)
        assert "--strict-mcp-config" in mock_exec.call_args.args
        assert "--disable-slash-commands" not in mock_exec.call_args.args
        assert "s3cret" not in " ".join(mock_exec.call_args.args)
        env = mock_exec.call_args.kwargs["env"]
        assert (env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"], env["SOVA_MCP_ATLASSIAN_TOKEN"]) == ("1", "s3cret")

    async def test_start_streaming_process_sends_prompt_via_stdin_not_argv(self) -> None:
        """The prompt must never appear on argv; it is written to stdin and the pipe closed."""
        from sova.llm.providers.claude_code import _start_streaming_process

        mock_proc = AsyncMock()
        mock_proc.stdin = MagicMock()
        mock_proc.stdin.drain = AsyncMock()
        with patch(
            "sova.llm.providers.claude_code.asyncio.create_subprocess_exec",
            new_callable=AsyncMock,
            return_value=mock_proc,
        ) as mock_exec:
            await _start_streaming_process("secret prompt text")

        call_args = mock_exec.call_args[0]
        assert "secret prompt text" not in call_args
        assert mock_exec.call_args.kwargs.get("stdin") is asyncio.subprocess.PIPE
        mock_proc.stdin.write.assert_called_once_with(b"secret prompt text")
        mock_proc.stdin.drain.assert_awaited_once()
        mock_proc.stdin.close.assert_called_once()

    async def test_check_available(self) -> None:
        from sova.llm.providers.claude_code import ClaudeCodeProvider
        from sova.utils.shell import ShellResult

        provider = ClaudeCodeProvider()
        with patch("sova.llm.providers.claude_code.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = ShellResult(returncode=0, stdout="1.0.0\n", stderr="")
            with patch("sova.llm.providers.claude_code.shutil.which", return_value="/usr/local/bin/claude"):
                available, detail = await provider.check_available()

        assert available is True
        assert "1.0.0" in detail

    def test_normalize_model_name(self) -> None:
        from sova.llm.providers.claude_code import ClaudeCodeProvider

        provider = ClaudeCodeProvider()
        assert provider.normalize_model_name("fast") == "sonnet"
        assert provider.normalize_model_name("smart") == "opus"
        assert provider.normalize_model_name("cheap") == "haiku"
        assert provider.normalize_model_name("custom-model") == "custom-model"


# ---------------------------------------------------------------------------
# LiteLLMProvider
# ---------------------------------------------------------------------------


class _MockUsage:
    def __init__(self, prompt_tokens: int = 100, completion_tokens: int = 50) -> None:
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens


class _MockMessage:
    def __init__(self, content: str = "Hello from LiteLLM") -> None:
        self.content = content


class _MockChoice:
    def __init__(self, content: str = "Hello from LiteLLM", finish_reason: str = "stop") -> None:
        self.message = _MockMessage(content)
        self.finish_reason = finish_reason
        self.delta = _MockMessage(content)


class _MockResponse:
    def __init__(
        self,
        content: str = "Hello from LiteLLM",
        model: str = "gpt-4o",
        prompt_tokens: int = 100,
        completion_tokens: int = 50,
    ) -> None:
        self.choices = [_MockChoice(content)]
        self.model = model
        self.usage = _MockUsage(prompt_tokens, completion_tokens)


class _MockStreamChunk:
    def __init__(self, content: str = "", model: str = "gpt-4o", usage: _MockUsage | None = None) -> None:
        delta = _MockMessage(content)
        choice = _MockChoice(content)
        choice.delta = delta
        self.choices = [choice]
        self.model = model
        self.usage = usage


def _litellm_missing_credentials() -> Exception:
    """LiteLLM's missing-key error: an InternalServerError (stubbed by name) carrying OpenAI's message."""
    return type("InternalServerError", (Exception,), {})(
        "litellm.InternalServerError: OpenAIException - Missing credentials. Please pass an `api_key`"
    )


class TestLiteLLMProvider:
    @pytest.fixture(autouse=True)
    def _reset_model_cache(self):
        """The enumeration cache is a process global, and several tests in this
        class share one identity (same model + api_base), so without this the
        first to run would answer for the rest depending on ordering."""
        from sova.llm.client import reset_availability_cache

        reset_availability_cache()
        yield
        reset_availability_cache()

    @pytest.fixture
    def mock_litellm(self):
        """Mock litellm at module level so the import check passes."""
        import importlib
        import sys

        mock_module = MagicMock()
        mock_module.acompletion = AsyncMock()
        mock_module.completion_cost = MagicMock(return_value=0.005)
        mock_module.cost_per_token = MagicMock(return_value=(0.003, 0.002))
        mock_module.__version__ = "1.0.0"

        old = sys.modules.get("litellm")
        sys.modules["litellm"] = mock_module

        import sova.llm.litellm_provider as llm_mod

        llm_mod.litellm = mock_module
        llm_mod._HAS_LITELLM = True

        yield mock_module

        if old is not None:
            sys.modules["litellm"] = old
        else:
            sys.modules.pop("litellm", None)
        importlib.reload(llm_mod)

    def test_capabilities(self, mock_litellm: MagicMock) -> None:
        from sova.llm.litellm_provider import LiteLLMProvider

        caps = LiteLLMProvider(model="gpt-4o").capabilities
        assert caps.supports_cli_fallback is False
        assert caps.supports_budget_cap is False
        assert caps.reports_cost is True
        assert caps.dynamic_models is True

    async def test_invoke_basic(self, mock_litellm: MagicMock) -> None:
        from sova.llm.litellm_provider import LiteLLMProvider

        mock_litellm.acompletion.return_value = _MockResponse(
            content="LiteLLM response",
            model="gpt-4o",
            prompt_tokens=100,
            completion_tokens=50,
        )

        provider = LiteLLMProvider(model="gpt-4o")
        result = await provider.invoke("Hello")

        assert result.text == "LiteLLM response"
        assert result.model == "gpt-4o"
        assert result.input_tokens == 100
        assert result.output_tokens == 50
        assert result.cost_usd == Decimal("0.005")
        assert result.stop_reason == "end_turn"
        assert result.duration_ms >= 0

        mock_litellm.acompletion.assert_called_once()
        call_kwargs = mock_litellm.acompletion.call_args
        assert call_kwargs[1]["model"] == "gpt-4o"
        messages = call_kwargs[1]["messages"]
        assert len(messages) == 1
        assert messages[0]["role"] == "user"

    async def test_invoke_passes_explicit_api_key_not_env(self, mock_litellm: MagicMock) -> None:
        """A provider constructed with api_key= forwards it to acompletion() directly,
        rather than relying on an OPENAI_API_KEY environment variable (#1148)."""
        from sova.llm.litellm_provider import LiteLLMProvider

        mock_litellm.acompletion.return_value = _MockResponse(content="ok", model="gpt-4o")

        provider = LiteLLMProvider(model="gpt-4o", api_key="sk-explicit-litellm-key")
        await provider.invoke("Hello")

        call_kwargs = mock_litellm.acompletion.call_args
        assert call_kwargs[1]["api_key"] == "sk-explicit-litellm-key"

    async def test_invoke_omits_api_key_when_not_configured(self, mock_litellm: MagicMock) -> None:
        """No api_key= at all when none was resolved, preserving the env-var fallback contract."""
        from sova.llm.litellm_provider import LiteLLMProvider

        mock_litellm.acompletion.return_value = _MockResponse(content="ok", model="gpt-4o")

        provider = LiteLLMProvider(model="gpt-4o")
        await provider.invoke("Hello")

        call_kwargs = mock_litellm.acompletion.call_args
        assert "api_key" not in call_kwargs[1]

    async def test_openai_key_not_sent_to_cross_vendor_fallback_model(self, mock_litellm: MagicMock) -> None:
        """An OpenAI-resolved api_key must never reach a non-OpenAI-routed call.

        self.api_key is only ever resolved for vendor="openai" (see
        create_provider), but fallback_model/llm.routing.* can still name a
        Claude/Gemini/Vertex/Ollama model, which LiteLLM happily routes. An
        explicit api_key= kwarg overrides LiteLLM's own per-provider env
        resolution, so sending the OpenAI key there would leak it to the
        wrong vendor's endpoint (issue #1148)."""
        from sova.llm.litellm_provider import LiteLLMProvider

        mock_litellm.acompletion.side_effect = [
            RuntimeError("Primary model unavailable"),
            _MockResponse(content="Fallback response", model="claude-sonnet-4-6"),
        ]

        provider = LiteLLMProvider(
            model="gpt-4o", fallback_model="claude-sonnet-4-6", vendor="openai", api_key="sk-openai-secret"
        )
        await provider.invoke("Hello")

        assert mock_litellm.acompletion.call_count == 2
        primary_kwargs, fallback_kwargs = (c[1] for c in mock_litellm.acompletion.call_args_list)
        assert primary_kwargs["api_key"] == "sk-openai-secret"
        assert "api_key" not in fallback_kwargs

    @pytest.mark.parametrize("model", ["gpt-4o", "openai/gpt-4o"])
    def test_model_matches_key_vendor_allows_openai_routed_models(self, mock_litellm: MagicMock, model: str) -> None:
        """A bare model id or one explicitly prefixed `openai/` both route to
        OpenAI and may receive the OpenAI key."""
        from sova.llm.litellm_provider import LiteLLMProvider

        provider = LiteLLMProvider(model=model, vendor="openai", api_key="sk-openai-secret")
        assert provider._model_matches_key_vendor(model) is True

    @pytest.mark.parametrize(
        "model",
        [
            "claude-sonnet-4-6",
            "anthropic/claude-sonnet-4-6",
            "vertex_ai/gemini-2.5-pro",
            "gemini/gemini-2.5-pro",
            "ollama/llama3.1",
            # A denylist of five known prefixes left every other
            # LiteLLM-routed vendor exposed: an explicit api_key= kwarg
            # overrides LiteLLM's own per-provider env resolution, so any of
            # these would have received the OpenAI key under the old check
            # (CodeRabbit finding, litellm_provider.py:724).
            "azure/gpt-4o",
            "groq/llama3-70b",
            "mistral/mistral-large",
            "bedrock/anthropic.claude-3",
            "openrouter/openai/gpt-4o",
            "together_ai/meta-llama/Llama-3",
            "deepseek/deepseek-chat",
            "cohere/command-r",
        ],
    )
    def test_model_matches_key_vendor_rejects_other_vendor_prefixes(self, mock_litellm: MagicMock, model: str) -> None:
        """Any model id routed to a vendor other than OpenAI must never
        receive the OpenAI-resolved api_key, whether or not that prefix was
        on the old five-entry denylist."""
        from sova.llm.litellm_provider import LiteLLMProvider

        provider = LiteLLMProvider(model=model, vendor="openai", api_key="sk-openai-secret")
        assert provider._model_matches_key_vendor(model) is False

    def test_model_matches_key_vendor_always_true_for_non_openai_vendor(self, mock_litellm: MagicMock) -> None:
        """A caller that constructs this provider directly with its own
        explicit api_key= (e.g. a custom vendor="litellm" endpoint) keeps
        today's unconditional forwarding behavior."""
        from sova.llm.litellm_provider import LiteLLMProvider

        provider = LiteLLMProvider(model="azure/gpt-4o", vendor="litellm", api_key="sk-custom")
        assert provider._model_matches_key_vendor("azure/gpt-4o") is True

    async def test_ollama_provider_round_trip_no_daemon(self, mock_litellm: MagicMock) -> None:
        """create_provider('ollama', ...) -> invoke(...) works against a faked backend.

        No real `ollama serve` daemon is required: litellm is faked at the
        module level by the mock_litellm fixture, exactly as the other
        LiteLLMProvider tests in this class do.
        """
        from sova.config.models import LLMConfig
        from sova.llm.provider import create_provider

        mock_litellm.acompletion.return_value = _MockResponse(
            content="local response",
            model="ollama/llama3.1",
        )

        provider = create_provider(LLMConfig(provider="ollama", model="ollama/llama3.1"))
        result = await provider.invoke("Hello")

        assert result.text == "local response"
        call_kwargs = mock_litellm.acompletion.call_args
        assert call_kwargs[1]["model"] == "ollama/llama3.1"

    @pytest.mark.parametrize("provider_type", ["openai", "ollama", "vertex", "litellm", "hybrid"])
    def test_create_provider_passes_vendor_for_credential_check(
        self, mock_litellm: MagicMock, provider_type: str
    ) -> None:
        """create_provider() must forward cfg.provider as vendor so
        check_available() can run the matching credential check (#1120) rather
        than silently defaulting to the generic litellm/hybrid behavior."""
        from sova.config.models import LLMConfig
        from sova.llm.provider import create_provider

        model = {"openai": "gpt-5", "ollama": "ollama/llama3.1", "vertex": "vertex_ai/gemini-2.5-pro"}.get(
            provider_type, ""
        )
        provider = create_provider(LLMConfig(provider=provider_type, model=model))
        assert provider.vendor == provider_type

    async def test_invoke_with_model_override(self, mock_litellm: MagicMock) -> None:
        from sova.llm.litellm_provider import LiteLLMProvider

        mock_litellm.acompletion.return_value = _MockResponse(model="claude-sonnet-4-6")

        provider = LiteLLMProvider(model="gpt-4o")
        result = await provider.invoke("Hello", model="claude-sonnet-4-6")

        assert result.model == "claude-sonnet-4-6"
        call_kwargs = mock_litellm.acompletion.call_args
        assert call_kwargs[1]["model"] == "claude-sonnet-4-6"

    async def test_invoke_with_api_base(self, mock_litellm: MagicMock) -> None:
        from sova.llm.litellm_provider import LiteLLMProvider

        mock_litellm.acompletion.return_value = _MockResponse()

        provider = LiteLLMProvider(model="gpt-4o", api_base="http://localhost:4000")
        await provider.invoke("Hello")

        call_kwargs = mock_litellm.acompletion.call_args
        assert call_kwargs[1]["api_base"] == "http://localhost:4000"

    async def test_invoke_with_timeout(self, mock_litellm: MagicMock) -> None:
        from sova.llm.litellm_provider import LiteLLMProvider

        mock_litellm.acompletion.return_value = _MockResponse()

        provider = LiteLLMProvider(model="gpt-4o")
        await provider.invoke("Hello", timeout=30.0)

        call_kwargs = mock_litellm.acompletion.call_args
        assert call_kwargs[1]["timeout"] == 30.0

    async def test_fallback_on_failure(self, mock_litellm: MagicMock) -> None:
        from sova.llm.litellm_provider import LiteLLMProvider

        mock_litellm.acompletion.side_effect = [
            RuntimeError("Primary model unavailable"),
            _MockResponse(content="Fallback response", model="ollama/qwen3-coder"),
        ]

        provider = LiteLLMProvider(model="gpt-4o", fallback_model="ollama/qwen3-coder")
        result = await provider.invoke("Hello")

        assert result.text == "Fallback response"
        assert result.model == "ollama/qwen3-coder"
        assert mock_litellm.acompletion.call_count == 2

    async def test_missing_credentials_do_not_fall_back(self, mock_litellm: MagicMock) -> None:
        """A missing key fails on every model: one call, raised as a configuration error."""
        from sova.llm.errors import ConfigurationError
        from sova.llm.litellm_provider import LiteLLMProvider

        mock_litellm.acompletion.side_effect = _litellm_missing_credentials()

        provider = LiteLLMProvider(model="openai/gpt-6.1-sol", fallback_model="openai/gpt-6-sol")
        with pytest.raises(ConfigurationError, match="Missing credentials"):
            await provider.invoke("Hello")
        assert mock_litellm.acompletion.call_count == 1

    async def test_missing_credentials_do_not_fall_back_when_streaming(self, mock_litellm: MagicMock) -> None:
        """The streaming path reaches _should_fall_back with the classified error, so it stops after one call."""
        from sova.llm.errors import ConfigurationError
        from sova.llm.litellm_provider import LiteLLMProvider

        mock_litellm.acompletion.side_effect = _litellm_missing_credentials()

        provider = LiteLLMProvider(model="openai/gpt-6.1-sol", fallback_model="openai/gpt-6-sol")
        with pytest.raises(ConfigurationError, match="Missing credentials"):
            async for _ in provider.invoke_streaming("Hello"):
                pass
        assert mock_litellm.acompletion.call_count == 1

    async def test_no_internal_fallback_when_chain_tries_it_next(self, mock_litellm: MagicMock) -> None:
        """The client's chain names the fallback model as the next hop: calling it here too doubled it."""
        from sova.llm.litellm_provider import LiteLLMProvider

        mock_litellm.acompletion.side_effect = RuntimeError("Primary model unavailable")

        provider = LiteLLMProvider(model="openai/gpt-6.1-sol", fallback_model="openai/gpt-6-sol")
        with pytest.raises(RuntimeError, match="Primary model unavailable"):
            await provider.invoke("Hello", fallback_model="openai/gpt-6-sol")
        assert mock_litellm.acompletion.call_count == 1

    def test_litellm_debug_banner_is_suppressed(self) -> None:
        """LiteLLM's "Give Feedback / Get Help" banner otherwise lands in every failed run's output."""
        litellm = pytest.importorskip("litellm")
        import sova.llm.litellm_provider  # noqa: F401 (the import sets the flag)

        assert litellm.suppress_debug_info is True

    async def test_no_fallback_raises(self, mock_litellm: MagicMock) -> None:
        from sova.llm.litellm_provider import LiteLLMProvider

        mock_litellm.acompletion.side_effect = RuntimeError("Model unavailable")

        provider = LiteLLMProvider(model="gpt-4o")
        with pytest.raises(RuntimeError, match="Model unavailable"):
            await provider.invoke("Hello")

    async def test_fallback_same_model_raises(self, mock_litellm: MagicMock) -> None:
        from sova.llm.litellm_provider import LiteLLMProvider

        mock_litellm.acompletion.side_effect = RuntimeError("Model unavailable")

        provider = LiteLLMProvider(model="gpt-4o", fallback_model="gpt-4o")
        with pytest.raises(RuntimeError, match="Model unavailable"):
            await provider.invoke("Hello")

    async def test_no_fallback_raises_typed_error(self, mock_litellm: MagicMock) -> None:
        from sova.llm.errors import RateLimitError
        from sova.llm.litellm_provider import LiteLLMProvider

        mock_litellm.acompletion.side_effect = type("RateLimitError", (Exception,), {})("slow down")

        provider = LiteLLMProvider(model="gpt-4o")
        with pytest.raises(RateLimitError, match="slow down"):
            await provider.invoke("Hello")

    async def test_connection_failure_is_provider_unavailable(self, mock_litellm: MagicMock) -> None:
        """Ollama being down maps to ProviderUnavailableError, the fallback-eligible type."""
        from sova.llm.errors import ProviderUnavailableError, is_fallback_eligible
        from sova.llm.litellm_provider import LiteLLMProvider

        mock_litellm.acompletion.side_effect = ConnectionRefusedError("connection refused")

        provider = LiteLLMProvider(model="ollama/qwen3-coder")
        with pytest.raises(ProviderUnavailableError) as exc_info:
            await provider.invoke("Hello")
        assert is_fallback_eligible(exc_info.value)

    async def test_wrapping_preserves_connection_error_detection(self, mock_litellm: MagicMock) -> None:
        """The transport error stays one hop down, so the fallback log reason is unchanged.

        The message deliberately omits the "connection refused" text so the
        assertion pins _is_connection_error's cause-chain walk, not its
        string check.
        """
        from sova.llm.litellm_provider import LiteLLMProvider, _is_connection_error

        mock_litellm.acompletion.side_effect = ConnectionRefusedError("[Errno 61] socket unavailable")

        provider = LiteLLMProvider(model="ollama/qwen3-coder")
        with pytest.raises(RuntimeError) as exc_info:
            await provider.invoke("Hello")

        assert isinstance(exc_info.value.__cause__, ConnectionRefusedError)
        assert _is_connection_error(exc_info.value)

    async def test_fallback_failure_is_also_typed(self, mock_litellm: MagicMock) -> None:
        """The second attempt must not leak a raw SDK exception past the provider boundary."""
        from sova.llm.errors import LLMError
        from sova.llm.litellm_provider import LiteLLMProvider

        mock_litellm.acompletion.side_effect = [
            RuntimeError("Primary model unavailable"),
            type("RateLimitError", (Exception,), {})("fallback throttled"),
        ]

        provider = LiteLLMProvider(model="gpt-4o", fallback_model="ollama/qwen3-coder")
        with pytest.raises(LLMError, match="fallback throttled"):
            await provider.invoke("Hello")

    async def test_invoke_streaming(self, mock_litellm: MagicMock) -> None:
        from sova.llm.litellm_provider import LiteLLMProvider

        chunks = [
            _MockStreamChunk(content="Hello ", model="gpt-4o"),
            _MockStreamChunk(content="world", model="gpt-4o"),
            _MockStreamChunk(
                content="",
                model="gpt-4o",
                usage=_MockUsage(prompt_tokens=50, completion_tokens=20),
            ),
        ]

        async def mock_stream():
            for chunk in chunks:
                yield chunk

        mock_litellm.acompletion.return_value = mock_stream()

        provider = LiteLLMProvider(model="gpt-4o")
        events = []
        async for event in provider.invoke_streaming("Hello"):
            events.append(event)

        content_events = [e for e in events if e.type == "content"]
        assert len(content_events) == 2
        assert content_events[0].text == "Hello "
        assert content_events[1].text == "world"

        result_events = [e for e in events if e.type == "result"]
        assert len(result_events) == 1
        assert result_events[0].result is not None
        assert result_events[0].result.text == "Hello world"
        assert result_events[0].result.input_tokens == 50
        assert result_events[0].result.output_tokens == 20

    async def test_invoke_streaming_mid_stream_failure(self, mock_litellm: MagicMock) -> None:
        from sova.llm.litellm_provider import LiteLLMProvider

        chunks = [
            _MockStreamChunk(content="Hello ", model="gpt-4o"),
            _MockStreamChunk(content="world", model="gpt-4o"),
        ]

        async def mock_stream():
            for chunk in chunks:
                yield chunk
            raise RuntimeError("Connection lost mid-stream")

        mock_litellm.acompletion.return_value = mock_stream()

        provider = LiteLLMProvider(model="gpt-4o")
        events = []
        with pytest.raises(RuntimeError, match="Connection lost mid-stream"):
            async for event in provider.invoke_streaming("Hello"):
                events.append(event)

        content_events = [e for e in events if e.type == "content"]
        assert len(content_events) == 2
        assert content_events[0].text == "Hello "
        assert content_events[1].text == "world"

        result_events = [e for e in events if e.type == "result"]
        assert len(result_events) == 1
        assert result_events[0].result is not None
        assert result_events[0].result.text == "Hello world"
        assert result_events[0].result.stop_reason == "error"

    async def test_streaming_no_fallback_raises_typed_error(self, mock_litellm: MagicMock) -> None:
        """The bare re-raise in invoke_streaming propagates the type set by _stream."""
        from sova.llm.errors import RateLimitError
        from sova.llm.litellm_provider import LiteLLMProvider

        async def mock_stream():
            yield _MockStreamChunk(content="Hello ", model="gpt-4o")
            raise type("RateLimitError", (Exception,), {})("slow down")

        mock_litellm.acompletion.return_value = mock_stream()

        provider = LiteLLMProvider(model="gpt-4o")
        events = []
        with pytest.raises(RateLimitError, match="slow down"):
            async for event in provider.invoke_streaming("Hello"):
                events.append(event)

        assert [e.type for e in events] == ["content", "result"]
        assert events[-1].result is not None
        assert events[-1].result.stop_reason == "error"

    async def test_cost_tracking_fallback(self, mock_litellm: MagicMock) -> None:
        from sova.llm import litellm_provider as llm_mod
        from sova.llm.litellm_provider import LiteLLMProvider
        from sova.llm.models import CostSource

        mock_litellm.acompletion.return_value = _MockResponse()
        mock_litellm.completion_cost.side_effect = ValueError("Unknown model")

        provider = LiteLLMProvider(model="custom-model")
        with patch.object(llm_mod.log, "warning") as mock_warning, patch.object(llm_mod.log, "debug") as mock_debug:
            result = await provider.invoke("Hello")

        assert result.cost_usd == Decimal("0")
        assert result.cost_source == CostSource.UNKNOWN
        mock_warning.assert_called_once()
        mock_debug.assert_not_called()

    async def test_cost_tracking_fallback_logs_debug_for_ollama_model(self, mock_litellm: MagicMock) -> None:
        from sova.llm import litellm_provider as llm_mod
        from sova.llm.litellm_provider import LiteLLMProvider
        from sova.llm.models import CostSource

        mock_litellm.acompletion.return_value = _MockResponse(model="ollama/qwen3-coder")
        mock_litellm.completion_cost.side_effect = ValueError("Unknown model")

        provider = LiteLLMProvider(model="ollama/qwen3-coder")
        with patch.object(llm_mod.log, "warning") as mock_warning, patch.object(llm_mod.log, "debug") as mock_debug:
            result = await provider.invoke("Hello")

        assert result.cost_usd == Decimal("0")
        assert result.cost_source == CostSource.FREE_LOCAL
        mock_debug.assert_called_once()
        mock_warning.assert_not_called()

    async def test_cost_tracking_fallback_local_model_without_echoed_prefix(self, mock_litellm: MagicMock) -> None:
        """LiteLLM may echo a local model ID without its provider prefix."""
        from sova.llm import litellm_provider as llm_mod
        from sova.llm.litellm_provider import LiteLLMProvider
        from sova.llm.models import CostSource

        mock_litellm.acompletion.return_value = _MockResponse(model="qwen3-coder")
        mock_litellm.completion_cost.side_effect = ValueError("Unknown model")

        provider = LiteLLMProvider(model="ollama/qwen3-coder")
        with patch.object(llm_mod.log, "warning") as mock_warning, patch.object(llm_mod.log, "debug") as mock_debug:
            result = await provider.invoke("Hello")

        assert result.cost_usd == Decimal("0")
        assert result.cost_source == CostSource.FREE_LOCAL
        mock_debug.assert_called_once()
        mock_warning.assert_not_called()

    async def test_cost_tracking_non_raising_zero_cost_still_warns(self, mock_litellm: MagicMock) -> None:
        """litellm.completion_cost() returns 0.0 for an unknown model instead of raising."""
        from sova.llm import litellm_provider as llm_mod
        from sova.llm.litellm_provider import LiteLLMProvider
        from sova.llm.models import CostSource

        mock_litellm.acompletion.return_value = _MockResponse()
        mock_litellm.completion_cost.return_value = 0.0

        provider = LiteLLMProvider(model="custom-model")
        with patch.object(llm_mod.log, "warning") as mock_warning, patch.object(llm_mod.log, "debug") as mock_debug:
            result = await provider.invoke("Hello")

        assert result.cost_usd == Decimal("0")
        assert result.cost_source == CostSource.UNKNOWN
        mock_warning.assert_called_once()
        mock_debug.assert_not_called()

    async def test_cost_tracking_non_raising_zero_cost_local_model_logs_debug(self, mock_litellm: MagicMock) -> None:
        """The non-raising zero-cost path must still distinguish local models."""
        from sova.llm import litellm_provider as llm_mod
        from sova.llm.litellm_provider import LiteLLMProvider
        from sova.llm.models import CostSource

        mock_litellm.acompletion.return_value = _MockResponse(model="ollama/qwen3-coder")
        mock_litellm.completion_cost.return_value = 0.0

        provider = LiteLLMProvider(model="ollama/qwen3-coder")
        with patch.object(llm_mod.log, "warning") as mock_warning, patch.object(llm_mod.log, "debug") as mock_debug:
            result = await provider.invoke("Hello")

        assert result.cost_usd == Decimal("0")
        assert result.cost_source == CostSource.FREE_LOCAL
        mock_debug.assert_called_once()
        mock_warning.assert_not_called()

    async def test_cost_tracking_warns_once_per_model_per_instance(self, mock_litellm: MagicMock) -> None:
        """Repeated calls for the same unpriced hosted model must not repeat the warning."""
        from sova.llm import litellm_provider as llm_mod
        from sova.llm.litellm_provider import LiteLLMProvider
        from sova.llm.models import CostSource

        mock_litellm.acompletion.return_value = _MockResponse()
        mock_litellm.completion_cost.side_effect = ValueError("Unknown model")

        provider = LiteLLMProvider(model="custom-model")
        with patch.object(llm_mod.log, "warning") as mock_warning:
            first = await provider.invoke("Hello")
            second = await provider.invoke("Hello again")

        assert first.cost_source == CostSource.UNKNOWN
        assert second.cost_source == CostSource.UNKNOWN
        mock_warning.assert_called_once()

    async def test_cost_tracking_warning_dedup_is_scoped_to_instance(self, mock_litellm: MagicMock) -> None:
        """A fresh provider instance must warn again, independent of any prior instance."""
        from sova.llm import litellm_provider as llm_mod
        from sova.llm.litellm_provider import LiteLLMProvider

        mock_litellm.acompletion.return_value = _MockResponse()
        mock_litellm.completion_cost.side_effect = ValueError("Unknown model")

        await LiteLLMProvider(model="custom-model").invoke("Hello")

        with patch.object(llm_mod.log, "warning") as mock_warning:
            await LiteLLMProvider(model="custom-model").invoke("Hello")

        mock_warning.assert_called_once()

    async def test_stop_reason_mapping(self, mock_litellm: MagicMock) -> None:
        from sova.llm.litellm_provider import LiteLLMProvider

        response = _MockResponse()
        response.choices[0].finish_reason = "length"
        mock_litellm.acompletion.return_value = response

        provider = LiteLLMProvider(model="gpt-4o")
        result = await provider.invoke("Hello")

        assert result.stop_reason == "length"

    def test_create_provider_litellm(self, mock_litellm: MagicMock) -> None:
        from sova.config.models import LLMConfig
        from sova.llm.litellm_provider import LiteLLMProvider
        from sova.llm.provider import create_provider

        provider = create_provider(LLMConfig(provider="litellm"))
        assert isinstance(provider, LiteLLMProvider)

    async def test_invoke_streaming_fallback(self, mock_litellm: MagicMock) -> None:
        from sova.llm.litellm_provider import LiteLLMProvider

        chunks = [
            _MockStreamChunk(content="Fallback ", model="ollama/qwen3-coder"),
            _MockStreamChunk(content="response", model="ollama/qwen3-coder"),
            _MockStreamChunk(
                content="",
                model="ollama/qwen3-coder",
                usage=_MockUsage(prompt_tokens=30, completion_tokens=10),
            ),
        ]

        async def mock_fallback_stream():
            for chunk in chunks:
                yield chunk

        # Primary model fails at acompletion() call, fallback succeeds
        mock_litellm.acompletion.side_effect = [
            RuntimeError("Primary model unavailable"),
            mock_fallback_stream(),
        ]

        provider = LiteLLMProvider(model="gpt-4o", fallback_model="ollama/qwen3-coder")
        events = []
        async for event in provider.invoke_streaming("Hello"):
            events.append(event)

        content_events = [e for e in events if e.type == "content"]
        assert len(content_events) == 2
        assert content_events[0].text == "Fallback "

        result_events = [e for e in events if e.type == "result"]
        assert len(result_events) == 1
        assert result_events[0].result is not None
        assert result_events[0].result.text == "Fallback response"
        assert mock_litellm.acompletion.call_count == 2

    async def test_invoke_streaming_no_fallback_raises(self, mock_litellm: MagicMock) -> None:
        from sova.llm.litellm_provider import LiteLLMProvider

        mock_litellm.acompletion.side_effect = RuntimeError("Model unavailable")

        provider = LiteLLMProvider(model="gpt-4o")
        with pytest.raises(RuntimeError, match="Model unavailable"):
            async for _ in provider.invoke_streaming("Hello"):
                pass

    async def test_create_provider_forwards_config(self, mock_litellm: MagicMock) -> None:
        """Every LiteLLM-relevant field is read off cfg, not silently dropped."""
        from sova.config.models import LLMConfig
        from sova.llm.litellm_provider import LiteLLMProvider
        from sova.llm.provider import create_provider

        provider = create_provider(
            LLMConfig(
                provider="litellm",
                model="gpt-4o",
                fallback_model="ollama/qwen3-coder",
                api_base="http://localhost:4000",
            )
        )
        assert isinstance(provider, LiteLLMProvider)
        assert provider.model == "gpt-4o"
        assert provider.fallback_model == "ollama/qwen3-coder"
        assert provider.api_base == "http://localhost:4000"

    def test_create_provider_resolves_model_aliases(self, mock_litellm: MagicMock) -> None:
        """llm.model and llm.fallback_model may be alias names, not just native IDs."""
        from sova.config.models import LLMConfig
        from sova.llm.litellm_provider import LiteLLMProvider
        from sova.llm.provider import create_provider

        provider = create_provider(
            LLMConfig(
                provider="litellm",
                model="smart",
                fallback_model="cheap",
                model_aliases={"smart": "ollama/llama3.1:70b", "cheap": "ollama/qwen3-coder"},
            )
        )
        assert isinstance(provider, LiteLLMProvider)
        assert provider.model == "ollama/llama3.1:70b"
        assert provider.fallback_model == "ollama/qwen3-coder"

    async def test_check_available(self, mock_litellm: MagicMock) -> None:
        from sova.llm.litellm_provider import LiteLLMProvider

        provider = LiteLLMProvider(model="gpt-4o")
        available, detail = await provider.check_available()

        assert available is True
        assert "1.0.0" in detail

    async def test_check_available_generic_vendor_ignores_credentials(self, mock_litellm: MagicMock) -> None:
        """litellm/hybrid have no fixed vendor, so the default vendor keeps
        the package-only check even with no credentials in the environment."""
        from sova.llm.litellm_provider import LiteLLMProvider

        with patch.dict(os.environ, {}, clear=True):
            provider = LiteLLMProvider(model="gpt-4o", vendor="litellm")
            available, _detail = await provider.check_available()

        assert available is True

    async def test_check_available_openai_no_key_is_unavailable(self, mock_litellm: MagicMock) -> None:
        from sova.llm.litellm_provider import LiteLLMProvider

        with patch.dict(os.environ, {}, clear=True):
            provider = LiteLLMProvider(model="gpt-5", vendor="openai")
            available, detail = await provider.check_available()

        assert available is False
        assert "OPENAI_API_KEY" in detail

    async def test_check_available_openai_with_key_is_available(self, mock_litellm: MagicMock) -> None:
        from sova.llm.litellm_provider import LiteLLMProvider

        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}):
            provider = LiteLLMProvider(model="gpt-5", vendor="openai")
            available, detail = await provider.check_available()

        assert available is True
        assert "API key configured" in detail

    async def test_check_available_openai_with_explicit_api_key_no_env(self, mock_litellm: MagicMock) -> None:
        """A key resolved from the keyring (self.api_key) is enough, with no env var set at all."""
        from sova.llm.litellm_provider import LiteLLMProvider

        with patch.dict(os.environ, {}, clear=True):
            provider = LiteLLMProvider(model="gpt-5", vendor="openai", api_key="sk-from-keyring")
            available, _detail = await provider.check_available()

        assert available is True

    @respx.mock
    async def test_check_available_ollama_daemon_reachable_is_available(self, mock_litellm: MagicMock) -> None:
        from sova.llm.litellm_provider import LiteLLMProvider

        respx.get("http://localhost:11434/api/tags").mock(return_value=httpx.Response(200, json={"models": []}))

        provider = LiteLLMProvider(model="ollama/llama3", vendor="ollama")
        available, detail = await provider.check_available()

        assert available is True
        assert "Ollama reachable" in detail

    @respx.mock
    async def test_check_available_ollama_daemon_down_is_unavailable(self, mock_litellm: MagicMock) -> None:
        from sova.llm.litellm_provider import LiteLLMProvider

        respx.get("http://localhost:11434/api/tags").mock(side_effect=httpx.ConnectError("refused"))

        provider = LiteLLMProvider(model="ollama/llama3", vendor="ollama")
        available, detail = await provider.check_available()

        assert available is False
        assert "not reachable" in detail

    async def test_check_available_ollama_rejects_non_http_scheme(self, mock_litellm: MagicMock) -> None:
        from sova.llm.litellm_provider import LiteLLMProvider

        provider = LiteLLMProvider(model="ollama/llama3", api_base="file:///etc/passwd", vendor="ollama")
        available, detail = await provider.check_available()

        assert available is False
        assert "not an http(s) URL" in detail

    async def test_check_available_vertex_no_project_id_is_unavailable(self, mock_litellm: MagicMock) -> None:
        from sova.llm.litellm_provider import LiteLLMProvider

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ANTHROPIC_VERTEX_PROJECT_ID", None)
            provider = LiteLLMProvider(model="vertex_ai/gemini-2.5-pro", vendor="vertex")
            available, detail = await provider.check_available()

        assert available is False
        assert "ANTHROPIC_VERTEX_PROJECT_ID" in detail

    async def test_check_available_vertex_adc_available(self, mock_litellm: MagicMock) -> None:
        from sova.llm.litellm_provider import LiteLLMProvider

        with patch.dict(os.environ, {"ANTHROPIC_VERTEX_PROJECT_ID": "proj"}):
            provider = LiteLLMProvider(model="vertex_ai/gemini-2.5-pro", vendor="vertex")
            with patch.object(provider._vertex_token_provider, "get_token", AsyncMock(return_value="tok")):
                available, detail = await provider.check_available()

        assert available is True
        assert "credentials available" in detail

    async def test_check_available_vertex_adc_unavailable(self, mock_litellm: MagicMock) -> None:
        from sova.llm.litellm_provider import LiteLLMProvider

        with patch.dict(os.environ, {"ANTHROPIC_VERTEX_PROJECT_ID": "proj"}):
            provider = LiteLLMProvider(model="vertex_ai/gemini-2.5-pro", vendor="vertex")
            mock_get_token = AsyncMock(side_effect=RuntimeError("no ADC"))
            with patch.object(provider._vertex_token_provider, "get_token", mock_get_token):
                available, detail = await provider.check_available()

        assert available is False
        assert "not available" in detail

    async def test_list_available_models_allow_probe_false_skips_everything(self, mock_litellm: MagicMock) -> None:
        from sova.llm.litellm_provider import LiteLLMProvider
        from sova.llm.models import CURATED_MODELS

        with patch.dict(os.environ, {"ANTHROPIC_VERTEX_PROJECT_ID": "proj"}):
            provider = LiteLLMProvider(model="claude-sonnet-4-6")
            models = await provider.list_available_models(allow_probe=False)

        assert models == list(CURATED_MODELS)

    async def test_list_available_models_nothing_configured_returns_curated(self, mock_litellm: MagicMock) -> None:
        from sova.llm.litellm_provider import LiteLLMProvider
        from sova.llm.models import CURATED_MODELS

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ANTHROPIC_VERTEX_PROJECT_ID", None)
            provider = LiteLLMProvider(model="claude-sonnet-4-6")
            models = await provider.list_available_models()

        assert models == list(CURATED_MODELS)

    @respx.mock
    async def test_list_available_models_vertex_success_filters_openai_publisher(self, mock_litellm: MagicMock) -> None:
        from sova.llm.litellm_provider import LiteLLMProvider
        from sova.llm.models import ModelFamily

        respx.get(url__regex=r".*/v1beta1/publishers/anthropic/models").mock(
            return_value=httpx.Response(
                200,
                json={"publisherModels": [{"name": "publishers/anthropic/models/claude-opus-5"}]},
            )
        )
        respx.get(url__regex=r".*/v1beta1/publishers/google/models").mock(
            return_value=httpx.Response(
                200,
                json={"publisherModels": [{"name": "publishers/google/models/gemini-2.5-pro"}]},
            )
        )
        respx.get(url__regex=r".*/v1beta1/publishers/openai/models").mock(
            return_value=httpx.Response(
                200,
                json={
                    "publisherModels": [
                        {"name": "publishers/openai/models/gpt-oss-120b"},
                        {"name": "publishers/openai/models/gpt-4o"},
                    ]
                },
            )
        )

        with patch.dict(os.environ, {"ANTHROPIC_VERTEX_PROJECT_ID": "proj"}):
            provider = LiteLLMProvider(model="claude-sonnet-4-6")
            with patch.object(provider._vertex_token_provider, "get_token", AsyncMock(return_value="tok")):
                models = await provider.list_available_models()

        ids = {m.id for m in models}
        assert ids == {"claude-opus-5", "gemini-2.5-pro", "gpt-oss-120b"}
        assert "gpt-4o" not in ids
        assert next(m for m in models if m.id == "claude-opus-5").family == ModelFamily.ANTHROPIC
        assert next(m for m in models if m.id == "gemini-2.5-pro").family == ModelFamily.GOOGLE
        assert next(m for m in models if m.id == "gpt-oss-120b").family == ModelFamily.OPENAI_OSS
        assert all(m.source == "vertex" for m in models)

    @respx.mock
    async def test_list_available_models_vertex_single_publisher_failure_is_non_fatal(
        self, mock_litellm: MagicMock
    ) -> None:
        from sova.llm.litellm_provider import LiteLLMProvider

        respx.get(url__regex=r".*/v1beta1/publishers/anthropic/models").mock(
            return_value=httpx.Response(
                200,
                json={"publisherModels": [{"name": "publishers/anthropic/models/claude-opus-5"}]},
            )
        )
        respx.get(url__regex=r".*/v1beta1/publishers/google/models").mock(return_value=httpx.Response(500))
        respx.get(url__regex=r".*/v1beta1/publishers/openai/models").mock(
            return_value=httpx.Response(200, json={"publisherModels": []})
        )

        with patch.dict(os.environ, {"ANTHROPIC_VERTEX_PROJECT_ID": "proj"}):
            provider = LiteLLMProvider(model="claude-sonnet-4-6")
            with patch.object(provider._vertex_token_provider, "get_token", AsyncMock(return_value="tok")):
                models = await provider.list_available_models()

        assert {m.id for m in models} == {"claude-opus-5"}

    async def test_list_available_models_vertex_token_unavailable_returns_curated(
        self, mock_litellm: MagicMock
    ) -> None:
        from sova.llm.litellm_provider import LiteLLMProvider
        from sova.llm.models import CURATED_MODELS

        with patch.dict(os.environ, {"ANTHROPIC_VERTEX_PROJECT_ID": "proj"}):
            provider = LiteLLMProvider(model="claude-sonnet-4-6")
            with patch.object(
                provider._vertex_token_provider,
                "get_token",
                AsyncMock(side_effect=ImportError("google-auth not installed")),
            ):
                models = await provider.list_available_models()

        assert models == list(CURATED_MODELS)

    @respx.mock
    async def test_list_available_models_ollama_success(self, mock_litellm: MagicMock) -> None:
        from sova.llm.litellm_provider import LiteLLMProvider
        from sova.llm.models import ModelFamily

        respx.get("http://localhost:11434/api/tags").mock(
            return_value=httpx.Response(200, json={"models": [{"name": "llama3:latest"}]})
        )

        provider = LiteLLMProvider(model="ollama/llama3")
        models = await provider.list_available_models()

        assert len(models) == 1
        assert models[0].id == "ollama/llama3:latest"
        assert models[0].family == ModelFamily.LOCAL
        assert models[0].source == "ollama"

    @respx.mock
    async def test_list_available_models_ollama_daemon_down_returns_curated(self, mock_litellm: MagicMock) -> None:
        from sova.llm.litellm_provider import LiteLLMProvider
        from sova.llm.models import CURATED_MODELS

        respx.get("http://localhost:11434/api/tags").mock(side_effect=httpx.ConnectError("refused"))

        provider = LiteLLMProvider(model="ollama/llama3")
        models = await provider.list_available_models()

        assert models == list(CURATED_MODELS)

    @respx.mock
    async def test_list_available_models_openai_compatible_success(self, mock_litellm: MagicMock) -> None:
        from sova.llm.litellm_provider import LiteLLMProvider

        respx.get("http://localhost:8000/v1/models").mock(
            return_value=httpx.Response(200, json={"data": [{"id": "local-model-1"}]})
        )

        provider = LiteLLMProvider(model="local-model-1", api_base="http://localhost:8000/v1")
        models = await provider.list_available_models()

        assert len(models) == 1
        assert models[0].id == "local-model-1"
        assert models[0].source == "openai_compatible"

    @respx.mock
    async def test_list_available_models_openai_compatible_sends_bearer_on_loopback(
        self, mock_litellm: MagicMock
    ) -> None:
        """A loopback endpoint still uses the same OPENAI_API_KEY credential
        the LiteLLM invocation itself resolves this endpoint from: without
        it, a key-protected probe gets 401'd, _fetch_json_entries silently
        turns that into [], and enumeration never caches, retrying forever."""
        from sova.llm.litellm_provider import LiteLLMProvider

        route = respx.get("http://localhost:8000/v1/models").mock(
            return_value=httpx.Response(200, json={"data": [{"id": "local-model-1"}]})
        )

        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test-key"}):
            provider = LiteLLMProvider(model="local-model-1", api_base="http://localhost:8000/v1")
            models = await provider.list_available_models()

        assert len(models) == 1
        assert route.calls.last.request.headers["authorization"] == "Bearer sk-test-key"

    @respx.mock
    async def test_list_available_models_openai_compatible_no_key_sends_no_auth_header(
        self, mock_litellm: MagicMock
    ) -> None:
        from sova.llm.litellm_provider import LiteLLMProvider

        route = respx.get("http://localhost:8000/v1/models").mock(
            return_value=httpx.Response(200, json={"data": [{"id": "local-model-1"}]})
        )

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("OPENAI_API_KEY", None)
            provider = LiteLLMProvider(model="local-model-1", api_base="http://localhost:8000/v1")
            models = await provider.list_available_models()

        assert len(models) == 1
        assert "authorization" not in route.calls.last.request.headers

    @respx.mock
    async def test_list_available_models_openai_compatible_key_withheld_from_plaintext_remote(
        self, mock_litellm: MagicMock
    ) -> None:
        """A non-loopback, non-HTTPS api_base must never receive the bearer
        credential: plaintext HTTP to a remote host is not a safe channel for
        it, unlike a loopback shim or an HTTPS endpoint."""
        from sova.llm.litellm_provider import LiteLLMProvider

        route = respx.get("http://models.example.com/v1/models").mock(
            return_value=httpx.Response(200, json={"data": [{"id": "remote-model-1"}]})
        )

        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test-key"}):
            provider = LiteLLMProvider(model="remote-model-1", api_base="http://models.example.com/v1")
            models = await provider.list_available_models()

        assert len(models) == 1
        assert "authorization" not in route.calls.last.request.headers

    @respx.mock
    async def test_enumeration_identity_scoped_by_openai_api_key(self, mock_litellm: MagicMock) -> None:
        """Two accounts hitting the same api_base must not share one cached
        catalog: _enumerate_openai_compatible() resolves OPENAI_API_KEY at
        call time, so the cache key must change with it or a key rotation
        serves the previous account's models for up to the enumeration TTL."""
        from sova.llm.litellm_provider import LiteLLMProvider

        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-account-a"}):
            provider_a = LiteLLMProvider(model="local-model-1", api_base="http://localhost:8000/v1")
            identity_a = provider_a._enumeration_identity()

        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-account-b"}):
            provider_b = LiteLLMProvider(model="local-model-1", api_base="http://localhost:8000/v1")
            identity_b = provider_b._enumeration_identity()

        assert identity_a != identity_b
        assert "sk-account-a" not in identity_a
        assert "sk-account-b" not in identity_b

    @respx.mock
    async def test_enumeration_identity_no_key_is_stable(self, mock_litellm: MagicMock) -> None:
        from sova.llm.litellm_provider import LiteLLMProvider

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("OPENAI_API_KEY", None)
            provider = LiteLLMProvider(model="local-model-1", api_base="http://localhost:8000/v1")
            identity = provider._enumeration_identity()

        assert identity.startswith("litellm:local-model-1:http://localhost:8000/v1::")

    @respx.mock
    async def test_list_available_models_openai_compatible_skipped_for_local_model(
        self, mock_litellm: MagicMock
    ) -> None:
        """api_base set, but the model ID already identifies an Ollama target:
        /v1/models must never be attempted, only /api/tags."""
        from sova.llm.litellm_provider import LiteLLMProvider

        tags_route = respx.get("http://localhost:11434/api/tags").mock(
            return_value=httpx.Response(200, json={"models": []})
        )
        models_route = respx.get("http://localhost:11434/v1/models").mock(
            return_value=httpx.Response(200, json={"data": [{"id": "should-not-be-fetched"}]})
        )

        provider = LiteLLMProvider(model="ollama/llama3", api_base="http://localhost:11434")
        models = await provider.list_available_models()

        assert tags_route.called
        assert not models_route.called
        assert all(m.id != "should-not-be-fetched" for m in models)

    async def test_list_available_models_openai_compatible_skipped_for_vertex_model(
        self, mock_litellm: MagicMock
    ) -> None:
        """A LiteLLM "vertex_ai/..." model ID must never trigger an OpenAI-
        compatible /v1/models probe, even with api_base set: no HTTP call
        of any kind should be attempted (unmocked respx raises on any call)."""
        from sova.llm.litellm_provider import LiteLLMProvider
        from sova.llm.models import CURATED_MODELS

        with respx.mock:
            provider = LiteLLMProvider(model="vertex_ai/gemini-2.5-pro", api_base="http://localhost:9999")
            models = await provider.list_available_models()

        assert models == list(CURATED_MODELS)

    @respx.mock
    async def test_list_available_models_dedup_keeps_first_occurrence(self, mock_litellm: MagicMock) -> None:
        from sova.llm.litellm_provider import LiteLLMProvider

        respx.get("http://localhost:11434/api/tags").mock(
            return_value=httpx.Response(200, json={"models": [{"name": "shared-model"}]})
        )
        respx.get("http://localhost:11434/v1/models").mock(
            return_value=httpx.Response(200, json={"data": [{"id": "ollama/shared-model"}]})
        )

        provider = LiteLLMProvider(model="ollama/shared-model", api_base="http://localhost:11434")
        models = await provider.list_available_models()

        ids = [m.id for m in models]
        assert ids.count("ollama/shared-model") == 1

    @respx.mock
    async def test_list_available_models_results_are_cached(self, mock_litellm: MagicMock) -> None:
        from sova.llm.litellm_provider import LiteLLMProvider

        route = respx.get("http://localhost:11434/api/tags").mock(
            return_value=httpx.Response(200, json={"models": [{"name": "llama3"}]})
        )

        provider = LiteLLMProvider(model="ollama/llama3")
        first = await provider.list_available_models()
        second = await provider.list_available_models()

        assert first == second
        assert route.call_count == 1

    @respx.mock
    async def test_configured_but_unreachable_fallback_is_not_cached(self, mock_litellm: MagicMock) -> None:
        """A configured-but-down backend is an outage, not a fact about the
        deployment, so the curated fallback must not be pinned for the TTL."""
        from sova.llm.litellm_provider import LiteLLMProvider
        from sova.llm.models import CURATED_MODELS

        route = respx.get("http://localhost:11434/api/tags").mock(side_effect=httpx.ConnectError("refused"))

        provider = LiteLLMProvider(model="ollama/llama3")
        first = await provider.list_available_models()
        second = await provider.list_available_models()

        assert first == list(CURATED_MODELS)
        assert second == list(CURATED_MODELS)
        assert route.call_count == 2  # retried, not served from a cached fallback

    async def test_nothing_configured_fallback_is_cached(self, mock_litellm: MagicMock) -> None:
        """With no enumeration source configured at all, curated is the stable
        answer for this deployment, so it is cached rather than recomputed."""
        from sova.llm.client import get_availability_cache
        from sova.llm.litellm_provider import LiteLLMProvider
        from sova.llm.models import CURATED_MODELS

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ANTHROPIC_VERTEX_PROJECT_ID", None)
            provider = LiteLLMProvider(model="claude-sonnet-4-6")
            models = await provider.list_available_models()
            cached = get_availability_cache().get_enumeration(provider._enumeration_identity())

        assert models == list(CURATED_MODELS)
        assert cached == list(CURATED_MODELS)

    @respx.mock
    @pytest.mark.parametrize(
        "payload",
        [
            "not-an-object",
            {"models": "not-a-list"},
            {"models": ["bare-scalar", 7, None]},
            {},
        ],
        ids=["scalar-body", "non-list-key", "non-dict-entries", "missing-key"],
    )
    async def test_malformed_enumeration_payload_yields_curated(self, mock_litellm: MagicMock, payload: object) -> None:
        """An operator-supplied endpoint can return any shape; every layer is
        checked so a caller's entry.get() can never raise an AttributeError."""
        from sova.llm.litellm_provider import LiteLLMProvider
        from sova.llm.models import CURATED_MODELS

        respx.get("http://localhost:11434/api/tags").mock(return_value=httpx.Response(200, json=payload))

        provider = LiteLLMProvider(model="ollama/llama3")
        models = await provider.list_available_models()

        assert models == list(CURATED_MODELS)

    async def test_enumeration_source_raising_is_treated_as_an_outage(self, mock_litellm: MagicMock) -> None:
        """A source growing an unguarded failure path must not escape
        list_available_models(), and must map to "configured, produced nothing"
        (retried) rather than "not configured" (curated cached for the TTL)."""
        from sova.llm.client import get_availability_cache
        from sova.llm.litellm_provider import LiteLLMProvider
        from sova.llm.models import CURATED_MODELS

        provider = LiteLLMProvider(model="ollama/llama3")
        with patch.object(provider, "_enumerate_ollama", AsyncMock(side_effect=RuntimeError("boom"))):
            models = await provider.list_available_models()

        assert models == list(CURATED_MODELS)
        assert get_availability_cache().get_enumeration(provider._enumeration_identity()) is None

    async def test_enumeration_identity_includes_vertex_project_and_region(self, mock_litellm: MagicMock) -> None:
        """Vertex project/region select which publisher catalog is read, so two
        deployments differing only in those must not share a cache entry."""
        from sova.llm.litellm_provider import LiteLLMProvider

        provider = LiteLLMProvider(model="claude-sonnet-4-6")
        with patch.dict(os.environ, {"ANTHROPIC_VERTEX_PROJECT_ID": "proj-a", "CLOUD_ML_REGION": "us-east5"}):
            first = provider._enumeration_identity()
        with patch.dict(os.environ, {"ANTHROPIC_VERTEX_PROJECT_ID": "proj-b", "CLOUD_ML_REGION": "us-east5"}):
            second = provider._enumeration_identity()
        with patch.dict(os.environ, {"ANTHROPIC_VERTEX_PROJECT_ID": "proj-a", "CLOUD_ML_REGION": "europe-west1"}):
            third = provider._enumeration_identity()

        assert first != second
        assert first != third


# ---------------------------------------------------------------------------
# _is_connection_error
# ---------------------------------------------------------------------------


class TestIsConnectionError:
    @pytest.mark.parametrize(
        ("error", "expected"),
        [
            pytest.param(ConnectionRefusedError("refused"), True, id="connection-refused"),
            pytest.param(ConnectionError("failed"), True, id="connection-error"),
            pytest.param(RuntimeError("Connection refused by server"), True, id="connection-refused-in-message"),
            pytest.param(ValueError("bad value"), False, id="unrelated-error"),
            pytest.param(RuntimeError("Model not found"), False, id="api-error"),
        ],
    )
    def test_classifies(self, error: Exception, expected: bool) -> None:
        from sova.llm.litellm_provider import _is_connection_error

        assert _is_connection_error(error) is expected

    def test_wrapped_connection_error(self) -> None:
        from sova.llm.litellm_provider import _is_connection_error

        inner = ConnectionRefusedError("refused")
        outer = RuntimeError("wrapper")
        outer.__cause__ = inner
        assert _is_connection_error(outer) is True


# ---------------------------------------------------------------------------
# LLMConfig hybrid provider
# ---------------------------------------------------------------------------


class TestHybridConfig:
    def test_hybrid_provider_literal_accepted(self) -> None:
        from sova.config.models import LLMConfig

        cfg = LLMConfig(provider="hybrid")
        assert cfg.provider == "hybrid"
        assert cfg.model == "claude-sonnet-4-6"

    def test_hybrid_defaults_model(self) -> None:
        from sova.config.models import LLMConfig

        cfg = LLMConfig(provider="hybrid", model="")
        assert cfg.model == "claude-sonnet-4-6"

    def test_hybrid_preserves_explicit_model(self) -> None:
        from sova.config.models import LLMConfig

        cfg = LLMConfig(provider="hybrid", model="gpt-4o")
        assert cfg.model == "gpt-4o"


# ---------------------------------------------------------------------------
# Complexity scorer
# ---------------------------------------------------------------------------


class TestComplexityScorer:
    """Tests for sova.llm.complexity module."""

    @pytest.mark.parametrize(
        ("title", "expected"),
        [
            pytest.param("fix typo in README", ComplexityTier.TRIVIAL, id="trivial-typo"),
            pytest.param("rename variable foo", ComplexityTier.TRIVIAL, id="trivial-rename"),
            pytest.param("bump version to 1.2.3", ComplexityTier.TRIVIAL, id="trivial-version-bump"),
            pytest.param("add test for utils", ComplexityTier.SIMPLE, id="simple-add-test"),
            pytest.param("minor fix in parser", ComplexityTier.SIMPLE, id="simple-minor-fix"),
            pytest.param("new endpoint for user search", ComplexityTier.MODERATE, id="moderate-new-endpoint"),
            pytest.param("refactor auth module", ComplexityTier.COMPLEX, id="complex-refactor"),
            pytest.param("migrate database schema", ComplexityTier.COMPLEX, id="complex-migrate"),
            pytest.param("new module for notifications", ComplexityTier.COMPLEX, id="complex-new-module"),
            pytest.param("cross-cutting concern overhaul", ComplexityTier.EPIC, id="epic-cross-cutting"),
            pytest.param("full rewrite of the pipeline", ComplexityTier.EPIC, id="epic-full-rewrite"),
            pytest.param("", ComplexityTier.MODERATE, id="empty-input-defaults-to-moderate"),
        ],
    )
    def test_keywords(self, title: str, expected: ComplexityTier) -> None:
        assert assess_complexity(title, "") == expected

    @pytest.mark.parametrize(
        ("label", "expected"),
        [
            pytest.param("good first issue", ComplexityTier.TRIVIAL, id="good-first-issue"),
            pytest.param("easy", ComplexityTier.SIMPLE, id="easy"),
        ],
    )
    def test_label_based_routing(self, label: str, expected: ComplexityTier) -> None:
        assert assess_complexity("do something", "", labels=[label]) == expected

    def test_file_count_influence(self) -> None:
        result = assess_complexity("fix a thing", "short desc", file_count_estimate=1)
        assert result == ComplexityTier.TRIVIAL

        result = assess_complexity("fix a thing", "short desc", file_count_estimate=20)
        assert result == ComplexityTier.COMPLEX

    def test_file_count_zero_treated_as_no_signal(self) -> None:
        result_with_zero = assess_complexity("fix typo", "", file_count_estimate=0)
        result_without = assess_complexity("fix typo", "")
        assert result_with_zero == result_without

    def test_conflicting_signals_keyword_wins_over_length(self) -> None:
        long_desc = "x " * 3000
        result = assess_complexity("fix typo", long_desc)
        assert result == ComplexityTier.TRIVIAL

    def test_low_keyword_vs_high_multi_signals(self) -> None:
        """Multiple strong signals (label + file count) override a misleading keyword."""
        result = assess_complexity(
            "Rename config",
            "Update 50 modules across the codebase",
            labels=["complex"],
            file_count_estimate=50,
        )
        assert result in (ComplexityTier.COMPLEX, ComplexityTier.EPIC)

    def test_description_length_as_signal(self) -> None:
        short = assess_complexity("do task", "short")
        long_ = assess_complexity("do task", "a " * 2500)
        tiers = list(ComplexityTier)
        assert tiers.index(short) <= tiers.index(long_)

    def test_enum_values_match_task_assessment(self) -> None:
        expected = {"trivial", "simple", "moderate", "complex", "epic"}
        actual = {t.value for t in ComplexityTier}
        assert actual == expected

    @pytest.mark.parametrize(
        ("title", "description", "labels", "file_count", "expected"),
        [
            pytest.param(
                "refactor the auth system",
                "This is a large refactor affecting many files",
                ["complex"],
                10,
                ComplexityTier.COMPLEX,
                id="multiple-signals-combined",
            ),
            # A **Complexity**: line (triage/spec-written) must override every other signal.
            pytest.param(
                "fix typo in README",
                "**Complexity**: epic",
                ["good first issue"],
                1,
                ComplexityTier.EPIC,
                id="explicit-overrides-heuristic-vote",
            ),
            # Issue #1260 review: a coarse explicit line (triage's heuristic never emits EPIC, or one of its
            # hardcoded "moderate" fallbacks) must not downgrade an issue the vote scores higher.
            pytest.param(
                "Refactor entire pipeline",
                "This requires a full rewrite spanning multiple systems with "
                "breaking changes across the whole API surface.\n\n"
                "## Triage Assessment\n**Complexity**: moderate\n",
                ["type: bug"],
                40,
                ComplexityTier.EPIC,
                id="explicit-is-a-floor-not-a-ceiling",
            ),
            # The spec's motivating case: a deeper assessment raising a tier the heuristic vote underestimated.
            pytest.param(
                "fix typo in README",
                "**Complexity**: complex",
                ["good first issue"],
                1,
                ComplexityTier.COMPLEX,
                id="explicit-raises-underestimated-issue",
            ),
        ],
    )
    def test_combined_signals(
        self, title: str, description: str, labels: list[str], file_count: int, expected: ComplexityTier
    ) -> None:
        result = assess_complexity(title, description, labels=labels, file_count_estimate=file_count)
        assert result == expected

    def test_none_labels_accepted(self) -> None:
        assert assess_complexity("fix typo in README", "", labels=None) == assess_complexity(
            "fix typo in README", "", labels=[]
        )

    def test_none_file_count_accepted(self) -> None:
        assert assess_complexity("fix typo in README", "", file_count_estimate=None) == assess_complexity(
            "fix typo in README", ""
        )

    def test_bug_label_casts_no_vote(self) -> None:
        """Issue #1260: a bare 'bug' label has no reliable correlation to size,
        so it must no longer pull complexity toward SIMPLE on its own."""
        with_bug = assess_complexity("fix the thing", "", labels=["bug"])
        without_label = assess_complexity("fix the thing", "")
        assert with_bug == without_label

    def test_bug_label_does_not_affect_other_label_scoring(self) -> None:
        """A 'bug' label alongside a real complexity label must not change the result."""
        result = assess_complexity("do something", "", labels=["bug", "complex"])
        assert result == ComplexityTier.COMPLEX

    @pytest.mark.parametrize(
        ("title", "description"),
        [
            pytest.param("fix typo in README", "**Complexity**: very-high", id="invalid-explicit-value"),
            pytest.param("fix typo in README", "no complexity line here", id="explicit-line-absent"),
            # CodeRabbit finding (PR #1262): title and description are joined with a newline, so a quoted
            # **Complexity**: mention in the title can't run onto the description's line as an override.
            pytest.param(
                "someone quoted **Complexity**: epic in the title", "fix typo in README", id="inline-marker-in-title"
            ),
            # Issue #1260 review finding #7: an unfilled template placeholder copied verbatim into an issue
            # body must not be read as a real assessment.
            pytest.param(
                "fix typo in README", "**Complexity**: simple | moderate | complex", id="template-placeholder-line"
            ),
        ],
    )
    def test_unusable_explicit_complexity_falls_back_to_heuristics(self, title: str, description: str) -> None:
        assert assess_complexity(title, description) == ComplexityTier.TRIVIAL

    def test_explicit_complexity_with_bug_label_does_not_downgrade(self) -> None:
        """issue #1260 review finding #17: a `type: bug` label must not
        interact with the explicit-complexity floor to silently shrink the
        result below what triage/spec asserted."""
        result = assess_complexity(
            "API change across 25 files",
            "Touches the public API contract in a backwards-incompatible way.\n"
            "## Triage Assessment\n**Complexity**: complex\n",
            labels=["type: bug"],
        )
        assert result == ComplexityTier.COMPLEX


class TestScoreDiff:
    """Tests for sova.llm.complexity.score_diff and tier_gap."""

    @pytest.mark.parametrize(
        ("files", "lines", "expected"),
        [
            pytest.param(0, 0, ComplexityTier.TRIVIAL, id="empty"),
            pytest.param(1, 20, ComplexityTier.TRIVIAL, id="trivial-upper-bounds"),
            pytest.param(1, 21, ComplexityTier.SIMPLE, id="lines-raise-past-files"),
            pytest.param(3, 100, ComplexityTier.SIMPLE, id="simple-upper-bounds"),
            pytest.param(2, 400, ComplexityTier.MODERATE, id="moderate-by-lines"),
            pytest.param(8, 10, ComplexityTier.COMPLEX, id="files-raise-past-lines"),
            pytest.param(15, 1200, ComplexityTier.COMPLEX, id="complex-upper-bounds"),
            pytest.param(1, 1201, ComplexityTier.EPIC, id="epic-by-lines"),
            pytest.param(16, 0, ComplexityTier.EPIC, id="epic-by-files"),
        ],
    )
    def test_score_is_higher_of_file_and_line_tier(self, files: int, lines: int, expected: ComplexityTier) -> None:
        from sova.llm.complexity import score_diff

        assert score_diff(files, lines) == expected

    @pytest.mark.parametrize(
        ("observed", "assessed", "gap"),
        [
            (ComplexityTier.COMPLEX, ComplexityTier.SIMPLE, 2),
            (ComplexityTier.TRIVIAL, ComplexityTier.EPIC, -4),
            (ComplexityTier.EPIC, ComplexityTier.EPIC, 0),
        ],
    )
    def test_tier_gap_compares_tier_order(self, observed: ComplexityTier, assessed: ComplexityTier, gap: int) -> None:
        from sova.llm.complexity import tier_gap

        assert tier_gap(observed, assessed) == gap


class TestExtractExplicitComplexity:
    """Tests for sova.llm.complexity.extract_explicit_complexity."""

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            pytest.param("**Complexity**: moderate", ComplexityTier.MODERATE, id="valid-tier"),
            pytest.param("**COMPLEXITY**: Complex", ComplexityTier.COMPLEX, id="case-insensitive"),
            pytest.param("no complexity line here", None, id="no-line"),
            pytest.param("**Complexity**: very-high", None, id="invalid-value"),
            pytest.param("", None, id="empty-text"),
            # Issue #1260: triage appends its line first, then Research/Spec sections append their own,
            # deeper-informed line below it. The later line must win.
            pytest.param(
                "## Triage Assessment\n**Complexity**: moderate\n\n## Research\n**Complexity**: complex\n",
                ComplexityTier.COMPLEX,
                id="last-occurrence-wins",
            ),
            # A typo'd last line must not silently fall back to an earlier valid one: the most recent
            # assessment attempt is what the caller should trust or discard.
            pytest.param(
                "**Complexity**: complex\n**Complexity**: not-a-real-tier\n", None, id="last-occurrence-invalid"
            ),
            # CodeRabbit finding (PR #1262): the marker must be anchored to a standalone line.
            pytest.param(
                "The reporter wrote **Complexity**: epic in their original comment, but that was a guess.",
                None,
                id="inline-quoted-marker",
            ),
            # Leading whitespace on an otherwise standalone line (e.g. inside a list item) still matches.
            pytest.param("  **Complexity**: complex\n", ComplexityTier.COMPLEX, id="indented-marker"),
            # Issue #1260 review finding #7: spec.md's and research.md's own templates copied verbatim into
            # an issue body must not be read as a real assessment.
            pytest.param("**Complexity**: simple | moderate | complex", None, id="spec-template-placeholder"),
            pytest.param("**Complexity**: {complexity rating}", None, id="research-template-placeholder"),
        ],
    )
    def test_extracts(self, text: str, expected: ComplexityTier | None) -> None:
        from sova.llm.complexity import extract_explicit_complexity

        assert extract_explicit_complexity(text) == expected


# ---------------------------------------------------------------------------
# Anthropic rate card (compute_anthropic_cost)
# ---------------------------------------------------------------------------


class TestAnthropicRateCard:
    def test_known_model_cost(self) -> None:
        from sova.llm.models import compute_anthropic_cost

        cost = compute_anthropic_cost("claude-sonnet-5", input_tokens=1000, output_tokens=500)
        expected = Decimal("2") * 1000 / Decimal("1000000") + Decimal("10") * 500 / Decimal("1000000")
        assert cost == expected.quantize(Decimal("0.000001"))

    @pytest.mark.parametrize(
        ("model", "input_tokens", "output_tokens", "expected"),
        [
            pytest.param("gpt-4o", 1000, 500, "0", id="unknown-model-is-free"),
            pytest.param("claude-sonnet-5", 0, 0, "0", id="zero-tokens"),
            pytest.param("claude-opus-5", 1_000_000, 0, "5.000000", id="opus"),
            pytest.param("claude-haiku-4-5-20251001", 1_000_000, 1_000_000, "6.000000", id="haiku"),
            pytest.param("claude-fable-5", 1_000_000, 0, "10.000000", id="fable"),
        ],
    )
    def test_model_rates(self, model: str, input_tokens: int, output_tokens: int, expected: str) -> None:
        from sova.llm.models import compute_anthropic_cost

        cost = compute_anthropic_cost(model, input_tokens=input_tokens, output_tokens=output_tokens)
        assert cost == Decimal(expected)

    def test_dated_snapshot_is_priced_as_its_family(self) -> None:
        from sova.llm.models import compute_anthropic_cost

        cost = compute_anthropic_cost("claude-sonnet-5-20260101", input_tokens=1000, output_tokens=500)
        assert cost == compute_anthropic_cost("claude-sonnet-5", input_tokens=1000, output_tokens=500)
        assert cost > Decimal("0")

    @pytest.mark.parametrize(
        ("model", "expected"),
        [
            pytest.param("claude-sonnet-5", "2", id="known-model"),
            pytest.param("gpt-4o", "0", id="unknown-model"),
            # Bare family aliases (the config default, e.g. "opus") must resolve to a nonzero rate;
            # otherwise the compression-savings estimate is always $0.
            pytest.param("opus", "4", id="bare-alias-opus"),
            pytest.param("sonnet", "2", id="bare-alias-sonnet"),
            pytest.param("haiku", "0.10", id="bare-alias-haiku"),
        ],
    )
    def test_input_rate_per_mtok(self, model: str, expected: str) -> None:
        from sova.llm.models import input_rate_per_mtok

        assert input_rate_per_mtok(model) == Decimal(expected)

    def test_resolve_model_alias_known(self) -> None:
        from sova.llm.models import resolve_model_alias

        assert resolve_model_alias("sonnet") == "claude-sonnet-5-6"
        assert resolve_model_alias("opus") == "claude-opus-5-6"
        assert resolve_model_alias("haiku") == "claude-haiku-5-5"
        assert resolve_model_alias("smart") == "claude-opus-5-6"
        assert resolve_model_alias("fast") == "claude-sonnet-5-6"
        assert resolve_model_alias("cheap") == "claude-haiku-5-5"

    def test_resolve_model_alias_passes_through_unknown(self) -> None:
        from sova.llm.models import resolve_model_alias

        assert resolve_model_alias("claude-sonnet-5") == "claude-sonnet-5"
        assert resolve_model_alias("ollama/qwen3:8b") == "ollama/qwen3:8b"
        assert resolve_model_alias("") == ""

    def test_cache_tokens(self) -> None:
        from sova.llm.models import compute_anthropic_cost

        cost_no_cache = compute_anthropic_cost("claude-sonnet-5", input_tokens=1000, output_tokens=100)
        cost_with_cache = compute_anthropic_cost(
            "claude-sonnet-5",
            input_tokens=500,
            output_tokens=100,
            cache_read_tokens=500,
            cache_creation_tokens=0,
        )
        assert cost_with_cache < cost_no_cache

    def test_uncached_input_is_billed_in_full_alongside_cache_reads(self) -> None:
        """input_tokens is the API's uncached count; cache reads are never subtracted from it."""
        from sova.llm.models import compute_anthropic_cost

        cost = compute_anthropic_cost("claude-sonnet-5", input_tokens=30_000, output_tokens=0, cache_read_tokens=50_000)
        # 30K uncached at $2 plus 50K cache reads at 0.1 x $2.
        assert cost == Decimal("0.070000")

    def test_cache_creation_tokens_increase_cost(self) -> None:
        from sova.llm.models import compute_anthropic_cost

        cost_no_cache = compute_anthropic_cost("claude-sonnet-5", input_tokens=1000, output_tokens=100)
        cost_with_creation = compute_anthropic_cost(
            "claude-sonnet-5",
            input_tokens=1000,
            output_tokens=100,
            cache_creation_tokens=500,
        )
        assert cost_with_creation > cost_no_cache

    def test_batch_result_succeeded_with_error(self) -> None:
        from sova.llm.models import BatchRequest, BatchResult

        req = BatchRequest(custom_id="test", prompt="hello")
        result = BatchResult(request=req, error="something went wrong")
        assert result.succeeded is False


class TestRateCardPerModel:
    """Every priced model: its own rates, cache-read price and prompt-length tier."""

    @pytest.mark.parametrize(
        ("model", "input_rate", "output_rate"),
        [
            ("claude-fable-5-1", "10", "50"),
            ("claude-fable-5", "10", "50"),
            ("claude-opus-5-6", "4", "20"),
            ("claude-opus-5-5", "4", "20"),
            ("claude-opus-5", "5", "25"),
            ("claude-sonnet-5-6", "2", "10"),
            ("claude-sonnet-5-5", "2", "10"),
            ("claude-sonnet-5", "2", "10"),
            ("claude-haiku-5-5", "0.10", "0.50"),
            ("claude-haiku-4-5", "1", "5"),
            ("claude-haiku-4-5-20251001", "1", "5"),
            ("claude-opus-4-8", "5", "25"),
            ("claude-opus-4-7", "5", "25"),
            ("claude-opus-4-6", "5", "25"),
            ("claude-opus-4-5-20251101", "5", "25"),
            ("claude-opus-4-1", "15", "75"),
            ("claude-opus-4-1-20250805", "15", "75"),
            ("claude-opus-4-0", "15", "75"),
            ("claude-opus-4-20250514", "15", "75"),
            ("claude-sonnet-4-6", "3", "15"),
            ("claude-sonnet-4-5", "3", "15"),
            ("claude-sonnet-4-5@20250929", "3", "15"),
            ("claude-sonnet-4-0", "3", "15"),
            ("claude-sonnet-4-20250514", "3", "15"),
        ],
    )
    def test_input_and_output_rates(self, model: str, input_rate: str, output_rate: str) -> None:
        from sova.llm.models import compute_anthropic_cost

        # 50K tokens keeps Haiku 5.5 on its lower prompt-length tier.
        input_cost = compute_anthropic_cost(model, input_tokens=50_000, output_tokens=0)
        output_cost = compute_anthropic_cost(model, input_tokens=0, output_tokens=50_000)
        assert input_cost == (Decimal(input_rate) * 50_000 / 1_000_000).quantize(Decimal("0.000001"))
        assert output_cost == (Decimal(output_rate) * 50_000 / 1_000_000).quantize(Decimal("0.000001"))

    @pytest.mark.parametrize(
        ("model", "cache_read_per_mtok"),
        [
            ("claude-fable-5-1", "0.25"),
            ("claude-fable-5", "1"),
            ("claude-opus-5-6", "0.20"),
            ("claude-opus-5-5", "0.20"),
            ("claude-opus-5", "0.50"),
            ("claude-sonnet-5-6", "0.10"),
            ("claude-sonnet-5-5", "0.20"),
            ("claude-sonnet-5", "0.20"),
            ("claude-haiku-5-5", "0.01"),
            ("claude-haiku-4-5", "0.10"),
        ],
    )
    def test_cache_read_price(self, model: str, cache_read_per_mtok: str) -> None:
        """Cache reads are not a flat tenth of the input rate: several models read cheaper."""
        from sova.llm.models import compute_anthropic_cost

        cost = compute_anthropic_cost(model, input_tokens=0, output_tokens=0, cache_read_tokens=10_000)
        assert cost == (Decimal(cache_read_per_mtok) * 10_000 / 1_000_000).quantize(Decimal("0.000001"))

    @pytest.mark.parametrize(
        "model",
        [
            "claude-opus-5-6",
            "claude-sonnet-5-6",
            "claude-opus-5-5",
            "claude-sonnet-5-5",
            "claude-fable-5-1",
            "claude-haiku-5-5",
        ],
    )
    def test_cache_creation_is_a_quarter_over_input(self, model: str) -> None:
        from sova.llm.models import compute_anthropic_cost, input_rate_per_mtok

        cost = compute_anthropic_cost(model, input_tokens=0, output_tokens=0, cache_creation_tokens=10_000)
        expected = input_rate_per_mtok(model) * Decimal("1.25") * 10_000 / 1_000_000
        assert cost == expected.quantize(Decimal("0.000001"))

    @pytest.mark.parametrize(
        ("input_tokens", "output_tokens", "expected"),
        [
            # The issue says "up to 100K": exactly 100K tokens still bills at $0.10 / $0.50.
            pytest.param(100_000, 1_000, "0.010500", id="at-threshold-is-lower-tier"),
            pytest.param(200_000, 10_000, "0.125000", id="above-threshold-is-higher-tier"),
        ],
    )
    def test_haiku_55_prompt_length_tier(self, input_tokens: int, output_tokens: int, expected: str) -> None:
        from sova.llm.models import compute_anthropic_cost

        cost = compute_anthropic_cost("claude-haiku-5-5", input_tokens=input_tokens, output_tokens=output_tokens)
        assert cost == Decimal(expected)

    def test_haiku_55_one_token_over_threshold_flips_the_tier(self) -> None:
        from sova.llm.models import compute_anthropic_cost

        at = compute_anthropic_cost("claude-haiku-5-5", input_tokens=100_000, output_tokens=0)
        over = compute_anthropic_cost("claude-haiku-5-5", input_tokens=100_001, output_tokens=0)
        assert at == Decimal("0.010000")
        # 100,001 tokens at $0.50/MTok is 0.0500005, which rounds half-even to 0.050000.
        # A $1/MTok mistake would give 0.100001 and the lower tier 0.010000.
        assert over == Decimal("0.050000")

    def test_haiku_55_output_follows_the_prompt_tier(self) -> None:
        """A long prompt reprices the output too, not just the input."""
        from sova.llm.models import compute_anthropic_cost

        short = compute_anthropic_cost("claude-haiku-5-5", input_tokens=1_000, output_tokens=1_000_000)
        long = compute_anthropic_cost("claude-haiku-5-5", input_tokens=150_000, output_tokens=1_000_000)
        assert short == Decimal("0.500100")
        assert long == Decimal("2.575000")

    def test_haiku_55_tier_counts_cache_tokens_in_the_prompt(self) -> None:
        """Prompt length is everything sent: uncached input plus cache reads plus cache writes."""
        from sova.llm.models import compute_anthropic_cost

        # 50K uncached alone is the lower tier; with 60K of cache reads the prompt is 110K.
        read = compute_anthropic_cost(
            "claude-haiku-5-5", input_tokens=50_000, output_tokens=0, cache_read_tokens=60_000
        )
        assert read == Decimal("0.028000")  # 50K at $0.50 plus 60K reads at 0.1 x $0.50, not the $0.10 tier
        # Same for 100K of cache writes with a handful of uncached tokens.
        write = compute_anthropic_cost(
            "claude-haiku-5-5", input_tokens=10, output_tokens=0, cache_creation_tokens=100_000
        )
        assert write == Decimal("0.062505")  # 10 at $0.50 plus 100K writes at 1.25 x $0.50

    @pytest.mark.parametrize(
        "model",
        [
            "claude-opus-5-6",
            "claude-sonnet-5-6",
            "claude-opus-5-5",
            "claude-sonnet-5-5",
            "claude-fable-5-1",
            "claude-haiku-4-5",
        ],
    )
    def test_other_models_have_no_prompt_length_tier(self, model: str) -> None:
        from sova.llm.models import compute_anthropic_cost, input_rate_per_mtok

        cost = compute_anthropic_cost(model, input_tokens=500_000, output_tokens=0)
        assert cost == (input_rate_per_mtok(model) * Decimal("0.5")).quantize(Decimal("0.000001"))

    def test_input_rate_per_mtok_reports_the_base_rate(self) -> None:
        from sova.llm.models import input_rate_per_mtok

        assert input_rate_per_mtok("claude-haiku-5-5") == Decimal("0.10")
        assert input_rate_per_mtok("claude-opus-5-5") == Decimal("4")

    def test_defaults_and_short_names_are_the_same_release(self) -> None:
        """A model update that moves one and forgets the other fails here."""
        from sova.config.models import DEFAULT_OPUS_MODEL, DEFAULT_SONNET_MODEL
        from sova.llm.models import resolve_model_alias

        assert resolve_model_alias("opus") == DEFAULT_OPUS_MODEL
        assert resolve_model_alias("sonnet") == DEFAULT_SONNET_MODEL

    def test_every_alias_target_is_priced(self) -> None:
        from sova.llm.models import CostSource, compute_model_cost, resolve_model_alias

        for alias in ("opus", "sonnet", "haiku", "smart", "fast", "cheap"):
            cost, source = compute_model_cost(alias, input_tokens=1_000, output_tokens=1_000)
            assert source == CostSource.PRICED, alias
            assert cost > Decimal("0"), alias
            assert resolve_model_alias(alias).startswith("claude-"), alias


class TestRateCardLookup:
    """An exact model ID wins; otherwise only a trailing snapshot date is stripped."""

    def test_newer_release_is_not_priced_as_the_older_one_it_extends(self) -> None:
        """A release whose ID extends an older one (opus-5-5 vs opus-5) is not shadowed by it."""
        from sova.llm.models import input_rate_per_mtok

        assert input_rate_per_mtok("claude-opus-5-5") == Decimal("4")
        assert input_rate_per_mtok("claude-opus-5") == Decimal("5")
        assert input_rate_per_mtok("claude-sonnet-5-5") == Decimal("2")
        assert input_rate_per_mtok("claude-haiku-5-5") == Decimal("0.10")
        assert input_rate_per_mtok("claude-haiku-4-5") == Decimal("1")

    def test_opus_46_is_not_priced_as_opus_4(self) -> None:
        """Opus 4.5 onward dropped to $5/$25; the broad claude-opus-4 entry ($15/$75) is for Opus 4 and 4.1 only."""
        from sova.llm.models import compute_anthropic_cost, input_rate_per_mtok

        assert input_rate_per_mtok("claude-opus-4-6") == Decimal("5")
        assert input_rate_per_mtok("claude-opus-4-1") == Decimal("15")
        assert input_rate_per_mtok("claude-opus-4-20250514") == Decimal("15")
        assert input_rate_per_mtok("claude-opus-4-1-20250805") == Decimal("15")
        cache_read = compute_anthropic_cost(
            "claude-opus-4-6", input_tokens=0, output_tokens=0, cache_read_tokens=10_000
        )
        assert cache_read == Decimal("0.005000")

    @pytest.mark.parametrize(
        ("snapshot", "family_rate"),
        [
            ("claude-opus-5-6-20261201", "4"),
            ("claude-opus-5-5-20261001", "4"),
            ("claude-opus-5-20260101", "5"),
            ("claude-sonnet-5-6-20261201", "2"),
            ("claude-sonnet-5-5-20261001", "2"),
            ("claude-haiku-5-5-20261101", "0.10"),
            ("claude-haiku-4-5-20251001", "1"),
            ("claude-fable-5-1-20260301", "10"),
        ],
    )
    def test_dated_snapshot_falls_back_to_its_own_family_entry(self, snapshot: str, family_rate: str) -> None:
        from sova.llm.models import input_rate_per_mtok

        assert input_rate_per_mtok(snapshot) == Decimal(family_rate)

    def test_snapshot_of_a_newer_release_keeps_that_releases_cache_read_price(self) -> None:
        from sova.llm.models import compute_anthropic_cost

        exact = compute_anthropic_cost("claude-opus-5-5", input_tokens=0, output_tokens=0, cache_read_tokens=10_000)
        snapshot = compute_anthropic_cost(
            "claude-opus-5-5-20261001", input_tokens=0, output_tokens=0, cache_read_tokens=10_000
        )
        assert snapshot == exact == Decimal("0.002000")

    def test_vertex_style_at_date_snapshot_falls_back_to_its_family(self) -> None:
        from sova.llm.models import input_rate_per_mtok

        assert input_rate_per_mtok("claude-sonnet-4-5@20250929") == Decimal("3")
        assert input_rate_per_mtok("claude-haiku-4-5@20251001") == Decimal("1")

    def test_fable_51_has_its_own_entry_and_a_sibling_version_does_not_borrow_it(self) -> None:
        """Fable 5.1 reads its cache at 0.025x; Fable 5 must not inherit that, and a later sibling is unpriced."""
        from sova.llm.models import compute_anthropic_cost

        def cache_read_cost(model: str) -> Decimal:
            return compute_anthropic_cost(model, input_tokens=0, output_tokens=0, cache_read_tokens=10_000)

        assert cache_read_cost("claude-fable-5-1") == Decimal("0.002500")
        assert cache_read_cost("claude-fable-5-1-20260301") == Decimal("0.002500")
        assert cache_read_cost("claude-fable-5") == Decimal("0.010000")
        assert cache_read_cost("claude-fable-5-2") == Decimal("0")

    @pytest.mark.parametrize(
        "model",
        [
            "claude-opus-5-7",
            "claude-sonnet-5-7",
            "claude-haiku-5-6",
            "claude-fable-5-2",
            "claude-opus-4-9",
            "claude-sonnet-4-9",
            "claude-opus-5-5-preview",
            "claude-opus-5-5-2026",
        ],
    )
    def test_release_that_extends_a_known_id_is_unknown_until_it_has_an_entry(self, model: str) -> None:
        """A later release must report UNKNOWN, not borrow the older model's price and read as PRICED."""
        from sova.llm.models import CostSource, compute_anthropic_cost, compute_model_cost, input_rate_per_mtok

        assert input_rate_per_mtok(model) == Decimal("0")
        assert compute_anthropic_cost(model, input_tokens=1_000_000, output_tokens=1_000_000) == Decimal("0")
        assert compute_model_cost(model, 1_000_000, 1_000_000) == (Decimal("0"), CostSource.UNKNOWN)

    def test_unknown_models_still_cost_zero(self) -> None:
        from sova.llm.models import CostSource, compute_anthropic_cost, compute_model_cost, input_rate_per_mtok

        assert compute_anthropic_cost("gpt-4o", input_tokens=1000, output_tokens=500) == Decimal("0")
        assert compute_anthropic_cost("claude-unreleased-9", input_tokens=1000, output_tokens=500) == Decimal("0")
        assert input_rate_per_mtok("claude-unreleased-9") == Decimal("0")
        assert compute_model_cost("gpt-4o", 1000, 500) == (Decimal("0"), CostSource.UNKNOWN)
        assert compute_model_cost("claude-unreleased-9", 1000, 500) == (Decimal("0"), CostSource.UNKNOWN)

    def test_compute_model_cost_prices_a_current_release(self) -> None:
        from sova.llm.models import CostSource, compute_model_cost

        cost, source = compute_model_cost("claude-opus-5-5", 1_000_000, 0)
        assert (cost, source) == (Decimal("4.000000"), CostSource.PRICED)


# The pilot model's LiteLLM rates (per token), pinned here so a LiteLLM upgrade that reprices it cannot move the
# pilot figure. A fake module stands in for LiteLLM, which is an optional extra CI may not install.
_PILOT_RATES = {
    "input_cost_per_token": 2e-06,
    "cache_read_input_token_cost": 1e-07,
    "output_cost_per_token": 1e-05,
}


def _fake_litellm(model_cost: dict[str, dict[str, float]]) -> object:
    import types

    module = types.ModuleType("litellm")
    module.model_cost = model_cost  # type: ignore[attr-defined]
    return module


class TestEstimateOpenAICost:
    def test_pilot_turn_costs_twelve_cents(self) -> None:
        """192,750 input (142,822 of them cached) and 887 output tokens on gpt-6.1-sol (issue #1394)."""
        import sys

        from sova.llm.models import estimate_openai_cost

        with patch.dict(sys.modules, {"litellm": _fake_litellm({"gpt-6.1-sol": _PILOT_RATES})}):
            cost = estimate_openai_cost("gpt-6.1-sol", 192_750, 142_822, 887)

        assert cost is not None
        assert cost == Decimal("0.123008")
        assert cost.quantize(Decimal("0.0001")) == Decimal("0.1230")

    def test_pinned_pilot_rates_match_the_installed_litellm_table(self) -> None:
        """The pinned rates are the real table's, so the pilot figure above is the one production computes.

        Skipped where LiteLLM (an optional extra) is not installed or has no entry for the pilot model.
        """
        litellm = pytest.importorskip("litellm")
        entry = litellm.model_cost.get("gpt-6.1-sol")
        if not isinstance(entry, dict):
            pytest.skip("installed LiteLLM has no gpt-6.1-sol entry")

        assert {key: entry.get(key) for key in _PILOT_RATES} == _PILOT_RATES

    @pytest.mark.parametrize(
        ("model", "rates", "input_tokens", "cached", "output", "expected"),
        [
            # A provider prefix the table does not carry is stripped.
            ("openai/gpt-6.1-sol", _PILOT_RATES, 1_000_000, 0, 0, Decimal("2.000000")),
            # No cache-read rate: cached tokens bill at the input rate, never for free.
            (
                "gpt-6.1-sol",
                {"input_cost_per_token": 2e-06, "output_cost_per_token": 1e-05},
                1_000_000,
                1_000_000,
                0,
                Decimal("2.000000"),
            ),
            # Cached above input (malformed usage) is clamped, so the uncached share is never negative.
            ("gpt-6.1-sol", _PILOT_RATES, 1_000_000, 5_000_000, 0, Decimal("0.100000")),
            # No usage on a priced model is a known zero, not an unpriced one.
            ("gpt-6.1-sol", _PILOT_RATES, 0, 0, 0, Decimal("0.000000")),
        ],
    )
    def test_priced_model(
        self,
        model: str,
        rates: dict[str, float],
        input_tokens: int,
        cached: int,
        output: int,
        expected: Decimal,
    ) -> None:
        import sys

        from sova.llm.models import estimate_openai_cost

        with patch.dict(sys.modules, {"litellm": _fake_litellm({"gpt-6.1-sol": rates})}):
            assert estimate_openai_cost(model, input_tokens, cached, output) == expected

    @pytest.mark.parametrize("model", ["gpt-unreleased-9", "", "codex"])
    def test_unpriced_model_is_none(self, model: str) -> None:
        import sys

        from sova.llm.models import estimate_openai_cost

        with patch.dict(sys.modules, {"litellm": _fake_litellm({"gpt-6.1-sol": _PILOT_RATES})}):
            assert estimate_openai_cost(model, 1000, 0, 1000) is None

    @pytest.mark.parametrize(
        "rates",
        [
            {"input_cost_per_token": "free", "output_cost_per_token": 1e-05},
            {"input_cost_per_token": 2e-06, "output_cost_per_token": [1]},
            {"input_cost_per_token": 2e-06, "output_cost_per_token": -1e-05},
            {"input_cost_per_token": float("nan"), "output_cost_per_token": 1e-05},
            {"input_cost_per_token": True, "output_cost_per_token": 1e-05},
            {"input_cost_per_token": 2e-06, "output_cost_per_token": 1e-05, "cache_read_input_token_cost": "x"},
        ],
        ids=["text", "list", "negative", "nan", "bool", "bad-cache-rate"],
    )
    def test_a_malformed_rate_reads_as_unpriced(self, rates: dict[str, object]) -> None:
        """The table is external data: a bad entry must degrade to unpriced, never raise inside a stream parser."""
        import sys

        from sova.llm.models import estimate_openai_cost

        with patch.dict(sys.modules, {"litellm": _fake_litellm({"gpt-6.1-sol": rates})}):
            assert estimate_openai_cost("gpt-6.1-sol", 1000, 10, 1000) is None

    def test_missing_litellm_is_none(self) -> None:
        import sys

        from sova.llm.models import estimate_openai_cost

        with patch.dict(sys.modules, {"litellm": None}):
            assert estimate_openai_cost("gpt-6.1-sol", 1000, 0, 1000) is None

    def test_a_failed_import_is_tried_once(self) -> None:
        """A missing LiteLLM costs one import attempt per process, not a ``sys.path`` walk per priced turn."""
        import builtins
        import sys

        from sova.llm.models import estimate_openai_cost

        real_import = builtins.__import__
        attempts: list[str] = []

        def _import(name: str, *args: object, **kwargs: object) -> object:
            if name == "litellm":
                attempts.append(name)
            return real_import(name, *args, **kwargs)

        with patch.dict(sys.modules, {"litellm": None}), patch.object(builtins, "__import__", _import):
            assert estimate_openai_cost("gpt-6.1-sol", 1000, 0, 1000) is None
            assert estimate_openai_cost("gpt-6.1-sol", 1000, 0, 1000) is None

        assert attempts == ["litellm"]

    def test_a_failed_import_is_warned_once_naming_the_cause(self) -> None:
        """Without LiteLLM every estimate is $0 unknown: the operator sees why, not a per-model warning."""
        import sys

        from sova.llm.models import estimate_openai_cost

        with patch.dict(sys.modules, {"litellm": None}), patch("sova.llm.models.log") as mock_log:
            estimate_openai_cost("gpt-6.1-sol", 1000, 0, 1000)
            estimate_openai_cost("gpt-6.1-sol", 1000, 0, 1000)

        warnings = [call.args[0] for call in mock_log.warning.call_args_list]
        assert warnings == ["llm.litellm_price_table_unavailable"]

    def test_a_malformed_exact_entry_falls_back_to_the_stripped_key(self) -> None:
        import sys

        from sova.llm.models import estimate_openai_cost

        table = {
            "openai/gpt-6.1-sol": {"input_cost_per_token": "n/a", "output_cost_per_token": 1e-05},
            "gpt-6.1-sol": _PILOT_RATES,
        }
        with patch.dict(sys.modules, {"litellm": _fake_litellm(table)}):
            assert estimate_openai_cost("openai/gpt-6.1-sol", 1_000_000, 0, 0) == Decimal("2.000000")

    @pytest.mark.parametrize("model", ["ollama_chat/gpt-6.1-sol", "openrouter/gpt-6.1-sol", "openai/"])
    def test_a_non_openai_prefix_is_not_priced_at_openai_rates(self, model: str) -> None:
        """A local or third-party model named like an OpenAI one must not be billed at OpenAI's price."""
        import sys

        from sova.llm.models import estimate_openai_cost

        with patch.dict(sys.modules, {"litellm": _fake_litellm({"gpt-6.1-sol": _PILOT_RATES})}):
            assert estimate_openai_cost(model, 1000, 0, 1000) is None

    def test_the_exact_key_wins_over_the_stripped_one(self) -> None:
        import sys

        from sova.llm.models import estimate_openai_cost

        table = {
            "azure/gpt-6.1-sol": {"input_cost_per_token": 4e-06, "output_cost_per_token": 0},
            "gpt-6.1-sol": _PILOT_RATES,
        }
        with patch.dict(sys.modules, {"litellm": _fake_litellm(table)}):
            assert estimate_openai_cost("azure/gpt-6.1-sol", 1_000_000, 0, 0) == Decimal("4.000000")
            assert estimate_openai_cost("openai/gpt-6.1-sol", 1_000_000, 0, 0) == Decimal("2.000000")


# ---------------------------------------------------------------------------
# AnthropicAPIProvider
# ---------------------------------------------------------------------------


class _MockAnthropicUsage:
    def __init__(
        self,
        input_tokens: int = 100,
        output_tokens: int = 50,
        cache_read_input_tokens: int = 0,
        cache_creation_input_tokens: int = 0,
    ) -> None:
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.cache_read_input_tokens = cache_read_input_tokens
        self.cache_creation_input_tokens = cache_creation_input_tokens


class _MockTextBlock:
    def __init__(self, text: str = "Hello") -> None:
        self.type = "text"
        self.text = text


class _MockAnthropicResponse:
    def __init__(
        self,
        text: str = "Hello from Anthropic",
        model: str = "claude-sonnet-5",
        input_tokens: int = 100,
        output_tokens: int = 50,
    ) -> None:
        self.content = [_MockTextBlock(text)]
        self.model = model
        self.usage = _MockAnthropicUsage(input_tokens=input_tokens, output_tokens=output_tokens)
        self.stop_reason = "end_turn"


class _MockAnthropicModelEntry:
    def __init__(self, id: str, display_name: str = "") -> None:  # noqa: A002 (mirrors the SDK's own field name)
        self.id = id
        self.display_name = display_name


class _MockAnthropicModelsPage:
    """Minimal async-iterable double for the SDK's AsyncPage[ModelInfo]."""

    def __init__(self, models: list) -> None:
        self._models = models

    def __aiter__(self):
        return self._agen()

    async def _agen(self):
        for m in self._models:
            yield m


class TestAnthropicAPIProvider:
    @pytest.fixture
    def mock_anthropic(self):
        """Mock anthropic at module level so the import check passes."""
        import importlib
        import sys

        mock_module = MagicMock()
        mock_module.__version__ = "0.39.0"
        mock_client = AsyncMock()
        mock_module.AsyncAnthropic.return_value = mock_client

        old = sys.modules.get("anthropic")
        sys.modules["anthropic"] = mock_module

        import sova.llm.providers.anthropic_api as api_mod

        api_mod.anthropic = mock_module
        api_mod._HAS_ANTHROPIC = True

        yield mock_module

        if old is not None:
            sys.modules["anthropic"] = old
        else:
            sys.modules.pop("anthropic", None)
        importlib.reload(api_mod)

    def test_capabilities(self, mock_anthropic: MagicMock) -> None:
        from sova.llm.providers.anthropic_api import AnthropicAPIProvider

        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-test-key"}):
            caps = AnthropicAPIProvider().capabilities
        assert caps.supports_cli_fallback is False
        assert caps.supports_budget_cap is False
        assert caps.reports_cost is False
        # True since list_available_models() enumerates the account's real
        # catalog via the SDK's models.list().
        assert caps.dynamic_models is True

    async def test_default_model_is_the_current_sonnet(self, mock_anthropic: MagicMock) -> None:
        from sova.llm.models import resolve_model_alias
        from sova.llm.providers.anthropic_api import AnthropicAPIProvider

        client = mock_anthropic.AsyncAnthropic.return_value
        client.messages.create = AsyncMock(
            return_value=_MockAnthropicResponse(text="ok", model="claude-sonnet-5-6"),
        )

        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-test-key"}):
            await AnthropicAPIProvider().invoke("Hello")

        assert client.messages.create.call_args.kwargs["model"] == "claude-sonnet-5-6"
        assert client.messages.create.call_args.kwargs["model"] == resolve_model_alias("sonnet")

    async def test_invoke_basic(self, mock_anthropic: MagicMock) -> None:
        from sova.llm.providers.anthropic_api import AnthropicAPIProvider

        client = mock_anthropic.AsyncAnthropic.return_value
        client.messages.create = AsyncMock(
            return_value=_MockAnthropicResponse(text="API response", model="claude-sonnet-5"),
        )

        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-test-key"}):
            provider = AnthropicAPIProvider()
            result = await provider.invoke("Hello")

        assert result.text == "API response"
        assert result.model == "claude-sonnet-5"
        assert result.input_tokens == 100
        assert result.output_tokens == 50
        assert result.cost_usd > Decimal("0")
        assert result.stop_reason == "end_turn"
        assert result.duration_ms >= 0

        client.messages.create.assert_called_once()
        call_kwargs = client.messages.create.call_args[1]
        assert call_kwargs["model"] == "claude-sonnet-5-6"
        assert call_kwargs["messages"] == [{"role": "user", "content": "Hello"}]

    async def test_invoke_with_system_prompt(self, mock_anthropic: MagicMock) -> None:
        from sova.llm.providers.anthropic_api import AnthropicAPIProvider

        client = mock_anthropic.AsyncAnthropic.return_value
        client.messages.create = AsyncMock(return_value=_MockAnthropicResponse())

        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-test-key"}):
            provider = AnthropicAPIProvider()
            await provider.invoke("Hello", system_prompt="Be helpful")

        call_kwargs = client.messages.create.call_args[1]
        assert call_kwargs["system"] == "Be helpful"

    async def test_invoke_with_model_override(self, mock_anthropic: MagicMock) -> None:
        from sova.llm.providers.anthropic_api import AnthropicAPIProvider

        client = mock_anthropic.AsyncAnthropic.return_value
        client.messages.create = AsyncMock(
            return_value=_MockAnthropicResponse(model="claude-opus-5"),
        )

        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-test-key"}):
            provider = AnthropicAPIProvider()
            await provider.invoke("Hello", model="claude-opus-5")

        call_kwargs = client.messages.create.call_args[1]
        assert call_kwargs["model"] == "claude-opus-5"

    async def test_invoke_resolves_aliases(self, mock_anthropic: MagicMock) -> None:
        from sova.llm.providers.anthropic_api import AnthropicAPIProvider

        client = mock_anthropic.AsyncAnthropic.return_value
        client.messages.create = AsyncMock(return_value=_MockAnthropicResponse())

        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-test-key"}):
            provider = AnthropicAPIProvider()
            await provider.invoke("Hello", model="sonnet")

        call_kwargs = client.messages.create.call_args[1]
        assert call_kwargs["model"] == "claude-sonnet-5-6"

    async def test_invoke_missing_api_key(self, mock_anthropic: MagicMock) -> None:
        from sova.llm.providers.anthropic_api import AnthropicAPIProvider

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ANTHROPIC_API_KEY", None)
            provider = AnthropicAPIProvider()
            with pytest.raises(RuntimeError, match="API key is not configured"):
                await provider.invoke("Hello")

    async def test_invoke_uses_explicit_api_key(self, mock_anthropic: MagicMock) -> None:
        from sova.llm.providers.anthropic_api import AnthropicAPIProvider

        client = mock_anthropic.AsyncAnthropic.return_value
        client.messages.create = AsyncMock(return_value=_MockAnthropicResponse())

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ANTHROPIC_API_KEY", None)
            provider = AnthropicAPIProvider(api_key="sk-explicit-key")
            await provider.invoke("Hello")

        mock_anthropic.AsyncAnthropic.assert_called_once_with(api_key="sk-explicit-key")

    async def test_explicit_key_overrides_env(self, mock_anthropic: MagicMock) -> None:
        from sova.llm.providers.anthropic_api import AnthropicAPIProvider

        client = mock_anthropic.AsyncAnthropic.return_value
        client.messages.create = AsyncMock(return_value=_MockAnthropicResponse())

        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-env-key"}):
            provider = AnthropicAPIProvider(api_key="sk-explicit-key")
            await provider.invoke("Hello")

        mock_anthropic.AsyncAnthropic.assert_called_once_with(api_key="sk-explicit-key")

    async def test_check_available_explicit_key(self, mock_anthropic: MagicMock) -> None:
        from sova.llm.providers.anthropic_api import AnthropicAPIProvider

        client = mock_anthropic.AsyncAnthropic.return_value
        client.models.list = AsyncMock(return_value=[])

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ANTHROPIC_API_KEY", None)
            provider = AnthropicAPIProvider(api_key="sk-explicit-key")
            ok, msg = await provider.check_available()
            assert ok is True
            assert "anthropic SDK" in msg

    async def test_invoke_api_error_sanitized(self, mock_anthropic: MagicMock) -> None:
        from sova.llm.providers.anthropic_api import AnthropicAPIProvider

        client = mock_anthropic.AsyncAnthropic.return_value
        client.messages.create = AsyncMock(
            side_effect=Exception("auth failed for key sk-secret-123"),
        )

        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-secret-123"}):
            provider = AnthropicAPIProvider()
            with pytest.raises(RuntimeError, match="Anthropic API error") as exc_info:
                await provider.invoke("Hello")
            assert "sk-secret-123" not in str(exc_info.value)

    async def test_invoke_sdk_error_maps_to_typed_error(self, mock_anthropic: MagicMock) -> None:
        from sova.llm.errors import RateLimitError
        from sova.llm.providers.anthropic_api import AnthropicAPIProvider

        client = mock_anthropic.AsyncAnthropic.return_value
        client.messages.create = AsyncMock(
            side_effect=type("RateLimitError", (Exception,), {})("slow down"),
        )

        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-test-key"}):
            provider = AnthropicAPIProvider()
            with pytest.raises(RateLimitError, match="Anthropic API error"):
                await provider.invoke("Hello")

    async def test_streaming_sdk_error_yields_result_then_raises_typed(self, mock_anthropic: MagicMock) -> None:
        """The partial result event is still emitted before the typed raise."""
        from sova.llm.errors import ProviderUnavailableError
        from sova.llm.providers.anthropic_api import AnthropicAPIProvider

        client = mock_anthropic.AsyncAnthropic.return_value
        client.messages.stream = MagicMock(side_effect=ConnectionRefusedError("daemon down"))

        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-test-key"}):
            provider = AnthropicAPIProvider()
            events = []
            with pytest.raises(ProviderUnavailableError, match="Anthropic streaming error"):
                async for event in provider.invoke_streaming("Hello"):
                    events.append(event)

        assert [e.type for e in events] == ["result"]
        assert events[0].result is not None
        assert events[0].result.stop_reason == "error"

    async def test_invoke_sdk_error_stays_catchable_as_runtime_error(self, mock_anthropic: MagicMock) -> None:
        """Existing `except RuntimeError` call sites keep catching provider failures."""
        from sova.llm.providers.anthropic_api import AnthropicAPIProvider

        client = mock_anthropic.AsyncAnthropic.return_value
        client.messages.create = AsyncMock(side_effect=Exception("upstream exploded"))

        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-test-key"}):
            provider = AnthropicAPIProvider()
            with pytest.raises(RuntimeError, match="upstream exploded"):
                await provider.invoke("Hello")

    async def test_check_available_no_sdk(self) -> None:
        import sova.llm.providers.anthropic_api as api_mod

        original = api_mod._HAS_ANTHROPIC
        api_mod._HAS_ANTHROPIC = False
        try:
            from sova.llm.providers.anthropic_api import AnthropicAPIProvider

            with pytest.raises(ImportError, match="anthropic is not installed"):
                AnthropicAPIProvider()
        finally:
            api_mod._HAS_ANTHROPIC = original

    async def test_check_available_no_key(self, mock_anthropic: MagicMock) -> None:
        from sova.llm.providers.anthropic_api import AnthropicAPIProvider

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ANTHROPIC_API_KEY", None)
            provider = AnthropicAPIProvider()
            ok, msg = await provider.check_available()
            assert ok is False
            assert "ANTHROPIC_API_KEY" in msg

    async def test_check_available_success(self, mock_anthropic: MagicMock) -> None:
        from sova.llm.providers.anthropic_api import AnthropicAPIProvider

        client = mock_anthropic.AsyncAnthropic.return_value
        client.models.list = AsyncMock(return_value=[])

        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-test-key"}):
            provider = AnthropicAPIProvider()
            ok, msg = await provider.check_available()
            assert ok is True
            assert "anthropic SDK" in msg

    async def test_check_available_auth_error(self, mock_anthropic: MagicMock) -> None:
        from sova.llm.providers.anthropic_api import AnthropicAPIProvider

        mock_anthropic.AsyncAnthropic.return_value.messages.create = AsyncMock(
            side_effect=Exception("invalid api key"),
        )

        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-test-key"}):
            provider = AnthropicAPIProvider()
            ok, msg = await provider.check_available()
            assert ok is False
            assert "unavailable" in msg.lower()

    async def test_check_available_no_models_attr(self, mock_anthropic: MagicMock) -> None:
        """Check available makes a real API call to validate credentials."""
        from sova.llm.providers.anthropic_api import AnthropicAPIProvider

        # Mock the messages.create call to return successfully
        mock_anthropic.AsyncAnthropic.return_value.messages.create = AsyncMock(
            return_value=MagicMock(content=[MagicMock(type="text", text="test")])
        )

        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-test-key"}):
            provider = AnthropicAPIProvider()
            ok, msg = await provider.check_available()
            assert ok is True
            assert "anthropic SDK" in msg

    def test_create_provider_forwards_api_key(self, mock_anthropic: MagicMock) -> None:
        from sova.config.models import LLMConfig
        from sova.llm.provider import create_provider

        with (
            patch.dict(os.environ, {}, clear=False),
            patch("sova.llm.keyring_store.get_secret", return_value=None),
        ):
            os.environ.pop("ANTHROPIC_API_KEY", None)
            provider = create_provider(LLMConfig(provider="anthropic", model="claude-opus-5", api_key="sk-from-config"))

        assert provider._api_key == "sk-from-config"
        assert provider._default_model == "claude-opus-5"

    def test_create_provider_prefers_keyring_over_db_api_key(self, mock_anthropic: MagicMock) -> None:
        """When the OS keyring holds the key, it wins over the plaintext db value."""
        from sova.config.models import LLMConfig
        from sova.llm.provider import create_provider

        with patch("sova.llm.keyring_store.get_secret", return_value="sk-from-keyring"):
            provider = create_provider(LLMConfig(provider="anthropic", api_key="sk-from-db"))

        assert provider._api_key == "sk-from-keyring"

    def test_create_provider_falls_back_to_db_when_sentinel_unresolvable(self, mock_anthropic: MagicMock) -> None:
        """A sentinel db value with no matching keyring entry resolves to empty, not the sentinel."""
        from sova.config.models import LLMConfig
        from sova.llm.keyring_store import SENTINEL
        from sova.llm.provider import create_provider

        with (
            patch.dict(os.environ, {}, clear=False),
            patch("sova.llm.keyring_store.get_secret", return_value=None),
        ):
            os.environ.pop("ANTHROPIC_API_KEY", None)
            provider = create_provider(LLMConfig(provider="anthropic", api_key=SENTINEL))

        assert provider._api_key == ""

    def test_create_provider_resolves_model_alias(self, mock_anthropic: MagicMock) -> None:
        """llm.model may be an alias name, not just a native ID."""
        from sova.config.models import LLMConfig
        from sova.llm.provider import create_provider

        provider = create_provider(
            LLMConfig(
                provider="anthropic",
                model="smart",
                model_aliases={"smart": "claude-opus-5"},
            )
        )
        assert provider._default_model == "claude-opus-5"

    def test_normalize_model_name(self, mock_anthropic: MagicMock) -> None:
        from sova.llm.providers.anthropic_api import AnthropicAPIProvider

        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-test-key"}):
            provider = AnthropicAPIProvider()
        assert provider.normalize_model_name("sonnet") == "claude-sonnet-5-6"
        assert provider.normalize_model_name("opus") == "claude-opus-5-6"
        assert provider.normalize_model_name("haiku") == "claude-haiku-5-5"
        assert provider.normalize_model_name("fast") == "claude-sonnet-5-6"
        assert provider.normalize_model_name("smart") == "claude-opus-5-6"
        assert provider.normalize_model_name("cheap") == "claude-haiku-5-5"
        assert provider.normalize_model_name("claude-opus-5") == "claude-opus-5"

    async def test_invoke_with_max_tokens(self, mock_anthropic: MagicMock) -> None:
        from sova.llm.providers.anthropic_api import AnthropicAPIProvider

        client = mock_anthropic.AsyncAnthropic.return_value
        client.messages.create = AsyncMock(return_value=_MockAnthropicResponse())

        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-test-key"}):
            provider = AnthropicAPIProvider()
            await provider.invoke("Hello", max_tokens=8192)

        call_kwargs = client.messages.create.call_args[1]
        assert call_kwargs["max_tokens"] == 8192

    async def test_invoke_with_timeout(self, mock_anthropic: MagicMock) -> None:
        from sova.llm.providers.anthropic_api import AnthropicAPIProvider

        client = mock_anthropic.AsyncAnthropic.return_value
        client.messages.create = AsyncMock(return_value=_MockAnthropicResponse())

        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-test-key"}):
            provider = AnthropicAPIProvider()
            await provider.invoke("Hello", timeout=30.0)

        call_kwargs = client.messages.create.call_args[1]
        assert call_kwargs["timeout"] == 30.0

    async def test_invoke_streaming_basic(self, mock_anthropic: MagicMock) -> None:
        from sova.llm.providers.anthropic_api import AnthropicAPIProvider

        msg_usage = MagicMock(input_tokens=100, cache_read_input_tokens=0, cache_creation_input_tokens=0)
        message_start_event = MagicMock(type="message_start")
        message_start_event.message = MagicMock(model="claude-sonnet-5", usage=msg_usage)

        delta1 = MagicMock(type="content_block_delta")
        delta1.delta = MagicMock(text="Hello ")

        delta2 = MagicMock(type="content_block_delta")
        delta2.delta = MagicMock(text="world")

        delta_usage = MagicMock(output_tokens=50)
        message_delta = MagicMock(type="message_delta")
        message_delta.delta = MagicMock(stop_reason="end_turn")
        message_delta.usage = delta_usage

        async def mock_events():
            for e in [message_start_event, delta1, delta2, message_delta]:
                yield e

        stream_ctx = AsyncMock()
        stream_ctx.__aenter__ = AsyncMock(return_value=stream_ctx)
        stream_ctx.__aexit__ = AsyncMock(return_value=False)
        stream_ctx.__aiter__ = lambda self: mock_events()

        client = mock_anthropic.AsyncAnthropic.return_value
        client.messages.stream = MagicMock(return_value=stream_ctx)

        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-test-key"}):
            provider = AnthropicAPIProvider()
            events = []
            async for event in provider.invoke_streaming("Hello"):
                events.append(event)

        content_events = [e for e in events if e.type == "content"]
        result_events = [e for e in events if e.type == "result"]
        assert len(content_events) == 2
        assert content_events[0].text == "Hello "
        assert content_events[1].text == "world"
        assert len(result_events) == 1
        assert result_events[0].result is not None
        assert result_events[0].result.text == "Hello world"
        assert result_events[0].result.input_tokens == 100
        assert result_events[0].result.output_tokens == 50
        assert result_events[0].result.stop_reason == "end_turn"

    async def test_invoke_streaming_error(self, mock_anthropic: MagicMock) -> None:
        from sova.llm.providers.anthropic_api import AnthropicAPIProvider

        async def mock_events():
            yield MagicMock(type="content_block_delta", delta=MagicMock(text="partial"))
            raise Exception("stream broke")

        stream_ctx = AsyncMock()
        stream_ctx.__aenter__ = AsyncMock(return_value=stream_ctx)
        stream_ctx.__aexit__ = AsyncMock(return_value=False)
        stream_ctx.__aiter__ = lambda self: mock_events()

        client = mock_anthropic.AsyncAnthropic.return_value
        client.messages.stream = MagicMock(return_value=stream_ctx)

        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-test-key"}):
            provider = AnthropicAPIProvider()
            with pytest.raises(RuntimeError, match="Anthropic streaming error"):
                events = []
                async for event in provider.invoke_streaming("Hello"):
                    events.append(event)

        result_events = [e for e in events if e.type == "result"]
        assert len(result_events) == 1
        assert result_events[0].result.stop_reason == "error"
        assert result_events[0].result.text == "partial"

    async def test_check_available_sdk_false_on_instance(self, mock_anthropic: MagicMock) -> None:
        """check_available returns False when _HAS_ANTHROPIC is set to False after construction."""
        import sova.llm.providers.anthropic_api as api_mod
        from sova.llm.providers.anthropic_api import AnthropicAPIProvider

        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-test-key"}):
            provider = AnthropicAPIProvider()
            api_mod._HAS_ANTHROPIC = False
            try:
                ok, msg = await provider.check_available()
                assert ok is False
                assert "not installed" in msg
            finally:
                api_mod._HAS_ANTHROPIC = True

    async def test_invoke_streaming_no_usage(self, mock_anthropic: MagicMock) -> None:
        """Stream events without usage info still produce a valid result."""
        from sova.llm.providers.anthropic_api import AnthropicAPIProvider

        delta = MagicMock(type="content_block_delta")
        delta.delta = MagicMock(text="hello")

        unknown_event = MagicMock(type="unknown_event")

        async def mock_events():
            for e in [delta, unknown_event]:
                yield e

        stream_ctx = AsyncMock()
        stream_ctx.__aenter__ = AsyncMock(return_value=stream_ctx)
        stream_ctx.__aexit__ = AsyncMock(return_value=False)
        stream_ctx.__aiter__ = lambda self: mock_events()

        client = mock_anthropic.AsyncAnthropic.return_value
        client.messages.stream = MagicMock(return_value=stream_ctx)

        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-test-key"}):
            provider = AnthropicAPIProvider()
            events = []
            async for event in provider.invoke_streaming("test"):
                events.append(event)

        result_events = [e for e in events if e.type == "result"]
        assert len(result_events) == 1
        assert result_events[0].result.text == "hello"
        assert result_events[0].result.input_tokens == 0
        assert result_events[0].result.output_tokens == 0

    async def test_invoke_streaming_with_system_prompt(self, mock_anthropic: MagicMock) -> None:
        from sova.llm.providers.anthropic_api import AnthropicAPIProvider

        async def mock_events():
            delta = MagicMock(type="content_block_delta")
            delta.delta = MagicMock(text="ok")
            yield delta

        stream_ctx = AsyncMock()
        stream_ctx.__aenter__ = AsyncMock(return_value=stream_ctx)
        stream_ctx.__aexit__ = AsyncMock(return_value=False)
        stream_ctx.__aiter__ = lambda self: mock_events()

        client = mock_anthropic.AsyncAnthropic.return_value
        client.messages.stream = MagicMock(return_value=stream_ctx)

        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-test-key"}):
            provider = AnthropicAPIProvider()
            events = []
            async for event in provider.invoke_streaming("Hello", system_prompt="Be helpful"):
                events.append(event)

        call_kwargs = client.messages.stream.call_args[1]
        assert call_kwargs["system"] == "Be helpful"

    async def test_invoke_streaming_with_max_tokens(self, mock_anthropic: MagicMock) -> None:
        from sova.llm.providers.anthropic_api import AnthropicAPIProvider

        async def mock_events():
            delta = MagicMock(type="content_block_delta")
            delta.delta = MagicMock(text="ok")
            yield delta

        stream_ctx = AsyncMock()
        stream_ctx.__aenter__ = AsyncMock(return_value=stream_ctx)
        stream_ctx.__aexit__ = AsyncMock(return_value=False)
        stream_ctx.__aiter__ = lambda self: mock_events()

        client = mock_anthropic.AsyncAnthropic.return_value
        client.messages.stream = MagicMock(return_value=stream_ctx)

        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-test-key"}):
            provider = AnthropicAPIProvider()
            events = []
            async for event in provider.invoke_streaming("Hello", max_tokens=8192):
                events.append(event)

        call_kwargs = client.messages.stream.call_args[1]
        assert call_kwargs["max_tokens"] == 8192

    async def test_invoke_streaming_with_timeout(self, mock_anthropic: MagicMock) -> None:
        from sova.llm.providers.anthropic_api import AnthropicAPIProvider

        async def mock_events():
            delta = MagicMock(type="content_block_delta")
            delta.delta = MagicMock(text="ok")
            yield delta

        stream_ctx = AsyncMock()
        stream_ctx.__aenter__ = AsyncMock(return_value=stream_ctx)
        stream_ctx.__aexit__ = AsyncMock(return_value=False)
        stream_ctx.__aiter__ = lambda self: mock_events()

        client = mock_anthropic.AsyncAnthropic.return_value
        client.messages.stream = MagicMock(return_value=stream_ctx)

        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-test-key"}):
            provider = AnthropicAPIProvider()
            events = []
            async for event in provider.invoke_streaming("Hello", timeout=30.0):
                events.append(event)

        call_kwargs = client.messages.stream.call_args[1]
        assert call_kwargs["timeout"] == 30.0

    async def test_invoke_streaming_error_sanitized(self, mock_anthropic: MagicMock) -> None:
        from sova.llm.providers.anthropic_api import AnthropicAPIProvider

        client = mock_anthropic.AsyncAnthropic.return_value
        client.messages.stream = MagicMock(
            side_effect=Exception("auth failed for key sk-secret-456"),
        )

        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-secret-456"}):
            provider = AnthropicAPIProvider()
            with pytest.raises(RuntimeError, match="Anthropic streaming error") as exc_info:
                async for _ in provider.invoke_streaming("Hello"):
                    pass
            assert "sk-secret-456" not in str(exc_info.value)

    async def test_invoke_non_text_content_blocks(self, mock_anthropic: MagicMock) -> None:
        from sova.llm.providers.anthropic_api import AnthropicAPIProvider

        class _MockToolUseBlock:
            type = "tool_use"
            id = "call_123"
            name = "my_tool"
            input = {}

        response = _MockAnthropicResponse(text="Hello")
        response.content = [_MockToolUseBlock()]

        client = mock_anthropic.AsyncAnthropic.return_value
        client.messages.create = AsyncMock(return_value=response)

        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-test-key"}):
            provider = AnthropicAPIProvider()
            result = await provider.invoke("Hello")

        assert result.text == ""
        assert result.input_tokens == 100
        assert result.output_tokens == 50
        assert result.cost_usd > Decimal("0")

    async def test_list_available_models_maps_sdk_results(self, mock_anthropic: MagicMock) -> None:
        from sova.llm.client import reset_availability_cache
        from sova.llm.models import ModelFamily
        from sova.llm.providers.anthropic_api import AnthropicAPIProvider

        client = mock_anthropic.AsyncAnthropic.return_value
        client.models.list = AsyncMock(
            return_value=_MockAnthropicModelsPage(
                [
                    _MockAnthropicModelEntry("claude-opus-5-6", "Claude Opus 5.6"),
                    _MockAnthropicModelEntry("mystery-model-9000"),
                ]
            )
        )

        reset_availability_cache()
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-test-key"}):
            models = await AnthropicAPIProvider().list_available_models()
        reset_availability_cache()

        assert {m.id for m in models} == {"claude-opus-5-6", "mystery-model-9000"}
        opus = next(m for m in models if m.id == "claude-opus-5-6")
        assert opus.family == ModelFamily.ANTHROPIC
        assert opus.tier == "smart"
        assert opus.display_name == "Claude Opus 5.6"
        assert opus.source == "anthropic_api"
        mystery = next(m for m in models if m.id == "mystery-model-9000")
        assert mystery.family == ModelFamily.UNKNOWN
        assert mystery.tier == ""
        assert mystery.display_name == "mystery-model-9000"

    async def test_list_available_models_allow_probe_false_skips_network(self, mock_anthropic: MagicMock) -> None:
        from sova.llm.models import CURATED_MODELS
        from sova.llm.providers.anthropic_api import AnthropicAPIProvider

        client = mock_anthropic.AsyncAnthropic.return_value
        client.models.list = AsyncMock(side_effect=AssertionError("must not be called"))

        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-test-key"}):
            models = await AnthropicAPIProvider().list_available_models(allow_probe=False)

        assert models == list(CURATED_MODELS)
        client.models.list.assert_not_called()

    async def test_list_available_models_no_api_key_returns_curated(self, mock_anthropic: MagicMock) -> None:
        from sova.llm.models import CURATED_MODELS
        from sova.llm.providers.anthropic_api import AnthropicAPIProvider

        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": ""}):
            models = await AnthropicAPIProvider(api_key="").list_available_models()

        assert models == list(CURATED_MODELS)

    async def test_list_available_models_sdk_failure_falls_back_to_curated(self, mock_anthropic: MagicMock) -> None:
        from sova.llm.client import reset_availability_cache
        from sova.llm.models import CURATED_MODELS
        from sova.llm.providers.anthropic_api import AnthropicAPIProvider

        client = mock_anthropic.AsyncAnthropic.return_value
        client.models.list = AsyncMock(side_effect=RuntimeError("boom"))

        reset_availability_cache()
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-test-key"}):
            models = await AnthropicAPIProvider().list_available_models()
        reset_availability_cache()

        assert models == list(CURATED_MODELS)

    async def test_list_available_models_empty_catalog_is_not_cached(self, mock_anthropic: MagicMock) -> None:
        """An authenticated account that lists no model at all is a service-side
        anomaly, handled like the other providers' outage path: curated is
        served, but never cached as this deployment's answer."""
        from sova.llm.client import get_availability_cache, reset_availability_cache
        from sova.llm.models import CURATED_MODELS
        from sova.llm.providers.anthropic_api import AnthropicAPIProvider, _anthropic_api_enumeration_identity

        client = mock_anthropic.AsyncAnthropic.return_value
        client.models.list = AsyncMock(return_value=_MockAnthropicModelsPage([]))

        reset_availability_cache()
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-test-key"}):
            models = await AnthropicAPIProvider().list_available_models()
            cached = get_availability_cache().get_enumeration(_anthropic_api_enumeration_identity("sk-test-key"))
        reset_availability_cache()

        assert models == list(CURATED_MODELS)
        assert cached is None
        assert client.models.list.await_count == 1


class TestCreateProviderAnthropic:
    def test_create_provider_anthropic(self) -> None:
        from sova.config.models import LLMConfig
        from sova.llm.provider import create_provider

        with (
            patch.dict("sys.modules", {"anthropic": MagicMock(__version__="0.39.0")}),
            patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-test-key"}),
        ):
            import sova.llm.providers.anthropic_api as api_mod

            api_mod._HAS_ANTHROPIC = True
            api_mod.anthropic = MagicMock()

            from sova.llm.providers.anthropic_api import AnthropicAPIProvider

            provider = create_provider(LLMConfig(provider="anthropic"))
            assert isinstance(provider, AnthropicAPIProvider)

    def test_create_provider_anthropic_in_available_list(self) -> None:
        from sova.config.models import LLMConfig
        from sova.llm.provider import create_provider

        with pytest.raises(ValueError, match="anthropic") as exc_info:
            create_provider(LLMConfig.model_construct(provider="nonexistent"))
        assert "anthropic" in str(exc_info.value)


class TestLLMConfigAnthropic:
    def test_anthropic_provider_accepted(self) -> None:
        from sova.config.models import LLMConfig

        cfg = LLMConfig(provider="anthropic")
        assert cfg.provider == "anthropic"

    def test_default_still_claude_code(self) -> None:
        from sova.config.models import LLMConfig

        cfg = LLMConfig()
        assert cfg.provider == "claude-code"


# ---------------------------------------------------------------------------
# Client: classify_content_type()
# ---------------------------------------------------------------------------


class TestClassifyContentType:
    @pytest.mark.parametrize(
        ("payload", "expected"),
        [
            pytest.param("diff --git a/f b/f\n@@ -1 +1 @@", "diff", id="diff"),
            pytest.param("@@ -1,2 +1,2 @@ context", "diff", id="diff-hunk-header"),
            pytest.param('{"key": "value"}', "json", id="json-object"),
            pytest.param("[1, 2, 3]", "json", id="json-array"),
            pytest.param("def foo():\n    return 1", "code", id="code"),
            pytest.param("Just some prose describing a task.", "text", id="text-default"),
            pytest.param("hi", "text", id="short-payload"),
            pytest.param("", "text", id="empty-payload"),
            pytest.param('   {"a": 1}', "json", id="leading-whitespace-stripped"),
            # A JSON marker beyond the first 100 chars must not flip the result.
            pytest.param("x" * 200 + "{", "text", id="only-prefix-inspected"),
        ],
    )
    def test_classifies(self, payload: str, expected: str) -> None:
        from sova.llm.client import classify_content_type

        assert classify_content_type(payload) == expected

    @pytest.mark.parametrize(
        "prefix",
        [
            "def foo():",
            "class Bar:",
            "import sys",
            "from typing import List",
            "function doSomething() {",
            "const x = 1;",
            "public class Main {",
            "package main",
            "#include <stdio.h>",
        ],
    )
    def test_code_all_prefixes(self, prefix: str) -> None:
        """Verify all code prefixes in _CODE_PREFIXES are detected."""
        from sova.llm.client import classify_content_type

        assert classify_content_type(prefix) == "code"


# ---------------------------------------------------------------------------
# Client: maybe_compress()
# ---------------------------------------------------------------------------


class TestMaybeCompress:
    def _cfg(self, *, enabled: bool):
        from sova.config.models import HeadroomConfig, ProjectConfig

        return ProjectConfig(compression=HeadroomConfig(enabled=enabled))

    def test_config_none_returns_prompt(self) -> None:
        from sova.llm import client

        with patch.object(client, "_try_load_config", return_value=None):
            assert client.maybe_compress("hello") == "hello"

    def test_disabled_returns_prompt(self) -> None:
        from sova.llm import client

        with patch.object(client, "_try_load_config", return_value=self._cfg(enabled=False)):
            assert client.maybe_compress("x" * 100) == "x" * 100

    def test_disabled_does_not_import_compression(self) -> None:
        from sova.llm import client

        with (
            patch.object(client, "_try_load_config", return_value=self._cfg(enabled=False)),
            patch("sova.llm.compression.compress") as mock_compress,
        ):
            client.maybe_compress("x" * 100)
        mock_compress.assert_not_called()

    def test_enabled_calls_compress_with_content_type(self) -> None:
        from sova.llm import client

        payload = '{"key": ' + '"' + "v" * 100 + '"}'
        with (
            patch.object(client, "_try_load_config", return_value=self._cfg(enabled=True)),
            patch("sova.llm.compression.compress", return_value="COMPRESSED") as mock_compress,
        ):
            assert client.maybe_compress(payload) == "COMPRESSED"
        mock_compress.assert_called_once_with(payload, content_type="json", cwd=None)

    def test_error_returns_prompt(self) -> None:
        from sova.llm import client

        with (
            patch.object(client, "_try_load_config", return_value=self._cfg(enabled=True)),
            patch("sova.llm.compression.compress", side_effect=RuntimeError("boom")),
        ):
            assert client.maybe_compress("hello world") == "hello world"


# ---------------------------------------------------------------------------
# Client: compression wiring into entry points
# ---------------------------------------------------------------------------


class TestCompressionWiring:
    async def test_invoke_compresses_prompt(self) -> None:
        from sova.llm import client

        provider = MagicMock()
        provider.invoke = AsyncMock(return_value=LLMResult(text="ok", model="test"))
        with (
            patch.object(client, "get_provider", return_value=provider),
            patch.object(client, "maybe_compress", return_value="COMPRESSED") as mock_compress,
            patch.object(client, "_try_load_config", return_value=None),
        ):
            await client.invoke("original prompt")
        mock_compress.assert_called_once()
        assert provider.invoke.call_args[0][0] == "COMPRESSED"

    async def test_invoke_preserves_system_prompt_uncompressed(self) -> None:
        from sova.llm import client

        provider = MagicMock()
        provider.invoke = AsyncMock(return_value=LLMResult(text="ok", model="test"))
        with (
            patch.object(client, "get_provider", return_value=provider),
            patch.object(client, "maybe_compress", return_value="COMPRESSED") as mock_compress,
            patch.object(client, "_try_load_config", return_value=None),
        ):
            await client.invoke("user prompt", system_prompt="system prompt")
        mock_compress.assert_called_once_with("user prompt", None, cfg=None)
        assert provider.invoke.call_args.kwargs["system_prompt"] == "system prompt"

    async def test_invoke_command_compresses_args_only(self) -> None:
        from sova.llm import client

        provider = MagicMock()
        provider.invoke_command = AsyncMock(return_value=LLMResult(text="ok", model="test"))
        with (
            patch.object(client, "get_provider", return_value=provider),
            patch.object(client, "maybe_compress", return_value="COMPRESSED_ARGS") as mock_compress,
            patch.object(client, "_try_load_config", return_value=None),
        ):
            await client.invoke_command("/develop", args="42")
        mock_compress.assert_called_once_with("42", None, cfg=None)
        assert provider.invoke_command.call_args[0][0] == "/develop"
        assert provider.invoke_command.call_args[0][1] == "COMPRESSED_ARGS"

    async def test_invoke_command_no_args_skips_compression(self) -> None:
        from sova.llm import client

        provider = MagicMock()
        provider.invoke_command = AsyncMock(return_value=LLMResult(text="ok", model="test"))
        with (
            patch.object(client, "get_provider", return_value=provider),
            patch.object(client, "maybe_compress") as mock_compress,
        ):
            await client.invoke_command("/review")
        mock_compress.assert_not_called()

    async def test_invoke_batch_compresses_each_without_mutating(self) -> None:
        from sova.llm import client
        from sova.llm.models import BatchRequest

        provider = MagicMock()
        provider.invoke_batch = AsyncMock(return_value=[])
        reqs = [
            BatchRequest(custom_id="a", prompt="p1"),
            BatchRequest(custom_id="b", prompt="p2"),
        ]
        with (
            patch.object(client, "get_provider", return_value=provider),
            patch.object(
                client, "maybe_compress", side_effect=lambda p, cwd=None, cfg=None: p.upper()
            ) as mock_compress,
            patch.object(client, "_try_load_config", return_value=None) as mock_load,
            patch("sova.llm.providers.anthropic_batch.create_batch_provider", return_value=None),
        ):
            await client.invoke_batch(reqs)
        assert mock_compress.call_count == 2
        # Config is loaded once for the whole batch, not once per request: each
        # load opens a DB connection and reparses sova.toml.
        assert mock_load.call_count == 1
        sent = provider.invoke_batch.call_args[0][0]
        assert [r.prompt for r in sent] == ["P1", "P2"]
        # Caller-supplied requests must not be mutated in place.
        assert [r.prompt for r in reqs] == ["p1", "p2"]

    async def test_invoke_batch_empty_list_skips_compression(self) -> None:
        """Verify empty batch returns early without compression or config loading."""
        from sova.llm import client

        with patch.object(client, "maybe_compress") as mock_compress:
            result = await client.invoke_batch([])
        assert result == []
        mock_compress.assert_not_called()

    async def test_invoke_streaming_compresses_prompt(self) -> None:
        from sova.llm import client

        provider = MagicMock()
        captured: dict[str, str] = {}

        async def fake_stream(prompt: str, **_kwargs: object):
            captured["prompt"] = prompt
            if False:
                yield  # pragma: no cover - makes this an async generator

        provider.invoke_streaming = fake_stream
        with (
            patch.object(client, "get_provider", return_value=provider),
            patch.object(client, "maybe_compress", return_value="COMPRESSED") as mock_compress,
        ):
            async for _event in client.invoke_streaming("original prompt"):
                pass
        mock_compress.assert_called_once()
        assert captured["prompt"] == "COMPRESSED"


# ---------------------------------------------------------------------------
# Client: compression savings recording on invoke()
# ---------------------------------------------------------------------------


class TestCompressionSavingsRecording:
    async def _invoke_with_compression(self, original: str, compressed: str, input_tokens: int = 0) -> LLMResult:
        from sova.llm import client

        provider = MagicMock()
        provider.invoke = AsyncMock(return_value=LLMResult(text="ok", model="test", input_tokens=input_tokens))
        with (
            patch.object(client, "get_provider", return_value=provider),
            patch.object(client, "maybe_compress", return_value=compressed),
            patch.object(client, "_try_load_config", return_value=None),
        ):
            return await client.invoke(original)

    async def test_records_savings_when_compressed(self) -> None:
        result = await self._invoke_with_compression("x" * 400, "y" * 100, input_tokens=1000)
        assert result.tokens_saved == 75  # (400 - 100) // 4
        assert result.pre_compression_input_tokens == 1075

    async def test_identity_passthrough_leaves_columns_null(self) -> None:
        from sova.llm import client

        provider = MagicMock()
        provider.invoke = AsyncMock(return_value=LLMResult(text="ok", model="test", input_tokens=500))
        prompt = "x" * 400
        with (
            patch.object(client, "get_provider", return_value=provider),
            # maybe_compress returns the exact same object -> compression not applied.
            patch.object(client, "maybe_compress", side_effect=lambda p, cwd=None, cfg=None: p),
            patch.object(client, "_try_load_config", return_value=None),
        ):
            result = await client.invoke(prompt)
        assert result.tokens_saved is None
        assert result.pre_compression_input_tokens is None

    async def test_expanded_payload_clamps_to_zero(self) -> None:
        result = await self._invoke_with_compression("short", "longer output", input_tokens=200)
        assert result.tokens_saved == 0
        assert result.pre_compression_input_tokens == 200


class TestClaudeCodeAuthAwareness:
    """check_available() must report authentication, not just installation.

    An installed but logged-out CLI passes --version and then fails every
    agent run at invocation time.
    """

    @staticmethod
    def _results(version_out: str, auth_out: str, auth_rc: int = 0):
        from sova.utils.shell import ShellResult

        return [
            ShellResult(returncode=0, stdout=version_out, stderr=""),
            ShellResult(returncode=auth_rc, stdout=auth_out, stderr=""),
        ]

    async def test_logged_in_reports_account_and_subscription(self) -> None:
        from sova.llm.providers.claude_code import ClaudeCodeProvider

        auth = '{"loggedIn": true, "email": "dev@example.com", "subscriptionType": "max"}'
        with (
            patch("sova.llm.providers.claude_code.shutil.which", return_value="/usr/local/bin/claude"),
            patch(
                "sova.llm.providers.claude_code.run",
                new_callable=AsyncMock,
                side_effect=self._results("2.1.259 (Claude Code)\n", auth),
            ),
        ):
            available, detail = await ClaudeCodeProvider().check_available()

        assert available is True
        assert "2.1.259" in detail
        assert "dev@example.com" in detail
        assert "max" in detail

    @pytest.mark.parametrize(
        ("version_out", "auth_out", "auth_rc", "expected_available", "expected_detail"),
        [
            pytest.param("2.1.259\n", '{"loggedIn": false}', 0, False, "claude auth login", id="logged-out"),
            # Claude Code 2.1.318 exits 1 when logged out but still prints the payload.
            pytest.param(
                "2.1.318\n",
                '{"loggedIn": false, "authMethod": "none", "apiProvider": "firstParty"}',
                1,
                False,
                "claude auth login",
                id="logged-out-nonzero-exit",
            ),
            # A failed probe never counts as a login, whatever it printed.
            pytest.param("2.1.318\n", '{"loggedIn": true}', 1, True, "auth state unknown", id="logged-in-nonzero-exit"),
            # Older CLI builds have no `auth` subcommand; do not block them.
            pytest.param("1.0.0\n", "", 1, True, "auth state unknown", id="missing-auth-subcommand"),
            pytest.param("1.0.0\n", "not json at all", 0, True, "auth state unknown", id="unparseable-output"),
            pytest.param("1.0.0\n", "[1, 2, 3]", 0, True, "auth state unknown", id="non-dict-payload"),
            # A dict without `loggedIn` (e.g. unrecognized future CLI output) must not be treated as
            # logged out: only an explicit `false` means unavailable.
            pytest.param("1.0.0\n", "{}", 0, True, "auth state unknown", id="missing-logged-in-key"),
            pytest.param("1.0.0\n", '{"loggedIn": "yes"}', 0, True, "auth state unknown", id="non-boolean-logged-in"),
            pytest.param("1.0.0\n", '{"loggedIn": true}', 0, True, "authenticated", id="logged-in-without-account"),
        ],
    )
    async def test_auth_status_decides_availability(
        self, version_out: str, auth_out: str, auth_rc: int, expected_available: bool, expected_detail: str
    ) -> None:
        from sova.llm.providers.claude_code import ClaudeCodeProvider

        with (
            patch("sova.llm.providers.claude_code.shutil.which", return_value="/usr/local/bin/claude"),
            patch(
                "sova.llm.providers.claude_code.run",
                new_callable=AsyncMock,
                side_effect=self._results(version_out, auth_out, auth_rc=auth_rc),
            ),
        ):
            available, detail = await ClaudeCodeProvider().check_available()

        assert available is expected_available
        assert expected_detail in detail

    async def test_version_probe_uses_auth_check_timeout(self) -> None:
        """The `claude --version` probe must not inherit run()'s 300s default:
        get_auth_status() holds its per-project lock for the whole call, so an
        unresponsive CLI would otherwise stall every widget poll for 5 minutes."""
        from sova.llm.providers.claude_code import _AUTH_CHECK_TIMEOUT, ClaudeCodeProvider

        auth = '{"loggedIn": true, "email": "dev@example.com", "subscriptionType": "max"}'
        mock_run = AsyncMock(side_effect=self._results("2.1.259\n", auth))
        with (
            patch("sova.llm.providers.claude_code.shutil.which", return_value="/usr/local/bin/claude"),
            patch("sova.llm.providers.claude_code.run", mock_run),
        ):
            await ClaudeCodeProvider().check_available()

        version_call = mock_run.await_args_list[0]
        assert version_call.kwargs["timeout"] == _AUTH_CHECK_TIMEOUT

    async def test_version_failure_skips_auth_check(self) -> None:
        from sova.llm.providers.claude_code import ClaudeCodeProvider
        from sova.utils.shell import ShellResult

        mock_run = AsyncMock(return_value=ShellResult(returncode=1, stdout="", stderr="boom"))
        with (
            patch("sova.llm.providers.claude_code.shutil.which", return_value="/usr/local/bin/claude"),
            patch("sova.llm.providers.claude_code.run", mock_run),
        ):
            available, _ = await ClaudeCodeProvider().check_available()

        assert available is False
        assert mock_run.await_count == 1

    async def test_cli_invocations_receive_scrubbed_env(self) -> None:
        """Both the version and auth probes must run with a sanitized environment."""
        from sova.llm.providers.claude_code import ClaudeCodeProvider

        auth = '{"loggedIn": true, "email": "d@e.com", "subscriptionType": "pro"}'
        mock_run = AsyncMock(side_effect=self._results("1.0.0\n", auth))
        with (
            patch.dict(os.environ, {"CLAUDE_CODE_USE_VERTEX": "1"}, clear=False),
            patch("sova.llm.providers.claude_code.shutil.which", return_value="/usr/local/bin/claude"),
            patch("sova.llm.providers.claude_code.run", mock_run),
        ):
            await ClaudeCodeProvider().check_available()

        assert mock_run.await_count == 2
        for call in mock_run.await_args_list:
            assert "CLAUDE_CODE_USE_VERTEX" not in call.kwargs["env"]

    async def test_cli_invocations_honor_configured_passthrough(self) -> None:
        """A deployment that opts CLAUDE_CODE_USE_VERTEX back in must see it on every probe.

        Regression guard: the provider's own scrub_agent_env() calls used to ignore
        agent.env_passthrough entirely, so a Vertex/Bedrock deployment that opted the
        variable back in for spawned agents (sova/ipc/runtime.py) still had it stripped
        here, breaking check_available() and invoke() for that same deployment.
        """
        from sova.llm.providers.claude_code import ClaudeCodeProvider

        auth = '{"loggedIn": true, "email": "d@e.com", "subscriptionType": "pro"}'
        mock_run = AsyncMock(side_effect=self._results("1.0.0\n", auth))
        with (
            patch.dict(os.environ, {"CLAUDE_CODE_USE_VERTEX": "1"}, clear=False),
            patch("sova.llm.providers.claude_code.shutil.which", return_value="/usr/local/bin/claude"),
            patch("sova.llm.providers.claude_code.run", mock_run),
            patch(
                "sova.llm.providers.claude_code.configured_passthrough",
                return_value=("CLAUDE_CODE_USE_VERTEX",),
            ),
        ):
            await ClaudeCodeProvider().check_available()

        assert mock_run.await_count == 2
        for call in mock_run.await_args_list:
            assert call.kwargs["env"]["CLAUDE_CODE_USE_VERTEX"] == "1"


class TestClaudeCodeGetAuthDetails:
    """get_auth_details() shares its probe with check_available() via _probe_auth()."""

    async def test_logged_in_returns_full_payload(self) -> None:
        from sova.llm.providers.claude_code import ClaudeCodeProvider
        from sova.utils.shell import ShellResult

        auth = (
            '{"loggedIn": true, "authMethod": "claude.ai", "apiProvider": "firstParty", '
            '"email": "dev@example.com", "orgId": "org_1", "orgName": "Example Org", '
            '"subscriptionType": "max"}'
        )
        with patch(
            "sova.llm.providers.claude_code.run",
            new_callable=AsyncMock,
            return_value=ShellResult(returncode=0, stdout=auth, stderr=""),
        ):
            details = await ClaudeCodeProvider().get_auth_details()

        assert details is not None
        assert details["email"] == "dev@example.com"
        assert details["orgName"] == "Example Org"
        assert details["subscriptionType"] == "max"

    @pytest.mark.parametrize(
        ("returncode", "stdout", "stderr"),
        [
            pytest.param(0, '{"loggedIn": false}', "", id="logged-out"),
            pytest.param(1, "", "no such subcommand", id="probe-failure"),
            pytest.param(0, "not json", "", id="unparseable-output"),
            pytest.param(0, "{}", "", id="missing-logged-in-key"),
        ],
    )
    async def test_unusable_probe_returns_none(self, returncode: int, stdout: str, stderr: str) -> None:
        from sova.llm.providers.claude_code import ClaudeCodeProvider
        from sova.utils.shell import ShellResult

        with patch(
            "sova.llm.providers.claude_code.run",
            new_callable=AsyncMock,
            return_value=ShellResult(returncode=returncode, stdout=stdout, stderr=stderr),
        ):
            details = await ClaudeCodeProvider().get_auth_details()

        assert details is None

    async def test_missing_cli_on_fresh_probe_returns_none(self) -> None:
        """A fresh get_auth_details() (no preceding check_available()) must not
        propagate the FileNotFoundError create_subprocess_exec raises when the
        `claude` executable is absent; it degrades to the documented None."""
        from sova.llm.providers.claude_code import ClaudeCodeProvider

        with patch(
            "sova.llm.providers.claude_code.run",
            new_callable=AsyncMock,
            side_effect=FileNotFoundError("claude"),
        ):
            details = await ClaudeCodeProvider().get_auth_details()

        assert details is None

    async def test_single_subprocess_call(self) -> None:
        """get_auth_details() makes exactly one CLI call, not a duplicate probe."""
        from sova.llm.providers.claude_code import ClaudeCodeProvider
        from sova.utils.shell import ShellResult

        mock_run = AsyncMock(
            return_value=ShellResult(returncode=0, stdout='{"loggedIn": true, "email": "d@e.com"}', stderr="")
        )
        with patch("sova.llm.providers.claude_code.run", mock_run):
            await ClaudeCodeProvider().get_auth_details()

        assert mock_run.await_count == 1

    async def test_reuses_probe_from_preceding_check_available(self) -> None:
        """setup_service.get_auth_status() calls check_available() then
        get_auth_details() on the same provider instance; the second call must
        not spawn a second `claude auth status --json` process for data
        already fetched by the first."""
        from sova.llm.providers.claude_code import ClaudeCodeProvider
        from sova.utils.shell import ShellResult

        auth = '{"loggedIn": true, "email": "dev@example.com", "subscriptionType": "max"}'
        mock_run = AsyncMock(
            side_effect=[
                ShellResult(returncode=0, stdout="2.1.259\n", stderr=""),
                ShellResult(returncode=0, stdout=auth, stderr=""),
            ]
        )
        with (
            patch("sova.llm.providers.claude_code.shutil.which", return_value="/usr/local/bin/claude"),
            patch("sova.llm.providers.claude_code.run", mock_run),
        ):
            provider = ClaudeCodeProvider()
            await provider.check_available()
            details = await provider.get_auth_details()

        assert mock_run.await_count == 2  # --version + one auth status, not two
        assert details is not None
        assert details["email"] == "dev@example.com"

    async def test_no_second_probe_after_check_available_finds_cli_unavailable(self) -> None:
        """When check_available() fails before ever reaching the auth probe
        (CLI missing or --version failing), get_auth_details() on the same
        instance must not spawn a second, guaranteed-to-fail
        `claude auth status --json` process for data that was never fetched."""
        from sova.llm.providers.claude_code import ClaudeCodeProvider
        from sova.utils.shell import ShellResult

        mock_run = AsyncMock(return_value=ShellResult(returncode=1, stdout="", stderr="boom"))
        with (
            patch("sova.llm.providers.claude_code.shutil.which", return_value="/usr/local/bin/claude"),
            patch("sova.llm.providers.claude_code.run", mock_run),
        ):
            provider = ClaudeCodeProvider()
            available, _ = await provider.check_available()
            details = await provider.get_auth_details()

        assert available is False
        assert details is None
        assert mock_run.await_count == 1  # only --version; no auth probe attempted at all

    async def test_stale_probe_not_served_after_later_check_available_failure(self) -> None:
        """A second check_available() call that fails must invalidate the
        cached probe from an earlier successful call on the same instance, so
        get_auth_details() never serves stale account data."""
        from sova.llm.providers.claude_code import ClaudeCodeProvider
        from sova.utils.shell import ShellResult

        ok_auth = '{"loggedIn": true, "email": "dev@example.com", "subscriptionType": "max"}'
        mock_run = AsyncMock(
            side_effect=[
                ShellResult(returncode=0, stdout="2.1.259\n", stderr=""),  # 1st check_available: --version
                ShellResult(returncode=0, stdout=ok_auth, stderr=""),  # 1st check_available: auth probe
                ShellResult(returncode=1, stdout="", stderr="boom"),  # 2nd check_available: --version fails
            ]
        )
        with (
            patch("sova.llm.providers.claude_code.shutil.which", return_value="/usr/local/bin/claude"),
            patch("sova.llm.providers.claude_code.run", mock_run),
        ):
            provider = ClaudeCodeProvider()
            await provider.check_available()
            available, _ = await provider.check_available()
            details = await provider.get_auth_details()

        assert available is False
        assert details is None
        assert mock_run.await_count == 3  # no extra auth probe spawned for the now-stale data


# ---------------------------------------------------------------------------
# ModelInfo / ModelFamily / model classification (sova/llm/models.py)
# ---------------------------------------------------------------------------


class TestClassifyModelFamily:
    @pytest.mark.parametrize(
        ("model_id", "expected"),
        [
            ("claude-opus-5", "anthropic"),
            ("claude-sonnet-4-6", "anthropic"),
            ("gemini-2.5-pro", "google"),
            ("gpt-oss-120b", "openai-oss"),
            ("gpt-4o", "openai"),
            ("o3-mini", "openai"),
            ("chatgpt-4o-latest", "openai"),
            ("ollama/llama3", "local"),
            ("vllm/mistral-7b", "local"),
            ("mystery-model-9000", "unknown"),
        ],
    )
    def test_classify(self, model_id: str, expected: str) -> None:
        from sova.llm.models import classify_model_family

        assert classify_model_family(model_id) == expected

    def test_case_insensitive(self) -> None:
        from sova.llm.models import ModelFamily, classify_model_family

        assert classify_model_family("CLAUDE-OPUS-5") == ModelFamily.ANTHROPIC

    def test_gpt_oss_not_classified_as_openai(self) -> None:
        """The Vertex openai publisher only ever serves gpt-oss; it must never
        collapse into the same family as a real GPT/o-series model."""
        from sova.llm.models import ModelFamily, classify_model_family

        assert classify_model_family("gpt-oss-20b") == ModelFamily.OPENAI_OSS
        assert classify_model_family("gpt-4o") == ModelFamily.OPENAI
        assert classify_model_family("gpt-oss-20b") != classify_model_family("gpt-4o")


class TestModelTierForId:
    def test_known_ids(self) -> None:
        from sova.llm.models import model_tier_for_id

        assert model_tier_for_id("claude-opus-5-6") == "smart"
        assert model_tier_for_id("claude-sonnet-5-6") == "fast"
        assert model_tier_for_id("claude-haiku-5-5") == "cheap"

    def test_unknown_id_returns_empty_string(self) -> None:
        from sova.llm.models import model_tier_for_id

        assert model_tier_for_id("gpt-4o") == ""
        assert model_tier_for_id("claude-fable-5") == ""

    @pytest.mark.parametrize("model_id", ["claude-opus-5", "claude-sonnet-5", "claude-haiku-4-5-20251001"])
    def test_superseded_ids_no_longer_hold_a_tier(self, model_id: str) -> None:
        """A tier belongs to exactly one current model: the previous generation reports none."""
        from sova.llm.models import model_tier_for_id

        assert model_tier_for_id(model_id) == ""


class TestCuratedModels:
    def test_all_entries_are_curated_anthropic(self) -> None:
        from sova.llm.models import CURATED_MODELS, ModelFamily

        assert len(CURATED_MODELS) > 0
        for model in CURATED_MODELS:
            assert model.family == ModelFamily.ANTHROPIC
            assert model.source == "curated"
            assert model.id

    def test_includes_the_generic_tiers(self) -> None:
        from sova.llm.models import CURATED_MODELS

        tiers = {m.tier for m in CURATED_MODELS}
        assert {"smart", "fast", "cheap"}.issubset(tiers)

    def test_lists_the_current_release_of_each_family(self) -> None:
        from sova.llm.models import CURATED_MODELS

        assert {m.id: m.display_name for m in CURATED_MODELS} == {
            "claude-opus-5-6": "Claude Opus 5.6",
            "claude-sonnet-5-6": "Claude Sonnet 5.6",
            "claude-haiku-5-5": "Claude Haiku 5.5",
            "claude-fable-5-1": "Claude Fable 5.1",
        }

    def test_each_generic_tier_is_held_by_its_alias_target(self) -> None:
        """CURATED_MODELS, the alias table and the tier map move together."""
        from sova.llm.models import CURATED_MODELS, resolve_model_alias

        tier_by_id = {m.id: m.tier for m in CURATED_MODELS}
        for tier in ("smart", "fast", "cheap"):
            assert tier_by_id[resolve_model_alias(tier)] == tier

    def test_every_curated_model_is_priced(self) -> None:
        from sova.llm.models import CURATED_MODELS, input_rate_per_mtok

        for model in CURATED_MODELS:
            assert input_rate_per_mtok(model.id) > Decimal("0"), model.id


# ---------------------------------------------------------------------------
# LLMProvider.list_available_models(): concrete ABC default
# ---------------------------------------------------------------------------


def _make_fake_provider():
    from sova.llm.provider import LLMProvider

    class FakeProvider(LLMProvider):
        async def invoke(self, prompt, **kwargs):
            return LLMResult(text="fake", model="fake")

        async def invoke_streaming(self, prompt, **kwargs):
            yield StreamEvent(type="result", text="fake")

        async def check_available(self):
            return True, "fake"

    return FakeProvider()


class TestLLMProviderDefaultListAvailableModels:
    async def test_default_returns_curated_list(self) -> None:
        from sova.llm.models import CURATED_MODELS

        models = await _make_fake_provider().list_available_models()
        assert models == list(CURATED_MODELS)

    async def test_default_ignores_allow_probe_false(self) -> None:
        from sova.llm.models import CURATED_MODELS

        models = await _make_fake_provider().list_available_models(allow_probe=False)
        assert models == list(CURATED_MODELS)

    def test_not_abstract(self) -> None:
        """Do NOT make list_available_models() abstract: existing and
        third-party LLMProvider subclasses that predate this method must keep
        working without implementing it."""
        from sova.llm.provider import LLMProvider

        assert "list_available_models" not in LLMProvider.__abstractmethods__


# ---------------------------------------------------------------------------
# _credential_safe_target(): bearer credential channel gate
# ---------------------------------------------------------------------------


class TestCredentialSafeTarget:
    @pytest.mark.parametrize(
        "url",
        [
            "https://api.example.com/v1/models",
            "http://localhost:8000/v1/models",
            "http://127.0.0.1:8000/v1/models",
            "http://[::1]:8000/v1/models",
        ],
    )
    def test_safe_targets(self, url: str) -> None:
        from sova.llm.litellm_provider import _credential_safe_target

        assert _credential_safe_target(url) is True

    @pytest.mark.parametrize(
        "url",
        [
            "http://models.example.com/v1/models",
            "http://192.168.1.5:8000/v1/models",
            "http://not a valid host/v1/models",
        ],
    )
    def test_unsafe_targets(self, url: str) -> None:
        from sova.llm.litellm_provider import _credential_safe_target

        assert _credential_safe_target(url) is False


# ---------------------------------------------------------------------------
# ModelAvailabilityCache enumeration/probe-outcome storage
# ---------------------------------------------------------------------------


class TestModelAvailabilityCacheEnumeration:
    def test_enumeration_round_trip(self) -> None:
        from sova.llm.client import ModelAvailabilityCache
        from sova.llm.models import CURATED_MODELS

        cache = ModelAvailabilityCache()
        assert cache.get_enumeration("id1") is None
        cache.set_enumeration("id1", list(CURATED_MODELS))
        assert cache.get_enumeration("id1") == list(CURATED_MODELS)

    def test_enumeration_expires_after_its_own_ttl(self) -> None:
        from sova.llm.client import ModelAvailabilityCache
        from sova.llm.models import CURATED_MODELS

        cache = ModelAvailabilityCache(enumeration_ttl_seconds=-1)
        cache.set_enumeration("id1", list(CURATED_MODELS))
        assert cache.get_enumeration("id1") is None

    def test_probe_outcome_round_trip(self) -> None:
        from sova.llm.client import ModelAvailabilityCache

        cache = ModelAvailabilityCache()
        assert cache.get_probe_outcome("id1", "model-a") is None
        cache.set_probe_outcome("id1", "model-a", True)
        assert cache.get_probe_outcome("id1", "model-a") is True
        cache.set_probe_outcome("id1", "model-b", False)
        assert cache.get_probe_outcome("id1", "model-b") is False

    def test_probe_outcome_expires_after_its_own_ttl(self) -> None:
        from sova.llm.client import ModelAvailabilityCache

        cache = ModelAvailabilityCache(enumeration_ttl_seconds=-1)
        cache.set_probe_outcome("id1", "model-a", True)
        assert cache.get_probe_outcome("id1", "model-a") is None

    def test_enumeration_ttl_is_independent_of_negative_cache_ttl(self) -> None:
        """A new _ENUMERATION_TTL_SECONDS, separate from the reactive negative
        cache's fast-expiry TTL: the two must never share a lifetime."""
        from sova.llm.client import ModelAvailabilityCache

        cache = ModelAvailabilityCache(ttl_seconds=-1, enumeration_ttl_seconds=10_000)
        cache.mark_unavailable("id1", "model-a")
        assert cache.is_unavailable("id1", "model-a") is False  # fast TTL already expired

        cache.set_probe_outcome("id1", "model-a", True)
        assert cache.get_probe_outcome("id1", "model-a") is True  # enumeration TTL still alive

    def test_failed_probe_outcome_uses_the_short_negative_ttl(self) -> None:
        """A whole-list probe wipeout makes cached_enumeration() serve curated
        without caching it, precisely so the next call retries. Pinning the
        negative probe answers for the long enumeration TTL would leave that
        retry with nothing to re-probe, so failures expire on the short TTL."""
        from sova.llm.client import ModelAvailabilityCache

        cache = ModelAvailabilityCache(ttl_seconds=-1, enumeration_ttl_seconds=10_000)
        cache.set_probe_outcome("id1", "works", True)
        cache.set_probe_outcome("id1", "broken", False)

        assert cache.get_probe_outcome("id1", "works") is True
        assert cache.get_probe_outcome("id1", "broken") is None  # re-probed on the next pass

    def test_enumeration_lock_is_stable_per_identity(self) -> None:
        from sova.llm.client import ModelAvailabilityCache

        cache = ModelAvailabilityCache()
        lock1 = cache.enumeration_lock("id1")
        lock2 = cache.enumeration_lock("id1")
        lock3 = cache.enumeration_lock("id2")
        assert lock1 is lock2
        assert lock1 is not lock3

    def test_reset_clears_enumeration_and_probe_state(self) -> None:
        from sova.llm.client import ModelAvailabilityCache
        from sova.llm.models import CURATED_MODELS

        cache = ModelAvailabilityCache()
        cache.set_enumeration("id1", list(CURATED_MODELS))
        cache.set_probe_outcome("id1", "model-a", True)
        cache.enumeration_lock("id1")

        cache.reset()

        assert cache.get_enumeration("id1") is None
        assert cache.get_probe_outcome("id1", "model-a") is None

    def test_clear_enumeration_drops_enumeration_but_not_probe_outcomes(self) -> None:
        """A forced refresh clears the enumeration pass but must not erase a
        per-model probe outcome: a model that worked is a stable positive
        fact independent of which pass discovered it."""
        from sova.llm.client import ModelAvailabilityCache
        from sova.llm.models import CURATED_MODELS

        cache = ModelAvailabilityCache()
        cache.set_enumeration("id1", list(CURATED_MODELS))
        cache.set_probe_outcome("id1", "model-a", True)

        cache.clear_enumeration()

        assert cache.get_enumeration("id1") is None
        assert cache.get_probe_outcome("id1", "model-a") is True

    def test_module_level_clear_enumeration_targets_the_shared_cache(self) -> None:
        from sova.llm.client import clear_enumeration, get_availability_cache, reset_availability_cache
        from sova.llm.models import CURATED_MODELS

        reset_availability_cache()
        get_availability_cache().set_enumeration("id1", list(CURATED_MODELS))
        get_availability_cache().set_probe_outcome("id1", "model-a", True)

        clear_enumeration()

        assert get_availability_cache().get_enumeration("id1") is None
        assert get_availability_cache().get_probe_outcome("id1", "model-a") is True
        reset_availability_cache()

    def test_get_enumeration_returns_a_copy(self) -> None:
        """The cached list is handed straight to callers, so an in-place edit by
        one caller must not corrupt every later read for the whole TTL."""
        from sova.llm.client import ModelAvailabilityCache
        from sova.llm.models import CURATED_MODELS

        cache = ModelAvailabilityCache()
        stored = list(CURATED_MODELS)
        cache.set_enumeration("id1", stored)

        stored.clear()  # the caller's own list must not reach into the cache
        handed_out = cache.get_enumeration("id1")
        assert handed_out == list(CURATED_MODELS)

        handed_out.clear()  # nor must a mutation of what was handed out
        assert cache.get_enumeration("id1") == list(CURATED_MODELS)


# ---------------------------------------------------------------------------
# VertexTokenProvider (sova/llm/gcp_auth.py)
# ---------------------------------------------------------------------------


class TestVertexTokenProvider:
    async def test_import_error_when_google_auth_missing(self) -> None:
        from sova.llm.gcp_auth import VertexTokenProvider

        with patch.dict("sys.modules", {"google.auth": None, "google.auth.transport.requests": None}):
            provider = VertexTokenProvider()
            with pytest.raises(ImportError, match="google-auth"):
                await provider.get_token()

    @staticmethod
    def _mocked_google_auth_modules(mock_google_auth: MagicMock) -> dict[str, MagicMock]:
        """Build a sys.modules patch dict where attribute traversal (not just
        the module cache) resolves correctly: ``import google.auth`` binds the
        local name ``google`` to whatever sys.modules['google'] is, so the
        ``.auth`` attribute on that object must be wired to the same mock
        sys.modules['google.auth'] holds, not left to the real (auth-less)
        namespace package or a second unrelated auto-generated MagicMock."""
        mock_google = MagicMock()
        mock_google.auth = mock_google_auth
        return {
            "google": mock_google,
            "google.auth": mock_google_auth,
            "google.auth.transport": mock_google_auth.transport,
            "google.auth.transport.requests": mock_google_auth.transport.requests,
        }

    async def test_fetches_and_reuses_credentials(self) -> None:
        from sova.llm.gcp_auth import VertexTokenProvider

        mock_creds = MagicMock()
        mock_creds.token = "tok-1"
        mock_creds.expired = False

        mock_google_auth = MagicMock()
        mock_google_auth.default.return_value = (mock_creds, "proj")

        with patch.dict("sys.modules", self._mocked_google_auth_modules(mock_google_auth)):
            provider = VertexTokenProvider()
            first = await provider.get_token()
            second = await provider.get_token()

        assert first == "tok-1"
        assert second == "tok-1"
        mock_google_auth.default.assert_called_once()  # credentials resolved once, then reused

    async def test_refreshes_expired_credentials(self) -> None:
        from sova.llm.gcp_auth import VertexTokenProvider

        mock_creds = MagicMock()
        mock_creds.token = ""
        mock_creds.expired = True

        def _refresh(request):
            mock_creds.token = "refreshed-tok"
            mock_creds.expired = False

        mock_creds.refresh.side_effect = _refresh

        mock_google_auth = MagicMock()
        mock_google_auth.default.return_value = (mock_creds, "proj")

        with patch.dict("sys.modules", self._mocked_google_auth_modules(mock_google_auth)):
            provider = VertexTokenProvider()
            token = await provider.get_token()

        assert token == "refreshed-tok"
        mock_creds.refresh.assert_called_once()


# ---------------------------------------------------------------------------
# ClaudeCodeProvider.list_available_models()
# ---------------------------------------------------------------------------


class TestClaudeCodeListAvailableModels:
    @pytest.fixture(autouse=True)
    def _reset_model_cache(self):
        from sova.llm.client import reset_availability_cache

        reset_availability_cache()
        yield
        reset_availability_cache()

    @staticmethod
    def _run_side_effect(available_ids: set[str] | None = None, logged_in: bool = True):
        """Build an async run() replacement keyed off argv, not call order.

        *available_ids*: None means every probed model succeeds; otherwise
        only ids in the set report success.
        """

        async def _run(*args, **kwargs):
            from sova.utils.shell import ShellResult

            if "auth" in args:
                if not logged_in:
                    return ShellResult(returncode=0, stdout='{"loggedIn": false}', stderr="")
                return ShellResult(
                    returncode=0,
                    stdout='{"loggedIn": true, "email": "dev@example.com", "subscriptionType": "max"}',
                    stderr="",
                )
            if "--model" in args:
                idx = args.index("--model")
                model_id = args[idx + 1]
                ok = available_ids is None or model_id in available_ids
                return ShellResult(returncode=0 if ok else 1, stdout="{}", stderr="boom" if not ok else "")
            return ShellResult(returncode=0, stdout="{}", stderr="")

        return _run

    async def test_allow_probe_false_returns_curated_without_running_anything(self) -> None:
        from sova.llm.models import CURATED_MODELS
        from sova.llm.providers.claude_code import ClaudeCodeProvider

        mock_run = AsyncMock(side_effect=self._run_side_effect())
        with patch("sova.llm.providers.claude_code.run", mock_run):
            models = await ClaudeCodeProvider().list_available_models(allow_probe=False)

        assert models == list(CURATED_MODELS)
        assert mock_run.await_count == 0

    async def test_not_authenticated_returns_curated_and_spends_no_probe_calls(self) -> None:
        from sova.llm.models import CURATED_MODELS
        from sova.llm.providers.claude_code import ClaudeCodeProvider

        mock_run = AsyncMock(side_effect=self._run_side_effect(logged_in=False))
        with patch("sova.llm.providers.claude_code.run", mock_run):
            models = await ClaudeCodeProvider().list_available_models()

        assert models == list(CURATED_MODELS)
        assert mock_run.await_count == 1  # only the auth probe; never spent on model probes

    async def test_authenticated_returns_only_working_models(self) -> None:
        from sova.llm.models import CURATED_MODELS
        from sova.llm.providers.claude_code import ClaudeCodeProvider

        mock_run = AsyncMock(side_effect=self._run_side_effect(available_ids={"claude-opus-5-6", "claude-sonnet-5-6"}))
        with patch("sova.llm.providers.claude_code.run", mock_run):
            models = await ClaudeCodeProvider().list_available_models()

        assert {m.id for m in models} == {"claude-opus-5-6", "claude-sonnet-5-6"}
        assert all(m.source == "probed" for m in models)
        assert mock_run.await_count == 1 + len(CURATED_MODELS)

    async def test_probe_results_are_cached_across_calls(self) -> None:
        """get_auth_details() re-probes auth on every call (it is a cheap local
        read, not a billed network probe), but the identity it resolves to is
        unchanged, so the per-model probe pass itself must not repeat."""
        from sova.llm.models import CURATED_MODELS
        from sova.llm.providers.claude_code import ClaudeCodeProvider

        mock_run = AsyncMock(side_effect=self._run_side_effect())
        with patch("sova.llm.providers.claude_code.run", mock_run):
            provider = ClaudeCodeProvider()
            first = await provider.list_available_models()
            calls_after_first = mock_run.await_count
            second = await provider.list_available_models()

        assert first == second
        assert calls_after_first == 1 + len(CURATED_MODELS)
        assert mock_run.await_count == calls_after_first + 1  # +1 auth re-probe; no new model probes

    async def test_concurrent_calls_single_flight(self) -> None:
        """Two concurrent callers on the same identity trigger one model-probe
        pass: each call independently re-probes auth to resolve its identity
        (cheap, local, not single-flighted), but once both resolve to the same
        identity, the per-model probing itself happens exactly once."""
        from sova.llm.models import CURATED_MODELS
        from sova.llm.providers.claude_code import ClaudeCodeProvider

        call_count = 0
        model_probe_count = 0
        inner = self._run_side_effect()

        async def _counting_run(*args, **kwargs):
            nonlocal call_count, model_probe_count
            call_count += 1
            if "--model" in args:
                model_probe_count += 1
            await asyncio.sleep(0.01)
            return await inner(*args, **kwargs)

        with patch("sova.llm.providers.claude_code.run", _counting_run):
            provider = ClaudeCodeProvider()
            first, second = await asyncio.gather(
                provider.list_available_models(),
                provider.list_available_models(),
            )

        assert first == second
        assert model_probe_count == len(CURATED_MODELS)  # single-flighted, not doubled
        assert call_count == 2 + len(CURATED_MODELS)  # 2 independent auth probes + 1 model-probe pass

    async def test_probe_subprocess_oserror_marks_only_that_model_unavailable(self) -> None:
        from sova.llm.models import CURATED_MODELS
        from sova.llm.providers.claude_code import ClaudeCodeProvider
        from sova.utils.shell import ShellResult

        async def _flaky_run(*args, **kwargs):
            if "auth" in args:
                return ShellResult(
                    returncode=0,
                    stdout='{"loggedIn": true, "email": "dev@example.com"}',
                    stderr="",
                )
            if "--model" in args:
                idx = args.index("--model")
                if args[idx + 1] == "claude-opus-5-6":
                    raise OSError("claude binary vanished")
                return ShellResult(returncode=0, stdout="{}", stderr="")
            return ShellResult(returncode=0, stdout="{}", stderr="")

        with patch("sova.llm.providers.claude_code.run", _flaky_run):
            models = await ClaudeCodeProvider().list_available_models()

        assert "claude-opus-5-6" not in {m.id for m in models}
        assert len(models) == len(CURATED_MODELS) - 1

    async def test_probe_configuration_error_is_not_cached_as_unavailable(self) -> None:
        """An unusable isolated directory says nothing about the model, so the
        next enumeration probes again instead of serving a cached negative. The
        directory is resolved once per pass, so one fault logs one warning."""
        from sova.llm.client import get_availability_cache
        from sova.llm.errors import ConfigurationError
        from sova.llm.models import CURATED_MODELS
        from sova.llm.providers.claude_code import ClaudeCodeProvider

        run = AsyncMock(side_effect=self._run_side_effect())
        broken_cwd = patch(
            "sova.llm.providers.claude_code._isolated_cwd",
            side_effect=ConfigurationError("Cannot create the isolated Claude CLI working directory"),
        )

        with patch("sova.llm.providers.claude_code.run", run):
            with broken_cwd as resolve, patch("sova.llm.providers.claude_code.log") as log:
                fallback = await ClaudeCodeProvider().list_available_models()

            assert resolve.call_count == 1
            assert [c.args[0] for c in log.warning.call_args_list] == ["llm.model_probe.not_run"]
            assert fallback == list(CURATED_MODELS)
            identity = "claude-code:dev@example.com"
            cache = get_availability_cache()
            assert all(cache.get_probe_outcome(identity, m.id) is None for m in CURATED_MODELS)
            assert not [c for c in run.call_args_list if "--model" in c.args]

            recovered = await ClaudeCodeProvider().list_available_models()

        assert {m.source for m in recovered} == {"probed"}
        assert len([c for c in run.call_args_list if "--model" in c.args]) == len(CURATED_MODELS)

    async def test_different_accounts_get_independent_probed_sets(self) -> None:
        """Identity is scoped by account email, so two ClaudeCodeProvider
        instances logged in as different accounts never share a probed set."""
        from sova.llm.providers.claude_code import ClaudeCodeProvider
        from sova.utils.shell import ShellResult

        async def _run_for(email: str, working_id: str):
            async def _run(*args, **kwargs):
                if "auth" in args:
                    return ShellResult(
                        returncode=0,
                        stdout=f'{{"loggedIn": true, "email": "{email}"}}',
                        stderr="",
                    )
                idx = args.index("--model")
                ok = args[idx + 1] == working_id
                # A real unavailable-model failure carries stderr (or an
                # is_error payload); a nonzero exit with clean JSON and empty
                # stderr is what invoke() itself treats as a success, so
                # simulating failure that way would not be a failure at all.
                return ShellResult(returncode=0 if ok else 1, stdout="{}", stderr="" if ok else "model not found")

            return _run

        with patch("sova.llm.providers.claude_code.run", await _run_for("a@example.com", "claude-opus-5-6")):
            models_a = await ClaudeCodeProvider().list_available_models()

        with patch("sova.llm.providers.claude_code.run", await _run_for("b@example.com", "claude-sonnet-5-6")):
            models_b = await ClaudeCodeProvider().list_available_models()

        assert {m.id for m in models_a} == {"claude-opus-5-6"}
        assert {m.id for m in models_b} == {"claude-sonnet-5-6"}

    async def test_every_probe_failing_returns_curated_and_is_not_cached(self) -> None:
        """A whole-list wipeout is a CLI/account outage, not "this account can
        reach no models", so curated is served and never cached as empty."""
        from sova.llm.client import get_availability_cache
        from sova.llm.models import CURATED_MODELS
        from sova.llm.providers.claude_code import ClaudeCodeProvider, _claude_code_enumeration_identity

        mock_run = AsyncMock(side_effect=self._run_side_effect(available_ids=set()))
        with patch("sova.llm.providers.claude_code.run", mock_run):
            models = await ClaudeCodeProvider().list_available_models()

        identity = _claude_code_enumeration_identity({"email": "dev@example.com"})
        assert models == list(CURATED_MODELS)
        assert get_availability_cache().get_enumeration(identity) is None

    async def test_probe_accepts_nonzero_exit_with_clean_json(self) -> None:
        """invoke() treats a nonzero exit that still produced a clean JSON
        result as success (fallback warnings do this), so a probe that rejected
        it would drop a model invoke() would have used."""
        from sova.llm.models import CURATED_MODELS
        from sova.llm.providers.claude_code import ClaudeCodeProvider
        from sova.utils.shell import ShellResult

        async def _run(*args, **kwargs):
            if "auth" in args:
                return ShellResult(returncode=0, stdout='{"loggedIn": true, "email": "dev@example.com"}', stderr="")
            return ShellResult(returncode=1, stdout='{"result": "hi", "total_cost_usd": 0}', stderr="")

        with patch("sova.llm.providers.claude_code.run", _run):
            models = await ClaudeCodeProvider().list_available_models()

        assert {m.id for m in models} == {m.id for m in CURATED_MODELS}

    async def test_probe_rejects_nonzero_exit_reporting_is_error(self) -> None:
        from sova.llm.models import CURATED_MODELS
        from sova.llm.providers.claude_code import ClaudeCodeProvider
        from sova.utils.shell import ShellResult

        async def _run(*args, **kwargs):
            if "auth" in args:
                return ShellResult(returncode=0, stdout='{"loggedIn": true, "email": "dev@example.com"}', stderr="")
            return ShellResult(returncode=1, stdout='{"is_error": true}', stderr="")

        with patch("sova.llm.providers.claude_code.run", _run):
            models = await ClaudeCodeProvider().list_available_models()

        assert models == list(CURATED_MODELS)  # no model confirmed, so the fallback is served

    async def test_account_switch_after_check_available_uses_fresh_identity(self) -> None:
        """list_available_models() must not serve get_auth_details()'s cached
        _last_auth_probe: that cache reflects whatever account check_available()
        last saw on this instance, and can go stale the moment the CLI account
        is switched afterward. Enumeration has to key its cache (and store any
        probe results) under the account that is active right now, not a
        possibly-stale prior identity, or it can return (or populate) the
        previous account's catalog under the current one's name."""
        from sova.llm.providers.claude_code import ClaudeCodeProvider, _claude_code_enumeration_identity
        from sova.utils.shell import ShellResult

        current_email = "a@example.com"

        async def _run(*args, **kwargs):
            if "--version" in args:
                return ShellResult(returncode=0, stdout="2.1.259\n", stderr="")
            if "auth" in args:
                return ShellResult(returncode=0, stdout=f'{{"loggedIn": true, "email": "{current_email}"}}', stderr="")
            if "--model" in args:
                idx = args.index("--model")
                model_id = args[idx + 1]
                ok = model_id == "claude-opus-5-6"
                return ShellResult(returncode=0 if ok else 1, stdout="{}", stderr="" if ok else "boom")
            return ShellResult(returncode=0, stdout="{}", stderr="")

        with (
            patch("sova.llm.providers.claude_code.shutil.which", return_value="/usr/local/bin/claude"),
            patch("sova.llm.providers.claude_code.run", _run),
        ):
            provider = ClaudeCodeProvider()
            await provider.check_available()  # caches _last_auth_probe for a@example.com

            current_email = "b@example.com"  # the CLI account changes underneath the same instance
            models = await provider.list_available_models()

        identity_a = _claude_code_enumeration_identity({"email": "a@example.com"})
        identity_b = _claude_code_enumeration_identity({"email": "b@example.com"})
        assert {m.id for m in models} == {"claude-opus-5-6"}

        from sova.llm.client import get_availability_cache

        assert get_availability_cache().get_enumeration(identity_b) is not None
        assert get_availability_cache().get_enumeration(identity_a) is None

    async def test_probe_model_launch_isolates_workspace_configuration(self) -> None:
        """_probe_model() must run in a launch configuration that cannot load
        project hooks, MCP servers, or CLAUDE.md, and cannot execute tools:
        bypassPermissions mode would otherwise let a contributor-controlled
        repository run arbitrary commands merely by being probed for model
        availability. It also runs in the same neutral directory as an isolated
        invoke(), so it never starts inside a worktree (#1549)."""
        from sova.llm.providers.claude_code import ClaudeCodeProvider
        from sova.utils.shell import ShellResult

        captured: list[tuple[tuple, dict]] = []

        async def _run(*args, **kwargs):
            captured.append((args, kwargs))
            if "auth" in args:
                return ShellResult(returncode=0, stdout='{"loggedIn": true, "email": "dev@example.com"}', stderr="")
            return ShellResult(returncode=0, stdout="{}", stderr="")

        with patch("sova.llm.providers.claude_code.run", _run):
            await ClaudeCodeProvider().list_available_models()

        model_probe_calls = [(args, kwargs) for args, kwargs in captured if "--model" in args]
        assert model_probe_calls, "expected at least one per-model probe call"
        for args, kwargs in model_probe_calls:
            assert "--safe-mode" in args
            tools_idx = args.index("--tools")
            assert args[tools_idx + 1] == ""
            assert "--system-prompt" in args
            assert kwargs["cwd"] == Path.home() / ".cache" / "sova" / "isolated-cwd"
