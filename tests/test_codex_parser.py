"""Tests for sova.ipc.codex: Codex CLI stream event parser."""

from __future__ import annotations

import json
import sys
import types
from collections.abc import Iterator
from decimal import Decimal
from unittest.mock import patch

import pytest
from structlog.testing import capture_logs

import sova.ipc.codex as codex_module
from sova.ipc.claude_stream import KIND_PROGRESS
from sova.ipc.codex import (
    _MAX_COMMAND_CHARS,
    _MAX_CONTENT_CHARS,
    _MAX_OUTPUT_HEAD_CHARS,
    CodexStreamParser,
    _redact_and_truncate,
)
from sova.llm.models import CostSource


def _line(**kwargs: object) -> str:
    return json.dumps(kwargs)


@pytest.fixture
def parser() -> CodexStreamParser:
    """A fresh parser per test: the parser is stateful and single-stream."""
    return CodexStreamParser()


class TestBlankAndMalformedLines:
    def test_empty_line_returns_none(self, parser: CodexStreamParser) -> None:
        assert parser.parse_line("") is None

    def test_json_list_falls_through_to_malformed_path(self, parser: CodexStreamParser) -> None:
        event = parser.parse_line(json.dumps([1, 2, 3]))
        assert event is not None
        assert event.type == "content"


class TestThreadStarted:
    def test_thread_started_after_terminal_resets_latch(self, parser: CodexStreamParser) -> None:
        parser.parse_line(_line(type="turn.completed", usage={}))
        parser.parse_line(_line(type="thread.started", thread_id="thread-2"))
        event = parser.parse_line(_line(type="turn.completed", usage={"input_tokens": 5}))
        assert event is not None
        assert event.result is not None
        assert event.result.session_id == "thread-2"
        assert event.result.input_tokens == 5


class TestItemLifecycle:
    def test_reasoning_item_completed_produces_no_output(self, parser: CodexStreamParser) -> None:
        event = parser.parse_line(_line(type="item.completed", item={"item_type": "reasoning", "text": "thinking..."}))
        assert event is None

    def test_agent_message_accepts_type_key_when_item_type_missing(self, parser: CodexStreamParser) -> None:
        event = parser.parse_line(_line(type="item.completed", item={"type": "agent_message", "text": "Hi"}))
        assert event is not None
        assert event.text == "Hi"

    def test_command_execution_started_shows_command(self, parser: CodexStreamParser) -> None:
        event = parser.parse_line(
            _line(type="item.started", item={"item_type": "command_execution", "command": "pytest -q"})
        )
        assert event is not None
        assert event.type == "content"
        assert "pytest -q" in event.text

    def test_non_command_execution_started_is_silent(self, parser: CodexStreamParser) -> None:
        event = parser.parse_line(_line(type="item.started", item={"item_type": "agent_message", "text": "hi"}))
        assert event is None

    def test_command_execution_completed_shows_exit_code_and_output(self, parser: CodexStreamParser) -> None:
        event = parser.parse_line(
            _line(
                type="item.completed",
                item={
                    "item_type": "command_execution",
                    "command": "pytest -q",
                    "exit_code": 0,
                    "aggregated_output": "5 passed",
                },
            )
        )
        assert event is not None
        assert "pytest -q" in event.text
        assert "exit 0" in event.text
        assert "5 passed" in event.text

    def test_file_change_lists_bounded_paths_with_count(self, parser: CodexStreamParser) -> None:
        changes = [{"path": f"file_{i}.py"} for i in range(15)]
        event = parser.parse_line(_line(type="item.completed", item={"item_type": "file_change", "changes": changes}))
        assert event is not None
        assert "15 file(s) changed" in event.text
        assert "+5 more" in event.text
        assert "file_0.py" in event.text
        assert "file_14.py" not in event.text

    def test_file_change_with_no_paths_returns_none(self, parser: CodexStreamParser) -> None:
        event = parser.parse_line(_line(type="item.completed", item={"item_type": "file_change", "changes": []}))
        assert event is None

    def test_item_updated_always_returns_none(self, parser: CodexStreamParser) -> None:
        event = parser.parse_line(_line(type="item.updated", item={"item_type": "agent_message", "text": "partial..."}))
        assert event is None

    def test_unknown_item_type_returns_none(self, parser: CodexStreamParser) -> None:
        event = parser.parse_line(_line(type="item.completed", item={"item_type": "mcp_tool_call"}))
        assert event is None

    def test_missing_item_payload_returns_none(self, parser: CodexStreamParser) -> None:
        event = parser.parse_line(_line(type="item.completed"))
        assert event is None

    def test_agent_message_with_no_text_returns_none(self, parser: CodexStreamParser) -> None:
        event = parser.parse_line(_line(type="item.completed", item={"item_type": "agent_message"}))
        assert event is None

    def test_command_execution_started_with_null_command_returns_none(self, parser: CodexStreamParser) -> None:
        event = parser.parse_line(_line(type="item.started", item={"item_type": "command_execution", "command": None}))
        assert event is None


class TestUnknownEvents:
    def test_unknown_top_level_event_returns_none(self, parser: CodexStreamParser) -> None:
        event = parser.parse_line(_line(type="some_future_event", payload={"x": 1}))
        assert event is None


class TestTurnCompleted:
    def test_cost_source_is_carried_from_constructor(self) -> None:
        """The runtime resolves subscription-vs-metered at spawn time and passes it in;
        the parser itself never infers it from the stream (issue #1128)."""
        subscription_parser = CodexStreamParser(cost_source=CostSource.SUBSCRIPTION)
        event = subscription_parser.parse_line(_line(type="turn.completed", usage={}))
        assert event is not None
        assert event.result is not None
        assert event.result.cost_source == CostSource.SUBSCRIPTION

    def test_model_falls_back_to_configured_model_when_stream_reports_none(self) -> None:
        """Today's Codex JSONL may carry no model field; the model SOVA passed to
        `codex exec --model` is then the only thing that knows what ran (issue #1128)."""
        configured = CodexStreamParser(model="gpt-5-codex")
        event = configured.parse_line(_line(type="turn.completed", usage={}))
        assert event is not None
        assert event.result is not None
        assert event.result.model == "gpt-5-codex"

    def test_missing_usage_defaults_all_fields_to_zero(self, parser: CodexStreamParser) -> None:
        event = parser.parse_line(_line(type="turn.completed"))
        assert event is not None
        result = event.result
        assert result is not None
        assert result.input_tokens == 0
        assert result.output_tokens == 0
        assert result.cache_read_tokens == 0
        # None, not 0: no usage at all means the reasoning breakdown was never
        # reported, which must stay distinguishable from a turn that reported
        # a genuine zero (issue #1128 review, round 4).
        assert result.reasoning_output_tokens is None

    def test_unusable_nested_details_coerce_to_zero(self, parser: CodexStreamParser) -> None:
        event = parser.parse_line(_line(type="turn.completed", usage={"output_tokens_details": "bogus"}))
        assert event is not None
        assert event.result is not None
        assert event.result.reasoning_output_tokens == 0

    def test_full_text_kept_when_the_preview_redacts_away_to_nothing(self, parser: CodexStreamParser) -> None:
        """An unbroken secret-led blob has no preview, yet its full text still replaces the earlier message's."""
        blob = "api_key=" + "B" * (_MAX_CONTENT_CHARS * 2)
        message = f"{blob} END"
        parser.parse_line(_line(type="item.completed", item={"item_type": "agent_message", "text": "Earlier"}))
        preview = parser.parse_line(_line(type="item.completed", item={"item_type": "agent_message", "text": message}))
        event = parser.parse_line(_line(type="turn.completed", usage={}))

        assert preview is not None
        assert preview.text == ""
        assert preview.message is not None
        assert preview.message.text.endswith("END")
        assert event is not None
        assert event.result is not None
        assert event.result.text == ""
        assert event.result.truncated is True
        assert event.result.full_text is not None
        assert "BBBB" not in event.result.full_text
        assert "REDACTED" in event.result.full_text
        assert event.result.full_text.endswith("END")

    def test_second_turn_completed_is_suppressed(self, parser: CodexStreamParser) -> None:
        first = parser.parse_line(_line(type="turn.completed", usage={}))
        second = parser.parse_line(_line(type="turn.completed", usage={}))
        assert first is not None
        assert second is None


_PILOT_USAGE = {"input_tokens": 192_750, "cached_input_tokens": 142_822, "output_tokens": 887}


@pytest.fixture
def priced_table() -> Iterator[types.ModuleType]:
    """A stand-in LiteLLM price table with the pilot model's rates, and a fresh "already logged" set."""
    module = types.ModuleType("litellm")
    module.model_cost = {  # type: ignore[attr-defined]
        "gpt-6.1-sol": {
            "input_cost_per_token": 2e-06,
            "cache_read_input_token_cost": 1e-07,
            "output_cost_per_token": 1e-05,
        }
    }
    with (
        patch.dict(sys.modules, {"litellm": module}),
        patch.object(codex_module, "_UNPRICED_MODELS_LOGGED", set()),
    ):
        yield module


@pytest.mark.usefixtures("priced_table")
class TestMeteredPricing:
    """A metered spawn (ESTIMATED) prices each terminal result from its own usage and model (issue #1394)."""

    def test_each_turn_is_priced_on_its_own_usage_and_model(self) -> None:
        metered = CodexStreamParser(cost_source=CostSource.ESTIMATED)
        metered.parse_line(_line(type="thread.started", thread_id="t-1", model="gpt-6.1-sol"))
        first = metered.parse_line(_line(type="turn.completed", usage={"input_tokens": 1_000_000}))
        metered.parse_line(_line(type="turn.started"))
        second = metered.parse_line(_line(type="turn.completed", model="gpt-unpriced", usage={"output_tokens": 10}))
        assert first is not None
        assert first.result is not None
        assert second is not None
        assert second.result is not None
        assert (first.result.cost_usd, first.result.cost_source) == (Decimal("2.000000"), CostSource.ESTIMATED)
        assert (second.result.cost_usd, second.result.cost_source) == (Decimal("0"), CostSource.UNKNOWN)

    def test_unpriced_model_is_unknown_and_logged_once(self) -> None:
        with capture_logs() as logs:
            for _ in range(2):
                metered = CodexStreamParser(cost_source=CostSource.ESTIMATED, model="gpt-unpriced")
                event = metered.parse_line(_line(type="turn.completed", usage=_PILOT_USAGE))
                assert event is not None
                assert event.result is not None
                assert (event.result.cost_usd, event.result.cost_source) == (Decimal("0"), CostSource.UNKNOWN)
        gaps = [entry for entry in logs if entry["event"] == "codex.cost_unpriced_model"]
        assert [entry["model"] for entry in gaps] == ["gpt-unpriced"]

    @pytest.mark.parametrize("event_type", ["turn.failed", "error"])
    @pytest.mark.parametrize("usage", [None, {}, "lots", {"input_tokens": "12", "output_tokens": -1}])
    def test_a_failure_without_usage_is_a_zero_estimate(self, event_type: str, usage: object) -> None:
        """The spec's edge case: a failure event usually carries no usage, and must not mark the step unknown."""
        metered = CodexStreamParser(cost_source=CostSource.ESTIMATED, model="gpt-6.1-sol")
        fields = {} if usage is None else {"usage": usage}
        event = metered.parse_line(_line(type=event_type, error={"message": "boom"}, **fields))
        assert event is not None
        assert event.result is not None
        assert event.result.cost_usd == Decimal("0")
        assert event.result.cost_source == CostSource.ESTIMATED

    def test_unpriced_model_gap_is_logged_even_without_usage(self) -> None:
        """Pricing runs before the usage check, so a usage-less turn still surfaces the model's missing entry."""
        metered = CodexStreamParser(cost_source=CostSource.ESTIMATED, model="gpt-unpriced")
        with capture_logs() as logs:
            event = metered.parse_line(_line(type="turn.failed", error={"message": "boom"}))
        assert event is not None
        assert event.result is not None
        assert (event.result.cost_usd, event.result.cost_source) == (Decimal("0"), CostSource.UNKNOWN)
        assert [entry["model"] for entry in logs if entry["event"] == "codex.cost_unpriced_model"] == ["gpt-unpriced"]

    def test_reported_zero_usage_is_a_zero_estimate(self) -> None:
        metered = CodexStreamParser(cost_source=CostSource.ESTIMATED, model="gpt-6.1-sol")
        event = metered.parse_line(_line(type="turn.completed", usage={"input_tokens": 0, "output_tokens": 0}))
        assert event is not None
        assert event.result is not None
        assert event.result.cost_usd == Decimal("0")
        assert event.result.cost_source == CostSource.ESTIMATED


class TestTerminalFailure:
    def test_bare_scalar_error_payload_is_rendered(self, parser: CodexStreamParser) -> None:
        """A string under "error" carries the cause; it must not fall through to the last message."""
        parser.parse_line(_line(type="item.completed", item={"item_type": "agent_message", "text": "partial work"}))
        event = parser.parse_line(_line(type="turn.failed", error="sandbox denied write"))
        assert event is not None
        assert event.result is not None
        assert event.result.text == "sandbox denied write"

    def test_second_terminal_event_after_failure_is_suppressed(self, parser: CodexStreamParser) -> None:
        first = parser.parse_line(_line(type="turn.failed", error={"message": "boom"}))
        second = parser.parse_line(_line(type="turn.completed", usage={}))
        assert first is not None
        assert second is None

    def test_error_event_after_failure_is_suppressed(self, parser: CodexStreamParser) -> None:
        parser.parse_line(_line(type="turn.failed", error={"message": "boom"}))
        event = parser.parse_line(_line(type="error", message="another error"))
        assert event is None

    def test_failure_reports_usage_the_error_event_carried(self, parser: CodexStreamParser) -> None:
        """A turn that failed part-way still spent the tokens it had already consumed;
        reporting zero for all of them is the blind spot issue #1128 closes. Also
        pins that a regression dropping the thread id or error stop_reason while
        keeping the token counts would still be caught here."""
        parser.parse_line(_line(type="thread.started", thread_id="thread-failed-1"))
        event = parser.parse_line(
            _line(
                type="turn.failed",
                error={"message": "boom"},
                usage={
                    "input_tokens": 120,
                    "output_tokens": 30,
                    "cached_input_tokens": 90,
                    "reasoning_output_tokens": 12,
                },
            )
        )
        assert event is not None
        assert event.result is not None
        assert event.result.input_tokens == 120
        assert event.result.output_tokens == 30
        assert event.result.cache_read_tokens == 90
        assert event.result.reasoning_output_tokens == 12
        assert event.result.stop_reason == "error"
        assert event.result.session_id == "thread-failed-1"

    def test_failure_without_usage_still_reports_zero_tokens(self, parser: CodexStreamParser) -> None:
        """An error event carrying no usage at all must stay at 0, not raise."""
        event = parser.parse_line(_line(type="error", message="boom"))
        assert event is not None
        assert event.result is not None
        assert event.result.input_tokens == 0
        assert event.result.output_tokens == 0
        assert event.result.cache_read_tokens == 0
        # None, not 0: no usage at all means the reasoning breakdown was never
        # reported (issue #1128 review, round 4).
        assert event.result.reasoning_output_tokens is None


class TestReconnectDiagnostic:
    """Codex reports its own model-stream retries as ``error`` events; only the turn's outcome ends it."""

    @pytest.mark.parametrize("message", ["Reconnecting... 2/5", "Reconnecting\u2026 3/5"])
    def test_a_reconnect_alone_ends_nothing(self, parser: CodexStreamParser, message: str) -> None:
        event = parser.parse_line(_line(type="error", message=message))

        assert event is not None
        assert (event.type, event.result, event.text) == ("content", None, message)
        # A progress line, never answer text: a conversation reads a line-less content event as the answer.
        assert (event.lines, event.kinds) == ([message], [KIND_PROGRESS])


class TestScanWindowBoundary:
    """The scan window is itself a truncation, so it must not slice a secret loose.

    Redaction shrinks a secret-dense window (a 48-char ``api_key=`` pair becomes
    an 18-char marker), which can pull a boundary-sliced fragment back inside
    ``max_chars``. A GitHub PAT is the sharpest case: the pattern needs 36+ word
    characters, so a sliced prefix silently stops matching.
    """

    @pytest.mark.parametrize("max_chars", [_MAX_CONTENT_CHARS, _MAX_OUTPUT_HEAD_CHARS, _MAX_COMMAND_CHARS])
    def test_secret_dense_cut_input_still_renders(self, max_chars: int) -> None:
        """Redaction shrinks text, so a fixed tail drop could consume the whole result."""
        text = 'curl -H "Authorization: Bearer eyJ' + "A" * (max_chars * 3) + '" https://example.test/v1'
        out = _redact_and_truncate(text, max_chars)
        assert "AAAA" not in out
        assert out.startswith("curl -H")

    def test_agent_message_straddling_the_window_never_leaks(self, parser: CodexStreamParser) -> None:
        dense = ("api_key=" + "a" * 40 + " ") * 200
        text = dense[: _MAX_CONTENT_CHARS + 236] + "ghp_" + "B" * 36 + "z" * 500
        event = parser.parse_line(_line(type="item.completed", item={"item_type": "agent_message", "text": text}))
        assert event is not None
        assert "ghp_BBBB" not in event.text

    def test_unbroken_token_spanning_the_window_falls_back_to_margin_drop(self) -> None:
        """No whitespace anywhere means no safe cut point, so the margin region is dropped."""
        out = _redact_and_truncate("A" * 10_000, _MAX_COMMAND_CHARS)
        assert out == "A" * _MAX_COMMAND_CHARS


class TestBoundaryMarginResidual:
    """Pins what the margin drop (strategy 2) does and does not bound.

    ``_BOUNDARY_MARGIN_CHARS`` bounds a sliced secret only when the pattern's
    value ends its match at a fixed minimum width. A pattern needing trailing
    context after an unbounded value leaves a fragment as long as that value,
    so the front of the match can survive. These tests assert the accepted
    residual explicitly, so neither a widened margin nor a new pattern can
    change it without a deliberate edit here.
    """

    def test_connection_string_inside_the_window_is_redacted_whole(self) -> None:
        """The residual is a boundary artifact only: an uncut match still redacts."""
        out = _redact_and_truncate("psql postgresql://user:" + "S" * 400 + "@db.internal/app")
        assert "S" * 10 not in out
        assert "[REDACTED]@" in out
