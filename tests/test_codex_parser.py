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
    _BOUNDARY_MARGIN_CHARS,
    _MAX_COMMAND_CHARS,
    _MAX_CONTENT_CHARS,
    _MAX_OUTPUT_HEAD_CHARS,
    CodexStreamParser,
    _redact_and_truncate,
)
from sova.llm.models import CostSource, LLMResult, accumulate_llm_result


def _line(**kwargs: object) -> str:
    return json.dumps(kwargs)


@pytest.fixture
def parser() -> CodexStreamParser:
    """A fresh parser per test: the parser is stateful and single-stream."""
    return CodexStreamParser()


class TestBlankAndMalformedLines:
    def test_empty_line_returns_none(self, parser: CodexStreamParser) -> None:
        assert parser.parse_line("") is None

    def test_whitespace_only_line_returns_none(self, parser: CodexStreamParser) -> None:
        assert parser.parse_line("   \n") is None

    def test_non_json_line_becomes_content(self, parser: CodexStreamParser) -> None:
        event = parser.parse_line("plain stray output")
        assert event is not None
        assert event.type == "content"
        assert event.text == "plain stray output"

    def test_json_list_falls_through_to_malformed_path(self, parser: CodexStreamParser) -> None:
        event = parser.parse_line(json.dumps([1, 2, 3]))
        assert event is not None
        assert event.type == "content"

    def test_json_string_falls_through_to_malformed_path(self, parser: CodexStreamParser) -> None:
        event = parser.parse_line(json.dumps("just a string"))
        assert event is not None
        assert event.type == "content"

    def test_json_number_falls_through_to_malformed_path(self, parser: CodexStreamParser) -> None:
        event = parser.parse_line(json.dumps(42))
        assert event is not None
        assert event.type == "content"


class TestThreadStarted:
    def test_thread_started_is_silent(self, parser: CodexStreamParser) -> None:
        event = parser.parse_line(_line(type="thread.started", thread_id="thread-1"))
        assert event is None

    def test_thread_id_carried_to_turn_completed(self, parser: CodexStreamParser) -> None:
        parser.parse_line(_line(type="thread.started", thread_id="thread-1"))
        event = parser.parse_line(_line(type="turn.completed", usage={}))
        assert event is not None
        assert event.result is not None
        assert event.result.session_id == "thread-1"

    def test_falsy_non_none_thread_id_is_preserved(self, parser: CodexStreamParser) -> None:
        """A legitimate falsy id (e.g. 0) must not collapse to the empty-id case."""
        parser.parse_line(_line(type="thread.started", thread_id=0))
        event = parser.parse_line(_line(type="turn.completed", usage={}))
        assert event is not None
        assert event.result is not None
        assert event.result.session_id == "0"

    def test_turn_completed_without_thread_started_uses_empty_session_id(self, parser: CodexStreamParser) -> None:
        event = parser.parse_line(_line(type="turn.completed", usage={}))
        assert event is not None
        assert event.result is not None
        assert event.result.session_id == ""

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

    def test_agent_message_completed_becomes_content(self, parser: CodexStreamParser) -> None:
        event = parser.parse_line(
            _line(type="item.completed", item={"item_type": "agent_message", "text": "Done with the fix."})
        )
        assert event is not None
        assert event.type == "content"
        assert event.text == "Done with the fix."

    def test_agent_message_accepts_type_key_when_item_type_missing(self, parser: CodexStreamParser) -> None:
        event = parser.parse_line(_line(type="item.completed", item={"type": "agent_message", "text": "Hi"}))
        assert event is not None
        assert event.text == "Hi"

    def test_item_type_key_preferred_over_type(self, parser: CodexStreamParser) -> None:
        # item_type says agent_message (rendered); type says reasoning (would be suppressed).
        event = parser.parse_line(
            _line(type="item.completed", item={"item_type": "agent_message", "type": "reasoning", "text": "Hi"})
        )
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

    def test_non_dict_item_payload_returns_none(self, parser: CodexStreamParser) -> None:
        event = parser.parse_line(_line(type="item.completed", item="not a dict"))
        assert event is None

    def test_agent_message_with_no_text_returns_none(self, parser: CodexStreamParser) -> None:
        event = parser.parse_line(_line(type="item.completed", item={"item_type": "agent_message"}))
        assert event is None

    def test_agent_message_with_null_text_returns_none_not_literal_none(self, parser: CodexStreamParser) -> None:
        """An explicit JSON null must not render as the string "None"."""
        event = parser.parse_line(_line(type="item.completed", item={"item_type": "agent_message", "text": None}))
        assert event is None

    def test_command_execution_started_with_null_command_returns_none(self, parser: CodexStreamParser) -> None:
        event = parser.parse_line(_line(type="item.started", item={"item_type": "command_execution", "command": None}))
        assert event is None

    def test_command_execution_completed_with_null_aggregated_output_omits_it(self, parser: CodexStreamParser) -> None:
        event = parser.parse_line(
            _line(
                type="item.completed",
                item={
                    "item_type": "command_execution",
                    "command": "pytest -q",
                    "aggregated_output": None,
                },
            )
        )
        assert event is not None
        assert "None" not in event.text


class TestUnknownEvents:
    def test_unknown_top_level_event_returns_none(self, parser: CodexStreamParser) -> None:
        event = parser.parse_line(_line(type="some_future_event", payload={"x": 1}))
        assert event is None

    def test_turn_started_is_silent(self, parser: CodexStreamParser) -> None:
        event = parser.parse_line(_line(type="turn.started"))
        assert event is None

    def test_turn_started_lifts_the_terminal_latch(self, parser: CodexStreamParser) -> None:
        """A thread running several turns must report each one, not only the first."""
        parser.parse_line(_line(type="thread.started", thread_id="thread-1"))
        first = parser.parse_line(_line(type="turn.completed", usage={"input_tokens": 5}))
        parser.parse_line(_line(type="turn.started"))
        second = parser.parse_line(_line(type="turn.completed", usage={"input_tokens": 9}))

        assert first is not None
        assert second is not None
        assert second.result is not None
        assert second.result.input_tokens == 9
        # The thread id spans the whole thread, so a new turn keeps it.
        assert second.result.session_id == "thread-1"

    def test_turn_started_clears_the_previous_turns_message(self, parser: CodexStreamParser) -> None:
        parser.parse_line(_line(type="item.completed", item={"item_type": "agent_message", "text": "turn one"}))
        parser.parse_line(_line(type="turn.completed", usage={}))
        parser.parse_line(_line(type="turn.started"))
        event = parser.parse_line(_line(type="turn.completed", usage={}))

        assert event is not None
        assert event.result is not None
        assert event.result.text == ""
        assert event.result.full_text is None

    def test_missing_type_key_treated_as_unknown(self, parser: CodexStreamParser) -> None:
        event = parser.parse_line(_line(foo="bar"))
        assert event is None

    def test_non_string_type_value_treated_as_unknown_not_raised(self, parser: CodexStreamParser) -> None:
        """A list/object "type" must not reach frozenset membership as an unhashable value."""
        event = parser.parse_line(_line(type=["not", "a", "string"]))
        assert event is None

    def test_object_type_value_treated_as_unknown_not_raised(self, parser: CodexStreamParser) -> None:
        event = parser.parse_line(_line(type={"nested": "object"}))
        assert event is None


class TestTurnCompleted:
    def test_usage_maps_to_llm_result_fields(self, parser: CodexStreamParser) -> None:
        event = parser.parse_line(
            _line(
                type="turn.completed",
                usage={
                    "input_tokens": 100,
                    "cached_input_tokens": 20,
                    "output_tokens": 50,
                    "reasoning_output_tokens": 10,
                },
            )
        )
        assert event is not None
        assert event.type == "result"
        result = event.result
        assert isinstance(result, LLMResult)
        assert result.input_tokens == 100
        assert result.cache_read_tokens == 20
        assert result.output_tokens == 50
        assert result.reasoning_output_tokens == 10
        assert result.stop_reason == "end_turn"
        assert not result.is_error

    def test_cost_is_unpriced_zero(self, parser: CodexStreamParser) -> None:
        event = parser.parse_line(_line(type="turn.completed", usage={}))
        assert event is not None
        result = event.result
        assert result is not None
        assert result.cost_usd == 0
        assert result.cost_source == CostSource.UNKNOWN

    def test_cost_source_defaults_to_unknown(self, parser: CodexStreamParser) -> None:
        """A parser built with no cost_source override (the common test/reviewer-sub-call
        shape) keeps reporting UNKNOWN, never guessing SUBSCRIPTION on its own."""
        event = parser.parse_line(_line(type="turn.completed", usage={}))
        assert event is not None
        assert event.result is not None
        assert event.result.cost_source == CostSource.UNKNOWN

    def test_cost_source_is_carried_from_constructor(self) -> None:
        """The runtime resolves subscription-vs-metered at spawn time and passes it in;
        the parser itself never infers it from the stream (issue #1128)."""
        subscription_parser = CodexStreamParser(cost_source=CostSource.SUBSCRIPTION)
        event = subscription_parser.parse_line(_line(type="turn.completed", usage={}))
        assert event is not None
        assert event.result is not None
        assert event.result.cost_source == CostSource.SUBSCRIPTION

    def test_model_is_captured_from_thread_started(self, parser: CodexStreamParser) -> None:
        parser.parse_line(_line(type="thread.started", thread_id="thread-1", model="gpt-5-codex"))
        event = parser.parse_line(_line(type="turn.completed", usage={}))
        assert event is not None
        assert event.result is not None
        assert event.result.model == "gpt-5-codex"

    def test_turn_level_model_overrides_thread_level(self, parser: CodexStreamParser) -> None:
        parser.parse_line(_line(type="thread.started", thread_id="thread-1", model="gpt-5-codex"))
        event = parser.parse_line(_line(type="turn.completed", usage={}, model="gpt-5-codex-mini"))
        assert event is not None
        assert event.result is not None
        assert event.result.model == "gpt-5-codex-mini"

    def test_model_defaults_to_empty_when_never_reported(self, parser: CodexStreamParser) -> None:
        event = parser.parse_line(_line(type="turn.completed", usage={}))
        assert event is not None
        assert event.result is not None
        assert event.result.model == ""

    def test_model_falls_back_to_configured_model_when_stream_reports_none(self) -> None:
        """Today's Codex JSONL may carry no model field; the model SOVA passed to
        `codex exec --model` is then the only thing that knows what ran (issue #1128)."""
        configured = CodexStreamParser(model="gpt-5-codex")
        event = configured.parse_line(_line(type="turn.completed", usage={}))
        assert event is not None
        assert event.result is not None
        assert event.result.model == "gpt-5-codex"

    def test_stream_reported_model_beats_configured_model(self) -> None:
        """Observed beats configured: a CLI that substituted a different model must be
        reported as the model it actually ran."""
        configured = CodexStreamParser(model="gpt-5-codex")
        configured.parse_line(_line(type="thread.started", thread_id="thread-1", model="gpt-5-codex-mini"))
        event = configured.parse_line(_line(type="turn.completed", usage={}))
        assert event is not None
        assert event.result is not None
        assert event.result.model == "gpt-5-codex-mini"

    def test_second_thread_without_model_falls_back_to_configured_not_prior_thread(self) -> None:
        """Clearing the prior thread's model must land on the configured model, never on
        the model a different thread happened to report."""
        configured = CodexStreamParser(model="gpt-5-codex")
        configured.parse_line(_line(type="thread.started", thread_id="thread-1", model="gpt-5-codex-mini"))
        configured.parse_line(_line(type="turn.completed", usage={}))
        configured.parse_line(_line(type="thread.started", thread_id="thread-2"))
        event = configured.parse_line(_line(type="turn.completed", usage={}))
        assert event is not None
        assert event.result is not None
        assert event.result.model == "gpt-5-codex"

    def test_second_thread_without_model_clears_prior_threads_model(self, parser: CodexStreamParser) -> None:
        """A new thread must not inherit a stale model from a prior thread on a reused parser."""
        parser.parse_line(_line(type="thread.started", thread_id="thread-1", model="gpt-5-codex"))
        parser.parse_line(_line(type="turn.completed", usage={}))
        parser.parse_line(_line(type="thread.started", thread_id="thread-2"))
        event = parser.parse_line(_line(type="turn.completed", usage={}))
        assert event is not None
        assert event.result is not None
        assert event.result.model == ""

    def test_text_is_most_recent_agent_message(self, parser: CodexStreamParser) -> None:
        parser.parse_line(_line(type="item.completed", item={"item_type": "agent_message", "text": "First"}))
        parser.parse_line(_line(type="item.completed", item={"item_type": "agent_message", "text": "Second"}))
        event = parser.parse_line(_line(type="turn.completed", usage={}))
        assert event is not None
        assert event.result is not None
        assert event.result.text == "Second"
        assert event.result.full_text == "Second"

    def test_text_is_empty_when_no_agent_message_seen(self, parser: CodexStreamParser) -> None:
        event = parser.parse_line(_line(type="turn.completed", usage={}))
        assert event is not None
        assert event.result is not None
        assert event.result.text == ""
        assert event.result.full_text is None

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

    def test_null_usage_defaults_all_fields_to_zero(self, parser: CodexStreamParser) -> None:
        event = parser.parse_line(_line(type="turn.completed", usage=None))
        assert event is not None
        result = event.result
        assert result is not None
        assert result.input_tokens == 0

    def test_non_dict_usage_defaults_to_zero(self, parser: CodexStreamParser) -> None:
        event = parser.parse_line(_line(type="turn.completed", usage="bogus"))
        assert event is not None
        result = event.result
        assert result is not None
        assert result.input_tokens == 0

    def test_negative_usage_value_coerces_to_zero(self, parser: CodexStreamParser) -> None:
        event = parser.parse_line(_line(type="turn.completed", usage={"input_tokens": -5}))
        assert event is not None
        result = event.result
        assert result is not None
        assert result.input_tokens == 0

    def test_string_encoded_usage_value_coerces_to_zero(self, parser: CodexStreamParser) -> None:
        event = parser.parse_line(_line(type="turn.completed", usage={"input_tokens": "100"}))
        assert event is not None
        result = event.result
        assert result is not None
        assert result.input_tokens == 0

    def test_float_usage_value_coerces_to_zero(self, parser: CodexStreamParser) -> None:
        event = parser.parse_line(_line(type="turn.completed", usage={"input_tokens": 1.5}))
        assert event is not None
        result = event.result
        assert result is not None
        assert result.input_tokens == 0

    def test_nested_reasoning_tokens_are_read(self, parser: CodexStreamParser) -> None:
        """Codex may report the breakdown nested, per the OpenAI Responses API shape."""
        event = parser.parse_line(
            _line(
                type="turn.completed",
                usage={"output_tokens": 50, "output_tokens_details": {"reasoning_tokens": 12}},
            )
        )
        assert event is not None
        assert event.result is not None
        assert event.result.reasoning_output_tokens == 12

    def test_flat_reasoning_tokens_win_over_nested(self, parser: CodexStreamParser) -> None:
        event = parser.parse_line(
            _line(
                type="turn.completed",
                usage={
                    "reasoning_output_tokens": 7,
                    "output_tokens_details": {"reasoning_tokens": 12},
                },
            )
        )
        assert event is not None
        assert event.result is not None
        assert event.result.reasoning_output_tokens == 7

    def test_explicit_zero_flat_reasoning_tokens_wins_over_nested(self, parser: CodexStreamParser) -> None:
        """An explicit flat 0 must not be treated as absent and overridden by the nested value."""
        event = parser.parse_line(
            _line(
                type="turn.completed",
                usage={
                    "reasoning_output_tokens": 0,
                    "output_tokens_details": {"reasoning_tokens": 12},
                },
            )
        )
        assert event is not None
        assert event.result is not None
        assert event.result.reasoning_output_tokens == 0

    def test_unusable_nested_details_coerce_to_zero(self, parser: CodexStreamParser) -> None:
        event = parser.parse_line(_line(type="turn.completed", usage={"output_tokens_details": "bogus"}))
        assert event is not None
        assert event.result is not None
        assert event.result.reasoning_output_tokens == 0

    def test_unusable_usage_value_is_logged(self, parser: CodexStreamParser) -> None:
        """A present-but-unusable count must leave a trace: silent zeros hide schema drift."""
        with patch.object(codex_module, "log") as mock_log:
            parser.parse_line(_line(type="turn.completed", usage={"input_tokens": "100"}))
        events = [call.args[0] for call in mock_log.debug.call_args_list]
        assert "codex.unusable_usage_value" in events

    def test_absent_usage_key_is_not_logged(self, parser: CodexStreamParser) -> None:
        with patch.object(codex_module, "log") as mock_log:
            parser.parse_line(_line(type="turn.completed", usage={}))
        events = [call.args[0] for call in mock_log.debug.call_args_list]
        assert "codex.unusable_usage_value" not in events

    @pytest.mark.parametrize(
        ("length", "truncated"),
        [(_MAX_CONTENT_CHARS - 1, False), (_MAX_CONTENT_CHARS, False), (_MAX_CONTENT_CHARS * 3, True)],
    )
    def test_full_text_keeps_the_whole_message_behind_the_capped_preview(
        self, parser: CodexStreamParser, length: int, truncated: bool
    ) -> None:
        """The preview stays capped; ``full_text`` carries the whole answer, ending included."""
        message = ("word " * length)[: length - 4] + " END"
        parser.parse_line(_line(type="item.completed", item={"item_type": "agent_message", "text": message}))
        event = parser.parse_line(_line(type="turn.completed", usage={}))

        assert event is not None
        assert event.result is not None
        assert event.result.truncated is truncated
        assert event.result.full_text == message
        assert len(event.result.text) <= _MAX_CONTENT_CHARS
        assert (event.result.text == message) is not truncated

    def test_full_text_redacts_a_secret_straddling_the_preview_cut(self, parser: CodexStreamParser) -> None:
        secret = "abcd1234efgh5678ijkl"
        message = "x " * ((_MAX_CONTENT_CHARS - 10) // 2) + f"api_key={secret} " + "y " * 500
        parser.parse_line(_line(type="item.completed", item={"item_type": "agent_message", "text": message}))
        event = parser.parse_line(_line(type="turn.completed", usage={}))

        assert event is not None
        assert event.result is not None
        assert event.result.full_text is not None
        assert secret not in event.result.full_text
        assert "REDACTED" in event.result.full_text
        assert event.result.full_text.rstrip().endswith("y")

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

    def test_blank_trailing_message_does_not_replace_an_earlier_answer(self, parser: CodexStreamParser) -> None:
        parser.parse_line(_line(type="item.completed", item={"item_type": "agent_message", "text": "Real answer"}))
        blank = parser.parse_line(_line(type="item.completed", item={"item_type": "agent_message", "text": "  \n "}))
        event = parser.parse_line(_line(type="turn.completed", usage={}))

        assert blank is None
        assert event is not None
        assert event.result is not None
        assert event.result.text == "Real answer"
        assert event.result.full_text == "Real answer"

    def test_accumulated_result_carries_the_last_turns_full_text(self, parser: CodexStreamParser) -> None:
        results = []
        for text in ("turn one", "turn two"):
            parser.parse_line(_line(type="turn.started"))
            parser.parse_line(_line(type="item.completed", item={"item_type": "agent_message", "text": text}))
            event = parser.parse_line(_line(type="turn.completed", usage={}))
            assert event is not None
            assert event.result is not None
            results.append(event.result)

        assert accumulate_llm_result(results[0], results[1]).full_text == "turn two"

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

    def test_pilot_turn_records_estimated_cost(self) -> None:
        metered = CodexStreamParser(cost_source=CostSource.ESTIMATED, model="gpt-6.1-sol")
        event = metered.parse_line(_line(type="turn.completed", usage=_PILOT_USAGE))
        assert event is not None
        assert event.result is not None
        assert event.result.cost_usd == Decimal("0.123008")
        assert event.result.cost_source == CostSource.ESTIMATED

    @pytest.mark.parametrize("event_type", ["turn.failed", "error"])
    def test_failed_turn_with_usage_is_priced(self, event_type: str) -> None:
        metered = CodexStreamParser(cost_source=CostSource.ESTIMATED, model="gpt-6.1-sol")
        event = metered.parse_line(_line(type=event_type, error={"message": "boom"}, usage=_PILOT_USAGE))
        assert event is not None
        assert event.result is not None
        assert event.result.cost_usd == Decimal("0.123008")
        assert event.result.cost_source == CostSource.ESTIMATED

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

    @pytest.mark.parametrize("usage", [None, {}, "lots", {"input_tokens": "12", "output_tokens": -1}])
    def test_a_completed_turn_without_usage_is_unknown_not_a_zero_estimate(self, usage: object) -> None:
        metered = CodexStreamParser(cost_source=CostSource.ESTIMATED, model="gpt-6.1-sol")
        fields = {} if usage is None else {"usage": usage}
        event = metered.parse_line(_line(type="turn.completed", **fields))
        assert event is not None
        assert event.result is not None
        assert event.result.cost_usd == Decimal("0")
        assert event.result.cost_source == CostSource.UNKNOWN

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

    def test_missing_litellm_records_unknown(self) -> None:
        metered = CodexStreamParser(cost_source=CostSource.ESTIMATED, model="gpt-6.1-sol")
        with patch.dict(sys.modules, {"litellm": None}):
            event = metered.parse_line(_line(type="turn.completed", usage=_PILOT_USAGE))
        assert event is not None
        assert event.result is not None
        assert (event.result.cost_usd, event.result.cost_source) == (Decimal("0"), CostSource.UNKNOWN)

    def test_reported_zero_usage_is_a_zero_estimate(self) -> None:
        metered = CodexStreamParser(cost_source=CostSource.ESTIMATED, model="gpt-6.1-sol")
        event = metered.parse_line(_line(type="turn.completed", usage={"input_tokens": 0, "output_tokens": 0}))
        assert event is not None
        assert event.result is not None
        assert event.result.cost_usd == Decimal("0")
        assert event.result.cost_source == CostSource.ESTIMATED

    def test_subscription_spawn_stays_free_on_a_priced_model(self) -> None:
        subscription = CodexStreamParser(cost_source=CostSource.SUBSCRIPTION, model="gpt-6.1-sol")
        event = subscription.parse_line(_line(type="turn.completed", usage=_PILOT_USAGE))
        assert event is not None
        assert event.result is not None
        assert (event.result.cost_usd, event.result.cost_source) == (Decimal("0"), CostSource.SUBSCRIPTION)


class TestTerminalFailure:
    def test_turn_failed_produces_error_result(self, parser: CodexStreamParser) -> None:
        event = parser.parse_line(_line(type="turn.failed", error={"message": "sandbox denied write"}))
        assert event is not None
        assert event.type == "result"
        result = event.result
        assert result is not None
        assert result.stop_reason == "error"
        assert result.is_error
        assert result.text == "sandbox denied write"

    @pytest.mark.parametrize(
        "message",
        [
            "connection reset",
            # Mentions reconnecting, but is not the CLI's retry note: still terminal.
            "Reconnecting failed after 5/5 attempts",
            "stream error: Reconnecting... 2/5",
            "Reconnecting... gave up",
        ],
    )
    def test_error_event_produces_error_result(self, parser: CodexStreamParser, message: str) -> None:
        event = parser.parse_line(_line(type="error", message=message))
        assert event is not None
        result = event.result
        assert result is not None
        assert result.stop_reason == "error"
        assert result.text == message

    def test_error_before_turn_started_still_produces_result(self, parser: CodexStreamParser) -> None:
        event = parser.parse_line(_line(type="error", message="early failure"))
        assert event is not None
        assert event.result is not None
        assert event.result.stop_reason == "error"

    def test_failure_falls_back_to_last_agent_message_when_no_error_text(self, parser: CodexStreamParser) -> None:
        parser.parse_line(_line(type="item.completed", item={"item_type": "agent_message", "text": "partial work"}))
        event = parser.parse_line(_line(type="turn.failed", error={}))
        assert event is not None
        assert event.result is not None
        assert event.result.text == "partial work"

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

    def test_null_error_message_falls_back_to_last_agent_message_not_literal_none(
        self, parser: CodexStreamParser
    ) -> None:
        parser.parse_line(_line(type="item.completed", item={"item_type": "agent_message", "text": "partial work"}))
        event = parser.parse_line(_line(type="turn.failed", error={"message": None}))
        assert event is not None
        assert event.result is not None
        assert event.result.text == "partial work"

    def test_null_top_level_message_does_not_render_as_literal_none(self, parser: CodexStreamParser) -> None:
        event = parser.parse_line(_line(type="error", message=None))
        assert event is not None
        assert event.result is not None
        assert event.result.text == ""

    def test_failure_cost_source_is_carried_from_constructor(self) -> None:
        subscription_parser = CodexStreamParser(cost_source=CostSource.SUBSCRIPTION)
        event = subscription_parser.parse_line(_line(type="turn.failed", error={"message": "boom"}))
        assert event is not None
        assert event.result is not None
        assert event.result.cost_source == CostSource.SUBSCRIPTION

    def test_failure_model_falls_back_to_thread_level(self, parser: CodexStreamParser) -> None:
        parser.parse_line(_line(type="thread.started", thread_id="thread-1", model="gpt-5-codex"))
        event = parser.parse_line(_line(type="turn.failed", error={"message": "boom"}))
        assert event is not None
        assert event.result is not None
        assert event.result.model == "gpt-5-codex"

    def test_failure_model_falls_back_to_configured_model(self) -> None:
        configured = CodexStreamParser(model="gpt-5-codex")
        event = configured.parse_line(_line(type="turn.failed", error={"message": "boom"}))
        assert event is not None
        assert event.result is not None
        assert event.result.model == "gpt-5-codex"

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

    def test_failure_with_malformed_usage_still_reports_zero_tokens(self, parser: CodexStreamParser) -> None:
        """A non-dict usage payload must coerce to 0 rather than suppress the result."""
        event = parser.parse_line(_line(type="turn.failed", error={"message": "boom"}, usage="not-a-dict"))
        assert event is not None
        assert event.result is not None
        assert event.result.input_tokens == 0
        assert event.result.output_tokens == 0


class TestReconnectDiagnostic:
    """Codex reports its own model-stream retries as ``error`` events; only the turn's outcome ends it."""

    _RECONNECT = staticmethod(lambda n: _line(type="error", message=f"Reconnecting... {n}/5 (stream disconnected)"))

    def test_a_reconnect_before_the_completed_turn_reports_the_answer_once(self, parser: CodexStreamParser) -> None:
        lines = [
            _line(type="turn.started"),
            *(self._RECONNECT(n) for n in range(1, 6)),
            _line(type="item.completed", item={"type": "agent_message", "text": "final answer"}),
            _line(type="turn.completed", usage={"input_tokens": 7, "output_tokens": 2}),
            # After the turn: neither a further note nor a duplicate terminal event adds a result.
            self._RECONNECT(2),
            _line(type="turn.completed", usage={"input_tokens": 7, "output_tokens": 2}),
            _line(type="error", message="late failure"),
        ]
        events = [parser.parse_line(line) for line in lines]

        results = [e.result for e in events if e is not None and e.result is not None]
        assert len(results) == 1
        assert (results[0].stop_reason, results[0].text, results[0].input_tokens) == ("end_turn", "final answer", 7)
        progress = [e.text for e in events if e is not None and e.type == "content"]
        assert progress[0] == "Reconnecting... 1/5 (stream disconnected)"
        assert len(progress) == 7

    @pytest.mark.parametrize("message", ["Reconnecting... 2/5", "Reconnecting\u2026 3/5"])
    def test_a_reconnect_alone_ends_nothing(self, parser: CodexStreamParser, message: str) -> None:
        event = parser.parse_line(_line(type="error", message=message))

        assert event is not None
        assert (event.type, event.result, event.text) == ("content", None, message)
        # A progress line, never answer text: a conversation reads a line-less content event as the answer.
        assert (event.lines, event.kinds) == ([message], [KIND_PROGRESS])

    def test_a_reconnect_then_turn_failed_still_fails(self, parser: CodexStreamParser) -> None:
        parser.parse_line(self._RECONNECT(5))
        event = parser.parse_line(_line(type="turn.failed", error={"message": "stream disconnected"}))

        assert event is not None
        assert event.result is not None
        assert event.result.stop_reason == "error"


class TestMissingTerminalEvent:
    def test_stream_ending_without_a_terminal_event_emits_no_result(self, parser: CodexStreamParser) -> None:
        """A process killed or cancelled before any turn.completed/turn.failed/
        error event never reaches the parser's terminal path at all; there is
        no further line to call parse_line() on. Pins the documented contract
        (see CodexStreamParser's module docstring): the parser itself emits no
        "result" event in this case, so the caller
        (sova.core.agent_dispatch._run_agent_process) is responsible for
        treating a drained stream with no result as a failure (CostSource.UNKNOWN
        rather than a free/zero-cost success), not this parser."""
        lines = [
            _line(type="thread.started", thread_id="thread-cancelled"),
            _line(type="turn.started"),
            _line(type="item.started", item={"item_type": "command_execution", "command": "pytest"}),
            _line(type="item.completed", item={"item_type": "agent_message", "text": "working on it"}),
        ]
        events = [parser.parse_line(line) for line in lines]
        assert all(event is None or event.type != "result" for event in events)


class TestRedactionAndTruncation:
    def test_agent_message_secret_is_redacted(self, parser: CodexStreamParser) -> None:
        event = parser.parse_line(
            _line(
                type="item.completed",
                item={"item_type": "agent_message", "text": "api_key=abcd1234efgh5678ijkl"},
            )
        )
        assert event is not None
        assert "abcd1234efgh5678ijkl" not in event.text
        assert "REDACTED" in event.text

    def test_command_output_secret_is_redacted(self, parser: CodexStreamParser) -> None:
        event = parser.parse_line(
            _line(
                type="item.completed",
                item={
                    "item_type": "command_execution",
                    "command": "env",
                    "exit_code": 0,
                    "aggregated_output": "api_key=abcd1234efgh5678ijkl",
                },
            )
        )
        assert event is not None
        assert "abcd1234efgh5678ijkl" not in event.text

    def test_extremely_long_agent_message_is_bounded(self, parser: CodexStreamParser) -> None:
        huge_text = "x" * 500_000
        event = parser.parse_line(_line(type="item.completed", item={"item_type": "agent_message", "text": huge_text}))
        assert event is not None
        assert len(event.text) <= _MAX_CONTENT_CHARS

    def test_extremely_long_command_output_is_bounded(self, parser: CodexStreamParser) -> None:
        event = parser.parse_line(
            _line(
                type="item.completed",
                item={
                    "item_type": "command_execution",
                    "command": "cat huge.log",
                    "exit_code": 0,
                    "aggregated_output": "y" * 500_000,
                },
            )
        )
        assert event is not None
        assert len(event.text) <= _MAX_OUTPUT_HEAD_CHARS + _MAX_COMMAND_CHARS + 64

    def test_malformed_line_is_redacted(self, parser: CodexStreamParser) -> None:
        event = parser.parse_line("not json but has api_key=abcd1234efgh5678ijkl in it")
        assert event is not None
        assert "abcd1234efgh5678ijkl" not in event.text

    def test_control_characters_do_not_raise(self, parser: CodexStreamParser) -> None:
        event = parser.parse_line(
            _line(
                type="item.completed",
                item={
                    "item_type": "command_execution",
                    "command": "printf",
                    "exit_code": 0,
                    "aggregated_output": "line1\x00\x01\x02line2",
                },
            )
        )
        assert event is not None
        assert event.type == "content"


class TestScanWindowBoundary:
    """The scan window is itself a truncation, so it must not slice a secret loose.

    Redaction shrinks a secret-dense window (a 48-char ``api_key=`` pair becomes
    an 18-char marker), which can pull a boundary-sliced fragment back inside
    ``max_chars``. A GitHub PAT is the sharpest case: the pattern needs 36+ word
    characters, so a sliced prefix silently stops matching.
    """

    @pytest.mark.parametrize("max_chars", [_MAX_CONTENT_CHARS, _MAX_OUTPUT_HEAD_CHARS, _MAX_COMMAND_CHARS])
    def test_secret_straddling_the_window_never_leaks(self, max_chars: int) -> None:
        pat = "ghp_" + "B" * 36
        dense = ("api_key=" + "a" * 40 + " ") * 200
        for prefix in (dense, "x" * 10_000):
            text = prefix[: max_chars + 236] + pat + "z" * 500
            out = _redact_and_truncate(text, max_chars)
            assert "ghp_BBBB" not in out
            assert len(out) <= max_chars
            # Keeping the secret out must not be achieved by erasing everything:
            # an empty result would satisfy both assertions above on its own.
            assert out

    @pytest.mark.parametrize("max_chars", [_MAX_CONTENT_CHARS, _MAX_OUTPUT_HEAD_CHARS, _MAX_COMMAND_CHARS])
    def test_secret_dense_cut_input_still_renders(self, max_chars: int) -> None:
        """Redaction shrinks text, so a fixed tail drop could consume the whole result."""
        text = 'curl -H "Authorization: Bearer eyJ' + "A" * (max_chars * 3) + '" https://example.test/v1'
        out = _redact_and_truncate(text, max_chars)
        assert "AAAA" not in out
        assert out.startswith("curl -H")

    def test_secret_fully_inside_the_window_is_still_redacted(self) -> None:
        out = _redact_and_truncate("hello api_key=abcd1234efgh5678ijkl world")
        assert "abcd1234efgh5678ijkl" not in out
        assert "REDACTED" in out

    def test_uncut_text_keeps_its_full_tail(self) -> None:
        """The margin is dropped only when the input was actually cut."""
        text = "tail marker at the very end"
        assert _redact_and_truncate(text) == text

    def test_agent_message_straddling_the_window_never_leaks(self, parser: CodexStreamParser) -> None:
        dense = ("api_key=" + "a" * 40 + " ") * 200
        text = dense[: _MAX_CONTENT_CHARS + 236] + "ghp_" + "B" * 36 + "z" * 500
        event = parser.parse_line(_line(type="item.completed", item={"item_type": "agent_message", "text": text}))
        assert event is not None
        assert "ghp_BBBB" not in event.text

    def test_long_command_with_a_secret_still_emits_an_event(self, parser: CodexStreamParser) -> None:
        """A command that redacts down to almost nothing must not vanish from the stream."""
        command = 'curl -H "Authorization: Bearer eyJ' + "A" * 400 + '" https://example.test/v1'
        event = parser.parse_line(
            _line(type="item.started", item={"item_type": "command_execution", "command": command})
        )
        assert event is not None
        assert "AAAA" not in event.text
        assert event.text.startswith("$ curl -H")

    def test_unbroken_token_spanning_the_window_falls_back_to_margin_drop(self) -> None:
        """No whitespace anywhere means no safe cut point, so the margin region is dropped."""
        out = _redact_and_truncate("A" * 10_000, _MAX_COMMAND_CHARS)
        assert out == "A" * _MAX_COMMAND_CHARS

    @pytest.mark.parametrize("max_chars", [_MAX_CONTENT_CHARS, _MAX_OUTPUT_HEAD_CHARS, _MAX_COMMAND_CHARS])
    def test_early_whitespace_does_not_shrink_the_result(self, max_chars: int) -> None:
        """A short header before an unbroken blob must not collapse the whole line to the header.

        Compact JSON and minified output carry no whitespace, so the only cut
        point is back in the header. Cutting there throws away the caller's
        whole character budget.
        """
        out = _redact_and_truncate("Running:\n" + "A" * (max_chars * 3), max_chars)
        assert len(out) == max_chars
        assert out.startswith("Running:")


class TestBoundaryMarginResidual:
    """Pins what the margin drop (strategy 2) does and does not bound.

    ``_BOUNDARY_MARGIN_CHARS`` bounds a sliced secret only when the pattern's
    value ends its match at a fixed minimum width. A pattern needing trailing
    context after an unbounded value leaves a fragment as long as that value,
    so the front of the match can survive. These tests assert the accepted
    residual explicitly, so neither a widened margin nor a new pattern can
    change it without a deliberate edit here.
    """

    def _straddling(self, secret: str, max_chars: int = _MAX_CONTENT_CHARS) -> str:
        """``secret`` positioned so the scan window cuts inside it, no whitespace nearby."""
        window = max_chars + _BOUNDARY_MARGIN_CHARS
        return "A" * (window - len(secret) + 5) + secret + "Z" * 5_000

    def test_sliced_github_pat_is_fully_bounded(self) -> None:
        """A fixed-minimum-width value cannot outrun the margin: nothing of it survives."""
        out = _redact_and_truncate(self._straddling("github_pat_" + "B" * 82))
        assert "github_pat_" not in out
        assert "BBBB" not in out

    def test_sliced_jwt_loses_its_signature_but_not_its_claims(self) -> None:
        """Accepted residual: the token is unusable, yet its claims segments can surface."""
        jwt = "eyJ" + "H" * 300 + ".eyJ" + "P" * 300 + ".SIGSG"
        out = _redact_and_truncate(self._straddling(jwt))
        assert "SIGSG" not in out, "the signature must never survive the margin drop"
        assert "HHHH" in out, "documented residual: header/payload can survive"

    def test_sliced_connection_string_password_is_only_partly_bounded(self) -> None:
        """Accepted residual: a password longer than the margin can leak its head.

        Positioned so the window cut lands inside the password, before the
        ``@`` the pattern needs, which is what stops the match.
        """
        window = _MAX_CONTENT_CHARS + _BOUNDARY_MARGIN_CHARS
        scheme = "postgresql://user:"
        password = "S" * (_BOUNDARY_MARGIN_CHARS + 144)
        cut_depth = _BOUNDARY_MARGIN_CHARS + 44
        prefix = "A" * (window - len(scheme) - cut_depth)
        out = _redact_and_truncate(prefix + scheme + password + "@db.internal/app" + "Z" * 5_000)

        leaked = out.count("S")
        assert leaked > 0, "documented residual: an over-long password leaks its head"
        assert leaked <= _BOUNDARY_MARGIN_CHARS, "the margin still bounds how much leaks"

    def test_connection_string_inside_the_window_is_redacted_whole(self) -> None:
        """The residual is a boundary artifact only: an uncut match still redacts."""
        out = _redact_and_truncate("psql postgresql://user:" + "S" * 400 + "@db.internal/app")
        assert "S" * 10 not in out
        assert "[REDACTED]@" in out
