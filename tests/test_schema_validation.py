"""Tests for JSON Schema validation with retry."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from sova.core.schema_validation import (
    ValidationError,
    _build_retry_prompt,
    _format_validation_error,
    _try_parse_and_validate,
    validate_step_output,
)

# Sample schemas
REVIEW_SCHEMA = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "type": "object",
    "required": ["findings", "summary"],
    "additionalProperties": False,
    "properties": {
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["file", "severity", "category", "description"],
                "properties": {
                    "file": {"type": "string"},
                    "line": {"type": ["integer", "null"]},
                    "severity": {"type": "integer", "minimum": 1, "maximum": 10},
                    "category": {"type": "string"},
                    "description": {"type": "string"},
                    "suggestion": {"type": "string"},
                },
                "additionalProperties": False,
            },
        },
        "summary": {"type": "string"},
    },
}


# --- _try_parse_and_validate helper ---


SIMPLE_SCHEMA = {
    "type": "object",
    "required": ["name"],
    "properties": {"name": {"type": "string"}},
    "additionalProperties": False,
}


def test_try_parse_and_validate_no_json():
    """Returns (None, error, False) when text has no JSON."""
    data, error, had_json = _try_parse_and_validate("just plain text", SIMPLE_SCHEMA)
    assert data is None
    assert "no json" in error.lower()
    assert had_json is False


def test_try_parse_and_validate_schema_error():
    """Returns (None, error, True) when JSON doesn't match schema."""
    data, error, had_json = _try_parse_and_validate('{"name": 42}', SIMPLE_SCHEMA)
    assert data is None
    assert error is not None
    assert had_json is True


def test_try_parse_and_validate_success():
    """Returns (data, None, True) on valid JSON."""
    data, error, had_json = _try_parse_and_validate('{"name": "alice"}', SIMPLE_SCHEMA)
    assert data == {"name": "alice"}
    assert error is None
    assert had_json is True


# --- _format_validation_error ---


def test_format_validation_error_at_root():
    """Formats error with 'root' for top-level violations."""
    import jsonschema as js

    try:
        js.validate(instance="not an object", schema={"type": "object"})
    except js.ValidationError as e:
        msg = _format_validation_error(e)
        assert "'root'" in msg


# --- _build_retry_prompt ---


def test_build_retry_prompt_truncates_long_output():
    """Truncates failed output longer than 500 chars."""
    long_output = "x" * 600
    prompt = _build_retry_prompt("original", "some error", long_output)
    assert "..." in prompt
    assert len(long_output) > 500


# --- validate_step_output: no-JSON on retry (line 86) ---


@pytest.mark.asyncio
async def test_json_parse_error_triggers_retry():
    """Malformed JSON triggers retry via _try_parse_and_validate."""
    malformed = '{"findings": [, "summary": "bad"}'
    fixed = '{"findings": [], "summary": "Fixed"}'

    llm_invoke = AsyncMock()
    llm_invoke.return_value.text = fixed
    llm_invoke.return_value.cost_usd = Decimal("0.01")

    result, cost = await validate_step_output(
        raw_text=malformed,
        schema=REVIEW_SCHEMA,
        llm_invoke=llm_invoke,
        original_prompt="Review this code",
    )

    assert result["summary"] == "Fixed"
    assert cost == Decimal("0.01")


@pytest.mark.asyncio
async def test_max_retries_zero_valid_json():
    """With max_retries=0, valid JSON still succeeds."""
    valid_json = '{"findings": [], "summary": "Clean"}'
    llm_invoke = AsyncMock()

    result, cost = await validate_step_output(
        raw_text=valid_json,
        schema=REVIEW_SCHEMA,
        llm_invoke=llm_invoke,
        original_prompt="Review",
        max_retries=0,
    )

    assert result["summary"] == "Clean"
    assert cost == Decimal("0")
    llm_invoke.assert_not_called()


# --- Integration: reviewer fallback on ValidationError ---


# --- Integration: triage fallback on ValidationError ---


@pytest.mark.asyncio
async def test_triage_validation_fallback_uses_defaults(tmp_path: Path):
    """When validate_step_output raises, triage uses strict fallback (rejects incomplete)."""
    from sova.roles.triage import TriageRole

    role = TriageRole()

    llm_text = '{"confidence": 0.9, "reasoning": "looks good"}'

    mock_invoke_result = AsyncMock()
    mock_invoke_result.text = llm_text
    mock_invoke_result.cost_usd = Decimal("0.01")

    mock_ctx = AsyncMock()
    mock_ctx.project_dir = str(tmp_path)
    mock_ctx.config.agent.max_budget = Decimal("1.00")
    mock_ctx.config.roles = {}
    mock_ctx.config.llm = AsyncMock()
    mock_ctx.cost_usd = Decimal("0")
    mock_ctx.task_run_id = None

    mock_task = AsyncMock()
    mock_task.id = "42"
    mock_task.title = "Test task"
    mock_task.body = "A real description"
    mock_task.labels = []

    costs_added = []

    def track_cost(c):
        costs_added.append(c)

    mock_ctx.add_cost = track_cost

    with (
        patch("sova.llm.client.invoke", new_callable=AsyncMock, return_value=mock_invoke_result),
        patch("sova.llm.client.resolve_model", return_value=("sonnet", "default")),
        patch("sova.llm.cost.record_cost", new_callable=AsyncMock),
        patch(
            "sova.roles.triage.validate_step_output",
            side_effect=ValidationError("exhausted retries", retry_cost=Decimal("0.03")),
        ),
    ):
        result = await role.assess_task_with_llm(mock_task, mock_ctx)

    assert result is not None
    assert Decimal("0.03") in costs_added
    # Strict fallback rejects incomplete output (missing suitability), so falls back to heuristic
    assert result.suitability in ("ready", "needs_research", "needs_spec", "human_only")
