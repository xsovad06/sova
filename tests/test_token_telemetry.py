"""Tests for per-step token telemetry: context accumulation and CostRecord attribution."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from sova.core.context import ExecutionContext, TokenUsage
from sova.core.steps.base import BaseStep, GateCheckResult, StepResult
from sova.core.workflow import WorkflowEngine
from sova.llm.models import (
    CostSource,
    LLMResult,
    StreamUsage,
    claude_assistant_usage,
    combine_cost_sources,
    compute_model_cost,
    estimate_streamed_usage,
)


@pytest.fixture
def mock_adapter() -> MagicMock:
    adapter = MagicMock()
    adapter.repo = "test/repo"
    return adapter


@pytest.fixture
def ctx(tmp_path: Path, mock_adapter: MagicMock) -> ExecutionContext:
    from sova.config.loader import load_config

    (tmp_path / "sova.toml").write_text("github_repo = 'test/repo'\n")
    cfg = load_config(tmp_path)
    return ExecutionContext(
        project_dir=tmp_path,
        config=cfg,
        adapter=mock_adapter,
        issue_number="123",
        role="developer",
    )


def _llm_result(**overrides: Any) -> LLMResult:
    fields: dict[str, Any] = {
        "text": "ok",
        "model": "claude",
        "cost_usd": Decimal("0.10"),
        "input_tokens": 1000,
        "output_tokens": 200,
        "cache_read_tokens": 50,
        "cache_creation_tokens": 25,
    }
    fields.update(overrides)
    return LLMResult(**fields)


class TestTokenUsage:
    def test_subtraction_yields_delta(self) -> None:
        after = TokenUsage(
            input_tokens=100,
            output_tokens=30,
            cache_read_tokens=10,
            cache_write_tokens=4,
            tokens_saved=6,
            compressed_calls=2,
        )
        before = TokenUsage(
            input_tokens=40,
            output_tokens=10,
            cache_read_tokens=3,
            cache_write_tokens=1,
            tokens_saved=2,
            compressed_calls=1,
        )
        assert after - before == TokenUsage(
            input_tokens=60,
            output_tokens=20,
            cache_read_tokens=7,
            cache_write_tokens=3,
            tokens_saved=4,
            compressed_calls=1,
        )

    def test_default_counters_are_zero_and_saved_is_none(self) -> None:
        """tokens_saved defaults to None: compression not running is not the same as saving zero."""
        usage = TokenUsage()
        assert (usage.input_tokens, usage.output_tokens) == (0, 0)
        assert (usage.cache_read_tokens, usage.cache_write_tokens) == (0, 0)
        assert usage.tokens_saved is None

    def test_delta_keeps_none_when_compression_never_ran(self) -> None:
        assert (TokenUsage(input_tokens=5) - TokenUsage()).tokens_saved is None

    def test_delta_keeps_zero_distinct_from_none(self) -> None:
        """Compression that ran and saved nothing must report 0, not None."""
        assert (TokenUsage(tokens_saved=0, compressed_calls=1) - TokenUsage()).tokens_saved == 0

    def test_delta_from_none_baseline_counts_full_saving(self) -> None:
        assert (TokenUsage(tokens_saved=40, compressed_calls=1) - TokenUsage()).tokens_saved == 40

    def test_delta_is_none_when_no_compression_ran_in_this_window(self) -> None:
        """An earlier step's saving must not read as this step compressing to zero.

        Both snapshots carry the same cumulative total, so subtracting alone
        yields 0, which would persist as "compression ran and saved nothing".
        """
        before = TokenUsage(input_tokens=1000, tokens_saved=120, compressed_calls=1)
        after = TokenUsage(input_tokens=2000, tokens_saved=120, compressed_calls=1)
        assert (after - before).tokens_saved is None

    def test_addition_sums_every_counter(self) -> None:
        first = TokenUsage(
            input_tokens=100,
            output_tokens=30,
            cache_read_tokens=10,
            cache_write_tokens=4,
            tokens_saved=6,
            compressed_calls=2,
            cache_write_reported_calls=1,
            reasoning_tokens=5,
            reasoning_reported_calls=1,
        )
        second = TokenUsage(
            input_tokens=40,
            output_tokens=10,
            cache_read_tokens=3,
            cache_write_tokens=1,
            reasoning_tokens=2,
            reasoning_reported_calls=1,
        )
        assert first + second == TokenUsage(
            input_tokens=140,
            output_tokens=40,
            cache_read_tokens=13,
            cache_write_tokens=5,
            tokens_saved=6,
            compressed_calls=2,
            cache_write_reported_calls=1,
            reasoning_tokens=7,
            reasoning_reported_calls=2,
        )

    def test_addition_keeps_none_when_neither_side_compressed(self) -> None:
        assert (TokenUsage(input_tokens=1) + TokenUsage(input_tokens=2)).tokens_saved is None


class TestCombineCostSources:
    @pytest.mark.parametrize(
        ("current", "new", "expected"),
        [
            (None, CostSource.SUBSCRIPTION, CostSource.SUBSCRIPTION),
            (CostSource.PRICED, CostSource.PRICED, CostSource.PRICED),
            # An unpriced contribution makes the combined cost_usd a lower bound.
            (CostSource.PRICED, CostSource.UNKNOWN, CostSource.UNKNOWN),
            (CostSource.UNKNOWN, CostSource.PRICED, CostSource.UNKNOWN),
            (CostSource.SUBSCRIPTION, CostSource.UNKNOWN, CostSource.UNKNOWN),
            # Every contribution known: the summed cost_usd is complete.
            (CostSource.PRICED, CostSource.SUBSCRIPTION, CostSource.PRICED),
            (CostSource.SUBSCRIPTION, CostSource.PRICED, CostSource.PRICED),
            (CostSource.FREE_LOCAL, CostSource.SUBSCRIPTION, CostSource.PRICED),
            # An estimated contribution keeps the complete sum visibly an estimate.
            (CostSource.PRICED, CostSource.ESTIMATED, CostSource.ESTIMATED),
            (CostSource.ESTIMATED, CostSource.PRICED, CostSource.ESTIMATED),
            (CostSource.SUBSCRIPTION, CostSource.ESTIMATED, CostSource.ESTIMATED),
            (CostSource.ESTIMATED, CostSource.SUBSCRIPTION, CostSource.ESTIMATED),
            (CostSource.FREE_LOCAL, CostSource.ESTIMATED, CostSource.ESTIMATED),
            # ...but an unpriced one still makes it a lower bound.
            (CostSource.ESTIMATED, CostSource.UNKNOWN, CostSource.UNKNOWN),
            (CostSource.UNKNOWN, CostSource.ESTIMATED, CostSource.UNKNOWN),
        ],
    )
    def test_combination(self, current: CostSource | None, new: CostSource, expected: CostSource) -> None:
        assert combine_cost_sources(current, new) == expected

    @pytest.mark.parametrize("first", list(CostSource))
    @pytest.mark.parametrize("second", list(CostSource))
    def test_order_does_not_matter(self, first: CostSource, second: CostSource) -> None:
        """The documented order (UNKNOWN > ESTIMATED > PRICED, any other differing pair PRICED) is symmetric."""
        assert combine_cost_sources(first, second) == combine_cost_sources(second, first)


class TestAddUsage:
    def test_accumulates_cost_and_tokens(self, ctx: ExecutionContext) -> None:
        ctx.add_usage(_llm_result())
        ctx.add_usage(_llm_result())

        assert ctx.cost_usd == Decimal("0.20")
        assert ctx.input_tokens == 2000
        assert ctx.output_tokens == 400
        assert ctx.cache_read_tokens == 100
        assert ctx.cache_write_tokens == 50

    def test_tokens_saved_stays_none_when_compression_did_not_run(self, ctx: ExecutionContext) -> None:
        """tokens_saved is None on every path where compression did not run."""
        ctx.add_usage(_llm_result(tokens_saved=None))
        assert ctx.tokens_saved is None

    def test_tokens_saved_zero_is_preserved(self, ctx: ExecutionContext) -> None:
        """Compression ran and saved nothing: that is a real 0, not a missing value."""
        ctx.add_usage(_llm_result(tokens_saved=0))
        assert ctx.tokens_saved == 0

    def test_tokens_saved_accumulates_when_present(self, ctx: ExecutionContext) -> None:
        ctx.add_usage(_llm_result(tokens_saved=120))
        ctx.add_usage(_llm_result(tokens_saved=80))
        assert ctx.tokens_saved == 200

    def test_uncompressed_call_does_not_reset_accumulated_saving(self, ctx: ExecutionContext) -> None:
        ctx.add_usage(_llm_result(tokens_saved=120))
        ctx.add_usage(_llm_result(tokens_saved=None))
        assert ctx.tokens_saved == 120

    def test_uncompressed_step_after_a_compressed_one_reports_none(self, ctx: ExecutionContext) -> None:
        """The window that matters is the step, not the run."""
        ctx.add_usage(_llm_result(tokens_saved=120))
        before = ctx.usage_snapshot()

        ctx.add_usage(_llm_result(tokens_saved=None))

        assert (ctx.usage_snapshot() - before).tokens_saved is None

    def test_snapshot_reflects_accumulation(self, ctx: ExecutionContext) -> None:
        ctx.add_usage(_llm_result())
        assert ctx.usage_snapshot() == TokenUsage(
            input_tokens=1000,
            output_tokens=200,
            cache_read_tokens=50,
            cache_write_tokens=25,
            tokens_saved=None,
            cache_write_reported_calls=1,
        )

    def test_cache_write_reported_calls_stays_zero_when_never_reported(self, ctx: ExecutionContext) -> None:
        """A Codex-only call (no cache-creation figure at all) must not look like a confirmed zero."""
        ctx.add_usage(_llm_result(cache_creation_tokens=None))
        assert ctx.cache_write_tokens == 0
        assert ctx.usage_snapshot().cache_write_reported_calls == 0

    def test_reasoning_tokens_accumulate_when_reported(self, ctx: ExecutionContext) -> None:
        ctx.add_usage(_llm_result(reasoning_output_tokens=15))
        ctx.add_usage(_llm_result(reasoning_output_tokens=5))
        assert ctx.reasoning_tokens == 20
        assert ctx.usage_snapshot().reasoning_reported_calls == 2

    def test_reasoning_tokens_stay_unreported_when_absent(self, ctx: ExecutionContext) -> None:
        """Every non-Codex LLMResult leaves reasoning_output_tokens at its None default."""
        ctx.add_usage(_llm_result())
        assert ctx.reasoning_tokens == 0
        assert ctx.usage_snapshot().reasoning_reported_calls == 0


def _codex_result(**overrides: Any) -> LLMResult:
    """A result as _dispatch_to_runtime returns it from a model-ignoring runtime."""
    fields: dict[str, Any] = {
        "cost_usd": Decimal("0"),
        "cost_source": CostSource.UNKNOWN,
        "cache_creation_tokens": None,
        "runtime_name": "codex",
    }
    fields.update(overrides)
    return _llm_result(**fields)


class TestAddUsageRuntimeSplit:
    """DevelopStep on Codex feeds three results through add_usage() in one step:
    the /develop dispatch, the priced implementation-notes call, then a fix-loop
    dispatch. The provider CostRecord must describe only the priced call, and the
    runtime record every dispatch (PR #1169 review, thread on context.py add_usage)."""

    def test_runtime_result_does_not_overwrite_provider_cost_source(self, ctx: ExecutionContext) -> None:
        ctx.add_usage(_codex_result())
        ctx.add_usage(_llm_result(cost_source=CostSource.PRICED))
        ctx.add_usage(_codex_result())

        assert ctx.cost_source == CostSource.PRICED
        assert ctx.runtime_cost_source == CostSource.UNKNOWN

    def test_every_runtime_dispatch_accumulates_into_runtime_usage(self, ctx: ExecutionContext) -> None:
        ctx.add_usage(_codex_result(input_tokens=1000, output_tokens=500))
        ctx.add_usage(_llm_result(input_tokens=200, output_tokens=100, cost_source=CostSource.PRICED))
        ctx.add_usage(_codex_result(input_tokens=300, output_tokens=50))

        assert ctx.runtime_usage is not None
        assert (ctx.runtime_usage.input_tokens, ctx.runtime_usage.output_tokens) == (1300, 550)
        assert ctx.runtime_cost_usd == Decimal("0")
        # The step totals still count every call: StepResult.usage and the
        # budget checks read them.
        assert (ctx.input_tokens, ctx.output_tokens) == (1500, 650)
        assert ctx.cost_usd == Decimal("0.10")

    def test_estimated_runtime_spend_counts_against_the_budget(self, ctx: ExecutionContext) -> None:
        """Issue #1394: a metered Codex dispatch's estimate reaches ctx.cost_usd, which agent.max_budget reads."""
        ctx.config.agent.max_budget = 1.0
        ctx.add_usage(_llm_result(cost_usd=Decimal("0.10"), cost_source=CostSource.PRICED))
        ctx.add_usage(_codex_result(cost_usd=Decimal("0.95"), cost_source=CostSource.ESTIMATED))

        assert (ctx.runtime_cost_usd, ctx.runtime_cost_source) == (Decimal("0.95"), CostSource.ESTIMATED)
        # cost_source labels only the provider share (its own CostRecord); the runtime share carries its own label,
        # and the step total that sums both reads as an estimate. No single label is persisted beside cost_usd.
        assert ctx.cost_source == CostSource.PRICED
        assert combine_cost_sources(ctx.cost_source, ctx.runtime_cost_source) == CostSource.ESTIMATED
        assert ctx.cost_usd == Decimal("1.05")
        assert ctx.is_budget_exceeded

    def test_runtime_usage_stays_none_without_a_runtime_result(self, ctx: ExecutionContext) -> None:
        ctx.add_usage(_llm_result(cost_source=CostSource.PRICED))

        assert ctx.runtime_usage is None
        assert ctx.runtime_cost_source is None

    def test_provider_cost_source_does_not_depend_on_call_order(self, ctx: ExecutionContext) -> None:
        ctx.add_usage(_llm_result(cost_source=CostSource.UNKNOWN))
        ctx.add_usage(_llm_result(cost_source=CostSource.PRICED))

        assert ctx.cost_source == CostSource.UNKNOWN

    def test_runtime_cost_source_does_not_depend_on_call_order(self, ctx: ExecutionContext) -> None:
        """A dispatch with no terminal event (UNKNOWN) taints the whole runtime record,
        even when a later dispatch in the same step reports SUBSCRIPTION."""
        ctx.add_usage(_codex_result(cost_source=CostSource.UNKNOWN))
        ctx.add_usage(_codex_result(cost_source=CostSource.SUBSCRIPTION))

        assert ctx.runtime_cost_source == CostSource.UNKNOWN


class TestProviderModelBySpend:
    """``provider_model`` names the model that did most of a step attempt's provider-path work (issue #1735).

    The last result used to win, so DevelopStep's implementation-notes call on the extraction route relabelled
    a whole Opus or Sonnet session's CostRecord as Haiku.
    """

    def test_small_later_call_does_not_relabel_the_step(self, ctx: ExecutionContext) -> None:
        ctx.add_usage(_llm_result(model="claude-opus-5-5", cost_usd=Decimal("1.40"), output_tokens=5000))
        ctx.add_usage(_llm_result(model="claude-haiku-5-5", cost_usd=Decimal("0.01"), output_tokens=300))

        assert ctx.provider_model == "claude-opus-5-5"

    def test_label_does_not_depend_on_call_order(self, ctx: ExecutionContext) -> None:
        ctx.add_usage(_llm_result(model="claude-haiku-5-5", cost_usd=Decimal("0.01")))
        ctx.add_usage(_llm_result(model="claude-opus-5-5", cost_usd=Decimal("1.40")))

        assert ctx.provider_model == "claude-opus-5-5"

    def test_cost_is_summed_per_model_before_comparing(self, ctx: ExecutionContext) -> None:
        ctx.add_usage(_llm_result(model="claude-sonnet-5-5", cost_usd=Decimal("0.30")))
        ctx.add_usage(_llm_result(model="claude-opus-5-5", cost_usd=Decimal("0.50")))
        ctx.add_usage(_llm_result(model="claude-sonnet-5-5", cost_usd=Decimal("0.30")))

        assert ctx.provider_model == "claude-sonnet-5-5"

    def test_single_call_keeps_its_model(self, ctx: ExecutionContext) -> None:
        ctx.add_usage(_llm_result(model="claude-sonnet-5-5"))

        assert ctx.provider_model == "claude-sonnet-5-5"

    def test_result_without_a_model_changes_nothing(self, ctx: ExecutionContext) -> None:
        ctx.add_usage(_llm_result(model=""))
        assert ctx.provider_model is None

        ctx.add_usage(_llm_result(model="claude-sonnet-5-5", cost_usd=Decimal("0.02")))
        ctx.add_usage(_llm_result(model="", cost_usd=Decimal("9")))

        assert ctx.provider_model == "claude-sonnet-5-5"

    def test_unpriced_calls_fall_back_to_output_tokens_then_first_seen(self, ctx: ExecutionContext) -> None:
        ctx.add_usage(_llm_result(model="model-a", cost_usd=Decimal("0"), output_tokens=10))
        ctx.add_usage(_llm_result(model="model-b", cost_usd=Decimal("0"), output_tokens=900))
        assert ctx.provider_model == "model-b"

        ctx.add_usage(_llm_result(model="model-a", cost_usd=Decimal("0"), output_tokens=890))
        assert ctx.provider_model == "model-a"

    def test_runtime_tagged_result_does_not_touch_the_provider_label(self, ctx: ExecutionContext) -> None:
        ctx.add_usage(_llm_result(model="claude-haiku-5-5", cost_usd=Decimal("0.01")))
        ctx.add_usage(_llm_result(model="gpt-6.2-astra", cost_usd=Decimal("5"), runtime_name="codex"))

        assert ctx.provider_model == "claude-haiku-5-5"
        assert "gpt-6.2-astra" not in ctx.provider_model_spend


class TestStreamedUsageEstimate:
    """Usage an assistant message reports mid-stream, and the estimate built from it (issue #1735)."""

    def test_assistant_event_usage_is_read(self) -> None:
        usage = claude_assistant_usage(
            {
                "type": "assistant",
                "message": {
                    "id": "msg_1",
                    "model": "claude-opus-5-5",
                    "usage": {
                        "input_tokens": 3,
                        "output_tokens": 40,
                        "cache_read_input_tokens": 5000,
                        "cache_creation_input_tokens": 70,
                    },
                },
            }
        )

        assert usage == StreamUsage("msg_1", "claude-opus-5-5", 3, 40, 5000, 70)

    @pytest.mark.parametrize(
        "message",
        [
            None,
            "text",
            {"id": "msg_1", "model": "m"},
            {"id": "msg_1", "model": "m", "usage": "n/a"},
            {"model": "m", "usage": {"output_tokens": 4}},
            {"id": "", "model": "m", "usage": {"output_tokens": 4}},
            {"id": 7, "model": "m", "usage": {"output_tokens": 4}},
        ],
    )
    def test_event_that_cannot_be_attributed_reports_no_usage(self, message: object) -> None:
        assert claude_assistant_usage({"type": "assistant", "message": message}) is None

    def test_malformed_counts_are_zero_and_a_missing_model_is_empty(self) -> None:
        malformed = {"input_tokens": True, "output_tokens": -4, "cache_read_input_tokens": "9"}
        usage = claude_assistant_usage({"message": {"id": "msg_1", "usage": malformed}})

        assert usage == StreamUsage("msg_1", "")

    def test_estimate_prices_the_tokens_and_is_marked_estimated(self) -> None:
        results = estimate_streamed_usage(
            [
                StreamUsage("msg_1", "claude-opus-5-5", 10, 500, 20000, 300),
                StreamUsage("msg_2", "claude-opus-5-5", 5, 700, 40000, 0),
            ]
        )

        expected = sum(
            (
                compute_model_cost("claude-opus-5-5", 10, 500, 20000, 300)[0],
                compute_model_cost("claude-opus-5-5", 5, 700, 40000, 0)[0],
            ),
            Decimal("0"),
        )
        assert expected > 0
        assert len(results) == 1
        result = results[0]
        assert result.cost_usd == expected
        assert result.cost_source == CostSource.ESTIMATED
        assert result.model == "claude-opus-5-5"
        assert (result.input_tokens, result.output_tokens) == (15, 1200)
        assert (result.cache_read_tokens, result.cache_creation_tokens) == (60000, 300)
        assert result.num_turns is None

    def test_cache_writes_stay_unreported_when_no_message_reported_them(self) -> None:
        """NULL means "not reported": a stream with no cache-write field must not become a reported zero."""
        unreported = estimate_streamed_usage([StreamUsage("msg_1", "claude-opus-5-5", 10, 500, 20000)])
        mixed = estimate_streamed_usage(
            [
                StreamUsage("msg_1", "claude-opus-5-5", 10, 500, 20000),
                StreamUsage("msg_2", "claude-opus-5-5", 10, 500, 20000, 300),
            ]
        )

        assert unreported[0].cache_creation_tokens is None
        assert mixed[0].cache_creation_tokens == 300

    def test_each_message_is_priced_on_its_own_prompt_length(self) -> None:
        """Two prompts under a tier threshold are not one prompt over it (CodeRabbit, PR #1741)."""
        usages = [
            StreamUsage("msg_1", "claude-haiku-5-5", 60_000, 10, 0, 0),
            StreamUsage("msg_2", "claude-haiku-5-5", 60_000, 10, 0, 0),
        ]

        results = estimate_streamed_usage(usages)

        per_message = compute_model_cost("claude-haiku-5-5", 60_000, 10, 0, 0)[0]
        assert len(results) == 1
        assert results[0].cost_usd == per_message * 2
        assert results[0].input_tokens == 120_000

    def test_estimate_keeps_one_result_per_model_most_expensive_first(self) -> None:
        results = estimate_streamed_usage(
            [
                StreamUsage("msg_1", "claude-haiku-5-5", 10, 50, 0, 0),
                StreamUsage("msg_2", "claude-opus-5-5", 10, 5000, 0, 0),
            ]
        )

        assert [result.model for result in results] == ["claude-opus-5-5", "claude-haiku-5-5"]
        assert all(result.cost_source == CostSource.ESTIMATED for result in results)
        assert results[0].cost_usd == compute_model_cost("claude-opus-5-5", 10, 5000, 0, 0)[0]
        assert results[1].cost_usd == compute_model_cost("claude-haiku-5-5", 10, 50, 0, 0)[0]

    def test_unknown_model_is_unknown_not_a_priced_zero(self) -> None:
        results = estimate_streamed_usage([StreamUsage("msg_1", "model-nobody-prices", 10, 500, 0, 0)])

        assert len(results) == 1
        assert results[0].cost_usd == Decimal("0")
        assert results[0].cost_source == CostSource.UNKNOWN
        assert results[0].output_tokens == 500

    def test_one_unpriced_model_keeps_the_priced_share_and_stays_unknown_on_its_own(self) -> None:
        results = estimate_streamed_usage(
            [
                StreamUsage("msg_1", "claude-opus-5-5", 10, 500, 0, 0),
                StreamUsage("msg_2", "", 10, 500, 0, 0),
            ]
        )

        assert [(result.model, result.cost_source) for result in results] == [
            ("claude-opus-5-5", CostSource.ESTIMATED),
            ("", CostSource.UNKNOWN),
        ]
        assert results[0].cost_usd > 0

    @pytest.mark.parametrize("usages", [[], [StreamUsage("msg_1", "claude-opus-5-5")]])
    def test_no_tokens_means_no_estimate(self, usages: list[StreamUsage]) -> None:
        assert estimate_streamed_usage(usages) == []


class _SpendingStep(BaseStep):
    name = "develop"

    async def execute(self, ctx: ExecutionContext) -> StepResult:
        ctx.add_usage(_llm_result())
        return StepResult(success=True, summary="done", cost_usd=Decimal("0.10"))

    async def validate_output(self, ctx: ExecutionContext) -> GateCheckResult:
        return GateCheckResult(passed=True)


class _RaisingStep(BaseStep):
    name = "develop"

    async def execute(self, ctx: ExecutionContext) -> StepResult:
        ctx.add_usage(_llm_result())
        raise RuntimeError("boom")

    async def validate_output(self, ctx: ExecutionContext) -> GateCheckResult:
        return GateCheckResult(passed=True)


class TestEngineAttribution:
    @pytest.mark.asyncio
    async def test_usage_attached_on_success(self, ctx: ExecutionContext) -> None:
        step = _SpendingStep()
        engine = WorkflowEngine(steps=[step], ctx=ctx)

        result = await engine._run_step_with_timeout(step)

        assert result.usage is not None
        assert result.usage.input_tokens == 1000
        assert result.usage.output_tokens == 200

    @pytest.mark.asyncio
    async def test_usage_attached_when_step_raises(self, ctx: ExecutionContext) -> None:
        """Tokens burned before a crash are still billed, so they must be attributed."""
        step = _RaisingStep()
        engine = WorkflowEngine(steps=[step], ctx=ctx)

        result = await engine._run_step_with_timeout(step)

        assert result.success is False
        assert result.usage is not None
        assert result.usage.input_tokens == 1000

    @pytest.mark.asyncio
    async def test_failure_result_carries_accrued_cost(self, ctx: ExecutionContext) -> None:
        """Without cost on the synthetic result, _update_step_execution writes no CostRecord."""
        step = _RaisingStep()
        engine = WorkflowEngine(steps=[step], ctx=ctx)

        result = await engine._run_step_with_timeout(step)

        assert result.cost_usd == Decimal("0.10")

    @pytest.mark.asyncio
    async def test_step_that_returns_no_cost_takes_the_context_delta(self, ctx: ExecutionContext) -> None:
        """CommitStep's shape: ctx.add_usage() for its call, then a StepResult with no cost (issue #1396)."""

        class _UnpricedReturnStep(_SpendingStep):
            async def execute(self, ctx: ExecutionContext) -> StepResult:
                ctx.add_usage(_llm_result(cost_usd=Decimal("0.0014")))
                return StepResult(success=True, summary="done")

        step = _UnpricedReturnStep()
        result = await WorkflowEngine(steps=[step], ctx=ctx)._run_step_with_timeout(step)

        assert result.cost_usd == Decimal("0.0014")

    @pytest.mark.asyncio
    async def test_result_cost_below_the_context_delta_is_raised_to_it(self, ctx: ExecutionContext) -> None:
        """A partial result that omits a priced failed fix attempt must not understate the step's spend."""

        class _PartialCostStep(_SpendingStep):
            async def execute(self, ctx: ExecutionContext) -> StepResult:
                ctx.add_usage(_llm_result(cost_usd=Decimal("0.01")))
                ctx.add_usage(_llm_result(cost_usd=Decimal("0.02")))
                return StepResult(success=True, summary="done", cost_usd=Decimal("0.01"))

        step = _PartialCostStep()
        result = await WorkflowEngine(steps=[step], ctx=ctx)._run_step_with_timeout(step)

        assert result.cost_usd == Decimal("0.03")

    @pytest.mark.asyncio
    async def test_provider_model_is_reset_before_each_attempt(self, ctx: ExecutionContext) -> None:
        ctx.provider_model = "openai/gpt-6.1-sol"

        class _SilentStep(_SpendingStep):
            async def execute(self, ctx: ExecutionContext) -> StepResult:
                return StepResult(success=True, summary="done")

        step = _SilentStep()
        await WorkflowEngine(steps=[step], ctx=ctx)._run_step_with_timeout(step)

        assert ctx.provider_model is None

    @pytest.mark.asyncio
    async def test_provider_model_spend_is_reset_before_each_attempt(self, ctx: ExecutionContext) -> None:
        """A cheap call in this attempt must not lose the label to an earlier attempt's larger spend."""
        ctx.add_usage(_llm_result(model="claude-opus-5-5", cost_usd=Decimal("5")))

        class _HaikuStep(_SpendingStep):
            async def execute(self, ctx: ExecutionContext) -> StepResult:
                ctx.add_usage(_llm_result(model="claude-haiku-5-5", cost_usd=Decimal("0.01")))
                return StepResult(success=True, summary="done")

        step = _HaikuStep()
        await WorkflowEngine(steps=[step], ctx=ctx)._run_step_with_timeout(step)

        assert ctx.provider_model == "claude-haiku-5-5"
        assert list(ctx.provider_model_spend) == ["claude-haiku-5-5"]

    @pytest.mark.asyncio
    async def test_delta_excludes_spend_from_earlier_steps(self, ctx: ExecutionContext) -> None:
        """Per-step attribution must not re-count what earlier steps already spent."""
        ctx.add_usage(_llm_result())
        step = _SpendingStep()
        engine = WorkflowEngine(steps=[step], ctx=ctx)

        result = await engine._run_step_with_timeout(step)

        assert result.usage is not None
        assert result.usage.input_tokens == 1000
        assert ctx.input_tokens == 2000


@pytest.mark.usefixtures("reset_db_rows")
class TestCostRecordWrite:
    async def _engine_with_run(self, ctx: ExecutionContext) -> WorkflowEngine:
        """StepExecution.task_run_id is NOT NULL, so a real TaskRun is required."""
        from sova.db.models import TaskRun
        from sova.db.session import get_session

        async with await get_session() as session:
            run = TaskRun(issue_number="123", role="developer", status="in_progress")
            session.add(run)
            await session.commit()
            await session.refresh(run)
            run_id = run.id

        engine = WorkflowEngine(steps=[], ctx=ctx)
        engine._task_run_id = run_id
        return engine

    async def test_step_tokens_reach_the_cost_record(self, ctx: ExecutionContext) -> None:
        """End-to-end: a step's usage delta lands in the CostRecord token columns."""
        from sqlalchemy import select

        from sova.db.models import CostRecord
        from sova.db.session import get_session

        engine = await self._engine_with_run(ctx)
        step_exec_id = await engine._create_step_execution("develop")
        result = StepResult(
            success=True,
            summary="done",
            cost_usd=Decimal("0.10"),
            usage=TokenUsage(
                input_tokens=1000,
                output_tokens=200,
                cache_read_tokens=50,
                cache_write_tokens=25,
                cache_write_reported_calls=1,
            ),
        )

        await engine._update_step_execution(step_exec_id, result, elapsed_ms=1234)

        async with await get_session() as session:
            rows = (await session.execute(select(CostRecord))).scalars().all()

        assert len(rows) == 1
        assert rows[0].phase == "develop"
        assert rows[0].input_tokens == 1000
        assert rows[0].output_tokens == 200
        assert rows[0].cache_read_tokens == 50
        assert rows[0].cache_write_tokens == 25
        assert rows[0].cache_tokens == 75
        assert rows[0].tokens_saved is None
        assert rows[0].pre_compression_input_tokens is None

    async def test_pre_compression_input_tokens_derived_when_compression_ran(self, ctx: ExecutionContext) -> None:
        """pre_compression_input_tokens is the compressed input plus what compression saved."""
        from sqlalchemy import select

        from sova.db.models import CostRecord
        from sova.db.session import get_session

        engine = await self._engine_with_run(ctx)
        step_exec_id = await engine._create_step_execution("develop")
        result = StepResult(
            success=True,
            summary="done",
            cost_usd=Decimal("0.10"),
            usage=TokenUsage(input_tokens=1000, tokens_saved=120, compressed_calls=1),
        )

        await engine._update_step_execution(step_exec_id, result, elapsed_ms=1234)

        async with await get_session() as session:
            rows = (await session.execute(select(CostRecord))).scalars().all()

        assert rows[0].tokens_saved == 120
        assert rows[0].pre_compression_input_tokens == 1120

    async def test_failed_step_still_persists_its_spend(self, ctx: ExecutionContext) -> None:
        """A step that spent money and then failed must not vanish from cost records."""
        from sqlalchemy import select

        from sova.db.models import CostRecord
        from sova.db.session import get_session

        engine = await self._engine_with_run(ctx)
        step_exec_id = await engine._create_step_execution("develop")
        result = StepResult(
            success=False,
            summary="Exception in develop",
            error="boom",
            cost_usd=Decimal("0.10"),
            usage=TokenUsage(input_tokens=1000, output_tokens=200),
        )

        await engine._update_step_execution(step_exec_id, result, elapsed_ms=10)

        async with await get_session() as session:
            rows = (await session.execute(select(CostRecord))).scalars().all()

        assert len(rows) == 1
        assert rows[0].input_tokens == 1000
        assert rows[0].cost_usd == Decimal("0.10")

    async def test_cache_write_tokens_null_when_never_reported(self, ctx: ExecutionContext) -> None:
        """A Codex-only step (no cache-creation figure at all) must persist NULL, not a fabricated 0."""
        from sqlalchemy import select

        from sova.db.models import CostRecord
        from sova.db.session import get_session

        engine = await self._engine_with_run(ctx)
        step_exec_id = await engine._create_step_execution("develop")
        result = StepResult(
            success=True,
            summary="done",
            cost_usd=Decimal("0"),
            usage=TokenUsage(input_tokens=1000, output_tokens=200, cache_read_tokens=50),
        )

        await engine._update_step_execution(step_exec_id, result, elapsed_ms=1234)

        async with await get_session() as session:
            rows = (await session.execute(select(CostRecord))).scalars().all()

        assert len(rows) == 1
        assert rows[0].cache_write_tokens is None
        assert rows[0].reasoning_tokens is None

    async def test_reasoning_tokens_persist_when_reported(self, ctx: ExecutionContext) -> None:
        from sqlalchemy import select

        from sova.db.models import CostRecord
        from sova.db.session import get_session

        engine = await self._engine_with_run(ctx)
        step_exec_id = await engine._create_step_execution("develop")
        result = StepResult(
            success=True,
            summary="done",
            cost_usd=Decimal("0"),
            usage=TokenUsage(input_tokens=1000, output_tokens=200, reasoning_tokens=40, reasoning_reported_calls=1),
        )

        await engine._update_step_execution(step_exec_id, result, elapsed_ms=1234)

        async with await get_session() as session:
            rows = (await session.execute(select(CostRecord))).scalars().all()

        assert rows[0].reasoning_tokens == 40

    async def test_missing_usage_writes_zeros_not_a_crash(self, ctx: ExecutionContext) -> None:
        """A step that made no LLM call still records cost, with zeroed token columns."""
        from sqlalchemy import select

        from sova.db.models import CostRecord
        from sova.db.session import get_session

        engine = await self._engine_with_run(ctx)
        step_exec_id = await engine._create_step_execution("commit")
        result = StepResult(success=True, summary="done", cost_usd=Decimal("0.01"))

        await engine._update_step_execution(step_exec_id, result, elapsed_ms=10)

        async with await get_session() as session:
            rows = (await session.execute(select(CostRecord))).scalars().all()

        assert len(rows) == 1
        assert rows[0].input_tokens == 0
        assert rows[0].tokens_saved is None

    async def _provider_rows(self, engine: WorkflowEngine, phase: str, result: StepResult) -> list:
        from sqlalchemy import select

        from sova.db.models import CostRecord
        from sova.db.session import get_session

        step_exec_id = await engine._create_step_execution(phase)
        await engine._update_step_execution(step_exec_id, result, elapsed_ms=10)
        async with await get_session() as session:
            return list((await session.execute(select(CostRecord))).scalars().all())

    async def test_provider_share_is_labelled_with_the_model_the_provider_reported(self, ctx: ExecutionContext) -> None:
        """The researcher's spec call has no resolved model; it used to be stored as "claude" (issue #1396)."""
        engine = await self._engine_with_run(ctx)
        ctx.resolved_model = None
        usage_before = ctx.usage_snapshot()
        ctx.add_usage(_llm_result(model="openai/gpt-6.1-sol", cost_source=CostSource.PRICED))
        result = StepResult(success=True, summary="done", cost_usd=Decimal("0.10"))
        result.usage = ctx.usage_snapshot() - usage_before

        rows = await self._provider_rows(engine, "spec", result)

        assert [(row.model, row.cost_source) for row in rows] == [("openai/gpt-6.1-sol", "priced")]

    async def test_reported_model_outranks_the_resolved_model(self, ctx: ExecutionContext) -> None:
        engine = await self._engine_with_run(ctx)
        ctx.resolved_model = "openai/gpt-6.1-sol"
        ctx.add_usage(_llm_result(model="gpt-6.1-sol-2026-10-01"))
        result = StepResult(success=True, summary="done", cost_usd=Decimal("0.10"), usage=TokenUsage(input_tokens=1))

        rows = await self._provider_rows(engine, "create_pr", result)

        assert rows[0].model == "gpt-6.1-sol-2026-10-01"

    async def test_unlabelled_provider_share_falls_back_to_unknown(self, ctx: ExecutionContext) -> None:
        engine = await self._engine_with_run(ctx)
        ctx.resolved_model = None
        ctx.provider_model = None
        result = StepResult(success=True, summary="done", cost_usd=Decimal("0.01"), usage=TokenUsage(input_tokens=5))

        rows = await self._provider_rows(engine, "commit", result)

        assert rows[0].model == "unknown"

    async def test_commit_step_records_the_cost_of_its_subject_call(self, ctx: ExecutionContext) -> None:
        """The real CommitStep, git and the LLM mocked: no more tokens with a priced $0 (issue #1396)."""
        from sova.core.steps.commit import CommitStep

        engine = await self._engine_with_run(ctx)
        ctx.resolved_model = None
        subject = LLMResult(
            text="fix(core): handle the empty case",
            model="openai/gpt-6.1-sol",
            cost_usd=Decimal("0.0014"),
            cost_source=CostSource.PRICED,
            input_tokens=336,
            output_tokens=74,
        )
        step = CommitStep()
        with (
            patch("sova.core.steps.commit.run") as mock_run,
            patch("sova.core.steps.commit.git_ops.commit", new_callable=AsyncMock),
            patch("sova.core.steps.commit.invoke", new_callable=AsyncMock, return_value=subject),
        ):
            mock_run.side_effect = [
                MagicMock(success=True, stdout=" sova/core/a.py | 2 +-\n"),
                MagicMock(success=True, stdout=""),
                MagicMock(success=True, stdout="sova/core/a.py\0"),
                MagicMock(success=True, stdout=""),
                MagicMock(success=True, stdout=""),
                MagicMock(success=True, stdout=""),
            ]
            result = await engine._run_step_with_timeout(step)

        assert result.success, result.error
        rows = await self._provider_rows(engine, "commit", result)

        assert [(r.model, r.cost_usd, r.cost_source, r.input_tokens) for r in rows] == [
            ("openai/gpt-6.1-sol", Decimal("0.0014"), "priced", 336)
        ]
        assert not [r for r in rows if r.input_tokens and r.cost_usd == 0 and r.cost_source == "priced"]


class TestNumTurnsParsing:
    """build_claude_cli_result() keeps the CLI's own turn count (issue #1336)."""

    def test_num_turns_read_from_result_event(self) -> None:
        from sova.llm.models import build_claude_cli_result

        assert build_claude_cli_result({"num_turns": 52}).num_turns == 52

    @pytest.mark.parametrize("raw", [None, "52", 52.0, True, -1])
    def test_absent_or_non_integer_num_turns_is_none(self, raw: object) -> None:
        """None means "not reported", never zero: a bool, a string, a float or a negative is not a turn count."""
        from sova.llm.models import build_claude_cli_result

        data = {} if raw is None else {"num_turns": raw}
        assert build_claude_cli_result(data).num_turns is None

    def test_accumulated_results_sum_turns_and_keep_none_only_when_both_unreported(self) -> None:
        from sova.llm.models import accumulate_llm_result

        assert accumulate_llm_result(_llm_result(num_turns=3), _llm_result(num_turns=4)).num_turns == 7
        assert accumulate_llm_result(_llm_result(num_turns=3), _llm_result()).num_turns == 3
        assert accumulate_llm_result(_llm_result(), _llm_result()).num_turns is None


class TestPrimaryModelParsing:
    """build_claude_cli_result() records the model that did the work, not the CLI's own Haiku side calls."""

    def test_costliest_model_wins_over_first_listed(self) -> None:
        """The CLI lists its Haiku side calls first: a Sonnet session must not be recorded as Haiku."""
        from sova.llm.models import build_claude_cli_result

        data = {
            "modelUsage": {
                "claude-haiku-5-5": {"outputTokens": 17, "costUSD": 0.000127},
                "claude-sonnet-5-5": {"outputTokens": 78, "costUSD": 0.0624},
            }
        }
        assert build_claude_cli_result(data).model == "claude-sonnet-5-5"

    def test_output_tokens_break_a_cost_tie(self) -> None:
        from sova.llm.models import build_claude_cli_result

        data = {"modelUsage": {"a": {"outputTokens": 1}, "b": {"outputTokens": 9}}}
        assert build_claude_cli_result(data).model == "b"

    def test_malformed_entries_fall_back_to_listing_order(self) -> None:
        """A non-dict entry or a non-numeric field counts as zero, so the first listed model wins the tie."""
        from sova.llm.models import build_claude_cli_result

        data = {"modelUsage": {"first": "junk", "second": {"costUSD": "1.0", "outputTokens": True}}}
        assert build_claude_cli_result(data).model == "first"


class TestTurnCounters:
    def test_add_usage_counts_turns_and_reporting_calls(self, ctx: ExecutionContext) -> None:
        ctx.add_usage(_llm_result(num_turns=5))
        ctx.add_usage(_llm_result())  # a provider that reports no turns (Codex)
        ctx.add_usage(_llm_result(num_turns=2))

        snapshot = ctx.usage_snapshot()
        assert snapshot.turns == 7
        assert snapshot.turns_reported_calls == 2

    def test_delta_and_sum_carry_turns(self) -> None:
        after = TokenUsage(turns=9, turns_reported_calls=3)
        before = TokenUsage(turns=4, turns_reported_calls=1)

        assert (after - before) == TokenUsage(turns=5, turns_reported_calls=2)
        assert (before + before) == TokenUsage(turns=8, turns_reported_calls=2)

    def test_routed_spend_bucket_carries_turns(self, ctx: ExecutionContext) -> None:
        ctx.add_usage(
            _llm_result(model="cheap", routed_task_type_model="cheap", num_turns=3),
            routed_reason="task_type:fix",
        )

        assert ctx.routed_spend["cheap"].usage.turns == 3
        assert ctx.routed_spend["cheap"].usage.turns_reported_calls == 1


@pytest.mark.usefixtures("reset_db_rows")
class TestNumTurnsCostRecord:
    async def _engine_with_run(self, ctx: ExecutionContext) -> WorkflowEngine:
        from sova.db.models import TaskRun
        from sova.db.session import get_session

        async with await get_session() as session:
            run = TaskRun(issue_number="123", role="developer", status="in_progress")
            session.add(run)
            await session.commit()
            await session.refresh(run)
            run_id = run.id

        engine = WorkflowEngine(steps=[], ctx=ctx)
        engine._task_run_id = run_id
        return engine

    async def _step_records(self, ctx: ExecutionContext, usage: TokenUsage) -> list:
        from sqlalchemy import select

        from sova.db.models import CostRecord
        from sova.db.session import get_session

        engine = await self._engine_with_run(ctx)
        step_exec_id = await engine._create_step_execution("develop")
        result = StepResult(success=True, summary="done", cost_usd=Decimal("0.10"), usage=usage)
        await engine._update_step_execution(step_exec_id, result, elapsed_ms=10)

        async with await get_session() as session:
            return list((await session.execute(select(CostRecord))).scalars().all())

    async def test_step_turns_reach_the_cost_record(self, ctx: ExecutionContext) -> None:
        rows = await self._step_records(ctx, TokenUsage(input_tokens=1000, turns=12, turns_reported_calls=2))

        assert len(rows) == 1
        assert rows[0].num_turns == 12

    async def test_turns_null_when_no_call_reported_them(self, ctx: ExecutionContext) -> None:
        """NULL means not reported (Codex, legacy rows), never zero."""
        rows = await self._step_records(ctx, TokenUsage(input_tokens=1000))

        assert rows[0].num_turns is None

    async def test_a_share_reporting_only_turns_is_still_recorded(self, ctx: ExecutionContext) -> None:
        """The provider-record gate counts reported turns, so a zero-cost, zero-token share keeps its turn count."""
        from sqlalchemy import select

        from sova.db.models import CostRecord
        from sova.db.session import get_session

        engine = await self._engine_with_run(ctx)
        step_exec_id = await engine._create_step_execution("develop")
        result = StepResult(
            success=True, summary="done", cost_usd=Decimal("0"), usage=TokenUsage(turns=3, turns_reported_calls=1)
        )
        await engine._update_step_execution(step_exec_id, result, elapsed_ms=10)

        async with await get_session() as session:
            rows = list((await session.execute(select(CostRecord))).scalars().all())

        assert [row.num_turns for row in rows] == [3]

    async def test_record_cost_writes_num_turns(self) -> None:
        """Direct-call roles (triage) record through record_cost(), which carries the turn count too."""
        from sova.llm.cost import record_cost

        record = await record_cost(_llm_result(num_turns=4), phase="triage", issue="123")
        unreported = await record_cost(_llm_result(), phase="triage", issue="123")

        assert record.num_turns == 4
        assert unreported.num_turns is None


def _assistant(message_id: str, *, usage: dict | None = None, command: str | None = None, text: str = "") -> dict:
    """One stream-json assistant event: the CLI repeats a message across one event per content block."""
    block: dict = {"type": "text", "text": text}
    if command is not None:
        block = {"type": "tool_use", "name": "Bash", "input": {"command": command}}
    message: dict = {"id": message_id, "content": [block]}
    if usage is not None:
        message["usage"] = usage
    return {"type": "assistant", "message": message}


def _usage(input_tokens: int, cache_read: int, cache_write: int) -> dict:
    return {
        "input_tokens": input_tokens,
        "cache_read_input_tokens": cache_read,
        "cache_creation_input_tokens": cache_write,
        "output_tokens": 1,
    }


class _FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


class TestPhaseTally:
    def test_turns_before_the_first_marker_go_to_unmarked(self) -> None:
        from sova.llm.phase_usage import PhaseTally

        tally = PhaseTally(started_at=100.0, clock=_FakeClock())
        tally.observe(_assistant("m1", usage=_usage(2, 100, 10)))

        assert tally.snapshot() == [
            {
                "phase": "unmarked",
                "model_calls": 1,
                "input_tokens": 2,
                "cache_read_tokens": 100,
                "cache_write_tokens": 10,
                "context_tokens": 112,
                "duration_ms": 0,
            }
        ]

    def test_a_repeated_message_id_is_one_model_call_counted_in_the_phase_of_its_first_event(self) -> None:
        """The marker's own message started in the old phase; the switch applies from the next message."""
        from sova.llm.phase_usage import PhaseTally

        clock = _FakeClock()
        tally = PhaseTally(started_at=100.0, clock=clock)
        tally.observe(_assistant("m1", usage=_usage(1, 50, 5), text="thinking"))
        clock.now = 102.5
        tally.observe(_assistant("m1", usage=_usage(1, 50, 5), command='echo "::sova-phase::ci-wait"\ngh pr checks 1'))
        clock.now = 104.0
        tally.observe(_assistant("m2", usage=_usage(1, 60, 0)))

        phases = {p["phase"]: p for p in tally.snapshot()}
        assert phases["unmarked"]["model_calls"] == 1
        assert phases["unmarked"]["context_tokens"] == 56
        assert phases["unmarked"]["duration_ms"] == 2500
        assert phases["ci-wait"]["model_calls"] == 1
        assert phases["ci-wait"]["context_tokens"] == 61
        assert phases["ci-wait"]["duration_ms"] == 1500

    def test_a_phase_entered_twice_accumulates_into_one_entry_in_first_seen_order(self) -> None:
        from sova.llm.phase_usage import PhaseTally

        tally = PhaseTally(started_at=100.0, clock=_FakeClock())
        for i, marker in enumerate(["fix", "ci-wait", "fix"]):
            tally.observe(_assistant(f"marker-{i}", usage=_usage(1, 1, 0), command=f"echo '::sova-phase::{marker}'"))
            tally.observe(_assistant(f"work-{i}", usage=_usage(1, 1, 0)))

        snapshot = tally.snapshot()
        assert [p["phase"] for p in snapshot] == ["unmarked", "fix", "ci-wait"]
        assert [p["model_calls"] for p in snapshot] == [1, 3, 2]

    @pytest.mark.parametrize(
        "command",
        [
            "grep -n '::sova-phase::ci-wait' integrate-pr.md",  # a command that mentions the marker
            'echo "the marker looks like ::sova-phase::ci-wait"',  # prose, not a standalone marker
            'echo "::sova-phase::Bad_Name"',  # not a valid phase name
        ],
    )
    def test_only_a_standalone_marker_line_switches_the_phase(self, command: str) -> None:
        from sova.llm.phase_usage import PhaseTally

        tally = PhaseTally(started_at=100.0, clock=_FakeClock())
        tally.observe(_assistant("m1", usage=_usage(1, 1, 0), command=command))
        tally.observe(_assistant("m2", usage=_usage(1, 1, 0)))

        assert [p["phase"] for p in tally.snapshot()] == ["unmarked"]

    def test_the_last_marker_in_one_command_wins(self) -> None:
        """An agent that merges two phase blocks into one Bash call lands in the later phase."""
        from sova.llm.phase_usage import PhaseTally

        tally = PhaseTally(started_at=100.0, clock=_FakeClock())
        merged = 'echo "::sova-phase::fix"\ngit status\necho "::sova-phase::squash-rebase"'
        tally.observe(_assistant("m1", usage=_usage(1, 1, 0), command=merged))
        tally.observe(_assistant("m2", usage=_usage(1, 1, 0)))

        snapshot = tally.snapshot()
        assert snapshot[-1]["phase"] == "squash-rebase"
        assert snapshot[-1]["model_calls"] == 1

    @pytest.mark.parametrize(
        ("command", "phase"),
        [
            # The forms the first live runs used (3036, 3039): the marker chained with the phase's first command.
            ('echo "::sova-phase::fix"; sed -n 100,175p sova/cli/app.py', "fix"),
            ("echo '::sova-phase::identify' && gh pr view 1370 --json number", "identify"),
            ('cd /tmp/wt && echo "::sova-phase::push-ci-wait"', "push-ci-wait"),
            ("git fetch origin; echo ::sova-phase::squash-rebase; git log -1", "squash-rebase"),
            ('echo "::sova-phase::merge" || true', "merge"),
        ],
    )
    def test_a_marker_chained_with_other_commands_switches_the_phase(self, command: str, phase: str) -> None:
        from sova.llm.phase_usage import PhaseTally

        tally = PhaseTally(started_at=100.0, clock=_FakeClock())
        tally.observe(_assistant("m1", usage=_usage(1, 1, 0), command=command))
        tally.observe(_assistant("m2", usage=_usage(1, 1, 0)))

        assert tally.snapshot()[-1]["phase"] == phase

    def test_the_chained_marker_sequence_of_run_3036(self) -> None:
        """Run 3036 (command:address-pr) printed all four markers chained with other work; all four must land."""
        from sova.llm.phase_usage import PhaseTally

        commands = [  # the marker lines as run 3036 sent them, each followed by one working call
            'echo "::sova-phase::fix"; sed -n 100,175p sova/cli/app.py',
            'echo "::sova-phase::squash-rebase"; git fetch origin || exit 1',
            'echo "::sova-phase::push-ci-wait"; PRIMARY_ROOT=$(dirname "$(git rev-parse --git-common-dir)")',
            'echo "::sova-phase::threads-summary"; SHA=$(git rev-parse --short HEAD)',
        ]
        tally = PhaseTally(started_at=100.0, clock=_FakeClock())
        tally.observe(_assistant("setup", usage=_usage(1, 1, 0)))
        for i, command in enumerate(commands):
            tally.observe(_assistant(f"marker-{i}", usage=_usage(1, 1, 0), command=command))
            tally.observe(_assistant(f"work-{i}", usage=_usage(1, 1, 0)))

        snapshot = tally.snapshot()
        assert [p["phase"] for p in snapshot] == ["unmarked", "fix", "squash-rebase", "push-ci-wait", "threads-summary"]
        assert [p["model_calls"] for p in snapshot] == [2, 2, 2, 2, 1]

    @pytest.mark.parametrize(
        "command",
        [
            "git log --grep='::sova-phase::fix'; echo done",  # the marker as an argument, not an echo
            'echo done; echo "phase ::sova-phase::fix"',  # prose before the marker inside the echo
            'echo "::sova-phase::fix" | tee out.txt',  # piped into another command: not a standalone marker
            'echo "::sova-phase::fix"x; true',  # trailing text glued to the marker
        ],
    )
    def test_a_chained_look_alike_does_not_switch_the_phase(self, command: str) -> None:
        from sova.llm.phase_usage import PhaseTally

        tally = PhaseTally(started_at=100.0, clock=_FakeClock())
        tally.observe(_assistant("m1", usage=_usage(1, 1, 0), command=command))
        tally.observe(_assistant("m2", usage=_usage(1, 1, 0)))

        assert [p["phase"] for p in tally.snapshot()] == ["unmarked"]

    def test_a_marker_from_a_non_bash_tool_is_ignored(self) -> None:
        from sova.llm.phase_usage import PhaseTally

        tally = PhaseTally(started_at=100.0, clock=_FakeClock())
        event = _assistant("m1", usage=_usage(1, 1, 0))
        event["message"]["content"] = [
            {"type": "tool_use", "name": "Write", "input": {"command": 'echo "::sova-phase::fix"'}}
        ]
        tally.observe(event)
        tally.observe(_assistant("m2", usage=_usage(1, 1, 0)))

        assert [p["phase"] for p in tally.snapshot()] == ["unmarked"]

    def test_a_subagent_message_is_a_model_call_in_the_current_phase(self) -> None:
        """Messages with parent_tool_use_id set come from a subagent: real model calls, charged where they ran."""
        from sova.llm.phase_usage import PhaseTally

        tally = PhaseTally(started_at=100.0, clock=_FakeClock())
        tally.observe(_assistant("m1", usage=_usage(1, 1, 0), command='echo "::sova-phase::fix"'))
        subagent = _assistant("sub-1", usage=_usage(1, 40, 0))
        subagent["parent_tool_use_id"] = "toolu_1"
        tally.observe(subagent)

        assert tally.snapshot()[1] == {**tally.snapshot()[1], "phase": "fix", "model_calls": 1, "cache_read_tokens": 40}

    def test_no_per_message_usage_snapshots_to_none(self) -> None:
        """A stream without per-message usage stores NULL, never a fabricated zero breakdown."""
        from sova.llm.phase_usage import PhaseTally

        tally = PhaseTally(started_at=100.0, clock=_FakeClock())
        assert tally.snapshot() is None
        tally.observe(_assistant("m1"))
        tally.observe({"type": "user", "message": {"content": []}})
        assert tally.snapshot() is None

    def test_snapshot_does_not_close_the_open_phase(self) -> None:
        """Snapshots are taken while the run is live too; reading one must not shift later durations."""
        from sova.llm.phase_usage import PhaseTally

        clock = _FakeClock()
        tally = PhaseTally(started_at=100.0, clock=clock)
        tally.observe(_assistant("m1", usage=_usage(1, 1, 0)))
        clock.now = 101.0
        assert tally.snapshot()[0]["duration_ms"] == 1000
        clock.now = 103.0
        assert tally.snapshot()[0]["duration_ms"] == 3000


_FIXTURE = Path(__file__).parent / "fixtures" / "address_pr_two_markers.stream.jsonl"


def _command_agent(role: str = "command:address-pr") -> Any:
    from sova.runs.pool import AgentState

    return AgentState(run_id=1, issue="1336", role=role, process=MagicMock(), project_dir=Path("."))


class TestStreamReplay:
    """Replays the first seven messages of command:address-pr run 2921 with two markers inserted.

    Message ids, the repeated event per content block and every per-message usage figure are the
    recorded ones; text and commands are replaced, and the markers sit on messages 2 and 5.
    """

    def test_phase_breakdown_from_a_recorded_stream(self) -> None:
        from sova.runs.output import _parse_stream_line

        agent = _command_agent()
        for line in _FIXTURE.read_text(encoding="utf-8").splitlines():
            _parse_stream_line(line, agent)

        phases = {p["phase"]: p for p in agent.phase_tally.snapshot()}
        assert list(phases) == ["unmarked", "fix", "push-ci-wait"]
        assert [phases[p]["model_calls"] for p in phases] == [2, 3, 2]
        assert phases["unmarked"]["context_tokens"] == 76_563 + 91_205
        assert phases["fix"]["context_tokens"] == 93_944 + 96_629 + 96_954
        assert phases["push-ci-wait"]["context_tokens"] == 98_163 + 98_772
        assert phases["fix"]["cache_read_tokens"] == 91_203 + 93_942 + 96_627
        # The CLI's num_turns counts user-side messages (each tool result, plus the prompt), a different
        # quantity from model calls: it is stored as reported, never derived from the phase counts.
        assert agent.last_result_num_turns == 9

    def test_num_turns_sums_across_result_events(self) -> None:
        """A session that resumes after background tasks emits one result per segment, each with its own
        num_turns (run 2915: 43, 1, 4, 3, 1, 1 and 9), while total_cost_usd is cumulative."""
        from sova.runs.output import _parse_stream_line

        agent = _command_agent()
        for turns, cost in ((43, 2.49), (1, 2.54), (9, 3.42)):
            _parse_stream_line(json.dumps({"type": "result", "num_turns": turns, "total_cost_usd": cost}), agent)

        assert agent.last_result_num_turns == 53
        assert agent.last_result_cost == 3.42

    def test_token_usage_sums_across_result_events(self) -> None:
        """Each segment reports its own usage while total_cost_usd is cumulative: the tokens are summed, the
        cost is the last event's. A zero segment adds nothing and an unreported cache write keeps the total."""
        from sova.runs.output import _parse_stream_line

        agent = _command_agent()
        assert agent.last_result_cache_write_tokens is None
        usages = (
            {
                "input_tokens": 100,
                "output_tokens": 10,
                "cache_read_input_tokens": 1000,
                "cache_creation_input_tokens": 5,
            },
            {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0},
            {"input_tokens": 50, "output_tokens": 7, "cache_read_input_tokens": 500, "cache_creation_input_tokens": 3},
        )
        for usage, cost in zip(usages, (1.0, 1.5, 2.0), strict=True):
            _parse_stream_line(json.dumps({"type": "result", "usage": usage, "total_cost_usd": cost}), agent)

        assert agent.last_result_input_tokens == 150
        assert agent.last_result_output_tokens == 17
        assert agent.last_result_cache_read_tokens == 1500
        assert agent.last_result_cache_write_tokens == 8
        assert agent.last_result_cost == 2.0

    def test_a_field_no_result_event_reported_stays_none(self) -> None:
        """build_claude_cli_result() fills a missing usage key with 0, so the parser must read the raw event: a
        result without usage, or with a malformed value, adds nothing and never turns NULL into 0."""
        from sova.runs.output import _parse_stream_line

        agent = _command_agent()
        for event in (
            {"type": "result", "usage": {"input_tokens": 100, "output_tokens": 10}, "total_cost_usd": 1.0},
            {"type": "result", "total_cost_usd": 1.2},
            {"type": "result", "usage": "n/a", "total_cost_usd": 1.3},
            {"type": "result", "usage": {"input_tokens": None, "output_tokens": "7"}, "total_cost_usd": 1.4},
        ):
            _parse_stream_line(json.dumps(event), agent)

        assert agent.last_result_input_tokens == 100
        assert agent.last_result_output_tokens == 10
        assert agent.last_result_cache_read_tokens is None
        assert agent.last_result_cache_write_tokens is None
        assert agent.last_result_cost == 1.4

    def test_single_result_event_matches_build_claude_cli_result(self) -> None:
        """One realistic CLI result event records what build_claude_cli_result() reads from it, so the two
        parsers cannot drift apart on the key names."""
        from sova.llm.models import build_claude_cli_result
        from sova.runs.output import _parse_stream_line

        event = {
            "type": "result",
            "subtype": "success",
            "is_error": False,
            "duration_ms": 41234,
            "num_turns": 12,
            "result": "done",
            "session_id": "abc-123",
            "total_cost_usd": 0.4321,
            "usage": {
                "input_tokens": 321,
                "cache_creation_input_tokens": 4567,
                "cache_read_input_tokens": 89012,
                "output_tokens": 654,
                "server_tool_use": {"web_search_requests": 0},
                "cache_creation": {"ephemeral_1h_input_tokens": 0, "ephemeral_5m_input_tokens": 4567},
            },
            "modelUsage": {
                "claude-sonnet-5-5": {"inputTokens": 321, "outputTokens": 654, "costUSD": 0.4321},
            },
        }
        expected = build_claude_cli_result(event)
        agent = _command_agent()
        _parse_stream_line(json.dumps(event), agent)

        assert agent.last_result_input_tokens == expected.input_tokens == 321
        assert agent.last_result_output_tokens == expected.output_tokens == 654
        assert agent.last_result_cache_read_tokens == expected.cache_read_tokens == 89012
        assert agent.last_result_cache_write_tokens == expected.cache_creation_tokens == 4567
        assert agent.last_result_num_turns == expected.num_turns == 12

    def test_num_turns_stays_none_when_no_result_event_reports_it(self) -> None:
        from sova.runs.output import _parse_stream_line

        agent = _command_agent()
        _parse_stream_line(json.dumps({"type": "result", "total_cost_usd": 1.0}), agent)
        _parse_stream_line(json.dumps({"type": "result", "total_cost_usd": 2.0}), agent)

        assert agent.last_result_num_turns is None

    def test_a_result_without_num_turns_keeps_the_running_total(self) -> None:
        from sova.runs.output import _parse_stream_line

        agent = _command_agent()
        _parse_stream_line(json.dumps({"type": "result", "num_turns": 5}), agent)
        _parse_stream_line(json.dumps({"type": "result"}), agent)

        assert agent.last_result_num_turns == 5

    @pytest.mark.parametrize(
        ("total", "usage", "expected"),
        [
            (None, {"input_tokens": 7}, 7),
            (10, {"input_tokens": 0}, 10),
            (10, {"input_tokens": 5}, 15),
            (None, {}, None),
            (10, {}, 10),
            (10, {"input_tokens": True}, 10),
            (None, {"input_tokens": False}, None),
            (10, {"input_tokens": -3}, 10),
            (10, {"input_tokens": 2.5}, 10),
            (10, {"input_tokens": "5"}, 10),
            (None, {"input_tokens": None}, None),
        ],
    )
    def test_add_reported_tokens_adds_only_non_negative_ints(
        self, total: int | None, usage: dict[str, Any], expected: int | None
    ) -> None:
        """A bool (an int subclass), a negative, a float or a string adds nothing and keeps the running total."""
        from sova.runs.output import _add_reported_tokens

        assert _add_reported_tokens(total, usage, "input_tokens") == expected

    def test_result_event_with_bool_or_negative_tokens_keeps_the_totals(self) -> None:
        from sova.runs.output import _parse_stream_line

        agent = _command_agent()
        _parse_stream_line(json.dumps({"type": "result", "usage": {"input_tokens": 20, "output_tokens": 4}}), agent)
        _parse_stream_line(
            json.dumps(
                {
                    "type": "result",
                    "usage": {
                        "input_tokens": True,
                        "output_tokens": -1,
                        "cache_read_input_tokens": False,
                        "cache_creation_input_tokens": -5,
                    },
                }
            ),
            agent,
        )

        assert agent.last_result_input_tokens == 20
        assert agent.last_result_output_tokens == 4
        assert agent.last_result_cache_read_tokens is None
        assert agent.last_result_cache_write_tokens is None

    def test_only_command_runs_keep_a_tally(self) -> None:
        assert _command_agent(role="reviewer").phase_tally is None
        assert _command_agent(role="command:integrate-pr").phase_tally is not None


@pytest.mark.usefixtures("reset_db_rows")
class TestFinalizeWritesTurnsAndPhases:
    async def _run(self, status: str) -> int:
        from sova.db.models import TaskRun
        from sova.db.session import get_session

        async with await get_session() as session:
            run = TaskRun(issue_number="1336", role="command:address-pr", status=status)
            session.add(run)
            await session.commit()
            await session.refresh(run)
            return run.id

    def _replayed_agent(self, run_id: int) -> Any:
        from sova.runs.output import _parse_stream_line

        agent = _command_agent()
        agent.run_id = run_id
        agent.project_dir = None
        for line in _FIXTURE.read_text(encoding="utf-8").splitlines():
            _parse_stream_line(line, agent)
        return agent

    async def test_finalize_writes_phase_usage_and_agent_record_turns(self) -> None:
        from sqlalchemy import select

        from sova.db.models import CostRecord, TaskRun
        from sova.db.session import get_session
        from sova.runs.db import _finalize_task_run

        run_id = await self._run("running")
        await _finalize_task_run(run_id, exit_code=0, agent=self._replayed_agent(run_id))

        async with await get_session() as session:
            task_run = await session.get(TaskRun, run_id)
            record = (await session.execute(select(CostRecord).where(CostRecord.task_run_id == run_id))).scalar_one()

        assert [p["phase"] for p in task_run.phase_usage] == ["unmarked", "fix", "push-ci-wait"]
        assert record.phase == "agent"
        assert record.num_turns == 9

    async def test_agent_record_sums_tokens_across_result_events(self) -> None:
        """Tokens are the sum of every segment, the cost is the last (cumulative) total_cost_usd, and a cache
        write no segment reported is stored as NULL."""
        from sqlalchemy import select

        from sova.db.models import CostRecord
        from sova.db.session import get_session
        from sova.runs.db import _finalize_task_run
        from sova.runs.output import _parse_stream_line

        run_id = await self._run("running")
        agent = _command_agent()
        agent.run_id = run_id
        agent.project_dir = None
        for usage, cost in (
            ({"input_tokens": 100, "output_tokens": 10, "cache_read_input_tokens": 1000}, 2.5),
            ({"input_tokens": 40, "output_tokens": 4, "cache_read_input_tokens": 200}, 3.0),
        ):
            _parse_stream_line(json.dumps({"type": "result", "usage": usage, "total_cost_usd": cost}), agent)
        await _finalize_task_run(run_id, exit_code=0, agent=agent)

        async with await get_session() as session:
            record = (await session.execute(select(CostRecord).where(CostRecord.task_run_id == run_id))).scalar_one()

        assert (record.input_tokens, record.output_tokens, record.cache_read_tokens) == (140, 14, 1200)
        assert record.cache_write_tokens is None
        assert float(record.cost_usd) == 3.0

    async def test_agent_record_written_when_no_event_reports_cache_tokens(self) -> None:
        """A result carrying cost and input/output but no cache keys must still finalize: the CostRecord is
        written, the cache read and write columns are NULL, and the combined cache_tokens is 0, not a crash."""
        from sqlalchemy import select

        from sova.db.models import CostRecord
        from sova.db.session import get_session
        from sova.runs.db import _finalize_task_run
        from sova.runs.output import _parse_stream_line

        run_id = await self._run("running")
        agent = _command_agent()
        agent.run_id = run_id
        agent.project_dir = None
        for usage, cost in (({"input_tokens": 100, "output_tokens": 10}, 1.0), ({"input_tokens": 5}, 1.5)):
            _parse_stream_line(json.dumps({"type": "result", "usage": usage, "total_cost_usd": cost}), agent)
        assert agent.last_result_cache_read_tokens is None
        await _finalize_task_run(run_id, exit_code=0, agent=agent)

        async with await get_session() as session:
            record = (await session.execute(select(CostRecord).where(CostRecord.task_run_id == run_id))).scalar_one()

        assert (record.input_tokens, record.output_tokens) == (105, 10)
        assert record.cache_read_tokens is None
        assert record.cache_write_tokens is None
        assert record.cache_tokens == 0
        assert float(record.cost_usd) == 1.5

    async def test_phase_usage_written_when_the_run_is_already_terminal(self) -> None:
        """The terminal-status early return must not drop the breakdown."""
        from sova.db.models import TaskRun
        from sova.db.session import get_session
        from sova.runs.db import _finalize_task_run

        run_id = await self._run("done")
        await _finalize_task_run(run_id, exit_code=0, agent=self._replayed_agent(run_id))

        async with await get_session() as session:
            task_run = await session.get(TaskRun, run_id)

        assert task_run.phase_usage is not None

    async def test_run_without_a_tally_keeps_phase_usage_null(self) -> None:
        from sqlalchemy import text

        from sova.db.models import TaskRun
        from sova.db.session import get_session
        from sova.runs.db import _finalize_task_run

        run_id = await self._run("running")
        agent = _command_agent(role="reviewer")
        agent.run_id = run_id
        agent.project_dir = None
        await _finalize_task_run(run_id, exit_code=0, agent=agent)

        async with await get_session() as session:
            task_run = await session.get(TaskRun, run_id)
            # SQL NULL, not the JSON text "null" (database-guidelines.md, "JSON Column NULL Gotcha"),
            # so a report can filter on phase_usage IS NULL.
            is_sql_null = (
                await session.execute(text("SELECT phase_usage IS NULL FROM task_runs WHERE id = :id"), {"id": run_id})
            ).scalar_one()

        assert task_run.phase_usage is None
        assert is_sql_null == 1

    async def test_explicit_none_is_stored_as_sql_null(self) -> None:
        """A later write of None (clearing a breakdown) must not turn into the JSON text "null"."""
        from sqlalchemy import text

        from sova.db.models import TaskRun
        from sova.db.session import get_session

        async with await get_session() as session:
            run = TaskRun(issue_number="1336", role="command:address-pr", status="done", phase_usage=None)
            session.add(run)
            await session.commit()
            is_sql_null = (
                await session.execute(text("SELECT phase_usage IS NULL FROM task_runs WHERE id = :id"), {"id": run.id})
            ).scalar_one()

        assert is_sql_null == 1
