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
    def test_default_counters_are_zero_and_saved_is_none(self) -> None:
        """tokens_saved defaults to None: compression not running is not the same as saving zero."""
        usage = TokenUsage()
        assert (usage.input_tokens, usage.output_tokens) == (0, 0)
        assert (usage.cache_read_tokens, usage.cache_write_tokens) == (0, 0)
        assert usage.tokens_saved is None

    def test_delta_from_none_baseline_counts_full_saving(self) -> None:
        assert (TokenUsage(tokens_saved=40, compressed_calls=1) - TokenUsage()).tokens_saved == 40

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


class TestAddUsage:
    def test_tokens_saved_accumulates_when_present(self, ctx: ExecutionContext) -> None:
        ctx.add_usage(_llm_result(tokens_saved=120))
        ctx.add_usage(_llm_result(tokens_saved=80))
        assert ctx.tokens_saved == 200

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

    def test_reasoning_tokens_accumulate_when_reported(self, ctx: ExecutionContext) -> None:
        ctx.add_usage(_llm_result(reasoning_output_tokens=15))
        ctx.add_usage(_llm_result(reasoning_output_tokens=5))
        assert ctx.reasoning_tokens == 20
        assert ctx.usage_snapshot().reasoning_reported_calls == 2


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


class TestProviderModelBySpend:
    """``provider_model`` names the model that did most of a step attempt's provider-path work (issue #1735).

    The last result used to win, so DevelopStep's implementation-notes call on the extraction route relabelled
    a whole Opus or Sonnet session's CostRecord as Haiku.
    """

    def test_small_later_call_does_not_relabel_the_step(self, ctx: ExecutionContext) -> None:
        ctx.add_usage(_llm_result(model="claude-opus-5-5", cost_usd=Decimal("1.40"), output_tokens=5000))
        ctx.add_usage(_llm_result(model="claude-haiku-5-5", cost_usd=Decimal("0.01"), output_tokens=300))

        assert ctx.provider_model == "claude-opus-5-5"


class TestStreamedUsageEstimate:
    """Usage an assistant message reports mid-stream, and the estimate built from it (issue #1735)."""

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


class TestPrimaryModelParsing:
    """build_claude_cli_result() records the model that did the work, not the CLI's own Haiku side calls."""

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

    def test_num_turns_stays_none_when_no_result_event_reports_it(self) -> None:
        from sova.runs.output import _parse_stream_line

        agent = _command_agent()
        _parse_stream_line(json.dumps({"type": "result", "total_cost_usd": 1.0}), agent)
        _parse_stream_line(json.dumps({"type": "result", "total_cost_usd": 2.0}), agent)

        assert agent.last_result_num_turns is None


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
