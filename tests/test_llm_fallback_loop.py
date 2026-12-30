"""Tests for model fallback layer 2: the client-owned fallback loop.

Layer 1 (passing ``--fallback-model`` to the Claude CLI) is covered by
tests/test_model_fallback_cli.py. This file covers the SOVA-owned chain walk in
sova/llm/client.py: chain construction, the shared deadline, the process-local
availability cache, and the wiring into invoke()/invoke_command().
"""

from __future__ import annotations

from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from sova.config.models import AgentConfig, LLMConfig, ProjectConfig
from sova.llm import client
from sova.llm.errors import (
    BillingError,
    ContentFilteredError,
    LLMTimeoutError,
    ModelUnavailableError,
    RateLimitError,
    was_content_filtered,
)
from sova.llm.models import LLMResult
from sova.llm.provider import LLMProvider


@pytest.fixture(autouse=True)
def _reset_state():
    """Reset the provider and the process-local availability cache per test."""
    client.reset_provider()
    client.reset_availability_cache()
    yield
    client.reset_provider()
    client.reset_availability_cache()


def _cfg(*fallbacks: str) -> ProjectConfig:
    # resolve_tier_aliases=False: this file tests chain-walking mechanics
    # (dedup, budget, availability caching), not tier-alias resolution (that's
    # tests/test_model_aliases.py and tests/test_llm_backends.py), so "opus"/
    # "sonnet"/"haiku" here are meant to be opaque example model names rather
    # than real generic tiers resolve_alias() now actively resolves on
    # firstParty (issue #1033).
    return ProjectConfig(
        llm=LLMConfig(resolve_tier_aliases=False), agent=AgentConfig(model="opus", fallback_models=list(fallbacks))
    )


def _ok(model: str = "opus") -> LLMResult:
    return LLMResult(text="ok", model=model, cost_usd=Decimal("0.01"))


# _cfg() always uses the default LLMConfig (provider="claude-code", api_base=""),
# so this is the availability cache identity every test in this module observes.
_IDENTITY = "claude-code:"


class _Recorder:
    """Attempt callable that records (model, next_hop, timeout, budget) per call.

    Also records the ``provider`` instance each call received (``self.providers``),
    so tests can assert every attempt in one fallback walk observed the same
    instance the walk's budget-cap gate checked.
    """

    def __init__(self, *outcomes: object) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[tuple[str | None, str | None, float, Decimal | None]] = []
        self.providers: list[object] = []

    async def __call__(
        self, provider: object, model: str | None, next_hop: str | None, timeout: float, budget: Decimal | None
    ) -> LLMResult:
        self.providers.append(provider)
        self.calls.append((model, next_hop, timeout, budget))
        outcome = self._outcomes[len(self.calls) - 1] if len(self.calls) <= len(self._outcomes) else _ok()
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# ModelAvailabilityCache
# ---------------------------------------------------------------------------


class TestModelAvailabilityCache:
    def test_none_is_never_marked_or_reported(self) -> None:
        """A None model means 'provider default' and has no cache identity."""
        cache = client.ModelAvailabilityCache()
        cache.mark_unavailable(_IDENTITY, None)
        assert not cache.is_unavailable(_IDENTITY, None)

    def test_module_singleton_reset_hook(self) -> None:
        client.get_availability_cache().mark_unavailable(_IDENTITY, "opus")
        client.reset_availability_cache()
        assert not client.get_availability_cache().is_unavailable(_IDENTITY, "opus")


# ---------------------------------------------------------------------------
# _build_candidate_chain()
# ---------------------------------------------------------------------------


class TestBuildCandidateChain:
    def test_primary_then_fallbacks_in_order(self) -> None:
        assert client._build_candidate_chain("opus", _cfg("sonnet", "haiku")) == ["opus", "sonnet", "haiku"]

    def test_primary_repeated_in_fallbacks_is_dropped(self) -> None:
        assert client._build_candidate_chain("opus", _cfg("opus", "sonnet")) == ["opus", "sonnet"]

    def test_duplicate_fallbacks_are_dropped(self) -> None:
        assert client._build_candidate_chain("opus", _cfg("sonnet", "sonnet")) == ["opus", "sonnet"]

    def test_empty_string_fallbacks_are_skipped(self) -> None:
        assert client._build_candidate_chain("opus", _cfg("", "sonnet")) == ["opus", "sonnet"]


# ---------------------------------------------------------------------------
# _invoke_with_fallback()
# ---------------------------------------------------------------------------


class TestInvokeWithFallbackLoop:
    @pytest.mark.parametrize("fallback_error", [LLMTimeoutError("timed out"), RateLimitError("429")])
    async def test_exhausted_chain_records_an_earlier_content_filter_block(self, fallback_error: Exception) -> None:
        """The last hop's error is what propagates, so a block by an earlier hop is recorded on it."""
        attempt = _Recorder(ContentFilteredError("safeguards flagged this message"), fallback_error)
        with pytest.raises(type(fallback_error)) as caught:
            await client._invoke_with_fallback(
                attempt, primary="opus", cfg=_cfg("sonnet"), caller_fallback=None, timeout=900.0
            )
        assert was_content_filtered(caught.value)
        assert caught.value.content_filtered_models == ("opus",)

    async def test_non_eligible_later_error_records_an_earlier_content_filter_block(self) -> None:
        attempt = _Recorder(ContentFilteredError("safeguards flagged this message"), BillingError("budget_exhausted"))
        with pytest.raises(BillingError) as caught:
            await client._invoke_with_fallback(
                attempt, primary="opus", cfg=_cfg("sonnet"), caller_fallback=None, timeout=900.0
            )
        assert was_content_filtered(caught.value)

    async def test_model_unavailable_is_recorded_in_cache(self) -> None:
        attempt = _Recorder(ModelUnavailableError("opus is not available"), _ok("sonnet"))
        await client._invoke_with_fallback(
            attempt, primary="opus", cfg=_cfg("sonnet"), caller_fallback=None, timeout=900.0
        )
        assert client.get_availability_cache().is_unavailable(_IDENTITY, "opus")

    async def test_all_candidates_cached_unavailable_keeps_last(self) -> None:
        """The cache is an optimization, never a hard gate."""
        for model in ("opus", "sonnet"):
            client.get_availability_cache().mark_unavailable(_IDENTITY, model)
        attempt = _Recorder(_ok("sonnet"))
        await client._invoke_with_fallback(
            attempt, primary="opus", cfg=_cfg("sonnet"), caller_fallback=None, timeout=900.0
        )
        assert [c[0] for c in attempt.calls] == ["sonnet"]

    async def test_budget_below_minimum_stops_walk_and_raises_last_error(self) -> None:
        attempt = _Recorder(RateLimitError("rate_limit"), _ok("sonnet"))
        with pytest.raises(RateLimitError):
            await client._invoke_with_fallback(
                attempt, primary="opus", cfg=_cfg("sonnet"), caller_fallback=None, timeout=1.0
            )
        assert len(attempt.calls) == 1


class _NoCapProvider(LLMProvider):
    """Minimal provider with the conservative all-False capability default."""

    async def invoke(self, prompt: str, **kwargs: object) -> LLMResult:
        raise AssertionError("should not be called: budget gate must raise first")

    async def invoke_streaming(self, prompt: str, **kwargs: object):
        raise AssertionError("should not be called: budget gate must raise first")
        yield  # pragma: no cover (required for async generator typing)

    async def check_available(self) -> tuple[bool, str]:
        return True, "ok"


class TestBudgetCapGate:
    """A non-cap provider (all providers but claude-code today) cannot honour
    ``max_budget_usd`` natively, so a non-positive remaining budget must raise
    before the provider is ever called.
    """

    async def test_non_positive_budget_raises_for_provider_without_cap_support(self) -> None:
        client.set_provider(_NoCapProvider())
        attempt = _Recorder(_ok())
        with pytest.raises(BillingError):
            await client._invoke_with_fallback(
                attempt,
                primary="opus",
                cfg=_cfg(),
                caller_fallback=None,
                timeout=900.0,
                max_budget_usd=Decimal("0"),
            )
        assert attempt.calls == []

    async def test_non_positive_budget_passes_through_for_cap_supporting_provider(self) -> None:
        """claude-code (the default provider) is unaffected: defaults parity."""
        attempt = _Recorder(_ok())
        result = await client._invoke_with_fallback(
            attempt,
            primary="opus",
            cfg=_cfg(),
            caller_fallback=None,
            timeout=900.0,
            max_budget_usd=Decimal("0"),
        )
        assert result.text == "ok"
        assert attempt.calls[0][3] == Decimal("0")


class TestUntypedProviderErrors:
    """Every provider still raises bare RuntimeError (sova/llm/providers/*).

    If the loop only advanced on typed errors it would never advance in
    production, while llm.engine_owned_fallback=False disables the engine walk
    too: fallback would be dead end to end.
    """

    async def test_untyped_billing_error_does_not_advance(self) -> None:
        attempt = _Recorder(RuntimeError("Claude CLI failed (exit 1): budget_exhausted"), _ok("sonnet"))
        with pytest.raises(RuntimeError, match="budget_exhausted"):
            await client._invoke_with_fallback(
                attempt, primary="opus", cfg=_cfg("sonnet"), caller_fallback=None, timeout=900.0
            )
        assert len(attempt.calls) == 1


# ---------------------------------------------------------------------------
# Wiring into invoke() / invoke_command()
# ---------------------------------------------------------------------------


class TestInvokeFallbackWiring:
    async def test_invoke_command_config_load_failure_degrades_to_single_candidate(self) -> None:
        """invoke_command() independently calls _try_load_config and has its own
        outer asyncio.timeout wrapper, so it needs its own regression test mirroring
        invoke()'s: a failed config load must not block the single-candidate call."""
        provider = MagicMock()
        provider.normalize_model_name = lambda m: m
        provider.invoke_command = AsyncMock(side_effect=RateLimitError("rate_limit"))
        with (
            patch.object(client, "get_provider", return_value=provider),
            patch.object(client, "_try_load_config", return_value=None),
        ):
            with pytest.raises(RateLimitError):
                await client.invoke_command("/develop", args="42", model="opus", timeout=900.0)
        assert provider.invoke_command.await_count == 1


# ---------------------------------------------------------------------------
# llm.engine_owned_fallback
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Per-run "Internal LLM model" override (SOVA_LLM_MODEL_OVERRIDE, issue #1036)
# ---------------------------------------------------------------------------


class TestBuildCandidateChainPrepend:
    def test_prepend_matching_primary_is_not_repeated(self) -> None:
        assert client._build_candidate_chain("opus", _cfg("sonnet"), prepend="opus") == ["opus", "sonnet"]


class TestRunModelOverride:
    def test_unset_returns_none(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(client.RUN_MODEL_OVERRIDE_ENV, raising=False)
        assert client.run_model_override() is None

    async def test_override_is_tried_first(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(client.RUN_MODEL_OVERRIDE_ENV, "haiku")
        attempt = _Recorder(_ok("haiku"))
        result = await client._invoke_with_fallback(
            attempt, primary="opus", cfg=_cfg("sonnet"), caller_fallback=None, timeout=900.0
        )
        assert result.model == "haiku"
        assert [c[0] for c in attempt.calls] == ["haiku"]
        assert attempt.calls[0][1] == "opus"

    async def test_override_is_alias_resolved(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(client.RUN_MODEL_OVERRIDE_ENV, "fast-one")
        cfg = _cfg()
        cfg.llm.model_aliases = {"fast-one": "haiku"}
        attempt = _Recorder(_ok("haiku"))
        await client._invoke_with_fallback(attempt, primary="opus", cfg=cfg, caller_fallback=None, timeout=900.0)
        assert attempt.calls[0][0] == "haiku"


async def test_excluded_time_is_left_out_of_the_shared_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    """A wait for the check turn during one attempt must not shorten the next one (issue #1749)."""
    now, waited = [0.0], [50.0]
    monkeypatch.setattr(client.time, "monotonic", lambda: now[0])
    timeouts: list[float] = []

    async def _attempt(model, next_hop, timeout, budget):
        timeouts.append(timeout)
        if len(timeouts) == 1:
            now[0] += 500
            waited[0] += 400
            raise RuntimeError("rate_limit")
        return LLMResult(text="ok", model="m")

    await client.walk_model_chain(
        _attempt,
        primary="opus",
        cfg=_cfg("sonnet"),
        caller_fallback=None,
        timeout=900.0,
        identity=None,
        excluded_seconds=lambda: waited[0],
    )
    assert timeouts[1] == pytest.approx(timeouts[0] - 100)
