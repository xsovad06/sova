"""Data models for the LLM interaction layer."""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from typing import Any

from sova.utils.logging import get_logger

log = get_logger(component="llm.models")


class ModelFamily(StrEnum):
    """Vendor family a model ID belongs to, for enumeration/UI grouping.

    ``OPENAI_OSS`` is not ``OPENAI``: Vertex AI's ``openai`` publisher serves only ``gpt-oss*``, and one family would
    imply access to models the deployment does not grant. ``UNKNOWN`` is an ID with no recognized prefix, which must not
    be dropped from results.
    """

    ANTHROPIC = "anthropic"
    GOOGLE = "google"
    OPENAI = "openai"
    OPENAI_OSS = "openai-oss"
    LOCAL = "local"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class ModelInfo:
    """A single model a provider knows how to reach.

    ``tier`` is a generic tier name (``fast``, ``smart``, ``cheap``) or ``""``. ``source`` says where the entry came
    from ("curated", "probed", "vertex"), which tells a confirmed-reachable model from a static fallback.
    """

    id: str
    family: ModelFamily
    tier: str
    display_name: str
    source: str


class BatchTimeoutError(Exception):
    """Raised when a batch does not complete within the timeout."""


class CostSource(StrEnum):
    """Provenance of an ``LLMResult.cost_usd`` figure.

    ``UNKNOWN``, the conservative default, is unpriced. Two known zeros are kept apart from it, or they would fire
    budget-blind-spot warnings: ``FREE_LOCAL`` (local inference) and ``SUBSCRIPTION`` (a flat-rate plan). ``ESTIMATED``
    is computed by SOVA from token counts and LiteLLM's price table (a metered Codex spawn): counted like ``PRICED``,
    but shown as an estimate.
    """

    PRICED = "priced"
    ESTIMATED = "estimated"
    FREE_LOCAL = "free_local"
    SUBSCRIPTION = "subscription"
    UNKNOWN = "unknown"


def combine_cost_sources(current: CostSource | None, new: CostSource) -> CostSource:
    """Provenance of a cost summed from several results, independent of call order.

    It says whether the sum is a complete figure. One ``UNKNOWN`` contribution makes it a lower bound and wins over
    everything, then ``ESTIMATED``, which keeps an estimated share visible. Any other differing pair is ``PRICED``,
    since known zeros still sum to a complete figure. ``current`` is ``None`` before the first contribution.
    """
    if current is None or current == new:
        return new
    if CostSource.UNKNOWN in (current, new):
        return CostSource.UNKNOWN
    if CostSource.ESTIMATED in (current, new):
        return CostSource.ESTIMATED
    return CostSource.PRICED


@dataclass
class LLMResult:
    """Result from a Claude Code CLI invocation."""

    text: str
    model: str
    cost_usd: Decimal = Decimal("0")
    cost_source: CostSource = CostSource.UNKNOWN
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    # None means the provider never reported a cache-write figure (Codex), distinct from an explicit 0; the nullable
    # CostRecord.cache_write_tokens column keeps that difference.
    cache_creation_tokens: int | None = None
    duration_ms: int = 0
    session_id: str = ""
    stop_reason: str = ""
    # Compression accounting: None when compression did not run (disabled, below
    # min_chars, package missing, or error); an int (>= 0) when it did.
    pre_compression_input_tokens: int | None = None
    tokens_saved: int | None = None
    # Codex only: how many of the output tokens were reasoning tokens. Not in total_tokens, since they are already
    # inside output_tokens.
    reasoning_output_tokens: int | None = None
    # Codex only: whether `text` is a cut version of a longer message. Set from the raw length, since redaction can
    # shrink a truncated message below the cap.
    truncated: bool = False
    # Codex only: the last agent message redacted but not capped, for a caller that needs the full answer (the research
    # step). With `truncated` set and no `full_text`, the end of the answer is lost.
    full_text: str | None = None
    # Every message the agent itself wrote in this dispatch, oldest first and uncapped, set by
    # agent_dispatch._run_agent_process from StreamEvent.message. ``text`` is only the end of the last one.
    # Empty for an LLMProvider call and for a runtime whose stream exposes no messages. Never persisted.
    messages: list[str] = field(default_factory=list)
    # The model-ignoring AgentRuntime behind this result (today only Codex), set by agent_dispatch._dispatch_to_runtime.
    # ExecutionContext.add_usage() puts a tagged result on the runtime's own record, so a step that also makes a priced
    # provider call never merges the two.
    runtime_name: str | None = None

    # The model a fix loop's configured route actually dispatched to, set by agent_dispatch.py only when the route took
    # effect and differs from the dev model. ExecutionContext.add_usage() splits spend on it: comparing model ids
    # afterwards cannot tell (docs/architecture/fix-loop-one-cheap-try.md).
    routed_task_type_model: str | None = None

    # The Claude CLI's num_turns: one per user-side message (each tool result, the prompt), not the number of model
    # calls (see sova.llm.phase_usage). None means not reported, never zero.
    num_turns: int | None = None

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def is_error(self) -> bool:
        return self.stop_reason == "error"


def _usage_number(entry: object, key: str) -> float:
    """Read one numeric ``modelUsage`` field, treating anything malformed as zero."""
    if not isinstance(entry, dict):
        return 0.0
    value = entry.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float):
        return 0.0
    return float(value)


def _primary_model(model_usage: dict) -> str:
    """Return the model that did most of a Claude CLI session's work: highest cost, then most output tokens.

    ``modelUsage`` lists the CLI's own small Haiku calls first, so the first key would record a Sonnet or Opus session
    as Haiku.
    """
    keys = list(model_usage)
    return max(
        keys,
        key=lambda name: (
            _usage_number(model_usage[name], "costUSD"),
            _usage_number(model_usage[name], "outputTokens"),
            -keys.index(name),
        ),
    )


def optional_token_count(usage: dict, key: str) -> int | None:
    """One non-negative integer token field of a stream ``usage`` dict, or ``None`` when it is absent or invalid."""
    value = usage.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def usage_token_count(usage: dict, key: str) -> int:
    """One non-negative integer token field of a stream ``usage`` dict, treating anything else as zero.

    Shared with ``sova.llm.phase_usage``, which reads the same per-message usage for its phase breakdown.
    """
    value = optional_token_count(usage, key)
    return value if value is not None else 0


def claude_assistant_usage(data: dict) -> StreamUsage | None:
    """The usage a Claude CLI stream-json ``assistant`` event reports, or ``None`` when it reports none.

    ``None`` for an event with no message id (nothing to deduplicate its repeats by) or no ``usage`` dict, so a
    caller never counts a payload it cannot attribute.
    """
    message = data.get("message")
    if not isinstance(message, dict):
        return None
    usage = message.get("usage")
    message_id = message.get("id")
    if not isinstance(usage, dict) or not isinstance(message_id, str) or not message_id:
        return None
    model = message.get("model")
    return StreamUsage(
        message_id=message_id,
        model=model if isinstance(model, str) else "",
        input_tokens=usage_token_count(usage, "input_tokens"),
        output_tokens=usage_token_count(usage, "output_tokens"),
        cache_read_tokens=usage_token_count(usage, "cache_read_input_tokens"),
        cache_creation_tokens=optional_token_count(usage, "cache_creation_input_tokens"),
    )


def estimate_streamed_usage(usages: Iterable[StreamUsage]) -> list[LLMResult]:
    """Estimated ``LLMResult``s, one per model, for a session that ended without a ``result`` event.

    Each message is priced on its own, because a prompt-length tier applies per call: one sum would push two short
    prompts over a threshold neither crossed. Every result is ``ESTIMATED`` and a lower bound: the stream's per-message
    output counts are partial (see ``sova.llm.phase_usage``), while the input and cache counts, most of an agent
    session's cost, are exact. A model with no rate is ``UNKNOWN``, so an unpriced share is never read as a complete
    figure. Most expensive model first, kept apart so the caller records each model's own share.
    """
    per_model: dict[str, LLMResult] = {}
    for usage in usages:
        message_cost, message_source = (
            compute_model_cost(
                usage.model,
                usage.input_tokens,
                usage.output_tokens,
                usage.cache_read_tokens,
                usage.cache_creation_tokens or 0,
            )
            if usage.model
            else (Decimal("0"), CostSource.UNKNOWN)
        )
        share_source = CostSource.ESTIMATED if message_source == CostSource.PRICED else message_source
        total = per_model.get(usage.model)
        if total is None:
            per_model[usage.model] = LLMResult(
                text="",
                model=usage.model,
                cost_usd=message_cost,
                cost_source=share_source,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cache_read_tokens=usage.cache_read_tokens,
                cache_creation_tokens=usage.cache_creation_tokens,
            )
            continue
        total.cost_usd += message_cost
        total.cost_source = combine_cost_sources(total.cost_source, share_source)
        total.input_tokens += usage.input_tokens
        total.output_tokens += usage.output_tokens
        total.cache_read_tokens += usage.cache_read_tokens
        total.cache_creation_tokens = _sum_optional(total.cache_creation_tokens, usage.cache_creation_tokens)
    results = [
        result
        for result in per_model.values()
        if result.input_tokens or result.output_tokens or result.cache_read_tokens or result.cache_creation_tokens
    ]
    order = {id(result): index for index, result in enumerate(results)}
    results.sort(key=lambda result: (-result.cost_usd, -result.output_tokens, order[id(result)]))
    return results


def _claude_result_text(data: dict) -> str:
    """The turn's text, or its ``errors``: a CLI that failed before the first turn reports only those."""
    text = data.get("result")
    errors = data.get("errors")
    if not text and isinstance(errors, list):
        return "; ".join(str(error) for error in errors)
    return str(text or "")


def build_claude_cli_result(data: dict, *, stop_reason: str = "") -> LLMResult:
    """Build an ``LLMResult`` from a Claude CLI ``"result"`` event payload.

    Shared by ``ClaudeCodeRuntime.parse_output()`` (streaming) and ``_parse_result()`` (batch), so the two cannot drift
    apart on the CLI's field names: reading the wrong ones recorded zero cache tokens and an empty model.
    """
    raw_usage = data.get("usage")
    usage = raw_usage if isinstance(raw_usage, dict) else {}
    raw_model_usage = data.get("modelUsage")
    model_usage = raw_model_usage if isinstance(raw_model_usage, dict) else {}
    model = _primary_model(model_usage) if model_usage else str(data.get("model", ""))

    try:
        cost_usd = Decimal(str(data.get("total_cost_usd", 0)))
    except (ArithmeticError, ValueError, TypeError):
        cost_usd = Decimal(0)

    # bool is an int subclass, so it is excluded explicitly: True is not one turn.
    raw_turns = data.get("num_turns")
    num_turns = raw_turns if isinstance(raw_turns, int) and not isinstance(raw_turns, bool) and raw_turns >= 0 else None

    return LLMResult(
        text=_claude_result_text(data),
        model=model,
        cost_usd=cost_usd,
        cost_source=CostSource.PRICED,
        input_tokens=usage.get("input_tokens", 0),
        output_tokens=usage.get("output_tokens", 0),
        cache_read_tokens=usage.get("cache_read_input_tokens", 0),
        cache_creation_tokens=usage.get("cache_creation_input_tokens", 0),
        duration_ms=data.get("duration_ms", 0),
        session_id=str(data.get("session_id", "")),
        stop_reason=stop_reason,
        num_turns=num_turns,
    )


def _sum_optional(a: int | None, b: int | None) -> int | None:
    """Sum two optional counters, keeping ``None`` only when both are unreported."""
    if a is None and b is None:
        return None
    return (a or 0) + (b or 0)


def accumulate_llm_result(previous: LLMResult | None, latest: LLMResult) -> LLMResult:
    """Merge a turn's terminal result onto the earlier ones of its spawn.

    A Codex thread can run several turns, and Claude Code starts another when a background command finishes; each
    reports its own usage. So counters, durations and cost are summed and ``cost_source`` is combined, while every other
    field describes *latest*. Claude Code's cost looked cumulative in one probe: the sum may overstate it.
    """
    if previous is None:
        return latest
    return replace(
        latest,
        cost_usd=previous.cost_usd + latest.cost_usd,
        cost_source=combine_cost_sources(previous.cost_source, latest.cost_source),
        input_tokens=previous.input_tokens + latest.input_tokens,
        output_tokens=previous.output_tokens + latest.output_tokens,
        cache_read_tokens=previous.cache_read_tokens + latest.cache_read_tokens,
        cache_creation_tokens=_sum_optional(previous.cache_creation_tokens, latest.cache_creation_tokens),
        reasoning_output_tokens=_sum_optional(previous.reasoning_output_tokens, latest.reasoning_output_tokens),
        num_turns=_sum_optional(previous.num_turns, latest.num_turns),
        duration_ms=previous.duration_ms + latest.duration_ms,
        tokens_saved=_sum_optional(previous.tokens_saved, latest.tokens_saved),
        pre_compression_input_tokens=_sum_optional(
            previous.pre_compression_input_tokens, latest.pre_compression_input_tokens
        ),
    )


@dataclass(frozen=True)
class StreamUsage:
    """Token usage one assistant message reported in the stream, before any terminal result.

    The Claude CLI repeats a message's usage on each event of that message, with the output count growing, so a
    consumer keeps the latest figure per ``message_id`` instead of summing events.
    """

    message_id: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    # None when the message reported no cache-write figure: NULL means "not reported", never zero.
    cache_creation_tokens: int | None = None


@dataclass(frozen=True)
class StreamMessage:
    """Text the agent itself wrote, as one stream event carried it: never tool output, a subagent's text or thinking.

    The Claude CLI sends one event per content block, so a consumer joins the texts that share a ``message_id``.
    """

    message_id: str
    text: str


@dataclass
class StreamEvent:
    """A streaming event from an agent CLI.

    Types:
    - "content": partial text output (text field populated)
    - "result": final result with costs (result field populated)
    - "usage": an assistant message that produced no display line but reported token usage

    ``usage`` comes from a Claude assistant message, so a dispatch that times out before the "result" event still
    accounts for the spend. ``message`` is the agent's own text, without the display cap or summary lines of ``text``.

    ``lines`` is set when one event stands for several output lines; ``text`` is then those lines joined. ``kinds``
    holds one entry per line: ``"text"``, ``"tool"`` (a tool call or tool error) or ``"progress"`` (the CLI's own status
    note), so a consumer never guesses a line's kind from its text.
    """

    type: str
    text: str = ""
    result: LLMResult | None = field(default=None)
    lines: list[str] = field(default_factory=list)
    kinds: list[str] = field(default_factory=list)
    usage: StreamUsage | None = field(default=None)
    message: StreamMessage | None = field(default=None)


@dataclass
class BatchRequest:
    """A single request in a batch submission."""

    custom_id: str
    prompt: str
    model: str = ""
    max_tokens: int = 4096
    system: str = ""


@dataclass
class BatchResult:
    """Result for a single request in a batch submission."""

    request: BatchRequest
    result: LLMResult | None = None
    error: str = ""
    # The provider answered 401 for this item, so invoke_batch() may resend it once with a rebuilt provider.
    credential_rejected: bool = False

    @property
    def succeeded(self) -> bool:
        return self.result is not None and not self.error


@dataclass(frozen=True)
class _LongPromptRates:
    """The second input/output rate pair a model bills once its prompt exceeds ``threshold_tokens``."""

    threshold_tokens: int
    input_per_mtok: Decimal
    output_per_mtok: Decimal


@dataclass(frozen=True)
class _ModelRates:
    """Per-million-token pricing for one rate card entry.

    ``cache_read_multiplier`` scales the input rate for cached tokens. ``long_prompt`` replaces both rates for a call
    whose whole prompt is over its threshold (today only Haiku 5.5).
    """

    input_per_mtok: Decimal
    output_per_mtok: Decimal
    cache_read_multiplier: Decimal = Decimal("0.1")
    long_prompt: _LongPromptRates | None = None

    def for_prompt(self, prompt_tokens: int) -> tuple[Decimal, Decimal]:
        """Return the (input, output) rates per MTok that apply to a prompt of *prompt_tokens*."""
        long_prompt = self.long_prompt
        if long_prompt is not None and prompt_tokens > long_prompt.threshold_tokens:
            return long_prompt.input_per_mtok, long_prompt.output_per_mtok
        return self.input_per_mtok, self.output_per_mtok


# Anthropic Messages API pricing by model ID; _lookup_rates() also resolves a dated snapshot. A release is never priced
# from an older ID it extends ("claude-opus-5-5" is not "claude-opus-5"): without an entry it is unpriced. An entry for
# a model no longer aliased or curated stays, so recorded runs still price.
_ANTHROPIC_RATE_CARD: dict[str, _ModelRates] = {
    "claude-fable-5-1": _ModelRates(Decimal("10"), Decimal("50"), cache_read_multiplier=Decimal("0.025")),
    "claude-fable-5": _ModelRates(Decimal("10"), Decimal("50")),
    "claude-opus-5-6": _ModelRates(Decimal("4"), Decimal("20"), cache_read_multiplier=Decimal("0.05")),
    "claude-opus-5-5": _ModelRates(Decimal("4"), Decimal("20"), cache_read_multiplier=Decimal("0.05")),
    "claude-opus-5": _ModelRates(Decimal("5"), Decimal("25")),
    "claude-sonnet-5-6": _ModelRates(Decimal("2"), Decimal("10"), cache_read_multiplier=Decimal("0.05")),
    "claude-sonnet-5-5": _ModelRates(Decimal("2"), Decimal("10")),
    "claude-sonnet-5": _ModelRates(Decimal("2"), Decimal("10")),
    "claude-haiku-5-5": _ModelRates(
        Decimal("0.10"),
        Decimal("0.50"),
        long_prompt=_LongPromptRates(100_000, Decimal("0.50"), Decimal("2.50")),
    ),
    "claude-haiku-4-5": _ModelRates(Decimal("1"), Decimal("5")),
    "claude-opus-4-8": _ModelRates(Decimal("5"), Decimal("25")),
    "claude-opus-4-7": _ModelRates(Decimal("5"), Decimal("25")),
    "claude-opus-4-6": _ModelRates(Decimal("5"), Decimal("25")),
    "claude-opus-4-5": _ModelRates(Decimal("5"), Decimal("25")),
    "claude-opus-4-1": _ModelRates(Decimal("15"), Decimal("75")),
    "claude-opus-4-0": _ModelRates(Decimal("15"), Decimal("75")),
    "claude-opus-4": _ModelRates(Decimal("15"), Decimal("75")),
    "claude-sonnet-4-6": _ModelRates(Decimal("3"), Decimal("15")),
    "claude-sonnet-4-5": _ModelRates(Decimal("3"), Decimal("15")),
    "claude-sonnet-4-0": _ModelRates(Decimal("3"), Decimal("15")),
    "claude-sonnet-4": _ModelRates(Decimal("3"), Decimal("15")),
}

# The only thing a rate card key may be followed by: a snapshot date, as the
# first-party API writes it ("-20251001") or Vertex does ("@20251001").
_SNAPSHOT_SUFFIX = re.compile(r"[-@]\d{8}$")

_MTOK = Decimal("1_000_000")

# Each bare family alias to the current release, since the rate card is keyed by full model IDs. Keep in sync with
# _ANTHROPIC_RATE_CARD and CURATED_MODELS. resolve_model_alias() also sends these to raw HTTP endpoints, so a stale
# entry makes those calls fail outright.
_ALIAS_TO_CURRENT_MODEL: dict[str, str] = {
    "opus": "claude-opus-5-6",
    "sonnet": "claude-sonnet-5-6",
    "haiku": "claude-haiku-5-5",
    "smart": "claude-opus-5-6",
    "fast": "claude-sonnet-5-6",
    "cheap": "claude-haiku-5-5",
}


def resolve_model_alias(model: str) -> str:
    """Expand a bare family alias to the current full model ID; anything else passes through unchanged.

    Raw HTTP model endpoints reject bare aliases, so a caller that bypasses the Claude CLI must run a model through
    here.
    """
    return _ALIAS_TO_CURRENT_MODEL.get(model, model)


# Generic (capability) tiers, as opposed to the family aliases (opus/sonnet/haiku)
# that share _ALIAS_TO_CURRENT_MODEL with them.
_GENERIC_TIERS: tuple[str, ...] = ("smart", "fast", "cheap")

# Derived from _ALIAS_TO_CURRENT_MODEL rather than restated, so a curated or
# enumerated model ID reports its generic tier and a model-ID revision above
# cannot leave a hand-maintained reverse map silently stale.
_TIER_BY_MODEL_ID: dict[str, str] = {_ALIAS_TO_CURRENT_MODEL[tier]: tier for tier in _GENERIC_TIERS}


def model_tier_for_id(model_id: str) -> str:
    """Return the generic tier (fast/smart/cheap) for a known model ID, or ""."""
    return _TIER_BY_MODEL_ID.get(model_id, "")


def classify_model_family(model_id: str) -> ModelFamily:
    """Classify a model ID into a vendor family by ID prefix.

    The order matters: "gpt-oss" before the broader "gpt-" (see ``ModelFamily``), and local prefixes first, since
    "ollama/llama3" carries no vendor name.
    """
    lowered = model_id.lower()
    if is_local_model_id(lowered):
        return ModelFamily.LOCAL
    if lowered.startswith("gpt-oss"):
        return ModelFamily.OPENAI_OSS
    if lowered.startswith("claude"):
        return ModelFamily.ANTHROPIC
    if lowered.startswith("gemini"):
        return ModelFamily.GOOGLE
    if lowered.startswith(("gpt-", "o1", "o3", "o4", "chatgpt")):
        return ModelFamily.OPENAI
    return ModelFamily.UNKNOWN


# The fallback when no real enumeration source answers: the current-release Anthropic family, not a full catalog. Tiers
# come from model_tier_for_id(), so a revision of _ALIAS_TO_CURRENT_MODEL cannot leave a stale one here.
CURATED_MODELS: tuple[ModelInfo, ...] = tuple(
    ModelInfo(
        id=model_id,
        family=ModelFamily.ANTHROPIC,
        tier=model_tier_for_id(model_id),
        display_name=display_name,
        source="curated",
    )
    for model_id, display_name in (
        ("claude-opus-5-6", "Claude Opus 5.6"),
        ("claude-sonnet-5-6", "Claude Sonnet 5.6"),
        ("claude-haiku-5-5", "Claude Haiku 5.5"),
        ("claude-fable-5-1", "Claude Fable 5.1"),
    )
)


def compute_anthropic_cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
    cache_creation_tokens: int = 0,
) -> Decimal:
    """Compute USD cost from token counts using the Anthropic rate card; ``Decimal("0")`` for an unknown model.

    ``input_tokens`` is the uncached input only, as in the Messages API's own ``usage``.
    """
    rates = _lookup_rates(model)
    if rates is None:
        return Decimal("0")
    # The prompt-length tier is chosen by the whole prompt the model received,
    # which is the sum of the three separate input counts.
    input_rate, output_rate = rates.for_prompt(input_tokens + cache_read_tokens + cache_creation_tokens)
    cost = (
        input_rate * input_tokens / _MTOK
        + output_rate * output_tokens / _MTOK
        + input_rate * rates.cache_read_multiplier * cache_read_tokens / _MTOK
        + input_rate * Decimal("1.25") * cache_creation_tokens / _MTOK
    )
    return cost.quantize(Decimal("0.000001"))


def input_rate_per_mtok(model: str) -> Decimal:
    """Return the per-million-token input rate for a model, or 0 if unknown.

    Bare family aliases ("opus", "sonnet", "haiku") are resolved to the current
    release in their family before lookup, since the rate card is keyed by full
    model IDs and config commonly stores bare aliases.
    """
    rates = _lookup_rates(resolve_model_alias(model))
    return rates.input_per_mtok if rates else Decimal("0")


def _lookup_rates(model: str) -> _ModelRates | None:
    """Return the rate card entry for *model*: its exact ID, else that of the snapshot it dates.

    Only a snapshot date is stripped. A bare prefix match would price a later release (``claude-opus-5-7``) at an older
    model's rates and report it as priced.
    """
    rates = _ANTHROPIC_RATE_CARD.get(model)
    if rates is not None:
        return rates
    return _ANTHROPIC_RATE_CARD.get(_SNAPSHOT_SUFFIX.sub("", model))


# Local/self-hosted backends LiteLLM can route to are never in its hosted
# pricing database, so a cost lookup miss for one of these is expected and
# harmless, not a genuine pricing gap (R6, docs/model-selection-risk-assessment.md).
LOCAL_MODEL_PREFIXES: tuple[str, ...] = (
    "ollama/",
    "vllm/",
    "huggingface/",
    "text-generation-inference/",
)


def is_local_model_id(model: str) -> bool:
    """Return True if *model* is routed to a local/self-hosted backend."""
    return model.startswith(LOCAL_MODEL_PREFIXES)


def compute_model_cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
    cache_creation_tokens: int = 0,
) -> tuple[Decimal, CostSource]:
    """Compute USD cost and its provenance for *model*.

    Wider than ``compute_anthropic_cost()``, whose zero for an unknown model is a tested contract: here a local model is
    ``FREE_LOCAL`` and an unrecognized one ``UNKNOWN``, not an indistinguishable $0.
    """
    if is_local_model_id(model):
        return Decimal("0"), CostSource.FREE_LOCAL
    resolved = resolve_model_alias(model)
    if _lookup_rates(resolved) is None:
        return Decimal("0"), CostSource.UNKNOWN
    cost = compute_anthropic_cost(resolved, input_tokens, output_tokens, cache_read_tokens, cache_creation_tokens)
    return cost, CostSource.PRICED


_OPENAI_RATE_KEYS = ("input_cost_per_token", "output_cost_per_token")
# Provider prefixes that name OpenAI's own models (and so OpenAI's prices): only these are stripped when the bare
# key is looked up. Any other prefix (``ollama_chat/``, ``openrouter/``) names a different provider, whose model
# must never be priced at OpenAI's rates just because its name matches.
_OPENAI_PREFIXES = ("openai/", "azure/")
# Set once an ``import litellm`` has failed: a failed import is not cached in ``sys.modules``, so without this every
# priced turn would walk ``sys.path`` again. ``reset_litellm_price_table()`` clears it (tests).
_LITELLM_UNAVAILABLE = False


def drop_litellm_log_handlers() -> None:
    """Call after ``import litellm``: its loggers print through a handler of their own as well as propagating."""
    for name in ("LiteLLM", "LiteLLM Router", "LiteLLM Proxy"):
        logging.getLogger(name).handlers.clear()  # stdlib-logging: LiteLLM's own loggers


def reset_litellm_price_table() -> None:
    """Forget a failed LiteLLM import, so the next ``load_litellm_price_table()`` tries again (tests)."""
    global _LITELLM_UNAVAILABLE
    _LITELLM_UNAVAILABLE = False


def load_litellm_price_table() -> dict[str, Any] | None:
    """LiteLLM's ``model_cost`` table, importing LiteLLM if needed; ``None`` when it is missing or broken.

    Imported here, so only a caller that prices something pays for it. The first import takes seconds and may fetch the
    remote cost map, so a caller on the event loop warms it in a worker thread first. A failed import is remembered, so
    it costs one attempt per process. The table itself is not cached, so a test can swap the module.
    """
    global _LITELLM_UNAVAILABLE
    if _LITELLM_UNAVAILABLE:
        return None
    try:
        import litellm  # type: ignore[import-untyped]
    except Exception:  # noqa: BLE001 (a broken LiteLLM install raises more than ImportError)
        _LITELLM_UNAVAILABLE = True
        # Once per process (the flag above), at warning level: without the table every metered Codex turn reads as
        # an unpriced $0, which a per-model warning would blame on the model.
        log.warning(
            "llm.litellm_price_table_unavailable",
            hint="LiteLLM is not importable, so Codex cost cannot be estimated: install the litellm extra",
            exc_info=True,
        )
        return None
    drop_litellm_log_handlers()
    table = getattr(litellm, "model_cost", None)
    return table if isinstance(table, dict) else None


def _price_lookup_keys(model: str) -> list[str]:
    """The keys to try for *model*: the exact name first, then without an OpenAI-compatible provider prefix."""
    for prefix in _OPENAI_PREFIXES:
        if model.startswith(prefix) and len(model) > len(prefix):
            return [model, model[len(prefix) :]]
    return [model]


def _litellm_price_entry(model: str) -> dict[str, Any] | None:
    """LiteLLM's price entry for *model*, retried without an OpenAI prefix; ``None`` when there is none.

    ``None`` too when LiteLLM is not installed, so a missing table reads as an unpriced model rather than a crash.
    """
    table = load_litellm_price_table()
    if table is None:
        return None
    for candidate in _price_lookup_keys(model):
        entry = table.get(candidate)
        # A candidate with a malformed rate is skipped, so the next key (the bare name) still gets its turn.
        if isinstance(entry, dict) and all(_rate(entry.get(key)) is not None for key in _OPENAI_RATE_KEYS):
            return entry
    return None


def _rate(value: Any) -> Decimal | None:
    """A per-token rate from the price table as a finite, non-negative Decimal; ``None`` for anything else.

    The table is external data (LiteLLM may fetch it remotely), so a non-numeric or negative entry must read as
    unpriced instead of raising inside a stream parser. ``str()`` keeps float noise out of the Decimal.
    """
    if isinstance(value, bool):
        return None
    try:
        rate = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        return None
    return rate if rate.is_finite() and rate >= 0 else None


def estimate_openai_cost(model: str, input_tokens: int, cached_input_tokens: int, output_tokens: int) -> Decimal | None:
    """Estimated USD cost of one call reported in OpenAI's token convention, or ``None`` for an unpriced model.

    OpenAI (and the Codex CLI) count cached tokens inside ``input_tokens``, unlike Anthropic, and reasoning tokens
    inside ``output_tokens``. Rates come from ``litellm.model_cost``. A cached count above the input count is clamped to
    it, an entry with no cache-read rate bills cached tokens at the input rate, and a malformed rate makes the model
    unpriced. Long-context tier rates are not applied.
    """
    if not model:
        return None
    entry = _litellm_price_entry(model)
    if entry is None:
        return None
    input_rate = _rate(entry["input_cost_per_token"])
    output_rate = _rate(entry["output_cost_per_token"])
    cached_raw = entry.get("cache_read_input_token_cost")
    cached_rate = _rate(cached_raw) if cached_raw is not None else input_rate
    if input_rate is None or output_rate is None or cached_rate is None:
        return None
    cached = min(max(cached_input_tokens, 0), max(input_tokens, 0))
    uncached = max(input_tokens, 0) - cached
    cost = uncached * input_rate + cached * cached_rate + max(output_tokens, 0) * output_rate
    return cost.quantize(Decimal("0.000001"))
