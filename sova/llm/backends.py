"""Backend detection and per-backend model-ID serviceability.

A leaf module (no ``sova`` imports at runtime), so ``sova/llm/client.py`` and ``sova/llm/provider.py`` can both depend
on it without an import cycle.

``llm.provider`` alone cannot name the model-ID dialect. The Claude CLI resolves a bare tier name (``"opus"``) itself,
but ``CLAUDE_CODE_USE_VERTEX``/``CLAUDE_CODE_USE_BEDROCK`` silently redirect it to a deployment that rejects one, and
only the process environment shows that (docs/model-selection-architecture.md, R14).
"""

from __future__ import annotations

import json
import os
from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping

    from sova.config.models import LLMConfig


class Backend(StrEnum):
    """Which model-ID dialect the active deployment expects."""

    FIRSTPARTY = "firstparty"
    VERTEX = "vertex"
    BEDROCK = "bedrock"
    # LiteLLM and its vendor shortcuts resolve their own model IDs, so nothing here second-guesses them. Also the
    # fail-open default for an unrecognized llm.provider.
    LITELLM = "litellm"


# The generic tier names llm.model_aliases may map (docs/model-selection-architecture.md, Q3). A copy of the names in
# sova.llm.models._ALIAS_TO_CURRENT_MODEL, so this module stays a leaf.
TIER_NAMES: frozenset[str] = frozenset({"opus", "sonnet", "haiku", "fast", "smart", "cheap"})

# Per-tier candidate IDs for backends that reject a bare tier name; the first one ``backend_can_serve()`` accepts wins.
# None for FIRSTPARTY/LITELLM, which never reject one.
_VERTEX_TIER_CANDIDATES: dict[str, list[str]] = {
    "opus": ["claude-opus-4-6@20260401", "claude-opus-4-1@20250805"],
    "smart": ["claude-opus-4-6@20260401", "claude-opus-4-1@20250805"],
    "sonnet": ["claude-sonnet-4-5@20250929"],
    "fast": ["claude-sonnet-4-5@20250929"],
    "haiku": ["claude-haiku-4-5@20251001"],
    "cheap": ["claude-haiku-4-5@20251001"],
}

_BEDROCK_TIER_CANDIDATES: dict[str, list[str]] = {
    "opus": ["us.anthropic.claude-opus-4-1-20250805-v1:0"],
    "smart": ["us.anthropic.claude-opus-4-1-20250805-v1:0"],
    "sonnet": ["us.anthropic.claude-sonnet-4-5-20250929-v1:0"],
    "fast": ["us.anthropic.claude-sonnet-4-5-20250929-v1:0"],
    "haiku": ["us.anthropic.claude-haiku-4-5-20251001-v1:0"],
    "cheap": ["us.anthropic.claude-haiku-4-5-20251001-v1:0"],
}

_BUILTIN_TIER_CANDIDATES: dict[Backend, dict[str, list[str]]] = {
    Backend.VERTEX: _VERTEX_TIER_CANDIDATES,
    Backend.BEDROCK: _BEDROCK_TIER_CANDIDATES,
}

# A known pinned candidate ID to its tier, so resolve_alias() can correct a pinned ID (agent.model set to a Vertex
# snapshot) after the deployment moved to another backend.
_CANDIDATE_TO_TIER: dict[str, str] = {
    candidate: tier
    for table in _BUILTIN_TIER_CANDIDATES.values()
    for tier, candidates in table.items()
    for candidate in candidates
}

# Bedrock's model-ID dialect: a region-prefixed inference profile ID or the bare provider-prefixed form. Every other
# backend rejects the "anthropic." prefix.
_BEDROCK_ID_PREFIXES: tuple[str, ...] = ("anthropic.", "us.anthropic.", "eu.anthropic.", "apac.anthropic.")


# The explicit IDs SOVA ships as model defaults (sova/config/models.py), each mapped to the bare tier it replaced: a
# project that never set a model key keeps resolving to its Vertex or Bedrock candidate, instead of sending a firstParty
# ID neither serves. Literal copies keep this module a leaf; tests/test_llm_backends.py pins them to the config
# constants.
_SHIPPED_DEFAULT_TIERS: dict[str, str] = {
    "claude-opus-5-6": "opus",
    "claude-sonnet-5-6": "sonnet",
    # Earlier defaults stay: a project may have one stored in its settings.
    "claude-opus-5-5": "opus",
    "claude-sonnet-5-5": "sonnet",
}


def tier_for_known_candidate(model_id: str) -> str | None:
    """Return the tier a known Vertex/Bedrock-pinned candidate ID belongs to, else None."""
    return _CANDIDATE_TO_TIER.get(model_id)


def tier_for_shipped_default(model_id: str) -> str | None:
    """Return the tier a shipped default model ID stands in for, else None."""
    return _SHIPPED_DEFAULT_TIERS.get(model_id)


def is_anthropic_model_id(model: str) -> bool:
    """Return whether *model* names an Anthropic (Claude) model, in any backend's dialect.

    Accepts a bare tier name, a ``claude-...`` ID and a Bedrock ``[region.]anthropic.claude-...`` ID, each with or
    without litellm vendor prefixes. Every leading segment is checked, since a route can put the Anthropic marker deeper
    (``"openrouter/anthropic/claude-..."``). ``"ollama/"`` is rejected: a locally served model is not Anthropic,
    whatever its name.
    """
    if not model or model.startswith("ollama/"):
        return False
    segments = model.split("/")
    if any(segment == "anthropic" for segment in segments[:-1]):
        return True
    bare = segments[-1]
    if bare in TIER_NAMES:
        return True
    if bare.startswith("claude-"):
        return True
    return bare.startswith(_BEDROCK_ID_PREFIXES)


def is_anthropic_capable(cfg: LLMConfig) -> bool:
    """Return whether *cfg* can serve an Anthropic (Claude) model call.

    ``"claude-code"`` and ``"anthropic"`` always can. ``"vertex"``, ``"litellm"`` and ``"hybrid"`` serve any vendor, so
    ``cfg.model`` decides. ``"openai"`` and ``"ollama"`` never can, whatever a leftover ``cfg.model`` says. Gates code
    that must never silently fall through to another vendor.
    """
    if cfg.provider in ("claude-code", "anthropic"):
        return True
    if cfg.provider in ("vertex", "litellm", "hybrid"):
        return is_anthropic_model_id(cfg.model)
    return False


def _env_flag(source: Mapping[str, str], name: str) -> bool:
    """Return whether *name* is set to a truthy value in *source*."""
    return source.get(name, "").strip().lower() not in ("", "0", "false")


def routing_env_vars_present() -> bool:
    """Return whether either CLI routing env var has a truthy raw value.

    A cheap pre-check: when neither is set, ``resolve_alias()`` skips building a scrubbed environment, which needs a
    full config load.
    """
    return _env_flag(os.environ, "CLAUDE_CODE_USE_VERTEX") or _env_flag(os.environ, "CLAUDE_CODE_USE_BEDROCK")


def detect_backend(cfg: LLMConfig, env: Mapping[str, str] | None = None) -> Backend:
    """Return the model-ID dialect the active deployment actually speaks.

    *env* defaults to ``os.environ``. For a model sent to a *spawned* Claude CLI child, pass that child's own
    environment (``sova.utils.env.scrub_agent_env``): the routing vars are stripped from it unless
    ``agent.env_passthrough`` keeps them.

    Never raises: an unrecognized provider or a non-config object degrades to ``Backend.LITELLM``, which accepts
    everything.
    """
    source = os.environ if env is None else env
    try:
        provider = cfg.provider
        if provider == "claude-code":
            # The CLI's own env-based routing overrides llm.provider, so it is
            # checked first regardless of which is set.
            if _env_flag(source, "CLAUDE_CODE_USE_VERTEX"):
                return Backend.VERTEX
            if _env_flag(source, "CLAUDE_CODE_USE_BEDROCK"):
                return Backend.BEDROCK
            return Backend.FIRSTPARTY
        if provider == "anthropic":
            return Backend.FIRSTPARTY
        if provider == "vertex":
            return Backend.VERTEX
        return Backend.LITELLM
    except Exception:  # noqa: BLE001 (unreadable config degrades to the permissive backend)
        return Backend.LITELLM


def backend_can_serve(backend: Backend, model_id: str) -> bool:
    """Return whether *backend* can be sent *model_id* as-is.

    Fail-open by design (docs/model-selection-architecture.md, Q5): only what is known to be wrong is rejected, since a
    closed default would reroute a newly shipped model to a stale candidate. Three cases are known: a bare tier name on
    VERTEX/BEDROCK, an ``@``-pinned Vertex snapshot ID on FIRSTPARTY, and a Bedrock-dialect ID anywhere but BEDROCK.
    """
    if backend in (Backend.VERTEX, Backend.BEDROCK) and model_id in TIER_NAMES:
        return False
    if backend == Backend.FIRSTPARTY and "@" in model_id:
        return False
    if backend != Backend.BEDROCK and model_id.startswith(_BEDROCK_ID_PREFIXES):
        return False
    return True


def _parse_candidate_list(raw: str) -> list[str]:
    """Parse a ``tier_candidates`` value from a JSON array or a comma-separated string.

    Mirrors ``sova/settings/store.py:_cast_list()``'s tolerance (duplicated
    rather than imported: this module is a leaf, and ``sova.settings`` sits
    above ``sova.llm``).
    """
    stripped = raw.strip()
    if not stripped:
        return []
    if stripped.startswith("["):
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, list):
            return [str(item).strip() for item in parsed if str(item).strip()]
    return [item.strip() for item in stripped.split(",") if item.strip()]


def tier_candidates_for(backend: Backend, tier: str, overrides: dict[str, str] | None = None) -> list[str]:
    """Return the ordered, backend-servable candidate list for *tier*.

    ``overrides`` (``llm.tier_candidates``, keyed ``"{backend}:{tier}"``, a JSON array or comma-separated list) replace
    the built-in table for that key, unless the backend serves none of them. ``[]`` leaves the caller to pass the
    original name through unchanged.
    """
    if overrides:
        raw = overrides.get(f"{backend.value}:{tier}", "")
        override_candidates = [c for c in _parse_candidate_list(raw) if backend_can_serve(backend, c)]
        if override_candidates:
            return override_candidates

    builtin = _BUILTIN_TIER_CANDIDATES.get(backend, {}).get(tier, [])
    return [c for c in builtin if backend_can_serve(backend, c)]
