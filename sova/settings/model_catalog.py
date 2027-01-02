"""Models service: read-only model enumeration for the dashboard's model dropdowns.

Resolves the project's provider (``layer="llm"``) or agent runtime (``layer="runtime"``), calls its
``list_available_models()`` and caches the result per layer and project directory. The provider's own
``cached_enumeration()`` prevents duplicate probes across every caller; the cache here also saves the config load (a
blocking DB read) and the provider construction on every poll.

On the llm layer only a real answer is cached: at least one model, and a ``source`` other than ``"curated"``, the shared
fallback of an unauthenticated or misconfigured provider and of a timeout. Caching it would keep serving it for minutes
after the cause is gone. An empty list is excluded too: no provider here reports an outage as ``[]``, so nothing can
vouch that it is stable. The runtime layer caches every reachable answer (``_resolve_runtime_models()``).

``?refresh=1`` forces a new enumeration pass but keeps known-good per-model probe answers (``clear_enumeration()``);
that is intentional.
"""

from __future__ import annotations

import asyncio
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, NotRequired, TypedDict

from sova.config.loader import load_config
from sova.llm.errors import ComponentMisconfiguredError
from sova.llm.models import ModelInfo
from sova.utils.logging import get_logger

if TYPE_CHECKING:
    from sova.config.models import ProjectConfig

log = get_logger(component="dashboard.models")


class AvailableModel(TypedDict):
    """One model entry of ``GET /models/available`` (``_serialize_model()``)."""

    id: str
    family: str
    display_name: str
    tier: str


class AvailableModelsResponse(TypedDict):
    """``GET /models/available``: one layer's models and where they came from.

    ``honours_model_override`` is on the runtime layer only (``None`` when no runtime could be built).
    """

    layer: str
    provider_identity: str
    models: list[AvailableModel]
    source: str
    detail: str
    cached_at: str
    cached: bool
    honours_model_override: NotRequired[bool | None]


# 10 minutes: long enough that a dropdown polling periodically doesn't pay
# config-load/provider-construction cost every time, short enough that a
# newly authenticated account or a config fix is visible without a restart.
_MODELS_CACHE_TTL = 600.0

# Rate limit for ?refresh=1, independent of and shorter than the cache TTL
# above: a refresh is an explicit forced re-enumeration, not a cache read, so
# it gets its own, much tighter, per-project throttle.
_REFRESH_MIN_INTERVAL = 60.0

# Bounds one enumeration call; on expiry the curated list is served and nothing is cached, so the next call retries.
# It must stay above the largest single step of a provider: ClaudeCodeProvider's auth probe (15 s) plus one model probe
# (20 s), each outcome cached only after its probe returns. Below that, one slow model takes the whole window, no
# outcome is ever recorded and every poll fails the same way. test_enumeration_timeout_exceeds_claude_code_probe_bounds
# pins this.
_ENUMERATION_TIMEOUT_SECONDS = 45.0

_models_cache: dict[str, tuple[float, dict]] = {}
# project dir -> single-flight lock, mirroring setup_service's
# _auth_status_locks so concurrent cold requests for the same project share
# one enumeration pass instead of each spawning duplicate provider calls.
_models_locks: dict[str, asyncio.Lock] = {}
# project dir -> monotonic time of the last accepted ?refresh=1 call.
_last_refresh_at: dict[str, float] = {}

# How long an untouched entry stays before _prune_stale_entries() drops it, so a dashboard pointed at many directories
# does not collect one per directory forever. A large multiple of the TTL: an entry just past the TTL is only due for a
# refresh.
_PRUNE_STALE_AFTER_SECONDS = max(_MODELS_CACHE_TTL, _REFRESH_MIN_INTERVAL) * 10


def _prune_stale_entries(now: float) -> None:
    """Drop per-project cache/lock/refresh entries untouched for a long time.

    Has no ``await``, so a lock seen as free here cannot be acquired by a waiter while this runs.
    """
    for key in [k for k, (cached_at, _) in _models_cache.items() if now - cached_at > _PRUNE_STALE_AFTER_SECONDS]:
        del _models_cache[key]
    for key in [k for k, last in _last_refresh_at.items() if now - last > _PRUNE_STALE_AFTER_SECONDS]:
        del _last_refresh_at[key]
    for key in [
        k
        for k in _models_locks
        if k not in _models_cache and k not in _last_refresh_at and not _models_locks[k].locked()
    ]:
        del _models_locks[key]


class ModelsRefreshRateLimitedError(Exception):
    """Raised when ``?refresh=1`` is requested again inside the throttle window."""

    def __init__(self, retry_after_seconds: float) -> None:
        self.retry_after_seconds = max(1, round(retry_after_seconds))
        super().__init__(f"Refresh rate-limited; retry after {self.retry_after_seconds}s")


def _serialize_model(model: ModelInfo) -> AvailableModel:
    """Project a ModelInfo onto the fields this endpoint contracts to expose.

    Not a dataclass dump: a field a future ModelInfo adds must not reach the response until it is added here. ``source``
    is one top-level field instead (``_aggregate_source``).
    """
    return {
        "id": model.id,
        "family": str(model.family),
        "display_name": model.display_name,
        "tier": model.tier,
    }


def _aggregate_source(models: list[ModelInfo]) -> str:
    """Collapse every entry's ``source`` into one top-level value.

    ``"mixed"`` when the entries disagree (a provider that enumerates some backends and falls back to curated for
    others), ``"unknown"`` for an empty list, which is a legitimate answer with no entry to report a source.
    """
    sources = {model.source for model in models}
    if not sources:
        return "unknown"
    if len(sources) == 1:
        return next(iter(sources))
    return "mixed"


def _build_result(
    provider_identity: str, models: list[ModelInfo], *, layer: str, detail: str = "", source: str | None = None
) -> AvailableModelsResponse:
    """Build a freshly enumerated payload.

    ``cached`` is stored with it, so a cache read only overrides that key. ``layer`` tells a client which axis, LLM or
    runtime, produced a payload of the same shape. ``source`` defaults to ``_aggregate_source``; the runtime layer
    overrides it for an empty list, since the UI's fail-open check must tell a reachable runtime with nothing to offer
    (``"reachable"``) from an unreachable one (``"unavailable"``).
    """
    return {
        "layer": layer,
        "provider_identity": provider_identity,
        "models": [_serialize_model(m) for m in models],
        "source": source if source is not None else _aggregate_source(models),
        "detail": detail,
        "cached_at": datetime.now(timezone.utc).isoformat(),
        "cached": False,
    }


def _check_refresh_rate_limit(cache_key: str, now: float) -> None:
    last_refresh = _last_refresh_at.get(cache_key)
    if last_refresh is not None and (now - last_refresh) < _REFRESH_MIN_INTERVAL:
        raise ModelsRefreshRateLimitedError(_REFRESH_MIN_INTERVAL - (now - last_refresh))


async def get_available_models(
    project_dir: Path, *, layer: str = "llm", refresh: bool = False
) -> AvailableModelsResponse:
    """Assemble the read-only available-models payload for the dashboard.

    Cached for ``_MODELS_CACHE_TTL`` seconds, except a result with no real answer (see module docstring).
    ``refresh=True`` drops the provider-level enumeration cache first and is rate-limited per project
    (``ModelsRefreshRateLimitedError``). The two layers have separate cache keys and refresh allowances, since they
    enumerate independent credentials.
    """
    cache_key = f"{layer}:{project_dir.resolve()}"
    now = time.monotonic()
    _prune_stale_entries(now)

    if not refresh:
        cached = _models_cache.get(cache_key)
        if cached and (now - cached[0]) < _MODELS_CACHE_TTL:
            return {**cached[1], "cached": True}
    else:
        _check_refresh_rate_limit(cache_key, now)

    lock = _models_locks.setdefault(cache_key, asyncio.Lock())
    async with lock:
        # Recheck after acquiring: another task may have refreshed/populated
        # the cache, or consumed the refresh allowance, while we waited.
        now = time.monotonic()
        if not refresh:
            cached = _models_cache.get(cache_key)
            if cached and (now - cached[0]) < _MODELS_CACHE_TTL:
                return {**cached[1], "cached": True}
        else:
            _check_refresh_rate_limit(cache_key, now)

        cfg = await asyncio.to_thread(load_config, project_dir)

        if layer == "runtime":
            return await _resolve_runtime_models(cfg, refresh=refresh, cache_key=cache_key, now=now)
        return await _resolve_llm_models(cfg, project_dir, refresh=refresh, cache_key=cache_key, now=now)


async def _resolve_llm_models(
    cfg: ProjectConfig, project_dir: Path, *, refresh: bool, cache_key: str, now: float
) -> AvailableModelsResponse:
    """Enumerate layer-2 (LLM provider) models. Runs with the per-project lock already held."""
    from sova.llm.backends import detect_backend
    from sova.llm.client import clear_enumeration
    from sova.llm.models import CURATED_MODELS
    from sova.llm.provider import create_provider

    provider_identity = f"{cfg.llm.provider}:{detect_backend(cfg.llm)}"

    try:
        provider = create_provider(cfg.llm, project_dir)
    except (ValueError, ImportError) as exc:
        # The detail is the factory's author-written message for a ComponentMisconfiguredError, else a fixed one
        # (the exception's own text is logged, never returned).
        detail = (
            exc.user_message
            if isinstance(exc, ComponentMisconfiguredError)
            else "LLM provider is misconfigured or its SDK is not installed"
        )
        log.info("models.provider_unavailable", provider=provider_identity, exc_info=True)
        # A misconfigured provider or a missing SDK extra is a routine reportable state, not a service failure. No
        # refresh happened, so the refresh allowance is not spent: a retry must not be throttled.
        return _build_result(provider_identity, list(CURATED_MODELS), layer="llm", detail=detail)

    if refresh:
        # Spent only now that a refresh is really about to happen: earlier, a failed config load or provider
        # construction would throttle the retry for the full window.
        _last_refresh_at[cache_key] = now
        # After those two and inside the lock, for the same reason: this wipes every project's entries in the process,
        # so a request that fails before enumerating must not cost the others theirs.
        clear_enumeration()

    try:
        # No subprocess outlives this timeout: run() (sova/utils/shell.py) kills and reaps on asyncio.CancelledError,
        # which tests/test_shell_timeout.py pins.
        models = await asyncio.wait_for(
            provider.list_available_models(allow_probe=True),
            timeout=_ENUMERATION_TIMEOUT_SECONDS,
        )
    except TimeoutError:
        log.warning("models.enumeration_timeout", provider_identity=provider_identity)
        return _build_result(
            provider_identity,
            list(CURATED_MODELS),
            layer="llm",
            detail="Enumeration timed out; showing curated fallback",
        )

    result = _build_result(provider_identity, models, layer="llm")
    if models and result["source"] != "curated":
        # Cache its own dict: the caller gets the original, and the read
        # path's ``{**cached, "cached": True}`` is likewise a copy, so no
        # caller holds a reference into the cached entry.
        _models_cache[cache_key] = (time.monotonic(), dict(result))
    return result


def _runtime_unavailable(
    provider_identity: str, detail: str, *, honours_model_override: bool | None = None
) -> AvailableModelsResponse:
    """Report a runtime that could not be enumerated: an empty list with an ``"unavailable"`` source.

    There is no curated fallback here: a model ID's shape is specific to its runtime. ``honours_model_override`` is
    ``None`` only when there is no runtime instance to ask (an unknown runtime type).
    """
    result = _build_result(provider_identity, [], layer="runtime", detail=detail, source="unavailable")
    result["honours_model_override"] = honours_model_override
    return result


async def _resolve_runtime_models(
    cfg: ProjectConfig, *, refresh: bool, cache_key: str, now: float
) -> AvailableModelsResponse:
    """Enumerate layer-1 (agent runtime) models. Runs with the per-project lock already held.

    Payloads carry one extra key, ``honours_model_override``, from the runtime class: a runtime that ignores a caller's
    model (Codex) must render no model selector, and a client cannot derive that from a catalog.

    The runtime is built per call, not taken from the ``get_runtime()`` singleton, which is bound to the project
    configured at startup. Its own model cache therefore never carries over, and an "unavailable" answer is probed again
    on the next request.
    """
    from sova.ipc.runtime import create_runtime
    from sova.llm.models import CURATED_MODELS, classify_model_family, model_tier_for_id

    provider_identity = cfg.agent.runtime

    try:
        runtime = create_runtime(cfg.agent.runtime, codex=cfg.codex)
    except ValueError as exc:
        # Unknown runtime type: a routine reportable misconfiguration, not a
        # service failure. The refresh allowance is not spent (mirrors the
        # llm branch's create_provider failure path).
        return _runtime_unavailable(provider_identity, str(exc))

    if refresh:
        _last_refresh_at[cache_key] = now

    try:
        model_ids = await asyncio.wait_for(runtime.list_available_models(), timeout=_ENUMERATION_TIMEOUT_SECONDS)
    except TimeoutError:
        log.warning("models.enumeration_timeout", provider_identity=provider_identity)
        return _runtime_unavailable(
            provider_identity, "Enumeration timed out", honours_model_override=runtime.honours_model_override
        )

    if model_ids is None:
        # CLI missing or unauthenticated: distinct from a reachable runtime
        # that simply has no catalog of its own (see module/AgentRuntime
        # docstrings on None vs []).
        return _runtime_unavailable(
            provider_identity,
            "Runtime unavailable or unauthenticated",
            honours_model_override=runtime.honours_model_override,
        )

    # A runtime reports bare IDs: the curated display name keeps one model from having two labels across the dropdowns.
    # source "runtime" means the runtime reported the entry, not that it was probed, and not "curated", which every
    # model dropdown treats as a fallback rather than an answer.
    curated_display_names = {m.id: m.display_name for m in CURATED_MODELS}
    models = [
        ModelInfo(
            id=model_id,
            family=classify_model_family(model_id),
            tier=model_tier_for_id(model_id),
            display_name=curated_display_names.get(model_id, model_id),
            source="runtime",
        )
        for model_id in model_ids
    ]

    result = _build_result(provider_identity, models, layer="runtime", source=None if models else "reachable")
    result["honours_model_override"] = runtime.honours_model_override
    # Unlike on the llm layer, [] is a confirmed answer here: every runtime that gets this far passed check_available().
    _models_cache[cache_key] = (time.monotonic(), dict(result))
    return result
