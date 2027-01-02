"""LLM client: thin delegation layer to the active provider.

All existing callers (``from sova.llm.client import invoke``) continue
to work unchanged.  The actual implementation lives in the configured
:class:`~sova.llm.provider.LLMProvider` (default: ClaudeCodeProvider).
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import os
import threading
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar
from weakref import WeakKeyDictionary

from sova.config.context import resolve_project_dir
from sova.config.loader import load_config
from sova.config.models import LLMConfig, RolesConfig
from sova.config.root import resolve_config_root
from sova.llm.backends import (
    TIER_NAMES,
    Backend,
    backend_can_serve,
    detect_backend,
    is_anthropic_model_id,
    routing_env_vars_present,
    tier_candidates_for,
    tier_for_known_candidate,
    tier_for_shipped_default,
)
from sova.llm.complexity import ComplexityTier
from sova.llm.errors import (
    BillingError,
    ContentFilteredError,
    CredentialRejectedError,
    LLMError,
    LLMInvocationError,
    ModelUnavailableError,
    is_fallback_eligible,
    note_content_filtered_models,
    note_failed_models,
    resolve_error_category,
)
from sova.llm.models import (
    CURATED_MODELS,
    BatchRequest,
    BatchResult,
    LLMResult,
    ModelInfo,
    StreamEvent,
    resolve_model_alias,
)

# At module level, so sova.llm.client.create_provider is the one patch target for reload_provider().
from sova.llm.provider import KEYRING_KEY_PROVIDERS, create_provider
from sova.utils.logging import get_logger

if TYPE_CHECKING:
    from sova.config.models import ProjectConfig
    from sova.llm.provider import LLMProvider

log = get_logger(component="llm.client")

_T = TypeVar("_T")

_provider: LLMProvider | None = None
# (llm.provider, project directory) the global provider was built from by reload_provider(). None for one injected
# with set_provider(), which a 401 must never replace.
_provider_source: tuple[str, Path] | None = None


def get_provider() -> LLMProvider:
    """Return the active LLM provider, creating a default if needed."""
    global _provider  # noqa: PLW0603
    if _provider is None:
        from sova.llm.providers.claude_code import ClaudeCodeProvider

        _provider = ClaudeCodeProvider()
    return _provider


# Multi-project server: one provider per project, from its own ``llm`` section, since the global one above is built from
# the project the server started in. Off by default: a ``sova run`` process serves one project, and tests inject a
# provider with ``set_provider()``.
_project_scoped_providers = False
_project_providers: dict[Path, tuple[str, LLMProvider]] = {}
_project_providers_lock = threading.Lock()
# Bumped by clear_project_providers(), so a build that read the config before a settings save is not cached.
_project_providers_generation = 0

# (llm.provider, llm.api_base) each provider built here was built for: a 401 retry must not send a prepared
# request anywhere else.
_provider_origins: WeakKeyDictionary[LLMProvider, tuple[str, str]] = WeakKeyDictionary()


def _build_provider(llm: LLMConfig, project_dir: Path | None) -> LLMProvider:
    built = create_provider(llm, project_dir)
    with contextlib.suppress(TypeError):  # not weak-referenceable: no recorded origin, so never retried
        _provider_origins[built] = (llm.provider, llm.api_base)
    return built


def enable_project_scoped_providers(enabled: bool = True) -> None:
    """Resolve the provider per project (multi-project server) instead of using the global one."""
    global _project_scoped_providers  # noqa: PLW0603
    _project_scoped_providers = enabled
    clear_project_providers()


def project_scoped_providers_enabled() -> bool:
    """Whether ``provider_for()`` resolves a provider per project (a multi-project server)."""
    return _project_scoped_providers


def clear_project_providers(project_dir: Path | None = None) -> None:
    """Drop *project_dir*'s provider, or every per-project provider, so the next call rebuilds it.

    A dropped provider is not closed: an in-flight call may still hold it, and it is released with its last reference.
    """
    global _project_providers_generation  # noqa: PLW0603
    root = _config_root(project_dir) if project_dir is not None else None
    with _project_providers_lock:
        _project_providers_generation += 1
        if project_dir is None:
            _project_providers.clear()
        elif root is not None:
            _project_providers.pop(root, None)


def _scoped_provider_key(cfg: ProjectConfig | None, cwd: Path | str | None) -> tuple[Path, str] | None:
    """``(project checkout, llm fingerprint)`` when *cfg* and *cwd* name a project's own provider, else None."""
    if not _project_scoped_providers or cfg is None or not cwd:
        return None
    project_dir = _config_root(cwd)
    if project_dir is None:
        return None
    return project_dir, cfg.llm.model_dump_json()


def _cached_project_provider(key: tuple[Path, str]) -> LLMProvider | None:
    with _project_providers_lock:
        cached = _project_providers.get(key[0])
    return cached[1] if cached is not None and cached[0] == key[1] else None


def provider_for(cfg: ProjectConfig | None, cwd: Path | str | None, *, generation: int | None = None) -> LLMProvider:
    """Return the provider for the project owning *cwd*, or the global provider.

    The global one unless project scoping is enabled and both the project's config and directory are known. Rebuilt when
    the project's ``llm`` section changes, so a provider switch needs no server restart.

    Building one may read the OS keyring, which can block, so it happens outside the cache lock and an event-loop caller
    uses ``provider_for_async()``. *generation* is ``_project_providers_generation`` as read before *cfg* was loaded,
    when the caller loaded it itself.
    """
    if generation is None:
        generation = _project_providers_generation
    key = _scoped_provider_key(cfg, cwd)
    if key is None or cfg is None:
        return get_provider()
    cached = _cached_project_provider(key)
    if cached is not None:
        return cached
    project_dir, fingerprint = key
    built = _build_provider(cfg.llm, project_dir)
    with _project_providers_lock:
        if generation != _project_providers_generation:
            return built  # a settings save cleared the cache meanwhile: *cfg* may be stale
        current = _project_providers.get(project_dir)
        if current is not None and current[0] == fingerprint:
            return current[1]  # another thread built it first: keep one provider per project
        _project_providers[project_dir] = (fingerprint, built)
    log.info("llm.project_provider", project=str(project_dir), provider=type(built).__name__)
    return built


async def provider_for_async(cfg: ProjectConfig | None, cwd: Path | str | None) -> LLMProvider:
    """``provider_for()`` for an event-loop caller: a provider not yet cached is built in a worker thread."""
    key = _scoped_provider_key(cfg, cwd)
    if key is None:
        return get_provider()
    cached = _cached_project_provider(key)
    if cached is not None:
        return cached
    return await asyncio.to_thread(provider_for, cfg, cwd)


def _rebuild_project_provider(failed: LLMProvider, root: Path) -> LLMProvider | None:
    """Replace *root*'s cached provider when it still is *failed*, else return the one another call already built."""
    generation = _project_providers_generation
    cfg = _try_load_config(root)
    if cfg is None or cfg.llm.provider not in KEYRING_KEY_PROVIDERS:
        return None
    with _project_providers_lock:
        current = _project_providers.get(root)
        if current is not None and current[1] is failed:
            del _project_providers[root]
    return provider_for(cfg, root, generation=generation)


def _rebuild_global_provider(failed: LLMProvider) -> LLMProvider | None:
    """``_rebuild_project_provider()`` for the global provider, always from the project it was built for."""
    global _provider  # noqa: PLW0603
    if _provider_source is None or _provider_source[0] not in KEYRING_KEY_PROVIDERS:
        return None
    if _provider is not None and _provider is not failed:
        return _provider
    provider_id, source_dir = _provider_source
    cfg = _try_load_config(source_dir)
    if cfg is None or cfg.llm.provider != provider_id:
        return None
    built = _build_provider(cfg.llm, source_dir)
    with _project_providers_lock:
        if _provider is None or _provider is failed:
            _provider = built
        return _provider


def _rebuild_rejected_provider(failed: LLMProvider, cwd: Path | str | None) -> LLMProvider | None:
    """Return a provider to retry on after *failed* was answered 401, or None when there is none to build.

    The config and the key are read again for the project whose provider it was (never the ambient directory), so
    a key rotated in the keyring by another process is picked up. None too when the settings now name another
    provider or api base: the failed request was not prepared for that destination.
    """
    try:
        root = _config_root(cwd)
        if _project_scoped_providers and root is not None:
            rebuilt = _rebuild_project_provider(failed, root)
        else:
            rebuilt = _rebuild_global_provider(failed)
    except Exception:  # noqa: BLE001 (a failed rebuild must not replace the provider's own 401)
        log.warning("llm.provider_rebuild_failed", exc_info=True)
        return None
    origin = _provider_origins.get(failed)
    if rebuilt is not None and (origin is None or _provider_origins.get(rebuilt) != origin):
        log.warning("llm.provider_retry_skipped", reason="destination_changed")
        return None
    if rebuilt is not None:
        log.info("llm.provider_rebuilt_after_401", provider=type(rebuilt).__name__, project=str(root) if root else None)
    return rebuilt


async def rebuild_rejected_provider(failed: LLMProvider, cwd: Path | str | None) -> LLMProvider | None:
    """``_rebuild_rejected_provider()`` in a worker thread: it loads config and reads the OS keyring."""
    return await asyncio.to_thread(_rebuild_rejected_provider, failed, cwd)


# A stream has no call timeout to share, so its rebuild after a 401 gets its own.
_STREAM_REBUILD_TIMEOUT = 30.0


async def _rebuild_rejected_provider_by(
    failed: LLMProvider, cwd: Path | str | None, deadline: float
) -> LLMProvider | None:
    """``rebuild_rejected_provider()``, or None once *deadline* (``time.monotonic()``) passes.

    A keyring read can block, for example on a locked keychain. Its worker thread is abandoned, not stopped.
    """
    try:
        async with asyncio.timeout(deadline - time.monotonic()):
            return await rebuild_rejected_provider(failed, cwd)
    except TimeoutError:
        log.warning("llm.provider_rebuild_timed_out", provider=type(failed).__name__)
        return None


async def call_with_auth_retry[T](
    provider: LLMProvider, call: Callable[[LLMProvider], Awaitable[T]], cwd: Path | str | None
) -> T:
    """Run *call* on *provider* and, after a 401, once more on a provider rebuilt with the current key.

    For a caller holding a cached provider itself; ``invoke()`` and its siblings already retry. Unbounded: the
    caller puts its own ``asyncio.timeout()`` around both calls and the rebuild.
    """
    try:
        return await call(provider)
    except CredentialRejectedError:
        rebuilt = await rebuild_rejected_provider(provider, cwd)
        if rebuilt is None:
            raise
    return await call(rebuilt)


def set_provider(provider: LLMProvider) -> None:
    """Replace the active LLM provider (e.g., from config at startup)."""
    global _provider, _provider_source  # noqa: PLW0603
    _provider = provider
    _provider_source = None


def reset_provider() -> None:
    """Reset the global provider to None (for testing)."""
    global _provider, _provider_source  # noqa: PLW0603
    _provider = None
    _provider_source = None


# Once per process for the reports_cost=False warning below. A module global, not a ContextVar: it is about the provider
# type installed process-wide, so it stays suppressed across reload_provider() calls.
_last_warned_provider_type: str | None = None


def reload_provider(cfg: ProjectConfig, project_dir: Path | None = None) -> None:
    """Recreate the global LLM provider from fresh config; in-flight calls keep the old one.

    Pass ``project_dir``, which scopes the keyring lookup, whenever the caller knows the project (the dashboard lifespan
    does): unset, it falls back to the request's contextvar and then the process's CWD, which may be another project's.
    """
    global _last_warned_provider_type, _provider_source  # noqa: PLW0603

    # The whole llm section, not a hand-picked subset: forwarding individual
    # kwargs is what let a new field keep applying at startup but silently stop
    # applying after a settings hot-reload (R12).
    provider = _build_provider(cfg.llm, project_dir)
    set_provider(provider)
    _provider_source = (cfg.llm.provider, resolve_project_dir(project_dir))

    # A provider that can't report real cost makes the dollar-based budget guard blind
    # (docs/model-selection-risk-assessment.md, R6). Warned once per provider type, since this runs on every settings
    # save, and again when the type changes.
    if not provider.capabilities.reports_cost:
        if cfg.llm.provider != _last_warned_provider_type:
            log.warning(
                "llm.provider_reports_cost_false",
                provider=cfg.llm.provider,
                detail="budget caps (agent.max_budget, agent.max_issue_budget) cannot be enforced "
                "reliably against this provider's reported cost; rely on the wall-clock/step-count/"
                "call-count runaway guard instead",
            )
        _last_warned_provider_type = cfg.llm.provider
    else:
        _last_warned_provider_type = None


def reset_provider_warning_state() -> None:
    """Clear the once-per-process reports_cost warning dedup (for testing)."""
    global _last_warned_provider_type  # noqa: PLW0603
    _last_warned_provider_type = None


async def reload_provider_async(cfg: ProjectConfig, project_dir: Path | None = None) -> None:
    """Async wrapper for ``reload_provider()``, safe to call from a request handler.

    Resolving ``llm.api_key`` can probe the OS keyring, which is slow on a misconfigured or headless machine and would
    block the event loop.
    """
    await asyncio.to_thread(reload_provider, cfg, project_dir)


# ---------------------------------------------------------------------------
# LLM invocation-count runaway guard (docs/model-selection-risk-assessment.md, R6)
# A ContextVar holding a *mutable* counter: a child asyncio task copies the variable but shares the object, so its calls
# count for the run, while another top-level run's own counter stays isolated.
# ---------------------------------------------------------------------------


@dataclass
class _CallCounter:
    count: int = 0


_call_counter: ContextVar[_CallCounter | None] = ContextVar("_call_counter", default=None)


def start_call_counter() -> None:
    """Install a fresh LLM invocation counter for the current run.

    Called once per run (WorkflowEngine.run(), guarded like its own
    ``_run_started_at`` so a resumed run does not reset the count mid-flight).
    """
    _call_counter.set(_CallCounter())


# The role whose run is making LLM calls, so the fallback chain can use that role's own fallbacks
# (roles.<role>_fallback_models). running_role() sets it where each role runs. The run is the scope: a task created
# inside it is that role's work, and anything outside every run reads None and walks agent.fallback_models.
_running_role: ContextVar[str | None] = ContextVar("_running_role", default=None)


@contextmanager
def running_role(role: str | None) -> Iterator[None]:
    """Mark the LLM calls made inside this block as *role*'s, for the role's fallback chain."""
    token = _running_role.set(role or None)
    try:
        yield
    finally:
        _running_role.reset(token)


def runs_as_role(role: str) -> Callable[[Callable[..., Awaitable[_T]]], Callable[..., Awaitable[_T]]]:
    """Decorate a role's async entry point so every LLM call it makes runs under ``running_role(role)``."""

    def decorate(fn: Callable[..., Awaitable[_T]]) -> Callable[..., Awaitable[_T]]:
        @functools.wraps(fn)
        async def wrapper(*args: object, **kwargs: object) -> _T:
            with running_role(role):
                return await fn(*args, **kwargs)

        return wrapper

    return decorate


def current_role() -> str | None:
    """The role whose run is making the current LLM call, or None outside every role's run."""
    return _running_role.get()


def get_call_count() -> int:
    """Return the current run's LLM invocation count, or 0 if none installed."""
    counter = _call_counter.get()
    return counter.count if counter is not None else 0


def reset_call_counter() -> None:
    """Uninstall the current run's call counter (for testing)."""
    _call_counter.set(None)


def _increment_call_counter(n: int = 1) -> None:
    """Increment the current run's LLM invocation count by *n*, a no-op if none installed.

    A run outside WorkflowEngine (the reviewer role, which doesn't call
    start_call_counter()) simply never accumulates a count, which is correct:
    the guard that reads it is only checked from WorkflowEngine's step loop.
    """
    counter = _call_counter.get()
    if counter is not None:
        counter.count += n


def _check_runaway_call_limit(cfg: ProjectConfig | None) -> None:
    """Reject a new invocation once ``runaway.max_llm_calls`` is already reached.

    WorkflowEngine checks only between steps, and one step can make many calls (a CI-fix loop). Its
    _is_runaway_failure() recognizes the "Runaway guard:" prefix, so the run is PAUSED instead of FAILED.
    """
    if cfg is None or not cfg.runaway.max_llm_calls:
        return
    if get_call_count() >= cfg.runaway.max_llm_calls:
        raise RuntimeError(f"Runaway guard: LLM call count exceeded {cfg.runaway.max_llm_calls} calls")


# ---------------------------------------------------------------------------
# Model fallback loop
# SOVA owns the fallback chain (docs/model-selection-architecture.md, Q5). The Claude CLI's --fallback-model stays as a
# fast inner layer that gets the same next hop. WorkflowEngine's own advance is off unless llm.engine_owned_fallback is
# set, so the two walks never nest.
# ---------------------------------------------------------------------------

# Floor for one attempt: a shorter slice is not worth starting.
_MIN_ATTEMPT_SECONDS = 60.0

# Sentinel for walk_model_chain()'s identity= default, distinguishing "caller
# didn't pass one, derive it from cfg" from an explicit identity=None
# ("disable the negative-availability cache for this walk").
_IDENTITY_UNSET = object()

# Per-run "Internal LLM model" override from the launch modal. Set only in the spawned ``sova run`` child's env, so
# concurrent runs cannot see each other's choice and nothing is persisted.
RUN_MODEL_OVERRIDE_ENV = "SOVA_LLM_MODEL_OVERRIDE"


def run_model_override() -> str | None:
    """Return this process's per-run LLM model override, or None when unset."""
    value = os.environ.get(RUN_MODEL_OVERRIDE_ENV, "").strip()
    return value if value else None


# Multi-candidate chains stop just short of the caller's timeout so the loop
# raises its own terminal error before the engine's outer asyncio.timeout fires
# and mislabels the failure as step_hard_timeout (which also commits WIP work).
_DEADLINE_SAFETY_MARGIN = 0.95

# Negative entries expire quickly so a model enabled mid-run is picked up
# without restarting the process.
_UNAVAILABLE_TTL_SECONDS = 300.0

# A deployment's model catalog does not change mid-session, unlike the reactive negatives above, so it lives longer.
_ENUMERATION_TTL_SECONDS = 1800.0

# (provider, model, next_hop, timeout, max_budget_usd) -> result. The provider is passed in, not re-fetched, so the
# budget-cap gate and every attempt of one walk see the same instance even if reload_provider() swaps the global.
_AttemptFn = Callable[["LLMProvider", str | None, str | None, float, Decimal | None], Awaitable[LLMResult]]

# The same with the executor already bound by the caller: walk_model_chain() drives this one for the provider path and
# for sova.core.agent_dispatch's tool path, which has no provider at all.
_ChainAttemptFn = Callable[[str | None, str | None, float, Decimal | None], Awaitable[LLMResult]]


class ModelAvailabilityCache:
    """Process-local negative cache of models that failed as unavailable.

    Filled only from ``ModelUnavailableError`` inside the fallback loop, never by probing. Keyed by
    ``(provider_identity, model)``: in a multi-project server, a model disabled on one project's deployment must not be
    skipped on another's (docs/model-selection-architecture.md, Q2).

    An optimization, never a hard gate: callers keep the last candidate even when every entry is marked.
    """

    def __init__(
        self,
        ttl_seconds: float = _UNAVAILABLE_TTL_SECONDS,
        enumeration_ttl_seconds: float = _ENUMERATION_TTL_SECONDS,
    ) -> None:
        self._ttl = ttl_seconds
        self._expiry: dict[tuple[str, str], float] = {}
        self._enumeration_ttl = enumeration_ttl_seconds
        self._enumeration: dict[str, tuple[float, list[ModelInfo]]] = {}
        self._probe_outcomes: dict[tuple[str, str], tuple[float, bool]] = {}
        self._enumeration_locks: dict[str, asyncio.Lock] = {}

    def mark_unavailable(self, identity: str, model: str | None) -> None:
        """Record *model* as unavailable on *identity* for the TTL. ``None`` has no identity."""
        if model is None:
            return
        self._expiry[(identity, model)] = time.monotonic() + self._ttl

    def is_unavailable(self, identity: str, model: str | None) -> bool:
        """Return True while *model* has a live negative entry on *identity*."""
        if model is None:
            return False
        key = (identity, model)
        expiry = self._expiry.get(key)
        if expiry is None:
            return False
        if time.monotonic() >= expiry:
            del self._expiry[key]
            return False
        return True

    def get_enumeration(self, identity: str) -> list[ModelInfo] | None:
        """Return the cached enumeration result for *identity*, or None if absent/expired.

        A fresh list each time: a caller that sorts or filters it in place would otherwise corrupt every later read.
        """
        entry = self._enumeration.get(identity)
        if entry is None:
            return None
        expiry, models = entry
        if time.monotonic() >= expiry:
            del self._enumeration[identity]
            return None
        return list(models)

    def set_enumeration(self, identity: str, models: list[ModelInfo]) -> None:
        """Cache *models* as the enumeration result for *identity* for the enumeration TTL."""
        self._enumeration[identity] = (time.monotonic() + self._enumeration_ttl, list(models))

    def get_probe_outcome(self, identity: str, model: str) -> bool | None:
        """Return a cached per-model probe outcome for *identity*, or None if absent/expired."""
        key = (identity, model)
        entry = self._probe_outcomes.get(key)
        if entry is None:
            return None
        expiry, available = entry
        if time.monotonic() >= expiry:
            del self._probe_outcomes[key]
            return None
        return available

    def set_probe_outcome(self, identity: str, model: str, available: bool) -> None:
        """Cache a per-model probe outcome for *identity*.

        A failing probe gets the short reactive TTL: ``cached_enumeration()`` serves the curated fallback uncached so
        that the next call retries, and a negative kept for the full TTL would leave that retry nothing to re-probe.
        """
        ttl = self._enumeration_ttl if available else self._ttl
        self._probe_outcomes[(identity, model)] = (time.monotonic() + ttl, available)

    def enumeration_lock(self, identity: str) -> asyncio.Lock:
        """Return a per-identity lock so concurrent enumeration calls single-flight."""
        lock = self._enumeration_locks.get(identity)
        if lock is None:
            lock = asyncio.Lock()
            self._enumeration_locks[identity] = lock
        return lock

    def clear_enumeration(self) -> None:
        """Drop every cached enumeration result, forcing the next call to re-enumerate.

        Per-model probe outcomes stay: a model that worked is a stable fact, and a failing probe expires on its own.
        """
        self._enumeration.clear()

    def reset(self) -> None:
        """Drop every entry (used by tests to avoid cross-test leakage)."""
        self._expiry.clear()
        self._enumeration.clear()
        self._probe_outcomes.clear()
        self._enumeration_locks.clear()


_availability_cache = ModelAvailabilityCache()


def get_availability_cache() -> ModelAvailabilityCache:
    """Return the process-local model availability cache."""
    return _availability_cache


def reset_availability_cache() -> None:
    """Clear the process-local availability cache (for testing)."""
    _availability_cache.reset()


def clear_enumeration() -> None:
    """Drop every cached enumeration result in the process-local availability cache.

    Every identity's, not one: an identity is provider-private, so an outside caller cannot rebuild it. Another project
    in the process only pays one extra enumeration.
    """
    _availability_cache.clear_enumeration()


async def cached_enumeration(
    identity: str,
    compute: Callable[[], Awaitable[list[ModelInfo] | None]],
) -> list[ModelInfo]:
    """Run *compute* at most once per *identity* per TTL, single-flighted.

    ``None`` from *compute* means "enumeration failed": ``CURATED_MODELS`` is returned and nothing is cached, so the
    next call retries.
    """
    cache = get_availability_cache()
    cached = cache.get_enumeration(identity)
    if cached is not None:
        return cached

    async with cache.enumeration_lock(identity):
        cached = cache.get_enumeration(identity)
        if cached is not None:
            return cached

        computed = await compute()
        if computed is None:
            return list(CURATED_MODELS)
        cache.set_enumeration(identity, computed)
        return computed


def _normalize_model(model: str | None) -> str | None:
    """Normalize *model* so aliases and native IDs compare (and cache) as one."""
    if model is None:
        return None
    return get_provider().normalize_model_name(model)


def provider_identity(cfg: ProjectConfig | None) -> str:
    """Return the availability cache's scoping key for the active deployment.

    Includes ``llm.api_base``, so two deployments of one provider type are not conflated.
    """
    if cfg is None:
        return "unknown:"
    return f"{cfg.llm.provider}:{cfg.llm.api_base}"


def _build_candidate_chain(
    primary: str | None,
    cfg: ProjectConfig | None,
    *,
    normalize: Callable[[str | None], str | None] = _normalize_model,
    prepend: str | None = None,
    role: str | None = None,
) -> list[str | None]:
    """Return the ordered chain: *primary* followed by the role's fallbacks.

    The fallbacks are the role's own ``roles.<role>_fallback_models`` when set, else ``agent.fallback_models``. *role*
    defaults to the role whose run is making the call (``current_role()``); outside every run the default list applies.
    *prepend* (the per-run override) is tried before *primary*.

    Fallbacks go through ``select_model`` as the primary already did, or every hop would send an unmapped name.
    Duplicates are found on the normalized name, while the chain keeps the names config asked for. A ``None`` primary
    means "provider default" and is never compared.

    *normalize* is the identity function for the AgentRuntime path: its executor is not the configured provider, and
    constructing one just to de-duplicate a chain is no business of that path.
    """
    chain: list[str | None] = []
    seen: set[str | None] = set()
    for head in [prepend, primary] if prepend else [primary]:
        normalized = normalize(head) if head else None
        if normalized is not None and normalized in seen:
            continue
        chain.append(head)
        if normalized is not None:
            seen.add(normalized)
    if cfg is None:
        return chain

    for entry in cfg.fallback_models_for(role if role is not None else current_role()):
        if not entry:
            continue
        candidate = select_model(entry, cfg)
        normalized = normalize(candidate)
        if normalized in seen:
            continue
        seen.add(normalized)
        chain.append(candidate)
    return chain


def _drop_unavailable(
    chain: list[str | None], identity: str, *, normalize: Callable[[str | None], str | None] = _normalize_model
) -> list[str | None]:
    """Filter cached-unavailable candidates, keeping the last one as a fail-open."""
    cache = get_availability_cache()
    kept = [model for model in chain if not cache.is_unavailable(identity, normalize(model))]
    return kept or chain[-1:]


def _raise_if_budget_cap_unsupported(provider: LLMProvider, max_budget_usd: Decimal | None) -> None:
    """Raise before invoking a provider that cannot enforce ``max_budget_usd`` itself.

    Every step passes ``max_budget - ctx.cost_usd``, so a non-positive value means the run is already over budget. A
    provider without ``supports_budget_cap`` silently ignores the parameter, so this is the only enforcement for it.
    """
    if max_budget_usd is None or max_budget_usd > 0:
        return
    if provider.capabilities.supports_budget_cap:
        return
    raise BillingError(
        f"Remaining budget ${max_budget_usd} is exhausted and "
        f"{type(provider).__name__} cannot enforce a budget cap natively"
    )


async def _invoke_with_fallback(
    attempt: _AttemptFn,
    *,
    primary: str | None,
    cfg: ProjectConfig | None,
    caller_fallback: str | None,
    timeout: float,
    max_budget_usd: Decimal | None = None,
    cwd: Path | str | None = None,
) -> LLMResult:
    """Bind the active provider to *attempt* and walk the model chain on it (``walk_model_chain()``).

    The provider is fetched once, before the budget-cap check: fetched per attempt, ``reload_provider()`` could swap in
    one that ignores the cap after the check passed. The one exception is the first 401 of the walk, which rebuilds it
    and retries the same candidate before the walk or a circuit breaker sees the failure.

    A per-run override (``run_model_override()``) is tried ahead of *primary* here and only here: it names an LLM-layer
    model, not one of the coding agent's. ``LLMResult.model`` reports the model that actually executed.
    """
    provider = await provider_for_async(cfg, cwd)
    _raise_if_budget_cap_unsupported(provider, max_budget_usd)
    override = run_model_override()
    if override:
        override = select_model(override, cfg)
        log.debug("llm.run_model_override", model=override, primary=primary)

    auth_retried = False

    async def _bound(
        candidate: str | None,
        next_hop: str | None,
        attempt_timeout: float,
        attempt_budget: Decimal | None,
    ) -> LLMResult:
        nonlocal provider, auth_retried
        deadline = time.monotonic() + attempt_timeout
        try:
            return await attempt(provider, candidate, next_hop, attempt_timeout, attempt_budget)
        except CredentialRejectedError:
            if auth_retried:
                raise
            auth_retried = True
            rebuilt = await _rebuild_rejected_provider_by(provider, cwd, deadline)
            remaining = deadline - time.monotonic()
            if rebuilt is None or remaining <= 0:
                raise
            provider = rebuilt
        return await attempt(provider, candidate, next_hop, remaining, attempt_budget)

    def _normalize(model: str | None) -> str | None:
        # The walk's de-duplication and availability cache compare names the way the provider making the
        # calls spells them, not the global one, which on a multi-project server serves another project.
        return provider.normalize_model_name(model) if model is not None else None

    return await walk_model_chain(
        _bound,
        primary=primary,
        cfg=cfg,
        caller_fallback=caller_fallback,
        timeout=timeout,
        max_budget_usd=max_budget_usd,
        normalize=_normalize,
        prepend=override,
    )


async def walk_model_chain(
    attempt: _ChainAttemptFn,
    *,
    primary: str | None,
    cfg: ProjectConfig | None,
    caller_fallback: str | None,
    timeout: float,
    max_budget_usd: Decimal | None = None,
    identity: str | None = _IDENTITY_UNSET,  # type: ignore[assignment]
    is_eligible: Callable[[Exception], bool] = is_fallback_eligible,
    normalize: Callable[[str | None], str | None] = _normalize_model,
    prepend: str | None = None,
    excluded_seconds: Callable[[], float] | None = None,
) -> LLMResult:
    """Walk the model chain until an attempt succeeds, sharing one deadline and budget.

    Every attempt gets whatever is left of ``timeout * _DEADLINE_SAFETY_MARGIN``, not a slice, so a fast failure leaves
    nearly all of it for the next hop. It also gets *max_budget_usd* in full. That cannot spend the cap repeatedly: an
    exhausted budget raises ``BillingError``, which is not fallback-eligible. A single-candidate chain calls straight
    through with the caller's values unchanged.

    Only an error that both ``is_fallback_eligible`` and *is_eligible* accept advances the chain. Eligibility follows
    the resolved category, since providers still raise a bare ``RuntimeError``. Exhaustion re-raises the last eligible
    error.

    The defaults fit the LLMProvider path. The AgentRuntime path in ``sova.core.agent_dispatch``, whose executor is not
    the configured provider, passes its own:

    - *is_eligible*: a failed agent may have edited the worktree, so the next model is safe only when the tree is
      unchanged.
    - *normalize*: the identity function, since constructing a (possibly misconfigured) provider could fail a healthy
      runtime's step.
    - *identity*: its own cache scope, or a model unavailable on one executor would be skipped on the other. ``None``
      opts out of the negative cache.

    *prepend* goes to ``_build_candidate_chain()``. The budget-cap pre-check is the caller's, since capability lives on
    the executor.
    """
    if identity is _IDENTITY_UNSET:
        identity = provider_identity(cfg)
    chain = _build_candidate_chain(primary, cfg, normalize=normalize, prepend=prepend)
    if identity is not None:
        chain = _drop_unavailable(chain, identity, normalize=normalize)
    if len(chain) == 1:
        try:
            return await attempt(chain[0], caller_fallback, timeout, max_budget_usd)
        except Exception as exc:
            note_failed_models(exc, [(str(chain[0]), resolve_error_category(exc))])
            raise

    # A running total of time no attempt's timeout counts (a wait for the check turn): the shared deadline skips it too.
    excluded = excluded_seconds or (lambda: 0.0)
    deadline = time.monotonic() + timeout * _DEADLINE_SAFETY_MARGIN - excluded()
    last_error: Exception | None = None
    filtered_models: list[str] = []
    failures: list[tuple[str, type[LLMError]]] = []

    for index, model in enumerate(chain):
        remaining = deadline + excluded() - time.monotonic()
        if last_error is not None and remaining < _MIN_ATTEMPT_SECONDS:
            log.warning("llm.fallback.budget_exhausted", model=model, remaining_s=round(remaining, 1))
            break

        # What is left, not a share: splitting the window up front would turn a slow but healthy primary into a timeout.
        attempt_timeout = remaining
        attempt_budget = max_budget_usd
        next_hop = chain[index + 1] if index + 1 < len(chain) else None

        try:
            return await attempt(model, next_hop, attempt_timeout, attempt_budget)
        except Exception as exc:
            # A later hop's error is what finally propagates, so a block by an earlier hop is recorded on it.
            category = resolve_error_category(exc)
            if category is ContentFilteredError:
                filtered_models.append(str(model))
            failures.append((str(model), category))
            if not is_fallback_eligible(exc) or not is_eligible(exc):
                note_content_filtered_models(exc, filtered_models)
                note_failed_models(exc, failures)
                raise
            # Providers still raise bare RuntimeError, so eligibility and the
            # unavailable-model signal both come from the resolved category,
            # never from the raised type alone.
            if category is ModelUnavailableError and identity is not None:
                get_availability_cache().mark_unavailable(identity, normalize(model))
            # A failed attempt reports no cost, so there is nothing to deduct.
            last_error = exc
            log.warning(
                "llm.fallback.advance",
                from_model=model,
                to_model=next_hop,
                error_type=type(exc).__name__,
                category=category.__name__,
                error=str(exc)[:200],
                exc_info=True,
            )

    if last_error is None:  # pragma: no cover (the loop always returns or sets it)
        raise LLMInvocationError("Model fallback chain produced no attempt")
    log.error("llm.fallback.exhausted", chain=[str(m) for m in chain], role=current_role(), error=str(last_error)[:200])
    note_content_filtered_models(last_error, filtered_models)
    note_failed_models(last_error, failures)
    raise last_error


async def invoke(
    prompt: str,
    *,
    model: str | None = None,
    fallback_model: str | None = None,
    task_type: str | None = None,
    cwd: Path | str | None = None,
    max_budget_usd: Decimal | None = None,
    timeout: float | None = None,
    system_prompt: str | None = None,
    max_tokens: int | None = None,
    tools: bool = False,
    untrusted_segments: Sequence[str] = (),
) -> LLMResult:
    """Run a prompt via the active LLM provider.

    Args:
        task_type: Routing category (e.g. "triage"). A configured ``llm.routing[task_type]`` entry outranks *model*. A
            local model (``ollama/*``) also needs a provider that can reach it (``litellm`` or ``hybrid``).
        tools: Opts in to a turn with tools and workspace context; see ``LLMProvider.invoke()`` for when a caller needs
            it.
        untrusted_segments: Data blocks embedded verbatim in *prompt* (a reviewed diff) that the injection guard scans
            separately and does not reject the prompt for. Allowed only with ``tools=False``: the guard protects calls
            that reach tools.
    """
    from sova.llm.guard import guard_prompt

    if untrusted_segments and tools:
        raise ValueError("untrusted_segments requires tools=False: the guard protects calls that reach tools")
    original_prompt = prompt
    # Loaded before the guard, which screens with the calling project's security settings, and shared with
    # maybe_compress.
    cfg, resolved, resolved_timeout = await prepare_invocation(
        model=model, task_type=task_type, timeout=timeout, cwd=cwd
    )
    guard_prompt(prompt, config=cfg, untrusted_segments=untrusted_segments)
    prompt = maybe_compress(prompt, cwd, cfg=cfg)

    async def _attempt(
        provider: LLMProvider,
        candidate: str | None,
        next_hop: str | None,
        attempt_timeout: float,
        attempt_budget: Decimal | None,
    ) -> LLMResult:
        return await provider.invoke(
            prompt,
            model=candidate,
            fallback_model=next_hop,
            cwd=cwd,
            max_budget_usd=attempt_budget,
            timeout=attempt_timeout,
            system_prompt=system_prompt,
            max_tokens=max_tokens,
            tools=tools,
        )

    result = await _invoke_with_fallback(
        _attempt,
        primary=resolved,
        cfg=cfg,
        caller_fallback=fallback_model,
        timeout=resolved_timeout,
        max_budget_usd=max_budget_usd,
        cwd=cwd,
    )
    # Runs once, against the winning attempt: failed attempts raise before
    # producing a result, so nothing is double-counted.
    record_compression_savings(result, original_prompt, prompt)
    return result


def record_compression_savings(result: LLMResult, original: str, compressed: str) -> None:
    """Estimate and record compression savings on *result*; public because ``sova.core.agent_dispatch`` compresses too.

    ``maybe_compress`` returns the same string object on every passthrough path, so the identity check detects "did not
    run" and leaves both columns NULL. Savings are estimated at about 4 characters per token.
    """
    if compressed is original:
        return
    result.tokens_saved = max(0, (len(original) - len(compressed)) // 4)
    result.pre_compression_input_tokens = result.input_tokens + result.tokens_saved


_resolve_config_root = resolve_config_root


def _config_root(cwd: Path | str | None) -> Path | None:
    """Return the checkout that owns *cwd*'s config, or None for the process default.

    A linked git worktree has none of its own (``.claude/sova.db`` is gitignored), and a lookup scoped to it would
    return bare defaults, silently emptying ``llm.routing`` and ``agent.fallback_models``. A directory with its own
    config source is used as-is, so a project inside a monorepo subtree resolves to itself.
    """
    if not cwd:
        return None
    # Resolved first: two spellings of one directory would be distinct lru_cache keys and repeat the git call.
    return _resolve_config_root(Path(cwd).resolve())


def reset_config_root_cache() -> None:
    """Clear the resolved-config-root cache (for testing)."""
    _resolve_config_root.cache_clear()


def _try_load_config(cwd: Path | str | None = None) -> ProjectConfig | None:
    """Load project config, returning None on failure."""
    try:
        return load_config(_config_root(cwd))
    except Exception:  # noqa: BLE001 (config may fail for many reasons (missing file, bad TOML, import errors))
        log.debug("llm.config_load_failed", exc_info=True)
        return None


async def _try_load_config_async(cwd: Path | str | None = None) -> ProjectConfig | None:
    """Async-safe wrapper for ``_try_load_config``, which may shell out to git for up to 5s."""
    return await asyncio.to_thread(_try_load_config, cwd)


# Sentinel default for the *cfg* keyword: distinguishes "caller did not load config,
# load it here" from "caller loaded it and got None", so a failed load is never
# retried against the process cwd (a different project under the dashboard server).
_CFG_UNSET = object()


def _resolve_task_type_model(
    model: str | None,
    task_type: str | None,
    *,
    cfg: ProjectConfig | None = _CFG_UNSET,  # type: ignore[assignment]
    cwd: Path | str | None = None,
) -> str | None:
    """Resolve *model* from ``llm.routing[task_type]`` when a route is configured.

    A route outranks *model*: every pipeline step passes one, so a route that lost to it could never fire. A route in
    ``agent.model``'s family is pinned to that version, as in ``route_model()``; others (``ollama/*``) are returned
    verbatim.
    """
    if not task_type:
        return model

    resolved_cfg = _try_load_config(cwd) if cfg is _CFG_UNSET else cfg
    if resolved_cfg is None:
        return model

    from sova.llm.routing import route_task_type

    routed = route_task_type(task_type, llm_config=resolved_cfg.llm, agent_model=resolved_cfg.agent.model)
    if routed is None:
        return model

    routed_model, reason = routed
    log.info("llm.task_type_route", task_type=task_type, model=routed_model, reason=reason)
    return routed_model


def resolve_alias(model: str, cfg: LLMConfig) -> str:
    """Resolve *model* through ``cfg.model_aliases``, backend-aware.

    Lookup order, in a single hop so a self-referential map cannot loop: ``"{backend}:{model}"`` (``detect_backend()``),
    the bare ``model`` key, *model* itself.

    With ``cfg.resolve_tier_aliases`` (the default), a value that is still a bare tier name, or that the backend cannot
    serve, is corrected to a concrete ID: on FIRSTPARTY through ``sova.llm.models.resolve_model_alias``, so a CLI-side
    change cannot retarget a config nobody edited, and on VERTEX/BEDROCK through the tier's candidates
    (``tier_candidates_for``). Two kinds of pinned ID count as their tier too: a known candidate whose deployment has
    since moved to another backend (``tier_for_known_candidate``), and a shipped default ID
    (``tier_for_shipped_default``), which the operator's entry for that tier governs unless one names the ID itself.
    With no servable candidate the value stays unchanged.

    The backend is detected from the environment a spawned Claude CLI child would see, not from this process's own: the
    routing vars are scrubbed from it unless ``agent.env_passthrough`` keeps them, and the child could not serve an
    ``@``-pinned Vertex ID (docs/model-selection-architecture.md).
    """
    env = None
    if cfg.provider == "claude-code" and routing_env_vars_present():
        from sova.utils.env import configured_passthrough, scrub_agent_env

        env = scrub_agent_env(passthrough=configured_passthrough())
    backend = detect_backend(cfg, env=env)
    aliases = cfg.model_aliases
    scoped_key = f"{backend.value}:{model}"
    # The tier a shipped default ID replaced, set only when an entry for that bare tier supplies the value below.
    former_tier: str | None = None
    if scoped_key in aliases:
        resolved, reason = aliases[scoped_key], "backend_scoped"
    elif model in aliases:
        resolved, reason = aliases[model], "explicit"
    elif (former_key := _former_tier_alias_key(model, backend, aliases)) is not None:
        # An unset key used to be the bare tier, so the operator's entry for that tier (``vertex:sonnet`` first,
        # then ``sonnet``) governed it. It still does, after the ID was pinned (#1381); an entry keyed by the ID
        # itself, matched above, wins over it.
        former_tier = tier_for_shipped_default(model)
        resolved = aliases[former_key]
        reason = "explicit" if former_key == former_tier else "backend_scoped"
    else:
        resolved, reason = model, "passthrough"

    if cfg.resolve_tier_aliases:
        # Without the litellm prefix added below: the candidate table stores bare IDs, so a value pinned while
        # vertex-routed would otherwise not be recognized.
        lookup_model = resolved.removeprefix("vertex_ai/")
        tier = model if model in TIER_NAMES else (former_tier or tier_for_known_candidate(lookup_model))
        needs_fix = tier is not None and (
            not backend_can_serve(backend, resolved) or (backend is Backend.FIRSTPARTY and resolved == model)
        )
        if tier is None and reason == "passthrough" and backend in (Backend.VERTEX, Backend.BEDROCK):
            # A shipped default ID (claude-sonnet-5-6) stands in for the bare tier the default used to be, so a
            # project that never set the key keeps the Vertex or Bedrock candidate it resolved to before #1381.
            # Only an unmapped value: a model_aliases entry for it is the operator's own choice and wins.
            tier = tier_for_shipped_default(resolved)
            needs_fix = tier is not None
        if needs_fix:
            if backend is Backend.FIRSTPARTY:
                candidate = resolve_model_alias(tier)
                if candidate != tier:
                    resolved = candidate
                    reason = "tier_candidate"
            elif backend in (Backend.VERTEX, Backend.BEDROCK):
                # tier_candidates_for() already drops anything this backend cannot serve.
                candidates = tier_candidates_for(backend, tier, cfg.tier_candidates)
                if candidates:
                    resolved = candidates[0]
                    # The "vertex" provider goes through LiteLLM, whose Vertex AI dialect requires the prefix. The
                    # claude-code CLI's own Vertex routing expects a bare ID, so this depends on the provider, never on
                    # the backend.
                    if cfg.provider == "vertex" and not resolved.startswith("vertex_ai/"):
                        resolved = f"vertex_ai/{resolved}"
                    reason = "tier_candidate"

    if resolved == model:
        return model

    log.info("llm.model_alias", alias=model, model=resolved, backend=backend.value, reason=reason)
    return resolved


def _former_tier_alias_key(model: str, backend: Backend, aliases: dict[str, str]) -> str | None:
    """The ``llm.model_aliases`` key an operator set for the bare tier *model* replaced, else None.

    *model* must be a shipped default ID (``tier_for_shipped_default``). The backend-scoped key is tried before the
    bare one, as ``resolve_alias()`` does for any name. A pinned shipped ID cannot be told from the default, so an
    operator who pins ``claude-sonnet-5-6`` and also maps ``sonnet`` gets that mapping for the pinned ID too.
    """
    tier = tier_for_shipped_default(model)
    if tier is None:
        return None
    return next((key for key in (f"{backend.value}:{tier}", tier) if key in aliases), None)


# Providers whose backend serves no Claude model, so a Claude model ID sent there can only fail.
_NO_CLAUDE_PROVIDERS = frozenset({"openai", "ollama"})


def resolve_bare_tier_for_provider(model: str, cfg: LLMConfig) -> tuple[str, str] | None:
    """Return ``(model_id, "alias" | "fallback")`` for a bare tier on a non-Claude provider, else None.

    Such a provider sends model strings straight to its backend, so a tier goes through ``resolve_alias()`` and, when
    that leaves it unchanged, falls back to ``cfg.model``. A shipped default ID takes the same rule, so a project that
    never set the key resolves as it did with the bare default; so does any Claude model ID under a provider that serves
    none (openai, ollama). ``ReviewerRole`` and the configured-models doctor check share this, so they cannot drift
    apart.
    """
    if cfg.provider in ("claude-code", "anthropic"):
        return None
    tier_like = model in TIER_NAMES or tier_for_shipped_default(model) is not None
    if not tier_like and not (cfg.provider in _NO_CLAUDE_PROVIDERS and is_anthropic_model_id(model)):
        return None
    resolved_id = resolve_alias(model, cfg)
    if resolved_id != model:
        return resolved_id, "alias"
    if cfg.model:
        return cfg.model, "fallback"
    return None


def select_model(model: str | None, cfg: ProjectConfig | None) -> str | None:
    """Resolve *model* through the client-side ``llm.model_aliases`` map; ``None`` means "provider default".

    Client-side on purpose: ``normalize_model_name`` is provider-owned and a no-op on the default claude-code path
    (docs/model-selection-architecture.md, Q3).
    """
    if model is None or cfg is None:
        return model

    return resolve_alias(model, cfg.llm)


def _resolve_timeout(
    timeout: float | None,
    *,
    cfg: ProjectConfig | None = _CFG_UNSET,  # type: ignore[assignment]
    cwd: Path | str | None = None,
) -> float:
    """Resolve timeout from config when None, with hardcoded fallback."""
    if timeout is not None:
        return timeout

    resolved_cfg = _try_load_config(cwd) if cfg is _CFG_UNSET else cfg
    if resolved_cfg is None:
        return 900.0

    return float(resolved_cfg.llm.cli_timeout)


async def prepare_invocation(
    *,
    model: str | None,
    task_type: str | None,
    timeout: float | None,
    cwd: Path | str | None,
) -> tuple[ProjectConfig | None, str | None, float]:
    """Run the pre-flight shared by every invocation path: ``(config, resolved model, timeout)``.

    Counts the call against ``runaway.max_llm_calls`` and rejects it when that is reached. Public because
    ``sova.core.agent_dispatch`` bypasses the ``invoke*`` entry points: without it a tool-using step would be uncounted,
    ignore ``llm.routing[task_type]``, send an unresolved alias and wait without a timeout.
    """
    cfg = await _try_load_config_async(cwd)
    _check_runaway_call_limit(cfg)
    _increment_call_counter()
    resolved = select_model(_resolve_task_type_model(model, task_type, cfg=cfg), cfg)
    return cfg, resolved, _resolve_timeout(timeout, cfg=cfg)


_DIFF_PREFIXES = ("diff --git", "--- ", "+++ ", "@@ ")
_CODE_PREFIXES = ("def ", "class ", "import ", "from ", "function ", "const ", "public ", "package ", "#include")


def classify_content_type(text: str) -> str:
    """Return a compression strategy hint from the first 100 characters; unrecognized content is "text".

    Code prefixes such as 'from ' can match natural language, which is acceptable for a fast heuristic.
    """
    head = text[:100].lstrip()
    if head.startswith(_DIFF_PREFIXES):
        return "diff"
    if head.startswith(("{", "[")):
        return "json"
    if head.startswith(_CODE_PREFIXES):
        return "code"
    return "text"


def maybe_compress(
    prompt: str,
    cwd: Path | str | None = None,
    *,
    cfg: ProjectConfig | None = _CFG_UNSET,  # type: ignore[assignment]
) -> str:
    """Compress *prompt* via Headroom when compression is enabled; unchanged on any failure.

    *cfg* saves a second config load. Its sentinel default tells "not loaded yet" from ``None`` (a failed load), which
    is not retried.
    """
    if cfg is _CFG_UNSET:
        cfg = _try_load_config(cwd)
    if cfg is None or not cfg.compression.enabled:
        return prompt

    try:
        from sova.llm.compression import compress

        return compress(prompt, content_type=classify_content_type(prompt), cwd=cwd)
    except Exception:  # noqa: BLE001 (compression is optional; any failure returns the original prompt)
        log.warning("llm.compression_failed", exc_info=True)
        return prompt


async def invoke_command(
    command: str,
    args: str = "",
    *,
    model: str | None = None,
    fallback_model: str | None = None,
    task_type: str | None = None,
    cwd: Path | str | None = None,
    max_budget_usd: Decimal | None = None,
    timeout: float | None = None,
) -> LLMResult:
    """Run a slash command via the active LLM provider.

    *task_type* (e.g. "develop") only selects the model; it is never part of the payload.
    """
    # Config is loaded before compression so args is compressed with the same
    # cfg used for timeout/chain resolution, instead of loading it twice.
    cfg, resolved, resolved_timeout = await prepare_invocation(
        model=model, task_type=task_type, timeout=timeout, cwd=cwd
    )
    if args:
        from sova.llm.guard import guard_prompt

        assembled = f"{command} {args}".strip()
        guard_prompt(assembled, config=cfg)
        args = maybe_compress(args, cwd, cfg=cfg)

    async def _attempt(
        provider: LLMProvider,
        candidate: str | None,
        next_hop: str | None,
        attempt_timeout: float,
        attempt_budget: Decimal | None,
    ) -> LLMResult:
        return await provider.invoke_command(
            command,
            args,
            model=candidate,
            fallback_model=next_hop,
            cwd=cwd,
            max_budget_usd=attempt_budget,
            timeout=attempt_timeout,
        )

    # The outer timeout stays a hard backstop; the loop's own deadline is a
    # safety margin below it, so this never fires before the chain is walked.
    async with asyncio.timeout(resolved_timeout):
        return await _invoke_with_fallback(
            _attempt,
            primary=resolved,
            cfg=cfg,
            caller_fallback=fallback_model,
            timeout=resolved_timeout,
            max_budget_usd=max_budget_usd,
            cwd=cwd,
        )


async def invoke_batch(
    requests: list[BatchRequest],
    *,
    poll_interval: int = 60,
    timeout: int = 86400,
    gcs_bucket: str = "",
    gcs_prefix: str = "sova-batch",
    cwd: Path | str | None = None,
    task_type: str | None = None,
) -> list[BatchResult]:
    """Submit a batch of prompts to a dedicated batch provider if available, else to the global one in sequence.

    *task_type* resolves a model only for requests that carry none.
    """
    if not requests:
        return []

    import dataclasses

    from sova.llm.guard import guard_prompt

    # Loaded once for the whole batch and shared with every per-request
    # resolution, so a 50-issue triage batch does not reload config 50 times.
    cfg = await _try_load_config_async(cwd)

    # The batch backends post the model straight into an HTTP body, which rejects bare aliases, so everything is
    # resolved here. Unlike in invoke(), an explicit BatchRequest.model is a genuine per-request choice and wins over
    # task_type routing.
    # Checked against the whole batch first: one submitted past the ceiling is rejected outright, not partially
    # processed.
    _check_runaway_call_limit(cfg)
    # One increment per request: each is an independent LLM invocation, even
    # though the batch backends may submit them as a single HTTP call.
    _increment_call_counter(len(requests))

    prepared: list[BatchRequest] = []
    for req in requests:
        guard_prompt(req.prompt, config=cfg)
        resolved = req.model
        if cfg is not None and not req.model:
            # Only without a model of its own: _resolve_task_type_model() lets a route outrank the model it is given.
            routed = _resolve_task_type_model(None, task_type, cfg=cfg)
            # Explicit None check, not `or`: a routed model can legitimately be
            # the empty-string "provider default" sentinel, which `or` would
            # mask by falling back to req.model.
            resolved = routed if routed is not None else req.model
        # An empty model is this dataclass's "provider default" sentinel and is
        # never aliased, the counterpart of select_model's own None handling.
        resolved = select_model(resolved, cfg) if resolved else resolved
        prepared.append(
            dataclasses.replace(
                req,
                prompt=maybe_compress(req.prompt, cwd, cfg=cfg),
                model=resolve_model_alias(resolved) if resolved else resolved,
            )
        )
    requests = prepared

    from sova.llm.providers.anthropic_batch import create_batch_provider

    batch_provider = create_batch_provider(gcs_bucket=gcs_bucket, gcs_prefix=gcs_prefix)
    if batch_provider is not None:
        return await batch_provider.invoke_batch(requests, poll_interval=poll_interval, timeout=timeout)

    provider = await provider_for_async(cfg, cwd)
    deadline = time.monotonic() + timeout
    results = await provider.invoke_batch(requests, poll_interval=poll_interval, timeout=timeout)
    return await _resend_rejected_requests(
        provider, requests, results, poll_interval=poll_interval, deadline=deadline, cwd=cwd
    )


async def _resend_rejected_requests(
    provider: LLMProvider,
    requests: list[BatchRequest],
    results: list[BatchResult],
    *,
    poll_interval: int,
    deadline: float,
    cwd: Path | str | None,
) -> list[BatchResult]:
    """Return *results* with the items answered 401 resent once on a provider rebuilt with the current key.

    *deadline* (``time.monotonic()``) covers the rebuild and the resend; past it the rejected results stand.
    """
    rejected = [index for index, item in enumerate(results) if item.credential_rejected]
    if not rejected:
        return results
    # The provider reports each item's failure instead of raising, so the 401 retry resends those items only.
    rebuilt = await _rebuild_rejected_provider_by(provider, cwd, deadline)
    remaining = deadline - time.monotonic()
    if rebuilt is None or remaining <= 0:
        return results
    retried = await rebuilt.invoke_batch(
        [requests[index] for index in rejected], poll_interval=poll_interval, timeout=remaining
    )
    for index, item in zip(rejected, retried, strict=True):
        results[index] = item
    return results


async def invoke_streaming(
    prompt: str,
    *,
    model: str | None = None,
    task_type: str | None = None,
    cwd: Path | str | None = None,
    max_budget_usd: Decimal | None = None,
) -> AsyncIterator[StreamEvent]:
    """Stream output from the active LLM provider."""
    from sova.llm.guard import guard_prompt

    # Shared by the guard, compression, routing and the alias map, and loaded before the counter increments, so the
    # call-limit check can reject first.
    cfg = await _try_load_config_async(cwd)
    guard_prompt(prompt, config=cfg)
    _check_runaway_call_limit(cfg)
    _increment_call_counter()
    prompt = maybe_compress(prompt, cwd, cfg=cfg)
    resolved = select_model(_resolve_task_type_model(model, task_type, cfg=cfg), cfg)
    provider = await provider_for_async(cfg, cwd)
    _raise_if_budget_cap_unsupported(provider, max_budget_usd)
    emitted = False
    try:
        async for event in provider.invoke_streaming(prompt, model=resolved, cwd=cwd, max_budget_usd=max_budget_usd):
            emitted = True
            yield event
        return
    except CredentialRejectedError:
        # Output already handed to the caller cannot be taken back, so only a call that failed up front is retried.
        deadline = time.monotonic() + _STREAM_REBUILD_TIMEOUT
        rebuilt = None if emitted else await _rebuild_rejected_provider_by(provider, cwd, deadline)
        if rebuilt is None:
            raise
    async for event in rebuilt.invoke_streaming(prompt, model=resolved, cwd=cwd, max_budget_usd=max_budget_usd):
        yield event


# Both the task-type key ("review") and the role name ("reviewer") are mapped:
# callers may hold either, depending on whether they read TASK_TYPE_KEYS or
# ``ctx.role`` (which dispatcher.py sets to the role's ``name``).
_ROLE_MODEL_FIELDS: dict[str, str] = {
    "researcher": "researcher_model",
    "triage": "triage_model",
    "review": "reviewer_model",
    "reviewer": "reviewer_model",
    "developer": "developer_model",
    "planner": "planner_model",
}


def resolve_model(
    role: str,
    roles_config: RolesConfig,
    *,
    complexity: ComplexityTier | None = None,
    llm_config: LLMConfig | None = None,
    agent_model: str | None = None,
) -> tuple[str, str] | None:
    """Resolve the model for a given agent role: role-specific config, then complexity routing, else None.

    *agent_model* pins a generic alias of its own family (``route_model()``). Returns ``(model_alias, reason)``.
    """
    field_name = _ROLE_MODEL_FIELDS.get(role)
    if field_name:
        value = getattr(roles_config, field_name, None)
        if value:
            return value, f"role:{role}->{value}"

    if complexity is not None:
        from sova.llm.routing import route_model

        return route_model(complexity, llm_config=llm_config, agent_model=agent_model)

    return None
