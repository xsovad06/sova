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

# Module-level, unlike get_provider()'s lazy per-call ClaudeCodeProvider import:
# reload_provider() is the chokepoint tests patch as sova.llm.client.create_provider,
# and a name bound at import time is what makes that the correct, unambiguous
# patch target rather than sova.llm.provider.create_provider.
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


# Multi-project server: one provider per project, built from that project's own ``llm`` section. The global
# provider above is built from the project the server started in, so a project on another provider (OpenAI
# while the hub is on Claude Code) had its in-process calls (supervisor planner, batch harden, oversight)
# sent to the wrong backend with its own model names. Off by default: a ``sova run`` process serves one
# project, and tests inject a provider with ``set_provider()``.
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

    A settings save drops only the saved project's entry: the other projects' providers are still current.
    A dropped provider is not closed, as ``reload_provider()`` does not close the global one it replaces:
    no provider has a close method, and an in-flight call may still hold it, so it is released with its
    last reference.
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

    The global provider is returned unless project scoping is enabled and both the project's config and
    a directory naming the project are known. A project's provider is rebuilt when its ``llm`` section
    changes, so a provider switch in the settings needs no server restart.

    Building one may read the OS keyring, which can block, so it happens outside the cache lock and an
    event-loop caller uses ``provider_for_async()``. *generation* is ``_project_providers_generation`` as read
    before *cfg* was loaded, when the caller loaded it itself.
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


# Once-per-process dedup for the reports_cost=False warning below. A plain
# module global (not a ContextVar): the warning is about which provider TYPE
# is installed process-wide, not about a single run's context, so it must
# stay suppressed across every reload_provider() call (dashboard settings
# saves, hot-reloads) as long as the provider type hasn't actually changed.
_last_warned_provider_type: str | None = None


def reload_provider(cfg: ProjectConfig, project_dir: Path | None = None) -> None:
    """Recreate the global LLM provider from fresh config.

    Python's GIL ensures the reference swap is atomic. In-flight calls hold
    their own reference to the old provider, which stays alive via refcount.

    ``project_dir`` scopes the keyring lookup for a resolved API key (issue
    #1148) and must be passed explicitly by any caller that already knows the
    project this config was loaded for (e.g. the dashboard lifespan's
    resolved project directory, which does not match the ambient
    ``sova.config.context`` contextvar outside of a request): leaving it
    unset falls back to that contextvar, then the process's CWD, which is
    only correct when this call happens to run inside the right request or
    the right working directory.
    """
    global _last_warned_provider_type, _provider_source  # noqa: PLW0603

    # The whole llm section, not a hand-picked subset: forwarding individual
    # kwargs is what let a new field keep applying at startup but silently stop
    # applying after a settings hot-reload (R12).
    provider = _build_provider(cfg.llm, project_dir)
    set_provider(provider)
    _provider_source = (cfg.llm.provider, resolve_project_dir(project_dir))

    # Single chokepoint for the CLI callback, dashboard lifespan, and the
    # "llm" hot-reload dispatch target in settings.py: a provider that can't
    # report real cost makes the dollar-based budget guard blind (R6). Logged
    # once per provider type, not once per call: reload_provider() re-runs on
    # every dashboard settings save and every hot-reload, and a provider type
    # that already warned would otherwise re-log indefinitely. Re-warns only
    # when the provider type actually changes (e.g. litellm -> anthropic ->
    # litellm), including back to a previously-warned type, since that is a
    # genuine new swap the operator should see.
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

    ``create_provider()``'s anthropic branch resolves ``llm.api_key`` through
    ``keyring_store.resolve_secret()``, whose first call in the process probes
    the OS keyring backend (``keyring.get_keyring()``), which can be slow on a
    misconfigured or headless machine. Called synchronously, that probe blocks
    the single-threaded event loop for every other concurrent request or
    agent-poll during that first call. Offloaded to a worker thread so the
    dashboard lifespan and the settings hot-reload path never pay for it
    in-line; ``reload_provider()`` itself stays synchronous for the CLI
    callback, which runs before any event loop exists.

    ``project_dir``: see ``reload_provider()``.
    """
    await asyncio.to_thread(reload_provider, cfg, project_dir)


# ---------------------------------------------------------------------------
# LLM invocation-count runaway guard (docs/model-selection-risk-assessment.md, R6)
#
# A ContextVar holding a *mutable* counter object, not a plain int: plain-int
# ContextVars are copy-on-inherit into child asyncio tasks, so a mutation made
# inside a child task (e.g. a step's own asyncio.gather sub-tasks) would never
# propagate back to the parent run. A shared mutable object inherited by
# reference propagates correctly, while a separate top-level run that installs
# its own counter object stays isolated (required because the dashboard
# process runs batch triage concurrently with other work).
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


# The role whose run is making LLM calls, so the model fallback chain can use that role's own fallbacks
# (roles.<role>_fallback_models, #1463). Set for the duration of one role's run by running_role(), where each
# role runs: WorkflowEngine.run() (every pipeline), TriageRole.execute(), ReviewerRole.execute() (panel review
# included), PlannerRole.execute() and SupervisorPlanner.plan(). A role's run is the scope, not deferred work:
# a task created inside it is that role's work, and anything outside every scope (a CLI harden, a scheduler
# loop) reads None and walks agent.fallback_models, never another role's list.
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

    WorkflowEngine._check_runaway_guard() only checks between steps, so a
    step that issues many invoke() calls inside a single execute() (e.g.
    MonitorCIStep's CI-fix loop, AddressReviewStep's consensus loop) could
    otherwise keep dispatching provider calls past the configured ceiling.
    Checked before the counter increments and before any provider attempt, at
    every one of the four call-counting entry points (invoke, invoke_command,
    invoke_streaming, invoke_batch).

    The message is prefixed identically to _check_runaway_guard's own
    ("Runaway guard: ..."), so once this propagates up through a step's
    execute() and is stringified into StepResult.error, WorkflowEngine's
    _is_runaway_failure() recognizes it and routes the failure through the
    same PAUSED path as every other runaway trip, instead of a generic
    FAILED.

    0 disables the check (matching every other runaway limit); a missing
    config (no project resolved yet) never blocks.
    """
    if cfg is None or not cfg.runaway.max_llm_calls:
        return
    if get_call_count() >= cfg.runaway.max_llm_calls:
        raise RuntimeError(f"Runaway guard: LLM call count exceeded {cfg.runaway.max_llm_calls} calls")


# ---------------------------------------------------------------------------
# Model fallback loop
#
# SOVA owns the fallback chain (docs/model-selection-architecture.md, Q5). The
# Claude CLI's --fallback-model stays as a fast provider-internal inner layer:
# the loop hands it the same next hop it would pick itself, so both layers
# agree. WorkflowEngine's own advance is off unless llm.engine_owned_fallback
# is set, so the two walks never nest.
# ---------------------------------------------------------------------------

# Floor for one attempt: a shorter slice is not worth starting.
_MIN_ATTEMPT_SECONDS = 60.0

# Sentinel for walk_model_chain()'s identity= default, distinguishing "caller
# didn't pass one, derive it from cfg" from an explicit identity=None
# ("disable the negative-availability cache for this walk").
_IDENTITY_UNSET = object()

# Per-run "Internal LLM model" override chosen in the dashboard's launch modal.
# The dashboard sets it only in the spawned ``sova run`` child's own env (via
# ``spawn_direct(extra_env=...)``), never in its own process or in config, so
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

# Enumeration results (list_available_models()) are a positive, relatively
# stable fact, unlike the reactive negative cache above: a deployment's model
# catalog does not change mid-session, so this stays separate from
# _UNAVAILABLE_TTL_SECONDS rather than inheriting its fast-expiry lifetime.
_ENUMERATION_TTL_SECONDS = 1800.0

# (provider, model, next_hop, timeout, max_budget_usd) -> result. Lets invoke()
# and invoke_command() share one chain walk without the loop knowing which
# provider call it drives. The provider is threaded through explicitly (not
# re-fetched via get_provider() inside the closure) so the budget-cap gate and
# every attempt in one fallback walk observe the same provider instance even if
# reload_provider() swaps the global mid-walk.
_AttemptFn = Callable[["LLMProvider", str | None, str | None, float, Decimal | None], Awaitable[LLMResult]]

# (model, next_hop, timeout, max_budget_usd) -> result: the same shape with the
# executor already bound by the caller. ``walk_model_chain()`` drives this one,
# so the chain walk is shared by the provider path (which binds a provider) and
# by ``sova.core.agent_dispatch``'s tool path (which binds an AgentRuntime and
# has no provider at all).
_ChainAttemptFn = Callable[[str | None, str | None, float, Decimal | None], Awaitable[LLMResult]]


class ModelAvailabilityCache:
    """Process-local negative cache of models that failed as unavailable.

    Populated purely reactively from ``ModelUnavailableError`` caught inside the
    fallback loop: it never probes the provider, so it adds no hang surface to
    the CLI callback or to ``spawn_direct`` subprocesses. Entries are per
    process, not per issue, and are lost on resume or restart.

    Keyed by ``(provider_identity, model)`` per docs/model-selection-architecture.md
    (Q2), not by model name alone: a process hosting multiple projects
    (``sova server start --multi``) must not let a model disabled on one
    project's deployment poison the lookup for another project whose deployment
    enables it.

    The cache is an optimization, never a hard gate. Callers must keep the last
    candidate even when every entry is marked, so a stale negative entry can
    never break all LLM calls in the process.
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

        A fresh list each time, never the stored one: the cached result is
        handed straight back to callers by ``list_available_models()``, and a
        caller that sorts or filters the list in place would otherwise corrupt
        every later read for the whole enumeration TTL. ``ModelInfo`` is frozen,
        so a shallow copy is enough.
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

        A working model keeps the full enumeration TTL: that a model answers is
        a stable positive fact about the deployment. A failing probe gets the
        short reactive TTL instead (the same lifetime ``mark_unavailable()``
        uses), because a whole-list wipeout is read as an outage:
        ``cached_enumeration()`` deliberately serves the curated fallback
        without caching it so the next call retries, and pinning the negative
        probe answers for the full enumeration TTL would leave that retry with
        nothing to re-probe and silently defeat it.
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

        Deliberately narrower than ``reset()``: per-model probe outcomes
        (``set_probe_outcome()``) are left untouched, since a model that
        worked is a stable positive fact independent of which enumeration
        pass discovered it, and a failing probe already expires on its own
        short reactive TTL. A caller wanting a full re-probe of individual
        models, not just a fresh enumeration pass, must clear those too.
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

    Enumeration identity (e.g. ``LiteLLMProvider._enumeration_identity()``,
    which embeds ``api_base`` and a key fingerprint) is provider-private and
    not reconstructible by an outside caller, so a forced refresh clears
    every identity's entry rather than one. In a multi-project process the
    only cost to another project sharing it is one extra re-enumeration on
    its next poll.
    """
    _availability_cache.clear_enumeration()


async def cached_enumeration(
    identity: str,
    compute: Callable[[], Awaitable[list[ModelInfo] | None]],
) -> list[ModelInfo]:
    """Run *compute* at most once per *identity* per TTL, single-flighted.

    Every provider that implements ``list_available_models()`` needs the same
    check-cache / take-per-identity-lock / re-check / compute / store sequence,
    so it lives here next to the cache rather than being hand-rolled per
    provider. A ``compute`` returning ``None`` means "enumeration failed":
    ``CURATED_MODELS`` is returned and nothing is cached, so the next call
    retries instead of pinning the fallback for the whole TTL.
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

    Combines ``llm.provider`` and ``llm.api_base`` so two projects on the same
    provider type but different deployments (e.g. two Vertex projects) are
    never conflated, and a missing config degrades to a single shared identity
    rather than raising.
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

    The fallbacks are ``cfg.fallback_models_for(role)``: the role's own ``roles.<role>_fallback_models`` when
    set, else ``agent.fallback_models``. *role* defaults to the role whose run is making the call
    (``current_role()``); outside every role's run there is none, so the default list applies.

    *prepend*, when set (the per-run override, see ``run_model_override()``),
    goes ahead of *primary* so the override is tried first and the configured
    chain still follows it if the override hits a fallback-eligible error.

    Fallback candidates go through ``select_model`` for the same reason the
    primary does at the call sites: an alias map that resolved only the primary
    would leave every fallback hop sending an unmapped name to the provider.
    The primary arrives already resolved, and a second lookup is a no-op because
    resolution is a single hop.

    De-duplication runs on the normalized name so an alias cannot repeat the
    model it resolves to, matching ``WorkflowEngine._advance_fallback``'s
    skip-duplicates behavior. A ``None`` primary means "provider default": it is
    never normalized and never compared against a named model. Candidates are
    appended unnormalized so what reaches the provider is exactly what config
    asked for.

    *normalize* defaults to ``_normalize_model`` (``get_provider().normalize_model_name``)
    on the LLMProvider path, but ``walk_model_chain()``'s AgentRuntime caller
    passes the identity function instead: that path's executor is not the
    configured provider, and reaching for one just to de-duplicate a chain
    the runtime will walk itself is a provider construction (and its
    normalization rules) the runtime path has no business paying for.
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

    Every step passes ``max_budget - ctx.cost_usd`` as *max_budget_usd*, so a
    non-positive value means the run is already over budget. When
    ``provider.capabilities.supports_budget_cap`` is True (claude-code today,
    via ``--max-budget-usd``), this is a no-op: the provider handles its own
    enforcement, including today's behavior for a non-positive value, so
    defaults stay unchanged for the default provider. Every other provider
    silently ignores the parameter, so this pre-invoke check is the only
    enforcement point left for it.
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
    """Bind the active provider to *attempt* and walk the model chain on it.

    The provider is fetched exactly once, before the budget-cap check, and that
    same instance is threaded into every attempt in the walk.
    ``get_provider()`` called again per-attempt would let ``reload_provider()``
    swap in a different provider mid-walk (e.g. a cap-supporting one to a
    LiteLLM instance that ignores ``max_budget_usd``) after the check already
    passed against the old one.

    See ``walk_model_chain()`` for the walk itself, which this shares with the
    AgentRuntime path in ``sova.core.agent_dispatch``.

    A per-run override (``run_model_override()``) is tried ahead of *primary*
    here and only here: it names an LLM-layer model, while the AgentRuntime
    path walks the coding agent's own model namespace. ``LLMResult.model``
    still comes from whichever attempt succeeded, so a run that falls back off
    the override reports the model that actually executed.

    The one exception to the single provider: the first 401 of the walk rebuilds
    it and retries the same candidate, before the walk (or any circuit breaker
    around it) sees the failure. Later candidates use the rebuilt provider.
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

    *prepend* is forwarded to ``_build_candidate_chain()``; only
    ``_invoke_with_fallback()`` sets it (the per-run override).

    *is_eligible* defaults to ``is_fallback_eligible`` (the LLMProvider path's
    behavior, unchanged). The AgentRuntime path in ``sova.core.agent_dispatch``
    passes a stricter predicate: a failed attempt there is a real coding agent
    that may have already edited the worktree, so advancing to the next model
    is only safe when the tree is provably unchanged since the walk started.
    Both the type-based classification ``is_fallback_eligible`` performs and
    *is_eligible* must agree an error is retryable before the chain advances.

    *normalize* defaults to ``_normalize_model`` (``get_provider().normalize_model_name``),
    correct for the LLMProvider path where the executor *is* the configured
    provider. The AgentRuntime path passes the identity function instead: its
    executor is not the configured provider (independently configurable via
    ``agent.runtime``), so reaching for one here just to de-duplicate or
    availability-filter the chain would construct a provider the runtime
    path never otherwise needs, and a provider that fails to construct (e.g.
    a misconfigured optional dependency) would then fail a tool-using step
    whose runtime is perfectly healthy.

    *identity* scopes the negative-availability cache (``mark_unavailable()``/
    ``is_unavailable()``). It defaults to ``provider_identity(cfg)``, correct
    for the LLMProvider path where the executor *is* the configured provider.
    The AgentRuntime path in ``sova.core.agent_dispatch`` executes through a
    different component (``agent.runtime``, independently configurable from
    ``llm.provider``) and must pass its own runtime-scoped identity instead:
    reusing the provider's identity would let a model marked unavailable on
    one executor silently suppress it on the other, even though the two can
    disagree on what the model actually supports. Passing ``identity=None``
    opts out of the negative cache entirely (every call treated as a fresh
    probe).

    A single-candidate chain (the default, empty ``agent.fallback_models``)
    delegates straight through with the timeout, *max_budget_usd*, and the
    caller-supplied *caller_fallback* unchanged, so the no-fallback path stays
    identical to a direct provider call.

    Multi-candidate chains share one deadline of ``timeout *
    _DEADLINE_SAFETY_MARGIN``, and every attempt gets whatever is left of it
    rather than a per-candidate slice. The primary therefore runs with the full
    window the caller configured; a fast failure leaves nearly all of it for the
    next hop, and a primary that consumes the whole deadline legitimately spent
    the caller's time, so no fallback follows. Each attempt also receives the
    chain's next hop as its provider-level fallback, so the CLI's inner fallback
    agrees with this one.

    A caller-supplied *max_budget_usd* is passed to each attempt in full, for
    the same reason: pre-dividing it would silently halve the ceiling the caller
    set. This cannot spend the cap repeatedly, because an exhausted budget
    raises ``BillingError``, which is not fallback-eligible and re-raises before
    another candidate is tried.

    Only errors accepted by ``is_fallback_eligible`` advance the chain; anything
    else re-raises immediately. Eligibility is category-based, not type-based,
    so the bare ``RuntimeError`` every provider still raises is classified from
    its message rather than dropping straight through. Exhaustion re-raises the
    last eligible error.

    The executor (a provider, or an AgentRuntime for the tool path) is bound
    into *attempt* by the caller, and the caller is also responsible for its
    own budget-cap pre-check: capability lives on the executor, which this walk
    deliberately knows nothing about.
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

        # Every attempt gets what is left of the shared deadline, so the
        # primary runs with the whole window the caller asked for. Splitting
        # the window across candidates up front instead would hand the model
        # that almost always succeeds a fraction of the configured timeout
        # (half of it with a single fallback entry), turning a slow-but-healthy
        # call into a timeout. A fast failure still leaves nearly the full
        # window for the next hop, and a primary that burns the whole deadline
        # has genuinely spent the caller's budget, so there is nothing left to
        # fall back with, which is the correct outcome, not a lost chance.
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
            # The chain cannot spend the cap repeatedly: budget exhaustion
            # raises BillingError, which is not fallback-eligible and re-raises
            # above before another candidate is tried.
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
        task_type: Routing category (e.g. "triage", "harden", "planner").
            When set, a configured ``llm.routing[task_type]`` entry selects the
            model, outranking *model*. Under the default empty ``llm.routing``
            no key matches and *model* is used unchanged. Routing to a local
            model (``ollama/*``) additionally requires a provider that can reach
            it (``litellm`` or ``hybrid``).
        system_prompt: Optional system prompt for the LLM call.
        max_tokens: Optional max output tokens (provider-dependent).
        tools: ``True`` opts in to a turn with tools and workspace context. The default is a
            tool-free, hook-free turn; see ``LLMProvider.invoke()`` for when a caller needs tools.
        untrusted_segments: Data blocks embedded verbatim in *prompt* (a reviewed diff) that the
            injection guard scans separately and does not reject the prompt for; everything else in
            the prompt stays fully guarded. Allowed only with ``tools=False``: the guard protects
            calls that reach tools, so a data block is exempt only on a tool-free turn.
    """
    from sova.llm.guard import guard_prompt

    if untrusted_segments and tools:
        raise ValueError("untrusted_segments requires tools=False: the guard protects calls that reach tools")
    original_prompt = prompt
    # Config is loaded unconditionally, and before the guard and compression: the guard screens with the
    # calling project's security settings, the fallback chain lives in agent.fallback_models (needed even
    # when both model and timeout are supplied), and reusing the returned config in maybe_compress avoids
    # loading it twice per call.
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
    """Estimate and record compression savings on *result*.

    Public because ``sova.core.agent_dispatch`` needs it too: the AgentRuntime
    path also calls ``maybe_compress()`` on its (often large) prompts, and
    without this call its compression savings would silently read zero in the
    same way the LLM call itself would have if it had skipped
    ``prepare_invocation()``.

    ``maybe_compress`` returns the exact same string object on every passthrough
    path (compression disabled, unavailable, below ``min_chars``, or Headroom
    error), so an identity check reliably detects "compression did not run" and
    leaves both columns NULL. When compression ran, ``tokens_saved`` is estimated
    from the character delta (~4 chars/token) and clamped at 0 for net-zero or
    expanded payloads.
    """
    if compressed is original:
        return
    result.tokens_saved = max(0, (len(original) - len(compressed)) // 4)
    result.pre_compression_input_tokens = result.input_tokens + result.tokens_saved


_resolve_config_root = resolve_config_root


def _config_root(cwd: Path | str | None) -> Path | None:
    """Return the checkout that owns *cwd*'s config, or None for the process default.

    A linked git worktree carries no config of its own: ``.claude/sova.db`` is
    gitignored. Pipeline steps pass
    ``ctx.working_dir`` (that worktree) as *cwd*, so a lookup scoped to it
    returned bare defaults and silently emptied ``llm.routing``,
    ``agent.fallback_models``, and ``compression`` for every worktree-scoped
    step, which is what kept task-type routing dead in the pipeline.

    A directory that holds its own config source is used as-is, so a project
    installed inside a monorepo subtree keeps resolving to itself. Only a
    directory with neither source resolves upward, which is the worktree case.
    """
    if not cwd:
        return None
    # Resolved before the cache lookup: two spellings of the same directory
    # (relative vs. absolute, or a symlinked worktree path) would otherwise be
    # distinct lru_cache keys, repeating the git shell-out and consuming the
    # bounded cache faster. load_config() resolves its own project_dir anyway,
    # so this is the same normalization the loader would apply regardless.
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
    """Async-safe wrapper for ``_try_load_config``.

    ``_config_root`` may shell out to git (``_resolve_primary_root``, a
    blocking ``subprocess.run``) on a worktree cwd with no config of its own,
    which every pipeline step now passes. Run on the event loop, that call
    would stall it (and any concurrent cancellation) for up to its 5s
    timeout. Offloaded to a worker thread so the four ``invoke*`` entry
    points never block on it directly.
    """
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

    A configured route outranks *model*. It has to: every pipeline step passes
    ``model=ctx.resolved_model or ctx.config.agent.model``, so a route that lost
    to an explicit model could never fire. Under the default empty
    ``llm.routing`` no key matches and *model* is returned untouched, which keeps
    resolution identical to having no routing at all.

    A matched route is pinned to ``agent.model`` when the two share a model
    family, mirroring ``route_model()`` so a bare alias is never handed to the
    CLI to resolve into a version the deployment may not have. Routes to
    non-family models (``ollama/*`` and other third-party IDs) are returned
    verbatim, so local-model offloading is unaffected.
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

    Shared by ``select_model`` (which holds a full ``ProjectConfig`` and passes
    ``cfg.llm``) and ``create_provider`` (which only ever holds the ``llm``
    section already, so it passes it straight through); both call paths
    share this one signature.

    Lookup order:

    1. ``"{backend}:{model}"`` in ``cfg.model_aliases``, where *backend* is
       ``sova.llm.backends.detect_backend(cfg)``. A key scoped to a different
       backend is never matched (``"vertex:sonnet"`` never fires on
       firstParty).
    2. The bare ``model`` key (today's lookup), unchanged.
    3. *model* itself, unmapped.

    Resolution is still a single hop: the value found above is never chased
    further, which keeps a self-referential map from looping.

    When ``cfg.resolve_tier_aliases`` is set (the default) and the value found
    above either is still an unresolved generic tier name or cannot be served
    by the detected backend, it is corrected to a servable, concrete ID:

    - On FIRSTPARTY, via ``sova.llm.models.resolve_model_alias`` (the same
      subscription-valid mapping ``normalize_model_name`` and the cost model
      use), so a bare tier name is resolved by SOVA itself rather than left
      for the Claude CLI to resolve: a CLI-side alias-resolution change must
      not silently retarget a config nobody edited (issue #619).
    - On VERTEX/BEDROCK, via that tier's ordered candidate list
      (``tier_candidates_for``).

    The tier is normally *model* itself (one of ``sova.llm.backends.TIER_NAMES``),
    but a pinned candidate ID reached directly (not through a tier alias,
    e.g. ``agent.model`` set to a Vertex snapshot ID) is also recognized via
    ``tier_for_known_candidate``, so a pinned value whose backend has since
    drifted (#1029: pinned while Vertex-routed, then the deployment moved to
    firstParty/Bedrock without the pinned value being updated) is corrected
    the same way. A shipped default ID (``claude-sonnet-5-6``,
    ``tier_for_shipped_default``) stands in for the bare tier default it
    replaced (#1381): an entry for that tier (``"{backend}:sonnet"``, then
    ``"sonnet"``) governs it when none is keyed by the ID itself, and reached
    unmapped on VERTEX/BEDROCK it takes the tier's candidate. If no candidate
    is servable either, the value found above is returned unchanged rather
    than ``None``.

    An unmapped name, or a name mapped to itself, passes through unchanged and
    is never logged, so the default empty map reproduces today's resolution
    exactly.

    Backend detection reads the environment a spawned Claude CLI child would
    actually see, not this (parent) process's own ``os.environ``: only the
    ``claude-code`` provider ever spawns that child, and
    ``sova.ipc.runtime``/``sova.llm.providers.claude_code`` scrub
    ``CLAUDE_CODE_USE_VERTEX``/``CLAUDE_CODE_USE_BEDROCK`` from its
    environment unless ``agent.env_passthrough`` opts them back in. Reading
    the raw parent environment here could detect VERTEX/BEDROCK, resolve an
    ``@``-pinned Vertex ID, and hand it to a child that actually runs
    FIRSTPARTY once scrubbed, where that ID is not servable (CodeRabbit,
    PR #1106). ``routing_env_vars_present()`` is a raw-``os.environ``
    pre-check so the (otherwise per-call) config load behind
    ``configured_passthrough()`` is only paid when one of the two vars is
    actually set.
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
        # A value pinned while vertex-routed (cfg.provider == "vertex", e.g.
        # "vertex_ai/claude-sonnet-4-5@20250929") carries the litellm
        # "vertex_ai/" prefix this module adds below. The candidate table
        # stores bare IDs, so the prefix must be stripped before the
        # known-candidate lookup or a pinned value whose backend has since
        # drifted off vertex is never recognized (CodeRabbit, PR #1106).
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
                    # cfg.provider == "vertex" means create_provider() routes
                    # through LiteLLMProvider, which forwards the model ID to
                    # litellm unchanged; litellm's Vertex AI dialect requires
                    # the "vertex_ai/" prefix (see _VENDOR_MODEL_EXAMPLES in
                    # sova/config/models.py). Backend.VERTEX also covers the
                    # claude-code CLI's own env-based Vertex routing, which
                    # expects a bare ID, so the prefix is scoped to the
                    # "vertex" provider only, never the backend as a whole
                    # (CodeRabbit, PR #1106).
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

    The one rule for a bare tier name (``sonnet``) under a provider that sends model strings straight to its
    backend (anything but claude-code and anthropic): run it through ``resolve_alias()``, and when that leaves
    it unchanged, fall back to ``cfg.model`` if one is set. A shipped default ID (``claude-sonnet-5-6``,
    ``tier_for_shipped_default``) takes the same rule on every such provider, so a project that never set the
    key resolves exactly as it did with the bare ``sonnet`` default (a Vertex or Bedrock candidate, else
    ``cfg.model``), and so does any Claude model ID under a provider that serves no Claude model (openai,
    ollama) (#1126, #1381).
    ``ReviewerRole`` applies it to the reviewer model and the configured-models doctor check applies it to
    ``roles.reviewer_model``, so they cannot drift apart. Returns None when the rule does not apply (Claude
    provider, not a tier, or nothing to substitute).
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
    """Resolve *model* through the client-side ``llm.model_aliases`` map.

    Alias resolution is client-side on purpose. ``normalize_model_name`` is
    provider-owned and a no-op on the default claude-code path, so it cannot
    serve as the alias layer (docs/model-selection-architecture.md, Q3).

    Takes the whole project config, like its sibling resolvers
    (``_resolve_task_type_model``, ``_resolve_timeout``): every call site
    already holds one, and the resolution paths folded in below read outside
    the ``llm`` section.

    A ``None`` model means "provider default" and is never aliased; an unmapped
    name passes through unchanged, so the default empty map reproduces today's
    resolution exactly.

    Scope: today this applies the alias map only. PR4 (#913) folds task-type,
    role and complexity resolution into this same function to make it the single
    precedence choke point the architecture doc describes; until then the other
    resolution paths stay where they are (``_resolve_task_type_model`` here,
    ``resolve_model``/``route_model`` in sova/llm/routing.py).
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
    """Run the pre-flight shared by every invocation path and resolve model/timeout.

    Returns the loaded config (so a caller that also compresses its payload
    does not reload it), the routed and alias-resolved model, and the
    config-defaulted timeout. Counts the call against ``runaway.max_llm_calls``
    and rejects it if that ceiling is already reached, before any provider or
    runtime attempt.

    Public because ``sova.core.agent_dispatch`` needs the identical pre-flight
    for its AgentRuntime path, which bypasses the ``invoke*`` entry points
    entirely. Reaching the runtime without it would leave a tool-using step
    uncounted by the runaway guard, silently ignore a configured
    ``llm.routing[task_type]`` route (which outranks the ``model`` every
    pipeline step passes, so dropping it disables routing for that step), hand
    an unresolved alias to a backend that cannot serve it (the #1033 failure
    mode), and wait without a timeout when the caller supplied none.
    """
    cfg = await _try_load_config_async(cwd)
    _check_runaway_call_limit(cfg)
    _increment_call_counter()
    resolved = select_model(_resolve_task_type_model(model, task_type, cfg=cfg), cfg)
    return cfg, resolved, _resolve_timeout(timeout, cfg=cfg)


_DIFF_PREFIXES = ("diff --git", "--- ", "+++ ", "@@ ")
_CODE_PREFIXES = ("def ", "class ", "import ", "from ", "function ", "const ", "public ", "package ", "#include")


def classify_content_type(text: str) -> str:
    """Return a fast compression strategy hint from the payload prefix.

    Only the first 100 characters are inspected so classification stays cheap on
    large payloads. Unrecognized content falls back to "text".

    Design tradeoffs:
    - Code prefixes like 'from ' may match natural language ('from the perspective
      of...'), optimizing for precision over recall. Ambiguous cases fall back to
      'text', which is acceptable for a fast heuristic.
    - Prompts with >100 leading spaces may be misclassified as 'text' after
      slice+strip produces empty string. This pathological edge case is acceptable
      given the function's goal of fast classification.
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
    """Compress *prompt* via Headroom when compression is enabled.

    Gated on ``compression.enabled`` so the optional ``headroom-ai`` import path
    is never touched when disabled. Returns the prompt unchanged on any failure,
    so compression can never break the LLM call path.

    *cfg* lets a caller that already loaded config (e.g. ``invoke()``) pass it
    straight through instead of triggering a second ``load_config()`` round
    trip. The sentinel default (rather than ``None``) distinguishes "caller
    didn't load config, load it here" from "caller loaded it and got None
    (load failure)", so a failed load is never retried pointlessly.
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

    Args:
        task_type: Routing category (e.g. "develop", "review"). A routing
            key only, never part of the payload: it is neither appended to
            *command*/*args* nor compressed.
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
    """Submit a batch of prompts. Uses a dedicated batch provider if available,
    otherwise falls back to the global provider's sequential default.

    Args:
        task_type: Routing category (e.g. "triage"). Used to resolve a model for
            requests that carry none; an explicit ``BatchRequest.model`` wins.
    """
    if not requests:
        return []

    import dataclasses

    from sova.llm.guard import guard_prompt

    # Loaded once for the whole batch and shared with every per-request
    # resolution, so a 50-issue triage batch does not reload config 50 times.
    cfg = await _try_load_config_async(cwd)

    # The batch backends post the model straight into an HTTP request body,
    # which (unlike the Claude CLI) rejects bare aliases. Resolve task-type
    # routing, the client-side alias map (matching invoke()/invoke_streaming()),
    # and the hardcoded tier expansion here so both backends are covered at the
    # one choke point.
    #
    # Unlike invoke()'s "route outranks model" contract (pipeline steps always
    # pass a default model, so the route would never fire otherwise), an
    # explicit BatchRequest.model is a genuine per-request caller choice and
    # must win over task_type routing: routing only fills in for requests that
    # carry none. _resolve_task_type_model() is therefore only consulted when
    # req.model is empty, rather than delegating priority to its own contract.
    #
    # When cfg failed to load, routing can never resolve anything anyway, so
    # the call is skipped entirely rather than made once per request: cfg=None
    # is indistinguishable from "not passed" to that helper, and it would
    # otherwise retry _try_load_config(cwd=None) on every iteration, silently
    # reloading from the wrong cwd besides.
    # Checked once against the whole batch, before any request is prepared or
    # dispatched: a batch submitted once the ceiling is already reached is
    # rejected outright rather than partially processed.
    _check_runaway_call_limit(cfg)
    # One increment per request: each is an independent LLM invocation, even
    # though the batch backends may submit them as a single HTTP call.
    _increment_call_counter(len(requests))

    prepared: list[BatchRequest] = []
    for req in requests:
        guard_prompt(req.prompt, config=cfg)
        resolved = req.model
        if cfg is not None and not req.model:
            # Only consulted when req.model is empty: _resolve_task_type_model()
            # itself lets a configured route outrank whatever model it is given
            # (see its docstring), so calling it with a non-empty req.model would
            # let routing override an explicit per-request choice regardless of
            # this function's own precedence contract.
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

    # Loaded once and shared, matching invoke(): the guard, compression, task-type routing
    # and the alias map all need it, and each would otherwise reload it. Also
    # needed before the counter increments, so the runaway call-limit check
    # can reject the invocation before any provider attempt.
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
    """Resolve the model for a given agent role.

    Priority: role-specific config > complexity-based routing > None.

    Args:
        agent_model: pinned model from ``agent.model`` config. Passed through
            to ``route_model()`` so generic aliases are replaced with the
            pinned version when they share the same family.

    Returns:
        (model_alias, reason) tuple, or None if no model is resolved.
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
