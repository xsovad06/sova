"""Daemon registries: which supervisor daemon runs for which project, the other background components, and the locks.

Services import from here rather than from ``sova.dashboard.app`` or a router: ``app.py`` populates these in its
lifespan and the services read them, so the dependency points one way. Holds the supervisor daemon registry and its
lifecycle locks, the per-project component registry (watchdog, monitors, review request loop), the starter of that
loop and the oversight agent holder.

The registry is a plain ``dict`` keyed by the resolved project path. ``app.py``'s lifespan owns the dict it
shares through ``set_daemon_registry()``, which REBINDS the module global, so every function here reads
``_daemon_registry`` at call time and never holds a reference across calls.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict

from sova.config.context import get_project_dir, resolve_project_dir_or_none
from sova.config.loader import load_config
from sova.utils import daemon_health
from sova.utils.logging import get_logger

if TYPE_CHECKING:
    from sova.config.models import ProjectConfig
    from sova.dashboard.services.merge_queue_monitor import MergeQueueMonitor
    from sova.oversight.agent import OversightAgent
    from sova.supervisor.daemon import SupervisorDaemon
    from sova.supervisor.pr_monitor import PRMonitor
    from sova.supervisor.review_requests import ReviewRequestLoop
    from sova.supervisor.watchdog import AgentWatchdog

log = get_logger(component="dashboard.service.daemon_registry")

_daemon_registry: dict[str, Any] = {}
# Lifecycle locks, keyed by the same resolved project path ``register_daemon()`` uses. Created on first use and
# dropped by ``clear_registries()`` at shutdown, so a lock never outlives the event loop that contended it.
_daemon_lifecycle_locks: dict[str, asyncio.Lock] = {}
_oversight_lifecycle_lock: asyncio.Lock | None = None


def get_registry() -> dict[str, Any]:
    """Return the live registry dict (the one ``set_daemon_registry()`` last installed)."""
    return _daemon_registry


def set_daemon_registry(registry: dict[str, Any]) -> None:
    """Called by the app lifespan to share its daemon registry."""
    global _daemon_registry  # noqa: PLW0603
    _daemon_registry = registry


def get_daemon(project_dir: Path | None = None) -> Any | None:
    """Get the daemon instance for the current project, if any.

    In single-project mode get_project_dir() returns None because no
    multi-project middleware sets the context var.  Fall back to the sole
    registry entry when exactly one daemon is registered.
    """
    pd = project_dir or get_project_dir()
    if pd is not None:
        return _daemon_registry.get(str(pd.resolve()))
    if len(_daemon_registry) == 1:
        return next(iter(_daemon_registry.values()))
    return None


def register_daemon(project_dir: Path, daemon: Any) -> None:
    """Record *daemon* as the one running for *project_dir*."""
    _daemon_registry[str(project_dir.resolve())] = daemon


def unregister_daemon(project_dir: Path | None) -> None:
    """Drop the daemon registered for *project_dir*.

    With no project dir, the sole registry entry is dropped (single-project mode); an ambiguous registry is
    left alone.
    """
    key = str(project_dir.resolve()) if project_dir else None
    if key is None and len(_daemon_registry) == 1:
        key = next(iter(_daemon_registry))
    if key is not None:
        _daemon_registry.pop(key, None)


def get_lifecycle_lock(project_dir: Path) -> asyncio.Lock:
    """Return a per-project async lock for serializing daemon lifecycle transitions.

    Keyed on the resolved path, the key ``register_daemon()`` uses, so every path that registers a daemon for a
    project takes the same lock. The project is required: a caller resolves it first, so the lock key and the
    registry key can never name different projects.
    """
    key = str(project_dir.resolve())
    if key not in _daemon_lifecycle_locks:
        _daemon_lifecycle_locks[key] = asyncio.Lock()
    return _daemon_lifecycle_locks[key]


def get_oversight_lifecycle_lock() -> asyncio.Lock:
    """Return the lock serializing oversight agent start, stop and reload (one agent per process)."""
    global _oversight_lifecycle_lock  # noqa: PLW0603
    if _oversight_lifecycle_lock is None:
        _oversight_lifecycle_lock = asyncio.Lock()
    return _oversight_lifecycle_lock


async def start_daemon(project_dir: Path, cfg: ProjectConfig) -> SupervisorDaemon:
    """Start and register *project_dir*'s supervisor daemon. The caller holds the project's lifecycle lock."""
    from sova.db.session import get_session_factory
    from sova.supervisor.daemon import SupervisorDaemon as _SupervisorDaemon

    daemon_health.register(
        project_dir, daemon_health.SUPERVISOR, enabled=True, interval_s=cfg.supervisor.poll_interval_seconds
    )
    try:
        session_factory = await get_session_factory(project_dir)
        daemon = _SupervisorDaemon(config=cfg, project_dir=project_dir, session_factory=session_factory)
        daemon.start()
    except BaseException:
        daemon_health.start_failed(project_dir, daemon_health.SUPERVISOR)
        raise
    register_daemon(project_dir, daemon)
    return daemon


async def reload_daemon_config(project_dir: Path | None) -> None:
    """Hot-reload supervisor daemon config after settings update.

    Lifecycle-aware: stops the daemon when ``supervisor.enabled`` becomes
    False, starts a new one when it becomes True. Serialized per project
    to prevent concurrent enable/disable races.

    The project is resolved once (the argument, else the context var, else the single-project mode's startup
    project) and that one key serves the lock and the registry reads and writes, so a stopped daemon is always
    unregistered and a start never overwrites another project's entry. With no project in scope (a multi-project
    request that names none) nothing is started or stopped, in either direction: the root config decides nothing
    about a project's daemon. The ``/supervisor/start`` and ``/stop`` routes take the same lock.

    Raises on lifecycle failure so the caller can report it to the UI.
    """
    from sova.runs.pool import get_default_project_dir

    project_dir = resolve_project_dir_or_none(project_dir, default_project_dir=get_default_project_dir())
    if project_dir is None:
        log.debug("settings.daemon_reload_skipped_no_project", registered=len(_daemon_registry))
        return

    async with get_lifecycle_lock(project_dir):
        cfg = await asyncio.to_thread(load_config, project_dir)
        daemon = get_daemon(project_dir)

        if not cfg.supervisor.enabled:
            # Also when no daemon is registered: one that failed to start must stop reading as stalled.
            daemon_health.mark_off(project_dir, daemon_health.SUPERVISOR)
            if daemon is not None:
                if daemon.running:
                    await daemon.stop()
                unregister_daemon(project_dir)
                log.info("settings.daemon_stopped_on_disable")
        elif daemon is not None and daemon.running:
            daemon.reload_config(cfg)
        else:
            await start_daemon(project_dir, cfg)
            log.info("settings.daemon_started_on_enable")


# ----------------------------------------------------------------------
# Background component registry and review request loop start
# ----------------------------------------------------------------------


class _DaemonComponents(TypedDict, total=False):
    """Per-project registry of background daemon instances for config reload."""

    watchdog: AgentWatchdog
    pr_monitors: list[PRMonitor]
    review_requests: ReviewRequestLoop
    merge_queue_monitors: list[MergeQueueMonitor]


_daemon_components: dict[str, _DaemonComponents] = {}


def get_daemon_components() -> dict[str, _DaemonComponents]:
    """Return the daemon component registry (keyed by resolved project path)."""
    return _daemon_components


def clear_registries() -> None:
    """Forget the component registry, the review request tasks and the lifecycle locks (app shutdown, tests).

    Mutates in place, so a holder of one of these containers never keeps a stale one. Clears the daemon health record
    too, once the lifespan has cancelled its tasks: none of them is a daemon that died.
    """
    global _oversight_lifecycle_lock  # noqa: PLW0603
    _daemon_components.clear()
    _review_request_tasks.clear()
    _daemon_lifecycle_locks.clear()
    daemon_health.clear()
    _oversight_lifecycle_lock = None


def set_daemon_components(registry: dict[str, _DaemonComponents]) -> None:
    """Replace the daemon component registry."""
    global _daemon_components  # noqa: PLW0603
    _daemon_components = registry


# Tasks started by ensure_review_request_loop(), from the lifespan scan or a later settings change. Module level
# because the settings router starts loops long after the lifespan's locals are fixed.
_review_request_tasks: list[asyncio.Task] = []


def get_review_request_tasks() -> list[asyncio.Task]:
    """A snapshot of the review request loop tasks started so far (the lifespan stops them at shutdown)."""
    return list(_review_request_tasks)


def ensure_review_request_loop(project_dir: Path, cfg: ProjectConfig) -> bool:
    """Start *project_dir*'s review request loop if its own config tracks the quota and none is registered.

    The one start path for the lifespan scan and for the settings router when ``coderabbit_quota.enabled`` is
    switched on at runtime. Returns True when a loop was started.
    """
    if not cfg.coderabbit_quota.enabled:
        return False

    from sova.core.coderabbit_requests import LOOP_INTERVAL_SECONDS
    from sova.supervisor.review_requests import ReviewRequestLoop as _ReviewRequestLoop

    key = str(project_dir.resolve())
    components = _daemon_components.setdefault(key, {})
    if "review_requests" in components:
        return False
    loop = _ReviewRequestLoop(project_dir)
    components["review_requests"] = loop
    daemon_health.register(project_dir, daemon_health.REVIEW_REQUESTS, enabled=True, interval_s=LOOP_INTERVAL_SECONDS)
    _review_request_tasks.append(asyncio.create_task(loop.run()))
    log.info("review_requests.loop_started", project=key)
    return True


# ----------------------------------------------------------------------
# Oversight agent holder
# ----------------------------------------------------------------------

_oversight_agent: OversightAgent | None = None


def set_oversight_agent(agent: OversightAgent | None) -> None:
    """Called by app.py lifespan to share the oversight agent instance."""
    global _oversight_agent  # noqa: PLW0603
    _oversight_agent = agent


def get_oversight_agent() -> OversightAgent | None:
    """Return the shared oversight agent (the oversight router and the settings reload read it)."""
    return _oversight_agent
