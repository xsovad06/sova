"""SOVA Dashboard: FastAPI app factory.

Supports two modes:
- Single-project: `create_app(project_dir=Path(...))` (current behavior)
- Multi-project: `create_app(multi_project=True)` (uses project registry)
- Auto-detect: `create_app()`, multi if registry has projects, else single (CWD)
"""

from __future__ import annotations

import asyncio
import os
import sys
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

if TYPE_CHECKING:
    from sova.config.loader import ProjectConfig
    from sova.dashboard.services.merge_queue_monitor import MergeQueueMonitor
    from sova.monitoring.cross_project import MetricsSnapshotWriter
    from sova.oversight.agent import OversightAgent
    from sova.supervisor.daemon import SupervisorDaemon
    from sova.supervisor.pr_monitor import PRMonitor
    from sova.supervisor.watchdog import AgentWatchdog

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from markupsafe import Markup
from pydantic import BaseModel
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware

from sova.adapters.priority import Priority
from sova.config.legacy_toml import LegacyConfigError, import_legacy_config
from sova.config.loader import load_config
from sova.config.registry import (
    SHARED_DATABASE_MESSAGE,
    RegistryUnreadableError,
    SharedDatabaseError,
    check_database_isolation,
    get_project_path,
    has_projects,
    list_projects,
)
from sova.config.settings_meta import GROUPS as SETTING_GROUPS
from sova.config.settings_meta import SECTION_LABELS, SECTIONS, SUPERVISOR_SWITCH_GROUPS, sections_page_data
from sova.config.settings_meta import get_meta as get_setting_meta
from sova.dashboard.config_errors import legacy_import_detail
from sova.dashboard.display import display_json
from sova.dashboard.navigation import NavLink, nav_links
from sova.dashboard.project import NO_PROJECT_DETAIL
from sova.dashboard.rate_limit import API_RATE_LIMITER_STATE, ApiRateLimiter, rate_limit_dependency, rate_limit_key
from sova.dashboard.routers import (
    agents,
    auth,
    briefing,
    commands,
    conversations,
    costs,
    dependencies,
    dependency_health,
    feed,
    fleet_insights,
    handoff,
    health,
    issues,
    lifecycle,
    mcp,
    models,
    oversight,
    overview,
    prs,
    queue,
    quota,
    reliability,
    resources,
    runs,
    settings,
    setup,
    spec,
    supervisor,
    tasks,
    work,
)
from sova.dashboard.run_hooks import register_dashboard_run_hooks
from sova.dashboard.security import (
    CSRF_SECRET_MIN_DISTINCT_CHARS,
    CSRF_SECRET_MIN_LENGTH,
    FAIL_CLOSED_DETAIL,
    CsrfCookieRefreshMiddleware,
    ProxyIdentityMiddleware,
    build_allowed_hosts,
    build_allowed_origins,
    is_fail_closed_exempt,
    is_strong_csrf_secret,
    is_wildcard_host,
    issue_csrf_cookie,
    proxy_hostnames,
    require_same_origin_csrf,
)
from sova.dashboard.services import awareness_service, feed_narration, maintenance_service, setup_service
from sova.dashboard.services.conversation_service import mark_interrupted_turns
from sova.dashboard.services.daemon_registry import (
    clear_registries,
    ensure_review_request_loop,
    get_daemon_components,
    get_review_request_tasks,
)
from sova.dashboard.services.editor_service import EditorUnavailableError
from sova.dashboard.services.work_service import _TERMINAL
from sova.db.health import check_db_health
from sova.db.session import ProjectNotResolvedError, close_db, get_session, init_db, init_db_for_project
from sova.runs import handoff_store
from sova.runs import pool as agent_pool
from sova.runs.recovery import recover_stale_runs
from sova.runs.restart_hold import notify_restart_required_once
from sova.utils import daemon_health
from sova.utils.log_console import mark_told
from sova.utils.logging import get_logger, log_scope, project_scope
from sova.utils.origin import is_loopback_host
from sova.utils.process import is_process_alive
from sova.utils.retry import retry_async
from sova.utils.version import get_code_staleness, get_version, record_startup_code_sha

log = get_logger(component="dashboard.app")


_REGISTER_PATH_REJECTED_DETAIL = "Path is not a project directory the dashboard may register"
# OpenAPI note for every /p/{slug} page: _project_page() answers 404 for a slug the registry does not hold.
_UNKNOWN_PROJECT_RESPONSE: dict[int | str, dict[str, object]] = {404: {"description": "Unknown project"}}

# Extra Host header values TrustedHostMiddleware accepts. Empty in production; tests/conftest.py sets
# the test transports' hosts ("test", "testserver") for the length of a test session.
HARNESS_TRUSTED_HOSTS: tuple[str, ...] = ()


class RegisterRequest(BaseModel):
    path: str
    slug: str | None = None


class UnregisterRequest(BaseModel):
    slug: str


class UninstallRequest(BaseModel):
    slug: str
    remove_files: bool = True
    remove_commands: bool = False
    remove_rules: bool = False
    remove_memory: bool = False


BASE = Path(__file__).parent

_WORK_URL = "/work"
# Agents page "filter-status" dropdown: sourced from the same terminal-status
# set the history endpoint filters on, so the UI can never offer a value that
# the backend query would silently return zero rows for (or hide one it does).
_STATUS_OPTIONS = [(status, status.replace("_", " ").capitalize()) for status in sorted(_TERMINAL)]
_SWEEP_INTERVAL = 5  # seconds
_RECOVERY_INTERVAL = 300  # 5 minutes
# Probe cadence. With the tracker's decisive-probe rule this is also the
# worst-case time for an outage to reach the operator's banner.
_CONNECTIVITY_PROBE_INTERVAL = 30  # seconds
_SWEEP_WRITE_RETRY_ATTEMPTS = 5
_SWEEP_WRITE_RETRY_DELAY = 3.0
# The phone shell's home-screen colours: the top bar's surface (Catppuccin base) and the page behind it (mantle). A
# manifest cannot read the CSS custom properties, so these repeat --ctp-base and --ctp-mantle from style.css
# (tests/test_dashboard_phone_shell.py checks they still match).
_APP_THEME_COLOR = "#1e1e2e"
_APP_BACKGROUND_COLOR = "#181825"

# CDN hosts pinned (exact version + integrity hash) by invariants/cdn-integrity.sh.
# 'unsafe-inline' is required because templates use inline <script> blocks (Jinja-
# interpolated data) and inline onclick handlers extensively; tightening this to a
# nonce/hash scheme is a template-by-template rewrite out of scope for this change.
_CSP_CDN_HOSTS = "https://cdn.jsdelivr.net https://cdnjs.cloudflare.com"
_CONTENT_SECURITY_POLICY = (
    "default-src 'self'; "
    f"script-src 'self' 'unsafe-inline' {_CSP_CDN_HOSTS}; "
    f"style-src 'self' 'unsafe-inline' {_CSP_CDN_HOSTS}; "
    "img-src 'self' data: https://avatars.githubusercontent.com; "
    "font-src 'self'; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "frame-ancestors 'none'"
)


def _try_load_config(project_path: Path) -> ProjectConfig | None:
    """Load config for a project, returning None on failure."""
    try:
        return load_config(project_path)
    except Exception:  # noqa: BLE001 (one unloadable project must not abort multi-project startup)
        log.warning("supervisor.config_load_failed", project=str(project_path), exc_info=True)
        return None


def _registered_project_configs() -> list[tuple[str, Path, ProjectConfig]]:
    """Every registered project whose directory exists and whose config loads, as (slug, directory, config).

    Each other one is logged and skipped.
    """
    targets: list[tuple[str, Path, ProjectConfig]] = []
    for slug, path_str in list_projects().items():
        p = Path(path_str)
        if not p.is_dir():
            log.warning("hub.project_missing", slug=slug, path=path_str)
            continue
        pcfg = _try_load_config(p)
        if pcfg is not None:
            targets.append((slug, p, pcfg))
    return targets


# Lifespan components a multi-project hub does not run for its projects. Each is logged once at startup, and the
# scope table in docs/always-on-mac-setup.md ("Several Projects and a Second Machine") lists them.
_HUB_SKIPPED_COMPONENTS = (
    ("watch_loop", "only a single-project server runs the scheduler"),
    ("startup_gc", "dashboard.gc_on_startup runs only on a single-project server"),
    ("metrics_snapshot_writer", "only a single-project server writes the cross-project metrics snapshot"),
)


def _register_hub_daemons(cfg: ProjectConfig) -> None:
    """Record every periodic daemon this hub should run, for ``/api/health``, before any of them starts.

    Each switch is the one that decides the daemon's start. A project whose settings cannot be read has every daemon
    recorded as on: nothing may start for it, and that has to show as stalled rather than off.
    """
    from sova.config.models import ProjectConfig
    from sova.core.coderabbit_requests import LOOP_INTERVAL_SECONDS
    from sova.dashboard.services.merge_queue_monitor import merge_queue_monitor_enabled
    from sova.supervisor.pr_monitor import pr_monitor_enabled

    for path_str in list_projects().values():
        p = Path(path_str)
        loaded = _try_load_config(p) if p.is_dir() else None
        unknown = loaded is None or loaded.lacks_stored_settings
        pcfg = loaded if loaded is not None else ProjectConfig()
        for name, enabled, interval_s in (
            (daemon_health.SUPERVISOR, pcfg.supervisor.enabled, pcfg.supervisor.poll_interval_seconds),
            (daemon_health.PR_MONITOR, pr_monitor_enabled(pcfg), pcfg.pr_monitor.poll_interval),
            (
                daemon_health.MERGE_QUEUE_MONITOR,
                merge_queue_monitor_enabled(pcfg),
                pcfg.integration.merge_queue_poll_interval,
            ),
            (daemon_health.REVIEW_REQUESTS, pcfg.coderabbit_quota.enabled, LOOP_INTERVAL_SECONDS),
            (daemon_health.WATCHDOG, pcfg.watchdog.enabled, pcfg.watchdog.check_interval_seconds),
        ):
            daemon_health.register(p, name, enabled=enabled or unknown, interval_s=interval_s)

    # One of each for the whole hub; oversight is the start directory's.
    daemon_health.register(None, daemon_health.LIVENESS_SWEEP, enabled=True, interval_s=_SWEEP_INTERVAL)
    daemon_health.register(None, daemon_health.RECOVERY, enabled=True, interval_s=_RECOVERY_INTERVAL)
    daemon_health.register(
        None,
        daemon_health.OVERSIGHT,
        enabled=cfg.oversight.enabled,
        interval_s=cfg.oversight.wake_interval_minutes * 60,
    )


def _start_watchdogs(resolved: Path, cfg: ProjectConfig, *, is_multi: bool) -> list[AgentWatchdog]:
    """Start one agent watchdog per project, each from that project's own ``watchdog`` and ``memory_guard``.

    In multi-project mode every registered project at startup gets its own; one registered later gets none until
    the next restart.
    """
    from sova.supervisor.watchdog import AgentWatchdog as _AgentWatchdog

    # A single-project server's agents live in the default pool (slug None); each hub project's in its own.
    targets = _registered_project_configs() if is_multi else [(None, resolved, cfg)]
    watchdogs: list[AgentWatchdog] = []
    for slug, project_dir, project_cfg in targets:
        if not project_cfg.watchdog.enabled:
            continue
        try:
            watchdog = _AgentWatchdog(
                config=project_cfg.watchdog, project_dir=project_dir, memory_guard=project_cfg.memory_guard, slug=slug
            )
            watchdog.start()
        except Exception:  # noqa: BLE001 (one project's watchdog failure must not abort the other projects or the lifespan)
            log.warning("hub.watchdog_start_failed", slug=slug, project=str(project_dir), exc_info=True)
            daemon_health.start_failed(project_dir, daemon_health.WATCHDOG)
            continue
        watchdogs.append(watchdog)
        get_daemon_components().setdefault(str(project_dir.resolve()), {})["watchdog"] = watchdog
    return watchdogs


def _start_review_request_loops(resolved: Path, cfg: ProjectConfig, *, is_multi: bool) -> None:
    """Start a review request loop for every project whose own config tracks the CodeRabbit quota.

    The root config decides nothing in multi-project mode: each registered project is judged on its own.
    """
    targets = _registered_project_configs() if is_multi else [(None, resolved, cfg)]
    for _slug, project_dir, project_cfg in targets:
        ensure_review_request_loop(project_dir, project_cfg)


def _load_config_or_fail(project_path: Path) -> ProjectConfig:
    """Load the primary dashboard config, exiting with a readable message on failure.

    Mirrors the CLI's `main()` callback (sova/cli/app.py): RuntimeError
    (load_config() rejected the merged config), ValueError (unknown provider
    or runtime type), and ImportError (the provider's optional extra is not
    installed) are all configuration problems, not bugs, so none of them
    should surface as an unhandled ASGI startup traceback.
    """
    try:
        return load_config(project_path)
    except (RuntimeError, ValueError, ImportError) as exc:
        log.error("dashboard.config_load_failed", project=str(project_path), error=str(exc), exc_info=True)
        print(f"Configuration error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


def _import_legacy_config_or_fail(project_path: Path) -> None:
    """Import an old config file into the database that now exists, exiting with a readable message on failure.

    The config loaded before the database existed already has the file's values, so it stays valid.
    """
    try:
        import_legacy_config(project_path)
    except LegacyConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


def _try_import_legacy_config(project_path: Path) -> LegacyConfigError | None:
    """``_import_legacy_config_or_fail()`` for one project of a hub: the failure, logged, or None."""
    try:
        import_legacy_config(project_path)
    except LegacyConfigError as exc:
        # No traceback: its frames could hold the file's values.
        log.warning("hub.legacy_config_not_imported", project=str(project_path), reason=exc.reason)
        return exc
    return None


def _check_database_isolation_or_fail() -> None:
    """Refuse to serve several projects from one ``SOVA_DATABASE_URL``, exiting with a readable message."""
    try:
        check_database_isolation()
    except SharedDatabaseError as exc:
        log.error("hub.shared_database_refused", error=str(exc))
        print(f"Configuration error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


def _collect_supervisor_configs(project_dirs: dict[str, str]) -> list[tuple[Path, ProjectConfig]]:
    """Load configs for registered projects, skipping broken or non-supervisor ones."""
    result: list[tuple[Path, ProjectConfig]] = []
    for path_str in project_dirs.values():
        p = Path(path_str)
        if not p.is_dir():
            continue
        cfg = _try_load_config(p)
        if cfg is None:
            continue
        if not cfg.supervisor.enabled:
            continue
        result.append((p, cfg))
    return result


def _collect_sweep_dirs(project_dir: Path | None, *, is_multi: bool) -> list[Path]:
    """Build the list of project directories to sweep."""
    dirs: list[Path] = []
    if is_multi:
        for path_str in list_projects().values():
            p = Path(path_str)
            if p.is_dir():
                dirs.append(p)
    else:
        dirs.append((project_dir or Path.cwd()).resolve())
    return dirs


class _DeadRunRecord(TypedDict):
    run_id: int
    issue: str | None
    pr_number: int | None
    pid: int
    final_status: str
    error_msg: str
    needs_merge_check: bool
    was_status: str


async def _find_dead_runs(d: Path, managed: set[int]) -> list[_DeadRunRecord]:
    """Phase 1 of the sweep: *d*'s non-terminal runs whose process is gone, read without a write lock.

    "awaiting_approval" counts as terminal here: a researcher exits right after writing its spec, so a dead PID
    there is the expected state, not a crash.
    """
    from sqlalchemy import select

    from sova.db.models import TaskRun
    from sova.runs.finalize import _MERGE_ROLES
    from sova.runs.recovery import _is_process_alive

    async with await get_session(project_dir=d) as session:
        stmt = select(TaskRun).where(
            TaskRun.status.notin_(_TERMINAL),
            TaskRun.pid.isnot(None),
        )
        result = await session.execute(stmt)
        runs = result.scalars().all()

    dead_runs: list[_DeadRunRecord] = []
    for run in runs:
        if run.id in managed or _is_process_alive(run.pid):
            continue
        cmd_parts = (run.role or "").removeprefix("command:").removeprefix("/").split()
        needs_merge_check = run.pr_number is not None and bool(cmd_parts) and cmd_parts[0] in _MERGE_ROLES
        dead_runs.append(
            {
                "run_id": run.id,
                "issue": run.issue_number,
                "pr_number": run.pr_number,
                "pid": run.pid,
                "final_status": "interrupted",
                "error_msg": "Agent process died unexpectedly",
                "needs_merge_check": needs_merge_check,
                "was_status": run.status,
            }
        )
    return dead_runs


async def _dead_run_pr_merged(rec: _DeadRunRecord, d: Path) -> bool:
    """Whether a dead merge-role run's PR was merged; False when GitHub could not be asked."""
    from sova.runs.recovery import _MERGE_CHECK_TIMEOUT
    from sova.runs.validation import _check_pr_merged_on_failure

    try:
        return await asyncio.wait_for(
            _check_pr_merged_on_failure(rec["pr_number"], d),
            timeout=_MERGE_CHECK_TIMEOUT,
        )
    except (RuntimeError, OSError):
        log.debug("sweep.merge_check_skipped", run_id=rec["run_id"], exc_info=True)
        return False


async def _apply_merge_checks(dead_runs: list[_DeadRunRecord], d: Path) -> None:
    """Phase 2 of the sweep: turn each dead run whose PR was merged into "done", in place, outside any session."""
    from sova.runs.recovery import _RECOVERY_TOTAL_TIMEOUT

    candidates = [r for r in dead_runs if r["needs_merge_check"]]
    if not candidates:
        return
    try:
        merge_results = await asyncio.wait_for(
            asyncio.gather(*(_dead_run_pr_merged(r, d) for r in candidates)),
            timeout=_RECOVERY_TOTAL_TIMEOUT,
        )
    except asyncio.TimeoutError:
        log.warning("sweep.merge_checks_timed_out", total_timeout=_RECOVERY_TOTAL_TIMEOUT, exc_info=True)
        return
    for rec, merged in zip(candidates, merge_results, strict=True):
        if merged:
            rec["final_status"] = "done"
            rec["error_msg"] = f"Agent process died but PR #{rec['pr_number']} was merged successfully"
            log.info("sweep.merged_despite_crash", run_id=rec["run_id"], pr=rec["pr_number"])


async def _write_dead_runs(dead_runs: list[_DeadRunRecord], d: Path) -> list[tuple[_DeadRunRecord, str]]:
    """Phase 3 of the sweep: one write transaction; returns each run it overwrote with the status the row held.

    Re-reading inside the transaction shows any status _wait_and_finalize committed since phase 1, and makes
    a retry idempotent.
    """
    from datetime import datetime, timezone

    from sqlalchemy import select

    from sova.db.models import TaskRun

    now = datetime.now(timezone.utc)
    marked: list[tuple[_DeadRunRecord, str]] = []
    async with await get_session(project_dir=d) as session:
        async with session.begin():
            stmt = select(TaskRun).where(TaskRun.id.in_([r["run_id"] for r in dead_runs]))
            result = await session.execute(stmt)
            runs_by_id = {r.id: r for r in result.scalars().all()}

            for rec in dead_runs:
                run = runs_by_id.get(rec["run_id"])
                if run is None or run.status != rec["was_status"]:
                    continue  # deleted, or changed by a concurrent writer since phase 1
                marked.append((rec, run.status))
                run.status = rec["final_status"]
                run.error_message = rec["error_msg"]
                run.ended_at = now
    return marked


async def _mark_dead_runs(dead_runs: list[_DeadRunRecord], d: Path) -> bool:
    """Write *dead_runs* and log each one marked, retrying a locked database. False when it could not be written."""
    from sqlalchemy.exc import OperationalError

    def _log_locked_retry(attempt: int, _exc: BaseException, _delay: float) -> None:
        log.debug("sweep.write_locked_retry", attempt=attempt, directory=str(d))

    try:
        # "database is locked" is transient: another writer held the lock past the 30s busy timeout.
        marked = await retry_async(
            lambda: _write_dead_runs(dead_runs, d),
            attempts=_SWEEP_WRITE_RETRY_ATTEMPTS,
            base_delay=_SWEEP_WRITE_RETRY_DELAY,
            retry_on=OperationalError,
            retry_if=lambda exc: "database is locked" in str(exc).lower(),
            on_retry=_log_locked_retry,
        )
    except OperationalError as exc:
        # Log and move on: raising here would abandon every project
        # after this one, so a single locked database would stop
        # dead-run reclamation fleet-wide. The next tick retries.
        log.warning("sweep.write_failed", directory=str(d), error=str(exc), exc_info=True)
        return False
    # Logged once committed: a status this sweep writes must be traceable, and an unexplained
    # "interrupted" was hard to find when it struck a run an approval had claimed (#1663).
    for rec, was_status in marked:
        log.warning(
            "sweep.dead_run_marked",
            run_id=rec["run_id"],
            issue=rec["issue"],
            pid=rec["pid"],
            was_status=was_status,
            status=rec["final_status"],
        )
    return True


async def _liveness_sweep_once(project_dir: Path | None, *, is_multi: bool) -> bool:
    """Single pass: check for dead agent processes and mark their TaskRuns.

    Three phases, one helper each, so no GitHub call runs while a database write lock is held: find the dead
    runs, check their PRs for a merge, write the outcome. False when a directory's dead runs could not be written.
    """
    from sova.runs.pool import _projects

    managed_run_ids_by_dir: dict[Path, set[int]] = {}
    for pa in _projects.values():
        managed_run_ids_by_dir.setdefault(pa.project_dir.resolve(), set()).update(pa.agents.keys())

    swept_all = True
    for d in _collect_sweep_dirs(project_dir, is_multi=is_multi):
        with log_scope(**project_scope(d)):
            dead_runs = await _find_dead_runs(d, managed_run_ids_by_dir.get(d, set()))
            if not dead_runs:
                continue
            await _apply_merge_checks(dead_runs, d)
            if not await _mark_dead_runs(dead_runs, d):
                swept_all = False
    return swept_all


_last_connectivity_probe_at: float = 0.0


async def _maybe_probe_connectivity() -> None:
    """Probe network reachability, rate-limited to _CONNECTIVITY_PROBE_INTERVAL.

    Rides the existing liveness sweep rather than taking a lifespan task of its
    own, so it needs no entry in the _shutdown_tasks() cancellation contract.
    The probe is a DNS lookup, so running it on the 5s sweep's back is cheap;
    the interval gate exists to keep it off the resolver every five seconds.
    """
    global _last_connectivity_probe_at

    now = time.monotonic()
    if now - _last_connectivity_probe_at < _CONNECTIVITY_PROBE_INTERVAL:
        return
    _last_connectivity_probe_at = now

    from sova.supervisor.network_health import probe_connectivity

    await probe_connectivity()


async def _liveness_sweep_loop(project_dir: Path | None, is_multi: bool) -> None:
    """Periodically check for dead agent processes and mark their TaskRuns."""
    daemon_health.loop_started(None, daemon_health.LIVENESS_SWEEP, interval_s=_SWEEP_INTERVAL)
    while True:
        await asyncio.sleep(_SWEEP_INTERVAL)
        swept = False
        try:
            swept = await _liveness_sweep_once(project_dir, is_multi=is_multi)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 (background sweep must survive any single-cycle error)
            log.warning("sweep.error", exc_info=True)
        daemon_health.record_cycle(None, daemon_health.LIVENESS_SWEEP, ok=swept, interval_s=_SWEEP_INTERVAL)
        try:
            await _maybe_probe_connectivity()
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 (probe is advisory; a resolver error must not stop the sweep)
            log.debug("connectivity.probe_error", exc_info=True)


async def _periodic_recovery_loop(project_dir: Path | None, is_multi: bool) -> None:
    """Run recover_stale_runs periodically (every 5 minutes) to catch zombie runs.

    Complements the fast liveness sweep (5s) which only handles the simple dead-PID
    case. recover_stale_runs additionally checks handoff files and PR merge status
    to decide between "done" and "interrupted" outcomes. Each pass also gives every
    project its once-a-day upkeep (``maintenance_service.run_daily_upkeep``: the daily
    database backup and the retention cleanups), each project with its own config.
    """
    daemon_health.loop_started(None, daemon_health.RECOVERY, interval_s=_RECOVERY_INTERVAL)
    while True:
        await asyncio.sleep(_RECOVERY_INTERVAL)
        recovered_all = False
        try:
            failed = 0
            for d in _collect_sweep_dirs(project_dir, is_multi=is_multi):
                if not await _scoped_recovery_pass(d):
                    failed += 1
            recovered_all = failed == 0
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 (background recovery must survive any single-cycle error)
            log.warning("periodic_recovery.error", exc_info=True)
        daemon_health.record_cycle(None, daemon_health.RECOVERY, ok=recovered_all, interval_s=_RECOVERY_INTERVAL)


async def _scoped_recovery_pass(d: Path) -> bool:
    with log_scope(**project_scope(d)):
        return await _periodic_recovery_pass(d)


async def _periodic_recovery_pass(d: Path) -> bool:
    """One project's share of ``_periodic_recovery_loop``: recover stale runs, self-heal, then daily upkeep.

    False when any of the three failed (each is still attempted).
    """
    from sova.runs.recovery import attempt_network_self_heal

    recovered = kept_up = False
    try:
        interrupted = await recover_stale_runs(d)
        # Strictly after recover_stale_runs: that is what moves a
        # zombie row into a terminal status, and self-heal eligibility
        # is evaluated on terminal status. Riding this loop rather than
        # taking a lifespan task of its own also gets multi-project
        # iteration and shutdown cancellation for free, and works for
        # dashboard-only users who run no supervisor daemon.
        resumed = await attempt_network_self_heal(d)
        recovered = interrupted is not None and resumed is not None
    except asyncio.CancelledError:
        raise
    except Exception:  # noqa: BLE001 (one project's failure must not stop recovery for the rest)
        log.warning("periodic_recovery.project_failed", directory=str(d), exc_info=True)
    # Its own step, after recovery: a recovery failure must not cost the project its backup, and an upkeep failure
    # (or a config load that raises, as an executor can at shutdown) must not cost the other projects theirs.
    try:
        # load_config() may read the project's database on a cache miss: keep it off the event loop.
        pcfg = await asyncio.to_thread(_try_load_config, d)
        if pcfg is not None:
            # Once per process: the hub's first project with a config carries the one notification for all.
            notify_restart_required_once(pcfg, d)
            kept_up = await maintenance_service.run_daily_upkeep(d, pcfg)
    except asyncio.CancelledError:
        raise
    except Exception:  # noqa: BLE001 (one project's upkeep failure must not stop upkeep for the rest)
        log.warning("periodic_upkeep.project_failed", directory=str(d), exc_info=True)
    return recovered and kept_up


async def _prepare_hub_project(p: Path) -> ProjectConfig | None:
    """Ready one of a hub's projects at startup: its database, then what a stopped server left behind.

    Returns its config, or None when the project cannot be served until its settings are repaired.
    """
    from sova.runs.recovery import _kill_terminal_zombies

    pcfg = _try_load_config(p)
    if pcfg is None:
        return None
    await init_db_for_project(p)
    if await asyncio.to_thread(_try_import_legacy_config, p) is not None:
        return None
    await recover_stale_runs(p)
    await mark_interrupted_turns(p)
    await _kill_terminal_zombies(p)
    await maintenance_service.run_retention_cleanups(p, pcfg, seed_feed_counter=True)
    return pcfg


async def _startup_gc(project_dir: Path) -> None:
    """Run issue-aware GC in the background after startup."""
    try:
        from sova.git.worktree import cleanup_by_issue_state

        gc = await cleanup_by_issue_state(project_dir=project_dir)
        if gc.worktrees_removed or gc.branches_removed:
            log.info(
                "lifespan.gc_complete",
                worktrees=gc.worktrees_removed,
                branches=gc.branches_removed,
                stashes=len(gc.stashes_found),
            )
    except (RuntimeError, OSError):
        log.warning("lifespan.gc_failed", exc_info=True)


async def _step_retention_sweep(targets: list[tuple[Path, int]]) -> None:
    """Prune each project's old step rows after startup, one project after another.

    Run as a background task, not awaited by the lifespan: the first sweep after an upgrade can walk a long history,
    and the dashboard must accept requests meanwhile. Each batch commits on its own, so a shutdown that cancels the
    sweep loses at most the batch in flight, and the next start continues from there.
    """
    from sova.core.output import cleanup_old_step_executions

    for project_dir, retention_days in targets:
        with log_scope(**project_scope(project_dir)):
            await cleanup_old_step_executions(project_dir, retention_days)


async def _shutdown_tasks(
    sweep_task: asyncio.Task,
    review_request_tasks: list[asyncio.Task],
    pr_monitor_tasks: list[asyncio.Task],
    metrics_writer: MetricsSnapshotWriter | None,
    watchdogs: list[AgentWatchdog] | None = None,
    recovery_task: asyncio.Task | None = None,
    oversight_agent: OversightAgent | None = None,
    supervisor_daemons: list[SupervisorDaemon] | None = None,
    gc_task: asyncio.Task | None = None,
    merge_queue_tasks: list[asyncio.Task] | None = None,
    step_sweep_task: asyncio.Task | None = None,
) -> None:
    """Cancel all background tasks during lifespan shutdown."""
    from sova.dashboard.routers.agents import _ws_manager
    from sova.dashboard.routers.oversight import cancel_run_now_tasks
    from sova.dashboard.services.batch_service import cancel_all_batches
    from sova.dashboard.services.snapshot_service import cancel_snapshot_builds
    from sova.dashboard.services.work_item_service import cancel_graph_builds
    from sova.runs.resource import cancel_background_tasks

    await cancel_background_tasks()
    await _ws_manager.cancel_all()
    await cancel_all_batches()
    await cancel_run_now_tasks()
    await cancel_graph_builds()
    await cancel_snapshot_builds()
    if metrics_writer is not None:
        await metrics_writer.stop()
    if oversight_agent is not None:
        await oversight_agent.stop()
    for watchdog in watchdogs or []:
        try:
            await watchdog.stop()
        except Exception:  # noqa: BLE001 (one watchdog failing to stop must not leave the others running)
            log.warning("lifespan.watchdog_stop_failed", exc_info=True)
    for daemon in supervisor_daemons or []:
        await daemon.stop()
    bg_tasks = review_request_tasks + pr_monitor_tasks + (merge_queue_tasks or [])
    for t in bg_tasks:
        t.cancel()
    if bg_tasks:
        await asyncio.gather(*bg_tasks, return_exceptions=True)
    cancel_tasks = [sweep_task]
    if recovery_task is not None:
        cancel_tasks.append(recovery_task)
    if gc_task is not None:
        cancel_tasks.append(gc_task)
    if step_sweep_task is not None:
        cancel_tasks.append(step_sweep_task)
    for t in cancel_tasks:
        t.cancel()
    await asyncio.gather(*cancel_tasks, return_exceptions=True)


# Readiness probe tuning: the disk check needs a floor below which the app cannot function (the database probe's
# timeout lives with the probe, in sova.db.health).
_HEALTHZ_MIN_FREE_MB = 100  # minimum free disk space (MB) to be considered healthy


def _check_disk_health(project_dir: Path, min_free_mb: int = _HEALTHZ_MIN_FREE_MB) -> str:
    """Report free space via a portable query, tolerating permission errors as failures."""
    import shutil

    try:
        target = project_dir if project_dir.exists() else Path.cwd()
        usage = shutil.disk_usage(target)
        if usage.free < min_free_mb * 1024 * 1024:
            log.warning("healthz.disk_low", free_bytes=usage.free, path=str(target))
            return "fail"
        return "ok"
    except OSError:
        log.warning("healthz.disk_check_failed", path=str(project_dir), exc_info=True)
        return "fail"


def _check_scheduler_health(project_dir: Path) -> str | None:
    """Check the scheduler only when a project-scoped PID file is present.

    Returns None (skip) when no PID file exists so single-dashboard deployments
    are not marked unhealthy for lacking a scheduler.
    """
    pid_path = project_dir / ".claude" / "sova-server.pid"
    if not pid_path.exists():
        return None
    # Read and check liveness inline rather than via read_pid_file(): that helper
    # unlinks the PID file when the process is dead, which would make this probe
    # non-idempotent (a persistently-dead scheduler would report "fail" once and
    # then flip to 200, check skipped, forever after the file is gone).
    try:
        pid = int(pid_path.read_text(encoding="utf-8").strip())
        if pid <= 0:
            raise ValueError("PID must be positive")
    except (ValueError, OSError):
        log.warning("healthz.scheduler_check_failed", path=str(pid_path), exc_info=True)
        return "fail"
    return "ok" if is_process_alive(pid) else "fail"


def priority_icon(priority: str | None, size: str = "16") -> Markup:
    """Jinja global: render a priority icon ``<img>`` tag.

    Registered as a global function (rather than a ``_components.html``
    macro import) so every template can call it directly, and so the
    icon/display-name mapping has one source of truth: `Priority`.
    """
    try:
        level = Priority(str(priority).strip().lower()) if priority else Priority.UNDEFINED
    except ValueError:
        level = Priority.UNDEFINED
    return Markup(
        f'<img src="/static/priority/{level.icon}.svg" alt="{level.display_name} priority" '
        f'width="{size}" height="{size}" class="inline-block align-middle" loading="lazy">'
    )


async def _registry_unreadable_handler(request: Request, exc: Exception) -> Response:
    """Report an unreadable project registry as a 409 naming the file, instead of a bare 500.

    The registry mutators (register, unregister, fleet priority) refuse to rewrite a file they cannot
    read, so the actionable text ("fix or remove it, then retry") would otherwise stay in the server log.
    """
    path = exc.path if isinstance(exc, RegistryUnreadableError) else "the project registry"
    log.warning("registry.unreadable", path=str(path), route=request.url.path)
    detail = f"Cannot update the project registry: {path} is unreadable or malformed; fix or remove it, then retry"
    return JSONResponse({"detail": detail}, status_code=409)


def _shared_database_handler(request: Request, exc: Exception) -> Response:
    """Report a registration refused for a shared ``SOVA_DATABASE_URL`` as a 409 carrying the refusal's message."""
    log.warning("registry.shared_database_refused", route=request.url.path)
    return JSONResponse({"detail": SHARED_DATABASE_MESSAGE}, status_code=409)


def _import_error_handler(request: Request, exc: Exception) -> Response:
    """Turn an ImportError that escapes a route into a 503 that says to restart.

    Python imports modules lazily, so a server started before a ``git pull`` fails here once a request
    first touches a module the new checkout changed. Any ImportError gets the same wording, since it
    cannot be told apart from a genuine missing dependency; the SHA pair is logged, never returned,
    so the logs still distinguish the two.
    """
    staleness = get_code_staleness()
    log.error(
        "dashboard.import_error",
        route=request.url.path,
        startup_sha=staleness.startup_sha,
        checkout_sha=staleness.current_sha,
        restart_required=staleness.restart_required,
        exc_info=exc,
    )
    detail = (
        "A module failed to load. This usually means the server is running older code than its checkout; "
        "restart the server and retry."
    )
    return JSONResponse({"detail": detail}, status_code=503)


def _project_not_resolved_handler(request: Request, exc: Exception) -> Response:
    """An unresolved project answers with a fixed 404 or 503 only when that is what happened, else a 500.

    A hub request for a ``/p/{slug}/`` no registered project answers is a 404 (the client named it). A single-project
    server started without a project has none to act on: a configuration state, answered 503
    ``No project is configured for this dashboard`` and logged at warning, so a client can tell it from a server
    fault. Anywhere else (a server with a startup project whose code forgot to pass ``project_dir`` to
    ``get_session()``, or a hub route outside ``/p/``) it is a server bug: logged with its traceback and answered
    with the catch-all's fixed 500.

    ``app.state.multi_project`` is read directly, as ``sova.dashboard.project`` does, so an app without it fails
    loudly rather than being taken for a single-project server.
    """
    multi_project = request.app.state.multi_project
    if multi_project and request.url.path.startswith("/p/"):
        log.info("dashboard.project_not_resolved", route=request.url.path)
        return JSONResponse({"detail": "Unknown project"}, status_code=404)
    if not multi_project and agent_pool.get_default_project_dir() is None:
        log.warning("dashboard.project_not_configured", method=request.method, route=request.url.path, error=str(exc))
        return JSONResponse({"detail": NO_PROJECT_DETAIL}, status_code=503)
    log.error("dashboard.project_not_resolved_unexpected", method=request.method, route=request.url.path, exc_info=exc)
    return JSONResponse({"detail": "Internal error"}, status_code=500)


def _editor_unavailable_handler(_request: Request, exc: EditorUnavailableError) -> JSONResponse:
    """A persona editor that cannot be launched is the request's problem (400), with the file to edit by hand."""
    return JSONResponse({"detail": exc.user_message}, status_code=400)


async def _unhandled_exception_handler(request: Request, exc: Exception) -> Response:
    """Log any exception no route handled and answer with a fixed 500 body.

    Routes let unexpected failures propagate instead of each catching, logging and re-raising an
    ``HTTPException``. More specific handlers (``HTTPException``, request validation, rate limiting,
    the registry and import errors) are dispatched first, so this only sees genuinely unexpected
    failures. The body never carries exception text; the traceback goes to the log only.

    ``async`` on purpose: ``ServerErrorMiddleware`` awaits an async handler inside its ``except`` block, where
    ``sys.exc_info()`` is set, so ``exc_info=True`` logs the traceback (a sync handler would run in a threadpool
    where it is empty).
    """
    log.error(
        "dashboard.unhandled_exception",
        method=request.method,
        route=request.url.path,
        exc_info=True,
    )
    mark_told(exc)
    return JSONResponse({"detail": "Internal error"}, status_code=500)


def create_app(
    *,
    project_dir: Path | None = None,
    multi_project: bool | None = None,
    host: str | None = None,
    port: int | None = None,
    verbose_log: bool | None = None,
) -> FastAPI:
    """Create and configure the SOVA dashboard FastAPI app.

    Args:
        project_dir: Explicit project directory (forces single-project mode).
        multi_project: Force multi-project mode. None = auto-detect.
        host: Bind host, used to scope the CSRF/origin guard (see `sova.dashboard.security`).
            Falls back to `SOVA_DASHBOARD_HOST` (set by the `--reload` uvicorn factory-string
            path, which cannot receive direct kwargs), then "127.0.0.1".
        port: Bind port, used the same way. Falls back to `SOVA_DASHBOARD_PORT`, then
            `dashboard.port` from config.
        verbose_log: Show every log event on the terminal, not only what matters. Falls back to
            `SOVA_DASHBOARD_VERBOSE` (the `--reload` path), then False.
    """
    register_dashboard_run_hooks()
    if verbose_log is None:
        verbose_log = os.environ.get("SOVA_DASHBOARD_VERBOSE", "").lower() in {"1", "true", "yes"}
    if project_dir is None:
        env_project = os.environ.get("SOVA_DASHBOARD_PROJECT")
        if env_project:
            project_dir = Path(env_project)

    # Auto-detect mode
    if multi_project is None:
        if project_dir is not None:
            multi_project = False
        else:
            multi_project = has_projects()

    is_multi = multi_project
    resolved = (project_dir or Path.cwd()).resolve()
    if is_multi:
        _check_database_isolation_or_fail()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        from sova.utils.logging import ReadableOptions, rotation_kwargs, setup_logging

        cfg = _load_config_or_fail(resolved)

        log_file = resolved / ".claude" / "sova.log"
        # The server is the one rotation owner of this shared file (issue #1675); every other writer appends.
        setup_logging(
            log_file=log_file,
            rotate=True,
            console=ReadableOptions(verbose=verbose_log, show_project=is_multi),
            **rotation_kwargs(cfg.server.log_max_bytes, cfg.server.log_backup_count),
        )

        # The global LLM provider and agent runtime come from this project's config. A multi-project server
        # also resolves them per project (``provider_for()``, ``runtime_for()``), so every registered project's
        # in-process calls and spawned commands use its own provider and runtime, not this one's.
        from sova.ipc.runtime import enable_project_scoped_runtimes, reload_runtime
        from sova.llm.client import enable_project_scoped_providers, reload_provider_async
        from sova.runs.pool import set_server_project_dir

        await reload_provider_async(cfg, resolved)
        reload_runtime(cfg)
        set_server_project_dir(resolved)
        enable_project_scoped_providers(is_multi)
        enable_project_scoped_runtimes(is_multi)

        from sova.runs.recovery import _kill_terminal_zombies
        from sova.work.feed import get_feed_service

        gc_task: asyncio.Task | None = None
        # Projects whose old step rows the background sweep prunes once startup is done (see _step_retention_sweep).
        step_retention_targets: list[tuple[Path, int]] = []
        if is_multi:
            for component, reason in _HUB_SKIPPED_COMPONENTS:
                log.info("hub.component_skipped", component=component, reason=reason)

            for path_str in list_projects().values():
                p = Path(path_str)
                if p.is_dir():
                    with log_scope(**project_scope(p)):
                        pcfg = await _prepare_hub_project(p)
                    if pcfg is not None:
                        step_retention_targets.append((p, pcfg.output.step_retention_days))
        else:
            await init_db(resolved)
            await asyncio.to_thread(_import_legacy_config_or_fail, resolved)
            await recover_stale_runs(resolved)
            await mark_interrupted_turns(resolved)
            await _kill_terminal_zombies(resolved)
            await maintenance_service.run_retention_cleanups(resolved, cfg, seed_feed_counter=True)
            step_retention_targets.append((resolved, cfg.output.step_retention_days))

            if cfg.dashboard.gc_on_startup:
                gc_task = asyncio.create_task(_startup_gc(resolved))

        if is_multi:
            _register_hub_daemons(cfg)

        # Start each project's review request loop from its own config
        _start_review_request_loops(resolved, cfg, is_multi=is_multi)

        step_sweep_task = asyncio.create_task(_step_retention_sweep(step_retention_targets))
        sweep_task = asyncio.create_task(_liveness_sweep_loop(project_dir, is_multi))
        recovery_task = asyncio.create_task(_periodic_recovery_loop(project_dir, is_multi))

        # PR monitor background loop
        pr_monitor_tasks: list[asyncio.Task] = []
        pr_monitor_instances: list[PRMonitor] = []
        from sova.supervisor.pr_monitor import create_monitors_for_projects, pr_monitor_enabled

        if is_multi:
            for monitor in create_monitors_for_projects():
                pr_monitor_instances.append(monitor)
                pr_monitor_tasks.append(asyncio.create_task(monitor.run_loop()))
                _key = str(monitor.project_dir.resolve())
                get_daemon_components().setdefault(_key, {})
                get_daemon_components()[_key].setdefault("pr_monitors", []).append(monitor)
        elif pr_monitor_enabled(cfg):
            from sova.supervisor.pr_monitor import PRMonitor as _PRMonitor

            monitor = _PRMonitor(
                project_dir=resolved,
                monitor_config=cfg.pr_monitor,
                notification_config=cfg.notification,
                repo=cfg.github_repo,
                github_user=cfg.github_user,
            )
            pr_monitor_instances.append(monitor)
            pr_monitor_tasks.append(asyncio.create_task(monitor.run_loop()))
            get_daemon_components().setdefault(str(resolved), {})
            get_daemon_components()[str(resolved)].setdefault("pr_monitors", []).append(monitor)

        # Merge queue monitor background loop
        merge_queue_tasks: list[asyncio.Task] = []
        merge_queue_instances: list[MergeQueueMonitor] = []
        from sova.dashboard.services.merge_queue_monitor import (
            create_monitors_for_merge_queue,
            merge_queue_monitor_enabled,
        )

        if is_multi:
            for mq_monitor in create_monitors_for_merge_queue():
                merge_queue_instances.append(mq_monitor)
                merge_queue_tasks.append(asyncio.create_task(mq_monitor.run_loop()))
                _key = str(mq_monitor.project_dir.resolve())
                get_daemon_components().setdefault(_key, {})
                get_daemon_components()[_key].setdefault("merge_queue_monitors", []).append(mq_monitor)
        elif merge_queue_monitor_enabled(cfg):
            from sova.dashboard.services.merge_queue_monitor import MergeQueueMonitor as _MergeQueueMonitor

            mq_monitor = _MergeQueueMonitor(
                project_dir=resolved,
                repo=cfg.github_repo,
                github_user=cfg.github_user,
                integration_config=cfg.integration,
                notification_config=cfg.notification,
            )
            merge_queue_instances.append(mq_monitor)
            merge_queue_tasks.append(asyncio.create_task(mq_monitor.run_loop()))
            get_daemon_components().setdefault(str(resolved), {})
            get_daemon_components()[str(resolved)].setdefault("merge_queue_monitors", []).append(mq_monitor)

        watchdogs = _start_watchdogs(resolved, cfg, is_multi=is_multi)

        # Start cross-project metrics snapshot writer
        from sova.monitoring.cross_project import MetricsSnapshotWriter

        metrics_writer: MetricsSnapshotWriter | None = None
        if not is_multi:
            project_name = cfg.github_repo or resolved.name
            metrics_writer = MetricsSnapshotWriter(
                project_dir=resolved,
                project_name=project_name,
                dashboard_port=cfg.dashboard.port,
            )
            metrics_writer.start()

        # Start oversight agent
        from sova.dashboard.services.daemon_registry import set_oversight_agent
        from sova.oversight.agent import OversightAgent as _OversightAgent
        from sova.oversight.persona import ensure_persona_exists

        ensure_persona_exists(cfg.oversight.persona_path)

        oversight_agent = _OversightAgent(config=cfg.oversight, project_dir=str(resolved))
        if cfg.oversight.enabled:
            oversight_agent.start()
        set_oversight_agent(oversight_agent)

        # Start supervisor daemons
        from sova.dashboard.services.daemon_registry import set_daemon_registry
        from sova.supervisor.daemon import SupervisorDaemon as _SupervisorDaemon

        supervisor_daemons: list[SupervisorDaemon] = []
        daemon_registry: dict[str, _SupervisorDaemon] = {}
        if is_multi:
            from sova.db.session import get_session_factory

            for p, sv_cfg in _collect_supervisor_configs(dict(list_projects())):
                try:
                    sf = await get_session_factory(p)
                    daemon = _SupervisorDaemon(config=sv_cfg, project_dir=p, session_factory=sf)
                    daemon.start()
                except Exception:  # noqa: BLE001 (one project's supervisor failure must not abort the other projects or the lifespan)
                    log.warning("hub.supervisor_start_failed", project=str(p), exc_info=True)
                    daemon_health.start_failed(p, daemon_health.SUPERVISOR)
                    continue
                supervisor_daemons.append(daemon)
                daemon_registry[str(p.resolve())] = daemon
        elif cfg.supervisor.enabled:
            from sova.db.session import get_session_factory

            sf = await get_session_factory(resolved)
            daemon = _SupervisorDaemon(config=cfg, project_dir=resolved, session_factory=sf)
            daemon.start()
            supervisor_daemons.append(daemon)
            daemon_registry[str(resolved)] = daemon

        set_daemon_registry(daemon_registry)
        log.info(
            "server.projects",
            projects=[d.name for d in _collect_sweep_dirs(resolved, is_multi=is_multi)],
            supervised=[Path(p).name for p in daemon_registry],
        )

        try:
            yield
        finally:
            try:
                await asyncio.wait_for(
                    _shutdown_tasks(
                        sweep_task,
                        get_review_request_tasks(),
                        pr_monitor_tasks,
                        metrics_writer,
                        watchdogs,
                        recovery_task=recovery_task,
                        oversight_agent=oversight_agent,
                        supervisor_daemons=supervisor_daemons,
                        gc_task=gc_task,
                        merge_queue_tasks=merge_queue_tasks,
                        step_sweep_task=step_sweep_task,
                    ),
                    timeout=5.0,
                )
            except TimeoutError:
                log.warning("lifespan.shutdown_timeout", exc_info=True)
            clear_registries()
            try:
                await asyncio.wait_for(get_feed_service().drain_persist(), timeout=3.0)
            except TimeoutError:
                log.warning("lifespan.feed_drain_timeout")
            await close_db()

    app = FastAPI(title="SOVA Dashboard", lifespan=lifespan)

    # Rate limiting middleware
    cfg = _load_config_or_fail(resolved)
    rate_limit = cfg.dashboard.rate_limit_per_minute

    # CSRF/origin guard state for state-changing auth endpoints (sova/dashboard/security.py).
    # Computed here (not inside the guard dependency) so it reflects the actual bind
    # host/port rather than being re-derived per-request.
    if host is None:
        host = os.environ.get("SOVA_DASHBOARD_HOST", "127.0.0.1")
    if port is None:
        # cfg.dashboard.port already carries SOVA_DASHBOARD_PORT: load_config() lets it
        # beat the stored port, and rejects a non-numeric value as a config error.
        port = cfg.dashboard.port
    app.state.is_loopback_bind = is_loopback_host(host)
    # A reverse proxy (Tailscale Serve) in front of the loopback bind: its origins join the
    # Host and Origin allowlists, and ProxyIdentityMiddleware below gates them on the tailnet
    # login. Empty (the default) leaves every set exactly as a plain loopback bind builds it.
    proxy_origins = tuple(cfg.dashboard.proxy_origins)
    app.state.allowed_origins = build_allowed_origins(host, port, proxy_origins)
    # A wildcard bind (0.0.0.0, ::) has no computable allowed-origin entry a real
    # browser could ever send, so it fails closed even with a secret configured
    # (see is_wildcard_host docstring in sova/dashboard/security.py).
    # A secret too weak to key the signed token's HMAC (an opt-in value such as "1" from before issue
    # #1568, when only its presence was checked) fails closed like a missing one.
    weak_secret = bool(cfg.dashboard.csrf_secret) and not is_strong_csrf_secret(cfg.dashboard.csrf_secret)
    app.state.csrf_fail_closed = not app.state.is_loopback_bind and (
        is_wildcard_host(host) or not cfg.dashboard.csrf_secret or weak_secret
    )
    if app.state.csrf_fail_closed:
        # A present but weak secret on a specific host gets only the event naming that fix.
        if weak_secret and not is_wildcard_host(host):
            log.error(
                "dashboard.csrf_secret_too_weak",
                host=host,
                min_length=CSRF_SECRET_MIN_LENGTH,
                min_distinct_chars=CSRF_SECRET_MIN_DISTINCT_CHARS,
                hint="generate one with: python -c 'import secrets; print(secrets.token_urlsafe(32))'",
            )
        else:
            log.warning("dashboard.nonloopback_no_secret", host=host, port=port, wildcard=is_wildcard_host(host))
    # Set only on a non-loopback bind that has a secret: the CSRF token is then signed, and reads need
    # it too. A loopback bind keeps the plain double-submit pair the MCP operator client sends.
    app.state.csrf_signing_secret = (
        cfg.dashboard.csrf_secret if not app.state.is_loopback_bind and not app.state.csrf_fail_closed else ""
    )

    # Host header validation (Starlette's TrustedHostMiddleware). A wildcard bind has
    # no single derivable host (the browser sends the server's real LAN IP/hostname,
    # never the literal wildcard), so there is nothing meaningful to allowlist here.
    # A wildcard bind is fail-closed, and the `refuse_when_fail_closed` middleware below refuses
    # every request there but the status probes and the independently authenticated machine endpoints
    # (`is_fail_closed_exempt`), pages included, so a spoofed Host (e.g. DNS rebinding) reaches nothing
    # that renders project data.
    #
    # The test harness's transport hosts ("test" for httpx's base_url="http://test", "testserver" for
    # Starlette's TestClient) are trusted only when tests/conftest.py sets HARNESS_TRUSTED_HOSTS.
    trusted_hosts = (
        ["*"] if is_wildcard_host(host) else [*build_allowed_hosts(host, proxy_origins), *HARNESS_TRUSTED_HOSTS]
    )
    # Added first, so it runs inside the Host and proxy identity checks below: a request they refuse
    # never gets its signed CSRF cookie renewed.
    app.add_middleware(CsrfCookieRefreshMiddleware)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=trusted_hosts)

    # Installed whatever proxy_origins holds, and added after TrustedHostMiddleware so it runs before
    # it: the later @app.middleware layers still add the security headers to its 403. With no proxy
    # origin the login allowlist is empty, so a request carrying a proxy marker header is refused
    # whatever login it sends (an operator who clears proxy_origins while Serve still forwards turns
    # remote access off). The allowlist is read once here, from the start directory's config.
    app.add_middleware(
        ProxyIdentityMiddleware,
        proxy_hosts=proxy_hostnames(proxy_origins),
        allowed_logins=cfg.dashboard.proxy_allowed_logins if proxy_origins else (),
    )
    if proxy_origins and not cfg.dashboard.proxy_allowed_logins:
        log.warning("dashboard.proxy_no_allowed_logins", proxy_origins=list(proxy_origins))
    elif not proxy_origins and cfg.dashboard.proxy_allowed_logins:
        log.warning(
            "dashboard.proxy_logins_ignored",
            reason="dashboard.proxy_origins is empty, so every proxied request is refused",
            proxy_allowed_logins=list(cfg.dashboard.proxy_allowed_logins),
        )

    if rate_limit > 0:
        # The middleware limits only the routes declared on the app itself (/healthz, the
        # pages); every included router carries rate_limit_dependency() (sova/dashboard/rate_limit.py).
        setattr(app.state, API_RATE_LIMITER_STATE, ApiRateLimiter(rate_limit))
        limiter = Limiter(
            key_func=rate_limit_key,
            default_limits=[f"{rate_limit}/minute"],
            headers_enabled=True,
            swallow_errors=True,
        )
        app.state.limiter = limiter
        app.add_middleware(SlowAPIMiddleware)
        app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

    app.add_exception_handler(RegistryUnreadableError, _registry_unreadable_handler)
    app.add_exception_handler(SharedDatabaseError, _shared_database_handler)
    app.add_exception_handler(ImportError, _import_error_handler)
    app.add_exception_handler(EditorUnavailableError, _editor_unavailable_handler)
    app.add_exception_handler(ProjectNotResolvedError, _project_not_resolved_handler)
    app.add_exception_handler(Exception, _unhandled_exception_handler)
    # First call wins, so this is the checkout the process loaded its code from, for SOVAServer too.
    record_startup_code_sha()

    @app.get("/healthz")
    async def healthz() -> Response:
        """Readiness probe: checks DB connectivity, disk space, and (optionally) the scheduler.

        Returns 200 when all checks pass and 503 otherwise. The body always
        carries per-check results (e.g. ``{"db": "ok", "disk": "fail"}``) so a
        non-2xx status is machine-readable while the body stays human-diagnosable.
        """
        checks: dict[str, str] = {}
        if is_multi:
            # A hub with no registered project has no database to probe (none is opened without a project).
            projects = list_projects()
            if getattr(app.state, "csrf_fail_closed", False) and projects:
                # This probe is reachable without a token on a fail-closed bind, so it names no project:
                # one aggregate result, never a `db_<slug>` key an unauthenticated client could enumerate.
                results = [await check_db_health(project_dir=Path(path_str)) for path_str in projects.values()]
                checks["db"] = "ok" if all(status == "ok" for status in results) else "fail"
            else:
                for slug, path_str in projects.items():
                    checks[f"db_{slug}"] = await check_db_health(project_dir=Path(path_str))
        else:
            # Named, not the bound default: a probe answered before (or without) the lifespan's init_db() must not
            # fail for lack of a bound database. Same URL either way, so the lifespan's engine is reused.
            checks["db"] = await check_db_health(project_dir=resolved)
        checks["disk"] = _check_disk_health(resolved)
        scheduler_status = _check_scheduler_health(resolved)
        if scheduler_status is not None:
            checks["scheduler"] = scheduler_status

        healthy = all(status == "ok" for status in checks.values())
        return JSONResponse(
            {"status": "ok" if healthy else "unhealthy", "checks": checks},
            status_code=200 if healthy else 503,
        )

    @app.get("/api/health/connectivity")
    async def connectivity_health() -> Response:
        """Current network reachability, for the global offline banner.

        Registered on the app rather than in a project-scoped router because
        reachability is a property of the machine, not of a project, so there is
        one process-wide tracker behind it and nothing to prefix per project.
        Reads in-memory state only: no DB, no network, safe to poll often.
        Always 200 so the banner's own fetch cannot be confused with an outage.
        """
        from sova.supervisor.network_health import get_connectivity_status

        status = get_connectivity_status()
        return JSONResponse(
            {
                "is_down": status.is_down,
                "down_seconds": round(status.down_for_seconds),
                "healthy_seconds": round(status.healthy_for_seconds),
                "last_source": status.last_source,
            }
        )

    app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")

    @app.middleware("http")
    async def refuse_when_fail_closed(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        """Refuse every request on a fail-closed bind, pages included, but the exempt ones.

        The CSRF guard already refuses the API routers there, but a page renders server-side data
        (the hub lists every registered project path), so a page must not render either. The status
        probes, the agent cards and the machine endpoints that carry their own authentication (MCP, the A2A
        cancel route) stay reachable (`is_fail_closed_exempt`). Read per request, not at startup, so the
        decision always follows `app.state.csrf_fail_closed`.
        """
        if getattr(request.app.state, "csrf_fail_closed", False) and not is_fail_closed_exempt(request.url.path):
            return JSONResponse({"detail": FAIL_CLOSED_DETAIL}, status_code=403)
        return await call_next(request)

    @app.middleware("http")
    async def static_cache_headers(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        """Make the browser revalidate every static asset instead of reusing it blind.

        `no-cache` still caches, but checks the ETag first (a bodiless 304 when unchanged).
        A `max-age` window let a page served after a restart run the JS cached from
        before it: the page carried a fresh CSRF cookie while the stale script lacked
        the code that echoes it, so every mutating call was rejected. On a loopback
        dashboard one conditional request per asset is cheaper than that failure.
        """
        response = await call_next(request)
        if request.url.path.startswith("/static/") and response.status_code < 400:
            response.headers["Cache-Control"] = "no-cache"
        return response

    @app.middleware("http")
    async def security_headers(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        """Browser-enforced defense in depth, independent of the CSRF/origin guard.

        None of these authenticate a caller; they narrow what a successfully
        injected or framed page can do. Content-Type-Options and Frame-Options
        apply to every response (including errors), unlike Cache-Control above
        which is static-asset-specific.
        """
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Content-Security-Policy"] = _CONTENT_SECURITY_POLICY
        return response

    templates = Jinja2Templates(directory=BASE / "templates")

    def _awareness_nav_enabled() -> bool:
        """Jinja global: gate the Briefing nav item on `awareness.enabled`.

        Reads the request-scoped project (set by ProjectContextMiddleware in
        multi-project mode, or the single-project default otherwise) so the
        nav link only appears for a project that actually has awareness
        configured, rather than always showing a page that renders empty.
        """
        from sova.config.context import get_project_dir as _get_ctx_project_dir

        return awareness_service.is_awareness_enabled(_get_ctx_project_dir())

    def _footer_github_user() -> str | None:
        """Jinja global: the request-scoped project's `github_user` for the sidebar footer account row."""
        from sova.config.context import get_project_dir as _get_ctx_project_dir

        return setup_service.get_github_user(_get_ctx_project_dir())

    def _nav_links(prefix: str = "") -> list[NavLink]:
        """Jinja global: the one navigation definition (sova/dashboard/navigation.py) resolved for this page.

        The sidebar, the phone tab bar and the phone More sheet in base.html all render from it.
        """
        return nav_links(prefix, _awareness_nav_enabled())

    def _single_project_name() -> str:
        """Jinja global: the single project's name for the phone top bar (hub mode shows the slug's).

        Distinct from the `project_name` a project page passes (`_project_page`), which also feeds the desktop sidebar
        logo: setting that for a single project would change the desktop layout.
        """
        from sova.config.context import get_project_dir as _get_ctx_project_dir

        project_dir = _get_ctx_project_dir()
        return Path(project_dir).name if project_dir else "SOVA"

    templates.env.globals["awareness_enabled"] = _awareness_nav_enabled
    templates.env.globals["single_project_name"] = _single_project_name
    templates.env.globals["nav_links"] = _nav_links
    templates.env.globals["app_theme_color"] = _APP_THEME_COLOR
    templates.env.globals["github_user"] = _footer_github_user
    # The installed version (derived from git tags by setuptools-scm), so the footer never shows a stale literal.
    templates.env.globals["sova_version"] = get_version
    templates.env.globals["priority_icon"] = priority_icon
    # A page control's label and tooltip come from the settings registry, so they match the Settings page.
    templates.env.globals["setting_meta"] = get_setting_meta
    # The Settings page's section list and the supervisor's switch groups (Settings Overview and Supervisor page).
    templates.env.globals["settings_sections"] = SECTIONS
    templates.env.globals["settings_section_labels"] = SECTION_LABELS
    templates.env.globals["settings_sections_page_data"] = sections_page_data
    templates.env.globals["setting_groups"] = SETTING_GROUPS
    templates.env.globals["supervisor_switch_groups"] = SUPERVISOR_SWITCH_GROUPS
    templates.env.globals["display_json"] = display_json
    # The activity feed's fixed wording (the panel's empty and failed texts, the badge's label), so base.html and the
    # feed module carry none of their own.
    templates.env.globals["feed_labels"] = feed_narration.labels

    # Read wherever a request's project is resolved (sova/dashboard/project.py), and by _project_not_resolved_handler,
    # which answers an unknown /p/{slug}/ with 404 only on a hub.
    app.state.multi_project = is_multi
    if is_multi:
        _setup_multi_project(app, templates)
    else:
        _setup_single_project(app, templates, project_dir)

    return app


def _setup_single_project(
    app: FastAPI,
    templates: Jinja2Templates,
    project_dir: Path | None,
) -> None:
    """Configure routes for single-project mode (backward compatible)."""
    resolved = (project_dir or Path.cwd()).resolve()
    agent_pool.set_project_dir(resolved)
    handoff_store.set_project_dir(resolved)

    # Page routes
    @app.get("/")
    async def home(request: Request) -> RedirectResponse:
        # Non-permanent: unlike /dashboard and /overview below, "/" is a real
        # route in multi-project mode too (the Fleet Manager home page), and
        # the mode is re-detected on every launch. A cached 301 here would
        # keep sending a browser to "/work" after a restart into
        # multi-project mode, where bare "/work" is never registered.
        return RedirectResponse(url=_WORK_URL, status_code=307)

    _register_page_routes(app, templates)
    _register_api_routers(app, prefix="/api")
    _register_a2a_routes(app, prefix="")


def _resolve_registrable_dir(raw: str) -> Path | None:
    """The resolved directory `raw` names inside the setup roots, or None when it is not one.

    An empty or relative path is refused before resolving: `.resolve()` would otherwise turn it into
    the server's working directory (or one under it), which usually sits inside the default `~` root.
    Blocking (resolve, stat), so the caller runs it in a thread.
    """
    try:
        expanded = Path(raw).expanduser() if raw.strip() else None
    except RuntimeError:  # `~nosuchuser/x`
        return None
    if expanded is None or not expanded.is_absolute():
        return None
    try:
        resolved = setup.resolve_allowed_setup_path(raw)
    except HTTPException:
        return None
    return resolved if resolved.is_dir() else None


async def _register_project(req: RegisterRequest) -> dict:
    """Register a project directory inside the setup roots and initialize its database.

    One generic 400 whatever is wrong with the path, so the answer never reveals whether a path
    outside the setup roots exists. The roots are the setup wizard's own (`dashboard.setup_roots`).
    """
    from sova.config.registry import InvalidSlugError, register_project

    def _check_and_register() -> tuple[Path, str] | None:
        # One thread for the resolve, the stat and the registry write (file I/O), so none of it blocks the loop.
        resolved = _resolve_registrable_dir(req.path)
        if resolved is None:
            return None
        return resolved, register_project(resolved, req.slug)

    try:
        registered = await asyncio.to_thread(_check_and_register)
    except InvalidSlugError as exc:
        raise HTTPException(status_code=400, detail="Invalid project slug") from exc
    except ValueError as exc:
        # The directory vanished between the check and registration.
        raise HTTPException(status_code=400, detail=_REGISTER_PATH_REJECTED_DETAIL) from exc
    if registered is None:
        raise HTTPException(status_code=400, detail=_REGISTER_PATH_REJECTED_DETAIL)
    p, result_slug = registered
    await init_db_for_project(p)
    result = {"slug": result_slug, "path": str(p)}
    failure = await asyncio.to_thread(_try_import_legacy_config, p)
    if failure is not None:
        result["warning"] = legacy_import_detail(failure)
    return result


def _uninstall_project(req: UninstallRequest) -> dict[str, bool]:
    """Unregister a project, first removing its SOVA files when asked to."""
    from sova.config.registry import get_project_path, unregister_project

    slug = req.slug.lower()
    project_path = get_project_path(slug)
    if project_path is None or not req.remove_files:
        return {"removed": unregister_project(slug), "files_cleaned": False}

    from sova.cli.commands.project import _uninstall

    try:
        failures = _uninstall(
            path=project_path,
            remove_commands=req.remove_commands,
            remove_rules=req.remove_rules,
            remove_memory=req.remove_memory,
        )
    except SystemExit:
        return {"removed": unregister_project(slug), "files_cleaned": False}
    return {"removed": True, "files_cleaned": len(failures) == 0}


def _setup_multi_project(app: FastAPI, templates: Jinja2Templates) -> None:
    """Configure routes for multi-project mode."""
    from sova.config.registry import unregister_project
    from sova.dashboard.middleware import ProjectContextMiddleware
    from sova.dashboard.routers import fleet_manager

    app.add_middleware(ProjectContextMiddleware)

    # The global (not project-scoped) APIs: the Fleet Manager and the setup wizard routes that name their
    # directory in the request body (setup.router, not setup.project_router, whose command sync acts on the
    # request's own project). Every project-scoped router lives only under /p/{slug}/api.
    global_deps = [Depends(rate_limit_dependency("/api")), Depends(require_same_origin_csrf)]
    app.include_router(fleet_manager.router, prefix="/api", dependencies=global_deps)
    app.include_router(setup.router, prefix="/api", dependencies=global_deps)

    # Home page (Fleet Manager command center)
    @app.get("/")
    async def home(request: Request) -> Response:
        projects = list_projects()
        return _with_csrf_cookie(request, templates.TemplateResponse(request, "home.html", {"projects": projects}))

    # Project API
    # Guarded like every router: a read needs the signed cookie on a non-loopback bind.
    @app.get("/api/projects", dependencies=[Depends(require_same_origin_csrf)])
    async def api_list_projects() -> dict:
        return {"projects": list_projects()}

    @app.post(
        "/api/projects/register",
        dependencies=[Depends(require_same_origin_csrf)],
        responses={400: {"description": "The path or slug cannot be registered"}},
    )
    async def api_register_project(req: RegisterRequest) -> dict:
        return await _register_project(req)

    @app.post("/api/projects/unregister", dependencies=[Depends(require_same_origin_csrf)])
    async def api_unregister_project(req: UnregisterRequest) -> dict:
        removed = unregister_project(req.slug)
        return {"removed": removed}

    @app.post("/api/projects/uninstall", dependencies=[Depends(require_same_origin_csrf)])
    async def api_uninstall_project(req: UninstallRequest) -> dict[str, bool]:
        return _uninstall_project(req)

    # Setup page (global, not project-scoped)
    @app.get("/setup")
    async def setup_page(request: Request) -> Response:
        return _with_csrf_cookie(request, templates.TemplateResponse(request, "setup.html", {"page": "setup"}))

    # Project-scoped page routes (new)
    @app.get("/p/{slug}")
    async def project_redirect(slug: str) -> RedirectResponse:
        # Non-permanent like "/" above: this is the live project entry point
        # (home.html and base.html's sidebar logo both link here), not a
        # retired URL, so a cached 301 would survive any later change to
        # what this route redirects to.
        return RedirectResponse(url=f"/p/{slug}/work", status_code=307)

    @app.get("/p/{slug}/briefing", responses=_UNKNOWN_PROJECT_RESPONSE)
    async def project_briefing(request: Request, slug: str) -> Response:
        return _with_csrf_cookie(request, _project_page(request, templates, slug, "briefing.html", "briefing"))

    @app.get("/p/{slug}/work", responses=_UNKNOWN_PROJECT_RESPONSE)
    async def project_work(request: Request, slug: str) -> Response:
        return _with_csrf_cookie(
            request,
            _project_page(request, templates, slug, "work.html", "work", status_options=_STATUS_OPTIONS),
        )

    @app.get("/p/{slug}/phone", responses=_UNKNOWN_PROJECT_RESPONSE)
    async def project_phone(request: Request, slug: str) -> Response:
        return _with_csrf_cookie(request, _project_page(request, templates, slug, "phone.html", "phone"))

    @app.get("/p/{slug}/manifest.webmanifest")
    async def project_manifest(slug: str) -> JSONResponse:
        try:
            project_path = get_project_path(slug)
        except RegistryUnreadableError:
            # An unreadable registry must not cost the home-screen install its manifest: name it by the slug.
            return _manifest_response(f"/p/{slug}", f"SOVA {slug}")
        if project_path is None:
            raise HTTPException(status_code=404, detail="Unknown project")
        return _manifest_response(f"/p/{slug}", f"SOVA {project_path.name}")

    @app.get("/p/{slug}/work/{run_id}", responses=_UNKNOWN_PROJECT_RESPONSE)
    async def project_work_detail(request: Request, slug: str, run_id: int) -> Response:
        return _with_csrf_cookie(
            request, _project_page(request, templates, slug, "run_detail.html", "work", run_id=run_id)
        )

    # Old routes as redirects. /agents was the Work page's name until the board replaced its task list.
    @app.get("/p/{slug}/agents")
    async def project_agents_redirect(slug: str) -> RedirectResponse:
        return RedirectResponse(url=f"/p/{slug}/work", status_code=301)

    @app.get("/p/{slug}/dashboard")
    async def project_dashboard_redirect(slug: str) -> RedirectResponse:
        return RedirectResponse(url=f"/p/{slug}/work", status_code=301)

    @app.get("/p/{slug}/overview")
    async def project_overview_redirect(slug: str) -> RedirectResponse:
        return RedirectResponse(url=f"/p/{slug}/work", status_code=301)

    @app.get("/p/{slug}/control")
    async def project_control_redirect(slug: str) -> RedirectResponse:
        return RedirectResponse(url=f"/p/{slug}/work", status_code=301)

    @app.get("/p/{slug}/tasks")
    async def project_tasks_redirect(slug: str) -> RedirectResponse:
        return RedirectResponse(url=f"/p/{slug}/work", status_code=301)

    @app.get("/p/{slug}/logs")
    async def project_logs_redirect(slug: str) -> RedirectResponse:
        return RedirectResponse(url=f"/p/{slug}/work", status_code=301)

    @app.get("/p/{slug}/memory")
    async def project_memory_redirect(slug: str) -> RedirectResponse:
        return RedirectResponse(url=f"/p/{slug}/work", status_code=301)

    @app.get("/p/{slug}/runs")
    async def project_runs_redirect(slug: str) -> RedirectResponse:
        return RedirectResponse(url=f"/p/{slug}/work", status_code=301)

    @app.get("/p/{slug}/runs/{run_id}")
    async def project_run_detail_redirect(slug: str, run_id: int) -> RedirectResponse:
        return RedirectResponse(url=f"/p/{slug}/work/{run_id}", status_code=301)

    # Unchanged project pages
    @app.get("/p/{slug}/costs", responses=_UNKNOWN_PROJECT_RESPONSE)
    async def project_costs(request: Request, slug: str) -> Response:
        return _with_csrf_cookie(request, _project_page(request, templates, slug, "costs.html", "costs"))

    @app.get("/p/{slug}/queue", responses=_UNKNOWN_PROJECT_RESPONSE)
    async def project_queue(request: Request, slug: str) -> Response:
        return _with_csrf_cookie(request, _project_page(request, templates, slug, "queue.html", "queue"))

    @app.get("/p/{slug}/specs", responses=_UNKNOWN_PROJECT_RESPONSE)
    async def project_specs(request: Request, slug: str) -> Response:
        return _with_csrf_cookie(request, _project_page(request, templates, slug, "specs.html", "specs"))

    @app.get("/p/{slug}/settings", responses=_UNKNOWN_PROJECT_RESPONSE)
    async def project_settings(request: Request, slug: str) -> Response:
        return _with_csrf_cookie(request, _project_page(request, templates, slug, "settings.html", "settings"))

    @app.get("/p/{slug}/connections", responses=_UNKNOWN_PROJECT_RESPONSE)
    async def project_connections(request: Request, slug: str) -> Response:
        return _with_csrf_cookie(request, _project_page(request, templates, slug, "connections.html", "connections"))

    @app.get("/p/{slug}/lifecycle/{issue_number}", responses=_UNKNOWN_PROJECT_RESPONSE)
    async def project_lifecycle(request: Request, slug: str, issue_number: int) -> Response:
        return _with_csrf_cookie(
            request, _project_page(request, templates, slug, "lifecycle.html", "work", issue_number=issue_number)
        )

    @app.get("/p/{slug}/commands", responses=_UNKNOWN_PROJECT_RESPONSE)
    async def project_commands(request: Request, slug: str) -> Response:
        """Render the command content browser page for a specific project."""
        return _with_csrf_cookie(request, _project_page(request, templates, slug, "commands.html", "commands"))

    @app.get("/p/{slug}/spec/{issue_number}", responses=_UNKNOWN_PROJECT_RESPONSE)
    async def project_spec(request: Request, slug: str, issue_number: str) -> Response:
        return _with_csrf_cookie(
            request, _project_page(request, templates, slug, "spec.html", "work", issue_number=issue_number)
        )

    @app.get("/p/{slug}/supervisor", responses=_UNKNOWN_PROJECT_RESPONSE)
    async def project_supervisor(request: Request, slug: str) -> Response:
        from sova.config.registry import get_project_path

        github_repo = ""
        proj_path = get_project_path(slug)
        if proj_path:
            cfg = _try_load_config(proj_path)
            if cfg is not None:
                github_repo = cfg.github_repo or ""
        page = _project_page(request, templates, slug, "supervisor.html", "supervisor", github_repo=github_repo)
        return _with_csrf_cookie(request, page)

    @app.get("/p/{slug}/fleet", responses=_UNKNOWN_PROJECT_RESPONSE)
    async def project_fleet(request: Request, slug: str) -> Response:
        return _with_csrf_cookie(request, _project_page(request, templates, slug, "fleet.html", "fleet"))

    @app.get("/p/{slug}/oversight", responses=_UNKNOWN_PROJECT_RESPONSE)
    async def project_oversight(request: Request, slug: str) -> Response:
        return _with_csrf_cookie(request, _project_page(request, templates, slug, "oversight.html", "oversight"))

    @app.get("/p/{slug}/pr-metrics", responses=_UNKNOWN_PROJECT_RESPONSE)
    async def project_pr_metrics(request: Request, slug: str) -> Response:
        return _with_csrf_cookie(request, _project_page(request, templates, slug, "pr_metrics.html", "pr-metrics"))

    @app.get("/p/{slug}/style-guide", responses=_UNKNOWN_PROJECT_RESPONSE)
    async def project_style_guide(request: Request, slug: str) -> Response:
        return _with_csrf_cookie(request, _project_page(request, templates, slug, "style_guide.html", "style-guide"))

    @app.get("/p/{slug}/dependency-health", responses=_UNKNOWN_PROJECT_RESPONSE)
    async def project_dependency_health(request: Request, slug: str) -> Response:
        return _with_csrf_cookie(
            request, _project_page(request, templates, slug, "dependency_health.html", "dependency-health")
        )

    @app.get("/p/{slug}/reliability", responses=_UNKNOWN_PROJECT_RESPONSE)
    async def project_reliability(request: Request, slug: str) -> Response:
        return _with_csrf_cookie(request, _project_page(request, templates, slug, "reliability.html", "reliability"))

    # Project-scoped API. There is no unprefixed /api mount: with no project in the URL it would have to guess one.
    _register_api_routers(app, prefix="/p/{slug}/api")
    _register_a2a_routes(app, prefix="/p/{slug}")


def _project_page(
    request: Request,
    templates: Jinja2Templates,
    slug: str,
    template: str,
    page: str,
    **extra: object,
) -> object:
    """Render a project-scoped page with context, or 404 for a slug the registry does not hold."""
    from sova.config.registry import get_project_path

    project_path = get_project_path(slug)
    if project_path is None:
        raise HTTPException(status_code=404, detail="Unknown project")
    ctx = {
        "page": page,
        "project_slug": slug,
        "project_name": project_path.name,
        "prefix": f"/p/{slug}",
        **extra,
    }
    return templates.TemplateResponse(request, template, ctx)


def web_app_manifest(prefix: str, name: str) -> dict[str, object]:
    """The web app manifest for a project at `prefix` ('' in single-project mode).

    Added to the iOS or Android home screen, the dashboard opens on the phone Home page without browser chrome. The
    scope is the whole site, so Add Project (`/setup`, outside any project prefix) stays inside the app window.
    """
    return {
        "id": f"{prefix}/phone",
        "name": name,
        "short_name": "SOVA",
        "start_url": f"{prefix}/phone",
        "scope": "/",
        "display": "standalone",
        "background_color": _APP_BACKGROUND_COLOR,
        "theme_color": _APP_THEME_COLOR,
        "icons": [
            {"src": "/static/icon-192.png", "sizes": "192x192", "type": "image/png"},
            {"src": "/static/icon-512.png", "sizes": "512x512", "type": "image/png"},
        ],
    }


def _manifest_response(prefix: str, name: str) -> JSONResponse:
    return JSONResponse(web_app_manifest(prefix, name), media_type="application/manifest+json")


def _with_csrf_cookie(request: Request, response: Response) -> Response:
    """Issue a fresh double-submit CSRF cookie on a page that POSTs to a guarded endpoint.

    Only the pages whose own JS calls a ``require_same_origin_csrf`` route need
    the cookie, so it is attached per route rather than by middleware.
    """
    issue_csrf_cookie(response, request)
    return response


def _register_page_routes(app: FastAPI, templates: Jinja2Templates) -> None:
    """Register non-prefixed page routes (single-project mode)."""

    # New pages
    @app.get("/briefing")
    async def briefing_page(request: Request) -> Response:
        return _with_csrf_cookie(request, templates.TemplateResponse(request, "briefing.html", {"page": "briefing"}))

    @app.get("/work")
    async def work_page(request: Request) -> Response:
        return _with_csrf_cookie(
            request,
            templates.TemplateResponse(request, "work.html", {"page": "work", "status_options": _STATUS_OPTIONS}),
        )

    @app.get("/phone")
    async def phone_page(request: Request) -> Response:
        return _with_csrf_cookie(request, templates.TemplateResponse(request, "phone.html", {"page": "phone"}))

    @app.get("/manifest.webmanifest")
    async def manifest() -> JSONResponse:
        return _manifest_response("", "SOVA")

    @app.get("/agents")
    async def agents_redirect() -> RedirectResponse:
        return RedirectResponse(url=_WORK_URL, status_code=301)

    @app.get("/work/{run_id}")
    async def work_detail_page(request: Request, run_id: int) -> Response:
        return _with_csrf_cookie(
            request, templates.TemplateResponse(request, "run_detail.html", {"page": "work", "run_id": run_id})
        )

    # Old pages kept as redirects
    @app.get("/dashboard")
    async def dashboard_redirect() -> RedirectResponse:
        return RedirectResponse(url=_WORK_URL, status_code=301)

    @app.get("/overview")
    async def overview_redirect() -> RedirectResponse:
        return RedirectResponse(url=_WORK_URL, status_code=301)

    @app.get("/control")
    async def control_redirect() -> RedirectResponse:
        return RedirectResponse(url=_WORK_URL, status_code=301)

    @app.get("/tasks")
    async def tasks_redirect() -> RedirectResponse:
        return RedirectResponse(url=_WORK_URL, status_code=301)

    @app.get("/logs")
    async def logs_redirect() -> RedirectResponse:
        return RedirectResponse(url=_WORK_URL, status_code=301)

    @app.get("/memory")
    async def memory_redirect() -> RedirectResponse:
        return RedirectResponse(url=_WORK_URL, status_code=301)

    @app.get("/runs")
    async def runs_redirect() -> RedirectResponse:
        return RedirectResponse(url=_WORK_URL, status_code=301)

    @app.get("/runs/{run_id}")
    async def run_detail_redirect(run_id: int) -> RedirectResponse:
        return RedirectResponse(url=f"/work/{run_id}", status_code=301)

    # Unchanged pages
    @app.get("/costs")
    async def costs_page(request: Request) -> Response:
        return _with_csrf_cookie(request, templates.TemplateResponse(request, "costs.html", {"page": "costs"}))

    @app.get("/pr-metrics")
    async def pr_metrics_page(request: Request) -> Response:
        return _with_csrf_cookie(
            request, templates.TemplateResponse(request, "pr_metrics.html", {"page": "pr-metrics"})
        )

    @app.get("/queue")
    async def queue_page(request: Request) -> Response:
        return _with_csrf_cookie(request, templates.TemplateResponse(request, "queue.html", {"page": "queue"}))

    @app.get("/specs")
    async def specs_page(request: Request) -> Response:
        return _with_csrf_cookie(request, templates.TemplateResponse(request, "specs.html", {"page": "specs"}))

    @app.get("/settings")
    async def settings_page(request: Request) -> Response:
        return _with_csrf_cookie(request, templates.TemplateResponse(request, "settings.html", {"page": "settings"}))

    @app.get("/connections")
    async def connections_page(request: Request) -> Response:
        page = templates.TemplateResponse(request, "connections.html", {"page": "connections"})
        return _with_csrf_cookie(request, page)

    @app.get("/lifecycle/{issue_number}")
    async def lifecycle_page(request: Request, issue_number: int) -> Response:
        return _with_csrf_cookie(
            request,
            templates.TemplateResponse(request, "lifecycle.html", {"page": "work", "issue_number": issue_number}),
        )

    @app.get("/commands")
    async def commands_page(request: Request) -> Response:
        """Render the command content browser page."""
        return _with_csrf_cookie(request, templates.TemplateResponse(request, "commands.html", {"page": "commands"}))

    @app.get("/spec/{issue_number}")
    async def spec_page(request: Request, issue_number: str) -> Response:
        return _with_csrf_cookie(
            request, templates.TemplateResponse(request, "spec.html", {"page": "work", "issue_number": issue_number})
        )

    @app.get("/supervisor")
    async def supervisor_page(request: Request) -> Response:
        try:
            from sova.dashboard.project import resolve_active_project

            sup_cfg = load_config(await resolve_active_project(request))
            github_repo = sup_cfg.github_repo or ""
        except Exception:  # noqa: BLE001 (page renders without the repo name if config is unavailable)
            log.debug("Failed to load github_repo for supervisor page", exc_info=True)
            github_repo = ""
        page = templates.TemplateResponse(
            request, "supervisor.html", {"page": "supervisor", "github_repo": github_repo}
        )
        return _with_csrf_cookie(request, page)

    @app.get("/dependency-health")
    async def dependency_health_page(request: Request) -> Response:
        return _with_csrf_cookie(
            request, templates.TemplateResponse(request, "dependency_health.html", {"page": "dependency-health"})
        )

    @app.get("/reliability")
    async def reliability_page(request: Request) -> Response:
        return _with_csrf_cookie(
            request, templates.TemplateResponse(request, "reliability.html", {"page": "reliability"})
        )

    @app.get("/fleet")
    async def fleet_page(request: Request) -> Response:
        return _with_csrf_cookie(request, templates.TemplateResponse(request, "fleet.html", {"page": "fleet"}))

    @app.get("/oversight")
    async def oversight_page(request: Request) -> Response:
        return _with_csrf_cookie(request, templates.TemplateResponse(request, "oversight.html", {"page": "oversight"}))

    @app.get("/style-guide")
    async def style_guide_page(request: Request) -> Response:
        return _with_csrf_cookie(
            request, templates.TemplateResponse(request, "style_guide.html", {"page": "style-guide"})
        )


def _register_api_routers(app: FastAPI, *, prefix: str) -> None:
    """Register API routers under the given prefix.

    Every router gets ``require_same_origin_csrf`` applied here rather than opted
    into per mutating route: the guard self-exempts safe methods (GET/HEAD/OPTIONS),
    so this covers every mutating route a router carries by construction, including
    one added later with no per-route annotation. The sole exception is ``mcp.router``
    (its own bearer-token scheme already authenticates every call, and `/mcp` is a
    single JSON-RPC POST endpoint a browser page is not meant to call with a cookie).

    ``dashboard.rate_limit_per_minute`` is applied the same way, ahead of the CSRF guard so
    a rejected request still counts, and on ``mcp.router`` too (every local agent shares the
    loopback key there); only the websocket router goes without it (sova/dashboard/rate_limit.py).
    """
    rate_limit_dep = Depends(rate_limit_dependency(prefix))
    guard_deps = [rate_limit_dep, Depends(require_same_origin_csrf)]
    app.include_router(auth.router, prefix=prefix, dependencies=guard_deps)
    app.include_router(auth.connections_router, prefix=prefix, dependencies=guard_deps)
    app.include_router(overview.router, prefix=prefix, dependencies=guard_deps)
    app.include_router(runs.router, prefix=prefix, dependencies=guard_deps)
    app.include_router(costs.router, prefix=prefix, dependencies=guard_deps)
    app.include_router(briefing.router, prefix=prefix, dependencies=guard_deps)
    app.include_router(handoff.router, prefix=prefix, dependencies=guard_deps)
    app.include_router(health.router, prefix=prefix, dependencies=guard_deps)
    app.include_router(models.router, prefix=prefix, dependencies=guard_deps)
    app.include_router(tasks.router, prefix=prefix, dependencies=guard_deps)
    app.include_router(queue.router, prefix=prefix, dependencies=guard_deps)
    app.include_router(settings.router, prefix=prefix, dependencies=guard_deps)
    app.include_router(setup.router, prefix=prefix, dependencies=guard_deps)
    app.include_router(setup.project_router, prefix=prefix, dependencies=guard_deps)
    app.include_router(agents.router, prefix=prefix, dependencies=guard_deps)
    # agents.ws_router carries only the /ws/agents/status websocket route: the CSRF
    # dependency expects an HTTP Request, which FastAPI cannot supply to a websocket
    # handler, so that one route is split onto its own router and checks the handshake
    # Origin itself (validate_websocket_origin in sova/dashboard/security.py).
    app.include_router(agents.ws_router, prefix=prefix)
    app.include_router(work.router, prefix=prefix, dependencies=guard_deps)
    app.include_router(issues.router, prefix=prefix, dependencies=guard_deps)
    app.include_router(lifecycle.router, prefix=prefix, dependencies=guard_deps)
    app.include_router(commands.router, prefix=prefix, dependencies=guard_deps)
    app.include_router(commands.moved_router, prefix=prefix, dependencies=guard_deps)
    app.include_router(spec.router, prefix=prefix, dependencies=guard_deps)
    app.include_router(prs.router, prefix=prefix, dependencies=guard_deps)
    app.include_router(quota.router, prefix=prefix, dependencies=guard_deps)
    app.include_router(dependencies.router, prefix=prefix, dependencies=guard_deps)
    app.include_router(dependency_health.router, prefix=prefix, dependencies=guard_deps)
    app.include_router(resources.router, prefix=prefix, dependencies=guard_deps)
    app.include_router(supervisor.router, prefix=prefix, dependencies=guard_deps)
    app.include_router(oversight.router, prefix=prefix, dependencies=guard_deps)
    app.include_router(mcp.router, prefix=prefix, dependencies=[rate_limit_dep])
    app.include_router(feed.router, prefix=prefix, dependencies=guard_deps)
    app.include_router(conversations.router, prefix=prefix, dependencies=guard_deps)
    app.include_router(fleet_insights.router, prefix=prefix, dependencies=guard_deps)
    app.include_router(reliability.router, prefix=prefix, dependencies=guard_deps)


def _register_a2a_routes(app: FastAPI, *, prefix: str) -> None:
    """Register A2A protocol endpoints: Agent Card discovery + task management.

    The /.well-known/agent.json endpoint is at the root (A2A spec).
    Task management endpoints are under ``{prefix}/a2a``: ``/a2a`` on a single-project
    server, ``/p/{slug}/a2a`` on a multi-project one, so every task read or
    cancel resolves the project from the URL like the rest of the scoped API.
    Both are gated behind the a2a.enabled config flag.
    """
    from sova.dashboard.routers import a2a as a2a_router

    app.include_router(a2a_router.router, prefix=prefix)

    @app.get("/.well-known/agent.json")
    async def well_known_agent_card(request: Request) -> Response:
        from sova.a2a.agent_card import generate_agent_card
        from sova.config.context import resolve_project_dir_or_none
        from sova.runs.pool import get_default_project_dir

        project_dir = resolve_project_dir_or_none(default_project_dir=get_default_project_dir())
        if project_dir is None:
            endpoint_base = str(request.base_url).rstrip("/")
            card = generate_agent_card(endpoint_base=endpoint_base)
            return JSONResponse(content=card)

        cfg = load_config(project_dir)
        if not cfg.a2a.enabled:
            raise HTTPException(status_code=404, detail="A2A protocol is disabled")

        endpoint_base = cfg.a2a.endpoint_base or str(request.base_url).rstrip("/")
        card = generate_agent_card(endpoint_base=endpoint_base)
        return JSONResponse(content=card)
