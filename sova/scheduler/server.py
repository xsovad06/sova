"""Combined FastAPI dashboard + asyncio scheduler daemon.

Runs the SOVA dashboard and the watch loop in a single process,
sharing the same event loop. The scheduler runs as a background
asyncio task alongside the uvicorn ASGI server.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import signal
import socket
import time
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from sova.config.loader import load_config
from sova.config.models import ProjectConfig
from sova.db.session import get_session
from sova.scheduler import service
from sova.utils import daemon_health
from sova.utils.logging import get_logger
from sova.utils.process import is_process_alive
from sova.utils.service_manager import is_service_managed
from sova.utils.version import get_code_staleness, get_git_sha, get_version

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

log = get_logger(component="scheduler.server")

# PID file location for server status/stop commands
_DEFAULT_PID_DIR = Path.home() / ".config" / "sova"

# A SOVA project's state directory; its presence is what marks a directory as an installed project.
_PROJECT_STATE_DIR = ".claude"

# stop_server() waits this long after SIGTERM before escalating to SIGKILL,
# then this long after SIGKILL before giving up. Total bounded wait stays
# comfortably under systemd's default TimeoutStopSec (90s).
_SIGTERM_TIMEOUT_SECONDS = 10.0
_SIGKILL_TIMEOUT_SECONDS = 5.0
_POLL_INTERVAL_SECONDS = 0.3

# Timeout for the port-listening probe used as a fallback liveness signal.
_PORT_PROBE_TIMEOUT_SECONDS = 1.0

# The health payload's push report is bounded like the database probe beside it.
_PUSH_REPORT_TIMEOUT_SECONDS = 2.0

# /api/health reports "degraded" once the watch loop's last completed scan is
# older than this multiple of the idle poll interval (the longest interval
# the loop is expected to ever sleep between scans). Three, not one, so a
# single slow or retried cycle is not reported as a stall.
_STALE_SCAN_MULTIPLIER = 3

# A single-project server whose scheduler is enabled reports "degraded" when its watch loop is absent this long
# after ``_start_scheduler()``. The loop task creates ``WatchLoop`` on its first turn, so the window only has to
# cover that gap; it keeps the very first health probes from flapping. Fixed rather than derived from the
# never-scanned window (``_STALE_SCAN_MULTIPLIER * watch.interval_idle``): that one waits out a whole idle poll
# interval, often minutes, while a loop that never got created is wrong within one event-loop turn, so tying the
# two together would hide a missing loop for as long as the operator's idle interval.
_SCHEDULER_START_GRACE_SECONDS = 30.0


def _build_ready_notifying_server(config: object) -> object:
    """A ``uvicorn.Server`` that tells systemd it is ready once the port is bound, not before.

    uvicorn runs the lifespan startup (which includes startup recovery) before it binds the listening
    socket, so ``READY=1`` from the lifespan would precede the first accepted connection, and a failed
    bind would follow a "ready" report. ``startup()`` returning with ``started`` set is the real signal.
    """
    import uvicorn

    class _ReadyNotifyingServer(uvicorn.Server):
        async def startup(self, sockets: list[socket.socket] | None = None) -> None:
            await super().startup(sockets=sockets)
            if self.started:
                service.sd_notify("READY=1")

    return _ReadyNotifyingServer(config)


async def query_digest_stats(session: AsyncSession, cutoff: datetime) -> tuple[int, int, int, Decimal]:
    """Query task and cost statistics for a time period.

    Shared by both the CLI ``digest`` command and the server API endpoint.
    Returns (completed, failed, in_progress, total_cost); the cost is the Decimal sum of
    ``CostRecord.cost_usd``, ``Decimal("0")`` when nothing was recorded.
    """
    from sqlalchemy import func, select

    from sova.db.models import CostRecord, TaskRun

    completed_result = await session.execute(
        select(func.count(TaskRun.id)).where(
            TaskRun.status == "done",
            TaskRun.started_at >= cutoff,
        )
    )
    completed = completed_result.scalar() or 0

    failed_result = await session.execute(
        select(func.count(TaskRun.id)).where(
            TaskRun.status == "failed",
            TaskRun.started_at >= cutoff,
        )
    )
    failed = failed_result.scalar() or 0

    in_progress_result = await session.execute(
        select(func.count(TaskRun.id)).where(
            TaskRun.status.in_(["running", "pending"]),
            TaskRun.started_at >= cutoff,
        )
    )
    in_progress = in_progress_result.scalar() or 0

    cost_result = await session.execute(
        select(func.sum(CostRecord.cost_usd)).where(
            CostRecord.recorded_at >= cutoff,
        )
    )
    total_cost = cost_result.scalar() or Decimal("0")

    return completed, failed, in_progress, total_cost


class SOVAServer:
    """Combined dashboard + scheduler daemon.

    ``sova server start`` creates an instance and calls ``run()``,
    which starts the FastAPI dashboard and, when ``multi_project`` is
    ``False``, the single-project watch loop.  In multi-project mode
    the watch loop is skipped (supervisor daemons are started by the
    dashboard lifespan instead).
    """

    def __init__(
        self,
        *,
        config: ProjectConfig,
        project_dir: Path | None = None,
        host: str = "127.0.0.1",
        port: int = 8111,
        multi_project: bool = False,
        verbose_log: bool = False,
    ) -> None:
        self._config = config
        self._project_dir = project_dir
        self._multi_project = multi_project
        self._verbose_log = verbose_log
        self.host = host
        self.port = port
        self._running = False
        self._watch_task: asyncio.Task[None] | None = None
        self._watch_loop = None
        # Set by _run_watch_loop() when the loop dies on an exception, before it clears _watch_loop, so /api/health
        # can tell a crashed loop from one that has not started yet.
        self._watch_loop_crashed = False
        self._scheduler_started_at: float | None = None
        # Hub only: slugs whose missing or non-SOVA directory /api/health has already logged, so a monitor polling
        # health does not repeat the same warning forever.
        self._warned_unprobeable: set[str] = set()
        # The push report's worker thread while it runs, and the last report it produced (see _bounded_push_report).
        self._push_report_task: asyncio.Future[dict] | None = None
        self._last_push_report: dict = {"projects": {}}
        self._start_time = time.monotonic()

    @property
    def is_running(self) -> bool:
        return self._running

    def create_app(self) -> FastAPI:
        """Create the FastAPI app with scheduler lifecycle hooks and status endpoint."""
        from sova.dashboard.app import create_app as create_dashboard_app

        # Build the dashboard app
        if self._multi_project:
            dashboard_app = create_dashboard_app(
                project_dir=None,
                multi_project=True,
                host=self.host,
                port=self.port,
                verbose_log=self._verbose_log,
            )
        else:
            dashboard_app = create_dashboard_app(
                project_dir=self._project_dir,
                multi_project=False,
                host=self.host,
                port=self.port,
                verbose_log=self._verbose_log,
            )

        # Replace lifespan to add scheduler startup/shutdown
        dashboard_app.router.lifespan_context = self._create_combined_lifespan(dashboard_app.router.lifespan_context)

        # Add scheduler endpoints
        self._add_scheduler_routes(dashboard_app)
        self._add_health_route(dashboard_app)

        return dashboard_app

    def _create_combined_lifespan(
        self, original_lifespan: Callable[[FastAPI], AbstractAsyncContextManager[Any]]
    ) -> Callable[[FastAPI], AbstractAsyncContextManager[None]]:
        """Create a combined lifespan context manager for scheduler and dashboard."""
        server = self

        @asynccontextmanager
        async def combined_lifespan(app: FastAPI) -> AsyncIterator[None]:
            async with original_lifespan(app):
                if server._config.server.scheduler_enabled and not server._multi_project:
                    server._start_scheduler()
                # After the dashboard lifespan's startup recovery, so READY=1 and the first health
                # response both describe a fully started server.
                watchdog_task = server._announce_ready()
                try:
                    yield
                finally:
                    service.sd_notify("STOPPING=1")
                    if is_service_managed():
                        service.remove_sighup_handler(asyncio.get_running_loop())
                    if watchdog_task is not None:
                        watchdog_task.cancel()
                        await asyncio.gather(watchdog_task, return_exceptions=True)
                    await server._stop_scheduler()

        return combined_lifespan

    def _add_scheduler_routes(self, dashboard_app: FastAPI) -> None:
        """Add scheduler API routes to the dashboard app."""
        from fastapi import APIRouter, Depends

        from sova.dashboard.rate_limit import rate_limit_dependency

        scheduler_router = APIRouter(prefix="/api/scheduler", tags=["scheduler"])

        @scheduler_router.get("/status")
        async def scheduler_status() -> dict:
            return self._get_scheduler_status()

        @scheduler_router.get("/health")
        async def scheduler_health() -> dict:
            return await self._get_scheduler_health()

        @scheduler_router.get("/digest")
        async def scheduler_digest(hours: int = 24) -> dict:
            return await self._get_scheduler_digest(hours)

        # The router's own prefix is already in each route's path, so the bucket prefix is empty.
        dashboard_app.include_router(scheduler_router, dependencies=[Depends(rate_limit_dependency(""))])

    def _add_health_route(self, dashboard_app: FastAPI) -> None:
        """Add general health check route to the dashboard app."""

        @dashboard_app.get("/api/health")
        async def health_check() -> JSONResponse:
            body = await self._get_health_check()
            # 503 on "degraded" so a probe that only reads the status code (a load balancer, a
            # Kubernetes-style check, curl --fail) sees it; the JSON body is the same either way.
            return JSONResponse(body, status_code=503 if body["status"] == "degraded" else 200)

    def _get_scheduler_status(self) -> dict:
        """Get basic scheduler status."""
        return {
            "running": self._running,
            "active_tasks": 0,
            "scheduler_enabled": self._config.server.scheduler_enabled,
            "watch_interval": self._config.watch.interval_active,
            "idle_interval": self._config.watch.interval_idle,
            "max_parallel": self._config.max_parallel_agents,
        }

    async def _get_scheduler_health(self) -> dict:
        """Get detailed scheduler health metrics."""
        uptime = time.monotonic() - self._start_time
        agents_active = self._count_active_agents()

        scheduler_health_data = self._get_watch_loop_health()
        db_connected = await self._check_db_connection()

        return {
            "status": "healthy" if db_connected else "degraded",
            "uptime_seconds": round(uptime, 1),
            "scheduler": scheduler_health_data,
            "agents": {
                "running": agents_active,
                "max_parallel": self._config.max_parallel_agents,
            },
            "db": {
                "connected": db_connected,
            },
        }

    def _get_watch_loop_health(self) -> dict:
        """Get watch loop health metrics."""
        health_data = {
            "running": self._running,
            "last_scan_at": None,
            "scans_total": 0,
            "errors_total": 0,
        }
        if self._watch_loop:
            watch_health = self._watch_loop.health()
            health_data.update(
                {
                    "last_scan_at": watch_health.get("last_scan_at"),
                    "scans_total": watch_health.get("scans_total", 0),
                    "errors_total": watch_health.get("errors_total", 0),
                }
            )
        return health_data

    async def _check_db_connection(self) -> bool:
        """Check if database is connected and responsive."""
        try:
            from sqlalchemy import text

            session = await get_session(self._project_dir)
            try:
                await session.execute(text("SELECT 1"))
                return True
            finally:
                await session.close()
        except Exception:  # noqa: BLE001 (health probe reports unhealthy rather than propagating)
            log.warning("server.db_health_check_failed", exc_info=True)
            return False

    def _count_active_agents(self) -> int:
        """Count currently active agents across all projects."""
        try:
            from sova.runs.pool import list_all_pools

            return sum(len(pa.agents) for pa in list_all_pools().values())
        except (ImportError, AttributeError):
            log.warning("server.agent_count_failed", exc_info=True)
            return 0

    async def _get_scheduler_digest(self, hours: int) -> dict:
        """Get task completion summary and cost for the specified period."""
        cutoff = datetime.now(UTC) - timedelta(hours=hours)
        session = await get_session(self._project_dir)
        try:
            completed, failed, in_progress, total_cost = await query_digest_stats(session, cutoff)
        finally:
            await session.close()

        # The numeric field is a float, not the Decimal sum: under a response model pydantic serializes a
        # Decimal as a JSON string, while this field is a number. The summary formats the Decimal itself so
        # it keeps two places ("$1.50", not "$1.5").
        cost_formatted = round(float(total_cost), 2)
        summary = f"{completed} tasks completed, {failed} failed, ${total_cost:.2f} spent in last {hours}h"

        return {
            "period_hours": hours,
            "tasks": {
                "completed": completed,
                "failed": failed,
                "in_progress": in_progress,
            },
            "cost_usd": cost_formatted,
            "summary": summary,
        }

    async def _probe_database(self) -> bool:
        """The bounded ``SELECT 1`` probe (``sova.db.health.check_db_health``); False on failure or timeout."""
        from sova.db.health import check_db_health

        return await check_db_health(self._project_dir) == "ok"

    async def _probe_project_databases(self) -> dict[str, str]:
        """Hub only: probe every registered project's database, keyed by slug ("ok" or "unreachable").

        A registered directory that no longer exists, or exists without a ``.claude/``, is "unreachable" without a
        probe, since opening its database would create files there; each such slug is logged once per process.
        Empty when no project is registered (and when the registry cannot be read, which ``registry_readable()``
        reports separately).
        """
        from sova.config.registry import list_projects
        from sova.db.health import check_db_health

        async def probe(slug: str, path: Path) -> str:
            if not path.is_dir():
                reason = "missing"
            elif not (path / _PROJECT_STATE_DIR).is_dir():
                reason = "not_a_sova_project"
            else:
                reason = ""
            if reason:
                if slug not in self._warned_unprobeable:
                    self._warned_unprobeable.add(slug)
                    log.warning("server.project_unprobeable", slug=slug, path=str(path), reason=reason)
                return "unreachable"
            return "ok" if await check_db_health(path) == "ok" else "unreachable"

        projects = list_projects()
        results = await asyncio.gather(*(probe(slug, Path(path)) for slug, path in projects.items()))
        return dict(zip(projects, results, strict=True))

    def _project_daemons(self) -> dict[str, dict]:
        """Hub only: each registered project's daemons, keyed by slug.

        A project registered since the hub started has none yet, and one unregistered since is left out. An
        unreadable registry reports no project (``registry`` already says so).
        """
        from sova.config.registry import list_projects

        try:
            registered = list_projects()
        except Exception:  # noqa: BLE001 (an unreadable registry is reported by the registry key and never raised)
            log.debug("server.daemons_registry_unreadable", exc_info=True)
            return {}
        return {slug: {"daemons": daemon_health.snapshot(Path(path_str))} for slug, path_str in registered.items()}

    async def _get_health_check(self) -> dict:
        """Get general health check status.

        ``status`` is "degraded" when the watch loop has stalled, crashed or is missing (single-project, scheduler
        enabled), or a database probe fails. On the hub ``databases`` carries one probe per registered project, and
        ``database`` is "ok" only when every one of them is. A hub with no registered project has no database of
        its own to probe, so it reports "ok" without opening one: the start directory (the home directory by
        default) is not a project, and probing it would create a database there. A hub whose registry file exists
        but cannot be read reports ``registry: "unreadable"`` and "degraded", since it cannot know its projects.
        The hub also reports its background daemons, per project under ``projects`` and its own under
        ``hub_daemons``, and is "degraded" while one of them is stalled.
        """
        from sova.config.registry import registry_readable

        uptime = time.monotonic() - self._start_time
        agents_active = self._count_active_agents()
        registry_ok = True
        daemon_stalled = False
        if self._multi_project:
            registry_ok = registry_readable()
            databases = await self._probe_project_databases()
            database_ok = all(result == "ok" for result in databases.values())
            projects = self._project_daemons()
            hub_daemons = daemon_health.snapshot(None)
            daemon_stalled = any(
                daemon["state"] == daemon_health.DaemonState.STALLED
                for daemons in (hub_daemons, *(project["daemons"] for project in projects.values()))
                for daemon in daemons.values()
            )
        else:
            databases = {}
            database_ok = await self._probe_database()
        healthy = database_ok and registry_ok
        status = self._compute_health_status(daemon_stalled=daemon_stalled) if healthy else "degraded"
        # Informational only: a stale-but-working server must not trip an external probe, so this never
        # feeds ``status``.
        staleness = get_code_staleness()
        body = {
            "status": status,
            "database": "ok" if database_ok else "unreachable",
            "uptime_s": round(uptime, 1),
            "scheduler_running": self._running,
            "agents_active": agents_active,
            "version": get_version(),
            "git_sha": get_git_sha(),
            "code_sha": staleness.startup_sha,
            "checkout_sha": staleness.current_sha,
            "restart_required": staleness.restart_required,
        }
        if self._multi_project:
            body["databases"] = databases
            body["registry"] = "ok" if registry_ok else "unreadable"
            body["projects"] = projects
            body["hub_daemons"] = hub_daemons
        body["push"] = await self._bounded_push_report()
        return body

    async def _bounded_push_report(self) -> dict:
        """``_push_report()`` off the event loop and bounded like the database probe, so a locked project database
        (``load_config()`` may read it on a cache miss) never stalls the health endpoint a service manager polls.

        A stalled worker thread cannot be cancelled, so at most one runs at a time: while it is still going, a
        later poll waits on the same one (never starting another, which would fill the default executor) and, on a
        timeout, answers the last report it has with ``"stale": true`` added, so a monitor can tell it from a fresh one
        (a fresh report carries no ``stale`` key). An unexpected failure reports no project rather than failing the
        probe."""
        task = self._push_report_task
        if task is None or task.done():
            task = asyncio.ensure_future(asyncio.to_thread(self._push_report))
            task.add_done_callback(lambda done: done.cancelled() or done.exception())  # a late error is never unread
            self._push_report_task = task
        try:
            report = await asyncio.wait_for(asyncio.shield(task), _PUSH_REPORT_TIMEOUT_SECONDS)
        except TimeoutError:
            log.warning("server.push_report_timeout", timeout_s=_PUSH_REPORT_TIMEOUT_SECONDS)
            return {**self._last_push_report, "stale": True}
        except Exception:  # noqa: BLE001 (the push report is informational and must not fail the health probe)
            log.warning("server.push_report_failed", exc_info=True)
            return {"projects": {}}
        self._last_push_report = report
        return report

    def _push_report(self) -> dict:
        """Each project's ntfy delivery state (``sova.ipc.notifications.push_status``), never graded into ``status``.

        One shape in both modes, ``{"projects": {name: entry}}``: the hub keys each registered project by slug,
        skipping a directory without ``.claude/`` (``databases`` already reports it); a single-project server keys
        its one project by directory name. A project whose config does not load is still reported, with
        ``configured: null``, so an ongoing push outage stays visible. An unreadable registry reports no project
        (``registry`` already says so). The config is read fresh, so ``configured`` follows a settings change
        without a restart.
        """
        from sova.config.registry import list_projects
        from sova.ipc.notifications import push_status

        def status_for(path: Path, fallback: ProjectConfig | None) -> dict:
            try:
                config = load_config(path)
            except Exception:  # noqa: BLE001 (an unloadable config must not fail the health probe)
                log.debug("server.push_config_unloadable", path=str(path), exc_info=True)
                config = fallback
            return push_status(path, config.notification if config is not None else None)

        if not self._multi_project:
            if self._project_dir is None:
                path = Path.cwd()
                return {"projects": {path.name: push_status(path, self._config.notification)}}
            return {"projects": {self._project_dir.name: status_for(self._project_dir, self._config)}}
        try:
            registered = list_projects()
        except Exception:  # noqa: BLE001 (an unreadable registry is reported by the registry key and never raised)
            log.debug("server.push_registry_unreadable", exc_info=True)
            return {"projects": {}}
        return {
            "projects": {
                slug: status_for(Path(path_str), None)
                for slug, path_str in registered.items()
                if (Path(path_str) / _PROJECT_STATE_DIR).is_dir()
            }
        }

    def _scheduler_dead(self) -> bool:
        """True when this server should run a watch loop and it has crashed or is still missing past the grace window.

        Only a single-project server with the scheduler enabled runs one (the hub never does), so ``--no-scheduler``,
        ``server.scheduler_enabled = false`` and the hub are never dead. A server whose lifespan has not reached
        ``_start_scheduler()`` yet is starting, not dead.
        """
        if self._multi_project or not self._config.server.scheduler_enabled:
            return False
        if self._watch_loop_crashed:
            return True
        if self._watch_loop is not None or self._scheduler_started_at is None:
            return False
        return time.monotonic() - self._scheduler_started_at > _SCHEDULER_START_GRACE_SECONDS

    def _compute_health_status(self, *, daemon_stalled: bool = False) -> str:
        """Report "degraded" once the watch loop has died or its last scan has gone stale, or a hub daemon has stalled.

        A dead loop (``_scheduler_dead()``) is "degraded" whatever its last scan said.

        A loop that is mid-task reports "ok". ``WatchLoop.run()`` awaits
        ``process_task()`` inline, and a developer pipeline routinely runs far
        longer than ``watch.interval_idle``, so a frozen ``last_scan_at``
        during a run means busy, not wedged.

        A loop that has never completed a scan reports "ok" only within the
        same staleness window applied below, counted from this process's own
        start time: a loop that just started, or is disabled/not running in
        this process, hasn't had a chance to scan yet. Past that window with
        still no ``last_scan_at``, "ok" would hide a loop whose ``scan()``
        has been failing (e.g. on a persistent ``AdapterError``) on every
        attempt since startup and never getting far enough to record one.

        An unusable ``last_scan_at`` reports "ok" too: both ``ValueError``
        (an unparseable string) and ``TypeError`` (a non-string value, or a
        naive timestamp reaching the subtraction) are caught, so a health
        probe never turns into a 500.
        """
        if daemon_stalled or self._scheduler_dead():
            return "degraded"
        if not self._watch_loop:
            return "ok"

        health = self._watch_loop.health()
        if health.get("processing"):
            return "ok"

        staleness_threshold = self._config.watch.interval_idle * _STALE_SCAN_MULTIPLIER
        last_scan_at = health.get("last_scan_at")
        if not last_scan_at:
            uptime = time.monotonic() - self._start_time
            return "degraded" if uptime > staleness_threshold else "ok"

        try:
            scanned_at = datetime.fromisoformat(last_scan_at)
            age_seconds = (datetime.now(UTC) - scanned_at).total_seconds()
        except (TypeError, ValueError):
            return "ok"

        return "degraded" if age_seconds > staleness_threshold else "ok"

    def _announce_ready(self) -> asyncio.Task[None] | None:
        """Hook the process into its service manager once the lifespan startup is complete.

        Installs the SIGHUP log-reopen handler and, only when systemd configured a watchdog, starts the
        task that pings it while the process is live (see ``_is_live``). Returns that task. ``READY=1`` is not sent
        here: uvicorn binds its listening socket after the lifespan startup, so ``run()`` sends it from
        ``_ReadyNotifyingServer`` once the port is actually accepting connections.
        """
        if is_service_managed():
            service.install_sighup_handler(asyncio.get_running_loop())
        interval = service.watchdog_ping_interval()
        if interval is None:
            return None
        return asyncio.create_task(service.watchdog_loop(interval, self._is_live))

    async def _is_live(self) -> bool:
        """Process liveness for the watchdog: True whenever the event loop gets to run this coroutine.

        Deliberately neither the ``/api/health`` predicate nor the database probe. The watch loop goes "degraded"
        when a tracker outage or an expired token stalls its scans, and an unreachable database (a PostgreSQL
        outage, a locked SQLite file) is just as external. A restart fixes none of them, so gating pings on
        them would restart the server in a loop. Those states surface through ``/api/health``'s 503; the
        watchdog exists to catch a wedged process, which stops answering here at all.
        """
        return True

    def _start_scheduler(self) -> None:
        """Start the watch loop as a background asyncio task."""
        if self._running:
            return

        self._running = True
        self._watch_loop_crashed = False
        self._scheduler_started_at = time.monotonic()
        self._watch_task = asyncio.create_task(self._run_watch_loop())
        log.info("scheduler.started")

    async def _run_watch_loop(self) -> None:
        """Run the watch loop, creating adapter on demand."""
        from sova.adapters import create_adapter
        from sova.scheduler.watch import WatchLoop

        try:
            # Inside the try: an adapter that cannot be built is a crashed loop too, not an unobserved task error.
            adapter = create_adapter(self._config)
            self._watch_loop = WatchLoop(
                config=self._config,
                adapter=adapter,
                project_dir=self._project_dir or Path.cwd(),
            )
            await self._watch_loop.run()
        except asyncio.CancelledError:
            if self._watch_loop is not None:
                self._watch_loop.stop()
            raise
        except Exception:  # noqa: BLE001 (daemon loop must survive any error rather than kill the server)
            # Before the finally clears _watch_loop, so /api/health never sees a crashed loop as merely absent.
            self._watch_loop_crashed = True
            log.error("scheduler.crash", exc_info=True)
        finally:
            self._running = False
            self._watch_loop = None

    async def _stop_scheduler(self) -> None:
        """Stop the watch loop background task.

        A deliberate stop is not a failure, so it clears the start time and the crash flag: ``_scheduler_dead()``
        then reads the loop as not started rather than missing or crashed.
        """
        if self._watch_task and not self._watch_task.done():
            self._watch_task.cancel()
            await asyncio.gather(self._watch_task, return_exceptions=True)
        self._running = False
        self._scheduler_started_at = None
        self._watch_loop_crashed = False
        log.info("scheduler.stopped")

    async def stop(self) -> None:
        """Public stop method for external callers."""
        await self._stop_scheduler()

    def run(self) -> None:
        """Start the combined server (blocking). Used by ``sova server start``."""
        import uvicorn

        app = self.create_app()
        self._write_pid_file()

        # Populate get_git_sha()'s cache here, in sync context, before the event
        # loop exists: /api/health reads it from an async handler, and the probe
        # is a blocking subprocess.run() with a 2s timeout. Warmed once up front
        # it never runs on the loop; skipped, the first health request (often a
        # liveness probe) would be the one that pays for it.
        get_git_sha()

        # Under a service manager only (it set a log env var): SIGHUP terminates a process by default, and
        # the loop handler only exists between the lifespan's startup and shutdown, so a rotation landing
        # outside it is dropped, not fatal. An interactive server keeps the default, so closing its
        # terminal still stops it.
        managed = is_service_managed()
        if managed:
            service.ignore_sighup()
        try:
            # access_log=False: this process runs indefinitely as a service, and the
            # dashboard's own JS polling plus /api/scheduler/* and /api/health probes
            # would otherwise write an access-log line per poll forever, growing
            # journald/log files unbounded. Application logs (setup_logging's rotating
            # file handler) are unaffected. log_config=None: uvicorn's own messages go through SOVA's readable
            # console, which the lifespan sets up, not through a second format.
            config = uvicorn.Config(
                app, host=self.host, port=self.port, log_level="info", access_log=False, log_config=None
            )
            try:
                _build_ready_notifying_server(config).run()
            except KeyboardInterrupt:
                pass  # uvicorn.run swallows this too: Ctrl+C after a graceful shutdown is a clean exit
        finally:
            if managed:
                service.ignore_sighup()  # closing the loop restored SIGHUP's terminating default
            self._remove_pid_file()

    def _pid_file_path(self) -> Path:
        """Resolve the PID file path."""
        if self._config.server.pid_file:
            return Path(self._config.server.pid_file)
        return _resolve_default_pid_path(pid_scope_dir(self._project_dir, self._multi_project))

    def _write_pid_file(self) -> None:
        """Write the current PID to the PID file."""
        pid_path = self._pid_file_path()
        if pid_path.parent == _DEFAULT_PID_DIR:
            # The resolver is read-only (status/stop must not touch a read-only HOME), so the write creates it.
            pid_path.parent.mkdir(parents=True, exist_ok=True)
        pid_path.write_text(str(os.getpid()), encoding="utf-8")
        log.info("pid.written", path=str(pid_path), pid=os.getpid())

    def _remove_pid_file(self) -> None:
        """Remove the PID file."""
        pid_path = self._pid_file_path()
        try:
            pid_path.unlink(missing_ok=True)
        except OSError:
            log.warning("pid.remove_failed", path=str(pid_path), exc_info=True)


def pid_scope_dir(project_dir: Path | None, multi: bool) -> Path | None:
    """Return the directory that scopes the default PID file: None (global path) in multi-project mode."""
    return None if multi else project_dir


def resolve_multi_mode(project: Path | None, multi: bool | None = None) -> bool:
    """Decide multi-project mode as ``sova server start`` does: explicit flag, else no --project and a registry."""
    if multi is not None:
        return multi
    from sova.config.registry import has_projects

    return project is None and has_projects()


def _resolve_default_pid_path(project_dir: Path | None = None) -> Path:
    """Derive the default PID file path: the project's own when ``project_dir`` is given, else the global one.

    A project with a ``.claude/`` keeps ``<project>/.claude/sova-server.pid``. One without it gets a file in
    the global directory keyed by a hash of its path, so a single-project server never shares the
    multi-project file and never creates a ``.claude/`` in a directory that is not a SOVA project (a start
    from a subdirectory or a scratch directory). The key is the directory itself, not an ancestor:
    ``load_config()`` and the database are keyed on the exact directory too, so ``proj/src`` and ``proj``
    are different projects.

    Pure: it creates nothing, so a read-only lookup (``status``, ``stop``) works when the global
    directory is absent or ``HOME`` is read-only. ``SOVAServer._write_pid_file`` creates the directory.
    """
    if project_dir is not None:
        claude_dir = project_dir / _PROJECT_STATE_DIR
        if claude_dir.is_dir():
            return claude_dir / "sova-server.pid"
        key = hashlib.sha256(str(project_dir.resolve()).encode("utf-8")).hexdigest()[:16]
        return _DEFAULT_PID_DIR / f"sova-server-{key}.pid"
    return _DEFAULT_PID_DIR / "sova-server.pid"


def _resolve_pid_path(config: ProjectConfig | None, project_dir: Path | None) -> Path:
    """Resolve the PID file path from config or project_dir, matching SOVAServer."""
    if config and config.server.pid_file:
        return Path(config.server.pid_file)
    return _resolve_default_pid_path(project_dir)


def _is_port_listening(host: str, port: int, timeout: float = _PORT_PROBE_TIMEOUT_SECONDS) -> bool:
    """Check whether something is accepting connections on host:port.

    Used as a fallback liveness signal when the PID file is missing or stale,
    so an orphaned server (alive, listening, but PID file lost) is not
    silently reported as stopped.
    """
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def read_pid_file(
    config: ProjectConfig | None = None,
    *,
    project_dir: Path | None = None,
) -> int | None:
    """Read the server PID from the PID file.

    Returns the PID if the file exists and the process is alive, else None.
    """
    pid_path = _resolve_pid_path(config, project_dir)

    if not pid_path.exists():
        return None

    try:
        pid = int(pid_path.read_text(encoding="utf-8").strip())
    except (ValueError, OSError):
        return None

    # Reject non-positive PIDs: os.kill(0, ...) targets the caller's own
    # process group and os.kill(-1, ...) targets every process the caller
    # owns, so a corrupt PID file containing 0 or a negative value must
    # never reach a signal call.
    if pid <= 0:
        return None

    # Check if process is alive
    if is_process_alive(pid):
        return pid
    # Process is dead, clean up stale PID file
    try:
        pid_path.unlink(missing_ok=True)
    except OSError:
        pass
    return None


def locate_running_server(
    config: ProjectConfig | None,
    project_dir: Path,
    multi: bool,
    *,
    fallback: bool,
) -> tuple[bool, int | None]:
    """Find the live server's PID in the PID file for ``multi``, then (with ``fallback``) the other mode's.

    Returns ``(mode, pid)`` where ``mode`` is the multi-project flag of the server that was found,
    or ``multi`` itself when no PID file holds a live process. ``fallback`` is for a mode the caller
    inferred rather than named: it covers a server started from another directory or with other
    ``--project`` arguments. A destructive caller (``stop``, ``restart``) that named ``--project`` or
    ``--multi/--no-multi`` passes ``fallback=False``, so it never reaches (and never stops) a server it did
    not address. ``start`` always passes ``fallback=True``, since refusing to start stops nothing.
    """
    for candidate in (multi, not multi) if fallback else (multi,):
        pid = read_pid_file(config, project_dir=pid_scope_dir(project_dir, candidate))
        if pid is not None:
            return candidate, pid
    return multi, None


def _wait_for_pid_death(pid: int, timeout: float, poll_interval: float = _POLL_INTERVAL_SECONDS) -> bool:
    """Poll until the process is confirmed dead or the timeout elapses.

    Note: this cannot distinguish "the original process is still running"
    from "the PID was reaped and reassigned to an unrelated process"
    (a pre-existing race inherent to PID-based liveness checks).
    """
    deadline = time.monotonic() + timeout
    while True:
        if not is_process_alive(pid):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(poll_interval)


class StopResult(str, Enum):
    """Outcome of a stop_server() attempt.

    A plain bool cannot distinguish "nothing to stop" from "tried and
    failed": both collapsed to False, so a process that hung after already
    closing its listening socket (the #996 scenario) was reported as
    "not running" by callers that fell back to a port probe to tell the
    two apart. FAILED means the process may still be alive even though it
    is no longer listening; callers must never treat it as NOT_RUNNING.
    """

    STOPPED = "stopped"
    NOT_RUNNING = "not_running"
    FAILED = "failed"


def stop_server(
    config: ProjectConfig | None = None,
    *,
    project_dir: Path | None = None,
) -> StopResult:
    """Stop the running server process, confirming it actually exits.

    Sends SIGTERM and waits for the process to die. If it is still alive
    after ``_SIGTERM_TIMEOUT_SECONDS``, escalates to SIGKILL and waits again.
    The PID file is removed only once termination is confirmed.

    Returns ``StopResult.STOPPED`` once termination is confirmed,
    ``StopResult.NOT_RUNNING`` when there is no live PID to signal, and
    ``StopResult.FAILED`` when a signal could not be delivered or the
    process survived both SIGTERM and SIGKILL within their timeouts.
    """
    pid = read_pid_file(config, project_dir=project_dir)
    pid_path = _resolve_pid_path(config, project_dir)

    if pid is None:
        host = config.server.host if config else "127.0.0.1"
        port = config.server.port if config else 8111
        if _is_port_listening(host, port):
            log.warning("server.stop_orphaned", host=host, port=port)
        return StopResult.NOT_RUNNING

    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        log.warning("server.stop_failed", pid=pid, exc_info=True)
        return StopResult.FAILED

    log.info("server.sigterm_sent", pid=pid)
    if _wait_for_pid_death(pid, _SIGTERM_TIMEOUT_SECONDS):
        log.info("server.stopped", pid=pid)
        pid_path.unlink(missing_ok=True)
        return StopResult.STOPPED

    log.warning("server.sigterm_timeout", pid=pid, timeout=_SIGTERM_TIMEOUT_SECONDS)
    try:
        os.kill(pid, signal.SIGKILL)
    except OSError:
        log.warning("server.sigkill_failed", pid=pid, exc_info=True)
        return StopResult.FAILED

    if _wait_for_pid_death(pid, _SIGKILL_TIMEOUT_SECONDS):
        log.info("server.stopped", pid=pid, escalated=True)
        pid_path.unlink(missing_ok=True)
        return StopResult.STOPPED

    log.error("server.stop_gave_up", pid=pid)
    return StopResult.FAILED
