"""Async watch loop: automatic pickup of tracker issues, through the same checked start path as every other start.

Continuously polls the task adapter for actionable issues, orders them by pipeline readiness, holds back the ones
automatic pickup must not take, and starts the next one through ``start_agent()`` as automatic work: the
ownership, duplicate-run, suitability, budget and developer-state checks a dashboard start gets all apply, and the
run is an ordinary agent in the project's pool. A person's own start (dashboard, CLI) never goes through here.
"""

from __future__ import annotations

import asyncio
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from sova.adapters.base import AdapterError, Task, TaskFilters, TaskState
from sova.config.models import ProjectConfig
from sova.core.spec_utils import find_spec_file, read_spec
from sova.runs.lifecycle import start_agent
from sova.runs.pool import ProjectAgents, get_project_agents
from sova.runs.restart_hold import automatic_starts_held, notify_restart_required_once
from sova.utils.logging import get_logger

if TYPE_CHECKING:
    from sova.adapters.base import TaskAdapter

log = get_logger(component="scheduler.watch")

# Pipeline stage priority: further along = higher priority (lower number). IN_PROGRESS is not picked up: another
# path started that work, and the loop must not take it over (``start_agent()``'s duplicate check backs this up).
_STATE_PRIORITY: dict[TaskState, int] = {
    TaskState.RESEARCHED: 0,
    TaskState.TRIAGED: 1,
    TaskState.BACKLOG: 2,
}

_ACTIONABLE_STATES = frozenset(_STATE_PRIORITY)

# How often the loop checks whether the run it started has left the agent pool.
_RUN_POLL_SECONDS = 5.0


class WatchLoop:
    """Async watch loop that polls for tasks and starts the next one through ``start_agent()``.

    Each cycle:
    1. Scans the adapter for actionable tasks within the configured milestone and labels, most ready first
    2. Holds back a task from an untrusted origin, or one whose spec awaits approval (``hold_reason()``)
    3. Waits the veto window (a delay for human override)
    4. Starts the task as automatic work, and waits for that run to end before the next scan; a refused start
       falls through to the next candidate
    """

    def __init__(
        self,
        *,
        config: ProjectConfig,
        adapter: TaskAdapter,
        project_dir: str | Path,
    ) -> None:
        self._config = config
        self._adapter = adapter
        self._project_dir = Path(project_dir).resolve()
        self._running = False
        self._stop_event = asyncio.Event()

        self._start_time = time.monotonic()
        self._scan_count = 0
        self._error_count = 0
        self._last_scan_at: datetime | None = None
        # True while a cycle has a run in flight. The loop waits for its run to end, so _last_scan_at can
        # legitimately sit still for hours; health() exposes this so a consumer can tell "busy" from "wedged"
        # instead of reading a frozen timestamp as a stall.
        self._processing = False
        # (task id, reason) pairs already logged at info, so a held issue is reported once, not every cycle.
        self._held_logged: set[tuple[str, str]] = set()

    @property
    def is_running(self) -> bool:
        return self._running

    def stop(self) -> None:
        """Signal the watch loop to stop after the current cycle (a run it started keeps running)."""
        self._running = False
        self._stop_event.set()

    def _filters(self) -> TaskFilters:
        source = self._config.task_source
        labels = [label.strip() for label in source.labels.split(",") if label.strip()]
        # paginate: the tracker applies its page limit before the holds below, so a first page of held issues
        # would otherwise hide every eligible issue behind it.
        return TaskFilters(
            state="open", milestone=source.milestone.strip(), labels=labels, with_origin=True, paginate=True
        )

    async def scan(self) -> list[Task]:
        """Scan the adapter for actionable tasks, ordered by pipeline priority."""
        try:
            tasks = await self._adapter.list_tasks(self._filters())
        except AdapterError:
            log.warning("scan.list_tasks_failed", exc_info=True)
            return []
        actionable = [t for t in tasks if t.state in _ACTIONABLE_STATES]
        actionable.sort(key=lambda t: _STATE_PRIORITY[t.state])

        self._scan_count += 1
        self._last_scan_at = datetime.now(UTC)

        return actionable

    async def hold_reason(self, task: Task) -> str | None:
        """Why automatic pickup must leave *task* alone, or None when it may be started.

        These holds belong to automatic pickup only: a person may still start any of these issues themselves.
        """
        origin = await self._adapter.check_origin(task, accept_label=self._config.watch.accept_label)
        reason = None
        if not origin.trusted:
            reason = f"untrusted origin: {origin.reason}"
        elif task.state is TaskState.RESEARCHED:
            reason = self._spec_hold(task)
        if reason is not None:
            self._log_held(task, reason)
        return reason

    def _spec_hold(self, task: Task) -> str | None:
        """Why a researched issue's spec holds pickup, or None when it has no spec or an approved one.

        The approval pause must hold under the loop too. A spec file that exists but cannot be read is held as
        well: ``read_spec()`` answers None for it, which must not pass as "no spec".
        """
        if find_spec_file(task.id, self._project_dir) is None:
            return None
        spec = read_spec(task.id, self._project_dir)
        if spec is None:
            return "spec unreadable"
        if spec.get("status") != "approved":
            return "spec awaiting approval"
        return None

    async def _refresh_candidate(self, task: Task) -> Task | None:
        """The current, origin-filled copy of *task* after the veto delay, or None when it is gone or unreadable."""
        try:
            tasks = await self._adapter.list_tasks(self._filters())
        except AdapterError:
            log.warning("watch.refresh_failed", task_id=task.id, exc_info=True)
            return None
        return next((t for t in tasks if t.id == task.id and t.state in _ACTIONABLE_STATES), None)

    def _log_held(self, task: Task, reason: str) -> None:
        key = (task.id, reason)
        if key in self._held_logged:
            log.debug("watch.pickup_held", task_id=task.id, reason=reason)
            return
        self._held_logged.add(key)
        log.info("watch.pickup_held", task_id=task.id, reason=reason)

    async def check_veto(self, task: Task) -> bool:
        """Wait for the veto window, allowing humans to override.

        Returns True if the task should proceed, False if vetoed.
        Currently, the veto window is a simple delay. A future version
        could check for dashboard veto signals.
        """
        veto_seconds = self._config.watch.veto_seconds
        if veto_seconds <= 0:
            return True

        log.info("veto.waiting", task_id=task.id, seconds=veto_seconds)
        try:
            await asyncio.wait_for(self._stop_event.wait(), timeout=veto_seconds)
            # Stop event was set during veto window
            return False
        except asyncio.TimeoutError:
            # Veto window expired without interruption: proceed
            return True

    def _project_pool(self) -> ProjectAgents | None:
        """This project's agent pool, or None when the default pool serves another project.

        ``start_agent()`` resolves its project from the pool, so the loop confirms the pool is its own rather
        than trusting whatever context it happens to run in.
        """
        pa = get_project_agents()
        if Path(pa.project_dir).resolve() != self._project_dir:
            log.error("watch.pool_project_mismatch", project_dir=str(self._project_dir), pool_dir=str(pa.project_dir))
            return None
        return pa

    async def process_task(self, task: Task) -> bool:
        """Start *task* through ``start_agent()`` as automatic work and wait for that run to end.

        Returns True when a run was started, False when nothing was (a refusal, or a failure, both logged).
        """
        pa = self._project_pool()
        if pa is None:
            return False
        try:
            result = await start_agent(task.id, autonomous=True, enforce_suitability=True)
        except Exception:  # noqa: BLE001 (one task failure must not stop the watch loop)
            log.error("task.exception", task_id=task.id, exc_info=True)
            self._error_count += 1
            return False

        run_id = result.get("run_id")
        if "error" in result or run_id is None:
            log.info("watch.start_refused", task_id=task.id, code=result.get("code"), error=result.get("error"))
            return False

        log.info("watch.started_run", task_id=task.id, run_id=run_id, role=result.get("role"))
        await self._wait_for_run(pa, run_id)
        return True

    async def _wait_for_run(self, pa: ProjectAgents, run_id: int) -> None:
        """Return when *run_id* has left the pool, or when the loop is stopped (the run is left to the server)."""
        while run_id in pa.agents:
            try:
                async with asyncio.timeout(_RUN_POLL_SECONDS):
                    await self._stop_event.wait()
                return
            except TimeoutError:
                continue

    async def _run_cycle(self) -> bool:
        """One scan and at most one started run.

        Returns True when a run was started or a person vetoed or withdrew a candidate, False when the cycle found
        nothing, held every candidate, or had every start refused: a held or refused issue stays so until a person
        acts, so the loop sleeps its idle interval instead of retrying it (and its veto wait) at the active one.
        """
        actionable = await self.scan()
        if actionable and self._held_for_restart(actionable[0]):
            return False
        acted = False
        for task in actionable:
            if not self._running:
                break
            if await self.hold_reason(task) is not None:
                continue
            log.info("watch.picked", task_id=task.id, title=task.title)
            if not await self.check_veto(task):
                acted = True
                break
            if self._config.watch.veto_seconds > 0:
                # A maintainer may have removed the acceptance label during the delay: repeat the holds on a
                # fresh read, since start_agent() does not check origin.
                fresh = await self._refresh_candidate(task)
                if fresh is None or await self.hold_reason(fresh) is not None:
                    log.info("watch.dropped_after_veto", task_id=task.id)
                    acted = True
                    continue
            # Checked again after the veto wait: the checkout can move during it.
            if self._held_for_restart(task):
                return acted
            self._processing = True
            try:
                started = await self.process_task(task)
            finally:
                self._processing = False
            if started:
                acted = True
                break
        return acted

    def _held_for_restart(self, task: Task) -> bool:
        """True (after notifying once) while the server runs older code than its checkout: hold the start."""
        if not automatic_starts_held():
            return False
        notify_restart_required_once(self._config, self._project_dir)
        log.info("watch.held_restart_required", task_id=task.id)
        return True

    async def run(self) -> None:
        """Main watch loop. Runs until stop() is called or interrupted."""
        self._running = True
        self._stop_event.clear()

        log.info(
            "watch.started",
            interval_active=self._config.watch.interval_active,
            interval_idle=self._config.watch.interval_idle,
        )

        try:
            while self._running:
                try:
                    if await self._run_cycle():
                        interval = self._config.watch.interval_active
                    else:
                        log.debug("watch.idle")
                        interval = self._config.watch.interval_idle

                except Exception:  # noqa: BLE001 (watch loop must survive any single-cycle error)
                    log.error("watch.cycle_error", exc_info=True)
                    self._error_count += 1
                    interval = self._config.watch.interval_active

                if not self._running:
                    break

                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=interval)
                    break  # stop() was called
                except asyncio.TimeoutError:
                    pass  # Normal timeout, continue loop

        finally:
            self._running = False
            log.info("watch.stopped")

    def health(self) -> dict:
        """Return health metrics for monitoring."""
        uptime = time.monotonic() - self._start_time
        return {
            "uptime_seconds": round(uptime, 1),
            "scans_total": self._scan_count,
            "errors_total": self._error_count,
            "last_scan_at": self._last_scan_at.isoformat() if self._last_scan_at else None,
            "processing": self._processing,
        }
