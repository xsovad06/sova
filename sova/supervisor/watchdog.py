"""Agent watchdog: detects stuck, zombie, and bypassed agent processes.

Runs as a background asyncio task inside the dashboard lifespan.
Periodically scans active TaskRun records, detects five anomaly types
(pipeline not adopted, no output, step timeout, zombie process, memory
pressure), and takes corrective action (warn via feed event, kill via stop_agent).

A killed run is closed by _wait_and_finalize() (sova/runs/finalize.py); the
watchdog never restarts one.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import StrEnum
from pathlib import Path
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import defer

from sova.config.models import MemoryGuardConfig, WatchdogConfig
from sova.core.full_check import parse_wait_line
from sova.core.output import FULL_CHECK_LINE_PREFIX
from sova.core.state import TASK_RUN_TERMINAL
from sova.core.step_limit import StepLimit
from sova.db.models import OutputLine, TaskRun
from sova.db.session import get_session
from sova.roles.dispatcher import runs_pipeline
from sova.utils import daemon_health
from sova.utils.logging import bind_log_scope, get_logger, project_scope
from sova.utils.memory import MemoryLevel, MemoryReason, memory_verdict, read_memory
from sova.utils.process import is_process_alive
from sova.work.feed import FeedEventSeverity, emit_safe

log = get_logger(component="supervisor.watchdog")


# A run reports an open wait about once a minute. With no report for this long the wait ended without its closing
# line (the run was killed and resumed), so it counts only up to its last report.
_WAIT_REPORT_GRACE = timedelta(minutes=3)

# Minutes past a step's own limit before the watchdog kills it: the engine should have ended the step by then. They
# cover what comes after the limit (committing partial work) and the regenerating of files (sova.core.render), which
# the step's own clock leaves out and no output line reports.
_STEP_LIMIT_GRACE_MINUTES = 10

# An attempt at a step: the run, the step, and the attempt's id when the engine stored a limit for it.
type StepKey = tuple[int, str, int | None]

# When a wait for the machine-wide check turn began and ended.
type WaitSpan = tuple[datetime, datetime]


def _wait_spans(lines: list[tuple[str, datetime]], now: datetime) -> list[WaitSpan]:
    """The waits one run's output *lines* (oldest first) report; one still open ends *now*."""
    spans: list[WaitSpan] = []
    pending: tuple[int, datetime, bool] | None = None  # the open wait's last report: seconds, when, by_agent

    def add(seconds: int, reported_at: datetime, end: datetime) -> None:
        spans.append((reported_at - timedelta(seconds=seconds), end))

    for text, created_at in lines:
        report = parse_wait_line(text)
        if report is None:
            continue
        seconds, is_open, by_agent = report
        if pending is not None and (
            by_agent != pending[2] or seconds < pending[0] or (is_open and seconds == pending[0])
        ):
            add(pending[0], pending[1], pending[1])  # this is another wait: the one before it never reported its end
        pending = (seconds, created_at, by_agent) if is_open else None
        if not is_open:
            add(seconds, created_at, created_at)
    if pending is not None:
        add(pending[0], pending[1], now if now - pending[1] <= _WAIT_REPORT_GRACE else pending[1])
    return spans


def _as_utc(dt: datetime) -> datetime:
    """Return dt with UTC tzinfo, adding it when SQLite returns naive datetimes."""
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


class AnomalySignal(StrEnum):
    PIPELINE_NOT_ADOPTED = "pipeline_not_adopted"
    NO_OUTPUT_WARN = "no_output_warn"
    NO_OUTPUT_KILL = "no_output_kill"
    STEP_TIMEOUT_WARN = "step_timeout_warn"
    STEP_TIMEOUT_KILL = "step_timeout_kill"
    ZOMBIE_PROCESS = "zombie_process"
    MEMORY_PRESSURE = "memory_pressure"


class WatchdogAction(StrEnum):
    WARN = "warn"
    KILL = "kill"


@dataclass(frozen=True, slots=True)
class WatchdogFinding:
    run_id: int
    issue_number: str | None
    signal: AnomalySignal
    action: WatchdogAction
    detail: str
    metadata: dict[str, Any]


class AgentWatchdog:
    """Background watchdog that detects stuck and zombie agent processes."""

    def __init__(
        self,
        config: WatchdogConfig,
        project_dir: Path,
        *,
        memory_guard: MemoryGuardConfig | None = None,
        slug: str | None = None,
    ) -> None:
        self._config = config
        self._project_dir = project_dir
        # The hub's agent pool for this project. A background task has no request context, so without it
        # stop_agent() would look in the default pool and never find a hub project's run. None on a single-project
        # server, whose agents live in that default pool.
        self._slug = slug
        self._memory_guard = memory_guard if memory_guard is not None else MemoryGuardConfig()
        self._cooldowns: dict[tuple[int, str], float] = {}
        # Monotonic time when an attempt was first seen. Not the start the engine recorded: like the engine's own
        # timeout, this clock stands still while the machine sleeps.
        self._step_started_at: dict[StepKey, float] = {}
        self._step_warned: set[StepKey] = set()
        # (run_id, step_name) already logged as running past step_kill_minutes
        self._step_limit_told: set[tuple[int, str]] = set()
        self._task: asyncio.Task | None = None
        self._wake_event = asyncio.Event()

    def reload_config(self, config: WatchdogConfig, memory_guard: MemoryGuardConfig | None = None) -> None:
        """Hot-reload config (called by settings router after a save)."""
        self._config = config
        if memory_guard is not None:
            self._memory_guard = memory_guard
        self._wake_event.set()

    async def _interruptible_sleep(self, delay: float) -> None:
        """Sleep for *delay* seconds, but wake early if config is reloaded."""
        try:
            await asyncio.wait_for(self._wake_event.wait(), timeout=delay)
        except (TimeoutError, asyncio.TimeoutError):
            pass
        finally:
            self._wake_event.clear()

    def start(self) -> asyncio.Task:
        """Start the watchdog background loop. Returns the task for cancellation."""
        self._task = asyncio.create_task(self._run_loop())
        log.info("watchdog.started", interval=self._config.check_interval_seconds)
        return self._task

    async def stop(self) -> None:
        """Cancel the watchdog background task."""
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
            log.info("watchdog.stopped")

    async def _run_loop(self) -> None:
        """Main loop: scan immediately (to catch runs stuck before the watchdog started), then sleep between scans."""
        bind_log_scope(**project_scope(self._project_dir))
        daemon_health.loop_started(
            self._project_dir, daemon_health.WATCHDOG, interval_s=self._config.check_interval_seconds
        )
        while True:
            scanned = False
            try:
                await self._scan_once()
                scanned = True
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 (watchdog loop must survive any single-scan error)
                log.warning("watchdog.scan_error", exc_info=True)
            daemon_health.record_cycle(
                self._project_dir,
                daemon_health.WATCHDOG,
                ok=scanned,
                interval_s=self._config.check_interval_seconds,
            )
            await self._interruptible_sleep(self._config.check_interval_seconds)

    async def _scan_once(self) -> list[WatchdogFinding]:
        """Single scan pass: query active runs, detect anomalies, execute actions."""
        findings: list[WatchdogFinding] = []

        async with await get_session(project_dir=self._project_dir) as session:
            active_runs = await self._get_active_runs(session)
            if not active_runs:
                self._prune_cooldowns(set())
                return findings

            run_ids = [r.id for r in active_runs]
            last_output_times = await self._get_last_output_times(session, run_ids)
            now = datetime.now(timezone.utc)
            waits = await self._get_waits(session, run_ids, now)

        active_run_ids = set(run_ids)

        for run in active_runs:
            run_findings = self._detect_anomalies(run, now, last_output_times, waits)
            for finding in run_findings:
                if self._is_on_cooldown(finding):
                    continue
                self._record_cooldown(finding)
                findings.append(finding)

        mem_finding = self._check_memory_pressure(active_runs)
        if mem_finding is not None and not self._is_on_cooldown(mem_finding):
            self._record_cooldown(mem_finding)
            findings.append(mem_finding)

        self._prune_cooldowns(active_run_ids)

        if findings:
            await asyncio.gather(*(self._execute_finding(f) for f in findings))
        if findings:
            log.info("watchdog.scan_complete", findings_count=len(findings))

        return findings

    async def _get_active_runs(self, session: AsyncSession) -> list[TaskRun]:
        """Query all non-terminal TaskRun records with a PID."""
        stmt = (
            select(TaskRun)
            .options(defer(TaskRun.handoff_json), defer(TaskRun.error_message))
            .where(
                TaskRun.status.notin_(TASK_RUN_TERMINAL),
                TaskRun.pid.isnot(None),
            )
        )
        result = await session.execute(stmt)
        return list(result.scalars().all())

    async def _get_last_output_times(self, session: AsyncSession, run_ids: list[int]) -> dict[int, datetime]:
        """Get the most recent output timestamp for each run."""
        if not run_ids:
            return {}

        stmt = (
            select(OutputLine.task_run_id, func.max(OutputLine.created_at))
            .where(OutputLine.task_run_id.in_(run_ids))
            .group_by(OutputLine.task_run_id)
        )
        result = await session.execute(stmt)
        return {row[0]: row[1] for row in result.all()}

    async def _get_waits(self, session: AsyncSession, run_ids: list[int], now: datetime) -> dict[int, list[WaitSpan]]:
        """When each run waited for the machine-wide check turn, read from the lines its full checks wrote."""
        stmt = (
            select(OutputLine.task_run_id, OutputLine.text, OutputLine.created_at)
            .where(
                OutputLine.task_run_id.in_(run_ids),
                OutputLine.text.startswith(FULL_CHECK_LINE_PREFIX, autoescape=True),
                OutputLine.created_at.isnot(None),  # legacy rows: their wait cannot be reconstructed
            )
            .order_by(OutputLine.task_run_id, OutputLine.line_number)
        )
        lines: dict[int, list[tuple[str, datetime]]] = {}
        for run_id, text, created_at in (await session.execute(stmt)).all():
            lines.setdefault(run_id, []).append((text, _as_utc(created_at)))
        return {run_id: _wait_spans(run_lines, now) for run_id, run_lines in lines.items()}

    def _detect_anomalies(
        self,
        run: TaskRun,
        now: datetime,
        last_output_times: dict[int, datetime],
        waits: dict[int, list[WaitSpan]] | None = None,
    ) -> list[WatchdogFinding]:
        """Check a single run for all anomaly types.

        *waits* holds when each run waited for its full check's turn: that time is another run's, not this step
        being stuck, so it is left out of the time on the step (issue #1749).
        """
        findings: list[WatchdogFinding] = []

        # 1. Pipeline not adopted: current_step is still "agent" sentinel
        if run.current_step == "agent":
            adopt_finding = self._check_pipeline_not_adopted(run, now)
            if adopt_finding:
                findings.append(adopt_finding)
                return findings  # skip other checks if pipeline was never adopted

        # 2. Zombie process: PID is dead but run is not terminal. Kill to trigger
        #    DB cleanup via stop_agent (the process is already dead, nothing to warn).
        if run.pid is not None and not is_process_alive(run.pid):
            findings.append(
                WatchdogFinding(
                    run_id=run.id,
                    issue_number=run.issue_number,
                    signal=AnomalySignal.ZOMBIE_PROCESS,
                    action=WatchdogAction.KILL,
                    detail=f"Run {run.id} has dead PID {run.pid} but status '{run.status}'",
                    metadata={"pid": run.pid, "status": run.status},
                )
            )
            return findings

        # 3. No output: check time since last output (or started_at as baseline)
        last_output = last_output_times.get(run.id)
        raw_baseline = last_output or run.started_at
        if raw_baseline:
            baseline = _as_utc(raw_baseline)
            minutes_silent = (now - baseline).total_seconds() / 60.0
            no_output_finding = self._check_no_output(run, minutes_silent)
            if no_output_finding:
                findings.append(no_output_finding)

        # 4. Step timeout: too long on one attempt at a step
        step_finding = self._check_step_timeout(run, now, (waits or {}).get(run.id, []))
        if step_finding:
            findings.append(step_finding)

        return findings

    def _check_pipeline_not_adopted(self, run: TaskRun, now: datetime) -> WatchdogFinding | None:
        """Kill if a pipeline role never adopted its pipeline within timeout.

        Any other run (a review, a plan, a triage, a `command:*` run) holds the "agent" sentinel while it
        works, so it is left to the zombie and no-output checks. A run with no role counts as a developer.
        """
        if not runs_pipeline(run.role or "developer"):
            return None
        if run.started_at is None:
            return None
        minutes_elapsed = (now - _as_utc(run.started_at)).total_seconds() / 60.0
        if minutes_elapsed < self._config.pipeline_adopt_timeout_minutes:
            return None

        return WatchdogFinding(
            run_id=run.id,
            issue_number=run.issue_number,
            signal=AnomalySignal.PIPELINE_NOT_ADOPTED,
            action=WatchdogAction.KILL,
            detail=(
                f"Run {run.id} has not adopted the pipeline after "
                f"{minutes_elapsed:.0f}m (threshold: {self._config.pipeline_adopt_timeout_minutes}m)"
            ),
            metadata={"minutes_elapsed": round(minutes_elapsed, 1)},
        )

    def _check_no_output(self, run: TaskRun, minutes_silent: float) -> WatchdogFinding | None:
        """Warn at threshold, kill at higher threshold."""
        if minutes_silent >= self._config.no_output_kill_minutes:
            return WatchdogFinding(
                run_id=run.id,
                issue_number=run.issue_number,
                signal=AnomalySignal.NO_OUTPUT_KILL,
                action=WatchdogAction.KILL,
                detail=(
                    f"Run {run.id} has produced no output for "
                    f"{minutes_silent:.0f}m (kill threshold: {self._config.no_output_kill_minutes}m)"
                ),
                metadata={"minutes_silent": round(minutes_silent, 1)},
            )
        if minutes_silent >= self._config.no_output_warn_minutes:
            return WatchdogFinding(
                run_id=run.id,
                issue_number=run.issue_number,
                signal=AnomalySignal.NO_OUTPUT_WARN,
                action=WatchdogAction.WARN,
                detail=(
                    f"Run {run.id} has produced no output for "
                    f"{minutes_silent:.0f}m (warn threshold: {self._config.no_output_warn_minutes}m)"
                ),
                metadata={"minutes_silent": round(minutes_silent, 1)},
            )
        return None

    def _check_step_timeout(self, run: TaskRun, now: datetime, waits: list[WaitSpan]) -> WatchdogFinding | None:
        """Warn, then kill, when one attempt at a step takes longer than the settings and its own limit allow.

        Counts from when the attempt was first seen, so neither a long healthy run of many steps nor a retry is
        flagged. The part of *waits* that falls after that does not count.
        """
        if not run.current_step or run.current_step == "agent":
            return None
        limit = StepLimit.from_assessment(run.assessment_json, run.current_step)
        step_key = (run.id, run.current_step, limit.attempt if limit else None)
        clock = time.monotonic()
        seconds_on_step = clock - self._step_started_at.setdefault(step_key, clock)
        first_seen = now - timedelta(seconds=seconds_on_step)
        seconds_waited = sum(max(0.0, (end - max(start, first_seen)).total_seconds()) for start, end in waits)
        minutes_on_step = (seconds_on_step - seconds_waited) / 60.0
        warn_after, kill_after = self._step_thresholds(limit)
        if limit and minutes_on_step >= self._config.step_kill_minutes:
            self._tell_step_limit(run, limit, kill_after)
        # Two scans can be further apart than the two thresholds. An attempt with a stored limit is killed only once
        # warned about, whichever threshold is the later; one with no stored limit may be killed unwarned.
        if minutes_on_step >= kill_after and (limit is None or step_key in self._step_warned):
            return WatchdogFinding(
                run_id=run.id,
                issue_number=run.issue_number,
                signal=AnomalySignal.STEP_TIMEOUT_KILL,
                action=WatchdogAction.KILL,
                detail=(
                    f"Run {run.id} has been on step '{run.current_step}' for "
                    f"{minutes_on_step:.0f}m (kill threshold: {kill_after:.0f}m)"
                ),
                metadata={
                    "current_step": run.current_step,
                    "minutes_on_step": round(minutes_on_step, 1),
                },
            )
        if minutes_on_step >= warn_after:
            self._step_warned.add(step_key)
            return WatchdogFinding(
                run_id=run.id,
                issue_number=run.issue_number,
                signal=AnomalySignal.STEP_TIMEOUT_WARN,
                action=WatchdogAction.WARN,
                detail=(
                    f"Run {run.id} has been on step '{run.current_step}' for "
                    f"{minutes_on_step:.0f}m (warn threshold: {warn_after:.0f}m)"
                ),
                metadata={
                    "current_step": run.current_step,
                    "minutes_on_step": round(minutes_on_step, 1),
                },
            )
        return None

    def _step_thresholds(self, limit: StepLimit | None) -> tuple[float, float]:
        """Minutes on a step before the warning and before the kill: the settings, or the step's own limit if later."""
        warn, kill = self._config.step_warn_minutes, self._config.step_kill_minutes
        if limit is None:
            return warn, kill
        own = limit.seconds / 60.0
        return max(warn, own), max(kill, own + _STEP_LIMIT_GRACE_MINUTES)

    def _tell_step_limit(self, run: TaskRun, limit: StepLimit, kill_after: float) -> None:
        """Log, once per run and step, that the step's own limit keeps it running past ``step_kill_minutes``."""
        if kill_after <= self._config.step_kill_minutes or (run.id, limit.step) in self._step_limit_told:
            return
        self._step_limit_told.add((run.id, limit.step))
        log.info(
            "watchdog.step_limit_applies",
            run_id=run.id,
            step=limit.step,
            step_kill_minutes=self._config.step_kill_minutes,
            limit_minutes=round(limit.seconds / 60.0),
            kill_after_minutes=round(kill_after),
        )

    def _check_memory_pressure(self, active_runs: list[TaskRun]) -> WatchdogFinding | None:
        """Check the shared memory verdict against ``[memory_guard]`` while agents run.

        Runtime counterpart to the pre-spawn memory_pressure gate (see
        ``sova.supervisor.gates.memory_pressure``): that gate only ever
        evaluates a new spawn, so pressure that builds up while several
        agents are already running goes unnoticed until something else acts
        on it. Fails open (returns None) when available memory cannot be read
        and the operating system reports no critical pressure.
        """
        guard = self._memory_guard
        if not guard.enabled:
            return None
        reading = read_memory()
        if reading.available_bytes is None:
            log.debug("watchdog.memory_check_failed")
        verdict = memory_verdict(
            reading,
            enabled=guard.enabled,
            warn_threshold_gb=guard.warn_threshold_gb,
            block_threshold_gb=guard.block_threshold_gb,
        )
        if verdict.level is not MemoryLevel.CRITICAL:
            return None

        detail = verdict.message
        metadata: dict[str, Any] = {
            "available_gb": reading.available_gb,
            "reason": verdict.reason.value,
            "runtime_action": guard.runtime_action,
        }

        # Only low available memory may stop a run: the operating system's own critical level is reported, never acted
        # on. The sentinel's cooldown is separate from a run's, so that report never holds back a later stop.
        low_available = verdict.reason is not MemoryReason.SYSTEM_PRESSURE
        if guard.runtime_action != "stop_newest" or not low_available or not active_runs:
            # No specific run to blame: use the sentinel run_id 0 (never a
            # real TaskRun.id) so cooldown tracking works without a target.
            return WatchdogFinding(
                run_id=0,
                issue_number=None,
                signal=AnomalySignal.MEMORY_PRESSURE,
                action=WatchdogAction.WARN,
                detail=detail,
                metadata=metadata,
            )

        _epoch = datetime.min.replace(tzinfo=timezone.utc)
        newest = max(active_runs, key=lambda r: _as_utc(r.started_at) if r.started_at else _epoch)
        return WatchdogFinding(
            run_id=newest.id,
            issue_number=newest.issue_number,
            signal=AnomalySignal.MEMORY_PRESSURE,
            action=WatchdogAction.KILL,
            detail=f"{detail}; stopping newest active run {newest.id}",
            metadata=metadata,
        )

    def _is_on_cooldown(self, finding: WatchdogFinding) -> bool:
        """Check if this (run_id, signal) pair is within cooldown window."""
        key = (finding.run_id, finding.signal.value)
        last_alert = self._cooldowns.get(key)
        if last_alert is None:
            return False
        cooldown_seconds = self._config.cooldown_minutes * 60
        return (time.monotonic() - last_alert) < cooldown_seconds

    def _record_cooldown(self, finding: WatchdogFinding) -> None:
        """Record the current time for cooldown tracking."""
        key = (finding.run_id, finding.signal.value)
        self._cooldowns[key] = time.monotonic()

    def _prune_cooldowns(self, active_run_ids: set[int]) -> None:
        """Remove cooldown and step-tracking entries for runs that are no longer active.

        run_id 0 is the memory-pressure sentinel (a system-wide condition
        with no specific run), not a real TaskRun.id, so it is never pruned:
        pruning it every cycle would defeat its cooldown entirely.
        """
        stale_keys = [k for k in self._cooldowns if k[0] not in active_run_ids and k[0] != 0]
        for k in stale_keys:
            del self._cooldowns[k]
        stale_step_keys = [k for k in self._step_started_at if k[0] not in active_run_ids]
        for k in stale_step_keys:
            del self._step_started_at[k]
        self._step_warned = {k for k in self._step_warned if k[0] in active_run_ids}
        self._step_limit_told = {k for k in self._step_limit_told if k[0] in active_run_ids}

    async def _execute_finding(self, finding: WatchdogFinding) -> None:
        """Take action on a finding: emit feed event, optionally kill."""
        severity = FeedEventSeverity.error if finding.action == WatchdogAction.KILL else FeedEventSeverity.warning
        issue_label = f" (#{finding.issue_number})" if finding.issue_number else ""
        emit_safe(
            f"Watchdog: {finding.signal.value}{issue_label}",
            severity=severity,
            detail=finding.detail,
            category="watchdog",
            metadata={
                "run_id": finding.run_id,
                "signal": finding.signal.value,
                "action": finding.action.value,
                **finding.metadata,
            },
            project_dir=self._project_dir,
        )

        if finding.action == WatchdogAction.KILL:
            await self._kill_agent(finding)

    async def _kill_agent(self, finding: WatchdogFinding) -> None:
        """Kill an agent process. Re-query status to guard against races."""
        from sova.runs.lifecycle import stop_agent

        # Re-query to guard against race with _wait_and_finalize
        async with await get_session(project_dir=self._project_dir) as session:
            stmt = select(TaskRun.status).where(TaskRun.id == finding.run_id)
            result = await session.execute(stmt)
            row = result.first()
            if row is None:
                return
            current_status = row[0]

        if current_status in TASK_RUN_TERMINAL:
            log.debug(
                "watchdog.skip_kill_terminal",
                run_id=finding.run_id,
                status=current_status,
            )
            return

        log.warning(
            "watchdog.killing_agent",
            run_id=finding.run_id,
            signal=finding.signal.value,
            detail=finding.detail,
        )
        try:
            await stop_agent(self._slug, run_id=finding.run_id, cause=finding.signal.value, requester="watchdog")
        except Exception:  # noqa: BLE001 (kill is best-effort; the finding is recorded regardless)
            log.warning("watchdog.kill_failed", run_id=finding.run_id, exc_info=True)
