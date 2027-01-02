"""Agent status aggregator: single authoritative source for agent status.

Combines TaskRun and StepExecution data to compute real-time agent status
including progress percentage, time-in-step, stuck detection, and estimated
remaining time.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sqlalchemy import Select, func, select
from sqlalchemy.exc import SQLAlchemyError

from sova.core.state import STEP_DONE_STATUSES, TASK_RUN_TERMINAL, TaskStatus
from sova.db.session import get_session
from sova.utils.formatting import format_cost_usd
from sova.utils.logging import get_logger

if TYPE_CHECKING:
    from sova.db.models import StepExecution, TaskRun
    from sova.runs.pool import AgentState

log = get_logger(component="dashboard.agent_status")

DEFAULT_STUCK_THRESHOLD_MS = 300_000  # 5 minutes

_HISTORY_LIMIT = 10
_MIN_HISTORY_RUNS = 2


@dataclass
class AgentStatus:
    """Rich status snapshot for a single agent run.

    A strict superset of an agent dict from ``get_unified_agents()``, with the same values and normalization
    (``current_step`` defaults to ``"agent"``, ``cost_usd`` is the ``format_cost_usd()`` string), so the WebSocket
    broadcast and the REST poll never disagree.
    """

    run_id: int
    status: str
    role: str
    pipeline_variant: str
    current_step: str | None
    step_index: int
    total_steps: int
    step_progress_pct: float
    time_in_step_ms: int
    time_in_step_known: bool
    is_stuck: bool
    estimated_remaining_ms: int | None
    issue: str | None
    pid: int | None
    elapsed_seconds: int
    cost_usd: str
    pr_number: int | None
    completed_steps: list[str] = field(default_factory=list)
    error_message: str | None = None
    output_lines: int = 0
    # Seconds since the run's newest stored output line, None when it has none yet. Lines are stored at most a few
    # seconds after they are written (``OutputWriter``'s timed flush), so a long silence means the agent printed
    # nothing, which a steady ``time_in_step_ms`` alone cannot tell apart from busy work.
    last_output_age_seconds: int | None = None
    cpu_percent: float | None = None
    memory_rss_bytes: int | None = None
    source: str = "dashboard"


def _newest_output_time_stmt(run_ids: list[int]) -> Select[Any]:
    """Select ``(run id, created_at of the run's highest-numbered stored line)`` for each run.

    The correlated ``ORDER BY line_number DESC LIMIT 1`` is one index probe per active run, not a scan of its tens of
    thousands of lines, on every status push. ``OutputWriter`` numbers lines in write order, so the highest is the
    newest.
    """
    from sova.db.models import OutputLine, TaskRun

    newest = (
        select(OutputLine.created_at)
        .where(OutputLine.task_run_id == TaskRun.id)
        .order_by(OutputLine.line_number.desc())
        .limit(1)
        .correlate(TaskRun)
        .scalar_subquery()
    )
    return select(TaskRun.id, newest).where(TaskRun.id.in_(run_ids))


async def get_all_agent_statuses(
    *,
    stuck_threshold_ms: int = DEFAULT_STUCK_THRESHOLD_MS,
    project_dir: Path | None = None,
) -> list[AgentStatus]:
    """Return AgentStatus for all non-terminal TaskRuns.

    Uses at most 3 DB queries (TaskRuns, StepExecutions, newest output line per run) to avoid N+1.
    """
    from sova.db.models import StepExecution, TaskRun
    from sova.runs.progress import get_step_progress

    async with await get_session(project_dir=project_dir) as session:
        # Query 1: all non-terminal TaskRuns
        run_result = await session.execute(select(TaskRun).where(TaskRun.status.notin_(TASK_RUN_TERMINAL)))
        runs = run_result.scalars().all()
        if not runs:
            return []

        run_ids = [r.id for r in runs]

        # Query 2: all StepExecutions for those runs
        step_result = await session.execute(
            select(StepExecution).where(StepExecution.task_run_id.in_(run_ids)).order_by(StepExecution.started_at)
        )
        all_steps = step_result.scalars().all()

        # Group steps by run_id
        steps_by_run: dict[int, list[StepExecution]] = {}
        for s in all_steps:
            steps_by_run.setdefault(s.task_run_id, []).append(s)

        # Query 3: the newest stored output line per run
        output_result = await session.execute(_newest_output_time_stmt(run_ids))
        last_output_by_run = {run_id: last for run_id, last in output_result.all() if last is not None}

    # Cache estimation per pipeline variant
    estimation_cache: dict[str, dict[str, float]] = {}

    now = datetime.now(timezone.utc)
    live_agents = _resolve_live_pool_agents(project_dir)

    statuses: list[AgentStatus] = []
    for run in runs:
        try:
            progress = await get_step_progress(
                run.current_step, role=run.role, pr_number=run.pr_number, project_dir=project_dir
            )
            run_steps = steps_by_run.get(run.id, [])
            completed = [s.step_name for s in run_steps if s.status in STEP_DONE_STATUSES]

            step_progress_pct = _compute_progress_pct(progress["step_index"], progress["total_steps"], len(completed))
            time_in_step_ms, time_in_step_known = _compute_time_in_step(run, run_steps)
            is_stuck = time_in_step_ms > stuck_threshold_ms

            # Estimation: fetch averages once per variant
            variant = progress["pipeline_variant"]
            if variant not in estimation_cache:
                try:
                    estimation_cache[variant] = await _fetch_step_averages(progress["steps"], project_dir)
                except (SQLAlchemyError, OSError):
                    # A database hiccup costs this variant its estimate, never the run's row in the listing.
                    log.warning("agent_status.averages_failed", variant=variant, exc_info=True)
                    estimation_cache[variant] = {}

            estimated_remaining_ms = _compute_estimation(
                estimation_cache[variant],
                progress["steps"],
                completed,
            )

            live_fields = _compute_live_fields(run, live_agents)

            statuses.append(
                AgentStatus(
                    run_id=run.id,
                    status=run.status,
                    role=run.role,
                    pipeline_variant=variant,
                    current_step=run.current_step or "agent",
                    step_index=progress["step_index"],
                    total_steps=progress["total_steps"],
                    step_progress_pct=step_progress_pct,
                    time_in_step_ms=time_in_step_ms,
                    time_in_step_known=time_in_step_known,
                    is_stuck=is_stuck,
                    estimated_remaining_ms=estimated_remaining_ms,
                    issue=run.issue_number,
                    pid=run.pid,
                    elapsed_seconds=_compute_elapsed_seconds(run, now),
                    cost_usd=format_cost_usd(run.total_cost_usd),
                    pr_number=run.pr_number,
                    completed_steps=completed,
                    error_message=run.error_message,
                    output_lines=live_fields["output_lines"],
                    last_output_age_seconds=_seconds_since(last_output_by_run.get(run.id), now),
                    cpu_percent=live_fields["cpu_percent"],
                    memory_rss_bytes=live_fields["memory_rss_bytes"],
                    source=live_fields["source"],
                )
            )
        except Exception:  # noqa: BLE001 (one malformed run must not break the status listing)
            log.warning(f"Failed to compute status for run {run.id}", exc_info=True)
            continue

    return statuses


# Private helpers ---------------------------------------------------------


def _resolve_live_pool_agents(project_dir: Path | None) -> dict[int, "AgentState"]:
    """Map run_id -> in-memory AgentState for the pool matching *project_dir*; {} when no pool matches.

    Matched by resolved directory, never the request's slug: this runs in the WebSocket producer's background task,
    where the contextvar is not reliably scoped.
    """
    from sova.runs.pool import get_default_project_dir, list_all_pools

    target = (project_dir or get_default_project_dir() or Path.cwd()).resolve()
    for pa in list_all_pools().values():
        if pa.project_dir.resolve() == target:
            return pa.agents
    return {}


def _compute_live_fields(run: TaskRun, live_agents: dict[int, "AgentState"]) -> dict:
    """Resource and source fields, mirroring get_unified_agents()'s two sources.

    A run in the dashboard's pool reports its latest resource sample; one with a live PID the pool does not know is a
    CLI agent; anything else defaults to "dashboard", without a sample.
    """
    from sova.utils.process import is_process_alive

    state = live_agents.get(run.id)
    if state is not None:
        cpu_percent = None
        memory_rss_bytes = None
        collector = state.resource_collector
        if collector is not None and collector.samples:
            latest = collector.samples[-1]
            cpu_percent = latest.cpu_percent
            memory_rss_bytes = latest.memory_rss_bytes
        return {
            "cpu_percent": cpu_percent,
            "memory_rss_bytes": memory_rss_bytes,
            "output_lines": len(state.output_lines),
            "source": "dashboard",
        }
    if run.pid is not None and is_process_alive(run.pid):
        return {"cpu_percent": None, "memory_rss_bytes": None, "output_lines": 0, "source": "external"}
    return {"cpu_percent": None, "memory_rss_bytes": None, "output_lines": 0, "source": "dashboard"}


def _as_utc(dt: datetime) -> datetime:
    """Attach UTC tzinfo to a naive datetime (SQLite returns naive even with timezone=True)."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def _compute_elapsed_seconds(task_run: TaskRun, now: datetime) -> int:
    """Seconds since the run started; 0 if it has no recorded start time."""
    seconds = _seconds_since(task_run.started_at, now)
    return seconds if seconds is not None else 0


def _seconds_since(moment: datetime | None, now: datetime) -> int | None:
    """Whole seconds from *moment* to *now*, never negative; None when there is no moment."""
    if moment is None:
        return None
    return max(0, round((now - _as_utc(moment)).total_seconds()))


def _compute_progress_pct(step_index: int, total_steps: int, completed_count: int) -> float:
    """Compute progress percentage from completed step count."""
    if step_index == 0 and completed_count == 0:
        return 0.0
    if total_steps == 0:
        return 0.0
    return completed_count / total_steps * 100


def _compute_time_in_step(task_run: TaskRun, steps: list[StepExecution]) -> tuple[int, bool]:
    """Milliseconds the run has been in its current step, and whether that is a genuine in-step measurement.

    True only when it comes from an in-progress StepExecution. A command run never has one, and any run has a window
    before its first: the TaskRun.started_at fallback is then just the run's elapsed time, which a caller must not
    present as time in the step.
    """
    now = datetime.now(timezone.utc)

    # Find the latest in-progress step (not done)
    in_progress = [s for s in steps if s.status not in STEP_DONE_STATUSES]
    if in_progress:
        latest = in_progress[-1]
        if latest.started_at:
            delta = now - _as_utc(latest.started_at)
            return max(0, int(delta.total_seconds() * 1000)), True

    # Fall back to TaskRun.started_at for is_stuck's purposes, but flag it as not authoritative.
    if task_run.started_at:
        delta = now - _as_utc(task_run.started_at)
        return max(0, int(delta.total_seconds() * 1000)), False

    return 0, False


async def _fetch_step_averages(
    pipeline_steps: list[str],
    project_dir: Path | None = None,
) -> dict[str, float]:
    """Fetch average duration per step name from historical completed runs.

    Opens its own short-lived session (this module owns its sessions; none is injected).
    Returns empty dict if fewer than _MIN_HISTORY_RUNS exist.
    """
    from sova.db.models import StepExecution, TaskRun

    if not pipeline_steps:
        return {}

    # Find completed runs that have steps matching this pipeline.
    # HAVING filter excludes runs from shorter pipelines that share step names.
    min_steps = max(1, int(len(pipeline_steps) * 0.5))
    subq = (
        select(StepExecution.task_run_id)
        .join(TaskRun, TaskRun.id == StepExecution.task_run_id)
        .where(
            TaskRun.status == TaskStatus.DONE,
            StepExecution.step_name.in_(pipeline_steps),
            StepExecution.status.in_(STEP_DONE_STATUSES),
        )
        .group_by(StepExecution.task_run_id)
        .having(func.count(StepExecution.step_name.distinct()) >= min_steps)
        .order_by(TaskRun.started_at.desc())
        .limit(_HISTORY_LIMIT)
        .subquery()
    )

    async with await get_session(project_dir=project_dir) as session:
        # Count distinct runs in the subquery
        count_result = await session.execute(select(func.count(subq.c.task_run_id.distinct())))
        run_count = count_result.scalar() or 0
        if run_count < _MIN_HISTORY_RUNS:
            return {}

        # Average duration per step name across those runs
        avg_result = await session.execute(
            select(
                StepExecution.step_name,
                func.avg(StepExecution.duration_ms),
            )
            .where(
                StepExecution.task_run_id.in_(select(subq.c.task_run_id)),
                StepExecution.status.in_(STEP_DONE_STATUSES),
                StepExecution.step_name.in_(pipeline_steps),
                StepExecution.duration_ms > 0,
            )
            .group_by(StepExecution.step_name)
        )
        rows = avg_result.all()
        if not rows:
            return {}

    return {row[0]: float(row[1]) for row in rows}


def _compute_estimation(
    averages: dict[str, float],
    pipeline_steps: list[str],
    completed_steps: list[str],
) -> int | None:
    """Sum average durations for remaining steps. None if no history."""
    if not averages:
        return None

    # Steps that are not yet completed
    completed_set = set(completed_steps)
    remaining = [s for s in pipeline_steps if s not in completed_set]
    if not remaining:
        return 0

    # If any remaining step has no historical data, we can't estimate reliably
    if any(s not in averages for s in remaining):
        return None

    total = sum(averages[s] for s in remaining)
    return int(total)


def format_status_update(statuses: list[AgentStatus]) -> dict:
    """Format a list of AgentStatus into a WebSocket message payload."""
    from dataclasses import asdict

    return {
        "type": "status_update",
        "runs": [asdict(s) for s in statuses],
    }
