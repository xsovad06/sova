"""Work service: unified view of active tasks and run history.

Merges task_service + run_service into a single coherent service
for the Work page (Active / History / Failed tabs).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, NotRequired, TypedDict

from sqlalchemy import ColumnElement, and_, exists, false, func, or_, select
from sqlalchemy import inspect as sa_inspect
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from sova.core.state import OUTCOME_UNVERIFIED_KEY, TASK_RUN_TERMINAL
from sova.dashboard.services.run_outcome import run_outcome
from sova.db.limits import LIST_LIMIT_DEFAULT, LIST_LIMIT_MAX
from sova.db.models import StepExecution, TaskRun
from sova.runs.progress import (
    _ADDRESS_REVIEW_ONLY,
    _RESEARCHER_ONLY,
    ADDRESS_REVIEW_PIPELINE,
    DEVELOPER_PIPELINE,
    RESEARCHER_PIPELINE,
    _resolve_pipelines,
    get_step_progress,
    on_address_review,
    ran_address_review,
)
from sova.utils.formatting import as_utc, decimal_to_json, format_cost_usd, iso_utc
from sova.utils.logging import get_logger
from sova.work.display import ROLE_ACTIONS, VARIANT_ACTIONS
from sova.work.state import AUTO_ACTION_KEY, COMMAND_PREFIX, run_action

log = get_logger(component="dashboard.work_service")

_TERMINAL = TASK_RUN_TERMINAL


class RunListEntry(TypedDict):
    """One run as ``_run_to_dict()`` serializes it.

    ``confidence_score`` and ``confidence_details`` are present only when the run's assessment carries a score,
    and ``peak_cpu_percent`` and ``peak_memory_rss_bytes`` only when its resource summary was loaded and exists.
    ``outcome_unverified`` is true only on a run whose outcome could not be verified, whose ``error_message`` is
    then that validation reason rather than a restart's, and false on every other run.
    """

    id: int
    issue_number: str | None
    role: str
    status: str
    current_step: str | None
    pipeline_variant: str
    branch_name: str | None
    pr_number: int | None
    total_cost_usd: str
    error_message: str | None
    project_slug: str | None
    resumed_from_id: int | None
    started_at: str | None
    ended_at: str | None
    confidence_score: NotRequired[Any]
    confidence_details: NotRequired[Any]
    peak_cpu_percent: NotRequired[float | None]
    peak_memory_rss_bytes: NotRequired[int | None]
    outcome_unverified: bool


class WorkHistoryItem(TypedDict):
    """One finished run in the run history (``_build_history_item()``)."""

    id: int
    issue_number: str | None
    role: str
    action: str
    action_label: str
    action_color: str
    status: str
    current_step: str | None
    pipeline_variant: str
    branch_name: str | None
    pr_number: int | None
    total_cost_usd: str
    duration_ms: int | None
    duration_formatted: str | None
    error_message: str | None
    outcome: str
    started_at: str | None
    ended_at: str | None


class WorkHistoryResponse(TypedDict):
    """``GET /work/history`` without ``group``: one page of finished runs and the filtered totals."""

    tasks: list[WorkHistoryItem]
    total: int
    total_cost_usd: str
    failed_total: int


def _init_step_positions(pipelines: dict[str, list[str]]) -> dict[tuple[str, str], tuple[str, int]]:
    """Map (step_name, variant) tuples to (pipeline_name, position).

    Steps shared across pipelines (e.g., 'commit' in developer and
    address_review) get separate entries keyed by variant so they
    appear as distinct kanban columns.
    """
    positions: dict[tuple[str, str], tuple[str, int]] = {}
    offset = 0
    for pipeline_name in ("developer", "address_review", "researcher"):
        steps = pipelines.get(pipeline_name, [])
        for i, step in enumerate(steps):
            positions[(step, pipeline_name)] = (pipeline_name, offset + i)
        offset += len(steps)
    positions[("pending", "pending")] = ("pending", -1)
    return positions


# Built-in step ordering across all pipelines, used as a fallback when no
# project config is available. Kanban columns resolve project-specific
# positions via _resolve_step_positions() to honour [pipelines] overrides.
_STEP_POSITIONS: dict[tuple[str, str], tuple[str, int]] = _init_step_positions(
    {
        "developer": DEVELOPER_PIPELINE,
        "address_review": ADDRESS_REVIEW_PIPELINE,
        "researcher": RESEARCHER_PIPELINE,
    }
)


async def _resolve_step_positions(project_dir: Path | None) -> dict[tuple[str, str], tuple[str, int]]:
    """Resolve kanban step positions honouring a project's [pipelines] config.

    Falls back to the built-in positions when no project is known.
    """
    if project_dir is None:
        return _STEP_POSITIONS
    pipelines = await _resolve_pipelines(project_dir)
    return _init_step_positions(pipelines)


async def _build_run_summary(
    r: TaskRun, now: datetime, project_dir: Path | None = None, step_names: set[str] | None = None
) -> dict[str, Any]:
    """Build a summary dict for an active (non-terminal) TaskRun; *step_names* are the steps it has run so far."""
    started = r.started_at or now
    if started.tzinfo is None:
        started = started.replace(tzinfo=timezone.utc)
    elapsed = now - started
    progress = await get_step_progress(
        r.current_step, role=r.role, pr_number=r.pr_number, project_dir=project_dir, executed_steps=step_names or ()
    )
    return {
        "id": r.id,
        "issue_number": r.issue_number,
        "role": r.role,
        "status": r.status,
        "current_step": r.current_step,
        "pipeline_variant": progress.get("pipeline_variant", "developer"),
        "step_index": progress.get("step_index", 0),
        "total_steps": progress.get("total_steps", 0),
        "started_at": iso_utc(started),
        "elapsed_seconds": int(elapsed.total_seconds()),
        "elapsed_formatted": _format_duration(elapsed),
        "total_cost_usd": decimal_to_json(r.total_cost_usd),
        "run_label": r.run_label or "",
    }


async def get_active_work(
    session: AsyncSession, project_dir: Path | None = None, *, limit: int | None = LIST_LIMIT_DEFAULT
) -> list[dict]:
    """Get non-terminal task runs with step progress info, newest first.

    Capped like every list read: ``limit`` defaults to ``LIST_LIMIT_DEFAULT`` and is capped at ``LIST_LIMIT_MAX``.
    A reader that must see every active run (the board and the grouped view) opts out with ``limit=None``.
    """
    stmt = select(TaskRun).where(TaskRun.status.notin_(_TERMINAL)).order_by(TaskRun.started_at.desc())
    if limit is not None:
        stmt = stmt.limit(min(limit, LIST_LIMIT_MAX))
    result = await session.execute(stmt)
    runs = result.scalars().all()

    now = datetime.now(timezone.utc)
    steps_by_run = await _batch_step_names(session, [r.id for r in runs])
    items = []
    for r in runs:
        d = await _build_run_summary(r, now, project_dir, steps_by_run.get(r.id))
        d["branch_name"] = r.branch_name
        d["pr_number"] = r.pr_number
        items.append(d)
    return items


async def get_run_variants(
    session: AsyncSession, run_ids: list[int], project_dir: Path | None = None
) -> dict[int, str]:
    """Return each listed run's pipeline variant, worked out exactly as ``get_active_work()`` does for the board.

    Reads only the listed runs and their step names, so a poller that needs the variant alone skips the full summary
    build. A run id with no TaskRun row is absent from the result.
    """
    if not run_ids:
        return {}
    stmt = select(TaskRun.id, TaskRun.role, TaskRun.current_step, TaskRun.pr_number).where(TaskRun.id.in_(run_ids))
    rows = (await session.execute(stmt)).all()
    steps_by_run = await _batch_step_names(session, [row.id for row in rows])
    variants: dict[int, str] = {}
    for row in rows:
        progress = await get_step_progress(
            row.current_step,
            role=row.role,
            pr_number=row.pr_number,
            project_dir=project_dir,
            executed_steps=steps_by_run.get(row.id, ()),
        )
        variants[row.id] = progress["pipeline_variant"]
    return variants


async def get_work_history(
    session: AsyncSession,
    *,
    status: str | None = None,
    role: str | None = None,
    action: str | None = None,
    number: str | None = None,
    since: datetime | None = None,
    until: datetime | None = None,
    limit: int = 25,
    offset: int = 0,
) -> WorkHistoryResponse:
    """Finished runs, newest first by start time, with the filtered count, cost and failed count.

    ``since`` is inclusive and ``until`` exclusive, both on ``started_at``, which is also the sort key, so a window
    and its ordering agree. ``action`` is a key of the run action table (``sova.work.display.RUN_ACTIONS``, or a command
    name), ``number`` an issue number, tracker key or PR number (a leading ``#`` is ignored). ``failed_total`` counts
    failed runs matching every filter except ``status``, for the Failed tab. Returns ``{"tasks": [...], "total": N,
    "total_cost_usd": "...", "failed_total": N}``.
    """
    shared, filters = history_filters(status=status, role=role, action=action, number=number, since=since, until=until)

    count, cost = (
        await session.execute(
            select(func.count(TaskRun.id), func.coalesce(func.sum(TaskRun.total_cost_usd), 0)).where(*filters)
        )
    ).one()
    failed_total = await session.scalar(select(func.count(TaskRun.id)).where(*shared, TaskRun.status == "failed"))

    stmt = (
        select(TaskRun)
        .where(*filters)
        .order_by(TaskRun.started_at.desc(), TaskRun.id.desc())
        .limit(max(min(limit, 200), 0))
        .offset(max(offset, 0))
    )
    runs = (await session.execute(stmt)).scalars().all()
    steps_by_run = await _batch_step_names(session, [r.id for r in runs])
    return {
        "tasks": [_build_history_item(r, steps_by_run.get(r.id, set())) for r in runs],
        "total": count or 0,
        "total_cost_usd": format_cost_usd(cost),
        "failed_total": failed_total or 0,
    }


def history_filters(
    *,
    status: str | None = None,
    role: str | None = None,
    action: str | None = None,
    number: str | None = None,
    since: datetime | None = None,
    until: datetime | None = None,
) -> tuple[list[ColumnElement[bool]], list[ColumnElement[bool]]]:
    """The finished-run conditions of a history request: those but ``status``, then all of them."""
    shared = [TaskRun.status.in_(_TERMINAL)]
    if role:
        shared.append(TaskRun.role == role)
    if action:
        shared.append(_action_clause(action))
    number_clause = _number_clause(number)
    if number_clause is not None:
        shared.append(number_clause)
    if since is not None:
        shared.append(TaskRun.started_at >= as_utc(since))
    if until is not None:
        shared.append(TaskRun.started_at < as_utc(until))
    return shared, [*shared, TaskRun.status == status] if status else shared


def _number_clause(number: str | None) -> ColumnElement[bool] | None:
    """Runs for this issue (number, or tracker key in any case) or this PR; None when the text is empty."""
    value = (number or "").strip().lstrip("#").strip()
    if not value:
        return None
    # ASCII digits only ("²" passes isdigit() but not int()), and short enough to fit the INTEGER column.
    if value.isascii() and value.isdigit() and len(value) <= 18:
        return or_(TaskRun.issue_number == value, TaskRun.pr_number == int(value))
    # Tracker keys are stored upper-case (PROJ-12) but typed in any case.
    return func.lower(TaskRun.issue_number) == value.lower()


def _has_step(names: frozenset[str]) -> ColumnElement[bool]:
    return exists().where(StepExecution.task_run_id == TaskRun.id, StepExecution.step_name.in_(names))


def _address_review_variant_clause() -> ColumnElement[bool]:
    """SQL twin of ``_resolve_variant(...) == "address_review"`` for a developer run, so the action filter agrees
    with the ``action`` each row reports. Order matters as it does there: researcher-only steps win, then the step
    history (``ran_address_review()``), then the current step and PR (``on_address_review()``)."""
    no_step_yet = or_(TaskRun.current_step.is_(None), TaskRun.current_step == "agent")
    current = func.coalesce(TaskRun.current_step, "")
    return and_(
        ~_has_step(_RESEARCHER_ONLY),
        or_(
            _has_step(_ADDRESS_REVIEW_ONLY),
            and_(_has_step(frozenset({"address_review"})), ~_has_step(frozenset({"develop"}))),
            and_(
                current.notin_(_RESEARCHER_ONLY),
                or_(
                    and_(or_(no_step_yet, current == "address_review"), TaskRun.pr_number.isnot(None)),
                    current.in_(_ADDRESS_REVIEW_ONLY),
                ),
            ),
        ),
    )


_VARIANT_CLAUSES = {"address_review": _address_review_variant_clause}

# A variant added to sova.work.display.VARIANT_ACTIONS without a SQL twin here would make every action-filtered
# request raise.
_MISSING_VARIANT_CLAUSES = {v for by_variant in VARIANT_ACTIONS.values() for v in by_variant} - _VARIANT_CLAUSES.keys()
if _MISSING_VARIANT_CLAUSES:  # not an assert: python -O would strip it
    raise RuntimeError(f"no SQL clause for sova.work.display variants {sorted(_MISSING_VARIANT_CLAUSES)}")


def _role_clause(role: str) -> ColumnElement[bool]:
    """Runs stored with this role; a ``command:<name>`` role also matches the ``command:/<name> <args>`` form."""
    if not role.startswith(COMMAND_PREFIX):
        return TaskRun.role == role
    name = role[len(COMMAND_PREFIX) :]
    forms = (f"{COMMAND_PREFIX}{name}", f"{COMMAND_PREFIX}/{name}")
    return or_(*(c for f in forms for c in (TaskRun.role == f, TaskRun.role.startswith(f + " ", autoescape=True))))


def _action_clause(key: str) -> ColumnElement[bool]:
    """Runs whose ``run_action()`` key is ``key``: the SQL side of the action table in ``sova.work.state``."""
    clauses: list[ColumnElement[bool]] = []
    if key == AUTO_ACTION_KEY:
        # run_action() reports a run with no stored role as "auto".
        clauses.append(or_(TaskRun.role.is_(None), TaskRun.role == ""))
    for role, action_key in ROLE_ACTIONS.items():
        by_variant = VARIANT_ACTIONS.get(role, {})
        if action_key == key:
            exclude = [_VARIANT_CLAUSES[v]() for v in by_variant]
            clauses.append(and_(_role_clause(role), *(~c for c in exclude)))
        for variant, variant_key in by_variant.items():
            if variant_key == key:
                clauses.append(and_(_role_clause(role), _VARIANT_CLAUSES[variant]()))
    # A command or role with no entry is named after itself (``command:develop`` reports the registered key "develop"),
    # unless that role has an action of its own.
    if f"{COMMAND_PREFIX}{key}" not in ROLE_ACTIONS:
        clauses.append(_role_clause(f"{COMMAND_PREFIX}{key}"))
    if key not in ROLE_ACTIONS:
        clauses.append(TaskRun.role == key)
    return or_(*clauses) if clauses else false()


def _compute_duration_ms(started_at: datetime | None, ended_at: datetime | None) -> int | None:
    """Compute duration in milliseconds between two timestamps."""
    if not started_at or not ended_at:
        return None
    return int((as_utc(ended_at) - as_utc(started_at)).total_seconds() * 1000)


def _resolve_variant(step_names: set[str], current_step: str | None, role: str | None, pr_number: int | None) -> str:
    """Determine pipeline variant from step names and run context."""
    if step_names & _RESEARCHER_ONLY:
        return "researcher"
    if ran_address_review(step_names):
        return "address_review"
    return _detect_variant(current_step, role=role, pr_number=pr_number)


def _build_history_item(r: TaskRun, step_names: set[str]) -> WorkHistoryItem:
    """Build a single history item dict from a run and its step names."""
    duration_ms = _compute_duration_ms(r.started_at, r.ended_at)
    variant = _resolve_variant(step_names, r.current_step, r.role, r.pr_number)
    action = run_action(r.role, variant)
    return {
        "id": r.id,
        "issue_number": r.issue_number,
        "role": r.role,
        "action": action.key,
        "action_label": action.label,
        "action_color": action.color,
        "status": r.status,
        "current_step": r.current_step,
        "pipeline_variant": variant,
        "branch_name": r.branch_name,
        "pr_number": r.pr_number,
        "total_cost_usd": decimal_to_json(r.total_cost_usd),
        "duration_ms": duration_ms,
        "duration_formatted": _format_duration_ms(duration_ms) if duration_ms else None,
        "error_message": r.error_message,
        "outcome": run_outcome(action, r.status, r.error_message, r.handoff_json, r.pr_number),
        "started_at": iso_utc(r.started_at),
        "ended_at": iso_utc(r.ended_at),
    }


async def get_work_detail(session: AsyncSession, run_id: int, project_dir: Path | None = None) -> dict | None:
    """Get a single run with its step executions and pipeline progress."""
    run = await _get_run_with_summary(session, run_id)
    if run is None:
        return None

    all_steps = await _get_all_steps(session, run_id)
    deduped = _dedupe_steps(all_steps)

    variant_from_steps = _detect_variant_from_steps(deduped, run.current_step, role=run.role)
    progress = await get_step_progress(
        run.current_step, role=run.role, pr_number=run.pr_number, project_dir=project_dir
    )
    is_specific = variant_from_steps in ("address_review", "researcher", "command")
    variant = variant_from_steps if is_specific else progress["pipeline_variant"]
    progress["pipeline_variant"] = variant

    run_dict = _run_to_dict(run)
    run_dict["pipeline_variant"] = variant

    return {
        "run": run_dict,
        "steps": [_step_to_dict(s) for s in deduped],
        "pipeline": progress,
    }


async def get_work_summary(session: AsyncSession) -> dict:
    """Aggregate counts for overview cards."""
    total = await session.scalar(select(func.count(TaskRun.id))) or 0
    done = await session.scalar(select(func.count(TaskRun.id)).where(TaskRun.status == "done")) or 0
    failed = await session.scalar(select(func.count(TaskRun.id)).where(TaskRun.status == "failed")) or 0
    active = await _count_active_issues(session)

    return {"total": total, "done": done, "failed": failed, "active": active}


async def _count_active_issues(session: AsyncSession) -> int:
    """How many groups ``get_active_work_grouped()`` would list with no limit: an aggregate, never a page's length.

    One per issue with a non-terminal run whose latest run (by id) is not terminal, plus one for the issue-less
    non-terminal runs, which that function groups together under ``None``.
    """
    latest_ids = select(func.max(TaskRun.id)).where(TaskRun.issue_number.isnot(None)).group_by(TaskRun.issue_number)
    superseded = select(TaskRun.issue_number).where(TaskRun.id.in_(latest_ids), TaskRun.status.in_(_TERMINAL))
    issues = await session.scalar(
        select(func.count(TaskRun.issue_number.distinct())).where(
            TaskRun.status.notin_(_TERMINAL),
            TaskRun.issue_number.isnot(None),
            TaskRun.issue_number.notin_(superseded),
        )
    )
    issueless = await session.scalar(
        select(exists().where(TaskRun.status.notin_(_TERMINAL), TaskRun.issue_number.is_(None)))
    )
    return (issues or 0) + (1 if issueless else 0)


async def get_active_work_grouped(session: AsyncSession, project_dir: Path | None = None) -> list[dict]:
    """Get non-terminal runs grouped by issue, with latest run first.

    Excludes issues whose most recent run (by ID) is already terminal:
    older "paused" runs are superseded once a later run completes the work.

    Returns a list of issue groups:
      [{"issue_number": "42", "latest_run": {...}, "previous_runs": [...], "run_count": 3}]
    """
    # Grouping needs every active run (a capped page could split an issue's runs), so the read opts out of the cap.
    items = await get_active_work(session, project_dir, limit=None)
    if not items:
        return []

    groups: dict[str, list[dict]] = {}
    for item in items:
        groups.setdefault(item["issue_number"], []).append(item)

    superseded = await _find_superseded_issues(session, list(groups.keys()))

    result = []
    for issue, runs in groups.items():
        if issue in superseded:
            continue
        runs.sort(key=lambda r: r["started_at"] or "", reverse=True)
        result.append(
            {
                "issue_number": issue,
                "latest_run": runs[0],
                "previous_runs": runs[1:],
                "run_count": len(runs),
            }
        )

    result.sort(key=lambda g: g["latest_run"]["started_at"] or "", reverse=True)
    return result


async def _find_superseded_issues(session: AsyncSession, issue_numbers: list[str]) -> set[str]:
    """Find issues where the most recent run is already terminal.

    When an issue has older "paused" runs but the latest run completed
    successfully, those paused runs are superseded and shouldn't show as active.
    """
    if not issue_numbers:
        return set()

    stmt = (
        select(TaskRun.issue_number, func.max(TaskRun.id).label("latest_id"))
        .where(TaskRun.issue_number.in_(issue_numbers))
        .group_by(TaskRun.issue_number)
    )
    rows = (await session.execute(stmt)).all()
    latest_ids = [r.latest_id for r in rows]

    if not latest_ids:
        return set()

    stmt2 = select(TaskRun.issue_number, TaskRun.status).where(TaskRun.id.in_(latest_ids))
    rows2 = (await session.execute(stmt2)).all()
    return {r.issue_number for r in rows2 if r.status in _TERMINAL}


async def get_runs_for_issue(
    session: AsyncSession, issue_number: str, *, limit: int | None = LIST_LIMIT_DEFAULT
) -> list[RunListEntry]:
    """Get the runs for a specific issue, newest first: at most ``limit`` (default ``LIST_LIMIT_DEFAULT``, capped at
    ``LIST_LIMIT_MAX``); ``limit=None`` reads every run."""
    issue_number = issue_number.lstrip("#").strip()
    stmt = (
        select(TaskRun)
        .options(selectinload(TaskRun.resource_summary))
        .where(TaskRun.issue_number == issue_number)
        .order_by(TaskRun.started_at.desc())
    )
    if limit is not None:
        stmt = stmt.limit(min(limit, LIST_LIMIT_MAX))
    result = await session.execute(stmt)
    return [_run_to_dict(r) for r in result.scalars().all()]


async def list_runs(
    session: AsyncSession,
    *,
    limit: int = 50,
    status: str | None = None,
    since_ended: datetime | None = None,
) -> list[RunListEntry]:
    """List task runs, most recent first. Unified replacement for run_service.list_runs.

    `since_ended` bounds `coalesce(ended_at, started_at)`, for callers that care about
    when a run finished (e.g. became interrupted) rather than when it started. Ordering
    switches to that same column in that case, so the window and the "most recent"
    sort never disagree on which runs are newest.
    """
    order_col = func.coalesce(TaskRun.ended_at, TaskRun.started_at) if since_ended is not None else TaskRun.started_at
    stmt = select(TaskRun).options(selectinload(TaskRun.resource_summary)).order_by(order_col.desc())
    if status:
        stmt = stmt.where(TaskRun.status == status)
    if since_ended is not None:
        stmt = stmt.where(func.coalesce(TaskRun.ended_at, TaskRun.started_at) >= since_ended)
    stmt = stmt.limit(min(limit, 200))

    result = await session.execute(stmt)
    return [_run_to_dict(r) for r in result.scalars().all()]


async def get_run(session: AsyncSession, run_id: int) -> dict | None:
    """Get a single task run by ID."""
    run = await _get_run_with_summary(session, run_id)
    return _run_to_dict(run) if run else None


async def get_run_status(session: AsyncSession, run_id: int) -> str | None:
    """The status of a run, or None when it does not exist. One column, not the whole ``TaskRun`` entity."""
    return (await session.execute(select(TaskRun.status).where(TaskRun.id == run_id))).scalar_one_or_none()


async def get_run_steps(
    session: AsyncSession,
    run_id: int,
    *,
    deduplicate: bool = True,
) -> list[dict]:
    """Get step executions for a run.

    Args:
        deduplicate: When True (default), returns only the latest attempt
            per step name. Set to False to get all records including
            failed retry attempts.
    """
    all_steps = await _get_all_steps(session, run_id)
    steps = _dedupe_steps(all_steps) if deduplicate else all_steps
    return [_step_to_dict(s) for s in steps]


async def mark_run_failed(session: AsyncSession, run_id: int, reason: str = "Manually abandoned") -> dict | None:
    """Mark a non-terminal run as failed."""
    run = await _get_run_with_summary(session, run_id)
    if run is None:
        return None
    if run.status in _TERMINAL:
        return {"error": f"Run is already {run.status}"}
    run.status = "failed"
    run.error_message = reason
    if not run.ended_at:
        run.ended_at = datetime.now(timezone.utc)
    await session.flush()
    return _run_to_dict(run)


async def _get_run_with_summary(session: AsyncSession, run_id: int) -> TaskRun | None:
    """Fetch a run with its resource summary loaded, for ``_run_to_dict``.

    ``session.get()`` returns a run the session already holds without applying its ``selectinload``, so the
    relationship is loaded here asynchronously rather than lazily (MissingGreenlet) or not at all.
    """
    run = await session.get(TaskRun, run_id, options=[selectinload(TaskRun.resource_summary)])
    if run is not None and "resource_summary" in sa_inspect(run).unloaded:
        await session.refresh(run, attribute_names=["resource_summary"])
    return run


def _run_to_dict(run: TaskRun) -> RunListEntry:
    result: RunListEntry = {
        "id": run.id,
        "issue_number": run.issue_number,
        "role": run.role,
        "status": run.status,
        "current_step": run.current_step,
        "pipeline_variant": _detect_variant(run.current_step, role=run.role, pr_number=run.pr_number),
        # A database migrated from the initial schema lets these two be NULL (the ORM declares them NOT NULL only
        # for a fresh one): the wire value stays null and the response model allows it.
        "branch_name": run.branch_name,
        "pr_number": run.pr_number,
        "total_cost_usd": decimal_to_json(run.total_cost_usd),
        "error_message": run.error_message,
        "project_slug": run.project_slug,
        "resumed_from_id": run.resumed_from_id,
        "started_at": iso_utc(run.started_at),
        "ended_at": iso_utc(run.ended_at),
        "outcome_unverified": bool(run.assessment_json and run.assessment_json.get(OUTCOME_UNVERIFIED_KEY)),
    }
    if run.assessment_json and "confidence_score" in run.assessment_json:
        result["confidence_score"] = run.assessment_json["confidence_score"]
        result["confidence_details"] = run.assessment_json.get("confidence_details")
    # Include resource summary only if already loaded: reading an unloaded relationship here would fire a sync
    # lazy load, MissingGreenlet in async code, leaving the driver's cursor coroutine unawaited. Single-run
    # callers load it first through _get_run_with_summary(). An unloaded summary is logged so the omitted
    # metrics stay distinguishable from a run that never recorded one.
    summary = None
    if "resource_summary" in sa_inspect(run).unloaded:
        log.warning("work.run_to_dict.resource_summary_not_loaded", run_id=run.id)
    else:
        summary = run.resource_summary
    if summary is not None:
        result["peak_cpu_percent"] = float(summary.peak_cpu_percent) if summary.peak_cpu_percent is not None else None
        result["peak_memory_rss_bytes"] = summary.peak_memory_rss_bytes
    return result


async def _batch_step_names(session: AsyncSession, run_ids: list[int]) -> dict[int, set[str]]:
    """Batch-fetch step names for variant detection across multiple runs."""
    if not run_ids:
        return {}
    step_stmt = select(StepExecution.task_run_id, StepExecution.step_name).where(StepExecution.task_run_id.in_(run_ids))
    rows = (await session.execute(step_stmt)).all()
    result: dict[int, set[str]] = {}
    for row in rows:
        result.setdefault(row.task_run_id, set()).add(row.step_name)
    return result


def _detect_variant(current_step: str | None, *, role: str | None = None, pr_number: int | None = None) -> str:
    """Detect pipeline variant from current step name and spawn context.

    Uses role+pr_number only when current_step is None or "agent" (the
    dashboard outer-process sentinel). WorkflowEngine TaskRuns acquire
    pr_number mid-pipeline, so gating avoids false positives.
    """
    if role is not None and (role.startswith("command:") or role == "reviewer"):
        return "command"
    if role == "researcher" or (current_step is not None and current_step in _RESEARCHER_ONLY):
        return "researcher"
    if current_step in (None, "agent") and role == "developer" and pr_number is not None:
        return "address_review"
    if on_address_review(current_step, pr_number):
        return "address_review"
    return "developer"


def _detect_variant_from_steps(step_executions: list, current_step: str | None, *, role: str | None = None) -> str:
    """Detect pipeline variant from step execution history (more reliable)."""
    if role is not None and (role.startswith("command:") or role == "reviewer"):
        return "command"
    step_names = {s.step_name for s in step_executions}
    if step_names & _RESEARCHER_ONLY:
        return "researcher"
    if current_step in _RESEARCHER_ONLY:
        return "researcher"
    if ran_address_review(step_names) or current_step in _ADDRESS_REVIEW_ONLY:
        return "address_review"
    return "developer"


async def _get_all_steps(session: AsyncSession, run_id: int) -> list[StepExecution]:
    """Fetch all step executions for a run, ordered by start time."""
    stmt = (
        select(StepExecution)
        .where(StepExecution.task_run_id == run_id)
        .order_by(StepExecution.started_at, StepExecution.id)
    )
    result = await session.execute(stmt)
    return list(result.scalars().all())


def _dedupe_steps(steps: list[StepExecution]) -> list[StepExecution]:
    """Keep only the latest (highest id) execution per step_name, preserving order."""
    latest: dict[str, StepExecution] = {}
    for s in steps:
        if s.step_name not in latest or s.id > latest[s.step_name].id:
            latest[s.step_name] = s
    return [s for s in steps if latest.get(s.step_name) is not None and s.id == latest[s.step_name].id]


def _step_to_dict(step: StepExecution) -> dict:
    return {
        "id": step.id,
        "step_name": step.step_name,
        "status": step.status,
        "cost_usd": decimal_to_json(step.cost_usd),
        "duration_ms": step.duration_ms,
        "duration_formatted": _format_duration_ms(step.duration_ms) if step.duration_ms else None,
        "output_summary": step.output_summary,
        "gate_check_result": step.gate_check_result,
        "error_message": step.error_message,
        "retry_count": step.retry_count,
        "started_at": iso_utc(step.started_at),
        "ended_at": iso_utc(step.ended_at),
    }


def _format_seconds(total: int) -> str:
    """Format a count of seconds as a human-readable string."""
    if total < 60:
        return f"{total}s"
    if total < 3600:
        return f"{total // 60}m {total % 60}s"
    hours = total // 3600
    mins = (total % 3600) // 60
    return f"{hours}h {mins}m"


def _format_duration(td: timedelta) -> str:
    """Format a timedelta as human-readable string."""
    return _format_seconds(int(td.total_seconds()))


def _format_duration_ms(ms: int | None) -> str | None:
    """Format milliseconds as human-readable string."""
    if ms is None:
        return None
    return _format_seconds(ms // 1000)
