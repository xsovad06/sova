"""Reliability reporting: success rate, failure taxonomy, and spend by outcome.

Read-only aggregation over TaskRun, StepExecution and CostRecord (docs/architecture/llm-classify-error-scope.md).
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal

from sqlalchemy import ColumnElement, ScalarSelect, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from sova.core.state import FAILURE_STATUSES, TASK_RUN_TERMINAL, RunOutcome, classify_run_outcome
from sova.db.models import CostRecord, StepExecution, TaskRun
from sova.llm.errors import (
    BASE_UPDATE_FAILED_PREFIX,
    CHECK_QUEUE_TIMEOUT_PREFIX,
    CHECK_TIMEOUT_PREFIX,
    BillingError,
    ConfigurationError,
    ContentFilteredError,
    LLMTimeoutError,
    ModelUnavailableError,
    ProviderUnavailableError,
    RateLimitError,
    classify_error,
)
from sova.utils.logging import get_logger
from sova.utils.network import looks_like_network_outage

log = get_logger(component="dashboard.reliability_service")

# Below this many successful plus failed runs in the window, a success rate is too noisy to act on. The Work header
# (overview_stats_service) uses it too.
MIN_RUNS_FOR_RATE = 10

_STEP_TIMEOUT_MARKER = "step_hard_timeout"
_FIX_LLM_TIMEOUT_PREFIX = "fix_llm_timeout on cycle"
_FIX_LLM_FAILED_PREFIX = "fix_llm_failed on cycle"
_DEVELOP_LLM_TIMEOUT_PREFIX = "develop_llm_timeout (budget"
# Optional sign: _build_exit_failure_message() (sova/runs/db.py) is fed the raw
# process exit_code, which can be negative under asyncio's signal-termination
# convention (e.g. -9/-15 for SIGKILL/SIGTERM, including an OOM kill).
_PROCESS_EXIT_RE = re.compile(r"^process exited with code -?\d+")

# GateCheckResult.reason texts (sova/core/steps/*.py), which share no prefix. Not exhaustive: a reason with no match
# falls into "other", which is the signal to extend this list.
_GATE_CHECK_MARKERS: tuple[str, ...] = (
    "gate check timed out",
    "verification timed out",
    "no commits ahead",
    "uncommitted changes",
    "staged but uncommitted",
    "worktree directory does not exist",
    "no pr number after",
    "no tasks were generated",
    "not populated in context",
    "rebase still in progress",
    "cannot determine git directory",
    "unexpected rev-list output",
    "git status failed",
    "failed to count commits",
    "lost during review",
    "reverted during simplification",
    "scan result not populated",
    "no changes after addressing review findings",
)

# Delegates to classify_error()'s own ordered, terminal-first substring table
# rather than re-implementing it (see sova/llm/errors.py).
_LLM_ERROR_LABELS: dict[type, str] = {
    ConfigurationError: "llm_configuration",
    BillingError: "llm_billing",
    ContentFilteredError: "llm_content_filtered",
    ModelUnavailableError: "llm_model_unavailable",
    RateLimitError: "llm_rate_limit",
    ProviderUnavailableError: "llm_provider_unavailable",
    LLMTimeoutError: "llm_timeout",
}

# classify_error() is scoped to LLM *invocation* details. Its patterns match text other subsystems produce too ("timed
# out" from a CI poll, "rate limit" from GitHub, "quota" from CodeRabbit), so each of these labels is accepted only when
# the message also names the LLM layer. Derived from _LLM_ERROR_LABELS, so a new label is guarded automatically.
# "llm_configuration" is excluded: only SOVA's own code raises that token
# (docs/architecture/llm-classify-error-scope.md).
_AMBIGUOUS_LLM_LABELS = frozenset(_LLM_ERROR_LABELS.values()) - {"llm_configuration"}

# No bare "claude": SOVA's .claude/ directory is in the path of nearly every git and config error. The quoted form is
# what a missing CLI binary produces ("No such file or directory: 'claude'"). No bare "provider" either, which a Jira or
# GitHub adapter error names too. "llm" also covers "litellm".
_LLM_CONTEXT_MARKERS: tuple[str, ...] = (
    "llm",
    "anthropic",
    "vertex",
    "bedrock",
    "'claude'",
    "claude cli",
    "claude code",
)


def _window_cutoff(days: int) -> datetime:
    # Timezone-aware. SQLAlchemy's SQLite processors format only the raw date and time fields, so it compares correctly
    # with both aware and naive rows of the same UTC instant, and asyncpg requires an aware value for PostgreSQL's
    # TIMESTAMPTZ.
    return datetime.now(timezone.utc) - timedelta(days=days)


def classify_failure_cause(error_message: str | None) -> str:
    """Classify a TaskRun.error_message into a failure-taxonomy bucket; the first matching rule wins.

    A NULL message (a crash before any was written) is "unclassified". What matches nothing is "other", which is
    displayed, so a growing "other" says the rules need extending. Labels in _AMBIGUOUS_LLM_LABELS are conditional: see
    there.
    """
    if not error_message:
        return "unclassified"

    lower = error_message.strip().lower()

    # Before the network rule: the message names the conflicting files, which may read like network errors.
    if lower.startswith(BASE_UPDATE_FAILED_PREFIX):
        return "base_update_failed"

    # Before every free-text rule: a connectivity failure usually arrives in another rule's shape ("Process exited with
    # code 1"), and an external outage in the fix_llm_* or step_timeout buckets would corrupt what those measure
    # (docs/architecture/network-outage-condition.md).
    if looks_like_network_outage(error_message):
        return "network_unreachable"

    if lower == _STEP_TIMEOUT_MARKER:
        return "step_timeout"
    if lower.startswith(_FIX_LLM_TIMEOUT_PREFIX):
        return "fix_llm_timeout"
    if lower.startswith(_FIX_LLM_FAILED_PREFIX):
        return "fix_llm_failed"
    if lower.startswith(_DEVELOP_LLM_TIMEOUT_PREFIX):
        return "develop_llm_timeout"
    if lower.startswith(CHECK_TIMEOUT_PREFIX):
        return "check_timeout"
    if lower.startswith(CHECK_QUEUE_TIMEOUT_PREFIX):
        return "check_queue_timeout"
    if _PROCESS_EXIT_RE.match(lower):
        return "process_exit"
    if any(marker in lower for marker in _GATE_CHECK_MARKERS):
        return "gate_check"

    label = _LLM_ERROR_LABELS.get(classify_error(error_message))
    if label and (label not in _AMBIGUOUS_LLM_LABELS or any(m in lower for m in _LLM_CONTEXT_MARKERS)):
        return label

    return "other"


async def get_success_by_role(session: AsyncSession, days: int = 30) -> list[dict]:
    """Per-role success rate over the trailing window.

    success / (success + failure) over terminal runs, so an in-flight one never depresses it. A run SOVA paused or the
    user stopped is neither and has a column of its own. ``success_rate`` is None when no run succeeded or failed. Roles
    are grouped by the raw column value, never filtered against a list.
    """
    cutoff = _window_cutoff(days)
    stmt = (
        select(TaskRun.role, TaskRun.status, TaskRun.termination_reason, func.count(TaskRun.id).label("count"))
        .where(TaskRun.started_at >= cutoff, TaskRun.status.in_(TASK_RUN_TERMINAL))
        .group_by(TaskRun.role, TaskRun.status, TaskRun.termination_reason)
    )
    result = await session.execute(stmt)

    # A NULL role (a run that crashed before one was assigned) becomes a sentinel, or sorted() below would raise
    # comparing None to str.
    by_role: dict[str, Counter[RunOutcome]] = defaultdict(Counter)
    for row in result.all():
        by_role[row.role or "unknown"][classify_run_outcome(row.status, row.termination_reason)] += row.count

    rows = []
    for role in sorted(by_role):
        counts = by_role[role]
        done = counts[RunOutcome.SUCCESS]
        failures = counts[RunOutcome.FAILURE]
        rated = done + failures
        rows.append(
            {
                "role": role,
                "total_runs": sum(counts.values()),
                "done": done,
                "failures": failures,
                "paused_by_sova": counts[RunOutcome.PAUSED_BY_SOVA],
                "stopped_by_user": counts[RunOutcome.STOPPED_BY_USER],
                "success_rate": round(done / rated, 4) if rated else None,
                "insufficient_data": rated < MIN_RUNS_FOR_RATE,
            }
        )
    return rows


async def get_failure_taxonomy(session: AsyncSession, days: int = 30) -> list[dict]:
    """Failure cause breakdown for failed/rejected/interrupted runs in the window, highest count first.

    Each row also names the most common failing step, or null when none of its runs has a step that reached "failed" (a
    run marked "interrupted" by process death).
    """
    cutoff = _window_cutoff(days)
    window = (TaskRun.started_at >= cutoff, TaskRun.status.in_(FAILURE_STATUSES))
    rows = (await session.execute(select(TaskRun.id, TaskRun.error_message).where(*window))).all()
    if not rows:
        return []

    # A subquery rather than a list of ids: a busy window can hold more failed runs than SQLite's bound-parameter
    # ceiling, which would fail the whole panel.
    failed_run_ids = select(TaskRun.id).where(*window).scalar_subquery()
    step_stmt = (
        select(StepExecution.task_run_id, StepExecution.step_name)
        .where(StepExecution.task_run_id.in_(failed_run_ids), StepExecution.status == "failed")
        .order_by(StepExecution.id)
    )
    # First failed step per run, not an arbitrary one: a run with several failed
    # StepExecutions broke at the earliest, and an unordered dict build would let
    # the reported step differ between two identical requests.
    failing_step_by_run: dict[int, str] = {}
    for row in (await session.execute(step_stmt)).all():
        failing_step_by_run.setdefault(row.task_run_id, row.step_name)

    cause_counts: Counter[str] = Counter()
    steps_by_cause: defaultdict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        cause = classify_failure_cause(row.error_message)
        cause_counts[cause] += 1
        step_name = failing_step_by_run.get(row.id)
        if step_name:
            steps_by_cause[cause][step_name] += 1

    taxonomy = []
    for cause, count in cause_counts.most_common():
        top_steps = steps_by_cause[cause].most_common(1)
        taxonomy.append({"cause": cause, "count": count, "top_failing_step": top_steps[0][0] if top_steps else None})
    return taxonomy


async def get_spend_by_outcome(session: AsyncSession, days: int = 30) -> dict:
    """Completing versus non-completing spend for terminal runs in the window.

    Cost comes from TaskRun.total_cost_usd, which is always written. TaskRun has no token column, so tokens come from
    CostRecord; rows without a task_run_id are left out rather than assumed to belong to a run.
    """
    cutoff = _window_cutoff(days)

    cost_stmt = (
        select(TaskRun.status, func.sum(TaskRun.total_cost_usd).label("cost"), func.count(TaskRun.id).label("count"))
        .where(TaskRun.started_at >= cutoff, TaskRun.status.in_(TASK_RUN_TERMINAL))
        .group_by(TaskRun.status)
    )
    cost_by_status = {row.status: (row.cost, row.count) for row in (await session.execute(cost_stmt)).all()}

    token_stmt = (
        select(
            TaskRun.status,
            func.sum(CostRecord.input_tokens).label("tokens_in"),
            func.sum(CostRecord.output_tokens).label("tokens_out"),
        )
        .join(TaskRun, CostRecord.task_run_id == TaskRun.id)
        .where(TaskRun.started_at >= cutoff, TaskRun.status.in_(TASK_RUN_TERMINAL))
        .group_by(TaskRun.status)
    )
    tokens_by_status = {
        row.status: (row.tokens_in or 0, row.tokens_out or 0) for row in (await session.execute(token_stmt)).all()
    }

    def _bucket(statuses: Collection[str]) -> dict:
        cost = Decimal("0")
        count = 0
        tokens_in = 0
        tokens_out = 0
        for status in statuses:
            row_cost, row_count = cost_by_status.get(status, (0, 0))
            cost += Decimal(row_cost or 0)
            count += row_count
            row_tokens_in, row_tokens_out = tokens_by_status.get(status, (0, 0))
            tokens_in += row_tokens_in
            tokens_out += row_tokens_out
        return {
            "cost_usd": round(cost, 4),
            "run_count": count,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
        }

    return {
        "window_days": days,
        "completing": _bucket({"done"}),
        "non_completing": _bucket(TASK_RUN_TERMINAL - {"done"}),
        # The template builds its "Non-Completing" label from this list, so an addition to TASK_RUN_TERMINAL cannot
        # leave it stale. Sorted for deterministic rendering.
        "non_completing_statuses": sorted(TASK_RUN_TERMINAL - {"done"}),
    }


# The steps that tell a developer run's pipeline apart: only the initial one runs "develop". They are the only durable
# record of which pipeline ran; run_label and current_step are not.
_DEVELOP_STEP = "develop"
_ADDRESS_REVIEW_STEP = "address_review"

_UNKNOWN_ROLE = "unknown"
_COMMAND_ROLE_PREFIX = "command:"

# CostRecord.phase for an agent-session run (sova/runs/db.py), which is not a pipeline
# step: a command:* run's usage is reported per command phase from phase_usage instead.
_AGENT_SESSION_PHASE = "agent"

_KIND_STEP = "step"
_KIND_COMMAND_PHASE = "command_phase"


@dataclass(frozen=True)
class _DoneRun:
    id: int
    role: str
    started_at: datetime
    ended_at: datetime | None
    cost: Decimal


def _as_utc(value: datetime) -> datetime:
    # SQLite returns naive datetimes even for timezone=True columns (they hold UTC);
    # PostgreSQL returns aware ones. Normalize both so month bucketing and duration
    # arithmetic never mix the two.
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


def _month_window_start(months: int) -> datetime:
    """Aware UTC start of the earliest calendar month in a window of `months` months, current included."""
    now = datetime.now(timezone.utc)
    year, month_index = divmod(now.year * 12 + now.month - 1 - (months - 1), 12)
    return datetime(year, month_index + 1, 1, tzinfo=timezone.utc)


def _display_role(role: str | None, step_names: Collection[str]) -> str:
    """Normalize a raw TaskRun.role into the label the usage tables group by.

    - NULL, empty or a bare "command:" -> "unknown".
    - "command:/integrate-pr 123" -> "command:integrate-pr" (legacy strings carry a slash and an argument).
    - "developer" -> "developer:develop" or "developer:address-review", by the step the run executed; with both it is
      the initial pipeline, which fixes its own review before the first push. A run with neither stays "developer"
      rather than being dropped.
    - anything else is returned as stored.
    """
    if not role:
        return _UNKNOWN_ROLE
    if role.startswith(_COMMAND_ROLE_PREFIX):
        words = role[len(_COMMAND_ROLE_PREFIX) :].split()
        name = words[0].lstrip("/") if words else ""
        return f"{_COMMAND_ROLE_PREFIX}{name}" if name else _UNKNOWN_ROLE
    if role == "developer":
        if _DEVELOP_STEP in step_names:
            return "developer:develop"
        if _ADDRESS_REVIEW_STEP in step_names:
            return "developer:address-review"
    return role


def _done_window(cutoff: datetime) -> tuple[ColumnElement[bool], ...]:
    """WHERE clauses selecting the done runs started at or after `cutoff`."""
    return (TaskRun.started_at >= cutoff, TaskRun.status == "done")


def _done_run_ids(cutoff: datetime) -> ScalarSelect[int]:
    """Done run ids in the window as a subquery, not an id list (bound-parameter ceiling, see get_failure_taxonomy)."""
    return select(TaskRun.id).where(*_done_window(cutoff)).scalar_subquery()


async def _load_done_runs(session: AsyncSession, cutoff: datetime) -> list[_DoneRun]:
    """Done runs started at or after `cutoff`, each with its display role resolved."""
    runs = (
        await session.execute(
            select(TaskRun.id, TaskRun.role, TaskRun.started_at, TaskRun.ended_at, TaskRun.total_cost_usd)
            .where(*_done_window(cutoff))
            .order_by(TaskRun.id)
        )
    ).all()
    if not runs:
        return []

    window_ids = _done_run_ids(cutoff)
    step_rows = (
        await session.execute(
            select(StepExecution.task_run_id, StepExecution.step_name)
            .where(
                StepExecution.task_run_id.in_(window_ids),
                StepExecution.step_name.in_((_DEVELOP_STEP, _ADDRESS_REVIEW_STEP)),
            )
            .distinct()
        )
    ).all()
    steps_by_run: defaultdict[int, set[str]] = defaultdict(set)
    for row in step_rows:
        steps_by_run[row.task_run_id].add(row.step_name)

    return [
        _DoneRun(
            id=run.id,
            role=_display_role(run.role, steps_by_run.get(run.id, ())),
            started_at=_as_utc(run.started_at),
            ended_at=_as_utc(run.ended_at) if run.ended_at is not None else None,
            cost=Decimal(str(run.total_cost_usd or 0)),
        )
        for run in runs
    ]


def _mean(values: Iterable[int | float | Decimal], digits: int = 1) -> float | None:
    """Mean rounded to `digits`, or None when there is nothing to average (never 0)."""
    collected = list(values)
    return round(float(sum(collected)) / len(collected), digits) if collected else None


def _is_count(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


async def get_usage_by_role(session: AsyncSession, months: int = 6) -> list[dict]:
    """Average turns, tokens, cost and duration of done runs, per UTC month and role.

    Only status "done" counts, unlike get_success_by_role(). The window is the last `months` UTC calendar months,
    bucketed in Python so SQLite and PostgreSQL agree. Roles are normalized by _display_role().

    What was not reported is left out of an average, never counted as zero: avg_turns divides by the runs that reported
    turns, the token averages by the runs with any CostRecord, and a duration needs ended_at or CostRecord.duration_ms.
    avg_context_tokens is input + cache tokens (read and write), as phase_usage.context_tokens is.
    """
    cutoff = _month_window_start(months)
    runs = await _load_done_runs(session, cutoff)
    if not runs:
        return []

    window_ids = _done_run_ids(cutoff)
    usage_rows = (
        await session.execute(
            select(
                CostRecord.task_run_id,
                func.sum(CostRecord.num_turns).label("turns"),
                func.sum(CostRecord.input_tokens).label("input"),
                func.sum(CostRecord.cache_tokens).label("cache"),
                func.sum(CostRecord.output_tokens).label("output"),
                func.sum(CostRecord.duration_ms).label("duration_ms"),
            )
            .where(CostRecord.task_run_id.in_(window_ids))
            .group_by(CostRecord.task_run_id)
        )
    ).all()
    usage_by_run = {row.task_run_id: row for row in usage_rows}

    buckets: defaultdict[tuple[str, str], list[_DoneRun]] = defaultdict(list)
    for run in runs:
        buckets[(f"{run.started_at.year:04d}-{run.started_at.month:02d}", run.role)].append(run)

    rows = []
    for (month, role), bucket in sorted(buckets.items()):
        usages = [usage_by_run[run.id] for run in bucket if run.id in usage_by_run]
        durations = []
        for run in bucket:
            if run.ended_at is not None:
                durations.append(max((run.ended_at - run.started_at).total_seconds(), 0.0))
                continue
            usage = usage_by_run.get(run.id)
            if usage is not None and usage.duration_ms:
                durations.append(usage.duration_ms / 1000)
        rows.append(
            {
                "month": month,
                "role": role,
                "done_runs": len(bucket),
                "avg_cost_usd": round(sum((run.cost for run in bucket), Decimal("0")) / len(bucket), 4),
                "avg_duration_seconds": _mean(durations),
                "avg_turns": _mean((u.turns for u in usages if u.turns is not None)),
                "avg_context_tokens": _mean(((u.input or 0) + (u.cache or 0) for u in usages), 0),
                "avg_output_tokens": _mean((u.output or 0 for u in usages), 0),
            }
        )
    return rows


def _phase_usage_entries(phase_usage: object) -> list[tuple[str, int, int, int]]:
    """Valid (phase, model_calls, context_tokens, duration_ms) entries of a TaskRun.phase_usage value.

    A value that is not a list, or an entry that is not a dict with a non-empty string phase and
    non-negative integer counts, is skipped rather than raised on: the column is written by the
    stream reader and read back from JSON, so its shape is not guaranteed.
    """
    if not isinstance(phase_usage, list):
        return []
    entries = []
    for entry in phase_usage:
        if (
            isinstance(entry, dict)
            and isinstance(entry.get("phase"), str)
            and entry["phase"]
            and _is_count(entry.get("model_calls"))
            and _is_count(entry.get("context_tokens"))
            and _is_count(entry.get("duration_ms"))
        ):
            entries.append((entry["phase"], entry["model_calls"], entry["context_tokens"], entry["duration_ms"]))
        else:
            log.debug("reliability.usage_by_step.skip_phase_entry", entry=repr(entry)[:200])
    return entries


async def get_usage_by_step(session: AsyncSession, days: int = 30, role: str | None = None) -> list[dict]:
    """Average usage per pipeline step and per command phase over done runs in the window.

    "step" rows come from CostRecord, summed per run and averaged over the runs that executed the step; the "agent"
    phase of an agent-session run is not a step. "command_phase" rows come from TaskRun.phase_usage, with
    avg_model_calls instead of avg_turns: model calls are not the CLI's num_turns and are never derived from it
    (sova/llm/phase_usage.py). Their cost and output are None, since neither is apportioned to a phase. A malformed
    phase_usage is skipped.

    `role` is a _display_role() value ("developer:address-review"), so one read from get_usage_by_role() round-trips.
    """
    cutoff = _window_cutoff(days)
    runs = {run.id: run for run in await _load_done_runs(session, cutoff) if role is None or run.role == role}
    if not runs:
        return []

    window_ids = _done_run_ids(cutoff)
    rows = await _step_usage_rows(session, runs, window_ids)
    if any(run.role.startswith(_COMMAND_ROLE_PREFIX) for run in runs.values()):
        rows.extend(await _command_phase_usage_rows(session, runs, window_ids))
    return rows


async def _step_usage_rows(
    session: AsyncSession, runs: dict[int, _DoneRun], window_ids: ScalarSelect[int]
) -> list[dict]:
    """The "step" rows of get_usage_by_step(): CostRecord usage per step, averaged over the runs in `runs`."""
    step_rows = (
        await session.execute(
            select(
                CostRecord.task_run_id,
                CostRecord.phase,
                func.sum(CostRecord.num_turns).label("turns"),
                func.sum(CostRecord.input_tokens).label("input"),
                func.sum(CostRecord.cache_tokens).label("cache"),
                func.sum(CostRecord.output_tokens).label("output"),
                func.sum(CostRecord.cost_usd).label("cost"),
                func.sum(CostRecord.duration_ms).label("duration_ms"),
            )
            .where(CostRecord.task_run_id.in_(window_ids), CostRecord.phase != _AGENT_SESSION_PHASE)
            .group_by(CostRecord.task_run_id, CostRecord.phase)
        )
    ).all()
    by_step: defaultdict[str, list] = defaultdict(list)
    for row in step_rows:
        if row.task_run_id in runs:
            by_step[row.phase].append(row)

    return [
        {
            "kind": _KIND_STEP,
            "command": None,
            "name": name,
            "runs": len(group),
            "avg_turns": _mean(r.turns for r in group if r.turns is not None),
            "avg_model_calls": None,
            "avg_context_tokens": _mean(((r.input or 0) + (r.cache or 0) for r in group), 0),
            "avg_output_tokens": _mean((r.output or 0 for r in group), 0),
            "avg_cost_usd": round(sum((Decimal(str(r.cost or 0)) for r in group), Decimal("0")) / len(group), 4),
            "avg_duration_seconds": _mean(((r.duration_ms or 0) / 1000 for r in group)),
        }
        for name, group in sorted(by_step.items())
    ]


def _phase_totals(phase_usage: object) -> dict[str, list[int]]:
    """One run's phase_usage summed per phase into [model_calls, context_tokens, duration_ms]."""
    per_run: dict[str, list[int]] = {}
    for phase, model_calls, context_tokens, duration_ms in _phase_usage_entries(phase_usage):
        totals = per_run.setdefault(phase, [0, 0, 0])
        totals[0] += model_calls
        totals[1] += context_tokens
        totals[2] += duration_ms
    return per_run


async def _command_phase_usage_rows(
    session: AsyncSession, runs: dict[int, _DoneRun], window_ids: ScalarSelect[int]
) -> list[dict]:
    """The "command_phase" rows of get_usage_by_step(): phase_usage per (command, phase) over command:* runs."""
    usage_rows = (
        await session.execute(
            select(TaskRun.id, TaskRun.phase_usage).where(TaskRun.id.in_(window_ids), TaskRun.phase_usage.is_not(None))
        )
    ).all()
    # Per (command, phase), one summed (model_calls, context_tokens, duration_ms) per run.
    by_phase: defaultdict[tuple[str, str], list[list[int]]] = defaultdict(list)
    for run_id, phase_usage in usage_rows:
        run = runs.get(run_id)
        if run is None or not run.role.startswith(_COMMAND_ROLE_PREFIX):
            continue
        for phase, totals in _phase_totals(phase_usage).items():
            by_phase[(run.role, phase)].append(totals)

    return [
        {
            "kind": _KIND_COMMAND_PHASE,
            "command": command,
            "name": phase,
            "runs": len(group),
            "avg_turns": None,
            "avg_model_calls": _mean(g[0] for g in group),
            "avg_context_tokens": _mean((g[1] for g in group), 0),
            "avg_output_tokens": None,
            "avg_cost_usd": None,
            "avg_duration_seconds": _mean(g[2] / 1000 for g in group),
        }
        for (command, phase), group in sorted(by_phase.items())
    ]
