"""What the supervisor decided: the pending approval plan, planner health and the persisted decision log.

The plan store and the planner health counters are in-memory and per process, keyed by project slug
(``resolve_project_slug()``): the daemon writes them each poll cycle and the dashboard reads them, both in the server
process. The decision log reads ``SupervisorDecision`` rows. The dashboard's ``supervisor_service`` keeps the
approval execution, the task queue and the CI budget payload.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from sqlalchemy import func, select

from sova.db.models import SupervisorDecision
from sova.db.session import get_session
from sova.utils.logging import get_logger

if TYPE_CHECKING:
    from sova.supervisor.progression import ProgressionDecision

log = get_logger(component="dashboard.service.supervisor")

# In-memory plan store. Ephemeral: cleared on server restart. The daemon
# rebuilds the plan on the next poll cycle so nothing is permanently lost.
# Project-keyed to isolate plans in multi-project mode.
_pending_plan: dict[str, list[ProgressionDecision]] = {}
_plan_reasoning: dict[str, str | None] = {}
_plan_deferred: dict[str, list[dict]] = {}

# In-memory planner health counters, keyed by project slug (same key space as
# ``_pending_plan``). Deliberately not persisted: this is a diagnostic
# counter, not authoritative state, and is rebuilt from scratch on the next
# poll cycle after a restart.
_planner_health: dict[str, dict[str, int | str | None]] = {}


def resolve_project_slug(github_repo: str, project_dir: Path | None = None) -> str:
    """Derive a stable plan-store key from config.

    Uses ``github_repo`` when set.  Falls back to the project directory name
    so two projects without a repo slug never collide on the same key.
    """
    if github_repo:
        return github_repo
    if project_dir is not None:
        return f"local:{project_dir.name}"
    return ""


def get_pending_plan(project_slug: str) -> list[ProgressionDecision]:
    """Return the current pending approval plan for a project (may be empty)."""
    return list(_pending_plan.get(project_slug, []))


def get_plan_reasoning(project_slug: str) -> str | None:
    """Return the LLM planner's reasoning text for a project, if any."""
    return _plan_reasoning.get(project_slug)


def get_plan_deferred(project_slug: str) -> list[dict]:
    """Return the LLM planner's deferred action list for a project, if any."""
    return list(_plan_deferred.get(project_slug, []))


def set_pending_plan(
    decisions: list[ProgressionDecision],
    *,
    project_slug: str,
    reasoning: str | None = None,
    deferred: list[dict] | None = None,
) -> None:
    """Replace the pending plan for a project with a new set of decisions."""
    global _pending_plan, _plan_reasoning, _plan_deferred  # noqa: PLW0603
    _pending_plan[project_slug] = list(decisions)
    _plan_reasoning[project_slug] = reasoning
    _plan_deferred[project_slug] = list(deferred) if deferred else []


def restore_plan_items(
    decisions: list[ProgressionDecision],
    *,
    project_slug: str,
    reasoning: str | None = None,
    deferred: list[dict] | None = None,
) -> None:
    """Put decisions taken out of the plan back, without overwriting what was written since.

    The supervisor daemon or another request can write the plan while an approval awaits its engine, so the plan
    is merged, never replaced: a decision whose issue is already in the current plan is skipped, and the
    reasoning and deferred list are restored only when the plan is empty (nothing newer to keep).
    """
    global _pending_plan, _plan_reasoning, _plan_deferred  # noqa: PLW0603
    current = _pending_plan.get(project_slug, [])
    present = {d.issue_number for d in current}
    _pending_plan[project_slug] = [d for d in decisions if d.issue_number not in present] + current
    if not current:
        _plan_reasoning[project_slug] = reasoning
        _plan_deferred[project_slug] = list(deferred) if deferred else []


def remove_plan_items(issue_numbers: set[int], project_slug: str) -> list[ProgressionDecision]:
    """Remove and return decisions for the given issue numbers from a project's plan.

    Decisions not in *issue_numbers* remain in the plan.
    """
    global _pending_plan
    plan = _pending_plan.get(project_slug, [])
    if not plan:
        return []
    removed = [d for d in plan if d.issue_number in issue_numbers]
    if removed:
        _pending_plan[project_slug] = [d for d in plan if d.issue_number not in issue_numbers]
    return removed


async def get_recent_decisions(
    project_dir: Path,
    *,
    project_slug: str | None = None,
    limit: int = 100,
    component: str | None = None,
    event_type: str | None = None,
) -> list[dict]:
    """Return recent supervisor decisions, newest first."""
    async with await get_session(project_dir=project_dir) as session:
        stmt = select(SupervisorDecision)
        if project_slug:
            stmt = stmt.where(SupervisorDecision.project_slug == project_slug)
        if component:
            stmt = stmt.where(SupervisorDecision.component == component)
        if event_type:
            stmt = stmt.where(SupervisorDecision.event_type == event_type)
        stmt = stmt.order_by(SupervisorDecision.created_at.desc()).limit(limit)
        result = await session.execute(stmt)
        rows = result.scalars().all()

    return [
        {
            "id": row.id,
            "component": row.component,
            "event_type": row.event_type,
            "issue_number": row.issue_number,
            "action": row.action,
            "detail": row.detail,
            "metadata": row.metadata_json,
            "created_at": row.created_at.isoformat() if row.created_at else None,
        }
        for row in rows
    ]


async def get_decision_counts(project_dir: Path, *, project_slug: str | None = None) -> dict:
    """Return component-level decision counts for the status panel."""
    async with await get_session(project_dir=project_dir) as session:
        stmt = select(SupervisorDecision.component, func.count(SupervisorDecision.id))
        if project_slug:
            stmt = stmt.where(SupervisorDecision.project_slug == project_slug)
        stmt = stmt.group_by(SupervisorDecision.component)
        result = await session.execute(stmt)
        return dict(result.all())


def _empty_planner_health() -> dict:
    return {
        "success_count": 0,
        "failure_count": 0,
        "last_success_at": None,
        "last_failure_at": None,
    }


def record_planner_outcome(project_slug: str, event_type: str) -> None:
    """Record a planner success/failure outcome in memory for the dashboard health widget.

    Ephemeral, like ``_pending_plan``: rebuilt from scratch on daemon restart
    since this is a diagnostic counter, not authoritative state.
    """
    health = _planner_health.setdefault(project_slug, _empty_planner_health())
    now = datetime.now(timezone.utc).isoformat()
    if event_type == "success":
        health["success_count"] = int(health["success_count"]) + 1
        health["last_success_at"] = now
    elif event_type == "failure":
        health["failure_count"] = int(health["failure_count"]) + 1
        health["last_failure_at"] = now


def get_planner_health(project_slug: str | None = None) -> dict:
    """Return planner success/failure counts and last-seen timestamps for the dashboard health widget.

    In-memory only, keyed by project slug. When *project_slug* is None,
    aggregates across every project tracked in this process (mirrors the
    previous DB behaviour of applying no ``WHERE`` filter).
    """
    if project_slug is not None:
        health = _planner_health.get(project_slug)
        return dict(health) if health is not None else _empty_planner_health()

    if not _planner_health:
        return _empty_planner_health()

    success_at = [h["last_success_at"] for h in _planner_health.values() if h["last_success_at"]]
    failure_at = [h["last_failure_at"] for h in _planner_health.values() if h["last_failure_at"]]
    return {
        "success_count": sum(int(h["success_count"]) for h in _planner_health.values()),
        "failure_count": sum(int(h["failure_count"]) for h in _planner_health.values()),
        "last_success_at": max(success_at) if success_at else None,
        "last_failure_at": max(failure_at) if failure_at else None,
    }
