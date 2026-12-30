"""Create tracker issues from planner-proposed tasks."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, TypedDict

from sova.adapters.label_catalog import AREA_CHOICES
from sova.adapters.priority import Priority
from sova.config.loader import load_config
from sova.roles.plan import Plan, read_plan, record_created_issues
from sova.utils.aio import uninterrupted
from sova.utils.logging import get_logger

log = get_logger(component="dashboard.planner_issues")

_CREATE_CONCURRENCY = 4


class CreatedPlannerIssue(TypedDict):
    """One issue ``POST /agents/planner/create-issues`` created: the tracker's id and URL, and labels it dropped."""

    number: str
    url: str
    title: str
    dropped_labels: list[str]


class CreatePlannerIssuesResponse(TypedDict):
    """``POST /agents/planner/create-issues`` when every task was created, in request order.

    ``recorded`` is ``CreateOutcome.recorded``.
    """

    created: list[CreatedPlannerIssue]
    recorded: bool | None


@dataclass(frozen=True, slots=True)
class CreateOutcome:
    """One result per task, in order (see ``_create_issues()``), and whether the stored plan now names the issues.

    ``recorded`` is False when issues were created but the plan does not say so, so it would offer them again; None
    when there was nothing to record.
    """

    results: list[dict]
    recorded: bool | None = None


class PlannedTask(Protocol):
    """The fields of a planner-proposed task that issue creation reads."""

    title: str
    description: str
    component: str
    priority: str
    proposal: int | None


class AlreadyCreatedError(RuntimeError):
    """A proposal of the stored plan already became an issue, so creating it again would duplicate it."""


class PlanReplacedError(RuntimeError):
    """The named run's plan is not the stored one, so nothing says which of its proposals already became issues."""


class UnknownProposalError(ValueError):
    """A task names a proposal the stored plan does not have."""


# One per project, held from the check that a proposal is still open to the record of its issue, so a second request
# (a double click, another tab) sees what the first one created.
_create_locks: defaultdict[Path, asyncio.Lock] = defaultdict(asyncio.Lock)


def planner_task_labels(task: PlannedTask, *, is_github: bool) -> list[str] | None:
    """Build tracker-specific labels for a planner-proposed task.

    GitHub-style 'area: x' / 'priority: y' labels contain spaces Jira
    rejects outright, and Jira derives priority from its own native field,
    so only a GitHub-backed project gets labels built here at all.
    """
    if not is_github:
        return None
    labels = []
    if task.component:
        component = task.component.strip().lower()
        if component in AREA_CHOICES:
            labels.append(f"area: {component}")
        else:
            log.warning("planner.unknown_component", component=task.component)
    priority = planner_task_priority(task)
    if priority is not Priority.UNDEFINED:
        labels.append(priority.github_label)
    return labels or None


def planner_task_priority(task: PlannedTask) -> Priority:
    """The planner's priority for a task; UNDEFINED (with a warning for an unknown value) when it has none.

    GitHub carries it as a label (``planner_task_labels``) and Jira in its native priority field. UNDEFINED
    leaves Jira's default, since no name in a Jira scheme means "undefined".
    """
    if not task.priority or not task.priority.strip():
        return Priority.UNDEFINED
    try:
        return Priority(task.priority.strip().lower())
    except ValueError:
        log.warning("planner.unknown_priority", priority=task.priority)
        return Priority.UNDEFINED


async def create_planner_issues(
    tasks: Sequence[PlannedTask], project_dir: Path, *, plan_run_id: int | None = None
) -> CreateOutcome:
    """Create the tasks' issues, once per proposal of run *plan_run_id*'s stored plan.

    With a *plan_run_id*, each task must name a proposal of its own. Raises, creating nothing: ``PlanReplacedError``,
    ``UnknownProposalError``, ``AlreadyCreatedError``, or ``UnreadableHandoffError`` for a plan that cannot be read.
    """
    if plan_run_id is None:
        return CreateOutcome(await _create_issues(tasks, project_dir))
    async with _create_locks[project_dir]:
        plan = await asyncio.to_thread(read_plan, project_dir)
        if plan is None or plan.run_id != plan_run_id:
            raise PlanReplacedError(f"the plan of run #{plan_run_id} is not the stored one")
        _check_proposals(tasks, plan)
        recorded: list[bool] = []

        # Each issue is recorded as soon as it exists, so a batch that is stopped half way does not offer it again.
        async def record(task: PlannedTask, number: str) -> None:
            created = {task.proposal: number}
            try:
                write = asyncio.to_thread(record_created_issues, project_dir, plan_run_id, created)
                recorded.append(await uninterrupted(write))
            except Exception:  # noqa: BLE001 (the issue exists by now so its number must reach the caller)
                log.warning("planner.record_created_failed", run_id=plan_run_id, created=created, exc_info=True)
                recorded.append(False)

        results = await _create_issues(tasks, project_dir, on_created=record)
        return CreateOutcome(results, all(recorded) if recorded else None)


def _check_proposals(tasks: Sequence[PlannedTask], plan: Plan) -> None:
    """Raise unless every task names a proposal of *plan* that has not become an issue yet."""
    for task in tasks:
        if task.proposal is None or not 0 <= task.proposal < len(plan.proposals):
            raise UnknownProposalError(f"the plan has no proposal {task.proposal}")
        if created := plan.proposals[task.proposal].created_issue:
            raise AlreadyCreatedError(f"proposal {task.proposal} is already issue #{created}")


async def _create_issues(
    tasks: Sequence[PlannedTask],
    project_dir: Path,
    *,
    on_created: Callable[[PlannedTask, str], Awaitable[None]] | None = None,
) -> list[dict]:
    """Create one tracker issue per task and return one result per task, in order.

    A created item is ``{"ok": True, "number", "url", "title", "dropped_labels"}``; a failed one is
    ``{"ok": False, "title", "error": "Issue creation failed"}`` (a fixed reason: the cause is logged, never
    returned). ``title`` is always the title the task was submitted with (not the tracker's echo of it), so a caller
    can match a result to its proposal. One failure never aborts the batch.
    """
    from sova.adapters import create_adapter

    if not tasks:
        return []

    cfg = load_config(project_dir)
    adapter = create_adapter(cfg)
    is_github = cfg.task_source.type == "github"
    sem = asyncio.Semaphore(_CREATE_CONCURRENCY)

    async def _create_one(task: PlannedTask) -> dict:
        try:
            async with sem:
                result = await adapter.create_issue(
                    title=task.title,
                    body=task.description,
                    labels=planner_task_labels(task, is_github=is_github),
                    priority=Priority.UNDEFINED if is_github else planner_task_priority(task),
                )
            created = {
                "ok": True,
                "number": result.id,
                "url": result.url,
                "title": task.title,
                "dropped_labels": result.metadata.get("dropped_labels", []),
            }
        except Exception:  # noqa: BLE001 (one failed issue must not abort the rest of the batch)
            log.warning("planner.create_issue_failed", title=task.title, exc_info=True)
            return {"ok": False, "title": task.title, "error": "Issue creation failed"}
        if on_created:
            await on_created(task, str(created["number"]))
        return created

    # With return_exceptions a cancelled batch ends only once every child has, so no record is left half made.
    results = await asyncio.gather(*[_create_one(t) for t in tasks], return_exceptions=True)
    for result in results:
        if isinstance(result, BaseException):
            raise result
    return results
