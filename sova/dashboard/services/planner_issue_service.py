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
from sova.config.models import TaskSourceConfig
from sova.core.planning import PLANNER_TYPE_CHOICES
from sova.roles.plan import Plan, PlanLine, Proposal, issue_title, read_plan, record_created_issues
from sova.utils.aio import uninterrupted
from sova.utils.logging import get_logger

log = get_logger(component="dashboard.planner_issues")

_CREATE_CONCURRENCY = 4

# ``board_warning`` by board outcome. Fixed texts: an outcome's own detail can quote gh's stderr, so it is only logged.
_BOARD_WARNINGS = {
    "added": "",
    "failed": "adding it failed; see the server log",
    "skip": "no single project board was found; set task_source.github_project_number",
}


class OperatorLineView(PlanLine):
    """A line of the operator track, with the line that starts a session on its issue."""

    prompt: str


class ProposalView(Proposal):
    """A proposed issue, with the ``compute_quality_score()`` total of its body; None once it was created."""

    quality_score: int | None


class PlanView(Plan):
    """The stored plan as the Work page's card draws it."""

    operator_track: list[OperatorLineView]
    proposals: list[ProposalView]
    max_quality_score: int


def plan_view(plan: Plan, task_source: TaskSourceConfig) -> PlanView:
    """The stored *plan* as the card draws it, its prompts naming issues the way *task_source*'s tracker does."""
    from sova.roles.triage import MAX_QUALITY_SCORE, compute_quality_score

    def score(proposal: Proposal) -> int | None:
        return None if proposal.created_issue else compute_quality_score(proposal.description).total

    return PlanView.model_validate(
        {
            **plan.model_dump(),
            "operator_track": [
                {**line.model_dump(), "prompt": _start_prompt(line.issue, task_source)} for line in plan.operator_track
            ],
            "proposals": [{**p.model_dump(), "quality_score": score(p)} for p in plan.proposals],
            "max_quality_score": MAX_QUALITY_SCORE,
        }
    )


def _start_prompt(issue: int, task_source: TaskSourceConfig) -> str:
    """Names the issue only: its title is tracker text, which must not reach a session as the operator's words."""
    name = task_source.jira_issue_key(str(issue)) if task_source.is_jira else f"#{issue}"
    return (
        f"Work with me on issue {name}. Read the issue and its comments first, then tell me what you need me to "
        "decide before you change anything."
    )


class CreatedPlannerIssue(TypedDict):
    """One issue ``POST /agents/planner/create-issues`` created: the tracker's id and URL, and labels it dropped.

    ``board_warning`` says why the issue is not on the project board, "" when it is or the tracker has none.
    """

    number: str
    url: str
    title: str
    dropped_labels: list[str]
    board_warning: str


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
    type: str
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
    kind = task.type.strip().lower()
    labels = [f"type: {kind if kind in PLANNER_TYPE_CHOICES else 'task'}"]
    if task.component:
        component = task.component.strip().lower()
        if component in AREA_CHOICES:
            labels.append(f"area: {component}")
        else:
            log.warning("planner.unknown_component", component=task.component)
    priority = planner_task_priority(task)
    if priority is not Priority.UNDEFINED:
        labels.append(priority.github_label)
    return labels


def _tracker_title(task: PlannedTask, *, is_github: bool) -> str:
    """The summary to file: GitHub carries the type as a label, any other tracker only in the title."""
    title = issue_title(task.title)
    kind = task.type.strip().lower()
    if is_github or kind == "task" or kind not in PLANNER_TYPE_CHOICES:
        return title
    return f"{kind.capitalize()}: {title}"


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

    A created item is ``{"ok": True, "number", "url", "title", "dropped_labels", "board_warning"}``; a failed one is
    ``{"ok": False, "title", "error": "Issue creation failed"}`` (a fixed reason: the cause is logged, never
    returned). ``title`` is always the title the task was submitted with (neither the cleaned one nor the tracker's
    echo of it), so a caller can match a result to its proposal. One failure never aborts the batch.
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
                    title=_tracker_title(task, is_github=is_github),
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
                "board_warning": "",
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
    if is_github:
        created = [r for r in results if r["ok"]]
        await _add_to_board(created, cfg.task_source.github_project_number, cfg.github_user)
    return results


async def _add_to_board(created: list[dict], board: int, github_user: str) -> None:
    """Put the created issues on the project board and set the ``board_warning`` of each one that is not on it."""
    from sova.git.board import add_issues_to_board, issue_url_owner

    # The owner comes from the new issues' URLs: the server's working directory may be another project's repo.
    owners = {r["url"]: issue_url_owner(r["url"]) for r in created}
    urls = [url for url, owner in owners.items() if owner]
    try:
        outcomes = []
        if urls:
            outcomes = await add_issues_to_board(urls, board, repo_owner=owners[urls[0]], github_user=github_user)
        # A "skip" has no URL and stands for every issue; a "board" note only names the board that was used.
        reasons = {o.url: _BOARD_WARNINGS[o.status] for o in outcomes if o.status != "board"}
        for outcome in outcomes:
            if reasons.get(outcome.url):
                log.warning("planner.not_on_board", url=outcome.url, status=outcome.status, detail=outcome.detail)
    except Exception:  # noqa: BLE001 (the issues exist by now so a board crash must not read as a failed creation)
        log.warning("planner.board_step_crashed", urls=urls, exc_info=True)
        reasons = {"": "adding it failed unexpectedly; see the server log"}
    for result in created:
        if not owners[result["url"]]:
            result["board_warning"] = "the tracker returned no issue URL"
        else:
            result["board_warning"] = reasons.get(result["url"], reasons.get("", "no result for this issue"))
