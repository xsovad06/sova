"""Gathers what the Planner role plans from: the lanes, dependencies, file overlaps, agents, PRs and queue.

It lives here because the role is below ``sova.supervisor`` in the import contract and receives plain data. A source
the plan cannot do without raises ``PlannerFactsError`` when it cannot be read: an empty answer would plan as if there
were no open issues, no blockers or no work in flight.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from sqlalchemy import func, or_, select

from sova.adapters.base import Task, TaskState
from sova.config.db_loader import load_task_queue
from sova.config.models import ProjectConfig
from sova.core.planning import IssueFacts, PlannerFacts, PullRequestFacts, WaitingKind
from sova.core.state import TASK_RUN_TERMINAL, TaskStatus
from sova.db.models import TaskRun
from sova.db.session import get_session
from sova.git.pr import OPEN_PR_LIST_LIMIT, get_pr_files, list_open_prs
from sova.supervisor.dependency_graph import DependencyGraph, build_dependency_graph
from sova.supervisor.file_overlap import (
    CROSS_CUTTING_FILES,
    BranchFileSet,
    check_file_overlap,
    predict_candidate_files,
)
from sova.supervisor.labels import is_epic, is_on_hold
from sova.supervisor.suitability import issue_lane, unsatisfied_dependencies
from sova.utils.logging import get_logger
from sova.utils.process import is_process_alive
from sova.work.pr_state import extract_all_linked_issues

if TYPE_CHECKING:
    from sova.adapters.base import TaskAdapter

log = get_logger(component="cli.planner_facts")

_PR_FILES_CONCURRENCY = 4


class PlannerFactsError(RuntimeError):
    """Something the plan depends on could not be read, so there is nothing safe to plan from."""


async def _read[T](what: str, source: Awaitable[T]) -> T:
    try:
        return await source
    except Exception as exc:  # noqa: BLE001 (a tracker or gh or database failure ends the run with the same report)
        log.warning("planner_facts.read_failed", what=what, exc_info=True)
        raise PlannerFactsError(f"Could not read the {what}: {exc}") from exc


async def gather_planner_facts(
    adapter: TaskAdapter, config: ProjectConfig, *, project_dir: Path, github_user: str, run_id: int | None
) -> PlannerFacts:
    """Read the project's open work for one planner run; *run_id* is that run, which is not work in flight."""
    started_at = datetime.now(timezone.utc).isoformat()
    graph = await _read("open issues and their dependencies", build_dependency_graph(adapter))
    raw_prs = await _read("open pull requests", _open_prs(config, github_user))
    # The stored queue, as the queue routes read it: the plan names it as the one its order may replace.
    queue = await _read("supervisor queue", load_task_queue(project_dir))
    agents, waiting_approval = await _read("running agents", _running_agents(project_dir, run_id))

    is_jira = config.task_source.type == "jira"
    pr_numbers = {pr["number"] for pr in raw_prs}
    # A GitHub PR shares the issues' number space, and one named as a dependency is fetched into the graph.
    tracker_prs = set() if is_jira else pr_numbers
    tasks = {
        number: task
        for number in graph.nodes
        if (task := graph.get_task(number)) is not None and task.state != TaskState.DONE and number not in tracker_prs
    }
    if tasks and all(graph.relationships_unverified(number) for number in tasks):
        raise PlannerFactsError("Could not read the dependencies of any open issue from the tracker")

    prs_of: dict[int, list[int]] = {}
    for pr in raw_prs:
        for issue in extract_all_linked_issues(pr, jira_keys=is_jira):
            prs_of.setdefault(issue, []).append(pr["number"])

    pr_files = await _pr_files(pr_numbers, config.github_repo, github_user)
    branches = [_file_set(pr, files) for pr, files in pr_files.items() if files is not None]
    expected = {number: _expected_files(task) for number, task in tasks.items()}
    # An issue with an open PR is compared by what the PR really changes.
    candidates = [_file_set(number, files) for number, files in expected.items() if files and number not in prs_of]

    issues = []
    for number, task in tasks.items():
        issue_deps, pr_deps, unknown_deps = _split_dependencies(number, graph, set(tasks), tracker_prs)
        files = expected[number]
        own_prs = tuple(sorted(prs_of.get(number, ())))
        held, held_kind = _held_reason(number, task, graph, unknown_deps)
        issues.append(
            IssueFacts(
                number=number,
                title=task.title,
                lane=issue_lane(task),
                priority=task.priority.value,
                open_dependencies=issue_deps,
                pr_dependencies=pr_deps,
                expected_files=tuple(sorted(files)) or None,
                overlaps=_overlapping(files, candidates, skip={number}),
                pr_overlaps=_overlapping(files, branches, skip=set(own_prs)),
                agent=agents.get(number, ""),
                awaiting_approval=waiting_approval.get(number, ""),
                open_prs=own_prs,
                held=held,
                held_kind=held_kind,
            )
        )
    pull_requests = tuple(
        PullRequestFacts(
            number=pr["number"], title=pr.get("title") or "", files_known=pr_files[pr["number"]] is not None
        )
        for pr in raw_prs
    )
    log.info("planner_facts.gathered", issues=len(issues), prs=len(pull_requests), agents=len(agents), queue=len(queue))
    return PlannerFacts(started_at=started_at, issues=tuple(issues), pull_requests=pull_requests, queue=tuple(queue))


async def _open_prs(config: ProjectConfig, github_user: str) -> list[dict]:
    """The open PRs; none for a project with no GitHub repository, which has nowhere to open one."""
    if not config.github_repo:
        return []
    prs = await list_open_prs(repo=config.github_repo, github_user=github_user, raise_on_error=True)
    if len(prs) >= OPEN_PR_LIST_LIMIT:
        raise PlannerFactsError(f"the listing stops at {OPEN_PR_LIST_LIMIT}, so some may be missing")
    return prs


async def _running_agents(project_dir: Path, run_id: int | None) -> tuple[dict[int, str], dict[int, str]]:
    """The role running on each issue (live processes and launches with no PID yet), and the one awaiting approval."""
    query = select(TaskRun).where(
        or_(TaskRun.status.notin_(TASK_RUN_TERMINAL), TaskRun.status == TaskStatus.AWAITING_APPROVAL)
    )
    async with await get_session(project_dir=project_dir) as session:
        runs = (await session.execute(query)).scalars().all()
        paused = {run.issue_number for run in runs if run.status == TaskStatus.AWAITING_APPROVAL}
        newest = select(func.max(TaskRun.id)).where(TaskRun.issue_number.in_(paused)).group_by(TaskRun.issue_number)
        latest = set((await session.execute(newest)).scalars())
    running: dict[int, str] = {}
    waiting: dict[int, str] = {}
    for run in runs:
        if run.id == run_id or not (run.issue_number or "").isdigit():
            continue
        # A run awaiting approval has exited on purpose, so its PID says nothing.
        if run.status == TaskStatus.AWAITING_APPROVAL:
            # A later run of the issue supersedes the pause.
            if run.id in latest:
                waiting[int(run.issue_number)] = run.role or "coding"
        elif run.pid is None or is_process_alive(run.pid):
            running[int(run.issue_number)] = run.role or "coding"
    return running, waiting


async def _pr_files(pr_numbers: Iterable[int], repo: str, github_user: str) -> dict[int, set[str] | None]:
    """The files each open PR changes; None for a PR whose files could not be read."""
    semaphore = asyncio.Semaphore(_PR_FILES_CONCURRENCY)

    async def read(number: int) -> set[str] | None:
        try:
            async with semaphore:
                return set(await get_pr_files(number, repo=repo, github_user=github_user))
        except (RuntimeError, OSError):
            log.warning("planner_facts.pr_files_failed", pr=number, exc_info=True)
            return None

    numbers = sorted(pr_numbers)
    return dict(zip(numbers, await asyncio.gather(*(read(number) for number in numbers)), strict=True))


def _expected_files(task: Task) -> set[str]:
    """The files the issue is expected to change; empty when nothing says.

    The prediction adds the cross-cutting files to every issue that names any file, which would make all of them
    overlap, so those count only where the issue names them itself.
    """
    predicted = predict_candidate_files(task.labels, task.body)
    return {path for path in predicted if path not in CROSS_CUTTING_FILES or f"`{path}`" in task.body}


def _file_set(number: int, files: set[str]) -> BranchFileSet:
    return BranchFileSet(issue_number=str(number), run_id=0, pr_number=None, branch_name="", files=frozenset(files))


def _overlapping(files: set[str], others: list[BranchFileSet], *, skip: set[int]) -> tuple[int, ...]:
    # check_file_overlap() reads a directory prefix on its candidate side only, so compare both ways.
    mine = [_file_set(0, files)]
    hits = {
        int(other.issue_number)
        for other in others
        if check_file_overlap(files, [other]) or check_file_overlap(set(other.files), mine)
    }
    return tuple(sorted(hits - skip))


def _split_dependencies(
    number: int, graph: DependencyGraph, open_issues: set[int], open_prs: set[int]
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """The issue's open dependencies as open issues, open PRs, and references that lead to neither."""
    pending = unsatisfied_dependencies(number, graph) or []
    issues = tuple(dep for dep in pending if dep in open_issues)
    prs = tuple(dep for dep in pending if dep in open_prs)
    return issues, prs, tuple(dep for dep in pending if dep not in open_issues and dep not in open_prs)


def _held_reason(
    number: int, task: Task, graph: DependencyGraph, unknown_deps: tuple[int, ...]
) -> tuple[str, WaitingKind | None]:
    """Why nobody can start the issue now and the kind of wait that is; ("", None) when nothing holds it."""
    if task.state == TaskState.ON_QA:
        return "awaiting QA", "progress"
    if is_epic(task.labels):
        return "an epic only groups other issues", "other"
    if is_on_hold(task.labels):
        return "on hold (agent:on-hold)", "hold"
    if external := graph.external_blockers(number):
        return f"blocked by {external[0]}", "blocked"
    if unknown_deps:
        return f"depends on #{unknown_deps[0]}, which could not be found", "blocked"
    if graph.relationships_unverified(number):
        return "its dependencies could not be read", "blocked"
    return "", None
