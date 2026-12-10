"""Dependency graph API router: DAG visualization, readiness, and chain queries."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING

from fastapi import APIRouter, HTTPException
from sqlalchemy.exc import SQLAlchemyError

from sova.adapters.base import TaskState
from sova.config.loader import load_config
from sova.dashboard.project import ActiveProject
from sova.dashboard.services.work_item_service import GraphConfigError as _ConfigError
from sova.dashboard.services.work_item_service import (
    load_dependency_graph,
    load_ranking_graph,
    next_task_exclusions,
    rank_graph_entries,
)
from sova.db.session import get_session
from sova.utils.logging import get_logger
from sova.work.pr_state import ComputedPRState
from sova.work.state import state_color, state_label

if TYPE_CHECKING:
    from sova.supervisor.dependency_graph import DependencyGraph

log = get_logger(component="dashboard.api.dependencies")

router = APIRouter(prefix="/dependencies", tags=["dependencies"])

# Simplified PR state strings for the graph API.  Mapped from ComputedPRState
# so internal enum names are not leaked to the frontend.
_PR_STATE_MAP: dict[str, str] = {
    ComputedPRState.APPROVED_CI_GREEN: "approved_ci_green",
    ComputedPRState.APPROVED: "approved_ci_green",
    ComputedPRState.CONFLICTED: "conflicted",
    ComputedPRState.CHANGES_REQUESTED: "changes_requested",
    ComputedPRState.SOVA_CHANGES: "changes_requested",
    ComputedPRState.REVIEW_ADDRESSED: "awaiting_review",
    ComputedPRState.CI_RUNNING: "ci_running",
    ComputedPRState.CI_FAILED: "ci_failed",
    ComputedPRState.AWAITING_REVIEW: "awaiting_review",
    # Not approved: /integrate-pr refuses while the bot's change request stands, so no Integrate action.
    ComputedPRState.AWAITING_BOT_REREVIEW: "awaiting_review",
    ComputedPRState.DRAFT: "draft",
}

# PR-state-aware actions for IN_REVIEW nodes.  Overrides _STATE_ACTIONS when
# a PR is linked and its state is known.  An action's "url" may contain an
# "{issue}" placeholder, substituted with the node's issue id when the graph
# is serialized (see DependencyGraph.to_dict in sova/supervisor/dependency_graph.py).
#
# "conflicted" routes to the same rebase endpoint used by the agents-page
# Rebase action (POST /work/issue/{issue}/rebase -> attempt_auto_rebase()),
# not to address-pr: that command addresses review findings and CI failures,
# it never resolves merge conflicts.
_PR_STATE_ACTIONS: dict[str, list[dict]] = {
    "approved_ci_green": [{"id": "integrate-pr", "label": "Integrate PR", "role": "integrate-pr"}],
    "conflicted": [{"id": "trigger-rebase", "label": "Rebase", "type": "api", "url": "/work/issue/{issue}/rebase"}],
    "changes_requested": [{"id": "address-pr", "label": "Address PR", "role": "address-pr"}],
    "ci_failed": [{"id": "address-pr", "label": "Fix CI", "role": "address-pr"}],
    "ci_running": [],
    "awaiting_review": [],
    "draft": [],
}


async def _build_graph(project_dir: Path, milestone: str = "") -> DependencyGraph:
    """Build a dependency graph from the project's adapter."""
    return await load_dependency_graph(project_dir, milestone)


async def _fetch_pr_map(project_dir: Path) -> dict[int, dict]:
    """Build {issue_number: pr_info} from *project_dir*'s open PRs.  Fail-open: returns {} on error."""
    from sova.work.pr_state import list_open_prs_with_state

    try:
        prs = await list_open_prs_with_state(project_dir)
    except (RuntimeError, OSError):
        log.warning("dependency_graph.pr_fetch_failed", exc_info=True)
        return {}

    result: dict[int, dict] = {}
    for pr in prs:
        for issue_num in pr.get("linked_issues") or []:
            # Multiple PRs per issue: keep the most recent (highest number)
            if issue_num not in result or pr["number"] > result[issue_num]["pr_number"]:
                computed = pr.get("computed_state", "")
                pr_state = _PR_STATE_MAP.get(computed, "awaiting_review")
                # Label and color both come from the raw computed state (not the collapsed pr_state above),
                # so a node's PR text and dot can never name two different states. With no computed state at
                # all, pr_state already fell back to awaiting_review, and the display follows that fallback
                # instead of showing "Unknown" beside a node that says awaiting review.
                display_state = computed or pr_state
                result[issue_num] = {
                    "pr_number": pr["number"],
                    "pr_url": pr.get("url", ""),
                    "pr_state": pr_state,
                    "pr_state_label": state_label(display_state),
                    "pr_state_color": state_color(display_state),
                }

    return result


def _parse_issue_int(raw: str | None) -> int | None:
    """Parse an issue string like '507', '#507', or None to an int."""
    if not raw:
        return None
    try:
        return int(str(raw).lstrip("#").strip())
    except (ValueError, TypeError):
        return None


async def _fetch_agent_map() -> dict[int, dict]:
    """Build {issue_number: agent_info} from running agents.  Fail-open.

    Takes no project: the agent pool is keyed by slug, not directory, and ``get_unified_agents()`` reads the request's
    slug (``/p/{slug}/`` on a hub, the default pool on a single-project server), as ``GET /agents/active`` does.
    """
    from sova.runs.lifecycle import get_unified_agents

    try:
        data = await get_unified_agents()
    except (RuntimeError, OSError):
        log.warning("dependency_graph.agent_fetch_failed", exc_info=True)
        return {}

    result: dict[int, dict] = {}
    for agent in data.get("agents", []):
        issue = _parse_issue_int(agent.get("issue"))
        if issue is None:
            continue
        run_id = agent.get("run_id", 0)
        if issue not in result or run_id > result[issue]["run_id"]:
            result[issue] = {
                "run_id": run_id,
                "role": agent.get("role", ""),
                "status": agent.get("status", "running"),
                "elapsed_seconds": agent.get("elapsed_seconds", 0),
            }
    return result


def _fetch_handoff_map(project_dir: Path) -> dict[int, dict]:
    """Build {issue_number: handoff_info} from *project_dir*'s pending handoffs.  Fail-open."""
    from sova.runs.handoff_store import get_all_handoffs

    try:
        handoffs = get_all_handoffs(project_dir)
    except (OSError, ValueError):
        log.warning("dependency_graph.handoff_fetch_failed", exc_info=True)
        return {}

    result: dict[int, dict] = {}
    for h in handoffs:
        if h.get("status") != "awaiting_action":
            continue
        issue = _parse_issue_int(h.get("issue"))
        if issue is None:
            continue
        actions = h.get("next_actions") or []
        next_action = actions[0].get("label", "") if actions else ""
        if issue not in result:
            result[issue] = {"next_action": next_action}
    return result


async def _fetch_last_run_map(project_dir: Path) -> dict[int, dict]:
    """Build {issue_number: last_run_info} from most recent terminal TaskRuns.  Fail-open."""
    try:
        from sqlalchemy import func, select

        from sova.core.state import TASK_RUN_TERMINAL
        from sova.db.models import TaskRun

        async with await get_session(project_dir=project_dir) as session:
            async with session.begin():
                subq = (
                    select(
                        TaskRun.issue_number,
                        func.max(TaskRun.id).label("max_id"),
                    )
                    .where(
                        TaskRun.status.in_(TASK_RUN_TERMINAL),
                        TaskRun.issue_number.isnot(None),
                        TaskRun.issue_number != "",
                    )
                    .group_by(TaskRun.issue_number)
                    .subquery()
                )
                stmt = select(TaskRun.issue_number, TaskRun.id, TaskRun.status).join(
                    subq,
                    (TaskRun.issue_number == subq.c.issue_number) & (TaskRun.id == subq.c.max_id),
                )
                rows = (await session.execute(stmt)).all()

        result: dict[int, dict] = {}
        for row in rows:
            issue = _parse_issue_int(row.issue_number)
            if issue is not None:
                result[issue] = {"run_id": row.id, "status": row.status}
        return result
    except (OSError, RuntimeError, SQLAlchemyError):
        log.warning("dependency_graph.last_run_fetch_failed", exc_info=True)
        return {}


def _state_display(state: str) -> dict[str, str]:
    """The label and color token the client renders for a tracker state, from ``sova.work.state``."""
    return {"state_label": state_label(state), "state_color": state_color(state)}


def _enrich_with_state_display(graph_dict: dict) -> None:
    """Add ``state_label``/``state_color`` to every node (the PR half arrives via ``_fetch_pr_map``)."""
    for node in graph_dict.get("nodes", []):
        node.update(_state_display(node.get("state", "")))


def _enrich_with_queue_position(graph_dict: dict, project_dir: str | Path) -> None:
    """Add ``queue_position`` (1-indexed) to nodes that appear in the task queue.

    Fail-open: config or iteration errors are silently swallowed so the graph
    response is still returned without queue data.
    """
    try:
        cfg = load_config(project_dir)
        queue = list(cfg.supervisor.task_queue)
    except Exception:  # noqa: BLE001 (queue enrichment is optional; graph renders without it)
        log.warning("dependency_graph.queue_config_load_failed", exc_info=True)
        return

    if not queue:
        return

    pos_map = {issue_num: idx + 1 for idx, issue_num in enumerate(queue)}
    for node in graph_dict.get("nodes", []):
        node_id = node.get("id")
        if node_id is None:
            log.warning("dependency_graph.node_missing_id", extra={"node": node})
            continue
        qp = pos_map.get(node_id)
        if qp is not None:
            node["queue_position"] = qp


@router.get(
    "/graph",
    responses={
        500: {"description": "Internal error"},
        503: {"description": "Project configuration unavailable"},
    },
)
async def get_graph(project_dir: ActiveProject, milestone: str = "") -> dict:
    """Build and return the full dependency graph.

    Optional ``milestone`` query param filters to issues in that milestone.
    Dependencies outside the milestone are still fetched individually.

    Nodes are post-enriched with ``queue_position`` (1-indexed) when the issue
    appears in the supervisor task queue.
    """
    try:
        graph, pr_map, agent_map, last_run_map = await asyncio.gather(
            _build_graph(project_dir, milestone),
            _fetch_pr_map(project_dir),
            _fetch_agent_map(),
            _fetch_last_run_map(project_dir),
        )
        handoff_map = _fetch_handoff_map(project_dir)
        result = graph.to_dict(
            pr_map=pr_map,
            pr_state_actions=_PR_STATE_ACTIONS,
            agent_map=agent_map,
            handoff_map=handoff_map,
            last_run_map=last_run_map,
            project_dir=project_dir,
        )
        _enrich_with_state_display(result)
        _enrich_with_queue_position(result, project_dir)
        return result
    except _ConfigError:
        log.error("Project config/adapter error for dependency graph", exc_info=True)
        raise HTTPException(status_code=503, detail="Project configuration unavailable")


@router.get(
    "/ready",
    responses={
        500: {"description": "Internal error"},
        503: {"description": "Project configuration unavailable"},
    },
)
async def get_ready(project_dir: ActiveProject, milestone: str = "") -> dict:
    """Return the issues an agent should pick up next, best first.

    Only `autonomous` issues in `triaged` or `researched` state with no running agent
    and no open PR, ordered by priority, then transitive unblock count, then milestone
    phase, then issue number (see `rank_next_tasks()`). Each entry carries `rank` and a
    machine-readable `why`. A failure is an error status, never an empty list: an empty
    list means there is nothing to do.

    With ``milestone`` (a number or a title, as ``gh issue list --milestone`` takes it) only
    the issues that fetch returned are listed: the graph records them, so no milestone string
    is compared here. Its out-of-milestone dependencies are loaded to classify blockers but
    never offered, and ``unblocks`` counts dependents within that milestone's subgraph. The
    graph is the build `/agents/next-tasks` and the work-items poll share, and the running-agent
    and open-PR exclusions come from `next_task_exclusions()`, the same source as `/agents/next-tasks`.
    """
    try:
        graph = await load_ranking_graph(project_dir, milestone)
        running, open_prs = await next_task_exclusions(project_dir)
        return {"ready": rank_graph_entries(graph, running=running, open_prs=open_prs)}
    except _ConfigError:
        log.error("Project config/adapter error for ready tasks", exc_info=True)
        raise HTTPException(status_code=503, detail="Project configuration unavailable")


@router.get(
    "/chain/{issue_number}",
    responses={
        404: {"description": "Issue not found in graph"},
        500: {"description": "Internal error"},
        503: {"description": "Project configuration unavailable"},
    },
)
async def get_chain(issue_number: int, project_dir: ActiveProject, milestone: str = "") -> dict:
    """Return the transitive dependency chain for a specific issue."""
    try:
        graph = await _build_graph(project_dir, milestone)
    except _ConfigError:
        log.error("Project config/adapter error for chain #%d", issue_number, exc_info=True)
        raise HTTPException(status_code=503, detail="Project configuration unavailable")

    if not graph.has_task(issue_number):
        raise HTTPException(status_code=404, detail=f"Issue #{issue_number} not found in graph")

    chain = graph.get_chain(issue_number)
    chain_tasks = []
    for tid in chain:
        task = graph.get_task(tid)
        if task:
            chain_tasks.append(
                {
                    "id": tid,
                    "title": task.title,
                    "state": task.state.value,
                    **_state_display(task.state.value),
                    "done": task.state == TaskState.DONE,
                }
            )
    return {"issue": issue_number, "chain": chain_tasks}
