"""Work API: unified active tasks and run history."""

from __future__ import annotations

import asyncio
from datetime import datetime
from pathlib import Path as PathType
from typing import Annotated, Literal, NotRequired, TypedDict

from fastapi import APIRouter, HTTPException, Path, Query
from pydantic import BaseModel, Field
from sqlalchemy.exc import SQLAlchemyError

from sova.config.db_loader import set_issue_hidden
from sova.dashboard.project import ActiveProject
from sova.dashboard.services import (
    action_registry,
    finding_decisions,
    rebase_outcome,
    work_board_service,
    work_history_service,
    work_service,
)
from sova.dashboard.services.work_history_service import GroupedWorkHistoryResponse
from sova.dashboard.services.work_item_service import GraphConfigError
from sova.dashboard.services.work_service import WorkHistoryResponse
from sova.db.limits import LIST_LIMIT_DEFAULT
from sova.db.session import get_session
from sova.utils.logging import get_logger

log = get_logger(component="dashboard.api.work")

router = APIRouter(prefix="/work", tags=["work"])

_IssueNumber = Annotated[int, Path(gt=0)]


@router.get("/active")
async def get_active(project_dir: ActiveProject) -> dict:
    """Get non-terminal task runs with step progress."""
    async with await get_session() as session:
        async with session.begin():
            items = await work_service.get_active_work(session, project_dir, limit=LIST_LIMIT_DEFAULT)
        return {"tasks": items}


@router.get("/active-grouped")
async def get_active_grouped(project_dir: ActiveProject) -> dict:
    """Get non-terminal runs grouped by issue (latest run per issue + previous)."""
    async with await get_session() as session:
        async with session.begin():
            groups = await work_service.get_active_work_grouped(session, project_dir)
        return {"issues": groups}


@router.get("/history")
async def get_history(
    project_dir: ActiveProject,
    status: str | None = None,
    role: str | None = None,
    action: str | None = None,
    number: str | None = None,
    since: datetime | None = None,
    until: datetime | None = None,
    limit: int = 25,
    offset: int = 0,
    group: Literal["issue"] | None = None,
) -> WorkHistoryResponse | GroupedWorkHistoryResponse:
    """Finished runs, newest first by start time, with the filtered count, cost and failed count.

    ``group=issue`` pages over issues instead (a PR when a run has no issue): each group carries its matching runs,
    its state and its title, and the response a ``summary`` over every matching group (see
    ``work_history_service.get_grouped_history``). Without it the response is the plain list of runs.

    ``since`` and ``until`` are ISO 8601 timestamps the browser computes from the user's local dates (``since``
    inclusive, ``until`` exclusive), so the server needs no time zone.
    """
    if group == "issue":
        async with await get_session() as session, session.begin():
            payload = await work_history_service.get_grouped_history(
                session,
                status=status,
                role=role,
                action=action,
                number=number,
                since=since,
                until=until,
                limit=limit,
                offset=offset,
            )
        # Titles may need a tracker round trip: resolved after the transaction closed, never inside it.
        return await work_history_service.attach_titles(project_dir, payload)
    async with await get_session() as session, session.begin():
        return await work_service.get_work_history(
            session,
            status=status,
            role=role,
            action=action,
            number=number,
            since=since,
            until=until,
            limit=limit,
            offset=offset,
        )


@router.get("/summary")
async def get_summary() -> dict:
    """Get aggregate counts for overview cards."""
    async with await get_session() as session:
        async with session.begin():
            summary = await work_service.get_work_summary(session)
        return summary


@router.get("/issue/{issue_number}")
async def get_issue_runs(issue_number: str) -> dict:
    """Get the issue's runs, newest first, at most ``LIST_LIMIT_DEFAULT``."""
    async with await get_session() as session:
        async with session.begin():
            runs = await work_service.get_runs_for_issue(session, issue_number, limit=LIST_LIMIT_DEFAULT)
        return {"runs": runs}


@router.get(
    "/board",
    responses={
        500: {"description": "Internal error"},
        503: {"description": "Project configuration unavailable"},
    },
)
async def get_board(project_dir: ActiveProject, milestone: str = "", owner: Literal["all", "mine"] = "all") -> dict:
    """Every issue in exactly one of the payload's ``columns`` (``work_board_service.build_board()``).

    Declared before ``/work/{run_id}`` so ``board`` is not parsed as a run id. ``milestone`` limits the
    ranking behind ``up_next`` only. A failure is an error status, never an empty board. Answered from the last
    board built for this project, milestone and owner (``snapshot`` gives its age and whether its latest rebuild
    failed); only the first request for a key waits for a build. A rebuild runs in the background and a changed
    board reaches the sockets as ``work_items_changed``.
    """
    try:
        snapshot = await work_board_service.get_board_snapshot(project_dir, milestone, owner=owner)
        return work_board_service.board_response(snapshot)
    except GraphConfigError:
        log.error("work.board_config_unavailable", exc_info=True)
        raise HTTPException(status_code=503, detail="Project configuration unavailable")


@router.get(
    "/search",
    responses={
        500: {"description": "Internal error"},
        503: {"description": "Project configuration unavailable"},
    },
)
async def search_issues(project_dir: ActiveProject, q: Annotated[str, Query(max_length=200)] = "") -> dict:
    """Open issues matching ``q`` by Jira key, number or title, with exact identifiers ranked first.

    Declared before ``/work/{run_id}`` so ``search`` is not parsed as a run id.
    """
    try:
        return await work_board_service.search_issues(project_dir, q)
    except GraphConfigError:
        log.error("work.search_config_unavailable", exc_info=True)
        raise HTTPException(status_code=503, detail="Project configuration unavailable")


@router.post("/hidden/{number}", responses={503: {"description": "Failed to save hidden issues"}})
async def hide_issue(number: _IssueNumber, project_dir: ActiveProject) -> dict:
    """Leave an issue out of Up next. Idempotent; changes no label, tracker state, queue entry or decision."""
    return await _set_hidden(project_dir, number, hidden=True)


@router.delete("/hidden/{number}", responses={503: {"description": "Failed to save hidden issues"}})
async def unhide_issue(number: _IssueNumber, project_dir: ActiveProject) -> dict:
    """Let a hidden issue back into Up next. Idempotent: an issue that is not hidden is a success."""
    return await _set_hidden(project_dir, number, hidden=False)


async def _set_hidden(project_dir: PathType, number: int, *, hidden: bool) -> dict:
    try:
        saved = await set_issue_hidden(project_dir, number, hidden=hidden)
    except (OSError, SQLAlchemyError) as exc:
        log.error("work.hidden_issues_save_failed", issue=number, hidden=hidden, exc_info=True)
        raise HTTPException(status_code=503, detail="Failed to save hidden issues") from exc
    # The other tabs keep their board until the rebuild lands; this one reloads next, so it waits (bounded by
    # WRITER_WAIT_SECONDS) for it. The write is saved, so a failed refresh is logged, never answered as an error.
    try:
        work_board_service.refresh_board_snapshots(project_dir)
        await work_board_service.board_rebuilds_settled(project_dir)
    except Exception:  # noqa: BLE001 (the write succeeded; the board catches up on its rebuild cadence)
        log.warning("work.hidden_board_refresh_failed", issue=number, exc_info=True)
    return {"hidden": saved}


@router.get("/actions")
async def get_actions(project_dir: ActiveProject) -> dict:
    """The dashboard actions still running and the recent results, for each card's status line.

    Declared before ``/work/{run_id}`` so ``actions`` is not parsed as a run id.
    """
    return {"actions": action_registry.list_actions(project_dir)}


@router.delete("/actions/{action_id}", responses={404: {"description": "No finished action with this id"}})
async def dismiss_action(action_id: str, project_dir: ActiveProject) -> dict:
    """Dismiss a finished action's result (an error stays on its card until this)."""
    if not await action_registry.dismiss(project_dir, action_id):
        raise HTTPException(status_code=404, detail="No finished action with this id")
    return {"dismissed": action_id}


@router.get("/{run_id}", responses={404: {"description": "Run not found"}})
async def get_detail(run_id: int, project_dir: ActiveProject) -> dict:
    """Get a single run with step details and pipeline progress."""
    async with await get_session() as session:
        async with session.begin():
            detail = await work_service.get_work_detail(session, run_id, project_dir)
        if detail is None:
            raise HTTPException(status_code=404, detail="Run not found")
        return detail


# A background rebase must outlive the request that started it: the event loop keeps only weak references.
_rebase_tasks: set[asyncio.Task[None]] = set()


class RebaseStartResponse(TypedDict):
    """``action_id`` of the rebase just started, or the ``action`` already ``running`` for the same card."""

    status: Literal["started", "running"]
    action_id: NotRequired[str]
    action: NotRequired[dict]


@router.post(
    "/issue/{issue_number}/rebase",
    status_code=202,
    responses={503: {"description": "No project is configured for this dashboard"}},
)
async def trigger_rebase(issue_number: _IssueNumber, project_dir: ActiveProject) -> RebaseStartResponse:
    """Start an auto-rebase of the PR linked to an issue, in the background, and answer at once.

    Conflict resolution can take minutes, so the request returns the action's id and the card follows the
    action through ``GET /work/actions``. A second click while one runs gets the running action back.
    """
    return await _start_rebase(project_dir, issue=issue_number)


@router.post(
    "/pr/{pr_number}/rebase",
    status_code=202,
    responses={503: {"description": "No project is configured for this dashboard"}},
)
async def trigger_pr_rebase(pr_number: _IssueNumber, project_dir: ActiveProject) -> RebaseStartResponse:
    """``trigger_rebase()`` for a PR that links no issue."""
    return await _start_rebase(project_dir, pr=pr_number)


async def _start_rebase(
    project_dir: PathType, *, issue: int | None = None, pr: int | None = None
) -> RebaseStartResponse:
    # The request's project goes to the background task: it must not fall back to the global database or the cwd.
    running = action_registry.running_action(project_dir, "rebase", issue, pr)
    if running is not None:
        return {"status": "running", "action": running}
    action_id = await action_registry.begin(project_dir, kind="rebase", label="Rebasing", issue=issue, pr=pr)
    task = asyncio.create_task(_run_rebase(issue, pr, project_dir, action_id))
    _rebase_tasks.add(task)
    task.add_done_callback(_rebase_tasks.discard)
    return {"status": "started", "action_id": action_id}


async def _run_rebase(issue: int | None, pr: int | None, project_dir: PathType, action_id: str) -> None:
    """Run the rebase, record its outcome, and drop the caches it made stale so the card shows the new state.

    The card's line says why a failure happened and carries the action that fixes it (``rebase_outcome``).
    """
    from sova.dashboard.services.work_refresh_service import invalidate_work_item_caches
    from sova.db.session import get_session_factory
    from sova.supervisor.rebase import attempt_auto_rebase

    try:
        session_factory = await get_session_factory(project_dir)
        result = await attempt_auto_rebase(issue, project_dir, session_factory, pr_number=pr, retry_failed=True)
    except Exception:  # noqa: BLE001 (background task: the failure is recorded on the card, never lost)
        log.error("work.rebase_failed", issue=issue, pr=pr, exc_info=True)
        outcome = rebase_outcome.describe_rebase_crash(issue, pr_number=pr)
        await action_registry.finish(project_dir, action_id, ok=False, message=outcome.message, fix=outcome.fix)
        return
    outcome = rebase_outcome.describe_rebase_result(result, issue_number=issue, pr_number=pr)
    invalidate_work_item_caches(project_dir, result.get("pr_number") or pr)
    await action_registry.finish(project_dir, action_id, ok=outcome.ok, message=outcome.message, fix=outcome.fix)


class FindingDecisionRequest(BaseModel):
    """The operator's decision on one waiting finding of a card (``waiting_findings`` on the board)."""

    ref: str = Field(min_length=1, max_length=200)
    version: str = Field(min_length=1, max_length=64)
    decision: Literal["accept", "answer"]
    # The service words the length refusal; this bound only keeps an oversized body out.
    text: str = Field(default="", max_length=20_000)
    rerun: bool = False
    issue: int | None = Field(default=None, gt=0)


class FindingDecisionResponse(BaseModel):
    message: str
    run_id: int | None


@router.post(
    "/pr/{pr_number}/decision",
    responses={
        409: {"description": "The finding cannot be decided now; nothing was posted"},
        502: {"description": "GitHub refused a read or a write, or the rerun did not start"},
        503: {"description": "No project is configured for this dashboard"},
    },
)
async def decide_finding(
    pr_number: _IssueNumber, req: FindingDecisionRequest, project_dir: ActiveProject
) -> FindingDecisionResponse:
    """Accept a finding an address cycle left for the operator, or answer it and start the run that acts on it.

    ``finding_decisions.decide()`` does the work, for this route and the ``answer_finding`` conversation action alike.
    """
    accept = req.decision == "accept"
    decision = finding_decisions.Decision(
        pr_number=pr_number,
        ref=req.ref,
        accept=accept,
        text=req.text,
        rerun=req.rerun and not accept,
        version=req.version,
        issue=None if req.issue is None else str(req.issue),
    )
    label = "Accepting the finding" if accept else "Posting your answer"
    async with action_registry.tracked_action(
        project_dir, kind="decision", label=label, issue=req.issue, pr=pr_number
    ) as action:
        try:
            result = await finding_decisions.decide(project_dir, decision)
        except finding_decisions.DecisionFailed as exc:
            raise HTTPException(status_code=502, detail=exc.user_message) from exc
        except finding_decisions.DecisionRefused as exc:
            raise HTTPException(status_code=409, detail=exc.user_message) from exc
        action.message = result.message
    return FindingDecisionResponse(message=result.message, run_id=result.run_id)


class MarkFailedRequest(BaseModel):
    reason: str = "Manually abandoned"


@router.post("/{run_id}/mark-failed", responses={404: {"description": "Run not found"}})
async def mark_failed(run_id: int, req: MarkFailedRequest | None = None) -> dict:
    """Mark a non-terminal run as failed and kill the agent process.

    A run already terminal answers 200 with an ``error`` key (``run_detail.html`` reports it).
    """
    from sova.dashboard.services import run_service
    from sova.runs import lifecycle as agent_lifecycle

    await agent_lifecycle.stop_agent(run_id=run_id)

    reason = (req or MarkFailedRequest()).reason
    async with await get_session() as session:
        async with session.begin():
            result = await run_service.mark_run_failed(session, run_id, reason)
        if result is None:
            raise HTTPException(status_code=404, detail="Run not found")
        return result
