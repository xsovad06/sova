"""Issues API router: changes to one tracker issue (its priority, its assignee and its labels)."""

from __future__ import annotations

import pathlib
from typing import TYPE_CHECKING, Annotated

from fastapi import APIRouter, HTTPException, Path
from pydantic import BaseModel, StringConstraints
from sqlalchemy.exc import SQLAlchemyError

from sova.adapters.base import AdapterError, IssueChangeRefusedError
from sova.adapters.priority import Priority
from sova.config.loader import load_config
from sova.dashboard.project import ActiveProject
from sova.supervisor.labels import labels_replaced_by
from sova.utils.formatting import normalize_issue_key
from sova.utils.logging import get_logger

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from sova.adapters.base import TaskAdapter

log = get_logger(component="dashboard.api.issues")

router = APIRouter(prefix="/issues", tags=["issues"])


class PriorityRequest(BaseModel):
    priority: Priority


class AssigneeRequest(BaseModel):
    assignee: Annotated[str, StringConstraints(strip_whitespace=True, max_length=255)]


class AssigneeResponse(BaseModel):
    issue: int
    assignee: str


class LabelRequest(BaseModel):
    label: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=255)]
    present: bool


class LabelResponse(BaseModel):
    issue: int
    added: list[str]
    removed: list[str]


def _invalidate_ranking_caches(project_dir: pathlib.Path, adapter: TaskAdapter) -> None:
    """Drop every cache the next board request would rank from, so it sees the change.

    The board snapshots are keyed by the request's project (``get_board``), so the refresh here and the writer's wait
    in ``_change_issue`` name the same project.
    """
    from sova.dashboard.services.queue_service import invalidate_queue_cache
    from sova.dashboard.services.work_board_service import forget_done_assignees, refresh_board_snapshots
    from sova.dashboard.services.work_item_service import forget_graph
    from sova.supervisor.dependency_graph import invalidate_graph_cache

    invalidate_graph_cache(getattr(adapter, "repo", "") or getattr(adapter, "project_key", "") or "")
    invalidate_queue_cache(project_dir)
    # forget_graph() resolves the project itself, so the board and every other caller share the one entry it drops.
    forget_graph(project_dir)
    forget_done_assignees()
    # The boards keep answering from before the change until their rebuild (on a fresh graph) lands.
    refresh_board_snapshots(project_dir)


def _refresh_after_failed_change(project_dir: pathlib.Path, adapter: TaskAdapter, number: int, field: str) -> None:
    try:
        _invalidate_ranking_caches(project_dir, adapter)
    except Exception:  # noqa: BLE001 (the write's own error is the answer)
        log.warning("issues.change_board_refresh_failed", issue=number, field=field, exc_info=True)


async def _change_issue(
    project_dir: pathlib.Path, number: int, field: str, value: str, write: Callable[[TaskAdapter], Awaitable[None]]
) -> None:
    """Run one tracker *write* on an issue, then rebuild the boards that show it; *field* names it in logs and errors.

    A value the tracker cannot take is a 400 with the adapter's own message, any other tracker failure a 502. The
    adapter is built for this request, so any client it opened is closed on every exit path.
    """
    from sova.adapters import close_adapter, create_adapter

    try:
        adapter = create_adapter(load_config(project_dir))
    except (ValueError, KeyError, OSError, SQLAlchemyError):
        log.error("issues.change_config_unavailable", issue=number, field=field, exc_info=True)
        raise HTTPException(status_code=503, detail="Project configuration unavailable")

    try:
        try:
            await write(adapter)
        except Exception:
            # A failed write can still have changed the issue, so the boards must read it again.
            _refresh_after_failed_change(project_dir, adapter, number, field)
            raise
    except IssueChangeRefusedError as exc:
        log.info("issues.change_refused", issue=number, field=field, value=value, error=exc.user_message)
        raise HTTPException(status_code=400, detail=exc.user_message)
    except (AdapterError, RuntimeError, OSError) as exc:
        log.error("issues.change_failed", issue=number, field=field, value=value, exc_info=True)
        raise HTTPException(status_code=502, detail=f"Failed to update the issue {field}") from exc
    finally:
        await close_adapter(adapter)

    # The tracker has the new value, so a failed refresh or wait is logged, never answered as an error.
    try:
        _invalidate_ranking_caches(project_dir, adapter)
        from sova.dashboard.services.work_board_service import board_rebuilds_settled

        # This client reloads its board next: it waits (bounded) for the rebuild, every other tab keeps its board.
        await board_rebuilds_settled(project_dir)
    except Exception:  # noqa: BLE001 (the write succeeded; the board catches up on its rebuild cadence)
        log.warning("issues.change_board_refresh_failed", issue=number, field=field, exc_info=True)


@router.put(
    "/{number}/priority",
    responses={
        400: {"description": "The tracker has no such priority level; the issue is unchanged"},
        502: {"description": "The tracker rejected or failed the update"},
        503: {"description": "Project configuration unavailable"},
    },
)
async def set_priority(project_dir: ActiveProject, number: Annotated[int, Path(gt=0)], body: PriorityRequest) -> dict:
    """Set an issue's priority to one level of the ``priority:`` taxonomy, replacing its current one.

    GitHub ends with exactly one ``priority:`` label, the target added before the stale ones are removed. Jira
    sets its native priority field to the project's own name for the level, and answers 400 when it has none.
    """
    await _change_issue(
        project_dir,
        number,
        "priority",
        body.priority.value,
        lambda adapter: adapter.set_priority(str(number), body.priority),
    )
    return {"issue": number, "priority": body.priority.value}


@router.put(
    "/{number}/assignee",
    responses={
        400: {"description": "The tracker cannot assign this person"},
        502: {"description": "The tracker rejected or failed the update"},
        503: {"description": "Project configuration unavailable"},
    },
)
async def set_assignee(
    project_dir: ActiveProject, number: Annotated[int, Path(gt=0)], body: AssigneeRequest
) -> AssigneeResponse:
    """Make one person an issue's only assignee, or clear its assignees with an empty name.

    The name is spelled as the board shows it: a GitHub login, or a Jira display name.
    """
    await _change_issue(
        project_dir,
        number,
        "assignee",
        body.assignee,
        lambda adapter: adapter.set_assignee(str(number), body.assignee),
    )
    return AssigneeResponse(issue=number, assignee=body.assignee)


@router.put(
    "/{number}/labels",
    responses={
        400: {"description": "The tracker has no such label, or it is a priority label"},
        502: {"description": "The tracker rejected or failed the update"},
        503: {"description": "Project configuration unavailable"},
    },
)
async def set_label(
    project_dir: ActiveProject, number: Annotated[int, Path(gt=0)], body: LabelRequest
) -> LabelResponse:
    """Add one label to an issue, or remove it; every other label stays.

    Adding ``agent:ready``, ``agent:interactive-recommended`` or ``agent:human-only`` removes the other two, so
    ``removed`` can name labels the issue did not carry.
    """
    if Priority.has_label([body.label]):
        raise HTTPException(status_code=400, detail="Set a priority label through the priority field")
    added = [body.label] if body.present else []
    removed = labels_replaced_by(body.label) if body.present else [body.label]
    await _change_issue(
        project_dir,
        number,
        "labels",
        f"{'+' if body.present else '-'}{body.label}",
        lambda adapter: adapter.change_labels(str(number), add=added, remove=removed),
    )
    return LabelResponse(issue=number, added=added, removed=removed)


@router.get(
    "/explain",
    responses={
        400: {"description": "Neither or both of issue and run_id were given, or the run has no issue"},
        404: {"description": "No run has that id"},
    },
)
async def explain_issue(project_dir: ActiveProject, issue: str | None = None, run_id: int | None = None) -> dict:
    """What SOVA knows about one issue (the read behind the ``sova_explain_issue`` MCP tool). Read-only."""
    from sova.dashboard.services.mcp_service import ExplainRequestError, RunNotFoundError
    from sova.dashboard.services.mcp_service import explain_issue as explain

    try:
        cleaned = normalize_issue_key(issue) if issue is not None else None
    except ValueError as e:
        raise HTTPException(status_code=400, detail="issue must be an issue number or key") from e
    try:
        return await explain(cleaned, run_id, project_dir)
    except RunNotFoundError as e:
        raise HTTPException(status_code=404, detail=e.user_message) from e
    except ExplainRequestError as e:
        raise HTTPException(status_code=400, detail=e.user_message) from e
