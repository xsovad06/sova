"""Handoff API: read, execute, and clear agent handoff actions."""

from __future__ import annotations

from typing import Annotated, Self

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field, model_validator

from sova.dashboard.services import handoff_snapshot
from sova.ipc.handoff import UnreadableHandoffError, normalize_issue
from sova.runs import handoff_store
from sova.runs.handoff_store import HandoffResponse

router = APIRouter(prefix="/handoff")


class ExecuteActionRequest(BaseModel):
    action_id: str
    issue: str | None = None


class ClearHandoffRequest(BaseModel):
    issue: str | None = None
    pr_number: Annotated[int, Field(gt=0, strict=True)] | None = None

    @model_validator(mode="after")
    def _one_target(self) -> Self:
        if self.pr_number is not None and normalize_issue(self.issue):
            raise ValueError("Give an issue or a PR number, not both")
        return self


@router.get("")
async def get_handoff(issue: Annotated[str | None, Query()] = None) -> HandoffResponse:
    """Get active handoff files, optionally filtered by issue.

    The project-wide read (no ``issue``) answers from the last build and rebuilds in the background when it is
    older than the snapshot TTL, because the synthesized handoff can wait on GitHub; a write here invalidates it.
    A read for one issue is always built on the spot.
    """
    if issue is not None:
        return await handoff_store.read_handoff(issue)
    return await handoff_snapshot.get_handoff_snapshot()


_OUTCOME_STATUS = {
    handoff_store.ActionOutcome.NOT_FOUND: 404,
    handoff_store.ActionOutcome.REFUSED: 409,
    handoff_store.ActionOutcome.INVALID_INPUT: 400,
    handoff_store.ActionOutcome.UNSUPPORTED: 400,
    handoff_store.ActionOutcome.FAILED: 500,
}


@router.post(
    "/execute",
    responses={
        404: {"description": "No active handoff or action not found"},
        409: {"description": "The start was refused; the handoff stays pending"},
        400: {"description": "Unsupported execution type, or a command or argument the dashboard does not accept"},
        500: {"description": "The run record or spawn failed; the handoff stays pending"},
    },
)
async def execute_handoff_action(req: ExecuteActionRequest) -> dict:
    """Execute a specific action from a pending handoff (see ``handoff_store.execute_action()``)."""
    result = await handoff_store.execute_action(req.action_id, req.issue)
    if result.outcome is not handoff_store.ActionOutcome.STARTED:
        raise HTTPException(status_code=_OUTCOME_STATUS[result.outcome], detail=result.detail)
    return result.payload


@router.post("/clear", responses={409: {"description": "The PR's handoff file is unreadable and was kept"}})
async def clear_handoff(req: ClearHandoffRequest | None = None) -> dict:
    """Archive and clear handoff file(s).

    With {"issue": "N"}: clears only that issue's handoff. With {"pr_number": N}: clears only the handoff of that PR
    that names no issue. Both at once is a 422.
    Without a body, or with a body that has neither key: clears all handoffs. A key that is present but empty (an
    ``issue`` of ``null``, ``""`` or ``"#"``, a ``pr_number`` of ``null``) clears nothing, so a client that computed
    no target cannot wipe them all.
    """
    if req is None or not req.model_fields_set & {"issue", "pr_number"}:
        cleared = handoff_store.clear_all_handoffs()
    else:
        try:
            cleared = handoff_store.clear_handoff(issue=req.issue, pr_number=req.pr_number)
        except UnreadableHandoffError as exc:
            raise HTTPException(status_code=409, detail="The PR's handoff file is unreadable and was kept") from exc
    handoff_snapshot.invalidate_handoff_snapshot()
    return {"cleared": cleared}
