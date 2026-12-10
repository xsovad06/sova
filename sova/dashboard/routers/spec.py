"""Spec API router: read, approve, revise, skip, reject specs."""

from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, model_validator

from sova.adapters.base import AdapterError, TaskAdapter, TaskState
from sova.config.loader import load_config
from sova.core import spec_utils
from sova.dashboard.config_errors import load_config_or_http
from sova.dashboard.project import ActiveProject
from sova.dashboard.services import spec_service
from sova.runs import approval as agent_approval
from sova.runs import handoff_store
from sova.runs import lifecycle as agent_lifecycle
from sova.utils.logging import get_logger

log = get_logger(component="dashboard.api.spec")

router = APIRouter(prefix="/spec", tags=["spec"])

# One lock per issue keeps /revise's tracker move, researcher start and rollback ordered, so a second request that
# overlaps the first cannot restore a state the first one's researcher now owns. It is not ``pa._lock``: that guards
# the launch slots and is held only inside ``start_agent()``, never across the tracker writes around it.
_revise_locks: dict[str, asyncio.Lock] = {}


def _tracker(event: str, project_dir: Path) -> TaskAdapter:
    """The project's tracker adapter. A config that cannot be loaded answers by its one mapping."""
    from sova.adapters import create_adapter

    return create_adapter(load_config_or_http(lambda: load_config(project_dir), event=event))


async def _transition_issue(issue_number: str, state: TaskState, *, project_dir: Path) -> None:
    """Move the issue to *state* on the tracker before an agent starts on it.

    /approve and /skip move it to RESEARCHED so the developer Gate 3 check passes; /revise moves it back to
    TRIAGED, the only state the researcher accepts. A config that cannot be loaded answers by its one mapping
    (``load_config_or_http()``). A failed tracker write is a 502 with a fixed detail, so no agent is started on an
    issue the tracker shows in the wrong state.
    """
    try:
        await _tracker("spec.transition_config_error", project_dir).transition_state(issue_number, state)
    except (AdapterError, RuntimeError, OSError) as exc:
        log.warning("spec.transition_failed", issue=issue_number, state=str(state), exc_info=True)
        raise HTTPException(
            status_code=502, detail=f"Failed to transition issue #{issue_number} to {state.name}"
        ) from exc
    log.info("spec.transition", issue=issue_number, state=str(state))


async def _issue_state(issue_number: str, *, project_dir: Path) -> TaskState:
    """The issue's tracker state; a failed read is a 502 with a fixed detail, as a failed write is."""
    try:
        return await _tracker("spec.transition_config_error", project_dir).get_state(issue_number)
    except (AdapterError, RuntimeError, OSError) as exc:
        log.warning("spec.state_read_failed", issue=issue_number, exc_info=True)
        raise HTTPException(status_code=502, detail=f"Failed to read the state of issue #{issue_number}") from exc


async def _restore_state(issue_number: str, state: TaskState, *, project_dir: Path) -> None:
    """Undo /revise's move to TRIAGED after a failed start. A failure is logged, never raised over the start's.

    Only a state still TRIAGED is put back: one that moved on meanwhile (a running agent advanced it) is that
    agent's and stays.
    """
    try:
        current = await _issue_state(issue_number, project_dir=project_dir)
        if current != TaskState.TRIAGED:
            log.warning("spec.revise.restore_skipped", issue=issue_number, state=str(current))
            return
        await _transition_issue(issue_number, state, project_dir=project_dir)
    except HTTPException:
        log.error("spec.revise.restore_failed", issue=issue_number, state=str(state), exc_info=True)


class ApproveRequest(BaseModel):
    answers: dict[str, str] = {}
    # How many Open Questions the page showed: a spec edited since then fails the approval instead of
    # writing answers to the wrong questions. Required with answers, since they are matched by position.
    question_count: int | None = None

    @model_validator(mode="after")
    def _answers_need_question_count(self) -> ApproveRequest:
        if self.answers and self.question_count is None:
            raise ValueError("question_count is required with answers: send how many questions the page showed")
        return self


_ANSWER_WRITE_ERRORS: dict[spec_service.AnswerWrite, tuple[int, str]] = {
    spec_service.AnswerWrite.NO_SPEC: (404, "No spec file found for this issue"),
    spec_service.AnswerWrite.NO_QUESTIONS: (409, "The spec has no Open Questions to answer: reload the page"),
    spec_service.AnswerWrite.COUNT_CHANGED: (
        409,
        "The spec's questions changed since the page loaded: reload it and answer again",
    ),
    spec_service.AnswerWrite.READ_FAILED: (503, "Failed to read the spec file"),
    spec_service.AnswerWrite.WRITE_FAILED: (503, "Failed to write the answers into the spec file"),
}


# Read endpoints -----------------------------------------------------------


@router.get("/pending")
async def list_pending(project_dir: ActiveProject) -> dict:
    """List all draft specs awaiting approval."""
    specs = spec_service.list_pending_specs(project_dir)
    return {"specs": specs}


@router.get("/all")
async def list_all(project_dir: ActiveProject) -> dict:
    """List all specs (draft, approved, rejected)."""
    specs = spec_service.list_all_specs(project_dir)
    return {"specs": specs}


@router.get("/{issue_number}", responses={404: {"description": "No spec found for this issue"}})
async def get_spec(issue_number: str, project_dir: ActiveProject) -> dict:
    """Get the spec for a specific issue."""
    spec = spec_utils.read_spec(issue_number, project_dir)
    if spec is None:
        raise HTTPException(status_code=404, detail=f"No spec found for issue #{issue_number}")
    spec["drift"] = await spec_service.spec_drift(
        spec.get("raw_content") or "", spec.get("status") or "draft", project_dir=project_dir, issue_number=issue_number
    )
    return spec


# Action endpoints ---------------------------------------------------------


@router.post(
    "/{issue_number}/approve",
    responses={
        404: {"description": "Spec not found or not in draft state"},
        409: {"description": "The answers no longer fit the spec's questions, or the developer could not start"},
        503: {"description": "The answers could not be written into the spec file"},
    },
)
async def approve_spec(issue_number: str, project_dir: ActiveProject, req: ApproveRequest | None = None) -> dict:
    """Approve a spec and resume pipeline (spawns developer agent).

    Answers are written before the spec is marked approved: an answer that cannot be written fails the request
    and leaves the spec a draft, so the user can retry from the same page.
    """
    if req and (req.answers or req.question_count is not None):
        # A page that showed no questions sends no answers but still its count: a question added since is a conflict.
        written = spec_service.write_answers(issue_number, req.answers, project_dir, question_count=req.question_count)
        page_showed_no_questions = not req.answers and req.question_count == 0
        if written is spec_service.AnswerWrite.NO_QUESTIONS and page_showed_no_questions:
            written = spec_service.AnswerWrite.WRITTEN
        if written is not spec_service.AnswerWrite.WRITTEN:
            status_code, detail = _ANSWER_WRITE_ERRORS[written]
            log.warning("spec.approve.answers_not_written", issue=issue_number, result=str(written))
            raise HTTPException(status_code=status_code, detail=detail)

    result = spec_service.approve_spec(issue_number, project_dir)
    if "error" in result:
        raise HTTPException(status_code=404, detail=result["error"])

    # Transition the researcher's TaskRun from awaiting_approval to done
    updated_run_id = await agent_approval.complete_awaiting_approval_by_issue(
        issue_number, "done", project_dir=project_dir
    )
    if updated_run_id:
        log.info("spec.approve.taskrun_completed", issue=issue_number, run_id=updated_run_id)

    await _transition_issue(issue_number, TaskState.RESEARCHED, project_dir=project_dir)

    # Spawn developer agent, then clear handoff only on success
    agent_result = await agent_lifecycle.start_agent(issue_number, role="developer", autonomous=False)
    if isinstance(agent_result, dict) and ("error" in agent_result or agent_result.get("status") == "error"):
        detail = agent_result.get("detail") or agent_result.get("error") or "Agent start failed"
        raise HTTPException(status_code=409, detail=detail)
    handoff_store.clear_handoff(project_dir=project_dir, issue=issue_number)
    result["agent"] = agent_result
    return result


@router.post(
    "/{issue_number}/revise",
    responses={
        409: {"description": "The researcher could not be started"},
        502: {"description": "The tracker state could not be read or changed"},
    },
)
async def revise_spec(issue_number: str, project_dir: ActiveProject) -> dict:
    """Re-run spec generation. Respawns researcher to run /spec from scratch.

    A spec awaiting review belongs to a RESEARCHED issue (the researcher moves it there once the spec is drafted),
    and the researcher accepts only TRIAGED ones, so sending a spec back moves the issue to TRIAGED first. A start
    that fails puts back the state the issue had, which is not always RESEARCHED: an approved spec's issue can be
    in progress. No ``force``: it would also skip the memory, network and duplicate-run checks, so a double click
    could start two researchers on one issue.
    """
    async with _revise_locks.setdefault(issue_number, asyncio.Lock()):
        # Read the tracker first: a failed read is a 502 that leaves the awaiting-approval run untouched.
        prior = await _issue_state(issue_number, project_dir=project_dir)

        # An agent already running on the issue refuses the start, so refuse before any state is written.
        conflict = await agent_lifecycle.issue_conflict(issue_number)
        if conflict:
            raise HTTPException(status_code=409, detail=conflict.get("error") or "Agent start failed")

        moved = prior != TaskState.TRIAGED
        if moved:
            await _transition_issue(issue_number, TaskState.TRIAGED, project_dir=project_dir)

        # Respawn researcher to re-run /spec, then reject the awaiting-approval run and clear handoff on success
        try:
            agent_result = await agent_lifecycle.start_agent(issue_number, role="researcher", autonomous=False)
        except Exception:
            if moved:
                await _restore_state(issue_number, prior, project_dir=project_dir)
            raise
        if isinstance(agent_result, dict) and ("error" in agent_result or agent_result.get("status") == "error"):
            if moved:
                await _restore_state(issue_number, prior, project_dir=project_dir)
            detail = agent_result.get("detail") or agent_result.get("error") or "Agent start failed"
            raise HTTPException(status_code=409, detail=detail)

        # Transition the researcher's TaskRun from awaiting_approval to rejected (spec sent back), only once the
        # revision started: a refused start leaves the run awaiting approval, matching the issue's restored state.
        updated_run_id = await agent_approval.complete_awaiting_approval_by_issue(
            issue_number, "rejected", project_dir=project_dir
        )
        if updated_run_id:
            log.info("spec.revise.taskrun_rejected", issue=issue_number, run_id=updated_run_id)
        handoff_store.clear_handoff(project_dir=project_dir, issue=issue_number)
        return {"status": "revision_started", "agent": agent_result}


@router.post("/{issue_number}/skip")
async def skip_spec(issue_number: str, project_dir: ActiveProject) -> dict:
    """Skip spec review and proceed to development."""
    # Transition the researcher's TaskRun from awaiting_approval to done
    updated_run_id = await agent_approval.complete_awaiting_approval_by_issue(
        issue_number, "done", project_dir=project_dir
    )
    if updated_run_id:
        log.info("spec.skip.taskrun_completed", issue=issue_number, run_id=updated_run_id)

    await _transition_issue(issue_number, TaskState.RESEARCHED, project_dir=project_dir)
    # Spawn developer without spec, then clear handoff on success
    agent_result = await agent_lifecycle.start_agent(issue_number, role="developer", autonomous=False)
    if isinstance(agent_result, dict) and ("error" in agent_result or agent_result.get("status") == "error"):
        detail = agent_result.get("detail") or agent_result.get("error") or "Agent start failed"
        raise HTTPException(status_code=409, detail=detail)
    handoff_store.clear_handoff(project_dir=project_dir, issue=issue_number)
    return {"status": "skipped", "agent": agent_result}


@router.post("/{issue_number}/reject", responses={404: {"description": "Spec not found"}})
async def reject_spec(issue_number: str, project_dir: ActiveProject) -> dict:
    """Reject spec."""
    result = spec_service.reject_spec(issue_number, project_dir)
    if "error" in result:
        raise HTTPException(status_code=404, detail=result["error"])

    # Transition the researcher's TaskRun from awaiting_approval to rejected
    updated_run_id = await agent_approval.complete_awaiting_approval_by_issue(
        issue_number, "rejected", project_dir=project_dir
    )
    if updated_run_id:
        log.info("spec.reject.taskrun_rejected", issue=issue_number, run_id=updated_run_id)

    handoff_store.clear_handoff(project_dir=project_dir, issue=issue_number)
    return result
