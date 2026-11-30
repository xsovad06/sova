"""Conversations API router: the feed panel's conversation tabs (issue #1544). Translates HTTP only.

Every route resolves its project from the request (``/p/{slug}/api`` on a multi-project server) and the service
checks the conversation row's own project binding, so a conversation is only ever served from the project it was
opened in. Turn progress is pushed as a ``conversation`` message on the shared status socket.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, field_validator

from sova.config.context import get_project_dir, resolve_project_dir
from sova.config.loader import load_config
from sova.dashboard.services import conversation_proposals as proposals
from sova.dashboard.services import conversation_service as svc
from sova.dashboard.services.conversation_actions import ProposalRejected
from sova.utils.formatting import normalize_issue_key
from sova.utils.logging import get_logger

log = get_logger(component="dashboard.api.conversations")

router = APIRouter(prefix="/conversations", tags=["conversations"])

NOT_FOUND_DETAIL = "Conversation not found"
_NOT_FOUND_DOC = {"description": "No conversation with that id in this project"}
_BAD_MESSAGE_DOC = {"description": "The message is empty or too long"}
_NOT_FOUND = {404: _NOT_FOUND_DOC}


class CreateRequest(BaseModel):
    issue: str | None = Field(default=None, max_length=51)
    message: str | None = Field(default=None, max_length=svc.MAX_MESSAGE_CHARS)

    @field_validator("issue")
    @classmethod
    def validate_issue(cls, v: str | None) -> str | None:
        """An issue number or tracker key ("#42" and "PROJ-123" too); a blank value means no issue."""
        if v is None or not v.strip():
            return None
        return normalize_issue_key(v)


class MessageRequest(BaseModel):
    text: str = Field(min_length=1, max_length=svc.MAX_MESSAGE_CHARS)


MAX_PROPOSAL_PARAMS_CHARS = 65536


class ProposeRequest(BaseModel):
    """A proposal from a conversation turn's ``sova_propose_action``; the registry validates kind and params."""

    kind: str = Field(max_length=100)
    params: dict[str, Any] = Field(default_factory=dict)
    reason: str = Field(max_length=4000)

    @field_validator("params")
    @classmethod
    def bound_params(cls, v: dict[str, Any]) -> dict[str, Any]:
        """Params are stored and replayed in every later turn's prompt, so their size is capped (GitHub's issue body
        limit is 64 KB)."""
        if len(json.dumps(v, default=str)) > MAX_PROPOSAL_PARAMS_CHARS:
            raise ValueError(f"params may not exceed {MAX_PROPOSAL_PARAMS_CHARS} characters as JSON")
        return v


class ConfirmRequest(BaseModel):
    """The fingerprint of the preview the card showed when the user clicked Confirm."""

    fingerprint: str = Field(min_length=1, max_length=128)
    # A drafted issue's "Add to #N as a comment instead": one of the overlapping open issues the card listed.
    comment_on: int | None = Field(default=None, gt=0)


_PROPOSAL_NOT_FOUND = "Proposal not found"
_PROPOSAL_404 = {"description": "No such conversation or proposal in this project"}
_PROPOSAL_409 = {
    "description": "The proposal is no longer pending (decided, running, or another click won); nothing done"
}
_CONFIRM_DOCS: dict[int | str, dict] = {
    404: _PROPOSAL_404,
    422: {"description": "comment_on names an issue the card did not offer; nothing was done"},
    409: _PROPOSAL_409,
}
# Dismiss takes no body, so it has no 422.
_DISMISS_DOCS: dict[int | str, dict] = {404: _PROPOSAL_404, 409: _PROPOSAL_409}


def _project() -> Path:
    from sova.dashboard.services.agent_pool import get_default_project_dir

    return resolve_project_dir(get_project_dir(), default_project_dir=get_default_project_dir())


def _publisher(project_dir: Path) -> svc.Publish:
    """Send a turn's progress as a ``conversation`` message to the sockets of *project_dir* only."""

    async def publish(payload: dict) -> None:
        from sova.dashboard.routers.agents import _ws_manager

        await _ws_manager.broadcast_event("conversation", project_dir, payload)

    return publish


async def _start(project_dir: Path, conversation_id: int, text: str) -> dict:
    cfg = await asyncio.to_thread(load_config, project_dir)
    try:
        return await svc.start_turn(
            project_dir, cfg.github_user, conversation_id, text, publish=_publisher(project_dir)
        )
    except svc.ConversationLimitError as e:
        raise HTTPException(status_code=409, detail=e.user_message) from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail="The message is empty or too long") from e


@router.get("")
async def list_conversations() -> dict:
    """Open conversations (the tabs) and past ones (closed), plus how many turns run now."""
    return await svc.list_conversations(_project())


@router.post(
    "",
    responses={
        400: _BAD_MESSAGE_DOC,
        409: {"description": "The first message was refused: too many turns run"},
    },
)
async def create_conversation(body: CreateRequest) -> dict:
    """Open a conversation, optionally bound to an issue, and start its first turn when a message is given.

    A first turn that fails to start, for any reason, leaves no conversation behind: the client got an error, so
    it keeps the text in its input, and no empty tab appears on the next list.
    """
    project_dir = _project()
    if body.message is not None and not body.message.strip():
        raise HTTPException(status_code=400, detail="The message is empty")
    cfg = await asyncio.to_thread(load_config, project_dir)
    if body.message and svc.running_turns(project_dir) >= cfg.conversation.max_concurrent:
        raise HTTPException(
            status_code=409, detail="Too many conversation turns are running (conversation.max_concurrent)"
        )
    conversation = await svc.create_conversation(project_dir, issue_number=body.issue, title=body.message or "")
    if not body.message:
        return {"conversation": conversation, "turn": None}
    try:
        turn = await _start(project_dir, conversation["id"], body.message)
    except BaseException:
        await asyncio.shield(svc.delete_conversation(project_dir, conversation["id"]))
        raise
    return {"conversation": conversation, "turn": turn}


@router.get("/{conversation_id}", responses=_NOT_FOUND)
async def get_conversation(conversation_id: int) -> dict:
    """The conversation and every stored message (the catch-up fetch)."""
    try:
        return await svc.get_conversation(_project(), conversation_id)
    except svc.ConversationNotFoundError as e:
        raise HTTPException(status_code=404, detail=NOT_FOUND_DETAIL) from e


@router.post(
    "/{conversation_id}/messages",
    responses={
        400: _BAD_MESSAGE_DOC,
        404: _NOT_FOUND_DOC,
        409: {"description": "Too many turns run, or this conversation already runs one or is closing"},
    },
)
async def post_message(conversation_id: int, body: MessageRequest) -> dict:
    """Store the operator's message and start the turn answering it."""
    try:
        return await _start(_project(), conversation_id, body.text)
    except svc.ConversationNotFoundError as e:
        raise HTTPException(status_code=404, detail=NOT_FOUND_DETAIL) from e


@router.post("/{conversation_id}/stop")
async def stop_turn(conversation_id: int) -> dict:
    """Stop the running turn; its partial answer is stored as stopped."""
    return {"stopped": await svc.stop_turn(_project(), conversation_id)}


@router.post("/{conversation_id}/close", responses=_NOT_FOUND)
async def close_conversation(conversation_id: int) -> dict:
    try:
        return await svc.close_conversation(_project(), conversation_id)
    except svc.ConversationNotFoundError as e:
        raise HTTPException(status_code=404, detail=NOT_FOUND_DETAIL) from e


@router.post("/{conversation_id}/reopen", responses=_NOT_FOUND)
async def reopen_conversation(conversation_id: int) -> dict:
    try:
        return await svc.reopen_conversation(_project(), conversation_id)
    except svc.ConversationNotFoundError as e:
        raise HTTPException(status_code=404, detail=NOT_FOUND_DETAIL) from e


@router.delete(
    "/{conversation_id}",
    responses={409: {"description": "A confirmed action of this conversation still runs; delete after it ends"}},
)
async def delete_conversation(conversation_id: int) -> dict:
    """Delete the conversation, its messages and its proposals. Deleting one already gone answers
    ``deleted: false``; one whose confirmed action still runs is refused, so that action's outcome is kept."""
    try:
        return {"deleted": await svc.delete_conversation(_project(), conversation_id)}
    except svc.ConversationBusyError as e:
        raise HTTPException(status_code=409, detail=e.user_message) from e


@router.post(
    "/{conversation_id}/proposals",
    responses={
        404: _NOT_FOUND_DOC,
        409: {"description": "No turn of this conversation runs, the turn's cap is reached, or the action waits"},
        422: {"description": "The registry refused the kind, a parameter or the target; nothing is stored"},
    },
)
async def propose(conversation_id: int, body: ProposeRequest) -> dict:
    """Store an action a running turn proposes (``sova_propose_action``), pending the user's decision.

    Executes nothing. Only a turn of this conversation that runs now may propose, so the proposal is tied to the
    answer it came from; the card appears through a ``proposal`` message on the status socket.
    """
    project_dir = _project()
    cfg = await asyncio.to_thread(load_config, project_dir)
    try:
        proposal, superseded = await proposals.create_proposal(
            project_dir,
            cfg.github_user,
            conversation_id,
            svc.running_answer_id(project_dir, conversation_id),
            body.kind,
            body.params,
            body.reason,
            still_running=lambda: svc.running_answer_id(project_dir, conversation_id),
        )
    except proposals.ConversationGoneError as e:
        raise HTTPException(status_code=404, detail=NOT_FOUND_DETAIL) from e
    except proposals.ProposalLimitError as e:
        raise HTTPException(status_code=409, detail=e.user_message) from e
    except ProposalRejected as e:
        raise HTTPException(status_code=422, detail=e.user_message) from e
    # A new draft dismisses the earlier ones it replaces: their cards update before the new one appears.
    for old in superseded:
        await _announce(project_dir, conversation_id, old)
    await _announce(project_dir, conversation_id, proposal)
    return {"proposal": proposal}


async def _announce(project_dir: Path, conversation_id: int, proposal: dict) -> None:
    """Push the proposal's current state to the project's sockets; the stored row stays the source of truth."""
    try:
        await _publisher(project_dir)({"event": "proposal", "conversation_id": conversation_id, "proposal": proposal})
    except Exception:  # noqa: BLE001 (a dead socket must not fail the request; clients catch up from the row)
        log.debug("conversation.proposal_publish_failed", exc_info=True)


@router.post("/{conversation_id}/proposals/{proposal_id}/confirm", responses=_CONFIRM_DOCS)
async def confirm_proposal(conversation_id: int, proposal_id: int, body: ConfirmRequest) -> dict:
    """Run a proposed action the user confirmed, once, and only if what it would do still matches the card.

    Answers ``{outcome, proposal}``: ``executed``, ``changed`` (the recomputed preview differs from the card's;
    nothing ran and the proposal holds the new preview), ``refused`` (the preview is blocked now; nothing ran) or
    ``failed`` (``proposal.outcome`` is the server's reason). The outcome is stored on the proposal, so the card and
    the agent's next turn see it.
    """
    project_dir = _project()
    cfg = await asyncio.to_thread(load_config, project_dir)
    try:
        outcome, proposal = await proposals.confirm_proposal(
            project_dir, cfg.github_user, conversation_id, proposal_id, body.fingerprint, comment_on=body.comment_on
        )
    except (proposals.ConversationGoneError, proposals.ProposalNotFoundError) as e:
        raise HTTPException(status_code=404, detail=_PROPOSAL_NOT_FOUND) from e
    except proposals.CommentTargetError as e:
        raise HTTPException(status_code=422, detail=e.user_message) from e
    except proposals.ProposalDecidedError as e:
        raise HTTPException(status_code=409, detail=e.user_message) from e
    await _announce(project_dir, conversation_id, proposal)
    return {"outcome": outcome, "proposal": proposal}


@router.post("/{conversation_id}/proposals/{proposal_id}/dismiss", responses=_DISMISS_DOCS)
async def dismiss_proposal(conversation_id: int, proposal_id: int) -> dict:
    """Record that the user refused a proposed action; nothing is executed. Answers ``{proposal}``."""
    project_dir = _project()
    cfg = await asyncio.to_thread(load_config, project_dir)
    try:
        proposal = await proposals.dismiss_proposal(
            project_dir, conversation_id, proposal_id, decided_by=cfg.github_user
        )
    except (proposals.ConversationGoneError, proposals.ProposalNotFoundError) as e:
        raise HTTPException(status_code=404, detail=_PROPOSAL_NOT_FOUND) from e
    except proposals.ProposalDecidedError as e:
        raise HTTPException(status_code=409, detail=e.user_message) from e
    await _announce(project_dir, conversation_id, proposal)
    return {"proposal": proposal}
