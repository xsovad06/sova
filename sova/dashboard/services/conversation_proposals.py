"""Proposed actions of a feed conversation (issue #1545): stored per conversation, decided by the user.

A conversation turn proposes through ``sova_propose_action``, which posts to the proposals route; this module checks
the proposal against the registry (``conversation_actions.propose_action()``, which executes nothing) and stores it
with the preview the card shows. Only a running turn of the conversation proposes (the caller passes its answer's
message id), at most ``MAX_PROPOSALS_PER_TURN`` per turn, and an identical proposal still pending is refused. A new
drafted issue supersedes the conversation's earlier pending drafts (they end dismissed), so a draft the agent revised
after a low quality score replaces the old card instead of standing beside it.

``confirm_proposal()`` is the only executing path, called by the confirm route a user's click reaches. It moves the
row from pending to executing with one conditional update that also records who confirmed it (so a double click, a
second tab or a retry executes nothing more), then ``confirm_action()`` recomputes the preview and executes only
when it equals what the card showed. The outcome is written back to the row, where the card and the agent's next
turn read it: a changed or blocked preview puts the proposal back to pending with the new preview, a failure ends it
failed with the server's reason. The outcome write is retried; one that still fails is logged and answered as
unsaved rather than a 500. ``dismiss_proposal()`` records the refusal the same way. Both run inside the request
scoped to the project, as ``confirm_action()`` requires.

This module never imports ``conversation_service``: that one reads the proposals for its payload and its prompts.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import func, select, update
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from sova.dashboard.services.conversation_actions import (
    KINDS,
    ActionContext,
    ConfirmResult,
    Preview,
    Proposal,
    ProposalRejected,
    build_preview,
    confirm_action,
    emit_confirm_failed,
    propose_action,
    validate_proposal,
)
from sova.db.models import Conversation, ConversationProposal, ProposalStatus
from sova.db.session import get_session
from sova.utils.logging import get_logger

log = get_logger(component="dashboard.conversation_proposals")

# One turn may put at most this many cards in front of the user: each proposal names its own targets, so a turn that
# wants more is asking for a bulk action the registry does not have.
MAX_PROPOSALS_PER_TURN = 5
# Admission and storage of one proposal at a time per conversation, so two concurrent identical proposals (or two
# over the cap) cannot both pass the admission checks before either is stored. The preview (gh searches, git) is
# built before the lock, so a slow tracker never holds up another conversation's proposals.
_propose_locks: dict[tuple[str, int], asyncio.Lock] = {}


def _propose_lock(project_dir: Path, conversation_id: int) -> asyncio.Lock:
    return _propose_locks.setdefault((str(project_dir.resolve()), conversation_id), asyncio.Lock())


class ConversationGoneError(LookupError):
    """No conversation with that id in this project."""


class ProposalError(RuntimeError):
    """A refusal this module words itself, so a route may show ``user_message``."""

    @property
    def user_message(self) -> str:
        return str(self)


class ProposalLimitError(ProposalError):
    """The proposal was refused before validation (no running turn, the per-turn cap, a duplicate)."""


class ProposalNotFoundError(LookupError):
    """No proposal with that id in this conversation."""


class ProposalDecidedError(ProposalError):
    """The proposal is no longer pending (confirmed, running, dismissed or failed); nothing was done."""

    def __init__(self, status: str) -> None:
        super().__init__(f"This action is already {status}; nothing more was done")


class CommentTargetError(ProposalError):
    """A comment-instead confirm named an issue the card did not offer; nothing was done."""


_TURN_ENDED = "The turn that proposed this ended before it was stored: only a running turn proposes an action"
_INTERRUPTED = "Interrupted: the server stopped while this action ran; check the state before proposing it again"
_UNSAVED = "This outcome could not be stored; reload before acting on this card again"
# The outcome write after an action ran is retried, so a briefly busy database does not leave the row executing.
_FINISH_ATTEMPTS = 3
_FINISH_BACKOFF_SECONDS = 0.2
# What the agent's next turn is told: the newest proposals only, so a long conversation's prompt stays bounded.
PROMPT_PROPOSALS = 20
_PROMPT_RESULT_CHARS = 300


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value else None


def proposal_dict(row: ConversationProposal) -> dict[str, Any]:
    """The proposal as the card and the socket message carry it."""
    entry = KINDS.get(row.kind)
    return {
        "id": row.id,
        "conversation_id": row.conversation_id,
        "message_id": row.message_id,
        "kind": row.kind,
        "label": entry.label if entry is not None else row.kind,
        "params": dict(row.params or {}),
        "reason": row.reason,
        "preview": dict(row.preview or {}),
        "status": row.status,
        "notice": row.notice,
        "outcome": row.outcome,
        "result": dict(row.result or {}),
        "warning": row.warning,
        "decided_by": row.decided_by,
        "created_at": _iso(row.created_at),
        "decided_at": _iso(row.decided_at),
    }


async def load_proposals(session: AsyncSession, conversation_id: int) -> list[dict[str, Any]]:
    """Every proposal of the conversation, oldest first."""
    rows = (
        (
            await session.execute(
                select(ConversationProposal)
                .where(ConversationProposal.conversation_id == conversation_id)
                .order_by(ConversationProposal.id)
            )
        )
        .scalars()
        .all()
    )
    return [proposal_dict(r) for r in rows]


async def _require_conversation(session: AsyncSession, project_dir: Path, conversation_id: int) -> None:
    row = await session.get(Conversation, conversation_id)
    # The binding is checked as conversation_service does: a row opened in another project is never served here.
    if row is None or Path(row.project_dir).resolve() != project_dir.resolve():
        raise ConversationGoneError(conversation_id)


async def _check_admission(
    session: AsyncSession, conversation_id: int, message_id: int, kind: str, params: dict[str, Any]
) -> None:
    proposed = (
        await session.execute(
            select(func.count())
            .select_from(ConversationProposal)
            .where(ConversationProposal.conversation_id == conversation_id)
            .where(ConversationProposal.message_id == message_id)
        )
    ).scalar() or 0
    if proposed >= MAX_PROPOSALS_PER_TURN:
        raise ProposalLimitError(f"This turn already proposed {MAX_PROPOSALS_PER_TURN} actions, the most one turn may")
    pending = (
        (
            await session.execute(
                select(ConversationProposal)
                .where(ConversationProposal.conversation_id == conversation_id)
                .where(ConversationProposal.status == ProposalStatus.PENDING)
                .where(ConversationProposal.kind == kind)
            )
        )
        .scalars()
        .all()
    )
    for row in pending:
        if row.params == params:
            raise ProposalLimitError(f"The same action is already proposed as #{row.id} and waits for the operator")


def _is_draft(kind: str, params: dict[str, Any] | None) -> bool:
    """A drafted issue to file (a ``file_issue`` proposal without ``comment_on``)."""
    return kind == "file_issue" and (params or {}).get("comment_on") is None


async def _supersede_drafts(session: AsyncSession, conversation_id: int, new_id: int) -> list[ConversationProposal]:
    """Dismiss the conversation's earlier pending drafts in favour of draft *new_id*; returns the rows dismissed.

    Conditional on pending, so a draft whose confirm was claimed meanwhile is left to finish."""
    rows = (
        (
            await session.execute(
                select(ConversationProposal)
                .where(ConversationProposal.conversation_id == conversation_id)
                .where(ConversationProposal.status == ProposalStatus.PENDING)
                .where(ConversationProposal.kind == "file_issue")
                .where(ConversationProposal.id != new_id)
            )
        )
        .scalars()
        .all()
    )
    superseded = []
    note = f"Superseded by #{new_id}"
    for row in rows:
        if not _is_draft(row.kind, row.params):
            continue
        changed = await session.execute(
            update(ConversationProposal)
            .where(ConversationProposal.id == row.id, ConversationProposal.status == ProposalStatus.PENDING)
            .values(status=ProposalStatus.DISMISSED, notice=note, outcome=note, decided_at=datetime.now(timezone.utc))
        )
        if changed.rowcount == 1:
            superseded.append(row)
    return superseded


async def create_proposal(
    project_dir: Path,
    github_user: str,
    conversation_id: int,
    message_id: int | None,
    kind: str,
    params: object,
    reason: object,
    *,
    still_running: Callable[[], int | None] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Validate a proposal against the registry and store it pending; nothing is executed.

    *message_id* is the running answer of the conversation's turn, or None when no turn runs (refused).
    *still_running* returns the conversation's running answer id now: it is read again under the admission lock,
    after the preview was built, and the proposal is refused unless it is still *message_id* (a turn that ended
    meanwhile gets no card). Returns the
    stored proposal and the earlier drafts it superseded (now dismissed; empty unless it is a drafted issue), so the
    caller can announce both.

    Raises:
        ConversationGoneError: no such conversation in this project.
        ProposalLimitError: no turn runs, the turn's cap is reached, or the same action already waits.
        ProposalRejected: the registry refused the kind, a parameter or the target (nothing is stored).
    """
    async with await get_session(project_dir) as session:
        await _require_conversation(session, project_dir, conversation_id)
    if message_id is None:
        raise ProposalLimitError("No turn of this conversation is running: only a running turn proposes an action")
    ctx = ActionContext(project_dir=project_dir, github_user=github_user)
    # Validated (and previewed) before the admission checks, so a duplicate is recognized by its normalized params;
    # outside the lock, since a preview may wait on several tracker searches.
    proposal, preview = await propose_action(kind, params, reason, ctx)
    async with _propose_lock(project_dir, conversation_id), await get_session(project_dir) as session:
        # Checked again in the session that inserts: a delete while the preview was built leaves no orphan.
        await _require_conversation(session, project_dir, conversation_id)
        if still_running is not None and still_running() != message_id:
            raise ProposalLimitError(_TURN_ENDED)
        await _check_admission(session, conversation_id, message_id, proposal.kind, proposal.params)
        row = ConversationProposal(
            conversation_id=conversation_id,
            message_id=message_id,
            kind=proposal.kind,
            params=proposal.params,
            reason=proposal.reason,
            preview=preview.to_dict(),
            status=ProposalStatus.PENDING,
        )
        session.add(row)
        await session.flush()
        superseded = []
        if _is_draft(row.kind, row.params):
            superseded = await _supersede_drafts(session, conversation_id, row.id)
        await session.commit()
        await session.refresh(row)
        for old in superseded:
            await session.refresh(old)
        stored = proposal_dict(row)
        dismissed = [proposal_dict(old) for old in superseded]
    log.info(
        "conversation.proposal_stored",
        conversation=conversation_id,
        proposal=stored["id"],
        kind=proposal.kind,
        superseded=[d["id"] for d in dismissed],
    )
    return stored, dismissed


async def _load_proposal(
    session: AsyncSession, project_dir: Path, conversation_id: int, proposal_id: int
) -> ConversationProposal:
    await _require_conversation(session, project_dir, conversation_id)
    row = await session.get(ConversationProposal, proposal_id)
    if row is None or row.conversation_id != conversation_id:
        raise ProposalNotFoundError(proposal_id)
    return row


async def _claim(
    project_dir: Path, conversation_id: int, proposal_id: int, status: ProposalStatus, **values: Any
) -> ConversationProposal:
    """Move the proposal out of pending with one conditional update and return the claimed row.

    Raises ``ProposalDecidedError`` when another request moved it first: only one confirm or dismiss ever wins.
    """
    async with await get_session(project_dir) as session:
        row = await _load_proposal(session, project_dir, conversation_id, proposal_id)
        claimed = await session.execute(
            update(ConversationProposal)
            .where(ConversationProposal.id == proposal_id, ConversationProposal.status == ProposalStatus.PENDING)
            .values(status=status, **values)
        )
        await session.commit()
        await session.refresh(row)
        if claimed.rowcount != 1:
            raise ProposalDecidedError(row.status)
        return row


def _json_safe(value: dict[str, Any]) -> dict[str, Any]:
    """A service's result as plain JSON (a path or a Decimal becomes text), so storing it cannot fail."""
    return json.loads(json.dumps(value, default=str))


def _outcome_values(
    confirmed: ConfirmResult, shown: dict[str, Any], decided_by: str, *, keep_preview: bool = False
) -> dict[str, Any]:
    """The row's new columns for a confirm that ended as *confirmed*. *keep_preview* keeps the card's own preview
    when nothing ran (a comment-instead confirm, whose preview is the comment's, not the card's)."""
    preview = confirmed.preview.to_dict()
    if confirmed.status == "executed":
        return {
            "status": ProposalStatus.EXECUTED,
            "preview": preview,
            "notice": "",
            "result": _json_safe(confirmed.result),
            "warning": confirmed.warning,
            "decided_by": decided_by,
            "decided_at": datetime.now(timezone.utc),
        }
    # A failure before anything ran (the preview could not be rebuilt) is not an outcome either.
    not_run = confirmed.status == "failed" and not confirmed.ran
    if confirmed.status in ("changed", "refused") or not_run:
        # Nothing ran: the proposal waits again, showing what confirming would do now. A target that is gone (or a
        # preview that could not be rebuilt) has no preview lines, so the card keeps what it showed, with the reason.
        # The claim recorded who confirmed; a proposal that waits again is undecided.
        waiting = {"status": ProposalStatus.PENDING, "notice": confirmed.reason, "decided_by": "", "decided_at": None}
        if keep_preview:
            return waiting
        fresh = preview if confirmed.preview.lines else {**shown, "blocked": confirmed.reason}
        return {**waiting, "preview": fresh}
    return {
        "status": ProposalStatus.FAILED,
        "outcome": confirmed.reason,
        "decided_by": decided_by,
        "decided_at": datetime.now(timezone.utc),
    }


async def _write_outcome(project_dir: Path, proposal_id: int, values: dict[str, Any]) -> dict[str, Any] | None:
    """Write the confirm's outcome onto the executing row: the stored proposal, or None when the row is gone.

    A row already moved out of executing (a startup sweep failed it as interrupted) keeps what it holds, but the
    outcome that was computed is logged, so an action that ran is never lost silently."""
    async with await get_session(project_dir) as session:
        written = await session.execute(
            update(ConversationProposal)
            .where(ConversationProposal.id == proposal_id, ConversationProposal.status == ProposalStatus.EXECUTING)
            .values(**values)
        )
        await session.commit()
        row = await session.get(ConversationProposal, proposal_id)
        if row is None:
            return None
        if written.rowcount != 1:
            log.warning(
                "conversation.proposal_outcome_not_written",
                proposal=proposal_id,
                held_status=str(row.status),
                status=str(values.get("status")),
                outcome=values.get("outcome") or values.get("notice") or "",
                warning=values.get("warning") or "",
            )
        await session.refresh(row)
        return proposal_dict(row)


def _unsaved_card(claimed: dict[str, Any], values: dict[str, Any], *, saved: bool) -> dict[str, Any]:
    """The card for an outcome the row does not hold: what the confirm computed, plus (when *saved* is False) a
    note in the field the card shows for that status, so an executed action never reads as nothing done."""
    card = {**claimed, **{k: _iso(v) if isinstance(v, datetime) else v for k, v in values.items()}}
    if not saved:
        field = {ProposalStatus.EXECUTED: "warning", ProposalStatus.FAILED: "outcome"}.get(card["status"], "notice")
        card[field] = f"{card.get(field) or ''} {_UNSAVED}".strip()
    return card


async def _finish(project_dir: Path, claimed: dict[str, Any], values: dict[str, Any]) -> dict[str, Any]:
    """Store the confirm's outcome and return the proposal as the card shows it. A write that keeps failing is
    logged with the outcome and answered as unsaved, never raised: the action may already have run."""
    proposal_id = claimed["id"]
    for attempt in range(1, _FINISH_ATTEMPTS + 1):
        try:
            stored = await _write_outcome(project_dir, proposal_id, values)
        except (SQLAlchemyError, OSError):
            if attempt < _FINISH_ATTEMPTS:
                await asyncio.sleep(_FINISH_BACKOFF_SECONDS * attempt)
                continue
            log.error(
                "conversation.proposal_outcome_unsaved",
                proposal=proposal_id,
                status=str(values.get("status")),
                outcome=values.get("outcome") or values.get("notice") or "",
                warning=values.get("warning") or "",
                exc_info=True,
            )
            return _unsaved_card(claimed, values, saved=False)
        if stored is None:
            # Only reachable if the row vanished without its conversation's delete (which refuses while one runs).
            log.warning(
                "conversation.proposal_outcome_orphaned", proposal=proposal_id, status=str(values.get("status"))
            )
            return _unsaved_card(claimed, values, saved=True)
        return stored
    raise AssertionError("unreachable")  # pragma: no cover


def _comment_target(row: ConversationProposal, comment_on: int) -> None:
    """Refuse a comment-instead target unless the proposal is a draft to file and the card listed *comment_on* as
    an open issue that overlaps it: the user picks among what the card showed, never an arbitrary issue."""
    if row.kind != "file_issue" or (row.params or {}).get("comment_on") is not None:
        raise CommentTargetError("Only a drafted issue can be added to another issue as a comment")
    overlap = ((row.preview or {}).get("facts") or {}).get("overlap") or []
    if comment_on not in {entry[0] for entry in overlap if isinstance(entry, list) and entry}:
        raise CommentTargetError(f"#{comment_on} is not an open issue this draft overlaps")


async def _comment_instead(
    proposal: Proposal, comment_on: int, shown_fingerprint: str, ctx: ActionContext
) -> tuple[ConfirmResult, bool]:
    """Post the draft to *comment_on*: ``(how it ended, whether the card keeps its own preview)``.

    The draft's preview is recomputed first and must still equal what the card showed (its overlap list is what
    offered *comment_on*); otherwise nothing is posted and the card gets the new preview. Then the comment's own
    preview (is the target still open?) is built, and ``confirm_action()`` recomputes it once more before posting,
    so a target closed meanwhile posts nothing."""
    try:
        draft = await build_preview(proposal, ctx)
    except Exception:  # noqa: BLE001 (an unreadable preview runs nothing; the card keeps what it showed)
        log.warning("conversation.draft_preview_failed", exc_info=True)
        reason = "What this would do could not be checked; see the server log"
        return (
            ConfirmResult("failed", Preview(proposal.kind, reason, (), reason, {}, ""), reason=reason, ran=False),
            True,
        )
    if draft.fingerprint != shown_fingerprint:
        return ConfirmResult("changed", draft, reason="What this would do has changed; review the new preview"), False
    comment = Proposal(proposal.kind, {**proposal.params, "comment_on": comment_on}, proposal.reason)
    try:
        fingerprint = (await build_preview(comment, ctx)).fingerprint
    except Exception:  # noqa: BLE001 (confirm_action() rebuilds the preview and reports the failure itself)
        log.warning("conversation.comment_preview_failed", exc_info=True)
        fingerprint = ""
    return await confirm_action(comment, fingerprint, ctx), True


async def confirm_proposal(
    project_dir: Path,
    github_user: str,
    conversation_id: int,
    proposal_id: int,
    shown_fingerprint: str,
    *,
    confirmed_by: str = "",
    comment_on: int | None = None,
) -> tuple[str, dict[str, Any]]:
    """Confirm a pending proposal: ``(how it ended, the stored proposal)``, the first ``executed``, ``changed``,
    ``refused`` or ``failed``. Executes at most once per proposal, and only when the recomputed preview's
    fingerprint equals *shown_fingerprint* (the one the card showed).

    *comment_on* is the card's "Add to #N as a comment instead" for a drafted issue: the draft's body is posted to
    that issue, which must be one the card listed as overlapping, and no issue is created. *shown_fingerprint* must
    be the stored draft's (a stale card posts nothing and gets the stored proposal back as ``changed``) and the
    draft's recomputed preview must still match it.

    Raises:
        ConversationGoneError, ProposalNotFoundError: no such conversation or proposal in this project.
        CommentTargetError: *comment_on* is not an issue the card offered; nothing was done.
        ProposalDecidedError: the proposal is not pending (a second click, another tab); nothing was done.
    """
    ctx = ActionContext(project_dir=project_dir, github_user=github_user, confirmed_by=confirmed_by)
    if comment_on is not None:
        async with await get_session(project_dir) as session:
            target = await _load_proposal(session, project_dir, conversation_id, proposal_id)
            _comment_target(target, comment_on)
            if target.status == ProposalStatus.PENDING and shown_fingerprint != (target.preview or {}).get(
                "fingerprint"
            ):
                # The card is older than the stored preview: the click was not on what the server holds.
                log.info("conversation.comment_card_stale", conversation=conversation_id, proposal=proposal_id)
                return "changed", proposal_dict(target)
    decided_at = datetime.now(timezone.utc)
    # Who confirmed is recorded with the claim, so an interrupted confirm keeps its audit.
    row = await _claim(
        project_dir,
        conversation_id,
        proposal_id,
        ProposalStatus.EXECUTING,
        decided_by=ctx.confirming_user,
        decided_at=decided_at,
    )
    claimed = proposal_dict(row)
    values: dict[str, Any] = {
        "status": ProposalStatus.FAILED,
        "outcome": _INTERRUPTED,
        "decided_by": ctx.confirming_user,
        "decided_at": decided_at,
    }
    status = "failed"
    try:
        try:
            proposal = validate_proposal(row.kind, row.params, row.reason)
        except ProposalRejected as exc:
            # Stored params the registry no longer accepts (an upgrade changed a kind): fail, never execute.
            values["outcome"] = f"This proposal is no longer valid: {exc}"
            emit_confirm_failed(
                (row.preview or {}).get("summary") or row.kind,
                values["outcome"],
                kind=row.kind,
                params=dict(row.params or {}),
                confirmed_by=ctx.confirming_user,
            )
        else:
            keep_preview = False
            if comment_on is None:
                confirmed = await confirm_action(proposal, shown_fingerprint, ctx)
            else:
                confirmed, keep_preview = await _comment_instead(proposal, comment_on, shown_fingerprint, ctx)
            status = confirmed.status
            values = _outcome_values(confirmed, dict(row.preview or {}), ctx.confirming_user, keep_preview=keep_preview)
    finally:
        # Shielded, so a request cancelled while the action ran still leaves the row out of executing; on any
        # escape before an outcome, the row ends failed with the interrupted reason.
        stored = await asyncio.shield(_finish(project_dir, claimed, values))
    log.info("conversation.proposal_confirmed", conversation=conversation_id, proposal=proposal_id, outcome=status)
    return status, stored


async def dismiss_proposal(
    project_dir: Path, conversation_id: int, proposal_id: int, *, decided_by: str
) -> dict[str, Any]:
    """Record that the user refused a pending proposal; nothing is executed.

    Raises:
        ConversationGoneError, ProposalNotFoundError: no such conversation or proposal in this project.
        ProposalDecidedError: the proposal is not pending.
    """
    row = await _claim(
        project_dir,
        conversation_id,
        proposal_id,
        ProposalStatus.DISMISSED,
        decided_by=decided_by,
        decided_at=datetime.now(timezone.utc),
    )
    log.info("conversation.proposal_dismissed", conversation=conversation_id, proposal=proposal_id)
    return proposal_dict(row)


async def fail_interrupted_proposals(project_dir: Path) -> int:
    """Fail every confirm a previous server left executing in *project_dir* (called at startup), so no card spins
    forever. Only this project's conversations are touched; a confirm of another project's server is left alone.

    The action may or may not have run, so the reason says to check before proposing it again; it is never re-run.
    Who confirmed it, and when, stay as the claim recorded them.
    """
    this_project = select(Conversation.id).where(Conversation.project_dir == str(project_dir.resolve()))
    async with await get_session(project_dir) as session:
        result = await session.execute(
            update(ConversationProposal)
            .where(ConversationProposal.status == ProposalStatus.EXECUTING)
            .where(ConversationProposal.conversation_id.in_(this_project))
            .values(
                status=ProposalStatus.FAILED,
                outcome=_INTERRUPTED,
                decided_at=func.coalesce(ConversationProposal.decided_at, datetime.now(timezone.utc)),
            )
        )
        await session.commit()
    count = result.rowcount or 0
    if count:
        log.info("conversation.interrupted_proposals_failed", project=str(project_dir), count=count)
    return count


def prompt_lines(proposals: list[dict[str, Any]]) -> list[str]:
    """One line per proposal (the newest ``PROMPT_PROPOSALS``) for the agent's next turn: what it proposed and what
    the operator decided, so it neither repeats a pending proposal nor misses an outcome."""
    lines = []
    for p in proposals[-PROMPT_PROPOSALS:]:
        params = {k: v for k, v in p["params"].items() if k != "body"}
        line = f"#{p['id']} {p['kind']} {json.dumps(params, sort_keys=True)}: {p['preview'].get('summary', '')}"
        line += f". Status: {p['status']}"
        if p["status"] == ProposalStatus.PENDING and p["preview"].get("blocked"):
            line += f" (blocked: {p['preview']['blocked']})"
        if p["outcome"]:
            line += f". Reason: {p['outcome']}"
        if p["warning"]:
            line += f". Warning: {p['warning']}"
        if p["status"] == ProposalStatus.EXECUTED and p["result"]:
            line += f". Result: {json.dumps(p['result'], sort_keys=True, default=str)[:_PROMPT_RESULT_CHARS]}"
        if p["decided_by"]:
            line += f". Decided by {p['decided_by']}"
        lines.append(line)
    return lines
