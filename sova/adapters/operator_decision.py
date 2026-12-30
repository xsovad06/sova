"""The operator's decision on a finding an address cycle left for them, written to the PR.

A finding waits while SOVA's newest address summary, on the PR's current head, names its row in the ``sova-waiting``
marker. Two decisions settle it: accepting the code as it is (each of its threads gets the reason and is resolved, and
the row becomes a decline by the operator), or an answer (posted on the thread, which stays open, and added to the row,
which waits for the address run that acts on it).

Only the one row changes. ``apply_dispositions()`` is not used here: it rebuilds the whole summary from the findings
open now, which would drop the rows of finished fixes and stop every other waiting finding from waiting.

A claim with no review thread takes its decision in the row alone. Every write follows the thread writes of
``review_threads``: a failed one leaves the finding waiting, and a retry repeats nothing that already landed.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from sova.adapters.review_threads import (
    DECLINED_MARKER,
    SUMMARY_UPDATED,
    ReviewSnapshot,
    _last_comment,
    _reply_only,
    _summary_matches,
    _unresolve,
    _update_summary,
    inert_text,
    is_sova_comment,
    newest_sova_summary,
)
from sova.utils.logging import get_logger
from sova.utils.review_markers import (
    OPERATOR_ANSWER_LEAD,
    OPERATOR_ANSWER_MARKER,
    decide_waiting_row,
    parse_operator_answer,
    parse_waiting_rows,
    waiting_row_version,
)

log = get_logger(component="adapters.operator_decision")

# How the reply of an accept opens, on the thread it resolves.
_ACCEPT_LEAD = "Accepted as it is at"

# GitHub refuses a review body of 65,536 characters; a margin, since it counts some characters as more than one.
_SUMMARY_MAX_CHARS = 64_000

# The one failure of ``write_accept()`` that does not leave the finding waiting: its threads could not be opened again.
CLOSED_WITHOUT_ROW = (
    "The review thread is resolved with your reason, but GitHub did not take the change to the address summary"
)


@dataclass(frozen=True)
class WaitingFinding:
    """One row of the newest address summary that waits for the operator, and the summary it stands in."""

    ref: str
    finding: str
    question: str
    answer: str
    anchor: str
    version: str
    thread_ids: tuple[str, ...]
    summary_id: int
    summary_body: str


def _half_accepted(thread: dict, sova_login: str) -> bool:
    """True for a thread an accept resolved whose summary row it could not write: SOVA's accept reply is its last."""
    body = str(_last_comment(thread).get("body") or "")
    return is_sova_comment(thread, sova_login) and body.startswith(_ACCEPT_LEAD) and DECLINED_MARKER in body


def _replied_since(thread: dict, sova_login: str, asked_at: str) -> bool:
    """True when someone else had the last word on ``thread`` after the summary that asked was posted."""
    return not is_sova_comment(thread, sova_login) and str(_last_comment(thread).get("createdAt") or "") > asked_at


def find_waiting(snapshot: ReviewSnapshot, ref: str, head_sha: str, *, accept: bool = False) -> WaitingFinding | str:
    """The finding ``ref`` as it waits now, or why it cannot be decided. ``ref`` may name any copy of the finding.

    With ``accept``, a thread an earlier half-failed accept left resolved still counts, so a retry can write the row.
    """
    summary = newest_sova_summary(snapshot.reviews, snapshot.sova_login)
    body = str(summary.get("body") or "")
    row = next((r for r in parse_waiting_rows(body) if ref in r["refs"]), None)
    if row is None or not isinstance(summary.get("id"), int):
        return "This finding does not wait for your decision any more"
    if not _summary_matches(body, head_sha):
        return "The PR has new commits since SOVA asked, so this question may be out of date"
    open_threads = tuple(
        t
        for t in row["thread_ids"]
        if not (snapshot.threads.get(t) or {}).get("isResolved", True)
        or (accept and _half_accepted(snapshot.threads.get(t) or {}, snapshot.sova_login))
    )
    if row["thread_ids"] and not open_threads:
        return "The review thread of this finding is already resolved"
    # An accept resolves the thread, so it must not close over a reply the operator was never asked about.
    asked_at = str(summary.get("submitted_at") or "")
    if accept and any(_replied_since(snapshot.threads[t], snapshot.sova_login, asked_at) for t in open_threads):
        return "Someone replied on the review thread after SOVA asked: read it on GitHub, then answer instead"
    return WaitingFinding(
        ref=ref,
        finding=row["finding"],
        question=row["question"],
        answer=row["answer"],
        anchor=row["anchor"],
        version=waiting_row_version(head_sha.lower(), row),
        thread_ids=open_threads,
        summary_id=summary["id"],
        summary_body=body,
    )


def public_text(text: str) -> str:
    """The operator's text as it is posted: secrets redacted, mentions, markup and hidden markers made inert."""
    from sova.llm.egress import scan_and_redact

    return inert_text(scan_and_redact(text.strip()).redacted_text)


def shown_text(public: str) -> str:
    """:func:`public_text` as it reads on GitHub, for a preview."""
    return parse_operator_answer(f"{public}\n\n{OPERATOR_ANSWER_MARKER}")


def _with_decision(target: WaitingFinding, text: str, *, accept: bool) -> tuple[str, str]:
    """The summary with the decision in its row, or why it cannot hold it (the other is "")."""
    body = decide_waiting_row(target.summary_body, target.ref, text, accept=accept)
    if body is None:
        return "", "The finding's row in the address summary could not be found"
    if len(body) > _SUMMARY_MAX_CHARS:
        return "", "The address summary has no room for a text this long: shorten it"
    return body, ""


def write_refusal(target: WaitingFinding, text: str, *, accept: bool) -> str:
    """Why the summary cannot hold this decision, "" when it can; asked before anything is written."""
    return _with_decision(target, text, accept=accept)[1]


async def _reply_once(thread_ids: Iterable[str], snapshot: ReviewSnapshot, body: str, github_user: str | None) -> bool:
    """Post ``body`` on each thread whose last word it is not already. False at the first reply that failed."""
    for thread_id in thread_ids:
        thread = snapshot.threads[thread_id]
        last = str(_last_comment(thread).get("body") or "")
        if is_sova_comment(thread, snapshot.sova_login) and last.split() == body.split():
            log.info("operator_decision.reply_already_posted", thread_id=thread_id)
        elif not await _reply_only(thread_id, body, github_user):
            return False
    return True


async def _resolve_all(thread_ids: Iterable[str], github_user: str | None) -> tuple[list[str], bool]:
    """Resolve each thread, stopping at the first failure: the ones resolved, and whether all were."""
    from sova.adapters import external_reviews

    done: list[str] = []
    for thread_id in thread_ids:
        try:
            resolved = await external_reviews.resolve_review_thread(thread_id, github_user=github_user)
        except Exception:  # noqa: BLE001 (any gh or network error is a failed write the caller reports)
            log.warning("operator_decision.resolve_failed", thread_id=thread_id, exc_info=True)
            resolved = False
        if not resolved:
            return done, False
        done.append(thread_id)
    return done, True


def _summary_failure(what: str, target: WaitingFinding) -> str:
    """Why the decision failed at the summary, naming the text already public on a thread."""
    failed = "GitHub did not take the change to the address summary"
    return f"Your {what} is on the review thread, but {failed}" if target.thread_ids else failed


async def write_accept(
    repo: str,
    pr_number: int,
    *,
    snapshot: ReviewSnapshot,
    target: WaitingFinding,
    text: str,
    head_sha: str,
    github_user: str | None,
) -> str:
    """Close ``target`` as it is, with ``text`` (:func:`public_text`) as the reason. "" when done, else what failed.

    The row is written last, so a failure before it leaves the finding waiting. When the row itself fails, the threads
    this call resolved are opened again for the same reason.
    """
    body, refusal = _with_decision(target, text, accept=True)
    if refusal:
        return refusal
    lead = f"{_ACCEPT_LEAD} `{head_sha[:7]}` by the person who owns this PR:"
    if not await _reply_once(target.thread_ids, snapshot, f"{lead}\n\n{text}\n\n{DECLINED_MARKER}", github_user):
        return "GitHub did not take the reply on the review thread"
    resolved, complete = await _resolve_all(target.thread_ids, github_user)
    if not complete:
        failed = "Your reason is on the review thread, but GitHub did not resolve it"
        reopened = [await _unresolve(thread_id, github_user) for thread_id in resolved]
        return failed if all(reopened) else f"{failed}, and some of the finding's threads stay closed"
    if await _update_summary(repo, pr_number, target.summary_id, body, github_user) == SUMMARY_UPDATED:
        return ""
    reopened = [await _unresolve(thread_id, github_user) for thread_id in resolved]
    if not all(reopened):
        return CLOSED_WITHOUT_ROW
    return _summary_failure("reason", target)


async def write_answer(
    repo: str,
    pr_number: int,
    *,
    snapshot: ReviewSnapshot,
    target: WaitingFinding,
    text: str,
    github_user: str | None,
) -> str:
    """Post ``text`` (:func:`public_text`) as the answer to ``target``, which stays open. "" when done, else what
    failed. The same answer given again posts nothing."""
    body, refusal = _with_decision(target, text, accept=False)
    if refusal:
        return refusal
    reply = f"{OPERATOR_ANSWER_LEAD}\n\n{text}\n\n{OPERATOR_ANSWER_MARKER}"
    if not await _reply_once(target.thread_ids, snapshot, reply, github_user):
        return "GitHub did not take the reply on the review thread"
    if body == target.summary_body:
        return ""
    if await _update_summary(repo, pr_number, target.summary_id, body, github_user) != SUMMARY_UPDATED:
        return _summary_failure("answer", target)
    return ""
