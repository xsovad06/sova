"""The operator's decision on a finding an address cycle left for them: the one function the drawer and a chat call.

``decide()`` accepts a finding as it is, or answers it and, when asked, starts one ``/address-pr`` run that acts on the
answer. An accept that leaves only answered findings starts that run too. It reads the PR fresh from GitHub, never the
board's snapshot, and only a finding SOVA's newest address summary on the current head left for the operator can be
decided. What is refused writes nothing (``DecisionRefused``); a GitHub write that failed, or a run that did not start
after its answer was posted, is ``DecisionFailed``.

An answer is posted by ``start_command()`` itself, once every check of the start has passed (its ``before_launch``), so
an active run, a full pool or a machine out of memory refuses the decision before anything is public. An accept and an
answer without a run take the pool's lock for their writes, so no address run starts in between.

The start and the active-run check resolve their agent pool from the request's project context, as every start does:
call this inside the request scoped to ``project_dir``.
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, cast

from sova.adapters import operator_decision, review_threads
from sova.config.loader import load_config
from sova.git.pr import get_pr_head_sha, get_pr_status
from sova.utils.logging import get_logger
from sova.utils.review_markers import QUESTION_MAX_CHARS, parse_waiting_rows

if TYPE_CHECKING:
    from sova.adapters.operator_decision import WaitingFinding
    from sova.adapters.review_threads import ReviewSnapshot
    from sova.config.models import ProjectConfig

log = get_logger(component="dashboard.finding_decisions")

_COMMAND = "address-pr"
_NOTHING_POSTED = "Nothing was posted."
# One decision at a time per PR: two tabs pressing the same button must not post the same reply twice.
_locks: dict[tuple[str, int], asyncio.Lock] = {}


class DecisionError(RuntimeError):
    """The decision was not taken in full; ``user_message`` is worded by this module and safe to show."""

    @property
    def user_message(self) -> str:
        return str(self)


class DecisionRefused(DecisionError):
    """The decision cannot be taken; nothing was written and nothing was started."""


class DecisionFailed(DecisionError):
    """A GitHub read or write failed, or the rerun did not start; the message says what is on the PR now."""


@dataclass(frozen=True)
class Decision:
    """What the operator decided. ``version`` is the question they were shown ("" when the caller compares it itself),
    ``issue`` the PR's issue ("" for none, None when not looked up yet), ``rerun`` starts an address run on the
    answer, and ``owes_rerun`` is what the caller told the operator an accept would start (None when it told none)."""

    pr_number: int
    ref: str
    accept: bool
    text: str
    rerun: bool = False
    version: str = ""
    issue: str | None = None
    owes_rerun: bool | None = None


@dataclass(frozen=True)
class DecisionTarget:
    """The PR as read for one decision, and the text exactly as it would be posted."""

    cfg: ProjectConfig
    head_sha: str
    snapshot: ReviewSnapshot
    finding: WaitingFinding
    text: str


@dataclass(frozen=True)
class DecisionResult:
    message: str
    run_id: int | None = None


def check_text(decision: Decision) -> str:
    """The operator's text as it is posted, or a refusal: empty, or longer than a question may be."""
    if len(decision.text.strip()) > QUESTION_MAX_CHARS:
        raise DecisionRefused(f"The text is longer than {QUESTION_MAX_CHARS} characters. {_NOTHING_POSTED}")
    text = operator_decision.public_text(decision.text)
    if not re.search(r"[^\W_]", text):
        what = "why it is fine as it is" if decision.accept else "your answer"
        raise DecisionRefused(f"Write {what} first. {_NOTHING_POSTED}")
    return text


async def load_target(project_dir: Path, decision: Decision) -> DecisionTarget:
    """The waiting finding the decision is about, as GitHub has it now. Raises ``DecisionError`` when there is none."""
    text = check_text(decision)
    cfg = await asyncio.to_thread(load_config, project_dir)
    if not cfg.github_repo:
        raise DecisionRefused("This project has no GitHub repository configured")
    where = {"repo": cfg.github_repo, "github_user": cfg.github_user}
    pr = decision.pr_number
    try:
        status, head = await asyncio.gather(get_pr_status(pr, **where), get_pr_head_sha(pr, **where))
    except (RuntimeError, OSError) as exc:
        log.warning("finding_decisions.pr_unread", pr=pr, exc_info=True)
        raise DecisionFailed(f"PR #{pr} could not be read from GitHub. {_NOTHING_POSTED}") from exc
    if status.state != "OPEN":
        raise DecisionRefused(f"PR #{pr} is not open any more. {_NOTHING_POSTED}")
    snapshot = await review_threads.read_review_snapshot(
        cfg.github_repo, pr, github_user=cfg.github_user, head_sha=head
    )
    if not head or not snapshot.complete:
        raise DecisionFailed(f"The reviews of PR #{pr} could not be read from GitHub. {_NOTHING_POSTED}")
    finding = operator_decision.find_waiting(snapshot, decision.ref, head, accept=decision.accept)
    if isinstance(finding, str):
        raise DecisionRefused(f"{finding}. {_NOTHING_POSTED}")
    if decision.version and decision.version != finding.version:
        raise DecisionRefused(f"The question changed since you opened it: read it again. {_NOTHING_POSTED}")
    if refusal := operator_decision.write_refusal(finding, text, accept=decision.accept):
        raise DecisionRefused(f"{refusal}. {_NOTHING_POSTED}")
    return DecisionTarget(cfg, head, snapshot, finding, text)


async def _with_issue(decision: Decision, project_dir: Path) -> Decision:
    """``decision`` with its PR's issue looked up, when nobody did yet."""
    from sova.runs.context import _resolve_issue_from_pr

    if decision.issue is not None:
        return decision
    issue = await _resolve_issue_from_pr(decision.pr_number, project_dir)
    return cast("Decision", replace(decision, issue=issue))


async def running_refusal(decision: Decision, project_dir: Path, *, locked: bool = False) -> str:
    """Why a run on the PR or its issue holds the decision back, "" for none. ``locked``: the pool's lock is held."""
    from sova.runs.pool import get_project_agents
    from sova.runs.validation import active_run_refusal

    pool = get_project_agents()
    issue = (await _with_issue(decision, project_dir)).issue or ""
    if locked:
        return await active_run_refusal(issue, decision.pr_number, pool)
    async with pool._lock:
        return await active_run_refusal(issue, decision.pr_number, pool)


async def _write(decision: Decision, target: DecisionTarget) -> str:
    """Post the decision; "" when done, else what failed."""
    write = {
        "snapshot": target.snapshot,
        "target": target.finding,
        "text": target.text,
        "github_user": target.cfg.github_user,
    }
    if decision.accept:
        return await operator_decision.write_accept(
            target.cfg.github_repo, decision.pr_number, head_sha=target.head_sha, **write
        )
    return await operator_decision.write_answer(target.cfg.github_repo, decision.pr_number, **write)


async def _head_refusal(decision: Decision, target: DecisionTarget) -> str:
    """Why the PR's head, read again at write time, holds the decision back, "" for none."""
    cfg = target.cfg
    try:
        head = await get_pr_head_sha(decision.pr_number, repo=cfg.github_repo, github_user=cfg.github_user)
    except (RuntimeError, OSError):
        log.warning("finding_decisions.head_unread", pr=decision.pr_number, exc_info=True)
        head = ""
    if head == target.head_sha:
        return ""
    return "The PR has new commits since SOVA asked, or its head could not be read"


async def _write_alone(decision: Decision, target: DecisionTarget, project_dir: Path) -> DecisionResult:
    """Post a decision no run follows, while no run can start on the PR."""
    from sova.runs.pool import get_project_agents

    async with get_project_agents()._lock:
        refusal = await running_refusal(decision, project_dir, locked=True) or await _head_refusal(decision, target)
        if refusal:
            raise DecisionRefused(f"{refusal}. {_NOTHING_POSTED}")
        failure = await _write(decision, target)
    if failure == operator_decision.CLOSED_WITHOUT_ROW:
        raise DecisionFailed(f"{failure}.")
    if failure:
        raise DecisionFailed(f"{failure}. The finding still waits for you.")
    return DecisionResult("Accepted as it is" if decision.accept else "Answer posted; no run was started")


def _run_args(decision: Decision) -> dict:
    return {"pr": decision.pr_number, **({"issue": decision.issue} if decision.issue else {})}


def _start_outcome(started: object) -> tuple[dict, str]:
    """A start's result as a dict, and why it did not start ("" when it did)."""
    result = started if isinstance(started, dict) else {"error": "The server gave no result"}
    return result, str(result.get("detail") or result.get("error") or "")


def owes_rerun(target: DecisionTarget) -> bool:
    """True when accepting ``target`` leaves nothing to decide, but answers no run has carried out."""
    threads = target.snapshot.threads

    def open_now(ids: list[str]) -> bool:
        return not ids or any(not (threads.get(t) or {}).get("isResolved", True) for t in ids)

    others = [
        row
        for row in parse_waiting_rows(target.finding.summary_body)
        if target.finding.ref not in row["refs"] and open_now(row["thread_ids"])
    ]
    return bool(others) and all(row["answer"] for row in others)


async def _rerun_for_answers(decision: Decision, accepted: DecisionResult) -> DecisionResult:
    """Start the address run earlier answers still wait for, once the last undecided finding is accepted."""
    from sova.runs.lifecycle import start_command

    started, error = _start_outcome(await start_command(_COMMAND, _run_args(decision), autonomous=False))
    if not error:
        notice = f". {started['notice']}" if started.get("notice") else ""
        message = f"{accepted.message}, /{_COMMAND} started for your earlier answers{notice}"
        return DecisionResult(message, started.get("run_id"))
    log.warning("finding_decisions.rerun_not_started", pr=decision.pr_number, code=started.get("code"))
    return DecisionResult(
        f"{accepted.message}. The run for your earlier answers did not start: {error.rstrip('.')}. "
        "Start Address PR for this PR to carry them out."
    )


async def _answer_and_rerun(decision: Decision, target: DecisionTarget, project_dir: Path) -> DecisionResult:
    """Start one address run, which posts the answer as the last step before it launches."""
    from sova.runs.lifecycle import BEFORE_LAUNCH_FAILED, start_command

    pr = decision.pr_number
    posted, failure = False, ""

    async def post_answer() -> str:
        nonlocal posted, failure
        # The start checks the issue's runs only, and the checks before this one took time.
        refusal = await running_refusal(decision, project_dir, locked=True) or await _head_refusal(decision, target)
        if refusal:
            return refusal
        failure = await _write(decision, target)
        posted = not failure
        return failure

    started = await start_command(_COMMAND, _run_args(decision), autonomous=False, before_launch=post_answer)
    started, error = _start_outcome(started)
    if not error:
        notice = f". {started['notice']}" if started.get("notice") else ""
        return DecisionResult(f"Answer posted, /{_COMMAND} started{notice}", started.get("run_id"))
    log.warning("finding_decisions.rerun_not_started", pr=pr, posted=posted, code=started.get("code"))
    if failure and started.get("code") == BEFORE_LAUNCH_FAILED:
        raise DecisionFailed(f"{failure}. The finding still waits for you, and no run was started.")
    reason = str(error).rstrip(".")
    if posted:
        raise DecisionFailed(
            f"Your answer is posted, but the rerun did not start: {reason}. "
            "Start Address PR for this PR to carry it out: giving the same answer again does not post it twice."
        )
    raise DecisionRefused(f"{reason}. {_NOTHING_POSTED}")


async def decide(project_dir: Path, decision: Decision) -> DecisionResult:
    """Take the decision: post it, and start the address run an answer asked for.

    Raises ``DecisionRefused`` when nothing was written, ``DecisionFailed`` when a read, a write or the start failed.
    The board is refreshed either way, since a refusal usually means that it was out of date.
    """
    lock = _locks.setdefault((str(project_dir.resolve()), decision.pr_number), asyncio.Lock())
    check_text(decision)
    async with lock:
        try:
            decision = await _with_issue(decision, project_dir)
            # A run active now could rewrite the summary and end between this read and the check made at the write.
            if refusal := await running_refusal(decision, project_dir):
                raise DecisionRefused(f"{refusal}. {_NOTHING_POSTED}")
            target = await load_target(project_dir, decision)
            rerun_owed = decision.accept and owes_rerun(target)
            if decision.owes_rerun is not None and decision.owes_rerun != rerun_owed:
                raise DecisionRefused(f"Whether a run follows has changed: read it again. {_NOTHING_POSTED}")
            if decision.rerun and not decision.accept:
                result = await _answer_and_rerun(decision, target, project_dir)
            else:
                result = await _write_alone(decision, target, project_dir)
                if rerun_owed:
                    result = await _rerun_for_answers(decision, result)
        finally:
            await _refresh_board(project_dir, decision.pr_number)
    log.info("finding_decisions.decided", pr=decision.pr_number, ref=decision.ref, accept=decision.accept)
    return result


async def _refresh_board(project_dir: Path, pr_number: int) -> None:
    """Drop what the decision made stale and wait, for a bounded time, until the board shows it. Never raises."""
    from sova.dashboard.services.work_board_service import board_rebuilds_settled
    from sova.dashboard.services.work_refresh_service import invalidate_work_item_caches

    try:
        invalidate_work_item_caches(project_dir, pr_number)
        await board_rebuilds_settled(project_dir)
    except Exception:  # noqa: BLE001 (the decision is taken; the board catches up on its rebuild cadence)
        log.warning("finding_decisions.board_refresh_failed", pr=pr_number, exc_info=True)
