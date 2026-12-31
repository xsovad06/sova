"""The CI state of one commit, read and awaited through head-bound check lookups.

Shared by ``sova finish-address`` (the summary line and ``--wait-ci``) and the address-review pipeline's
summary and bot-review dismissal, so both read the same answer for the same commit. Bound to a SHA through
:func:`sova.git.pr.get_ci_checks_for_sha`, never to whatever the PR reports, so a poll right after a push
can never see the previous commit's green checks. Checks register one by one after a push, so the state also
depends on the base branch's required checks, by the rule `sova pr wait-ci` uses (:mod:`sova.git.required_checks`).
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Awaitable, Callable, Collection
from dataclasses import dataclass, replace

from sova.git.pr import CheckConclusion, CICheck, UnknownCommitError, get_ci_checks_for_sha
from sova.git.required_checks import (
    HeadRun,
    NoActionsError,
    RequiredChecks,
    bucket,
    missing_checks,
    run_hold,
    unfinished_runs,
)
from sova.utils.logging import get_logger
from sova.utils.review_markers import inert_name

log = get_logger(component="git.head_ci")

# The same budget the /address-pr command has always given CI: a full test suite routinely runs longer than 15 min.
CI_WAIT_TIMEOUT_SECONDS = 1800
CI_POLL_INTERVAL_SECONDS = 30
# How long a commit that needs no required check may show no checks, or only skipped ones, before a wait stops with
# ``no_checks`` (a repository or branch with no CI), rather than spending the whole budget on checks that will never
# register.
NO_CHECKS_GRACE_SECONDS = 300
# Consecutive unreadable reads (gh auth broken, API errors) after which a wait stops as ``unknown``.
MAX_UNKNOWN_READS = 5

PASSING = "passing"
FAILING = "failing"
PENDING = "pending"
UNKNOWN = "unknown"
# No check ran on the commit within ``NO_CHECKS_GRACE_SECONDS`` (none registered, or all were skipped). Not passing:
# with no CI evidence, nothing is dismissed, and a person decides.
NO_CHECKS = "no_checks"


@dataclass(frozen=True)
class HeadCiState:
    """The CI state of one commit: passing, failing, pending, no_checks or unknown (a lookup failed).

    ``pending`` also names each required check that has not registered yet and, once no check is pending, each
    workflow run that can still start a job. ``cancelled`` names the failing checks that were cancelled rather than
    failed, and ``head_moved`` says a wait stopped because the commit is no longer the PR's head (its state then
    describes a superseded commit).
    """

    state: str
    failing: tuple[str, ...] = ()
    pending: tuple[str, ...] = ()
    cancelled: tuple[str, ...] = ()
    head_moved: bool = False

    @property
    def passing(self) -> bool:
        return self.state == PASSING

    def describe(self, head_sha: str) -> str:
        """One sentence for the address summary, for example "CI on `abc1234`: failing (lint, test)."."""
        short = head_sha[:7]
        if self.state == PASSING:
            return f"CI on `{short}`: passing."
        if self.state == FAILING:
            # Check names are chosen by workflow authors: none may mention, link or format in SOVA's summary.
            return f"CI on `{short}`: failing ({', '.join(inert_name(n) for n in self.failing)})."
        if self.state == PENDING:
            names = ", ".join(inert_name(n) for n in self.pending) if self.pending else "no check has run yet"
            return f"CI on `{short}`: pending ({names})."
        if self.state == NO_CHECKS:
            return f"CI on `{short}`: no check ran."
        return f"CI on `{short}`: unknown (the checks, the workflow runs or what is required could not be read)."

    def to_dict(self) -> dict:
        data = {"state": self.state, "failing": list(self.failing), "pending": list(self.pending)}
        if self.head_moved:
            data["head_moved"] = True
        return data


def _is_cancelled(check: CICheck) -> bool:
    return check.is_completed and check.conclusion == CheckConclusion.CANCELLED


def _is_failing(check: CICheck) -> bool:
    return check.is_failed or _is_cancelled(check)


def classify_checks(
    checks: list[CICheck] | None, required: Collection[str] | None, unfinished: Collection[str] | None
) -> HeadCiState:
    """Fold a commit's checks and the names it is *required* to have into one state. A failing check wins.

    ``None`` for either (the lookup failed) is unknown. A required check that has not registered is pending. With
    none required, so is an empty or all-skipped list: GitHub may not have registered the checks that count yet.
    A completed check with no conclusion is pending too: it has not said it passed.

    *unfinished* names the workflow runs, read before the checks, that can still start a job: they only turn what
    would be a pass into pending, and ``None`` (the lookup failed) turns it into unknown.
    """
    if checks is None:
        return HeadCiState(UNKNOWN)
    failing = tuple(sorted(c.name for c in checks if _is_failing(c)))
    pending = tuple(sorted(c.name for c in checks if not c.is_completed or c.conclusion is None))
    if failing:
        cancelled = tuple(sorted(c.name for c in checks if _is_cancelled(c) and not c.is_failed))
        return HeadCiState(FAILING, failing=failing, pending=pending, cancelled=cancelled)
    if required is None:
        return HeadCiState(UNKNOWN)
    pending = tuple(sorted({*pending, *missing_checks(checks, required)})) or tuple(sorted(unfinished or ()))
    if pending or (not required and all(bucket(c) == "skipping" for c in checks)):
        return HeadCiState(PENDING, pending=pending)
    return HeadCiState(UNKNOWN if unfinished is None else PASSING)


async def read_head_ci_state(sha: str, required: RequiredChecks) -> HeadCiState:
    """The current CI state of ``sha``. Never raises: an unreadable or unknown commit is ``unknown``.

    Cancellation (a ``BaseException``) still propagates, so a bounded wait can stop a read in flight.
    """
    try:
        await required.prepare(sha)
        requirement_known = True
    except Exception:  # noqa: BLE001 (gh or JSON or shell errors alike; the checks may still show a failure)
        log.warning("git.head_ci.required_checks_unreadable", sha=sha[:8], pr=required.pr, exc_info=True)
        requirement_known = False
    runs = await _read_runs(sha, required) if requirement_known else None
    try:
        checks = await get_ci_checks_for_sha(sha, repo=required.repo, github_user=required.github_user)
    except UnknownCommitError:
        log.warning("git.head_ci.unknown_commit", sha=sha[:8])
        return HeadCiState(UNKNOWN)
    except Exception:  # noqa: BLE001 (gh or JSON or shell errors alike; an unreadable state is logged as unknown)
        log.warning("git.head_ci.read_failed", sha=sha[:8], exc_info=True)
        return HeadCiState(UNKNOWN)
    weighed = _weigh(sha, required, checks) if requirement_known and checks is not None else None
    # Unweighed checks still report a failure; with no names to hold them to, they never pass.
    return classify_checks(*(weighed or (checks, None)), _unfinished(runs, checks or [], required.repo))


async def _read_runs(sha: str, required: RequiredChecks) -> dict[str, HeadRun] | NoActionsError | None:
    """The runs of ``sha``, the 404 answer for :func:`_unfinished` to judge, or ``None`` when they could not be read."""
    try:
        return await required.head_runs(sha)
    except NoActionsError as exc:
        return exc
    except Exception:  # noqa: BLE001 (gh or JSON or shell errors alike; the checks may still show a failure)
        log.warning("git.head_ci.workflow_runs_unreadable", sha=sha[:8], pr=required.pr, exc_info=True)
        return None


def _unfinished(runs: dict[str, HeadRun] | NoActionsError | None, checks: list[CICheck], repo: str) -> list[str] | None:
    """The names of the *runs* that can still start a job, or ``None`` when that is not known."""
    if isinstance(runs, NoActionsError):
        return None if run_hold(runs, checks=checks, repo=repo) else []
    return None if runs is None else list(unfinished_runs(runs).values())


def _weigh(sha: str, required: RequiredChecks, checks: list[CICheck]) -> tuple[list[CICheck], list[str]] | None:
    try:
        return required.weigh(checks)
    except Exception:  # noqa: BLE001 (it weighs GitHub's own dates and links; an unexpected value is not a pass)
        log.warning("git.head_ci.required_checks_unweighed", sha=sha[:8], pr=required.pr, exc_info=True)
        return None


async def confirm_head_ci(sha: str, required: RequiredChecks) -> HeadCiState:
    """One more read of ``sha``, right before a dismissal, judged by what the PR's base branch requires now.

    A wait keeps the base branch and its rules from its first read. A retarget, a rules change or the full-suite
    label can ask for more checks since, all without moving the head. Never raises (:func:`read_head_ci_state`).
    """
    required.expire()
    return await read_head_ci_state(sha, required)


def _empty_read_limit(interval: float) -> int:
    """How many consecutive empty reads span ``NO_CHECKS_GRACE_SECONDS`` at this poll interval (at least one).

    The first read comes before any sleep, so the span takes one read more than it has intervals.
    """
    return math.ceil(NO_CHECKS_GRACE_SECONDS / interval) + 1 if interval > 0 else 1


def _settled(state: HeadCiState) -> bool:
    """Whether ``state`` ends a wait whatever the PR's head: all green, or a failure not made only of cancellations."""
    if state.state == PASSING:
        return True
    return state.state == FAILING and not set(state.failing) <= set(state.cancelled)


def _next_counts(state: HeadCiState, empty_reads: int, unknown_reads: int) -> tuple[int, int]:
    """Advance or reset the consecutive empty-read and unknown-read counters for one more read."""
    # PENDING with no pending names: no check ran on the commit (none registered, or all skipped) and none is required.
    empty = state.state == PENDING and not state.pending
    return (empty_reads + 1 if empty else 0), (unknown_reads + 1 if state.state == UNKNOWN else 0)


def _stop_state(
    state: HeadCiState, sha: str, *, empty_reads: int, empty_limit: int, unknown_reads: int
) -> HeadCiState | None:
    """The state that ends a wait on a commit still at the PR's head, or ``None`` to keep polling."""
    if state.state == FAILING:
        return state
    if empty_reads >= empty_limit:
        log.info("git.head_ci.no_checks", sha=sha[:8], reads=empty_reads)
        return HeadCiState(NO_CHECKS)
    if unknown_reads >= MAX_UNKNOWN_READS:
        log.warning("git.head_ci.unreadable", sha=sha[:8], reads=unknown_reads)
        return state
    return None


async def poll_head_ci(
    sha: str,
    required: RequiredChecks,
    *,
    interval: float = CI_POLL_INTERVAL_SECONDS,
    sleep: Callable[[float], Awaitable[object]] = asyncio.sleep,
    still_head: Callable[[], Awaitable[bool]] | None = None,
    seen: list[HeadCiState] | None = None,
    on_poll: Callable[[HeadCiState], None] | None = None,
) -> HeadCiState:
    """Poll ``sha``'s checks until one fails or all pass, appending each state read to ``seen``.

    Stops early, too, once no check has run on the commit for ``NO_CHECKS_GRACE_SECONDS`` and none is required
    (``no_checks``), or a read failed ``MAX_UNKNOWN_READS`` times in a row (``unknown``).

    Has no deadline of its own: the caller bounds it (``asyncio.timeout``). While the state is pending or
    unknown (a commit GitHub has not recorded yet), polling goes on only while ``still_head()`` says ``sha`` is
    still the PR's head; once it is not, the wait stops with ``head_moved`` set, since a superseded commit's
    checks answer nothing about the PR. A failure made only of cancelled checks is checked the same way:
    concurrency groups cancel a superseded commit's runs, which is no failure of the code.
    """
    empty_limit = _empty_read_limit(interval)
    empty_reads = unknown_reads = 0
    while True:
        state = await read_head_ci_state(sha, required)
        if seen is not None:
            seen.append(state)
        if _settled(state):
            return state
        empty_reads, unknown_reads = _next_counts(state, empty_reads, unknown_reads)
        if still_head is not None and not await still_head():
            log.info("git.head_ci.head_replaced", sha=sha[:8], state=state.state)
            return replace(state, head_moved=True)
        final = _stop_state(state, sha, empty_reads=empty_reads, empty_limit=empty_limit, unknown_reads=unknown_reads)
        if final is not None:
            return final
        if on_poll is not None:
            on_poll(state)
        await sleep(interval)


async def wait_for_head_ci(
    sha: str,
    required: RequiredChecks,
    *,
    wait_seconds: float = CI_WAIT_TIMEOUT_SECONDS,
    interval: float = CI_POLL_INTERVAL_SECONDS,
    sleep: Callable[[float], Awaitable[object]] = asyncio.sleep,
    still_head: Callable[[], Awaitable[bool]] | None = None,
    on_poll: Callable[[HeadCiState], None] | None = None,
) -> HeadCiState:
    """Poll ``sha``'s checks until one fails, all pass, or ``wait_seconds`` run out.

    Returns at once on a failing check (even with others still pending) and on an all-green head. The budget
    bounds every sleep and check read alike; when it runs out, returns the last state that was read
    successfully, which names the checks still pending, so one failed final read does not hide them (unknown
    when no read succeeded).
    """
    seen: list[HeadCiState] = []
    try:
        async with asyncio.timeout(wait_seconds):
            return await poll_head_ci(
                sha,
                required,
                interval=interval,
                sleep=sleep,
                still_head=still_head,
                seen=seen,
                on_poll=on_poll,
            )
    except TimeoutError:
        state = next((s for s in reversed(seen) if s.state != UNKNOWN), HeadCiState(UNKNOWN))
        log.info("git.head_ci.wait_timed_out", sha=sha[:8], state=state.state, pending=list(state.pending))
        return state
