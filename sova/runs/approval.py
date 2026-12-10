"""Agent approval: spec approval/rejection, lifecycle integration.

Handles the spec approval flow (resume_from_approval, reject_spec) and
lifecycle phase linking for issue-based runs. Approving a researcher's run
approves its spec and starts the developer, never re-running SpecStep.
"""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from sqlalchemy.exc import SQLAlchemyError

from sova.config.loader import load_config
from sova.db.session import get_session
from sova.utils.logging import get_logger
from sova.utils.process import is_process_alive
from sova.utils.retry import retry_async

if TYPE_CHECKING:
    from sova.adapters.base import TaskAdapter, TaskState

log = get_logger(component="dashboard.control")

# A restore that hits a transient database error is retried this many times, with a growing pause between tries.
_RESTORE_ATTEMPTS = 3
_RESTORE_RETRY_DELAY_SECONDS = 0.2


async def _finish_despite_cancellation[T](coro: Coroutine[Any, Any, T]) -> T:
    """Run a rollback to its end even when this task is cancelled (again) while it runs, then let the cancel through.

    A rollback awaited directly inside an ``except asyncio.CancelledError`` handler is cut short by the next
    cancellation (a second ``task.cancel()`` at shutdown, or an anyio cancel scope that re-delivers on every await),
    leaving the run ``done`` with nothing resuming it and no Approve button (#1663). The rollback runs as its own task,
    which no cancellation of this one reaches; a cancellation delivered meanwhile is held until the rollback has
    finished, then raised.
    """
    task = asyncio.ensure_future(coro)
    cancelled = False
    while not task.done():
        try:
            await asyncio.wait({task})
        # Held on purpose until the rollback finishes: the cancel is raised right after the loop.
        except asyncio.CancelledError:  # NOSONAR(S7497)
            cancelled = True
    if cancelled:
        if not task.cancelled() and task.exception() is not None:
            log.warning("approval.rollback_raised", exc_info=task.exception())
        raise asyncio.CancelledError
    return task.result()


def _past_researched_states() -> frozenset[TaskState]:
    """The tracker states an approval never moves an issue back from."""
    from sova.adapters.base import TaskState

    return frozenset({TaskState.IN_PROGRESS, TaskState.IN_REVIEW, TaskState.ON_QA, TaskState.DONE})


async def _claim_awaiting_approval(
    run_id: int, target_status: str, *, db_project_dir: Path | None = None
) -> tuple[dict | None, dict | None]:
    """Validate and atomically claim an awaiting_approval TaskRun.

    *db_project_dir* names the project whose database holds the run (``get_session(project_dir)``); None opens the
    ambient one, as every helper here taking it does.

    Loads the run, checks it exists and has status ``awaiting_approval``,
    then performs a CAS update to ``target_status``, a terminal status (``ended_at`` is stamped). Never an
    intermediate one: the paused agent's process has exited, so a non-terminal run with its dead pid is what both
    dead-run sweeps (``_liveness_sweep_once``, ``recover_stale_runs``) mark interrupted (#1663).

    Returns ``(run_data, None)`` on success where ``run_data`` contains
    ``issue_number``, ``role``, ``pr_number`` and ``claimed_at`` (the ``ended_at`` this claim stamped, which tells a
    rollback its own ``done`` from one another writer set: ``_restore_awaiting_approval``).
    Returns ``(None, error_dict)`` on validation or CAS failure.
    """
    from datetime import timezone

    from sqlalchemy import update

    from sova.core.state import TaskStatus
    from sova.db.models import APPROVAL_CLAIMED_KEY, TaskRun

    async with await get_session(db_project_dir) as session, session.begin():
        task_run = await session.get(TaskRun, run_id)

    if task_run is None:
        return None, {"error": "not_found", "detail": f"TaskRun #{run_id} not found"}

    if task_run.status != TaskStatus.AWAITING_APPROVAL:
        return None, {
            "error": "conflict",
            "detail": f"Run #{run_id} has status '{task_run.status}', expected 'awaiting_approval'",
        }

    claimed_at = datetime.now(timezone.utc)
    try:
        async with await get_session(db_project_dir) as session, session.begin():
            result = await session.execute(
                update(TaskRun)
                .where(TaskRun.id == run_id, TaskRun.status == TaskStatus.AWAITING_APPROVAL)
                .values(status=target_status, ended_at=claimed_at)
            )
            if result.rowcount == 0:
                return None, {
                    "error": "conflict",
                    "detail": f"Run #{run_id} was already claimed by another request",
                }
            if target_status == TaskStatus.DONE:
                # The engine's pause notice announced this run; approving it is the person's own act, so the paused
                # process's exit summary, should it exit after this claim, must not announce a finish (#1663).
                claimed = await session.get(TaskRun, run_id)
                if claimed is not None:
                    claimed.assessment_json = {**(claimed.assessment_json or {}), APPROVAL_CLAIMED_KEY: True}
    except asyncio.CancelledError:
        # A cancellation can land while the commit is in flight, after the database applied it but before the caller
        # got *claimed_at*: no caller rollback runs then. The restore is keyed by this claim's own stamp, so it is a
        # no-op when the commit never applied.
        if target_status == TaskStatus.DONE:
            await _finish_despite_cancellation(
                _restore_awaiting_approval(run_id, claimed_at, caller="claim", db_project_dir=db_project_dir)
            )
        raise

    return {
        "issue_number": task_run.issue_number,
        "role": task_run.role,
        "pr_number": task_run.pr_number,
        "claimed_at": claimed_at,
    }, None


def _clear_handoff_for_issue(issue: str, caller: str, project_dir: Path | None = None) -> None:
    """Clear the handoff file for an issue in *project_dir* (None: the default project), logging failures."""
    if not issue:
        return
    try:
        from sova.runs import handoff_store

        handoff_store.clear_handoff(project_dir=project_dir, issue=issue)
    except (OSError, ValueError):
        log.debug(f"{caller}.clear_handoff_failed", issue=issue, exc_info=True)


def _approval_project_dir() -> Path | None:
    """The project this approval acts on, resolved once the way the other dashboard services do.

    The spec file, the tracker config and the paused run all belong to it, so every step of an approval takes this
    one value instead of each resolving its own. None (no project named anywhere) leaves each callee's own default.
    """
    from sova.config.context import resolve_project_dir_or_none
    from sova.runs.pool import get_default_project_dir

    return resolve_project_dir_or_none(default_project_dir=get_default_project_dir())


async def resume_from_approval(run_id: int, project_dir: Path | None = None) -> dict:
    """Resume a paused pipeline run after human approval.

    Validates that the TaskRun exists and has status ``awaiting_approval``,
    then spawns a new agent with ``resume_run_id`` pointing to the paused run; a
    researcher's run instead approves its spec and starts the developer (when its spec file is gone it resumes like
    any run, so SpecStep writes a spec to approve).
    Clears the handoff file on success to prevent stale UI buttons.

    The paused run is claimed straight to ``done``: its work continues in the new run (``resumed_from_id``), and a
    run still awaiting approval or pending would be marked interrupted by a dead-run sweep while the approval works
    (#1663). ``sova run --resume`` accepts a ``done`` source run. Any failure after the claim, an exception resolving
    the project or the spec and a cancellation included, puts it back to ``awaiting_approval``, so the Approve button
    comes back for a retry, unless the start spawned its agent before failing (a live run of the role newer than the
    start's baseline), which keeps the claim like a start would. Each rollback runs to its end even when the task is
    cancelled again meanwhile (``_finish_despite_cancellation``).

    *project_dir* is the project a caller already resolved (the approve route's): every database read and write of
    the approval opens it explicitly, so the approval never depends on ambient state a single-project server may not
    have. None resolves the project here (``_approval_project_dir``) and opens the ambient database.

    Returns a dict with the new ``run_id``, ``resumed_from``, ``issue``, and ``role``.
    Raises appropriate errors (via returned dict) for 404 and 409 cases.
    """
    from sova.core.state import TaskStatus

    run_data, error = await _claim_awaiting_approval(run_id, TaskStatus.DONE, db_project_dir=project_dir)
    if error:
        return error

    issue = run_data["issue_number"] or ""
    role = run_data["role"] or "developer"
    claimed_at = run_data.get("claimed_at")

    if role == "researcher" and issue:
        try:
            spec_project_dir = project_dir if project_dir is not None else _approval_project_dir()
            spec_found = await _spec_exists(issue, spec_project_dir)
        except asyncio.CancelledError:
            await _finish_despite_cancellation(
                _restore_awaiting_approval(
                    run_id, claimed_at, caller="resume_from_approval", db_project_dir=project_dir
                )
            )
            raise
        except Exception:  # noqa: BLE001 (any project or spec lookup failure must bring the approval button back)
            log.error("resume_from_approval.spec_lookup_raised", issue=issue, run_id=run_id, exc_info=True)
            await _finish_despite_cancellation(
                _restore_awaiting_approval(
                    run_id, claimed_at, caller="resume_from_approval", db_project_dir=project_dir
                )
            )
            return {"error": "start_failed", "detail": f"Failed to look up the spec for issue #{issue}"}
        if spec_found:
            return await _approve_spec_and_start_developer(
                run_id, issue, spec_project_dir, claimed_at=claimed_at, db_project_dir=project_dir
            )
        # No spec to approve (deleted, renamed, or written elsewhere): approving cannot succeed, and undoing it would
        # leave a button that never works. Resume the run instead, so SpecStep writes a spec and pauses again.
        log.warning("approve_spec.spec_missing_resuming", issue=issue, run_id=run_id)

    return await _resume_claimed_run(run_id, issue, role, run_data["pr_number"], claimed_at, db_project_dir=project_dir)


async def _resume_claimed_run(
    run_id: int,
    issue: str,
    role: str,
    pr_number: int | None,
    claimed_at: datetime | None,
    *,
    db_project_dir: Path | None = None,
) -> dict:
    """Start the agent that resumes the claimed run *run_id*, putting the run back when the start fails."""
    from sova.runs.lifecycle import start_agent

    started = {"resumed_from": run_id, "issue": issue, "role": role}
    # The highest run of this role before the start (read inside the try below), so a run the start spawned before
    # failing can be told apart from one that already existed. No issue, a failed lookup or a lookup cut short means
    # no run can be shown to be this start's.
    baseline: int | None = None
    # autonomous=False is only correct because every path into here is a person's approval (the agents router's
    # approve route, a confirmed conversation action, a person's handoff execute); an automatic approval route must
    # pass its own flag instead.
    # Spawn first, clear state second: _skip_handoff_clear prevents start_agent
    # from clearing the approval handoff before spawn succeeds
    try:
        # Inside the protected scope: a cancellation while the lookup suspends must still bring the button back.
        baseline = await _latest_run_id(issue, role, db_project_dir=db_project_dir) if issue else None
        result = await start_agent(
            issue,
            role=role,
            resume_run_id=run_id,
            pr_number=pr_number,
            force=True,
            autonomous=False,
            _skip_handoff_clear=True,
        )
    except asyncio.CancelledError:
        # A cancelled approval must not leave the run finished with nothing resuming it and no Approve button.
        log.warning("resume_from_approval.start_cancelled", issue=issue, run_id=run_id)
        await _finish_despite_cancellation(
            _restore_unless_spawned(run_id, claimed_at, issue, role, baseline, db_project_dir=db_project_dir)
        )
        raise
    except Exception:  # noqa: BLE001 (a start failing in any way must bring the approval button back)
        log.error("resume_from_approval.start_raised", issue=issue, run_id=run_id, exc_info=True)
        live_run_id = await _finish_despite_cancellation(
            _restore_unless_spawned(run_id, claimed_at, issue, role, baseline, db_project_dir=db_project_dir)
        )
        if live_run_id is None:
            return {"error": "start_failed", "detail": f"Failed to start the {role} for issue #{issue}"}
        # The process spawned before the failure: keep the claim, as a start would, so no second agent is started.
        _clear_handoff_for_issue(issue, "resume_from_approval", db_project_dir)
        return {"run_id": live_run_id, **started}

    if "error" in result:
        # Revert the claim so the approval button reappears on failure
        unconfirmed = await _finish_despite_cancellation(
            _restore_awaiting_approval(run_id, claimed_at, caller="resume_from_approval", db_project_dir=db_project_dir)
        )
        if unconfirmed:
            # The refusal is not the whole story: the Approve button may not have come back (a database error).
            detail = f"{result.get('detail', '')} The run could not be put back to awaiting approval.".strip()
            return {**result, "detail": detail, "restore_unconfirmed": True}
        return result

    _clear_handoff_for_issue(issue, "resume_from_approval", db_project_dir)

    return {"run_id": result["run_id"], **started}


async def _restore_unless_spawned(
    run_id: int,
    claimed_at: datetime | None,
    issue: str,
    role: str,
    baseline: int | None,
    *,
    db_project_dir: Path | None = None,
) -> int | None:
    """Put the claimed run back unless the failed start spawned its agent; that agent's run id, else None."""
    live_run_id = await _spawned_run_id(issue, role, baseline, db_project_dir=db_project_dir)
    if live_run_id is None:
        await _restore_awaiting_approval(
            run_id, claimed_at, caller="resume_from_approval", db_project_dir=db_project_dir
        )
    return live_run_id


async def _spawned_run_id(
    issue: str, role: str, baseline: int | None, *, db_project_dir: Path | None = None
) -> int | None:
    """A live *role* run on *issue* newer than *baseline* (one a failed start spawned), else None (no baseline too)."""
    if baseline is None:
        return None
    return await _live_run_id(issue, role=role, after_id=baseline, db_project_dir=db_project_dir)


async def _restore_awaiting_approval(
    run_id: int, claimed_at: datetime | None, *, caller: str, db_project_dir: Path | None = None
) -> bool:
    """Put a run an approval claimed back from ``done`` to ``awaiting_approval``, so its Approve button returns.

    Only from this claim's own ``done``: the status and the ``ended_at`` the claim stamped (*claimed_at*) must both
    still match. Any other status was written by someone else after the claim (a stop, a reject), and a ``done`` with
    another ``ended_at`` was too (the spec page's Approve finishing the run while it starts a developer); both are
    kept. *claimed_at* None (a caller with no stamp) matches on the status alone. A restore that does not happen is
    logged with the status found, since the run then has no Approve button. *caller* names the flow in the log.
    Returns True only when every attempt hit a database error, so whether the run was put back is unknown.
    """
    from sqlalchemy import update

    from sova.core.state import TaskStatus
    from sova.db.models import TaskRun

    conditions = [TaskRun.id == run_id, TaskRun.status == TaskStatus.DONE]
    if claimed_at is not None:
        conditions.append(TaskRun.ended_at == claimed_at)

    async def _restore() -> tuple[bool, str | None]:
        """(True, None) when the run was put back, else (False, the status found instead)."""
        async with await get_session(db_project_dir) as session, session.begin():
            result = await session.execute(
                update(TaskRun).where(*conditions).values(status=TaskStatus.AWAITING_APPROVAL, ended_at=None)
            )
            if result.rowcount:
                return True, None
            run = await session.get(TaskRun, run_id)
            return False, run.status if run is not None else None

    def _log_db_failure(attempt: int, *_retry: object) -> None:
        log.warning("approval.run_restore_db_failed", run_id=run_id, caller=caller, attempt=attempt, exc_info=True)

    # A transient database error (a locked file, a dropped connection) must not strand the claimed run.
    db_errors = (OSError, RuntimeError, SQLAlchemyError)
    try:
        restored, found = await retry_async(
            _restore,
            attempts=_RESTORE_ATTEMPTS,
            base_delay=_RESTORE_RETRY_DELAY_SECONDS,
            retry_on=db_errors,
            on_retry=_log_db_failure,
        )
    except db_errors:
        _log_db_failure(_RESTORE_ATTEMPTS)
        log.error("approval.run_restore_failed", run_id=run_id, caller=caller, found=None, unconfirmed=True)
        return True
    if restored:
        return False
    log.error("approval.run_restore_failed", run_id=run_id, caller=caller, found=found, unconfirmed=False)
    return False


async def _latest_run_id(issue: str, role: str = "developer", *, db_project_dir: Path | None = None) -> int | None:
    """The highest *role* TaskRun id on *issue* (0 when it has none), or None when the lookup failed."""
    from sqlalchemy import func, select

    from sova.db.models import TaskRun

    try:
        async with await get_session(db_project_dir) as session, session.begin():
            result = await session.execute(
                select(func.max(TaskRun.id)).where(TaskRun.issue_number == issue, TaskRun.role == role)
            )
            return result.scalar_one_or_none() or 0
    except (OSError, RuntimeError, SQLAlchemyError):
        log.warning("approval.run_baseline_failed", issue=issue, role=role, exc_info=True)
        return None


async def _live_run_id(
    issue: str, *, role: str = "developer", after_id: int, db_project_dir: Path | None = None
) -> int | None:
    """The id of a *role* run on *issue* newer than *after_id* whose process is alive, else None.

    *after_id* is the highest run id of the role before this approval started one, so a run that already existed (an
    orphaned ``running`` row, a developer someone else started) is never taken for the one this approval spawned.
    A run counts only once it has a recorded pid that is alive: ``start_agent`` inserts the row ``pending`` and
    raises before spawning when a later setup step fails, and that row is no agent.
    """
    from sqlalchemy import select

    from sova.core.state import TASK_RUN_TERMINAL
    from sova.db.models import TaskRun

    try:
        async with await get_session(db_project_dir) as session, session.begin():
            result = await session.execute(
                select(TaskRun.id, TaskRun.pid)
                .where(
                    TaskRun.issue_number == issue,
                    TaskRun.role == role,
                    TaskRun.id > after_id,
                    TaskRun.status.notin_(TASK_RUN_TERMINAL),
                    TaskRun.pid.isnot(None),
                )
                .order_by(TaskRun.id.desc())
            )
            return next((run_id for run_id, pid in result.all() if is_process_alive(pid)), None)
    except (OSError, RuntimeError, SQLAlchemyError):
        log.warning("approval.live_run_lookup_failed", issue=issue, role=role, exc_info=True)
        return None


async def _spec_exists(issue: str, project_dir: Path | None) -> bool:
    """Whether *issue* has a spec file to approve."""
    from sova.core.spec_utils import read_spec

    try:
        return await asyncio.to_thread(read_spec, issue, project_dir) is not None
    except Exception:  # noqa: BLE001 (an unreadable spec goes to the approval path, which puts the run back itself)
        log.warning("approve_spec.spec_lookup_failed", issue=issue, exc_info=True)
        return True


@dataclass
class _SpecApprovalChanges:
    """What an approval of the spec researcher run *run_id* paused on has changed so far, so it can be put back.

    Each flag is set right after its change lands; ``undo()`` reverses exactly those. The run itself was claimed
    to ``done`` (at *claimed_at*) before any of them, so ``undo()`` puts it back to awaiting approval, unless a
    developer is already running on the issue. ``undo()`` runs once: a second call (the outer cancellation handler
    after an inner failure path already undid) returns its error without repeating any reversal.
    """

    run_id: int
    issue: str
    project_dir: Path | None = None
    claimed_at: datetime | None = None
    db_project_dir: Path | None = None  # the database holding the run (None: the ambient one)
    approved_here: bool = False  # the spec moved to approved by this call (an already-approved one is never put back)
    tracker: TaskAdapter | None = None
    prior_state: TaskState | None = None  # the issue's tracker state before the move
    moved: bool = False  # the move to RESEARCHED was attempted, so it may have partly landed
    undone: bool = False
    pending_write: asyncio.Future[dict] | None = None  # the worker thread's spec write, until it has settled

    async def undo(self, error: dict) -> dict:
        """Put back the spec, the issue's tracker state and the run, then return *error*.

        A developer already running on the issue (the spec page's Approve started one while this approval failed)
        wins instead: putting the spec back to draft and the Approve button back would offer a second developer on
        an issue that has one, so that developer's run is returned, as ``_adopt_live_developer`` would. Runs to its
        end even when the task is cancelled meanwhile, and only once.
        """
        if self.undone:
            return error
        self.undone = True
        return await _finish_despite_cancellation(self._undo(error))

    async def _undo(self, error: dict) -> dict:
        from sova.adapters.base import TaskState
        from sova.core.spec_utils import unapprove_spec

        adopted = await _adopt_live_developer(self.run_id, self.issue, db_project_dir=self.db_project_dir)
        if adopted is not None:
            return adopted
        if self.moved and self.prior_state is not None and self.prior_state != TaskState.RESEARCHED:
            try:
                await self.tracker.transition_state(self.issue, self.prior_state)
            except Exception:  # noqa: BLE001 (best effort: the spec and run still go back when the tracker fails)
                log.warning(
                    "approve_spec.tracker_restore_failed", issue=self.issue, state=self.prior_state, exc_info=True
                )
        if self.approved_here and not await asyncio.to_thread(unapprove_spec, self.issue, self.project_dir):
            log.error("approve_spec.unapprove_failed", issue=self.issue, run_id=self.run_id)
        if await _restore_awaiting_approval(
            self.run_id, self.claimed_at, caller="approve_spec", db_project_dir=self.db_project_dir
        ):
            # As the generic resume path reports it: the Approve button may not have come back (a database error).
            detail = f"{error.get('detail', '')} The run could not be put back to awaiting approval.".strip()
            return {**error, "detail": detail, "restore_unconfirmed": True}
        return error


async def _approve_spec_file(changes: _SpecApprovalChanges) -> dict | None:
    """Mark the issue's spec approved; the error (with everything put back) on failure, None on success.

    A spec already approved (the spec page's Approve landed but its run update did not, or an earlier attempt could
    not put the spec back to draft) is accepted as is: refusing it would leave the run awaiting approval with
    nothing a person could press to move it.
    """
    from sova.core.spec_utils import approve_spec, read_spec

    issue, project_dir = changes.issue, changes.project_dir
    try:
        existing = await asyncio.to_thread(read_spec, issue, project_dir)
        if existing is None or existing.get("status") != "approved":
            # Set first: approve_spec() raising after its write must still put the spec back.
            changes.approved_here = True
            # Shielded: a cancellation leaves the worker thread running, and the rollback waits for it to settle
            # (_confirm_approved_here) before it reads the spec, so a late write is never missed.
            changes.pending_write = asyncio.ensure_future(asyncio.to_thread(approve_spec, issue, project_dir))
            approved = await asyncio.shield(changes.pending_write)
            if "error" in approved:
                changes.approved_here = False
                return await changes.undo({"error": "conflict", "detail": approved["error"]})
    except Exception:  # noqa: BLE001 (a failure anywhere in the approval must put the spec and the run back)
        log.error("approve_spec.approve_raised", issue=issue, run_id=changes.run_id, exc_info=True)
        # Raised before its write, the spec is still a draft and there is nothing to put back.
        await _confirm_approved_here(changes)
        return await changes.undo({"error": "spec", "detail": f"Failed to approve the spec for issue #{issue}"})
    return None


async def _confirm_approved_here(changes: _SpecApprovalChanges) -> None:
    """Keep ``approved_here`` only when the spec on disk really reads approved (unreadable: assume it does)."""
    from sova.core.spec_utils import read_spec

    pending = changes.pending_write
    if pending is not None and not pending.done():
        await asyncio.wait({pending})
    if pending is not None and not pending.cancelled():
        pending.exception()  # retrieved: a write that raised is handled by the read below, not by a loop warning
    if not changes.approved_here:
        return
    try:
        current = await asyncio.to_thread(read_spec, changes.issue, changes.project_dir)
    except Exception:  # noqa: BLE001 (an unreadable spec keeps the flag, so the rollback still tries)
        return
    changes.approved_here = current is not None and current.get("status") == "approved"


async def _move_issue_to_researched(changes: _SpecApprovalChanges) -> dict | None:
    """Move the issue to RESEARCHED (the developer's Gate 3); the error (everything put back) on failure, else None."""
    from sova.adapters import create_adapter
    from sova.adapters.base import TaskState

    issue = changes.issue
    try:
        changes.tracker = create_adapter(load_config(changes.project_dir))
        # Unreadable: abort before moving anything, since a failed start could not put the state back and the issue
        # would stay RESEARCHED with its spec back at draft.
        changes.prior_state = await changes.tracker.get_state(issue)
        if changes.prior_state in _past_researched_states():
            return None  # already further along: moving it to RESEARCHED would take it backward
        # Set first: a cancellation during the awaited move (the adapter writes the state label before it moves the
        # board item) must still put the prior state back.
        changes.moved = True
        await changes.tracker.transition_state(issue, TaskState.RESEARCHED)
    except Exception:  # noqa: BLE001 (any tracker or config failure must put the spec and the run back)
        log.warning("approve_spec.transition_failed", issue=issue, run_id=changes.run_id, exc_info=True)
        return await changes.undo({"error": "tracker", "detail": f"Failed to transition issue #{issue} to RESEARCHED"})
    return None


async def _start_developer_after_approval(changes: _SpecApprovalChanges) -> dict:
    """Start the developer for the approved spec, putting everything back when the start fails."""
    from sova.runs.lifecycle import start_agent

    issue, run_id = changes.issue, changes.run_id
    started = {"resumed_from": run_id, "issue": issue, "role": "developer"}
    # _skip_handoff_clear: the approval handoff stays until the developer has started, so a failed start keeps it.
    baseline: int | None = None
    try:
        baseline = await _latest_run_id(issue, db_project_dir=changes.db_project_dir)
        result = await start_agent(issue, role="developer", autonomous=False, _skip_handoff_clear=True)
    except Exception:  # noqa: BLE001 (a failure anywhere in the start must reconcile the spec and the run)
        log.error("approve_spec.start_raised", issue=issue, run_id=run_id, exc_info=True)
        # No baseline (its lookup failed) means no run can be shown to be this start's, so nothing counts as spawned.
        live_run_id = await _spawned_run_id(issue, "developer", baseline, db_project_dir=changes.db_project_dir)
        if live_run_id is None:
            return await changes.undo(
                {"error": "start_failed", "detail": f"Failed to start the developer for issue #{issue}"}
            )
        # The process spawned before the failure: keep the approved spec and the finished run, as a start would.
        _clear_handoff_for_issue(issue, "resume_from_approval", changes.db_project_dir)
        return {"run_id": live_run_id, **started}
    if "error" in result or result.get("status") == "error":
        # One error shape for every failure here: a code the router maps, the message in ``detail``.
        return await changes.undo(
            {"error": "start_failed", "detail": str(result.get("detail") or result.get("error") or "start failed")}
        )
    _clear_handoff_for_issue(issue, "resume_from_approval", changes.db_project_dir)
    log.info("approve_spec.developer_started", issue=issue, spec_run_id=run_id, run_id=result.get("run_id"))
    return {"run_id": result.get("run_id"), **started}


async def _adopt_live_developer(run_id: int, issue: str, *, db_project_dir: Path | None = None) -> dict | None:
    """When a developer is already running on *issue*, return that developer's run (the paused run is already done).

    The spec page's Approve can have approved the spec and started a developer without having completed this run
    yet; starting another here would run two developers on one issue. None when no developer is alive.
    """
    live_run_id = await _live_run_id(issue, after_id=0, db_project_dir=db_project_dir)
    if live_run_id is None:
        return None
    _clear_handoff_for_issue(issue, "resume_from_approval", db_project_dir)
    log.info("approve_spec.developer_already_running", issue=issue, spec_run_id=run_id, run_id=live_run_id)
    return {"run_id": live_run_id, "resumed_from": run_id, "issue": issue, "role": "developer"}


async def _approve_spec_and_start_developer(
    run_id: int,
    issue: str,
    project_dir: Path | None = None,
    *,
    claimed_at: datetime | None = None,
    db_project_dir: Path | None = None,
) -> dict:
    """Approve the spec researcher run *run_id* paused on and start the developer, as the spec page's Approve does.

    The researcher pauses only at SpecStep, and a paused step is not a completed one, so resuming the run would
    re-run SpecStep: a new model call that overwrites the spec the person just approved with a different one (new
    open questions included) and pauses again. Instead the spec file is marked approved, the issue moved to
    RESEARCHED (the developer's Gate 3) and the developer started. *run_id* is already claimed and done, as the spec
    page's Approve leaves it, so neither the start nor a dead-run sweep sees the researcher's exited run as live. A
    failure of any kind, an unexpected exception included, puts back what this call changed (the spec to draft, the
    issue to its earlier tracker state, the run to awaiting approval), so the Approve button comes back for a retry,
    unless a developer is already running on the issue. A cancellation is a failure too: it puts the same back, then
    propagates.
    """
    changes = _SpecApprovalChanges(
        run_id=run_id, issue=issue, project_dir=project_dir, claimed_at=claimed_at, db_project_dir=db_project_dir
    )
    try:
        adopted = await _adopt_live_developer(run_id, issue, db_project_dir=db_project_dir)
        if adopted is not None:
            return adopted
        error = await _approve_spec_file(changes)
        if error is None:
            error = await _move_issue_to_researched(changes)
        if error is not None:
            return error
        return await _start_developer_after_approval(changes)
    except asyncio.CancelledError:
        log.warning("approve_spec.cancelled", issue=issue, run_id=run_id)
        await _finish_despite_cancellation(_undo_after_interruption(changes, {"error": "cancelled"}))
        raise
    except Exception:  # noqa: BLE001 (whatever an approval step raises must put the spec and the run back)
        log.error("approve_spec.raised", issue=issue, run_id=run_id, exc_info=True)
        return await _finish_despite_cancellation(
            _undo_after_interruption(
                changes, {"error": "start_failed", "detail": f"Failed to start the developer for issue #{issue}"}
            )
        )


async def _undo_after_interruption(changes: _SpecApprovalChanges, error: dict) -> dict:
    """Undo an approval cut short mid-step, first checking whether the spec write really landed."""
    if changes.undone:
        return error
    await _confirm_approved_here(changes)
    return await changes.undo(error)


async def complete_awaiting_approval_by_issue(
    issue_number: str, target_status: Literal["done", "rejected"] = "done", *, project_dir: Path | None = None
) -> int | None:
    """Find and transition the most recent awaiting_approval TaskRun for an issue in *project_dir*'s database.

    None opens the ambient database (``get_session()``); a route passes the project it resolved.

    Returns the run ID that was updated, or None if no matching run was found.
    Non-fatal: logs warnings on errors but never raises.
    """
    from datetime import datetime, timezone

    from sqlalchemy import select, update

    from sova.core.state import TaskStatus
    from sova.db.models import APPROVAL_CLAIMED_KEY, TaskRun

    try:
        async with await get_session(project_dir) as session, session.begin():
            stmt = (
                select(TaskRun.id)
                .where(
                    TaskRun.issue_number == issue_number.lstrip("#").strip(),
                    TaskRun.role == "researcher",
                    TaskRun.status == TaskStatus.AWAITING_APPROVAL,
                )
                .order_by(TaskRun.started_at.desc(), TaskRun.id.desc())
                .limit(1)
            )
            result = await session.execute(stmt)
            run_id = result.scalar_one_or_none()

        if run_id is None:
            return None

        async with await get_session(project_dir) as session, session.begin():
            cas = await session.execute(
                update(TaskRun)
                .where(TaskRun.id == run_id, TaskRun.status == TaskStatus.AWAITING_APPROVAL)
                .values(status=target_status, ended_at=datetime.now(timezone.utc))
            )
            if cas.rowcount == 0:
                log.debug("complete_awaiting_approval.cas_failed", run_id=run_id, issue=issue_number)
                return None
            if target_status == TaskStatus.DONE:
                # As the handoff approval does: the engine's pause notice was the announcement, so the exit summary
                # of the paused process must not announce a finish for this person's own act (#1663).
                claimed = await session.get(TaskRun, run_id)
                if claimed is not None:
                    claimed.assessment_json = {**(claimed.assessment_json or {}), APPROVAL_CLAIMED_KEY: True}

        log.info("complete_awaiting_approval.done", run_id=run_id, issue=issue_number, target=target_status)
        return run_id
    except (OSError, RuntimeError, SQLAlchemyError):
        log.warning("complete_awaiting_approval.failed", issue=issue_number, exc_info=True)
        return None


async def reject_spec(run_id: int, project_dir: Path | None = None) -> dict:
    """Reject a spec and mark the awaiting_approval run as rejected.

    *project_dir* names the project whose database holds the run and whose handoff is cleared (None: the ambient one).

    Validates that the TaskRun exists and has status ``awaiting_approval``,
    then transitions it to ``rejected``. Clears the handoff file on success.

    Returns a dict with ``run_id``, ``issue``, and ``status``.
    """
    from sova.core.state import TaskStatus

    run_data, error = await _claim_awaiting_approval(run_id, TaskStatus.REJECTED, db_project_dir=project_dir)
    if error:
        return error

    issue = run_data["issue_number"] or ""
    _clear_handoff_for_issue(issue, "reject_spec", project_dir)

    return {"run_id": run_id, "issue": issue, "status": "rejected"}


# Lifecycle integration -------------------------------------------------------


async def _link_run_to_lifecycle(
    run_id: int,
    issue: str,
    _role: str,
    project_dir: Path,
    *,
    pr_number: int | None = None,  # noqa: ARG001
) -> None:
    """Link a newly created TaskRun to an IssueLifecycle."""
    try:
        from sova.db.models import TaskRun
        from sova.runs.issue_lifecycle import link_task_run_to_lifecycle

        async with await get_session(project_dir=project_dir) as session:
            async with session.begin():
                run = await session.get(TaskRun, run_id)
                if run:
                    await link_task_run_to_lifecycle(session, run)
    except (OSError, RuntimeError, SQLAlchemyError):
        log.warning("lifecycle.link_failed", run_id=run_id, issue=issue, exc_info=True)


async def _finalize_lifecycle_phase(
    run_id: int,
    exit_code: int,
    cost: float,
    project_dir: Path,
) -> None:
    """Update lifecycle phase status after a run completes."""
    try:
        from sova.runs.issue_lifecycle import finalize_phase_from_run

        async with await get_session(project_dir=project_dir) as session:
            async with session.begin():
                await finalize_phase_from_run(session, run_id, exit_code, cost)
    except (OSError, RuntimeError, SQLAlchemyError):
        log.warning("lifecycle.finalize_failed", run_id=run_id, exc_info=True)
