"""Agent approval: spec approval/rejection, lifecycle integration.

Handles the spec approval flow (resume_from_approval, reject_spec) and
lifecycle phase linking for issue-based runs. Approving a researcher's run
approves its spec and starts the developer, never re-running SpecStep.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from sqlalchemy.exc import SQLAlchemyError

from sova.config.loader import load_config
from sova.db.session import get_session
from sova.utils.logging import get_logger
from sova.utils.process import is_process_alive

if TYPE_CHECKING:
    from sova.adapters.base import TaskAdapter, TaskState

log = get_logger(component="dashboard.control")


def _past_researched_states() -> frozenset[TaskState]:
    """The tracker states an approval never moves an issue back from."""
    from sova.adapters.base import TaskState

    return frozenset({TaskState.IN_PROGRESS, TaskState.IN_REVIEW, TaskState.ON_QA, TaskState.DONE})


async def _claim_awaiting_approval(run_id: int, target_status: str) -> tuple[dict | None, dict | None]:
    """Validate and atomically claim an awaiting_approval TaskRun.

    Loads the run, checks it exists and has status ``awaiting_approval``,
    then performs a CAS update to ``target_status``.

    Returns ``(run_data, None)`` on success where ``run_data`` contains
    ``issue_number``, ``role``, and ``pr_number``.
    Returns ``(None, error_dict)`` on validation or CAS failure.
    """
    from sqlalchemy import update

    from sova.core.state import TaskStatus
    from sova.db.models import TaskRun

    async with await get_session() as session, session.begin():
        task_run = await session.get(TaskRun, run_id)

    if task_run is None:
        return None, {"error": "not_found", "detail": f"TaskRun #{run_id} not found"}

    if task_run.status != TaskStatus.AWAITING_APPROVAL:
        return None, {
            "error": "conflict",
            "detail": f"Run #{run_id} has status '{task_run.status}', expected 'awaiting_approval'",
        }

    async with await get_session() as session, session.begin():
        result = await session.execute(
            update(TaskRun)
            .where(TaskRun.id == run_id, TaskRun.status == TaskStatus.AWAITING_APPROVAL)
            .values(status=target_status)
        )
        if result.rowcount == 0:
            return None, {
                "error": "conflict",
                "detail": f"Run #{run_id} was already claimed by another request",
            }

    return {
        "issue_number": task_run.issue_number,
        "role": task_run.role,
        "pr_number": task_run.pr_number,
    }, None


def _clear_handoff_for_issue(issue: str, caller: str) -> None:
    """Clear the handoff file for an issue, logging failures."""
    if not issue:
        return
    try:
        from sova.runs import handoff_store

        handoff_store.clear_handoff(issue=issue)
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


async def resume_from_approval(run_id: int) -> dict:
    """Resume a paused pipeline run after human approval.

    Validates that the TaskRun exists and has status ``awaiting_approval``,
    then spawns a new agent with ``resume_run_id`` pointing to the paused run; a
    researcher's run instead approves its spec and starts the developer (when its spec file is gone it resumes like
    any run, so SpecStep writes a spec to approve).
    Clears the handoff file on success to prevent stale UI buttons.

    Returns a dict with the new ``run_id``, ``resumed_from``, ``issue``, and ``role``.
    Raises appropriate errors (via returned dict) for 404 and 409 cases.
    """
    from sova.core.state import TaskStatus

    run_data, error = await _claim_awaiting_approval(run_id, TaskStatus.PENDING)
    if error:
        return error

    issue = run_data["issue_number"] or ""
    role = run_data["role"] or "developer"
    pr_number = run_data["pr_number"]

    if role == "researcher" and issue:
        project_dir = _approval_project_dir()
        if await _spec_exists(issue, project_dir):
            return await _approve_spec_and_start_developer(run_id, issue, project_dir)
        # No spec to approve (deleted, renamed, or written elsewhere): approving cannot succeed, and undoing it would
        # leave a button that never works. Resume the run instead, so SpecStep writes a spec and pauses again.
        log.warning("approve_spec.spec_missing_resuming", issue=issue, run_id=run_id)

    from sova.runs.lifecycle import start_agent

    # autonomous=False is only correct because every path into here is a person's approval (the agents router's
    # approve route, a confirmed conversation action, a person's handoff execute); an automatic approval route must
    # pass its own flag instead.
    # Spawn first, clear state second: _skip_handoff_clear prevents start_agent
    # from clearing the approval handoff before spawn succeeds
    result = await start_agent(
        issue,
        role=role,
        resume_run_id=run_id,
        pr_number=pr_number,
        force=True,
        autonomous=False,
        _skip_handoff_clear=True,
    )

    if "error" in result:
        # Revert the CAS so the approval button reappears on failure
        await _set_run_status(run_id, expected=TaskStatus.PENDING, new=TaskStatus.AWAITING_APPROVAL, ended=False)
        return result

    _clear_handoff_for_issue(issue, "resume_from_approval")

    return {
        "run_id": result["run_id"],
        "resumed_from": run_id,
        "issue": issue,
        "role": role,
    }


async def _set_run_status(run_id: int, *, expected: str, new: str, ended: bool) -> bool:
    """Move run *run_id* from *expected* to *new* (stamping or clearing ``ended_at``).

    True only when the conditional update matched a row; a database failure is logged and returns False, so a
    caller that depends on the move can tell it did not happen.
    """
    from datetime import datetime, timezone

    from sqlalchemy import update

    from sova.db.models import TaskRun

    try:
        async with await get_session() as session, session.begin():
            result = await session.execute(
                update(TaskRun)
                .where(TaskRun.id == run_id, TaskRun.status == expected)
                .values(status=new, ended_at=datetime.now(timezone.utc) if ended else None)
            )
        return bool(result.rowcount)
    except (OSError, RuntimeError, SQLAlchemyError):
        log.warning("approve_spec.run_status_failed", run_id=run_id, new=new, exc_info=True)
        return False


async def _latest_developer_run_id(issue: str) -> int | None:
    """The highest developer TaskRun id on *issue* (0 when it has none), or None when the lookup failed."""
    from sqlalchemy import func, select

    from sova.db.models import TaskRun

    try:
        async with await get_session() as session, session.begin():
            result = await session.execute(
                select(func.max(TaskRun.id)).where(TaskRun.issue_number == issue, TaskRun.role == "developer")
            )
            return result.scalar_one_or_none() or 0
    except (OSError, RuntimeError, SQLAlchemyError):
        log.warning("approve_spec.developer_baseline_failed", issue=issue, exc_info=True)
        return None


async def _live_developer_run_id(issue: str, *, after_id: int) -> int | None:
    """The id of a developer run on *issue* newer than *after_id* whose process is alive, else None.

    *after_id* is the highest developer run id before this approval started one, so a run that already existed (an
    orphaned ``running`` row, a developer someone else started) is never taken for the one this approval spawned.
    A run counts only once it has a recorded pid that is alive: ``start_agent`` inserts the row ``pending`` and
    raises before spawning when a later setup step fails, and that row is no developer.
    """
    from sqlalchemy import select

    from sova.core.state import TASK_RUN_TERMINAL
    from sova.db.models import TaskRun

    try:
        async with await get_session() as session, session.begin():
            result = await session.execute(
                select(TaskRun.id, TaskRun.pid)
                .where(
                    TaskRun.issue_number == issue,
                    TaskRun.role == "developer",
                    TaskRun.id > after_id,
                    TaskRun.status.notin_(TASK_RUN_TERMINAL),
                    TaskRun.pid.isnot(None),
                )
                .order_by(TaskRun.id.desc())
            )
            return next((run_id for run_id, pid in result.all() if is_process_alive(pid)), None)
    except (OSError, RuntimeError, SQLAlchemyError):
        log.warning("approve_spec.live_developer_lookup_failed", issue=issue, exc_info=True)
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

    Each flag is set right after its change lands; ``undo()`` reverses exactly those.
    """

    run_id: int
    issue: str
    project_dir: Path | None = None
    approved_here: bool = False  # the spec moved to approved by this call (an already-approved one is never put back)
    tracker: TaskAdapter | None = None
    prior_state: TaskState | None = None  # the issue's tracker state before the move
    moved: bool = False
    run_done: bool = False

    async def undo(self, error: dict) -> dict:
        """Put back the spec, the issue's tracker state and the run, then return *error*."""
        from sova.adapters.base import TaskState
        from sova.core.spec_utils import unapprove_spec
        from sova.core.state import TaskStatus

        if self.moved and self.prior_state is not None and self.prior_state != TaskState.RESEARCHED:
            try:
                await self.tracker.transition_state(self.issue, self.prior_state)
            except Exception:  # noqa: BLE001 (best effort: the spec and run still go back when the tracker fails)
                log.warning(
                    "approve_spec.tracker_restore_failed", issue=self.issue, state=self.prior_state, exc_info=True
                )
        if self.approved_here and not await asyncio.to_thread(unapprove_spec, self.issue, self.project_dir):
            log.error("approve_spec.unapprove_failed", issue=self.issue, run_id=self.run_id)
        run_from = TaskStatus.DONE if self.run_done else TaskStatus.PENDING
        await _set_run_status(self.run_id, expected=run_from, new=TaskStatus.AWAITING_APPROVAL, ended=False)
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
            approved = await asyncio.to_thread(approve_spec, issue, project_dir)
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
        await changes.tracker.transition_state(issue, TaskState.RESEARCHED)
        changes.moved = True
    except Exception:  # noqa: BLE001 (any tracker or config failure must put the spec and the run back)
        log.warning("approve_spec.transition_failed", issue=issue, run_id=changes.run_id, exc_info=True)
        return await changes.undo({"error": "tracker", "detail": f"Failed to transition issue #{issue} to RESEARCHED"})
    return None


async def _start_developer_after_approval(changes: _SpecApprovalChanges) -> dict:
    """Start the developer for the approved spec, putting everything back when the start fails."""
    from sova.runs.lifecycle import start_agent

    issue, run_id = changes.issue, changes.run_id
    started = {"resumed_from": run_id, "issue": issue, "role": "developer"}
    baseline = await _latest_developer_run_id(issue)
    # _skip_handoff_clear: the approval handoff stays until the developer has started, so a failed start keeps it.
    try:
        result = await start_agent(issue, role="developer", autonomous=False, _skip_handoff_clear=True)
    except Exception:  # noqa: BLE001 (a failure anywhere in the start must reconcile the spec and the run)
        log.error("approve_spec.start_raised", issue=issue, run_id=run_id, exc_info=True)
        # No baseline (its lookup failed) means no run can be shown to be this start's, so nothing counts as spawned.
        live_run_id = await _live_developer_run_id(issue, after_id=baseline) if baseline is not None else None
        if live_run_id is None:
            return await changes.undo(
                {"error": "start_failed", "detail": f"Failed to start the developer for issue #{issue}"}
            )
        # The process spawned before the failure: keep the approved spec and the finished run, as a start would.
        _clear_handoff_for_issue(issue, "resume_from_approval")
        return {"run_id": live_run_id, **started}
    if "error" in result or result.get("status") == "error":
        # One error shape for every failure here: a code the router maps, the message in ``detail``.
        return await changes.undo(
            {"error": "start_failed", "detail": str(result.get("detail") or result.get("error") or "start failed")}
        )
    _clear_handoff_for_issue(issue, "resume_from_approval")
    log.info("approve_spec.developer_started", issue=issue, spec_run_id=run_id, run_id=result.get("run_id"))
    return {"run_id": result.get("run_id"), **started}


async def _adopt_live_developer(run_id: int, issue: str) -> dict | None:
    """When a developer is already running on *issue*, finish the paused run and return that developer's run.

    The spec page's Approve can have approved the spec and started a developer without having completed this run
    yet; starting another here would run two developers on one issue. None when no developer is alive.
    """
    from sova.core.state import TaskStatus

    live_run_id = await _live_developer_run_id(issue, after_id=0)
    if live_run_id is None:
        return None
    if not await _set_run_status(run_id, expected=TaskStatus.PENDING, new=TaskStatus.DONE, ended=True):
        await _set_run_status(run_id, expected=TaskStatus.PENDING, new=TaskStatus.AWAITING_APPROVAL, ended=False)
        return {"error": "run_status", "detail": f"Failed to mark run {run_id} done"}
    _clear_handoff_for_issue(issue, "resume_from_approval")
    log.info("approve_spec.developer_already_running", issue=issue, spec_run_id=run_id, run_id=live_run_id)
    return {"run_id": live_run_id, "resumed_from": run_id, "issue": issue, "role": "developer"}


async def _approve_spec_and_start_developer(run_id: int, issue: str, project_dir: Path | None = None) -> dict:
    """Approve the spec researcher run *run_id* paused on and start the developer, as the spec page's Approve does.

    The researcher pauses only at SpecStep, and a paused step is not a completed one, so resuming the run would
    re-run SpecStep: a new model call that overwrites the spec the person just approved with a different one (new
    open questions included) and pauses again. Instead the spec file is marked approved, the issue moved to
    RESEARCHED (the developer's Gate 3), the run marked done and the developer started. *run_id* is already claimed
    (PENDING). A failure of any kind puts back what this call changed (the spec to draft, the issue to its earlier
    tracker state, the run to awaiting approval), so the Approve button comes back for a retry.
    """
    from sova.core.state import TaskStatus

    adopted = await _adopt_live_developer(run_id, issue)
    if adopted is not None:
        return adopted
    changes = _SpecApprovalChanges(run_id=run_id, issue=issue, project_dir=project_dir)
    error = await _approve_spec_file(changes)
    if error is None:
        error = await _move_issue_to_researched(changes)
    if error is not None:
        return error
    # Done before the start, as the spec page's Approve does, so the start never sees the researcher's run as live.
    if not await _set_run_status(run_id, expected=TaskStatus.PENDING, new=TaskStatus.DONE, ended=True):
        return await changes.undo(
            {"error": "run_status", "detail": f"Failed to mark run {run_id} done before starting the developer"}
        )
    changes.run_done = True
    return await _start_developer_after_approval(changes)


async def complete_awaiting_approval_by_issue(
    issue_number: str, target_status: Literal["done", "rejected"] = "done"
) -> int | None:
    """Find and transition the most recent awaiting_approval TaskRun for an issue.

    Returns the run ID that was updated, or None if no matching run was found.
    Non-fatal: logs warnings on errors but never raises.
    """
    from datetime import datetime, timezone

    from sqlalchemy import select, update

    from sova.core.state import TaskStatus
    from sova.db.models import TaskRun

    try:
        async with await get_session() as session, session.begin():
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

        async with await get_session() as session, session.begin():
            cas = await session.execute(
                update(TaskRun)
                .where(TaskRun.id == run_id, TaskRun.status == TaskStatus.AWAITING_APPROVAL)
                .values(status=target_status, ended_at=datetime.now(timezone.utc))
            )
            if cas.rowcount == 0:
                log.debug("complete_awaiting_approval.cas_failed", run_id=run_id, issue=issue_number)
                return None

        log.info("complete_awaiting_approval.done", run_id=run_id, issue=issue_number, target=target_status)
        return run_id
    except (OSError, RuntimeError, SQLAlchemyError):
        log.warning("complete_awaiting_approval.failed", issue=issue_number, exc_info=True)
        return None


async def reject_spec(run_id: int) -> dict:
    """Reject a spec and mark the awaiting_approval run as rejected.

    Validates that the TaskRun exists and has status ``awaiting_approval``,
    then transitions it to ``rejected``. Clears the handoff file on success.

    Returns a dict with ``run_id``, ``issue``, and ``status``.
    """
    from sova.core.state import TaskStatus

    run_data, error = await _claim_awaiting_approval(run_id, TaskStatus.REJECTED)
    if error:
        return error

    issue = run_data["issue_number"] or ""
    _clear_handoff_for_issue(issue, "reject_spec")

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
