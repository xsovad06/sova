"""Auto-handoff orchestration after agent completion."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy.exc import SQLAlchemyError

from sova.config.loader import load_config
from sova.db.session import get_session
from sova.runs import hooks
from sova.runs.restart_hold import RESTART_REQUIRED_CODE
from sova.runs.validation import (
    GH_LOGIN_MISMATCH,
    MEMORY_PRESSURE,
    OWNED_BY_OTHER,
    check_memory_pressure,
)
from sova.utils.logging import get_logger

if TYPE_CHECKING:
    from pathlib import Path

    from sova.ipc.handoff import DashboardHandoff, HandoffAction
    from sova.runs.pool import AgentState, ProjectAgents

log = get_logger(component="dashboard.control.handoff")

# Leads the breaker's reason when the cycle count could not be read: the alert must say "unverifiable", not
# "exhausted", since the resolver holds that PR for the user instead of routing it to Integrate.
_BUDGET_UNVERIFIABLE_PREFIX = "Address-review budget unverifiable"


async def _check_address_review_circuit_breaker(
    issue: str, pr_number: int | None, role: str | None, project_dir: Path
) -> str | None:
    """Check if the address-review circuit breaker should block auto-execution.

    Returns a reason string if blocked, None if clear. A blocked PR no longer
    needs a manual-only handoff written: resolve_next_action()'s
    review_budget_exhausted rule already resolves an over-budget PR to
    PR_REVIEW_EXHAUSTED with an Integrate action the dashboard renders
    directly (an unreadable history resolves to a user hold instead, never
    Integrate), so the caller only has to stop auto-spawning the next cycle.
    The verdict cache is invalidated before resolving, not after, so this
    call's own ``address_cycles`` reflects this run's just-completed cycle
    (already posted as a ``sova-addressed`` marker on GitHub by this point)
    rather than a pre-cycle cached count.

    Fails closed when the count could not be read at all: the cycle count now
    lives entirely in GitHub's review history, so an unreachable GitHub makes
    it unknown rather than zero, and authorizing one more cycle on an unknown
    count is how a capped loop silently runs uncapped. ``/address-pr`` step 17
    takes the same position for the same decision, and the blocked state is
    recoverable by a human click rather than a dead end.
    """
    if role != "developer" or pr_number is None:
        return None

    cfg = load_config(project_dir)
    max_cycles = cfg.pipeline.max_address_review_cycles
    if max_cycles <= 0:
        return None

    verdicts = hooks.verdicts()
    verdicts.invalidate_verdict(project_dir, pr_number)
    verdict = await verdicts.resolve_verdict_for_pr(issue, pr_number=pr_number, project_dir=project_dir, config=cfg)

    if verdict.get(verdicts.TRUNCATED_KEY):
        # More reviews than the history window holds: permanent, and far past any budget, so report it as
        # exhausted (the resolver routes it to Integrate) rather than as a transient outage to retry.
        return (
            f"Address-review budget exhausted: PR #{pr_number} on issue #{issue} has more reviews than the "
            f"history window holds, so the completed-cycle count cannot be read (max allowed: {max_cycles}). "
            f"Routed to Integrate for a manual decision."
        )

    if verdict.get(verdicts.UNRESOLVED_KEY):
        return (
            f"{_BUDGET_UNVERIFIABLE_PREFIX}: GitHub did not return the review "
            f"history for PR #{pr_number} on issue #{issue}, so the completed-cycle "
            f"count is unknown (max allowed: {max_cycles}). Held for the user: retry the "
            f"review once GitHub is reachable, rather than risking an uncapped review loop."
        )

    count = verdict.get("address_cycles", 0)
    if count >= max_cycles:
        return (
            f"Address-review budget exhausted: {count} cycles completed for "
            f"PR #{pr_number} on issue #{issue} (max allowed: {max_cycles}). "
            f"Routed to Integrate for a manual decision."
        )

    return None


def _issue_label(issue: str) -> str:
    """Render an issue number for a notification subtitle or feed title."""
    return f"#{issue}" if issue else "Agent"


def _notify_budget_exhausted(agent: AgentState, issue: str, reason: str, *, headline: str) -> None:
    """Announce an exhausted (or unverifiable) address-review budget on every configured channel.

    Routed through notify() rather than send_desktop_notification() so the
    operator's notification config (desktop toggle, Slack, email, webhook) is
    honoured and delivery stays fire-and-forget: this runs on the agent-exit
    path, which must not block on a notifier subprocess or be derailed by one
    failing before clear_handoff() runs.
    """
    try:
        from sova.ipc.notifications import NotificationKind, notify

        notify(
            load_config(agent.project_dir).notification,
            "SOVA",
            f"{agent.project_dir.name} | {reason}",
            kind=NotificationKind.NEEDS_HUMAN,
            subtitle=f"{headline.capitalize()} {_issue_label(issue)}",
            group=f"sova-{issue}" if issue else "sova",
            issue=issue or None,
            pr_number=agent.pr_number,
            run_id=agent.run_id,
            project_dir=agent.project_dir,
        )
    except Exception:  # noqa: BLE001 (best-effort: config load and the OS notifier both fail in many ways)
        log.debug("notify.failed", run_id=agent.run_id, exc_info=True)


async def _persist_completing_agent_handoff(run_id: int, handoff: "DashboardHandoff", project_dir: "Path") -> None:
    """Persist handoff details to the completing agent's TaskRun.handoff_json.

    Called from _process_auto_handoff before the file is cleared. This backstops
    write_handoff() in the subprocess, which may write to the wrong DB when the
    subprocess CWD is a linked worktree rather than the project root. Persisting
    here (dashboard context with the correct project_dir) ensures every other
    consumer of TaskRun.handoff_json (address-review, rebase, the watchdog) can
    always find it.

    Only writes if handoff_json is not already set (subprocess may have written it
    correctly when the CWD worktree fix is in place).
    """
    try:
        from sova.db.models import TaskRun

        async with await get_session(project_dir=project_dir) as session:
            async with session.begin():
                task_run = await session.get(TaskRun, run_id)
                if task_run is not None and not task_run.handoff_json and handoff.details:
                    task_run.handoff_json = handoff.details
                    log.info("auto_handoff.handoff_json_persisted", run_id=run_id, source=handoff.source)
    except (OSError, RuntimeError, SQLAlchemyError):
        log.warning("auto_handoff.handoff_json_persist_failed", run_id=run_id, exc_info=True)


# The start refusals that mean "another login owns this, or gh acts as one", recorded on the finished run.
_OWNERSHIP_REFUSALS = frozenset({OWNED_BY_OTHER, GH_LOGIN_MISMATCH})
# The finished run's handoff_json key the refusal is recorded under (an existing column: no schema change).
AUTO_HANDOFF_REFUSED_KEY = "auto_handoff_refused"


async def _record_ownership_refusal(agent: AgentState, action_id: str, result: dict) -> None:
    """Record on the finished run, and in the feed, that its auto-handoff was refused for ownership."""
    # The start's own refusal message, which names the owner (never exception text).
    refusal_message: str = result.get("error") or ""
    log.warning("auto_handoff.ownership_refused", run_id=agent.run_id, action_id=action_id, detail=refusal_message)
    hooks.emit_feed(
        f"{_issue_label(agent.issue or '')}: auto-handoff to {action_id} refused",
        severity="warning",
        detail=refusal_message,
        category="handoff",
        metadata={"issue": agent.issue, "run_id": agent.run_id, "code": result.get("code")},
    )
    if agent.run_id is None:
        return
    refusal = {
        "action_id": action_id,
        "code": result.get("code"),
        "detail": refusal_message,
        "owner": result.get("owner", ""),
    }
    try:
        from sova.db.models import TaskRun

        async with await get_session(project_dir=agent.project_dir) as session, session.begin():
            task_run = await session.get(TaskRun, agent.run_id)
            if task_run is not None:
                task_run.handoff_json = {**(task_run.handoff_json or {}), AUTO_HANDOFF_REFUSED_KEY: refusal}
    except (OSError, RuntimeError, SQLAlchemyError):
        log.warning("auto_handoff.ownership_refusal_record_failed", run_id=agent.run_id, exc_info=True)


def _slug_for_project(project_dir: Path | None, pool: ProjectAgents | None = None) -> str | None:
    """The slug of the agent pool the finished agent ran in, so its follow-up lands in that same pool.

    Resolved from the finished agent rather than the ambient contextvar: a finalize running for an adopted run has
    no request context, and two projects can share an issue number. The owning *pool* (``_wait_and_finalize()``
    holds it) wins, since two pools can share a directory (``__default__`` and the primary project's registered
    slug on a hub) and the follow-up must keep the finished run's slot limit and UI scope. Without it, a live pool
    for the directory, then ``find_slug_for_path()``. ``None`` (no ``project_dir``, or an unregistered directory
    with no pool) keeps ``start_agent()``'s default resolution.
    """
    from sova.config.registry import find_slug_for_path
    from sova.runs.pool import list_all_pools

    pools = list_all_pools()
    if pool is not None:
        owner = next((slug for slug, pa in pools.items() if pa is pool), None)
        if owner is not None:
            return owner
    if project_dir is None:
        return None
    resolved = project_dir.resolve()
    for slug, pa in pools.items():
        if pa.project_dir.resolve() == resolved:
            return slug
    return find_slug_for_path(resolved)


def _read_handoff_issue(agent: AgentState, handoff: DashboardHandoff) -> str:
    """The issue whose file the auto-handoff read *handoff* from, empty for the issue-less file of a PR-only one."""
    return str(handoff.issue or agent.issue or "").lstrip("#").strip()


def _clear_read_handoff(agent: AgentState, handoff: DashboardHandoff, data: dict) -> None:
    """Clear the handoff the auto-handoff read: its issue's file, or the issue-less file of a PR-only handoff.

    Never an empty key: a PR-only run has no issue, and clearing by it must not wipe other issues' handoffs.
    *data* is the file content that was read, so a replacement written since then stays pending.
    """
    from sova.runs import handoff_store

    issue = _read_handoff_issue(agent, handoff)
    if issue:
        handoff_store.clear_handoff(agent.project_dir, issue=issue, expected=data)
    else:
        handoff_store.clear_issueless_handoff(agent.project_dir, expected=data)


async def _start_follow_up(
    action: HandoffAction, target_issue: str, target_role: str | None, pr_num: int | None, slug: str | None
) -> object:
    """Start the follow-up of an auto-execute *action*; the caller has already cleared the handoff.

    Returns the start's result, or ``None`` when the action names nothing that can be started.
    """
    from sova.runs import handoff_store
    from sova.runs import lifecycle as agent_lifecycle

    if action.mode == "agent":
        result = await agent_lifecycle.start_agent(
            target_issue, role=target_role, pr_number=pr_num, slug=slug, autonomous=True, _skip_handoff_clear=True
        )
        log.info("auto_handoff.agent_started", result=result, slug=slug)
        return result
    if action.mode == "claude-command":
        cmd = handoff_store.command_name(action.command)
        if cmd:
            result = await agent_lifecycle.start_command(
                cmd, action.args, slug=slug, autonomous=True, _skip_handoff_clear=True
            )
            if handoff_store.start_succeeded(result):
                log.info("auto_handoff.command_started", result=result)
            return result
        return None
    log.warning("auto_handoff.unsupported_mode", mode=action.mode)
    return None


def _read_actionable_handoff(agent: AgentState) -> tuple[DashboardHandoff, dict] | None:
    """Return the handoff *agent* owns when it awaits action and names the agent's issue, else ``None``."""
    from sova.ipc.handoff import read_owned_handoff

    owned = read_owned_handoff(agent.project_dir, agent.issue, pr_number=agent.pr_number)
    if owned is None:
        return None
    handoff, data = owned
    if handoff.status != "awaiting_action":
        return None

    h_issue = str(handoff.issue).lstrip("#").strip() if handoff.issue else ""
    a_issue = str(agent.issue).lstrip("#").strip() if agent.issue else ""
    if h_issue and a_issue and h_issue != a_issue:
        log.info(
            "auto_handoff.issue_mismatch",
            run_id=agent.run_id,
            agent_issue=agent.issue,
            handoff_issue=handoff.issue,
        )
        return None
    return handoff, data


def _agent_action_target(
    action: HandoffAction, handoff: DashboardHandoff, agent: AgentState
) -> tuple[str, str | None, int | None]:
    """Return the ``(issue, role, pr_number)`` an agent-mode *action* targets, falling back to *handoff*."""
    args = action.args or {}
    raw_pr = args.get("pr") or handoff.pr_number
    target_role = args.get("role")
    target_issue = str(args.get("issue", handoff.issue)).lstrip("#").strip()
    try:
        pr_num = int(raw_pr) if raw_pr is not None else None
    except (ValueError, TypeError):
        log.warning("auto_handoff.invalid_pr_number", raw_pr=raw_pr, run_id=agent.run_id)
        pr_num = None
    return target_issue, target_role, pr_num


async def _review_already_done(action: HandoffAction, agent: AgentState, target_issue: str, pr_num: int | None) -> bool:
    """Return True when a review *action* is stale because a reviewer already ran for this PR.

    The developer may have written a "please review" handoff after the reviewer
    already completed (timing race). An "addressed" verdict is the one exception:
    it means an address cycle completed after that review, so the handoff is a
    re-review request for the new head, not a stale duplicate.
    """
    if action.id not in {"review", "review_pr"} or pr_num is None:
        return False

    verdict = await hooks.verdicts().resolve_verdict_for_pr(
        target_issue, pr_number=pr_num, project_dir=agent.project_dir
    )
    if verdict.get("has_sova_review") and verdict.get("verdict") != "addressed":
        log.info(
            "auto_handoff.review_already_done",
            run_id=agent.run_id,
            issue=target_issue,
            pr_number=pr_num,
        )
        return True
    return False


async def _address_review_budget_blocked(
    agent: AgentState, target_issue: str, target_role: str | None, pr_num: int | None
) -> bool:
    """Return True (after alerting) when the address-review circuit breaker blocks this spawn.

    No manual-only handoff is needed: resolve_next_action() already resolves an
    over-budget PR to PR_REVIEW_EXHAUSTED with Integrate, and an unreadable
    history to a user hold, so clearing the stale handoff is enough for the
    dashboard to pick up the right next action on its next poll.
    """
    reason = await _check_address_review_circuit_breaker(target_issue, pr_num, target_role, agent.project_dir)
    if not reason:
        return False
    log.warning(
        "auto_handoff.circuit_breaker",
        run_id=agent.run_id,
        issue=target_issue,
        pr_number=pr_num,
        reason=reason,
    )
    unverifiable = reason.startswith(_BUDGET_UNVERIFIABLE_PREFIX)
    headline = f"address-review budget {'unverifiable' if unverifiable else 'exhausted'}"
    hooks.emit_feed(
        f"{_issue_label(target_issue)}: {headline}",
        severity="warning",
        detail=reason,
        category="handoff",
        metadata={"issue": target_issue, "pr_number": pr_num, "run_id": agent.run_id},
    )
    _notify_budget_exhausted(agent, target_issue, reason, headline=headline)
    return True


def _manual_handoff(
    agent: AgentState, action: HandoffAction, handoff: DashboardHandoff, summary: str, *, source: str
) -> DashboardHandoff:
    """A manual-only copy of *action*, keyed by the issue *handoff* was read under so it lands in that same file."""
    from sova.ipc.handoff import DashboardHandoff, HandoffAction

    args = action.args
    if action.mode == "agent":
        # A person's start reads only the args: name the target the automatic start would have filled in.
        target_issue, _, pr_num = _agent_action_target(action, handoff, agent)
        args = {**args, "issue": target_issue}
        if pr_num is not None:
            args["pr"] = pr_num
    return DashboardHandoff(
        source=source,
        status="awaiting_action",
        issue=_read_handoff_issue(agent, handoff),
        pr_number=handoff.pr_number,
        branch=handoff.branch,
        summary=summary,
        next_actions=[
            HandoffAction(
                id=action.id,
                label=f"{action.label} (manual)",
                mode=action.mode,
                command=action.command,
                args=args,
                auto_execute=False,
            ),
        ],
    )


def _write_manual_handoff(
    agent: AgentState, action: HandoffAction, handoff: DashboardHandoff, summary: str, *, source: str
) -> None:
    """Write a manual-only copy of *action* so the user can start it once *source*'s block lifts."""
    from sova.ipc.handoff import write_handoff_file

    write_handoff_file(agent.project_dir, _manual_handoff(agent, action, handoff, summary, source=source))


def _replace_with_manual_handoff(
    agent: AgentState, action: HandoffAction, handoff: DashboardHandoff, data: dict, summary: str, *, source: str
) -> None:
    """Swap the read handoff for a manual-only copy of *action*, writing the copy before the original goes.

    A failed write (a full disk) raises with the original still pending, so the follow-up is never lost. The copy
    usually lands in the file the original was read from, so the original is archived first, as a clear archives
    it; the clear then leaves the copy, which no longer holds *data*, and removes only an original held elsewhere.
    """
    from sova.runs import handoff_store

    handoff_store.archive_read_handoff(agent.project_dir, _read_handoff_issue(agent, handoff), expected=data)
    _write_manual_handoff(agent, action, handoff, summary, source=source)
    _clear_read_handoff(agent, handoff, data)


_RESTART_HOLD_SUMMARY = (
    "Automatic start held: the server runs older code than its checkout. Restart it (sova server restart)."
)
_MEMORY_BLOCK_SUMMARY = "Memory pressure blocked auto-handoff"
# What a manual copy names as the source of its block.
_RESTART_HOLD_SOURCE = "restart_hold"
_MEMORY_GUARD_SOURCE = "memory_guard"


def _memory_pressure_blocked(agent: AgentState, action: HandoffAction, handoff: DashboardHandoff, data: dict) -> bool:
    """Return True when memory pressure blocks *action* (all modes), swapping the handoff for a manual-only one."""
    mem_block, _mem_warn = check_memory_pressure(agent.project_dir)
    if not mem_block:
        return False
    log.warning(
        "auto_handoff.memory_blocked",
        run_id=agent.run_id,
        issue=handoff.issue,
        error=mem_block.get("error", ""),
    )
    summary = mem_block.get("error", _MEMORY_BLOCK_SUMMARY)
    _replace_with_manual_handoff(agent, action, handoff, data, summary, source=_MEMORY_GUARD_SOURCE)
    return True


def _restart_hold_blocked(agent: AgentState, action: HandoffAction, handoff: DashboardHandoff, data: dict) -> bool:
    """Return True while automatic starts are held for a restart, swapping the handoff for a manual-only one.

    Checked before the handoff is cleared: the automatic follow-up would be refused (``restart_hold_refusal()``)
    after the clear and the chain lost, while a person's start from the manual copy still goes ahead (issue #1675).
    """
    from sova.runs.restart_hold import automatic_starts_held

    if not automatic_starts_held():
        return False
    log.info("auto_handoff.held_restart_required", run_id=agent.run_id, issue=handoff.issue, action_id=action.id)
    _replace_with_manual_handoff(agent, action, handoff, data, _RESTART_HOLD_SUMMARY, source=_RESTART_HOLD_SOURCE)
    return True


def _restore_refused_follow_up(
    agent: AgentState, action: HandoffAction, handoff: DashboardHandoff, summary: str, *, source: str
) -> None:
    """Put a follow-up its own start refused back as a manual action, unless a newer handoff took its place.

    A restart hold or memory pressure can begin between the check made here and the start's own, after the handoff
    was cleared: without this the chain would be lost. A handoff written since then for the issue the handoff was
    read under (a legacy file naming it included) is newer and is kept; the copy is created only while its file is
    still absent, in one step, so a handoff written between the check and the write is kept too.
    """
    from sova.ipc.handoff import read_owned_handoff
    from sova.runs.handoff_store import write_handoff_if_absent

    issue = _read_handoff_issue(agent, handoff)
    if read_owned_handoff(agent.project_dir, issue or None, pr_number=agent.pr_number) is None and (
        write_handoff_if_absent(
            agent.project_dir,
            _manual_handoff(agent, action, handoff, summary, source=source),
        )
    ):
        return
    log.info(
        "auto_handoff.newer_handoff_kept", run_id=agent.run_id, issue=issue, action_id=action.id, refused_by=source
    )


async def _settle_refused_start(
    agent: AgentState, action: HandoffAction, handoff: DashboardHandoff, result: object
) -> None:
    """Record an ownership refusal, or give back a follow-up refused for a passing condition."""
    log.warning("auto_handoff.start_refused", run_id=agent.run_id, action_id=action.id, result=result)
    if not isinstance(result, dict):
        return
    code = result.get("code")
    if code in _OWNERSHIP_REFUSALS:
        await _record_ownership_refusal(agent, action.id, result)
    elif code == RESTART_REQUIRED_CODE:
        _restore_refused_follow_up(agent, action, handoff, _RESTART_HOLD_SUMMARY, source=_RESTART_HOLD_SOURCE)
    elif code == MEMORY_PRESSURE:
        summary = result.get("error") or _MEMORY_BLOCK_SUMMARY
        _restore_refused_follow_up(agent, action, handoff, summary, source=_MEMORY_GUARD_SOURCE)


async def _run_auto_handoff(agent: AgentState, pool: ProjectAgents | None) -> None:
    """Body of ``_process_auto_handoff()``, which wraps it so no failure escapes into finalization."""
    from sova.runs.handoff_store import start_succeeded

    actionable = _read_actionable_handoff(agent)
    if actionable is None:
        return
    handoff, data = actionable

    # Persist handoff details to the completing agent's TaskRun before clearing
    # the file. Done after the mismatch guard to avoid writing a mismatched
    # issue's verdict into the completing run's handoff_json. This backstops
    # write_handoff() in the subprocess, which may write to the wrong DB when
    # the subprocess CWD is a linked worktree rather than the project root.
    if agent.run_id is not None and handoff.details:
        await _persist_completing_agent_handoff(agent.run_id, handoff, agent.project_dir)

    # Only the first auto action executes.
    action = next((a for a in handoff.next_actions if a.auto_execute), None)
    if action is None:
        return

    target_issue, target_role, pr_num = "", None, None
    if action.mode == "agent":
        target_issue, target_role, pr_num = _agent_action_target(action, handoff, agent)
        if await _review_already_done(action, agent, target_issue, pr_num) or (
            await _address_review_budget_blocked(agent, target_issue, target_role, pr_num)
        ):
            _clear_read_handoff(agent, handoff, data)
            return

    if _memory_pressure_blocked(agent, action, handoff, data) or _restart_hold_blocked(agent, action, handoff, data):
        return

    log.info(
        "auto_handoff.executing",
        run_id=agent.run_id,
        action_id=action.id,
        mode=action.mode,
        issue=handoff.issue,
    )

    issue_label = f"#{handoff.issue}" if handoff.issue else "Agent"
    hooks.emit_feed(
        f"{issue_label}: auto-handoff to {action.id}",
        category="handoff",
        metadata={"action_id": action.id, "issue": handoff.issue, "run_id": agent.run_id},
    )

    _clear_read_handoff(agent, handoff, data)
    slug = _slug_for_project(agent.project_dir, pool)
    result = await _start_follow_up(action, target_issue, target_role, pr_num, slug)
    if result is not None and not start_succeeded(result):
        await _settle_refused_start(agent, action, handoff, result)


async def _process_auto_handoff(agent: AgentState, pool: ProjectAgents | None = None) -> None:
    """Start the first ``auto_execute`` action of the handoff a completed agent left (role chaining).

    The handoff is cleared before the start: the follow-up must not read it, and a pending auto action would show
    as a button a user can click into a second start. A refused start therefore leaves nothing pending (accepted),
    except one refused for a restart hold or memory pressure, which comes back as a manual action. An issue-less
    (PR-only) agent reads only its own PR's handoff (``read_owned_handoff()``). The follow-up starts in *pool*,
    the one the agent ran in (``_slug_for_project()``).
    """
    try:
        await _run_auto_handoff(agent, pool)
    except Exception:  # noqa: BLE001 (auto-handoff is best-effort; a failure must not break finalization)
        log.warning("auto_handoff.failed", run_id=agent.run_id, exc_info=True)
