"""Agent finalization: wait-and-finalize, crash recovery, merge queue checks.

Handles what happens when an agent process exits: DB finalization, outcome
validation, merge queue monitoring, crash recovery cleanup, and auto-handoff.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

from sqlalchemy.exc import SQLAlchemyError

from sova.config.loader import load_config
from sova.config.models import CodexConfig
from sova.core.output import OutputWriter
from sova.core.state import TASK_RUN_TERMINAL, TaskStatus
from sova.db.session import get_session
from sova.git.merge import delete_remote_branch, handle_merged_pr_issues, handle_post_merge_state
from sova.git.pr import get_pr_branch
from sova.ipc.control import EXIT_OUTCOME_UNKNOWN, FileAgentProcess
from sova.runs import hooks
from sova.runs.context import (
    _resolve_issue_from_pr,
)
from sova.runs.db import (
    _downgrade_to_failed,
    _engine_announced_failure,
    _engine_announced_finish,
    _engine_announced_pause,
    _finalize_task_run,
    _get_task_run_status,
)
from sova.runs.outcome import (
    _validate_command_outcome,
    _validate_pipeline_outcome,
    _validate_triage_outcome,
)
from sova.runs.pool import (
    AgentState,
    CompletedAgent,
    ProjectAgents,
)
from sova.runs.validation import (
    _check_pr_merged_on_failure,
)
from sova.utils.logging import get_logger
from sova.utils.process import stop_process
from sova.work.state import waiting_clause

log = get_logger(component="dashboard.control")

_MERGE_ROLES = frozenset({"integrate-pr"})

_DB_TERMINAL_POLL_INTERVAL = 30.0

# How long finalization waits for the stderr reader to drain an exited process before storing its tail.
_STDERR_DRAIN_TIMEOUT_S = 5.0

# How long an agent stopped by the server's shutdown gets to exit before it is killed.
_SHUTDOWN_GRACE_S = 2.0

# Upper bound on how long finalization waits for the output reader to finish
# draining an already-exited process, used when the spawning runtime declared
# no timeout of its own (AgentRuntime.stream_reader_drain_timeout() returned
# None). Only applies to runtimes whose failures are reported through the
# stream (see _drain_stream_reader). Derived from CodexConfig's own field
# default rather than a second hardcoded literal, since Codex is currently
# the only runtime that sets stream_reader_drain_timeout() and a config
# default drifting from this fallback would be confusing to debug.
_READER_DRAIN_TIMEOUT = CodexConfig.model_fields["reader_drain_timeout"].default

# Runs whose exit this module already invalidated the Work caches for, with when (#1534). The status producer sees
# the same run leave the active set a tick later and skips its own invalidation for it (``finalized_run_ids()``),
# so one exit refetches the PR list once, not twice. Remembered long enough to outlast that tick.
_FINALIZED_RUN_MEMORY_SECONDS = 60.0
_finalized_runs: dict[int, float] = {}


def _remember_finalized(run_id: int) -> None:
    now = time.monotonic()
    for stale in [rid for rid, at in _finalized_runs.items() if now - at > _FINALIZED_RUN_MEMORY_SECONDS]:
        del _finalized_runs[stale]
    _finalized_runs[run_id] = now


def finalized_run_ids() -> frozenset[int]:
    """The runs whose exit the dashboard's finalize invalidated the Work caches for within the last minute."""
    now = time.monotonic()
    return frozenset(rid for rid, at in _finalized_runs.items() if now - at <= _FINALIZED_RUN_MEMORY_SECONDS)


async def _crash_recovery_cleanup(agent: AgentState) -> None:
    """Clean up branch and issue state when merge succeeded but agent crashed."""
    from sova.adapters import create_adapter

    if not agent.pr_number:
        log.warning("finalize.crash_recovery_no_pr", issue=agent.issue)
        return

    cfg = load_config(agent.project_dir)
    repo = cfg.github_repo
    github_user = cfg.github_user

    if not repo:
        log.warning("finalize.crash_recovery_no_github_repo", pr=agent.pr_number)
        return

    branch_name = await get_pr_branch(
        agent.pr_number,
        repo=repo,
        github_user=github_user,
    )

    if branch_name:
        deleted = await delete_remote_branch(
            branch_name,
            repo=repo,
            github_user=github_user,
        )
        if deleted:
            log.info(
                "finalize.crash_recovery_branch_deleted",
                pr=agent.pr_number,
                branch=branch_name,
            )
    else:
        log.warning(
            "finalize.crash_recovery_branch_lookup_failed",
            pr=agent.pr_number,
        )

    if cfg.task_source.type == "github":
        # The PR body decides which issues the merge finishes, never agent.issue: a merge agent
        # started for an issue the PR is only "Part of" must leave that issue open (#1340).
        merged = await handle_merged_pr_issues(
            agent.pr_number,
            post_merge_state=cfg.integration.post_merge_state,
            repo=repo,
            github_user=github_user,
            adapter=create_adapter(cfg),
            project_dir=agent.project_dir,
        )
        log.info(
            "finalize.crash_recovery_issues_handled",
            pr=agent.pr_number,
            actions=merged.describe(cfg.integration.post_merge_state) if merged is not None else None,
        )
        if merged is not None and merged.has_failures:
            # A failed move or a workflow label left on a closed issue must not pass as handled (#1425).
            log.warning(
                "finalize.crash_recovery_issues_need_attention",
                pr=agent.pr_number,
                failed=merged.failed,
                labels_left=merged.labels_left,
            )
        return

    issue_number = agent.issue or await _resolve_issue_from_pr(
        agent.pr_number,
        agent.project_dir,
    )

    if not issue_number:
        log.warning(
            "finalize.crash_recovery_no_issue_number",
            pr=agent.pr_number,
            had_agent_issue=bool(agent.issue),
        )
        return

    adapter = create_adapter(cfg)
    await handle_post_merge_state(
        issue_number,
        post_merge_state=cfg.integration.post_merge_state,
        repo=repo,
        github_user=github_user,
        adapter=adapter,
        project_dir=agent.project_dir,
    )
    log.info(
        "finalize.crash_recovery_state_transitioned",
        pr=agent.pr_number,
        issue=issue_number,
        state=cfg.integration.post_merge_state,
    )


async def _check_merge_queue_on_failure(
    agent: AgentState,
    run_id: int | None,
    status: str,
    exit_code: int,
) -> tuple[str, int]:
    """Check if the PR is in a merge queue after a merge-role agent fails.

    If the PR is queued, creates a MergeQueueEntry for the background
    monitor and marks the run as "done" (the agent's work succeeded;
    the merge is tracked). Returns the updated (status, exit_code).
    """
    try:
        from sova.git.merge import get_merge_queue_status
        from sova.runs.merge_queue import create_merge_queue_entry

        cfg = load_config(agent.project_dir)
        repo = cfg.github_repo
        if not repo:
            return status, exit_code

        queue_status = await get_merge_queue_status(
            agent.pr_number,
            repo=repo,
            github_user=cfg.github_user,
        )
        if not queue_status.in_queue:
            return status, exit_code

        branch = ""
        try:
            from sova.utils.gh import resolve_gh_env
            from sova.utils.shell import run

            env = await resolve_gh_env(cfg.github_user)
            result = await run(
                "gh",
                "pr",
                "view",
                str(agent.pr_number),
                "--repo",
                repo,
                "--json",
                "headRefName",
                "--jq",
                ".headRefName",
                env=env,
            )
            if result.success and result.stdout.strip():
                branch = result.stdout.strip()
        except (RuntimeError, OSError):
            log.debug("finalize.merge_queue_branch_lookup_failed", pr=agent.pr_number, exc_info=True)

        await create_merge_queue_entry(
            pr_number=agent.pr_number,
            repo=repo,
            project_dir=agent.project_dir or Path.cwd(),
            issue_number=agent.issue,
            task_run_id=run_id,
            github_user=cfg.github_user,
            branch_name=branch,
        )

        hooks.emit_feed(
            f"PR #{agent.pr_number} enqueued in merge queue (monitored)",
            severity="info",
            detail=f"Agent exited but merge queue monitor is tracking PR #{agent.pr_number}",
            category="merge_queue",
            metadata={"pr_number": agent.pr_number, "repo": repo},
        )

        log.info(
            "finalize.pr_in_merge_queue",
            run_id=run_id,
            pr=agent.pr_number,
            queue_state=queue_status.state,
        )
        return TaskStatus.DONE, 0
    except Exception:  # noqa: BLE001 (merge-queue probe spans config, DB and gh; failure keeps the original status)
        log.debug("finalize.merge_queue_check_failed", run_id=run_id, exc_info=True)
        return status, exit_code


async def _is_run_terminal_in_db(run_id: int, project_dir: Path | None) -> bool:
    """Check if a TaskRun has reached terminal status in the database.

    Safety net: detects when the subprocess has finalized the DB record
    but the process is still alive (e.g., cleanup hang, stuck I/O).
    """
    from sova.db.models import TaskRun

    try:
        async with await get_session(project_dir=project_dir) as session:
            task_run = await session.get(TaskRun, run_id)
            if task_run is None:
                return True
            return task_run.status in TASK_RUN_TERMINAL
    except Exception:  # noqa: BLE001 (safety-net check must fail open, not crash the finalize watchdog)
        log.debug("finalize.terminal_check_failed", run_id=run_id, exc_info=True)
        return False


async def _check_merge_queue_marker_file(agent: AgentState, run_id: int | None) -> None:
    """Check for a merge-queue.json marker written by the agent command.

    When an agent writes .claude/agent-control/merge-queue.json after
    enqueuing a PR, create a MergeQueueEntry proactively so the monitor
    tracks it even if the agent exits cleanly.
    """
    project_dir = agent.project_dir
    if project_dir is None:
        return

    control_dir = Path(project_dir) / ".claude" / "agent-control"
    if not control_dir.exists():
        return

    # Support both per-PR naming (merge-queue-{N}.json) and legacy shared file
    marker_paths = list(control_dir.glob("merge-queue-*.json"))
    legacy_path = control_dir / "merge-queue.json"
    if legacy_path.exists():
        marker_paths.append(legacy_path)

    if not marker_paths:
        return

    for marker_path in marker_paths:
        try:
            data = json.loads(marker_path.read_text(encoding="utf-8"))
            pr_number = data.get("pr_number")
            repo = data.get("repo", "")
            issue_number = data.get("issue_number")
            branch_name = data.get("branch_name", "")

            if not pr_number or not repo:
                marker_path.unlink(missing_ok=True)
                continue

            from sova.runs.merge_queue import create_merge_queue_entry

            await create_merge_queue_entry(
                pr_number=int(pr_number),
                repo=repo,
                project_dir=project_dir,
                issue_number=str(issue_number) if issue_number else None,
                task_run_id=run_id,
                github_user=data.get("github_user", ""),
                branch_name=branch_name,
            )

            hooks.emit_feed(
                f"PR #{pr_number} enqueued in merge queue (monitored)",
                severity="info",
                category="merge_queue",
                metadata={"pr_number": pr_number, "repo": repo},
            )

            log.info("finalize.merge_queue_marker_processed", pr=pr_number, repo=repo)

            marker_path.unlink(missing_ok=True)
        except Exception:  # noqa: BLE001 (one bad marker file must not abort finalization)
            log.debug("finalize.merge_queue_marker_failed", path=str(marker_path), exc_info=True)


async def _wait_with_terminal_check(agent: AgentState) -> int:
    """Wait for process exit, killing the process if its DB record becomes terminal.

    For direct-spawn pipeline runs, this is a safety net: if the process
    hangs after finalizing the DB record, it gets killed. For Claude-based
    spawns (reviewer, commands), it also catches the case where sova run
    finalizes but the outer claude -p wrapper is stuck.
    """
    while True:
        try:
            return await asyncio.wait_for(agent.process.wait(), timeout=_DB_TERMINAL_POLL_INTERVAL)
        except TimeoutError:
            pass

        if await _is_run_terminal_in_db(agent.run_id, agent.project_dir):
            log.warning(
                "finalize.db_terminal_process_alive",
                run_id=agent.run_id,
                pid=agent.process.pid,
            )
            try:
                await agent.process.stop(timeout=5.0, cause="hang_cleanup", requester="finalize_watchdog")
            except Exception:  # noqa: BLE001 (fall through to SIGKILL regardless of why the graceful stop failed)
                log.warning("finalize.graceful_stop_failed", run_id=agent.run_id, exc_info=True)
                try:
                    agent.process._proc.kill()
                except OSError:
                    pass
                else:
                    try:
                        await asyncio.wait_for(agent.process._proc.wait(), timeout=3.0)
                    except (TimeoutError, asyncio.CancelledError):
                        pass
            rc = agent.process.returncode
            return rc if rc is not None else -1


def _resolve_reader_drain_timeout(agent: AgentState) -> float:
    """Return the drain timeout resolved at spawn time, or the module default.

    ``agent.stream_reader_drain_timeout`` is set once, at spawn time, from
    ``AgentRuntime.stream_reader_drain_timeout()`` (see sova/ipc/runtime.py):
    never read here from config, so finalization never blocks the event loop
    on a TOML+DB load. ``None`` means the spawning runtime declared no tuning
    of its own (every runtime except Codex today), so the module default
    applies.
    """
    return agent.stream_reader_drain_timeout if agent.stream_reader_drain_timeout is not None else _READER_DRAIN_TIMEOUT


def _log_if_task_failed(task: asyncio.Task, run_id: int | None) -> None:
    """Log a completed task's exception, if any, without re-raising it."""
    if not task.cancelled() and (exc := task.exception()) is not None:
        log.warning("finalize.reader_task_failed", run_id=run_id, exc_info=exc)


async def _drain_stream_reader(agent: AgentState) -> None:
    """Wait for the output reader to finish consuming an exited process's output.

    Runtimes such as Codex can report terminal failures in the JSONL stream.
    The reader polls an output file and may still have lines to consume when
    ``process.wait()`` returns. Triage also drains output so an unsuccessful
    CLI exit can include the captured diagnostic in its run record.

    The reader is never cancelled here: it terminates on its own once the
    process has exited and the output is drained, and cancelling it would
    discard captured output. A drain that overruns the bound is logged and
    finalization continues on the exit code alone.
    """
    task = agent.reader_task
    if task is None:
        return
    if task.done():
        # The reader finished before we got here (e.g. it crashed before
        # _wait_and_finalize reached this point). Still surface its
        # exception: an already-completed task must not be treated as
        # "nothing to check" just because there is nothing left to await.
        _log_if_task_failed(task, agent.run_id)
        return
    timeout = _resolve_reader_drain_timeout(agent)
    done, _pending = await asyncio.wait({task}, timeout=timeout)
    if not done:
        log.warning("finalize.reader_drain_timeout", run_id=agent.run_id)
        return
    _log_if_task_failed(next(iter(done)), agent.run_id)


async def _persist_stderr_tail(agent: AgentState, run_id: int) -> None:
    """Store the stderr a run's engine never wrote, appended after the engine's own rows.

    A run whose ``sova run`` process persists its own output has no dashboard writer, so a traceback or a failure
    before the engine opened its writer (config load, import error) would otherwise survive only in memory. The
    process has exited and the engine closed its writer, so a short-lived writer here is the only one active and its
    rows land after the engine's in order.
    """
    if agent.output_writer is not None:
        return
    task = agent.stderr_task
    if task is not None and not task.done():
        await asyncio.wait({task}, timeout=_STDERR_DRAIN_TIMEOUT_S)
    if not agent.stderr_tail:
        return
    writer = OutputWriter(agent.project_dir, run_id)
    try:
        for text in agent.stderr_tail:
            writer.write_line(text)
        await writer.close()
    except (OSError, RuntimeError, SQLAlchemyError):
        log.warning("finalize.stderr_tail_persist_failed", run_id=run_id, exc_info=True)


async def _announce_agent_finished(agent: AgentState, *, status_changed: bool, status: str) -> None:
    """Invalidate the source caches again, rebuild the work snapshots and tell connected dashboards an agent exited.

    The source caches were already invalidated before the terminal status was written (``_wait_and_finalize``),
    but a rebuild started in between could still read the run as active, or cache the task labels from before the
    rollback ``_finalize_task_run()`` applies to a failed, interrupted or stopped run. So the queue and this run's
    verdict are dropped again here, and ``hooks.work_items_changed()`` rebuilds the snapshots from what is now
    stored. The PR list is not: the rollback changes task labels, not PRs, and refetching it again would cost a
    second ``gh pr list`` and per-PR review reads for the same exit.

    ``agent_finished`` is sent on every exit, including when the run had already
    reached a terminal status on its own (a researcher writing awaiting_approval,
    or the inner ``sova run`` finalizing first), since that is exactly when
    ``status_changed`` is False and the Tasks list still needs to refresh.
    ``graph_invalidated`` keeps its narrower contract: only a status this
    finalization actually transitioned.

    The ``agent_finished`` payload carries ``status``/``run_id``/``issue``/
    ``pr_number``/``role`` so the client can fire a terminal-state browser
    notification from this event: the periodic ``status_update`` broadcast is
    built from ``get_all_agent_statuses()``, which only ever selects
    non-terminal ``TaskRun`` rows, so a finished run never appears there with
    its terminal status for the client to observe.
    """
    hooks.work_items_changed(agent.project_dir, agent.pr_number, prs=False)
    try:
        await hooks.broadcast_event(
            "agent_finished",
            agent.project_dir,
            extra={
                "run_id": agent.run_id,
                "status": status,
                "issue": agent.issue,
                "pr_number": agent.pr_number,
                "role": agent.role,
            },
        )
        if status_changed:
            await hooks.broadcast_event("graph_invalidated", agent.project_dir)
    except Exception:  # noqa: BLE001 (best-effort UI notification must not crash finalization)
        log.debug("ws.agent_finished_broadcast_failed", run_id=agent.run_id, exc_info=True)


# TaskRun statuses where the run waits on a person: the engine inside the agent process already sent the
# NEEDS_HUMAN push, so the exit-time summary must not claim a failure or a finish.
_WAITING_ON_HUMAN_STATUSES = frozenset({TaskStatus.AWAITING_APPROVAL, TaskStatus.PAUSED, TaskStatus.REJECTED})


def _exit_notification_kind(
    exit_code: int,
    *,
    announced_status: str | None,
    outcome_downgraded: bool,
    status_changed: bool,
    decisions_left: int | None = 0,
) -> str:
    """The ntfy kind of the exit-time summary, keyed on the run's recorded status before the exit code.

    The agent CLI exits 0 for an approval pause and 1 for a failed step, so the exit code alone misreports both.
    Only outcomes the engine did not announce reach here (``_engine_already_announced``): an ``awaiting_approval``
    whose pause notice was not delivered is NEEDS_HUMAN, since a person must act on it; a ``failed`` is every
    other way a run ends up failed (crash, setup error, validation downgrade, a command writing its own status),
    so it is FAILED. A recorded ``done`` is FINISHED only when this finalize wrote it (``status_changed``):
    otherwise a command recorded it and already reported. A user stop is INFO: the user did it. The exit code
    decides only when no status is recorded.
    """
    from sova.ipc.notifications import NotificationKind

    if outcome_downgraded:
        return NotificationKind.FAILED
    if announced_status == TaskStatus.AWAITING_APPROVAL:
        # Reaches a send only when the engine's pause notice was not delivered (_engine_already_announced).
        return NotificationKind.NEEDS_HUMAN
    if announced_status in _WAITING_ON_HUMAN_STATUSES or announced_status == TaskStatus.STOPPED:
        return NotificationKind.INFO
    if announced_status == TaskStatus.FAILED:
        return NotificationKind.FAILED
    if announced_status == TaskStatus.DONE and decisions_left != 0:
        # An address-pr run that did its work and left findings only a person can decide, or (None) may have: a
        # FINISHED notice, which the ntfy filter drops by default, would hide that nobody knows.
        return NotificationKind.NEEDS_HUMAN
    if announced_status == TaskStatus.DONE:
        return NotificationKind.FINISHED if status_changed else NotificationKind.INFO
    if announced_status == TaskStatus.INTERRUPTED:
        return NotificationKind.FAILED
    return NotificationKind.FINISHED if exit_code == 0 else NotificationKind.FAILED


def _engine_already_announced(
    *,
    announced_status: str | None,
    engine_announced_failure: bool,
    engine_announced_finish: bool,
    engine_announced_pause: bool,
    outcome_downgraded: bool,
    status_changed: bool,
) -> bool:
    """Whether the engine inside the agent process already announced this outcome, on every channel.

    Only ntfy filters by kind, so an INFO exit summary still rang the desktop (and reached Slack, email and the
    webhook) a second time for the same event (#1663). ``awaiting_approval`` is first written only by the engine's
    approval pause, which notifies and then stores ``PAUSE_ANNOUNCED_KEY``; a worker that died between the two leaves
    no marker, so the pause is announced here. The one other writer, a failed approval's rollback
    (``approval._restore_awaiting_approval``), only puts back a run its claim took from ``awaiting_approval``, which
    keeps the marker of the pause it restores. A ``failed`` or ``done`` carrying an announced marker (the
    FailureRecord's; the run's ``FINISH_ANNOUNCED_KEY`` from the engine or ``APPROVAL_CLAIMED_KEY`` from a person's
    approval) was already announced, whatever the role. A ``done`` this finalize wrote, and a validation downgrade,
    change the outcome the engine saw, so they are always announced here.
    """
    if outcome_downgraded:
        return False
    if announced_status == TaskStatus.AWAITING_APPROVAL:
        return engine_announced_pause
    if announced_status == TaskStatus.FAILED:
        return engine_announced_failure
    return announced_status == TaskStatus.DONE and not status_changed and engine_announced_finish


async def _stop_on_shutdown(agent: AgentState) -> None:
    """End an agent that no later server could adopt.

    Only lifespan shutdown cancels the finalize task. Under a service manager (systemd, launchd) the server is
    restarted and a file-backed agent, which runs in its own session with its output in files, outlives it: leave
    it for the next server to adopt (recover_stale_runs). An interactive server has no successor, so it stops its
    agents like a pipe-backed one, whose pipes die with it anyway.
    """
    from sova.utils.service_manager import agents_outlive_server

    if isinstance(agent.process, FileAgentProcess) and agents_outlive_server():
        log.info("finalize.cancelled_agent_left_running", run_id=agent.run_id, pid=agent.process.pid)
    elif agent.process.is_running:
        await stop_process(agent.process._proc, grace=_SHUTDOWN_GRACE_S)


async def _recover_merge_result(agent: AgentState, status: str, exit_code: int) -> tuple[str, int]:
    """The status and exit code of a failed run, corrected when it is a merge run whose PR merged or is queued."""
    cmd_name = agent.role.removeprefix("command:").removeprefix("/").split()[0]
    if cmd_name not in _MERGE_ROLES:
        return status, exit_code
    if not await _check_pr_merged_on_failure(agent.pr_number, agent.project_dir):
        return await _check_merge_queue_on_failure(agent, agent.run_id, status, exit_code)

    log.info("finalize.merge_succeeded_despite_crash", run_id=agent.run_id, pr=agent.pr_number, exit_code=exit_code)
    try:
        await _crash_recovery_cleanup(agent)
    except Exception:  # noqa: BLE001 (cleanup is best-effort; finalization must complete regardless)
        log.warning("finalize.crash_recovery_cleanup_failed", pr=agent.pr_number, exc_info=True)
    return TaskStatus.DONE, 0


async def _drain_exit_output(agent: AgentState) -> None:
    """Let the readers consume what the exited process printed, where its status depends on that output."""
    # A runtime stream parser (e.g. Codex's) may report a terminal failure
    # event (turn.failed/error) through the JSONL stream rather than through
    # the exit code. The reader has to have consumed that event before it can
    # be read here, so drain it first; see _drain_stream_reader.
    if agent.stream_parser is not None or agent.role == "triage":
        await _drain_stream_reader(agent)
    if agent.role == "triage" and agent.stderr_task is not None:
        await asyncio.wait({agent.stderr_task}, timeout=_STDERR_DRAIN_TIMEOUT_S)


async def _check_triage_exit(agent: AgentState, exit_code: int) -> tuple[int, str | None]:
    """The exit code of a triage run, corrected when it exited cleanly without its work, and the reason.

    Triage has no inner workflow to set a terminal DB status. Verify the tracker
    before publishing any successful status, feed event or notification.
    """
    if exit_code != 0 or agent.role != "triage":
        return exit_code, None
    validation = await _validate_triage_outcome(agent.run_id, agent)
    if validation.failure_reason is None:
        return exit_code, None
    return EXIT_OUTCOME_UNKNOWN if validation.network_blocked else 1, validation.failure_reason


async def _resolve_exit(agent: AgentState, exit_code: int) -> tuple[str, int, str | None]:
    """The run's status, its corrected exit code and, for a triage run that did not do its work, the reason."""
    run_id = agent.run_id
    await _drain_exit_output(agent)

    # Only act when the exit code alone would otherwise report success: a
    # nonzero exit code already finalizes as "failed" below, and re-acting
    # here would double-report the same failure.
    if agent.stream_failure and exit_code == 0:
        log.warning("finalize.stream_reported_failure", run_id=run_id, detail=agent.stream_failure)
        exit_code = 1

    exit_code, triage_error = await _check_triage_exit(agent, exit_code)

    if exit_code == 0:
        status = TaskStatus.DONE
    else:
        status = TaskStatus.INTERRUPTED if exit_code == EXIT_OUTCOME_UNKNOWN else TaskStatus.FAILED
        if agent.pr_number is not None:
            status, exit_code = await _recover_merge_result(agent, status, exit_code)

    if exit_code == 0 and agent.pr_number is not None:
        await _check_merge_queue_marker_file(agent, run_id)
    return status, exit_code, triage_error


async def _store_run_output(agent: AgentState) -> None:
    """Flush what the run printed and used, before its record becomes terminal."""
    from sova.runs.resource import _finalize_resource_monitoring

    if agent.output_writer:
        try:
            await agent.output_writer.close()
        except (OSError, RuntimeError, SQLAlchemyError):
            log.warning("output_writer.close_failed", run_id=agent.run_id, exc_info=True)

    await _persist_stderr_tail(agent, agent.run_id)
    await _finalize_resource_monitoring(agent)


async def _downgrade_unproven_run(agent: AgentState) -> str | None:
    """Validate that a cleanly exited run did its work, and return the status it was downgraded to if not.

    A command can exit 0 without its core work (address-pr with no pushed commit, review-pr with no posted review).
    """
    run_id = agent.run_id
    validation = await _validate_command_outcome(run_id, agent)
    failure_reason = validation.failure_reason
    # A validation that could not reach GitHub proves nothing about the
    # run, so it is recorded as "interrupted" rather than "failed". The
    # pipeline validator is local and has no such ambiguity.
    network_blocked = validation.network_blocked
    if not failure_reason:
        failure_reason = await _validate_pipeline_outcome(run_id, agent)
        network_blocked = False
    if not failure_reason:
        agent.decisions_left = validation.decisions_left
        return None
    status = TaskStatus.INTERRUPTED if network_blocked else TaskStatus.FAILED
    await _downgrade_to_failed(run_id, failure_reason, agent.project_dir, status=status)
    log.warning("agent.outcome_validation_failed", run_id=run_id, reason=failure_reason, status=status)
    return status


async def _outcome_already_announced(
    agent: AgentState, announced_status: str, *, outcome_downgraded: bool, status_changed: bool
) -> bool:
    """``_engine_already_announced()``, reading from the database only the marker the recorded status needs."""
    run_id, project_dir = agent.run_id, agent.project_dir
    return _engine_already_announced(
        announced_status=announced_status,
        engine_announced_failure=announced_status == TaskStatus.FAILED
        and not outcome_downgraded
        and await _engine_announced_failure(run_id, project_dir),
        engine_announced_finish=announced_status == TaskStatus.DONE
        and not status_changed
        and not outcome_downgraded
        and await _engine_announced_finish(run_id, project_dir),
        engine_announced_pause=announced_status == TaskStatus.AWAITING_APPROVAL
        and not outcome_downgraded
        and await _engine_announced_pause(run_id, project_dir),
        outcome_downgraded=outcome_downgraded,
        status_changed=status_changed,
    )


def _exit_message(agent: AgentState, announced_status: str, *, exit_code: int, cost: float) -> tuple[str, str]:
    """The verb and the text of the notice on how a run ended."""
    project = agent.project_dir.name
    if announced_status == TaskStatus.AWAITING_APPROVAL:
        # The engine's pause notice never went out (its worker exited first): a person must still hear of it.
        return "paused", f"{project} | Awaiting approval"
    if exit_code != 0:
        return "failed", f"{project} | Exit code {exit_code}"
    parts = [project]
    if agent.decisions_left is None:
        parts.append("Could not check whether findings wait for your decision")
    elif agent.decisions_left:
        parts.append(waiting_clause(agent.decisions_left))
    if cost:
        parts.append(f"${cost:.4f}")
    return "finished", " | ".join(parts)


async def _notify_exit(
    agent: AgentState,
    announced_status: str,
    *,
    exit_code: int,
    cost: float,
    outcome_downgraded: bool,
    status_changed: bool,
) -> None:
    """Tell a person how the run ended, unless its engine already did or the outcome is unknown."""
    from sova.ipc.notifications import notify

    run_id = agent.run_id
    already_announced = await _outcome_already_announced(
        agent, announced_status, outcome_downgraded=outcome_downgraded, status_changed=status_changed
    )
    cfg = load_config(agent.project_dir)
    if exit_code == EXIT_OUTCOME_UNKNOWN:
        # Not a confirmed failure: the run is recorded "interrupted", and blaming it would be a guess.
        log.info("notify.skipped_outcome_unknown", run_id=run_id)
        return
    if already_announced:
        log.info("notify.skipped_already_announced", run_id=run_id, status=announced_status)
        if exit_code != 0 and announced_status != TaskStatus.FAILED:
            # A pause or finish was announced, yet the process then exited abnormally (a failed run exits non-zero
            # by design): nothing for a person to act on beyond the notice they had, but the exit is logged.
            log.warning(
                "agent.abnormal_exit_after_announced_outcome",
                run_id=run_id,
                exit_code=exit_code,
                status=announced_status,
            )
        return

    verb, message = _exit_message(agent, announced_status, exit_code=exit_code, cost=cost)
    role_label = agent.role.split(":")[-1].replace("-", " ").title()
    issue_label = f"#{agent.issue}" if agent.issue else role_label
    notify(
        cfg.notification,
        "SOVA",
        message,
        kind=_exit_notification_kind(
            exit_code,
            announced_status=announced_status,
            outcome_downgraded=outcome_downgraded,
            status_changed=status_changed,
            decisions_left=agent.decisions_left,
        ),
        subtitle=f"{role_label} {verb} {issue_label}",
        group=f"sova-{agent.issue or agent.role or 'run'}",
        issue=agent.issue or None,
        pr_number=agent.pr_number,
        run_id=run_id,
        project_dir=agent.project_dir,
    )


def _schedule_telemetry_push(agent: AgentState) -> None:
    """Send the run to the telemetry hub in the background, if one is configured."""
    try:
        from sova.runs.resource import _background_tasks

        cfg = load_config(agent.project_dir)
        if cfg.telemetry.hub_url and agent.run_id:
            from sova.runs.telemetry_push import push_telemetry

            task = asyncio.create_task(push_telemetry(agent.run_id, agent.project_dir, cfg))
            _background_tasks.add(task)
            task.add_done_callback(_background_tasks.discard)
    except Exception:  # noqa: BLE001 (telemetry scheduling is best-effort and must not block finalization)
        log.debug("telemetry.schedule_failed", run_id=agent.run_id, exc_info=True)


async def _wait_and_finalize(pa: ProjectAgents, agent: AgentState) -> None:
    """Wait for the process to exit, then finalize the DB record."""
    from sova.runs.handoff import _process_auto_handoff

    if agent.process is None:
        return

    try:
        exit_code = await _wait_with_terminal_check(agent)
    except asyncio.CancelledError:
        await _stop_on_shutdown(agent)
        raise
    run_id = agent.run_id
    status, exit_code, triage_error = await _resolve_exit(agent, exit_code)
    cost = agent.last_result_cost or 0.0
    await _store_run_output(agent)

    # Before the terminal status is written: the status producer reloads the board as soon as it sees the run
    # leave the active set, and that reload must not be answered from caches this run made stale (#1534). Remembered,
    # so the producer seeing the same exit does not refetch the PR list a second time.
    _remember_finalized(run_id)
    hooks.work_items_changed(agent.project_dir, agent.pr_number)

    # Finalize the DB record BEFORE removing from pa.agents so the
    # liveness sweep (which skips managed run_ids) cannot race us and
    # stamp the run "interrupted" in the window between pop and finalize.
    finalize_kwargs = {"outcome_error": triage_error} if triage_error is not None else {}
    status_changed = await _finalize_task_run(run_id, exit_code=exit_code, agent=agent, **finalize_kwargs)

    outcome_downgraded = False
    if exit_code == 0 and run_id and agent.role != "triage":
        if downgraded_to := await _downgrade_unproven_run(agent):
            status, exit_code, outcome_downgraded = downgraded_to, 1, True

    async with pa._lock:
        pa.agents.pop(run_id, None)
        pa.recently_completed.append(
            CompletedAgent(run_id=run_id, issue=agent.issue, role=agent.role, status=status, cost=cost)
        )

    # After the pop, so a client refetching on these events no longer sees the
    # agent as running. The broadcast status comes from the DB, not the local
    # exit-code-derived variable: a deliberate stop, an external signal, or a
    # run that was already terminal before this finalize call (rejected,
    # paused, awaiting_approval) all diverge from "done"/"failed" above.
    announced_status = await _get_task_run_status(run_id, agent.project_dir)
    if announced_status is None:
        announced_status = status
    await _announce_agent_finished(agent, status_changed=status_changed, status=announced_status)

    # Finalize lifecycle phase (only for issue-based runs)
    if agent.issue:
        from sova.runs.approval import _finalize_lifecycle_phase

        await _finalize_lifecycle_phase(run_id, exit_code, agent.last_result_cost or 0.0, agent.project_dir)

    try:
        await _notify_exit(
            agent,
            announced_status,
            exit_code=exit_code,
            cost=cost,
            outcome_downgraded=outcome_downgraded,
            status_changed=status_changed,
        )
    except Exception:  # noqa: BLE001 (notification is best-effort; config and OS notifier both fail in many ways)
        log.debug("notify.failed", run_id=run_id, exc_info=True)

    log.info("agent.completed", run_id=run_id, issue=agent.issue, status=status, cost=cost)
    _schedule_telemetry_push(agent)

    if exit_code == 0:
        await _process_auto_handoff(agent, pa)
