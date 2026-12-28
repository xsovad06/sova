"""Stale run detection, PID liveness checks, and interrupted run management."""

from __future__ import annotations

import asyncio
import os
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from cachetools import TTLCache
from sqlalchemy.exc import SQLAlchemyError

from sova.config.loader import load_config
from sova.core.state import TASK_RUN_TERMINAL, TaskStatus
from sova.db.session import get_session
from sova.runs import hooks
from sova.runs.adopt import (
    _find_pr_completion_handoff,
    _read_result_is_error,
    adopt_orphaned_run,
)
from sova.utils.logging import get_logger
from sova.utils.process import is_process_alive

if TYPE_CHECKING:
    from sqlalchemy import Select

    from sova.adapters.base import Task, TaskAdapter, TaskState
    from sova.db.models import TaskRun

log = get_logger(component="dashboard.control.recovery")

_SENTINEL_NO_PR = -1  # cached "no PR exists" marker (distinct from None = not cached)

_SYNTHESIS_TTL_SECONDS = 60
# TTL cache for synthesized PR actions: (issue, pr) -> actions list or None
_synthesis_cache: TTLCache[tuple[str, int], list[dict] | None] = TTLCache(maxsize=256, ttl=_SYNTHESIS_TTL_SECONDS)
# Issue-level cache to avoid find_pr_for_issue shell call on cache hit
_issue_pr_cache: TTLCache[str, int | None] = TTLCache(maxsize=256, ttl=_SYNTHESIS_TTL_SECONDS)
# Reentrant lock protecting both caches from concurrent thread access
_cache_lock = threading.RLock()


def _check_issue_cache(issue_number: str) -> tuple[bool, int | None, list[dict] | None]:
    """Check issue-level and synthesis caches.

    Returns (fully_resolved, pr_number_or_None, result).
    - fully_resolved=True, pr=None, result=None: no PR exists (sentinel cached)
    - fully_resolved=True, pr=N, result=actions: synthesis cache hit
    - fully_resolved=False, pr=N, result=None: PR known but synthesis not cached
    - fully_resolved=False, pr=None, result=None: issue cache miss entirely
    """
    with _cache_lock:
        try:
            cached_pr = _issue_pr_cache[issue_number]
        except KeyError:
            return False, None, None
        if cached_pr == _SENTINEL_NO_PR:
            return True, None, None
        if cached_pr is not None:
            try:
                synth_result = _synthesis_cache[(issue_number, cached_pr)]
                return True, cached_pr, synth_result
            except KeyError:
                pass
            # PR number is known from cache; synthesis cache miss means we skip find_pr shell call
            return False, cached_pr, None
        return False, None, None


def _deduplicate_reviews(reviews: list) -> dict:
    """Keep latest review per reviewer, using timestamp comparison."""
    from sova.adapters.base import PRReview  # noqa: F811

    latest_by_reviewer: dict[str, PRReview] = {}
    for review in reviews:
        existing = latest_by_reviewer.get(review.reviewer)
        if existing is None:
            latest_by_reviewer[review.reviewer] = review
            continue
        try:
            new_ts = datetime.fromisoformat(review.submitted_at.replace("Z", "+00:00"))
            old_ts = datetime.fromisoformat(existing.submitted_at.replace("Z", "+00:00"))
            if new_ts > old_ts:
                latest_by_reviewer[review.reviewer] = review
        except (ValueError, AttributeError):
            if review.submitted_at > existing.submitted_at:
                latest_by_reviewer[review.reviewer] = review
    return latest_by_reviewer


def _is_process_alive(pid: int) -> bool:
    """Check if a process with the given PID is still running.

    Thin wrapper for backward compatibility. New code should import from sova.utils.process.
    """
    return is_process_alive(pid)


async def _kill_process(pid: int) -> None:
    """Send SIGTERM, wait briefly, then SIGKILL if still alive."""
    import asyncio
    import signal

    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        return
    await asyncio.sleep(2)
    if is_process_alive(pid):
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass


_AGENT_MARKER_ENV = "SOVA_AGENT_RUN"  # set to 1 on every agent spawn by sova.ipc.runtime._inject_agent_marker
_MERGE_CHECK_TIMEOUT = 10.0  # per-PR GitHub check during recovery
_RECOVERY_TOTAL_TIMEOUT = 20.0  # hard cap on the entire recover_stale_runs() call


_ZOMBIE_RECENCY_HOURS = 24

# An agent process is spawned moments after its TaskRun row is created, so a process whose creation time is
# further than this from started_at is not the run's own agent: created later, it inherited a recycled PID;
# created earlier, it is a long-lived host (``sova watch``, ``sova server``) that ran the run in-process and
# recorded its own PID (``_is_in_process_host``).
_PID_IDENTITY_TOLERANCE = timedelta(minutes=5)


def _is_zombie_process(pid: int, started_at: datetime | None) -> bool:
    """Verify a PID is alive and belongs to the expected agent process, not a recycled PID.

    Compares the process creation time against the TaskRun's started_at, within
    ``_PID_IDENTITY_TOLERANCE``, to guard against adopting or killing an unrelated
    process that inherited a recycled PID.
    """
    try:
        import psutil

        proc = psutil.Process(pid)
        create_time = datetime.fromtimestamp(proc.create_time(), tz=timezone.utc)
        if started_at is not None:
            started_utc = started_at if started_at.tzinfo else started_at.replace(tzinfo=timezone.utc)
            if abs(create_time - started_utc) > _PID_IDENTITY_TOLERANCE:
                log.info(
                    "recovery.pid_recycled",
                    pid=pid,
                    proc_created=create_time.isoformat(),
                    run_started=started_utc.isoformat(),
                )
                return False
        return True
    except Exception:  # noqa: BLE001 (psutil import or process lookup can fail many ways; fall back to a plain PID check)
        log.debug("recovery.pid_probe_failed", pid=pid, exc_info=True)
        return _is_process_alive(pid)


def _is_in_process_host(pid: int, started_at: datetime | None) -> bool:
    """True when *pid* is alive and was created well before *started_at*.

    Such a process cannot be a recycled PID (reuse only ever happens after the run's process exited), so
    it is the long-lived host that ran the pipeline in-process and wrote its own PID to the run
    (``WorkflowEngine._create_task_run``, the role dispatcher). Its run is live: never adopted, killed, or
    marked interrupted. Any probe failure answers False.
    """
    if started_at is None:
        return False
    try:
        import psutil

        create_time = datetime.fromtimestamp(psutil.Process(pid).create_time(), tz=timezone.utc)
    except Exception:  # noqa: BLE001 (psutil import or process lookup can fail many ways; answer not-a-host)
        return False
    started_utc = started_at if started_at.tzinfo else started_at.replace(tzinfo=timezone.utc)
    return create_time < started_utc - _PID_IDENTITY_TOLERANCE


def _is_sova_cmdline(cmdline: list[str]) -> bool:
    """True when *cmdline* starts a SOVA process: a ``sova`` executable or shim, or ``python -m sova...``.

    Matches the program, never a substring of the whole command line, so a parent whose path merely
    contains ``sova`` (a home directory such as ``/Users/dsova/``, a checkout named ``sova``) is not
    mistaken for a live SOVA launcher.
    """
    if any(os.path.basename(token) == "sova" for token in cmdline[:2]):
        return True
    return any(
        flag == "-m" and (module == "sova" or module.startswith("sova.")) for flag, module in zip(cmdline, cmdline[1:])
    )


def _is_orphaned_process(pid: int) -> bool:
    """True when a live agent process this dashboard launched has lost its launcher.

    Only a process carrying the ``SOVA_AGENT_RUN=1`` marker that ``_inject_agent_marker()``
    sets on every agent spawn can be an orphan: anything else (a terminal ``sova run``,
    ``sova watch`` or ``sova parallel`` sharing the database, a ``sova server`` running its
    watch loop in-process, a ``nohup``'d run reparented to init) is someone else's run and is
    never signalled. This dashboard never signals itself. A marked process is an orphan when
    its parent is init (ppid 0 or 1), this dashboard (an untracked child), or anything that is
    not itself a SOVA process (a ``systemd --user`` or container subreaper adopts an orphan on
    Linux); a marked agent under a live ``sova`` parent belongs to that other run. A probe
    failure answers False: an unverifiable process is left alone rather than killed.
    """
    if pid == os.getpid():
        return False
    try:
        import psutil

        proc = psutil.Process(pid)
        if proc.environ().get(_AGENT_MARKER_ENV) != "1":
            return False
        ppid = proc.ppid()
        if ppid <= 1 or ppid == os.getpid():
            return True
        return not _is_sova_cmdline(psutil.Process(ppid).cmdline())
    except Exception:  # noqa: BLE001 (psutil import or process lookup can fail many ways; leave the process alone)
        log.debug("recovery.parent_probe_failed", pid=pid, exc_info=True)
        return False


def _find_completion_handoff(project_dir: Path | None, issue: str | None, started_at: datetime | None) -> dict | None:
    """Return the handoff an agent left awaiting action after *started_at*, else None.

    Proof that a run finished its work even though its process is gone and its exit code is unknown.
    Issue-less runs get None: get_handoff(issue=None) returns the project-wide latest handoff, which
    belongs to a different run. Fail-open: the check spans file I/O, JSON parsing and date math.
    """
    if not issue:
        return None
    try:
        from sova.runs import handoff_store

        hf = handoff_store.get_handoff(project_dir, issue=issue)
        if not hf or hf.get("status") != "awaiting_action":
            return None
        run_start = started_at or datetime.min.replace(tzinfo=timezone.utc)
        if run_start.tzinfo is None:
            run_start = run_start.replace(tzinfo=timezone.utc)
        hf_time_str = hf.get("created_at")
        if not hf_time_str:
            return None
        hf_dt = datetime.fromisoformat(hf_time_str.replace("Z", "+00:00"))
        if hf_dt.tzinfo is None:
            hf_dt = hf_dt.replace(tzinfo=timezone.utc)
        return hf if hf_dt >= run_start else None
    except Exception:  # noqa: BLE001 (fail-open: handoff check spans file I/O, JSON parsing and date math)
        log.debug("recovery.handoff_check_failed", issue=issue, exc_info=True)
        return None


async def _derive_finished_outcome(run: TaskRun, project_dir: Path | None) -> bool | None:
    """How a run whose process is gone ended, from what it left behind: True ok, False error, None unknown.

    Agents outlive a stopped server, so one that finished while no server ran is the common case at the next
    start. Its exit code is gone, but a PR-scoped handoff (for a run with no issue) or, for a command run,
    the final ``result`` event in ``.claude/agent-output/<run_id>.stdout`` still say how it ended. Only a
    command run's stdout is stream-json; a pipeline run's holds CLI output, which proves nothing here.
    """
    import asyncio

    from sova.work.state import COMMAND_PREFIX

    root = project_dir or Path.cwd()
    if run.role == "triage":
        return None
    if not run.issue_number and run.pr_number:
        if await asyncio.to_thread(_find_pr_completion_handoff, root, run.pr_number, run.started_at):
            return True
    role = run.role or ""
    if role.startswith(COMMAND_PREFIX):
        stdout_path = root / ".claude" / "agent-output" / f"{run.id}.stdout"
        is_error = await asyncio.to_thread(_read_result_is_error, stdout_path, role)
        if is_error is not None:
            return not is_error
    return None


def _recovery_kill_orphans(project_dir: Path | None) -> bool:
    """Whether ``recovery.kill_orphans`` is on. An unreadable config answers False: nothing is killed."""
    try:
        return load_config(project_dir).recovery.kill_orphans
    except Exception:  # noqa: BLE001 (config may fail many ways; the safe answer is to signal nothing)
        log.warning("recovery.kill_orphans_config_failed", project_dir=str(project_dir), exc_info=True)
        return False


def _get_managed_run_ids() -> tuple[set[int], bool]:
    """Return (managed_run_ids, loaded_ok) from the in-memory agent pool.

    Returns an empty set with loaded_ok=False if the pool is unavailable,
    so callers can decide how to handle unknown managed state.
    """
    try:
        from sova.runs.pool import _projects

        ids: set[int] = set()
        for pa in _projects.values():
            ids.update(pa.agents.keys())
        return ids, True
    except Exception:  # noqa: BLE001 (pool snapshot is best-effort; callers fall back to DB-only recovery)
        log.warning("recovery.managed_run_ids_failed", exc_info=True)
        return set(), False


async def _kill_terminal_zombies(project_dir: Path | None = None) -> int:
    """Kill processes attached to terminal TaskRuns that are still alive.

    When the inner subprocess (sova run) finalizes a TaskRun to terminal status
    but the outer claude -p process never exits, and the dashboard restarts,
    the process becomes invisible to all recovery mechanisms (they only query
    non-terminal runs). This function scans recent terminal runs with PIDs and
    kills any that are still alive and match the expected process identity.

    Returns the number of zombie processes killed.
    """
    import asyncio

    from sqlalchemy import func, select

    from sova.db.models import TaskRun

    managed_run_ids, _ = _get_managed_run_ids()

    killed = 0
    try:
        cutoff = datetime.now(timezone.utc) - timedelta(hours=_ZOMBIE_RECENCY_HOURS)
        async with await get_session(project_dir=project_dir) as session:
            stmt = select(TaskRun.id, TaskRun.pid, TaskRun.started_at).where(
                TaskRun.status.in_(TASK_RUN_TERMINAL),
                TaskRun.pid.isnot(None),
                func.coalesce(TaskRun.ended_at, TaskRun.started_at) >= cutoff,
            )
            result = await session.execute(stmt)
            terminal_with_pid = result.fetchall()

        kill_tasks = []
        for run_id, pid, started_at in terminal_with_pid:
            if not pid or run_id in managed_run_ids:
                continue
            if _is_zombie_process(pid, started_at):
                log.warning("recovery.killing_terminal_zombie", run_id=run_id, pid=pid)
                kill_tasks.append(_kill_process(pid))
        if kill_tasks:
            await asyncio.gather(*kill_tasks, return_exceptions=True)
            killed = len(kill_tasks)
    except (OSError, RuntimeError, SQLAlchemyError):
        log.warning("recovery.terminal_zombie_scan_failed", exc_info=True)

    if killed:
        log.info("recovery.terminal_zombies_killed", count=killed)
    return killed


def _get_recovery_config(project_dir: Path | None) -> tuple[str, str]:
    """Load (repo, github_user) for merge queue checks during recovery."""
    try:
        cfg = load_config(project_dir)
        return cfg.github_repo or "", cfg.github_user or ""
    except Exception:  # noqa: BLE001 (config may fail for many reasons (missing file, bad TOML, import errors))
        log.warning("recovery.config_load_failed", project_dir=str(project_dir), exc_info=True)
        return "", ""


async def _get_pr_branch_for_recovery(pr_number: int, repo: str, project_dir: Path | None) -> str:
    """Fetch the head branch name for a PR (for worktree cleanup later)."""
    if not repo:
        return ""
    try:
        from sova.utils.gh import resolve_gh_env
        from sova.utils.shell import run

        _, github_user = _get_recovery_config(project_dir)
        env = await resolve_gh_env(github_user)
        result = await run(
            "gh",
            "pr",
            "view",
            str(pr_number),
            "--repo",
            repo,
            "--json",
            "headRefName",
            "--jq",
            ".headRefName",
            env=env,
        )
        if result.success and result.stdout.strip():
            return result.stdout.strip()
    except (RuntimeError, OSError):
        log.debug("recovery.pr_branch_lookup_failed", pr=pr_number, exc_info=True)
    return ""


async def _retry_codex_recovery(project_dir: Path | None, finalized_ids: list[int]) -> None:
    """Reconcile the Codex spend of *finalized_ids* and of recent finished runs an earlier sweep could not recover.

    A finalized run is terminal, so the stale-run query never selects it again: without the retry set, a
    reconcile that hit a transient database error or timeout would lose its spend for good (issue #1395).
    """
    from sova.ipc.codex_recovery import reconcile_runs_safely, runs_pending_recovery

    retry_ids = await runs_pending_recovery(project_dir, exclude=finalized_ids)
    await reconcile_runs_safely(project_dir, [*finalized_ids, *retry_ids])


async def recover_stale_runs(project_dir: Path | None = None) -> list[dict] | None:
    """Detect and mark stale non-terminal TaskRuns, on dashboard startup and in the periodic sweep.

    A live run this dashboard instance does not manage is adopted (``adopt_orphaned_run``) and left
    running when ``_is_orphaned_process`` confirms it is an orphaned agent this dashboard launched
    (it carries the agent marker and has lost its launcher). With ``recovery.kill_orphans`` on it is
    killed and marked interrupted instead. A live PID created after the run started (PID reuse) is
    marked interrupted without any signal. A dead PID is recorded from what the run left behind (a completion
    handoff, a PR handoff, or a command run's final ``result`` line: done or failed) and is interrupted only
    when the outcome is unknown; nothing is signalled. Any other live unmanaged run belongs
    to another process sharing the database (a terminal or service ``sova run``, ``sova watch``,
    ``sova parallel`` or ``sova server``, including one created before the run that recorded its own
    PID for an in-process run) and is left running, at startup and in the sweep alike.

    Phased so every network call stays outside the single status-write transaction. Only the concurrent merge
    checks are bounded as a whole; the work after the write (Codex spend, queue entries, rollbacks) runs in sequence
    and grows with the number of recovered runs:
      1. Read-only query + handoff checks (synchronous, fast).
      2. Merge checks for crashed merge-role runs: run concurrently, total
         budget capped at ``_RECOVERY_TOTAL_TIMEOUT`` seconds. Previously these
         ran sequentially inside a write transaction, causing N×15s freezes.
      3. Single write transaction to persist all status updates.
      3b. After that transaction: the spend of Codex spawns the dead process never reported
          (``_retry_codex_recovery``).
      4. Also outside it, each with its own writes: an attempt to register a MergeQueueEntry for each recovered
         run whose PR is still queued (best effort: a failed write is logged, and the run, already terminal, is not
         swept again), then the issue-state rollback for every interrupted run except triage.

    Returns the interrupted runs, None when the recovery itself failed (logged).
    """
    import asyncio

    try:
        from decimal import Decimal

        from sqlalchemy import select

        from sova.db.models import TaskRun
        from sova.runs.finalize import _MERGE_ROLES
        from sova.runs.validation import _check_pr_merged_on_failure

        # Phase 1: load stale runs and apply fast (synchronous) checks.
        async with await get_session(project_dir=project_dir) as session:
            stmt = select(TaskRun).where(TaskRun.status.notin_(TASK_RUN_TERMINAL))
            result = await session.execute(stmt)
            all_stale = result.scalars().all()

        # Collect dead runs with their snapshot data for writing back later.
        # We deliberately work outside a session here so the write lock is free.
        # Build set of run_ids managed by the current dashboard instance so we
        # can distinguish "alive and managed" from "alive but orphaned".
        managed_run_ids, _managed_loaded = _get_managed_run_ids()

        kill_orphans = _recovery_kill_orphans(project_dir)
        orphan_kill_tasks: list[asyncio.Task[None]] = []
        dead_runs: list[dict] = []
        for run in all_stale:
            # A dead or recycled PID falls through to "interrupted" below, and a live in-process host is left
            # running. Neither is signalled: only an identity-matched live orphan ever is.
            if run.pid and _is_zombie_process(run.pid, run.started_at):
                if run.id in managed_run_ids:
                    log.info("recovery.still_alive", run_id=run.id, pid=run.pid)
                    continue
                if not _managed_loaded:
                    log.info("recovery.still_alive", run_id=run.id, pid=run.pid)
                    continue
                if not _is_orphaned_process(run.pid):
                    log.info("recovery.still_alive_unmanaged", run_id=run.id, pid=run.pid)
                    continue
                if not kill_orphans:
                    # A failed adoption leaves the run unmanaged and running; the next sweep retries it.
                    await adopt_orphaned_run(run, project_dir)
                    continue
                log.warning("recovery.killing_orphan", run_id=run.id, pid=run.pid)
                orphan_kill_tasks.append(asyncio.ensure_future(_kill_process(run.pid)))
            elif run.pid and _is_in_process_host(run.pid, run.started_at):
                log.info("recovery.still_alive_in_process", run_id=run.id, pid=run.pid)
                continue

            was_status = run.status
            final_status = TaskStatus.INTERRUPTED
            cost_override = None
            error_msg = None

            # Triage never writes a completion handoff. Only its CLI and tracker can confirm success.
            hf = (
                None
                if run.role == "triage"
                else _find_completion_handoff(project_dir, run.issue_number, run.started_at)
            )
            if hf is not None:
                final_status = TaskStatus.DONE
                cost = hf.get("details", {}).get("cost_usd")
                if cost is not None:
                    cost_override = Decimal(str(cost))
                log.info("recovery.completed_with_handoff", run_id=run.id, issue=run.issue_number)
            else:
                outcome = await _derive_finished_outcome(run, project_dir)
                if outcome is True:
                    final_status = TaskStatus.DONE
                    log.info("recovery.completed_with_result", run_id=run.id, role=run.role)
                elif outcome is False:
                    final_status = TaskStatus.FAILED
                    error_msg = "Agent process finished with an error result while no server was running"
                    log.info("recovery.failed_with_result", run_id=run.id, role=run.role)

            _role_parts = (run.role or "").removeprefix("command:").removeprefix("/").split()
            needs_merge_check = (
                final_status == TaskStatus.INTERRUPTED
                and run.pr_number is not None
                and bool(_role_parts)
                and _role_parts[0] in _MERGE_ROLES
            )

            dead_runs.append(
                {
                    "run_id": run.id,
                    "pr_number": run.pr_number,
                    "issue": run.issue_number,
                    "role": run.role,
                    "pid": run.pid,
                    "was_status": was_status,
                    "final_status": final_status,
                    "cost_override": cost_override,
                    "error_msg": error_msg,
                    "needs_merge_check": needs_merge_check,
                }
            )

        if orphan_kill_tasks:
            await asyncio.gather(*orphan_kill_tasks, return_exceptions=True)

        if not dead_runs:
            await _retry_codex_recovery(project_dir, [])
            return []

        # Phase 2: merge checks concurrently, bounded by the total timeout.
        # Also checks merge queue status for non-merged PRs so we can create
        # MergeQueueEntry records instead of marking runs "interrupted".
        merge_candidates = [r for r in dead_runs if r["needs_merge_check"]]
        if merge_candidates:

            async def _check_one(rec: dict) -> tuple[int, str, dict | None]:
                """Returns (run_id, result_type, extra_data).

                result_type: "merged", "in_queue", or "unknown".
                """
                try:
                    merged = await asyncio.wait_for(
                        _check_pr_merged_on_failure(rec["pr_number"], project_dir),
                        timeout=_MERGE_CHECK_TIMEOUT,
                    )
                    if merged:
                        return rec["run_id"], "merged", None
                except (RuntimeError, OSError):
                    log.debug("recovery.merge_check_skipped", run_id=rec["run_id"], exc_info=True)
                    return rec["run_id"], "unknown", None

                try:
                    from sova.git.merge import get_merge_queue_status

                    _repo, _user = _get_recovery_config(project_dir)
                    queue_status = await asyncio.wait_for(
                        get_merge_queue_status(
                            rec["pr_number"],
                            repo=_repo,
                            github_user=_user,
                        ),
                        timeout=_MERGE_CHECK_TIMEOUT,
                    )
                    if queue_status.in_queue:
                        return rec["run_id"], "in_queue", {"state": queue_status.state}
                    if queue_status.is_merged:
                        return rec["run_id"], "merged", None
                except (RuntimeError, OSError):
                    log.debug("recovery.queue_check_skipped", run_id=rec["run_id"], exc_info=True)

                return rec["run_id"], "unknown", None

            dead_by_id = {r["run_id"]: r for r in dead_runs}
            try:
                results = await asyncio.wait_for(
                    asyncio.gather(*(_check_one(r) for r in merge_candidates)),
                    timeout=_RECOVERY_TOTAL_TIMEOUT,
                )
                for run_id, result_type, _extra in results:
                    rec = dead_by_id[run_id]
                    if result_type == "merged":
                        rec["final_status"] = TaskStatus.DONE
                        rec["error_msg"] = f"Agent process died but PR #{rec['pr_number']} was merged successfully"
                        log.info("recovery.merge_succeeded_despite_crash", run_id=run_id, pr=rec["pr_number"])
                    elif result_type == "in_queue":
                        rec["final_status"] = TaskStatus.DONE
                        rec["error_msg"] = f"PR #{rec['pr_number']} is in merge queue, tracked for post-merge cleanup"
                        rec["needs_queue_entry"] = True
                        log.info("recovery.pr_in_merge_queue", run_id=run_id, pr=rec["pr_number"])
            except asyncio.TimeoutError:
                log.warning("recovery.merge_checks_timed_out", total_timeout=_RECOVERY_TOTAL_TIMEOUT)

        # Phase 3: single fast write transaction.
        interrupted = []
        finalized_ids: list[int] = []
        async with await get_session(project_dir=project_dir) as session:
            async with session.begin():
                stmt = select(TaskRun).where(TaskRun.id.in_([r["run_id"] for r in dead_runs]))
                result = await session.execute(stmt)
                runs_by_id = {r.id: r for r in result.scalars().all()}

                for rec in dead_runs:
                    run = runs_by_id.get(rec["run_id"])
                    if run is None:
                        continue
                    if run.status in TASK_RUN_TERMINAL:
                        continue  # finalized by a concurrent writer between Phase 1 and Phase 3
                    final_status = rec["final_status"]
                    run.status = final_status
                    run.ended_at = datetime.now(timezone.utc)
                    finalized_ids.append(run.id)
                    if final_status == TaskStatus.INTERRUPTED:
                        run.error_message = f"Stale run recovered on startup (was {rec['was_status']!r})"
                        interrupted.append(
                            {
                                "run_id": run.id,
                                "issue": run.issue_number,
                                "role": run.role,
                                "pid": run.pid,
                            }
                        )
                    else:
                        run.error_message = rec["error_msg"]
                        if rec["cost_override"] is not None:
                            run.total_cost_usd = rec["cost_override"]
                    log.warning(
                        "recovery.stale_run",
                        run_id=run.id,
                        issue=run.issue_number,
                        pid=run.pid,
                        was_status=rec["was_status"],
                        final_status=final_status,
                    )

        # Phase 3b: the spend of Codex spawns the dead process never reported, from their rollout files
        # (issue #1395). After the write transaction, so its lock is free; a few runs at a time, each bounded and
        # logged.
        await _retry_codex_recovery(project_dir, finalized_ids)

        # Phase 4: create MergeQueueEntry records for PRs still in the queue.
        # Done outside the write transaction to avoid blocking on API calls.
        queue_candidates = [r for r in dead_runs if r.get("needs_queue_entry")]
        if queue_candidates:
            from sova.runs.merge_queue import create_merge_queue_entry

            repo, github_user = _get_recovery_config(project_dir)
            for rec in queue_candidates:
                try:
                    branch = await _get_pr_branch_for_recovery(rec["pr_number"], repo, project_dir)
                    await create_merge_queue_entry(
                        pr_number=rec["pr_number"],
                        repo=repo,
                        project_dir=project_dir or Path.cwd(),
                        issue_number=rec.get("issue"),
                        task_run_id=rec["run_id"],
                        github_user=github_user,
                        branch_name=branch,
                    )
                except (RuntimeError, OSError, SQLAlchemyError):
                    log.warning("recovery.queue_entry_failed", run_id=rec["run_id"], exc_info=True)

        if interrupted:
            log.info("recovery.complete", interrupted_count=len(interrupted))

        # Rollback issue states for interrupted runs (outside DB transaction)
        for rec in interrupted:
            if rec["role"] == "triage":
                # The CLI may have written valid triage labels before the server could collect its exit.
                continue
            try:
                await rollback_issue_state(rec["run_id"], project_dir)
            except Exception:  # noqa: BLE001 (rollback is best-effort cleanup; recovery continues either way)
                log.debug("recovery.rollback_failed", run_id=rec["run_id"], exc_info=True)

        return interrupted
    except (OSError, RuntimeError, SQLAlchemyError):
        log.warning("recovery.failed", exc_info=True)
        return None


def _parse_task_state(raw: object) -> TaskState | None:
    """The `TaskState` a recorded state string names, None for a missing or unrecognized value."""
    from sova.adapters.base import TaskState

    try:
        return TaskState(raw) if isinstance(raw, str) else None
    except ValueError:
        return None


# One bound for each tracker read of a rollback, and the pause before the one retry of an unreadable state.
_STATE_READ_TIMEOUT_S = 15.0
_STATE_READ_RETRY_DELAY_S = 1.0


async def _read_rollback_task(adapter: TaskAdapter, issue_number: str) -> Task | None:
    """The issue as the tracker has it, or None when two bounded reads could not tell its state.

    A state that is no ``TaskState`` is unreadable too.
    """
    from sova.adapters.base import TaskState

    for attempt in range(2):
        if attempt:
            await asyncio.sleep(_STATE_READ_RETRY_DELAY_S)
        try:
            async with asyncio.timeout(_STATE_READ_TIMEOUT_S):
                task = await adapter.get_task(issue_number)
        except Exception:  # noqa: BLE001 (each adapter raises its own error types; reported as unknown)
            log.warning("rollback.state_read_failed", issue=issue_number, exc_info=True)
            continue
        if not isinstance(task.state, TaskState):
            log.warning("rollback.state_not_recognized", issue=issue_number, state=repr(task.state))
            continue
        return task
    return None


def _emit_rollback_stranded_event(run_id: int, issue_number: str, reason: str) -> None:
    """Surface an issue left in progress with no agent, with the *reason* the rollback left it (non-fatal)."""
    try:
        hooks.emit_feed(
            f"#{issue_number} may be stuck in progress",
            severity="warning",
            detail=(
                f"Run {run_id} failed and {reason}, so the in-progress label was left as it is. "
                "Check the issue and relabel it if no agent is working on it."
            ),
            category="agent",
            metadata={"run_id": run_id, "issue": issue_number},
        )
    except Exception:  # noqa: BLE001 (feed emission must never break the rollback it reports)
        log.debug("rollback.stranded_emit_failed", exc_info=True)


async def _rollback_triage_labels(adapter: TaskAdapter, issue_number: str) -> bool:
    """Remove every agent label but agent:on-hold and agent:needs-spec after a failed triage run.

    True only when at least one label was removed and none failed, so a partial removal is never reported as done.
    """
    from sova.supervisor.labels import is_needs_spec, is_on_hold

    removed = 0
    failed = False
    try:
        async with asyncio.timeout(_STATE_READ_TIMEOUT_S):
            task = await adapter.get_task(issue_number)
        if _is_protected_state(task.state):
            log.info("rollback.skipped_protected_state", issue=issue_number, state=task.state.value)
            return False
        kept = [label for label in task.labels if is_on_hold([label]) or is_needs_spec([label])]
        agent_labels = [label for label in task.labels if label.startswith("agent:") and label not in kept]
        for label in agent_labels:
            await adapter.remove_label(issue_number, label)
            removed += 1
        log.info("rollback.triage_labels_removed", issue=issue_number, count=removed)
    except Exception:  # noqa: BLE001 (adapter raises AdapterError/ValueError too; stay fail-open)
        # A stale agent label is left behind, so the rollback did not finish even if some were removed.
        log.warning("rollback.triage_failed", issue=issue_number, removed=removed, exc_info=True)
        failed = True
    return removed > 0 and not failed


def _is_protected_state(state: TaskState) -> bool:
    """Whether *state* is one a failed run must not undo."""
    from sova.adapters.base import TaskState

    return state in (TaskState.HUMAN_ONLY, TaskState.NEEDS_SPEC, TaskState.ON_QA, TaskState.DONE)


async def _rollback_start_task(
    adapter: TaskAdapter, run_id: int, issue_number: str, recorded_state: TaskState | None
) -> Task | None:
    """The issue as it is now when a rollback may change it; None when its state is unreadable or protected.

    *recorded_state* is the state the run recorded before it moved the issue to in progress, None when it moved
    nothing. An unreadable state after such a move is surfaced as a feed event.
    """
    from sova.adapters.base import TaskState
    from sova.supervisor.labels import is_needs_spec

    task = await _read_rollback_task(adapter, issue_number)
    if task is None:
        log.warning("rollback.skipped_state_unknown", run_id=run_id, issue=issue_number)
        if recorded_state not in (None, TaskState.IN_PROGRESS):
            _emit_rollback_stranded_event(run_id, issue_number, "the tracker state could not be read")
        return None
    # In review hides a needs-spec label, and nothing there needs undoing.
    hides_needs_spec = is_needs_spec(task.labels) and task.state is not TaskState.IN_PROGRESS
    if _is_protected_state(task.state) or hides_needs_spec:
        log.info("rollback.skipped_protected_state", run_id=run_id, issue=issue_number, state=task.state.value)
        return None
    return task


def _developer_rollback_target(
    state: TaskState, run_id: int, issue_number: str, pr_number: int | None, prior_state_raw: object
) -> TaskState | None:
    """The state a failed developer run's issue, now in *state*, goes back to; None when the rollback is skipped."""
    from sova.adapters.base import TaskState

    if pr_number:
        return TaskState.IN_REVIEW
    # Undo only the in-progress state this run set, by restoring the state recorded before the
    # transition. Nothing recorded means the run never moved the issue (a Gate 3 refusal, a Resume on
    # an issue already in progress): "restoring" researched would promote a triaged issue past
    # research it never had.
    prior_state = _parse_task_state(prior_state_raw)
    if prior_state is TaskState.IN_PROGRESS:
        log.info("rollback.skipped_already_in_progress", run_id=run_id, issue=issue_number)
        return None
    if prior_state is None:
        # No record: a run launched before the record existed, or one whose state was unreadable at
        # launch (so the label was never moved). Say so when the issue is nonetheless in progress,
        # rather than leave it without a word.
        log.info("rollback.skipped_no_prior_state", run_id=run_id, issue=issue_number)
        if state is TaskState.IN_PROGRESS:
            _emit_rollback_stranded_event(run_id, issue_number, "no tracker state was recorded before it started")
        return None
    if state is not TaskState.IN_PROGRESS:
        log.info("rollback.skipped_not_in_progress", run_id=run_id, issue=issue_number)
        return None
    return prior_state


async def _load_rollback_run(run_id: int, project_dir: Path | None) -> tuple[str, str, int | None, str | None] | None:
    """The run's ``(issue, role, pr, prior state)``; None when it has nothing to roll back."""
    from sqlalchemy import select

    from sova.db.models import TaskRun
    from sova.runs.db import PRIOR_STATE_KEY

    async with await get_session(project_dir=project_dir) as session:
        task_run = await session.get(TaskRun, run_id)
        if task_run is None:
            return None

        issue_number = task_run.issue_number
        if not issue_number:
            log.debug("rollback.no_issue", run_id=run_id)
            return None

        # Check for concurrent runs on the same issue
        stmt = (
            select(TaskRun.id)
            .where(
                TaskRun.issue_number == issue_number,
                TaskRun.id != run_id,
                TaskRun.status.notin_(TASK_RUN_TERMINAL),
            )
            .limit(1)
        )
        result = await session.execute(stmt)
        if result.scalar_one_or_none() is not None:
            log.info("rollback.skipped_concurrent_run", run_id=run_id, issue=issue_number)
            return None

        prior_state_raw = (task_run.assessment_json or {}).get(PRIOR_STATE_KEY)
        return issue_number, task_run.role or "", task_run.pr_number, prior_state_raw


async def _write_rollback_state(
    adapter: TaskAdapter,
    run_id: int,
    issue: Task,
    issue_number: str,
    target_state: TaskState,
    only_in_progress: bool,
) -> bool:
    """Write a rollback's *target_state*, or needs-spec when *issue* carries that label. True when it moved."""
    from sova.adapters.base import TaskState
    from sova.supervisor.labels import is_needs_spec

    needs_spec = is_needs_spec(issue.labels)
    if needs_spec:
        target_state = TaskState.NEEDS_SPEC
        # A needs-spec label is only replaced beside in progress: any other state hides or outranks it
        only_in_progress = True

    # The issue was read a while ago, so the write checks it again
    try:
        task, moved = await adapter.transition_state_if(
            issue_number,
            target_state,
            lambda current: (
                not _is_protected_state(current.state)
                and is_needs_spec(current.labels) is needs_spec
                and (not only_in_progress or current.state is TaskState.IN_PROGRESS)
            ),
            read_deadline=asyncio.get_running_loop().time() + _STATE_READ_TIMEOUT_S,
        )
    except Exception:
        if issue.state is TaskState.IN_PROGRESS:
            _emit_rollback_stranded_event(run_id, issue_number, "the tracker state could not be written")
        raise
    if not moved:
        log.info("rollback.skipped_state_changed", run_id=run_id, issue=issue_number, state=task.state.value)
        if task.state is TaskState.IN_PROGRESS:
            _emit_rollback_stranded_event(run_id, issue_number, "its needs-spec label changed during the rollback")
        return False
    log.info("rollback.completed", run_id=run_id, issue=issue_number, target_state=target_state.value)
    return True


async def rollback_issue_state(run_id: int, project_dir: Path | None = None) -> bool:
    """Roll back issue state on agent failure.

    Maps the failed agent's role to the appropriate prior state and calls
    adapter.transition_state_if(). Skips rollback when:
    - issue_number is missing (logs and returns)
    - Another non-terminal run exists for the same issue (concurrent work)
    - The issue is human_only, needs_spec, on_qa or done, whatever the role: a person's call, or work past review,
      that a failed run must not undo (transition_state() replaces every state label)
    - The issue is in review and also carries a needs-spec label, which its state hides
    - The issue's state cannot be read (two bounded reads, logged as a warning)
    - The tracker API fails (logs a warning, non-fatal)
    - The needs-spec label changes between the read and the write

    A failed or refused write on an issue still read as in progress is also surfaced as a feed event.

    Special cases:
    - Triage role: removes all agent: labels instead of transitioning
    - Command roles: extracts base role from command:X format
    - Developer with PR: rolls back to in_review (not in_progress)
    - Developer without PR: restores the state the issue had before this run moved it to in progress
      (``PRIOR_STATE_KEY``), and only while the tracker still shows in progress. A run that recorded no prior
      state (a Resume on an issue already in progress, a refused or force-started run that never moved it)
      leaves the issue alone. An unreadable state after a recorded move is also surfaced as a feed event, since
      the in-progress label may be left with no agent.
    - A needs-spec label beside in progress: a rollback that moves the issue drops in progress and keeps that label

    Returns True only when it fully moved the issue (a state transition, or triage's removal of every agent label);
    every skip, a triage run with no label to remove, and every failure returns False, including a triage removal
    that failed partway (some labels removed, one left), so a caller never reports a rollback that did not finish.
    """
    try:
        from sova.adapters import create_adapter
        from sova.adapters.base import TaskState

        record = await _load_rollback_run(run_id, project_dir)
        if record is None:
            return False
        issue_number, role, pr_number, prior_state_raw = record

        # Load adapter outside DB session (GitHub API calls)
        config = load_config(project_dir)
        adapter = create_adapter(config)

        # Parse role for command variants
        role_clean = role.removeprefix("command:").removeprefix("/").split()[0]

        # Map role to rollback state
        rollback_state_map = {
            "researcher": TaskState.TRIAGED,
            "reviewer": TaskState.IN_REVIEW,
            "integrate-pr": TaskState.IN_REVIEW,
            "address-pr": TaskState.IN_REVIEW,
        }
        if role_clean not in rollback_state_map and role_clean not in ("triage", "developer"):
            log.debug("rollback.unknown_role", role=role, issue=issue_number)
            return False

        # Only a developer run without a PR moves the issue to in progress, so only its record can strand one
        recorded_state = _parse_task_state(prior_state_raw) if role_clean == "developer" and not pr_number else None
        issue = await _rollback_start_task(adapter, run_id, issue_number, recorded_state)
        if issue is None:
            return False

        # Special case: triage role removes all agent: labels except agent:on-hold, which a lead or
        # /find-task set, never triage, and agent:needs-spec, so a failed run must not lift either
        if role_clean == "triage":
            return await _rollback_triage_labels(adapter, issue_number)

        # Developer maps to different states based on PR existence
        target_state = (
            _developer_rollback_target(issue.state, run_id, issue_number, pr_number, prior_state_raw)
            if role_clean == "developer"
            else rollback_state_map[role_clean]
        )
        if target_state is None:
            return False

        only_in_progress = role_clean == "developer" and not pr_number
        return await _write_rollback_state(adapter, run_id, issue, issue_number, target_state, only_in_progress)
    except Exception:  # noqa: BLE001 (config load, DB read and tracker call each fail differently)
        log.warning("rollback.failed", run_id=run_id, exc_info=True)
        return False


async def dismiss_interrupted_runs(run_ids: list[int], *, preserve_diagnostic: bool = False) -> int:
    """Mark the given interrupted runs as failed. Returns count of dismissed runs, or
    -1 on a database error (distinct from the legitimate "0 matched" case, so a
    swallowed failure is never reported as a no-op success).

    Scoped to `run_ids` (the runs actually shown in the banner) rather than
    every interrupted run, since the banner's `get_interrupted_runs_and_total()` caps its
    result at `limit` and a run the user never saw must not be dismissed.

    An explicit dismissal writes "Dismissed by user", except on a run whose outcome could not be verified
    (``OUTCOME_UNVERIFIED_KEY``): its validation reason is what the run failed of, and the dismissal must not
    erase it. Any other reason (a restart's stale-run sweep) is replaced, as before, so the run is recorded as
    one the user dismissed; so is a blank one, which would leave neither. `preserve_diagnostic=True` leaves
    `error_message` untouched altogether: used when the dismissal is a side effect of relaunching the run
    rather than an explicit user dismissal.
    """
    from sqlalchemy import select, update

    from sova.core.state import OUTCOME_UNVERIFIED_KEY
    from sova.db.models import TaskRun

    if not run_ids:
        return 0

    try:
        async with await get_session() as session:
            async with session.begin():
                stmt = select(TaskRun).where(TaskRun.status == TaskStatus.INTERRUPTED, TaskRun.id.in_(run_ids))
                runs = (await session.execute(stmt)).scalars().all()
                dismissed = 0
                for run in runs:
                    values: dict[str, str] = {"status": TaskStatus.FAILED}
                    unverified = bool((run.assessment_json or {}).get(OUTCOME_UNVERIFIED_KEY))
                    if not preserve_diagnostic and not (unverified and (run.error_message or "").strip()):
                        values["error_message"] = "Dismissed by user"
                    # The status stays part of each write, so a row another writer moved since the read is left alone.
                    result = await session.execute(
                        update(TaskRun)
                        .where(TaskRun.id == run.id, TaskRun.status == TaskStatus.INTERRUPTED)
                        .values(**values)
                    )
                    dismissed += result.rowcount
                return dismissed
    except (OSError, RuntimeError, SQLAlchemyError):
        log.warning("dismiss_interrupted.failed", exc_info=True)
        return -1


def _summarize_ci_checks(checks: list | None) -> str:
    """Summarize CI check results into a single status string.

    Delegates to CICheck.is_failed/is_completed rather than comparing
    conclusions directly, so this classifier cannot drift from
    MonitorCIStep's (e.g. both must treat ACTION_REQUIRED and TIMED_OUT as
    blocking). A check that completed with neither a pass nor a blocking
    failure (NEUTRAL/SKIPPED) falls through to "passed", matching how
    work/pr_state.py and pr_status.py classify those same conclusions as
    non-blocking. A CANCELLED conclusion is the exception: it is the normal
    effect of a superseding push, so a set with no passing check at all and
    at least one CANCELLED is reported as "failed", mirroring
    MonitorCIStep._poll_ci's identical carve-out.
    """
    if checks is None:
        return "unknown"
    if not checks:
        return "none"
    if any(c.is_failed for c in checks):
        return "failed"
    if any(not c.is_completed for c in checks):
        return "pending"
    from sova.git.operations import CheckConclusion

    if not any(c.is_passed for c in checks) and any(c.conclusion == CheckConclusion.CANCELLED for c in checks):
        return "failed"
    return "passed"


def _load_repo_config() -> tuple[str, str] | None:
    """Load project config and return (repo, gh_user), or None if unavailable."""
    from sova.config.context import get_project_dir

    project_dir = get_project_dir()
    if not project_dir:
        return None
    try:
        cfg = load_config(project_dir)
    except Exception:  # noqa: BLE001 (config may fail for many reasons (missing file, bad TOML, import errors))
        log.warning("recovery.config_load_failed", project_dir=str(project_dir), exc_info=True)
        return None
    if not cfg.github_repo:
        return None
    return cfg.github_repo, cfg.github_user


async def get_pr_status_for_issue(issue_number: str) -> dict:
    """Get PR status for an issue: approval state, CI, mergeability."""
    from sova.git.operations import find_pr_for_issue, get_ci_checks, get_pr_status

    repo_cfg = _load_repo_config()
    if not repo_cfg:
        return {"has_pr": False}
    repo, gh_user = repo_cfg

    pr_info = await find_pr_for_issue(issue_number, repo=repo, github_user=gh_user)
    if not pr_info:
        return {"has_pr": False}

    try:
        status = await get_pr_status(pr_info.number, repo=repo, github_user=gh_user)
    except (RuntimeError, OSError):
        log.debug("pr_status.fetch_failed", issue=issue_number, exc_info=True)
        return {"has_pr": True, "pr_number": pr_info.number, "error": "Failed to fetch PR status"}

    ci_summary = "unknown"
    try:
        checks = await get_ci_checks(pr_info.number, repo=repo, github_user=gh_user)
        ci_summary = _summarize_ci_checks(checks)
        if ci_summary == "none":
            # An empty check list is ambiguous between "no CI configured"
            # and "checks have not registered yet" (see get_ci_checks()'s
            # docstring). Corroborate with a workflow-run lookup before
            # letting the merge gate in work/state.py treat "none" as
            # satisfied: a run with no checks yet means "pending", and an
            # unreadable lookup means "unknown", not a confirmed absence.
            from sova.git.operations import get_pr_head_sha, sha_has_workflow_runs

            head_sha = await get_pr_head_sha(pr_info.number, repo=repo, github_user=gh_user)
            if head_sha:
                has_runs = await sha_has_workflow_runs(head_sha, repo=repo, github_user=gh_user)
                if has_runs is None:
                    ci_summary = "unknown"
                elif has_runs:
                    ci_summary = "pending"
    except (RuntimeError, OSError):
        log.debug("ci_checks.fetch_failed", pr=pr_info.number, exc_info=True)

    from types import SimpleNamespace

    from sova.config.context import get_project_dir as _get_project_dir

    sova_review = await hooks.verdicts().resolve_sova_verdict(
        issue_number,
        pr_number=status.number,
        project_dir=_get_project_dir(),
        adapter=SimpleNamespace(repo=repo, github_user=gh_user),
    )

    return {
        "has_pr": True,
        "pr_number": status.number,
        "state": status.state,
        "review_decision": status.review_decision,
        "mergeable": status.mergeable,
        "ci_status": ci_summary,
        "title": status.title,
        "url": status.url,
        "is_approved": status.is_approved,
        "is_mergeable": status.is_mergeable,
        "sova_review": sova_review,
    }


async def _has_active_run(issue_number: str) -> bool:
    """Check if there are non-terminal TaskRuns for this issue."""
    from sqlalchemy import select

    from sova.db.models import TaskRun

    async with await get_session() as session:
        async with session.begin():
            stmt = (
                select(TaskRun.id)
                .where(
                    TaskRun.issue_number == issue_number,
                    TaskRun.status.notin_(TASK_RUN_TERMINAL),
                )
                .limit(1)
            )
            result = await session.execute(stmt)
            return result.scalar_one_or_none() is not None


def _interpret_reviews(latest_by_reviewer: dict) -> tuple[bool, int, int]:
    """Interpret review states, excluding dismissed and bot reviews.

    Returns (has_changes_requested, approvals, human_review_count).
    """
    has_changes_requested = False
    approvals = 0
    human_review_count = 0

    for review in latest_by_reviewer.values():
        if review.state == "DISMISSED" or review.is_bot:
            continue
        human_review_count += 1
        if review.state == "CHANGES_REQUESTED":
            has_changes_requested = True
        elif review.state == "APPROVED":
            approvals += 1

    return has_changes_requested, approvals, human_review_count


def _build_address_review_action(issue_number: str, pr_number: int) -> list[dict]:
    """Build the 'Address Review' action list."""
    return [
        {
            "id": "address_review",
            "label": "Address Review",
            "description": "Address review findings from PR reviewers",
            "style": "approve",
            "mode": "agent",
            "command": "",
            "args": {"issue": issue_number, "pr": pr_number, "role": "developer"},
            "auto_execute": False,
        },
    ]


def _build_integrate_actions(issue_number: str, pr_number: int) -> list[dict]:
    """Build the 'Integrate PR' action list."""
    return [
        {
            "id": "integrate",
            "label": "Integrate PR",
            "description": "All reviews approved: rebase, merge, cleanup, and learn",
            "style": "approve",
            "mode": "claude-command",
            "command": f"/integrate-pr {pr_number}",
            "args": {"issue": issue_number, "pr": pr_number},
            "auto_execute": False,
        },
    ]


async def _fetch_and_interpret_reviews(issue_number: str, pr_number: int, cache_key: tuple) -> list[dict] | None:
    """Fetch reviews from adapter, deduplicate, interpret, and build actions."""
    from sova.adapters import create_adapter
    from sova.config.context import get_project_dir

    cfg = load_config(get_project_dir())
    try:
        adapter = create_adapter(cfg)
        reviews = await adapter.get_pr_reviews(pr_number)
    except Exception:  # noqa: BLE001 (adapter raises AdapterError/ValueError too; stay fail-open)
        log.debug("synthesize.fetch_reviews_failed", issue=issue_number, exc_info=True)
        with _cache_lock:
            _synthesis_cache[cache_key] = None
        return None

    if not reviews:
        with _cache_lock:
            _synthesis_cache[cache_key] = None
        return None

    latest_by_reviewer = _deduplicate_reviews(reviews)
    has_changes_requested, approvals, human_review_count = _interpret_reviews(latest_by_reviewer)

    actions: list[dict] | None = None
    if has_changes_requested:
        actions = _build_address_review_action(issue_number, pr_number)
    elif approvals > 0 and approvals == human_review_count:
        actions = _build_integrate_actions(issue_number, pr_number)

    with _cache_lock:
        _synthesis_cache[cache_key] = actions
    return actions


async def synthesize_pr_actions(issue_number: str) -> list[dict] | None:
    """Synthesize HandoffAction-shaped dicts from PR review state.

    Returns None if no PR exists or no actionable review state found.
    Called only when no handoff file exists and no agent is running for the issue.
    """
    from sova.git.operations import find_pr_for_issue

    issue_number = issue_number.lstrip("#").strip()

    repo_cfg = _load_repo_config()
    if not repo_cfg:
        return None
    repo, gh_user = repo_cfg

    fully_resolved, cached_pr, cached_result = _check_issue_cache(issue_number)
    if fully_resolved:
        return cached_result

    # Use cached PR number if available, otherwise call find_pr_for_issue
    if cached_pr is not None:
        pr_number = cached_pr
    else:
        pr_info = await find_pr_for_issue(issue_number, repo=repo, github_user=gh_user)
        if not pr_info:
            with _cache_lock:
                _issue_pr_cache[issue_number] = _SENTINEL_NO_PR
            return None
        pr_number = pr_info.number
        with _cache_lock:
            _issue_pr_cache[issue_number] = pr_number

    cache_key = (issue_number, pr_number)
    with _cache_lock:
        try:
            return _synthesis_cache[cache_key]
        except KeyError:
            pass

    try:
        if await _has_active_run(issue_number):
            with _cache_lock:
                _synthesis_cache[cache_key] = None
            return None
    except Exception:  # noqa: BLE001 (fail-open: active-run check must not block PR action synthesis)
        log.debug("synthesize.active_run_check_failed", issue=issue_number, exc_info=True)

    return await _fetch_and_interpret_reviews(issue_number, pr_number, cache_key)


def invalidate_synthesis_cache(issue: str, pr: int) -> None:
    """Invalidate synthesized PR actions cache for an issue/PR pair."""
    with _cache_lock:
        _synthesis_cache.pop((issue, pr), None)
        _issue_pr_cache.pop(issue, None)


async def get_synthesized_handoff() -> dict | None:
    """Build a handoff-shaped dict from PR review state for recent done runs.

    Queries recent completed developer/review runs that have a PR, then
    synthesizes actionable handoff buttons from the PR's review state.
    """
    from sqlalchemy import func, select

    from sova.db.models import TaskRun

    try:
        cutoff = datetime.now(timezone.utc) - timedelta(hours=24)
        async with await get_session() as session:
            async with session.begin():
                stmt = (
                    select(TaskRun)
                    .where(
                        TaskRun.status == TaskStatus.DONE,
                        TaskRun.role.in_(["developer", "command:review-pr"]),
                        TaskRun.pr_number.isnot(None),
                        func.coalesce(TaskRun.ended_at, TaskRun.started_at) >= cutoff,
                    )
                    .order_by(func.coalesce(TaskRun.ended_at, TaskRun.started_at).desc())
                    .limit(2)
                )
                result = await session.execute(stmt)
                runs = result.scalars().all()

        for run in runs:
            if not run.issue_number or run.pr_number is None:
                continue
            actions = await synthesize_pr_actions(run.issue_number)
            if actions:
                return {
                    "source": "pr-review-state",
                    "status": "awaiting_action",
                    "issue": run.issue_number,
                    "pr_number": run.pr_number,
                    "summary": "Actions synthesized from PR review state",
                    "next_actions": actions,
                }
    except (OSError, RuntimeError, SQLAlchemyError):
        log.debug("synthesized_handoff.failed", exc_info=True)

    return None


# Network outage self-heal -----------------------------------------------------

# Roles with no checkpoint to resume from: a `command:*` run is a fresh
# `claude -p` slash-command conversation, and the supervisor's next poll
# re-proposes the action anyway, so retrying one here is redundant mechanism.
# `reviewer` is excluded too: it is a non-pipeline role with no `--resume`
# checkpoint of its own, and auto-resuming a failed review risks posting a
# stale verdict rather than a fresh one against the PR's current head.
_SELF_HEAL_ROLES = frozenset({"developer", "researcher", "planner"})
_SELF_HEAL_STATUSES = frozenset({TaskStatus.FAILED, TaskStatus.INTERRUPTED})


async def attempt_network_self_heal(project_dir: Path | None = None) -> list[dict] | None:
    """Resume runs that failed because of a network outage, once it has cleared.

    Deliberately narrow. The general-purpose auto-retry this codebase used to
    have was removed for being unpredictable (migration
    ``020_drop_task_run_retry_columns``); the difference here is that
    eligibility requires the persisted error text to *positively* identify a
    transport failure. Overlapping the outage window is only a filter, never
    evidence, so an unrelated bug that happened to fail during an outage is
    never resumed.

    Resume rather than respawn: ``sova run --resume`` skips already-completed
    steps, which is the whole point (the incident that motivated this lost a
    14-minute, $5.65 developer run that failed at its final ``git push``). A run
    that completed no steps degenerates to a fresh spawn on its own, so there is
    one code path and no classifier deciding between them.

    Returns the resumes it started, None when the attempt itself failed (logged).
    """
    try:
        from sova.supervisor.network_health import get_connectivity_tracker

        cfg = load_config(project_dir)
        guard = cfg.network_guard
        if not guard.enabled or not guard.auto_resume:
            return []

        tracker = get_connectivity_tracker()
        if tracker.is_down():
            return []
        # Flap guard: a connection that has only just answered may be about to
        # drop again, and spending the retry budget on it is how an outage
        # exhausts the cap without ever shipping anything.
        healthy_for = tracker.healthy_for_seconds()
        if healthy_for < guard.recovery_grace_seconds:
            log.debug("self_heal.grace_not_met", healthy_for=round(healthy_for))
            return []

        candidates = await _find_self_heal_candidates(project_dir, guard.resume_window_minutes)
        if not candidates:
            return []

        if guard.max_auto_resumes_per_hour:
            recent = await _count_recent_resumes(project_dir)
            if recent >= guard.max_auto_resumes_per_hour:
                log.info("self_heal.hourly_cap_reached", recent=recent, cap=guard.max_auto_resumes_per_hour)
                return []

        # One per tick. The 5-minute recovery loop is the rate limiter, so a
        # multi-project outage recovers steadily instead of spawning a herd into
        # the slot limit the moment the connection returns.
        return await _resume_one(candidates[0], project_dir)
    except (OSError, RuntimeError, SQLAlchemyError):
        log.warning("self_heal.failed", exc_info=True)
        return None


async def _find_self_heal_candidates(project_dir: Path | None, window_minutes: int) -> list[dict]:
    """Return resumable outage-failed runs, most valuable first.

    One candidate per issue (the newest), skipping any issue that already has a
    newer run which is running or done, and any run that has already been
    resumed once.
    """
    from decimal import Decimal

    from sqlalchemy import func, select

    from sova.db.models import StepExecution, TaskRun
    from sova.utils.network import looks_like_network_outage

    cutoff = datetime.now(timezone.utc) - timedelta(minutes=window_minutes)
    candidates: list[dict] = []

    async with await get_session(project_dir=project_dir) as session:
        async with session.begin():
            stmt = (
                select(TaskRun)
                .where(
                    TaskRun.status.in_(_SELF_HEAL_STATUSES),
                    # Stronger than status alone: excludes a deliberate stop, a
                    # watchdog kill and an external signal, none of which should
                    # be undone by an automatic resume.
                    TaskRun.termination_reason.is_(None),
                    TaskRun.role.in_(_SELF_HEAL_ROLES),
                    func.coalesce(TaskRun.ended_at, TaskRun.started_at) >= cutoff,
                )
                .order_by(func.coalesce(TaskRun.ended_at, TaskRun.started_at).desc())
            )
            runs = list((await session.execute(stmt)).scalars().all())

            seen_issues: set[str] = set()
            for run in runs:
                # Marked before any eligibility check, not after: `runs` is
                # ordered newest-first across all issues, so the first row
                # seen for an issue is always its newest matching run. If that
                # newest run is ineligible (not an outage, or itself a resume),
                # the issue must be skipped entirely rather than falling
                # through to an older run, which would resume stale work out
                # from under a more recent attempt.
                issue = run.issue_number or ""
                if not issue or issue in seen_issues:
                    continue
                seen_issues.add(issue)

                if not looks_like_network_outage(run.error_message):
                    continue
                # A run that is itself a resume is never resumed again. This
                # caps every chain at one automatic follow-up without needing a
                # column to tell automatic resumes from human ones: if the
                # retry also died, a flapping connection would otherwise keep
                # spending the budget, and handing back to a human at that
                # point is the safer default given this codebase removed its
                # general auto-retry for being unpredictable.
                if run.resumed_from_id is not None:
                    continue

                # The helpers only build the queries; this function's session runs them.
                if await session.scalar(_newer_run_count(run)):
                    continue
                if await session.scalar(_resume_count(run.id)):
                    continue

                steps_done = await session.scalar(
                    select(func.count(StepExecution.id)).where(
                        StepExecution.task_run_id == run.id,
                        StepExecution.status.in_(("passed", "done")),
                    )
                )
                candidates.append(
                    {
                        "run_id": run.id,
                        "issue": issue,
                        "role": run.role,
                        "pr_number": run.pr_number,
                        "steps_done": int(steps_done or 0),
                        "cost": run.total_cost_usd if run.total_cost_usd is not None else Decimal("0"),
                    }
                )

    # Most recovered work first, so the run that is nearly finished goes before
    # one that did nothing if the slot limit only allows a single resume.
    candidates.sort(key=lambda c: (c["steps_done"], c["cost"]), reverse=True)
    return candidates


def _newer_run_count(run: TaskRun) -> Select:
    """Count of this issue's later runs, regardless of status; nonzero means skip the candidate.

    This is what stops a resume from duplicating work the system already redid
    on its own: in the motivating incident the supervisor respawned both issues
    four minutes later, which makes every earlier candidate for those issues
    pure waste (and a potential duplicate PR). Deliberately unfiltered by
    status: `seen_issues` already ensures only the single newest run matching
    the outer query's SQL filters reaches this check, so a hit here can only
    come from a newer row the outer query excluded for an unrelated reason
    (role, time window, termination_reason, or a status outside
    `_SELF_HEAL_STATUSES`), a case this function must still catch.
    """
    from sqlalchemy import func, select

    from sova.db.models import TaskRun

    return select(func.count(TaskRun.id)).where(TaskRun.issue_number == run.issue_number, TaskRun.id > run.id)


def _resume_count(run_id: int) -> Select:
    """Count of runs that already resumed this one; nonzero means skip the candidate.

    ``resumed_from_id`` is written by WorkflowEngine for every ``--resume``
    spawn, so it marks "already handled" with no new column (the retry-tracking
    columns a previous design used were dropped in migration 020 and are
    deliberately not being re-added). A human-initiated resume sets it too,
    which is correct: it also means this run has been dealt with.
    """
    from sqlalchemy import func, select

    from sova.db.models import TaskRun

    return select(func.count(TaskRun.id)).where(TaskRun.resumed_from_id == run_id)


async def _count_recent_resumes(project_dir: Path | None) -> int:
    """Count resumes started in the last hour, as the per-project rate cap.

    Counts every resume rather than only automatic ones: a human already
    retrying this project repeatedly is exactly when an automatic resume should
    hold off, and it needs no marker column to distinguish them.
    """
    from sqlalchemy import func, select

    from sova.db.models import TaskRun

    cutoff = datetime.now(timezone.utc) - timedelta(hours=1)
    async with await get_session(project_dir=project_dir) as session:
        async with session.begin():
            count = await session.scalar(
                select(func.count(TaskRun.id)).where(
                    TaskRun.resumed_from_id.isnot(None),
                    TaskRun.started_at >= cutoff,
                )
            )
    return int(count or 0)


async def _resume_one(candidate: dict, project_dir: Path | None) -> list[dict]:
    """Resume a single candidate through the normal spawn path.

    ``attempt_network_self_heal()`` runs from the background
    ``_periodic_recovery_loop``, not a request context, so the per-request
    ``get_project_slug()`` contextvar ``start_agent()`` would otherwise fall
    back to is never set there. In multi-project mode that left every resume
    landing on the unpopulated ``_DEFAULT_SLUG`` pool regardless of which
    project ``candidate`` actually came from. Resolving the slug from
    ``project_dir`` explicitly mirrors ``progression.py:execute_decision()``,
    which resolves the same way for the same reason. A ``None`` result (no
    ``project_dir``, or a single-project-mode directory that was never
    registered) falls through to ``start_agent()``'s existing default
    resolution, which is correct there since that pool's project_dir is
    pre-seeded by ``set_project_dir()``.
    """
    from sova.config.registry import find_slug_for_path
    from sova.runs.lifecycle import start_agent

    slug = find_slug_for_path(project_dir) if project_dir else None

    # force=False on purpose: the memory, connectivity, slot and issue-conflict
    # checks all still apply. An automatic resume is the last thing that should
    # be allowed to bypass them.
    result = await start_agent(
        candidate["issue"],
        role=candidate["role"],
        resume_run_id=candidate["run_id"],
        pr_number=candidate["pr_number"],
        slug=slug,
        autonomous=True,
    )

    if result.get("error"):
        log.warning(
            "self_heal.resume_rejected",
            run_id=candidate["run_id"],
            issue=candidate["issue"],
            error=result["error"],
        )
        return []

    log.info(
        "self_heal.resumed",
        run_id=candidate["run_id"],
        new_run_id=result.get("run_id"),
        issue=candidate["issue"],
        role=candidate["role"],
        steps_done=candidate["steps_done"],
    )
    _emit_self_heal_event(candidate)
    return [{**candidate, "new_run_id": result.get("run_id")}]


def _emit_self_heal_event(candidate: dict) -> None:
    try:
        skipped = f" Skipping {candidate['steps_done']} completed step(s)." if candidate["steps_done"] else ""
        hooks.emit_feed(
            f"#{candidate['issue']} {candidate['role']} resumed after network recovery",
            severity="info",
            detail=f"The previous run failed while the connection was down.{skipped}",
            category="connectivity",
        )
    except Exception:  # noqa: BLE001 (feed emission must never break the resume it reports)
        log.debug("self_heal.emit_failed", exc_info=True)
