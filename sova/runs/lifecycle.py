"""Agent process lifecycle: start/stop/wait, status queries.

Manages concurrent agent processes per project.
Uses sova.ipc.runtime.AgentRuntime under the hood.
Delegates DB persistence to agent_db, pool management to agent_pool,
context resolution to agent_context, validation to agent_validation,
pipeline progress to agent_progress, resource monitoring to agent_resource,
completion handling to agent_finalize, and approval flow to agent_approval.
"""

from __future__ import annotations

import asyncio
import os
import shlex
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, NotRequired, TypedDict

from sqlalchemy.exc import SQLAlchemyError

from sova.commands.recipes import RecipeUnavailable
from sova.commands.staleness import StaleCopy, StaleReason
from sova.commands.tech_guidance import with_guidance_line
from sova.config.loader import load_config
from sova.config.models import RUNTIME_MODEL_PIN_ROLES, ProjectConfig
from sova.core.output import OutputWriter
from sova.core.ownership import OPERATOR_START_ENV
from sova.core.state import MANUAL_STOP_CAUSE, TASK_RUN_TERMINAL, TaskStatus
from sova.db.limits import LIST_LIMIT_DEFAULT, LIST_LIMIT_MAX
from sova.db.session import get_session
from sova.ipc.codex_runtime import _codex_extra_env
from sova.ipc.runtime import (
    DIRECT_SPAWN_ROLES,
    RUN_RUNTIME_MODEL_OVERRIDE_ENV,
    AgentRuntime,
    get_runtime,
    project_scoped_runtimes_enabled,
    runtime_for,
    spawn_direct,
)
from sova.llm.backends import TIER_NAMES
from sova.llm.client import RUN_MODEL_OVERRIDE_ENV
from sova.runs import hooks
from sova.runs.adopt import hold_spawn_claim
from sova.runs.approval import (
    _finish_despite_cancellation,
    _link_run_to_lifecycle,
)
from sova.runs.context import (
    LaunchCredentialError,
    _resolve_branch_name,
    _resolve_command_context,
    _resolve_command_prompt,
    _resolve_issue_from_pr,
    _resolve_issue_worktree,
    _resolve_project_gh_env,
    command_args_error,
    jira_credential_error,
    known_command_names,
    with_check_worker_cap,
)
from sova.runs.db import (
    PRIOR_STATE_KEY,
    SUITABILITY_CHECK_KEY,
    SUITABILITY_OVERRIDDEN,
    SUITABILITY_RESUMABLE,
    SUITABILITY_SKIPPED,
    _create_task_run,
    _fetch_run_states,
    _finalize_orphaned_run,
    _load_suitability_check,
    _load_task_run_role,
    _update_task_run_output_path,
    _update_task_run_pid,
)
from sova.runs.finalize import (
    _wait_and_finalize,
)
from sova.runs.pool import (
    AgentState,
    ProjectAgents,
    _evict_completed_for_issue,
    _prune_completed,
    get_project_agents,
)
from sova.runs.progress import (
    get_step_progress,
    started_run_label,
)
from sova.runs.resource import (
    _background_tasks,
    _start_resource_monitoring,
)
from sova.runs.restart_hold import notify_restart_required_once, restart_hold_refusal
from sova.runs.validation import (
    ReviewMove,
    _check_issue_conflict,
    _transition_to_in_progress,
    blocked_by_label,
    canonical_role,
    check_developer_state,
    check_issue_budget,
    check_issue_suitability,
    check_memory_pressure,
    check_network_connectivity,
    check_stale_command,
    check_write_ownership,
    dispatched_role,
    fetch_launch_task,
    human_only_epic_refusal,
    move_to_review_for_launch,
    unknown_role_refusal,
)
from sova.utils.agent_leases import acquire_lease_for, release_lease
from sova.utils.formatting import as_utc, format_cost_usd
from sova.utils.logging import get_logger

if TYPE_CHECKING:
    from sova.adapters.base import Task
    from sova.db.models import TaskRun

log = get_logger(component="dashboard.control")

# The error code of a start refused because every agent slot is taken: the Work page queues the issue instead.
NO_FREE_SLOT = "no_free_slot"
# A goal sent with a role other than the planner.
GOAL_NEEDS_PLANNER = "goal_needs_planner"
# Codes of a start that failed rather than being refused: the request was valid, but the run record or the spawn
# broke. handoff_store.execute_action() reports them as FAILED (HTTP 500), not as a 409 refusal.
RUN_RECORD_FAILED = "run_record_failed"
SPAWN_FAILED = "spawn_failed"
CREDENTIAL_UNAVAILABLE = "credential_unavailable"
# The caller's own write ahead of the launch did not go through, so nothing was started.
BEFORE_LAUNCH_FAILED = "before_launch_failed"

# What a caller must have done before its run exists: returns why it could not be, "" once it is.
BeforeLaunch = Callable[[], Awaitable[str]]


class ActiveAgentEntry(TypedDict):
    """One running agent in ``get_all_agents()``/``get_unified_agents()``.

    Only an agent in this process's pool has a resource reading (``cpu_percent``, ``memory_rss_bytes``);
    ``get_unified_agents()`` sets ``source`` on every entry: ``dashboard`` for the pool, ``external`` for a
    CLI-spawned run found in the database.
    """

    run_id: int
    issue: str | None
    role: str
    status: str
    pid: int
    current_step: str
    pipeline_variant: str
    step_index: int
    total_steps: int
    elapsed_seconds: int
    cost_usd: str
    output_lines: int
    pr_number: int | None
    cpu_percent: NotRequired[float | None]
    memory_rss_bytes: NotRequired[int | None]
    source: NotRequired[str]


class CompletedAgentEntry(TypedDict):
    """One recently completed agent in ``get_all_agents()``."""

    run_id: int
    issue: str | None
    role: str
    status: str
    cost_usd: str
    completed_seconds_ago: int
    pr_number: int | None


class ActiveAgentsResponse(TypedDict):
    """``GET /agents/active``: running and recently completed agents, and the pool's slots.

    ``truncated`` is true when ``limit`` left live CLI-spawned runs out of ``agents`` (the pool is never cut).
    """

    agents: list[ActiveAgentEntry]
    completed: list[CompletedAgentEntry]
    max_concurrent: int
    slots_available: int
    truncated: bool


class StartAgentResponse(TypedDict):
    """A successful ``start_agent()`` result, as ``POST /agents/start`` returns it (a refusal is an error status).

    ``status`` is ``started``; ``warnings`` is present only when the run ignores the requested model, ``notice``
    only when the start removed the issue's human-only or needs-spec label.
    """

    status: str
    run_id: int
    pid: int
    role: str
    warnings: NotRequired[list[str]]
    notice: NotRequired[str]


# The error codes of a command start_command() refuses before anything else: a name outside the
# command catalog, or an argument outside COMMAND_ARG_KEYS or its value shape. Both HTTP routes
# (``/agents/command`` and ``/handoff/execute``) answer them with 400.
UNKNOWN_COMMAND = "unknown_command"
INVALID_COMMAND_ARGS = "invalid_command_args"
COMMAND_INPUT_ERRORS = frozenset({UNKNOWN_COMMAND, INVALID_COMMAND_ARGS})

# The trusted SOVA CLI owns tracker credentials and writes for these roles.
# Reviewer and triage do not run a workflow step pipeline.
_DIRECT_SPAWN_ROLES = DIRECT_SPAWN_ROLES
_GITHUB_PR_ROLES = frozenset({"developer", "reviewer"})


def _with_notice(result: dict, notice: str) -> dict:
    """*result* carrying *notice*, or as it is when there is none."""
    return {**result, "notice": notice} if notice else result


def _failed_start(error: str, code: str, notice: str) -> dict:
    """The result of a start that broke after its launch checks passed.

    *notice* (the label the start removed, which is not put back) is in the error text too, the one part every
    caller shows.
    """
    return _with_notice({"error": f"{error}. {notice}" if notice else error, "code": code}, notice)


def _project_runtime(project_dir: Path | None) -> AgentRuntime:
    """The coding runtime *project_dir* is configured for; the one resolver for spawning and adopting a run.

    A multi-project server keeps one runtime per project (``runtime_for()``); everywhere else the global
    runtime is the project's own, read through this module's ``get_runtime`` name. May read the project's
    config, so an event-loop caller uses ``_project_runtime_async()``.
    """
    return runtime_for(project_dir) if project_scoped_runtimes_enabled() else get_runtime()


async def _project_runtime_async(project_dir: Path | None) -> AgentRuntime:
    """``_project_runtime()`` off the event loop: a project's runtime may need its config read first."""
    if not project_scoped_runtimes_enabled():
        return get_runtime()
    return await asyncio.to_thread(_project_runtime, project_dir)


# Roles whose ``sova run --run-id`` process runs a WorkflowEngine and persists its own output rows to the run
# (step markers, agent text). The dashboard buffers and streams that process's stdout for such a run but never
# persists it, so the engine's rows are the run's one stored, ordered line sequence; its stderr is stored once at
# finalization (``_persist_stderr_tail``). Reviewer and planner runs have no engine writer, so the dashboard's is
# their only one. ``tests/test_agent_output.py`` pins this set to the roles that construct a WorkflowEngine, and
# ``start_command()`` never consults it: a command run is ``claude -p /<command>``, never an engine process.
ENGINE_WRITER_ROLES = frozenset({"developer", "researcher"})


def make_output_writer(project_dir: Path, run_id: int, role: str | None) -> OutputWriter | None:
    """The dashboard's persisting writer for a ``sova run`` run, or ``None`` when its engine persists the output."""
    if (role or "developer") in ENGINE_WRITER_ROLES:
        return None
    return OutputWriter(project_dir, run_id)


# Triage's direct spawn is for tracker access. Keep the internal model override
# set scoped to the roles that previously offered it.
LLM_MODEL_OVERRIDE_ROLES = _DIRECT_SPAWN_ROLES - {"triage"}

# Direct-spawn roles whose launch-modal Model choice reaches a runtime: the
# ``sova run`` child reads it from ``RUN_RUNTIME_MODEL_OVERRIDE_ENV`` and pins
# every tool-using step to it (agent_dispatch, issue #1039). The same set the
# config pin uses (sova.config.models.RUNTIME_MODEL_PIN_ROLES), since only
# those roles have steps that reach the coding-agent runtime. Any other
# direct-spawn role keeps ignoring the choice with a warning, and so does a
# bare tier alias for any role: see _is_runtime_model_pin().


def _is_runtime_model_pin(role: str, model: str | None) -> bool:
    """Whether a start request's *model* becomes a runtime pin for *role*.

    A bare tier alias (``sonnet``) is not a catalog ID: pinned, it would skip
    the backend-aware ``resolve_alias()`` every routed model goes through, and
    ``backend_can_serve()`` documents a bare tier name as unservable on Vertex
    and Bedrock. The alias keeps the old behavior for a direct-spawn role: it
    is ignored with a warning.
    """
    return bool(model) and role in RUNTIME_MODEL_PIN_ROLES and model not in TIER_NAMES


def llm_model_override_role_error(role: str | None) -> str | None:
    """Return why *role* cannot take a per-run LLM model override, or None if it can."""
    effective_role = role if role is not None else "developer"
    if effective_role in LLM_MODEL_OVERRIDE_ROLES:
        return None
    return (
        f"The {effective_role} role cannot honor a per-run internal LLM model override; "
        f"supported roles: {', '.join(sorted(LLM_MODEL_OVERRIDE_ROLES))}"
    )


# Status queries


async def get_all_agents(slug: str | None = None) -> ActiveAgentsResponse:
    """Get status of all running + recently completed agents."""
    pa = get_project_agents(slug)
    now = time.monotonic()

    _prune_completed(pa, now)

    all_run_ids = [a.run_id for a in pa.agents.values()] + [ca.run_id for ca in pa.recently_completed]
    db_states = await _fetch_run_states(all_run_ids)

    agents: list[ActiveAgentEntry] = []
    # A copy: the loop awaits, and a run that starts or ends meanwhile changes the dict.
    for agent in list(pa.agents.values()):
        elapsed = now - agent.started_at
        db = db_states.get(agent.run_id, {})
        current_step = db.get("current_step", "agent")
        progress = await get_step_progress(
            current_step, role=agent.role, pr_number=db.get("pr_number"), project_dir=agent.project_dir
        )
        cpu_pct = None
        mem_rss = None
        collector = agent.resource_collector
        if collector is not None and collector.samples:
            latest = collector.samples[-1]
            cpu_pct = latest.cpu_percent
            mem_rss = latest.memory_rss_bytes
        agents.append(
            {
                "run_id": agent.run_id,
                "issue": agent.issue,
                "role": agent.role,
                "status": db.get("status", TaskStatus.RUNNING),
                "pid": agent.process.pid,
                "current_step": current_step,
                "pipeline_variant": progress.get("pipeline_variant", "developer"),
                "step_index": progress["step_index"],
                "total_steps": progress["total_steps"],
                "elapsed_seconds": round(elapsed),
                "cost_usd": db.get("cost_usd", format_cost_usd(agent.last_result_cost)),
                "output_lines": len(agent.output_lines),
                "pr_number": db.get("pr_number"),
                "cpu_percent": cpu_pct,
                "memory_rss_bytes": mem_rss,
            }
        )

    completed: list[CompletedAgentEntry] = []
    for ca in pa.recently_completed:
        db = db_states.get(ca.run_id, {})
        completed.append(
            {
                "run_id": ca.run_id,
                "issue": ca.issue,
                "role": ca.role,
                "status": ca.status,
                "cost_usd": format_cost_usd(ca.cost),
                "completed_seconds_ago": round(now - ca.completed_at),
                "pr_number": db.get("pr_number"),
            }
        )

    return {
        "agents": agents,
        "completed": completed,
        "max_concurrent": pa.max_concurrent,
        "slots_available": max(0, pa.max_concurrent - len(pa.agents)),
        "truncated": False,
    }


async def _live_external_runs(
    project_dir: Path, exclude_ids: set[int], *, limit: int, since: datetime | None
) -> tuple[list[TaskRun], bool]:
    """Up to *limit* non-terminal runs outside *exclude_ids* whose recorded pid is alive, newest started first, and
    whether more live runs were left out.

    The limit applies to live runs, not to the rows read: a dead pid the liveness sweep has not repaired yet must
    not hide an older live run, so candidates are read in pages until one live run past the limit is found (so a
    cut list says so) or none remain. The page size is at least ``LIST_LIMIT_DEFAULT``, never the caller's limit
    alone, so a small limit over many dead rows does not cost one query per row. Pages follow a ``(started_at, id)``
    keyset, not an offset, so a run that turns terminal between two pages cannot shift a live run out of the scan.
    """
    from sqlalchemy import and_, or_, select

    from sova.db.models import TaskRun
    from sova.runs.recovery import _is_process_alive

    stmt = (
        select(TaskRun)
        .where(
            TaskRun.status.notin_(TASK_RUN_TERMINAL),
            TaskRun.pid.isnot(None),
            TaskRun.id.notin_(exclude_ids),
        )
        .order_by(TaskRun.started_at.desc(), TaskRun.id.desc())
    )
    if since is not None:
        stmt = stmt.where(TaskRun.started_at >= as_utc(since))
    page_size = max(limit, LIST_LIMIT_DEFAULT)
    live: list[TaskRun] = []
    async with await get_session(project_dir=project_dir) as session, session.begin():
        while len(live) <= limit:
            page = (await session.execute(stmt.limit(page_size))).scalars().all()
            live.extend(run for run in page if _is_process_alive(run.pid))
            if len(page) < page_size:
                break
            last = page[-1]
            stmt = stmt.where(
                or_(
                    TaskRun.started_at < last.started_at,
                    and_(TaskRun.started_at == last.started_at, TaskRun.id < last.id),
                )
            )
    return live[:limit], len(live) > limit


async def get_unified_agents(
    slug: str | None = None, *, limit: int = LIST_LIMIT_DEFAULT, since: datetime | None = None
) -> ActiveAgentsResponse:
    """Get all agents: dashboard-spawned (in-memory) + CLI-spawned (DB with alive PID).

    ``limit`` and ``since`` bound the live CLI-spawned runs listed (newest started first, started at or after
    ``since``); the dashboard's own agents are always listed, since the slot limit already bounds them.
    """
    base = await get_all_agents(slug)
    pa = get_project_agents(slug)

    in_memory_run_ids = {a["run_id"] for a in base["agents"]}

    try:
        runs, base["truncated"] = await _live_external_runs(
            pa.project_dir, in_memory_run_ids, limit=min(limit, LIST_LIMIT_MAX), since=since
        )

        now = datetime.now(timezone.utc)
        for run in runs:
            progress = await get_step_progress(
                run.current_step, role=run.role, pr_number=run.pr_number, project_dir=pa.project_dir
            )
            started = run.started_at or now
            if started.tzinfo is None:
                started = started.replace(tzinfo=timezone.utc)
            elapsed = (now - started).total_seconds()
            base["agents"].append(
                {
                    "run_id": run.id,
                    "issue": run.issue_number,
                    "role": run.role,
                    "status": run.status,
                    "pid": run.pid,
                    "current_step": run.current_step or "agent",
                    "pipeline_variant": progress.get("pipeline_variant", "developer"),
                    "step_index": progress["step_index"],
                    "total_steps": progress["total_steps"],
                    "elapsed_seconds": round(elapsed),
                    "cost_usd": format_cost_usd(run.total_cost_usd),
                    "output_lines": 0,
                    "source": "external",
                    "pr_number": run.pr_number,
                }
            )
    except (OSError, RuntimeError, SQLAlchemyError):
        log.debug("unified_agents.external_fetch_failed", exc_info=True)

    for agent in base["agents"]:
        if "source" not in agent:
            agent["source"] = "dashboard"

    return base


# Agent lifecycle


# Recent runs scanned for a recoverable PR; each distinct PR among them may cost one GitHub lookup.
_RECOVER_PR_RUN_LIMIT = 20
# Overall cap on those serial lookups, so a slow GitHub cannot hold start_agent() before the spawn.
_RECOVER_PR_DEADLINE = 10.0  # seconds


class AmbiguousPRError(Exception):
    """Several recovered PRs are or may be open and nothing selected one: the run would otherwise guess which."""

    def __init__(self, candidates: list[int]) -> None:
        super().__init__(f"several PRs open or unconfirmed: {candidates}")
        self.candidates = candidates


def _ambiguous_pr_refusal(issue: str, exc: AmbiguousPRError) -> dict:
    listed = ", ".join(f"#{pr}" for pr in exc.candidates)
    log.warning("start_agent.pr_ambiguous", issue=issue, candidates=exc.candidates)
    label = f"#{issue}" if issue.isdigit() else issue
    return {
        "error": (
            f"Issue {label} has several PRs that are or may be open ({listed}) and none was selected. "
            "Start the run with the PR to continue, or from its reviewer handoff."
        ),
        "code": "pr_ambiguous",
        "candidates": exc.candidates,
    }


async def _first_open_pr(candidates: list[int], project_dir: "Path") -> int | None:
    """Return the one candidate PR not confirmed closed, so a newer merged PR cannot mask an older open one.

    A candidate is picked only when every other candidate is confirmed closed. Raises AmbiguousPRError when more
    than one is open or unconfirmed: a recovered PR is a heuristic, not a selection, and picking the newest of two
    open PRs can edit the wrong one (issue #1666). A lone candidate whose state could not be confirmed is still
    picked. With no GitHub repo configured, or a config that cannot be loaded, no state can be confirmed: a lone
    candidate is picked and several raise. Lookups stop at ``_RECOVER_PR_DEADLINE``: every candidate not yet
    answered then counts as unconfirmed. Duplicates are dropped first, keeping newest-first order.
    """
    from sova.git.pr import PROpenState, get_pr_open_state

    candidates = list(dict.fromkeys(candidates))
    if not candidates:
        return None
    try:
        cfg = load_config(project_dir)
    except Exception:  # noqa: BLE001 (an unreadable config leaves open-ness unknown rather than proving a PR closed)
        log.warning("start_agent.pr_state_config_failed", exc_info=True)
        cfg = None
    if cfg is None or not cfg.github_repo:
        if len(candidates) > 1:
            raise AmbiguousPRError(candidates)
        return candidates[0]

    not_closed: list[int] = []
    checked = 0
    try:
        async with asyncio.timeout(_RECOVER_PR_DEADLINE):
            for pr in candidates:
                state = await get_pr_open_state(pr, repo=cfg.github_repo, github_user=cfg.github_user)
                checked += 1
                if state is not PROpenState.NOT_OPEN:
                    not_closed.append(pr)
                    if len(not_closed) > 1:
                        break  # already ambiguous: the remaining lookups cannot change the answer
    except TimeoutError:
        log.warning("start_agent.pr_state_deadline", checked=checked, candidates=candidates)
        not_closed.extend(candidates[checked:])
    if len(not_closed) > 1:
        raise AmbiguousPRError(not_closed)
    return not_closed[0] if not_closed else None


async def _recover_last_pr_number(issue: str, project_dir: "Path") -> int | None:
    """Return the pr_number of the most recent non-successful terminal developer run whose PR is still open.

    Raises AmbiguousPRError when those runs name more than one PR that is open or unconfirmed.
    """
    try:
        from sqlalchemy import select

        from sova.db.models import TaskRun

        async with await get_session(project_dir=project_dir) as session:
            stmt = (
                select(TaskRun.pr_number)
                .where(
                    TaskRun.issue_number == issue,
                    TaskRun.role == "developer",
                    TaskRun.pr_number.is_not(None),
                    TaskRun.status.in_(
                        {TaskStatus.INTERRUPTED, TaskStatus.FAILED, TaskStatus.PAUSED, TaskStatus.STOPPED}
                    ),
                )
                .order_by(TaskRun.id.desc())
                .limit(_RECOVER_PR_RUN_LIMIT)
            )
            result = await session.execute(stmt)
            candidates = list(dict.fromkeys(result.scalars().all()))

        if not candidates:
            return None
        pr = await _first_open_pr(candidates, project_dir)
        if pr is None:
            log.info("start_agent.no_open_pr_to_recover", issue=issue, candidates=candidates)
        else:
            log.info("start_agent.recovered_pr_number", issue=issue, pr_number=pr)
        return pr
    except (OSError, RuntimeError, SQLAlchemyError):
        log.debug("start_agent.recover_pr_number_failed", issue=issue, exc_info=True)
        return None


async def _developer_pr_number(
    issue: str, requested: int | None, project_dir: "Path", *, resuming: bool = False
) -> int | None:
    """The PR a developer run on *issue* continues: *requested* unless GitHub confirms it closed, else a recovered one.

    A Rerun button on an old run row sends that run's PR, which may have been merged since. Keeping it would
    start the run in the merged branch's worktree and store the merged number on the new run.

    A resumed run keeps the checkpoint's branch, worktree and completed steps, which belong to its own PR. When
    that PR is closed no other PR is substituted: the number is dropped so ``DeveloperRole`` resets the
    checkpoint, and a recovered PR would otherwise be paired with the closed PR's worktree.

    Raises AmbiguousPRError when the PR is recovered and more than one candidate is open or unconfirmed; a
    requested open PR never raises. ``start_agent()`` is the only caller and turns it into a ``pr_ambiguous``
    refusal.
    """
    if requested:
        if await _first_open_pr([requested], project_dir) is not None:
            return requested
        log.info(
            "start_agent.pr_not_open",
            issue=issue,
            pr=requested,
            message=f"PR #{requested} is merged or closed: dropped the PR number",
        )
        if resuming:
            return None
    return await _recover_last_pr_number(issue, project_dir)


def _isolation_error(kind: str, pr_number: int, branch_name: str, reasons: list[str] | None = None) -> str:
    """The refusal for a PR-based start left in the project directory, naming the cause when one is known.

    *reasons* are ``_resolve_issue_worktree()``'s: a base-only checkout, or worktree directories that hold other
    branches and were left untouched.
    """
    error = f"Cannot start PR-based {kind}: worktree isolation failed for PR {pr_number}"
    if not branch_name:
        error += " (its head branch could not be read from GitHub; check access and retry)"
    elif reasons:
        error += f" ({'; '.join(reasons)})"
    return error


async def _spawn_config(project_dir: Path) -> ProjectConfig | None:
    """The project's config for ``AgentRuntime.spawn()``, or None (the runtime's defaults) when it cannot be loaded."""
    try:
        return await asyncio.to_thread(load_config, project_dir)
    except Exception:  # noqa: BLE001 (a spawn must not fail on config; None starts the agent with the defaults)
        log.warning("spawn_config.failed", exc_info=True)
        return None


def _resolve_config_model(project_dir: Path) -> str | None:
    """Return the agent model alias from SOVA config, or None if unset."""
    try:
        cfg = load_config(project_dir)
        return cfg.agent.model or None
    except Exception:  # noqa: BLE001 (model resolution falls back to the runtime default)
        log.warning("resolve_config_model.failed", exc_info=True)
        return None


def _resolve_config_fallback_model(project_dir: Path) -> str | None:
    """Return the first fallback model from SOVA config, or None if empty."""
    try:
        cfg = load_config(project_dir)
        return cfg.agent.fallback_models[0] if cfg.agent.fallback_models else None
    except Exception:  # noqa: BLE001 (model resolution falls back to the runtime default)
        log.warning("resolve_config_fallback_model.failed", exc_info=True)
        return None


def _resolve_repo_context_agent_enabled(project_dir: Path) -> bool:
    """Return whether the reviewer's optional read-only Codex repo-context sub-call is enabled.

    Gates re-admitting ``CODEX_API_KEY`` into the reviewer's spawn: the feature
    defaults off, and the key must not be exported into the reviewer's `sova
    run` process (and everything it spawns) when nothing will ever read it.
    """
    try:
        return load_config(project_dir).review.repo_context_agent
    except Exception:  # noqa: BLE001 (config load failure defaults the feature off)
        log.warning("resolve_repo_context_agent_enabled.failed", exc_info=True)
        return False


async def _record_budget_override(issue: str, run_id: int, budget_error: dict, project_dir: Path) -> None:
    """Persist a BudgetOverride record and emit a feed event."""
    from decimal import Decimal

    from sova.db.models import BudgetOverride

    spend = budget_error.get("total_cost_usd", "0")
    limit = budget_error.get("max_issue_budget", "0")
    try:
        async with await get_session(project_dir=project_dir) as session:
            async with session.begin():
                override = BudgetOverride(
                    issue_number=issue,
                    task_run_id=run_id,
                    spend_usd=Decimal(str(spend)),
                    limit_usd=Decimal(str(limit)),
                )
                session.add(override)
        hooks.emit_feed(
            f"Budget override: issue #{issue} (${spend} / ${limit})",
            severity="warning",
            category="budget",
            metadata={"issue": issue, "run_id": run_id, "spend_usd": spend, "limit_usd": limit},
        )
        log.info("agent.budget_override_recorded", issue=issue, run_id=run_id, spend=spend, limit=limit)
    except (OSError, RuntimeError, SQLAlchemyError):
        log.warning("agent.budget_override_record_failed", issue=issue, run_id=run_id, exc_info=True)


async def issue_conflict(issue: str, *, slug: str | None = None) -> dict | None:
    """The error ``start_agent()`` would answer for an agent already running on *issue*, or None when clear.

    A read-only peek for a caller that writes tracker state before starting an agent, so a refused start does not
    leave that write behind. It takes no slot, so the answer can go stale: ``start_agent()`` still decides.
    """
    issue = issue.lstrip("#").strip()
    pa = get_project_agents(slug)
    async with pa._lock:
        return await _check_issue_conflict(issue, pa)


async def _record_credential_failure(
    pa: ProjectAgents, issue: str, role: str, pr_number: int | None, error: str, *, force: bool
) -> dict:
    """Create an already-failed run to make the launch error available in Work and run detail."""
    async with pa._lock:
        if issue and (conflict := await _check_issue_conflict(issue, pa, force=force)):
            return conflict
        run_id = await _create_task_run(issue or None, role, pa.project_dir, pr_number=pr_number, start_error=error)
    return {"error": error, "code": CREDENTIAL_UNAVAILABLE, "run_id": run_id}


@dataclass
class _LaunchPlan:
    """One ``start_agent()`` call: what was asked for, then what its stages resolved from it.

    A stage returns the refusal that ends the start, or None to go on. The stages run in a fixed order: each check
    is placed so that a start it refuses has not yet changed what a later one would have to undo.
    """

    pa: ProjectAgents
    cfg: ProjectConfig
    issue: str
    # None leaves the choice to the dispatcher; ``effective_role`` is the role that will run.
    role: str | None
    pr_number: int | None
    resume_run_id: int | None
    force: bool
    budget_override: bool
    enforce_suitability: bool
    override_suitability: bool
    autonomous: bool
    model: str | None
    llm_model_override: str | None
    planner_goal: str
    skip_handoff_clear: bool
    before_launch: BeforeLaunch | None = None

    effective_role: str | None = None
    # The tracker read shared between dispatch, the launch gates and the prior-state record.
    task: Task | None = None
    github_resolved: bool = False
    # Holds the launch's GitHub token, so a logged plan or a traceback's locals must not print it.
    gh_env: dict[str, str] | None = field(default=None, repr=False)
    pre_run_sha: str | None = None
    cwd: Path | None = None
    budget_exceeded: dict | None = None
    review_move: ReviewMove = field(default_factory=ReviewMove)
    run_id: int | None = None
    model_warning: str = ""
    agent: AgentState | None = None

    @property
    def project_dir(self) -> Path:
        return self.pa.project_dir

    @property
    def moves_issue_to_in_progress(self) -> bool:
        """Only a run that dispatches to the developer does, so only it records the state to restore.

        A role-less start routed to triage, research or review must not label the issue in progress.
        """
        return self.task is not None and not self.pr_number and self.effective_role == "developer"


async def _run_before_launch(before_launch: BeforeLaunch | None) -> dict | None:
    """Do what the caller must have done before the run exists; the refusal when it could not."""
    reason = await before_launch() if before_launch is not None else ""
    return {"error": reason, "code": BEFORE_LAUNCH_FAILED} if reason else None


async def _refuse_for_credentials(plan: _LaunchPlan, error: str) -> dict:
    role = plan.effective_role
    if role is None:
        role = canonical_role(plan.role, plan.cfg) if plan.role else ""
    return await _record_credential_failure(plan.pa, plan.issue, role, plan.pr_number, error, force=plan.force)


async def _resolve_github_credentials(plan: _LaunchPlan) -> dict | None:
    try:
        plan.gh_env = await _resolve_project_gh_env(plan.project_dir, required=True, config=plan.cfg)
    except LaunchCredentialError as exc:
        return await _refuse_for_credentials(plan, str(exc))
    plan.github_resolved = True
    return None


async def _check_tracker_credentials(plan: _LaunchPlan) -> dict | None:
    # Every sova run initializes the configured tracker adapter. Check Jira before any
    # roleless dispatch reads the issue, so a missing token cannot look like an unknown role.
    if error := jira_credential_error(plan.cfg):
        return await _refuse_for_credentials(plan, error)
    # GitHub-backed dispatch and PR-to-issue lookup must use a configured account if one is set.
    if plan.cfg.task_source.type == "github" or plan.pr_number is not None:
        return await _resolve_github_credentials(plan)
    return None


async def _inherit_resumed_suitability(plan: _LaunchPlan) -> None:
    """Take over the suitability decision of the run being resumed.

    A resume continues a run that already started: one the user launched anyway, or an autonomous one, is not
    refused again for the issue's suitability (the run page has no override of its own).
    """
    if not (plan.issue and plan.resume_run_id and plan.enforce_suitability) or plan.override_suitability:
        return
    prior_check = await _load_suitability_check(plan.resume_run_id, plan.project_dir)
    if prior_check in SUITABILITY_RESUMABLE:
        log.info("start_agent.resume_suitability_inherited", run_id=plan.resume_run_id, prior=prior_check)
        plan.enforce_suitability = prior_check != SUITABILITY_SKIPPED
        plan.override_suitability = prior_check == SUITABILITY_OVERRIDDEN


async def _take_known_role(plan: _LaunchPlan) -> dict | None:
    """Take the role the caller named, or the saved one of the run being resumed. Neither leaves it unset."""
    resume_run_id = plan.resume_run_id
    if plan.role is not None:
        plan.effective_role = canonical_role(plan.role, plan.cfg)
    elif resume_run_id is not None:
        try:
            plan.role = plan.effective_role = await _load_task_run_role(resume_run_id, plan.issue, plan.project_dir)
        except (OSError, RuntimeError, SQLAlchemyError):
            log.warning("task_run.role_load_failed", run_id=resume_run_id, exc_info=True)
            return {
                "error": f"Could not read the saved role for run #{resume_run_id}. Check database access and retry.",
                "code": "resume_role_unavailable",
            }
    return None


def _route_roleless_start(plan: _LaunchPlan) -> dict | None:
    """Pick the role of a start that has none from the state of its issue, which must have been read."""
    from sova.adapters.base import TaskState

    if plan.role is not None:
        return None
    if not plan.issue:
        return {"error": "Pick an explicit role for a run without an issue.", "code": "role_unresolved"}
    if plan.task is None:
        return {
            "error": (
                f"Cannot read issue #{plan.issue} to choose a role. Restore tracker access or pick an explicit role."
            ),
            "code": "suitability_role_unresolved" if plan.override_suitability else "role_unresolved",
        }
    if plan.override_suitability and not plan.resume_run_id and plan.task.state == TaskState.HUMAN_ONLY:
        plan.role = plan.cfg.roles.default
        plan.effective_role = canonical_role(plan.role, plan.cfg)
    else:
        plan.effective_role = dispatched_role(None, plan.task, plan.cfg)
    return None


async def _resolve_launch_role(plan: _LaunchPlan) -> dict | None:
    """Settle the role that will run and the PR it continues, reading the issue at most once."""
    issue = plan.issue
    if refusal := await _take_known_role(plan):
        return refusal
    if issue and plan.effective_role == "developer":
        try:
            plan.pr_number = await _developer_pr_number(
                issue, plan.pr_number, plan.project_dir, resuming=bool(plan.resume_run_id)
            )
        except AmbiguousPRError as exc:
            return _ambiguous_pr_refusal(issue, exc)

    if issue and (plan.role is None or (plan.effective_role == "developer" and not plan.pr_number)):
        plan.task = await fetch_launch_task(issue, plan.project_dir)
    if refusal := _route_roleless_start(plan):
        return refusal

    if issue and plan.role is None and not plan.pr_number and plan.effective_role not in (None, "triage"):
        try:
            plan.pr_number = await _recover_last_pr_number(issue, plan.project_dir)
        except AmbiguousPRError as exc:
            return _ambiguous_pr_refusal(issue, exc)
    return None


async def _check_launch_state(plan: _LaunchPlan) -> dict | None:
    """Refuse a role the issue's state does not allow, or that SOVA does not have."""
    if plan.task is not None and plan.effective_role == "developer" and not plan.autonomous:
        # With a PR the issue is not read here, and move_to_review_for_launch() refuses the epic later.
        if epic_refusal := human_only_epic_refusal(plan.issue, plan.task):
            return epic_refusal

    if plan.task is not None and not plan.pr_number and not plan.force:
        # Before any spawn: a developer refused by its own Gate 3 would still have moved the issue to in progress.
        # A role-less start is checked only when dispatch() would route it to the developer; triage, the
        # researcher and the reviewer are let through to run their own agent.
        state_error = await check_developer_state(
            plan.issue,
            plan.project_dir,
            role=plan.effective_role,
            override_suitability=plan.override_suitability,
            task=plan.task,
        )
        if state_error:
            return state_error
    if plan.effective_role is None:
        return {"error": f"No agent handles issue #{plan.issue} in its current state.", "code": "role_unresolved"}
    # A role read from a resumed run (a command run, or a role SOVA no longer has) or from ``roles.default``.
    return unknown_role_refusal(plan.effective_role)


async def _check_launch_ownership(plan: _LaunchPlan) -> dict | None:
    """Refuse a start whose role writes to GitHub without its credentials, or on another login's work."""
    if not (plan.github_resolved or plan.pr_number is not None or plan.effective_role in _GITHUB_PR_ROLES):
        return None
    if not plan.github_resolved and (refusal := await _resolve_github_credentials(plan)):
        return refusal

    # Jira-only roles have no GitHub owner to check. PR writers still check the PR author,
    # including a roleless start dispatched to the reviewer.
    ownership = await check_write_ownership(
        plan.issue,
        plan.project_dir,
        autonomous=plan.autonomous,
        pr_number=plan.pr_number,
        check_pr=plan.effective_role == "reviewer",
        task=plan.task,
    )
    return ownership.refusal


def _check_launch_host(plan: _LaunchPlan) -> dict | None:
    """Refuse a start this machine has no memory or network for."""
    if plan.force:
        return None
    mem_block, mem_warn = check_memory_pressure(plan.project_dir)
    if mem_block:
        return mem_block
    if mem_warn:
        log.warning("start_agent.memory_pressure_warning", message=mem_warn)

    net_block, _ = check_network_connectivity(plan.project_dir)
    if net_block:
        log.warning("start_agent.network_unreachable", issue=plan.issue, role=plan.role)
    return net_block


async def _resolve_launch_plan(plan: _LaunchPlan) -> dict | None:
    """Settle the issue, PR and role, checking credentials, issue state, ownership and this machine's resources.

    ``start_agent()`` has already refused what its arguments, the config and the restart hold rule out.
    """
    from sova.runs.gh_reads import _capture_pr_head_sha

    if refusal := await _check_tracker_credentials(plan):
        return refusal
    if not plan.issue and plan.pr_number:
        plan.issue = await _resolve_issue_from_pr(plan.pr_number, plan.project_dir)
    await _inherit_resumed_suitability(plan)
    if refusal := await _resolve_launch_role(plan):
        return refusal
    if refusal := await _check_launch_state(plan):
        return refusal
    if refusal := await _check_launch_ownership(plan):
        return refusal
    if refusal := _check_launch_host(plan):
        return refusal
    if plan.pr_number:
        plan.pre_run_sha = await _capture_pr_head_sha(plan.pr_number, plan.project_dir)
    return None


async def _suitability_refusal(plan: _LaunchPlan) -> dict | None:
    """Why the issue is not suitable for an agent, or None when it is or the start does not ask."""
    if not plan.issue or not plan.enforce_suitability or plan.override_suitability:
        return None
    return await check_issue_suitability(plan.issue, plan.role, plan.project_dir, task=plan.task)


async def _claim_worktree(plan: _LaunchPlan) -> dict | None:
    """Settle the directory the run works in, refusing a PR run that would edit the primary checkout."""
    issue, pr_number, project_dir = plan.issue, plan.pr_number, plan.project_dir
    branch_name = await _resolve_branch_name(pr_number, project_dir)
    isolation_reasons: list[str] = []
    plan.cwd = await _resolve_issue_worktree(
        issue, project_dir, branch_name=branch_name, pr_number=pr_number, reasons=isolation_reasons
    )
    if pr_number and plan.cwd.resolve() == project_dir.resolve():
        log.error("agent.worktree_isolation_failed", pr=pr_number, issue=issue)
        return {"error": _isolation_error("run", pr_number, branch_name, isolation_reasons)}
    return None


async def _check_launch_budget(plan: _LaunchPlan) -> dict | None:
    """Refuse an issue over its budget, unless the start overrides it; the overrun is kept for the run's record."""
    if not plan.issue:
        log.info(
            "agent.issueless_budget_skip",
            role=plan.role,
            detail="Per-issue budget N/A; per-run budget still applies",
        )
        return None
    plan.budget_exceeded = await check_issue_budget(plan.issue, plan.project_dir)
    return None if plan.budget_override else plan.budget_exceeded


async def _claim_slot_and_worktree(plan: _LaunchPlan) -> dict | None:
    """Check slot, conflict, suitability, worktree isolation and budget, then move the issue to in review.

    Call it under ``pa._lock``.
    """
    pa, issue, pr_number, project_dir = plan.pa, plan.issue, plan.pr_number, plan.project_dir
    if len(pa.agents) >= pa.max_concurrent:
        return {
            "error": f"Maximum concurrent agents reached ({pa.max_concurrent})",
            "code": NO_FREE_SLOT,
            "running": len(pa.agents),
        }

    if issue and (conflict := await _check_issue_conflict(issue, pa, force=plan.force)):
        return conflict
    suitability_error = await _suitability_refusal(plan)
    # On a person's start with a PR, moving the issue to in review below may answer a label's refusal.
    move_may_answer = not plan.autonomous and pr_number and blocked_by_label(suitability_error)
    if suitability_error and not move_may_answer:
        return suitability_error

    if refusal := await _claim_worktree(plan):
        return refusal
    if refusal := await _check_launch_budget(plan):
        return refusal

    # Last of the launch checks, so a start any other one refuses leaves the issue's labels alone.
    plan.review_move = await move_to_review_for_launch(
        issue, plan.effective_role, project_dir, pr_number=pr_number, autonomous=plan.autonomous
    )
    if plan.review_move.refusal:
        return plan.review_move.refusal
    if suitability_error and not plan.review_move.notice:
        return suitability_error
    if refusal := await _run_before_launch(plan.before_launch):
        return refusal
    if issue:
        _evict_completed_for_issue(pa, issue)
    return None


async def _record_launch(plan: _LaunchPlan) -> dict | None:
    """Create the run's record and clear the handoff it starts from."""
    suitability_check = None
    if plan.override_suitability:
        suitability_check = SUITABILITY_OVERRIDDEN
    elif plan.issue and not plan.enforce_suitability:
        suitability_check = SUITABILITY_SKIPPED
    assessment: dict = {SUITABILITY_CHECK_KEY: suitability_check} if suitability_check else {}
    if plan.moves_issue_to_in_progress:
        # Recorded with the run, before the spawn, so a run that fails fast always finds it at rollback.
        assessment[PRIOR_STATE_KEY] = plan.task.state.value
    run_id = await _create_task_run(
        plan.issue or None,
        plan.effective_role,
        plan.project_dir,
        pr_number=plan.pr_number,
        assessment=assessment or None,
    )
    if run_id is None:
        return _failed_start("Failed to create task run record", RUN_RECORD_FAILED, plan.review_move.notice)
    plan.run_id = run_id

    if plan.budget_exceeded:
        await _record_budget_override(plan.issue, run_id, plan.budget_exceeded, plan.project_dir)

    handoff_key = plan.issue or plan.effective_role
    # The planner's handoff is the plan the Work page shows: it stays until a new plan replaces it, so a run that
    # fails or is stopped leaves the previous one.
    if not plan.skip_handoff_clear and handoff_key != "planner":
        try:
            from sova.runs import handoff_store

            handoff_store.clear_handoff(plan.project_dir, issue=handoff_key)
        except Exception:  # noqa: BLE001 (non-fatal: handoff cleanup must not block agent spawn)
            log.debug("agent.clear_handoff_failed", issue=handoff_key, exc_info=True)
    return None


def _run_command(plan: _LaunchPlan) -> list[str]:
    """The ``sova run`` command line of the launch."""
    cmd_parts = ["sova", "run"]
    if plan.issue:
        cmd_parts.append(shlex.quote(plan.issue))
    cmd_parts.extend(["--run-id", str(plan.run_id)])
    if plan.resume_run_id:
        cmd_parts.extend(["--resume", str(plan.resume_run_id)])
    cmd_parts.extend(["--role", shlex.quote(plan.effective_role), "--canonical-role"])
    if plan.force:
        cmd_parts.append("--force")
    if plan.budget_override:
        cmd_parts.append("--budget-override")
    if plan.override_suitability:
        # The CLI's own suitability check is skipped for a --run-id spawn; the flag lets the developer
        # role's state gate accept a human-only issue the user chose to launch anyway.
        cmd_parts.append("--override-suitability")
    if plan.pr_number:
        cmd_parts.extend(["--pr", str(plan.pr_number)])
    if plan.planner_goal:
        # One argument of an exec with no shell, so it is not quoted; joined with "=", a goal that starts with a
        # dash is not read as an option.
        cmd_parts.append(f"--goal={plan.planner_goal}")
    return cmd_parts


def _launch_extra_env(plan: _LaunchPlan, gh_env: dict[str, str] | None) -> dict[str, str]:
    """The run's own model overrides and Codex key.

    Built fresh per call: this run's override must never be visible to a concurrently started run's environment.
    """
    role, model = plan.effective_role, plan.model
    extra_env: dict[str, str] = {}
    if role == "reviewer" and _resolve_repo_context_agent_enabled(plan.project_dir):
        extra_env.update(_codex_extra_env(gh_env) or {})
    if _is_runtime_model_pin(role, model):
        extra_env[RUN_RUNTIME_MODEL_OVERRIDE_ENV] = model
        log.info("agent.runtime_model_override", run_id=plan.run_id, role=role, model=model)
    if plan.llm_model_override:
        extra_env[RUN_MODEL_OVERRIDE_ENV] = plan.llm_model_override
        log.info("agent.llm_model_override", run_id=plan.run_id, role=role, model=plan.llm_model_override)
    return extra_env


async def _spawn_and_register(plan: _LaunchPlan) -> dict | None:
    """Spawn the run's process and put its agent in the pool. Call it under ``pa._lock``."""
    from sova.runs.context import merge_mcp_env

    run_id, role, project_dir = plan.run_id, plan.effective_role, plan.project_dir
    cmd_parts = _run_command(plan)
    # The address-review pipeline reads the variable: a person's start admits untrusted findings to assessment.
    gh_env = _operator_env(merge_mcp_env(plan.gh_env, run_id, project_dir), grant=not plan.autonomous)
    output_dir = project_dir / ".claude" / "agent-output"

    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        if plan.model and not _is_runtime_model_pin(role, plan.model):
            log.warning("agent.model_override_ignored", role=role, model=plan.model)
            plan.model_warning = f"model override {plan.model!r} ignored: {role} runs resolve their model from config"
        log.info("agent.spawn_direct", run_id=run_id, role=role, cwd=str(plan.cwd), cmd=cmd_parts[:4])
        process = await spawn_direct(
            cmd_parts,
            plan.cwd,
            env=gh_env,
            output_dir=output_dir,
            run_label=str(run_id),
            extra_env=_launch_extra_env(plan, gh_env) or None,
        )
    except Exception as exc:  # noqa: BLE001 (any spawn failure must finalize the run rather than leave it orphaned)
        log.error("agent.spawn_failed", run_id=run_id, error=str(exc), exc_info=True)
        await _finalize_orphaned_run(run_id, project_dir)
        return _failed_start(f"Failed to spawn agent process: {exc}", SPAWN_FAILED, plan.review_move.notice)

    # The child is running: a cancellation here must not leave its pid unrecorded, or an approval's rollback finds
    # no live run and puts the Approve button back beside a running agent (#1663). The write finishes first.
    await _finish_despite_cancellation(_update_task_run_pid(run_id, process.pid, project_dir))
    await _update_task_run_output_path(run_id, str(output_dir / f"{run_id}.stdout"), project_dir)

    # Link to lifecycle (only for issue-based runs)
    if plan.issue:
        await _link_run_to_lifecycle(run_id, plan.issue, role, project_dir, pr_number=plan.pr_number)

    plan.agent = AgentState(
        run_id=run_id,
        issue=plan.issue,
        role=role,
        process=process,
        output_writer=make_output_writer(project_dir, run_id, role),
        pr_number=plan.pr_number,
        pre_run_sha=plan.pre_run_sha,
        prompt=" ".join(cmd_parts),
        project_dir=project_dir,
        worktree_path=plan.cwd,
    )
    plan.pa.agents[run_id] = plan.agent
    return None


def _watch_started_agent(plan: _LaunchPlan) -> None:
    """Start the background tasks that follow a registered agent to its end."""
    from sova.runs.output import _read_output, _read_stderr

    agent = plan.agent
    agent.reader_task = asyncio.create_task(_read_output(agent))
    agent.stderr_task = asyncio.create_task(_read_stderr(agent))
    _start_resource_monitoring(agent, plan.project_dir, agent.process.pid)
    wait_task = asyncio.create_task(_wait_and_finalize(plan.pa, agent))
    _background_tasks.add(wait_task)
    wait_task.add_done_callback(_background_tasks.discard)
    hold_spawn_claim(plan.project_dir, agent.run_id, wait_task)
    if plan.moves_issue_to_in_progress:
        transition_task = asyncio.create_task(_transition_to_in_progress(plan.issue, plan.project_dir))
        _background_tasks.add(transition_task)
        transition_task.add_done_callback(_background_tasks.discard)


def _role_request_refusal(role: str | None, planner_goal: str, cfg: ProjectConfig) -> dict | None:
    """The refusal for a role SOVA does not have, or for a goal given to a role other than the planner, else None."""
    if role is not None and (refusal := unknown_role_refusal(canonical_role(role, cfg))):
        return refusal
    if planner_goal and canonical_role(role, cfg) != "planner":
        return {"error": "A goal can only be given to the planner role", "code": GOAL_NEEDS_PLANNER}
    return None


async def start_agent(
    issue: str,
    *,
    role: str | None = None,
    force: bool = False,
    budget_override: bool = False,
    enforce_suitability: bool = False,
    override_suitability: bool = False,
    slug: str | None = None,
    resume_run_id: int | None = None,
    pr_number: int | None = None,
    model: str | None = None,
    llm_model_override: str | None = None,
    planner_goal: str = "",
    autonomous: bool = True,
    before_launch: BeforeLaunch | None = None,
    _skip_handoff_clear: bool = False,
) -> dict:
    """Start an agent process for the given issue.

    *autonomous* (the default, so a caller that does not choose fails closed) is a start no person asked for (the
    supervisor, the auto-handoff chain, an automatic resume): it is refused on a PR or issue another login owns
    (``check_write_ownership()``). A start a person asked for (a dashboard route, a confirmed
    conversation action, an operator tool) passes ``autonomous=False`` and goes ahead as this install's
    ``github_user``, whoever owns the item. Every ``sova/`` caller passes the flag explicitly
    (``tests/test_ownership.py`` lists them).

    *llm_model_override* is a per-run "Internal LLM model" choice. It is
    passed only into this run's spawned child environment and is never
    written to config or the DB. Callers validate the model ID against
    discovery first (see the ``/agents/start`` router); the role check is
    repeated here so no caller can launch a run whose override is ignored.

    *planner_goal* is what the operator wants a planner run to favor; with any other role the start is refused.

    *enforce_suitability* is set by callers where a user picked the issue: an epic or human-only issue then
    returns a ``suitability_blocked`` error unless *override_suitability* is set, or a person's start on the issue's
    PR moved it to in review (``move_to_review_for_launch()``). The override is separate from *force*, which never
    implies it. Autonomous and continuation callers leave it off. An override with no
    *role* on a human-only issue launches as the configured default role, since the dispatcher has no role for
    that state and the run would otherwise fail after being reported as started.

    *before_launch* is ``start_command()``'s argument of the same name.
    """
    if llm_model_override:
        role_error = llm_model_override_role_error(role)
        if role_error:
            return {"error": role_error, "code": "llm_model_override_unsupported"}

    issue = issue.lstrip("#").strip() if issue else ""
    role = role or None
    pa = get_project_agents(slug)
    project_dir = pa.project_dir
    try:
        cfg = await asyncio.to_thread(load_config, project_dir)
    except (OSError, RuntimeError, ValueError):
        log.warning("start_agent.config_unavailable", project_dir=str(project_dir), exc_info=True)
        return {"error": "SOVA could not load the project's settings. Check the server log and retry."}

    if held := restart_hold_refusal(autonomous=autonomous):
        notify_restart_required_once(cfg, project_dir)
        return held

    if role_refusal := _role_request_refusal(role, planner_goal, cfg):
        return role_refusal

    plan = _LaunchPlan(
        pa=pa,
        cfg=cfg,
        issue=issue,
        role=role,
        pr_number=pr_number,
        resume_run_id=resume_run_id,
        force=force,
        budget_override=budget_override,
        enforce_suitability=enforce_suitability,
        override_suitability=override_suitability,
        autonomous=autonomous,
        model=model,
        llm_model_override=llm_model_override,
        planner_goal=planner_goal,
        skip_handoff_clear=_skip_handoff_clear,
        before_launch=before_launch,
    )
    if refusal := await _resolve_launch_plan(plan):
        return refusal
    async with pa._lock:
        for stage in (_claim_slot_and_worktree, _record_launch, _spawn_and_register):
            if refusal := await stage(plan):
                return refusal
    _watch_started_agent(plan)

    issue, role, run_id, pid = plan.issue, plan.effective_role, plan.run_id, plan.agent.process.pid
    log.info(
        "agent.started",
        action=started_run_label(role, plan.pr_number),
        issue=issue,
        pr=plan.pr_number,
        pid=pid,
        run_id=run_id,
        cwd=str(plan.cwd),
        project_dir=str(project_dir),
    )
    label = f"#{issue}" if issue else "Agent"
    hooks.emit_feed(
        f"{label} {role.capitalize()} started",
        category="agent",
        metadata={"run_id": run_id, "issue": issue, "role": role},
    )

    result = {"status": "started", "pid": pid, "run_id": run_id, "role": role}
    if plan.model_warning:
        result["warnings"] = [plan.model_warning]
    return _with_notice(result, plan.review_move.notice)


async def stop_agent(
    slug: str | None = None,
    *,
    run_id: int | None = None,
    cause: str = MANUAL_STOP_CAUSE,
    requester: str = "dashboard",
) -> dict:
    """Stop a running agent process.

    ``cause``/``requester`` are recorded on the process wrapper's
    ``TerminationRecord`` (see ``sova.ipc.control``) before the signal is
    sent, so ``_finalize_task_run()`` can later tell a deliberate stop
    (status "stopped") apart from an external kill. Defaults describe a
    human-initiated dashboard stop; callers like the watchdog pass their own
    cause (e.g. the anomaly signal name) and requester ("watchdog").
    """
    pa = get_project_agents(slug)

    async with pa._lock:
        if run_id is not None:
            agent = pa.agents.get(run_id)
        elif pa.agents:
            agent = next(iter(pa.agents.values()))
        else:
            return {"status": "idle", "message": "No agent running"}

        if agent is None:
            return {"status": "not_found", "message": f"No agent with run_id {run_id}"}

        pid = agent.process.pid
        await agent.process.stop(cause=cause, requester=requester)

        pending: list[asyncio.Task[None]] = []
        if agent.reader_task and not agent.reader_task.done():
            agent.reader_task.cancel()
            pending.append(agent.reader_task)
        if agent.stderr_task and not agent.stderr_task.done():
            agent.stderr_task.cancel()
            pending.append(agent.stderr_task)
        if agent.resource_flush_task and not agent.resource_flush_task.done():
            agent.resource_flush_task.cancel()
            pending.append(agent.resource_flush_task)
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    log.info("agent.stopped", pid=pid, run_id=agent.run_id, cause=cause, requester=requester)
    return {"status": "stopped", "pid": pid, "run_id": agent.run_id}


def _command_request_rejection(command: object, args: dict | None, project_dir: Path) -> dict | None:
    """The refusal for a command name outside the catalog or a disallowed argument, else None.

    Checked inside start_command() so every caller gets it: the HTTP route, the handoff action
    route, auto-handoff and the supervisor. An unknown name is both a path (it names a command file)
    and a prompt (``_resolve_command_prompt()`` falls back to a bare ``/{command}``), and each
    argument is written into that prompt as ``key=value``.
    """
    # A handoff file missing its command can hand over None or a non-string.
    shown = command[:100] if isinstance(command, str) else repr(command)[:100]
    if not isinstance(command, str) or command not in known_command_names(project_dir):
        code, error = UNKNOWN_COMMAND, f"Unknown command: {shown}"
    else:
        arg_error = command_args_error(args)
        if arg_error is None:
            return None
        code, error = INVALID_COMMAND_ARGS, arg_error
    log.warning("start_command.rejected", command=shown, code=code, error=error)
    return {"error": error, "code": code}


def command_request_rejection(command: object, args: dict | None, slug: str | None = None) -> dict | None:
    """The refusal start_command() would return for *command* and *args*, else None.

    Lets a route reject bad input before it records an action, so an input error is a 400 rather
    than a failed entry in the action history. start_command() still runs the same check itself.
    """
    return _command_request_rejection(command, args, get_project_agents(slug).project_dir)


def _operator_env(env: dict[str, str] | None, *, grant: bool) -> dict[str, str] | None:
    """*env* with ``SOVA_OPERATOR_START=1`` when *grant*, else with any such variable removed.

    Removing it matters: a server started with the variable in its own environment must never pass it to an
    automatic run. ``None`` (inherit) stays ``None`` when there is nothing to add or remove.
    """
    if env is None and not grant and OPERATOR_START_ENV not in os.environ:
        return None
    child = dict(env) if env is not None else dict(os.environ)
    if grant:
        child[OPERATOR_START_ENV] = "1"
    else:
        child.pop(OPERATOR_START_ENV, None)
    return child


def _command_spawn_env(command: str, env: dict[str, str] | None, *, autonomous: bool) -> dict[str, str] | None:
    """*env* for *command*'s child, with the operator variable for an ``address-pr`` a person started.

    The command by itself stops on a PR its login did not author. The variable goes with every person's start,
    not only one ``check_write_ownership()`` found on another login's PR: that lookup reads the issue's assignees
    for an issue-only start, names no owner while ``supervisor.respect_ownership`` is off, and fails open on a
    timeout, while the command reads the PR author itself. On the login's own PR it changes nothing.
    """
    return _operator_env(env, grant=command == "address-pr" and not autonomous)


_COPY_STATE = {
    StaleReason.OUTDATED: "is older",
    StaleReason.UNVERIFIED: "has no sync record",
    StaleReason.UNCHECKED: "could not be checked",
}


def _current_recipe_notice(command: str, stale: StaleCopy, where: str) -> str:
    """The one line saying a run used SOVA's current recipe instead of the copy *where* names.

    *where* is ``"primary"`` for the primary checkout's copy, else where the replaced copy lives (``"on branch
    feat/x"``, or ``"in worktree 42"`` when the branch is unknown). An edited copy says so, since the project's change
    did not run either.
    """
    edited = "edited " if stale.customized else ""
    subject = f"this project's {edited}copy" if where == "primary" else f"the {edited}copy {where}"
    unused = " and was not used" if stale.customized else ""
    return f"Ran SOVA's current /{command}; {subject} {_COPY_STATE[stale.reason]}{unused}."


async def start_command(
    command: str,
    args: dict | None = None,
    slug: str | None = None,
    *,
    autonomous: bool = True,
    before_launch: BeforeLaunch | None = None,
    _skip_handoff_clear: bool = False,
) -> dict:
    """Start a Claude Code command (e.g. /address-pr, /integrate-pr).

    *autonomous* is ``start_agent()``'s flag of the same name, also failing closed by default. An ``address-pr``
    a person started is told so (``OPERATOR_START_ENV`` in its environment), since the command by itself stops on a
    PR its login did not author.

    *command* is a catalog name without the slash (``integrate-pr``) and *args* holds only
    ``COMMAND_ARG_KEYS``; anything else is refused with ``UNKNOWN_COMMAND`` or
    ``INVALID_COMMAND_ARGS`` before any gate, lookup or spawn.

    *_skip_handoff_clear* leaves the issue's handoff in place for a caller that clears it itself once the start
    succeeded, like ``start_agent()``'s flag of the same name.

    *before_launch* is a write the run depends on (the operator's answer it is to act on). It runs once every check has
    passed and before the run exists, under the project lock, so a refused start writes nothing; the reason it returns
    refuses the start (``BEFORE_LAUNCH_FAILED``).
    """
    from sova.runs.gh_reads import _capture_pr_head_sha, _capture_worktree_head_sha
    from sova.runs.output import _buffer_line, _read_output, _read_stderr

    pa = get_project_agents(slug)
    rejection = _command_request_rejection(command, args, pa.project_dir)
    if rejection is not None:
        return rejection
    if held := restart_hold_refusal(autonomous=autonomous):
        try:
            hold_cfg = await asyncio.to_thread(load_config, pa.project_dir)
        except (OSError, RuntimeError, ValueError):
            # The hold stands either way; only its notification needs the settings.
            log.warning("start_command.config_unavailable", project_dir=str(pa.project_dir), exc_info=True)
        else:
            notify_restart_required_once(hold_cfg, pa.project_dir)
        return held
    safe_args = args or {}
    pr_number, issue = await _resolve_command_context(safe_args, command, pa.project_dir)

    # The slash command asks the coding agent to fetch, rewrite and push Git
    # history. Codex's workspace sandbox protects the shared .git directory,
    # so use the host-owned address-review pipeline for this project. A
    # multi-project dashboard has one shared runtime, which may belong to a
    # different project, so routing must read this project's configuration.
    # That pipeline has no PR-author identity check of its own (unlike the slash command's step 1c), so a person's
    # start on another login's PR needs no operator token there: start_agent()'s own ownership gate decides.
    if command == "address-pr":
        if load_config(pa.project_dir).agent.runtime == "codex":
            if pr_number is None:
                return {"error": "Address PR requires a PR number"}
            return await start_agent(
                issue,
                role="developer",
                pr_number=pr_number,
                slug=slug,
                autonomous=autonomous,
                before_launch=before_launch,
                _skip_handoff_clear=_skip_handoff_clear,
            )

    # Also with no issue or PR: a project-level command still writes through gh as the acting login.
    ownership = await check_write_ownership(issue, pa.project_dir, autonomous=autonomous, pr_number=pr_number)
    if ownership.refusal:
        return ownership.refusal

    mem_block, mem_warn = check_memory_pressure(pa.project_dir)
    if mem_block:
        return mem_block
    if mem_warn:
        log.warning("start_command.memory_pressure_warning", message=mem_warn)

    net_block, _ = check_network_connectivity(pa.project_dir)
    if net_block:
        log.warning("start_command.network_unreachable", command=command)
        return net_block

    # Renders the canonical templates and reads the install, so keep it off the event loop. A stale copy no
    # longer blocks the run: the prompt carries SOVA's current recipe instead (#1516).
    stale = await asyncio.to_thread(check_stale_command, pa.project_dir, command)

    pre_run_sha = None
    if pr_number:
        pre_run_sha = await _capture_pr_head_sha(pr_number, pa.project_dir)

    async with pa._lock:
        if len(pa.agents) >= pa.max_concurrent:
            return {
                "error": f"Maximum concurrent agents reached ({pa.max_concurrent})",
                "code": NO_FREE_SLOT,
                "running": len(pa.agents),
            }

        if issue:
            conflict = await _check_issue_conflict(issue, pa)
            if conflict:
                return conflict

            _evict_completed_for_issue(pa, issue)

        project_dir = pa.project_dir

        branch_name = await _resolve_branch_name(pr_number, project_dir)
        isolation_reasons: list[str] = []
        cwd = await _resolve_issue_worktree(
            issue, project_dir, branch_name=branch_name, pr_number=pr_number, reasons=isolation_reasons
        )

        if pr_number and cwd.resolve() == project_dir.resolve():
            log.error("command.worktree_isolation_failed", pr=pr_number, command=command)
            return {"error": _isolation_error("command", pr_number, branch_name, isolation_reasons)}

        # The slash command resolves from the worktree, whose branch may track an
        # older copy than the primary checkout just verified.
        stale_where = "primary"
        if stale is None and cwd.resolve() != project_dir.resolve():
            stale = await asyncio.to_thread(check_stale_command, project_dir, command, cwd)
            stale_where = f"on branch {branch_name}" if branch_name else f"in worktree {cwd.name}"

        try:
            # Renders recipes and diffs the run directory's copies, so keep it off the event loop.
            command_prompt = await asyncio.to_thread(
                _resolve_command_prompt,
                command,
                safe_args,
                project_dir,
                run_dir=cwd,
                use_current_recipe=stale is not None,
            )
        except RecipeUnavailable as exc:
            # Never the stale copy instead: running an outdated safety-critical recipe is what #1251 forbids.
            log.error("start_command.recipe_unavailable", command=command, cause=str(exc))
            unused = " The older copy in this project was not run." if stale is not None else ""
            return {"code": "stale_command", "error": f"Could not load the current /{command} recipe. {exc}{unused}"}
        prompt = command_prompt.text
        if command == "address-pr":
            cfg = await asyncio.to_thread(load_config, project_dir)
            prompt = await asyncio.to_thread(with_guidance_line, prompt, project_dir, cwd, cfg)
        notice = ""
        if stale is not None:
            notice = _current_recipe_notice(command, stale, stale_where)
            log.warning("start_command.stale_copy_replaced", command=command, reason=stale.reason, where=stale_where)

        # Last of the launch checks, so a start any other one refuses leaves the issue's labels alone.
        review_move = await move_to_review_for_launch(
            issue, f"command:{command}", project_dir, pr_number=pr_number, autonomous=autonomous
        )
        if review_move.refusal:
            return review_move.refusal
        if refusal := await _run_before_launch(before_launch):
            return refusal

        pre_run_head_sha = None
        if pre_run_sha is None:
            pre_run_head_sha = await _capture_worktree_head_sha(cwd)

        if not _skip_handoff_clear:
            try:
                from sova.runs import handoff_store

                handoff_store.clear_handoff(project_dir, issue=issue)
            except Exception:  # noqa: BLE001 (handoff cleanup is non-fatal and must not block command spawn)
                log.debug("command.clear_handoff_failed", issue=issue, exc_info=True)

        model = _resolve_config_model(project_dir)
        fallback_model = _resolve_config_fallback_model(project_dir)

        gh_env = await _resolve_project_gh_env(project_dir)

        role = f"command:{command}"
        pre_run_id = await _create_task_run(issue, role, project_dir, pr_number=pr_number)
        if pre_run_id is None:
            return _failed_start("Failed to create task run record", RUN_RECORD_FAILED, review_move.notice)

        from sova.runs.context import merge_mcp_env

        gh_env = _command_spawn_env(command, merge_mcp_env(gh_env, pre_run_id, project_dir), autonomous=autonomous)
        output_dir = project_dir / ".claude" / "agent-output"

        stream_parser = None
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
            runtime = await _project_runtime_async(project_dir)
            process = await runtime.spawn(
                prompt,
                cwd,
                env=with_check_worker_cap(gh_env, project_dir),
                model=model,
                fallback_model=fallback_model,
                output_dir=output_dir,
                run_label=str(pre_run_id),
                network_access=True,
                config=await _spawn_config(project_dir),
            )
        except Exception as exc:  # noqa: BLE001 (any spawn failure must finalize the run rather than leave it orphaned)
            log.error("command.spawn_failed", command=command, issue=issue, error=str(exc), exc_info=True)
            await _finalize_orphaned_run(pre_run_id, project_dir)
            return _failed_start(f"Failed to spawn runtime: {exc}", SPAWN_FAILED, review_move.notice)

        stream_reader_drain_timeout = None
        try:
            stream_parser = runtime.create_stream_parser()
        except Exception:  # noqa: BLE001 (parser creation failure must not orphan the already-running process)
            log.warning("command.create_stream_parser_failed", command=command, run_id=pre_run_id, exc_info=True)
            stream_parser = None
        if stream_parser is not None:
            try:
                stream_reader_drain_timeout = runtime.stream_reader_drain_timeout()
            except Exception:  # noqa: BLE001 (timeout lookup failure must not discard an already-built parser)
                log.warning(
                    "command.stream_reader_drain_timeout_failed", command=command, run_id=pre_run_id, exc_info=True
                )
                stream_reader_drain_timeout = None

        run_id = pre_run_id
        await _update_task_run_pid(run_id, process.pid, project_dir)
        await _update_task_run_output_path(run_id, str(output_dir / f"{run_id}.stdout"), project_dir)

        await _link_run_to_lifecycle(run_id, issue, role, project_dir)

        # A command run (claude -p /<command>) is never an engine process, whatever its role.
        writer = OutputWriter(project_dir, run_id)

        agent = AgentState(
            run_id=run_id,
            issue=issue,
            role=role,
            process=process,
            output_writer=writer,
            pr_number=pr_number,
            pre_run_sha=pre_run_sha,
            pre_run_head_sha=pre_run_head_sha,
            prompt=prompt,
            project_dir=project_dir,
            worktree_path=cwd,
            stream_parser=stream_parser,
            stream_reader_drain_timeout=stream_reader_drain_timeout,
            runtime_name=runtime.name,
        )
        pa.agents[run_id] = agent

    notice = " ".join(part for part in (notice, review_move.notice) if part)
    if notice:
        await _buffer_line(agent, f"[SOVA] {notice}")
    if command_prompt.attached:
        await _buffer_line(
            agent, "[SOVA] Also attached SOVA's current " + ", ".join(f"/{n}" for n in command_prompt.attached) + "."
        )
    agent.reader_task = asyncio.create_task(_read_output(agent))
    agent.stderr_task = asyncio.create_task(_read_stderr(agent))
    _start_resource_monitoring(agent, project_dir, process.pid)
    wait_task = asyncio.create_task(_wait_and_finalize(pa, agent))
    _background_tasks.add(wait_task)
    wait_task.add_done_callback(_background_tasks.discard)
    hold_spawn_claim(project_dir, run_id, wait_task)
    # A command agent runs `claude -p /<command>` directly, not `sova run`, so nothing inside it leases a
    # pipeline: lease on its behalf, so it and the checks it runs count when other agents split the cores.
    # The lease ends with the reaper task; a crash before that is pruned by the next count (dead pid).
    child_lease = acquire_lease_for(process.pid)
    wait_task.add_done_callback(lambda _task: release_lease(child_lease))

    log.info(
        "command.started",
        command=command,
        action=started_run_label(role, pr_number),
        issue=issue,
        pr=pr_number,
        pid=process.pid,
        run_id=run_id,
        cwd=str(cwd),
    )
    return _with_notice({"status": "started", "pid": process.pid, "run_id": run_id}, notice)
