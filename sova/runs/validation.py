"""Agent validation: conflict checks, budget limits, PR merge status, state transitions.

Separated from agent_lifecycle to isolate validation and guard logic.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from sqlalchemy.exc import SQLAlchemyError

from sova.adapters.base import Task
from sova.config.loader import load_config
from sova.core.state import TASK_RUN_TERMINAL, TaskStatus
from sova.db.session import get_session
from sova.runs.pool import ProjectAgents
from sova.supervisor.suitability import Suitability, SuitabilityMode, assess_suitability
from sova.utils.formatting import decimal_to_json
from sova.utils.logging import get_logger
from sova.utils.memory import MemoryLevel, memory_verdict, read_memory

if TYPE_CHECKING:
    from sova.commands.staleness import StaleCopy
    from sova.config.models import ProjectConfig
    from sova.supervisor.dependency_graph import DependencyGraph

log = get_logger(component="dashboard.control.validation")

# Codes of a start refused by current state: an agent already active on the issue, or memory pressure.
ISSUE_CONFLICT = "issue_conflict"
MEMORY_PRESSURE = "memory_pressure"


async def _check_issue_conflict(issue: str, pa: ProjectAgents, *, force: bool = False) -> dict | None:
    """Check if an agent is already running for this issue (in-memory + DB).

    Returns an error dict if a conflict exists, None if clear.
    When *force* is True, stale (dead-PID) DB runs are marked interrupted
    and live conflicts are skipped so the caller can proceed.
    Must be called inside ``pa._lock``.
    """
    for existing in pa.agents.values():
        if existing.issue == issue:
            if force:
                log.info("issue_conflict.force_skipped", issue=issue, run_id=existing.run_id)
                continue
            return {
                "error": f"Issue #{issue} already has an active agent (run {existing.run_id})",
                "code": ISSUE_CONFLICT,
                "existing_run_id": existing.run_id,
            }

    try:
        from sqlalchemy import select

        from sova.db.models import TaskRun
        from sova.runs.recovery import _is_process_alive

        in_memory_ids = set(pa.agents.keys())
        async with await get_session(project_dir=pa.project_dir) as session:
            async with session.begin():
                stmt = select(TaskRun).where(
                    TaskRun.issue_number == issue,
                    TaskRun.status.notin_(TASK_RUN_TERMINAL),
                    TaskRun.pid.isnot(None),
                )
                result = await session.execute(stmt)
                runs = result.scalars().all()

                for run in runs:
                    if run.id in in_memory_ids:
                        continue
                    if _is_process_alive(run.pid):
                        if force:
                            log.info("issue_conflict.force_skipped_external", issue=issue, run_id=run.id, pid=run.pid)
                            continue
                        msg = f"Issue #{issue} already has an active agent (external run {run.id}, PID {run.pid})"
                        return {"error": msg, "code": ISSUE_CONFLICT, "existing_run_id": run.id}
                    run.status = TaskStatus.INTERRUPTED
                    run.error_message = "Stale run: process no longer alive"
                    run.ended_at = datetime.now(timezone.utc)
                    log.warning("issue_conflict.auto_recovered", run_id=run.id, issue=issue, pid=run.pid)
    except (OSError, RuntimeError, SQLAlchemyError):
        log.warning("issue_conflict_check.db_failed", issue=issue, exc_info=True)

    return None


async def active_run_refusal(issue: str, pr_number: int, pa: ProjectAgents) -> str:
    """Why a PR's review threads must be left alone now: a run is active on its issue or on the PR, "" for none.

    An issue's runs are checked as a start checks them (:func:`_check_issue_conflict`); a PR's own are looked up too,
    since one with no issue has nothing else to be found by. Must be called inside ``pa._lock``. A database that cannot
    be read refuses: an address run may be rewriting the same summary.
    """
    if issue and (conflict := await _check_issue_conflict(issue, pa)):
        return str(conflict["error"])
    from sqlalchemy import select

    from sova.db.models import TaskRun
    from sova.utils.process import is_process_alive

    for agent in pa.agents.values():
        if agent.pr_number == pr_number:
            return f"PR #{pr_number} already has an active agent (run {agent.run_id})"
    try:
        async with await get_session(project_dir=pa.project_dir) as session:
            stmt = select(TaskRun.id, TaskRun.pid).where(
                TaskRun.pr_number == pr_number, TaskRun.status.notin_(TASK_RUN_TERMINAL), TaskRun.pid.isnot(None)
            )
            runs = (await session.execute(stmt)).all()
    except (OSError, RuntimeError, SQLAlchemyError):
        log.warning("active_run_check.db_failed", pr=pr_number, exc_info=True)
        return f"Whether an agent is active on PR #{pr_number} could not be checked"
    run_id = next((run_id for run_id, pid in runs if is_process_alive(pid)), None)
    return f"PR #{pr_number} already has an active agent (run {run_id})" if run_id is not None else ""


async def _check_pr_merged_on_failure(pr_number: int | None, project_dir: Path | None) -> bool:
    """Check if a PR was merged on GitHub despite the agent process failing.

    Used by _wait_and_finalize to avoid marking integration runs as "failed"
    when the merge succeeded but post-merge cleanup crashed.
    """
    if pr_number is None:
        return False
    try:
        from sova.git.pr import get_pr_status

        cfg = load_config(project_dir)
        repo = cfg.github_repo
        if not repo:
            return False
        status = await get_pr_status(pr_number, repo=repo, github_user=cfg.github_user)
        return status.state == "MERGED"
    except (RuntimeError, OSError):
        log.debug("check_pr_merged.failed", pr_number=pr_number, exc_info=True)
        return False


async def check_issue_budget(issue: str, project_dir: Path) -> dict | None:
    """Check if the issue has exceeded its cumulative budget across all runs.

    Returns an error dict if over budget, None if clear.

    Fail-open: if the check itself fails (DB error, config error, etc.),
    returns None (clear to proceed) so budget infrastructure issues don't
    block all agent operations. The failure is logged as a warning.
    """
    try:
        from sova.runs.issue_lifecycle import get_lifecycle_for_issue

        cfg = load_config(project_dir)
        max_budget = cfg.agent.max_issue_budget

        async with await get_session(project_dir=project_dir) as session:
            lifecycle = await get_lifecycle_for_issue(session, issue)
            if lifecycle is None:
                return None

            current = lifecycle.total_cost_usd
            if current >= max_budget:
                return {
                    "code": "budget_exceeded",
                    "error": (
                        f"Issue #{issue} has exceeded the per-issue budget "
                        f"(${lifecycle.total_cost_usd:.2f} / ${max_budget:.2f}). "
                        f"Use --force to bypass."
                    ),
                    "total_cost_usd": decimal_to_json(current),
                    "max_issue_budget": decimal_to_json(max_budget),
                }
    except Exception:  # noqa: BLE001 (budget check spans config, DB and lifecycle lookups)
        log.warning("issue_budget_check.failed", issue=issue, exc_info=True)

    return None


# Roles that classify or review an issue, which is always allowed whatever the issue's suitability.
SUITABILITY_EXEMPT_ROLES = frozenset({"triage", "reviewer"})
# Only these two modes stop a manual launch: interactive and blocked issues are shown, never refused.
_SUITABILITY_BLOCKING_MODES = frozenset({SuitabilityMode.EPIC, SuitabilityMode.HUMAN})
# One deadline for the whole launch-time check (task fetch and classification together). It runs while
# start_agent() holds the project lock, so a stalled tracker must not hold it for long.
_SUITABILITY_CHECK_TIMEOUT_S = 10.0


class RolePinUnavailable(Exception):
    """The tracker state of an issue could not be read, so a role-less override cannot pick a safe role."""


async def classify_issue_suitability(
    issue: str,
    project_dir: Path,
    task: Task | None = None,
    cfg: ProjectConfig | None = None,
    graph: DependencyGraph | None = None,
) -> Suitability | None:
    """Classify *issue* for a manual launch, or return None when the classification could not be read.

    None means unknown, never allowed: the caller decides what an unknown issue does. The local `sova assess`
    record is read only when no tracker label already decides the outcome, as the autonomous
    human-involvement gate does. A caller that already fetched the issue passes it as *task* (and its loaded
    config as *cfg*) to save a second read. Dependencies are considered only when the caller passes a *graph*
    that contains the issue (the launch modal's display; `blocked` never stops a launch, so the launch-time
    check passes none). A graph that lacks the issue is ignored rather than failing closed to `blocked`. This
    function sets no deadline of its own: `classify_for_launch()` bounds the whole read.
    """
    try:
        return await _read_issue_suitability(issue, project_dir, task, cfg, graph)
    except Exception:  # noqa: BLE001 (a tracker or config or DB failure leaves the classification unknown)
        log.warning("issue_suitability_check.failed", issue=issue, exc_info=True)
        return None


def _graph_has_task(task: Task, graph: DependencyGraph | None) -> bool:
    """Whether *graph* holds *task*, so its dependencies can be read from it."""
    if graph is None:
        return False
    try:
        return graph.has_task(int(task.id))
    except (TypeError, ValueError):
        return False


async def _read_issue_suitability(
    issue: str, project_dir: Path, task: Task | None, cfg: ProjectConfig | None, graph: DependencyGraph | None
) -> Suitability:
    from sova.adapters import create_adapter
    from sova.supervisor.labels import local_assessment_applies

    if cfg is None:
        cfg = load_config(project_dir)
    if task is None:
        task = await create_adapter(cfg).get_task(issue)

    local_assessment: str | None = None
    if local_assessment_applies(task.labels):
        local_assessment = await _latest_local_suitability(task.id or issue, issue, project_dir, cfg.github_repo)
    with_dependencies = _graph_has_task(task, graph)
    return assess_suitability(
        task,
        graph if with_dependencies else None,
        local_assessment=local_assessment,
        consider_dependencies=with_dependencies,
    )


async def _latest_local_suitability(canonical: str, typed: str, project_dir: Path, project_slug: str) -> str | None:
    """The latest `sova assess` suitability for the issue, keyed by the tracker's own id first.

    A launch for `007` fetches issue `7`, and the record is stored under `7`; the id as typed is still
    tried when it differs, so a record written under that spelling is not lost.
    """
    from sova.knowledge.assessments import get_latest_assessment

    async with await get_session(project_dir=project_dir) as session:
        for key in dict.fromkeys((canonical, typed)):
            record = await get_latest_assessment(session, issue_number=key, project_slug=project_slug)
            if record is not None:
                return record.suitability
    return None


def canonical_role(role: str | None, cfg: ProjectConfig | None) -> str:
    """The role name the dispatcher would run for an explicit *role*: a configured nickname resolved."""
    from sova.roles.dispatcher import resolve_role_nickname

    return resolve_role_nickname(role or "developer", cfg.roles if cfg is not None else None)


# The code of a start refused because its role is not a built-in one (HTTP 400).
UNKNOWN_ROLE = "unknown_role"


def unknown_role_refusal(role: str) -> dict | None:
    """The refusal of a start whose `sova run --role <role> --canonical-role` would fail on an unknown role, or None.

    Mirrors ``get_role_async()``: only a built-in role runs (the nickname is resolved by the caller, as the spawned
    run is told the role is canonical). Checked before a start spawns anything, so a wrong name is refused with the
    valid ones listed instead of a run that fails inside its agent.
    """
    from sova.roles.dispatcher import BUILTIN_ROLE_NAMES

    if role in BUILTIN_ROLE_NAMES:
        return None
    return {"error": unknown_role_message(role), "code": UNKNOWN_ROLE}


def unknown_role_message(role: str) -> str:
    """The detail of an ``UNKNOWN_ROLE`` refusal: the valid roles, and that a command such as address-pr is no role."""
    from sova.roles.dispatcher import BUILTIN_ROLE_NAMES

    valid = ", ".join(sorted(BUILTIN_ROLE_NAMES))
    return (
        f"Unknown role {role!r}. Valid roles: {valid}. "
        "A command such as address-pr is not a role: run it as a command (the dashboard's Address PR action, "
        "or sova_address_review over MCP)."
    )


def dispatched_role(role: str | None, task: Task, cfg: ProjectConfig | None) -> str | None:
    """The role a run launches as: *role* resolved, or for no role the one `dispatch()` picks from the state.

    `sova run` with no `--role` routes by tracker state (BACKLOG to triage, IN_REVIEW to reviewer), and a
    state no role handles (HUMAN_ONLY) has none: None, which is never exempt from the suitability check.
    """
    if role:
        return canonical_role(role, cfg)
    from sova.roles.dispatcher import role_for_state

    return role_for_state(task.state)


async def pin_override_role(issue: str, role: str | None, project_dir: Path) -> str | None:
    """The role to launch with when a suitability override has none: the default for a human-only issue.

    `dispatch()` has no role for a HUMAN_ONLY issue and raises, so an override without an explicit role would
    be reported as started and then fail. Any other state keeps routing by state (None is returned).
    Raises `RolePinUnavailable` when the state cannot be read: that is neither "not human-only" nor a role, and
    the caller must refuse the launch and ask for an explicit role instead of spawning one that may fail.
    """
    if role or not issue:
        return role
    try:
        from sova.adapters import create_adapter
        from sova.adapters.base import TaskState

        cfg = load_config(project_dir)
        async with asyncio.timeout(_SUITABILITY_CHECK_TIMEOUT_S):
            state = await create_adapter(cfg).get_state(issue)
    except Exception as exc:  # noqa: BLE001 (any tracker or config failure leaves the state unread)
        log.warning("issue_suitability_check.role_pin_failed", issue=issue, exc_info=True)
        raise RolePinUnavailable(
            f"Cannot read the state of issue #{issue} to choose a role for the override. "
            "Pick an explicit role and launch again."
        ) from exc
    return cfg.roles.default if state == TaskState.HUMAN_ONLY else None


async def classify_for_launch(
    issue: str,
    role: str | None,
    project_dir: Path,
    task: Task | None = None,
    cfg: ProjectConfig | None = None,
    graph: DependencyGraph | None = None,
    timeout_s: float | None = None,
) -> Suitability | None:
    """The suitability of *issue* for a launch as *role*, or None when it is exempt or could not be read.

    A triage or reviewer run is exempt, whether *role* names it, a nickname resolves to it, or (with no *role*)
    `dispatch()` would choose it from the tracker state; the tracker is not read for the classification then.
    The task fetch and the classification share one *timeout_s* deadline (`_SUITABILITY_CHECK_TIMEOUT_S` when
    not given); a timeout reads as unknown (None).
    """
    timeout_s = timeout_s if timeout_s is not None else _SUITABILITY_CHECK_TIMEOUT_S
    try:
        async with asyncio.timeout(timeout_s):
            return await _classify_for_launch(issue, role, project_dir, task, cfg, graph)
    except TimeoutError:
        log.warning("issue_suitability_check.timed_out", issue=issue, timeout_s=timeout_s)
        return None


async def _classify_for_launch(
    issue: str,
    role: str | None,
    project_dir: Path,
    task: Task | None,
    cfg: ProjectConfig | None,
    graph: DependencyGraph | None,
) -> Suitability | None:
    if role:
        if canonical_role(role, cfg) in SUITABILITY_EXEMPT_ROLES:
            return None
    else:
        if task is None:
            task = await _fetch_launch_task(issue, project_dir, cfg)
        if task is None or dispatched_role(role, task, cfg) in SUITABILITY_EXEMPT_ROLES:
            return None
    return await classify_issue_suitability(issue, project_dir, task=task, cfg=cfg, graph=graph)


async def check_issue_suitability(
    issue: str, role: str | None, project_dir: Path, *, task: Task | None = None
) -> dict | None:
    """Refuse a manual launch on an epic or human-only issue.

    Returns an error dict (``code="suitability_blocked"``, with ``mode`` and ``reasons``) when the issue is
    classified `epic` or `human`, None when the launch may proceed. Triage and reviewer runs are never
    blocked: named directly, through a configured nickname, or (with no *role*) chosen by `dispatch()` from
    the tracker state. An issue whose classification or state cannot be read is let through: a tracker outage
    must not make every manual launch impossible, and the failure has already been logged. The whole check
    (task fetch included) is bounded by one `_SUITABILITY_CHECK_TIMEOUT_S` deadline. A caller that already read
    the issue passes it as *task*, so the launch makes one tracker read, not two.
    """
    if not issue:
        return None
    cfg: ProjectConfig | None = None
    try:
        cfg = load_config(project_dir)
    except Exception:  # noqa: BLE001 (an unreadable config leaves nicknames unresolved and classify retries it)
        log.warning("issue_suitability_check.config_failed", issue=issue, exc_info=True)
    suitability = await classify_for_launch(issue, role, project_dir, task=task, cfg=cfg)
    if suitability is None or suitability.mode not in _SUITABILITY_BLOCKING_MODES:
        return None

    reasons = suitability.reasons
    described = ", ".join(f"{r.get('source')}: {r.get('value')}" for r in reasons) or "no reason recorded"
    log.info("issue_suitability_check.blocked", issue=issue, role=role, mode=suitability.mode.value, reasons=reasons)
    return {
        "code": "suitability_blocked",
        "error": f"Issue #{issue} is classified {suitability.mode.value} ({described}) and is not meant for an agent.",
        "mode": suitability.mode.value,
        "reasons": reasons,
    }


def blocked_by_label(suitability_error: dict | None) -> bool:
    """Whether tracker labels alone caused this ``suitability_blocked`` refusal, not a local ``sova assess`` record."""
    return suitability_error is not None and all(r["source"] == "label" for r in suitability_error["reasons"])


async def _fetch_launch_task(issue: str, project_dir: Path, cfg: ProjectConfig | None) -> Task | None:
    """The tracker issue, or None (logged) when it cannot be read; the caller's deadline bounds the read."""
    try:
        from sova.adapters import create_adapter

        return await create_adapter(cfg or load_config(project_dir)).get_task(issue)
    except Exception:  # noqa: BLE001 (a tracker or config failure leaves the launch role unknown)
        log.warning("issue_suitability_check.task_fetch_failed", issue=issue, exc_info=True)
        return None


async def fetch_launch_task(issue: str, project_dir: Path) -> Task | None:
    """The tracker issue a launch is about to act on, or None (logged) when it is unreadable or the read times out.

    Read once per launch under one `_SUITABILITY_CHECK_TIMEOUT_S` deadline and shared by the developer state
    check, the suitability check and the prior-state record, so a stalled tracker costs one deadline.
    """
    try:
        async with asyncio.timeout(_SUITABILITY_CHECK_TIMEOUT_S):
            return await _fetch_launch_task(issue, project_dir, None)
    except TimeoutError:
        log.warning("launch_task_fetch.timeout", issue=issue)
        return None


# The code of a person's review or address start refused because its issue is a human-only epic.
HUMAN_ONLY_EPIC = "human_only_epic"


@dataclass(frozen=True, slots=True)
class ReviewMove:
    """What ``move_to_review_for_launch()`` did: *refusal* stops the start, *notice* names the label it removed.

    Both are empty when the issue was left as it was and the start goes on to the role's own gate.
    """

    refusal: dict | None = None
    notice: str = ""


def human_only_epic_refusal(issue: str, task: Task) -> dict | None:
    """The refusal of a person's start on *task* when it is a human-only epic (``HUMAN_ONLY_EPIC``), else None."""
    from sova.adapters.base import TaskState
    from sova.supervisor.labels import is_epic

    if task.state is not TaskState.HUMAN_ONLY or not is_epic(task.labels):
        return None
    log.info("launch.human_only_epic_refused", issue=issue)
    error = f"Issue #{issue} is a human-only epic, not meant for an agent. Its labels were left as they are."
    return {"error": error, "code": HUMAN_ONLY_EPIC}


async def _pr_open_and_links(cfg: ProjectConfig, issue: str, pr_number: int | None) -> bool:
    """Whether the PR (the issue's own when *pr_number* is None) is open and closes, or is part of, *issue*.

    Raises when the PR cannot be read.
    """
    from sova.git.pr import find_pr_for_issue_checked, get_pr_title_body_state
    from sova.utils.gh import parse_issue_links

    if pr_number is None:
        # A cached miss may predate the PR the person just opened.
        found = await find_pr_for_issue_checked(
            issue, repo=cfg.github_repo, github_user=cfg.github_user, trust_cached_miss=False
        )
        if found is None:
            return False
        pr_number = found.number
    _, body, pr_state = await get_pr_title_body_state(pr_number, repo=cfg.github_repo, github_user=cfg.github_user)
    links = parse_issue_links(body)
    return pr_state == "OPEN" and issue in (*links.closes, *links.part_of)


def _may_move_to_review(task: Task, role: str) -> bool:
    """Whether a person's start as *role* may move *task* to in_review, as far as its state and labels say."""
    from sova.adapters.base import TaskState
    from sova.supervisor.labels import is_epic, is_on_hold

    # The developer gate refuses an issue on hold, so moving it would lose the label for nothing.
    held = role != "reviewer" and is_on_hold(task.labels)
    return task.state in (TaskState.HUMAN_ONLY, TaskState.NEEDS_SPEC) and not is_epic(task.labels) and not held


async def move_to_review_for_launch(
    issue: str, role: str, project_dir: Path, *, pr_number: int | None, autonomous: bool
) -> ReviewMove:
    """Move a human-only or needs-spec issue to in_review for a person's start on its open, linked PR.

    Call it after every check that can still refuse the start. A human-only epic is refused whatever its PR's state;
    anything else that rules the move out leaves the issue alone, for the role's own gate to decide. The write checks
    the issue again, since a person may change its labels while the PR is read.
    """
    from sova.adapters import create_adapter
    from sova.adapters.base import TaskState

    issue = issue.lstrip("#")
    works_on_a_pr = role == "reviewer" or (role in ("developer", "command:address-pr") and pr_number is not None)
    if autonomous or not issue or not works_on_a_pr:
        return ReviewMove()
    try:
        cfg = load_config(project_dir)
        # One deadline for every read, since callers hold the project lock. It never covers the write, which must
        # not be cancelled halfway.
        deadline = asyncio.get_running_loop().time() + _SUITABILITY_CHECK_TIMEOUT_S
        async with asyncio.timeout_at(deadline):
            task = await _fetch_launch_task(issue, project_dir, cfg)
            if task is None:
                return ReviewMove()
            if refusal := human_only_epic_refusal(issue, task):
                return ReviewMove(refusal=refusal)
            # A PR body names no Jira key.
            if not _may_move_to_review(task, role) or cfg.task_source.type != "github":
                return ReviewMove()
            if not await _pr_open_and_links(cfg, issue, pr_number):
                log.info("launch_review_move.no_open_linked_pr", issue=issue, pr=pr_number)
                return ReviewMove()
    except Exception:  # noqa: BLE001 (an unreadable config or PR or a missed deadline leaves the gate to the role)
        log.warning("launch_review_move.read_failed", issue=issue, pr=pr_number, exc_info=True)
        return ReviewMove()

    try:
        task, moved = await create_adapter(cfg).transition_state_if(
            issue,
            TaskState.IN_REVIEW,
            lambda current: _may_move_to_review(current, role),
            read_deadline=deadline,
        )
    except Exception:  # noqa: BLE001 (adapter and tracker each fail differently; the role's gate decides)
        log.warning("launch_review_move.transition_failed", issue=issue, labels=task.labels, exc_info=True)
        return ReviewMove()
    if not moved:
        log.info("launch_review_move.issue_changed", issue=issue, state=task.state.value)
        return ReviewMove(refusal=human_only_epic_refusal(issue, task))
    # The move removes both when the issue carries both.
    removed = " and ".join(name for name in ("human-only", "needs-spec") if f"agent:{name}" in task.labels)
    log.info("launch_review_move.moved", issue=issue, pr=pr_number, role=role, removed=removed)
    return ReviewMove(notice=f"Removed {removed} from #{issue}")


# Codes of a write refused because another login owns the PR or issue, or gh acts as another account.
OWNED_BY_OTHER = "owned_by_other"
GH_LOGIN_MISMATCH = "gh_login_mismatch"
# One bound for every ownership lookup a start does, so a slow GitHub costs one deadline, never a hung start.
_OWNERSHIP_CHECK_TIMEOUT_S = 15.0


async def _ownership_refusal(
    cfg: ProjectConfig,
    issue: str,
    *,
    pr_number: int | None,
    check_pr: bool,
    task: Task | None,
    compare_assignees: bool,
) -> tuple[dict | None, int | None]:
    """The OWNED_BY_OTHER refusal for the issue or PR a start targets and the PR the check read, else ``(None, None)``.

    Every lookup fails open and is logged.
    """
    from sova.core.ownership import check_ownership

    # Also for a PR run: check_ownership() falls back to the issue's assignees when the PR author is unknown,
    # as the board does, and reads them through the adapter only then.
    adapter = None
    if task is None and issue and compare_assignees:
        from sova.adapters import create_adapter

        try:
            adapter = create_adapter(cfg)
        except Exception:  # noqa: BLE001 (fail open: without an adapter the assignees are unknown, logged)
            log.warning("write_ownership.adapter_failed", issue=issue, exc_info=True)
    try:
        async with asyncio.timeout(_OWNERSHIP_CHECK_TIMEOUT_S):
            result = await check_ownership(
                issue or None,
                github_user=cfg.github_user,
                check_pr=bool(pr_number) or check_pr,
                respect_ownership=cfg.supervisor.respect_ownership,
                repo=cfg.github_repo,
                pr_number=pr_number,
                adapter=adapter,
                task_assignees=task.assignees if task is not None else None,
                compare_assignees=compare_assignees,
            )
    except TimeoutError:
        # Fail open: a slow GitHub leaves the owner unknown, the same as any other unreadable owner.
        log.warning("write_ownership.check_timed_out", issue=issue, pr=pr_number, exc_info=True)
        return None, None
    if result.refused:
        return {"error": result.detail, "code": OWNED_BY_OTHER, "owner": result.owner}, result.pr_number
    return None, None


@dataclass(frozen=True, slots=True)
class WriteOwnership:
    """What ``check_write_ownership()`` found: the *refusal* a start returns (None lets it go ahead), and the
    *other_owner* an operator's start goes ahead on anyway (``""`` when the item is this login's or unknown)."""

    refusal: dict | None = None
    other_owner: str = ""

    def __bool__(self) -> bool:
        """Refuse truthiness: this used to be a ``dict | None`` refusal, so ``if await check_write_ownership(...)``
        would refuse every start. Read ``.refusal``."""
        raise TypeError("check_write_ownership() returns a WriteOwnership: read .refusal")


async def check_write_ownership(
    issue: str,
    project_dir: Path,
    *,
    autonomous: bool,
    pr_number: int | None = None,
    check_pr: bool = False,
    task: Task | None = None,
) -> WriteOwnership:
    """Whether a start may write to its PR or issue, checked before any process is spawned.

    An *autonomous* start (the supervisor, the auto-handoff chain, an automatic resume) on a PR or issue another
    login owns is refused, with the same ``check_ownership()`` the supervisor gate uses, so two machines serving
    one repository never work one PR by themselves. A start a person asked for (a dashboard button, a confirmed
    conversation action, an operator tool) goes ahead as this install's ``github_user``, whoever opened the PR:
    the person at the dashboard decides, from whatever device; the owner is kept as ``other_owner`` and logged
    (``write_ownership.operator_start``), not returned to the caller of ``start_agent()``.
    A run on *pr_number* (or with *check_pr*) reads the PR author; any other run reads the issue's assignees
    (*task*'s when the caller read it).

    A gh login that differs from ``github_user`` refuses every start, autonomous or not, and whatever
    ``supervisor.respect_ownership`` says: the run would act as the wrong account. Every lookup fails open and is
    logged.
    """
    try:
        cfg = load_config(project_dir)
    except Exception:  # noqa: BLE001 (fail open: an unloadable config leaves the owner unknown, logged)
        log.warning("write_ownership.config_failed", issue=issue, exc_info=True)
        return WriteOwnership()

    from sova.core.ownership import assignees_are_logins
    from sova.utils.gh import gh_login_mismatch

    # With neither an issue nor a PR there is no owner to read: only the gh login check below applies.
    refusal, owned_pr = None, None
    if issue or pr_number:
        refusal, owned_pr = await _ownership_refusal(
            cfg,
            issue,
            pr_number=pr_number,
            check_pr=check_pr,
            task=task,
            compare_assignees=assignees_are_logins(cfg.task_source.type),
        )
    # The resolved PR: a roleless start passes no pr_number, and check_ownership() may have found its PR.
    if refusal and autonomous:
        log.info("write_ownership.refused", issue=issue, pr=owned_pr, owner=refusal["owner"])
        return WriteOwnership(refusal=refusal)

    mismatch = await gh_login_mismatch(cfg.github_user)
    if mismatch:
        log.warning("write_ownership.gh_login_mismatch", issue=issue, github_user=cfg.github_user)
        return WriteOwnership(refusal={"error": mismatch, "code": GH_LOGIN_MISMATCH})
    other_owner = refusal["owner"] if refusal else ""
    if other_owner:
        # Logged only now: a start the gh login check refuses never went ahead on the other login's item.
        log.info("write_ownership.operator_start", issue=issue, pr=owned_pr, owner=other_owner)
    return WriteOwnership(other_owner=other_owner)


STATE_NOT_READY = "state_not_ready"


async def check_developer_state(
    issue: str,
    project_dir: Path,
    *,
    role: str | None = None,
    override_suitability: bool = False,
    task: Task | None = None,
) -> dict | None:
    """Refuse a developer start on an issue its Gate 3 would refuse, naming the agent the issue needs instead.

    A start with no *role* runs whatever `dispatch()` picks from the issue's state (triage for BACKLOG, the
    researcher for TRIAGED, the reviewer for IN_REVIEW), so only one that resolves to the developer, or to no
    role at all, is checked: the others are let through to run their own agent. A caller that already read the
    issue passes it as *task*; otherwise it is read here.

    Called before the spawn, so a start that cannot pass the gate is never launched: a launched one moves the
    issue to in progress and its failure rollback then has a state to undo that the run never earned. Returns
    an error dict (``code=STATE_NOT_READY``, with the issue's ``state`` and the ``next_role`` its state calls
    for, or None when no agent does) when the issue's state is not one ``DeveloperRole`` accepts, None when the
    start may proceed. The acceptance is the role's own (``state_accepted()``), so *override_suitability* lets a
    human-only issue through here exactly as it does at the gate. Fails open like the suitability check: an
    unreadable tracker leaves the gate to the role.
    """
    from sova.adapters.base import TaskState
    from sova.core.context import state_accepted
    from sova.roles.developer import DeveloperRole
    from sova.roles.dispatcher import role_for_state

    if task is None:
        task = await fetch_launch_task(issue, project_dir)
    if task is None:
        return None
    launches_as = dispatched_role(role, task, None)
    if launches_as not in (None, "developer") or state_accepted(
        task.state, DeveloperRole.allowed_input_states, override_suitability=override_suitability
    ):
        return None
    next_role = role_for_state(task.state)
    state = task.state.value.replace("_", " ")
    if task.state is TaskState.TRIAGED:
        hint = "It has no research or spec yet: run the researcher first."
    elif next_role:
        hint = f"Run the {next_role} first."
    else:
        hint = "No agent handles it in this state."
    log.info("developer_state_check.blocked", issue=issue, state=task.state.value, next_role=next_role)
    return {
        "code": STATE_NOT_READY,
        "error": f"Issue #{issue} is {state}, not ready for development. {hint}",
        "state": task.state.value,
        "next_role": next_role,
    }


def suitability_blocked_detail(result: dict) -> dict:
    """The 409 body for a ``suitability_blocked`` start: the clients key on ``code`` and render ``message``."""
    return {
        "code": "suitability_blocked",
        "message": result["error"],
        "mode": result.get("mode"),
        "reasons": result.get("reasons", []),
    }


def check_memory_pressure(project_dir: Path) -> tuple[dict | None, str | None]:
    """Check system memory before spawning an agent.

    Returns ``(block_error, warning_message)`` from the shared ``memory_verdict()``:
    - ``(dict, None)`` when it is critical: available memory is below the block threshold, or the operating system
      reports critical pressure (spawn must be rejected)
    - ``(None, str)`` when memory is below warn threshold (spawn allowed, show warning)
    - ``(None, None)`` when memory is sufficient or guard is disabled

    Fail-open: if available memory cannot be read (and the operating system reports no critical pressure), config
    cannot be loaded, or threshold values are invalid, returns ``(None, None)``.
    """
    try:
        guard = load_config(project_dir).memory_guard
        if not guard.enabled:
            return None, None

        reading = read_memory()
        if reading.available_bytes is None:
            log.warning("memory_guard.check_failed", reason="available memory unreadable")
        verdict = memory_verdict(
            reading,
            enabled=guard.enabled,
            warn_threshold_gb=guard.warn_threshold_gb,
            block_threshold_gb=guard.block_threshold_gb,
        )
        if verdict.level is MemoryLevel.CRITICAL:
            return {
                "code": MEMORY_PRESSURE,
                "error": f"{verdict.message}. Close applications or use --force to bypass.",
                "reason": verdict.reason.value,
                "available_gb": reading.available_gb,
                "block_threshold_gb": guard.block_threshold_gb,
            }, None
        if verdict.level is MemoryLevel.WARNING:
            return None, verdict.message
    except Exception:  # noqa: BLE001 (memory guard is advisory; spawning proceeds if it cannot be evaluated)
        log.warning("memory_guard.check_failed", exc_info=True)

    return None, None


def check_network_connectivity(project_dir: Path) -> tuple[dict | None, str | None]:
    """Check network reachability before spawning an agent.

    Same contract as ``check_memory_pressure``: ``(block_error, warning)``,
    fail-open on any error. Unlike memory pressure there is no warn tier, since
    reachability is binary.

    This is the last-resort check at the spawn choke point, so it covers a
    manual dashboard click as well as a supervisor-executed spawn (the
    supervisor's own gate stops it deciding to spawn in the first place).
    """
    try:
        from sova.supervisor.network_health import get_connectivity_status

        # Tracker first, config second. The tracker read is in-memory while
        # load_config() is a blocking TOML + DB read, and if the network is up
        # there is nothing to block whatever the config says, so the common path
        # does no I/O at all rather than paying a config load on every spawn.
        status = get_connectivity_status()
        if not status.is_down:
            return None, None

        guard = load_config(project_dir).network_guard
        if guard.enabled and guard.block_spawns:
            return {
                "code": "network_unreachable",
                "error": (
                    "No connection to GitHub or the LLM provider "
                    f"(down for {round(status.down_for_seconds)}s). An agent spawned now would "
                    "fail within seconds. Use --force to bypass."
                ),
                "down_seconds": round(status.down_for_seconds),
            }, None
    except Exception:  # noqa: BLE001 (network guard is advisory; spawning proceeds if it cannot be evaluated)
        log.warning("network_guard.check_failed", exc_info=True)

    return None, None


def check_stale_command(project_dir: Path, command: str, run_dir: Path | None = None) -> StaleCopy | None:
    """Whether the copy of ``command`` the run would read must be replaced by SOVA's current recipe (#1251, #1516).

    ``start_command()`` calls it for the primary checkout and again for the
    issue worktree (``run_dir``); see ``find_stale_command()`` for why the
    branch's copy is judged separately. A verdict that cannot be reached (an
    unreadable install or config) counts as stale: the run then uses the
    current recipe, whose own rendering refuses the run if the config really is
    unreadable, so an unverified copy never runs.
    """
    from sova.commands.staleness import StaleCopy, StaleReason, find_stale_command

    try:
        return find_stale_command(project_dir, command, run_dir=run_dir)
    except Exception:  # noqa: BLE001 (an unevaluable verdict must not let an unverified safety-critical copy run)
        log.warning("stale_command.check_failed", command=command, exc_info=True)
        return StaleCopy(reason=StaleReason.UNCHECKED, customized=False)


async def _transition_to_in_progress(issue: str, project_dir: Path) -> None:
    """Move the issue to IN_PROGRESS on the configured tracker.

    The state it had before is not read here: ``start_agent()`` records it on the run, from the read it already
    made, before the spawn (``PRIOR_STATE_KEY``), so a run that fails fast cannot reach its rollback first.
    """
    try:
        from sova.adapters import create_adapter
        from sova.adapters.base import TaskState

        adapter = create_adapter(load_config(project_dir))
        await adapter.transition_state(issue, TaskState.IN_PROGRESS)
        log.info("issue.transitioned", issue=issue, state="in_progress")
    except Exception:  # noqa: BLE001 (config load, adapter construction and tracker call each fail differently)
        log.warning("issue.transition_failed", issue=issue, exc_info=True)
