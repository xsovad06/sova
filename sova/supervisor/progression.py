"""Dependency-aware task progression engine.

Deterministic state machine that evaluates active tasks and produces
ProgressionDecision objects based on observable state (issue labels,
dependency graph, CodeRabbit quota, agent slots, budget). No LLM calls.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import StrEnum
from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import async_sessionmaker

from sova.adapters.base import TaskAdapter, TaskState
from sova.config.models import ProjectConfig
from sova.core.ownership import assignees_are_logins
from sova.core.state import TASK_RUN_TERMINAL
from sova.db.models import SupervisorDecision
from sova.git.pr import PRInfo, PRLookupError, find_pr_for_issue_checked
from sova.supervisor.dependency_graph import (
    DependencyGraph,
    build_dependency_graph,
    invalidate_graph_cache,
    is_epic,
)
from sova.supervisor.file_overlap import (
    BranchFileSet,
    get_active_branch_file_sets,
)
from sova.supervisor.gates import BlockReason
from sova.supervisor.gates.already_running import check_already_running
from sova.supervisor.gates.budget import check_budget_gate
from sova.supervisor.gates.ci_budget import check_ci_budget_gate
from sova.supervisor.gates.connectivity import check_connectivity_gate
from sova.supervisor.gates.dependency import check_dependency_gate
from sova.supervisor.gates.file_conflict import check_file_overlap_gate
from sova.supervisor.gates.human_involvement import check_human_involvement_gate
from sova.supervisor.gates.memory_pressure import check_memory_pressure_gate
from sova.supervisor.gates.ownership import check_ownership_gate
from sova.supervisor.gates.quota import check_quota_gate
from sova.supervisor.gates.rate_limit import check_github_rate_limit_gate
from sova.supervisor.gates.repeated_failure import check_repeated_failures_gate
from sova.supervisor.gates.research_lookahead import (
    RESEARCHING,
    LookaheadHolder,
    check_research_lookahead_gate,
    collect_lookahead_holders,
)
from sova.supervisor.gates.review_completed import check_review_completed_gate
from sova.supervisor.gates.slots import check_slot_gate, get_alive_count
from sova.supervisor.planner import PlanResult
from sova.utils.logging import get_logger
from sova.work.feed import FeedEventSeverity, emit_safe
from sova.work.state import WorkItemState, build_pr_facts, final_fix_pass_limit, resolve_next_action
from sova.work.verdict import resolve_sova_verdict

log = get_logger(component="supervisor.progression")

_NOT_COMPUTED = object()  # sentinel: distinguish "not precomputed" from "checked, no block"


class ProgressionAction(StrEnum):
    SPAWN_TRIAGE = "spawn_triage"
    SPAWN_RESEARCHER = "spawn_researcher"
    SPAWN_DEVELOPER = "spawn_developer"
    SPAWN_INTEGRATE = "spawn_integrate"
    SPAWN_ADDRESS_REVIEW = "spawn_address_review"
    SPAWN_REVIEWER = "spawn_reviewer"
    SPAWN_ADDRESS_PR = "spawn_address_pr"
    WAIT = "wait"
    BLOCKED = "blocked"
    SPAWN_REBASE = "spawn_rebase"
    CHECKPOINT_NEEDED = "checkpoint_needed"
    RESET_STALE_STATE = "reset_stale_state"
    REPAIR_TO_IN_REVIEW = "repair_to_in_review"


@dataclass(frozen=True, slots=True)
class ProgressionDecision:
    issue_number: int
    action: ProgressionAction
    role: str | None = None
    reason: str = ""
    blocked_by: tuple[BlockReason, ...] = field(default_factory=tuple)
    pr_number: int | None = None


# Map ProgressionAction to the role string used by start_agent()
_ACTION_TO_ROLE: dict[ProgressionAction, str] = {
    ProgressionAction.SPAWN_TRIAGE: "triage",
    ProgressionAction.SPAWN_RESEARCHER: "researcher",
    ProgressionAction.SPAWN_DEVELOPER: "developer",
    ProgressionAction.SPAWN_INTEGRATE: "command:integrate-pr",
    ProgressionAction.SPAWN_ADDRESS_REVIEW: "developer",
    ProgressionAction.SPAWN_REVIEWER: "reviewer",
    ProgressionAction.SPAWN_ADDRESS_PR: "command:address-pr",
}

# Actions carried out by a Claude Code command rather than an agent role.
# These MUST be spawned via start_command(), not start_agent(): start_agent()
# passes its role straight to `sova run --role`, and dispatch() resolves that
# through get_role_async(), which only knows the built-in and DB-backed roles
# and raises "Unknown role: 'command:integrate-pr'". The spawned agent was then
# left to improvise the workflow from a failed CLI call. start_command() sends
# the real slash command instead, and produces the same `command:{name}` role
# string that _validate_command_outcome() (sova/runs/outcome.py) matches on.
# The _ACTION_TO_ROLE entries above stay for display and logging.
_ACTION_TO_COMMAND: dict[ProgressionAction, str] = {
    ProgressionAction.SPAWN_INTEGRATE: "integrate-pr",
    ProgressionAction.SPAWN_ADDRESS_PR: "address-pr",
}

# Map resolve_next_action()'s Resolution.action_id to a ProgressionAction and the
# SupervisorConfig flag gating it. Every action_id the resolver can emit is
# mapped, so a PR is never parked at CHECKPOINT_NEEDED merely because its next
# step is a (re-)review or an external-findings pass; only a None action_id
# (agent running, merged, draft, CI running) falls back to CHECKPOINT_NEEDED.
# The resolver decides what the action would be, config decides whether the
# supervisor may actually take it.
_ACTION_ID_TO_PROGRESSION: dict[str, tuple[ProgressionAction, str]] = {
    "integrate": (ProgressionAction.SPAWN_INTEGRATE, "auto_integrate"),
    "address_review": (ProgressionAction.SPAWN_ADDRESS_REVIEW, "auto_address_review"),
    "address_pr": (ProgressionAction.SPAWN_ADDRESS_PR, "auto_address_review"),
    "review_pr": (ProgressionAction.SPAWN_REVIEWER, "auto_review"),
    "rebase": (ProgressionAction.SPAWN_REBASE, "auto_rebase"),
}

# Actions that need the issue's open PR number resolved before execution.
_PR_SCOPED_ACTIONS = frozenset(
    {
        ProgressionAction.SPAWN_INTEGRATE,
        ProgressionAction.SPAWN_ADDRESS_REVIEW,
        ProgressionAction.SPAWN_ADDRESS_PR,
        ProgressionAction.SPAWN_REVIEWER,
    }
)

# Actions that should trigger issue assignment on spawn (development work, not post-work).
_ASSIGN_ACTIONS = frozenset(
    {
        ProgressionAction.SPAWN_TRIAGE,
        ProgressionAction.SPAWN_RESEARCHER,
        ProgressionAction.SPAWN_DEVELOPER,
    }
)

# Actions that do not trigger agent spawning (used by daemon to filter before approval/execution).
NON_ACTIONABLE_ACTIONS = frozenset(
    {
        ProgressionAction.WAIT,
        ProgressionAction.BLOCKED,
        ProgressionAction.CHECKPOINT_NEEDED,
    }
)


def _is_startup_project(project_dir: Path) -> bool:
    """True when *project_dir* is the single-project server's own project, which the default agent pool serves."""
    from sova.runs.pool import get_default_project_dir

    default = get_default_project_dir()
    return default is not None and default.resolve() == project_dir.resolve()


class TaskProgressionEngine:
    """Evaluate active tasks and produce deterministic progression decisions."""

    def __init__(
        self,
        config: ProjectConfig,
        adapter: TaskAdapter,
        project_dir: Path,
        session_factory: async_sessionmaker,
    ) -> None:
        self._config = config
        self._adapter = adapter
        self._project_dir = project_dir
        self._session_factory = session_factory
        self._last_graph: DependencyGraph | None = None
        self._repo_cache_key: str = getattr(adapter, "repo", "") or getattr(adapter, "project_key", "") or ""

    async def _fetch_file_overlap_sets(self) -> list[BranchFileSet] | None:
        """Fetch active branch file sets for the file overlap gate (fail-open)."""
        if not self._config.supervisor.file_overlap_gate:
            return None
        try:
            return await get_active_branch_file_sets(
                self._session_factory,
                self._config,
            )
        except Exception:  # noqa: BLE001 (fail-open: file overlap fetch spans DB, git and GitHub API)
            log.debug("evaluate_all.file_overlap_fetch_failed", exc_info=True)
            return None

    def _resolve_task_ids(self, graph: DependencyGraph) -> list[int]:
        """Resolve which task IDs to evaluate, respecting task_queue order.

        Empty queue returns nothing: the queue is an exclusive filter.
        """
        task_queue = self._config.supervisor.task_queue
        if not task_queue:
            return []

        node_set = set(graph.nodes)
        task_ids: list[int] = []
        skipped: list[int] = []
        for qid in task_queue:
            (task_ids if qid in node_set else skipped).append(qid)
        if skipped:
            log.warning("evaluate_all.queue_items_not_in_graph", skipped=skipped)
        return task_ids

    @staticmethod
    def _effective_gate(
        global_blocker: BlockReason | None,
        exhausted: bool,
        gate: str,
        detail_prefix: str,
    ) -> BlockReason | None:
        """Return global blocker, or a batch-exhaustion blocker if capacity is spent."""
        if global_blocker is not None:
            return global_blocker
        if exhausted:
            return BlockReason(gate=gate, detail=f"{detail_prefix} ({gate} capacity exhausted)")
        return None

    @staticmethod
    def _update_remaining_capacity(
        decision: ProgressionDecision,
        remaining_slots: int,
        remaining_quota: bool,
    ) -> tuple[int, bool]:
        """Decrement capacity counters for actionable decisions."""
        if decision.action in NON_ACTIONABLE_ACTIONS or decision.action in (
            ProgressionAction.SPAWN_REBASE,
            ProgressionAction.RESET_STALE_STATE,
            ProgressionAction.REPAIR_TO_IN_REVIEW,
        ):
            return remaining_slots, remaining_quota
        remaining_slots -= 1
        if decision.action == ProgressionAction.SPAWN_DEVELOPER:
            remaining_quota = False
        return remaining_slots, remaining_quota

    async def _lookahead_holders(self, graph: DependencyGraph, task_ids: list[int]) -> list[LookaheadHolder] | None:
        """Queued issues ahead of development, or ``None`` when unavailable or the gate cannot apply.

        ``None`` is never a block: the gate fails open on it. Skipped (no queries) when research is
        off, since only a researcher candidate is ever gated, or when the limit is 0.
        """
        sup = self._config.supervisor
        if not sup.auto_research or sup.research_lookahead <= 0:
            return None
        return await collect_lookahead_holders(graph, task_ids, self._config, self._session_factory, self._adapter)

    async def evaluate_all(self, *, plan: PlanResult | None = None) -> list[ProgressionDecision]:
        """Scan all active tasks, return next action for each.

        When *plan* is provided, actionable decisions whose ``(action, issue)``
        pair is not in the plan's approved list are converted to WAIT.
        Deterministic gates still hard-block regardless of the plan.
        """
        # Checked before the rate limit gate and, more importantly, before
        # build_dependency_graph() below: with the network down every API call
        # in that build fails, so an unchecked cycle spends its whole budget
        # discovering what one in-memory read already knows.
        global_connectivity = check_connectivity_gate(self._config.network_guard)
        if global_connectivity is not None:
            log.info("evaluate_all.skipped_network_unreachable", detail=global_connectivity.detail)
            return []

        global_rate_limit = check_github_rate_limit_gate(self._adapter.github_user)
        if global_rate_limit is not None:
            log.info("evaluate_all.skipped_rate_limited")
            return []

        try:
            graph = await build_dependency_graph(self._adapter)
        except Exception:  # noqa: BLE001 (fail-open: graph build spans adapter, GitHub API and DB calls)
            log.warning("evaluate_all.graph_build_failed", exc_info=True)
            return []

        self._last_graph = graph
        cfg = self._config

        global_memory = check_memory_pressure_gate(cfg.memory_guard)
        global_quota = await check_quota_gate(
            is_developer=True,
            quota_config=cfg.coderabbit_quota,
            session_factory=self._session_factory,
            repo=cfg.github_repo,
            github_user=cfg.github_user,
        )
        global_ci_budget = await check_ci_budget_gate(
            is_developer=True,
            github_user=self._adapter.github_user,
            github_repo=cfg.github_repo,
            ci_block_minutes=cfg.supervisor.ci_block_minutes,
        )
        precomputed_file_sets = await self._fetch_file_overlap_sets()

        # Fail open on an unavailable count, matching check_slot_gate's policy:
        # an unknown occupancy never blocks.
        alive_count = await get_alive_count(self._session_factory)
        if alive_count is None:
            alive_count = 0
        global_slots: BlockReason | None = None
        if alive_count >= cfg.max_parallel_agents:
            global_slots = BlockReason(
                gate="slots",
                detail=f"All agent slots occupied ({alive_count}/{cfg.max_parallel_agents})",
            )

        task_ids = self._resolve_task_ids(graph)
        lookahead_holders = await self._lookahead_holders(graph, task_ids)
        tasks = [graph.get_task(nid) for nid in task_ids]

        async def run_pass(plan_approved: set[tuple[str, int]] | None) -> list[ProgressionDecision]:
            """One walk over the queue. A researcher spawn that *plan_approved* excludes is not offered."""
            remaining_slots = cfg.max_parallel_agents - alive_count
            remaining_quota = not bool(global_quota)
            # Running copy: each researcher spawn emitted here takes a place, like remaining_slots.
            reserved = list(lookahead_holders) if lookahead_holders is not None else None
            decisions: list[ProgressionDecision] = []
            for task in tasks:
                if task is None:
                    continue

                mid_loop_rate_limit = check_github_rate_limit_gate(self._adapter.github_user)
                if mid_loop_rate_limit is not None:
                    log.info("evaluate_all.mid_loop_rate_limited", issue=int(task.id))
                    break

                effective_slots = self._effective_gate(
                    global_slots,
                    remaining_slots <= 0,
                    "slots",
                    "All agent slots would be occupied",
                )
                effective_quota = self._effective_gate(
                    global_quota,
                    not remaining_quota,
                    "quota",
                    "CodeRabbit quota would be exhausted",
                )

                decision = await self._evaluate_single(
                    int(task.id),
                    task.state,
                    graph,
                    precomputed_memory=global_memory,
                    precomputed_rate_limit=global_rate_limit,
                    precomputed_quota=effective_quota,
                    precomputed_slots=effective_slots,
                    precomputed_ci_budget=global_ci_budget,
                    precomputed_file_sets=precomputed_file_sets,
                    precomputed_lookahead=reserved,
                    task_labels=task.labels,
                    task_body=task.body,
                    task_assignees=task.assignees,
                )
                decisions.append(decision)

                is_researcher = decision.action == ProgressionAction.SPAWN_RESEARCHER
                offered = plan_approved is None or (decision.action.value, decision.issue_number) in plan_approved
                if is_researcher and not offered:
                    continue  # apply_plan turns it into WAIT: it takes neither a slot nor a lookahead place

                remaining_slots, remaining_quota = self._update_remaining_capacity(
                    decision,
                    remaining_slots,
                    remaining_quota,
                )
                if is_researcher and reserved is not None:
                    reserved.append(LookaheadHolder(issue=decision.issue_number, kind=RESEARCHING))
            return decisions

        approved = {(a.action, a.issue) for a in plan.actions} if plan is not None else None
        decisions = await run_pass(approved)
        if plan is not None:
            if self._plan_names_no_offered_issue(decisions, plan):
                # apply_plan keeps every decision in this case, so redo the walk without the plan's veto
                # to account slots and lookahead places for the spawns that will actually run.
                decisions = await run_pass(None)
            decisions = self.apply_plan(decisions, plan)

        evaluated_issues = {d.issue_number for d in decisions}
        await self._check_decision_staleness(task_ids, graph, evaluated_issues)

        return decisions

    async def _check_decision_staleness(
        self, task_ids: list[int], graph: DependencyGraph, evaluated_issues: set[int]
    ) -> list[int]:
        """Flag issues that were in this cycle's scope but never got a decision.

        Every issue this cycle's ``task_ids`` loop actually reaches gets a fresh
        SupervisorDecision row regardless of gate outcome (self-heal: the next poll
        re-checks and proceeds once a stale ``already_running`` false-positive clears).
        ``task_ids`` (not ``graph.nodes``) is the correct universe to compare against:
        ``task_queue`` is an intentionally exclusive filter (capacity limits, planner
        deprioritization), so an open issue that simply isn't queued this cycle is
        working as designed, not stalled: comparing against every graph node would
        flag the entire backlog beyond ``max_queue_size`` as "dropped out" forever.
        An issue that *was* in ``task_ids`` but is missing from *evaluated_issues* has
        silently fallen out of the scan itself (e.g. a mid-loop rate-limit break or a
        graph-cache gap), which self-heal cannot catch since it never gets a fresh
        WAIT to correct. This is diagnostic only: it never blocks or alters
        progression, only logs and emits a feed event.
        """
        threshold = timedelta(seconds=self._config.supervisor.decision_staleness_threshold_seconds)
        now = datetime.now(timezone.utc)
        candidates = [
            node_id
            for node_id in task_ids
            if node_id not in evaluated_issues
            and (task := graph.get_task(node_id)) is not None
            and task.state != TaskState.DONE
        ]
        if not candidates:
            return []

        try:
            async with self._session_factory() as session:
                stmt = (
                    select(SupervisorDecision.issue_number, func.max(SupervisorDecision.created_at))
                    .where(
                        SupervisorDecision.project_slug == self._config.github_repo,
                        SupervisorDecision.component == "progression",
                        SupervisorDecision.issue_number.in_([str(node_id) for node_id in candidates]),
                    )
                    .group_by(SupervisorDecision.issue_number)
                )
                result = await session.execute(stmt)
                last_seen = dict(result.all())
        except Exception:  # noqa: BLE001 (fail-open: watchdog is diagnostic, must not block the poll cycle)
            log.debug("evaluate_all.staleness_check_failed", exc_info=True)
            return []

        stale: list[int] = []
        for node_id in candidates:
            last = last_seen.get(str(node_id))
            if last is None:
                continue
            if last.tzinfo is None:
                last = last.replace(tzinfo=timezone.utc)
            age = now - last
            if age <= threshold:
                continue
            stale.append(node_id)
            log.warning(
                "evaluate_all.decision_stale",
                issue=node_id,
                last_decision_at=last.isoformat(),
                age_seconds=age.total_seconds(),
            )
            emit_safe(
                f"Issue #{node_id} dropped out of supervisor evaluation",
                severity=FeedEventSeverity.warning,
                detail=(
                    f"Last supervisor decision for #{node_id} was {int(age.total_seconds() // 60)} min ago "
                    "while other queued issues kept receiving fresh decisions this cycle"
                ),
                category="supervisor",
                metadata={"issue": node_id, "age_seconds": age.total_seconds()},
            )
        return stale

    @staticmethod
    def _plan_names_no_offered_issue(decisions: list[ProgressionDecision], plan: PlanResult) -> bool:
        """True when the plan approved some actions but none names an actionable decision of this cycle."""
        approved_issues = {a.issue for a in plan.actions}
        actionable = {d.issue_number for d in decisions if d.action not in NON_ACTIONABLE_ACTIONS}
        return bool(approved_issues and actionable and approved_issues.isdisjoint(actionable))

    def apply_plan(self, decisions: list[ProgressionDecision], plan: PlanResult) -> list[ProgressionDecision]:
        """Convert actionable decisions the plan did not approve into WAIT.

        The plan may only subtract. It can never unblock a deterministic gate,
        so a decision that is already WAIT or blocked stays that way.

        One exception keeps the two layers from vetoing each other into a
        standstill: if the plan approved some actions but *none* of them name a
        decision produced this cycle, the plan is describing work the engine is
        not offering (it is not told the candidate list on older call paths).
        Filtering on that basis would drop every ready action and the fleet
        would idle indefinitely, so the deterministic decisions stand instead.
        An empty ``plan.actions`` is different: that is the planner explicitly
        holding the fleet, and it is honoured.
        """
        approved_set = {(a.action, a.issue) for a in plan.actions}
        actionable = [d for d in decisions if d.action not in NON_ACTIONABLE_ACTIONS]

        if self._plan_names_no_offered_issue(decisions, plan):
            log.warning(
                "progression.plan_disjoint",
                approved=sorted(f"{a}:{i}" for a, i in approved_set),
                candidates=sorted(f"{d.action.value}:{d.issue_number}" for d in actionable),
                detail="plan named no offered issue; keeping deterministic decisions",
            )
            return decisions

        filtered: list[ProgressionDecision] = []
        for d in decisions:
            if d.action in NON_ACTIONABLE_ACTIONS:
                filtered.append(d)
            elif (d.action.value, d.issue_number) in approved_set:
                filtered.append(d)
            else:
                log.info(
                    "progression.plan_filtered",
                    issue=d.issue_number,
                    action=d.action.value,
                    detail="not in LLM plan; skipped",
                )
                filtered.append(
                    ProgressionDecision(
                        issue_number=d.issue_number,
                        action=ProgressionAction.WAIT,
                        reason=f"not in LLM plan (deterministic: {d.action.value})",
                        blocked_by=d.blocked_by,
                        pr_number=d.pr_number,
                    )
                )
        return filtered

    async def evaluate_task(self, issue_number: int) -> ProgressionDecision:
        """Evaluate a single task's readiness for progression."""
        rate_limit_block = check_github_rate_limit_gate(self._adapter.github_user)
        if rate_limit_block is not None:
            return ProgressionDecision(
                issue_number=issue_number,
                action=ProgressionAction.BLOCKED,
                reason="GitHub API rate limited",
                blocked_by=(rate_limit_block,),
            )

        try:
            state = await self._adapter.get_state(str(issue_number))
        except Exception:  # noqa: BLE001 (fail-open: adapter call must not crash the evaluation loop)
            log.warning("evaluate_task.get_state_failed", issue=issue_number, exc_info=True)
            return ProgressionDecision(
                issue_number=issue_number,
                action=ProgressionAction.BLOCKED,
                reason="Failed to fetch task state from tracker",
                blocked_by=(BlockReason(gate="adapter", detail="get_state() call failed"),),
            )

        candidate = self._determine_transition(state)
        if candidate is None:
            return ProgressionDecision(
                issue_number=issue_number,
                action=ProgressionAction.WAIT,
                reason=f"No transition available from state '{state.value}'",
            )
        if candidate == ProgressionAction.CHECKPOINT_NEEDED:
            return ProgressionDecision(
                issue_number=issue_number,
                action=ProgressionAction.CHECKPOINT_NEEDED,
                reason=f"Automation disabled for state '{state.value}': requires human approval",
            )

        try:
            graph = await build_dependency_graph(self._adapter)
        except Exception:  # noqa: BLE001 (fail-open: graph build spans adapter, GitHub API and DB calls)
            log.warning("evaluate_task.graph_build_failed", issue=issue_number, exc_info=True)
            return ProgressionDecision(
                issue_number=issue_number,
                action=ProgressionAction.BLOCKED,
                reason="Failed to build dependency graph",
                blocked_by=(BlockReason(gate="adapter", detail="build_dependency_graph() failed"),),
            )

        precomputed_file_sets: list[BranchFileSet] | None = None
        task_labels: list[str] = []
        task_body: str = ""
        task_assignees: list[str] = []
        task = graph.get_task(issue_number)
        if task is not None:
            task_labels = task.labels
            task_body = task.body
            task_assignees = task.assignees

        if self._config.supervisor.file_overlap_gate and task is not None:
            try:
                precomputed_file_sets = await get_active_branch_file_sets(
                    self._session_factory,
                    self._config,
                    exclude_issue=str(issue_number),
                )
            except Exception:  # noqa: BLE001 (fail-open: file overlap fetch spans DB, git and GitHub API)
                log.debug("evaluate_task.file_overlap_fetch_failed", issue=issue_number, exc_info=True)

        return await self._evaluate_single(
            issue_number,
            state,
            graph,
            precomputed_file_sets=precomputed_file_sets,
            task_labels=task_labels,
            task_body=task_body,
            task_assignees=task_assignees,
        )

    async def execute_decision(self, decision: ProgressionDecision) -> dict:
        """Spawn agent based on decision. Returns start_agent result or error dict."""
        if decision.action in {ProgressionAction.WAIT, ProgressionAction.BLOCKED, ProgressionAction.CHECKPOINT_NEEDED}:
            return {"skipped": True, "action": decision.action.value, "reason": decision.reason}

        if decision.action == ProgressionAction.RESET_STALE_STATE:
            return await self._execute_stale_reset(decision.issue_number)

        if decision.action == ProgressionAction.REPAIR_TO_IN_REVIEW:
            return await self._execute_repair_to_in_review(decision.issue_number, decision.pr_number)

        if decision.action == ProgressionAction.SPAWN_REBASE:
            from sova.supervisor.rebase import attempt_auto_rebase

            return await attempt_auto_rebase(
                decision.issue_number,
                self._project_dir,
                self._session_factory,
            )

        from sova.config.registry import find_slug_for_path
        from sova.runs.lifecycle import start_agent

        role = decision.role or _ACTION_TO_ROLE.get(decision.action)
        if role is None:
            return {"error": f"No role mapping for action {decision.action}"}

        kwargs: dict = {"issue": str(decision.issue_number), "role": role}

        if self._project_dir is not None:
            slug = find_slug_for_path(self._project_dir)
            if slug is not None:
                kwargs["slug"] = slug
            elif not _is_startup_project(self._project_dir):
                return {"error": f"Project path is not registered: {self._project_dir}"}
            # else: a single-project server's own project, often never registered, runs in the default pool.

        if decision.action in _PR_SCOPED_ACTIONS:
            pr_info = await self._find_pr_for_issue(decision.issue_number) if not decision.pr_number else None
            pr_number = decision.pr_number or (pr_info.number if pr_info else None)
            if pr_number is None:
                return {"error": f"No open PR found for issue #{decision.issue_number}"}
            kwargs["pr_number"] = pr_number

        command = _ACTION_TO_COMMAND.get(decision.action)
        if command is not None:
            return await self._execute_command_decision(decision, command, kwargs)

        if self._config.supervisor.respect_ownership and decision.action in _ASSIGN_ACTIONS and role:
            try:
                claimed = await self._adapter.assign(str(decision.issue_number), role)
                if claimed:
                    log.info(
                        "ownership.claimed",
                        issue=decision.issue_number,
                        user=self._adapter.github_user,
                        role=role,
                    )
                else:
                    log.warning(
                        "ownership.claim_failed",
                        issue=decision.issue_number,
                        user=self._adapter.github_user,
                    )
            except Exception:  # noqa: BLE001 (fail-open: assignment must not block decision execution)
                log.warning("ownership.claim_failed", issue=decision.issue_number, exc_info=True)

        log.info(
            "progression.execute",
            issue=decision.issue_number,
            action=decision.action.value,
            role=role,
        )
        result = await start_agent(**kwargs, autonomous=True)
        if "error" not in result:
            invalidate_graph_cache(self._repo_cache_key)
        return result

    async def _execute_command_decision(self, decision: ProgressionDecision, command: str, kwargs: dict) -> dict:
        """Spawn a Claude Code command for a command-backed decision.

        Mirrors execute_decision()'s tail for the start_agent() path: same log
        line, same graph-cache invalidation, same result shape.
        """
        from sova.runs.lifecycle import start_command

        log.info(
            "progression.execute",
            issue=decision.issue_number,
            action=decision.action.value,
            command=command,
        )
        result = await start_command(
            command,
            args={"issue": kwargs["issue"], "pr": kwargs["pr_number"]},
            slug=kwargs.get("slug"),
            autonomous=True,
        )
        if "error" not in result:
            invalidate_graph_cache(self._repo_cache_key)
        return result

    async def execute_decisions(self, decisions: list[ProgressionDecision]) -> list[dict]:
        """Execute all actionable decisions (filters out WAIT/BLOCKED/CHECKPOINT_NEEDED).

        Respects ``max_spawns_per_cycle`` to prevent burst API usage.
        """
        actionable = [d for d in decisions if d.action not in NON_ACTIONABLE_ACTIONS]
        cap = self._config.supervisor.max_spawns_per_cycle
        if len(actionable) > cap:
            log.info(
                "execute_decisions.capped",
                total=len(actionable),
                cap=cap,
                deferred=len(actionable) - cap,
            )
            actionable = actionable[:cap]
        results: list[dict] = []
        for decision in actionable:
            result = await self.execute_decision(decision)
            results.append(result)
        return results

    async def stuck_reset_blockers(self, issue_number: int) -> list[str]:
        """Why one issue may not be reset as stuck, empty when it may.

        A stuck issue is in progress on the tracker with no agent running or being started for it and no open PR.
        An unreadable tracker state or PR lookup is a blocker too, so a failed read never permits a reset. The PR
        lookup uses the adapter's repository and user, else the configured ``github_repo`` and ``github_user`` (a
        Jira-backed project); with neither repository the reset is refused, since an open PR cannot be ruled out.
        """
        try:
            state = await self._adapter.get_state(str(issue_number))
        except Exception:  # noqa: BLE001 (fail closed: any adapter failure means the state is unknown)
            log.warning("stuck_reset.get_state_failed", issue=issue_number, exc_info=True)
            return ["its tracker state could not be read"]
        blockers: list[str] = []
        if state != TaskState.IN_PROGRESS:
            blockers.append(f"it is {state.value}, not in progress")
        alive = await check_already_running(issue_number, self._session_factory, fail_open=False)
        if alive is not None:
            blockers.append(alive.detail)
        # A Jira adapter has no repo or user of its own; its PRs live in the configured GitHub repository.
        repo = getattr(self._adapter, "repo", "") or getattr(self._config, "github_repo", "") or ""
        github_user = getattr(self._adapter, "github_user", "") or getattr(self._config, "github_user", "") or ""
        if not repo:
            blockers.append("no repository is configured, so an open PR cannot be ruled out")
            return blockers
        try:
            pr = await find_pr_for_issue_checked(
                str(issue_number), repo=repo, github_user=github_user, trust_cached_miss=False
            )
        except PRLookupError:
            log.warning("stuck_reset.pr_lookup_failed", issue=issue_number, exc_info=True)
            blockers.append("its open PRs could not be checked")
        else:
            if pr is not None:
                blockers.append(f"it has an open PR #{pr.number}")
        return blockers

    async def reset_stuck_issue(self, issue_number: int, *, emit_feed: bool = True) -> dict:
        """Reset one stuck in-progress issue through the stale reset, refusing when ``stuck_reset_blockers`` names any.

        Returns ``{"refused": True, "reason"}`` for a refusal, else the stale reset's own result. ``emit_feed=False``
        leaves out the reset's own Activity line, for a caller that emits its own. The stale reset re-checks for a
        live agent (failing closed) immediately before it moves the issue, so an agent started after the blocker
        check is never rolled back underneath.
        """
        blockers = await self.stuck_reset_blockers(issue_number)
        if blockers:
            log.info("stuck_reset.refused", issue=issue_number, blockers=blockers)
            return {"refused": True, "issue": issue_number, "reason": "; ".join(blockers)}
        return await self._execute_stale_reset(issue_number, emit_feed=emit_feed, strict_alive_check=True)

    async def _execute_stale_reset(
        self, issue_number: int, *, emit_feed: bool = True, strict_alive_check: bool = False
    ) -> dict:
        """Execute a RESET_STALE_STATE decision: roll back the issue to the appropriate prior state.

        ``{"reset": True}`` only when the issue was moved; a rollback that skipped or failed is an error.
        ``strict_alive_check=True`` re-checks for a live agent before either rollback path, refusing when that is
        unknown, instead of checking (fail-open) only when no prior run exists.
        """
        from sqlalchemy import select

        from sova.db.models import TaskRun
        from sova.work.feed import FeedEventSeverity, emit_safe

        try:
            async with self._session_factory() as session:
                stmt = (
                    select(TaskRun)
                    .where(
                        TaskRun.issue_number == str(issue_number),
                        TaskRun.status.in_(TASK_RUN_TERMINAL),
                    )
                    .order_by(TaskRun.id.desc())
                    .limit(1)
                )
                result = await session.execute(stmt)
                last_run = result.scalar_one_or_none()

            if strict_alive_check or last_run is None:
                alive_block = await check_already_running(
                    issue_number, self._session_factory, fail_open=not strict_alive_check
                )
                if alive_block:
                    log.info("stale_reset.skipped_agent_alive", issue=issue_number, detail=alive_block.detail)
                    return {"skipped": True, "issue": issue_number, "reason": alive_block.detail}
            if last_run is not None:
                from sova.runs.recovery import rollback_issue_state

                if not await rollback_issue_state(last_run.id, self._project_dir):
                    log.info("stale_reset.rollback_did_not_move", issue=issue_number, run_id=last_run.id)
                    return {
                        "error": f"Rolling back #{issue_number} via run {last_run.id} did not move it "
                        "(no prior state recorded, its state unreadable or protected, or the transition failed)"
                    }
                target_desc = f"run {last_run.id} (role: {last_run.role or 'unknown'})"
            else:
                await self._adapter.transition_state(str(issue_number), TaskState.TRIAGED)
                target_desc = "TRIAGED (no prior run)"

            invalidate_graph_cache(self._repo_cache_key)
            if emit_feed:
                emit_safe(
                    f"Stale IN_PROGRESS reset: #{issue_number}",
                    severity=FeedEventSeverity.warning,
                    detail=f"No agent alive, rolled back via {target_desc}",
                    category="supervisor",
                    metadata={"issue": issue_number},
                )
            log.info("stale_reset.completed", issue=issue_number, via=target_desc)
            return {"reset": True, "issue": issue_number}
        except Exception:  # noqa: BLE001 (fail-open: stale reset spans DB and adapter transition calls)
            log.warning("stale_reset.failed", issue=issue_number, exc_info=True)
            return {"error": f"Failed to reset stale state for #{issue_number}"}

    async def _execute_repair_to_in_review(self, issue_number: int, pr_number: int | None) -> dict:
        """Execute a REPAIR_TO_IN_REVIEW decision: transition forward instead of rolling back.

        Companion to ``_execute_stale_reset``: an IN_PROGRESS issue with no
        live agent but an already-open PR must not be reset (that would
        discard finished work and spawn a duplicate developer run). Instead
        it is carried forward to IN_REVIEW so subsequent cycles evaluate it
        via the normal ``_refine_in_review_action`` path.

        Both conditions the decision was based on (issue still IN_PROGRESS,
        no live agent) are rechecked immediately before the transition: the
        decision may be stale by the time it executes, e.g. a manual
        ``/agents/start`` request racing in between and spawning an agent.
        """
        from sova.work.feed import FeedEventSeverity, emit_safe

        try:
            current_state = await self._adapter.get_state(str(issue_number))
            if current_state != TaskState.IN_PROGRESS:
                log.info("repair_to_in_review.skipped_state_changed", issue=issue_number, state=current_state)
                return {"skipped": True, "issue": issue_number, "reason": "Issue state changed"}
            alive_block = await check_already_running(issue_number, self._session_factory)
            if alive_block:
                log.info("repair_to_in_review.skipped_agent_alive", issue=issue_number, detail=alive_block.detail)
                return {"skipped": True, "issue": issue_number, "reason": alive_block.detail}
            await self._adapter.transition_state(str(issue_number), TaskState.IN_REVIEW)
            invalidate_graph_cache(self._repo_cache_key)
            emit_safe(
                f"Repaired stale IN_PROGRESS: #{issue_number}",
                severity=FeedEventSeverity.warning,
                detail=f"Open PR #{pr_number} already exists; transitioned to IN_REVIEW instead of resetting",
                category="supervisor",
                metadata={"issue": issue_number, "pr_number": pr_number},
            )
            log.info("repair_to_in_review.completed", issue=issue_number, pr_number=pr_number)
            return {"repaired": True, "issue": issue_number, "pr_number": pr_number}
        except Exception:  # noqa: BLE001 (fail-open: repair transition spans adapter and DB calls)
            log.warning("repair_to_in_review.failed", issue=issue_number, exc_info=True)
            return {"error": f"Failed to repair stale state for #{issue_number}"}

    def _all_children_done(self, children: list[int], graph: DependencyGraph) -> bool:
        """Check if all child issues are in DONE state."""
        for child_id in children:
            child_task = graph.get_task(child_id)
            if child_task is None or child_task.state != TaskState.DONE:
                return False
        return True

    async def _try_close_epic(self, node_id: int, title: str, children: list[int]) -> dict:
        """Attempt to close an epic and return result dict."""
        try:
            await self._adapter.transition_state(str(node_id), TaskState.DONE)
            invalidate_graph_cache(self._repo_cache_key)
            log.info(
                "auto_close_epics.closed",
                issue=node_id,
                title=title,
                children=sorted(children),
            )
            return {"issue": node_id, "title": title, "closed": True}
        except Exception:  # noqa: BLE001 (fail-open: epic close spans adapter and DB calls)
            log.warning("auto_close_epics.transition_failed", issue=node_id, exc_info=True)
            return {"issue": node_id, "title": title, "closed": False}

    async def auto_close_epics(self, graph: DependencyGraph | None = None) -> list[dict]:
        """Auto-close epic issues when all child issues are DONE.

        Returns a list of closed epic info dicts: {issue, title, closed}.
        Fail-open: returns [] on graph build failure.

        Epics are tracking containers (type: epic label) that should be closed
        when all their children (issues that list the epic in Dependencies) are done.
        Epics with no children are never auto-closed (manual tracking container).
        Manually closed epics are not reopened if children become un-done.

        When ``graph`` is provided (e.g. from a prior ``evaluate_all`` call),
        it is reused to avoid a redundant ``list_tasks`` API call.
        """

        if graph is None:
            graph = self._last_graph
        if graph is None:
            if check_github_rate_limit_gate(self._adapter.github_user) is not None:
                log.info("auto_close_epics.skipped_rate_limited")
                return []
            try:
                graph = await build_dependency_graph(self._adapter)
            except Exception:  # noqa: BLE001 (fail-open: graph build spans adapter, GitHub API and DB calls)
                log.warning("auto_close_epics.graph_build_failed", exc_info=True)
                return []

        results: list[dict] = []
        for node_id in graph.nodes:
            task = graph.get_task(node_id)
            if task is None or not is_epic(task.labels):
                continue
            if task.state == TaskState.DONE:
                continue

            children = graph.get_dependents(node_id)
            if not children:
                continue

            if self._all_children_done(children, graph):
                result = await self._try_close_epic(node_id, task.title, children)
                results.append(result)

        return results

    # Internal evaluation logic ------------------------------------------------

    async def _evaluate_single(
        self,
        issue_number: int,
        state: TaskState,
        graph: DependencyGraph,
        *,
        precomputed_memory: BlockReason | None | object = _NOT_COMPUTED,
        precomputed_rate_limit: BlockReason | object | None = _NOT_COMPUTED,
        precomputed_quota: BlockReason | None | object = _NOT_COMPUTED,
        precomputed_slots: BlockReason | None | object = _NOT_COMPUTED,
        precomputed_ci_budget: BlockReason | None | object = _NOT_COMPUTED,
        precomputed_file_sets: list[BranchFileSet] | None = None,
        precomputed_lookahead: list[LookaheadHolder] | None | object = _NOT_COMPUTED,
        task_labels: list[str] | None = None,
        task_body: str = "",
        task_assignees: list[str] | None = None,
    ) -> ProgressionDecision:
        """Evaluate a single task against all gates."""
        candidate = self._determine_transition(state)
        if candidate is None:
            return ProgressionDecision(
                issue_number=issue_number,
                action=ProgressionAction.WAIT,
                reason=f"No transition available from state '{state.value}'",
            )

        if candidate == ProgressionAction.CHECKPOINT_NEEDED:
            return ProgressionDecision(
                issue_number=issue_number,
                action=ProgressionAction.CHECKPOINT_NEEDED,
                reason=f"Automation disabled for state '{state.value}': requires human approval",
            )

        if candidate == ProgressionAction.RESET_STALE_STATE:
            alive_block = await check_already_running(issue_number, self._session_factory)
            if alive_block:
                return ProgressionDecision(
                    issue_number=issue_number,
                    action=ProgressionAction.WAIT,
                    reason=f"Agent still active for IN_PROGRESS #{issue_number}: {alive_block.detail}",
                )

            if precomputed_rate_limit is _NOT_COMPUTED:
                rate_limit_block = check_github_rate_limit_gate(self._adapter.github_user)
            else:
                rate_limit_block = precomputed_rate_limit
            if rate_limit_block:
                log.info(
                    "evaluate_single.blocked",
                    issue=issue_number,
                    candidate=candidate.value,
                    gates=["rate_limit"],
                )
                return ProgressionDecision(
                    issue_number=issue_number,
                    action=ProgressionAction.BLOCKED,
                    reason=f"Rate limited: {rate_limit_block.detail}",
                    blocked_by=(rate_limit_block,),
                )

            if self._adapter.repo:
                try:
                    pr_info = await find_pr_for_issue_checked(
                        str(issue_number),
                        repo=self._adapter.repo,
                        github_user=self._adapter.github_user,
                    )
                except Exception:  # noqa: BLE001 (fail-open: an unconfirmed PR lookup must not reset)
                    log.info("evaluate_single.pr_check_failed", issue=issue_number, exc_info=True)
                    return ProgressionDecision(
                        issue_number=issue_number,
                        action=ProgressionAction.WAIT,
                        reason=f"Could not confirm PR status for IN_PROGRESS #{issue_number}",
                    )

                if pr_info is not None:
                    log.info(
                        "evaluate_single.repair_to_in_review",
                        issue=issue_number,
                        pr_number=pr_info.number,
                    )
                    return ProgressionDecision(
                        issue_number=issue_number,
                        action=ProgressionAction.REPAIR_TO_IN_REVIEW,
                        reason=f"IN_PROGRESS #{issue_number} has open PR #{pr_info.number}: repairing to IN_REVIEW",
                        pr_number=pr_info.number,
                    )

            log.info(
                "evaluate_single.ready",
                issue=issue_number,
                action=ProgressionAction.RESET_STALE_STATE.value,
                pr_number=None,
            )
            return ProgressionDecision(
                issue_number=issue_number,
                action=ProgressionAction.RESET_STALE_STATE,
                reason=f"Stale IN_PROGRESS: no agent running for #{issue_number}",
            )

        refined_pr_info: PRInfo | None = None
        if state == TaskState.IN_REVIEW and candidate == ProgressionAction.SPAWN_INTEGRATE:
            candidate, refined_pr_info = await self._refine_in_review_action(issue_number)
            if candidate == ProgressionAction.WAIT:
                return ProgressionDecision(
                    issue_number=issue_number,
                    action=ProgressionAction.WAIT,
                    reason="No PR found for IN_REVIEW issue",
                )
            if candidate == ProgressionAction.CHECKPOINT_NEEDED:
                return ProgressionDecision(
                    issue_number=issue_number,
                    action=ProgressionAction.CHECKPOINT_NEEDED,
                    reason=f"Automation disabled for state '{state.value}': requires human approval",
                )

        blockers, discovered_pr = await self._collect_gate_blockers(
            issue_number,
            candidate,
            graph,
            precomputed_memory=precomputed_memory,
            precomputed_rate_limit=precomputed_rate_limit,
            precomputed_quota=precomputed_quota,
            precomputed_slots=precomputed_slots,
            precomputed_ci_budget=precomputed_ci_budget,
            precomputed_file_sets=precomputed_file_sets,
            task_labels=task_labels,
            task_body=task_body,
            task_assignees=task_assignees,
            refined_pr_info=refined_pr_info,
        )
        if candidate == ProgressionAction.SPAWN_RESEARCHER:
            lookahead_block = await self._check_research_lookahead(graph, precomputed_lookahead)
            if lookahead_block:
                blockers.append(lookahead_block)

        if blockers:
            reasons = "; ".join(b.detail for b in blockers)
            log.info(
                "evaluate_single.blocked",
                issue=issue_number,
                candidate=candidate.value,
                gates=[b.gate for b in blockers],
            )
            return ProgressionDecision(
                issue_number=issue_number,
                action=ProgressionAction.BLOCKED,
                role=_ACTION_TO_ROLE.get(candidate),
                reason=f"Blocked: {reasons}",
                blocked_by=tuple(blockers),
            )

        refined_pr_num = refined_pr_info.number if refined_pr_info else None
        final_pr = refined_pr_num or discovered_pr
        log.info(
            "evaluate_single.ready",
            issue=issue_number,
            action=candidate.value,
            pr_number=final_pr,
        )
        return ProgressionDecision(
            issue_number=issue_number,
            action=candidate,
            role=_ACTION_TO_ROLE.get(candidate),
            reason=f"Ready to {candidate.value}",
            pr_number=final_pr,
        )

    async def _collect_gate_blockers(
        self,
        issue_number: int,
        candidate: ProgressionAction,
        graph: DependencyGraph,
        *,
        precomputed_memory: BlockReason | None | object = _NOT_COMPUTED,
        precomputed_rate_limit: BlockReason | object | None = _NOT_COMPUTED,
        precomputed_quota: BlockReason | None | object = _NOT_COMPUTED,
        precomputed_slots: BlockReason | None | object = _NOT_COMPUTED,
        precomputed_ci_budget: BlockReason | None | object = _NOT_COMPUTED,
        precomputed_file_sets: list[BranchFileSet] | None = None,
        task_labels: list[str] | None = None,
        task_body: str = "",
        task_assignees: list[str] | None = None,
        refined_pr_info: PRInfo | None = None,
    ) -> tuple[list[BlockReason], int | None]:
        """Run all gate checks and return (active_blockers, discovered_pr_number)."""
        blockers: list[BlockReason] = []

        if precomputed_rate_limit is _NOT_COMPUTED:
            rate_limit_block = check_github_rate_limit_gate(self._adapter.github_user)
        else:
            rate_limit_block = precomputed_rate_limit
        if rate_limit_block:
            blockers.append(rate_limit_block)
            return blockers, None

        if self._config.supervisor.respect_dependencies:
            dep_block = check_dependency_gate(issue_number, graph)
            if dep_block:
                blockers.append(dep_block)

        effective_labels = task_labels
        if effective_labels is None and graph is not None:
            task_node = graph.get_task(issue_number)
            effective_labels = task_node.labels if task_node else []
        human_result, running_result, budget_result, ownership_result = await asyncio.gather(
            check_human_involvement_gate(
                issue_number,
                effective_labels or [],
                session_factory=self._session_factory,
                project_slug=self._config.github_repo,
                candidate=candidate.value,
            ),
            check_already_running(issue_number, self._session_factory),
            check_budget_gate(issue_number, self._project_dir),
            check_ownership_gate(
                issue_number,
                is_integrate=(candidate == ProgressionAction.SPAWN_INTEGRATE),
                respect_ownership=self._config.supervisor.respect_ownership,
                github_user=self._adapter.github_user,
                repo=getattr(self._adapter, "repo", ""),
                adapter=self._adapter,
                task_assignees=task_assignees,
                known_pr_info=refined_pr_info,
                compare_assignees=assignees_are_logins(self._config.task_source.type),
            ),
        )
        ownership_block, discovered_pr = ownership_result
        if human_result:
            blockers.append(human_result)

        simple_results: list[BlockReason | None] = [running_result, budget_result, ownership_block]
        if candidate == ProgressionAction.SPAWN_RESEARCHER:
            simple_results.append(
                await check_repeated_failures_gate(
                    issue_number, self._config.supervisor.max_researcher_failures, self._session_factory
                )
            )
        if candidate == ProgressionAction.SPAWN_DEVELOPER:
            simple_results.append(
                await check_repeated_failures_gate(
                    issue_number,
                    self._config.supervisor.max_developer_failures,
                    self._session_factory,
                    role="developer",
                )
            )
        blockers.extend(r for r in simple_results if r is not None)

        if candidate == ProgressionAction.SPAWN_INTEGRATE:
            gate_pr_number = (refined_pr_info.number if refined_pr_info else None) or discovered_pr
            enriched_pr = await self._fetch_enriched_pr(gate_pr_number) if gate_pr_number else None
            review_block = await check_review_completed_gate(
                issue_number,
                labels=effective_labels or [],
                pr_number=gate_pr_number,
                project_dir=self._project_dir,
                pr_data=enriched_pr,
            )
            if review_block:
                blockers.append(review_block)

        if self._config.supervisor.file_overlap_gate and precomputed_file_sets is not None:
            overlap_block = check_file_overlap_gate(
                issue_number,
                precomputed_file_sets,
                task_labels or [],
                task_body,
                self._config.supervisor.file_overlap_threshold,
            )
            if overlap_block:
                blockers.append(overlap_block)

        global_blocks = await self._resolve_global_gates(
            candidate,
            precomputed_quota=precomputed_quota,
            precomputed_slots=precomputed_slots,
            precomputed_memory=precomputed_memory,
            precomputed_rate_limit=rate_limit_block,
            precomputed_ci_budget=precomputed_ci_budget,
        )
        blockers.extend(global_blocks)

        return blockers, discovered_pr

    async def _check_research_lookahead(
        self, graph: DependencyGraph, precomputed: list[LookaheadHolder] | None | object
    ) -> BlockReason | None:
        """Apply the research lookahead gate, computing the holders on demand when not precomputed."""
        limit = self._config.supervisor.research_lookahead
        if limit <= 0:
            return None
        if precomputed is _NOT_COMPUTED:
            holders = await collect_lookahead_holders(
                graph, self._resolve_task_ids(graph), self._config, self._session_factory, self._adapter
            )
        else:
            holders = precomputed
        return check_research_lookahead_gate(holders, limit)

    async def _resolve_global_gates(
        self,
        candidate: ProgressionAction,
        *,
        precomputed_quota: BlockReason | None | object,
        precomputed_slots: BlockReason | None | object,
        precomputed_memory: BlockReason | None | object,
        precomputed_rate_limit: BlockReason | object | None = _NOT_COMPUTED,
        precomputed_ci_budget: BlockReason | None | object = _NOT_COMPUTED,
    ) -> list[BlockReason]:
        """Resolve precomputed-or-on-demand global gates and return active blockers."""
        blocks: list[BlockReason] = []

        if precomputed_rate_limit is _NOT_COMPUTED:
            rate_limit_block = check_github_rate_limit_gate(self._adapter.github_user)
        else:
            rate_limit_block = precomputed_rate_limit
        if rate_limit_block:
            blocks.append(rate_limit_block)

        cfg = self._config
        is_developer = candidate == ProgressionAction.SPAWN_DEVELOPER
        if precomputed_quota is _NOT_COMPUTED:
            quota_block = await check_quota_gate(
                is_developer=is_developer,
                quota_config=cfg.coderabbit_quota,
                session_factory=self._session_factory,
                repo=cfg.github_repo,
                github_user=cfg.github_user,
            )
        elif is_developer:
            quota_block = precomputed_quota
        else:
            quota_block = None
        if quota_block:
            blocks.append(quota_block)

        if precomputed_ci_budget is _NOT_COMPUTED:
            ci_budget_block = await check_ci_budget_gate(
                is_developer=is_developer,
                github_user=self._adapter.github_user,
                github_repo=cfg.github_repo,
                ci_block_minutes=cfg.supervisor.ci_block_minutes,
            )
        elif is_developer:
            ci_budget_block = precomputed_ci_budget
        else:
            ci_budget_block = None
        if ci_budget_block:
            blocks.append(ci_budget_block)

        if precomputed_slots is _NOT_COMPUTED:
            slot_block = await check_slot_gate(self._session_factory, cfg.max_parallel_agents)
        else:
            slot_block = precomputed_slots
        if slot_block:
            blocks.append(slot_block)

        if precomputed_memory is _NOT_COMPUTED:
            memory_block = check_memory_pressure_gate(cfg.memory_guard)
        else:
            memory_block = precomputed_memory
        if memory_block:
            blocks.append(memory_block)

        return blocks

    def _determine_transition(self, state: TaskState) -> ProgressionAction | None:
        """Map current state to candidate action based on config flags.

        Returns the action to take, CHECKPOINT_NEEDED when a transition is possible but
        the relevant auto flag is disabled (needs human approval), or None when no
        transition exists from this state.
        """
        if state == TaskState.TRIAGED:
            return (
                ProgressionAction.SPAWN_RESEARCHER
                if self._config.supervisor.auto_research
                else ProgressionAction.CHECKPOINT_NEEDED
            )
        if state == TaskState.RESEARCHED:
            return (
                ProgressionAction.SPAWN_DEVELOPER
                if self._config.supervisor.auto_develop
                else ProgressionAction.CHECKPOINT_NEEDED
            )
        if state == TaskState.IN_REVIEW:
            sup = self._config.supervisor
            if sup.auto_integrate or sup.auto_address_review or sup.auto_review:
                return ProgressionAction.SPAWN_INTEGRATE
            return ProgressionAction.CHECKPOINT_NEEDED
        if state == TaskState.BACKLOG:
            return (
                ProgressionAction.SPAWN_TRIAGE
                if self._config.supervisor.auto_triage
                else ProgressionAction.CHECKPOINT_NEEDED
            )
        if state == TaskState.IN_PROGRESS:
            return ProgressionAction.RESET_STALE_STATE
        return None

    async def _fetch_enriched_pr(self, pr_number: int) -> dict | None:
        """Fetch enriched PR data from the shared open-PR cache (sova.work.pr_state) for gate checks."""
        try:
            from sova.work.pr_state import list_open_prs_with_state

            prs = await list_open_prs_with_state(self._project_dir)
            for pr in prs:
                if pr.get("number") == pr_number:
                    return pr
        except Exception:  # noqa: BLE001 (fail-open: PR enrichment lookup is best-effort)
            log.debug("fetch_enriched_pr.failed", pr=pr_number, exc_info=True)
        return None

    async def _find_pr_for_issue(self, issue: int) -> PRInfo | None:
        """Find an open PR linked to this issue."""
        try:
            from sova.git.pr import find_pr_for_issue

            if not self._adapter.repo:
                return None
            return await find_pr_for_issue(str(issue), repo=self._adapter.repo, github_user=self._adapter.github_user)
        except Exception:  # noqa: BLE001 (fail-open: PR lookup is best-effort)
            log.debug("find_pr.failed", issue=issue, exc_info=True)
            return None

    async def _refine_in_review_action(self, issue: int) -> tuple[ProgressionAction, PRInfo | None]:
        """Refine the IN_REVIEW placeholder into a specific action via resolve_next_action().

        Returns (action, pr_info). Both the verdict and the facts are assembled
        through the same shared helpers the dashboard uses
        (resolve_sova_verdict() then build_pr_facts()), so the supervisor and
        dashboard cannot disagree about what a PR should do next. The resolver
        decides *what* the action would be; the existing
        auto_integrate/auto_address_review/auto_rebase config flags decide
        whether the supervisor may actually take it.
        """
        pr_info = await self._find_pr_for_issue(issue)
        if pr_info is None:
            return ProgressionAction.WAIT, None

        try:
            verdict_data = await resolve_sova_verdict(
                str(issue),
                pr_number=pr_info.number,
                project_dir=self._project_dir,
                adapter=self._adapter,
            )
        except Exception:  # noqa: BLE001 (verdict lookup spans DB, tracker and PR review sources)
            log.debug("refine_in_review.verdict_failed", issue=issue, exc_info=True)
            return ProgressionAction.CHECKPOINT_NEEDED, pr_info

        enriched_pr = await self._fetch_enriched_pr(pr_info.number)
        if enriched_pr is None:
            log.debug("refine_in_review.enrichment_failed", issue=issue, pr=pr_info.number)
            return ProgressionAction.CHECKPOINT_NEEDED, pr_info

        facts = build_pr_facts(
            enriched_pr,
            verdict_data,
            external_reviews_enabled=self._config.external_reviews.enabled,
            # Threading the cap is what bounds the supervisor's own
            # SPAWN_ADDRESS_REVIEW/SPAWN_ADDRESS_PR loop now that the dedicated
            # circuit-breaker gate is gone: left at its 0 default the
            # review_budget_exhausted rule reads as "unlimited" and the
            # supervisor would re-spawn address cycles forever.
            max_address_cycles=self._config.pipeline.max_address_review_cycles,
            # The same owner rule and login source (config) the gate and dashboard use;
            # empty turns it off with respect_ownership.
            github_user=self._config.github_user if self._config.supervisor.respect_ownership else "",
            final_fix_pass_max_lines=final_fix_pass_limit(self._config),
        )
        resolution = resolve_next_action(facts)
        if resolution.state is WorkItemState.PR_OWNED_BY_OTHER:
            # Another login's PR is theirs to move on: nothing for this supervisor to do or to ask about.
            log.info("refine_in_review.owned_by_other", issue=issue, pr=pr_info.number, author=facts.pr_author)
            return ProgressionAction.WAIT, pr_info

        mapped = _ACTION_ID_TO_PROGRESSION.get(resolution.action_id or "")
        if mapped is None:
            return ProgressionAction.CHECKPOINT_NEEDED, pr_info

        action, auto_flag = mapped
        if not getattr(self._config.supervisor, auto_flag):
            return ProgressionAction.CHECKPOINT_NEEDED, pr_info

        return action, pr_info
