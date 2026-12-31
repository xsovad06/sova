"""Supervisor planner: LLM-based resource-aware reasoning before action dispatch.

Assembles a resource snapshot and work state, loads the supervisor persona,
calls the LLM via the provider abstraction, and returns a structured
PlanResult. The deterministic engine then filters its decisions against the
approved plan.

When the LLM provider is unavailable or any error occurs, ``plan()`` returns
``None`` and the engine runs in current deterministic mode. Each such cycle
counts as a failure in planner health, and the first of consecutive failures
also reaches the activity feed, again on each later one until the feed stores it.
A refusal no retry can change (no access to the model, an exhausted budget, a
rejected key) pauses the calls for ``_REFUSAL_PAUSE_SECONDS``; the skipped cycles
count as nothing.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING

from sova.config.models import DEFAULT_SONNET_MODEL
from sova.llm.client import invoke, resolve_model, runs_as_role
from sova.llm.errors import (
    BillingError,
    ConfigurationError,
    LLMInvocationError,
    LLMTimeoutError,
    ModelUnavailableError,
    failed_models,
    resolve_error_category,
    was_content_filtered,
)
from sova.supervisor.decisions import planner_is_failing, rearm_planner_report, record_planner_outcome
from sova.utils.json import extract_json
from sova.utils.logging import get_logger
from sova.utils.retry import retry_async
from sova.work.feed import FeedEventSeverity, emit_safe
from sova.work.pr_state import list_open_prs_with_state

if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import async_sessionmaker

    from sova.adapters.base import TaskAdapter
    from sova.config.models import ProjectConfig

log = get_logger(component="supervisor.planner")

# Terminal fallback when ``roles.planner_model`` is unset: the same pinned ID the
# setting ships with, never a bare alias the CLI resolves on its own (#1381).
_DEFAULT_MODEL = DEFAULT_SONNET_MODEL
_MAX_TOKENS = 1024
_UNRECORDED = object()

# How long the planner leaves a model alone after a refusal that asking again cannot change.
_REFUSAL_PAUSE_SECONDS = 600.0
_LASTING_REFUSALS = (BillingError, ConfigurationError, ModelUnavailableError)
# (project directory, model) -> when to ask again. Keyed by model, so choosing another one is tried at once.
_refused_until: dict[tuple[Path, str], float] = {}

_VALID_ACTIONS = frozenset(
    {
        "spawn_researcher",
        "spawn_developer",
        "spawn_integrate",
        "spawn_address_review",
        "spawn_address_pr",
        "spawn_reviewer",
        "spawn_rebase",
        "reset_stale_state",
        "repair_to_in_review",
    }
)

_SENSITIVE_RE = re.compile(
    r"authorization\s*[:=]\s*\S+\s+\S+"
    r"|(?:api[_-]?key|token|secret|password|credential|bearer|authorization)\s*[:=]\s*\S+"
    r"|bearer\s+\S+",
    re.IGNORECASE,
)
_MAX_ERROR_LEN = 120


def _sanitize_error(msg: str | None) -> str:
    """Truncate and redact error messages before including in LLM prompt."""
    if not msg:
        return "unknown"
    clean = _SENSITIVE_RE.sub("[REDACTED]", msg)
    if len(clean) > _MAX_ERROR_LEN:
        clean = clean[:_MAX_ERROR_LEN] + "..."
    return clean


# ``reasoning`` must ask for a summary meant for the operator: Claude refuses a prompt that asks it to write out its
# own thinking, and a fallback to another Claude model gets the same answer (#1805).
_SYSTEM_PROMPT = """\
You are a supervisor planning agent for a software development fleet.
Your job is to decide which actions to take this cycle, given the current
resource constraints and work state.

{persona}

Respond with a JSON object (no markdown fences, no commentary):
{{
  "reasoning": "One or two sentences summarizing the plan for the operator",
  "actions": [
    {{"action": "<action_type>", "issue": <number>, "priority": <number>, "reason": "Why this action now"}}
  ],
  "deferred": [
    {{"action": "<action_type>", "issue": <number>, "reason": "Why this is deferred"}}
  ],
  "queue_removals": [<issue_numbers_to_remove_from_queue>],
  "queue_reorder": [<issue_numbers_in_suggested_order>]
}}

Valid action types: spawn_researcher, spawn_developer, spawn_integrate,
spawn_address_review, spawn_address_pr, spawn_reviewer, spawn_rebase,
reset_stale_state, repair_to_in_review.

Rules:
- Only include actions that make sense given available resources
- Prioritize actions that consume no scarce resources (merging approved PRs)
- Consider CodeRabbit review limits when deciding how many developers to spawn
- If CI budget is low, prefer merging over starting new work
- Deferred list should explain WHY each item is held back
- Empty actions list is valid (means "do nothing this cycle")
- queue_removals: issue numbers to prune from the queue (stale, deprioritized). Optional.
- queue_reorder: suggest a new ordering for the queue based on priorities. Optional.
  Only include issues already in the queue (you cannot add new issues)."""


@dataclass(frozen=True, slots=True)
class PlannedAction:
    action: str
    issue: int
    priority: int
    reason: str


@dataclass(frozen=True, slots=True)
class DeferredAction:
    action: str
    issue: int
    reason: str


@dataclass(frozen=True, slots=True)
class PlanResult:
    reasoning: str
    actions: tuple[PlannedAction, ...] = field(default_factory=tuple)
    deferred: tuple[DeferredAction, ...] = field(default_factory=tuple)
    queue_removals: tuple[int, ...] = field(default_factory=tuple)
    queue_reorder: tuple[int, ...] = field(default_factory=tuple)


class SupervisorPlanner:
    """Assembles context, calls LLM, returns structured plan."""

    def __init__(
        self,
        config: ProjectConfig,
        project_dir: Path,
        session_factory: async_sessionmaker,
    ) -> None:
        self._config = config
        self._project_dir = project_dir
        self._session_factory = session_factory

    async def plan(
        self,
        adapter: TaskAdapter,
        candidates: Sequence[tuple[str, int]] | None = None,
    ) -> PlanResult | None:
        """Assemble context, call LLM, return structured plan.

        Returns None when the LLM provider is unavailable, the call times out,
        the response is unparseable, or any other error occurs.
        """
        try:
            model = self._resolve_model()
            if time.monotonic() < _refused_until.get(self._refusal_key(model), 0.0):
                log.debug("planner.paused_after_refusal", model=model)
                return None
            user_prompt = await self._assemble_context(adapter, candidates)
            persona = self._load_persona()
            safe_persona = persona.replace("{", "{{").replace("}", "}}")
            system_prompt = _SYSTEM_PROMPT.format(persona=safe_persona)

            log.debug("planner.llm_call_start", model=model, prompt_length=len(user_prompt))
            start = time.monotonic()

            raw = await self._call_llm(system_prompt, user_prompt, model)
            if raw is None:
                return None

            duration_ms = int((time.monotonic() - start) * 1000)
            result = self._parse_response(raw)
            if result is None:
                self._report_failure("the response had no 'reasoning' text")
                return None

            if planner_is_failing(self._project_dir):
                log.info("planner.recovered", model=model)
            self._record_outcome("success")
            log.info(
                "planner.llm_call_complete",
                duration_ms=duration_ms,
                actions_count=len(result.actions),
                deferred_count=len(result.deferred),
            )
            return result
        except Exception as exc:  # noqa: BLE001 (planning is optional; the supervisor falls back to deterministic mode)
            log.warning("planner.plan_error", exc_info=True)
            self._report_failure("planning failed", exc)
            return None

    async def _assemble_context(
        self,
        adapter: TaskAdapter,
        candidates: Sequence[tuple[str, int]] | None = None,
    ) -> str:
        """Build the structured context prompt from all available data sources."""
        sections: list[str] = []

        sections.append(self._get_available_actions(candidates))
        sections.append(await self._get_resource_snapshot())
        sections.append(await self._get_open_prs())
        sections.append(await self._get_issue_counts(adapter))
        sections.append(self._get_priority_queue())
        sections.append(await self._get_recent_failures())
        sections.append(await self._get_issue_health())

        section_count = len([s for s in sections if s])
        log.debug("planner.context_assembled", section_count=section_count, persona_loaded=True)
        return "\n\n".join(s for s in sections if s)

    def _get_available_actions(self, candidates: Sequence[tuple[str, int]] | None) -> str:
        """Render the exact (action, issue) pairs the engine is offering.

        Approvals are matched against this set verbatim, so anything the model
        invents outside it is discarded. Naming the options explicitly is what
        keeps the plan and the deterministic engine talking about the same work.
        """
        if candidates is None:
            return ""
        if not candidates:
            return "## Available Actions This Cycle\nNone: no issue is currently actionable."
        lines = [
            "## Available Actions This Cycle",
            "Approve only from this list. Anything else is ignored.",
        ]
        lines.extend(f"- {action} on #{issue}" for action, issue in candidates)
        return "\n".join(lines)

    def _load_persona(self) -> str:
        from sova.supervisor.persona import load_persona

        return load_persona(self._config.supervisor.persona_path)

    async def _get_resource_snapshot(self) -> str:
        lines = ["## Resource Snapshot"]

        # GitHub API quota
        try:
            from sova.supervisor.github_quota import get_github_quota_tracker

            tracker = get_github_quota_tracker(self._config.github_user)
            status = tracker.get_status()
            lines.append(
                f"- GitHub API: limited={status.is_limited}, "
                f"hits_in_window={status.hits_in_window}, "
                f"cooldown_remaining={status.cooldown_remaining_seconds:.0f}s"
            )
        except Exception:  # noqa: BLE001 (prompt context is best-effort; a missing section must not abort planning)
            log.warning("planner.github_quota_unavailable", exc_info=True)
            lines.append("- GitHub API: data unavailable")

        # CodeRabbit quota
        try:
            from sova.supervisor.coderabbit_quota import get_quota_status

            async with self._session_factory() as session:
                quota = await get_quota_status(
                    session,
                    self._config.coderabbit_quota,
                    project_slug=self._config.github_repo,
                    repo=self._config.github_repo,
                    github_user=self._config.github_user,
                )
            lines.append(
                f"- CodeRabbit: {quota.reviews_in_window}/{quota.reviews_per_hour} reviews this hour, "
                f"slot_free={quota.slot_free} (only a review waits for a slot: never hold back an action for it)"
                + (f", next_available_in={quota.next_available_minutes:.0f}m" if quota.next_available_minutes else "")
            )
        except Exception:  # noqa: BLE001 (prompt context is best-effort; a missing section must not abort planning)
            log.warning("planner.coderabbit_quota_unavailable", exc_info=True)
            lines.append("- CodeRabbit: data unavailable")

        # CI budget
        try:
            from sova.supervisor.ci_budget import get_ci_budget_tracker

            ci_tracker = get_ci_budget_tracker(self._config.github_user)
            budget = await ci_tracker.get_budget(self._config.github_repo, self._config.github_user)
            lines.append(
                f"- CI Budget: {budget.used}/{budget.total} minutes ({budget.pct_used:.0f}% used), "
                f"remaining={budget.remaining}"
            )
        except Exception:  # noqa: BLE001 (prompt context is best-effort; a missing section must not abort planning)
            log.warning("planner.ci_budget_unavailable", exc_info=True)
            lines.append("- CI Budget: data unavailable")

        # Agent slots. Report occupancy, not just the ceiling: given only
        # "max=N" the model has no way to tell a busy fleet from an idle one,
        # and infers it from whatever else is in the prompt (the in_progress
        # issue-label count, which goes stale whenever an agent dies without
        # rolling its issue back). That misread defers every candidate on
        # "capacity" while nothing is actually running. get_alive_count is the
        # same source the deterministic slot gate uses, so both agree.
        try:
            from sova.supervisor.gates.slots import get_alive_count

            in_use = await get_alive_count(self._session_factory)
            if in_use is None:
                lines.append(f"- Agent Slots: max={self._config.max_parallel_agents}, in-use unavailable")
            else:
                free = max(0, self._config.max_parallel_agents - in_use)
                lines.append(f"- Agent Slots: {in_use}/{self._config.max_parallel_agents} in use, {free} free")
        except Exception:  # noqa: BLE001 (slot count is advisory context for the LLM prompt, not load-bearing)
            lines.append(f"- Agent Slots: max={self._config.max_parallel_agents}, in-use unavailable")

        return "\n".join(lines)

    async def _get_open_prs(self) -> str:
        try:
            prs = await list_open_prs_with_state(project_dir=self._project_dir, raise_on_error=True)
            if not prs:
                return "## Open PRs\nNo open PRs"

            lines = [
                "## Open PRs",
                "| # | Title | State | Author |",
                "|---|-------|-------|--------|",
            ]
            for pr in prs:
                lines.append(
                    f"| #{pr.get('number', '')} | {pr.get('title', '')[:50]} | "
                    f"{pr.get('computed_state', 'unknown')} | {pr.get('author', '')} |"
                )
            return "\n".join(lines)
        except Exception:  # noqa: BLE001 (prompt context is best-effort; a missing section must not abort planning)
            log.warning("planner.open_prs_failed", exc_info=True)
            return "## Open PRs\nPR data unavailable"

    async def _get_issue_counts(self, adapter: TaskAdapter) -> str:
        try:
            tasks = await adapter.list_tasks()
            from collections import Counter

            counts: Counter[str] = Counter()
            for task in tasks:
                counts[task.state.value] += 1
            lines = ["## Issue Counts by State"]
            for state_val, count in sorted(counts.items()):
                lines.append(f"- {state_val}: {count}")
            return "\n".join(lines) if len(lines) > 1 else "## Issue Counts by State\nNo issues found"
        except Exception:  # noqa: BLE001 (prompt context is best-effort; a missing section must not abort planning)
            log.warning("planner.issue_counts_unavailable", exc_info=True)
            return "## Issue Counts by State\nData unavailable"

    def _get_priority_queue(self) -> str:
        queue = self._config.supervisor.task_queue
        if not queue:
            return "## Priority Queue\nNo explicit task queue configured"
        items = ", ".join(f"#{q}" for q in queue)
        return f"## Priority Queue\n{items}"

    async def _get_recent_failures(self) -> str:
        try:
            from datetime import datetime, timedelta, timezone

            from sqlalchemy import func, select

            from sova.db.models import TaskRun

            cap = self._config.supervisor.planner_max_failures_in_context
            cutoff = datetime.now(timezone.utc) - timedelta(hours=24)
            async with self._session_factory() as session:
                count_stmt = (
                    select(func.count())
                    .select_from(TaskRun)
                    .where(TaskRun.status == "failed")
                    .where(TaskRun.started_at >= cutoff)
                )
                total = (await session.execute(count_stmt)).scalar_one()

                stmt = (
                    select(TaskRun)
                    .where(TaskRun.status == "failed")
                    .where(TaskRun.started_at >= cutoff)
                    .order_by(TaskRun.started_at.desc())
                    .limit(cap)
                )
                result = await session.execute(stmt)
                runs = result.scalars().all()

            if not runs:
                return "## Recent Failures (24h)\nNo failures in the last 24 hours"

            suffix = ""
            if total > len(runs):
                log.info("planner.recent_failures_truncated", cap=cap, total=total)
                suffix = f"\n\n_Showing {len(runs)} of {total} failures._"

            lines = ["## Recent Failures (24h)"]
            for run in runs:
                error_summary = _sanitize_error(run.error_message)
                lines.append(f"- Issue #{run.issue_number}, role={run.role}, error={error_summary}")
            return "\n".join(lines) + suffix
        except Exception:  # noqa: BLE001 (prompt context is best-effort; a missing section must not abort planning)
            log.warning("planner.recent_failures_unavailable", exc_info=True)
            return "## Recent Failures (24h)\nData unavailable"

    async def _get_issue_health(self) -> str:
        """Get per-issue health data for issues in the task queue.

        Returns a summary of developer run outcomes, cost, and last error for
        each queued issue that has at least one developer run in the last 30
        days. This helps the planner identify consistently failing issues for
        deprioritization.
        """
        queue = self._config.supervisor.task_queue
        if not queue:
            return "## Issue Health\nNo task queue configured"

        cap = self._config.supervisor.planner_issue_health_max_rows
        total_queue_size = len(queue)
        suffix = ""
        if total_queue_size > cap:
            log.info(
                "planner.issue_health_truncated",
                queue_size=total_queue_size,
                cap=cap,
                dropped=total_queue_size - cap,
            )
            queue = queue[:cap]
            suffix = f"\n\n_Showing {len(queue)} of {total_queue_size} queued issues._"

        try:
            from collections import defaultdict
            from datetime import datetime, timedelta, timezone

            from sqlalchemy import func, select

            from sova.db.models import CostRecord, TaskRun

            issue_strs = [str(q) for q in queue]
            cutoff = datetime.now(timezone.utc) - timedelta(days=30)

            async with self._session_factory() as session:
                stmt = (
                    select(TaskRun)
                    .where(
                        TaskRun.role == "developer",
                        TaskRun.issue_number.in_(issue_strs),
                        TaskRun.started_at >= cutoff,
                    )
                    .order_by(TaskRun.started_at.desc())
                )
                result = await session.execute(stmt)
                runs = result.scalars().all()

                cost_stmt = (
                    select(CostRecord.issue, func.sum(CostRecord.cost_usd))
                    .where(
                        CostRecord.issue.in_(issue_strs),
                        CostRecord.recorded_at >= cutoff,
                    )
                    .group_by(CostRecord.issue)
                )
                cost_result = await session.execute(cost_stmt)
                cost_by_issue: dict[str, Decimal] = {row[0]: Decimal(str(row[1] or 0)) for row in cost_result.all()}

            if not runs:
                return "## Issue Health\nNo developer runs for queued issues" + suffix

            health_by_issue: dict[str, dict] = defaultdict(lambda: {"failed": 0, "succeeded": 0, "last_error": None})
            issues_with_runs = set()

            for run in runs:
                issues_with_runs.add(run.issue_number)
                health = health_by_issue[run.issue_number]
                if run.status == "done":
                    health["succeeded"] += 1
                elif run.status == "failed":
                    health["failed"] += 1
                    if health["last_error"] is None:
                        health["last_error"] = _sanitize_error(run.error_message)

            lines = [
                "## Issue Health (last 30 days)",
                "| Issue | Failed | Succeeded | Cost | Last Error |",
                "|-------|--------|-----------|------|------------|",
            ]
            for issue_num in sorted(issues_with_runs, key=lambda x: int(x)):
                health = health_by_issue[issue_num]
                error = (health["last_error"] or "none").replace("|", "\\|").replace("\n", " ")
                cost = cost_by_issue.get(issue_num, Decimal(0))
                failed = health["failed"]
                succeeded = health["succeeded"]
                lines.append(f"| #{issue_num} | {failed} failed | {succeeded} succeeded | ${cost:.2f} | {error} |")
            return "\n".join(lines) + suffix
        except Exception:  # noqa: BLE001 (prompt context is best-effort; a missing section must not abort planning)
            log.warning("supervisor.planner.issue_health_failed", exc_info=True)
            return "## Issue Health\nData unavailable"

    def _refusal_key(self, model: str) -> tuple[Path, str]:
        return self._project_dir.resolve(), model

    def _resolve_model(self) -> str:
        """Resolve the planner model, honouring ``roles.planner_model``."""
        resolved = resolve_model(
            role="planner",
            roles_config=self._config.roles,
            llm_config=self._config.llm,
            agent_model=self._config.agent.model,
        )
        return resolved[0] if resolved else _DEFAULT_MODEL

    @runs_as_role("planner")
    async def _call_llm(self, system_prompt: str, user_prompt: str, model: str) -> dict | None:
        """Return the parsed JSON response, or None once the failure has been reported."""
        max_attempts = self._config.supervisor.planner_max_attempts

        def _log_retry(attempt: int, _exc: BaseException, delay: float) -> None:
            log.warning("planner.llm_timeout_retry", attempt=attempt, max_attempts=max_attempts, delay_s=delay)

        try:
            result = await retry_async(
                lambda: invoke(
                    user_prompt,
                    model=model,
                    task_type="planner",
                    system_prompt=system_prompt,
                    max_tokens=_MAX_TOKENS,
                    timeout=self._config.supervisor.planner_timeout_seconds,
                    cwd=self._project_dir,
                ),
                attempts=max_attempts,
                base_delay=self._config.supervisor.planner_retry_backoff_seconds,
                retry_on=LLMTimeoutError,
                on_retry=_log_retry,
            )
            json_str = extract_json(result.text)
            if not json_str:
                log.warning("planner.no_json_found", response_preview=result.text[:200])
                self._report_failure("the response contained no JSON")
                return None
            parsed = json.loads(json_str)
        except json.JSONDecodeError as exc:
            log.warning("planner.parse_error", raw_response=str(exc)[:200])
            self._report_failure("the response was not valid JSON", exc)
            return None
        except LLMTimeoutError as exc:
            log.warning("planner.llm_call_exhausted", attempts=max_attempts, final_error=_sanitize_error(str(exc)))
            # The chain raises its last hop's error, so a refusal by an earlier model arrives here as a timeout.
            cause = (
                "the model refused the prompt and a fallback timed out"
                if was_content_filtered(exc)
                else f"the LLM call timed out after {max_attempts} attempts"
            )
            self._report_failure(cause, exc, attempts=max_attempts)
            return None
        except Exception as exc:  # noqa: BLE001 (any provider error falls back to deterministic mode)
            category = resolve_error_category(exc)
            # The error is the last hop's: pause only when no model of the chain could do better next time.
            failures = failed_models(exc) or ((model, category),)
            lasting = all(issubclass(failed, _LASTING_REFUSALS) for _name, failed in failures)
            if lasting:
                _refused_until[self._refusal_key(model)] = time.monotonic() + _REFUSAL_PAUSE_SECONDS
            log.warning(
                "planner.llm_call_error",
                model=failures[-1][0],
                category=category.__name__,
                error=_SENSITIVE_RE.sub("[REDACTED]", str(exc))[:300],
                retry_in_s=int(_REFUSAL_PAUSE_SECONDS) if lasting else None,
                # A classified failure is told by its category and message; only an unknown one needs the frames.
                exc_info=category is LLMInvocationError,
            )
            self._report_failure(
                "the model refused the prompt" if was_content_filtered(exc) else "the LLM call failed", exc
            )
            return None
        if not isinstance(parsed, dict):
            log.warning("planner.not_a_json_object", response_preview=result.text[:200])
            self._report_failure("the response was not a JSON object")
            return None
        return parsed

    def _report_failure(self, cause: str, exc: Exception | None = None, *, attempts: int | None = None) -> None:
        """Count a cycle that produced no plan; the first of consecutive failures also reaches the feed."""
        run = self._record_outcome("failure")
        if run is None:
            return
        error = cause if exc is None else f"{cause}: {_sanitize_error(str(exc))}"
        metadata: dict[str, str | int] = {"final_error": error}
        if attempts is not None:
            metadata["attempts"] = attempts
        emit_safe(
            "Supervisor planner is not producing plans",
            severity=FeedEventSeverity.warning,
            detail=f"The supervisor follows its fixed rules until a plan succeeds. Cause: {error}",
            category="planner",
            metadata=metadata,
            project_dir=self._project_dir,
            on_unstored=lambda: rearm_planner_report(self._project_dir, run),
        )

    def _record_outcome(self, event_type: str) -> object | None:
        """Count this cycle in planner health and return ``record_planner_outcome()``'s run token.

        Never raises: a recording error returns ``_UNRECORDED``, so the warning is still emitted.
        """
        try:
            return record_planner_outcome(self._project_dir, event_type)
        except Exception:  # noqa: BLE001 (outcome logging is a diagnostics side effect, never load-bearing)
            log.debug("planner.record_outcome_failed", exc_info=True)
            return _UNRECORDED

    def _parse_response(self, raw: dict) -> PlanResult | None:
        reasoning = raw.get("reasoning")
        if not isinstance(reasoning, str) or not reasoning.strip():
            log.warning("planner.parse_error", raw_response="no 'reasoning' text")
            return None

        actions: list[PlannedAction] = []
        for i, item in enumerate(raw.get("actions") or []):
            action_str = item.get("action", "")
            if action_str not in _VALID_ACTIONS:
                log.warning("planner.invalid_action", action=action_str, issue=item.get("issue"))
                continue
            issue = item.get("issue")
            if not isinstance(issue, int) or issue <= 0:
                log.warning("planner.invalid_action", action=action_str, issue=issue)
                continue
            priority = item.get("priority", i + 1)
            if not isinstance(priority, int) or priority <= 0:
                priority = i + 1
            actions.append(
                PlannedAction(
                    action=action_str,
                    issue=issue,
                    priority=priority,
                    reason=str(item.get("reason", "")),
                )
            )

        deferred: list[DeferredAction] = []
        for item in raw.get("deferred") or []:
            action_str = item.get("action", "")
            issue = item.get("issue")
            if not isinstance(issue, int) or issue <= 0:
                continue
            deferred.append(
                DeferredAction(
                    action=action_str,
                    issue=issue,
                    reason=str(item.get("reason", "")),
                )
            )

        queue_removals = tuple(item for item in (raw.get("queue_removals") or []) if type(item) is int and item > 0)
        queue_reorder = tuple(item for item in (raw.get("queue_reorder") or []) if type(item) is int and item > 0)

        return PlanResult(
            reasoning=reasoning,
            actions=tuple(actions),
            deferred=tuple(deferred),
            queue_removals=queue_removals,
            queue_reorder=queue_reorder,
        )
