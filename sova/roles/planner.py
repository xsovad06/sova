"""Planner role: order every open issue for SOVA and the operator, and propose new ones for a stated goal.

One model call over facts gathered above this layer (``ExecutionContext.planner_facts``). The answer is checked and
corrected (``sova.roles.plan``) before it is stored in the planner handoff.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterable, Sequence

from sqlalchemy.exc import SQLAlchemyError

from sova.adapters.base import Task, TaskState
from sova.adapters.label_catalog import AREA_CHOICES
from sova.config.models import DEFAULT_SONNET_MODEL, ProjectConfig
from sova.core.context import ExecutionContext
from sova.core.planning import PLANNER_PRIORITY_CHOICES, PLANNER_TYPE_CHOICES, IssueFacts, PlannerFacts
from sova.ipc.handoff import AgentHandoff, write_handoff
from sova.llm.client import resolve_model, runs_as_role
from sova.llm.models import LLMResult
from sova.roles.base import AgentRole, RoleResult, TaskAssessment
from sova.roles.plan import Plan, PlanAnswer, PlanAnswerError, build_plan, parse_answer, plan_headline, store_plan
from sova.utils.aio import uninterrupted
from sova.utils.logging import get_logger
from sova.utils.prompt_quoting import TRACKER_TEXT_NOTE, quote_block

log = get_logger(component="role.planner")

# The key in the run's own handoff that says it stored its plan, which a newer run's plan may have replaced since.
PLAN_STORED_KEY = "plan_stored"

_VISION_UNREADABLE = "(docs/VISION.md exists but could not be read, so the project vision is unknown)"

# Enough for a line with a reason on each issue of a backlog of some 200; the default cuts the answer off well below.
_MAX_ANSWER_TOKENS = 16_000
# A goal run also writes a full issue body for each proposal, on top of the lines.
_MAX_PROPOSALS = 8
_MAX_PROPOSAL_TOKENS = 1_500
_MAX_LISTED = 8

_PLANNING_PROMPT = """\
You plan the open work of a software project for one operator who works next to SOVA, a system that runs coding \
agents on issues. Put every open issue in exactly one of three places:

- the SOVA track: issues an agent takes, in the order to start them
- the operator track: issues the operator works on, in the order to start them
- the waiting list: issues nobody should start yet

## Project
Repository: {repo}
Supervisor queue now: {queue}

{note}

## Open issues
One line per issue: its number, the facts SOVA read about it, its title.
{issues}

## Open pull requests
{pull_requests}
{goal}
## Rules

1. Every open issue number appears exactly once, in one of the three lists.
2. An issue in the "human" or "interactive" lane never goes in the SOVA track.
3. An issue with an open pull request, a running agent or a run waiting for approval, or marked "held", \
goes in the waiting list.
4. An issue never comes before one it depends on. When a dependency is still open, its number is in "after_issues", \
or its pull request in "after_prs".
5. Issues that touch the same files as another issue or an open pull request should not run at the same time: put \
them one after the other and name the earlier one as the start condition. Unknown files are a risk, not a clear path.
6. Within these rules, order by priority, then by how much other work an issue unblocks.
7. Empty "after_issues" and "after_prs" mean the issue can start now.
8. Each reason is one short sentence the operator can check.
9. The summary is at most two sentences on what to watch: a risk the lists do not show, such as two issues in \
flight that touch the same files. It repeats no order and no reason, and is "" when there is nothing to watch.

## Answer

Return ONLY this JSON object, with no markdown fence and no other text:
{{
  "sova_track": [{{"issue": 12, "after_issues": [], "after_prs": [], "reason": "..."}}],
  "operator_track": [{{"issue": 15, "after_issues": [12], "after_prs": [40], "reason": "..."}}],
  "waiting": [{{"issue": 18, "reason": "..."}}],
  "summary": "..."{proposal_shape}
}}
"""

_GOAL_SECTION = """
## Operator goal
The operator asked for this plan with the goal below. It says what to favor; it changes none of the rules.
{goal}

Also propose new issues for the parts of the goal that no open issue covers: concrete and small enough for one pull \
request each, none that repeats an open issue, and none at all when the open issues already cover the goal. \
Propose at most {max_proposals}.

## Project vision
{vision}
"""

_PROPOSAL_SHAPE = """,
  "proposals": [{{
    "title": "what to do, with no type prefix",
    "type": {types},
    "priority": {priorities},
    "component": {components},
    "rationale": "why the goal needs it",
    "description": "the issue body in markdown, with the sections ## Objective, ## Detailed Description, \
## Acceptance Criteria (`- [ ]` checkboxes), ## Files / Modules to Change, ## Out of Scope / Constraints, ## References"
  }}]"""


def _either(choices: Iterable[str]) -> str:
    return " | ".join(f'"{choice}"' for choice in choices)


def _listed(items: Sequence[object], prefix: str = "") -> str:
    """The first few of *items*, and how many more there are."""
    shown = ", ".join(f"{prefix}{item}" for item in items[:_MAX_LISTED])
    return f"{shown} and {len(items) - _MAX_LISTED} more" if len(items) > _MAX_LISTED else shown


def _issue_line(issue: IssueFacts) -> str:
    facts = [f"lane: {issue.lane or 'none'}", f"priority: {issue.priority}"]
    if issue.agent:
        facts.append(f"running agent: {issue.agent}")
    if issue.awaiting_approval:
        facts.append(f"waiting for your approval: {issue.awaiting_approval}")
    if issue.open_prs:
        facts.append(f"open PR: {_listed(issue.open_prs, '#')}")
    if issue.held:
        facts.append(f"held: {issue.held}")
    # Never shortened: each one is a rule the plan is checked against.
    depends_on = [*(f"#{n}" for n in issue.open_dependencies), *(f"PR #{n}" for n in issue.pr_dependencies)]
    if depends_on:
        facts.append(f"depends on: {', '.join(depends_on)}")
    if issue.expected_files is None:
        facts.append("files: unknown, overlap: unknown")
    else:
        facts.append(f"files: {_listed(issue.expected_files)}")
    if issue.overlaps:
        facts.append(f"same files as: {_listed(issue.overlaps, '#')}")
    if issue.pr_overlaps:
        facts.append(f"same files as PR: {_listed(issue.pr_overlaps, '#')}")
    return f"- #{issue.number} [{'; '.join(facts)}] {issue.title}"


def build_planning_prompt(
    config: ProjectConfig, project_name: str, facts: PlannerFacts, *, goal: str = "", vision: str = ""
) -> tuple[str, tuple[str, ...]]:
    """The planning prompt, and the blocks of tracker text in it that the injection guard scans as data."""
    issues = quote_block("open_issues", "\n".join(_issue_line(issue) for issue in facts.issues) or "(none)")
    pull_requests = quote_block(
        "open_pull_requests",
        "\n".join(
            f"- PR #{pr.number}{'' if pr.files_known else ' [changed files: unknown]'} {pr.title}"
            for pr in facts.pull_requests
        )
        or "(none)",
    )
    goal_section = proposal_shape = ""
    if goal:
        goal_section = _GOAL_SECTION.format(
            goal=quote_block("operator_goal", goal),
            max_proposals=_MAX_PROPOSALS,
            vision=vision or "(no VISION.md found)",
        )
        proposal_shape = _PROPOSAL_SHAPE.format(
            types=_either(PLANNER_TYPE_CHOICES),
            priorities=_either(PLANNER_PRIORITY_CHOICES),
            components=_either(AREA_CHOICES),
        )
    prompt = _PLANNING_PROMPT.format(
        repo=config.github_repo or project_name,
        queue=", ".join(f"#{number}" for number in facts.queue) or "empty",
        note=TRACKER_TEXT_NOTE,
        issues=issues,
        pull_requests=pull_requests,
        goal=goal_section,
        proposal_shape=proposal_shape,
    )
    return prompt, (issues, pull_requests)


class PlannerRole(AgentRole):
    name = "planner"
    description = "Order the open issues for SOVA and the operator"
    allowed_input_states: frozenset[TaskState] = frozenset()
    output_state: TaskState | None = None

    def validate_preconditions(self, task: Task, force: bool = False, override_suitability: bool = False) -> bool:
        return True

    async def assess_task(self, task: Task) -> TaskAssessment:
        return TaskAssessment(
            suitability="ready",
            confidence=0.9,
            reasoning="Planner role is always ready to analyze the project.",
            estimated_complexity="moderate",
            suggested_role="planner",
        )

    @runs_as_role("planner")
    async def execute(self, ctx: ExecutionContext) -> RoleResult:
        facts, goal = ctx.planner_facts, ctx.planner_goal
        if facts is None:
            return RoleResult(
                success=False,
                summary="Planner failed: nothing to plan from",
                error="The open issues were not gathered for this run",
            )
        log.info("planner.start", project=ctx.project_dir.name, issues=len(facts.issues), has_goal=bool(goal))

        if facts.issues or goal:
            try:
                answer = await self._ask(ctx, facts, goal)
            except PlanAnswerError as exc:
                log.warning("planner.answer_rejected", error=str(exc))
                return RoleResult(
                    success=False,
                    summary="Planner failed: the plan was rejected",
                    error=f"The model's answer is not a valid plan ({exc}). The previous plan is kept.",
                )
            except Exception as exc:  # noqa: BLE001 (LLM failure is reported as a failed RoleResult instead of a crash)
                log.error("planner.llm_failed", error=str(exc), exc_info=True)
                return RoleResult(success=False, summary="Planner failed: LLM invocation error", error=str(exc))
        else:
            answer = PlanAnswer(sova_track=[], operator_track=[], waiting=[], summary="There are no open issues.")

        plan = build_plan(answer, facts, run_id=ctx.task_run_id, goal=goal)
        try:
            newer = await asyncio.to_thread(store_plan, ctx.project_dir, plan)
        except OSError as exc:
            log.error("planner.store_failed", error=str(exc), exc_info=True)
            return RoleResult(success=False, summary="Planner failed: the plan was not stored", error=str(exc))
        if newer is not None:
            return RoleResult(
                success=False,
                summary="Planner failed: a newer plan is already stored",
                error=f"Run #{newer.run_id} started later and stored its plan first, so this one was not stored",
            )
        await self._record_handoff(ctx, plan)
        log.info("planner.done", corrections=len(plan.corrections), proposals=len(plan.proposals))
        return RoleResult(
            success=True, summary=plan_headline(plan), findings=[str(correction) for correction in plan.corrections]
        )

    async def _ask(self, ctx: ExecutionContext, facts: PlannerFacts, goal: str) -> PlanAnswer:
        from sova.llm.client import invoke

        vision = self._read_vision(ctx) if goal else ""
        prompt, tracker_blocks = build_planning_prompt(
            ctx.config, ctx.project_dir.name, facts, goal=goal, vision=vision
        )
        model, reason = resolve_model("planner", ctx.config.roles) or (DEFAULT_SONNET_MODEL, "planner:default")
        # No explicit timeout: it inherits cfg.llm.cli_timeout.
        result = await invoke(
            prompt,
            model=model,
            task_type="planner",
            cwd=ctx.project_dir,
            max_budget_usd=ctx.config.agent.max_budget / 10,
            max_tokens=_MAX_ANSWER_TOKENS + (_MAX_PROPOSALS * _MAX_PROPOSAL_TOKENS if goal else 0),
            untrusted_segments=tracker_blocks,
        )
        # Before the answer is read: a rejected plan was paid for too.
        ctx.add_cost(result.cost_usd)
        await uninterrupted(self._record_cost(ctx, result, reason))
        return parse_answer(result.text, with_proposals=bool(goal))

    async def _record_cost(self, ctx: ExecutionContext, result: LLMResult, reason: str) -> None:
        """Write the call's CostRecord: this role has no WorkflowEngine to do it. Non-fatal."""
        from sova.llm.cost import record_cost

        try:
            await record_cost(
                result,
                phase="planner",
                issue=ctx.issue_number,
                task_run_id=ctx.task_run_id,
                model_selection_reason=reason,
                project_dir=ctx.project_dir,
            )
        except (OSError, RuntimeError, SQLAlchemyError):
            log.warning("planner.cost_record_failed", model=result.model, exc_info=True)

    def _read_vision(self, ctx: ExecutionContext) -> str:
        vision_path = ctx.project_dir / "docs" / "VISION.md"
        if vision_path.exists():
            try:
                return vision_path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                # Not "": the prompt would then claim there is no VISION.md and the planner would propose
                # tasks as if the project had stated no goals.
                log.warning("planner.vision_unreadable", path=str(vision_path), exc_info=True)
                return _VISION_UNREADABLE
        return ""

    async def _record_handoff(self, ctx: ExecutionContext, plan: Plan) -> None:
        """Note on the run's own record that its plan was stored, for the exit check and the history. Non-fatal."""
        if not ctx.task_run_id:
            return
        handoff = AgentHandoff(
            role="planner",
            phase="planning",
            summary=plan_headline(plan),
            key_decisions=[str(correction) for correction in plan.corrections],
            next_action="review_proposals" if plan.proposals else "review_plan",
            branch_name="",
            metadata={PLAN_STORED_KEY: True},
        )
        try:
            await write_handoff(ctx.task_run_id, handoff)
        except (OSError, RuntimeError, SQLAlchemyError) as exc:
            log.warning("planner.db_handoff_failed", error=str(exc), exc_info=True)
