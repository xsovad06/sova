"""Step: Handoff to Reviewer: write handoff for the Reviewer role to pick up.

Terminal step of both the developer pipeline (first review of a new PR) and
the address-review pipeline (re-review of the head that carries the fixes).
The re-review closes the loop autonomously: the sova_reviewed integration gate
needs an approving verdict on the current head, and an address cycle alone
only ever yields "addressed". The Reviewer -> Developer direction is bounded
by pipeline.max_address_review_cycles in _process_auto_handoff().

The one exception is a small final fix pass (review.final_fix_pass, #1736): the cycle that followed an
approval and changed at most review.final_fix_pass_max_lines lines hands off to Integrate, not to a re-review.
"""

from __future__ import annotations

from sova.core.context import ExecutionContext
from sova.core.steps._handoff_helpers import HandoffSpec, write_step_handoff
from sova.core.steps.base import BaseStep, StepResult
from sova.ipc.handoff import HandoffAction
from sova.utils.logging import get_logger
from sova.work.state import WorkItemState, build_pr_facts, final_fix_pass_limit, resolve_next_action

log = get_logger(component="step.handoff_to_reviewer")


class HandoffToReviewerStep(BaseStep):
    name = "handoff_to_reviewer"
    no_artifact = True

    async def execute(self, ctx: ExecutionContext) -> StepResult:
        label = ctx.display_label
        rereview = ctx.pipeline_variant == "address_review"
        log.info(
            "step.handoff_to_reviewer",
            label=label,
            pr=ctx.pr_number,
            confidence=ctx.confidence_score,
            rereview=rereview,
        )

        auto = ctx.config.pipeline.auto_handoff
        review_description = (
            f"Spawn Reviewer agent to re-review PR #{ctx.pr_number} after the address cycle"
            if rereview
            else f"Spawn Reviewer agent to review PR #{ctx.pr_number}"
        )
        actions: list[HandoffAction] = []

        confidence = ctx.config.confidence
        score = ctx.confidence_score
        if confidence.gate_enabled and score is not None:
            note = ""
            if score < confidence.critical_threshold:
                auto = False
                note = ": critical risk, human input needed"
            elif score < confidence.review_threshold:
                auto = False
                note = ": below review threshold, human input needed"
            elif score >= confidence.auto_merge_threshold:
                # The human picks between review and the fast path, so the
                # review action must not stay on auto: _process_auto_handoff()
                # spawns it and clears the handoff file immediately, and the
                # integrate action below would never reach the dashboard.
                auto = False
                note = ": high-confidence change, review or integrate"
                actions.append(
                    HandoffAction(
                        id="integrate",
                        label="Integrate PR",
                        description=(
                            f"Confidence score {score}/100: auto-merge candidate. Skips review if you trust the score."
                        ),
                        style="approve",
                        mode="claude-command",
                        command=f"/integrate-pr {ctx.pr_number}",
                        args={"issue": ctx.issue_number, "pr": ctx.pr_number},
                        auto_execute=False,
                    ),
                )
            review_description += f" (confidence score {score}/100{note})"

        actions.append(
            HandoffAction(
                id="review",
                label="Review PR",
                description=review_description,
                style="approve",
                mode="agent",
                command="",
                args={"issue": ctx.issue_number, "pr": ctx.pr_number, "role": "reviewer"},
                auto_execute=auto,
            ),
        )

        if rereview:
            state = await _small_final_pass_state(ctx)
            if state is WorkItemState.PR_READY_TO_MERGE:
                return await _integrate_handoff(ctx, label)
            if state is WorkItemState.PR_AWAITING_BOT_REREVIEW:
                return await _bot_hold_handoff(ctx, label)

        if rereview:
            addressed = sum(1 for f in ctx.addressed_review_findings if not f.get("needs_assessment"))
            phase = "address_review"
            summary = f"PR #{ctx.pr_number} findings addressed ({addressed}), handing to Reviewer for re-review"
            agent_summary = f"Review findings addressed for {label}, PR #{ctx.pr_number} ready for re-review"
            notification_message = f"PR #{ctx.pr_number} findings addressed, handing to Reviewer"
            notification_subtitle = f"Address review finished {label}"
            result_summary = f"Handed off to Reviewer for re-review (PR #{ctx.pr_number})"
        else:
            phase = "develop"
            summary = f"PR #{ctx.pr_number} ready for review (CI passed)"
            agent_summary = f"Development complete for {label}, PR #{ctx.pr_number} created with passing CI"
            notification_message = f"PR #{ctx.pr_number} passed CI, handing to Reviewer"
            notification_subtitle = f"Developer finished {label}"
            result_summary = f"Handed off to Reviewer (PR #{ctx.pr_number})"

        return await write_step_handoff(
            ctx,
            HandoffSpec(
                role="developer",
                phase=phase,
                summary=summary,
                agent_summary=agent_summary,
                next_action="review",
                actions=tuple(actions),
                notification_message=notification_message,
                notification_subtitle=notification_subtitle,
                result_summary=result_summary,
            ),
        )

    async def can_skip(self, ctx: ExecutionContext) -> bool:
        return self.name in ctx.completed_steps


async def _small_final_pass_state(ctx: ExecutionContext) -> WorkItemState | None:
    """Where ``resolve_next_action()`` puts this PR when the cycle was its small final fix pass, else None.

    Verdict and PR data are read fresh: the cached ones predate this cycle's summary, and a thread or a change
    request can arrive during CI. The budget rule is left out, since it offers Integrate over open threads too.
    Anything unreadable is never a small pass.
    """
    limit = final_fix_pass_limit(ctx.config)
    if limit is None or ctx.pr_number is None:
        return None
    from sova.work.pr_state import invalidate_pr_cache, list_open_prs_with_state
    from sova.work.verdict import invalidate_verdict, resolve_verdict_for_pr

    invalidate_verdict(ctx.project_dir, ctx.pr_number)
    verdict = await resolve_verdict_for_pr(
        ctx.issue_number or None, pr_number=ctx.pr_number, project_dir=ctx.project_dir, config=ctx.config
    )
    if verdict.get("addressed_lines") is None:
        log.info("step.handoff_to_reviewer.final_pass_size_unknown", pr=ctx.pr_number)
        return None
    invalidate_pr_cache(ctx.repo)
    prs = await list_open_prs_with_state(ctx.project_dir)
    pr_data = next((pr for pr in prs if pr.get("number") == ctx.pr_number), None)
    if pr_data is None:
        log.warning("step.handoff_to_reviewer.pr_lookup_failed", pr=ctx.pr_number)
        return None
    facts = build_pr_facts(
        pr_data,
        verdict,
        external_reviews_enabled=ctx.config.external_reviews.enabled,
        final_fix_pass_max_lines=limit,
    )
    state = resolve_next_action(facts).state if facts.final_pass_accepted else None
    log.info(
        "step.handoff_to_reviewer.final_pass",
        pr=ctx.pr_number,
        small=facts.final_pass_accepted,
        state=state,
        lines=verdict.get("addressed_lines"),
        limit=limit,
    )
    return state


async def _bot_hold_handoff(ctx: ExecutionContext, label: str) -> StepResult:
    """A small final fix pass whose PR still waits for a bot's re-review: no action to run yet."""
    return await write_step_handoff(
        ctx,
        HandoffSpec(
            role="developer",
            phase="address_review",
            summary=f"PR #{ctx.pr_number} final fix pass done, waiting for the bot to re-review",
            agent_summary=f"Final fix pass done for {label}, PR #{ctx.pr_number} waits for a bot re-review",
            next_action="wait",
            actions=(),
            notification_message=f"PR #{ctx.pr_number} final fix pass done, waiting for a bot re-review",
            notification_subtitle=f"Address review finished {label}",
            result_summary=f"Final fix pass done; PR #{ctx.pr_number} waits for a bot re-review",
        ),
    )


async def _integrate_handoff(ctx: ExecutionContext, label: str) -> StepResult:
    """Hand a small final fix pass to Integrate: the approval it followed stands, so no re-review runs."""
    action = HandoffAction(
        id="integrate",
        label="Integrate PR",
        description="Final fix pass within the size limit: rebase, merge, cleanup, and learn",
        style="approve",
        mode="claude-command",
        command=f"/integrate-pr {ctx.pr_number}",
        args={"issue": ctx.issue_number, "pr": ctx.pr_number},
    )
    return await write_step_handoff(
        ctx,
        HandoffSpec(
            role="developer",
            phase="address_review",
            summary=f"PR #{ctx.pr_number} final fix pass done, ready to integrate",
            agent_summary=f"Final fix pass done for {label}, PR #{ctx.pr_number} ready to integrate",
            next_action="integrate",
            actions=(action,),
            notification_message=f"PR #{ctx.pr_number} final fix pass done, ready to integrate",
            notification_subtitle=f"Address review finished {label}",
            result_summary=f"Final fix pass done; PR #{ctx.pr_number} handed to Integrate",
        ),
    )
