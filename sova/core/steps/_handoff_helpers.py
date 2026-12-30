"""Shared logic for handoff steps (to reviewer, to user)."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from sqlalchemy.exc import SQLAlchemyError

from sova.core.context import ExecutionContext
from sova.core.steps.base import StepResult
from sova.ipc.handoff import (
    AgentHandoff,
    DashboardHandoff,
    HandoffAction,
    write_handoff,
    write_handoff_file,
)
from sova.ipc.notifications import NotificationKind, notify
from sova.utils.logging import get_logger

log = get_logger(component="step.handoff")


@dataclass(frozen=True, kw_only=True)
class HandoffSpec:
    """What a handoff step reports: the handoff record, the dashboard's next actions and the notification.

    ``summary`` is the dashboard handoff's text and, unless ``agent_summary`` is given, the agent handoff's too.
    ``awaiting_approval`` pauses the pipeline; the engine then announces the pause with ``notification_message``.
    """

    role: str
    phase: str
    summary: str
    next_action: str
    actions: tuple[HandoffAction, ...]
    notification_message: str
    notification_subtitle: str
    result_summary: str
    agent_summary: str | None = None
    needs_human: bool = False
    human_message: str | None = None
    cost_usd: Decimal = Decimal("0")
    awaiting_approval: bool = False


def addressed_review_findings(ctx: ExecutionContext) -> list[dict]:
    """The review findings the fix round acted on: not a row left for the operator, declined or needing input."""
    unfixed = {d.get("ref") for d in ctx.address_decisions if d.get("status") in ("declined", "needs_input")}
    return [
        f
        for f in ctx.addressed_review_findings
        if not f.get("needs_assessment") and str(f.get("ref") or "") not in unfixed
    ]


async def write_step_handoff(ctx: ExecutionContext, spec: HandoffSpec) -> StepResult:
    """Write both DB and file handoffs, send notification, return StepResult."""
    addressed_review = addressed_review_findings(ctx)
    pre_push = ctx.pre_push_review.addressed if ctx.pre_push_review is not None else []
    addressed_findings = [*ctx.addressed_external_findings, *addressed_review, *pre_push]
    agent_handoff = AgentHandoff(
        role=spec.role,
        phase=spec.phase,
        summary=spec.agent_summary or spec.summary,
        next_action=spec.next_action,
        needs_human=spec.needs_human,
        human_message=spec.human_message or "",
        pr_number=ctx.pr_number,
        branch_name=ctx.branch_name,
        addressed_findings=addressed_findings,
    )

    if ctx.task_run_id:
        try:
            await write_handoff(ctx.task_run_id, agent_handoff)
        except (OSError, RuntimeError, SQLAlchemyError):
            log.warning("step.handoff.db_failed", exc_info=True)

    dashboard_handoff = DashboardHandoff(
        source=spec.role,
        status="awaiting_action",
        issue=ctx.issue_number,
        pr_number=ctx.pr_number,
        branch=ctx.branch_name,
        summary=spec.summary,
        details={
            "next_action": spec.next_action,
            "cost_usd": str(ctx.own_cost_usd),
            **({"addressed_findings": addressed_findings} if addressed_findings else {}),
            **({"diff_size_warning": ctx.diff_size_warning} if ctx.diff_size_warning else {}),
        },
        next_actions=list(spec.actions),
    )

    try:
        write_handoff_file(ctx.project_dir, dashboard_handoff)
    except (OSError, ValueError):
        log.warning("step.handoff.file_failed", exc_info=True)

    # An approval pause is announced by WorkflowEngine._handle_step_approval on every channel, with this step's
    # notification message (handed over on the StepResult): a notice of its own here rang the desktop (and Slack,
    # email, webhook) twice (#1663).
    if not spec.awaiting_approval:
        notify(
            ctx.config.notification,
            "SOVA",
            f"{ctx.project_dir.name} | {spec.notification_message}",
            kind=NotificationKind.NEEDS_HUMAN if spec.needs_human else NotificationKind.INFO,
            subtitle=spec.notification_subtitle,
            group=ctx.notification_group,
            **ctx.notification_item,
        )

    return StepResult(
        success=True,
        summary=spec.result_summary,
        cost_usd=spec.cost_usd,
        awaiting_approval=spec.awaiting_approval,
        notification_message=spec.notification_message if spec.awaiting_approval else None,
    )
