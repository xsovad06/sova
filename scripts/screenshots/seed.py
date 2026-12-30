"""Fill the demo project's database: settings, runs, steps, costs and one handoff, all from ``demo_data.py``.

Runs inside the demo's own environment (``capture.py`` sets HOME and PATH), through SOVA's models and settings code,
so a schema change fails here instead of drawing a wrong picture. Refuses to run without that environment.
"""

from __future__ import annotations

import asyncio
import os
import sys
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import demo_data

from sova.config.registry import register_project
from sova.db.models import CostRecord, FailureRecord, StepExecution, TaskRun
from sova.db.session import get_session
from sova.ipc.handoff import DashboardHandoff, HandoffAction, write_handoff_file
from sova.settings.store import update_config

_MODELS = {"developer": "claude-sonnet-5-6", "reviewer": "claude-opus-5-6"}
_FINISHED_STEPS = {
    "developer": ("develop", "validate", "review", "push", "create_pr", "monitor_ci"),
    "reviewer": ("review",),
    "researcher": ("research", "spec"),
}


async def _save_settings(project: Path) -> None:
    for key, value in demo_data.SETTINGS.items():
        result = await update_config(project, key=key, value=value)
        if "error" in result:
            raise SystemExit(f"Setting {key} was refused: {result['error']}")


def _started_at(run: demo_data.Run, now: datetime, midnight: datetime) -> datetime:
    """When *run* started; a finished run meant for today stays after *midnight* on an early morning capture."""
    started = now - run.started
    if run.status == "running" or run.started > timedelta(hours=12):
        return started
    return max(started, midnight + (now - midnight) / 4)


def _steps(run: demo_data.Run, started: datetime, ended: datetime | None) -> list[StepExecution]:
    names = run.done_steps or (_FINISHED_STEPS.get(run.role, ()) if run.status == "done" else ())
    span = ((ended or started + timedelta(minutes=2)) - started) / max(len(names), 1)
    steps = [
        StepExecution(
            step_name=name,
            status="done",
            duration_ms=int(span.total_seconds() * 1000),
            started_at=started + span * index,
            ended_at=started + span * (index + 1),
        )
        for index, name in enumerate(names)
    ]
    if run.step:
        last = steps[-1].ended_at if steps else started
        status = "in_progress" if run.status == "running" else "failed"
        steps.append(StepExecution(step_name=run.step, status=status, started_at=last, ended_at=ended))
    return steps


def _task_run(run: demo_data.Run, now: datetime, midnight: datetime, pid: int | None = None) -> TaskRun:
    started = _started_at(run, now, midnight)
    live = run.status == "running"
    ended = None if live else min(started + timedelta(minutes=run.minutes), now - timedelta(minutes=1))
    cost = Decimal(str(run.cost))
    row = TaskRun(
        issue_number=str(run.issue),
        role=run.role,
        status=run.status,
        current_step=run.step,
        branch_name={pr.issue: pr.branch for pr in demo_data.OPEN_PRS}.get(run.issue, f"feat/issue-{run.issue}"),
        pr_number=run.pr,
        pid=pid,
        total_cost_usd=cost,
        error_message=run.error or None,
        project_slug=demo_data.REPO,
        started_at=started,
        ended_at=ended,
    )
    row.step_executions = _steps(run, started, ended)
    row.cost_records = [
        CostRecord(
            phase=run.step or run.role,
            issue=str(run.issue),
            model=_MODELS.get(run.role, "claude-haiku-5-5"),
            input_tokens=int(run.cost * 21_000),
            output_tokens=int(run.cost * 9_000),
            cost_usd=cost,
            recorded_at=ended or now,
        )
    ]
    if run.failure:
        row.failure_records = [
            FailureRecord(step_name=run.step or "", failure_type=run.failure, message=run.error, created_at=ended)
        ]
    return row


def _spec_handoff(project: Path, now: datetime) -> None:
    actions = [
        HandoffAction(id="approve-spec", label="Approve Spec", style="approve", mode="agent"),
        HandoffAction(id="reject-spec", label="Reject", style="danger", mode="agent"),
    ]
    write_handoff_file(
        project,
        DashboardHandoff(
            source="researcher",
            status="awaiting_action",
            issue="194",
            summary="Spec for #194 needs review: should the export include refunded orders?",
            created_at=demo_data.iso(now - timedelta(minutes=34)),
            next_actions=actions,
        ),
    )


async def seed(project: Path, agent_pids: list[int]) -> None:
    """*agent_pids* are the processes standing in for the live runs, one each."""
    now = datetime.now(timezone.utc)
    midnight = datetime.now().astimezone().replace(hour=0, minute=0, second=0, microsecond=0).astimezone(timezone.utc)
    await _save_settings(project)
    rows = [_task_run(run, now, midnight) for run in demo_data.finished_runs()]
    rows += [_task_run(run, now, midnight, pid) for run, pid in zip(demo_data.live_runs(), agent_pids, strict=True)]
    rows.sort(key=lambda row: row.started_at)
    async with await get_session(project_dir=project) as session:
        session.add_all(rows)
        await session.commit()
    _spec_handoff(project, now)
    register_project(project, demo_data.PROJECT_NAME)


if __name__ == "__main__":
    if os.environ.get("BOOKSHOP_DEMO") != "1":
        sys.exit("seed.py writes invented runs into a database: start it through capture.py, never by hand.")
    asyncio.run(seed(Path(sys.argv[1]), [int(pid) for pid in sys.argv[2:]]))
