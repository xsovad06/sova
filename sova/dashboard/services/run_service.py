"""Run service: the run-history read path, mostly re-exported from work_service.

Also owns the interrupted-runs banner query, which moved here from run management (``sova.runs.recovery``)
because it is a dashboard read of run history, not something a run does.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import TypedDict

from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError

from sova.dashboard.services.work_service import (
    _TERMINAL as _TERMINAL_STATUSES,
)
from sova.dashboard.services.work_service import (
    RunListEntry,
    get_run,
    get_run_status,
    get_run_steps,
    list_runs,
    mark_run_failed,
)
from sova.dashboard.services.work_service import (
    get_work_summary as get_run_summary,
)
from sova.db.models import TaskRun
from sova.db.session import get_session
from sova.utils.formatting import as_utc
from sova.utils.logging import get_logger

log = get_logger(component="dashboard.run_service")

__all__ = [
    "_TERMINAL_STATUSES",
    "DismissInterruptedResponse",
    "InterruptedRunsResponse",
    "get_interrupted_runs_and_total",
    "get_run",
    "get_run_status",
    "get_run_steps",
    "get_run_summary",
    "list_runs",
    "mark_run_failed",
]

# Window matching the banner's own copy ("interrupted when the dashboard was
# restarted"): bounds both queries so an old interrupted run cannot pin the
# banner open forever. Dismiss still only clears the ids currently displayed
# (at most `limit`), so a `total` above `limit` needs repeated clicks to clear.
_INTERRUPTED_RUN_WINDOW = timedelta(hours=24)


class InterruptedRunsResponse(TypedDict):
    """``GET /agents/interrupted``: the newest interrupted runs in the window and how many there are in all."""

    interrupted: list[RunListEntry]
    total: int


class DismissInterruptedResponse(TypedDict):
    """``POST /agents/interrupted/dismiss``: how many of the given runs were marked failed."""

    dismissed: int


async def get_interrupted_runs_and_total(
    limit: int = 5, since: datetime | None = None
) -> tuple[list[RunListEntry], int]:
    """Get task runs interrupted within `_INTERRUPTED_RUN_WINDOW`, plus the total count.

    The total (independent of `limit`) lets the banner distinguish "these are
    all of them" from "there are more than the five shown". Both queries run
    in one session since every poll of the banner needs both. ``since`` only
    narrows the window: both the runs and the total count from the later bound.
    """
    cutoff = datetime.now(timezone.utc) - _INTERRUPTED_RUN_WINDOW
    if since is not None:
        cutoff = max(cutoff, as_utc(since))
    try:
        async with await get_session() as session:
            async with session.begin():
                runs = await list_runs(session, status="interrupted", limit=limit, since_ended=cutoff)
                count_stmt = (
                    select(func.count())
                    .select_from(TaskRun)
                    .where(
                        TaskRun.status == "interrupted",
                        func.coalesce(TaskRun.ended_at, TaskRun.started_at) >= cutoff,
                    )
                )
                total = (await session.execute(count_stmt)).scalar_one()
                return runs, total
    except (OSError, RuntimeError, SQLAlchemyError):
        log.debug("interrupted_runs.query_failed", exc_info=True)
        return [], 0
