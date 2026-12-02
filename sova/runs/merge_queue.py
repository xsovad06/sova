"""Merge queue entries: the record a finished merge-role run leaves for the merge queue monitor to follow.

A run whose PR landed in GitHub's merge queue instead of merging writes one ``MergeQueueEntry``; the
dashboard's ``MergeQueueMonitor`` polls the queued entries until each PR merges or leaves the queue.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy.exc import SQLAlchemyError

from sova.db.session import get_session
from sova.utils.logging import get_logger

log = get_logger(component="runs.merge_queue")


async def create_merge_queue_entry(
    *,
    pr_number: int,
    repo: str,
    project_dir: Path,
    issue_number: str | None = None,
    task_run_id: int | None = None,
    github_user: str = "",
    branch_name: str = "",
) -> int | None:
    """Insert a MergeQueueEntry. Returns the entry ID, or None on duplicate."""
    from sqlalchemy import select

    from sova.db.models import MergeQueueEntry

    try:
        async with await get_session(project_dir=project_dir) as session:
            async with session.begin():
                existing = await session.execute(
                    select(MergeQueueEntry).where(
                        MergeQueueEntry.pr_number == pr_number,
                        MergeQueueEntry.repo == repo,
                        MergeQueueEntry.status == "queued",
                    )
                )
                if existing.scalars().first() is not None:
                    log.info("merge_queue.entry_exists", pr=pr_number, repo=repo)
                    return None

                entry = MergeQueueEntry(
                    pr_number=pr_number,
                    repo=repo,
                    issue_number=str(issue_number) if issue_number else None,
                    project_dir=str(project_dir),
                    enqueued_at=datetime.now(timezone.utc),
                    task_run_id=task_run_id,
                    github_user=github_user,
                    branch_name=branch_name,
                )
                session.add(entry)
                await session.flush()
                entry_id = entry.id

        log.info("merge_queue.entry_created", entry_id=entry_id, pr=pr_number, repo=repo)
        return entry_id
    except (OSError, RuntimeError, SQLAlchemyError):
        log.warning("merge_queue.create_failed", pr=pr_number, repo=repo, exc_info=True)
        return None
