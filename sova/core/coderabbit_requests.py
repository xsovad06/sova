"""CodeRabbit review requests that wait for a free review slot.

A run stores its request here and goes on: neither the pull request nor the run waits for CodeRabbit. The server's
``ReviewRequestLoop`` (``sova/supervisor/review_requests.py``) posts the stored requests, one per free slot.

A request is a ``coderabbit_events`` row: ``REQUEST_PENDING`` until it is posted, ``REQUEST_POSTED`` after, when it
counts as a used slot until the review arrives.
"""

from __future__ import annotations

import os
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import delete, or_, select, update
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from sova.config.models import ProjectConfig
from sova.db.models import CodeRabbitEvent
from sova.db.session import get_session
from sova.utils.logging import get_logger

log = get_logger(component="core.coderabbit_requests")

REVIEW_COMMENT = "@coderabbitai review"

REQUEST_PENDING = "request_pending"
REQUEST_POSTED = "request_posted"

LOOP_INTERVAL_SECONDS = 60
# Five intervals leave room for a cycle that waits on GitHub.
_HEARTBEAT_MAX_AGE_SECONDS = 5 * LOOP_INTERVAL_SECONDS


def heartbeat_path(project_dir: Path | str) -> Path:
    """The file this process's request loop touches. One per process, so stopping one server hides no other."""
    return Path(project_dir) / ".claude" / "agent-control" / f"review-requests.{os.getpid()}.heartbeat"


def request_loop_alive(project_dir: Path | str) -> bool:
    """Whether a server is posting this project's requests. Runs are other processes, so the files are all they see."""
    try:
        files = list(heartbeat_path(project_dir).parent.glob("review-requests.*.heartbeat"))
    except OSError:
        return False
    return any(heartbeat_fresh(path) for path in files)


def heartbeat_fresh(path: Path) -> bool:
    """Whether the heartbeat file at *path* is recent enough to count."""
    try:
        return time.time() - path.stat().st_mtime <= _HEARTBEAT_MAX_AGE_SECONDS
    except OSError:
        return False


def _pending_id(pr_number: int) -> str:
    """The pending row's ``review_id``. One per PR, so the table's unique constraint allows one pending request."""
    return f"request-{pr_number}"


async def queue_review_request(config: ProjectConfig, pr_number: int, *, project_dir: Path) -> bool:
    """Store a request for the server to post when a slot is free. Never raises.

    False means nothing was stored (the quota is off, no server loop serves the project, or the write failed), and
    the caller posts the comment itself.
    """
    if not config.coderabbit_quota.enabled or not request_loop_alive(project_dir):
        return False
    try:
        async with await get_session(project_dir=project_dir) as session, session.begin():
            session.add(
                CodeRabbitEvent(
                    pr_number=pr_number,
                    event_type=REQUEST_PENDING,
                    review_id=_pending_id(pr_number),
                    recorded_at=datetime.now(timezone.utc),
                    project_slug=config.github_repo,
                )
            )
    except IntegrityError:
        log.debug("review_request.already_pending", pr=pr_number)
        return True
    except (OSError, RuntimeError, SQLAlchemyError):
        log.warning("review_request.queue_failed", pr=pr_number, exc_info=True)
        return False
    log.info("review_request.queued", pr=pr_number)
    return True


async def forget_request(config: ProjectConfig, pr_number: int, *, project_dir: Path) -> None:
    """Drop the PR's waiting request after its comment was posted directly. Never raises."""
    if not config.coderabbit_quota.enabled:
        return
    try:
        async with await get_session(project_dir=project_dir) as session, session.begin():
            await drop_request(session, pr_number, config.github_repo)
    except (OSError, RuntimeError, SQLAlchemyError):
        log.warning("review_request.forget_failed", pr=pr_number, exc_info=True)


async def review_request_queued_at(config: ProjectConfig, pr_number: int, *, project_dir: Path) -> datetime | None:
    """When the PR's waiting request was stored. None when none waits or it cannot be read: wait for the review."""
    if not config.coderabbit_quota.enabled:
        return None
    try:
        async with await get_session(project_dir=project_dir) as session:
            queued_at = await session.scalar(
                select(CodeRabbitEvent.recorded_at).where(*_is_pending_request(pr_number, config.github_repo))
            )
    except (OSError, RuntimeError, SQLAlchemyError):
        log.warning("review_request.read_failed", pr=pr_number, exc_info=True)
        return None
    return _as_utc(queued_at) if queued_at is not None else None


async def queue_after_refusal(config: ProjectConfig, pr_number: int, *, project_dir: Path) -> bool:
    """Queue a new request unless one waits, or the quota window still holds one or a review. Safe on every poll.

    The refusal's own date is no guide: CodeRabbit edits one comment per PR, so it keeps the date the PR was opened.
    False means a request is still owed: call again.
    """
    window_start = datetime.now(timezone.utc) - timedelta(minutes=config.coderabbit_quota.window_minutes)
    try:
        async with await get_session(project_dir=project_dir) as session:
            recent = await session.scalar(
                select(CodeRabbitEvent.id)
                .where(
                    CodeRabbitEvent.pr_number == pr_number,
                    CodeRabbitEvent.project_slug == config.github_repo,
                    or_(CodeRabbitEvent.event_type == REQUEST_PENDING, CodeRabbitEvent.recorded_at > window_start),
                )
                .limit(1)
            )
    except (OSError, RuntimeError, SQLAlchemyError):
        log.warning("review_request.read_failed", pr=pr_number, exc_info=True)
        return False
    if recent is not None:
        return True
    return await queue_review_request(config, pr_number, project_dir=project_dir)


def _as_utc(value: datetime) -> datetime:
    return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)


async def pending_requests(session: AsyncSession, project_slug: str) -> list[int]:
    """The PR numbers whose request waits for a slot, oldest request first."""
    rows = await session.scalars(
        select(CodeRabbitEvent.pr_number)
        .where(CodeRabbitEvent.event_type == REQUEST_PENDING, CodeRabbitEvent.project_slug == project_slug)
        .order_by(CodeRabbitEvent.recorded_at, CodeRabbitEvent.id)
    )
    return list(rows)


async def claim_request(session: AsyncSession, pr_number: int, project_slug: str) -> tuple[str, datetime] | None:
    """Mark the PR's pending request as posted. Returns the claim's id and queue time, or None when it was taken.

    One conditional UPDATE, committed by the caller before the comment is posted, so two servers on one project
    never post the same request twice.
    """
    queued_at = await session.scalar(
        select(CodeRabbitEvent.recorded_at).where(*_is_pending_request(pr_number, project_slug))
    )
    if queued_at is None:
        return None
    claim_id = f"{_pending_id(pr_number)}-{uuid.uuid4().hex}"
    result = await session.execute(
        update(CodeRabbitEvent)
        .where(*_is_pending_request(pr_number, project_slug))
        .values(event_type=REQUEST_POSTED, review_id=claim_id, recorded_at=datetime.now(timezone.utc))
    )
    return (claim_id, _as_utc(queued_at)) if result.rowcount == 1 else None


async def release_claim(
    session: AsyncSession, claim_id: str, pr_number: int, queued_at: datetime, project_slug: str
) -> None:
    """Put a claimed request that was never posted back at its place in the queue."""
    # A request stored for the PR since the claim would collide with this one, which is older.
    await drop_request(session, pr_number, project_slug)
    await session.execute(
        update(CodeRabbitEvent)
        .where(CodeRabbitEvent.review_id == claim_id, CodeRabbitEvent.project_slug == project_slug)
        .values(event_type=REQUEST_PENDING, review_id=_pending_id(pr_number), recorded_at=queued_at)
    )


async def discard_claim(session: AsyncSession, claim_id: str, project_slug: str) -> None:
    """Forget a claimed request that will not be retried, so it does not count as a used slot."""
    await session.execute(
        delete(CodeRabbitEvent).where(
            CodeRabbitEvent.review_id == claim_id, CodeRabbitEvent.project_slug == project_slug
        )
    )


async def drop_all_requests(session: AsyncSession, project_slug: str) -> None:
    """Delete every pending request of the project."""
    await session.execute(
        delete(CodeRabbitEvent).where(
            CodeRabbitEvent.event_type == REQUEST_PENDING, CodeRabbitEvent.project_slug == project_slug
        )
    )


async def drop_request(session: AsyncSession, pr_number: int, project_slug: str) -> None:
    """Delete the PR's pending request."""
    await session.execute(delete(CodeRabbitEvent).where(*_is_pending_request(pr_number, project_slug)))


def _is_pending_request(pr_number: int, project_slug: str) -> tuple:
    return (CodeRabbitEvent.review_id == _pending_id(pr_number), CodeRabbitEvent.project_slug == project_slug)
