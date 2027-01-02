"""Once-a-day upkeep the server runs for each project from its periodic loop (``app._periodic_recovery_loop``).

The daily SQLite backup, whose last-run time is its newest file's mtime and so survives a restart, and the three
retention cleanups, which also run at startup and keep their 24-hour clock in memory. A failure is logged, leaves the
clock where it was and is retried on the next pass; it never stops the loop or the other projects.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

from sova.config.models import ProjectConfig
from sova.core.output import cleanup_old_output
from sova.db.backup import run_daily_backup
from sova.monitoring.writer import cleanup_old_resources
from sova.utils.logging import get_logger
from sova.work.feed import get_feed_service

log = get_logger(component="dashboard.maintenance")

RETENTION_INTERVAL_SECONDS = 24 * 60 * 60

# Resolved project directory -> monotonic time its retention cleanups last completed in this process.
_last_retention: dict[str, float] = {}


def reset_retention_clock() -> None:
    """Forget every project's retention clock (a test helper: the dict is process-wide state)."""
    _last_retention.clear()


def _key(project_dir: Path) -> str:
    return str(project_dir.resolve())


async def run_retention_cleanups(project_dir: Path, config: ProjectConfig, *, seed_feed_counter: bool = False) -> bool:
    """Prune old agent output, activity feed events and resource samples; True when all three succeeded.

    Every one is attempted, and the 24-hour clock advances only when none failed, so a failed prune is retried on the
    next pass rather than a day later. *seed_feed_counter* (startup only) seeds the feed's id counter right after the
    feed prune.
    """
    output = await cleanup_old_output(project_dir, config.output.retention_days)
    events = await get_feed_service().prune_old_events(
        retention_days=config.feed.retention_days, project_dir=project_dir
    )
    if seed_feed_counter:
        await get_feed_service().init_counter(project_dir)
    results = [output, events, await cleanup_old_resources(project_dir)]
    if any(result is None for result in results):
        return False
    _last_retention[_key(project_dir)] = time.monotonic()
    return True


def _retention_due(project_dir: Path) -> bool:
    """True when the cleanups have not completed in this process yet, or did so a day or more ago."""
    last = _last_retention.get(_key(project_dir))
    return last is None or time.monotonic() - last >= RETENTION_INTERVAL_SECONDS


async def run_daily_upkeep(project_dir: Path, config: ProjectConfig) -> bool:
    """One periodic pass for *project_dir*: back up its database and prune old rows, each when a day is due.

    False when either failed (logged).
    """
    backed_up = False
    try:
        await run_daily_backup(project_dir, config.server.db_backup_generations)
        backed_up = True
    except asyncio.CancelledError:
        raise
    except Exception:  # noqa: BLE001 (a disk-full or locked backup must not stop retention or the other projects)
        log.warning("daily_backup.failed", project=str(project_dir), exc_info=True)

    if not _retention_due(project_dir):
        return backed_up
    try:
        completed = await run_retention_cleanups(project_dir, config)
    except asyncio.CancelledError:
        raise
    except Exception:  # noqa: BLE001 (a failed prune is retried on the next pass and is never fatal to the loop)
        log.warning("daily_retention.failed", project=str(project_dir), exc_info=True)
        return False
    if completed:
        log.info("daily_retention.done", project=str(project_dir))
    else:
        log.warning("daily_retention.incomplete", project=str(project_dir))
    return backed_up and completed
