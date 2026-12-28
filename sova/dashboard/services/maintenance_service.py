"""Once-a-day upkeep the server runs for each project from its periodic loop (``app._periodic_recovery_loop``).

Two jobs, each at most once a day per project: the daily SQLite backup (``sova.db.backup.run_daily_backup``,
whose last-run time is its newest backup file's mtime, so it survives a restart) and the three retention cleanups
(agent output, activity feed events, resource samples), which also run at startup, so their 24-hour clock is kept
in memory with a monotonic timer and a restart starts it over. A failure (a raised error, or a cleanup helper
returning None) is logged, leaves the clock where it was, and is retried on the next pass; it never stops the loop
or the other projects.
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
    """Prune old agent output, activity feed events and resource samples, in the order startup always ran them.

    *seed_feed_counter* (startup only) seeds the feed's id counter between the feed prune and the resource prune,
    the position ``init_counter`` always had there.

    Each helper returns None when it failed (logged by the helper), and every one is still attempted. The 24-hour
    clock advances only when all three succeeded, so a failed prune is retried on the next pass rather than a day
    later. True when all three succeeded.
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
