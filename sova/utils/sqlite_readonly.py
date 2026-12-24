"""Read-only access to another project's SQLite database that leaves no worker thread behind."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable
from contextlib import asynccontextmanager
from pathlib import Path

import aiosqlite

from sova.utils.logging import get_logger

log = get_logger(component="utils.sqlite_readonly")


async def _complete_despite_cancellation(awaitable: Awaitable[object]) -> None:
    """Await *awaitable* to the end even when this task is cancelled meanwhile, then re-raise the cancellation.

    Its own failure propagates as usual, except after a cancellation, which it never replaces. A second
    cancellation (an inner ``wait_for`` and an outer timeout both firing) does not cut the wait short:
    ``asyncio.wait()`` never cancels what it waits on, where ``gather()`` would.
    """
    task = asyncio.ensure_future(awaitable)
    cancelled: asyncio.CancelledError | None = None
    while not task.done():
        try:
            await asyncio.wait({task})
        # Held, not swallowed: re-raised below once the awaitable has finished.
        except asyncio.CancelledError as exc:  # NOSONAR(S7497)
            if cancelled is None:
                cancelled = exc
    if cancelled is not None:
        if not task.cancelled():
            task.exception()  # retrieved, so a failure replaced by the cancellation is not logged as unretrieved
        raise cancelled
    await task


async def _close_and_join(db: aiosqlite.Connection, *, db_path: Path, join_worker: bool) -> None:
    """Close *db* and, when *join_worker*, wait for its worker thread to exit. *db_path* names it in the log."""
    await db.close()
    if not join_worker:
        return
    # After a failed open, close() is a no-op and aiosqlite has already stopped the worker without awaiting it.
    # A second stop() would never resolve, so join the thread, off the loop it still has to post to.
    # Up to aiosqlite 0.21 the connection is that thread; 0.22 keeps it in the private ``_thread``. A release with
    # neither loses the wait, which is logged apart from a failed close.
    try:
        await asyncio.to_thread(getattr(db, "_thread", db).join)
    except Exception:  # noqa: BLE001 (a failed join must not replace the error or cancellation in flight)
        log.warning("sqlite_readonly.worker_join_failed", db_path=str(db_path), exc_info=True)


@asynccontextmanager
async def read_only_db(db_path: Path, *, lock_wait_seconds: float = 5) -> AsyncIterator[aiosqlite.Connection]:
    """Open *db_path* read-only, and close its raw connection and worker thread under cancellation too.

    A caller's timeout can cancel it at any await. Cancelled inside ``aiosqlite.connect()``, the worker thread
    still opens a raw connection nobody closes; cancelled inside ``close()``, the thread outlives the event loop
    and fails posting its result to it. Both the open and the close therefore run to the end before the
    cancellation propagates, so a caller's timeout can be late by as long as the worker needs. A failed open waits
    for the worker thread too (#1708). *lock_wait_seconds* is how long SQLite waits for a lock.
    """
    db = aiosqlite.connect(f"{db_path.as_uri()}?mode=ro", uri=True, timeout=lock_wait_seconds)
    opened = False
    try:
        await _complete_despite_cancellation(db)
        opened = True
        yield db
    finally:
        try:
            # A successful close() has already awaited the worker's last post, so only a failed open needs the join.
            await _complete_despite_cancellation(_close_and_join(db, db_path=db_path, join_worker=not opened))
        except Exception:  # noqa: BLE001 (a failed close must not replace the error or cancellation in flight)
            log.debug("sqlite_readonly.close_failed", db_path=str(db_path), exc_info=True)
