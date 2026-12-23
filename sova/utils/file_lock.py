"""A machine-wide advisory lock for async code.

Allowed imports: stdlib only.
"""

from __future__ import annotations

import asyncio
import fcntl
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TextIO

_POLL_SECONDS = 0.05


class LockUnavailableError(OSError):
    """The lock file could not be opened or locked, or another holder kept it past the timeout."""


class LockTimeoutError(LockUnavailableError):
    """Another holder kept the lock past the timeout."""


def _open_lock_file(path: Path) -> TextIO:
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.open("a", encoding="utf-8")


@asynccontextmanager
async def file_lock(path: Path, *, timeout: float) -> AsyncIterator[None]:  # NOSONAR (bounds the wait, not the body)
    """Hold an exclusive ``flock`` on *path*, across processes and between tasks of one process.

    Polls without blocking, so a waiter never stalls the event loop and can be cancelled.
    """
    deadline = time.monotonic() + timeout
    try:
        handle = _open_lock_file(path)
    except OSError as exc:
        raise LockUnavailableError(f"cannot open lock file {path}: {exc}") from exc
    with handle:  # closing releases the lock
        while True:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise LockTimeoutError(f"timed out waiting for {path}") from None
                await asyncio.sleep(_POLL_SECONDS)
            except OSError as exc:
                raise LockUnavailableError(f"cannot lock {path}: {exc}") from exc
        yield
