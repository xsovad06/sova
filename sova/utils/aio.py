"""asyncio helpers shared across layers."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Coroutine
from typing import Any

from sova.utils.logging import get_logger

log = get_logger(component="utils.aio")


async def uninterrupted[T](work: Coroutine[Any, Any, T]) -> T:
    """Await *work* to its end even when cancelled meanwhile, then raise the cancellation.

    A cancelled caller never sees the outcome: an exception is logged here, and a failure *work* returns as a value is
    for *work* itself to log.
    """
    task = asyncio.ensure_future(work)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        while not task.done():
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.wait([task])
        if not task.cancelled() and (error := task.exception()) is not None:
            log.warning("aio.uninterrupted_failed", exc_info=error)
        raise
