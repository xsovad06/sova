"""Retry an async call with jittered exponential backoff.

One retry implementation for transient failures (a locked database, a rate-limited API, a timed-out call), so
each caller states what it retries and how often instead of hand-writing the loop. A bounded loop that re-prompts
an LLM with the previous attempt's error is not a retry of the same call and does not belong here.
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable
from typing import TypeVar

T = TypeVar("T")

ExceptionTypes = type[BaseException] | tuple[type[BaseException], ...]


def backoff_delay(attempt: int, base_delay: float, *, max_delay: float | None = None) -> float:
    """The wait before retrying after failed *attempt* (1-based): ``base_delay * 2 ** (attempt - 1)``, capped at
    *max_delay*, then jittered to between half and all of it (equal jitter), so concurrent callers spread out
    while every wait still grows."""
    delay = base_delay * 2 ** (attempt - 1)
    if max_delay is not None:
        delay = min(delay, max_delay)
    return delay / 2 + random.uniform(0, delay / 2)  # NOSONAR(S2245) backoff jitter, not a security value


async def retry_async(
    fn: Callable[[], Awaitable[T]],
    *,
    attempts: int,
    base_delay: float,
    retry_on: ExceptionTypes,
    retry_if: Callable[[BaseException], bool] | None = None,
    on_retry: Callable[[int, BaseException, float], None] | None = None,
    max_delay: float | None = None,
) -> T:
    """Await ``fn()`` up to *attempts* times, waiting :func:`backoff_delay` between tries, and return its result.

    Only an exception of *retry_on* for which *retry_if* (when given) is true is retried; any other exception,
    and the last attempt's, propagates unchanged, so the caller keeps its own failure policy. *on_retry* is
    called inside the ``except`` block before each wait with the failed attempt's number (1-based), its
    exception and the delay, so it can log with ``exc_info=True``. A *base_delay* of 0 retries at once.
    """
    if attempts < 1:
        raise ValueError(f"attempts must be at least 1, got {attempts}")
    for attempt in range(1, attempts + 1):
        try:
            return await fn()
        except retry_on as exc:
            if attempt == attempts or (retry_if is not None and not retry_if(exc)):
                raise
            delay = backoff_delay(attempt, base_delay, max_delay=max_delay) if base_delay > 0 else 0.0
            if on_retry is not None:
                on_retry(attempt, exc, delay)
        if delay:
            await asyncio.sleep(delay)
    raise AssertionError("unreachable")  # pragma: no cover
