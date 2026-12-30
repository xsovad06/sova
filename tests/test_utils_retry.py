"""Tests for sova.utils.retry: the shared jittered exponential backoff."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from sova.utils.retry import backoff_delay, retry_async

_SLEEP = "sova.utils.retry.asyncio.sleep"


class TestBackoffDelay:
    def test_max_delay_caps_before_jitter(self) -> None:
        for _ in range(50):
            assert 1.5 <= backoff_delay(10, 1.0, max_delay=3.0) <= 3.0


class TestRetryAsync:
    async def test_an_unlisted_exception_is_not_retried(self) -> None:
        fn = AsyncMock(side_effect=ValueError("bad input"))
        with patch(_SLEEP, new_callable=AsyncMock) as sleep, pytest.raises(ValueError, match="bad input"):
            await retry_async(fn, attempts=3, base_delay=1.0, retry_on=(OSError, TimeoutError))
        fn.assert_awaited_once()
        sleep.assert_not_awaited()

    async def test_retries_a_listed_exception_then_succeeds(self) -> None:
        fn = AsyncMock(side_effect=[OSError("locked"), OSError("locked"), "ok"])
        with patch(_SLEEP, new_callable=AsyncMock) as sleep:
            assert await retry_async(fn, attempts=3, base_delay=1.0, retry_on=OSError) == "ok"
        assert fn.await_count == 3
        delays = [call.args[0] for call in sleep.await_args_list]
        assert 0.5 <= delays[0] <= 1.0
        assert 1.0 <= delays[1] <= 2.0

    async def test_retry_if_false_stops_at_once(self) -> None:
        fn = AsyncMock(side_effect=OSError("permanent"))
        with patch(_SLEEP, new_callable=AsyncMock), pytest.raises(OSError, match="permanent"):
            await retry_async(fn, attempts=3, base_delay=1.0, retry_on=OSError, retry_if=lambda e: "locked" in str(e))
        fn.assert_awaited_once()

    async def test_rejects_fewer_than_one_attempt(self) -> None:
        with pytest.raises(ValueError, match="attempts"):
            await retry_async(AsyncMock(), attempts=0, base_delay=1.0, retry_on=OSError)
