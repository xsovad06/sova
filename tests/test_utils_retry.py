"""Tests for sova.utils.retry: the shared jittered exponential backoff."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from sova.utils.retry import backoff_delay, retry_async

_SLEEP = "sova.utils.retry.asyncio.sleep"


class TestBackoffDelay:
    @pytest.mark.parametrize(("attempt", "low", "high"), [(1, 0.5, 1.0), (2, 1.0, 2.0), (3, 2.0, 4.0)])
    def test_doubles_per_attempt_with_equal_jitter(self, attempt: int, low: float, high: float) -> None:
        for _ in range(50):
            assert low <= backoff_delay(attempt, 1.0) <= high

    def test_max_delay_caps_before_jitter(self) -> None:
        for _ in range(50):
            assert 1.5 <= backoff_delay(10, 1.0, max_delay=3.0) <= 3.0

    def test_jitter_varies_the_delay(self) -> None:
        assert len({backoff_delay(1, 1.0) for _ in range(20)}) > 1


class TestRetryAsync:
    async def test_returns_the_first_success_without_waiting(self) -> None:
        fn = AsyncMock(return_value="ok")
        with patch(_SLEEP, new_callable=AsyncMock) as sleep:
            assert await retry_async(fn, attempts=3, base_delay=1.0, retry_on=OSError) == "ok"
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

    async def test_the_last_attempts_exception_propagates_unchanged(self) -> None:
        last = OSError("still locked")
        fn = AsyncMock(side_effect=[OSError("locked"), last])
        with patch(_SLEEP, new_callable=AsyncMock), pytest.raises(OSError) as info:
            await retry_async(fn, attempts=2, base_delay=1.0, retry_on=OSError)
        assert info.value is last

    async def test_an_unlisted_exception_is_not_retried(self) -> None:
        fn = AsyncMock(side_effect=ValueError("bad input"))
        with patch(_SLEEP, new_callable=AsyncMock) as sleep, pytest.raises(ValueError, match="bad input"):
            await retry_async(fn, attempts=3, base_delay=1.0, retry_on=(OSError, TimeoutError))
        fn.assert_awaited_once()
        sleep.assert_not_awaited()

    async def test_retry_if_false_stops_at_once(self) -> None:
        fn = AsyncMock(side_effect=OSError("permanent"))
        with patch(_SLEEP, new_callable=AsyncMock), pytest.raises(OSError, match="permanent"):
            await retry_async(fn, attempts=3, base_delay=1.0, retry_on=OSError, retry_if=lambda e: "locked" in str(e))
        fn.assert_awaited_once()

    async def test_on_retry_sees_each_failed_attempt_but_not_the_last(self) -> None:
        seen: list[tuple[int, str, float]] = []
        fn = AsyncMock(side_effect=[OSError("a"), OSError("b"), OSError("c")])
        with patch(_SLEEP, new_callable=AsyncMock), pytest.raises(OSError, match="c"):
            await retry_async(
                fn,
                attempts=3,
                base_delay=1.0,
                retry_on=OSError,
                on_retry=lambda n, exc, delay: seen.append((n, str(exc), delay)),
            )
        assert [(n, msg) for n, msg, _ in seen] == [(1, "a"), (2, "b")]
        assert all(delay > 0 for _, _, delay in seen)

    async def test_zero_base_delay_retries_without_sleeping(self) -> None:
        fn = AsyncMock(side_effect=[OSError("locked"), "ok"])
        with patch(_SLEEP, new_callable=AsyncMock) as sleep:
            assert await retry_async(fn, attempts=2, base_delay=0, retry_on=OSError) == "ok"
        sleep.assert_not_awaited()

    async def test_one_attempt_never_retries(self) -> None:
        fn = AsyncMock(side_effect=OSError("locked"))
        with pytest.raises(OSError):
            await retry_async(fn, attempts=1, base_delay=1.0, retry_on=OSError)
        fn.assert_awaited_once()

    async def test_rejects_fewer_than_one_attempt(self) -> None:
        with pytest.raises(ValueError, match="attempts"):
            await retry_async(AsyncMock(), attempts=0, base_delay=1.0, retry_on=OSError)
