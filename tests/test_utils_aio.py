"""Tests for sova.utils.aio: awaiting work to its end despite a cancellation."""

from __future__ import annotations

import asyncio

import pytest
from structlog.testing import capture_logs

from sova.utils.aio import uninterrupted


class TestUninterrupted:
    async def test_returns_the_result_and_raises_the_error_of_the_work(self) -> None:
        async def work(error: Exception | None) -> str:
            if error is not None:
                raise error
            return "done"

        with capture_logs() as logs:
            assert await uninterrupted(work(None)) == "done"
            failing = uninterrupted(work(ValueError("broken")))
            with pytest.raises(ValueError, match="broken"):
                await failing

        assert logs == []

    @pytest.mark.parametrize("error", [None, ValueError("broken")], ids=["succeeds", "fails"])
    async def test_a_cancelled_caller_waits_and_an_error_is_logged(self, error: Exception | None) -> None:
        started, finish = asyncio.Event(), asyncio.Event()
        finished = False

        async def work() -> None:
            nonlocal finished
            started.set()
            await finish.wait()
            finished = True
            if error is not None:
                raise error

        caller = asyncio.create_task(uninterrupted(work()))
        await started.wait()
        with capture_logs() as logs:
            for _ in range(2):
                caller.cancel()
                await asyncio.sleep(0)
            assert not caller.done()
            finish.set()
            with pytest.raises(asyncio.CancelledError):
                await caller

        assert finished
        assert [(entry["event"], entry["exc_info"]) for entry in logs] == (
            [("aio.uninterrupted_failed", error)] if error is not None else []
        )

    async def test_work_that_is_cancelled_itself_logs_nothing(self) -> None:
        async def work() -> None:
            raise asyncio.CancelledError

        cancelled = uninterrupted(work())
        with capture_logs() as logs, pytest.raises(asyncio.CancelledError):
            await cancelled

        assert logs == []
