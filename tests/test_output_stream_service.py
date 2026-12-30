"""Tests for sova.runs.output_stream and SSE output endpoint."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from unittest.mock import AsyncMock, patch

import pytest

from sova.runs.output_stream import (
    OutputStreamService,
)
from tests.conftest import closing_stand_in

_T0 = datetime(2026, 11, 1, 12, 0, 0, tzinfo=timezone.utc)

# Unit tests for OutputStreamService


class TestOutputStreamService:
    def test_publish_to_wrong_run_does_not_deliver(self) -> None:
        svc = OutputStreamService()
        _sub_id, queue = svc.subscribe(run_id=1)
        svc.publish(2, "wrong run", _T0)
        assert queue.empty()

    def test_overflow_is_reported_once_to_the_subscriber_that_lost_a_line(self) -> None:
        svc = OutputStreamService()
        slow_id, _slow = svc.subscribe(run_id=1)
        fast_id, fast = svc.subscribe(run_id=1)
        for i in range(200):
            svc.publish(1, f"line {i}", _T0)
        fast.get_nowait()  # the fast reader keeps up; only the slow one is full
        assert not svc.take_overflow(1, slow_id)
        svc.publish(1, "one too many", _T0)
        assert svc.take_overflow(1, slow_id) is True
        assert svc.take_overflow(1, slow_id) is False, "reading the mark clears it"
        assert svc.take_overflow(1, fast_id) is False

    def test_unsubscribe_forgets_a_pending_overflow(self) -> None:
        svc = OutputStreamService()
        sub_id, _ = svc.subscribe(run_id=1)
        for i in range(201):
            svc.publish(1, f"line {i}", _T0)
        svc.unsubscribe(1, sub_id)
        assert not svc.take_overflow(1, sub_id)
        assert not svc._overflowed

    def test_has_subscribers(self) -> None:
        svc = OutputStreamService()
        assert not svc.has_subscribers(1)
        sub_id, _ = svc.subscribe(run_id=1)
        assert svc.has_subscribers(1)
        svc.unsubscribe(1, sub_id)
        assert not svc.has_subscribers(1)

    def test_unsubscribe_last_cleans_run_entry(self) -> None:
        svc = OutputStreamService()
        sub_id, _ = svc.subscribe(run_id=1)
        svc.unsubscribe(1, sub_id)
        assert 1 not in svc._subscribers


# Integration tests for SSE output endpoint


@pytest.mark.asyncio
async def test_output_stream_sends_connected_event(reset_db_rows) -> None:
    """SSE stream should emit 'connected' as the first event."""
    from sova.dashboard.routers.agents import stream_agent_output

    mock_request = AsyncMock()
    # Disconnect after first yield
    call_count = 0

    async def is_disconnected():
        nonlocal call_count
        call_count += 1
        return call_count > 1

    mock_request.is_disconnected = is_disconnected

    # Patch asyncio.wait_for to use shorter timeout (0.1s instead of 15s)
    original_wait_for = asyncio.wait_for

    async def fast_wait_for(coro, timeout):
        return await original_wait_for(coro, timeout=min(timeout, 0.1))

    with patch("sova.dashboard.routers.agents.asyncio.wait_for", fast_wait_for):
        response = await stream_agent_output(run_id=999, request=mock_request)
        chunks = []
        async for chunk in response.body_iterator:
            chunks.append(chunk)

    assert any("event: connected" in c for c in chunks)


@pytest.mark.asyncio
async def test_output_stream_reports_a_dropped_line_as_a_gap_event(reset_db_rows) -> None:
    """A slow reader's full queue drops a line; the stream says so, since the client cannot find the hole."""
    import sova.runs.output_stream as mod

    svc = OutputStreamService()
    mod._output_stream_service = svc

    from sova.dashboard.routers.agents import stream_agent_output

    mock_request = AsyncMock()
    call_count = 0

    async def is_disconnected() -> bool:
        nonlocal call_count
        call_count += 1
        return call_count > 1

    mock_request.is_disconnected = is_disconnected

    try:
        response = await stream_agent_output(run_id=77, request=mock_request)
        for i in range(201):  # the 201st finds the 200-line queue full
            svc.publish(77, f"line {i}", _T0)
        chunks = [chunk async for chunk in response.body_iterator]
    finally:
        mod._output_stream_service = None

    combined = "".join(chunks)
    assert "event: gap" in combined
    assert combined.index("event: gap") < combined.index("event: output")


@pytest.mark.asyncio
async def test_output_stream_sends_no_gap_when_nothing_was_dropped(reset_db_rows) -> None:
    import sova.runs.output_stream as mod

    svc = OutputStreamService()
    mod._output_stream_service = svc

    from sova.dashboard.routers.agents import stream_agent_output

    mock_request = AsyncMock()
    call_count = 0

    async def is_disconnected() -> bool:
        nonlocal call_count
        call_count += 1
        return call_count > 1

    mock_request.is_disconnected = is_disconnected

    try:
        response = await stream_agent_output(run_id=78, request=mock_request)
        svc.publish(78, "only line", _T0)
        chunks = [chunk async for chunk in response.body_iterator]
    finally:
        mod._output_stream_service = None

    combined = "".join(chunks)
    assert "event: output" in combined
    assert "event: gap" not in combined


@pytest.mark.asyncio
async def test_output_stream_sends_done_on_terminal_run(reset_db_rows) -> None:
    """When the run reaches terminal status, stream sends 'done' event."""
    import sova.runs.output_stream as mod

    svc = OutputStreamService()
    mod._output_stream_service = svc

    from sova.dashboard.routers.agents import stream_agent_output

    mock_request = AsyncMock()
    call_count = 0

    async def is_disconnected():
        nonlocal call_count
        call_count += 1
        return call_count > 1

    mock_request.is_disconnected = is_disconnected

    with (
        patch("sova.dashboard.routers.agents._check_run_terminal", return_value=True),
        patch(
            "sova.dashboard.routers.agents.asyncio.wait_for",
            side_effect=closing_stand_in(raises=asyncio.TimeoutError),
        ),
    ):
        response = await stream_agent_output(run_id=1, request=mock_request)
        chunks = []
        async for chunk in response.body_iterator:
            chunks.append(chunk)

    combined = "".join(chunks)
    assert "event: done" in combined

    mod._output_stream_service = None


@pytest.mark.asyncio
async def test_check_run_terminal_exception_returns_false(reset_db_rows) -> None:
    """_check_run_terminal returns False and logs on DB errors."""
    from sova.dashboard.routers.agents import _check_run_terminal

    with patch("sova.dashboard.routers.agents.get_session", side_effect=RuntimeError("db down")):
        result = await _check_run_terminal(run_id=999)
    assert result is False


# Line sequence numbers: let a reconnecting log viewer drop exactly the lines its backfill and its stream share


def _fake_agent(run_id: int, existing: list[str] | None = None):
    from collections import deque

    from sova.runs.pool import AgentState

    agent = AgentState.__new__(AgentState)
    agent.run_id = run_id
    agent.output_lines = deque(existing or [], maxlen=5000)
    agent.output_times = deque([_T0] * len(existing or []), maxlen=5000)
    agent.output_seq = len(existing or [])
    agent.output_writer = None
    return agent


@pytest.mark.asyncio
async def test_buffer_line_counts_every_line_and_keeps_counting_past_the_deque_cap(reset_db_rows) -> None:
    """output_seq is the run's lifetime line count, so it is not capped like the deque is."""
    from collections import deque

    from sova.runs.output import _buffer_line

    agent = _fake_agent(11)
    agent.output_lines = deque(maxlen=2)
    agent.output_times = deque(maxlen=2)
    for text in ("a", "b", "c"):
        await _buffer_line(agent, text)

    assert list(agent.output_lines) == ["b", "c"]
    assert len(agent.output_times) == 2
    assert agent.output_seq == 3


@pytest.mark.asyncio
async def test_output_endpoint_returns_the_sequence_read_with_the_lines(reset_db_rows) -> None:
    from unittest.mock import MagicMock

    from sova.dashboard.routers.agents import get_agent_output

    pa = MagicMock()
    pa.agents = {42: _fake_agent(42, ["x", "y", "z"])}
    with patch("sova.runs.pool.get_project_agents", return_value=pa):
        in_memory = await get_agent_output(run_id=42, since=0)
        absent = await get_agent_output(run_id=99, since=0)

    assert in_memory == {"lines": ["x", "y", "z"], "times": [_T0.isoformat()] * 3, "total": 3, "seq": 3}
    assert absent["seq"] is None
    assert absent["times"] == []


@pytest.mark.asyncio
async def test_connected_event_has_no_sequence_for_an_agent_not_in_memory(reset_db_rows) -> None:
    import json
    from unittest.mock import MagicMock

    from sova.dashboard.routers.agents import stream_agent_output

    pa = MagicMock()
    pa.agents = {}
    mock_request = AsyncMock()
    mock_request.is_disconnected = AsyncMock(return_value=True)
    with patch("sova.runs.pool.get_project_agents", return_value=pa):
        response = await stream_agent_output(run_id=77, request=mock_request)
        chunks = [chunk async for chunk in response.body_iterator]

    connected = next(c for c in chunks if c.startswith("event: connected"))
    assert json.loads(connected.split("data: ", 1)[1]) == {}
