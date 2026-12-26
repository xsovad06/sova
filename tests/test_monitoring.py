"""Tests for sova.monitoring: resource collector, models, writer, and cleanup."""

from __future__ import annotations

import asyncio
import gc
import time
from collections.abc import AsyncIterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import psutil
import pytest
from sqlalchemy.ext.asyncio import AsyncSession
from structlog.testing import capture_logs

from sova.monitoring.collector import ResourceCollector
from sova.monitoring.models import ResourceSample, ResourceSummary


async def _wait_for_samples(collector: ResourceCollector, n: int, timeout: float = 2.0) -> None:
    """Poll until collector has at least *n* samples or *timeout* expires."""
    deadline = asyncio.get_event_loop().time() + timeout
    while len(collector.samples) < n:
        if asyncio.get_event_loop().time() > deadline:
            break
        await asyncio.sleep(0.01)


# ---------------------------------------------------------------------------
# ResourceSample / ResourceSummary dataclass tests
# ---------------------------------------------------------------------------


class TestResourceSample:
    def test_fields(self) -> None:
        s = ResourceSample(
            timestamp=1000.0,
            cpu_percent=50.0,
            memory_rss_bytes=1024,
            memory_vms_bytes=2048,
            io_read_bytes=100,
            io_write_bytes=200,
            num_children=2,
        )
        assert s.cpu_percent == 50.0
        assert s.memory_rss_bytes == 1024
        assert s.io_read_bytes == 100
        assert s.num_children == 2

    def test_io_fields_optional(self) -> None:
        s = ResourceSample(
            timestamp=1.0,
            cpu_percent=0.0,
            memory_rss_bytes=0,
            memory_vms_bytes=0,
            io_read_bytes=None,
            io_write_bytes=None,
            num_children=0,
        )
        assert s.io_read_bytes is None
        assert s.io_write_bytes is None


class TestResourceSummary:
    def test_zero_samples(self) -> None:
        s = ResourceSummary.empty()
        assert s.sample_count == 0
        assert s.peak_memory_rss_bytes == 0
        assert s.avg_cpu_percent == 0.0

    def test_from_samples(self) -> None:
        # I/O values are per-sample deltas; total = sum of all deltas
        samples = [
            ResourceSample(1.0, 10.0, 100, 200, 50, 60, 1),
            ResourceSample(2.0, 30.0, 300, 400, 150, 160, 2),
            ResourceSample(3.0, 20.0, 200, 300, 100, 110, 1),
        ]
        summary = ResourceSummary.from_samples(samples)
        assert summary.sample_count == 3
        assert summary.peak_memory_rss_bytes == 300
        assert summary.peak_memory_vms_bytes == 400
        assert summary.avg_cpu_percent == pytest.approx(20.0)
        assert summary.peak_cpu_percent == 30.0
        # I/O deltas summed: 50 + 150 + 100 = 300
        assert summary.total_io_read_bytes == 300
        # 60 + 160 + 110 = 330
        assert summary.total_io_write_bytes == 330

    def test_from_samples_with_none_io(self) -> None:
        samples = [
            ResourceSample(1.0, 10.0, 100, 200, None, None, 0),
            ResourceSample(2.0, 20.0, 200, 300, None, None, 0),
        ]
        summary = ResourceSummary.from_samples(samples)
        assert summary.total_io_read_bytes is None
        assert summary.total_io_write_bytes is None

    def test_from_samples_empty_list(self) -> None:
        summary = ResourceSummary.from_samples([])
        assert summary.sample_count == 0
        assert summary.peak_memory_rss_bytes == 0

    def test_from_samples_io_delta(self) -> None:
        """I/O totals are the sum of per-sample deltas."""
        samples = [
            ResourceSample(1.0, 10.0, 100, 200, 1000, 2000, 0),
            ResourceSample(2.0, 20.0, 200, 300, 1500, 2800, 0),
        ]
        summary = ResourceSummary.from_samples(samples)
        assert summary.total_io_read_bytes == 2500
        assert summary.total_io_write_bytes == 4800

    def test_from_samples_io_child_death_no_negative(self) -> None:
        """When children die between samples, I/O deltas stay non-negative.

        With per-PID delta tracking, a child dying removes its delta
        contribution (becomes 0) rather than producing a negative total.
        """
        samples = [
            # First sample: parent(100) + child(500) = delta 600
            ResourceSample(1.0, 10.0, 1024, 2048, 600, 600, 1),
            # Second sample: child died, only parent delta = 50
            ResourceSample(2.0, 10.0, 512, 1024, 50, 50, 0),
        ]
        summary = ResourceSummary.from_samples(samples)
        # Sum of deltas: 600 + 50 = 650 (not negative)
        assert summary.total_io_read_bytes == 650
        assert summary.total_io_write_bytes == 650


# ---------------------------------------------------------------------------
# ResourceCollector tests
# ---------------------------------------------------------------------------


_MEMORY = SimpleNamespace(rss=1024, vms=2048)


def _make_mock_process(
    pid: int = 123,
    create_time: float = 1000.0,
    cpu_seconds: float = 1.0,
    rss: int = 1024,
    vms: int = 2048,
    children: list | None = None,
    io_read: int | None = 500,
    io_write: int | None = 600,
    num_threads: int = 4,
) -> MagicMock:
    proc = MagicMock()
    proc.pid = pid
    proc.create_time.return_value = create_time
    proc.cpu_times.return_value = SimpleNamespace(user=cpu_seconds, system=0.0)
    proc.num_threads.return_value = num_threads

    mem = MagicMock()
    mem.rss = rss
    mem.vms = vms
    proc.memory_info.return_value = mem

    if io_read is not None:
        io = MagicMock()
        io.read_bytes = io_read
        io.write_bytes = io_write
        proc.io_counters.return_value = io
    else:
        proc.io_counters.side_effect = psutil.AccessDenied(pid)

    proc.children.return_value = children or []
    return proc


class TestResourceCollector:
    def test_init(self) -> None:
        collector = ResourceCollector(pid=123, interval=2.0)
        assert collector.pid == 123
        assert collector.interval == 2.0
        assert len(collector.samples) == 0

    @pytest.mark.asyncio
    async def test_collect_single_sample(self) -> None:
        mock_proc = _make_mock_process()
        with patch("sova.monitoring.collector.psutil.Process", return_value=mock_proc):
            collector = ResourceCollector(pid=123, interval=0.5)

            collector.start()
            await _wait_for_samples(collector, 1)
            await collector.stop()

            assert len(collector.samples) >= 1
            sample = collector.samples[0]
            # The first sample has no CPU baseline: no reading yet, not zero.
            assert sample.cpu_percent is None
            assert sample.memory_rss_bytes == 1024

    @pytest.mark.asyncio
    async def test_stop_signals_cooperative_shutdown(self) -> None:
        """stop() sets the stop event for cooperative shutdown (not cancellation)."""
        mock_proc = _make_mock_process()
        with patch("sova.monitoring.collector.psutil.Process", return_value=mock_proc):
            collector = ResourceCollector(pid=123, interval=0.05)
            collector.start()
            await _wait_for_samples(collector, 1)
            summary = await collector.stop()

            assert summary.sample_count >= 1
            assert collector._task is None

    @pytest.mark.asyncio
    async def test_process_dies_mid_run_returns_summary(self) -> None:
        """Process dying mid-sampling returns collected samples."""
        mock_proc = _make_mock_process()
        # The first sample succeeds, the second finds the process gone when it reads memory.
        mem = MagicMock(rss=1024, vms=2048)
        mock_proc.memory_info.side_effect = [mem, psutil.NoSuchProcess(123)]

        with patch("sova.monitoring.collector.psutil.Process", return_value=mock_proc):
            collector = ResourceCollector(pid=123, interval=0.01)
            collector.start()
            await _wait_for_samples(collector, 1)
            summary = await collector.stop()

            # At least one successful sample before death
            assert summary.sample_count >= 1

    @pytest.mark.asyncio
    async def test_pid_reuse_detection(self) -> None:
        mock_proc = _make_mock_process(create_time=1000.0)
        # After first sample, create_time changes (PID reuse)
        # The PID is reused once the first sample is recorded, however many times create_time() is read per pass.
        collector_ref: list[ResourceCollector] = []

        def create_time() -> float:
            return 1000.0 if not collector_ref or collector_ref[0]._total_samples == 0 else 9999.0

        mock_proc.create_time.side_effect = create_time

        with patch("sova.monitoring.collector.psutil.Process", return_value=mock_proc):
            collector = ResourceCollector(pid=123, interval=0.05)
            collector_ref.append(collector)
            collector.start()
            assert collector._task is not None
            # The loop ends by itself on the next pass's PID check; stop() would wake it before that check.
            await asyncio.wait_for(collector._task, timeout=5)
            summary = await collector.stop()

            assert summary.sample_count == 1

    @pytest.mark.asyncio
    async def test_access_denied_on_child(self) -> None:
        child = MagicMock()
        child.pid = 456
        child.cpu_times.side_effect = psutil.AccessDenied(456)
        child.memory_info.side_effect = psutil.AccessDenied(456)
        child.io_counters.side_effect = psutil.AccessDenied(456)

        mock_proc = _make_mock_process(children=[child])

        with patch("sova.monitoring.collector.psutil.Process", return_value=mock_proc):
            collector = ResourceCollector(pid=123, interval=0.05)
            collector.start()
            await _wait_for_samples(collector, 1)
            summary = await collector.stop()

            # Should still have samples from the parent
            assert summary.sample_count >= 1

    @pytest.mark.asyncio
    async def test_io_access_denied_sets_none(self) -> None:
        mock_proc = _make_mock_process(io_read=None, io_write=None)

        with patch("sova.monitoring.collector.psutil.Process", return_value=mock_proc):
            collector = ResourceCollector(pid=123, interval=0.05)
            collector.start()
            await _wait_for_samples(collector, 1)
            summary = await collector.stop()

            assert summary.sample_count >= 1
            assert collector.samples[0].io_read_bytes is None

    @pytest.mark.asyncio
    async def test_children_aggregated(self) -> None:
        child_mem = MagicMock()
        child_mem.rss = 512
        child_mem.vms = 1024
        child_io = MagicMock()
        child_io.read_bytes = 100
        child_io.write_bytes = 200

        child = MagicMock()
        child.pid = 456
        child.cpu_times.return_value = SimpleNamespace(user=1.0, system=0.0)
        child.memory_info.return_value = child_mem
        child.io_counters.return_value = child_io
        child.num_threads.return_value = 3

        mock_proc = _make_mock_process(children=[child])

        with patch("sova.monitoring.collector.psutil.Process", return_value=mock_proc):
            collector = ResourceCollector(pid=123, interval=0.05)
            collector.start()
            await _wait_for_samples(collector, 1)
            summary = await collector.stop()

            assert summary.sample_count >= 1
            sample = collector.samples[0]
            # Parent (1024) + child (512)
            assert sample.memory_rss_bytes == 1536
            assert sample.num_children == 1
            # First sample: I/O delta is 0 (no previous baseline to diff against)
            assert sample.io_read_bytes == 0
            assert sample.io_write_bytes == 0

    @pytest.mark.asyncio
    async def test_get_summary_while_running(self) -> None:
        mock_proc = _make_mock_process()
        with patch("sova.monitoring.collector.psutil.Process", return_value=mock_proc):
            collector = ResourceCollector(pid=123, interval=0.05)
            collector.start()
            await _wait_for_samples(collector, 1)

            summary = collector.get_summary()
            assert summary.sample_count >= 1

            await collector.stop()

    @pytest.mark.asyncio
    async def test_double_start_is_noop(self) -> None:
        mock_proc = _make_mock_process()
        with patch("sova.monitoring.collector.psutil.Process", return_value=mock_proc):
            collector = ResourceCollector(pid=123, interval=0.05)
            collector.start()
            task1 = collector._task
            collector.start()  # should not create new task
            assert collector._task is task1
            await collector.stop()

    @pytest.mark.asyncio
    async def test_double_stop_is_safe(self) -> None:
        mock_proc = _make_mock_process()
        with patch("sova.monitoring.collector.psutil.Process", return_value=mock_proc):
            collector = ResourceCollector(pid=123, interval=0.05)
            collector.start()
            await _wait_for_samples(collector, 1)
            await collector.stop()
            summary = await collector.stop()  # should not raise
            assert summary.sample_count >= 0

    @pytest.mark.asyncio
    async def test_sample_loop_process_exit_during_sample(self) -> None:
        """Cover the NoSuchProcess except branch in _sample_loop."""
        mock_proc = _make_mock_process()
        # The PID-reuse check in _sample_loop passes, then _take_sample finds the process gone.
        mock_proc.memory_info.side_effect = psutil.NoSuchProcess(123)

        with patch("sova.monitoring.collector.psutil.Process", return_value=mock_proc):
            collector = ResourceCollector(pid=123, interval=0.01)
            collector.start()
            # Task will exit quickly since process dies on first sample
            await asyncio.sleep(0.05)
            summary = await collector.stop()
            assert summary.sample_count == 0

    def test_take_sample_child_io_access_denied(self) -> None:
        """Cover child io_counters except branch (lines 131-132)."""
        child_mem = MagicMock()
        child_mem.rss = 512
        child_mem.vms = 1024

        child = MagicMock()
        child.pid = 456
        child.cpu_times.return_value = SimpleNamespace(user=1.0, system=0.0)
        child.memory_info.return_value = child_mem
        child.io_counters.side_effect = NotImplementedError

        mock_proc = _make_mock_process(children=[child])
        collector = ResourceCollector(pid=123)
        collector._create_time = 1000.0
        sample = collector._take_sample(mock_proc)
        # First sample: delta is 0 (no baseline), but I/O is not None
        assert sample.io_read_bytes == 0
        assert sample.io_write_bytes == 0
        assert sample.num_children == 1
        assert sample.memory_rss_bytes == 1024 + 512

    def test_take_sample_children_raises_no_such_process(self) -> None:
        """Cover proc.children() raising NoSuchProcess (lines 135-136)."""
        mock_proc = _make_mock_process()
        mock_proc.children.side_effect = psutil.NoSuchProcess(123)

        collector = ResourceCollector(pid=123)
        collector._create_time = 1000.0
        sample = collector._take_sample(mock_proc)
        # Should still return a valid sample from parent data
        assert sample.memory_rss_bytes == 1024
        assert sample.num_children == 0

    def test_take_sample_io_delta_across_samples(self) -> None:
        """Per-PID I/O delta tracking produces correct totals across samples."""
        mock_proc = _make_mock_process(io_read=100, io_write=200)
        collector = ResourceCollector(pid=123)
        collector._create_time = 1000.0

        # First sample: establishes baseline, delta = 0
        s1 = collector._take_sample(mock_proc)
        assert s1.io_read_bytes == 0
        assert s1.io_write_bytes == 0

        # Update I/O counters for second sample
        io2 = MagicMock()
        io2.read_bytes = 300
        io2.write_bytes = 500
        mock_proc.io_counters.return_value = io2

        s2 = collector._take_sample(mock_proc)
        assert s2.io_read_bytes == 200  # 300 - 100
        assert s2.io_write_bytes == 300  # 500 - 200

    def test_take_sample_child_dies_no_negative_io(self) -> None:
        """When a child dies between samples, I/O delta is never negative."""
        child_mem = MagicMock()
        child_mem.rss = 512
        child_mem.vms = 1024
        child_io = MagicMock()
        child_io.read_bytes = 500
        child_io.write_bytes = 600

        child = MagicMock()
        child.pid = 456
        child.cpu_times.return_value = SimpleNamespace(user=1.0, system=0.0)
        child.memory_info.return_value = child_mem
        child.io_counters.return_value = child_io

        mock_proc = _make_mock_process(children=[child], io_read=100, io_write=200)
        collector = ResourceCollector(pid=123)
        collector._create_time = 1000.0

        # First sample: baseline established for both PIDs
        s1 = collector._take_sample(mock_proc)
        assert s1.io_read_bytes == 0  # first sample, no delta

        # Child dies, parent I/O increases
        mock_proc.children.return_value = []
        io2 = MagicMock()
        io2.read_bytes = 150
        io2.write_bytes = 250
        mock_proc.io_counters.return_value = io2

        s2 = collector._take_sample(mock_proc)
        # Only parent delta: 150 - 100 = 50 (child's PID gone, no negative)
        assert s2.io_read_bytes == 50
        assert s2.io_write_bytes == 50

    def test_take_sample_parent_io_denied_child_succeeds(self) -> None:
        """When parent I/O is denied but child succeeds, child I/O is tracked."""
        child_mem = MagicMock()
        child_mem.rss = 512
        child_mem.vms = 1024
        child_io = MagicMock()
        child_io.read_bytes = 100
        child_io.write_bytes = 200

        child = MagicMock()
        child.pid = 456
        child.cpu_times.return_value = SimpleNamespace(user=1.0, system=0.0)
        child.memory_info.return_value = child_mem
        child.io_counters.return_value = child_io

        mock_proc = _make_mock_process(io_read=None, io_write=None, children=[child])
        collector = ResourceCollector(pid=123)
        collector._create_time = 1000.0

        s1 = collector._take_sample(mock_proc)
        # Child I/O is tracked even though parent I/O failed
        assert s1.io_read_bytes is not None
        assert s1.io_write_bytes is not None

    @pytest.mark.asyncio
    async def test_start_zombie_process(self) -> None:
        """ZombieProcess (subclass of NoSuchProcess) is caught by start()."""
        with patch(
            "sova.monitoring.collector.psutil.Process",
            side_effect=psutil.ZombieProcess(123),
        ):
            collector = ResourceCollector(pid=123)
            collector.start()
            assert collector._task is None

    @pytest.mark.asyncio
    async def test_start_access_denied(self) -> None:
        """AccessDenied during start() is handled gracefully."""
        with patch(
            "sova.monitoring.collector.psutil.Process",
            side_effect=psutil.AccessDenied(123),
        ):
            collector = ResourceCollector(pid=123)
            collector.start()
            assert collector._task is None
            assert (await collector.stop()).sample_count == 0

    @pytest.mark.parametrize(
        ("refused", "answers", "samples"),
        [
            pytest.param("memory_info", [psutil.AccessDenied(123)], 0, id="first sample"),
            pytest.param("memory_info", [_MEMORY, _MEMORY, psutil.AccessDenied(123)], 2, id="after good samples"),
            # start() makes the first create_time() read, the loop's pid-reuse check the second.
            pytest.param("create_time", [1000.0, psutil.AccessDenied(123)], 0, id="pid-reuse check"),
        ],
    )
    async def test_access_denied_while_sampling_ends_the_loop_and_logs_why(
        self, refused: str, answers: list[Any], samples: int
    ) -> None:
        mock_proc = _make_mock_process()
        getattr(mock_proc, refused).side_effect = answers

        with patch("sova.monitoring.collector.psutil.Process", return_value=mock_proc), capture_logs() as logs:
            collector = ResourceCollector(pid=123, interval=0.001)
            collector.start()
            assert collector._task is not None
            # Awaited here, so an AccessDenied escaping the loop fails the test instead of only being logged.
            await asyncio.wait_for(collector._task, timeout=5)
            summary = await collector.stop()

        assert summary.sample_count == samples
        assert logs == [
            {
                "event": "collector.sampling_stopped",
                "log_level": "warning",
                "component": "monitoring.collector",
                "pid": 123,
                "reason": "access_denied",
                "samples": samples,
            }
        ]

    async def test_stop_reports_an_unexpected_sampling_error_and_keeps_the_samples(self) -> None:
        mock_proc = _make_mock_process()
        error = RuntimeError("psutil broke")
        mock_proc.memory_info.side_effect = [_MEMORY, error]
        unretrieved: list[dict[str, Any]] = []
        asyncio.get_running_loop().set_exception_handler(lambda _loop, context: unretrieved.append(context))

        with patch("sova.monitoring.collector.psutil.Process", return_value=mock_proc), capture_logs() as logs:
            collector = ResourceCollector(pid=123, interval=0.001)
            collector.start()
            assert collector._task is not None
            await asyncio.wait({collector._task}, timeout=5)
            summary = await collector.stop()
            assert (await collector.stop()).sample_count == 1
        gc.collect()  # asyncio reports an unretrieved exception when the task is finalized

        assert summary.sample_count == 1
        assert [(entry["event"], entry["exc_info"]) for entry in logs] == [("collector.sampling_failed", error)]
        assert unretrieved == []

    async def test_cancelling_stop_is_raised_to_its_caller(self) -> None:
        with patch("sova.monitoring.collector.psutil.Process", return_value=_make_mock_process()):
            collector = ResourceCollector(pid=123, interval=60)
            collector.start()
            await _wait_for_samples(collector, 1)
            stopping = asyncio.create_task(collector.stop())
            await asyncio.sleep(0)  # stop() is now waiting for the sampler
            stopping.cancel()

            with pytest.raises(asyncio.CancelledError):
                await stopping
            assert (await collector.stop()).sample_count == 1

    async def test_a_cancelled_sampler_is_not_logged_as_a_sampling_error(self) -> None:
        with (
            patch("sova.monitoring.collector.psutil.Process", return_value=_make_mock_process()),
            capture_logs() as logs,
        ):
            collector = ResourceCollector(pid=123, interval=60)
            collector.start()
            await _wait_for_samples(collector, 1)
            assert collector._task is not None
            collector._task.cancel()
            await asyncio.wait({collector._task}, timeout=5)

            assert (await collector.stop()).sample_count == 1
        assert logs == []

    def test_rolling_aggregates_cover_full_period(self) -> None:
        """get_summary() uses rolling aggregates, not just the sample window."""
        collector = ResourceCollector(pid=123)
        for sample in (
            ResourceSample(1.0, 25.0, 1024, 2048, 0, 0, 0),
            ResourceSample(2.0, 80.0, 4096, 8192, 0, 0, 0),
        ):
            collector.samples.append(sample)
            collector._update_aggregates(sample)

        summary = collector.get_summary()
        assert summary.sample_count == 2
        assert summary.peak_cpu_percent == 80.0
        assert summary.peak_memory_rss_bytes == 4096
        assert summary.avg_cpu_percent == pytest.approx((25.0 + 80.0) / 2)

    def test_rolling_aggregates_survive_eviction(self) -> None:
        """Rolling aggregates remain accurate after samples are evicted."""
        from collections import deque

        collector = ResourceCollector(pid=123)
        collector.samples = deque(maxlen=2)  # a tiny deque forces eviction
        for sample in (
            ResourceSample(1.0, 99.0, 9999, 200, 0, 0, 0),
            ResourceSample(2.0, 10.0, 100, 200, 0, 0, 0),
            ResourceSample(3.0, 10.0, 100, 200, 0, 0, 0),
        ):
            collector.samples.append(sample)
            collector._update_aggregates(sample)

        # the first sample (the peak) is evicted from the deque, but the rolling aggregates keep it
        assert len(collector.samples) == 2
        summary = collector.get_summary()
        assert summary.sample_count == 3
        assert summary.peak_cpu_percent == 99.0
        assert summary.peak_memory_rss_bytes == 9999

    def test_a_sample_without_a_cpu_reading_does_not_dilute_the_average(self) -> None:
        collector = ResourceCollector(pid=123)
        for sample in (
            ResourceSample(1.0, None, 100, 200, 0, 0, 0),
            ResourceSample(2.0, 40.0, 100, 200, 0, 0, 0),
        ):
            collector._update_aggregates(sample)

        summary = collector.get_summary()
        assert summary.sample_count == 2
        assert summary.avg_cpu_percent == 40.0
        assert summary.peak_cpu_percent == 40.0

    def test_from_samples_ignores_a_missing_cpu_reading(self) -> None:
        summary = ResourceSummary.from_samples(
            [ResourceSample(1.0, None, 100, 200, 0, 0, 0), ResourceSample(2.0, 30.0, 100, 200, 0, 0, 0)]
        )
        assert summary.avg_cpu_percent == 30.0
        assert ResourceSummary.from_samples([ResourceSample(1.0, None, 1, 1, 0, 0, 0)]).avg_cpu_percent == 0.0

    def test_a_summary_without_any_cpu_reading_is_marked_unmeasured(self) -> None:
        """A run that ended before its second sample has no CPU reading, so its 0.0 average is not a measurement."""
        collector = ResourceCollector(pid=123)
        collector._update_aggregates(ResourceSample(1.0, None, 100, 200, 0, 0, 0))

        summary = collector.get_summary()
        assert summary.sample_count == 1
        assert summary.cpu_measured is False

    def test_a_summary_with_a_cpu_reading_is_measured(self) -> None:
        collector = ResourceCollector(pid=123)
        collector._update_aggregates(ResourceSample(1.0, None, 100, 200, 0, 0, 0))
        collector._update_aggregates(ResourceSample(2.0, 0.0, 100, 200, 0, 0, 0))

        assert collector.get_summary().cpu_measured is True

    def test_from_samples_marks_whether_any_cpu_was_measured(self) -> None:
        unmeasured = ResourceSummary.from_samples([ResourceSample(1.0, None, 1, 1, 0, 0, 0)])
        measured = ResourceSummary.from_samples([ResourceSample(1.0, 0.0, 1, 1, 0, 0, 0)])
        assert unmeasured.cpu_measured is False
        assert measured.cpu_measured is True
        assert ResourceSummary.empty().cpu_measured is False

    def test_thread_count_in_sample(self) -> None:
        """Thread count is captured in samples."""
        mock_proc = _make_mock_process(num_threads=8)
        collector = ResourceCollector(pid=123)
        collector._create_time = 1000.0

        sample = collector._take_sample(mock_proc)
        assert sample.num_threads == 8

    def test_thread_count_with_children(self) -> None:
        """Thread count aggregates parent and child threads."""
        child_mem = MagicMock()
        child_mem.rss = 512
        child_mem.vms = 1024
        child = MagicMock()
        child.pid = 456
        child.cpu_times.return_value = SimpleNamespace(user=1.0, system=0.0)
        child.memory_info.return_value = child_mem
        child.io_counters.side_effect = NotImplementedError
        child.num_threads.return_value = 3

        mock_proc = _make_mock_process(children=[child], num_threads=4)
        collector = ResourceCollector(pid=123)
        collector._create_time = 1000.0

        sample = collector._take_sample(mock_proc)
        assert sample.num_threads == 7  # parent 4 + child 3

    def test_peak_threads_in_summary(self) -> None:
        """Summary tracks peak thread count."""
        samples = [
            ResourceSample(1.0, 10.0, 100, 200, 0, 0, 0, num_threads=4),
            ResourceSample(2.0, 20.0, 200, 300, 0, 0, 0, num_threads=12),
            ResourceSample(3.0, 15.0, 150, 250, 0, 0, 0, num_threads=8),
        ]
        summary = ResourceSummary.from_samples(samples)
        assert summary.peak_num_threads == 12


class TestTreeCpuPercent:
    """CPU is CPU-time deltas over the whole tree, keyed by (pid, create_time), never cpu_percent() on fresh objects."""

    @staticmethod
    def _proc(pid: int, seconds: float, create_time: float = 1.0) -> MagicMock:
        proc = MagicMock()
        proc.pid = pid
        proc.create_time.return_value = create_time
        proc.cpu_times.return_value = SimpleNamespace(user=seconds, system=0.0)
        return proc

    def test_first_reading_is_none_not_zero(self) -> None:
        collector = ResourceCollector(pid=1)
        assert collector._tree_cpu_percent([self._proc(1, 5.0)], now=10.0) is None

    def test_reading_is_cpu_seconds_over_elapsed_seconds(self) -> None:
        collector = ResourceCollector(pid=1)
        collector._tree_cpu_percent([self._proc(1, 1.0)], now=10.0)
        assert collector._tree_cpu_percent([self._proc(1, 2.0)], now=12.0) == pytest.approx(50.0)

    def test_a_tree_on_several_cores_exceeds_one_hundred(self) -> None:
        collector = ResourceCollector(pid=1)
        collector._tree_cpu_percent([self._proc(1, 0.0), self._proc(2, 0.0)], now=0.0)
        reading = collector._tree_cpu_percent([self._proc(1, 2.0), self._proc(2, 2.0)], now=2.0)
        assert reading == pytest.approx(200.0)

    def test_a_child_seen_for_the_first_time_counts_from_the_next_sample(self) -> None:
        collector = ResourceCollector(pid=1)
        collector._tree_cpu_percent([self._proc(1, 0.0)], now=0.0)
        assert collector._tree_cpu_percent([self._proc(1, 1.0), self._proc(2, 50.0)], now=2.0) == pytest.approx(50.0)
        assert collector._tree_cpu_percent([self._proc(1, 2.0), self._proc(2, 52.0)], now=4.0) == pytest.approx(150.0)

    def test_a_child_that_exits_leaves_no_stale_value(self) -> None:
        collector = ResourceCollector(pid=1)
        collector._tree_cpu_percent([self._proc(1, 0.0), self._proc(2, 0.0)], now=0.0)
        collector._tree_cpu_percent([self._proc(1, 1.0), self._proc(2, 1.0)], now=2.0)
        assert collector._tree_cpu_percent([self._proc(1, 2.0)], now=4.0) == pytest.approx(50.0)
        assert collector._prev_cpu.keys() == {(1, 1.0)}

    def test_a_reused_pid_is_a_different_process(self) -> None:
        collector = ResourceCollector(pid=1)
        collector._tree_cpu_percent([self._proc(1, 0.0), self._proc(2, 90.0, create_time=5.0)], now=0.0)
        reading = collector._tree_cpu_percent([self._proc(1, 1.0), self._proc(2, 0.5, create_time=9.0)], now=2.0)
        assert reading == pytest.approx(50.0)

    def test_a_process_listed_twice_is_counted_once(self) -> None:
        collector = ResourceCollector(pid=1)
        collector._tree_cpu_percent([self._proc(1, 0.0), self._proc(2, 0.0)], now=0.0)
        reading = collector._tree_cpu_percent([self._proc(1, 1.0), self._proc(2, 1.0), self._proc(2, 1.0)], now=2.0)
        assert reading == pytest.approx(100.0)

    @pytest.mark.parametrize(
        "error", [psutil.NoSuchProcess(2), psutil.AccessDenied(2), psutil.ZombieProcess(2)], ids=type
    )
    def test_an_unreadable_process_is_skipped_without_breaking_the_others(self, error: Exception) -> None:
        collector = ResourceCollector(pid=1)
        broken = self._proc(2, 0.0)
        collector._tree_cpu_percent([self._proc(1, 0.0), broken], now=0.0)
        broken.cpu_times.side_effect = error
        assert collector._tree_cpu_percent([self._proc(1, 1.0), broken], now=2.0) == pytest.approx(50.0)

    def test_no_process_read_in_both_samples_reports_no_reading(self) -> None:
        """Every CPU-time read denied leaves nothing to compare: unmeasured, not idle."""
        collector = ResourceCollector(pid=1)
        denied = self._proc(1, 0.0)
        collector._tree_cpu_percent([denied], now=0.0)
        denied.cpu_times.side_effect = psutil.AccessDenied(1)
        assert collector._tree_cpu_percent([denied], now=2.0) is None

    def test_a_wholly_new_tree_reports_no_reading(self) -> None:
        collector = ResourceCollector(pid=1)
        collector._tree_cpu_percent([self._proc(1, 0.0)], now=0.0)
        assert collector._tree_cpu_percent([self._proc(1, 1.0, create_time=9.0)], now=2.0) is None

    def test_a_clock_that_did_not_advance_reports_no_reading(self) -> None:
        collector = ResourceCollector(pid=1)
        collector._tree_cpu_percent([self._proc(1, 0.0)], now=5.0)
        assert collector._tree_cpu_percent([self._proc(1, 1.0)], now=5.0) is None

    def test_take_sample_reports_the_tree_over_two_samples(self) -> None:
        child = _make_mock_process(pid=456, cpu_seconds=0.0)
        mock_proc = _make_mock_process(cpu_seconds=0.0, children=[child])
        collector = ResourceCollector(pid=123)
        with patch("sova.monitoring.collector.time.monotonic", side_effect=[10.0, 12.0]):
            first = collector._take_sample(mock_proc)
            mock_proc.cpu_times.return_value = SimpleNamespace(user=1.0, system=0.0)
            child.cpu_times.return_value = SimpleNamespace(user=1.0, system=1.0)
            second = collector._take_sample(mock_proc)
        assert first.cpu_percent is None
        assert second.cpu_percent == pytest.approx(150.0)

    def test_a_real_busy_child_reads_nonzero_and_drops_out_after_it_exits(self) -> None:
        """Real psutil objects, not mocks: the bug was a fresh child's cpu_percent() always reading 0.0."""
        import subprocess
        import sys

        root = psutil.Process()
        collector = ResourceCollector(pid=root.pid)
        child = subprocess.Popen([sys.executable, "-c", "while True: pass"])
        try:
            child_proc = psutil.Process(child.pid)
            first = collector._take_sample(root)

            def child_seconds() -> float:
                times = child_proc.cpu_times()
                return times.user + times.system

            # Wait for the child to accumulate measurable CPU instead of sleeping a fixed time: under `-n auto`
            # with coverage it can get a small share of a core, and interpreter startup eats part of any window.
            before = child_seconds()
            deadline = time.monotonic() + 30
            while child_seconds() - before < 0.1:
                assert time.monotonic() < deadline, "the busy child never accumulated 0.1 s of CPU"
                time.sleep(0.05)
            busy = collector._take_sample(root)
        finally:
            child.kill()
            child.wait(timeout=10)
        collector._take_sample(root)

        assert first.cpu_percent is None
        assert busy.cpu_percent is not None
        # The reading attributes at least the CPU the child was seen to use between the samples (a lower bound:
        # `before` was read after the baseline and the last read before the sample). The pytest process alone
        # would not reach it, so the child's contribution is what this asserts.
        elapsed = busy.timestamp - first.timestamp
        assert busy.cpu_percent >= 0.1 / elapsed * 100 * 0.99
        assert all(pid != child.pid for pid, _ in collector._prev_cpu)


# ---------------------------------------------------------------------------
# MonitoringConfig tests
# ---------------------------------------------------------------------------


class TestMonitoringConfig:
    def test_defaults(self) -> None:
        from sova.config.models import MonitoringConfig

        cfg = MonitoringConfig()
        assert cfg.enabled is True
        assert cfg.interval == 5.0
        assert cfg.interval > 0

    def test_custom_values(self) -> None:
        from sova.config.models import MonitoringConfig

        cfg = MonitoringConfig(enabled=True, interval=2.0)
        assert cfg.enabled is True
        assert cfg.interval == 2.0

    def test_in_project_config(self) -> None:
        from sova.config.models import MonitoringConfig, ProjectConfig

        cfg = ProjectConfig(monitoring=MonitoringConfig(enabled=True))
        assert cfg.monitoring.enabled is True

    def test_settings_meta_registered(self) -> None:
        from sova.config.settings_meta import GROUP_ORDER, GROUPS, get_meta

        assert "agent_health" in GROUPS
        assert "agent_health" in GROUP_ORDER
        assert get_meta("monitoring.enabled") is not None
        assert get_meta("monitoring.interval") is not None

    def test_loader_nested_section(self) -> None:
        from sova.config.loader import _NESTED_SECTIONS

        assert "monitoring" in _NESTED_SECTIONS


# ---------------------------------------------------------------------------
# DB fixtures for writer and cleanup tests
# ---------------------------------------------------------------------------


@pytest.fixture
async def session(reset_db_rows: None) -> AsyncIterator[AsyncSession]:
    """A session on the shared per-worker in-memory DB (see ``tests/conftest.py:reset_db_rows``)."""
    from sova.db.session import get_session

    async with await get_session() as s:
        yield s


async def _create_run(session: AsyncSession, run_id: int, **kwargs) -> None:
    from sova.db.models import TaskRun

    async with session.begin():
        session.add(TaskRun(id=run_id, role="developer", status="running", **kwargs))


# ---------------------------------------------------------------------------
# ResourceWriter tests
# ---------------------------------------------------------------------------


class TestResourceWriter:
    @pytest.mark.asyncio
    async def test_add_and_flush(self, session: AsyncSession) -> None:
        from sqlalchemy import select

        from sova.db.models import ResourceSampleRecord
        from sova.db.session import get_session
        from sova.monitoring.writer import ResourceWriter

        await _create_run(session, 1)

        writer = ResourceWriter(project_dir=None, run_id=1)
        sample = ResourceSample(
            timestamp=writer._base_monotonic + 5.0,
            cpu_percent=50.0,
            memory_rss_bytes=1024,
            memory_vms_bytes=2048,
            io_read_bytes=100,
            io_write_bytes=200,
            num_children=1,
            num_threads=4,
        )
        writer.add_sample(sample)
        await writer.flush()

        async with await get_session() as s:
            async with s.begin():
                rows = (
                    (await s.execute(select(ResourceSampleRecord).where(ResourceSampleRecord.task_run_id == 1)))
                    .scalars()
                    .all()
                )
        assert len(rows) == 1
        assert rows[0].cpu_percent == 50.0
        assert rows[0].memory_rss_bytes == 1024
        assert rows[0].io_read_bytes == 100
        assert rows[0].num_threads == 4

    @pytest.mark.asyncio
    async def test_should_flush_threshold(self) -> None:
        from sova.monitoring.writer import ResourceWriter

        writer = ResourceWriter(project_dir=None, run_id=1, flush_threshold=3)
        assert not writer.should_flush()
        for i in range(3):
            writer.add_sample(
                ResourceSample(
                    timestamp=float(i),
                    cpu_percent=10.0,
                    memory_rss_bytes=100,
                    memory_vms_bytes=200,
                    io_read_bytes=None,
                    io_write_bytes=None,
                    num_children=0,
                )
            )
        assert writer.should_flush()

    @pytest.mark.asyncio
    async def test_a_sample_without_a_cpu_reading_is_stored_with_a_null_cpu(self, session: AsyncSession) -> None:
        """The first sample has no CPU baseline but valid memory: it is stored with NULL CPU, not dropped or 0.0."""
        from sqlalchemy import select

        from sova.db.models import ResourceSampleRecord
        from sova.db.session import get_session
        from sova.monitoring.writer import ResourceWriter

        await _create_run(session, 6)
        writer = ResourceWriter(project_dir=None, run_id=6)
        writer.add_sample(ResourceSample(1.0, None, 123_456, 200, None, None, 0))
        assert len(writer._buffer) == 1
        await writer.flush()

        async with await get_session() as s:
            async with s.begin():
                row = (
                    await s.execute(select(ResourceSampleRecord).where(ResourceSampleRecord.task_run_id == 6))
                ).scalar_one()
        assert row.cpu_percent is None
        assert row.memory_rss_bytes == 123_456

    @pytest.mark.asyncio
    async def test_close_is_idempotent(self, session: AsyncSession) -> None:
        from sqlalchemy import select

        from sova.db.models import ResourceSampleRecord
        from sova.db.session import get_session
        from sova.monitoring.writer import ResourceWriter

        await _create_run(session, 2)
        writer = ResourceWriter(project_dir=None, run_id=2)
        writer.add_sample(
            ResourceSample(
                timestamp=writer._base_monotonic,
                cpu_percent=10.0,
                memory_rss_bytes=100,
                memory_vms_bytes=200,
                io_read_bytes=None,
                io_write_bytes=None,
                num_children=0,
            )
        )
        await writer.close()
        await writer.close()

        async with await get_session() as s:
            async with s.begin():
                rows = (
                    (await s.execute(select(ResourceSampleRecord).where(ResourceSampleRecord.task_run_id == 2)))
                    .scalars()
                    .all()
                )
        assert len(rows) == 1

    @pytest.mark.asyncio
    async def test_add_sample_after_close_ignored(self) -> None:
        from sova.monitoring.writer import ResourceWriter

        writer = ResourceWriter(project_dir=None, run_id=1)
        await writer.close()
        writer.add_sample(
            ResourceSample(
                timestamp=0.0,
                cpu_percent=10.0,
                memory_rss_bytes=100,
                memory_vms_bytes=200,
                io_read_bytes=None,
                io_write_bytes=None,
                num_children=0,
            )
        )
        assert len(writer._buffer) == 0

    @pytest.mark.asyncio
    async def test_write_summary(self, session: AsyncSession) -> None:
        from sqlalchemy import select

        from sova.db.models import ResourceSummaryRecord
        from sova.db.session import get_session
        from sova.monitoring.writer import ResourceWriter

        await _create_run(session, 3)
        writer = ResourceWriter(project_dir=None, run_id=3)
        summary = ResourceSummary(
            sample_count=10,
            peak_cpu_percent=80.0,
            avg_cpu_percent=40.0,
            peak_memory_rss_bytes=4096,
            peak_memory_vms_bytes=8192,
            total_io_read_bytes=1000,
            total_io_write_bytes=2000,
            peak_num_threads=12,
        )
        await writer.write_summary(summary)

        async with await get_session() as s:
            async with s.begin():
                row = (
                    await s.execute(select(ResourceSummaryRecord).where(ResourceSummaryRecord.task_run_id == 3))
                ).scalar_one()
        assert row.sample_count == 10
        assert row.peak_cpu_percent == 80.0
        assert row.peak_num_threads == 12

    @pytest.mark.asyncio
    async def test_a_summary_without_a_cpu_reading_is_stored_with_null_cpu_and_the_true_count(
        self, session: AsyncSession
    ) -> None:
        """NULL CPU columns mean no reading; sample_count stays the count of the samples that were taken."""
        from sqlalchemy import select

        from sova.db.models import ResourceSummaryRecord
        from sova.db.session import get_session
        from sova.monitoring.writer import ResourceWriter

        await _create_run(session, 5)
        writer = ResourceWriter(project_dir=None, run_id=5)
        await writer.write_summary(
            ResourceSummary(
                sample_count=1,
                peak_cpu_percent=0.0,
                avg_cpu_percent=0.0,
                peak_memory_rss_bytes=4096,
                peak_memory_vms_bytes=8192,
                total_io_read_bytes=None,
                total_io_write_bytes=None,
                peak_num_threads=3,
                cpu_measured=False,
            )
        )

        async with await get_session() as s:
            async with s.begin():
                row = (
                    await s.execute(select(ResourceSummaryRecord).where(ResourceSummaryRecord.task_run_id == 5))
                ).scalar_one()
        assert row.sample_count == 1
        assert row.peak_cpu_percent is None
        assert row.avg_cpu_percent is None
        assert row.peak_memory_rss_bytes == 4096

    @pytest.mark.asyncio
    async def test_write_summary_empty(self, session: AsyncSession) -> None:
        from sqlalchemy import select

        from sova.db.models import ResourceSummaryRecord
        from sova.db.session import get_session
        from sova.monitoring.writer import ResourceWriter

        await _create_run(session, 4)
        writer = ResourceWriter(project_dir=None, run_id=4)
        await writer.write_summary(ResourceSummary.empty())

        async with await get_session() as s:
            async with s.begin():
                row = (
                    await s.execute(select(ResourceSummaryRecord).where(ResourceSummaryRecord.task_run_id == 4))
                ).scalar_one()
        assert row.sample_count == 0

    @pytest.mark.asyncio
    async def test_monotonic_to_wallclock_conversion(self) -> None:
        from sova.monitoring.writer import ResourceWriter

        writer = ResourceWriter(project_dir=None, run_id=1)
        ts = writer._base_monotonic + 10.0
        wallclock = writer._to_wallclock(ts)
        expected = writer._base_wallclock + timedelta(seconds=10.0)
        assert abs((wallclock - expected).total_seconds()) < 0.01

    @pytest.mark.asyncio
    async def test_flush_empty_buffer_noop(self) -> None:
        from sova.monitoring.writer import ResourceWriter

        writer = ResourceWriter(project_dir=None, run_id=1)
        with patch("sova.monitoring.writer.get_session") as mock_get_session:
            await writer.flush()

        mock_get_session.assert_not_called()


# ---------------------------------------------------------------------------
# Retention cleanup tests
# ---------------------------------------------------------------------------


class TestResourceCleanup:
    @pytest.mark.asyncio
    async def test_cleanup_deletes_old_samples_and_summaries(self, session: AsyncSession) -> None:
        from sqlalchemy import func, select

        from sova.db.models import ResourceSampleRecord, ResourceSummaryRecord
        from sova.db.session import get_session
        from sova.monitoring.writer import ResourceWriter, cleanup_old_resources

        old_time = datetime.now(timezone.utc) - timedelta(days=60)
        await _create_run(session, 10, ended_at=old_time)
        await _create_run(session, 11)  # no ended_at, should be kept

        writer_old = ResourceWriter(project_dir=None, run_id=10)
        writer_old.add_sample(
            ResourceSample(
                timestamp=writer_old._base_monotonic,
                cpu_percent=10.0,
                memory_rss_bytes=100,
                memory_vms_bytes=200,
                io_read_bytes=None,
                io_write_bytes=None,
                num_children=0,
            )
        )
        await writer_old.flush()
        await writer_old.write_summary(ResourceSummary.empty())

        writer_new = ResourceWriter(project_dir=None, run_id=11)
        writer_new.add_sample(
            ResourceSample(
                timestamp=writer_new._base_monotonic,
                cpu_percent=20.0,
                memory_rss_bytes=200,
                memory_vms_bytes=400,
                io_read_bytes=None,
                io_write_bytes=None,
                num_children=0,
            )
        )
        await writer_new.flush()

        deleted = await cleanup_old_resources(project_dir=None, retention_days=30)
        assert deleted == 2  # 1 sample + 1 summary for run 10

        async with await get_session() as s:
            async with s.begin():
                remaining_samples = (await s.execute(select(func.count()).select_from(ResourceSampleRecord))).scalar()
                remaining_summaries = (
                    await s.execute(select(func.count()).select_from(ResourceSummaryRecord))
                ).scalar()
        assert remaining_samples == 1  # run 11's sample
        assert remaining_summaries == 0  # run 11 had no summary

    @pytest.mark.asyncio
    async def test_cleanup_no_old_runs(self, session: AsyncSession) -> None:
        from sova.monitoring.writer import cleanup_old_resources

        deleted = await cleanup_old_resources(project_dir=None, retention_days=30)
        assert deleted == 0


# ---------------------------------------------------------------------------
# ORM model tests
# ---------------------------------------------------------------------------


class TestResourceOrmModels:
    @pytest.mark.asyncio
    async def test_cascade_delete(self, session: AsyncSession) -> None:
        """TaskRun deletion cascades to resource records via ORM."""
        from sqlalchemy import func, select
        from sqlalchemy.orm import selectinload

        from sova.db.models import ResourceSampleRecord, ResourceSummaryRecord, TaskRun
        from sova.db.session import get_session
        from sova.monitoring.writer import ResourceWriter

        await _create_run(session, 20)
        writer = ResourceWriter(project_dir=None, run_id=20)
        writer.add_sample(
            ResourceSample(
                timestamp=writer._base_monotonic,
                cpu_percent=30.0,
                memory_rss_bytes=300,
                memory_vms_bytes=600,
                io_read_bytes=50,
                io_write_bytes=100,
                num_children=0,
            )
        )
        await writer.flush()
        await writer.write_summary(
            ResourceSummary(
                sample_count=1,
                peak_cpu_percent=30.0,
                avg_cpu_percent=30.0,
                peak_memory_rss_bytes=300,
                peak_memory_vms_bytes=600,
                total_io_read_bytes=50,
                total_io_write_bytes=100,
            )
        )

        # Use ORM delete (loads then deletes) to trigger cascade
        async with await get_session() as s:
            async with s.begin():
                run = await s.get(
                    TaskRun,
                    20,
                    options=[selectinload(TaskRun.resource_samples), selectinload(TaskRun.resource_summary)],
                )
                await s.delete(run)

        async with await get_session() as s:
            async with s.begin():
                samples = (
                    await s.execute(
                        select(func.count())
                        .select_from(ResourceSampleRecord)
                        .where(ResourceSampleRecord.task_run_id == 20)
                    )
                ).scalar()
                summaries = (
                    await s.execute(
                        select(func.count())
                        .select_from(ResourceSummaryRecord)
                        .where(ResourceSummaryRecord.task_run_id == 20)
                    )
                ).scalar()
        assert samples == 0
        assert summaries == 0

    @pytest.mark.asyncio
    async def test_taskrun_relationships(self, session: AsyncSession) -> None:
        """TaskRun has resource_samples and resource_summary relationships."""
        from sqlalchemy import select
        from sqlalchemy.orm import selectinload

        from sova.db.models import TaskRun
        from sova.db.session import get_session
        from sova.monitoring.writer import ResourceWriter

        await _create_run(session, 21)
        writer = ResourceWriter(project_dir=None, run_id=21)
        writer.add_sample(
            ResourceSample(
                timestamp=writer._base_monotonic,
                cpu_percent=10.0,
                memory_rss_bytes=100,
                memory_vms_bytes=200,
                io_read_bytes=None,
                io_write_bytes=None,
                num_children=0,
            )
        )
        await writer.flush()
        await writer.write_summary(ResourceSummary.empty())

        async with await get_session() as s:
            async with s.begin():
                run = (
                    await s.execute(
                        select(TaskRun)
                        .where(TaskRun.id == 21)
                        .options(selectinload(TaskRun.resource_samples), selectinload(TaskRun.resource_summary))
                    )
                ).scalar_one()
        assert len(run.resource_samples) == 1
        assert run.resource_summary is not None


# ---------------------------------------------------------------------------
# Lifecycle integration tests
# ---------------------------------------------------------------------------


class TestLifecycleResourceIntegration:
    def test_agent_state_has_resource_fields(self) -> None:
        from sova.runs.pool import AgentState

        agent = AgentState.__dataclass_fields__
        assert "resource_collector" in agent
        assert "resource_writer" in agent
        assert "resource_flush_task" in agent

    @pytest.mark.asyncio
    async def test_start_resource_monitoring_disabled(self, tmp_path: Path) -> None:
        """When monitoring is disabled, no collector is started."""
        from unittest.mock import MagicMock

        from sova.runs.pool import AgentState
        from sova.runs.resource import _start_resource_monitoring

        mock_process = MagicMock()
        mock_process.pid = 999
        agent = AgentState(run_id=1, issue="1", role="developer", process=mock_process)

        with patch("sova.runs.resource.load_config") as mock_cfg:
            mock_cfg.return_value.monitoring.enabled = False
            _start_resource_monitoring(agent, tmp_path, 999)

        assert agent.resource_collector is None
        assert agent.resource_writer is None

    @pytest.mark.asyncio
    async def test_finalize_resource_monitoring_no_collector(self) -> None:
        """Finalizing with no collector is a no-op."""
        from unittest.mock import MagicMock

        from sova.runs.pool import AgentState
        from sova.runs.resource import _finalize_resource_monitoring

        mock_process = MagicMock()
        mock_process.pid = 999
        agent = AgentState(run_id=1, issue="1", role="developer", process=mock_process)
        with capture_logs() as logs:
            await _finalize_resource_monitoring(agent)

        assert [e["event"] for e in logs if e["log_level"] == "warning"] == []

    @pytest.mark.asyncio
    async def test_finalize_resource_monitoring_full(self, session: AsyncSession) -> None:
        """Finalize stops collector, flushes, writes summary."""
        from unittest.mock import AsyncMock, MagicMock

        from sova.monitoring.writer import ResourceWriter
        from sova.runs.pool import AgentState
        from sova.runs.resource import _finalize_resource_monitoring

        await _create_run(session, 30)

        mock_process = MagicMock()
        mock_process.pid = 999
        agent = AgentState(run_id=30, issue="1", role="developer", process=mock_process)

        # Mock collector
        mock_collector = MagicMock()
        summary = ResourceSummary(
            sample_count=5,
            peak_cpu_percent=60.0,
            avg_cpu_percent=30.0,
            peak_memory_rss_bytes=2048,
            peak_memory_vms_bytes=4096,
            total_io_read_bytes=500,
            total_io_write_bytes=1000,
            peak_num_threads=8,
        )
        mock_collector.stop = AsyncMock(return_value=summary)
        mock_collector.samples = []

        writer = ResourceWriter(project_dir=None, run_id=30)
        agent.resource_collector = mock_collector
        agent.resource_writer = writer

        await _finalize_resource_monitoring(agent)

        mock_collector.stop.assert_awaited_once()

        from sqlalchemy import select

        from sova.db.models import ResourceSummaryRecord
        from sova.db.session import get_session

        async with await get_session() as s:
            async with s.begin():
                row = (
                    await s.execute(select(ResourceSummaryRecord).where(ResourceSummaryRecord.task_run_id == 30))
                ).scalar_one()
        assert row.sample_count == 5
        assert row.peak_cpu_percent == 60.0

    async def test_a_run_whose_sampling_failed_before_the_first_sample_stores_no_summary(
        self, session: AsyncSession
    ) -> None:
        """Zero peak memory and threads on the run page would read as measurements."""
        from unittest.mock import MagicMock

        from sova.dashboard.services.resource_service import get_resource_summary
        from sova.monitoring.writer import ResourceWriter
        from sova.runs.pool import AgentState
        from sova.runs.resource import _finalize_resource_monitoring

        await _create_run(session, 32)
        mock_proc = _make_mock_process()
        mock_proc.memory_info.side_effect = psutil.AccessDenied(123)
        agent = AgentState(run_id=32, issue="1", role="developer", process=MagicMock(pid=123))
        agent.resource_writer = ResourceWriter(project_dir=None, run_id=32)

        with patch("sova.monitoring.collector.psutil.Process", return_value=mock_proc), capture_logs() as logs:
            agent.resource_collector = ResourceCollector(pid=123, interval=0.001)
            agent.resource_collector.start()
            assert agent.resource_collector._task is not None
            await asyncio.wait({agent.resource_collector._task}, timeout=5)  # stopped earlier, it would never sample
            await _finalize_resource_monitoring(agent)

        assert [e["event"] for e in logs if e["log_level"] == "warning"] == ["collector.sampling_stopped"]
        assert await get_resource_summary(session, 32) == {"run_id": 32, "summary": None}

    @pytest.mark.asyncio
    async def test_finalize_resource_monitoring_cancels_flush_task(self) -> None:
        """Finalize cancels and awaits the flush task, catching its CancelledError."""
        from unittest.mock import MagicMock

        from sova.runs.pool import AgentState
        from sova.runs.resource import _finalize_resource_monitoring

        mock_process = MagicMock()
        mock_process.pid = 999
        agent = AgentState(run_id=1, issue="1", role="developer", process=mock_process)

        # Create a real asyncio task that will raise CancelledError when awaited
        async def _hang() -> None:
            await asyncio.sleep(3600)

        flush_task = asyncio.create_task(_hang())
        agent.resource_flush_task = flush_task
        agent.resource_collector = None
        agent.resource_writer = None

        await _finalize_resource_monitoring(agent)
        assert flush_task.cancelled()

    @pytest.mark.asyncio
    async def test_resource_flush_loop_reraises_cancelled(self) -> None:
        """_resource_flush_loop re-raises CancelledError for proper task cleanup."""
        from sova.runs.pool import AgentState
        from sova.runs.resource import _resource_flush_loop

        mock_process = MagicMock()
        mock_process.pid = 999
        agent = AgentState(run_id=1, issue="1", role="developer", process=mock_process)

        task = asyncio.create_task(_resource_flush_loop(agent))
        await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    @pytest.mark.asyncio
    async def test_resource_flush_loop_exception_logged(self) -> None:
        """_resource_flush_loop catches non-cancellation exceptions gracefully."""
        from unittest.mock import AsyncMock, MagicMock

        from sova.runs.pool import AgentState
        from sova.runs.resource import _resource_flush_loop

        mock_process = MagicMock()
        mock_process.pid = 999
        agent = AgentState(run_id=1, issue="1", role="developer", process=mock_process)

        mock_writer = AsyncMock()
        mock_writer.flush = AsyncMock(side_effect=RuntimeError("boom"))
        agent.resource_writer = mock_writer

        mock_collector = MagicMock()
        mock_collector.samples.__bool__ = MagicMock(return_value=False)
        agent.resource_collector = mock_collector

        async def _sleep_then_raise(_delay: float) -> None:
            raise RuntimeError("boom")

        with patch("sova.runs.lifecycle.asyncio.sleep", side_effect=_sleep_then_raise):
            with capture_logs() as logs:
                await _resource_flush_loop(agent)

        assert [e["event"] for e in logs if e["log_level"] == "debug"] == ["resource_flush_loop.failed"]

    @pytest.mark.asyncio
    async def test_start_resource_monitoring_enabled(self, tmp_path: Path) -> None:
        """When monitoring is enabled, collector, writer, and flush task are created."""
        from collections import deque

        from sova.runs.pool import AgentState
        from sova.runs.resource import _start_resource_monitoring

        mock_process = MagicMock()
        mock_process.pid = 999
        agent = AgentState(run_id=1, issue="1", role="developer", process=mock_process)

        mock_collector = MagicMock()
        mock_collector.samples = deque()
        mock_writer = MagicMock()

        with (
            patch("sova.runs.resource.load_config") as mock_cfg,
            patch(
                "sova.monitoring.writer.ResourceWriter",
                return_value=mock_writer,
            ),
            patch(
                "sova.monitoring.collector.ResourceCollector",
                return_value=mock_collector,
            ),
        ):
            mock_cfg.return_value.monitoring.enabled = True
            mock_cfg.return_value.monitoring.interval = 5.0
            _start_resource_monitoring(agent, tmp_path, 999)

        assert agent.resource_collector is mock_collector
        assert agent.resource_writer is mock_writer
        assert agent.resource_flush_task is not None
        mock_collector.start.assert_called_once()
        # Cleanup the background task
        agent.resource_flush_task.cancel()
        await asyncio.gather(agent.resource_flush_task, return_exceptions=True)

    @pytest.mark.asyncio
    async def test_start_resource_monitoring_import_error(self, tmp_path: Path) -> None:
        """When collector import fails, no collector is created (graceful degradation)."""
        from sova.runs.pool import AgentState
        from sova.runs.resource import _start_resource_monitoring

        mock_process = MagicMock()
        mock_process.pid = 999
        agent = AgentState(run_id=1, issue="1", role="developer", process=mock_process)

        with (
            patch("sova.runs.resource.load_config") as mock_cfg,
            patch(
                "sova.monitoring.collector.ResourceCollector",
                side_effect=ImportError("no psutil"),
            ),
        ):
            mock_cfg.return_value.monitoring.enabled = True
            mock_cfg.return_value.monitoring.interval = 5.0
            _start_resource_monitoring(agent, tmp_path, 999)

        assert agent.resource_collector is None

    @pytest.mark.asyncio
    async def test_finalize_resource_monitoring_drains_remaining_samples(self, session: AsyncSession) -> None:
        """Finalize drains leftover samples from the collector deque."""
        from collections import deque
        from unittest.mock import AsyncMock, MagicMock

        from sova.monitoring.writer import ResourceWriter
        from sova.runs.pool import AgentState
        from sova.runs.resource import _finalize_resource_monitoring

        await _create_run(session, 31)

        mock_process = MagicMock()
        mock_process.pid = 999
        agent = AgentState(run_id=31, issue="1", role="developer", process=mock_process)

        mock_collector = MagicMock()
        remaining = deque(
            [
                ResourceSample(
                    timestamp=1.0,
                    cpu_percent=10.0,
                    memory_rss_bytes=100,
                    memory_vms_bytes=200,
                    io_read_bytes=0,
                    io_write_bytes=0,
                    num_children=0,
                ),
                ResourceSample(
                    timestamp=2.0,
                    cpu_percent=20.0,
                    memory_rss_bytes=200,
                    memory_vms_bytes=400,
                    io_read_bytes=0,
                    io_write_bytes=0,
                    num_children=0,
                ),
            ]
        )
        mock_collector.stop = AsyncMock(return_value=ResourceSummary.empty())
        mock_collector.samples = remaining

        writer = ResourceWriter(project_dir=None, run_id=31)
        agent.resource_collector = mock_collector
        agent.resource_writer = writer

        await _finalize_resource_monitoring(agent)

        assert len(remaining) == 0  # all drained

    @pytest.mark.asyncio
    async def test_finalize_resource_monitoring_exception_caught(self) -> None:
        """Finalize catches exceptions and does not propagate them."""
        from unittest.mock import AsyncMock, MagicMock

        from sova.runs.pool import AgentState
        from sova.runs.resource import _finalize_resource_monitoring

        mock_process = MagicMock()
        mock_process.pid = 999
        agent = AgentState(run_id=1, issue="1", role="developer", process=mock_process)

        mock_collector = MagicMock()
        mock_collector.stop = AsyncMock(side_effect=RuntimeError("collector crash"))
        mock_collector.samples = []
        agent.resource_collector = mock_collector
        agent.resource_writer = MagicMock()

        with capture_logs() as logs:
            await _finalize_resource_monitoring(agent)

        assert [e["event"] for e in logs if e["log_level"] == "warning"] == ["resource_monitoring.finalize_failed"]

    @pytest.mark.asyncio
    async def test_resource_flush_loop_drains_and_flushes(self) -> None:
        """_resource_flush_loop drains samples from collector and flushes writer."""
        from collections import deque
        from unittest.mock import AsyncMock, MagicMock

        from sova.runs.pool import AgentState
        from sova.runs.resource import _resource_flush_loop

        mock_process = MagicMock()
        mock_process.pid = 999
        agent = AgentState(run_id=1, issue="1", role="developer", process=mock_process)

        sample = ResourceSample(
            timestamp=1.0,
            cpu_percent=10.0,
            memory_rss_bytes=100,
            memory_vms_bytes=200,
            io_read_bytes=0,
            io_write_bytes=0,
            num_children=0,
        )

        mock_writer = MagicMock()
        mock_writer.flush = AsyncMock()
        agent.resource_writer = mock_writer

        mock_collector = MagicMock()
        samples_deque = deque([sample])
        mock_collector.samples = samples_deque
        agent.resource_collector = mock_collector

        call_count = 0

        async def _controlled_sleep(_delay: float) -> None:
            nonlocal call_count
            call_count += 1
            if call_count > 1:
                # Exit the loop after first flush by setting collector to None
                agent.resource_collector = None

        with patch("sova.runs.lifecycle.asyncio.sleep", side_effect=_controlled_sleep):
            await _resource_flush_loop(agent)

        mock_writer.add_sample.assert_called_once_with(sample)
        mock_writer.flush.assert_awaited_once()

    def test_cascade_constant_used_in_models(self) -> None:
        """_CASCADE_ALL_DELETE_ORPHAN constant replaces duplicated literals."""
        from sova.db.models import _CASCADE_ALL_DELETE_ORPHAN

        assert _CASCADE_ALL_DELETE_ORPHAN == "all, delete-orphan"


# ---------------------------------------------------------------------------
# Writer error-path tests
# ---------------------------------------------------------------------------


class TestResourceWriterErrorPaths:
    def test_buffer_overflow_drops_oldest(self) -> None:
        """When buffer exceeds MAX_BUFFER_SIZE, oldest samples are dropped."""
        from sova.monitoring.writer import _MAX_BUFFER_SIZE, ResourceWriter

        writer = ResourceWriter(project_dir=None, run_id=1, flush_threshold=9999)
        # Fill buffer to max + extra
        for i in range(_MAX_BUFFER_SIZE + 5):
            writer.add_sample(
                ResourceSample(
                    timestamp=float(i),
                    cpu_percent=1.0,
                    memory_rss_bytes=100,
                    memory_vms_bytes=200,
                    io_read_bytes=0,
                    io_write_bytes=0,
                    num_children=0,
                )
            )
        assert len(writer._buffer) == _MAX_BUFFER_SIZE

    @pytest.mark.asyncio
    async def test_flush_failure_requeues_samples(self) -> None:
        """When DB insert fails, samples are re-added to the buffer for retry."""
        from sova.monitoring.writer import ResourceWriter

        writer = ResourceWriter(project_dir=None, run_id=1)
        sample = ResourceSample(
            timestamp=writer._base_monotonic,
            cpu_percent=10.0,
            memory_rss_bytes=100,
            memory_vms_bytes=200,
            io_read_bytes=0,
            io_write_bytes=0,
            num_children=0,
        )
        writer.add_sample(sample)

        with patch("sova.monitoring.writer.get_session", side_effect=RuntimeError("db down")):
            await writer.flush()

        # Sample should be re-added to buffer
        assert len(writer._buffer) == 1

    @pytest.mark.asyncio
    async def test_write_summary_failure_caught(self) -> None:
        """write_summary catches DB errors gracefully."""
        from sova.monitoring.writer import ResourceWriter

        writer = ResourceWriter(project_dir=None, run_id=1)
        summary = ResourceSummary.empty()

        with patch("sova.monitoring.writer.get_session", side_effect=RuntimeError("db down")):
            with capture_logs() as logs:
                await writer.write_summary(summary)

        assert [e["event"] for e in logs if e["log_level"] == "warning"] == ["resource_writer.summary_failed"]

    @pytest.mark.asyncio
    async def test_cleanup_failure_returns_none(self) -> None:
        """cleanup_old_resources returns None on exception, never a count a caller would take as success."""
        from sova.monitoring.writer import cleanup_old_resources

        with patch("sova.monitoring.writer.get_session", side_effect=RuntimeError("db down")):
            result = await cleanup_old_resources(project_dir=None, retention_days=30)

        assert result is None

    @pytest.mark.asyncio
    async def test_flush_cancellation_requeues_samples(self) -> None:
        """CancelledError during DB write re-queues samples instead of dropping them."""
        from unittest.mock import AsyncMock

        from sova.monitoring.writer import ResourceWriter

        writer = ResourceWriter(project_dir=None, run_id=1)
        sample = ResourceSample(
            timestamp=writer._base_monotonic,
            cpu_percent=10.0,
            memory_rss_bytes=100,
            memory_vms_bytes=200,
            io_read_bytes=0,
            io_write_bytes=0,
            num_children=0,
        )
        writer.add_sample(sample)

        # Simulate CancelledError during the DB session context manager
        mock_session = AsyncMock()
        mock_session.__aenter__ = AsyncMock(side_effect=asyncio.CancelledError)
        mock_get_session = AsyncMock(return_value=mock_session)

        with patch("sova.monitoring.writer.get_session", mock_get_session):
            with pytest.raises(asyncio.CancelledError):
                await writer.flush()

        # Samples must be re-queued, not lost
        assert len(writer._buffer) == 1
