"""The shared memory reader and the memory guard's verdict (issue #1750)."""

from __future__ import annotations

import ctypes
import sys
import types
from collections.abc import Callable

import psutil
import pytest

# Bound here, at import: conftest's autouse _fixed_host_memory replaces the module's own name during every test.
from sova.utils.memory import (
    KernelPressure,
    MemoryLevel,
    MemoryReading,
    MemoryReason,
    MemoryVerdict,
    memory_verdict,
    read_kernel_pressure,
    read_memory,
)
from tests.conftest import skip_in_agent_sandbox

_GB = 1024**3


def _fake_sysctl(*, value: int = 1, status: int = 0, size: int = 4) -> Callable[..., int]:
    """A ``sysctlbyname`` that writes *value* and *size* into the caller's buffers, as libc does."""

    def sysctlbyname(name: bytes, out: object, out_size: object, new: object, new_size: int) -> int:
        assert name == b"kern.memorystatus_vm_pressure_level"
        out._obj.value = value  # type: ignore[attr-defined]
        out_size._obj.value = size  # type: ignore[attr-defined]
        return status

    return sysctlbyname


class TestReadKernelPressure:
    @pytest.fixture(autouse=True)
    def _macos(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(sys, "platform", "darwin")

    @pytest.mark.parametrize(
        ("sysctl", "expected"),
        [
            pytest.param(_fake_sysctl(value=1), KernelPressure.NORMAL, id="normal"),
            pytest.param(_fake_sysctl(value=2), KernelPressure.WARNING, id="warning"),
            pytest.param(_fake_sysctl(value=4), KernelPressure.CRITICAL, id="critical"),
            pytest.param(_fake_sysctl(value=0), KernelPressure.UNKNOWN, id="zero"),
            pytest.param(_fake_sysctl(value=3), KernelPressure.UNKNOWN, id="undocumented"),
            pytest.param(_fake_sysctl(value=1, status=-1), KernelPressure.UNKNOWN, id="call-failed"),
            pytest.param(_fake_sysctl(value=1, size=8), KernelPressure.UNKNOWN, id="unexpected-size"),
        ],
    )
    def test_each_kernel_answer(
        self, monkeypatch: pytest.MonkeyPatch, sysctl: Callable[..., int], expected: KernelPressure
    ) -> None:
        monkeypatch.setattr(ctypes, "CDLL", lambda _name: types.SimpleNamespace(sysctlbyname=sysctl))
        assert read_kernel_pressure() is expected

    def test_a_missing_symbol_is_unknown(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(ctypes, "CDLL", lambda _name: types.SimpleNamespace())
        assert read_kernel_pressure() is KernelPressure.UNKNOWN

    def test_another_system_is_unknown_without_a_call(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def refuse(_name: object) -> None:
            pytest.fail("the kernel level is read on macOS only")

        monkeypatch.setattr(sys, "platform", "linux")
        monkeypatch.setattr(ctypes, "CDLL", refuse)
        assert read_kernel_pressure() is KernelPressure.UNKNOWN


@pytest.mark.skipif(sys.platform != "darwin", reason="the sysctl exists on macOS only")
@skip_in_agent_sandbox("the memory pressure sysctl")
def test_the_real_macos_call_answers_a_documented_level() -> None:
    assert read_kernel_pressure() is not KernelPressure.UNKNOWN


class TestReadMemory:
    @pytest.fixture(autouse=True)
    def _machine(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(psutil, "virtual_memory", lambda: types.SimpleNamespace(available=8 * _GB))
        monkeypatch.setattr(psutil, "swap_memory", lambda: types.SimpleNamespace(used=0))
        monkeypatch.setattr("sova.utils.memory.read_kernel_pressure", lambda: KernelPressure.WARNING)

    def test_reads_all_three_and_keeps_a_zero(self) -> None:
        assert read_memory() == MemoryReading(8 * _GB, 0, KernelPressure.WARNING)

    @pytest.mark.parametrize(
        ("source", "expected"),
        [
            ("virtual_memory", MemoryReading(None, 0, KernelPressure.WARNING)),
            ("swap_memory", MemoryReading(8 * _GB, None, KernelPressure.WARNING)),
        ],
    )
    def test_a_failed_read_leaves_the_others(
        self, monkeypatch: pytest.MonkeyPatch, source: str, expected: MemoryReading
    ) -> None:
        def fail() -> None:
            raise OSError("host_statistics64 failed")

        monkeypatch.setattr(psutil, source, fail)
        assert read_memory() == expected

    def test_the_callers_own_reading_is_not_taken_again(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(psutil, "virtual_memory", lambda: pytest.fail("read twice"))
        assert read_memory(0).available_bytes == 0

    @pytest.mark.parametrize(("available", "expected"), [(None, None), (0, 0.0), (int(1.234 * _GB), 1.23)])
    def test_available_gb(self, available: int | None, expected: float | None) -> None:
        assert MemoryReading(available, None, KernelPressure.UNKNOWN).available_gb == expected


def _verdict(available_gb: float | None, kernel: KernelPressure, *, enabled: bool = True) -> MemoryVerdict:
    available = None if available_gb is None else int(available_gb * _GB)
    reading = MemoryReading(available, None, kernel)
    return memory_verdict(reading, enabled=enabled, warn_threshold_gb=3.0, block_threshold_gb=1.5)


_LOW = MemoryReason.LOW_AVAILABLE
_NOT_CRITICAL = [KernelPressure.NORMAL, KernelPressure.WARNING, KernelPressure.UNKNOWN]


class TestMemoryVerdict:
    @pytest.mark.parametrize("kernel", _NOT_CRITICAL)
    @pytest.mark.parametrize(
        ("available_gb", "level", "reason"),
        [
            (1.49, MemoryLevel.CRITICAL, _LOW),
            (1.5, MemoryLevel.WARNING, _LOW),
            (2.99, MemoryLevel.WARNING, _LOW),
            (3.0, MemoryLevel.OK, MemoryReason.NONE),
            (8.0, MemoryLevel.OK, MemoryReason.NONE),
            (None, MemoryLevel.OK, MemoryReason.NONE),
        ],
    )
    def test_without_critical_pressure_the_thresholds_decide(
        self, kernel: KernelPressure, available_gb: float | None, level: MemoryLevel, reason: MemoryReason
    ) -> None:
        verdict = _verdict(available_gb, kernel)
        assert (verdict.level, verdict.reason) == (level, reason)

    @pytest.mark.parametrize(
        ("available_gb", "reason"),
        [
            (1.49, MemoryReason.BOTH),
            (1.5, MemoryReason.SYSTEM_PRESSURE),
            (2.0, MemoryReason.SYSTEM_PRESSURE),
            (8.0, MemoryReason.SYSTEM_PRESSURE),
            (None, MemoryReason.SYSTEM_PRESSURE),
        ],
    )
    def test_critical_pressure_is_always_critical(self, available_gb: float | None, reason: MemoryReason) -> None:
        verdict = _verdict(available_gb, KernelPressure.CRITICAL)
        assert (verdict.level, verdict.reason) == (MemoryLevel.CRITICAL, reason)

    @pytest.mark.parametrize("available_gb", [0.5, None])
    def test_a_disabled_guard_is_ok(self, available_gb: float | None) -> None:
        assert _verdict(available_gb, KernelPressure.CRITICAL, enabled=False) == MemoryVerdict()

    @pytest.mark.parametrize(
        ("available_gb", "kernel", "names_low", "names_system"),
        [
            (0.5, KernelPressure.UNKNOWN, True, False),
            (2.0, KernelPressure.UNKNOWN, True, False),
            (2.0, KernelPressure.CRITICAL, False, True),
            (0.5, KernelPressure.CRITICAL, True, True),
        ],
    )
    def test_the_message_names_only_the_conditions_that_hold(
        self, available_gb: float, kernel: KernelPressure, names_low: bool, names_system: bool
    ) -> None:
        message = _verdict(available_gb, kernel).message
        assert (f"{available_gb:.2f} GB available" in message) is names_low
        assert ("operating system reports critical memory pressure" in message) is names_system
