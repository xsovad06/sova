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
    MemoryReading,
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


def _verdict(available_gb: float | None, kernel: KernelPressure, *, enabled: bool = True) -> MemoryVerdict:
    available = None if available_gb is None else int(available_gb * _GB)
    reading = MemoryReading(available, None, kernel)
    return memory_verdict(reading, enabled=enabled, warn_threshold_gb=3.0, block_threshold_gb=1.5)


class TestMemoryVerdict:
    @pytest.mark.parametrize("available_gb", [0.5, None])
    def test_a_disabled_guard_is_ok(self, available_gb: float | None) -> None:
        assert _verdict(available_gb, KernelPressure.CRITICAL, enabled=False) == MemoryVerdict()
