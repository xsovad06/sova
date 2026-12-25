"""The machine's memory state and the memory guard's one verdict on it (issue #1750).

``available`` memory alone misses an overloaded Mac: macOS compresses and swaps to keep it high. The kernel's own
pressure level does not, so the verdict is critical on either. This is the only place that compares available memory
with the guard's thresholds.
"""

from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass
from enum import StrEnum

import psutil

from sova.utils.logging import get_logger

log = get_logger(component="utils.memory")

_GB = 1024**3
_PRESSURE_SYSCTL = b"kern.memorystatus_vm_pressure_level"
_READ_FAILED = "memory.read_failed"


class KernelPressure(StrEnum):
    """The operating system's own memory pressure level; ``unknown`` on every system but macOS."""

    NORMAL = "normal"
    WARNING = "warning"
    CRITICAL = "critical"
    UNKNOWN = "unknown"


class MemoryLevel(StrEnum):
    """The guard's verdict: ``critical`` refuses a new agent."""

    OK = "ok"
    WARNING = "warning"
    CRITICAL = "critical"


class MemoryReason(StrEnum):
    """Which condition a verdict other than ``ok`` comes from."""

    NONE = "none"
    LOW_AVAILABLE = "low_available"
    SYSTEM_PRESSURE = "system_pressure"
    BOTH = "both"


_KERNEL_LEVELS = {1: KernelPressure.NORMAL, 2: KernelPressure.WARNING, 4: KernelPressure.CRITICAL}


@dataclass(frozen=True, slots=True)
class MemoryReading:
    """One reading of the machine; a part that could not be read is None (``unknown`` for the kernel), never 0."""

    available_bytes: int | None
    swap_used_bytes: int | None
    kernel_pressure: KernelPressure

    @property
    def available_gb(self) -> float | None:
        """Available memory for display, rounded; compare thresholds through ``memory_verdict()`` instead."""
        return None if self.available_bytes is None else round(self.available_bytes / _GB, 2)


@dataclass(frozen=True, slots=True)
class MemoryVerdict:
    level: MemoryLevel = MemoryLevel.OK
    reason: MemoryReason = MemoryReason.NONE
    message: str = ""


def read_memory(available_bytes: int | None = None) -> MemoryReading:
    """Read the machine's memory state in-process, fast enough to call from async code.

    A caller that already holds a psutil reading passes its *available_bytes*, so both describe one moment.
    """
    if available_bytes is None:
        available_bytes = _read_available_bytes()
    return MemoryReading(
        available_bytes=available_bytes,
        swap_used_bytes=_read_swap_used_bytes(),
        kernel_pressure=read_kernel_pressure(),
    )


def _read_available_bytes() -> int | None:
    try:
        return int(psutil.virtual_memory().available)
    except Exception:  # noqa: BLE001 (psutil raises OSError or its own errors and any means unknown)
        log.debug(_READ_FAILED, field="available", exc_info=True)
        return None


def _read_swap_used_bytes() -> int | None:
    try:
        return int(psutil.swap_memory().used)
    except Exception:  # noqa: BLE001 (psutil raises OSError or its own errors and any means unknown)
        log.debug(_READ_FAILED, field="swap_used", exc_info=True)
        return None


def read_kernel_pressure() -> KernelPressure:
    """macOS's memory pressure level; ``unknown`` for a failed read, an undocumented value and any other system."""
    if sys.platform != "darwin":
        return KernelPressure.UNKNOWN
    value = ctypes.c_int(0)
    size = ctypes.c_size_t(ctypes.sizeof(value))
    try:
        sysctlbyname = ctypes.CDLL(None).sysctlbyname
        sysctlbyname.argtypes = [
            ctypes.c_char_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        sysctlbyname.restype = ctypes.c_int
        status = sysctlbyname(_PRESSURE_SYSCTL, ctypes.byref(value), ctypes.byref(size), None, 0)
    except (OSError, AttributeError, ctypes.ArgumentError):
        log.debug(_READ_FAILED, field="kernel_pressure", exc_info=True)
        return KernelPressure.UNKNOWN
    if status != 0 or size.value != ctypes.sizeof(value):
        log.debug(_READ_FAILED, field="kernel_pressure", status=status, size=size.value)
        return KernelPressure.UNKNOWN
    return _KERNEL_LEVELS.get(value.value, KernelPressure.UNKNOWN)


def memory_verdict(
    reading: MemoryReading, *, enabled: bool, warn_threshold_gb: float, block_threshold_gb: float
) -> MemoryVerdict:
    """The memory guard's verdict on *reading*; ``ok`` when the guard is off.

    Unknown available memory meets no threshold, and a kernel ``warning`` alone changes nothing.
    """
    if not enabled:
        return MemoryVerdict()
    available_gb = None if reading.available_bytes is None else reading.available_bytes / _GB
    system_critical = reading.kernel_pressure is KernelPressure.CRITICAL

    if available_gb is not None and available_gb < block_threshold_gb:
        low = f"Insufficient memory: {available_gb:.2f} GB available, {block_threshold_gb:.2f} GB required"
        if system_critical:
            return MemoryVerdict(
                MemoryLevel.CRITICAL,
                MemoryReason.BOTH,
                f"{low}, and the operating system reports critical memory pressure",
            )
        return MemoryVerdict(MemoryLevel.CRITICAL, MemoryReason.LOW_AVAILABLE, low)
    if system_critical:
        return MemoryVerdict(
            MemoryLevel.CRITICAL,
            MemoryReason.SYSTEM_PRESSURE,
            "The operating system reports critical memory pressure",
        )
    if available_gb is not None and available_gb < warn_threshold_gb:
        return MemoryVerdict(
            MemoryLevel.WARNING,
            MemoryReason.LOW_AVAILABLE,
            f"Low memory: {available_gb:.2f} GB available (warn threshold: {warn_threshold_gb:.2f} GB)",
        )
    return MemoryVerdict()
