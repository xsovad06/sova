"""Memory pressure gate: blocks when available memory is too low or the operating system reports critical pressure."""

from __future__ import annotations

from sova.config.models import MemoryGuardConfig
from sova.supervisor.gates import BlockReason
from sova.utils.logging import get_logger
from sova.utils.memory import MemoryLevel, memory_verdict, read_memory

log = get_logger(component="supervisor.gates.memory_pressure")


def check_memory_pressure_gate(memory_guard: MemoryGuardConfig) -> BlockReason | None:
    """Check system memory pressure. Fail-open if available memory cannot be read."""
    try:
        if not memory_guard.enabled:
            return None
        reading = read_memory()
        if reading.available_bytes is None:
            log.debug("memory_gate.check_failed", reason="available memory unreadable")
        verdict = memory_verdict(
            reading,
            enabled=memory_guard.enabled,
            warn_threshold_gb=memory_guard.warn_threshold_gb,
            block_threshold_gb=memory_guard.block_threshold_gb,
        )
        if verdict.level is MemoryLevel.CRITICAL:
            return BlockReason(gate="memory", detail=verdict.message)
        if verdict.level is MemoryLevel.WARNING:
            log.warning(
                "memory_pressure.warn",
                available_gb=reading.available_gb,
                warn_threshold_gb=memory_guard.warn_threshold_gb,
            )
    except Exception:  # noqa: BLE001 (gates fail open: an unevaluable gate must not block progression)
        log.debug("memory_gate.check_failed", exc_info=True)

    return None
