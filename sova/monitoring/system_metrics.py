"""Live system metrics: CPU, memory, load and each running agent's usage, read from psutil and the agent pool.

No database reads. ``get_system_metrics()`` caches its answer for three seconds per project slug, and every project
shares one psutil reading per three seconds, which is what the five-minute history records. The dashboard's resource
endpoints and the cross-project snapshot writer both read it. The database-backed resource history stays in the
dashboard's ``resource_service``.
"""

from __future__ import annotations

import os
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import TYPE_CHECKING, NotRequired, TypedDict, TypeVar

import psutil

if TYPE_CHECKING:
    from sova.config.models import MemoryGuardConfig
    from sova.monitoring.collector import ResourceCollector

from sova.config.context import get_project_slug
from sova.config.loader import load_config
from sova.runs.pool import ProjectAgents, get_project_agents
from sova.utils.logging import get_logger
from sova.utils.memory import KernelPressure, MemoryLevel, MemoryReason, MemoryVerdict, memory_verdict, read_memory

log = get_logger(component="dashboard.resources")

_T = TypeVar("_T")


class SystemMetricsAgentRow(TypedDict):
    """One running agent's latest resource reading (``agent_rows()``).

    ``run_id`` and ``issue`` admit None like the same pool's ``ActiveAgentEntry``: a command run may carry no issue,
    and ``resource_service.with_agent_variants()`` tolerates a row without a run id rather than failing the poll.
    """

    run_id: int | None
    issue: str | None
    role: str
    # None here; the dashboard fills it from the run's database row (resource_service.with_agent_variants).
    pipeline_variant: str | None
    cpu_percent: float | None
    memory_rss_bytes: int | None


class SystemMetricsMachine(TypedDict):
    """The machine-wide reading in ``get_system_metrics()``; a part that could not be read is None."""

    cpu_percent: float | None
    cpu_count: int | None
    memory_total_bytes: int | None
    memory_used_bytes: int | None
    memory_percent: float | None
    memory_available_gb: float | None
    # The memory guard's verdict and its cause; both "ok"/"none" while the guard is off.
    memory_pressure: MemoryLevel
    memory_pressure_reason: MemoryReason
    # The machine's own state, reported whatever the guard says.
    kernel_pressure: KernelPressure
    swap_used_bytes: int | None
    load_avg: list[float] | None


class SystemMetricsAgentSlots(TypedDict):
    """How many of the project's agent slots are in use."""

    used: int
    max: int


class SystemMetricsResponse(TypedDict):
    """``get_system_metrics()``, as ``GET /resources/system/metrics`` returns it.

    When neither CPU, memory nor the kernel's pressure level can be read the payload is ``{"available": false}`` alone.
    """

    available: bool
    system: NotRequired[SystemMetricsMachine]
    agents: NotRequired[list[SystemMetricsAgentRow]]
    agent_slots: NotRequired[SystemMetricsAgentSlots]


_SYSTEM_HISTORY_MAX = 60

_system_metrics_history: deque[dict] = deque(maxlen=_SYSTEM_HISTORY_MAX)


def _get_memory_guard_config() -> MemoryGuardConfig | None:
    """Return the MemoryGuardConfig loaded fresh from project config.

    Reads from disk on each call so banner thresholds stay in sync with the
    agent spawn gate (which also calls ``load_config`` directly).
    """
    try:
        from sova.config.context import get_project_dir

        cfg = load_config(get_project_dir())
        return cfg.memory_guard
    except Exception:  # noqa: BLE001 (memory guard is optional; monitoring runs without it)
        log.warning("system_metrics.memory_guard_load_failed", exc_info=True)
        return None


_history_lock = threading.Lock()

_METRICS_CACHE_TTL = 3.0
_metrics_cache: dict[str | None, tuple[float, dict]] = {}
_metrics_cache_lock = threading.Lock()
# The shared machine reading's entry in ``_metrics_cache``; a NUL byte keeps it apart from any project slug.
_MACHINE_CACHE_KEY = "\0machine"


def get_live_metrics(run_id: int, slug: str | None = None) -> dict | None:
    """Get live CPU/memory from the in-memory collector for a running agent."""
    pa = get_project_agents(slug)
    agent = pa.agents.get(run_id)
    if agent is None:
        return None
    cpu, mem = _extract_latest_metrics(agent.resource_collector)
    return {"run_id": run_id, "cpu_percent": cpu, "memory_rss_bytes": mem}


def agent_rows(pa: ProjectAgents) -> list[SystemMetricsAgentRow]:
    """One row per running agent in *pa*: its run, issue, role and latest CPU and memory reading."""
    rows: list[SystemMetricsAgentRow] = []
    # Iterate a copy: this can run in a worker thread while the event loop starts or stops an agent.
    for agent in pa.agents.copy().values():
        agent_cpu, agent_mem = _extract_latest_metrics(agent.resource_collector)
        rows.append(
            {
                "run_id": agent.run_id,
                "issue": agent.issue,
                "role": agent.role,
                # Set by the dashboard (resource_service.with_agent_variants): the variant needs the run's DB row.
                "pipeline_variant": None,
                "cpu_percent": agent_cpu,
                "memory_rss_bytes": agent_mem,
            }
        )
    return rows


def get_system_info() -> dict:
    """Get static system info (CPU count, total memory)."""
    return {
        "cpu_count": psutil.cpu_count(),
        "total_memory_bytes": psutil.virtual_memory().total,
    }


def _read_or_none(field: str, read: Callable[[], _T]) -> _T | None:  # noqa: UP047 (type-hints.sh misses PEP 695)
    """One psutil reading, or None (logged) when it fails, so it never hides the others."""
    try:
        return read()
    except (psutil.Error, OSError, RuntimeError) as e:
        log.warning("system_metrics.psutil_error", field=field, error_type=type(e).__name__, exc_info=True)
        return None


def _sample_machine() -> dict | None:
    """The machine-wide reading every project's answer shares, or None when nothing in it could be read.

    Each part fails on its own: the memory guard refuses a start on the kernel's level alone, so a failed psutil
    read must not hide the reason.

    Taken at most once per TTL however many projects poll (a hub serves several), and only a fresh reading
    appends to the history: so N open project tabs neither fill the sparkline history N times faster nor
    shorten ``cpu_percent(interval=None)``'s measuring window. Cached in ``_metrics_cache`` under
    ``_MACHINE_CACHE_KEY`` so clearing that cache forces a fresh reading too. The lock is held while sampling
    (``interval=None`` does not block), so concurrent pollers take one reading between them.
    """
    with _metrics_cache_lock:
        entry = _metrics_cache.get(_MACHINE_CACHE_KEY)
        if entry is not None and (time.monotonic() - entry[0]) < _METRICS_CACHE_TTL:
            return entry[1]
        cpu_percent = _read_or_none("cpu_percent", lambda: psutil.cpu_percent(interval=None))
        mem = _read_or_none("memory", psutil.virtual_memory)
        memory = read_memory(mem.available if mem is not None else None)
        if cpu_percent is None and memory.available_bytes is None and memory.kernel_pressure is KernelPressure.UNKNOWN:
            return None

        load_avg: list[float] | None = None
        if hasattr(os, "getloadavg"):
            try:
                load_avg = list(os.getloadavg())
            except OSError:
                pass

        sample = {
            "cpu_percent": cpu_percent,
            "cpu_count": _read_or_none("cpu_count", psutil.cpu_count),
            "memory_total_bytes": mem.total if mem is not None else None,
            # (total - available) matches Activity Monitor and is consistent with mem.percent.
            "memory_used_bytes": mem.total - mem.available if mem is not None else None,
            "memory_percent": mem.percent if mem is not None else None,
            "memory": memory,
            "load_avg": load_avg,
        }
        with _history_lock:
            _system_metrics_history.append(
                {"cpu_percent": cpu_percent, "memory_percent": sample["memory_percent"], "timestamp": time.time()}
            )
        _metrics_cache[_MACHINE_CACHE_KEY] = (time.monotonic(), sample)
        return sample


def get_system_metrics(slug: str | None = None) -> SystemMetricsResponse:
    """Get real-time system metrics and per-agent resource data.

    No DB queries: reads from psutil and the in-memory agent pool.
    Results are cached for 3 seconds per project to avoid redundant work
    when multiple pollers hit this endpoint concurrently; the psutil reading
    itself is shared by every project (``_sample_machine()``).
    """
    # Keyed by the project the answer is for: with no slug, a hub request reads its own project's pool.
    cache_key = slug if slug is not None else get_project_slug()
    with _metrics_cache_lock:
        entry = _metrics_cache.get(cache_key)
        if entry is not None:
            cached_ts, cached_result = entry
            if (time.monotonic() - cached_ts) < _METRICS_CACHE_TTL:
                return cached_result

    sample = _sample_machine()
    if sample is None:
        return {"available": False}

    pa = get_project_agents(slug)
    agents = agent_rows(pa)

    # Memory pressure fields (cached config, no disk I/O per poll).
    memory = sample["memory"]
    guard = _get_memory_guard_config()
    verdict = (
        memory_verdict(
            memory,
            enabled=guard.enabled,
            warn_threshold_gb=guard.warn_threshold_gb,
            block_threshold_gb=guard.block_threshold_gb,
        )
        if guard is not None
        else MemoryVerdict()
    )

    result: SystemMetricsResponse = {
        "available": True,
        "system": {
            "cpu_percent": sample["cpu_percent"],
            "cpu_count": sample["cpu_count"],
            "memory_total_bytes": sample["memory_total_bytes"],
            "memory_used_bytes": sample["memory_used_bytes"],
            "memory_percent": sample["memory_percent"],
            "memory_available_gb": memory.available_gb,
            "memory_pressure": verdict.level,
            "memory_pressure_reason": verdict.reason,
            "kernel_pressure": memory.kernel_pressure,
            "swap_used_bytes": memory.swap_used_bytes,
            "load_avg": sample["load_avg"],
        },
        "agents": agents,
        "agent_slots": {
            "used": len(pa.agents),
            "max": pa.max_concurrent,
        },
    }
    with _metrics_cache_lock:
        now = time.monotonic()
        expired = [k for k, (ts, _) in _metrics_cache.items() if (now - ts) >= _METRICS_CACHE_TTL]
        for k in expired:
            del _metrics_cache[k]
        # Stamped with the machine reading's time when that is older, so the project answer and the reading it
        # reuses expire together instead of the answer serving the same reading for up to twice the TTL.
        machine_entry = _metrics_cache.get(_MACHINE_CACHE_KEY)
        _metrics_cache[cache_key] = (min(now, machine_entry[0]) if machine_entry is not None else now, result)
    return result


def get_system_metrics_history() -> list[dict]:
    """Return the accumulated system metrics history (up to 5 minutes)."""
    with _history_lock:
        return list(_system_metrics_history)


def _extract_latest_metrics(collector: ResourceCollector | None) -> tuple[float | None, int | None]:
    """Extract latest CPU and memory from a resource collector."""
    if collector is None or not collector.samples:
        return None, None
    latest = collector.samples[-1]
    return latest.cpu_percent, latest.memory_rss_bytes
