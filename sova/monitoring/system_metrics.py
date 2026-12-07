"""Live system metrics: CPU, memory, load and each running agent's usage, read from psutil and the agent pool.

No database reads. ``get_system_metrics()`` caches its answer for three seconds per project slug and appends to a
five-minute history; the dashboard's resource endpoints and the cross-project snapshot writer both read it. The
database-backed resource history stays in the dashboard's ``resource_service``.
"""

from __future__ import annotations

import os
import threading
import time
from collections import deque
from typing import TYPE_CHECKING

import psutil

if TYPE_CHECKING:
    from sova.config.models import MemoryGuardConfig
    from sova.monitoring.collector import ResourceCollector

from sova.config.loader import load_config
from sova.runs.pool import get_project_agents
from sova.utils.logging import get_logger

log = get_logger(component="dashboard.resources")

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


def get_live_metrics(run_id: int, slug: str | None = None) -> dict | None:
    """Get live CPU/memory from the in-memory collector for a running agent."""
    pa = get_project_agents(slug)
    agent = pa.agents.get(run_id)
    if agent is None:
        return None
    cpu, mem = _extract_latest_metrics(agent.resource_collector)
    return {"run_id": run_id, "cpu_percent": cpu, "memory_rss_bytes": mem}


def get_system_info() -> dict:
    """Get static system info (CPU count, total memory)."""
    return {
        "cpu_count": psutil.cpu_count(),
        "total_memory_bytes": psutil.virtual_memory().total,
    }


def get_system_metrics(slug: str | None = None) -> dict:
    """Get real-time system metrics and per-agent resource data.

    No DB queries: reads from psutil and the in-memory agent pool.
    Results are cached for 3 seconds to avoid redundant psutil calls
    when multiple pollers hit this endpoint concurrently.
    """
    with _metrics_cache_lock:
        entry = _metrics_cache.get(slug)
        if entry is not None:
            cached_ts, cached_result = entry
            if (time.monotonic() - cached_ts) < _METRICS_CACHE_TTL:
                return cached_result

    try:
        cpu_percent: float | None = psutil.cpu_percent(interval=None)
        mem = psutil.virtual_memory()
        memory_total = mem.total
        # (total - available) matches Activity Monitor and is consistent with mem.percent.
        memory_used = mem.total - mem.available
        memory_percent = mem.percent
        cpu_count = psutil.cpu_count()
    except (psutil.Error, OSError, RuntimeError) as e:
        log.warning("system_metrics.psutil_error", error_type=type(e).__name__, exc_info=True)
        return {"available": False}

    load_avg: list[float] | None = None
    if hasattr(os, "getloadavg"):
        try:
            load_avg = list(os.getloadavg())
        except OSError:
            pass

    pa = get_project_agents(slug)
    agents = []
    for agent in pa.agents.values():
        agent_cpu, agent_mem = _extract_latest_metrics(agent.resource_collector)
        agents.append(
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

    with _history_lock:
        _system_metrics_history.append(
            {
                "cpu_percent": cpu_percent,
                "memory_percent": memory_percent,
                "timestamp": time.time(),
            }
        )

    # Memory pressure fields (cached config, no disk I/O per poll).
    memory_available_gb = round(mem.available / (1024**3), 2)
    pressure_level = "ok"
    guard = _get_memory_guard_config()
    if guard is not None and guard.enabled:
        if memory_available_gb < guard.block_threshold_gb:
            pressure_level = "critical"
        elif memory_available_gb < guard.warn_threshold_gb:
            pressure_level = "warning"

    result = {
        "available": True,
        "system": {
            "cpu_percent": cpu_percent,
            "cpu_count": cpu_count,
            "memory_total_bytes": memory_total,
            "memory_used_bytes": memory_used,
            "memory_percent": memory_percent,
            "memory_available_gb": memory_available_gb,
            "memory_pressure": pressure_level,
            "load_avg": load_avg,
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
        _metrics_cache[slug] = (now, result)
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
