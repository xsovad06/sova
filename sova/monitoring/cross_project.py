"""Cross-project metrics sharing via file-based JSON snapshots.

Each dashboard periodically writes a JSON snapshot of its resource usage to
``~/.sova/metrics/{slug}.json``.  A reader aggregates all snapshots, filtering
stale entries.  This enables the resource widget to show machine-wide resource
usage across all running SOVA dashboards.
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import psutil

from sova.config.loader import load_config
from sova.config.registry import list_projects
from sova.monitoring.system_metrics import agent_rows
from sova.runs.pool import list_all_pools
from sova.utils.logging import get_logger

log = get_logger(component="monitoring.cross_project")

_DEFAULT_METRICS_DIR = Path.home() / ".sova" / "metrics"
_WRITE_INTERVAL = 10.0  # seconds between snapshot writes
_STALE_THRESHOLD = 30.0  # seconds before a snapshot is considered stale


def _slugify(project_dir: Path) -> str:
    """Derive a filesystem-safe slug from a project directory path."""
    return str(project_dir).replace("/", "_").replace("\\", "_").strip("_")


class MetricsSnapshotWriter:
    """Periodically writes a JSON snapshot of this dashboard's metrics."""

    def __init__(
        self,
        project_dir: Path,
        project_name: str,
        dashboard_port: int,
        *,
        get_metrics_fn: Callable[[], dict[str, Any]] | None = None,
        metrics_dir: Path | None = None,
    ) -> None:
        self._project_dir = project_dir
        self._project_name = project_name
        self._dashboard_port = dashboard_port
        self._get_metrics = get_metrics_fn
        self._metrics_dir = metrics_dir or _DEFAULT_METRICS_DIR
        self._slug = _slugify(project_dir)
        self._snapshot_path = self._metrics_dir / f"{self._slug}.json"
        self._task: asyncio.Task | None = None
        self._enabled = True
        self._pid = os.getpid()

    def start(self) -> None:
        """Start the background snapshot writer."""
        try:
            self._metrics_dir.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            log.warning("cross_project.mkdir_failed", path=str(self._metrics_dir), error=str(e))
            self._enabled = False
            return

        # Write one snapshot immediately so the widget has data on startup
        try:
            self._write_snapshot()
        except Exception:  # noqa: BLE001 (cross-project metrics are optional; monitoring continues without them)
            log.warning("cross_project.initial_write_error", slug=self._slug, exc_info=True)

        self._task = asyncio.create_task(self._write_loop())
        log.info("cross_project.writer_started", slug=self._slug)

    async def stop(self) -> None:
        """Stop the writer and clean up the snapshot file."""
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None

        try:
            self._snapshot_path.unlink(missing_ok=True)
        except OSError:
            pass
        log.info("cross_project.writer_stopped", slug=self._slug)

    async def _write_loop(self) -> None:
        """Write snapshots at a fixed interval."""
        loop = asyncio.get_running_loop()
        while True:
            await asyncio.sleep(_WRITE_INTERVAL)
            try:
                # Collect metrics on the event loop thread: get_system_metrics()
                # reads pa.agents (shared dict modified only from the event loop
                # thread). Running it in an executor thread would race with
                # concurrent dict mutations (agent start/stop) and raise
                # RuntimeError: dictionary changed size during iteration.
                data = self._collect_metrics()
                if data is not None:
                    # Only the disk I/O is offloaded, no shared state accessed.
                    await loop.run_in_executor(None, self._flush_to_disk, data)
            except Exception:  # noqa: BLE001 (writer loop must survive any single-cycle error)
                log.warning("cross_project.write_error", slug=self._slug, exc_info=True)

    def _collect_metrics(self) -> dict | None:
        """Collect metrics on the event loop thread and return them, or None."""
        if not self._enabled:
            return None
        if self._get_metrics is not None:
            data = self._get_metrics()
        else:
            from sova.monitoring.system_metrics import get_system_metrics

            data = get_system_metrics()
        return data if data.get("available") else None

    def _flush_to_disk(self, data: dict) -> None:
        """Write a pre-collected metrics dict to disk atomically.

        Safe to run in a thread executor: accesses no shared mutable state.
        """
        snapshot = {
            "timestamp": time.time(),
            "pid": self._pid,
            "project_name": self._project_name,
            "project_dir": str(self._project_dir),
            "dashboard_port": self._dashboard_port,
            "system": data.get("system", {}),
            "agents": data.get("agents", []),
            "agent_slots": data.get("agent_slots", {}),
        }

        try:
            fd, tmp_path = tempfile.mkstemp(dir=str(self._metrics_dir), suffix=".tmp", prefix=self._slug)
            try:
                with os.fdopen(fd, "w") as f:
                    json.dump(snapshot, f)
                os.replace(tmp_path, str(self._snapshot_path))
            except BaseException:  # noqa: BLE001 (temp file must be removed even on KeyboardInterrupt; re-raised below)
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
                raise
        except OSError as e:
            log.warning("cross_project.atomic_write_failed", slug=self._slug, error=str(e))
            self._enabled = False

    def _write_snapshot(self) -> None:
        """Write a single metric snapshot atomically (used by start() and tests)."""
        data = self._collect_metrics()
        if data is not None:
            self._flush_to_disk(data)


def read_cross_project_metrics(
    current_project_dir: Path,
    *,
    metrics_dir: Path | None = None,
) -> dict:
    """Read and aggregate metrics from all running SOVA dashboards.

    Returns a dict with:
      - ``this_project``: metrics for the current project (or None)
      - ``other_projects``: list of metrics from other projects
      - ``machine_totals``: aggregated machine-wide totals
    """
    mdir = metrics_dir or _DEFAULT_METRICS_DIR
    current_slug = _slugify(current_project_dir)
    now = time.time()

    this_project: dict | None = None
    other_projects: list[dict] = []

    if not mdir.is_dir():
        return {
            "this_project": None,
            "other_projects": [],
            "machine_totals": _empty_totals(),
        }

    for path in mdir.glob("*.json"):
        snapshot = _read_snapshot(path, now)
        if snapshot is None:
            continue

        slug = path.stem
        if slug == current_slug:
            this_project = snapshot
        else:
            other_projects.append(snapshot)

    all_projects = ([this_project] if this_project else []) + other_projects
    totals = _aggregate_totals(all_projects)

    return {
        "this_project": this_project,
        "other_projects": other_projects,
        "machine_totals": totals,
    }


# An idle hub project's agent limit, per (slug, directory): (when read, the limit or None for a config that failed).
_IDLE_LIMIT_TTL = 30.0
_idle_limit_cache: dict[tuple[str, str], tuple[float, int | None]] = {}
_idle_limit_lock = threading.Lock()


def _idle_project_limit(slug: str, path: Path) -> int | None:
    """``max_parallel_agents`` for a registered project with no pool this session, or None when its config fails.

    Remembered for ``_IDLE_LIMIT_TTL`` seconds, a failure included, so every open tab's poll does not re-run
    ``load_config()`` (or re-raise a broken config's validation error) for each idle project.
    """
    key = (slug, str(path))
    now = time.monotonic()
    with _idle_limit_lock:
        entry = _idle_limit_cache.get(key)
        if entry is not None and (now - entry[0]) < _IDLE_LIMIT_TTL:
            return entry[1]
    limit: int | None
    try:
        limit = load_config(path).max_parallel_agents
    except Exception:  # noqa: BLE001 (one unloadable project must not hide the hub's other projects)
        log.debug("cross_project.hub_config_load_failed", slug=slug, exc_info=True)
        limit = None
    with _idle_limit_lock:
        _idle_limit_cache[key] = (now, limit)
    return limit


def read_hub_metrics(current_slug: str) -> dict:
    """The same answer as ``read_cross_project_metrics()``, for a multi-project hub, from its in-memory agent pools.

    Lists every registered project whose directory exists and that has a pool or a config that loads (as the hub's
    startup does), with "0 agents" for one whose pool has not been created this session. *current_slug* is
    ``this_project`` (None when that project is skipped); the rest are ``other_projects``. No snapshot file is read,
    so a single-project dashboard running beside the hub is not listed.
    """
    pools = list_all_pools()
    kept: list[tuple[str, Path, list[dict], int]] = []
    for slug, path_str in list_projects().items():
        path = Path(path_str)
        if not path.is_dir():
            log.debug("cross_project.hub_project_missing", slug=slug, path=path_str)
            continue
        pa = pools.get(slug)
        if pa is not None:
            # A live pool answers without the config, so a config broken while agents run still counts them.
            agents = agent_rows(pa)
            max_agents: int | None = pa.max_concurrent
        else:
            agents = []
            max_agents = _idle_project_limit(slug, path)
            if max_agents is None:
                continue
        kept.append((slug, path, agents, max_agents))
    # Two listed projects in directories of the same name ("~/work/api", "~/oss/api") are told apart by their
    # unique slug; a project skipped above is not listed, so it never forces a slug on a live one.
    basename_counts = Counter(path.name for _, path, _, _ in kept)
    this_project: dict | None = None
    other_projects: list[dict] = []
    for slug, path, agents, max_agents in kept:
        entry = {
            "project_name": path.name if basename_counts[path.name] == 1 else slug,
            "project_dir": str(path),
            "dashboard_port": None,
            "agents": agents,
            "agent_slots": {"used": len(agents), "max": max_agents},
            "system": {},
            "age_seconds": 0.0,
        }
        if slug == current_slug:
            this_project = entry
        else:
            other_projects.append(entry)

    all_projects = ([this_project] if this_project else []) + other_projects
    return {
        "this_project": this_project,
        "other_projects": other_projects,
        "machine_totals": _aggregate_totals(all_projects),
    }


def _read_snapshot(path: Path, now: float) -> dict | None:
    """Read and validate a single snapshot file. Returns None if stale or corrupt."""
    try:
        raw = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None

    if not isinstance(data, dict):
        return None

    # Fast-path: if the writing process is dead, the snapshot is stale
    pid = data.get("pid")
    if isinstance(pid, int) and not psutil.pid_exists(pid):
        return None

    ts = data.get("timestamp")
    if not isinstance(ts, (int, float)):
        return None

    age = now - ts
    if age > _STALE_THRESHOLD:
        return None

    return {
        "project_name": data.get("project_name", "Unknown"),
        "project_dir": data.get("project_dir", ""),
        "dashboard_port": data.get("dashboard_port"),
        "agents": data.get("agents", []),
        "agent_slots": data.get("agent_slots", {}),
        "system": data.get("system", {}),
        "age_seconds": round(age, 1),
    }


def _aggregate_totals(projects: list[dict]) -> dict:
    """Aggregate resource totals across all projects."""
    if not projects:
        return _empty_totals()

    total_agents_used = 0
    total_agents_max = 0
    total_agent_cpu = 0.0
    agents_seen = 0
    agents_measured = 0
    total_agent_memory = 0

    for p in projects:
        slots = p.get("agent_slots", {})
        total_agents_used += slots.get("used", 0)
        total_agents_max += slots.get("max", 0)
        for agent in p.get("agents", []):
            cpu = agent.get("cpu_percent")
            mem = agent.get("memory_rss_bytes")
            agents_seen += 1
            if isinstance(cpu, (int, float)):
                total_agent_cpu += cpu
                agents_measured += 1
            if isinstance(mem, (int, float)):
                total_agent_memory += int(mem)

    return {
        "project_count": len(projects),
        "total_agents_used": total_agents_used,
        "total_agents_max": total_agents_max,
        # None, not 0.0, when agents run but none has a CPU reading yet (every one is in its first interval).
        "total_agent_cpu_percent": None if agents_seen and not agents_measured else round(total_agent_cpu, 1),
        "total_agent_memory_bytes": total_agent_memory,
        # How many of the running agents the CPU total covers: it sums only agents past their first interval.
        "agents_with_cpu_reading": agents_measured,
        "agents_running": agents_seen,
    }


def _empty_totals() -> dict:
    return {
        "project_count": 0,
        "total_agents_used": 0,
        "total_agents_max": 0,
        "total_agent_cpu_percent": 0.0,
        "total_agent_memory_bytes": 0,
    }
