"""Resource monitoring queries: per-run summaries and samples, energy, capacity and cross-project metrics.

Live system metrics (psutil and the agent pool) live in ``sova.monitoring.system_metrics``.
"""

from __future__ import annotations

import asyncio
import time
from datetime import timezone
from decimal import Decimal
from pathlib import Path

import psutil
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from sova.config.loader import load_config
from sova.db.models import ResourceSampleRecord, ResourceSummaryRecord, TaskRun
from sova.monitoring.system_metrics import SystemMetricsResponse
from sova.utils.logging import get_logger

log = get_logger(component="dashboard.resources")


async def get_resource_summary(session: AsyncSession, run_id: int) -> dict | None:
    """Get the persisted resource summary for a run, or None if absent."""
    run = await session.get(TaskRun, run_id)
    if run is None:
        return None
    summary = await session.scalar(select(ResourceSummaryRecord).where(ResourceSummaryRecord.task_run_id == run_id))
    if summary is None:
        return {"run_id": run_id, "summary": None}
    return {
        "run_id": run_id,
        "summary": _summary_to_dict(summary),
    }


async def get_resource_samples(
    session: AsyncSession,
    run_id: int,
    *,
    limit: int = 500,
) -> dict | None:
    """Get time-series resource samples for a run, downsampled if needed."""
    run = await session.get(TaskRun, run_id)
    if run is None:
        return None

    stmt = (
        select(ResourceSampleRecord)
        .where(ResourceSampleRecord.task_run_id == run_id)
        .order_by(ResourceSampleRecord.sampled_at.asc())
    )
    result = await session.execute(stmt)
    all_samples = result.scalars().all()

    samples = _downsample(all_samples, limit)

    return {
        "run_id": run_id,
        "total_count": len(all_samples),
        "returned_count": len(samples),
        "samples": [_sample_to_dict(s) for s in samples],
    }


def _summary_to_dict(s: ResourceSummaryRecord) -> dict:
    # NULL CPU columns mean the run ended before its second sample (see ResourceWriter.write_summary): they
    # are served as null, never as a measured 0%, beside the memory fields of the samples that were taken.
    d = {
        "sample_count": s.sample_count,
        "peak_cpu_percent": float(s.peak_cpu_percent) if s.peak_cpu_percent is not None else None,
        "avg_cpu_percent": float(s.avg_cpu_percent) if s.avg_cpu_percent is not None else None,
        "peak_memory_rss_bytes": s.peak_memory_rss_bytes,
        "peak_memory_vms_bytes": s.peak_memory_vms_bytes,
        "total_io_read_bytes": s.total_io_read_bytes,
        "total_io_write_bytes": s.total_io_write_bytes,
        "peak_num_threads": s.peak_num_threads,
    }
    if s.energy_wh is not None:
        d["energy_wh"] = float(s.energy_wh)
        d["co2_grams"] = float(s.co2_grams) if s.co2_grams is not None else None
        d["chip_name"] = s.chip_name
        d["tdp_watts"] = float(s.tdp_watts) if s.tdp_watts is not None else None
    return d


def _sample_to_dict(s: ResourceSampleRecord) -> dict:
    ts = s.sampled_at
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return {
        "sampled_at": ts.isoformat(),
        "cpu_percent": float(s.cpu_percent) if s.cpu_percent is not None else None,
        "memory_rss_bytes": s.memory_rss_bytes,
        "memory_vms_bytes": s.memory_vms_bytes,
        "io_read_bytes": s.io_read_bytes,
        "io_write_bytes": s.io_write_bytes,
        "num_children": s.num_children,
        "num_threads": s.num_threads,
    }


def get_cross_project_metrics(project_dir: Path | None = None, slug: str | None = None) -> dict:
    """Get aggregated metrics from all SOVA dashboards on this machine.

    Reads JSON snapshots written by each dashboard's MetricsSnapshotWriter. A request with a project *slug* comes
    through a multi-project hub, which writes no snapshot: it answers from the hub's own projects instead.
    """
    from sova.monitoring.cross_project import read_cross_project_metrics, read_hub_metrics

    if slug is not None:
        return read_hub_metrics(slug)
    resolved = (project_dir or Path.cwd()).resolve()
    return read_cross_project_metrics(resolved)


# The popup polls /system/metrics on every open page; reuse a variant lookup for as long as the metrics cache does.
_VARIANT_CACHE_TTL = 3.0
_variant_cache: dict[tuple[str, frozenset[int]], tuple[float, dict[int, str]]] = {}


async def _agent_variants(run_ids: frozenset[int], project_dir: Path | None) -> dict[int, str]:
    """Each run's pipeline variant, cached briefly per project and run id set; a failed lookup is never cached."""
    from sova.dashboard.services.work_service import get_run_variants
    from sova.db.session import get_session

    key = (str(project_dir), run_ids)
    now = time.monotonic()
    cached = _variant_cache.get(key)
    if cached is not None and now - cached[0] < _VARIANT_CACHE_TTL:
        return cached[1]
    async with await get_session(project_dir=project_dir) as session, session.begin():
        variants = await get_run_variants(session, list(run_ids), project_dir)
    # One entry per project: a new run id set replaces the old one rather than piling up.
    for stale in [k for k in _variant_cache if k[0] == key[0]]:
        del _variant_cache[stale]
    _variant_cache[key] = (now, variants)
    return variants


async def with_agent_variants(metrics: SystemMetricsResponse, project_dir: Path | None = None) -> SystemMetricsResponse:
    """Return *metrics* with each agent row's ``pipeline_variant``, as the Work board's running card reads it.

    A copy is returned: ``get_system_metrics()`` caches its dict, which must stay DB-free. The variant comes from
    ``work_service.get_run_variants()``, which resolves it as the board's ``get_active_work()`` does, so the popup and
    the card cannot disagree. The agent rows are the request project's own pool, so *project_dir* is their database.
    A row without a run id, a run the lookup lacks, or a failed lookup leaves ``pipeline_variant`` as ``None``, so
    the badge names the stored role instead of a guessed variant.
    """
    agents = metrics.get("agents")
    if not agents:
        return metrics
    run_ids = frozenset(a["run_id"] for a in agents if isinstance(a.get("run_id"), int))
    variants: dict[int, str] = {}
    if run_ids:
        try:
            variants = await _agent_variants(run_ids, project_dir)
        except Exception:  # noqa: BLE001 (the popup still lists its agents without a variant)
            log.warning("resources.agent_variants_failed", exc_info=True)
    return {**metrics, "agents": [{**a, "pipeline_variant": variants.get(a.get("run_id"))} for a in agents]}


async def get_total_energy(session: AsyncSession) -> dict:
    """Get total energy consumption across all runs with energy data."""
    result = await session.execute(
        select(
            func.sum(ResourceSummaryRecord.energy_wh),
            func.sum(ResourceSummaryRecord.co2_grams),
            func.count(ResourceSummaryRecord.id),
        ).where(ResourceSummaryRecord.energy_wh.isnot(None))
    )
    row = result.one()
    total = Decimal(str(row[0])) if row[0] is not None else Decimal("0")
    total_co2 = Decimal(str(row[1])) if row[1] is not None else Decimal("0")
    return {
        "total_energy_wh": str(round(total, 4)),
        "total_co2_grams": str(round(total_co2, 4)),
        "run_count": row[2],
    }


async def get_capacity_recommendation(session: AsyncSession, project_dir: Path | None = None) -> dict:
    """Get a capacity recommendation based on historical resource data."""
    from dataclasses import asdict

    from sova.monitoring.advisor import recommend_capacity

    cfg = load_config(project_dir)
    current_max = getattr(cfg, "max_parallel_agents", 3)
    safety_margin = cfg.monitoring.safety_margin

    # Fetch historical summaries from DB
    stmt = (
        select(ResourceSummaryRecord)
        .where(
            ResourceSummaryRecord.sample_count > 0,
            ResourceSummaryRecord.avg_cpu_percent.isnot(None),
            ResourceSummaryRecord.peak_cpu_percent.isnot(None),
        )
        .order_by(ResourceSummaryRecord.created_at.desc())
        .limit(50)
    )
    records = (await session.execute(stmt)).scalars().all()
    summaries = [
        {
            "avg_cpu_percent": float(r.avg_cpu_percent),
            "peak_cpu_percent": float(r.peak_cpu_percent),
            "peak_memory_rss_bytes": r.peak_memory_rss_bytes,
        }
        for r in records
    ]
    latest_time = records[0].created_at if records else None

    # System metrics
    try:
        cpu_count = psutil.cpu_count() or 1
        mem = psutil.virtual_memory()
        cpu_percent = psutil.cpu_percent(interval=None) or 0.0
    except (psutil.Error, OSError, RuntimeError):
        log.warning("capacity.system_metrics_failed", exc_info=True)
        cpu_count = 1
        mem = None
        cpu_percent = 0.0

    total_memory = mem.total if mem else 0
    memory_percent = mem.percent if mem else 0.0

    # Cross-project metrics
    cross_cpu = 0.0
    try:
        resolved = (project_dir or Path.cwd()).resolve()
        cross = await asyncio.to_thread(get_cross_project_metrics, resolved)
        totals = cross.get("machine_totals", {})
        reported_cpu = totals.get("total_agent_cpu_percent")
        # None means no agent had a reading yet: it adds nothing to the other projects' load.
        cross_cpu = reported_cpu if reported_cpu is not None else 0.0
    except Exception:  # noqa: BLE001 (cross-project totals are optional context for the recommendation)
        log.warning("capacity.cross_project_failed", exc_info=True)

    rec = recommend_capacity(
        summaries=summaries,
        current_max=current_max,
        cpu_count=cpu_count,
        total_memory_bytes=total_memory,
        current_cpu_percent=cpu_percent,
        current_memory_percent=memory_percent,
        cross_project_cpu_percent=cross_cpu,
        safety_margin=safety_margin,
        latest_summary_time=latest_time,
    )
    return asdict(rec)


def _downsample(samples: list, limit: int) -> list:
    """Take every Nth sample to fit within limit."""
    if limit <= 0:
        raise ValueError("limit must be positive")
    if len(samples) <= limit:
        return samples
    step = len(samples) / limit
    return [samples[int(i * step)] for i in range(limit)]
