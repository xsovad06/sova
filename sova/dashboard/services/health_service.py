"""Health service: dashboard wrapper around sova.utils.diagnostics's checks.

Cached per project with one lock each, so concurrent requests share one probe instead of each spawning
`claude --version`, `gh auth status` and the rest.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from sova.utils.diagnostics import DiagnosticCheck, run_all_checks
from sova.utils.logging import get_logger

log = get_logger(component="dashboard.health")

# Matches setup_service.py's _AUTH_STATUS_CACHE_TTL: long enough that a page
# load doesn't re-run every CLI/network probe on every poll.
_HEALTH_CHECKS_CACHE_TTL = 60.0
_health_checks_cache: dict[str, tuple[float, dict]] = {}
_health_checks_locks: dict[str, asyncio.Lock] = {}


async def get_health_checks(project_dir: Path) -> dict:
    """Run every diagnostic check and return a JSON-serializable summary.

    Never raises: a failure outside any one check becomes a single failed row, so the panel never blanks.
    """
    cache_key = str(project_dir.resolve())
    now = time.monotonic()
    cached = _health_checks_cache.get(cache_key)
    if cached and (now - cached[0]) < _HEALTH_CHECKS_CACHE_TTL:
        return {**cached[1], "cached": True}

    lock = _health_checks_locks.setdefault(cache_key, asyncio.Lock())
    async with lock:
        # Recheck after acquiring: another task may have refreshed while we waited.
        now = time.monotonic()
        cached = _health_checks_cache.get(cache_key)
        if cached and (now - cached[0]) < _HEALTH_CHECKS_CACHE_TTL:
            return {**cached[1], "cached": True}

        try:
            checks = await run_all_checks(project_dir)
        except Exception as exc:  # noqa: BLE001 (HTTP/UI boundary; a batch failure is one failed row, not a 500)
            log.warning("health.run_all_checks_failed", exc_info=True)
            checks = [DiagnosticCheck("health checks", False, str(exc)[:80], False)]

        result = {
            "checks": [asdict(check) for check in checks],
            "checked_at": datetime.now(timezone.utc).isoformat(),
        }

        _health_checks_cache[cache_key] = (time.monotonic(), result)
        return {**result, "cached": False}


def no_project_checks() -> dict:
    """The checks result for a server with no project: one failed, required ``project`` row, never a 500.

    A server started without a project is exactly the misconfiguration the panel exists to report, so the endpoint
    answers with this row rather than refusing the request.
    """
    check = DiagnosticCheck("project", False, "project not resolved", True)
    return {"checks": [asdict(check)], "checked_at": datetime.now(timezone.utc).isoformat(), "cached": False}


def invalidate_health_checks_cache(project_dir: Path) -> None:
    """Drop the cached health result so the next read re-probes, e.g. right after a sign-in completes."""
    _health_checks_cache.pop(str(project_dir.resolve()), None)
