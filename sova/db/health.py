"""The bounded database probe behind the readiness checks.

``check_db_health()`` runs ``SELECT 1`` under a timeout, so a locked or slow database fails the probe fast instead of
hanging it. The dashboard's ``/healthz`` and ``SOVAServer``'s ``/api/health`` both call it. The log component stays
``dashboard.app``, where the probe used to live, so existing log queries keep matching.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from sova.db.session import get_session
from sova.utils.logging import get_logger

log = get_logger(component="dashboard.app")

# A locked/slow DB must fail fast rather than hang the probe.
_HEALTHZ_DB_TIMEOUT = 2.0  # seconds; a timeout counts as a failed DB check


async def check_db_health(project_dir: Path | None = None, timeout: float = _HEALTHZ_DB_TIMEOUT) -> str:
    """Run a bounded ``SELECT 1`` so a locked/slow DB fails fast instead of hanging."""
    from sqlalchemy import text

    async def _probe() -> None:
        async with await get_session(project_dir=project_dir) as session:
            await session.execute(text("SELECT 1"))

    try:
        await asyncio.wait_for(_probe(), timeout=timeout)
        return "ok"
    except Exception:  # noqa: BLE001 (health probe reports any failure as unhealthy)
        log.warning("healthz.db_check_failed", project_dir=str(project_dir) if project_dir else None, exc_info=True)
        return "fail"
