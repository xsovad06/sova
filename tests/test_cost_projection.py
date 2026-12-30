"""Tests for cost_service.get_monthly_projection (monthly cost projection)."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from sova.dashboard.services import cost_service
from sova.db.models import TaskRun
from sova.db.session import get_session

# Uses the shared per-worker in-memory DB, emptied before each test
# (see ``tests/conftest.py:reset_db_rows``).
pytestmark = pytest.mark.usefixtures("reset_db_rows")


@pytest.fixture
async def session() -> AsyncSession:
    async with await get_session() as sess:
        yield sess


async def test_insufficient_data_when_no_cost(session: AsyncSession) -> None:
    result = await cost_service.get_monthly_projection(session)
    assert result["insufficient_data"] is True
    assert result["projected_monthly_usd"] == Decimal("0")
    assert result["observed_days"] == 0


async def test_single_day_projection_does_not_crash(session: AsyncSession) -> None:
    now = datetime.now(timezone.utc)
    session.add(
        TaskRun(
            issue_number="1",
            role="developer",
            status="done",
            total_cost_usd=Decimal("3.00"),
            started_at=now,
        )
    )
    await session.commit()

    result = await cost_service.get_monthly_projection(session)
    assert result["insufficient_data"] is False
    assert result["observed_days"] == 1
    assert result["projected_monthly_usd"] == Decimal("90.00")
