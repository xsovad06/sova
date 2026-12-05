"""Tests for cost_service aggregation: compression savings (issue #897) and estimated spend (issue #1394)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from unittest.mock import MagicMock, patch

import pytest

from sova.dashboard.services import cost_service
from sova.db.models import CostRecord, TaskRun
from sova.db.session import get_session

# Uses the shared per-worker in-memory DB, emptied before each test
# (see ``tests/conftest.py:reset_db_rows``).
pytestmark = pytest.mark.usefixtures("reset_db_rows")


async def _add_records(*records: CostRecord) -> None:
    async with await get_session() as session:
        for record in records:
            session.add(record)
        await session.commit()


async def test_summary_sums_tokens_saved() -> None:
    await _add_records(
        CostRecord(phase="develop", model="claude-sonnet-5", cost_usd=Decimal("0.1"), tokens_saved=100),
        CostRecord(phase="develop", model="claude-sonnet-5", cost_usd=Decimal("0.1"), tokens_saved=50),
        CostRecord(phase="develop", model="claude-sonnet-5", cost_usd=Decimal("0.1"), tokens_saved=None),
    )

    async with await get_session() as session:
        summary = await cost_service.get_summary(session)

    assert summary["tokens_saved"] == 150


async def test_summary_all_null_savings_coerces_to_zero() -> None:
    await _add_records(
        CostRecord(phase="triage", model="claude-sonnet-5", cost_usd=Decimal("0.1"), tokens_saved=None),
    )

    async with await get_session() as session:
        summary = await cost_service.get_summary(session)

    assert summary["tokens_saved"] == 0
    assert summary["compression_savings_usd"] == Decimal("0")


async def test_summary_savings_usd_uses_configured_model_rate() -> None:
    await _add_records(
        CostRecord(phase="develop", model="claude-sonnet-5", cost_usd=Decimal("0.1"), tokens_saved=1_000_000),
    )

    cfg = MagicMock()
    cfg.llm.model = "claude-sonnet-5"
    cfg.agent.model = "opus"

    with patch("sova.dashboard.services.cost_service.load_config", return_value=cfg):
        async with await get_session() as session:
            summary = await cost_service.get_summary(session)

    # claude-sonnet-5 input rate is $2/Mtok, so 1M tokens saved -> $2.00.
    assert summary["compression_savings_usd"] == Decimal("2")


async def test_summary_savings_usd_unknown_model_falls_back_to_zero() -> None:
    await _add_records(
        CostRecord(phase="develop", model="gpt-4o", cost_usd=Decimal("0.1"), tokens_saved=1_000_000),
    )

    cfg = MagicMock()
    cfg.llm.model = "gpt-4o"
    cfg.agent.model = "gpt-4o"

    with patch("sova.dashboard.services.cost_service.load_config", return_value=cfg):
        async with await get_session() as session:
            summary = await cost_service.get_summary(session)

    assert summary["compression_savings_usd"] == Decimal("0")


def test_compression_savings_usd_returns_zero_on_config_load_failure() -> None:
    with patch("sova.dashboard.services.cost_service.load_config", side_effect=RuntimeError("bad toml")):
        assert cost_service._compression_savings_usd(1_000_000) == Decimal("0")


async def test_estimated_share_is_reported_per_breakdown_and_in_the_summary() -> None:
    """Issue #1394: spend SOVA estimated from token counts is counted and marked, priced spend is not marked."""
    await _add_records(
        CostRecord(
            phase="develop", issue="1394", model="gpt-6.1-sol", cost_usd=Decimal("0.123"), cost_source="estimated"
        ),
        CostRecord(
            phase="develop", issue="1394", model="claude-sonnet-5", cost_usd=Decimal("0.5"), cost_source="priced"
        ),
        CostRecord(phase="triage", issue="7", model="claude-sonnet-5", cost_usd=Decimal("0.2"), cost_source=None),
    )

    async with await get_session() as session:
        summary = await cost_service.get_summary(session)
        by_model = {row["model"]: row for row in await cost_service.get_by_model(session)}
        by_issue = {row["issue"]: row for row in await cost_service.get_by_issue(session)}
        by_phase = {row["phase"]: row for row in await cost_service.get_by_phase(session)}
        by_routing = await cost_service.get_by_routing(session)

    assert summary["estimated_cost_usd"] == Decimal("0.123")
    assert (by_model["gpt-6.1-sol"]["cost_usd"], by_model["gpt-6.1-sol"]["estimated_cost_usd"]) == (
        Decimal("0.123"),
        Decimal("0.123"),
    )
    assert by_model["claude-sonnet-5"]["estimated_cost_usd"] == Decimal("0")
    assert (by_issue["1394"]["cost_usd"], by_issue["1394"]["estimated_cost_usd"]) == (
        Decimal("0.623"),
        Decimal("0.123"),
    )
    assert by_issue["7"]["estimated_cost_usd"] == Decimal("0")
    assert by_phase["develop"]["estimated_cost_usd"] == Decimal("0.123")
    assert [row["estimated_cost_usd"] for row in by_routing] == [Decimal("0.123")]


async def test_estimated_share_is_reported_for_today_the_week_and_each_day() -> None:
    """Today, the seven-day total and the daily chart carry the estimated share of their own runs only."""
    now = datetime.now(timezone.utc)
    async with await get_session() as session:
        recent = TaskRun(issue_number="1", role="developer", status="done", total_cost_usd=Decimal("1"), started_at=now)
        old = TaskRun(
            issue_number="2",
            role="developer",
            status="done",
            total_cost_usd=Decimal("2"),
            started_at=now - timedelta(days=10),
        )
        session.add_all([recent, old])
        await session.flush()
        session.add_all(
            [
                CostRecord(
                    task_run_id=recent.id,
                    phase="develop",
                    model="gpt-6.1-sol",
                    cost_usd=Decimal("0.25"),
                    cost_source="estimated",
                ),
                CostRecord(
                    task_run_id=recent.id,
                    phase="review",
                    model="claude-sonnet-5",
                    cost_usd=Decimal("0.75"),
                    cost_source="priced",
                ),
                CostRecord(
                    task_run_id=old.id,
                    phase="develop",
                    model="gpt-6.1-sol",
                    cost_usd=Decimal("2"),
                    cost_source="estimated",
                ),
            ]
        )
        await session.commit()

    async with await get_session() as session:
        summary = await cost_service.get_summary(session)
        daily = {row["date"]: row for row in await cost_service.get_daily(session)}

    assert summary["today_estimated_cost_usd"] == Decimal("0.25")
    assert summary["rolling_7d_estimated_usd"] == Decimal("0.25")
    assert summary["estimated_cost_usd"] == Decimal("2.25")
    # get_daily() buckets by SQL date() of the stored UTC started_at, not by the local zone "today" uses, so the
    # expected keys are UTC dates and cannot shift near local midnight.
    assert daily[str(now.date())]["estimated_cost_usd"] == Decimal("0.25")
    assert daily[str((now - timedelta(days=10)).date())]["estimated_cost_usd"] == Decimal("2")


async def test_a_day_without_estimated_spend_reports_zero() -> None:
    async with await get_session() as session:
        session.add(
            TaskRun(
                issue_number="3",
                role="developer",
                status="done",
                total_cost_usd=Decimal("1"),
                started_at=datetime.now(timezone.utc),
            )
        )
        await session.commit()

    async with await get_session() as session:
        [day] = await cost_service.get_daily(session)
        summary = await cost_service.get_summary(session)

    assert day["estimated_cost_usd"] == Decimal("0")
    assert summary["today_estimated_cost_usd"] == Decimal("0")
