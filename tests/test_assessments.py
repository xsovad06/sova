"""Tests for sova.knowledge.assessments: local suitability record CRUD."""

from __future__ import annotations

import pytest

from sova.db.session import get_session
from sova.knowledge.assessments import (
    get_latest_assessments,
    set_assessment,
)

# Uses the shared per-worker in-memory DB, emptied before each test
# (see ``tests/conftest.py:reset_db_rows``).
pytestmark = pytest.mark.usefixtures("reset_db_rows")


class TestGetLatestAssessmentsBatch:
    """Batched reader for `queue_maintenance`: one query instead of one per candidate."""

    async def test_empty_input_returns_empty_without_querying(self) -> None:
        async with await get_session() as session:
            result = await get_latest_assessments(session, issue_numbers=[], project_slug="owner/repo")
        assert result == {}

    async def test_scoped_to_project_slug(self) -> None:
        async with await get_session() as session:
            await set_assessment(
                session, issue_number="1", project_slug="other/repo", suitability="human_only", reasoning="r1"
            )
            result = await get_latest_assessments(session, issue_numbers=["1"], project_slug="owner/repo")
        assert result == {}
