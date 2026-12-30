"""Tests for _build_finding_summary in the reviewer role."""

from __future__ import annotations

from sova.core.review.comments import ReviewFinding, ReviewResult
from sova.roles.reviewer import _build_finding_summary


class TestBuildFindingSummary:
    def test_empty_review(self) -> None:
        review = ReviewResult()
        summary = _build_finding_summary(review)
        assert summary == {
            "total": 0,
            "actionable": 0,
            "by_severity": {"critical": 0, "high": 0, "medium": 0, "low": 0},
        }

    def test_all_actionable(self) -> None:
        review = ReviewResult(
            findings=[
                ReviewFinding(file="a.py", severity=9, category="bug", description="critical bug"),
                ReviewFinding(file="b.py", severity=6, category="style", description="style issue"),
                ReviewFinding(file="c.py", severity=3, category="nit", description="nit"),
            ]
        )
        summary = _build_finding_summary(review)
        assert summary["total"] == 3
        assert summary["actionable"] == 3
        assert summary["by_severity"]["critical"] == 1
        assert summary["by_severity"]["high"] == 1
        assert summary["by_severity"]["medium"] == 1
