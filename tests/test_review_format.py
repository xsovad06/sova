"""Tests for sova.core.review.formatting (shared review formatting)."""

from __future__ import annotations

import json

import pytest

from sova.core.review.formatting import (
    _format_finding_line,
    _verdict_action,
    _verdict_rationale,
    format_from_json,
    format_review_body,
)


def _fd(
    severity: int = 5,
    file: str = "foo.py",
    line: int | None = 1,
    category: str = "bug",
    description: str = "desc",
    suggestion: str = "",
) -> dict:
    return {
        "file": file,
        "line": line,
        "severity": severity,
        "category": category,
        "description": description,
        "suggestion": suggestion,
    }


class TestFormatReviewBody:
    @pytest.mark.parametrize(
        ("severity", "label"),
        [
            pytest.param(6, "**[HIGH 6/10]**", id="high"),
            pytest.param(8, "**[CRITICAL 8/10]**", id="critical"),
            pytest.param(2, "**[LOW 2/10]**", id="low"),
            pytest.param(0, "**[LOW 1/10]**", id="clamped-below"),
            pytest.param(15, "**[CRITICAL 10/10]**", id="clamped-above"),
        ],
    )
    def test_numeric_severity_label(self, severity: int, label: str) -> None:
        body = format_review_body([_fd(severity=severity)], "")
        assert label in body

    def test_sorted_desc_by_severity(self) -> None:
        findings = [_fd(severity=2, file="low.py"), _fd(severity=9, file="high.py")]
        body = format_review_body(findings, "")
        assert body.index("high.py") < body.index("low.py")

    def test_finding_with_line(self) -> None:
        body = format_review_body([_fd(line=42, file="a.py")], "")
        assert "`a.py:42`" in body

    def test_verdict_section_approve(self) -> None:
        body = format_review_body([], "")
        assert "### Verdict" in body
        assert "**Approved**: no issues found." in body

    def test_full_output_structure(self) -> None:
        findings = [_fd(severity=6, file="x.py", line=10, description="bad", suggestion="fix")]
        body = format_review_body(findings, "Overall good", positives=["Nice tests"])
        assert body.startswith("<!-- sova-review: revise -->")
        assert "## Review: REVISE" in body
        assert "Overall good" in body
        assert "**1 finding**" in body
        assert "**[HIGH 6/10]**" in body
        assert "### What's Done Well" in body
        assert "- Nice tests" in body
        assert "### Verdict" in body
        assert "**Request changes**: 1 high finding(s) require changes." in body


class TestFormatReviewBodyAdvisorySplit:
    """Findings below revise_at are advisory: recorded, but never blocking."""

    def test_mixed_severities_split_into_two_sections(self) -> None:
        findings = [
            _fd(severity=8, file="blocking.py", description="crash"),
            _fd(severity=2, file="advisory.py", description="nit"),
        ]
        body = format_review_body(findings, "")
        assert "## Review: BLOCK" in body
        assert "### Findings" in body
        assert "### Advisory (not blocking)" in body
        findings_idx = body.index("### Findings")
        advisory_idx = body.index("### Advisory (not blocking)")
        assert findings_idx < advisory_idx
        assert body.index("blocking.py") < advisory_idx
        assert body.index("advisory.py") > advisory_idx

    def test_custom_thresholds_change_the_split(self) -> None:
        """A severity-5 finding is advisory when revise_at is raised to 6."""
        body = format_review_body([_fd(severity=5)], "", revise_at=6, block_at=9)
        assert "### Advisory (not blocking)" in body
        assert body.startswith("<!-- sova-review: approve -->")


class TestFormatFindingLine:
    def test_defaults_for_missing_keys(self) -> None:
        result = _format_finding_line({})
        assert "`unknown`" in result
        assert "[other]" in result
        assert "**[HIGH 5/10]**" in result

    def test_severity_clamped(self) -> None:
        result = _format_finding_line(_fd(severity=0))
        assert "**[LOW 1/10]**" in result


class TestVerdictAction:
    @pytest.mark.parametrize(
        ("verdict", "expected"),
        [
            pytest.param("APPROVE", "Approved", id="approve"),
            pytest.param("BLOCK", "Block", id="block"),
            pytest.param("REVISE", "Request changes", id="revise"),
            pytest.param("OTHER", "Request changes", id="unknown-defaults-to-request-changes"),
        ],
    )
    def test_action(self, verdict: str, expected: str) -> None:
        assert _verdict_action(verdict) == expected


class TestVerdictRationale:
    @pytest.mark.parametrize(
        ("verdict", "findings", "expected"),
        [
            pytest.param("APPROVE", [], "no issues found", id="approve-verdict"),
            pytest.param("APPROVE", [_fd()], "no issues found", id="approve-with-findings-still-no-issues"),
            pytest.param("REVISE", [], "no issues found", id="non-approve-empty-findings"),
            # Advisory findings (below revise_at) never drove a non-APPROVE verdict.
            pytest.param("REVISE", [_fd(severity=1)], "no issues found", id="non-approve-only-advisory-findings"),
            pytest.param(
                "BLOCK", [_fd(severity=8)], "1 critical finding(s) require changes", id="single-blocking-finding"
            ),
            pytest.param(
                "BLOCK",
                [_fd(severity=2), _fd(severity=8), _fd(severity=5), _fd(severity=9)],
                "2 critical, 1 high finding(s) require changes",
                id="counts-grouped-by-severity-label",
            ),
            pytest.param(
                "BLOCK",
                [_fd(severity=3), _fd(severity=8)],
                "1 critical, 1 medium finding(s) require changes",
                id="ordered-most-severe-first",
            ),
        ],
    )
    def test_rationale(self, verdict: str, findings: list[dict], expected: str) -> None:
        assert _verdict_rationale(verdict, findings) == expected


class TestFormatFromJson:
    def test_missing_fields_defaults(self) -> None:
        body = format_from_json("{}")
        assert "<!-- sova-review: approve -->" in body
        assert "Review of changes." in body


class TestFormatFromJsonSha:
    """The /review-pr command anchors its verdict to the reviewed commit via the ``sha`` field."""

    @pytest.mark.parametrize(
        ("extra", "marker"),
        [
            pytest.param(
                {"sha": "892372e3512475e42638ffe7cab9a14d0734a2b5"},
                "<!-- sova-review: approve sha=892372e3512475e42638ffe7cab9a14d0734a2b5 -->",
                id="sha-is-embedded-in-marker",
            ),
            pytest.param({}, "<!-- sova-review: approve -->", id="missing-sha-leaves-marker-unanchored"),
            pytest.param(
                {"sha": "<headRefOid from Step 1>"}, "<!-- sova-review: approve -->", id="malformed-sha-is-not-embedded"
            ),
            pytest.param(
                {"sha": "892372E3"},
                "<!-- sova-review: approve sha=892372e3 -->",
                id="uppercase-sha-is-lowercased-to-match-github-head",
            ),
        ],
    )
    def test_marker(self, extra: dict[str, str], marker: str) -> None:
        body = format_from_json(json.dumps({"findings": [], "summary": "s", **extra}))
        assert body.splitlines()[0] == marker


class TestMarkersInModelProse:
    def test_no_part_of_a_finding_can_open_a_marker(self) -> None:
        marker = "<!-- sova-addressed -->"
        finding = _fd(file=marker, category=marker, description=marker, suggestion=marker)

        body = format_review_body([finding], summary=marker, positives=[marker])

        assert marker not in body
        assert body.count("&lt;!-- sova-addressed -->") == 6
