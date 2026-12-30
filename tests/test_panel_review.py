"""Tests for sova.core.review.panel: combined and per-dimension review panel."""

from __future__ import annotations

import json
from decimal import Decimal
from unittest.mock import AsyncMock, patch

import pytest

from sova.adapters.base import Task, TaskState
from sova.config.models import ReviewPanelConfig
from sova.core.review.panel import (
    _DIMENSION_PROMPTS,
    _build_combined_prompt,
    _build_dimension_prompt,
    _parse_multi_dimension_findings,
    deduplicate_findings,
    run_panel_review,
)
from sova.llm.models import LLMResult
from sova.roles.reviewer import ReviewFinding, ReviewResult

# Uses the shared per-worker in-memory DB, emptied before each test
# (see ``tests/conftest.py:reset_db_rows``).
pytestmark = pytest.mark.usefixtures("reset_db_rows")


def _task() -> Task:
    return Task(id="42", title="Test issue", body="Some description", state=TaskState.IN_REVIEW)


def _finding(
    file: str = "foo.py",
    line: int | None = 10,
    severity: int = 5,
    category: str = "correctness",
    description: str = "Issue found",
) -> ReviewFinding:
    return ReviewFinding(file=file, line=line, severity=severity, category=category, description=description)


def _llm_response(findings: list[dict] | None = None, summary: str = "OK") -> str:
    return json.dumps({"findings": findings or [], "summary": summary})


def _combined_response(findings: list[dict] | None = None, summaries: dict[str, str] | None = None) -> str:
    return json.dumps({"findings": findings or [], "summaries": summaries or {}})


def _chunked_diff() -> str:
    """A diff large enough to split into two chunks at the file boundary."""
    return "diff --git a/a.py b/a.py\n" + "x" * 110_000 + "\ndiff --git a/b.py b/b.py\n" + "y" * 110_000


async def _run(panel_config: ReviewPanelConfig, **kwargs) -> ReviewResult:
    """Run the panel over a one-file diff; kwargs override the defaults."""
    kwargs.setdefault("diff", "small diff")
    kwargs.setdefault("files", ["a.py"])
    return await run_panel_review(task=_task(), panel_config=panel_config, **kwargs)


# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------


class TestDeduplicateFindings:
    def test_no_duplicates(self) -> None:
        findings = [
            _finding(file="a.py", line=10, category="correctness"),
            _finding(file="b.py", line=10, category="correctness"),
        ]
        result = deduplicate_findings(findings)
        assert len(result) == 2

    def test_same_file_line_category_deduplicates(self) -> None:
        findings = [
            _finding(file="a.py", line=10, severity=5, category="correctness"),
            _finding(file="a.py", line=12, severity=8, category="correctness"),
        ]
        result = deduplicate_findings(findings, line_proximity=3)
        assert len(result) == 1
        assert result[0].severity == 8  # keeps higher severity

    def test_different_category_same_line_kept(self) -> None:
        findings = [
            _finding(file="a.py", line=10, category="correctness"),
            _finding(file="a.py", line=10, category="security"),
        ]
        result = deduplicate_findings(findings)
        assert len(result) == 2


# ---------------------------------------------------------------------------
# Dimension prompt building
# ---------------------------------------------------------------------------


class TestBuildDimensionPrompt:
    def test_includes_body_without_spec(self) -> None:
        prompt = _build_dimension_prompt("correctness", _task(), "diff", ["a.py"])
        assert "Some description" in prompt

    def test_all_known_dimensions_have_prompts(self) -> None:
        for dim in ["correctness", "security", "error_handling", "design", "test_coverage"]:
            assert dim in _DIMENSION_PROMPTS

    def test_omits_addressed_block_when_none(self) -> None:
        prompt = _build_dimension_prompt("correctness", _task(), "diff", ["a.py"], addressed_findings=None)
        assert "Already Addressed" not in prompt


# ---------------------------------------------------------------------------
# Panel review integration
# ---------------------------------------------------------------------------


class TestRunPanelReview:
    async def test_critical_finding_in_single_dimension_group_stops_later_groups(self) -> None:
        """A lone dimension takes the per-dimension path but still short-circuits the panel."""
        panel_config = ReviewPanelConfig(
            enabled=True,
            dimensions=["correctness", "security", "design"],
            dimension_models={"correctness": "opus"},
        )
        critical = [{"file": "a.py", "line": 1, "severity": 10, "category": "correctness", "description": "Critical"}]

        task_types: list[str] = []

        async def mock_invoke(prompt, *, model=None, task_type=None, cwd=None, **kwargs):
            task_types.append(task_type or "")
            return LLMResult(text=_llm_response(critical), model="opus", cost_usd=Decimal("0.05"))

        with patch("sova.core.review.panel.invoke", side_effect=mock_invoke):
            result = await _run(panel_config)

        assert task_types == ["review_correctness"]
        assert result.findings[0].severity == 10

    async def test_unknown_category_finding_is_kept(self) -> None:
        """A category outside the requested dimensions is reported, not dropped."""
        panel_config = ReviewPanelConfig(enabled=True, dimensions=["correctness", "security"])
        findings = [{"file": "a.py", "line": 5, "severity": 6, "category": "performance", "description": "Slow"}]
        llm_result = LLMResult(text=_combined_response(findings), model="sonnet", cost_usd=Decimal("0.01"))

        with patch("sova.core.review.panel.invoke", new_callable=AsyncMock, return_value=llm_result):
            result = await _run(panel_config)

        assert [f.category for f in result.findings] == ["performance"]

    async def test_flat_summary_attributed_to_group(self) -> None:
        """A flat summary string is kept under a joined dimension label."""
        panel_config = ReviewPanelConfig(enabled=True, dimensions=["correctness", "security"])
        llm_result = LLMResult(text=_llm_response([], "Looks clean"), model="sonnet", cost_usd=Decimal("0.01"))

        with patch("sova.core.review.panel.invoke", new_callable=AsyncMock, return_value=llm_result):
            result = await _run(panel_config)

        assert result.summary == "correctness+security: Looks clean"

    async def test_no_dimensions_makes_no_calls(self) -> None:
        """An empty dimension list produces no groups and no LLM calls."""
        panel_config = ReviewPanelConfig(enabled=True, dimensions=[])

        with patch("sova.core.review.panel.invoke", new_callable=AsyncMock) as mock_invoke:
            result = await _run(panel_config)

        mock_invoke.assert_not_awaited()
        assert result.findings == []
        assert result.summary == "All dimensions report no issues: code looks good."

    async def test_one_dimension_failing_still_counts_as_a_partial_review(self) -> None:
        from sova.utils.review_markers import reviewed_nothing

        panel_config = ReviewPanelConfig(enabled=True, combined=False, dimensions=["correctness", "security"])

        async def mock_invoke(prompt, *, model=None, task_type=None, cwd=None, **kwargs):
            if "security" in (task_type or ""):
                raise RuntimeError("LLM unavailable")
            return LLMResult(text=_llm_response([], ""), model="sonnet", cost_usd=Decimal("0.01"))

        with patch("sova.core.review.panel.invoke", side_effect=mock_invoke):
            result = await _run(panel_config)

        assert result.unreviewed_files
        assert result.summary.startswith("LLM review unavailable for part of the diff")
        assert reviewed_nothing(result.summary) is False

    async def test_critical_finding_stops_later_chunks(self) -> None:
        """A critical finding in chunk 1 skips every remaining chunk."""
        panel_config = ReviewPanelConfig(enabled=True, dimensions=["correctness", "security"])
        critical = [{"file": "a.py", "line": 1, "severity": 9, "category": "correctness", "description": "Critical"}]
        llm_result = LLMResult(text=_combined_response(critical), model="sonnet", cost_usd=Decimal("0.01"))

        call_count = 0

        async def mock_invoke(prompt, *, model=None, task_type=None, cwd=None, **kwargs):
            nonlocal call_count
            call_count += 1
            return llm_result

        with patch("sova.core.review.panel.invoke", side_effect=mock_invoke):
            result = await _run(panel_config, diff=_chunked_diff())

        # Chunk 1 alone: the second chunk is never reviewed.
        assert call_count == 1
        assert result.total_cost == Decimal("0.01")
        assert result.summary.split("\n\n") == [
            "Part 1 of 2: no summary was reported.",
            "1 of 2 parts of the diff were reviewed in full; the rest were not: "
            "a critical finding stopped the review, leaving unfinished: b.py.",
        ]

    @pytest.mark.parametrize("combined", [True, False])
    async def test_critical_finding_inside_the_last_part_is_named_as_the_gap(self, combined: bool) -> None:
        """Every part was started, so only the last part's missing dimension shows that the stop cut it short."""
        panel_config = ReviewPanelConfig(enabled=True, combined=combined, dimensions=["correctness", "security"])
        critical = [{"file": "b.py", "line": 1, "severity": 9, "category": "correctness", "description": "Critical"}]

        async def mock_invoke(prompt: str, *, task_type: str | None = None, **kwargs: object) -> LLMResult:
            last_part = "part 2 of 2" in prompt
            findings = critical if last_part else []
            summaries = {"correctness": "bad"} if last_part else {"correctness": "ok", "security": "ok"}
            text = (
                _combined_response(findings, summaries)
                if task_type == "review_panel"
                else _llm_response(findings, "bad" if last_part else "ok")
            )
            return LLMResult(text=text, model="sonnet", cost_usd=Decimal("0.01"))

        with patch("sova.core.review.panel.invoke", side_effect=mock_invoke):
            result = await _run(panel_config, diff=_chunked_diff(), files=["a.py", "b.py"])

        assert result.summary.split("\n\n") == [
            "Part 1 of 2: correctness: ok | security: ok",
            "Part 2 of 2 (partly reviewed): correctness: bad",
            "1 of 2 parts of the diff were reviewed in full; the rest were not: "
            "a critical finding stopped the review, leaving unfinished: b.py.",
        ]

    async def test_critical_stop_with_no_reported_dimension_still_names_the_unfinished_files(self) -> None:
        panel_config = ReviewPanelConfig(enabled=True, combined=True, dimensions=["correctness", "security"])
        critical = [{"file": "a.py", "line": 1, "severity": 9, "category": "correctness", "description": "Critical"}]
        text = json.dumps({"findings": critical, "summaries": {"correctness": None}})

        async def mock_invoke(prompt: str, **kwargs: object) -> LLMResult:
            return LLMResult(text=text, model="sonnet", cost_usd=Decimal("0.01"))

        with patch("sova.core.review.panel.invoke", side_effect=mock_invoke):
            result = await _run(panel_config, diff=_chunked_diff(), files=["a.py", "b.py"])

        assert result.summary.split("\n\n") == [
            "Part 1 of 2 (partly reviewed): no summary was reported.",
            "0 of 2 parts of the diff were reviewed in full; the rest were not: "
            "a critical finding stopped the review, leaving unfinished: a.py, b.py.",
        ]

    @pytest.mark.parametrize("findings", [None, ["not a finding"]])
    async def test_combined_response_with_malformed_findings_is_reviewed_again(self, findings: object) -> None:
        panel_config = ReviewPanelConfig(enabled=True, dimensions=["correctness", "security"])
        task_types: list[str] = []

        async def mock_invoke(prompt, *, model=None, task_type=None, cwd=None, **kwargs):
            task_types.append(task_type or "")
            if task_type == "review_panel":
                text = json.dumps({"findings": findings, "summary": "I could not perform this review."})
                return LLMResult(text=text, model="sonnet", cost_usd=Decimal("0.01"))
            return LLMResult(text=_llm_response([]), model="sonnet", cost_usd=Decimal("0.01"))

        with patch("sova.core.review.panel.invoke", side_effect=mock_invoke):
            await _run(panel_config)

        assert task_types == ["review_panel", "review_correctness", "review_security"]

    async def test_combined_response_missing_a_dimension_marks_chunk_unreviewed_when_retry_fails(self) -> None:
        panel_config = ReviewPanelConfig(enabled=True, dimensions=["correctness", "security"])

        async def mock_invoke(
            prompt: str, *, model: str | None = None, task_type: str | None = None, cwd: object = None, **kwargs: object
        ) -> LLMResult:
            text = _combined_response([], {"correctness": "clean"}) if task_type == "review_panel" else "no review"
            return LLMResult(text=text, model="sonnet", cost_usd=Decimal("0.01"))

        with patch("sova.core.review.panel.invoke", side_effect=mock_invoke):
            result = await _run(panel_config)

        assert result.unreviewed_files == ["a.py"]

    async def test_addressed_findings_threaded_to_first_chunk_only(self) -> None:
        """Addressed findings appear in prompts for chunk 0 but not subsequent chunks."""
        panel_config = ReviewPanelConfig(enabled=True, dimensions=["correctness"])
        llm_result = LLMResult(text=_llm_response([], "Clean"), model="sonnet", cost_usd=Decimal("0.005"))
        addressed = [{"source": "SonarCloud", "severity": "MAJOR", "file_path": "a.py", "message": "Fix this"}]

        captured_prompts: list[str] = []

        async def mock_invoke(prompt, *, model=None, task_type=None, cwd=None, **kwargs):
            captured_prompts.append(prompt)
            return llm_result

        with patch("sova.core.review.panel.invoke", side_effect=mock_invoke):
            await _run(panel_config, diff=_chunked_diff(), addressed_findings=addressed)

        assert len(captured_prompts) >= 2
        assert "Already Addressed" in captured_prompts[0]
        assert "SonarCloud" in captured_prompts[0]
        # Subsequent chunks should NOT include addressed findings
        for prompt in captured_prompts[1:]:
            assert "Already Addressed" not in prompt


# ---------------------------------------------------------------------------
# Combined prompt building
# ---------------------------------------------------------------------------


class TestBuildCombinedPrompt:
    def test_unknown_dimension_uses_generic_focus(self) -> None:
        prompt = _build_combined_prompt(["foo_dimension"], _task(), "diff", ["a.py"])
        assert "### foo_dimension" in prompt
        assert "Any foo_dimension issues" in prompt

    def test_severity_threshold_interpolated(self) -> None:
        prompt = _build_combined_prompt(["correctness"], _task(), "diff", ["a.py"], revise_at=4)
        assert "severity 4 or above block the PR" in prompt

    def test_includes_issue_criteria_regardless_of_spec(self) -> None:
        task = Task(
            id="42",
            title="Test issue",
            body="## Out of Scope / Constraints\n\nDo NOT touch unrelated files.\n",
            state=TaskState.IN_REVIEW,
        )
        spec = {"Solution": "Do X"}
        prompt = _build_combined_prompt(["correctness"], task, "diff", ["a.py"], spec_sections=spec)
        assert "Do NOT touch unrelated files." in prompt
        assert "follow this over Spec Context on any conflict" in prompt


# ---------------------------------------------------------------------------
# Combined response parsing
# ---------------------------------------------------------------------------


class TestParseMultiDimensionFindings:
    def test_non_dict_summaries_ignored(self) -> None:
        response = _parse_multi_dimension_findings(json.dumps({"findings": [], "summaries": "clean"}))
        assert response.parsed
        assert response.summaries == {}


# ---------------------------------------------------------------------------
# Model grouping
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# ReviewerRole integration with panel mode
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


class TestReviewPanelConfig:
    def test_unknown_dimension_warns(self) -> None:
        import warnings

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            ReviewPanelConfig(dimensions=["correctness", "typo_dim"])
            assert len(w) == 1
            assert "typo_dim" in str(w[0].message)
