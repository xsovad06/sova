"""One tier per issue (sova.core.issue_tier): the spec's rating, else research's, else the keyword heuristic's."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import select

from sova.config.models import ProjectConfig
from sova.core.context import COMPLEXITY_KEY, ExecutionContext
from sova.core.issue_tier import TierSource, research_tier, resolve_issue_tier, spec_tier
from sova.core.spec_utils import parse_spec, spec_complexity
from sova.core.steps.base import BaseStep, GateCheckResult, StepResult
from sova.core.workflow import WorkflowEngine
from sova.db.models import TaskRun
from sova.db.session import get_session
from sova.llm.complexity import ComplexityTier

# Issue #1373's shape: triage guessed complex, research read the code and said moderate, and the research text
# says "No migration", which the keyword heuristic counts as a migration (complex).
_TRIAGED_AND_RESEARCHED = (
    "## Objective\nStore only a resumed run's own spend.\n\n"
    "## Triage Assessment\n**Complexity**: complex\n\n"
    "## Research\n\n**Issue**: Store only a resumed run's own spend\n**Complexity**: moderate\n\n"
    "### Data Model Changes\n\nNone required. No migration, no backfill.\n"
)


def _write_spec(project_dir: Path, number: str, complexity_line: str) -> Path:
    specs = project_dir / ".claude" / "specs"
    specs.mkdir(parents=True, exist_ok=True)
    path = specs / f"{number}-store-only-a-resumed-run.md"
    path.write_text(
        f"# Spec: Store only a resumed run's own spend\n\n**Status**: draft\n{complexity_line}\n\n"
        "## Problem\n\n**Complexity**: epic\n",
        encoding="utf-8",
    )
    return path


def _resolve(project_dir: Path, body: str, *, title: str = "Store spend", labels: list[str] | None = None):
    return resolve_issue_tier("1373", title=title, body=body, labels=labels, project_dir=project_dir)


class TestResolveIssueTier:
    def test_spec_rating_outranks_research(self, tmp_path: Path) -> None:
        _write_spec(tmp_path, "1373", "**Complexity**: simple")
        resolved = _resolve(tmp_path, _TRIAGED_AND_RESEARCHED)
        assert (resolved.tier, resolved.source) == (ComplexityTier.SIMPLE, TierSource.SPEC)

    def test_spec_placeholder_falls_through_to_research(self, tmp_path: Path) -> None:
        _write_spec(tmp_path, "1373", "**Complexity**: simple | moderate | complex")
        assert _resolve(tmp_path, _TRIAGED_AND_RESEARCHED).source is TierSource.RESEARCH

    def test_unreadable_spec_falls_through_to_research(self, tmp_path: Path) -> None:
        _write_spec(tmp_path, "1373", "**Complexity**: simple").write_bytes(b"**Complexity**: \xff\xfe simple")
        assert _resolve(tmp_path, _TRIAGED_AND_RESEARCHED).source is TierSource.RESEARCH

    def test_an_empty_issue_is_moderate_by_heuristic(self, tmp_path: Path) -> None:
        resolved = _resolve(tmp_path, "", title="")
        assert (resolved.tier, resolved.source) == (ComplexityTier.MODERATE, TierSource.HEURISTIC)


class TestResearchTierUnrated:
    def test_a_research_section_without_a_tier_is_logged(self) -> None:
        """The heuristic then answers in research's place, so the dropped rating must leave a trace."""
        from unittest.mock import patch

        with patch("sova.core.issue_tier.log") as log:
            assert research_tier("## Research\n**Complexity**: simple | moderate | complex\n") is None
        log.warning.assert_called_once_with(
            "issue_tier.research_unrated", issue=None, value="simple | moderate | complex"
        )


class TestSpecComplexity:
    @pytest.mark.parametrize("line", ["**Complexity**: simple | moderate | complex", "**Complexity**: medium", ""])
    def test_no_real_tier_is_none_and_the_spec_page_shows_unknown(self, line: str) -> None:
        text = f"# Spec: x\n\n{line}\n\n## Problem\n"
        assert spec_complexity(text) is None
        assert parse_spec(text, Path("1-x.md"), "1")["complexity"] == "unknown"

    def test_spec_page_and_resolver_name_the_same_tier(self, tmp_path: Path) -> None:
        path = _write_spec(tmp_path, "1373", "**Complexity**: Moderate")
        assert parse_spec(path.read_text(encoding="utf-8"), path, "1373")["complexity"] == "moderate"
        assert spec_tier("1373", tmp_path) == ComplexityTier.MODERATE


class TestTierIsRecordedOnTheRun:
    @pytest.mark.usefixtures("reset_db_rows")
    @pytest.mark.asyncio
    async def test_engine_persists_the_tier_and_its_source_in_assessment_json(self, tmp_path: Path) -> None:
        """So a run's cost and review rounds can later be compared by the tier it was routed by."""

        class AssessingStep(BaseStep):
            name = "assessing"

            async def execute(self, ctx: ExecutionContext) -> StepResult:
                ctx.complexity, ctx.complexity_source = ComplexityTier.MODERATE, TierSource.SPEC.value
                return StepResult(success=True, summary="ok")

            async def validate_output(self, ctx: ExecutionContext) -> GateCheckResult:
                return GateCheckResult(passed=True)

        ctx = ExecutionContext(
            project_dir=tmp_path,
            config=ProjectConfig(github_user="u", github_repo="o/r"),
            adapter=AsyncMock(),
            issue_number="42",
            role="developer",
        )
        engine = WorkflowEngine(steps=[AssessingStep()], ctx=ctx)
        assert (await engine.run()).success

        async with await get_session(ctx.project_dir) as session:
            run = (await session.execute(select(TaskRun).where(TaskRun.id == engine._task_run_id))).scalar_one()
        assert run.assessment_json[COMPLEXITY_KEY] == {"tier": "moderate", "source": "spec"}


class TestClearedConfidenceIsNotKept:
    @staticmethod
    def _engine(tmp_path: Path, score: int | None) -> WorkflowEngine:
        ctx = ExecutionContext(
            project_dir=tmp_path,
            config=ProjectConfig(github_user="u", github_repo="o/r"),
            adapter=AsyncMock(),
            issue_number="42",
            role="developer",
        )
        ctx.confidence_score = score
        ctx.confidence_details = {"risks": []} if score is not None else None
        return WorkflowEngine(steps=[], ctx=ctx)

    def test_a_cleared_score_drops_the_stored_one_and_keeps_other_fields(self, tmp_path: Path) -> None:
        stored = {"confidence_score": 95, "confidence_details": {"risks": []}, "suitability": "ok"}
        assert self._engine(tmp_path, None)._merged_assessment(stored) == {"suitability": "ok"}

    @pytest.mark.parametrize("score", [0, 82])
    def test_a_valid_score_including_zero_is_stored(self, tmp_path: Path, score: int) -> None:
        stored = {"confidence_score": 95, "suitability": "ok"}
        merged = self._engine(tmp_path, score)._merged_assessment(stored)
        assert merged["confidence_score"] == score
        assert merged["suitability"] == "ok"
