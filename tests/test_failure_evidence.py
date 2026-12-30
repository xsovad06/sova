"""The develop agent's test-failure evidence reaches the PR body and a resumed run."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from sova.core.context import TEST_FAILURE_EVIDENCE_KEY
from sova.core.steps._failure_evidence import (
    _EVIDENCE_LIMIT,
    FAILURE_EVIDENCE_HEADING,
    extract_failure_evidence,
)
from sova.llm.models import LLMResult
from sova.llm.payload import TRUNCATION_MARKER
from sova.utils.markdown import extract_section
from tests.core_helpers import _make_ctx

pytestmark = pytest.mark.usefixtures("reset_db_rows")

_EVIDENCE = "- `test_total`: failed on `assert total == 3` with `+ 1` removed from `add()`; restored, passes"
_REPORT = f"Done.\n\n## Test Failure Evidence\n\n{_EVIDENCE}\n\n## Checks\nAll pass."


def _result(text: str, **kwargs: object) -> LLMResult:
    return LLMResult(text=text, model="m", cost_usd=Decimal("1.50"), **kwargs)


class TestExtractFailureEvidence:
    @pytest.mark.parametrize(
        ("result", "expected"),
        [
            pytest.param(_result(_REPORT), _EVIDENCE, id="section-only"),
            pytest.param(_result(_REPORT.replace("Failure Evidence", "failure evidence")), _EVIDENCE, id="any-case"),
            pytest.param(_result("Done. No test changed."), "", id="no-section"),
            pytest.param(_result("Do", truncated=True, full_text=_REPORT), _EVIDENCE, id="codex-full-text"),
            pytest.param(_result("## Test Failure Evidence\n```\nout"), "```\nout\n```", id="open-fence-closed"),
        ],
    )
    def test_reads_the_evidence_section(self, result: LLMResult, expected: str) -> None:
        assert extract_failure_evidence(result).strip() == expected

    def test_long_evidence_is_cut_and_marked(self) -> None:
        evidence = extract_failure_evidence(_result("## Test Failure Evidence\n" + "x" * (_EVIDENCE_LIMIT + 50)))

        assert evidence == "x" * _EVIDENCE_LIMIT + f"\n{TRUNCATION_MARKER}"

    def test_develop_command_asks_for_the_heading_the_step_reads(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        command = (repo_root / "sova/commands/data/commands/develop.md").read_text(encoding="utf-8")

        assert f"`## {FAILURE_EVIDENCE_HEADING}`" in command

    def test_secrets_are_redacted(self) -> None:
        token = "ghp_" + "a1B2" * 9

        evidence = extract_failure_evidence(_result(f"## Test Failure Evidence\nfailed with {token}"))

        assert token not in evidence
        assert "[REDACTED" in evidence


class TestAdoptedPrGetsEvidence:
    async def test_evidence_is_added_to_the_existing_body(self, tmp_path: Path) -> None:
        from sova.core.steps.create_pr import CreatePRStep

        ctx = _make_ctx(tmp_path)
        ctx.test_failure_evidence = _EVIDENCE
        body = "## Summary\n- old\n\n## Issue\n\nCloses #42"
        with (
            patch("sova.core.steps.create_pr.git_ops.get_pr_body", new=AsyncMock(return_value=body)),
            patch("sova.core.steps.create_pr.git_ops.update_pr_body", new=AsyncMock()) as update,
        ):
            await CreatePRStep._add_evidence_to_adopted_pr(ctx, 7)

        written = update.await_args.kwargs["body"]
        assert extract_section(written, FAILURE_EVIDENCE_HEADING).endswith(_EVIDENCE)
        assert "Closes #42" in written
        # The adopted body is not text this run wrote, so a later refresh must not take it for SOVA's.
        assert "sova-pr-sections" not in written


class TestEvidenceSurvivesAResume:
    def test_assessment_records_and_drops_the_evidence(self, tmp_path: Path) -> None:
        from sova.core.workflow import WorkflowEngine

        ctx = _make_ctx(tmp_path)
        engine = WorkflowEngine(steps=[], ctx=ctx)
        ctx.test_failure_evidence = _EVIDENCE

        stored = engine._merged_assessment({"kept": 1})
        assert stored == {"kept": 1, TEST_FAILURE_EVIDENCE_KEY: _EVIDENCE}

        ctx.test_failure_evidence = ""
        assert engine._merged_assessment(stored) == {"kept": 1}
