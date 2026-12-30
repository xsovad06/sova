"""Tests for sova.supervisor.gates.review_completed."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from sova.supervisor.gates.review_completed import (
    _has_human_approval,
    _has_sova_label,
    check_review_completed_gate,
)


class TestHasSovaLabel:
    def test_empty_labels(self) -> None:
        assert _has_sova_label([]) is False


class TestHasHumanApproval:
    def test_no_pr_data(self) -> None:
        assert _has_human_approval(None) is False

    def test_not_approved(self) -> None:
        assert _has_human_approval({"review_decision": "CHANGES_REQUESTED"}) is False

    def test_approved_with_human_reviewer(self) -> None:
        pr = {
            "review_decision": "APPROVED",
            "latest_reviews": [{"state": "APPROVED", "author": {"type": "User"}}],
        }
        assert _has_human_approval(pr) is True

    def test_mixed_reviews_human_and_bot(self) -> None:
        pr = {
            "review_decision": "APPROVED",
            "latest_reviews": [
                {"state": "COMMENTED", "author": {"type": "Bot"}},
                {"state": "APPROVED", "author": {"type": "User"}},
            ],
        }
        assert _has_human_approval(pr) is True

    def test_real_gh_cli_shape_has_no_type_field(self) -> None:
        """`gh pr list --json latestReviews` only returns author.login, never type/__typename.

        CodeRabbit's real (non-App) login has no `[bot]` suffix, so bot detection
        must fall back to the known-authors allowlist, not a type discriminator.
        """
        pr = {
            "review_decision": "APPROVED",
            "latest_reviews": [{"state": "APPROVED", "author": {"login": "coderabbitai"}}],
        }
        assert _has_human_approval(pr) is False


class TestCheckReviewCompletedGate:
    @pytest.mark.asyncio
    async def test_revise_review_marker_still_satisfies_gate(self, tmp_path: Path) -> None:
        """Documents the known residual gap (module docstring): source 2 is verdict-blind
        by design (issue #993 scope excludes reworking _has_review_marker(), overlaps #991),
        so a "revise" marker still satisfies the gate even though the matching sova:revise
        label (source 1) would not."""
        verdict = {
            "has_sova_review": True,
            "verdict": "revise",
            "finding_count": 4,
            "reviewed_at": "2026-01-01",
            "run_status": "done",
        }
        with patch(
            "sova.work.verdict.resolve_sova_verdict",
            new_callable=AsyncMock,
            return_value=verdict,
        ):
            result = await check_review_completed_gate(
                42,
                labels=[],
                pr_number=100,
                project_dir=tmp_path,
                pr_data={"thread_total": 0, "thread_resolved": 0},
            )
        assert result is None

    @pytest.mark.asyncio
    async def test_blocks_with_unresolved_threads_despite_sova_label(self, tmp_path: Path) -> None:
        """Unresolved review threads block integration even with an approved label."""
        pr_data = {"thread_total": 3, "thread_resolved": 1}
        result = await check_review_completed_gate(
            42,
            labels=["sova:approved"],
            pr_number=100,
            project_dir=tmp_path,
            pr_data=pr_data,
        )
        assert result is not None
        assert result.gate == "review_completed"
        assert "unresolved" in result.detail.lower()

    @pytest.mark.asyncio
    async def test_passes_with_human_approval(self, tmp_path: Path) -> None:
        verdict = {"has_sova_review": False, "verdict": None}
        pr_data = {
            "review_decision": "APPROVED",
            "latest_reviews": [{"state": "APPROVED", "author": {"type": "User"}}],
            "thread_total": 0,
            "thread_resolved": 0,
        }
        with patch(
            "sova.work.verdict.resolve_sova_verdict",
            new_callable=AsyncMock,
            return_value=verdict,
        ):
            result = await check_review_completed_gate(
                42,
                labels=[],
                pr_number=100,
                project_dir=tmp_path,
                pr_data=pr_data,
            )
        assert result is None

    @pytest.mark.asyncio
    async def test_db_error_falls_through(self, tmp_path: Path) -> None:
        with patch(
            "sova.work.verdict.resolve_sova_verdict",
            new_callable=AsyncMock,
            side_effect=Exception("DB error"),
        ):
            result = await check_review_completed_gate(
                42,
                labels=[],
                pr_number=100,
                project_dir=tmp_path,
                pr_data={"thread_total": 0, "thread_resolved": 0},
            )
        assert result is not None
        assert result.gate == "review_completed"

    @pytest.mark.asyncio
    async def test_passes_with_no_pr_data_fetched(self, tmp_path: Path) -> None:
        """No pr_data at all (e.g. a transient enrichment failure) is treated as
        zero unresolved threads and falls through to the other review sources,
        rather than blocking outright."""
        result = await check_review_completed_gate(
            42,
            labels=["sova:approved"],
            pr_number=100,
            project_dir=tmp_path,
            pr_data=None,
        )
        assert result is None

    @pytest.mark.asyncio
    async def test_blocks_with_unresolvable_thread_counts(self, tmp_path: Path) -> None:
        """pr_data present but thread_total/thread_resolved explicitly None (API
        fetch succeeded but data is unusable) is genuinely unknown and must fail
        closed, distinctly from a genuine zero-unresolved-threads result."""
        result = await check_review_completed_gate(
            42,
            labels=["sova:approved"],
            pr_number=100,
            project_dir=tmp_path,
            pr_data={"thread_total": None, "thread_resolved": None},
        )
        assert result is not None
        assert result.gate == "review_completed"
        assert "unknown" in result.detail.lower()
