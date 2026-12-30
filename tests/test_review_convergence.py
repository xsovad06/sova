"""The review loop converges: later rounds block only on serious findings, a review gap re-runs once,
an unverifiable blocking finding is advisory, and a review that reviewed nothing is not a round."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import ValidationError

from sova.adapters.base import Task, TaskState
from sova.config.models import ProjectConfig, ReviewConfig
from sova.core.context import ExecutionContext
from sova.core.review.comments import (
    UNVERIFIED_EVIDENCE_PREFIX,
    ReviewFinding,
    ReviewResult,
    _build_review_prompt,
    verify_evidence,
)
from sova.llm.models import LLMResult
from sova.roles.reviewer import ReviewerRole, _review_next_action

# Captured at import, before tests/conftest.py's autouse stand-in replaces the method for the run.
_REAL_IS_REREVIEW = ReviewerRole._is_rereview

_ADDRESSED = [{"source": "sova-review", "file": "a.py", "description": "fixed"}]


def _ctx(tmp_path: Path, pr_number: int | None = 7) -> ExecutionContext:
    adapter = AsyncMock()
    adapter.get_state.return_value = TaskState.IN_REVIEW
    adapter.get_task.return_value = Task(
        id="42", title="Test issue", body="Some description", state=TaskState.IN_REVIEW
    )
    return ExecutionContext(
        project_dir=tmp_path,
        config=ProjectConfig(),
        adapter=adapter,
        issue_number="42",
        role="reviewer",
        pr_number=pr_number,
    )


class TestReviewConfigReviseAt:
    def test_rereview_uses_the_higher_threshold(self) -> None:
        cfg = ReviewConfig()
        assert (cfg.revise_at(rereview=False), cfg.revise_at(rereview=True)) == (3, 5)

    def test_rereview_threshold_above_block_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="rereview_revise_severity"):
            ReviewConfig(rereview_revise_severity=8, block_severity=7)


class TestIsRereview:
    @pytest.mark.parametrize(
        ("cycles", "addressed", "expected"),
        [(1, [], True), (0, [], False), (0, _ADDRESSED, False)],
        ids=["fix-marker", "first-round", "issue-keyed-findings-from-another-pr"],
    )
    async def test_pr_fix_markers_decide(self, tmp_path: Path, cycles: int, addressed: list, expected: bool) -> None:
        """The PR's own markers win over the handoff, whose DB fallback is keyed by issue, not PR."""
        history = {"address_cycles": cycles}
        with patch.object(ReviewerRole, "_review_history", new=AsyncMock(return_value=history)):
            assert await _REAL_IS_REREVIEW(ReviewerRole(), _ctx(tmp_path), addressed) is expected

    @pytest.mark.parametrize("failure", [AsyncMock(return_value=None), AsyncMock(side_effect=RuntimeError("gh"))])
    @pytest.mark.parametrize("addressed", [[], _ADDRESSED])
    async def test_unreadable_history_falls_back_to_addressed_findings(
        self, tmp_path: Path, failure: AsyncMock, addressed: list
    ) -> None:
        with patch.object(ReviewerRole, "_review_history", new=failure):
            assert await _REAL_IS_REREVIEW(ReviewerRole(), _ctx(tmp_path), addressed) is bool(addressed)

    async def test_no_pr_number_skips_the_lookup(self, tmp_path: Path) -> None:
        lookup = AsyncMock()
        with patch.object(ReviewerRole, "_review_history", new=lookup):
            assert await _REAL_IS_REREVIEW(ReviewerRole(), _ctx(tmp_path, pr_number=None), _ADDRESSED) is True
        lookup.assert_not_awaited()


class TestRereviewThreshold:
    async def _review(self, tmp_path: Path, *, rereview: bool) -> tuple[object, str, str]:
        """Run one review returning a single medium (4) finding; return the run's ctx, prompt and next action."""
        ctx = _ctx(tmp_path, pr_number=99)
        shared_config = ctx.config
        finding = {
            "file": "a.py",
            "line": 1,
            "severity": 4,
            "category": "testing",
            "description": "d",
            "suggestion": "f",
        }
        llm_result = LLMResult(
            text=json.dumps({"findings": [finding], "summary": "s"}), model="m", cost_usd=Decimal("0")
        )
        with (
            patch.object(ReviewerRole, "_is_rereview", new=AsyncMock(return_value=rereview)),
            patch(
                "sova.roles.reviewer.get_pr_branch_and_head_sha",
                new_callable=AsyncMock,
                return_value=("feat/issue-42", "abc123"),
            ),
            patch("sova.roles.reviewer.get_pr_diff", new_callable=AsyncMock, return_value="diff"),
            patch("sova.roles.reviewer.get_pr_files", new_callable=AsyncMock, return_value=["a.py"]),
            patch("sova.roles.reviewer.get_pr_head_sha", new_callable=AsyncMock, return_value="abc123"),
            patch("sova.core.review.run.invoke", new_callable=AsyncMock, return_value=llm_result) as invoke,
            patch("sova.roles.reviewer.write_handoff", new_callable=AsyncMock),
            patch("sova.roles.reviewer.write_handoff_file", new_callable=MagicMock) as handoff,
        ):
            result = await ReviewerRole().execute(ctx)
        assert result.success
        assert shared_config.review.revise_severity == 3, "the shared config must not be mutated"
        return ctx, invoke.call_args.args[0], handoff.call_args.args[1].details["next_action"]

    async def test_first_round_blocks_on_a_medium_finding(self, tmp_path: Path) -> None:
        ctx, prompt, next_action = await self._review(tmp_path, rereview=False)
        assert ctx.config.review.revise_severity == 3
        assert "Findings at severity 3 or above block" in prompt
        assert next_action == "address_review"

    async def test_rereview_records_a_medium_finding_as_advisory(self, tmp_path: Path) -> None:
        ctx, prompt, next_action = await self._review(tmp_path, rereview=True)
        assert ctx.config.review.revise_severity == 5
        assert "Findings at severity 5 or above block" in prompt
        assert next_action != "address_review"


class TestRereviewPrompt:
    """The later-round instruction follows the PR's re-review decision, not whether findings were retained."""

    TASK = Task(id="1", title="T", body="b", state=TaskState.BACKLOG)
    EXTERNAL = [{"source": "sonarcloud", "severity": "MAJOR", "file_path": "a.py", "message": "m"}]

    def test_rereview_with_findings_says_earlier_rounds_covered_the_diff(self) -> None:
        prompt = _build_review_prompt(self.TASK, "diff", ["a.py"], addressed_findings=self.EXTERNAL, rereview=True)
        assert "not a fresh review" in prompt

    def test_rereview_lowers_the_checklist_floors(self) -> None:
        prompt = _build_review_prompt(self.TASK, "diff", ["a.py"], addressed_findings=[], rereview=True)
        assert "**Testing gaps** (2-5)" in prompt
        assert "**Performance** (2-6)" in prompt
        assert "**Design** (2-4)" in prompt

    def test_rereview_rule_follows_the_rereview_flag_not_the_retained_findings(self) -> None:
        without_findings = _build_review_prompt(self.TASK, "diff", ["a.py"], addressed_findings=[], rereview=True)
        external_first_review = _build_review_prompt(self.TASK, "diff", ["a.py"], addressed_findings=self.EXTERNAL)
        assert "On a re-review, raise a finding on unchanged code" in without_findings
        assert "On a re-review, raise a finding on unchanged code" not in external_first_review


class TestIncompleteReviewRetry:
    """A partly reviewed diff re-runs its review once per head before any fix cycle starts."""

    def _partial(self) -> tuple[ReviewResult, list[ReviewFinding]]:
        review = ReviewResult(findings=[ReviewFinding(file="a.py", severity=8, category="bug", description="b")])
        review.mark_unreviewed(["b.py"], "the model call timed out")
        return review, list(review.findings)

    def test_pending_rerun_routes_a_gap_ahead_of_blocking_findings(self) -> None:
        review, blocking = self._partial()
        assert _review_next_action(review, blocking) == "address_review"
        review.rerun_pending = True
        assert _review_next_action(review, blocking) == "review_incomplete"

    @pytest.mark.parametrize(("seen_before", "expected"), [(False, True), (True, False)])
    async def test_run_decides_once_before_posting(self, tmp_path: Path, seen_before: bool, expected: bool) -> None:
        """A chunk that fails leaves a gap; whether it re-runs depends on an earlier gap at the same head."""
        ctx = _ctx(tmp_path, pr_number=99)
        posted: list[bool] = []

        async def _post(self: ReviewerRole, ctx: object, review: ReviewResult, diff: str, sha: object = None) -> bool:
            posted.append(review.rerun_pending)
            return True

        with (
            patch.object(ReviewerRole, "_incomplete_before", new=AsyncMock(return_value=seen_before)) as before,
            patch.object(ReviewerRole, "_post_review", new=_post),
            patch(
                "sova.roles.reviewer.get_pr_branch_and_head_sha",
                new_callable=AsyncMock,
                return_value=("feat/issue-42", "abc123"),
            ),
            patch("sova.roles.reviewer.get_pr_diff", new_callable=AsyncMock, return_value="diff --git a/a.py\n+x"),
            patch("sova.roles.reviewer.get_pr_files", new_callable=AsyncMock, return_value=["a.py"]),
            patch("sova.roles.reviewer.get_pr_head_sha", new_callable=AsyncMock, return_value="abc123"),
            patch("sova.core.review.run.invoke", new_callable=AsyncMock, side_effect=TimeoutError("hung")),
            patch("sova.roles.reviewer.write_handoff", new_callable=AsyncMock),
            patch("sova.roles.reviewer.write_handoff_file", new_callable=MagicMock),
        ):
            await ReviewerRole().execute(ctx)

        assert posted == [expected]
        before.assert_awaited_once_with(ctx, "abc123")


@pytest.mark.usefixtures("reset_db_rows")
class TestIncompleteBefore:
    async def _add_review_run(self, handoff: dict, pr_number: int = 99) -> None:
        from sova.db.models import TaskRun
        from sova.db.session import get_session

        async with await get_session() as session:
            session.add(
                TaskRun(issue_number="42", role="reviewer", status="done", pr_number=pr_number, handoff_json=handoff)
            )
            await session.commit()

    @pytest.mark.parametrize(
        "handoff",
        [
            {"next_action": "address_review", "metadata": {"review_head_sha": "abc123", "review_incomplete": True}},
            {"next_action": "review_incomplete", "review_head_sha": "abc123"},
        ],
        ids=["agent-handoff-shape", "dashboard-details-shape"],
    )
    async def test_earlier_gap_at_the_same_head_is_found(self, tmp_path: Path, handoff: dict) -> None:
        await self._add_review_run(handoff)
        role, ctx = ReviewerRole(), _ctx(tmp_path, pr_number=99)
        assert await role._incomplete_before(ctx, "abc123") is True
        assert await role._incomplete_before(ctx, "def456") is False

    async def test_complete_reviews_and_other_prs_do_not_count(self, tmp_path: Path) -> None:
        await self._add_review_run({"next_action": "address_review", "metadata": {"review_head_sha": "abc123"}})
        await self._add_review_run({"next_action": "review_incomplete", "review_head_sha": "abc123"}, pr_number=5)
        assert await ReviewerRole()._incomplete_before(_ctx(tmp_path, pr_number=99), "abc123") is False

    async def test_unknown_head_never_reruns(self, tmp_path: Path) -> None:
        """Without a head there is nothing to key the once-per-head rule on, so a rerun could loop."""
        assert await ReviewerRole()._incomplete_before(_ctx(tmp_path, pr_number=99), None) is True


class TestSpecFreshnessNote:
    async def test_note_is_appended_so_a_total_failure_still_reads_as_one(self, tmp_path: Path) -> None:
        """The failure marker stays at the start of the summary, where reviewed_nothing() reads it."""
        from sova.utils.review_markers import reviewed_nothing

        ctx = _ctx(tmp_path, pr_number=99)
        ctx.config.review.panel.enabled = True
        total_failure = ReviewResult(unreviewed_files=["a.py"])
        total_failure.summary = total_failure.unavailable_summary()
        task = Task(id="42", title="t", body="b", state=TaskState.IN_REVIEW)
        with (
            patch("sova.core.review.run.load_spec_sections", return_value={"Staleness Note": "spec is old"}),
            patch("sova.core.review.run.run_panel", new=AsyncMock(return_value=total_failure)),
        ):
            review = await ReviewerRole()._run_review(ctx, task, "diff", ["a.py"])

        assert review.summary.endswith("[Spec freshness: spec is old]")
        assert reviewed_nothing(review.summary) is True


class TestVerifyEvidence:
    DIFF = "## Diff\n```\n+    if user is None:\n+        return cache[key]\n```"

    def _finding(self, severity: int = 7, evidence: str = "") -> ReviewFinding:
        return ReviewFinding(file="a.py", severity=severity, category="bug", description="d", evidence=evidence)

    @pytest.mark.parametrize("evidence", ["return cache[key]", "+        return   cache[key]", "if user is None:"])
    def test_quote_from_the_diff_keeps_the_finding_blocking(self, evidence: str) -> None:
        """Indentation, diff markers and spacing differ between the quote and the diff; the code matches."""
        [finding] = verify_evidence([self._finding(evidence=evidence)], self.DIFF, revise_at=3)
        assert (finding.severity, finding.description) == (7, "d")

    def test_quote_not_shown_makes_the_finding_advisory(self) -> None:
        [finding] = verify_evidence([self._finding(evidence="return session.refresh(token)")], self.DIFF, revise_at=5)
        assert finding.severity == 4
        assert finding.description.startswith(UNVERIFIED_EVIDENCE_PREFIX)

    def test_unsupported_finding_at_threshold_one_cannot_block(self) -> None:
        """No severity is below 1, so the finding is dropped rather than left to start a fix round."""
        kept = verify_evidence(
            [self._finding(severity=7, evidence="return session.refresh(token)"), self._finding(evidence="")],
            self.DIFF,
            revise_at=1,
        )
        assert [f.evidence for f in kept] == [""]


pytestmark = pytest.mark.usefixtures("migrated_db_from_template")
