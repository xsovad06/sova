"""Address-review, external-review and review-parsing steps.

Split from tests/test_core.py; see docs/testing-guidelines.md, "Test File Layout".
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from decimal import Decimal
from functools import partial
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from sova.adapters.review_threads import REPLY_MARKER, DismissOutcome, ReviewFinding, ReviewSnapshot, build_findings
from sova.config.models import CIConfig
from sova.git.head_ci import FAILING, PASSING, PENDING, HeadCiState, wait_for_head_ci
from sova.git.pr import CheckConclusion, CheckStatus, CICheck
from sova.git.required_checks import RequiredChecks
from tests.core_helpers import _make_ctx, empty_review_snapshot

_AR = "sova.core.steps.address_review"

# Every test in this module runs against the shared per-worker in-memory DB
# (see ``tests/conftest.py:reset_db_rows``).
pytestmark = pytest.mark.usefixtures("reset_db_rows", "stub_pr_head")


@pytest.fixture(autouse=True)
def _no_gh_lookups():
    """Answer the gh identity and review-thread lookups without spawning gh.

    ``get_active_gh_user`` (``gh auth status``) reads as no account, ``resolve_gh_env`` (``gh auth token``)
    as the ambient env, the step's best-effort thread lookup as "lookup failed" (None), and the review list
    the address cycle reads for its summary as no reviews. A test that
    exercises one of them patches it again inside its own ``with`` block.
    """
    with (
        patch("sova.utils.gh.get_active_gh_user", new=AsyncMock(return_value=None)),
        patch("sova.utils.gh.resolve_gh_env", new=AsyncMock(return_value={})),
        patch("sova.core.steps.address_review._fetch_threads_best_effort", new=AsyncMock(return_value=None)),
        patch("sova.adapters.review_threads.fetch_pr_reviews", new=AsyncMock(return_value=[])),
    ):
        yield


class TestAddressReviewStep:
    async def test_no_findings_returns_success(self, tmp_path: Path) -> None:
        from sova.core.steps.address_review import AddressReviewStep

        ctx = _make_ctx(tmp_path, pr_number=42)
        ctx.project_dir = tmp_path / "nonexistent"
        step = AddressReviewStep()

        with (
            patch("sova.core.steps.address_review.run", new_callable=AsyncMock) as mock_run,
            patch(
                "sova.adapters.review_threads.read_review_snapshot", new=AsyncMock(side_effect=empty_review_snapshot)
            ),
        ):
            mock_run.return_value = MagicMock(success=True, stdout="abc123")
            result = await step.execute(ctx)

        assert result.success
        assert "No review findings" in result.summary


# ---------------------------------------------------------------------------
# AddressReviewStep: findings loading and execute
# ---------------------------------------------------------------------------


class TestAddressReviewStepExecute:
    async def test_execute_loads_findings_from_file(self, tmp_path: Path) -> None:
        from sova.core.steps.address_review import AddressReviewStep
        from sova.llm.models import LLMResult

        ctx = _make_ctx(tmp_path, pr_number=42, worktree_dir=tmp_path / "worktree")
        step = AddressReviewStep()

        findings = [
            {"file": "foo.py", "line": 10, "severity": 7, "category": "bug", "description": "Null check"},
        ]
        mock_handoff = MagicMock()
        mock_handoff.details = {"findings": findings}

        with (
            patch("sova.core.steps.address_review.run", new_callable=AsyncMock) as mock_run,
            patch("sova.core.review_findings.read_pr_handoff", return_value=mock_handoff),
            patch(
                "sova.adapters.review_threads.read_review_snapshot", new=AsyncMock(side_effect=empty_review_snapshot)
            ),
            patch("sova.core.steps.address_review.dispatch_prompt", new_callable=AsyncMock) as mock_invoke,
        ):
            mock_run.return_value = MagicMock(success=True, stdout="abc123")
            mock_invoke.return_value = LLMResult(
                text="Fixed",
                model="sonnet",
                cost_usd=Decimal("0.05"),
            )
            result = await step.execute(ctx)

        assert result.success
        assert "1 review findings" in result.summary
        assert ctx.cost_usd == Decimal("0.05")
        prompt = mock_invoke.call_args[0][1]
        assert "Null check" in prompt
        assert "foo.py:10" in prompt
        assert mock_invoke.call_args.kwargs["task_type"] == "address_review"

    async def test_execute_includes_coderabbit_findings(self, tmp_path: Path) -> None:
        from sova.core.steps.address_review import AddressReviewStep
        from sova.llm.models import LLMResult

        ctx = _make_ctx(tmp_path, pr_number=42, worktree_dir=tmp_path / "worktree")
        # A known login of its own: without one the step trusts no GitHub author, CodeRabbit included.
        ctx.config.github_user = "sova-bot"
        step = AddressReviewStep()

        sova_findings = [
            {"file": "foo.py", "severity": 7, "category": "bug", "description": "SOVA finding"},
        ]
        cr_findings = [
            ReviewFinding(
                ref="thread:T1",
                kind="thread",
                author="coderabbitai",
                author_is_bot=True,
                body="CodeRabbit finding",
                thread_id="T1",
                path="bar.py",
                line=5,
            )
        ]
        mock_handoff = MagicMock()
        mock_handoff.details = {"findings": sova_findings}

        with (
            patch("sova.core.steps.address_review.run", new_callable=AsyncMock) as mock_run,
            patch("sova.core.review_findings.read_pr_handoff", return_value=mock_handoff),
            patch(
                "sova.adapters.review_threads.read_review_snapshot",
                new=AsyncMock(return_value=ReviewSnapshot(findings=cr_findings, threads={}, reviews=[])),
            ),
            patch("sova.core.steps.address_review.dispatch_prompt", new_callable=AsyncMock) as mock_invoke,
        ):
            mock_run.return_value = MagicMock(success=True, stdout="abc123")
            mock_invoke.return_value = LLMResult(text="Fixed", model="sonnet", cost_usd=Decimal("0.05"))
            result = await step.execute(ctx)

        assert result.success
        assert "2 review findings" in result.summary
        prompt = mock_invoke.call_args[0][1]
        assert "SOVA finding" in prompt
        assert "CodeRabbit finding" in prompt
        assert "coderabbit" in prompt

    async def test_execute_captures_head_before_llm(self, tmp_path: Path) -> None:
        from sova.core.steps.address_review import AddressReviewStep
        from sova.llm.models import LLMResult

        ctx = _make_ctx(tmp_path, pr_number=42, worktree_dir=tmp_path / "worktree")
        step = AddressReviewStep()

        findings = [{"file": "x.py", "severity": 5, "category": "bug", "description": "Issue"}]
        mock_handoff = MagicMock()
        mock_handoff.details = {"findings": findings}

        with (
            patch("sova.core.steps.address_review.run", new_callable=AsyncMock) as mock_run,
            patch("sova.core.review_findings.read_pr_handoff", return_value=mock_handoff),
            patch(
                "sova.adapters.review_threads.read_review_snapshot", new=AsyncMock(side_effect=empty_review_snapshot)
            ),
            patch("sova.core.steps.address_review.dispatch_prompt", new_callable=AsyncMock) as mock_invoke,
        ):
            mock_run.return_value = MagicMock(success=True, stdout="abc123\n")
            mock_invoke.return_value = LLMResult(text="Fixed", model="sonnet", cost_usd=Decimal("0.01"))
            await step.execute(ctx)

        assert step._head_before_llm == "abc123"

    async def test_execute_falls_back_to_db(self, tmp_path: Path) -> None:
        from sova.core.steps.address_review import AddressReviewStep
        from sova.llm.models import LLMResult

        ctx = _make_ctx(tmp_path, pr_number=42, worktree_dir=tmp_path / "worktree")
        ctx.resume_run_id = 99
        step = AddressReviewStep()

        db_findings = [
            {"file": "bar.py", "severity": 5, "category": "style", "description": "Formatting"},
        ]

        with (
            patch("sova.core.steps.address_review.run", new_callable=AsyncMock) as mock_run,
            patch("sova.core.review_findings.read_pr_handoff", return_value=None),
            patch("sova.core.review_findings._db_reviewer_findings", new=AsyncMock(return_value=db_findings)),
            patch(
                "sova.adapters.review_threads.read_review_snapshot", new=AsyncMock(side_effect=empty_review_snapshot)
            ),
            patch("sova.core.steps.address_review.dispatch_prompt", new_callable=AsyncMock) as mock_invoke,
        ):
            mock_run.return_value = MagicMock(success=True, stdout="abc123")
            mock_invoke.return_value = LLMResult(
                text="Fixed",
                model="sonnet",
                cost_usd=Decimal("0.04"),
            )
            result = await step.execute(ctx)

        assert result.success
        assert "1 review findings" in result.summary
        prompt = mock_invoke.call_args[0][1]
        assert "Formatting" in prompt

    async def test_execute_handles_llm_failure(self, tmp_path: Path) -> None:
        from sova.core.steps.address_review import AddressReviewStep

        ctx = _make_ctx(tmp_path, pr_number=42, worktree_dir=tmp_path / "worktree")
        step = AddressReviewStep()

        findings = [{"file": "x.py", "severity": 5, "category": "bug", "description": "Issue"}]
        mock_handoff = MagicMock()
        mock_handoff.details = {"findings": findings}

        with (
            patch("sova.core.steps.address_review.run", new_callable=AsyncMock) as mock_run,
            patch("sova.core.review_findings.read_pr_handoff", return_value=mock_handoff),
            patch(
                "sova.adapters.review_threads.read_review_snapshot", new=AsyncMock(side_effect=empty_review_snapshot)
            ),
            patch("sova.core.steps.address_review.dispatch_prompt", new_callable=AsyncMock) as mock_invoke,
        ):
            mock_run.return_value = MagicMock(success=True, stdout="abc123")
            mock_invoke.side_effect = RuntimeError("LLM crashed")
            result = await step.execute(ctx)

        assert not result.success
        assert "LLM crashed" in result.error

    async def test_validate_output_passes_with_staged_changes(self, tmp_path: Path) -> None:
        from sova.core.steps.address_review import AddressReviewStep

        ctx = _make_ctx(tmp_path, worktree_dir=tmp_path / "worktree")
        step = AddressReviewStep()

        with patch("sova.core.steps.address_review.run") as mock_run:
            mock_run.side_effect = [
                MagicMock(success=True, stdout=""),  # unstaged diff
                MagicMock(success=True, stdout=" bar.py | 3 +++\n"),  # staged diff
                MagicMock(success=True, stdout="abc123"),  # rev-parse HEAD
            ]
            gate = await step.validate_output(ctx)

        assert gate.passed

    async def test_validate_output_passes_when_head_moved(self, tmp_path: Path) -> None:
        from sova.core.steps.address_review import AddressReviewStep

        ctx = _make_ctx(tmp_path, worktree_dir=tmp_path / "worktree")
        step = AddressReviewStep()
        step._head_before_llm = "abc123"

        with patch("sova.core.steps.address_review.run") as mock_run:
            mock_run.side_effect = [
                MagicMock(success=True, stdout=""),  # unstaged diff
                MagicMock(success=True, stdout=""),  # staged diff
                MagicMock(success=True, stdout="def456"),  # rev-parse HEAD (different)
            ]
            gate = await step.validate_output(ctx)

        assert gate.passed

    async def test_validate_output_passes_when_findings_already_fixed(self, tmp_path: Path) -> None:
        """When LLM produces no changes but branch has prior commits, findings are already fixed."""
        from sova.core.steps.address_review import AddressReviewStep

        ctx = _make_ctx(tmp_path, worktree_dir=tmp_path / "worktree")
        step = AddressReviewStep()
        step._head_before_llm = "abc123"

        with patch("sova.core.steps.address_review.run") as mock_run:
            mock_run.side_effect = [
                MagicMock(success=True, stdout=""),  # unstaged diff
                MagicMock(success=True, stdout=""),  # staged diff
                MagicMock(success=True, stdout="abc123"),  # rev-parse HEAD (same)
                MagicMock(success=True, stdout="abc123 fix: prior work\n"),  # git log base..HEAD
            ]
            gate = await step.validate_output(ctx)

        assert gate.passed

    async def test_validate_output_fails_with_no_changes_and_no_prior_commits(self, tmp_path: Path) -> None:
        from sova.core.steps.address_review import AddressReviewStep

        ctx = _make_ctx(tmp_path, worktree_dir=tmp_path / "worktree")
        step = AddressReviewStep()
        step._head_before_llm = "abc123"

        with patch("sova.core.steps.address_review.run") as mock_run:
            mock_run.side_effect = [
                MagicMock(success=True, stdout=""),  # unstaged diff
                MagicMock(success=True, stdout=""),  # staged diff
                MagicMock(success=True, stdout="abc123"),  # rev-parse HEAD (same)
                MagicMock(success=True, stdout=""),  # git log base..HEAD (empty)
            ]
            gate = await step.validate_output(ctx)

        assert not gate.passed
        assert "No changes" in gate.reason


# ---------------------------------------------------------------------------
# AddressReviewStep helper functions
# ---------------------------------------------------------------------------


class TestAddressReviewHelpers:
    def test_format_findings_prompt(self) -> None:
        from sova.core.steps.address_review import _format_findings_prompt

        findings = [
            {
                "file": "a.py",
                "line": 5,
                "severity": 7,
                "category": "bug",
                "description": "Null ref",
                "suggestion": "Add check",
            },
            {"file": "b.py", "severity": 3, "category": "style", "description": "Whitespace"},
        ]
        prompt = _format_findings_prompt(findings)
        assert "a.py:5" in prompt
        assert "Null ref" in prompt
        assert "Add check" in prompt
        assert "b.py" in prompt
        assert "Whitespace" in prompt
        assert "1." in prompt
        assert "2." in prompt

    def test_load_review_findings_from_handoff(self, tmp_path: Path) -> None:
        from sova.core.steps.address_review import _load_review_findings

        mock_handoff = MagicMock()
        mock_handoff.details = {"findings": [{"file": "x.py"}]}

        with patch("sova.core.steps.address_review.read_handoff_file", return_value=mock_handoff):
            findings = _load_review_findings(tmp_path)

        assert len(findings) == 1

    def test_load_review_findings_returns_empty_when_no_handoff(self, tmp_path: Path) -> None:
        from sova.core.steps.address_review import _load_review_findings

        with patch("sova.core.steps.address_review.read_handoff_file", return_value=None):
            findings = _load_review_findings(tmp_path)

        assert findings == []

    async def test_load_review_findings_from_db(self) -> None:
        from sova.core.steps.address_review import _load_review_findings_from_db

        mock_handoff = MagicMock()
        mock_handoff.pending_findings = [{"file": "y.py"}]

        with patch("sova.core.steps.address_review.read_handoff", new_callable=AsyncMock, return_value=mock_handoff):
            findings = await _load_review_findings_from_db(99)

        assert len(findings) == 1

    async def test_load_review_findings_from_db_returns_empty_on_none_id(self) -> None:
        from sova.core.steps.address_review import _load_review_findings_from_db

        findings = await _load_review_findings_from_db(None)
        assert findings == []

    async def test_load_review_findings_by_issue(self) -> None:
        from datetime import datetime, timezone

        from sova.core.steps.address_review import _load_review_findings_by_issue
        from sova.db.models import TaskRun
        from sova.db.session import get_session

        session = await get_session()
        async with session.begin():
            session.add(
                TaskRun(
                    issue_number="200",
                    role="reviewer",
                    status="failed",
                    handoff_json={
                        "pending_findings": [
                            {"file": "a.py", "severity": 8, "description": "bug"},
                        ],
                    },
                    started_at=datetime.now(timezone.utc),
                )
            )

        findings = await _load_review_findings_by_issue("200")
        assert len(findings) == 1
        assert findings[0]["file"] == "a.py"

    async def test_load_review_findings_from_db_returns_none_on_read_failure(self) -> None:
        """A database outage must not read as a run with no findings."""
        from sqlalchemy.exc import OperationalError

        from sova.core.steps.address_review import _load_review_findings_from_db

        failure = OperationalError("SELECT", {}, Exception("database is locked"))
        with patch("sova.core.steps.address_review.read_handoff", new=AsyncMock(side_effect=failure)):
            assert await _load_review_findings_from_db(99) is None

    async def test_load_review_findings_by_issue_returns_none_on_read_failure(self) -> None:
        from sova.core.steps.address_review import _load_review_findings_by_issue

        with patch("sova.core.steps.address_review.get_session", new=AsyncMock(side_effect=OSError("disk"))):
            assert await _load_review_findings_by_issue("200") is None

    async def test_load_review_findings_by_issue_returns_empty_when_no_reviewer_ran(self) -> None:
        from sova.core.steps.address_review import _load_review_findings_by_issue

        assert await _load_review_findings_by_issue("404") == []

    @pytest.mark.parametrize(("from_run", "by_issue"), [(None, []), ([], None), (None, None)])
    async def test_load_handoff_findings_raises_when_a_failed_read_leaves_no_findings(
        self, tmp_path: Path, from_run: list | None, by_issue: list | None
    ) -> None:
        from sova.core.steps.address_review import IncompleteReviewRead, _load_handoff_findings

        ctx = _make_ctx(tmp_path, resume_run_id=7)
        with (
            patch("sova.core.steps.address_review.read_handoff_file", return_value=None),
            patch(f"{_AR}._load_review_findings_from_db", new=AsyncMock(return_value=from_run)),
            patch(f"{_AR}._load_review_findings_by_issue", new=AsyncMock(return_value=by_issue)),
            pytest.raises(IncompleteReviewRead, match="reviewer handoff"),
        ):
            await _load_handoff_findings(ctx)

    async def test_load_handoff_findings_uses_the_issue_fallback_when_the_run_read_failed(self, tmp_path: Path) -> None:
        from sova.core.steps.address_review import _load_handoff_findings

        ctx = _make_ctx(tmp_path, resume_run_id=7)
        found = [{"file": "a.py", "description": "bug"}]
        with (
            patch("sova.core.steps.address_review.read_handoff_file", return_value=None),
            patch(f"{_AR}._load_review_findings_from_db", new=AsyncMock(return_value=None)),
            patch(f"{_AR}._load_review_findings_by_issue", new=AsyncMock(return_value=found)),
        ):
            assert await _load_handoff_findings(ctx) == found

    async def test_load_handoff_findings_empty_when_every_read_succeeded(self, tmp_path: Path) -> None:
        from sova.core.steps.address_review import _load_handoff_findings

        ctx = _make_ctx(tmp_path, resume_run_id=7)
        with (
            patch("sova.core.steps.address_review.read_handoff_file", return_value=None),
            patch(f"{_AR}._load_review_findings_from_db", new=AsyncMock(return_value=[])),
            patch(f"{_AR}._load_review_findings_by_issue", new=AsyncMock(return_value=[])),
        ):
            assert await _load_handoff_findings(ctx) == []

    @pytest.mark.parametrize("by_issue", [[], None, [{"file": "a.py", "description": "bug"}]])
    async def test_a_corrupt_handoff_file_fails_the_load_unless_the_database_has_the_findings(
        self, tmp_path: Path, by_issue: list[dict] | None
    ) -> None:
        from sova.core.steps.address_review import IncompleteReviewRead, _load_handoff_findings

        ctx = _make_ctx(tmp_path)
        control_dir = tmp_path / ".claude" / "agent-control"
        control_dir.mkdir(parents=True, exist_ok=True)
        (control_dir / f"handoff-{ctx.issue_number}.json").write_text('{"source": "reviewer", "det', encoding="utf-8")
        with patch(f"{_AR}._load_review_findings_by_issue", new=AsyncMock(return_value=by_issue)):
            if by_issue:
                assert await _load_handoff_findings(ctx) == by_issue
            else:
                with pytest.raises(IncompleteReviewRead, match=f"handoff-{ctx.issue_number}.json") as raised:
                    await _load_handoff_findings(ctx)
                assert ("database could not be read" in str(raised.value)) is (by_issue is None)

    async def test_execute_fails_instead_of_reporting_no_findings_on_a_db_outage(self, tmp_path: Path) -> None:
        """Without a PR the handoff is all there is: an unreadable one fails the step, it is not a clean review."""
        from sova.core.steps.address_review import AddressReviewStep

        ctx = _make_ctx(tmp_path, pr_number=None, worktree_dir=tmp_path / "worktree")
        with (
            patch(f"{_AR}.run", new=AsyncMock(return_value=MagicMock(success=True, stdout="abc123"))),
            patch(f"{_AR}.read_handoff_file", return_value=None),
            patch(f"{_AR}._load_review_findings_from_db", new=AsyncMock(return_value=None)),
            patch(f"{_AR}._load_review_findings_by_issue", new=AsyncMock(return_value=[])),
            patch(f"{_AR}.dispatch_prompt", new=AsyncMock()) as mock_invoke,
        ):
            result = await AddressReviewStep().execute(ctx)

        assert result.success is False
        assert "Could not read the reviewer handoff; nothing" in result.summary, "an outage blames no file"
        mock_invoke.assert_not_called()

    async def test_execute_falls_back_to_the_prs_reviewer_run(self, tmp_path: Path) -> None:
        """With no handoff file naming the PR, the PR's most recent reviewer run in the database supplies it."""
        from datetime import datetime, timezone

        from sova.core.steps.address_review import AddressReviewStep
        from sova.db.models import TaskRun
        from sova.db.session import get_session
        from sova.llm.models import LLMResult

        session = await get_session()
        async with session.begin():
            session.add(
                TaskRun(
                    issue_number="201",
                    pr_number=42,
                    role="reviewer",
                    status="failed",
                    handoff_json={
                        "next_action": "address_review",
                        "pending_findings": [
                            {"file": "z.py", "severity": 6, "category": "style", "description": "Needs fix"},
                        ],
                    },
                    started_at=datetime.now(timezone.utc),
                )
            )

        ctx = _make_ctx(tmp_path, pr_number=42, worktree_dir=tmp_path / "worktree")
        ctx.issue_number = "201"
        ctx.resume_run_id = None
        step = AddressReviewStep()

        with (
            patch("sova.core.steps.address_review.run", new_callable=AsyncMock) as mock_run,
            patch("sova.core.review_findings.read_pr_handoff", return_value=None),
            patch(
                "sova.adapters.review_threads.read_review_snapshot", new=AsyncMock(side_effect=empty_review_snapshot)
            ),
            patch("sova.core.steps.address_review.dispatch_prompt", new_callable=AsyncMock) as mock_invoke,
        ):
            mock_run.return_value = MagicMock(success=True, stdout="abc123")
            mock_invoke.return_value = LLMResult(text="Fixed", model="sonnet", cost_usd=Decimal("0.03"))
            result = await step.execute(ctx)

        assert result.success
        assert "1 review findings" in result.summary
        prompt = mock_invoke.call_args[0][1]
        assert "Needs fix" in prompt


# ---------------------------------------------------------------------------
# ResolveExternalReviewsStep
# ---------------------------------------------------------------------------


class TestResolveExternalReviewsStep:
    async def test_skips_when_no_pr(self, tmp_path: Path) -> None:
        from sova.core.steps.resolve_external_reviews import ResolveExternalReviewsStep

        ctx = _make_ctx(tmp_path)
        ctx.pr_number = None
        step = ResolveExternalReviewsStep()

        result = await step.execute(ctx)
        assert result.success
        assert "No PR" in result.summary

    async def test_dismisses_bot_reviews_only(self, tmp_path: Path) -> None:
        """Thread resolution and the address summary moved to resolve_review_threads."""
        from sova.core.steps.resolve_external_reviews import ResolveExternalReviewsStep

        ctx = _make_ctx(tmp_path, pr_number=42)
        ctx.pipeline_variant = "address_review"
        step = ResolveExternalReviewsStep()

        with (
            patch("sova.adapters.external_reviews.fetch_review_threads", new_callable=AsyncMock) as mock_threads,
            patch(
                "sova.core.steps.resolve_external_reviews._dismiss_bot_reviews",
                new_callable=AsyncMock,
                return_value=DismissOutcome(dismissed=[5]),
            ),
        ):
            result = await step.execute(ctx)

        assert result.success
        assert result.summary == "1 bot reviews dismissed"
        mock_threads.assert_not_awaited()
        ctx.adapter.post_pr_review.assert_not_awaited()

    async def test_nothing_to_dismiss(self, tmp_path: Path) -> None:
        from sova.core.steps.resolve_external_reviews import ResolveExternalReviewsStep

        ctx = _make_ctx(tmp_path, pr_number=42)
        step = ResolveExternalReviewsStep()

        with patch(
            "sova.core.steps.resolve_external_reviews._dismiss_bot_reviews",
            new_callable=AsyncMock,
            return_value=DismissOutcome(),
        ):
            result = await step.execute(ctx)

        assert result.success
        assert result.summary == "No bot reviews to dismiss"

    async def test_kept_bot_reviews_are_reported_with_their_reason(self, tmp_path: Path) -> None:
        """A bot review the gate keeps (unverified summary claims, red CI) says why in the step summary."""
        from sova.core.steps.resolve_external_reviews import ResolveExternalReviewsStep

        ctx = _make_ctx(tmp_path, pr_number=42)
        kept = [{"review_id": 7, "reason": "unverified findings", "refs": ["review:7@abcdef12"]}]
        with patch(
            "sova.core.steps.resolve_external_reviews._dismiss_bot_reviews",
            new=AsyncMock(return_value=DismissOutcome(kept=kept)),
        ):
            result = await ResolveExternalReviewsStep().execute(ctx)

        assert result.success
        assert result.summary == "1 bot review kept: unverified findings"

    @pytest.mark.parametrize("outcome", [AsyncMock(return_value=None), AsyncMock(side_effect=RuntimeError("gh"))])
    async def test_unchecked_dismissal_is_not_reported_as_nothing_to_dismiss(
        self, tmp_path: Path, outcome: AsyncMock
    ) -> None:
        """A read failure is optional for the step, but must not read like a clean, empty check."""
        from sova.core.steps.resolve_external_reviews import ResolveExternalReviewsStep

        ctx = _make_ctx(tmp_path, pr_number=42)
        with patch("sova.core.steps.resolve_external_reviews._dismiss_bot_reviews", new=outcome):
            result = await ResolveExternalReviewsStep().execute(ctx)

        assert result.success
        assert result.summary == "Could not check bot reviews for dismissal"

    async def test_can_skip_without_pr(self, tmp_path: Path) -> None:
        from sova.core.steps.resolve_external_reviews import ResolveExternalReviewsStep

        ctx = _make_ctx(tmp_path)
        ctx.pr_number = None
        step = ResolveExternalReviewsStep()
        assert await step.can_skip(ctx)

    async def test_gate_always_passes(self, tmp_path: Path) -> None:
        from sova.core.steps.resolve_external_reviews import ResolveExternalReviewsStep

        ctx = _make_ctx(tmp_path, pr_number=42)
        step = ResolveExternalReviewsStep()
        gate = await step.validate_output(ctx)
        assert gate.passed


class TestDismissBotReviews:
    """The step's wrapper feeds the shared gate (tests/test_review_threads.py) the PR head, CI and open findings."""

    _MOD = "sova.core.steps.resolve_external_reviews"

    def _snapshot(
        self,
        *,
        thread_resolved: bool,
        resolved_with: str = f"Addressed. {REPLY_MARKER}",
        resolver: str = "me",
        last_author: str = "me",
        body: str = "",
        extra_reviews: tuple[dict, ...] = (),
    ) -> ReviewSnapshot:
        bot = {"id": 1001, "state": "CHANGES_REQUESTED", "user": {"login": "rabbit[bot]", "type": "Bot"}, "body": body}
        reviews = [bot, *extra_reviews]
        thread = {
            "id": "T1",
            "isResolved": thread_resolved,
            "comments": {
                "nodes": [
                    {"body": "fix", "author": {"login": "rabbit[bot]"}, "pullRequestReview": {"databaseId": 1001}}
                ]
            },
            "lastComment": {"nodes": [{"body": resolved_with, "author": {"login": last_author}}]},
            "resolvedBy": {"login": resolver},
        }
        return ReviewSnapshot(
            findings=build_findings([thread], reviews, sova_login="me"),
            threads={"T1": thread},
            reviews=reviews,
            sova_login="me",
        )

    async def _call(self, *, head: str, snapshot: ReviewSnapshot | None, ci: HeadCiState):
        from sova.core.steps.resolve_external_reviews import _dismiss_bot_reviews

        with (
            patch(f"{self._MOD}.get_pr_head_sha", new=AsyncMock(return_value=head)),
            patch(f"{self._MOD}.fetch_review_snapshot", new=AsyncMock(return_value=snapshot)),
            patch(f"{self._MOD}.confirm_head_ci", new=AsyncMock(return_value=ci)),
            patch("sova.utils.gh.resolve_gh_env", new=AsyncMock(return_value=None)),
            patch("sova.adapters.review_threads.run", new_callable=AsyncMock) as mock_run,
        ):
            mock_run.return_value = MagicMock(success=True, stdout="", stderr="")
            outcome = await _dismiss_bot_reviews(42, repo="user/repo", ci_config=CIConfig())
        return (None if outcome is None else len(outcome.dismissed)), mock_run

    async def test_dismisses_once_every_thread_is_resolved_on_green_ci(self) -> None:
        count, mock_run = await self._call(
            head="a" * 40, snapshot=self._snapshot(thread_resolved=True), ci=HeadCiState(PASSING)
        )
        assert count == 1
        assert "repos/user/repo/pulls/42/reviews/1001/dismissals" in mock_run.call_args.args

    @pytest.mark.parametrize(
        ("ci", "resolved"),
        [
            (HeadCiState(PASSING), False),  # a thread the cycle did not close (unmoved head)
            (HeadCiState(PENDING), True),  # CI not passing on the head
        ],
    )
    async def test_nothing_is_dismissed_without_every_condition(self, ci: HeadCiState, resolved: bool) -> None:
        count, mock_run = await self._call(head="a" * 40, snapshot=self._snapshot(thread_resolved=resolved), ci=ci)
        assert count == 0
        mock_run.assert_not_awaited()

    async def _dismissed_with(
        self,
        name: str,
        conclusion: CheckConclusion,
        *,
        label: str = "",
        reopened_after: float = float("inf"),
        moved_after: float = float("inf"),
        labeled_after_wait: bool = False,
    ) -> tuple[list[int] | None, float]:
        """The reviews dismissed when the head shows one check, just done, and the base branch requires ``test``.

        Only GitHub's answers and the time are faked: the reviewer reopens the thread *reopened_after* seconds in,
        a push moves the head *moved_after* seconds in, and *labeled_after_wait* puts *label* on once the wait is
        over. None when nothing could be checked. Also returns the seconds waited.
        """
        from sova.core.steps.resolve_external_reviews import _dismiss_bot_reviews

        started = now = 1_800_000_000.0
        finished = datetime.fromtimestamp(started, UTC).isoformat()
        checks = [CICheck(name, CheckStatus.COMPLETED, conclusion, "", completed_at=finished)]
        rule = {"type": "required_status_checks", "parameters": {"required_status_checks": [{"context": "test"}]}}
        labels: list[dict] = []
        fetches = 0

        async def head_sha(*_args: object, **_kwargs: object) -> str:
            return ("a" if now - started < moved_after else "b") * 40

        async def run_gh(*args: str, **_kwargs: object) -> tuple[bool, str, str]:
            answers = {
                "api --paginate": [rule],
                "api repos/user/repo/branches/main": {"protection": {"required_status_checks": {"contexts": []}}},
                "pr view": {"baseRefName": "main", "labels": labels},
                "pr checks": [],
                "run list": [],
                "api repos/user/repo/issues/42/events?per_page=100": [],
            }
            return True, json.dumps(answers[" ".join(args[:2])]), ""

        async def sleep(seconds: float) -> None:
            nonlocal now
            now += seconds

        async def fetch(*_args: object, **_kwargs: object) -> ReviewSnapshot:
            nonlocal fetches
            fetches += 1
            if labeled_after_wait and fetches == 2:  # the read that follows the wait
                labels.append({"name": label})
            return self._snapshot(thread_resolved=now - started < reopened_after)

        with (
            patch(f"{self._MOD}.get_pr_head_sha", new=head_sha),
            patch(f"{self._MOD}.fetch_review_snapshot", new=fetch),
            patch(f"{self._MOD}.wait_for_head_ci", new=partial(wait_for_head_ci, sleep=sleep)),
            patch(f"{self._MOD}.RequiredChecks", new=partial(RequiredChecks, clock=lambda: now)),
            patch("sova.git.head_ci.get_ci_checks_for_sha", new=AsyncMock(return_value=checks)),
            patch("sova.git.required_checks.run_gh", new=run_gh),
            patch("sova.git.pr_phases.run_gh", new=run_gh),
            patch("sova.adapters.review_threads.run", new_callable=AsyncMock) as mock_run,
        ):
            mock_run.return_value = MagicMock(success=True, stdout="", stderr="")
            outcome = await _dismiss_bot_reviews(42, repo="user/repo", ci_config=CIConfig(full_suite_label=label))
        dismissed = None if outcome is None else outcome.dismissed
        assert mock_run.await_count == len(dismissed or [])
        return dismissed, now - started

    @pytest.mark.parametrize(
        ("name", "conclusion", "dismissed"),
        [
            ("docs", CheckConclusion.SKIPPED, []),  # the required check has not registered yet (#1777)
            ("lint", CheckConclusion.SUCCESS, []),
            ("test", CheckConclusion.SUCCESS, [1001]),
        ],
    )
    async def test_nothing_is_dismissed_until_the_required_check_registers(
        self, name: str, conclusion: CheckConclusion, dismissed: list[int]
    ) -> None:
        assert await self._dismissed_with(name, conclusion) == (dismissed, 0)

    async def test_a_suite_that_waits_for_its_label_holds_a_dismissal_for_the_grace_period_only(self) -> None:
        """``monitor_ci`` ends right after the last check, when ``test`` could still be one the push registers."""
        assert await self._dismissed_with("lint", CheckConclusion.SUCCESS, label="full-ci") == ([1001], 120)

    async def test_a_thread_reopened_during_the_grace_period_keeps_the_review(self) -> None:
        dismissed = await self._dismissed_with("lint", CheckConclusion.SUCCESS, label="full-ci", reopened_after=60)
        assert dismissed == ([], 120)

    async def test_a_push_during_the_wait_ends_it(self) -> None:
        dismissed = await self._dismissed_with("lint", CheckConclusion.SUCCESS, label="full-ci", moved_after=45)
        assert dismissed == (None, 60)

    async def test_a_label_added_after_the_wait_keeps_the_review(self) -> None:
        """The label starts the suite on the same commit, so the head read before the dismissal cannot tell."""
        dismissed = await self._dismissed_with(
            "lint", CheckConclusion.SUCCESS, label="full-ci", labeled_after_wait=True
        )
        assert dismissed == ([], 120)

    @pytest.mark.parametrize("state", ["DISMISSED", "COMMENTED"])
    async def test_ci_is_not_read_without_a_bot_review_to_dismiss(self, state: str) -> None:
        from sova.core.steps.resolve_external_reviews import _dismiss_bot_reviews

        human = {"id": 2002, "state": "CHANGES_REQUESTED", "user": {"login": "maintainer", "type": "User"}, "body": ""}
        snapshot = self._snapshot(thread_resolved=True, extra_reviews=(human,))
        snapshot.reviews[0]["state"] = state
        with (
            patch(f"{self._MOD}.get_pr_head_sha", new=AsyncMock(return_value="a" * 40)),
            patch(f"{self._MOD}.fetch_review_snapshot", new=AsyncMock(return_value=snapshot)),
            patch(f"{self._MOD}.wait_for_head_ci", new=AsyncMock()) as wait,
            patch(f"{self._MOD}.confirm_head_ci", new=AsyncMock()) as confirm,
        ):
            outcome = await _dismiss_bot_reviews(42, repo="user/repo", ci_config=CIConfig(full_suite_label="full-ci"))

        assert outcome is not None
        assert outcome.kept == [{"review_id": 2002, "reason": "human review: left to its author"}]
        wait.assert_not_awaited()
        confirm.assert_not_awaited()

    async def test_the_pipeline_policy_authorizes_bot_reviews_only(self) -> None:
        """Every condition met for both, yet only the bot's review is dismissed: a human one is never authorized."""
        human = {"id": 2002, "state": "CHANGES_REQUESTED", "user": {"login": "maintainer", "type": "User"}, "body": ""}
        snapshot = self._snapshot(thread_resolved=True, extra_reviews=(human,))
        count, mock_run = await self._call(head="a" * 40, snapshot=snapshot, ci=HeadCiState(PASSING))

        assert count == 1
        assert [c.args[4] for c in mock_run.await_args_list] == ["repos/user/repo/pulls/42/reviews/1001/dismissals"]

    async def test_a_reply_marker_another_login_pasted_keeps_the_review(self) -> None:
        snapshot = self._snapshot(thread_resolved=True, resolver="pr-author", last_author="pr-author")
        count, mock_run = await self._call(head="a" * 40, snapshot=snapshot, ci=HeadCiState(PASSING))
        assert count == 0
        mock_run.assert_not_awaited()

    async def test_a_body_claim_restating_a_sova_resolved_thread_follows_it(self) -> None:
        """Platex-style: the body repeats its inline item by file and wording, so the resolved thread verifies it."""
        thread_snapshot = self._snapshot(thread_resolved=True)
        thread = thread_snapshot.threads["T1"]
        thread["path"] = "x.py"
        thread["comments"]["nodes"][0]["body"] = "leaks a file handle"
        bot = {**thread_snapshot.reviews[0], "body": "- `x.py` leaks a file handle"}
        snapshot = ReviewSnapshot(
            findings=build_findings([thread], [bot], sova_login="me"),
            threads={"T1": thread},
            reviews=[bot],
            sova_login="me",
        )
        count, _ = await self._call(head="a" * 40, snapshot=snapshot, ci=HeadCiState(PASSING))
        assert count == 1

    @pytest.mark.parametrize(("summary_head", "dismissed"), [(None, 0), ("b" * 40, 0), ("a" * 40, 1)])
    async def test_a_body_claim_of_its_own_needs_a_verified_decision_on_the_head(
        self, summary_head: str | None, dismissed: int
    ) -> None:
        """A summary-only claim no resolved thread restates is verified only by SOVA's summary on this very head."""
        from sova.utils.review_markers import addressed_marker, handled_marker

        snapshot = self._snapshot(thread_resolved=True, body="- Add a test for the retry path")
        claim = next(f.ref for f in snapshot.findings if f.kind == "summary")
        if summary_head is not None:
            body = f"{addressed_marker(summary_head)}\n\n{handled_marker([claim])}"
            snapshot.reviews.append({"id": 3003, "state": "COMMENTED", "user": {"login": "me"}, "body": body})
        count, _ = await self._call(head="a" * 40, snapshot=snapshot, ci=HeadCiState(PASSING))
        assert count == dismissed

    @pytest.mark.parametrize("ci", [HeadCiState(PENDING), HeadCiState(FAILING, failing=("lint",))])
    async def test_a_verified_claim_on_the_head_keeps_its_review_while_ci_is_not_passing(self, ci: HeadCiState):
        from sova.utils.review_markers import addressed_marker, handled_marker

        snapshot = self._snapshot(thread_resolved=True, body="- Add a test for the retry path")
        claim = next(f.ref for f in snapshot.findings if f.kind == "summary")
        body = f"{addressed_marker('a' * 40)}\n\n{handled_marker([claim])}"
        snapshot.reviews.append({"id": 3003, "state": "COMMENTED", "user": {"login": "me"}, "body": body})
        count, mock_run = await self._call(head="a" * 40, snapshot=snapshot, ci=ci)
        assert count == 0
        mock_run.assert_not_awaited()

    async def test_a_claim_the_newest_summary_on_the_head_left_open_keeps_its_review(self) -> None:
        """Two cycles that pushed nothing: the later one declined (or left pending) what the earlier one verified."""
        from sova.utils.review_markers import addressed_marker, handled_marker

        snapshot = self._snapshot(thread_resolved=True, body="- Add a test for the retry path")
        claim = next(f.ref for f in snapshot.findings if f.kind == "summary")
        earlier = f"{addressed_marker('a' * 40)}\n\n{handled_marker([claim])}"
        later = f"{addressed_marker('a' * 40)}\n\n| 1 | claim | Declined (open): not reproducible. |"
        snapshot.reviews.extend(
            [
                {"id": 3003, "state": "COMMENTED", "user": {"login": "me"}, "body": earlier},
                {"id": 3004, "state": "COMMENTED", "user": {"login": "me"}, "body": later},
            ]
        )
        count, _ = await self._call(head="a" * 40, snapshot=snapshot, ci=HeadCiState(PASSING))
        assert count == 0

    async def test_a_bot_review_whose_body_only_points_at_its_threads_is_dismissed(self) -> None:
        snapshot = self._snapshot(thread_resolved=True, body="Found 1 issue, see inline comments.")
        count, _ = await self._call(head="a" * 40, snapshot=snapshot, ci=HeadCiState(PASSING))
        assert count == 1

    async def test_an_unexpected_dismissal_error_keeps_the_step_green(self, tmp_path: Path) -> None:
        from sova.core.steps.resolve_external_reviews import ResolveExternalReviewsStep

        ctx = _make_ctx(tmp_path, pr_number=42)
        with patch(f"{self._MOD}._dismiss_bot_reviews", new=AsyncMock(side_effect=ValueError("bad data"))):
            result = await ResolveExternalReviewsStep().execute(ctx)

        assert result.success
        assert result.summary.startswith("Could not check bot reviews for dismissal")

    @pytest.mark.parametrize(("head", "has_snapshot"), [("a" * 40, False), ("", True)])
    async def test_unreadable_state_is_reported_as_unchecked(self, head: str, has_snapshot: bool) -> None:
        """A head or review read failure is None, not a zero that reads as "nothing to dismiss"."""
        snapshot = self._snapshot(thread_resolved=True) if has_snapshot else None
        count, mock_run = await self._call(head=head, snapshot=snapshot, ci=HeadCiState(PASSING))
        assert count is None
        mock_run.assert_not_awaited()

    async def test_thread_a_person_resolved_without_a_sova_reply_keeps_the_review(self) -> None:
        snapshot = self._snapshot(thread_resolved=True, resolved_with="won't fix", resolver="someone")
        count, mock_run = await self._call(head="a" * 40, snapshot=snapshot, ci=HeadCiState(PASSING))
        assert count == 0
        mock_run.assert_not_awaited()

    async def test_thread_the_reviewer_resolved_itself_counts_as_verified(self) -> None:
        snapshot = self._snapshot(thread_resolved=True, resolved_with="Thanks, fixed.", resolver="rabbit")
        count, _ = await self._call(head="a" * 40, snapshot=snapshot, ci=HeadCiState(PASSING))
        assert count == 1

    async def test_head_moved_while_ci_was_read_dismisses_nothing(self) -> None:
        from sova.core.steps.resolve_external_reviews import _dismiss_bot_reviews

        with (
            patch(f"{self._MOD}.get_pr_head_sha", new=AsyncMock(side_effect=["a" * 40, "b" * 40])),
            patch(
                f"{self._MOD}.fetch_review_snapshot", new=AsyncMock(return_value=self._snapshot(thread_resolved=True))
            ),
            patch(f"{self._MOD}.confirm_head_ci", new=AsyncMock(return_value=HeadCiState(PASSING))),
            patch("sova.adapters.review_threads.run", new_callable=AsyncMock) as mock_run,
        ):
            count = await _dismiss_bot_reviews(42, repo="user/repo", ci_config=CIConfig())
        assert count is None
        mock_run.assert_not_awaited()


class TestFetchThreadsWithAuthorsFilter:
    async def test_filters_by_custom_authors(self) -> None:
        from sova.adapters.external_reviews import _fetch_coderabbit_threads

        graphql_response = json.dumps(
            {
                "data": {
                    "repository": {
                        "pullRequest": {
                            "reviewThreads": {
                                "nodes": [
                                    {
                                        "id": "t1",
                                        "isResolved": False,
                                        "path": "a.py",
                                        "line": 10,
                                        "comments": {"nodes": [{"body": "fix", "author": {"login": "xsovad06"}}]},
                                    },
                                    {
                                        "id": "t2",
                                        "isResolved": False,
                                        "path": "b.py",
                                        "line": 20,
                                        "comments": {"nodes": [{"body": "issue", "author": {"login": "coderabbitai"}}]},
                                    },
                                    {
                                        "id": "t3",
                                        "isResolved": False,
                                        "path": "c.py",
                                        "line": 30,
                                        "comments": {"nodes": [{"body": "nit", "author": {"login": "other-human"}}]},
                                    },
                                    {
                                        "id": "t4",
                                        "isResolved": True,
                                        "path": "d.py",
                                        "line": 40,
                                        "comments": {"nodes": [{"body": "old", "author": {"login": "xsovad06"}}]},
                                    },
                                ]
                            }
                        }
                    }
                }
            }
        )

        with patch("sova.adapters.external_reviews.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = MagicMock(success=True, stdout=graphql_response)
            result = await _fetch_coderabbit_threads(
                "user/repo",
                42,
                authors={"xsovad06", "coderabbitai"},
                github_user="xsovad06",
            )

        assert sorted(result.thread_ids) == ["t1", "t2"]

    async def test_returns_empty_on_failure(self) -> None:
        from sova.adapters.external_reviews import _fetch_coderabbit_threads

        with patch("sova.adapters.external_reviews.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = MagicMock(success=False, stderr="error")
            result = await _fetch_coderabbit_threads("user/repo", 42, authors={"x"}, github_user="x")

        assert result.thread_ids == []
        assert result.findings == []

    async def test_returns_empty_on_bad_json(self) -> None:
        from sova.adapters.external_reviews import _fetch_coderabbit_threads

        with patch("sova.adapters.external_reviews.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = MagicMock(success=True, stdout="not json")
            result = await _fetch_coderabbit_threads("user/repo", 42, authors={"x"}, github_user="x")

        assert result.thread_ids == []

    async def test_skips_threads_without_comments(self) -> None:
        from sova.adapters.external_reviews import _fetch_coderabbit_threads

        graphql_response = json.dumps(
            {
                "data": {
                    "repository": {
                        "pullRequest": {
                            "reviewThreads": {
                                "nodes": [
                                    {
                                        "id": "t1",
                                        "isResolved": False,
                                        "path": "a.py",
                                        "line": 1,
                                        "comments": {"nodes": []},
                                    },
                                ]
                            }
                        }
                    }
                }
            }
        )

        with patch("sova.adapters.external_reviews.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = MagicMock(success=True, stdout=graphql_response)
            result = await _fetch_coderabbit_threads("user/repo", 42, authors={"x"}, github_user="x")

        assert result.thread_ids == []
