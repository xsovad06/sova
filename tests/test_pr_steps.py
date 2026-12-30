"""Create-PR and handoff steps.

Split from tests/test_core.py; see docs/testing-guidelines.md, "Test File Layout".
"""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from sova.adapters.base import Task, TaskState
from sova.config.models import ProjectConfig, TaskSourceConfig
from tests.core_helpers import _make_ctx, _mock_adapter

# Every test in this module runs against the shared per-worker in-memory DB
# (see ``tests/conftest.py:reset_db_rows``).
pytestmark = pytest.mark.usefixtures("reset_db_rows")


class TestCreatePRStep:
    async def test_gate_check_requires_pr_number(self, tmp_path: Path) -> None:
        from sova.core.steps.create_pr import CreatePRStep

        ctx = _make_ctx(tmp_path, pr_number=None)
        step = CreatePRStep()
        gate = await step.validate_output(ctx)
        assert not gate.passed

    @patch("sova.core.steps.create_pr.git_ops.find_pr_for_issue", new_callable=AsyncMock, return_value=None)
    @patch("sova.core.steps.create_pr.invoke")
    @patch("sova.core.steps.create_pr.run")
    @patch("sova.core.steps.create_pr.git_ops.create_pr")
    async def test_execute_assigns_pr_to_user(
        self,
        mock_create_pr,
        mock_run,
        mock_invoke,
        _find,
        tmp_path: Path,
    ) -> None:
        from sova.core.steps.create_pr import CreatePRStep
        from sova.llm.models import LLMResult

        mock_run.side_effect = [
            MagicMock(success=True, stdout="sova/core/x.py\n"),  # git diff --name-only (scope inference)
            MagicMock(success=True, stdout="abc123 feat\n"),
            MagicMock(success=True, stdout=" src/app.py | 1 +\n"),
            MagicMock(success=True, stdout="diff --git a/src/app.py\n+change\n"),
        ]
        mock_invoke.return_value = LLMResult(text="## Summary\n- stuff", model="sonnet", cost_usd=Decimal("0.01"))
        mock_create_pr.return_value = MagicMock(number=10, url="https://github.com/x/y/pull/10")

        adapter = _mock_adapter()
        ctx = _make_ctx(tmp_path, adapter=adapter, branch_name="feat/issue-42")
        ctx.config = ProjectConfig(github_user="xsovad06")
        step = CreatePRStep()

        with patch("sova.core.steps.create_pr.git_ops.assign_pr", new_callable=AsyncMock) as mock_assign:
            result = await step.execute(ctx)

        assert result.success
        mock_assign.assert_awaited_once_with(10, assignee="xsovad06", repo="", github_user="xsovad06")

    @patch("sova.core.steps.create_pr.git_ops.find_pr_for_issue", new_callable=AsyncMock)
    async def test_execute_adopts_existing_pr(self, mock_find, tmp_path: Path) -> None:
        from sova.core.steps.create_pr import CreatePRStep

        mock_find.return_value = MagicMock(number=55, url="https://github.com/x/y/pull/55")

        adapter = _mock_adapter()
        ctx = _make_ctx(tmp_path, adapter=adapter, branch_name="feat/issue-42")
        step = CreatePRStep()
        result = await step.execute(ctx)

        assert result.success
        assert "Adopted existing PR #55" in result.summary
        assert ctx.pr_number == 55
        assert ctx.pr_url == "https://github.com/x/y/pull/55"

    @patch("sova.core.steps.create_pr.git_ops.find_pr_for_issue", new_callable=AsyncMock)
    async def test_execute_transitions_to_in_review_on_adopt(self, mock_find, tmp_path: Path) -> None:
        """Adopting an existing PR must still transition issue to IN_REVIEW."""
        from sova.core.steps.create_pr import CreatePRStep

        mock_find.return_value = MagicMock(number=55, url="https://github.com/x/y/pull/55")

        adapter = _mock_adapter()
        ctx = _make_ctx(tmp_path, adapter=adapter, branch_name="feat/issue-42")
        step = CreatePRStep()
        await step.execute(ctx)

        adapter.transition_state.assert_awaited_once_with("42", TaskState.IN_REVIEW)

    @patch("sova.core.steps.create_pr.git_ops.find_pr_for_issue", new_callable=AsyncMock, return_value=None)
    @patch("sova.core.steps.create_pr.invoke")
    @patch("sova.core.steps.create_pr.run")
    @patch("sova.core.steps.create_pr.git_ops.create_pr")
    async def test_execute_adopts_pr_from_already_exists_error(
        self,
        mock_create_pr,
        mock_run,
        mock_invoke,
        _find,
        tmp_path: Path,
    ) -> None:
        from sova.core.steps.create_pr import CreatePRStep
        from sova.llm.models import LLMResult

        mock_run.side_effect = [
            MagicMock(success=True, stdout="sova/core/x.py\n"),  # git diff --name-only (scope inference)
            MagicMock(success=True, stdout="abc123 feat\n"),
            MagicMock(success=True, stdout=" src/app.py | 1 +\n"),
            MagicMock(success=True, stdout="diff --git a/src/app.py\n+change\n"),
        ]
        mock_invoke.return_value = LLMResult(text="## Summary\n- stuff", model="sonnet", cost_usd=Decimal("0.01"))
        mock_create_pr.side_effect = RuntimeError(
            'a pull request for branch "feat/issue-48809" into branch "master" '
            "already exists: https://github.com/org/repo/pull/3148"
        )

        adapter = _mock_adapter()
        ctx = _make_ctx(tmp_path, adapter=adapter, branch_name="feat/issue-48809")
        step = CreatePRStep()
        result = await step.execute(ctx)

        assert result.success
        assert "Adopted existing PR #3148" in result.summary
        assert ctx.pr_number == 3148

    @patch("sova.core.steps.create_pr.git_ops.find_pr_for_issue", new_callable=AsyncMock, return_value=None)
    @patch("sova.core.steps.create_pr.invoke")
    @patch("sova.core.steps.create_pr.run")
    @patch("sova.core.steps.create_pr.git_ops.create_pr")
    async def test_execute_fails_on_non_duplicate_runtime_error(
        self,
        mock_create_pr,
        mock_run,
        mock_invoke,
        _find,
        tmp_path: Path,
    ) -> None:
        from sova.core.steps.create_pr import CreatePRStep
        from sova.llm.models import LLMResult

        mock_run.side_effect = [
            MagicMock(success=True, stdout="sova/core/x.py\n"),  # git diff --name-only (scope inference)
            MagicMock(success=True, stdout="abc123 feat\n"),
            MagicMock(success=True, stdout=" src/app.py | 1 +\n"),
            MagicMock(success=True, stdout="diff --git a/src/app.py\n+change\n"),
        ]
        mock_invoke.return_value = LLMResult(text="## Summary\n- stuff", model="sonnet", cost_usd=Decimal("0.01"))
        mock_create_pr.side_effect = RuntimeError("permission denied")

        ctx = _make_ctx(tmp_path, branch_name="feat/issue-42")
        step = CreatePRStep()
        result = await step.execute(ctx)

        assert not result.success
        assert "permission denied" in result.error


class TestCreatePRStepJira:
    """PR creation with JIRA task source: title prefix and body link."""

    @patch("sova.core.steps.create_pr.git_ops.find_pr_for_issue", new_callable=AsyncMock, return_value=None)
    @patch("sova.core.steps.create_pr.invoke")
    @patch("sova.core.steps.create_pr.run")
    @patch("sova.core.steps.create_pr.git_ops.create_pr")
    async def test_jira_pr_title_has_ticket_prefix(
        self,
        mock_create_pr,
        mock_run,
        mock_invoke,
        _find,
        tmp_path: Path,
    ) -> None:
        from sova.core.steps.create_pr import CreatePRStep
        from sova.llm.models import LLMResult

        mock_run.side_effect = [
            MagicMock(success=True, stdout="abc123 feat\n"),
            MagicMock(success=True, stdout=" src/app.py | 1 +\n"),
            MagicMock(success=True, stdout="diff --git a/src/app.py\n+change\n"),
        ]
        mock_invoke.return_value = LLMResult(text="## Summary\n- stuff", model="sonnet", cost_usd=Decimal("0.01"))
        mock_create_pr.return_value = MagicMock(number=10, url="https://github.com/x/y/pull/10")

        adapter = _mock_adapter()
        ctx = _make_ctx(
            tmp_path,
            adapter=adapter,
            task=Task(id="48928", title="Improve parity check log output"),
            issue_number="48928",
            branch_name="feat/issue-48928",
        )
        ctx.config = ProjectConfig(
            task_source=TaskSourceConfig(
                type="jira",
                jira_project_key="PROJ",
                jira_base_url="https://jira.example.com",
            )
        )
        step = CreatePRStep()
        result = await step.execute(ctx)

        assert result.success
        title_arg = mock_create_pr.call_args.kwargs["title"]
        assert "[PROJ-48928]" in title_arg


class TestCreatePRStepDiffContent:
    """Tests for diff content inclusion in PR body generation."""

    @patch("sova.core.steps.create_pr.git_ops.find_pr_for_issue", new_callable=AsyncMock, return_value=None)
    @patch("sova.core.steps.create_pr.invoke")
    @patch("sova.core.steps.create_pr.run")
    @patch("sova.core.steps.create_pr.git_ops.create_pr")
    async def test_large_diff_is_truncated(self, mock_create_pr, mock_run, mock_invoke, _find, tmp_path: Path) -> None:
        """Large diffs should be truncated to avoid exceeding LLM context."""
        from sova.core.steps.create_pr import CreatePRStep
        from sova.llm.models import LLMResult

        large_diff = "diff --git a/src/file.py b/src/file.py\n" + ("+" + "x" * 100 + "\n") * 200
        mock_run.side_effect = [
            MagicMock(success=True, stdout="sova/core/x.py\n"),  # git diff --name-only (scope inference)
            MagicMock(success=True, stdout="abc123 feat: add widget\n"),
            MagicMock(success=True, stdout=" src/file.py | 200 ++++\n"),
            MagicMock(success=True, stdout=large_diff),
        ]
        mock_invoke.return_value = LLMResult(text="## Summary\n- stuff", model="sonnet", cost_usd=Decimal("0.01"))
        mock_create_pr.return_value = MagicMock(number=10, url="https://github.com/x/y/pull/10")

        ctx = _make_ctx(tmp_path, branch_name="feat/issue-42", task=Task(id="42", title="Add widget"))
        step = CreatePRStep()
        await step.execute(ctx)

        prompt_arg = mock_invoke.call_args[0][0]
        # Verify truncation: known prefix present, content beyond 8000 absent
        assert "+xxxx" in prompt_arg  # First 5 chars of diff should be present
        assert "x" * 8500 not in prompt_arg  # Content beyond 8000 should be excluded
        assert "truncated" in prompt_arg.lower() or "..." in prompt_arg


class TestHandoffToReviewerStep:
    @pytest.mark.parametrize("warning", [None, "Diff size warning: assessed trivial, diff scores epic"])
    async def test_diff_size_warning_reaches_details_only_when_set(self, tmp_path: Path, warning: str | None) -> None:
        """The address-review pipeline never runs DevelopStep, so its handoff gains no diff_size_warning key."""
        from sova.core.steps.handoff_to_reviewer import HandoffToReviewerStep

        ctx = _make_ctx(tmp_path, adapter=_mock_adapter(), pr_number=42)
        ctx.diff_size_warning = warning

        with (
            patch("sova.core.steps._handoff_helpers.write_handoff", new_callable=AsyncMock),
            patch("sova.core.steps._handoff_helpers.write_handoff_file") as mock_file,
            patch("sova.core.steps._handoff_helpers.notify"),
        ):
            await HandoffToReviewerStep().execute(ctx)

        details = mock_file.call_args[0][1].details
        assert details.get("diff_size_warning") == warning
        assert ("diff_size_warning" in details) is (warning is not None)

    async def test_resumed_run_handoff_carries_only_its_own_spend(self, tmp_path: Path) -> None:
        """Issue #1373: stale-run recovery stores the handoff's cost_usd on the run, so it must exclude the seed."""
        from sova.core.steps.handoff_to_reviewer import HandoffToReviewerStep

        ctx = _make_ctx(
            tmp_path, adapter=_mock_adapter(), pr_number=42, cost_usd=Decimal("5.50"), prior_cost_usd=Decimal("4.00")
        )

        with (
            patch("sova.core.steps._handoff_helpers.write_handoff", new_callable=AsyncMock),
            patch("sova.core.steps._handoff_helpers.write_handoff_file") as mock_file,
            patch("sova.core.steps._handoff_helpers.notify"),
        ):
            await HandoffToReviewerStep().execute(ctx)

        assert mock_file.call_args[0][1].details["cost_usd"] == "1.50"

    async def test_can_skip_when_completed(self, tmp_path: Path) -> None:
        from sova.core.steps.handoff_to_reviewer import HandoffToReviewerStep

        ctx = _make_ctx(tmp_path, completed_steps=frozenset({"handoff_to_reviewer"}))
        step = HandoffToReviewerStep()
        assert await step.can_skip(ctx)

    @staticmethod
    async def _handoff_with_score(tmp_path: Path, score: int, *, gate_enabled: bool = True):
        """Run the step with a confidence score set and return the written handoff."""
        from sova.core.steps.handoff_to_reviewer import HandoffToReviewerStep

        config = ProjectConfig(confidence={"enabled": True, "gate_enabled": gate_enabled})
        ctx = _make_ctx(tmp_path, adapter=_mock_adapter(), pr_number=42, config=config)
        ctx.confidence_score = score

        with (
            patch("sova.core.steps._handoff_helpers.write_handoff", new_callable=AsyncMock),
            patch("sova.core.steps._handoff_helpers.write_handoff_file") as mock_file,
            patch("sova.core.steps._handoff_helpers.notify"),
        ):
            await HandoffToReviewerStep().execute(ctx)

        return mock_file.call_args[0][1]

    async def test_critical_score_forces_manual_review_when_gate_enabled(self, tmp_path: Path) -> None:
        handoff = await self._handoff_with_score(tmp_path, 40)

        assert len(handoff.next_actions) == 1
        review_action = handoff.next_actions[0]
        assert review_action.auto_execute is False
        assert "40/100" in review_action.description
        assert "critical risk" in review_action.description

    async def test_low_score_forces_manual_review_when_gate_enabled(self, tmp_path: Path) -> None:
        handoff = await self._handoff_with_score(tmp_path, 55)

        assert len(handoff.next_actions) == 1
        review_action = handoff.next_actions[0]
        assert review_action.auto_execute is False
        assert "55/100" in review_action.description
        assert "below review threshold" in review_action.description

    async def test_high_score_adds_integrate_action_when_gate_enabled(self, tmp_path: Path) -> None:
        handoff = await self._handoff_with_score(tmp_path, 90)

        assert {a.id for a in handoff.next_actions} == {"review", "integrate"}
        integrate_action = next(a for a in handoff.next_actions if a.id == "integrate")
        assert integrate_action.auto_execute is False
        # Review must not auto-spawn: it would clear the handoff file before the
        # integrate action the score just earned ever reaches the dashboard.
        review_action = next(a for a in handoff.next_actions if a.id == "review")
        assert review_action.auto_execute is False
        assert "90/100" in review_action.description

    async def test_mid_score_leaves_routing_unaffected_when_gate_enabled(self, tmp_path: Path) -> None:
        handoff = await self._handoff_with_score(tmp_path, 70)

        assert len(handoff.next_actions) == 1
        review_action = handoff.next_actions[0]
        assert review_action.auto_execute is True
        assert "70/100" in review_action.description


class TestHandoffToUserStep:
    async def test_writes_handoff_with_integrate_actions(self, tmp_path: Path) -> None:
        from sova.core.steps.handoff_to_user import HandoffToUserStep

        ctx = _make_ctx(tmp_path, pr_number=42)
        step = HandoffToUserStep()

        with (
            patch("sova.core.steps._handoff_helpers.write_handoff", new_callable=AsyncMock),
            patch("sova.core.steps._handoff_helpers.write_handoff_file") as mock_file,
            patch("sova.core.steps._handoff_helpers.notify"),
        ):
            result = await step.execute(ctx)

        assert result.success
        handoff = mock_file.call_args[0][1]
        assert len(handoff.next_actions) == 1
        assert handoff.next_actions[0].id == "integrate"
        assert not handoff.next_actions[0].auto_execute


# ---------------------------------------------------------------------------
# CreatePRStep: branch name to title fallback
# ---------------------------------------------------------------------------


class TestCreatePRTitleFromBranch:
    def test_bare_issue_branch_returns_update_fallback(self) -> None:
        from sova.core.steps.create_pr import _title_from_branch

        assert _title_from_branch("feat/issue-48767") == "update"


# ---------------------------------------------------------------------------
# CreatePRStep: task title fallback via adapter (#438)
# ---------------------------------------------------------------------------


class TestCreatePRStepTitleFallback:
    """When ctx.task is None but an issue number exists, CreatePRStep should
    fetch the issue title from the adapter instead of using 'update'."""

    @patch("sova.core.steps.create_pr.git_ops.find_pr_for_issue", new_callable=AsyncMock, return_value=None)
    @patch("sova.core.steps.create_pr.invoke")
    @patch("sova.core.steps.create_pr.run")
    @patch("sova.core.steps.create_pr.git_ops.create_pr")
    async def test_falls_back_to_branch_name_when_adapter_fails(
        self,
        mock_create_pr,
        mock_run,
        mock_invoke,
        _find,
        tmp_path: Path,
    ) -> None:
        from sova.core.steps.create_pr import CreatePRStep
        from sova.llm.models import LLMResult

        mock_run.return_value = MagicMock(success=True, stdout="abc feat\n")
        mock_invoke.return_value = LLMResult(text="## Summary\n- stuff", model="sonnet", cost_usd=Decimal("0.01"))
        mock_create_pr.return_value = MagicMock(number=10, url="https://github.com/x/y/pull/10")

        adapter = _mock_adapter()
        adapter.get_task.side_effect = RuntimeError("API error")
        ctx = _make_ctx(tmp_path, adapter=adapter, branch_name="feat/issue-375", task=None)

        step = CreatePRStep()
        await step.execute(ctx)
        adapter.get_task.assert_awaited_once_with(ctx.issue_number)

        title_arg = mock_create_pr.call_args.kwargs["title"]
        assert "update" in title_arg

    @patch("sova.core.steps.create_pr.git_ops.find_pr_for_issue", new_callable=AsyncMock, return_value=None)
    @patch("sova.core.steps.create_pr.invoke")
    @patch("sova.core.steps.create_pr.run")
    @patch("sova.core.steps.create_pr.git_ops.create_pr")
    async def test_no_adapter_call_for_issueless_run(
        self,
        mock_create_pr,
        mock_run,
        mock_invoke,
        _find,
        tmp_path: Path,
    ) -> None:
        """Issueless runs should use branch name, not try the adapter."""
        from sova.core.steps.create_pr import CreatePRStep
        from sova.llm.models import LLMResult

        mock_run.return_value = MagicMock(success=True, stdout="abc feat\n")
        mock_invoke.return_value = LLMResult(text="## Summary\n- stuff", model="sonnet", cost_usd=Decimal("0.01"))
        mock_create_pr.return_value = MagicMock(number=10, url="https://github.com/x/y/pull/10")

        adapter = _mock_adapter()
        ctx = _make_ctx(tmp_path, adapter=adapter, issue_number="", branch_name="feat/sprint-plan", task=None)

        step = CreatePRStep()
        await step.execute(ctx)

        adapter.get_task.assert_not_called()
        title_arg = mock_create_pr.call_args.kwargs["title"]
        assert "sprint plan" in title_arg


# ---------------------------------------------------------------------------
# CreatePRStep: issueless runs
# ---------------------------------------------------------------------------


class TestCreatePRStepIssueless:
    async def test_pr_body_truncates_long_issue_body(self, tmp_path: Path) -> None:
        """Issue body excerpts longer than 500 chars should be truncated."""
        from sova.core.steps.create_pr import CreatePRStep

        long_body = "x" * 600
        ctx = _make_ctx(tmp_path, branch_name="feat/issue-42", task=Task(id="42", title="Big", body=long_body))
        body = CreatePRStep._build_fallback_body(ctx, "Big", "abc feat", "x.py | 3 +++")
        assert "## Context" in body
        assert "..." in body
        assert long_body not in body  # should be truncated


class TestHandoffToReviewerRereview:
    """The address-review pipeline ends with HandoffToReviewerStep so the loop reaches
    an approving verdict on the new head without a human click."""

    async def test_address_review_variant_writes_rereview_handoff(self, tmp_path: Path) -> None:
        from sova.core.steps.handoff_to_reviewer import HandoffToReviewerStep

        adapter = _mock_adapter()
        ctx = _make_ctx(tmp_path, adapter=adapter, pr_number=42)
        ctx.task_run_id = 1
        ctx.pipeline_variant = "address_review"
        ctx.addressed_review_findings = [{"file": "a.py", "line": 1, "severity": 5, "description": "x"}]
        step = HandoffToReviewerStep()

        with (
            patch("sova.core.steps._handoff_helpers.write_handoff", new_callable=AsyncMock) as mock_db,
            patch("sova.core.steps._handoff_helpers.write_handoff_file") as mock_file,
            patch("sova.core.steps._handoff_helpers.notify"),
        ):
            result = await step.execute(ctx)

        assert result.success
        assert "re-review" in result.summary
        agent_handoff = mock_db.call_args[0][1]
        assert agent_handoff.phase == "address_review"
        assert agent_handoff.next_action == "review"
        assert agent_handoff.addressed_findings == ctx.addressed_review_findings
        handoff = mock_file.call_args[0][1]
        assert [a.id for a in handoff.next_actions] == ["review"]
        assert handoff.next_actions[0].auto_execute is True
        assert handoff.next_actions[0].args["role"] == "reviewer"
