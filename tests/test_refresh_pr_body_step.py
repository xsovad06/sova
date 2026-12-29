"""Tests for RefreshPrBodyStep: regenerates the PR body after address-review
changes the diff, without disturbing sections it did not generate (e.g.
Confidence Score)."""

from __future__ import annotations

import re
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from sova.adapters.base import Task, TaskState
from sova.config.models import ProjectConfig
from sova.core.context import ExecutionContext
from sova.core.steps._pr_body import classify_sections, record_section_hashes
from sova.core.steps.base import StepResult
from sova.core.steps.create_pr import CreatePRStep, _title_from_branch
from sova.core.steps.refresh_pr_body import RefreshPrBodyStep
from sova.llm.models import LLMResult
from sova.utils.gh import parse_issue_links

OWNED_BODY = record_section_hashes("## Summary\n- old")


def _mock_adapter() -> AsyncMock:
    adapter = AsyncMock()
    adapter.get_state.return_value = TaskState.RESEARCHED
    adapter.get_task.return_value = Task(id="42", title="Fix the bug", body="We need a fix")
    return adapter


def _git_results(commit_log: str = "", diff_stat: str = "", diff_content: str = "") -> list[MagicMock]:
    """Results for the step's three git calls, in order: log, diff --stat, diff."""
    return [MagicMock(success=True, stdout=out) for out in (commit_log, diff_stat, diff_content)]


def _make_ctx(tmp_path: Path, **kwargs) -> ExecutionContext:
    defaults = {
        "project_dir": tmp_path,
        "config": ProjectConfig(),
        "adapter": _mock_adapter(),
        "issue_number": "42",
        "role": "developer",
        "pr_number": 99,
    }
    defaults.update(kwargs)
    return ExecutionContext(**defaults)


class TestRefreshPrBodyStepNoPR:
    async def test_no_pr_number_is_a_noop(self, tmp_path: Path) -> None:
        ctx = _make_ctx(tmp_path, pr_number=None)
        result = await RefreshPrBodyStep().execute(ctx)

        assert result.success
        assert "No PR to refresh" in result.summary


class TestRefreshPrBodyStepSuccess:
    @patch("sova.core.steps.refresh_pr_body.update_pr_body", new_callable=AsyncMock)
    @patch("sova.core.steps.refresh_pr_body.get_pr_body", new_callable=AsyncMock)
    @patch("sova.core.steps.refresh_pr_body.invoke")
    @patch("sova.core.steps.refresh_pr_body.run")
    async def test_refreshes_body_without_disturbing_confidence_score(
        self, mock_run, mock_invoke, mock_get_body, mock_update_body, tmp_path: Path
    ) -> None:
        mock_run.side_effect = _git_results(
            "abc123 fix: address review\n", " src/app.py | 2 ++\n", "diff --git a/src/app.py\n+change\n"
        )
        mock_invoke.return_value = LLMResult(
            text="## Summary\n- new summary\n\n## Review guidance\n- look here\n\n## Test plan\n- ran tests",
            model="sonnet",
            cost_usd=Decimal("0.01"),
        )
        mock_get_body.return_value = record_section_hashes(
            "## Summary\nold summary\n\n## Review guidance\nold guidance\n\n"
            "## Test plan\nold plan\n\nCloses #42\n\n## Confidence Score\n\n**85/100**\n"
        )

        ctx = _make_ctx(tmp_path)
        result = await RefreshPrBodyStep().execute(ctx)

        assert result.success
        new_body = mock_update_body.call_args.kwargs["body"]
        assert "new summary" in new_body
        assert "look here" in new_body
        assert "ran tests" in new_body
        assert "old summary" not in new_body
        assert "Closes #42" in new_body
        assert "**85/100**" in new_body
        assert "## Confidence Score" in new_body

    @patch("sova.core.steps.refresh_pr_body.update_pr_body", new_callable=AsyncMock)
    @patch("sova.core.steps.refresh_pr_body.get_pr_body", new_callable=AsyncMock)
    @patch("sova.core.steps.refresh_pr_body.invoke")
    @patch("sova.core.steps.refresh_pr_body.run")
    async def test_prompt_never_requests_a_title_block(
        self, mock_run, mock_invoke, mock_get_body, mock_update_body, tmp_path: Path
    ) -> None:
        """This step only refreshes the body, never the title: the title
        block build_prompt() offers must not even be requested here, rather
        than being requested and then stripped off every response."""
        from sova.core.steps._pr_body import TITLE_MARKER

        mock_run.side_effect = _git_results(
            "abc123 fix: address review\n", " src/app.py | 2 ++\n", "diff --git a/src/app.py\n+change\n"
        )
        mock_invoke.return_value = LLMResult(
            text="## Summary\n- new summary\n\n## Review guidance\n- look here\n\n## Test plan\n- ran tests",
            model="sonnet",
            cost_usd=Decimal("0.01"),
        )
        mock_get_body.return_value = record_section_hashes(
            "## Summary\nold\n\n## Review guidance\nold\n\n## Test plan\nold\n\nCloses #42\n"
        )

        ctx = _make_ctx(tmp_path)
        await RefreshPrBodyStep().execute(ctx)

        prompt = mock_invoke.call_args[0][0]
        assert TITLE_MARKER not in prompt

    @patch("sova.core.steps.refresh_pr_body.update_pr_body", new_callable=AsyncMock)
    @patch("sova.core.steps.refresh_pr_body.get_pr_body", new_callable=AsyncMock)
    @patch("sova.core.steps.refresh_pr_body.invoke")
    @patch("sova.core.steps.refresh_pr_body.run")
    async def test_refetches_the_issue_for_the_prompt(
        self, mock_run, mock_invoke, mock_get_body, mock_update_body, tmp_path: Path
    ) -> None:
        """The issue may have been edited since create_pr ran; the step must
        re-fetch it rather than trust a stale ctx.task."""
        mock_run.side_effect = _git_results(
            "abc123 fix: address review\n", " src/app.py | 2 ++\n", "diff --git a/src/app.py\n+change\n"
        )
        mock_invoke.return_value = LLMResult(
            text="## Summary\n- stuff\n\n## Review guidance\n- stuff\n\n## Test plan\n- stuff\n",
            model="sonnet",
            cost_usd=Decimal("0.01"),
        )
        mock_get_body.return_value = record_section_hashes(
            "## Summary\nold\n\n## Review guidance\nold\n\n## Test plan\nold\n\nCloses #42\n"
        )

        adapter = _mock_adapter()
        adapter.get_task.return_value = Task(id="42", title="Fix the bug", body="Updated issue body")
        ctx = _make_ctx(tmp_path, adapter=adapter)
        ctx.task = Task(id="42", title="stale cached title", body="stale body with no criteria")

        result = await RefreshPrBodyStep().execute(ctx)

        assert result.success
        adapter.get_task.assert_awaited_once_with("42")
        prompt = mock_invoke.call_args[0][0]
        assert "Updated issue body" in prompt
        assert "stale body with no criteria" not in prompt
        assert "Closes #42" in mock_update_body.call_args.kwargs["body"]

    @pytest.mark.parametrize(
        "section",
        [
            "Part of #42\n\nPer-criterion verdicts could not be parsed; every criterion is listed below.\n",
            "Part of #42\n\nNot done in this PR:\n- B (requires owner/manual action)\n",
            "Part of #42\n\nNot done in this PR:\n- B (unverified)\n",
            "Part of #42\n\nNot done in this PR:\n- B\n",
        ],
    )
    async def test_every_pre_change_part_of_shape_is_kept_like_a_hand_written_one(
        self, section: str, tmp_path: Path
    ) -> None:
        """Retired verdict-path output (marked or not) cannot be told from a hand-written body, and "Part of"
        is inert at merge for both: the refresh leaves the link as it stands."""
        result, update, _ = await TestRefreshPrBodyStepIssueSectionMismatch._run_step(
            tmp_path, f"## Summary\nold\n\n## Issue\n\n{section}"
        )

        new_body = update.call_args.kwargs["body"]
        assert parse_issue_links(new_body).closes == ()
        assert "Part of #42" in new_body
        assert result.summary == "Refreshed PR #99 body (kept existing Part of #42)"

    @patch("sova.core.steps.refresh_pr_body.update_pr_body", new_callable=AsyncMock)
    @patch("sova.core.steps.refresh_pr_body.get_pr_body", new_callable=AsyncMock)
    @patch("sova.core.steps.refresh_pr_body.invoke")
    @patch("sova.core.steps.refresh_pr_body.run")
    async def test_heading_case_drift_still_leaves_exactly_one_closing_reference(
        self, mock_run, mock_invoke, mock_get_body, mock_update_body, tmp_path: Path
    ) -> None:
        """The closing decision lives in its own ``## Issue`` section, so even
        when the LLM's heading casing drifts from the existing body's (``##
        Test Plan`` vs ``## Test plan``), the closing reference itself is
        never duplicated or lost."""
        mock_run.side_effect = _git_results(
            "abc123 fix: address review\n", " src/app.py | 2 ++\n", "diff --git a/src/app.py\n+change\n"
        )
        mock_invoke.return_value = LLMResult(
            text="## Summary\n- new\n\n## Review guidance\n- new\n\n## Test Plan\n- new plan",
            model="sonnet",
            cost_usd=Decimal("0.01"),
        )
        mock_get_body.return_value = record_section_hashes(
            "## Summary\nold\n\n## Review guidance\nold\n\n## Test plan\nold plan\n\n"
            "## Issue\n\nCloses #42\n\n## Confidence Score\n\n**50/100**\n"
        )

        ctx = _make_ctx(tmp_path)
        result = await RefreshPrBodyStep().execute(ctx)

        assert result.success
        new_body = mock_update_body.call_args.kwargs["body"]
        assert new_body.count("Closes #42") == 1
        assert "new plan" in new_body
        assert "**50/100**" in new_body

    @patch("sova.core.steps.refresh_pr_body.update_pr_body", new_callable=AsyncMock)
    @patch("sova.core.steps.refresh_pr_body.get_pr_body", new_callable=AsyncMock)
    @patch("sova.core.steps.refresh_pr_body.invoke")
    @patch("sova.core.steps.refresh_pr_body.run")
    async def test_legacy_body_with_heading_drift_leaves_exactly_one_closing_reference(
        self, mock_run, mock_invoke, mock_get_body, mock_update_body, tmp_path: Path
    ) -> None:
        """A PR opened before the dedicated ``## Issue`` heading existed (or by
        the unchanged ``/pr`` command) carries its closing keyword as trailing
        text inside whatever section happens to be last, not under its own
        heading. The stray keyword must be removed rather than survive next
        to the fresh one."""
        mock_run.side_effect = _git_results(
            "abc123 fix: address review\n", " src/app.py | 2 ++\n", "diff --git a/src/app.py\n+change\n"
        )
        mock_invoke.return_value = LLMResult(
            text="## Summary\n- new\n\n## Review guidance\n- new\n\n## Test Plan\n- new plan\n",
            model="sonnet",
            cost_usd=Decimal("0.01"),
        )
        mock_get_body.return_value = record_section_hashes("## Summary\nold\n\n## Test plan\nold plan\n\nCloses #42\n")

        result = await RefreshPrBodyStep().execute(_make_ctx(tmp_path))

        assert result.success
        new_body = mock_update_body.call_args.kwargs["body"]
        assert new_body.count("Closes #42") == 1


class TestRefreshPrBodyStepUnresolvedTask:
    """An unresolvable issue only thins the prompt: the closing section never depends on it."""

    @patch("sova.core.steps.refresh_pr_body.update_pr_body", new_callable=AsyncMock)
    @patch("sova.core.steps.refresh_pr_body.get_pr_body", new_callable=AsyncMock)
    @patch("sova.core.steps.refresh_pr_body.invoke")
    @patch("sova.core.steps.refresh_pr_body.run")
    async def test_no_cached_task_and_fetch_failure_still_writes_closes(
        self, mock_run, mock_invoke, mock_get_body, mock_update_body, tmp_path: Path
    ) -> None:
        mock_run.side_effect = _git_results("abc123 fix: thing\n", " src/app.py | 1 +\n", "diff --git a/x\n")
        mock_invoke.return_value = LLMResult(
            text="## Summary\n- new\n\n## Review guidance\n- new\n\n## Test plan\n- new", model="sonnet"
        )
        mock_get_body.return_value = record_section_hashes(
            "## Summary\nold\n\n## Test plan\nold\n\n## Issue\n\nCloses #42\n"
        )

        adapter = _mock_adapter()
        adapter.get_task.side_effect = RuntimeError("gh issue view failed")
        ctx = _make_ctx(tmp_path, adapter=adapter)
        ctx.task = None

        result = await RefreshPrBodyStep().execute(ctx)

        assert result.success
        new_body = mock_update_body.call_args.kwargs["body"]
        assert new_body.count("Closes #42") == 1
        assert "- new" in new_body


class TestRefreshPrBodyStepGitFailure:
    """A git failure must never be read as "verified bad": the diff/log
    calls failing leaves no real evidence to describe the diff or verdict
    criteria from, so the step skips the whole refresh (never calling the
    LLM or touching the PR body) rather than overwrite a correct
    Summary/Review guidance/Test plan with text generated from the issue
    alone, or a false "Part of #N" derived from "(unavailable)"."""

    @patch("sova.core.steps.refresh_pr_body.update_pr_body", new_callable=AsyncMock)
    @patch("sova.core.steps.refresh_pr_body.get_pr_body", new_callable=AsyncMock)
    @patch("sova.core.steps.refresh_pr_body.invoke")
    @patch("sova.core.steps.refresh_pr_body.run")
    async def test_all_git_calls_failing_skips_the_whole_refresh(
        self, mock_run, mock_invoke, mock_get_body, mock_update_body, tmp_path: Path
    ) -> None:
        mock_run.return_value = MagicMock(success=False, stdout="")
        mock_get_body.return_value = record_section_hashes("## Summary\nold\n")

        adapter = _mock_adapter()
        adapter.get_task.return_value = Task(
            id="42", title="Fix the bug", body="## Acceptance Criteria\n- [ ] A\n- [ ] B\n"
        )
        ctx = _make_ctx(tmp_path, adapter=adapter)

        result = await RefreshPrBodyStep().execute(ctx)

        assert result.success
        assert "could not collect the branch diff" in result.summary
        mock_invoke.assert_not_called()
        mock_get_body.assert_awaited_once()
        mock_update_body.assert_not_awaited()


class TestRefreshPrBodyStepFailures:
    @patch("sova.core.steps.refresh_pr_body.get_pr_body", new_callable=AsyncMock, return_value=OWNED_BODY)
    @patch("sova.core.steps.refresh_pr_body.invoke")
    @patch("sova.core.steps.refresh_pr_body.run")
    async def test_llm_failure_is_non_fatal(self, mock_run, mock_invoke, _mock_get_body, tmp_path: Path) -> None:
        mock_run.side_effect = _git_results()
        mock_invoke.side_effect = RuntimeError("LLM timeout")

        ctx = _make_ctx(tmp_path)
        result = await RefreshPrBodyStep().execute(ctx)

        assert result.success
        assert "skipped (non-fatal)" in result.summary

    @patch("sova.core.steps.refresh_pr_body.get_pr_body", new_callable=AsyncMock, return_value=OWNED_BODY)
    @patch("sova.core.steps.refresh_pr_body.invoke")
    @patch("sova.core.steps.refresh_pr_body.run")
    async def test_llm_non_runtime_error_is_also_non_fatal(
        self, mock_run, mock_invoke, _mock_get_body, tmp_path: Path
    ) -> None:
        """invoke() routes through guard_prompt(), which can raise
        PromptInjectionError (a plain Exception, not a RuntimeError); this
        step's own contract is that a failure here must never abort the
        address-review round."""
        mock_run.side_effect = _git_results()
        mock_invoke.side_effect = ValueError("prompt injection risk too high")

        ctx = _make_ctx(tmp_path)
        result = await RefreshPrBodyStep().execute(ctx)

        assert result.success
        assert "skipped (non-fatal)" in result.summary

    @patch("sova.core.steps.refresh_pr_body.get_pr_body", new_callable=AsyncMock)
    @patch("sova.core.steps.refresh_pr_body.invoke")
    @patch("sova.core.steps.refresh_pr_body.run")
    async def test_pr_body_read_failure_is_non_fatal(
        self, mock_run, mock_invoke, mock_get_body, tmp_path: Path
    ) -> None:
        mock_run.side_effect = _git_results()
        mock_invoke.return_value = LLMResult(
            text="## Summary\n- a\n\n## Review guidance\n- b\n\n## Test plan\n- c", model="sonnet"
        )
        mock_get_body.side_effect = RuntimeError("gh pr view failed")

        ctx = _make_ctx(tmp_path)
        result = await RefreshPrBodyStep().execute(ctx)

        assert result.success
        assert "could not read PR body" in result.summary

    @patch("sova.core.steps.refresh_pr_body.get_pr_body", new_callable=AsyncMock)
    @patch("sova.core.steps.refresh_pr_body.invoke")
    @patch("sova.core.steps.refresh_pr_body.run")
    async def test_pr_body_read_non_runtime_error_is_also_non_fatal(
        self, mock_run, mock_invoke, mock_get_body, tmp_path: Path
    ) -> None:
        mock_run.side_effect = _git_results()
        mock_invoke.return_value = LLMResult(
            text="## Summary\n- a\n\n## Review guidance\n- b\n\n## Test plan\n- c", model="sonnet"
        )
        mock_get_body.side_effect = ValueError("gh env resolution failed")

        ctx = _make_ctx(tmp_path)
        result = await RefreshPrBodyStep().execute(ctx)

        assert result.success
        assert "could not read PR body" in result.summary


class TestRefreshPrBodyStepNoSections:
    @patch("sova.core.steps.refresh_pr_body.update_pr_body", new_callable=AsyncMock)
    @patch("sova.core.steps.refresh_pr_body.get_pr_body", new_callable=AsyncMock)
    @patch("sova.core.steps.refresh_pr_body.invoke")
    @patch("sova.core.steps.refresh_pr_body.run")
    async def test_heading_less_llm_output_skips_update_instead_of_a_silent_noop(
        self, mock_run, mock_invoke, mock_get_body, mock_update_body, tmp_path: Path
    ) -> None:
        """A heading-less LLM response (no issue to wrap it in ``## Issue``
        either, since this is an issue-less run) must not be reported as a
        successful refresh when it changed nothing: ``update_pr_body`` must
        never even be called."""
        mock_run.side_effect = _git_results("abc123 chore: cleanup\n")
        mock_invoke.return_value = LLMResult(
            text="Just some plain prose with no markdown headings at all.", model="sonnet"
        )

        mock_get_body.return_value = OWNED_BODY

        ctx = _make_ctx(tmp_path, issue_number="")
        ctx.task = Task(id="", title="Ad-hoc cleanup", body="")
        result = await RefreshPrBodyStep().execute(ctx)

        assert result.success
        assert "no sections" in result.summary.lower()
        mock_get_body.assert_awaited_once()
        mock_update_body.assert_not_awaited()


class TestRefreshPrBodyStepValidateOutput:
    @patch("sova.core.steps.refresh_pr_body.get_pr_body", new_callable=AsyncMock)
    async def test_skipped_refresh_passes_without_reading(self, mock_get_body: AsyncMock, tmp_path: Path) -> None:
        gate = await RefreshPrBodyStep().validate_output(_make_ctx(tmp_path))
        assert gate.passed
        mock_get_body.assert_not_awaited()

    @pytest.mark.parametrize(
        ("reads", "passed"),
        [
            (["## Summary\r\n- new\r\n"], True),
            (["## Summary\n- old\n"], False),
            ([RuntimeError("Failed to get body for PR #99"), "## Summary\n- new\n"], True),
            ([RuntimeError("Failed to get body for PR #99")] * 2, False),
        ],
        ids=["same_body_crlf", "other_body", "read_failed_once", "read_failed_twice"],
    )
    async def test_written_body_is_read_back(self, reads: list[object], passed: bool, tmp_path: Path) -> None:
        step = RefreshPrBodyStep()
        step._written_body = "## Summary\n- new"
        with patch(
            "sova.core.steps.refresh_pr_body.get_pr_body", new_callable=AsyncMock, side_effect=reads
        ) as mock_get_body:
            gate = await step.validate_output(_make_ctx(tmp_path))
        assert gate.passed is passed
        assert mock_get_body.await_count == len(reads)


class TestRefreshPrBodyStepGitRanges:
    """The three-dot range is the merge-base diff for "git diff", but the
    symmetric difference for "git log". An address-review round usually
    happens after the base branch moved, so a three-dot log would list the
    base's own new commits as if this branch had made them. Both ranges use
    the remote-tracking ref: the address-review pipeline's rebase step
    fetches and rebases onto origin/{base} without ever moving the local
    ref, so a stale local base would otherwise pollute both ranges with the
    base's own commits since the PR's fork point."""

    @patch("sova.core.steps.refresh_pr_body.update_pr_body", new_callable=AsyncMock)
    @patch("sova.core.steps.refresh_pr_body.get_pr_body", new_callable=AsyncMock)
    @patch("sova.core.steps.refresh_pr_body.invoke")
    @patch("sova.core.steps.refresh_pr_body.run")
    async def test_git_log_uses_two_dot_range_and_diff_uses_three(
        self, mock_run, mock_invoke, mock_get_body, _mock_update_body, tmp_path: Path
    ) -> None:
        mock_run.side_effect = _git_results("abc123 fix: thing\n", " src/app.py | 1 +\n", "diff --git a/src/app.py\n")
        mock_invoke.return_value = LLMResult(
            text="## Summary\n- a\n\n## Review guidance\n- b\n\n## Test plan\n- c", model="sonnet"
        )
        mock_get_body.return_value = record_section_hashes("## Summary\nold\n")

        ctx = _make_ctx(tmp_path)
        result = await RefreshPrBodyStep().execute(ctx)

        assert result.success
        calls = [call.args for call in mock_run.call_args_list]
        assert calls[0][:3] == ("git", "log", f"origin/{ctx.base_branch}..HEAD")
        for args in calls[1:]:
            assert args[:2] == ("git", "diff")
            assert args[2] == f"origin/{ctx.base_branch}...HEAD"


class TestRefreshPrBodyStepIssueless:
    @patch("sova.core.steps.refresh_pr_body.update_pr_body", new_callable=AsyncMock)
    @patch("sova.core.steps.refresh_pr_body.get_pr_body", new_callable=AsyncMock)
    @patch("sova.core.steps.refresh_pr_body.invoke")
    @patch("sova.core.steps.refresh_pr_body.run")
    async def test_issueless_run_writes_no_closing_block(
        self, mock_run, mock_invoke, mock_get_body, mock_update_body, tmp_path: Path
    ) -> None:
        """With no issue there is nothing to close, so the refreshed body is
        the LLM's sections verbatim."""
        mock_run.side_effect = _git_results("abc123 chore: cleanup\n")
        mock_invoke.return_value = LLMResult(
            text="## Summary\n- cleanup\n\n## Review guidance\n- b\n\n## Test plan\n- c", model="sonnet"
        )
        mock_get_body.return_value = record_section_hashes("## Summary\nold\n")

        ctx = _make_ctx(tmp_path, issue_number="")
        ctx.task = Task(id="", title="Ad-hoc cleanup", body="")
        result = await RefreshPrBodyStep().execute(ctx)

        assert result.success
        new_body = mock_update_body.call_args.kwargs["body"]
        assert "cleanup" in new_body
        assert "Closes #" not in new_body
        assert "Part of #" not in new_body


class TestRefreshPrBodyStepResolveTask:
    async def test_refetch_failure_falls_back_to_cached_task(self, tmp_path: Path) -> None:
        adapter = _mock_adapter()
        adapter.get_task.side_effect = RuntimeError("gh issue view failed")
        ctx = _make_ctx(tmp_path, adapter=adapter)
        ctx.task = Task(id="42", title="Cached title", body="Cached body")

        title, body = await RefreshPrBodyStep._resolve_task(ctx)

        assert (title, body) == ("Cached title", "Cached body")

    async def test_no_task_at_all_falls_back_to_branch_name(self, tmp_path: Path) -> None:
        adapter = _mock_adapter()
        adapter.get_task.side_effect = RuntimeError("gh issue view failed")
        ctx = _make_ctx(tmp_path, adapter=adapter, branch_name="feat/make-it-work")
        ctx.task = None

        title, body = await RefreshPrBodyStep._resolve_task(ctx)

        assert body == ""
        assert title == _title_from_branch("feat/make-it-work")


class TestRefreshPrBodyStepIssueSectionMismatch:
    """An existing "## Issue" section naming a different issue from the run's
    leaves the whole body untouched: the run's issue is the value in doubt, and
    every fresh section was generated from that issue's title and criteria."""

    @staticmethod
    async def _run_step(
        tmp_path: Path,
        existing_body: str,
        *,
        issue_number: str = "42",
        llm_text: str = "## Summary\n- new\n\n## Review guidance\n- new\n\n## Test plan\n- new",
        owned: bool = True,
        body_after_call: str | Exception | None = None,
        **ctx_kwargs,
    ) -> tuple[StepResult, AsyncMock, MagicMock]:
        """Run the step on *existing_body*, with every generated section in it recorded as SOVA's unless *owned* is
        False. *body_after_call* is what the PR's body reads as (or raises) once the model has answered."""
        first_read = record_section_hashes(existing_body) if owned else existing_body
        second_read = first_read if body_after_call is None else body_after_call
        with (
            patch("sova.core.steps.refresh_pr_body.update_pr_body", new_callable=AsyncMock) as mock_update_body,
            patch("sova.core.steps.refresh_pr_body.get_pr_body", new_callable=AsyncMock) as mock_get_body,
            patch("sova.core.steps.refresh_pr_body.invoke") as mock_invoke,
            patch("sova.core.steps.refresh_pr_body.run") as mock_run,
        ):
            mock_run.side_effect = _git_results("abc123 fix: thing\n", " src/app.py | 1 +\n", "diff --git a/x\n")
            mock_invoke.return_value = LLMResult(text=llm_text, model="sonnet")
            mock_get_body.side_effect = [first_read, second_read]
            ctx = _make_ctx(tmp_path, issue_number=issue_number, **ctx_kwargs)
            result = await RefreshPrBodyStep().execute(ctx)
        return result, mock_update_body, mock_invoke

    async def test_closes_section_naming_another_issue_is_kept(self, tmp_path: Path) -> None:
        result, update, _ = await self._run_step(tmp_path, "## Summary\nold\n\n## Issue\n\nCloses #12\n")

        assert result.success
        update.assert_not_awaited()
        assert "skipped" in result.summary
        assert "#12" in result.summary
        assert "#42" in result.summary

    async def test_part_of_section_naming_another_issue_is_kept(self, tmp_path: Path) -> None:
        result, update, _ = await self._run_step(tmp_path, "## Summary\nold\n\n## Issue\n\nPart of #12\n")

        update.assert_not_awaited()
        assert "#12" in result.summary

    async def test_pr_1351_body_with_run_resolved_to_the_stray_issue_is_kept(self, tmp_path: Path) -> None:
        """The incident: PR #1351 (branch fix/issue-1340) also closed #12, the run was
        recorded as issue 12, and the refresh rewrote "Closes #1340" as "Closes #12"."""
        body = (
            "## Summary\n- Integrate and after-merge stop closing issues by hand.\n\n"
            '## Review guidance\n- Keyword matching is textual: "does not close #12" still closes #12.\n\n'
            "## Issue\n\nCloses #1340\n"
        )
        result, update, _ = await self._run_step(tmp_path, body, issue_number="12", branch_name="fix/issue-1340")

        update.assert_not_awaited()
        assert "#1340" in result.summary
        assert "#12" in result.summary

    async def test_section_naming_the_run_issue_among_several_is_rewritten(self, tmp_path: Path) -> None:
        result, update, _ = await self._run_step(tmp_path, "## Summary\nold\n\n## Issue\n\nCloses #12\nCloses #42\n")

        new_body = update.call_args.kwargs["body"]
        assert "Closes #42" in new_body
        assert "Closes #12" not in new_body
        assert result.summary == "Refreshed PR #99 body"

    async def test_part_of_section_for_the_run_issue_is_kept_and_reported(self, tmp_path: Path) -> None:
        result, update, _ = await self._run_step(tmp_path, "## Summary\nold\n\n## Issue\n\nPart of #42\n")

        new_body = update.call_args.kwargs["body"]
        assert "Part of #42" in new_body
        assert "Closes #42" not in new_body
        assert "- new" in new_body
        assert result.summary == "Refreshed PR #99 body (kept existing Part of #42)"

    async def test_hand_written_part_of_with_a_plain_not_done_list_is_kept(self, tmp_path: Path) -> None:
        """/pr used to teach people to write ``Part of #N`` plus a ``Not done in this PR:`` list: the refresh
        leaves it."""
        result, update, _ = await self._run_step(
            tmp_path, "## Summary\nold\n\n## Issue\n\nPart of #42\n\nNot done in this PR:\n- the migration\n"
        )

        new_body = update.call_args.kwargs["body"]
        assert parse_issue_links(new_body).closes == ()
        assert "Part of #42" in new_body
        assert "- the migration" in new_body
        assert result.summary == "Refreshed PR #99 body (kept existing Part of #42)"

    async def test_heading_less_part_of_is_kept_too(self, tmp_path: Path) -> None:
        """parse_issue_links() reads the whole body when there is no ``## Issue`` section, so the guard does too."""
        result, update, _ = await self._run_step(
            tmp_path, "Part of #42, the rest follows in a later PR.\n\n## Summary\nold\n"
        )

        new_body = update.call_args.kwargs["body"]
        assert "Part of #42" in new_body
        assert parse_issue_links(new_body).closes == ()
        assert "Closes #42" not in new_body
        assert "kept existing Part of #42" in result.summary

    async def test_kept_part_of_neutralizes_a_closing_keyword_in_the_refreshed_prose(self, tmp_path: Path) -> None:
        """GitHub honors a closing keyword anywhere in the body: refreshed prose must not close the issue."""
        result, update, _ = await self._run_step(
            tmp_path,
            "## Summary\nold\n\n## Issue\n\nPart of #42\n",
            llm_text="## Summary\n- This PR fixes #42 by rewiring the parser\n\n## Test plan\n- Resolves #42 in tests",
        )

        new_body = update.call_args.kwargs["body"]
        # GitHub honors a closing keyword anywhere in the body, not only in the ``## Issue`` section that
        # parse_issue_links() reads here, so the assertion covers the whole body.
        assert re.search(r"(?i)\b(clos(e|es|ed)|fix(es|ed)?|resolv(e|es|ed))\s*:?\s*#42\b", new_body) is None
        assert "rewiring the parser" in new_body

    async def test_section_that_also_closes_the_run_issue_is_rewritten(self, tmp_path: Path) -> None:
        _, update, _ = await self._run_step(tmp_path, "## Summary\nold\n\n## Issue\n\nPart of #42\nCloses #42\n")

        assert "Closes #42" in update.call_args.kwargs["body"]

    async def test_jira_only_section_is_not_a_mismatch(self, tmp_path: Path) -> None:
        result, update, _ = await self._run_step(
            tmp_path, "## Summary\nold\n\n## Issue\n\n[PROJ-7](https://jira.example.com/browse/PROJ-7)\n"
        )

        assert result.summary == "Refreshed PR #99 body"
        assert update.call_args.kwargs["body"].count("## Issue") == 1

    async def test_body_without_issue_section_is_not_a_mismatch(self, tmp_path: Path) -> None:
        result, update, _ = await self._run_step(tmp_path, "## Summary\nold\n")

        assert "Closes #42" in update.call_args.kwargs["body"]
        assert result.summary == "Refreshed PR #99 body"

    async def test_closing_keyword_in_code_span_is_not_a_mismatch(self, tmp_path: Path) -> None:
        result, update, _ = await self._run_step(tmp_path, "## Summary\nold\n\n## Issue\n\nSee `Closes #12`\n")

        assert "Closes #42" in update.call_args.kwargs["body"]
        assert result.summary == "Refreshed PR #99 body"

    async def test_issueless_run_reports_no_mismatch(self, tmp_path: Path) -> None:
        result, update, _ = await self._run_step(
            tmp_path, "## Summary\nold\n\n## Issue\n\nCloses #12\n", issue_number=""
        )

        assert result.success
        assert result.summary == "Refreshed PR #99 body"

    async def test_mismatch_skips_diff_collection_and_the_llm_call(self, tmp_path: Path) -> None:
        with patch.object(RefreshPrBodyStep, "_collect_diff", new_callable=AsyncMock) as mock_collect:
            result, update, invoke_mock = await self._run_step(tmp_path, "## Summary\nold\n\n## Issue\n\nCloses #12\n")
            mock_collect.assert_not_called()

        invoke_mock.assert_not_called()
        update.assert_not_awaited()
        assert "skipped" in result.summary

    async def test_lowercase_issue_heading_is_not_read_as_the_section(self, tmp_path: Path) -> None:
        """Same casing rule as the dashboard resolver and parse_issue_links(): only ``## Issue`` counts."""
        result, update, _ = await self._run_step(tmp_path, "## Summary\nold\n\n## issue\n\nCloses #12\n")

        assert result.summary == "Refreshed PR #99 body"
        update.assert_awaited_once()


class TestRefreshPrBodyStepSectionOwnership:
    """The refresh replaces a section only while it still holds the text SOVA recorded in the body's marker."""

    _BODY = (
        "## Summary\n- old summary\n\n## Review guidance\n- old guidance\n\n## Test plan\n- old plan\n\n"
        "## Issue\n\nCloses #42\n"
    )

    @staticmethod
    async def _run(tmp_path: Path, body: str, **kwargs: Any) -> tuple[StepResult, AsyncMock, MagicMock]:
        return await TestRefreshPrBodyStepIssueSectionMismatch._run_step(tmp_path, body, owned=False, **kwargs)

    @pytest.mark.parametrize(
        ("body", "issue_number", "named"),
        [
            pytest.param(_BODY, "42", "Summary, Review guidance, Test plan", id="written-by-pr-command"),
            pytest.param("## Test Plan\n- by hand\n\nCloses #42", "42", "kept Test plan", id="closes-in-a-section"),
            pytest.param("## Summary\n- by hand\n\nPart of #42", "42", "kept existing Part of #42", id="part-of"),
            pytest.param("## Motivation\nby hand", "", "no section SOVA generates", id="issueless-run"),
        ],
    )
    async def test_a_linked_body_without_the_marker_is_left_alone_at_no_cost(
        self, body: str, issue_number: str, named: str, tmp_path: Path
    ) -> None:
        with patch.object(RefreshPrBodyStep, "_collect_diff", new_callable=AsyncMock) as mock_collect:
            result, update, invoke_mock = await self._run(tmp_path, body, issue_number=issue_number)
            mock_collect.assert_not_awaited()

        assert result.success
        invoke_mock.assert_not_called()
        update.assert_not_awaited()
        assert "skipped" in result.summary
        assert named in result.summary

    @pytest.mark.parametrize(
        ("body", "kept_text", "named"),
        [
            pytest.param(
                "## Summary\n- by hand\n\n## Test Plan\n- by hand",
                "## Summary\n- by hand\n\n## Test Plan\n- by hand\n\n",
                "kept Summary, Test plan",
                id="hand-written",
            ),
            pytest.param(
                "## Motivation\nby hand", "## Motivation\nby hand\n\n", "no section SOVA generates", id="other-sections"
            ),
            pytest.param("", "", "no section SOVA generates", id="empty"),
            pytest.param(
                "## Summary\n```text\nby hand", "## Summary\n```text\nby hand\n```\n\n", "kept Summary", id="open-fence"
            ),
        ],
    )
    async def test_a_body_that_does_not_link_the_issue_gets_only_the_closing_section(
        self, body: str, kept_text: str, named: str, tmp_path: Path
    ) -> None:
        """Without it the merged body names no issue, so the issue would stay open; a second round adds nothing."""
        with patch.object(RefreshPrBodyStep, "_collect_diff", new_callable=AsyncMock) as mock_collect:
            result, update, invoke_mock = await self._run(tmp_path, body)
            new_body = update.call_args.kwargs["body"]
            _, second_update, _ = await self._run(tmp_path, new_body)
            mock_collect.assert_not_awaited()

        invoke_mock.assert_not_called()
        assert new_body == f"{kept_text}## Issue\n\nCloses #42\n"
        assert result.summary.startswith("Refreshed PR #99 body (wrote only Issue; ")
        assert named in result.summary
        second_update.assert_not_awaited()

    @pytest.mark.parametrize(
        ("link", "written"),
        [
            pytest.param("[PROJ-42](https://jira.example.com/browse/PROJ-42)", False, id="linked"),
            pytest.param("[`PROJ-42`](https://jira.example.com/browse/PROJ-42)", False, id="linked-from-code-text"),
            pytest.param("https://jira.example.com/browse/PROJ-42", False, id="bare-url"),
            pytest.param("[PROJ-421](https://jira.example.com/browse/PROJ-421)", True, id="another-ticket"),
            pytest.param("`https://jira.example.com/browse/PROJ-42`", True, id="in-a-code-span"),
            pytest.param("\n```text\nhttps://jira.example.com/browse/PROJ-42\n```", True, id="in-a-fenced-block"),
        ],
    )
    async def test_a_jira_body_gets_the_ticket_link_only_when_it_has_none(
        self, link: str, written: bool, tmp_path: Path
    ) -> None:
        config = ProjectConfig(
            task_source={"type": "jira", "jira_project_key": "PROJ", "jira_base_url": "https://jira.example.com"}
        )
        body = f"## Summary\n- by hand, see {link}\n"
        _, update, invoke_mock = await self._run(tmp_path, body, config=config)

        invoke_mock.assert_not_called()
        assert update.await_count == written
        if written:
            section = "## Issue\n\nJIRA: https://jira.example.com/browse/PROJ-42\n"
            assert update.call_args.kwargs["body"] == f"{body}\n{section}"

    async def test_evidence_is_written_beside_kept_sections_once(self, tmp_path: Path) -> None:
        evidence = {"test_failure_evidence": "- broke it, saw it fail"}
        result, update, _ = await self._run(tmp_path, self._BODY, **evidence)
        new_body = update.call_args.kwargs["body"]
        _, second_update, _ = await self._run(tmp_path, new_body.replace("\n", "\r\n"), **evidence)

        assert new_body.startswith(self._BODY)
        assert "- broke it, saw it fail" in new_body
        assert "wrote only Test Failure Evidence" in result.summary
        second_update.assert_not_awaited()

    async def test_an_edited_section_is_kept_beside_refreshed_ones(self, tmp_path: Path) -> None:
        """The edited section stays byte for byte, a closing line in it included, and stays kept on the next round."""
        edited = "## Review guidance\n- a person's advice\n\nCloses #42\n\n"
        body = record_section_hashes(self._BODY).replace("## Review guidance\n- old guidance\n\n", edited)
        result, update, _ = await self._run(tmp_path, body)

        new_body = update.call_args.kwargs["body"]
        assert edited in new_body
        assert "old summary" not in new_body
        assert "old plan" not in new_body
        assert "Review guidance" in result.summary
        assert "Summary" not in result.summary
        assert classify_sections(new_body) == (("Summary", "Test plan"), ("Review guidance",))

    @pytest.mark.parametrize("heading", ["Notes", "Related"])
    async def test_a_closing_line_in_a_persons_section_is_left_as_written(self, heading: str, tmp_path: Path) -> None:
        by_hand = f"## {heading}\n\nCloses #42\n\n"
        body = record_section_hashes(self._BODY.replace("## Issue", f"{by_hand}## Issue"))
        _, update, _ = await self._run(tmp_path, body)

        new_body = update.call_args.kwargs["body"]
        assert by_hand in new_body
        assert "old summary" not in new_body

    async def test_a_closing_line_under_an_issue_heading_in_another_case_is_removed(self, tmp_path: Path) -> None:
        body = record_section_hashes(self._BODY.replace("## Issue", "## issue"))
        _, update, _ = await self._run(tmp_path, body)

        assert update.call_args.kwargs["body"].count("Closes #42") == 1

    @pytest.mark.parametrize("section", ["## Issue\n\n", "## Test Failure Evidence\n\n"])
    async def test_a_marker_moved_into_a_code_composed_section_keeps_every_hash(
        self, section: str, tmp_path: Path
    ) -> None:
        marked = record_section_hashes(f"{self._BODY}\n## Test Failure Evidence\n\n- old evidence\n")
        marker, _, rest = marked.partition("\n\n")
        body = rest.replace(section, f"{section}{marker}\n\n").replace("- old guidance", "- by hand")
        _, update, _ = await self._run(tmp_path, body, test_failure_evidence="- new evidence")

        new_body = update.call_args.kwargs["body"]
        restored = new_body.replace("- by hand", "- old guidance")
        assert "Review guidance" in classify_sections(restored).refreshable

    async def test_a_test_plan_heading_in_another_case_is_replaced_not_duplicated(self, tmp_path: Path) -> None:
        body = record_section_hashes(self._BODY.replace("## Test plan", "## Test Plan"))
        _, update, _ = await self._run(tmp_path, body)

        new_body = update.call_args.kwargs["body"]
        assert re.findall(r"(?im)^## test plan$", new_body) == ["## Test Plan"]
        assert "old plan" not in new_body

    async def test_an_edit_made_during_the_model_call_is_kept(self, tmp_path: Path) -> None:
        body = record_section_hashes(self._BODY)
        result, update, _ = await self._run(
            tmp_path, body, body_after_call=body.replace("- old summary", "- edited meanwhile")
        )

        new_body = update.call_args.kwargs["body"]
        assert "- edited meanwhile" in new_body
        assert "old plan" not in new_body
        assert "kept Summary" in result.summary

    @pytest.mark.parametrize(
        ("body_after_call", "reason"),
        [
            pytest.param(RuntimeError("gh pr view failed"), "could not re-read PR body", id="read-failed"),
            pytest.param(_BODY, "kept Summary, Review guidance, Test plan", id="marker-gone"),
            pytest.param(_BODY.replace("#42", "#12"), "names #12", id="issue-section-changed"),
        ],
    )
    async def test_nothing_is_written_when_the_second_read_forbids_it(
        self, body_after_call: str | Exception, reason: str, tmp_path: Path
    ) -> None:
        result, update, invoke_mock = await self._run(
            tmp_path, record_section_hashes(self._BODY), body_after_call=body_after_call
        )

        invoke_mock.assert_called_once()
        update.assert_not_awaited()
        assert result.success
        assert "skipped" in result.summary
        assert reason in result.summary

    async def test_a_section_the_model_omits_keeps_its_text_and_stays_refreshable(self, tmp_path: Path) -> None:
        result, update, _ = await self._run(
            tmp_path, record_section_hashes(self._BODY), llm_text="## Summary\n- new\n\n## Review guidance\n"
        )

        new_body = update.call_args.kwargs["body"]
        assert "- old guidance" in new_body
        assert "- old plan" in new_body
        assert "no new text for Review guidance, Test plan" in result.summary
        assert classify_sections(new_body).kept == ()

    async def test_no_write_when_the_model_only_wrote_kept_sections(self, tmp_path: Path) -> None:
        body = record_section_hashes(self._BODY).replace("- old summary", "- edited")
        result, update, _ = await self._run(tmp_path, body, llm_text="## Summary\n- new")

        update.assert_not_awaited()
        assert "kept Summary" in result.summary

    async def test_the_closing_section_is_written_when_the_model_only_wrote_kept_sections(self, tmp_path: Path) -> None:
        """The section still SOVA's keeps its text and its hash, so the next round can refresh it."""
        body = record_section_hashes("## Summary\n- old\n\n## Test plan\n- old plan\n").replace("- old\n", "- edited\n")
        result, update, _ = await self._run(tmp_path, body, llm_text="## Summary\n- new")

        new_body = update.call_args.kwargs["body"]
        assert new_body == f"{body}\n## Issue\n\nCloses #42\n"
        assert classify_sections(new_body) == (("Test plan",), ("Summary",))
        assert "wrote only Issue" in result.summary
        assert "no new text for Test plan" in result.summary

    async def test_the_issue_section_is_added_once_outside_a_fence_a_kept_section_leaves_open(
        self, tmp_path: Path
    ) -> None:
        body = record_section_hashes("## Summary\n- old\n\n## Test plan\n- old plan\n")
        body = body.replace("- old plan\n", "```text\nby hand\n")
        _, update, _ = await self._run(tmp_path, body)
        first = update.call_args.kwargs["body"]
        _, second_update, _ = await self._run(tmp_path, first)

        assert first.endswith("## Test plan\n```text\nby hand\n```\n\n## Issue\n\nCloses #42\n")
        assert parse_issue_links(first).closes == ("42",)
        assert second_update.call_args.kwargs["body"] == first

    async def test_a_generated_section_the_body_lacks_is_not_added(self, tmp_path: Path) -> None:
        body = record_section_hashes("## Summary\n- old\n\n## Issue\n\nCloses #42\n")
        _, update, _ = await self._run(tmp_path, body)

        assert re.findall(r"(?m)^## .*$", update.call_args.kwargs["body"]) == ["## Summary", "## Issue"]

    async def test_a_created_body_keeps_its_closing_line_and_evidence_through_a_refresh(self, tmp_path: Path) -> None:
        """Whatever create_pr puts below the last generated section is a section of its own, out of its hash."""
        ctx = _make_ctx(tmp_path, pr_number=None, test_failure_evidence="- broke it, saw it fail")
        text = "## Summary\n- old\n\n## Review guidance\n- old\n\n## Test plan\n- old plan\n\nCloses #42"
        with (
            patch("sova.core.steps.create_pr.run", new=AsyncMock(side_effect=_git_results("log", "stat", "+x"))),
            patch("sova.core.steps.create_pr.invoke", new=AsyncMock(return_value=LLMResult(text=text, model="sonnet"))),
        ):
            body, _ = await CreatePRStep()._generate_pr_body(ctx, "Fix the bug", "fix(core): it", request_title=False)
        result, update, _ = await self._run(tmp_path, body)

        new_body = update.call_args.kwargs["body"]
        assert result.summary == "Refreshed PR #99 body"
        assert "old" not in new_body
        assert "- broke it, saw it fail" in new_body
        assert new_body.endswith("## Issue\n\nCloses #42\n")

    @pytest.mark.parametrize("edited", [False, True])
    async def test_a_fallback_summary_is_replaced_unless_edited(self, edited: bool, tmp_path: Path) -> None:
        """One failed model call at PR creation must not leave its stub in place for the life of the PR."""
        with (
            patch("sova.core.steps.create_pr.run", new=AsyncMock(side_effect=_git_results("log", "stat", "+x"))),
            patch("sova.core.steps.create_pr.invoke", new=AsyncMock(side_effect=RuntimeError("provider down"))),
        ):
            body, _ = await CreatePRStep()._generate_pr_body(
                _make_ctx(tmp_path, pr_number=None), "Fix the bug", "fix(core): it", request_title=False
            )
        stub = "Automated changes for: Fix the bug"
        assert stub in body
        if edited:
            body = body.replace(stub, f"{stub}, by hand")
        _, update, _ = await self._run(tmp_path, body)

        if edited:
            update.assert_not_awaited()
        else:
            new_body = update.call_args.kwargs["body"]
            assert stub not in new_body
            assert "## Summary\n\n- new\n" in new_body

    async def test_a_heading_the_model_invents_cannot_overwrite_a_section(self, tmp_path: Path) -> None:
        body = record_section_hashes(self._BODY) + "\n## Notes\n\n- by hand\n"
        _, update, _ = await self._run(tmp_path, body, llm_text="## Summary\n- new\n\n## Notes\n- invented")

        new_body = update.call_args.kwargs["body"]
        assert "- by hand" in new_body
        assert "- invented" not in new_body

    async def test_an_open_fence_in_the_new_text_does_not_claim_the_next_section(self, tmp_path: Path) -> None:
        """Without a closing fence the recorded hash would cover the section below, and the next round delete it."""
        body = record_section_hashes("## Summary\n- old\n\n## Notes\n\n- by hand\n")
        _, update, _ = await self._run(tmp_path, body, issue_number="", llm_text="## Summary\n```text\nnew")
        _, second_update, _ = await self._run(tmp_path, update.call_args.kwargs["body"], issue_number="")

        assert "## Notes\n\n- by hand" in second_update.call_args.kwargs["body"]

    async def test_a_fence_in_a_marker_the_model_wrote_does_not_claim_the_next_section(self, tmp_path: Path) -> None:
        """A fence closed before the marker around it is stripped opens a block over the guidance kept below it."""
        body = record_section_hashes(self._BODY).replace("- old guidance", "- by hand")
        llm_text = "## Summary\n- new\n<!-- sova-pr-sections:\n```\n-->"
        _, update, _ = await self._run(tmp_path, body, llm_text=llm_text)
        first = update.call_args.kwargs["body"]
        _, second_update, _ = await self._run(tmp_path, first)

        assert classify_sections(first) == (("Summary", "Test plan"), ("Review guidance",))
        assert "## Review guidance\n- by hand\n" in second_update.call_args.kwargs["body"]


class TestRefreshPrBodyStepNonFatalFailures:
    @patch("sova.core.steps.refresh_pr_body.update_pr_body", new_callable=AsyncMock)
    @patch("sova.core.steps.refresh_pr_body.get_pr_body", new_callable=AsyncMock)
    @patch("sova.core.steps.refresh_pr_body.invoke")
    @patch("sova.core.steps.refresh_pr_body.run")
    async def test_execute_llm_failure_skips_the_refresh(
        self, mock_run, mock_invoke, mock_get_body, mock_update_body, tmp_path: Path
    ) -> None:
        mock_run.side_effect = _git_results("abc fix\n", " a.py | 1 +\n", "+x\n")
        mock_invoke.side_effect = RuntimeError("provider down")
        mock_get_body.return_value = record_section_hashes("## Summary\nold\n")

        result = await RefreshPrBodyStep().execute(_make_ctx(tmp_path))

        assert result.success
        assert "non-fatal" in result.summary
        assert "provider down" in result.summary
        mock_update_body.assert_not_awaited()

    @patch("sova.core.steps.refresh_pr_body.update_pr_body", new_callable=AsyncMock)
    @patch("sova.core.steps.refresh_pr_body.get_pr_body", new_callable=AsyncMock)
    @patch("sova.core.steps.refresh_pr_body.invoke")
    @patch("sova.core.steps.refresh_pr_body.run")
    async def test_execute_update_failure_skips_the_refresh(
        self, mock_run, mock_invoke, mock_get_body, mock_update_body, tmp_path: Path
    ) -> None:
        mock_run.side_effect = _git_results("abc fix\n", " a.py | 1 +\n", "+x\n")
        mock_invoke.return_value = LLMResult(text="## Summary\n- new", model="sonnet", cost_usd=Decimal("0.01"))
        mock_get_body.return_value = record_section_hashes("## Summary\nold\n")
        mock_update_body.side_effect = RuntimeError("gh auth")

        result = await RefreshPrBodyStep().execute(_make_ctx(tmp_path))

        assert result.success
        assert result.summary == "PR body refresh skipped (non-fatal): could not update PR body"
        mock_update_body.assert_awaited_once()
