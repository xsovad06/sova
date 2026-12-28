"""Tests for the check_new_code step: new-code coverage and local SonarCloud rules before the first push."""

from __future__ import annotations

import asyncio
import os
import time
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from sova.config.models import ExternalReviewsConfig, ProjectConfig, SonarCloudConfig
from sova.core.context import ExecutionContext
from sova.core.new_code_coverage import report_stamp
from sova.core.steps.check_new_code import CheckNewCodeRulesStep, CheckNewCodeStep
from sova.llm.errors import SandboxUnavailableError
from tests.cobertura_helpers import cobertura_report, git, make_feature_repo

_DISPATCH = "sova.core.steps.check_new_code.dispatch_prompt"
_NESTED_WITH = "\n\ndef c():\n    with open('a'):\n        with open('b'):\n            return 3\n"


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    return make_feature_repo(tmp_path)


def _step_ctx(repo: Path, **sonar: Any) -> ExecutionContext:
    ext = ExternalReviewsConfig(
        enabled=True, tools=["sonarcloud"], sonarcloud=SonarCloudConfig(project_key="org_repo", **sonar)
    )
    ctx = ExecutionContext(
        project_dir=repo,
        config=ProjectConfig(github_repo="owner/repo", base_branch="main", external_reviews=ext),
        adapter=AsyncMock(),
        issue_number="42",
        role="developer",
        branch_name="feat",
        worktree_dir=repo,
    )
    # The stamp develop records right after its own check run wrote the report on disk (none yet: unknown).
    ctx.coverage_report_stamp = report_stamp(repo)
    return ctx


def _write_below_threshold(repo: Path, extra: str = "") -> None:
    """Lines 5-6 added, line 6 never ran: 50% of the measured added lines covered."""
    source = "def a():\n    return 1\n\n\ndef b():\n    return 2\n" + extra
    (repo / "sova" / "mod.py").write_text(source, encoding="utf-8")
    (repo / "coverage.xml").write_text(cobertura_report(repo, {"mod.py": {1: 1, 2: 1, 5: 1, 6: 0}}), "utf-8")


def _agent_edit(repo: Path, edit: Any = None) -> Any:
    """A dispatch stand-in that adds a test (making the report older than the code) and runs *edit*."""

    async def dispatch(*_args: Any, **_kwargs: Any) -> Any:
        (repo / "tests").mkdir(exist_ok=True)
        (repo / "tests" / "test_mod.py").write_text("def test_b():\n    pass\n", encoding="utf-8")
        later = time.time() + 600
        os.utime(repo / "sova" / "mod.py", (later, later))
        if edit:
            edit()
        return AsyncMock(cost_usd=Decimal("0"))

    return dispatch


class TestCheckNewCodeStep:
    async def test_reports_the_share_and_has_the_agent_cover_the_gap_once(self, repo: Path) -> None:
        _write_below_threshold(repo)

        with patch(_DISPATCH, side_effect=_agent_edit(repo)) as dispatch, patch.object(ExecutionContext, "add_usage"):
            result = await CheckNewCodeStep().execute(_step_ctx(repo))

        assert result.success
        assert "50.0% < 80.0%" in result.summary
        assert "not re-measured" in result.summary
        dispatch.assert_awaited_once()
        assert "sova/mod.py: not run: 6" in dispatch.await_args.args[1]

    async def test_coverage_gets_one_pass_while_rule_findings_get_every_pass(self, repo: Path) -> None:
        _write_below_threshold(repo, extra=_NESTED_WITH)

        with patch(_DISPATCH, side_effect=_agent_edit(repo)) as dispatch, patch.object(ExecutionContext, "add_usage"):
            result = await CheckNewCodeStep().execute(_step_ctx(repo, local_precheck_attempts=3))

        prompts = [call.args[1] for call in dispatch.await_args_list]
        # The nested with is never fixed by the stand-in, so the rules ask on every pass; coverage only on the first.
        assert len(prompts) == 3
        assert "## New-code coverage" in prompts[0]
        assert all("## New-code coverage" not in p for p in prompts[1:])
        assert all("python:S9154" in p for p in prompts)
        assert "1 local rule finding(s), 1 left" in result.summary

    async def test_a_fixed_rule_finding_ends_the_loop(self, repo: Path) -> None:
        source = "def a():\n    return 1\n" + _NESTED_WITH
        (repo / "sova" / "mod.py").write_text(source, encoding="utf-8")
        (repo / "coverage.xml").write_text(cobertura_report(repo, {"mod.py": {4: 1, 5: 1, 6: 1, 7: 1}}), "utf-8")

        def combine() -> None:
            fixed = "def a():\n    return 1\n\n\ndef c():\n    with open('a'), open('b'):\n        return 3\n"
            (repo / "sova" / "mod.py").write_text(fixed, encoding="utf-8")

        with (
            patch(_DISPATCH, side_effect=_agent_edit(repo, combine)) as dispatch,
            patch.object(ExecutionContext, "add_usage"),
        ):
            result = await CheckNewCodeStep().execute(_step_ctx(repo, local_precheck_attempts=3))

        dispatch.assert_awaited_once()
        assert "## New-code coverage" not in dispatch.await_args.args[1]
        assert "1 local rule finding(s), 0 left" in result.summary
        # Coverage met before the fix: nothing about it was left unmeasured.
        assert "not re-measured" not in result.summary

    async def test_a_finding_the_coverage_pass_adds_is_asked_for_and_reported_as_left(self, repo: Path) -> None:
        _write_below_threshold(repo)

        def composite_assert() -> None:
            (repo / "tests" / "test_mod.py").write_text("def test_b():\n    assert 1 and 2\n", encoding="utf-8")

        with (
            patch(_DISPATCH, side_effect=_agent_edit(repo, composite_assert)) as dispatch,
            patch.object(ExecutionContext, "add_usage"),
        ):
            result = await CheckNewCodeStep().execute(_step_ctx(repo))

        prompts = [call.args[1] for call in dispatch.await_args_list]
        assert len(prompts) == 2
        assert "python:S9073" in prompts[1]
        assert "0 local rule finding(s), 1 left; 2 fix pass(es)" in result.summary

    async def test_a_fix_pass_that_raises_anything_never_blocks_the_push(self, repo: Path) -> None:
        _write_below_threshold(repo)

        with patch(_DISPATCH, side_effect=TimeoutError("agent timed out")), patch.object(ExecutionContext, "add_usage"):
            result = await CheckNewCodeStep().execute(_step_ctx(repo, local_precheck_attempts=2))

        assert result.success

    async def test_a_finding_one_pass_adds_and_a_later_pass_fixes_is_still_reported(self, repo: Path) -> None:
        _write_below_threshold(repo)

        def composite_assert() -> None:
            (repo / "tests" / "test_mod.py").write_text("def test_b():\n    assert 1 and 2\n", encoding="utf-8")

        def clean() -> None:
            (repo / "tests" / "test_mod.py").write_text("def test_b():\n    assert 1\n", encoding="utf-8")

        passes = iter([_agent_edit(repo, composite_assert), _agent_edit(repo, clean)])

        async def dispatch(*args: Any, **kwargs: Any) -> Any:
            return await next(passes)(*args, **kwargs)

        with patch(_DISPATCH, side_effect=dispatch), patch.object(ExecutionContext, "add_usage"):
            result = await CheckNewCodeStep().execute(_step_ctx(repo, local_precheck_attempts=3))

        assert "0 local rule finding(s), 0 left (1 at the most between passes); 2 fix pass(es)" in result.summary

    async def test_a_failed_recheck_ends_the_loop(self, repo: Path) -> None:
        _write_below_threshold(repo)

        with (
            patch(_DISPATCH, side_effect=_agent_edit(repo)) as dispatch,
            patch.object(ExecutionContext, "add_usage"),
            patch("sova.core.steps.check_new_code.recheck_rules", new_callable=AsyncMock, return_value=None),
        ):
            result = await CheckNewCodeStep().execute(_step_ctx(repo, local_precheck_attempts=3))

        assert result.success
        dispatch.assert_awaited_once()

    async def test_a_met_threshold_calls_no_agent(self, repo: Path) -> None:
        (repo / "sova" / "mod.py").write_text("def a():\n    return 1\nX = 1\n", encoding="utf-8")
        (repo / "coverage.xml").write_text(cobertura_report(repo, {"mod.py": {1: 1, 2: 1, 3: 1}}), encoding="utf-8")

        with patch(_DISPATCH) as dispatch:
            result = await CheckNewCodeStep().execute(_step_ctx(repo))

        assert "100.0% >= 80.0%" in result.summary
        dispatch.assert_not_called()

    async def test_zero_attempts_reports_without_fixing(self, repo: Path) -> None:
        _write_below_threshold(repo)

        with patch(_DISPATCH) as dispatch:
            result = await CheckNewCodeStep().execute(_step_ctx(repo, local_precheck_attempts=0))

        assert result.success
        assert "50.0% < 80.0%" in result.summary
        dispatch.assert_not_called()

    async def test_a_failed_agent_pass_never_blocks_the_push(self, repo: Path) -> None:
        _write_below_threshold(repo)

        with patch(_DISPATCH, side_effect=RuntimeError("agent timed out")) as dispatch:
            result = await CheckNewCodeStep().execute(_step_ctx(repo))

        assert result.success
        dispatch.assert_awaited_once()

    async def test_no_agent_pass_once_the_budget_is_spent(self, repo: Path) -> None:
        _write_below_threshold(repo)
        ctx = _step_ctx(repo)
        ctx.cost_usd = ctx.config.agent.max_budget

        with patch(_DISPATCH) as dispatch:
            result = await CheckNewCodeStep().execute(ctx)

        assert result.success
        dispatch.assert_not_called()

    async def test_without_a_merge_base_the_check_is_skipped(self, tmp_path: Path) -> None:
        with patch(_DISPATCH) as dispatch:
            result = await CheckNewCodeStep().execute(_step_ctx(tmp_path))

        assert result.success
        assert "merge base" in result.summary
        dispatch.assert_not_called()

    @pytest.mark.parametrize(
        ("tools", "precheck", "enabled", "prose", "skips"),
        [
            (["sonarcloud"], True, True, False, False),
            (["sonarcloud"], False, True, False, True),
            (["coderabbit"], True, True, False, True),
            # The usual way SonarCloud is switched off: external reviews disabled, the tool still listed.
            (["sonarcloud"], True, False, False, True),
            # The prose rules run in every project, SonarCloud or not.
            (["coderabbit"], True, False, True, False),
        ],
    )
    async def test_runs_where_sonarcloud_is_set_up_or_the_prose_budget_is_on(
        self, tmp_path: Path, tools: list[str], precheck: bool, enabled: bool, prose: bool, skips: bool
    ) -> None:
        ctx = _step_ctx(tmp_path, local_precheck=precheck)
        ctx.config.external_reviews.tools = tools
        ctx.config.external_reviews.enabled = enabled
        ctx.config.validation.prose_budget = prose

        assert await CheckNewCodeStep().can_skip(ctx) is skips
        assert await CheckNewCodeRulesStep().can_skip(ctx) is skips


_COMPLEX_BODY = (
    "def f(a, b, c):\n    for x in a:\n        if x:\n            for y in b:\n                if y and c:\n"
    "                    while c:\n                        if c:\n                            return 1\n    return 0\n"
)


class TestRenamedFiles:
    async def test_a_function_over_the_limit_before_a_move_is_not_a_new_finding(self, repo: Path) -> None:
        (repo / "sova" / "legacy.py").write_text(_COMPLEX_BODY, encoding="utf-8")
        git(repo, "add", "-A")
        git(repo, "commit", "-q", "-m", "legacy")
        git(repo, "branch", "-f", "main")
        git(repo, "mv", "sova/legacy.py", "sova/moved.py")
        (repo / "sova" / "moved.py").write_text(_COMPLEX_BODY.replace("return 0", "return 2"), encoding="utf-8")

        with patch(_DISPATCH) as dispatch:
            result = await CheckNewCodeRulesStep().execute(_step_ctx(repo))

        assert result.success
        assert result.summary == "no rule findings"
        dispatch.assert_not_called()


class TestCheckNewCodeRulesStep:
    async def test_rechecks_the_rules_without_measuring_coverage(self, repo: Path) -> None:
        # The coverage gap is there, but this step runs after another agent pass: the report predates its edits.
        _write_below_threshold(repo, extra=_NESTED_WITH)

        with patch(_DISPATCH, side_effect=_agent_edit(repo)) as dispatch, patch.object(ExecutionContext, "add_usage"):
            result = await CheckNewCodeRulesStep().execute(_step_ctx(repo, local_precheck_attempts=1))

        dispatch.assert_awaited_once()
        assert "## New-code coverage" not in dispatch.await_args.args[1]
        assert "python:S9154" in dispatch.await_args.args[1]
        assert result.summary == "1 local rule finding(s), 1 left; 1 fix pass(es)"

    def test_is_the_last_pass_before_commit_in_the_developer_pipeline(self) -> None:
        from sova.config.models import PipelineDefinitions
        from sova.core.steps import get_developer_step_names, validate_pipeline

        for names in (get_developer_step_names(), PipelineDefinitions().developer):
            start = names.index("develop")
            assert names[start : start + 4] == ["develop", "check_new_code", "check_new_code_rules", "commit"]
        assert validate_pipeline(["commit", "check_new_code_rules"]) == [
            "step 'check_new_code_rules' should come before 'commit'"
        ]


def _half_edit(repo: Path) -> tuple[Path, str, Any]:
    """A source with a rule finding, its text, and an agent edit that breaks it."""
    _write_below_threshold(repo, extra=_NESTED_WITH)
    source = repo / "sova" / "mod.py"
    return source, source.read_text(encoding="utf-8"), lambda: source.write_text("half an edit\n", "utf-8")


class TestFailedRulesPass:
    @pytest.mark.parametrize("restorable", [True, False])
    async def test_its_partial_edits_never_reach_commit_unnoticed(self, repo: Path, restorable: bool) -> None:
        _write_below_threshold(repo, extra=_NESTED_WITH)
        source = repo / "sova" / "mod.py"
        before = source.read_text(encoding="utf-8")

        def break_off() -> None:
            source.write_text("half an edit\n", encoding="utf-8")
            (repo / "sova" / "stray.py").write_text("X = 1\n", encoding="utf-8")
            if not restorable:
                (repo / ".git" / "HEAD").rename(repo / ".git" / "HEAD.moved")
            raise TimeoutError("inner timeout")

        with patch(_DISPATCH, side_effect=_agent_edit(repo, break_off)), patch.object(ExecutionContext, "add_usage"):
            result = await CheckNewCodeRulesStep().execute(_step_ctx(repo, local_precheck_attempts=2))

        assert result.success is restorable
        if restorable:
            assert source.read_text(encoding="utf-8") == before
            assert not (repo / "sova" / "stray.py").exists()
            assert result.summary.endswith("fix pass failed, its edits discarded")
        else:
            assert result.summary.endswith("its edits left UNVERIFIED in the worktree")
            assert result.error == result.summary

    @pytest.mark.parametrize("step", [CheckNewCodeStep, CheckNewCodeRulesStep])
    async def test_an_agent_that_may_not_start_fails_the_step(self, repo: Path, step: type) -> None:
        """A sandbox that cannot start is the operator's to fix, never a shortfall left behind a passing step."""
        _write_below_threshold(repo, extra=_NESTED_WITH)
        failure = SandboxUnavailableError("sova_configuration_error: the sandbox could not start")
        check, ctx = step(), _step_ctx(repo)

        with patch(_DISPATCH, side_effect=failure), pytest.raises(SandboxUnavailableError):
            await check.execute(ctx)

    async def test_a_failed_recheck_discards_the_passs_edits(self, repo: Path) -> None:
        source, before, edit = _half_edit(repo)
        added = AsyncMock(side_effect=[{"sova/mod.py": set(range(1, 14))}, None])

        with (
            patch(_DISPATCH, side_effect=_agent_edit(repo, edit)),
            patch.object(ExecutionContext, "add_usage"),
            patch("sova.core.steps.check_new_code.added_lines", added),
        ):
            result = await CheckNewCodeRulesStep().execute(_step_ctx(repo, local_precheck_attempts=2))

        assert result.success
        assert source.read_text(encoding="utf-8") == before
        assert result.summary.endswith("recheck failed, its edits discarded")

    async def test_what_was_rendered_from_discarded_edits_is_discarded_too(self, repo: Path) -> None:
        source, before, edit = _half_edit(repo)
        rendered = repo / ".claude" / "commands"
        rendered.mkdir(parents=True)
        (rendered / "tracked.md").write_text("old\n", encoding="utf-8")
        git(repo, "add", "-f", ".claude")
        git(repo, "commit", "-q", "-m", "rendered")
        ctx = _step_ctx(repo, local_precheck_attempts=2)

        def edit_and_render() -> None:
            edit()
            for name in ("tracked.md", "new.md"):
                (rendered / name).write_text("half an edit\n", encoding="utf-8")
            ctx.rendered_paths.update({".claude/commands/tracked.md", ".claude/commands/new.md"})

        added = AsyncMock(side_effect=[{"sova/mod.py": set(range(1, 14))}, None])
        with (
            patch(_DISPATCH, side_effect=_agent_edit(repo, edit_and_render)),
            patch.object(ExecutionContext, "add_usage"),
            patch("sova.core.steps.check_new_code.added_lines", added),
        ):
            await CheckNewCodeRulesStep().execute(ctx)

        assert source.read_text(encoding="utf-8") == before
        assert [(p.name, p.read_text(encoding="utf-8")) for p in rendered.iterdir()] == [("tracked.md", "old\n")]

    async def test_an_untracked_agent_file_the_render_rewrote_is_put_back(self, repo: Path) -> None:
        _, _, edit = _half_edit(repo)
        existing = repo / ".claude" / "commands" / "existing.md"
        existing.parent.mkdir(parents=True)
        existing.write_text("old\n", encoding="utf-8")
        ctx = _step_ctx(repo, local_precheck_attempts=2)

        def edit_and_render() -> None:
            edit()
            existing.write_text("rendered\n", encoding="utf-8")
            ctx.rendered_paths.add(".claude/commands/existing.md")

        added = AsyncMock(side_effect=[{"sova/mod.py": set(range(1, 14))}, None])
        with (
            patch(_DISPATCH, side_effect=_agent_edit(repo, edit_and_render)),
            patch.object(ExecutionContext, "add_usage"),
            patch("sova.core.steps.check_new_code.added_lines", added),
        ):
            await CheckNewCodeRulesStep().execute(ctx)

        assert existing.read_text(encoding="utf-8") == "old\n"

    @pytest.mark.parametrize("restorable", [True, False])
    async def test_a_cancelled_pass_is_discarded_before_the_engine_can_commit_it(
        self, repo: Path, restorable: bool
    ) -> None:
        source, before, edit = _half_edit(repo)

        def cancel() -> None:
            edit()
            if not restorable:
                (repo / ".git" / "HEAD").rename(repo / ".git" / "HEAD.moved")
            raise asyncio.CancelledError

        ctx = _step_ctx(repo)
        with patch(_DISPATCH, side_effect=_agent_edit(repo, cancel)), pytest.raises(asyncio.CancelledError):
            await CheckNewCodeRulesStep().execute(ctx)

        assert (source.read_text(encoding="utf-8") == before) is restorable
        assert bool(ctx.partial_work_blocked) is not restorable

    async def test_a_second_cancel_during_the_restore_leaves_partial_work_blocked(self, repo: Path) -> None:
        _, _, edit = _half_edit(repo)
        restoring, release = asyncio.Event(), asyncio.Event()

        def cancel() -> None:
            edit()
            raise asyncio.CancelledError

        async def slow_restore(ctx: ExecutionContext, before: str, kept: frozenset[str]) -> bool:
            restoring.set()
            await release.wait()
            return True

        ctx = _step_ctx(repo)
        with (
            patch(_DISPATCH, side_effect=_agent_edit(repo, cancel)),
            patch("sova.core.steps.check_new_code._restore_tree", slow_restore),
        ):
            task = asyncio.create_task(CheckNewCodeRulesStep().execute(ctx))
            await restoring.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            release.set()

        assert ctx.partial_work_blocked

    async def test_a_cancel_during_a_failed_passs_rollback_leaves_partial_work_blocked(self, repo: Path) -> None:
        _, _, edit = _half_edit(repo)
        restoring = asyncio.Event()

        async def slow_restore(ctx: ExecutionContext, before: str, kept: frozenset[str]) -> bool:
            restoring.set()
            await asyncio.Event().wait()
            return True

        def fail() -> None:
            edit()
            raise TimeoutError

        ctx = _step_ctx(repo)
        with (
            patch(_DISPATCH, side_effect=_agent_edit(repo, fail)),
            patch("sova.core.steps.check_new_code._restore_tree", slow_restore),
        ):
            task = asyncio.create_task(CheckNewCodeRulesStep().execute(ctx))
            await restoring.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        assert ctx.partial_work_blocked

    async def test_no_pass_runs_without_a_snapshot_to_discard_it_to(self, repo: Path) -> None:
        _write_below_threshold(repo, extra=_NESTED_WITH)

        with (
            patch(_DISPATCH) as dispatch,
            patch("sova.core.steps.check_new_code._checked_content", AsyncMock(return_value="")),
        ):
            result = await CheckNewCodeRulesStep().execute(_step_ctx(repo))

        assert result.success
        assert result.summary.endswith("no fix pass, the worktree could not be snapshotted")
        dispatch.assert_not_called()


class TestCoverageProvenance:
    async def test_a_report_replaced_after_develops_check_run_is_not_measured(self, repo: Path) -> None:
        from sova.core.new_code_coverage import report_stamp

        _write_below_threshold(repo)
        ctx = _step_ctx(repo, local_precheck_attempts=1)
        ctx.coverage_report_stamp = report_stamp(repo)
        # A targeted pytest run after the check rewrites the report with a partial one.
        (repo / "coverage.xml").write_text(cobertura_report(repo, {"mod.py": {5: 0, 6: 0}}) + " ", "utf-8")

        with patch(_DISPATCH) as dispatch:
            result = await CheckNewCodeStep().execute(ctx)

        assert "rewritten after the pipeline's check run" in result.summary
        dispatch.assert_not_called()

    async def test_a_report_with_no_recorded_stamp_is_not_measured(self, repo: Path) -> None:
        # develop ran no check, or reused a record with no stamp: a targeted run may have left this partial report.
        _write_below_threshold(repo)
        ctx = _step_ctx(repo, local_precheck_attempts=1)
        ctx.coverage_report_stamp = ""

        with patch(_DISPATCH) as dispatch:
            result = await CheckNewCodeStep().execute(ctx)

        assert "did not come from the pipeline's own check run" in result.summary
        dispatch.assert_not_called()


class TestDiffFailure:
    @pytest.mark.parametrize(
        ("step", "text"),
        [
            (CheckNewCodeRulesStep, "could not list the added lines; local rules not checked"),
            (CheckNewCodeStep, "new-code coverage not checked; local rules not checked"),
        ],
    )
    async def test_a_diff_that_cannot_be_read_never_reads_as_clean(self, repo: Path, step: Any, text: str) -> None:
        with patch("sova.core.steps.check_new_code.added_lines", AsyncMock(return_value=None)):
            result = await step().execute(_step_ctx(repo))

        assert result.success
        assert result.summary == text if step is CheckNewCodeRulesStep else text in result.summary
        assert "no rule findings" not in result.summary


@pytest.mark.parametrize("step_name", ["check_new_code", "check_new_code_rules"])
def test_step_timeout_covers_every_fix_pass(tmp_path: Path, step_name: str) -> None:
    from sova.core.workflow import WorkflowEngine

    ctx = _step_ctx(tmp_path, local_precheck_attempts=4)
    ctx.config.validation.fix_timeout = 900
    engine = WorkflowEngine(steps=[], ctx=ctx)

    assert engine._step_timeout(step_name) == 4 * 900 + 120
    ctx.config.validation.fix_timeout = 1
    # Never shorter than the default for a step with one agent call.
    assert engine._step_timeout(step_name) == engine._step_timeout("confidence_score")


_LONG_COMMENT = "".join(f"# reason {i}\n" for i in range(7))


class TestProseFindings:
    @pytest.mark.parametrize("step", [CheckNewCodeStep, CheckNewCodeRulesStep])
    async def test_reach_the_agent_in_a_project_without_sonarcloud(self, repo: Path, step: Any) -> None:
        (repo / "sova" / "mod.py").write_text(f"def a():\n    return 1\n\n\n{_LONG_COMMENT}X = 1\n", "utf-8")
        ctx = _step_ctx(repo, local_precheck_attempts=1)
        ctx.config.external_reviews.enabled = False

        with patch(_DISPATCH, side_effect=_agent_edit(repo)) as dispatch, patch.object(ExecutionContext, "add_usage"):
            result = await step().execute(ctx)

        assert result.success
        prompt = dispatch.await_args.args[1]
        assert "## Comment and docstring length" in prompt
        assert "sova/mod.py:5 [prose-comment-block]" in prompt
        assert "## SonarCloud rules" not in prompt
        assert "## New-code coverage" not in prompt
        assert result.summary == "1 local rule finding(s), 1 left; 1 fix pass(es)"

    async def test_the_switch_removes_them(self, repo: Path) -> None:
        (repo / "sova" / "mod.py").write_text(f"def a():\n    return 1\n{_LONG_COMMENT}", "utf-8")
        ctx = _step_ctx(repo, local_precheck_attempts=1)
        ctx.config.validation.prose_budget = False

        with patch(_DISPATCH) as dispatch:
            result = await CheckNewCodeRulesStep().execute(ctx)

        assert result.summary == "no rule findings"
        dispatch.assert_not_called()
