"""Tests for workflow timeout features (per-tier step timeouts, partial work preservation)."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from sova.core.context import ExecutionContext
from sova.core.workflow import WorkflowEngine
from sova.git.head_ci import CI_POLL_INTERVAL_SECONDS
from sova.llm.complexity import ComplexityTier


class TestComplexityTierTimeouts:
    """Test that complexity tier selects a per-tier base timeout.

    _step_timeout() no longer multiplies a single base by a complexity
    factor: it dispatches directly to an explicit *_normal or *_complex
    field (see WorkflowEngine._step_timeout's docstring). The complexity
    multiplier itself is untouched and still used by the wall-clock runaway
    guard, but is no longer read here.
    """

    @pytest.fixture
    def mock_adapter(self) -> MagicMock:
        adapter = MagicMock()
        adapter.repo = "test/repo"
        return adapter

    @pytest.fixture
    def ctx(self, tmp_path: Path, mock_adapter: MagicMock) -> ExecutionContext:
        from sova.config.loader import load_config

        (tmp_path / "sova.toml").write_text("github_repo = 'test/repo'\n")
        cfg = load_config(tmp_path)
        return ExecutionContext(
            project_dir=tmp_path,
            config=cfg,
            adapter=mock_adapter,
            issue_number="123",
            role="developer",
        )

    def test_step_timeout_no_complexity(self, ctx: ExecutionContext) -> None:
        """When complexity is None, the normal-tier base is used."""
        engine = WorkflowEngine(steps=[], ctx=ctx)
        ctx.complexity = None
        assert engine._step_timeout("develop") == ctx.config.develop.step_timeout_normal

    def test_step_timeout_complex_tier(self, ctx: ExecutionContext) -> None:
        """COMPLEX issues resolve to the complex-tier base, not a multiplied normal base."""
        engine = WorkflowEngine(steps=[], ctx=ctx)
        ctx.complexity = ComplexityTier.COMPLEX
        assert engine._step_timeout("develop") == ctx.config.develop.step_timeout_complex

    def test_step_timeout_epic_tier(self, ctx: ExecutionContext) -> None:
        """EPIC issues share the same complex-tier base as COMPLEX."""
        engine = WorkflowEngine(steps=[], ctx=ctx)
        ctx.complexity = ComplexityTier.EPIC
        assert engine._step_timeout("develop") == ctx.config.develop.step_timeout_complex

    def test_step_timeout_trivial_simple_moderate_use_normal_tier(self, ctx: ExecutionContext) -> None:
        """TRIVIAL, SIMPLE, and MODERATE all resolve to the normal-tier base."""
        engine = WorkflowEngine(steps=[], ctx=ctx)
        for tier in (ComplexityTier.TRIVIAL, ComplexityTier.SIMPLE, ComplexityTier.MODERATE):
            ctx.complexity = tier
            assert engine._step_timeout("develop") == ctx.config.develop.step_timeout_normal

    def test_develop_step_timeout_not_clamped_by_agent_step_timeout(self, ctx: ExecutionContext) -> None:
        """develop.step_timeout_normal above agent.step_timeout_normal must be honoured.

        Regression guard: this was min()'d against agent.step_timeout, so a
        project that raised develop.step_timeout to 3000 still had develop
        steps killed at agent.step_timeout's 1800s default with no indication
        the configured value had been discarded.
        """
        engine = WorkflowEngine(steps=[], ctx=ctx)
        ctx.complexity = None
        ctx.config.develop.step_timeout_normal = 3000
        ctx.config.agent.step_timeout_normal = 1800
        assert engine._step_timeout("develop") == 3000

    def test_develop_step_timeout_complex_not_clamped_by_agent_step_timeout(self, ctx: ExecutionContext) -> None:
        """develop.step_timeout_complex above agent.step_timeout_complex must be honoured.

        At the shipped defaults (develop.step_timeout_complex=3600 vs
        agent.step_timeout_complex=2700), the COMPLEX tier is exactly the case
        where a min() clamp would bind: this pins the same no-clamp contract
        as test_develop_step_timeout_not_clamped_by_agent_step_timeout above,
        but for the tier where it actually matters at default config.
        """
        engine = WorkflowEngine(steps=[], ctx=ctx)
        ctx.complexity = ComplexityTier.COMPLEX
        assert ctx.config.develop.step_timeout_complex > ctx.config.agent.step_timeout_complex
        assert engine._step_timeout("develop") == ctx.config.develop.step_timeout_complex

    def test_develop_step_timeout_below_agent_is_still_its_own_value(self, ctx: ExecutionContext) -> None:
        """A develop.step_timeout_normal below agent.step_timeout_normal is not raised to it."""
        engine = WorkflowEngine(steps=[], ctx=ctx)
        ctx.complexity = None
        ctx.config.develop.step_timeout_normal = 900
        ctx.config.agent.step_timeout_normal = 1800
        assert engine._step_timeout("develop") == 900

    def test_monitor_ci_timeout_unaffected_by_complexity(self, ctx: ExecutionContext) -> None:
        """monitor_ci always uses ci.max_wait + 120, regardless of complexity tier."""
        engine = WorkflowEngine(steps=[], ctx=ctx)
        expected = ctx.config.ci.max_wait + 120

        ctx.complexity = None
        assert engine._step_timeout("monitor_ci") == expected

        ctx.complexity = ComplexityTier.COMPLEX
        assert engine._step_timeout("monitor_ci") == expected

        ctx.complexity = ComplexityTier.EPIC
        assert engine._step_timeout("monitor_ci") == expected

    def test_resolve_external_reviews_timeout_covers_its_ci_wait(self, ctx: ExecutionContext) -> None:
        """The step waits out the grace period only with ci.full_suite_label set, so only then is it extended."""
        engine = WorkflowEngine(steps=[], ctx=ctx)
        ctx.config.ci.no_checks_grace_period = 3600
        base = ctx.config.agent.step_timeout_normal
        assert engine._step_timeout("resolve_external_reviews") == base

        ctx.config.ci.full_suite_label = "full-ci"
        two_polls = 2 * CI_POLL_INTERVAL_SECONDS
        assert engine._step_timeout("resolve_external_reviews") == base + 3600 + two_polls

    def test_generic_step_timeout_complex_tier(self, ctx: ExecutionContext) -> None:
        """Generic steps (validate, commit, etc.) resolve to agent.step_timeout_complex."""
        engine = WorkflowEngine(steps=[], ctx=ctx)
        ctx.complexity = ComplexityTier.EPIC
        assert engine._step_timeout("validate") == ctx.config.agent.step_timeout_complex

    def test_generic_step_timeout_normal_tier(self, ctx: ExecutionContext) -> None:
        """Generic steps at normal tier resolve to agent.step_timeout_normal."""
        engine = WorkflowEngine(steps=[], ctx=ctx)
        ctx.complexity = ComplexityTier.SIMPLE
        assert engine._step_timeout("validate") == ctx.config.agent.step_timeout_normal

    def test_effective_step_timeout_complex_tier_capped_by_runaway_guard(self, ctx: ExecutionContext) -> None:
        """A COMPLEX step's effective timeout is still bound by the wall-clock runaway guard.

        The larger step_timeout_complex base is not a guarantee that a COMPLEX
        step always gets the full complex-tier allotment: _effective_step_timeout
        caps it to whatever remains of the (complexity-scaled) run-wide wall
        clock deadline, exactly as it does at the normal tier.
        """
        import time

        ctx.complexity = ComplexityTier.COMPLEX
        ctx.config.runaway.max_run_wall_clock_seconds = 100
        engine = WorkflowEngine(steps=[], ctx=ctx)
        engine._run_started_at = time.monotonic() - 90

        timeout_seconds, capped_by_runaway = engine._effective_step_timeout("develop")

        assert capped_by_runaway is True
        assert timeout_seconds < ctx.config.develop.step_timeout_complex


class TestPartialWorkPreservation:
    """Test that partial work is committed on timeout."""

    @pytest.fixture
    def mock_adapter(self) -> MagicMock:
        adapter = MagicMock()
        adapter.repo = "test/repo"
        return adapter

    @pytest.fixture
    def ctx(self, tmp_path: Path, mock_adapter: MagicMock) -> ExecutionContext:
        import asyncio

        from sova.config.loader import load_config
        from sova.utils.shell import run

        # Create a git repo
        asyncio.run(run("git", "init", cwd=tmp_path))
        asyncio.run(run("git", "config", "user.email", "test@example.com", cwd=tmp_path))
        asyncio.run(run("git", "config", "user.name", "Test User", cwd=tmp_path))
        # A signing key on the machine running the tests must not decide whether the fixture commits.
        asyncio.run(run("git", "config", "commit.gpgsign", "false", cwd=tmp_path))

        (tmp_path / "sova.toml").write_text("github_repo = 'test/repo'\n")
        # Commit it so it isn't mistaken for untracked partial work by the
        # `git add -A` tests below.
        asyncio.run(run("git", "add", "sova.toml", cwd=tmp_path))
        initial = asyncio.run(run("git", "commit", "-m", "initial", cwd=tmp_path))
        assert initial.success, initial.stderr
        cfg = load_config(tmp_path)
        ctx = ExecutionContext(
            project_dir=tmp_path,
            config=cfg,
            adapter=mock_adapter,
            issue_number="123",
            role="developer",
        )
        ctx.worktree_dir = tmp_path
        return ctx

    async def test_preserve_partial_work_with_changes(self, ctx: ExecutionContext, tmp_path: Path) -> None:
        """When timeout occurs with unstaged changes, they are committed."""
        from sova.utils.shell import run

        # Create and commit a file so we have something to modify
        test_file = tmp_path / "test.txt"
        test_file.write_text("initial")
        await run("git", "add", "test.txt", cwd=tmp_path)
        await run("git", "commit", "-m", "initial", cwd=tmp_path)
        commit_count_before = len((await run("git", "log", "--oneline", cwd=tmp_path)).stdout.strip().splitlines())

        # Modify the file
        test_file.write_text("modified")

        engine = WorkflowEngine(steps=[], ctx=ctx)
        result = await engine._preserve_partial_work_on_timeout("develop")

        assert result is True

        # A new commit is created. The repository has no scoped history, so the project's scope list resolves
        # empty and the subject carries no scope.
        log_result = await run("git", "log", "--oneline", cwd=tmp_path)
        lines = log_result.stdout.strip().splitlines()
        assert len(lines) == commit_count_before + 1
        assert "chore: preserve partial work from develop (timeout)" in lines[0]
        committed = await run("git", "diff", "--name-only", "HEAD~1", "HEAD", cwd=tmp_path)
        assert "test.txt" in committed.stdout

    async def test_develop_initial_call_timeout_commits_partial_work(
        self, ctx: ExecutionContext, tmp_path: Path
    ) -> None:
        """A /develop call that hits its own (shortened) timeout keeps the agent's edits, as the outer timeout does."""
        from sova.core.steps.develop import DevelopStep
        from sova.llm.errors import LLMTimeoutError
        from sova.utils.shell import run

        async def _edit_then_time_out(*_args: object, **_kwargs: object) -> None:
            (tmp_path / "feature.py").write_text("x = 1\n", encoding="utf-8")
            raise LLMTimeoutError("Agent runtime 'claude-code' timed out after 1135s")

        with (
            patch("sova.core.steps.develop._build_develop_args", new=AsyncMock(return_value=("123", ""))),
            patch("sova.core.steps.develop.dispatch_command", side_effect=_edit_then_time_out),
        ):
            result = await DevelopStep().execute(ctx)

        assert not result.success
        assert result.partial_work is True
        assert "timed out after 1135s" in (result.error or "")
        head = await run("git", "log", "-1", "--format=%s", cwd=tmp_path)
        assert "preserve partial work from develop (timeout)" in head.stdout
        committed = await run("git", "show", "--name-only", "--format=", "HEAD", cwd=tmp_path)
        assert "feature.py" in committed.stdout.split()

    async def test_two_timeouts_in_one_step_leave_one_commit(self, ctx: ExecutionContext, tmp_path: Path) -> None:
        from sova.utils.shell import run

        ctx.task_run_id = 7
        engine = WorkflowEngine(steps=[], ctx=ctx)
        (tmp_path / "scratch.py").write_text("tmp\n", encoding="utf-8")
        assert await engine._preserve_partial_work_on_timeout("develop") is True

        (tmp_path / "scratch.py").unlink()
        (tmp_path / "feature.py").write_text("x = 1\n", encoding="utf-8")
        assert await engine._preserve_partial_work_on_timeout("develop") is True

        log_result = await run("git", "log", "--format=%s", "--name-status", cwd=tmp_path)
        assert log_result.stdout.count("preserve partial work") == 1
        assert "A\tfeature.py" in log_result.stdout
        assert "scratch.py" not in log_result.stdout

    async def test_preserve_partial_work_no_changes(self, ctx: ExecutionContext, tmp_path: Path) -> None:
        """When there are no changes, nothing is committed."""
        from sova.utils.shell import run

        # Initialize repo with a commit
        test_file = tmp_path / "test.txt"
        test_file.write_text("initial")
        await run("git", "add", "test.txt", cwd=tmp_path)
        await run("git", "commit", "-m", "initial", cwd=tmp_path)
        commit_count_before = len((await run("git", "log", "--oneline", cwd=tmp_path)).stdout.strip().splitlines())

        engine = WorkflowEngine(steps=[], ctx=ctx)
        result = await engine._preserve_partial_work_on_timeout("develop")

        assert result is False

        # Verify no new commit
        log_result = await run("git", "log", "--oneline", cwd=tmp_path)
        assert len(log_result.stdout.strip().splitlines()) == commit_count_before

    async def test_preserve_partial_work_skipped_when_the_step_blocked_it(
        self, ctx: ExecutionContext, tmp_path: Path
    ) -> None:
        """A step that could not restore its branch must not have the engine commit onto the broken base."""
        from sova.utils.shell import run

        test_file = tmp_path / "test.txt"
        test_file.write_text("initial")
        assert (await run("git", "add", "test.txt", cwd=tmp_path)).success
        setup_commit = await run("git", "commit", "-m", "initial", cwd=tmp_path)
        assert setup_commit.success, setup_commit.stderr
        baseline = await run("git", "log", "--oneline", cwd=tmp_path)
        assert baseline.success
        commit_count_before = len(baseline.stdout.strip().splitlines())
        # The fixture's own commit plus this one: a count of zero would mean the baseline read nothing.
        assert commit_count_before == 2
        test_file.write_text("modified")
        ctx.partial_work_blocked = "Rearrange restore failed; restore it with: git -C x reset -q abc"

        result = await WorkflowEngine(steps=[], ctx=ctx)._preserve_partial_work_on_timeout("rearrange_commits")

        assert result is False
        log = await run("git", "log", "--oneline", cwd=tmp_path)
        assert len(log.stdout.strip().splitlines()) == commit_count_before

    async def test_a_blocked_timeout_puts_the_recovery_command_in_the_step_summary(self, ctx: ExecutionContext) -> None:
        """The operator reads the stored summary, so the command that finishes the restore must be in it."""
        import asyncio

        from sova.core.steps.base import StepResult

        class _BlockingStep:
            name = "rearrange_commits"

            async def execute(self, step_ctx: ExecutionContext) -> StepResult:
                step_ctx.partial_work_blocked = "Rearrange restore failed; restore it with: git -C x reset -q abc"
                await asyncio.sleep(30)
                raise AssertionError("unreachable")

        engine = WorkflowEngine(steps=[], ctx=ctx)
        with patch.object(engine, "_effective_step_timeout", return_value=(0.05, False)):
            result = await engine._run_step_with_timeout(_BlockingStep())  # type: ignore[arg-type]

        assert result.error == "step_hard_timeout"
        assert "exceeded hard timeout" in result.summary
        assert "restore it with: git -C x reset -q abc" in result.summary
        assert result.partial_work is False

    async def test_preserve_partial_work_not_a_git_repo(self, tmp_path: Path) -> None:
        """When worktree_dir is not a git repo, returns False."""
        from sova.config.loader import load_config

        non_git_dir = tmp_path / "not_git"
        non_git_dir.mkdir()
        (non_git_dir / "sova.toml").write_text("github_repo = 'test/repo'\n")

        cfg = load_config(non_git_dir)
        adapter = MagicMock()
        adapter.repo = "test/repo"
        ctx = ExecutionContext(
            project_dir=non_git_dir,
            config=cfg,
            adapter=adapter,
            issue_number="123",
            role="developer",
        )
        ctx.worktree_dir = non_git_dir

        engine = WorkflowEngine(steps=[], ctx=ctx)
        result = await engine._preserve_partial_work_on_timeout("develop")

        assert result is False

    async def test_preserve_partial_work_no_worktree_skips_commit(self, tmp_path: Path) -> None:
        """Before a worktree exists, no-ops rather than committing in the primary checkout."""
        from sova.config.loader import load_config

        (tmp_path / "sova.toml").write_text("github_repo = 'test/repo'\n")
        cfg = load_config(tmp_path)
        adapter = MagicMock()
        adapter.repo = "test/repo"
        ctx = ExecutionContext(
            project_dir=tmp_path,
            config=cfg,
            adapter=adapter,
            issue_number="123",
            role="developer",
        )
        assert ctx.worktree_dir is None

        engine = WorkflowEngine(steps=[], ctx=ctx)
        with patch("sova.git.worktree.preserve_partial_work", new=AsyncMock()) as mock_preserve:
            result = await engine._preserve_partial_work_on_timeout("sync")

        assert result is False
        mock_preserve.assert_not_awaited()

    async def test_timeout_sets_partial_work_flag(self, ctx: ExecutionContext, tmp_path: Path) -> None:
        """Step timeout sets partial_work=True in StepResult when work was committed."""
        from sova.core.steps.base import BaseStep, GateCheckResult, StepResult
        from sova.utils.shell import run

        # Setup: create a file and commit it
        test_file = tmp_path / "test.txt"
        test_file.write_text("initial")
        await run("git", "add", "test.txt", cwd=tmp_path)
        await run("git", "commit", "-m", "initial", cwd=tmp_path)
        commit_count_before = len((await run("git", "log", "--oneline", cwd=tmp_path)).stdout.strip().splitlines())

        class SlowStep(BaseStep):
            name = "slow_step"

            async def execute(self, ctx: ExecutionContext) -> StepResult:
                import asyncio

                # Modify a file before timing out
                test_file.write_text("modified during step")
                await asyncio.sleep(10)  # Will be interrupted by timeout
                return StepResult(success=True, summary="Should not reach here")

            async def validate_output(self, ctx: ExecutionContext) -> GateCheckResult:
                return GateCheckResult(passed=True)

        # Set a very short timeout for testing
        with patch.object(WorkflowEngine, "_step_timeout", return_value=1):
            engine = WorkflowEngine(steps=[SlowStep()], ctx=ctx)
            result = await engine._run_step_with_timeout(SlowStep())

        assert result.success is False
        assert result.error == "step_hard_timeout"
        assert result.partial_work is True

        # A new commit preserves the edit.
        log_result = await run("git", "log", "--oneline", cwd=tmp_path)
        lines = log_result.stdout.strip().splitlines()
        assert len(lines) == commit_count_before + 1
        committed = await run("git", "diff", "--name-only", "HEAD~1", "HEAD", cwd=tmp_path)
        assert "test.txt" in committed.stdout


class TestStepDeadlineWiring:
    """Test that _run_step_with_timeout exposes the step's own deadline via ctx
    (issue #977: lets an inner fix loop stop cleanly before the outer hard
    timeout kills the step)."""

    @pytest.fixture
    def mock_adapter(self) -> MagicMock:
        adapter = MagicMock()
        adapter.repo = "test/repo"
        return adapter

    @pytest.fixture
    def ctx(self, tmp_path: Path, mock_adapter: MagicMock) -> ExecutionContext:
        from sova.config.loader import load_config

        (tmp_path / "sova.toml").write_text("github_repo = 'test/repo'\n")
        cfg = load_config(tmp_path)
        return ExecutionContext(
            project_dir=tmp_path,
            config=cfg,
            adapter=mock_adapter,
            issue_number="123",
            role="developer",
        )

    async def test_step_deadline_is_set_before_execute(self, ctx: ExecutionContext) -> None:
        """ctx.step_time_remaining must be a sane positive number while the step runs."""
        from sova.core.steps.base import BaseStep, GateCheckResult, StepResult

        observed: dict[str, float | None] = {}

        class ObservingStep(BaseStep):
            name = "observing_step"

            async def execute(self, ctx: ExecutionContext) -> StepResult:
                observed["remaining"] = ctx.step_time_remaining
                return StepResult(success=True, summary="ok")

            async def validate_output(self, ctx: ExecutionContext) -> GateCheckResult:
                return GateCheckResult(passed=True)

        step = ObservingStep()
        engine = WorkflowEngine(steps=[step], ctx=ctx)
        with patch.object(WorkflowEngine, "_step_timeout", return_value=100):
            result = await engine._run_step_with_timeout(step)

        assert result.success
        assert observed["remaining"] is not None
        assert 0 < observed["remaining"] <= 100

    async def test_step_time_remaining_is_none_outside_workflow_engine(self, ctx: ExecutionContext) -> None:
        """A freshly constructed context (no WorkflowEngine involved) reports no deadline."""
        assert ctx.step_time_remaining is None


@pytest.mark.usefixtures("reset_db_rows")
class TestStepDeadlineRunawayInteraction:
    """A step-deadline bail-out must not swallow the runaway guard's PAUSED
    semantics when the step's deadline was itself capped by the run-wide
    wall-clock guard (issue #977 review finding).

    Drives a real WorkflowEngine + DevelopStep so the fix loop's own budget
    check (DevelopStep._check_loop_budget) participates for real: prior to
    the fix, that check would bail out with a plain failed StepResult before
    ever reaching the fix LLM, because it only compared step_time_remaining
    against a worst-case cycle estimate without knowing whether the deadline
    was runaway-capped. The regression this guards against is losing the
    resumable PAUSED/"runaway" classification in favor of a terminal FAILED
    one whenever the develop fix loop is what's running as the overall run
    deadline approaches.
    """

    @pytest.fixture
    def mock_adapter(self) -> MagicMock:
        adapter = MagicMock()
        adapter.repo = "test/repo"
        return adapter

    async def test_runaway_capped_deadline_pauses_not_fails(self, tmp_path: Path, mock_adapter: MagicMock) -> None:
        import asyncio
        import time

        from sova.config.loader import load_config
        from sova.core.state import TaskStatus
        from sova.core.steps.develop import DevelopStep
        from sova.llm.models import LLMResult

        (tmp_path / "Makefile").write_text("check:\n\tfalse\n")
        (tmp_path / "sova.toml").write_text(
            "github_repo = 'test/repo'\n\n"
            "[runaway]\n"
            "max_run_wall_clock_seconds = 5\n"
            "max_run_steps = 0\n"
            "max_llm_calls = 0\n"
        )
        cfg = load_config(tmp_path)
        ctx = ExecutionContext(
            project_dir=tmp_path,
            config=cfg,
            adapter=mock_adapter,
            issue_number="977",
            role="developer",
        )

        step = DevelopStep()
        engine = WorkflowEngine(steps=[step], ctx=ctx)
        # 3.5s elapsed of a 5s runaway budget: the pre-step guard (3.5s < 5s)
        # passes, but _effective_step_timeout caps develop's own (much
        # larger) step_timeout down to ~1.5s of remaining budget.
        engine._run_started_at = time.monotonic() - 3.5

        async def _hanging_fix_invoke(*args, **kwargs):
            await asyncio.sleep(30)
            raise AssertionError("fix LLM invoke should have been cancelled by the runaway deadline")

        with (
            patch(
                "sova.core.steps.develop.dispatch_command",
                new=AsyncMock(
                    return_value=LLMResult(
                        text="done", model="opus", cost_usd=Decimal("0.60"), session_id="test-session"
                    )
                ),
            ),
            patch("sova.core.steps.develop.dispatch_prompt", side_effect=_hanging_fix_invoke),
            # tmp_path is no git repository, so git could not name the edited tests.
            patch.object(DevelopStep, "_uncommitted_tests", new=AsyncMock(return_value=frozenset())),
        ):
            result = await engine.run()

        assert not result.success
        assert result.final_status == TaskStatus.PAUSED
        assert result.step_records
        assert result.step_records[-1].status == "runaway"


class TestValidateStepConfig:
    """Test that ValidateStep uses config values for timeouts and max attempts."""

    @pytest.fixture
    def mock_adapter(self) -> MagicMock:
        adapter = MagicMock()
        adapter.repo = "test/repo"
        return adapter

    @pytest.fixture
    def ctx(self, tmp_path: Path, mock_adapter: MagicMock) -> ExecutionContext:
        import asyncio

        from sova.config.loader import load_config
        from sova.utils.shell import run

        # Create a git repo
        asyncio.run(run("git", "init", cwd=tmp_path))
        asyncio.run(run("git", "config", "user.email", "test@example.com", cwd=tmp_path))
        asyncio.run(run("git", "config", "user.name", "Test User", cwd=tmp_path))
        # ValidateStep resolves HEAD to build the hook's stdin, so the repo needs a commit.
        asyncio.run(run("git", "commit", "--allow-empty", "-m", "init", cwd=tmp_path))

        # Create sova.toml with custom validate config
        (tmp_path / "sova.toml").write_text("""
github_repo = 'test/repo'

[validation]
fix_timeout = 240
max_fix_attempts = 3
hook_timeout = 150
""")
        cfg = load_config(tmp_path)
        return ExecutionContext(
            project_dir=tmp_path,
            config=cfg,
            adapter=mock_adapter,
            issue_number="123",
            role="developer",
        )

    async def test_validate_uses_config_hook_timeout(self, ctx: ExecutionContext, tmp_path: Path) -> None:
        """ValidateStep passes config.validation.hook_timeout to hook execution."""
        from sova.core.steps.validate import ValidateStep
        from sova.utils.shell import run

        # Create a simple pre-push hook
        hooks_dir = tmp_path / ".githooks"
        hooks_dir.mkdir()
        hook = hooks_dir / "pre-push"
        hook.write_text("#!/bin/bash\nexit 0\n")
        hook.chmod(0o755)
        await run("git", "config", "core.hooksPath", ".githooks", cwd=tmp_path)

        step = ValidateStep()

        with patch("sova.core.steps.validate.run", new_callable=AsyncMock) as mock_run:
            from sova.utils.shell import ShellResult

            mock_run.return_value = ShellResult(returncode=0, stdout="", stderr="")

            await step.execute(ctx)

            # Verify hook was called with config timeout (150s)
            assert mock_run.call_count >= 1
            call_kwargs = mock_run.call_args[1]
            assert call_kwargs["timeout"] == 150

    async def test_validate_uses_config_max_fix_attempts(self, ctx: ExecutionContext, tmp_path: Path) -> None:
        """ValidateStep respects config.validation.max_fix_attempts."""
        from sova.core.steps.validate import ValidateStep
        from sova.utils.shell import run

        # Create a failing pre-push hook
        hooks_dir = tmp_path / ".githooks"
        hooks_dir.mkdir()
        hook = hooks_dir / "pre-push"
        hook.write_text("#!/bin/bash\necho 'Hook failed'\nexit 1\n")
        hook.chmod(0o755)
        await run("git", "config", "core.hooksPath", ".githooks", cwd=tmp_path)

        step = ValidateStep()

        with patch("sova.core.steps.validate.dispatch_prompt", new_callable=AsyncMock) as mock_invoke:
            from sova.llm.models import LLMResult

            mock_invoke.return_value = LLMResult(
                text="fixed",
                model="claude-sonnet-4",
                cost_usd=Decimal("0.01"),
                input_tokens=10,
                output_tokens=5,
                stop_reason="end_turn",
            )

            await step.execute(ctx)

            # Should try max_fix_attempts (3) times
            # verify timeout kwarg is passed to invoke
            assert mock_invoke.call_count == 3
            for call in mock_invoke.call_args_list:
                assert call[1]["timeout"] == 240  # config.validation.fix_timeout

    async def test_validate_checks_budget_before_fix(self, ctx: ExecutionContext, tmp_path: Path) -> None:
        """ValidateStep checks budget before each fix attempt."""
        from sova.core.steps.validate import ValidateStep
        from sova.utils.shell import run

        # Create a failing hook
        hooks_dir = tmp_path / ".githooks"
        hooks_dir.mkdir()
        hook = hooks_dir / "pre-push"
        hook.write_text("#!/bin/bash\nexit 1\n")
        hook.chmod(0o755)
        await run("git", "config", "core.hooksPath", ".githooks", cwd=tmp_path)

        # Exhaust budget (set slightly above max to trigger is_budget_exceeded)
        from decimal import Decimal

        ctx.cost_usd = Decimal(str(ctx.config.agent.max_budget)) + Decimal("0.01")

        step = ValidateStep()
        result = await step.execute(ctx)

        assert result.success is False
        assert "budget exceeded" in result.summary.lower()


class TestMonitorCIStepConfig:
    """Test that MonitorCIStep uses validation.fix_timeout for LLM invocations."""

    @pytest.fixture
    def mock_adapter(self) -> MagicMock:
        adapter = MagicMock()
        adapter.repo = "test/repo"
        adapter.github_user = "testuser"
        return adapter

    @pytest.fixture
    def ctx(self, tmp_path: Path, mock_adapter: MagicMock) -> ExecutionContext:
        from sova.config.loader import load_config

        (tmp_path / "sova.toml").write_text("""
github_repo = 'test/repo'

[validation]
fix_timeout = 300
""")
        cfg = load_config(tmp_path)
        ctx = ExecutionContext(
            project_dir=tmp_path,
            config=cfg,
            adapter=mock_adapter,
            issue_number="123",
            role="developer",
        )
        ctx.branch_name = "feat/test"
        ctx.pr_number = 42
        return ctx

    async def test_monitor_ci_passes_fix_timeout_to_invoke(self, ctx: ExecutionContext) -> None:
        """MonitorCIStep passes config.validation.fix_timeout to invoke() in fix loop."""
        from sova.core.steps.monitor_ci import MonitorCIStep

        step = MonitorCIStep()

        with patch("sova.llm.client.invoke", new_callable=AsyncMock) as mock_invoke:
            from sova.llm.models import LLMResult

            mock_invoke.return_value = LLMResult(
                text="fixed",
                model="claude-sonnet-4",
                cost_usd=Decimal("0.01"),
                input_tokens=10,
                output_tokens=5,
                stop_reason="end_turn",
            )

            with patch("sova.git.operations.get_ci_failure_logs", new_callable=AsyncMock) as mock_logs:
                mock_logs.return_value = "CI failed: test error"

                with patch("sova.utils.shell.run", new_callable=AsyncMock) as mock_run:
                    from sova.utils.shell import ShellResult

                    # Mock successful git operations
                    mock_run.return_value = ShellResult(returncode=0, stdout="", stderr="")

                    from sova.git.operations import CICheck
                    from sova.git.pr import CheckConclusion, CheckStatus

                    failed_checks = [
                        CICheck(
                            name="test",
                            status=CheckStatus.COMPLETED,
                            conclusion=CheckConclusion.FAILURE,
                            details_url="https://example.com",
                        )
                    ]

                    # Call _invoke_fix directly to verify timeout is passed
                    await step._invoke_fix(ctx, failed_checks, mock_invoke, mock_run, 1)

                    # Verify timeout was passed to invoke
                    assert mock_invoke.call_count == 1
                    call_kwargs = mock_invoke.call_args[1]
                    assert call_kwargs["timeout"] == 300  # config.validation.fix_timeout


class TestWorktreeDeletion:
    """Test worktree deletion detection in _execute_step."""

    @pytest.fixture
    def mock_adapter(self) -> MagicMock:
        adapter = MagicMock()
        adapter.repo = "test/repo"
        return adapter

    @pytest.fixture
    def ctx(self, tmp_path: Path, mock_adapter: MagicMock) -> ExecutionContext:
        from sova.config.loader import load_config

        (tmp_path / "sova.toml").write_text("github_repo = 'test/repo'\n")
        cfg = load_config(tmp_path)
        return ExecutionContext(
            project_dir=tmp_path,
            config=cfg,
            adapter=mock_adapter,
            issue_number="123",
            role="developer",
        )

    async def test_execute_step_fails_when_worktree_deleted(self, ctx: ExecutionContext, tmp_path: Path) -> None:
        """When worktree is deleted mid-pipeline, step fails immediately."""
        from sova.core.state import TaskStatus
        from sova.core.steps.base import BaseStep, GateCheckResult, StepResult
        from sova.core.workflow import WorkflowResult

        class DummyStep(BaseStep):
            name = "dummy_step"

            async def execute(self, ctx: ExecutionContext) -> StepResult:
                return StepResult(success=True, summary="Should not reach here")

            async def validate_output(self, ctx: ExecutionContext) -> GateCheckResult:
                return GateCheckResult(passed=True)

        # Set worktree_dir to a non-existent path
        deleted_worktree = tmp_path / "deleted_worktree"
        ctx.worktree_dir = deleted_worktree
        ctx.run_id = 999  # Mock run ID

        engine = WorkflowEngine(steps=[DummyStep()], ctx=ctx)
        result = WorkflowResult(success=True, final_status=TaskStatus.IN_PROGRESS)

        # Mock the DB and output methods that _execute_step calls
        with patch.object(engine, "_write_output", new_callable=AsyncMock) as mock_output:
            with patch.object(engine, "_close_output", new_callable=AsyncMock):
                with patch.object(engine, "_record_failure", new_callable=AsyncMock):
                    with patch.object(engine, "_update_task_run_status", new_callable=AsyncMock):
                        # Execute step should detect deleted worktree and fail
                        success = await engine._execute_step(DummyStep(), result)

        assert success is False
        assert result.final_status == TaskStatus.FAILED
        assert "Worktree does not exist" in result.error
        # Verify failure was logged
        mock_output.assert_called_once()
        assert "FAILED" in mock_output.call_args[0][0]


class TestGateCheckTimeout:
    """Test gate check timeout and exception handling."""

    @pytest.fixture
    def mock_adapter(self) -> MagicMock:
        adapter = MagicMock()
        adapter.repo = "test/repo"
        return adapter

    @pytest.fixture
    def ctx(self, tmp_path: Path, mock_adapter: MagicMock) -> ExecutionContext:
        from sova.config.loader import load_config

        (tmp_path / "sova.toml").write_text("github_repo = 'test/repo'\n")
        cfg = load_config(tmp_path)
        return ExecutionContext(
            project_dir=tmp_path,
            config=cfg,
            adapter=mock_adapter,
            issue_number="123",
            role="developer",
        )

    async def test_validate_step_gate_timeout(self, ctx: ExecutionContext, tmp_path: Path) -> None:
        """When gate check times out, it returns failed with timeout reason."""
        from sova.core.steps.base import BaseStep, GateCheckResult, StepResult
        from sova.core.workflow import StepRecord

        class SlowGateStep(BaseStep):
            name = "slow_gate"

            async def execute(self, ctx: ExecutionContext) -> StepResult:
                return StepResult(success=True, summary="Executed")

            async def validate_output(self, ctx: ExecutionContext) -> GateCheckResult:
                import asyncio

                await asyncio.sleep(100)  # Will timeout
                return GateCheckResult(passed=True)

        ctx.run_id = 999  # Mock run ID
        step_exec_id = 1  # Mock step execution ID

        record = StepRecord(step_name="slow_gate", status="running")

        # Mock a very short timeout and DB update
        engine = WorkflowEngine(steps=[SlowGateStep()], ctx=ctx)
        with patch.object(engine, "_step_timeout", return_value=1):
            with patch.object(engine, "_update_step_execution_gate", new_callable=AsyncMock):
                status = await engine._validate_step_gate(SlowGateStep(), step_exec_id, record)

        assert status == "failed"
        assert record.gate is not None
        assert record.gate.passed is False
        assert "timed out" in record.gate.reason.lower()

    async def test_validate_step_gate_exception(self, ctx: ExecutionContext, tmp_path: Path) -> None:
        """When gate check raises an exception, it returns failed with error reason."""
        from sova.core.steps.base import BaseStep, GateCheckResult, StepResult
        from sova.core.workflow import StepRecord

        class BrokenGateStep(BaseStep):
            name = "broken_gate"

            async def execute(self, ctx: ExecutionContext) -> StepResult:
                return StepResult(success=True, summary="Executed")

            async def validate_output(self, ctx: ExecutionContext) -> GateCheckResult:
                raise ValueError("Simulated gate error")

        ctx.run_id = 999  # Mock run ID
        step_exec_id = 1  # Mock step execution ID

        record = StepRecord(step_name="broken_gate", status="running")

        engine = WorkflowEngine(steps=[BrokenGateStep()], ctx=ctx)
        with patch.object(engine, "_update_step_execution_gate", new_callable=AsyncMock):
            status = await engine._validate_step_gate(BrokenGateStep(), step_exec_id, record)

        assert status == "failed"
        assert record.gate is not None
        assert record.gate.passed is False
        assert "ValueError" in record.gate.reason
        assert "Simulated gate error" in record.gate.reason


class TestVerifyOutput:
    """Test the verify_output heavyweight verification pass."""

    @pytest.fixture
    def mock_adapter(self) -> MagicMock:
        adapter = MagicMock()
        adapter.repo = "test/repo"
        return adapter

    @pytest.fixture
    def ctx(self, tmp_path: Path, mock_adapter: MagicMock) -> ExecutionContext:
        from sova.config.loader import load_config

        (tmp_path / "sova.toml").write_text("github_repo = 'test/repo'\n")
        cfg = load_config(tmp_path)
        return ExecutionContext(
            project_dir=tmp_path,
            config=cfg,
            adapter=mock_adapter,
            issue_number="123",
            role="developer",
        )

    async def test_base_step_verify_output_noop(self, ctx: ExecutionContext) -> None:
        """BaseStep.verify_output() returns passed=True by default."""
        from sova.core.steps.base import BaseStep, GateCheckResult, StepResult

        class SimpleStep(BaseStep):
            name = "simple"

            async def execute(self, ctx: ExecutionContext) -> StepResult:
                return StepResult(success=True, summary="ok")

            async def validate_output(self, ctx: ExecutionContext) -> GateCheckResult:
                return GateCheckResult(passed=True)

        step = SimpleStep()
        result = await step.verify_output(ctx)
        assert result.passed is True
        assert result.reason is None

    async def test_base_step_can_skip_with_completed_step(self, ctx: ExecutionContext) -> None:
        """can_skip returns True when step name is in completed_steps."""
        from sova.core.steps.base import BaseStep, GateCheckResult, StepResult

        class SkippableStep(BaseStep):
            name = "already_done"

            async def execute(self, ctx: ExecutionContext) -> StepResult:
                return StepResult(success=True, summary="ok")

            async def validate_output(self, ctx: ExecutionContext) -> GateCheckResult:
                return GateCheckResult(passed=True)

        step = SkippableStep()
        ctx.completed_steps = {"already_done"}
        assert await step.can_skip(ctx) is True

    async def test_base_step_can_skip_without_completed_step(self, ctx: ExecutionContext) -> None:
        """can_skip returns False when step name is not in completed_steps."""
        from sova.core.steps.base import BaseStep, GateCheckResult, StepResult

        class FreshStep(BaseStep):
            name = "not_done"

            async def execute(self, ctx: ExecutionContext) -> StepResult:
                return StepResult(success=True, summary="ok")

            async def validate_output(self, ctx: ExecutionContext) -> GateCheckResult:
                return GateCheckResult(passed=True)

        step = FreshStep()
        ctx.completed_steps = {"other_step"}
        assert await step.can_skip(ctx) is False

    async def test_verify_called_after_validate_passes(self, ctx: ExecutionContext) -> None:
        """verify_output() is called when validate_output() passes."""
        from sova.core.steps.base import BaseStep, GateCheckResult, StepResult
        from sova.core.workflow import StepRecord

        call_order: list[str] = []

        class TrackingStep(BaseStep):
            name = "tracking"

            async def execute(self, ctx: ExecutionContext) -> StepResult:
                return StepResult(success=True, summary="ok")

            async def validate_output(self, ctx: ExecutionContext) -> GateCheckResult:
                call_order.append("validate")
                return GateCheckResult(passed=True)

            async def verify_output(self, ctx: ExecutionContext) -> GateCheckResult:
                call_order.append("verify")
                return GateCheckResult(passed=True)

        step = TrackingStep()
        record = StepRecord(step_name="tracking", status="running")
        engine = WorkflowEngine(steps=[step], ctx=ctx)

        with patch.object(engine, "_update_step_execution_gate", new_callable=AsyncMock):
            status = await engine._validate_step_gate(step, 1, record)

        assert status == "done"
        assert call_order == ["validate", "verify"]
        assert record.gate is not None
        assert record.gate.passed is True

    async def test_verify_not_called_when_validate_fails(self, ctx: ExecutionContext) -> None:
        """verify_output() is NOT called when validate_output() fails."""
        from sova.core.steps.base import BaseStep, GateCheckResult, StepResult
        from sova.core.workflow import StepRecord

        verify_called = False

        class FailGateStep(BaseStep):
            name = "fail_gate"

            async def execute(self, ctx: ExecutionContext) -> StepResult:
                return StepResult(success=True, summary="ok")

            async def validate_output(self, ctx: ExecutionContext) -> GateCheckResult:
                return GateCheckResult(passed=False, reason="structural failure")

            async def verify_output(self, ctx: ExecutionContext) -> GateCheckResult:
                nonlocal verify_called
                verify_called = True
                return GateCheckResult(passed=True)

        step = FailGateStep()
        record = StepRecord(step_name="fail_gate", status="running")
        engine = WorkflowEngine(steps=[step], ctx=ctx)

        with patch.object(engine, "_update_step_execution_gate", new_callable=AsyncMock):
            status = await engine._validate_step_gate(step, 1, record)

        assert status == "failed"
        assert verify_called is False

    async def test_verify_failure_returns_failed(self, ctx: ExecutionContext) -> None:
        """When verify_output() fails, the overall gate returns 'failed'."""
        from sova.core.steps.base import BaseStep, GateCheckResult, StepResult
        from sova.core.workflow import StepRecord

        class VerifyFailStep(BaseStep):
            name = "verify_fail"

            async def execute(self, ctx: ExecutionContext) -> StepResult:
                return StepResult(success=True, summary="ok")

            async def validate_output(self, ctx: ExecutionContext) -> GateCheckResult:
                return GateCheckResult(passed=True)

            async def verify_output(self, ctx: ExecutionContext) -> GateCheckResult:
                return GateCheckResult(passed=False, reason="regression detected")

        step = VerifyFailStep()
        record = StepRecord(step_name="verify_fail", status="running")
        engine = WorkflowEngine(steps=[step], ctx=ctx)

        with patch.object(engine, "_update_step_execution_gate", new_callable=AsyncMock):
            status = await engine._validate_step_gate(step, 1, record)

        assert status == "failed"
        assert record.gate is not None
        assert record.gate.passed is False
        assert "regression detected" in record.gate.reason

    async def test_verify_timeout_returns_failed(self, ctx: ExecutionContext) -> None:
        """When verify_output() exceeds its timeout, returns 'failed'."""
        import asyncio as aio

        from sova.core.steps.base import BaseStep, GateCheckResult, StepResult
        from sova.core.workflow import StepRecord

        class SlowVerifyStep(BaseStep):
            name = "slow_verify"

            async def execute(self, ctx: ExecutionContext) -> StepResult:
                return StepResult(success=True, summary="ok")

            async def validate_output(self, ctx: ExecutionContext) -> GateCheckResult:
                return GateCheckResult(passed=True)

            async def verify_output(self, ctx: ExecutionContext) -> GateCheckResult:
                await aio.sleep(100)
                return GateCheckResult(passed=True)

        step = SlowVerifyStep()
        record = StepRecord(step_name="slow_verify", status="running")
        engine = WorkflowEngine(steps=[step], ctx=ctx)

        with patch.object(engine, "_step_timeout", return_value=1):
            with patch.object(engine, "_update_step_execution_gate", new_callable=AsyncMock):
                status = await engine._validate_step_gate(step, 1, record)

        assert status == "failed"
        assert record.gate is not None
        assert record.gate.passed is False
        assert "timed out" in record.gate.reason.lower()

    async def test_verify_exception_returns_failed(self, ctx: ExecutionContext) -> None:
        """When verify_output() raises, returns 'failed' with exception info."""
        from sova.core.steps.base import BaseStep, GateCheckResult, StepResult
        from sova.core.workflow import StepRecord

        class CrashVerifyStep(BaseStep):
            name = "crash_verify"

            async def execute(self, ctx: ExecutionContext) -> StepResult:
                return StepResult(success=True, summary="ok")

            async def validate_output(self, ctx: ExecutionContext) -> GateCheckResult:
                return GateCheckResult(passed=True)

            async def verify_output(self, ctx: ExecutionContext) -> GateCheckResult:
                raise RuntimeError("test suite crashed")

        step = CrashVerifyStep()
        record = StepRecord(step_name="crash_verify", status="running")
        engine = WorkflowEngine(steps=[step], ctx=ctx)

        with patch.object(engine, "_update_step_execution_gate", new_callable=AsyncMock):
            status = await engine._validate_step_gate(step, 1, record)

        assert status == "failed"
        assert record.gate.passed is False
        assert "RuntimeError" in record.gate.reason
        assert "test suite crashed" in record.gate.reason


class TestGateTimeoutConfig:
    """Test that gate_timeout and verify_timeout config knobs work."""

    @pytest.fixture
    def mock_adapter(self) -> MagicMock:
        adapter = MagicMock()
        adapter.repo = "test/repo"
        return adapter

    def _make_ctx(self, tmp_path: Path, mock_adapter: MagicMock, toml_extra: str = "") -> ExecutionContext:
        from sova.config.loader import load_config

        (tmp_path / "sova.toml").write_text(f"github_repo = 'test/repo'\n{toml_extra}")
        cfg = load_config(tmp_path)
        return ExecutionContext(
            project_dir=tmp_path,
            config=cfg,
            adapter=mock_adapter,
            issue_number="123",
            role="developer",
        )

    def test_gate_timeout_default(self, tmp_path: Path, mock_adapter: MagicMock) -> None:
        """Default gate_timeout is 60."""
        ctx = self._make_ctx(tmp_path, mock_adapter)
        assert ctx.config.validation.gate_timeout == 60

    def test_gate_timeout_custom(self, tmp_path: Path, mock_adapter: MagicMock) -> None:
        """gate_timeout can be set via TOML."""
        ctx = self._make_ctx(tmp_path, mock_adapter, "\n[validation]\ngate_timeout = 30\n")
        assert ctx.config.validation.gate_timeout == 30

    def test_verify_timeout_default(self, tmp_path: Path, mock_adapter: MagicMock) -> None:
        """Default verify_timeout is 0 (use full step timeout)."""
        ctx = self._make_ctx(tmp_path, mock_adapter)
        assert ctx.config.validation.verify_timeout == 0

    def test_verify_timeout_custom(self, tmp_path: Path, mock_adapter: MagicMock) -> None:
        """verify_timeout can be set via TOML."""
        ctx = self._make_ctx(tmp_path, mock_adapter, "\n[validation]\nverify_timeout = 600\n")
        assert ctx.config.validation.verify_timeout == 600

    async def test_gate_timeout_used_in_validate_step_gate(self, tmp_path: Path, mock_adapter: MagicMock) -> None:
        """_validate_step_gate uses config gate_timeout instead of hardcoded 60."""
        import asyncio as aio

        from sova.core.steps.base import BaseStep, GateCheckResult, StepResult
        from sova.core.workflow import StepRecord

        class SlowGateStep(BaseStep):
            name = "slow_gate"

            async def execute(self, ctx: ExecutionContext) -> StepResult:
                return StepResult(success=True, summary="ok")

            async def validate_output(self, ctx: ExecutionContext) -> GateCheckResult:
                await aio.sleep(100)
                return GateCheckResult(passed=True)

            async def verify_output(self, ctx: ExecutionContext) -> GateCheckResult:
                return GateCheckResult(passed=True)

        ctx = self._make_ctx(tmp_path, mock_adapter, "\n[validation]\ngate_timeout = 1\n")
        step = SlowGateStep()
        record = StepRecord(step_name="slow_gate", status="running")
        engine = WorkflowEngine(steps=[step], ctx=ctx)

        with patch.object(engine, "_update_step_execution_gate", new_callable=AsyncMock):
            status = await engine._validate_step_gate(step, 1, record)

        assert status == "failed"
        assert "timed out" in record.gate.reason.lower()

    async def test_gate_timeout_clamped_by_step_timeout(self, tmp_path: Path, mock_adapter: MagicMock) -> None:
        """When gate_timeout > step_timeout, the smaller step_timeout is used."""
        import asyncio as aio_mod

        from sova.core.steps.base import BaseStep, GateCheckResult, StepResult
        from sova.core.workflow import StepRecord

        captured_timeout: int | None = None
        real_timeout = aio_mod.timeout

        class InspectStep(BaseStep):
            name = "inspect"

            async def execute(self, ctx: ExecutionContext) -> StepResult:
                return StepResult(success=True, summary="ok")

            async def validate_output(self, ctx: ExecutionContext) -> GateCheckResult:
                return GateCheckResult(passed=True)

            async def verify_output(self, ctx: ExecutionContext) -> GateCheckResult:
                return GateCheckResult(passed=True)

        ctx = self._make_ctx(tmp_path, mock_adapter, "\n[validation]\ngate_timeout = 120\n")
        step = InspectStep()
        record = StepRecord(step_name="inspect", status="running")
        engine = WorkflowEngine(steps=[step], ctx=ctx)

        def capture_timeout(seconds):
            nonlocal captured_timeout
            captured_timeout = seconds
            return real_timeout(seconds)

        with patch.object(engine, "_step_timeout", return_value=30):
            with patch.object(engine, "_update_step_execution_gate", new_callable=AsyncMock):
                with patch("sova.core.workflow.asyncio.timeout", side_effect=capture_timeout):
                    await engine._validate_step_gate(step, 1, record)

        assert captured_timeout == 30

    async def test_verify_timeout_zero_uses_step_timeout(self, tmp_path: Path, mock_adapter: MagicMock) -> None:
        """When verify_timeout=0, verification uses the full step timeout."""
        import asyncio as aio_mod

        from sova.core.steps.base import BaseStep, GateCheckResult, StepResult
        from sova.core.workflow import StepRecord

        captured_timeout: int | None = None
        real_timeout = aio_mod.timeout

        class InspectStep(BaseStep):
            name = "inspect"

            async def execute(self, ctx: ExecutionContext) -> StepResult:
                return StepResult(success=True, summary="ok")

            async def validate_output(self, ctx: ExecutionContext) -> GateCheckResult:
                return GateCheckResult(passed=True)

            async def verify_output(self, ctx: ExecutionContext) -> GateCheckResult:
                return GateCheckResult(passed=True)

        ctx = self._make_ctx(tmp_path, mock_adapter, "\n[validation]\nverify_timeout = 0\n")
        step = InspectStep()
        record = StepRecord(step_name="inspect", status="running")
        engine = WorkflowEngine(steps=[step], ctx=ctx)
        step_timeout = engine._step_timeout(step.name)

        def capture_timeout(seconds):
            nonlocal captured_timeout
            captured_timeout = seconds
            return real_timeout(seconds)

        with patch.object(engine, "_update_step_execution_gate", new_callable=AsyncMock):
            with patch("sova.core.workflow.asyncio.timeout", side_effect=capture_timeout):
                await engine._verify_step_output(step, 1, record)

        assert captured_timeout == step_timeout

    async def test_verify_timeout_nonzero_clamps_to_min(self, tmp_path: Path, mock_adapter: MagicMock) -> None:
        """When verify_timeout > 0, uses min(step_timeout, verify_timeout)."""
        import asyncio as aio_mod

        from sova.core.steps.base import BaseStep, GateCheckResult, StepResult
        from sova.core.workflow import StepRecord

        captured_timeout: int | None = None
        real_timeout = aio_mod.timeout

        class InspectStep(BaseStep):
            name = "inspect"

            async def execute(self, ctx: ExecutionContext) -> StepResult:
                return StepResult(success=True, summary="ok")

            async def validate_output(self, ctx: ExecutionContext) -> GateCheckResult:
                return GateCheckResult(passed=True)

            async def verify_output(self, ctx: ExecutionContext) -> GateCheckResult:
                return GateCheckResult(passed=True)

        ctx = self._make_ctx(tmp_path, mock_adapter, "\n[validation]\nverify_timeout = 300\n")
        step = InspectStep()
        record = StepRecord(step_name="inspect", status="running")
        engine = WorkflowEngine(steps=[step], ctx=ctx)

        def capture_timeout(seconds):
            nonlocal captured_timeout
            captured_timeout = seconds
            return real_timeout(seconds)

        with patch.object(engine, "_update_step_execution_gate", new_callable=AsyncMock):
            with patch("sova.core.workflow.asyncio.timeout", side_effect=capture_timeout):
                await engine._verify_step_output(step, 1, record)

        assert captured_timeout == 300


class TestValidateStepVerifyOutput:
    """Test that ValidateStep.verify_output() runs regression checks."""

    @pytest.fixture
    def mock_adapter(self) -> MagicMock:
        adapter = MagicMock()
        adapter.repo = "test/repo"
        return adapter

    @pytest.fixture
    def ctx(self, tmp_path: Path, mock_adapter: MagicMock) -> ExecutionContext:
        from sova.config.loader import load_config

        (tmp_path / "sova.toml").write_text("github_repo = 'test/repo'\n")
        cfg = load_config(tmp_path)
        return ExecutionContext(
            project_dir=tmp_path,
            config=cfg,
            adapter=mock_adapter,
            issue_number="123",
            role="developer",
        )

    async def test_verify_output_passes_when_no_baseline(self, ctx: ExecutionContext) -> None:
        """When there's no baseline, verify_output passes."""
        from sova.core.steps.validate import ValidateStep

        step = ValidateStep()
        ctx.test_baseline_path = None

        result = await step.verify_output(ctx)
        assert result.passed is True

    async def test_verify_output_calls_check_regressions(self, ctx: ExecutionContext) -> None:
        """verify_output delegates to _check_regressions."""
        from sova.core.steps.base import GateCheckResult
        from sova.core.steps.validate import ValidateStep

        step = ValidateStep()

        with patch.object(
            step,
            "_check_regressions",
            new_callable=AsyncMock,
            return_value=GateCheckResult(passed=False, reason="regressions found"),
        ):
            result = await step.verify_output(ctx)

        assert result.passed is False
        assert "regressions found" in result.reason

    async def test_validate_output_no_longer_checks_regressions(self, ctx: ExecutionContext) -> None:
        """validate_output no longer calls _check_regressions (moved to verify_output)."""
        from sova.core.steps.validate import ValidateStep

        step = ValidateStep()

        with patch("sova.core.steps.validate.run", new_callable=AsyncMock) as mock_run:
            from sova.utils.shell import ShellResult

            clean_result = ShellResult(returncode=0, stdout="", stderr="")
            mock_run.side_effect = [
                ShellResult(returncode=0, stdout="abc123 some commit", stderr=""),  # git log
                clean_result,  # git diff --stat HEAD (unstaged)
                clean_result,  # git diff --cached --stat (staged)
                clean_result,  # git status --porcelain --untracked-files=all
            ]

            with patch.object(step, "_check_regressions", new_callable=AsyncMock) as mock_regression:
                result = await step.validate_output(ctx)

            mock_regression.assert_not_called()

        assert result.passed is True

    async def test_validate_output_fails_on_unstaged_changes(self, ctx: ExecutionContext) -> None:
        """validate_output fails when unstaged changes exist after validation."""
        from sova.core.steps.validate import ValidateStep

        step = ValidateStep()

        with patch("sova.core.steps.validate.run", new_callable=AsyncMock) as mock_run:
            from sova.utils.shell import ShellResult

            mock_run.side_effect = [
                ShellResult(returncode=0, stdout="abc123 some commit", stderr=""),  # git log
                ShellResult(returncode=0, stdout=" src/foo.py | 2 +-\n", stderr=""),  # unstaged diff
            ]

            result = await step.validate_output(ctx)

        assert result.passed is False
        assert "Unstaged changes" in result.reason

    async def test_validate_output_fails_on_staged_changes(self, ctx: ExecutionContext) -> None:
        """validate_output fails when staged but uncommitted changes exist."""
        from sova.core.steps.validate import ValidateStep

        step = ValidateStep()

        with patch("sova.core.steps.validate.run", new_callable=AsyncMock) as mock_run:
            from sova.utils.shell import ShellResult

            clean_result = ShellResult(returncode=0, stdout="", stderr="")
            mock_run.side_effect = [
                ShellResult(returncode=0, stdout="abc123 some commit", stderr=""),  # git log
                clean_result,  # git diff --stat HEAD (unstaged, clean)
                ShellResult(returncode=0, stdout=" src/bar.py | 1 +\n", stderr=""),  # staged diff
            ]

            result = await step.validate_output(ctx)

        assert result.passed is False
        assert "Staged but uncommitted" in result.reason

    async def test_verify_output_returns_none_regression_as_pass(self, ctx: ExecutionContext) -> None:
        """When _check_regressions returns None, verify_output passes."""
        from sova.core.steps.validate import ValidateStep

        step = ValidateStep()

        with patch.object(
            step,
            "_check_regressions",
            new_callable=AsyncMock,
            return_value=None,
        ):
            result = await step.verify_output(ctx)

        assert result.passed is True
