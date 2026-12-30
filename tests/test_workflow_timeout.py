"""Tests for workflow timeout features (per-tier step timeouts, partial work preservation)."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from sova.core.context import ExecutionContext
from sova.core.workflow import WorkflowEngine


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
