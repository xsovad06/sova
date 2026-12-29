"""Tests for fail-fast gap closures in issue #689."""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import nullcontext
from dataclasses import dataclass
from decimal import Decimal
from unittest.mock import AsyncMock, Mock, patch

import pytest

from sova.config import models as config_models
from sova.config.models import AgentConfig, DevelopConfig
from sova.core.context import ExecutionContext
from sova.core.steps.develop import DevelopStep
from sova.core.workflow import WorkflowEngine
from sova.llm.errors import LLMTimeoutError
from sova.utils.shell import ShellResult


@dataclass
class MockLLMResult:
    """Mock LLMResult for testing."""

    text: str
    cost_usd: Decimal
    session_id: str
    model: str = "opus"
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    duration_ms: int = 0
    stop_reason: str = ""
    full_text: str | None = None

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@pytest.fixture(autouse=True)
def _no_untracked_snapshot():
    """The loop's pre-check snapshot runs real git, whose asyncio subprocess reads the clock these tests script."""
    with patch("sova.core.steps.develop.snapshot_untracked", AsyncMock(return_value=None)):
        yield


@pytest.fixture
def mock_config():
    """Mock configuration with fail-fast settings."""
    cfg = Mock()
    cfg.agent = AgentConfig(
        max_budget=Decimal("10.00"),
        max_issue_budget=Decimal("50.00"),
        step_timeout=1800,
    )
    cfg.develop = DevelopConfig(
        max_fix_cycles=3,
        check_timeout=300,
        guard_test_weakening=True,
        max_fix_time=600,
        fix_timeout=180,
        step_timeout=1200,
    )
    cfg.ci = Mock(max_wait=1500)
    cfg.testing = config_models.TestingConfig()
    cfg.max_parallel_agents = 2
    cfg.check_cmd = ""
    cfg.notification = Mock()
    return cfg


@pytest.fixture
def mock_ctx(tmp_path, mock_config):
    """Mock execution context."""
    ctx = Mock(spec=ExecutionContext)
    ctx.project_dir = tmp_path
    ctx.working_dir = tmp_path
    ctx.worktree_dir = None
    ctx.unwound_preserve_head = ""
    ctx.issue_number = "689"
    ctx.config = mock_config
    ctx.cost_usd = Decimal("0.00")
    ctx.is_budget_exceeded = False
    ctx.budget_remaining_fraction = 1.0
    ctx.resource_remaining_fraction = 1.0
    ctx.resolved_model = "opus"
    ctx.base_branch = "main"
    ctx.display_label = "test-label"
    ctx.role = "developer"
    ctx.task_run_id = None
    ctx.run_label = "test-run"
    ctx.branch_name = "feat/test"
    ctx.resume_run_id = None
    ctx.completed_steps = frozenset()
    ctx.notification_group = "test"
    ctx.session_id = None
    ctx.output_writer = None
    ctx.step_time_remaining = None
    ctx.step_deadline_is_runaway = False
    ctx.step_clock_paused = nullcontext
    ctx.check_wait_seconds = 0.0
    ctx.partial_work_blocked = ""
    ctx.complexity = None

    def add_cost(amount):
        ctx.cost_usd += amount

    def get_fallback():
        return None

    ctx.add_cost = add_cost
    ctx.get_cli_fallback_model = get_fallback
    return ctx


class TestWithCheckOutputTail:
    """_with_check_output_tail() (issue #1260 review): redacts before
    truncating, and joins the tail into a single line."""

    def test_no_tail_when_output_empty(self) -> None:
        from sova.core.steps.develop import _with_check_output_tail

        assert _with_check_output_tail("reason", "") == "reason"

    def test_appends_single_line_tail(self) -> None:
        from sova.core.steps.develop import _with_check_output_tail

        result = _with_check_output_tail("reason", "line one\nline two\nline three")

        assert result == "reason\n\nLast check output (tail): line one | line two | line three"

    def test_redacts_secret_before_truncating(self) -> None:
        """A secret must not survive truncation by being sliced in half at
        the boundary: redaction has to run on the full text first."""
        from sova.core.steps.develop import _CHECK_OUTPUT_TAIL_CHARS, _with_check_output_tail

        padding = "x" * (_CHECK_OUTPUT_TAIL_CHARS - 10)
        secret_line = "AKIAABCDEFGHIJKLMNOP"
        check_output = f"{padding}\napi_key=sk-abcdefghijklmnopqrstuvwxyz1234\n{secret_line}"

        result = _with_check_output_tail("reason", check_output)

        assert "sk-abcdefghijklmnopqrstuvwxyz1234" not in result
        assert "AKIAABCDEFGHIJKLMNOP" not in result
        assert "REDACTED" in result


class TestCheckTimeoutForRemaining:
    """_check_timeout_for_remaining() (issue #1260 review): a check
    invocation's own timeout must not exceed what's actually left of the
    step's deadline, so an overrunning check ends as a diagnosable timeout
    rather than the outer step_hard_timeout."""

    def test_unbounded_when_step_time_remaining_unknown(self, mock_ctx) -> None:
        from sova.core.steps.develop import _check_timeout_for_remaining

        mock_ctx.step_time_remaining = None

        assert _check_timeout_for_remaining(mock_ctx, 300) == 300

    def test_unbounded_when_deadline_is_runaway(self, mock_ctx) -> None:
        from sova.core.steps.develop import _check_timeout_for_remaining

        mock_ctx.step_time_remaining = 50
        mock_ctx.step_deadline_is_runaway = True

        assert _check_timeout_for_remaining(mock_ctx, 300) == 300

    def test_bounded_by_remaining_minus_margin(self, mock_ctx) -> None:
        from sova.core.steps.develop import _check_timeout_for_remaining

        mock_ctx.step_time_remaining = 50

        assert _check_timeout_for_remaining(mock_ctx, 300) == 45

    def test_never_below_one_second(self, mock_ctx) -> None:
        from sova.core.steps.develop import _check_timeout_for_remaining

        mock_ctx.step_time_remaining = 2

        assert _check_timeout_for_remaining(mock_ctx, 300) == 1

    def test_configured_timeout_wins_when_remaining_is_ample(self, mock_ctx) -> None:
        from sova.core.steps.develop import _check_timeout_for_remaining

        mock_ctx.step_time_remaining = 10_000

        assert _check_timeout_for_remaining(mock_ctx, 300) == 300


class TestInitialDevelopTimeout:
    """_initial_develop_timeout() (issue #1064): the initial /develop call leaves
    one worst-case fix cycle of the step's deadline, so an overlong call ends as
    an attributable LLMTimeoutError instead of step_hard_timeout."""

    @pytest.fixture(autouse=True)
    def _check_cmd(self, mock_ctx) -> None:
        """A configured check command, so the inner loop has a fix cycle to reserve for."""
        mock_ctx.config.check_cmd = "make check"

    @pytest.mark.parametrize(
        ("tier_attr", "expected"),
        [
            # 2400 - (600 + 600 + 60) - 5
            ("step_timeout_normal", 1135),
            # min(2400, 3600 - 1265): the 1200s tier gap alone is under one cycle
            ("step_timeout_complex", 2335),
        ],
    )
    def test_reserves_one_worst_case_cycle_at_defaults(self, mock_ctx, tier_attr: str, expected: int) -> None:
        from sova.core.steps.develop import _initial_develop_timeout, _worst_case_cycle_seconds

        mock_ctx.config.develop = DevelopConfig()
        step_deadline = getattr(mock_ctx.config.develop, tier_attr)
        mock_ctx.step_time_remaining = float(step_deadline)

        timeout = _initial_develop_timeout(mock_ctx)

        assert timeout == expected
        assert step_deadline - timeout >= _worst_case_cycle_seconds(mock_ctx.config.develop)

    @pytest.mark.parametrize(
        ("step_timeout", "remaining", "expected"),
        [
            (2400, 1200.0, 600),  # floor wins over the reserve
            (2400, -30.0, 600),  # slow setup overran the deadline
            (300, 1200.0, 300),  # operator's ceiling wins over the floor
        ],
    )
    def test_floor_and_ceiling(self, mock_ctx, step_timeout: int, remaining: float, expected: int) -> None:
        from sova.core.steps.develop import _initial_develop_timeout

        mock_ctx.config.develop = DevelopConfig(step_timeout=step_timeout)
        mock_ctx.step_time_remaining = remaining

        assert _initial_develop_timeout(mock_ctx) == expected

    @pytest.mark.parametrize(("remaining", "runaway"), [(None, False), (700.0, True)])
    def test_keeps_step_timeout_without_engine_deadline_or_when_runaway(
        self, mock_ctx, remaining: float | None, runaway: bool
    ) -> None:
        from sova.core.steps.develop import _initial_develop_timeout

        mock_ctx.config.develop = DevelopConfig()
        mock_ctx.step_time_remaining = remaining
        mock_ctx.step_deadline_is_runaway = runaway

        assert _initial_develop_timeout(mock_ctx) == 2400

    def test_keeps_step_timeout_when_fix_cycles_are_disabled(self, mock_ctx) -> None:
        """With max_fix_cycles=0 the loop runs no cycle, so nothing is reserved for one."""
        from sova.core.steps.develop import _initial_develop_timeout

        mock_ctx.config.develop = DevelopConfig(max_fix_cycles=0)
        mock_ctx.step_time_remaining = 2400.0

        assert _initial_develop_timeout(mock_ctx) == 2400

    def test_keeps_step_timeout_without_a_check_command(self, mock_ctx) -> None:
        """With no check command (none configured, no Makefile) the inner loop runs no cycle either."""
        from sova.core.steps.develop import _initial_develop_timeout

        mock_ctx.config.check_cmd = ""
        mock_ctx.config.develop = DevelopConfig()
        mock_ctx.step_time_remaining = 2400.0

        assert _initial_develop_timeout(mock_ctx) == 2400

    def test_reserves_a_cycle_for_the_makefile_fallback_check(self, mock_ctx, tmp_path) -> None:
        """No configured check command, but a Makefile: the loop runs `make check`, so the cycle is reserved."""
        from sova.core.steps.develop import _initial_develop_timeout

        (tmp_path / "Makefile").write_text("check:\n\ttrue\n", encoding="utf-8")
        mock_ctx.config.check_cmd = ""
        mock_ctx.config.develop = DevelopConfig()
        mock_ctx.step_time_remaining = 2400.0

        assert _initial_develop_timeout(mock_ctx) == 1135

    @pytest.mark.parametrize(("measured", "expected"), [(None, 1260.0), (2.0, 670.0), (90.0, 750.0), (5000.0, 1260.0)])
    def test_worst_case_cycle_sizes_check_reserve_from_measurement(
        self, measured: float | None, expected: float
    ) -> None:
        from sova.core.steps.develop import _worst_case_cycle_seconds

        assert _worst_case_cycle_seconds(DevelopConfig(), measured) == expected

    @pytest.mark.asyncio
    async def test_long_initial_call_fails_as_attributable_develop_error(self, mock_ctx) -> None:
        mock_ctx.config.develop = DevelopConfig()
        mock_ctx.step_time_remaining = 2400.0
        step = DevelopStep()

        with (
            patch(
                "sova.core.steps.develop.dispatch_command",
                side_effect=LLMTimeoutError("Command timed out after 1135s"),
            ) as mock_dispatch,
            patch(
                "sova.core.steps.develop.preserve_step_partial_work", new=AsyncMock(return_value=True)
            ) as mock_preserve,
        ):
            result = await step.execute(mock_ctx)

        assert mock_dispatch.call_args.kwargs["timeout"] == 1135
        assert not result.success
        assert result.summary == "Development failed"
        assert result.error == "develop_llm_timeout (budget 1135s): Command timed out after 1135s"
        # The call ended inside the step, before the engine's outer timeout, so the step commits its partial work.
        mock_preserve.assert_awaited_once_with(mock_ctx, "develop")
        assert result.partial_work is True

    @pytest.mark.asyncio
    async def test_failed_partial_work_commit_keeps_the_timeout_marker(self, mock_ctx) -> None:
        """A raising preserve call must not replace the attributable develop_llm_timeout error."""
        mock_ctx.config.develop = DevelopConfig()
        mock_ctx.step_time_remaining = 2400.0

        with (
            patch(
                "sova.core.steps.develop.dispatch_command",
                side_effect=LLMTimeoutError("Command timed out after 1135s"),
            ),
            patch(
                "sova.core.steps.develop.preserve_step_partial_work",
                new=AsyncMock(side_effect=OSError("index.lock exists")),
            ),
        ):
            result = await DevelopStep().execute(mock_ctx)

        assert not result.success
        assert result.error == "develop_llm_timeout (budget 1135s): Command timed out after 1135s"
        assert result.partial_work is False

    @pytest.mark.asyncio
    async def test_partial_work_commit_is_left_to_the_engine_near_the_outer_deadline(self, mock_ctx) -> None:
        """With only a sliver of step time left, the engine's outer timeout commits instead of the step."""
        from sova.core.steps.develop import _MIN_PARTIAL_WORK_COMMIT_WINDOW_SECONDS

        mock_ctx.config.develop = DevelopConfig()
        # Just above the floor: the initial call is budgeted 600s and outlives what remains of the step.
        mock_ctx.step_time_remaining = float(_MIN_PARTIAL_WORK_COMMIT_WINDOW_SECONDS - 1)

        with (
            patch("sova.core.steps.develop.dispatch_command", side_effect=LLMTimeoutError("timed out")),
            patch(
                "sova.core.steps.develop.preserve_step_partial_work", new=AsyncMock(return_value=True)
            ) as mock_preserve,
        ):
            result = await DevelopStep().execute(mock_ctx)

        mock_preserve.assert_not_awaited()
        assert not result.success
        assert result.error.startswith("develop_llm_timeout (budget")

    @pytest.mark.asyncio
    async def test_blocked_partial_work_is_reported_in_the_summary(self, mock_ctx) -> None:
        """A skipped partial-work commit is named in the summary, as the engine's outer timeout does."""
        mock_ctx.config.develop = DevelopConfig()
        mock_ctx.step_time_remaining = 2400.0
        mock_ctx.partial_work_blocked = "Rearrange restore failed"

        with (
            patch("sova.core.steps.develop.dispatch_command", side_effect=LLMTimeoutError("timed out")),
            patch("sova.core.steps.develop.preserve_step_partial_work", new=AsyncMock(return_value=False)),
        ):
            result = await DevelopStep().execute(mock_ctx)

        assert result.summary == "Development failed. Partial work was not committed: Rearrange restore failed"
        assert result.partial_work is False

    @pytest.mark.asyncio
    async def test_timeout_after_the_initial_call_is_not_treated_as_initial_call_timeout(self, mock_ctx) -> None:
        """Only the initial dispatch's timeout commits partial work; one escaping the check loop stays plain."""
        mock_ctx.config.develop = DevelopConfig()
        mock_ctx.step_time_remaining = 2400.0

        with (
            patch(
                "sova.core.steps.develop.dispatch_command",
                return_value=MockLLMResult(text="done", cost_usd=Decimal("0.60"), session_id="s"),
            ),
            patch("sova.core.steps.develop._append_implementation_notes", new=AsyncMock()),
            patch.object(DevelopStep, "_run_inner_check_loop", side_effect=LLMTimeoutError("fix call timed out")),
            patch("sova.core.steps.develop.preserve_step_partial_work", new=AsyncMock()) as mock_preserve,
        ):
            result = await DevelopStep().execute(mock_ctx)

        assert not result.success
        assert result.error == "fix call timed out"
        assert result.partial_work is False
        mock_preserve.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_other_initial_call_failure_does_not_commit_partial_work(self, mock_ctx) -> None:
        """Only a timeout preserves partial work: any other LLM failure keeps the plain failed result."""
        mock_ctx.config.develop = DevelopConfig()
        mock_ctx.step_time_remaining = 2400.0

        with (
            patch("sova.core.steps.develop.dispatch_command", side_effect=RuntimeError("runtime crashed")),
            patch("sova.core.steps.develop.preserve_step_partial_work", new=AsyncMock()) as mock_preserve,
        ):
            result = await DevelopStep().execute(mock_ctx)

        assert not result.success
        assert result.error == "runtime crashed"
        assert result.partial_work is False
        mock_preserve.assert_not_awaited()


class TestDevelopStepTimeout:
    """Tests for develop-specific step timeout.

    _step_timeout() dispatches on step_timeout_normal/step_timeout_complex,
    not the legacy step_timeout field (kept for backward compatibility but
    no longer read by this method).
    """

    @pytest.mark.asyncio
    async def test_develop_uses_custom_timeout(self, mock_ctx, mock_config):
        """Develop step should use develop.step_timeout_normal at normal tier."""
        mock_config.develop.step_timeout_normal = 1200
        mock_config.agent.step_timeout_normal = 1800
        engine = WorkflowEngine(steps=[], ctx=mock_ctx)

        assert engine._step_timeout("develop") == 1200
        assert engine._step_timeout("other_step") == 1800
        assert engine._step_timeout("monitor_ci") == 1620

    @pytest.mark.asyncio
    async def test_develop_timeout_not_capped_at_agent_timeout(self, mock_ctx, mock_config):
        """develop.step_timeout_normal above agent.step_timeout_normal must be honoured.

        This deliberately reverses the original fail-fast clamp: capping
        develop at agent.step_timeout meant a project that raised
        develop.step_timeout to 3000 still had its develop steps killed at
        1800s, with nothing reporting that the configured value had been
        discarded. The global ceiling is runaway.max_run_wall_clock_seconds
        (applied by _effective_step_timeout), not agent.step_timeout.
        """
        mock_config.develop.step_timeout_normal = 2400
        mock_config.agent.step_timeout_normal = 1800
        engine = WorkflowEngine(steps=[], ctx=mock_ctx)

        assert engine._step_timeout("develop") == 2400


class TestInnerCheckLoopTimeControl:
    """Tests for inner check loop time controls."""

    @pytest.fixture(autouse=True)
    def _no_edited_tests(self) -> Iterator[None]:
        """The project directory is no git repository, so git could not name the edited tests."""
        with patch.object(DevelopStep, "_uncommitted_tests", new=AsyncMock(return_value=frozenset())):
            yield

    @pytest.mark.asyncio
    async def test_max_fix_time_exceeded(self, mock_ctx, tmp_path):
        """Inner check loop should abort when max_fix_time is exceeded."""
        step = DevelopStep()

        (tmp_path / "Makefile").write_text("check:\n\tfalse\n")
        mock_ctx.config.check_cmd = "make check"

        with (
            patch("sova.core.steps.develop.dispatch_command") as mock_invoke_cmd,
            patch("sova.core.steps.develop.dispatch_prompt") as mock_invoke_fix,
            patch("sova.core.steps.develop.run") as mock_run,
            # loop_start_time=0, check_start=5, check_end=7 (measured duration=2), then
            # the budget check's own elapsed computation at 650 (>= max_fix_time=600).
            patch("sova.core.steps.develop.time", Mock(monotonic=Mock(side_effect=[0, 5, 7, 650]))),
        ):
            mock_invoke_cmd.return_value = MockLLMResult(
                text="done",
                cost_usd=Decimal("0.60"),
                input_tokens=500,
                output_tokens=500,
                session_id="test-session",
            )

            # Mock run for multiple calls: command -v check, actual check runs
            mock_run.side_effect = [
                ShellResult(returncode=0, stdout="/usr/bin/make", stderr=""),  # command -v
                ShellResult(returncode=1, stdout="", stderr="check failed"),  # initial check
            ]

            result = await step.execute(mock_ctx)

            assert not result.success
            assert "time budget exceeded" in result.error
            assert mock_invoke_fix.call_count == 0, "Time gate should prevent LLM fix invocation"

    @pytest.mark.asyncio
    async def test_duplicate_failure_detection(self, mock_ctx, tmp_path):
        """Inner check loop should abort when duplicate failures are detected."""
        step = DevelopStep()

        (tmp_path / "Makefile").write_text("check:\n\tfalse\n")
        mock_ctx.config.check_cmd = "make check"

        check_call_count = 0
        fix_attempt_count = 0

        async def mock_run_check(*args, **kwargs):
            nonlocal check_call_count
            check_call_count += 1
            # Handle sh -c "command -v make"
            if len(args) >= 3 and args[0] == "sh" and args[1] == "-c" and "command -v" in args[2]:
                return ShellResult(returncode=0, stdout="/usr/bin/make", stderr="")
            # Handle sh -c "make check" - this should fail
            if len(args) >= 3 and args[0] == "sh" and args[1] == "-c" and "make check" in args[2]:
                return ShellResult(returncode=1, stdout="", stderr="same error every time")
            # git diff --stat HEAD after fix attempts shows changes
            if args and len(args) >= 3 and args[0] == "git" and args[1] == "diff" and fix_attempt_count > 0:
                return ShellResult(returncode=0, stdout="file.py | 1 +\n", stderr="")
            # Other git commands for change detection
            if args and ("git" in args[0] or (len(args) > 1 and args[0] == "git")):
                return ShellResult(returncode=0, stdout="", stderr="")
            # Default failure
            return ShellResult(returncode=1, stdout="", stderr="same error every time")

        def track_fix_attempts(*args, **kwargs):
            nonlocal fix_attempt_count
            fix_attempt_count += 1
            return MockLLMResult(
                text="attempted fix",
                cost_usd=Decimal("0.05"),
                input_tokens=25,
                output_tokens=25,
                session_id="test-session",
            )

        with (
            patch("sova.core.steps.develop.dispatch_command") as mock_invoke_cmd,
            patch("sova.core.steps.develop.dispatch_prompt", side_effect=track_fix_attempts),
            patch("sova.core.steps.develop.run", side_effect=mock_run_check),
        ):
            mock_invoke_cmd.return_value = MockLLMResult(
                text="done",
                cost_usd=Decimal("0.60"),
                input_tokens=50,
                output_tokens=50,
                session_id="test-session",
            )

            result = await step.execute(mock_ctx)

            assert not result.success
            assert "duplicate failure" in result.error

    @pytest.mark.asyncio
    async def test_fix_timeout_applied(self, mock_ctx, tmp_path):
        """Fix LLM invocations should use fix_timeout."""
        step = DevelopStep()

        (tmp_path / "Makefile").write_text("check:\n\tfalse\n")
        mock_ctx.config.check_cmd = "make check"

        async def mock_run_func(*args, **kwargs):
            # Handle sh -c "command -v make"
            if len(args) >= 3 and args[0] == "sh" and args[1] == "-c" and "command -v" in args[2]:
                return ShellResult(returncode=0, stdout="/usr/bin/make", stderr="")
            # Handle initial check run
            if len(args) >= 3 and args[0] == "sh" and args[1] == "-c" and "make check" in args[2]:
                # First check fails, second check succeeds
                if not hasattr(mock_run_func, "check_count"):
                    mock_run_func.check_count = 0
                mock_run_func.check_count += 1
                if mock_run_func.check_count == 1:
                    return ShellResult(returncode=1, stdout="", stderr="error")
                else:
                    return ShellResult(returncode=0, stdout="", stderr="")
            # git diff after fix shows changes
            if args and len(args) >= 3 and args[0] == "git" and args[1] == "diff" and args[2] == "--stat":
                return ShellResult(returncode=0, stdout="1 file changed", stderr="")
            # Other git commands
            if args and len(args) > 0 and args[0] == "git":
                return ShellResult(returncode=0, stdout="", stderr="")
            # Default
            return ShellResult(returncode=0, stdout="", stderr="")

        with (
            patch("sova.core.steps.develop.dispatch_command") as mock_invoke_cmd,
            patch("sova.core.steps.develop.dispatch_prompt") as mock_invoke,
            patch("sova.core.steps.develop.run", side_effect=mock_run_func),
        ):
            mock_invoke_cmd.return_value = MockLLMResult(
                text="done",
                cost_usd=Decimal("0.60"),
                input_tokens=500,
                output_tokens=500,
                session_id="test-session",
            )

            mock_invoke.return_value = MockLLMResult(
                text="fixed",
                cost_usd=Decimal("0.05"),
                input_tokens=25,
                output_tokens=25,
                session_id="test-session",
            )

            await step.execute(mock_ctx)

            assert mock_invoke.call_count == 1
            assert mock_invoke.call_args.kwargs["timeout"] == 180

    @pytest.mark.asyncio
    async def test_fix_llm_timeout_produces_distinct_marker(self, mock_ctx, tmp_path):
        """A fix-loop LLM timeout must be tagged distinctly from a generic fix-LLM
        failure and from the unrelated step_hard_timeout string (issue #977)."""
        step = DevelopStep()

        (tmp_path / "Makefile").write_text("check:\n\tfalse\n")
        mock_ctx.config.check_cmd = "make check"

        async def mock_run_func(*args, **kwargs):
            if len(args) >= 3 and args[0] == "sh" and args[1] == "-c" and "command -v" in args[2]:
                return ShellResult(returncode=0, stdout="/usr/bin/make", stderr="")
            if len(args) >= 3 and args[0] == "sh" and args[1] == "-c" and "make check" in args[2]:
                return ShellResult(returncode=1, stdout="", stderr="error")
            return ShellResult(returncode=0, stdout="", stderr="")

        with (
            patch("sova.core.steps.develop.dispatch_command") as mock_invoke_cmd,
            patch(
                "sova.core.steps.develop.dispatch_prompt",
                side_effect=LLMTimeoutError("Command timed out after 180s"),
            ),
            patch("sova.core.steps.develop.run", side_effect=mock_run_func),
        ):
            mock_invoke_cmd.return_value = MockLLMResult(
                text="done",
                cost_usd=Decimal("0.60"),
                input_tokens=500,
                output_tokens=500,
                session_id="test-session",
            )

            result = await step.execute(mock_ctx)

        assert not result.success
        assert result.error.startswith("fix_llm_timeout on cycle 1:")
        assert result.error != "step_hard_timeout"
        assert "check fix LLM failed" not in result.error

    @pytest.mark.asyncio
    async def test_fix_llm_generic_failure_produces_generic_marker(self, mock_ctx, tmp_path):
        """A non-timeout fix-LLM RuntimeError gets the generic marker, not the timeout one."""
        step = DevelopStep()

        (tmp_path / "Makefile").write_text("check:\n\tfalse\n")
        mock_ctx.config.check_cmd = "make check"

        async def mock_run_func(*args, **kwargs):
            if len(args) >= 3 and args[0] == "sh" and args[1] == "-c" and "command -v" in args[2]:
                return ShellResult(returncode=0, stdout="/usr/bin/make", stderr="")
            if len(args) >= 3 and args[0] == "sh" and args[1] == "-c" and "make check" in args[2]:
                return ShellResult(returncode=1, stdout="", stderr="error")
            return ShellResult(returncode=0, stdout="", stderr="")

        with (
            patch("sova.core.steps.develop.dispatch_command") as mock_invoke_cmd,
            patch("sova.core.steps.develop.dispatch_prompt", side_effect=RuntimeError("model unavailable")),
            patch("sova.core.steps.develop.run", side_effect=mock_run_func),
        ):
            mock_invoke_cmd.return_value = MockLLMResult(
                text="done",
                cost_usd=Decimal("0.60"),
                input_tokens=500,
                output_tokens=500,
                session_id="test-session",
            )

            result = await step.execute(mock_ctx)

        assert not result.success
        assert result.error.startswith("fix_llm_failed on cycle 1:")
        assert "fix_llm_timeout" not in result.error

    def test_check_loop_budget_stops_when_step_deadline_insufficient(self, mock_ctx):
        """A worst-case cycle (check_timeout + fix_timeout) that cannot fit inside
        the step's own remaining deadline must stop the loop before it starts,
        rather than being hard-killed mid-cycle by the outer step timeout."""
        step = DevelopStep()
        # develop.check_timeout=300 + develop.fix_timeout=180 + a fixed
        # overhead buffer = 540s worst case; 100s remaining cannot fit
        # another cycle.
        mock_ctx.step_time_remaining = 100

        result = step._check_loop_budget(mock_ctx, loop_start_time=time.monotonic(), max_fix_time=600, cycle=1)

        assert result is not None
        assert "step deadline approaching" in result

    def test_check_loop_budget_skips_bailout_when_runaway_capped(self, mock_ctx):
        """When the step's remaining deadline was capped by the run-wide runaway
        wall-clock guard (not the step's own configured timeout), the loop must
        NOT preemptively bail out with a plain failed result: doing so would
        return a StepResult with runaway_triggered unset, routing the failure
        through the generic FAILED path instead of WorkflowEngine's resumable
        PAUSED/"runaway" path. Letting the outer asyncio.timeout fire instead
        preserves that classification (issue #977)."""
        step = DevelopStep()
        mock_ctx.step_time_remaining = 100  # insufficient for a worst-case cycle
        mock_ctx.step_deadline_is_runaway = True

        result = step._check_loop_budget(mock_ctx, loop_start_time=time.monotonic(), max_fix_time=600, cycle=1)

        assert result is None

    def test_check_loop_budget_continues_when_step_deadline_ample(self, mock_ctx):
        """A step with plenty of remaining deadline must not be short-circuited."""
        step = DevelopStep()
        mock_ctx.step_time_remaining = 900  # comfortably above the 540s worst case

        result = step._check_loop_budget(mock_ctx, loop_start_time=time.monotonic(), max_fix_time=600, cycle=1)

        assert result is None

    def test_check_loop_budget_unconstrained_when_step_deadline_unknown(self, mock_ctx):
        """No WorkflowEngine driving the context (step_time_remaining=None) must not
        constrain the loop; only max_fix_time and budget still apply."""
        step = DevelopStep()
        mock_ctx.step_time_remaining = None

        result = step._check_loop_budget(mock_ctx, loop_start_time=time.monotonic(), max_fix_time=600, cycle=1)

        assert result is None

    def test_check_loop_budget_uses_full_check_timeout_when_duration_unmeasured(self, mock_ctx):
        """With no measured_check_duration (e.g. a direct unit-test call), the
        reserve falls back to the full check_timeout=300, so 250s remaining
        (below the 540s worst case) is insufficient."""
        step = DevelopStep()
        mock_ctx.step_time_remaining = 250

        result = step._check_loop_budget(mock_ctx, loop_start_time=time.monotonic(), max_fix_time=600, cycle=1)

        assert result is not None
        assert "step deadline approaching" in result

    def test_check_loop_budget_sized_from_fast_measured_check_duration(self, mock_ctx):
        """Issue #1260: a pathologically fast failing check (e.g. a syntax error
        caught in 2s) must size the reserve from that measurement, not the full
        check_timeout=300, making a cycle reachable within 260s remaining
        (comfortably clear of the floored 250s worst case, not an exact tie)
        that the unmeasured case above rejects."""
        step = DevelopStep()
        mock_ctx.step_time_remaining = 260

        result = step._check_loop_budget(
            mock_ctx,
            loop_start_time=time.monotonic(),
            max_fix_time=600,
            cycle=1,
            measured_check_duration=2.0,
        )

        assert result is None

    def test_check_loop_budget_floor_rejects_cycle_measured_alone_would_admit(self, mock_ctx):
        """Issue #1260 review: the _MIN_CHECK_RESERVE_SECONDS=10 floor must
        actually bind, not just happen to agree with an exact-boundary test.
        With the raw 2.0s measurement alone the worst case would be 2+180+60=242,
        which 245s remaining clears; the 10s floor raises it to 250, which
        245s does not."""
        step = DevelopStep()
        mock_ctx.step_time_remaining = 245

        result = step._check_loop_budget(
            mock_ctx,
            loop_start_time=time.monotonic(),
            max_fix_time=600,
            cycle=1,
            measured_check_duration=2.0,
        )

        assert result is not None
        assert "step deadline approaching" in result

    def test_check_loop_budget_caps_measured_duration_at_check_timeout(self, mock_ctx):
        """A measured duration above check_timeout (e.g. from a slower prior
        run) must not inflate the reserve past the configured ceiling."""
        step = DevelopStep()
        mock_ctx.step_time_remaining = 250

        result = step._check_loop_budget(
            mock_ctx,
            loop_start_time=time.monotonic(),
            max_fix_time=600,
            cycle=1,
            measured_check_duration=10_000.0,
        )

        assert result is not None
        assert "step deadline approaching" in result

    @pytest.mark.asyncio
    async def test_step_deadline_insufficient_stops_loop_before_first_cycle(self, mock_ctx, tmp_path):
        """End-to-end: when the step's remaining deadline cannot fit a worst-case
        cycle, the loop must exit before invoking the fix LLM at all, leaving
        the step's remaining budget available for later pipeline steps."""
        step = DevelopStep()

        (tmp_path / "Makefile").write_text("check:\n\tfalse\n")
        mock_ctx.config.check_cmd = "make check"
        mock_ctx.step_time_remaining = 100

        async def mock_run_func(*args, **kwargs):
            if len(args) >= 3 and args[0] == "sh" and args[1] == "-c" and "command -v" in args[2]:
                return ShellResult(returncode=0, stdout="/usr/bin/make", stderr="")
            if len(args) >= 3 and args[0] == "sh" and args[1] == "-c" and "make check" in args[2]:
                return ShellResult(returncode=1, stdout="", stderr="error")
            return ShellResult(returncode=0, stdout="", stderr="")

        with (
            patch("sova.core.steps.develop.dispatch_command") as mock_invoke_cmd,
            patch("sova.core.steps.develop.dispatch_prompt") as mock_invoke_fix,
            patch("sova.core.steps.develop.run", side_effect=mock_run_func),
        ):
            mock_invoke_cmd.return_value = MockLLMResult(
                text="done",
                cost_usd=Decimal("0.60"),
                input_tokens=500,
                output_tokens=500,
                session_id="test-session",
            )

            result = await step.execute(mock_ctx)

        assert not result.success
        assert "step deadline approaching" in result.error
        assert mock_invoke_fix.call_count == 0, "No fix cycle should start when it cannot fit the step deadline"


class TestEarlyNoChangeDetection:
    """Tests for early no-change detection."""

    @pytest.mark.asyncio
    async def test_low_cost_no_change_aborts(self, mock_ctx, tmp_path):
        """Develop step should abort when cost is low and no changes were produced."""
        step = DevelopStep()

        with (
            patch("sova.core.steps.develop.dispatch_command") as mock_invoke,
            patch("sova.core.steps.develop.run") as mock_run,
        ):
            mock_invoke.return_value = MockLLMResult(
                text="done",
                cost_usd=Decimal("0.30"),
                input_tokens=50,
                output_tokens=50,
                session_id="test-session",
            )

            mock_run.return_value = ShellResult(
                returncode=0,
                stdout="",
                stderr="",
            )

            result = await step.execute(mock_ctx)

            assert not result.success
            assert "$0.50 threshold" in result.error

    @pytest.mark.asyncio
    async def test_low_cost_with_changes_continues(self, mock_ctx, tmp_path):
        """Develop step should continue when cost is low but changes were produced."""
        step = DevelopStep()

        with (
            patch("sova.core.steps.develop.dispatch_command") as mock_invoke,
            patch("sova.core.steps.develop.run") as mock_run,
        ):
            mock_invoke.return_value = MockLLMResult(
                text="done",
                cost_usd=Decimal("0.30"),
                input_tokens=50,
                output_tokens=50,
                session_id="test-session",
            )

            mock_run.return_value = ShellResult(
                returncode=0,
                stdout="1 file changed, 10 insertions(+)",
                stderr="",
            )

            result = await step.execute(mock_ctx)

            assert result.success or "$0.50" not in (result.error or "")
