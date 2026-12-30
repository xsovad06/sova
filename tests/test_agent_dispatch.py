"""Tests for sova.core.agent_dispatch: the LLMProvider/AgentRuntime dispatch boundary."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import subprocess
from collections.abc import AsyncIterator
from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from structlog.testing import capture_logs

from sova.config.models import AgentConfig, LLMConfig, ProjectConfig, RolesConfig
from sova.core.agent_dispatch import (
    AgentRuntimeUnavailableError,
    dispatch_command,
    dispatch_prompt,
    dispatch_runtime_prompt,
)
from sova.core.context import ExecutionContext
from sova.core.render import render_generated_files
from sova.core.steps.base import BaseStep, GateCheckResult, StepResult
from sova.ipc.runtime import RUN_RUNTIME_MODEL_OVERRIDE_ENV, AgentRuntime, ClaudeCodeRuntime
from sova.llm.errors import (
    BillingError,
    ConfigurationError,
    LLMInvocationError,
    LLMTimeoutError,
    RateLimitError,
    SandboxUnavailableError,
    resolve_error_category,
)
from sova.llm.models import CostSource, LLMResult, StreamEvent, StreamUsage, compute_model_cost
from sova.utils.check_turn import CHECK_TURN_OWNER_ENV_KEY, CHECK_WAIT_DIR_ENV_KEY, TurnOwner, announced_wait
from sova.utils.shell import ShellResult
from tests.process_fakes import EditingAgentRuntime, git, init_git_project


class _TextOnlyStep(BaseStep):
    name = "text_only"
    requires_tools = False

    async def execute(self, ctx: ExecutionContext) -> StepResult:
        raise NotImplementedError

    async def validate_output(self, ctx: ExecutionContext) -> GateCheckResult:
        return GateCheckResult(passed=True)


class _ToolStep(BaseStep):
    name = "tool_step"
    requires_tools = True

    async def execute(self, ctx: ExecutionContext) -> StepResult:
        raise NotImplementedError

    async def validate_output(self, ctx: ExecutionContext) -> GateCheckResult:
        return GateCheckResult(passed=True)


class _StubProcess:
    """Minimal AgentProcess double giving dispatch_command full control over the run."""

    def __init__(
        self,
        *,
        stdout: list[str] | None = None,
        stderr: list[str] | None = None,
        exit_code: int = 0,
        hang: bool = False,
    ) -> None:
        self._stdout = stdout or []
        self._stderr = stderr or []
        self._exit_code = exit_code
        self._hang = hang
        self._stopped = asyncio.Event()
        self.stop_calls: list[dict] = []
        self.returncode: int | None = None

    async def stdout_lines(self) -> AsyncIterator[str]:
        for line in self._stdout:
            yield line

    async def stderr_lines(self) -> AsyncIterator[str]:
        for line in self._stderr:
            yield line

    async def wait(self) -> int:
        if self._hang:
            await self._stopped.wait()
        self.returncode = self._exit_code
        return self._exit_code

    async def stop(self, timeout: float = 10.0, *, cause: str = "", requester: str = "") -> None:
        self.stop_calls.append({"cause": cause, "requester": requester})
        self._hang = False
        self._stopped.set()
        self.returncode = self._exit_code


class _StubRuntime(AgentRuntime):
    """AgentRuntime double that returns a terminal 'result' StreamEvent for a fixed marker line."""

    def __init__(self, process: _StubProcess, *, available: bool = True, detail: str = "ok") -> None:
        super().__init__()
        self._process = process
        self._available = available
        self._detail = detail
        self.spawn_calls: list[dict] = []

    @property
    def name(self) -> str:
        return "stub"

    async def spawn(self, prompt, cwd, **kwargs):  # noqa: ANN001, ANN003 (test double)
        self.spawn_calls.append({"prompt": prompt, "cwd": cwd, **kwargs})
        return self._process

    def parse_output(self, line: str) -> StreamEvent | None:
        if line == "__RESULT__":
            return StreamEvent(type="result", text="done", result=LLMResult(text="done", model="stub-model"))
        if not line.strip():
            return None
        return StreamEvent(type="content", text=line)

    async def check_available(self) -> tuple[bool, str]:
        return self._available, self._detail


class _CappingRuntime(_StubRuntime):
    """Runtime that enforces ``max_budget_usd`` itself, like ClaudeCodeRuntime."""

    @property
    def enforces_budget_cap(self) -> bool:
        return True


class _FlakyModelRuntime(_StubRuntime):
    """Runtime that fails a named model with a fallback-eligible error."""

    def __init__(self, process: _StubProcess, *, failing_model: str) -> None:
        super().__init__(process)
        self._failing_model = failing_model

    async def spawn(self, prompt, cwd, **kwargs):  # noqa: ANN001, ANN003 (test double)
        await super().spawn(prompt, cwd, **kwargs)
        if kwargs.get("model") == self._failing_model:
            raise RateLimitError("rate limit exceeded, try again later")
        return self._process


def _config_with_fallbacks(*fallbacks: str) -> ProjectConfig:
    # resolve_tier_aliases=False keeps these opaque example model names out of
    # the tier-alias resolution these tests are not about (see #1033).
    return ProjectConfig(
        llm=LLMConfig(resolve_tier_aliases=False),
        agent=AgentConfig(model="primary", fallback_models=list(fallbacks)),
    )


def _write_command(tmp_path: Path, name: str, body: str) -> None:
    cmd_dir = tmp_path / ".claude" / "commands"
    cmd_dir.mkdir(parents=True, exist_ok=True)
    (cmd_dir / f"{name}.md").write_text(f"---\nname: {name}\ndescription: test\n---\n{body}\n", encoding="utf-8")


def _stub_preflight(model: str | None = None, timeout: float | None = None):
    """Patch the shared pre-flight so a test asserts on dispatch, not on config.

    ``prepare_invocation()`` resolves the model through ``llm.routing`` and
    ``llm.model_aliases`` against whatever config the cwd resolves to, which
    is the repo's own when a tmp_path has none. Stubbing it keeps these tests
    about the dispatch boundary.
    """
    return patch(
        "sova.core.agent_dispatch.client.prepare_invocation",
        new_callable=AsyncMock,
        return_value=(None, model, timeout),
    )


class TestDispatchToolStep:
    async def test_fails_fast_when_runtime_unavailable_no_fallback(self, tmp_path: Path) -> None:
        step = _ToolStep()
        unavailable_runtime = _StubRuntime(_StubProcess(), available=False, detail="codex CLI not found")
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=unavailable_runtime),
            patch("sova.core.agent_dispatch.client.invoke_command", new_callable=AsyncMock) as mock_invoke,
        ):
            with pytest.raises(AgentRuntimeUnavailableError, match="codex CLI not found"):
                await dispatch_command(step, "/develop", args="42", cwd=str(tmp_path / "project"))
        mock_invoke.assert_not_called()

    async def test_multiple_terminal_results_accumulate_usage(self, tmp_path: Path) -> None:
        """A spawn that runs several turns (Codex or Claude Code) reports each turn's own
        token usage, not a thread-cumulative total, so two terminal 'result' events in
        one spawn's stdout must sum rather than let the later one drop the earlier
        turn's spend (issue #1128 review)."""
        _write_command(tmp_path, "develop", "Do the thing for issue")
        step = _ToolStep()

        class _MultiTurnRuntime(_StubRuntime):
            def parse_output(self, line: str) -> StreamEvent | None:
                if line == "__TURN_ONE__":
                    return StreamEvent(
                        type="result",
                        text="turn one",
                        result=LLMResult(text="turn one", model="stub-model", input_tokens=10, output_tokens=5),
                    )
                if line == "__TURN_TWO__":
                    return StreamEvent(
                        type="result",
                        text="turn two",
                        result=LLMResult(text="turn two", model="stub-model", input_tokens=7, output_tokens=3),
                    )
                return None

        process = _StubProcess(stdout=["__TURN_ONE__", "__TURN_TWO__"])
        runtime = _MultiTurnRuntime(process)
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            _stub_preflight("routed-model", 30.0),
        ):
            result = await dispatch_command(step, "/develop", args="42", cwd=tmp_path)

        assert result.text == "turn two"
        assert result.input_tokens == 17
        assert result.output_tokens == 8

    async def test_arguments_appended_when_body_has_no_placeholder(self, tmp_path: Path) -> None:
        _write_command(tmp_path, "develop", "Do the thing")
        step = _ToolStep()
        runtime = _StubRuntime(_StubProcess(stdout=["__RESULT__"]))
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            _stub_preflight(),
        ):
            await dispatch_command(step, "/develop", args="42", cwd=tmp_path)

        assert runtime.spawn_calls[0]["prompt"] == "Do the thing\n\n42"

    async def test_timeout_raises_llm_timeout_error_and_stops_process(self, tmp_path: Path) -> None:
        _write_command(tmp_path, "develop", "Do the thing")
        step = _ToolStep()
        process = _StubProcess(hang=True)
        runtime = _StubRuntime(process)
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            _stub_preflight(timeout=0.05),
        ):
            with pytest.raises(LLMTimeoutError):
                await dispatch_command(step, "/develop", args="42", cwd=tmp_path, timeout=0.05)
        assert process.stop_calls
        assert process.stop_calls[0]["cause"] == "agent_dispatch_timeout"

    async def test_cancellation_stops_process_and_propagates(self, tmp_path: Path) -> None:
        _write_command(tmp_path, "develop", "Do the thing")
        step = _ToolStep()
        process = _StubProcess(hang=True)
        runtime = _StubRuntime(process)
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            _stub_preflight(),
        ):
            task = asyncio.create_task(dispatch_command(step, "/develop", args="42", cwd=tmp_path))
            # Cancel only once the process is actually spawned: cancelling during
            # the pre-flight would prove nothing about orphan cleanup.
            while not runtime.spawn_calls:
                await asyncio.sleep(0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert process.stop_calls
        assert process.stop_calls[0]["cause"] == "agent_dispatch_cancelled"

    async def test_failure_without_result_event_is_classified(self, tmp_path: Path) -> None:
        _write_command(tmp_path, "develop", "Do the thing")
        step = _ToolStep()
        process = _StubProcess(stderr=["rate_limit exceeded, try again later"], exit_code=1)
        runtime = _StubRuntime(process)
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            _stub_preflight(),
        ):
            with pytest.raises(RateLimitError):
                await dispatch_command(step, "/develop", args="42", cwd=tmp_path)


class TestPipelineStepStart:
    """Every dispatch tells the runtime that a pipeline step starts the agent, and for which project (#1766)."""

    async def test_a_sandbox_that_cannot_start_fails_the_step_and_says_so(self, tmp_path: Path) -> None:
        """Claude Code 2.1.355's real start failure on Linux without bubblewrap; no fallback model is tried."""
        event = {
            "type": "result",
            "subtype": "error_during_execution",
            "is_error": True,
            "num_turns": 0,
            "total_cost_usd": 0,
            "errors": [
                "Sandbox required but unavailable: sandbox is enabled but dependencies are missing: bubblewrap (bwrap) "
                "not installed. Set sandbox.failIfUnavailable=false to allow unsandboxed execution."
            ],
            "startup_failure_reason": "sandbox_required_unavailable",
        }

        class ClaudeOutput(_StubRuntime):
            def parse_output(self, line: str) -> StreamEvent | None:
                return ClaudeCodeRuntime().parse_output(line)

        runtime = ClaudeOutput(_StubProcess(stdout=[json.dumps(event)], exit_code=1))
        cfg = ProjectConfig(agent=AgentConfig(sandbox=True, fallback_models=["claude-sonnet-5-6"]))
        step = _ToolStep()
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            patch("sova.llm.client._try_load_config_async", AsyncMock(return_value=cfg)),
            pytest.raises(SandboxUnavailableError) as failure,
        ):
            await dispatch_prompt(step, "fix the failing checks", cwd=tmp_path)

        assert resolve_error_category(failure.value) is ConfigurationError
        assert "the sandbox could not start" in str(failure.value)
        assert "bubblewrap (bwrap) not installed" in str(failure.value)
        assert "failIfUnavailable" not in str(failure.value)
        assert len(runtime.spawn_calls) == 1

    @pytest.mark.parametrize("has_run_config", [False, True], ids=["no run", "a run"])
    async def test_a_read_without_the_stored_settings_starts_no_agent_unless_a_run_has_its_own(
        self, tmp_path: Path, has_run_config: bool
    ) -> None:
        """The supervisor's auto rebase has no run: that read could lack agent.sandbox or the Gmail token path."""
        runtime = _StubRuntime(_StubProcess(stdout=["__RESULT__"]))
        run_config = ProjectConfig(agent=AgentConfig(sandbox=True)) if has_run_config else None
        degraded = ProjectConfig()
        degraded.mark_stored_settings_missing()
        with (
            patch("sova.core.agent_dispatch.create_runtime", return_value=runtime),
            patch("sova.llm.client._try_load_config_async", AsyncMock(return_value=degraded)),
            contextlib.nullcontext()
            if has_run_config
            else pytest.raises(RuntimeError, match="Cannot load agent runtime configuration"),
        ):
            await dispatch_runtime_prompt(
                _ToolStep(), "resolve", cwd=tmp_path, config_dir=tmp_path, run_config=run_config
            )

        assert len(runtime.spawn_calls) == int(has_run_config)

    async def test_a_sandboxable_step_with_no_run_starts_no_agent_on_a_read_without_the_database(
        self, tmp_path: Path
    ) -> None:
        runtime = _StubRuntime(_StubProcess(stdout=["__RESULT__"]))
        config = ProjectConfig()
        config.mark_stored_settings_missing()
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            patch("sova.llm.client._try_load_config_async", AsyncMock(return_value=config)),
            pytest.raises(ConfigurationError, match="agent.sandbox is unknown"),
        ):
            await dispatch_prompt(_ToolStep(), "fix", cwd=tmp_path)

        assert runtime.spawn_calls == []


class TestDispatchPrompt:
    """dispatch_prompt() is the raw-prompt sibling of dispatch_command().

    DevelopStep's inner fix loop asks the agent to edit source files until the
    project's check command passes, so it is as tool-dependent as the
    /develop dispatch it follows.
    """

    async def test_text_only_step_delegates_to_client_invoke(self) -> None:
        step = _TextOnlyStep()
        with (
            patch("sova.core.agent_dispatch.client.invoke", new_callable=AsyncMock) as mock_invoke,
            patch("sova.core.agent_dispatch.get_runtime") as mock_get_runtime,
        ):
            mock_invoke.return_value = LLMResult(text="hi", model="m")
            result = await dispatch_prompt(step, "fix it", model="m", task_type="develop_fix", timeout=60)

        assert result.text == "hi"
        mock_get_runtime.assert_not_called()
        mock_invoke.assert_awaited_once_with(
            "fix it",
            model="m",
            fallback_model=None,
            task_type="develop_fix",
            cwd=None,
            max_budget_usd=None,
            timeout=60,
        )

    async def test_tool_step_spawns_prompt_verbatim_on_runtime(self, tmp_path: Path) -> None:
        step = _ToolStep()
        runtime = _StubRuntime(_StubProcess(stdout=["__RESULT__"]))
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            _stub_preflight("routed-model", 60.0),
        ):
            result = await dispatch_prompt(step, "fix the failing checks", cwd=tmp_path)

        assert result.text == "done"
        assert runtime.spawn_calls[0]["prompt"] == "fix the failing checks"
        assert runtime.spawn_calls[0]["model"] == "routed-model"

    @pytest.mark.parametrize(("enforced", "warns"), [(False, True), (True, False)])
    async def test_read_only_warns_when_runtime_does_not_enforce_it(
        self, enforced: bool, warns: bool, tmp_path: Path
    ) -> None:
        class _Runtime(_StubRuntime):
            @property
            def enforces_read_only(self) -> bool:
                return enforced

        runtime = _Runtime(_StubProcess(stdout=["__RESULT__"]))
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            patch("sova.core.agent_dispatch.log") as mock_log,
            _stub_preflight("routed-model", 60.0),
        ):
            await dispatch_runtime_prompt(_TextOnlyStep(), "research it", cwd=tmp_path, read_only=True)

        warned = [c.args[0] for c in mock_log.warning.call_args_list]
        assert ("agent_dispatch.read_only_unenforced" in warned) is warns


class _ErrorResultRuntime(_StubRuntime):
    """Runtime whose terminal result event reports a failed turn.

    A runtime signals a failed turn in-band (``stop_reason="error"``, which is
    what ``CodexStreamParser`` and ``ClaudeCodeRuntime.parse_output()`` both
    set from the CLI's own ``is_error``), not only via the exit code.
    """

    def parse_output(self, line: str) -> StreamEvent | None:
        if line == "__RESULT__":
            failed = LLMResult(
                text="rate_limit exceeded", model="stub-model", stop_reason="error", cost_usd=Decimal("0.05")
            )
            return StreamEvent(type="result", text=failed.text, result=failed)
        return super().parse_output(line)


class _ExplodingRuntime(_StubRuntime):
    """Runtime whose parser raises mid-stream, the way a malformed line would."""

    def parse_output(self, line: str) -> StreamEvent | None:
        raise ValueError("malformed stream line")


class TestAgentWaitsForTheCheckTurn:
    async def test_the_wait_of_the_agents_own_check_does_not_use_up_its_timeout(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The agent's `sova checks turn` waits longer than the dispatch has left, then the agent finishes."""

        class _WaitingProcess(_StubProcess):
            async def stdout_lines(self) -> AsyncIterator[str]:
                monkeypatch.setenv(CHECK_WAIT_DIR_ENV_KEY, runtime.spawn_calls[0]["env"][CHECK_WAIT_DIR_ENV_KEY])
                with announced_wait():
                    await asyncio.sleep(1)
                yield "__RESULT__"

        _write_command(tmp_path, "develop", "Do the thing")
        monkeypatch.setattr("sova.core.full_check._AGENT_WAIT_POLL_SECONDS", 0.02)
        runtime = _StubRuntime(_WaitingProcess())
        with patch("sova.core.agent_dispatch.get_runtime", return_value=runtime), _stub_preflight(timeout=0.5):
            result = await dispatch_command(_ToolStep(), "/develop", args="42", cwd=tmp_path, timeout=0.5)
        assert result.text == "done"
        assert not Path(runtime.spawn_calls[0]["env"][CHECK_WAIT_DIR_ENV_KEY]).exists()

    async def test_the_agent_is_told_which_run_started_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Its own `sova checks turn` names that run to the checks that wait behind it."""
        _write_command(tmp_path, "develop", "Do the thing")
        ctx = ExecutionContext(
            project_dir=tmp_path, config=ProjectConfig(), adapter=AsyncMock(), issue_number="1749", task_run_id=7
        )
        runtime = _StubRuntime(_StubProcess(stdout=["__RESULT__"]))
        with patch("sova.core.agent_dispatch.get_runtime", return_value=runtime), _stub_preflight():
            await dispatch_command(_ToolStep(), "/develop", args="42", cwd=tmp_path, timeout=5, ctx=ctx)
        env = runtime.spawn_calls[0]["env"]
        monkeypatch.setenv(CHECK_TURN_OWNER_ENV_KEY, env[CHECK_TURN_OWNER_ENV_KEY])
        assert TurnOwner.from_env() == TurnOwner(project=tmp_path.name, run_id="7", issue="1749")


class TestRuntimeFailureHandling:
    """A failed turn must not be returned as a success, and must leave no orphan."""

    async def test_parser_error_stops_the_spawned_process(self, tmp_path: Path) -> None:
        """Only timeout and cancellation used to kill the agent, so any other
        failure left it running and still editing the worktree."""
        _write_command(tmp_path, "develop", "Do the thing")
        step = _ToolStep()
        process = _StubProcess(stdout=["anything"])
        runtime = _ExplodingRuntime(process)
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            _stub_preflight(),
        ):
            with pytest.raises(ValueError, match="malformed stream line"):
                await dispatch_command(step, "/develop", args="42", cwd=tmp_path)

        assert process.stop_calls
        assert process.stop_calls[0]["cause"] == "agent_dispatch_error"

    async def test_stop_failure_does_not_mask_the_real_error(self, tmp_path: Path) -> None:
        _write_command(tmp_path, "develop", "Do the thing")
        step = _ToolStep()
        process = _StubProcess(stdout=["anything"])

        async def _failing_stop(*_args, **_kwargs) -> None:  # noqa: ANN002, ANN003 (test double)
            raise OSError("no such process")

        process.stop = _failing_stop  # type: ignore[method-assign]
        runtime = _ExplodingRuntime(process)
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            _stub_preflight(),
        ):
            with pytest.raises(ValueError, match="malformed stream line"):
                await dispatch_command(step, "/develop", args="42", cwd=tmp_path)


class TestRuntimeFailureAttribution:
    """A failed turn's spend is billed with the same runtime-attribution
    predicate a successful one gets (``_dispatch_to_runtime()``'s
    ``not runtime.honours_model_override`` branch and
    ``_attribute_pinned_result()``'s pinned branch), not unconditionally.

    Before this, every failed dispatch was tagged ``result.runtime_name``
    regardless of runtime, so an unpinned model-honouring runtime's failure
    (e.g. Claude Code with no role-level pin) landed in the step's runtime
    CostRecord bucket, unlike how an otherwise-identical successful turn
    bills (PR #1305 review).
    """

    async def test_model_ignoring_runtime_failure_is_tagged(self, tmp_path: Path) -> None:
        """Codex-like runtime: tagged the same way its successful turn would be."""
        _write_command(tmp_path, "develop", "Do the thing")
        step = _ToolStep()
        runtime = _ModelIgnoringErrorResultRuntime(_StubProcess(stdout=["__RESULT__"]))
        ctx = ExecutionContext(
            project_dir=tmp_path,
            config=ProjectConfig(),
            adapter=AsyncMock(),
            issue_number="1",
            role="developer",
            run_label="test",
        )
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            _stub_preflight(),
        ):
            with pytest.raises(LLMInvocationError, match="codex turn failed"):
                await dispatch_command(step, "/develop", args="42", cwd=tmp_path, ctx=ctx)

        assert ctx.cost_usd == Decimal("0.05")
        assert ctx.runtime_cost_usd == Decimal("0.05")
        assert ctx.runtime_model == "codex"
        assert ctx.runtime_model_reason == "runtime:codex reported no model"

    async def test_routed_model_failure_is_billed_to_routed_spend(self, tmp_path: Path) -> None:
        """PR #1305 review: a failed turn dispatch resolved onto a configured
        llm.routing[task_type] route must split spend the same way a
        successful one would (``routed_task_type_model``/``routed_spend``),
        instead of silently landing in the step's base-model CostRecord."""
        runtime = _ErrorResultRuntime(_StubProcess(stdout=["__RESULT__"]))
        with patch.object(
            runtime, "_probe_models", AsyncMock(return_value=["claude-opus-5", "claude-haiku-4-5-20251001"])
        ):
            await runtime.list_available_models()

        cfg = ProjectConfig(
            llm=LLMConfig(routing={"validate": "claude-haiku-4-5-20251001"}, resolve_tier_aliases=False)
        )
        ctx = ExecutionContext(
            project_dir=tmp_path,
            config=cfg,
            adapter=AsyncMock(),
            issue_number="1",
            role="developer",
            run_label="test",
        )
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            patch(
                "sova.core.agent_dispatch.client.prepare_invocation",
                new_callable=AsyncMock,
                return_value=(cfg, "claude-haiku-4-5-20251001", 30.0),
            ),
        ):
            with pytest.raises(RateLimitError):
                await dispatch_prompt(
                    _ToolStep(), "fix it", model="dev-model", task_type="validate", cwd=tmp_path, ctx=ctx
                )

        assert ctx.runtime_model is None
        bucket = ctx.routed_spend["stub-model"]
        assert bucket.reason == "task_type:validate routed to claude-haiku-4-5-20251001"
        assert bucket.cost_usd == Decimal("0.05")


class TestFailureDetailPrefersStdoutOverStderr:
    """Matches the documented 'Failure capture must prefer stdout's structured
    error over stderr' decision: the CLI writes its real error to stdout,
    while stderr often carries only an incidental warning."""

    async def test_no_result_event_prefers_structured_stdout_over_stderr_warning(self, tmp_path: Path) -> None:
        _write_command(tmp_path, "develop", "Do the thing")
        step = _ToolStep()
        stdout_payload = '{"is_error": true, "result": "Auth failed: invalid API key"}'
        process = _StubProcess(stdout=[stdout_payload], stderr=["Warning: model deprecated"], exit_code=1)
        runtime = _StubRuntime(process)
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            _stub_preflight(),
        ):
            with pytest.raises(LLMInvocationError, match="Auth failed: invalid API key") as excinfo:
                await dispatch_command(step, "/develop", args="42", cwd=tmp_path)
        assert "Warning: model deprecated" not in str(excinfo.value)


class TestRuntimeBudgetCap:
    """Every step passes ``max_budget - ctx.cost_usd``, so a non-positive value
    means the run is already over budget: a runtime that cannot cap itself must
    not be spawned at all."""

    async def test_exhausted_budget_blocks_a_runtime_that_cannot_cap(self, tmp_path: Path) -> None:
        _write_command(tmp_path, "develop", "Do the thing")
        step = _ToolStep()
        runtime = _StubRuntime(_StubProcess(stdout=["__RESULT__"]))
        assert runtime.enforces_budget_cap is False
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            _stub_preflight(),
        ):
            with pytest.raises(BillingError):
                await dispatch_command(step, "/develop", args="42", cwd=tmp_path, max_budget_usd=Decimal("0"))
        assert not runtime.spawn_calls

    async def test_estimated_codex_spend_that_exhausts_the_budget_blocks_the_next_spawn(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Issue #1394: codex.allow_unenforced_budget lets one spawn overrun, not spawn past an exhausted budget.

        Driven through a real step, which derives the remaining budget from ``ctx.cost_usd`` itself: an earlier
        dispatch's estimate is in it, so the step's remaining budget is non-positive and the spawn never starts.
        """
        from sova.config.models import CodexConfig
        from sova.core.pre_push_review import PrePushReview, ReviewOutcome
        from sova.core.steps.address_review import AddressReviewStep
        from sova.ipc.codex_runtime import CodexRuntime
        from sova.llm.models import CostSource

        monkeypatch.delenv("CODEX_API_KEY", raising=False)
        cfg = ProjectConfig(agent=AgentConfig(max_budget=1.0), codex=CodexConfig(allow_unenforced_budget=True))
        ctx = ExecutionContext(project_dir=tmp_path, config=cfg, adapter=AsyncMock())
        ctx.pipeline_step_names = ("review", "address_review")
        ctx.pre_push_review = PrePushReview(
            ReviewOutcome.FINDINGS, findings=[{"ref": "handoff:0123456789ab", "file": "a.py", "description": "bug"}]
        )
        ctx.add_usage(
            LLMResult(text="", model="gpt-6.1-sol", cost_usd=Decimal("1.2"), cost_source=CostSource.ESTIMATED)
        )
        runtime = CodexRuntime(config=cfg.codex)
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            patch.object(runtime, "check_available", AsyncMock(return_value=(True, "codex 1.0"))),
            patch("sova.ipc.runtime.asyncio.create_subprocess_exec") as mock_exec,
            _stub_preflight(),
            patch("sova.core.steps.address_review.abort_interrupted_operation", AsyncMock(return_value="")),
            patch("sova.core.steps.address_review.unwind_to", AsyncMock(return_value="")),
            patch("sova.core.steps.address_review._head_sha", AsyncMock(return_value="a" * 40)),
        ):
            # The step turns the dispatch's BillingError into a failed outcome carrying its text.
            outcome = await AddressReviewStep().execute(ctx)
        assert outcome.success is False
        error = outcome.error or ""
        mock_exec.assert_not_called()
        assert "exhausted" in error
        assert 'codex.billing_mode = "subscription"' in error

    async def test_exhausted_budget_allowed_when_runtime_enforces_it(self, tmp_path: Path) -> None:
        _write_command(tmp_path, "develop", "Do the thing")
        step = _ToolStep()
        runtime = _CappingRuntime(_StubProcess(stdout=["__RESULT__"]))
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            _stub_preflight(),
        ):
            await dispatch_command(step, "/develop", args="42", cwd=tmp_path, max_budget_usd=Decimal("0"))
        assert runtime.spawn_calls


class TestRequiresToolsOptIn:
    """Locks the per-step opt-in the whole dispatch boundary depends on.

    Each migrated step's own test patches ``dispatch_command``/
    ``dispatch_prompt`` to assert the call happens, but none of those asserted
    ``requires_tools`` itself: a future change that quietly set it back to
    ``False`` (or dropped it) would keep every one of those tests green while
    silently returning the step to the text-only LLMProvider, which is the
    exact regression this dispatch boundary exists to prevent.
    """

    @pytest.mark.parametrize(
        "step_path",
        [
            "sova.core.steps.develop.DevelopStep",
            "sova.core.steps.validate.ValidateStep",
            "sova.core.steps.monitor_ci.MonitorCIStep",
            "sova.core.steps.revalidate.RevalidateStep",
            "sova.core.steps.address_review.AddressReviewStep",
            "sova.core.steps.address_external_findings.AddressExternalFindingsStep",
            "sova.core.steps.rearrange_commits.RearrangeCommitsStep",
        ],
    )
    def test_tool_using_step_requires_tools(self, step_path: str) -> None:
        import importlib

        module_path, _, class_name = step_path.rpartition(".")
        step_cls = getattr(importlib.import_module(module_path), class_name)
        assert step_cls.requires_tools is True

    def test_research_step_holdout_stays_text_only(self) -> None:
        """ResearchStep never edits the worktree, so it is not a tool-using step.

        On a tool-capable provider /research runs through invoke_command(); a
        text-only provider reaches the runtime through dispatch_runtime_prompt()
        in a read-only spawn instead, and SOVA writes the section itself.
        """
        from sova.core.steps.research import ResearchStep

        assert ResearchStep.requires_tools is False


class TestSanitizeModelForClaudeCli:
    """llm.provider and agent.runtime are independently configurable, so a
    litellm-dialect model id (vertex_ai/, ollama/, ...) can reach the tool
    path. A bare ``claude --model`` CLI cannot parse that dialect."""

    def test_plain_model_passes_through_unchanged(self) -> None:
        from sova.core.agent_dispatch import _sanitize_model_for_claude_cli

        assert _sanitize_model_for_claude_cli("claude-sonnet-4-5") == "claude-sonnet-4-5"

    @pytest.mark.parametrize("model", ["ollama/qwen3:32b", "openai/gpt-4", "gemini/gemini-pro", "mistral/large"])
    def test_foreign_vendor_prefix_raises(self, model: str) -> None:
        from sova.core.agent_dispatch import AgentRuntimeUnavailableError, _sanitize_model_for_claude_cli

        with pytest.raises(AgentRuntimeUnavailableError, match="cannot serve"):
            _sanitize_model_for_claude_cli(model)


class _ClaudeCodeNamedRuntime(_StubRuntime):
    """Runtime double whose ``name`` matches the real ClaudeCodeRuntime's.

    ``_sanitize_model_for_runtime()`` only applies to a runtime actually
    named "claude-code" (the one that spawns a bare ``claude --model`` CLI).
    """

    @property
    def name(self) -> str:
        return "claude-code"


class _ModelIgnoringRuntime(_StubRuntime):
    """Runtime double matching CodexRuntime: ignores spawn(model=...) entirely."""

    @property
    def name(self) -> str:
        return "codex"

    @property
    def honours_model_override(self) -> bool:
        return False


class _ModelIgnoringRuntimeNoModel(_ModelIgnoringRuntime):
    """Matches a default Codex config: the stream names no model at all."""

    def parse_output(self, line: str) -> StreamEvent | None:
        if line == "__RESULT__":
            return StreamEvent(type="result", text="done", result=LLMResult(text="done", model=""))
        if not line.strip():
            return None
        return StreamEvent(type="content", text=line)


class _ModelIgnoringErrorResultRuntime(_ModelIgnoringRuntime):
    """Model-ignoring runtime (like Codex) whose terminal result reports a failed turn."""

    def parse_output(self, line: str) -> StreamEvent | None:
        if line == "__RESULT__":
            failed = LLMResult(text="codex turn failed", model="", stop_reason="error", cost_usd=Decimal("0.05"))
            return StreamEvent(type="result", text=failed.text, result=failed)
        return super().parse_output(line)


class TestHonoursModelOverrideSkipsChainWalk:
    """A runtime that ignores spawn(model=...) must not re-run the agent once
    per fallback candidate for a model that never actually changes."""

    async def test_ctx_runtime_model_is_set_without_touching_resolved_model(self, tmp_path: Path) -> None:
        """ctx.resolved_model is set from agent.model (a Claude alias) long before a
        runtime is chosen, and every later text-only LLMProvider step (create_pr, spec,
        research) reads it to pick the model THEY ask for, with no relationship to what
        this step's runtime happened to run. So for a runtime that ignores
        spawn(model=...) entirely, the runtime's own report goes on the step-scoped
        ctx.runtime_model instead, leaving ctx.resolved_model untouched. Without this,
        a Codex-executed step's CostRecord attributes spend to the Claude id instead,
        and the Claude id leaks into a later step's Claude-CLI invocation (issue #1128
        review)."""
        _write_command(tmp_path, "develop", "Do the thing")
        step = _ToolStep()
        runtime = _ModelIgnoringRuntime(_StubProcess(stdout=["__RESULT__"]))
        ctx = ExecutionContext(
            project_dir=tmp_path,
            config=ProjectConfig(),
            adapter=AsyncMock(),
            issue_number="1",
            role="developer",
            run_label="test",
        )
        ctx.resolved_model = "claude-opus-4-6"
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            _stub_preflight(model="claude-opus-4-6"),
        ):
            await dispatch_command(step, "/develop", args="42", cwd=tmp_path, ctx=ctx)

        assert ctx.resolved_model == "claude-opus-4-6"
        assert ctx.runtime_model == "stub-model"
        assert ctx.runtime_model_reason == "runtime:codex reported model"

    async def test_ctx_runtime_model_falls_back_to_runtime_name_when_stream_reports_none(self, tmp_path: Path) -> None:
        """Default Codex config (codex.model unset, stream carries no model field): the
        CostRecord writer must not fall through to resolved_model/"claude" and mislabel
        Codex spend as Claude spend (issue #1128 review)."""
        _write_command(tmp_path, "develop", "Do the thing")
        step = _ToolStep()
        runtime = _ModelIgnoringRuntimeNoModel(_StubProcess(stdout=["__RESULT__"]))
        ctx = ExecutionContext(
            project_dir=tmp_path,
            config=ProjectConfig(),
            adapter=AsyncMock(),
            issue_number="1",
            role="developer",
            run_label="test",
        )
        ctx.resolved_model = "claude-opus-4-6"
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            _stub_preflight(model="claude-opus-4-6"),
        ):
            await dispatch_command(step, "/develop", args="42", cwd=tmp_path, ctx=ctx)

        assert ctx.resolved_model == "claude-opus-4-6"
        assert ctx.runtime_model == "codex"
        assert ctx.runtime_model_reason == "runtime:codex reported no model"

    async def test_model_ignoring_runtime_tags_its_result(self, tmp_path: Path) -> None:
        """ExecutionContext.add_usage() routes a result to the step's runtime CostRecord
        by this tag, so every result from a model-ignoring runtime must carry it,
        including a fix-loop dispatch made after a priced provider call (PR #1169
        review, thread on context.py add_usage)."""
        _write_command(tmp_path, "develop", "Do the thing")
        runtime = _ModelIgnoringRuntime(_StubProcess(stdout=["__RESULT__"]))
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            _stub_preflight(model="claude-opus-4-6"),
        ):
            result = await dispatch_command(_ToolStep(), "/develop", args="42", cwd=tmp_path)

        assert result.runtime_name == "codex"


class _WorktreeMutatingFailingRuntime(_StubRuntime):
    """Runtime whose attempt edits the worktree before raising a fallback-eligible error.

    Models a real coding agent that made partial progress (edited/staged a
    file) before dying mid-run, unlike the stateless LLMProvider path.
    """

    def __init__(self, process: _StubProcess, *, cwd: Path, failing_model: str) -> None:
        super().__init__(process)
        self._cwd = cwd
        self._failing_model = failing_model

    async def spawn(self, prompt, cwd, **kwargs):  # noqa: ANN001, ANN003 (test double)
        await super().spawn(prompt, cwd, **kwargs)
        if kwargs.get("model") == self._failing_model:
            (self._cwd / "edited_by_agent.txt").write_text("partial progress\n", encoding="utf-8")
            raise RateLimitError("rate limit exceeded, try again later")
        return self._process


class TestFallbackChainBlockedByWorktreeMutation:
    """Unlike the LLMProvider path, a failed attempt here may have already
    edited the worktree, so advancing to the next fallback model must not
    retry the identical prompt against a half-modified tree."""

    async def test_chain_does_not_advance_once_the_tree_has_moved(self, tmp_path: Path) -> None:
        from sova.utils.shell import run

        await run("git", "init", cwd=tmp_path)
        await run("git", "config", "user.email", "test@example.com", cwd=tmp_path)
        await run("git", "config", "user.name", "Test", cwd=tmp_path)
        (tmp_path / "README.md").write_text("initial\n", encoding="utf-8")
        await run("git", "add", "README.md", cwd=tmp_path)
        await run("git", "commit", "-m", "initial", cwd=tmp_path)

        _write_command(tmp_path, "develop", "Do the thing")
        step = _ToolStep()
        runtime = _WorktreeMutatingFailingRuntime(
            _StubProcess(stdout=["__RESULT__"]), cwd=tmp_path, failing_model="primary"
        )
        cfg = _config_with_fallbacks("backup")
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            patch(
                "sova.core.agent_dispatch.client.prepare_invocation",
                new_callable=AsyncMock,
                return_value=(cfg, "primary", 900.0),
            ),
        ):
            with pytest.raises(RateLimitError):
                await dispatch_command(step, "/develop", args="42", cwd=tmp_path)

        # Only the first (worktree-mutating) attempt ran; the chain must not
        # have advanced to "backup" against the now-dirty tree.
        assert [call["model"] for call in runtime.spawn_calls] == ["primary"]
        assert (tmp_path / "edited_by_agent.txt").exists()


class TestStopQuietlyShieldsCleanupFromCancellation:
    """A second cancellation during cleanup must not skip the kill, or the
    spawned agent (started with start_new_session=True) keeps running and
    editing the worktree after this call has already failed the step."""

    async def test_stop_completes_despite_a_cancellation_during_cleanup(self) -> None:
        from sova.core.agent_dispatch import _stop_quietly

        class _SlowStoppingRuntime(_StubRuntime):
            pass

        stop_started = asyncio.Event()

        class _SlowProc:
            def __init__(self) -> None:
                self.stopped = False

            async def stop(self, timeout: float = 10.0, *, cause: str = "", requester: str = "") -> None:
                stop_started.set()
                await asyncio.sleep(0.2)
                self.stopped = True

        proc = _SlowProc()
        runtime = _SlowStoppingRuntime(_StubProcess())

        task = asyncio.ensure_future(_stop_quietly(proc, runtime, cause="agent_dispatch_cancelled"))
        await stop_started.wait()
        # Cancelling the outer task must not interrupt proc.stop() itself:
        # the shield keeps the stop running to completion in the background.
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0.3)
        assert proc.stopped is True


class TestTaskTypeModelCompatibilityFallback:
    """Issue #780: a configured ``llm.routing[task_type]`` model the active runtime
    cannot actually honour must fail open to the dev model, not crash or no-op."""

    @staticmethod
    def _cfg_with_route(task_type: str, model: str) -> ProjectConfig:
        return ProjectConfig(llm=LLMConfig(routing={task_type: model}, resolve_tier_aliases=False))

    @staticmethod
    def _prepare_invocation_stub(cfg: ProjectConfig, model: str | None, timeout: float = 30.0):
        return patch(
            "sova.core.agent_dispatch.client.prepare_invocation",
            new_callable=AsyncMock,
            return_value=(cfg, model, timeout),
        )

    async def test_compatible_route_is_used_as_is(self, tmp_path: Path) -> None:
        runtime = _StubRuntime(_StubProcess(stdout=["__RESULT__"]))
        with patch.object(
            runtime, "_probe_models", AsyncMock(return_value=["claude-opus-5", "claude-haiku-4-5-20251001"])
        ):
            await runtime.list_available_models()

        cfg = self._cfg_with_route("validate", "claude-haiku-4-5-20251001")
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            self._prepare_invocation_stub(cfg, "claude-haiku-4-5-20251001"),
        ):
            result = await dispatch_prompt(_ToolStep(), "fix it", model="dev-model", task_type="validate", cwd=tmp_path)

        assert runtime.spawn_calls[0]["model"] == "claude-haiku-4-5-20251001"
        # The authoritative signal ExecutionContext.add_usage() splits spend
        # on (issue #780 review): a route that genuinely survived must be
        # tagged.
        assert result.routed_task_type_model == "claude-haiku-4-5-20251001"

    async def test_incompatible_route_result_is_not_tagged_as_routed(self, tmp_path: Path) -> None:
        """Issue #780 review: a route the runtime cannot honour falls back to the
        dev model and must not be tagged as routed, or add_usage() would wrongly
        split spend into its own CostRecord and a later attempt would record a
        false escalation off a route that never actually ran."""
        runtime = _StubRuntime(_StubProcess(stdout=["__RESULT__"]))
        with patch.object(runtime, "_probe_models", AsyncMock(return_value=["claude-opus-5", "claude-sonnet-5"])):
            await runtime.list_available_models()

        cfg = self._cfg_with_route("validate", "ollama/qwen3")
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            self._prepare_invocation_stub(cfg, "ollama/qwen3"),
        ):
            result = await dispatch_prompt(_ToolStep(), "fix it", model="dev-model", task_type="validate", cwd=tmp_path)

        assert runtime.spawn_calls[0]["model"] == "dev-model"
        assert result.routed_task_type_model is None

    async def test_route_resolving_to_the_dev_model_verbatim_is_not_tagged_as_routed(self, tmp_path: Path) -> None:
        """Issue #780 review: a route in the same family as agent.model collapses
        (via sova.llm.routing.pin_to_configured_model) to the literal dev-model
        string. Both attempts then run one model, so tagging this as routed would
        split identical spend into two CostRecords under different spellings and
        could record a false escalation."""
        runtime = _StubRuntime(_StubProcess(stdout=["__RESULT__"]))
        with patch.object(runtime, "_probe_models", AsyncMock(return_value=["claude-opus-5"])):
            await runtime.list_available_models()

        cfg = self._cfg_with_route("validate", "opus")
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            self._prepare_invocation_stub(cfg, "dev-model"),
        ):
            result = await dispatch_prompt(_ToolStep(), "fix it", model="dev-model", task_type="validate", cwd=tmp_path)

        assert runtime.spawn_calls[0]["model"] == "dev-model"
        assert result.routed_task_type_model is None

    async def test_incompatible_route_falls_back_through_select_model_not_the_raw_arg(self, tmp_path: Path) -> None:
        """The dev-model fallback must be the resolved model (client.select_model's
        backend-aware chokepoint), not the bare alias argument dispatch_prompt
        was called with: on Vertex, a bare tier name is not servable as-is."""

        class _ClaudeCodeDeclaringRuntime(_ClaudeCodeNamedRuntime):
            def declared_models(self) -> list[str]:
                return ["claude-sonnet-5"]

        runtime = _ClaudeCodeDeclaringRuntime(_StubProcess(stdout=["__RESULT__"]))
        cfg = ProjectConfig(
            llm=LLMConfig(provider="vertex", model="vertex_ai/claude-sonnet-4-5", routing={"validate": "ollama/qwen3"})
        )
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            self._prepare_invocation_stub(cfg, "ollama/qwen3"),
        ):
            await dispatch_prompt(_ToolStep(), "fix it", model="opus", task_type="validate", cwd=tmp_path)

        # Not the bare, unresolved "opus" the fallback would otherwise hand
        # to a Vertex-routed backend (the #1033 failure mode); resolved to a
        # Vertex-servable, fully-qualified id instead.
        spawned_model = runtime.spawn_calls[0]["model"]
        assert spawned_model != "opus"
        assert spawned_model.startswith("claude-opus-")


class TestRoleRuntimeModelPin:
    """roles.<role>_runtime_model and the per-run SOVA_RUNTIME_MODEL_OVERRIDE (#1039).

    Either one pins the model a tool-using step hands the coding-agent runtime,
    ahead of the routed model (llm.routing[task_type], role or complexity
    routing), but only for a runtime that honours a caller-supplied model.
    """

    @staticmethod
    def _ctx(tmp_path: Path, *, role: str = "developer", pin: str = "") -> ExecutionContext:
        ctx = ExecutionContext(
            project_dir=tmp_path,
            config=ProjectConfig(roles=RolesConfig(developer_runtime_model=pin)),
            adapter=AsyncMock(),
            issue_number="1",
            role=role,
            run_label="test",
        )
        ctx.resolved_model = "claude-opus-5"
        return ctx

    @pytest.fixture(autouse=True)
    def _no_inherited_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(RUN_RUNTIME_MODEL_OVERRIDE_ENV, raising=False)

    async def test_role_pin_skips_the_compatibility_check_and_is_not_tagged_as_routed(self, tmp_path: Path) -> None:
        """Issue #780 review: when a role-level runtime pin applies, the
        task-type compatibility check must not run at all, so a route the
        runtime cannot actually honour never logs its incompatibility
        warning (the pin has already decided what gets spawned), and the
        result must not be tagged as a routed attempt."""
        _write_command(tmp_path, "develop", "Do the thing")
        runtime = _StubRuntime(_StubProcess(stdout=["__RESULT__"]))
        ctx = self._ctx(tmp_path, pin="claude-sonnet-5")
        cfg = ProjectConfig(
            roles=RolesConfig(developer_runtime_model="claude-sonnet-5"),
            llm=LLMConfig(routing={"validate": "ollama/qwen3"}, resolve_tier_aliases=False),
        )
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            patch(
                "sova.core.agent_dispatch.client.prepare_invocation",
                new_callable=AsyncMock,
                return_value=(cfg, "ollama/qwen3", 30.0),
            ),
        ):
            result = await dispatch_command(
                _ToolStep(), "/develop", args="42", task_type="validate", cwd=tmp_path, ctx=ctx
            )

        assert runtime.spawn_calls[0]["model"] == "claude-sonnet-5"
        assert result.routed_task_type_model is None

    async def test_pinned_spend_is_attributed_to_the_model_that_ran(self, tmp_path: Path) -> None:
        """The provider CostRecord is labelled ctx.resolved_model, which a pin does not
        change (later text-only steps still read it). A pinned dispatch is therefore
        tagged so its spend lands in the runtime CostRecord under the pinned model."""
        _write_command(tmp_path, "develop", "Do the thing")
        runtime = _StubRuntime(_StubProcess(stdout=["__RESULT__"]))
        ctx = self._ctx(tmp_path, pin="claude-sonnet-5")
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            _stub_preflight(model="routed-model"),
        ):
            result = await dispatch_command(_ToolStep(), "/develop", args="42", cwd=tmp_path, ctx=ctx)

        assert result.runtime_name == "stub"
        assert ctx.resolved_model == "claude-opus-5"
        assert ctx.runtime_model == "stub-model"
        assert ctx.runtime_model_reason == "role:developer runtime pin->claude-sonnet-5"

    async def test_per_run_override_beats_the_role_pin(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(RUN_RUNTIME_MODEL_OVERRIDE_ENV, "claude-haiku-4-5")
        _write_command(tmp_path, "develop", "Do the thing")
        runtime = _StubRuntime(_StubProcess(stdout=["__RESULT__"]))
        ctx = self._ctx(tmp_path, pin="claude-sonnet-5")
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            _stub_preflight(model="routed-model"),
        ):
            await dispatch_command(_ToolStep(), "/develop", args="42", cwd=tmp_path, ctx=ctx)

        assert runtime.spawn_calls[0]["model"] == "claude-haiku-4-5"
        assert ctx.runtime_model_reason == "run override->claude-haiku-4-5"

    async def test_text_only_step_is_never_pinned(self, tmp_path: Path) -> None:
        invoke_command = AsyncMock(return_value=LLMResult(text="ok", model="routed-model"))
        with patch("sova.core.agent_dispatch.client.invoke_command", invoke_command):
            await dispatch_command(
                _TextOnlyStep(), "/research", model="routed-model", ctx=self._ctx(tmp_path, pin="claude-sonnet-5")
            )

        assert invoke_command.call_args.kwargs["model"] == "routed-model"

    async def test_dispatch_prompt_applies_the_pin_too(self, tmp_path: Path) -> None:
        runtime = _StubRuntime(_StubProcess(stdout=["__RESULT__"]))
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            _stub_preflight(model="routed-model"),
        ):
            await dispatch_prompt(_ToolStep(), "fix it", cwd=tmp_path, ctx=self._ctx(tmp_path, pin="claude-sonnet-5"))

        assert runtime.spawn_calls[0]["model"] == "claude-sonnet-5"

    async def test_pinned_model_still_falls_back_on_a_rate_limit(self, tmp_path: Path) -> None:
        """A pin replaces the primary only; agent.fallback_models still applies."""
        _write_command(tmp_path, "develop", "Do the thing")
        runtime = _FlakyModelRuntime(_StubProcess(stdout=["__RESULT__"]), failing_model="claude-sonnet-5")
        cfg = _config_with_fallbacks("backup-one")
        cfg.roles.developer_runtime_model = "claude-sonnet-5"
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            patch(
                "sova.core.agent_dispatch.client.prepare_invocation",
                new_callable=AsyncMock,
                return_value=(cfg, "routed-model", 900.0),
            ),
        ):
            await dispatch_command(_ToolStep(), "/develop", cwd=tmp_path, ctx=self._ctx(tmp_path))

        assert [c["model"] for c in runtime.spawn_calls] == ["claude-sonnet-5", "backup-one"]


def _codex_event(**kwargs: object) -> str:
    import json

    return json.dumps(kwargs)


_RECONNECT_TURN = [
    _codex_event(type="thread.started", thread_id="t-1"),
    _codex_event(type="turn.started"),
    _codex_event(type="error", message="Reconnecting... 2/5 (stream disconnected before completion)"),
    _codex_event(type="item.completed", item={"type": "agent_message", "text": "final answer"}),
    _codex_event(type="turn.completed", usage={"input_tokens": 11, "output_tokens": 4}),
]


class _CodexStreamRuntime(_StubRuntime):
    """A runtime parsing its stdout with the real per-spawn Codex parser, as CodexRuntime does."""

    @property
    def name(self) -> str:
        return "codex"

    def create_stream_parser(self):  # noqa: ANN201 (test double)
        from sova.ipc.codex import CodexStreamParser

        return CodexStreamParser()

    def parse_output(self, line: str) -> StreamEvent | None:
        raise AssertionError("the per-spawn parser is used")


class TestCodexTurnCompletion:
    """Issue #1662: a completed turn decides a Codex dispatch, not an earlier reconnect note."""

    async def test_stderr_is_redacted_before_its_tail_is_cut(self, tmp_path: Path) -> None:
        """The 300-character tail could drop a secret's ``api_key=`` label and keep the value it names."""
        secret = "Z9" * 10
        stderr = ["noise " * 100 + f"api_key={secret} " + "y" * (299 - len(secret))]
        runtime = _CodexStreamRuntime(_StubProcess(stdout=_RECONNECT_TURN, stderr=stderr, exit_code=1))
        step = _ToolStep()
        with patch("sova.core.agent_dispatch.get_runtime", return_value=runtime), _stub_preflight():
            with pytest.raises(RuntimeError, match="exited nonzero after its turn completed") as raised:
                await dispatch_prompt(step, "fix it", cwd=tmp_path)

        assert secret not in str(raised.value)


class _UsageRuntime(_StubRuntime):
    """Runtime whose stream reports per-message usage the way ClaudeCodeRuntime's does.

    ``USAGE:<message id>:<model>:<output tokens>:<cache read tokens>`` is one assistant message's usage.
    """

    def parse_output(self, line: str) -> StreamEvent | None:
        if line.startswith("USAGE:"):
            _tag, message_id, model, output_tokens, cache_read = line.split(":")
            usage = StreamUsage(message_id, model, 10, int(output_tokens), int(cache_read), 0)
            return StreamEvent(type="usage", usage=usage)
        if line == "__RESULT__":
            result = LLMResult(
                text="done",
                model="claude-opus-5-5",
                cost_usd=Decimal("0.75"),
                cost_source=CostSource.PRICED,
                output_tokens=4000,
            )
            return StreamEvent(type="result", text="done", result=result)
        return super().parse_output(line)


class _RuntimeBucketUsageRuntime(_UsageRuntime):
    """A usage-reporting runtime that ignores the model it is handed (its spend is the runtime bucket's)."""

    @property
    def honours_model_override(self) -> bool:
        return False


class TestTimeoutBillsStreamedUsage:
    """A dispatch stopped by its timeout still accounts for what the stream reported (issue #1735).

    The CLI is killed before its "result" event, so the attempt used to be recorded at nothing: a 32 minute
    Opus session read as free and never counted against ``agent.max_budget``.
    """

    @staticmethod
    def _ctx(tmp_path: Path) -> ExecutionContext:
        return ExecutionContext(
            project_dir=tmp_path,
            config=ProjectConfig(),
            adapter=AsyncMock(),
            issue_number="1",
            role="developer",
            run_label="test",
        )

    async def _dispatch_until_timeout(
        self,
        tmp_path: Path,
        stdout: list[str],
        *,
        runtime_cls: type[_UsageRuntime] = _UsageRuntime,
        task_type: str | None = None,
        patches: tuple = (),
    ) -> ExecutionContext:
        _write_command(tmp_path, "develop", "Do the thing")
        ctx = self._ctx(tmp_path)
        runtime = runtime_cls(_StubProcess(stdout=stdout, hang=True))
        step = _ToolStep()
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            _stub_preflight(timeout=0.05),
            contextlib.ExitStack() as stack,
        ):
            for extra in patches:
                stack.enter_context(extra)
            with pytest.raises(LLMTimeoutError):
                await dispatch_command(
                    step, "/develop", args="42", cwd=tmp_path, ctx=ctx, timeout=0.05, task_type=task_type
                )
        return ctx

    async def test_streamed_usage_is_billed_as_an_estimate(self, tmp_path: Path) -> None:
        ctx = await self._dispatch_until_timeout(
            tmp_path, ["USAGE:msg_1:claude-opus-5-5:500:20000", "USAGE:msg_2:claude-opus-5-5:700:40000"]
        )

        expected = (
            compute_model_cost("claude-opus-5-5", 10, 500, 20000, 0)[0]
            + compute_model_cost("claude-opus-5-5", 10, 700, 40000, 0)[0]
        )
        assert expected > 0
        assert ctx.cost_usd == expected
        assert ctx.cost_source == CostSource.ESTIMATED
        assert (ctx.output_tokens, ctx.cache_read_tokens) == (1200, 60000)
        assert ctx.provider_model == "claude-opus-5-5"
        assert ctx.runtime_usage is None

    async def test_repeated_usage_of_one_message_counts_once_at_its_latest_value(self, tmp_path: Path) -> None:
        ctx = await self._dispatch_until_timeout(
            tmp_path,
            ["USAGE:msg_1:claude-opus-5-5:5:20000", "USAGE:msg_1:claude-opus-5-5:300:20000"],
        )

        assert (ctx.output_tokens, ctx.cache_read_tokens, ctx.input_tokens) == (300, 20000, 10)

    async def test_a_failing_estimate_never_replaces_the_timeout(self, tmp_path: Path) -> None:
        """Callers classify and retry on LLMTimeoutError, so a bug in the best-effort estimate must not mask it."""
        ctx = await self._dispatch_until_timeout(
            tmp_path,
            ["USAGE:msg_1:claude-opus-5-5:500:20000"],
            patches=(patch("sova.core.agent_dispatch.estimate_streamed_usage", side_effect=ValueError("boom")),),
        )

        assert ctx.cost_usd == Decimal("0")

    async def test_a_runtime_that_ignores_the_model_override_records_the_costlier_model_last(
        self, tmp_path: Path
    ) -> None:
        """The runtime label is overwritten by each bill, so the least expensive share must be billed first."""
        ctx = await self._dispatch_until_timeout(
            tmp_path,
            ["USAGE:msg_1:claude-haiku-5-5:50:0", "USAGE:msg_2:claude-opus-5-5:5000:0"],
            runtime_cls=_RuntimeBucketUsageRuntime,
        )

        opus_cost = compute_model_cost("claude-opus-5-5", 10, 5000, 0, 0)[0]
        haiku_cost = compute_model_cost("claude-haiku-5-5", 10, 50, 0, 0)[0]
        assert ctx.runtime_model == "claude-opus-5-5"
        assert ctx.runtime_cost_usd == opus_cost + haiku_cost
        assert ctx.provider_model is None

    async def test_a_pinned_runtime_model_is_the_reason_recorded_for_the_estimate(self, tmp_path: Path) -> None:
        ctx = await self._dispatch_until_timeout(
            tmp_path,
            ["USAGE:msg_1:claude-opus-5-5:500:20000"],
            patches=(
                patch(
                    "sova.core.agent_dispatch.resolve_runtime_model_pin",
                    return_value=("claude-opus-5-5", "roles.developer_runtime_model"),
                ),
            ),
        )

        assert ctx.runtime_model == "claude-opus-5-5"
        assert ctx.runtime_model_reason == "roles.developer_runtime_model"
        assert ctx.runtime_cost_usd > 0

    async def test_a_usage_only_event_writes_nothing_to_the_output(self, tmp_path: Path) -> None:
        """A thinking-only message reports usage with no display line: it must not become a blank output line."""
        _write_command(tmp_path, "develop", "Do the thing")
        ctx = self._ctx(tmp_path)
        ctx.output_writer = MagicMock()
        ctx.output_writer.should_flush.return_value = False
        runtime = _UsageRuntime(
            _StubProcess(stdout=["the last answer line", "USAGE:msg_1:claude-opus-5-5:500:20000", "__RESULT__"])
        )
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            _stub_preflight(),
        ):
            result = await dispatch_command(_ToolStep(), "/develop", args="42", cwd=tmp_path, ctx=ctx)

        assert [call.args for call in ctx.output_writer.write_line.call_args_list] == [("the last answer line",)]
        assert result.text == "done"


class _ClaudeStreamRuntime(_StubRuntime):
    """A runtime parsing its stdout as ClaudeCodeRuntime does."""

    def parse_output(self, line: str) -> StreamEvent | None:
        from sova.ipc.runtime import ClaudeCodeRuntime

        return ClaudeCodeRuntime().parse_output(line)


def _claude_event(message_id: str, block: dict, *, event_type: str = "assistant", parent: str | None = None) -> str:
    message = {"id": message_id, "content": [block]}
    return _codex_event(type=event_type, parent_tool_use_id=parent, message=message)


def _text(text: str) -> dict:
    return {"type": "text", "text": text}


def _codex_message(text: str) -> str:
    return _codex_event(type="item.completed", item={"id": "item_0", "type": "agent_message", "text": text})


class TestResultCarriesTheAgentsMessages:
    """``LLMResult.messages`` holds each message the agent sent in the dispatch, oldest first (issue #1774)."""

    @pytest.mark.parametrize(
        ("runtime_cls", "stdout", "expected"),
        [
            pytest.param(
                _ClaudeStreamRuntime,
                [
                    # One message arrives as one event per content block, all under its id.
                    _claude_event("msg_1", _text("Part one")),
                    _claude_event("msg_1", {"type": "tool_use", "name": "Bash", "input": {"command": "make lint"}}),
                    _claude_event("msg_1", _text("part two")),
                    _claude_event(
                        "msg_u", {"type": "tool_result", "is_error": True, "content": "boom"}, event_type="user"
                    ),
                    _claude_event("msg_s", _text("subagent text"), parent="toolu_1"),
                    "not json",
                    _codex_event(type="made_up_event", message=3),
                    _claude_event("msg_2", _text("All done.")),
                    _codex_event(type="result", subtype="success", result="All done."),
                ],
                ["Part one\npart two", "All done."],
                id="claude",
            ),
            pytest.param(
                _CodexStreamRuntime,
                [
                    _codex_event(type="thread.started", thread_id="t-1"),
                    _codex_event(type="turn.started"),
                    _codex_message("x " * 3000 + "end of a long message"),
                    _codex_event(
                        type="item.completed",
                        item={"type": "command_execution", "command": "ls", "aggregated_output": "tool output"},
                    ),
                    _codex_event(type="turn.completed", usage={"input_tokens": 1, "output_tokens": 1}),
                    _codex_event(type="turn.started"),
                    _codex_message("Second turn."),
                    _codex_event(type="turn.completed", usage={"input_tokens": 1, "output_tokens": 1}),
                ],
                ["x " * 3000 + "end of a long message", "Second turn."],
                id="codex-across-turns",
            ),
            pytest.param(_StubRuntime, ["a plain line", "__RESULT__"], [], id="runtime-without-messages"),
        ],
    )
    async def test_messages(
        self, tmp_path: Path, runtime_cls: type[_StubRuntime], stdout: list[str], expected: list[str]
    ) -> None:
        runtime = runtime_cls(_StubProcess(stdout=stdout))
        with patch("sova.core.agent_dispatch.get_runtime", return_value=runtime), _stub_preflight():
            result = await dispatch_prompt(_ToolStep(), "fix it", cwd=tmp_path)

        assert result.messages == expected


class _CommittingStep(_ToolStep):
    agent_outside_sandbox = True


def _group_is_running(group: int) -> bool:
    try:
        os.killpg(group, 0)
    except (ProcessLookupError, PermissionError):  # macOS denies a group of zombies
        return False
    # Linux still signals a group of zombies, which stay where no init reaps them: they are dead here.
    listed = subprocess.run(["ps", "-A", "-o", "pgid=,stat="], capture_output=True, text=True, check=False)
    if listed.returncode != 0:
        return True
    rows = (line.split() for line in listed.stdout.splitlines())
    return any(pgid == str(group) and not stat.startswith("Z") for pgid, stat in rows)


class TestRenderAfterASandboxedCall:
    """SOVA regenerates the files a sandboxed agent cannot write, once its call ended (#1800)."""

    RENDER = "cp source.md rendered.md"

    @pytest.fixture
    def worktree(self, tmp_path: Path) -> Path:
        """The run's worktree, whose rendered copy matches its source. The main checkout is ``tmp_path``."""
        root = init_git_project(tmp_path / "worktree")
        for name in ("source.md", "rendered.md"):
            (root / name).write_text("old\n", encoding="utf-8")
        _write_command(root, "develop", "Do the thing")
        git(root, "add", "-A")
        git(root, "commit", "-q", "-m", "chore(core): files")
        return root

    @staticmethod
    def _ctx(worktree: Path | None, *, render_cmd: str = RENDER, sandbox: bool = True) -> ExecutionContext:
        ctx = ExecutionContext(
            project_dir=worktree.parent if worktree is not None else Path("/nonexistent"),
            config=ProjectConfig(render_cmd=render_cmd, agent=AgentConfig(sandbox=sandbox)),
            adapter=AsyncMock(),
            issue_number="42",
            worktree_dir=worktree,
        )
        ctx.output_writer = MagicMock(should_flush=MagicMock(return_value=False), flush=AsyncMock())
        return ctx

    @staticmethod
    def _output(ctx: ExecutionContext) -> str:
        return "\n".join(call.args[0] for call in ctx.output_writer.write_line.call_args_list)

    @staticmethod
    def _edit_source(worktree: Path):  # noqa: ANN205 (an agent turn)
        def edit(_prompt: str) -> None:
            (worktree / "source.md").write_text("new\n", encoding="utf-8")

        return edit

    @staticmethod
    async def _dispatch(
        ctx: ExecutionContext, runtime: AgentRuntime, cwd: Path, *, step: BaseStep | None = None, **kwargs: object
    ) -> LLMResult:
        # What a later read of the worktree's own settings would say: the agent can write that file.
        later = ProjectConfig(render_cmd="touch from-the-worktrees-settings", agent=AgentConfig(sandbox=False))
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            patch("sova.llm.client._try_load_config_async", AsyncMock(return_value=later)),
        ):
            return await dispatch_runtime_prompt(step or _ToolStep(), "fix it", cwd=cwd, ctx=ctx, **kwargs)

    @pytest.mark.parametrize("dispatch", ["command", "prompt"])
    async def test_the_files_are_rendered_and_the_agent_was_told(self, worktree: Path, dispatch: str) -> None:
        ctx = self._ctx(worktree)
        runtime = EditingAgentRuntime(self._edit_source(worktree))
        with patch("sova.core.agent_dispatch.get_runtime", return_value=runtime):
            if dispatch == "command":
                await dispatch_command(_ToolStep(), "/develop", cwd=worktree, ctx=ctx)
            else:
                await dispatch_prompt(_ToolStep(), "fix it", cwd=worktree, ctx=ctx)

        assert (worktree / "rendered.md").read_text(encoding="utf-8") == "new\n"
        assert f"SOVA itself runs `{self.RENDER}`" in runtime.last_spawn["prompt"]
        assert ctx.rendered_paths == {"rendered.md"}
        assert ctx.render_changed_tree is True
        assert "rendered.md" in self._output(ctx)

    @pytest.mark.parametrize(
        ("setup", "step", "kwargs"),
        [
            pytest.param({"sandbox": False}, _ToolStep, {}, id="sandbox-off"),
            pytest.param({}, _CommittingStep, {}, id="step-outside-the-sandbox"),
            pytest.param({"render_cmd": " "}, _ToolStep, {}, id="no-command"),
            pytest.param({}, _ToolStep, {"renders": False}, id="opted-out"),
            pytest.param({}, _ToolStep, {"read_only": True}, id="read-only"),
        ],
    )
    async def test_no_other_call_renders_and_its_prompt_is_unchanged(
        self, worktree: Path, setup: dict, step: type[BaseStep], kwargs: dict
    ) -> None:
        ctx = self._ctx(worktree, **setup)
        ctx.render_changed_tree = True  # left by an earlier call, so it says nothing about this one's own check
        runtime = EditingAgentRuntime(self._edit_source(worktree))
        await self._dispatch(ctx, runtime, worktree, step=step(), **kwargs)

        assert ctx.render_changed_tree is False
        assert runtime.last_spawn["prompt"] == "fix it"
        assert git(worktree, "status", "--porcelain").split() == ["M", "source.md"]

    async def test_a_run_without_a_worktree_never_renders_the_main_checkout(self, worktree: Path) -> None:
        ctx = self._ctx(None)
        ctx.project_dir = worktree
        runtime = EditingAgentRuntime(self._edit_source(worktree))
        await self._dispatch(ctx, runtime, worktree)
        await render_generated_files(ctx, self.RENDER)

        assert runtime.last_spawn["prompt"] == "fix it"
        assert (worktree / "rendered.md").read_text(encoding="utf-8") == "old\n"

    async def test_a_render_with_nothing_to_update_changes_no_file(self, worktree: Path) -> None:
        ctx = self._ctx(worktree)
        await self._dispatch(ctx, EditingAgentRuntime(lambda _prompt: None), worktree)

        assert git(worktree, "status", "--porcelain") == ""
        assert (ctx.render_changed_tree, ctx.rendered_paths) == (False, set())

    @pytest.mark.parametrize(
        ("command", "reason", "output"),
        [
            pytest.param(
                "cp source.md rendered.md; echo no such rule; exit 2", "exit code 2", "no such rule", id="fails"
            ),
            pytest.param("cp source.md rendered.md; echo half way; sleep 60", "timed out", "half way", id="times-out"),
        ],
    )
    async def test_a_failed_render_is_reported_and_leaves_the_result_and_its_files(
        self, worktree: Path, command: str, reason: str, output: str
    ) -> None:
        ctx = self._ctx(worktree, render_cmd=command)
        with patch("sova.core.render.RENDER_TIMEOUT_SECONDS", 1.0), capture_logs() as logs:
            result = await self._dispatch(ctx, EditingAgentRuntime(self._edit_source(worktree)), worktree)

        assert result.text == "done"
        (failure,) = [entry for entry in logs if entry["event"] == "render.failed"]
        assert reason in failure["reason"]
        assert failure["output"] == output
        assert reason in self._output(ctx)
        assert output in self._output(ctx)
        assert ctx.rendered_paths == {"rendered.md"}
        assert ctx.render_changed_tree is True

    async def test_a_render_that_cannot_start_leaves_the_result(self, worktree: Path) -> None:
        ctx = self._ctx(worktree)
        with patch("sova.core.render.run", AsyncMock(side_effect=OSError("no sh"))):
            result = await self._dispatch(ctx, EditingAgentRuntime(lambda _prompt: None), worktree)

        assert result.text == "done"
        assert "could not run (no sh)" in self._output(ctx)

    async def test_a_failed_render_without_an_output_file_is_still_reported(self, worktree: Path) -> None:
        ctx = self._ctx(worktree)
        with patch("sova.core.render.run", AsyncMock(return_value=ShellResult(returncode=2, stdout="", stderr=""))):
            result = await self._dispatch(ctx, EditingAgentRuntime(lambda _prompt: None), worktree)

        assert result.text == "done"
        assert "failed with exit code 2" in self._output(ctx)

    @pytest.mark.parametrize("unreadable", [None, OSError("gone")], ids=["git-fails", "read-raises"])
    async def test_an_unreadable_worktree_counts_as_changed(self, worktree: Path, unreadable: OSError | None) -> None:
        ctx = self._ctx(worktree)
        with patch("sova.core.render.worktree_path_states", AsyncMock(side_effect=[{}, unreadable, unreadable])):
            await self._dispatch(ctx, EditingAgentRuntime(lambda _prompt: None), worktree)

        assert ctx.render_changed_tree is True
        assert "could not list what" in self._output(ctx)

    async def test_a_read_that_fails_once_is_tried_again(self, worktree: Path) -> None:
        ctx = self._ctx(worktree)
        reads = AsyncMock(side_effect=[{}, None, {"rendered.md": "new"}])
        with patch("sova.core.render.worktree_path_states", reads):
            await self._dispatch(ctx, EditingAgentRuntime(lambda _prompt: None), worktree)

        assert ctx.rendered_paths == {"rendered.md"}

    @pytest.mark.parametrize("walks_models", [True, False])
    @pytest.mark.parametrize(
        ("failure", "rendered"),
        [
            pytest.param(RateLimitError("rate limit"), "new\n", id="error"),
            pytest.param(asyncio.CancelledError(), "old\n", id="cancelled"),
            pytest.param(SandboxUnavailableError("no sandbox"), "old\n", id="agent-never-started"),
        ],
    )
    async def test_the_edits_of_a_failed_call_are_rendered_when_the_agent_ran_and_was_not_cancelled(
        self, worktree: Path, failure: BaseException, rendered: str, walks_models: bool
    ) -> None:
        def fail(_prompt: str) -> None:
            (worktree / "source.md").write_text("new\n", encoding="utf-8")
            raise failure

        ctx = self._ctx(worktree)
        runtime = EditingAgentRuntime(fail)
        with (
            patch.object(EditingAgentRuntime, "honours_model_override", walks_models),
            pytest.raises(type(failure)) as raised,
        ):
            await self._dispatch(ctx, runtime, worktree)

        assert raised.value is failure
        assert (worktree / "rendered.md").read_text(encoding="utf-8") == rendered
        assert ctx.rendered_paths == ({"rendered.md"} if rendered == "new\n" else set())

    async def test_a_cancelled_render_leaves_no_process_and_its_turn_is_billed(self, worktree: Path) -> None:
        ctx = self._ctx(worktree, render_cmd="echo $$ > pid.tmp && mv pid.tmp pid && sleep 60; true")
        runtime = EditingAgentRuntime(lambda _prompt: None, cost_usd="0.25")
        task = asyncio.create_task(self._dispatch(ctx, runtime, worktree))
        async with asyncio.timeout(20):
            while not (worktree / "pid").exists():
                await asyncio.sleep(0.01)
        group = os.getpgid(int((worktree / "pid").read_text(encoding="utf-8")))
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        # The kill was sent, but a child of the reaped shell takes a moment to go.
        async with asyncio.timeout(20):
            while _group_is_running(group):
                await asyncio.sleep(0.01)
        assert ctx.cost_usd == Decimal("0.25")
        assert ctx.render_changed_tree is True
