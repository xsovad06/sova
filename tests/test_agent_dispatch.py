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
    about the dispatch boundary; that the pre-flight runs at all is asserted
    separately in ``test_preflight_applies_to_tool_path``.
    """
    return patch(
        "sova.core.agent_dispatch.client.prepare_invocation",
        new_callable=AsyncMock,
        return_value=(None, model, timeout),
    )


class TestDispatchTextOnly:
    async def test_delegates_to_llm_client_invoke_command(self, tmp_path: Path) -> None:
        step = _TextOnlyStep()
        with patch("sova.core.agent_dispatch.client.invoke_command", new_callable=AsyncMock) as mock_invoke:
            mock_invoke.return_value = LLMResult(text="hi", model="m")
            result = await dispatch_command(
                step,
                "/triage",
                args="42",
                model="m",
                task_type="triage",
                cwd=str(tmp_path / "project"),
                timeout=30,
            )
        assert result.text == "hi"
        mock_invoke.assert_awaited_once_with(
            "/triage",
            "42",
            model="m",
            fallback_model=None,
            task_type="triage",
            cwd=str(tmp_path / "project"),
            max_budget_usd=None,
            timeout=30,
        )

    async def test_never_touches_agent_runtime(self) -> None:
        step = _TextOnlyStep()
        with (
            patch("sova.core.agent_dispatch.client.invoke_command", new_callable=AsyncMock) as mock_invoke,
            patch("sova.core.agent_dispatch.get_runtime") as mock_get_runtime,
        ):
            mock_invoke.return_value = LLMResult(text="hi", model="m")
            await dispatch_command(step, "/triage", args="42")
        mock_get_runtime.assert_not_called()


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

    async def test_missing_command_file_raises(self, tmp_path: Path) -> None:
        step = _ToolStep()
        runtime = _StubRuntime(_StubProcess())
        with patch("sova.core.agent_dispatch.get_runtime", return_value=runtime):
            # Same RuntimeError the LLMProvider path raises for a missing command;
            # not an AgentRuntimeUnavailableError, which means the runtime itself.
            with pytest.raises(RuntimeError, match="not found"):
                await dispatch_command(step, "/develop", args="42", cwd=tmp_path)

    async def test_happy_path_spawns_runtime_with_resolved_command_body(self, tmp_path: Path) -> None:
        _write_command(tmp_path, "develop", "Do the thing for issue")
        step = _ToolStep()
        process = _StubProcess(stdout=["__RESULT__"])
        runtime = _StubRuntime(process)
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            _stub_preflight("routed-model", 30.0),
        ):
            result = await dispatch_command(
                step,
                "/develop",
                args="42",
                model="opus",
                fallback_model="sonnet",
                max_budget_usd=Decimal("5"),
                cwd=tmp_path,
                timeout=30,
            )

        assert result.text == "done"
        assert result.model == "stub-model"
        spawn_call = runtime.spawn_calls[0]
        assert "Do the thing for issue" in spawn_call["prompt"]
        assert "42" in spawn_call["prompt"]
        assert spawn_call["model"] == "routed-model"
        assert spawn_call["fallback_model"] == "sonnet"
        assert spawn_call["max_budget_usd"] == Decimal("5")

    async def test_spawn_env_marks_pipeline_dispatch(self, tmp_path: Path, monkeypatch) -> None:
        """A command's own full-check instruction (develop.md, review.md, pr.md) tells
        a reused check apart from a fresh one via SOVA_PIPELINE_STAGE in its own shell
        env, so the spawned agent process must inherit it from every dispatch_command()
        call, regardless of what the parent process's own environment already has."""
        monkeypatch.delenv("SOVA_PIPELINE_STAGE", raising=False)
        _write_command(tmp_path, "develop", "Do the thing for issue")
        step = _ToolStep()
        process = _StubProcess(stdout=["__RESULT__"])
        runtime = _StubRuntime(process)
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            _stub_preflight("routed-model", 30.0),
        ):
            await dispatch_command(step, "/develop", args="42", cwd=tmp_path)

        spawn_call = runtime.spawn_calls[0]
        assert spawn_call["env"]["SOVA_PIPELINE_STAGE"] == "1"

    @pytest.mark.parametrize(
        ("operator_value", "expected"),
        [pytest.param(None, "5", id="testing.check_workers"), pytest.param("9", "9", id="operator value wins")],
    )
    async def test_spawn_env_caps_pytest_workers(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operator_value: str | None, expected: str
    ) -> None:
        """The agent's own `make check` runs `-n auto`, so it must see SOVA's share of the cores."""
        from sova.config import models as config_models

        if operator_value is None:
            monkeypatch.delenv("PYTEST_XDIST_AUTO_NUM_WORKERS", raising=False)
        else:
            monkeypatch.setenv("PYTEST_XDIST_AUTO_NUM_WORKERS", operator_value)
        _write_command(tmp_path, "develop", "Do the thing for issue")
        process = _StubProcess(stdout=["__RESULT__"])
        runtime = _StubRuntime(process)
        ctx = ExecutionContext(
            project_dir=tmp_path,
            config=ProjectConfig(testing=config_models.TestingConfig(check_workers=5)),
            adapter=AsyncMock(),
            issue_number="1",
            role="developer",
        )
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            _stub_preflight("routed-model", 30.0),
        ):
            await dispatch_command(_ToolStep(), "/develop", args="42", cwd=tmp_path, ctx=ctx)

        assert runtime.spawn_calls[0]["env"]["PYTEST_XDIST_AUTO_NUM_WORKERS"] == expected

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

    async def test_preflight_applies_to_tool_path(self, tmp_path: Path) -> None:
        """The AgentRuntime path bypasses the invoke* entry points, so it has to
        run their shared pre-flight itself: the runaway call guard, llm.routing
        task-type routing, alias resolution and the config timeout default."""
        _write_command(tmp_path, "develop", "Do the thing")
        step = _ToolStep()
        runtime = _StubRuntime(_StubProcess(stdout=["__RESULT__"]))
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            _stub_preflight("routed-model", 42.0) as mock_preflight,
        ):
            await dispatch_command(step, "/develop", args="42", model="opus", task_type="develop", cwd=tmp_path)

        mock_preflight.assert_awaited_once_with(model="opus", task_type="develop", timeout=None, cwd=tmp_path)
        assert runtime.spawn_calls[0]["model"] == "routed-model"

    async def test_arguments_placeholder_is_substituted_in_place(self, tmp_path: Path) -> None:
        """The CLI substitutes $ARGUMENTS when it expands a /command; the runtime
        path spawns the body literally, so it must substitute too. Appending
        instead would leave the agent reading a bare placeholder as its task."""
        _write_command(tmp_path, "develop", "**Task**: $ARGUMENTS\n\nNow follow the steps.")
        step = _ToolStep()
        runtime = _StubRuntime(_StubProcess(stdout=["__RESULT__"]))
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            _stub_preflight(),
        ):
            await dispatch_command(step, "/develop", args="issue 42", cwd=tmp_path)

        prompt = runtime.spawn_calls[0]["prompt"]
        assert "$ARGUMENTS" not in prompt
        assert "**Task**: issue 42" in prompt
        assert prompt.endswith("Now follow the steps.")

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

    async def test_frontmatter_is_stripped_from_prompt(self, tmp_path: Path) -> None:
        _write_command(tmp_path, "develop", "Body text only")
        step = _ToolStep()
        process = _StubProcess(stdout=["__RESULT__"])
        runtime = _StubRuntime(process)
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            _stub_preflight(),
        ):
            await dispatch_command(step, "/develop", cwd=tmp_path)
        prompt = runtime.spawn_calls[0]["prompt"]
        assert "name: develop" not in prompt
        assert "Body text only" in prompt


class TestPipelineStepStart:
    """Every dispatch tells the runtime that a pipeline step starts the agent, and for which project (#1766)."""

    @pytest.mark.parametrize("dispatch", ["command", "prompt"])
    async def test_a_step_says_so_and_passes_the_project_config(self, tmp_path: Path, dispatch: str) -> None:
        commands = tmp_path / ".claude" / "commands"
        commands.mkdir(parents=True)
        (commands / "develop.md").write_text("Do the thing", encoding="utf-8")
        runtime = _StubRuntime(_StubProcess(stdout=["__RESULT__"]))
        cfg = ProjectConfig(agent=AgentConfig(inherit_mcp_servers=True))
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            patch("sova.llm.client._try_load_config_async", AsyncMock(return_value=cfg)),
        ):
            if dispatch == "command":
                await dispatch_command(_ToolStep(), "/develop", cwd=tmp_path)
            else:
                await dispatch_prompt(_ToolStep(), "fix the failing checks", cwd=tmp_path)

        assert runtime.spawn_calls[0]["pipeline_step"] is True
        assert runtime.spawn_calls[0]["sandboxable"] is True
        assert runtime.spawn_calls[0]["config"] is cfg

    @pytest.mark.parametrize("dispatch", ["command", "prompt"])
    async def test_a_step_that_declares_it_starts_outside_the_sandbox(self, tmp_path: Path, dispatch: str) -> None:
        class CommittingStep(_ToolStep):
            agent_outside_sandbox = True

        commands = tmp_path / ".claude" / "commands"
        commands.mkdir(parents=True)
        (commands / "develop.md").write_text("Do the thing", encoding="utf-8")
        runtime = _StubRuntime(_StubProcess(stdout=["__RESULT__"]))
        with patch("sova.core.agent_dispatch.get_runtime", return_value=runtime):
            if dispatch == "command":
                await dispatch_command(CommittingStep(), "/develop", cwd=tmp_path)
            else:
                await dispatch_prompt(CommittingStep(), "fix the failing checks", cwd=tmp_path)

        assert runtime.spawn_calls[0]["sandboxable"] is False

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

    @pytest.mark.parametrize(
        "later",
        [None, ProjectConfig(agent=AgentConfig(sandbox=False, inherit_mcp_servers=True))],
        ids=["unreadable", "loosened"],
    )
    async def test_a_runs_agent_starts_with_the_runs_config_never_a_later_read(
        self, tmp_path: Path, later: ProjectConfig | None
    ) -> None:
        """The later read follows cwd, so the worktree's own sova.toml or a read without the database can loosen it."""
        runtime = _StubRuntime(_StubProcess(stdout=["__RESULT__"]))
        run_config = ProjectConfig(agent=AgentConfig(sandbox=True))
        ctx = ExecutionContext(issue_number="42", project_dir=tmp_path, config=run_config, adapter=MagicMock())
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            patch("sova.llm.client._try_load_config_async", AsyncMock(return_value=later)),
        ):
            await dispatch_prompt(_ToolStep(), "fix the failing checks", cwd=tmp_path, ctx=ctx)

        assert runtime.spawn_calls[0]["config"] is ctx.config

    async def test_a_caller_with_no_run_context_passes_the_runs_config(self, tmp_path: Path) -> None:
        """Conflict resolution reads the project's config itself but starts with the one its run started with."""
        runtime = _StubRuntime(_StubProcess(stdout=["__RESULT__"]))
        run_config = ProjectConfig(agent=AgentConfig(sandbox=True))
        with (
            patch("sova.core.agent_dispatch.create_runtime", return_value=runtime),
            patch("sova.llm.client._try_load_config_async", AsyncMock(return_value=ProjectConfig())),
        ):
            await dispatch_runtime_prompt(
                _ToolStep(), "resolve", cwd=tmp_path, config_dir=tmp_path, run_config=run_config
            )

        assert runtime.spawn_calls[0]["config"] is run_config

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

    async def test_the_runs_config_picks_the_runtime_too(self, tmp_path: Path) -> None:
        """A runtime chosen from a later read could ignore the run's agent.sandbox."""
        runtime = _StubRuntime(_StubProcess(stdout=["__RESULT__"]))
        run_config = ProjectConfig(agent=AgentConfig(sandbox=True, runtime="claude-code"))
        later = ProjectConfig(agent=AgentConfig(runtime="aider"))
        with (
            patch("sova.core.agent_dispatch.create_runtime", return_value=runtime) as create,
            patch("sova.llm.client._try_load_config_async", AsyncMock(return_value=later)),
        ):
            await dispatch_runtime_prompt(
                _ToolStep(), "resolve", cwd=tmp_path, config_dir=tmp_path, run_config=run_config
            )

        assert create.call_args.args[0] == "claude-code"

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

    @pytest.mark.parametrize("keeps", [False, True], ids=["lean step", "full toolset step"])
    async def test_a_step_that_keeps_the_full_toolset_does_not_start_lean(self, tmp_path: Path, keeps: bool) -> None:
        """Research on a text-only provider reads the web, so it must not get the pipeline step's tool limit."""
        runtime = _StubRuntime(_StubProcess(stdout=["__RESULT__"]))
        step = _ToolStep()
        step.agent_keeps_full_toolset = keeps
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            patch("sova.llm.client._try_load_config_async", AsyncMock(return_value=ProjectConfig())),
        ):
            await dispatch_runtime_prompt(step, "research", cwd=tmp_path)

        assert runtime.spawn_calls[0]["pipeline_step"] is not keeps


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

    async def test_runtime_prompt_reads_project_config_while_editing_worktree(self, tmp_path: Path) -> None:
        project_dir = tmp_path / "project"
        worktree = project_dir / ".claude" / "worktrees" / "1418"
        worktree.mkdir(parents=True)
        global_runtime = _StubRuntime(_StubProcess())
        project_runtime = _StubRuntime(_StubProcess(stdout=["__RESULT__"]))
        cfg = ProjectConfig(agent=AgentConfig(runtime="codex"))
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=global_runtime),
            patch("sova.core.agent_dispatch.create_runtime", return_value=project_runtime) as create,
            patch(
                "sova.core.agent_dispatch.client.prepare_invocation",
                new_callable=AsyncMock,
                return_value=(cfg, "routed-model", 60.0),
            ) as preflight,
        ):
            result = await dispatch_runtime_prompt(
                _ToolStep(), "resolve conflicts", cwd=worktree, config_dir=project_dir
            )

        assert result.text == "done"
        assert preflight.await_args.kwargs["cwd"] == project_dir
        create.assert_called_once_with("codex", codex=cfg.codex)
        assert not global_runtime.spawn_calls
        assert project_runtime.spawn_calls[0]["cwd"] == worktree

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

    async def test_tool_step_fails_fast_when_runtime_unavailable(self, tmp_path: Path) -> None:
        step = _ToolStep()
        runtime = _StubRuntime(_StubProcess(), available=False, detail="claude CLI not found")
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            patch("sova.core.agent_dispatch.client.invoke", new_callable=AsyncMock) as mock_invoke,
        ):
            with pytest.raises(AgentRuntimeUnavailableError, match="claude CLI not found"):
                await dispatch_prompt(step, "fix it", cwd=str(tmp_path / "project"))
        mock_invoke.assert_not_called()

    async def test_timeout_raises_llm_timeout_error(self, tmp_path: Path) -> None:
        """format_fix_llm_failure() tags a timeout distinctly from a generic
        failure, so the runtime path must raise LLMTimeoutError like invoke()."""
        step = _ToolStep()
        process = _StubProcess(hang=True)
        runtime = _StubRuntime(process)
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            _stub_preflight(timeout=0.05),
        ):
            with pytest.raises(LLMTimeoutError):
                await dispatch_prompt(step, "fix it", cwd=tmp_path, timeout=0.05)
        assert process.stop_calls[0]["cause"] == "agent_dispatch_timeout"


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

    async def test_error_result_event_is_raised_not_returned(self, tmp_path: Path) -> None:
        _write_command(tmp_path, "develop", "Do the thing")
        step = _ToolStep()
        runtime = _ErrorResultRuntime(_StubProcess(stdout=["__RESULT__"]))
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            _stub_preflight(),
        ):
            # Classified from the reported detail, like the LLMProvider path.
            with pytest.raises(RateLimitError, match="rate_limit"):
                await dispatch_command(step, "/develop", args="42", cwd=tmp_path)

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

    async def test_unpinned_model_honouring_runtime_failure_is_not_tagged(self, tmp_path: Path) -> None:
        _write_command(tmp_path, "develop", "Do the thing")
        step = _ToolStep()
        runtime = _ErrorResultRuntime(_StubProcess(stdout=["__RESULT__"]))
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
            with pytest.raises(RateLimitError):
                await dispatch_command(step, "/develop", args="42", cwd=tmp_path, ctx=ctx)

        assert ctx.cost_usd == Decimal("0.05")
        assert ctx.runtime_usage is None
        assert ctx.runtime_cost_usd == Decimal("0")
        assert ctx.runtime_model is None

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

    async def test_pinned_model_honouring_runtime_failure_is_tagged(self, tmp_path: Path) -> None:
        """A role-level runtime pin must retain attribution on the failure path too."""
        _write_command(tmp_path, "develop", "Do the thing")
        step = _ToolStep()
        runtime = _ErrorResultRuntime(_StubProcess(stdout=["__RESULT__"]))
        ctx = ExecutionContext(
            project_dir=tmp_path,
            config=ProjectConfig(roles=RolesConfig(developer_runtime_model="claude-sonnet-5")),
            adapter=AsyncMock(),
            issue_number="1",
            role="developer",
            run_label="test",
        )
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            _stub_preflight(model="routed-model"),
        ):
            with pytest.raises(RateLimitError):
                await dispatch_command(step, "/develop", args="42", cwd=tmp_path, ctx=ctx)

        assert ctx.cost_usd == Decimal("0.05")
        assert ctx.runtime_cost_usd == Decimal("0.05")
        assert ctx.runtime_model == "stub-model"
        assert ctx.runtime_model_reason == "role:developer runtime pin->claude-sonnet-5"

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

    async def test_no_result_event_falls_back_to_stderr_without_leading_warnings(self, tmp_path: Path) -> None:
        _write_command(tmp_path, "develop", "Do the thing")
        step = _ToolStep()
        process = _StubProcess(stdout=[], stderr=["Warning: deprecated flag", "real error: bad config"], exit_code=1)
        runtime = _StubRuntime(process)
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            _stub_preflight(),
        ):
            with pytest.raises(LLMInvocationError, match="real error: bad config") as excinfo:
                await dispatch_command(step, "/develop", args="42", cwd=tmp_path)
        assert "Warning: deprecated flag" not in str(excinfo.value)

    async def test_decoded_agent_output_is_not_taken_for_the_failure(self, tmp_path: Path) -> None:
        """A tool call naming "rate_limit" must not classify a crash with no result event as a rate limit."""

        class _ChatterRuntime(_StubRuntime):
            def parse_output(self, line: str) -> StreamEvent | None:
                return StreamEvent(type="content", text=line, lines=[line])

        _write_command(tmp_path, "develop", "Do the thing")
        step = _ToolStep()
        process = _StubProcess(stdout=["[Grep] rate_limit"], exit_code=1)
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=_ChatterRuntime(process)),
            _stub_preflight(),
        ):
            with pytest.raises(LLMInvocationError, match="without a terminal result event") as excinfo:
                await dispatch_command(step, "/develop", args="42", cwd=tmp_path)
        assert type(excinfo.value) is LLMInvocationError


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

    async def test_positive_budget_is_passed_through_unchanged(self, tmp_path: Path) -> None:
        _write_command(tmp_path, "develop", "Do the thing")
        step = _ToolStep()
        runtime = _StubRuntime(_StubProcess(stdout=["__RESULT__"]))
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            _stub_preflight(),
        ):
            await dispatch_command(step, "/develop", args="42", cwd=tmp_path, max_budget_usd=Decimal("3"))
        assert runtime.spawn_calls[0]["max_budget_usd"] == Decimal("3")

    async def test_prompt_path_checks_the_budget_too(self, tmp_path: Path) -> None:
        step = _ToolStep()
        runtime = _StubRuntime(_StubProcess(stdout=["__RESULT__"]))
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            _stub_preflight(),
        ):
            with pytest.raises(BillingError):
                await dispatch_prompt(step, "fix it", cwd=tmp_path, max_budget_usd=Decimal("-1"))
        assert not runtime.spawn_calls


class TestRuntimeModelFallback:
    """``agent.fallback_models`` has to apply to the tool path as well: without
    the shared chain walk, a rate-limited primary failed the whole step."""

    async def test_chain_advances_to_the_next_candidate(self, tmp_path: Path) -> None:
        _write_command(tmp_path, "develop", "Do the thing")
        step = _ToolStep()
        runtime = _FlakyModelRuntime(_StubProcess(stdout=["__RESULT__"]), failing_model="primary")
        cfg = _config_with_fallbacks("backup")
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            patch(
                "sova.core.agent_dispatch.client.prepare_invocation",
                new_callable=AsyncMock,
                return_value=(cfg, "primary", 900.0),
            ),
        ):
            result = await dispatch_command(step, "/develop", args="42", cwd=tmp_path)

        assert result.text == "done"
        assert [call["model"] for call in runtime.spawn_calls] == ["primary", "backup"]
        # Each hop is handed the next candidate as its own runtime-level fallback.
        assert runtime.spawn_calls[0]["fallback_model"] == "backup"

    async def test_single_candidate_chain_keeps_the_caller_fallback(self, tmp_path: Path) -> None:
        _write_command(tmp_path, "develop", "Do the thing")
        step = _ToolStep()
        runtime = _StubRuntime(_StubProcess(stdout=["__RESULT__"]))
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            patch(
                "sova.core.agent_dispatch.client.prepare_invocation",
                new_callable=AsyncMock,
                return_value=(_config_with_fallbacks(), "primary", 900.0),
            ),
        ):
            await dispatch_command(step, "/develop", args="42", fallback_model="caller-hop", cwd=tmp_path)

        assert runtime.spawn_calls[0]["fallback_model"] == "caller-hop"

    async def test_chain_walk_never_constructs_an_llm_provider(self, tmp_path: Path) -> None:
        """The executor here is runtime.spawn(), not the configured LLMProvider.

        Reaching for one just to de-duplicate/availability-filter the chain
        would pay for a provider construction the runtime path has no other
        use for, and a provider that fails to construct (e.g. a misconfigured
        optional dependency) would then fail a tool-using step whose runtime
        is perfectly healthy.
        """
        _write_command(tmp_path, "develop", "Do the thing")
        step = _ToolStep()
        runtime = _FlakyModelRuntime(_StubProcess(stdout=["__RESULT__"]), failing_model="primary")
        cfg = _config_with_fallbacks("backup")
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            patch(
                "sova.core.agent_dispatch.client.prepare_invocation",
                new_callable=AsyncMock,
                return_value=(cfg, "primary", 900.0),
            ),
            patch("sova.llm.client.get_provider", side_effect=AssertionError("must not construct a provider")),
        ):
            result = await dispatch_command(step, "/develop", args="42", cwd=tmp_path)

        assert result.text == "done"
        assert [call["model"] for call in runtime.spawn_calls] == ["primary", "backup"]


class TestAssemblePromptArgumentsPlaceholder:
    """``$ARGUMENTS`` substitution must hit only the real slot, not a
    backtick-quoted prose reference back to it (develop.md has both)."""

    def test_real_develop_command_substitutes_args_exactly_once(self) -> None:
        from sova.core.agent_dispatch import _assemble_prompt

        repo_root = Path(__file__).resolve().parent.parent
        body = (repo_root / ".claude" / "commands" / "develop.md").read_text(encoding="utf-8")
        # Strip YAML frontmatter the way _resolve_command_body() does.
        if body.startswith("---"):
            _, _, body = body.partition("---\n")
            _, _, body = body.partition("---\n")
        args = "42\n\n## Spec Context\nSome spec body text."

        prompt = _assemble_prompt(body, args)

        assert prompt.count(args) == 1
        assert "`$ARGUMENTS`" in prompt  # the backtick-quoted prose references survive untouched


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

    def test_none_model_passes_through(self) -> None:
        from sova.core.agent_dispatch import _sanitize_model_for_claude_cli

        assert _sanitize_model_for_claude_cli(None) is None

    def test_plain_model_passes_through_unchanged(self) -> None:
        from sova.core.agent_dispatch import _sanitize_model_for_claude_cli

        assert _sanitize_model_for_claude_cli("claude-sonnet-4-5") == "claude-sonnet-4-5"

    def test_vertex_prefix_is_stripped(self) -> None:
        """vertex_ai/ is the one litellm prefix whose bare id is still a real Claude model id."""
        from sova.core.agent_dispatch import _sanitize_model_for_claude_cli

        assert _sanitize_model_for_claude_cli("vertex_ai/claude-sonnet-4-5@20250929") == "claude-sonnet-4-5@20250929"

    @pytest.mark.parametrize("model", ["ollama/qwen3:32b", "openai/gpt-4", "gemini/gemini-pro", "mistral/large"])
    def test_foreign_vendor_prefix_raises(self, model: str) -> None:
        from sova.core.agent_dispatch import AgentRuntimeUnavailableError, _sanitize_model_for_claude_cli

        with pytest.raises(AgentRuntimeUnavailableError, match="cannot serve"):
            _sanitize_model_for_claude_cli(model)

    def test_sanitize_for_runtime_only_applies_to_claude_code(self) -> None:
        """A non-claude-code runtime (e.g. Codex) accepts a different dialect."""
        from sova.core.agent_dispatch import _sanitize_model_for_runtime

        runtime = _StubRuntime(_StubProcess())
        assert runtime.name != "claude-code"
        assert _sanitize_model_for_runtime(runtime, "ollama/qwen3:32b") == "ollama/qwen3:32b"


class _ClaudeCodeNamedRuntime(_StubRuntime):
    """Runtime double whose ``name`` matches the real ClaudeCodeRuntime's.

    ``_sanitize_model_for_runtime()`` only applies to a runtime actually
    named "claude-code" (the one that spawns a bare ``claude --model`` CLI).
    """

    @property
    def name(self) -> str:
        return "claude-code"


class TestDispatchSanitizesVendorPrefixedModel:
    """The tool path must fail fast on a litellm-dialect model, not hand it
    to the Claude CLI and let the spawned process fail opaquely."""

    async def test_vertex_prefixed_model_is_stripped_before_spawn(self, tmp_path: Path) -> None:
        _write_command(tmp_path, "develop", "Do the thing")
        step = _ToolStep()
        runtime = _ClaudeCodeNamedRuntime(_StubProcess(stdout=["__RESULT__"]))
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            _stub_preflight(model="vertex_ai/claude-sonnet-4-5@20250929"),
        ):
            await dispatch_command(step, "/develop", args="42", cwd=tmp_path)

        assert runtime.spawn_calls[0]["model"] == "claude-sonnet-4-5@20250929"

    async def test_foreign_vendor_model_raises_before_spawn(self, tmp_path: Path) -> None:
        _write_command(tmp_path, "develop", "Do the thing")
        step = _ToolStep()
        runtime = _ClaudeCodeNamedRuntime(_StubProcess(stdout=["__RESULT__"]))
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            _stub_preflight(model="ollama/qwen3:32b"),
        ):
            with pytest.raises(AgentRuntimeUnavailableError, match="cannot serve"):
                await dispatch_command(step, "/develop", args="42", cwd=tmp_path)
        assert not runtime.spawn_calls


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

    async def test_fallback_models_configured_but_only_one_spawn_happens(self, tmp_path: Path) -> None:
        _write_command(tmp_path, "develop", "Do the thing")
        step = _ToolStep()
        runtime = _ModelIgnoringRuntime(_StubProcess(stdout=["__RESULT__"]))
        cfg = _config_with_fallbacks("backup-one", "backup-two")
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            patch(
                "sova.core.agent_dispatch.client.prepare_invocation",
                new_callable=AsyncMock,
                return_value=(cfg, "primary", 900.0),
            ),
        ):
            result = await dispatch_command(step, "/develop", args="42", cwd=tmp_path)

        assert result.text == "done"
        assert len(runtime.spawn_calls) == 1
        assert runtime.spawn_calls[0]["model"] == "primary"

    async def test_default_runtime_still_honours_model_override(self, tmp_path: Path) -> None:
        """Sanity check: _StubRuntime (matching ClaudeCodeRuntime) is unaffected."""
        runtime = _StubRuntime(_StubProcess())
        assert runtime.honours_model_override is True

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

    async def test_model_honouring_runtime_leaves_its_result_untagged(self, tmp_path: Path) -> None:
        """Claude Code runs the model SOVA chose and reports a priced cost, so its
        result belongs on the provider record under resolved_model."""
        _write_command(tmp_path, "develop", "Do the thing")
        runtime = _StubRuntime(_StubProcess(stdout=["__RESULT__"]))
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            _stub_preflight(),
        ):
            result = await dispatch_command(_ToolStep(), "/develop", args="42", cwd=tmp_path)

        assert result.runtime_name is None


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

    async def test_chain_still_advances_when_the_tree_is_untouched(self, tmp_path: Path) -> None:
        """A clean-failure attempt (no edits) must still be allowed to fall back."""
        from sova.utils.shell import run

        await run("git", "init", cwd=tmp_path)
        await run("git", "config", "user.email", "test@example.com", cwd=tmp_path)
        await run("git", "config", "user.name", "Test", cwd=tmp_path)
        (tmp_path / "README.md").write_text("initial\n", encoding="utf-8")
        await run("git", "add", "README.md", cwd=tmp_path)
        await run("git", "commit", "-m", "initial", cwd=tmp_path)

        _write_command(tmp_path, "develop", "Do the thing")
        step = _ToolStep()
        runtime = _FlakyModelRuntime(_StubProcess(stdout=["__RESULT__"]), failing_model="primary")
        cfg = _config_with_fallbacks("backup")
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            patch(
                "sova.core.agent_dispatch.client.prepare_invocation",
                new_callable=AsyncMock,
                return_value=(cfg, "primary", 900.0),
            ),
        ):
            result = await dispatch_command(step, "/develop", args="42", cwd=tmp_path)

        assert result.text == "done"
        assert [call["model"] for call in runtime.spawn_calls] == ["primary", "backup"]


class TestOutputSinkFeedsContentEvents:
    """A long tool-using step must be observable before it finishes, not
    silent until the terminal result event arrives."""

    async def test_content_events_are_written_to_ctx_output_writer(self, tmp_path: Path) -> None:
        _write_command(tmp_path, "develop", "Do the thing")
        step = _ToolStep()
        process = _StubProcess(stdout=["first line", "second line", "__RESULT__"])
        runtime = _StubRuntime(process)

        written: list[str] = []

        class _FakeOutputWriter:
            def write_line(self, text: str) -> None:
                written.append(text)

            def should_flush(self) -> bool:
                return False

            async def flush(self) -> None:
                raise AssertionError("flush should not be called when should_flush() is False")

        ctx = ExecutionContext(
            project_dir=tmp_path,
            config=ProjectConfig(),
            adapter=AsyncMock(),
            issue_number="1",
            role="developer",
            run_label="test",
        )
        ctx.output_writer = _FakeOutputWriter()  # type: ignore[assignment]

        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            _stub_preflight(),
        ):
            await dispatch_command(step, "/develop", args="42", cwd=tmp_path, ctx=ctx)

        assert written == ["first line", "second line"]

    async def test_a_multi_line_event_is_written_one_row_per_line(self, tmp_path: Path) -> None:
        """An event carrying several display lines writes each as its own row, never the joined text."""

        class _MultiLineRuntime(_StubRuntime):
            def parse_output(self, line: str) -> StreamEvent | None:
                if line == "__RESULT__":
                    return super().parse_output(line)
                return StreamEvent(type="content", text="a\nb", lines=["a", "b"])

        _write_command(tmp_path, "develop", "Do the thing")
        written: list[str] = []

        class _FakeOutputWriter:
            def write_line(self, text: str) -> None:
                written.append(text)

            def should_flush(self) -> bool:
                return False

        ctx = ExecutionContext(
            project_dir=tmp_path,
            config=ProjectConfig(),
            adapter=AsyncMock(),
            issue_number="1",
            role="developer",
            run_label="test",
        )
        ctx.output_writer = _FakeOutputWriter()  # type: ignore[assignment]
        runtime = _MultiLineRuntime(_StubProcess(stdout=["event", "__RESULT__"]))
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            _stub_preflight(),
        ):
            await dispatch_command(_ToolStep(), "/develop", args="42", cwd=tmp_path, ctx=ctx)

        assert written == ["a", "b"]

    async def test_no_ctx_means_no_output_writer_call_and_no_crash(self, tmp_path: Path) -> None:
        _write_command(tmp_path, "develop", "Do the thing")
        step = _ToolStep()
        process = _StubProcess(stdout=["first line", "__RESULT__"])
        runtime = _StubRuntime(process)
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            _stub_preflight(),
        ):
            result = await dispatch_command(step, "/develop", args="42", cwd=tmp_path)
        assert result.text == "done"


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

    async def test_stop_timeout_is_logged_and_suppressed_not_raised(self) -> None:
        from sova.core.agent_dispatch import _stop_quietly

        class _HangingProc:
            async def stop(self, timeout: float = 10.0, *, cause: str = "", requester: str = "") -> None:
                await asyncio.sleep(10)

        runtime = _StubRuntime(_StubProcess())
        with patch("sova.core.agent_dispatch._STOP_QUIETLY_TIMEOUT_SECONDS", 0.05):
            # Must return normally (the timeout is caught and logged), never
            # propagate as an unhandled TimeoutError out of _stop_quietly().
            with capture_logs() as logs:
                await _stop_quietly(_HangingProc(), runtime, cause="agent_dispatch_timeout")

        warnings = [e for e in logs if e["log_level"] == "warning"]
        assert [e["event"] for e in warnings] == ["agent_dispatch.stop_failed"]
        assert warnings[0]["cause"] == "agent_dispatch_timeout"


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

    async def test_incompatible_route_falls_back_to_dev_model(self, tmp_path: Path) -> None:
        runtime = _StubRuntime(_StubProcess(stdout=["__RESULT__"]))
        with patch.object(runtime, "_probe_models", AsyncMock(return_value=["claude-opus-5", "claude-sonnet-5"])):
            await runtime.list_available_models()

        cfg = self._cfg_with_route("validate", "ollama/qwen3")
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            self._prepare_invocation_stub(cfg, "ollama/qwen3"),
        ):
            await dispatch_prompt(_ToolStep(), "fix it", model="dev-model", task_type="validate", cwd=tmp_path)

        assert runtime.spawn_calls[0]["model"] == "dev-model"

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

    async def test_no_cached_catalog_fails_open_and_uses_routed_model(self, tmp_path: Path) -> None:
        """An unwarmed model cache must not be probed from this path; it just fails open."""
        runtime = _StubRuntime(_StubProcess(stdout=["__RESULT__"]))

        cfg = self._cfg_with_route("validate", "ollama/qwen3")
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            self._prepare_invocation_stub(cfg, "ollama/qwen3"),
        ):
            await dispatch_prompt(_ToolStep(), "fix it", model="dev-model", task_type="validate", cwd=tmp_path)

        assert runtime.spawn_calls[0]["model"] == "ollama/qwen3"

    async def test_cold_cache_still_checks_a_statically_declared_catalog(self, tmp_path: Path) -> None:
        """A pipeline process never warms the enumeration cache, so the check has to
        read the runtime's static declaration or it would never fire at all."""

        class _DeclaringRuntime(_StubRuntime):
            def declared_models(self) -> list[str]:
                return ["claude-opus-5", "claude-sonnet-5"]

        runtime = _DeclaringRuntime(_StubProcess(stdout=["__RESULT__"]))
        assert runtime.cached_models() == ["claude-opus-5", "claude-sonnet-5"]

        cfg = self._cfg_with_route("validate", "ollama/qwen3")
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            self._prepare_invocation_stub(cfg, "ollama/qwen3"),
        ):
            await dispatch_prompt(_ToolStep(), "fix it", model="dev-model", task_type="validate", cwd=tmp_path)

        assert runtime.spawn_calls[0]["model"] == "dev-model"

    async def test_no_route_configured_is_unaffected(self, tmp_path: Path) -> None:
        runtime = _StubRuntime(_StubProcess(stdout=["__RESULT__"]))
        with patch.object(runtime, "_probe_models", AsyncMock(return_value=["claude-opus-5"])):
            await runtime.list_available_models()

        cfg = ProjectConfig()
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            self._prepare_invocation_stub(cfg, "dev-model"),
        ):
            await dispatch_prompt(_ToolStep(), "fix it", model="dev-model", task_type="validate", cwd=tmp_path)

        assert runtime.spawn_calls[0]["model"] == "dev-model"

    async def test_runtime_that_ignores_model_override_falls_back(self, tmp_path: Path) -> None:
        """honours_model_override=False means a configured route never changes
        what runs, so it is treated as incompatible and the dev model wins."""
        runtime = _ModelIgnoringRuntime(_StubProcess(stdout=["__RESULT__"]))
        cfg = self._cfg_with_route("validate", "claude-haiku-4-5-20251001")
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            self._prepare_invocation_stub(cfg, "claude-haiku-4-5-20251001"),
        ):
            await dispatch_prompt(_ToolStep(), "fix it", model="dev-model", task_type="validate", cwd=tmp_path)

        assert runtime.spawn_calls[0]["model"] == "dev-model"

    async def test_vertex_prefixed_route_survives_a_bare_claude_code_catalog(self, tmp_path: Path) -> None:
        """A vertex_ai/-prefixed route is compared to the catalog in the form
        claude-code will actually spawn (prefix stripped), not the raw id, so
        it is not wrongly flagged incompatible against a bare-id catalog."""

        class _ClaudeCodeDeclaringRuntime(_ClaudeCodeNamedRuntime):
            def declared_models(self) -> list[str]:
                return ["claude-haiku-4-5-20251001"]

        runtime = _ClaudeCodeDeclaringRuntime(_StubProcess(stdout=["__RESULT__"]))
        cfg = self._cfg_with_route("validate", "vertex_ai/claude-haiku-4-5-20251001")
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            self._prepare_invocation_stub(cfg, "vertex_ai/claude-haiku-4-5-20251001"),
        ):
            await dispatch_prompt(_ToolStep(), "fix it", model="dev-model", task_type="validate", cwd=tmp_path)

        # Survived as the routed model (then sanitized to a bare id for the
        # actual spawn), not replaced by the dev model.
        assert runtime.spawn_calls[0]["model"] == "claude-haiku-4-5-20251001"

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

    async def test_scope_excludes_task_types_without_an_escalation_path(self, tmp_path: Path) -> None:
        """A task type outside {validate, monitor_ci} (e.g. develop) must keep
        failing loudly on an incompatible route, not silently downgrade to
        the dev model."""
        runtime = _ClaudeCodeNamedRuntime(_StubProcess(stdout=["__RESULT__"]))
        cfg = self._cfg_with_route("develop", "ollama/qwen3")
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            self._prepare_invocation_stub(cfg, "ollama/qwen3"),
        ):
            with pytest.raises(AgentRuntimeUnavailableError, match="cannot serve"):
                await dispatch_prompt(_ToolStep(), "fix it", model="dev-model", task_type="develop", cwd=tmp_path)
        assert not runtime.spawn_calls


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

    async def test_role_pin_replaces_the_routed_model(self, tmp_path: Path) -> None:
        _write_command(tmp_path, "develop", "Do the thing")
        runtime = _StubRuntime(_StubProcess(stdout=["__RESULT__"]))
        ctx = self._ctx(tmp_path, pin="claude-sonnet-5")
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            _stub_preflight(model="routed-model"),
        ):
            await dispatch_command(_ToolStep(), "/develop", args="42", cwd=tmp_path, ctx=ctx)

        assert runtime.spawn_calls[0]["model"] == "claude-sonnet-5"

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

    async def test_freshly_loaded_config_wins_over_the_run_start_snapshot(self, tmp_path: Path) -> None:
        """prepare_invocation() reloads config per call, so a pin saved mid-run applies
        from the next step, the same as an llm.routing change does."""
        _write_command(tmp_path, "develop", "Do the thing")
        runtime = _StubRuntime(_StubProcess(stdout=["__RESULT__"]))
        fresh = ProjectConfig(roles=RolesConfig(developer_runtime_model="fresh-pin"))
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            patch(
                "sova.core.agent_dispatch.client.prepare_invocation",
                new_callable=AsyncMock,
                return_value=(fresh, "routed-model", 900.0),
            ),
        ):
            await dispatch_command(_ToolStep(), "/develop", cwd=tmp_path, ctx=self._ctx(tmp_path, pin="stale-pin"))

        assert runtime.spawn_calls[0]["model"] == "fresh-pin"

    async def test_no_pin_leaves_the_routed_model_and_attribution_alone(self, tmp_path: Path) -> None:
        _write_command(tmp_path, "develop", "Do the thing")
        runtime = _StubRuntime(_StubProcess(stdout=["__RESULT__"]))
        ctx = self._ctx(tmp_path)
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            _stub_preflight(model="routed-model"),
        ):
            result = await dispatch_command(_ToolStep(), "/develop", cwd=tmp_path, ctx=ctx)

        assert runtime.spawn_calls[0]["model"] == "routed-model"
        assert result.runtime_name is None
        assert ctx.runtime_model is None

    async def test_role_without_a_pin_field_is_not_pinned(self, tmp_path: Path) -> None:
        _write_command(tmp_path, "develop", "Do the thing")
        runtime = _StubRuntime(_StubProcess(stdout=["__RESULT__"]))
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            _stub_preflight(model="routed-model"),
        ):
            await dispatch_command(
                _ToolStep(), "/develop", cwd=tmp_path, ctx=self._ctx(tmp_path, role="reviewer", pin="claude-sonnet-5")
            )

        assert runtime.spawn_calls[0]["model"] == "routed-model"

    async def test_per_run_override_does_not_pin_a_role_without_a_field(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The env override follows the same role rule as the config pin, so a nested
        process inheriting it cannot pin a role that is not allowed one."""
        monkeypatch.setenv(RUN_RUNTIME_MODEL_OVERRIDE_ENV, "claude-haiku-4-5")
        _write_command(tmp_path, "develop", "Do the thing")
        runtime = _StubRuntime(_StubProcess(stdout=["__RESULT__"]))
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            _stub_preflight(model="routed-model"),
        ):
            await dispatch_command(_ToolStep(), "/develop", cwd=tmp_path, ctx=self._ctx(tmp_path, role="reviewer"))

        assert runtime.spawn_calls[0]["model"] == "routed-model"

    async def test_runtime_that_ignores_model_choice_is_not_pinned(self, tmp_path: Path) -> None:
        """Codex drops spawn(model=...), so a pin would only mislabel the CostRecord."""
        _write_command(tmp_path, "develop", "Do the thing")
        runtime = _ModelIgnoringRuntime(_StubProcess(stdout=["__RESULT__"]))
        ctx = self._ctx(tmp_path, pin="claude-sonnet-5")
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            _stub_preflight(model="routed-model"),
        ):
            await dispatch_command(_ToolStep(), "/develop", cwd=tmp_path, ctx=ctx)

        assert runtime.spawn_calls[0]["model"] == "routed-model"
        assert ctx.runtime_model_reason == "runtime:codex reported model"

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

    @pytest.mark.parametrize(
        "tail",
        [
            [],
            # A duplicate terminal event, and a reconnect note after the turn, change nothing.
            [_codex_event(type="turn.completed", usage={"input_tokens": 11, "output_tokens": 4})],
            [_codex_event(type="error", message="Reconnecting... 3/5"), _codex_event(type="turn.failed")],
        ],
    )
    async def test_a_reconnect_before_the_completed_turn_returns_the_answer_once(
        self, tmp_path: Path, tail: list[str]
    ) -> None:
        runtime = _CodexStreamRuntime(_StubProcess(stdout=[*_RECONNECT_TURN, *tail], exit_code=0))
        with patch("sova.core.agent_dispatch.get_runtime", return_value=runtime), _stub_preflight():
            result = await dispatch_prompt(_ToolStep(), "fix it", cwd=tmp_path)

        assert (result.text, result.stop_reason) == ("final answer", "end_turn")
        assert (result.input_tokens, result.output_tokens) == (11, 4)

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

    @pytest.mark.parametrize(
        ("lines", "exit_code", "detail"),
        [
            # The stream ends after the reconnect note, before the turn completes.
            (_RECONNECT_TURN[:4], 0, "Reconnecting... 2/5"),
            (_RECONNECT_TURN, 1, "exited nonzero after its turn completed"),
            (
                [*_RECONNECT_TURN[:3], _codex_event(type="turn.failed", error={"message": "model overloaded"})],
                0,
                "model overloaded",
            ),
            (
                [*_RECONNECT_TURN[:2], _codex_event(type="error", message="Reconnecting failed")],
                0,
                "Reconnecting failed",
            ),
        ],
    )
    async def test_a_turn_that_did_not_complete_cleanly_still_fails(
        self, tmp_path: Path, lines: list[str], exit_code: int, detail: str
    ) -> None:
        runtime = _CodexStreamRuntime(_StubProcess(stdout=lines, exit_code=exit_code))
        step = _ToolStep()
        with patch("sova.core.agent_dispatch.get_runtime", return_value=runtime), _stub_preflight():
            with pytest.raises(RuntimeError, match=detail):
                await dispatch_prompt(step, "fix it", cwd=tmp_path)

    @pytest.mark.parametrize("exit_code", [-9, -15])
    async def test_a_completed_turn_stopped_by_a_signal_is_still_returned(self, tmp_path: Path, exit_code: int) -> None:
        """A process stopped from outside after its turn was reported and billed: rerunning it would pay twice."""
        runtime = _CodexStreamRuntime(_StubProcess(stdout=_RECONNECT_TURN, exit_code=exit_code))
        with patch("sova.core.agent_dispatch.get_runtime", return_value=runtime), _stub_preflight():
            result = await dispatch_prompt(_ToolStep(), "fix it", cwd=tmp_path)

        assert (result.text, result.stop_reason) == ("final answer", "end_turn")

    async def test_a_completed_turn_without_a_final_message_returns_an_empty_answer(self, tmp_path: Path) -> None:
        """The step's own gate judges a tool-using turn by the tree it changed, so no final message is required."""
        lines = [*_RECONNECT_TURN[:3], _RECONNECT_TURN[4]]
        runtime = _CodexStreamRuntime(_StubProcess(stdout=lines, exit_code=0))
        with patch("sova.core.agent_dispatch.get_runtime", return_value=runtime), _stub_preflight():
            result = await dispatch_prompt(_ToolStep(), "fix it", cwd=tmp_path)

        assert (result.text, result.full_text, result.stop_reason) == ("", None, "end_turn")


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

    async def test_mixed_models_keep_their_own_spend_for_the_step_label(self, tmp_path: Path) -> None:
        """The estimate is billed per model, so a later provider call cannot be outranked by a lumped total."""
        ctx = await self._dispatch_until_timeout(
            tmp_path, ["USAGE:msg_1:claude-haiku-5-5:50:0", "USAGE:msg_2:claude-opus-5-5:5000:0"]
        )

        opus_cost = compute_model_cost("claude-opus-5-5", 10, 5000, 0, 0)[0]
        haiku_cost = compute_model_cost("claude-haiku-5-5", 10, 50, 0, 0)[0]
        assert ctx.provider_model_spend == {
            "claude-haiku-5-5": (haiku_cost, 50),
            "claude-opus-5-5": (opus_cost, 5000),
        }
        assert ctx.provider_model == "claude-opus-5-5"
        assert ctx.cost_usd == opus_cost + haiku_cost

    async def test_repeated_usage_of_one_message_counts_once_at_its_latest_value(self, tmp_path: Path) -> None:
        ctx = await self._dispatch_until_timeout(
            tmp_path,
            ["USAGE:msg_1:claude-opus-5-5:5:20000", "USAGE:msg_1:claude-opus-5-5:300:20000"],
        )

        assert (ctx.output_tokens, ctx.cache_read_tokens, ctx.input_tokens) == (300, 20000, 10)

    async def test_timeout_before_any_usage_records_nothing(self, tmp_path: Path) -> None:
        ctx = await self._dispatch_until_timeout(tmp_path, ["thinking about it"])

        assert ctx.cost_usd == Decimal("0")
        assert ctx.cost_source is None
        assert ctx.output_tokens == 0
        assert ctx.provider_model is None

    async def test_unpriced_model_is_recorded_as_unknown_not_as_a_priced_zero(self, tmp_path: Path) -> None:
        ctx = await self._dispatch_until_timeout(tmp_path, ["USAGE:msg_1:model-nobody-prices:500:0"])

        assert ctx.cost_usd == Decimal("0")
        assert ctx.cost_source == CostSource.UNKNOWN
        assert ctx.output_tokens == 500

    async def test_result_that_arrived_before_the_timeout_is_not_replaced_by_the_estimate(self, tmp_path: Path) -> None:
        """Out of scope here (a Codex turn that completed is recovered from its rollout), so nothing is added."""
        ctx = await self._dispatch_until_timeout(tmp_path, ["USAGE:msg_1:claude-opus-5-5:500:20000", "__RESULT__"])

        assert ctx.cost_usd == Decimal("0")
        assert ctx.output_tokens == 0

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

    async def test_a_routed_task_type_buckets_each_models_share_under_the_model_that_ran(self, tmp_path: Path) -> None:
        ctx = await self._dispatch_until_timeout(
            tmp_path,
            ["USAGE:msg_1:claude-haiku-5-5:50:0", "USAGE:msg_2:claude-opus-5-5:5000:0"],
            task_type="develop",
            patches=(
                patch(
                    "sova.core.agent_dispatch._ensure_task_type_model_compatible",
                    return_value=("claude-sonnet-5-5", True),
                ),
            ),
        )

        assert set(ctx.routed_spend) == {"claude-haiku-5-5", "claude-opus-5-5"}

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

    async def test_timeout_without_a_context_still_raises(self, tmp_path: Path) -> None:
        _write_command(tmp_path, "develop", "Do the thing")
        runtime = _UsageRuntime(_StubProcess(stdout=["USAGE:msg_1:claude-opus-5-5:500:20000"], hang=True))
        step = _ToolStep()
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            _stub_preflight(timeout=0.05),
        ):
            with pytest.raises(LLMTimeoutError):
                await dispatch_command(step, "/develop", args="42", cwd=tmp_path, timeout=0.05)

    async def test_normal_result_is_not_double_counted_with_the_streamed_usage(self, tmp_path: Path) -> None:
        _write_command(tmp_path, "develop", "Do the thing")
        ctx = self._ctx(tmp_path)
        runtime = _UsageRuntime(_StubProcess(stdout=["USAGE:msg_1:claude-opus-5-5:500:20000", "__RESULT__"]))
        with (
            patch("sova.core.agent_dispatch.get_runtime", return_value=runtime),
            _stub_preflight(),
        ):
            result = await dispatch_command(_ToolStep(), "/develop", args="42", cwd=tmp_path, ctx=ctx)

        assert result.cost_usd == Decimal("0.75")
        assert result.output_tokens == 4000
        # The dispatch returns a successful result for its caller to record: it adds nothing itself.
        assert ctx.cost_usd == Decimal("0")
        assert ctx.output_tokens == 0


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

    async def test_the_command_comes_from_the_runs_config(self, worktree: Path) -> None:
        await self._dispatch(self._ctx(worktree), EditingAgentRuntime(self._edit_source(worktree)), worktree)

        assert (worktree / "rendered.md").read_text(encoding="utf-8") == "new\n"
        assert not (worktree / "from-the-worktrees-settings").exists()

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

    async def test_an_unreadable_path_counts_as_changed_and_keeps_the_others(self, worktree: Path) -> None:
        nested = worktree / "nested"
        nested.mkdir()
        git(nested, "init", "-q")
        (worktree / "source.md").write_text("new\n", encoding="utf-8")
        ctx = self._ctx(worktree)
        await render_generated_files(ctx, self.RENDER)

        assert ctx.rendered_paths == {"rendered.md"}
        await render_generated_files(ctx, self.RENDER)
        assert ctx.render_changed_tree is True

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

    @pytest.mark.parametrize("changes_source", [True, False])
    async def test_runtime_state_written_meanwhile_is_no_rendered_file(
        self, worktree: Path, changes_source: bool
    ) -> None:
        command = f"{self.RENDER}; mkdir -p .sova .claude/agent-control; touch .sova/x .claude/agent-control/x"
        ctx = self._ctx(worktree, render_cmd=command)
        edit = self._edit_source(worktree) if changes_source else lambda _prompt: None
        await self._dispatch(ctx, EditingAgentRuntime(edit), worktree)

        assert ".sova/" in git(worktree, "status", "--porcelain")
        assert ctx.rendered_paths == ({"rendered.md"} if changes_source else set())
        assert ctx.render_changed_tree is changes_source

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

    async def test_the_steps_deadline_does_not_run_out_during_a_render(self, worktree: Path) -> None:
        ctx = self._ctx(worktree, render_cmd="sleep 0.5; cp source.md rendered.md")
        (worktree / "source.md").write_text("new\n", encoding="utf-8")
        async with asyncio.timeout(0.3) as scope:
            ctx.step_timeout_scope = scope
            await render_generated_files(ctx, ctx.config.render_cmd)

        assert (worktree / "rendered.md").read_text(encoding="utf-8") == "new\n"

    async def test_two_renders_of_one_worktree_never_overlap(self, worktree: Path) -> None:
        command = "mkdir busy || touch overlapped; sleep 0.2; rmdir busy"
        ctx = self._ctx(worktree)
        await asyncio.gather(*(render_generated_files(ctx, command) for _ in range(3)))

        assert not (worktree / "overlapped").exists()
