"""A model call is tool-free unless its caller opts in with ``tools=True``.

``invoke()`` used to default to a tool-enabled turn, so every new caller had to remember to ask for
isolation. The default is now the safe one, and the only caller that needs tools, the default
``invoke_command()`` (slash commands, which run in the checkout with the project's commands loaded),
opts in explicitly.
"""

from __future__ import annotations

import inspect
import json
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from sova.llm.models import BatchRequest, LLMResult
from sova.llm.provider import LLMProvider
from sova.utils.shell import ShellResult


class _RecordingProvider(LLMProvider):
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def invoke(self, prompt: str, **kwargs: Any) -> LLMResult:
        self.calls.append(kwargs)
        return LLMResult(text="ok", model="m")

    async def invoke_streaming(self, prompt: str, **kwargs: Any) -> AsyncIterator[Any]:  # type: ignore[override]
        raise AssertionError("not used")
        yield  # pragma: no cover

    async def check_available(self) -> tuple[bool, str]:
        return True, "ok"


def _cli_json() -> str:
    """The smallest Claude CLI JSON result the provider parses."""
    usage = {"input_tokens": 1, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0, "output_tokens": 1}
    return json.dumps(
        {
            "type": "result",
            "subtype": "success",
            "is_error": False,
            "duration_ms": 1,
            "result": "Hello",
            "stop_reason": "end_turn",
            "session_id": "test-session-id",
            "total_cost_usd": 0.01,
            "usage": usage,
            "modelUsage": {"claude-sonnet-4-5@20250929": {"inputTokens": 1, "outputTokens": 1, "costUSD": 0.01}},
        }
    )


@pytest.fixture(autouse=True)
def _reset_provider() -> Iterator[None]:
    from sova.llm.client import reset_provider

    reset_provider()
    yield
    reset_provider()


@pytest.fixture
def recording() -> Iterator[_RecordingProvider]:
    from sova.llm import client

    provider = _RecordingProvider()
    client.set_provider(provider)
    with (
        patch.object(client, "_try_load_config_async", AsyncMock(return_value=None)),
        # Patched where it is defined, not at the client: client.invoke() imports guard_prompt inside its body.
        patch("sova.llm.guard.guard_prompt"),
    ):
        yield provider


class TestClientInvoke:
    async def test_a_call_without_the_flag_is_tool_free(self, recording: _RecordingProvider) -> None:
        from sova.llm.client import invoke

        await invoke("Summarise this")

        assert [call["tools"] for call in recording.calls] == [False]

    async def test_an_explicit_opt_in_reaches_the_provider(self, recording: _RecordingProvider) -> None:
        from sova.llm.client import invoke

        await invoke("Edit the files", tools=True)

        assert [call["tools"] for call in recording.calls] == [True]


class TestProviderDefaults:
    @pytest.mark.parametrize(
        "cls_path",
        [
            "sova.llm.provider.LLMProvider",
            "sova.llm.providers.claude_code.ClaudeCodeProvider",
            "sova.llm.providers.anthropic_api.AnthropicAPIProvider",
            "sova.llm.providers.anthropic_batch.BatchProvider",
            "sova.llm.litellm_provider.LiteLLMProvider",
        ],
    )
    def test_every_provider_defaults_to_tool_free(self, cls_path: str) -> None:
        import importlib

        module_name, _, cls_name = cls_path.rpartition(".")
        cls = getattr(importlib.import_module(module_name), cls_name)

        assert inspect.signature(cls.invoke).parameters["tools"].default is False

    def test_client_invoke_defaults_to_tool_free(self) -> None:
        from sova.llm.client import invoke

        assert inspect.signature(invoke).parameters["tools"].default is False

    async def test_default_invoke_command_opts_in(self) -> None:
        provider = _RecordingProvider()

        await provider.invoke_command("/develop", "42")

        assert [call["tools"] for call in provider.calls] == [True]

    async def test_default_invoke_batch_stays_tool_free(self) -> None:
        provider = _RecordingProvider()

        await provider.invoke_batch([BatchRequest(custom_id="1", prompt="Assess this issue")])

        assert [call.get("tools", False) for call in provider.calls] == [False]


class TestClaudeCliArgv:
    """What actually reaches the Claude CLI for each entry point."""

    @pytest.fixture
    def mock_run(self) -> Iterator[AsyncMock]:
        with patch("sova.llm.providers.claude_code.run", new_callable=AsyncMock) as mock:
            mock.return_value = ShellResult(returncode=0, stdout=_cli_json(), stderr="")
            yield mock

    async def test_plain_invoke_runs_in_safe_mode_outside_the_checkout(
        self, mock_run: AsyncMock, tmp_path: Path
    ) -> None:
        from sova.llm.providers.claude_code import ClaudeCodeProvider

        await ClaudeCodeProvider().invoke("Summarise this", cwd=tmp_path)

        argv = mock_run.call_args.args
        assert "--safe-mode" in argv
        assert argv[argv.index("--tools") + 1] == ""
        assert mock_run.call_args.kwargs["cwd"] != tmp_path

    async def test_slash_command_keeps_tools_and_the_checkout(self, mock_run: AsyncMock, tmp_path: Path) -> None:
        from sova.llm.providers.claude_code import ClaudeCodeProvider

        await ClaudeCodeProvider().invoke_command("Resolve the conflicts", cwd=tmp_path)

        assert "--safe-mode" not in mock_run.call_args.args
        assert mock_run.call_args.kwargs["cwd"] == tmp_path

    async def test_one_deadline_covers_directory_preparation_and_the_subprocess(self, mock_run: AsyncMock) -> None:
        import time

        from sova.llm.providers.claude_code import ClaudeCodeProvider

        def slow_prepare() -> str:
            time.sleep(0.2)
            return "/tmp"

        with patch("sova.llm.providers.claude_code._isolated_cwd", slow_prepare):
            await ClaudeCodeProvider().invoke("Summarise this", timeout=5)

        assert 4.0 < mock_run.call_args.kwargs["timeout"] < 4.9

    async def test_a_stalled_directory_preparation_fails_within_the_timeout(self, mock_run: AsyncMock) -> None:
        import threading

        from sova.llm.errors import LLMTimeoutError
        from sova.llm.providers.claude_code import ClaudeCodeProvider

        release = threading.Event()
        with patch("sova.llm.providers.claude_code._isolated_cwd", lambda: release.wait(5) or "/tmp"):
            with pytest.raises(LLMTimeoutError, match="isolated directory"):
                await ClaudeCodeProvider().invoke("Summarise this", timeout=0.05)
            release.set()

        mock_run.assert_not_called()
