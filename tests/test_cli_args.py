"""Tests for the shared Claude CLI argument builder."""

from __future__ import annotations

import json
import tempfile
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

import pytest

from sova.config.models import AtlassianMCPConfig, MCPConfig, ProjectConfig
from sova.llm.cli_args import (
    ISOLATED_SYSTEM_PROMPT,
    build_claude_cli_args,
    tool_turn_start,
    write_system_prompt_file,
)


class TestBuildClaudeCliArgs:
    def test_includes_max_budget_usd_as_string(self) -> None:
        args = build_claude_cli_args(max_budget_usd=Decimal("0"))
        budget_idx = args.index("--max-budget-usd")
        assert args[budget_idx + 1] == "0"

    def test_includes_system_prompt_file_accepts_path_object(self, tmp_path: Path) -> None:
        args = build_claude_cli_args(system_prompt_file=tmp_path / "sp.txt")
        sp_idx = args.index("--system-prompt-file")
        assert args[sp_idx + 1] == str(tmp_path / "sp.txt")

    def test_isolated_without_file_replaces_the_agent_system_prompt(self) -> None:
        """A tool-free turn must not keep the CLI's agent prompt, which makes the model fake tool calls (#1547)."""
        args = build_claude_cli_args(isolated=True)
        assert args.count("--system-prompt") == 1
        assert args[args.index("--system-prompt") + 1] == ISOLATED_SYSTEM_PROMPT
        assert "--system-prompt-file" not in args

    def test_isolated_system_prompt_forbids_tool_calls(self) -> None:
        assert "no tools" in ISOLATED_SYSTEM_PROMPT
        assert "Never write tool calls" in ISOLATED_SYSTEM_PROMPT


class TestToolTurnStart:
    """What a Claude turn with tools loads at start (#1766)."""

    @staticmethod
    def _atlassian(**kwargs: object) -> ProjectConfig:
        values: dict[str, object] = {
            "enabled": True,
            "jira_url": "https://jira.example.com",
            "auth_type": "pat",
            "token": "secret-pat",
        }
        return ProjectConfig(mcp=MCPConfig(atlassian=AtlassianMCPConfig(**(values | kwargs))))

    @pytest.mark.parametrize("pipeline_step", [False, True])
    def test_the_atlassian_sidecar_is_the_only_server(self, pipeline_step: bool) -> None:
        start = tool_turn_start(self._atlassian(), pipeline_step=pipeline_step)
        assert start.args[:2] == ("--strict-mcp-config", "--mcp-config")
        servers = json.loads(start.args[2])["mcpServers"]
        assert list(servers) == ["atlassian-mcp"]
        assert servers["atlassian-mcp"]["env"]["JIRA_URL"] == "https://jira.example.com"

    def test_a_sidecar_that_cannot_start_is_left_out(self) -> None:
        start = tool_turn_start(self._atlassian(jira_url="http://jira.example.com"))
        assert start.args == ("--strict-mcp-config",)
        assert "SOVA_MCP_ATLASSIAN_TOKEN" not in start.env

    def test_a_tool_free_turn_takes_no_start(self) -> None:
        with pytest.raises(ValueError, match="no tools"):
            build_claude_cli_args(isolated=True, start=tool_turn_start(None))


class TestWriteSystemPromptFile:
    def test_writes_content(self) -> None:
        path = write_system_prompt_file("You are a planner.")
        try:
            assert path.read_text(encoding="utf-8") == "You are a planner."
        finally:
            path.unlink(missing_ok=True)


class TestWriteSystemPromptFileFailure:
    def test_write_failure_removes_temp_file_and_reraises(self, tmp_path: Path) -> None:
        """A failed write unlinks the mkstemp file instead of leaking it, then re-raises."""
        created: list[str] = []
        real_mkstemp = tempfile.mkstemp

        def tracking_mkstemp(*args: object, **kwargs: object) -> tuple[int, str]:
            kwargs["dir"] = str(tmp_path)
            fd, path = real_mkstemp(*args, **kwargs)
            created.append(path)
            return fd, path

        with (
            patch("sova.llm.cli_args.tempfile.mkstemp", side_effect=tracking_mkstemp),
            patch("sova.llm.cli_args.os.fdopen", side_effect=OSError("no space")),
            pytest.raises(OSError, match="no space"),
        ):
            write_system_prompt_file("persona")

        assert len(created) == 1
        assert not Path(created[0]).exists()
