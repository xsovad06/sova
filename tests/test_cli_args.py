"""Tests for the shared Claude CLI argument builder."""

from __future__ import annotations

import json
import stat
import tempfile
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

import pytest

from sova.config.models import AgentConfig, AtlassianMCPConfig, MCPConfig, ProjectConfig
from sova.llm.cli_args import (
    ISOLATED_SYSTEM_PROMPT,
    build_claude_cli_args,
    tool_turn_start,
    write_system_prompt_file,
)


class TestBuildClaudeCliArgs:
    def test_base_args(self) -> None:
        args = build_claude_cli_args()
        assert args[0] == "claude"
        assert "-p" in args
        assert "--output-format" in args
        fmt_idx = args.index("--output-format")
        assert args[fmt_idx + 1] == "json"
        assert "--permission-mode" in args
        pm_idx = args.index("--permission-mode")
        assert args[pm_idx + 1] == "bypassPermissions"

    def test_attribution_override_settings_passed_once(self) -> None:
        for kwargs in ({}, {"isolated": True}, {"output_format": "stream-json"}):
            args = build_claude_cli_args(**kwargs)
            assert args.count("--settings") == 1
            settings = json.loads(args[args.index("--settings") + 1])
            assert settings == {"attribution": {"commit": "", "pr": ""}}

    def test_prompt_never_appears_on_argv(self) -> None:
        """The prompt is sent over stdin, never as a positional value after -p."""
        args = build_claude_cli_args()
        p_idx = args.index("-p")
        assert p_idx == len(args) - 1 or args[p_idx + 1].startswith("--")

    def test_omits_optional_flags_by_default(self) -> None:
        args = build_claude_cli_args()
        assert "--model" not in args
        assert "--fallback-model" not in args
        assert "--max-budget-usd" not in args
        assert "--system-prompt" not in args
        assert "--system-prompt-file" not in args
        assert "--verbose" not in args

    def test_includes_model(self) -> None:
        args = build_claude_cli_args(model="opus")
        model_idx = args.index("--model")
        assert args[model_idx + 1] == "opus"

    def test_includes_fallback_model(self) -> None:
        args = build_claude_cli_args(fallback_model="sonnet")
        fm_idx = args.index("--fallback-model")
        assert args[fm_idx + 1] == "sonnet"

    def test_includes_max_budget_usd_as_string(self) -> None:
        args = build_claude_cli_args(max_budget_usd=Decimal("0"))
        budget_idx = args.index("--max-budget-usd")
        assert args[budget_idx + 1] == "0"

    def test_includes_system_prompt_file(self, tmp_path: Path) -> None:
        prompt_file = str(tmp_path / "sova-system-prompt-abc.txt")
        args = build_claude_cli_args(system_prompt_file=prompt_file)
        sp_idx = args.index("--system-prompt-file")
        assert args[sp_idx + 1] == prompt_file
        assert "--system-prompt" not in args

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

    def test_isolated_with_file_keeps_only_the_callers_prompt(self, tmp_path: Path) -> None:
        prompt_file = str(tmp_path / "sp.txt")
        args = build_claude_cli_args(isolated=True, system_prompt_file=prompt_file)
        assert args[args.index("--system-prompt-file") + 1] == prompt_file
        assert "--system-prompt" not in args
        assert "--safe-mode" in args

    def test_stream_json_adds_verbose(self) -> None:
        args = build_claude_cli_args(output_format="stream-json")
        assert "--verbose" in args

    def test_json_omits_verbose(self) -> None:
        args = build_claude_cli_args(output_format="json")
        assert "--verbose" not in args


class TestToolTurnStart:
    """What a Claude turn with tools loads at start (#1766)."""

    STEP_TOOLS = "Bash,Read,Edit,Write,Monitor,TaskStop"

    @staticmethod
    def _atlassian(**kwargs: object) -> ProjectConfig:
        values: dict[str, object] = {
            "enabled": True,
            "jira_url": "https://jira.example.com",
            "auth_type": "pat",
            "token": "secret-pat",
        }
        return ProjectConfig(mcp=MCPConfig(atlassian=AtlassianMCPConfig(**(values | kwargs))))

    @pytest.mark.parametrize("loaded", [False, True], ids=["config not loaded", "defaults"])
    def test_a_turn_with_tools_loads_no_mcp_server_and_no_auto_memory(self, loaded: bool) -> None:
        """An unreadable config must not hand the agent the operator's whole setup."""
        start = tool_turn_start(ProjectConfig() if loaded else None)
        assert start.args == ("--strict-mcp-config",)
        assert start.env == {"CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1"}

    def test_a_pipeline_step_also_loses_skills_and_the_tools_no_step_uses(self) -> None:
        start = tool_turn_start(ProjectConfig(), pipeline_step=True)
        assert start.args == ("--strict-mcp-config", "--disable-slash-commands", "--tools", self.STEP_TOOLS)

    def test_inherited_mcp_servers_drop_the_strict_flag_and_the_tool_limit(self) -> None:
        """Without the tool search tool every inherited MCP definition would load in full."""
        config = ProjectConfig(agent=AgentConfig(inherit_mcp_servers=True))
        assert tool_turn_start(config).args == ()
        step = tool_turn_start(config, pipeline_step=True)
        assert step.args == ("--disable-slash-commands",)
        assert step.env == {"CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1"}

    @pytest.mark.parametrize("pipeline_step", [False, True])
    def test_the_atlassian_sidecar_is_the_only_server(self, pipeline_step: bool) -> None:
        start = tool_turn_start(self._atlassian(), pipeline_step=pipeline_step)
        assert start.args[:2] == ("--strict-mcp-config", "--mcp-config")
        servers = json.loads(start.args[2])["mcpServers"]
        assert list(servers) == ["atlassian-mcp"]
        assert servers["atlassian-mcp"]["env"]["JIRA_URL"] == "https://jira.example.com"

    def test_the_atlassian_token_travels_in_the_environment_only(self) -> None:
        start = tool_turn_start(self._atlassian(), pipeline_step=True)
        assert "secret-pat" not in " ".join(build_claude_cli_args(start=start))
        assert "secret-pat" not in repr(start)
        server = json.loads(start.args[2])["mcpServers"]["atlassian-mcp"]
        assert server["env"]["JIRA_PERSONAL_TOKEN"] == "${SOVA_MCP_ATLASSIAN_TOKEN}"
        assert start.env["SOVA_MCP_ATLASSIAN_TOKEN"] == "secret-pat"

    def test_a_sidecar_that_cannot_start_is_left_out(self) -> None:
        start = tool_turn_start(self._atlassian(jira_url="http://jira.example.com"))
        assert start.args == ("--strict-mcp-config",)
        assert "SOVA_MCP_ATLASSIAN_TOKEN" not in start.env

    def test_inherited_servers_leave_the_sidecar_to_mcp_json(self) -> None:
        config = self._atlassian()
        config.agent.inherit_mcp_servers = True
        assert tool_turn_start(config).args == ()

    def test_the_start_extends_the_shared_arguments(self) -> None:
        start = tool_turn_start(ProjectConfig(), pipeline_step=True)
        assert build_claude_cli_args(model="m", start=start) == [*build_claude_cli_args(model="m"), *start.args]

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

    def test_file_is_private(self) -> None:
        path = write_system_prompt_file("secret persona text")
        try:
            mode = stat.S_IMODE(path.stat().st_mode)
            assert mode == stat.S_IRUSR | stat.S_IWUSR
        finally:
            path.unlink(missing_ok=True)

    def test_returns_distinct_paths_across_calls(self) -> None:
        path_a = write_system_prompt_file("a")
        path_b = write_system_prompt_file("b")
        try:
            assert path_a != path_b
        finally:
            path_a.unlink(missing_ok=True)
            path_b.unlink(missing_ok=True)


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
