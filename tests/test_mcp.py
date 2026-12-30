"""Tests for SOVA MCP server and tools."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from sova.llm.models import LLMResult

# ---------------------------------------------------------------------------
# Server creation
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# _validate_project_dir
# ---------------------------------------------------------------------------


class TestValidateProjectDir:
    def test_file_not_directory(self, tmp_path: Path) -> None:
        from sova.mcp.tools import _validate_project_dir

        f = tmp_path / "afile.txt"
        f.write_text("hello")

        with pytest.raises(NotADirectoryError, match="Not a directory"):
            _validate_project_dir(str(f), allowed_root=None)

    def test_path_equals_allowed_root(self, tmp_path: Path) -> None:
        from sova.mcp.tools import _validate_project_dir

        result = _validate_project_dir(str(tmp_path), allowed_root=tmp_path)
        assert result == tmp_path.resolve()


# ---------------------------------------------------------------------------
# Tool: sova_read_project
# ---------------------------------------------------------------------------


class TestReadProjectTool:
    def test_returns_message_when_no_context(self, tmp_path: Path) -> None:
        from sova.mcp.tools import _read_project_context

        result = _read_project_context(str(tmp_path))
        assert "No SOVA project context found" in result


# ---------------------------------------------------------------------------
# Tool: sova_develop (via _run_command)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Issue number validation
# ---------------------------------------------------------------------------


class TestDevelopValidation:
    async def test_zero_issue_number(self, tmp_path: Path) -> None:
        from mcp.server.mcpserver.exceptions import ToolError

        from sova.mcp.server import create_server

        server = create_server()
        with pytest.raises(ToolError, match="Must be positive"):
            await server.call_tool("sova_develop", {"issue_number": 0, "project_dir": str(tmp_path)})


class TestAddressReviewValidation:
    async def test_zero_pr_number(self, tmp_path: Path) -> None:
        from mcp.server.mcpserver.exceptions import ToolError

        from sova.mcp.server import create_server

        server = create_server()
        with pytest.raises(ToolError, match="Must be positive"):
            await server.call_tool("sova_address_review", {"pr_number": 0, "project_dir": str(tmp_path)})


class TestClientVisibleErrors:
    """mcp 2.x shows a client only a ``ToolError``'s text; anything else arrives
    as a bare "Error executing tool <name>". A caller's own mistake must keep its
    message so the calling model can correct it. Every other failure must stay
    opaque, including a ValueError raised past the caller validation, whose text
    can carry config or LLM-client internals."""

    async def test_missing_project_dir_keeps_its_message(self, tmp_path: Path) -> None:
        from mcp.server.mcpserver.exceptions import ToolError

        from sova.mcp.server import create_server

        with pytest.raises(ToolError, match="Project directory not found"):
            await create_server().call_tool("sova_test", {"project_dir": str(tmp_path / "missing")})

    @pytest.mark.parametrize(
        ("patch_target", "mock_class"),
        [
            pytest.param("sova.mcp.tools.load_config", MagicMock, id="config load failure"),
            pytest.param("sova.mcp.tools.invoke_command", AsyncMock, id="value error inside the command run"),
        ],
    )
    async def test_value_error_past_validation_stays_opaque(
        self, tmp_path: Path, patch_target: str, mock_class: type
    ) -> None:
        from mcp.server.mcpserver.exceptions import UnexpectedToolError

        from sova.mcp.server import create_server

        failing = mock_class(side_effect=ValueError("secret detail"))
        with (
            patch("sova.mcp.tools.load_config"),
            patch(patch_target, failing),
        ):
            with pytest.raises(UnexpectedToolError) as exc_info:
                await create_server().call_tool("sova_develop", {"issue_number": 1, "project_dir": str(tmp_path)})
        assert "secret detail" not in str(exc_info.value)
        failing.assert_called_once()


# ---------------------------------------------------------------------------
# Tool registration (via call_tool)
# ---------------------------------------------------------------------------


class TestToolCallIntegration:
    async def test_bound_project_dir(self, tmp_path: Path) -> None:
        (tmp_path / "AGENTS.md").write_text("# Bound project")

        from sova.mcp.server import create_server

        server = create_server(project_dir=tmp_path)
        result = await server.call_tool("sova_read_project", {})

        assert len(result.content) > 0
        assert "Bound project" in result.content[0].text

    async def test_call_review_tool(self, tmp_path: Path) -> None:
        mock_result = LLMResult(text="Review done", model="sonnet", cost_usd=Decimal("0.05"))

        with (
            patch("sova.mcp.tools.invoke_command", new_callable=AsyncMock, return_value=mock_result),
            patch("sova.mcp.tools.load_config") as mock_config,
        ):
            cfg = mock_config.return_value
            cfg.agent.model = "sonnet"
            cfg.agent.max_budget = 10
            cfg.agent.step_timeout = 1800

            from sova.mcp.server import create_server

            server = create_server()
            result = await server.call_tool("sova_review", {"project_dir": str(tmp_path)})

        assert "Review done" in result.content[0].text

    async def test_call_simplify_tool(self, tmp_path: Path) -> None:
        mock_result = LLMResult(text="Simplified", model="sonnet", cost_usd=Decimal("0.05"))

        with (
            patch("sova.mcp.tools.invoke_command", new_callable=AsyncMock, return_value=mock_result),
            patch("sova.mcp.tools.load_config") as mock_config,
        ):
            cfg = mock_config.return_value
            cfg.agent.model = "sonnet"
            cfg.agent.max_budget = 10
            cfg.agent.step_timeout = 1800

            from sova.mcp.server import create_server

            server = create_server()
            result = await server.call_tool("sova_simplify", {"project_dir": str(tmp_path)})

        assert "Simplified" in result.content[0].text

    async def test_call_address_review_tool(self, tmp_path: Path) -> None:
        mock_result = LLMResult(text="Addressed", model="sonnet", cost_usd=Decimal("0.05"))

        with (
            patch("sova.mcp.tools.invoke_command", new_callable=AsyncMock, return_value=mock_result),
            patch("sova.mcp.tools.load_config") as mock_config,
        ):
            cfg = mock_config.return_value
            cfg.agent.model = "sonnet"
            cfg.agent.max_budget = 10
            cfg.agent.step_timeout = 1800

            from sova.mcp.server import create_server

            server = create_server()
            result = await server.call_tool(
                "sova_address_review",
                {"pr_number": 5, "project_dir": str(tmp_path)},
            )

        assert "Addressed" in result.content[0].text

    async def test_call_create_pr_tool(self, tmp_path: Path) -> None:
        mock_result = LLMResult(text="PR created", model="sonnet", cost_usd=Decimal("0.05"))

        with (
            patch("sova.mcp.tools.invoke_command", new_callable=AsyncMock, return_value=mock_result),
            patch("sova.mcp.tools.load_config") as mock_config,
        ):
            cfg = mock_config.return_value
            cfg.agent.model = "sonnet"
            cfg.agent.max_budget = 10
            cfg.agent.step_timeout = 1800

            from sova.mcp.server import create_server

            server = create_server()
            result = await server.call_tool("sova_create_pr", {"project_dir": str(tmp_path)})

        assert "PR created" in result.content[0].text


# ---------------------------------------------------------------------------
# CLI command
# ---------------------------------------------------------------------------


class TestMCPCLI:
    def test_mcp_app_has_serve(self) -> None:
        from typer.testing import CliRunner

        from sova.cli.commands.mcp import app

        runner = CliRunner()
        result = runner.invoke(app, ["--help"])
        assert "serve" in result.output

    def test_app_registered_in_main(self) -> None:
        from sova.cli.app import app

        group_names = [g.typer_instance.info.name for g in app.registered_groups if g.typer_instance]
        assert "mcp" in group_names

    def test_invalid_transport_rejected(self) -> None:
        from typer.testing import CliRunner

        from sova.cli.commands.mcp import app

        runner = CliRunner()
        result = runner.invoke(app, ["--transport", "websocket"])
        assert result.exit_code != 0

    def test_nonexistent_project_dir(self) -> None:
        from typer.testing import CliRunner

        from sova.cli.commands.mcp import app

        runner = CliRunner()
        result = runner.invoke(app, ["--project", "/nonexistent/path/xyz"])
        assert result.exit_code != 0

    def test_serve_stdio_runs_server(self, tmp_path: Path) -> None:
        from unittest.mock import MagicMock

        from typer.testing import CliRunner

        from sova.cli.commands.mcp import app

        mock_server = MagicMock()
        runner = CliRunner()

        with (
            patch("sova.mcp.server.create_server", return_value=mock_server),
            patch("asyncio.run") as mock_run,
        ):
            result = runner.invoke(app, ["--transport", "stdio", "--project", str(tmp_path)])

        assert result.exit_code == 0
        mock_run.assert_called_once()

    def test_transport_is_case_insensitive(self, tmp_path: Path) -> None:
        """``--transport SSE`` selects the SSE server, not stdio."""
        from unittest.mock import MagicMock

        from typer.testing import CliRunner

        from sova.cli.commands.mcp import app

        mock_server = MagicMock()
        runner = CliRunner()

        with (
            patch("sova.mcp.server.create_server", return_value=mock_server),
            patch("asyncio.run"),
        ):
            result = runner.invoke(app, ["--transport", "SSE", "--project", str(tmp_path)])

        assert result.exit_code == 0, result.output
        mock_server.run_sse_async.assert_called_once()
        mock_server.run_stdio_async.assert_not_called()

    def test_serve_keyboard_interrupt(self, tmp_path: Path) -> None:
        from unittest.mock import MagicMock

        from typer.testing import CliRunner

        from sova.cli.commands.mcp import app

        mock_server = MagicMock()
        runner = CliRunner()

        with (
            patch("sova.mcp.server.create_server", return_value=mock_server),
            patch("asyncio.run", side_effect=KeyboardInterrupt),
        ):
            result = runner.invoke(app, ["--project", str(tmp_path)])

        assert result.exit_code == 0
