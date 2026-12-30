"""Tests for MCP server configuration management."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from sova.config.models import AtlassianMCPConfig
from sova.utils.mcp_config import (
    ATLASSIAN_TOKEN_ENV,
    MCPWriteResult,
    atlassian_config_problems,
    build_atlassian_mcp_server_config,
    inject_mcp_server,
    remove_mcp_server,
    remove_settings_mcp_server,
    set_project_mcp_approval,
)

_TEST_SERVER = {"command": "npx", "args": ["-y", "@test/mcp@latest"]}


def test_inject_private_restricts_permissions(tmp_path: Path) -> None:
    """A credential-bearing entry leaves the file readable by its owner only."""
    assert inject_mcp_server(tmp_path, "test-mcp", _TEST_SERVER, private=True) is MCPWriteResult.CHANGED
    assert (tmp_path / ".mcp.json").stat().st_mode & 0o777 == 0o600


def test_inject_private_restricts_permissions_on_unchanged_entry(tmp_path: Path) -> None:
    """A matching entry written non-privately before still gets locked down on a private re-run."""
    (tmp_path / ".mcp.json").write_text(json.dumps({"mcpServers": {"test-mcp": _TEST_SERVER}}))
    (tmp_path / ".mcp.json").chmod(0o644)
    result = inject_mcp_server(tmp_path, "test-mcp", _TEST_SERVER, private=True)
    assert result is MCPWriteResult.UNCHANGED
    assert (tmp_path / ".mcp.json").stat().st_mode & 0o777 == 0o600


def test_inject_private_unchanged_entry_reports_error_on_chmod_failure(tmp_path: Path) -> None:
    """A matching entry that cannot be locked down reports ERROR rather than a false UNCHANGED."""
    (tmp_path / ".mcp.json").write_text(json.dumps({"mcpServers": {"test-mcp": _TEST_SERVER}}))
    with patch.object(Path, "chmod", side_effect=OSError("permission denied")):
        result = inject_mcp_server(tmp_path, "test-mcp", _TEST_SERVER, private=True)
    assert result is MCPWriteResult.ERROR


def test_inject_private_handles_oserror_and_cleans_temp_file(tmp_path: Path) -> None:
    """A failed private write reports ERROR and leaves no leftover temp file."""
    with patch("os.replace", side_effect=OSError("disk full")):
        result = inject_mcp_server(tmp_path, "test-mcp", _TEST_SERVER, private=True)
    assert result is MCPWriteResult.ERROR
    assert not (tmp_path / ".mcp.json").exists()
    assert list(tmp_path.iterdir()) == []


def test_inject_skips_malformed_json(tmp_path: Path) -> None:
    (tmp_path / ".mcp.json").write_text("{broken json!!!")
    result = inject_mcp_server(tmp_path, "test-mcp", _TEST_SERVER)
    assert result is MCPWriteResult.ERROR


def test_inject_skips_non_dict_json(tmp_path: Path) -> None:
    (tmp_path / ".mcp.json").write_text("[1, 2, 3]")
    result = inject_mcp_server(tmp_path, "test-mcp", _TEST_SERVER)
    assert result is MCPWriteResult.ERROR


def test_inject_skips_non_dict_mcpservers(tmp_path: Path) -> None:
    (tmp_path / ".mcp.json").write_text(json.dumps({"mcpServers": "bad"}))
    result = inject_mcp_server(tmp_path, "test-mcp", _TEST_SERVER)
    assert result is MCPWriteResult.ERROR


def test_remove_deletes_file_when_nothing_left(tmp_path: Path) -> None:
    """An uninstall does not leave an empty .mcp.json behind."""
    (tmp_path / ".mcp.json").write_text(json.dumps({"mcpServers": {"test-mcp": _TEST_SERVER}}))
    assert remove_mcp_server(tmp_path, "test-mcp") is True
    assert not (tmp_path / ".mcp.json").exists()


def test_remove_skips_malformed_json(tmp_path: Path) -> None:
    (tmp_path / ".mcp.json").write_text("{bad")
    result = remove_mcp_server(tmp_path, "test-mcp")
    assert result is False


def test_remove_skips_non_dict_mcpservers(tmp_path: Path) -> None:
    (tmp_path / ".mcp.json").write_text(json.dumps({"mcpServers": 42}))
    result = remove_mcp_server(tmp_path, "test-mcp")
    assert result is False


def test_remove_handles_oserror(tmp_path: Path) -> None:
    existing = {"mcpServers": {"test-mcp": _TEST_SERVER}, "other": 1}
    (tmp_path / ".mcp.json").write_text(json.dumps(existing))
    with patch.object(Path, "write_text", side_effect=OSError("disk full")):
        result = remove_mcp_server(tmp_path, "test-mcp")
    assert result is False


# build_atlassian_mcp_server_config


def test_build_atlassian_config_api_token_auth() -> None:
    cfg = AtlassianMCPConfig(
        enabled=True,
        jira_url="https://acme.atlassian.net",
        confluence_url="https://acme.atlassian.net/wiki",
        auth_type="api_token",
        email="agent@acme.com",
        token="cloud-token",
    )
    server = build_atlassian_mcp_server_config(cfg)
    assert server["command"] == "uvx"
    assert server["args"] == ["mcp-atlassian"]
    env = server["env"]
    assert env["JIRA_URL"] == "https://acme.atlassian.net"
    assert env["JIRA_USERNAME"] == "agent@acme.com"
    assert env["JIRA_API_TOKEN"] == "cloud-token"
    assert env["CONFLUENCE_URL"] == "https://acme.atlassian.net/wiki"
    assert env["CONFLUENCE_USERNAME"] == "agent@acme.com"
    assert env["CONFLUENCE_API_TOKEN"] == "cloud-token"
    assert env["READ_ONLY_MODE"] == "true"
    assert env["TOOLSETS"] == "default"
    assert "JIRA_PERSONAL_TOKEN" not in env
    assert "CONFLUENCE_PERSONAL_TOKEN" not in env


# remove_settings_mcp_server (legacy settings.json cleanup)


def test_remove_legacy_settings_entry_missing(tmp_path: Path) -> None:
    assert remove_settings_mcp_server(tmp_path, "test-mcp") is False


# set_project_mcp_approval


def test_approval_revoked(tmp_path: Path) -> None:
    (tmp_path / "settings.json").write_text(json.dumps({"enabledMcpjsonServers": ["test-mcp", "other"]}))
    assert set_project_mcp_approval(tmp_path, "test-mcp", approved=False) is MCPWriteResult.CHANGED
    settings = json.loads((tmp_path / "settings.json").read_text())
    assert settings["enabledMcpjsonServers"] == ["other"]


def test_approval_revoke_when_absent(tmp_path: Path) -> None:
    assert set_project_mcp_approval(tmp_path, "test-mcp", approved=False) is MCPWriteResult.UNCHANGED


def test_approval_skips_malformed_key(tmp_path: Path) -> None:
    (tmp_path / "settings.json").write_text(json.dumps({"enabledMcpjsonServers": "bad"}))
    assert set_project_mcp_approval(tmp_path, "test-mcp", approved=True) is MCPWriteResult.ERROR


# atlassian_config_problems


def test_atlassian_problems_missing_urls_and_token(monkeypatch) -> None:
    monkeypatch.delenv(ATLASSIAN_TOKEN_ENV, raising=False)
    problems = atlassian_config_problems(AtlassianMCPConfig(enabled=True, auth_type="pat"))
    assert any("jira_url" in p for p in problems)
    assert any("token" in p for p in problems)


def test_atlassian_problems_api_token_requires_email() -> None:
    cfg = AtlassianMCPConfig(enabled=True, jira_url="https://acme.atlassian.net", token="t")
    problems = atlassian_config_problems(cfg)
    assert problems == ["set mcp.atlassian.email (required when auth_type is api_token)"]


def test_build_atlassian_config_uses_env_placeholder_without_token() -> None:
    """With no stored token the secret stays out of .mcp.json entirely."""
    cfg = AtlassianMCPConfig(enabled=True, jira_url="https://jira.example.com", auth_type="pat")
    env = build_atlassian_mcp_server_config(cfg)["env"]
    assert env["JIRA_PERSONAL_TOKEN"] == "${SOVA_MCP_ATLASSIAN_TOKEN}"


_SECRET = "s3cr3t-token"
_SECRET_SERVER = {"command": "npx", "env": {"ATLASSIAN_TOKEN": _SECRET}}


def _assert_warned_without_traceback(mock_logger: MagicMock, event: str) -> None:
    """The warning names the failure but carries no traceback (whose frame locals would show the token)."""
    mock_logger.warning.assert_called_once()
    args, kwargs = mock_logger.warning.call_args
    assert args == (event,)
    assert "exc_info" not in kwargs
    assert _SECRET not in repr((args, kwargs))


def test_unreadable_file_warns_without_a_traceback(tmp_path: Path) -> None:
    (tmp_path / ".mcp.json").write_text("{}", encoding="utf-8")
    with (
        patch("sova.utils.mcp_config.log") as mock_logger,
        patch.object(Path, "read_text", side_effect=OSError("io error")),
    ):
        result = inject_mcp_server(tmp_path, "test-mcp", _SECRET_SERVER)
    assert result is MCPWriteResult.ERROR
    _assert_warned_without_traceback(mock_logger, "mcp_config.read_failed")


def test_remove_failure_warns_without_a_traceback(tmp_path: Path) -> None:
    (tmp_path / ".mcp.json").write_text(json.dumps({"mcpServers": {"test-mcp": _SECRET_SERVER}}), encoding="utf-8")
    with (
        patch("sova.utils.mcp_config.log") as mock_logger,
        patch.object(Path, "unlink", side_effect=OSError("busy")),
    ):
        result = remove_mcp_server(tmp_path, "test-mcp")
    assert result is False
    _assert_warned_without_traceback(mock_logger, "mcp_config.remove_failed")
