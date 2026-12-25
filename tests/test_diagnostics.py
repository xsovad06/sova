"""Tests for sova.utils.diagnostics: shared checks for `sova doctor` and the dashboard health panel."""

from __future__ import annotations

import asyncio
import importlib.metadata
import json
import os
import shlex
import sys
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from sova.config.models import CodexConfig, LdapConfig
from sova.db.session import SchemaInspection
from sova.llm import keyring_store
from sova.settings import store
from sova.utils.diagnostics import (
    DiagnosticCheck,
    _check_agent_runtime,
    _check_awareness_providers,
    _check_claude_cli,
    _check_core_dependency_floors,
    _check_database_schema,
    _check_dependency_lock,
    _check_gh_cli,
    _check_git,
    _check_git_hooks,
    _check_git_identity,
    _check_github_config,
    _check_install_completeness,
    _check_jira_config,
    _check_keyring_secrets,
    _check_ldap_config,
    _check_llm_provider,
    _check_ollama,
    _check_python_version,
    _check_rtk,
    _check_sova_config,
    _check_terminal_notifier,
    _extract_auth_detail,
    _validate_sova_config,
)
from sova.utils.shell import GitIdentityResult, ShellResult

# Every test in this module runs against the shared per-worker in-memory DB
# (see ``tests/conftest.py:reset_db_rows``).
pytestmark = pytest.mark.usefixtures("reset_db_rows")


def _scaffold_install_artifacts(tmp_path: Path) -> None:
    """Create the minimum directory structure that _check_install_completeness expects."""
    (tmp_path / "sova.toml").write_text("[task_source]\ntype = 'github'\n")
    commands_dir = tmp_path / ".claude" / "commands"
    commands_dir.mkdir(parents=True, exist_ok=True)
    (commands_dir / "dummy.md").write_text("---\nname: dummy\n---\n")
    memory_dir = tmp_path / ".claude" / "agent-memory"
    memory_dir.mkdir(parents=True, exist_ok=True)
    settings_path = tmp_path / ".claude" / "settings.json"
    settings_path.write_text(json.dumps({"permissions": {"allow": ["Bash(*)", "Read(*)", "Edit(*)", "Write(*)"]}}))


# ---------------------------------------------------------------------------
# Keyring secrets
# ---------------------------------------------------------------------------


def test_no_checks_when_nothing_stored(tmp_path: Path) -> None:
    with patch.object(store, "_get_raw_config", return_value={}):
        checks = _check_keyring_secrets(tmp_path)

    assert checks == []


def test_no_checks_when_sentinel_resolves(tmp_path: Path) -> None:
    with (
        patch.object(store, "_get_raw_config", return_value={"llm.api_key": keyring_store.SENTINEL}),
        patch.object(keyring_store, "is_keyring_available", return_value=True),
        patch.object(keyring_store, "get_secret", return_value="sk-ant-real"),
    ):
        checks = _check_keyring_secrets(tmp_path)

    assert checks == []


def test_reports_sentinel_without_matching_entry(tmp_path: Path) -> None:
    with (
        patch.object(store, "_get_raw_config", return_value={"llm.api_key": keyring_store.SENTINEL}),
        patch.object(keyring_store, "is_keyring_available", return_value=False),
    ):
        checks = _check_keyring_secrets(tmp_path)

    assert len(checks) == 1
    check = checks[0]
    assert check.name == "keyring: llm.api_key"
    assert check.passed is False
    assert "sentinel" in check.detail
    assert check.required is False


def test_reports_sentinel_when_keyring_available_but_entry_missing(tmp_path: Path) -> None:
    with (
        patch.object(store, "_get_raw_config", return_value={"llm.api_key": keyring_store.SENTINEL}),
        patch.object(keyring_store, "is_keyring_available", return_value=True),
        patch.object(keyring_store, "get_secret", return_value=None),
    ):
        checks = _check_keyring_secrets(tmp_path)

    assert len(checks) == 1
    assert checks[0].name == "keyring: llm.api_key"


def test_no_checks_when_scoped_entry_resolves_but_bare_entry_does_not(tmp_path: Path) -> None:
    """Secrets are written to the per-(project, provider) scoped name, not
    the bare key (see scoped_secret_name()). A lookup using only the bare
    key would never find a secret saved through the normal scoped path and
    would wrongly report a mismatch on every healthy installation
    (CodeRabbit finding, doctor.py:290-294)."""
    scoped_name = keyring_store.scoped_secret_name("llm.api_key", tmp_path, "anthropic")

    def fake_get_secret(name: str) -> str | None:
        return "sk-ant-real" if name == scoped_name else None

    with (
        patch.object(store, "_get_raw_config", return_value={"llm.api_key": keyring_store.SENTINEL}),
        patch("sova.config.loader.load_config") as mock_load_config,
        patch.object(keyring_store, "is_keyring_available", return_value=True),
        patch.object(keyring_store, "get_secret", side_effect=fake_get_secret),
    ):
        mock_load_config.return_value.llm.provider = "anthropic"
        checks = _check_keyring_secrets(tmp_path)

    assert checks == []


@pytest.mark.parametrize(
    ("key", "scope"),
    [
        (keyring_store.NTFY_TOKEN_KEY, keyring_store.NTFY_SCOPE),
        (keyring_store.JIRA_TOKEN_KEY, keyring_store.JIRA_SCOPE),
        (keyring_store.SMTP_PASSWORD_KEY, keyring_store.SMTP_SCOPE),
    ],
)
def test_fixed_scope_secret_looked_up_under_its_fixed_scope(tmp_path: Path, key: str, scope: str) -> None:
    """A fixed-scope secret (ntfy, Jira, SMTP) is stored under its own scope, not the LLM provider's."""
    scoped_name = keyring_store.scoped_secret_name(key, tmp_path, scope)

    def fake_get_secret(name: str) -> str | None:
        return "tk-real" if name == scoped_name else None

    with (
        patch.object(store, "_get_raw_config", return_value={key: keyring_store.SENTINEL}),
        patch("sova.config.loader.load_config") as mock_load_config,
        patch.object(keyring_store, "get_secret", side_effect=fake_get_secret),
    ):
        mock_load_config.return_value.llm.provider = "anthropic"
        checks = _check_keyring_secrets(tmp_path)

    assert checks == []


def test_plaintext_value_not_reported(tmp_path: Path) -> None:
    """A plaintext-stored secret (not the sentinel) is normal and not flagged."""
    with patch.object(store, "_get_raw_config", return_value={"llm.api_key": "sk-ant-plaintext"}):
        checks = _check_keyring_secrets(tmp_path)

    assert checks == []


def test_keyring_failure_reported_as_failed_check(tmp_path: Path) -> None:
    with patch.object(store, "_get_raw_config", side_effect=RuntimeError("boom")):
        checks = _check_keyring_secrets(tmp_path)

    assert len(checks) == 1
    assert checks[0].name == "keyring secrets"
    assert checks[0].passed is False


# ---------------------------------------------------------------------------
# Database schema
# ---------------------------------------------------------------------------


class TestCheckDatabaseSchema:
    """The "database schema" check compares alembic_version with the migration head."""

    @staticmethod
    def _inspection(**overrides):
        fields = {"state": "ready", "legacy": False, "current": "050", "head": "050", "missing": ()}
        fields.update(overrides)
        return SchemaInspection(**fields)

    @staticmethod
    async def _run(inspection=None, *, error: Exception | None = None):
        patcher = patch(
            "sova.db.session.inspect_schema",
            new_callable=AsyncMock,
            return_value=inspection,
            side_effect=error,
        )
        with patcher:
            return await _check_database_schema(Path("/unused"))

    async def test_no_row_when_the_project_has_no_database_file(self) -> None:
        """The existing "database" check already reports a missing file."""
        assert await self._run(self._inspection(state="no_file")) == []

    async def test_warns_when_the_database_has_no_tables(self) -> None:
        checks = await self._run(self._inspection(state="no_tables"))

        assert len(checks) == 1
        check = checks[0]
        assert (check.name, check.passed, check.required) == ("database schema", False, False)
        assert "sova init-db" in check.detail

    async def test_passes_when_at_head_with_no_drift(self) -> None:
        checks = await self._run(self._inspection())

        assert checks == [DiagnosticCheck("database schema", True, "at head (050)", False)]

    async def test_warns_when_behind_head(self) -> None:
        checks = await self._run(self._inspection(current="048", head="050"))

        assert len(checks) == 1
        check = checks[0]
        assert check.passed is False
        assert check.required is False
        assert "at 048, head is 050" in check.detail
        assert "sova init-db" in check.detail

    async def test_warns_when_unversioned(self) -> None:
        checks = await self._run(self._inspection(legacy=True, current=None))

        assert checks[0].passed is False
        assert "unversioned" in checks[0].detail

    async def test_warns_when_the_head_cannot_be_determined(self) -> None:
        """An unknown head must not read as a pass, or as "behind a head that is None"."""
        checks = await self._run(self._inspection(head=None))

        assert checks[0].passed is False
        assert "head unknown" in checks[0].detail

    async def test_reports_missing_columns_even_when_at_head(self) -> None:
        checks = await self._run(self._inspection(missing=("task_runs.a", "task_runs.b")))

        assert checks[0].passed is False
        assert "2 ORM column(s) missing" in checks[0].detail
        assert "task_runs.a" in checks[0].detail

    async def test_inspection_failure_is_a_failed_row_not_an_exception(self) -> None:
        checks = await self._run(error=RuntimeError("database is locked"))

        assert len(checks) == 1
        check = checks[0]
        assert (check.name, check.passed, check.required) == ("database schema", False, False)
        assert "could not inspect" in check.detail
        assert "database is locked" in check.detail


# ---------------------------------------------------------------------------
# Install completeness
# ---------------------------------------------------------------------------


class TestInstallCompletenessChecks:
    def test_check_install_completeness_all_present(self, tmp_path: Path) -> None:
        _scaffold_install_artifacts(tmp_path)
        (tmp_path / ".claude" / "sova.db").write_text("")
        checks = _check_install_completeness(tmp_path)
        assert all(check.passed for check in checks)

    def test_check_install_completeness_missing_commands(self, tmp_path: Path) -> None:
        (tmp_path / ".claude").mkdir()
        (tmp_path / ".claude" / "sova.db").write_text("")
        checks = _check_install_completeness(tmp_path)
        cmd_check = next(c for c in checks if c.name == "commands installed")
        assert cmd_check.passed is False

    def test_check_install_completeness_missing_db(self, tmp_path: Path) -> None:
        _scaffold_install_artifacts(tmp_path)
        checks = _check_install_completeness(tmp_path)
        db_check = next(c for c in checks if c.name == "database")
        assert db_check.passed is False

    def test_check_install_completeness_includes_permissions(self, tmp_path: Path) -> None:
        """Doctor check reports agent permissions status."""
        _scaffold_install_artifacts(tmp_path)
        (tmp_path / ".claude" / "sova.db").write_text("")
        settings_path = tmp_path / ".claude" / "settings.json"
        settings_path.write_text(json.dumps({"permissions": {"allow": ["Bash(*)", "Read(*)", "Edit(*)", "Write(*)"]}}))

        checks = _check_install_completeness(tmp_path)
        perm_check = next(c for c in checks if c.name == "agent permissions")
        assert perm_check.passed is True
        assert perm_check.detail == "configured"

    def test_check_install_completeness_warns_missing_permissions(self, tmp_path: Path) -> None:
        """Doctor check warns when agent permissions are missing."""
        _scaffold_install_artifacts(tmp_path)
        (tmp_path / ".claude" / "sova.db").write_text("")
        # Remove the permissions that _scaffold_install_artifacts creates
        (tmp_path / ".claude" / "settings.json").unlink()

        checks = _check_install_completeness(tmp_path)
        perm_check = next(c for c in checks if c.name == "agent permissions")
        assert perm_check.passed is False
        assert "missing" in perm_check.detail.lower()
        assert "sova install --update" in perm_check.detail

    def test_check_install_completeness_passes_matcher_format_hooks(self, tmp_path: Path) -> None:
        """Hook entries in the matcher format pass the settings hooks check."""
        _scaffold_install_artifacts(tmp_path)
        settings_path = tmp_path / ".claude" / "settings.json"
        settings = json.loads(settings_path.read_text())
        settings["hooks"] = {
            "PreToolUse": [{"matcher": "Bash", "hooks": [{"type": "command", "command": "rtk hook claude"}]}],
        }
        settings_path.write_text(json.dumps(settings))

        checks = _check_install_completeness(tmp_path)
        hooks_check = next(c for c in checks if c.name == "settings hooks")
        assert hooks_check.passed is True
        assert hooks_check.required is False

    def test_check_install_completeness_flags_flat_hook_entry(self, tmp_path: Path) -> None:
        """A hook entry without a hooks list fails: Claude Code then ignores the whole settings.json."""
        _scaffold_install_artifacts(tmp_path)
        settings_path = tmp_path / ".claude" / "settings.json"
        settings = json.loads(settings_path.read_text())
        settings["hooks"] = {
            "PreToolUse": [{"type": "command", "command": "rtk hook claude"}],
            "PostToolUse": [{"matcher": "", "hooks": [{"type": "command", "command": "after"}]}],
        }
        settings_path.write_text(json.dumps(settings))

        checks = _check_install_completeness(tmp_path)
        hooks_check = next(c for c in checks if c.name == "settings hooks")
        assert hooks_check.passed is False
        assert "PreToolUse" in hooks_check.detail
        assert "PostToolUse" not in hooks_check.detail
        assert "sova install --update" in hooks_check.detail

    def test_check_install_completeness_flags_unparseable_settings_for_hooks(self, tmp_path: Path) -> None:
        """An unparseable settings.json fails the hooks check instead of passing as if it had no hooks."""
        _scaffold_install_artifacts(tmp_path)
        (tmp_path / ".claude" / "settings.json").write_text("{broken")

        checks = _check_install_completeness(tmp_path)
        hooks_check = next(c for c in checks if c.name == "settings hooks")
        assert hooks_check.passed is False

    def test_check_install_completeness_without_settings_passes_hooks(self, tmp_path: Path) -> None:
        """No settings.json means no hooks to reject."""
        _scaffold_install_artifacts(tmp_path)
        (tmp_path / ".claude" / "settings.json").unlink()

        checks = _check_install_completeness(tmp_path)
        hooks_check = next(c for c in checks if c.name == "settings hooks")
        assert hooks_check.passed is True


# ---------------------------------------------------------------------------
# Remaining check helpers
# ---------------------------------------------------------------------------


class TestDiagnosticHelpers:
    """Tests for the individual check functions in sova.utils.diagnostics."""

    def test_check_python_version(self) -> None:
        check = _check_python_version()
        assert check.name == "Python >= 3.12"
        assert isinstance(check.passed, bool)
        assert "." in check.detail
        assert check.required is True

    def test_extract_auth_detail_authenticated(self) -> None:
        result = ShellResult(returncode=0, stdout="Logged in to github.com as testuser\n", stderr="")
        detail = _extract_auth_detail(result, auth_ok=True)
        assert "Logged in" in detail

    def test_extract_auth_detail_not_authenticated(self) -> None:
        result = ShellResult(returncode=1, stdout="", stderr="")
        detail = _extract_auth_detail(result, auth_ok=False)
        assert "not authenticated" in detail

    def test_check_terminal_notifier_non_darwin(self) -> None:
        with patch("sova.utils.diagnostics.platform") as mock_platform:
            mock_platform.system.return_value = "Linux"
            checks = _check_terminal_notifier()
            assert checks == []

    async def test_check_git_found(self) -> None:
        with patch("sova.utils.diagnostics.shutil.which", return_value="/usr/bin/git"):
            with patch("sova.utils.diagnostics.run", new_callable=AsyncMock) as mock_run:
                mock_run.return_value = ShellResult(returncode=0, stdout="git version 2.43.0\n", stderr="")
                checks = await _check_git()
                assert len(checks) == 1
                assert checks[0].name == "git"
                assert checks[0].passed is True

    async def test_check_git_not_found(self) -> None:
        with patch("sova.utils.diagnostics.shutil.which", return_value=None):
            checks = await _check_git()
            assert len(checks) == 1
            assert checks[0].passed is False
            assert "not found" in checks[0].detail

    async def test_check_gh_cli_not_found(self) -> None:
        with patch("sova.utils.diagnostics.shutil.which", return_value=None):
            checks = await _check_gh_cli()
            assert len(checks) == 2
            assert checks[0].passed is False
            assert checks[1].passed is False

    async def test_check_claude_cli_not_found(self) -> None:
        with patch("sova.utils.diagnostics.shutil.which", return_value=None):
            checks = await _check_claude_cli()
            assert len(checks) == 1
            assert checks[0].passed is False

    async def test_check_git_hooks(self, tmp_path: Path) -> None:
        check = await _check_git_hooks(tmp_path)
        assert check.name == "git hooks"
        assert isinstance(check.passed, bool)

    async def test_check_git_hooks_no_githooks_dir(self, tmp_path: Path) -> None:
        check = await _check_git_hooks(tmp_path)
        assert check.name == "git hooks"
        assert check.passed is True
        assert "not applicable" in check.detail
        assert check.required is False

    async def test_check_git_hooks_misconfigured(self, tmp_path: Path) -> None:
        (tmp_path / ".githooks").mkdir()

        with patch("sova.utils.diagnostics.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = MagicMock(success=False, stdout="")
            check = await _check_git_hooks(tmp_path)

        assert check.name == "git hooks"
        assert check.passed is False
        assert "not set" in check.detail
        assert check.required is True

    async def test_check_git_hooks_configured(self, tmp_path: Path) -> None:
        (tmp_path / ".githooks").mkdir()

        with patch("sova.utils.diagnostics.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = MagicMock(success=True, stdout=".githooks\n")
            check = await _check_git_hooks(tmp_path)

        assert check.name == "git hooks"
        assert check.passed is True
        assert check.detail == ".githooks"

    def test_check_sova_config_no_toml(self, tmp_path: Path) -> None:
        checks = _check_sova_config(tmp_path)
        assert len(checks) == 1
        assert checks[0].name == "config"
        assert checks[0].passed is False

    def test_check_github_config(self) -> None:
        cfg = MagicMock()
        cfg.github_repo = "owner/repo"
        cfg.github_user = "user"
        checks = _check_github_config(cfg)
        assert len(checks) == 2
        assert checks[0].passed is True
        assert checks[1].passed is True

    async def test_check_git_identity_configured(self, tmp_path: Path) -> None:
        identity = GitIdentityResult(name="Test User", email="test@example.com")
        with patch("sova.utils.diagnostics.check_git_identity", new_callable=AsyncMock, return_value=identity):
            checks = await _check_git_identity(tmp_path)
        assert len(checks) == 1
        assert checks[0].name == "git identity"
        assert checks[0].passed is True
        assert "Test User" in checks[0].detail

    async def test_check_git_identity_missing(self, tmp_path: Path) -> None:
        identity = GitIdentityResult(name="", email="")
        with patch("sova.utils.diagnostics.check_git_identity", new_callable=AsyncMock, return_value=identity):
            checks = await _check_git_identity(tmp_path)
        assert len(checks) == 1
        assert checks[0].name == "git identity"
        assert checks[0].passed is False
        assert "user.name" in checks[0].detail
        assert checks[0].required is True

    async def test_check_agent_runtime_available(self, tmp_path: Path) -> None:
        with (
            patch("sova.config.loader.load_config") as mock_cfg,
            patch("sova.ipc.runtime.create_runtime") as mock_create,
        ):
            mock_cfg.return_value.agent.runtime = "claude-code"
            mock_cfg.return_value.agent.sandbox = False
            mock_rt = MagicMock()
            mock_rt.check_available = AsyncMock(return_value=(True, "1.0.0"))
            mock_create.return_value = mock_rt

            checks = await _check_agent_runtime(tmp_path)

        assert len(checks) == 1
        assert checks[0].passed is True
        assert "claude-code" in checks[0].detail

    @pytest.mark.parametrize("problem", [None, "needs Claude Code 2.1.341 or newer"])
    async def test_agent_sandbox_is_reported_when_it_is_on(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, problem: str | None
    ) -> None:
        monkeypatch.setenv("SOVA_AGENT_SANDBOX", "true")
        with patch("sova.ipc.runtime.create_runtime") as mock_create:
            mock_create.return_value.check_available = AsyncMock(return_value=(True, "2.1.300 (Claude Code)"))
            mock_create.return_value.sandbox_problem.return_value = problem

            checks = await _check_agent_runtime(tmp_path)

        mock_create.return_value.sandbox_problem.assert_called_once_with("2.1.300 (Claude Code)")
        assert (checks[1].name, checks[1].passed, checks[1].required) == ("agent sandbox", problem is None, False)
        assert checks[1].detail == (problem or "ready")

    async def test_check_agent_runtime_not_available(self, tmp_path: Path) -> None:
        with (
            patch("sova.config.loader.load_config") as mock_cfg,
            patch("sova.ipc.runtime.create_runtime") as mock_create,
        ):
            mock_cfg.return_value.agent.runtime = "aider"
            mock_cfg.return_value.agent.sandbox = False
            mock_rt = MagicMock()
            mock_rt.check_available = AsyncMock(return_value=(False, "not found"))
            mock_create.return_value = mock_rt

            checks = await _check_agent_runtime(tmp_path)

        assert len(checks) == 1
        assert checks[0].passed is False

    async def test_check_agent_runtime_unknown_type(self, tmp_path: Path) -> None:
        with (
            patch("sova.config.loader.load_config") as mock_cfg,
            patch("sova.ipc.runtime.create_runtime", side_effect=ValueError("Unknown")),
        ):
            mock_cfg.return_value.agent.runtime = "bogus"
            mock_cfg.return_value.agent.sandbox = False

            checks = await _check_agent_runtime(tmp_path)

        assert len(checks) == 1
        assert checks[0].passed is False
        assert "Unknown" in checks[0].detail

    async def test_check_agent_runtime_generic_exception(self, tmp_path: Path) -> None:
        with patch("sova.config.loader.load_config", side_effect=FileNotFoundError("no config")):
            checks = await _check_agent_runtime(tmp_path)

        assert len(checks) == 1
        assert checks[0].passed is False

    async def test_check_agent_runtime_codex_forwards_config(self, tmp_path: Path) -> None:
        """The [codex] section must reach create_runtime() so CodexRuntime probes with it."""
        codex_cfg = CodexConfig(model="gpt-5-codex", allow_unenforced_budget=True)
        with (
            patch("sova.config.loader.load_config") as mock_cfg,
            patch("sova.ipc.runtime.create_runtime") as mock_create,
        ):
            mock_cfg.return_value.agent.runtime = "codex"
            mock_cfg.return_value.agent.sandbox = False
            mock_cfg.return_value.codex = codex_cfg
            mock_rt = MagicMock()
            mock_rt.check_available = AsyncMock(return_value=(True, "authenticated"))
            mock_create.return_value = mock_rt

            checks = await _check_agent_runtime(tmp_path)

        mock_create.assert_called_once_with("codex", codex=codex_cfg)
        assert len(checks) == 1
        assert checks[0].passed is True

    async def test_check_agent_runtime_codex_unenforced_budget_not_set_fails(self, tmp_path: Path) -> None:
        """agent.max_budget is always positive, so a Codex project without this flag set
        will fail every pipeline run on its first tool-using step; doctor must flag it
        before the operator ever starts one."""
        with (
            patch("sova.config.loader.load_config") as mock_cfg,
            patch("sova.ipc.runtime.create_runtime") as mock_create,
        ):
            mock_cfg.return_value.agent.runtime = "codex"
            mock_cfg.return_value.agent.sandbox = False
            mock_cfg.return_value.codex = CodexConfig()
            mock_rt = MagicMock()
            mock_rt.check_available = AsyncMock(return_value=(True, "authenticated"))
            mock_create.return_value = mock_rt

            checks = await _check_agent_runtime(tmp_path)

        assert len(checks) == 2
        budget_check = next(c for c in checks if c.name == "codex budget enforcement")
        assert budget_check.passed is False
        assert budget_check.required is True
        assert "allow_unenforced_budget" in budget_check.detail

    async def test_check_agent_runtime_non_codex_skips_budget_check(self, tmp_path: Path) -> None:
        """The budget-enforcement check is Codex-specific and must not fire for other runtimes."""
        with (
            patch("sova.config.loader.load_config") as mock_cfg,
            patch("sova.ipc.runtime.create_runtime") as mock_create,
        ):
            mock_cfg.return_value.agent.runtime = "claude-code"
            mock_cfg.return_value.agent.sandbox = False
            mock_rt = MagicMock()
            mock_rt.check_available = AsyncMock(return_value=(True, "1.0.0"))
            mock_create.return_value = mock_rt

            checks = await _check_agent_runtime(tmp_path)

        assert len(checks) == 1

    async def test_check_awareness_providers_disabled(self, tmp_path: Path) -> None:
        with patch("sova.config.loader.load_config") as mock_cfg:
            mock_cfg.return_value.awareness.enabled = False
            checks = await _check_awareness_providers(tmp_path)

        assert checks == []

    async def test_check_awareness_providers_none_configured(self, tmp_path: Path) -> None:
        with patch("sova.config.loader.load_config") as mock_cfg:
            mock_cfg.return_value.awareness.enabled = True
            mock_cfg.return_value.awareness.providers = []
            checks = await _check_awareness_providers(tmp_path)

        assert len(checks) == 1
        assert checks[0].name == "awareness providers"
        assert checks[0].passed is True
        assert checks[0].required is False

    async def test_check_awareness_providers_healthy(self, tmp_path: Path) -> None:
        mock_provider = MagicMock()
        mock_provider.name = "agent_runs"
        mock_provider.health_check = AsyncMock(return_value=(True, "SOVA Agent Runs: ok"))

        with (
            patch("sova.config.loader.load_config") as mock_cfg,
            patch("sova.awareness.create_providers", return_value=[mock_provider]),
        ):
            mock_cfg.return_value.awareness.enabled = True
            mock_cfg.return_value.awareness.providers = ["agent_runs"]

            checks = await _check_awareness_providers(tmp_path)

        assert len(checks) == 1
        assert checks[0].name == "awareness: agent_runs"
        assert checks[0].passed is True
        assert checks[0].required is False

    async def test_check_awareness_providers_unhealthy(self, tmp_path: Path) -> None:
        mock_provider = MagicMock()
        mock_provider.name = "gmail"
        mock_provider.health_check = AsyncMock(return_value=(False, "Gmail: not configured"))

        with (
            patch("sova.config.loader.load_config") as mock_cfg,
            patch("sova.awareness.create_providers", return_value=[mock_provider]),
        ):
            mock_cfg.return_value.awareness.enabled = True
            mock_cfg.return_value.awareness.providers = ["gmail"]

            checks = await _check_awareness_providers(tmp_path)

        assert len(checks) == 1
        assert checks[0].passed is False
        assert "not configured" in checks[0].detail

    async def test_check_awareness_providers_missing_dependency(self, tmp_path: Path) -> None:
        """A configured provider absent from the registry (e.g. missing optional dep)."""
        with (
            patch("sova.config.loader.load_config") as mock_cfg,
            patch("sova.awareness.create_providers", return_value=[]),
        ):
            mock_cfg.return_value.awareness.enabled = True
            mock_cfg.return_value.awareness.providers = ["gmail"]

            checks = await _check_awareness_providers(tmp_path)

        assert len(checks) == 1
        assert checks[0].name == "awareness: gmail"
        assert checks[0].passed is False
        assert "missing optional dependency" in checks[0].detail

    async def test_check_awareness_providers_health_check_raises(self, tmp_path: Path) -> None:
        """One provider raising must not hide the others or fail the whole check."""
        broken = MagicMock()
        broken.name = "gmail"
        broken.health_check = AsyncMock(side_effect=ConnectionError("unreachable"))
        healthy = MagicMock()
        healthy.name = "agent_runs"
        healthy.health_check = AsyncMock(return_value=(True, "SOVA Agent Runs: ok"))

        with (
            patch("sova.config.loader.load_config") as mock_cfg,
            patch("sova.awareness.create_providers", return_value=[broken, healthy]),
        ):
            mock_cfg.return_value.awareness.enabled = True
            mock_cfg.return_value.awareness.providers = ["gmail", "agent_runs"]

            checks = await _check_awareness_providers(tmp_path)

        assert [(c.name, c.passed) for c in checks] == [
            ("awareness: gmail", False),
            ("awareness: agent_runs", True),
        ]
        assert "unreachable" in checks[0].detail

    async def test_check_awareness_providers_generic_exception(self, tmp_path: Path) -> None:
        with patch("sova.config.loader.load_config", side_effect=FileNotFoundError("no config")):
            checks = await _check_awareness_providers(tmp_path)

        assert len(checks) == 1
        assert checks[0].passed is False

    async def test_check_awareness_providers_timeout_reported_as_failed_check(self, tmp_path: Path) -> None:
        """A hung provider must time out instead of blocking the caller forever."""

        async def _hangs() -> tuple[bool, str]:
            await asyncio.sleep(999)
            return True, "unreachable"

        fake_provider = MagicMock()
        fake_provider.name = "gmail"
        fake_provider.health_check = _hangs

        with (
            patch("sova.config.loader.load_config") as mock_cfg,
            patch("sova.awareness.create_providers", return_value=[fake_provider]),
            patch("sova.utils.diagnostics._AWARENESS_HEALTH_CHECK_TIMEOUT", 0.05),
        ):
            mock_cfg.return_value.awareness.enabled = True
            mock_cfg.return_value.awareness.providers = ["gmail"]

            checks = await _check_awareness_providers(tmp_path)

        assert len(checks) == 1
        check = checks[0]
        assert check.name == "awareness: gmail"
        assert check.passed is False
        assert check.required is False

    async def test_check_awareness_providers_reports_exception_not_cancellation(self, tmp_path: Path) -> None:
        """A BaseException branch must not swallow CancelledError as a failed check."""

        async def _raises_value_error() -> tuple[bool, str]:
            raise ValueError("boom")

        async def _raises_cancelled() -> tuple[bool, str]:
            raise asyncio.CancelledError()

        provider_ok = MagicMock()
        provider_ok.name = "gmail"
        provider_ok.health_check = _raises_value_error

        provider_cancelled = MagicMock()
        provider_cancelled.name = "gcal"
        provider_cancelled.health_check = _raises_cancelled

        with (
            patch("sova.config.loader.load_config") as mock_cfg,
            patch("sova.awareness.create_providers", return_value=[provider_ok]),
        ):
            mock_cfg.return_value.awareness.enabled = True
            mock_cfg.return_value.awareness.providers = ["gmail"]

            checks = await _check_awareness_providers(tmp_path)

        assert len(checks) == 1
        assert checks[0].name == "awareness: gmail"
        assert checks[0].passed is False
        assert "boom" in checks[0].detail

        # A CancelledError raised from health_check must propagate, not be
        # reported as a failed check row.
        with (
            patch("sova.config.loader.load_config") as mock_cfg,
            patch("sova.awareness.create_providers", return_value=[provider_cancelled]),
            pytest.raises(asyncio.CancelledError),
        ):
            mock_cfg.return_value.awareness.enabled = True
            mock_cfg.return_value.awareness.providers = ["gcal"]

            await _check_awareness_providers(tmp_path)


# ---------------------------------------------------------------------------
# Ollama check
# ---------------------------------------------------------------------------


def _mock_llm_config(
    mock_cfg: MagicMock,
    *,
    routing: dict[str, str] | None = None,
    model_aliases: dict[str, str] | None = None,
    model: str = "",
    fallback_model: str = "",
    provider: str = "claude-code",
) -> None:
    """Populate a patched load_config mock with concrete llm fields.

    Every field _check_ollama reads must be a real string or dict: a bare
    MagicMock attribute satisfies `.startswith("ollama/")` (and compares
    unequal to "ollama") and would add a phantom model to every check.
    """
    mock_cfg.return_value.llm.routing = routing or {}
    mock_cfg.return_value.llm.model_aliases = model_aliases or {}
    mock_cfg.return_value.llm.model = model
    mock_cfg.return_value.llm.fallback_model = fallback_model
    mock_cfg.return_value.llm.provider = provider


class TestOllamaCheck:
    async def test_no_ollama_models_returns_empty(self, tmp_path: Path) -> None:
        with patch("sova.config.loader.load_config") as mock_cfg:
            _mock_llm_config(mock_cfg, routing={"trivial": "haiku"})
            checks = await _check_ollama(tmp_path)
            assert checks == []

    async def test_ollama_not_installed(self, tmp_path: Path) -> None:
        with (
            patch("sova.config.loader.load_config") as mock_cfg,
            patch("sova.utils.diagnostics.shutil.which", return_value=None),
        ):
            _mock_llm_config(mock_cfg, routing={"triage": "ollama/qwen3:8b"})
            checks = await _check_ollama(tmp_path)
            assert len(checks) == 1
            assert checks[0].name == "ollama CLI"
            assert checks[0].passed is False

    async def test_ollama_not_running(self, tmp_path: Path) -> None:
        with (
            patch("sova.config.loader.load_config") as mock_cfg,
            patch("sova.utils.diagnostics.shutil.which", return_value="/usr/local/bin/ollama"),
            patch("sova.utils.diagnostics.run", new_callable=AsyncMock) as mock_run,
        ):
            _mock_llm_config(mock_cfg, routing={"triage": "ollama/qwen3:8b"})
            mock_run.return_value = MagicMock(success=False, stdout="")
            checks = await _check_ollama(tmp_path)
            assert any(c.name == "ollama running" and c.passed is False for c in checks)

    async def test_ollama_model_installed(self, tmp_path: Path) -> None:
        with (
            patch("sova.config.loader.load_config") as mock_cfg,
            patch("sova.utils.diagnostics.shutil.which", return_value="/usr/local/bin/ollama"),
            patch("sova.utils.diagnostics.run", new_callable=AsyncMock) as mock_run,
        ):
            _mock_llm_config(mock_cfg, routing={"triage": "ollama/qwen3:8b"})
            mock_run.return_value = MagicMock(
                success=True,
                stdout="NAME\tID\tSIZE\tMODIFIED\nqwen3:8b\tabc123\t5.0 GB\t2 hours ago\n",
            )
            checks = await _check_ollama(tmp_path)
            assert any(c.name == "ollama running" and c.passed is True for c in checks)
            model_check = [c for c in checks if "qwen3" in c.name]
            assert model_check
            assert model_check[0].passed is True

    async def test_alias_map_targets_are_checked(self, tmp_path: Path) -> None:
        """An alias pointing at a local model must be checked like a routing entry."""
        with (
            patch("sova.config.loader.load_config") as mock_cfg,
            patch("sova.utils.diagnostics.shutil.which", return_value="/usr/local/bin/ollama"),
            patch("sova.utils.diagnostics.run", new_callable=AsyncMock) as mock_run,
        ):
            _mock_llm_config(mock_cfg, model_aliases={"smart": "ollama/llama3.1:70b"})
            mock_run.return_value = MagicMock(success=True, stdout="NAME\tID\nqwen3:8b\tabc123\n")
            checks = await _check_ollama(tmp_path)

        model_check = [c for c in checks if "llama3.1" in c.name]
        assert model_check
        assert model_check[0].passed is False

    async def test_ollama_model_tag_mismatch_is_not_reported_installed(self, tmp_path: Path) -> None:
        """A configured tag must not match a different installed tag of the same base model."""
        with (
            patch("sova.config.loader.load_config") as mock_cfg,
            patch("sova.utils.diagnostics.shutil.which", return_value="/usr/local/bin/ollama"),
            patch("sova.utils.diagnostics.run", new_callable=AsyncMock) as mock_run,
        ):
            _mock_llm_config(mock_cfg, routing={"triage": "ollama/llama3.1:70b"})
            mock_run.return_value = MagicMock(success=True, stdout="NAME\tID\nllama3.1:8b\tabc123\n")
            checks = await _check_ollama(tmp_path)

        model_check = [c for c in checks if "llama3.1" in c.name]
        assert model_check
        assert model_check[0].passed is False

    async def test_ollama_model_without_tag_matches_latest(self, tmp_path: Path) -> None:
        """A configured model with no explicit tag matches an installed ':latest' pull."""
        with (
            patch("sova.config.loader.load_config") as mock_cfg,
            patch("sova.utils.diagnostics.shutil.which", return_value="/usr/local/bin/ollama"),
            patch("sova.utils.diagnostics.run", new_callable=AsyncMock) as mock_run,
        ):
            _mock_llm_config(mock_cfg, routing={"triage": "ollama/llama3.1"})
            mock_run.return_value = MagicMock(success=True, stdout="NAME\tID\nllama3.1:latest\tabc123\n")
            checks = await _check_ollama(tmp_path)

        model_check = [c for c in checks if "llama3.1" in c.name]
        assert model_check
        assert model_check[0].passed is True

    async def test_ollama_provider_without_prefix_is_flagged(self, tmp_path: Path) -> None:
        """provider = 'ollama' with an unprefixed model must not silently check nothing."""
        with patch("sova.config.loader.load_config") as mock_cfg:
            _mock_llm_config(mock_cfg, provider="ollama", model="llama3.1")
            checks = await _check_ollama(tmp_path)

        assert len(checks) == 1
        assert checks[0].name == "ollama model prefix"
        assert checks[0].passed is False
        assert "ollama/" in checks[0].detail

    async def test_non_ollama_provider_without_models_stays_silent(self, tmp_path: Path) -> None:
        with patch("sova.config.loader.load_config") as mock_cfg:
            _mock_llm_config(mock_cfg, provider="openai", model="gpt-5")
            assert await _check_ollama(tmp_path) == []

    async def test_llm_model_field_is_checked(self, tmp_path: Path) -> None:
        """provider = 'ollama' with llm.model set directly (no routing entry) is checked."""
        with (
            patch("sova.config.loader.load_config") as mock_cfg,
            patch("sova.utils.diagnostics.shutil.which", return_value="/usr/local/bin/ollama"),
            patch("sova.utils.diagnostics.run", new_callable=AsyncMock) as mock_run,
        ):
            _mock_llm_config(mock_cfg, model="ollama/llama3.1")
            mock_run.return_value = MagicMock(success=True, stdout="NAME\tID\nqwen3:8b\tabc123\n")
            checks = await _check_ollama(tmp_path)

        model_check = [c for c in checks if "llama3.1" in c.name]
        assert model_check
        assert model_check[0].passed is False

    async def test_llm_fallback_model_field_is_checked(self, tmp_path: Path) -> None:
        with (
            patch("sova.config.loader.load_config") as mock_cfg,
            patch("sova.utils.diagnostics.shutil.which", return_value="/usr/local/bin/ollama"),
            patch("sova.utils.diagnostics.run", new_callable=AsyncMock) as mock_run,
        ):
            _mock_llm_config(mock_cfg, model="gpt-5", fallback_model="ollama/llama3.1")
            mock_run.return_value = MagicMock(success=True, stdout="NAME\tID\nllama3.1:latest\tabc123\n")
            checks = await _check_ollama(tmp_path)

        model_check = [c for c in checks if "llama3.1" in c.name]
        assert model_check
        assert model_check[0].passed is True

    async def test_ollama_model_not_pulled(self, tmp_path: Path) -> None:
        with (
            patch("sova.config.loader.load_config") as mock_cfg,
            patch("sova.utils.diagnostics.shutil.which", return_value="/usr/local/bin/ollama"),
            patch("sova.utils.diagnostics.run", new_callable=AsyncMock) as mock_run,
        ):
            _mock_llm_config(mock_cfg, routing={"triage": "ollama/qwen3:8b"})
            mock_run.return_value = MagicMock(
                success=True,
                stdout="NAME\tID\tSIZE\tMODIFIED\nllama3:8b\tabc123\t5.0 GB\t2 hours ago\n",
            )
            checks = await _check_ollama(tmp_path)
            model_check = [c for c in checks if "qwen3" in c.name]
            assert model_check
            assert model_check[0].passed is False
            assert "ollama pull" in model_check[0].detail


# ---------------------------------------------------------------------------
# RTK check
# ---------------------------------------------------------------------------


def test_check_rtk_available() -> None:
    with patch("sova.utils.diagnostics.shutil.which", return_value="/usr/local/bin/rtk"):
        checks = _check_rtk()
    assert len(checks) == 1
    check = checks[0]
    assert check.name == "rtk"
    assert check.passed is True
    assert check.required is False


def test_check_rtk_missing() -> None:
    with patch("sova.utils.diagnostics.shutil.which", return_value=None):
        checks = _check_rtk()
    assert len(checks) == 1
    check = checks[0]
    assert check.name == "rtk"
    assert check.passed is False
    assert check.required is False


# ---------------------------------------------------------------------------
# Dependency lock drift
# ---------------------------------------------------------------------------

_PACKAGING = importlib.metadata.version("packaging")


def test_check_dependency_lock_is_silent_without_a_lock(tmp_path: Path) -> None:
    """A wheel install ships no uv.lock, so there is nothing to compare and no row."""
    assert _check_dependency_lock(tmp_path / "uv.lock") == []


@pytest.mark.parametrize(
    ("locked_versions", "passed"),
    [
        pytest.param([_PACKAGING], True, id="installed-matches-lock"),
        pytest.param(["0.0.1"], False, id="installed-outside-lock"),
        pytest.param(["0.0.1", _PACKAGING], True, id="any-platform-fork-matches"),
    ],
)
def test_check_dependency_lock_compares_installed_versions(
    tmp_path: Path, locked_versions: list[str], passed: bool
) -> None:
    entries = [f'[[package]]\nname = "packaging"\nversion = "{version}"\n' for version in locked_versions]
    # A locked package that is not installed, and the editable root with no version, are both ignored.
    entries.append('[[package]]\nname = "sova-not-an-installed-package"\nversion = "1.0"\n')
    entries.append(
        '[[package]]\nname = "sova"\nsource = { editable = "." }\n'
        'dependencies = [{ name = "packaging" }, { name = "sova-not-an-installed-package" }]\n'
    )
    lock = tmp_path / "uv.lock"
    lock.write_text("version = 1\n\n" + "\n".join(entries), encoding="utf-8")

    [check] = _check_dependency_lock(lock)

    assert check.name == "dependency lock"
    assert check.required is False
    assert check.passed is passed
    if not passed:
        assert f"packaging {_PACKAGING} (lock 0.0.1)" in check.detail
        assert "make sync" in check.detail


def _write_pyproject(tmp_path: Path, dependencies: list[str], name: str = "sova") -> Path:
    """A pyproject.toml declaring *dependencies* for the distribution *name*."""
    pyproject = tmp_path / "pyproject.toml"
    declared = ", ".join(json.dumps(spec) for spec in dependencies)
    pyproject.write_text(f'[project]\nname = "{name}"\ndependencies = [{declared}]\n', encoding="utf-8")
    return pyproject


@pytest.mark.parametrize(
    ("dependency", "unmet"),
    [
        pytest.param("packaging>=0.1,<999", None, id="meets-floor"),
        pytest.param("packaging>=999.0", f"packaging {_PACKAGING} (requires >=999.0)", id="below-floor"),
        pytest.param("packaging~=999.0", f"packaging {_PACKAGING} (requires ~=999.0)", id="below-compatible-release"),
        pytest.param("packaging==999.0", f"packaging {_PACKAGING} (requires ==999.0)", id="below-pin"),
        pytest.param("packaging==999.*", f"packaging {_PACKAGING} (requires ==999.*)", id="below-wildcard-pin"),
        pytest.param("sova-not-an-installed-package>=1.0", "sova-not-an-installed-package not installed", id="missing"),
        pytest.param("packaging>=999.0; extra == 'x'", None, id="extra-only"),
    ],
)
def test_check_core_dependency_floors_fails_below_a_declared_floor(
    tmp_path: Path, dependency: str, unmet: str | None
) -> None:
    [check] = _check_core_dependency_floors(_write_pyproject(tmp_path, [dependency]))

    assert check.required is True
    assert check.passed is (unmet is None)
    if unmet is not None:
        assert unmet in check.detail
        assert "make sync" in check.detail


@pytest.mark.parametrize(
    ("installed", "dependency", "passed"),
    [
        pytest.param("1.2.0rc1", "pkg>=1.0", True, id="prerelease-meets-floor"),
        pytest.param("1.0rc1", "pkg>=1.0", False, id="prerelease-below-floor"),
        pytest.param("1.3.dev1", "pkg>=1.2", True, id="dev-meets-floor"),
        pytest.param("2.0", "pkg>=1.0,<1.5", True, id="above-upper-cap"),
        pytest.param("2.0", "pkg~=1.4", True, id="above-compatible-release"),
        pytest.param("1.3", "pkg~=1.4", False, id="below-compatible-release"),
        pytest.param("1.3", "pkg==1.2", True, id="above-pin"),
        pytest.param("1.0", "pkg==1.2", False, id="below-pin"),
        pytest.param("1.2.0rc1", "pkg==1.2.*", True, id="prerelease-in-wildcard"),
        pytest.param("1.1.9", "pkg==1.2.*", False, id="below-wildcard"),
        pytest.param("1.0", "pkg>1.0", False, id="at-exclusive-floor"),
        pytest.param("1.0", "pkg===1.0", True, id="arbitrary-equality-match"),
        pytest.param("0.9", "pkg===1.0", False, id="below-arbitrary-equality"),
        pytest.param("custom-build", "pkg===custom-build", True, id="non-pep440-arbitrary-match"),
        pytest.param("1.0", "pkg!=1.0,<2", True, id="no-lower-bound"),
    ],
)
def test_check_core_dependency_floors_compares_only_lower_bounds(
    tmp_path: Path, installed: str, dependency: str, passed: bool
) -> None:
    """Every lower-bounding operator sets a floor; an upper cap never fails the row, a pre-release above it passes."""
    from sova.utils import diagnostics as mod

    with patch.object(mod.importlib.metadata, "version", return_value=installed):
        [check] = _check_core_dependency_floors(_write_pyproject(tmp_path, [dependency]))

    assert check.passed is passed
    if not passed:
        assert f"pkg {installed} (requires" in check.detail


def test_check_core_dependency_floors_fails_on_an_unparseable_requirement(tmp_path: Path) -> None:
    """A sync cannot repair a malformed entry, so the advice is to fix it, and the row still fails."""
    pyproject = _write_pyproject(tmp_path, ["packaging>=0.1", "packaging=>0.1"])

    [check] = _check_core_dependency_floors(pyproject)

    assert check.passed is False
    assert check.required is True
    assert "'packaging=>0.1' is not a valid requirement" in check.detail
    assert f"fix that entry in {pyproject}" in check.detail
    assert "make sync" not in check.detail


@pytest.mark.parametrize(
    ("metadata", "passed"),
    [
        pytest.param(["packaging>=0.1"], True, id="metadata-floor-met"),
        pytest.param(["packaging>=999.0"], False, id="metadata-floor-unmet"),
        pytest.param(None, False, id="metadata-without-requirements"),
    ],
)
def test_check_core_dependency_floors_ignores_another_projects_pyproject(
    tmp_path: Path, metadata: list[str] | None, passed: bool
) -> None:
    """In a wheel install the path is site-packages: a stray pyproject.toml there is not SOVA's and is not read."""
    from sova.utils import diagnostics as mod

    pyproject = _write_pyproject(tmp_path, ["packaging>=999.0"], name="Some_Other.Project")

    with patch.object(mod.importlib.metadata, "requires", return_value=metadata) as requires:
        [check] = _check_core_dependency_floors(pyproject)

    requires.assert_called_once_with("sova")
    assert check.passed is passed
    # Not SOVA's checkout, so no Makefile to run.
    assert "make sync" not in check.detail


@pytest.mark.parametrize("source", ["checkout", "wheel"])
@pytest.mark.parametrize("in_venv", [True, False], ids=["venv", "no-venv"])
def test_check_core_dependency_floors_never_advises_breaking_system_packages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, in_venv: bool, source: str
) -> None:
    """Outside a virtualenv the fix is a new venv, in a checkout (make sync) and a wheel install (pip) alike."""
    from sova.utils import diagnostics as mod

    monkeypatch.setattr(sys, "base_prefix", "/other" if in_venv else sys.prefix)
    if source == "checkout":
        pyproject = _write_pyproject(tmp_path, ["packaging>=999.0"])
    else:
        pyproject = tmp_path / "pyproject.toml"
        monkeypatch.setattr(mod.importlib.metadata, "requires", lambda _name: ["packaging>=999.0"])

    [check] = _check_core_dependency_floors(pyproject)

    assert check.passed is False
    assert "break-system-packages" not in check.detail
    assert ("python3 -m venv .venv" in check.detail) is not in_venv
    if source == "checkout":
        assert "make sync" in check.detail
        return
    assert "make sync" not in check.detail
    if in_venv:
        assert f"{shlex.quote(sys.executable)} -m pip install --upgrade 'packaging>=999.0'" in check.detail
    else:
        # The new venv has no SOVA yet, so the install names it beside the unmet requirement.
        assert "python -m pip install --upgrade sova 'packaging>=999.0'" in check.detail


@pytest.mark.parametrize("in_venv", [True, False], ids=["venv", "no-venv"])
def test_check_dependency_lock_never_advises_breaking_system_packages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, in_venv: bool
) -> None:
    """Outside a virtualenv the fix is a new venv: pinning a shared interpreter would move other tools' packages."""
    lock = tmp_path / "uv.lock"
    lock.write_text(
        'version = 1\n\n[[package]]\nname = "packaging"\nversion = "0.0.1"\n\n'
        '[[package]]\nname = "sova"\nsource = { editable = "." }\ndependencies = [{ name = "packaging" }]\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "base_prefix", "/other" if in_venv else sys.prefix)

    [check] = _check_dependency_lock(lock)

    assert "break-system-packages" not in check.detail
    assert ("python3 -m venv .venv" in check.detail) is not in_venv


@pytest.mark.parametrize(
    ("root", "compared"),
    [
        pytest.param('dependencies = [{ name = "packaging" }]', True, id="core-dependency"),
        pytest.param('[package.optional-dependencies]\ndev = [{ name = "packaging" }]', True, id="dev-extra"),
        pytest.param('[package.optional-dependencies]\nvertex = [{ name = "packaging" }]', False, id="other-extra"),
        pytest.param('dependencies = [{ name = "middle", extra = ["x"] }]', True, id="through-a-dependency-extra"),
        pytest.param('dependencies = [{ name = "middle" }]', False, id="not-through-an-unrequested-extra"),
        pytest.param("", False, id="unrelated-to-sova"),
    ],
)
def test_check_dependency_lock_compares_only_what_make_sync_installs(tmp_path: Path, root: str, compared: bool) -> None:
    """A drifted package `make sync` would not reinstall must not warn: the suggested fix could not clear it."""
    lock = tmp_path / "uv.lock"
    lock.write_text(
        "version = 1\n\n"
        '[[package]]\nname = "packaging"\nversion = "0.0.1"\n\n'
        '[[package]]\nname = "middle"\nversion = "1.0"\n'
        '[package.optional-dependencies]\nx = [{ name = "packaging" }]\n\n'
        f'[[package]]\nname = "sova"\nsource = {{ editable = "." }}\n{root}\n',
        encoding="utf-8",
    )

    [check] = _check_dependency_lock(lock)

    assert check.passed is not compared


@pytest.mark.parametrize(
    ("content", "problem"),
    [
        pytest.param(b"[[package]\n", "cannot parse", id="invalid-toml"),
        pytest.param(b"\xff\xfe not utf-8", "cannot read", id="unreadable"),
    ],
)
def test_check_dependency_lock_warns_on_a_lock_it_cannot_use(tmp_path: Path, content: bytes, problem: str) -> None:
    """A lock that exists but cannot be used is a warning row, never the silence of a wheel install."""
    lock = tmp_path / "uv.lock"
    lock.write_bytes(content)

    [check] = _check_dependency_lock(lock)

    assert check.passed is False
    assert check.required is False
    assert problem in check.detail


# ---------------------------------------------------------------------------
# database file modes
# ---------------------------------------------------------------------------


class TestDatabaseFileModes:
    """Every .claude/sova.db* file holds plaintext secret rows, so anything but mode 0600 is a warning."""

    @staticmethod
    def _files(project: Path, modes: dict[str, int]) -> None:
        (project / ".claude").mkdir()
        for name, mode in modes.items():
            path = project / ".claude" / name
            path.write_bytes(b"x")
            path.chmod(mode)

    @pytest.mark.parametrize(
        ("modes", "flagged"),
        [
            ({"sova.db": 0o600, "sova.db-wal": 0o600, "sova.db-shm": 0o600, "sova.db.bak": 0o600}, []),
            ({"sova.db": 0o600, "sova.db.bak-models-20261030": 0o644}, [("sova.db.bak-models-20261030", "0644")]),
            ({"sova.db": 0o600, "sova.db-wal": 0o640}, [("sova.db-wal", "0640")]),
            ({"sova.db": 0o400}, [("sova.db", "0400")]),
            ({"other.db": 0o644, "sova.db": 0o600}, []),
            (
                {
                    "sova.db": 0o600,
                    "sova.db.migrate.lock": 0o644,
                    "sova.db.settings-stamp": 0o644,
                    "sova.db.settings-stamp.123.456.tmp": 0o644,
                },
                [],
            ),
        ],
        ids=[
            "all-0600",
            "world-readable-backup",
            "group-readable-sidecar",
            "stricter-is-still-not-the-policy",
            "other-db",
            "lock-and-stamp-hold-no-secrets",
        ],
    )
    def test_flags_each_file_not_at_0600(
        self, tmp_path: Path, modes: dict[str, int], flagged: list[tuple[str, str]]
    ) -> None:
        from sova.utils.diagnostics import _check_database_file_modes

        self._files(tmp_path, modes)
        rows = _check_database_file_modes(tmp_path)

        assert [(r.name, r.passed, r.required) for r in rows] == [
            (f"file mode: .claude/{name}", False, False) for name, _ in flagged
        ]
        for row, (name, mode) in zip(rows, flagged, strict=True):
            assert f"mode {mode}" in row.detail
            assert f"chmod 600 {tmp_path.resolve() / '.claude' / name}" in row.detail

    def test_a_copy_named_like_the_stamp_is_still_checked(self, tmp_path: Path) -> None:
        """Only the exact lock and stamp names are skipped, never a copy whose name merely contains one."""
        from sova.utils.diagnostics import _check_database_file_modes

        self._files(
            tmp_path, {"sova.db": 0o600, "sova.db.settings-stamp-backup": 0o644, "sova.db.migrate.lock.bak": 0o644}
        )

        assert [r.name for r in _check_database_file_modes(tmp_path)] == [
            "file mode: .claude/sova.db.migrate.lock.bak",
            "file mode: .claude/sova.db.settings-stamp-backup",
        ]

    def test_fix_hint_quotes_a_path_with_spaces(self, tmp_path: Path) -> None:
        from sova.utils.diagnostics import _check_database_file_modes

        project = tmp_path / "my project"
        project.mkdir()
        self._files(project, {"sova.db": 0o644})

        [row] = _check_database_file_modes(project)
        assert f"fix: chmod 600 '{project.resolve() / '.claude' / 'sova.db'}'" in row.detail

    def test_a_linked_worktree_checks_the_primary_checkout_database(self, tmp_path: Path) -> None:
        """A worktree reads the primary checkout's database, so doctor run there must judge that file."""
        from sova.utils.diagnostics import _check_database_file_modes

        primary = tmp_path / "primary"
        worktree = tmp_path / "worktree"
        primary.mkdir()
        worktree.mkdir()
        self._files(primary, {"sova.db": 0o644})
        (worktree / ".git").write_text("gitdir: elsewhere\n", encoding="utf-8")

        with patch("sova.config.root.resolve_config_root", return_value=primary.resolve()):
            [row] = _check_database_file_modes(worktree)

        assert row.name == "file mode: .claude/sova.db"
        assert str(primary.resolve() / ".claude" / "sova.db") in row.detail

    def test_no_claude_dir_is_silent(self, tmp_path: Path) -> None:
        from sova.utils.diagnostics import _check_database_file_modes

        assert _check_database_file_modes(tmp_path) == []

    def test_a_directory_that_cannot_be_listed_is_a_warning_not_a_clean_scan(self, tmp_path: Path) -> None:
        """``Path.glob()`` would return nothing for it, which reads as every file being 0600."""
        from sova.utils.diagnostics import _check_database_file_modes

        self._files(tmp_path, {"sova.db": 0o644})
        real_iterdir = Path.iterdir

        def iterdir(self: Path) -> object:
            if self.name == ".claude":
                raise PermissionError(13, "Permission denied")
            return real_iterdir(self)

        with patch.object(Path, "iterdir", iterdir):
            [row] = _check_database_file_modes(tmp_path)

        assert (row.name, row.passed, row.required) == ("file mode: .claude", False, False)
        assert "cannot list" in row.detail
        assert "Permission denied" in row.detail

    def test_a_symlink_is_judged_by_its_target_and_a_dangling_one_is_skipped(self, tmp_path: Path) -> None:
        from sova.utils.diagnostics import _check_database_file_modes

        self._files(tmp_path, {"sova.db": 0o600})
        target = tmp_path / "copy.db"
        target.write_bytes(b"x")
        target.chmod(0o644)
        (tmp_path / ".claude" / "sova.db.bak").symlink_to(target)
        (tmp_path / ".claude" / "sova.db-shm").symlink_to(tmp_path / "gone")

        assert [r.name for r in _check_database_file_modes(tmp_path)] == ["file mode: .claude/sova.db.bak"]

    def test_an_unreadable_mode_is_a_warning_not_a_crash(self, tmp_path: Path) -> None:
        from sova.utils.diagnostics import _check_database_file_modes

        self._files(tmp_path, {"sova.db": 0o600, "sova.db-wal": 0o600})
        real_stat = Path.stat

        def stat(self: Path, *args: object, **kwargs: object) -> os.stat_result:
            if self.name == "sova.db-wal":
                raise PermissionError(13, "Permission denied")
            return real_stat(self, *args, **kwargs)

        with patch.object(Path, "stat", stat):
            [row] = _check_database_file_modes(tmp_path)

        assert (row.name, row.passed, row.required) == ("file mode: .claude/sova.db-wal", False, False)
        assert "Permission denied" in row.detail

    def test_skipped_where_posix_modes_are_not_enforced(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from sova.utils.diagnostics import _check_database_file_modes

        self._files(tmp_path, {"sova.db": 0o644})
        monkeypatch.setattr("sova.utils.diagnostics.sys.platform", "win32")

        assert _check_database_file_modes(tmp_path) == []


def test_the_repo_gitignore_keeps_every_database_copy_out_of_git(tmp_path: Path) -> None:
    """The checks above warn about a hand-made copy; the ignore rules keep one from being committed (#1381)."""
    import shutil
    import subprocess

    repo_root = Path(__file__).resolve().parent.parent
    shutil.copy(repo_root / ".gitignore", tmp_path / ".gitignore")
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, env=env, check=True)
    paths = [
        ".claude/sova.db",
        ".claude/sova.db-wal",
        ".claude/sova.db-shm",
        ".claude/sova.db.bak-models-20261030",
        ".claude/mcp_secret",
        "elsewhere/app.db.bak.1",
    ]

    result = subprocess.run(
        ["git", "check-ignore", "--no-index", *paths], cwd=tmp_path, env=env, capture_output=True, text=True
    )

    assert result.stdout.split() == paths


def _git(cwd: Path, *args: str) -> None:
    import subprocess

    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


class TestSecretFilesIgnored:
    """``sova doctor`` warns about each secret-bearing ``.claude/`` file git does not ignore or does track (#1722)."""

    @pytest.fixture(autouse=True)
    def _no_global_git_config(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A developer's global excludes file (``*.db``, ``.claude/``) would otherwise make the probes pass."""
        monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
        monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
        monkeypatch.setenv("XDG_CONFIG_HOME", os.devnull)

    @staticmethod
    def _remove(checkout: Path) -> str:
        """The index fix: it names the checkout and matches the path literally."""
        return f"git -C {shlex.quote(str(checkout))} --literal-pathspecs rm --cached"

    @staticmethod
    async def _rows(project: Path) -> list[tuple[str, str]]:
        from sova.utils.diagnostics import _check_secret_files_ignored

        rows = await _check_secret_files_ignored(project)
        assert all(not r.passed and not r.required for r in rows)
        return [(r.name, r.detail) for r in rows]

    async def test_warns_about_an_unignored_daily_backup_that_does_not_exist_yet(self, tmp_path: Path) -> None:
        from tests.process_fakes import init_git_project

        project = init_git_project(tmp_path / "project")

        rows = dict(await self._rows(project))

        assert not (project / ".claude").exists()
        assert "sova install --update" in rows["git ignore: .claude/sova.db.daily"]
        assert "git ignore: .claude/mcp_secret" in rows

    @pytest.mark.parametrize("nested", [False, True], ids=["repo-root", "subdirectory-of-the-repo"])
    async def test_install_update_clears_every_warning(self, tmp_path: Path, nested: bool) -> None:
        from sova.cli.commands.project import _exclude_runtime_files
        from tests.process_fakes import init_git_project

        root = init_git_project(tmp_path / "project")
        project = root / "sub" if nested else root
        (project / ".claude").mkdir(parents=True)
        (project / ".claude" / "sova.db.copy-by-hand").write_text("x", encoding="utf-8")
        assert "git ignore: .claude/sova.db.copy-by-hand" in dict(await self._rows(project))

        await _exclude_runtime_files(project)

        assert await self._rows(project) == []

    @pytest.mark.parametrize("ignore_file", [".gitignore", ".git/info/exclude"])
    async def test_an_ignore_rule_for_the_whole_claude_dir_passes(self, tmp_path: Path, ignore_file: str) -> None:
        from tests.process_fakes import init_git_project

        project = init_git_project(tmp_path / "project")
        (project / ".claude").mkdir()
        (project / ".claude" / "sova.db").write_text("x", encoding="utf-8")
        (project / ignore_file).write_text(".claude/\n", encoding="utf-8")

        assert await self._rows(project) == []

    @pytest.mark.parametrize(
        ("ignore_claude", "expected"),
        [
            (False, ["git tracked: .claude/sova.db"]),
            (True, ["git tracked: .claude/sova.db"]),
        ],
        ids=["tracked-and-not-ignored-one-row", "tracked-and-ignored"],
    )
    async def test_a_tracked_database_names_git_rm_cached(
        self, tmp_path: Path, ignore_claude: bool, expected: list[str]
    ) -> None:
        from tests.process_fakes import init_git_project

        project = init_git_project(tmp_path / "project")
        (project / ".claude").mkdir()
        (project / ".claude" / "sova.db").write_text("x", encoding="utf-8")
        _git(project, "add", "-f", ".claude/sova.db")
        if ignore_claude:
            (project / ".gitignore").write_text(".claude/\n", encoding="utf-8")

        rows = dict(await self._rows(project))

        detail = rows["git tracked: .claude/sova.db"]
        assert [name for name in rows if name.endswith(".claude/sova.db")] == expected
        assert f"{self._remove(project)} .claude/sova.db" in detail
        assert ("sova install --update" in detail) is (not ignore_claude)

    async def test_a_path_with_a_space_is_reported_intact_and_quoted(self, tmp_path: Path) -> None:
        from tests.process_fakes import init_git_project

        project = init_git_project(tmp_path / "project")
        (project / ".claude").mkdir()
        (project / ".claude" / "sova.db copy").write_text("x", encoding="utf-8")
        _git(project, "add", ".claude/sova.db copy")

        rows = dict(await self._rows(project))

        assert "git ignore: .claude/sova.db copy" not in rows
        assert f"{self._remove(project)} '.claude/sova.db copy'" in rows["git tracked: .claude/sova.db copy"]

    async def test_never_reports_the_lock_pending_record_or_settings_stamp(self, tmp_path: Path) -> None:
        from tests.process_fakes import init_git_project

        project = init_git_project(tmp_path / "project")
        (project / ".claude").mkdir()
        names = [
            "sova.db.migrate.lock",
            "sova.db.migrate.pending",
            "sova.db.settings-stamp",
            "sova.db.settings-stamp.1.2.tmp",
        ]
        for name in names:
            (project / ".claude" / name).write_text("x", encoding="utf-8")
        _git(project, "add", *(f".claude/{name}" for name in names))

        reported = {name.split(": ", 1)[1] for name, _ in await self._rows(project)}

        assert reported.isdisjoint(f".claude/{name}" for name in names)
        assert ".claude/sova.db" in reported

    async def test_a_project_outside_git_gets_no_row(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
        project = tmp_path / "project"
        (project / ".claude").mkdir(parents=True)
        (project / ".claude" / "sova.db").write_text("x", encoding="utf-8")

        assert await self._rows(project) == []

    async def test_a_linked_worktree_probes_the_owning_checkout(self, tmp_path: Path) -> None:
        """The primary's untracked ``.gitignore`` ignores ``.claude/``; the worktree has none, so only a probe run
        in the primary checkout comes back clean, and only the primary has the hand-made copy."""
        from tests.process_fakes import init_git_project

        primary = init_git_project(tmp_path / "primary")
        (primary / ".claude").mkdir()
        (primary / ".claude" / "sova.db.copy-by-hand").write_text("x", encoding="utf-8")
        _git(primary, "worktree", "add", "-q", "-b", "wt", str(tmp_path / "wt"))
        worktree = tmp_path / "wt"
        assert [n for n, _ in await self._rows(worktree)] == [n for n, _ in await self._rows(primary)]
        assert "git ignore: .claude/sova.db.copy-by-hand" in dict(await self._rows(worktree))

        (primary / ".gitignore").write_text(".claude/\n", encoding="utf-8")

        assert await self._rows(worktree) == []

    async def test_a_tracked_file_in_the_owning_checkout_gets_a_fix_that_names_it(self, tmp_path: Path) -> None:
        """Run from a worktree, a bare ``git rm --cached`` would act on the worktree's own index."""
        from tests.process_fakes import init_git_project

        primary = init_git_project(tmp_path / "primary")
        (primary / ".claude").mkdir()
        (primary / ".claude" / "sova.db").write_text("x", encoding="utf-8")
        _git(primary, "add", "-f", ".claude/sova.db")
        _git(primary, "commit", "-q", "-m", "track the database")
        _git(primary, "worktree", "add", "-q", "-b", "wt", str(tmp_path / "wt"))
        # The worktree checked the tracked file out too, which would make it its own config owner.
        _git(tmp_path / "wt", "rm", "-q", "--cached", ".claude/sova.db")
        (tmp_path / "wt" / ".claude" / "sova.db").unlink()

        from_worktree = dict(await self._rows(tmp_path / "wt"))
        from_primary = dict(await self._rows(primary))

        from sova.config.loader import owning_config_dir

        detail = from_worktree["git tracked: .claude/sova.db"]
        assert f"{self._remove(owning_config_dir(tmp_path / 'wt'))} .claude/sova.db" in detail
        assert f"{self._remove(primary)} .claude/sova.db" in from_primary["git tracked: .claude/sova.db"]

    async def test_a_tracked_copy_deleted_from_disk_is_still_reported(self, tmp_path: Path) -> None:
        """Git owns the tracking state: the index entry stays after the file is removed without staging it."""
        from tests.process_fakes import init_git_project

        project = init_git_project(tmp_path / "project")
        (project / ".claude").mkdir()
        copy = project / ".claude" / "sova.db.copy-by-hand"
        copy.write_text("x", encoding="utf-8")
        _git(project, "add", "-f", ".claude/sova.db.copy-by-hand")
        copy.unlink()

        assert "git tracked: .claude/sova.db.copy-by-hand" in dict(await self._rows(project))

    async def test_the_index_fix_matches_a_wildcard_name_literally(self, tmp_path: Path) -> None:
        from tests.process_fakes import init_git_project

        project = init_git_project(tmp_path / "project")
        (project / ".claude").mkdir()
        (project / ".claude" / "sova.db.[a]").write_text("x", encoding="utf-8")
        _git(project, "add", "-f", ".claude/sova.db.[a]")

        detail = dict(await self._rows(project))["git tracked: .claude/sova.db.[a]"]

        assert f"{self._remove(project)} '.claude/sova.db.[a]'" in detail

    @pytest.mark.parametrize("variable", ["GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"])
    async def test_an_inherited_git_location_variable_does_not_redirect_the_probe(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variable: str
    ) -> None:
        from tests.process_fakes import init_git_project

        project = init_git_project(tmp_path / "project")
        (project / ".claude").mkdir()
        (project / ".claude" / "sova.db").write_text("x", encoding="utf-8")
        _git(project, "add", "-f", ".claude/sova.db")
        other = init_git_project(tmp_path / "other")
        monkeypatch.setenv(variable, str(other / ".git" / "index") if variable == "GIT_INDEX_FILE" else str(other))

        assert "git tracked: .claude/sova.db" in dict(await self._rows(project))

    async def test_an_unlistable_claude_dir_is_one_warning_row(self, tmp_path: Path) -> None:
        from sova.utils.diagnostics import _check_secret_files_ignored
        from tests.process_fakes import init_git_project

        project = init_git_project(tmp_path / "project")
        (project / ".claude").write_text("not a directory", encoding="utf-8")

        rows = await _check_secret_files_ignored(project)

        assert [(r.name, r.passed) for r in rows] == [("secret files ignored by git", False)]
        assert "cannot list the database directory" in rows[0].detail

    async def test_a_non_english_locale_does_not_make_a_non_repository_a_warning(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Git translates 'not a git repository'; the probe pins the C locale so the message stays matchable."""
        from sova.utils import diagnostics as mod

        monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
        monkeypatch.setenv("LANGUAGE", "de")
        monkeypatch.setenv("LC_ALL", "de_DE.UTF-8")
        project = tmp_path / "project"
        project.mkdir()
        real_run = mod.run
        seen: list[dict[str, str] | None] = []

        async def spy_run(*args: str, **kwargs: Any) -> ShellResult:
            seen.append(kwargs.get("env"))
            return await real_run(*args, **kwargs)

        with patch.object(mod, "run", side_effect=spy_run):
            assert await mod._check_secret_files_ignored(project) == []

        assert seen
        assert all(env is not None and env["LC_ALL"] == "C" and env["LANGUAGE"] == "C" for env in seen)

    @pytest.mark.parametrize("failing", ["rev-parse", "check-ignore", "ls-files"])
    @pytest.mark.parametrize(
        "failure",
        [
            ShellResult(returncode=129, stdout="", stderr="fatal: boom"),
            ShellResult(returncode=-1, stdout="", stderr="Command timed out after 15s", timed_out=True),
            FileNotFoundError(2, "No such file or directory"),
        ],
        ids=["unexpected-exit", "timeout", "git-missing"],
    )
    async def test_a_failing_git_call_is_one_warning_row(
        self, tmp_path: Path, failing: str, failure: ShellResult | OSError
    ) -> None:
        from sova.utils import diagnostics as mod
        from tests.process_fakes import init_git_project

        project = init_git_project(tmp_path / "project")
        real_run = mod.run

        async def fake_run(*args: str, **kwargs: Any) -> ShellResult:
            if failing in args:
                if isinstance(failure, OSError):
                    raise failure
                return failure
            return await real_run(*args, **kwargs)

        with patch.object(mod, "run", side_effect=fake_run):
            rows = await mod._check_secret_files_ignored(project)

        assert [(r.name, r.passed) for r in rows] == [("secret files ignored by git", False)]
        assert rows[0].detail.startswith("cannot check: ")

    async def test_a_work_tree_check_that_says_false_is_no_row(self, tmp_path: Path) -> None:
        """A bare repository or a project inside a ``.git`` directory has no index to probe."""
        from sova.utils import diagnostics as mod
        from tests.process_fakes import init_git_project

        project = init_git_project(tmp_path / "project")
        real_run = mod.run

        async def fake_run(*args: str, **kwargs: Any) -> ShellResult:
            if "rev-parse" in args:
                return ShellResult(returncode=0, stdout="false\n", stderr="")
            return await real_run(*args, **kwargs)

        with patch.object(mod, "run", side_effect=fake_run):
            assert await mod._check_secret_files_ignored(project) == []

    async def test_a_dangling_gitfile_is_a_warning_not_a_clean_result(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Git says 'not a git repository: <path>' for a gitfile whose primary is gone: a failure, not no repository."""
        monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
        project = tmp_path / "project"
        project.mkdir()
        (project / ".git").write_text(f"gitdir: {tmp_path}/gone/.git/worktrees/wt\n", encoding="utf-8")

        rows = await self._rows(project)

        assert [name for name, _ in rows] == ["secret files ignored by git"]
        assert rows[0][1].startswith("cannot check: ")

    async def test_a_symlinked_claude_dir_has_nothing_git_can_commit(self, tmp_path: Path) -> None:
        """``git check-ignore`` refuses a path beyond a symlink, and git cannot stage one, so no row either way."""
        from tests.process_fakes import init_git_project

        project = init_git_project(tmp_path / "project")
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        (project / ".claude").symlink_to(elsewhere, target_is_directory=True)

        assert await self._rows(project) == []

    @pytest.mark.parametrize(
        "suffix",
        [
            pytest.param("DAILY_BACKUP_SUFFIX", id="daily"),
            pytest.param("PRE_RESTORE_SUFFIX", id="pre-restore"),
            pytest.param("PRE_MIGRATION_BACKUP_SUFFIX", id="pre-migration"),
            pytest.param("MANUAL_BACKUP_SUFFIX", id="manual"),
        ],
    )
    def test_every_backup_suffix_has_a_probe(self, suffix: str) -> None:
        """The probe list is a literal (no upward import from sova/db/), so this pins it to the constants."""
        from sova.db import backup, session
        from sova.utils.diagnostics import _SECRET_FILE_PROBES

        value = getattr(backup, suffix, None) or getattr(session, suffix)

        assert f"sova{value}" in _SECRET_FILE_PROBES or f"sova.db{value}" in _SECRET_FILE_PROBES

    @pytest.mark.parametrize("sidecar", ["-wal", "-shm"])
    def test_the_pre_restore_copy_has_a_probe_for_each_sidecar(self, sidecar: str) -> None:
        """A restore keeps the live database's sidecars as ``sova.db.pre-restore-wal`` and ``-shm``."""
        from sova.db import backup, session
        from sova.utils.diagnostics import _SECRET_FILE_PROBES

        assert sidecar in session._SQLITE_SIDECAR_SUFFIXES
        assert f"sova{backup.PRE_RESTORE_SUFFIX}{sidecar}" in _SECRET_FILE_PROBES


# ---------------------------------------------------------------------------
# run_all_checks ordering
# ---------------------------------------------------------------------------


async def test_run_all_checks_includes_the_schema_check(tmp_path: Path) -> None:
    """run_all_checks() must include every check's row, or the check exists but never
    reaches a caller (CLI or dashboard)."""
    from contextlib import ExitStack

    from sova.utils import diagnostics as mod

    with ExitStack() as stack:
        for name in (
            "_check_git",
            "_check_gh_cli",
            "_check_claude_cli",
            "_check_git_identity",
            "_check_secret_files_ignored",
            "_check_llm_provider",
            "_check_ollama",
            "_check_agent_runtime",
            "_check_awareness_providers",
        ):
            stack.enter_context(patch.object(mod, name, new_callable=AsyncMock, return_value=[]))
        for name in (
            "_check_terminal_notifier",
            "_check_rtk",
            "_check_sova_config",
            "_check_install_completeness",
            "_check_keyring_secrets",
            "_check_database_file_modes",
        ):
            stack.enter_context(patch.object(mod, name, new_callable=MagicMock, return_value=[]))
        stack.enter_context(
            patch.object(
                mod,
                "_check_git_hooks",
                new_callable=AsyncMock,
                return_value=DiagnosticCheck("git hooks", True, "", False),
            )
        )
        stack.enter_context(
            patch.object(
                mod,
                "_check_database_schema",
                new_callable=AsyncMock,
                return_value=[DiagnosticCheck("database schema", True, "at head (050)", False)],
            )
        )

        checks = await mod.run_all_checks(tmp_path)

    assert DiagnosticCheck("database schema", True, "at head (050)", False) in checks


@pytest.mark.usefixtures("stub_agent_clis")
async def test_a_raising_check_is_one_failed_row_and_the_rest_still_run(tmp_path: Path) -> None:
    """A check with no internal guard must not abort the whole report.

    `sova doctor` would print a traceback instead of its table, and the
    dashboard panel would lose all sixteen rows to one batch-level failure.
    """
    from sova.utils import diagnostics as mod

    with (
        patch.object(mod, "_check_gh_cli", new_callable=AsyncMock, return_value=[]),
        patch.object(mod, "_check_install_completeness", side_effect=OSError("disk gone")),
    ):
        checks = await mod.run_all_checks(tmp_path)

    crashed = [c for c in checks if c.name == "install completeness"]
    assert len(crashed) == 1
    assert crashed[0].passed is False
    # Optional, so a broken check never fails `sova doctor` with exit code 1.
    assert crashed[0].required is False
    assert "disk gone" in crashed[0].detail
    # Every other check still reported.
    assert any(c.name == "Python >= 3.12" and c.passed for c in checks)


@pytest.mark.usefixtures("stub_agent_clis")
async def test_a_raising_check_does_not_swallow_cancellation(tmp_path: Path) -> None:
    """CancelledError derives from BaseException and must keep propagating."""
    from sova.utils import diagnostics as mod

    with (
        patch.object(mod, "_check_gh_cli", new_callable=AsyncMock, return_value=[]),
        patch.object(mod, "_check_rtk", side_effect=asyncio.CancelledError),
    ):
        with pytest.raises(asyncio.CancelledError):
            await mod.run_all_checks(tmp_path)


# ---------------------------------------------------------------------------
# Config discovery and validation
# ---------------------------------------------------------------------------


class TestSovaConfigCheck:
    """`_check_sova_config` reports where config came from, then validates it."""

    def test_config_source_is_the_database_when_db_config_loads(self, tmp_path: Path) -> None:
        with patch("sova.config.db_loader._try_load_from_db", return_value=MagicMock()):
            with patch("sova.utils.diagnostics._validate_sova_config", return_value=[]):
                checks = _check_sova_config(tmp_path)

        config_rows = [c for c in checks if c.name == "config"]
        assert len(config_rows) == 1
        assert config_rows[0].passed is True
        assert config_rows[0].detail == "database"
        # No sova.toml on disk, so no legacy row.
        assert not any(c.name == "legacy sova.toml" for c in checks)

    def test_config_source_is_the_toml_path_when_only_a_toml_exists(self, tmp_path: Path) -> None:
        (tmp_path / "sova.toml").write_text("[task_source]\ntype = 'github'\n")

        with patch("sova.config.db_loader._try_load_from_db", return_value=None):
            with patch("sova.utils.diagnostics._validate_sova_config", return_value=[]):
                checks = _check_sova_config(tmp_path)

        config_rows = [c for c in checks if c.name == "config"]
        assert config_rows[0].passed is True
        assert config_rows[0].detail == str(tmp_path / "sova.toml")

    def test_a_toml_alongside_db_config_reports_a_legacy_row(self, tmp_path: Path) -> None:
        """Both present is actionable: the DB wins and the toml is silently ignored."""
        (tmp_path / "sova.toml").write_text("[task_source]\ntype = 'github'\n")

        with patch("sova.config.db_loader._try_load_from_db", return_value=MagicMock()):
            with patch("sova.utils.diagnostics._validate_sova_config", return_value=[]):
                checks = _check_sova_config(tmp_path)

        legacy = [c for c in checks if c.name == "legacy sova.toml"]
        assert len(legacy) == 1
        assert legacy[0].passed is False
        assert legacy[0].required is False
        assert "DB takes priority" in legacy[0].detail

    def test_missing_config_names_both_places_it_looked(self, tmp_path: Path) -> None:
        with patch("sova.config.db_loader._try_load_from_db", return_value=None):
            checks = _check_sova_config(tmp_path)

        assert len(checks) == 1
        assert checks[0].passed is False
        assert "not found (checked DB and" in checks[0].detail
        assert str(tmp_path / "sova.toml") in checks[0].detail

    def test_validation_rows_are_appended_once_config_is_found(self, tmp_path: Path) -> None:
        sentinel = DiagnosticCheck("task_source.type", True, "github", False)
        with patch("sova.config.db_loader._try_load_from_db", return_value=MagicMock()):
            with patch("sova.utils.diagnostics._validate_sova_config", return_value=[sentinel]) as mock_validate:
                checks = _check_sova_config(tmp_path)

        mock_validate.assert_called_once_with(tmp_path)
        assert sentinel in checks


class TestValidateSovaConfig:
    """`_validate_sova_config` dispatches on task_source.type and never raises."""

    def test_github_task_source_adds_the_github_rows(self, tmp_path: Path) -> None:
        cfg = MagicMock()
        cfg.ldap = LdapConfig()
        cfg.task_source.type = "github"
        cfg.github_repo = "owner/repo"
        cfg.github_user = "someone"

        with patch("sova.config.loader.load_config", return_value=cfg):
            checks = _validate_sova_config(tmp_path)

        names = [c.name for c in checks]
        assert names == ["task_source.type", "github_repo configured", "github_user configured"]
        assert all(c.passed for c in checks)

    def test_jira_task_source_adds_the_jira_rows(self, tmp_path: Path) -> None:
        cfg = MagicMock()
        cfg.ldap = LdapConfig()
        cfg.task_source.type = "jira"
        cfg.task_source.jira_base_url = "https://example.atlassian.net"
        cfg.task_source.jira_email = "someone@example.com"
        cfg.task_source.jira_api_token = "token"
        cfg.task_source.jira_project_key = "PROJ"

        with patch("sova.config.loader.load_config", return_value=cfg):
            checks = _validate_sova_config(tmp_path)

        names = [c.name for c in checks]
        assert names == [
            "task_source.type",
            "jira_base_url",
            "jira_email",
            "jira_api_token",
            "jira_project_key",
        ]
        assert all(c.passed for c in checks)

    def test_an_unknown_task_source_adds_no_provider_rows(self, tmp_path: Path) -> None:
        cfg = MagicMock()
        cfg.ldap = LdapConfig()
        cfg.task_source.type = "manual"

        with patch("sova.config.loader.load_config", return_value=cfg):
            checks = _validate_sova_config(tmp_path)

        assert [c.name for c in checks] == ["task_source.type"]

    def test_a_load_failure_becomes_one_failed_row(self, tmp_path: Path) -> None:
        with patch("sova.config.loader.load_config", side_effect=ValueError("bad toml")):
            checks = _validate_sova_config(tmp_path)

        assert len(checks) == 1
        assert checks[0].name == "config valid"
        assert checks[0].passed is False
        assert checks[0].required is False
        assert "bad toml" in checks[0].detail


class TestJiraConfigCheck:
    """`_check_jira_config` reports presence, and never echoes the API token."""

    def test_unset_jira_fields_fail_and_render_as_empty(self) -> None:
        cfg = MagicMock()
        cfg.task_source.jira_base_url = ""
        cfg.task_source.jira_email = ""
        cfg.task_source.jira_api_token = ""
        cfg.task_source.jira_project_key = ""

        checks = _check_jira_config(cfg)

        assert len(checks) == 4
        assert not any(c.passed for c in checks)
        assert all(c.detail == "(empty)" for c in checks)

    def test_a_set_token_is_reported_without_its_value(self) -> None:
        cfg = MagicMock()
        cfg.task_source.jira_base_url = "https://example.atlassian.net"
        cfg.task_source.jira_email = "someone@example.com"
        cfg.task_source.jira_api_token = "super-secret-token"
        cfg.task_source.jira_project_key = "PROJ"

        checks = _check_jira_config(cfg)
        token_row = next(c for c in checks if c.name == "jira_api_token")

        assert token_row.passed is True
        assert token_row.detail == "(set)"
        assert "super-secret-token" not in token_row.detail


# ---------------------------------------------------------------------------
# LLM provider
# ---------------------------------------------------------------------------


class TestLLMProviderCheck:
    """`_check_llm_provider` probes the configured provider and never raises."""

    async def test_a_reachable_provider_passes_and_names_the_provider_type(self, tmp_path: Path) -> None:
        cfg = MagicMock()
        cfg.llm.provider = "anthropic-api"
        provider = MagicMock()
        provider.check_available = AsyncMock(return_value=(True, "authenticated"))

        with (
            patch("sova.config.loader.load_config", return_value=cfg),
            patch("sova.llm.provider.create_provider", return_value=provider),
        ):
            checks = await _check_llm_provider(tmp_path)

        assert len(checks) == 1
        assert checks[0].name == "llm provider"
        assert checks[0].passed is True
        assert checks[0].required is True
        assert checks[0].detail == "anthropic-api: authenticated"

    async def test_an_unreachable_provider_fails_but_stays_required(self, tmp_path: Path) -> None:
        cfg = MagicMock()
        cfg.llm.provider = "claude-code"
        provider = MagicMock()
        provider.check_available = AsyncMock(return_value=(False, "not authenticated, run: claude login"))

        with (
            patch("sova.config.loader.load_config", return_value=cfg),
            patch("sova.llm.provider.create_provider", return_value=provider),
        ):
            checks = await _check_llm_provider(tmp_path)

        assert checks[0].passed is False
        assert checks[0].required is True
        assert "claude login" in checks[0].detail

    async def test_an_unknown_provider_type_reports_the_value_error_as_required(self, tmp_path: Path) -> None:
        """create_provider raises ValueError for an unknown llm.provider value."""
        cfg = MagicMock()
        cfg.llm.provider = "nonsuch"

        with (
            patch("sova.config.loader.load_config", return_value=cfg),
            patch("sova.llm.provider.create_provider", side_effect=ValueError("unknown provider: nonsuch")),
        ):
            checks = await _check_llm_provider(tmp_path)

        assert len(checks) == 1
        assert checks[0].passed is False
        # A misconfigured provider is required: SOVA cannot run without one.
        assert checks[0].required is True
        assert checks[0].detail == "unknown provider: nonsuch"

    async def test_a_probe_that_raises_becomes_one_optional_failed_row(self, tmp_path: Path) -> None:
        """An arbitrary provider error must not abort the whole report."""
        cfg = MagicMock()
        cfg.llm.provider = "litellm"
        provider = MagicMock()
        provider.check_available = AsyncMock(side_effect=RuntimeError("socket hung up"))

        with (
            patch("sova.config.loader.load_config", return_value=cfg),
            patch("sova.llm.provider.create_provider", return_value=provider),
        ):
            checks = await _check_llm_provider(tmp_path)

        assert len(checks) == 1
        assert checks[0].passed is False
        # Optional on the error path, so a broken probe never fails `sova doctor`.
        assert checks[0].required is False
        assert "socket hung up" in checks[0].detail

    async def test_an_unloadable_config_becomes_one_optional_failed_row(self, tmp_path: Path) -> None:
        with patch("sova.config.loader.load_config", side_effect=OSError("config unreadable")):
            checks = await _check_llm_provider(tmp_path)

        assert len(checks) == 1
        assert checks[0].name == "llm provider"
        assert checks[0].passed is False
        assert checks[0].required is False
        assert "config unreadable" in checks[0].detail


# ---------------------------------------------------------------------------
# Remaining per-check branches
# ---------------------------------------------------------------------------


class TestRemainingCheckBranches:
    """Branches the happy-path tests above don't reach."""

    def test_extract_auth_detail_authenticated_with_no_recognizable_line(self) -> None:
        """`gh auth status` succeeded, so the row passes even with nothing to quote."""
        result = ShellResult(returncode=0, stdout="unexpected output\n", stderr="")
        assert _extract_auth_detail(result, auth_ok=True) == ""

    async def test_git_hooks_set_to_the_wrong_path_reports_the_configured_value(self, tmp_path: Path) -> None:
        (tmp_path / ".githooks").mkdir()

        with patch("sova.utils.diagnostics.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = MagicMock(success=True, stdout=".git/hooks\n")
            check = await _check_git_hooks(tmp_path)

        assert check.passed is False
        assert check.required is True
        assert "set to '.git/hooks'" in check.detail
        assert "expected '.githooks'" in check.detail

    async def test_git_hooks_unset_with_githooks_present_is_a_required_failure(self, tmp_path: Path) -> None:
        """Invariants are silently bypassed when core.hooksPath is unset."""
        (tmp_path / ".githooks").mkdir()

        with patch("sova.utils.diagnostics.run", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = MagicMock(success=False, stdout="")
            check = await _check_git_hooks(tmp_path)

        assert check.passed is False
        assert check.required is True
        assert check.detail == "not set, run: git config core.hooksPath .githooks"

    async def test_an_unloadable_config_becomes_one_failed_ollama_row(self, tmp_path: Path) -> None:
        with patch("sova.config.loader.load_config", side_effect=OSError("config unreadable")):
            checks = await _check_ollama(tmp_path)

        assert len(checks) == 1
        assert checks[0].name == "ollama"
        assert checks[0].passed is False
        assert checks[0].required is False
        assert "config unreadable" in checks[0].detail


# ---------------------------------------------------------------------------
# openai-only models
# ---------------------------------------------------------------------------


class TestOpenAIOnlyModels:
    """With llm.provider = "openai", every model field that still names a Claude model is listed."""

    def _cfg(self, **overrides: object):  # noqa: ANN202
        from sova.config.models import ProjectConfig

        return ProjectConfig(**overrides)

    def test_lists_the_fields_a_runbook_export_block_can_miss(self) -> None:
        from sova.utils.diagnostics import claude_model_references

        cfg = self._cfg(
            llm={"provider": "openai", "model": "openai/gpt-6", "routing": {"review": "claude-opus-5-5"}},
            roles={"planner_model": "sonnet", "developer_model": "anthropic/claude-sonnet-5-5"},
            confidence={"model": "sonnet"},
            review={"panel": {"dimension_models": {"security": "opus"}}},
        )
        keys = {key for key, _ in claude_model_references(cfg)}
        assert {
            "llm.routing.review",
            "roles.planner_model",
            "roles.developer_model",
            "confidence.model",
            "review.panel.dimension_models.security",
            "roles.triage_model",
        } <= keys
        assert "llm.model" not in keys

    async def test_row_only_for_the_openai_provider(self, tmp_path: Path) -> None:
        from sova.utils import diagnostics as mod

        with patch("sova.config.loader.load_config", return_value=self._cfg()):
            assert await mod._check_openai_models(tmp_path) == []
        with patch(
            "sova.config.loader.load_config",
            return_value=self._cfg(llm={"provider": "openai", "model": "openai/gpt-6"}),
        ):
            [row] = await mod._check_openai_models(tmp_path)
        assert not row.passed
        assert not row.required
        assert "confidence.model=claude-sonnet-5-6" in row.detail

    async def test_non_codex_runtime_is_informational_for_a_mixed_setup(self, tmp_path: Path) -> None:
        """OpenAI text calls with the default claude-code runtime: the runtime's own Claude IDs do not fail the row."""
        from sova.utils import diagnostics as mod

        mixed = {
            "llm": {"provider": "openai", "model": "openai/gpt-6", "fallback_model": "openai/gpt-6"},
            "agent": {"model": "claude-sonnet-5-5", "fallback_models": ["claude-opus-5-5"], "runtime": "claude-code"},
            "roles": {
                "triage_model": "openai/gpt-6",
                "researcher_model": "openai/gpt-6",
                "reviewer_model": "openai/gpt-6",
                "planner_model": "openai/gpt-6",
                "developer_model": "openai/gpt-6",
                "developer_runtime_model": "claude-sonnet-5-5",
            },
            "oversight": {"analysis_model": "openai/gpt-6"},
            "confidence": {"model": "openai/gpt-6"},
        }
        with patch("sova.config.loader.load_config", return_value=self._cfg(**mixed)):
            [row] = await mod._check_openai_models(tmp_path)
        assert row.passed
        assert "agent.runtime=claude-code" in row.detail

        mixed["confidence"] = {"model": "sonnet"}  # a field the OpenAI provider itself must serve
        with patch("sova.config.loader.load_config", return_value=self._cfg(**mixed)):
            [row] = await mod._check_openai_models(tmp_path)
        assert not row.passed
        assert "confidence.model=sonnet" in row.detail
        assert "agent.model" not in row.detail

    async def test_codex_runtime_checks_the_runtime_fields_too(self, tmp_path: Path) -> None:
        from sova.utils import diagnostics as mod

        cfg = self._cfg(
            llm={"provider": "openai", "model": "openai/gpt-6"},
            agent={"model": "claude-sonnet-5-5", "runtime": "codex"},
        )
        with patch("sova.config.loader.load_config", return_value=cfg):
            [row] = await mod._check_openai_models(tmp_path)
        assert not row.passed
        assert "agent.model=claude-sonnet-5-5" in row.detail

    def test_aliases_conflict_models_and_vertex_ids_are_listed(self) -> None:
        from sova.utils.diagnostics import claude_model_references

        cfg = self._cfg(
            llm={"model_aliases": {"fast": "claude-haiku-5-5", "smart": "openai/gpt-6"}},
            conflict_resolution={"models": ["openai/gpt-6", "vertex_ai/gemini-2.5-pro"]},
            roles={"planner_model": "vertex_ai/gemini-2.5-flash"},
        )
        keys = {key for key, _ in claude_model_references(cfg)}
        assert {"llm.model_aliases.fast", "conflict_resolution.models[1]", "roles.planner_model"} <= keys
        assert "llm.model_aliases.smart" not in keys
        assert "conflict_resolution.models[0]" not in keys

    def test_names_claude_model_is_public_and_handles_prefixes(self) -> None:
        from sova.utils.diagnostics import names_claude_model

        assert all(
            names_claude_model(v) for v in ("sonnet", "anthropic/claude-sonnet-5-5", "us.anthropic.claude-opus-5-5")
        )
        assert not names_claude_model("openai/gpt-6.1-sol")


class TestCheckLdapConfig:
    """`_check_ldap_config` names the empty LDAP keys an enabled config still needs."""

    @staticmethod
    def _cfg(**ldap: object) -> MagicMock:
        cfg = MagicMock()
        cfg.ldap = LdapConfig(**ldap)
        return cfg

    def test_disabled_reports_nothing(self) -> None:
        assert _check_ldap_config(self._cfg()) == []

    @pytest.mark.parametrize(
        ("server", "base_dn", "expected"),
        [
            ("", "", "ldap.server and ldap.base_dn"),
            ("ldaps://ldap.example.com", "", "ldap.base_dn"),
            ("", "dc=example,dc=com", "ldap.server"),
        ],
    )
    def test_enabled_without_directory_warns(self, server: str, base_dn: str, expected: str) -> None:
        checks = _check_ldap_config(self._cfg(enabled=True, server=server, base_dn=base_dn))
        assert [(c.name, c.passed, c.required) for c in checks] == [("ldap", False, False)]
        assert f"{expected} not set" in checks[0].detail

    def test_configured_directory_passes(self) -> None:
        with patch("importlib.util.find_spec", return_value=object()):
            checks = _check_ldap_config(
                self._cfg(enabled=True, server="ldaps://ldap.example.com", base_dn="dc=example,dc=com")
            )
        assert [(c.name, c.passed) for c in checks] == [("ldap", True)]

    def test_configured_directory_without_ldap3_fails(self) -> None:
        """A green row while the package is missing would hide that every lookup is skipped."""
        with patch("importlib.util.find_spec", return_value=None):
            checks = _check_ldap_config(
                self._cfg(enabled=True, server="ldaps://ldap.example.com", base_dn="dc=example,dc=com")
            )
        assert [(c.name, c.passed, c.required) for c in checks] == [("ldap", False, False)]
        assert "ldap3 is not installed" in checks[0].detail

    def test_team_mapping_without_group_base_dn_warns(self) -> None:
        with patch("importlib.util.find_spec", return_value=object()):
            checks = _check_ldap_config(
                self._cfg(
                    enabled=True,
                    server="ldaps://ldap.example.com",
                    base_dn="dc=example,dc=com",
                    team_mapping={"auth": "team-auth"},
                )
            )
        assert [(c.name, c.passed, c.required) for c in checks] == [
            ("ldap", True, False),
            ("ldap.group_base_dn", False, False),
        ]
        assert "return no members" in checks[1].detail
