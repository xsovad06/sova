"""The machine-level OpenAI key that projects opt in to (#1733): resolution, saving, usage, CLI, API and doctor.

The OS keyring is an in-memory dict, each project has its own SQLite file, and ``codex`` is a stub that records how it
was called.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
import threading
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import AsyncClient
from typer.testing import CliRunner

from sova.cli.app import app
from sova.config import registry
from sova.config.db_loader import read_stored_settings
from sova.config.loader import load_config
from sova.config.models import CodexConfig, LLMConfig
from sova.dashboard.services.settings_service import reload_after_shared_key_save
from sova.ipc import codex_runtime
from sova.ipc.codex_runtime import CodexLoginResult, login_codex_with_api_key
from sova.llm import client as llm_client
from sova.llm import keyring_store
from sova.llm.keyring_store import SENTINEL, SHARED_MARKER, scoped_secret_name, shared_secret_name
from sova.llm.models import CostSource
from sova.llm.provider import create_provider
from sova.runs.pool import set_server_project_dir
from sova.settings import shared_key, store
from sova.settings.shared_key import save_shared_key
from sova.settings.store import shared_key_usage, update_config
from sova.utils.diagnostics import _check_keyring_secrets, _check_shared_key
from sova.utils.shell import ShellResult
from tests.conftest import DASHBOARD_DIR
from tests.dashboard_helpers import NO_CSRF

pytestmark = pytest.mark.usefixtures("_dispose_project_engines", "migrated_db_from_template", "own_databases")

KEY = "llm.api_key"
SHARED = shared_secret_name(KEY, "openai")
OLD, NEW = "sk-proj-old-fake-0000", "sk-proj-new-fake-9876"
runner = CliRunner()


@pytest.fixture(autouse=True)
def _reset_provider() -> Iterator[None]:
    """Drop the global provider a test built: a later test on this worker would run on it."""
    yield
    llm_client.reset_provider()


@pytest.fixture(autouse=True)
def _litellm_stub() -> Iterator[None]:
    """Stand in for the optional litellm extra, which CI does not install; no test here calls a model."""
    with patch.dict(sys.modules, {"litellm": MagicMock(__version__="1.0.0")}):
        sys.modules.pop("sova.llm.litellm_provider", None)
        yield


@pytest.fixture
def own_databases(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SOVA_DATABASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


@pytest.fixture
def vault(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """The OS keyring, as a dict of entry name to secret."""
    entries: dict[str, str] = {}
    monkeypatch.setattr(keyring_store, "is_keyring_available", lambda: True)
    monkeypatch.setattr(keyring_store, "get_secret", entries.get)
    monkeypatch.setattr(keyring_store, "set_secret", lambda name, value: entries.update({name: value}) is None)
    monkeypatch.setattr(keyring_store, "delete_secret", lambda name: entries.pop(name, None) is None or True)
    return entries


class _CodexStub:
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.fail_with("", code=0)

    def fail_with(self, stderr: str, *, code: int = 1) -> None:
        (self.directory / "stderr").write_text(stderr, encoding="utf-8")
        script = self.directory / "codex"
        script.write_text(
            f'#!/bin/sh\ncd "{self.directory}"\necho "$@" >argv\nenv >env\ncat >stdin\ncat stderr >&2\nexit {code}\n',
            encoding="utf-8",
        )
        script.chmod(0o755)

    def recorded(self, name: str) -> str | None:
        path = self.directory / name
        return path.read_text(encoding="utf-8") if path.exists() else None


@pytest.fixture
def codex(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> _CodexStub:
    directory = tmp_path_factory.mktemp("codex-stub")
    monkeypatch.setenv("PATH", f"{directory}:/usr/bin:/bin")
    return _CodexStub(directory)


def _project(tmp_path: Path, name: str, *, provider: str = "openai") -> Path:
    project = tmp_path / name
    project.mkdir()
    (project / "sova.toml").write_text(
        f'[llm]\nprovider = "{provider}"\nmodel = "openai/gpt-6.2-sol"\n', encoding="utf-8"
    )
    registry.register_project(project)
    return project


def _resolved_key(project: Path) -> str | None:
    return create_provider(load_config(project).llm, project).api_key


class TestResolution:
    @pytest.mark.parametrize(
        ("stored", "entries", "expected"),
        [
            pytest.param(SHARED_MARKER, {SHARED: "shared"}, "shared", id="marker-reads-shared"),
            pytest.param(SENTINEL, {SHARED: "shared"}, None, id="sentinel-never-reads-shared"),
            pytest.param("", {SHARED: "shared"}, None, id="unset-never-reads-shared"),
            pytest.param("sk-db", {SHARED: "shared"}, "sk-db", id="plaintext-never-reads-shared"),
            pytest.param(SHARED_MARKER, {SHARED: "shared", "own": "own"}, "own", id="own-entry-wins"),
            pytest.param(SHARED_MARKER, {SHARED: "shared", KEY: "legacy"}, "shared", id="shared-before-legacy"),
            pytest.param(SHARED_MARKER, {KEY: "legacy"}, "legacy", id="missing-shared-falls-back"),
            pytest.param(SHARED_MARKER, {}, None, id="marker-is-never-a-key"),
        ],
    )
    def test_openai_key(
        self, tmp_path: Path, vault: dict[str, str], stored: str, entries: dict[str, str], expected: str | None
    ) -> None:
        own = scoped_secret_name(KEY, tmp_path, "openai")
        vault.update({own if name == "own" else name: value for name, value in entries.items()})
        cfg = LLMConfig(provider="openai", model="gpt-6.2-sol", api_key=stored)
        assert create_provider(cfg, tmp_path).api_key == expected

    def test_another_provider_never_gets_a_shared_entry(self) -> None:
        assert keyring_store.shared_name_for(KEY, SHARED_MARKER, "anthropic") is None

    def test_connections_probe_reads_the_shared_key_before_openai_is_active(
        self, tmp_path: Path, vault: dict[str, str]
    ) -> None:
        from types import SimpleNamespace

        from sova.dashboard.services.setup_service import _build_llm_candidate_provider

        vault[SHARED] = NEW
        cfg = SimpleNamespace(llm=LLMConfig(provider="claude-code", api_key=SHARED_MARKER))
        assert _build_llm_candidate_provider("openai", cfg, tmp_path, model="gpt-6.2-sol").api_key == NEW

    @pytest.mark.parametrize(("base", "expected"), [("", NEW), ("https://saved/v1", NEW), ("https://other/v1", None)])
    def test_connections_probe_gives_the_shared_key_to_no_unsaved_base(
        self, tmp_path: Path, vault: dict[str, str], base: str, expected: str | None
    ) -> None:
        from types import SimpleNamespace

        from sova.dashboard.services.setup_service import _build_llm_candidate_provider

        vault[SHARED] = NEW
        llm = LLMConfig(provider="openai", model="gpt-6.2-sol", api_key=SHARED_MARKER, api_base="https://saved/v1")
        built = _build_llm_candidate_provider(
            "openai", SimpleNamespace(llm=llm), tmp_path, model="gpt-6.2-sol", api_base=base
        )
        assert built.api_key == expected


class TestSave:
    async def test_saves_one_entry_switches_the_project_and_logs_codex_in(
        self, tmp_path: Path, vault: dict[str, str], codex: _CodexStub
    ) -> None:
        project, other = _project(tmp_path, "one"), _project(tmp_path, "two")
        await update_config(project, key=KEY, value=OLD, provider="openai")
        await update_config(other, key=KEY, value=OLD, provider="openai")

        result = await save_shared_key(project, f"  {NEW}\n", provider="openai")

        assert result["codex"] == {"status": "updated", "detail": ""}
        assert vault == {SHARED: NEW, scoped_secret_name(KEY, other, "openai"): OLD}
        assert (_resolved_key(project), _resolved_key(other)) == (NEW, OLD)
        assert codex.recorded("stdin") == NEW
        assert codex.recorded("argv") == "login --with-api-key\n"
        assert NEW not in (codex.recorded("env") or "")
        assert NEW not in str(result)

    async def test_blank_key_only_opts_in(self, tmp_path: Path, vault: dict[str, str], codex: _CodexStub) -> None:
        project = _project(tmp_path, "one")
        refused = await save_shared_key(project, " \n", provider="openai")
        assert "enter the key" in refused["error"]
        assert load_config(project).llm.api_key == ""

        vault[SHARED] = NEW
        result = await save_shared_key(project, " \n", provider="openai")
        assert (result["saved"], result["opted_in"], result["codex"]) == (False, True, None)
        assert vault == {SHARED: NEW}
        assert _resolved_key(project) == NEW
        assert codex.recorded("argv") is None

    @pytest.mark.parametrize(
        ("value", "provider", "message"),
        [(NEW, "anthropic", "not supported"), (SHARED_MARKER, "openai", "reserved"), (SENTINEL, "openai", "reserved")],
    )
    async def test_refused_saves_write_nothing(
        self, tmp_path: Path, vault: dict[str, str], codex: _CodexStub, value: str, provider: str, message: str
    ) -> None:
        project = _project(tmp_path, "one")
        assert message in (await save_shared_key(project, value, provider=provider))["error"]
        assert vault == {}
        assert load_config(project).llm.api_key == ""
        assert codex.recorded("argv") is None

    async def test_no_keyring_is_an_error_not_a_plaintext_fallback(self, tmp_path: Path, codex: _CodexStub) -> None:
        project = _project(tmp_path, "one")
        assert "keyring is not available" in (await save_shared_key(project, NEW, provider="openai"))["error"]
        assert load_config(project).llm.api_key == ""

    async def test_a_database_failure_keeps_the_projects_own_key(
        self, tmp_path: Path, vault: dict[str, str], codex: _CodexStub, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project = _project(tmp_path, "one")
        await update_config(project, key=KEY, value=OLD, provider="openai")

        async def _fail(*_args: object) -> bool:
            return False

        monkeypatch.setattr("sova.settings.store._save_setting_to_db", _fail)
        result = await save_shared_key(project, NEW, provider="openai")
        assert result["saved"] is True
        assert "DB unavailable" in result["error"]
        assert _resolved_key(project) == OLD

    @pytest.mark.parametrize("read_back", [None, "sk-something-else"])
    async def test_a_write_that_cannot_be_read_back_reports_the_changed_entry(
        self,
        tmp_path: Path,
        vault: dict[str, str],
        codex: _CodexStub,
        monkeypatch: pytest.MonkeyPatch,
        read_back: str | None,
    ) -> None:
        project = _project(tmp_path, "one")
        monkeypatch.setattr(keyring_store, "get_secret", lambda _name: read_back)
        result = await save_shared_key(project, NEW, provider="openai")
        assert (result["saved"], result["unavailable"]) == (True, True)
        assert "could not be read back" in result["error"]
        assert vault == {SHARED: NEW}
        assert load_config(project).llm.api_key == ""
        assert codex.recorded("argv") is None

    async def test_a_refused_write_changes_nothing(
        self, tmp_path: Path, vault: dict[str, str], codex: _CodexStub, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project = _project(tmp_path, "one")
        monkeypatch.setattr(keyring_store, "set_secret", lambda *_args: False)
        result = await save_shared_key(project, NEW, provider="openai")
        assert "could not be written" in result["error"]
        assert "saved" not in result
        assert codex.recorded("argv") is None

    async def test_without_a_project_a_blank_key_is_refused(self, vault: dict[str, str]) -> None:
        assert "was not changed" in (await save_shared_key(None, "", provider="openai"))["error"]

    async def test_a_blank_opt_in_reports_a_database_failure(
        self, tmp_path: Path, vault: dict[str, str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        vault[SHARED] = NEW
        monkeypatch.setattr("sova.settings.store._save_setting_to_db", AsyncMock(return_value=False))
        result = await save_shared_key(_project(tmp_path, "one"), "", provider="openai")
        assert "DB unavailable" in result["error"]
        assert "saved" not in result

    async def test_an_unreadable_database_is_not_switched(
        self, tmp_path: Path, vault: dict[str, str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        vault[SHARED] = NEW
        project = _project(tmp_path, "one")
        monkeypatch.setattr("sova.config.db_loader.config_db_unreadable_reason", lambda _project_dir: "wrong driver")
        assert (await save_shared_key(project, "", provider="openai"))["unreadable_database"] is True

    async def test_an_own_entry_that_cannot_be_removed_is_a_warning(
        self, tmp_path: Path, vault: dict[str, str], codex: _CodexStub, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(keyring_store, "delete_secret", lambda _name: False)
        result = await save_shared_key(_project(tmp_path, "one"), NEW, provider="openai")
        assert result["opted_in"] is True
        assert "old key may still be used" in result["warning"]

    async def test_a_key_saved_for_the_project_later_wins_again(
        self, tmp_path: Path, vault: dict[str, str], codex: _CodexStub
    ) -> None:
        project = _project(tmp_path, "one")
        await save_shared_key(project, NEW, provider="openai")
        await update_config(project, key=KEY, value=OLD, provider="openai")
        assert _resolved_key(project) == OLD
        assert vault[SHARED] == NEW

    async def test_a_key_saved_for_another_provider_keeps_the_opt_in(
        self, tmp_path: Path, vault: dict[str, str], codex: _CodexStub
    ) -> None:
        project = _project(tmp_path, "one")
        await save_shared_key(project, NEW, provider="openai")
        await update_config(project, key=KEY, value="sk-ant-own", provider="anthropic")
        assert _resolved_key(project) == NEW
        assert vault[scoped_secret_name(KEY, project, "anthropic")] == "sk-ant-own"

    async def test_an_environment_key_does_not_hide_the_opt_in(
        self, tmp_path: Path, vault: dict[str, str], codex: _CodexStub, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project = _project(tmp_path, "one")
        await save_shared_key(project, NEW, provider="openai")
        monkeypatch.setenv("SOVA_LLM_API_KEY", "sk-from-env")
        assert load_config(project).llm.api_key == "sk-from-env"
        await update_config(project, key=KEY, value="sk-ant-own", provider="anthropic")
        monkeypatch.delenv("SOVA_LLM_API_KEY")
        assert load_config(project).llm.api_key == SHARED_MARKER

    async def test_another_providers_key_is_not_saved_when_the_opt_in_cannot_be_read(
        self, tmp_path: Path, vault: dict[str, str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project = _project(tmp_path, "one")
        monkeypatch.setattr("sova.config.db_loader.read_stored_settings", lambda _project_dir: None)
        result = await update_config(project, key=KEY, value="sk-ant-own", provider="anthropic")
        assert "could not be read" in result["error"]
        assert vault == {}

    @pytest.mark.parametrize("marker", [SENTINEL, SHARED_MARKER])
    async def test_a_marker_is_refused_as_an_ordinary_key(
        self, tmp_path: Path, vault: dict[str, str], marker: str
    ) -> None:
        assert "reserved" in (await update_config(_project(tmp_path, "one"), key=KEY, value=marker))["error"]
        assert vault == {}


@pytest.fixture
def no_codex_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CODEX_API_KEY", raising=False)
    monkeypatch.delenv("CODEX_HOME", raising=False)
    monkeypatch.setattr(codex_runtime, "load_litellm_price_table", lambda: None)


class TestCodexLogin:
    async def test_a_failure_is_reported_without_any_part_of_the_key(
        self, codex: _CodexStub, capsys: pytest.CaptureFixture[str]
    ) -> None:
        codex.fail_with(f"error: {NEW} refused, masked as sk-proj-****9876 (keychain locked)")
        result = await login_codex_with_api_key(NEW)
        assert result.status == "failed"
        assert "keychain locked" in result.detail
        logged = "".join(capsys.readouterr())
        assert "codex.login_failed" in logged
        for text in (result.detail, logged):
            assert NEW not in text
            assert "9876" not in text

    async def test_a_missing_cli_is_skipped(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("PATH", str(tmp_path))
        assert (await login_codex_with_api_key(NEW)).status == "skipped"

    @pytest.mark.usefixtures("no_codex_env")
    async def test_a_cli_that_cannot_start_is_a_failure(
        self, codex: _CodexStub, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(codex_runtime, "run", AsyncMock(side_effect=OSError("exec format error")))
        assert await login_codex_with_api_key(NEW) == CodexLoginResult("failed", "the Codex CLI could not be started")
        assert _cost_source() is CostSource.SUBSCRIPTION


def _cost_source() -> CostSource:
    """How a project that declared a ChatGPT subscription has its Codex spend recorded."""
    return codex_runtime.build_codex_parser(CodexConfig(billing_mode="subscription")).cost_source


@pytest.mark.usefixtures("no_codex_env")
class TestCodexBillingAfterAnApiKeyLogin:
    """The API-key login replaces a subscription one machine-wide, so a declared subscription no longer means $0."""

    async def test_a_login_makes_a_declared_subscription_metered(
        self, codex: _CodexStub, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert _cost_source() is CostSource.SUBSCRIPTION
        assert (await login_codex_with_api_key(NEW)).status == "updated"
        assert _cost_source() is CostSource.ESTIMATED
        assert "metered API key" in codex_runtime.exhausted_budget_hint()
        # Another CODEX_HOME has its own login.
        monkeypatch.setenv("CODEX_HOME", "/elsewhere")
        assert _cost_source() is CostSource.SUBSCRIPTION

    async def test_a_failed_login_changes_nothing_but_keeps_an_earlier_record(self, codex: _CodexStub) -> None:
        codex.fail_with("keychain locked")
        await login_codex_with_api_key(NEW)
        assert _cost_source() is CostSource.SUBSCRIPTION
        codex.fail_with("", code=0)
        await login_codex_with_api_key(NEW)
        codex.fail_with("keychain locked")
        await login_codex_with_api_key(NEW)
        assert _cost_source() is CostSource.ESTIMATED

    async def test_a_timed_out_login_counts_as_metered(
        self, codex: _CodexStub, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        timed_out = ShellResult(returncode=-1, stdout="", stderr="Command timed out", timed_out=True)
        monkeypatch.setattr(codex_runtime, "run", AsyncMock(return_value=timed_out))
        assert (await login_codex_with_api_key(NEW)).status == "failed"
        assert _cost_source() is CostSource.ESTIMATED

    async def test_a_login_that_cannot_be_recorded_is_not_attempted(self, codex: _CodexStub) -> None:
        config_dir = Path.home() / ".config"
        config_dir.parent.mkdir(parents=True, exist_ok=True)
        config_dir.write_text("a file where the directory goes", encoding="utf-8")
        result = await login_codex_with_api_key(NEW)
        assert result.status == "failed"
        assert "could not be recorded" in result.detail
        assert codex.recorded("argv") is None

    @pytest.mark.parametrize(
        ("status", "expected"),
        [
            ("Logged in using ChatGPT", CostSource.SUBSCRIPTION),
            ("Logged in using an API key", CostSource.ESTIMATED),
            ("API key configured\nTo use ChatGPT, run codex login", CostSource.ESTIMATED),
            (None, CostSource.ESTIMATED),
        ],
    )
    async def test_the_next_spawn_forgets_the_record_only_after_a_chatgpt_login(
        self, codex: _CodexStub, monkeypatch: pytest.MonkeyPatch, status: str | None, expected: CostSource
    ) -> None:
        await login_codex_with_api_key(NEW)
        monkeypatch.setattr(codex_runtime, "_probe_codex_auth", AsyncMock(return_value=status))
        await codex_runtime.warm_codex_pricing(CodexConfig(billing_mode="subscription"))
        assert _cost_source() is expected

    async def test_a_record_that_cannot_be_removed_stays_metered(
        self, codex: _CodexStub, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        await login_codex_with_api_key(NEW)
        monkeypatch.setattr(codex_runtime, "_probe_codex_auth", AsyncMock(return_value="Logged in using ChatGPT"))
        monkeypatch.setattr(Path, "unlink", MagicMock(side_effect=PermissionError("read-only")))
        await codex_runtime.warm_codex_pricing(CodexConfig(billing_mode="subscription"))
        assert _cost_source() is CostSource.ESTIMATED


async def _opt_in(project: Path) -> None:
    assert (await save_shared_key(project, "", provider="openai"))["opted_in"]


class TestUsage:
    async def test_lists_users_and_unreadable_projects_apart(self, tmp_path: Path, vault: dict[str, str]) -> None:
        vault[SHARED] = NEW
        user, _not_user = _project(tmp_path, "user"), _project(tmp_path, "not-user")
        gone, corrupt = _project(tmp_path, "gone"), _project(tmp_path, "corrupt")
        await _opt_in(user)
        (gone / "sova.toml").unlink()
        gone.rmdir()
        (corrupt / ".claude").mkdir()
        (corrupt / ".claude" / "sova.db").write_bytes(b"not a database" * 100)

        usage = shared_key_usage(None)
        assert (usage.entry_exists, usage.registry_readable) == (True, True)
        assert usage.projects == ("user",)
        assert usage.unreadable == ("corrupt", "gone")

    async def test_includes_the_current_project_when_unregistered(self, tmp_path: Path, vault: dict[str, str]) -> None:
        vault[SHARED] = NEW
        project = _project(tmp_path, "solo")
        await _opt_in(project)
        registry.unregister_project("solo")
        assert shared_key_usage(None).projects == ()
        assert shared_key_usage(project).projects == ("solo",)

    async def test_doctor_reports_users_and_a_missing_entry(self, tmp_path: Path, vault: dict[str, str]) -> None:
        project = _project(tmp_path, "user")
        assert _check_shared_key(project) == []
        vault[SHARED] = NEW
        await _opt_in(project)
        (healthy,) = _check_shared_key(project)
        assert healthy.passed
        assert "used by: user" in healthy.detail

        vault.clear()
        (missing,) = _check_shared_key(project)
        assert not missing.passed
        assert "no keychain entry; used by: user" in missing.detail
        assert _check_keyring_secrets(project) == []

    @pytest.mark.parametrize("entry_exists", [False, True])
    def test_doctor_does_not_pass_a_missing_entry_an_unreadable_project_may_need(
        self, tmp_path: Path, vault: dict[str, str], entry_exists: bool
    ) -> None:
        if entry_exists:
            vault[SHARED] = NEW
        gone = _project(tmp_path, "gone")
        (gone / "sova.toml").unlink()
        gone.rmdir()
        (check,) = _check_shared_key(_project(tmp_path, "here"))
        assert check.passed is entry_exists
        assert "used by no project" not in check.detail
        assert "list is incomplete: gone" in check.detail

    def test_doctor_reports_an_unreadable_registry(
        self, tmp_path: Path, vault: dict[str, str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(registry, "registry_readable", lambda: False)
        (check,) = _check_shared_key(tmp_path)
        assert not check.passed
        assert "registry is unreadable" in check.detail


class TestCli:
    def _set(self, *args: str, key: str = NEW) -> object:
        return runner.invoke(app, ["config", "set", KEY, *args], input=f"{key}\n")

    def test_reads_the_key_from_stdin_for_a_project(
        self, tmp_path: Path, vault: dict[str, str], codex: _CodexStub
    ) -> None:
        project = _project(tmp_path, "one")
        codex.fail_with("keychain locked")
        result = self._set("-", "--shared", "--project", str(project))
        assert result.exit_code == 0, result.output
        assert vault == {SHARED: NEW}
        assert load_config(project).llm.api_key == SHARED_MARKER
        assert "keychain locked" in result.output
        assert "codex login --with-api-key" in result.output
        assert NEW not in result.output

    def test_outside_a_project_marks_none_and_says_so(self, vault: dict[str, str], codex: _CodexStub) -> None:
        result = self._set("-", "--shared")
        assert result.exit_code == 0, result.output
        assert vault == {SHARED: NEW}
        assert codex.recorded("stdin") == NEW
        assert "no project was switched" in " ".join(result.output.split())
        assert not (Path.cwd() / ".claude").exists()

    @pytest.mark.parametrize(
        ("args", "code"),
        [
            pytest.param([KEY, NEW, "--shared"], 2, id="key-in-argv"),
            pytest.param(["agent.model", "-", "--shared"], 2, id="another-setting"),
            pytest.param([KEY, "-", "--shared", "--project", "nowhere"], 1, id="project-that-does-not-exist"),
        ],
    )
    def test_misuse_is_refused(self, vault: dict[str, str], codex: _CodexStub, args: list[str], code: int) -> None:
        result = runner.invoke(app, ["config", "set", *args], input=f"{NEW}\n")
        assert result.exit_code == code, result.output
        assert vault == {}

    def test_a_blank_key_only_switches_the_project(self, tmp_path: Path, vault: dict[str, str]) -> None:
        vault[SHARED] = NEW
        project = _project(tmp_path, "one")
        result = self._set("-", "--shared", "--project", str(project), key="")
        assert result.exit_code == 0, result.output
        assert "to use the shared key" in " ".join(result.output.split())
        assert "Revoke the old key" not in result.output

    def test_a_warning_and_the_codex_update_are_shown(
        self, tmp_path: Path, vault: dict[str, str], codex: _CodexStub, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(keyring_store, "delete_secret", lambda _name: False)
        result = self._set("-", "--shared", "--project", str(_project(tmp_path, "one")))
        assert result.exit_code == 0, result.output
        output = " ".join(result.output.split())
        assert "old key may still be used" in output
        assert "Codex CLI login updated." in output

    def test_a_directory_that_is_no_project_is_refused(self, tmp_path: Path, vault: dict[str, str]) -> None:
        result = self._set("-", "--shared", "--project", str(tmp_path))
        assert result.exit_code == 1
        assert "Not a SOVA project" in result.output
        assert vault == {}

    def test_an_unloadable_config_is_reported(self, tmp_path: Path, vault: dict[str, str]) -> None:
        project = _project(tmp_path, "one")
        (project / "sova.toml").write_text('[llm]\nprovider = "no-such-provider"\n', encoding="utf-8")
        result = self._set("-", "--shared", "--project", str(project))
        assert result.exit_code == 1, result.output
        assert vault == {}

    def test_a_project_on_another_provider_is_refused(
        self, tmp_path: Path, vault: dict[str, str], codex: _CodexStub
    ) -> None:
        project = _project(tmp_path, "claude", provider="claude-code")
        result = self._set("-", "--shared", "--project", str(project))
        assert result.exit_code == 1
        assert "'claude-code'" in result.output
        assert vault == {}


class TestApi:
    async def test_save_reaches_every_cached_project_on_its_next_call(
        self, tmp_path: Path, client: AsyncClient, vault: dict[str, str], codex: _CodexStub
    ) -> None:
        """A save from one project: the other opted-in project and the hub's own provider get the new key too."""
        vault[SHARED] = OLD
        hub, other = _project(tmp_path, "hub"), _project(tmp_path, "other")
        await _opt_in(hub)
        await _opt_in(other)
        set_server_project_dir(hub)
        llm_client.enable_project_scoped_providers()
        llm_client.reload_provider(load_config(hub), hub)
        assert llm_client.provider_for(load_config(other), other).api_key == OLD

        resp = await client.post("/api/settings/config/shared-key", json={"provider": "openai", "value": NEW})

        assert resp.status_code == 200, resp.text
        assert resp.json()["codex"]["status"] == "updated"
        assert NEW not in resp.text
        assert llm_client.provider_for(load_config(other), other).api_key == NEW
        assert llm_client.get_provider().api_key == NEW

    async def test_a_codex_failure_keeps_the_save_and_the_catalog_lists_the_users(
        self, tmp_path: Path, client: AsyncClient, vault: dict[str, str], codex: _CodexStub
    ) -> None:
        codex.fail_with("keychain locked")
        resp = await client.post("/api/settings/config/shared-key", json={"provider": "openai", "value": NEW})
        assert resp.status_code == 200, resp.text
        assert resp.json()["codex"] == {"status": "failed", "detail": "keychain locked"}
        assert vault == {SHARED: NEW}

        catalog = (await client.get("/api/connections")).json()
        assert catalog["shared_key"] == {
            "entry_exists": True,
            "in_use": True,
            "projects": [Path.cwd().resolve().name],
            "shadowed": [],
            "unreadable": [],
            "registry_readable": True,
        }

    async def test_an_unverified_write_reloads_the_providers_and_answers_503(
        self, client: AsyncClient, vault: dict[str, str], codex: _CodexStub, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(keyring_store, "get_secret", lambda _name: None)
        reload = AsyncMock()
        monkeypatch.setattr("sova.dashboard.routers.settings.reload_after_shared_key_save", reload)
        resp = await client.post("/api/settings/config/shared-key", json={"provider": "openai", "value": NEW})
        assert resp.status_code == 503
        assert "could not be read back" in resp.json()["detail"]
        reload.assert_awaited_once()

    async def test_a_failed_reload_is_reported_beside_the_save(
        self, client: AsyncClient, vault: dict[str, str], codex: _CodexStub, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(llm_client, "reload_provider_async", AsyncMock(side_effect=ValueError("cannot build")))
        resp = await client.post("/api/settings/config/shared-key", json={"provider": "openai", "value": NEW})
        assert resp.status_code == 200, resp.text
        assert resp.json()["lifecycle_error"] == "Key saved but the llm reload failed"

    async def test_a_hub_without_a_server_project_only_drops_the_cached_providers(
        self, tmp_path: Path, vault: dict[str, str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("sova.runs.pool.get_server_project_dir", lambda: None)
        reload = AsyncMock()
        monkeypatch.setattr(llm_client, "reload_provider_async", reload)
        llm_client.enable_project_scoped_providers()
        await reload_after_shared_key_save(tmp_path, {})
        reload.assert_not_awaited()

    async def test_refusals(self, client: AsyncClient, vault: dict[str, str], codex: _CodexStub) -> None:
        url = "/api/settings/config/shared-key"
        assert (await client.post(url, json={"provider": "vertex", "value": NEW})).status_code == 422
        assert (await client.post(url, json={"provider": "openai", "value": NEW}, headers=NO_CSRF)).status_code == 403
        assert vault == {}


class TestConcurrentChanges:
    async def test_concurrent_saves_leave_the_keyring_and_codex_on_the_same_key(
        self, tmp_path: Path, vault: dict[str, str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        logins: list[str] = []

        async def login(value: str) -> CodexLoginResult:
            await asyncio.sleep(0.2 if value == OLD else 0)
            logins.append(value)
            return CodexLoginResult("updated")

        monkeypatch.setattr(shared_key, "login_codex_with_api_key", login)
        await asyncio.gather(
            save_shared_key(_project(tmp_path, "one"), OLD, provider="openai"),
            save_shared_key(_project(tmp_path, "two"), NEW, provider="openai"),
        )
        assert vault[SHARED] == logins[-1]

    async def test_a_cancelled_save_keeps_the_lock_until_its_keyring_write_ends(
        self, tmp_path: Path, vault: dict[str, str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        writing, release = threading.Event(), threading.Event()
        written: list[str] = []

        def write(name: str, value: str) -> str:
            if value == OLD:
                writing.set()
                release.wait(timeout=10)
            vault[name] = value
            written.append(value)
            return "ok"

        monkeypatch.setattr(keyring_store, "write_verified_secret", write)
        monkeypatch.setattr(shared_key, "login_codex_with_api_key", AsyncMock(return_value=CodexLoginResult("updated")))
        first = asyncio.create_task(save_shared_key(_project(tmp_path, "one"), OLD, provider="openai"))
        assert await asyncio.to_thread(writing.wait, 10)
        first.cancel()
        second = asyncio.create_task(save_shared_key(_project(tmp_path, "two"), NEW, provider="openai"))
        await asyncio.sleep(0.2)
        assert written == []
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await first
        await second
        assert written == [OLD, NEW]
        assert vault[SHARED] == NEW

    @pytest.mark.usefixtures("no_codex_env")
    async def test_a_status_probe_cannot_remove_the_record_of_a_login_in_progress(
        self, codex: _CodexStub, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        marker = codex_runtime._api_key_login_marker()
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.touch()
        probing = asyncio.Event()

        async def stale_probe() -> str:
            probing.set()
            await asyncio.sleep(0.2)
            return "Logged in using ChatGPT"

        monkeypatch.setattr(codex_runtime, "_probe_codex_auth", stale_probe)
        cleanup = asyncio.create_task(codex_runtime._forget_replaced_api_key_login())
        await probing.wait()
        await login_codex_with_api_key(NEW)
        await cleanup
        assert _cost_source() is CostSource.ESTIMATED

    @pytest.mark.usefixtures("no_codex_env")
    async def test_a_failed_login_cannot_remove_the_record_of_an_overlapping_successful_one(
        self, monkeypatch: pytest.MonkeyPatch, codex: _CodexStub
    ) -> None:
        async def run_login(value: str) -> ShellResult:
            await asyncio.sleep(0.2 if value == OLD else 0)
            return ShellResult(returncode=1 if value == OLD else 0, stdout="", stderr="")

        monkeypatch.setattr(codex_runtime, "_run_api_key_login", run_login)
        failed, updated = await asyncio.gather(login_codex_with_api_key(OLD), login_codex_with_api_key(NEW))
        assert (failed.status, updated.status) == ("failed", "updated")
        assert _cost_source() is CostSource.ESTIMATED

    async def test_a_busy_login_lock_is_not_reported_as_an_unwritable_record(
        self, codex: _CodexStub, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(codex_runtime, "_CODEX_LOGIN_LOCK_TIMEOUT", 0)
        async with codex_runtime._api_key_login_lock():
            result = await login_codex_with_api_key(NEW)
        assert "try again" in result.detail

    def test_one_codex_home_has_one_record_however_spelled(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CODEX_HOME", str(tmp_path))
        marker = codex_runtime._api_key_login_marker()
        monkeypatch.setenv("CODEX_HOME", f"{tmp_path}/")
        assert codex_runtime._api_key_login_marker() == marker

    async def test_clearing_another_providers_key_keeps_the_opt_in(
        self, tmp_path: Path, vault: dict[str, str], codex: _CodexStub
    ) -> None:
        project = _project(tmp_path, "one")
        await save_shared_key(project, NEW, provider="openai")
        await update_config(project, key=KEY, value="sk-ant-own", provider="anthropic")
        await update_config(project, key=KEY, value="", provider="anthropic")
        assert scoped_secret_name(KEY, project, "anthropic") not in vault
        assert _resolved_key(project) == NEW

    async def test_reset_to_default_for_another_provider_keeps_the_opt_in(
        self, tmp_path: Path, vault: dict[str, str], codex: _CodexStub
    ) -> None:
        project = _project(tmp_path, "one")
        await save_shared_key(project, NEW, provider="openai")
        assert (await update_config(project, key="llm.provider", value="anthropic"))["status"] == "ok"
        await update_config(project, key=KEY, value="sk-ant-own", provider="anthropic")
        result = await store.reset_config(project, key=KEY)
        assert result["status"] == "ok"
        assert scoped_secret_name(KEY, project, "anthropic") not in vault
        assert read_stored_settings(project)[KEY] == SHARED_MARKER

    @pytest.mark.parametrize("movable", [True, False])
    async def test_opting_in_keeps_another_providers_plaintext_key(
        self, tmp_path: Path, vault: dict[str, str], monkeypatch: pytest.MonkeyPatch, movable: bool
    ) -> None:
        project = _project(tmp_path, "claude", provider="anthropic")
        await store._save_setting_to_db(project, KEY, "sk-ant-own")
        if not movable:
            monkeypatch.setattr(keyring_store, "migrate_plaintext_to_keyring", lambda _name, _value: False)
        result = await store.opt_in_to_shared_key(project, "openai")
        if movable:
            assert vault[scoped_secret_name(KEY, project, "anthropic")] == "sk-ant-own"
        else:
            assert "not switched" in result["error"]
            assert read_stored_settings(project)[KEY] == "sk-ant-own"

    @pytest.mark.usefixtures("no_codex_env")
    async def test_an_unreadable_login_record_counts_the_spend(self, monkeypatch: pytest.MonkeyPatch) -> None:
        marker = MagicMock()
        marker.stat.side_effect = PermissionError("denied")
        monkeypatch.setattr(codex_runtime, "_api_key_login_marker", lambda: marker)
        assert _cost_source() is CostSource.ESTIMATED

    async def test_an_environment_key_refuses_a_shared_save_before_any_write(
        self, tmp_path: Path, vault: dict[str, str], codex: _CodexStub, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project = _project(tmp_path, "one")
        monkeypatch.setenv("SOVA_LLM_API_KEY", "sk-from-env")
        result = await save_shared_key(project, NEW, provider="openai")
        assert result["env_var"] == "SOVA_LLM_API_KEY"
        assert vault == {}

    async def test_a_failed_keyring_write_for_another_provider_keeps_the_opt_in(
        self, tmp_path: Path, vault: dict[str, str], codex: _CodexStub, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project = _project(tmp_path, "one")
        await save_shared_key(project, NEW, provider="openai")
        monkeypatch.setattr(keyring_store, "set_secret", lambda _name, _value: False)
        result = await update_config(project, key=KEY, value="sk-ant-own", provider="anthropic")
        assert "not saved" in result["error"]
        assert _resolved_key(project) == NEW


@pytest.mark.parametrize(("status", "ok"), [("skipped", True), ("failed", False)])
def test_connections_page_flags_only_a_failed_codex_login(status: str, ok: bool) -> None:
    node = shutil.which("node")
    if node is None:
        if os.environ.get("CI"):
            pytest.fail("node is required under CI")
        pytest.skip("node is not installed")
    source = (DASHBOARD_DIR / "static/js/pages/connections/controls.js").read_text(encoding="utf-8")
    start = source.index("function sharedSaveOutcome(")
    function = source[start : source.index("\n}\n", start) + 3]
    data = json.dumps({"saved": True, "codex": {"status": status, "detail": "why"}})
    script = f"{function}console.log(JSON.stringify(sharedSaveOutcome({data})));"
    output = subprocess.run([node, "-e", script], capture_output=True, text=True, check=True).stdout
    assert json.loads(output)["ok"] is ok
