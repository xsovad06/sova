"""Tests for SOVA configuration loading."""

from __future__ import annotations

import re
import typing
from pathlib import Path

import pytest
from click.testing import Result
from pydantic import BaseModel, ValidationError
from structlog.testing import capture_logs

from sova.config.loader import load_config
from sova.config.models import (
    AgentConfig,
    CommitConfig,
    ConfidenceConfig,
    PipelineDefinitions,
    ProjectConfig,
    ReviewConfig,
    TaskSourceConfig,
    TriageConfig,
    ValidateConfig,
)

pytestmark = pytest.mark.usefixtures("migrated_db_from_template")


def test_pipeline_definitions_defaults_match_builtin_pipelines() -> None:
    """PipelineDefinitions defaults mirror the hardcoded factories in core/steps."""
    from sova.core.steps import (
        get_address_review_step_names,
        get_developer_step_names,
        get_researcher_step_names,
    )

    defs = PipelineDefinitions()
    assert defs.developer == get_developer_step_names()
    assert defs.address_review == get_address_review_step_names()
    assert defs.researcher == get_researcher_step_names()


def test_server_config_log_rotation_defaults() -> None:
    """ServerConfig has correct log rotation defaults."""
    from sova.config.models import ServerConfig

    cfg = ServerConfig()
    assert cfg.log_max_bytes == 10_485_760  # 10 MB
    assert cfg.log_backup_count == 5


def test_check_cmd_loaded_from_toml(tmp_path: Path) -> None:
    """check_cmd is loaded from root-level TOML key."""
    toml_content = """
github_repo = "user/repo"
test_cmd = "pytest"
lint_cmd = "ruff check ."
check_cmd = "make check"
"""
    (tmp_path / "sova.toml").write_text(toml_content)
    cfg = load_config(tmp_path)
    assert cfg.check_cmd == "make check"


@pytest.mark.parametrize("value", [[0], [-4], ["12"], [True], "12"])
def test_dashboard_hidden_issues_rejects_anything_but_positive_ints(value: object) -> None:
    from sova.config.models import DashboardConfig

    with pytest.raises(ValidationError):
        DashboardConfig(hidden_issues=value)


def test_dashboard_hidden_issues_accepts_positive_ints() -> None:
    from sova.config.models import DashboardConfig

    assert DashboardConfig(hidden_issues=[3, 12]).hidden_issues == [3, 12]


def test_agent_runtime_accepts_codex() -> None:
    """agent.runtime = "codex" is a valid Literal value."""
    from sova.config.models import AgentConfig

    cfg = AgentConfig(runtime="codex")
    assert cfg.runtime == "codex"


def test_codex_config_defaults() -> None:
    from sova.config.models import CodexConfig

    cfg = CodexConfig()
    assert cfg.model == ""
    assert cfg.sandbox == "workspace-write"
    assert cfg.allow_unenforced_budget is False
    assert cfg.billing_mode == "unknown"


def test_codex_config_rejects_danger_full_access() -> None:
    """danger-full-access must be unreachable from config: it is absent from the Literal."""
    from sova.config.models import CodexConfig

    with pytest.raises(ValidationError):
        CodexConfig(sandbox="danger-full-access")


def test_codex_config_rejects_non_positive_reader_drain_timeout() -> None:
    """A zero or negative reader_drain_timeout must fail validation.

    asyncio.wait(timeout<=0) returns immediately as "timed out", so a
    non-positive value would silently disable stream-failure detection on
    every Codex agent exit rather than raising a loud config error.
    """
    from sova.config.models import CodexConfig

    with pytest.raises(ValidationError):
        CodexConfig(reader_drain_timeout=0)

    with pytest.raises(ValidationError):
        CodexConfig(reader_drain_timeout=-1.0)


# Project Registry Tests --------------------------------------------------


class TestProjectRegistry:
    """Tests for sova.config.registry."""

    def test_unregister(self, tmp_path: Path, monkeypatch: object) -> None:
        from sova.config import registry

        reg_file = tmp_path / "projects.json"
        monkeypatch.setattr(registry, "_REGISTRY_FILE", reg_file)
        monkeypatch.setattr(registry, "_REGISTRY_DIR", tmp_path)

        project = tmp_path / "proj"
        project.mkdir()
        registry.register_project(project, slug="test")

        assert registry.unregister_project("test") is True
        assert registry.unregister_project("test") is False
        assert registry.list_projects() == {}

    def test_slug_deduplication(self, tmp_path: Path, monkeypatch: object) -> None:
        from sova.config import registry

        reg_file = tmp_path / "projects.json"
        monkeypatch.setattr(registry, "_REGISTRY_FILE", reg_file)
        monkeypatch.setattr(registry, "_REGISTRY_DIR", tmp_path)

        p1 = tmp_path / "proj"
        p1.mkdir()
        p2 = tmp_path / "other" / "proj"
        p2.mkdir(parents=True)

        slug1 = registry.register_project(p1)
        slug2 = registry.register_project(p2)

        assert slug1 == "proj"
        assert slug2 == "proj-2"

    def test_find_slug_for_path(self, tmp_path: Path, monkeypatch: object) -> None:
        from sova.config import registry

        reg_file = tmp_path / "projects.json"
        monkeypatch.setattr(registry, "_REGISTRY_FILE", reg_file)
        monkeypatch.setattr(registry, "_REGISTRY_DIR", tmp_path)

        project = tmp_path / "myproj"
        project.mkdir()
        registry.register_project(project, slug="myproj")

        assert registry.find_slug_for_path(project) == "myproj"
        assert registry.find_slug_for_path(tmp_path / "other") is None

    def test_re_register_same_path(self, tmp_path: Path, monkeypatch: object) -> None:
        from sova.config import registry

        reg_file = tmp_path / "projects.json"
        monkeypatch.setattr(registry, "_REGISTRY_FILE", reg_file)
        monkeypatch.setattr(registry, "_REGISTRY_DIR", tmp_path)

        project = tmp_path / "proj"
        project.mkdir()

        slug1 = registry.register_project(project)
        slug2 = registry.register_project(project)
        assert slug1 == slug2  # Same path re-registers under same slug

    def test_validate_project_path_rejects_file(self, tmp_path: Path) -> None:
        from sova.config.registry import _validate_project_path

        f = tmp_path / "file.txt"
        f.write_text("data")
        with pytest.raises(ValueError, match="Not a directory"):
            _validate_project_path(f)


class TestHomeConfigIsolation:
    """Regression test for the ``_isolate_home_config`` autouse fixture (issue #1184).

    Every other test in the suite already runs under that fixture, so the
    no-project DB fallback and the project registry can never be observed
    resolving under the real ``~/.config/sova`` from inside a normal test. This
    class asserts the redirection directly: both call sites must resolve under
    the fixture's fake home, not under the real one, so a future refactor of
    the fixture can't silently stop covering one of them.
    """

    def test_registry_resolves_under_fake_home(self) -> None:
        import os

        from sova.config import registry

        real_home = os.path.expanduser("~")

        assert registry._REGISTRY_DIR.is_relative_to(Path.home())
        assert registry._REGISTRY_FILE.is_relative_to(Path.home())
        assert not str(registry._REGISTRY_DIR).startswith(real_home)


class TestFieldConstraints:
    """Pydantic Field constraints reject invalid numeric values."""

    def test_triage_min_confidence_boundary_zero(self) -> None:
        cfg = TriageConfig(min_confidence=0.0)
        assert cfg.min_confidence == 0.0

    def test_triage_min_confidence_boundary_one(self) -> None:
        cfg = TriageConfig(min_confidence=1.0)
        assert cfg.min_confidence == 1.0

    def test_review_repo_context_agent_defaults_off(self) -> None:
        assert ReviewConfig().repo_context_agent is False


class TestConfidenceConfig:
    def test_rejects_out_of_order_thresholds(self) -> None:
        with pytest.raises(ValidationError, match="thresholds must satisfy"):
            ConfidenceConfig(critical_threshold=70, review_threshold=60, auto_merge_threshold=80)

    def test_rejects_gate_enabled_without_enabled(self) -> None:
        with pytest.raises(ValidationError, match="gating requires confidence scoring"):
            ConfidenceConfig(enabled=False, gate_enabled=True)


class TestJiraPriorityMappingConfig:
    def test_valid_levels_match_the_priority_registry(self) -> None:
        from sova.adapters.priority import Priority
        from sova.config.models import _VALID_PRIORITY_LEVELS

        assert {p.value for p in Priority} == _VALID_PRIORITY_LEVELS


class TestJiraStatusMappingConfig:
    def test_valid_mapping_accepted(self) -> None:
        cfg = TaskSourceConfig(
            type="jira",
            jira_status_mapping={"ON_QA": "done", "Selected for Development": "triaged"},
        )
        assert cfg.jira_status_mapping == {"ON_QA": "done", "Selected for Development": "triaged"}

    def test_invalid_state_rejected(self) -> None:
        with pytest.raises(ValidationError, match="Invalid SOVA state"):
            TaskSourceConfig(
                type="jira",
                jira_status_mapping={"ON_QA": "testing"},
            )


class TestFlattenConfigDict:
    def test_nested_keys(self) -> None:
        from sova.config.db_loader import _flatten_config_dict

        result = _flatten_config_dict({"task_source": {"type": "github"}, "agent": {"model": "opus"}})
        assert result == {"task_source.type": "github", "agent.model": "opus"}


class TestSaveConfigToDbSync:
    def test_skips_when_no_db_file(self, tmp_path: Path) -> None:
        from sova.config.db_loader import _save_config_to_db_sync

        with capture_logs() as logs:
            _save_config_to_db_sync(tmp_path, {"github_repo": "a/b"})

        assert [e["event"] for e in logs if e["log_level"] == "debug"] == ["db_loader.db_file_missing"]
        assert not (tmp_path / ".claude" / "sova.db").exists()

    def test_idempotent_upsert(self, tmp_path: Path) -> None:
        import asyncio

        from sova.config.db_loader import _save_config_to_db_sync, _try_load_from_db
        from sova.db.session import init_db

        asyncio.run(init_db(tmp_path))
        _save_config_to_db_sync(tmp_path, {"github_repo": "first/repo"})
        _save_config_to_db_sync(tmp_path, {"github_repo": "second/repo"})
        loaded = _try_load_from_db(tmp_path)
        assert loaded is not None
        assert loaded["github_repo"] == "second/repo"

    def test_jira_to_github_removes_stale_keys(self, tmp_path: Path) -> None:
        import asyncio

        from sova.config.db_loader import _save_config_to_db_sync, _try_load_from_db
        from sova.db.session import init_db

        asyncio.run(init_db(tmp_path))
        jira_config = {
            "github_repo": "",
            "task_source": {
                "type": "jira",
                "jira_base_url": "https://jira.example.com",
                "jira_email": "user@example.com",
                "jira_project_key": "PROJ",
                "jira_status_mapping": {"To Do": "backlog"},
            },
        }
        _save_config_to_db_sync(tmp_path, jira_config)
        loaded = _try_load_from_db(tmp_path)
        assert loaded is not None
        assert loaded["task_source"]["type"] == "jira"
        assert "jira_base_url" in loaded["task_source"]

        github_config = {
            "github_repo": "owner/repo",
            "task_source": {"type": "github"},
        }
        _save_config_to_db_sync(tmp_path, github_config)
        loaded = _try_load_from_db(tmp_path)
        assert loaded is not None
        assert loaded["github_repo"] == "owner/repo"
        assert loaded["task_source"]["type"] == "github"
        assert "jira_base_url" not in loaded.get("task_source", {})
        assert "jira_email" not in loaded.get("task_source", {})
        assert "jira_project_key" not in loaded.get("task_source", {})
        assert "jira_status_mapping" not in loaded.get("task_source", {})

    def test_immediate_lock_rolls_back_and_is_swallowed(self, tmp_path: Path) -> None:
        """A write failure under only_if_empty rolls back, re-raises, and is swallowed by the sync bridge."""
        import asyncio
        from unittest.mock import patch

        from sova.config import db_loader
        from sova.db.session import init_db

        asyncio.run(init_db(tmp_path))
        with (
            patch.object(db_loader, "_write_flat_config", side_effect=RuntimeError("disk full")),
            capture_logs() as logs,
        ):
            db_loader._save_config_to_db_sync(tmp_path, {"github_repo": "a/b"}, only_if_empty=True)

        assert [e["event"] for e in logs if e["log_level"] == "warning"] == ["db_loader.save_sync_failed"]
        assert db_loader._try_load_from_db(tmp_path) is None

    def test_is_db_confirmed_empty_fails_closed_on_error(self, tmp_path: Path) -> None:
        """Any error probing the DB reports not-confirmed-empty rather than raising."""
        import asyncio
        from unittest.mock import patch

        from sova.config.db_loader import _is_db_confirmed_empty
        from sova.db.session import init_db

        asyncio.run(init_db(tmp_path))
        with patch("sqlalchemy.create_engine", side_effect=RuntimeError("engine unavailable")):
            assert _is_db_confirmed_empty(tmp_path) is False


async def _load_all_settings(session: object) -> dict[str, object] | None:
    """Read back every row written by save_config_to_db, as a nested dict."""
    from sqlalchemy import select

    from sova.config.db_loader import _rows_to_nested
    from sova.db.models import ProjectSetting

    result = await session.execute(select(ProjectSetting).order_by(ProjectSetting.key))
    return _rows_to_nested(result.scalars().all())


@pytest.mark.asyncio
@pytest.mark.usefixtures("reset_db_rows")
class TestSaveConfigToDbAsync:
    async def test_jira_to_github_removes_stale_keys_async(self) -> None:
        from sova.config.db_loader import save_config_to_db
        from sova.db.session import get_session

        async with await get_session() as session:
            async with session.begin():
                await save_config_to_db(
                    session,
                    {
                        "github_repo": "",
                        "task_source": {
                            "type": "jira",
                            "jira_base_url": "https://jira.example.com",
                            "jira_email": "user@example.com",
                        },
                    },
                )

        async with await get_session() as session:
            async with session.begin():
                await save_config_to_db(
                    session,
                    {
                        "github_repo": "owner/repo",
                        "task_source": {"type": "github"},
                    },
                )

        async with await get_session() as session:
            loaded = await _load_all_settings(session)
        assert loaded is not None
        assert loaded["github_repo"] == "owner/repo"
        assert loaded["task_source"]["type"] == "github"
        assert "jira_base_url" not in loaded.get("task_source", {})
        assert "jira_email" not in loaded.get("task_source", {})


class TestGenerateConfigDict:
    def test_jira_config(self) -> None:
        from sova.dashboard.services.setup_service import TomlConfig, generate_config_dict

        cfg = TomlConfig(
            task_source="jira",
            jira_base_url="https://jira.example.com",
            jira_email="user@example.com",
            jira_project_key="PROJ",
            jira_track_agent_work=True,
            jira_status_mapping={"To Do": "backlog"},
        )
        result = generate_config_dict(cfg)
        assert result["task_source"]["type"] == "jira"
        assert result["task_source"]["jira_base_url"] == "https://jira.example.com"
        assert result["task_source"]["jira_email"] == "user@example.com"
        assert result["task_source"]["jira_project_key"] == "PROJ"
        assert result["task_source"]["jira_track_agent_work"] is True
        assert result["task_source"]["jira_status_mapping"] == {"To Do": "backlog"}


class TestVerifyInstall:
    def test_no_config_anywhere(self, tmp_path: Path) -> None:
        from sova.cli.commands.project import _verify_install

        (tmp_path / ".claude" / "commands").mkdir(parents=True)
        (tmp_path / ".claude" / "commands" / "test.md").write_text("# test")
        (tmp_path / ".claude" / "agent-memory").mkdir(parents=True)
        problems, warnings = _verify_install(tmp_path)
        assert any("no configuration found" in p for p in problems)

    def test_warns_about_legacy_toml_alongside_db(self, tmp_path: Path) -> None:
        import asyncio

        from sova.cli.commands.project import _verify_install
        from sova.config.db_loader import _save_config_to_db_sync
        from sova.db.session import init_db

        asyncio.run(init_db(tmp_path))
        _save_config_to_db_sync(tmp_path, {"github_repo": "a/b"})
        (tmp_path / "sova.toml").write_text("github_repo = 'a/b'")
        (tmp_path / ".claude" / "commands").mkdir(parents=True, exist_ok=True)
        (tmp_path / ".claude" / "commands" / "test.md").write_text("# test")
        (tmp_path / ".claude" / "agent-memory").mkdir(parents=True, exist_ok=True)
        problems, warnings = _verify_install(tmp_path)
        assert any("legacy sova.toml" in w for w in warnings)


def test_validate_config_defaults() -> None:
    """ValidateConfig has correct default values."""
    cfg = ValidateConfig()
    assert cfg.fix_timeout == 600
    assert cfg.max_fix_attempts == 2
    assert cfg.hook_timeout == 120


def test_validate_config_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """ValidateConfig can be overridden with env vars."""
    monkeypatch.setenv("SOVA_VALIDATE_FIX_TIMEOUT", "300")
    monkeypatch.setenv("SOVA_VALIDATE_MAX_FIX_ATTEMPTS", "5")
    monkeypatch.setenv("SOVA_VALIDATE_HOOK_TIMEOUT", "180")

    cfg = ValidateConfig()
    assert cfg.fix_timeout == 300
    assert cfg.max_fix_attempts == 5
    assert cfg.hook_timeout == 180


class TestNetworkGuardConfig:
    def test_defaults(self) -> None:
        from sova.config.models import NetworkGuardConfig

        cfg = NetworkGuardConfig()
        assert cfg.enabled is True
        assert cfg.block_spawns is True
        assert cfg.auto_resume is True
        assert cfg.recovery_grace_seconds == 120
        assert cfg.resume_window_minutes == 30
        assert cfg.max_auto_resumes_per_hour == 3

    def test_env_overrides(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        # The fourth registration leg, the one that is easy to miss: sections
        # work end-to-end through TOML and the dashboard without it, and only
        # the env var path silently no-ops (confirmed twice, #860 and #945).
        (tmp_path / "sova.toml").write_text("[network_guard]\nauto_resume = true\nrecovery_grace_seconds = 120\n")
        monkeypatch.setenv("SOVA_NETWORK_GUARD_AUTO_RESUME", "false")
        monkeypatch.setenv("SOVA_NETWORK_GUARD_RECOVERY_GRACE_SECONDS", "300")
        monkeypatch.setenv("SOVA_NETWORK_GUARD_MAX_AUTO_RESUMES_PER_HOUR", "9")

        cfg = load_config(tmp_path)
        assert cfg.network_guard.auto_resume is False
        assert cfg.network_guard.recovery_grace_seconds == 300
        assert cfg.network_guard.max_auto_resumes_per_hour == 9


# Config fields that are read, but in a way the unread-field guard below cannot see, each with how it is read.
# Only that: a field nothing reads is deleted, never listed here.
_FIELDS_READ_WITHOUT_A_LITERAL_REFERENCE: dict[str, str] = {
    **{
        f"roles.{role}_fallback_models": "read by RolesConfig.fallback_models_for() through ROLE_FALLBACK_FIELDS"
        for role in ("triage", "researcher", "reviewer", "planner")
    },
    "ldap.allow_insecure": "read by LdapConfig's own validator in models.py, the only place it matters",
}


def _section_model(annotation: object) -> type[BaseModel] | None:
    """The config section model *annotation* names, unwrapping ``X | None`` and ``Optional[X]``, else None."""
    for candidate in (annotation, *typing.get_args(annotation)):
        if isinstance(candidate, type) and issubclass(candidate, BaseModel):
            return candidate
    return None


def _config_field_keys(model: type, prefix: str = "") -> list[tuple[str, str]]:
    """Every (dotted key, field name) of *model*, descending into nested config sections."""
    keys: list[tuple[str, str]] = []
    for name, field in model.model_fields.items():
        key = f"{prefix}{name}"
        keys.append((key, name))
        section = _section_model(field.annotation)
        if section is not None:
            keys.extend(_config_field_keys(section, f"{key}."))
    return keys


def _unread_config_fields(model: type, source: str) -> list[str]:
    """The dotted keys of *model* with no reader in *source*.

    A reader is an attribute access (``.name``, but not an assignment target ``cfg.name = 1``), a keyword argument
    (``f(name=...)``, right after ``(`` or ``,``), the dotted key or the bare name as a string literal
    (``"ci.max_wait"``, ``getattr(cfg, "notify_on_approval")``), but not as a dict key, which is a write. A local
    assignment (``name = 1``) or a comparison of a bare name (``name == 1``) is not a read. A generic name read
    anywhere passes, which is the accepted blind spot; a name read nowhere fails.
    """
    unread = []
    for key, name in _config_field_keys(model):
        patterns = (
            rf"\.{re.escape(name)}\b(?!\s*=(?!=))",
            rf"[(,]\s*{re.escape(name)}=(?!=)",
            rf"[\"']({re.escape(key)}|{re.escape(name)})[\"'](?!\s*:)",
        )
        if not any(re.search(pattern, source) for pattern in patterns):
            unread.append(key)
    return unread


def test_every_config_field_has_a_reader() -> None:
    """A field nothing reads still shows in the settings UI, so changing it silently does nothing (#1381)."""
    package = Path(__file__).resolve().parent.parent / "sova"
    excluded = {package / "config" / "models.py", package / "config" / "settings_meta.py"}
    source = "\n".join(
        path.read_text(encoding="utf-8") for path in sorted(package.rglob("*.py")) if path not in excluded
    )

    unread = _unread_config_fields(ProjectConfig, source)

    assert sorted(set(unread) - set(_FIELDS_READ_WITHOUT_A_LITERAL_REFERENCE)) == []
    # A stale allow-list entry would hide the next unread field of the same name.
    assert sorted(set(_FIELDS_READ_WITHOUT_A_LITERAL_REFERENCE) - set(unread)) == []


def test_the_unread_field_guard_flags_a_field_nothing_reads() -> None:
    class Section(BaseModel):
        poll_seconds: int = 1
        zz_never_read_anywhere: bool = False

    class Root(BaseModel):
        section: Section = Section()

    assert _unread_config_fields(Root, "cfg.section.poll_seconds") == ["section.zz_never_read_anywhere"]


def test_the_unread_field_guard_walks_optional_sections_and_ignores_locals() -> None:
    class Section(BaseModel):
        zz_only_assigned: int = 1
        zz_only_compared: int = 1
        zz_passed_by_keyword: int = 1

    class Root(BaseModel):
        section: Section | None = None

    source = "zz_only_assigned = 2\nif zz_only_compared == 3: pass\nbuild(x, zz_passed_by_keyword=4)"
    assert _unread_config_fields(Root, source) == ["section", "section.zz_only_assigned", "section.zz_only_compared"]


def test_the_unread_field_guard_does_not_count_an_attribute_assignment_as_a_read() -> None:
    class Section(BaseModel):
        zz_only_written: bool = True
        zz_compared: int = 1
        zz_read: int = 1

    class Root(BaseModel):
        section: Section = Section()

    source = "cfg.section.zz_only_written = False\nif cfg.section.zz_compared == 2: pass\nuse(cfg.section.zz_read)"
    assert _unread_config_fields(Root, source) == ["section.zz_only_written"]


# ---------------------------------------------------------------------------
# sova config get
# ---------------------------------------------------------------------------


def _run_config_get(key: str, project: Path) -> Result:
    """Invoke `sova config get <key> --project <project>` against the real app."""
    from typer.testing import CliRunner

    from sova.cli.app import app

    return CliRunner().invoke(app, ["config", "get", key, "--project", str(project)])


class TestConfigGet:
    """`sova config get <key>` reads one value via `load_config()`.

    Mirrors `TestConfigCommand` in tests/test_cli.py, but stays here with the
    other `load_config()` tests: that module's autouse in-memory
    `SOVA_DATABASE_URL` fixture would hide the sova.toml these read.
    """

    def test_get_prints_a_string_value(self, tmp_path: Path) -> None:
        (tmp_path / "sova.toml").write_text('[task_source]\njira_jql_filter = "project = PROJ"\n')

        result = _run_config_get("task_source.jira_jql_filter", tmp_path)

        assert result.exit_code == 0
        assert result.output.strip() == "project = PROJ"

    def test_get_masks_a_secret_value(self, tmp_path: Path) -> None:
        (tmp_path / "sova.toml").write_text('[llm]\napi_key = "sk-super-secret-token"\n')

        result = _run_config_get("llm.api_key", tmp_path)

        assert result.exit_code == 0
        assert result.output.strip() == "(secret)"
        assert "sk-super-secret-token" not in result.output

    def test_get_unknown_key_exits_nonzero(self, tmp_path: Path) -> None:
        result = _run_config_get("no.such.key", tmp_path)

        assert result.exit_code == 1
        assert "Unknown setting" in result.output

    def test_get_reports_the_real_error_for_an_unloadable_config(self, tmp_path: Path) -> None:
        """The validation message names the bad key; "No configuration found" does not."""
        (tmp_path / "sova.toml").write_text('[agent]\nmax_budget = "not-a-number"\n')

        result = _run_config_get("agent.model", tmp_path)

        assert result.exit_code == 1
        assert "max_budget" in result.output
        assert "sova config set" in result.output

    def test_get_keeps_a_skipped_setting_warning_off_stdout(self, tmp_path: Path) -> None:
        """A warning raised while loading config must not land on the stdout a script reads.

        structlog's unconfigured default writes to stdout, and only `sova run` and the
        dashboard call `setup_logging()`, so `Skipping setting ...: invalid JSON value`
        used to be captured by `value=$(sova config get <key>)` alongside the value.
        Run in a real subprocess: this suite's `configure_test_logging()` deliberately
        binds structlog to stdout, so an in-process `CliRunner` cannot see the default.
        """
        import os
        import site
        import sqlite3
        import subprocess
        import sys

        claude_dir = tmp_path / ".claude"
        claude_dir.mkdir()
        conn = sqlite3.connect(claude_dir / "sova.db")
        try:
            conn.execute(
                "CREATE TABLE project_settings (id INTEGER PRIMARY KEY AUTOINCREMENT, key VARCHAR(200) NOT NULL, "
                "value TEXT NOT NULL, updated_at DATETIME DEFAULT CURRENT_TIMESTAMP)"
            )
            conn.execute("INSERT INTO project_settings (key, value) VALUES (?, ?)", ("agent.model", '"sonnet-test"'))
            conn.execute("INSERT INTO project_settings (key, value) VALUES (?, ?)", ("review.enabled", "not json{"))
            conn.commit()
        finally:
            conn.close()

        repo_root = str(Path(__file__).resolve().parent.parent)
        env = {k: v for k, v in os.environ.items() if k != "SOVA_DATABASE_URL"}
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [repo_root, env.get("PYTHONPATH")]))
        # conftest's isolation (the patched registry file, the Path.home() DB fallback) does not reach a
        # subprocess, so point its user-level directories into tmp_path: a future write on the config load
        # path must not land in the developer's real ~/.config/sova.
        fake_home = tmp_path / "home"
        fake_home.mkdir()
        env["HOME"] = str(fake_home)
        env["XDG_CONFIG_HOME"] = str(fake_home / ".config")
        # The user site-packages directory lives under HOME, so keep it resolving to the real one or a
        # `pip install --user` environment loses its dependencies in the child.
        env["PYTHONUSERBASE"] = site.getuserbase()
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "from sova.cli.app import app; app(prog_name='sova')",
                "config",
                "get",
                "agent.model",
                "--project",
                str(tmp_path),
            ],
            capture_output=True,
            text=True,
            env=env,
            timeout=60,
            check=False,
        )

        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == "sonnet-test"
        assert "Skipping setting 'review.enabled'" in result.stderr


class TestRoleRuntimeModel:
    """roles.<role>_runtime_model (#1039): a per-role pin for the coding-agent runtime."""

    def test_agent_runtime_model_global_is_gone(self) -> None:
        """Replaced by the per-role field: one global value could not tell roles apart."""
        assert "runtime_model" not in AgentConfig.model_fields

    def test_pin_roles_are_exactly_the_roles_with_a_field(self) -> None:
        """resolve_runtime_model_pin() gates both pin sources on this one set."""
        from sova.config.models import RUNTIME_MODEL_PIN_ROLES

        assert RUNTIME_MODEL_PIN_ROLES == frozenset({"developer"})


class TestCommitConfigTypeScopeValidation:
    """commit.types/commit.scopes entry validation (issue #1311).

    A configured type must match commit_convention._LINE_RE's own type
    group exactly, or an accepted config value could never validate a real
    commit line. Scopes are deliberately looser: _LINE_RE's scope group
    ("[^)]+") already accepts hyphens/underscores, so the config validator
    must too, or a project with a real hyphenated/underscored convention
    (api-gateway, health_score) could never configure it.
    """

    def test_hyphenated_type_is_still_rejected(self) -> None:
        with pytest.raises(ValidationError, match="commit.types"):
            CommitConfig(types=["feat", "my-type"], scopes=["web"])

    def test_empty_scopes_are_allowed_but_empty_types_are_not(self) -> None:
        assert CommitConfig(types=["feat"], scopes=[]).scopes == []
        with pytest.raises(ValidationError, match="commit.types must not be empty"):
            CommitConfig(types=[], scopes=["web"])

    def test_capitalized_scope_is_still_rejected(self) -> None:
        with pytest.raises(ValidationError, match="commit.scopes"):
            CommitConfig(types=["feat"], scopes=["Web"])


class TestProjectRegistryUnreadable:
    """A registry that exists but cannot be read is never replaced by a rewrite."""

    @pytest.fixture
    def unreadable_registry(self) -> Path:
        from sova.config import registry

        registry._REGISTRY_DIR.mkdir(parents=True, exist_ok=True)
        registry._REGISTRY_FILE.write_bytes(b'{"alpha": "/somewhere\xff"}')
        return registry._REGISTRY_FILE

    def test_lookups_treat_it_as_empty(self, unreadable_registry: Path) -> None:
        from sova.config import registry

        assert registry.list_projects() == {}
        assert registry.has_projects() is False

    def test_unregister_refuses_and_keeps_the_file(self, unreadable_registry: Path) -> None:
        from sova.config import registry

        original = unreadable_registry.read_bytes()
        with pytest.raises(RuntimeError, match="unreadable or malformed"):
            registry.unregister_project("alpha")
        assert unreadable_registry.read_bytes() == original

    def test_the_error_is_still_a_runtime_error(self) -> None:
        from sova.config import registry

        assert issubclass(registry.RegistryUnreadableError, RuntimeError)

    def test_a_failed_save_leaves_the_previous_registry_readable(self, tmp_path: Path) -> None:
        """The refusal above turns a truncated registry into a standing failure, so a save must not truncate."""
        from unittest.mock import patch

        from sova.config import registry

        first = tmp_path / "first"
        first.mkdir()
        second = tmp_path / "second"
        second.mkdir()
        registry.register_project(first)
        before = registry._REGISTRY_FILE.read_bytes()

        with patch("sova.utils.files.os.replace", side_effect=OSError("disk gone")):
            with pytest.raises(OSError, match="disk gone"):
                registry.register_project(second)

        assert registry._REGISTRY_FILE.read_bytes() == before
        assert list(registry.list_projects()) == ["first"]
        assert list(registry._REGISTRY_DIR.glob(".projects.json.*.tmp")) == []
