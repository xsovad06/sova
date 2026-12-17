"""Tests for SOVA configuration loading."""

from __future__ import annotations

import json
import re
import typing
from decimal import Decimal
from pathlib import Path

import pytest
from click.testing import Result
from pydantic import BaseModel, ValidationError
from structlog.testing import capture_logs

from sova.config.loader import load_config
from sova.config.models import (
    AgentConfig,
    AtlassianMCPConfig,
    CIConfig,
    CommitConfig,
    ConfidenceConfig,
    PipelineConfig,
    PipelineDefinitions,
    ProjectConfig,
    ReviewConfig,
    RolesConfig,
    TaskSourceConfig,
    TriageConfig,
    ValidateConfig,
    WatchConfig,
    WorktreeConfig,
)

pytestmark = pytest.mark.usefixtures("migrated_db_from_template")


def test_default_config() -> None:
    """Default config has sensible values."""
    cfg = ProjectConfig()
    assert cfg.base_branch == "main"
    assert cfg.task_source.type == "github"
    assert cfg.agent.model == "claude-opus-5-5"
    assert cfg.roles.developer_runtime_model == ""
    assert cfg.agent.fallback_models == []
    assert cfg.agent.max_budget == Decimal("10.00")
    assert cfg.agent.step_timeout == 1800
    assert cfg.review.enabled is True
    assert cfg.review.revise_severity == 3
    assert cfg.review.block_severity == 7
    assert cfg.commit.format == "conventional"
    assert cfg.roles.default == "developer"
    assert cfg.pipeline.auto_handoff is True
    assert cfg.pipeline.auto_address_review is True
    assert cfg.triage.auto_label is True
    assert cfg.triage.min_confidence == 0.7
    assert cfg.monitoring.enabled is True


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


def test_pipeline_definitions_override_from_toml(tmp_path: Path) -> None:
    """Users can override step pipelines via [pipelines] in sova.toml."""
    toml_content = """
[pipelines]
developer = ["sync", "assess", "develop", "commit", "push"]
researcher = []
"""
    toml_file = tmp_path / "sova.toml"
    toml_file.write_text(toml_content)

    cfg = load_config(tmp_path)
    assert cfg.pipelines.developer == ["sync", "assess", "develop", "commit", "push"]
    # Empty override falls back to the default at build time, not at load time.
    assert cfg.pipelines.researcher == []


def test_load_from_toml(tmp_path: Path) -> None:
    """Load config from a TOML file."""
    toml_content = """
[project]
github_repo = "user/repo"
github_user = "testuser"
base_branch = "develop"
test_cmd = "pytest"

[agent]
model = "sonnet"
max_budget = 5.00

[task_source]
type = "github"

[review]
enabled = false
revise_severity = 4
block_severity = 8

[triage]
min_confidence = 0.8

[roles]
default = "researcher"

[roles.nicknames]
reviewer = "Koda"
"""
    toml_file = tmp_path / "sova.toml"
    toml_file.write_text(toml_content)

    cfg = load_config(tmp_path)
    assert cfg.github_repo == "user/repo"
    assert cfg.github_user == "testuser"
    assert cfg.base_branch == "develop"
    assert cfg.test_cmd == "pytest"
    assert cfg.agent.model == "sonnet"
    assert cfg.agent.max_budget == Decimal("5")
    assert cfg.task_source.type == "github"
    assert cfg.review.enabled is False
    assert cfg.review.revise_severity == 4
    assert cfg.review.block_severity == 8
    assert cfg.triage.min_confidence == 0.8
    assert cfg.roles.default == "researcher"
    assert cfg.roles.nicknames == {"reviewer": "Koda"}


def test_confidence_config_from_toml(tmp_path: Path) -> None:
    """ConfidenceConfig loads from the [confidence] TOML section."""
    toml_content = """
[confidence]
enabled = true
gate_enabled = true
auto_merge_threshold = 85
review_threshold = 65
critical_threshold = 45
model = "haiku"
max_budget_usd = 0.10
"""
    toml_file = tmp_path / "sova.toml"
    toml_file.write_text(toml_content)

    cfg = load_config(tmp_path)
    assert cfg.confidence.enabled is True
    assert cfg.confidence.gate_enabled is True
    assert cfg.confidence.auto_merge_threshold == 85
    assert cfg.confidence.review_threshold == 65
    assert cfg.confidence.critical_threshold == 45
    assert cfg.confidence.model == "haiku"
    assert cfg.confidence.max_budget_usd == Decimal("0.10")


def test_confidence_env_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SOVA_CONFIDENCE_* env vars override TOML confidence settings."""
    toml_file = tmp_path / "sova.toml"
    toml_file.write_text("[confidence]\nenabled = true\ngate_enabled = true\n")
    monkeypatch.setenv("SOVA_CONFIDENCE_GATE_ENABLED", "false")

    cfg = load_config(tmp_path)
    assert cfg.confidence.enabled is True
    assert cfg.confidence.gate_enabled is False


def test_notification_config_defaults() -> None:
    """NotificationConfig has correct defaults."""
    from sova.config.models import NotificationConfig

    cfg = NotificationConfig()
    assert cfg.desktop is False
    assert cfg.slack_webhook_url == ""
    assert cfg.email_enabled is False
    assert cfg.email_to == ""
    assert cfg.email_from == ""
    assert cfg.email_smtp_host == ""
    assert cfg.email_smtp_port == 587
    assert cfg.email_smtp_starttls is True
    assert cfg.email_smtp_user == ""
    assert cfg.email_smtp_password == ""
    assert cfg.webhook_url == ""
    assert cfg.webhook_headers == ""


def test_notification_config_from_toml(tmp_path: Path) -> None:
    """NotificationConfig loads email and webhook settings from TOML."""
    toml_content = """
[notification]
desktop = false
email_enabled = true
email_to = "dev@example.com"
email_from = "sova@example.com"
email_smtp_host = "smtp.example.com"
email_smtp_port = 465
email_smtp_starttls = false
webhook_url = "https://hooks.example.com/sova"
webhook_headers = '{"Authorization": "Bearer token123"}'
"""
    toml_file = tmp_path / "sova.toml"
    toml_file.write_text(toml_content)

    cfg = load_config(tmp_path)
    assert cfg.notification.desktop is False
    assert cfg.notification.email_enabled is True
    assert cfg.notification.email_to == "dev@example.com"
    assert cfg.notification.email_from == "sova@example.com"
    assert cfg.notification.email_smtp_host == "smtp.example.com"
    assert cfg.notification.email_smtp_port == 465
    assert cfg.notification.email_smtp_starttls is False
    assert cfg.notification.webhook_url == "https://hooks.example.com/sova"
    assert cfg.notification.webhook_headers == '{"Authorization": "Bearer token123"}'


def test_server_config_log_rotation_defaults() -> None:
    """ServerConfig has correct log rotation defaults."""
    from sova.config.models import ServerConfig

    cfg = ServerConfig()
    assert cfg.log_max_bytes == 10_485_760  # 10 MB
    assert cfg.log_backup_count == 5


def test_server_config_from_toml(tmp_path: Path) -> None:
    """ServerConfig loads log rotation settings from TOML."""
    toml_content = """
[server]
host = "0.0.0.0"
port = 9000
log_max_bytes = 5242880
log_backup_count = 3
"""
    toml_file = tmp_path / "sova.toml"
    toml_file.write_text(toml_content)

    cfg = load_config(tmp_path)
    assert cfg.server.host == "0.0.0.0"
    assert cfg.server.port == 9000
    assert cfg.server.log_max_bytes == 5_242_880
    assert cfg.server.log_backup_count == 3


def test_fallback_models_loaded_from_toml(tmp_path: Path) -> None:
    """fallback_models list is loaded from [agent] section."""
    toml_content = """
[project]
github_repo = "user/repo"

[agent]
model = "opus"
fallback_models = ["sonnet", "haiku"]
"""
    (tmp_path / "sova.toml").write_text(toml_content)
    cfg = load_config(tmp_path)
    assert cfg.agent.fallback_models == ["sonnet", "haiku"]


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


def test_check_cmd_defaults_to_empty(tmp_path: Path) -> None:
    """check_cmd defaults to empty string when not specified."""
    toml_content = """
github_repo = "user/repo"
test_cmd = "pytest"
lint_cmd = "ruff check ."
"""
    (tmp_path / "sova.toml").write_text(toml_content)
    cfg = load_config(tmp_path)
    assert cfg.check_cmd == ""


def test_migrate_deprecated_no_ai_coauthor(tmp_path: Path) -> None:
    """Old no_ai_coauthor=true is migrated to ai_coauthor=false."""
    toml_content = """
[project]
github_repo = "user/repo"

[commit]
no_ai_coauthor = true
"""
    (tmp_path / "sova.toml").write_text(toml_content)
    cfg = load_config(tmp_path)
    assert cfg.commit.ai_coauthor is False


def test_migrate_deprecated_no_ai_coauthor_false(tmp_path: Path) -> None:
    """Old no_ai_coauthor=false is migrated to ai_coauthor=true."""
    toml_content = """
[project]
github_repo = "user/repo"

[commit]
no_ai_coauthor = false
"""
    (tmp_path / "sova.toml").write_text(toml_content)
    cfg = load_config(tmp_path)
    assert cfg.commit.ai_coauthor is True


def test_migrate_no_clobber_new_key(tmp_path: Path) -> None:
    """If both old and new keys exist, new key wins (no migration)."""
    toml_content = """
[project]
github_repo = "user/repo"

[commit]
no_ai_coauthor = true
ai_coauthor = true
"""
    (tmp_path / "sova.toml").write_text(toml_content)
    cfg = load_config(tmp_path)
    assert cfg.commit.ai_coauthor is True


def test_pipeline_section_loaded_from_toml(tmp_path: Path) -> None:
    """Pipeline config is loaded from [pipeline] section in sova.toml."""
    toml_content = """
[project]
github_repo = "user/repo"

[pipeline]
auto_handoff = false
auto_address_review = false
"""
    toml_file = tmp_path / "sova.toml"
    toml_file.write_text(toml_content)

    cfg = load_config(tmp_path)
    assert cfg.pipeline.auto_handoff is False
    assert cfg.pipeline.auto_address_review is False


def test_notification_section_loaded_from_toml(tmp_path: Path) -> None:
    """Notification config is loaded from [notification] section in sova.toml."""
    toml_content = """
[project]
github_repo = "user/repo"

[notification]
desktop = true
slack_webhook_url = "https://hooks.slack.com/services/xxx"
"""
    toml_file = tmp_path / "sova.toml"
    toml_file.write_text(toml_content)

    cfg = load_config(tmp_path)
    assert cfg.notification.desktop is True
    assert cfg.notification.slack_webhook_url == "https://hooks.slack.com/services/xxx"


def test_notification_defaults_when_missing(tmp_path: Path) -> None:
    """Without [notification] section, defaults are used."""
    toml_content = """
[project]
github_repo = "user/repo"
"""
    toml_file = tmp_path / "sova.toml"
    toml_file.write_text(toml_content)

    cfg = load_config(tmp_path)
    assert cfg.notification.desktop is False
    assert cfg.notification.slack_webhook_url == ""


def test_sensitive_fields_hidden_from_repr() -> None:
    """Sensitive config fields must not appear in repr() output."""
    from sova.config.models import MCPConfig, NotificationConfig, TaskSourceConfig

    ts = TaskSourceConfig(jira_api_token="secret-jira-token")
    assert "secret-jira-token" not in repr(ts)

    nc = NotificationConfig(
        slack_webhook_url="https://hooks.slack.com/secret", webhook_url="https://hooks.example/t0k3n"
    )
    assert "https://hooks.slack.com/secret" not in repr(nc)
    assert "https://hooks.example/t0k3n" not in repr(nc)
    assert "desktop" in repr(nc)

    assert "mcp-signing-secret" not in repr(MCPConfig(token_secret="mcp-signing-secret"))


def test_dashboard_section_loaded_from_toml(tmp_path: Path) -> None:
    """Dashboard config is loaded from [dashboard] section in sova.toml."""
    toml_content = """
[project]
github_repo = "user/repo"

[dashboard]
confirm_model = "always"
"""
    toml_file = tmp_path / "sova.toml"
    toml_file.write_text(toml_content)

    cfg = load_config(tmp_path)
    assert cfg.dashboard.confirm_model == "always"


def test_dashboard_defaults_when_missing(tmp_path: Path) -> None:
    """Without [dashboard] section, defaults are used."""
    toml_content = """
[project]
github_repo = "user/repo"
"""
    toml_file = tmp_path / "sova.toml"
    toml_file.write_text(toml_content)

    cfg = load_config(tmp_path)
    assert cfg.dashboard.confirm_model == "complex_only"


def test_dashboard_rejects_invalid_confirm_model(tmp_path: Path) -> None:
    """Invalid confirm_model value is rejected by Literal validation."""
    from sova.config.models import DashboardConfig

    with pytest.raises(ValidationError):
        DashboardConfig(confirm_model="invalid_mode")


@pytest.mark.parametrize("value", [[0], [-4], ["12"], [True], "12"])
def test_dashboard_hidden_issues_rejects_anything_but_positive_ints(value: object) -> None:
    from sova.config.models import DashboardConfig

    with pytest.raises(ValidationError):
        DashboardConfig(hidden_issues=value)


def test_dashboard_hidden_issues_accepts_positive_ints() -> None:
    from sova.config.models import DashboardConfig

    assert DashboardConfig(hidden_issues=[3, 12]).hidden_issues == [3, 12]


def test_dashboard_confirm_model_default() -> None:
    """Default confirm_model is 'complex_only'."""
    from sova.config.models import DashboardConfig

    cfg = DashboardConfig()
    assert cfg.confirm_model == "complex_only"


def test_dashboard_confirm_model_from_toml(tmp_path: Path) -> None:
    """confirm_model is loaded from sova.toml [dashboard] section."""
    toml_content = """
[dashboard]
confirm_model = "always"
"""
    toml_file = tmp_path / "sova.toml"
    toml_file.write_text(toml_content)

    cfg = load_config(tmp_path)
    assert cfg.dashboard.confirm_model == "always"


def test_dashboard_confirm_model_never(tmp_path: Path) -> None:
    """confirm_model accepts 'never' value."""
    toml_content = """
[dashboard]
confirm_model = "never"
"""
    toml_file = tmp_path / "sova.toml"
    toml_file.write_text(toml_content)

    cfg = load_config(tmp_path)
    assert cfg.dashboard.confirm_model == "never"


def test_dashboard_confirm_model_rejects_invalid() -> None:
    """Invalid confirm_model value is rejected."""
    from sova.config.models import DashboardConfig

    with pytest.raises(ValidationError):
        DashboardConfig(confirm_model="sometimes")


def test_legacy_conf_ignored_without_toml(tmp_path: Path) -> None:
    """Legacy .conf files are no longer loaded; defaults are returned instead."""
    conf_dir = tmp_path / ".claude" / "scripts"
    conf_dir.mkdir(parents=True)
    conf_file = conf_dir / "old-config.conf"
    conf_file.write_text('GITHUB_REPO="owner/myproject"\n')

    cfg = load_config(tmp_path)
    # Should NOT load legacy config: returns defaults
    assert cfg.github_repo == ""
    assert cfg.base_branch == "main"


def test_load_nonexistent_dir_returns_defaults(tmp_path: Path) -> None:
    """Loading from a directory without config files returns defaults."""
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    cfg = load_config(empty_dir)
    assert cfg.base_branch == "main"
    assert cfg.task_source.type == "github"


def test_llm_config_rejects_unknown_provider() -> None:
    """Invalid llm.provider value is rejected by Literal validation."""
    from sova.config.models import LLMConfig

    with pytest.raises(ValidationError):
        LLMConfig(provider="not-a-real-provider")


@pytest.mark.parametrize(
    ("provider_type", "model"),
    [
        ("openai", "gpt-5"),
        ("ollama", "ollama/llama3.1"),
        ("vertex", "vertex_ai/gemini-2.5-pro"),
    ],
)
def test_llm_config_accepts_new_vendor_providers(provider_type: str, model: str) -> None:
    """openai/ollama/vertex are accepted provider values given an explicit model."""
    from sova.config.models import LLMConfig

    cfg = LLMConfig(provider=provider_type, model=model)
    assert cfg.provider == provider_type
    assert cfg.model == model


def test_load_config_invalid_llm_provider_raises_runtime_error(tmp_path: Path) -> None:
    """A bad llm.provider value raises a readable RuntimeError, not a raw ValidationError."""
    toml_content = """
[llm]
provider = "not-a-real-provider"
"""
    (tmp_path / "sova.toml").write_text(toml_content)

    with pytest.raises(RuntimeError, match="llm.provider") as exc_info:
        load_config(tmp_path)
    assert not isinstance(exc_info.value, ValidationError)


def test_llm_provider_settings_meta_matches_literal() -> None:
    """settings_meta's llm.provider options must list every Literal value.

    options is hand-maintained (not derived from the Pydantic Literal via
    introspection), so a new provider type is valid config but invisible in
    the dashboard settings UI dropdown unless both are updated together.
    """
    from typing import get_args

    from sova.config.models import LLMConfig
    from sova.config.settings_meta import get_meta

    meta = get_meta("llm.provider")
    assert meta is not None
    literal_values = get_args(LLMConfig.model_fields["provider"].annotation)
    assert set(meta.options or ()) == set(literal_values)


def test_agent_runtime_accepts_codex() -> None:
    """agent.runtime = "codex" is a valid Literal value."""
    from sova.config.models import AgentConfig

    cfg = AgentConfig(runtime="codex")
    assert cfg.runtime == "codex"


def test_load_config_invalid_agent_runtime_raises_runtime_error(tmp_path: Path) -> None:
    """A stale/bad agent.runtime value raises a readable RuntimeError, not a raw ValidationError."""
    toml_content = """
[agent]
runtime = "codex-cli"
"""
    (tmp_path / "sova.toml").write_text(toml_content)

    with pytest.raises(RuntimeError, match="agent.runtime") as exc_info:
        load_config(tmp_path)
    assert not isinstance(exc_info.value, ValidationError)


def test_codex_config_defaults() -> None:
    from sova.config.models import CodexConfig

    cfg = CodexConfig()
    assert cfg.model == ""
    assert cfg.sandbox == "workspace-write"
    assert cfg.allow_unenforced_budget is False
    assert cfg.billing_mode == "unknown"


def test_codex_config_every_field_has_settings_metadata() -> None:
    from sova.config.models import CodexConfig
    from sova.config.settings_meta import get_meta

    for field_name in CodexConfig.model_fields:
        assert get_meta(f"codex.{field_name}") is not None, field_name


def test_codex_config_select_field_options_match_their_literal() -> None:
    """A select-typed codex.* SettingMeta's options must agree with its field's Literal.

    Without this, adding or renaming a mode in CodexConfig (sandbox, billing_mode)
    leaves the dashboard offering a value the config rejects, or hiding a valid
    one, with nothing to catch the drift (the sibling agent.runtime field already
    has this guard: test_runtime_literal_matches_registry_and_settings_meta).
    """
    from typing import get_args

    from sova.config.models import CodexConfig
    from sova.config.settings_meta import get_meta

    for field_name, field in CodexConfig.model_fields.items():
        meta = get_meta(f"codex.{field_name}")
        assert meta is not None, field_name
        if meta.value_type != "select":
            continue
        literal_values = set(get_args(field.annotation))
        assert literal_values, field_name
        assert set(meta.options) == literal_values, field_name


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


def test_codex_section_loaded_from_toml(tmp_path: Path) -> None:
    toml_content = """
[codex]
model = "gpt-5-codex"
sandbox = "read-only"
"""
    (tmp_path / "sova.toml").write_text(toml_content)

    cfg = load_config(tmp_path)
    assert cfg.codex.model == "gpt-5-codex"
    assert cfg.codex.sandbox == "read-only"


def test_codex_section_present_without_codex_runtime_is_inert(tmp_path: Path) -> None:
    """A [codex] section loads and validates even when agent.runtime stays claude-code."""
    toml_content = """
[agent]
runtime = "claude-code"

[codex]
model = "gpt-5-codex"
"""
    (tmp_path / "sova.toml").write_text(toml_content)

    cfg = load_config(tmp_path)
    assert cfg.agent.runtime == "claude-code"
    assert cfg.codex.model == "gpt-5-codex"


_REMOVED_KNOWLEDGE_KEYS = {
    "shared_knowledge_dir": "~/elsewhere",
    "shared_knowledge_categories": ["review_pattern"],
    "ignored_shared_hashes": ["abc"],
    "knowledge": {"max_context_tokens": 500},
}


def test_removed_knowledge_keys_are_ignored_in_a_loaded_dict() -> None:
    """A stored or sova.toml value for a removed knowledge key must not fail the load."""
    cfg = ProjectConfig(github_repo="user/repo", **_REMOVED_KNOWLEDGE_KEYS)

    assert cfg.github_repo == "user/repo"
    assert not any(hasattr(cfg, key) for key in _REMOVED_KNOWLEDGE_KEYS)


def test_removed_knowledge_keys_are_ignored_as_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SOVA_SHARED_KNOWLEDGE_DIR", "~/elsewhere")
    monkeypatch.setenv("SOVA_KNOWLEDGE_MAX_CONTEXT_TOKENS", "500")

    assert ProjectConfig(github_repo="user/repo").github_repo == "user/repo"


# Project Registry Tests --------------------------------------------------


class TestProjectRegistry:
    """Tests for sova.config.registry."""

    def test_register_and_list(self, tmp_path: Path, monkeypatch: object) -> None:
        from sova.config import registry

        reg_file = tmp_path / "projects.json"
        monkeypatch.setattr(registry, "_REGISTRY_FILE", reg_file)
        monkeypatch.setattr(registry, "_REGISTRY_DIR", tmp_path)

        project = tmp_path / "my-project"
        project.mkdir()

        slug = registry.register_project(project)
        assert slug == "my-project"

        projects = registry.list_projects()
        assert "my-project" in projects
        assert projects["my-project"] == str(project)

    def test_get_project_path(self, tmp_path: Path, monkeypatch: object) -> None:
        from sova.config import registry

        reg_file = tmp_path / "projects.json"
        monkeypatch.setattr(registry, "_REGISTRY_FILE", reg_file)
        monkeypatch.setattr(registry, "_REGISTRY_DIR", tmp_path)

        project = tmp_path / "proj"
        project.mkdir()
        registry.register_project(project, slug="test")

        result = registry.get_project_path("test")
        assert result == project

        assert registry.get_project_path("nonexistent") is None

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

    def test_concurrent_registrations_all_survive(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Overlapping registrations (the dashboard runs one in a worker thread) must not drop an entry."""
        import threading
        import time

        from sova.config import registry

        monkeypatch.setattr(registry, "_REGISTRY_FILE", tmp_path / "projects.json")
        monkeypatch.setattr(registry, "_REGISTRY_DIR", tmp_path)
        real_save = registry._save_entries

        def slow_save(entries: dict) -> None:
            time.sleep(0.02)  # widen the window between the load and this save
            real_save(entries)

        monkeypatch.setattr(registry, "_save_entries", slow_save)
        projects = []
        for i in range(6):
            project = tmp_path / f"proj-{i}"
            project.mkdir()
            projects.append(project)
        threads = [threading.Thread(target=registry.register_project, args=(p, p.name)) for p in projects]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert sorted(registry.list_projects()) == sorted(p.name for p in projects)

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

    def test_custom_slug(self, tmp_path: Path, monkeypatch: object) -> None:
        from sova.config import registry

        reg_file = tmp_path / "projects.json"
        monkeypatch.setattr(registry, "_REGISTRY_FILE", reg_file)
        monkeypatch.setattr(registry, "_REGISTRY_DIR", tmp_path)

        project = tmp_path / "my-project"
        project.mkdir()

        slug = registry.register_project(project, slug="custom")
        assert slug == "custom"

    def test_has_projects(self, tmp_path: Path, monkeypatch: object) -> None:
        from sova.config import registry

        reg_file = tmp_path / "projects.json"
        monkeypatch.setattr(registry, "_REGISTRY_FILE", reg_file)
        monkeypatch.setattr(registry, "_REGISTRY_DIR", tmp_path)

        assert registry.has_projects() is False

        project = tmp_path / "proj"
        project.mkdir()
        registry.register_project(project)
        assert registry.has_projects() is True

    def test_slugify(self) -> None:
        from sova.config.registry import _slugify

        assert _slugify("My Project") == "my-project"
        assert _slugify("hello_world") == "hello-world"
        assert _slugify("--test--") == "test"
        assert _slugify("") == "project"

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

    def test_register_nonexistent_raises(self, tmp_path: Path, monkeypatch: object) -> None:
        from sova.config import registry

        reg_file = tmp_path / "projects.json"
        monkeypatch.setattr(registry, "_REGISTRY_FILE", reg_file)
        monkeypatch.setattr(registry, "_REGISTRY_DIR", tmp_path)

        import pytest

        with pytest.raises(ValueError, match="Not a directory"):
            registry.register_project(tmp_path / "nonexistent")

    def test_validate_slug_rejects_invalid(self) -> None:
        import pytest

        from sova.config.registry import _validate_slug

        assert _validate_slug("my-project") == "my-project"
        assert _validate_slug("proj123") == "proj123"
        assert _validate_slug("../../../etc") == "etc"
        with pytest.raises(ValueError, match="Invalid slug"):
            _validate_slug("!!!@@@")

    def test_validate_slug_normalizes(self) -> None:
        from sova.config.registry import _validate_slug

        assert _validate_slug("My-Project") == "my-project"

    def test_get_project_path_sanitizes_traversal(self, tmp_path: Path, monkeypatch: object) -> None:
        from sova.config import registry

        reg_file = tmp_path / "projects.json"
        monkeypatch.setattr(registry, "_REGISTRY_FILE", reg_file)
        monkeypatch.setattr(registry, "_REGISTRY_DIR", tmp_path)

        assert registry.get_project_path("../../../etc") is None

    def test_register_sanitizes_traversal_slug(self, tmp_path: Path, monkeypatch: object) -> None:
        from sova.config import registry

        reg_file = tmp_path / "projects.json"
        monkeypatch.setattr(registry, "_REGISTRY_FILE", reg_file)
        monkeypatch.setattr(registry, "_REGISTRY_DIR", tmp_path)

        project = tmp_path / "proj"
        project.mkdir()

        slug = registry.register_project(project, slug="../../bad")
        assert slug == "bad"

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

    def test_get_project_path_returns_none_for_invalid_slug(self, tmp_path: Path, monkeypatch: object) -> None:
        from sova.config import registry

        reg_file = tmp_path / "projects.json"
        monkeypatch.setattr(registry, "_REGISTRY_FILE", reg_file)
        monkeypatch.setattr(registry, "_REGISTRY_DIR", tmp_path)

        assert registry.get_project_path("!!!@@@") is None

    def test_get_project_path_rejects_traversal_alias(self, tmp_path: Path, monkeypatch: object) -> None:
        from sova.config import registry

        reg_file = tmp_path / "projects.json"
        monkeypatch.setattr(registry, "_REGISTRY_FILE", reg_file)
        monkeypatch.setattr(registry, "_REGISTRY_DIR", tmp_path)

        project = tmp_path / "foo"
        project.mkdir()
        registry.register_project(project, slug="foo")
        assert registry.get_project_path("../../foo") is None

    def test_get_project_path_returns_none_for_deleted_dir(self, tmp_path: Path, monkeypatch: object) -> None:
        from sova.config import registry

        reg_file = tmp_path / "projects.json"
        monkeypatch.setattr(registry, "_REGISTRY_FILE", reg_file)
        monkeypatch.setattr(registry, "_REGISTRY_DIR", tmp_path)

        project = tmp_path / "proj"
        project.mkdir()
        slug = registry.register_project(project)
        project.rmdir()
        assert registry.get_project_path(slug) is None

    def test_validate_project_path_rejects_file(self, tmp_path: Path) -> None:
        from sova.config.registry import _validate_project_path

        f = tmp_path / "file.txt"
        f.write_text("data")
        with pytest.raises(ValueError, match="Not a directory"):
            _validate_project_path(f)

    def test_validate_project_path_resolves_symlinks(self, tmp_path: Path) -> None:
        from sova.config.registry import _validate_project_path

        real = tmp_path / "real"
        real.mkdir()
        link = tmp_path / "real-link"
        link.symlink_to(real, target_is_directory=True)
        result = _validate_project_path(link)
        assert result == real.resolve()


class TestHomeConfigIsolation:
    """Regression test for the ``_isolate_home_config`` autouse fixture (issue #1184).

    Every other test in the suite already runs under that fixture, so the
    no-project DB fallback and the project registry can never be observed
    resolving under the real ``~/.config/sova`` from inside a normal test. This
    class asserts the redirection directly: both call sites must resolve under
    the fixture's fake home, not under the real one, so a future refactor of
    the fixture can't silently stop covering one of them.
    """

    def test_database_url_fallback_resolves_under_fake_home(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import os

        from sova.db.session import _get_database_url

        monkeypatch.delenv("SOVA_DATABASE_URL", raising=False)
        real_home = os.path.expanduser("~")

        url = _get_database_url(None)

        assert str(Path.home()) in url
        assert real_home not in url

    def test_registry_resolves_under_fake_home(self) -> None:
        import os

        from sova.config import registry

        real_home = os.path.expanduser("~")

        assert registry._REGISTRY_DIR.is_relative_to(Path.home())
        assert registry._REGISTRY_FILE.is_relative_to(Path.home())
        assert not str(registry._REGISTRY_DIR).startswith(real_home)


class TestFieldConstraints:
    """Pydantic Field constraints reject invalid numeric values."""

    @pytest.mark.parametrize(
        "model_cls, field, invalid_value",
        [
            (AgentConfig, "max_budget", Decimal("-1")),
            (AgentConfig, "max_budget", Decimal("0")),
            (AgentConfig, "step_timeout", 0),
            (AgentConfig, "step_timeout", -1),
            (ReviewConfig, "revise_severity", 0),
            (ReviewConfig, "revise_severity", 11),
            (ReviewConfig, "block_severity", 0),
            (ReviewConfig, "block_severity", 11),
            (CIConfig, "poll_interval", 0),
            (CIConfig, "poll_interval", -60),
            (CIConfig, "max_wait", 0),
            (CIConfig, "max_wait", -1),
            (CIConfig, "no_checks_grace_period", -1),
            (WatchConfig, "interval_active", 0),
            (WatchConfig, "interval_active", -1),
            (WatchConfig, "interval_idle", 0),
            (WatchConfig, "interval_idle", -300),
            (WatchConfig, "veto_seconds", 0),
            (WatchConfig, "veto_seconds", -5),
            (TriageConfig, "min_confidence", -0.1),
            (TriageConfig, "min_confidence", 1.5),
        ],
        ids=[
            "agent-max_budget-negative",
            "agent-max_budget-zero",
            "agent-step_timeout-zero",
            "agent-step_timeout-negative",
            "review-revise_severity-below-range",
            "review-revise_severity-above-range",
            "review-block_severity-below-range",
            "review-block_severity-above-range",
            "ci-poll_interval-zero",
            "ci-poll_interval-negative",
            "ci-max_wait-zero",
            "ci-max_wait-negative",
            "ci-no_checks_grace_period-negative",
            "watch-interval_active-zero",
            "watch-interval_active-negative",
            "watch-interval_idle-zero",
            "watch-interval_idle-negative",
            "watch-veto_seconds-zero",
            "watch-veto_seconds-negative",
            "triage-min_confidence-negative",
            "triage-min_confidence-above-one",
        ],
    )
    def test_rejects_invalid(self, model_cls: type, field: str, invalid_value: object) -> None:
        with pytest.raises(ValidationError):
            model_cls(**{field: invalid_value})

    def test_triage_min_confidence_boundary_zero(self) -> None:
        cfg = TriageConfig(min_confidence=0.0)
        assert cfg.min_confidence == 0.0

    def test_triage_min_confidence_boundary_one(self) -> None:
        cfg = TriageConfig(min_confidence=1.0)
        assert cfg.min_confidence == 1.0

    def test_review_revise_severity_above_block_severity_rejected(self) -> None:
        with pytest.raises(ValidationError):
            ReviewConfig(revise_severity=8, block_severity=7)

    def test_review_revise_severity_equal_block_severity_allowed(self) -> None:
        cfg = ReviewConfig(revise_severity=5, block_severity=5)
        assert cfg.revise_severity == 5
        assert cfg.block_severity == 5

    def test_review_revise_severity_below_block_severity_allowed(self) -> None:
        cfg = ReviewConfig(revise_severity=2, block_severity=9)
        assert cfg.revise_severity == 2
        assert cfg.block_severity == 9

    def test_review_repo_context_agent_defaults_off(self) -> None:
        assert ReviewConfig().repo_context_agent is False

    def test_review_repo_context_agent_env_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("SOVA_REVIEW_REPO_CONTEXT_AGENT", "true")
        assert ReviewConfig().repo_context_agent is True

    def test_review_repo_context_timeout_default(self) -> None:
        assert ReviewConfig().repo_context_timeout == 120.0

    def test_review_repo_context_timeout_env_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("SOVA_REVIEW_REPO_CONTEXT_TIMEOUT", "30")
        assert ReviewConfig().repo_context_timeout == 30.0

    def test_review_repo_context_max_chars_default(self) -> None:
        assert ReviewConfig().repo_context_max_chars == 8000

    def test_review_repo_context_max_chars_env_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("SOVA_REVIEW_REPO_CONTEXT_MAX_CHARS", "500")
        assert ReviewConfig().repo_context_max_chars == 500

    @pytest.mark.parametrize("bad_type", ["linear", "manual", "unknown"])
    def test_task_source_rejects_unsupported_type(self, bad_type: str) -> None:
        with pytest.raises(ValidationError):
            TaskSourceConfig(type=bad_type)

    def test_task_source_accepts_jira_type(self) -> None:
        cfg = TaskSourceConfig(type="jira")
        assert cfg.type == "jira"

    def test_defaults_still_accepted(self) -> None:
        """All constrained models accept their default values."""
        for model in (
            AgentConfig,
            ReviewConfig,
            CIConfig,
            ConfidenceConfig,
            WatchConfig,
            WorktreeConfig,
            TriageConfig,
            PipelineConfig,
        ):
            defaults = model()
            assert model.model_validate(defaults.model_dump()) == defaults


class TestConfidenceConfig:
    def test_defaults_are_advisory(self) -> None:
        cfg = ConfidenceConfig()
        assert cfg.enabled is False
        assert cfg.gate_enabled is False
        assert cfg.critical_threshold <= cfg.review_threshold <= cfg.auto_merge_threshold

    def test_rejects_out_of_order_thresholds(self) -> None:
        with pytest.raises(ValidationError, match="thresholds must satisfy"):
            ConfidenceConfig(critical_threshold=70, review_threshold=60, auto_merge_threshold=80)

    def test_rejects_gate_enabled_without_enabled(self) -> None:
        with pytest.raises(ValidationError, match="gating requires confidence scoring"):
            ConfidenceConfig(enabled=False, gate_enabled=True)

    def test_accepts_gate_enabled_with_enabled(self) -> None:
        cfg = ConfidenceConfig(enabled=True, gate_enabled=True)
        assert cfg.enabled is True
        assert cfg.gate_enabled is True

    def test_accepts_equal_thresholds(self) -> None:
        cfg = ConfidenceConfig(critical_threshold=50, review_threshold=50, auto_merge_threshold=50)
        assert cfg.critical_threshold == cfg.review_threshold == cfg.auto_merge_threshold == 50

    def test_project_config_nests_confidence_section(self) -> None:
        config = ProjectConfig(confidence={"enabled": True, "auto_merge_threshold": 90})
        assert config.confidence.enabled is True
        assert config.confidence.auto_merge_threshold == 90


class TestJiraPriorityMappingConfig:
    def test_valid_mapping_accepted(self) -> None:
        cfg = TaskSourceConfig(type="jira", jira_priority_mapping={"P1 - Urgent": "critical", "Nice": " Low "})
        assert cfg.jira_priority_mapping == {"P1 - Urgent": "critical", "Nice": " Low "}

    def test_invalid_level_rejected(self) -> None:
        with pytest.raises(ValidationError, match="Invalid SOVA priority"):
            TaskSourceConfig(type="jira", jira_priority_mapping={"P1 - Urgent": "asap"})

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

    def test_empty_mapping_accepted(self) -> None:
        cfg = TaskSourceConfig(type="jira")
        assert cfg.jira_status_mapping == {}

    def test_all_valid_states_accepted(self) -> None:
        mapping = {
            "S1": "backlog",
            "S2": "triaged",
            "S3": "researched",
            "S4": "in_progress",
            "S5": "in_review",
            "S6": "done",
            "S7": "needs_spec",
            "S8": "human_only",
        }
        cfg = TaskSourceConfig(type="jira", jira_status_mapping=mapping)
        assert len(cfg.jira_status_mapping) == 8

    def test_mapping_loaded_from_toml(self, tmp_path: Path) -> None:
        toml_content = """
[project]
github_repo = "user/repo"

[task_source]
type = "jira"
jira_base_url = "https://test.atlassian.net"
jira_email = "test@example.com"
jira_api_token = "token"
jira_project_key = "TEST"
jira_status_mapping = { "ON_QA" = "done", "Selected for Development" = "triaged" }
"""
        (tmp_path / "sova.toml").write_text(toml_content)
        cfg = load_config(tmp_path)
        assert cfg.task_source.jira_status_mapping == {
            "ON_QA": "done",
            "Selected for Development": "triaged",
        }


class TestMemoryGuardConfig:
    def test_defaults(self) -> None:
        from sova.config.models import MemoryGuardConfig

        cfg = MemoryGuardConfig()
        assert cfg.enabled is True
        assert cfg.warn_threshold_gb == 3.0
        assert cfg.block_threshold_gb == 1.5

    def test_project_config_includes_memory_guard(self) -> None:
        cfg = ProjectConfig()
        assert cfg.memory_guard.enabled is True

    def test_toml_loading(self, tmp_path: Path) -> None:
        toml_content = """
[project]
github_repo = "user/repo"

[memory_guard]
enabled = false
warn_threshold_gb = 8.0
block_threshold_gb = 2.0
"""
        (tmp_path / "sova.toml").write_text(toml_content)
        cfg = load_config(tmp_path)
        assert cfg.memory_guard.enabled is False
        assert cfg.memory_guard.warn_threshold_gb == 8.0
        assert cfg.memory_guard.block_threshold_gb == 2.0

    def test_block_gte_warn_raises(self) -> None:
        from sova.config.models import MemoryGuardConfig

        with pytest.raises(ValueError, match="block_threshold_gb.*must be less than.*warn_threshold_gb"):
            MemoryGuardConfig(warn_threshold_gb=4.0, block_threshold_gb=4.0)

        with pytest.raises(ValueError, match="block_threshold_gb.*must be less than.*warn_threshold_gb"):
            MemoryGuardConfig(warn_threshold_gb=2.0, block_threshold_gb=5.0)


class TestFlattenConfigDict:
    def test_flat_keys(self) -> None:
        from sova.config.db_loader import _flatten_config_dict

        result = _flatten_config_dict({"github_repo": "a/b", "base_branch": "main"})
        assert result == {"github_repo": "a/b", "base_branch": "main"}

    def test_nested_keys(self) -> None:
        from sova.config.db_loader import _flatten_config_dict

        result = _flatten_config_dict({"task_source": {"type": "github"}, "agent": {"model": "opus"}})
        assert result == {"task_source.type": "github", "agent.model": "opus"}

    def test_mixed_keys(self) -> None:
        from sova.config.db_loader import _flatten_config_dict

        result = _flatten_config_dict({"github_repo": "a/b", "review": {"enabled": True, "revise_severity": 3}})
        assert result == {"github_repo": "a/b", "review.enabled": True, "review.revise_severity": 3}

    def test_empty_dict(self) -> None:
        from sova.config.db_loader import _flatten_config_dict

        result = _flatten_config_dict({})
        assert result == {}


class TestSaveConfigToDbSync:
    def test_save_and_load_roundtrip(self, tmp_path: Path) -> None:
        import asyncio

        from sova.config.db_loader import _save_config_to_db_sync, _try_load_from_db
        from sova.db.session import init_db

        asyncio.run(init_db(tmp_path))
        config = {
            "github_repo": "owner/repo",
            "base_branch": "main",
            "task_source": {"type": "github"},
            "agent": {"model": "opus", "max_budget": "10.00"},
        }
        _save_config_to_db_sync(tmp_path, config)
        loaded = _try_load_from_db(tmp_path)
        assert loaded is not None
        assert loaded["github_repo"] == "owner/repo"
        assert loaded["base_branch"] == "main"
        assert loaded["task_source"]["type"] == "github"
        assert loaded["agent"]["model"] == "opus"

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
    async def test_save_and_load(self) -> None:
        from sova.config.db_loader import save_config_to_db
        from sova.db.session import get_session

        async with await get_session() as session:
            async with session.begin():
                await save_config_to_db(
                    session,
                    {
                        "github_repo": "owner/repo",
                        "task_source": {"type": "jira"},
                    },
                )

        async with await get_session() as session:
            loaded = await _load_all_settings(session)
        assert loaded is not None
        assert loaded["github_repo"] == "owner/repo"
        assert loaded["task_source"]["type"] == "jira"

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
    def test_github_config(self) -> None:
        from sova.dashboard.services.setup_service import TomlConfig, generate_config_dict

        cfg = TomlConfig(github_repo="owner/repo", github_user="user1")
        result = generate_config_dict(cfg)
        assert result["github_repo"] == "owner/repo"
        assert result["github_user"] == "user1"
        assert result["task_source"] == {"type": "github"}
        assert result["commit"]["branch_naming"] == "conventional"
        assert result["commit"]["pr_title_format"] == "conventional"
        assert result["commit"]["ai_coauthor"] is True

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

    def test_branch_pr_fields_mapped_to_commit(self) -> None:
        from sova.dashboard.services.setup_service import TomlConfig, generate_config_dict

        cfg = TomlConfig(branch_naming="kebab", pr_title_format="plain", ai_coauthor=False)
        result = generate_config_dict(cfg)
        assert result["commit"]["branch_naming"] == "kebab"
        assert result["commit"]["pr_title_format"] == "plain"
        assert result["commit"]["ai_coauthor"] is False
        assert "branch" not in result
        assert "pr" not in result


class TestDefaultConfig:
    def test_returns_dict(self) -> None:
        from sova.cli.commands.project import _default_config

        result = _default_config()
        assert isinstance(result, dict)
        assert result["github_repo"] == ""
        assert result["base_branch"] == "main"
        assert result["task_source"]["type"] == "github"
        assert "model" not in result["agent"]

    def test_with_overrides(self) -> None:
        from sova.cli.commands.project import _default_config

        result = _default_config(repo="owner/repo", test_cmd="pytest", github_user="user1")
        assert result["github_repo"] == "owner/repo"
        assert result["test_cmd"] == "pytest"
        assert result["github_user"] == "user1"


class TestVerifyInstall:
    def test_no_config_anywhere(self, tmp_path: Path) -> None:
        from sova.cli.commands.project import _verify_install

        (tmp_path / ".claude" / "commands").mkdir(parents=True)
        (tmp_path / ".claude" / "commands" / "test.md").write_text("# test")
        (tmp_path / ".claude" / "agent-memory").mkdir(parents=True)
        problems, warnings = _verify_install(tmp_path)
        assert any("no configuration found" in p for p in problems)

    def test_db_config_only(self, tmp_path: Path) -> None:
        import asyncio

        from sova.cli.commands.project import _verify_install
        from sova.config.db_loader import _save_config_to_db_sync
        from sova.db.session import init_db

        asyncio.run(init_db(tmp_path))
        _save_config_to_db_sync(tmp_path, {"github_repo": "a/b"})
        (tmp_path / ".claude" / "commands").mkdir(parents=True, exist_ok=True)
        (tmp_path / ".claude" / "commands" / "test.md").write_text("# test")
        (tmp_path / ".claude" / "agent-memory").mkdir(parents=True, exist_ok=True)
        problems, warnings = _verify_install(tmp_path)
        assert not any("no configuration found" in p for p in problems)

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


def test_validate_config_from_toml(tmp_path: Path) -> None:
    """Load ValidateConfig from TOML with custom values."""
    toml_content = """
[validation]
fix_timeout = 240
max_fix_attempts = 3
hook_timeout = 150
"""
    toml_file = tmp_path / "sova.toml"
    toml_file.write_text(toml_content)

    cfg = load_config(tmp_path)
    assert cfg.validation.fix_timeout == 240
    assert cfg.validation.max_fix_attempts == 3
    assert cfg.validation.hook_timeout == 150


def test_validate_config_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """ValidateConfig can be overridden with env vars."""
    monkeypatch.setenv("SOVA_VALIDATE_FIX_TIMEOUT", "300")
    monkeypatch.setenv("SOVA_VALIDATE_MAX_FIX_ATTEMPTS", "5")
    monkeypatch.setenv("SOVA_VALIDATE_HOOK_TIMEOUT", "180")

    cfg = ValidateConfig()
    assert cfg.fix_timeout == 300
    assert cfg.max_fix_attempts == 5
    assert cfg.hook_timeout == 180


def test_feed_env_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SOVA_FEED_* env vars override TOML feed settings."""
    toml_file = tmp_path / "sova.toml"
    toml_file.write_text("[feed]\nretention_days = 30\n")
    monkeypatch.setenv("SOVA_FEED_RETENTION_DAYS", "7")

    cfg = load_config(tmp_path)
    assert cfg.feed.retention_days == 7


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

    def test_project_config_includes_section(self) -> None:
        assert ProjectConfig().network_guard.enabled is True

    def test_toml_section_is_read(self, tmp_path: Path) -> None:
        # The _NESTED_SECTIONS leg: without it a [network_guard] block in the
        # TOML is silently ignored and nothing raises.
        (tmp_path / "sova.toml").write_text("[network_guard]\nblock_spawns = false\nresume_window_minutes = 90\n")
        cfg = load_config(tmp_path)
        assert cfg.network_guard.block_spawns is False
        assert cfg.network_guard.resume_window_minutes == 90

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

    def test_every_field_has_settings_metadata(self) -> None:
        # Without a SettingMeta entry a field never appears in the dashboard
        # settings UI, which for this section would mean no way to turn off
        # spawn blocking from the one surface that shows the outage banner.
        from sova.config.models import NetworkGuardConfig
        from sova.config.settings_meta import get_meta

        for field_name in NetworkGuardConfig.model_fields:
            assert get_meta(f"network_guard.{field_name}") is not None, field_name


# Config fields that are read, but in a way the unread-field guard below cannot see, each with how it is read.
# Only that: a field nothing reads is deleted, never listed here.
_FIELDS_READ_WITHOUT_A_LITERAL_REFERENCE: dict[str, str] = {
    **{
        f"roles.{role}_fallback_models": "read by RolesConfig.fallback_models_for() through ROLE_FALLBACK_FIELDS"
        for role in ("triage", "researcher", "reviewer", "planner")
    },
    "ldap.allow_insecure": "read by LdapConfig's own validator in models.py, the only place it matters",
}

_DELETED_UNREAD_FIELDS = (
    "agent.skip_manual_test",
    "agent.auto_approve_fixes",
    "ci.flaky_checks",
    "watch.auto_select_issues",
    "worktree.ttl_done_days",
    "worktree.ttl_paused_days",
    "invariants_dir",
    "scanner_github_check",
    "slack_channel",
    # Written by the setup wizard's "Auto-link issues" box, read by nothing: SOVA always links with Closes #N.
    "commit.pr_auto_link_issues",
    # The feed history route takes its page size from its own `limit` query parameter (default 50).
    "feed.page_size",
)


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


@pytest.mark.usefixtures("_dispose_project_engines")
@pytest.mark.parametrize("key", _DELETED_UNREAD_FIELDS)
async def test_a_stored_row_for_a_deleted_field_loads_cleanly(tmp_path: Path, key: str) -> None:
    from sova.config.db_loader import save_setting
    from sova.config.loader import invalidate_config_cache
    from sova.config.settings_meta import get_meta
    from sova.db.session import get_session

    section, _, name = key.rpartition(".")
    model = type(getattr(ProjectConfig(), section)) if section else ProjectConfig
    assert name not in model.model_fields
    assert get_meta(key) is None

    async with await get_session(project_dir=tmp_path) as session, session.begin():
        await save_setting(session, key, True)
    invalidate_config_cache(tmp_path)
    with capture_logs() as logs:
        cfg = load_config(tmp_path)

    assert cfg.base_branch == "main"
    assert [entry for entry in logs if entry["log_level"] in ("error", "critical")] == []


@pytest.mark.parametrize("key", _DELETED_UNREAD_FIELDS)
def test_a_stale_sova_toml_key_for_a_deleted_field_loads_cleanly(tmp_path: Path, key: str) -> None:
    section, _, name = key.rpartition(".")
    table = f"[{section}]\n" if section else ""
    (tmp_path / "sova.toml").write_text(f'base_branch = "trunk"\n{table}{name} = true\n', encoding="utf-8")

    with capture_logs() as logs:
        cfg = load_config(tmp_path)

    assert cfg.base_branch == "trunk"
    assert [entry for entry in logs if entry["log_level"] in ("error", "critical")] == []


@pytest.mark.usefixtures("_dispose_project_engines")
@pytest.mark.parametrize("key", _DELETED_UNREAD_FIELDS)
def test_config_set_rejects_a_deleted_field_as_unknown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    """`sova config set` on a deleted key fails with the normal unknown-key error and writes no dead row."""
    from typer.testing import CliRunner

    from sova.cli.app import app
    from sova.config.db_loader import read_stored_settings

    # The CLI's own asyncio.run() would get a fresh, empty in-memory database, not the project's file.
    monkeypatch.delenv("SOVA_DATABASE_URL", raising=False)
    result = CliRunner().invoke(app, ["config", "set", key, "true", "--project", str(tmp_path)])

    assert result.exit_code == 1
    assert "Unknown setting" in result.output
    assert key not in (read_stored_settings(tmp_path) or {})


class TestAtlassianMCPConfig:
    def test_disabled_by_default(self) -> None:
        cfg = AtlassianMCPConfig()
        assert cfg.enabled is False
        assert cfg.read_only is True
        assert cfg.auth_type == "api_token"
        assert cfg.toolsets == ["default"]

    def test_project_config_includes_atlassian_sidecar(self) -> None:
        cfg = ProjectConfig()
        assert cfg.mcp.atlassian.enabled is False

    def test_invalid_auth_type_rejected(self) -> None:
        with pytest.raises(ValidationError, match="auth_type"):
            AtlassianMCPConfig(auth_type="oauth")

    def test_toml_loading(self, tmp_path: Path) -> None:
        toml_content = """
[project]
github_repo = "user/repo"

[mcp.atlassian]
enabled = true
jira_url = "https://jira.example.com"
confluence_url = "https://wiki.example.com"
auth_type = "pat"
token = "secret-token"
read_only = true
toolsets = ["jira_read", "confluence_read"]
"""
        (tmp_path / "sova.toml").write_text(toml_content)
        cfg = load_config(tmp_path)
        assert cfg.mcp.atlassian.enabled is True
        assert cfg.mcp.atlassian.jira_url == "https://jira.example.com"
        assert cfg.mcp.atlassian.confluence_url == "https://wiki.example.com"
        assert cfg.mcp.atlassian.auth_type == "pat"
        assert cfg.mcp.atlassian.token == "secret-token"
        assert cfg.mcp.atlassian.toolsets == ["jira_read", "confluence_read"]


def test_ldap_env_overrides_beat_toml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SOVA_LDAP_* env vars override TOML/database ldap settings.

    Previously the merged TOML dict was passed straight to ProjectConfig
    without going through _apply_env_overrides(), so SOVA_LDAP_ENABLED
    (and other SOVA_LDAP_* vars) had no effect once [ldap] was present in
    sova.toml.
    """
    toml_file = tmp_path / "sova.toml"
    toml_file.write_text('[ldap]\nenabled = false\nserver = "ldaps://ldap.example.com"\n')
    monkeypatch.setenv("SOVA_LDAP_ENABLED", "true")
    monkeypatch.setenv("SOVA_LDAP_SERVER", "ldaps://ldap.override.example.com")

    cfg = load_config(tmp_path)
    assert cfg.ldap.enabled is True
    assert cfg.ldap.server == "ldaps://ldap.override.example.com"


def test_codex_env_overrides_beat_toml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SOVA_CODEX_* env vars override TOML/database codex settings.

    Without a "codex" entry in _apply_env_overrides(), SOVA_CODEX_MODEL and
    SOVA_CODEX_SANDBOX had no effect once [codex] was present in sova.toml,
    since ProjectConfig(**merged) only ever saw the stored TOML values.
    """
    toml_file = tmp_path / "sova.toml"
    toml_file.write_text('[codex]\nmodel = "stored-model"\nsandbox = "read-only"\n')
    monkeypatch.setenv("SOVA_CODEX_MODEL", "override-model")
    monkeypatch.setenv("SOVA_CODEX_SANDBOX", "workspace-write")

    cfg = load_config(tmp_path)
    assert cfg.codex.model == "override-model"
    assert cfg.codex.sandbox == "workspace-write"


def test_codex_reader_drain_timeout_env_override_beats_toml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SOVA_CODEX_READER_DRAIN_TIMEOUT overrides TOML/database codex settings.

    Mirrors test_codex_env_overrides_beat_toml for the reader_drain_timeout
    field, which the same generic _apply_env_overrides() pass covers.
    """
    toml_file = tmp_path / "sova.toml"
    toml_file.write_text("[codex]\nreader_drain_timeout = 5.0\n")
    monkeypatch.setenv("SOVA_CODEX_READER_DRAIN_TIMEOUT", "30.0")

    cfg = load_config(tmp_path)
    assert cfg.codex.reader_drain_timeout == 30.0


def test_agent_step_timeout_tier_env_overrides_beat_toml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SOVA_AGENT_STEP_TIMEOUT_* env vars override TOML/database agent settings.

    Without an "agent" entry in _apply_env_overrides(), SOVA_AGENT_STEP_TIMEOUT_NORMAL
    and SOVA_AGENT_STEP_TIMEOUT_COMPLEX had no effect once [agent] was present in
    sova.toml, since ProjectConfig(**merged) only ever saw the stored TOML values.
    """
    toml_file = tmp_path / "sova.toml"
    toml_file.write_text("[agent]\nstep_timeout_normal = 1800\nstep_timeout_complex = 2700\n")
    monkeypatch.setenv("SOVA_AGENT_STEP_TIMEOUT_NORMAL", "1200")
    monkeypatch.setenv("SOVA_AGENT_STEP_TIMEOUT_COMPLEX", "3300")

    cfg = load_config(tmp_path)
    assert cfg.agent.step_timeout_normal == 1200
    assert cfg.agent.step_timeout_complex == 3300


def test_develop_step_timeout_tier_env_overrides_beat_toml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SOVA_DEVELOP_STEP_TIMEOUT_* env vars override TOML/database develop settings.

    Without a "develop" entry in _apply_env_overrides(), SOVA_DEVELOP_STEP_TIMEOUT_NORMAL
    and SOVA_DEVELOP_STEP_TIMEOUT_COMPLEX had no effect once [develop] was present in
    sova.toml, since ProjectConfig(**merged) only ever saw the stored TOML values.
    """
    toml_file = tmp_path / "sova.toml"
    toml_file.write_text("[develop]\nstep_timeout_normal = 2400\nstep_timeout_complex = 3600\n")
    monkeypatch.setenv("SOVA_DEVELOP_STEP_TIMEOUT_NORMAL", "1500")
    monkeypatch.setenv("SOVA_DEVELOP_STEP_TIMEOUT_COMPLEX", "4200")

    cfg = load_config(tmp_path)
    assert cfg.develop.step_timeout_normal == 1500
    assert cfg.develop.step_timeout_complex == 4200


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

    def test_get_prints_a_list_value_as_json(self, tmp_path: Path) -> None:
        (tmp_path / "sova.toml").write_text('[triage]\nskip_labels = ["wontfix", "duplicate"]\n')

        result = _run_config_get("triage.skip_labels", tmp_path)

        assert result.exit_code == 0
        assert json.loads(result.output.strip()) == ["wontfix", "duplicate"]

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

    def test_get_partial_key_is_unknown(self, tmp_path: Path) -> None:
        """A prefix that resolves to a container, not a registered leaf, is unknown."""
        result = _run_config_get("task_source.nonexistent", tmp_path)

        assert result.exit_code == 1

    def test_get_unset_value_prints_empty_string(self, tmp_path: Path) -> None:
        result = _run_config_get("github_repo", tmp_path)

        assert result.exit_code == 0
        assert result.output.strip() == ""

    def test_get_reports_the_real_error_for_an_unloadable_config(self, tmp_path: Path) -> None:
        """The validation message names the bad key; "No configuration found" does not."""
        (tmp_path / "sova.toml").write_text('[agent]\nmax_budget = "not-a-number"\n')

        result = _run_config_get("agent.model", tmp_path)

        assert result.exit_code == 1
        assert "max_budget" in result.output
        assert "sova config set" in result.output

    def test_get_unknown_key_still_reports_with_an_unloadable_config(self, tmp_path: Path) -> None:
        """`sova config` is config-tolerant, so a key-only answer must not need a load."""
        (tmp_path / "sova.toml").write_text('[agent]\nmax_budget = "not-a-number"\n')

        result = _run_config_get("no.such.key", tmp_path)

        assert result.exit_code == 1
        assert "Unknown setting" in result.output

    def test_get_secret_needs_no_load_at_all(self, tmp_path: Path) -> None:
        """A credential query answers `(secret)` even when the config is unloadable."""
        (tmp_path / "sova.toml").write_text('[agent]\nmax_budget = "not-a-number"\n')

        result = _run_config_get("llm.api_key", tmp_path)

        assert result.exit_code == 0
        assert result.output.strip() == "(secret)"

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

    def test_get_masks_a_secret_even_without_the_value_type_shortcut(self, tmp_path: Path) -> None:
        """Defense in depth: the read path masks secrets independently of the early return."""
        from sova.settings.store import flatten_dict, get_config

        flat: dict = {}
        flatten_dict("", load_config(tmp_path).model_dump(), flat)
        flat["llm.api_key"] = "sk-super-secret-token"

        assert get_config(raw=flat)["llm.api_key"] != "sk-super-secret-token"


class TestRoleRuntimeModel:
    """roles.<role>_runtime_model (#1039): a per-role pin for the coding-agent runtime."""

    def test_returns_the_configured_value_for_a_role_that_has_one(self) -> None:
        roles = RolesConfig(developer_runtime_model="claude-sonnet-5")
        assert roles.runtime_model_for("developer") == "claude-sonnet-5"

    def test_empty_by_default(self) -> None:
        assert RolesConfig().runtime_model_for("developer") == ""

    @pytest.mark.parametrize("role", ["reviewer", "researcher", "planner", "triage", "my-custom-role", ""])
    def test_roles_without_a_field_report_no_pin(self, role: str) -> None:
        """Only the developer role reaches the coding-agent runtime today, so it is
        the only role with a field; any other role must read as "no pin", not raise."""
        assert RolesConfig(developer_runtime_model="claude-sonnet-5").runtime_model_for(role) == ""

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

    @pytest.mark.parametrize("field", ["pr_body_timeout", "pr_body_diff_cap"])
    @pytest.mark.parametrize("value", [0, -1])
    def test_pr_body_limits_must_be_positive(self, field: str, value: int) -> None:
        with pytest.raises(ValueError, match=field):
            CommitConfig(**{field: value})

    def test_digit_bearing_type_is_accepted_and_round_trips(self) -> None:
        from sova.core.steps.commit_convention import is_valid_commit_line

        config = CommitConfig(types=["a11y", "feat"], scopes=["web"])
        assert "a11y" in config.types
        assert is_valid_commit_line("a11y(web): fix contrast ratios", types=config.types, scopes=config.scopes)

    def test_hyphenated_scope_is_accepted_and_round_trips(self) -> None:
        from sova.core.steps.commit_convention import is_valid_commit_line

        config = CommitConfig(types=["feat"], scopes=["api-gateway", "web"])
        assert "api-gateway" in config.scopes
        assert is_valid_commit_line("feat(api-gateway): add retries", types=config.types, scopes=config.scopes)

    def test_underscored_scope_is_accepted_and_round_trips(self) -> None:
        from sova.core.steps.commit_convention import is_valid_commit_line

        config = CommitConfig(types=["feat"], scopes=["health_score"])
        assert is_valid_commit_line("feat(health_score): add trend gate", types=config.types, scopes=config.scopes)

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


class TestProjectRegistryDatabaseIsolation:
    """SOVA_DATABASE_URL beats each project's own database, so it allows only one registered project."""

    def test_refuses_a_second_project_while_database_url_is_set(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from sova.config import registry

        monkeypatch.setenv("SOVA_DATABASE_URL", "postgresql://db.example/sova")
        first, second = tmp_path / "first", tmp_path / "second"
        first.mkdir()
        second.mkdir()

        assert registry.register_project(first) == "first"
        with pytest.raises(registry.SharedDatabaseError, match="SOVA_DATABASE_URL is set and more than one project"):
            registry.register_project(second)

        assert list(registry.list_projects()) == ["first"]
        assert registry.register_project(first) == "first"  # re-registering stays a no-op

    @pytest.mark.parametrize("database_url", [None, ""], ids=["unset", "empty"])
    def test_allows_several_projects_without_a_database_url(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, database_url: str | None
    ) -> None:
        from sova.config import registry

        if database_url is None:
            monkeypatch.delenv("SOVA_DATABASE_URL", raising=False)
        else:
            monkeypatch.setenv("SOVA_DATABASE_URL", database_url)
        for name in ("first", "second"):
            (tmp_path / name).mkdir()
            registry.register_project(tmp_path / name)

        registry.check_database_isolation()
        assert sorted(registry.list_projects()) == ["first", "second"]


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

    def test_register_refuses_and_keeps_the_file(self, unreadable_registry: Path, tmp_path: Path) -> None:
        from sova.config import registry

        original = unreadable_registry.read_bytes()
        project = tmp_path / "proj"
        project.mkdir()
        with pytest.raises(RuntimeError, match="unreadable or malformed"):
            registry.register_project(project)
        assert unreadable_registry.read_bytes() == original

    def test_unregister_refuses_and_keeps_the_file(self, unreadable_registry: Path) -> None:
        from sova.config import registry

        original = unreadable_registry.read_bytes()
        with pytest.raises(RuntimeError, match="unreadable or malformed"):
            registry.unregister_project("alpha")
        assert unreadable_registry.read_bytes() == original

    def test_fleet_priority_update_refuses_and_keeps_the_file(self, unreadable_registry: Path) -> None:
        from sova.config import registry

        original = unreadable_registry.read_bytes()
        with pytest.raises(RuntimeError, match="unreadable or malformed"):
            registry.update_fleet_priority("alpha", 3)
        assert unreadable_registry.read_bytes() == original

    def test_malformed_json_is_also_refused(self, tmp_path: Path) -> None:
        from sova.config import registry

        registry._REGISTRY_DIR.mkdir(parents=True, exist_ok=True)
        registry._REGISTRY_FILE.write_text("[1, 2", encoding="utf-8")
        project = tmp_path / "proj"
        project.mkdir()
        with pytest.raises(RuntimeError):
            registry.register_project(project)

    @pytest.mark.parametrize("content", ["[]", '"x"', "null", "1"])
    def test_a_top_level_value_that_is_not_an_object_is_refused_by_every_mutator(
        self, content: str, tmp_path: Path
    ) -> None:
        from sova.config import registry

        registry._REGISTRY_DIR.mkdir(parents=True, exist_ok=True)
        registry._REGISTRY_FILE.write_text(content, encoding="utf-8")
        project = tmp_path / "proj"
        project.mkdir()

        for mutate in (
            lambda: registry.register_project(project),
            lambda: registry.unregister_project("alpha"),
            lambda: registry.update_fleet_priority("alpha", 3),
        ):
            with pytest.raises(registry.RegistryUnreadableError) as excinfo:
                mutate()
            assert excinfo.value.path == registry._REGISTRY_FILE
        assert registry._REGISTRY_FILE.read_text(encoding="utf-8") == content

    def test_the_error_is_still_a_runtime_error(self) -> None:
        from sova.config import registry

        assert issubclass(registry.RegistryUnreadableError, RuntimeError)

    def test_a_missing_registry_is_still_created(self, tmp_path: Path) -> None:
        from sova.config import registry

        project = tmp_path / "proj"
        project.mkdir()
        assert registry.register_project(project) == "proj"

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
