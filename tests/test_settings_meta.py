"""Tests for sova.config.settings_meta: settings metadata registry."""

from __future__ import annotations

import types
import typing
from typing import Annotated

import pytest
from pydantic_settings import BaseSettings

from sova.config.models import AtlassianMCPConfig
from sova.config.settings_meta import GROUP_ORDER, GROUPS, REGISTRY, get_meta
from sova.settings.store import _humanize_key, _infer_group, _infer_type, get_grouped_config


def _field_annotation(key: str) -> object:
    """The type the config field behind the dotted *key* is declared with."""
    from sova.config.models import ProjectConfig

    annotation: object = ProjectConfig
    for part in key.split("."):
        annotation = annotation.model_fields[part].annotation
    return annotation


def _optional_container(key: str, container: type) -> bool:
    """True when the config field behind *key* is declared as an optional *container* (``list[str] | None``)."""
    args = typing.get_args(_field_annotation(key))
    return type(None) in args and any(typing.get_origin(arg) is container for arg in args)


class TestSettingMeta:
    def test_get_meta_known_key(self) -> None:
        meta = get_meta("agent.model")
        assert meta is not None
        assert meta.label == "Model"
        assert meta.group == "agent"
        assert "explicit ID" in meta.description

    def test_get_meta_unknown_key(self) -> None:
        assert get_meta("nonexistent.key.here") is None

    def test_review_repo_context_agent_meta_registered(self) -> None:
        meta = get_meta("review.repo_context_agent")
        assert meta is not None
        assert meta.group == "review"
        assert meta.value_type == "boolean"

    def test_review_repo_context_timeout_meta_registered(self) -> None:
        meta = get_meta("review.repo_context_timeout")
        assert meta is not None
        assert meta.group == "review"
        assert meta.value_type == "number"

    def test_review_repo_context_max_chars_meta_registered(self) -> None:
        meta = get_meta("review.repo_context_max_chars")
        assert meta is not None
        assert meta.group == "review"
        assert meta.value_type == "number"

    @pytest.mark.parametrize(
        ("key", "value_type"),
        [
            ("mcp.atlassian.enabled", "boolean"),
            ("mcp.atlassian.jira_url", "string"),
            ("mcp.atlassian.confluence_url", "string"),
            ("mcp.atlassian.auth_type", "select"),
            ("mcp.atlassian.email", "string"),
            ("mcp.atlassian.token", "secret"),
            ("mcp.atlassian.read_only", "boolean"),
            ("mcp.atlassian.toolsets", "list"),
        ],
    )
    def test_atlassian_mcp_meta_registered(self, key: str, value_type: str) -> None:
        meta = get_meta(key)
        assert meta is not None
        assert meta.group == "mcp"
        assert meta.value_type == value_type

    def test_atlassian_mcp_keys_match_flattened_config(self) -> None:
        """The registry keys must match what get_config() actually flattens out.

        Registering the container (``mcp.atlassian``) instead of its leaves would
        stop the flattener from recursing, and every sidecar setting would vanish
        from the settings page.
        """
        from sova.settings.store import flatten_dict

        flat: dict = {}
        flatten_dict("", {"mcp": {"atlassian": AtlassianMCPConfig().model_dump()}}, flat)
        registered = {m.key for m in REGISTRY if m.key.startswith("mcp.atlassian.")}
        assert registered == set(flat)

    def test_container_valued_settings_declare_their_container_type(self) -> None:
        """A ``list[str]`` field registered as ``"string"`` cannot be saved at all.

        ``_cast_value()`` only builds a list for ``value_type="list"``, so such a
        field is cast to a bare string, ``_validate_config_consistency()`` then
        rejects it with "Input should be a valid list", and the key becomes
        unsettable from both `sova config set` and the settings page. Guarding the
        whole registry at once, because the mismatch is invisible until someone
        tries to write that one key (``triage.skip_labels``, issue #1178).
        """
        from sova.config.models import ProjectConfig
        from sova.settings.store import flatten_dict

        flat: dict = {}
        flatten_dict("", ProjectConfig().model_dump(), flat)

        expected_for_type = {list: "list", dict: "object", bool: "boolean"}
        container_types = {"list": list, "object": dict}

        mismatched = []
        for meta in REGISTRY:
            if meta.key not in flat:
                continue
            actual = type(flat[meta.key])
            expected = expected_for_type.get(actual)
            if expected is not None and meta.value_type != expected:
                mismatched.append(f"{meta.key}: registered '{meta.value_type}', config declares '{expected}'")
            declared = container_types.get(meta.value_type)
            if declared is not None and flat[meta.key] is None and _optional_container(meta.key, declared):
                continue  # list[str] | None: None means "not set" (roles.<role>_fallback_models, #1463)
            if declared is not None and actual is not declared:
                mismatched.append(f"{meta.key}: registered '{meta.value_type}', config declares {actual.__name__}")

        assert mismatched == []

    def test_all_groups_in_order(self) -> None:
        for gid in GROUP_ORDER:
            assert gid in GROUPS, f"GROUP_ORDER contains '{gid}' not in GROUPS"

    def test_all_groups_have_order(self) -> None:
        for gid in GROUPS:
            assert gid in GROUP_ORDER, f"GROUPS contains '{gid}' not in GROUP_ORDER"


class TestGetGroupedConfigSecrets:
    def test_secret_location_defaults_to_unset(self) -> None:
        groups = get_grouped_config({"llm.api_key": "••••••••"})
        setting = next(s for g in groups for s in g["settings"] if s["key"] == "llm.api_key")
        assert setting["secret_location"] == "unset"

    def test_secret_location_passed_through(self) -> None:
        groups = get_grouped_config({"llm.api_key": "••••••••"}, secret_locations={"llm.api_key": "keyring"})
        setting = next(s for g in groups for s in g["settings"] if s["key"] == "llm.api_key")
        assert setting["secret_location"] == "keyring"

    def test_keyring_capable_true_for_resolved_key(self) -> None:
        groups = get_grouped_config({"llm.api_key": "••••••••"})
        setting = next(s for g in groups for s in g["settings"] if s["key"] == "llm.api_key")
        assert setting["keyring_capable"] is True

    def test_keyring_capable_false_for_unresolved_secret(self) -> None:
        groups = get_grouped_config({"mcp.token_secret": "••••••••"})
        setting = next(s for g in groups for s in g["settings"] if s["key"] == "mcp.token_secret")
        assert setting["keyring_capable"] is False

    def test_non_secret_setting_has_no_secret_fields(self) -> None:
        groups = get_grouped_config({"agent.model": "opus"})
        setting = next(s for g in groups for s in g["settings"] if s["key"] == "agent.model")
        assert "secret_location" not in setting
        assert "keyring_capable" not in setting


class TestGetGroupedConfig:
    def test_empty_config(self) -> None:
        result = get_grouped_config({})
        assert result == []

    def test_error_key_filtered(self) -> None:
        result = get_grouped_config({"_error": "No config"})
        assert result == []

    def test_known_keys_grouped(self) -> None:
        flat = {
            "agent.model": "opus",
            "agent.max_budget": 10,
            "ci.poll_interval": 60,
        }
        groups = get_grouped_config(flat)
        group_ids = [g["id"] for g in groups]
        assert "agent" in group_ids
        assert "ci" in group_ids

        agent_group = next(g for g in groups if g["id"] == "agent")
        assert agent_group["label"] == "Agent"
        assert len(agent_group["settings"]) == 2

        model_setting = next(s for s in agent_group["settings"] if s["key"] == "agent.model")
        assert model_setting["label"] == "Model"
        assert model_setting["value"] == "opus"
        assert model_setting["description"] != ""

    def test_unknown_keys_infer_group(self) -> None:
        flat = {"custom.foo": "bar"}
        groups = get_grouped_config(flat)
        assert len(groups) == 1
        assert groups[0]["id"] == "custom"
        assert groups[0]["settings"][0]["label"] == "Foo"

    def test_top_level_keys_go_to_project(self) -> None:
        flat = {"github_repo": "user/repo"}
        groups = get_grouped_config(flat)
        assert groups[0]["id"] == "project"
        setting = groups[0]["settings"][0]
        assert setting["key"] == "github_repo"
        assert setting["label"] == "GitHub repository"

    def test_group_order_respected(self) -> None:
        flat = {
            "server.port": 8111,
            "agent.model": "opus",
            "ci.poll_interval": 60,
        }
        groups = get_grouped_config(flat)
        ids = [g["id"] for g in groups]
        assert ids.index("agent") < ids.index("ci")
        assert ids.index("ci") < ids.index("server")

    def test_boolean_type_detected(self) -> None:
        flat = {"review.enabled": True}
        groups = get_grouped_config(flat)
        setting = groups[0]["settings"][0]
        assert setting["value_type"] == "boolean"

    def test_list_value(self) -> None:
        flat = {"ci.exclude_checks": ["check-a", "check-b"]}
        groups = get_grouped_config(flat)
        setting = groups[0]["settings"][0]
        assert setting["value_type"] == "list"
        assert setting["value"] == ["check-a", "check-b"]

    def test_object_value(self) -> None:
        flat = {"roles.nicknames": {"dev": "developer"}}
        groups = get_grouped_config(flat)
        setting = next(s for g in groups for s in g["settings"] if s["key"] == "roles.nicknames")
        assert setting["value_type"] == "object"


class TestHelpers:
    @pytest.mark.parametrize(
        "key,expected",
        [
            ("agent.model", "agent"),
            ("ci.poll_interval", "ci"),
            ("github_repo", "project"),
            ("some.nested.key", "some"),
        ],
    )
    def test_infer_group(self, key: str, expected: str) -> None:
        assert _infer_group(key) == expected

    @pytest.mark.parametrize(
        "key,expected",
        [
            ("agent.model", "Model"),
            ("ci.poll_interval", "Poll interval"),
            ("github_repo", "Github repo"),
            ("some.multi_word_key", "Multi word key"),
        ],
    )
    def test_humanize_key(self, key: str, expected: str) -> None:
        assert _humanize_key(key) == expected

    @pytest.mark.parametrize(
        "value,expected",
        [
            (True, "boolean"),
            (False, "boolean"),
            (42, "number"),
            (3.14, "number"),
            ("hello", "string"),
            ([], "list"),
            ({}, "object"),
            (None, "string"),
        ],
    )
    def test_infer_type(self, value: object, expected: str) -> None:
        assert _infer_type(value) == expected


class TestLLMProviderMeta:
    def test_provider_is_select_with_options(self) -> None:
        meta = get_meta("llm.provider")
        assert meta is not None
        assert meta.value_type == "select"
        assert meta.requires_restart is False
        assert meta.options == ("claude-code", "litellm", "hybrid", "anthropic", "openai", "ollama", "vertex")

    def test_api_key_is_secret(self) -> None:
        meta = get_meta("llm.api_key")
        assert meta is not None
        assert meta.value_type == "secret"
        assert meta.group == "llm"
        assert meta.requires_restart is False

    def test_grouped_config_exposes_options(self) -> None:
        groups = get_grouped_config({"llm.provider": "anthropic"})
        llm_group = next(g for g in groups if g["id"] == "llm")
        setting = next(s for s in llm_group["settings"] if s["key"] == "llm.provider")
        assert setting["value_type"] == "select"
        assert setting["options"] == ["claude-code", "litellm", "hybrid", "anthropic", "openai", "ollama", "vertex"]

    def test_grouped_config_options_default_empty(self) -> None:
        groups = get_grouped_config({"agent.model": "opus"})
        setting = groups[0]["settings"][0]
        assert setting["options"] == []


class TestEnumerableModelMeta:
    @pytest.mark.parametrize(
        "key",
        [
            "llm.model",
            "llm.fallback_model",
            "agent.model",
            "agent.fallback_models",
            "roles.researcher_model",
            "roles.triage_model",
            "roles.reviewer_model",
            "roles.developer_model",
            "roles.planner_model",
            "oversight.analysis_model",
            "confidence.model",
        ],
    )
    def test_model_field_is_enumerable_from_llm_discovery(self, key: str) -> None:
        meta = get_meta(key)
        assert meta is not None
        assert meta.options_source == "llm"

    def test_non_model_field_is_not_enumerable(self) -> None:
        meta = get_meta("llm.provider")
        assert meta is not None
        assert meta.options_source == ""

    def test_grouped_config_exposes_options_source(self) -> None:
        groups = get_grouped_config({"agent.model": "opus"})
        setting = next(s for g in groups for s in g["settings"] if s["key"] == "agent.model")
        assert setting["options_source"] == "llm"

    def test_grouped_config_non_enumerable_defaults(self) -> None:
        groups = get_grouped_config({"llm.provider": "anthropic"})
        setting = next(s for g in groups for s in g["settings"] if s["key"] == "llm.provider")
        assert setting["options_source"] == ""


def _model_leaf_keys(model: BaseSettings, prefix: str = "") -> set[str]:
    """Dot-notation keys of every leaf field on a ProjectConfig instance.

    Recurses only into nested BaseSettings sub-models; a dict[str, str]-typed
    field (e.g. llm.routing) is itself a leaf, not a container to flatten,
    since its keys are arbitrary user data rather than fixed schema fields.
    """
    keys: set[str] = set()
    for name in type(model).model_fields:
        value = getattr(model, name)
        full_key = f"{prefix}.{name}" if prefix else name
        if isinstance(value, BaseSettings):
            keys |= _model_leaf_keys(value, full_key)
        else:
            keys.add(full_key)
    return keys


def _is_int_list(annotation: object) -> bool:
    """True for ``list[int]``, also when constrained (``Annotated``) or optional."""
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    if origin is Annotated:
        return _is_int_list(args[0])
    if origin in (typing.Union, types.UnionType):
        return any(_is_int_list(arg) for arg in args)
    if origin is not list:
        return False
    item = args[0]
    return (typing.get_args(item)[0] if typing.get_origin(item) is Annotated else item) is int


class TestSettingMetaRegistryParity:
    """Every ProjectConfig leaf field has a SettingMeta entry, and vice versa (issue #1208)."""

    def test_every_leaf_field_has_a_setting_meta(self) -> None:
        from sova.config.models import ProjectConfig

        model_keys = _model_leaf_keys(ProjectConfig())
        registry_keys = {m.key for m in REGISTRY}
        missing = sorted(model_keys - registry_keys)
        assert not missing, f"ProjectConfig fields with no SettingMeta entry: {missing}"

    def test_every_setting_meta_key_exists_on_the_model(self) -> None:
        from sova.config.models import ProjectConfig

        model_keys = _model_leaf_keys(ProjectConfig())
        registry_keys = {m.key for m in REGISTRY}
        extra = sorted(registry_keys - model_keys)
        assert not extra, f"SettingMeta entries with no matching ProjectConfig field: {extra}"

    def test_registered_int_lists_declare_their_item_type(self) -> None:
        from sova.config.models import ProjectConfig

        model_keys = _model_leaf_keys(ProjectConfig())
        int_lists = {key for key in model_keys if get_meta(key) and _is_int_list(_field_annotation(key))}

        assert {"supervisor.task_queue", "dashboard.hidden_issues"} <= int_lists
        untyped = sorted(key for key in int_lists if get_meta(key).item_type != "int")
        assert not untyped, f'list[int] settings without item_type="int": {untyped}'

    def test_json_editable_objects_are_flat_string_mappings(self) -> None:
        """Only a flat name-to-text mapping may opt into the JSON editor, whose save replaces the whole value."""
        editable = [m for m in REGISTRY if m.json_editable]
        assert [m.key for m in editable] == ["task_source.jira_priority_mapping"]
        for meta in editable:
            assert meta.value_type == "object"
            assert _field_annotation(meta.key) == dict[str, str], meta.key


class TestSettingsSections:
    """The Settings page lists sections, each holding whole groups (#1463)."""

    def test_sections_are_the_grouping_the_issue_agreed(self) -> None:
        """#1463 named each section's groups; a regrouping must change this list deliberately, not silently."""
        from sova.config.settings_meta import SECTION_LABELS, SECTIONS

        agreed = {
            "Overview": [],
            "Project and tracker": [
                "Project",
                "Task Source",
                "Commits & PRs",
                "CI / CD",
                "External Reviews",
                "Security",
            ],
            "Models and agents": ["LLM Provider", "Agent", "Roles", "Runaway Guards", "Conversations"],
            "Pipeline": [
                "Pipeline",
                "Step Pipelines",
                "Specification",
                "Triage",
                "Development",
                "Code Review",
                "Validation",
                "Confidence Scoring",
                "Conflict Resolution",
                "Worktrees",
                "Watch Mode",
            ],
            "Automation": ["Supervisor", "Oversight Agent", "Agent Health", "Awareness"],
            "Integrations": [
                "Integration",
                "MCP Endpoint",
                "A2A Protocol",
                "LDAP Directory",
                "Dependency Health",
                "Fleet & Telemetry",
            ],
            "Server": ["Server & Notifications", "Dashboard"],
        }
        actual = {SECTION_LABELS[sid]: [GROUPS[gid] for gid in groups] for sid, groups in SECTIONS.items()}
        assert actual == agreed
        assert list(actual) == list(agreed)

    def test_every_group_sits_in_exactly_one_section(self) -> None:
        from sova.config.settings_meta import SECTIONS

        placed = [gid for groups in SECTIONS.values() for gid in groups]
        assert sorted(placed) == sorted(GROUP_ORDER), "a group is missing from SECTIONS or listed twice"
        assert len(placed) == len(set(placed))

    def test_sections_name_only_known_groups(self) -> None:
        from sova.config.settings_meta import SECTIONS

        unknown = [gid for groups in SECTIONS.values() for gid in groups if gid not in GROUPS]
        assert unknown == []

    def test_overview_comes_first_and_holds_no_group(self) -> None:
        from sova.config.settings_meta import SECTION_LABELS, SECTIONS

        assert next(iter(SECTIONS)) == "overview"
        assert SECTIONS["overview"] == ()
        assert set(SECTION_LABELS) == set(SECTIONS)

    def test_section_ids_never_shadow_a_different_group(self) -> None:
        """`/settings#<id>` opens a section first, so a section id equal to a group id must hold that group."""
        from sova.config.settings_meta import SECTIONS

        for section_id, groups in SECTIONS.items():
            if section_id in GROUPS:
                assert section_id in groups, f"#{section_id} opens section {section_id}, not the group of that name"

    def test_overview_keys_are_registered_settings(self) -> None:
        from sova.config.settings_meta import OVERVIEW_KEYS

        assert all(get_meta(key) is not None for key in OVERVIEW_KEYS)
        assert "max_parallel_agents" in OVERVIEW_KEYS
        assert "supervisor.enabled" in OVERVIEW_KEYS
        assert "oversight.enabled" in OVERVIEW_KEYS

    def test_overview_shows_the_13_supervisor_switches(self) -> None:
        from sova.config.settings_meta import OVERVIEW_KEYS, SUPERVISOR_SWITCH_GROUPS

        switches = [key for _title, keys in SUPERVISOR_SWITCH_GROUPS for key in keys]
        assert len(switches) == 13
        assert len(set(switches)) == 13
        assert all(get_meta(key).value_type == "boolean" for key in switches)
        assert set(switches) <= set(OVERVIEW_KEYS)


def test_secret_settings_are_exactly_the_fields_hidden_from_repr() -> None:
    """A credential is both masked in the settings UI (value_type "secret") and kept out of repr()."""
    from pydantic import BaseModel

    from sova.config.models import ProjectConfig
    from sova.config.settings_meta import SECRET_KEYS

    hidden: set[str] = set()

    def nested_models(annotation: object) -> list[type[BaseModel]]:
        """Every BaseModel in an annotation, through unions, Optional and generic arguments."""
        if isinstance(annotation, type) and issubclass(annotation, BaseModel):
            return [annotation]
        return [m for arg in typing.get_args(annotation) for m in nested_models(arg)]

    def walk(model: type[BaseModel], prefix: str) -> None:
        for name, field in model.model_fields.items():
            nested = nested_models(field.annotation)
            for sub in nested:
                walk(sub, f"{prefix}{name}.")
            if not nested and field.repr is False:
                hidden.add(f"{prefix}{name}")

    walk(ProjectConfig, "")

    assert "notification.webhook_url" in SECRET_KEYS
    assert sorted(hidden - SECRET_KEYS) == []
    assert sorted(SECRET_KEYS - hidden) == []
