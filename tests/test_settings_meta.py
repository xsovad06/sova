"""Tests for sova.config.settings_meta: settings metadata registry."""

from __future__ import annotations

import typing

import pytest

from sova.config.settings_meta import GROUP_ORDER, GROUPS, REGISTRY
from sova.settings.store import _infer_group, _infer_type, get_grouped_config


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
    def test_keyring_capable_false_for_unresolved_secret(self) -> None:
        groups = get_grouped_config({"mcp.token_secret": "••••••••"})
        setting = next(s for g in groups for s in g["settings"] if s["key"] == "mcp.token_secret")
        assert setting["keyring_capable"] is False


class TestGetGroupedConfig:
    def test_error_key_filtered(self) -> None:
        result = get_grouped_config({"_error": "No config"})
        assert result == []

    def test_unknown_keys_infer_group(self) -> None:
        flat = {"custom.foo": "bar"}
        groups = get_grouped_config(flat)
        assert len(groups) == 1
        assert groups[0]["id"] == "custom"
        assert groups[0]["settings"][0]["label"] == "Foo"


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


class TestEnumerableModelMeta:
    def test_grouped_config_non_enumerable_defaults(self) -> None:
        groups = get_grouped_config({"llm.provider": "anthropic"})
        setting = next(s for g in groups for s in g["settings"] if s["key"] == "llm.provider")
        assert setting["options_source"] == ""


class TestSettingMetaRegistryParity:
    """Every ProjectConfig leaf field has a SettingMeta entry, and vice versa (issue #1208)."""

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
