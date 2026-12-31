"""Tests for sova.dashboard.services.settings_service: config validation and casting."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from unittest.mock import call, patch

import pytest

from sova.settings.store import _cast_value, _is_masked_secret, _validate_value_type
from tests.conftest import csrf_request_headers as _csrf_request_headers

pytestmark = pytest.mark.usefixtures("migrated_db_from_template")


class TestIsMaskedSecret:
    def test_bullets_only_is_masked(self) -> None:
        assert _is_masked_secret("•" * 12) is True


class TestCastValue:
    def test_bool_true(self) -> None:
        assert _cast_value("true") is True

    def test_string_passthrough(self) -> None:
        assert _cast_value("hello") == "hello"

    def test_list_from_json_array(self) -> None:
        assert _cast_value('["sync", "assess"]', "list") == ["sync", "assess"]

    def test_list_empty_is_empty_list(self) -> None:
        """Empty means 'use the default'; a bare string would break load_config()."""
        assert _cast_value("  ", "list") == []

    def test_list_malformed_json_falls_back_to_split(self) -> None:
        assert _cast_value("[sync, assess", "list") == ["[sync", "assess"]


class TestValidateValueType:
    def test_number_rejects_unicode(self) -> None:
        result = _validate_value_type("agent.max_issue_budget", "ČŤ")
        assert result is not None
        assert "number" in result

    def test_boolean_rejects_invalid(self) -> None:
        result = _validate_value_type("review.enabled", "yes")
        assert result is not None
        assert "true or false" in result

    def test_unknown_key_passes(self) -> None:
        assert _validate_value_type("nonexistent.key", "anything") is None

    def test_secret_value_never_echoed_in_validation_error(self) -> None:
        """A settings update that fails validation must never leak the
        submitted secret value in the error response (issue #1148 edge
        case). Secrets return None (no error) here unconditionally, since
        they have no options/number/boolean shape worth rejecting."""
        assert _validate_value_type("llm.api_key", "sk-super-secret-value") is None


class TestUpdateConfigIntegration:
    async def test_db_failure_falls_back_to_toml_only(self, tmp_path) -> None:
        toml_file = tmp_path / "sova.toml"
        toml_file.write_text("[agent]\nmax_budget = 10\n")

        from sova.settings.store import update_config

        with patch("sova.settings.store._save_setting_to_db", return_value=False):
            result = await update_config(tmp_path, key="agent.max_budget", value="25")
        assert result.get("status") == "ok"
        assert "database write failed" in result["warning"]
        assert "25" in toml_file.read_text()

    async def test_both_persistence_fail_returns_error(self, tmp_path) -> None:
        from sova.settings.store import update_config

        with patch("sova.settings.store._save_setting_to_db", return_value=False):
            result = await update_config(tmp_path, key="agent.max_budget", value="25")
        assert "error" in result
        assert "Failed to persist" in result["error"]

    async def test_db_exception_returns_false(self, tmp_path) -> None:
        from sova.settings.store import _save_setting_to_db

        with patch("sova.settings.store.get_session", side_effect=RuntimeError("db down")):
            result = await _save_setting_to_db(tmp_path, "agent.max_budget", 25)
        assert result is False


class TestObjectSettingRoundTrip:
    """An object-typed setting is written from JSON text (the settings page's text box and `sova config set`)."""

    async def test_json_object_replaces_every_stored_entry(self, tmp_path) -> None:
        from sova.config.loader import load_config
        from sova.settings.store import update_config

        await _store_rows(tmp_path, {"task_source.jira_priority_mapping.Old": "low"})
        key = "task_source.jira_priority_mapping"
        result = await update_config(tmp_path, key=key, value='{"P1 - Urgent": "critical"}')

        assert result.get("status") == "ok"
        assert await _stored_keys(tmp_path) >= {"task_source.jira_priority_mapping"}
        assert "task_source.jira_priority_mapping.Old" not in await _stored_keys(tmp_path)
        assert load_config(tmp_path).task_source.jira_priority_mapping == {"P1 - Urgent": "critical"}

    async def test_a_failed_toml_mirror_that_still_sets_the_key_warns(self, tmp_path) -> None:
        from sova.settings.store import update_config

        (tmp_path / "sova.toml").write_text('[task_source.jira_priority_mapping]\nOld = "low"\n', encoding="utf-8")
        key = "task_source.jira_priority_mapping"
        with patch("sova.settings.store._save_setting_to_toml", return_value=False):
            result = await update_config(tmp_path, key=key, value='{"P1 - Urgent": "critical"}')

        assert result.get("status") == "ok"
        assert "sova.toml" in result["warning"]

    @pytest.mark.parametrize(
        ("content", "expected"),
        [
            (None, False),
            ('[task_source.jira_priority_mapping]\nOld = "low"\n', True),
            ('[task_source]\ntype = "jira"\n', False),
            ('task_source = "flat"\n', False),
            ("[task_source\n", True),
        ],
        ids=["no-file", "sets-key", "other-key", "not-a-table", "unparseable"],
    )
    def test_toml_sets_key(self, tmp_path, content: str | None, expected: bool) -> None:
        from sova.settings.store import _toml_sets_key

        if content is not None:
            (tmp_path / "sova.toml").write_text(content, encoding="utf-8")

        assert _toml_sets_key(tmp_path, "task_source.jira_priority_mapping") is expected

    async def test_replace_object_setting_reports_a_database_failure(self, tmp_path) -> None:
        from sova.settings.store import _replace_object_setting_in_db

        with patch("sova.settings.store.get_session", side_effect=OSError("disk")):
            ok = await _replace_object_setting_in_db(tmp_path, "task_source.jira_priority_mapping", {})

        assert ok is False

    @pytest.mark.parametrize(
        ("value", "message"),
        [('["critical"]', "JSON object"), ("not json", "JSON object"), ('{"P1": "asap"}', "Invalid SOVA priority")],
    )
    async def test_rejected_value_is_not_stored(self, tmp_path, value: str, message: str) -> None:
        from sova.settings.store import update_config

        result = await update_config(tmp_path, key="task_source.jira_priority_mapping", value=value)

        assert message in result["error"]
        assert "task_source.jira_priority_mapping" not in await _stored_keys(tmp_path)

    def test_grouped_settings_flag_only_opted_in_objects_editable(self) -> None:
        from sova.settings.store import get_grouped_config

        flat: dict = {"task_source.jira_priority_mapping": {}, "task_source.jira_status_mapping": {}}
        flags = {s["key"]: s.get("json_editable") for g in get_grouped_config(flat) for s in g["settings"]}
        assert flags == {"task_source.jira_priority_mapping": True, "task_source.jira_status_mapping": False}


@pytest.mark.usefixtures("_dispose_project_engines")
class TestIntListSetting:
    """A list[int] setting's entries are cast, and anything else is refused up front."""

    KEYS = ("dashboard.hidden_issues", "supervisor.task_queue")

    @staticmethod
    def _stored(project_dir: Path, key: str) -> list[int]:
        from sova.config.loader import load_config

        section, field = key.split(".")
        return getattr(getattr(load_config(project_dir), section), field)

    @pytest.mark.parametrize("key", KEYS)
    @pytest.mark.parametrize(("value", "bad"), [("12, abc", "abc"), ("0", "0"), ("-3", "-3"), ("1.5", "1.5")])
    async def test_an_entry_that_is_not_a_positive_whole_number_is_rejected(
        self, tmp_path, key: str, value: str, bad: str
    ) -> None:
        from sova.settings.store import update_config

        await update_config(tmp_path, key=key, value="12, 7")
        result = await update_config(tmp_path, key=key, value=value)

        assert result == {"error": f"'{key}' expects positive whole numbers, got '{bad}'"}
        assert self._stored(tmp_path, key) == [12, 7]

    def test_a_string_list_setting_keeps_its_entries_as_strings(self) -> None:
        assert _cast_value("12, a", "list") == ["12", "a"]
        assert _validate_value_type("dashboard.setup_roots", "12, a") is None

    def test_an_int_list_entry_that_is_not_a_number_is_left_for_validation(self) -> None:
        assert _cast_value("3, x", "list", "int") == [3, "x"]


class TestCrossFieldValidation:
    """A save must never persist a value that makes load_config() raise.

    llm.provider is the concrete case: the settings dropdown offers
    openai/ollama/vertex, all of which require an explicit llm.model, and the
    per-field type check cannot see that cross-field rule.
    """

    async def test_unrelated_section_error_does_not_block_save(self, tmp_path) -> None:
        """Only errors touching the edited section may block the save."""
        from sova.settings.store import _validate_config_consistency

        with patch(
            "sova.settings.store.load_config",
            side_effect=RuntimeError("Invalid configuration"),
        ):
            assert _validate_config_consistency(tmp_path, "agent.max_budget", 25) is None

    async def test_unknown_nested_key_is_ignored(self, tmp_path) -> None:
        from sova.settings.store import _validate_config_consistency

        assert _validate_config_consistency(tmp_path, "llm.not_a_field", "x") is None
        assert _validate_config_consistency(tmp_path, "not_a_section.field", "x") is None

    async def test_concurrent_updates_never_persist_an_unloadable_combination(self, tmp_path) -> None:
        """Two saves that are each valid against the old state must not both land.

        Without serializing validate-then-persist, setting llm.provider="ollama"
        (valid while llm.model is still set) and llm.model="" (valid while
        llm.provider is still "claude-code") can both validate against the same
        stale snapshot and both persist, leaving provider="ollama" with an empty
        model: unloadable. The lock in update_config() must force one to see the
        other's write and get rejected instead.
        """
        import asyncio

        toml_file = tmp_path / "sova.toml"
        toml_file.write_text('[llm]\nprovider = "claude-code"\nmodel = "ollama/llama3.1"\n')

        from sova.settings.store import update_config

        results = await asyncio.gather(
            update_config(tmp_path, key="llm.provider", value="ollama"),
            update_config(tmp_path, key="llm.model", value=""),
        )

        from sova.config.loader import load_config

        # Regardless of interleaving, the persisted config must remain loadable.
        load_config(tmp_path)
        # At least one of the two racing updates must have been rejected.
        assert any("error" in r for r in results)


class TestUpdateConfigMany:
    """update_config_many(): atomic, all-or-nothing activation writes (issue #1148)."""

    async def test_rejects_combination_that_is_never_loadable(self, tmp_path) -> None:
        from sova.config.loader import load_config
        from sova.settings.store import update_config_many

        toml_file = tmp_path / "sova.toml"
        toml_file.write_text('[llm]\nprovider = "claude-code"\n')
        original = toml_file.read_text()

        result = await update_config_many(tmp_path, {"llm.provider": "ollama", "llm.model": ""})
        assert "error" in result
        assert toml_file.read_text() == original
        assert load_config(tmp_path).llm.provider == "claude-code"

    async def test_db_failure_rolls_back_every_key_not_just_the_failing_one(self, tmp_path) -> None:
        """A mid-transaction DB failure must leave the previously active provider
        fully intact, not a partial mix of old provider + new model (edge case)."""
        from sova.config.db_loader import get_setting
        from sova.db.session import get_session
        from sova.settings.store import update_config_many

        toml_file = tmp_path / "sova.toml"
        toml_file.write_text('[llm]\nprovider = "claude-code"\nmodel = "claude-opus-5"\n')

        async def _boom(session, key, value):
            if key == "llm.api_base":
                raise RuntimeError("DB connection lost")

        with patch("sova.config.db_loader.save_setting", side_effect=_boom):
            result = await update_config_many(
                tmp_path, {"llm.provider": "ollama", "llm.model": "ollama/llama3.1", "llm.api_base": ""}
            )

        assert "error" in result
        async with await get_session(project_dir=tmp_path) as session:
            # Neither llm.provider nor llm.model (written before the key that
            # raised) made it into the database: the transaction rolled back
            # as a whole rather than committing the earlier keys.
            assert await get_setting(session, "llm.provider") is None
            assert await get_setting(session, "llm.model") is None

    async def test_unknown_key_is_rejected(self, tmp_path) -> None:
        from sova.settings.store import update_config_many

        result = await update_config_many(tmp_path, {"not.a.real.key": "x"})
        assert "error" in result

    async def test_secret_key_is_rejected(self, tmp_path) -> None:
        """Secrets route through _save_secret's keyring-aware path, not a bulk DB write."""
        from sova.settings.store import update_config_many

        result = await update_config_many(tmp_path, {"llm.api_key": "sk-ant-real"})
        assert "error" in result

    async def test_invalid_value_type_is_rejected(self, tmp_path) -> None:
        from sova.settings.store import update_config_many

        result = await update_config_many(tmp_path, {"agent.max_budget": "not-a-number"})
        assert "error" in result


class TestSecretMaskRoundTrip:
    async def test_masked_secret_is_noop(self, tmp_path) -> None:
        from sova.config.db_loader import get_setting
        from sova.db.session import get_session
        from sova.settings.store import update_config

        # Store a real key first.
        result = await update_config(tmp_path, key="llm.api_key", value="sk-ant-real-key")
        assert result.get("status") == "ok"

        # Submitting the masked placeholder must not overwrite the stored key.
        masked = await update_config(tmp_path, key="llm.api_key", value="•" * 15)
        assert masked.get("status") == "ok"
        assert masked.get("unchanged") is True

        async with await get_session(project_dir=tmp_path) as session:
            db_value = await get_setting(session, "llm.api_key")
        assert db_value == "sk-ant-real-key"

    async def test_secret_never_written_to_toml(self, tmp_path) -> None:
        from sova.settings.store import update_config

        toml_file = tmp_path / "sova.toml"
        toml_file.write_text('[llm]\nprovider = "claude-code"\n')

        result = await update_config(tmp_path, key="llm.api_key", value="sk-ant-secret")
        assert result.get("status") == "ok"
        toml_content = toml_file.read_text()
        assert "sk-ant-secret" not in toml_content
        assert "api_key" not in toml_content


class TestSecretKeyringRouting:
    """update_config()/get_config() routing for keyring-backed secrets (llm.api_key)."""

    async def test_write_falls_back_to_plaintext_when_keyring_unavailable(self, tmp_path) -> None:
        from sova.config.db_loader import get_setting
        from sova.db.session import get_session
        from sova.llm import keyring_store
        from sova.settings.store import update_config

        with patch.object(keyring_store, "is_keyring_available", return_value=False):
            result = await update_config(tmp_path, key="llm.api_key", value="sk-ant-real")

        assert result.get("status") == "ok"
        assert result.get("warning") == "OS keyring unavailable; stored in the project database as plaintext"

        async with await get_session(project_dir=tmp_path) as session:
            db_value = await get_setting(session, "llm.api_key")
        assert db_value == "sk-ant-real"

    async def test_write_falls_back_to_plaintext_when_keyring_set_fails(self, tmp_path) -> None:
        from sova.config.db_loader import get_setting
        from sova.db.session import get_session
        from sova.llm import keyring_store
        from sova.settings.store import update_config

        with (
            patch.object(keyring_store, "is_keyring_available", return_value=True),
            patch.object(keyring_store, "set_secret", return_value=False),
        ):
            result = await update_config(tmp_path, key="llm.api_key", value="sk-ant-real")

        assert result.get("warning") == "OS keyring write failed; stored in the project database as plaintext"
        async with await get_session(project_dir=tmp_path) as session:
            db_value = await get_setting(session, "llm.api_key")
        assert db_value == "sk-ant-real"

    async def test_unresolvable_provider_fails_the_write_instead_of_an_unknown_scope(self, tmp_path) -> None:
        """A config-load failure during provider resolution must be a hard
        write failure, not a silent write into an unreadable "unknown"
        scope while reporting success (issue #1148)."""
        from sova.llm import keyring_store
        from sova.settings import store

        with (
            patch.object(store, "_active_llm_provider", return_value=None),
            patch.object(keyring_store, "is_keyring_available", return_value=True),
            patch.object(keyring_store, "set_secret") as mock_set,
        ):
            result = await store.update_config(tmp_path, key="llm.api_key", value="sk-ant-real")

        assert "error" in result
        mock_set.assert_not_called()

    async def test_empty_value_clears_keyring_and_db(self, tmp_path) -> None:
        from sova.config.db_loader import get_setting
        from sova.db.session import get_session
        from sova.llm import keyring_store
        from sova.settings.store import update_config

        with (
            patch.object(keyring_store, "is_keyring_available", return_value=True),
            patch.object(keyring_store, "delete_secret") as mock_delete,
        ):
            result = await update_config(tmp_path, key="llm.api_key", value="")

        assert result.get("status") == "ok"
        assert "warning" not in result
        expected_name = keyring_store.scoped_secret_name("llm.api_key", tmp_path, "claude-code")
        # The scoped entry is deleted, and so is the legacy unscoped entry
        # (since "claude-code" is the currently-active provider here, and a
        # clear is an explicit user action, not a read-only fallback).
        assert mock_delete.call_args_list == [call(expected_name), call("llm.api_key")]
        async with await get_session(project_dir=tmp_path) as session:
            db_value = await get_setting(session, "llm.api_key")
        assert db_value == ""

    async def test_non_keyring_backed_secret_stays_plaintext_even_when_keyring_available(self, tmp_path) -> None:
        """A secret setting outside RESOLVED_SECRET_KEYS is never moved to the keyring."""
        from sova.config.db_loader import get_setting
        from sova.db.session import get_session
        from sova.llm import keyring_store
        from sova.settings.store import update_config

        with (
            patch.object(keyring_store, "is_keyring_available", return_value=True),
            patch.object(keyring_store, "set_secret") as mock_set,
        ):
            result = await update_config(tmp_path, key="mcp.token_secret", value="hmac-secret")

        assert result.get("status") == "ok"
        assert "warning" not in result
        mock_set.assert_not_called()
        async with await get_session(project_dir=tmp_path) as session:
            db_value = await get_setting(session, "mcp.token_secret")
        assert db_value == "hmac-secret"

    async def test_write_scoped_to_active_provider(self, tmp_path) -> None:
        """Switching llm.provider changes which scoped keyring entry a later
        secret save targets, so two providers configured within the same
        project over time never collide (issue #1148 edge case)."""
        from sova.llm import keyring_store
        from sova.settings.store import update_config

        toml_file = tmp_path / "sova.toml"
        toml_file.write_text('[llm]\nprovider = "openai"\nmodel = "gpt-5"\n')

        with (
            patch.object(keyring_store, "is_keyring_available", return_value=True),
            patch.object(keyring_store, "set_secret", return_value=True) as mock_set,
        ):
            await update_config(tmp_path, key="llm.api_key", value="sk-openai-real")

        expected_name = keyring_store.scoped_secret_name("llm.api_key", tmp_path, "openai")
        mock_set.assert_called_once_with(expected_name, "sk-openai-real")


class TestGetSecretLocations:
    async def test_unset_is_unset(self, tmp_path) -> None:
        from sova.settings.store import get_secret_locations

        locations = get_secret_locations(tmp_path)
        assert locations["llm.api_key"] == "unset"

    async def test_config_load_failure_returns_empty(self, tmp_path) -> None:
        from sova.settings.store import get_secret_locations

        with patch("sova.settings.store.load_config", side_effect=RuntimeError("boom")):
            assert get_secret_locations(tmp_path) == {}


class TestMigrateSecretToKeyring:
    async def test_migrates_plaintext_value(self, tmp_path) -> None:
        from sova.config.db_loader import get_setting
        from sova.db.session import get_session
        from sova.llm import keyring_store
        from sova.settings.store import migrate_secret_to_keyring, update_config

        with patch.object(keyring_store, "is_keyring_available", return_value=False):
            await update_config(tmp_path, key="llm.api_key", value="sk-ant-real")

        with (
            patch.object(keyring_store, "is_keyring_available", return_value=True),
            patch.object(keyring_store, "migrate_plaintext_to_keyring", return_value=True) as mock_migrate,
        ):
            result = await migrate_secret_to_keyring(tmp_path, "llm.api_key")

        assert result.get("status") == "ok"
        expected_name = keyring_store.scoped_secret_name("llm.api_key", tmp_path, "claude-code")
        mock_migrate.assert_called_once_with(expected_name, "sk-ant-real")
        async with await get_session(project_dir=tmp_path) as session:
            db_value = await get_setting(session, "llm.api_key")
        assert db_value == keyring_store.SENTINEL

    async def test_readback_failure_leaves_db_untouched(self, tmp_path) -> None:
        """A failed round-trip must never lose the plaintext value."""
        from sova.config.db_loader import get_setting
        from sova.db.session import get_session
        from sova.llm import keyring_store
        from sova.settings.store import migrate_secret_to_keyring, update_config

        with patch.object(keyring_store, "is_keyring_available", return_value=False):
            await update_config(tmp_path, key="llm.api_key", value="sk-ant-real")

        with (
            patch.object(keyring_store, "is_keyring_available", return_value=True),
            patch.object(keyring_store, "migrate_plaintext_to_keyring", return_value=False),
        ):
            result = await migrate_secret_to_keyring(tmp_path, "llm.api_key")

        assert "error" in result
        async with await get_session(project_dir=tmp_path) as session:
            db_value = await get_setting(session, "llm.api_key")
        assert db_value == "sk-ant-real"

    async def test_rejects_non_secret_key(self, tmp_path) -> None:
        from sova.settings.store import migrate_secret_to_keyring

        result = await migrate_secret_to_keyring(tmp_path, "agent.max_budget")
        assert "error" in result

    async def test_rejects_key_outside_resolved_secret_keys(self, tmp_path) -> None:
        from sova.llm import keyring_store
        from sova.settings.store import migrate_secret_to_keyring

        with patch.object(keyring_store, "is_keyring_available", return_value=True):
            result = await migrate_secret_to_keyring(tmp_path, "mcp.token_secret")
        assert "error" in result

    async def test_rejects_when_keyring_unavailable(self, tmp_path) -> None:
        from sova.llm import keyring_store
        from sova.settings.store import migrate_secret_to_keyring

        with patch.object(keyring_store, "is_keyring_available", return_value=False):
            result = await migrate_secret_to_keyring(tmp_path, "llm.api_key")
        assert "error" in result

    async def test_rejects_when_nothing_stored(self, tmp_path) -> None:
        from sova.llm import keyring_store
        from sova.settings.store import migrate_secret_to_keyring

        with patch.object(keyring_store, "is_keyring_available", return_value=True):
            result = await migrate_secret_to_keyring(tmp_path, "llm.api_key")
        assert "error" in result


class TestSaveSettingToToml:
    """Tests for _save_setting_to_toml error paths."""

    def test_tomlkit_import_error(self, tmp_path) -> None:
        toml_file = tmp_path / "sova.toml"
        toml_file.write_text("[agent]\nmax_budget = 10\n")

        from sova.settings.store import _save_setting_to_toml

        with patch.dict("sys.modules", {"tomlkit": None}):
            result = _save_setting_to_toml(tmp_path, "agent.max_budget", 25)
        assert result is False

    def test_toml_write_exception(self, tmp_path) -> None:
        toml_file = tmp_path / "sova.toml"
        toml_file.write_text("[agent]\nmax_budget = 10\n")

        from sova.settings.store import _save_setting_to_toml

        with (
            patch("sova.settings.store.get_config_file_path", return_value=tmp_path / "sova.toml"),
            patch("tomlkit.parse", side_effect=RuntimeError("corrupt")),
        ):
            result = _save_setting_to_toml(tmp_path, "agent.max_budget", 25)
        assert result is False


class TestValidationDetail:
    """``config_errors.validation_detail()``: the readable message for a config that fails validation."""

    @pytest.mark.parametrize("exc", [RuntimeError("something went wrong"), Exception("oops")])
    def test_any_other_error_has_no_detail(self, exc: Exception) -> None:
        from sova.dashboard.config_errors import validation_detail

        assert validation_detail(exc) is None


class TestSettingsRouterErrors:
    """Router-level tests for settings API error and validation paths."""

    @pytest.fixture()
    async def client(self, reset_db_rows, dashboard_app):
        from httpx import ASGITransport, AsyncClient

        app = dashboard_app
        transport = ASGITransport(app=app, raise_app_exceptions=False)
        async with AsyncClient(transport=transport, base_url="http://test") as c:
            yield c

    async def test_unloadable_config_is_reported_in_the_payload(self, client, monkeypatch) -> None:
        """The service answers a config it cannot load with its own payload, so neither route errors."""

        def raise_missing(*_a, **_kw):
            raise FileNotFoundError("sova.toml")

        monkeypatch.setattr("sova.settings.store.load_config", raise_missing)
        flat = await client.get("/api/settings/config")
        grouped = await client.get("/api/settings/config/grouped")

        assert flat.status_code == 200
        assert flat.json()["config"]["_error"] == "No configuration found"
        assert grouped.status_code == 200
        assert grouped.json()["error"] == "No configuration found"

    async def test_migrate_secret_success(self, client, monkeypatch) -> None:
        async def fake_migrate(*_a, **_kw):
            return {"status": "ok", "key": "llm.api_key"}

        monkeypatch.setattr("sova.settings.store.migrate_secret_to_keyring", fake_migrate)
        resp = await client.post(
            "/api/settings/config/migrate-secret",
            json={"key": "llm.api_key"},
            headers=_csrf_request_headers(client),
        )
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok", "key": "llm.api_key"}


class TestGetConfigAndPersona:
    def test_get_detected_persona_returns_none_on_error(self, tmp_path) -> None:
        from sova.dashboard.services.settings_service import get_detected_persona

        with patch("sova.knowledge.personas.detect_persona", side_effect=OSError("unreadable")):
            assert get_detected_persona(tmp_path) is None


class TestBuildInstallationDiff:
    """Tests for settings_service.build_installation_diff()."""

    @pytest.fixture
    def canonical_dir(self, tmp_path: Path) -> Path:
        cmd_dir = tmp_path / "canonical" / "commands"
        cmd_dir.mkdir(parents=True)
        (cmd_dir / "develop.md").write_text(
            "---\nname: develop\ndescription: Develop.\nuser-invocable: true\ncategory: core\n---\n\nDevelop it.\n"
        )
        (cmd_dir / "standup.md").write_text(
            "---\nname: standup\ndescription: Standup.\nuser-invocable: true\ncategory: management\n---\n\nStand up.\n"
        )
        return cmd_dir

    @pytest.fixture
    def project_dir(self, tmp_path: Path) -> Path:
        project = tmp_path / "project"
        (project / ".claude" / "commands").mkdir(parents=True)
        return project

    @pytest.fixture
    def cfg(self):
        from sova.config.models import ProjectConfig

        return ProjectConfig()

    def _patch_canonical(self, monkeypatch, canonical_dir: Path) -> None:
        monkeypatch.setattr("sova.commands.catalog.get_canonical_dir", lambda: canonical_dir)

    def test_source_unavailable_when_canonical_dir_missing(self, monkeypatch, project_dir, cfg) -> None:
        from sova.dashboard.services.settings_service import build_installation_diff

        monkeypatch.setattr("sova.commands.catalog.get_canonical_dir", lambda: Path("/nonexistent/canonical/dir"))

        result = build_installation_diff(project_dir, cfg)
        assert result.source_available is False
        assert result.files == []

    def test_new_command_not_yet_installed(self, monkeypatch, canonical_dir, project_dir, cfg) -> None:
        from sova.dashboard.services.settings_service import build_installation_diff

        self._patch_canonical(monkeypatch, canonical_dir)

        result = build_installation_diff(project_dir, cfg)
        names_by_status = {f.filename: f.status for f in result.files}
        assert names_by_status["develop.md"] == "new"
        assert names_by_status["standup.md"] == "new"

        entry = next(f for f in result.files if f.filename == "develop.md")
        assert entry.category == "command"
        assert entry.local_content is None
        assert "Develop it." in entry.canonical_content

    def test_upstream_only_when_canonical_changed_and_local_untouched(
        self, monkeypatch, canonical_dir, project_dir, cfg
    ) -> None:
        from sova.commands.distribution import install_commands
        from sova.dashboard.services.settings_service import build_installation_diff

        self._patch_canonical(monkeypatch, canonical_dir)
        commands_dir = project_dir / ".claude" / "commands"
        install_commands(canonical_dir, commands_dir, cfg)

        (canonical_dir / "develop.md").write_text(
            "---\nname: develop\ndescription: Develop.\nuser-invocable: true\ncategory: core\n---\n\nNew develop.\n"
        )

        result = build_installation_diff(project_dir, cfg)
        entry = next(f for f in result.files if f.filename == "develop.md")
        assert entry.status == "upstream_only"
        assert "New develop." in entry.canonical_content
        assert "Develop it." in entry.local_content

    def test_local_modified_when_only_local_changed(self, monkeypatch, canonical_dir, project_dir, cfg) -> None:
        from sova.commands.distribution import install_commands
        from sova.dashboard.services.settings_service import build_installation_diff

        self._patch_canonical(monkeypatch, canonical_dir)
        commands_dir = project_dir / ".claude" / "commands"
        install_commands(canonical_dir, commands_dir, cfg)

        (commands_dir / "develop.md").write_text("# Locally customized only\n")

        result = build_installation_diff(project_dir, cfg)
        entry = next(f for f in result.files if f.filename == "develop.md")
        assert entry.status == "local_modified"

    def test_local_only_unmanaged_file(self, monkeypatch, canonical_dir, project_dir, cfg) -> None:
        from sova.commands.distribution import install_commands
        from sova.dashboard.services.settings_service import build_installation_diff

        self._patch_canonical(monkeypatch, canonical_dir)
        commands_dir = project_dir / ".claude" / "commands"
        install_commands(canonical_dir, commands_dir, cfg)

        (commands_dir / "request-review.md").write_text("# SOVA-only command\n")

        result = build_installation_diff(project_dir, cfg)
        entry = next(f for f in result.files if f.filename == "request-review.md")
        assert entry.status == "local_only"
        assert entry.canonical_content is None
        assert "SOVA-only command" in entry.local_content

    def test_deleted_locally_file_is_local_only(self, monkeypatch, canonical_dir, project_dir, cfg) -> None:
        """A file deleted from disk locally surfaces as "local_only" per the spec's
        seven-value status contract, not a separate "deleted_locally" status."""
        from sova.commands.distribution import install_commands
        from sova.dashboard.services.settings_service import build_installation_diff

        self._patch_canonical(monkeypatch, canonical_dir)
        commands_dir = project_dir / ".claude" / "commands"
        install_commands(canonical_dir, commands_dir, cfg)

        (commands_dir / "develop.md").unlink()

        result = build_installation_diff(project_dir, cfg)
        entry = next(f for f in result.files if f.filename == "develop.md")
        assert entry.status == "local_only"
        assert entry.canonical_content is None
        assert entry.local_content is None

    def test_new_canonical_file_colliding_with_unmanaged_local_is_a_single_conflict(
        self, monkeypatch, canonical_dir, project_dir, cfg
    ) -> None:
        """A brand-new canonical file sharing a name with an existing unmanaged local file
        must not be reported as a safe "new" install (which would silently overwrite the
        local file) and must not appear twice (once as "new", once as "local_only")."""
        from sova.commands.distribution import install_commands
        from sova.dashboard.services.settings_service import build_installation_diff

        self._patch_canonical(monkeypatch, canonical_dir)
        commands_dir = project_dir / ".claude" / "commands"
        install_commands(canonical_dir, commands_dir, cfg)

        (commands_dir / "new-thing.md").write_text("# My own local command\n")
        (canonical_dir / "new-thing.md").write_text(
            "---\nname: new-thing\ndescription: New.\nuser-invocable: true\ncategory: core\n---\n\nCanonical.\n"
        )

        result = build_installation_diff(project_dir, cfg)
        matches = [f for f in result.files if f.filename == "new-thing.md"]
        assert len(matches) == 1
        entry = matches[0]
        assert entry.status == "conflict"
        assert "My own local command" in entry.local_content
        assert "Canonical." in entry.canonical_content

    def test_new_canonical_file_colliding_with_local_file_without_manifest_is_conflict(
        self, monkeypatch, canonical_dir, project_dir, cfg
    ) -> None:
        """Without a manifest (no prior install), reverse.unmanaged is always empty
        (_reverse_diff_files returns early), so the unmanaged_local check alone can't
        catch a same-named local file. A direct is_file() check on target_dir must
        still classify it as a conflict, not silently overwrite it as "new"."""
        from sova.dashboard.services.settings_service import build_installation_diff

        self._patch_canonical(monkeypatch, canonical_dir)
        commands_dir = project_dir / ".claude" / "commands"
        commands_dir.mkdir(parents=True, exist_ok=True)
        (commands_dir / "develop.md").write_text("# Pre-existing local file, never installed\n")

        result = build_installation_diff(project_dir, cfg)
        matches = [f for f in result.files if f.filename == "develop.md"]
        assert len(matches) == 1
        entry = matches[0]
        assert entry.status == "conflict"
        assert "Pre-existing local file" in entry.local_content

    def test_canonical_removed_with_empty_local_file_still_reports_removed(
        self, monkeypatch, canonical_dir, project_dir, cfg
    ) -> None:
        """A canonical file removed upstream must surface as "removed" even when the
        installed file happens to be empty, which would otherwise make the equal-content
        shortcut (both sides "") misclassify it as clean and hide the removal."""
        from sova.commands.distribution import install_commands
        from sova.dashboard.services.settings_service import build_installation_diff

        self._patch_canonical(monkeypatch, canonical_dir)
        commands_dir = project_dir / ".claude" / "commands"
        install_commands(canonical_dir, commands_dir, cfg)

        (canonical_dir / "standup.md").unlink()
        (commands_dir / "standup.md").write_text("")

        result = build_installation_diff(project_dir, cfg)
        entry = next(f for f in result.files if f.filename == "standup.md")
        assert entry.status == "removed"
        assert entry.canonical_content is None

    def test_render_equal_content_is_omitted_as_clean(self, monkeypatch, canonical_dir, project_dir, cfg) -> None:
        """A hash-drifted file whose rendered canonical content matches local exactly is clean, not a conflict."""
        from sova.commands.distribution import install_commands
        from sova.dashboard.services.settings_service import build_installation_diff

        self._patch_canonical(monkeypatch, canonical_dir)
        commands_dir = project_dir / ".claude" / "commands"
        install_commands(canonical_dir, commands_dir, cfg)

        rendered = (canonical_dir / "develop.md").read_text()
        # Local disk content now differs from the manifest hash (drift is detected),
        # but it is byte-identical to what a sync would write.
        (commands_dir / "develop.md").write_text(rendered)
        # Force a manifest/hash mismatch without changing the rendered content by
        # tampering with the manifest hash directly.
        import json

        manifest_path = commands_dir / ".sova-manifest.json"
        data = json.loads(manifest_path.read_text())
        data["commands"]["develop.md"]["hash"] = "deadbeefdeadbeef"
        manifest_path.write_text(json.dumps(data))

        result = build_installation_diff(project_dir, cfg)
        assert all(f.filename != "develop.md" for f in result.files)


async def _store_rows(project_dir: Path, rows: dict[str, object]) -> None:
    """Write raw project_settings rows, as `sova config set` or an older SOVA version left them."""
    from sova.config.db_loader import save_setting
    from sova.db.session import get_session

    async with await get_session(project_dir=project_dir) as session, session.begin():
        for key, value in rows.items():
            await save_setting(session, key, value)
    from sova.config.loader import invalidate_config_cache

    invalidate_config_cache(project_dir)


async def _stored_keys(project_dir: Path) -> set[str]:
    from sqlalchemy import select

    from sova.db.models import ProjectSetting
    from sova.db.session import get_session

    async with await get_session(project_dir=project_dir) as session:
        return set((await session.execute(select(ProjectSetting.key))).scalars())


def _entry(payload: dict, key: str) -> dict:
    for group in payload["groups"]:
        for setting in group["settings"]:
            if setting["key"] == key:
                return setting
    raise AssertionError(f"{key} missing from the grouped payload")


def _make_linked_worktree(tmp_path: Path) -> tuple[Path, Path]:
    """A git repository plus a linked worktree of it, isolated from the caller's git environment."""
    import os
    import subprocess

    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update({"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"})
    git = ["git", "-c", "user.email=t@example.com", "-c", "user.name=t", "-c", "commit.gpgsign=false"]
    main = tmp_path.resolve() / "main"
    main.mkdir()
    subprocess.run([*git, "init", "-q"], cwd=main, check=True, env=env)
    subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "init"], cwd=main, check=True, env=env)
    worktree = main / ".claude" / "worktrees" / "1"
    subprocess.run([*git, "worktree", "add", "-q", "-b", "wt", str(worktree)], cwd=main, check=True, env=env)
    return main, worktree


@pytest.mark.usefixtures("_dispose_project_engines")
class TestJiraKeychainCredential:
    async def test_worktree_resolves_token_through_primary_checkout(self, tmp_path: Path) -> None:
        """A linked worktree carries no settings database: load_config() uses the primary checkout's."""
        from sova.config.loader import load_config
        from sova.config.root import resolve_config_root
        from sova.llm.keyring_store import SENTINEL, scoped_secret_name

        main, worktree = _make_linked_worktree(tmp_path)
        await _store_rows(
            main,
            {"task_source.type": "jira", "task_source.jira_api_token": SENTINEL},
        )
        scoped_name = scoped_secret_name("task_source.jira_api_token", main, "jira")
        resolve_config_root.cache_clear()
        try:
            with patch(
                "sova.llm.keyring_store.get_secret",
                side_effect=lambda name: "token" if name == scoped_name else None,
            ):
                assert load_config(worktree).task_source.jira_api_token == "token"
                from sova.settings.store import _get_raw_config

                assert _get_raw_config(worktree)["task_source.jira_api_token"] == SENTINEL
        finally:
            resolve_config_root.cache_clear()

    async def test_missing_keychain_entry_logs_warning_without_token(self, tmp_path: Path) -> None:
        from sova.config import loader
        from sova.llm.keyring_store import SENTINEL

        project_dir = tmp_path / "jira-project"
        await _store_rows(project_dir, {"task_source.type": "jira", "task_source.jira_api_token": SENTINEL})
        with (
            patch("sova.llm.keyring_store.get_secret", return_value=None),
            patch.object(loader.log, "warning") as warning,
        ):
            loader.load_config(project_dir)
        warning.assert_called_once()
        # The Jira key keeps the event name it logged before the SMTP password joined it (#1381), so log
        # alerts keyed on it keep firing.
        assert warning.call_args.args[0] == "loader.jira_token_keychain_entry_missing"
        assert warning.call_args.kwargs["key"] == "task_source.jira_api_token"


_SMTP_KEY = "notification.email_smtp_password"


@pytest.mark.usefixtures("_dispose_project_engines")
class TestSmtpPasswordKeychainCredential:
    """The SMTP password moves into the keyring and load_config() resolves it for the notifier (#1381)."""

    async def test_raw_config_reports_unreadable_stored_settings_not_a_plaintext_password(self, tmp_path: Path) -> None:
        """With the rows unreadable the marker cannot be restored: say so, never report the password as plaintext."""
        from sova.llm.keyring_store import SENTINEL
        from sova.settings.store import _get_raw_config, get_secret_locations

        await _store_rows(tmp_path, {_SMTP_KEY: SENTINEL})
        with (
            patch("sova.llm.keyring_store.get_secret", return_value="real-secret"),
            patch("sova.config.db_loader.read_stored_settings", return_value=None),
        ):
            raw = _get_raw_config(tmp_path)

        assert raw == {"_error": "Stored settings could not be read"}
        assert get_secret_locations(tmp_path, raw=raw) == {}

    async def test_legacy_plaintext_row_still_loads_without_a_keychain_lookup(self, tmp_path: Path) -> None:
        """An install upgraded from before #1381 keeps a plaintext row (rows are never migrated); it must still load."""
        from sova.config import loader

        await _store_rows(tmp_path, {_SMTP_KEY: "legacy-plain"})
        with (
            patch("sova.llm.keyring_store.get_secret") as get_secret,
            patch.object(loader.log, "warning") as warning,
        ):
            cfg = loader.load_config(tmp_path)

        assert cfg.notification.email_smtp_password == "legacy-plain"
        get_secret.assert_not_called()
        warning.assert_not_called()

    async def test_a_resolved_password_is_cached_without_a_second_lookup(self, tmp_path: Path) -> None:
        from sova.config import loader
        from sova.llm.keyring_store import SENTINEL

        await _store_rows(tmp_path, {_SMTP_KEY: SENTINEL})
        with patch("sova.llm.keyring_store.get_secret", return_value="real-secret") as get_secret:
            first = loader.load_config(tmp_path)
            second = loader.load_config(tmp_path)

        assert first.notification.email_smtp_password == second.notification.email_smtp_password == "real-secret"
        get_secret.assert_called_once()

    async def test_an_unresolved_marker_is_retried_once_its_short_window_ends(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A locked keychain reads like a missing entry, so the empty password must not outlive the lock."""
        from sova.config import loader
        from sova.llm.keyring_store import SENTINEL

        await _store_rows(tmp_path, {_SMTP_KEY: SENTINEL})
        monkeypatch.setattr(loader, "_UNRESOLVED_SECRET_RETRY_SECONDS", 0.0)
        with patch("sova.llm.keyring_store.get_secret", side_effect=[None, "unlocked-secret"]) as get_secret:
            locked = loader.load_config(tmp_path)
            unlocked = loader.load_config(tmp_path)

        assert locked.notification.email_smtp_password == ""
        assert unlocked.notification.email_smtp_password == "unlocked-secret"
        assert get_secret.call_count == 2


@pytest.mark.usefixtures("_dispose_project_engines")
class TestGroupedSettingFlags:
    """GET /settings/config/grouped tells the page each setting's default, whether a value is stored for this
    project and whether a SOVA_ environment variable overrides it (#1463)."""

    @pytest.fixture(autouse=True)
    def _fresh_defaults(self) -> Iterator[None]:
        """The defaults are cached process-wide: a test must neither read another's nor leave its own behind."""
        from sova.settings import store

        store._default_values.cache_clear()
        yield
        store._default_values.cache_clear()

    def test_an_unset_quota_limit_is_reported_as_unset(self) -> None:
        """coderabbit_quota.reviews_per_hour stays None until stored (the plan and stars derive the limit), so the
        page neither calls a filled-in 1 the default nor shows a change from it."""
        from sova.config.models import ProjectConfig
        from sova.settings.store import default_values

        assert default_values()["coderabbit_quota.reviews_per_hour"] is None
        assert ProjectConfig().coderabbit_quota.reviews_per_hour is None

    async def test_an_empty_section_variable_is_no_override(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The loader treats an empty SOVA_<SECTION>_<FIELD> as unset, so the page must too."""
        from sova.settings.store import get_grouped_settings

        monkeypatch.setenv("SOVA_AGENT_MODEL", "")
        assert _entry(get_grouped_settings(tmp_path), "agent.model")["env_var"] == ""

    async def test_a_stored_row_no_setting_reads_is_listed_as_leftover(self, tmp_path: Path) -> None:
        from sova.settings.store import get_grouped_settings

        await _store_rows(tmp_path, {"old_section.removed_field": True, "max_parallel_agents": 3})
        payload = get_grouped_settings(tmp_path)

        assert payload["leftover"] == [{"key": "old_section.removed_field", "value": True}]

    async def test_a_field_the_loader_reads_without_a_registry_entry_is_not_a_leftover(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The registry is a subset of the config: such a row is live and must not offer a removal."""
        from sova.config.settings_meta import META_BY_KEY
        from sova.settings import store

        unregistered = "agent.max_budget"
        monkeypatch.delitem(META_BY_KEY, unregistered)
        await _store_rows(tmp_path, {unregistered: 30})
        payload = store.get_grouped_settings(tmp_path)

        assert unregistered not in [row["key"] for row in payload["leftover"]]
        result = await store.reset_config(tmp_path, key=unregistered)
        assert result.get("unknown") is True
        assert unregistered in await _stored_keys(tmp_path)

    def test_a_row_below_a_scalar_is_not_read(self) -> None:
        """Nothing reads max_parallel_agents.x, while the entries of a dict-valued setting are read."""
        from sova.settings.store import config_reads_row

        assert not config_reads_row("max_parallel_agents.x")
        assert not config_reads_row("supervisor.enabled.old")
        assert config_reads_row("llm.routing.develop")
        assert config_reads_row("roles.nicknames.a")

    async def test_secrets_stay_masked(self, tmp_path: Path) -> None:
        from sova.settings.store import get_grouped_settings

        await _store_rows(tmp_path, {"task_source.jira_api_token": "real-token-value"})
        entry = _entry(get_grouped_settings(tmp_path), "task_source.jira_api_token")

        assert entry["stored"] is True
        assert "real-token-value" not in repr(entry)


@pytest.mark.usefixtures("_dispose_project_engines")
class TestResetConfig:
    """Reset to default deletes the stored value, so the default applies again (#1463)."""

    async def test_a_top_level_value_in_the_project_table_is_removed_too(self, tmp_path: Path) -> None:
        """The loader maps sova.toml's [project] table onto top-level fields, so Reset must look there."""
        from sova.config.loader import load_config
        from sova.settings.store import reset_config

        (tmp_path / "sova.toml").write_text("[project]\nmax_parallel_agents = 3\n", encoding="utf-8")
        await _store_rows(tmp_path, {"max_parallel_agents": 3})

        result = await reset_config(tmp_path, key="max_parallel_agents")

        assert "max_parallel_agents" not in (tmp_path / "sova.toml").read_text(encoding="utf-8")
        assert "warning" not in result
        assert load_config(tmp_path).max_parallel_agents == result["value"] != 3

    async def test_a_toml_key_that_could_not_be_removed_is_reported_as_such(self, tmp_path: Path) -> None:
        from sova.settings.store import reset_config

        await _store_rows(tmp_path, {"max_parallel_agents": 3})
        (tmp_path / "sova.toml").write_text("max_parallel_agents = 5\n", encoding="utf-8")
        with patch("sova.settings.store._remove_setting_from_toml", return_value=False):
            result = await reset_config(tmp_path, key="max_parallel_agents")

        assert result["value"] == 5
        assert "could not be removed from sova.toml" in result["warning"]

    def test_removing_a_key_from_toml_reports_whether_it_worked(self, tmp_path: Path) -> None:
        from sova.settings.store import _remove_setting_from_toml

        (tmp_path / "sova.toml").write_text("max_parallel_agents = 5\n", encoding="utf-8")
        assert _remove_setting_from_toml(tmp_path, "max_parallel_agents") is True
        assert _remove_setting_from_toml(tmp_path, "max_parallel_agents") is True, "an absent key is not a failure"
        (tmp_path / "sova.toml").write_text("max_parallel_agents = = 5\n", encoding="utf-8")
        assert _remove_setting_from_toml(tmp_path, "max_parallel_agents") is False

    async def test_a_keyring_backed_secret_loses_its_row_and_its_keychain_entry(self, tmp_path: Path) -> None:
        from sova.settings.store import reset_config

        await _store_rows(tmp_path, {"llm.provider": "anthropic", "llm.api_key": "sk-stored-in-db"})
        with patch("sova.llm.keyring_store.delete_secret", return_value=True) as delete_secret:
            result = await reset_config(tmp_path, key="llm.api_key")

        assert result["status"] == "ok"
        assert result["value"] == ""
        assert "llm.api_key" not in await _stored_keys(tmp_path)
        assert delete_secret.called, "the keychain entry behind the secret was left in place"

    async def test_a_whole_section_variable_overrides_every_key_under_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The loader replaces a whole section from SOVA_<SECTION>, so nothing under it can be reset here."""
        from sova.settings.store import reset_config

        await _store_rows(tmp_path, {"agent.max_budget": 30})
        monkeypatch.setenv("SOVA_AGENT", "{}")

        result = await reset_config(tmp_path, key="agent.max_budget")

        assert result.get("env_var") == "SOVA_AGENT"
        assert "agent.max_budget" in await _stored_keys(tmp_path)

    async def test_a_leftover_row_can_be_removed(self, tmp_path: Path) -> None:
        from sova.settings.store import reset_config

        await _store_rows(tmp_path, {"old_section.removed_field": 1})
        result = await reset_config(tmp_path, key="old_section.removed_field")

        assert result["status"] == "ok"
        assert await _stored_keys(tmp_path) == set()

    async def test_an_unreadable_database_is_not_reported_as_an_unknown_key(self, tmp_path: Path) -> None:
        from sova.settings.store import reset_config

        with (
            patch("sova.config.db_loader.read_stored_settings", return_value=None),
            patch("sova.config.db_loader.config_db_unreadable_reason", return_value="database is locked"),
        ):
            result = await reset_config(tmp_path, key="old_section.removed_field")

        assert "unknown" not in result
        assert "database is locked" in result["error"]

    async def test_an_unknown_key_that_is_not_stored_is_refused(self, tmp_path: Path) -> None:
        from sova.settings.store import reset_config

        result = await reset_config(tmp_path, key="no_such.setting")
        assert result["unknown"] is True
        assert "Unknown setting" in result["error"]
