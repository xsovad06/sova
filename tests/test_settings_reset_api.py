"""The Settings page's grouped payload and its Reset to default route (#1463).

Runs the real router and settings service against a file database for the startup project (single-project mode,
the server started from another directory), as tests/test_settings_single_project_roundtrip.py does: reads and
resets must resolve the same project as saves.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from unittest.mock import patch

import pytest
from httpx import ASGITransport, AsyncClient

from tests.conftest import csrf_request_headers as _csrf_request_headers

pytestmark = pytest.mark.usefixtures("migrated_db_from_template")


@pytest.fixture
async def startup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[tuple[AsyncClient, Path]]:
    from sova.config.loader import invalidate_config_cache
    from sova.dashboard.app import create_app
    from sova.db.session import close_db, init_db_for_project
    from sova.runs import pool as agent_pool
    from sova.settings import store

    project = tmp_path / "startup-project"
    elsewhere = tmp_path / "elsewhere"
    (project / ".claude").mkdir(parents=True)
    elsewhere.mkdir()
    monkeypatch.delenv("SOVA_DATABASE_URL", raising=False)
    monkeypatch.chdir(elsewhere)
    # create_app() installs the pool's default project dir: monkeypatch puts back whatever it was, including unset,
    # so a later test never meets a directory that tmp_path has deleted.
    monkeypatch.setattr(agent_pool, "_default_project_dir", agent_pool.get_default_project_dir())
    store._default_values.cache_clear()
    await init_db_for_project(project)
    app = create_app(project_dir=project)
    invalidate_config_cache()
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            yield client, project
    finally:
        invalidate_config_cache()
        store._default_values.cache_clear()
        await close_db()


def _setting(payload: dict, key: str) -> dict:
    return next(s for g in payload["groups"] for s in g["settings"] if s["key"] == key)


async def _save(client: AsyncClient, key: str, value: object) -> None:
    res = await client.post(
        "/api/settings/config", json={"key": key, "value": value}, headers=_csrf_request_headers(client)
    )
    assert res.status_code == 200, res.text
    assert "error" not in res.json(), res.text


class TestGroupedPayload:
    async def test_carries_default_stored_and_environment_flags(
        self, startup: tuple[AsyncClient, Path], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client, _project = startup
        await _save(client, "max_parallel_agents", 5)
        monkeypatch.setenv("SOVA_AGENT_MODEL", "env-model")

        payload = (await client.get("/api/settings/config/grouped")).json()

        limit = _setting(payload, "max_parallel_agents")
        assert (limit["value"], limit["stored"], limit["env_var"]) == (5, True, "")
        assert limit["default"] != 5
        model = _setting(payload, "agent.model")
        assert (model["value"], model["env_var"], model["stored"]) == ("env-model", "SOVA_AGENT_MODEL", False)
        assert payload["leftover"] == []
        assert "keyring_available" in payload

    async def test_every_group_returned_has_a_section(self, startup: tuple[AsyncClient, Path]) -> None:
        """Every group the payload returns sits in one of the page's sections, and each group in exactly one.

        Key by key, that every setting can be found is checked under node on this same payload, in
        tests/test_settings_page_js.py (test_every_setting_of_the_real_payload_is_reachable_by_search).
        """
        from sova.config.settings_meta import GROUP_ORDER, SECTIONS

        assert sorted(g for groups in SECTIONS.values() for g in groups) == sorted(GROUP_ORDER)
        client, _project = startup
        payload = (await client.get("/api/settings/config/grouped")).json()
        placed = {gid for groups in SECTIONS.values() for gid in groups}

        assert payload["groups"]
        assert [g["id"] for g in payload["groups"] if g["id"] not in placed] == []


class TestResetRoute:
    async def test_needs_the_csrf_pair(self, startup: tuple[AsyncClient, Path]) -> None:
        client, _project = startup
        res = await client.post("/api/settings/config/reset", json={"key": "max_parallel_agents"})
        assert res.status_code == 403

    async def test_deletes_the_stored_value_and_answers_with_the_default(
        self, startup: tuple[AsyncClient, Path]
    ) -> None:
        client, _project = startup
        await _save(client, "max_parallel_agents", 5)
        default = _setting((await client.get("/api/settings/config/grouped")).json(), "max_parallel_agents")["default"]

        res = await client.post(
            "/api/settings/config/reset", json={"key": "max_parallel_agents"}, headers=_csrf_request_headers(client)
        )

        assert res.status_code == 200, res.text
        assert res.json()["value"] == default
        after = _setting((await client.get("/api/settings/config/grouped")).json(), "max_parallel_agents")
        assert (after["value"], after["stored"]) == (default, False)

    async def test_a_setting_set_by_the_environment_is_refused(
        self, startup: tuple[AsyncClient, Path], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client, _project = startup
        await _save(client, "agent.model", "claude-sonnet-5-5")
        monkeypatch.setenv("SOVA_AGENT_MODEL", "env-model")

        res = await client.post(
            "/api/settings/config/reset", json={"key": "agent.model"}, headers=_csrf_request_headers(client)
        )

        assert res.status_code == 409
        assert "SOVA_AGENT_MODEL" in res.json()["detail"]
        assert _setting((await client.get("/api/settings/config/grouped")).json(), "agent.model")["stored"] is True

    async def test_an_unknown_key_is_not_found(self, startup: tuple[AsyncClient, Path]) -> None:
        client, _project = startup
        res = await client.post(
            "/api/settings/config/reset", json={"key": "no_such.setting"}, headers=_csrf_request_headers(client)
        )
        assert res.status_code == 404
        assert "Unknown setting" in res.json()["detail"]

    async def test_resetting_the_whole_routing_table_deletes_every_route_and_the_legacy_row(
        self, startup: tuple[AsyncClient, Path]
    ) -> None:
        import json

        from sqlalchemy import select

        from sova.config.loader import invalidate_config_cache, load_config
        from sova.db.models import ProjectSetting
        from sova.db.session import get_session

        client, project = startup
        async with await get_session(project_dir=project) as session, session.begin():
            for key, value in {
                "llm.routing.review": "claude-opus-5-5",
                "llm.routing.develop": "claude-sonnet-5-5",
                "llm.routing": {"triage": "claude-haiku-5-5"},
            }.items():
                session.add(ProjectSetting(key=key, value=json.dumps(value)))
        invalidate_config_cache(project)

        res = await client.post(
            "/api/settings/config/reset", json={"key": "llm.routing"}, headers=_csrf_request_headers(client)
        )

        assert res.status_code == 200, res.text
        async with await get_session(project_dir=project) as session:
            left = (await session.execute(select(ProjectSetting.key))).scalars().all()
        assert [key for key in left if key.startswith("llm.routing")] == []
        assert load_config(project).llm.routing == {}

    @pytest.mark.parametrize(
        ("key", "applied_as"),
        [("max_parallel_agents", "max_parallel_agents"), ("llm.routing.review", "llm.routing")],
    )
    async def test_a_reset_applies_the_update_like_a_save(
        self, startup: tuple[AsyncClient, Path], monkeypatch: pytest.MonkeyPatch, key: str, applied_as: str
    ) -> None:
        """A reset changes the value in effect just as a save does, so running components hear about it."""
        from sova.dashboard.routers import settings as settings_router

        client, _project = startup
        if applied_as == "llm.routing":
            step = await client.post(
                "/api/settings/models/step",
                json={"step": "review", "model": "claude-opus-5-5"},
                headers=_csrf_request_headers(client),
            )
            assert step.status_code == 200, step.text
        else:
            await _save(client, key, 5)
        seen: list[str] = []

        async def _record(_project_dir: Path, key: str, _result: dict) -> None:
            seen.append(key)

        # The reset route calls the name it imported, so the patch goes where the router looks it up.
        monkeypatch.setattr(settings_router, "apply_config_update", _record)
        res = await client.post("/api/settings/config/reset", json={"key": key}, headers=_csrf_request_headers(client))

        assert res.status_code == 200, res.text
        assert seen == [applied_as]

    async def test_a_save_of_one_route_applies_the_update_as_the_whole_table(
        self, startup: tuple[AsyncClient, Path], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A per-step save reloads what a reset of the same key does."""
        from sova.dashboard.routers import settings as settings_router

        client, _project = startup
        seen: list[str] = []

        async def _record(_project_dir: Path, key: str, _result: dict) -> None:
            seen.append(key)

        monkeypatch.setattr(settings_router, "apply_config_update", _record)
        await _save(client, "llm.routing.review", "claude-opus-5-5")

        assert seen == ["llm.routing"]


class TestResetFailureStatuses:
    @pytest.mark.parametrize(
        ("flags", "status"),
        [
            pytest.param({"unknown": True}, 404, id="unknown"),
            pytest.param({"env_var": "SOVA_X"}, 409, id="env-var"),
            pytest.param({"unavailable": True}, 503, id="unavailable"),
            pytest.param({"unreadable_database": True}, 503, id="unreadable-database"),
            pytest.param({}, 422, id="refused-by-the-consistency-check"),
        ],
    )
    async def test_each_refusal_flag_keeps_its_status_and_detail(
        self, startup: tuple[AsyncClient, Path], flags: dict, status: int
    ) -> None:
        from unittest.mock import AsyncMock

        client, _project = startup
        refusal = {"error": "refused for a reason", **flags}
        with patch("sova.settings.store.reset_config", AsyncMock(return_value=refusal)):
            res = await client.post(
                "/api/settings/config/reset", json={"key": "max_parallel_agents"}, headers=_csrf_request_headers(client)
            )

        assert res.status_code == status
        assert res.json() == {"detail": "refused for a reason"}

    async def test_a_database_failure_is_a_503_a_client_may_retry(self, startup: tuple[AsyncClient, Path]) -> None:
        from unittest.mock import patch

        from sqlalchemy.exc import SQLAlchemyError

        client, _project = startup
        await _save(client, "max_parallel_agents", 5)
        with patch("sova.config.db_loader.delete_setting", side_effect=SQLAlchemyError("down")):
            res = await client.post(
                "/api/settings/config/reset", json={"key": "max_parallel_agents"}, headers=_csrf_request_headers(client)
            )

        assert res.status_code == 503
        assert "Failed to remove the stored value" in res.json()["detail"]

    async def test_an_unreadable_database_is_a_503_not_an_unknown_key(self, startup: tuple[AsyncClient, Path]) -> None:
        from unittest.mock import patch

        client, _project = startup
        with (
            patch("sova.config.db_loader.read_stored_settings", return_value=None),
            patch("sova.config.db_loader.config_db_unreadable_reason", return_value="database is locked"),
        ):
            res = await client.post(
                "/api/settings/config/reset", json={"key": "old.removed"}, headers=_csrf_request_headers(client)
            )

        assert res.status_code == 503
        assert "database is locked" in res.json()["detail"]

    async def test_a_refused_consistency_check_stays_a_422(self, startup: tuple[AsyncClient, Path]) -> None:
        client, _project = startup
        await _save(client, "llm.model", "ollama/qwen3")
        await _save(client, "llm.provider", "ollama")
        res = await client.post(
            "/api/settings/config/reset", json={"key": "llm.model"}, headers=_csrf_request_headers(client)
        )

        assert res.status_code == 422
        assert res.json()["detail"].startswith("Not reset:")


class TestModelsView:
    """The Models view's routes: the model map, writing and deleting a step's row, and Pin (#1463)."""

    @pytest.fixture(autouse=True)
    def _no_model_enumeration(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Short names resolve without the model list here; never enumerate the provider's models in a test."""

        async def no_catalog(_project_dir: Path) -> None:
            raise AssertionError("the model list was fetched although every short name resolves")

        monkeypatch.setattr("sova.dashboard.services.settings_service.llm_catalog", no_catalog)
        for name in ("CLAUDE_CODE_USE_VERTEX", "CLAUDE_CODE_USE_BEDROCK"):
            monkeypatch.delenv(name, raising=False)

    async def test_the_map_shows_each_step_and_the_short_names(self, startup: tuple[AsyncClient, Path]) -> None:
        client, _project = startup
        await _save(client, "roles.researcher_model", "claude-opus-5-5")
        await _save(client, "roles.reviewer_model", "sonnet")
        await _save(client, "agent.model", "opus")

        res = await client.get("/api/settings/models/map")

        assert res.status_code == 200, res.text
        payload = res.json()
        steps = {s["step"]: s for role in payload["roles"] for s in role["steps"]}
        assert (steps["research"]["model"], steps["research"]["source"]) == ("claude-opus-5-5", "role")
        assert {item["key"] for item in payload["short_names"]} >= {"roles.reviewer_model", "agent.model"}
        assert payload["runtime"] == {"name": "claude-code", "honours_model": True}

    async def test_choosing_and_clearing_a_step_model(self, startup: tuple[AsyncClient, Path]) -> None:
        client, _project = startup
        headers = _csrf_request_headers(client)

        res = await client.post(
            "/api/settings/models/step", json={"step": "review", "model": "claude-opus-5-5"}, headers=headers
        )
        assert res.status_code == 200, res.text
        routing = _setting((await client.get("/api/settings/config/grouped")).json(), "llm.routing")
        assert (routing["value"], routing["stored_rows"]) == ({"review": "claude-opus-5-5"}, 1)

        res = await client.post("/api/settings/models/step", json={"step": "review", "model": ""}, headers=headers)
        assert res.status_code == 200, res.text
        routing = _setting((await client.get("/api/settings/config/grouped")).json(), "llm.routing")
        assert (routing["value"], routing["stored"]) == ({}, False)

    async def test_an_unknown_step_is_a_404_with_detail(self, startup: tuple[AsyncClient, Path]) -> None:
        client, _project = startup
        res = await client.post(
            "/api/settings/models/step", json={"step": "deploy", "model": "x"}, headers=_csrf_request_headers(client)
        )
        assert res.status_code == 404
        assert "deploy" in res.json()["detail"]

    async def test_a_database_failure_is_a_503_a_client_may_retry(self, startup: tuple[AsyncClient, Path]) -> None:
        from unittest.mock import patch

        from sqlalchemy.exc import SQLAlchemyError

        client, _project = startup
        with patch("sova.config.db_loader.save_setting", side_effect=SQLAlchemyError("down")):
            res = await client.post(
                "/api/settings/models/step",
                json={"step": "review", "model": "claude-opus-5-5"},
                headers=_csrf_request_headers(client),
            )

        assert res.status_code == 503
        assert "Failed to save the step's model" in res.json()["detail"]

    async def test_writes_need_the_csrf_guard(self, startup: tuple[AsyncClient, Path]) -> None:
        client, _project = startup
        for path, body in (
            ("/api/settings/models/step", {"step": "review", "model": "x"}),
            ("/api/settings/models/pin", {}),
            ("/api/settings/models/profile", {}),
        ):
            assert (await client.post(path, json=body, headers={"Origin": "http://evil.example"})).status_code == 403

    async def test_saving_the_default_profile(self, startup: tuple[AsyncClient, Path]) -> None:
        client, _project = startup
        headers = _csrf_request_headers(client)

        empty = await client.post("/api/settings/models/profile", headers=headers)
        assert empty.status_code == 422
        assert "stores none of the model settings" in empty.json()["detail"]

        await _save(client, "roles.reviewer_model", "claude-opus-5-5")
        saved = await client.post("/api/settings/models/profile", headers=headers)
        assert saved.status_code == 200, saved.text
        assert saved.json()["keys"] == ["roles.reviewer_model"]

        from sova.settings.model_profile import profile_path

        assert saved.json()["path"] == "~/.config/sova/model-profile.json"
        profile_path().write_text("{broken", encoding="utf-8")
        refused = await client.post("/api/settings/models/profile", headers=headers)
        assert refused.status_code == 409

    async def test_pin_all_pins_every_short_name(self, startup: tuple[AsyncClient, Path]) -> None:
        client, _project = startup
        await _save(client, "roles.reviewer_model", "sonnet")

        res = await client.post("/api/settings/models/pin", json={}, headers=_csrf_request_headers(client))

        assert res.status_code == 200, res.text
        assert res.json()["pinned"]["roles.reviewer_model"] == "claude-sonnet-5-6"
        assert (await client.get("/api/settings/models/map")).json()["short_names"] == []

    async def test_an_unloadable_config_is_a_logged_503_not_a_422(self, startup: tuple[AsyncClient, Path]) -> None:
        """A config the server cannot read is its fault, not the request's: a 503 with a fixed detail, logged."""
        client, _project = startup

        with (
            patch("sova.dashboard.services.settings_service.load_config", side_effect=OSError("config unreadable")),
            patch("sova.settings.store.load_config", side_effect=OSError("config unreadable")),
            patch("sova.settings.store.log") as log,
        ):
            res = await client.post("/api/settings/models/pin", json={}, headers=_csrf_request_headers(client))

        assert res.status_code == 503
        assert res.json() == {"detail": "Could not load the configuration"}
        assert "config unreadable" not in res.text
        logged = [call for call in log.warning.call_args_list if call.kwargs.get("exc_info") is True]
        assert {call.args[0] for call in logged} >= {"settings.pin.config_unloadable"}

    async def test_a_loader_bug_is_not_an_unloadable_config(self, startup: tuple[AsyncClient, Path]) -> None:
        """Only the expected load failures are a 503; a RuntimeError from the loader is a bug (the catch-all)."""
        client, _project = startup

        with (
            patch("sova.dashboard.services.settings_service.load_config", side_effect=RuntimeError("loader bug")),
            pytest.raises(RuntimeError, match="loader bug"),
        ):
            await client.post("/api/settings/models/pin", json={}, headers=_csrf_request_headers(client))

    async def test_a_failed_routing_write_still_reloads_the_pins_that_were_stored(
        self, startup: tuple[AsyncClient, Path], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client, _project = startup
        reloaded: list[str] = []

        async def partial(*_args: object, **_kwargs: object) -> dict:
            return {
                "error": "Failed to save the pinned step models (DB unavailable)",
                "pinned": {"oversight.analysis_model": "claude-sonnet-5-5", "llm.routing.review": "claude-opus-5-5"},
                "committed": ["oversight.analysis_model"],
                "unavailable": True,
            }

        async def record(_project_dir: Path, key: str, _result: dict) -> None:
            reloaded.append(key)

        monkeypatch.setattr("sova.settings.store.pin_short_names", partial)
        # The pin route reloads through ``settings_service.reload_pinned()``, which looks the name up in its own module.
        monkeypatch.setattr("sova.dashboard.services.settings_service.apply_config_update", record)

        res = await client.post("/api/settings/models/pin", json={}, headers=_csrf_request_headers(client))

        assert res.status_code == 503
        assert reloaded == ["oversight.analysis_model"]
