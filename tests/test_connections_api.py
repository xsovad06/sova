"""Connections, auth status, reconnect flows and available-models API routes.

Split from tests/test_dashboard.py; see docs/testing-guidelines.md, "Test File Layout".
"""

from __future__ import annotations

import asyncio
import os
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import pytest
from httpx import AsyncClient

from tests.conftest import csrf_request_headers as _csrf_request_headers

# Uses the shared per-worker in-memory DB, emptied before each test
# (see ``tests/conftest.py:reset_db_rows``). A test here that leaves a
# background task touching the DB when its event loop closes (the real
# ``start_agent()`` calls in ``TestDuplicateAgentPrevention``) can invalidate the
# shared connection; the next test's sweep recreates the schema.
pytestmark = pytest.mark.usefixtures("reset_db_rows")


# ---------------------------------------------------------------------------
# Auth status API
# ---------------------------------------------------------------------------


class _FakeAuthProvider:
    """Fake claude-code-shaped provider: exposes get_auth_details()."""

    def __init__(self, authenticated: bool, detail: str, account: dict | None) -> None:
        self._authenticated = authenticated
        self._detail = detail
        self._account = account

    async def check_available(self):
        return self._authenticated, self._detail

    async def get_auth_details(self):
        return self._account


class _FakeNoAuthDetailsProvider:
    """Fake non-claude-code provider: has no get_auth_details() at all."""

    def __init__(self, authenticated: bool, detail: str) -> None:
        self._authenticated = authenticated
        self._detail = detail

    async def check_available(self):
        return self._authenticated, self._detail


def _fake_cfg(provider: str = "claude-code", api_key: str = ""):
    from types import SimpleNamespace

    from sova.config.models import LLMConfig

    return SimpleNamespace(llm=LLMConfig(provider=provider, api_key=api_key, model="claude-sonnet-4-6"))


def _fake_full_cfg(llm_provider: str = "claude-code", agent_runtime: str = "claude-code"):
    """Like _fake_cfg, plus the `agent`/`codex` sections the Connections
    catalog and runtime candidates read (cfg.agent.runtime, cfg.codex)."""
    from types import SimpleNamespace

    from sova.config.models import LLMConfig

    return SimpleNamespace(
        llm=LLMConfig(provider=llm_provider, api_key="", model="claude-sonnet-4-6"),
        agent=SimpleNamespace(runtime=agent_runtime),
        codex=None,
    )


class TestBuildLLMCandidateProviderLegacyFallbackScoping:
    """_build_llm_candidate_provider()'s legacy/db-value fallback must only
    apply to the currently-active provider, never an inactive candidate
    being probed (issue #1148): the legacy unscoped keyring entry and the
    plaintext cfg.llm.api_key database row both belong to whichever
    provider was active when they were written, not to every candidate."""

    def test_inactive_openai_candidate_does_not_use_legacy_fallback(self, tmp_path: Path) -> None:
        from sova.dashboard.services.setup_service import _build_llm_candidate_provider
        from sova.llm import keyring_store
        from sova.llm.litellm_provider import LiteLLMProvider

        cfg = _fake_cfg(provider="anthropic", api_key="sk-anthropic-active-db-value")
        with (
            patch.object(keyring_store, "resolve_secret", wraps=keyring_store.resolve_secret) as mock_resolve,
            patch.object(LiteLLMProvider, "__init__", return_value=None),
        ):
            _build_llm_candidate_provider("openai", cfg, tmp_path)

        mock_resolve.assert_called_once()
        _name, db_value = mock_resolve.call_args[0]
        assert db_value is None
        assert mock_resolve.call_args.kwargs.get("legacy_name") is None


class TestAuthStatusAPI:
    @pytest.fixture(autouse=True)
    def _clear_auth_cache(self):
        from sova.dashboard.services.setup_service import _auth_status_cache

        _auth_status_cache.clear()
        yield
        _auth_status_cache.clear()

    async def test_non_claude_code_provider_has_no_account_field(self, client: AsyncClient) -> None:
        from unittest.mock import patch

        provider = _FakeNoAuthDetailsProvider(True, "ollama available")
        with (
            patch("sova.dashboard.services.setup_service.load_config", return_value=_fake_cfg(provider="ollama")),
            patch("sova.llm.provider.create_provider", return_value=provider),
        ):
            resp = await client.get("/api/auth/status")
        assert resp.status_code == 200
        data = resp.json()
        assert data["provider"] == "ollama"
        assert data["authenticated"] is True
        assert data["account"] is None

    async def test_cache_hit_returns_cached_true(self, client: AsyncClient) -> None:
        from unittest.mock import patch

        provider = _FakeAuthProvider(True, "2.1.259 (user@example.com, max)", None)
        with (
            patch("sova.dashboard.services.setup_service.load_config", return_value=_fake_cfg()) as mock_load,
            patch("sova.llm.provider.create_provider", return_value=provider),
        ):
            first = await client.get("/api/auth/status")
            second = await client.get("/api/auth/status")
        assert first.json()["cached"] is False
        assert second.json()["cached"] is True
        assert second.json()["checked_at"] == first.json()["checked_at"]
        assert mock_load.call_count == 1

    async def test_concurrent_uncached_requests_share_one_probe(self, client: AsyncClient) -> None:
        """Two concurrent requests racing a cold/expired cache must not each
        spawn their own probe: the single-flight lock (mirroring
        coderabbit_quota.py's per-repo lock) makes the second one wait for and
        reuse the first's result instead of duplicating CLI subprocess calls."""
        import asyncio
        from unittest.mock import patch

        probe_count = 0

        class _SlowAuthProvider:
            async def check_available(self):
                nonlocal probe_count
                probe_count += 1
                await asyncio.sleep(0.05)
                return True, "2.1.259 (user@example.com, max)"

        with (
            patch("sova.dashboard.services.setup_service.load_config", return_value=_fake_cfg()),
            patch("sova.llm.provider.create_provider", return_value=_SlowAuthProvider()),
        ):
            first, second = await asyncio.gather(
                client.get("/api/auth/status"),
                client.get("/api/auth/status"),
            )

        assert first.status_code == 200
        assert second.status_code == 200
        assert probe_count == 1
        assert first.json()["authenticated"] is True
        assert second.json()["authenticated"] is True

    async def test_misconfigured_provider_returns_200(self, client: AsyncClient) -> None:
        from unittest.mock import patch

        with (
            patch("sova.dashboard.services.setup_service.load_config", return_value=_fake_cfg(provider="claude-code")),
            patch("sova.llm.provider.create_provider", side_effect=ValueError("Unknown LLM provider")),
        ):
            resp = await client.get("/api/auth/status")
        assert resp.status_code == 200
        data = resp.json()
        assert data["authenticated"] is False
        assert data["account"] is None
        assert "Unknown LLM provider" in data["detail"]

    async def test_config_load_failure_returns_503(self, client: AsyncClient) -> None:
        from unittest.mock import patch

        with patch("sova.dashboard.services.setup_service.load_config", side_effect=RuntimeError("config unreadable")):
            resp = await client.get("/api/auth/status")
        assert resp.status_code == 503
        assert "config unreadable" not in resp.text


class _FakeCatalogProvider:
    """Fake LLM candidate that is available and enumerates a fixed catalog."""

    def __init__(self, models: list) -> None:
        self._models = models

    async def check_available(self):
        return True, "ok"

    async def list_available_models(self, *, allow_probe: bool = True):
        return list(self._models)


class _FakeProcess:
    """Fake asyncio subprocess for reconnect tests: `.wait()` blocks on an Event."""

    def __init__(self) -> None:
        self.returncode: int | None = None
        self.killed = False
        self.terminated = False
        self._event = asyncio.Event()

    async def wait(self) -> int:
        await self._event.wait()
        return self.returncode

    def kill(self) -> None:
        # SIGKILL cannot be ignored, so a killed process always exits; without
        # this, a watcher awaiting wait() after kill() would hang forever.
        self.killed = True
        self.finish(-9)

    def terminate(self) -> None:
        self.terminated = True

    def finish(self, code: int = 0) -> None:
        self.returncode = code
        self._event.set()


@pytest.mark.usefixtures("stub_agent_clis")
class TestConnectionsAPI:
    """Tests for GET/POST /api/connections* (the Connections page backend)."""

    @pytest.fixture(autouse=True)
    def _clear_connection_state(self):
        from sova.dashboard.services.setup_service import _auth_status_cache, _reconnect_sessions

        _auth_status_cache.clear()
        _reconnect_sessions.clear()
        yield
        _auth_status_cache.clear()
        _reconnect_sessions.clear()

    async def test_catalog_lists_every_provider_and_runtime(self, client: AsyncClient) -> None:
        from unittest.mock import patch

        with (
            patch("sova.dashboard.services.setup_service.load_config", return_value=_fake_full_cfg()),
        ):
            resp = await client.get("/api/connections")
        assert resp.status_code == 200
        data = resp.json()
        llm_ids = {c["id"] for c in data["llm_providers"]}
        assert llm_ids == {"claude-code", "anthropic", "openai", "ollama", "vertex", "litellm", "hybrid"}
        runtime_ids = {c["id"] for c in data["runtimes"]}
        assert runtime_ids == {"claude-code", "aider", "codex"}
        active = next(c for c in data["llm_providers"] if c["id"] == "claude-code")
        assert active["active"] is True
        assert "keyring_available" in data
        assert "checked_at" in data

    async def test_catalog_candidate_failure_does_not_break_others(self, client: AsyncClient) -> None:
        """A candidate whose check_available() raises reports unavailable, not a 503."""
        from unittest.mock import patch

        def _boom(_provider_id, _cfg, _project_dir, **_kwargs):
            raise RuntimeError("detonated")

        with (
            patch("sova.dashboard.services.setup_service.load_config", return_value=_fake_full_cfg()),
            patch("sova.dashboard.services.setup_service._build_llm_candidate_provider", side_effect=_boom),
        ):
            resp = await client.get("/api/connections")
        assert resp.status_code == 200
        for candidate in resp.json()["llm_providers"]:
            assert candidate["available"] is False
            assert "detonated" in candidate["detail"]

    def test_catalog_tables_match_config(self) -> None:
        """The Connections catalog re-lists provider/runtime ids that are owned
        elsewhere; pin all three tables so adding one there cannot leave the
        page silently missing it (or offering an optional model field for a
        provider whose model is mandatory)."""
        from typing import get_args

        from sova.config.models import _VENDOR_MODEL_EXAMPLES, AgentConfig, LLMConfig
        from sova.dashboard.services.setup_service import _LLM_MODEL_REQUIRED, _LLM_PROVIDER_LABELS, _RUNTIME_LABELS

        assert set(_LLM_PROVIDER_LABELS) == set(get_args(LLMConfig.model_fields["provider"].annotation))
        assert set(_RUNTIME_LABELS) == set(get_args(AgentConfig.model_fields["runtime"].annotation))
        assert _LLM_MODEL_REQUIRED == frozenset(_VENDOR_MODEL_EXAMPLES)

    async def test_activate_llm_persist_failure_detail_passes_through(self, client: AsyncClient) -> None:
        """update_config_many's error detail reaches the API response verbatim."""
        from unittest.mock import AsyncMock, patch

        provider = _FakeNoAuthDetailsProvider(True, "ok")
        mock_update_many = AsyncMock(return_value={"error": "db is locked"})
        with (
            patch("sova.dashboard.services.setup_service.load_config", return_value=_fake_cfg()),
            patch("sova.dashboard.services.setup_service._build_llm_candidate_provider", return_value=provider),
            patch("sova.settings.store.update_config_many", mock_update_many),
        ):
            resp = await client.post(
                "/api/connections/llm/activate",
                json={"provider": "openai", "model": "gpt-5"},
                headers=_csrf_request_headers(client),
            )
        data = resp.json()
        assert data["status"] == "error"
        assert data["reason"] == "persist_failed"
        assert data["detail"] == "db is locked"

    async def test_validate_llm_missing_model_is_rejected(self, client: AsyncClient) -> None:
        resp = await client.post(
            "/api/connections/llm/validate",
            json={"provider": "openai"},
            headers=_csrf_request_headers(client),
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["ok"] is False
        assert data["reason"] == "missing_model"

    async def test_validate_llm_unknown_provider_is_rejected(self, client: AsyncClient) -> None:
        resp = await client.post(
            "/api/connections/llm/validate",
            json={"provider": "not-a-provider"},
            headers=_csrf_request_headers(client),
        )
        data = resp.json()
        assert data["ok"] is False
        assert data["reason"] == "unknown_provider"

    async def test_validate_llm_not_authenticated(self, client: AsyncClient) -> None:
        from unittest.mock import patch

        provider = _FakeNoAuthDetailsProvider(False, "not logged in")
        with (
            patch("sova.dashboard.services.setup_service.load_config", return_value=_fake_cfg()),
            patch("sova.dashboard.services.setup_service._build_llm_candidate_provider", return_value=provider),
        ):
            resp = await client.post(
                "/api/connections/llm/validate",
                json={"provider": "claude-code"},
                headers=_csrf_request_headers(client),
            )
        data = resp.json()
        assert data == {"ok": False, "reason": "not_authenticated", "detail": "not logged in"}

    async def _validate_with_catalog(self, client: AsyncClient, *, provider: str, model: str, catalog: list) -> dict:
        """Validate *model* against a candidate whose enumeration returns *catalog*."""
        from unittest.mock import patch

        candidate = _FakeCatalogProvider(catalog)
        with (
            patch("sova.dashboard.services.setup_service.load_config", return_value=_fake_cfg()),
            patch("sova.dashboard.services.setup_service._build_llm_candidate_provider", return_value=candidate),
        ):
            resp = await client.post(
                "/api/connections/llm/validate",
                json={"provider": provider, "model": model},
                headers=_csrf_request_headers(client),
            )
        return resp.json()

    async def test_validate_llm_unknown_model_is_advisory_not_a_rejection(self, client: AsyncClient) -> None:
        data = await self._validate_with_catalog(client, provider="openai", model="gpt-5", catalog=[_model("gpt-4o")])
        assert data["ok"] is True
        assert "may be a typo" in data["detail"]

    async def test_validate_llm_ollama_untagged_model_matches_latest_tag(self, client: AsyncClient) -> None:
        """`ollama pull llama3.1` is reported by /api/tags as `llama3.1:latest`."""
        data = await self._validate_with_catalog(
            client, provider="ollama", model="ollama/llama3.1", catalog=[_model("ollama/llama3.1:latest")]
        )
        assert data == {"ok": True, "detail": "ok"}

    async def test_activate_llm_persists_after_validation_passes(self, client: AsyncClient) -> None:
        """All three keys are written in a single atomic call, including the
        clear of the previous vendor's llm.model/llm.api_base (issue #1148:
        update_config_many validates the combined resulting config at once,
        so there is no write-order dependency)."""
        from unittest.mock import AsyncMock, patch

        provider = _FakeNoAuthDetailsProvider(True, "ok")
        mock_update_many = AsyncMock(return_value={"status": "ok"})
        with (
            patch("sova.dashboard.services.setup_service.load_config", return_value=_fake_cfg()),
            patch("sova.dashboard.services.setup_service._build_llm_candidate_provider", return_value=provider),
            patch("sova.settings.store.update_config_many", mock_update_many),
        ):
            resp = await client.post(
                "/api/connections/llm/activate",
                json={"provider": "claude-code"},
                headers=_csrf_request_headers(client),
            )
        assert resp.status_code == 200
        data = resp.json()
        assert data == {"status": "ok", "provider": "claude-code"}
        mock_update_many.assert_awaited_once()
        updates = mock_update_many.await_args.args[1]
        assert updates == {"llm.provider": "claude-code", "llm.model": "", "llm.api_base": ""}

    async def test_activate_llm_reloads_in_process_provider(self, client: AsyncClient) -> None:
        """Unlike POST /settings/config, this path writes through
        update_config_many() directly and must reload the in-process
        provider itself, or the running server keeps using the old one
        until an unrelated llm.* settings write happens to trigger a
        reload (issue #1148)."""
        from unittest.mock import AsyncMock, patch

        provider = _FakeNoAuthDetailsProvider(True, "ok")
        mock_reload = AsyncMock()
        with (
            patch("sova.dashboard.services.setup_service.load_config", return_value=_fake_cfg()),
            patch("sova.dashboard.services.setup_service._build_llm_candidate_provider", return_value=provider),
            patch(
                "sova.settings.store.update_config_many",
                AsyncMock(return_value={"status": "ok"}),
            ),
            patch("sova.llm.client.reload_provider_async", mock_reload),
        ):
            resp = await client.post(
                "/api/connections/llm/activate",
                json={"provider": "claude-code"},
                headers=_csrf_request_headers(client),
            )
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"
        mock_reload.assert_awaited_once()

    async def test_activate_llm_blocked_when_validation_fails(self, client: AsyncClient) -> None:
        """A failing candidate must never reach store.update_config_many."""
        from unittest.mock import AsyncMock, patch

        mock_update_many = AsyncMock(return_value={"status": "ok"})
        with patch("sova.settings.store.update_config_many", mock_update_many):
            resp = await client.post(
                "/api/connections/llm/activate",
                json={"provider": "openai"},
                headers=_csrf_request_headers(client),
            )
        data = resp.json()
        assert data["status"] == "error"
        assert data["reason"] == "missing_model"
        mock_update_many.assert_not_called()

    async def test_activate_llm_persist_failure_is_reported(self, client: AsyncClient) -> None:
        from unittest.mock import AsyncMock, patch

        provider = _FakeNoAuthDetailsProvider(True, "ok")
        mock_update_many = AsyncMock(return_value={"error": "'llm.provider' rejected: llm.model: required"})
        with (
            patch("sova.dashboard.services.setup_service.load_config", return_value=_fake_cfg()),
            patch("sova.dashboard.services.setup_service._build_llm_candidate_provider", return_value=provider),
            patch("sova.settings.store.update_config_many", mock_update_many),
        ):
            resp = await client.post(
                "/api/connections/llm/activate",
                json={"provider": "claude-code"},
                headers=_csrf_request_headers(client),
            )
        data = resp.json()
        assert data["status"] == "error"
        assert data["reason"] == "persist_failed"

    async def test_test_llm_runs_real_invoke(self, client: AsyncClient) -> None:
        from decimal import Decimal
        from unittest.mock import AsyncMock, patch

        from sova.llm.models import LLMResult

        provider = _FakeNoAuthDetailsProvider(True, "ok")
        provider.invoke = AsyncMock(
            return_value=LLMResult(text="pong", model="claude-sonnet-4-6", cost_usd=Decimal("0.001"))
        )
        with (
            patch("sova.dashboard.services.setup_service.load_config", return_value=_fake_cfg()),
            patch("sova.dashboard.services.setup_service._build_llm_candidate_provider", return_value=provider),
        ):
            resp = await client.post(
                "/api/connections/llm/test",
                json={"provider": "claude-code"},
                headers=_csrf_request_headers(client),
            )
        data = resp.json()
        assert data == {"ok": True, "text": "pong", "model": "claude-sonnet-4-6", "cost_usd": "0.001"}

    async def test_test_llm_unknown_provider_never_reaches_invoke(self, client: AsyncClient) -> None:
        """Without the catalog check, an unknown id falls through to the LiteLLM
        branch and spends a real invoke() against the submitted api_base."""
        from unittest.mock import patch

        with patch("sova.dashboard.services.setup_service._build_llm_candidate_provider") as mock_build:
            resp = await client.post(
                "/api/connections/llm/test",
                json={"provider": "not-a-provider", "model": "x", "api_base": "http://10.0.0.1:8080"},
                headers=_csrf_request_headers(client),
            )
        data = resp.json()
        assert data["ok"] is False
        assert data["reason"] == "unknown_provider"
        mock_build.assert_not_called()

    async def test_catalog_routing_backend_ignores_a_scrubbed_routing_var(self, client: AsyncClient) -> None:
        """CLAUDE_CODE_USE_VERTEX set on the server but not in agent.env_passthrough
        is stripped from the spawned CLI's environment, so the page must not
        report Vertex routing (and hide the `claude auth login` button) for it."""
        from unittest.mock import patch

        with (
            patch("sova.dashboard.services.setup_service.load_config", return_value=_fake_full_cfg()),
            patch.dict(os.environ, {"CLAUDE_CODE_USE_VERTEX": "1"}),
            patch("sova.dashboard.services.setup_service.configured_passthrough", return_value=()),
        ):
            resp = await client.get("/api/connections")
        claude_code = next(c for c in resp.json()["llm_providers"] if c["id"] == "claude-code")
        assert claude_code["routing_backend"] == "firstparty"

    async def test_test_llm_invoke_failure_is_reported(self, client: AsyncClient) -> None:
        from unittest.mock import AsyncMock, patch

        provider = _FakeNoAuthDetailsProvider(True, "ok")
        provider.invoke = AsyncMock(side_effect=RuntimeError("rate limited"))
        with (
            patch("sova.dashboard.services.setup_service.load_config", return_value=_fake_cfg()),
            patch("sova.dashboard.services.setup_service._build_llm_candidate_provider", return_value=provider),
        ):
            resp = await client.post(
                "/api/connections/llm/test",
                json={"provider": "claude-code"},
                headers=_csrf_request_headers(client),
            )
        data = resp.json()
        assert data["ok"] is False
        assert data["reason"] == "invoke_failed"
        assert "rate limited" in data["detail"]

    async def test_validate_runtime_unknown_is_rejected(self, client: AsyncClient) -> None:
        resp = await client.post(
            "/api/connections/runtime/validate",
            json={"runtime": "not-a-runtime"},
            headers=_csrf_request_headers(client),
        )
        data = resp.json()
        assert data["ok"] is False
        assert data["reason"] == "unknown_runtime"

    async def test_activate_runtime_forwards_a_save_warning(self, client: AsyncClient) -> None:
        from unittest.mock import AsyncMock, patch

        runtime = _FakeNoAuthDetailsProvider(True, "ok")
        saved = {"status": "ok", "warning": "Saved to sova.toml only"}
        with (
            patch("sova.dashboard.services.setup_service.load_config", return_value=_fake_full_cfg()),
            patch("sova.ipc.runtime.create_runtime", return_value=runtime),
            patch("sova.settings.store.update_config", AsyncMock(return_value=saved)),
            patch("sova.ipc.runtime.reload_runtime"),
        ):
            resp = await client.post(
                "/api/connections/runtime/activate",
                json={"runtime": "aider"},
                headers=_csrf_request_headers(client),
            )
        assert resp.json() == {"status": "ok", "runtime": "aider", "warning": "Saved to sova.toml only"}

    async def test_activate_runtime_reloads_in_process_runtime(self, client: AsyncClient) -> None:
        """Mirrors test_activate_llm_reloads_in_process_provider: this path
        writes through update_config() directly, bypassing POST
        /settings/config's _reload_all_configs() dispatch, so it must
        reload the in-process runtime itself (issue #1148)."""
        from unittest.mock import AsyncMock, patch

        runtime = _FakeNoAuthDetailsProvider(True, "ok")
        with (
            patch("sova.dashboard.services.setup_service.load_config", return_value=_fake_full_cfg()),
            patch("sova.ipc.runtime.create_runtime", return_value=runtime),
            patch("sova.settings.store.update_config", AsyncMock(return_value={"status": "ok"})),
            patch("sova.ipc.runtime.reload_runtime") as mock_reload,
        ):
            resp = await client.post(
                "/api/connections/runtime/activate",
                json={"runtime": "aider"},
                headers=_csrf_request_headers(client),
            )
        assert resp.json()["status"] == "ok"
        mock_reload.assert_called_once()

    async def test_reconnect_status_idle_by_default(self, client: AsyncClient) -> None:
        resp = await client.get("/api/connections/reconnect/status")
        assert resp.json() == {"status": "idle"}

    async def test_reconnect_cli_missing(self, client: AsyncClient) -> None:
        from unittest.mock import patch

        with (
            patch("shutil.which", return_value=None),
            patch("sova.dashboard.services.setup_service._is_headless_environment", return_value=False),
        ):
            resp = await client.post("/api/connections/reconnect/start", headers=_csrf_request_headers(client))
        data = resp.json()
        assert data == {"status": "error", "reason": "cli_missing", "detail": "claude CLI not found"}

    async def test_reconnect_second_start_while_running_is_rejected(self, client: AsyncClient) -> None:
        from unittest.mock import AsyncMock, patch

        process = _FakeProcess()
        with (
            patch("shutil.which", return_value="/usr/bin/claude"),
            patch("asyncio.create_subprocess_exec", AsyncMock(return_value=process)),
            patch("sova.dashboard.services.setup_service._is_headless_environment", return_value=False),
        ):
            first = await client.post("/api/connections/reconnect/start", headers=_csrf_request_headers(client))
            assert first.json() == {"status": "ok"}

            status = await client.get("/api/connections/reconnect/status")
            assert status.json()["status"] == "running"

            second = await client.post("/api/connections/reconnect/start", headers=_csrf_request_headers(client))
            assert second.json() == {
                "status": "error",
                "reason": "already_in_progress",
                "detail": "A reconnect is already in progress",
            }
        process.finish(0)

    async def test_reconnect_completes_successfully(self, client: AsyncClient) -> None:
        from unittest.mock import AsyncMock, patch

        process = _FakeProcess()
        with (
            patch("shutil.which", return_value="/usr/bin/claude"),
            patch("asyncio.create_subprocess_exec", AsyncMock(return_value=process)),
            patch("sova.dashboard.services.setup_service._is_headless_environment", return_value=False),
        ):
            await client.post("/api/connections/reconnect/start", headers=_csrf_request_headers(client))
            process.finish(0)
            await _wait_for_reconnect_watchers()  # the watcher polls returncode, so wait for it to finish
            status = await client.get("/api/connections/reconnect/status")
        assert status.json()["status"] == "completed"

    async def test_cancel_reconnect_with_no_session_is_an_error(self, client: AsyncClient) -> None:
        resp = await client.post("/api/connections/reconnect/cancel", headers=_csrf_request_headers(client))
        data = resp.json()
        assert data["status"] == "error"

    async def test_cancel_reconnect_escalates_to_kill_after_grace_period(self, client: AsyncClient) -> None:
        """A process that ignores terminate() must be killed once the grace period elapses."""
        from unittest.mock import AsyncMock, patch

        process = _FakeProcess()
        with (
            patch("shutil.which", return_value="/usr/bin/claude"),
            patch("asyncio.create_subprocess_exec", AsyncMock(return_value=process)),
            patch("sova.dashboard.services.setup_service._CANCEL_GRACE_PERIOD", 0.05),
            patch("sova.dashboard.services.setup_service._is_headless_environment", return_value=False),
        ):
            await client.post("/api/connections/reconnect/start", headers=_csrf_request_headers(client))
            cancel_resp = await client.post("/api/connections/reconnect/cancel", headers=_csrf_request_headers(client))
            assert cancel_resp.json() == {"status": "ok"}
            assert process.terminated is True
            assert process.killed is True


async def _wait_for_reconnect_watchers() -> None:
    """Wait for every reconnect watcher task to finish, instead of sleeping past its patched timeout."""
    from sova.dashboard.services import setup_service

    watchers = [s.watcher for s in setup_service._reconnect_sessions.values() if s.watcher is not None]
    await asyncio.wait_for(asyncio.gather(*watchers, return_exceptions=True), timeout=5)


class _FakeStream:
    """Fake child output pipe: `.read()` blocks until text is fed, and returns b"" once closed."""

    def __init__(self) -> None:
        self._queue: asyncio.Queue[bytes] = asyncio.Queue()

    def feed(self, text: str) -> None:
        self._queue.put_nowait(text.encode())

    async def read(self, _size: int) -> bytes:
        return await self._queue.get()


class _FakeOutputProcess(_FakeProcess):
    def __init__(self) -> None:
        super().__init__()
        self.stdout = _FakeStream()


def _spawn_patches(process: _FakeProcess):
    """Patch the spawn so a flow starts against `process`, on a machine that has a display and every CLI."""
    from contextlib import ExitStack
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, patch

    stack = ExitStack()
    spawn = stack.enter_context(patch("asyncio.create_subprocess_exec", AsyncMock(return_value=process)))
    stack.enter_context(patch("shutil.which", side_effect=lambda name: f"/usr/bin/{name}"))
    stack.enter_context(patch("sova.dashboard.services.setup_service._is_headless_environment", return_value=False))
    # gh is not logged in until a test says so: the start probes `gh auth status` before spawning.
    stack.enter_context(
        patch("sova.dashboard.services.setup_service.run", AsyncMock(return_value=SimpleNamespace(success=False)))
    )
    return stack, spawn


async def _wait_for(predicate, *, timeout: float = 2.0) -> None:
    async def poll() -> None:
        while not predicate():
            await asyncio.sleep(0.005)

    await asyncio.wait_for(poll(), timeout=timeout)


class TestReconnectFlows:
    """The gh and google flows on the flow-keyed reconnect runner (issue #1121)."""

    @pytest.fixture(autouse=True)
    def _clear_sessions(self):
        from sova.dashboard.services.setup_service import _reconnect_sessions

        _reconnect_sessions.clear()
        yield
        _reconnect_sessions.clear()

    @pytest.fixture(autouse=True)
    def _no_ambient_gh_token(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from sova.dashboard.services.setup_service import _GH_TOKEN_VARS

        for var in _GH_TOKEN_VARS:
            monkeypatch.delenv(var, raising=False)

    @pytest.fixture
    def google_ready(self, tmp_path: Path):
        """A deployment where the Google control can run: provider configured, extra installed, credentials present."""
        from types import SimpleNamespace
        from unittest.mock import patch

        from sova.awareness.auth import google_oauth

        credentials = tmp_path / "google_credentials.json"
        credentials.write_text("{}", encoding="utf-8")
        cfg = SimpleNamespace(awareness=SimpleNamespace(enabled=True, providers=["gmail"], gmail_token_path=""))
        with (
            patch("sova.dashboard.services.setup_service.load_config", return_value=cfg),
            patch.object(google_oauth, "InstalledAppFlow", object()),
            patch.object(google_oauth, "DEFAULT_CREDENTIALS_PATH", credentials),
        ):
            yield cfg

    @pytest.mark.parametrize("flow", ["gh", "google"])
    async def test_non_loopback_is_rejected_without_spawning(self, flow: str, tmp_path: Path) -> None:
        from sova.dashboard.services.setup_service import start_reconnect

        process = _FakeProcess()
        stack, spawn = _spawn_patches(process)
        with stack:
            result = await start_reconnect(tmp_path, is_loopback_bind=False, flow=flow)
        assert result["reason"] == "non_loopback"
        spawn.assert_not_called()

    async def test_gh_surfaces_the_code_while_running_and_clears_it_when_done(self, client: AsyncClient) -> None:
        from types import SimpleNamespace
        from unittest.mock import AsyncMock, patch

        process = _FakeOutputProcess()
        stack, spawn = _spawn_patches(process)
        not_yet, logged_in = SimpleNamespace(success=False), SimpleNamespace(success=True)
        with (
            stack,
            patch("sova.dashboard.services.setup_service.run", AsyncMock(side_effect=[not_yet, logged_in])),
            patch("sova.dashboard.services.setup_service.invalidate_health_checks_cache") as invalidate,
        ):
            started = await client.post("/api/connections/reconnect/gh/start", headers=_csrf_request_headers(client))
            assert started.json() == {"status": "ok"}
            argv = spawn.call_args.args
            assert argv[1:] == ("auth", "login", "--web")

            process.stdout.feed("\n! One-time code (B991-E7E6) copied to clipboard\nOpen this URL: https://x\n")
            await _wait_for(lambda: _gh_status_code() == "B991-E7E6")
            running = (await client.get("/api/connections/reconnect/gh/status")).json()
            assert running["status"] == "running"
            assert running["code"] == "B991-E7E6"

            process.finish(0)
            await _wait_for_reconnect_watchers()
            done = (await client.get("/api/connections/reconnect/gh/status")).json()
        assert done["status"] == "completed"
        assert done["code"] == ""
        invalidate.assert_called_once()

    @pytest.mark.parametrize("failure", ["raises", "hangs"])
    async def test_gh_start_survives_a_raising_or_hanging_precheck_and_releases_the_lock(
        self, failure: str, tmp_path: Path
    ) -> None:
        from unittest.mock import AsyncMock, patch

        from sova.dashboard.services import setup_service

        async def hang(*_args, **_kwargs):
            await asyncio.sleep(3600)

        process = _FakeOutputProcess()
        stack, spawn = _spawn_patches(process)
        probe = AsyncMock(side_effect=FileNotFoundError("gh")) if failure == "raises" else hang
        with (
            stack,
            patch.object(setup_service, "run", probe),
            patch.object(setup_service, "_POST_CHECK_TIMEOUT", 0.05),
        ):
            result = await setup_service.start_reconnect(tmp_path, flow="gh")
            assert result == {"status": "ok"}
            spawn.assert_called_once()
            assert not setup_service._flow_start_locks["gh"].locked()
            assert setup_service.get_reconnect_status(tmp_path, "gh")["status"] == "running"
            process.finish(1)
            await _wait_for_reconnect_watchers()

    @pytest.mark.parametrize("var", ["GH_TOKEN", "GITHUB_TOKEN", "GH_ENTERPRISE_TOKEN", "GITHUB_ENTERPRISE_TOKEN"])
    async def test_gh_is_rejected_while_a_token_env_var_overrides_any_login(
        self, var: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from sova.dashboard.services.setup_service import start_reconnect

        monkeypatch.setenv(var, "ghp_expired")
        stack, spawn = _spawn_patches(_FakeProcess())
        with stack:
            result = await start_reconnect(tmp_path, flow="gh")
        assert result["reason"] == "env_token"
        assert "ghp_expired" not in result["detail"]
        spawn.assert_not_called()

    async def test_gh_already_logged_in_completes_without_spawning(self, tmp_path: Path) -> None:
        from types import SimpleNamespace
        from unittest.mock import AsyncMock, patch

        from sova.dashboard.services.setup_service import get_reconnect_status, start_reconnect

        stack, spawn = _spawn_patches(_FakeProcess())
        with (
            stack,
            patch("sova.dashboard.services.setup_service.run", AsyncMock(return_value=SimpleNamespace(success=True))),
            patch("sova.dashboard.services.setup_service.invalidate_health_checks_cache") as invalidate,
        ):
            assert await start_reconnect(tmp_path, flow="gh") == {"status": "ok"}
        spawn.assert_not_called()
        invalidate.assert_called_once_with(tmp_path)
        status = get_reconnect_status(tmp_path, "gh")
        assert status["status"] == "completed"
        assert status["code"] == ""

    async def test_gh_exit_zero_without_a_passing_auth_status_is_failed(self, client: AsyncClient) -> None:
        from types import SimpleNamespace
        from unittest.mock import AsyncMock, patch

        process = _FakeOutputProcess()
        stack, _ = _spawn_patches(process)
        with (
            stack,
            patch("sova.dashboard.services.setup_service.run", AsyncMock(return_value=SimpleNamespace(success=False))),
        ):
            await client.post("/api/connections/reconnect/gh/start", headers=_csrf_request_headers(client))
            process.finish(0)
            await _wait_for_reconnect_watchers()
            status = (await client.get("/api/connections/reconnect/gh/status")).json()
        assert status["status"] == "failed"

    async def test_gh_timeout_clears_the_code(self, client: AsyncClient) -> None:
        from unittest.mock import patch

        process = _FakeOutputProcess()
        stack, _ = _spawn_patches(process)
        with stack, patch("sova.dashboard.services.setup_service._RECONNECT_TIMEOUT", 0.5):
            await client.post("/api/connections/reconnect/gh/start", headers=_csrf_request_headers(client))
            process.stdout.feed("one-time code: ABCD-1234\n")
            await _wait_for(lambda: _gh_status_code() == "ABCD-1234")
            await _wait_for_reconnect_watchers()
            status = (await client.get("/api/connections/reconnect/gh/status")).json()
        assert status["status"] == "timeout"
        assert status["code"] == ""
        assert process.killed is True

    async def test_cancel_gh_terminates_and_clears_the_code(self, client: AsyncClient) -> None:
        process = _FakeOutputProcess()
        stack, _ = _spawn_patches(process)
        with stack:
            await client.post("/api/connections/reconnect/gh/start", headers=_csrf_request_headers(client))
            process.stdout.feed("one-time code: ABCD-1234\n")
            await _wait_for(lambda: _gh_status_code() == "ABCD-1234")
            cancelled = await client.post("/api/connections/reconnect/gh/cancel", headers=_csrf_request_headers(client))
            process.finish(-15)
            await _wait_for_reconnect_watchers()
            status = (await client.get("/api/connections/reconnect/gh/status")).json()
        assert cancelled.json() == {"status": "ok"}
        assert process.terminated is True
        assert status["status"] == "cancelled"
        assert status["code"] == ""

    async def test_unknown_flow_is_404(self, client: AsyncClient) -> None:
        resp = await client.post("/api/connections/reconnect/nope/start", headers=_csrf_request_headers(client))
        assert resp.status_code == 404

    @pytest.mark.parametrize(
        ("missing", "reason"),
        [
            ("providers", "not_configured"),
            ("disabled", "not_configured"),
            ("extra", "extra_missing"),
            ("credentials", "credentials_missing"),
        ],
    )
    async def test_google_gating_rejects_without_spawning(
        self, missing: str, reason: str, google_ready, tmp_path: Path
    ) -> None:
        from unittest.mock import patch

        from sova.awareness.auth import google_oauth
        from sova.dashboard.services.setup_service import start_reconnect

        stack, spawn = _spawn_patches(_FakeProcess())
        with stack:
            if missing == "providers":
                google_ready.awareness.providers = ["reminders"]
                result = await start_reconnect(tmp_path, flow="google")
            elif missing == "disabled":
                google_ready.awareness.enabled = False
                result = await start_reconnect(tmp_path, flow="google")
            elif missing == "extra":
                with patch.object(google_oauth, "InstalledAppFlow", None):
                    result = await start_reconnect(tmp_path, flow="google")
            else:
                with patch.object(google_oauth, "DEFAULT_CREDENTIALS_PATH", tmp_path / "absent.json"):
                    result = await start_reconnect(tmp_path, flow="google")
        assert result["reason"] == reason
        spawn.assert_not_called()

    async def test_google_runs_the_authorize_child_and_rechecks_the_token(self, google_ready, tmp_path: Path) -> None:
        from unittest.mock import patch

        from sova.awareness.auth import google_oauth
        from sova.dashboard.services.setup_service import get_reconnect_status, start_reconnect

        process = _FakeProcess()
        stack, spawn = _spawn_patches(process)
        with (
            stack,
            patch.object(google_oauth, "forget_cached_credentials") as forget,
            patch.object(google_oauth, "authenticate_google") as authenticate,
            patch("sova.dashboard.services.setup_service.invalidate_health_checks_cache") as invalidate,
        ):
            assert await start_reconnect(tmp_path, flow="google") == {"status": "ok"}
            # -P keeps the working directory off the child's sys.path.
            assert spawn.call_args.args[1:] == ("-P", "-m", "sova.awareness.auth.authorize", str(tmp_path))
            process.finish(0)
            await _wait_for_reconnect_watchers()
        assert get_reconnect_status(tmp_path, "google")["status"] == "completed"
        forget.assert_called_once()
        assert authenticate.call_args.kwargs == {"interactive": False}
        invalidate.assert_called_once_with(tmp_path)

    @pytest.mark.parametrize(
        ("exit_code", "recheck_fails", "expected_detail"),
        [(1, False, "Google authorization exited with code 1"), (0, True, "no usable token")],
    )
    async def test_google_failure_detail_is_generic(
        self, exit_code: int, recheck_fails: bool, expected_detail: str, google_ready, tmp_path: Path
    ) -> None:
        from unittest.mock import patch

        from sova.awareness.auth import google_oauth
        from sova.dashboard.services.setup_service import get_reconnect_status, start_reconnect

        process = _FakeProcess()
        stack, _ = _spawn_patches(process)
        with (
            stack,
            patch.object(google_oauth, "forget_cached_credentials"),
            patch.object(
                google_oauth,
                "authenticate_google",
                side_effect=FileNotFoundError("/secret/path") if recheck_fails else None,
            ),
        ):
            await start_reconnect(tmp_path, flow="google")
            process.finish(exit_code)
            await _wait_for_reconnect_watchers()
        status = get_reconnect_status(tmp_path, "google")
        assert status["status"] == "failed"
        assert expected_detail in status["detail"]
        assert "/secret/path" not in status["detail"]

    async def test_google_config_load_failure_is_a_reason_coded_rejection(self, google_ready, tmp_path: Path) -> None:
        from unittest.mock import patch

        from sova.dashboard.services.setup_service import start_reconnect

        stack, spawn = _spawn_patches(_FakeProcess())
        with (
            stack,
            patch("sova.dashboard.services.setup_service.load_config", side_effect=ValueError("/secret/config")),
        ):
            result = await start_reconnect(tmp_path, flow="google")
        assert result["reason"] == "config_error"
        assert "/secret" not in result["detail"]
        spawn.assert_not_called()

    async def test_one_flow_check_failing_does_not_hide_the_others(self, google_ready, tmp_path: Path) -> None:
        from unittest.mock import patch

        from sova.dashboard.services.setup_service import get_reconnect_flow_availability

        stack, _ = _spawn_patches(_FakeProcess())
        with stack, patch("sova.dashboard.services.setup_service._cli_availability", side_effect=OSError("boom")):
            flows = await get_reconnect_flow_availability(tmp_path, is_loopback_bind=True)
        assert flows["gh"]["reason"] == "check_failed"
        assert "boom" not in flows["gh"]["detail"]
        assert flows["claude"]["reason"] == "check_failed"
        assert flows["google"]["can_reconnect"] is True

    async def test_availability_endpoint_reports_every_flow(self, client: AsyncClient) -> None:
        from unittest.mock import patch

        with (
            patch("shutil.which", return_value=None),
            patch("sova.dashboard.services.setup_service._is_headless_environment", return_value=False),
        ):
            data = (await client.get("/api/connections/reconnect/availability")).json()
        assert set(data["flows"]) == {"claude", "gh", "google"}
        assert data["flows"]["gh"]["reason"] == "cli_missing"

    async def test_read_flow_code_without_stdout_returns_immediately(self) -> None:
        from sova.dashboard.services.setup_service import _GH_CODE_PATTERN, _read_flow_code, _ReconnectSession

        process = _FakeProcess()
        process.stdout = None
        session = _ReconnectSession(process=process)
        await asyncio.wait_for(_read_flow_code(session, _GH_CODE_PATTERN), timeout=1)
        assert session.code == ""

    async def test_read_flow_code_keeps_draining_after_the_code_is_found(self) -> None:
        from sova.dashboard.services.setup_service import _GH_CODE_PATTERN, _read_flow_code, _ReconnectSession

        process = _FakeOutputProcess()
        session = _ReconnectSession(process=process)
        process.stdout.feed("! First copy your one-time code: ABCD-1234\n")
        process.stdout.feed("one-time code: WXYZ-9876\n")
        process.stdout.feed("")
        await asyncio.wait_for(_read_flow_code(session, _GH_CODE_PATTERN), timeout=1)
        assert session.code == "ABCD-1234"

    async def test_read_flow_code_swallows_a_pipe_read_error(self) -> None:
        from unittest.mock import AsyncMock

        from sova.dashboard.services.setup_service import _GH_CODE_PATTERN, _read_flow_code, _ReconnectSession

        process = _FakeOutputProcess()
        process.stdout.read = AsyncMock(side_effect=OSError("pipe closed"))
        session = _ReconnectSession(process=process)
        await asyncio.wait_for(_read_flow_code(session, _GH_CODE_PATTERN), timeout=1)
        assert session.code == ""
        assert session.status == "running"

    @pytest.mark.parametrize("failure", ["raises", "hangs"])
    async def test_a_broken_post_check_ends_the_session_and_frees_single_flight(
        self, failure: str, client: AsyncClient, tmp_path: Path
    ) -> None:
        from dataclasses import replace
        from unittest.mock import patch

        from sova.dashboard.services import setup_service

        async def broken(_project_dir: Path) -> str:
            if failure == "raises":
                raise FileNotFoundError("/secret/gh")
            await asyncio.sleep(60)
            return ""

        process = _FakeProcess()
        stack, _ = _spawn_patches(process)
        flows = {**setup_service._FLOWS, "claude": replace(setup_service._FLOWS["claude"], on_success=broken)}
        with (
            stack,
            patch.object(setup_service, "_FLOWS", flows),
            patch.object(setup_service, "_POST_CHECK_TIMEOUT", 0.05),
        ):
            await client.post("/api/connections/reconnect/start", headers=_csrf_request_headers(client))
            process.finish(0)
            await _wait_for_reconnect_watchers()
            status = (await client.get("/api/connections/reconnect/status")).json()
            again = await client.post("/api/connections/reconnect/start", headers=_csrf_request_headers(client))
            process.finish(0)
            await _wait_for_reconnect_watchers()
        assert status["status"] == "failed"
        assert "post-check could not run" in status["detail"]
        assert "/secret" not in status["detail"]
        assert again.json() == {"status": "ok"}

    async def test_await_reconnect_outcome_keeps_a_cancel_during_the_post_check(self, tmp_path: Path) -> None:
        from dataclasses import replace

        from sova.dashboard.services.setup_service import _FLOWS, _await_reconnect_outcome, _ReconnectSession

        process = _FakeProcess()
        process.finish(0)
        session = _ReconnectSession(process=process)

        async def cancel_during_check(_project_dir: Path) -> str:
            session.status = "cancelled"
            return "post-check failure that must not overwrite the cancel"

        flow = replace(_FLOWS["gh"], on_success=cancel_during_check)
        await _await_reconnect_outcome(session, tmp_path, flow)
        assert session.status == "cancelled"
        assert session.detail == ""


def _gh_status_code() -> str:
    """The gh session's in-memory code, read without a request so a poll loop stays synchronous."""
    from sova.dashboard.services import setup_service

    return next((s.code for (flow, _), s in setup_service._reconnect_sessions.items() if flow == "gh"), "")


class TestAuthorizeGoogleChild:
    """The thin entry point the google flow runs as a child process."""

    def test_exit_codes(self, tmp_path: Path) -> None:
        from types import SimpleNamespace
        from unittest.mock import patch

        from sova.awareness.auth import authorize

        cfg = SimpleNamespace(
            awareness=SimpleNamespace(), server=SimpleNamespace(log_max_bytes=1024, log_backup_count=2)
        )
        with (
            patch("sova.awareness.auth.authorize.load_config", return_value=cfg),
            patch("sova.utils.logging.setup_logging") as setup_logging,
        ):
            with patch("sova.awareness.auth.google_oauth.authenticate_google") as authenticate:
                assert authorize.main([str(tmp_path)]) == 0
                authenticate.assert_called_once_with(cfg.awareness)
            with patch("sova.awareness.auth.google_oauth.authenticate_google", side_effect=ValueError("bad")):
                assert authorize.main([str(tmp_path)]) == 1
            # The parent discards stderr, so the child must log to the project's shared file.
            assert setup_logging.call_args.kwargs["log_file"] == tmp_path / ".claude" / "sova.log"
        assert authorize.main([]) == 2

    def test_forget_cached_credentials_drops_only_the_configured_token(self, tmp_path: Path) -> None:
        from types import SimpleNamespace

        from sova.awareness.auth import google_oauth

        token = tmp_path / "token.pickle"
        other = tmp_path / "other.pickle"
        google_oauth._set_cached_creds(token, object())
        google_oauth._set_cached_creds(other, object())
        google_oauth.forget_cached_credentials(SimpleNamespace(gmail_token_path=str(token)))
        assert google_oauth._get_cached_creds(token) is None
        assert google_oauth._get_cached_creds(other) is not None
        google_oauth._creds_cache.clear()


class _FakeModelsProvider:
    """Fake provider exposing only ``list_available_models()``."""

    def __init__(self, models: list, *, delay: float = 0.0) -> None:
        self._models = models
        self._delay = delay
        self.call_count = 0

    async def list_available_models(self, *, allow_probe: bool = True):
        self.call_count += 1
        if self._delay:
            await asyncio.sleep(self._delay)
        return list(self._models)


def _model(model_id: str = "m1", display_name: str = "M1", *, tier: str = "smart", source: str = "probed"):
    """Build one ModelInfo; every field a test does not care about has a default."""
    from sova.llm.models import ModelFamily, ModelInfo

    return ModelInfo(id=model_id, family=ModelFamily.ANTHROPIC, tier=tier, display_name=display_name, source=source)


class _FakeRuntimeForModels:
    """Fake AgentRuntime exposing the two members layer=runtime enumeration reads."""

    def __init__(self, model_ids, *, delay: float = 0.0, honours_model_override: bool = True) -> None:
        self._model_ids = model_ids
        self._delay = delay
        self.honours_model_override = honours_model_override

    async def list_available_models(self):
        if self._delay:
            await asyncio.sleep(self._delay)
        return self._model_ids


@contextmanager
def _patch_models_env(provider, cfg=None):
    """Patch the config load and provider construction every test here needs."""
    with (
        patch("sova.settings.model_catalog.load_config", return_value=cfg if cfg is not None else _fake_cfg()),
        patch("sova.llm.provider.create_provider", return_value=provider),
    ):
        yield


@contextmanager
def _patch_runtime_env(runtime):
    """_patch_models_env's layer=runtime counterpart: config load + runtime construction."""
    with (
        patch("sova.settings.model_catalog.load_config", return_value=_fake_full_cfg()),
        patch("sova.ipc.runtime.create_runtime", return_value=runtime),
    ):
        yield


@pytest.mark.usefixtures("stub_agent_clis")
class TestReconnectAvailability:
    """reconnect_availability()/start_reconnect(): environment-aware reconnect gating (issue #1148).

    A browser-based `claude auth login` cannot complete from a non-loopback
    dashboard session, nor is it how a Vertex/Bedrock-routed CLI authenticates.
    """

    def test_non_loopback_is_blocked(self) -> None:
        from sova.dashboard.services.setup_service import reconnect_availability

        result = reconnect_availability(is_loopback_bind=False)
        assert result["can_reconnect"] is False
        assert result["reason"] == "non_loopback"

    def test_vertex_routed_is_blocked(self) -> None:
        from sova.dashboard.services.setup_service import reconnect_availability
        from sova.llm.backends import Backend

        with (
            patch("sova.dashboard.services.setup_service._claude_cli_backend", return_value=Backend.VERTEX),
            patch("sova.dashboard.services.setup_service._is_headless_environment", return_value=False),
        ):
            result = reconnect_availability(is_loopback_bind=True)
        assert result["can_reconnect"] is False
        assert result["reason"] == "vertex_routed"
        assert "Vertex" in result["detail"]

    def test_bedrock_routed_is_blocked(self) -> None:
        from sova.dashboard.services.setup_service import reconnect_availability
        from sova.llm.backends import Backend

        with (
            patch("sova.dashboard.services.setup_service._claude_cli_backend", return_value=Backend.BEDROCK),
            patch("sova.dashboard.services.setup_service._is_headless_environment", return_value=False),
        ):
            result = reconnect_availability(is_loopback_bind=True)
        assert result["can_reconnect"] is False
        assert result["reason"] == "bedrock_routed"
        assert "Bedrock" in result["detail"]

    def test_headless_checked_before_backend(self) -> None:
        """A headless session is rejected without even probing the CLI backend."""
        from sova.dashboard.services.setup_service import reconnect_availability

        with (
            patch("sova.dashboard.services.setup_service._is_headless_environment", return_value=True),
            patch("sova.dashboard.services.setup_service._claude_cli_backend") as mock_backend,
        ):
            result = reconnect_availability(is_loopback_bind=True)
        assert result["reason"] == "headless"
        mock_backend.assert_not_called()


class TestAvailableModelsAPI:
    @pytest.fixture(autouse=True)
    def _clear_models_cache(self):
        from sova.settings import model_catalog

        model_catalog._models_cache.clear()
        model_catalog._models_locks.clear()
        model_catalog._last_refresh_at.clear()
        yield
        model_catalog._models_cache.clear()
        model_catalog._models_locks.clear()
        model_catalog._last_refresh_at.clear()

    async def test_empty_enumeration_is_never_cached(self, client: AsyncClient) -> None:
        """No in-tree provider returns ``[]`` (an outage is reported as ``None``,
        which becomes the curated fallback), so a zero-model result is a shape
        nothing here can vouch is stable and must not be pinned for the TTL."""
        provider = _FakeModelsProvider([])
        with _patch_models_env(provider):
            first = await client.get("/api/models/available", params={"layer": "llm"})
            second = await client.get("/api/models/available", params={"layer": "llm"})
        assert first.json()["cached"] is False
        assert second.json()["cached"] is False
        assert provider.call_count == 2

    async def test_real_enumeration_serializes_only_allowlisted_fields(self, client: AsyncClient) -> None:
        provider = _FakeModelsProvider([_model("claude-sonnet-5", "Sonnet")])
        with _patch_models_env(provider):
            resp = await client.get("/api/models/available", params={"layer": "llm"})
        data = resp.json()
        assert data["source"] == "probed"
        assert data["models"] == [
            {"id": "claude-sonnet-5", "family": "anthropic", "display_name": "Sonnet", "tier": "smart"}
        ]

    async def test_mixed_sources_report_mixed(self, client: AsyncClient) -> None:
        provider = _FakeModelsProvider([_model(), _model("m2", "M2", tier="fast", source="curated")])
        with _patch_models_env(provider):
            resp = await client.get("/api/models/available", params={"layer": "llm"})
        assert resp.json()["source"] == "mixed"

    async def test_concurrent_cold_requests_share_one_enumeration_pass(self, client: AsyncClient) -> None:
        provider = _FakeModelsProvider([_model()], delay=0.05)
        with _patch_models_env(provider):
            first, second = await asyncio.gather(
                client.get("/api/models/available", params={"layer": "llm"}),
                client.get("/api/models/available", params={"layer": "llm"}),
            )
        assert first.status_code == 200
        assert second.status_code == 200
        assert provider.call_count == 1

    async def test_a_provider_failure_that_is_not_author_written_never_reaches_the_detail(
        self, client: AsyncClient
    ) -> None:
        with (
            patch("sova.settings.model_catalog.load_config", return_value=_fake_cfg()),
            patch("sova.llm.provider.create_provider", side_effect=ValueError("bad key sk-SECRET")),
        ):
            resp = await client.get("/api/models/available", params={"layer": "llm"})
        assert resp.status_code == 200
        assert resp.json()["detail"] == "LLM provider is misconfigured or its SDK is not installed"
        assert "sk-SECRET" not in resp.text

    async def test_enumeration_timeout_falls_back_to_curated_and_is_not_cached(self, client: AsyncClient) -> None:
        provider = _FakeModelsProvider([_model()], delay=0.2)
        with (
            _patch_models_env(provider),
            patch("sova.settings.model_catalog._ENUMERATION_TIMEOUT_SECONDS", 0.01),
        ):
            resp = await client.get("/api/models/available", params={"layer": "llm"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["source"] == "curated"
        assert data["cached"] is False
        assert "timed out" in data["detail"].lower()

    async def test_config_load_failure_returns_503(self, client: AsyncClient) -> None:
        with patch("sova.settings.model_catalog.load_config", side_effect=RuntimeError("config unreadable")):
            resp = await client.get("/api/models/available", params={"layer": "llm"})
        assert resp.status_code == 503
        assert "config unreadable" not in resp.text

    async def test_layer_runtime_unavailable_returns_200_empty(self, client: AsyncClient) -> None:
        """``None`` (CLI missing/unauthenticated) is reported as a real 200
        with an empty catalog and a distinct source, not a 503: a dropdown
        consuming this must hide, not error out."""
        runtime = _FakeRuntimeForModels(None)
        with _patch_runtime_env(runtime):
            resp = await client.get("/api/models/available", params={"layer": "runtime"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["models"] == []
        assert data["source"] == "unavailable"

    async def test_layer_runtime_reachable_empty_is_distinct_from_unavailable(self, client: AsyncClient) -> None:
        """A reachable runtime with no catalog of its own (``[]``) must not be
        reported the same way as an unreachable one (``None``)."""
        runtime = _FakeRuntimeForModels([])
        with _patch_runtime_env(runtime):
            resp = await client.get("/api/models/available", params={"layer": "runtime"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["models"] == []
        assert data["source"] == "reachable"

    async def test_layer_runtime_timeout_returns_200_unavailable(self, client: AsyncClient) -> None:
        runtime = _FakeRuntimeForModels(["m1"], delay=0.2)
        with (
            _patch_runtime_env(runtime),
            patch("sova.settings.model_catalog._ENUMERATION_TIMEOUT_SECONDS", 0.01),
        ):
            resp = await client.get("/api/models/available", params={"layer": "runtime"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["source"] == "unavailable"
        assert "timed out" in data["detail"].lower()

    async def test_layer_runtime_unknown_runtime_type_returns_200_unavailable(self, client: AsyncClient) -> None:
        with patch("sova.settings.model_catalog.load_config", return_value=_fake_full_cfg(agent_runtime="bogus")):
            resp = await client.get("/api/models/available", params={"layer": "runtime"})
        assert resp.status_code == 200
        assert resp.json()["source"] == "unavailable"

    async def test_refresh_clears_provider_level_enumeration_cache(self, client: AsyncClient) -> None:
        provider = _FakeModelsProvider([_model()])
        with (
            _patch_models_env(provider),
            patch("sova.llm.client.clear_enumeration") as mock_clear,
        ):
            resp = await client.get("/api/models/available", params={"layer": "llm", "refresh": "1"})
        assert resp.status_code == 200
        mock_clear.assert_called_once()

    async def test_refresh_rate_limited_returns_429_with_retry_after(self, client: AsyncClient) -> None:
        provider = _FakeModelsProvider([_model()])
        with _patch_models_env(provider):
            first = await client.get("/api/models/available", params={"layer": "llm", "refresh": "1"})
            second = await client.get("/api/models/available", params={"layer": "llm", "refresh": "1"})
        assert first.status_code == 200
        assert second.status_code == 429
        assert "Retry-After" in second.headers
        assert int(second.headers["Retry-After"]) > 0

    async def test_plain_get_is_never_rate_limited(self, client: AsyncClient) -> None:
        provider = _FakeModelsProvider([_model()])
        with _patch_models_env(provider):
            first = await client.get("/api/models/available", params={"layer": "llm"})
            second = await client.get("/api/models/available", params={"layer": "llm"})
        assert first.status_code == 200
        assert second.status_code == 200

    def test_enumeration_timeout_exceeds_claude_code_probe_bounds(self) -> None:
        """A budget below one auth probe plus one model probe cancels mid-probe,
        banks no outcome, and turns the "next poll retries" contract into a
        permanent curated fallback. Pins the floor against drift on either side."""
        from sova.llm.providers.claude_code import _AUTH_CHECK_TIMEOUT, _MODEL_PROBE_TIMEOUT
        from sova.settings import model_catalog

        assert model_catalog._ENUMERATION_TIMEOUT_SECONDS > _AUTH_CHECK_TIMEOUT + _MODEL_PROBE_TIMEOUT

    async def test_stale_project_entries_are_pruned(self, tmp_path: Path) -> None:
        """A project dir untouched for far longer than the cache TTL must not
        accumulate forever: its cache/lock/refresh entries are dropped on a
        later, unrelated request rather than held for the life of the
        process."""
        import time

        from sova.settings import model_catalog

        stale_dir = tmp_path / "stale"
        fresh_dir = tmp_path / "fresh"
        stale_dir.mkdir()
        fresh_dir.mkdir()

        # time.monotonic()'s reference point is undefined (CPython docs) and
        # can be small on a freshly started process/container, so a literal
        # 0.0 is not reliably "long ago": it must be relative to the clock
        # actually in use, or this flakes on exactly that kind of runner.
        stale_timestamp = time.monotonic() - (model_catalog._PRUNE_STALE_AFTER_SECONDS * 2)
        stale_key = str(stale_dir.resolve())
        model_catalog._models_cache[stale_key] = (stale_timestamp, {"fake": "entry"})
        model_catalog._last_refresh_at[stale_key] = stale_timestamp
        model_catalog._models_locks[stale_key] = asyncio.Lock()

        provider = _FakeModelsProvider([_model()])
        with _patch_models_env(provider):
            await model_catalog.get_available_models(fresh_dir)

        assert stale_key not in model_catalog._models_cache
        assert stale_key not in model_catalog._last_refresh_at
        assert stale_key not in model_catalog._models_locks
