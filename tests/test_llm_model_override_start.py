"""Per-run "Internal LLM model (this run only)" override on agent start (issue #1036).

Covers the dashboard half: the ``/agents/start`` router's server-side checks
(role eligibility, discovery membership at submit time) and
``agent_lifecycle.start_agent()`` threading the validated value into only that
run's ``spawn_direct()`` child env. The ``sova run`` child half (the override
reaching ``_invoke_with_fallback``) is in tests/test_llm_fallback_loop.py.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

from sova.dashboard.services import agent_lifecycle
from sova.dashboard.services.control_service import ProjectAgents, start_agent
from sova.ipc.runtime import RUN_RUNTIME_MODEL_OVERRIDE_ENV, _inject_agent_marker
from sova.llm.client import RUN_MODEL_OVERRIDE_ENV
from tests.conftest import csrf_request_headers as _csrf_request_headers

# Emits feed events, whose background write needs the shared DB and its teardown drain
# (see ``tests/conftest.py:reset_db_rows``).
pytestmark = pytest.mark.usefixtures("reset_db_rows", "no_launch_gh")


_DISCOVERY = {
    "layer": "llm",
    "provider_identity": "claude-code:firstparty",
    "models": [
        {"id": "claude-sonnet-5", "family": "anthropic", "display_name": "Sonnet 5", "tier": "sonnet"},
        {"id": "claude-haiku-4-5", "family": "anthropic", "display_name": "Haiku 4.5", "tier": "haiku"},
    ],
    "source": "enumerated",
    "detail": "",
    "cached_at": "2026-10-12T00:00:00+00:00",
    "cached": False,
}


@pytest.fixture
async def client(dashboard_app) -> AsyncIterator[AsyncClient]:
    app = dashboard_app
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        ac.headers.update(_csrf_request_headers(ac))
        yield ac


def _mock_process(pid: int = 12345) -> MagicMock:
    process = MagicMock()
    process.pid = pid

    async def _empty_async_iter():  # type: ignore[no-untyped-def]
        return
        yield

    process.stdout_lines = _empty_async_iter
    process.stderr_lines = _empty_async_iter
    process.wait = AsyncMock(return_value=0)
    return process


@contextmanager
def _spawn_harness(pa: ProjectAgents, spawn_direct: AsyncMock, *, run_ids: list[int] | None = None) -> Iterator[None]:
    ids = iter(run_ids if run_ids is not None else [7])
    with (
        patch.object(agent_lifecycle, "_get_project_agents", return_value=pa),
        patch.object(agent_lifecycle, "spawn_direct", spawn_direct),
        patch.object(
            agent_lifecycle, "_create_task_run", new_callable=AsyncMock, side_effect=lambda *a, **k: next(ids)
        ),
        patch.object(agent_lifecycle, "_resolve_project_gh_env", new_callable=AsyncMock, return_value=None),
        patch.object(agent_lifecycle, "_resolve_repo_context_agent_enabled", return_value=False),
        patch.object(agent_lifecycle, "_update_task_run_pid", new_callable=AsyncMock),
        # Spawned as a background task for a developer run with no PR, and it
        # reaches the real tracker adapter (a `gh` subprocess) if left unpatched,
        # which hangs the test past the suite timeout in CI.
        patch.object(agent_lifecycle, "_transition_to_in_progress", new_callable=AsyncMock),
        patch.object(agent_lifecycle, "_wait_and_finalize", new_callable=AsyncMock),
        patch("sova.dashboard.services.agent_lifecycle.OutputWriter"),
    ):
        yield


class TestRoleEligibility:
    @pytest.mark.parametrize("role", ["researcher", "developer", "planner", "reviewer", None])
    def test_direct_spawn_pipeline_roles_are_eligible(self, role: str | None) -> None:
        assert agent_lifecycle.llm_model_override_role_error(role) is None

    @pytest.mark.parametrize("role", ["triage", "custom", "my-custom-role", "command:integrate-pr"])
    def test_other_roles_are_rejected_with_reason(self, role: str) -> None:
        error = agent_lifecycle.llm_model_override_role_error(role)
        assert error is not None
        assert role in error

    def test_override_roles_use_direct_spawn_without_expanding_model_routing_to_triage(self) -> None:
        eligible = agent_lifecycle.LLM_MODEL_OVERRIDE_ROLES
        assert eligible == {"developer", "researcher", "planner", "reviewer"}
        assert eligible <= agent_lifecycle._DIRECT_SPAWN_ROLES
        assert agent_lifecycle.llm_model_override_role_error("triage") is not None


class TestStartAgentService:
    async def test_override_reaches_spawn_direct_child_env(self) -> None:
        pa = ProjectAgents()
        spawn = AsyncMock(return_value=_mock_process())
        with _spawn_harness(pa, spawn):
            result = await start_agent("99", role="developer", llm_model_override="claude-haiku-4-5")

        assert result["status"] == "started"
        assert "warnings" not in result
        assert spawn.call_args.kwargs["extra_env"] == {RUN_MODEL_OVERRIDE_ENV: "claude-haiku-4-5"}
        assert RUN_MODEL_OVERRIDE_ENV not in os.environ

    async def test_no_override_leaves_extra_env_unset(self) -> None:
        pa = ProjectAgents()
        spawn = AsyncMock(return_value=_mock_process())
        with _spawn_harness(pa, spawn):
            await start_agent("99", role="developer")
        assert spawn.call_args.kwargs["extra_env"] is None

    async def test_override_never_written_to_cmd_or_settings(self) -> None:
        pa = ProjectAgents()
        spawn = AsyncMock(return_value=_mock_process())
        with (
            _spawn_harness(pa, spawn),
            patch("sova.dashboard.services.settings_service.update_config", new_callable=AsyncMock) as mock_update,
            patch(
                "sova.dashboard.services.settings_service.update_config_many", new_callable=AsyncMock
            ) as mock_update_many,
        ):
            await start_agent("99", role="researcher", llm_model_override="claude-haiku-4-5")
        mock_update.assert_not_awaited()
        mock_update_many.assert_not_awaited()
        assert "claude-haiku-4-5" not in " ".join(spawn.call_args.args[0])

    async def test_reviewer_override_merges_with_codex_env(self) -> None:
        pa = ProjectAgents()
        spawn = AsyncMock(return_value=_mock_process())
        with (
            _spawn_harness(pa, spawn),
            patch.object(agent_lifecycle, "_resolve_repo_context_agent_enabled", return_value=True),
            patch.object(agent_lifecycle, "_codex_extra_env", return_value={"CODEX_API_KEY": "k"}),
        ):
            await start_agent("99", role="reviewer", llm_model_override="claude-sonnet-5")
        assert spawn.call_args.kwargs["extra_env"] == {
            "CODEX_API_KEY": "k",
            RUN_MODEL_OVERRIDE_ENV: "claude-sonnet-5",
        }

    async def test_ineligible_role_is_rejected_before_any_side_effect(self) -> None:
        pa = ProjectAgents()
        spawn = AsyncMock(return_value=_mock_process())
        with _spawn_harness(pa, spawn), patch.object(agent_lifecycle, "_create_task_run") as mock_create:
            result = await start_agent("99", role="custom", llm_model_override="claude-sonnet-5")
        assert result["code"] == "llm_model_override_unsupported"
        assert "custom" in result["error"]
        spawn.assert_not_awaited()
        mock_create.assert_not_called()

    async def test_concurrent_runs_get_independent_overrides(self) -> None:
        """Two runs started together must each see only their own override."""
        pa = ProjectAgents()
        pa.max_concurrent = 5
        spawn = AsyncMock(side_effect=[_mock_process(1), _mock_process(2)])
        with _spawn_harness(pa, spawn, run_ids=[7, 8]):
            await asyncio.gather(
                start_agent("98", role="developer", llm_model_override="claude-sonnet-5"),
                start_agent("99", role="researcher", llm_model_override="claude-haiku-4-5"),
            )

        envs = [call.kwargs["extra_env"] for call in spawn.call_args_list]
        assert sorted(env[RUN_MODEL_OVERRIDE_ENV] for env in envs) == ["claude-haiku-4-5", "claude-sonnet-5"]
        assert envs[0] is not envs[1]
        assert RUN_MODEL_OVERRIDE_ENV not in os.environ

    def test_override_survives_the_spawn_scrub(self) -> None:
        """extra_env is layered after scrubbing, so the child really receives it."""
        child_env = _inject_agent_marker({"PATH": "/usr/bin"}, extra_env={RUN_MODEL_OVERRIDE_ENV: "claude-sonnet-5"})
        assert child_env[RUN_MODEL_OVERRIDE_ENV] == "claude-sonnet-5"
        assert RUN_MODEL_OVERRIDE_ENV not in os.environ


class TestStartAgentRouter:
    async def test_valid_override_is_passed_to_service(self, client: AsyncClient) -> None:
        with (
            patch(
                "sova.dashboard.services.models_service.get_available_models",
                new_callable=AsyncMock,
                return_value=_DISCOVERY,
            ) as mock_discovery,
            patch(
                "sova.dashboard.services.control_service.start_agent",
                new_callable=AsyncMock,
                return_value={"run_id": 1, "status": "started"},
            ) as mock_start,
        ):
            resp = await client.post(
                "/api/agents/start",
                json={"issue": "42", "role": "developer", "llm_model_override": "claude-haiku-4-5"},
            )
        assert resp.status_code == 200
        assert mock_start.call_args.kwargs["llm_model_override"] == "claude-haiku-4-5"
        assert mock_discovery.call_args.kwargs["layer"] == "llm"

    async def test_missing_override_skips_discovery(self, client: AsyncClient) -> None:
        with (
            patch(
                "sova.dashboard.services.models_service.get_available_models", new_callable=AsyncMock
            ) as mock_discovery,
            patch(
                "sova.dashboard.services.control_service.start_agent",
                new_callable=AsyncMock,
                return_value={"run_id": 1, "status": "started"},
            ) as mock_start,
        ):
            resp = await client.post("/api/agents/start", json={"issue": "42", "llm_model_override": "  "})
        assert resp.status_code == 200
        assert mock_start.call_args.kwargs["llm_model_override"] is None
        mock_discovery.assert_not_awaited()

    async def test_ineligible_role_is_400(self, client: AsyncClient) -> None:
        with patch("sova.dashboard.services.control_service.start_agent", new_callable=AsyncMock) as mock_start:
            resp = await client.post(
                "/api/agents/start",
                json={"issue": "42", "role": "triage", "llm_model_override": "claude-haiku-4-5"},
            )
        assert resp.status_code == 400
        assert "triage" in resp.json()["detail"]
        mock_start.assert_not_awaited()

    async def test_unknown_model_is_400(self, client: AsyncClient) -> None:
        """An ID that stopped being offered since page load is caught at submit time."""
        with (
            patch(
                "sova.dashboard.services.models_service.get_available_models",
                new_callable=AsyncMock,
                return_value=_DISCOVERY,
            ),
            patch("sova.dashboard.services.control_service.start_agent", new_callable=AsyncMock) as mock_start,
        ):
            resp = await client.post(
                "/api/agents/start",
                json={"issue": "42", "role": "reviewer", "llm_model_override": "gpt-4o"},
            )
        assert resp.status_code == 400
        assert "gpt-4o" in resp.json()["detail"]
        mock_start.assert_not_awaited()

    async def test_curated_discovery_is_503_and_does_not_launch(self, client: AsyncClient) -> None:
        """A curated fallback list is no answer, so it must not validate an override.

        It is what models_service returns while the provider is unauthenticated or
        misconfigured, and the launch modal already refuses to offer any model then;
        validating against it would accept an ID the provider cannot serve.
        """
        curated = {**_DISCOVERY, "source": "curated"}
        with (
            patch(
                "sova.dashboard.services.models_service.get_available_models",
                new_callable=AsyncMock,
                return_value=curated,
            ),
            patch("sova.dashboard.services.control_service.start_agent", new_callable=AsyncMock) as mock_start,
        ):
            resp = await client.post(
                "/api/agents/start",
                json={"issue": "42", "llm_model_override": "claude-haiku-4-5"},
            )
        assert resp.status_code == 503
        mock_start.assert_not_awaited()

    async def test_discovery_failure_is_503_and_does_not_launch(self, client: AsyncClient) -> None:
        with (
            patch(
                "sova.dashboard.services.models_service.get_available_models",
                new_callable=AsyncMock,
                side_effect=RuntimeError("provider down"),
            ),
            patch("sova.dashboard.services.control_service.start_agent", new_callable=AsyncMock) as mock_start,
        ):
            resp = await client.post(
                "/api/agents/start",
                json={"issue": "42", "llm_model_override": "claude-haiku-4-5"},
            )
        assert resp.status_code == 503
        mock_start.assert_not_awaited()


class TestRuntimeModelOverrideStart:
    """The launch modal's Model choice for a developer launch (#1039).

    A developer run direct-spawns ``sova run``, so the choice cannot go to
    runtime.spawn(model=...); it travels in the child's env as a per-run
    runtime-model pin that agent_dispatch applies to every tool-using step.
    """

    async def test_developer_model_reaches_child_env_as_a_runtime_pin(self) -> None:
        pa = ProjectAgents()
        spawn = AsyncMock(return_value=_mock_process())
        with _spawn_harness(pa, spawn):
            result = await start_agent("99", role="developer", model="claude-sonnet-5")

        assert "warnings" not in result
        assert spawn.call_args.kwargs["extra_env"] == {RUN_RUNTIME_MODEL_OVERRIDE_ENV: "claude-sonnet-5"}
        assert RUN_RUNTIME_MODEL_OVERRIDE_ENV not in os.environ

    async def test_both_per_run_overrides_travel_together(self) -> None:
        pa = ProjectAgents()
        spawn = AsyncMock(return_value=_mock_process())
        with _spawn_harness(pa, spawn):
            await start_agent("99", role="developer", model="claude-sonnet-5", llm_model_override="claude-haiku-4-5")

        assert spawn.call_args.kwargs["extra_env"] == {
            RUN_RUNTIME_MODEL_OVERRIDE_ENV: "claude-sonnet-5",
            RUN_MODEL_OVERRIDE_ENV: "claude-haiku-4-5",
        }

    @pytest.mark.parametrize("role", ["reviewer", "researcher", "planner"])
    async def test_roles_without_tool_steps_still_ignore_it_with_a_warning(self, role: str) -> None:
        """No step of theirs reaches the runtime, so a pin would do nothing."""
        pa = ProjectAgents()
        spawn = AsyncMock(return_value=_mock_process())
        with _spawn_harness(pa, spawn):
            result = await start_agent("99", role=role, model="claude-sonnet-5")

        assert result["warnings"] == [
            f"model override 'claude-sonnet-5' ignored: {role} runs resolve their model from config"
        ]
        assert spawn.call_args.kwargs["extra_env"] is None

    @pytest.mark.parametrize("alias", ["sonnet", "opus", "haiku", "fast", "smart", "cheap"])
    async def test_bare_alias_is_not_forwarded_as_a_pin(self, alias: str) -> None:
        """An alias is not a catalog ID: pinned, it would skip the backend-aware alias
        resolution every routed model gets, and a bare tier name is unservable on
        Vertex and Bedrock. A developer start keeps ignoring it with a warning."""
        pa = ProjectAgents()
        spawn = AsyncMock(return_value=_mock_process())
        with _spawn_harness(pa, spawn):
            result = await start_agent("99", role="developer", model=alias)

        assert spawn.call_args.kwargs["extra_env"] is None
        assert result["warnings"] == [
            f"model override {alias!r} ignored: developer runs resolve their model from config"
        ]

    def test_pin_roles_are_the_roles_with_a_runtime_model_field(self) -> None:
        """A role accepted here without a roles.<role>_runtime_model field (or the
        reverse) would mean the launch modal and settings disagree about which
        roles a runtime model reaches."""
        from sova.config.models import _RUNTIME_MODEL_FIELDS

        assert agent_lifecycle.RUNTIME_MODEL_PIN_ROLES == frozenset(_RUNTIME_MODEL_FIELDS)
        assert agent_lifecycle.RUNTIME_MODEL_PIN_ROLES <= agent_lifecycle._DIRECT_SPAWN_ROLES

    def test_runtime_pin_survives_the_spawn_scrub(self) -> None:
        child_env = _inject_agent_marker(
            {"PATH": "/usr/bin"}, extra_env={RUN_RUNTIME_MODEL_OVERRIDE_ENV: "claude-sonnet-5"}
        )
        assert child_env[RUN_RUNTIME_MODEL_OVERRIDE_ENV] == "claude-sonnet-5"


_RUNTIME_DISCOVERY = {
    "layer": "runtime",
    "provider_identity": "claude-code",
    "models": [{"id": "claude-sonnet-5", "family": "anthropic", "display_name": "Claude Sonnet 5", "tier": "fast"}],
    "source": "runtime",
    "detail": "",
    "cached_at": "2026-10-15T00:00:00+00:00",
    "cached": False,
    "honours_model_override": True,
}


class TestStartAgentRouterRuntimeModel:
    """The launch modal's Model select offers runtime catalog IDs (#1039).

    The request model used to accept only a bare alias, so every pick from that
    catalog was a 422. A catalog ID is now checked against a fresh layer=runtime
    discovery at submit, the way llm_model_override is checked against layer=llm.
    """

    @staticmethod
    def _patches(discovery: dict | Exception):
        discovery_kwargs = (
            {"side_effect": discovery} if isinstance(discovery, Exception) else {"return_value": discovery}
        )
        return (
            patch(
                "sova.dashboard.services.models_service.get_available_models",
                new_callable=AsyncMock,
                **discovery_kwargs,
            ),
            patch(
                "sova.dashboard.services.control_service.start_agent",
                new_callable=AsyncMock,
                return_value={"run_id": 1, "status": "started"},
            ),
        )

    async def test_catalog_id_is_accepted_and_passed_through(self, client: AsyncClient) -> None:
        discovery_patch, start_patch = self._patches(_RUNTIME_DISCOVERY)
        with discovery_patch as mock_discovery, start_patch as mock_start:
            resp = await client.post(
                "/api/agents/start", json={"issue": "42", "role": "developer", "model": "claude-sonnet-5"}
            )
        assert resp.status_code == 200
        assert mock_start.call_args.kwargs["model"] == "claude-sonnet-5"
        assert mock_discovery.call_args.kwargs["layer"] == "runtime"

    async def test_bare_alias_still_skips_discovery(self, client: AsyncClient) -> None:
        """The auto-launch path and existing API callers send an alias."""
        discovery_patch, start_patch = self._patches(_RUNTIME_DISCOVERY)
        with discovery_patch as mock_discovery, start_patch as mock_start:
            resp = await client.post("/api/agents/start", json={"issue": "42", "role": "triage", "model": "Opus"})
        assert resp.status_code == 200
        assert mock_start.call_args.kwargs["model"] == "opus"
        mock_discovery.assert_not_awaited()

    async def test_id_missing_from_the_catalog_is_400(self, client: AsyncClient) -> None:
        discovery_patch, start_patch = self._patches(_RUNTIME_DISCOVERY)
        with discovery_patch, start_patch as mock_start:
            resp = await client.post("/api/agents/start", json={"issue": "42", "role": "developer", "model": "gpt-9"})
        assert resp.status_code == 400
        assert "gpt-9" in resp.json()["detail"]
        mock_start.assert_not_awaited()

    async def test_runtime_without_model_choice_is_400(self, client: AsyncClient) -> None:
        discovery_patch, start_patch = self._patches({**_RUNTIME_DISCOVERY, "honours_model_override": False})
        with discovery_patch, start_patch as mock_start:
            resp = await client.post(
                "/api/agents/start", json={"issue": "42", "role": "developer", "model": "claude-sonnet-5"}
            )
        assert resp.status_code == 400
        mock_start.assert_not_awaited()

    @pytest.mark.parametrize(
        "discovery",
        [{**_RUNTIME_DISCOVERY, "models": [], "source": "unavailable"}, RuntimeError("boom")],
        ids=["unavailable", "raised"],
    )
    async def test_unverifiable_catalog_is_503(self, client: AsyncClient, discovery: dict | Exception) -> None:
        discovery_patch, start_patch = self._patches(discovery)
        with discovery_patch, start_patch as mock_start:
            resp = await client.post(
                "/api/agents/start", json={"issue": "42", "role": "developer", "model": "claude-sonnet-5"}
            )
        assert resp.status_code == 503
        mock_start.assert_not_awaited()

    @pytest.mark.parametrize("role", ["reviewer", "researcher", "planner"])
    async def test_direct_spawn_roles_without_a_pin_field_skip_discovery(self, client: AsyncClient, role: str) -> None:
        """A catalog ID for a role that only ever ignores ``model`` with a warning

        (direct-spawn but not in RUNTIME_MODEL_PIN_ROLES) must not be checked
        against runtime discovery: the value never reaches the runtime, so an
        unavailable or unauthenticated catalog must not 503 a request the
        server was always going to accept.
        """
        discovery_patch, start_patch = self._patches(RuntimeError("discovery must not be called"))
        with discovery_patch as mock_discovery, start_patch as mock_start:
            resp = await client.post(
                "/api/agents/start", json={"issue": "42", "role": role, "model": "claude-sonnet-5"}
            )
        assert resp.status_code == 200
        mock_discovery.assert_not_awaited()
        assert mock_start.call_args.kwargs["model"] == "claude-sonnet-5"
