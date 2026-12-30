"""Tests for role-scoped model config (reviewer, developer, planner).

Covers the new ``RolesConfig`` fields, their registration in
``_ROLE_MODEL_FIELDS`` and the settings UI, and per-tier parity: under stock
config the reviewer, panel, and supervisor planner must resolve to exactly the
models they used before role config existed.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from sova.adapters.base import TaskState
from sova.config.models import (
    LLMConfig,
    ProjectConfig,
    RolesConfig,
    SupervisorConfig,
)
from sova.core.context import ExecutionContext
from sova.core.review.run import resolve_review_model
from sova.llm.backends import TIER_NAMES, Backend, tier_candidates_for
from sova.llm.client import _ROLE_MODEL_FIELDS, resolve_model
from sova.llm.complexity import ComplexityTier
from sova.supervisor.planner import _DEFAULT_MODEL, SupervisorPlanner

pytestmark = pytest.mark.usefixtures("migrated_db_from_template")


def _review_ctx(tmp_path: Path, config: ProjectConfig | None = None) -> ExecutionContext:
    adapter = AsyncMock()
    adapter.get_state.return_value = TaskState.IN_REVIEW
    return ExecutionContext(
        project_dir=tmp_path,
        config=config or ProjectConfig(),
        adapter=adapter,
        issue_number="42",
        role="reviewer",
        pr_number=99,
    )


# ---------------------------------------------------------------------------
# RolesConfig defaults
# ---------------------------------------------------------------------------


class TestRolesConfigDefaults:
    def test_reviewer_model_defaults_to_an_explicit_id(self) -> None:
        assert RolesConfig().reviewer_model == "claude-sonnet-5-6"

    def test_developer_model_defaults_to_empty(self) -> None:
        """Empty so complexity routing keeps working for the developer role."""
        assert RolesConfig().developer_model == ""

    def test_planner_model_defaults_to_an_explicit_id(self) -> None:
        assert RolesConfig().planner_model == "claude-sonnet-5-6"

    def test_env_prefix_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("SOVA_ROLES_REVIEWER_MODEL", "haiku")
        assert RolesConfig().reviewer_model == "haiku"


# ---------------------------------------------------------------------------
# resolve_model() lookup table
# ---------------------------------------------------------------------------


class TestResolveModelRoleFields:
    def test_review_and_reviewer_map_to_same_field(self) -> None:
        assert _ROLE_MODEL_FIELDS["review"] == "reviewer_model"
        assert _ROLE_MODEL_FIELDS["reviewer"] == "reviewer_model"

    def test_planner_resolves_from_config(self) -> None:
        roles = RolesConfig(planner_model="opus")
        assert resolve_model("planner", roles) == ("opus", "role:planner->opus")

    def test_empty_role_field_falls_through_to_complexity(self) -> None:
        roles = RolesConfig(reviewer_model="")
        assert resolve_model("reviewer", roles, complexity=ComplexityTier.TRIVIAL) == (
            "haiku",
            "complexity:trivial->haiku",
        )


# ---------------------------------------------------------------------------
# ReviewerRole single-review path
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Provider-aware model fallback (issue #1126)
# ---------------------------------------------------------------------------


class TestReviewerModelProviderAwareFallback:
    """A bare Claude family alias ("sonnet", "opus", ...) is not a real model ID for
    any backend other than Claude Code / the Anthropic API's own alias table. A
    non-Claude llm.provider must fall back to its own configured llm.model instead."""

    @pytest.mark.parametrize("provider", ["litellm", "hybrid"])
    def test_stock_default_falls_back_like_the_bare_tier_it_replaced(self, tmp_path: Path, provider: str) -> None:
        """A project that never set roles.reviewer_model resolves as it did with the bare ``sonnet`` default."""
        config = ProjectConfig(llm=LLMConfig(provider=provider, model="gpt-5"))
        assert resolve_review_model(_review_ctx(tmp_path, config)) == "gpt-5"

    def test_operator_claude_id_passes_through_a_provider_that_can_route_it(self, tmp_path: Path) -> None:
        """LiteLLM can route a Claude ID to Anthropic, so an ID the operator chose is sent as-is."""
        config = ProjectConfig(
            roles=RolesConfig(reviewer_model="claude-opus-4-6"), llm=LLMConfig(provider="litellm", model="gpt-5")
        )
        assert resolve_review_model(_review_ctx(tmp_path, config)) == "claude-opus-4-6"

    def test_stock_default_resolves_to_a_vertex_candidate(self, tmp_path: Path) -> None:
        """The pinned default still expands to the Vertex candidate the bare ``sonnet`` default did (#1381)."""
        config = ProjectConfig(llm=LLMConfig(provider="vertex", model="vertex_ai/gemini-2.5-pro"))
        resolved = resolve_review_model(_review_ctx(tmp_path, config))
        assert resolved == f"vertex_ai/{tier_candidates_for(Backend.VERTEX, 'sonnet')[0]}"

    def test_claude_code_provider_keeps_bare_alias(self, tmp_path: Path) -> None:
        config = ProjectConfig(roles=RolesConfig(reviewer_model="sonnet"), llm=LLMConfig(provider="claude-code"))
        assert resolve_review_model(_review_ctx(tmp_path, config)) == "sonnet"


# ---------------------------------------------------------------------------
# Panel review default model
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Supervisor planner
# ---------------------------------------------------------------------------


class TestPlannerModelResolution:
    def _planner(self, tmp_path: Path, roles: RolesConfig | None = None) -> SupervisorPlanner:
        config = ProjectConfig(
            supervisor=SupervisorConfig(enabled=True, llm_planning=True),
            github_repo="test/repo",
            roles=roles or RolesConfig(),
        )
        return SupervisorPlanner(config=config, project_dir=tmp_path, session_factory=MagicMock())

    def test_stock_config_uses_its_default(self, tmp_path: Path) -> None:
        assert self._planner(tmp_path)._resolve_model() == RolesConfig().planner_model

    def test_empty_planner_model_falls_back_to_literal(self, tmp_path: Path) -> None:
        planner = self._planner(tmp_path, RolesConfig(planner_model=""))
        assert planner._resolve_model() == _DEFAULT_MODEL

    def test_literal_fallback_is_the_pinned_setting_default(self) -> None:
        """The fallback for an empty planner_model is the same explicit ID, never a bare tier (#1381)."""
        assert _DEFAULT_MODEL == RolesConfig().planner_model
        assert _DEFAULT_MODEL not in TIER_NAMES


# ---------------------------------------------------------------------------
# Fallbacks per role (#1463)
# ---------------------------------------------------------------------------

_DEFAULT_CHAIN = ["claude-sonnet-5-5", "claude-haiku-5-5"]


def _fallback_config(**roles: object) -> ProjectConfig:
    return ProjectConfig(agent={"model": "claude-opus-5-5", "fallback_models": list(_DEFAULT_CHAIN)}, roles=roles)


class TestRoleFallbackSettings:
    def test_an_empty_list_means_no_fallbacks(self) -> None:
        assert _fallback_config(reviewer_fallback_models=[]).fallback_models_for("reviewer") == []


class TestCandidateChainUsesTheRunningRole:
    """_build_candidate_chain() walks the running role's fallbacks; outside every role's run, the default."""

    def test_the_scope_ends_with_the_block(self) -> None:
        from sova.llm.client import current_role, running_role

        with running_role("triage"):
            with running_role("reviewer"):
                assert current_role() == "reviewer"
            assert current_role() == "triage"
        assert current_role() is None


class TestEngineFallbackWalkUsesTheRole:
    """WorkflowEngine's step fallback walk and the CLI --fallback-model read the run's role list."""

    def _ctx(self, tmp_path: Path, cfg: ProjectConfig, role: str = "developer") -> ExecutionContext:
        return ExecutionContext(project_dir=tmp_path, config=cfg, adapter=AsyncMock(), issue_number="42", role=role)

    def test_has_fallback_models_reads_the_role_list(self, tmp_path: Path) -> None:
        from sova.core.workflow import WorkflowEngine

        cfg = _fallback_config(developer_fallback_models=[])
        cfg.llm.engine_owned_fallback = True
        assert WorkflowEngine(steps=[], ctx=self._ctx(tmp_path, cfg))._has_fallback_models() is False
        assert WorkflowEngine(steps=[], ctx=self._ctx(tmp_path, cfg, role="triage"))._has_fallback_models() is True


# ---------------------------------------------------------------------------
# Models view: which model each step runs on, and why (#1463)
# ---------------------------------------------------------------------------


@pytest.fixture
def _firstparty(monkeypatch: pytest.MonkeyPatch) -> None:
    """Resolve short names for the first-party API, whatever the developer's shell routes Claude Code through."""
    for name in ("CLAUDE_CODE_USE_VERTEX", "CLAUDE_CODE_USE_BEDROCK"):
        monkeypatch.delenv(name, raising=False)


def _steps(payload: dict) -> dict[str, dict]:
    steps = {s["step"]: s for role in payload["roles"] for s in role["steps"]}
    steps.update({s["step"]: s for s in payload["writing"]})
    return steps


@pytest.mark.usefixtures("_firstparty")
class TestModelMap:
    """A config with a step setting (develop), a role model (researcher) and the default for everything else."""

    def _payload(self, **overrides: object) -> dict:
        from sova.dashboard.services.model_map_service import build_model_map

        cfg = ProjectConfig(
            agent={"model": "claude-sonnet-5-5", "fallback_models": list(_DEFAULT_CHAIN)},
            llm={"routing": {"develop": "claude-opus-5-5", **overrides.pop("routing", {})}},
            roles={"researcher_model": "claude-opus-5-5", "triage_model": "", **overrides.pop("roles", {})},
        )
        return build_model_map(cfg)

    def test_the_default_model_applies_where_nothing_more_specific_is_set(self) -> None:
        steps = _steps(self._payload(roles={"researcher_model": ""}))
        assert (steps["research"]["runs_as"], steps["research"]["source"]) == ("claude-sonnet-5-5", "default")

    def test_an_address_review_run_uses_the_default_model_not_the_developer_model(self) -> None:
        steps = _steps(self._payload(roles={"developer_model": "claude-opus-5-5"}))
        assert (steps["rearrange_commits"]["runs_as"], steps["rearrange_commits"]["source"]) == (
            "claude-sonnet-5-5",
            "default",
        )
        validate = steps["validate"]
        assert (validate["runs_as"], validate["source"]) == ("claude-opus-5-5", "role")
        assert validate["address_review"]["runs_as"] == "claude-sonnet-5-5"

    def test_validate_route_applies_to_fix_attempt_one_only(self) -> None:
        validate = _steps(self._payload(routing={"validate": "claude-haiku-5-5"}))["validate"]
        assert (validate["runs_as"], validate["source"]) == ("claude-haiku-5-5", "route")
        assert validate["later_attempts"]["source"] == "size"

    def test_the_developer_pin_outranks_a_step_setting_on_code_editing_steps_only(self) -> None:
        steps = _steps(self._payload(roles={"developer_runtime_model": "claude-fable-5-2"}))
        assert (steps["develop"]["runs_as"], steps["develop"]["source"]) == ("claude-fable-5-2", "pin")
        assert steps["commit_message"]["source"] != "pin"
        assert steps["rebase"]["source"] == "default"

    def test_a_runtime_with_no_model_set_reports_its_name(self) -> None:
        from sova.dashboard.services.model_map_service import build_model_map

        cfg = ProjectConfig(agent={"runtime": "codex"})
        assert _steps(build_model_map(cfg, runtime_honours_model=False))["develop"]["runs_as"] == "codex"

    def _develop_model(self, tier: str, *, honours: bool = True, **sections: object) -> dict:
        from sova.dashboard.services.model_map_service import develop_model_for
        from sova.llm.complexity import ComplexityTier

        cfg = ProjectConfig(agent={"model": "claude-sonnet-5-5"}, **sections)
        return develop_model_for(cfg, ComplexityTier(tier), runtime_honours_model=honours)

    # simple and moderate are the agent.model _develop_model() sets (the sonnet tier pins to it), not the built-in
    # default. complex and epic are another family, so they show the built-in opus.
    _SIZE_MODELS = {
        "trivial": "claude-haiku-5-5",
        "simple": "claude-sonnet-5-5",
        "moderate": "claude-sonnet-5-5",
        "complex": "claude-opus-5-6",
        "epic": "claude-opus-5-6",
    }

    def test_every_issue_size_has_an_expected_develop_model(self) -> None:
        from sova.llm.complexity import ComplexityTier

        assert set(self._SIZE_MODELS) == {tier.value for tier in ComplexityTier}, "a new size needs its model here"

    def test_the_develop_step_exists_and_its_absence_names_itself(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Looked up on use: a renamed step fails the one call with its name, never the module's import."""
        from sova.dashboard.services import model_map_service

        assert model_map_service._develop_step().step == "develop"
        monkeypatch.setattr(model_map_service, "_ROLE_BLOCKS", ())
        with pytest.raises(RuntimeError, match='no "develop" step'):
            model_map_service._develop_step()

    def test_with_no_default_model_the_develop_model_still_follows_the_size(self) -> None:
        """No agent.model leaves the built-in size routing: the develop step never falls to a provider default."""
        from sova.dashboard.services.model_map_service import develop_model_for
        from sova.llm.complexity import ComplexityTier

        cfg = ProjectConfig(agent={"model": ""})
        for tier in ComplexityTier:
            answer = develop_model_for(cfg, tier)
            assert answer["source"] == "size"
            assert answer["why"] == f"Picked by issue size ({tier.value})"
            assert answer["runs_as"], "a size always names a model"

    def test_triage_with_no_model_runs_on_the_provider_default(self) -> None:
        triage = _steps(self._payload())["triage"]
        assert (triage["model"], triage["source"]) == (None, "provider_default")

    def test_a_short_role_model_runs_as_its_exact_id(self) -> None:
        review = _steps(self._payload(roles={"reviewer_model": "sonnet"}))["review"]
        assert (review["model"], review["runs_as"], review["source"]) == ("sonnet", "claude-sonnet-5-6", "role")

    def test_extraction_falls_back_to_the_built_in_short_name(self) -> None:
        extraction = _steps(self._payload())["extraction"]
        assert (extraction["model"], extraction["runs_as"], extraction["source"]) == (
            "haiku",
            "claude-haiku-5-5",
            "built_in",
        )

    def test_each_step_lists_its_roles_fallback_chain(self) -> None:
        steps = _steps(self._payload(roles={"researcher_fallback_models": ["claude-haiku-5-5"]}))
        assert steps["research"]["fallbacks"] == ["claude-haiku-5-5"]
        # The default chain, minus the model already tried first.
        assert steps["rebase"]["fallbacks"] == ["claude-haiku-5-5"]
        assert steps["develop"]["fallbacks"] == _DEFAULT_CHAIN

    def test_a_step_picked_by_issue_size_skips_the_fallback_equal_to_each_sizes_model(self) -> None:
        fix = _steps(self._payload())["develop_fix"]
        chains = {entry["tier"]: entry["fallbacks"] for entry in fix["by_size"]}
        # The default chain is Sonnet then Haiku: a Sonnet run never retries Sonnet, a Haiku run never Haiku.
        assert chains["moderate"] == ["claude-haiku-5-5"]
        assert chains["trivial"] == ["claude-sonnet-5-5"]
        assert chains["complex"] == _DEFAULT_CHAIN

    def test_a_role_block_reports_whether_its_fallbacks_are_its_own(self) -> None:
        roles = {r["id"]: r for r in self._payload(roles={"reviewer_fallback_models": []})["roles"]}
        assert roles["reviewer"]["fallbacks"] == {"key": "roles.reviewer_fallback_models", "own": True, "models": []}
        assert roles["triage"]["fallbacks"]["own"] is False
        assert roles["triage"]["fallbacks"]["models"] == _DEFAULT_CHAIN


# ---------------------------------------------------------------------------
# Step rows and Pin all, against a project database (#1463)
# ---------------------------------------------------------------------------


async def _store_rows(project_dir: Path, rows: dict[str, object]) -> None:
    from sova.config.db_loader import save_setting
    from sova.config.loader import invalidate_config_cache
    from sova.db.session import get_session

    async with await get_session(project_dir=project_dir) as session, session.begin():
        for key, value in rows.items():
            await save_setting(session, key, value)
    invalidate_config_cache(project_dir)


@pytest.mark.usefixtures("_dispose_project_engines")
class TestStepModelRows:
    async def test_a_model_id_with_whitespace_is_refused(self, tmp_path: Path) -> None:
        from sova.settings.store import set_step_model

        assert "error" in await set_step_model(tmp_path, step="develop", model="claude opus")

    async def test_a_routing_table_set_by_the_environment_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from sova.settings.store import clear_step_model, set_step_model

        monkeypatch.setenv("SOVA_LLM_ROUTING", '{"develop": "x"}')
        assert (await set_step_model(tmp_path, step="develop", model="y"))["env_var"] == "SOVA_LLM_ROUTING"
        assert (await clear_step_model(tmp_path, step="develop"))["env_var"] == "SOVA_LLM_ROUTING"

    async def test_a_failed_read_back_is_reported_not_taken_for_an_empty_table(self, tmp_path: Path) -> None:
        from sova.settings import store

        await _store_rows(tmp_path, {"llm.routing.rearrange_commits": "claude-haiku-5-5"})
        with patch.object(store, "_current_routing", return_value=None):
            result = await store.clear_step_model(tmp_path, step="rearrange_commits")

        assert result["status"] == "ok"
        assert "could not be read back" in result["warning"]

    async def test_a_cancelled_clear_still_removes_the_toml_setting(self, tmp_path: Path) -> None:
        import asyncio

        from sova.settings import store

        started = asyncio.Event()
        release = asyncio.Event()
        order: list[str] = []

        async def slow_delete(*_args: object, **_kwargs: object) -> int:
            started.set()
            await release.wait()
            order.append("db")
            return 1

        def remove_toml(*_args: object, **_kwargs: object) -> bool:
            order.append("toml")
            return True

        with (
            patch.object(store, "_write_routing_rows", slow_delete),
            patch.object(store, "_remove_setting_from_toml", remove_toml),
        ):
            task = asyncio.create_task(store.clear_step_model(tmp_path, step="develop"))
            await started.wait()
            task.cancel()
            await asyncio.sleep(0)
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task

        assert order == ["db", "toml"]
        assert not store._get_update_lock(tmp_path).locked()

    async def test_a_cancelled_bulk_write_finishes_before_the_lock_is_released(self, tmp_path: Path) -> None:
        import asyncio

        from sova.settings import store

        started = asyncio.Event()
        release = asyncio.Event()
        finished: list[bool] = []

        async def slow_write(*_args: object, **_kwargs: object) -> None:
            started.set()
            await release.wait()
            finished.append(True)

        with patch.object(store, "_save_settings_in_one_transaction", slow_write):
            task = asyncio.create_task(store.update_config_many(tmp_path, {"roles.triage_model": "claude-sonnet-5-5"}))
            await started.wait()
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done(), "the cancelled caller must wait for the write"
            assert store._get_update_lock(tmp_path).locked()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task

        assert finished == [True]


@pytest.mark.usefixtures("_dispose_project_engines", "_firstparty")
class TestPinEndpointContract:
    def test_the_conflict_response_is_declared(self) -> None:
        from sova.dashboard.routers.settings import router

        route = next(r for r in router.routes if getattr(r, "path", "").endswith("/settings/models/pin"))
        assert 409 in route.responses


@pytest.mark.usefixtures("_dispose_project_engines")
class TestPinAll:
    async def test_pin_all_replaces_every_short_name(self, tmp_path: Path) -> None:
        from sova.config.loader import load_config
        from sova.settings.short_names import short_name_settings
        from sova.settings.store import pin_short_names

        await _store_rows(
            tmp_path,
            {
                "agent.model": "opus",
                "roles.reviewer_model": "sonnet",
                "agent.fallback_models": ["sonnet", "claude-haiku-5-5"],
                "roles.developer_fallback_models": ["haiku"],
                "llm.routing.extraction": "haiku",
                "roles.triage_model": "sonnet",
                "roles.planner_model": "sonnet",
                "confidence.model": "sonnet",
            },
        )
        assert len(short_name_settings(load_config(tmp_path))) >= 8

        result = await pin_short_names(tmp_path)

        assert result["status"] == "ok", result
        cfg = load_config(tmp_path)
        assert short_name_settings(cfg) == []
        assert cfg.agent.model == "claude-opus-5-6"
        assert cfg.roles.reviewer_model == "claude-sonnet-5-6"
        assert cfg.roles.triage_model == "claude-sonnet-5-6"
        assert cfg.agent.fallback_models == ["claude-sonnet-5-6", "claude-haiku-5-5"]
        assert cfg.roles.developer_fallback_models == ["claude-haiku-5-5"]
        # A routing row is pinned to agent.model's family first, as routing applies it.
        assert cfg.llm.routing == {"extraction": "claude-haiku-5-5"}

    async def test_pin_one_changes_only_that_setting(self, tmp_path: Path) -> None:
        from sova.config.loader import load_config
        from sova.settings.store import pin_short_names

        await _store_rows(tmp_path, {"roles.planner_model": "sonnet", "roles.triage_model": "sonnet"})
        result = await pin_short_names(tmp_path, keys=["roles.planner_model"])

        assert result["pinned"] == {"roles.planner_model": "claude-sonnet-5-6"}
        cfg = load_config(tmp_path)
        assert (cfg.roles.planner_model, cfg.roles.triage_model) == ("claude-sonnet-5-6", "sonnet")

    async def test_an_unresolved_name_takes_the_single_model_of_its_family(self, tmp_path: Path) -> None:
        from sova.config.loader import load_config
        from sova.settings.store import pin_short_names

        await _store_rows(tmp_path, {"llm.resolve_tier_aliases": False, "roles.triage_model": "sonnet"})
        catalog = ["claude-sonnet-5-5", "claude-haiku-5-5"]
        result = await pin_short_names(tmp_path, keys=["roles.triage_model"], catalog=catalog)

        assert result["pinned"] == {"roles.triage_model": "claude-sonnet-5-5"}
        assert load_config(tmp_path).roles.triage_model == "claude-sonnet-5-5"

    async def test_a_setting_changed_after_it_was_read_is_not_overwritten(self, tmp_path: Path) -> None:
        from sova.config.loader import load_config
        from sova.settings.store import update_config_many

        await _store_rows(tmp_path, {"roles.triage_model": "haiku"})
        result = await update_config_many(
            tmp_path, {"roles.triage_model": "claude-sonnet-5-5"}, expected={"roles.triage_model": "sonnet"}
        )

        assert result["conflict"] is True
        assert load_config(tmp_path).roles.triage_model == "haiku"

    async def test_a_failed_routing_write_reports_the_pins_already_stored(self, tmp_path: Path) -> None:
        from sova.config.loader import load_config
        from sova.settings import store

        await _store_rows(tmp_path, {"llm.routing.rearrange_commits": "haiku", "roles.reviewer_model": "sonnet"})
        with patch.object(store, "_write_routing_rows_to_completion", side_effect=OSError("down")):
            result = await store.pin_short_names(tmp_path)

        assert result["unavailable"] is True
        assert "roles.reviewer_model" in result["committed"]
        assert "llm.routing.rearrange_commits" not in result["committed"]
        assert load_config(tmp_path).roles.reviewer_model == "claude-sonnet-5-6"

    async def test_an_ambiguous_name_is_left_alone(self, tmp_path: Path) -> None:
        from sova.config.loader import load_config
        from sova.settings.store import pin_short_names

        await _store_rows(tmp_path, {"llm.resolve_tier_aliases": False, "roles.triage_model": "sonnet"})
        catalog = ["claude-sonnet-5-5", "claude-sonnet-5-2"]
        result = await pin_short_names(tmp_path, keys=["roles.triage_model"], catalog=catalog)

        assert result["pinned"] == {}
        assert [s["key"] for s in result["skipped"]] == ["roles.triage_model"]
        assert load_config(tmp_path).roles.triage_model == "sonnet"

    async def test_a_value_set_by_the_environment_is_not_pinned(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from sova.settings.store import pin_short_names

        monkeypatch.setenv("SOVA_ROLES_TRIAGE_MODEL", "haiku")
        result = await pin_short_names(tmp_path, keys=["roles.triage_model"])
        assert result["pinned"] == {}
        assert "SOVA_ROLES_TRIAGE_MODEL" in result["skipped"][0]["reason"]
