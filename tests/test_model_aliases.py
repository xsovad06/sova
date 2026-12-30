"""Tests for the client-side model alias map (``llm.model_aliases``).

Alias resolution is deliberately client-side: ``normalize_model_name`` is
provider-owned and a no-op on the default claude-code path, so it cannot serve
as the alias layer (docs/model-selection-architecture.md, Q3). These tests cover
``select_model`` itself, its wiring into every client entry point and into the
fallback chain, and the parity guarantee that an empty map changes nothing.

``create_provider(LLMConfig)`` is covered here too: taking the whole config
section is what keeps a newly added field like ``model_aliases`` from silently
no-opping at a call site that forwards a hand-picked kwarg subset
(docs/model-selection-risk-assessment.md, R12).
"""

from __future__ import annotations

from contextlib import contextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import sova.llm as llm_pkg
from sova.config.models import AgentConfig, LLMConfig, ProjectConfig, RolesConfig
from sova.llm import client
from sova.llm.backends import Backend, tier_candidates_for
from sova.llm.models import BatchRequest as _BR
from sova.llm.models import resolve_model_alias

_ALIASES = {"smart": "ollama/llama3.1:70b"}


@contextmanager
def _routed_via(var_name: str, value: str = "1"):
    """Simulate a deployment with env-based Vertex/Bedrock routing for the Claude CLI.

    ``resolve_alias()`` detects the backend from the environment a spawned
    Claude CLI child would actually see, not this (test) process's own raw
    ``os.environ``: ``CLAUDE_CODE_USE_VERTEX``/``CLAUDE_CODE_USE_BEDROCK`` are
    stripped from a spawned child unless ``agent.env_passthrough`` opts them
    back in (``sova/utils/env.py``). A deployment that genuinely routes
    through Vertex/Bedrock via these vars must configure that passthrough, so
    tests simulate that configuration rather than only setting the raw var.
    """
    with (
        patch.dict("os.environ", {var_name: value}, clear=True),
        patch("sova.utils.env.configured_passthrough", return_value=(var_name,)),
    ):
        yield


@pytest.fixture(autouse=True)
def _reset_state():
    """Reset the provider and the process-local availability cache per test."""
    client.reset_provider()
    client.reset_availability_cache()
    yield
    client.reset_provider()
    client.reset_availability_cache()


def _cfg(aliases: dict[str, str] | None = None, *fallbacks: str) -> ProjectConfig:
    """Project config on the LiteLLM provider with *aliases* and a fallback chain."""
    return ProjectConfig(
        llm=LLMConfig(provider="litellm", model="claude-sonnet-4-6", model_aliases=aliases or {}),
        agent=AgentConfig(model="opus", fallback_models=list(fallbacks)),
    )


# ---------------------------------------------------------------------------
# select_model()
# ---------------------------------------------------------------------------


class TestSelectModel:
    def test_missing_config_passes_through(self) -> None:
        assert client.select_model("smart", None) == "smart"


def _llm_cfg(aliases: dict[str, str] | None = None, **kwargs) -> LLMConfig:
    """The whole ``llm`` section, on the permissive LiteLLM backend by default."""
    return LLMConfig(provider="litellm", model="claude-sonnet-4-6", model_aliases=aliases or {}, **kwargs)


class TestResolveAlias:
    """The backend-aware helper ``select_model`` and ``create_provider`` both build on."""

    def test_unmapped_name_passes_through(self) -> None:
        assert client.resolve_alias("opus", _llm_cfg(_ALIASES)) == "opus"

    def test_scoped_key_wins_over_bare_key(self) -> None:
        cfg = _llm_cfg({"opus": "bare-target", "litellm:opus": "scoped-target"})
        assert client.resolve_alias("opus", cfg) == "scoped-target"


class TestResolveAliasBackendAware:
    """Tier-name fallthrough when the detected backend can't serve a bare tier name."""

    def test_bare_tier_name_resolves_on_firstparty(self) -> None:
        """SOVA resolves a bare tier name itself rather than leaving it to the CLI (issue #619)."""
        cfg = LLMConfig(provider="claude-code")
        with patch.dict("os.environ", {}, clear=True):
            resolved = client.resolve_alias("opus", cfg)
        assert resolved == resolve_model_alias("opus")
        assert resolved != "opus"


class TestResolveAliasScrubbedEnvironment:
    """CodeRabbit (PR #1106): detection must match the spawned CLI child's env.

    ``CLAUDE_CODE_USE_VERTEX``/``CLAUDE_CODE_USE_BEDROCK`` are stripped from a
    spawned Claude CLI child's environment unless ``agent.env_passthrough``
    opts them back in (``sova/utils/env.py:scrub_agent_env``). A raw var set
    in the resolving process's own environment but never passed through must
    not be treated as routing: the child will run firstParty regardless, and
    resolving to an ``@``-pinned Vertex ID would hand that child a model it
    cannot serve.
    """

    def test_configured_passthrough_is_not_consulted_when_no_routing_var_is_set(self) -> None:
        """The config-load behind configured_passthrough() is skipped in the common case."""
        cfg = LLMConfig(provider="claude-code")
        with (
            patch.dict("os.environ", {}, clear=True),
            patch("sova.utils.env.configured_passthrough") as mock_passthrough,
        ):
            client.resolve_alias("opus", cfg)
        mock_passthrough.assert_not_called()


class TestResolveAliasShippedDefaults:
    """#1381: the pinned defaults replaced bare tiers, so an unset key must keep its Vertex/Bedrock candidate."""

    def test_vertex_provider_candidate_gets_vertex_ai_prefix(self) -> None:
        resolved = client.resolve_alias(RolesConfig().triage_model, LLMConfig(provider="vertex", model="x"))
        assert resolved == f"vertex_ai/{tier_candidates_for(Backend.VERTEX, 'sonnet')[0]}"

    def test_the_former_tier_alias_governs_the_unset_agent_model(self) -> None:
        cfg = LLMConfig(provider="claude-code", model_aliases={"opus": "claude-opus-4-6"})
        with patch.dict("os.environ", {}, clear=True):
            assert client.resolve_alias(AgentConfig().model, cfg) == "claude-opus-4-6"


class TestTierCandidatesOverrideJsonArray:
    def test_json_array_override_is_parsed(self) -> None:
        cfg = LLMConfig(
            provider="claude-code",
            tier_candidates={"vertex:opus": '["custom-opus-a", "custom-opus-b"]'},
        )
        with _routed_via("CLAUDE_CODE_USE_VERTEX"):
            assert client.resolve_alias("opus", cfg) == "custom-opus-a"


# ---------------------------------------------------------------------------
# Wiring into invoke() / invoke_command() / invoke_streaming()
# ---------------------------------------------------------------------------


class TestAliasedBatch:
    """``invoke_batch`` is the fourth entry point and must alias like the other three."""

    async def _run(self, cfg, requests):
        provider = MagicMock()
        provider.invoke_batch = AsyncMock(return_value=[])
        with (
            patch.object(client, "get_provider", return_value=provider),
            patch.object(client, "_try_load_config", return_value=cfg),
            patch("sova.llm.providers.anthropic_batch.create_batch_provider", return_value=None),
        ):
            await client.invoke_batch([_BR(custom_id=c, prompt=p, model=m) for c, p, m in requests])
        return provider.invoke_batch.call_args.args[0]

    async def test_empty_model_is_left_alone(self) -> None:
        """An empty model is BatchRequest's provider-default sentinel, not a lookup key."""
        sent = await self._run(_cfg({"": "opus"}), [("1", "prompt", "")])
        assert [r.model for r in sent] == [""]

    async def test_falsy_alias_target_is_not_discarded(self) -> None:
        """A legitimate empty-string alias target must survive, not fall back to req.model.

        Regression test for the ``model or req.model`` falsy-default bug: an alias
        resolving to ``""`` is falsy but not None, so it must still win over the
        original (unaliased) request model.
        """
        sent = await self._run(_cfg({"foo": ""}), [("1", "prompt", "foo")])
        assert [r.model for r in sent] == [""]


# ---------------------------------------------------------------------------
# Wiring into the fallback chain
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# create_provider(LLMConfig) and config registration
# ---------------------------------------------------------------------------


class TestModelAliasesConfig:
    def test_exported_from_the_package(self) -> None:
        """select_model sits alongside its sibling resolvers in the public surface."""
        assert llm_pkg.select_model is client.select_model
        assert "select_model" in llm_pkg.__all__


class TestResolveAliasPinnedIdDrift:
    """Issue #1029: a pinned ID reached directly (not via a tier alias) whose backend drifted."""

    def test_vertex_pinned_id_used_directly_corrects_on_firstparty(self) -> None:
        """agent.model pinned to a Vertex snapshot ID, deployment since moved off Vertex."""
        pinned = tier_candidates_for(Backend.VERTEX, "sonnet")[0]
        cfg = LLMConfig(provider="claude-code")
        with patch.dict("os.environ", {}, clear=True):
            resolved = client.resolve_alias(pinned, cfg)
        assert resolved == resolve_model_alias("sonnet")
        assert resolved != pinned
