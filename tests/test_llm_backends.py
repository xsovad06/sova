"""Tests for sova/llm/backends.py: backend detection and tier-alias serviceability.

Covers ``detect_backend`` (llm.provider + the two CLAUDE_CODE_USE_* env vars),
``backend_can_serve`` (fail-open predicate), and ``tier_candidates_for``
(override parsing with built-in fallback).
"""

from __future__ import annotations

import os
from unittest.mock import patch

from sova.config.models import LLMConfig
from sova.llm.backends import (
    TIER_NAMES,
    Backend,
    backend_can_serve,
    detect_backend,
    routing_env_vars_present,
    tier_candidates_for,
    tier_for_known_candidate,
)


class TestDetectBackend:
    def test_anthropic_provider_is_firstparty(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            assert detect_backend(LLMConfig(provider="anthropic", model="x")) == Backend.FIRSTPARTY

    def test_claude_code_use_bedrock_env_overrides_claude_code(self) -> None:
        with patch.dict(os.environ, {"CLAUDE_CODE_USE_BEDROCK": "1"}, clear=True):
            assert detect_backend(LLMConfig(provider="claude-code")) == Backend.BEDROCK

    def test_never_raises_on_a_malformed_cfg(self) -> None:
        class _NotAConfig:
            pass

        assert detect_backend(_NotAConfig()) == Backend.LITELLM  # type: ignore[arg-type]

    def test_empty_env_mapping_is_distinct_from_none(self) -> None:
        """An explicit empty mapping is a real 'nothing set' answer, not 'use os.environ'."""
        with patch.dict(os.environ, {"CLAUDE_CODE_USE_BEDROCK": "1"}, clear=True):
            assert detect_backend(LLMConfig(provider="claude-code"), env={}) == Backend.FIRSTPARTY


class TestRoutingEnvVarsPresent:
    def test_false_when_neither_var_is_set(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            assert routing_env_vars_present() is False


class TestBackendCanServe:
    def test_qualified_vertex_id_is_accepted_on_vertex(self) -> None:
        assert backend_can_serve(Backend.VERTEX, "claude-sonnet-4-5@20250929") is True

    def test_at_pinned_vertex_id_rejected_on_firstparty(self) -> None:
        """Issue #1029: an @-pinned snapshot ID is Vertex's dialect, not Anthropic's direct API."""
        assert backend_can_serve(Backend.FIRSTPARTY, "claude-sonnet-4-5@20250929") is False

    def test_bedrock_style_id_rejected_off_bedrock(self) -> None:
        for backend in (Backend.FIRSTPARTY, Backend.VERTEX, Backend.LITELLM):
            assert backend_can_serve(backend, "us.anthropic.claude-sonnet-4-5-20250929-v1:0") is False
            assert backend_can_serve(backend, "anthropic.claude-sonnet-4-5-20250929-v1:0") is False


def _reverse_alias(tier: str) -> str:
    """opus/smart and sonnet/fast and haiku/cheap share identical candidate lists."""
    pairs = {"opus": "smart", "smart": "opus", "sonnet": "fast", "fast": "sonnet", "haiku": "cheap", "cheap": "haiku"}
    return pairs[tier]


class TestTierForKnownCandidate:
    def test_known_vertex_candidate_resolves_to_its_tier(self) -> None:
        for tier in TIER_NAMES:
            for candidate in tier_candidates_for(Backend.VERTEX, tier):
                assert tier_for_known_candidate(candidate) in (tier, _reverse_alias(tier))


class TestTierCandidatesFor:
    def test_override_wins_over_builtin(self) -> None:
        overrides = {"vertex:opus": "custom-opus-id"}
        assert tier_candidates_for(Backend.VERTEX, "opus", overrides) == ["custom-opus-id"]

    def test_empty_override_falls_back_to_builtin(self) -> None:
        overrides = {"vertex:opus": ""}
        assert tier_candidates_for(Backend.VERTEX, "opus", overrides) == tier_candidates_for(Backend.VERTEX, "opus")

    def test_unknown_tier_and_backend_returns_empty(self) -> None:
        assert tier_candidates_for(Backend.FIRSTPARTY, "opus") == []
