"""Tests for model alias pinning and availability-based fallback.

Covers the fix for #826: generic aliases (opus, sonnet, haiku) resolved by
the CLI to unavailable versions on Vertex AI deployments. The fix pins
aliases to the configured agent.model when they share the same family, and
treats "model not available" errors as fallback-eligible.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from sova.core.workflow import _is_billing_failure
from sova.llm.complexity import ComplexityTier
from sova.llm.routing import (
    resolve_extraction_model,
    route_model,
    task_type_model_compatible,
)

# ---------------------------------------------------------------------------
# Unit tests for routing helper functions
# ---------------------------------------------------------------------------


_FULL_CATALOG = ["claude-opus-5", "claude-sonnet-5", "claude-haiku-4-5-20251001"]


class TestTaskTypeModelCompatible:
    """Issue #780: the runtime-compatibility check for a configured task-type route."""

    @pytest.mark.parametrize(
        ("model", "catalog", "expected"),
        [
            pytest.param(None, ["claude-opus-5"], True, id="none-model-is-compatible"),
            pytest.param("ollama/qwen3", None, True, id="no-cached-catalog-fails-open"),
            pytest.param("ollama/qwen3", [], True, id="empty-catalog-fails-open"),
            pytest.param("claude-sonnet-5", _FULL_CATALOG, True, id="exact-id-in-catalog-is-compatible"),
            pytest.param(
                "haiku", ["claude-haiku-4-5-20251001"], True, id="same-family-as-a-catalog-entry-is-compatible"
            ),
            pytest.param("haiku", ["claude-opus-5", "claude-sonnet-5"], False, id="different-family-is-incompatible"),
            pytest.param("ollama/qwen3:30b", _FULL_CATALOG, False, id="unrecognized-vendor-prefix-is-incompatible"),
            # Issue #780 review: "ollama/sonnet" contains "sonnet" but is not a Claude CLI id.
            pytest.param(
                "ollama/sonnet", _FULL_CATALOG, False, id="foreign-vendor-sharing-a-family-name-is-incompatible"
            ),
            pytest.param(
                "vertex_ai/claude-sonnet-4-5",
                ["vertex_ai/claude-sonnet-5"],
                True,
                id="same-vendor-prefix-and-family-is-compatible",
            ),
            # A model whose family this module doesn't yet know about (e.g. a new first-party family released
            # ahead of _MODEL_FAMILIES) must fall open rather than be judged incompatible.
            pytest.param(
                "claude-nova-1",
                ["claude-opus-5", "claude-sonnet-5"],
                True,
                id="unrecognized-family-falls-open-on-matching-vendor-prefix",
            ),
            pytest.param(
                "ollama/some-unknown-model",
                ["claude-opus-5", "claude-sonnet-5"],
                False,
                id="unrecognized-family-with-foreign-vendor-prefix-stays-incompatible",
            ),
        ],
    )
    def test_task_type_model_compatible(self, model: str | None, catalog: list[str] | None, expected: bool) -> None:
        assert task_type_model_compatible(model, catalog) is expected

    def test_dated_fable_id_is_compatible_with_curated_catalog(self) -> None:
        """Issue #780 review: a dated, pinned id in a recognized family (the
        configuration AGENTS.md recommends) must not be judged incompatible."""
        from sova.llm.models import CURATED_MODELS

        catalog = [m.id for m in CURATED_MODELS]
        assert task_type_model_compatible("claude-fable-5-1-20260301", catalog) is True

    def test_regression_every_curated_model_id_is_self_compatible(self) -> None:
        """A future CURATED_MODELS addition must stay compatible with itself:
        guards against a new family silently regressing this check (issue #780
        review)."""
        from sova.llm.models import CURATED_MODELS

        catalog = [m.id for m in CURATED_MODELS]
        for model_id in catalog:
            assert task_type_model_compatible(model_id, catalog) is True, model_id


# ---------------------------------------------------------------------------
# Unit tests for route_model with pinning
# ---------------------------------------------------------------------------


class TestRouteModelPinning:
    def test_default_routing_pins_to_agent_model(self) -> None:
        llm_config = MagicMock()
        llm_config.routing = {}

        model, reason = route_model(
            ComplexityTier.COMPLEX,
            llm_config=llm_config,
            agent_model="claude-opus-4-6",
        )
        assert model == "claude-opus-4-6"
        assert "pinned" in reason


# ---------------------------------------------------------------------------
# Unit tests for resolve_extraction_model
# ---------------------------------------------------------------------------


class TestResolveExtractionModel:
    def test_no_config_returns_haiku(self) -> None:
        assert resolve_extraction_model(None) == "haiku"

    @pytest.mark.parametrize(
        ("routing", "expected"),
        [
            pytest.param({}, "haiku", id="no-override-returns-haiku"),
            pytest.param({"extraction": ""}, "haiku", id="empty-string-override-falls-back-to-haiku"),
            pytest.param({"extraction": "sonnet"}, "sonnet", id="override-returns-configured-model"),
        ],
    )
    def test_routing_override(self, routing: dict[str, str], expected: str) -> None:
        llm_config = MagicMock()
        llm_config.routing = routing

        assert resolve_extraction_model(llm_config) == expected


# ---------------------------------------------------------------------------
# Integration test: resolve_model passes agent_model through
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Integration test: AssessStep end-to-end with pinned agent.model
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Tests for model-not-available fallback
# ---------------------------------------------------------------------------


class TestModelNotAvailableFallback:
    def test_model_not_available_variant(self) -> None:
        assert _is_billing_failure("model_not_available: claude-opus-5")
