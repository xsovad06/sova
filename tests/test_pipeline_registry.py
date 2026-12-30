"""Tests for the configurable step pipeline registry (sova/core/steps/__init__.py)."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from sova.core.context import ExecutionContext
from sova.core.steps import (
    STEP_REGISTRY,
    build_configured_pipeline,
    build_pipeline,
    get_developer_step_names,
    validate_pipeline,
)
from sova.core.steps.base import BaseStep, StepResult


def test_step_registry_maps_to_base_step_subclasses() -> None:
    for step_cls in STEP_REGISTRY.values():
        assert issubclass(step_cls, BaseStep)


def test_every_step_has_a_gate_or_declares_no_artifact() -> None:
    """A step that neither overrides validate_output() nor sets no_artifact would fail its gate on every run."""
    for name, step_cls in STEP_REGISTRY.items():
        gated = step_cls.validate_output is not BaseStep.validate_output
        assert gated != step_cls.no_artifact, f"{name}: needs exactly one of a real gate or no_artifact"


class _UngatedStep(BaseStep):
    name = "ungated"

    async def execute(self, ctx: ExecutionContext) -> StepResult:
        return StepResult(success=True, summary="ok")


class _NoArtifactStep(_UngatedStep):
    name = "no_artifact"
    no_artifact = True


@pytest.mark.parametrize(("step_cls", "passed"), [(_UngatedStep, False), (_NoArtifactStep, True)])
async def test_base_gate_passes_only_a_declared_no_artifact_step(step_cls: type[BaseStep], passed: bool) -> None:
    gate = await step_cls().validate_output(MagicMock())
    assert gate.passed is passed


def test_build_pipeline_raises_on_duplicate_step_name() -> None:
    with pytest.raises(ValueError, match="Duplicate pipeline step"):
        build_pipeline(["sync", "assess", "commit", "commit", "push"])


def test_validate_pipeline_no_warnings_for_default_developer_pipeline() -> None:
    assert validate_pipeline(get_developer_step_names()) == []


def test_validate_pipeline_warns_on_resolve_review_threads_before_push() -> None:
    warnings = validate_pipeline(["address_review", "resolve_review_threads", "push"])
    assert any("push" in w and "resolve_review_threads" in w for w in warnings)


def test_validate_pipeline_warns_on_address_review_without_resolve_review_threads() -> None:
    """A pre-#1265 override only gets the late fallback from resolve_external_reviews, so it is warned about."""
    warnings = validate_pipeline(["address_review", "push", "monitor_ci", "resolve_external_reviews"])
    assert any("resolve_review_threads" in w and "after CI" in w for w in warnings)


def test_build_configured_pipeline_uses_configured_names_when_present() -> None:
    steps = build_configured_pipeline(get_developer_step_names(), ["sync", "commit"])
    assert [s.name for s in steps] == ["sync", "commit"]
