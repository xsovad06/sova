"""HandoffSpec contract and write_step_handoff passthrough (sova/core/steps/_handoff_helpers.py)."""

from __future__ import annotations

import dataclasses
from decimal import Decimal

import pytest

from sova.core.steps._handoff_helpers import HandoffSpec


def _spec(**overrides: object) -> HandoffSpec:
    fields: dict[str, object] = {
        "role": "developer",
        "phase": "handoff",
        "summary": "dashboard text",
        "next_action": "review",
        "actions": (),
        "notification_message": "PR ready",
        "notification_subtitle": "Review",
        "result_summary": "handed off",
    }
    fields.update(overrides)
    return HandoffSpec(**fields)  # type: ignore[arg-type]


class TestHandoffSpecContract:
    def test_omitted_fields_take_their_documented_defaults(self) -> None:
        spec = _spec()

        assert spec.agent_summary is None
        assert spec.needs_human is False
        assert spec.human_message is None
        assert spec.cost_usd == Decimal("0")
        assert spec.awaiting_approval is False

    def test_is_frozen_and_keyword_only(self) -> None:
        with pytest.raises(dataclasses.FrozenInstanceError):
            _spec().needs_human = True  # type: ignore[misc]
        with pytest.raises(TypeError):
            HandoffSpec("developer")  # type: ignore[misc]
