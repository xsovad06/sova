"""HandoffSpec contract and write_step_handoff passthrough (sova/core/steps/_handoff_helpers.py)."""

from __future__ import annotations

import dataclasses
from decimal import Decimal
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from sova.core.steps._handoff_helpers import HandoffSpec, write_step_handoff
from sova.ipc.handoff import HandoffAction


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


def _ctx(tmp_path: Path) -> MagicMock:
    return MagicMock(
        task_run_id=None,
        project_dir=tmp_path,
        notification_item={},
        addressed_external_findings=[],
        addressed_review_findings=[],
        pr_number=5,
        branch_name="feat/x",
        issue_number="1",
        diff_size_warning=None,
        own_cost_usd=Decimal("0"),
    )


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


class TestWriteStepHandoffPassthrough:
    async def test_every_spec_field_reaches_the_handoff_file_and_the_result(self, tmp_path: Path) -> None:
        action = HandoffAction(id="review", label="Review")
        spec = _spec(
            actions=(action,),
            agent_summary="agent text",
            needs_human=True,
            human_message="look",
            cost_usd=Decimal("1.5"),
        )
        with (
            patch("sova.core.steps._handoff_helpers.write_handoff_file") as write_file,
            patch("sova.core.steps._handoff_helpers.notify") as mock_notify,
        ):
            result = await write_step_handoff(_ctx(tmp_path), spec)

        handoff = write_file.call_args.args[1]
        assert (handoff.source, handoff.summary, handoff.next_actions) == ("developer", "dashboard text", [action])
        assert handoff.details["next_action"] == "review"
        assert result.success and result.summary == "handed off" and result.cost_usd == Decimal("1.5")
        assert result.awaiting_approval is False and result.notification_message is None
        assert mock_notify.call_args.args[2].endswith("| PR ready")
        assert mock_notify.call_args.kwargs["subtitle"] == "Review"

    async def test_awaiting_approval_sends_no_notice_and_hands_the_message_to_the_engine(self, tmp_path: Path) -> None:
        with (
            patch("sova.core.steps._handoff_helpers.write_handoff_file"),
            patch("sova.core.steps._handoff_helpers.notify") as mock_notify,
        ):
            result = await write_step_handoff(_ctx(tmp_path), _spec(awaiting_approval=True))

        mock_notify.assert_not_called()
        assert result.awaiting_approval is True
        assert result.notification_message == "PR ready"
