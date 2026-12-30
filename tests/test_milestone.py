"""Tests for sova.adapters.milestone: the shared milestone phase parser."""

from __future__ import annotations

from sova.adapters.milestone import extract_phase_order


class TestExtractPhaseOrder:
    def test_phase_zero_sorts_before_phase_one(self) -> None:
        assert extract_phase_order("Phase 0: Bootstrap") < extract_phase_order("Phase 1: Ship It")
