"""Tests for the sova.llm.payload helpers and the call sites that use them."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
import structlog

from sova.llm.payload import TRUNCATION_MARKER, trim_check_output, trim_payload


class TestTrimPayloadTail:
    def test_one_over_limit_trimmed(self) -> None:
        result = trim_payload("a" + "x" * 100, 100, label="t")
        assert result == f"{TRUNCATION_MARKER}\n" + "x" * 100

    def test_zero_limit_keeps_nothing(self) -> None:
        assert trim_payload("abc", 0, label="t") == f"{TRUNCATION_MARKER}\n"


def _write_spec(tmp_path: Path, solution: str, questions: str = "last") -> None:
    specs_dir = tmp_path / ".claude" / "specs"
    specs_dir.mkdir(parents=True)
    (specs_dir / "42-feature.md").write_text(
        f"# Spec: Test task\n**Status**: approved\n\n## Solution\n{solution}\n\n## Open Questions\n{questions}\n"
    )


def _spec_ctx(tmp_path: Path) -> MagicMock:
    from tests.test_spec_provenance import _make_ctx

    return _make_ctx(project_dir=tmp_path, working_dir=tmp_path)


class TestSpecContextCap:
    def test_oversized_open_questions_capped(self, tmp_path: Path) -> None:
        from sova.core.steps.develop import _DEVELOP_SPEC_LIMIT, _load_spec_for_develop

        _write_spec(tmp_path, "START plan", questions="q" * (_DEVELOP_SPEC_LIMIT * 2))
        content, _ = _load_spec_for_develop(_spec_ctx(tmp_path))
        assert "START plan" in content
        assert len(content) <= _DEVELOP_SPEC_LIMIT

    def test_open_questions_over_own_cap_kept_whole_when_context_fits(self) -> None:
        from sova.core.steps.develop import _SPEC_QUESTIONS_LIMIT, _cap_spec_context

        questions = "q" * (_SPEC_QUESTIONS_LIMIT + 100) + "ANSWER"
        result = _cap_spec_context("short plan", questions)
        assert TRUNCATION_MARKER not in result
        assert result == f"short plan\n\n{questions}"

    def test_caveat_survives_trim(self, tmp_path: Path) -> None:
        from sova.core.spec_utils import SpecFreshness, spec_freshness_caveat
        from sova.core.steps.develop import _DEVELOP_SPEC_LIMIT, _load_spec_for_develop

        _write_spec(tmp_path, "s" * (_DEVELOP_SPEC_LIMIT + 5000))
        ctx = _spec_ctx(tmp_path)
        ctx.task = None
        content, note = _load_spec_for_develop(ctx)
        assert note
        assert content.startswith(spec_freshness_caveat(SpecFreshness.UNVERIFIABLE)[:40])
        assert TRUNCATION_MARKER in content


_LIMIT = 3000
_NOISE = "\n".join(f"noise {i}" for i in range(2000))


def _trim(stdout: str, stderr: str, limit: int = _LIMIT) -> str:
    result = trim_check_output(stdout, stderr, limit, label="t")
    assert len(result) <= limit
    return result


class TestTrimCheckOutput:
    def test_output_that_fits_is_returned_whole_without_a_log(self) -> None:
        with structlog.testing.capture_logs() as logs:
            assert _trim("FAIL: a\n", "\x1b[31mwarning\x1b[0m\n") == "FAIL: a\nwarning"
            assert _trim("", "") == ""
        assert logs == []

    def test_logs_a_bare_tail_when_the_limit_is_too_small_for_headings(self) -> None:
        with structlog.testing.capture_logs() as logs:
            assert _trim(_NOISE, "", limit=40) == _NOISE[-40:]
        assert [e["keep"] for e in logs] == ["tail"]

    def test_finds_a_marker_split_by_colour_codes(self) -> None:
        assert "FAILED tests/a.py::t" in _trim(f"\x1b[31mFAI\x1b[1mLED\x1b[0m tests/a.py::t\n{_NOISE}", "")

    def test_the_most_telling_lines_win_and_keep_their_order(self) -> None:
        errors = "\n".join(f"ValueError number {i} {'e' * 60}" for i in range(500))
        result = _trim(f"FAIL: first\n{_NOISE}\n{errors}\nFAIL: second\n{errors}\n{_NOISE}", errors)

        assert 0 < result.index("FAIL: first") < result.index("FAIL: second")

    def test_later_matches_win_within_a_tier(self) -> None:
        failures = "\n".join(f"FAILED tests/test_{i}.py::t {'f' * 60}" for i in range(500))
        result = _trim(f"{failures}\n{_NOISE}", "")

        assert "tests/test_499.py" in result
        assert "tests/test_0.py" not in result

    def test_repeats_are_quoted_once(self) -> None:
        result = _trim("Error: only once\n" + "Error: again\n" * 5000 + _NOISE, "")

        assert result.count("Error: again") == 1
        assert "Error: only once" in result

    def test_a_marker_in_a_tail_is_not_quoted_again(self) -> None:
        failure = "FAILED tests/a.py::t\n  detail"
        result = _trim(f"{failure}\n{_NOISE}\n{failure}\n{_NOISE[-200:]}", f"{_NOISE}\nFAIL: b")

        assert result.count("FAILED tests/a.py::t") == 1
        assert result.count("FAIL: b") == 1

    @pytest.mark.parametrize("tail", [_NOISE, ""], ids=["both-outside-the-tail", "repeat-in-the-tail"])
    def test_a_bare_repeat_does_not_hide_the_details(self, tail: str) -> None:
        result = _trim(f"FAIL: guard\n  commit abc deletes 224 lines\n{_NOISE}\nFAIL: guard\n{tail}", "")

        assert "FAIL: guard\n  commit abc deletes 224 lines" in result

    def test_excerpts_carry_the_lines_before_and_are_separated(self) -> None:
        result = _trim(f"{_NOISE}\nbefore one\nFAIL: one\n{_NOISE}\nbefore two\nFAIL: two\n{_NOISE}", "")

        first = result.index("before one\nFAIL: one\n")
        second = result.index("before two\nFAIL: two\n")
        assert "\n[...]\n" in result[first:second]

    def test_a_line_longer_than_the_budget_is_clipped_around_its_marker(self) -> None:
        huge = f"{'a' * 9000} FAILED here {'b' * 9000}"
        result = _trim(f"FAILED other\n{_NOISE}\n{huge}\n{_NOISE}", "")

        assert "a FAILED here b" in result
        assert "FAILED other" in result

    @pytest.mark.parametrize("limit", [-1, 0, 1, 60, 120, 300, 900])
    def test_headings_count_toward_a_small_limit(self, limit: int) -> None:
        stream = f"{_NOISE}\nFAIL: a\n{'x' * 900}\nError b\n{_NOISE}"
        assert len(trim_check_output(stream, stream, limit, label="t")) <= max(limit, 0)
