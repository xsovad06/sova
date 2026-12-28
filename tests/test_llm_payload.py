"""Tests for the sova.llm.payload helpers and the call sites that use them."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
import structlog

from sova.llm.payload import TRUNCATION_MARKER, trim_check_output, trim_payload


class TestTrimPayloadTail:
    def test_at_limit_untouched(self) -> None:
        text = "x" * 100
        assert trim_payload(text, 100, label="t") == text

    def test_one_over_limit_trimmed(self) -> None:
        result = trim_payload("a" + "x" * 100, 100, label="t")
        assert result == f"{TRUNCATION_MARKER}\n" + "x" * 100

    def test_keeps_tail(self) -> None:
        result = trim_payload("A" * 50 + "B" * 20, 20, label="t")
        assert result.endswith("B" * 20)
        assert "A" not in result

    def test_marker_not_counted_against_limit(self) -> None:
        result = trim_payload("x" * 500, 100, label="t")
        assert len(result) == 100 + len(TRUNCATION_MARKER) + 1

    def test_empty_passes_through_without_log(self) -> None:
        with structlog.testing.capture_logs() as logs:
            assert trim_payload("", 10, label="t") == ""
        assert logs == []

    def test_multibyte_counted_as_characters(self) -> None:
        text = "é中" * 10
        result = trim_payload(text, 5, label="t")
        assert result == f"{TRUNCATION_MARKER}\n" + text[-5:]

    def test_retrim_does_not_stack_marker(self) -> None:
        once = trim_payload("x" * 500, 100, label="t")
        assert trim_payload(once, 100, label="t") == once

    def test_retrim_to_smaller_limit_keeps_one_marker(self) -> None:
        once = trim_payload("x" * 500, 100, label="t")
        twice = trim_payload(once, 50, label="t")
        assert twice == f"{TRUNCATION_MARKER}\n" + "x" * 50
        assert twice.count(TRUNCATION_MARKER) == 1

    def test_zero_limit_keeps_nothing(self) -> None:
        assert trim_payload("abc", 0, label="t") == f"{TRUNCATION_MARKER}\n"

    def test_logs_label_and_sizes_when_trimmed(self) -> None:
        with structlog.testing.capture_logs() as logs:
            trim_payload("x" * 300, 100, label="ci_failure_logs")
        events = [e for e in logs if e["event"] == "llm.payload.trimmed"]
        assert len(events) == 1
        assert events[0]["label"] == "ci_failure_logs"
        assert events[0]["original_chars"] == 300
        assert events[0]["kept_chars"] == 100
        assert events[0]["limit"] == 100

    def test_no_log_when_untouched(self) -> None:
        with structlog.testing.capture_logs() as logs:
            trim_payload("x" * 100, 100, label="t")
        assert logs == []


class TestTrimPayloadHead:
    def test_keeps_head_and_suffixes_marker(self) -> None:
        result = trim_payload("A" * 20 + "B" * 50, 20, label="t", keep="head")
        assert result == "A" * 20 + f"\n{TRUNCATION_MARKER}"

    def test_at_limit_untouched(self) -> None:
        text = "x" * 100
        assert trim_payload(text, 100, label="t", keep="head") == text

    def test_retrim_does_not_stack_marker(self) -> None:
        once = trim_payload("x" * 500, 100, label="t", keep="head")
        assert trim_payload(once, 100, label="t", keep="head") == once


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
    def test_oversized_spec_trimmed_keeping_head(self, tmp_path: Path) -> None:
        from sova.core.steps.develop import _DEVELOP_SPEC_LIMIT, _load_spec_for_develop

        _write_spec(tmp_path, "START" + "s" * (_DEVELOP_SPEC_LIMIT + 5000))
        content, _ = _load_spec_for_develop(_spec_ctx(tmp_path))
        assert "START" in content
        assert TRUNCATION_MARKER in content
        assert len(content) <= _DEVELOP_SPEC_LIMIT

    def test_oversized_spec_keeps_open_questions(self, tmp_path: Path) -> None:
        from sova.core.steps.develop import _DEVELOP_SPEC_LIMIT, _load_spec_for_develop

        _write_spec(tmp_path, "START" + "s" * (_DEVELOP_SPEC_LIMIT + 5000), questions="DECISION: use sqlite")
        content, _ = _load_spec_for_develop(_spec_ctx(tmp_path))
        assert "START" in content
        assert TRUNCATION_MARKER in content
        assert content.endswith("DECISION: use sqlite")
        assert len(content) <= _DEVELOP_SPEC_LIMIT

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

    def test_normal_spec_untouched(self, tmp_path: Path) -> None:
        from sova.core.steps.develop import _load_spec_for_develop

        _write_spec(tmp_path, "Plan the thing.")
        content, _ = _load_spec_for_develop(_spec_ctx(tmp_path))
        assert TRUNCATION_MARKER not in content
        assert "Open Questions" in content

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

    def test_logs_the_cut(self) -> None:
        with structlog.testing.capture_logs() as logs:
            result = _trim(_NOISE, "")
        assert [(e["event"], e["label"], e["keep"], e["original_chars"], e["kept_chars"]) for e in logs] == [
            ("llm.payload.trimmed", "t", "excerpts", len(_NOISE), len(result))
        ]

    def test_logs_a_bare_tail_when_the_limit_is_too_small_for_headings(self) -> None:
        with structlog.testing.capture_logs() as logs:
            assert _trim(_NOISE, "", limit=40) == _NOISE[-40:]
        assert [e["keep"] for e in logs] == ["tail"]

    @pytest.mark.parametrize(
        "message",
        [
            "FAIL: guard",
            "FAILED tests/a.py::t",
            "x FAILED y",
            "BUILD_FAILED",
            "ValueError: bad",
            "ERROR: no such target",
            "[ERROR] no such target",
            "src/a.py:12: error: Incompatible types  [arg-type]",
            "src/a.ts(3,7): error TS2322: Type mismatch",
            "error[E0308]: mismatched types",
            "  12:5  error  'x' is not defined  no-undef",
            "trim trailing whitespace.................................Failed",
            "fatal: not a git repository",
            "panic: runtime error",
            "thread 'main' panicked at src/main.rs:2:5:",
            "Traceback (most recent call last):",
            "Found 3 errors.",
        ],
    )
    def test_a_failure_early_in_stdout_survives_a_long_stderr(self, message: str) -> None:
        result = _trim(f"{_NOISE}\n{message}\n  detail one\n  detail two\n{_NOISE}", _NOISE)

        assert f"{message}\n  detail one\n  detail two\n" in result
        tails = result.partition("[last lines of stdout, earlier output omitted]")[2]
        assert tails.count("noise 1999") == 2, "the end of each stream"

    def test_finds_a_marker_split_by_colour_codes(self) -> None:
        assert "FAILED tests/a.py::t" in _trim(f"\x1b[31mFAI\x1b[1mLED\x1b[0m tests/a.py::t\n{_NOISE}", "")

    def test_the_most_telling_lines_win_and_keep_their_order(self) -> None:
        errors = "\n".join(f"ValueError number {i} {'e' * 60}" for i in range(500))
        result = _trim(f"FAIL: first\n{_NOISE}\n{errors}\nFAIL: second\n{errors}\n{_NOISE}", errors)

        assert 0 < result.index("FAIL: first") < result.index("FAIL: second")

    def test_expected_failures_do_not_outrank_an_error(self) -> None:
        expected = "\n".join(f"tests/test_{i}.py::t XFAIL {'x' * 60}" for i in range(500))
        result = _trim(f"ValueError: the reason\n{expected}\n{_NOISE}", "")

        assert "ValueError: the reason" in result

    def test_the_word_error_in_prose_is_no_marker(self) -> None:
        prose = "\n".join(f"checked error handling in module {i}, no error found" for i in range(500))

        assert "[failure lines in stdout]" not in _trim(f"{prose}\n{_NOISE}", "")

    def test_later_matches_win_within_a_tier(self) -> None:
        failures = "\n".join(f"FAILED tests/test_{i}.py::t {'f' * 60}" for i in range(500))
        result = _trim(f"{failures}\n{_NOISE}", "")

        assert "tests/test_499.py" in result
        assert "tests/test_0.py" not in result

    def test_a_noisy_stream_does_not_crowd_out_the_other(self) -> None:
        errors = "\n".join(f"Error number {i} {'e' * 60}" for i in range(500))

        reason = f"Error: the reason {'r' * 100}"

        assert reason in _trim(f"{reason}\n{_NOISE}\nError: exit 2\n{_NOISE}", f"{errors}\n{_NOISE}")

    def test_a_lower_tier_stream_keeps_its_best_marker(self) -> None:
        failures = "\n".join(f"FAILED tests/test_{i}.py::t {'f' * 60}" for i in range(50))

        result = _trim(f"Error: the reason here\n{_NOISE}", f"{failures}\n{_NOISE}")

        assert "Error: the reason here" in result
        assert "tests/test_49.py" in result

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

    @pytest.mark.parametrize(("stdout", "stderr"), [(_NOISE, ""), ("", _NOISE), (_NOISE, "short"), (_NOISE, _NOISE)])
    def test_without_markers_the_tails_use_the_whole_budget(self, stdout: str, stderr: str) -> None:
        result = _trim(stdout, stderr)

        assert len(result) > _LIMIT * 0.95
        assert result.endswith(stderr[-500:] or stdout[-500:])

    def test_one_marker_leaves_its_unused_share_to_the_tails(self) -> None:
        assert len(_trim(f"FAIL: a\n{_NOISE}", _NOISE)) > _LIMIT * 0.95

    @pytest.mark.parametrize("limit", [-1, 0, 1, 60, 120, 300, 900])
    def test_headings_count_toward_a_small_limit(self, limit: int) -> None:
        stream = f"{_NOISE}\nFAIL: a\n{'x' * 900}\nError b\n{_NOISE}"
        assert len(trim_check_output(stream, stream, limit, label="t")) <= max(limit, 0)
