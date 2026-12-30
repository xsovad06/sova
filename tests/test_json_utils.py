"""Tests for sova.utils.json module."""

from __future__ import annotations

import json

import pytest

from sova.utils.json import extract_json
from sova.utils.markdown import strip_code_fences


class TestExtractJson:
    """Test extract_json utility function."""

    @pytest.mark.parametrize(
        "text",
        [
            # From a planner error: empty response.
            pytest.param("", id="empty-response"),
            pytest.param("   \n\n  ", id="whitespace-only"),
            # Text without any JSON delimiters returns an empty string.
            pytest.param("This is just prose with no JSON at all.", id="no-json-found"),
        ],
    )
    def test_returns_empty_without_json(self, text: str) -> None:
        assert extract_json(text) == ""


class TestExtractJsonAgreesWithStripCodeFences:
    """extract_json() and strip_code_fences() (triage's stripper) accept the same wrapped output."""

    PAYLOAD = '{"suitability": "ready", "items": [1, 2]}'

    WRAPPERS = [
        pytest.param(f"```json\n{PAYLOAD}\n```", id="three-backticks"),
        pytest.param(f"```\n{PAYLOAD}\n```", id="bare-fence"),
        pytest.param(f"  \n```json\n{PAYLOAD}\n```\n\n", id="surrounding-whitespace"),
        pytest.param(f"```json\n{PAYLOAD}\n```  ", id="trailing-blanks-after-fence"),
        pytest.param(f"```json\n{PAYLOAD}\n", id="unclosed"),
        pytest.param(f"````json\n{PAYLOAD}\n````", id="four-backticks"),
        pytest.param(f"```json\n{PAYLOAD}\n`````", id="closing-wider-than-opening"),
        pytest.param(f"````json\n{PAYLOAD}\n```", id="closing-narrower-than-opening"),
        pytest.param(f"```json\n{PAYLOAD}```", id="closing-glued-to-last-line"),
        pytest.param(f"````json\n{PAYLOAD}````", id="four-backticks-glued-to-last-line"),
        pytest.param(f"```json{PAYLOAD}```", id="one-line-tag-glued-to-json"),
        pytest.param(f"```json {PAYLOAD}```", id="one-line-tag-then-blank"),
        pytest.param(f"```{PAYLOAD}```", id="one-line-no-tag"),
    ]

    @pytest.mark.parametrize("text", WRAPPERS)
    def test_both_helpers_yield_the_same_json(self, text: str) -> None:
        assert json.loads(extract_json(text)) == json.loads(strip_code_fences(text))
        assert json.loads(extract_json(text)) == json.loads(self.PAYLOAD)

    @pytest.mark.parametrize("text", [w for w in WRAPPERS if "\n" in w.values[0].strip()])
    def test_a_multi_line_wrapper_is_returned_exactly_as_stripped(self, text: str) -> None:
        assert extract_json(text) == strip_code_fences(text)

    @pytest.mark.parametrize(
        "text",
        [
            pytest.param(f"```json\n{PAYLOAD}\n```\nHope this helps.", id="prose-after-closing-fence"),
            pytest.param(f"Here is the result:\n```json\n{PAYLOAD}\n```", id="prose-before-fence"),
        ],
    )
    def test_surrounding_prose_is_tolerated(self, text: str) -> None:
        assert json.loads(extract_json(text)) == json.loads(self.PAYLOAD)

    def test_a_fenced_block_that_is_not_json_is_returned_unchanged(self) -> None:
        assert extract_json("```\nnot json at all\n```") == "not json at all"


class TestExtractJsonPreferKey:
    """``prefer_key`` picks the first object holding that key, else the first object, else extracts as without it."""

    def test_no_object_with_the_key_falls_back_to_the_first_value(self) -> None:
        assert json.loads(extract_json('{"a": 1} {"b": 2}', prefer_key="findings")) == {"a": 1}

    def test_no_object_with_the_key_skips_an_array_before_the_first_object(self) -> None:
        text = 'Counts [1, 2] then {"summaries": {"bugs": "none"}}'
        assert json.loads(extract_json(text, prefer_key="findings")) == {"summaries": {"bugs": "none"}}
        assert json.loads(extract_json(text)) == [1, 2]
