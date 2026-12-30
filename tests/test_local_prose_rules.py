"""Tests for sova.core.local_prose_rules: comment block and docstring length on added Python lines."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from sova.core.local_prose_rules import (
    COMMENT_BLOCK_RULE,
    DOCSTRING_RULE,
    ProseLimits,
    check_file,
    prose_findings,
)
from sova.core.new_code_coverage import merge_base
from tests.cobertura_helpers import git, make_feature_repo

LIMITS = ProseLimits()


def _comments(n: int, start: str = "") -> str:
    return "".join(f"{start}# line {i}\n" for i in range(n))


def _all_lines(text: str) -> set[int]:
    return set(range(1, text.count("\n") + 2))


def _func(doc_lines: int, body_lines: int = 1, *, name: str = "f", indent: str = "", prefix: str = "def") -> str:
    inner = indent + "    "
    if doc_lines == 1:
        doc = f'{inner}"""One line."""\n'
    else:
        middle = "".join(f"{inner}text {i}\n" for i in range(doc_lines - 2))
        doc = f'{inner}"""Summary.\n{middle}{inner}"""\n'
    body = "".join(f"{inner}x = {i}\n" for i in range(body_lines))
    return f"{indent}{prefix} {name}():\n{doc}{body}"


def _rules(text: str, added: set[int] | None = None, base: str | None = None, limits: ProseLimits = LIMITS) -> list:
    found = check_file("pkg/mod.py", text, _all_lines(text) if added is None else added, base, limits)
    return [(f.rule, f.line) for f in found]


class TestCommentBlocks:
    def test_one_added_line_in_an_old_long_block_makes_it_a_finding(self) -> None:
        text = _comments(9) + "x = 1\n"
        assert _rules(text, added={4}) == [(COMMENT_BLOCK_RULE, 1)]

    def test_trailing_comments_shebang_and_encoding_lines_are_not_a_block(self) -> None:
        header = "#!/usr/bin/env python3\n# -*- coding: utf-8 -*-\n"
        trailing = "".join(f"x{i} = {i}  # note\n" for i in range(9))
        assert _rules(header + _comments(5) + "\n" + trailing) == []

    @pytest.mark.parametrize(
        "text",
        [
            _comments(7) + "# prose-budget:\n",
            _func(9).replace("def f():", "def f():  # prose-budget:"),
        ],
    )
    def test_the_finding_says_that_a_marker_without_a_reason_was_ignored(self, text: str) -> None:
        (finding,) = check_file("pkg/mod.py", text, _all_lines(text), None, LIMITS)
        assert "no reason was ignored" in finding.message


class TestDocstrings:
    def test_the_body_counts_the_decorators_of_its_first_statement(self) -> None:
        nested = "    @wraps(f)\n    def g():\n" + "        pass\n" * 7
        assert _rules(_func(9, 0) + nested) == []

    def test_an_added_twin_does_not_take_the_unchanged_definitions_exemption(self) -> None:
        twin = _func(9)
        before = _func(9) + "\n" * 2
        start = before.count("\n") + 1
        added = set(range(start, start + twin.count("\n")))
        assert _rules(before + twin, added=added, base=_func(9)) == [(DOCSTRING_RULE, start + 1)]

    def test_a_property_accessor_is_compared_with_the_same_accessor(self) -> None:
        getter, setter = "@property\n" + _func(12), "@f.setter\n" + _func(1)
        edited = getter.replace("def f():", "def f(self) -> int:").replace("text 3", "reworded")
        long_setter = "@f.setter\n" + _func(9)
        text = edited + long_setter
        assert _rules(text, base=getter + setter) == [(DOCSTRING_RULE, edited.count("\n") + 3)]

    def test_a_setter_lengthened_to_the_getters_docstring_does_not_take_its_exemption(self) -> None:
        getter, setter = "@property\n" + _func(9), "@f.setter\n" + _func(1)
        long_setter = "@f.setter\n" + _func(9)
        added = set(range(getter.count("\n") + 3, (getter + long_setter).count("\n") + 1))
        assert _rules(getter + long_setter, added=added, base=getter + setter) == [
            (DOCSTRING_RULE, getter.count("\n") + 3)
        ]

    @pytest.mark.parametrize("scope", ["class C:\n", "class Renamed:\n"])
    def test_a_definition_moved_into_another_scope_keeps_its_exemption(self, scope: str) -> None:
        before = "class Old:\n" + _func(9, indent="    ")
        assert _rules(scope + _func(9, indent="    "), base=before) == []

    def test_a_copy_of_an_unmoved_definition_takes_no_exemption(self) -> None:
        text = _func(9) + "class C:\n" + _func(9, indent="    ")
        added = set(range(_func(9).count("\n") + 1, text.count("\n") + 1))
        assert _rules(text, added=added, base=_func(9)) == [(DOCSTRING_RULE, _func(9).count("\n") + 3)]

    @pytest.mark.parametrize(
        "after",
        ["def g():  # prose-budget: documents g", "# prose-budget: documents g\ndef g():"],
    )
    def test_the_next_functions_marker_exempts_nothing(self, after: str) -> None:
        text = _func(9, 0) + after + "\n    return 1\n"
        assert _rules(text) == [(DOCSTRING_RULE, 2)]


@pytest.mark.parametrize(
    "text",
    [
        "def f(:\n" + _comments(9),
        "x = '''\n" + _comments(9),
        "\x00" + _comments(9),
        "x = " + "-" * 200_000 + "1\n" + _comments(9),
    ],
)
def test_a_file_that_does_not_parse_has_no_finding(text: str) -> None:
    assert _rules(text) == []


def test_only_python_files_are_checked() -> None:
    assert check_file("README.md", _comments(9), set(range(1, 10)), None, LIMITS) == []


async def test_the_change_is_read_from_git(tmp_path: Path) -> None:
    repo = make_feature_repo(tmp_path)
    (repo / "sova" / "new.py").write_text(_comments(7), encoding="utf-8")
    (repo / "sova" / "bad.py").write_bytes(b"\xff\xfe" + _comments(9).encode())
    (repo / "sova" / "mod.py").unlink()
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "change")
    base = await merge_base(repo, "main")
    assert base is not None

    found = await prose_findings(repo, base, LIMITS)

    assert found is not None
    assert [(f.path, f.rule) for f in found] == [("sova/new.py", COMMENT_BLOCK_RULE)]


async def test_prose_findings_is_none_when_git_cannot_list_the_added_lines(tmp_path: Path) -> None:
    with patch("sova.core.local_prose_rules.added_lines", AsyncMock(return_value=None)):
        assert await prose_findings(tmp_path, "abc123", LIMITS) is None
