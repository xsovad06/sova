"""Tests for sova.core.local_prose_rules: comment block and docstring length on added Python lines."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from sova.config.models import ValidateConfig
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
    @pytest.mark.parametrize(("lines", "found"), [(6, False), (7, True)])
    def test_a_block_over_the_limit_is_a_finding(self, lines: int, found: bool) -> None:
        text = "x = 1\n" + _comments(lines, "    ") + "y = 2\n"
        assert _rules(text) == ([(COMMENT_BLOCK_RULE, 2)] if found else [])

    def test_an_untouched_long_block_is_not_a_finding(self) -> None:
        text = _comments(9) + "x = 1\n"
        assert _rules(text, added={10}) == []

    def test_one_added_line_in_an_old_long_block_makes_it_a_finding(self) -> None:
        text = _comments(9) + "x = 1\n"
        assert _rules(text, added={4}) == [(COMMENT_BLOCK_RULE, 1)]

    def test_a_blank_line_ends_a_block(self) -> None:
        assert _rules(_comments(4) + "\n" + _comments(4)) == []

    def test_the_marker_exempts_its_block(self) -> None:
        assert _rules(_comments(4) + "# prose-budget: a protocol table\n" + _comments(4)) == []

    @pytest.mark.parametrize(
        "directive",
        [
            "# noqa: E501",
            "# NOSONAR",
            "# type: ignore[attr-defined]",
            "# pragma: no cover",
            "# fmt: off",
            "# ruff: noqa",
        ],
    )
    def test_a_directive_is_not_counted_and_splits_the_block(self, directive: str) -> None:
        assert _rules(_comments(5) + f"{directive}\n" + _comments(5)) == []

    @pytest.mark.parametrize(
        "line", ["# a pragmatic choice", "# see the noqa list", "# not a type: ignore case", "# prose-budget:"]
    )
    def test_a_mention_of_a_directive_or_a_marker_without_a_reason_is_counted(self, line: str) -> None:
        assert _rules(_comments(5) + f"{line}\n" + _comments(5)) == [(COMMENT_BLOCK_RULE, 1)]

    def test_trailing_comments_shebang_and_encoding_lines_are_not_a_block(self) -> None:
        header = "#!/usr/bin/env python3\n# -*- coding: utf-8 -*-\n"
        trailing = "".join(f"x{i} = {i}  # note\n" for i in range(9))
        assert _rules(header + _comments(5) + "\n" + trailing) == []

    def test_a_marker_inside_a_string_exempts_nothing(self) -> None:
        text = 's = "# prose-budget: not a comment"\n' + _comments(7)
        assert _rules(text) == [(COMMENT_BLOCK_RULE, 2)]

    @pytest.mark.parametrize(("lines", "found"), [(6, False), (7, True)])
    def test_windows_line_endings_and_tabs_do_not_change_the_count(self, lines: int, found: bool) -> None:
        text = ("if x:\n" + _comments(lines, "\t") + "\tpass\n").replace("\n", "\r\n")
        assert _rules(text) == ([(COMMENT_BLOCK_RULE, 2)] if found else [])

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

    def test_an_explicit_limit_is_used_as_given(self) -> None:
        limits = ProseLimits.from_config(ValidateConfig(max_comment_block_lines=1, max_docstring_lines=1))
        assert limits == ProseLimits(comment_block=1, docstring=1)
        assert _rules(_comments(2), limits=limits) == [(COMMENT_BLOCK_RULE, 1)]


class TestDocstrings:
    @pytest.mark.parametrize(("doc_lines", "body_lines", "found"), [(9, 3, True), (9, 30, False), (8, 1, False)])
    def test_a_long_docstring_on_a_short_body_is_a_finding(self, doc_lines: int, body_lines: int, found: bool) -> None:
        assert _rules(_func(doc_lines, body_lines)) == ([(DOCSTRING_RULE, 2)] if found else [])

    def test_the_body_counts_the_decorators_of_its_first_statement(self) -> None:
        nested = "    @wraps(f)\n    def g():\n" + "        pass\n" * 7
        assert _rules(_func(9, 0) + nested) == []

    def test_a_body_of_only_the_docstring_counts_zero(self) -> None:
        assert _rules(_func(9, 0)) == [(DOCSTRING_RULE, 2)]

    def test_an_unchanged_docstring_is_not_a_finding(self) -> None:
        text = _func(9) + "\n\nX = 1\n"
        assert _rules(text, added={14}, base=_func(9)) == []

    def test_a_lengthened_docstring_is_a_finding_and_an_edit_that_does_not_grow_it_is_not(self) -> None:
        assert _rules(_func(9), added={3}, base=_func(2)) == [(DOCSTRING_RULE, 2)]
        assert _rules(_func(9), added={3}, base=_func(9)) == []

    @pytest.mark.parametrize("decorator", ["@overload\n", ""])
    def test_a_new_definition_does_not_inherit_the_exemption_of_an_existing_one(self, decorator: str) -> None:
        overload = decorator + _func(9)
        start = overload.count("\n") - 9
        text = overload + _func(12)
        added = set(range(1, overload.count("\n") + 1))
        assert _rules(text, added=added, base=_func(12)) == [(DOCSTRING_RULE, start)]

    def test_an_existing_definition_keeps_its_exemption_after_an_overload_is_inserted(self) -> None:
        overload = "@overload\n" + _func(1)
        edited = _func(12).replace("text 3", "reworded")
        added = set(range(1, 5)) | {(overload + edited).split("\n").index("    reworded") + 1}
        assert _rules(overload + edited, added=added, base=_func(12)) == []
        renamed_argument = edited.replace("def f():", "def f(a):")
        assert _rules(overload + renamed_argument, added=added | {5}, base=_func(12)) == []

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

    def test_a_base_that_does_not_parse_exempts_nothing(self) -> None:
        assert _rules(_func(9), base="def f(:\n") == [(DOCSTRING_RULE, 2)]

    def test_a_long_elif_chain_is_walked_without_recursion(self) -> None:
        chain = "if x == 0:\n    pass\n" + "".join(f"elif x == {i}:\n    pass\n" for i in range(1, 1100))
        text = chain + "else:\n" + _func(9, name="last", indent="    ")
        assert _rules(text) == [(DOCSTRING_RULE, chain.count("\n") + 3)]

    @pytest.mark.parametrize("where", ["def", "end", "after"])
    def test_the_marker_exempts_the_docstring(self, where: str) -> None:
        lines = _func(9).splitlines()
        if where == "after":
            lines.insert(10, "    # prose-budget: documents a wire format")
        else:
            index = 0 if where == "def" else 9
            lines[index] += "  # prose-budget: documents a wire format"
        assert _rules("\n".join(lines) + "\n") == []

    def test_the_marker_exempts_the_docstring_from_the_last_line_of_a_wrapped_signature(self) -> None:
        text = _func(9).replace("def f():", "def f(\n    a,\n):  # prose-budget: documents a wire format")
        assert _rules(text) == []

    @pytest.mark.parametrize(
        "after",
        ["def g():  # prose-budget: documents g", "# prose-budget: documents g\ndef g():"],
    )
    def test_the_next_functions_marker_exempts_nothing(self, after: str) -> None:
        text = _func(9, 0) + after + "\n    return 1\n"
        assert _rules(text) == [(DOCSTRING_RULE, 2)]

    def test_methods_nested_and_async_functions_are_checked_each(self) -> None:
        text = (
            "class C:\n"
            + _func(9, name="m", indent="    ")
            + _func(9, name="a", indent="    ", prefix="async def")
            + _func(1, name="outer")
            + _func(9, name="inner", indent="    ")
        )
        assert [rule for rule, _ in _rules(text)] == [DOCSTRING_RULE] * 3

    def test_module_and_class_docstrings_are_never_counted(self) -> None:
        long_doc = '"""Summary.\n' + "text\n" * 10 + '"""\n'
        text = long_doc + "class C:\n" + long_doc.replace('"""', '    """').replace("text", "    text") + "    x = 1\n"
        assert _rules(text) == []

    @pytest.mark.parametrize("quote", ["'''", 'r"""', 'b"""'])
    def test_other_quote_styles_are_measured_by_their_span(self, quote: str) -> None:
        text = _func(9, 2).replace('"""', quote, 1).replace('    """\n', f"    {quote[-3:]}\n", 1)
        # A bytes literal is not a docstring.
        assert _rules(text) == ([] if quote.startswith("b") else [(DOCSTRING_RULE, 2)])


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


@pytest.mark.parametrize(
    ("path", "doc_lines", "found"),
    [("sova/long.py", 12, False), ("sova/moved.py", 12, False), ("sova/moved.py", 13, True)],
)
async def test_the_base_docstring_is_read_from_git(tmp_path: Path, path: str, doc_lines: int, found: bool) -> None:
    repo = make_feature_repo(tmp_path)
    git(repo, "checkout", "-q", "main")
    (repo / "sova" / "long.py").write_text(_func(12), encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "long docstring")
    git(repo, "checkout", "-q", "-B", "feat")
    if path != "sova/long.py":
        git(repo, "mv", "sova/long.py", path)
    (repo / path).write_text(_func(doc_lines).replace("text 3", "reworded"), encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "change")
    base = await merge_base(repo, "main")
    assert base is not None

    findings = await prose_findings(repo, base, LIMITS)

    assert findings is not None
    assert [(f.path, f.rule) for f in findings] == ([(path, DOCSTRING_RULE)] if found else [])


async def test_prose_findings_is_none_when_git_cannot_list_the_added_lines(tmp_path: Path) -> None:
    with patch("sova.core.local_prose_rules.added_lines", AsyncMock(return_value=None)):
        assert await prose_findings(tmp_path, "abc123", LIMITS) is None
