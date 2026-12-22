"""Tests for sova.core.local_sonar_rules: the SonarCloud rules checked on a change's added lines before it is pushed."""

from __future__ import annotations

import ast

import pytest

from sova.core.local_sonar_rules import check_file, cognitive_complexity, is_test_code, is_test_module

_COMPLEX = """
def f(a, b, c):
    for x in a:
        if x:
            for y in b:
                if y and c:
                    while c:
                        if c:
                            return 1
    return 0
"""

_SOURCE = "sova/m.py"
_TEST = "tests/test_m.py"


def _all_lines(source: str) -> set[int]:
    return set(range(1, source.count("\n") + 2))


def _complexity(source: str) -> int:
    func = ast.parse(source).body[0]
    assert isinstance(func, ast.FunctionDef)
    return cognitive_complexity(func, source.splitlines())


class TestEachRule:
    @pytest.mark.parametrize(
        ("path", "source", "rule"),
        [
            (_TEST, "def test_x():\n    assert 1 and 2\n", "python:S9073"),
            (_SOURCE, "with a:\n    with b:\n        pass\n", "python:S9154"),
            (_SOURCE, "x = 1  # noqa: BLE001 (a reason, with a comma)\n", "python:S7632"),
            (_SOURCE, "x = 1  # NOSONAR: reason\n", "python:S7632"),
            (_SOURCE, "# The calls marked NOSONAR(S7503) below stay async\n", "python:S7632"),
            (_SOURCE, _COMPLEX, "python:S3776"),
        ],
    )
    def test_fires_on_an_added_line(self, path: str, source: str, rule: str) -> None:
        assert [f.rule for f in check_file(path, source, _all_lines(source))] == [rule]

    @pytest.mark.parametrize(
        ("path", "source"),
        [
            (_TEST, "def test_x():\n    assert 1\n    assert 1 or 2\n"),
            (_SOURCE, "with a, b:\n    pass\nwith c:\n    x = 1\n    with d:\n        pass\n"),
            (_SOURCE, "x = 1  # noqa: BLE001 (a reason without one)\ny = 2  # noqa: E501, F401\n"),
            (_SOURCE, "z = 3  # NOSONAR(S7503)\nw = 4  # NOSONAR\n"),
            # Two directives in one comment token: SonarCloud reads each `#` segment on its own.
            (_SOURCE, "async def f():  # noqa: RUF029  # NOSONAR(S7503)\n    return 1\n"),
        ],
    )
    def test_accepted_forms_raise_nothing(self, path: str, source: str) -> None:
        assert check_file(path, source, _all_lines(source)) == []

    def test_findings_off_the_added_lines_are_not_new_code(self) -> None:
        assert check_file(_TEST, "def test_x():\n    assert 1 and 2\n", {1}) == []

    def test_a_file_that_does_not_parse_is_left_to_the_linter(self) -> None:
        assert check_file(_SOURCE, "def f(:\n", {1}) == []


class TestTestCodeScope:
    """SonarCloud judges test code by its own rule set: on main, S9073 is raised only in test modules and the
    main-code rules never under tests/."""

    @pytest.mark.parametrize(
        ("path", "test_code", "test_module"),
        [
            ("tests/test_x.py", True, True),
            ("pkg/x_test.py", True, True),
            ("tests/conftest.py", True, False),
            ("tests/process_fakes.py", True, False),
            ("sova/core/x.py", False, False),
            ("sova/testing.py", False, False),
        ],
    )
    def test_classifies_paths(self, path: str, test_code: bool, test_module: bool) -> None:
        assert (is_test_code(path), is_test_module(path)) == (test_code, test_module)

    def test_main_code_rules_skip_test_code(self) -> None:
        source = "with a:\n    with b:\n        pass\n" + _COMPLEX

        assert check_file("tests/conftest.py", source, _all_lines(source)) == []

    def test_a_composite_assert_counts_only_in_a_test_module(self) -> None:
        source = "def check():\n    assert 1 and 2\n"

        assert check_file("tests/process_fakes.py", source, {2}) == []
        assert check_file("sova/m.py", source, {2}) == []
        assert [f.rule for f in check_file("tests/test_m.py", source, {2})] == ["python:S9073"]


class TestCognitiveComplexity:
    def test_nesting_and_boolean_sequences(self) -> None:
        # for +1, if +2, for +3, if +4 (and +1), while +5, if +6.
        assert _complexity(_COMPLEX.lstrip("\n")) == 22

    def test_a_try_else_counts_like_an_if_else(self) -> None:
        source = (
            "def f(x):\n"
            "    try:\n"
            "        y = int(x)\n"
            "    except ValueError:\n"  # +1
            "        return 0\n"
            "    else:\n"  # +1
            "        if y:\n"  # +2 (nested in the else)
            "            return y\n"
            "    return 1\n"
        )

        assert _complexity(source) == 4

    def test_elif_chains_and_ternaries(self) -> None:
        source = (
            "def f(x):\n"
            "    if x:\n"  # +1
            "        return 1\n"
            "    elif x > 1:\n"  # +1
            "        return 2\n"
            "    else:\n"  # +1
            "        return 3 if x else 4\n"  # +2 (nested)
        )

        assert _complexity(source) == 5

    @pytest.mark.parametrize(
        ("source", "score"),
        [
            # A nested function and a lambda each add a nesting level: if +2, ternary +2.
            ("def f(x):\n    def g(y):\n        if y:\n            return 1\n    h = lambda y: 1 if y else 0\n", 4),
            # match +1, the if in a case body +2.
            ("def f(x):\n    match x:\n        case 1:\n            if x:\n                pass\n", 3),
            # A loop's else is a hybrid increment, like an if's: for +1, else +1.
            ("def f(x):\n    for i in x:\n        pass\n    else:\n        pass\n", 2),
            # finally adds nothing and does not nest: the two ifs +1 each.
            (
                "def f(x):\n    try:\n        if x:\n            pass\n    finally:\n        if x:\n            pass\n",
                2,
            ),
            ("def f(x):\n    try:\n        pass\n    except* ValueError:\n        pass\n", 1),
            # One increment per sequence of like operators: and-and is one, then or is another (if +1).
            ("def f(a, b, c, d):\n    if a and (b and c) or d:\n        pass\n", 3),
        ],
    )
    def test_nesting_constructs_and_operator_sequences(self, source: str, score: int) -> None:
        assert _complexity(source) == score

    def test_a_base_that_does_not_parse_leaves_the_finding_new(self) -> None:
        assert [f.rule for f in check_file(_SOURCE, _COMPLEX, _all_lines(_COMPLEX), base_text="def f(:\n")] == [
            "python:S3776"
        ]

    def test_a_function_already_over_the_limit_at_the_base_is_not_a_new_finding(self) -> None:
        edited = _COMPLEX.replace("return 0", "return 2")

        assert check_file(_SOURCE, edited, {10}, base_text=_COMPLEX) == []
        assert [f.rule for f in check_file(_SOURCE, edited, {10}, base_text="def f(a, b, c):\n    return 0\n")] == [
            "python:S3776"
        ]

    def test_a_complex_function_no_added_line_touches_is_not_new_code(self) -> None:
        assert check_file(_SOURCE, _COMPLEX + "X = 1\n", {11}) == []

    def test_a_property_getter_and_setter_are_each_checked(self) -> None:
        method = "\n".join("    " + line for line in _COMPLEX.strip().replace("def f(", "def f(self, ").splitlines())
        source = f"class C:\n    @property\n{method}\n\n    @f.setter\n    def f(self, value):\n        pass\n"
        base = (
            "class C:\n    @property\n    def f(self):\n        return 0\n\n"
            "    @f.setter\n    def f(self, value):\n        pass\n"
        )

        findings = check_file(_SOURCE, source, _all_lines(source), base_text=base)

        # The setter shares the getter's name: keyed by name alone, it hid the complex getter.
        assert [(f.rule, f.line) for f in findings] == [("python:S3776", 3)]

    @pytest.mark.parametrize("guard", ["if TYPE_CHECKING:", "try:"])
    def test_functions_under_a_module_level_block_are_checked(self, guard: str) -> None:
        nested = "\n".join("    " + line for line in _COMPLEX.strip().splitlines())
        tail = "\nexcept ImportError:\n    pass\n" if guard == "try:" else "\n"
        source = f"{guard}\n{nested}{tail}"

        assert [f.rule for f in check_file(_SOURCE, source, _all_lines(source))] == ["python:S3776"]
