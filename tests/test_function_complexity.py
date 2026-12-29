"""Tests for ``invariants/function-complexity.sh``, the warning-only function size check (#1386).

The default mode names what a branch adds or grows past a limit; ``--all`` counts the whole tree against
the recorded baseline and ``--list`` names it. ``--all`` over this repository runs in ``make lint-tree``.
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from textwrap import indent

import pytest

from tests.conftest import INVARIANTS_DIR, InvariantRepo

SCRIPT = "function-complexity.sh"
MODULE = "sova/core/example.py"


def function(name: str, *, lines: int = 2, params: int = 0, depth: int = 0) -> str:
    """Source of a function ``lines`` long with ``params`` parameters and blocks nested ``depth`` deep."""
    signature = ", ".join(f"p{i}" for i in range(params))
    blocks = [f"{'    ' * (level + 1)}if True:" for level in range(depth)]
    body = [*blocks, f"{'    ' * (depth + 1)}pass"]
    body += ["    pass"] * (lines - 1 - len(body))
    return "\n".join([f"def {name}({signature}):", *body]) + "\n"


def run(repo: InvariantRepo, *args: str, github: bool = False) -> subprocess.CompletedProcess[str]:
    env = {key: value for key, value in repo.env.items() if key != "GITHUB_ACTIONS"}
    if github:
        env["GITHUB_ACTIONS"] = "true"
    return subprocess.run(
        ["bash", str(INVARIANTS_DIR / SCRIPT), *args], env=env, capture_output=True, text=True, check=False
    )


def five_deep(*headers: str, closer: str = "", define: str = "def") -> str:
    """Source of a function ``f`` with five nested blocks, each opened by ``headers`` and ended by ``closer``."""
    body = "pass\n"
    for _ in range(5):
        for header in reversed(headers):
            body = f"{header}\n{indent(body, '    ')}"
        body += closer
    return f"{define} f(x, y):\n{indent(body, '    ')}"


ELIF_CHAIN = "def f(x):\n    if x == 0:\n        pass\n" + "    elif x:\n        pass\n" * 6


def warnings_after(repo: InvariantRepo, source: str, *, before: str | None = None, github: bool = False) -> str:
    """Put ``before`` on main, change it to ``source`` on a branch, and return what the check prints."""
    if before is not None:
        repo.write(MODULE, before)
        repo.land_on_main("feat(core): before")
    repo.start_branch()
    repo.write(MODULE, source)
    repo.commit("feat(core): after")
    result = run(repo, str(repo.dir), "main", github=github)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


@pytest.mark.parametrize(
    ("at_limit", "over_limit", "reported"),
    [
        pytest.param({"lines": 120}, {"lines": 121}, "121 lines", id="lines"),
        pytest.param({"params": 8}, {"params": 9}, "9 parameters", id="parameters"),
        pytest.param({"depth": 4, "lines": 7}, {"depth": 5, "lines": 8}, "5 nested blocks", id="nesting"),
    ],
)
def test_a_new_function_is_named_only_when_over_a_limit(
    invariant_repo: InvariantRepo, at_limit: dict[str, int], over_limit: dict[str, int], reported: str
) -> None:
    out = warnings_after(invariant_repo, function("small", **at_limit) + "\n\n" + function("big", **over_limit))
    assert re.search(rf"^  {re.escape(MODULE)}:\d+: big: {reported} \(new\)$", out, re.M), out
    assert "small" not in out


def test_a_function_that_was_already_over_is_named_only_when_it_grows(invariant_repo: InvariantRepo) -> None:
    before = function("grows", lines=130) + function("shrinks", lines=140) + function("same", lines=150)
    after = function("grows", lines=131) + function("shrinks", lines=139) + function("same", lines=150)
    out = warnings_after(invariant_repo, after, before=before)
    assert f"  {MODULE}:1: grows: 131 lines (was 130)" in out
    assert "shrinks" not in out
    assert "same" not in out


def test_a_function_that_crosses_a_limit_is_named(invariant_repo: InvariantRepo) -> None:
    out = warnings_after(invariant_repo, function("f", params=9), before=function("f", params=8))
    assert f"  {MODULE}:1: f: 9 parameters (was 8)" in out


def test_a_renamed_file_is_compared_with_its_old_name(invariant_repo: InvariantRepo) -> None:
    invariant_repo.write(MODULE, function("f", lines=130))
    invariant_repo.land_on_main("feat(core): before")
    invariant_repo.start_branch()
    invariant_repo.git("mv", MODULE, "sova/core/renamed.py")
    invariant_repo.commit("refactor(core): rename")
    result = run(invariant_repo, str(invariant_repo.dir), "main")
    assert (result.returncode, result.stdout) == (0, "")


def test_methods_and_nested_functions_are_measured_on_their_own(invariant_repo: InvariantRepo) -> None:
    deep = "\n".join(f"{'    ' * (level + 3)}if True:" for level in range(5)) + f"\n{'    ' * 8}pass\n"
    source = f"class Box:\n    def outer(self):\n        def inner():\n    {deep.replace(chr(10), chr(10) + '    ')}"
    out = warnings_after(invariant_repo, source.rstrip() + "\n")
    assert "Box.outer.inner: 5 nested blocks" in out
    assert "Box.outer:" not in out


@pytest.mark.parametrize(
    "source",
    [
        pytest.param("class C:\n    def f(self, a, b, c, d, e, g, h, i):\n        pass\n", id="self"),
        pytest.param("class C:\n    @classmethod\n    def f(cls, a, b, c, d, e, g, h, i):\n        pass\n", id="cls"),
        pytest.param("def f(a, b, c, d, e, g, h, i, *args, **kwargs):\n    pass\n", id="star arguments"),
        pytest.param(ELIF_CHAIN, id="an elif chain is one level"),
    ],
)
def test_what_does_not_count(invariant_repo: InvariantRepo, source: str) -> None:
    assert warnings_after(invariant_repo, source) == ""


def test_positional_only_and_keyword_only_parameters_count(invariant_repo: InvariantRepo) -> None:
    source = "def f(a, b, /, c, *, d, e, g, h, i, j):\n    pass\n"
    assert "f: 9 parameters (new)" in warnings_after(invariant_repo, source)


@pytest.mark.parametrize(
    "source",
    [
        pytest.param(five_deep("for x in y:"), id="for"),
        pytest.param(five_deep("while x:"), id="while"),
        pytest.param(five_deep("with x:"), id="with"),
        pytest.param(five_deep("try:", closer="except OSError:\n    pass\n"), id="try"),
        pytest.param(five_deep("try:", closer="except* OSError:\n    pass\n"), id="try star"),
        pytest.param(five_deep("match x:", "case 1:"), id="match"),
        pytest.param(five_deep("async for x in y:", define="async def"), id="async for"),
        pytest.param(five_deep("async with x:", define="async def"), id="async with"),
    ],
)
def test_every_kind_of_block_counts(invariant_repo: InvariantRepo, source: str) -> None:
    assert "f: 5 nested blocks (new)" in warnings_after(invariant_repo, source)


def test_functions_sharing_a_name_are_compared_with_the_largest(invariant_repo: InvariantRepo) -> None:
    before = function("size", lines=140) + function("size", lines=130)
    assert warnings_after(invariant_repo, before + function("other"), before=before) == ""


def test_an_if_inside_an_else_is_one_level_deeper(invariant_repo: InvariantRepo) -> None:
    lines = ["def f(x):"]
    for level in range(5):
        pad = "    " * (level + 1)
        lines += [f"{pad}if x:", f"{pad}    pass", f"{pad}else:"]
    source = "\n".join([*lines, "    " * 6 + "pass"]) + "\n"
    assert "f: 5 nested blocks (new)" in warnings_after(invariant_repo, source)


def test_a_file_outside_sova_is_not_checked(invariant_repo: InvariantRepo) -> None:
    invariant_repo.start_branch()
    invariant_repo.write("tests/test_example.py", function("f", lines=200))
    invariant_repo.commit("test(core): long")
    result = run(invariant_repo, str(invariant_repo.dir), "main")
    assert (result.returncode, result.stdout) == (0, "")


def test_what_main_gained_since_the_fork_is_not_blamed_on_the_branch(invariant_repo: InvariantRepo) -> None:
    invariant_repo.write(MODULE, function("f", lines=130))
    invariant_repo.land_on_main("feat(core): before")
    invariant_repo.start_branch()
    invariant_repo.write("sova/core/other.py", function("g"))
    invariant_repo.commit("feat(core): other")
    invariant_repo.git("checkout", "-q", "main")
    invariant_repo.write(MODULE, function("f", lines=125))
    invariant_repo.land_on_main("refactor(core): shrink f")
    invariant_repo.git("checkout", "-q", "-")
    result = run(invariant_repo, str(invariant_repo.dir), "main")
    assert (result.returncode, result.stdout) == (0, "")


def test_github_actions_gets_an_annotation_on_the_line(invariant_repo: InvariantRepo) -> None:
    out = warnings_after(invariant_repo, "\n\n" + function("f", params=9), github=True)
    assert f"::warning file={MODULE},line=3::f: 9 parameters (new)" in out


def test_all_compares_the_counts_with_the_baseline(invariant_repo: InvariantRepo) -> None:
    invariant_repo.write(MODULE, function("f", params=9))
    invariant_repo.land_on_main("feat(core): one")
    result = run(invariant_repo, "--all", str(invariant_repo.dir))
    assert result.returncode == 0, result.stdout + result.stderr
    counted = re.search(r"1 over 8 parameters \(baseline (\d+)\)", result.stdout)
    assert counted is not None, result.stdout
    assert "0 over 120 lines" in result.stdout
    assert "WARN" not in result.stdout
    baseline = int(counted.group(1))
    assert f"NOTE: 1 functions over 8 parameters: lower the baseline from {baseline}" in result.stdout

    invariant_repo.write(MODULE, "".join(function(f"f{i}", params=9) for i in range(baseline)))
    at_baseline = run(invariant_repo, "--all", str(invariant_repo.dir)).stdout
    assert "WARN" not in at_baseline
    assert "functions over 8 parameters" not in at_baseline
    invariant_repo.write(MODULE, "".join(function(f"f{i}", params=9) for i in range(baseline + 1)))
    result = run(invariant_repo, "--all", str(invariant_repo.dir))
    assert result.returncode == 0
    assert f"WARN: {baseline + 1} functions over 8 parameters, baseline {baseline}" in result.stdout


def test_list_names_every_function_over_a_limit_largest_first(invariant_repo: InvariantRepo) -> None:
    invariant_repo.write(MODULE, function("long", lines=130) + function("longer", lines=131) + function("short"))
    invariant_repo.land_on_main("feat(core): three")
    result = run(invariant_repo, "--list", str(invariant_repo.dir))
    assert result.returncode == 0
    assert result.stdout.splitlines() == [f"{MODULE}:131: longer: 131 lines", f"{MODULE}:1: long: 130 lines"]


@pytest.mark.parametrize("mode", ["branch", "--all"])
def test_a_file_that_cannot_be_parsed_fails(invariant_repo: InvariantRepo, mode: str) -> None:
    invariant_repo.start_branch()
    invariant_repo.write(MODULE, "def f(:\n")
    invariant_repo.commit("feat(core): broken")
    args = [str(invariant_repo.dir), "main"] if mode == "branch" else [mode, str(invariant_repo.dir)]
    result = run(invariant_repo, *args)
    assert result.returncode == 1
    assert f"{MODULE} cannot be measured" in result.stderr


def test_an_interpreter_that_is_too_old_is_named(invariant_repo: InvariantRepo, tmp_path: Path) -> None:
    old = "import ast, sys; del ast.TryStar; sys.version_info = (3, 9, 6); sys.version = '3.9.6 (old)'"
    shim = tmp_path / "bin" / "python3"
    shim.parent.mkdir()
    shim.write_text(
        f"#!/bin/sh\nshift 2\nexec {shlex.quote(sys.executable)} -I -c "
        f'{shlex.quote(old + "; exec(sys.stdin.read())")} "$@"\n',
        encoding="utf-8",
    )
    shim.chmod(0o755)
    invariant_repo.env["PATH"] = f"{shim.parent}{os.pathsep}{invariant_repo.env['PATH']}"
    result = run(invariant_repo, str(invariant_repo.dir), "main")
    assert result.returncode == 1
    assert result.stderr == "function-complexity: needs python3 3.11 or later on PATH, found 3.9.6\n"


def test_a_failed_git_call_fails(invariant_repo: InvariantRepo) -> None:
    result = run(invariant_repo, "--all", str(invariant_repo.dir / "missing"))
    assert result.returncode == 1
    assert "git ls-files failed" in result.stderr
