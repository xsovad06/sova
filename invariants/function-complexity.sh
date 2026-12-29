#!/usr/bin/env bash
# Invariant (warning only): functions under sova/ stay small enough to review.
#
# Reports functions over 120 lines, over 8 parameters or nested over 4 blocks deep (#1386). A finding never
# fails the check; a base ref, a file or a git call that cannot be read does, since "could not measure" may not
# read as "nothing to report". The default mode (pre-push, CI) names each function a branch adds over a limit or
# grows further past one. `--all` (`make lint-tree`) compares the whole tree's counts with the baseline below,
# and `--list` names every function over a limit, largest first within each.
#
# What is counted: the lines from `def` to the end of the body, docstring included; the parameters a caller can
# pass, so not self, cls, *args or **kwargs; and if, for, while, with, try and match blocks, where an elif stays
# at the level of its if. A nested function or a method is measured on its own.
set -euo pipefail

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  echo "Usage: $0 <worktree-dir> [base-branch]"
  echo "       $0 --all <worktree-dir>"
  echo "       $0 --list <worktree-dir>"
  echo "Warns about functions under sova/*.py over 120 lines, over 8 parameters or nested over 4 blocks deep."
  echo "Default mode names those added or grown since the branch forked from origin/<base-branch>;"
  echo "--all compares the tree's counts with the baseline; --list names every one."
  exit 0
fi

MODE=branch
if [[ "${1:-}" == "--all" || "${1:-}" == "--list" ]]; then
  MODE="${1#--}"
  shift
fi

exec python3 -I - "$MODE" "${1:-.}" "origin/${2:-main}" << 'PY'
import ast
import os
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple, NoReturn

# ast.TryStar is 3.11+, and the python3 first on a git hook's PATH may be the system's older one.
if sys.version_info < (3, 11):
    sys.exit(f"function-complexity: needs python3 3.11 or later on PATH, found {sys.version.split()[0]}")

mode, worktree, base = sys.argv[1:]


class Limit(NamedTuple):
    highest: int
    # Functions over the limit in the whole tree. Lower it in the change that splits one.
    baseline: int
    summary: str


LIMITS = {
    "lines": Limit(120, 35, "over 120 lines"),
    "parameters": Limit(8, 70, "over 8 parameters"),
    "nested blocks": Limit(4, 27, "nested over 4 blocks deep"),
}
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
SCOPES = (*FUNCTIONS, ast.ClassDef)
BLOCKS = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith, ast.Try, ast.TryStar, ast.Match)


class Finding(NamedTuple):
    path: str
    line: int
    name: str
    measure: str
    size: int


def fail(reason: str) -> NoReturn:
    print(f"function-complexity: {reason}: failing rather than passing unchecked", file=sys.stderr)
    sys.exit(1)


def git(*args: str) -> str:
    result = subprocess.run(["git", "-C", worktree, *args], capture_output=True, encoding="utf-8")
    if result.returncode != 0:
        fail(f"git {args[0]} failed in {worktree} ({result.stderr.strip()})")
    return result.stdout


def nesting(node: ast.AST, depth: int = 0) -> int:
    deepest = depth
    for child in ast.iter_child_nodes(node):
        if isinstance(child, SCOPES):
            continue
        # An elif is an If in its parent's orelse at the parent's own indentation; a nested if is indented deeper.
        is_elif = isinstance(node, ast.If) and isinstance(child, ast.If) and child.col_offset == node.col_offset
        deepest = max(deepest, nesting(child, depth + (isinstance(child, BLOCKS) and not is_elif)))
    return deepest


def parameters(function: ast.FunctionDef | ast.AsyncFunctionDef) -> int:
    positional = [arg.arg for arg in (*function.args.posonlyargs, *function.args.args)]
    return len(positional) + len(function.args.kwonlyargs) - (positional[:1] in (["self"], ["cls"]))


def measure(path: str, source: str) -> list[Finding]:
    """Every function's three sizes, whatever the limits say."""
    found: list[Finding] = []

    def visit(node: ast.AST, scope: str) -> None:
        for child in ast.iter_child_nodes(node):
            if not isinstance(child, SCOPES):
                visit(child, scope)
                continue
            name = f"{scope}{child.name}"
            if isinstance(child, FUNCTIONS):
                sizes = {
                    "lines": (child.end_lineno or child.lineno) - child.lineno + 1,
                    "parameters": parameters(child),
                    "nested blocks": nesting(child),
                }
                found.extend(Finding(path, child.lineno, name, *size) for size in sizes.items())
            visit(child, f"{name}.")

    try:
        visit(ast.parse(source), "")
    except SyntaxError as exc:
        fail(f"{path} cannot be measured ({exc})")
    return found


def measure_file(path: str) -> list[Finding]:
    try:
        source = Path(worktree, path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        fail(f"{path} cannot be measured ({exc})")
    return measure(path, source)


def over_limit(findings: list[Finding]) -> list[Finding]:
    return [finding for finding in findings if finding.size > LIMITS[finding.measure].highest]


def check_branch() -> None:
    resolve = ["git", "-C", worktree, "rev-parse", "--verify", "--quiet", f"{base}^{{commit}}"]
    if subprocess.run(resolve, stdout=subprocess.DEVNULL).returncode != 0:
        fail(f"{base} cannot be resolved in {worktree} (fetch it first)")
    fork = git("merge-base", base, "HEAD").strip()
    annotate = bool(os.environ.get("GITHUB_ACTIONS"))
    grown: list[str] = []
    for row in git("diff", "--name-status", "-M", "--diff-filter=d", fork, "--", "sova/*.py").splitlines():
        status, *paths = row.split("\t")
        before: dict[tuple[str, str], int] = {}
        if status != "A":
            for old in measure(paths[0], git("show", f"{fork}:{paths[0]}")):
                # Overloads and property accessors share a name: the largest of them speaks for it.
                before[old.name, old.measure] = max(old.size, before.get((old.name, old.measure), 0))
        for path, line, name, unit, size in over_limit(measure_file(paths[-1])):
            was = before.get((name, unit))
            if was is None or size > was:
                where = f"::warning file={path},line={line}::" if annotate else f"  {path}:{line}: "
                grown.append(f"{where}{name}: {size} {unit} ({'new' if was is None else f'was {was}'})")
    if grown:
        print("WARN: functions this branch adds or grows past a size limit (a warning, not a failure):")
        print("\n".join(grown))


def check_tree() -> None:
    tracked = git("ls-files", "--", "sova/*.py").splitlines()
    over = over_limit([finding for path in tracked if Path(worktree, path).is_file() for finding in measure_file(path)])
    if mode == "list":
        for path, line, name, unit, size in sorted(over, key=lambda f: (f.measure, -f.size, f.path, f.line)):
            print(f"{path}:{line}: {name}: {size} {unit}")
        return
    counts = {unit: sum(finding.measure == unit for finding in over) for unit in LIMITS}
    parts = [f"{counts[unit]} {limit.summary} (baseline {limit.baseline})" for unit, limit in LIMITS.items()]
    print(f"functions under sova/: {', '.join(parts)}")
    risen = [unit for unit in LIMITS if counts[unit] > LIMITS[unit].baseline]
    for unit in risen:
        print(f"WARN: {counts[unit]} functions {LIMITS[unit].summary}, baseline {LIMITS[unit].baseline}")
    if risen:
        print("  A warning, not a failure: bash invariants/function-complexity.sh . main names what this branch adds.")
    for unit, limit in LIMITS.items():
        if counts[unit] < limit.baseline:
            print(f"NOTE: {counts[unit]} functions {limit.summary}: lower the baseline from {limit.baseline}")


if mode == "branch":
    check_branch()
else:
    check_tree()
PY
