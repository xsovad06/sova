"""Local checks that keep added comments and function docstrings short, on Python files only.

Two rules, both on new code only: a comment block (consecutive comment-only
lines) over ``validation.max_comment_block_lines`` that this change added a line
to, and a function docstring over ``validation.max_docstring_lines`` that is
also longer than the function's body and was added or lengthened. Directive
comments (``noqa``, ``NOSONAR``, ``type: ignore``, ``pragma``, ``fmt:``) are
never counted, and ``# prose-budget: <reason>`` exempts the block or docstring
it sits on. The check needs no LLM and backs ``check_new_code``,
``check_new_code_rules``, ``sova checks prose`` and ``invariants/prose-budget.sh``.
"""

from __future__ import annotations

import ast
import io
import re
import tokenize
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from sova.core.local_sonar_rules import RuleFinding
from sova.core.new_code_coverage import added_lines, changed_python_files
from sova.utils.logging import get_logger

if TYPE_CHECKING:
    from sova.config.models import ValidateConfig

log = get_logger(component="core.local_prose_rules")

_Function = ast.FunctionDef | ast.AsyncFunctionDef
_Keys = tuple[str, str, str, str]

COMMENT_BLOCK_RULE = "prose-comment-block"
DOCSTRING_RULE = "prose-docstring-length"

# Anchored to a `#`: a sentence that only mentions noqa is prose, and must not split its block.
_DIRECTIVE_RE = re.compile(
    r"#\s*(?:(?:(?:ruff|flake8):\s*)?noqa\b|NOSONAR\b|pragma\b|type:\s*ignore|fmt:)", re.IGNORECASE
)
_MARKER_RE = re.compile(r"#\s*prose-budget:\s*\S")
_BARE_MARKER_RE = re.compile(r"#\s*prose-budget:\s*$")
_BARE_MARKER_NOTE = " A `# prose-budget:` marker with no reason was ignored."
_HEADER_RE = re.compile(r"#!|#.*coding[:=]")


@dataclass(frozen=True)
class ProseLimits:
    comment_block: int = 6
    docstring: int = 8

    @classmethod
    def from_config(cls, validation: ValidateConfig) -> ProseLimits:
        return cls(validation.max_comment_block_lines, validation.max_docstring_lines)


def is_prose_rule(rule: str) -> bool:
    return rule in (COMMENT_BLOCK_RULE, DOCSTRING_RULE)


def check_file(path: str, text: str, added: set[int], base_text: str | None, limits: ProseLimits) -> list[RuleFinding]:
    """The prose findings on *text*'s added lines; none for a file that does not parse or tokenize."""
    if not added or not path.endswith(".py"):
        return []
    parsed = _parse(text)
    if parsed is None:
        log.debug("core.local_prose_rules.unparsed", path=path)
        return []
    tree, comments, own_line = parsed
    markers = {line for line, comment in comments.items() if _MARKER_RE.search(comment)}
    bare = {line for line, comment in comments.items() if _BARE_MARKER_RE.search(comment)}
    functions = _functions(tree)
    base_lengths = _base_docstring_lengths(functions, text, base_text, added)
    findings = [
        *_comment_block_findings(path, {n: comments[n] for n in own_line}, markers, bare, added, limits.comment_block),
        *_docstring_findings(path, functions, markers, bare, own_line, added, base_lengths, limits.docstring),
    ]
    return sorted(findings, key=lambda f: (f.line, f.rule))


async def prose_findings(cwd: Path, base_sha: str, limits: ProseLimits) -> list[RuleFinding] | None:
    """Prose findings on the change since *base_sha*, or ``None`` when git cannot list the added lines."""
    added = await added_lines(cwd, base_sha)
    if added is None:
        return None
    findings: list[RuleFinding] = []
    async for path, lines, text, base in changed_python_files(cwd, base_sha, added):
        findings.extend(check_file(path, text, lines, base, limits))
    return findings


def _parse(text: str) -> tuple[ast.Module, dict[int, str], dict[int, int]] | None:
    """The AST, comments by line and comment-only lines' columns, or ``None`` when parsing or tokenizing fails."""
    try:
        tree = ast.parse(text)
        tokens = list(tokenize.generate_tokens(io.StringIO(text).readline))
    # MemoryError and RecursionError: CPython's parser raises them on source too deeply nested to parse.
    except (SyntaxError, ValueError, tokenize.TokenError, MemoryError, RecursionError):
        return None
    comment_tokens = [token for token in tokens if token.type == tokenize.COMMENT]
    comments = {token.start[0]: token.string for token in comment_tokens}
    own_line = {t.start[0]: t.start[1] for t in comment_tokens if not t.line[: t.start[1]].strip()}
    return tree, comments, own_line


def _comment_block_findings(
    path: str, comments: dict[int, str], markers: set[int], bare: set[int], added: set[int], limit: int
) -> list[RuleFinding]:
    blocks: list[list[int]] = []
    for line in sorted(comments):
        comment = comments[line]
        if _DIRECTIVE_RE.search(comment) or (line <= 2 and _HEADER_RE.match(comment)):
            continue
        if blocks and blocks[-1][-1] == line - 1:
            blocks[-1].append(line)
        else:
            blocks.append([line])
    return [
        RuleFinding(
            COMMENT_BLOCK_RULE,
            path,
            block[0],
            f"Shorten this {len(block)}-line comment block to at most {limit} lines: "
            "say what the code cannot, not what it does." + (_BARE_MARKER_NOTE if bare & set(block) else ""),
        )
        for block in blocks
        if len(block) > limit and added & set(block) and not markers & set(block)
    ]


def _functions(tree: ast.AST) -> list[tuple[str, _Function]]:
    """Every function and method in *tree*, nested ones included, in source order with its qualified name.

    Only statements are walked, on an explicit stack: a long ``elif`` chain nests past the recursion limit.
    """
    found: list[tuple[str, _Function]] = []
    stack: list[tuple[ast.AST, str]] = [(tree, "")]
    while stack:
        node, prefix = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            name = f"{prefix}{node.name}"
            if not isinstance(node, ast.ClassDef):
                found.append((name, node))
            prefix = f"{name}."
        children = [
            child
            for child in ast.iter_child_nodes(node)
            if isinstance(child, (ast.stmt, ast.ExceptHandler, ast.match_case))
        ]
        stack.extend((child, prefix) for child in reversed(children))
    return found


def _docstring_span(func: _Function) -> tuple[int, int] | None:
    first = func.body[0]
    if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
        return first.lineno, first.end_lineno or first.lineno
    return None


def _first_line(node: ast.stmt) -> int:
    """Where *node* starts, its decorators included: ``lineno`` of a definition is its ``def`` or ``class`` line."""
    return min([node.lineno, *(decorator.lineno for decorator in getattr(node, "decorator_list", []))])


def _docstring_length(func: _Function) -> int:
    span = _docstring_span(func)
    return span[1] - span[0] + 1 if span else 0


def _match_keys(func: _Function, lines: list[str]) -> _Keys:
    """What tells *func* from other definitions of its name, strongest first; the last key matches any of them."""
    start = _first_line(func)
    header_end = max(func.lineno, func.body[0].lineno - 1)
    header, decorators = (
        "\n".join(line.strip() for line in lines[start - 1 : stop]) for stop in (header_end, func.lineno - 1)
    )
    return ast.get_docstring(func) or "", header, decorators, ""


def _base_docstring_lengths(
    functions: list[tuple[str, _Function]], text: str, base_text: str | None, added: set[int]
) -> list[int]:
    """The docstring length each of *functions* had at the base: 0 for a new one, or one that had no docstring.

    Definitions sharing a name (overloads) pair on the strongest key left, last one first: an overload goes before
    its implementation. Unchanged ``def`` lines pair first, so an added twin cannot take their exemption.
    A definition left over, one moved to another scope, follows an identical docstring under its own name.
    """
    lengths = [0] * len(functions)
    if base_text is None or (base := _parse(base_text)) is None:
        return lengths
    base_functions = _functions(base[0])
    lines, base_lines = text.split("\n"), base_text.split("\n")
    left = {i: (_identity(name, func), _match_keys(func, base_lines)) for i, (name, func) in enumerate(base_functions)}
    paired: set[int] = set()
    for def_added in (False, True):
        heads = [
            (i, _identity(name, func), _match_keys(func, lines))
            for i, (name, func) in reversed(list(enumerate(functions)))
            if (func.lineno in added) is def_added
        ]
        for i, match in _pair(heads, left).items():
            lengths[i] = _docstring_length(base_functions[match][1])
            paired.add(i)
    moved: dict[tuple[str, str], list[int]] = {}
    for i, (name, keys) in left.items():
        if keys[0]:
            moved.setdefault((name.rsplit(".", 1)[-1], keys[0]), []).append(i)
    for i, (name, func) in enumerate(functions):
        same = moved.get((_identity(name, func).rsplit(".", 1)[-1], ast.get_docstring(func) or ""))
        if i not in paired and same:
            lengths[i] = _docstring_length(base_functions[same.pop()][1])
    return lengths


def _identity(name: str, func: _Function) -> str:
    """*name*, told apart for a property's setter and deleter so neither pairs with the getter."""
    for decorator in func.decorator_list:
        if isinstance(decorator, ast.Attribute) and decorator.attr in ("setter", "deleter"):
            return f"{name}:{decorator.attr}"
    return name


def _pair(heads: list[tuple[int, str, _Keys]], base: dict[int, tuple[str, _Keys]]) -> dict[int, int]:
    """Head index to base index, on the strongest key left; every paired entry leaves *base*."""
    pairs: dict[int, int] = {}
    for level in range(4):
        candidates: dict[tuple[str, str], list[int]] = {}
        for i, (name, keys) in base.items():
            candidates.setdefault((name, keys[level]), []).append(i)
        for i, name, keys in heads:
            same = candidates.get((name, keys[level]))
            if i not in pairs and same:
                pairs[i] = same.pop()
                del base[pairs[i]]
    return pairs


def _docstring_findings(
    path: str,
    functions: list[tuple[str, _Function]],
    markers: set[int],
    bare: set[int],
    own_line: dict[int, int],
    added: set[int],
    base_lengths: list[int],
    limit: int,
) -> list[RuleFinding]:
    findings: list[RuleFinding] = []
    for (name, func), base_length in zip(functions, base_lengths, strict=True):
        span = _docstring_span(func)
        if span is None:
            continue
        start, end = span
        length = end - start + 1
        # After the docstring, only a comment line indented into this function: not the next definition's marker.
        last = end + 1 if own_line.get(end + 1, 0) > func.col_offset else end
        body = func.body[1:]
        body_length = (func.end_lineno or end) - _first_line(body[0]) + 1 if body else 0
        marked = range(func.lineno, last + 1)
        if (
            length <= limit
            or length <= body_length
            or length <= base_length
            or added.isdisjoint(range(start, end + 1))
            or not markers.isdisjoint(marked)
        ):
            continue
        findings.append(
            RuleFinding(
                DOCSTRING_RULE,
                path,
                start,
                f"Shorten the docstring of `{name}` ({length} lines, body {body_length}) to at most {limit} "
                "lines: one line unless the contract needs more."
                + ("" if bare.isdisjoint(marked) else _BARE_MARKER_NOTE),
            )
        )
    return findings
