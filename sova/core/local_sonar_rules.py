"""Local checks for the SonarCloud rules behind most of SOVA's new-code findings.

SonarCloud reports on a pull request only after CI passed, so every finding it
raises costs another push and another CI run. The rules here are the ones that
need nothing but the file itself, picked by how many findings they raised on
this repository's pull requests opened 2026-12-01 to 2026-12-11 (318 findings
over 75 pull requests):

- ``python:S3776`` Cognitive Complexity over 15: 90 findings
- ``python:S9073`` composite ``assert a and b``: 55 findings
- ``python:S7632`` malformed suppression comment: 43 findings
- ``python:S9154`` nested ``with`` statements: 29 findings

Together 217 of the 318 (68%). Rules that need SonarCloud's own analysis
(cross-file, taint, duplication) stay with ``address_sonarcloud_findings``.

Each check reports a finding only where SonarCloud would call it new code: on
an added line, or for S3776 on a function that is new or crossed the threshold
in this change. SonarCloud judges test code by its own rule set, so S9073 runs
on test modules only and the other three on code outside the tests. The
Cognitive Complexity count follows SonarSource's published method (structural
increments plus nesting, boolean operator sequences). On main at 2026-12-21
the four checks found every one of SonarCloud's 379 open findings for these
rules, with each S3776 score equal to SonarCloud's; it is still a pre-push
hint, and SonarCloud stays the judge.
"""

from __future__ import annotations

import ast
import io
import re
import tokenize
from dataclasses import dataclass
from pathlib import PurePosixPath

COGNITIVE_COMPLEXITY_LIMIT = 15

RULE_TITLES: dict[str, str] = {
    "python:S3776": "Cognitive Complexity of functions should not be too high",
    "python:S9073": "Composite assertions should be split",
    "python:S7632": "Issue suppression comment should have the correct format",
    "python:S9154": 'Nested "with" statements should be combined',
}

_NOSONAR_VALID_RE = re.compile(r"\s*NOSONAR(\([^)]*\))?(\s|$)")
_RULE_CODE_RE = re.compile(r"[A-Z]+\d+")
_NOQA_RE = re.compile(r"\s*noqa:(.*)")


@dataclass(frozen=True)
class RuleFinding:
    """One local finding: the SonarCloud rule key, the repo-relative path, the line and the message."""

    rule: str
    path: str
    line: int
    message: str


def check_file(path: str, text: str, added: set[int], base_text: str | None = None) -> list[RuleFinding]:
    """Run every local rule on *text*, keeping the findings that are new code.

    *added* holds the line numbers this change added. *base_text* is the file
    at the merge base (``None`` for a new file), used to tell a function that
    crossed the complexity threshold from one that was already over it. A file
    that does not parse is skipped: the linter reports a syntax error better.
    """
    if not added:
        return []
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return []
    if is_test_code(path):
        findings = _composite_assert_findings(path, tree, added) if is_test_module(path) else []
    else:
        findings = [
            *_complexity_findings(path, tree, text.splitlines(), added, base_text),
            *_nested_with_findings(path, tree, added),
            *_suppression_comment_findings(path, text, added),
        ]
    return sorted(findings, key=lambda f: (f.line, f.rule))


def is_test_module(path: str) -> bool:
    """Whether *path* is a pytest test module (``test_*.py`` or ``*_test.py``), where SonarCloud applies S9073."""
    name = PurePosixPath(path).name
    return name.startswith("test_") or name.endswith("_test.py")


def is_test_code(path: str) -> bool:
    """Whether *path* is test code: a test module, a ``conftest.py``, or a file under a ``tests``/``test`` directory.

    SonarCloud applies its main-code rules (S3776, S7632, S9154) only outside
    test code: on SOVA's main, none of their open findings is under ``tests/``.
    """
    parts = PurePosixPath(path).parts
    return is_test_module(path) or parts[-1:] == ("conftest.py",) or bool({"tests", "test"} & set(parts[:-1]))


def cognitive_complexity(func: ast.FunctionDef | ast.AsyncFunctionDef, lines: list[str]) -> int:
    """Return *func*'s Cognitive Complexity, nested functions and lambdas included."""
    counter = _ComplexityCounter(lines)
    for stmt in func.body:
        counter.visit(stmt)
    return counter.score


class _ComplexityCounter(ast.NodeVisitor):
    """Count structural increments (plus nesting), hybrid ones (elif, else) and boolean operator sequences."""

    def __init__(self, lines: list[str]) -> None:
        self.lines = lines
        self.score = 0
        self.nesting = 0

    def _nested(self, nodes: list[ast.AST] | list[ast.stmt]) -> None:
        self.nesting += 1
        for node in nodes:
            self.visit(node)
        self.nesting -= 1

    def _is_elif(self, node: ast.If) -> bool:
        line = self.lines[node.lineno - 1] if 0 < node.lineno <= len(self.lines) else ""
        return line.lstrip().startswith("elif")

    def visit_If(self, node: ast.If, *, is_elif: bool = False) -> None:  # noqa: N802 (ast.NodeVisitor naming)
        self.score += 1 if is_elif else 1 + self.nesting
        self.visit(node.test)
        self._nested(node.body)
        if len(node.orelse) == 1 and isinstance(node.orelse[0], ast.If) and self._is_elif(node.orelse[0]):
            self.visit_If(node.orelse[0], is_elif=True)
        elif node.orelse:
            self.score += 1
            self._nested(node.orelse)

    def _loop(self, node: ast.For | ast.AsyncFor | ast.While, header: list[ast.expr]) -> None:
        self.score += 1 + self.nesting
        for expr in header:
            self.visit(expr)
        self._nested(node.body)
        if node.orelse:
            self.score += 1
            self._nested(node.orelse)

    def visit_For(self, node: ast.For) -> None:  # noqa: N802 (ast.NodeVisitor naming)
        self._loop(node, [node.iter])

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:  # noqa: N802 (ast.NodeVisitor naming)
        self._loop(node, [node.iter])

    def visit_While(self, node: ast.While) -> None:  # noqa: N802 (ast.NodeVisitor naming)
        self._loop(node, [node.test])

    def _try(self, node: ast.Try | ast.TryStar) -> None:
        for stmt in node.body:
            self.visit(stmt)
        for handler in node.handlers:
            self.score += 1 + self.nesting
            self._nested(handler.body)
        if node.orelse:
            # SonarCloud counts a try's ``else`` like an if's: one increment, and its body one level deeper.
            self.score += 1
            self._nested(node.orelse)
        for stmt in node.finalbody:
            self.visit(stmt)

    def visit_Try(self, node: ast.Try) -> None:  # noqa: N802 (ast.NodeVisitor naming)
        self._try(node)

    def visit_TryStar(self, node: ast.TryStar) -> None:  # noqa: N802 (ast.NodeVisitor naming)
        self._try(node)

    def visit_Match(self, node: ast.Match) -> None:  # noqa: N802 (ast.NodeVisitor naming)
        self.score += 1 + self.nesting
        self.visit(node.subject)
        self.nesting += 1
        for case in node.cases:
            for stmt in case.body:
                self.visit(stmt)
        self.nesting -= 1

    def visit_IfExp(self, node: ast.IfExp) -> None:  # noqa: N802 (ast.NodeVisitor naming)
        self.score += 1 + self.nesting
        self._nested([node.test, node.body, node.orelse])

    def visit_BoolOp(self, node: ast.BoolOp, *, continues: bool = False) -> None:  # noqa: N802 (ast.NodeVisitor naming)
        if not continues:
            self.score += 1
        for value in node.values:
            if isinstance(value, ast.BoolOp) and type(value.op) is type(node.op):
                self.visit_BoolOp(value, continues=True)
            else:
                self.visit(value)

    def _function(self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda) -> None:
        body = node.body if isinstance(node.body, list) else [node.body]
        self._nested(body)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:  # noqa: N802 (ast.NodeVisitor naming)
        self._function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:  # noqa: N802 (ast.NodeVisitor naming)
        self._function(node)

    def visit_Lambda(self, node: ast.Lambda) -> None:  # noqa: N802 (ast.NodeVisitor naming)
        self._function(node)


_FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef


def _outer_functions(tree: ast.AST) -> list[tuple[str, _FunctionNode]]:
    """Module-level functions and methods by qualified name, in source order; a nested function counts toward its own.

    A list, not a mapping: a property's getter and setter, or ``@overload``
    variants, share a name and are each a function of their own. Functions
    under a module- or class-level ``if``, ``try`` or ``with`` (a
    ``TYPE_CHECKING`` block, an import fallback) are walked too.
    """
    found: list[tuple[str, _FunctionNode]] = []

    def walk(nodes: list[ast.stmt], prefix: str) -> None:
        for node in nodes:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                found.append((f"{prefix}{node.name}", node))
            elif isinstance(node, ast.ClassDef):
                walk(node.body, f"{prefix}{node.name}.")
            else:
                for block in _statement_blocks(node):
                    walk(block, prefix)

    walk(getattr(tree, "body", []), "")
    return found


def _statement_blocks(node: ast.stmt) -> list[list[ast.stmt]]:
    """The statement bodies of a compound ``if``, ``try`` or ``with`` statement, else none."""
    if isinstance(node, ast.If):
        return [node.body, node.orelse]
    if isinstance(node, (ast.Try, ast.TryStar)):
        return [node.body, *(h.body for h in node.handlers), node.orelse, node.finalbody]
    if isinstance(node, (ast.With, ast.AsyncWith)):
        return [node.body]
    return []


def _base_complexities(base_text: str | None) -> dict[str, list[int]]:
    """Each base function's complexity by qualified name, one entry per definition in source order."""
    if base_text is None:
        return {}
    try:
        base_tree = ast.parse(base_text)
    except (SyntaxError, ValueError):
        return {}
    base_lines = base_text.splitlines()
    scores: dict[str, list[int]] = {}
    for name, func in _outer_functions(base_tree):
        scores.setdefault(name, []).append(cognitive_complexity(func, base_lines))
    return scores


def _complexity_findings(
    path: str, tree: ast.AST, lines: list[str], added: set[int], base_text: str | None
) -> list[RuleFinding]:
    base = _base_complexities(base_text)
    seen: dict[str, int] = {}
    findings: list[RuleFinding] = []
    for name, func in _outer_functions(tree):
        # The n-th definition of a name is compared with the base's n-th: a getter with the getter.
        occurrence = seen.get(name, 0)
        seen[name] = occurrence + 1
        end = func.end_lineno or func.lineno
        if not any(func.lineno <= line <= end for line in added):
            continue
        score = cognitive_complexity(func, lines)
        if score <= COGNITIVE_COMPLEXITY_LIMIT:
            continue
        base_scores = base.get(name, [])
        if occurrence < len(base_scores) and base_scores[occurrence] > COGNITIVE_COMPLEXITY_LIMIT:
            continue  # already over the limit before this change: an existing finding, not a new one
        findings.append(
            RuleFinding(
                "python:S3776",
                path,
                func.lineno,
                f"Refactor `{name}` to reduce its Cognitive Complexity from {score} to the "
                f"{COGNITIVE_COMPLEXITY_LIMIT} allowed.",
            )
        )
    return findings


def _composite_assert_findings(path: str, tree: ast.AST, added: set[int]) -> list[RuleFinding]:
    return [
        RuleFinding("python:S9073", path, node.lineno, "Split this composite assertion into separate assertions.")
        for node in ast.walk(tree)
        if isinstance(node, ast.Assert)
        and isinstance(node.test, ast.BoolOp)
        and isinstance(node.test.op, ast.And)
        and node.lineno in added
    ]


def _nested_with_findings(path: str, tree: ast.AST, added: set[int]) -> list[RuleFinding]:
    findings: list[RuleFinding] = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.With, ast.AsyncWith)) or len(node.body) != 1:
            continue
        inner = node.body[0]
        if type(inner) is not type(node) or not ({node.lineno, inner.lineno} & added):
            continue
        findings.append(
            RuleFinding(
                "python:S9154",
                path,
                node.lineno,
                'Combine these nested "with" statements into a single "with" with multiple contexts.',
            )
        )
    return findings


def _suppression_comment_findings(path: str, text: str, added: set[int]) -> list[RuleFinding]:
    findings: list[RuleFinding] = []
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(text).readline))
    except (tokenize.TokenError, SyntaxError):
        return []
    for token in tokens:
        if token.type != tokenize.COMMENT or token.start[0] not in added:
            continue
        reason = _malformed_suppression(token.string)
        if reason:
            findings.append(RuleFinding("python:S7632", path, token.start[0], reason))
    return findings


def _malformed_suppression(comment: str) -> str:
    """Why SonarCloud rejects *comment* as a suppression, or ``""`` when it accepts it (or it is none).

    One comment token can hold several directives (``# noqa: RUF029  # NOSONAR(S7503)``),
    and SonarCloud reads each ``#`` segment on its own. It reads ``noqa:`` as a
    comma-separated list of rule codes, so a comma in the reason
    (``# noqa: BLE001 (a, b)``) breaks the list: 97 of the 100 open S7632
    findings on main had one. ``NOSONAR`` must open its segment and be followed
    by nothing, whitespace or a parenthesised rule list.
    """
    for segment in comment.split("#")[1:]:
        if "NOSONAR" in segment and not _NOSONAR_VALID_RE.match(segment):
            return "Fix the syntax of this NOSONAR comment: use a bare `# NOSONAR` or `# NOSONAR(<rule>)`."
        match = _NOQA_RE.match(segment)
        if match:
            parts = [part.strip() for part in match.group(1).split(",")]
            if len(parts) > 1 and not all(_RULE_CODE_RE.fullmatch(part) for part in parts):
                return "Fix the syntax of this noqa comment: SonarCloud reads a comma after `noqa:` as a rule list."
    return ""


def format_findings(findings: list[RuleFinding], limit: int = 40) -> str:
    """Render findings one per line for the fix prompt, capped at *limit* lines."""
    shown = [f"- {f.path}:{f.line} [{f.rule}] {f.message}" for f in findings[:limit]]
    if len(findings) > limit:
        shown.append(f"- ... and {len(findings) - limit} more")
    return "\n".join(shown)
