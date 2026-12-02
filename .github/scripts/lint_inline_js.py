#!/usr/bin/env python3
"""Syntax-check the inline <script> blocks of the dashboard's Jinja templates with node.

Each Jinja expression is replaced with a JavaScript identifier stand-in and each statement or
comment tag with whitespace, keeping the newlines a tag spans, so the block still parses and node's
error line is the template's own line. The branches of an `if`/`elif`/`else` or `for`/`else` chain
are alternatives, so a block is checked once per rendering, and the renderings between them choose
every branch of every chain, nested chains included; an `if` or `for` without `else` counts an empty
branch. The body of a block that renders nothing where it stands (`macro`, `call`, and the block form
of `set`) is reduced to its newlines; a `filter` block's body renders in place, so it is checked as
written. A multi-line Jinja construct is first put on one line, its newlines moved past it, so a stand-in
inside a quoted string stays inside it. Scripts inside an HTML or Jinja comment are not checked. A chain
must open and close inside the script block: an `else` or `endif` whose `if` sits outside the block is
blanked like any other tag, so its branches are checked as one rendering (and a valid template that does
this fails the gate; wrap the whole script in the chain, or move the condition inside it).
Blocks with a `src=` attribute or a non-JavaScript `type` (`application/json`, `text/template`) are
skipped; classic blocks are parsed as browser scripts (`vm.Script`), `type="module"` blocks as modules.

An interim gate: once #1278 moves the inline scripts into static/js/pages/, the static/js pass of
`make lint-js` covers that code and this check can go. Standard library only, since CI runs it with
the runner's own python3. Exit codes: 0 clean, 1 syntax error or missing node, 2 usage error.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DEFAULT_TEMPLATE_DIR = Path("sova/dashboard/templates")
NODE_TIMEOUT_SECONDS = 30
MAX_PARALLEL_CHECKS = 8

# The attribute list skips over quoted values, so a `>` inside one does not end the opening tag.
_SCRIPT_BLOCK = re.compile(
    r"""<script\b(?P<attrs>(?:[^>"']|"[^"]*"|'[^']*')*)>(?P<body>.*?)</script\s*>""", re.DOTALL | re.IGNORECASE
)
# One attribute per match, its value consumed whole, so `type=` or `src=` text inside a quoted
# value (or a `data-type` name) is never read as the real attribute.
_ATTRIBUTE = re.compile(r"""(?P<name>[^\s"'>/=]+)(?:\s*=\s*(?:"(?P<dq>[^"]*)"|'(?P<sq>[^']*)'|(?P<uq>[^\s"'>]+)))?""")
_JINJA_EXPRESSION = re.compile(r"\{\{.*?\}\}", re.DOTALL)
_JINJA_TAG = re.compile(r"\{%-?\s*(?P<keyword>\w*).*?%\}|\{#.*?#\}", re.DOTALL)
_JINJA_ANY = re.compile(r"\{\{.*?\}\}|\{%.*?%\}|\{#.*?#\}", re.DOTALL)
# A comment is matched before a script that starts inside it, and a script before a comment marker in its body.
_COMMENT_OR_SCRIPT = re.compile(rf"<!--.*?-->|\{{#.*?#\}}|{_SCRIPT_BLOCK.pattern}", re.DOTALL | re.IGNORECASE)
_CLASSIC_TYPES = {"", "text/javascript", "application/javascript"}
_EXPRESSION_STAND_IN = "_"
# The tags that open a chain of alternative branches, the tags that start its next branch, and its end tag.
_CHAIN_TAGS = {"if": ({"elif", "else"}, "endif"), "for": ({"else"}, "endfor")}
# Blocks whose body is not output where it stands (a macro definition, a call's caller body, a captured
# `{% set x %}...{% endset %}`), each with its end tag.
_HIDDEN_TAGS = {"macro": "endmacro", "call": "endcall", "set": "endset"}
# Parses stdin as a classic browser script: unlike `node --check` (a CommonJS wrapper), it rejects a
# top-level `return` and accepts a top-level `let module`. The uncaught SyntaxError prints node's
# usual "[stdin]:N" location and source excerpt.
_CLASSIC_CHECK = 'new (require("vm").Script)(require("fs").readFileSync(0, "utf8"), { filename: "[stdin]" })'


class _Chain:
    """An if/elif/else or for/else chain: each branch is a node list, and one renders at a time."""

    def __init__(self, keyword: str, hidden: bool = False) -> None:
        self.keyword = keyword
        self.branches: list[list[str | _Chain]] = [[]]
        self.has_else = False
        # A block that renders nothing in place: its body only contributes its newlines.
        self.hidden = hidden

    def end_tag(self) -> str:
        return _HIDDEN_TAGS[self.keyword] if self.hidden else _CHAIN_TAGS[self.keyword][1]

    def separators(self) -> set[str]:
        return set() if self.hidden else _CHAIN_TAGS[self.keyword][0]


def _opens_hidden_block(keyword: str, tag: str) -> bool:
    """True for `macro`, `call`, or the block form of `set` (no `=`: `{% set x %}...{% endset %}`)."""
    if keyword == "set":
        return "=" not in tag
    return keyword in _HIDDEN_TAGS


def _parse(source: str) -> list[str | _Chain]:
    """Split a single-line-Jinja block into text and chains; every other statement or comment tag becomes a space."""
    root: list[str | _Chain] = []
    open_chains: list[_Chain] = []
    position = 0
    for match in _JINJA_TAG.finditer(source):
        current = open_chains[-1].branches[-1] if open_chains else root
        current.append(source[position : match.start()])
        position = match.end()
        keyword = match.group("keyword")
        blank = " "  # _single_line_jinja already moved the tag's newlines past it
        chain = open_chains[-1] if open_chains else None
        separators, end_tag = (chain.separators(), chain.end_tag()) if chain else (set(), "")
        if keyword in _CHAIN_TAGS or _opens_hidden_block(keyword, match.group(0)):
            opened = _Chain(keyword, hidden=keyword not in _CHAIN_TAGS)
            current.extend((blank, opened))
            open_chains.append(opened)
        elif chain is not None and keyword in separators:
            chain.has_else = chain.has_else or keyword == "else"
            chain.branches.append([blank])
        elif chain is not None and keyword == end_tag:
            if not chain.has_else and not chain.hidden:
                chain.branches.append([])  # the condition false, or a loop with no items
            open_chains.pop()
            (open_chains[-1].branches[-1] if open_chains else root).append(blank)
        else:
            current.append(blank)
    (open_chains[-1].branches[-1] if open_chains else root).append(source[position:])
    return root


def _renderings(nodes: list[str | _Chain]) -> list[str]:
    """Return the renderings of a node list, each keeping every line of the list in place.

    A chain's renderings are, branch by branch, that branch's own renderings with every other branch
    reduced to its newlines, so every branch of every nested chain is chosen in some rendering. They
    stay grouped by the chain's branch, and a node list pairs its children group by group: branch i
    of one chain renders with branch i of its siblings (an opener in `{% if a %}` and its closer in
    a later `{% if a %}`), however many nested renderings branch i has. Within a group, and across
    groups, a shorter list repeats its last entry.
    """
    options: list[list[list[str]]] = []
    for node in nodes:
        if isinstance(node, _Chain):
            per_branch = [_renderings(branch) for branch in node.branches]
            blanks = ["\n" * renderings[0].count("\n") for renderings in per_branch]
            if node.hidden:
                options.append([["".join(blanks)]])
                continue
            options.append(
                [
                    ["".join(text if j == i else blank for j, blank in enumerate(blanks)) for text in renderings]
                    for i, renderings in enumerate(per_branch)
                ]
            )
        else:
            options.append([[node]])
    rendered: list[str] = []
    for group in range(max((len(groups) for groups in options), default=1)):
        chosen = [groups[min(group, len(groups) - 1)] for groups in options]
        count = max((len(choices) for choices in chosen), default=1)
        rendered.extend("".join(choices[min(i, len(choices) - 1)] for choices in chosen) for i in range(count))
    return rendered


def _single_line_jinja(source: str) -> str:
    """Put every Jinja expression, tag and comment on one line, moving its newlines after it.

    The newlines a construct spans go just before the next newline of the text that follows it (or
    to the end), so a stand-in inside a quoted string never splits the string, and every line after
    that newline keeps its template line number.
    """
    parts: list[str] = []
    pending = 0
    position = 0

    def text(chunk: str) -> None:
        nonlocal pending
        if pending and "\n" in chunk:
            cut = chunk.index("\n")
            chunk = chunk[:cut] + "\n" * pending + chunk[cut:]
            pending = 0
        parts.append(chunk)

    for match in _JINJA_ANY.finditer(source):
        text(source[position : match.start()])
        construct = match.group(0)
        pending += construct.count("\n")
        parts.append(construct.replace("\n", " "))
        position = match.end()
    text(source[position:])
    parts.append("\n" * pending)
    return "".join(parts)


def jinja_renderings(source: str) -> list[str]:
    """Return Jinja-free renderings of a JavaScript block, each keeping its line count.

    Every branch of every chain, nested ones included, appears in at least one rendering, and no
    rendering joins two mutually exclusive branches. An unconditional syntax error fails every rendering.
    Duplicates are dropped (order kept), since each rendering costs a node start.
    """
    tree = _parse(_single_line_jinja(source))
    renderings = (_JINJA_EXPRESSION.sub(_EXPRESSION_STAND_IN, rendering) for rendering in _renderings(tree))
    return list(dict.fromkeys(renderings))


def script_kind(attrs: str) -> str | None:
    """Return "script" or "module" for a JavaScript block, or None for a block to skip."""
    attributes: dict[str, str] = {}
    # A conditional attribute (`{% if m %}type="module"{% endif %}`) counts as present.
    for match in _ATTRIBUTE.finditer(_JINJA_TAG.sub(" ", attrs)):
        value = match.group("dq") or match.group("sq") or match.group("uq") or ""
        attributes.setdefault(match.group("name").lower(), value)  # HTML keeps the first duplicate
    if "src" in attributes:
        return None
    script_type = attributes.get("type", "").strip().lower()
    if script_type == "module":
        return "module"
    return "script" if script_type in _CLASSIC_TYPES else None


def inline_blocks(template: str) -> list[tuple[int, str, list[str]]]:
    """Return (first body line, kind, Jinja-free renderings) for every inline JavaScript block."""
    blocks = []
    for match in _COMMENT_OR_SCRIPT.finditer(template):
        if match.group("body") is None:
            continue  # an HTML or Jinja comment, and any <script> commented out inside it
        kind = script_kind(match.group("attrs"))
        if kind is None:
            continue
        first_line = template.count("\n", 0, match.start("body")) + 1
        blocks.append((first_line, kind, jinja_renderings(match.group("body"))))
    return blocks


def check_block(node: str, label: str, first_line: int, kind: str, renderings: list[str]) -> str | None:
    """Parse each rendering of one block with node; return the first error output, or None when all parse."""
    command = [node, "--input-type=module", "--check"] if kind == "module" else [node, "-e", _CLASSIC_CHECK]
    for body in renderings:
        # Leading newlines put the body on its template line, so node's "[stdin]:N" is template line N.
        try:
            result = subprocess.run(
                command,
                input="\n" * (first_line - 1) + body,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=NODE_TIMEOUT_SECONDS,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return f"{label}:{first_line}: node timed out after {NODE_TIMEOUT_SECONDS}s"
        except OSError as exc:
            return f"{label}:{first_line}: cannot run node ({exc})"
        if result.returncode != 0:
            # Keep the location, source excerpt and message; drop node's own internal stack frames.
            lines = result.stderr.replace("[stdin]", label).splitlines()
            excerpt = [line for line in lines if not line.startswith("    at ") and not line.startswith("Node.js v")]
            return "\n".join(excerpt).strip() or f"{label}: node failed to parse the block"
    return None


def check_templates(paths: list[Path], node: str) -> int:
    """Check every inline block of the given templates; return the number of failing blocks.

    The node processes run concurrently (each spends most of its time starting up), which keeps the
    whole pass near one second for the pre-push hook.
    """
    failures = 0
    jobs = []
    for path in paths:
        try:
            template = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            print(f"lint-js: cannot read {path}: {exc}", file=sys.stderr)
            failures += 1
            continue
        jobs.extend((path, *block) for block in inline_blocks(template))
    with ThreadPoolExecutor(max_workers=MAX_PARALLEL_CHECKS) as pool:
        results = pool.map(lambda job: (job[0], check_block(node, str(job[0]), *job[1:])), jobs)
        for path, error in results:
            if error is not None:
                print(f"lint-js: syntax error in an inline <script> of {path}\n{error}", file=sys.stderr)
                failures += 1
    return failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Syntax-check inline <script> blocks of Jinja templates with node --check.",
    )
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help=f"template files or directories (default: {DEFAULT_TEMPLATE_DIR})",
    )
    args = parser.parse_args(argv)

    node = shutil.which("node")
    if node is None:
        print("lint-js: node is required", file=sys.stderr)
        return 1

    paths: list[Path] = []
    for target in args.paths or [DEFAULT_TEMPLATE_DIR]:
        if target.is_dir():
            paths.extend(sorted(target.rglob("*.html")))
        elif target.is_file():
            paths.append(target)
        else:
            parser.error(f"no such template file or directory: {target}")
    return 1 if check_templates(paths, node) else 0


if __name__ == "__main__":
    sys.exit(main())
