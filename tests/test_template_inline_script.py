"""Templates hold markup and the data a page needs; page logic lives in `static/js/pages/<page>/` (#1278).

A page's script is ES modules under `static/js/pages/<page>/`, started by `index.js` from one
`<script type="module" src=...>` tag. Server values reach it through one `<script type="application/json"
id="page-data">` block written with `|tojson` and read with `readPageData()` (`core/page.js`), never Jinja
interpolated into JavaScript. A module's functions are not globals, so markup never names a handler inline: it uses
`data-action` (`pages/agents/actions.js`).

`_NOT_YET_MOVED` lists the templates that still break a rule. It only shrinks: a listed template that passes every
rule fails `test_allow_list_only_holds_templates_that_still_break_a_rule`.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

_DASHBOARD = Path(__file__).resolve().parents[1] / "sova" / "dashboard"
_TEMPLATES = _DASHBOARD / "templates"
_PAGES_JS = _DASHBOARD / "static" / "js" / "pages"

MAX_INLINE_SCRIPT_LINES = 20

# Templates whose inline script has not moved to static/js/pages/<page>/ yet (#1278).
_NOT_YET_MOVED: frozenset[str] = frozenset(
    {
        "base.html",
        "briefing.html",
        "commands.html",
        "connections.html",
        "costs.html",
        "dependency_health.html",
        "fleet.html",
        "home.html",
        "lifecycle.html",
        "oversight.html",
        "phone.html",
        "pr_metrics.html",
        "queue.html",
        "reliability.html",
        "roles.html",
        "run_detail.html",
        "settings.html",
        "setup.html",
        "spec.html",
        "specs.html",
        "style_guide.html",
        "supervisor.html",
        "work.html",
    }
)

# A classic page script, whose top-level functions are globals its markup may call (docs/design-system.md, "Script
# Layout").
_CLASSIC_PAGE_SCRIPTS = {"role_editor.html": "pages/role_editor/role-editor.js"}

# base.html's shell: the window.SOVA_* globals every page reads, and the dynamic imports that start the feed panel and
# the phone shell.
_SHELL_BLOCKS = {"base.html"}

_SCRIPT = re.compile(r"<script(?P<attrs>[^>]*)>(?P<body>.*?)</script>", re.DOTALL)
_JINJA = re.compile(r"\{\{|\{%")
# A handler attribute in markup (`onclick="..."`), or one a macro renders from its attrs dict (`{"onclick": ...}`).
_INLINE_HANDLER = re.compile(r"""\son[a-z]+\s*=\s*["']|["']on[a-z]+["']\s*:""")
# A handler attribute built inside a JS string (`'<button onclick="go()">'`).
_JS_HANDLER_STRING = re.compile(r"""\son[a-z]+=\\?["']""")


def _templates() -> list[Path]:
    return sorted(_TEMPLATES.glob("*.html"))


def _inline_scripts(source: str) -> list[tuple[str, str]]:
    """(attrs, body) of every <script> without a src."""
    return [(m["attrs"], m["body"]) for m in _SCRIPT.finditer(source) if "src=" not in m["attrs"]]


def _is_data_block(attrs: str) -> bool:
    return 'type="application/json"' in attrs


def _is_globals_block(body: str) -> bool:
    lines = [line.strip() for line in body.strip().splitlines()]
    return bool(lines) and all(line.startswith("window.SOVA_") for line in lines)


def _violations(path: Path) -> list[str]:
    source = path.read_text(encoding="utf-8")
    found = []
    markup = _SCRIPT.sub("", source)
    if path.name not in _CLASSIC_PAGE_SCRIPTS and _INLINE_HANDLER.search(markup):
        found.append("an inline on* handler: use data-action")
    for attrs, body in _inline_scripts(source):
        if _is_data_block(attrs):
            if 'id="page-data"' not in attrs:
                found.append('a JSON block that is not <script type="application/json" id="page-data">')
            continue
        lines = body.strip().count("\n") + 1
        if lines > MAX_INLINE_SCRIPT_LINES:
            found.append(f"an inline script of {lines} lines (cap {MAX_INLINE_SCRIPT_LINES})")
        if _JINJA.search(body) and not (path.name in _SHELL_BLOCKS and _is_globals_block(body)):
            found.append("Jinja inside a script: pass the value through the page-data block")
        if 'type="module"' in attrs and path.name not in _SHELL_BLOCKS:
            found.append("an inline module script: load pages/<page>/index.js with one <script type=module src>")
    return found


@pytest.mark.parametrize("path", _templates(), ids=lambda p: p.name)
def test_template_holds_markup_and_page_data_only(path: Path) -> None:
    if path.name in _NOT_YET_MOVED:
        pytest.skip("inline script not moved yet (#1278)")
    assert _violations(path) == []


def test_allow_list_only_holds_templates_that_still_break_a_rule() -> None:
    names = {p.name for p in _templates()}
    assert _NOT_YET_MOVED <= names, f"not a template: {sorted(_NOT_YET_MOVED - names)}"
    moved = sorted(name for name in _NOT_YET_MOVED if not _violations(_TEMPLATES / name))
    assert moved == [], f"remove from _NOT_YET_MOVED, these pass every rule now: {moved}"


@pytest.mark.parametrize(
    "path",
    sorted(
        p for p in _PAGES_JS.rglob("*.js") if p.relative_to(_PAGES_JS).as_posix() not in _CLASSIC_PAGE_SCRIPTS.values()
    ),
    ids=lambda p: p.relative_to(_PAGES_JS).as_posix(),
)
def test_page_module_builds_no_inline_handler(path: Path) -> None:
    """A module's functions are not globals, so an onclick in generated markup would call nothing."""
    offenders = [
        f"{n}: {line.strip()}"
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1)
        if _JS_HANDLER_STRING.search(line)
    ]
    assert offenders == []
