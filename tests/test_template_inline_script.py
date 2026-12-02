"""Templates hold markup and the data a page needs; page logic lives in `static/js/pages/<page>/` (#1278).

A page's script is ES modules under `static/js/pages/<page>/`, started by `index.js` from one
`<script type="module" src=...>` tag. Server values reach it through one `<script type="application/json"
id="page-data">` block written with `|tojson` and read with `readPageData()` (`core/page.js`), never Jinja
interpolated into JavaScript. A module's functions are not globals, so markup never names a handler inline: it uses
`data-action` (the shared dispatcher, `components/actions.js`).

Every template under `templates/` is checked, partials and subfolders included, keyed by its path relative to it.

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
        "reliability.html",
        "roles.html",
        "settings.html",
        "setup.html",
        "spec.html",
        "specs.html",
        "style_guide.html",
        "work.html",
    }
)

# A classic page script, whose top-level functions are globals its markup may call (docs/design-system.md, "Script
# Layout").
_CLASSIC_PAGE_SCRIPTS = {"role_editor.html": "pages/role_editor/role-editor.js"}

# base.html's shell: the window.SOVA_* globals every page reads, and the dynamic imports that start the feed panel and
# the phone shell. The rest of base.html is checked like any template.
_SHELL_BLOCKS = {"base.html"}

_SCRIPT = re.compile(r"<script(?P<attrs>[^>]*)>(?P<body>.*?)</script>", re.DOTALL)
_JINJA = re.compile(r"\{\{|\{%")
# The DOM event names a handler attribute can carry. Matching only these keeps a data key or attribute that merely
# starts with "on" ("online", "onboarding", " one=") from reading as a handler.
_EVENT = (
    r"on(?:click|dblclick|change|input|submit|reset|keydown|keyup|keypress|focus|focusin|focusout|blur|load|error"
    r"|abort|mouse\w+|pointer\w+|touch\w+|drag\w*|drop|scroll|resize|wheel|contextmenu|select|paste|copy|cut|toggle"
    r"|animation\w+|transition\w+|beforeunload|unload|hashchange|popstate|message|invalid|search)"
)
# A handler attribute in markup, quoted or not (`onclick="..."`, `onclick=go()`), or one a macro renders from its attrs
# dict (`{"onclick": ...}`).
_INLINE_HANDLER = re.compile(rf"""\s{_EVENT}\s*=\s*(?:["']|[^\s>"'=]+)|["']{_EVENT}["']\s*:""")
# A handler attribute built inside a JS string (`'<button onclick="go()">'`, `onclick = \"go()\"`, `onclick=go()`), or
# set on an element (`el.setAttribute('onclick', ...)`).
_JS_HANDLER_STRING = re.compile(
    rf"""\s{_EVENT}\s*=\s*(?:\\?["']|[A-Za-z_$][\w$.]*\()|setAttribute\(\s*['"]{_EVENT}['"]"""
)
# A page-data value must be serialized with |tojson: a bare {{ x }} is HTML-escaped into invalid JSON, and |safe lets
# a "</script>" in the value end the block.
_TOJSON_LAST = re.compile(r"\|\s*tojson\s*(?:\(.*\))?\s*$", re.DOTALL)
# A filter binds tighter than a conditional or an operator, so in `a if c else b|tojson` or `a ~ b|tojson` only the
# last operand is serialized. Such an expression must be parenthesized before the filter: `(a if c else b)|tojson`.
_LOOSE_OPERATOR = re.compile(r"\b(?:if|else|and|or|not)\b|[~+]")
# The base.html globals Jinja may write without |tojson: app.py's helpers that return json.dumps() output.
_JSON_GLOBALS = frozenset({"priorities_json()", "run_actions_json()"})


def _top_level(expr: str) -> str:
    """expr with every quoted string and bracketed group removed, leaving what binds at the outermost level."""
    out, depth, quote = [], 0, ""
    for ch in expr:
        if quote:
            quote = "" if ch == quote else quote
        elif ch in "'\"":
            quote = ch
        elif ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif depth == 0:
            out.append(ch)
    return "".join(out)


def _is_serialized(expr: str) -> bool:
    """Whether the whole of a `{{ ... }}` expression goes through |tojson, not only its last operand."""
    expr = expr.strip()
    match = _TOJSON_LAST.search(expr)
    return bool(match) and not _LOOSE_OPERATOR.search(_top_level(expr[: match.start()]))


def _templates() -> list[Path]:
    return sorted(_TEMPLATES.rglob("*.html"))


def _name(path: Path) -> str:
    return path.relative_to(_TEMPLATES).as_posix()


def _jinja_expressions(body: str) -> list[str]:
    """The inside of every `{{ ... }}`, to its last `}}`, so a dict literal's own closing braces stay inside it."""
    return [piece[: piece.rindex("}}")] if "}}" in piece else piece for piece in body.split("{{")[1:]]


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
    name = _name(path)
    found = []
    markup = _SCRIPT.sub("", source)
    if name not in _CLASSIC_PAGE_SCRIPTS and _INLINE_HANDLER.search(markup):
        found.append("an inline on* handler: use data-action")
    for attrs, body in _inline_scripts(source):
        if _is_data_block(attrs):
            if 'id="page-data"' not in attrs:
                found.append('a JSON block that is not <script type="application/json" id="page-data">')
            if "{%" in body:
                found.append("a Jinja statement in the page-data block: build the value in one {{ ...|tojson }}")
            found.extend(
                f"a page-data value not written with |tojson: {{{{{expr.strip()}}}}}"
                for expr in _jinja_expressions(body)
                if not _is_serialized(expr)
            )
            continue
        lines = body.strip().count("\n") + 1
        if lines > MAX_INLINE_SCRIPT_LINES:
            found.append(f"an inline script of {lines} lines (cap {MAX_INLINE_SCRIPT_LINES})")
        if name in _SHELL_BLOCKS and _is_globals_block(body):
            # The one block allowed Jinja in JS still writes each value as JSON, never HTML-escaped text.
            found.extend(
                f"a window.SOVA_* value not written with |tojson: {{{{{expr.strip()}}}}}"
                for expr in _jinja_expressions(body)
                if expr.strip() not in _JSON_GLOBALS and not _is_serialized(expr)
            )
        elif _JINJA.search(body):
            found.append("Jinja inside a script: pass the value through the page-data block")
        if 'type="module"' in attrs and name not in _SHELL_BLOCKS:
            found.append("an inline module script: load pages/<page>/index.js with one <script type=module src>")
    return found


@pytest.mark.parametrize("path", _templates(), ids=_name)
def test_template_holds_markup_and_page_data_only(path: Path) -> None:
    if _name(path) in _NOT_YET_MOVED:
        pytest.skip("inline script not moved yet (#1278)")
    assert _violations(path) == []


def test_allow_list_only_holds_templates_that_still_break_a_rule() -> None:
    names = {_name(p) for p in _templates()}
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


@pytest.mark.parametrize(
    ("expr", "ok"),
    [
        ('{"runId": run_id|int}|tojson', True),
        ("value | tojson(indent=2)", True),
        ("value", False),
        ("value|safe", False),
        ("value|tojson|safe", False),
        ("a if cond else b|tojson", False),
        ("(a if cond else b)|tojson", True),
        ("a ~ b|tojson", False),
        ("{'x': a if cond else b}|tojson", True),
        ("'if you' |tojson", True),
    ],
)
def test_page_data_values_must_end_in_tojson(expr: str, ok: bool) -> None:
    assert _is_serialized(expr) is ok


@pytest.mark.parametrize(
    ("line", "flagged"),
    [
        ("'<button onclick=\"go()\">'", True),
        ("'<button onclick = \\\"go()\\\">'", True),
        ("'<button onclick=go()>'", True),
        ("el.setAttribute('onclick', 'go()');", True),
        ("actionAttrs('go', [1])", False),
        ("el.onclick = null;", False),
        ("'<span data-online=\"1\">'", False),
    ],
)
def test_js_handler_pattern(line: str, flagged: bool) -> None:
    assert bool(_JS_HANDLER_STRING.search(line)) is flagged


_STATIC_JS = _DASHBOARD / "static" / "js"
# Every static specifier: `import x from`, `import { a } from`, `import x, { a } from`, `export { a } from`, a
# side-effect `import './x.js'` and a dynamic `import('./x.js')`.
_IMPORT_SPECIFIER = re.compile(
    r"""^\s*(?:import|export)\b[^'";]*?\bfrom\s*['"]([^'"]+)['"]"""
    r"""|^\s*import\s*['"]([^'"]+)['"]"""
    r"""|\bimport\(\s*['"]([^'"]+)['"]\s*\)""",
    re.MULTILINE,
)
_NAMED_IMPORT = re.compile(r"""^\s*import\s*(?:[\w$]+\s*,\s*)?\{([^}]*)\}\s*from\s*['"]([^'"]+)['"]""", re.MULTILINE)
_EXPORTED = re.compile(r"^export\s+(?:async\s+)?(?:function\*?|const|let|var|class)\s+([\w$]+)", re.MULTILINE)
_REEXPORTED = re.compile(r"^export\s*\{([^}]*)\}", re.MULTILINE)
_TEMPLATE_SCRIPT_SRC = re.compile(r"""<script\b[^>]*\bsrc=["'](/static/[^"']+)["']""")


def _exports(path: Path) -> set[str]:
    source = path.read_text(encoding="utf-8")
    names = set(_EXPORTED.findall(source))
    for group in _REEXPORTED.findall(source):
        names |= {n.split(" as ")[-1].strip() for n in group.split(",") if n.strip()}
    return names


def _resolve(importer: Path, specifier: str) -> Path | None:
    """The file a specifier names: relative to the importer, or a `/static/...` path from the dashboard root. None for
    a URL or bare name, which the browser does not resolve to a file here."""
    if specifier.startswith("/static/"):
        return (_DASHBOARD / specifier.lstrip("/")).resolve()
    if specifier.startswith(("./", "../")):
        return (importer.parent / specifier).resolve()
    return None


def _js_modules() -> list[Path]:
    return sorted(p for p in _STATIC_JS.rglob("*.js") if not p.name.endswith(".min.js"))


@pytest.mark.parametrize("path", _js_modules(), ids=lambda p: p.relative_to(_STATIC_JS).as_posix())
def test_module_imports_resolve(path: Path) -> None:
    """A static import of a missing file, or of a name the file does not export, fails the whole module graph in the
    browser, so the page runs no script at all: catch it here instead."""
    source = path.read_text(encoding="utf-8")
    specifiers = [next(g for g in groups if g) for groups in _IMPORT_SPECIFIER.findall(source)]
    missing = [spec for spec in specifiers if (target := _resolve(path, spec)) is not None and not target.is_file()]
    assert missing == [], f"imports of files that do not exist: {missing}"
    unexported = []
    for group, spec in _NAMED_IMPORT.findall(source):
        target = _resolve(path, spec)
        if target is None:
            continue
        assert target.is_relative_to(_STATIC_JS.resolve()), spec
        exports = _exports(target)
        unexported += [
            f"{n} from {spec}" for n in (x.split(" as ")[0].strip() for x in group.split(",")) if n and n not in exports
        ]
    assert unexported == [], f"imported names their module does not export: {unexported}"


@pytest.mark.parametrize(
    ("line", "specifier"),
    [
        ("import { a } from './a.js';", "./a.js"),
        ("import a, { b } from '../b.js';", "../b.js"),
        ("import './side.js';", "./side.js"),
        ("export { a } from './a.js';", "./a.js"),
        ("  const m = await import('/static/js/pages/x/index.js');", "/static/js/pages/x/index.js"),
    ],
)
def test_import_pattern(line: str, specifier: str) -> None:
    assert [next(g for g in groups if g) for groups in _IMPORT_SPECIFIER.findall(line)] == [specifier]


@pytest.mark.parametrize("path", _templates(), ids=_name)
def test_template_script_sources_exist(path: Path) -> None:
    """A page's `<script type="module" src=...>` entry (which `make lint-js` does not list) names a real file."""
    sources = _TEMPLATE_SCRIPT_SRC.findall(path.read_text(encoding="utf-8"))
    assert [src for src in sources if not (_DASHBOARD / src.lstrip("/")).is_file()] == []


@pytest.mark.parametrize(
    ("markup", "flagged"),
    [
        ('<button onclick="go()">', True),
        ("<input onchange=go()>", True),
        ('{"onclick": "go()"}', True),
        ('<span data-online="1" one="x">', False),
        ('{"onboarding": true}', False),
    ],
)
def test_inline_handler_pattern(markup: str, flagged: bool) -> None:
    assert bool(_INLINE_HANDLER.search(markup)) is flagged


def test_page_modules_register_each_action_name_once() -> None:
    """Action names share one namespace (components/actions.js): a second registration would replace the first."""
    owners: dict[str, list[str]] = {}
    for path in sorted(_PAGES_JS.rglob("*.js")):
        source = path.read_text(encoding="utf-8")
        for block in re.findall(r"registerActions\(\{(.*?)\n\s*\}\);", source, re.DOTALL):
            for name in re.findall(r"^\s*'([\w-]+)'\s*:", block, re.MULTILINE):
                owners.setdefault(name, []).append(path.relative_to(_PAGES_JS).as_posix())
    assert owners, "no registerActions() blocks found"
    assert {name: where for name, where in owners.items() if len(where) > 1} == {}


def test_lint_js_checks_every_module_under_static_js() -> None:
    """`make lint-js` walks all of static/js, so a new page folder is checked without listing it."""
    makefile = (_DASHBOARD.parents[1] / "Makefile").read_text(encoding="utf-8")
    target = makefile[makefile.index("\nlint-js:") :]
    target = target[: target.index("\n\n")]
    assert "find sova/dashboard/static/js -name '*.js'" in target


def test_templates_with_the_head_partial_load_the_core_scripts() -> None:
    """renderMarkdown() and the other helpers moved out of _head.html into core/ (core/markdown.js): a page that
    includes the head must also include the core scripts that define them."""
    heads = [p for p in _templates() if "_head.html" in p.read_text(encoding="utf-8")]
    assert heads, "no template includes _head.html"
    assert [_name(p) for p in heads if "_core_scripts.html" not in p.read_text(encoding="utf-8")] == []
    assert '<script src="/static/js/core/markdown.js">' in (_TEMPLATES / "_core_scripts.html").read_text(
        encoding="utf-8"
    )


class TestCoreBindings:
    """The base layout's controls lost their inline handlers: each is bound once, in its core init, null-guarded for
    home.html and setup.html, which load the core scripts without base.html's markup."""

    _CORE = _STATIC_JS / "core"

    def test_no_page_global_batch_cleared_hook_remains(self) -> None:
        """core/batch.js runs only handlers registered with onGlobalBatchCleared(): a leftover global definition
        would silently never run."""
        offenders = [
            p.relative_to(_DASHBOARD).as_posix()
            for p in [*_templates(), *_js_modules()]
            if re.search(
                r"function\s+_onGlobalBatchCleared|_onGlobalBatchCleared\s*[(=]", p.read_text(encoding="utf-8")
            )
        ]
        assert offenders == []
        assert "onGlobalBatchCleared(" in (_PAGES_JS / "queue" / "index.js").read_text(encoding="utf-8")

    def test_base_controls_have_no_inline_handler(self) -> None:
        base = (_TEMPLATES / "base.html").read_text(encoding="utf-8")
        for control in ("global-batch-cancel-btn", "notif-permission-enable", "notif-permission-dismiss"):
            tag = re.search(rf'<button[^>]*id="{control}"[^>]*>', base)
            assert tag, control
            assert not _INLINE_HANDLER.search(tag.group()), control

    def test_cancel_button_is_bound_once_and_null_guarded(self) -> None:
        batch = (self._CORE / "batch.js").read_text(encoding="utf-8")
        assert batch.count("getElementById('global-batch-cancel-btn')") == 1
        assert "if (cancelBtn) cancelBtn.addEventListener('click'" in batch

    def test_notification_buttons_are_bound_once_and_null_guarded(self) -> None:
        notifications = (self._CORE / "notifications.js").read_text(encoding="utf-8")
        assert "if (!_notifBannerBound)" in notifications
        assert "if (enable) enable.addEventListener('click', requestNotificationPermission);" in notifications
        assert "if (dismiss) dismiss.addEventListener('click', dismissPermissionBanner);" in notifications


class TestQueueBindings:
    """Each queue control whose inline handler was removed has its listener in a queue module."""

    _QUEUE = _PAGES_JS / "queue"

    @pytest.mark.parametrize(
        ("module", "element", "event"),
        [
            ("queue.js", "select-all", "change"),
            ("queue.js", "queue-content", "change"),
            ("filters.js", "filter-search", "input"),
            ("filters.js", "label-dropdown-search", "input"),
            ("filters.js", "filter-bar", "change"),
        ],
    )
    def test_listener_is_bound(self, module: str, element: str, event: str) -> None:
        source = (self._QUEUE / module).read_text(encoding="utf-8")
        assert f"getElementById('{element}').addEventListener('{event}'" in source
        assert f'id="{element}"' in (_TEMPLATES / "queue.html").read_text(encoding="utf-8")

    def test_filter_dropdowns_sit_inside_the_delegated_filter_bar(self) -> None:
        template = (_TEMPLATES / "queue.html").read_text(encoding="utf-8")
        bar = template.index('id="filter-bar"')
        for dropdown in ("filter-state-dropdown", "filter-milestone-dropdown", "filter-label-dropdown"):
            assert template.index(f'id="{dropdown}"') > bar, dropdown
