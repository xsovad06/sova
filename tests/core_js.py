"""The dashboard's shared classic scripts (`static/js/core/`), for the tests that read or run them.

`templates/_core_scripts.html` is the one list of these files and their load order. A browser runs them in one
global scope, so a test that runs "the core" under node runs their concatenation in that order: `core_js_bundle()`
for a harness that loads it from a path, `core_js_source()` for a test that reads or slices the text. A test about
one file reads that file alone with `core_js()`.
"""

import hashlib
import os
import re
import shutil
import tempfile
from functools import cache
from pathlib import Path

import pytest

STATIC_DIR = Path(__file__).resolve().parent.parent / "sova" / "dashboard" / "static"
CORE_JS_DIR = STATIC_DIR / "js" / "core"
CORE_SCRIPTS_TEMPLATE = STATIC_DIR.parent / "templates" / "_core_scripts.html"

_SCRIPT_TAG = re.compile(r'<script src="/static/(js/core/[\w-]+\.js)"></script>')


# The same list for a node harness that is given the static dir: append this to the harness text (a function
# declaration, so it is hoisted in a script and a module alike) and call readCoreJs(fs, path, staticDir).
NODE_CORE_JS_READER = r"""
function readCoreJs(fs, path, staticDir) {
  const list = fs.readFileSync(path.join(staticDir, '..', 'templates', '_core_scripts.html'), 'utf8');
  const files = [...list.matchAll(/<script src="\/static\/(js\/core\/[\w-]+\.js)"><\/script>/g)].map((m) => m[1]);
  if (files.length === 0) throw new Error('no core scripts in _core_scripts.html');
  return files.map((f) => fs.readFileSync(path.join(staticDir, f), 'utf8')).join('\n');
}
"""


def is_core_js(path: Path) -> bool:
    """Whether *path* is one of the core files (a test that scans every script skips them or reads them as one)."""
    return path.resolve().parent == CORE_JS_DIR


@cache
def core_js_paths() -> tuple[Path, ...]:
    """The core files in load order, as `_core_scripts.html` lists them."""
    paths = tuple(STATIC_DIR / rel for rel in _SCRIPT_TAG.findall(CORE_SCRIPTS_TEMPLATE.read_text(encoding="utf-8")))
    if not paths:
        raise AssertionError(f"no core scripts found in {CORE_SCRIPTS_TEMPLATE}")
    return paths


@cache
def core_js_source() -> str:
    """Every core file's text, concatenated in load order: what a page runs before its own scripts."""
    return "\n".join(path.read_text(encoding="utf-8") for path in core_js_paths())


def core_js(name: str) -> str:
    """One core file's text, by its file name (`"modal.js"`)."""
    return (CORE_JS_DIR / name).read_text(encoding="utf-8")


@cache
def core_js_bundle() -> Path:
    """`core_js_source()` written to a file, for a node harness that loads the core from one path.

    The name carries a hash of the content, so a changed core gets a new file and concurrent workers that write the
    same content replace it atomically with identical bytes.
    """
    source = core_js_source()
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()[:16]
    path = Path(tempfile.gettempdir()) / f"sova-core-js-{digest}.js"
    if not path.exists():
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(source)
        os.replace(tmp, path)
    return path


def page_url_source() -> str:
    """pageUrl() alone, cut from core/api.js for a node harness that stubs the rest of the core.

    Fails naming pageUrl when the function is renamed or no longer ends on a closing brace of its own line, instead of
    handing the harness a truncated slice it would fail on with a bare ReferenceError or SyntaxError.
    tests/test_dashboard_page_url.py checks the cut behaves as the whole file does.
    """
    api = core_js("api.js")
    start = api.find("function pageUrl(")
    assert start >= 0, "core/api.js no longer defines function pageUrl("
    end = api.find("\n}\n", start)
    assert end >= 0, "pageUrl() in core/api.js no longer ends with a closing brace on its own line"
    return api[start : end + 3]


def require_node(reason: str) -> None:
    """Skip the test when node is missing, or fail it in CI, where a missing node would hide the whole check."""
    if shutil.which("node") is not None:
        return
    if os.environ.get("CI"):
        pytest.fail(f"node is required in CI: {reason}")
    pytest.skip(reason)
