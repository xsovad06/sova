"""pageUrl() (core/api.js): the one place a dashboard page link gets its hub-mode "/p/<slug>" prefix (#1620)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from tests.core_js import CORE_JS_DIR, page_url_source, require_node

# Runs the cases in argv[1] against the global pageUrl() and prints the results. The window stub carries a fetch, which
# core/api.js wraps when it loads; argv[2] is a file to evaluate in the global scope first.
_RUNNER = r"""
const fs = require('node:fs');
globalThis.window = { SOVA_PROJECT_SLUG: '', fetch: () => Promise.resolve() };
globalThis.document = { cookie: '' };
(0, eval)(fs.readFileSync(process.argv[2], 'utf8'));
const results = JSON.parse(process.argv[1]).map(([pageSlug, path, slug]) => {
  window.SOVA_PROJECT_SLUG = pageSlug;
  if (slug === null) return pageUrl(path);
  return pageUrl(path, slug === '<undefined>' ? undefined : slug);
});
process.stdout.write(JSON.stringify(results));
"""

# Stands for a JavaScript `undefined` slug, which JSON cannot carry.
_UNDEFINED = "<undefined>"

# (the page's own slug, path, an explicit slug or None, the URL pageUrl() must return)
_CASES: list[tuple[str, str, str | None, str]] = [
    ("", "/work/5", None, "/work/5"),
    ("sova", "/work/5", None, "/p/sova/work/5"),
    ("proj-1", "/work?issue=5#log", None, "/p/proj-1/work?issue=5#log"),
    ("a b/c#d", "/work/5", None, "/p/a%20b%2Fc%23d/work/5"),
    ('x"y', "/spec/x", None, "/p/x%22y/spec/x"),
    ("sova", "/work", "other", "/p/other/work"),
    ("", "/work", "other", "/p/other/work"),
    ("sova", "/work", "", "/work"),
    ("sova", "/work", "a/b", "/p/a%2Fb/work"),
    # A caller that forwards a missing slug gets no prefix, not the page's own (a visibly wrong link).
    ("sova", "/work", _UNDEFINED, "/work"),
]


def _run(source_file: Path, cases: list[tuple[str, str, str | None]]) -> list[str]:
    proc = subprocess.run(
        ["node", "-e", _RUNNER, json.dumps(cases), str(source_file)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def _server_prefix(slug: str) -> str:
    """The `prefix` app.py's _project_page() puts in a hub-mode page's context, read from the function itself."""
    from sova.dashboard import app as dashboard_app

    class _Templates:
        def TemplateResponse(self, request: object, template: str, ctx: dict[str, object]) -> dict[str, object]:  # noqa: N802 (Jinja2Templates' method name)
            return ctx

    with patch("sova.config.registry.get_project_path", return_value=Path("/tmp") / slug):
        ctx = dashboard_app._project_page(object(), _Templates(), slug, "commands.html", "commands")
    return str(ctx["prefix"])


def test_page_url_builds_each_link_from_the_whole_api_js() -> None:
    """The real core/api.js, loaded whole: no prefix in single-project mode, the slug encoded in hub mode, a query and
    hash kept, and an explicit slug (another project's page) replacing the page's own."""
    require_node("node runs core/api.js")
    assert _run(CORE_JS_DIR / "api.js", [c[:3] for c in _CASES]) == [c[3] for c in _CASES]


def test_page_url_source_cut_behaves_as_the_whole_file(tmp_path: Path) -> None:
    """page_url_source() (the cut a node harness loads in place of core/api.js) gives the same URLs as the file."""
    require_node("node runs core/api.js")
    cut = tmp_path / "page_url.js"
    cut.write_text(page_url_source(), encoding="utf-8")
    assert _run(cut, [c[:3] for c in _CASES]) == [c[3] for c in _CASES]


@pytest.mark.parametrize("slug", ["sova", "proj-1", "a0-b"])
def test_page_url_matches_the_server_prefix(slug: str) -> None:
    """pageUrl() gives page modules the `prefix` app.py renders into a hub-mode page, so the links match what the
    templates built from `{{ prefix }}` before #1278."""
    require_node("node runs core/api.js")
    from sova.dashboard.middleware import SAFE_SLUG_RE

    # Only a slug the middleware lets through ever reaches a page, and for those the encoding is a no-op.
    assert SAFE_SLUG_RE.match(slug)
    assert _run(CORE_JS_DIR / "api.js", [(slug, "/spec/a%20b", None)]) == [_server_prefix(slug) + "/spec/a%20b"]
