"""Tests for .github/scripts/lint_inline_js.py, the inline-template half of `make lint-js` (#1388)."""

from __future__ import annotations

import importlib.util
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).parent.parent
SCRIPT = REPO_ROOT / ".github" / "scripts" / "lint_inline_js.py"
TEMPLATES = REPO_ROOT / "sova" / "dashboard" / "templates"

_spec = importlib.util.spec_from_file_location("lint_inline_js", SCRIPT)
assert _spec is not None
assert _spec.loader is not None
lint_inline_js = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lint_inline_js)

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


def _check(tmp_path: Path, template: str) -> subprocess.CompletedProcess[str]:
    path = tmp_path / "page.html"
    path.write_text(template, encoding="utf-8")
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(path)], capture_output=True, text=True, timeout=60, check=False
    )


@pytest.mark.parametrize(
    ("attrs", "kind"),
    [
        pytest.param("", "script", id="plain"),
        pytest.param(' type="text/javascript"', "script", id="text-javascript"),
        pytest.param(' type="module"', "module", id="module"),
        pytest.param(' type="application/json" id="data"', None, id="json"),
        pytest.param(' type="text/template"', None, id="template"),
        pytest.param(' src="/static/app.js"', None, id="src"),
        pytest.param(' data-type="application/json"', "script", id="data-type-is-not-type"),
        pytest.param(' data-src="/x.js"', "script", id="data-src-is-not-src"),
        pytest.param(' data-note="src=x"', "script", id="src-inside-a-value-is-not-src"),
        pytest.param(" data-note='type=module' type=module", "module", id="type-inside-a-value-is-not-type"),
        pytest.param(' data-note="a > b" type="text/template"', None, id="quoted-gt-keeps-the-real-type"),
        pytest.param(' {% if m %}type="module"{% endif %}', "module", id="conditional-type"),
    ],
)
def test_script_kind(attrs: str, kind: str | None) -> None:
    assert lint_inline_js.script_kind(attrs) == kind


def test_jinja_renderings_keep_every_line_in_place() -> None:
    source = "const a = {{ x\n | tojson }};\n{% if y %}\nf();\n{# note\n #}\n{% endif %}\n"
    renderings = lint_inline_js.jinja_renderings(source)
    assert len(renderings) == 2  # the if body, and the empty false branch
    for rendering in renderings:
        assert rendering.count("\n") == source.count("\n")
        assert not re.search(r"\{\{|\{%|\{#", rendering)
    assert renderings[0].splitlines()[3] == "f();"
    assert "f();" not in renderings[1]


def test_jinja_renderings_never_join_exclusive_branches() -> None:
    source = "const n = {% if a %}1{% elif b %}2{% else %}3{% endif %};"
    renderings = lint_inline_js.jinja_renderings(source)
    assert [re.sub(r"\s", "", r) for r in renderings] == ["constn=1;", "constn=2;", "constn=3;"]


@pytest.mark.parametrize(
    "source",
    [
        pytest.param("{% for p in pages %}{% if p.a %}foo();{% else %}bar(;{% endif %}{% endfor %}", id="in-a-for"),
        pytest.param("{% if x %}{% if y %}foo();{% else %}bar(;{% endif %}{% endif %}", id="in-an-else-less-if"),
        pytest.param(
            "{% if x %}a();{% else %}{% if y %}foo();{% elif z %}baz();{% else %}bar(;{% endif %}{% endif %}",
            id="in-an-else",
        ),
    ],
)
def test_jinja_renderings_choose_every_nested_branch(source: str) -> None:
    renderings = lint_inline_js.jinja_renderings(source)
    assert any("foo();" in r for r in renderings)
    assert any("bar(;" in r for r in renderings)
    assert not any("foo();" in r and "bar(;" in r for r in renderings)


def test_sibling_chains_pair_by_branch_when_one_has_nested_renderings() -> None:
    """An opener and closer split across two same-condition ifs stay together, even with a nested if/else inside."""
    source = "{% if a %}{% if b %}f(1{% else %}f(2{% endif %}{% endif %}\n{% if a %}){% endif %};"
    renderings = [re.sub(r"\s", "", r) for r in lint_inline_js.jinja_renderings(source)]
    assert "f(1);" in renderings
    assert "f(2);" in renderings
    assert all(r.count("(") == r.count(")") for r in renderings)


def test_jinja_renderings_drop_duplicates() -> None:
    source = "{% if a %}{% endif %}{% if b %}{% endif %}f();"
    renderings = lint_inline_js.jinja_renderings(source)
    assert len(renderings) == len(set(renderings)) == 1


@pytest.mark.parametrize(
    "source",
    [
        pytest.param("{% set html %}<b>x</b>\n{% endset %}f();", id="set-block"),
        pytest.param("{% macro m(x) %}<i>{{ x }}</i>\n{% endmacro %}f();", id="macro"),
        pytest.param("{% call m() %}<p>body</p>\n{% endcall %}f();", id="call"),
    ],
)
def test_bodies_that_render_elsewhere_are_not_checked_as_javascript(source: str) -> None:
    renderings = lint_inline_js.jinja_renderings(source)
    assert [r.strip() for r in renderings] == ["f();"]
    assert all(r.count("\n") == source.count("\n") for r in renderings)


def test_inline_set_and_filter_body_stay_in_place() -> None:
    source = "{% set n = 1 %}{% filter trim %}f();{% endfilter %}"
    assert [r.strip() for r in lint_inline_js.jinja_renderings(source)] == ["f();"]


def test_multi_line_expression_stays_inside_its_string() -> None:
    source = "const msg = \"{{ _('long text\n across lines') }}\";\nf();\n"
    [rendering] = lint_inline_js.jinja_renderings(source)
    assert rendering.splitlines()[0] == 'const msg = "_";'
    assert rendering.splitlines()[2] == "f();"
    assert rendering.count("\n") == source.count("\n")


@pytest.mark.parametrize(
    "template",
    [
        pytest.param("<!-- <script>const broken = ;</script> -->", id="html-comment"),
        pytest.param("{# <script>const broken = ;</script> #}", id="jinja-comment"),
    ],
)
def test_commented_out_scripts_are_skipped(template: str) -> None:
    assert lint_inline_js.inline_blocks(template) == []


def test_inline_blocks_keep_a_comment_marker_inside_a_script() -> None:
    [(_, _, renderings)] = lint_inline_js.inline_blocks("<script>const s = '<!--';</script>-->")
    assert renderings == ["const s = '<!--';"]


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(subprocess.TimeoutExpired(cmd="node", timeout=30), id="timeout"),
        pytest.param(OSError("exec format error"), id="os-error"),
    ],
)
def test_check_block_reports_a_node_failure(monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
    def fail(*_args: object, **_kwargs: object) -> None:
        raise error

    monkeypatch.setattr(lint_inline_js.subprocess, "run", fail)
    message = lint_inline_js.check_block("node", "page.html", 3, "script", ["f();"])
    assert message is not None
    assert message.startswith("page.html:3: ")


def test_inline_blocks_end_the_opening_tag_outside_quotes() -> None:
    [(_, kind, renderings)] = lint_inline_js.inline_blocks('<script data-note="a > b">const ok = 1;</script>')
    assert kind == "script"
    assert renderings == ["const ok = 1;"]


@needs_node
def test_dashboard_templates_pass() -> None:
    """The real tree is the false-positive check: its Jinja-in-JS patterns must all parse."""
    assert lint_inline_js.main([str(TEMPLATES)]) == 0


@needs_node
@pytest.mark.parametrize(
    "template",
    [
        pytest.param(
            "<script>\nconst prefix = {{ prefix|default('')|tojson }};\nconst n = {{ n|int }} + 1;\n"
            "const label = 'Issue #{{ issue }}';\nconst o = { key: {{ v|tojson }} };\n</script>\n",
            id="expressions-as-values-and-in-strings",
        ),
        pytest.param(
            "<script>\nconst items = [{% for i in items %}{{ i|tojson }},{% endfor %}];\n"
            "{% if debug %}\nconsole.log(items);\n{% else %}\nconsole.info(items);\n{% endif %}\n</script>\n",
            id="loops-and-conditionals",
        ),
        pytest.param("<script></script>\n<script>\n</script>\n", id="empty-blocks"),
        pytest.param("{% macro icon(name) %}<svg></svg>{% endmacro %}\n", id="no-scripts"),
        pytest.param('<script type="application/json">{"a": {{ a|tojson }}, }</script>\n', id="json-skipped"),
        pytest.param(
            '<script type="module">\nimport { x } from "/static/js/x.js";\nawait x();\n</script>\n', id="module"
        ),
        pytest.param(
            "<script>\nconst n = {% if debug %}1{% else %}2{% endif %};\n</script>\n", id="exclusive-branches"
        ),
        pytest.param('<script data-note="a > b">\nconst ok = 1;\n</script>\n', id="quoted-gt-in-attribute"),
        pytest.param("<script>\nlet module = 1;\nlet exports = 2;\n</script>\n", id="classic-not-commonjs"),
        pytest.param(
            "<script>\nconst msg = \"{{ _('long text wrapped\n across lines') }}\";\nconst n = 1;\n</script>\n",
            id="multi-line-expression-in-a-string",
        ),
        pytest.param(
            '<script {% if m %}type="module"{% endif %}>\nimport { x } from "/static/js/x.js";\n</script>\n',
            id="conditional-module-type",
        ),
        pytest.param(
            "<script>\n{% if a %}els.forEach(el => {{% if b %}f(1);{% else %}f(2);{% endif %}{% endif %}\n"
            "{% if a %}});{% endif %}\n</script>\n",
            id="opener-and-closer-in-sibling-ifs",
        ),
        pytest.param(
            "<script>\n{% set row %}<tr><td>x</td></tr>{% endset %}\nconst n = 1;\n</script>\n", id="set-block"
        ),
    ],
)
def test_valid_templates_pass(tmp_path: Path, template: str) -> None:
    result = _check(tmp_path, template)
    assert result.returncode == 0, result.stderr


@needs_node
def test_syntax_error_fails_with_the_template_line(tmp_path: Path) -> None:
    template = "<div>\n{% block content %}\n<script>\nconst a = {{ a|tojson }};\nconst b = ;\n</script>\n"
    result = _check(tmp_path, template)
    assert result.returncode == 1
    assert f"{tmp_path / 'page.html'}:5" in result.stderr
    assert "SyntaxError" in result.stderr
    assert "    at " not in result.stderr


@needs_node
def test_module_syntax_is_rejected_in_a_classic_script(tmp_path: Path) -> None:
    """A classic block is checked as a script, so `import` there is the error a browser would raise."""
    result = _check(tmp_path, '<script>\nimport { x } from "/static/js/x.js";\n</script>\n')
    assert result.returncode == 1


@needs_node
@pytest.mark.parametrize(
    "template",
    [
        pytest.param("<script>\nreturn;\n</script>\n", id="top-level-return"),
        pytest.param('<script data-note="src=x">\nconst broken = ;\n</script>\n', id="src-inside-a-value"),
        pytest.param("<script>\n{% if a %}\nconst b = ;\n{% endif %}\n</script>\n", id="error-in-a-branch"),
        pytest.param(
            "<script>\n{% if a %}\nf();\n{% else %}\nconst b = ;\n{% endif %}\n</script>\n", id="error-in-else"
        ),
        pytest.param(
            "<script>\n{% for p in pages %}{% if p.a %}foo();{% else %}bar(;{% endif %}{% endfor %}\n</script>\n",
            id="error-in-a-nested-else",
        ),
    ],
)
def test_invalid_templates_fail(tmp_path: Path, template: str) -> None:
    result = _check(tmp_path, template)
    assert result.returncode == 1
    assert "SyntaxError" in result.stderr
