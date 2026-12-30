"""The shared dashboard component vocabulary (#1053): the Jinja macros in `_components.html`, their JS twins in
`js/core/components.js`, the CSS they rely on, and the Catppuccin color table.

A variant added on one side but not the other, or a color table that drifts from `style.css`, fails here.
The JS half runs under `node` (a missing `node` skips locally and fails under CI, as in the other dashboard
script tests).
"""

from __future__ import annotations

import json
import re
import subprocess
from typing import Any

import pytest
from jinja2 import Environment, FileSystemLoader, select_autoescape

from tests.conftest import DASHBOARD_DIR
from tests.core_js import core_js_source, require_node

_STATIC = DASHBOARD_DIR / "static"
_CORE_JS = core_js_source()
_CSS = (_STATIC / "style.css").read_text(encoding="utf-8")

_ENV = Environment(
    loader=FileSystemLoader(DASHBOARD_DIR / "templates"),
    autoescape=select_autoescape(["html"]),
)


def _macro(name: str, *args: Any, **kwargs: Any) -> str:
    return str(getattr(_ENV.get_template("_components.html").module, name)(*args, **kwargs))


def _slice(start: str, end: str) -> str:
    assert start in _CORE_JS, f"the core scripts no longer contain the marker {start!r}; update this test's slicing"
    begin = _CORE_JS.index(start)
    assert end in _CORE_JS[begin:], f"the core scripts have no {end!r} after {start!r}; update this test's slicing"
    return _CORE_JS[begin : _CORE_JS.index(end, begin)]


def _function(name: str) -> str:
    """A top-level `function name(` declaration, up to and including its closing brace at column 0."""
    return _slice(f"function {name}(", "\n}\n") + "\n}\n"


def _variable(name: str) -> str:
    """A top-level `var name = ...;` declaration, a one-line value or a table closed by `};` / `];`."""
    return _slice(f"var {name} = ", ";\n") + ";\n"


# The core declarations the JS twins need, loaded into node one by one (never as a text range, so reordering
# the core files or reformatting a comment cannot produce a half-sliced script).
_PRELUDE_FUNCTIONS = (
    "escapeHtml",
    "_attrsHtml",
    "_extraClass",
    "_sovaBtnClass",
    "sovaColor",
    "stateBadgeClasses",
    "sovaBtn",
    "badgeHtml",
    "emptyStateHtml",
    "owlAvatarHtml",
    "statCardHtml",
    "statusBadge",
    "runStatusColors",
    "runStatusLabel",
    "_humanizeName",
    "stateHex",
    "tokenClasses",
    "displayRow",
    "displayEntry",
    "setColorClasses",
)
_PRELUDE_VARIABLES = (
    "_SOVA_COLOR_FALLBACK",
    "STATE_BADGE_CLASSES",
    "TOKEN_CLASSES",
    "_STATE_HEX_KEYS",
    "SOVA_BTN_VARIANTS",
    "SOVA_BTN_SIZES",
    "SOVA_STAT_SIZES",
    "SOVA_OWL_SIZES",
    "_COLOR_CLASS_RE",
)


def _js_prelude() -> str:
    parts = [_variable(name) for name in _PRELUDE_VARIABLES] + [_function(name) for name in _PRELUDE_FUNCTIONS]
    return "globalThis.window = globalThis;\n" + "\n".join(parts)


def _node(expression: str, *, extra: str = "") -> Any:
    """Evaluate a JS expression with the component helpers and color table loaded, and return it as JSON."""
    require_node("node is required to run the component helpers")
    script = f"{_js_prelude()}\n{extra}\nconsole.log(JSON.stringify({expression}));"
    proc = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=30, check=False)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


class TestButtonVocabulary:
    def test_variants_and_sizes_are_the_ones_style_css_defines(self) -> None:
        sizes = set(_node("SOVA_BTN_SIZES"))
        css_classes = set(re.findall(r"^\.sova-btn-([a-z]+)\s*\{", _CSS, flags=re.MULTILINE))
        assert sizes == {"xs", "md", "icon"}
        assert sizes <= css_classes
        assert set(_node("SOVA_BTN_VARIANTS")) == css_classes - sizes
        assert set(_node("SOVA_BTN_VARIANTS")) == {
            "primary",
            "success",
            "danger",
            "warning",
            "purple",
            "secondary",
            "ghost",
        }

    def test_icon_html_is_trusted_markup_placed_before_the_escaped_label(self) -> None:
        js = _node(
            "sovaBtn('<b>', {size: 'icon', iconHtml: '<svg></svg>', attrs: {'aria-label': 'Run'}})",
        )
        assert js.endswith("><svg></svg>&lt;b&gt;</button>")
        assert "<svg" not in _node("sovaBtn('<svg>')")


class TestBadgeVocabulary:
    def test_a_tooltip_attr_cannot_break_out_of_its_attribute(self) -> None:
        hostile = '"><img src=x onerror=1>'
        html = _node("badgeHtml('x', {attrs: {'data-tooltip': h}})", extra=f"var h = {json.dumps(hostile)};")
        assert "<img" not in html
        assert 'data-tooltip="&quot;&gt;&lt;img src=x onerror=1&gt;"' in html

    def test_badge_has_the_shape_status_badge_renders(self) -> None:
        """`.sova-badge` is the CSS form of statusBadge()'s `text-xs px-2 py-0.5 rounded`: same size, padding and
        radius, so moving a call site from one to the other changes only the color."""
        rule = re.search(r"^\.sova-badge\s*\{([^}]*)\}", _CSS, flags=re.MULTILINE)
        assert rule
        body = rule.group(1)
        assert "font-size: 0.75rem;" in body  # text-xs
        assert "padding: 0.125rem 0.5rem;" in body  # py-0.5 px-2
        assert "border-radius: 0.25rem;" in body  # rounded
        status = _node("statusBadge('x')")
        assert 'class="text-xs px-2 py-0.5 rounded ' in status
        assert "rounded-full" not in status

    def test_badge_text_is_12px(self) -> None:
        rule = re.search(r"^\.sova-badge\s*\{([^}]*)\}", _CSS, flags=re.MULTILINE)
        assert rule
        assert "font-size: 0.75rem;" in rule.group(1)


class TestSegmentVocabulary:
    """The segmented control: one component for every small toggle group, pressed by aria-pressed alone."""

    def test_text_and_values_are_escaped(self) -> None:
        html = _macro("segment", '"><b>', "x", [('"><i>', "<script>")], tooltips={'"><i>': "<u>"})

        for raw in ("<b>", "<i>", "<script>", "<u>"):
            assert raw not in html

    def test_the_pressed_look_comes_from_the_attribute_alone(self) -> None:
        assert '.sova-segment > button[aria-pressed="true"] {' in _CSS
        work = (DASHBOARD_DIR / "templates" / "work.html").read_text(encoding="utf-8")
        assert work.count("{{ segment(") == 4, "the board's owner filter, the PR filter, the history view and range"
        assert "aria-pressed:bg-gray-700" not in work, "no hand-written copy of the control is left"

    def test_every_segmented_control_comes_from_the_macro(self) -> None:
        """Only _components.html writes the .sova-segment group: a hand-written copy in a template or a script fails."""
        hand_written = re.compile(r"""class=["'](?:[^"']*\s)?sova-segment(?![\w-])""")
        sources = [*(DASHBOARD_DIR / "templates").rglob("*.html"), *(_STATIC / "js").rglob("*.js")]
        offenders = [
            path.name
            for path in sources
            if path.name != "_components.html" and hand_written.search(path.read_text(encoding="utf-8"))
        ]
        assert offenders == []
        assert hand_written.search((DASHBOARD_DIR / "templates" / "_components.html").read_text(encoding="utf-8"))
        for script, stale in (
            ("pages/work/board.js", "classList.toggle('bg-gray-700'"),
            ("pages/agents/pr-tracker.js", "btn.className ="),
        ):
            assert stale not in (_STATIC / "js" / script).read_text(encoding="utf-8"), script


class TestSetColorClasses:
    """A live update swaps a component's colour only, so the classes the component set survive it."""

    def _swap(self, start: str, color: str) -> list[str]:
        """The class list after setColorClasses(), on a stand-in element whose classList is an array-like."""
        extra = (
            f"var names = {json.dumps(start)}.split(' ');"
            "var list = {length: 0,"
            "  add: function(x) { if (names.indexOf(x) === -1) names.push(x); },"
            "  remove: function(x) { names = names.filter(function(y) { return y !== x; }); }};"
            "Object.defineProperty(list, 'length', {get: function() { return names.length; }});"
            "names.forEach(function(x, i) { Object.defineProperty(list, i, {get: function() { return names[i]; }}); });"
            f"setColorClasses({{classList: list}}, {json.dumps(color)});"
        )
        return _node("names", extra=extra)

    def test_a_stat_value_keeps_its_component_and_size_classes(self) -> None:
        assert self._swap("sova-stat-value sova-stat-value-sm text-accent-green", "text-accent-red") == [
            "sova-stat-value",
            "sova-stat-value-sm",
            "text-accent-red",
        ]

    def test_a_badge_takes_a_token_pair_in_place_of_its_old_one(self) -> None:
        badge = "sova-badge bg-accent-green/20 text-accent-green ml-2"
        assert self._swap(badge, "bg-accent-red/20 text-accent-red") == [
            "sova-badge",
            "ml-2",
            "bg-accent-red/20",
            "text-accent-red",
        ]

    def test_every_badge_token_is_fully_swappable(self) -> None:
        """A badge recoloured twice (spec status draft, then approved) keeps one pair: no token class is missed."""
        missed = _node(
            "Object.keys(STATE_BADGE_CLASSES).reduce(function(acc, k) {"
            "  return acc.concat(STATE_BADGE_CLASSES[k].split(' ').filter(function(c) {"
            "    return !_COLOR_CLASS_RE.test(c); }).map(function(c) { return k + ': ' + c; })); }, [])"
        )
        assert missed == []

    def test_a_badge_recoloured_twice_carries_only_the_last_pair(self) -> None:
        first = self._swap("sova-badge ml-auto bg-gray-600/30 text-gray-400", "bg-accent-yellow/20 text-accent-yellow")
        second = self._swap(" ".join(first), "bg-accent-green/20 text-accent-green")
        assert second == ["sova-badge", "ml-auto", "bg-accent-green/20", "text-accent-green"]

    def test_no_colour_only_clears_the_old_one(self) -> None:
        assert self._swap("sova-stat-value text-accent-green", "") == ["sova-stat-value"]

    def test_size_and_alignment_utilities_survive_a_recolour(self) -> None:
        start = "sova-stat-value text-2xl text-xs text-right text-center bg-surface-card text-accent-green"
        assert self._swap(start, "text-accent-red") == [
            "sova-stat-value",
            "text-2xl",
            "text-xs",
            "text-right",
            "text-center",
            "bg-surface-card",
            "text-accent-red",
        ]

    @pytest.mark.parametrize(
        "neutral",
        ["bg-gray-600/30 text-gray-400", "text-white", "text-gray-300", "text-red-400", "border-accent-red/30"],
    )
    def test_a_neutral_or_plain_palette_colour_is_replaced(self, neutral: str) -> None:
        assert self._swap(f"sova-badge ml-2 {neutral}", "bg-accent-green/20 text-accent-green") == [
            "sova-badge",
            "ml-2",
            "bg-accent-green/20",
            "text-accent-green",
        ]

    def test_a_neutral_card_border_is_not_a_colour_swap(self) -> None:
        assert self._swap("sova-badge border border-gray-700/50 text-gray-400", "text-accent-red") == [
            "sova-badge",
            "border",
            "border-gray-700/50",
            "text-accent-red",
        ]


class TestTooltipFocus:
    def test_tooltip_shows_on_keyboard_focus_as_well_as_hover(self) -> None:
        assert re.search(
            r"\[data-tooltip\]:hover::after,\s*\[data-tooltip\]:focus-visible::after\s*\{\s*opacity: 1;", _CSS
        )


class TestColorTable:
    @staticmethod
    def _init_colors_from_css() -> dict[str, str]:
        variables = dict(re.findall(r"(--ctp-[\w-]+):\s*(#[0-9a-fA-F]{6})", _CSS))
        init = _slice("function initColors(", "\n}\n") + "\n}\n"
        return _node(
            "window.SOVA_COLORS",
            extra=(
                f"const vars = {json.dumps(variables)};\nfunction getCSSVar(n) {{ return vars[n] || ''; }}\n"
                f"{init}\ninitColors();"
            ),
        )

    def test_fallback_table_equals_what_initcolors_reads_from_style_css(self) -> None:
        assert _node("_SOVA_COLOR_FALLBACK") == self._init_colors_from_css()

    def test_every_remaining_catppuccin_token_is_exposed(self) -> None:
        tokens = set(re.findall(r"^\s*--ctp-([a-z0-9-]+):\s*#", _CSS, flags=re.MULTILINE))
        init = _slice("function initColors(", "\n}\n")
        read = set(re.findall(r"getCSSVar\('--ctp-([a-z0-9-]+)'\)", init))
        assert tokens - read == set()

    def test_a_missing_token_falls_back_to_hex_never_undefined(self) -> None:
        got = _node(
            "[sovaColor('sapphire'), sovaColor('text'), sovaColor('nope'), sovaColor('red')]",
            extra="window.SOVA_COLORS = {red: '#123456', sapphire: ''};",
        )
        assert got == ["#74c7ec", "#cdd6f4", "#6c7086", "#123456"]

    def test_every_token_name_a_caller_passes_exists(self) -> None:
        """sovaColor() falls back to gray for a name it does not know, so a typo would draw the wrong color with
        no error: every literal name passed to it, or mapped to it via a hexKey or _STATE_HEX_KEYS, must be real."""
        known = set(_node("Object.keys(_SOVA_COLOR_FALLBACK)"))
        used: dict[str, set[str]] = {}
        sources = [*_STATIC.rglob("*.js"), *(DASHBOARD_DIR / "templates").rglob("*.html")]
        assert len(sources) > 10
        for path in sources:
            text = path.read_text(encoding="utf-8")
            names = set(re.findall(r"""\bsovaColor\(\s*['"]([\w-]+)['"]\s*\)""", text))
            names |= set(re.findall(r"""\bhexKey:\s*['"]([\w-]+)['"]""", text))
            if path.name == "colors.js":
                names |= set(re.findall(r"'[\w-]+':\s*'(\w+)'", _slice("var _STATE_HEX_KEYS", "};")))
            if names:
                # Keyed by the path, not the name: several page folders share an index.js or a context.js.
                used[path.relative_to(DASHBOARD_DIR).as_posix()] = names
        assert "static/js/pages/supervisor/graph.js" in used, "the supervisor graph passes literal color names"
        unknown = {file: sorted(names - known) for file, names in used.items() if names - known}
        assert unknown == {}

    def test_sovacolor_works_before_initcolors_has_run(self) -> None:
        assert _node("sovaColor('accent')", extra="delete window.SOVA_COLORS;") == "#89b4fa"


# The options each builder the innerHTML ratchet trusts outright (tests/test_dashboard_script_injection.py,
# _ESCAPE_CALL_RE) reads. A builder that gains an option fails here, so whoever adds it checks the option is
# escaped (or a table lookup) before it rides the trust; a raw-markup option is handled as sovaBtn()'s iconHtml is.
_TRUSTED_BUILDER_OPTIONS = {
    "badgeHtml": {"color", "attrs", "className"},
    "emptyStateHtml": set(),
    "statCardHtml": {"size", "valueClass", "detailId", "detail"},
}


_HOSTILE = '"><img src=x onerror=1>'


class TestTrustedBuildersEscapeEveryOption:
    @pytest.mark.parametrize("name", sorted(_TRUSTED_BUILDER_OPTIONS))
    def test_option_list_is_pinned(self, name: str) -> None:
        # badgeHtml() hands opts to _extraClass(), which reads className and attrs.class.
        source = _function(name) + (_function("_extraClass") if "_extraClass(opts)" in _function(name) else "")
        assert set(re.findall(r"\bopts\.(\w+)", source)) == _TRUSTED_BUILDER_OPTIONS[name]

    @pytest.mark.parametrize(
        "call",
        [
            "badgeHtml(h, {color: h, className: h, attrs: {title: h, 'data-x': h, class: h}})",
            "emptyStateHtml(h, h)",
            "statCardHtml(h, h, {size: h, valueClass: h, detailId: h, detail: h})",
            "statusBadge(h)",
        ],
    )
    def test_hostile_values_in_every_argument_come_out_escaped(self, call: str) -> None:
        html = _node(call, extra=f"var h = {json.dumps(_HOSTILE)};")
        assert "<img" not in html


class TestOwlAvatar:
    """The SOVA owl renders whole through one helper: the owl_avatar macro and its owlAvatarHtml twin."""

    def test_every_size_has_a_rule_and_nothing_clips_the_image(self) -> None:
        for size in ("sm", "md", "lg"):
            assert re.search(rf"\.sova-owl-{size} \{{", _CSS), size
        owl = _CSS[_CSS.index(".sova-owl {") :]
        assert "overflow" not in owl[: owl.index("}")]

    @pytest.mark.parametrize("container", [".feed-fab", ".feed-panel-header", ".feed-briefing", ".feed-briefing-head"])
    def test_no_container_of_the_owl_clips_its_ears(self, container: str) -> None:
        """The ears overflow the owl's circle, so the boxes it sits in (the owl button, the feed header, the briefing
        card and its head) must not clip either: a border-radius clips only with an overflow set."""
        rules = re.findall(rf"(?m)^{re.escape(container)}\s*\{{([^}}]*)\}}", _CSS)
        assert rules, f"no rule for {container}"
        for body in rules:
            assert not re.search(r"\boverflow(-[xy])?\s*:\s*(hidden|clip)", body), container
            assert "clip-path" not in body, container

    def test_every_owl_is_drawn_by_the_helper_inside_an_unclipped_element(self) -> None:
        base = (DASHBOARD_DIR / "templates" / "base.html").read_text(encoding="utf-8")
        header = base[base.index('<div class="feed-panel-header">') :]
        assert "owl_avatar(" in header[: header.index("data-panel-close")], "the feed header"
        fab = base[base.index('<button type="button" id="feed-fab"') :]
        assert "owl_avatar(" in fab[: fab.index("</button>")], "the owl button"
        panel_js = (_STATIC / "js" / "feed" / "panel.js").read_text(encoding="utf-8")
        assert "'<div class=\"feed-briefing-head\">' + owlAvatarHtml('sm')" in panel_js, "the briefing card"
        for match in re.finditer(r"\{\{ owl_avatar\(", base):
            opening = base[: match.start()].rsplit("<", 1)[1]
            assert "overflow-hidden" not in opening and "clip" not in opening, opening
