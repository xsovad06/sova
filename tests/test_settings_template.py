"""Structure of the Settings page (#1463) and source-level guards for its scripts.

settings.html renders the section list, every group's shell, the Overview and the widget slots; the rows are built
by static/js/pages/settings/ (rows.js, page.js, widgets.js), whose save and reset behavior runs under node in
tests/test_settings_page_js.py. The guards here check what is plain in the source: which value types stay
editable, how the fallback list editor works, and the sets mirrored from Python.

Why lists must stay editable: the dashboard and `sova config set` are the supported ways to edit configuration, so
a setting must never need a hand edit of sova.toml or .claude/sova.db. While list-typed settings were read-only, 20
registered settings (awareness.providers, pipelines.developer, agent.fallback_models, ci.flaky_checks, ...) could
only be changed by hand-editing .claude/sova.db with sqlite3.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from sova.dashboard.settings_meta import _REGISTRY, GROUP_ORDER, GROUPS, OVERVIEW_KEYS, SECTION_LABELS, SECTIONS
from tests.conftest import agents_page_source

_PAGE_JS = Path(__file__).resolve().parents[1] / "sova" / "dashboard" / "static" / "js" / "pages" / "settings"


@pytest.fixture(scope="module")
def rows_source() -> str:
    return (_PAGE_JS / "rows.js").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def page_source() -> str:
    return (_PAGE_JS / "page.js").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def widgets_source() -> str:
    return (_PAGE_JS / "widgets.js").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def state_source() -> str:
    return (_PAGE_JS / "state.js").read_text(encoding="utf-8")


@pytest.fixture
async def settings_html(dashboard_app) -> AsyncIterator[str]:
    async with AsyncClient(transport=ASGITransport(app=dashboard_app), base_url="http://test") as client:
        res = await client.get("/settings")
        assert res.status_code == 200
        yield res.text


def _function_body(source: str, signature: str) -> str:
    start = source.index(signature)
    return source[start : source.index("\n}\n", start)]


@pytest.mark.usefixtures("reset_db_rows")
class TestPageStructure:
    async def test_lists_every_section_with_its_groups(self, settings_html: str) -> None:
        links = re.findall(r'data-section-link="([^"]+)"', settings_html)
        assert links == list(SECTIONS)
        for section_id in SECTIONS:
            assert SECTION_LABELS[section_id] in settings_html
        # Every group, plus the Models view, which is not a settings group.
        assert sorted(re.findall(r'data-group-link="([^"]+)"', settings_html)) == sorted([*GROUP_ORDER, "models"])

    async def test_every_group_has_a_shell_in_its_section(self, settings_html: str) -> None:
        for section_id, group_ids in SECTIONS.items():
            if not group_ids:
                continue
            block = settings_html[settings_html.index(f'id="section-{section_id}"') :]
            block = block[: block.index("</section>")]
            assert re.findall(r'data-group="([^"]+)"', block) == list(group_ids), section_id
            for group_id in group_ids:
                assert f"<h4>{GROUPS[group_id]}</h4>" in block.replace("&amp;", "&")

    async def test_no_collapsible_boxes_are_left(self, settings_html: str) -> None:
        main = settings_html[settings_html.index('class="sova-settings-header"') : settings_html.index("</main>")]
        for leftover in ("sova-settings-body", "toggleGroup", "aria-expanded", "group-chevron-", "onclick="):
            assert leftover not in main

    async def test_the_sections_data_matches_settings_meta(self, settings_html: str) -> None:
        raw = re.search(r'<script type="application/json" id="page-data">(.*?)</script>', settings_html, re.S)
        assert raw
        data = json.loads(raw.group(1))["sections"]
        assert [(s["id"], s["label"], s["groups"]) for s in data] == [
            (sid, SECTION_LABELS[sid], list(groups)) for sid, groups in SECTIONS.items()
        ]

    async def test_overview_has_the_everyday_controls(self, settings_html: str) -> None:
        overview = settings_html[settings_html.index('id="section-overview"') :]
        overview = overview[: overview.index("</section>")]
        switches = re.findall(r'data-setting-switch="([^"]+)"', overview)
        steppers = re.findall(r'data-setting-stepper="([^"]+)"', overview)
        # The expectation is written out, not read from the rendered page or OVERVIEW_KEYS: a control dropped or
        # swapped for another key must fail.
        expected_supervisor_switches = {
            "supervisor.auto_address_review",
            "supervisor.auto_develop",
            "supervisor.auto_integrate",
            "supervisor.auto_queue",
            "supervisor.auto_rebase",
            "supervisor.auto_research",
            "supervisor.auto_review",
            "supervisor.auto_triage",
            "supervisor.file_overlap_gate",
            "supervisor.llm_planning",
            "supervisor.require_approval",
            "supervisor.respect_dependencies",
            "supervisor.respect_ownership",
        }
        assert len(expected_supervisor_switches) == 13
        assert sorted(switches) == sorted(["oversight.enabled", "supervisor.enabled", *expected_supervisor_switches])
        assert steppers == ["max_parallel_agents"]
        assert sorted(OVERVIEW_KEYS) == sorted(switches + steppers)
        # Each control sits in an Overview copy bound to the same key, which a save re-renders with the row.
        assert sorted(re.findall(r'data-key="([^"]+)" data-ctx="overview"', overview)) == sorted(OVERVIEW_KEYS)
        # Command sync status is the SOVA Installation widget, in a card titled Commands.
        assert re.search(r'<h4[^>]*>Commands</h4>.*?data-widget="installation"', overview, re.S)
        assert 'data-widget="health"' in overview

    @pytest.mark.parametrize(
        ("widget", "group_id"),
        [
            ("detected-stack", "project"),
            ("labels", "task_source"),
            ("invariants", "validation"),
            ("operations-persona", "oversight"),
        ],
    )
    async def test_widgets_sit_in_their_groups(self, settings_html: str, widget: str, group_id: str) -> None:
        shell = settings_html[settings_html.index(f'id="group-{group_id}"') :]
        shell = shell[: shell.index('data-part="group-rows"')]
        assert f'data-widget="{widget}"' in shell

    async def test_loads_the_page_module(self, settings_html: str) -> None:
        assert '<script type="module" src="/static/js/pages/settings/index.js"></script>' in settings_html
        entry = (_PAGE_JS / "index.js").read_text(encoding="utf-8")
        assert "import { init as initPage } from './page.js';" in entry
        assert "initPageModules('settings', [" in entry

    def test_entry_logs_a_rejected_init(self, tmp_path: Path) -> None:
        """init() is async, so initPageModules()'s try/catch never sees its rejection: the entry must catch and log
        it, leaving no unhandled rejection. Runs the real index.js and core initPageModules() against a page.js whose
        init rejects."""
        if shutil.which("node") is None:
            pytest.skip("node is required to run the settings entry")
        (tmp_path / "package.json").write_text('{"type": "module"}', encoding="utf-8")
        (tmp_path / "index.js").write_text((_PAGE_JS / "index.js").read_text(encoding="utf-8"), encoding="utf-8")
        (tmp_path / "page.js").write_text(
            "export async function init() { throw new Error('boom'); }\n", encoding="utf-8"
        )
        core_page = _PAGE_JS.parents[1] / "core" / "page.js"
        (tmp_path / "run.js").write_text(
            "import fs from 'node:fs';\n"
            f"const src = fs.readFileSync({json.dumps(str(core_page))}, 'utf8');\n"
            "const start = src.indexOf('function initPageModules(');\n"
            "globalThis.initPageModules = (0, eval)('(' + src.slice(start, src.indexOf('\\n}\\n', start) + 2) + ')');\n"
            "const logged = [];\n"
            "console.error = (msg, err) => logged.push([msg, err && err.message]);\n"
            "let unhandled = false;\n"
            "process.on('unhandledRejection', () => { unhandled = true; });\n"
            "await import('./index.js');\n"
            "await new Promise((resolve) => setTimeout(resolve, 50));\n"
            "process.stdout.write(JSON.stringify({ logged, unhandled }));\n",
            encoding="utf-8",
        )
        proc = subprocess.run(
            ["node", str(tmp_path / "run.js")], capture_output=True, text=True, timeout=30, check=False
        )
        assert proc.returncode == 0, proc.stderr
        assert json.loads(proc.stdout) == {"logged": [["settings page: init failed", "boom"]], "unhandled": False}


class TestAnchors:
    def test_a_hash_opens_a_section_or_the_section_holding_a_group(self, page_source: str) -> None:
        body = _function_body(page_source, "function route() {")
        assert "state.sectionById(hash)" in body
        assert "state.sectionForGroup(" in body
        assert "scrollToEl($('group-' + gid))" in body
        assert "window.addEventListener('hashchange', route)" in page_source


class TestModelsView:
    """The Models view, "Which model runs where", opens at #models, first in Models and agents (#1463)."""

    async def test_sits_first_in_models_and_agents(self, settings_html: str) -> None:
        section = settings_html[settings_html.index('id="section-models-and-agents"') :]
        section = section[: section.index("</section>")]
        assert section.index('id="group-models"') < section.index('id="group-llm"')
        assert 'data-part="models-view"' in section
        assert 'href="#models"' in section

    async def test_the_section_list_links_to_it(self, settings_html: str) -> None:
        nav = settings_html[settings_html.index('data-section-sub="models-and-agents"') :]
        assert nav.index('data-group-link="models"') < nav.index('data-group-link="llm"')

    def test_a_hash_naming_a_view_opens_the_section_holding_it(self, page_source: str) -> None:
        assert "const view = $('group-' + hash);" in page_source
        assert "view.closest('[data-section]')" in page_source

    def test_the_page_loads_the_view_when_its_section_opens(self, page_source: str) -> None:
        assert "import * as models from './models.js';" in page_source
        assert '[data-part="models-view"]' in page_source

    def test_the_routing_row_links_to_the_view(self, rows_source: str) -> None:
        assert "s.key === 'llm.routing'" in rows_source
        assert 'href="#models"' in rows_source


class TestModelsViewWrites:
    """A write the page cannot confirm is not reported as saved, and a typed fallback ID is not lost (#1463)."""

    @pytest.fixture
    def models_source(self) -> str:
        path = Path(__file__).resolve().parent.parent / "sova/dashboard/static/js/pages/settings/models.js"
        return path.read_text(encoding="utf-8")

    def test_an_unreadable_success_response_is_not_a_saved_write(self, models_source: str) -> None:
        body = _function_body(models_source, "async function post(path, body) {")
        assert "res.json().catch(() => null)" in body
        assert "unconfirmed" in body
        assert "scheduleRefresh()" in body

    def test_a_typed_fallback_id_is_cleared_only_after_its_save_is_stored(self, models_source: str) -> None:
        body = _function_body(models_source, "function addCustomFallback(key, value) {")
        assert "if (stored && input" in body
        assert "input.value = ''" in body
        assert "input.value = '';\n      changeList" not in models_source
        assert "t.value = '';\n    changeList" not in models_source


class TestEditability:
    def test_only_opted_in_objects_are_editable(self, rows_source: str) -> None:
        """Lists get the text box every other plain value gets; an object does only when its registry entry opts
        in (``json_editable``, edited as JSON text that update_config() parses), else it is a read-only table."""
        body = _function_body(rows_source, "export function controlHtml(s) {")
        assert "if (s.value_type === 'object' && !s.json_editable) return objectControl(s);" in body
        assert "'list'" not in body
        assert body.rstrip().endswith("return textControl(s);")

    def test_list_rows_get_a_format_hint(self, rows_source: str) -> None:
        assert "const LIST_HINT = " in rows_source
        assert "list ? LIST_HINT" in _function_body(rows_source, "function textControl(s) {")


class TestRegistryCoverage:
    def test_list_settings_exist_to_justify_the_gate(self) -> None:
        """If this ever hits zero the gate test above is vacuous."""
        list_keys = [m.key for m in _REGISTRY if m.value_type == "list"]
        assert len(list_keys) > 10
        assert "awareness.providers" in list_keys

    def test_no_registry_description_points_at_sova_toml(self) -> None:
        """sova.toml no longer exists; a description naming it sends users nowhere."""
        offenders = [m.key for m in _REGISTRY if "sova.toml" in m.description]
        assert offenders == [], f"settings descriptions still reference sova.toml: {offenders}"


class TestFallbackOrderControls:
    """agent.fallback_models is an ordered chain; the editor must let it be reordered (#1036)."""

    def test_rows_offer_up_down_and_remove(self, rows_source: str) -> None:
        body = _function_body(rows_source, "function renderFallbackOrder(row) {")
        for act in ('data-act="order-up"', 'data-act="order-down"', 'data-act="order-remove"'):
            assert act in body

    def test_reorder_rewrites_the_text_box_that_gets_saved(self, rows_source: str) -> None:
        """The text box stays the single source of truth for what Save sends."""
        body = _function_body(rows_source, "function changeOrder(row, act, index) {")
        assert "const parts = parseList(input.value);" in body
        assert (
            "input.value = parts.some((p) => p.indexOf(',') !== -1) ? JSON.stringify(parts) : parts.join(', ');" in body
        )

    def test_order_list_rerenders_on_manual_typing(self, rows_source: str) -> None:
        body = _function_body(rows_source, "export function handleInput(target) {")
        assert "renderFallbackOrder(row)" in body

    def test_saved_list_preserves_order(self) -> None:
        from sova.dashboard.services.settings_service import _cast_list

        assert _cast_list("claude-sonnet-5, claude-haiku-4-5, gpt-oss-120b") == [
            "claude-sonnet-5",
            "claude-haiku-4-5",
            "gpt-oss-120b",
        ]
        assert _cast_list('["b", "a"]') == ["b", "a"]


# Module-level rather than a class-scoped fixture method in each class:
# pytest 9.1 deprecates a class-scoped fixture defined as an instance method.
@pytest.fixture(scope="module")
def agents_source() -> str:
    return agents_page_source()


class TestLaunchModalLlmOverride:
    """The launch modal's per-run "Internal LLM model" control (#1036)."""

    def test_labelled_as_this_run_only(self, agents_source: str) -> None:
        assert "Internal LLM model (this run only)" in agents_source

    def test_sourced_from_llm_layer_discovery(self, agents_source: str) -> None:
        assert "/models/available?layer=llm" in agents_source

    def test_defaults_to_no_override_never_a_suggestion(self, agents_source: str) -> None:
        start = agents_source.index("function _prepareLlmOverrideSelect(")
        body = agents_source[start : agents_source.index("\n}\n", start)]
        assert "sel.value = ''" in body
        assert "suggested_model" not in body

    def test_roles_mirror_the_server_side_set(self, agents_source: str) -> None:
        from sova.runs.lifecycle import LLM_MODEL_OVERRIDE_ROLES

        match = re.search(r"var _LLM_OVERRIDE_ROLES = \{([^}]*)\};", agents_source)
        assert match, "_LLM_OVERRIDE_ROLES not found in the Agents page source"
        client_roles = set(re.findall(r"(\w+): true", match.group(1)))
        assert client_roles == set(LLM_MODEL_OVERRIDE_ROLES)

    def test_disabled_control_is_never_submitted(self, agents_source: str) -> None:
        start = agents_source.index("function confirmLaunch(")
        body = agents_source[start : agents_source.index("\n}\n", start)]
        assert "llmSel.disabled ? null" in body


class TestRuntimeModelSelectors:
    """The runtime-layer model selectors (#1039): settings row plus launch modal.

    Both live in JavaScript, so these are source-level drift guards in the same
    spirit as TestLaunchModalLlmOverride above.
    """

    @staticmethod
    def _runtime_select_body(agents_source: str) -> str:
        start = agents_source.index("function _prepareRuntimeModelSelect(")
        return agents_source[start : agents_source.index("\n}\n", start)]

    def test_registered_as_a_runtime_layer_enumerable_setting(self) -> None:
        meta = next(m for m in _REGISTRY if m.key == "roles.developer_runtime_model")
        assert meta.options_source == "runtime"
        assert not any(m.key == "agent.runtime_model" for m in _REGISTRY)

    def test_launch_modal_sources_the_runtime_layer(self, agents_source: str) -> None:
        assert "/models/available?layer=runtime" in self._runtime_select_body(agents_source)

    def test_launch_modal_defaults_to_no_override_when_suggestion_is_not_in_catalog(self, agents_source: str) -> None:
        """The suggestion is a layer-2 routing alias ("sonnet"), rarely a member
        of the runtime's catalog. Without an explicit no-override entry the
        browser silently selects the catalog's first model and launches that."""
        body = self._runtime_select_body(agents_source)
        assert "no override" in body
        fallback = "if (!appendModelOptgroups(sel, groupModelsByFamily(data.models), suggestedModel))"
        assert fallback + " sel.value = ''" in body

    def test_launch_modal_hides_on_reported_capability_not_a_runtime_name(self, agents_source: str) -> None:
        body = self._runtime_select_body(agents_source)
        assert "data.honours_model_override === false" in body
        assert "'codex'" not in body

    def test_settings_row_hidden_for_runtimes_that_drop_the_override(self, state_source: str) -> None:
        assert "if (NO_MODEL_CHOICE_RUNTIMES[runtime]) hidden.add('roles.developer_runtime_model');" in _function_body(
            state_source, "export function hiddenKeys() {"
        )

    def test_settings_runtime_set_mirrors_honours_model_override(self, state_source: str) -> None:
        """A new runtime that ignores the model override must not keep showing a
        selector whose value it will drop."""
        from sova.ipc.runtime import _RUNTIMES, create_runtime

        match = re.search(r"const NO_MODEL_CHOICE_RUNTIMES = \{([^}]*)\};", state_source)
        assert match, "NO_MODEL_CHOICE_RUNTIMES not found in static/js/pages/settings/state.js"
        client_set = set(re.findall(r"([\w-]+): true", match.group(1)))
        server_set = {name for name in _RUNTIMES if not create_runtime(name).honours_model_override}
        assert client_set == server_set

    def test_pin_roles_mirror_the_server_side_set(self, agents_source: str) -> None:
        from sova.runs.lifecycle import RUNTIME_MODEL_PIN_ROLES

        match = re.search(r"var _RUNTIME_MODEL_PIN_ROLES = \{([^}]*)\};", agents_source)
        assert match, "_RUNTIME_MODEL_PIN_ROLES not found in the Agents page source"
        assert set(re.findall(r"(\w+): true", match.group(1))) == set(RUNTIME_MODEL_PIN_ROLES)

    def test_pin_mode_never_preselects_the_suggestion(self, agents_source: str) -> None:
        """A preselected pin would override per-step routing on a plain Launch click."""
        assert "if (mode === 'pin') suggestedModel = undefined;" in self._runtime_select_body(agents_source)

    def test_roles_that_ignore_the_choice_get_no_selector(self, agents_source: str) -> None:
        body = self._runtime_select_body(agents_source)
        assert "if (mode === 'ignored') {" in body

    def test_auto_launch_sends_the_suggestion_only_for_non_direct_roles(self, agents_source: str) -> None:
        assert "var autoModel = _runtimeModelMode(role) === 'spawn' ? data.suggested_model : null;" in agents_source


class TestLoadFailures:
    """A failure while building the page or a widget is shown and retried, never left as "Loading..." forever."""

    def test_an_init_failure_is_shown_in_the_error_box_not_only_the_console(self, page_source: str) -> None:
        body = _function_body(page_source, "export async function init() {")
        assert "await start();" in body
        assert "console.error(" in body
        assert "showLoadError(" in body
        assert "settings-subtitle" in body

    def test_an_invalid_configuration_keeps_its_fix_hint(self, page_source: str) -> None:
        body = _function_body(page_source, "function showLoadError(detail, title) {")
        assert "'Invalid configuration:'" in body
        assert "sova config set" in body

    def test_every_widget_loader_marks_a_failed_load_so_it_is_tried_again(self, widgets_source: str) -> None:
        for loader in ("loadInstallationStatus", "loadHealthChecks", "loadCapacity"):
            start = widgets_source.index(f"async function {loader}(el)")
            body = widgets_source[start : widgets_source.index("\n}\n", start)]
            assert "el.dataset.widgetFailed = '1'" in body, loader
        cost = widgets_source[widgets_source.index("async function loadCostProjection(el)") :]
        assert "owner.dataset.widgetFailed = '1'" in cost[: cost.index("\n}\n")]

    def test_a_loader_that_throws_does_not_skip_the_other_widgets(self, widgets_source: str) -> None:
        body = _function_body(widgets_source, "export function loadWidgets(root) {")
        assert "Promise.resolve().then(() => load(el)).catch(" in body
        assert "delete el.dataset.widgetLoaded" in body


_DASHBOARD = Path(__file__).resolve().parents[1] / "sova" / "dashboard"


class TestRemovedSurfaces:
    def test_no_template_or_script_reads_the_removed_memory_count(self) -> None:
        offenders = [
            str(path.relative_to(_DASHBOARD))
            for root in (_DASHBOARD / "templates", _DASHBOARD / "static")
            for path in root.rglob("*")
            if path.suffix in {".html", ".js"} and not path.name.endswith(".min.js")
            for text in [path.read_text(encoding="utf-8")]
            if "memory_count" in text or "memory-count" in text
        ]
        assert offenders == []

    def test_every_literal_element_id_the_settings_scripts_read_exists_in_the_page(self) -> None:
        """A getElementById('x') for an id the page never renders would throw on the null it returns."""
        scripts = "\n".join(path.read_text(encoding="utf-8") for path in sorted(_PAGE_JS.glob("*.js")))
        template = (_DASHBOARD / "templates" / "settings.html").read_text(encoding="utf-8")
        ids = set(re.findall(r"(?:getElementById|\$)\('([A-Za-z0-9_-]+)'\)", scripts))
        declared = set(re.findall(r"""id=\\?["']([A-Za-z0-9_-]+)\\?["']""", template + scripts))
        declared |= set(re.findall(r"\.id = '([A-Za-z0-9_-]+)'", scripts))
        assert ids, "no literal element ids found: the pattern no longer matches the scripts"
        assert sorted(ids - declared) == []

    def test_the_settings_page_has_no_persona_list(self, widgets_source: str) -> None:
        template = (_DASHBOARD / "templates" / "settings.html").read_text(encoding="utf-8")
        for source in (template, widgets_source):
            assert "persona-list" not in source
            assert "renderPersona" not in source
            assert "/settings/personas" not in source

    def test_the_project_group_shows_the_detected_stack(self, widgets_source: str) -> None:
        body = _function_body(widgets_source, "async function loadDetectedStack(el) {")
        assert "apiUrl('/settings/detected-stack')" in body
        assert "failed(el, " in body
        assert "'detected-stack': loadDetectedStack," in widgets_source
