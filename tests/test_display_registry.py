"""The display registry (#1279): `sova/work/display.py` is the one label and colour token for every value a page shows.

Checks that each table covers the enum it describes, that every token is one the client can draw, that `base.html`
emits the registry once as `window.SOVA_DISPLAY`, that the client reader falls back to the value in gray, and that no
retired per-page map comes back in a template or a script. The JS half runs under `node` (a missing `node` skips
locally and fails under CI, as in the other dashboard script tests).
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
from pathlib import Path
from typing import Any

import pytest
from httpx import AsyncClient

from sova.adapters.base import TaskState
from sova.adapters.priority import Priority
from sova.core.state import LifecyclePhase, PhaseStatus, TaskStatus
from sova.core.steps import STEP_REGISTRY
from sova.db.models import OversightRunStatus
from sova.llm.complexity import ComplexityTier
from sova.supervisor.suitability import SuitabilityMode
from sova.work import display
from sova.work.display import COLOR_TOKENS, Display, display_payload
from sova.work.state import HistoryState, WorkItemState, WorkStage
from tests.conftest import DASHBOARD_DIR
from tests.core_js import core_js_source, require_node

_STATIC = DASHBOARD_DIR / "static"
_TEMPLATES = DASHBOARD_DIR / "templates"
_CORE_JS = core_js_source()

# The per-page maps the registry replaced. None may be declared or read again in a template or a script: a value's
# label and colour come from window.SOVA_DISPLAY (or the row's state_label/state_color), never a table of its own.
RETIRED_NAMES: tuple[str, ...] = (
    "STATUS_BADGE_CLASSES",
    "_RUN_STATUS_CLASSES",
    "SPEC_STATUS_CONFIG",
    "specStatusConfig",
    "GRAPH_MODE_BADGES",
    "DRAWER_MODE_BADGES",
    "issueTypeStyles",
    "actionStyles",
    "actionLabels",
    "SPEC_COMPLEXITY_COLORS",
    "specComplexityColor",
    "_COMPLEXITY_COLORS",
    "_COMPLEXITY_DEFAULT",
    "complexityColor",
    "PHASE_LABELS",
    "PHASE_STATUS_COLORS",
    "phaseStatusColors",
    "STATUS_COLORS",
    "STEP_LABELS",
    "STEP_STATUS_COLORS",
    "_WAITING_COLOR",
    "SOVA_PRIORITIES",
    "SOVA_RUN_ACTIONS",
    "priorities_json",
    "run_actions_json",
    "_RUN_ACTION_CLASSES",
    "runActionColors",
    "PRIORITY_CONFIG",
    "_priorityDisplayNameMap",
    "_priorityIconMap",
    "stateGroupLabels",
    "STATUS_META",
)


def _values(enum: type) -> set[str]:
    return {member.value for member in enum}


def _tables() -> dict[str, dict[str, Display]]:
    return {
        name: table
        for name, table in vars(display).items()
        if name.isupper() and isinstance(table, dict) and table and isinstance(next(iter(table.values())), Display)
    }


class TestTablesCoverTheirValues:
    def test_work_item_states(self) -> None:
        assert set(display.WORK_ITEM_STATES) == _values(WorkItemState)

    def test_task_only_states_are_the_task_states_work_item_state_lacks(self) -> None:
        assert set(display.TASK_ONLY_STATES) == _values(TaskState) - _values(WorkItemState)

    def test_stages_and_history_states(self) -> None:
        assert set(display.WORK_STAGES) == _values(WorkStage)
        assert set(display.HISTORY_STATES) == _values(HistoryState)

    def test_run_statuses_cover_every_task_status(self) -> None:
        assert _values(TaskStatus) | _values(OversightRunStatus) <= set(display.RUN_STATUSES)

    def test_every_pipeline_step(self) -> None:
        assert set(display.STEPS) == set(STEP_REGISTRY)

    def test_lifecycle_phases_and_their_statuses(self) -> None:
        assert _values(LifecyclePhase) <= set(display.LIFECYCLE_PHASES)
        assert set(display.PHASE_STATUSES) == _values(PhaseStatus)

    def test_complexity_tiers_and_unknown(self) -> None:
        assert set(display.COMPLEXITIES) == _values(ComplexityTier) | {"unknown"}

    def test_spec_statuses(self) -> None:
        assert set(display.SPEC_STATUSES) == {"draft", "approved", "rejected", "missing"}

    def test_suitability_modes_each_with_a_node_tag(self) -> None:
        assert set(display.SUITABILITY_MODES) == _values(SuitabilityMode)
        assert all(entry.tag for entry in display.SUITABILITY_MODES.values())

    def test_every_spec_status_has_its_card_tag(self) -> None:
        assert all(entry.tag for entry in display.SPEC_STATUSES.values())

    def test_priorities_in_rank_order(self) -> None:
        assert list(display.PRIORITIES) == [p.value for p in sorted(Priority, key=lambda p: p.rank)]

    def test_sync_statuses_are_exactly_the_ones_the_settings_service_emits(self) -> None:
        """Every status `_build_category_diffs()` hands `_add()`, directly or through its `status` variable: a new one
        with no entry would render gray, and an entry the service never emits is dead."""
        tree = ast.parse((DASHBOARD_DIR / "services" / "settings_service.py").read_text(encoding="utf-8"))
        builder = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "_build_category_diffs"
        )
        emitted: set[str] = set()
        for node in ast.walk(builder):
            values: list[ast.AST] = []
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "_add":
                values = [node.args[1]]
            elif isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "status" for t in node.targets
            ):
                values = [node.value]
            for value in values:
                emitted |= {
                    c.value for c in ast.walk(value) if isinstance(c, ast.Constant) and isinstance(c.value, str)
                }
        assert emitted == set(display.SYNC_STATUSES)

    def test_every_step_status_the_bar_colours_has_an_entry(self) -> None:
        """The statuses the step bar coloured before the registry (STEP_STATUS_COLORS): one missing would render as an
        empty segment. running and in_progress are also the two the bar pulses."""
        old_bar = {"done", "passed", "failed", "error", "gate_failed", "running", "in_progress", "skipped"}
        assert old_bar <= set(display.STEP_STATUSES)

    def test_pr_only_states_never_shadow_a_shared_state(self) -> None:
        """A PR-only entry overriding a WorkItemState-backed one would make a PR row and its task card disagree."""
        from sova.work.state import _PR_STATE_WORK_ITEM

        assert set(display.PR_ONLY_STATES).isdisjoint(_PR_STATE_WORK_ITEM)
        assert set(display.PR_ONLY_STATES).isdisjoint(display.WORK_ITEM_STATES)


class TestTokens:
    def test_every_entry_uses_a_registered_token(self) -> None:
        tables = _tables()
        assert len(tables) >= 12, sorted(tables)
        for name, table in tables.items():
            for value, entry in table.items():
                assert entry.color in COLOR_TOKENS, (name, value, entry.color)
                assert entry.label, (name, value)

    def test_every_client_token_table_covers_exactly_the_registry_tokens(self) -> None:
        badge = re.search(r"var STATE_BADGE_CLASSES = \{(.*?)\n\};", _CORE_JS, re.DOTALL)
        forms = re.search(r"var TOKEN_CLASSES = \{(.*?)\n\};", _CORE_JS, re.DOTALL)
        hexes = re.search(r"var _STATE_HEX_KEYS = \{(.*?)\n\};", _CORE_JS, re.DOTALL)
        macro = re.search(
            r"\{%- set color_classes = \{(.*?)\} -%\}", (_TEMPLATES / "_components.html").read_text(), re.DOTALL
        )
        assert badge
        assert forms
        assert hexes
        assert macro
        assert set(re.findall(r"^\s*'([\w-]+)':", badge.group(1), re.MULTILINE)) == COLOR_TOKENS
        assert set(re.findall(r"^\s*'([\w-]+)':", forms.group(1), re.MULTILINE)) == COLOR_TOKENS
        assert set(re.findall(r"'([\w-]+)':\s*'\w+'", hexes.group(1))) == COLOR_TOKENS
        assert set(re.findall(r'^\s*"([\w-]+)":', macro.group(1), re.MULTILINE)) == COLOR_TOKENS

    def test_every_token_resolves_to_a_colour(self) -> None:
        """A token name in every table is not enough: its hex key and its Tailwind variable must exist too, or the
        token draws as undefined (a graph dot) or transparent (a badge reading an undeclared --ctp-*-rgb)."""
        hexes = re.search(r"var _STATE_HEX_KEYS = \{(.*?)\n\};", _CORE_JS, re.DOTALL)
        fallback = re.search(r"var _SOVA_COLOR_FALLBACK = \{(.*?)\n\};", _CORE_JS, re.DOTALL)
        assert hexes
        assert fallback
        hex_keys = set(re.findall(r"'[\w-]+':\s*'(\w+)'", hexes.group(1)))
        assert hex_keys <= set(re.findall(r"(\w+):\s*'#", fallback.group(1)))

        tailwind = (Path(__file__).resolve().parents[1] / "tailwind.config.js").read_text(encoding="utf-8")
        declared = set(
            re.findall(r"^\s*(--ctp-[\w-]+-rgb):", (_STATIC / "style.css").read_text(encoding="utf-8"), re.M)
        )
        referenced = set(re.findall(r"var\((--ctp-[\w-]+-rgb)\)", tailwind))
        assert "--ctp-pink-rgb" in referenced, "the premise: the Address review token reads its own variable"
        assert referenced <= declared, sorted(referenced - declared)

    def test_every_accent_class_a_token_names_is_in_the_built_css(self) -> None:
        """The prebuilt tailwind.min.css is checked in and not built by CI: a class the tables name that the last
        `make css` never saw (a new token such as pink) draws nothing, and every test over the names still passes."""
        tables = [
            re.search(rf"var {name} = \{{(.*?)\n\}};", _CORE_JS, re.DOTALL)
            for name in ("STATE_BADGE_CLASSES", "TOKEN_CLASSES")
        ]
        macro = re.search(
            r"\{%- set color_classes = \{(.*?)\} -%\}", (_TEMPLATES / "_components.html").read_text(), re.DOTALL
        )
        assert macro
        assert all(tables)
        text = " ".join([t.group(1) for t in tables if t] + [macro.group(1)])
        classes = {c for c in re.findall(r"[\w:/.-]+", text) if "accent-" in c}
        assert "bg-accent-pink/20" in classes, "the premise: the pink token's badge class is among those read"
        built = (_STATIC / "tailwind.min.css").read_text(encoding="utf-8")
        missing = sorted(c for c in classes if "." + c.replace("/", "\\/").replace(":", "\\:") not in built)
        assert not missing, missing


# Labels drawn in more than one colour across the tables, each a different value on a different scale; any other label
# shared by two tables must share its colour, so a new table cannot quietly recolour a word another page already shows.
# The state tables (work item, tracker, stage, history) are settled by #1210, so aligning one of these means changing a
# colour decision outside this registry move: each is listed for that decision, not endorsed.
LABEL_COLOUR_EXCEPTIONS: dict[str, str] = {
    "blocked": "suitability mode (yellow graph badge) and Work board column (gray-dim, a #1210 stage)",
    "done": "run status blue, step status green (a finished bar segment), work state green-strong (#1210)",
    "epic": "the top of the complexity ramp (red), an issue type and a suitability mode (purple)",
    "human only": "work state gray-dim (#1210) and suitability mode red (the supervisor graph's human marker)",
    "in progress": "run status green (every active run status is green), step status and work state blue",
    "in review": "tracker state green (#1210) and the Work board's review column purple (a stage)",
    "pending": "run status gray and phase status gray-dim: both neutral, one badge fill, text shade apart",
    "researched": "run status green (an active run status) and work state purple (#1210)",
    "running": "run status green, step status blue (the bar's active segment), Work board column yellow",
    "stopped": "run and phase status purple, run history state gray-dim (#1210)",
}


def test_a_label_shared_by_two_tables_has_one_colour() -> None:
    """LIFECYCLE_PHASES is left out: the lifecycle page colours a phase by its PHASE_STATUSES entry, not its own."""
    colours: dict[str, set[str]] = {}
    for name, table in _tables().items():
        if name == "LIFECYCLE_PHASES":
            continue
        for entry in table.values():
            colours.setdefault(entry.label.lower(), set()).add(entry.color)
    clashing = {label for label, tokens in colours.items() if len(tokens) > 1}
    assert clashing == set(LABEL_COLOUR_EXCEPTIONS), "align the new clash, or list it with its reason"


class TestRunActions:
    def test_a_queue_action_that_is_a_kind_of_run_has_that_run_s_colour(self) -> None:
        shared = set(display.QUEUE_ACTIONS) & set(display.RUN_ACTIONS)
        assert shared == {"triage", "research", "develop", "review"}
        for key in shared:
            assert display.QUEUE_ACTIONS[key].color == display.RUN_ACTIONS[key].color, key

    def test_kinds_of_run_that_run_at_the_same_time_have_distinct_colours(self) -> None:
        concurrent = ["develop", "address-review", "review", "integrate", "research", "plan", "triage"]
        colours = [display.RUN_ACTIONS[key].color for key in concurrent]
        assert len(set(colours)) == len(concurrent), dict(zip(concurrent, colours, strict=True))

    def test_every_run_action_uses_a_registered_token(self) -> None:
        for action in display.RUN_ACTIONS.values():
            assert action.color in COLOR_TOKENS, action


class TestPayload:
    def test_the_payload_is_plain_json_of_the_tables(self) -> None:
        payload = display_payload()
        assert json.loads(json.dumps(payload)) == payload
        assert payload["complexities"]["simple"] == {"label": "Simple", "color": "teal"}
        assert payload["steps"]["develop"] == {"label": "Develop", "running": "Developing"}
        assert payload["steps"]["rearrange_commits"] == {"label": "Rearrange"}
        assert next(iter(payload["priorities"])) == "blocker"
        assert payload["priorities"]["high"] == {"label": "High", "color": "peach", "rank": 2, "icon": "high"}
        assert payload["suitability_modes"]["human"] == {"label": "Human Only", "color": "red", "tag": "HUMAN"}
        assert payload["run_actions"]["actions"]["research"]["color"] == "purple"

    # The dashboard client opens the per-project DB engine, so the rows are reset as in every other client test.
    @pytest.mark.usefixtures("reset_db_rows")
    async def test_base_html_emits_the_registry_once(self, client: AsyncClient) -> None:
        resp = await client.get("/work")
        assert resp.status_code == 200
        match = re.search(r"window\.SOVA_DISPLAY = (\{.*?\});\n", resp.text)
        assert match, "window.SOVA_DISPLAY is not emitted"
        assert json.loads(match.group(1)) == display_payload()
        assert resp.text.count("window.SOVA_DISPLAY =") == 1

    def test_a_label_cannot_close_the_script_element(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from sova.dashboard.display import display_json

        hostile = "</script><!-- & 'x' >"
        monkeypatch.setitem(display.ISSUE_TYPES, "Bug", Display(hostile, "red"))
        out = str(display_json())
        assert not set("<>&'") & set(out)
        assert json.loads(out)["issue_types"]["Bug"]["label"] == hostile

    def test_the_dashboard_module_is_the_registry_s_entry_point(self) -> None:
        """sova/dashboard/display.py names the registry for the dashboard: every table is the sova.work.display one."""
        from sova.dashboard import display as dashboard_display

        for name in dashboard_display.__all__:
            if name != "display_json":
                assert getattr(dashboard_display, name) is getattr(display, name), name
        assert set(_tables()) <= set(dashboard_display.__all__)


def _core_function(name: str) -> str:
    start = _CORE_JS.index(f"function {name}(")
    return _CORE_JS[start : _CORE_JS.index("\n}\n", start)] + "\n}\n"


def _core_var(name: str) -> str:
    """A top-level `var name = ...;`: a one-line value, or a table closed by `};` at column 0."""
    start = _CORE_JS.index(f"var {name} = ")
    line = _CORE_JS[start : _CORE_JS.index("\n", start)]
    if line.endswith(";"):
        return line + "\n"
    return _CORE_JS[start : _CORE_JS.index("\n};\n", start)] + "\n};\n"


def _node(
    expression: str, *, registry: dict | None, functions: tuple[str, ...] = (), variables: tuple[str, ...] = ()
) -> Any:
    """Evaluate a JS expression with the registry reader (plus the named core functions and variables) loaded."""
    require_node("node is required to run the display registry reader")
    prelude = "globalThis.window = globalThis;\n"
    if registry is not None:
        prelude += f"window.SOVA_DISPLAY = {json.dumps(registry)};\n"
    prelude += "".join(
        _core_var(n)
        for n in ("_SOVA_COLOR_FALLBACK", "STATE_BADGE_CLASSES", "TOKEN_CLASSES", "_STATE_HEX_KEYS", *variables)
    )
    prelude += "".join(
        _core_function(n) for n in ("sovaColor", "stateHex", "tokenClasses", "displayRow", "displayEntry", *functions)
    )
    script = f"{prelude}\nconsole.log(JSON.stringify({expression}));"
    proc = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=30, check=False)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


class TestClientReader:
    def test_a_registered_value_reads_its_entry(self) -> None:
        assert _node("displayEntry('complexities', 'epic')", registry=display_payload()) == {
            "label": "Epic",
            "color": "red",
        }

    def test_an_unregistered_value_or_a_page_without_the_registry_shows_the_value_in_gray(self) -> None:
        payload = display_payload()
        assert _node("displayEntry('complexities', 'huge')", registry=payload) == {"label": "huge", "color": "gray"}
        assert _node("displayEntry('nope', 'x')", registry=payload) == {"label": "x", "color": "gray"}
        assert _node("displayEntry('complexities', 'toString')", registry=payload)["color"] == "gray"
        assert _node("displayEntry('complexities', 'epic')", registry=None) == {"label": "epic", "color": "gray"}

    def test_token_classes_unknown_is_gray(self) -> None:
        got = _node(
            "[tokenClasses('teal').text, tokenClasses('nonsense').dot, tokenClasses('gray-dim').badge]", registry=None
        )
        assert got == ["text-accent-teal", "bg-gray-500", "bg-gray-600/30 text-gray-500"]

    def test_a_token_draws_one_fill_and_text_pair_whichever_helper_draws_it(self) -> None:
        """A token's soft fill and text are its badge pair, so a run status pill (statusBadge, the badge form) and a
        status badge drawn from bg and text (renderStatusBadge) agree, gray included."""
        got = _node(
            "Object.keys(TOKEN_CLASSES).filter((t) => tokenClasses(t).badge !== tokenClasses(t).bg + ' '"
            " + tokenClasses(t).text)",
            registry=None,
        )
        assert got == []


_RUN_STATUS_FUNCTIONS = (
    "runStatusColors",
    "runStatusLabel",
    "_humanizeName",
    "_waitingColors",
    "_getBadgeColors",
    "statusDot",
)
_RUN_STATUS_VARIABLES = ("_STATUS_TERMINAL", "_WAITING_STEPS")


class TestRunStatusBadge:
    def _run(self, expression: str, registry: dict | None = None) -> Any:
        return _node(
            expression,
            registry=display_payload() if registry is None else registry,
            functions=_RUN_STATUS_FUNCTIONS,
            variables=_RUN_STATUS_VARIABLES,
        )

    def test_each_status_draws_its_registry_token(self) -> None:
        got = self._run(
            "['done', 'running', 'researched', 'pr_created', 'awaiting_approval', 'failed', 'paused',"
            " 'ci_monitoring', 'pending', 'mystery']"
            ".map((s) => [runStatusColors(s).dot, runStatusColors(s).text, runStatusColors(s).bg])"
        )
        assert got == [
            ["bg-accent", "text-accent", "bg-accent/20"],
            ["bg-accent-green", "text-accent-green", "bg-accent-green/20"],
            # A transitional status is green like running, never the blue of done.
            ["bg-accent-green", "text-accent-green", "bg-accent-green/20"],
            ["bg-accent-green", "text-accent-green", "bg-accent-green/20"],
            ["bg-accent-peach", "text-accent-peach", "bg-accent-peach/20"],
            ["bg-accent-red", "text-accent-red", "bg-accent-red/20"],
            ["bg-accent-purple", "text-accent-purple", "bg-accent-purple/20"],
            ["bg-accent-peach", "text-accent-peach", "bg-accent-peach/20"],
            ["bg-gray-500", "text-gray-400", "bg-gray-600/30"],
            ["bg-gray-500", "text-gray-400", "bg-gray-600/30"],
        ]

    def test_a_running_run_waiting_on_a_step_is_peach_and_a_finished_one_keeps_its_own_colour(self) -> None:
        got = self._run("[_getBadgeColors('running', 'monitor_ci').dot, _getBadgeColors('done', 'monitor_ci').dot]")
        assert got == ["bg-accent-peach", "bg-accent"]

    def test_waiting_has_its_own_entry_so_recolouring_ci_monitoring_leaves_it_alone(self) -> None:
        payload = display_payload()
        payload["run_statuses"]["ci_monitoring"] = {"label": "CI monitoring", "color": "blue"}
        got = self._run("_getBadgeColors('running', 'wait_for_external_reviews').dot", registry=payload)
        assert got == "bg-accent-peach"

    def test_a_status_pill_outside_the_task_statuses_keeps_its_colour(self) -> None:
        """statusBadge() takes no per-caller map: an oversight cycle's error is red from the registry itself."""
        got = _node(
            "[statusBadge('error'), statusBadge('<b>')]",
            registry=display_payload(),
            functions=(*_RUN_STATUS_FUNCTIONS, "statusBadge", "escapeHtml"),
            variables=_RUN_STATUS_VARIABLES,
        )
        assert got == [
            '<span class="text-xs px-2 py-0.5 rounded bg-accent-red/20 text-accent-red">Error</span>',
            '<span class="text-xs px-2 py-0.5 rounded bg-gray-600/30 text-gray-400">&lt;b&gt;</span>',
        ]

    def test_status_badge_and_run_status_colours_agree_on_every_run_status(self) -> None:
        statuses = [*display.RUN_STATUSES, "mystery"]
        got = _node(
            f"{json.dumps(statuses)}.map((s) => [statusBadge(s).includes('rounded ' + runStatusColors(s).bg + ' '"
            " + runStatusColors(s).text + '\"'), s])",
            registry=display_payload(),
            functions=(*_RUN_STATUS_FUNCTIONS, "statusBadge", "escapeHtml"),
            variables=_RUN_STATUS_VARIABLES,
        )
        assert [s for ok, s in got if not ok] == []

    def test_terminal_labels_come_from_the_registry_and_fall_back_to_the_humanized_status(self) -> None:
        expression = "['awaiting_approval', 'done', 'not_registered'].map(runStatusLabel)"
        assert self._run(expression) == ["Awaiting approval", "Done", "Not registered"]
        assert self._run(expression, registry={}) == ["Awaiting approval", "Done", "Not registered"]

    def test_an_active_status_dot_pulses(self) -> None:
        assert self._run("[statusDot('running'), statusDot('done')]") == ["bg-accent-green animate-pulse", "bg-accent"]


class TestPriorityReader:
    def test_icon_name_colour_and_rank_read_the_registry_and_an_unknown_level_reads_undefined(self) -> None:
        got = _node(
            "[priorityIconUrl(' High '), priorityDisplayName('blocker'), priorityColorToken('critical'),"
            " priorityColorToken(null), priorityColorToken('bogus'), priorityIconUrl('bogus'),"
            " priorityDisplayName('bogus'), _priorityRankMap().low]",
            registry=display_payload(),
            functions=(
                "_priorityRankMap",
                "_priorityKey",
                "priorityIconUrl",
                "priorityDisplayName",
                "priorityColorToken",
            ),
            variables=("_priorityRanks",),
        )
        assert got == [
            "/static/priority/high.svg",
            "Blocker",
            "red",
            "gray-dim",
            None,
            "/static/priority/undefined.svg",
            "Undefined",
            Priority.LOW.rank,
        ]

    def test_the_graph_stripe_is_the_registry_token_and_none_for_an_unregistered_level(self) -> None:
        """No second fallback colour: no priority reads as the 'undefined' level's entry, a value that is no level
        draws no stripe (as before the registry), and so does a page without the registry."""
        helpers = _module_functions(_STATIC / "js" / "pages" / "supervisor" / "graph-model.js", "priorityColor")
        functions = ("_priorityKey", "priorityColorToken")
        expression = "[priorityColor('critical'), priorityColor(''), priorityColor('bogus')]"
        script = f"(() => {{ {helpers} return {expression}; }})()"
        got = _node(script, registry=display_payload(), functions=functions)
        assert got == ["#f38ba8", "#585b70", None]
        assert _node(script, registry=None, functions=functions) == [None, None, None]


class TestStepBar:
    def test_a_step_status_fills_its_segment_with_its_token_and_an_unregistered_one_stays_empty(self) -> None:
        got = _node(
            "['done', 'gate_failed', 'running', 'skipped', 'pending'].map(_stepStatusFill)",
            registry=display_payload(),
            functions=("_stepStatusFill",),
        )
        assert got == ["#a6e3a1", "#f9e2af", "#89b4fa", "#585b70", "var(--ctp-surface1)"]


def _module_functions(path: Path, *names: str) -> str:
    """Top-level function declarations (exported or not) of an ES module page script, as plain script text."""
    source = path.read_text(encoding="utf-8")
    out = []
    for name in names:
        match = re.search(rf"^(?:export )?(function {name}\()", source, re.MULTILINE)
        assert match, name
        out.append(source[match.start(1) : source.index("\n}\n", match.start(1))] + "\n}\n")
    return "".join(out)


class TestLifecyclePage:
    _PHASES = _STATIC / "js" / "pages" / "lifecycle" / "phases.js"

    def test_phase_names_and_status_colours_come_from_the_registry(self) -> None:
        helpers = _module_functions(self._PHASES, "phaseLabel", "phaseStatusLabel", "phaseStatusStyle")
        expression = (
            "[phaseLabel('post_pr'), phaseLabel('abandoned'), phaseStatusLabel('completed'),"
            " ['completed', 'active', 'failed', 'stopped', 'skipped', 'pending'].map((s) => {"
            " const c = phaseStatusStyle(s); return [c.dot, c.bg, c.text, c.ring]; })]"
        )
        got = _node(f"(() => {{ {helpers} return {expression}; }})()", registry=display_payload())
        assert got == [
            "Post-PR",
            "Abandoned",
            "Completed",
            [
                ["bg-accent-green", "bg-accent-green/20", "text-accent-green", "ring-accent-green/30"],
                ["bg-accent", "bg-accent/20", "text-accent", "ring-accent/30"],
                ["bg-accent-red", "bg-accent-red/20", "text-accent-red", "ring-accent-red/30"],
                ["bg-accent-purple", "bg-accent-purple/20", "text-accent-purple", "ring-accent-purple/30"],
                ["bg-gray-600", "bg-gray-600/30", "text-gray-500", "ring-gray-600/30"],
                ["bg-gray-600", "bg-gray-600/30", "text-gray-500", "ring-gray-600/30"],
            ],
        ]

    def test_the_page_builds_no_class_by_string_concatenation(self) -> None:
        """Tailwind only ships a class it finds whole in a source file, so `style.bg + '/20'` is never built."""
        source = self._PHASES.read_text(encoding="utf-8") + self._PHASES.with_name("lifecycle.js").read_text(
            encoding="utf-8"
        )
        assert "+ '/20" not in source


class TestQueuePage:
    def test_issue_type_and_action_badges_read_the_registry(self) -> None:
        helpers = _module_functions(
            _STATIC / "js" / "pages" / "queue" / "queue.js", "issueTypeBadge", "actionBadge", "specStatusBadge"
        )
        expression = (
            "[issueTypeBadge('Bug'), issueTypeBadge('Saga'), issueTypeBadge(''), specStatusBadge('approved'),"
            " specStatusBadge('missing'), specStatusBadge('mystery'),"
            " actionBadge('review_spec'), actionBadge('develop'), actionBadge('mystery')]"
        )
        badge = "function badgeHtml(label, opts) { return [label, opts.color]; }"
        got = _node(f"(() => {{ {badge} {helpers} return {expression}; }})()", registry=display_payload())
        assert got == [
            ["Bug", "red"],
            ["Saga", "gray"],
            "",
            ["Spec: Approved", "green"],
            ["No spec", "gray-dim"],
            ["mystery", "gray"],
            ["Review spec", "purple"],
            ["Develop", "blue"],
            ["mystery", "gray"],
        ]


class TestSupervisorDecisionsAndSettingsSync:
    def test_a_decision_entry_takes_its_action_tone_then_its_event_tone_then_gray(self) -> None:
        helpers = _module_functions(_STATIC / "js" / "pages" / "supervisor" / "decisions.js", "decisionTone")
        expression = (
            "[{action: 'error', event_type: 'decision'}, {action: 'throttled'}, {action: 'ok', event_type: 'decision'},"
            " {action: 'ok', event_type: 'activity'}].map(decisionTone)"
        )
        got = _node(f"(() => {{ {helpers} return {expression}; }})()", registry=display_payload())
        assert got == ["red", "yellow", "blue", "gray"]

    def test_the_settings_review_list_reads_its_status_badges_from_the_registry(self) -> None:
        source = (_STATIC / "js" / "pages" / "settings" / "widgets.js").read_text(encoding="utf-8")
        assert "displayEntry('sync_statuses', file.status)" in source
        assert "badgeClass" not in source


class TestSupervisorModes:
    def test_the_node_badge_takes_the_registry_tag_and_its_token(self) -> None:
        model = _STATIC / "js" / "pages" / "supervisor" / "graph-model.js"
        source = model.read_text(encoding="utf-8")
        start = source.index("const GRAPH_BADGE_MODES")
        consts = source[start : source.index(";\n", source.index("const GRAPH_MODE_BADGE_FONT_PX")) + 2]
        helpers = consts + _module_functions(model, "badgeWidth", "modeDisplay", "modeTag", "graphModeBadge")
        expression = (
            "[graphModeBadge('blocked'), graphModeBadge('unclassified'), graphModeBadge('human'),"
            " modeDisplay('human'), ['epic', 'human', 'interactive', 'mystery'].map(modeTag)]"
        )
        got = _node(f"(() => {{ {helpers} return {expression}; }})()", registry=display_payload())
        assert got == [
            {"label": "BLOCKED", "token": "yellow", "width": 44},
            {"label": "UNCLASSIFIED", "token": "gray", "width": 65},
            None,
            {"label": "Human Only", "color": "red", "tag": "HUMAN"},
            ["EPIC", "HUMAN", "INTERACTIVE", "MYSTERY"],
        ]

    def test_a_badge_is_sized_from_its_tag_so_a_longer_tag_still_fits(self) -> None:
        model = _STATIC / "js" / "pages" / "supervisor" / "graph-model.js"
        helpers = _module_functions(model, "badgeWidth")
        got = _node(
            f"(() => {{ {helpers} return [badgeWidth('HUMAN', 7), badgeWidth('HUMAN ONLY', 7)]; }})()", registry=None
        )
        assert got[1] > got[0]
        assert got[1] >= len("HUMAN ONLY") * 7 * 0.6
        source = (_STATIC / "js" / "pages" / "supervisor" / "graph.js").read_text(encoding="utf-8")
        assert not re.search(r"_(?:BADGE_W|BADGE_WIDTH) = \d", source), "a badge width is fixed, not sized from its tag"

    def test_every_legend_mode_pill_reads_the_registry(self) -> None:
        """No legend pill carries its own colour: each names its mode and renderStateLegend() styles it."""
        template = (_TEMPLATES / "supervisor.html").read_text(encoding="utf-8")
        pills = set(re.findall(r'data-mode-badge="(\w+)"', template))
        assert pills == {"human", "interactive", "blocked", "unclassified"}
        assert pills <= set(display.SUITABILITY_MODES)
        assert "--ctp-red" not in template
        assert "--ctp-peach" not in template

    def test_the_node_tags_are_not_hardcoded(self) -> None:
        source = (_STATIC / "js" / "pages" / "supervisor" / "graph.js").read_text(encoding="utf-8")
        assert not re.search(r"\.text\('(?:EPIC|HUMAN|INTERACTIVE)'\)", source)


def _client_sources() -> list[Path]:
    """Every first-party client script under static/ (static/app.js and static/js/ included; a vendored minified
    bundle such as d3.min.js is not ours to scan) and every template."""
    scripts = [p for p in sorted(_STATIC.rglob("*.js")) if not p.name.endswith(".min.js")]
    return [*scripts, *sorted(_TEMPLATES.rglob("*.html"))]


def test_the_retired_map_scan_covers_every_client_script() -> None:
    sources = set(_client_sources())
    assert _STATIC / "js" / "core" / "status.js" in sources
    assert _STATIC / "js" / "pages" / "queue" / "queue.js" in sources
    app_js = _STATIC / "app.js"
    assert not app_js.exists() or app_js in sources
    assert not any(p.name.endswith(".min.js") for p in sources)


@pytest.mark.parametrize("name", RETIRED_NAMES)
def test_a_retired_map_is_gone(name: str) -> None:
    pattern = re.compile(rf"\b{re.escape(name)}\b")
    hits = [
        str(p.relative_to(DASHBOARD_DIR)) for p in _client_sources() if pattern.search(p.read_text(encoding="utf-8"))
    ]
    assert not hits, f"{name} is back in {hits}: read the value's label and colour from window.SOVA_DISPLAY instead"


pytestmark = pytest.mark.usefixtures("migrated_db_from_template")
