"""The Work page's plan card, its reload when a planner run ends, and the launch dialog's goal field, under node.

The shipped modules run against a fake DOM and fetch, with their sibling modules stubbed.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

_AGENTS_JS = Path(__file__).parent.parent / "sova" / "dashboard" / "static" / "js" / "pages" / "agents"

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is a dev requirement for dashboard JS tests")

_STUBS = {
    "agents/actions.js": "export const actions = {};\n"
    "export function registerActions(map) { Object.assign(actions, map); }\n"
    'export function actionAttrs(name) { return ` data-action="${name}"`; }\n',
    "agents/log-viewer.js": "export function updateLogTabs() {}\nexport function _autoOpenLogsIfIdle() {}\n",
    "agents/live-status.js": "export async function checkInterrupted() {}\n",
    "work/board.js": "export async function loadBoard() {}\n",
}

_PRELUDE = r"""
import { pathToFileURL } from 'node:url';
const [modDir, inputJson] = process.argv.slice(2);
const input = JSON.parse(inputJson);
const nodes = new Map();
function node(id) {
  if (!nodes.has(id)) {
    const classes = new Set();
    nodes.set(id, {
      id, innerHTML: '', textContent: '', value: '', style: {}, disabled: false, children: [], classes,
      setAttribute() {}, removeAttribute() {}, appendChild(c) { this.children.push(c); },
      classList: {
        add: (...c) => c.forEach((x) => classes.add(x)), remove: (...c) => c.forEach((x) => classes.delete(x)),
        toggle(c, on) { if (on) classes.add(c); else classes.delete(c); },
      },
    });
  }
  return nodes.get(id);
}
// The card's checkboxes: new ones, ticked as drawn, each time its body is written.
let boxes = [], html = '';
Object.defineProperty(node('planner-plan-body'), 'innerHTML', {
  get: () => html,
  set(value) {
    html = value;
    boxes = [...value.matchAll(/<input type="checkbox"( checked)?[^>]* data-idx="(\d+)"/g)]
      .map(([, checked, index]) => ({ checked: !!checked, getAttribute: () => index }));
  },
});
node('planner-proposals').querySelectorAll = () => boxes;
const offered = () => boxes.map((b) => [Number(b.getAttribute('data-idx')), b.checked]);
globalThis.document = { getElementById: node, createElement: () => node(Symbol('new')), activeElement: null };
globalThis.window = {};
globalThis.apiUrl = (p) => p;
globalThis.pageUrl = (p) => p;
globalThis.liveElapsed = () => '5s';
const entities = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' };
globalThis.escapeHtml = (s) => String(s).replace(/[&<>"]/g, (c) => entities[c]);
globalThis.issueLink = (n) => '#' + n;
globalThis.prLink = (n) => 'PR #' + n;
globalThis.priorityIconUrl = () => '';
globalThis.formatRole = (r) => r;
globalThis.roleColor = () => ({ bg: '', text: '' });
globalThis.runStatusColors = () => ({ border: '' });
globalThis.renderStatusBadge = (s) => s;
globalThis.renderSectionError = (id, message) => { node(id).innerHTML = 'ERROR ' + message; };
globalThis.getErrorDetail = async (res) => (await res.json()).detail;
globalThis.showToast = () => {};
const reply = (status, body) => ({ ok: status < 400, status, json: async () => body, clone() { return this; } });
const load = (name) => import(pathToFileURL(`${modDir}/${name}`).href);
const settle = () => new Promise((r) => setTimeout(r, 20));
const out = {};
"""
_EPILOGUE = "\nconsole.log(JSON.stringify(out));\nprocess.exit(0);\n"


def _run(tmp_path: Path, scenario: str, data: object = None) -> dict:
    modules = tmp_path / "modules"
    for folder in ("agents", "work"):
        (modules / folder).mkdir(parents=True)
    for name, source in _STUBS.items():
        (modules / name).write_text(source, encoding="utf-8")
    for name in ("agent-cards.js", "plan-card.js", "launch-modal.js"):
        (modules / "agents" / name).write_text((_AGENTS_JS / name).read_text(encoding="utf-8"), encoding="utf-8")
    script = tmp_path / "runner.mjs"
    script.write_text(_PRELUDE + scenario + _EPILOGUE, encoding="utf-8")
    done = subprocess.run(
        ["node", str(script), str(modules), json.dumps(data)], capture_output=True, text=True, timeout=30, check=False
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


_X = "<img src=x onerror=alert(1)>"
_PLAN = {
    "run_id": 7,
    "started_at": "2026-12-30T10:00:00+00:00",
    "goal": f"goal {_X}",
    "summary": f"summary {_X}",
    "sova_track": [
        {"issue": 1, "title": f"one {_X}", "after": [], "reason": f"reason {_X}"},
        {
            "issue": 2,
            "title": "two",
            "after": [{"kind": "issue", "number": 1}, {"kind": "pr", "number": 40}],
            "reason": "r",
        },
    ],
    "operator_track": [],
    "waiting": [{"issue": 3, "title": "three", "reason": f"held {_X}"}],
    "corrections": [{"issue": 3, "rule": f"rule {_X}"}],
    "proposals": [
        {"title": f"new {_X}", "description": "d", "priority": "low", "rationale": f"why {_X}", "created_issue": ""},
        {"title": "made", "description": "d", "priority": "low", "rationale": "", "created_issue": "51"},
    ],
}

_CARD = r"""
globalThis.fetch = async () => reply(input.status, input.body);
const card = await load('agents/plan-card.js');
await card.loadPlan();
out.html = node('planner-plan-body').innerHTML;
out.hidden = node('planner-plan').classes.has('hidden');
"""


def test_the_card_shows_every_part_of_the_plan_with_its_text_escaped(tmp_path: Path) -> None:
    html = _run(tmp_path, _CARD, {"status": 200, "body": {"plan": _PLAN}})["html"]

    assert "<img src=x" not in html
    # Goal, summary, a title, two reasons, a correction, a proposal and its rationale.
    assert html.count("&lt;img src=x") == 8
    assert "Start now" in html
    assert "Start after</span> #1, PR #40" in html
    assert "SOVA corrected 1 thing" in html
    assert html.count('type="checkbox"') == 1, "a proposal that became an issue is not offered again"
    assert "created #51" in html
    assert "submit-planner-issues" in html

    unrecorded = {**_PLAN, "run_id": None}
    html = _run(tmp_path / "unrecorded", _CARD, {"status": 200, "body": {"plan": unrecorded}})["html"]
    assert "submit-planner-issues" not in html, "nothing could record what was created"
    assert "Run the planner again" in html


@pytest.mark.parametrize(
    ("status", "body", "hidden", "text"),
    [
        pytest.param(200, {"plan": None}, True, "", id="no-plan-yet"),
        pytest.param(
            500, {"detail": "cannot be read"}, False, "ERROR Could not load the plan: cannot be read", id="unreadable"
        ),
    ],
)
def test_no_plan_hides_the_card_and_an_unreadable_one_says_so(
    tmp_path: Path, status: int, body: dict, hidden: bool, text: str
) -> None:
    assert _run(tmp_path, _CARD, {"status": status, "body": body}) == {"html": text, "hidden": hidden}


def _with_proposals(*created: str, run_id: int = 7) -> dict:
    """A plan with one proposal per item, which became that issue ("" for none)."""
    proposal = {"title": "p", "description": "d", "priority": "low", "rationale": ""}
    return {**_PLAN, "run_id": run_id, "proposals": [{**proposal, "created_issue": number} for number in created]}


@pytest.mark.parametrize(
    ("reloaded", "offered", "redrawn"),
    [
        pytest.param(_with_proposals("", "", ""), [[0, True], [1, False], [2, True]], False, id="unchanged"),
        pytest.param(None, [[0, True], [1, False], [2, True]], False, id="a-failed-reload-keeps-the-card"),
        pytest.param(_with_proposals("51", "", ""), [[1, False], [2, True]], True, id="another-tab-created-one"),
        pytest.param(_with_proposals("", "", run_id=8), [[0, True], [1, True]], True, id="a-newer-run"),
    ],
)
def test_a_reload_keeps_what_the_operator_unticked(
    tmp_path: Path, reloaded: dict, offered: list, redrawn: bool
) -> None:
    """Every return to the tab loads the plan again."""
    out = _run(
        tmp_path,
        r"""
const plans = [...input];
globalThis.fetch = async () => {
  const plan = plans.shift();
  return plan ? reply(200, { plan }) : reply(500, { detail: 'down' });
};
const card = await load('agents/plan-card.js');
await card.loadPlan();
boxes[1].checked = false;
const before = boxes;
await card.loadPlan();
out.offered = offered();
out.redrawn = boxes !== before;
out.locked = node('planner-create').disabled;
plans.push(input[0]);
await card.loadPlan();
out.unlocked = !node('planner-create').disabled;
""",
        [_with_proposals("", "", ""), reloaded],
    )
    assert out == {"offered": offered, "redrawn": redrawn, "locked": reloaded is None, "unlocked": True}


@pytest.mark.parametrize(
    ("loads", "offered"),
    [
        pytest.param({"during": _with_proposals("", "", "")}, [[1, False]], id="answered-during-the-create"),
        pytest.param({"after": _with_proposals("", "", "")}, [[1, False]], id="answered-after-it"),
        pytest.param({"during": _with_proposals("", "", "52")}, [[1, False]], id="with-another-tabs-issue"),
        pytest.param({"during": _with_proposals("", run_id=8)}, [[0, True]], id="a-newer-runs-plan"),
    ],
)
def test_a_load_that_crosses_a_create_never_offers_the_created_issues_again(
    tmp_path: Path, loads: dict, offered: list
) -> None:
    """The load was answered from the plan as it was before the server recorded the new issues."""
    out = _run(
        tmp_path,
        r"""
const toasts = [];
globalThis.showToast = (message, kind) => toasts.push([kind, message]);
let answerPost, answerLoad;
globalThis.fetch = (url, opts) => opts
  ? new Promise((resolve) => { answerPost = resolve; })
  : new Promise((resolve) => { answerLoad = (plan) => resolve(reply(200, { plan })); });
const card = await load('agents/plan-card.js');
const stubs = await load('agents/actions.js');
card.init();
answerLoad(input.plan); await settle();
boxes[1].checked = false;
stubs.actions['submit-planner-issues']({ disabled: false });
card.loadPlan();
if (input.loads.during) { answerLoad(input.loads.during); await settle(); }
answerPost(reply(200, { created: [{ number: '51' }, { number: '52' }], recorded: true })); await settle();
if (input.loads.after) { answerLoad(input.loads.after); await settle(); }
out.offered = offered();
out.kinds = toasts.map(([kind]) => kind);
""",
        {"plan": _with_proposals("", "", ""), "loads": loads},
    )
    assert out == {"offered": offered, "kinds": ["success"]}


@pytest.mark.parametrize("partial", [False, True])
def test_created_issues_the_plan_could_not_record_are_named_and_stay_marked(tmp_path: Path, partial: bool) -> None:
    results = [{"ok": True, "number": "51"}, {"ok": False, "title": "p"}]
    if partial:
        answer = {"status": 502, "body": {"detail": {"message": "m", "results": results, "recorded": False}}}
    else:
        answer = {"status": 200, "body": {"created": [{"number": "51"}, {"number": "52"}], "recorded": False}}
    out = _run(
        tmp_path,
        r"""
const toasts = [];
globalThis.showToast = (message, kind) => toasts.push([kind, message]);
const fresh = () => JSON.parse(JSON.stringify(input.plan));
globalThis.fetch = async (url, opts) => (opts ? reply(input.status, input.body) : reply(200, { plan: fresh() }));
const card = await load('agents/plan-card.js');
const stubs = await load('agents/actions.js');
card.init(); await settle();
stubs.actions['submit-planner-issues']({ disabled: false }); await settle();
await card.loadPlan();
out.offered = offered();
out.warnings = toasts.filter(([kind]) => kind === 'warning').map(([, message]) => message);
""",
        {"plan": _with_proposals("", ""), **answer},
    )
    assert out["offered"] == ([[1, True]] if partial else [])
    (warning,) = out["warnings"]
    assert f"does not show that {'#51' if partial else '#51, #52'} was created" in warning


def test_a_planner_run_that_ends_reloads_the_plan_once(tmp_path: Path) -> None:
    """The finished run stays listed for 30 s and every load lists it again; a failed one says so."""
    out = _run(
        tmp_path,
        r"""
let plans = 0;
globalThis.fetch = async () => { plans++; return reply(200, { plan: null }); };
const lists = [[], [[7, 'done']], [[7, 'done']], [], [[8, 'failed']]];
let completed;
globalThis.fetchAPI = async () => ({
  agents: [], completed: completed.map(([run_id, status]) => ({ role: 'planner', run_id, status })),
});
const cards = await load('agents/agent-cards.js');
out.seen = [];
for (completed of lists) {
  await cards.loadAgents(); await settle();
  out.seen.push([plans, node('planner-results').innerHTML.includes('planner run failed')]);
}
""",
    )
    assert out["seen"] == [[0, False], [1, False], [1, False], [1, False], [2, True]]


def test_the_launch_dialog_offers_and_sends_a_goal_for_the_planner_only(tmp_path: Path) -> None:
    """The goal is emptied only once a run took it: not by a refused start, nor by another role's."""
    out = _run(
        tmp_path,
        r"""
const sent = [];
let refusal = null;
globalThis.fetchAPI = async () => { throw new Error('offline'); };
globalThis.fetch = async (url, opts) => {
  if (url === '/agents/start') {
    sent.push(JSON.parse(opts.body));
    return refusal ? reply(409, { detail: refusal }) : reply(200, { run_id: 1 });
  }
  return reply(500, { detail: 'offline' });
};
globalThis.blockedByConnectivity = () => false;
globalThis.displayEntry = () => ({ label: '', color: '' });
globalThis.tokenClasses = () => ({ badge: '' });
globalThis.setColorClasses = () => {};
globalThis.sovaModalOpen = () => {};
globalThis.sovaModalClose = () => {};
const modal = await load('agents/launch-modal.js');
const stubs = await load('agents/actions.js');
modal.init();
out.launches = [];
for (const [open, typed, refused] of [
  [() => stubs.actions['start-planner'](), '  ship it ', 'a planner is already running'],
  [() => stubs.actions['start-planner'](), null, null],
  [() => stubs.actions['start-planner'](), null, null],
  [() => modal.showLaunchModal('42', 'developer', false), 'left over', null],
]) {
  refusal = refused;
  open(); await settle();
  if (typed !== null) node('launch-goal').value = typed;
  const shown = !node('launch-goal-field').classes.has('hidden');
  stubs.actions['confirm-launch'](); await settle();
  out.launches.push([shown, sent.at(-1).role, sent.at(-1).goal ?? null, node('launch-goal').value]);
}
""",
    )
    assert out["launches"] == [
        [True, "planner", "ship it", "  ship it "],
        [True, "planner", "ship it", ""],
        [True, "planner", None, ""],
        [False, "developer", None, "left over"],
    ]
