"""The Work page's plan card, its reload when a planner run ends, and the launch dialog's goal field, under node.

The shipped modules run against a fake DOM and fetch, with their sibling modules stubbed.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from html import unescape
from pathlib import Path

import pytest

_JS = Path(__file__).parent.parent / "sova" / "dashboard" / "static" / "js"
_AGENTS_JS = _JS / "pages" / "agents"
_ACTION_STATE_JS = _JS / "core" / "action-state.js"

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is a dev requirement for dashboard JS tests")

_STUBS = {
    "agents/actions.js": "export const actions = {};\n"
    "export function registerActions(map) { Object.assign(actions, map); }\n"
    "export function actionAttrs(name, args) {\n"
    '  return ` data-action="${name}"` + (args ? ` data-args="${escapeHtml(JSON.stringify(args))}"` : "");\n}\n',
    "agents/log-viewer.js": "export function updateLogTabs() {}\nexport function _autoOpenLogsIfIdle() {}\n",
    "agents/live-status.js": "export async function checkInterrupted() {}\n",
    "work/board.js": "let board = null;\nconst listeners = [];\n"
    "export async function loadBoard() {}\n"
    "export function getBoard() { return board; }\n"
    "export function onBoard(fn) { listeners.push(fn); }\n"
    "export function setBoard(next) { board = next; listeners.forEach((fn) => fn()); }\n"
    'export function iconHtml(name) { return `<svg data-icon="${name}"></svg>`; }\n',
    "work/header.js": "let on = null;\nconst listeners = [];\n"
    "export function supervisorOn() { return on; }\n"
    "export function onSupervisorChange(fn) { listeners.push(fn); }\n"
    "export function setSupervisor(next) { on = next; listeners.forEach((fn) => fn()); }\n",
}

_PRELUDE = r"""
import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import vm from 'node:vm';
const [modDir, actionState, inputJson] = process.argv.slice(2);
const input = JSON.parse(inputJson);
const nodes = new Map();
function node(id) {
  if (!nodes.has(id)) {
    const classes = new Set();
    nodes.set(id, {
      id, innerHTML: '', textContent: '', value: '', style: {}, disabled: false, children: [], classes,
      setAttribute() {}, removeAttribute() {}, appendChild(c) { this.children.push(c); },
      addEventListener() {}, contains: () => false, querySelectorAll: () => [], querySelector: () => null,
      classList: {
        add: (...c) => c.forEach((x) => classes.add(x)), remove: (...c) => c.forEach((x) => classes.delete(x)),
        toggle(c, on) { if (on) classes.add(c); else classes.delete(c); },
      },
    });
  }
  return nodes.get(id);
}
// The card's body and its checkboxes: new ones, as drawn, each time the body is written.
let boxes = [], html = '';
Object.defineProperty(node('planner-plan-body'), 'innerHTML', {
  get: () => html,
  set(value) {
    html = value;
    const drawn = value.matchAll(/<input type="checkbox"( checked)? data-action="plan-tick" data-args="\[(\d+)\]"/g);
    boxes = [...drawn].map(([, checked, index]) => [Number(index), !!checked]);
  },
});
// The text of the status line of the row whose key starts with `key`; undefined when the row shows none.
const status = (key) => html.match(new RegExp(`data-plan-status="${key}[^"]*">(.*?)</div>`))?.[1]
  .replace(/<[^>]*>/g, '');
const offered = () => boxes;
// Whether the button with this id is drawn and can be pressed.
const enabled = (id) => new RegExp(`id="${id}"(?![^>]* disabled)`).test(html);
globalThis.document = {
  getElementById: node, createElement: () => node(Symbol('new')), activeElement: null, addEventListener() {},
  querySelectorAll: () => [],
};
const kinds = { progress: { label: 'In progress', color: 'yellow' }, hold: { label: 'On hold', color: 'gray' } };
globalThis.window = { SOVA_DISPLAY: { plan_waiting: kinds } };
globalThis.timeAgo = () => '5s ago';
globalThis.tokenClasses = (color) => ({ dot: 'dot-' + color });
globalThis.displayEntry = (table, value) => window.SOVA_DISPLAY[table]?.[value] || { label: '', color: 'gray' };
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
vm.runInThisContext(readFileSync(actionState, 'utf8'));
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
        ["node", str(script), str(modules), str(_ACTION_STATE_JS), json.dumps(data)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


_X = "<img src=x onerror=alert(1)>"
_PLAN = {
    "run_id": 7,
    "started_at": "2026-12-30T10:00:00+00:00",
    "goal": f"goal {_X}",
    "summary": f"summary {_X} for #1 and #99",
    "sova_track": [
        {"issue": 1, "title": f"one {_X}", "after": [], "reason": f"reason {_X}"},
        {
            "issue": 2,
            "title": "two",
            "after": [{"kind": "issue", "number": 1}, {"kind": "pr", "number": 40}],
            "reason": "second waits",
        },
    ],
    "operator_track": [{"issue": 4, "title": "four", "after": [], "reason": "r", "prompt": f"Work on #4 {_X}"}],
    "waiting": [{"issue": 3, "title": "three", "reason": f"held {_X}", "kind": "hold"}],
    "corrections": [{"issue": 3, "rule": f"rule {_X}"}],
    "proposals": [
        {
            "title": f"new {_X}",
            "description": "d",
            "priority": "low",
            "rationale": f"why {_X}",
            "created_issue": "",
            "quality_score": 6,
        },
        {
            "title": "made",
            "description": "d",
            "priority": "low",
            "rationale": "",
            "created_issue": "51",
            "quality_score": None,
        },
    ],
    "max_quality_score": 8,
    "queue": [9, 2],
}

_CARD = r"""
globalThis.fetch = async () => reply(input.status, input.body);
const card = await load('agents/plan-card.js');
await card.loadPlan();
out.html = node('planner-plan-body').innerHTML;
out.hidden = node('planner-plan').classes.has('hidden');
"""


_OPENED = r"""
globalThis.fetch = async () => reply(200, { plan: input });
const card = await load('agents/plan-card.js');
const stubs = await load('agents/actions.js');
const listeners = {};
node('planner-plan-body').addEventListener = (type, fn) => { listeners[type] = fn; };
let selected = '';
window.getSelection = () => selected;
card.init(); await settle();
out.closed = html;
const lit = new Set();
const marked = (name, attrs) => ({
  getAttribute: (key) => attrs[key],
  classList: { toggle: (c, on) => { if (on) lit.add(`${name} ${c}`); else lit.delete(`${name} ${c}`); } },
});
const rows = ['1', '2', '3'].map((n) => marked(`row${n}`, { 'data-issue': n }));
const waitingLine = marked('waiting', { 'data-waiting': '3' });
node('planner-plan-body').querySelectorAll = () => rows;
node('planner-plan-body').querySelector = () => waitingLine;
const point = (type, ref) => {
  listeners[type]({ target: { closest: () => ({ getAttribute: () => ref }) } });
  return [...lit];
};
out.refs = [point('mouseover', '2'), point('mouseout', '2'), point('focusin', '3'), point('focusout', '3')];
stubs.actions['plan-toggle-waiting']();
out.refs.push(point('mouseover', '3'));
point('mouseout', '3');
node('planner-plan-body').querySelectorAll = () => [];
node('planner-plan-body').querySelector = () => null;
stubs.actions['plan-toggle-row']({ tagName: 'BUTTON' }, null, 2);
out.html = html;
// A click on a link or on an action's result inside the row is not a click on the row.
stubs.actions['plan-toggle-row']({ tagName: 'LI' }, { target: { closest: () => ({}) } }, 2);
out.kept = html === out.html;
selected = 'Second';
stubs.actions['plan-toggle-row']({ tagName: 'LI' }, { target: { closest: () => null } }, 2);
out.selecting = html === out.html;
selected = '';
stubs.actions['plan-toggle-row']({ tagName: 'LI' }, { target: { closest: () => null } }, 2);
out.shut = !html.includes('Second waits');
listeners.toggle({ target: { classList: { contains: (c) => c === 'sova-plan-corrections' }, open: true } });
const drawn = boxes;
await card.loadPlan();
out.unwritten = boxes === drawn;
stubs.actions['plan-toggle-row']({ tagName: 'BUTTON' }, null, 2);
out.redrawn = html;
"""


def test_the_card_shows_every_part_of_the_plan_with_its_text_escaped(tmp_path: Path) -> None:
    out = _run(tmp_path, _OPENED, _PLAN)
    closed, html = out["closed"], out["html"]

    assert "<img src=x" not in html
    # Goal, note, a title, a reason, a prompt, a waiting reason, a correction, a proposal and its rationale.
    assert html.count("&lt;img src=x") == 9
    assert '<span class="sova-plan-ready">Ready now</span>' in closed
    after = '<span class="sova-plan-ref" data-ref="1">#1</span><span class="sova-plan-ref">PR #40</span>'
    assert f"<span>After</span>{after}" in closed
    # Only an issue of the plan is a reference in the note.
    assert 'for <span class="tabular-nums" data-ref="1">#1</span> and #99' in closed
    assert "SOVA corrected 1 thing" in closed
    assert closed.count('type="checkbox"') == 1, "a proposal that became an issue is not offered again"
    assert "created #51" in closed
    assert closed.count("Quality ") == 1
    assert "Quality 6/8" in closed
    assert "Create 1 issue<" in closed
    # The closed waiting line stands for the issues listed in it; an open list lights the row instead.
    assert out["refs"] == [["row2 is-ref"], [], ["row3 is-ref", "waiting is-ref"], [], ["row3 is-ref"]]

    # A line that waits and the waiting list are one line each until opened.
    assert "Second waits" not in closed
    assert "Held &lt;img" not in closed
    assert '<span class="sova-plan-dot dot-gray"></span>1 on hold</span>' in closed
    assert "in progress" not in closed, "a kind nothing waits for is not counted"
    assert "Second waits" in html
    assert "Held &lt;img" in html
    assert (out["kept"], out["selecting"], out["shut"]) == (True, True, True)
    # The corrections the browser opened stay open, and alone cause no rewrite.
    assert out["unwritten"]
    assert '<details class="sova-plan-corrections" open>' in out["redrawn"]

    # Everything the card offers to do: nothing in it starts an agent.
    assert set(re.findall(r'data-action="([^"]+)"', closed)) == {
        "plan-toggle-row",
        "use-plan-order",
        "work-copy-prompt",
        "plan-tick",
        "submit-planner-issues",
        "plan-toggle-waiting",
    }
    (args,) = re.findall(r'data-action="work-copy-prompt" data-args="([^"]*)"', closed)
    assert json.loads(unescape(args)) == [4, None, f"Work on #4 {_X}"]

    unrecorded = {**_PLAN, "run_id": None}
    html = _run(tmp_path / "unrecorded", _CARD, {"status": 200, "body": {"plan": unrecorded}})["html"]
    assert "submit-planner-issues" not in html, "nothing could record what was created"
    assert 'type="checkbox"' not in html
    assert "Run the planner again" in html


def test_an_empty_summary_draws_no_note(tmp_path: Path) -> None:
    html = _run(tmp_path, _CARD, {"status": 200, "body": {"plan": {**_PLAN, "summary": ""}}})["html"]

    assert "sova-plan-lanes" in html
    assert "sova-plan-note" not in html


def test_waiting_lines_are_counted_per_kind_in_the_registry_order(tmp_path: Path) -> None:
    plan = {**_PLAN, "waiting": [{"issue": 3, "title": "three", "reason": "held", "kind": None}]}

    html = _run(tmp_path, _CARD, {"status": 200, "body": {"plan": plan}})["html"]

    assert '<span class="sova-plan-count">1</span></span></button>' in html, "a plan stored before the kinds"

    plan["waiting"] = [{**plan["waiting"][0], "kind": kind} for kind in ("hold", "progress", "hold")]
    html = _run(tmp_path / "mixed", _CARD, {"status": 200, "body": {"plan": plan}})["html"]

    assert re.findall(r"</span>(\d+ [a-z ]+)</span>", html) == ["1 in progress", "2 on hold"]


_QUEUE_LINE = r"""
globalThis.fetch = async () => reply(200, { plan: input.plan });
const card = await load('agents/plan-card.js');
const board = await load('work/board.js');
const header = await load('work/header.js');
card.init(); await settle();
const hint = () => html.match(/<p class="sova-plan-hint">(.*?)<\/p>/)[1];
const seen = () => [hint(), (html.match(/sova-plan-pill/g) || []).length, enabled('planner-order')];
out.seen = [seen()];
for (const [queue, on] of input.steps) {
  board.setBoard({ queue_order: queue }); header.setSupervisor(on);
  out.seen.push(seen());
}
"""


def test_queue_all_says_what_it_replaces_and_whether_anything_starts(tmp_path: Path) -> None:
    """The saved queue and the supervisor switch are read from the Work page, so the line follows them."""
    steps = [[[9, 2], True], [[9], False], [[1, 2], False], [[9, 2], None]]
    out = _run(tmp_path, _QUEUE_LINE, {"plan": _PLAN, "steps": steps})
    on = "The supervisor is on, so SOVA starts them when a slot is free."
    off = "The supervisor is off, so nothing starts until you turn it on."
    assert out["seen"] == [
        ["", 0, True],
        [f"Replaces what is queued now: #9, #2. {on}", 1, True],
        # The server replaces only the queue the plan was made from, so it would refuse this press.
        ["The queue changed since this plan was made: plan again.", 0, False],
        [f"The queue holds these 2 issues in this order. {off}", 2, False],
        # An unknown switch claims neither that it is on nor that it is off.
        ["Replaces what is queued now: #9, #2. ", 1, True],
    ]

    unqueued = {"plan": {**_PLAN, "queue": []}, "steps": [[[], False]]}
    assert _run(tmp_path / "empty", _QUEUE_LINE, unqueued)["seen"][1] == [f"The queue is empty now. {off}", 0, True]

    long = list(range(11, 19))
    crowded = {"plan": {**_PLAN, "queue": long}, "steps": [[long, False]]}
    hint = _run(tmp_path / "long", _QUEUE_LINE, crowded)["seen"][1][0]
    assert hint == f"Replaces what is queued now: #11, #12, #13, #14, #15, #16 and 2 more. {off}"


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
    proposal = {"title": "p", "description": "d", "priority": "low", "rationale": "", "quality_score": 6}
    return {**_PLAN, "run_id": run_id, "proposals": [{**proposal, "created_issue": number} for number in created]}


@pytest.mark.parametrize(
    ("reloaded", "offered", "redrawn"),
    [
        pytest.param(_with_proposals("", "", ""), [[0, True], [1, False], [2, True]], False, id="unchanged"),
        pytest.param(None, [[0, True], [1, False], [2, True]], True, id="a-failed-reload-keeps-the-card"),
        pytest.param(_with_proposals("51", "", ""), [[1, False], [2, True]], True, id="another-tab-created-one"),
        pytest.param(_with_proposals("", "", run_id=8), [[0, True], [1, True]], True, id="a-newer-run"),
    ],
)
def test_a_reload_keeps_what_the_operator_unticked(
    tmp_path: Path, reloaded: dict, offered: list, redrawn: bool
) -> None:
    """Every return to the tab loads the plan again. A failed one redraws the card only to lock its buttons."""
    out = _run(
        tmp_path,
        r"""
const plans = [...input];
globalThis.fetch = async () => {
  const plan = plans.shift();
  return plan ? reply(200, { plan }) : reply(500, { detail: 'down' });
};
const card = await load('agents/plan-card.js');
const stubs = await load('agents/actions.js');
card.init(); await settle();
stubs.actions['plan-tick']({ checked: false }, null, 1);
const before = boxes;
await card.loadPlan();
out.offered = offered();
out.redrawn = boxes !== before;
out.locked = !enabled('planner-create');
plans.push(input[0]);
await card.loadPlan();
out.unlocked = enabled('planner-create');
""",
        [_with_proposals("", "", ""), reloaded],
    )
    assert out == {"offered": offered, "redrawn": redrawn, "locked": reloaded is None, "unlocked": True}


_NOT_RECORDED = (
    "The stored plan does not show this issue. If it is offered again, do not create it a second time",
    "Not on the project board: adding it failed",
)


@pytest.mark.parametrize(
    ("loads", "answer", "offered", "status"),
    [
        pytest.param(
            {"during": _with_proposals("", "", "")}, {}, [[1, False]], "Created #51, #52", id="answered-during-it"
        ),
        pytest.param({"after": _with_proposals("", "", "")}, {}, [[1, False]], "Created #51, #52", id="after-it"),
        pytest.param(
            {"during": _with_proposals("", "", "52")}, {}, [[1, False]], "Created #51, #52", id="another-tabs-issue"
        ),
        pytest.param(
            {"during": _with_proposals("", run_id=8)}, {}, [[0, True]], "Created #51, #52", id="a-newer-runs-plan"
        ),
        # The rows that would show the notes are gone, so the card's own line keeps them.
        pytest.param(
            {"during": _with_proposals("", run_id=8)},
            {"recorded": False, "created": [{"number": "51", "board_warning": "adding it failed"}, {"number": "52"}]},
            [[0, True]],
            f"Created #51, #52; #51: {_NOT_RECORDED[1]}; #51: {_NOT_RECORDED[0]}; #52: {_NOT_RECORDED[0]}",
            id="a-newer-runs-plan-with-warnings",
        ),
        pytest.param(
            {"during": _with_proposals("", run_id=8)},
            {"failed": [{"ok": True, "number": "51"}, {"ok": False, "error": "Issue creation failed"}]},
            [[0, True]],
            "Created #51. 1 issue could not be created; p: Not created: Issue creation failed",
            id="a-newer-runs-plan-with-a-failure",
        ),
    ],
)
def test_a_load_that_crosses_a_create_never_offers_the_created_issues_again(
    tmp_path: Path, loads: dict, answer: dict, offered: list, status: str
) -> None:
    """The load was answered from the plan as it was before the server recorded the new issues."""
    out = _run(
        tmp_path,
        r"""
let answerPost, answerLoad;
globalThis.fetch = (url, opts) => opts
  ? new Promise((resolve) => { answerPost = resolve; })
  : new Promise((resolve) => { answerLoad = (plan) => resolve(reply(200, { plan })); });
const card = await load('agents/plan-card.js');
const stubs = await load('agents/actions.js');
card.init();
answerLoad(input.plan); await settle();
stubs.actions['plan-tick']({ checked: false }, null, 1);
stubs.actions['submit-planner-issues']();
card.loadPlan();
if (input.loads.during) { answerLoad(input.loads.during); await settle(); }
const { failed, ...answer } = input.answer;
answerPost(failed
  ? reply(502, { detail: { results: failed, recorded: true } })
  : reply(200, { created: [{ number: '51' }, { number: '52' }], recorded: true, ...answer }));
await settle();
if (input.loads.after) { answerLoad(input.loads.after); await settle(); }
out.offered = offered();
out.status = status('plan:create').replace('Dismiss', '').replace('Details', ' ');
out.line = card.renderPlan({ ...input.plan, goal: '', proposals: [] }).includes('data-plan-status="plan:create"');
""",
        {"plan": _with_proposals("", "", ""), "loads": loads, "answer": answer},
    )
    assert out == {"offered": offered, "status": status, "line": True}, "a plan without proposals keeps the line"


_MADE = {"ok": True, "number": "51", "dropped_labels": [], "board_warning": ""}


@pytest.mark.parametrize(
    ("second", "recorded", "offered", "status", "notes"),
    [
        pytest.param({}, True, [], "Created #51, #52", [], id="all-created"),
        pytest.param(
            {"board_warning": "no project board found", "dropped_labels": ["a", "b"]},
            True,
            [],
            "Created #51, #52",
            ["Labels not applied: a, b", "Not on the project board: no project board found"],
            id="created-in-part",
        ),
        pytest.param(
            {"ok": False, "error": "Issue creation failed"},
            True,
            [[1, True]],
            "Created #51. 1 issue could not be created",
            ["Not created: Issue creation failed"],
            id="one-failed",
        ),
        pytest.param(
            {"ok": False, "error": "Issue creation failed"},
            False,
            [[1, True]],
            "Created #51. 1 issue could not be created",
            ["The stored plan does not show this issue.", "Not created: Issue creation failed"],
            id="one-failed-one-not-recorded",
        ),
    ],
)
def test_a_create_reports_on_the_card_and_keeps_its_notes(
    tmp_path: Path, second: dict, recorded: bool, offered: list, status: str, notes: list[str]
) -> None:
    """The plan loaded afterwards still offers both: this tab knows better."""
    results = [_MADE, {**_MADE, "number": "52", **second}]
    if all(result["ok"] for result in results):
        answer = {"status": 200, "body": {"created": results, "recorded": recorded}}
    else:
        answer = {"status": 502, "body": {"detail": {"message": "m", "results": results, "recorded": recorded}}}
    out = _run(
        tmp_path,
        r"""
const fresh = () => JSON.parse(JSON.stringify(input.plan));
globalThis.fetch = async (url, opts) => (opts ? reply(input.status, input.body) : reply(200, { plan: fresh() }));
const card = await load('agents/plan-card.js');
const stubs = await load('agents/actions.js');
card.init(); await settle();
stubs.actions['submit-planner-issues'](); await settle();
await card.loadPlan();
out.offered = offered();
out.status = status('plan:create').replace('Dismiss', '');
const drawn = () => [...html.matchAll(/text-accent-(?:red|yellow)">([^<]*)</g)].map((m) => m[1]);
out.notes = drawn();
// Another tab then creates whatever this one could not.
input.plan.proposals.forEach((p) => { p.created_issue = '60'; });
await card.loadPlan();
out.after = drawn();
""",
        {"plan": {**_with_proposals("", ""), "sova_track": []}, **answer},
    )
    assert (out["offered"], out["status"]) == (offered, status)
    assert [note[: len(start)] for note, start in zip(out["notes"], notes, strict=True)] == notes
    assert out["after"] == [note for note in out["notes"] if not note.startswith("Not created")]


_CHANGED = "The queue changed since this plan was made, so it was left as it is: plan again"


@pytest.mark.parametrize(
    ("answers", "status"),
    [
        pytest.param([[200, {"queue": [1, 2]}]], "", id="replaced"),
        pytest.param([[409, {"detail": "changed"}], [200, {"queue": [9]}]], _CHANGED, id="changed-since-the-plan"),
        pytest.param([[409, {"detail": "changed"}], [500, {}]], _CHANGED, id="changed-and-unreadable"),
        pytest.param([[409, {"detail": "changed"}], [200, {"queue": [1, 2]}]], "", id="twice"),
        pytest.param([[503, {"detail": "Failed to persist"}]], "Failed to persist", id="not-saved"),
    ],
)
def test_queue_all_replaces_only_the_queue_the_plan_was_made_from(tmp_path: Path, answers: list, status: str) -> None:
    """A press that left the queue in this order says so in place of the button; a refusal stays under it."""
    out = _run(
        tmp_path,
        r"""
const requests = [];
globalThis.fetch = async (url, opts) => {
  if (url === '/agents/planner/plan') return reply(200, { plan: input.plan });
  requests.push([opts ? opts.method : 'GET', url, opts ? JSON.parse(opts.body) : null]);
  return reply(...input.answers.shift());
};
globalThis.fetchAPI = async (url) => {
  const res = await fetch(url);
  if (!res.ok) throw new Error('down');
  return res.json();
};
const card = await load('agents/plan-card.js');
const stubs = await load('agents/actions.js');
card.init(); await settle();
stubs.actions['use-plan-order']();
out.locked = !enabled('planner-order');
stubs.actions['use-plan-order'](); await settle();
out.queued = html.includes('In the queue');
out.offered = enabled('planner-order');
out.status = (status('plan:order') ?? '').replace('Dismiss', '');
out.requests = requests;
input.plan = { ...input.plan, run_id: 8 };
await card.loadPlan();
out.newer_plan = status('plan:order') ?? '';
""",
        {"plan": _PLAN, "answers": answers},
    )
    put = ["PUT", "/supervisor/queue", {"issue_numbers": [1, 2], "based_on": [9, 2], "expected": [9, 2]}]
    read = [["GET", "/supervisor/queue", None]] if len(answers) == 2 else []
    # The result is about this plan: a refusal under the next one would ask for yet another run.
    queued = not status
    assert out == {
        "locked": True,
        "queued": queued,
        "offered": not queued,
        "status": status,
        "requests": [put, *read],
        "newer_plan": "",
    }


@pytest.mark.parametrize(
    ("sova_track", "reload_fails"),
    [pytest.param([], False, id="an-empty-track"), pytest.param(_PLAN["sova_track"], True, id="a-stale-plan")],
)
def test_an_order_that_could_lose_the_queue_is_not_offered(
    tmp_path: Path, sova_track: list, reload_fails: bool
) -> None:
    out = _run(
        tmp_path,
        r"""
const methods = [];
let down = false;
globalThis.fetch = async (url, opts) => {
  if (opts) methods.push(opts.method);
  return down ? reply(500, { detail: 'down' }) : reply(200, { plan: input.plan });
};
const card = await load('agents/plan-card.js');
const stubs = await load('agents/actions.js');
card.init(); await settle();
down = input.reload_fails;
await card.loadPlan();
out.offered = enabled('planner-order');
stubs.actions['use-plan-order'](); await settle();
out.methods = methods;
""",
        {"plan": {**_PLAN, "sova_track": sova_track}, "reload_fails": reload_fails},
    )
    assert out == {"offered": False, "methods": []}


_LOADED_QUEUE = r"""
const answers = [...input.answers];
globalThis.fetch = async (url) => (url === '/agents/planner/plan'
  ? reply(200, { plan: input.plan })
  : reply(...answers.shift()));
const card = await load('agents/plan-card.js');
const stubs = await load('agents/actions.js');
const board = await load('work/board.js');
card.init(); await settle();
board.setBoard({ queue_order: [9, 2] });
stubs.actions['use-plan-order'](); await settle();
const seen = () => [html.includes('In the queue'), enabled('planner-order'), html.includes('plan again.</p>')];
out.seen = [seen()];
for (const queue of input.boards) {
  board.setBoard({ queue_order: queue });
  out.seen.push(seen());
}
"""


@pytest.mark.parametrize(
    ("answers", "boards", "seen"),
    [
        # The saved order wins over the board that has not read it yet, and is dropped at the next board load.
        pytest.param(
            [[200, {}]],
            [[9]],
            [[True, False, False], [False, False, True]],
            id="saved-before-the-board-read-it",
        ),
        # The queue the server holds wins over an old failure; a queue that moved on says why the button is locked.
        pytest.param(
            [[503, {"detail": "Failed to persist"}]],
            [[1, 2], [9]],
            [[False, True, False], [True, False, False], [False, False, True]],
            id="a-failed-press",
        ),
    ],
)
def test_queue_all_follows_the_queue_across_board_loads(
    tmp_path: Path, answers: list, boards: list, seen: list
) -> None:
    out = _run(tmp_path, _LOADED_QUEUE, {"plan": _PLAN, "answers": answers, "boards": boards})

    assert out["seen"] == seen


def test_a_redraw_gives_the_focus_back_without_scrolling(tmp_path: Path) -> None:
    """A control drawn disabled gets the focus back once it can take it."""
    out = _run(
        tmp_path,
        r"""
let release;
globalThis.fetch = async (url) => (url === '/agents/planner/plan'
  ? reply(200, { plan: input })
  : new Promise((resolve) => { release = () => resolve(reply(503, { detail: 'down' })); }));
const focused = [];
const controls = () => [...html.matchAll(/<(button|summary|a)\b([^>]*)>/g)].map(([, tag, attrs]) => {
  const get = (name) => attrs.match(new RegExp(`(?:^| )${name}="([^"]*)"`))?.[1] ?? null;
  const el = {
    tagName: tag.toUpperCase(), getAttribute: get, disabled: / disabled/.test(attrs),
    focus: (options) => {
      focused.push([get('data-action') ?? get('data-sova-dismiss-action'), get('data-args'), options]);
      document.activeElement = el;
    },
  };
  return el;
});
const body = node('planner-plan-body');
let drawn = [], of = null;
// Only what the module's selector asks for: a tag, an attribute or both.
const matches = (el, selector) => selector.split(', ').some((part) => {
  const [, tag, attr] = part.match(/^(\w*)(?:\[([\w-]+)\])?$/);
  return (!tag || el.tagName === tag.toUpperCase()) && (!attr || el.getAttribute(attr) !== null);
});
body.querySelectorAll = (selector) => {
  if (of !== html) { of = html; drawn = controls(); }
  return selector ? drawn.filter((el) => matches(el, selector)) : drawn;
};
body.contains = (el) => drawn.includes(el);
const card = await load('agents/plan-card.js');
const stubs = await load('agents/actions.js');
card.init(); await settle();
const find = (action) => body.querySelectorAll().find((el) => el.getAttribute('data-action') === action);
document.activeElement = find('plan-toggle-row');
stubs.actions['plan-toggle-row']({ tagName: 'BUTTON' }, null, 2);
out.toggled = focused.splice(0);
document.activeElement = find('use-plan-order');
stubs.actions['use-plan-order']();
out.running = focused.splice(0);
// The removed button leaves the focus on the page.
document.activeElement = null;
release(); await settle();
out.ended = focused.splice(0);
// The failure's Dismiss button has no action of its own, and keeps the focus all the same.
document.activeElement = body.querySelectorAll().find((el) => el.getAttribute('data-sova-dismiss-action'));
stubs.actions['plan-toggle-row']({ tagName: 'BUTTON' }, null, 2);
out.dismiss = focused.splice(0);
""",
        _PLAN,
    )
    keep = {"preventScroll": True}
    assert out == {
        "toggled": [["plan-toggle-row", "[2]", keep]],
        "running": [],
        "ended": [["use-plan-order", None, keep]],
        "dismiss": [["plan:order:7:2026-12-30T10:00:00+00:00", None, keep]],
    }


def test_a_copied_prompt_reports_on_its_line(tmp_path: Path) -> None:
    """The copy is the Work board's action, whose result is kept by issue."""
    out = _run(
        tmp_path,
        r"""
globalThis.fetch = async () => reply(200, { plan: input });
const card = await load('agents/plan-card.js');
card.init(); await settle();
await runTrackedAction(actionKey(4), 'Copying', async () => 'Copied');
out.status = status('issue:4');
""",
        _PLAN,
    )
    assert out == {"status": "Copied"}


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
