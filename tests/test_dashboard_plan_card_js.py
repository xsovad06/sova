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
    "work/board.js": "export async function loadBoard() {}\n",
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
      classList: {
        add: (...c) => c.forEach((x) => classes.add(x)), remove: (...c) => c.forEach((x) => classes.delete(x)),
        toggle(c, on) { if (on) classes.add(c); else classes.delete(c); },
      },
    });
  }
  return nodes.get(id);
}
// The card's checkboxes and status lines: new ones, as drawn, each time its body is written.
let boxes = [], statuses = [], html = '';
Object.defineProperty(node('planner-plan-body'), 'innerHTML', {
  get: () => html,
  set(value) {
    html = value;
    boxes = [...value.matchAll(/<input type="checkbox"( checked)?[^>]* data-idx="(\d+)"/g)]
      .map(([, checked, index]) => ({ checked: !!checked, getAttribute: () => index }));
    statuses = [...value.matchAll(/data-plan-status="([^"]*)"/g)]
      .map(([, key]) => ({ key, innerHTML: '', getAttribute: () => key }));
  },
});
const status = (key) => statuses.find((s) => s.key.startsWith(key))?.innerHTML.replace(/<[^>]*>/g, '');
node('planner-proposals').querySelectorAll = () => boxes;
const offered = () => boxes.map((b) => [Number(b.getAttribute('data-idx')), b.checked]);
globalThis.document = {
  getElementById: node, createElement: () => node(Symbol('new')), activeElement: null, addEventListener() {},
  querySelectorAll: () => statuses,
};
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
    "operator_track": [{"issue": 4, "title": "four", "after": [], "reason": "r", "prompt": f"Work on #4 {_X}"}],
    "waiting": [{"issue": 3, "title": "three", "reason": f"held {_X}"}],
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


def test_the_card_shows_every_part_of_the_plan_with_its_text_escaped(tmp_path: Path) -> None:
    html = _run(tmp_path, _CARD, {"status": 200, "body": {"plan": _PLAN}})["html"]

    assert "<img src=x" not in html
    # Goal, summary, a title, two reasons, a prompt, a correction, a proposal and its rationale.
    assert html.count("&lt;img src=x") == 9
    assert "Start now" in html
    assert "Start after</span> #1, PR #40" in html
    assert "SOVA corrected 1 thing" in html
    assert html.count('type="checkbox"') == 1, "a proposal that became an issue is not offered again"
    assert "created #51" in html
    assert html.count("Quality score") == 1
    assert "Quality score 6/8" in html
    # Everything the card offers to do: nothing in it starts an agent.
    assert re.findall(r'data-action="([^"]+)"', html) == ["use-plan-order", "work-copy-prompt", "submit-planner-issues"]
    (args,) = re.findall(r'data-action="work-copy-prompt" data-args="([^"]*)"', html)
    assert json.loads(unescape(args)) == [4, None, f"Work on #4 {_X}"]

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
    proposal = {"title": "p", "description": "d", "priority": "low", "rationale": "", "quality_score": 6}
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
boxes[1].checked = false;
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


_CHANGED = "The queue changed since this plan was made, so it was left as it is: run the planner again"


@pytest.mark.parametrize(
    ("answers", "status"),
    [
        pytest.param([[200, {"queue": [1, 2]}]], "The queue now holds this track: 2 issues", id="replaced"),
        pytest.param([[409, {"detail": "changed"}], [200, {"queue": [9]}]], _CHANGED, id="changed-since-the-plan"),
        pytest.param([[409, {"detail": "changed"}], [500, {}]], _CHANGED, id="changed-and-unreadable"),
        pytest.param(
            [[409, {"detail": "changed"}], [200, {"queue": [1, 2]}]], "The queue already has this order", id="twice"
        ),
        pytest.param([[503, {"detail": "Failed to persist"}]], "Failed to persist", id="not-saved"),
    ],
)
def test_use_this_order_replaces_only_the_queue_the_plan_was_made_from(
    tmp_path: Path, answers: list, status: str
) -> None:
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
out.locked = node('planner-order').disabled;
stubs.actions['use-plan-order'](); await settle();
out.unlocked = !node('planner-order').disabled;
out.status = status('plan:order').replace('Dismiss', '');
out.requests = requests;
input.plan = { ...input.plan, run_id: 8 };
await card.loadPlan();
out.newer_plan = status('plan:order');
""",
        {"plan": _PLAN, "answers": answers},
    )
    put = ["PUT", "/supervisor/queue", {"issue_numbers": [1, 2], "based_on": [9, 2], "expected": [9, 2]}]
    read = [["GET", "/supervisor/queue", None]] if len(answers) == 2 else []
    # The result is about this plan: a refusal under the next one would ask for yet another run.
    assert out == {"locked": True, "unlocked": True, "status": status, "requests": [put, *read], "newer_plan": ""}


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
out.disabled = node('planner-order').disabled;
stubs.actions['use-plan-order'](); await settle();
out.methods = methods;
""",
        {"plan": {**_PLAN, "sova_track": sova_track}, "reload_fails": reload_fails},
    )
    assert out == {"disabled": True, "methods": []}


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
