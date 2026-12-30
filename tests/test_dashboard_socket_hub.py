"""The browser's one shared status socket (core/socket.js): when it opens, closes, reconnects and falls back (#1459).

Runs the shipped core scripts under node with a fake WebSocket, a manual clock and a stubbed DOM.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess

import pytest

from sova.work.display import display_payload
from tests.core_js import core_js_bundle

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is required to run the core scripts")

_HARNESS = r"""
const fs = require('fs');
const vm = require('vm');
const [bundlePath, scenario] = process.argv.slice(1);

// Stands in for every browser object the core touches at load and no scenario looks at.
function absorb() {
  return new Proxy(function () {}, {
    get: (_t, p) => (p === 'then' ? undefined : p === Symbol.toPrimitive ? () => '' : absorb()),
    apply: () => absorb(), construct: () => absorb(), set: () => true,
  });
}

// Timers fire only through advance().
let now = 1000000; let nextId = 1; const timers = new Map();
const addTimer = (fn, ms, repeat) => { timers.set(nextId, { fn, at: now + ms, ms, repeat }); return nextId++; };
function advance(ms) {
  const end = now + ms;
  for (;;) {
    const due = [...timers].filter(([, t]) => t.at <= end).sort((a, b) => a[1].at - b[1].at)[0];
    if (!due) break;
    const [id, t] = due;
    now = t.at;
    if (t.repeat) t.at += t.ms; else timers.delete(id);
    t.fn();
  }
  now = end;
}
class FakeDate extends Date { static now() { return now; } }

const sockets = [];
class FakeWebSocket {
  constructor() { this.readyState = 0; this.closed = false; sockets.push(this); }
  // Like a browser: onclose arrives later, often after a replacement socket exists.
  close() { if (!this.closed) { this.closed = true; addTimer(() => this.onclose && this.onclose(), 0, false); } }
  open() { this.readyState = 1; this.onopen(); }
  push(type) { this.onmessage({ data: JSON.stringify({ type }) }); }
  drop() { this.readyState = 3; this.closed = true; this.onclose(); }
}
const last = () => sockets[sockets.length - 1];
const live = () => sockets.filter((s) => !s.closed).length;

const listeners = []; const markers = {}; let hidden = false;
const doc = new Proxy(absorb(), {
  get(t, p) {
    if (p === 'hidden') return hidden;
    if (p === 'addEventListener') return (type, fn) => listeners.push([type, fn]);
    // Only a stale marker exists, so the core starts no sidebar subscription of its own.
    if (p === 'getElementById') return (id) => (id.endsWith('-stale') ? (markers[id] ||= marker()) : null);
    return t[p];
  },
});
const marker = () => {
  const el = { hidden: true, textContent: '' };
  el.classList = { toggle: (_c, on) => { el.hidden = on; } };
  return el;
};
const markerHidden = (key) => markers[key + '-stale'].hidden;
const setHidden = (value) => { hidden = value; listeners.forEach(([t, fn]) => t === 'visibilitychange' && fn()); };

const ctx = {
  console: { log() {}, warn() {}, error() {} }, Date: FakeDate, URL, Headers, Response, Request, CustomEvent,
  setTimeout: (fn, ms) => addTimer(fn, ms || 0, false), clearTimeout: (id) => timers.delete(id),
  setInterval: (fn, ms) => addTimer(fn, ms, true), clearInterval: (id) => timers.delete(id),
  requestAnimationFrame() {}, localStorage: absorb(), sessionStorage: absorb(), navigator: absorb(),
  location: { protocol: 'http:', host: 'localhost:8111' }, WebSocket: FakeWebSocket, EventSource: absorb(),
  getComputedStyle: () => ({ getPropertyValue: () => '' }), fetch: () => new Promise(() => {}),
  document: doc, SOVA_DISPLAY: JSON.parse(process.env.SOVA_DISPLAY_JSON),
};
ctx.window = ctx;
vm.createContext(ctx);
vm.runInContext(fs.readFileSync(bundlePath, 'utf8'), ctx);
timers.clear();

const calls = { opens: 0, polls: 0 };
const subscribe = (more) => ctx.subscribeSovaSocket(
  { onOpen: () => { calls.opens += 1; }, onFallbackPoll: () => { calls.polls += 1; }, ...more });

const scenarios = {
  shared() {
    const first = subscribe(); const second = subscribe();
    last().open();
    first.unsubscribe();
    const afterFirst = live();
    second.unsubscribe();
    return { built: sockets.length, afterFirst, afterLast: live() };
  },
  dropped() {
    subscribe();
    last().open();
    last().drop();
    const atOnce = calls.polls;
    advance(60000);
    const whileDown = calls.polls;
    last().open();
    for (let i = 0; i < 6; i++) { advance(10000); last().push('status_update'); }
    return { atOnce, whileDown, afterReconnect: calls.polls, catchUps: calls.opens };
  },
  hiddenTab() {
    subscribe();
    last().open();
    setHidden(true);
    advance(60000);
    const away = { live: live(), built: sockets.length, polls: calls.polls };
    setHidden(false);
    last().open();
    // A quick hide and show: the old socket's late onclose must not touch the new one.
    setHidden(true); setHidden(false); advance(0);
    last().open();
    advance(10000);
    return { away, back: { live: live(), built: sockets.length, polls: calls.polls, catchUps: calls.opens } };
  },
  silent() {
    subscribe();
    last().open();
    advance(19000);
    const at19s = sockets[0].closed;
    advance(7000);
    return { at19s, at26s: sockets[0].closed, reconnected: sockets.length > 1 };
  },
  stale() {
    subscribe({ freshnessKey: 'cards' });
    last().open();
    ctx.markRefresh('cards', true, 60000);
    const others = ['feed', 'activity', 'status_unavailable', 'handoff_unavailable'];
    for (let i = 0; i < 7; i++) { advance(10000); others.forEach((type) => last().push(type)); }
    const duringOutage = markerHidden('cards');
    last().push('status_update');
    return { duringOutage, afterOwnData: markerHidden('cards') };
  },
};
process.stdout.write(JSON.stringify(scenarios[scenario]()));
"""


@pytest.mark.parametrize(
    ("scenario", "expected"),
    [
        pytest.param("shared", {"built": 1, "afterFirst": 1, "afterLast": 0}, id="one-socket-until-the-last-leaves"),
        # Polls at the drop, then after 30 s and 60 s, and stops once a socket opens again.
        pytest.param(
            "dropped",
            {"atOnce": 1, "whileDown": 3, "afterReconnect": 3, "catchUps": 2},
            id="a-drop-polls-and-reconnects",
        ),
        pytest.param(
            "hiddenTab",
            {
                "away": {"live": 0, "built": 1, "polls": 0},
                "back": {"live": 1, "built": 3, "polls": 0, "catchUps": 3},
            },
            id="a-hidden-tab-closes-and-returning-catches-up",
        ),
        # A half-open socket never fires onclose; the server pushes every 2 s, so 20 s of silence means dead.
        pytest.param("silent", {"at19s": False, "at26s": True, "reconnected": True}, id="a-silent-socket-is-replaced"),
        # Other messages prove that the socket is up, not that this data is current.
        pytest.param("stale", {"duringOutage": False, "afterOwnData": True}, id="only-its-own-data-counts-as-fresh"),
    ],
)
def test_shared_socket(scenario: str, expected: dict[str, object]) -> None:
    result = subprocess.run(
        ["node", "-e", _HARNESS, str(core_js_bundle()), scenario],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
        env={**os.environ, "SOVA_DISPLAY_JSON": json.dumps(display_payload())},
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == expected
