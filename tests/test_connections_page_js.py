"""The Connections page's shared OpenAI key control (static/js/pages/connections/, #1733), run under node.

The shipped core scripts and page modules run against a fake document that finds elements by id, so a test asserts on
what the page sends and on what it shows afterwards.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess

import pytest

from tests.core_js import STATIC_DIR, core_js_bundle

_HARNESS = r"""
import fs from 'node:fs';
import vm from 'node:vm';
const [core, pageDir, scenarioJson] = process.argv.slice(1);
const scenario = JSON.parse(scenarioJson);
const nothing = new Proxy(function () {}, {
  get: (_t, p) => (p === 'then' ? undefined : p === Symbol.toPrimitive ? () => '' : nothing),
  apply: () => nothing,
  set: () => true,
});
const elements = {};
const blank = () => ({ value: '', checked: false, className: '', textContent: '', innerHTML: '' });
const element = (id) => (elements[id] = elements[id] || blank());
let click = null;
let coreLoaded = false;  // the core's own controls (the sidebar) find nothing but stand-ins
const posts = [];
const body = new Proxy(nothing, {
  get: (_t, p) => (p === 'addEventListener' ? (type, fn) => { if (type === 'click') click = fn; } : nothing),
});
globalThis.document = new Proxy(nothing, {
  get: (_t, p) => {
    if (p === 'cookie') return '';
    if (p === 'getElementById') return coreLoaded ? element : () => nothing;
    if (p === 'body') return body;
    return nothing;
  },
});
Object.assign(globalThis, {
  window: globalThis, localStorage: nothing, sessionStorage: nothing, location: nothing,
  setTimeout: () => 0, setInterval: () => 0, requestAnimationFrame: () => 0,
  getComputedStyle: () => ({ getPropertyValue: () => '' }),
  fetch: async (url, init) => {
    const post = init && init.method === 'POST';
    if (!post && !String(url).endsWith('/connections')) return new Promise(() => {});  // the core's own polling
    if (post) posts.push({ url: String(url), body: JSON.parse(init.body) });
    const [status, answer] = post ? scenario.answer : [200, scenario.catalog];
    return new Response(JSON.stringify(answer), { status, headers: { 'content-type': 'application/json' } });
  },
});
vm.runInThisContext(fs.readFileSync(core, 'utf8'));
coreLoaded = true;
globalThis.showToast = () => ({});
const actions = await import('file://' + pageDir + '/../../components/actions.js');
const { loadCatalog } = await import('file://' + pageDir + '/catalog.js');
const controls = await import('file://' + pageDir + '/controls.js');
actions.init();
controls.init();
await loadCatalog();
element('apikey-openai').value = scenario.key;
element('apikey-shared-openai').checked = scenario.shared;
const attrs = { 'data-action': 'connections-save-api-key', 'data-args': '["openai"]' };
const button = { getAttribute: (n) => attrs[n], closest: () => button, tagName: 'BUTTON' };
click({ target: button, preventDefault() {}, stopPropagation() {} });
for (let i = 0; i < 50; i++) await new Promise((r) => setImmediate(r));
const cards = element('llm-provider-list').innerHTML;
console.log(JSON.stringify({ posts, cards, result: element('result-llm-openai') }));
"""


def _run(
    answer: tuple[int, dict], *, shared: bool = True, key: str = "sk-new", keyring: bool = True, **usage: object
) -> dict:
    if shutil.which("node") is None:
        if os.environ.get("CI"):
            pytest.fail("node is required in CI to run the Connections page modules")
        pytest.skip("node is required to run the Connections page modules")
    card = {
        "id": "openai",
        "label": "OpenAI",
        "active": True,
        "requires_model": True,
        "configured_model": "",
        "configured_api_base": "",
        "available": True,
        "detail": "",
    }
    shared_key = {
        "entry_exists": True,
        "in_use": True,
        "projects": [],
        "shadowed": [],
        "unreadable": [],
        "registry_readable": True,
    }
    catalog = {
        "llm_providers": [card],
        "runtimes": [],
        "api_key_configured": True,
        "keyring_available": keyring,
        "shared_key": {**shared_key, **usage},
    }
    scenario = {"answer": answer, "catalog": catalog, "shared": shared, "key": key}
    page = STATIC_DIR / "js" / "pages" / "connections"
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", _HARNESS, str(core_js_bundle()), str(page), json.dumps(scenario)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.splitlines()[-1])


def test_a_codex_failure_is_shown_beside_the_saved_key() -> None:
    codex = {"status": "failed", "detail": "keychain locked"}
    out = _run((200, {"status": "ok", "saved": True, "opted_in": True, "codex": codex}))
    assert out["posts"] == [
        {"url": "/api/settings/config/shared-key", "body": {"provider": "openai", "value": "sk-new"}}
    ]
    assert out["result"]["textContent"].startswith("Shared key saved. Codex CLI login failed: keychain locked.")
    assert "text-red-400" in out["result"]["className"]


def test_a_missing_codex_cli_is_not_a_problem() -> None:
    codex = {"status": "skipped", "detail": "the Codex CLI is not installed"}
    out = _run((200, {"status": "ok", "saved": True, "opted_in": True, "codex": codex}))
    assert (
        out["result"]["textContent"] == "Shared key saved, Codex CLI login not changed: the Codex CLI is not installed"
    )
    assert "text-red-400" not in out["result"]["className"]


def test_an_empty_field_switches_the_project_to_the_stored_key() -> None:
    out = _run((200, {"status": "ok", "saved": False, "opted_in": True, "codex": None}), key="")
    assert out["posts"][0]["body"] == {"provider": "openai", "value": ""}
    assert out["result"]["textContent"] == "This project now uses the shared key"
    assert "text-accent-green" in out["result"]["className"]


def test_a_refused_save_shows_the_servers_reason() -> None:
    out = _run((422, {"detail": "The OS keyring is not available"}))
    assert out["result"]["textContent"] == "The OS keyring is not available"


def test_unticked_saves_the_projects_own_key() -> None:
    out = _run((200, {"status": "ok"}), shared=False)
    assert out["posts"] == [
        {"url": "/api/settings/config", "body": {"key": "llm.api_key", "value": "sk-new", "provider": "openai"}}
    ]


def test_the_card_lists_users_and_unreadable_projects_escaped() -> None:
    out = _run((200, {}), projects=["rbac", "<b>x</b>"], unreadable=["gone"], registry_readable=False)
    assert "Shared key stored. Used by: rbac, &lt;b&gt;x&lt;/b&gt;. Settings unreadable: gone." in out["cards"]
    assert "may be incomplete" in out["cards"]
    assert "ChatGPT subscription login" in out["cards"]


@pytest.mark.parametrize(
    ("keyring", "in_use", "attributes"),
    [
        pytest.param(False, True, " checked", id="opted-in-can-opt-out-without-a-keyring"),
        pytest.param(False, False, " disabled", id="no-opt-in-without-a-keyring"),
        pytest.param(True, False, "", id="opt-in-with-a-keyring"),
    ],
)
def test_the_shared_box_without_a_keyring_only_allows_opting_out(keyring: bool, in_use: bool, attributes: str) -> None:
    out = _run((200, {}), keyring=keyring, in_use=in_use)
    assert f'<input type="checkbox" id="apikey-shared-openai"{attributes}>' in out["cards"]
