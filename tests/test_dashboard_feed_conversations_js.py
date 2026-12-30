"""The feed panel's conversation tabs (``static/js/feed/conversations.js``, issue #1544), run under node against stub
globals: the tab strip, a conversation's messages, the shared status socket and streamed deltas. A missing `node`
skips locally but fails under CI (the same rule as `test_dashboard_feed_activity_js.py`)."""

from __future__ import annotations

import html
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.conftest import DASHBOARD_DIR

_MODULE = DASHBOARD_DIR / "static" / "js" / "feed" / "conversations.js"

_MARKDOWN_JS = DASHBOARD_DIR / "static" / "js" / "core" / "markdown.js"

_HARNESS = r"""
import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

const out = {};
const sockets = [];
const fetches = [];
const elements = {};
function el(id) {
  const listeners = {};
  return { id, hidden: false, innerHTML: '', value: '', placeholder: '', scrollTop: 0, scrollHeight: 0, clientHeight: 0,
           disabled: false, listeners, attrs: {}, addEventListener(t, fn) { listeners[t] = fn; }, focus() {},
           setAttribute(k, v) { this.attrs[k] = v; } };
}
for (const id of ['feed-panel', 'feed-input-form', 'feed-tabs', 'feed-list', 'feed-conversation', 'feed-past', 'feed-input']) {
  elements[id] = el(id);
}
const g = globalThis;
g.window = { SOVA_PROJECT_SLUG: '' };
g.document = { getElementById: (id) => elements[id] || null };
g.apiUrl = (p) => '/api' + p;
g.escapeHtml = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
g.sovaBtn = (label, opts) => '<button' + Object.entries(opts.attrs || {}).map(([k, v]) => ' ' + k + '="' + v + '"').join('') + '>' + label + '</button>';
g.safeStorageGet = () => null;
g.safeStorageSet = () => {};
g.showToast = () => {};
g.sovaConfirm = async () => true;
g.subscribeSovaSocket = (opts) => { sockets.push(opts); return { unsubscribe() {} }; };
const conversation = {
  id: 7, title: 'Why <b>failed</b>?', issue_number: null, status: 'open', running: true, total_cost_usd: '0',
  messages: [
    { id: 1, conversation_id: 7, role: 'user', content: 'Why <b>failed</b>?', tools: [], status: 'done', cost_usd: '0' },
    { id: 2, conversation_id: 7, role: 'assistant', content: '', tools: [], status: 'running', cost_usd: '0' },
  ],
};
g.fetch = (url, opts) => {
  fetches.push([url, opts && opts.method]);
  const body = url === '/api/conversations'
    ? { open: [{ ...conversation, messages: undefined }], past: [], running: 1 }
    : JSON.parse(JSON.stringify(conversation));
  return Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve(body) });
};

// The real core/markdown.js over a small stand-in for marked that keeps its contract: a lexer that gives raw HTML its
// own tokens (and flags the text after an inline <script> as already escaped), walkTokens before rendering, raw HTML
// written through and text escaped. The stand-in DOMPurify changes nothing, so what is safe here is safe before it.
function inlineTokens(src) {
  const re = /(\*\*(.+?)\*\*)|(`([^`]+)`)|(\[([^\]]+)\]\(([^)\s]+)\))|(<\/?[a-z][^>]*>)/gi;
  const tokens = [];
  let at = 0;
  let raw = false;
  const text = (t) => { if (t) tokens.push({ type: 'text', text: t, escaped: raw }); };
  for (const x of src.matchAll(re)) {
    text(src.slice(at, x.index));
    at = x.index + x[0].length;
    if (x[1]) tokens.push({ type: 'strong', text: x[2] });
    else if (x[3]) tokens.push({ type: 'codespan', text: x[4] });
    else if (x[5]) tokens.push({ type: 'link', text: x[6], href: x[7] });
    else { tokens.push({ type: 'html', block: false, text: x[0] }); raw = /^<script/i.test(x[0]); }
  }
  text(src.slice(at));
  return tokens;
}
function blockTokens(src) {
  const fence = src.indexOf('```');
  if (fence >= 0) return [...blockTokens(src.slice(0, fence)), { type: 'code', text: src.slice(fence + 3).trim() }];
  return src.split(/\n{2,}/).filter((b) => b.trim()).map((b) => {
    if (/^<script\b/i.test(b)) return { type: 'html', block: true, text: b };
    if (/^- /.test(b)) return { type: 'list', items: b.split('\n').map((l) => ({ tokens: inlineTokens(l.slice(2)) })) };
    return { type: 'paragraph', tokens: inlineTokens(b) };
  });
}
const mdDraw = {
  text: (t) => (t.escaped ? t.text : g.escapeHtml(t.text)), html: (t) => t.text,
  strong: (t) => '<strong>' + g.escapeHtml(t.text) + '</strong>', codespan: (t) => '<code>' + g.escapeHtml(t.text) + '</code>',
  link: (t) => '<a href="' + g.escapeHtml(t.href) + '">' + g.escapeHtml(t.text) + '</a>',
  code: (t) => '<pre><code>' + g.escapeHtml(t.text) + '</code></pre>',
  paragraph: (t) => '<p>' + mdAll(t.tokens) + '</p>',
  list: (t) => '<ul>' + t.items.map((i) => '<li>' + mdAll(i.tokens) + '</li>').join('') + '</ul>',
};
const mdAll = (tokens) => tokens.map((t) => mdDraw[t.type](t)).join('');
const mdWalk = (tokens, fn) => tokens.forEach((t) => { fn(t); mdWalk(t.tokens || [], fn); (t.items || []).forEach((i) => mdWalk(i.tokens, fn)); });
const purifyConfigs = [];
g.window.marked = g.marked = { use() {}, parse(src, opts) {
  const tokens = blockTokens(src);
  if (opts && opts.walkTokens) mdWalk(tokens, opts.walkTokens);
  return mdAll(tokens);
} };
g.window.DOMPurify = g.DOMPurify = { sanitize(html, config) { purifyConfigs.push(config); return html; } };
(0, eval)(readFileSync(process.argv[3], 'utf8'));

const m = await import(pathToFileURL(process.argv[2]).href);
const answerHtml = (fields) => m.conversationHtml({ meta: { id: 7, title: 'T' }, messages: [
  { id: 2, conversation_id: 7, role: 'assistant', content: '', tools: [], status: 'done', cost_usd: '0', ...fields }] });
out.formatted = answerHtml({ content: '**Why:** see `sova status`\n\n- first\n- second\n\n[the run](https://example.com/r)' });
out.htmlAsText = answerHtml({ content: '<script>alert(1)</script>\n\nnow <img src=x onerror=alert(2)> and <script>alert(3) <img src=y onerror=alert(4) ' });
out.dataAttrsDropped = purifyConfigs.length > 0 && purifyConfigs.every((c) => c && c.ALLOW_DATA_ATTR === false);
out.operatorText = m.conversationHtml({ meta: { id: 7, title: 'T' }, messages: [
  { id: 1, conversation_id: 7, role: 'user', content: '**bold** <b>x</b>\n- one', tools: [], status: 'done', cost_usd: '0' }] });
// What each unfinished answer shows outside its rendered box, with an unclosed code fence and with no text at all.
const partial = 'So far:\n\n```\nsova status';
const box = '<div class="feed-msg-md">' + renderMarkdown(partial, { untrusted: true, htmlAsText: true }) + '</div>';
out.unfinished = {};
for (const status of ['running', 'stopped', 'failed']) {
  const fields = { status, tools: ['[mcp__sova__sova_status]'], cost_usd: '0.12', error: status === 'failed' ? 'Timed out' : '' };
  const withText = answerHtml({ ...fields, content: partial });
  out.unfinished[status] = { boxed: withText.includes(box), around: withText.replace(box, '|'), empty: answerHtml(fields) };
}
const tabs = m.tabsHtml([{ id: 7, title: '<img>', issue_number: '42', running: true }], 7, 2);
out.tabsEscaped = !tabs.includes('<img>') && tabs.includes('&lt;img&gt;');
out.tabOrder = [tabs.indexOf('data-conv-tab="activity"'), tabs.indexOf('data-conv-tab="7"'), tabs.indexOf('data-conv-tab="past"')];
out.runningTab = tabs.includes('is-running');
out.tabsWired = tabs.includes('id="feed-tab-7" aria-controls="feed-conversation"')
  && tabs.includes('id="feed-tab-activity" aria-controls="feed-list"') && tabs.includes('id="feed-tab-past" aria-controls="feed-past"');
const broken = m.conversationHtml({ meta: conversation, messages: null, loadError: 'Request failed (503)' });
out.loadErrorShown = broken.includes('Request failed (503)') && broken.includes('data-conv-action="retry"') && !broken.includes('Loading...');
const running = m.conversationHtml({ meta: conversation, messages: conversation.messages });
out.stopShown = running.includes('data-conv-action="stop"');
out.messageEscaped = !running.includes('<b>failed</b>');
const failed = m.conversationHtml({ meta: conversation, messages: [{ ...conversation.messages[1], status: 'failed', error: 'Timed out after 600s' }] });
out.failureShown = failed.includes('Timed out after 600s');

m.init();
out.subscribed = sockets.length;
sockets[0].onOpen();
await new Promise((r) => setTimeout(r, 20));
elements['feed-tabs'].innerHTML.includes('data-conv-tab="7"') && (out.tabRestored = true);
elements['feed-panel'].listeners.click({ target: { closest: (sel) => sel === '[data-conv-action]'
  ? { getAttribute: (k) => ({ 'data-conv-action': 'show', 'data-conv-tab': '7' })[k] } : null }, preventDefault() {} });
await new Promise((r) => setTimeout(r, 20));
out.active = m.activeTab();
sockets[0].onMessage({ type: 'conversation', event: 'tool', conversation_id: 7, message_id: 2, text: '[mcp__sova__sova_status]' });
sockets[0].onMessage({ type: 'conversation', event: 'text', conversation_id: 7, message_id: 2, text: 'Streamed answer' });
sockets[0].onMessage({ type: 'conversation', event: 'text', conversation_id: 99, message_id: 5, text: 'Other conversation' });
const view = elements['feed-conversation'].innerHTML;
out.panelLabelled = elements['feed-conversation'].attrs['aria-labelledby'] === 'feed-tab-7';
// Two detail requests race: the older one (a running snapshot) answers last and must not replace the newer one.
const pending = [];
g.fetch = (url) => new Promise((resolve) => pending.push({ url, resolve }));
sockets[0].onMessage({ type: 'conversation', event: 'turn_finished', conversation_id: 7, message_id: 2 });
sockets[0].onMessage({ type: 'conversation', event: 'turn_finished', conversation_id: 7, message_id: 2 });
const details = pending.filter((p) => p.url === '/api/conversations/7');
const reply = (body) => ({ ok: true, status: 200, json: () => Promise.resolve(body) });
const done = JSON.parse(JSON.stringify(conversation));
done.messages[1] = { ...done.messages[1], status: 'done', content: 'Final answer' };
details[1].resolve(reply(done));
await new Promise((r) => setTimeout(r, 20));
details[0].resolve(reply(JSON.parse(JSON.stringify(conversation))));
await new Promise((r) => setTimeout(r, 20));
out.staleIgnored = elements['feed-conversation'].innerHTML.includes('Final answer');
out.streamed = view.includes('Streamed answer') && view.includes('[mcp__sova__sova_status]');
out.otherIgnored = !view.includes('Other conversation');
// A second submit while the first request is pending sends nothing more.
const posts = [];
let finishPost;
g.fetch = (url, opts) => {
  if (opts && opts.method === 'POST') {
    posts.push(url);
    return new Promise((resolve) => { finishPost = () => resolve({ ok: false, status: 409, json: () => Promise.resolve({ detail: 'busy' }) }); });
  }
  return Promise.resolve(reply(JSON.parse(JSON.stringify(done))));
};
elements['feed-input'].value = 'hello';
elements['feed-input-form'].listeners.submit({ preventDefault() {} });
elements['feed-input-form'].listeners.submit({ preventDefault() {} });
out.sentOnce = posts.length === 1;
finishPost();
await new Promise((r) => setTimeout(r, 20));
// A stop request that fails gives its button back.
const stopButton = { disabled: false, getAttribute: (k) => ({ 'data-conv-action': 'stop', 'data-conv-id': '7' })[k] };
g.fetch = () => Promise.resolve({ ok: false, status: 500, json: () => Promise.resolve({ detail: 'down' }) });
elements['feed-panel'].listeners.click({ target: { closest: (sel) => sel === '[data-conv-action]' ? stopButton : null }, preventDefault() {} });
out.stopDisabledWhilePending = stopButton.disabled === true;
await new Promise((r) => setTimeout(r, 20));
out.stopReenabled = stopButton.disabled === false;
console.log(JSON.stringify(out));
"""  # noqa: E501 (embedded JavaScript, wrapped by its own style)


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> dict:
    if shutil.which("node") is None:
        if os.environ.get("CI"):
            pytest.fail("node is required in CI: it runs the conversation tab module tests")
        pytest.skip("node is required to run the conversation tab module tests")
    script: Path = tmp_path_factory.mktemp("feed_conversations") / "harness.mjs"
    script.write_text(_HARNESS, encoding="utf-8")
    proc = subprocess.run(
        ["node", str(script), str(_MODULE), str(_MARKDOWN_JS)], capture_output=True, text=True, timeout=60, check=False
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def test_the_strip_puts_activity_first_and_past_last_and_escapes_titles(run: dict) -> None:
    first, conversation, past = run["tabOrder"]
    assert 0 <= first < conversation < past
    assert run["tabsEscaped"]
    assert run["runningTab"]


def test_each_tab_controls_its_panel_and_the_shown_conversation_names_its_tab(run: dict) -> None:
    assert run["tabsWired"]
    assert run["panelLabelled"]


def test_a_failed_first_load_shows_the_reason_and_a_retry(run: dict) -> None:
    assert run["loadErrorShown"]


def test_an_older_detail_response_never_replaces_a_newer_one(run: dict) -> None:
    assert run["staleIgnored"]


def test_a_running_turn_offers_stop_and_a_failed_one_shows_its_reason(run: dict) -> None:
    assert run["stopShown"]
    assert run["messageEscaped"]
    assert run["failureShown"]


def test_an_answer_is_formatted_and_the_operators_message_is_not(run: dict) -> None:
    answer = run["formatted"]
    assert "<strong>Why:</strong>" in answer
    assert "<code>sova status</code>" in answer
    assert "<li>first</li><li>second</li>" in answer
    assert '<a href="https://example.com/r">the run</a>' in answer
    assert '<div class="feed-msg-text">**bold** &lt;b&gt;x&lt;/b&gt;\n- one</div>' in run["operatorText"]


def test_html_in_an_answer_is_shown_as_text_and_never_reaches_the_page_as_markup(run: dict) -> None:
    answer = run["htmlAsText"]
    assert "<script" not in answer
    assert "<img" not in answer
    for shown in ("<script>alert(1)</script>", "<img src=x onerror=alert(2)>", "<script>alert(3) <img src=y onerror"):
        assert html.escape(shown) in answer
    assert run["dataAttrsDropped"], "an answer must not carry a data attribute the click handlers act on"


def test_a_marked_upgrade_asks_for_the_token_contract_to_be_checked_again() -> None:
    """The harness stands in for marked, so only this fails when the pinned version moves on from the one relied on."""
    head = (DASHBOARD_DIR / "templates" / "_head.html").read_text(encoding="utf-8")
    pinned = re.search(r"/marked@([\d.]+)/", head)
    relied_on = re.search(r"tokens of marked ([\d.]+) ", _MARKDOWN_JS.read_text(encoding="utf-8"))
    assert pinned
    assert relied_on
    assert pinned[1] == relied_on[1], "check _htmlTokenAsText() against the new marked, then update its comment"


@pytest.mark.parametrize(
    ("status", "shown"),
    [("running", 'data-conv-action="stop"'), ("stopped", ">Stopped<"), ("failed", ">Timed out<")],
)
def test_an_unfinished_answer_keeps_its_status_lines_outside_the_rendered_text(
    run: dict, status: str, shown: str
) -> None:
    result = run["unfinished"][status]
    assert result["boxed"], "an unclosed code fence is closed inside the answer's own box"
    before, after = result["around"].split("|")
    assert "[mcp__sova__sova_status]" in before
    assert shown in after
    assert "$0.12" in after
    assert "feed-msg-md" not in result["empty"]
    for line in ("[mcp__sova__sova_status]", shown, "$0.12"):
        assert line in result["empty"]


def test_the_module_uses_the_shared_socket_and_restores_open_tabs(run: dict) -> None:
    assert run["subscribed"] == 1
    assert run["tabRestored"]
    assert run["active"] == 7


def test_deltas_apply_only_to_the_conversation_they_name(run: dict) -> None:
    assert run["streamed"]
    assert run["otherIgnored"]


def test_a_second_submit_while_one_is_pending_sends_nothing_more(run: dict) -> None:
    assert run["sentOnce"]


def test_a_failed_stop_gives_its_button_back(run: dict) -> None:
    assert run["stopDisabledWhilePending"]
    assert run["stopReenabled"]


# Proposed actions (issue #1545): the confirm card's states, one request per click, and the server's answer applied.
_PROPOSAL_HARNESS = r"""
import { pathToFileURL } from 'node:url';

const out = {};
const sockets = [];
const posts = [];
const toasts = [];
const elements = {};
function el(id) {
  return { id, hidden: false, innerHTML: '', value: '', placeholder: '', scrollTop: 0, scrollHeight: 0, clientHeight: 0,
           disabled: false, listeners: {}, attrs: {}, addEventListener(t, fn) { this.listeners[t] = fn; }, focus() {},
           setAttribute(k, v) { this.attrs[k] = v; } };
}
for (const id of ['feed-panel', 'feed-input-form', 'feed-tabs', 'feed-list', 'feed-conversation', 'feed-past', 'feed-input']) {
  elements[id] = el(id);
}
const g = globalThis;
g.window = { SOVA_PROJECT_SLUG: '' };
g.document = { getElementById: (id) => elements[id] || null };
g.apiUrl = (p) => '/api' + p;
g.escapeHtml = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
g.sovaBtn = (label, opts) => '<button' + (opts.disabled ? ' disabled' : '') + Object.entries(opts.attrs || {}).map(([k, v]) => ' ' + k + '="' + v + '"').join('') + '>' + g.escapeHtml(label) + '</button>';
g.renderMarkdown = (t) => '<p>' + g.escapeHtml(t) + '</p>';
g.badgeHtml = (label, opts) => '<span class="sova-badge ' + opts.color + '">' + g.escapeHtml(label) + '</span>';
g.safeStorageGet = () => '7';
g.safeStorageSet = () => {};
g.showToast = (msg, kind) => toasts.push([msg, kind]);
g.sovaConfirm = async () => true;
g.subscribeSovaSocket = (opts) => { sockets.push(opts); return { unsubscribe() {} }; };

const preview = { summary: 'Clean up after #42', lines: ['Remove worktree /w/42 (feat/issue-42)', 'Delete local branch feat/issue-42'],
                  blocked: '', facts: {}, fingerprint: 'fp1' };
const proposal = { id: 3, conversation_id: 7, message_id: 2, kind: 'cleanup_after_run', label: 'Clean up',
                   params: { issue: '42' }, reason: 'Merged <b>then</b> failed', preview, status: 'pending', notice: '',
                   outcome: '', result: {}, warning: '', decided_by: '' };
const conversation = {
  id: 7, title: 'Why?', issue_number: '42', status: 'open', running: false, total_cost_usd: '0',
  messages: [
    { id: 1, conversation_id: 7, role: 'user', content: 'Why?', tools: [], status: 'done', cost_usd: '0' },
    { id: 2, conversation_id: 7, role: 'assistant', content: 'It merged, then failed.', tools: [], status: 'done', cost_usd: '0' },
  ],
  proposals: [proposal],
};
const reply = (body, status = 200) => ({ ok: status < 400, status, json: () => Promise.resolve(body) });
let answer = null;
g.fetch = (url, opts) => {
  if (opts && opts.method === 'POST') {
    posts.push([url, opts.body ? JSON.parse(opts.body) : null]);
    return new Promise((resolve) => { answer = resolve; });
  }
  const body = url === '/api/conversations'
    ? { open: [{ ...conversation, messages: undefined, proposals: undefined }], past: [], running: 0 }
    : JSON.parse(JSON.stringify(conversation));
  return Promise.resolve(reply(body));
};
const tick = () => new Promise((r) => setTimeout(r, 20));

const m = await import(pathToFileURL(process.argv[2]).href);
const pending = m.proposalHtml(proposal, false);
out.pendingCard = pending.includes('Clean up after #42') && pending.includes('Confirming will')
  && pending.includes('Remove worktree /w/42 (feat/issue-42)') && pending.includes('data-conv-action="proposal-confirm"')
  && pending.includes('data-conv-action="proposal-dismiss"') && !pending.includes(' disabled');
out.reasonEscaped = pending.includes('Merged &lt;b&gt;then&lt;/b&gt; failed') && !pending.includes('<b>then</b>');
const blocked = m.proposalHtml({ ...proposal, preview: { ...preview, blocked: 'It has uncommitted changes' } }, false);
// Blocked: the card says why, and its button asks the server to check again instead of being a dead end.
out.blockedCard = blocked.includes('Cannot run now: It has uncommitted changes') && /<button data-conv-action="proposal-confirm"[^>]*>Check again</.test(blocked)
  && !blocked.includes('>Clean up<');
const busy = m.proposalHtml(proposal, 'run');
out.busyCard = busy.includes('Running') && !busy.includes('proposal-confirm');
// A dismiss in flight never reads as running.
const dismissing = m.proposalHtml(proposal, 'dismiss');
out.dismissingCard = dismissing.includes('Dismissing...') && !dismissing.includes('Running') && !dismissing.includes('<button');
const failed = m.proposalHtml({ ...proposal, status: 'failed', outcome: 'Nothing was removed; skipped: dirty' }, false);
out.failedCard = failed.includes('Failed') && failed.includes('Nothing was removed; skipped: dirty') && !failed.includes('<button');
const done = m.proposalHtml({ ...proposal, status: 'executed', warning: 'Removed /w/42; failed: branch', decided_by: 'octo' }, false);
out.doneCard = done.includes('Done') && done.includes('Removed /w/42; failed: branch') && done.includes('Confirmed by octo') && !done.includes('<button');
const dismissed = m.proposalHtml({ ...proposal, status: 'dismissed', decided_by: 'octo' }, false);
out.dismissedCard = dismissed.includes('Dismissed by octo') && !dismissed.includes('<button');
const draft = { ...proposal, kind: 'file_issue', label: 'File',
  params: { title: 'Fix <gc>', body: '## Objective\n<script>x</script>', labels: ['type: bug'], comment_on: null },
  preview: { ...preview, summary: 'File issue: Fix <gc>', lines: ['Quality score 6/8 (filing needs 4)', 'Overlaps open issue #9: Worktree gc is slow'],
             facts: { overlap: [[9, 'Worktree gc is slow']] } } };
const draftCard = m.proposalHtml(draft, false);
out.draftCard = draftCard.includes('Draft issue') && draftCard.includes('Fix &lt;gc&gt;') && draftCard.includes('&lt;script&gt;')
  && !draftCard.includes('<script>') && draftCard.includes('Quality score 6/8 (filing needs 4)')
  && draftCard.includes('Overlaps open issue #9') && draftCard.includes('Add to #9 as a comment instead')
  && draftCard.includes('data-comment-on="9"');
// A draft under the quality bar cannot be filed: the card says why and offers a re-check, never the File button.
const lowDraft = m.proposalHtml({ ...draft, preview: { ...draft.preview, blocked: 'Quality score 2/8 (filing needs 4)' } }, false);
out.lowDraftCard = lowDraft.includes('Cannot run now: Quality score 2/8 (filing needs 4)') && lowDraft.includes('>Check again<')
  && !lowDraft.includes('>File<');
// A draft the user expanded stays expanded across a re-render.
out.draftKeyed = draftCard.includes('data-draft-id="3"') && !/<details[^>]* open/.test(draftCard);
// A comment proposal shows the exact text it posts, escaped, and the issue it goes to; it offers no other target.
const commentCard = m.proposalHtml({ ...draft, params: { ...draft.params, body: 'Same <i>root</i> cause', comment_on: 9 },
  preview: { ...preview, summary: 'Comment on #9', facts: {} } }, false);
out.commentCard = commentCard.includes('Comment to post on #9') && commentCard.includes('Same &lt;i&gt;root&lt;/i&gt; cause')
  && !commentCard.includes('<i>root</i>') && !commentCard.includes('Draft issue') && !commentCard.includes('as a comment instead');

m.init();
sockets[0].onOpen();
await tick();
const view = elements['feed-conversation'].innerHTML;
out.cardUnderItsAnswer = view.indexOf('It merged, then failed.') < view.indexOf('Clean up after #42');

function click(action, extra) {
  const attrs = { 'data-conv-action': action, 'data-conv-id': '7', 'data-proposal-id': '3', ...(extra || {}) };
  const button = { disabled: false, getAttribute: (k) => attrs[k] };
  elements['feed-panel'].listeners.click({ target: { closest: (sel) => sel === '[data-conv-action]' ? button : null }, preventDefault() {} });
  return button;
}
// Two clicks while the first confirm is in flight send one request, with the fingerprint the card showed.
const first = click('proposal-confirm');
click('proposal-confirm');
click('proposal-dismiss');
out.oneRequest = posts.length === 1 && posts[0][0] === '/api/conversations/7/proposals/3/confirm'
  && posts[0][1].fingerprint === 'fp1' && first.disabled === true;
out.runningWhileInFlight = elements['feed-conversation'].innerHTML.includes('Running');
// A catch-up fetch answers while the confirm is in flight and replaces the conversation object the click saw: the
// confirm's answer must still land on the card shown.
sockets[0].onMessage({ type: 'conversation', event: 'turn_finished', conversation_id: 7, message_id: 2 });
await tick();
// The server says the preview changed: the card shows the new one, still pending, and confirming sends its fingerprint.
const changed = { ...proposal, notice: 'What this would do has changed; review the new preview',
                  preview: { ...preview, lines: ['Skip /w/42: it has uncommitted changes'], blocked: 'Nothing of #42 can be removed', fingerprint: 'fp2' } };
answer(reply({ outcome: 'changed', proposal: changed }));
await tick();
const after = elements['feed-conversation'].innerHTML;
out.changedShown = after.includes('What this would do has changed') && after.includes('Skip /w/42: it has uncommitted changes')
  && after.includes('Cannot run now: Nothing of #42 can be removed');
out.changedToast = toasts.some(([msg, kind]) => kind === 'warning');
// A comment-instead click sends the target; a 409 shows the server's reason and reloads the card.
click('proposal-comment', { 'data-comment-on': '9' });
out.commentSent = posts.length === 2 && posts[1][1].comment_on === 9 && posts[1][1].fingerprint === 'fp2';
answer(reply({ detail: 'This action is already executed; nothing more was done' }, 409));
await tick();
out.conflictToast = toasts.some(([msg, kind]) => kind === 'error' && msg.includes('already executed'));
// A socket message with a decided copy wins over the pending one, and an older pending copy never undoes it.
sockets[0].onMessage({ type: 'conversation', event: 'proposal', conversation_id: 7, proposal: { ...proposal, status: 'executed', decided_by: 'octo' } });
sockets[0].onMessage({ type: 'conversation', event: 'proposal', conversation_id: 7, proposal: { ...proposal } });
out.decidedKept = elements['feed-conversation'].innerHTML.includes('Confirmed by octo');
// A catch-up fetch that answers with an older pending copy does not undo the decided card either.
sockets[0].onMessage({ type: 'conversation', event: 'turn_finished', conversation_id: 7, message_id: 2 });
await tick();
out.decidedKeptAfterFetch = elements['feed-conversation'].innerHTML.includes('Confirmed by octo');
// A card the socket delivered after a catch-up fetch read the database stays when that fetch answers without it.
sockets[0].onMessage({ type: 'conversation', event: 'proposal', conversation_id: 7,
  proposal: { ...proposal, id: 4, preview: { ...preview, summary: 'Start a run on #43' } } });
sockets[0].onMessage({ type: 'conversation', event: 'turn_finished', conversation_id: 7, message_id: 2 });
await tick();
out.lateCardKeptAfterFetch = elements['feed-conversation'].innerHTML.includes('Start a run on #43');
// A page that asks on the user's behalf (the Work page's Ask SOVA): one bound conversation, its first question sent.
posts.length = 0;
const asking = m.startConversation(42, 'What are my options?');
out.askPosted = JSON.stringify(posts) === JSON.stringify([['/api/conversations', { issue: '42', message: 'What are my options?' }]]);
answer(reply({ conversation: { id: 9, title: 'What are my options?', issue_number: '42', status: 'open' },
               turn: { user_message: { id: 20, conversation_id: 9, role: 'user', content: 'What are my options?', status: 'done' },
                       assistant_message: { id: 21, conversation_id: 9, role: 'assistant', content: '', status: 'running' } } }));
await asking;
out.askShown = m.activeTab() === 9 && elements['feed-conversation'].innerHTML.includes('What are my options?')
  && elements['feed-tabs'].innerHTML.includes('is-running');
const refused = m.startConversation(43, 'And this one?').then(() => 'opened', (e) => e.message);
answer(reply({ detail: 'Two conversations already run' }, 409));
out.askRefused = [await refused, m.activeTab()];
console.log(JSON.stringify(out));
"""  # noqa: E501 (embedded JavaScript, wrapped by its own style)


@pytest.fixture(scope="module")
def cards(tmp_path_factory: pytest.TempPathFactory) -> dict:
    if shutil.which("node") is None:
        if os.environ.get("CI"):
            pytest.fail("node is required in CI: it runs the conversation tab module tests")
        pytest.skip("node is required to run the conversation tab module tests")
    script: Path = tmp_path_factory.mktemp("feed_proposals") / "harness.mjs"
    script.write_text(_PROPOSAL_HARNESS, encoding="utf-8")
    proc = subprocess.run(["node", str(script), str(_MODULE)], capture_output=True, text=True, timeout=60, check=False)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def test_a_pending_card_says_what_confirming_will_do_and_escapes_the_agents_text(cards: dict) -> None:
    assert cards["pendingCard"]
    assert cards["reasonEscaped"]
    assert cards["cardUnderItsAnswer"]


def test_a_blocked_card_says_why_and_offers_to_check_again(cards: dict) -> None:
    assert cards["blockedCard"]


def test_decided_cards_show_their_outcome_and_no_buttons(cards: dict) -> None:
    assert cards["busyCard"]
    assert cards["dismissingCard"]
    assert cards["failedCard"]
    assert cards["doneCard"]
    assert cards["dismissedCard"]


def test_a_drafted_issue_shows_the_draft_its_score_overlaps_and_the_comment_choice(cards: dict) -> None:
    assert cards["draftCard"]
    assert cards["lowDraftCard"]
    assert cards["draftKeyed"]


def test_a_comment_proposal_shows_the_text_it_posts_and_its_target(cards: dict) -> None:
    assert cards["commentCard"]


def test_a_confirm_is_sent_at_most_once_per_click(cards: dict) -> None:
    assert cards["oneRequest"]
    assert cards["runningWhileInFlight"]


def test_a_changed_preview_replaces_the_card_and_confirming_sends_the_new_fingerprint(cards: dict) -> None:
    assert cards["changedShown"]
    assert cards["changedToast"]
    assert cards["commentSent"]


def test_a_refused_decision_shows_the_servers_reason(cards: dict) -> None:
    assert cards["conflictToast"]


def test_a_decided_card_is_never_put_back_to_pending(cards: dict) -> None:
    assert cards["decidedKept"]
    assert cards["decidedKeptAfterFetch"]


def test_a_card_the_socket_delivered_survives_an_older_catch_up_fetch(cards: dict) -> None:
    assert cards["lateCardKeptAfterFetch"]


def test_a_page_can_open_a_bound_conversation_with_its_first_question_sent(cards: dict) -> None:
    assert cards["askPosted"]
    assert cards["askShown"]


def test_a_refused_question_reaches_the_page_and_opens_no_tab(cards: dict) -> None:
    assert cards["askRefused"] == ["Two conversations already run", 9]
