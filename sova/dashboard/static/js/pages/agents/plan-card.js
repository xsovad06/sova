import { actionAttrs, registerActions } from './actions.js';
import { loadBoard } from '../work/board.js';

// The plan the latest planner run stored: what SOVA starts next, what the operator starts next, what waits, and the
// issues proposed for the run's goal. Drawn from the server's copy on page load and when a planner run ends
// (loadAgents() in agent-cards.js), so a reload or a server restart shows the same plan. Its buttons replace the
// queue, copy a prompt and create issues; none of them starts an agent.

// The row of core/action-state.js the create button reports on, whichever plan is drawn by the time it ends.
var _CREATE_KEY = 'plan:create';

var _plan = null;
// The plan the boxes on the page belong to, so a redraw of the same one keeps what the operator unticked.
var _drawnPlan = null;
var _loadSeq = 0;
// What the last attempt to create each proposal of _notesPlan left to say, by position: [{ text, failed }].
var _notes = {};
var _notesPlan = null;
// The last load failed, so the drawn plan may be out of date: it creates nothing and orders nothing.
var _stale = false;

export async function loadPlan() {
  var host = document.getElementById('planner-plan');
  if (!host) return;
  var seq = ++_loadSeq;
  try {
    var res = await fetch(apiUrl('/agents/planner/plan'));
    if (!res.ok) throw new Error(await getErrorDetail(res, 'the server did not return it'));
    var data = await res.json();
    if (seq !== _loadSeq) return;
    _showPlan(data.plan);
    _setStale(false);
  } catch (e) {
    if (seq !== _loadSeq) return;
    // A drawn plan stays, with its unticked boxes and the issues this tab knows were created.
    if (_plan) {
      _setStale(true);
      document.getElementById('planner-plan-meta').textContent = 'Could not refresh the plan: ' + e.message;
      return;
    }
    // An unreadable plan must not look like no plan.
    renderSectionError('planner-plan-body', 'Could not load the plan: ' + e.message);
    document.getElementById('planner-plan-meta').textContent = '';
    host.classList.remove('hidden');
  }
}

// The order button's row. One per plan: a refusal says to run the planner again, so it must not follow to the new plan.
function _orderKey(plan) {
  return 'plan:order:' + plan.run_id + ':' + plan.started_at;
}

function _setStale(stale) {
  _stale = stale;
  _syncButtons();
}

function _syncButtons() {
  var create = document.getElementById('planner-create');
  if (create) create.disabled = _stale || actionIsRunning(_CREATE_KEY);
  var order = document.getElementById('planner-order');
  // An empty track would clear the queue.
  if (order) order.disabled = _stale || !_plan || !_plan.sova_track.length || actionIsRunning(_orderKey(_plan));
}

// The running state and result of the card's actions, each under its button. Written only when it changed: the
// listener also runs for every other row of the page.
function _drawStatus() {
  document.querySelectorAll('#planner-plan-body [data-plan-status]').forEach(function(el) {
    var html = actionStatusHtml(el.getAttribute('data-plan-status'));
    if (el._drawn === html) return;
    el._drawn = html;
    el.innerHTML = html;
  });
  _syncButtons();
}

function _status(key) {
  return '<div class="mt-1 text-xs min-w-0 break-words" data-plan-status="' + escapeHtml(key) + '"></div>';
}

function _isSamePlan(a, b) {
  return !!a && !!b && a.run_id === b.run_id && a.started_at === b.started_at;
}

// Every tab return loads the plan again, so an unchanged one is not redrawn: that would close the corrections and
// scroll the lists back to the top.
function _showPlan(plan) {
  if (_isSamePlan(_plan, plan)) {
    var known = _plan.proposals;
    // This tab can know of a created issue the stored plan does not name: one being recorded, or one that could not be.
    plan.proposals.forEach(function(p, i) { p.created_issue = p.created_issue || known[i].created_issue; });
    if (plan.proposals.every(function(p, i) { return p.created_issue === known[i].created_issue; })) {
      _drawAge();
      return;
    }
  }
  _plan = plan;
  _drawPlan();
}

function _drawPlan() {
  document.getElementById('planner-plan').classList.toggle('hidden', !_plan);
  var unticked = _isSamePlan(_plan, _drawnPlan)
    ? _boxes().filter(function(box) { return !box.checked; }).map(_proposalIndex) : [];
  _drawnPlan = _plan;
  if (!_plan) return;
  _drawAge();
  var html = renderPlan(_plan);
  document.getElementById('planner-plan-body').innerHTML = html;
  _drawStatus();
  _boxes().forEach(function(box) {
    if (unticked.indexOf(_proposalIndex(box)) !== -1) box.checked = false;
  });
}

function _drawAge() {
  var age = Math.max(0, (Date.now() - new Date(_plan.started_at).getTime()) / 1000);
  document.getElementById('planner-plan-meta').innerHTML = 'made ' + liveElapsed(age) + ' ago';
}

function _boxes() {
  var list = document.getElementById('planner-proposals');
  return list ? Array.from(list.querySelectorAll('.planner-task-check')) : [];
}

function _proposalIndex(box) {
  return parseInt(box.getAttribute('data-idx'), 10);
}

export function renderPlan(plan) {
  return (plan.goal ? '<p class="text-xs text-gray-400 break-words whitespace-pre-wrap"><span class="text-gray-500">Goal:</span> ' + escapeHtml(plan.goal) + '</p>' : '') +
    (plan.summary ? '<p class="text-sm text-gray-300 break-words">' + escapeHtml(plan.summary) + '</p>' : '') +
    '<div class="grid grid-cols-1 lg:grid-cols-3 gap-4">' +
      _list('SOVA track', plan.sova_track, 'Nothing for an agent to start', _orderButton(plan)) +
      _list('Your track', plan.operator_track, 'Nothing for you to start') +
      _list('Waiting', plan.waiting, 'Nothing is waiting') +
    '</div>' +
    _corrections(plan.corrections) +
    _proposals(plan) +
    // Outside the proposals: a newer plan without any must still show how a pending creation ended.
    _status(_CREATE_KEY);
}

function _orderButton(plan) {
  return '<button type="button" id="planner-order"' + actionAttrs('use-plan-order') +
    ' class="sova-btn sova-btn-secondary sova-btn-xs mb-1"' +
    ' aria-label="Use this order: replace the supervisor queue with the SOVA track">Use this order</button>' +
    _status(_orderKey(plan));
}

function _list(title, lines, empty, controls) {
  var body = lines.length
    ? '<ol class="max-h-96 overflow-y-auto divide-y divide-gray-700/30">' + lines.map(_line).join('') + '</ol>'
    : '<p class="text-xs text-gray-500 py-2">' + empty + '</p>';
  return '<div class="min-w-0"><h4 class="text-xs font-semibold text-gray-400 mb-1">' + title +
    ' <span class="text-gray-500 font-normal">' + lines.length + '</span></h4>' + (controls || '') + body + '</div>';
}

function _line(line) {
  return '<li class="py-2 text-xs min-w-0">' +
    '<div class="text-gray-200 break-words">' + issueLink(line.issue) + ' ' + escapeHtml(line.title) + '</div>' +
    // A waiting issue has no start condition: its reason says what it waits for.
    (line.after ? '<div class="mt-0.5 break-words">' + _start(line.after) + '</div>' : '') +
    '<div class="mt-0.5 text-gray-500 break-words">' + escapeHtml(line.reason) + '</div>' +
    (line.prompt ? _copyButton(line) : '') +
  '</li>';
}

// The Work board's own action (work/actions.js), so its result shows here and on the issue's card.
function _copyButton(line) {
  return '<button type="button"' + actionAttrs('work-copy-prompt', [line.issue, null, line.prompt]) +
    ' class="sova-btn sova-btn-secondary sova-btn-xs mt-1" aria-label="Copy starting prompt for issue ' +
    escapeHtml(String(line.issue)) + '">Copy starting prompt</button>' + _status(actionKey(line.issue));
}

function _start(after) {
  if (!after.length) return '<span class="text-accent-green">Start now</span>';
  return '<span class="text-accent-yellow">Start after</span> ' + after.map(function(ref) {
    return ref.kind === 'pr' ? prLink(ref.number) : issueLink(ref.number);
  }).join(', ');
}

function _corrections(corrections) {
  if (!corrections.length) return '';
  return '<details class="text-xs text-gray-400"><summary class="cursor-pointer">SOVA corrected ' + corrections.length +
    (corrections.length === 1 ? ' thing' : ' things') + ' in the planner\'s answer</summary>' +
    '<ul class="mt-1 space-y-0.5">' + corrections.map(function(c) {
      return '<li class="break-words">#' + escapeHtml(String(c.issue)) + ': ' + escapeHtml(c.rule) + '</li>';
    }).join('') + '</ul></details>';
}

function _proposals(plan) {
  if (!plan.goal && !plan.proposals.length) return '';
  var note = plan.proposals_note || (plan.proposals.length ? '' : 'No new issues proposed.');
  var open = plan.proposals.some(function(p) { return !p.created_issue; });
  // Without a run id the server cannot record what was created, so the same proposal could be created twice.
  if (open && plan.run_id === null) {
    open = false;
    note = 'This run was not recorded, so its proposals cannot be created from here. Run the planner again.';
  }
  return '<div class="border-t border-gray-700/30 pt-3">' +
    '<h4 class="text-xs font-semibold text-gray-400 mb-1">Proposed for the goal</h4>' +
    (note ? '<p class="text-xs text-gray-500 mb-1">' + escapeHtml(note) + '</p>' : '') +
    '<div id="planner-proposals" class="space-y-0.5 mb-2">' + plan.proposals.map(function(p, i) {
      return _proposal(p, i, plan);
    }).join('') + '</div>' +
    (open ? '<button type="button" id="planner-create"' + actionAttrs('submit-planner-issues') +
      ' class="sova-btn sova-btn-success" aria-label="Create selected issues on the tracker">Create Issues</button>' : '') +
  '</div>';
}

function _proposal(p, i, plan) {
  var notes = _isSamePlan(plan, _notesPlan) ? _notes[i] || [] : [];
  // Another tab may have created it since this one failed to.
  if (p.created_issue) notes = notes.filter(function(note) { return !note.failed; });
  var icon = '<img src="' + priorityIconUrl(p.priority) + '" alt="' + escapeHtml(p.priority) + ' priority" width="12" height="12" class="inline-block align-middle mr-1"> ';
  var text = '<span class="flex-1 min-w-0 break-words">' + icon + escapeHtml(p.title) +
    (p.rationale ? '<span class="block text-gray-500">' + escapeHtml(p.rationale) + '</span>' : '') +
    (p.created_issue ? '' : '<span class="block text-gray-500">Quality score ' + p.quality_score + '/' + plan.max_quality_score + '</span>') +
    notes.map(function(note) {
      return '<span class="block ' + (note.failed ? 'text-accent-red' : 'text-accent-yellow') + '">' + escapeHtml(note.text) + '</span>';
    }).join('') + '</span>';
  if (p.created_issue) {
    return '<div class="flex items-start gap-2 py-1 text-xs">' + text + '<span class="shrink-0">created ' + issueLink(p.created_issue) + '</span></div>';
  }
  return '<label class="flex items-start gap-2 py-1 text-xs cursor-pointer">' +
    '<input type="checkbox" checked class="mt-0.5 planner-task-check" data-idx="' + i + '">' + text + '</label>';
}

function _sendJson(method, path, body) {
  return fetch(path, { method: method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
}

async function useOrder() {
  if (_stale || !_plan || !_plan.sova_track.length || actionIsRunning(_orderKey(_plan))) return;
  var plan = _plan;
  var order = plan.sova_track.map(function(line) { return line.issue; });
  await runTrackedAction(_orderKey(plan), 'Replacing the queue', async function() {
    var res = await _sendJson('PUT', apiUrl('/supervisor/queue'),
      { issue_numbers: order, based_on: plan.queue, expected: plan.queue });
    if (res.ok) return 'The queue now holds this track: ' + _count(order.length);
    if (res.status !== 409) throw new Error(await getErrorDetail(res, 'Could not replace the queue'));
    // Pressed again, here or in another tab, it is this very order that changed the queue.
    var now = await fetchAPI(apiUrl('/supervisor/queue')).catch(function() { return {}; });
    if (JSON.stringify(now.queue) === JSON.stringify(order)) return 'The queue already has this order';
    throw new Error('The queue changed since this plan was made, so it was left as it is: run the planner again');
  });
  loadBoard();
}

async function createPlannerIssues() {
  if (_stale || !_plan || actionIsRunning(_CREATE_KEY)) return;
  var plan = _plan;
  var tasks = [];
  _boxes().forEach(function(box) {
    if (!box.checked) return;
    var index = _proposalIndex(box);
    var p = plan.proposals[index];
    // The tracker's label rules differ (Jira rejects a label with a space), so the server builds the labels.
    tasks.push({ title: p.title, description: p.description, type: p.type, component: p.component, priority: p.priority, proposal: index });
  });
  if (!tasks.length) {
    showToast('No tasks selected', 'warning');
    return;
  }
  await runTrackedAction(_CREATE_KEY, 'Creating ' + _count(tasks.length), function() { return _create(plan, tasks); });
  loadBoard();
}

function _count(n) {
  return n + (n === 1 ? ' issue' : ' issues');
}

async function _create(plan, tasks) {
  var res = await _sendJson('POST', apiUrl('/agents/planner/create-issues'), { tasks: tasks, plan_run_id: plan.run_id });
  var results, recorded;
  if (res.ok) {
    var answer = await res.json();
    recorded = answer.recorded;
    results = answer.created.map(function(c) { return Object.assign({ ok: true }, c); });
  } else {
    // A partial failure is a 502 whose structured detail lists every task in request order; any other error
    // detail (a string, or a validation list) is shown as is.
    var body = null;
    try { body = await res.clone().json(); } catch (_e) { /* not JSON: falls through to getErrorDetail() */ }
    results = body && body.detail && Array.isArray(body.detail.results) ? body.detail.results : null;
    if (!results) {
      var reason = await getErrorDetail(res, 'Failed to create issues');
      // Another tab may have created them, or a newer run replaced the plan: the stored one says which.
      if (res.status === 409) await loadPlan();
      throw new Error(reason);
    }
    recorded = body.detail.recorded;
  }
  var notes = _showResults(plan, tasks, results, recorded) ? [] : _namedNotes(tasks, results, recorded);
  var created = results.filter(function(r) { return r.ok; });
  var failed = results.length - created.length;
  var made = created.length ? 'Created ' + created.map(function(r) { return '#' + r.number; }).join(', ') : '';
  if (failed) made += (made ? '. ' : '') + _count(failed) + ' could not be created';
  // Notes with no row of their own must not leave with a success after a few seconds: a failure stays until dismissed.
  if (failed || notes.length) throw new Error([made].concat(notes).join('; '));
  return made;
}

// Mark what became an issue and note the rest on each proposal's row. A load may have put another copy of the plan
// here meanwhile, or a newer run's, which has none of these proposals: false then, as nothing was shown.
function _showResults(plan, tasks, results, recorded) {
  if (!_isSamePlan(_plan, plan)) return false;
  if (!_isSamePlan(_notesPlan, plan)) _notes = {};
  _notesPlan = plan;
  results.forEach(function(r, i) {
    var index = tasks[i].proposal;
    if (r.ok) _plan.proposals[index].created_issue = String(r.number);
    _notes[index] = _resultNotes(r, recorded);
  });
  _drawPlan();
  return true;
}

// Every note of the results, each naming its issue, or its task when none was created.
function _namedNotes(tasks, results, recorded) {
  return results.flatMap(function(r, i) {
    var name = r.ok ? '#' + r.number : tasks[i].title;
    return _resultNotes(r, recorded).map(function(note) { return name + ': ' + note.text.replace(/\.$/, ''); });
  });
}

function _resultNotes(result, recorded) {
  if (!result.ok) return [{ text: 'Not created: ' + result.error, failed: true }];
  var notes = [];
  if (result.dropped_labels && result.dropped_labels.length) {
    notes.push({ text: 'Labels not applied: ' + result.dropped_labels.join(', ') });
  }
  if (result.board_warning) notes.push({ text: 'Not on the project board: ' + result.board_warning });
  if (recorded === false) {
    notes.push({ text: 'The stored plan does not show this issue. If it is offered again, do not create it a second time.' });
  }
  return notes;
}

export function init() {
  registerActions({
    'submit-planner-issues': function() { createPlannerIssues(); },
    'use-plan-order': function() { useOrder(); },
  });
  onActionStateChange(_drawStatus);
  loadPlan();
}
