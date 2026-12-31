import { actionAttrs, registerActions } from './actions.js';
import { getBoard, iconHtml, loadBoard, onBoard } from '../work/board.js';
import { onSupervisorChange, supervisorOn } from '../work/header.js';

// The plan the latest planner run stored, as two numbered queues (what SOVA runs, what the operator does), the issues
// proposed for the run's goal, the waiting list and the corrections. Loaded from the server's copy on page load and
// when a planner run ends (loadAgents() in agent-cards.js), so a reload or a server restart shows the same plan. Its
// buttons replace the queue, copy a prompt and create issues; none of them starts an agent.

// The row of core/action-state.js the create button reports on, whichever plan is drawn by the time it ends.
var _CREATE_KEY = 'plan:create';
var _MAX_LISTED = 6;
var _QUEUE_MOVED = 'The queue changed since this plan was made';

var _plan = null;
var _loadSeq = 0;
// What the last attempt to create each proposal of _notesPlan left to say, by position: [{ text, failed }].
var _notes = {};
var _notesPlan = null;
// The last load failed, so the drawn plan may be out of date: it creates nothing and orders nothing.
var _stale = false;
// What the operator opened and unticked on the drawn plan. Kept outside the page, so a redraw keeps it.
var _view = _freshView();
// The body as last written: a draw that changes nothing writes nothing, so the focus and the page stay where they are.
var _drawn = null;
// The queue a press of Queue all saved, until the board has read the queue again.
var _savedQueue = null;
// A focused control a redraw could not give the focus back to yet (drawn disabled or not at all).
var _lostFocus = null;

function _freshView() {
  return { open: {}, waitingOpen: false, correctionsOpen: false, unticked: {} };
}

export async function loadPlan() {
  var host = document.getElementById('planner-plan');
  if (!host) return;
  var seq = ++_loadSeq;
  try {
    var res = await fetch(apiUrl('/agents/planner/plan'));
    if (!res.ok) throw new Error(await getErrorDetail(res, 'the server did not return it'));
    var data = await res.json();
    if (seq !== _loadSeq) return;
    _stale = false;
    _showPlan(data.plan);
  } catch (e) {
    if (seq !== _loadSeq) return;
    // A drawn plan stays, with what the operator unticked and the issues this tab knows were created.
    if (_plan) {
      _stale = true;
      _draw();
      document.getElementById('planner-plan-meta').textContent = 'Could not refresh the plan: ' + e.message;
      return;
    }
    // An unreadable plan must not look like no plan.
    _drawn = null;
    renderSectionError('planner-plan-body', 'Could not load the plan: ' + e.message);
    document.getElementById('planner-plan-meta').textContent = '';
    host.classList.remove('hidden');
  }
}

// The order button's row. One per plan: a refusal says to plan again, so it must not follow to the new plan.
function _orderKey(plan) {
  return 'plan:order:' + plan.run_id + ':' + plan.started_at;
}

function _isSamePlan(a, b) {
  return !!a && !!b && a.run_id === b.run_id && a.started_at === b.started_at;
}

// Every return to the tab loads the plan again.
function _showPlan(plan) {
  if (_isSamePlan(_plan, plan)) {
    var known = _plan.proposals;
    // This tab can know of a created issue the stored plan does not name: one being recorded, or one that could not be.
    plan.proposals.forEach(function(p, i) { p.created_issue = p.created_issue || known[i].created_issue; });
  } else {
    _view = _freshView();
    _lostFocus = null;
  }
  _plan = plan;
  document.getElementById('planner-plan').classList.toggle('hidden', !plan);
  if (!plan) {
    _drawn = null;
    return;
  }
  _draw();
  _drawAge();
}

// Called for every change of the page's action states, the board and the supervisor switch too.
function _draw() {
  if (!_plan) return;
  var html = renderPlan(_plan);
  if (html === _drawn) return;
  var body = document.getElementById('planner-plan-body');
  var el = document.activeElement;
  var focused = !el || el === document.body ? _lostFocus : _focusedControl(body, el);
  _drawn = html;
  body.innerHTML = html;
  _lostFocus = focused && !_refocus(body, focused) ? focused : null;
}

var _CONTROLS = '[data-action], [data-sova-dismiss-action], summary, a[href]';

function _sameControls(body, was) {
  return Array.from(body.querySelectorAll(_CONTROLS)).filter(function(el) {
    return el.tagName === was.tag && el.getAttribute('data-action') === was.action &&
      el.getAttribute('data-args') === was.args && el.getAttribute('href') === was.href &&
      el.getAttribute('data-sova-dismiss-action') === was.dismiss;
  });
}

// The control a redraw takes the focus from, as what finds it again in the new markup.
function _focusedControl(body, el) {
  if (!el.getAttribute || !body.contains(el)) return null;
  var was = { tag: el.tagName, action: el.getAttribute('data-action'), args: el.getAttribute('data-args'), href: el.getAttribute('href'),
    dismiss: el.getAttribute('data-sova-dismiss-action') };
  // One issue can be linked from several places of the card.
  was.nth = _sameControls(body, was).indexOf(el);
  return was.nth === -1 ? null : was;
}

// Whether the control took the focus back; the page does not scroll to it.
function _refocus(body, was) {
  var again = _sameControls(body, was)[was.nth];
  if (!again || again.disabled) return false;
  again.focus({ preventScroll: true });
  return true;
}

function _drawAge() {
  // A stale plan's line says that it could not be refreshed.
  if (!_plan || _stale) return;
  document.getElementById('planner-plan-meta').textContent = 'made ' + timeAgo(_plan.started_at);
}

// The saved queue as the board last read it, or as a press of Queue all just left it; null while unknown.
function _queueNow() {
  if (_savedQueue) return _savedQueue;
  var board = getBoard();
  return board && Array.isArray(board.queue_order) ? board.queue_order : null;
}

function _sameOrder(a, b) {
  return a.length === b.length && a.every(function(number, i) { return String(number) === String(b[i]); });
}

function _status(key) {
  var html = actionStatusHtml(key);
  return html ? '<div class="sova-plan-status" data-plan-status="' + escapeHtml(key) + '">' + html + '</div>' : '';
}

function _capital(text) {
  return text ? text.charAt(0).toUpperCase() + text.slice(1) : '';
}

function _count(n) {
  return n + (n === 1 ? ' issue' : ' issues');
}

export function renderPlan(plan) {
  var created = _status(_CREATE_KEY);
  var proposals = _proposals(plan, created);
  return (plan.goal ? '<p class="sova-plan-goal">Goal: <span>' + escapeHtml(plan.goal) + '</span></p>' : '') +
    (plan.summary ? '<p class="sova-plan-note">' + iconHtml('info') + '<span class="min-w-0">' + _withRefs(plan.summary, plan) + '</span></p>' : '') +
    '<div class="sova-plan-lanes">' +
      _lane('For SOVA', plan.sova_track, 'Nothing for an agent to start', _queueNow(), _sovaFoot(plan)) +
      _lane('For you', plan.operator_track, 'Nothing for you to start', null, '') +
    '</div>' +
    proposals + _waiting(plan.waiting) + _corrections(plan.corrections) +
    // A newer plan without proposals must still show how a pending creation ended.
    (proposals ? '' : created);
}

// The planner's note, with each number of an issue of the plan as a link that lights up its row. Split before it is
// escaped: an escaped apostrophe holds a number of its own.
function _withRefs(text, plan) {
  var known = {};
  [plan.sova_track, plan.operator_track, plan.waiting].forEach(function(lines) {
    lines.forEach(function(line) { known[line.issue] = true; });
  });
  return String(text).split(/(#\d+)/).map(function(part, i) {
    var number = part.slice(1);
    if (i % 2 === 0 || !known[number]) return escapeHtml(part);
    return '<span class="tabular-nums" data-ref="' + number + '">' + issueLink(number) + '</span>';
  }).join('');
}

// One numbered queue. `queue` is the saved supervisor queue for the lane whose issues can be in it, else null.
function _lane(name, lines, empty, queue, foot) {
  var next = lines.findIndex(function(line) { return !line.after.length; });
  var body = lines.length
    ? '<ol class="sova-plan-rows">' + lines.map(function(line, i) { return _row(line, i, i === next, queue); }).join('') + '</ol>'
    : '<p class="sova-plan-text">' + empty + '</p>';
  return '<div class="sova-plan-lane"><div class="sova-plan-head"><h4 class="sova-plan-label">' + name + '</h4>' +
    '<span class="sova-plan-count">' + lines.length + '</span></div>' + body + foot + '</div>';
}

// A line that can start now shows its reason and its action. One that waits is a single line until it is opened.
function _row(line, index, isNext, queue) {
  var ready = !line.after.length;
  var number = escapeHtml(String(line.issue));
  var step = '<span class="sova-plan-step ' + (ready ? 'sova-plan-step-ready' : 'sova-plan-step-later') + '">' + (index + 1) + '</span>';
  var title = '<div class="sova-plan-title"><span class="sova-plan-issue">' + issueLink(line.issue) + '</span>' + escapeHtml(line.title) + '</div>';
  var queued = queue && queue.some(function(n) { return String(n) === String(line.issue); }) ? '<span class="sova-plan-pill">Queued</span>' : '';
  var when = ready
    ? '<div class="sova-plan-when">' + (queued || '<span class="sova-plan-ready">Ready now</span>') + '</div>'
    : '<div class="sova-plan-when"><span>After</span>' + line.after.map(_refChip).join('') + queued + '</div>';
  var reason = '<p class="sova-plan-reason">' + escapeHtml(_capital(line.reason)) + '</p>';
  if (ready) {
    return '<li class="sova-plan-row sova-plan-row-ready" data-issue="' + number + '">' + step +
      '<div class="min-w-0">' + title + when + reason + '</div>' +
      (line.prompt ? '<div class="sova-plan-act">' + _copyButton(line, isNext ? 'primary' : 'secondary', '') + _status(actionKey(line.issue)) + '</div>' : '') +
    '</li>';
  }
  var open = !!_view.open[line.issue];
  var more = line.prompt ? '<div class="sova-plan-more">' + _copyButton(line, 'secondary', ' sova-btn-xs') + _status(actionKey(line.issue)) + '</div>' : '';
  return '<li class="sova-plan-row sova-plan-row-later" data-issue="' + number + '"' + actionAttrs('plan-toggle-row', [line.issue]) + '>' + step +
    '<div class="min-w-0">' + title + when + (open ? reason + more : '') + '</div>' +
    '<button type="button" class="sova-btn sova-btn-ghost sova-btn-icon sova-plan-chev"' + actionAttrs('plan-toggle-row', [line.issue]) +
    ' aria-expanded="' + open + '" aria-label="' + (open ? 'Hide' : 'Show') + ' why issue ' + number + ' waits">' +
    iconHtml(open ? 'chevron-down' : 'chevron-right') + '</button>' +
  '</li>';
}

// What a line starts after. An issue reference lights up that issue's row; a pull request has no row.
function _refChip(ref) {
  if (ref.kind === 'pr') return '<span class="sova-plan-ref">' + prLink(ref.number) + '</span>';
  return '<span class="sova-plan-ref" data-ref="' + escapeHtml(String(ref.number)) + '">' + issueLink(ref.number) + '</span>';
}

// The Work board's own action (work/actions.js), so its result shows here and on the issue's card.
function _copyButton(line, variant, size) {
  return '<button type="button"' + actionAttrs('work-copy-prompt', [line.issue, null, line.prompt]) +
    ' class="sova-btn sova-btn-' + variant + size + '" aria-label="Copy starting prompt for issue ' +
    escapeHtml(String(line.issue)) + '">Copy starting prompt</button>';
}

// The SOVA queue's one action, with what it replaces and whether anything will start the work. Once the saved queue
// is this very order it says so, with no button left to press; a queue the server would refuse to replace locks it.
function _sovaFoot(plan) {
  var order = plan.sova_track.map(function(line) { return line.issue; });
  var n = order.length;
  // An empty track would clear the queue.
  if (!n) return '';
  var key = _orderKey(plan);
  var state = actionStateFor(key);
  var running = !!state && state.status === 'running';
  var failed = !!state && state.status === 'failed';
  var queue = _queueNow();
  var on = supervisorOn();
  var starts = on === null ? '' : (on
    ? 'The supervisor is on, so SOVA starts ' + (n === 1 ? 'it' : 'them') + ' when a slot is free.'
    : 'The supervisor is off, so nothing starts until you turn it on.');
  if (!running && queue && _sameOrder(queue, order)) {
    return '<div class="sova-plan-foot"><span class="sova-plan-done" role="status">' + iconHtml('check') + 'In the queue</span>' +
      '<p class="sova-plan-hint">The queue holds ' + (n === 1 ? 'this issue' : 'these ' + n + ' issues in this order') + '. ' + starts + '</p></div>';
  }
  // The server replaces only the queue the plan was made from, so a queue that moved on is said before a press.
  var moved = !!queue && !_sameOrder(queue, plan.queue);
  var replaces = '';
  if (queue) replaces = queue.length ? 'Replaces what is queued now: ' + _listed(queue) + '. ' : 'The queue is empty now. ';
  var hint = moved ? _QUEUE_MOVED + ': plan again.' : replaces + starts;
  // A locked button always has its reason: a failure that is not about the queue moving does not say it.
  var unexplained = failed && moved && !state.message.startsWith(_QUEUE_MOVED);
  return '<div class="sova-plan-foot">' +
    '<button type="button" id="planner-order"' + actionAttrs('use-plan-order') + ' class="sova-btn sova-btn-primary"' +
    (_stale || running || moved ? ' disabled' : '') + ' aria-label="Queue all: replace the supervisor queue with ' +
    (n === 1 ? 'this issue' : 'these ' + n + ' issues, in this order') + '">' + iconHtml('queue') +
    'Queue all <span class="sova-inline-count tabular-nums">' + n + '</span></button>' +
    (running || failed
      ? '<div class="sova-plan-hint" data-plan-status="' + escapeHtml(key) + '">' + actionStatusHtml(key) + '</div>' +
        (unexplained ? '<p class="sova-plan-hint">' + hint + '</p>' : '')
      : '<p class="sova-plan-hint">' + hint + '</p>') +
  '</div>';
}

function _listed(numbers) {
  var shown = numbers.slice(0, _MAX_LISTED).map(function(number) { return issueLink(number); }).join(', ');
  return numbers.length > _MAX_LISTED ? shown + ' and ' + (numbers.length - _MAX_LISTED) + ' more' : shown;
}

// The proposals the create button would send: the open ones the operator left ticked, by position.
function _ticked(plan) {
  return plan.proposals.map(function(p, i) { return i; }).filter(function(i) {
    return !plan.proposals[i].created_issue && !_view.unticked[i];
  });
}

function _proposals(plan, created) {
  if (!plan.goal && !plan.proposals.length) return '';
  var note = plan.proposals_note || (plan.proposals.length ? '' : 'No new issues proposed.');
  var left = plan.proposals.some(function(p) { return !p.created_issue; });
  // Without a run id the server cannot record what was created, so the same proposal could be created twice.
  var recordable = plan.run_id !== null;
  if (left && !recordable) note = 'This run was not recorded, so its proposals cannot be created from here. Run the planner again.';
  var ticked = _ticked(plan).length;
  var button = left && recordable
    ? '<button type="button" id="planner-create"' + actionAttrs('submit-planner-issues') + ' class="sova-btn sova-btn-success"' +
      (_stale || !ticked || actionIsRunning(_CREATE_KEY) ? ' disabled' : '') + '>Create ' + _count(ticked) + '</button>'
    : '';
  return '<div class="sova-plan-section"><div class="sova-plan-head"><h4 class="sova-plan-label">New issues for the goal</h4>' +
    '<span class="sova-plan-count">' + plan.proposals.length + '</span></div>' +
    (note ? '<p class="sova-plan-text">' + escapeHtml(note) + '</p>' : '') +
    plan.proposals.map(function(p, i) { return _proposal(p, i, plan, recordable); }).join('') +
    (button || created ? '<div class="sova-plan-foot">' + button + created + '</div>' : '') +
  '</div>';
}

function _proposal(p, i, plan, recordable) {
  var notes = _isSamePlan(plan, _notesPlan) ? _notes[i] || [] : [];
  // Another tab may have created it since this one failed to.
  if (p.created_issue) notes = notes.filter(function(note) { return !note.failed; });
  var text = '<div class="min-w-0"><div class="sova-plan-title"><img src="' + priorityIconUrl(p.priority) + '" alt="' +
    escapeHtml(p.priority) + ' priority" width="12" height="12">' + escapeHtml(p.title) + '</div>' +
    (p.rationale ? '<p class="sova-plan-reason">' + escapeHtml(p.rationale) + '</p>' : '') +
    notes.map(function(note) {
      return '<p class="mt-1 text-xs break-words ' + (note.failed ? 'text-accent-red' : 'text-accent-yellow') + '">' + escapeHtml(note.text) + '</p>';
    }).join('') + '</div>';
  if (p.created_issue) {
    return '<div class="sova-plan-proposal"><span class="sova-plan-proposal-mark">' + iconHtml('check') + '</span>' + text +
      '<span class="sova-plan-quality">created ' + issueLink(p.created_issue) + '</span></div>';
  }
  var quality = '<span class="sova-plan-quality">Quality ' + p.quality_score + '/' + plan.max_quality_score + '</span>';
  // Nothing could be created from it, so it has no box to tick.
  if (!recordable) return '<div class="sova-plan-proposal"><span></span>' + text + quality + '</div>';
  return '<label class="sova-plan-proposal"><input type="checkbox"' + (_view.unticked[i] ? '' : ' checked') +
    actionAttrs('plan-tick', [i]) + '>' + text + quality + '</label>';
}

// The waiting kinds in the order the display registry lists them, which is the order they are counted in.
function _waitingKinds() {
  var table = window.SOVA_DISPLAY && window.SOVA_DISPLAY.plan_waiting;
  return table ? Object.keys(table) : [];
}

function _kindDot(kind) {
  return '<span class="sova-plan-dot ' + tokenClasses(displayEntry('plan_waiting', kind).color).dot + '"></span>';
}

// One line with a count per kind of wait; the list opens under it. A plan stored before the kinds has no counts.
function _waiting(lines) {
  if (!lines.length) return '';
  var open = _view.waitingOpen;
  var counts = _waitingKinds().map(function(kind) {
    var n = lines.filter(function(line) { return line.kind === kind; }).length;
    return n ? '<span class="sova-plan-kind">' + _kindDot(kind) + n + ' ' +
      escapeHtml(displayEntry('plan_waiting', kind).label.toLowerCase()) + '</span>' : '';
  }).join('');
  var list = open ? '<ul class="sova-plan-wait">' + lines.map(function(line) {
    return '<li class="sova-plan-wait-item" data-issue="' + escapeHtml(String(line.issue)) + '">' + _kindDot(line.kind) +
      '<div class="min-w-0"><div class="sova-plan-title"><span class="sova-plan-issue">' + issueLink(line.issue) + '</span>' +
      escapeHtml(line.title) + '</div><div class="sova-plan-wait-reason">' + escapeHtml(_capital(line.reason)) + '</div></div></li>';
  }).join('') + '</ul>' : '';
  return '<div class="sova-plan-section">' +
    '<button type="button" class="sova-plan-toggle"' + actionAttrs('plan-toggle-waiting') + ' data-waiting="' +
    escapeHtml(lines.map(function(line) { return line.issue; }).join(' ')) + '" aria-expanded="' + open + '">' +
    '<span class="sova-plan-toggle-name">' + iconHtml(open ? 'chevron-down' : 'chevron-right') +
    '<span class="sova-plan-label">Waiting</span><span class="sova-plan-count">' + lines.length + '</span></span>' + counts +
    '</button>' + list + '</div>';
}

function _corrections(corrections) {
  if (!corrections.length) return '';
  return '<details class="sova-plan-corrections"' + (_view.correctionsOpen ? ' open' : '') + '><summary>SOVA corrected ' +
    corrections.length + (corrections.length === 1 ? ' thing' : ' things') + ' in the planner\'s answer</summary><ul>' +
    corrections.map(function(c) {
      return '<li>#' + escapeHtml(String(c.issue)) + ': ' + escapeHtml(c.rule) + '</li>';
    }).join('') + '</ul></details>';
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
    if (!res.ok) {
      if (res.status !== 409) throw new Error(await getErrorDetail(res, 'Could not replace the queue'));
      // Pressed again, here or in another tab, it is this very order that changed the queue.
      var now = await fetchAPI(apiUrl('/supervisor/queue')).catch(function() { return {}; });
      if (!Array.isArray(now.queue) || !_sameOrder(now.queue, order)) {
        throw new Error(_QUEUE_MOVED + ', so it was left as it is: plan again');
      }
    }
    // Set before the result is drawn, so the card never shows the button once more in between.
    _savedQueue = order;
    return 'The queue holds this order: ' + _count(order.length);
  });
  loadBoard();
}

async function createPlannerIssues() {
  if (_stale || !_plan || _plan.run_id === null || actionIsRunning(_CREATE_KEY)) return;
  var plan = _plan;
  var tasks = _ticked(plan).map(function(index) {
    var p = plan.proposals[index];
    // The tracker's label rules differ (Jira rejects a label with a space), so the server builds the labels.
    return { title: p.title, description: p.description, type: p.type, component: p.component, priority: p.priority, proposal: index };
  });
  if (!tasks.length) return;
  await runTrackedAction(_CREATE_KEY, 'Creating ' + _count(tasks.length), function() { return _create(plan, tasks); });
  loadBoard();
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
  _draw();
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

function _toggleRow(el, e, issue) {
  // The row is one target for the pointer; a link, a button or an action's result inside it acts for itself.
  // A drag that selects the row's text ends in a click too.
  if (el.tagName === 'LI' && e && (e.target.closest('a, button, .sova-plan-more') || String(window.getSelection()))) return;
  _view.open[issue] = !_view.open[issue];
  _draw();
}

// An issue reference under the pointer or the focus lights up the row it names, or the closed waiting line when it is
// in there.
function _markRef(e, on) {
  var ref = e.target && e.target.closest ? e.target.closest('[data-ref]') : null;
  if (!ref) return;
  var body = document.getElementById('planner-plan-body');
  var number = ref.getAttribute('data-ref');
  Array.from(body.querySelectorAll('[data-issue]')).forEach(function(el) {
    if (el.getAttribute('data-issue') === number) el.classList.toggle('is-ref', on);
  });
  var waiting = body.querySelector('.sova-plan-toggle');
  var listed = waiting && waiting.getAttribute('data-waiting').split(' ').indexOf(number) !== -1;
  if (listed) waiting.classList.toggle('is-ref', on && !_view.waitingOpen);
}

function _onCorrectionsToggle(e) {
  var el = e.target;
  if (!el.classList || !el.classList.contains('sova-plan-corrections')) return;
  _view.correctionsOpen = el.open;
  // The page already shows it, so only what the next draw is compared with changes.
  if (_plan) _drawn = renderPlan(_plan);
}

export function init() {
  var body = document.getElementById('planner-plan-body');
  if (!body) return;
  registerActions({
    'submit-planner-issues': function() { createPlannerIssues(); },
    'use-plan-order': function() { useOrder(); },
    'plan-toggle-row': _toggleRow,
    'plan-toggle-waiting': function() {
      _view.waitingOpen = !_view.waitingOpen;
      _draw();
    },
    'plan-tick': function(el, e, index) {
      _view.unticked[index] = !el.checked;
      _draw();
    },
  });
  onActionStateChange(_draw);
  // The board is read again often enough to keep the plan's age current, so it needs no timer of its own.
  onBoard(function() {
    _savedQueue = null;
    _draw();
    _drawAge();
  });
  onSupervisorChange(_draw);
  // toggle does not bubble, so it is caught on the way down.
  body.addEventListener('toggle', _onCorrectionsToggle, true);
  body.addEventListener('mouseover', function(e) { _markRef(e, true); });
  body.addEventListener('mouseout', function(e) { _markRef(e, false); });
  body.addEventListener('focusin', function(e) { _markRef(e, true); });
  body.addEventListener('focusout', function(e) { _markRef(e, false); });
  loadPlan();
}
