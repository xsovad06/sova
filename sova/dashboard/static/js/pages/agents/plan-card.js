import { actionAttrs, registerActions } from './actions.js';
import { loadBoard } from '../work/board.js';

// The plan the latest planner run stored: what SOVA starts next, what the operator starts next, what waits, and the
// issues proposed for the run's goal. Drawn from the server's copy on page load and when a planner run ends
// (loadAgents() in agent-cards.js), so a reload or a server restart shows the same plan.

var _plan = null;
// The plan the boxes on the page belong to, so a redraw of the same one keeps what the operator unticked.
var _drawnPlan = null;
var _loadSeq = 0;
var _creating = false;
// The last load failed, so the drawn plan may be out of date and creates nothing.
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

function _setStale(stale) {
  _stale = stale;
  var button = document.getElementById('planner-create');
  if (button) button.disabled = _stale || _creating;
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
  _setStale(_stale);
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
      _list('SOVA track', plan.sova_track, 'Nothing for an agent to start') +
      _list('Your track', plan.operator_track, 'Nothing for you to start') +
      _list('Waiting', plan.waiting, 'Nothing is waiting') +
    '</div>' +
    _corrections(plan.corrections) +
    _proposals(plan);
}

function _list(title, lines, empty) {
  var body = lines.length
    ? '<ol class="max-h-96 overflow-y-auto divide-y divide-gray-700/30">' + lines.map(_line).join('') + '</ol>'
    : '<p class="text-xs text-gray-500 py-2">' + empty + '</p>';
  return '<div class="min-w-0"><h4 class="text-xs font-semibold text-gray-400 mb-1">' + title +
    ' <span class="text-gray-500 font-normal">' + lines.length + '</span></h4>' + body + '</div>';
}

function _line(line) {
  return '<li class="py-2 text-xs min-w-0">' +
    '<div class="text-gray-200 break-words">' + issueLink(line.issue) + ' ' + escapeHtml(line.title) + '</div>' +
    // A waiting issue has no start condition: its reason says what it waits for.
    (line.after ? '<div class="mt-0.5 break-words">' + _start(line.after) + '</div>' : '') +
    '<div class="mt-0.5 text-gray-500 break-words">' + escapeHtml(line.reason) + '</div>' +
  '</li>';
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
    '<div id="planner-proposals" class="space-y-0.5 mb-2">' + plan.proposals.map(_proposal).join('') + '</div>' +
    (open ? '<button type="button" id="planner-create"' + actionAttrs('submit-planner-issues') +
      ' class="sova-btn sova-btn-success" aria-label="Create selected issues on the tracker">Create Issues</button>' : '') +
  '</div>';
}

function _proposal(p, i) {
  var icon = '<img src="' + priorityIconUrl(p.priority) + '" alt="' + escapeHtml(p.priority) + ' priority" width="12" height="12" class="inline-block align-middle mr-1"> ';
  var text = '<span class="flex-1 min-w-0 break-words">' + icon + escapeHtml(p.title) +
    (p.rationale ? '<span class="block text-gray-500">' + escapeHtml(p.rationale) + '</span>' : '') + '</span>';
  if (p.created_issue) {
    return '<div class="flex items-start gap-2 py-1 text-xs">' + text + '<span class="shrink-0">created ' + issueLink(p.created_issue) + '</span></div>';
  }
  return '<label class="flex items-start gap-2 py-1 text-xs cursor-pointer">' +
    '<input type="checkbox" checked class="mt-0.5 planner-task-check" data-idx="' + i + '">' + text + '</label>';
}

async function createPlannerIssues(button) {
  if (_creating || _stale || !_plan) return;
  var plan = _plan;
  var tasks = [];
  _boxes().forEach(function(box) {
    if (!box.checked) return;
    var index = _proposalIndex(box);
    var p = plan.proposals[index];
    // The tracker's label rules differ (Jira rejects a label with a space), so the server builds the labels.
    tasks.push({ title: p.title, description: p.description, component: p.component, priority: p.priority, proposal: index });
  });
  if (!tasks.length) {
    showToast('No tasks selected', 'warning');
    return;
  }

  _creating = true;
  button.disabled = true;
  var created = [];
  try {
    var res = await fetch(apiUrl('/agents/planner/create-issues'), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ tasks: tasks, plan_run_id: plan.run_id }),
    });
    var failed = [];
    var recorded;
    if (res.ok) {
      var answer = await res.json();
      recorded = answer.recorded;
      created = answer.created.map(function(c, i) { return Object.assign({ task: tasks[i] }, c); });
    } else {
      // A partial failure is a 502 whose structured detail lists every task in request order; any other error
      // detail (a string, or a validation list) is shown as is.
      var body = null;
      try { body = await res.clone().json(); } catch (_e) { /* not JSON: falls through to getErrorDetail() */ }
      var results = body && body.detail && Array.isArray(body.detail.results) ? body.detail.results : null;
      if (!results) {
        showToast(await getErrorDetail(res, 'Failed to create issues'), 'error');
        // Another tab may have created them, or a newer run replaced the plan: the stored one says which.
        if (res.status === 409) await loadPlan();
        return;
      }
      recorded = body.detail.recorded;
      results.forEach(function(r, i) { (r.ok ? created : failed).push(Object.assign({ task: tasks[i] }, r)); });
    }
    // A load may have put another copy of the plan here meanwhile, or a newer run's, which has none of these proposals.
    if (_isSamePlan(_plan, plan)) {
      created.forEach(function(c) { _plan.proposals[c.task.proposal].created_issue = String(c.number); });
    }
    if (created.length) {
      showToast('Created ' + created.length + ' issues: ' + created.map(function(c) { return '#' + c.number; }).join(', '), 'success');
    }
    created.forEach(function(c) {
      if (c.dropped_labels && c.dropped_labels.length) {
        showToast('#' + c.number + ': label(s) not applied: ' + c.dropped_labels.join(', '), 'warning');
      }
    });
    if (recorded === false) {
      showToast('The stored plan does not show that ' + created.map(function(c) { return '#' + c.number; }).join(', ') +
        ' was created. If the plan offers it again, do not create it a second time.', 'warning');
    }
    if (failed.length) {
      showToast(failed.length + ' issues failed: ' + failed.map(function(f) { return f.title; }).join(', '), 'error');
    }
    loadBoard();
  } catch (e) {
    showToast('Failed to create issues: ' + e.message, 'error');
  } finally {
    _creating = false;
    button.disabled = _stale;
    if (created.length && _isSamePlan(_plan, plan)) _drawPlan();
  }
}

export function init() {
  registerActions({
    'submit-planner-issues': function(el) { createPlannerIssues(el); },
  });
  loadPlan();
}
