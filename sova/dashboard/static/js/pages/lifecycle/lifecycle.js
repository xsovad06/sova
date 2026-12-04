// The lifecycle page's loaded state: loads the issue's lifecycle, shows one phase's detail, and runs the phase
// actions (restart, skip, force advance, abandon).

import { actionAttrs, registerActions } from '../../components/actions.js';
import {
  PHASES, getPhaseRecord, getPhaseStatus, phaseLabel, phaseStatusLabel, phaseStatusStyle, renderPhaseHistory,
  renderPhaseRail, renderSummary,
} from './phases.js';

var _lifecycleData = null;

var _lastUpdated = null;

// The issue number from the page-data block, read once by init(). null until then, and when the block is missing,
// malformed or has no positive integer issueNumber: init() throws on that, so initPageModules() names the failure and
// the page never polls /lifecycle/issue/undefined.
var _issueNumber = null;

function _readIssueNumber() {
  try {
    var n = Number(readPageData().issueNumber);
    return Number.isInteger(n) && n > 0 ? String(n) : null;
  } catch (e) {
    console.error('lifecycle page: #page-data could not be read', e);
    return null;
  }
}

function selectPhase(phase) {
  if (!_lifecycleData) return;
  renderPhaseDetail(_lifecycleData, phase);
}

function renderPhaseDetail(data, phase) {
  var el = document.getElementById('phase-detail');
  var titleEl = document.getElementById('phase-detail-title');
  var contentEl = document.getElementById('phase-detail-content');
  var actionsEl = document.getElementById('phase-actions');

  var record = getPhaseRecord(data, phase);
  var status = getPhaseStatus(data, phase);
  var isCurrent = data.current_phase === phase;
  var style = phaseStatusStyle(status);

  titleEl.innerHTML = escapeHtml(phaseLabel(phase)) + ' <span class="text-sm font-normal ml-2 ' + style.text + '">(' +
    escapeHtml(phaseStatusLabel(status)) + ')</span>';

  var html = '';
  if (record) {
    html += '<div class="grid grid-cols-2 md:grid-cols-4 gap-4 text-sm">';

    if (record.task_run_id) {
      html += '<div><span class="text-gray-500">Run:</span> <a href="' + escapeHtml(pageUrl('/work/' + record.task_run_id)) + '" class="text-accent hover:underline">#' + record.task_run_id + '</a></div>';
    }
    if (record.cost_usd) {
      html += '<div><span class="text-gray-500">Cost:</span> <span class="text-accent-green">$' + parseFloat(record.cost_usd || 0).toFixed(4) + '</span></div>';
    }
    if (record.attempt > 1) {
      html += '<div><span class="text-gray-500">Attempt:</span> ' + record.attempt + '</div>';
    }
    if (record.started_at) {
      html += '<div><span class="text-gray-500">Started:</span> ' + new Date(record.started_at).toLocaleString() + '</div>';
    }
    html += '</div>';

    if (record.error_message) {
      html += '<div class="mt-3 p-3 rounded bg-accent-red/10 border border-accent-red/30 text-sm text-accent-red">' +
        escapeHtml(record.error_message) + '</div>';
    }
  } else {
    html += '<p class="text-gray-500 text-sm">This phase has not started yet.</p>';
  }
  contentEl.innerHTML = html;

  // Actions
  var actions = '';
  var lifecycleId = data.id;

  if (lifecycleId && !data.reconstructed) {
    if (status === 'failed' || status === 'stopped') {
      actions += '<button' + actionAttrs('lifecycle-restart-phase', [phase]) + ' class="sova-btn sova-btn-primary">Restart Phase</button>';
    }
    if (status !== 'completed' && status !== 'skipped') {
      actions += '<button' + actionAttrs('lifecycle-skip-phase', [phase]) + ' class="sova-btn sova-btn-secondary">Skip Phase</button>';
    }

    // Force advance dropdown
    var phaseIdx = PHASES.indexOf(phase);
    if (phaseIdx < PHASES.length - 1 && (isCurrent || status === 'failed')) {
      var nextPhases = PHASES.slice(phaseIdx + 1);
      actions += '<select data-force-advance class="px-3 py-1.5 text-xs bg-gray-700 text-gray-300 border border-gray-600 rounded hover:bg-gray-600">';
      actions += '<option value="">Force advance to...</option>';
      for (var j = 0; j < nextPhases.length; j++) {
        actions += '<option value="' + escapeHtml(nextPhases[j]) + '">' + escapeHtml(phaseLabel(nextPhases[j])) + '</option>';
      }
      actions += '<option value="done">' + escapeHtml(phaseLabel('done')) + '</option>';
      actions += '</select>';
    }

    if (isCurrent) {
      actions += '<button' + actionAttrs('lifecycle-abandon') + ' class="sova-btn sova-btn-danger ml-auto">Abandon</button>';
    }
  }
  actionsEl.innerHTML = actions;
  el.classList.remove('hidden');
}

async function loadLifecycle() {
  try {
    var data = await fetchAPI(apiUrl('/lifecycle/issue/' + encodeURIComponent(_issueNumber)));
    if (data.error) {
      document.getElementById('phase-rail').innerHTML = '<p class="text-gray-500">' + escapeHtml(data.error) + '</p>';
      return;
    }
    var lcLink = document.getElementById('lc-issue-link');
    if (lcLink) lcLink.innerHTML = issueLink(_issueNumber);

    // Skip re-render if nothing changed
    if (_lastUpdated && data.updated_at === _lastUpdated) return;
    _lastUpdated = data.updated_at;

    _lifecycleData = data;
    renderPhaseRail(data);
    renderSummary(data);
    renderPhaseHistory(data);

    // Auto-select current phase
    if (PHASES.indexOf(data.current_phase) !== -1) {
      renderPhaseDetail(data, data.current_phase);
    } else if (data.phases && data.phases.length > 0) {
      renderPhaseDetail(data, data.phases[data.phases.length - 1].phase);
    }
  } catch (e) {
    console.error('Failed to load lifecycle:', e);
    document.getElementById('phase-rail').innerHTML = '<p class="text-accent-red text-sm">Failed to load lifecycle data</p>';
  }
}

// Phase action handlers
async function restartPhase(phase) {
  if (!_lifecycleData || !_lifecycleData.id) return;
  try {
    await fetch(apiUrl('/lifecycle/' + _lifecycleData.id + '/phase/' + phase + '/restart'), { method: 'POST' });
    _lastUpdated = null;
    loadLifecycle();
    showToast('Phase restart ready: ' + phaseLabel(phase), 'info');
  } catch (e) {
    showToast('Failed to restart phase: ' + e.message, 'error');
  }
}

async function skipPhase(phase) {
  if (!_lifecycleData || !_lifecycleData.id) return;
  var ok = await sovaConfirm('Skip ' + phaseLabel(phase) + '?', { confirmText: 'Skip' });
  if (!ok) return;
  try {
    await fetch(apiUrl('/lifecycle/' + _lifecycleData.id + '/phase/' + phase + '/skip'), { method: 'POST' });
    _lastUpdated = null;
    loadLifecycle();
    showToast('Phase skipped: ' + phaseLabel(phase), 'info');
  } catch (e) {
    showToast('Failed to skip phase: ' + e.message, 'error');
  }
}

async function forceAdvance(toPhase) {
  if (!_lifecycleData || !_lifecycleData.id || !toPhase) return;
  var ok = await sovaConfirm('Force advance to ' + phaseLabel(toPhase) + '?', { confirmText: 'Advance' });
  if (!ok) return;
  try {
    await fetch(apiUrl('/lifecycle/' + _lifecycleData.id + '/advance'), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ to_phase: toPhase })
    });
    _lastUpdated = null;
    loadLifecycle();
    showToast('Advanced to ' + phaseLabel(toPhase), 'info');
  } catch (e) {
    showToast('Failed to advance: ' + e.message, 'error');
  }
}

async function abandonLifecycle() {
  if (!_lifecycleData || !_lifecycleData.id) return;
  var ok = await sovaConfirm('Abandon this lifecycle? This cannot be undone.', { confirmText: 'Abandon', confirmClass: 'danger' });
  if (!ok) return;
  try {
    await fetch(apiUrl('/lifecycle/' + _lifecycleData.id + '/abandon'), { method: 'POST' });
    _lastUpdated = null;
    loadLifecycle();
    showToast('Lifecycle abandoned', 'warning');
  } catch (e) {
    showToast('Failed to abandon: ' + e.message, 'error');
  }
}

export function init() {
  _issueNumber = _readIssueNumber();
  if (_issueNumber === null) throw new Error('#page-data has no integer issueNumber');
  registerActions({
    'lifecycle-select-phase': function(el, e, phase) { selectPhase(phase); },
    'lifecycle-restart-phase': function(el, e, phase) { restartPhase(phase); },
    'lifecycle-skip-phase': function(el, e, phase) { skipPhase(phase); },
    'lifecycle-abandon': function() { abandonLifecycle(); },
  });
  // The force-advance select is rebuilt with the detail panel, so its change is delegated; it resets to its prompt
  // option at once, while the confirm dialog is still open, as the inline handler did.
  document.getElementById('phase-actions').addEventListener('change', function(e) {
    var select = e.target.closest('select[data-force-advance]');
    if (!select) return;
    forceAdvance(select.value);
    select.selectedIndex = 0;
  });

  // Started here, after the issue number is known, so a page without one never polls.
  visibilityAwarePoll(loadLifecycle, 5000);
}
