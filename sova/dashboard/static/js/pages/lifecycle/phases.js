// The lifecycle page's phase list and its pure renderers: the phase rail, the phase history and the summary bar.

import { actionAttrs } from '../../components/actions.js';

export var PHASES = ['development', 'post_pr', 'review', 'address_review', 'integrate', 'post_merge'];

// A lifecycle phase's name and a phase status's label and colour forms (dot, soft fill, text, ring), from the
// display registry (SOVA_DISPLAY.lifecycle_phases and .phase_statuses).
export function phaseLabel(phase) {
  return displayEntry('lifecycle_phases', phase).label;
}

export function phaseStatusLabel(status) {
  return displayEntry('phase_statuses', status).label;
}

export function phaseStatusStyle(status) {
  return tokenClasses(displayEntry('phase_statuses', status).color);
}

export function getPhaseStatus(data, phase) {
  if (!data || !data.phases) return 'pending';
  var records = data.phases.filter(function(p) { return p.phase === phase; });
  if (records.length === 0) return 'pending';
  // Return the status of the latest record
  var latest = records[records.length - 1];
  return latest.status || 'pending';
}

export function getPhaseRecord(data, phase) {
  if (!data || !data.phases) return null;
  var records = data.phases.filter(function(p) { return p.phase === phase; });
  return records.length > 0 ? records[records.length - 1] : null;
}

export function renderPhaseRail(data) {
  var el = document.getElementById('phase-rail');
  var html = '';

  for (var i = 0; i < PHASES.length; i++) {
    var phase = PHASES[i];
    var status = getPhaseStatus(data, phase);
    var isCurrent = data.current_phase === phase;
    var style = phaseStatusStyle(isCurrent && status === 'pending' ? 'active' : status);

    // Connector
    if (i > 0) {
      var connColor = status === 'completed' || status === 'skipped' ? 'bg-accent-green/40' : 'bg-gray-700';
      html += '<div class="flex-1 h-0.5 ' + connColor + ' min-w-[20px] max-w-[60px]"></div>';
    }

    // Phase node
    var pulse = isCurrent && (status === 'active' || status === 'pending') ? ' animate-pulse' : '';
    var strikethrough = status === 'skipped' ? ' line-through' : '';
    var cursor = 'cursor-pointer hover:ring-2 ' + style.ring;

    html += '<div class="flex flex-col items-center gap-1.5 ' + cursor + '"' + actionAttrs('lifecycle-select-phase', [phase]) + '>';
    html += '<div class="w-8 h-8 rounded-full flex items-center justify-center ' + style.bg + ' border-2 border-current ' + style.text + pulse + '">';

    if (status === 'completed') {
      html += '<svg class="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M5 13l4 4L19 7"/></svg>';
    } else if (status === 'failed') {
      html += '<svg class="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M6 18L18 6M6 6l12 12"/></svg>';
    } else if (status === 'stopped') {
      html += '<svg class="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24"><rect x="7" y="7" width="10" height="10" rx="1" stroke-width="2"/></svg>';
    } else if (status === 'active' || isCurrent) {
      html += '<div class="w-2.5 h-2.5 rounded-full ' + style.dot + '"></div>';
    } else {
      html += '<div class="w-2 h-2 rounded-full bg-gray-600"></div>';
    }
    html += '</div>';
    html += '<span class="text-xs ' + style.text + strikethrough + ' whitespace-nowrap">' + escapeHtml(phaseLabel(phase)) + '</span>';
    html += '</div>';
  }

  // Terminal state indicator
  if (data.current_phase === 'done' || data.current_phase === 'abandoned') {
    var termStyle = phaseStatusStyle(data.current_phase === 'done' ? 'completed' : 'failed');
    html += '<div class="flex-1 h-0.5 ' + (data.current_phase === 'done' ? 'bg-accent-green/40' : 'bg-gray-700') + ' min-w-[20px] max-w-[60px]"></div>';
    html += '<div class="flex flex-col items-center gap-1.5">';
    html += '<div class="w-8 h-8 rounded-full flex items-center justify-center ' + termStyle.bg + ' border-2 border-current ' + termStyle.text + '">';
    if (data.current_phase === 'done') {
      html += '<svg class="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M5 13l4 4L19 7"/></svg>';
    } else {
      html += '<svg class="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M6 18L18 6M6 6l12 12"/></svg>';
    }
    html += '</div>';
    html += '<span class="text-xs ' + termStyle.text + '">' + escapeHtml(phaseLabel(data.current_phase)) + '</span>';
    html += '</div>';
  }

  el.innerHTML = html;
}

export function renderPhaseHistory(data) {
  var el = document.getElementById('phase-history');
  if (!data.phases || data.phases.length === 0) {
    el.innerHTML = '';
    return;
  }

  var html = '<h3 class="text-sm font-semibold text-gray-400 uppercase tracking-wide mb-3">Phase History</h3>';
  html += '<div class="space-y-2">';

  for (var i = data.phases.length - 1; i >= 0; i--) {
    var p = data.phases[i];
    var style = phaseStatusStyle(p.status);

    html += '<div class="flex items-center gap-3 p-3 rounded bg-surface-card border border-gray-700/50">';
    html += '<span class="w-2 h-2 rounded-full ' + style.dot + ' shrink-0"></span>';
    html += '<span class="text-sm font-medium w-32">' + escapeHtml(phaseLabel(p.phase)) + '</span>';
    html += '<span class="text-xs ' + style.text + ' w-20">' + escapeHtml(phaseStatusLabel(p.status)) + '</span>';

    if (p.task_run_id) {
      html += '<a href="' + escapeHtml(pageUrl('/work/' + p.task_run_id)) + '" class="text-xs text-accent hover:underline">Run #' + p.task_run_id + '</a>';
    }
    if (p.cost_usd) {
      html += '<span class="text-xs text-accent-green">$' + parseFloat(p.cost_usd || 0).toFixed(4) + '</span>';
    }
    if (p.attempt > 1) {
      html += '<span class="text-xs text-gray-500">Attempt ' + p.attempt + '</span>';
    }
    if (p.error_message) {
      html += '<span class="text-xs text-accent-red truncate max-w-xs ml-auto" aria-label="' + escapeHtml(p.error_message) + '" data-tooltip="' + escapeHtml(p.error_message) + '">' + escapeHtml(p.error_message) + '</span>';
    }
    html += '</div>';
  }
  html += '</div>';
  el.innerHTML = html;
}

export function renderSummary(data) {
  var el = document.getElementById('lc-summary');
  var parts = [];

  if (data.branch_name) parts.push('Branch: <span class="text-gray-300">' + escapeHtml(data.branch_name) + '</span>');
  if (data.pr_number) parts.push('PR: ' + prLink(data.pr_number));
  if (data.created_at) parts.push('Started: <span class="text-gray-300">' + new Date(data.created_at).toLocaleString() + '</span>');
  if (data.reconstructed) parts.push('<span class="text-accent-yellow">(reconstructed from run history)</span>');

  el.innerHTML = parts.join('<span class="text-gray-700 mx-2">|</span>');

  var costEl = document.getElementById('lc-cost');
  costEl.textContent = '$' + parseFloat(data.total_cost_usd || 0).toFixed(4);
}
