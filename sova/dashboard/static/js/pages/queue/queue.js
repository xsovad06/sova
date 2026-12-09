// The queue list: the issues grouped by state and phase, each card's badges and Start button, and the selection
// the bulk bar acts on. The loaded issues and the selection are private here; other modules use the functions below.

import { registerActions } from '../../components/actions.js';
import { getFilteredItems, hasActiveFilters, populateFilterDropdowns } from './filters.js';

var milestoneStyles = {
  'Phase 1': { badge: 'red', border: 'border-accent-red/30' },
  'Phase 2': { badge: 'yellow', border: 'border-accent-yellow/30' },
  'Phase 3': { badge: 'blue', border: 'border-accent/30' },
  'Phase 4': { badge: 'purple', border: 'border-accent-purple/30' },
  'Phase 5': { badge: 'green', border: 'border-accent-green/30' },
  'Phase 6': { badge: 'lavender', border: 'border-blue-500/30' },
  'Phase 7': { badge: 'gray', border: 'border-gray-600/30' },
  P1: { badge: 'red', border: 'border-accent-red/30' },
  P2: { badge: 'yellow', border: 'border-accent-yellow/30' },
  P3: { badge: 'blue', border: 'border-accent/30' },
  P4: { badge: 'purple', border: 'border-accent-purple/30' },
  P5: { badge: 'green', border: 'border-accent-green/30' },
  P6: { badge: 'lavender', border: 'border-blue-500/30' },
  P7: { badge: 'gray', border: 'border-gray-600/30' },
  '--': { badge: 'gray-dim', border: 'border-gray-700/30' },
};

export const stateGroupOrder = ['in_progress', 'in_review', 'researched', 'triaged', 'backlog', 'needs_spec', 'human_only'];

export const validStates = {
  triage: ['backlog'],
  harden: ['backlog', 'triaged', 'needs_spec'],
  run: ['researched', 'in_progress'],
};

var selectedItems = {};
var queueData = [];
// True when the response was cut at its limit, so the queue holds more issues than the page shows.
var queueTruncated = false;

function renderRunStatusBadge(item) {
  if (!item.last_run) return '';
  var run = item.last_run;
  if (run.status === 'running' || run.status === 'developing' || run.status === 'pending') {
    return '<a href="' + escapeHtml(pageUrl('/work')) + '" class="flex items-center gap-1 px-2 py-1 rounded text-xs bg-accent-green/15 text-accent-green">' +
      '<span class="w-1.5 h-1.5 rounded-full bg-accent-green animate-pulse"></span>Running</a>';
  }
  var ago = run.ended_at ? timeAgo(run.ended_at) : '';
  if (run.status === 'done') {
    return badgeHtml('Done ' + ago, {color: 'green'});
  }
  if (run.status === 'failed') {
    return badgeHtml('Failed ' + ago, {color: 'red'});
  }
  if (run.status === 'interrupted') {
    return badgeHtml('Interrupted', {color: 'yellow'});
  }
  return '';
}

var _STATE_ROLE_MAP = {
  backlog: 'triage',
  triaged: 'researcher',
  in_progress: 'developer',
  in_review: 'reviewer',
  needs_spec: 'triage',
};

function renderStartButton(item) {
  var isRunning = item.last_run && (item.last_run.status === 'running' || item.last_run.status === 'developing' || item.last_run.status === 'pending');
  if (isRunning) {
    return sovaBtn('Running', {variant: 'secondary', disabled: true});
  }

  if (item.state === 'human_only') {
    return '';
  }

  // RESEARCHED: show View Spec for draft specs, Start for approved/missing
  if (item.state === 'researched' && item.spec_status && item.spec_status !== 'approved' && item.spec_status !== 'missing') {
    return '<a href="' + escapeHtml(pageUrl('/spec/' + item.issue)) + '" ' +
      'class="sova-btn sova-btn-purple" ' +
      'aria-label="Review spec before development" ' +
      'data-tooltip="Review spec before development">' +
      '<svg class="w-3.5 h-3.5" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z"></path></svg>' +
      'View Spec</a>';
  }

  var role = _STATE_ROLE_MAP[item.state] || 'developer';
  var label = item.last_run && item.last_run.status === 'failed' ? 'Retry' : 'Start';
  var tooltip = label === 'Retry' ? 'Retry this failed task' : 'Start ' + role + ' for this issue';
  return sovaBtn(label, {
    variant: 'primary',
    tooltip: tooltip,
    // sovaBtn() escapes every attrs value (core/components.js _attrsHtml), so the JSON's quotes stay inside it.
    attrs: {
      'data-action': 'queue-start',
      'data-args': JSON.stringify([String(item.issue), role]),
      'aria-label': tooltip,
    },
  });
}

function issueTypeBadge(type) {
  if (!type) return '';
  var shown = displayEntry('issue_types', type);
  return badgeHtml(shown.label, {color: shown.color});
}

function stateBadge(item) {
  return badgeHtml(item.state_label, {color: item.state_color});
}

function actionBadge(action) {
  var shown = displayEntry('queue_actions', action);
  return badgeHtml(shown.label, {color: shown.color});
}

// A spec status on a queue card: the registry's tag form ("Spec: Approved"), so a card names what the status is of;
// an unregistered status shows itself in gray.
function specStatusBadge(specStatus) {
  if (!specStatus) return '';
  var shown = displayEntry('spec_statuses', specStatus);
  return badgeHtml(shown.tag || shown.label, {color: shown.color});
}

// A state group's heading: the label the API attached to its rows (state_label, from the display registry), the
// same text as each card's state badge.
function groupStateLabel(items) {
  return items[0].state_label || items[0].state;
}

function renderQueueCard(item) {
  var style = milestoneStyles[item.priority_label] || milestoneStyles['--'];
  var isSelected = !!selectedItems[item.issue];
  var selectedClasses = isSelected ? ' ring-1 ring-accent/40 bg-accent/5' : '';

  var issueDisplay = item.jira_key ? escapeHtml(item.jira_key) : '#' + escapeHtml(item.issue);

  var typeBadge = issueTypeBadge(item.issue_type);

  var priority = item.issue_priority;
  var priorityIcon = '<img src="' + priorityIconUrl(priority) + '" alt="' + escapeHtml(priorityDisplayName(priority)) + ' priority" width="14" height="14" class="inline-block align-middle shrink-0">';

  var displayLabels = (item.labels || []).filter(function(l) {
    return l.indexOf('agent:') !== 0 && l.indexOf('priority:') !== 0 && l.indexOf('role:') !== 0;
  });
  var labelsHtml = displayLabels.map(function(l) {
    return badgeHtml(l, {color: 'gray'});
  }).join(' ');

  var metaParts = [];
  metaParts.push(stateBadge(item));
  if (item.spec_status) {
    metaParts.push(specStatusBadge(item.spec_status));
  }
  if (item.jira_status) {
    metaParts.push('<span class="text-xs text-gray-500">' + escapeHtml(item.jira_status) + '</span>');
  }
  if (item.assignees && item.assignees.length > 0) {
    metaParts.push('<span class="text-xs text-gray-500">' + escapeHtml(item.assignees[0]) + '</span>');
  }
  if (item.created_at) {
    metaParts.push('<span class="text-xs text-gray-600">opened ' + timeAgo(item.created_at) + '</span>');
  }
  if (labelsHtml) {
    metaParts.push(labelsHtml);
  }
  var metaHtml = metaParts.join('<span class="text-gray-700 mx-1">|</span>');

  return '<div id="card-' + escapeHtml(item.issue) + '" class="bg-surface-card rounded-lg border ' + style.border + ' p-4 flex items-center gap-4 transition-all' + selectedClasses + '">' +
    '<input type="checkbox" id="cb-' + escapeHtml(item.issue) + '" ' + (isSelected ? 'checked ' : '') +
      'data-select-issue="' + escapeHtml(item.issue) + '" data-select-state="' + escapeHtml(item.state) + '" ' +
      'class="rounded border-gray-600 bg-surface text-accent focus:ring-accent/50 cursor-pointer shrink-0">' +
    priorityIcon +
    badgeHtml(item.priority_label, {color: style.badge, className: 'font-bold'}) +
    '<div class="flex-1 min-w-0">' +
      '<div class="flex items-center gap-2">' +
        (item.url
          ? '<a href="' + escapeHtml(item.url) + '" target="_blank" rel="noopener" class="text-sm font-medium text-accent hover:underline whitespace-nowrap" data-action="stop">' + issueDisplay + '</a>'
          : '<span class="text-sm font-medium whitespace-nowrap">' + (item.jira_key ? issueDisplay : issueLink(item.issue)) + '</span>') +
        typeBadge +
        '<span class="text-sm text-gray-300 truncate">' + escapeHtml(item.title) + '</span>' +
      '</div>' +
      '<div class="flex items-center gap-1 mt-1 flex-wrap">' + metaHtml + '</div>' +
    '</div>' +
    '<div class="flex items-center gap-2 shrink-0">' +
      renderRunStatusBadge(item) +
      actionBadge(item.action) +
      renderStartButton(item) +
    '</div>' +
  '</div>';
}

function toggleSelection(issueId, state) {
  if (selectedItems[issueId]) {
    delete selectedItems[issueId];
  } else {
    selectedItems[issueId] = { state: state };
  }
  updateSelectionUI();
}

function toggleSelectAll() {
  var allBox = document.getElementById('select-all');
  if (allBox.checked) {
    getFilteredItems().forEach(function(item) {
      selectedItems[item.issue] = { state: item.state };
    });
  } else {
    selectedItems = {};
  }
  renderFilteredQueue();
}

export function deselectAll() {
  selectedItems = {};
  var allBox = document.getElementById('select-all');
  if (allBox) allBox.checked = false;
  renderFilteredQueue();
}

export function updateSelectionUI() {
  var count = Object.keys(selectedItems).length;
  var bar = document.getElementById('bulk-bar');
  var countEl = document.getElementById('bulk-count');

  queueData.forEach(function(item) {
    var selected = !!selectedItems[item.issue];
    var cb = document.getElementById('cb-' + item.issue);
    if (cb) cb.checked = selected;
    var card = document.getElementById('card-' + item.issue);
    if (card) {
      if (selected) {
        card.classList.add('ring-1', 'ring-accent/40', 'bg-accent/5');
      } else {
        card.classList.remove('ring-1', 'ring-accent/40', 'bg-accent/5');
      }
    }
  });

  var allBox = document.getElementById('select-all');
  var filtered = getFilteredItems();
  if (allBox) {
    if (filtered.length === 0) {
      allBox.checked = false;
      allBox.indeterminate = false;
    } else {
      allBox.checked = count === filtered.length;
      allBox.indeterminate = count > 0 && count < filtered.length;
    }
  }

  if (count === 0) {
    bar.classList.add('hidden');
    return;
  }

  bar.classList.remove('hidden');
  bar.style.bottom = globalBatchRunning() ? '48px' : '0';
  countEl.textContent = count + ' selected';

  var states = Object.values(selectedItems).map(function(v) { return v.state; });

  var triageCount = states.filter(function(s) { return validStates.triage.indexOf(s) !== -1; }).length;
  var hardenCount = states.filter(function(s) { return validStates.harden.indexOf(s) !== -1; }).length;
  var runCount = states.filter(function(s) { return validStates.run.indexOf(s) !== -1; }).length;

  var triageBtn = document.getElementById('bulk-triage-btn');
  var hardenBtn = document.getElementById('bulk-harden-btn');
  var runBtn = document.getElementById('bulk-run-btn');

  var batchRunning = globalBatchRunning();
  triageBtn.disabled = triageCount === 0 || batchRunning;
  triageBtn.textContent = triageCount > 0 ? 'Triage (' + triageCount + ')' : 'Triage';

  hardenBtn.disabled = hardenCount === 0 || batchRunning;
  hardenBtn.textContent = hardenCount > 0 ? 'Harden (' + hardenCount + ')' : 'Harden';

  runBtn.disabled = runCount === 0 || batchRunning;
  runBtn.textContent = runCount > 0 ? 'Run (' + runCount + ')' : 'Run';
}

export async function loadQueue() {
  try {
    // The page groups, filters and counts the whole queue client-side, so it asks for the largest page
    // (LIST_LIMIT_MAX in sova/db/limits.py) rather than the endpoint's default of 100.
    var data = await fetchAPI(apiUrl('/queue?limit=500'));
    queueData = data.queue;
    queueTruncated = data.truncated === true;
    var selectAllWrapper = document.getElementById('select-all-wrapper');
    var filterBar = document.getElementById('filter-bar');

    if (data.queue.length === 0) {
      selectAllWrapper.style.display = 'none';
      filterBar.classList.add('hidden');
      document.getElementById('queue-content').innerHTML = emptyStateHtml('No actionable issues in queue',
        'Issues appear here when they have agent-managed labels');
      return;
    }

    selectAllWrapper.style.display = 'flex';
    filterBar.classList.remove('hidden');
    populateFilterDropdowns();
    renderFilteredQueue();
  } catch (e) {
    console.error('Failed to load queue:', e);
  }
}

// The queue holds more issues than one response carries: say so, since the filters, counts and bulk selection
// below cover only the issues loaded.
function truncationNoticeHtml() {
  if (!queueTruncated) return '';
  return '<p class="text-xs text-accent-yellow mb-3">Showing the first ' + queueData.length + ' queued issues; ' +
    'the queue holds more. Filters, counts and selection cover only these; the rest are in the tracker.</p>';
}

export function renderFilteredQueue() {
  var container = document.getElementById('queue-content');
  var filtered = getFilteredItems();
  var clearBtn = document.getElementById('filter-clear-btn');
  if (clearBtn) clearBtn.style.display = hasActiveFilters() ? 'inline-flex' : 'none';

  if (queueData.length > 0 && filtered.length === 0) {
    container.innerHTML = truncationNoticeHtml() +
      emptyStateHtml('No issues match filters', 'Try adjusting your search or filter criteria');
    return;
  }

  var groups = {};
  filtered.forEach(function(item) {
    var g = item.state;
    if (!groups[g]) groups[g] = [];
    groups[g].push(item);
  });

  var html = '';
  stateGroupOrder.forEach(function(state) {
    var items = groups[state];
    if (!items || items.length === 0) return;

    var isDimmed = state === 'needs_spec';
    var groupClasses = isDimmed ? ' opacity-60' : '';

    html += '<div class="mt-6 first:mt-0">' +
      '<div class="flex items-center gap-3 mb-3">' +
        '<h3 class="text-sm font-medium text-gray-400 whitespace-nowrap">' + escapeHtml(groupStateLabel(items)) + '</h3>' +
        '<span class="text-xs text-gray-600">(' + items.length + ')</span>' +
        '<div class="flex-1 border-t border-gray-700/30"></div>' +
      '</div>' +
      '<div class="space-y-2' + groupClasses + '">';

    var phaseGroups = {};
    var phaseOrder = [];
    items.forEach(function(item) {
      var po = item.phase_order || 99;
      if (!phaseGroups[po]) {
        phaseGroups[po] = [];
        phaseOrder.push(po);
      }
      phaseGroups[po].push(item);
    });
    phaseOrder.sort(function(a, b) { return a - b; });

    var hasMultiplePhases = phaseOrder.length > 1 || (phaseOrder.length === 1 && phaseOrder[0] !== 99);
    phaseOrder.forEach(function(po) {
      var phaseItems = phaseGroups[po];
      if (hasMultiplePhases) {
        var phaseLabel = po < 99 ? 'Phase ' + po : 'No phase';
        html += '<div class="ml-2 mt-3 first:mt-0 mb-1">' +
          '<span class="text-xs font-medium text-gray-500">' + escapeHtml(phaseLabel) + '</span>' +
          '<span class="text-xs text-gray-600 ml-1">(' + phaseItems.length + ')</span>' +
        '</div>';
      }
      phaseItems.forEach(function(item) {
        html += renderQueueCard(item);
      });
    });

    html += '</div></div>';
  });

  container.innerHTML = truncationNoticeHtml() + html;
  updateSelectionUI();
}

export function getQueueData() {
  return queueData;
}

export function getSelectedItems() {
  return selectedItems;
}

export function clearSelection() {
  selectedItems = {};
}

export function init() {
  document.getElementById('select-all').addEventListener('change', function() { toggleSelectAll(); });
  // A card's checkbox, rebuilt on every render, selects or clears its issue.
  document.getElementById('queue-content').addEventListener('change', function(e) {
    var cb = e.target.closest('input[data-select-issue]');
    if (cb) toggleSelection(cb.dataset.selectIssue, cb.dataset.selectState);
  });
  registerActions({ 'queue-deselect': function() { deselectAll(); } });
  // A batch started or cleared (here, or found running on the server) moves the bulk bar and toggles its buttons.
  document.addEventListener('sova:batch-change', function() { updateSelectionUI(); });
}
