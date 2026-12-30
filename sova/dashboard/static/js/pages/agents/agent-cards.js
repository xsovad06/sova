import { actionAttrs } from './actions.js';
import { updateLogTabs } from './log-viewer.js';
import { loadPlan } from './plan-card.js';

// What the Work page shows about runs outside the board: the log viewer's tab per running agent, and a planner run
// that just ended without a plan. The plan itself is plan-card.js's, reloaded here when a planner run ends. Issue
// runs are on the board (work/board.js); this module renders no agent card for them.

var _completedCleanupTimer = null;
var _lastFingerprint = null;
var _lastPlanners = '';
var _lastActiveAgents = [];
var _lastActiveTruncated = false;

// The last load's running agents, for the log viewer's tab strip: a click on "View log" has no fetch of its
// own, and the strip must repaint at once. A getter, never an exported `var`: an importer cannot assign to one.
export function getActiveAgents() { return _lastActiveAgents; }
// Whether the last load's list was cut by the endpoint's limit (more CLI-started runs are running than it lists).
export function isActiveListTruncated() { return _lastActiveTruncated; }

export async function loadAgents() {
  try {
    var data = await fetchAPI(apiUrl('/agents/active'));
    _lastActiveAgents = data.agents;
    _lastActiveTruncated = data.truncated === true;
    var planners = (data.completed || []).filter(function(a) { return a.role === 'planner'; });
    var plannerKey = planners.map(function(a) { return a.run_id + ':' + a.status; }).join(',');
    var fp = data.agents.map(function(a) { return a.run_id + ':' + a.status; }).join(',') + '|' +
      plannerKey + '|' + _lastActiveTruncated;
    if (fp === _lastFingerprint) return;
    _lastFingerprint = fp;
    updateLogTabs(data.agents);
    if (planners.length > 0 && plannerKey !== _lastPlanners) loadPlan();
    _lastPlanners = plannerKey;

    var host = document.getElementById('planner-results');
    if (!host) return;
    var failed = planners.filter(function(a) { return a.status !== 'done'; });
    host.innerHTML = failed.map(renderFailedPlanner).join('');
    host.classList.toggle('hidden', failed.length === 0);

    // The server keeps a finished run in `completed` for 30s: load again when the newest one expires.
    if (failed.length > 0) {
      var maxAge = 0;
      failed.forEach(function(agent) {
        var remaining = 30 - (agent.completed_seconds_ago || 0);
        if (remaining > maxAge) maxAge = remaining;
      });
      if (_completedCleanupTimer) clearTimeout(_completedCleanupTimer);
      _completedCleanupTimer = setTimeout(function() {
        _completedCleanupTimer = null;
        loadAgents();
      }, maxAge > 0 ? (maxAge + 1) * 1000 : 2000);
    }
  } catch (e) {
    console.error('Failed to load agents:', e);
  }
}

function renderFailedPlanner(agent) {
  var colors = roleColor(agent.role);
  var role = escapeHtml(formatRole(agent.role));
  // The border is the run status's registry colour, the same as the card's status badge.
  var borderColor = runStatusColors(agent.status).border;
  // liveElapsed, not a static string: the shared 1s .sova-status-elapsed ticker keeps it moving between loads.
  var agoText = liveElapsed(agent.completed_seconds_ago) + ' ago';
  return '<div class="bg-surface-card rounded-lg border ' + borderColor + ' p-4 cursor-pointer hover:opacity-90"' +
      actionAttrs('navigate', [pageUrl('/work/' + agent.run_id)]) + '>' +
    '<div class="flex flex-wrap items-center gap-2">' +
      '<span class="px-1.5 py-0.5 rounded text-xs font-medium ' + colors.bg + ' ' + colors.text + '">' + role + '</span>' +
      renderStatusBadge(agent.status) +
      '<span class="text-xs text-gray-500">' + agoText + '</span>' +
    '</div>' +
    '<p class="text-xs text-gray-400 mt-2">This planner run failed. Open the run to see why.</p>' +
  '</div>';
}

export function init() {
  loadAgents();
}
