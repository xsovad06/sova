// The header (the supervisor switch and Poll Now) and the side panels: status, CodeRabbit quota, CI budget and
// planner health.

import { registerActions } from '../../components/actions.js';
import { loadDecisions } from './decisions.js';
import { invalidateGraph, loadGraph } from './graph.js';
import { loadPlan } from './plan.js';

// Supervisor on/off and its switches (settingSwitch in core/setting-controls.js). Saving supervisor.enabled starts or stops the daemon
// itself (_reload_daemon_config), so the page only refreshes its status, then polls briefly until a started daemon
// reports running.
let _confirmPoll = null;

function _stopConfirmPoll() {
  if (_confirmPoll) { clearInterval(_confirmPoll); _confirmPoll = null; }
}

function _confirmRunning() {
  _stopConfirmPoll();
  let attempts = 0;
  _confirmPoll = setInterval(async () => {
    attempts++;
    const res = await fetch(apiUrl(`/supervisor/status`)).catch(() => null);
    const data = res && res.ok ? await res.json().catch(() => ({})) : {};
    if (data.running || attempts >= 5) {
      _stopConfirmPoll();
      await loadStatus();
    }
  }, 3000);
}

let _supervisorControls = {};

// Status
export async function loadStatus() {
  try {
    // A save that completes while this request is in flight makes its answer stale for the header switch.
    const savesBefore = settingSaveCount();
    const res = await fetch(apiUrl(`/supervisor/status`));
    // A failed request keeps the last known state: an error body has no `enabled`, which would read as disabled.
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    const label = document.getElementById('supervisor-toggle-label');
    const pollBtn = document.getElementById('poll-btn');

    const enabledSwitch = _supervisorControls['supervisor.enabled'];
    if (enabledSwitch && settingSaveCount() === savesBefore) enabledSwitch.sovaSetValue(!!data.enabled);

    if (!data.enabled) {
      label.textContent = 'Disabled';
      label.className = 'text-xs text-gray-400';
      pollBtn.disabled = true;
      document.getElementById('status-panel').innerHTML =
        '<p class="text-xs text-gray-500">Supervisor is disabled. Enable it above to start the daemon.</p>';
      return;
    }

    if (data.running) {
      label.textContent = 'Running';
      label.className = 'text-xs text-accent-green';
      pollBtn.disabled = false;
    } else {
      label.textContent = 'Enabled (starting...)';
      label.className = 'text-xs text-accent-yellow';
      pollBtn.disabled = true;
    }

    const lastPoll = data.last_poll_at
      ? new Date(data.last_poll_at.endsWith('Z') ? data.last_poll_at : data.last_poll_at + 'Z').toLocaleTimeString()
      : 'never';
    document.getElementById('status-panel').innerHTML = `
      <div class="flex justify-between"><span>Status</span><span class="${data.running ? 'text-accent-green' : 'text-accent-yellow'}">${data.running ? 'Running' : 'Starting...'}</span></div>
      <div class="flex justify-between"><span>Poll interval</span><span class="text-gray-300">${data.poll_interval_seconds ?? '—'}s</span></div>
      <div class="flex justify-between"><span>Log retention</span><span class="text-gray-300">${data.log_retention_days ?? '—'}d</span></div>
      <div class="flex justify-between"><span>Last poll</span><span class="text-gray-300">${lastPoll}</span></div>
    `;
  } catch (e) {
    console.error('Failed to load supervisor status:', e);
  }
}

// Quota
export async function loadQuota() {
  try {
    const res = await fetch(apiUrl(`/quota/coderabbit`));
    if (!res.ok) {
      document.getElementById('quota-panel').innerHTML = '<p class="text-xs text-gray-500">CodeRabbit quota tracking not configured</p>';
      return;
    }
    const data = await res.json();
    const panel = document.getElementById('quota-panel');

    if (!data.enabled) {
      panel.innerHTML = '<p class="text-xs text-gray-500">CodeRabbit quota tracking disabled</p>';
      return;
    }

    const statusColor = data.can_create_pr ? 'text-accent-green' : 'text-accent-red';
    const limit = data.reviews_per_hour || 0;
    const available = limit === 0 ? 'No limit' : `${Math.max(limit - (data.reviews_in_window || 0), 0)} of ${limit} available`;
    panel.innerHTML = `
      <div class="flex justify-between text-xs"><span class="text-gray-400">Status</span><span class="${statusColor} font-medium">${data.can_create_pr ? 'Available' : 'Throttled'}</span></div>
      <div class="flex justify-between text-xs"><span class="text-gray-400">Reviews</span><span class="text-gray-300">${available}</span></div>
      ${data.next_available_minutes != null ? `<div class="flex justify-between text-xs"><span class="text-gray-400">Next available</span><span class="text-gray-300">${Math.ceil(data.next_available_minutes)}m</span></div>` : ''}
    `;
  } catch (e) {
    document.getElementById('quota-panel').innerHTML = '<p class="text-xs text-gray-500">Failed to load quota status</p>';
  }
}

// CI Budget
export async function loadCIBudget() {
  try {
    const res = await fetch(apiUrl(`/supervisor/ci-budget`));
    if (!res.ok) {
      document.getElementById('ci-budget-panel').innerHTML = '<p class="text-xs text-gray-500">CI budget data unavailable</p>';
      return;
    }
    const data = await res.json();
    const panel = document.getElementById('ci-budget-panel');

    if (data.total === 0 && data.remaining === 0) {
      panel.innerHTML = '<p class="text-xs text-gray-500">CI Minutes: not configured</p>';
      return;
    }

    let statusLabel, statusColor;
    if (data.block) {
      statusLabel = 'Critical';
      statusColor = 'text-accent-red';
    } else if (data.warn) {
      statusLabel = 'Low';
      statusColor = 'text-accent-yellow';
    } else {
      statusLabel = 'OK';
      statusColor = 'text-accent-green';
    }

    panel.innerHTML = `
      <div class="text-xs font-medium text-gray-400 mb-1">CI Minutes</div>
      <div class="flex justify-between text-xs"><span class="text-gray-400">Used</span><span class="text-gray-300">${data.used} / ${data.total}</span></div>
      <div class="flex justify-between text-xs"><span class="text-gray-400">Remaining</span><span class="text-gray-300">${data.remaining} min</span></div>
      <div class="flex justify-between text-xs"><span class="text-gray-400">Status</span><span class="${statusColor} font-medium">${statusLabel}</span></div>
    `;
  } catch (e) {
    document.getElementById('ci-budget-panel').innerHTML = '<p class="text-xs text-gray-500">Failed to load CI budget</p>';
  }
}

// Planner Health
function _fmtPlannerTimestamp(iso) {
  if (!iso) return 'never';
  return new Date(iso.endsWith('Z') ? iso : iso + 'Z').toLocaleString();
}

let _plannerHealthAutoPolled = false;

export async function loadPlannerHealth() {
  const panel = document.getElementById('planner-health-panel');
  try {
    const res = await fetch(apiUrl(`/supervisor/planner-health`));
    if (!res.ok) {
      panel.innerHTML = '<p class="text-xs text-gray-500">Planner health data unavailable</p>';
      return;
    }
    const data = await res.json();

    if (!data.success_count && !data.failure_count) {
      panel.innerHTML = emptyStateHtml('No planner activity yet', 'LLM planning may be disabled');
      // Health counters are in-memory and reset on server restart, so a
      // fresh dashboard load always sees this until the next poll cycle.
      // Trigger one immediately, once per page load, so first-visit doesn't
      // sit empty for a full poll_interval_seconds; a project with LLM
      // planning genuinely disabled just gets one harmless extra poll call.
      if (!_plannerHealthAutoPolled) {
        _plannerHealthAutoPolled = true;
        fetch(apiUrl(`/supervisor/poll`), { method: 'POST' })
          .then(() => setTimeout(loadPlannerHealth, 3000))
          .catch(() => {});
      }
      return;
    }

    const failureColor = data.failure_count > 0 ? 'text-accent-red' : 'text-gray-300';
    panel.innerHTML = `
      <div class="flex justify-between"><span>Successes</span><span class="text-accent-green">${data.success_count}</span></div>
      <div class="flex justify-between"><span>Failures</span><span class="${failureColor}">${data.failure_count}</span></div>
      <div class="flex justify-between"><span>Last success</span><span class="text-gray-300">${esc(_fmtPlannerTimestamp(data.last_success_at))}</span></div>
      <div class="flex justify-between"><span>Last failure</span><span class="text-gray-300">${esc(_fmtPlannerTimestamp(data.last_failure_at))}</span></div>
    `;
  } catch (e) {
    panel.innerHTML = '<p class="text-xs text-gray-500">Failed to load planner health</p>';
  }
}

// Manual poll
async function triggerPoll() {
  const btn = document.getElementById('poll-btn');
  btn.disabled = true;
  btn.textContent = 'Polling...';
  try {
    const res = await fetch(apiUrl(`/supervisor/poll`), { method: 'POST' });
    if (!res.ok) {
      showToast(await getErrorDetail(res, 'Poll failed'), 'error');
      btn.disabled = false;
      btn.textContent = 'Poll Now';
      return;
    }
    setTimeout(() => {
      loadDecisions(); loadQuota(); loadCIBudget();
      invalidateGraph(); // force graph refresh after manual poll
      loadGraph();
      loadPlan();
      btn.disabled = false;
      btn.textContent = 'Poll Now';
    }, 2000);
  } catch (e) {
    btn.disabled = false;
    btn.textContent = 'Poll Now';
  }
}

export function init() {
  _supervisorControls = mountSettingControls(document, {
    'supervisor.enabled': {
      onValue: (on) => ['supervisor-off-note', 'supervisor-off-note-phone']
        .forEach(id => document.getElementById(id).classList.toggle('hidden', on)),
      onSaved: async (on) => {
        if (on) _confirmRunning(); else _stopConfirmPoll();
        await loadStatus();
      },
    },
  });
  registerActions({ 'supervisor-poll': triggerPoll });
  window.addEventListener('beforeunload', _stopConfirmPoll);
}
