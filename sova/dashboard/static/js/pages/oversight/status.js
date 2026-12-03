// The Oversight page's header and stat strip: the agent's on/off switch and state, the last run and next wake, and
// Run Now.

import { registerActions } from '../../components/actions.js';
import { flash } from './flash.js';
import { loadFindings } from './findings.js';
import { loadRuns } from './runs.js';

// The header switch (settingSwitch in core/setting-controls.js) saves oversight.enabled; the save starts or stops the agent itself.
// "Starting..." is shown only this long after an enable save; an agent still not running after that is stopped.
const STARTING_WINDOW_MS = 10000;
let _enabledAt = 0;
let _oversightControls = {};

function timeUntil(iso) {
  if (!iso) return 'N/A';
  const ms = new Date(iso).getTime() - Date.now();
  if (ms <= 0) return 'imminent';
  const m = Math.floor(ms / 60000);
  if (m < 60) return 'in ' + m + 'm';
  return 'in ' + Math.floor(m / 60) + 'h ' + (m % 60) + 'm';
}

export async function loadStatus() {
  try {
    // A save that completes while this request is in flight makes its answer stale for the header switch.
    const savesBefore = settingSaveCount();
    const res = await fetch(apiUrl('/oversight/status'));
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const d = await res.json();

    const btn = document.getElementById('run-now-btn');
    const stateLabel = document.getElementById('oversight-state-label');
    const enabledSwitch = _oversightControls['oversight.enabled'];
    if (enabledSwitch && settingSaveCount() === savesBefore) enabledSwitch.sovaSetValue(!!d.enabled);

    if (!d.enabled) {
      stateLabel.textContent = 'Off';
      stateLabel.className = 'text-xs text-gray-400';
      btn.disabled = true;
    } else {
      const starting = !d.running && Date.now() - _enabledAt < STARTING_WINDOW_MS;
      stateLabel.textContent = d.running ? 'Running' : (starting ? 'Starting...' : 'Not running');
      stateLabel.className = d.running ? 'text-xs text-accent-green' : (starting ? 'text-xs text-accent-yellow' : 'text-xs text-accent-red');
      btn.disabled = !d.running;
    }

    const lastEl = document.getElementById('stat-last-run');
    const detailEl = document.getElementById('stat-last-run-detail');
    if (d.last_run) {
      lastEl.textContent = timeAgo(d.last_run.started_at, 'Never');
      detailEl.textContent = d.last_run.status + (d.last_run.duration_ms != null ? ' (' + (d.last_run.duration_ms / 1000).toFixed(1) + 's)' : '');
    } else {
      lastEl.textContent = 'Never';
      detailEl.textContent = '';
    }

    document.getElementById('stat-next-wake').textContent = d.running ? timeUntil(d.next_wake_approx) : (d.enabled ? 'Stopped' : 'Disabled');
    document.getElementById('stat-pending').textContent = d.pending_findings_count;
    document.getElementById('stat-issues-week').textContent = d.issues_proposed_this_week;
  } catch (err) {
    console.error('Failed to load oversight status:', err);
  }
}

// Run Now
async function triggerRunNow() {
  const btn = document.getElementById('run-now-btn');
  btn.disabled = true;
  btn.textContent = 'Running...';
  try {
    const res = await fetch(apiUrl('/oversight/run-now'), {method: 'POST'});
    if (!res.ok) {
      const d = await res.json().catch(() => ({}));
      flash(d.detail || 'Failed to trigger run', 'error');
      return;
    }
    flash('Oversight cycle triggered. Results will appear shortly.', 'success');
    setTimeout(() => { loadStatus(); loadRuns(); loadFindings(); }, 10000);
  } catch (err) {
    flash('Failed to trigger run: ' + err.message, 'error');
  } finally {
    btn.disabled = false;
    btn.textContent = 'Run Now';
  }
}

export function init() {
  _oversightControls = mountSettingControls(document, {
    'oversight.enabled': { onSaved: (on) => { _enabledAt = on ? Date.now() : 0; loadStatus(); } },
  });
  registerActions({
    'oversight-run-now': () => triggerRunNow(),
  });
}
