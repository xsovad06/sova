// The PR Metrics page's Backfill: fetches the window's PR events from GitHub, reports the result in the status line
// for 8 s, then reloads the panels.

import { registerActions } from '../../components/actions.js';
import { getSelectedWindow, loadAll } from './metrics.js';

async function runBackfill() {
  var btn = document.getElementById('backfill-btn');
  var status = document.getElementById('backfill-status');
  btn.disabled = true;
  btn.textContent = 'Running...';
  status.className = 'mb-4 px-4 py-3 rounded text-sm bg-accent/10 border border-accent/30 text-accent';
  status.textContent = 'Backfilling PR events from GitHub...';
  status.classList.remove('hidden');

  try {
    var result = await fetchAPI(apiUrl('/prs/metrics/backfill?days=' + getSelectedWindow()), {method: 'POST'});
    status.className = 'mb-4 px-4 py-3 rounded text-sm bg-accent-green/10 border border-accent-green/30 text-accent-green';
    status.textContent = 'Backfill complete: ' + result.events_created + ' events created.';
    await loadAll();
  } catch (err) {
    status.className = 'mb-4 px-4 py-3 rounded text-sm bg-accent-red/10 border border-accent-red/30 text-accent-red';
    status.textContent = 'Backfill failed: ' + (err.message || 'Unknown error');
    console.error('Backfill failed:', err);
  } finally {
    btn.disabled = false;
    btn.textContent = 'Backfill';
    setTimeout(function() { status.classList.add('hidden'); }, 8000);
  }
}

export function init() {
  registerActions({
    'pr-metrics-backfill': function() { runBackfill(); },
  });
}
