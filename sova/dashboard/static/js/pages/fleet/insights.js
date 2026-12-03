// Fleet Insights: loads the fleet-wide run data and renders the health summary, the step failure leaderboard, the
// error clusters, the cost breakdown and the project scan status.

import { registerActions } from '../../components/actions.js';
import { openProposeDraft } from './propose.js';

let _lastFleetKey = null;

function fmtRate(rate) {
  return (rate * 100).toFixed(1) + '%';
}

function fmtCost(cost) {
  return '$' + Number(cost).toFixed(2);
}

function rateColorClass(rate) {
  if (rate === 0) return 'text-accent-green';
  if (rate < 0.1) return 'text-accent-yellow';
  return 'text-accent-red';
}

function renderFleet(data) {
  const key = JSON.stringify(data);
  if (key === _lastFleetKey) return;
  _lastFleetKey = key;

  // Health Summary
  document.getElementById('stat-total-runs').textContent = data.total_runs.toLocaleString();

  const srEl = document.getElementById('stat-success-rate');
  srEl.textContent = fmtRate(data.success_rate);
  setColorClasses(srEl, data.success_rate >= 0.8 ? 'text-accent-green' : data.success_rate >= 0.5 ? 'text-accent-yellow' : 'text-accent-red');

  document.getElementById('stat-total-cost').textContent = fmtCost(data.total_cost_usd);
  document.getElementById('stat-projects').textContent = data.projects_scanned.length;

  // Updated timestamp
  const updatedEl = document.getElementById('fleet-updated');
  if (data.generated_at) {
    const d = new Date(data.generated_at * 1000);
    updatedEl.textContent = 'Updated ' + d.toLocaleTimeString();
  } else {
    updatedEl.textContent = '';
  }

  // Step Failure Leaderboard
  const sfEl = document.getElementById('step-failures');
  sfEl.innerHTML = '';
  if (data.step_failure_stats.length === 0) {
    sfEl.innerHTML = emptyStateHtml('No step execution data');
  } else {
    let html = '<table class="w-full text-sm"><thead><tr class="text-xs text-gray-500 uppercase">' +
      '<th class="text-left py-1 pr-4">Step</th>' +
      '<th class="text-right py-1 pr-4">Total</th>' +
      '<th class="text-right py-1 pr-4">Failures</th>' +
      '<th class="text-right py-1 pr-4">Rate</th>' +
      '<th class="text-right py-1">Action</th>' +
      '</tr></thead><tbody>';
    for (const s of data.step_failure_stats) {
      const cc = rateColorClass(s.failure_rate);
      html += `<tr class="border-t border-gray-700/30">` +
        `<td class="py-2 pr-4 text-gray-300">${esc(s.step_name)}</td>` +
        `<td class="py-2 pr-4 text-right text-gray-400">${s.total_count}</td>` +
        `<td class="py-2 pr-4 text-right text-gray-400">${s.failure_count}</td>` +
        `<td class="py-2 pr-4 text-right ${cc}">${fmtRate(s.failure_rate)}</td>` +
        `<td class="py-2 text-right">` +
          // sovaBtn() escapes every attrs value (core/components.js _attrsHtml), so the JSON's quotes stay inside it.
          sovaBtn('Propose issue', {
            variant: 'primary', attrs: {'data-action': 'fleet-propose', 'data-args': JSON.stringify([s.step_name])},
          }) +
        `</td>` +
        '</tr>';
    }
    html += '</tbody></table>';
    sfEl.innerHTML = html;
  }

  // Error Clusters
  const ecEl = document.getElementById('error-clusters');
  ecEl.innerHTML = '';
  if (data.failure_clusters.length === 0) {
    ecEl.innerHTML = emptyStateHtml('No failure clusters');
  } else {
    let html = '<table class="w-full text-sm"><thead><tr class="text-xs text-gray-500 uppercase">' +
      '<th class="text-left py-1 pr-4">Pattern</th>' +
      '<th class="text-right py-1 pr-4">Count</th>' +
      '<th class="text-left py-1">Projects</th>' +
      '</tr></thead><tbody>';
    for (const c of data.failure_clusters) {
      html += '<tr class="border-t border-gray-700/30">' +
        `<td class="py-2 pr-4">` +
          `<span class="block min-w-0 max-w-md" data-tooltip="${esc(c.pattern)}" data-tooltip-align="start">` +
          `<span class="block truncate text-gray-300 font-mono text-xs">${esc(c.pattern)}</span></span></td>` +
        `<td class="py-2 pr-4 text-right text-accent-red">${c.count}</td>` +
        `<td class="py-2 text-gray-400 text-xs">${c.projects.map(esc).join(', ')}</td>` +
        '</tr>';
    }
    html += '</tbody></table>';
    ecEl.innerHTML = html;
  }

  // Cost Breakdown
  const cbEl = document.getElementById('cost-breakdown');
  cbEl.innerHTML = '';
  if (data.cost_by_project.length === 0) {
    cbEl.innerHTML = emptyStateHtml('No cost data');
  } else {
    let html = '<table class="w-full text-sm"><thead><tr class="text-xs text-gray-500 uppercase">' +
      '<th class="text-left py-1 pr-4">Project</th>' +
      '<th class="text-right py-1 pr-4">Runs</th>' +
      '<th class="text-right py-1 pr-4">Total Cost</th>' +
      '<th class="text-right py-1">Avg/Run</th>' +
      '</tr></thead><tbody>';
    for (const p of data.cost_by_project) {
      html += '<tr class="border-t border-gray-700/30">' +
        `<td class="py-2 pr-4 text-gray-300">${esc(p.slug)}</td>` +
        `<td class="py-2 pr-4 text-right text-gray-400">${p.run_count}</td>` +
        `<td class="py-2 pr-4 text-right text-accent-green">${fmtCost(p.total_cost_usd)}</td>` +
        `<td class="py-2 text-right text-gray-400">${fmtCost(p.avg_cost_per_run)}</td>` +
        '</tr>';
    }
    html += '</tbody></table>';
    cbEl.innerHTML = html;
  }

  // Retry effectiveness: a summary stat card, with the reason it has no figure on its detail line.
  const reEl = document.getElementById('stat-retry-success');
  const reDetail = document.getElementById('stat-retry-detail');
  if (data.total_runs === 0 || data.retry_success_rate === 0) {
    reEl.textContent = '--';
    setColorClasses(reEl, '');
    reDetail.textContent = data.total_runs === 0 ? 'No run data' : 'No retried runs in last 30 days';
  } else {
    reEl.textContent = fmtRate(data.retry_success_rate);
    setColorClasses(reEl, data.retry_success_rate >= 0.5 ? 'text-accent-green' : 'text-accent-yellow');
    reDetail.textContent = '';
  }

  // Project Scan Status
  const ssEl = document.getElementById('scan-status');
  ssEl.innerHTML = '';
  if (data.projects_scanned.length === 0 && data.projects_skipped.length === 0) {
    ssEl.innerHTML = emptyStateHtml('No projects scanned');
  } else {
    let html = '';
    if (data.projects_scanned.length > 0) {
      html += '<div class="mb-3"><p class="text-xs text-gray-500 uppercase mb-1">Scanned (' + data.projects_scanned.length + ')</p>';
      html += '<div class="flex flex-wrap gap-2">';
      for (const s of data.projects_scanned) {
        html += badgeHtml(s, {color: 'green'});
      }
      html += '</div></div>';
    }
    if (data.projects_skipped.length > 0) {
      html += '<div><p class="text-xs text-gray-500 uppercase mb-1">Skipped (' + data.projects_skipped.length + ')</p>';
      html += '<div class="flex flex-wrap gap-2">';
      for (const s of data.projects_skipped) {
        html += badgeHtml(s, {color: 'yellow'});
      }
      html += '</div></div>';
    }
    ssEl.innerHTML = html;
  }
}

export async function loadFleet(force) {
  const errorBanner = document.getElementById('fleet-error');
  try {
    const url = force ? apiUrl('/fleet-insights/data?force=true') : apiUrl('/fleet-insights/data');
    const res = await fetch(url);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    if (force) _lastFleetKey = null;
    errorBanner.classList.add('hidden');
    renderFleet(data);
  } catch (err) {
    console.error('Failed to load fleet insights:', err);
    errorBanner.textContent = 'Failed to load fleet insights. Retrying in 5 minutes.';
    errorBanner.classList.remove('hidden');
  }
}

export function init() {
  registerActions({
    'fleet-refresh': () => loadFleet(true),
    'fleet-propose': (el, e, step) => openProposeDraft(step),
  });
}
