// The PR Metrics page's panels: the summary cards, the monthly trend bars and the per-contributor table, for the time
// window the header select picks. A load started after another drops the older one's late answers.

import { registerActions } from '../../components/actions.js';

var _selectedDays = 90;
var _loadGeneration = 0;

// The window in days of the last load, which a backfill also covers.
export function getSelectedWindow() {
  return _selectedDays;
}

function getSelectedDays() {
  return parseInt(document.getElementById('days-select').value, 10) || 90;
}

function fmtVal(v, suffix) {
  if (v === null || v === undefined) return '--';
  return v + (suffix || '');
}

async function loadSummary(gen, days) {
  try {
    var data = await fetchAPI(apiUrl('/prs/metrics/summary?days=' + days));
    if (gen !== _loadGeneration) return;

    var totalEvents = (data.total_prs_merged || 0) + (data.total_prs_closed || 0);
    if (totalEvents === 0) {
      document.getElementById('empty-state').classList.remove('hidden');
      document.getElementById('summary-section').classList.add('hidden');
      return;
    }
    document.getElementById('empty-state').classList.add('hidden');
    document.getElementById('summary-section').classList.remove('hidden');

    document.getElementById('metric-cycle-time').textContent = fmtVal(data.cycle_time_median_hours, 'h');
    // A load that follows a failed one takes back the card's colour along with its value.
    setColorClasses(document.getElementById('metric-cycle-time'), 'text-accent-green');
    document.getElementById('metric-wait-review').textContent = fmtVal(data.wait_to_review_median_hours, 'h');
    document.getElementById('metric-wait-merge').textContent = fmtVal(data.wait_to_merge_median_hours, 'h');
    document.getElementById('metric-throughput').textContent = fmtVal(data.throughput_per_week);
    document.getElementById('metric-reviewers').textContent = fmtVal(data.reviewers_per_pr);

    var adds = data.total_additions || 0;
    var dels = data.total_deletions || 0;
    document.getElementById('metric-churn').textContent = (adds + dels).toLocaleString();
    document.getElementById('metric-churn-detail').textContent = '+' + adds.toLocaleString() + ' / -' + dels.toLocaleString();
  } catch (err) {
    if (gen !== _loadGeneration) return;
    document.getElementById('metric-cycle-time').textContent = 'Error';
    setColorClasses(document.getElementById('metric-cycle-time'), 'text-red-400');
    console.error('Failed to load PR metrics summary:', err);
  }
}

async function loadTrends(gen, days) {
  try {
    var data = await fetchAPI(apiUrl('/prs/metrics/trends?days=' + days));
    if (gen !== _loadGeneration) return;
    var monthly = data.monthly || [];
    var container = document.getElementById('trend-chart');

    if (monthly.length === 0) {
      container.innerHTML = emptyStateHtml('No trend data');
      return;
    }

    var maxCount = Math.max(...monthly.map(function(m) { return m.merged_count; }), 1);
    var barHtml = monthly.map(function(m) {
      var pct = (m.merged_count / maxCount) * 100;
      var ctLabel = m.avg_cycle_time_hours !== null ? m.avg_cycle_time_hours + 'h avg' : '';
      return '<div class="flex flex-col items-center flex-1 group">' +
        '<div class="flex-1 flex flex-col items-center justify-end w-full">' +
          '<span class="text-xs text-gray-500 opacity-0 group-hover:opacity-100 transition-opacity mb-1">' +
            escapeHtml(m.merged_count + ' PRs' + (ctLabel ? ', ' + ctLabel : '')) +
          '</span>' +
          '<div class="w-full bg-accent/70 rounded-t transition-all" style="height: ' + Math.max(pct, 4) + '%"></div>' +
        '</div>' +
        '<span class="text-xs text-gray-600 mt-1">' + escapeHtml(m.month) + '</span>' +
      '</div>';
    }).join('');

    container.innerHTML = '<div class="flex gap-1 h-40">' + barHtml + '</div>';
  } catch (err) {
    if (gen !== _loadGeneration) return;
    document.getElementById('trend-chart').innerHTML = '<p class="text-red-400 text-sm">Failed to load trends</p>';
    console.error('Failed to load PR trends:', err);
  }
}

async function loadAuthors(gen, days) {
  try {
    var data = await fetchAPI(apiUrl('/prs/metrics/by-author?days=' + days));
    if (gen !== _loadGeneration) return;
    var authors = data.authors || [];
    var container = document.getElementById('author-table');

    if (authors.length === 0) {
      container.innerHTML = emptyStateHtml('No contributor data');
      return;
    }

    container.innerHTML = '<table class="w-full text-sm">' +
      '<thead><tr class="text-gray-500 text-xs uppercase">' +
        '<th class="text-left pb-2">Contributor</th>' +
        '<th class="text-right pb-2">PRs Merged</th>' +
        '<th class="text-right pb-2">Avg Cycle Time</th>' +
        '<th class="text-right pb-2">Additions</th>' +
        '<th class="text-right pb-2">Deletions</th>' +
      '</tr></thead>' +
      '<tbody>' + authors.map(function(a) {
        return '<tr class="border-t border-gray-700/30">' +
          '<td class="py-1.5 text-accent">' + escapeHtml(a.login) + '</td>' +
          '<td class="py-1.5 text-right text-gray-300">' + escapeHtml(a.prs_merged) + '</td>' +
          '<td class="py-1.5 text-right text-gray-400">' + fmtVal(a.avg_cycle_time_hours, 'h') + '</td>' +
          '<td class="py-1.5 text-right text-accent-green">+' + (a.additions || 0).toLocaleString() + '</td>' +
          '<td class="py-1.5 text-right text-accent-red">-' + (a.deletions || 0).toLocaleString() + '</td>' +
        '</tr>';
      }).join('') + '</tbody></table>';
  } catch (err) {
    if (gen !== _loadGeneration) return;
    document.getElementById('author-table').innerHTML = '<p class="text-red-400 text-sm">Failed to load contributor data</p>';
    console.error('Failed to load author stats:', err);
  }
}

export async function loadAll() {
  var gen = ++_loadGeneration;
  var days = _selectedDays;
  await Promise.all([loadSummary(gen, days), loadTrends(gen, days), loadAuthors(gen, days)]);
}

export function init() {
  document.getElementById('days-select').addEventListener('change', function() {
    _selectedDays = getSelectedDays();
    loadAll();
  });
  registerActions({
    'pr-metrics-refresh': function() { loadAll(); },
  });
  loadAll();
}
