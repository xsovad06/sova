// The Oversight page's run history table.

export async function loadRuns() {
  const container = document.getElementById('runs-container');
  try {
    const res = await fetch(apiUrl('/oversight/runs?limit=20'));
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const d = await res.json();
    renderRuns(d.runs);
  } catch (err) {
    container.innerHTML = `<p class="text-sm text-accent-red">Failed to load run history</p>`;
  }
}

function renderRuns(runs) {
  const container = document.getElementById('runs-container');
  if (runs.length === 0) {
    container.innerHTML = emptyStateHtml('No runs yet.', 'The oversight agent has not completed any cycles.');
    return;
  }

  let html = '<table class="w-full text-sm"><thead><tr class="text-xs text-gray-500 uppercase">' +
    '<th class="text-left py-1 pr-4">Cycle</th>' +
    '<th class="text-left py-1 pr-4">When</th>' +
    '<th class="text-left py-1 pr-4">Status</th>' +
    '<th class="text-right py-1 pr-4">Findings</th>' +
    '<th class="text-right py-1 pr-4">Issues</th>' +
    '<th class="text-right py-1 pr-4">Duration</th>' +
    '<th class="text-left py-1">Error</th>' +
    '</tr></thead><tbody>';

  for (const r of runs) {
    const dur = r.duration_ms != null ? (r.duration_ms / 1000).toFixed(1) + 's' : '--';
    html += '<tr class="border-t border-gray-700/30">' +
      `<td class="py-2 pr-4 text-gray-400 font-mono text-xs">#${r.cycle_number}</td>` +
      `<td class="py-2 pr-4 text-gray-400 text-xs"${r.started_at ? ` data-tooltip="${esc(r.started_at)}"` : ''}>${timeAgo(r.started_at, 'Never')}</td>` +
      `<td class="py-2 pr-4">${statusBadge(r.status)}</td>` +
      `<td class="py-2 pr-4 text-right text-gray-300">${r.findings_count}</td>` +
      `<td class="py-2 pr-4 text-right ${r.issues_created > 0 ? 'text-accent-green' : 'text-gray-500'}">${r.issues_created}</td>` +
      `<td class="py-2 pr-4 text-right text-gray-400 text-xs">${dur}</td>` +
      `<td class="py-2 text-xs text-accent-red">${r.error ? `<span class="block min-w-0 max-w-[200px]" data-tooltip="${esc(r.error)}" data-tooltip-align="start"><span class="block truncate">${esc(r.error)}</span></span>` : ''}</td>` +
      '</tr>';
  }
  html += '</tbody></table>';
  container.innerHTML = html;
}
