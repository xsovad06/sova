// The decisions panel: the supervisor's logged decisions and activity, filtered by component and event type.


// An entry's colour token, from the display registry: its action's (SOVA_DISPLAY.decision_actions), else its event
// type's (decision_events), else gray.
export function decisionTone(d) {
  const row = displayRow('decision_actions', d.action) || displayRow('decision_events', d.event_type);
  return row ? row.color : 'gray';
}

// Decisions / Activity Stream
export async function loadDecisions() {
  const component = document.getElementById('filter-component').value;
  const eventType = document.getElementById('filter-type').value;
  const params = new URLSearchParams();
  if (component) params.set('component', component);
  if (eventType) params.set('event_type', eventType);

  try {
    const res = await fetch(apiUrl(`/supervisor/decisions?${params}`));
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    const list = document.getElementById('decisions-list');

    if (!data.decisions || data.decisions.length === 0) {
      list.innerHTML = emptyStateHtml('No decisions logged yet');
      return;
    }

    list.innerHTML = data.decisions.map(d => {
      const actionColor = tokenClasses(decisionTone(d)).text;
      const ts = d.created_at;
      const utcTs = ts && !ts.includes('+') && !ts.endsWith('Z') ? ts + 'Z' : ts;
      const time = utcTs ? new Date(utcTs).toLocaleTimeString() : '';
      const issue = d.issue_number ? `#${d.issue_number}` : '';
      return `<div class="flex items-start gap-3 py-1.5 px-2 rounded hover:bg-gray-700/20 text-xs">
        <span class="text-gray-600 shrink-0 w-16">${time}</span>
        <span class="text-gray-500 shrink-0 w-20">${esc(d.component)}</span>
        <span class="${actionColor} shrink-0 w-28">${esc(d.action)}${issue ? ` ${issue}` : ''}</span>
        <span class="text-gray-400 truncate">${esc(d.detail)}</span>
      </div>`;
    }).join('');
  } catch (e) {
    document.getElementById('decisions-list').innerHTML =
      '<p class="text-xs text-accent-red text-center py-4">Failed to load decisions</p>';
  }
}

export function init() {
  ['filter-component', 'filter-type'].forEach(id => {
    document.getElementById(id).addEventListener('change', () => loadDecisions());
  });
}
