// The Oversight page's findings list: the status filter, each finding's expandable detail, and its Create Issue and
// Dismiss actions.

import { actionAttrs, registerActions } from '../../components/actions.js';
import { flash } from './flash.js';
import { loadStatus } from './status.js';

function severityClass(sev) {
  if (sev === 'critical') return 'text-accent-red';
  if (sev === 'warning') return 'text-accent-yellow';
  return 'text-accent';
}

export async function loadFindings() {
  const status = document.getElementById('findings-filter').value;
  const container = document.getElementById('findings-container');
  try {
    const res = await fetch(apiUrl(`/oversight/findings?status=${status}&limit=50`));
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const d = await res.json();
    renderFindings(d.findings, status);
  } catch (err) {
    container.innerHTML = `<p class="text-sm text-accent-red">Failed to load findings</p>`;
  }
}

function renderFindings(findings, status) {
  const container = document.getElementById('findings-container');
  const title = document.getElementById('findings-title');
  const labels = {pending: 'Pending Findings', created: 'Created Findings', dismissed: 'Dismissed Findings'};
  title.textContent = (labels[status] || 'Findings') + (findings.length ? ` (${findings.length})` : '');

  if (findings.length === 0) {
    const msgs = {
      pending: 'No pending findings. All patterns addressed or no cycles run yet.',
      created: 'No findings with issues created yet.',
      dismissed: 'No dismissed findings.',
    };
    container.innerHTML = emptyStateHtml(msgs[status] || 'No findings');
    return;
  }

  let html = '<div class="space-y-2">';
  for (const f of findings) {
    const sevCls = severityClass(f.severity);
    const conf = (f.confidence * 100).toFixed(0) + '%';
    const issueLink = f.github_issue_number
      ? `<span class="text-xs text-accent">#${f.github_issue_number}</span>`
      : '';
    html += `<div class="border border-gray-700/30 rounded">` +
      `<button type="button" aria-expanded="false" class="w-full flex items-center gap-3 px-3 py-2 cursor-pointer select-none hover:bg-surface-hover/30 transition-colors text-left"${actionAttrs('oversight-toggle-finding')}>` +
        `<span class="text-xs font-medium ${sevCls} w-16 shrink-0">${esc(f.severity)}</span>` +
        `<span class="text-sm text-gray-300 flex-1 truncate">${esc(f.title)}</span>` +
        `<span class="text-xs text-gray-500 shrink-0">${esc(f.scope)}</span>` +
        `<span class="text-xs text-gray-500 shrink-0 w-10 text-right">${conf}</span>` +
        `${issueLink}` +
        `<span class="text-xs text-gray-600 shrink-0">&#9662;</span>` +
      `</button>` +
      `<div class="hidden px-3 pb-3 pt-1 border-t border-gray-700/20">` +
        (f.description ? `<p class="text-xs text-gray-400 mb-2 leading-relaxed">${esc(f.description)}</p>` : '') +
        (f.recommendation ? `<p class="text-xs text-gray-500 mb-3 leading-relaxed"><span class="text-gray-400 font-medium">Recommendation:</span> ${esc(f.recommendation)}</p>` : '') +
        `<div class="flex items-center gap-3 text-xs text-gray-500">` +
          `<span>${timeAgo(f.created_at, 'Never')}</span>` +
          (f.project_slug ? `<span>Project: ${esc(f.project_slug)}</span>` : '') +
        `</div>` +
        `<div class="flex items-center gap-2 mt-3">`;

    if (status === 'pending') {
      // sovaBtn() escapes every attrs value (core/components.js _attrsHtml), so the JSON's quotes stay inside it.
      const args = JSON.stringify([Number(f.id)]);
      html += sovaBtn('Create Issue', {variant: 'primary', attrs: {'data-action': 'oversight-create-issue', 'data-args': args}}) +
              sovaBtn('Dismiss', {variant: 'secondary', attrs: {'data-action': 'oversight-dismiss-finding', 'data-args': args}});
    } else if (f.github_issue_number) {
      html += `<span class="text-xs text-accent-green">Issue #${f.github_issue_number} created</span>`;
    } else if (f.dismissed) {
      html += `<span class="text-xs text-gray-500">Dismissed</span>`;
    }

    html += `</div></div></div>`;
  }
  html += '</div>';
  container.innerHTML = html;
}

function toggleFinding(header) {
  const detail = header.nextElementSibling;
  const arrow = header.querySelector('span:last-child');
  detail.classList.toggle('hidden');
  const expanded = !detail.classList.contains('hidden');
  arrow.innerHTML = expanded ? '&#9652;' : '&#9662;';
  header.setAttribute('aria-expanded', String(expanded));
}

async function createIssue(findingId) {
  try {
    const res = await fetch(apiUrl(`/oversight/findings/${findingId}/create-issue`), {method: 'POST'});
    const d = await res.json();
    if (!res.ok) { flash(d.detail || 'Failed to create issue', 'error'); return; }
    flash('Issue #' + d.issue_number + ' created', 'success');
    loadFindings();
    loadStatus();
  } catch (err) {
    flash('Failed to create issue: ' + err.message, 'error');
  }
}

async function dismissFinding(findingId) {
  try {
    const res = await fetch(apiUrl(`/oversight/findings/${findingId}/dismiss`), {method: 'POST'});
    if (!res.ok) { const d = await res.json(); flash(d.detail || 'Failed to dismiss', 'error'); return; }
    flash('Finding dismissed', 'success');
    loadFindings();
    loadStatus();
  } catch (err) {
    flash('Failed to dismiss: ' + err.message, 'error');
  }
}

export function init() {
  registerActions({
    'oversight-toggle-finding': (el) => toggleFinding(el),
    'oversight-create-issue': (el, e, findingId) => createIssue(findingId),
    'oversight-dismiss-finding': (el, e, findingId) => dismissFinding(findingId),
  });
  document.getElementById('findings-filter').addEventListener('change', () => loadFindings());
}
