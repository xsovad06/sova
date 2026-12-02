// A card's Start button and the bulk bar's Triage, Harden and Run actions.

import { registerActions } from '../agents/actions.js';
import { getQueueData, getSelectedItems, updateSelectionUI, validStates } from './queue.js';

async function startFromQueue(issue, role, e) {
  var btn = e.target;
  var originalLabel = btn.textContent;
  btn.disabled = true;
  btn.textContent = 'Starting...';

  try {
    var resp = await fetch(apiUrl('/queue/start/' + issue), {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ role: role || null }),
    });
    if (!resp.ok) {
      showToast(await getErrorDetail(resp, 'Failed to start agent'), 'error');
      btn.disabled = false;
      btn.textContent = originalLabel;
      return;
    }
    window.location.href = (window.SOVA_PROJECT_SLUG ? '/p/' + window.SOVA_PROJECT_SLUG : '') + '/work';
  } catch (e) {
    showToast('Failed to start agent: ' + e.message, 'error');
    btn.disabled = false;
    btn.textContent = originalLabel;
  }
}

async function executeBulkAction(action) {
  var eligible = validStates[action];
  var selectedItems = getSelectedItems();
  var issues = Object.keys(selectedItems).filter(function(id) {
    return eligible.indexOf(selectedItems[id].state) !== -1;
  });

  if (issues.length === 0) return;

  if (action === 'run') {
    // Filter out RESEARCHED issues with unapproved specs
    var blocked = [];
    var runnable = issues.filter(function(id) {
      var item = getQueueData().find(function(q) { return String(q.issue) === id; });
      if (item && item.state === 'researched' && item.spec_status && item.spec_status !== 'approved' && item.spec_status !== 'missing') {
        blocked.push('#' + id);
        return false;
      }
      return true;
    });
    if (blocked.length > 0) {
      showToast('Spec review required for: ' + blocked.join(', '), 'error');
    }
    if (runnable.length === 0) return;

    try {
      var resp = await fetch(apiUrl('/queue/batch'), {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ issues: runnable, action: 'run', options: {} }),
      });
      if (!resp.ok) {
        showToast(await getErrorDetail(resp, 'Failed to start batch run'), 'error');
        return;
      }
      var data = await resp.json();
      var failed = data.failed || [];
      failed.forEach(function(f) { showToast(f.error, 'error'); });
      if (data.started) {
        // Navigating away removes the toasts, so a skipped issue's toast stays readable before the redirect.
        setTimeout(function() {
          window.location.href = (window.SOVA_PROJECT_SLUG ? '/p/' + window.SOVA_PROJECT_SLUG : '') + '/work';
        }, failed.length ? 3000 : 0);
      }
    } catch (e) {
      showToast('Failed to start agent: ' + e.message, 'error');
    }
    return;
  }

  try {
    var resp = await fetch(apiUrl('/queue/batch'), {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ issues: issues, action: action, options: {} }),
    });
    if (!resp.ok) {
      showToast(await getErrorDetail(resp, 'Failed to start batch'), 'error');
      return;
    }
    var data = await resp.json();

    startGlobalBatch(data.batch_id, action, issues.length);
    updateSelectionUI();
  } catch (e) {
    showToast('Failed to start batch: ' + e.message, 'error');
  }
}

export function init() {
  registerActions({
    'queue-start': function(el, e, issue, role) { startFromQueue(issue, role, e); },
    'queue-bulk': function(el, e, action) { executeBulkAction(action); },
  });
}
