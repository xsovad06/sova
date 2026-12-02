// The run's Resume and Sync Commands buttons (Mark as Failed drives the live state, so run.js owns it).

import { registerActions } from '../agents/actions.js';

async function resumeRun() {
  var btn = document.getElementById('btn-resume');
  var issue = btn.dataset.issue;
  var role = btn.dataset.role;
  var runId = parseInt(btn.dataset.runId, 10);
  btn.disabled = true;
  btn.textContent = 'Resuming...';

  try {
    var cleanRole = role.startsWith('command:') ? null : role;
    var res = await fetch(apiUrl('/agents/start'), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ issue: issue, role: cleanRole, force: true, resume_run_id: runId }),
    });
    if (!res.ok) {
      showToast(await getErrorDetail(res, 'Failed to resume'), 'error');
      btn.disabled = false;
      btn.textContent = 'Resume';
      return;
    }
    var result = await res.json();

    var prefix = window.SOVA_PROJECT_SLUG ? '/p/' + window.SOVA_PROJECT_SLUG : '';
    window.location.href = prefix + '/work';
  } catch (e) {
    showToast('Failed to resume: ' + e.message, 'error');
    btn.disabled = false;
    btn.textContent = 'Resume';
  }
}

async function syncCommands(e) {
  var btn = e && e.target ? e.target : null;
  var status = (btn && btn.parentElement && btn.parentElement.querySelector('.sync-commands-status'))
    || document.getElementById('sync-commands-status');
  if (btn) { btn.disabled = true; btn.textContent = 'Syncing...'; }
  if (status) status.textContent = '';
  try {
    var res = await fetch(apiUrl('/setup/commands/sync'), {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
    });
    if (!res.ok) {
      var err = await res.json();
      if (status) { status.textContent = 'Error: ' + (err.detail || res.status); status.className = 'text-xs text-accent-red'; }
      if (btn) { btn.disabled = false; btn.textContent = 'Sync Commands'; }
      return;
    }
    var data = await res.json();
    var msg = data.updated + ' updated, ' + data.skipped + ' unchanged';
    if (data.conflicts.length > 0) msg += ', ' + data.conflicts.length + ' conflict(s)';
    if (status) { status.textContent = msg; status.className = 'text-xs text-accent-green'; }
    if (btn) btn.textContent = 'Synced';
    showToast('Commands synced: ' + msg, 'success');
  } catch (ex) {
    if (status) { status.textContent = 'Failed: ' + ex.message; status.className = 'text-xs text-accent-red'; }
    if (btn) { btn.disabled = false; btn.textContent = 'Sync Commands'; }
  }
}

export function init() {
  registerActions({
    'run-resume': function() { resumeRun(); },
    'sync-commands': function(el, e) { syncCommands(e); },
  });
}
