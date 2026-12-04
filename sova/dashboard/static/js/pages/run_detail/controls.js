// The run's Resume and Sync Commands buttons (Mark as Failed drives the live state, so run.js owns it).

import { registerActions } from '../../components/actions.js';
import { restartableRun } from './run.js';

async function resumeRun() {
  var run = restartableRun();
  if (!run) return;
  var btn = document.getElementById('btn-resume');
  // The request's issue is a string ("" when the run has none, a PR-only run); a command run resumes with no role.
  var issue = run.issue === null || run.issue === undefined ? '' : String(run.issue);
  var role = typeof run.role === 'string' && !run.role.startsWith('command:') ? run.role : null;
  btn.disabled = true;
  btn.textContent = 'Resuming...';

  try {
    var res = await fetch(apiUrl('/agents/start'), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ issue: issue, role: role, force: true, resume_run_id: run.id }),
    });
    if (!res.ok) {
      showToast(await getErrorDetail(res, 'Failed to resume'), 'error');
      btn.disabled = false;
      btn.textContent = 'Resume';
      return;
    }
    window.location.href = pageUrl('/work');
  } catch (e) {
    showToast('Failed to resume: ' + e.message, 'error');
    btn.disabled = false;
    btn.textContent = 'Resume';
  }
}

// btn is the [data-action] button the dispatcher matched, not e.target, which may be a label or icon inside it.
async function syncCommands(btn) {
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
    // The sync also refreshed the worktrees' copies; the server words the line (WorktreeRefresh.summary()).
    if (data.worktrees && data.worktrees.summary) msg += '. ' + data.worktrees.summary;
    // A refresh that failed or skipped a busy worktree leaves the sync retryable: the primary checkout is current
    // but a worktree is not, and a busy one is refreshed by the next sync once its agent has exited.
    var wt = data.worktrees || {};
    if (wt.error || (wt.failed || []).length || (wt.busy || []).length) {
      if (status) { status.textContent = msg; status.className = 'text-xs text-accent-yellow'; }
      if (btn) { btn.disabled = false; btn.textContent = 'Sync Commands'; }
      showToast('Commands synced, but not every worktree was refreshed: ' + msg, 'warning');
      return;
    }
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
    'sync-commands': function(el) { syncCommands(el); },
  });
}
