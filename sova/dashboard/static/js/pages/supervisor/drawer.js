// The action drawer under the graph: one issue's state, badges and the actions it offers (start an agent, copy a
// command, call an API action, add it to the queue).

import { registerActions } from '../../components/actions.js';
import { githubRepo } from './context.js';
import { loadGraph } from './graph.js';
import { drawerLaneBadge, drawerModeBadges, drawerQueueHtml } from './graph-model.js';

function _fmtElapsed(secs) {
  if (secs < 60) return secs + 's';
  const m = Math.floor(secs / 60), s = secs % 60;
  return m + 'm' + (s ? ' ' + s + 's' : '');
}

// Action drawer
export function showDrawer(node) {
  const oldBadges = document.getElementById('drawer-status-badges');
  if (oldBadges) oldBadges.remove();
  const drawer = document.getElementById('action-drawer');
  drawer.classList.remove('hidden');

  const color = stateHex(node.state_color);
  document.getElementById('drawer-dot').style.backgroundColor = color;
  document.getElementById('drawer-title').textContent = node.title || `Issue #${node.id}`;
  document.getElementById('drawer-state').textContent = node.state_label || '';
  document.getElementById('drawer-milestone').textContent = node.milestone || '';
  document.getElementById('drawer-excerpt').textContent = node.body_excerpt || '';

  const ghLink = document.getElementById('drawer-gh-link');
  ghLink.textContent = `#${node.id}`;
  ghLink.href = githubRepo ? `https://github.com/${githubRepo}/issues/${node.id}` : '#';

  const prBadge = document.getElementById('drawer-pr-badge');
  if (node.pr_number) {
    const prc = stateHex(node.pr_state_color);
    prBadge.classList.remove('hidden');
    prBadge.style.color = prc;
    const prUrl = node.pr_url || (githubRepo ? `https://github.com/${githubRepo}/pull/${node.pr_number}` : '#');
    prBadge.innerHTML = `<a href="${esc(prUrl)}" target="_blank" class="hover:underline">PR#${node.pr_number}</a> <span class="text-gray-500">${esc(node.pr_state_label || '')}</span>`;
  } else {
    prBadge.classList.add('hidden');
    prBadge.innerHTML = '';
  }

  // Agent/handoff/last-run status badges (priority: agent > handoff > last-run)
  let statusBadges = drawerLaneBadge(node) + drawerModeBadges(node);
  if (node.agent_running) {
    const agentLink = node.agent_run_id != null ? `<a href="${esc(pageUrl(`/work/${encodeURIComponent(node.agent_run_id)}`))}" class="hover:underline">` : '';
    const agentLinkEnd = node.agent_run_id != null ? '</a>' : '';
    statusBadges += `<span class="inline-flex items-center gap-1 text-xs px-2 py-0.5 rounded-full bg-green-900/40 text-accent-green border border-green-700/40">
      <span class="w-1.5 h-1.5 rounded-full bg-accent-green animate-pulse"></span>
      ${agentLink}Agent running (${esc(node.agent_role || 'agent')}${node.agent_elapsed_seconds != null ? ', ' + _fmtElapsed(node.agent_elapsed_seconds) : ''})${agentLinkEnd}
    </span>`;
  }
  if (node.handoff_pending && !node.agent_running) {
    statusBadges += `<span class="inline-flex items-center gap-1 text-xs px-2 py-0.5 rounded-full bg-orange-900/30 text-orange-300 border border-orange-700/30">
      Handoff: ${esc(node.handoff_action || 'pending')}
    </span>`;
  }
  if ((node.last_run_status === 'failed' || node.last_run_status === 'interrupted') && !node.agent_running && !node.handoff_pending) {
    const runLink = node.last_run_id != null ? `<a href="${esc(pageUrl(`/work/${encodeURIComponent(node.last_run_id)}`))}" class="hover:underline">` : '';
    const runLinkEnd = node.last_run_id != null ? '</a>' : '';
    statusBadges += `<span class="inline-flex items-center gap-1 text-xs px-2 py-0.5 rounded-full bg-red-900/30 text-accent-red border border-red-700/30">
      ${runLink}Last run ${esc(node.last_run_status)}${runLinkEnd}
    </span>`;
  }
  if (statusBadges) {
    document.getElementById('drawer-excerpt').insertAdjacentHTML('afterend',
      `<div class="flex items-center gap-2 flex-wrap mb-2" id="drawer-status-badges">${statusBadges}</div>`);
  }

  const specInfo = document.getElementById('drawer-spec-info');
  if (node.spec_meta) {
    specInfo.classList.remove('hidden');
    const sm = node.spec_meta;
    // The spec's status and size in the registry's labels and colours, as the Specs page shows them.
    const status = displayEntry('spec_statuses', sm.status || 'draft');
    const size = displayEntry('complexities', sm.complexity || 'unknown');
    const qBadge = sm.open_questions > 0
      ? `<span class="text-gray-600">&middot;</span><span class="text-accent-yellow">${sm.open_questions} open Q${sm.open_questions !== 1 ? 's' : ''}</span>`
      : '';
    specInfo.innerHTML =
      `<span class="text-gray-500">Spec:</span>` +
      `<span class="${tokenClasses(status.color).text}">${esc(status.label)}</span>` +
      `<span class="text-gray-600">&middot;</span>` +
      `<span class="${tokenClasses(size.color).text}">${esc(size.label)}</span>` +
      qBadge;
  } else {
    specInfo.classList.add('hidden');
    specInfo.innerHTML = '';
  }

  const actions = document.getElementById('drawer-actions');
  const actionBtns = (node.available_actions || []).map(a => {
    if (a.type === 'link') {
      return `<a href="${esc(pageUrl(a.url))}" target="_blank"
        class="sova-btn sova-btn-primary">
        ${esc(a.label)}
      </a>`;
    }
    if (a.type === 'copy') {
      return `<button data-command="${esc(a.command)}"
        class="dep-copy-btn sova-btn sova-btn-warning">
        ${esc(a.label)}
      </button>`;
    }
    if (a.type === 'api') {
      const btnCls = a.id === 'approve-spec'
        ? 'sova-btn-success'
        : 'sova-btn-warning';
      return `<button data-issue="${node.id}" data-url="${esc(a.url)}" data-label="${esc(a.label)}"
        class="dep-api-btn sova-btn ${btnCls}">
        ${esc(a.label)}
      </button>`;
    }
    return `<button data-issue="${node.id}" data-role="${esc(a.role)}"
      class="dep-action-btn sova-btn sova-btn-primary">
      ${esc(a.label)}
    </button>`;
  }).join('');

  const lifecycleLink = `<a href="${esc(pageUrl(`/lifecycle/${node.id}`))}"
    class="sova-btn sova-btn-secondary">
    View Lifecycle
  </a>`;

  const queueBtn = drawerQueueHtml(node);

  actions.innerHTML = actionBtns + queueBtn + lifecycleLink;
  drawer.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

export function hideDrawer() {
  const badges = document.getElementById('drawer-status-badges');
  if (badges) badges.remove();
  document.getElementById('action-drawer').classList.add('hidden');
}

async function spawnAgent(issue, role, overrideSuitability = false) {
  try {
    const body = { issue: String(issue), role };
    if (overrideSuitability) body.override_suitability = true;
    const r = await fetch(apiUrl(`/agents/start`), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    const data = await r.json();
    if (r.status === 409 && data.detail && data.detail.code === 'suitability_blocked') {
      const humanNote = data.detail.mode === 'human'
        ? ' The agent:human-only label is replaced once the run moves the issue on.' : '';
      const launchAnyway = await sovaConfirm(`${data.detail.message}${humanNote} Launch anyway?`, {
        title: 'Not meant for an agent', confirmText: 'Launch anyway', confirmClass: 'danger',
      });
      if (launchAnyway) await spawnAgent(issue, role, true);
      return;
    }
    if (!r.ok) throw new Error((data.detail && data.detail.message) || data.detail || 'Spawn failed');
    if (data.notice) showToast(data.notice, 'info');
    hideDrawer();
    setTimeout(loadGraph, 1500);
  } catch (e) {
    showToast(`Failed to start agent: ${e.message}`, 'error');
  }
}

// Copies a command for an interactive session; nothing is started from here.
async function copyCommand(command) {
  try {
    await navigator.clipboard.writeText(command);
    showToast(`Copied: ${command}`, 'success');
  } catch (e) {
    showToast(`Could not copy, run it yourself: ${command}`, 'error');
  }
}

async function addToQueueFromDrawer(issueNum) {
  try {
    const res = await fetch(apiUrl(`/supervisor/queue`), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ issue_number: issueNum }),
    });
    if (res.status === 409) {
      showToast(`Issue #${issueNum} is already in the queue`, 'info');
      loadGraph();
      return;
    }
    if (!res.ok) {
      const d = await res.json().catch(() => ({}));
      showToast(d.detail || `Failed to add #${issueNum} to queue`, 'error');
      return;
    }
    showToast(`Queued #${issueNum}. The Work page shows the queue.`, 'success');
    loadGraph();
  } catch (e) {
    showToast(`Failed to add to queue: ${e.message}`, 'error');
  }
}

export function init() {
  registerActions({
    'drawer-close': hideDrawer,
    'drawer-add-to-queue': (el, e, issueNum) => addToQueueFromDrawer(issueNum),
  });
  // Action button delegation (avoids inline onclick with data values in attributes)
  document.getElementById('action-drawer').addEventListener('click', e => {
    const btn = e.target.closest('.dep-action-btn');
    if (btn) { spawnAgent(btn.dataset.issue, btn.dataset.role); return; }

    const copyBtn = e.target.closest('.dep-copy-btn');
    if (copyBtn) { copyCommand(copyBtn.dataset.command); return; }

    const apiBtn = e.target.closest('.dep-api-btn');
    if (apiBtn) {
      const originalLabel = apiBtn.dataset.label || apiBtn.textContent.trim();
      apiBtn.disabled = true;
      apiBtn.textContent = '...';
      fetch(apiUrl(apiBtn.dataset.url), { method: 'POST' })
        .then(r => {
          if (!r.ok) return r.json().then(d => { throw new Error(d.detail || `HTTP ${r.status}`); });
        })
        .then(() => { hideDrawer(); setTimeout(loadGraph, 1500); })
        .catch(err => {
          showToast(`Failed: ${err.message}`, 'error');
          apiBtn.disabled = false;
          apiBtn.textContent = originalLabel;
        });
    }
  });
}
