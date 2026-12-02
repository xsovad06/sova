// The pending actions plan: the supervisor's proposed runs, each approved or skipped here, or all approved at once.

import { registerActions } from '../../components/actions.js';
import { loadDecisions } from './decisions.js';

// Pending Actions plan
export async function loadPlan() {
  try {
    const res = await fetch(apiUrl(`/supervisor/plan`));
    if (!res.ok) { _hidePlan(); return; }
    const data = await res.json();
    const items = data.pending || [];
    const panel = document.getElementById('pending-plan');
    const itemsEl = document.getElementById('pending-plan-items');
    const reasoningEl = document.getElementById('plan-reasoning');
    const deferredEl = document.getElementById('plan-deferred');
    const deferredItemsEl = document.getElementById('plan-deferred-items');
    if (!items.length && !data.reasoning) { _hidePlan(); return; }
    panel.classList.remove('hidden');

    // Render LLM reasoning if present
    if (data.reasoning) {
      reasoningEl.textContent = data.reasoning;
      reasoningEl.classList.remove('hidden');
    } else {
      reasoningEl.classList.add('hidden');
    }

    // Render pending action items
    itemsEl.innerHTML = items.map(item => `
      <div class="flex items-center justify-between gap-3 text-xs py-1.5 px-2 rounded bg-surface/60 border border-gray-700/40 max-md:flex-wrap max-md:gap-2 max-md:text-sm">
        <div class="flex items-center gap-2 min-w-0 max-md:flex-wrap max-md:gap-x-2 max-md:gap-y-1">
          <span class="font-mono text-accent shrink-0">#${esc(String(item.issue_number))}</span>
          <span class="text-gray-400 capitalize shrink-0">${esc((item.action || '').replace(/_/g, ' '))}</span>
          ${item.role ? `<span class="text-gray-600 shrink-0">(${esc(item.role)})</span>` : ''}
          <span class="text-gray-600 truncate max-md:basis-full max-md:whitespace-normal">${esc(item.reason || '')}</span>
        </div>
        <div class="flex items-center gap-1.5 shrink-0 max-md:ml-auto">
          <button type="button" data-approve-issue="${esc(String(item.issue_number))}"
                  class="plan-approve-btn sova-btn sova-btn-success sova-btn-xs">Run</button>
          <button type="button" data-skip-issue="${esc(String(item.issue_number))}"
                  data-tooltip="Removes this item until the next supervisor poll cycle. To defer permanently, change the issue state or adjust supervisor gates."
                  data-tooltip-wide data-tooltip-pos="left"
                  class="plan-skip-btn sova-btn sova-btn-secondary sova-btn-xs">Skip</button>
        </div>
      </div>
    `).join('');

    // Render deferred items if present
    const deferredItems = data.deferred || [];
    if (deferredItems.length) {
      deferredEl.classList.remove('hidden');
      deferredItemsEl.innerHTML = deferredItems.map(item => `
        <div class="flex items-center gap-2 text-xs py-1 px-2 text-gray-500">
          <span class="font-mono shrink-0">#${esc(String(item.issue))}</span>
          <span class="capitalize shrink-0">${esc((item.action || '').replace(/_/g, ' '))}</span>
          <span class="truncate">${esc(item.reason || '')}</span>
        </div>
      `).join('');
    } else {
      deferredEl.classList.add('hidden');
    }
  } catch (e) {
    console.error('loadPlan failed:', e);
  }
}

function _hidePlan() {
  document.getElementById('pending-plan').classList.add('hidden');
}

/* A failed approval. A 502 whose detail carries `results` is a partial failure: the plan is already consumed, so the
   message says how many decisions ran and which failed. Any other error shows its own detail. */
async function _approvalFailure(res) {
  const body = await res.clone().json().catch(() => ({}));
  const results = body.detail && Array.isArray(body.detail.results) ? body.detail.results : null;
  if (!results) return { partial: false, message: await getErrorDetail(res, 'Approval failed') };
  const failed = results.filter(r => r.ok === false);
  const list = failed.map(e => `#${e.issue_number}: ${e.error}`).join(', ');
  return { partial: true, message: `${results.length - failed.length} started, ${failed.length} failed: ${list}` };
}

async function approvePlan() {
  const btn = document.getElementById('approve-all-btn');
  if (btn) { btn.disabled = true; btn.textContent = 'Approving...'; }
  try {
    const res = await fetch(apiUrl(`/supervisor/plan/approve`), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({}),
    });
    if (!res.ok) {
      const failure = await _approvalFailure(res);
      console.error('approvePlan failed:', failure.message);
      showToast(failure.partial ? `Partial failure: ${failure.message}` : `Approval failed: ${failure.message}`, 'error');
      if (!failure.partial) {
        if (btn) { btn.disabled = false; btn.textContent = 'Approve All'; }
        return;
      }
    }
  } catch (e) {
    console.error('approvePlan failed:', e);
    showToast(`Approval failed: ${e.message}`, 'error');
    if (btn) { btn.disabled = false; btn.textContent = 'Approve All'; }
    return;
  }
  await Promise.all([loadPlan(), loadDecisions()]);
  if (btn) { btn.disabled = false; btn.textContent = 'Approve All'; }
}

export function init() {
  registerActions({ 'plan-approve-all': approvePlan });
  document.getElementById('pending-plan').addEventListener('click', async e => {
    const approveBtn = e.target.closest('.plan-approve-btn');
    if (approveBtn) {
      const issue = parseInt(approveBtn.dataset.approveIssue, 10);
      approveBtn.disabled = true;
      approveBtn.textContent = '...';
      try {
        const res = await fetch(apiUrl(`/supervisor/plan/approve`), {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ issue_numbers: [issue] }),
        });
        if (!res.ok) {
          const failure = await _approvalFailure(res);
          console.error('approveItem failed:', failure.message);
          showToast(failure.partial ? `Partial failure: ${failure.message}` : `Approval failed: ${failure.message}`, 'error');
        }
      } catch (e) {
        console.error('approveItem failed:', e);
        showToast(`Approval failed: ${e.message}`, 'error');
      }
      // The plan item is consumed whatever the outcome, so the plan and decisions are reloaded either way.
      await Promise.all([loadPlan(), loadDecisions()]);
      return;
    }
    const skipBtn = e.target.closest('.plan-skip-btn');
    if (skipBtn) {
      const issue = parseInt(skipBtn.dataset.skipIssue, 10);
      skipBtn.disabled = true;
      try {
        const res = await fetch(apiUrl(`/supervisor/plan/skip/${issue}`), { method: 'POST' });
        if (!res.ok) {
          const detail = await res.text().catch(() => res.statusText);
          console.error('skipItem failed:', detail);
          showToast(`Skip failed: ${detail}`, 'error');
        }
      } catch (e) {
        console.error('skipItem failed:', e);
        showToast(`Skip failed: ${e.message}`, 'error');
      }
      await loadPlan();
    }
  });
}
