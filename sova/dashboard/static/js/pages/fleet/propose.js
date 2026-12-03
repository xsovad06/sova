// Fleet Insights' Propose issue modal: drafts an issue for a failing step, then creates it on the tracker.

import { registerActions } from '../../components/actions.js';

export async function openProposeDraft(stepName) {
  const modal = document.getElementById('propose-modal');
  const form = document.getElementById('propose-form');
  const success = document.getElementById('propose-success');
  const errorEl = document.getElementById('propose-error');
  const submitBtn = document.getElementById('propose-submit-btn');

  form.classList.remove('hidden');
  success.classList.add('hidden');
  errorEl.classList.add('hidden');
  submitBtn.hidden = false;
  document.getElementById('propose-title').value = '';
  document.getElementById('propose-body').value = '';
  document.getElementById('propose-labels').innerHTML = '';
  document.getElementById('propose-dropped-labels').classList.add('hidden');
  sovaModalOpen(modal, { initialFocus: '#propose-title', onClose: resetProposalSubmit });

  try {
    const res = await fetch(apiUrl(`/fleet-insights/issue-draft?step_name=${encodeURIComponent(stepName)}`));
    if (!res.ok) {
      const detail = await res.json().catch(() => ({}));
      throw new Error(detail.detail || `HTTP ${res.status}`);
    }
    const draft = await res.json();
    document.getElementById('propose-title').value = draft.title;
    document.getElementById('propose-body').value = draft.body;

    const labelsEl = document.getElementById('propose-labels');
    labelsEl.innerHTML = draft.labels.map(l => badgeHtml(l, {color: 'blue'})).join('');
  } catch (err) {
    errorEl.textContent = 'Failed to load draft: ' + err.message;
    errorEl.classList.remove('hidden');
  }
}

async function submitProposal() {
  const errorEl = document.getElementById('propose-error');
  const submitBtn = document.getElementById('propose-submit-btn');
  errorEl.classList.add('hidden');
  submitBtn.disabled = true;
  submitBtn.textContent = 'Creating...';

  const title = document.getElementById('propose-title').value.trim();
  const body = document.getElementById('propose-body').value.trim();
  const labelEls = document.querySelectorAll('#propose-labels span');
  const labels = Array.from(labelEls).map(el => el.textContent);

  if (!title) {
    errorEl.textContent = 'Title is required';
    errorEl.classList.remove('hidden');
    submitBtn.disabled = false;
    submitBtn.textContent = 'Create Issue';
    return;
  }

  try {
    const res = await fetch(apiUrl('/fleet-insights/propose-issue'), {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({title, body, labels}),
    });
    if (!res.ok) {
      errorEl.textContent = await getErrorDetail(res, 'Failed to create the issue');
      errorEl.classList.remove('hidden');
      submitBtn.disabled = false;
      submitBtn.textContent = 'Create Issue';
      return;
    }
    const result = await res.json();

    document.getElementById('propose-form').classList.add('hidden');
    const successEl = document.getElementById('propose-success');
    const link = document.getElementById('propose-issue-link');
    link.href = result.issue_url;
    link.textContent = result.issue_url;
    successEl.classList.remove('hidden');
    submitBtn.hidden = true;

    const droppedEl = document.getElementById('propose-dropped-labels');
    if (result.dropped_labels && result.dropped_labels.length) {
      droppedEl.textContent = 'Label(s) not applied: ' + result.dropped_labels.join(', ');
      droppedEl.classList.remove('hidden');
    }
  } catch (err) {
    errorEl.textContent = 'Request failed: ' + err.message;
    errorEl.classList.remove('hidden');
    submitBtn.disabled = false;
    submitBtn.textContent = 'Create Issue';
  }
}

// The shared modal (core/modal.js) owns Escape, the backdrop, the Tab trap and focus return; every close resets the
// submit button.
function closeProposalModal() {
  sovaModalClose(document.getElementById('propose-modal'), 'cancel');
}

function resetProposalSubmit() {
  const submitBtn = document.getElementById('propose-submit-btn');
  submitBtn.disabled = false;
  submitBtn.textContent = 'Create Issue';
}

export function init() {
  registerActions({
    'fleet-propose-close': () => closeProposalModal(),
    'fleet-propose-submit': () => submitProposal(),
  });
}
