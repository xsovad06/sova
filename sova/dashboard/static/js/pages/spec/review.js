// The spec page's review: loads the spec, and the Approve (with the answers to its open questions), Revise, Skip and
// Reject actions.

import { registerActions } from '../../components/actions.js';
import { getSpecData, renderSpec } from './render.js';

// The issue number or Jira key from the page-data block, as a string, read once by init(). null until then, and when
// the block is missing, malformed or has no issueNumber: init() throws on that, so initPageModules() names the failure
// and the page never requests /spec/undefined.
var _issueNumber = null;

function _readIssueNumber() {
  try {
    var value = readPageData().issueNumber;
    return value === undefined || value === null || String(value) === '' ? null : String(value);
  } catch (e) {
    console.error('spec page: #page-data could not be read', e);
    return null;
  }
}

function specUrl(suffix) {
  return apiUrl('/spec/' + encodeURIComponent(_issueNumber) + (suffix || ''));
}

function collectAnswers() {
  var answers = {};
  var specData = getSpecData();
  if (specData && specData.open_questions) {
    for (var i = 0; i < specData.open_questions.length; i++) {
      var q = specData.open_questions[i];
      var el = document.getElementById('answer-' + q.id);
      // A blank answer is sent too: it clears an answer the spec already holds. Only leading blank lines and
      // trailing whitespace go: the server keeps the first line's indentation and normalizes the rest.
      if (el) {
        answers[String(q.id)] = el.value.replace(/^\s*\n/, '').replace(/\s+$/, '');
      }
    }
  }
  return answers;
}

async function approveSpec() {
  var ok = await sovaConfirm('Approve this spec and start development?', { confirmText: 'Approve' });
  if (!ok) return;
  try {
    var answers = collectAnswers();
    var resp = await fetch(specUrl('/approve'), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ answers: answers, question_count: (getSpecData() && getSpecData().open_questions || []).length })
    });
    if (!resp.ok) {
      showToast(await getErrorDetail(resp, 'Failed to approve spec'), 'error');
      return;
    }
    showToast('Spec approved: developer agent starting', 'success');
    loadSpec();
  } catch (e) {
    showToast('Failed to approve spec: ' + e.message, 'error');
  }
}

async function reviseSpec() {
  var ok = await sovaConfirm('Re-run spec generation for this issue?', { confirmText: 'Revise' });
  if (!ok) return;
  try {
    var resp = await fetch(specUrl('/revise'), { method: 'POST' });
    if (!resp.ok) {
      showToast(await getErrorDetail(resp, 'Failed to revise spec'), 'error');
      return;
    }
    showToast('Spec revision started', 'info');
  } catch (e) {
    showToast('Failed to revise spec: ' + e.message, 'error');
  }
}

async function skipSpec() {
  var ok = await sovaConfirm('Skip spec review and proceed directly to development?', { confirmText: 'Skip' });
  if (!ok) return;
  try {
    var resp = await fetch(specUrl('/skip'), { method: 'POST' });
    if (!resp.ok) {
      showToast(await getErrorDetail(resp, 'Failed to skip spec'), 'error');
      return;
    }
    showToast('Spec skipped: developer agent starting', 'info');
    setTimeout(function() { window.location.href = (window.SOVA_PROJECT_SLUG ? '/p/' + window.SOVA_PROJECT_SLUG : '') + '/work'; }, 1500);
  } catch (e) {
    showToast('Failed to skip spec: ' + e.message, 'error');
  }
}

async function rejectSpec() {
  var ok = await sovaConfirm('Reject this spec? The issue will be marked as needs_spec.', { confirmText: 'Reject', confirmClass: 'danger' });
  if (!ok) return;
  try {
    var resp = await fetch(specUrl('/reject'), { method: 'POST' });
    if (!resp.ok) {
      showToast(await getErrorDetail(resp, 'Failed to reject spec'), 'error');
      return;
    }
    showToast('Spec rejected', 'warning');
    loadSpec();
  } catch (e) {
    showToast('Failed to reject spec: ' + e.message, 'error');
  }
}

async function loadSpec() {
  try {
    var data = await fetchAPI(specUrl());
    // A missing spec is a 404, so its {detail} never gets here: fetchAPI() throws on any non-2xx answer.
    if (data.error) {
      document.getElementById('spec-content').innerHTML = '<p class="text-gray-500">' + escapeHtml(data.error) + '</p>';
      return;
    }
    var el = document.getElementById('spec-issue-link');
    if (el) el.innerHTML = issueLink(_issueNumber);
    renderSpec(data);
  } catch (e) {
    document.getElementById('spec-content').innerHTML = '<p class="text-accent-red text-sm">Failed to load spec: ' + escapeHtml(e.message) + '</p>';
  }
}

export function init() {
  _issueNumber = _readIssueNumber();
  if (_issueNumber === null) throw new Error('#page-data has no issueNumber');
  registerActions({
    'spec-approve': () => approveSpec(),
    'spec-revise': () => reviseSpec(),
    'spec-skip': () => skipSpec(),
    'spec-reject': () => rejectSpec(),
  });
  loadSpec();
}
