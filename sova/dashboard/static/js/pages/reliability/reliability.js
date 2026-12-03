// The Reliability page's time window: loads every section for the selected window, and again when the window or the
// step usage role filter changes.

import { loadFailureTaxonomy, loadSpendByOutcome, loadSuccessByRole } from './outcomes.js';
import { loadUsageByRole, loadUsageByStep } from './usage.js';

function getSelectedDays() {
  return parseInt(document.getElementById('days-select').value, 10) || 30;
}

export async function loadReliability() {
  var days = getSelectedDays();
  document.getElementById('reliability-subtitle').textContent =
    'Trailing ' + days + ' days, terminal runs only';
  await Promise.all([
    loadSuccessByRole(days),
    loadSpendByOutcome(days),
    loadFailureTaxonomy(days),
    loadUsageByRole(),
    loadUsageByStep(days),
  ]);
}

export function init() {
  document.getElementById('days-select').addEventListener('change', loadReliability);
  document.getElementById('step-role-select').addEventListener('change', function() {
    loadUsageByStep(getSelectedDays());
  });
}
