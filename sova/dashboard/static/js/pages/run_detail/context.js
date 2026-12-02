// The run page's server value (the run id, from the page-data block) and the pure helpers its modules share.
// A leaf: it imports nothing from its siblings.

// A number, whatever type the block carries: the live updates match it with ===. null when the block is missing,
// malformed or has no integer runId: reading it must not throw here, at module evaluation, where it would abort the
// whole module graph unreported. run.js's init() throws on null instead, so initPageModules() names the failure and
// the page never sends requests for /work/NaN.
function _readRunId() {
  try {
    var id = Number(readPageData().runId);
    return Number.isInteger(id) ? id : null;
  } catch (e) {
    console.error('run page: #page-data could not be read', e);
    return null;
  }
}

export const _RUN_ID = _readRunId();

// "Live" is decided from core/status.js's _STATUS_TERMINAL (a copy of sova/core/state.py TASK_RUN_TERMINAL, which the status
// push and mark_run_failed() use, checked by tests/test_dashboard_agents_modules.py): a status outside it is live.
export function _isLive(status) {
  return !Object.prototype.hasOwnProperty.call(_STATUS_TERMINAL, status);
}

export function safeStepId(name) {
  return name.replace(/[^a-zA-Z0-9_-]/g, '_');
}
