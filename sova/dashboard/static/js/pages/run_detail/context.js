// The run page's server value (the run id, from the page-data block) and the pure helpers its modules share.
// A leaf: it imports nothing from its siblings.

export const _RUN_ID = readPageData().runId;

// "Live" is decided from core/status.js's _STATUS_TERMINAL (a copy of sova/core/state.py TASK_RUN_TERMINAL, which the status
// push and mark_run_failed() use, checked by tests/test_dashboard_agents_modules.py): a status outside it is live.
export function _isLive(status) {
  return !Object.prototype.hasOwnProperty.call(_STATUS_TERMINAL, status);
}

export function safeStepId(name) {
  return name.replace(/[^a-zA-Z0-9_-]/g, '_');
}
