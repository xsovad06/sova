/* Polling that pauses while the tab is hidden.

   Exports: visibilityAwarePoll */

/* Runs fn at once on start and each time the tab becomes visible again, then every intervalMs while the tab
   is visible. With options.skipImmediate the immediate runs are dropped (the first run is one interval after the
   tab is visible), for work that must not fire on page load, such as a write to an external service. */
function visibilityAwarePoll(fn, intervalMs, options) {
  var immediate = !(options && options.skipImmediate);
  var state = { id: null };
  if (!document.hidden) {
    if (immediate) fn();
    state.id = setInterval(fn, intervalMs);
  }
  document.addEventListener('visibilitychange', function() {
    clearInterval(state.id);
    if (document.hidden) {
      state.id = null;
    } else {
      if (immediate) fn();
      state.id = setInterval(fn, intervalMs);
    }
  });
  return state;
}
