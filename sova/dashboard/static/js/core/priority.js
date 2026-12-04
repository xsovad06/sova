/* Priority icons and names, from the display registry (window.SOVA_DISPLAY.priorities).

   Exports: priorityIconUrl, priorityDisplayName, priorityColorToken
   Read by other code: _priorityRankMap (pages/supervisor/graph.js) */

// Sourced from window.SOVA_DISPLAY.priorities ({value: {label, color, rank, icon}}, rendered server-side from the
// Priority registry in sova/adapters/priority.py), not a hand-kept copy. A level's name and colour are read through
// displayRow() like every other value; only the rank map is cached.
// Built once: the callers are sort comparators, so rebuilding per comparison
// would walk the registry O(n log n) times per render. Only a non-empty
// result is cached: home.html/setup.html load this script without
// base.html's SOVA_DISPLAY bootstrap, so an early call there must not
// permanently pin an empty map for the rest of the page's lifetime.
var _priorityRanks = null;

function _priorityRankMap() {
  if (_priorityRanks) return _priorityRanks;
  var tables = window.SOVA_DISPLAY;
  var rows = (tables && tables.priorities) || {};
  var m = {};
  Object.keys(rows).forEach(function(value) { m[value] = rows[value].rank; });
  if (Object.keys(m).length) _priorityRanks = m;
  return m;
}

function _priorityKey(priority) {
  return (priority || '').toString().toLowerCase().trim();
}

function priorityIconUrl(priority) {
  var row = displayRow('priorities', _priorityKey(priority));
  return '/static/priority/' + (row ? row.icon : 'undefined') + '.svg';
}

function priorityDisplayName(priority) {
  var row = displayRow('priorities', _priorityKey(priority));
  return row ? row.label : 'Undefined';
}

// A priority level's colour token (the supervisor graph's stripe), or null for a value that is no registered level
// (or a page without the registry), which draws no stripe. No priority at all (a missing field, null or '') reads as
// the tracker's own 'undefined' level. The registry entry is the only source: there is no second fallback colour.
function priorityColorToken(priority) {
  var row = displayRow('priorities', _priorityKey(priority) || 'undefined');
  return row ? row.color : null;
}
