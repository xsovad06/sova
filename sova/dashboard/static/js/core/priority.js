/* Priority icons and names, from window.SOVA_PRIORITIES.

   Exports: priorityIconUrl, priorityDisplayName
   Read by other code: _priorityRankMap (pages/supervisor/graph.js) */

// Sourced from window.SOVA_PRIORITIES (rendered server-side from the single
// Priority registry in sova/adapters/priority.py), not a hand-kept copy.
// Built once: the callers are sort comparators, so rebuilding per comparison
// would walk the registry O(n log n) times per render. Only a non-empty
// result is cached: home.html/setup.html load this script without
// base.html's SOVA_PRIORITIES bootstrap, so an early call there must not
// permanently pin an empty map for the rest of the page's lifetime.
var _priorityRanks = null;
var _priorityNames = null;
var _priorityIcons = null;

function _priorityRankMap() {
  if (_priorityRanks) return _priorityRanks;
  var m = {};
  (window.SOVA_PRIORITIES || []).forEach(function(entry) { m[entry.value] = entry.rank; });
  if (Object.keys(m).length) _priorityRanks = m;
  return m;
}

function _priorityDisplayNameMap() {
  if (_priorityNames) return _priorityNames;
  var m = {};
  (window.SOVA_PRIORITIES || []).forEach(function(entry) { m[entry.value] = entry.display_name; });
  if (Object.keys(m).length) _priorityNames = m;
  return m;
}

function _priorityIconMap() {
  if (_priorityIcons) return _priorityIcons;
  var m = {};
  (window.SOVA_PRIORITIES || []).forEach(function(entry) { m[entry.value] = entry.icon; });
  if (Object.keys(m).length) _priorityIcons = m;
  return m;
}

function priorityIconUrl(priority) {
  var p = (priority || '').toString().toLowerCase().trim();
  var icons = _priorityIconMap();
  var stem = Object.prototype.hasOwnProperty.call(icons, p) ? icons[p] : 'undefined';
  return '/static/priority/' + stem + '.svg';
}

function priorityDisplayName(priority) {
  var p = (priority || '').toString().toLowerCase().trim();
  var names = _priorityDisplayNameMap();
  return Object.prototype.hasOwnProperty.call(names, p) ? names[p] : 'Undefined';
}
