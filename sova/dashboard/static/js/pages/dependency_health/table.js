// The Dependency Health page's package table: the packages of the last scan, sorted by the column whose header was
// last clicked (urgency, highest first, until then).

import { actionAttrs, registerActions } from '../../components/actions.js';

var _packages = [];
var _sortColumn = 'urgency';
var _sortDesc = true;

export function setPackages(packages) {
  _packages = packages;
}

function urgencyClass(urgency) {
  if (urgency >= 60) return 'bg-accent-red/20 text-accent-red';
  if (urgency >= 25) return 'bg-accent-yellow/20 text-accent-yellow';
  return 'bg-accent-green/20 text-accent-green';
}

function lagLabel(pkg) {
  if (pkg.lag_category === 'unknown') return 'unknown';
  if (pkg.lag_category === 'up_to_date') return 'current';
  return pkg.lag_category + ' behind';
}

function fmtDate(iso) {
  if (!iso) return '--';
  var d = new Date(iso);
  return isNaN(d.getTime()) ? '--' : d.toLocaleDateString();
}

function sortPackages() {
  var col = _sortColumn;
  var desc = _sortDesc;
  _packages.sort(function(a, b) {
    var av = a[col];
    var bv = b[col];
    if (av === null || av === undefined) av = '';
    if (bv === null || bv === undefined) bv = '';
    if (av < bv) return desc ? 1 : -1;
    if (av > bv) return desc ? -1 : 1;
    return 0;
  });
}

function setSortColumn(col) {
  if (_sortColumn === col) {
    _sortDesc = !_sortDesc;
  } else {
    _sortColumn = col;
    _sortDesc = true;
  }
  renderPackageTable();
}

export function renderPackageTable() {
  var container = document.getElementById('package-table');
  if (_packages.length === 0) {
    container.innerHTML = emptyStateHtml('No dependencies declared');
    return;
  }
  sortPackages();

  var columns = [
    ['name', 'Name'], ['current_version', 'Current'], ['latest_version', 'Latest'],
    ['lag_category', 'Lag'], ['urgency', 'Urgency'], ['license', 'License'],
    ['last_published', 'Last Published'], ['ecosystem', 'Ecosystem'],
  ];
  var headHtml = columns.map(function(c) {
    var arrow = _sortColumn === c[0] ? (_sortDesc ? ' ↓' : ' ↑') : '';
    return '<th class="text-left pb-2 cursor-pointer select-none hover:text-gray-300"' + actionAttrs('dependency-health-sort', [c[0]]) + '>' + c[1] + arrow + '</th>';
  }).join('');

  var rowsHtml = _packages.map(function(p) {
    var flags = [];
    if (p.deprecated) flags.push('<span class="text-accent-red text-xs">deprecated</span>');
    if (p.vulnerable) flags.push('<span class="text-accent-red text-xs">vulnerable</span>');
    return '<tr class="border-t border-gray-700/30">' +
      '<td class="py-1.5 text-gray-200">' + escapeHtml(p.name) + (flags.length ? ' <span class="ml-1">' + flags.join(' ') + '</span>' : '') + '</td>' +
      '<td class="py-1.5 text-gray-400">' + escapeHtml(p.current_version || '--') + '</td>' +
      '<td class="py-1.5 text-gray-400">' + escapeHtml(p.latest_version || '--') + '</td>' +
      '<td class="py-1.5 text-gray-400">' + escapeHtml(lagLabel(p)) + '</td>' +
      '<td class="py-1.5"><span class="px-2 py-0.5 rounded text-xs font-medium ' + urgencyClass(p.urgency) + '">' + escapeHtml(p.urgency) + '</span></td>' +
      '<td class="py-1.5 text-gray-400">' + escapeHtml(p.license || '--') + '</td>' +
      '<td class="py-1.5 text-gray-400">' + fmtDate(p.last_published) + '</td>' +
      '<td class="py-1.5 text-gray-500 text-xs">' + escapeHtml(p.ecosystem) + '</td>' +
    '</tr>';
  }).join('');

  container.innerHTML = '<table class="w-full text-sm">' +
    '<thead><tr class="text-gray-500 text-xs uppercase">' + headHtml + '</tr></thead>' +
    '<tbody>' + rowsHtml + '</tbody></table>';
}

export function init() {
  registerActions({
    'dependency-health-sort': function(el, event, col) { setSortColumn(col); },
  });
}
