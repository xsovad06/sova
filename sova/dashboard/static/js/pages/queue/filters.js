// The filter bar: the search box (kept in the URL as ?q=) and the state, milestone and label dropdowns.
// The active filters are private here; changing one clears the selection and redraws the list.

import { registerActions } from '../../components/actions.js';
import { clearSelection, getQueueData, renderFilteredQueue, stateGroupOrder, updateSelectionUI } from './queue.js';

var activeFilters = { search: '', states: [], milestones: [], labels: [] };

function initFiltersFromUrl() {
  var params = new URLSearchParams(window.location.search);
  var q = params.get('q');
  if (q) {
    // The same normalization applyFilters() gives typed text, so ?q=Fix matches what typing Fix matches.
    activeFilters.search = q.trim().toLowerCase();
    var input = document.getElementById('filter-search');
    if (input) input.value = q;
  }
}

function persistSearchToUrl() {
  var url = new URL(window.location);
  if (activeFilters.search) {
    url.searchParams.set('q', activeFilters.search);
  } else {
    url.searchParams.delete('q');
  }
  history.replaceState(null, '', url);
}

export function hasActiveFilters() {
  return activeFilters.search ||
    activeFilters.states.length > 0 ||
    activeFilters.milestones.length > 0 ||
    activeFilters.labels.length > 0;
}

function applyFilters() {
  var input = document.getElementById('filter-search');
  activeFilters.search = (input ? input.value : '').trim().toLowerCase();
  persistSearchToUrl();
  clearSelection();
  updateSelectionUI();
  renderFilteredQueue();
  updateFilterCounts();
}

export function getFilteredItems() {
  if (!hasActiveFilters()) return getQueueData();

  var search = activeFilters.search.toLowerCase();
  return getQueueData().filter(function(item) {
    if (search) {
      var haystack = (item.title + ' ' + item.issue + ' ' + (item.jira_key || '')).toLowerCase();
      if (haystack.indexOf(search) === -1) return false;
    }
    if (activeFilters.states.length > 0) {
      if (activeFilters.states.indexOf(item.state) === -1) return false;
    }
    if (activeFilters.milestones.length > 0) {
      if (activeFilters.milestones.indexOf(item.priority_label) === -1) return false;
    }
    if (activeFilters.labels.length > 0) {
      var itemLabels = item.labels || [];
      var hasMatchingLabel = activeFilters.labels.some(function(fl) {
        return itemLabels.indexOf(fl) !== -1;
      });
      if (!hasMatchingLabel) return false;
    }
    return true;
  });
}

export function populateFilterDropdowns() {
  var statesInData = {};
  var milestonesInData = {};
  var labelsInData = {};

  getQueueData().forEach(function(item) {
    statesInData[item.state] = item.state_label;
    if (item.priority_label && item.priority_label !== '--') {
      milestonesInData[item.priority_label] = true;
    }
    (item.labels || []).forEach(function(l) {
      if (l.indexOf('agent:') !== 0 && l.indexOf('priority:') !== 0 && l.indexOf('role:') !== 0) {
        labelsInData[l] = true;
      }
    });
  });

  var stateDropdown = document.getElementById('filter-state-dropdown');
  stateDropdown.innerHTML = stateGroupOrder
    .filter(function(s) { return statesInData[s]; })
    .map(function(s) {
      var checked = activeFilters.states.indexOf(s) !== -1 ? ' checked' : '';
      return '<label class="flex items-center gap-2 px-3 py-1.5 hover:bg-gray-700/30 cursor-pointer text-sm text-gray-300">' +
        '<input type="checkbox" value="' + s + '" data-filter-key="states"' + checked +
        ' class="rounded border-gray-600 bg-surface text-accent focus:ring-accent/50">' +
        escapeHtml(statesInData[s]) + '</label>';
    }).join('');

  var milestoneDropdown = document.getElementById('filter-milestone-dropdown');
  var milestoneKeys = Object.keys(milestonesInData).sort();
  milestoneDropdown.innerHTML = milestoneKeys.map(function(m) {
    var checked = activeFilters.milestones.indexOf(m) !== -1 ? ' checked' : '';
    return '<label class="flex items-center gap-2 px-3 py-1.5 hover:bg-gray-700/30 cursor-pointer text-sm text-gray-300">' +
      '<input type="checkbox" value="' + escapeHtml(m) + '" data-filter-key="milestones"' + checked +
      ' class="rounded border-gray-600 bg-surface text-accent focus:ring-accent/50">' +
      escapeHtml(m) + '</label>';
  }).join('');

  var labelKeys = Object.keys(labelsInData).sort();
  var labelItemsContainer = document.getElementById('label-dropdown-items');
  var labelHtml = labelKeys.map(function(l) {
    var checked = activeFilters.labels.indexOf(l) !== -1 ? ' checked' : '';
    return '<label class="filter-label-option flex items-center gap-2 px-3 py-1.5 hover:bg-gray-700/30 cursor-pointer text-sm text-gray-300" data-label="' + escapeHtml(l.toLowerCase()) + '">' +
      '<input type="checkbox" value="' + escapeHtml(l) + '" data-filter-key="labels"' + checked +
      ' class="rounded border-gray-600 bg-surface text-accent focus:ring-accent/50">' +
      escapeHtml(l) + '</label>';
  }).join('');
  // The 15s poll lands here with the same labels almost every time: leave the DOM alone then, so a user typing
  // in the label search keeps focus and caret. A rebuild re-applies the search text to the new options.
  renderIfChanged(labelItemsContainer, labelHtml, JSON.stringify([labelKeys, activeFilters.labels]),
    function() { filterLabelDropdown(); });
}

function onFilterCheckbox(filterKey, checkbox) {
  var val = checkbox.value;
  var arr = activeFilters[filterKey];
  if (checkbox.checked) {
    if (arr.indexOf(val) === -1) arr.push(val);
  } else {
    var idx = arr.indexOf(val);
    if (idx !== -1) arr.splice(idx, 1);
  }
  clearSelection();
  updateSelectionUI();
  renderFilteredQueue();
  updateFilterCounts();
}

function updateFilterCounts() {
  var stateCount = document.getElementById('filter-state-count');
  var milestoneCount = document.getElementById('filter-milestone-count');
  var labelCount = document.getElementById('filter-label-count');
  stateCount.textContent = activeFilters.states.length > 0 ? '(' + activeFilters.states.length + ')' : '';
  milestoneCount.textContent = activeFilters.milestones.length > 0 ? '(' + activeFilters.milestones.length + ')' : '';
  labelCount.textContent = activeFilters.labels.length > 0 ? '(' + activeFilters.labels.length + ')' : '';
}

function toggleDropdown(id) {
  var dropdown = document.getElementById(id);
  var wasHidden = dropdown.classList.contains('hidden');
  closeAllDropdowns();
  if (wasHidden) dropdown.classList.remove('hidden');
}

function closeAllDropdowns() {
  ['filter-state-dropdown', 'filter-milestone-dropdown', 'filter-label-dropdown'].forEach(function(id) {
    var el = document.getElementById(id);
    if (el) el.classList.add('hidden');
  });
}

function filterLabelDropdown() {
  var search = (document.getElementById('label-dropdown-search').value || '').toLowerCase();
  var items = document.querySelectorAll('.filter-label-option');
  items.forEach(function(el) {
    el.style.display = el.getAttribute('data-label').indexOf(search) !== -1 ? '' : 'none';
  });
}

function clearAllFilters() {
  activeFilters = { search: '', states: [], milestones: [], labels: [] };
  var input = document.getElementById('filter-search');
  if (input) input.value = '';
  var labelSearch = document.getElementById('label-dropdown-search');
  if (labelSearch) labelSearch.value = '';
  persistSearchToUrl();
  clearSelection();
  populateFilterDropdowns();
  // The label options are rebuilt only when their markup changed, so show every one again for the cleared search.
  filterLabelDropdown();
  updateFilterCounts();
  updateSelectionUI();
  renderFilteredQueue();
}

export function init() {
  initFiltersFromUrl();
  document.getElementById('filter-search').addEventListener('input', function() { applyFilters(); });
  document.getElementById('label-dropdown-search').addEventListener('input', function() { filterLabelDropdown(); });
  // The dropdown options are rebuilt on every load, so their checkboxes are handled where they live.
  document.getElementById('filter-bar').addEventListener('change', function(e) {
    var cb = e.target.closest('input[data-filter-key]');
    if (cb) onFilterCheckbox(cb.dataset.filterKey, cb);
  });
  registerActions({
    'queue-toggle-dropdown': function(el, e, id) { toggleDropdown(id); },
    'queue-clear-filters': function() { clearAllFilters(); },
  });

  document.addEventListener('click', function(e) {
    var wrappers = ['filter-state-wrapper', 'filter-milestone-wrapper', 'filter-label-wrapper'];
    var insideDropdown = wrappers.some(function(id) {
      var el = document.getElementById(id);
      return el && el.contains(e.target);
    });
    if (!insideDropdown) closeAllDropdowns();
  });
}
