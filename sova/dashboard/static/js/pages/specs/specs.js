// The Specs page: every issue's spec as a card, grouped by status (Draft open, Approved and Rejected collapsed), and
// filtered by the search box and the status select.

import { actionAttrs, registerActions } from '../../components/actions.js';

var specsData = [];

var statusGroupOrder = ['draft', 'approved', 'rejected'];

function renderSpecCard(spec) {
  var shown = displayEntry('spec_statuses', spec.status);
  var colors = tokenClasses(shown.color);
  var cplx = displayEntry('complexities', spec.complexity || 'unknown');

  var questionsHtml = '';
  if (spec.has_open_questions && spec.open_questions && spec.open_questions.length > 0) {
    questionsHtml = '<span class="px-1.5 py-0.5 rounded text-xs bg-accent-yellow/15 text-accent-yellow">' +
      spec.open_questions.length + ' question' + (spec.open_questions.length > 1 ? 's' : '') + '</span>';
  }

  return '<a href="' + escapeHtml(pageUrl('/spec/' + encodeURIComponent(spec.issue_number))) + '" ' +
    'class="block bg-surface-card rounded-lg border ' + colors.border + ' p-4 hover:bg-surface-card/80 transition-colors cursor-pointer">' +
    '<div class="flex items-center gap-3">' +
      '<span class="text-sm font-medium text-accent whitespace-nowrap">#' + escapeHtml(spec.issue_number) + '</span>' +
      '<span class="text-sm text-gray-300 truncate flex-1">' + escapeHtml(spec.title) + '</span>' +
      '<div class="flex items-center gap-2 shrink-0">' +
        questionsHtml +
        '<span class="px-1.5 py-0.5 rounded text-xs font-medium ' + tokenClasses(cplx.color).badge + '">' +
          escapeHtml(cplx.label) + '</span>' +
        '<span class="px-1.5 py-0.5 rounded text-xs ' + colors.badge + '">' + escapeHtml(shown.label) + '</span>' +
      '</div>' +
    '</div>' +
    (spec.created ? '<div class="mt-1.5 text-xs text-gray-600">Created ' + escapeHtml(spec.created) + '</div>' : '') +
  '</a>';
}

function renderSpecs(specs) {
  var container = document.getElementById('specs-content');

  if (specs.length === 0) {
    container.innerHTML = '<div class="bg-surface-card rounded-lg border border-gray-700/50">' +
      emptyStateHtml('No specs found', 'Specs are created when the researcher agent runs on issues') + '</div>';
    return;
  }

  var groups = {};
  specs.forEach(function(spec) {
    if (!groups[spec.status]) groups[spec.status] = [];
    groups[spec.status].push(spec);
  });

  var html = '';
  statusGroupOrder.forEach(function(status) {
    var items = groups[status];
    if (!items || items.length === 0) return;

    var groupLabel = displayEntry('spec_statuses', status).label;
    var isCollapsed = status !== 'draft';
    var collapseId = 'group-' + status;

    html += '<div class="mt-6 first:mt-0">' +
      '<button type="button"' + actionAttrs('specs-toggle-group', [collapseId]) + ' class="flex items-center gap-3 mb-3 w-full text-left group">' +
        '<span id="' + collapseId + '-arrow" class="text-xs text-gray-600 transition-transform' + (isCollapsed ? '' : ' rotate-90') + '">&#9654;</span>' +
        '<h3 class="text-sm font-medium text-gray-400 whitespace-nowrap">' + escapeHtml(groupLabel) + '</h3>' +
        '<span class="text-xs text-gray-600">(' + items.length + ')</span>' +
        '<div class="flex-1 border-t border-gray-700/30"></div>' +
      '</button>' +
      '<div id="' + collapseId + '" class="space-y-2' + (isCollapsed ? ' hidden' : '') + '">';

    items.forEach(function(spec) {
      html += renderSpecCard(spec);
    });

    html += '</div></div>';
  });

  container.innerHTML = html;
}

function toggleSpecGroup(id) {
  var el = document.getElementById(id);
  var arrow = document.getElementById(id + '-arrow');
  if (el.classList.contains('hidden')) {
    el.classList.remove('hidden');
    arrow.classList.add('rotate-90');
  } else {
    el.classList.add('hidden');
    arrow.classList.remove('rotate-90');
  }
}

function filterSpecs() {
  var query = (document.getElementById('spec-search').value || '').toLowerCase();
  var statusFilter = document.getElementById('spec-status-filter').value;

  var filtered = specsData.filter(function(spec) {
    if (statusFilter && spec.status !== statusFilter) return false;
    if (query) {
      var haystack = ('#' + spec.issue_number + ' ' + spec.title).toLowerCase();
      if (haystack.indexOf(query) === -1) return false;
    }
    return true;
  });

  renderSpecs(filtered);
}

async function loadSpecs() {
  try {
    var data = await fetchAPI(apiUrl('/spec/all'));
    if (!data || !Array.isArray(data.specs)) {
      throw new Error('Invalid API response: expected {specs: array}');
    }
    specsData = data.specs;
    filterSpecs();
  } catch (e) {
    console.error('Failed to load specs:', e);
    document.getElementById('specs-content').innerHTML =
      '<p class="text-accent-red text-sm">Failed to load specs</p>';
  }
}

export function init() {
  document.getElementById('spec-search').addEventListener('input', filterSpecs);
  document.getElementById('spec-status-filter').addEventListener('change', filterSpecs);
  registerActions({
    'specs-toggle-group': function(el, event, id) { toggleSpecGroup(id); },
  });
  loadSpecs();
}
