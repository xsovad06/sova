// The briefing page's item cards: the Needs Attention and Email Highlights lists, and each card's Dismiss action.

import { actionAttrs, registerActions } from '../../components/actions.js';
import { briefingTimeAgo, urgencyBadge } from './format.js';

function itemCard(item, borderClass) {
  var lines = '<div class="flex items-start justify-between gap-2">' +
    '<p class="font-medium text-sm">' + urgencyBadge(item.urgency) + ' ' + escapeHtml(item.title) + '</p>' +
    '<button type="button"' + actionAttrs('briefing-dismiss-item', [item.id]) + ' class="sova-btn sova-btn-ghost sova-btn-icon shrink-0" aria-label="Dismiss">&times;</button>' +
    '</div>';
  if (item.body) {
    lines += '<p class="text-xs text-gray-500 mt-1">' + escapeHtml(item.body.slice(0, 200)) + '</p>';
  }
  if (item.action_hint) {
    lines += '<p class="text-xs text-accent mt-1">' + escapeHtml(item.action_hint) + '</p>';
  }
  var meta = item.provider + (item.timestamp ? ' • ' + briefingTimeAgo(item.timestamp) : '');
  lines += '<p class="text-xs text-gray-600 mt-2">' + escapeHtml(meta) + '</p>';
  return '<div data-item-id="' + escapeHtml(item.id) + '" class="border ' + borderClass + ' rounded-lg p-3">' + lines + '</div>';
}

// id is a string: the card's data-item-id attribute always is, while a provider may send a numeric item id.
function removeItem(id) {
  var nodes = document.querySelectorAll('#briefing-body [data-item-id]');
  for (var i = 0; i < nodes.length; i++) {
    if (nodes[i].getAttribute('data-item-id') === id) nodes[i].remove();
  }
  var attention = document.getElementById('briefing-attention');
  var remaining = attention.querySelectorAll('[data-item-id]').length;
  document.getElementById('briefing-attention-count').textContent =
    remaining ? (remaining + (remaining === 1 ? ' item' : ' items')) : '';
  if (remaining === 0) {
    attention.innerHTML = emptyStateHtml('Nothing needs your attention right now.');
  }
  if (document.getElementById('briefing-email').querySelectorAll('[data-item-id]').length === 0) {
    document.getElementById('briefing-email-section').classList.add('hidden');
  }
}

// button is the clicked Dismiss button, disabled while the request runs so a double click sends one POST.
async function dismissItem(button, itemId) {
  if (button.disabled) return;
  var id = String(itemId);
  button.disabled = true;
  try {
    await fetchAPI(apiUrl('/briefing/' + encodeURIComponent(id) + '/dismiss'), { method: 'POST' });
    // Drop the card locally: reloading would refetch every provider (network + API quota)
    // just to render one card fewer. The next poll reconciles, since the server filters
    // dismissed ids out of the payload.
    removeItem(id);
  } catch (err) {
    console.error('Failed to dismiss briefing item:', err);
    showToast('Failed to dismiss item', 'error');
    button.disabled = false;
  }
}

export function renderAttention(items) {
  var container = document.getElementById('briefing-attention');
  var countEl = document.getElementById('briefing-attention-count');
  countEl.textContent = items.length ? (items.length + (items.length === 1 ? ' item' : ' items')) : '';
  container.innerHTML = items.length === 0
    ? emptyStateHtml('Nothing needs your attention right now.')
    : items.map(function(i) { return itemCard(i, 'border-accent-yellow/30'); }).join('');
}

export function renderEmail(items) {
  var section = document.getElementById('briefing-email-section');
  var container = document.getElementById('briefing-email');
  if (items.length === 0) {
    section.classList.add('hidden');
    return;
  }
  section.classList.remove('hidden');
  container.innerHTML = items.map(function(i) { return itemCard(i, 'border-gray-700/50'); }).join('');
}

export function init() {
  registerActions({
    'briefing-dismiss-item': function(el, event, itemId) { dismissItem(el, itemId); },
  });
}
