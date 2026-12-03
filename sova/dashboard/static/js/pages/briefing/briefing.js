// The briefing page's load: fetches the briefing, shows the empty state or the all-failed banner, and renders the
// provider badges, schedule, project pulse and recent activity (the item lists are items.js's).

import { briefingTimeAgo } from './format.js';
import { renderAttention, renderEmail } from './items.js';

const POLL_MS = 90000;
const UPDATED_MS = 30000;

var _lastGeneratedAt = null;
var _failed = false;

function renderGreeting() {
  var hour = new Date().getHours();
  var greeting = hour < 12 ? 'Good morning' : (hour < 18 ? 'Good afternoon' : 'Good evening');
  document.getElementById('briefing-greeting').textContent = greeting;
  document.getElementById('briefing-date').textContent = new Date().toLocaleDateString(undefined, {
    weekday: 'long', year: 'numeric', month: 'long', day: 'numeric'
  });
}

function renderSchedule(items) {
  var container = document.getElementById('briefing-schedule');
  if (items.length === 0) {
    container.innerHTML = emptyStateHtml('Nothing scheduled.');
    return;
  }
  container.innerHTML = '<div class="flex flex-col gap-2">' + items.map(function(i) {
    var time = i.timestamp ? new Date(i.timestamp).toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit' }) : '--:--';
    return '<div class="flex items-start gap-3 text-sm">' +
      '<span class="text-accent font-mono text-xs mt-0.5 shrink-0">' + time + '</span>' +
      '<span class="text-gray-300">' + escapeHtml(i.title) + '</span>' +
      '</div>';
  }).join('') + '</div>';
}

function renderPulses(pulses) {
  var container = document.getElementById('briefing-pulses');
  if (pulses.length === 0) {
    container.innerHTML = emptyStateHtml('No registered projects.');
    return;
  }
  container.innerHTML = pulses.map(function(p) {
    var ciClass = p.last_ci === 'passing' ? 'text-accent-green' : (p.last_ci === 'failing' ? 'text-accent-red' : 'text-gray-500');
    return '<div class="flex items-center justify-between text-sm border-t border-gray-700/30 pt-2 first:border-0 first:pt-0">' +
      '<span class="text-gray-300">' + escapeHtml(p.project_slug) + '</span>' +
      '<span class="text-xs text-gray-500">' + p.open_prs + ' PR' + (p.open_prs === 1 ? '' : 's') + ' · ' + escapeHtml(p.agent_status) + ' · <span class="' + ciClass + '">' + escapeHtml(p.last_ci) + '</span></span>' +
      '</div>';
  }).join('');
}

function renderInformational(items) {
  var container = document.getElementById('briefing-informational');
  var countEl = document.getElementById('briefing-informational-count');
  countEl.textContent = items.length ? String(items.length) : '';
  container.innerHTML = items.length === 0
    ? emptyStateHtml('No recent activity.')
    : items.map(function(i) {
        return '<p class="text-sm text-gray-400">• ' + escapeHtml(i.title) +
          (i.timestamp ? ' <span class="text-xs text-gray-600">(' + briefingTimeAgo(i.timestamp) + ')</span>' : '') + '</p>';
      }).join('');
}

function isNotConfigured(status) {
  return (status.message || '').toLowerCase().indexOf('not configured') !== -1;
}

// A state color token for badgeHtml(): green when the provider loaded, yellow when it is not configured, else red.
function badgeColor(status) {
  if (status.ok) return 'green';
  if (isNotConfigured(status)) return 'yellow';
  return 'red';
}

function renderProviderBadges(statuses) {
  var container = document.getElementById('briefing-provider-badges');
  container.innerHTML = statuses.map(function(s) {
    var color = badgeColor(s);
    var label = (s.display_name !== undefined && s.display_name !== null && s.display_name !== '') ? s.display_name : s.name;
    var attrs = s.message ? { 'data-tooltip': s.message, 'data-tooltip-wide': '' } : {};
    return badgeHtml(label, { color: color, attrs: attrs });
  }).join('');
}

function renderUpdated() {
  var el = document.getElementById('briefing-updated');
  el.textContent = _lastGeneratedAt ? 'Last updated ' + briefingTimeAgo(_lastGeneratedAt) : '';
}

function renderError() {
  var msg = '<p class="text-accent-red text-sm">Could not load the briefing. Retrying...</p>';
  ['briefing-attention', 'briefing-schedule', 'briefing-pulses'].forEach(function(id) {
    document.getElementById(id).innerHTML = msg;
  });
  document.getElementById('briefing-attention-count').textContent = '';
  document.getElementById('briefing-informational-count').textContent = '';
  document.getElementById('briefing-informational').innerHTML = '';
  document.getElementById('briefing-provider-badges').innerHTML = '';
  document.getElementById('briefing-email-section').classList.add('hidden');
  document.getElementById('briefing-empty-state').classList.add('hidden');
  document.getElementById('briefing-all-failed-banner').classList.add('hidden');
  document.getElementById('briefing-body').classList.remove('hidden');
}

async function loadBriefing() {
  try {
    var data = await fetchAPI(apiUrl('/briefing'));
    var statuses = data.provider_statuses || [];
    // A provider without credentials reports ok=false with a "not configured"
    // message; that's the empty state, not a failure. Only providers that are
    // actually configured (i.e. attempted a real fetch) count toward "configured"
    // and the all-failed banner below.
    var configuredStatuses = statuses.filter(function(s) { return !isNotConfigured(s); });
    var configured = configuredStatuses.length > 0;
    document.getElementById('briefing-empty-state').classList.toggle('hidden', configured);
    document.getElementById('briefing-body').classList.toggle('hidden', !configured);

    // Distinct from renderError() (network/fetch failure): this is a
    // successful response where every configured provider itself failed.
    var allFailed = configured && configuredStatuses.every(function(s) { return !s.ok; });
    document.getElementById('briefing-all-failed-banner').classList.toggle('hidden', !allFailed);

    renderProviderBadges(statuses);
    _lastGeneratedAt = data.generated_at;
    renderUpdated();

    var informational = data.informational_items || [];
    var emailItems = informational.filter(function(i) { return i.provider === 'gmail'; });
    var otherInformational = informational.filter(function(i) { return i.provider !== 'gmail'; });

    renderAttention(data.attention_items || []);
    renderEmail(emailItems);
    renderSchedule(data.schedule || []);
    renderPulses(data.project_pulses || []);
    renderInformational(otherInformational);
    _failed = false;
  } catch (err) {
    console.error('Failed to load briefing:', err);
    // Poll runs every 90s; toast only on the transition into a failing state.
    if (!_failed) showToast('Failed to load briefing', 'error');
    _failed = true;
    renderError();
  }
}

export function init() {
  renderGreeting();
  visibilityAwarePoll(loadBriefing, POLL_MS);
  visibilityAwarePoll(renderUpdated, UPDATED_MS);
}
