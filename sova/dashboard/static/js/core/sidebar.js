/* The sidebar: activity dot, handoff, connectivity and restart banners, and the collapse and More toggles.

   Exports: startSidebarPolling, blockedByConnectivity, initSidebarCollapse, initSidebarTooltips, initSidebarMore,
   setSidebarMoreOpen, toggleSidebar, SIDEBAR_MORE_KEY
   Read by other code: _pollRestartRequired, _restartPollInterval (init.js) */

// The sidebar dot combines two pushes that now arrive independently and only on change: a handoff awaiting action
// (yellow) outranks the running state, so an activity change must not paint over it until the handoff clears.
var _handoffAwaiting = false;
var _activityRunning;           // undefined until the first activity answer; null when the last one failed

function _dotClass(color, animate) {
  return 'absolute -bottom-0.5 -right-0.5 w-3 h-3 rounded-full ' + color + ' border-2 border-sidebar' + (animate ? ' animate-pulse' : '');
}

var _connectivityPollInterval = null;
var _restartPollInterval = null;

function startSidebarPolling() {
  _pollConnectivity();
  _pollRestartRequired();
  _connectivityPollInterval = setInterval(_pollConnectivity, 15000);
  _restartPollInterval = setInterval(_pollRestartRequired, 15000);
  _initSidebarSocket();
}

// Activity, handoff and feed events arrive over the shared socket. A (re)connect, and each fallback poll while the
// socket is down, fetches the current activity and handoff and fills any feed gap.
function _initSidebarSocket() {
  subscribeSovaSocket({
    onMessage: _handleSidebarMessage,
    onOpen: _catchUpSidebar,
    onFallbackPoll: _catchUpSidebar
  });
}

function _catchUpSidebar() {
  _pollActivity();
  _pollHandoff();
  if (_feedLastId > 0) _feedGapFill();
}

// Bumped whenever a push is applied. A catch-up fetch remembers the value when it starts and drops its answer if a
// push landed meanwhile: the slower HTTP response would otherwise overwrite newer pushed state with older data,
// and the server sends nothing more until the value changes again.
var _activitySeq = 0;
var _handoffSeq = 0;

function _handleSidebarMessage(msg) {
  if (msg.type === 'activity') { _activitySeq++; _applyActivity(msg.data); }
  else if (msg.type === 'activity_unavailable') { _activitySeq++; _setActivityDot(null); }
  else if (msg.type === 'handoff') { _handoffSeq++; _applyHandoff(msg.data); }
  // The server could not rebuild the handoff: mark it unknown here rather than refetch, which would make every open
  // tab hit the failing dependency at once and could be answered from the last good result. The next good push or
  // catch-up clears it.
  else if (msg.type === 'handoff_unavailable') { _handoffSeq++; _setHandoffUnknown(); }
  else if (msg.type === 'handoff_changed') _pollHandoff();
  else if (msg.type === 'feed') _feedAddEvent(msg.event);
  else if (msg.type === 'status_update') _touchActivity();
}

// The producer is alive and sends an activity push only on change, so each status_update proves the held activity
// value is still current: refresh its timestamp (meaning "last verified") unless its last answer was a failure.
function _touchActivity() {
  if (window._sovaActiveAgents && _activityRunning !== null && _activityRunning !== undefined) {
    window._sovaActiveAgents.ts = Date.now();
  }
}

// Restart banner
//
// /api/health reports restart_required when the checkout's git HEAD has moved since the server
// started, i.e. the running code is older than the files on disk. Not fetchAPI(): health answers
// 503 when degraded, and the body is still the JSON this banner needs. Not project-prefixed:
// /api/health is process-wide.
async function _pollRestartRequired() {
  var data;
  try {
    var res = await fetch('/api/health');
    data = await res.json();
  } catch (_e) {
    // No reachable server or a non-JSON body (a plain `sova dashboard` has no /api/health): leave
    // the last known state alone rather than claim anything.
    return;
  }

  var banner = document.getElementById('restart-banner');
  if (!banner) return;
  var required = !!(data && data.restart_required);
  banner.classList.toggle('hidden', !required);
  if (!required) return;

  var detail = document.getElementById('restart-banner-detail');
  if (detail) {
    var from = (data.code_sha || '').slice(0, 7);
    var to = (data.checkout_sha || '').slice(0, 7);
    detail.textContent = 'Running ' + from + ', checkout is at ' + to + '. Restart to load the new code.';
  }
}

// Connectivity banner
//
// window._connectivityDown is the flag spawn handlers check via
// blockedByConnectivity(). The backend gate is the real enforcement; this only
// spares the operator a doomed click and the wall of 1-second failures it
// produces. Not project-prefixed: reachability is machine-wide, so the endpoint
// is registered on the app rather than in a per-project router.
window._connectivityDown = false;

async function _pollConnectivity() {
  var data;
  try {
    data = await fetchAPI('/api/health/connectivity');
  } catch (_e) {
    // The dashboard itself being unreachable is a different failure than the
    // internet being down, and this banner must not claim the latter on the
    // strength of the former. Leave the last known state alone.
    return;
  }

  window._connectivityDown = !!data.is_down;
  var banner = document.getElementById('connectivity-banner');
  if (!banner) return;

  if (!data.is_down) {
    banner.classList.add('hidden');
    return;
  }

  var detail = document.getElementById('connectivity-banner-detail');
  if (detail) {
    var mins = Math.floor((data.down_seconds || 0) / 60);
    var forStr = mins > 0 ? ' for ' + mins + 'm' : '';
    detail.textContent =
      'Agent spawning is paused' + forStr +
      '. Interrupted runs resume automatically once the connection returns.';
  }
  banner.classList.remove('hidden');
}

function blockedByConnectivity(action) {
  if (!window._connectivityDown) return false;
  showToast('No internet connection: ' + (action || 'this action') + ' would fail immediately.', 'error');
  return true;
}

document.addEventListener('visibilitychange', function() {
  if (document.hidden) {
    if (_connectivityPollInterval) { clearInterval(_connectivityPollInterval); _connectivityPollInterval = null; }
    if (_restartPollInterval) { clearInterval(_restartPollInterval); _restartPollInterval = null; }
    if (_globalBatchPollInterval) { clearInterval(_globalBatchPollInterval); _globalBatchPollInterval = null; }
  } else {
    _pollConnectivity();
    _pollRestartRequired();
    if (!_connectivityPollInterval) _connectivityPollInterval = setInterval(_pollConnectivity, 15000);
    if (!_restartPollInterval) _restartPollInterval = setInterval(_pollRestartRequired, 15000);
    if (_globalBatchId && !_globalBatchPollInterval) {
      _pollGlobalBatch();
      _globalBatchPollInterval = setInterval(_pollGlobalBatch, _GLOBAL_BATCH_POLL_MS);
    }
  }
});

function _setActivityDot(running) {
  _activityRunning = running;
  _renderActivityDot();
}

// The phone shell's top bar repeats the sidebar dot (the sidebar is hidden under 768 px), named for a screen reader.
function _renderTopbarDot(color, animate, label) {
  var dot = document.getElementById('topbar-activity-dot');
  if (!dot) return;
  dot.className = 'sova-topbar-dot w-2 h-2 rounded-full shrink-0 ' + color + (animate ? ' animate-pulse' : '');
  if (dot.setAttribute) dot.setAttribute('aria-label', label);
}

function _renderActivityDot() {
  var dot = document.getElementById('activity-dot');
  if (!dot) return;
  // A known activity state shows through an unknown handoff one (the banner says the handoff is unknown), so
  // gray means the activity source itself failed.
  var state;
  if (_handoffAwaiting === true) state = ['bg-accent-yellow', true, 'Waiting on you'];
  else if (_activityRunning === undefined) return;
  else if (_activityRunning === null) state = ['bg-gray-500', false, 'Agent activity unknown'];
  else state = _activityRunning ? ['bg-accent', true, 'Agents running'] : ['bg-accent-green', false, 'No agents running'];
  dot.className = _dotClass(state[0], state[1]);
  _renderTopbarDot(state[0], state[1], state[2]);
}

// The phone top bar's "needs you" chip: the number of handoffs awaiting action, hidden at zero and while the handoff
// state is unknown (null).
function _renderNeedsYou(count) {
  var chip = document.getElementById('needs-you-chip');
  if (!chip) return;
  chip.hidden = !count;
  var label = document.getElementById('needs-you-count');
  if (label && count) label.textContent = String(count);
}

function _applyActivity(data) {
  window._sovaActiveAgents = { data: data, ts: Date.now() };
  _setActivityDot(!!(data.agents && data.agents.length > 0));
}

async function _pollActivity() {
  var seq = _activitySeq;
  try {
    var data = await fetchAPI(apiUrl('/agents/active'));
    if (seq !== _activitySeq) return;
    _applyActivity(data);
  } catch (e) {
    if (seq === _activitySeq) _setActivityDot(null);
  }
}

async function _pollHandoff() {
  var seq = _handoffSeq;
  try {
    var res = await fetch(apiUrl('/handoff'));
    if (!res.ok) { if (seq === _handoffSeq) _setHandoffUnknown(); return; }
    var data = await res.json();
    if (seq !== _handoffSeq) return;
    _applyHandoff(data);
  } catch (e) {
    if (seq === _handoffSeq) _setHandoffUnknown();
  }
}

// A handoff state that cannot be read must not leave the last value showing as current: hide the checkpoint
// banner and show the "unknown" one until a fetch or a push succeeds. The dot keeps the activity state.
function _setHandoffUnknown() {
  _handoffAwaiting = null;
  var banner = document.getElementById('checkpoint-banner');
  if (banner) banner.classList.toggle('hidden', true);
  var unreadable = document.getElementById('handoff-unreadable-banner');
  if (unreadable) unreadable.classList.toggle('hidden', true);
  var unknown = document.getElementById('handoff-unknown-banner');
  if (unknown) unknown.classList.toggle('hidden', false);
  _renderNeedsYou(null);
  _renderActivityDot();
}

function _applyHandoff(data) {
  var banner = document.getElementById('checkpoint-banner');
  var unreadableBanner = document.getElementById('handoff-unreadable-banner');
  var unknownBanner = document.getElementById('handoff-unknown-banner');
  if (unknownBanner) unknownBanner.classList.toggle('hidden', true);

  if (unreadableBanner) {
    var unreadable = data.unreadable_handoffs || [];
    // Rendered by the dashboard (legacy shapes are accepted) but skipped by the supervisor and the
    // auto-handoff, so the page must not present them as healthy.
    var schemaInvalid = data.schema_invalid_handoffs || [];
    unreadableBanner.classList.toggle('hidden', !(unreadable.length || schemaInvalid.length));
    var unreadableLabel = document.getElementById('handoff-unreadable-label');
    if (unreadableLabel && (unreadable.length || schemaInvalid.length)) {
      // File names in the label, full paths on hover: the banner sits in a narrow sidebar.
      var baseName = function(p) { return p.split(/[\\/]/).pop(); };
      var parts = [];
      if (unreadable.length) parts.push('Handoff file unreadable: ' + unreadable.map(baseName).join(', '));
      if (schemaInvalid.length) parts.push('Handoff file ignored by the pipeline (invalid schema): ' + schemaInvalid.map(baseName).join(', '));
      unreadableLabel.textContent = parts.join('; ');
      // On the link, not the truncating label: the label's overflow would clip the bubble.
      unreadableLabel.closest('a').setAttribute('data-tooltip', unreadable.concat(schemaInvalid).join('\n'));
    }
  }

  if (!banner) return;

  var handoffs = (data.handoffs || []).filter(function(h) {
    return h.status === 'awaiting_action';
  });

  _handoffAwaiting = handoffs.length > 0;
  banner.classList.toggle('hidden', !_handoffAwaiting);
  _renderNeedsYou(handoffs.length);
  _renderActivityDot();
}

function initSidebarCollapse() {
  var btn = document.getElementById('sidebar-toggle');
  if (!btn) return;
  btn.addEventListener('click', toggleSidebar);
  if (document.body.dataset.sidebarCollapsed === 'true') {
    btn.setAttribute('data-tooltip', 'Expand');
  }
}

/* A collapsed sidebar's hover tooltips are position: fixed (the scrolling nav list would clip an
   absolute one), so each hovered element hands its own vertical centre to the stylesheet. */
function initSidebarTooltips() {
  var sidebar = document.querySelector('.sidebar');
  if (!sidebar) return;
  // focusin as well as mouseover: the tooltip also shows on keyboard focus (:focus-visible in style.css).
  function placeTip(e) {
    var el = e.target.closest ? e.target.closest('[data-tooltip]') : null;
    if (!el || !sidebar.contains(el)) return;
    var rect = el.getBoundingClientRect();
    el.style.setProperty('--sidebar-tip-y', (rect.top + rect.height / 2) + 'px');
  }
  sidebar.addEventListener('mouseover', placeTip);
  sidebar.addEventListener('focusin', placeTip);
}

/* The "More" nav group. The server renders it open when the current page is one of its children;
   otherwise the remembered preference (written only by an explicit toggle) decides. Any stored value
   other than '1' counts as collapsed. */
var SIDEBAR_MORE_KEY = 'sova.sidebar.moreOpen';

function setSidebarMoreOpen(open) {
  var btn = document.getElementById('sidebar-more-toggle');
  var group = document.getElementById('sidebar-more-group');
  if (!btn || !group) return;
  group.classList.toggle('hidden', !open);
  btn.setAttribute('aria-expanded', open ? 'true' : 'false');
}

function initSidebarMore() {
  var btn = document.getElementById('sidebar-more-toggle');
  if (!btn) return;
  if (btn.dataset.activeChild !== 'true') {
    setSidebarMoreOpen(safeStorageGet(SIDEBAR_MORE_KEY) === '1');
  }
  btn.addEventListener('click', function () {
    var open = btn.getAttribute('aria-expanded') !== 'true';
    setSidebarMoreOpen(open);
    safeStorageSet(SIDEBAR_MORE_KEY, open ? '1' : '0');
  });
}

function toggleSidebar() {
  var isCollapsed = document.body.dataset.sidebarCollapsed === 'true';
  var btn = document.getElementById('sidebar-toggle');
  if (isCollapsed) {
    delete document.body.dataset.sidebarCollapsed;
    document.documentElement.style.removeProperty('--sidebar-width');
    localStorage.removeItem('sova-sidebar-collapsed');
    if (btn) btn.setAttribute('data-tooltip', 'Collapse');
  } else {
    document.body.dataset.sidebarCollapsed = 'true';
    document.documentElement.style.setProperty('--sidebar-width', '64px');
    localStorage.setItem('sova-sidebar-collapsed', '1');
    if (btn) btn.setAttribute('data-tooltip', 'Expand');
  }
}
