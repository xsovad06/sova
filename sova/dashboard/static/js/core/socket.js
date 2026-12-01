/* The tab's one shared /ws/agents/status socket, the stale markers and a page's status channel.

   Exports: subscribeSovaSocket, sendSovaSocket, createSovaStatusChannel, markRefresh, SOVA_SOCKET_FALLBACK_MS */

/* Every page and the sidebar share one /ws/agents/status socket: subscribeSovaSocket() registers a subscriber, the
   first one opens the socket and the last one to leave closes it. The socket also closes while the tab is hidden
   (and a pending reconnect is cancelled), reopening on return. While it is down each subscriber with an
   onFallbackPoll runs it at once and then every pollIntervalMs (default 30s); a (re)connect stops those polls and
   runs each subscriber's onOpen, which is its catch-up fetch.

   options:
     onMessage(msg)       every parsed message, for every subscriber
     onOpen()             the socket (re)opened, or this subscriber joined a socket that is already open
     onFallbackPoll()     polled while the socket is down (and the tab visible)
     pollIntervalMs       fallback cadence (default SOVA_SOCKET_FALLBACK_MS)
     freshnessKey         markRefresh(key, true) on each message whose type is in freshnessTypes: only the type that
                          carries this subscriber's own data proves that data is current
     freshnessTypes       message types that count as fresh (default ['status_update']); a feed, activity or
                          *_unavailable message never refreshes a key it does not carry data for
   Returns { unsubscribe: function }. */
var SOVA_SOCKET_FALLBACK_MS = 30000;
var _SOCKET_RECONNECT_BASE_MS = 1000;
var _SOCKET_RECONNECT_MAX_MS = 16000;
// The server pushes a status_update every 2s, so a socket silent for this long is dead (half-open after a sleep or
// network switch) even though it never fired onclose; closing it routes into the normal reconnect path.
var _SOCKET_WATCHDOG_MS = 20000;
// How often the watchdog checks, so a silent socket is closed 20 to 25s after its last message, not up to 40s.
var _SOCKET_WATCHDOG_TICK_MS = 5000;

var _socketHub = {
  subs: [],
  ws: null,               // non-null from construction until close, so it is also the single pending-connect flag
  reconnectTimer: null,
  reconnectDelay: _SOCKET_RECONNECT_BASE_MS,
  watchdog: null,
  lastMessageAt: null,
  visibilityBound: false
};

function subscribeSovaSocket(options) {
  var hub = _socketHub;
  var sub = {
    onMessage: options.onMessage || null,
    onOpen: options.onOpen || null,
    onFallbackPoll: options.onFallbackPoll || null,
    pollIntervalMs: options.pollIntervalMs || SOVA_SOCKET_FALLBACK_MS,
    freshnessKey: options.freshnessKey || null,
    freshnessTypes: options.freshnessTypes || ['status_update'],
    pollTimer: null
  };
  hub.subs.push(sub);
  if (!hub.visibilityBound) {
    hub.visibilityBound = true;
    document.addEventListener('visibilitychange', _socketOnVisibility);
  }
  if (hub.ws !== null && hub.ws.readyState === 1) {
    // Joining an open socket: no open event is coming, so run the catch-up fetch now.
    setTimeout(function() { _socketCall(sub.onOpen); }, 0);
  } else if (hub.ws === null) {
    _socketConnect();
    // No socket and none being opened (a hidden tab): nothing arrives, so a visible tab polls until one opens.
    if (hub.ws === null && !document.hidden) _socketStartFallback(sub);
  }
  return {
    unsubscribe: function() {
      var i = hub.subs.indexOf(sub);
      if (i === -1) return;
      hub.subs.splice(i, 1);
      _socketStopFallback(sub);
      if (hub.subs.length === 0) _socketSuspend();
    }
  };
}

/* Sends one JSON message on the shared socket; false when it is not open (the page sends again from its onOpen). */
function sendSovaSocket(message) {
  var ws = _socketHub.ws;
  if (ws === null || ws.readyState !== 1) return false;
  try {
    ws.send(JSON.stringify(message));
    return true;
  } catch (e) {
    console.warn('SovaSocket: send failed:', e);
    return false;
  }
}

function _socketCall(fn, arg) {
  if (!fn) return;
  try {
    fn(arg);
  } catch (e) {
    console.error('SovaSocket: subscriber error:', e);
  }
}

function _socketStartFallback(sub) {
  if (!sub.onFallbackPoll || sub.pollTimer) return;
  _socketCall(sub.onFallbackPoll);
  sub.pollTimer = setInterval(function() { _socketCall(sub.onFallbackPoll); }, sub.pollIntervalMs);
}

function _socketStopFallback(sub) {
  if (sub.pollTimer) { clearInterval(sub.pollTimer); sub.pollTimer = null; }
}

function _socketConnect() {
  var hub = _socketHub;
  if (hub.ws !== null || hub.subs.length === 0 || document.hidden) return;
  if (hub.reconnectTimer) { clearTimeout(hub.reconnectTimer); hub.reconnectTimer = null; }
  var proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  var socket;
  try {
    socket = new WebSocket(proto + '//' + location.host + apiUrl('/ws/agents/status'));
  } catch (e) {
    console.warn('SovaSocket: connect failed:', e);
    _socketScheduleReconnect();
    hub.subs.forEach(_socketStartFallback);
    return;
  }
  hub.ws = socket;
  hub.lastMessageAt = Date.now();
  if (!hub.watchdog) {
    hub.watchdog = setInterval(function() {
      if (hub.ws !== null && (Date.now() - hub.lastMessageAt) > _SOCKET_WATCHDOG_MS) {
        console.warn('SovaSocket: socket silent, forcing reconnect');
        hub.ws.close();
      }
    }, _SOCKET_WATCHDOG_TICK_MS);
  }

  socket.onopen = function() {
    if (hub.ws !== socket) return;
    hub.lastMessageAt = Date.now();
    hub.subs.forEach(_socketStopFallback);
    hub.subs.slice().forEach(function(sub) { _socketCall(sub.onOpen); });
  };

  socket.onmessage = function(event) {
    if (hub.ws !== socket) return;
    hub.lastMessageAt = Date.now();
    hub.reconnectDelay = _SOCKET_RECONNECT_BASE_MS;
    var msg;
    try {
      msg = JSON.parse(event.data);
    } catch (e) {
      console.warn('SovaSocket: message parse error:', e);
      return;
    }
    hub.subs.slice().forEach(function(sub) {
      // Only a message of the subscriber's own data type is proof of fresh data: an unrelated message (a feed event,
      // an activity change) or a *_unavailable failure says the socket is up, not that this value is current.
      if (sub.freshnessKey && sub.freshnessTypes.indexOf(msg.type) !== -1) markRefresh(sub.freshnessKey, true);
      _socketCall(sub.onMessage, msg);
    });
  };

  socket.onclose = function() {
    if (hub.ws !== socket) return;
    hub.ws = null;
    hub.subs.forEach(_socketStartFallback);
    _socketScheduleReconnect();
  };

  socket.onerror = function() {
    if (hub.ws === socket) socket.close();
  };
}

function _socketScheduleReconnect() {
  var hub = _socketHub;
  if (hub.reconnectTimer || document.hidden || hub.subs.length === 0) return;
  hub.reconnectTimer = setTimeout(function() {
    hub.reconnectTimer = null;
    _socketConnect();
  }, hub.reconnectDelay);
  hub.reconnectDelay = Math.min(hub.reconnectDelay * 2, _SOCKET_RECONNECT_MAX_MS);
}

/* Closes the socket and stops every timer; the reconnect and the polls resume on return (visible) or on subscribe. */
function _socketSuspend() {
  var hub = _socketHub;
  if (hub.reconnectTimer) { clearTimeout(hub.reconnectTimer); hub.reconnectTimer = null; }
  if (hub.watchdog) { clearInterval(hub.watchdog); hub.watchdog = null; }
  hub.subs.forEach(_socketStopFallback);
  var socket = hub.ws;
  hub.ws = null;   // before close(), so the close handler ignores this deliberate close
  if (socket) socket.close();
}

function _socketOnVisibility() {
  var hub = _socketHub;
  if (document.hidden) {
    _socketSuspend();
    return;
  }
  hub.reconnectDelay = _SOCKET_RECONNECT_BASE_MS;
  _socketConnect();
  if (hub.ws === null) hub.subs.forEach(_socketStartFallback);
}

/* Stale marker: a refresh that keeps failing, or a channel that stops delivering, must not leave old data looking
   current. markRefresh(key, ok, staleAfterMs) records an outcome for the channel named key; an element with id
   key + '-stale' shows "Updated 45s ago, retrying" as soon as a refresh has failed (markRefresh(key, false)) and
   until the next success, and also once the last success is older than staleAfterMs (default 90s, one rebuild
   period plus build time), which is how a channel that merely goes silent is caught. A channel that never
   succeeded shows nothing: the page's own load error covers that. */
var _refreshMarks = {};
var _refreshMarkTimer = null;
var _REFRESH_MARK_TICK_MS = 5000;

function markRefresh(key, ok, staleAfterMs) {
  var mark = _refreshMarks[key];
  if (!mark) mark = _refreshMarks[key] = { lastOk: null, failed: false, staleAfterMs: 90000 };
  if (staleAfterMs) mark.staleAfterMs = staleAfterMs;
  if (ok) mark.lastOk = Date.now();
  mark.failed = !ok;
  _renderRefreshMark(key);
  if (!_refreshMarkTimer) {
    _refreshMarkTimer = setInterval(function() {
      Object.keys(_refreshMarks).forEach(_renderRefreshMark);
    }, _REFRESH_MARK_TICK_MS);
  }
}

function _renderRefreshMark(key) {
  var el = document.getElementById(key + '-stale');
  var mark = _refreshMarks[key];
  if (!el || !mark) return;
  var age = mark.lastOk === null ? 0 : Date.now() - mark.lastOk;
  // Silence alone is not a failure while the tab is hidden: its polls and socket are suspended on purpose, and the
  // refresh on return settles the marker. An explicit failure still shows.
  var silent = !document.hidden && age > mark.staleAfterMs;
  var stale = mark.lastOk !== null && (mark.failed || silent);
  el.classList.toggle('hidden', !stale);
  if (stale) el.textContent = 'Updated ' + formatElapsed(age / 1000) + ' ago, retrying';
}

/**
 * createSovaStatusChannel(options) -> { stop: function() }
 *
 * A page-level subscription to the tab's shared status socket (subscribeSovaSocket, above), which owns the
 * connection, the reconnect backoff, the liveness watchdog (a socket silent for 20s is closed and reopened) and
 * closing while the tab is hidden. This wrapper adds only an optional auxiliary interval that runs for the
 * channel's whole life.
 *
 * options:
 *   onMessage(msg)         called with the parsed JSON message on every WS push
 *   onOpen()               called every time the socket (re)connects, and when this channel joins a socket that
 *                          is already open: the catch-up fetch for state the socket itself cannot narrate (e.g. a
 *                          run reaching a terminal status the periodic push never carries).
 *   onFallbackPoll()       called at once when the socket goes down, then every pollIntervalMs while it stays down
 *   pollIntervalMs         fallback polling cadence (default 30000)
 *   auxiliaryPollFn()      optional: a second, independent interval started and stopped with this channel,
 *                          regardless of socket state
 *   auxiliaryPollIntervalMs  cadence for auxiliaryPollFn (default 5000)
 */
function createSovaStatusChannel(options) {
  var auxiliaryInterval = null;
  var subscription = subscribeSovaSocket({
    onMessage: options.onMessage,
    onOpen: options.onOpen,
    onFallbackPoll: options.onFallbackPoll,
    pollIntervalMs: options.pollIntervalMs,
    freshnessKey: options.freshnessKey,
    freshnessTypes: options.freshnessTypes
  });
  if (options.auxiliaryPollFn) {
    auxiliaryInterval = setInterval(options.auxiliaryPollFn, options.auxiliaryPollIntervalMs || 5000);
  }
  return {
    stop: function() {
      if (auxiliaryInterval) { clearInterval(auxiliaryInterval); auxiliaryInterval = null; }
      subscription.unsubscribe();
    }
  };
}
