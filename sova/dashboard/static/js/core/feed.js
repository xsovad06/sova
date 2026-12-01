/* Live activity feed events: a toast for each warning or error, and the gap fill after a reconnect.

   Exports: none public
   Read by other code: _feedAddEvent, _feedGapFill, _feedLastId (sidebar.js) */

// The panel is js/feed/panel.js (open state, width, briefing card) on the shared side panel, and its body is drawn by
// js/feed/activity.js (it also owns the unread badge). This section keeps what is neither: a toast for each live
// warning or error and the gap fill after a reconnect.
var _feedLastId = 0;           // highest id seen (newest)
var _feedSeenIds = {};
var _feedSeenCount = 0;
var _FEED_SEEN_MAX = 1000;

function _feedGapFill() {
  var url = apiUrl('/feed/history?since_id=' + _feedLastId);
  fetch(url).then(function(r) { return r.json(); }).then(function(data) {
    if (data.gap_detected) {
      showToast('Activity feed gap detected: some events were missed', 'warning');
    }
    var events = data.events || [];
    events.forEach(function(event) {
      if (event.id > _feedLastId) {
        _feedAddEvent(event);
      }
    });
  }).catch(function() { /* ignore */ });
}

// Remember an id so a live event and the gap fill that overlaps it toast once; only the newest ids are kept.
function _feedRememberId(id) {
  _feedSeenIds[id] = true;
  if (++_feedSeenCount <= _FEED_SEEN_MAX) return;
  var keep = {};
  var kept = 0;
  Object.keys(_feedSeenIds).forEach(function(key) {
    if (Number(key) > _feedLastId - _FEED_SEEN_MAX / 2) { keep[key] = true; kept++; }
  });
  _feedSeenIds = keep;
  _feedSeenCount = kept;
}

// A live event (from the socket or the gap fill): a toast and a browser notification for a warning or an error.
function _feedAddEvent(event) {
  if (_feedSeenIds[event.id]) return;
  if (event.id > _feedLastId) _feedLastId = event.id;
  _feedRememberId(event.id);

  if (event.severity !== 'info') {
    showToast(event.title, event.severity);
    var browserTitle = event.severity === 'error' ? 'SOVA: Error' :
                       event.severity === 'warning' ? 'SOVA: Warning' : 'SOVA';
    sendBrowserNotification(browserTitle, event.title);
  }
}
