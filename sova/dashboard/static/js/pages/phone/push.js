// Phone page, whether phone alerts get through: GET /health/push, the project's record of its ntfy pushes from every
// process, the server's and each agent's (sova.ipc.notifications.push_status: counters and timestamps only, never
// the URL, topic or token).
//
// One line under the glance tiles. A run of failed pushes (each already retried) shows as a warning with when a push
// last got through; a working channel shows when it last delivered. Nothing shows when ntfy is configured off (`configured: false`; null, an unreadable config, still shows failures) or no
// push was recorded yet, so an unused channel never looks like an outage. A failed read (the next reload tries again)
// keeps a warning already shown, since a blip during a real outage must not hide the one sign of it, and clears a
// "working" line, since an unknown state must not look like success. The line is not a live region: its relative
// time changes on every reload, and a screen reader would announce it each time.

import { setSectionHtml } from './api.js';

var _SECTION = 'phone-push';
var _seq = 0;
var _failingShown = false;

function _line(status) {
  // Hidden only when ntfy is known to be unconfigured: null means the config could not be read, not "off".
  if (!status || status.configured === false) return '';
  var failures = status.consecutive_failures || 0;
  if (failures > 0) {
    var last = status.last_success_at ? 'last delivered ' + timeAgo(status.last_success_at) : 'none delivered yet';
    var count = failures === 1 ? 'the last push failed' : 'the last ' + failures + ' pushes failed';
    return '<p class="text-xs text-accent-yellow break-words">' +
      escapeHtml('Phone alerts are failing: ' + count + ', ' + last + '.') + '</p>';
  }
  if (!status.last_success_at) return '';
  return '<p class="text-xs text-gray-500">' + escapeHtml('Phone alerts working, last delivered ' + timeAgo(status.last_success_at) + '.') + '</p>';
}

export async function loadPush() {
  var seq = ++_seq;
  var status = null;
  var failed = false;
  try {
    status = await fetchAPI(apiUrl('/health/push'));
  } catch (e) {
    failed = true;
  }
  if (seq !== _seq) return;
  if (failed) {
    if (!_failingShown) setSectionHtml(_SECTION, '');
    return;
  }
  _failingShown = !!(status && status.configured !== false && status.consecutive_failures > 0);
  setSectionHtml(_SECTION, _line(status));
}
