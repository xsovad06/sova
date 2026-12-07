/* Escaping, text formatting and the small DOM text writers.

   Exports: escapeHtml, esc, escapeJsStr, formatDuration, timeAgo, formatCpuPercent, formatCpuCores, formatElapsed,
   formatBytes, formatTokenCount, setText, renderSectionError, renderIfChanged */

function escapeHtml(text) {
  return String(text == null ? '' : text)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

// Short alias used by the page templates and role-editor.js; defined once here so no page redeclares it.
var esc = escapeHtml;

function escapeJsStr(str) {
  if (!str) return '';
  return str.replace(/\\/g, '\\\\').replace(/'/g, "\\'");
}

function formatDuration(ms) {
  if (!ms || ms <= 0) return '--';
  if (ms < 1000) return ms + 'ms';
  var s = Math.round(ms / 1000);
  if (s < 60) return s + 's';
  return Math.floor(s / 60) + 'm ' + (s % 60) + 's';
}

// A timestamp in the future (clock skew) reads "just now". queue.html's old private copy returned
// an empty string for it; the shared helper deliberately does not special-case one page.
function timeAgo(isoStr, emptyLabel) {
  var empty = emptyLabel === undefined ? '' : emptyLabel;
  if (!isoStr) return empty;
  var d = new Date(isoStr);
  if (isNaN(d.getTime())) return empty;
  var diff = Math.floor((Date.now() - d.getTime()) / 1000);
  if (diff < 0) return 'just now';
  if (diff < 60) return diff + 's ago';
  if (diff < 3600) return Math.floor(diff / 60) + 'm ago';
  if (diff < 86400) return Math.floor(diff / 3600) + 'h ago';
  return Math.floor(diff / 86400) + 'd ago';
}

// The system-wide CPU reading: a share of the whole machine, so 100 is every core busy.
// null or undefined is "no reading yet", never 0%.
function formatCpuPercent(value) {
  return value != null ? Number(value).toFixed(1) + '%' : '--';
}

// An agent's CPU reading, given in the API's unit (percent of one core: 100 is one full core, and a multi-core
// process tree exceeds it), shown as the number of cores it keeps busy so it never reads as a share of the
// machine. Under one core keeps two decimals, and a nonzero reading too small for them is "<0.01", not idle.
// null or undefined is "no reading yet", never 0.
function formatCpuCores(value) {
  if (value == null) return '--';
  var cores = Number(value) / 100;
  if (cores > 0 && cores < 0.005) return '<0.01 cores';
  // 0.995 and up rounds to 1.00, so it takes the one-decimal form as 1.0 itself does.
  return cores.toFixed(cores < 0.995 ? 2 : 1) + ' cores';
}

// The same reading for a table whose header carries the unit ("CPU (cores)"): the bare number, or "idle" when
// the agent keeps less than 0.01 of a core busy. null or undefined is still "no reading yet", never idle.
// Deliberately coarser than formatCpuCores(): the popup's compact rows call a 0.4% agent "idle", where the run
// page's "<0.01 cores" keeps it apart from a stopped one. The threshold is on the raw value, so a value shown as a
// number is at least 0.01 and toFixed(2) can never round an idle reading up to "0.01".
function formatCpuCoresValue(value) {
  if (value == null) return '--';
  var cores = Number(value) / 100;
  if (!isFinite(cores)) return '--';
  if (cores < 0.01) return 'idle';
  return cores.toFixed(cores < 0.995 ? 2 : 1);
}

function setText(id, text) {
  var el = document.getElementById(id);
  if (el) el.textContent = text;
}

function renderSectionError(containerId, message) {
  var el = document.getElementById(containerId);
  if (!el) return;
  el.innerHTML = '';
  var p = document.createElement('p');
  p.className = 'text-red-400 text-sm';
  p.textContent = message;
  el.appendChild(p);
}

function formatElapsed(seconds) {
  if (!seconds) return '0s';
  seconds = Math.floor(seconds);
  if (seconds < 60) return seconds + 's';
  if (seconds < 3600) return Math.floor(seconds / 60) + 'm ' + (seconds % 60) + 's';
  return Math.floor(seconds / 3600) + 'h ' + Math.floor((seconds % 3600) / 60) + 'm';
}

/* Writes html into container only when key differs from the key of the last write, so a poll that returns the
   same data leaves the DOM alone (focus, caret, scroll, open menus and in-progress selections survive). key is
   any string covering every input that changes html. afterRender(container), when given, runs after each real
   write, for state the markup cannot carry (a client-side filter over the rebuilt nodes). Returns true when the
   DOM was written. The key lives on the container, so one helper serves any container. */
function renderIfChanged(container, html, key, afterRender) {
  if (container._renderKey === key) return false;
  container._renderKey = key;
  container.innerHTML = html;
  if (afterRender) afterRender(container);
  return true;
}

function formatBytes(bytes, compact) {
  if (bytes == null) return compact ? '--' : 'N/A';
  if (!compact && bytes < 1024) return bytes + ' B';
  if (bytes < 1048576) return (bytes / 1024).toFixed(compact ? 0 : 1) + (compact ? 'K' : ' KB');
  if (bytes < 1073741824) return (bytes / 1048576).toFixed(compact ? 0 : 1) + (compact ? 'M' : ' MB');
  return (bytes / 1073741824).toFixed(compact ? 1 : 2) + (compact ? 'G' : ' GB');
}

function formatTokenCount(tokens) {
  if (tokens == null) return '--';
  var n = Number(tokens);
  var abs = Math.abs(n);
  if (abs >= 1e9) return (n / 1e9).toFixed(1).replace(/\.0$/, '') + 'B';
  if (abs >= 1e6) return (n / 1e6).toFixed(1).replace(/\.0$/, '') + 'M';
  if (abs >= 1e3) return (n / 1e3).toFixed(1).replace(/\.0$/, '') + 'K';
  return String(n);
}
