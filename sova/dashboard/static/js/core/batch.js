/* The global batch progress bar.

   Exports: initGlobalBatch, startGlobalBatch, cancelGlobalBatch, globalBatchRunning, onGlobalBatchCleared
   Read by other code: _globalBatchId, _globalBatchPollInterval, _pollGlobalBatch, _GLOBAL_BATCH_POLL_MS (sidebar.js)
   Called by page modules: onGlobalBatchCleared (pages/queue/index.js), globalBatchRunning (pages/queue/queue.js,
   pages/work/header.js). A page subscribes through onGlobalBatchCleared(): no global _onGlobalBatchCleared hook is
   called any more (tests/test_template_inline_script.py checks none is defined). */

var _globalBatchId = null;
var _globalBatchPollInterval = null;
// The status route is limited per route and client (dashboard.rate_limit_per_minute, default 60): at 5 s one tab
// polls 12 times a minute, so several tabs on one device stay under the default budget.
var _GLOBAL_BATCH_POLL_MS = 5000;

// What a page asked to run when the batch clears (the queue page deselects and reloads), through
// onGlobalBatchCleared().
var _globalBatchClearedHandlers = [];

function onGlobalBatchCleared(fn) {
  _globalBatchClearedHandlers.push(fn);
}

// Whether this tab is following a batch (started here, resumed after a reload, or found running on the server). A
// control that starts a batch is disabled while it is: the `sova:batch-change` event says when that changes.
function globalBatchRunning() { return _globalBatchId !== null; }

function _announceGlobalBatch() {
  document.dispatchEvent(new CustomEvent('sova:batch-change', { detail: { running: _globalBatchId !== null } }));
}

function _batchStorageKey() {
  var slug = window.SOVA_PROJECT_SLUG || '';
  return slug ? 'sova-batch-id-' + slug : 'sova-batch-id';
}

function initGlobalBatch() {
  // The only binding: base.html's button has no inline onclick (tests/test_template_inline_script.py), so one click
  // sends one cancel. Null-guarded: home.html and setup.html load this script without base.html's bar.
  var cancelBtn = document.getElementById('global-batch-cancel-btn');
  if (cancelBtn) cancelBtn.addEventListener('click', function() { cancelGlobalBatch(); });
  var stored = sessionStorage.getItem(_batchStorageKey());
  if (stored) {
    _resumeGlobalBatchPolling(stored);
  } else {
    _discoverActiveBatch();
  }
}

async function _discoverActiveBatch() {
  try {
    var data = await fetchAPI(apiUrl('/queue/batch/active'));
    if (data.active && data.batch) {
      _resumeGlobalBatchPolling(data.batch.batch_id);
    }
  } catch (e) { /* ignore */ }
}

function startGlobalBatch(batchId, action, total) {
  _globalBatchId = batchId;
  sessionStorage.setItem(_batchStorageKey(), batchId);
  _showGlobalBatchBar(action, total);
  _globalBatchPollInterval = setInterval(_pollGlobalBatch, _GLOBAL_BATCH_POLL_MS);
  _announceGlobalBatch();
}

function _resumeGlobalBatchPolling(batchId) {
  _globalBatchId = batchId;
  sessionStorage.setItem(_batchStorageKey(), batchId);
  _showGlobalBatchBar('batch', 0);
  _globalBatchPollInterval = setInterval(_pollGlobalBatch, _GLOBAL_BATCH_POLL_MS);
  _announceGlobalBatch();
  _pollGlobalBatch();
}

function _showGlobalBatchBar(action, total) {
  var bar = document.getElementById('global-batch-bar');
  var label = document.getElementById('global-batch-label');
  var progressBar = document.getElementById('global-batch-progress-bar');
  var progressText = document.getElementById('global-batch-progress-text');
  if (!bar) return;

  bar.classList.remove('hidden');
  label.textContent = action.charAt(0).toUpperCase() + action.slice(1);
  progressBar.style.width = '0%';
  progressText.textContent = total > 0 ? 'Starting ' + action + '...' : 'Reconnecting...';
}

async function _pollGlobalBatch() {
  if (!_globalBatchId) return;

  try {
    var res = await fetch(apiUrl('/queue/batch/' + _globalBatchId + '/status'));
    // Over the rate limit: skip this tick and keep the bar, the next tick asks again.
    if (res.status === 429) return;
    if (!res.ok) throw new Error('API error: ' + res.status);
    var data = await res.json();

    if (data.error) {
      _clearGlobalBatch();
      return;
    }

    var label = document.getElementById('global-batch-label');
    var progressBar = document.getElementById('global-batch-progress-bar');
    var progressText = document.getElementById('global-batch-progress-text');
    if (!progressBar) return;

    var pct = data.total > 0 ? Math.round((data.completed / data.total) * 100) : 0;
    progressBar.style.width = pct + '%';
    label.textContent = data.action.charAt(0).toUpperCase() + data.action.slice(1);

    if (data.status === 'running') {
      var running = data.results.filter(function(r) { return r.status === 'running'; });
      var runningIds = running.map(function(r) { return '#' + r.issue_id; }).join(', ');
      var runningText = runningIds ? ' ' + runningIds : '';
      progressText.textContent = data.completed + '/' + data.total + runningText;
    } else {
      if (_globalBatchPollInterval) {
        clearInterval(_globalBatchPollInterval);
        _globalBatchPollInterval = null;
      }

      var failed = data.failed || 0;
      var done = data.completed - failed;
      var actionLabel = data.action.charAt(0).toUpperCase() + data.action.slice(1);

      var summary = actionLabel + ': ' + done + '/' + data.total + ' succeeded';
      if (data.status === 'cancelled') summary += ' (cancelled)';
      progressText.textContent = done + ' done' + (failed > 0 ? ', ' + failed + ' failed' : '');

      progressBar.style.width = '100%';
      if (failed > 0) {
        progressBar.classList.remove('bg-accent');
        progressBar.classList.add('bg-accent-yellow');
      } else {
        progressBar.classList.remove('bg-accent');
        progressBar.classList.add('bg-accent-green');
      }

      showToast(summary, failed > 0 ? 'warning' : 'info');

      setTimeout(function() {
        _clearGlobalBatch();
      }, 3000);
    }
  } catch (e) {
    console.error('Failed to poll global batch:', e);
    _clearGlobalBatch();
  }
}

function cancelGlobalBatch() {
  if (!_globalBatchId) return;
  var id = _globalBatchId;
  _clearGlobalBatch();
  fetch(apiUrl('/queue/batch/' + id + '/cancel'), { method: 'POST' }).catch(function(e) {
    console.error('Failed to cancel batch:', e);
  });
}

function _clearGlobalBatch() {
  if (_globalBatchPollInterval) {
    clearInterval(_globalBatchPollInterval);
    _globalBatchPollInterval = null;
  }
  _globalBatchId = null;
  sessionStorage.removeItem(_batchStorageKey());

  var bar = document.getElementById('global-batch-bar');
  var progressBar = document.getElementById('global-batch-progress-bar');
  if (bar) bar.classList.add('hidden');
  if (progressBar) {
    progressBar.style.width = '0%';
    progressBar.classList.remove('bg-accent-green', 'bg-accent-yellow');
    progressBar.classList.add('bg-accent');
  }

  // Announce first, and run each page handler on its own, so one that throws cannot leave the batch-starting
  // controls disabled.
  _announceGlobalBatch();
  _globalBatchClearedHandlers.forEach(function(fn) {
    try {
      fn();
    } catch (e) {
      console.error('batch cleared handler failed', e);
    }
  });
}
