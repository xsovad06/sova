// The run's header, actions and live state: the one full render, the in-place patch, and the status channel,
// refresh backoff and waiting-run check that decide when to do which. All of that state is private here.

import { registerActions } from '../../components/actions.js';
import { _RUN_ID, _isLive, safeStepId } from './context.js';
import { loadRunChain } from './history.js';
import { loadResources } from './resources.js';
import { _insertStepRow, _syncStepRow, ensureOutputStream, renderStepList, scrollToStep } from './steps.js';

// Statuses the push stops listing but a run can leave under the same run id (a resume, an approval). The status
// channel is closed for them, so a slow REST check (_checkWaitingRun) notices the run going live again.
var _WAITING = ['paused', 'awaiting_approval'];
var _WAITING_POLL_MS = 10000;

var _RESTARTABLE = ['failed', 'interrupted', 'paused', 'stopped'];
// The run the Resume button resumes, set while the run is restartable (controls.js reads it through restartableRun()).
var _restartableRun = null;

export function restartableRun() {
  return _restartableRun;
}
var _runStatusChannel = null;
// The status the last full render or the last push carried, so a push only costs a refetch when it moved.
var _pushedStatus = null;
// The latest status_update run for this page and when it arrived, so a full re-render between pushes seeds the
// activity slot from it (advanced by the time since) instead of leaving it blank until the next push.
var _lastPushedRun = null;
var _lastPushedAt = 0;
var _pushedStep = null;
// A push lists only non-terminal runs, so this run's absence means "finished" only after it was listed once.
var _runSeenInPush = false;
var _runRefreshing = false;
// A refresh asked for while one is in flight runs once it lands: that fetch may predate the change.
var _runRefreshQueued = false;
var _runQueuedFromAbsence = false;
// A forced refresh (Mark as Failed) that was queued stays forced, even when the fetch in flight fails.
var _runQueuedForce = false;
var _waitingChecking = false;
// Bumped by every full render. A refresh that started before one is stale (the render is newer) and is dropped.
var _runRenderSeq = 0;
// Consecutive failed refreshes and the time before which a push does not start another (see _runRefreshBackoff()).
var _runRefreshFailures = 0;
var _runRefreshRetryAt = 0;
var _RUN_REFRESH_TOAST_AFTER = 3;
// Consecutive status_unavailable pushes: the socket stays open (so the stale watchdog never fires) while the
// server's status fetch keeps failing, so a sustained run of them must refresh over REST, as the Agents page does.
var _runUnavailableStreak = 0;
var _runUnavailableToasted = false;
var _RUN_UNAVAILABLE_THRESHOLD = 3;

export async function loadRunDetail() {
  var seq = _runRenderSeq;
  try {
    var data = await fetchAPI(apiUrl('/work/' + _RUN_ID));
    // A full render that landed while this fetched is newer than this result.
    if (seq !== _runRenderSeq) return;
    renderRunDetail(data.run, data.steps);
  } catch (e) {
    console.error('Failed to load run detail:', e);
  }
}

// Full render: the skeleton on load, and once more when the run reaches a terminal state (actions, error banner,
// confidence and resume chain only make sense then). Live updates go through patchRunHeader() instead.
function renderRunDetail(run, steps) {
  _runRenderSeq++;
  document.getElementById('detail-issue').innerHTML = issueOrPrLink(run.issue_number, run.pr_number);

  var colors = roleColor(run.role);
  var roleEl = document.getElementById('detail-role');
  var displayRole = formatRole(run.role, run.pipeline_variant);
  roleEl.innerHTML = '<span class="px-2 py-1 rounded text-base ' + colors.bg + ' ' + colors.text + '">' + escapeHtml(displayRole) + '</span>';

  _setRunStatusAndCost(run.status, run.total_cost_usd);
  _renderRunInfo(run, false);

  if (run.confidence_score !== null && run.confidence_score !== undefined) {
    var score = run.confidence_score;
    var scoreColor = score >= 80 ? 'text-accent-green' : (score >= 60 ? 'text-accent-yellow' : 'text-accent-red');
    var scoreEl = document.getElementById('detail-confidence');
    scoreEl.textContent = score + '/100';
    setColorClasses(scoreEl, scoreColor);
    var confidenceDetails = run.confidence_details || {};
    document.getElementById('detail-confidence-summary').textContent = confidenceDetails.summary || '';
    document.getElementById('confidence-section').classList.remove('hidden');
  }

  _renderPipelineBar(run, steps);

  var chainEl = document.getElementById('resume-chain');
  if (run.resumed_from_id) {
    var prefix = window.SOVA_PROJECT_SLUG ? '/p/' + window.SOVA_PROJECT_SLUG : '';
    chainEl.classList.remove('hidden');
    chainEl.innerHTML = '<div class="text-xs text-gray-500 flex items-center gap-2">' +
      '<span class="text-accent-purple">Resumed from</span>' +
      '<a href="' + prefix + '/work/' + run.resumed_from_id + '" class="text-accent hover:underline">Run #' + run.resumed_from_id + '</a>' +
    '</div>';
  }

  document.getElementById('actions-section').classList.remove('hidden');
  _applyActionButtons(run);

  // Run-level error banner
  if (run.error_message) {
    var banner = document.getElementById('run-error-banner');
    banner.classList.remove('hidden');
    document.getElementById('run-error-text').textContent = run.error_message;
    if (run.error_message.indexOf('sova commands update') !== -1) {
      document.getElementById('sync-commands-action').classList.remove('hidden');
    }
  }

  // Render step list
  renderStepList(steps, run);
  // Seed each row's change key so the first live patch (the onOpen resync) leaves unchanged rows, and the
  // output embed inside them, alone.
  steps.forEach(function(s) {
    var stepRow = document.getElementById('step-row-' + safeStepId(s.step_name));
    if (stepRow) stepRow._stepKey = JSON.stringify(s);
  });

  // Load resources
  loadResources();

  // Load run chain
  loadRunChain(run.issue_number, run.id);

  _pushedStatus = run.status;
  _pushedStep = run.current_step;
  if (_isLive(run.status)) {
    _startRunStatusChannel();
  } else {
    _stopRunStatusChannel();
  }
}

// The branch, PR and duration line. A live patch rebuilds it only when the branch or PR changed (a PR created
// mid-run), and keeps the duration the last push ticked into it rather than blanking it until the next push.
function _renderRunInfo(run, livePatch) {
  var infoEl = document.getElementById('run-info');
  var key = (run.branch_name || '') + '|' + (run.pr_number || '');
  if (livePatch && infoEl._infoKey === key) return;
  infoEl._infoKey = key;
  var durationEl = infoEl.querySelector('[data-field="duration"]');
  var duration = livePatch && durationEl ? durationEl.innerHTML : escapeHtml(run.duration_formatted || '');
  var activityEl = infoEl.querySelector('[data-field="activity"]');
  var activity = livePatch && activityEl ? activityEl.innerHTML : runActivityHtml(advanceRunStatus(_lastPushedRun, _lastPushedAt));
  var infoParts = [];
  if (run.branch_name) infoParts.push('Branch: <span class="text-gray-300">' + escapeHtml(run.branch_name) + '</span>');
  if (run.pr_number) infoParts.push('PR: ' + prLink(run.pr_number));
  // A live run always gets the duration slot, so _handleRunStatusMessage() has an element to tick into.
  if (duration || _isLive(run.status)) {
    infoParts.push('Duration: <span class="text-gray-300" data-field="duration">' + duration + '</span>');
  }
  // Time in step and last output, filled by _handleRunStatusMessage() from each push while the run is live.
  if (_isLive(run.status)) infoParts.push('<span data-field="activity">' + activity + '</span>');
  if (infoParts.length > 0) {
    infoEl.classList.remove('hidden');
    infoEl.innerHTML = infoParts.join('<span class="text-gray-700 mx-2">|</span>');
  } else {
    // Nothing to show (a triage run, an interrupted run with no end time): drop the live render's ticking slot.
    infoEl.innerHTML = '';
    infoEl.classList.add('hidden');
  }
}

function _setRunStatusAndCost(status, cost) {
  var statusEl = document.getElementById('detail-status');
  statusEl.textContent = status;
  setColorClasses(statusEl, statusColor(status));
  document.getElementById('detail-cost').textContent = '$' + parseFloat(cost || 0).toFixed(4);
}

function _renderPipelineBar(run, steps) {
  var html = renderStepPipeline(run.current_step, run.role, false, run.pipeline_variant, {interactive: true, stepData: steps});
  // The html is its own key: an identical bar is left alone, a changed one is rebuilt and re-wired.
  renderIfChanged(document.getElementById('pipeline-bar'), html, html, function(bar) { initInteractivePipeline(bar, scrollToStep); });
}

function _applyActionButtons(run) {
  var restartable = _RESTARTABLE.indexOf(run.status) !== -1;
  var resumeBtn = document.getElementById('btn-resume');
  resumeBtn.classList.toggle('hidden', !restartable);
  // Kept as values, not dataset strings: a dataset turns a null issue or role into the text "null".
  _restartableRun = restartable ? { issue: run.issue_number, role: run.role, id: run.id } : null;
  // mark_run_failed() refuses every terminal status (restartable ones included), so only a live run offers it.
  document.getElementById('btn-mark-failed').classList.toggle('hidden', !_isLive(run.status));
}

// Updates the header fields, the pipeline bar and the step rows already on the page, and adds a row for a step
// that started since. It never calls renderStepList(), which redraws the whole output pane. A page opened
// before the first step keeps its output in the fallback area, since a row inserted here carries no embed (#1052).
function patchRunHeader(run, steps) {
  _setRunStatusAndCost(run.status, run.total_cost_usd);
  _renderRunInfo(run, true);
  _applyActionButtons(run);
  _renderPipelineBar(run, steps);
  var prevRow = null;
  steps.forEach(function(s) {
    var row = document.getElementById('step-row-' + safeStepId(s.step_name));
    if (!row) {
      prevRow = _insertStepRow(s, prevRow);
      return;
    }
    prevRow = row;
    _syncStepRow(row, s);
  });
  // The stream learns a status change here, not only from a full render: a paused run that resumes restarts its
  // chain, and a polling fallback ends once the run is finished. A page with no pane attached has no stream to tell.
  ensureOutputStream(run);
}

// True while a push must not start a refresh: after n consecutive failures it waits min(2^n * 2s, 60s), so a
// persistent REST failure (a pruned run, a locked database) is not retried on every 2s push.
function _runRefreshBackoff() {
  return Date.now() < _runRefreshRetryAt;
}

// Refetches the run and patches it, or does the one full render when it is no longer live. fromAbsence marks a
// refresh that the run's absence from a push started, whose failure must leave that absence retryable. Every caller
// waits out the failure backoff (the socket open, the fallback poll, a tab return included), except force === true,
// which only a user action (Mark as Failed) passes. The channel callbacks pass no such flag.
async function _refreshRun(fromAbsence, force) {
  if (force !== true && _runRefreshBackoff()) return;
  if (_runRefreshing) {
    _runRefreshQueued = true;
    if (fromAbsence === true) _runQueuedFromAbsence = true;
    if (force === true) _runQueuedForce = true;
    return;
  }
  _runRefreshing = true;
  var seq = _runRenderSeq;
  var failed = false;
  try {
    var data = await fetchAPI(apiUrl('/work/' + _RUN_ID));
    _runRefreshFailures = 0;
    _runRefreshRetryAt = 0;
    // A terminal render that landed while this fetched (a Mark as Failed reload) is newer than this result, and
    // it stopped the channel: patching now would put the live state back on a finished page.
    if (seq === _runRenderSeq && _runStatusChannel) {
      if (!_isLive(data.run.status)) {
        renderRunDetail(data.run, data.steps);
      } else {
        patchRunHeader(data.run, data.steps);
      }
    }
  } catch (e) {
    console.error('Failed to refresh run detail:', e);
    failed = true;
    _runRefreshFailures++;
    _runRefreshRetryAt = Date.now() + Math.min(Math.pow(2, _runRefreshFailures) * 2000, 60000);
    if (_runRefreshFailures === _RUN_REFRESH_TOAST_AFTER) {
      showToast('Live updates for this run are failing. The page may be out of date.', 'error');
    }
    // Forget what the push carried, so the next push after the backoff retries instead of treating the lost patch
    // as applied. An absence that started this refresh stays pending only if the run was listed before it.
    _pushedStatus = null;
    _pushedStep = null;
    if (fromAbsence === true) _runSeenInPush = true;
  } finally {
    _runRefreshing = false;
  }
  if (_runRefreshQueued) {
    var queuedFromAbsence = _runQueuedFromAbsence;
    var queuedForce = _runQueuedForce;
    _runRefreshQueued = false;
    _runQueuedFromAbsence = false;
    _runQueuedForce = false;
    // Only a run still live needs it: the terminal render already fetched after the change and stopped the channel.
    // After a failed fetch an unforced one is dropped (the backoff would refuse it anyway), keeping a queued absence
    // retryable; a forced one (the user's Mark as Failed) still runs, since the backoff does not apply to it.
    if (!_runStatusChannel) return;
    if (failed && !queuedForce) {
      if (queuedFromAbsence) _runSeenInPush = true;
    } else {
      _refreshRun(queuedFromAbsence, queuedForce);
    }
  }
}

// A run parked in a waiting status is in no push, so this slow REST check is what notices it going live again (or
// ending). Any change of status is one full render, which restarts the status channel when the run is live.
async function _checkWaitingRun() {
  if (_WAITING.indexOf(_pushedStatus) === -1 || _waitingChecking || _runRefreshing) return;
  _waitingChecking = true;
  var seq = _runRenderSeq;
  try {
    var data = await fetchAPI(apiUrl('/work/' + _RUN_ID));
    if (seq === _runRenderSeq && data.run.status !== _pushedStatus) renderRunDetail(data.run, data.steps);
  } catch (e) {
    console.error('Failed to check the waiting run:', e);
  } finally {
    _waitingChecking = false;
  }
}

function _handleRunStatusMessage(msg) {
  // The one-shot exit event names the run outright; the absence check below covers runs the dashboard did not spawn.
  if (msg && msg.type === 'agent_finished' && Number(msg.run_id) === _RUN_ID) {
    _refreshRun();
    return;
  }
  if (msg && msg.type === 'status_unavailable') {
    // The producer's own fetch-failure signal. The socket stays open and keeps receiving these, so the stale
    // watchdog and the fallback poll never engage: after a few in a row, refresh over REST on each further one.
    _runUnavailableStreak++;
    if (_runUnavailableStreak >= _RUN_UNAVAILABLE_THRESHOLD) {
      if (!_runUnavailableToasted) {
        _runUnavailableToasted = true;
        showToast('Real-time run status unavailable: falling back to periodic refresh', 'warning');
      }
      if (!_runRefreshBackoff()) _refreshRun();
    }
    return;
  }
  if (!msg || msg.type !== 'status_update' || !Array.isArray(msg.runs)) return;
  // Only a status_update means the producer recovered, so an agent_finished mid-outage does not reset the streak.
  _runUnavailableStreak = 0;
  _runUnavailableToasted = false;
  // Compared as numbers: a run_id the server serializes as a string must not silently stop live updates.
  var run = msg.runs.find(function(r) { return Number(r.run_id) === _RUN_ID; });
  if (!run) {
    if (_runSeenInPush && !_runRefreshBackoff()) {
      _runSeenInPush = false;
      _refreshRun(true);
    }
    return;
  }
  _runSeenInPush = true;
  _lastPushedRun = run;
  _lastPushedAt = Date.now();
  document.getElementById('detail-cost').textContent = '$' + parseFloat(run.cost_usd || 0).toFixed(4);
  var durationEl = document.querySelector('#run-info [data-field="duration"]');
  if (durationEl) durationEl.innerHTML = run.elapsed_seconds != null ? liveElapsed(run.elapsed_seconds) : '';
  var activityEl = document.querySelector('#run-info [data-field="activity"]');
  if (activityEl) activityEl.innerHTML = runActivityHtml(run);
  if ((run.status !== _pushedStatus || run.current_step !== _pushedStep) && !_runRefreshBackoff()) {
    _pushedStatus = run.status;
    _pushedStep = run.current_step;
    _refreshRun();
  }
}

function _startRunStatusChannel() {
  if (_runStatusChannel) return;
  _runStatusChannel = createSovaStatusChannel({
    onMessage: _handleRunStatusMessage,
    // The run may have finished before the socket opened or while it was down, which no push narrates.
    onOpen: _refreshRun,
    onFallbackPoll: _refreshRun,
    pollIntervalMs: 5000
  });
}

function _stopRunStatusChannel() {
  if (!_runStatusChannel) return;
  _runStatusChannel.stop();
  _runStatusChannel = null;
}

async function markFailed() {
  var ok = await sovaConfirm('Mark this run as failed?', { confirmText: 'Mark Failed', confirmClass: 'danger' });
  if (!ok) return;
  try {
    var res = await fetch(apiUrl('/work/' + _RUN_ID + '/mark-failed'), {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({reason: 'Manually abandoned via dashboard'}),
    });
    if (!res.ok) {
      var err = await res.json().catch(function() { return null; });
      showToast('Error: ' + ((err && err.detail) || res.status), 'error');
      return;
    }
    // A run that finished before the click comes back as HTTP 200 with an error body, not a failed run.
    // An empty or non-JSON success body still means the mark went through, so the reload below always runs.
    var result = await res.json().catch(function() { return null; });
    if (result && result.error) showToast('Error: ' + result.error, 'error');
    // A live page reloads through the guarded refresh, so it never races the one a push started.
    if (_runStatusChannel) _refreshRun(false, true);
    else loadRunDetail();
  } catch (e) {
    showToast('Failed to mark run: ' + e.message, 'error');
  }
}

export function init() {
  if (_RUN_ID === null) throw new Error('#page-data has no integer runId');
  registerActions({ 'run-mark-failed': markFailed });

  // The output stream closes and reconciles itself on tab visibility (sovaOutputStream()).
  document.addEventListener('visibilitychange', function() {
    if (!document.hidden && _runStatusChannel) _refreshRun();
  });

  // Registered once: it does nothing unless the page shows a waiting run (see _checkWaitingRun()).
  visibilityAwarePoll(_checkWaitingRun, _WAITING_POLL_MS);

  loadRunDetail();
}
