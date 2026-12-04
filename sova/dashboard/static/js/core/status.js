/* Run status colours and badges and step labels (from the display registry), and the ticking elapsed timers.

   Exports: runStatusColors, runStatusLabel, statusBadge, statusColor, statusDot,
   renderStatusBadge, stepShortLabel, stepRunningLabel, sovaOutputFinished, liveElapsed,
   runActivityHtml, runActivityFacts, advanceRunStatus, tickElapsedTimers, startElapsedTicker
   Read by other code: _STATUS_TERMINAL (output.js, run_detail.html, agents/live-status.js) */

// A run status's colour forms and its label, from the display registry (SOVA_DISPLAY.run_statuses). An unregistered
// status is gray, as pending is, and its label is the status with spaces and a capital first letter.
function runStatusColors(status) {
  return tokenClasses(displayEntry('run_statuses', status).color);
}

function runStatusLabel(status) {
  var row = displayRow('run_statuses', status);
  return row ? row.label : _humanizeName(status);
}

// A status or step name with spaces for underscores and a capital first letter ("awaiting_approval" reads
// "Awaiting approval"): the label of a value the registry has none for.
function _humanizeName(name) {
  var raw = String(name == null ? '' : name).replace(/_/g, ' ');
  return raw.charAt(0).toUpperCase() + raw.slice(1);
}

// A run waiting on a step outside it (CI, external reviews, a handoff) takes the registry's own waiting entry
// (SOVA_DISPLAY.run_statuses.waiting), so recolouring one run status leaves the waiting steps alone.
function _waitingColors() {
  return runStatusColors('waiting');
}

var _STATUS_TERMINAL = { done: 1, failed: 1, rejected: 1, interrupted: 1, paused: 1, awaiting_approval: 1, stopped: 1 };

// A run whose output is complete, so reading it from line 0 shows everything: TASK_RUN_TERMINAL (sova/core/state.py,
// which _STATUS_TERMINAL copies) minus paused and awaiting_approval, the two states a run resumes from, which can
// still write and so keep streaming. The Work page log viewer and the run page both decide "finished" here.
function sovaOutputFinished(status) {
  return Object.prototype.hasOwnProperty.call(_STATUS_TERMINAL, status) && status !== 'paused' && status !== 'awaiting_approval';
}
var _STUCK_THRESHOLD_S = 300;

// A step's short label (its segment of the step bar, its row on the run page), from the display registry
// (SOVA_DISPLAY.steps); a step without an entry shows its name.
function stepShortLabel(step) {
  return displayEntry('steps', step).label;
}

// A step's status badge label ("Running: Developing"); a step with no running form shows its name with spaces and a
// capital first letter.
function stepRunningLabel(step) {
  var row = displayRow('steps', step);
  return row && row.running ? row.running : _humanizeName(step);
}

var _WAITING_STEPS = {
  monitor_ci: 1,
  wait_for_external_reviews: 1,
  handoff_to_reviewer: 1,
  handoff_to_user: 1,
};

// A run's status as a pill: the registry's label and badge colour (SOVA_DISPLAY.run_statuses), the colour the agent
// cards and the run page show; an unregistered status shows itself in gray. The label is escaped either way.
function statusBadge(status) {
  return '<span class="text-xs px-2 py-0.5 rounded ' + runStatusColors(status).badge + '">' +
    escapeHtml(runStatusLabel(status)) + '</span>';
}

function statusColor(status) {
  return runStatusColors(status).text;
}

function statusDot(status) {
  var c = runStatusColors(status);
  var isActive = !_STATUS_TERMINAL[status];
  return c.dot + (isActive ? ' animate-pulse' : '');
}

function _isStepLessRunning(status, currentStep, role) {
  return !!role && status === 'running' && (!currentStep || currentStep === 'agent');
}

function _computeBadgeLabel(status, currentStep, role, pipelineVariant, elapsedSeconds) {
  if (_STATUS_TERMINAL[status]) return runStatusLabel(status);
  if (!currentStep || currentStep === 'agent') {
    // A run with output but no pipeline steps (a command or custom role) never reports a step: name the action
    // (renderStatusBadge adds the ticking elapsed time) rather than showing "Starting..." for its whole life.
    // Only a running run has started producing output: a pending or queued one has not, so it keeps "Starting...".
    if (!_isStepLessRunning(status, currentStep, role)) return 'Starting...';
    return formatRole(role, pipelineVariant);
  }
  var stepLabel = stepRunningLabel(currentStep);
  var prefix = _WAITING_STEPS[currentStep] ? 'Waiting: ' : 'Running: ';
  return prefix + stepLabel;
}

function _getBadgeColors(status, currentStep) {
  if (!_STATUS_TERMINAL[status] && currentStep && _WAITING_STEPS[currentStep]) return _waitingColors();
  return runStatusColors(status);
}

function renderStatusBadge(status, currentStep, stepIndex, totalSteps, elapsedSeconds, aggregatedLabel, role, pipelineVariant) {
  var colors = _getBadgeColors(status, currentStep);
  var isTerminal = !!_STATUS_TERMINAL[status];
  var isStuck = !isTerminal && elapsedSeconds != null && elapsedSeconds > _STUCK_THRESHOLD_S;
  var stuckClass = isStuck ? ' sova-status-stuck' : '';
  var pulseClass = isTerminal ? '' : ' animate-pulse';

  var label = escapeHtml(aggregatedLabel || _computeBadgeLabel(status, currentStep, role, pipelineVariant, elapsedSeconds));
  // A step-less run's label never changes, so its elapsed time is a ticking span (outside the escaped label), not
  // text frozen at the value of the render.
  if (!aggregatedLabel && elapsedSeconds != null && _isStepLessRunning(status, currentStep, role)) {
    label += ' ' + liveElapsed(elapsedSeconds);
  }

  return '<span class="sova-status-badge ' + colors.bg + ' ' + colors.text + stuckClass + '">' +
    '<span class="sova-status-dot ' + colors.dot + pulseClass + '"></span>' +
    '<span>' + label + '</span>' +
  '</span>';
}

var _elapsedTickerStarted = false;

/* A timer that counts up from elapsedSeconds ago. */
function liveElapsed(elapsedSeconds) {
  if (elapsedSeconds == null) return formatElapsed(0);
  startElapsedTicker();
  var startTs = Date.now() - (elapsedSeconds * 1000);
  return '<span class="sova-status-elapsed" data-start="' + startTs + '">' + formatElapsed(elapsedSeconds) + '</span>';
}

/* How long a running agent has been in its current step and since its last output line, from a status_update
   run, as ticking timers (empty when the run is unknown). Only the facts are shown, with no judgment of them: a
   develop step routinely runs for twenty minutes, and a single long command can print nothing for minutes. Time in
   step shows only when it is a real step time (time_in_step_known); the last-output segment is omitted until the run
   has a stored output line. */
function runActivityHtml(run) {
  if (!run) return '';
  var parts = [];
  if (run.time_in_step_known && run.time_in_step_ms != null) {
    parts.push('<span>' + liveElapsed(Math.round(run.time_in_step_ms / 1000)) + ' in step</span>');
  }
  if (run.last_output_age_seconds != null) {
    parts.push('<span>last output ' + liveElapsed(run.last_output_age_seconds) + ' ago</span>');
  }
  return parts.join('<span class="text-gray-600 mx-1">·</span>');
}

/* The same two facts as [label, valueHtml] pairs, for a layout that gives each timer its own fixed place (the Work
   board's running card): a sentence changes width with every tick and re-wraps, a label and a value do not. */
function runActivityFacts(run) {
  if (!run) return [];
  var facts = [];
  if (run.time_in_step_known && run.time_in_step_ms != null) {
    facts.push(['In step', liveElapsed(Math.round(run.time_in_step_ms / 1000))]);
  }
  if (run.last_output_age_seconds != null) {
    // No " ago" suffix: label and timer fit the narrowest card (an 11rem column) on one line, so it never truncates.
    facts.push(['Since output', liveElapsed(run.last_output_age_seconds)]);
  }
  return facts;
}

/* A pushed status_update run with its time in step and last output age advanced by the time since receivedAt (a
   Date.now() value), so a redraw or a fallback reload between pushes keeps the timers running instead of restarting
   them from the pushed values. Returns run itself when nothing has elapsed or run is unknown. */
function advanceRunStatus(run, receivedAt) {
  if (!run) return run;
  var elapsedMs = Date.now() - (receivedAt || Date.now());
  if (elapsedMs <= 0) return run;
  var advanced = Object.assign({}, run);
  if (advanced.time_in_step_ms != null) advanced.time_in_step_ms += elapsedMs;
  if (advanced.last_output_age_seconds != null) advanced.last_output_age_seconds += Math.round(elapsedMs / 1000);
  return advanced;
}

/* Shared 1s tick that keeps every .sova-status-elapsed timer on the page current. liveElapsed() starts it, so every
   page that renders a timer gets it without starting a second ticker. */
function tickElapsedTimers() {
  var els = document.querySelectorAll('.sova-status-elapsed');
  if (els.length === 0) return;
  var now = Date.now();
  els.forEach(function(el) {
    var start = parseInt(el.getAttribute('data-start'), 10);
    if (!start) return;
    var secs = Math.max(0, Math.round((now - start) / 1000));
    el.textContent = formatElapsed(secs);
  });
}

/* Registered the first time a page renders a timer (not at load), so a page without one runs no 1s query, and
   once, so every later liveElapsed() call shares the one ticker. */
function startElapsedTicker() {
  if (_elapsedTickerStarted) return;
  _elapsedTickerStarted = true;
  visibilityAwarePoll(tickElapsedTimers, 1000);
}
