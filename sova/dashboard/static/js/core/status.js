/* Run status colours and badges, the step label table, and the ticking elapsed timers.

   Exports: STATUS_COLORS, STATUS_BADGE_CLASSES, statusBadge, statusColor, statusDot, renderStatusBadge, STEP_LABELS,
   stepShortLabel, stepRunningLabel, sovaOutputFinished, liveElapsed, runActivityHtml, runActivityFacts,
   advanceRunStatus, tickElapsedTimers, startElapsedTicker
   Read by other code: _STATUS_TERMINAL (output.js, run_detail.html, agents/live-status.js) */

var _WAITING_COLOR = { dot: 'bg-accent-peach', text: 'text-accent-peach', bg: 'bg-accent-peach/20' };

var STATUS_COLORS = {
  pending:           { dot: 'bg-gray-500',        text: 'text-gray-400',         bg: 'bg-gray-500/20' },
  assessing:         { dot: 'bg-accent-green',    text: 'text-accent-green',     bg: 'bg-accent-green/20' },
  researched:        { dot: 'bg-accent-green',    text: 'text-accent-green',     bg: 'bg-accent-green/20' },
  in_progress:       { dot: 'bg-accent-green',    text: 'text-accent-green',     bg: 'bg-accent-green/20' },
  developing:        { dot: 'bg-accent-green',    text: 'text-accent-green',     bg: 'bg-accent-green/20' },
  simplifying:       { dot: 'bg-accent-green',    text: 'text-accent-green',     bg: 'bg-accent-green/20' },
  reviewing:         { dot: 'bg-accent-green',    text: 'text-accent-green',     bg: 'bg-accent-green/20' },
  committing:        { dot: 'bg-accent-green',    text: 'text-accent-green',     bg: 'bg-accent-green/20' },
  addressing_review: { dot: 'bg-accent-green',    text: 'text-accent-green',     bg: 'bg-accent-green/20' },
  pushing:           { dot: 'bg-accent-green',    text: 'text-accent-green',     bg: 'bg-accent-green/20' },
  pr_created:        { dot: 'bg-accent-green',    text: 'text-accent-green',     bg: 'bg-accent-green/20' },
  ci_monitoring:     _WAITING_COLOR,
  automated_review:  _WAITING_COLOR,
  awaiting_approval: _WAITING_COLOR,
  done:              { dot: 'bg-accent',          text: 'text-accent',           bg: 'bg-accent/20' },
  failed:            { dot: 'bg-accent-red',      text: 'text-accent-red',       bg: 'bg-accent-red/20' },
  rejected:          { dot: 'bg-accent-red',      text: 'text-accent-red',       bg: 'bg-accent-red/20' },
  paused:            { dot: 'bg-accent-purple',   text: 'text-accent-purple',    bg: 'bg-accent-purple/20' },
  interrupted:       { dot: 'bg-accent-red',      text: 'text-accent-red',       bg: 'bg-accent-red/20' },
  stopped:           { dot: 'bg-accent-purple',   text: 'text-accent-purple',    bg: 'bg-accent-purple/20' },
  running:           { dot: 'bg-accent-green',    text: 'text-accent-green',     bg: 'bg-accent-green/20' },
};

var _STATUS_TERMINAL = { done: 1, failed: 1, rejected: 1, interrupted: 1, paused: 1, awaiting_approval: 1, stopped: 1 };

// A run whose output is complete, so reading it from line 0 shows everything: TASK_RUN_TERMINAL (sova/core/state.py,
// which _STATUS_TERMINAL copies) minus paused and awaiting_approval, the two states a run resumes from, which can
// still write and so keep streaming. The Work page log viewer and the run page both decide "finished" here.
function sovaOutputFinished(status) {
  return Object.prototype.hasOwnProperty.call(_STATUS_TERMINAL, status) && status !== 'paused' && status !== 'awaiting_approval';
}
var _STUCK_THRESHOLD_S = 300;

// One entry per pipeline step, the only step label table: `short` names the step's segment of the step pipeline bar
// and its row on the run page, `running` the step in a run's status badge ("Running: Developing").
var STEP_LABELS = {
  sync:                        { short: 'Sync',        running: 'Syncing' },
  assess:                      { short: 'Assess',      running: 'Assessing' },
  create_worktree:             { short: 'Worktree',    running: 'Creating worktree' },
  capture_baseline:            { short: 'Baseline',    running: 'Capturing baseline' },
  develop:                     { short: 'Develop',     running: 'Developing' },
  simplify:                    { short: 'Simplify',    running: 'Simplifying' },
  self_review:                 { short: 'Review',      running: 'Self-reviewing' },
  commit:                      { short: 'Commit',      running: 'Committing' },
  validate:                    { short: 'Validate',    running: 'Validating' },
  push:                        { short: 'Push',        running: 'Pushing' },
  create_pr:                   { short: 'PR',          running: 'Creating PR' },
  wait_for_external_reviews:   { short: 'Ext Reviews', running: 'Reviews' },
  address_external_findings:   { short: 'Address Ext', running: 'Addressing findings' },
  monitor_ci:                  { short: 'CI',          running: 'CI checks' },
  address_sonarcloud_findings: { short: 'Sonar',       running: 'SonarCloud findings' },
  confidence_score:            { short: 'Confidence',  running: 'Scoring confidence' },
  extract_memory:              { short: 'Memory',      running: 'Extracting memory' },
  handoff_to_reviewer:         { short: 'Handoff',     running: 'Handoff' },
  rebase:                      { short: 'Rebase',      running: 'Rebasing' },
  address_review:              { short: 'Address',     running: 'Addressing review' },
  resolve_external_reviews:    { short: 'Resolve',     running: 'Resolving reviews' },
  resolve_review_threads:      { short: 'Threads',     running: 'Resolving threads' },
  refresh_pr_body:             { short: 'PR Body',     running: 'Refreshing PR body' },
  handoff_to_user:             { short: 'Handoff',     running: 'Handoff' },
  fetch_task:                  { short: 'Fetch',       running: 'Fetching task' },
  research:                    { short: 'Research',    running: 'Researching' },
  spec:                        { short: 'Spec',        running: 'Writing spec' },
  ensure_worktree:             { short: 'Worktree',    running: 'Ensuring worktree' },
  rearrange_commits:           { short: 'Rearrange' },
  scan_project:                { short: 'Scan',        running: 'Scanning project' },
  generate_tasks:              { short: 'Generate',    running: 'Generating tasks' },
  validate_tasks:              { short: 'Validate',    running: 'Validating tasks' },
};

// A step's short label; a step not in STEP_LABELS shows its name.
function stepShortLabel(step) {
  return (Object.prototype.hasOwnProperty.call(STEP_LABELS, step) && STEP_LABELS[step].short) || step;
}

// A step's status badge label; a step with no running form shows its name with spaces and a capital first letter.
function stepRunningLabel(step) {
  if (Object.prototype.hasOwnProperty.call(STEP_LABELS, step) && STEP_LABELS[step].running) {
    return STEP_LABELS[step].running;
  }
  var raw = step.replace(/_/g, ' ');
  return raw.charAt(0).toUpperCase() + raw.slice(1);
}

var _WAITING_STEPS = {
  monitor_ci: 1,
  wait_for_external_reviews: 1,
  handoff_to_reviewer: 1,
  handoff_to_user: 1,
};

var STATUS_BADGE_CLASSES = {
  done:    'bg-accent-green/15 text-accent-green',
  error:   'bg-accent-red/15 text-accent-red',
  running: 'bg-accent/15 text-accent',
};

// Run/status pill as an HTML string. Pass a classMap to override the default done/error/running colors;
// an unmapped status renders neutral gray, with its text escaped either way.
function statusBadge(status, classMap) {
  var map = classMap || STATUS_BADGE_CLASSES;
  var cls = Object.prototype.hasOwnProperty.call(map, status) ? map[status] : 'bg-gray-700/30 text-gray-400';
  return '<span class="text-xs px-2 py-0.5 rounded ' + cls + '">' + escapeHtml(status) + '</span>';
}

function statusColor(status) {
  return (STATUS_COLORS[status] || STATUS_COLORS.pending).text;
}

function statusDot(status) {
  var c = STATUS_COLORS[status] || STATUS_COLORS.pending;
  var isActive = !_STATUS_TERMINAL[status];
  return c.dot + (isActive ? ' animate-pulse' : '');
}

function _isStepLessRunning(status, currentStep, role) {
  return !!role && status === 'running' && (!currentStep || currentStep === 'agent');
}

function _computeBadgeLabel(status, currentStep, role, pipelineVariant, elapsedSeconds) {
  if (_STATUS_TERMINAL[status]) {
    var label = status.replace(/_/g, ' ');
    return label.charAt(0).toUpperCase() + label.slice(1);
  }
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
  if (_STATUS_TERMINAL[status]) return STATUS_COLORS[status] || STATUS_COLORS.pending;
  if (currentStep && _WAITING_STEPS[currentStep]) {
    return _WAITING_COLOR;
  }
  return STATUS_COLORS[status] || STATUS_COLORS.pending;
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
