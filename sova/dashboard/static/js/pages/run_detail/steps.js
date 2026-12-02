// The step list: one row per step, expandable, with the agent output pane on the step that failed or ran last, and
// the rows a live patch inserts or brings up to date. The output pane and its stream are private here.

import { actionAttrs, registerActions } from '../../components/actions.js';
import { safeStepId } from './context.js';

var _outputTargetStep = null;
// The agent output pane and its stream (core/output.js, shared with the Work page log viewer). The renderer keeps the lines, so
// renderStepList() can draw them into a rebuilt pane without reopening the stream (a paused or awaiting_approval
// run still streams: sovaOutputFinished() is the one "finished" rule). Both are created in init(), not at import, so a
// failure there is caught and named by initPageModules(). Every use checks they exist, so the step list, the run
// header, resources and history still render without an output pane.
var _outputRenderer = null;
var _outputStream = null;

// Step-row status colors, read by _stepRowHtml() so a patched row matches a rendered one.
function _stepStatusClasses(status) {
  if (status === 'done' || status === 'passed') return {dot: 'bg-accent-green', text: 'text-accent-green'};
  if (status === 'failed') return {dot: 'bg-accent-red', text: 'text-accent-red'};
  if (status === 'running' || status === 'in_progress') return {dot: 'bg-accent', text: 'text-accent'};
  if (status === 'gate_failed') return {dot: 'bg-accent-yellow', text: 'text-accent-yellow'};
  return {dot: 'bg-gray-500', text: 'text-gray-500'};
}

// The detached row element for a step, without the output embed.
function _stepRowElement(s) {
  var tpl = document.createElement('template');
  tpl.innerHTML = _stepRowHtml(s, false);
  return tpl.content.firstElementChild;
}

// Inserts the row of a step that started after the last render, right after the row before it. It never carries
// the output embed: the output stream stays on the row it was opened for until the terminal full render.
export function _insertStepRow(s, prevRow) {
  var list = document.getElementById('step-list');
  if (!list.querySelector('.sova-step-row')) {
    // The first step of a run that rendered with none: drop the "No steps recorded" placeholder.
    list.innerHTML = '';
    document.getElementById('step-list-controls').style.display = '';
  }
  var row = _stepRowElement(s);
  if (prevRow) prevRow.after(row);
  else list.insertBefore(row, list.firstChild);
  return row;
}

// Brings a step row already on the page up to date from fresh step data: the header (dot, duration, cost, status,
// error) and the body (metrics, output summary, gate result, error). The body is rebuilt in place, so its
// expanded state survives, and the agent output embed is left in place so the stream keeps writing to it and its
// scroll position survives.
// A row whose data has not changed is left alone, so the cost is one rebuild per step transition.
export function _syncStepRow(row, s) {
  var key = JSON.stringify(s);
  if (row._stepKey === key) return;
  row._stepKey = key;
  var fresh = _stepRowElement(s);
  var header = row.querySelector('.sova-step-row-header');
  var freshHeader = fresh.querySelector('.sova-step-row-header');
  if (header && freshHeader) header.replaceChildren(...freshHeader.childNodes);
  var body = row.querySelector('.sova-step-row-body');
  var freshBody = fresh.querySelector('.sova-step-row-body');
  if (!body || !freshBody) return;
  var embed = body.querySelector('#inline-output-content');
  var embedWrap = embed ? embed.parentNode : null;
  var inner = body.firstElementChild;
  var freshInner = freshBody.firstElementChild;
  if (embedWrap && inner && freshInner && embedWrap.parentNode === inner) {
    // Never detach the embed: a browser resets a removed element's scroll position, which would stop the
    // stick-to-bottom output from following the stream. Swap only the siblings around it.
    Array.from(inner.childNodes).forEach(function(node) { if (node !== embedWrap) node.remove(); });
    Array.from(freshInner.childNodes).forEach(function(node) { inner.insertBefore(node, embedWrap); });
    return;
  }
  body.replaceChildren(...freshBody.childNodes);
  if (embedWrap && body.firstElementChild) body.firstElementChild.appendChild(embedWrap);
}

// One step row: the header line and its collapsed body, with the agent output embed when isOutputTarget.
function _stepRowHtml(s, isOutputTarget) {
  var statusClasses = _stepStatusClasses(s.status);
  var dotCls = statusClasses.dot;
  var statusCls = statusClasses.text;
  var label = stepShortLabel(s.step_name);
  var dur = s.duration_formatted || formatDuration(s.duration_ms) || '--';
  var cost = s.cost_usd != null ? '$' + parseFloat(s.cost_usd).toFixed(4) : '--';

  // Header row
  var sid = safeStepId(s.step_name);
  var row = '<div class="sova-step-row" id="step-row-' + sid + '">' +
    '<button type="button" class="sova-step-row-header"' + actionAttrs('toggle-step', [s.step_name]) + '>' +
      '<span class="w-2 h-2 rounded-full flex-shrink-0 ' + dotCls + '"></span>' +
      '<span class="text-sm font-medium w-40 text-left truncate">' + escapeHtml(label) + '</span>' +
      '<span class="text-xs text-gray-500 w-20">' + escapeHtml(dur) + '</span>' +
      '<span class="text-xs text-accent-green w-20">' + escapeHtml(cost) + '</span>' +
      '<span class="text-xs font-medium ' + statusCls + ' w-16">' + escapeHtml(s.status) + '</span>' +
      (s.error_message ? '<span class="text-xs text-accent-red ml-auto truncate max-w-[200px]">' + escapeHtml(s.error_message) + '</span>' : '') +
      '<svg class="sova-step-chevron w-4 h-4 text-gray-600 ml-auto" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M6 9l6 6 6-6"/></svg>' +
    '</button>';

  // Body (hidden by default)
  row += '<div class="sova-step-row-body">' +
    '<div class="px-4 py-3">';

  // Metrics row
  var metrics = [];
  if (s.duration_formatted || s.duration_ms) metrics.push('<span class="text-gray-500">Duration:</span> <span class="text-gray-300">' + escapeHtml(dur) + '</span>');
  if (s.cost_usd != null) metrics.push('<span class="text-gray-500">Cost:</span> <span class="text-accent-green">' + escapeHtml(cost) + '</span>');
  if (s.retry_count > 0) metrics.push('<span class="text-gray-500">Retries:</span> <span class="text-accent-yellow">' + s.retry_count + '</span>');
  if (metrics.length > 0) row += '<div class="flex flex-wrap gap-x-4 gap-y-1 text-xs mb-3">' + metrics.join('') + '</div>';

  // Output summary
  if (s.output_summary) {
    row += '<div class="text-xs text-gray-400 bg-surface-hover rounded p-2 max-h-32 overflow-y-auto whitespace-pre-wrap mb-2">' + escapeHtml(s.output_summary) + '</div>';
  }

  // Gate check result
  if (s.gate_check_result) {
    var gateText;
    try { gateText = typeof s.gate_check_result === 'string' ? s.gate_check_result : JSON.stringify(s.gate_check_result); }
    catch (e) { gateText = String(s.gate_check_result); }
    row += '<div class="text-xs text-accent-yellow bg-accent-yellow/5 rounded p-2 max-h-24 overflow-y-auto mb-2"><span class="text-gray-500">Gate:</span> ' + escapeHtml(gateText) + '</div>';
  }

  // Error message
  if (s.error_message) {
    row += '<div class="text-xs text-accent-red bg-accent-red/5 rounded p-2 max-h-24 overflow-y-auto mb-2">' + escapeHtml(s.error_message) + '</div>';
    if (s.error_message.indexOf('sova commands update') !== -1) {
      row += '<div class="mt-2 flex items-center gap-3">' + sovaBtn('Sync Commands', {variant: 'primary', attrs: {'data-action': 'sync-commands'}}) + '<span class="text-xs text-gray-500 sync-commands-status"></span></div>';
    }
  }

  // Raw output embed (only on target step)
  if (isOutputTarget) {
    row += '<div class="mt-3 border-t border-gray-700/30 pt-3">' +
      '<div class="text-xs text-gray-500 uppercase mb-2">Agent Output</div>' +
      '<div class="font-mono text-xs text-gray-300 max-h-[400px] overflow-y-auto whitespace-pre-wrap bg-[var(--color-surface)] rounded p-3" id="inline-output-content">Loading...</div>' +
    '</div>';
  }

  row += '</div></div></div>';
  return row;
}

// Draws the run's output into the pane just rendered and makes sure its stream is running: the same run keeps the
// stream it has, so a rebuilt DOM never reopens it or loses the lines already read.
// A rebuilt step list brings a fresh empty pane, so the pane the reader has been folding and scrolling is moved into
// its place instead of redrawing every held line into the new one (a redraw would lose the open folds). A browser
// drops an element's scroll offset when it leaves the document, so renderStepList() reads the offset before it
// rebuilds the list and _showOutput() puts it back (the bottom for a reader following the tail). A restart of a run keeps its run id: ensure() moves the stream from finished back to live.
// Agent text is drawn as preformatted rows, not as rendered markdown: headings, lists and code fences show as the
// agent wrote them, and padded columns survive.
var _outputPane = null;
var _outputPaneRun = null;

var _OUTPUT_TAIL_SLACK = 80;

// Where the reader of the attached pane is: the offset, and whether they follow the tail. Null when no pane is attached.
function _outputScrollState() {
  var p = _outputPane;
  if (!p || !p.isConnected) return null;
  return { top: p.scrollTop, tail: (p.scrollHeight - p.scrollTop - p.clientHeight) < _OUTPUT_TAIL_SLACK };
}

function _showOutput(run, targetId, scrollState) {
  var pane = document.getElementById(targetId);
  if (pane && _outputPane && _outputPane !== pane && !_outputPane.isConnected &&
      _outputPane.id === targetId && _outputPaneRun === run.id) {
    pane.replaceWith(_outputPane);
    pane = _outputPane;
    if (scrollState) pane.scrollTop = scrollState.tail ? pane.scrollHeight : scrollState.top;
  }
  _outputPane = pane;
  _outputPaneRun = run.id;
  if (!_outputStream) return;
  _outputRenderer.setTarget(pane);
  _outputStream.ensure(run.id, run.status);
}

export function renderStepList(steps, run) {
  if (steps.length === 0) {
    document.getElementById('step-list').innerHTML = emptyStateHtml('No steps recorded');
    // Show fallback output area
    var fallback = document.getElementById('run-output-fallback');
    fallback.classList.remove('hidden');
    _outputTargetStep = null;
    _showOutput(run, 'fallback-output-content');
    return;
  }

  document.getElementById('step-list-controls').style.display = '';
  var scrollState = _outputScrollState();

  // Determine which step gets the raw output
  _outputTargetStep = null;
  for (var i = steps.length - 1; i >= 0; i--) {
    if (steps[i].status === 'failed') { _outputTargetStep = steps[i].step_name; break; }
  }
  if (!_outputTargetStep) {
    for (var j = steps.length - 1; j >= 0; j--) {
      var st = steps[j].status;
      if (st && st !== 'pending' && st !== 'skipped') { _outputTargetStep = steps[j].step_name; break; }
    }
  }

  var html = steps.map(function(s) {
    return _stepRowHtml(s, s.step_name === _outputTargetStep);
  }).join('');

  document.getElementById('step-list').innerHTML = html;

  // Auto-expand the output target step (and failed steps)
  if (_outputTargetStep) {
    toggleStep(_outputTargetStep);
  }

  if (_outputTargetStep) {
    _showOutput(run, 'inline-output-content', scrollState);
  } else {
    _outputPane = null;
    _outputPaneRun = null;
    if (!_outputStream) return;
    _outputRenderer.setTarget(null);
    _outputStream.stop();
    _outputRenderer.clear();
  }
}

function toggleStep(stepName) {
  var row = document.getElementById('step-row-' + safeStepId(stepName));
  if (!row) return;
  var body = row.querySelector('.sova-step-row-body');
  if (!body) return;
  if (row.classList.contains('sova-step-expanded')) {
    body.style.maxHeight = body.scrollHeight + 'px';
    requestAnimationFrame(function() { body.style.maxHeight = '0'; });
    row.classList.remove('sova-step-expanded');
  } else {
    row.classList.add('sova-step-expanded');
    body.style.maxHeight = body.scrollHeight + 'px';
    body.addEventListener('transitionend', function handler() {
      body.removeEventListener('transitionend', handler);
      if (row.classList.contains('sova-step-expanded')) body.style.maxHeight = 'none';
    });
  }
}

function expandAllSteps() {
  document.querySelectorAll('.sova-step-row:not(.sova-step-expanded)').forEach(function(row) {
    var body = row.querySelector('.sova-step-row-body');
    if (!body) return;
    row.classList.add('sova-step-expanded');
    body.style.maxHeight = body.scrollHeight + 'px';
    body.addEventListener('transitionend', function handler() {
      body.removeEventListener('transitionend', handler);
      if (row.classList.contains('sova-step-expanded')) body.style.maxHeight = 'none';
    });
  });
}

function collapseAllSteps() {
  document.querySelectorAll('.sova-step-row.sova-step-expanded').forEach(function(row) {
    var body = row.querySelector('.sova-step-row-body');
    if (!body) return;
    body.style.maxHeight = body.scrollHeight + 'px';
    requestAnimationFrame(function() { body.style.maxHeight = '0'; });
    row.classList.remove('sova-step-expanded');
  });
}

export function scrollToStep(stepName) {
  var row = document.getElementById('step-row-' + safeStepId(stepName));
  if (!row) return;
  if (!row.classList.contains('sova-step-expanded')) {
    toggleStep(stepName);
  }
  row.scrollIntoView({behavior: 'smooth', block: 'center'});
  row.classList.add('sova-step-highlight');
  setTimeout(function() { row.classList.remove('sova-step-highlight'); }, 1500);
}

// Tells the attached pane's stream the run's status (see patchRunHeader()); a page with no pane has no stream.
export function ensureOutputStream(run) {
  if (_outputPane !== null && _outputStream) _outputStream.ensure(run.id, run.status);
}

export function init() {
  registerActions({
    'toggle-step': function(el, e, stepName) { toggleStep(stepName); },
    'steps-expand-all': expandAllSteps,
    'steps-collapse-all': collapseAllSteps,
  });
  // The uses check _outputStream, which is set last: a renderer without its stream is never attached to a pane.
  _outputRenderer = sovaOutputRenderer();
  _outputStream = sovaOutputStream(_outputRenderer);
}
