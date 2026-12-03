// The spec page's rendering: the metadata cards, the status badge, the code drift warning, the open questions and
// the spec itself (markdown, with mermaid diagrams drawn in place).

var _specData = null;

export function getSpecData() {
  return _specData;
}

function complexityColor(c) {
  switch (c) {
    case 'trivial': return 'text-gray-400';
    case 'simple': return 'text-accent-green';
    case 'moderate': return 'text-accent-yellow';
    case 'complex': return 'text-accent-red';
    default: return 'text-gray-400';
  }
}

function applySpecStatusBadge(status) {
  var el = document.getElementById('spec-status-badge');
  var token = {draft: 'yellow', approved: 'green', rejected: 'red'}[status] || 'gray';
  setColorClasses(el, stateBadgeClasses(token));
  el.textContent = status;
}

function renderMermaidBlocks(containerId) {
  var container = document.getElementById(containerId);
  if (!container) return;
  container.querySelectorAll('pre code.language-mermaid').forEach(function(el) {
    var pre = el.parentElement;
    var div = document.createElement('div');
    div.className = 'mermaid';
    div.textContent = el.textContent;
    pre.replaceWith(div);
  });
  if (window.mermaid) {
    try {
      // run() returns a promise, so a malformed diagram rejects rather than throws: catch both.
      Promise.resolve(mermaid.run({ querySelector: '#' + containerId + ' .mermaid' })).catch(function() { /* ignore */ });
    } catch (e) { /* ignore */ }
  }
}

function renderQuestions(questions) {
  var section = document.getElementById('questions-section');
  var list = document.getElementById('questions-list');

  if (!questions || questions.length === 0) {
    section.classList.add('hidden');
    return;
  }

  section.classList.remove('hidden');
  var html = '';
  for (var i = 0; i < questions.length; i++) {
    var q = questions[i];
    var answerRows = Math.min(12, Math.max(2, (q.answer || '').split('\n').length));
    html += '<div class="bg-surface rounded-lg p-4 border border-gray-700/50">';
    html += '<p class="text-sm text-gray-200 mb-2 font-medium spec-question-text">' + renderMarkdownInline(q.text) + '</p>';
    html += '<textarea id="answer-' + q.id + '" rows="' + answerRows + '" placeholder="Enter your answer..." class="w-full bg-surface-card border border-gray-600 rounded px-3 py-2 text-sm text-gray-200 placeholder-gray-500 focus:border-accent focus:outline-none resize-y">' + escapeHtml(q.answer || '') + '</textarea>';
    html += '</div>';
  }
  list.innerHTML = html;
}

var DRIFT_FILES_SHOWN = 10;

function renderDrift(drift) {
  var section = document.getElementById('drift-section');
  var files = (drift && drift.status === 'drifted' && drift.files) || [];
  if (files.length === 0) {
    section.classList.add('hidden');
    return;
  }
  var html = '';
  for (var i = 0; i < Math.min(files.length, DRIFT_FILES_SHOWN); i++) {
    html += '<li>' + escapeHtml(files[i]) + '</li>';
  }
  if (files.length > DRIFT_FILES_SHOWN) {
    html += '<li class="text-gray-500">and ' + (files.length - DRIFT_FILES_SHOWN) + ' more</li>';
  }
  document.getElementById('drift-files').innerHTML = html;
  section.classList.remove('hidden');
}

export function renderSpec(data) {
  _specData = data;

  // Metadata
  document.getElementById('meta-status').textContent = data.status || 'draft';
  setColorClasses(document.getElementById('meta-status'), '');

  var complexEl = document.getElementById('meta-complexity');
  complexEl.textContent = data.complexity || 'unknown';
  setColorClasses(complexEl, complexityColor(data.complexity));

  var qCount = (data.open_questions || []).length;
  var qEl = document.getElementById('meta-questions');
  qEl.textContent = qCount > 0 ? qCount : 'None';
  setColorClasses(qEl, qCount > 0 ? 'text-accent-yellow' : 'text-accent-green');

  document.getElementById('meta-created').textContent = data.created || '--';

  applySpecStatusBadge(data.status);

  renderDrift(data.drift);

  // Questions
  renderQuestions(data.open_questions);

  // Content
  document.getElementById('spec-content').innerHTML = renderMarkdown(data.raw_content || '');
  renderMermaidBlocks('spec-content');

  // Show actions only for draft specs
  var actionsEl = document.getElementById('spec-actions');
  if (data.status === 'draft') {
    actionsEl.classList.remove('hidden');
  } else {
    actionsEl.classList.add('hidden');
  }
}

export function init() {
  if (window.mermaid) {
    var _c = function(v, fb) { return getComputedStyle(document.documentElement).getPropertyValue(v).trim() || fb; };
    mermaid.initialize({
      startOnLoad: false,
      theme: 'dark',
      themeVariables: {
        darkMode: true,
        background: 'transparent',
        primaryColor: _c('--ctp-surface0', '#313244'),
        primaryTextColor: _c('--ctp-text', '#cdd6f4'),
        primaryBorderColor: _c('--ctp-surface1', '#45475a'),
        lineColor: _c('--ctp-surface2', '#585b70'),
        secondaryColor: _c('--ctp-base', '#1e1e2e'),
        tertiaryColor: _c('--ctp-mantle', '#181825'),
        noteBkgColor: _c('--ctp-surface0', '#313244'),
        noteTextColor: _c('--ctp-text', '#cdd6f4'),
        fontFamily: 'ui-sans-serif, system-ui, sans-serif',
      },
    });
  }
}
