/* The step pipeline bar.

   Exports: renderStepPipeline, initInteractivePipeline, PIPELINE_STEPS, STEP_LABELS, STEP_STATUS_COLORS */

var PIPELINE_STEPS = [
  'sync', 'assess', 'create_worktree', 'capture_baseline', 'develop', 'simplify',
  'self_review', 'commit', 'validate', 'push', 'create_pr',
  'wait_for_external_reviews', 'address_external_findings',
  'monitor_ci', 'address_sonarcloud_findings', 'confidence_score', 'extract_memory', 'handoff_to_reviewer'
];

var STEP_LABELS = {
  sync: 'Sync', assess: 'Assess', create_worktree: 'Worktree',
  capture_baseline: 'Baseline', develop: 'Develop', simplify: 'Simplify', self_review: 'Review',
  commit: 'Commit', validate: 'Validate', push: 'Push', create_pr: 'PR',
  wait_for_external_reviews: 'Ext Reviews', address_external_findings: 'Address Ext',
  monitor_ci: 'CI', address_sonarcloud_findings: 'Sonar', confidence_score: 'Confidence', extract_memory: 'Memory', handoff_to_reviewer: 'Handoff',
  rebase: 'Rebase', address_review: 'Address', resolve_external_reviews: 'Resolve', resolve_review_threads: 'Threads', refresh_pr_body: 'PR Body',
  handoff_to_user: 'Handoff', fetch_task: 'Fetch', research: 'Research', spec: 'Spec'
};

var STEP_STATUS_COLORS = {
  done:        { bg: 'var(--ctp-green)',    text: 'text-accent-green' },
  passed:      { bg: 'var(--ctp-green)',    text: 'text-accent-green' },
  failed:      { bg: 'var(--ctp-red)',      text: 'text-accent-red' },
  error:       { bg: 'var(--ctp-red)',      text: 'text-accent-red' },
  gate_failed: { bg: 'var(--ctp-yellow)',   text: 'text-accent-yellow' },
  running:     { bg: 'var(--ctp-blue)',     text: 'text-accent' },
  in_progress: { bg: 'var(--ctp-blue)',     text: 'text-accent' },
  skipped:     { bg: 'var(--ctp-surface1)', text: 'text-gray-500' }
};

function renderStepPipeline(currentStep, role, compact, pipelineVariant, opts) {
  var colors = roleColor(role);
  var interactive = opts && opts.interactive;
  var stepData = (opts && opts.stepData) || [];

  if (pipelineVariant === 'command') {
    var label = '';
    if (!compact) {
      var runAction = runActionFor(role, pipelineVariant);
      // An action outside the table runs as the generic "Running": name the command instead.
      label = '<div class="text-xs text-gray-400 mt-1">' +
        escapeHtml(runAction.running === 'Running' ? runAction.label : runAction.running) + '</div>';
    }
    return '<div class="flex gap-0.5"><div class="flex-1 ' + (compact ? 'h-1.5' : 'h-2.5') + ' rounded animate-pulse" style="background:' + colors.hex + ';opacity:0.7"></div></div>' + label;
  }

  if (currentStep === 'agent') {
    var agentLabel = '';
    if (!compact) {
      agentLabel = '<div class="text-xs text-gray-400 mt-1">Running...</div>';
    }
    return '<div class="flex gap-0.5"><div class="flex-1 ' + (compact ? 'h-1.5' : 'h-2.5') + ' rounded animate-pulse" style="background:' + colors.hex + ';opacity:0.5"></div></div>' + agentLabel;
  }

  var steps = PIPELINE_STEPS;
  var labels = STEP_LABELS;
  if (pipelineVariant === 'address_review') {
    steps = ['ensure_worktree', 'rebase', 'address_review', 'rearrange_commits', 'validate', 'push', 'resolve_review_threads', 'refresh_pr_body', 'monitor_ci', 'address_sonarcloud_findings', 'resolve_external_reviews', 'extract_memory', 'handoff_to_reviewer'];
    labels = {ensure_worktree: 'Worktree', rebase: 'Rebase', address_review: 'Address', rearrange_commits: 'Rearrange', validate: 'Validate', push: 'Push', resolve_review_threads: 'Threads', refresh_pr_body: 'PR Body', monitor_ci: 'CI', address_sonarcloud_findings: 'Sonar', resolve_external_reviews: 'Resolve', extract_memory: 'Memory', handoff_to_reviewer: 'Handoff'};
  } else if (pipelineVariant === 'researcher') {
    steps = ['fetch_task', 'research', 'spec', 'extract_memory'];
    labels = {fetch_task: 'Fetch', research: 'Research', spec: 'Spec', extract_memory: 'Memory'};
  } else if (pipelineVariant === 'planner') {
    steps = ['scan_project', 'generate_tasks', 'validate_tasks', 'extract_memory'];
    labels = {scan_project: 'Scan', generate_tasks: 'Generate', validate_tasks: 'Validate', extract_memory: 'Memory'};
  }

  // Build lookup from step execution data
  var stepMap = {};
  stepData.forEach(function(s) { stepMap[s.step_name] = s; });

  var idx = currentStep ? steps.indexOf(currentStep) : -1;
  var segments = steps.map(function(step, i) {
    var h = compact ? 'h-1.5' : (interactive ? 'h-5' : 'h-2.5');
    var w = 'flex-1 ' + h;
    var rounded = '';
    if (i === 0) rounded = ' rounded-l';
    if (i === steps.length - 1) rounded = ' rounded-r';

    var stepLabel = labels[step] || step;
    var exec = stepMap[step];
    var bg, cls = '', tooltip = stepLabel;

    if (interactive && exec) {
      var sc = STEP_STATUS_COLORS[exec.status];
      bg = sc ? sc.bg : 'var(--ctp-surface1)';
      if (exec.status === 'running' || exec.status === 'in_progress') {
        cls = ' sova-step-pulse';
      }
      tooltip = stepLabel + ' (' + exec.status + ')';
    } else if (interactive && !exec && idx === i) {
      bg = colors.hex;
      cls = ' sova-step-pulse';
      tooltip = stepLabel + ' (current)';
    } else if (interactive && !exec) {
      bg = null;
      tooltip = stepLabel + ' (pending)';
    } else if (idx >= 0 && i < idx) {
      bg = colors.hex;
    } else if (i === idx) {
      bg = colors.hex;
      cls = compact ? ' animate-pulse' : ' sova-step-pulse';
    } else {
      bg = null;
    }

    var style = bg ? 'background:' + bg : '';
    var bgClass = bg ? '' : ' bg-gray-700';
    var interClass = interactive ? ' sova-step-seg' : '';

    var labelHtml = '';
    if (interactive && !compact) {
      labelHtml = '<span class="sova-step-label">' + escapeHtml(stepLabel) + '</span>';
    }

    var dataAttr = interactive ? ' data-step="' + step + '"' : '';

    return '<div class="' + w + rounded + cls + interClass + bgClass +
      '" style="' + style + '" data-tooltip="' + escapeHtml(tooltip) + '"' + dataAttr +
      '>' + labelHtml + '</div>';
  });

  var stepLabelHtml = '';
  if (!compact && !interactive && idx >= 0) {
    stepLabelHtml = '<div class="text-xs text-gray-400 mt-1">' + escapeHtml(labels[currentStep] || currentStep) + ' (' + (idx + 1) + '/' + steps.length + ')</div>';
  } else if (!compact && !interactive) {
    stepLabelHtml = '<div class="text-xs text-gray-500 mt-1">Initializing...</div>';
  }

  var barHtml = '<div class="flex gap-0.5' + (interactive ? ' items-stretch' : '') + '">' + segments.join('') + '</div>' + stepLabelHtml;

  return barHtml;
}

function initInteractivePipeline(container) {
  if (container._sovaPipelineHandler) {
    container.removeEventListener('click', container._sovaPipelineHandler);
  }

  container._sovaPipelineHandler = function(e) {
    var seg = e.target.closest('.sova-step-seg');
    if (!seg) return;
    var step = seg.getAttribute('data-step');
    if (!step) return;

    var segs = container.querySelectorAll('.sova-step-seg');
    segs.forEach(function(s) { s.classList.remove('sova-step-active'); });
    seg.classList.add('sova-step-active');

    if (typeof scrollToStep === 'function') {
      scrollToStep(step);
    }
  };

  container.addEventListener('click', container._sovaPipelineHandler);
}
