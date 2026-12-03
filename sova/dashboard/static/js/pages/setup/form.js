// Setup step 3: save the configuration form for the selected project.

import { API_PREFIX, getCurrentProjectPath } from './browser.js';
import { getInstalledSlug, showSuccessBanner } from './install.js';
import { getJiraStatusMapping } from './jira.js';

async function saveConfiguration(e) {
  e.preventDefault();
  const currentProjectPath = getCurrentProjectPath();
  if (!currentProjectPath) { showToast('Select and scan a project first', 'warning'); return; }

  const fd = new FormData(e.target);
  const taskSource = fd.get('task_source');
  const body = {
    project_path: currentProjectPath,
    task_source: taskSource,
    github_repo: fd.get('github_repo'),
    base_branch: fd.get('base_branch'),
    branch_naming: fd.get('branch_naming'),
    commit_format: fd.get('commit_format'),
    // An empty choice sends no model, so the saved default profile (else the built-in default) applies.
    agent_model: fd.get('agent_model') || null,
    max_budget: fd.get('max_budget'),
    test_cmd: fd.get('test_cmd'),
    lint_cmd: fd.get('lint_cmd'),
    format_cmd: fd.get('format_cmd'),
    ai_coauthor: !!fd.get('ai_coauthor'),
    pr_title_format: fd.get('pr_title_format'),
    pr_auto_link: !!fd.get('pr_auto_link'),
  };

  if (taskSource === 'jira') {
    body.jira_base_url = fd.get('jira_base_url') || '';
    body.jira_email = fd.get('jira_email') || '';
    body.jira_project_key = fd.get('jira_project_key') || '';
    body.jira_component = fd.get('jira_component') || '';
    body.jira_track_agent_work = !!fd.get('jira_track_agent_work');
    const mapping = {};
    let hasMapping = false;
    for (const [k, v] of Object.entries(getJiraStatusMapping())) {
      if (v) { mapping[k] = v; hasMapping = true; }
    }
    if (hasMapping) body.jira_status_mapping = mapping;
  }

  const status = document.getElementById('save-status');
  let result;
  try {
    const res = await fetch(`${API_PREFIX}/setup/configure`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    if (!res.ok) {
      status.textContent = 'Error: ' + await getErrorDetail(res, 'unknown');
      status.className = 'self-center text-xs text-accent-red';
      return;
    }
    result = await res.json();
  } catch (err) {
    status.textContent = 'Error: ' + err.message;
    status.className = 'self-center text-xs text-accent-red';
    return;
  }
  if (result.status === 'ok') {
    const applied = (result.profile_applied || []).length
      ? ' Applied your default model profile: ' + result.profile_applied.join(', ') + '.'
      : '';
    status.textContent = (result.warning ? 'Saved to the database. ' + result.warning : 'Saved to the database') + applied;
    status.className = 'self-center text-xs ' + (result.warning ? 'text-accent-yellow' : 'text-accent-green');
    const slug = result.slug || getInstalledSlug();
    if (slug) {
      const formEnd = document.getElementById('setup-form').parentElement;
      showSuccessBanner(formEnd, slug, 'Configured');
    }
  }
}

export function init() {
  document.getElementById('setup-form').addEventListener('submit', saveConfiguration);
}
