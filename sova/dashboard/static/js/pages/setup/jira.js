// Setup step 3, Jira source: test the credentials, pick a project, and map its statuses to SOVA states.

import { registerActions } from '../../components/actions.js';
import { API_PREFIX } from './browser.js';

let jiraStatusMapping = {};

export function getJiraStatusMapping() {
  return jiraStatusMapping;
}

function toggleJiraSection(source) {
  const jiraWizard = document.getElementById('jira-wizard');
  const githubField = document.getElementById('github-repo-field');
  if (source === 'jira') {
    jiraWizard.classList.remove('hidden');
    githubField.classList.add('hidden');
  } else {
    jiraWizard.classList.add('hidden');
    githubField.classList.remove('hidden');
  }
}

async function testJiraConnection() {
  const btn = document.getElementById('jira-test-btn');
  const result = document.getElementById('jira-test-result');
  btn.textContent = 'Testing...';
  btn.disabled = true;

  try {
    const fd = new FormData(document.getElementById('setup-form'));
    const res = await fetch(`${API_PREFIX}/setup/jira/test`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        base_url: fd.get('jira_base_url'),
        email: fd.get('jira_email'),
        api_token: fd.get('jira_api_token'),
      }),
    });
    const data = await res.json();
    result.classList.remove('hidden');
    if (data.status === 'ok') {
      result.textContent = 'Connected as: ' + data.display_name + ' (' + data.email + ')';
      result.className = 'mt-2 px-3 py-2 rounded text-xs bg-accent-green/10 text-accent-green';
      await loadJiraProjects();
    } else {
      result.textContent = 'Connection failed: ' + (data.detail || 'unknown error');
      result.className = 'mt-2 px-3 py-2 rounded text-xs bg-accent-red/10 text-accent-red';
    }
  } catch (err) {
    result.classList.remove('hidden');
    result.textContent = 'Request failed: ' + err.message;
    result.className = 'mt-2 px-3 py-2 rounded text-xs bg-accent-red/10 text-accent-red';
  } finally {
    btn.textContent = 'Test Connection';
    btn.disabled = false;
  }
}

async function loadJiraProjects() {
  const fd = new FormData(document.getElementById('setup-form'));
  const res = await fetch(`${API_PREFIX}/setup/jira/projects`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      base_url: fd.get('jira_base_url'),
      email: fd.get('jira_email'),
      api_token: fd.get('jira_api_token'),
    }),
  });
  if (!res.ok) throw new Error(await getErrorDetail(res, 'Could not list Jira projects'));
  const data = await res.json();
  if (data.status !== 'ok') return;

  const select = document.querySelector('[name="jira_project_key"]');
  select.innerHTML = '<option value="">Select a project...</option>';
  data.projects.forEach(p => {
    const opt = document.createElement('option');
    opt.value = p.key;
    opt.textContent = p.key + ' - ' + p.name;
    select.appendChild(opt);
  });
  document.getElementById('jira-project-section').classList.remove('hidden');
}

async function onJiraProjectSelected(projectKey) {
  if (!projectKey) {
    document.getElementById('jira-status-section').classList.add('hidden');
    return;
  }

  const fd = new FormData(document.getElementById('setup-form'));
  let data;
  try {
    const res = await fetch(`${API_PREFIX}/setup/jira/statuses`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        base_url: fd.get('jira_base_url'),
        email: fd.get('jira_email'),
        api_token: fd.get('jira_api_token'),
        project_key: projectKey,
      }),
    });
    if (!res.ok) {
      showToast(await getErrorDetail(res, 'Could not load Jira statuses'), 'error');
      return;
    }
    data = await res.json();
  } catch (err) {
    showToast('Could not load Jira statuses: ' + err.message, 'error');
    return;
  }
  if (data.status !== 'ok') return;

  jiraStatusMapping = data.suggested_mapping || {};
  const sovaStates = ['backlog', 'triaged', 'researched', 'in_progress', 'in_review', 'done', 'needs_spec', 'human_only'];
  const table = document.getElementById('jira-status-table');
  table.innerHTML = '<div class="grid grid-cols-3 gap-2 text-xs text-gray-400 mb-2 font-medium"><span>Jira Status</span><span>Category</span><span>SOVA State</span></div>';

  data.statuses.forEach(s => {
    const suggested = jiraStatusMapping[s.name] || '';
    const row = document.createElement('div');
    row.className = 'grid grid-cols-3 gap-2 items-center mb-1';
    row.innerHTML = `
      <span class="text-sm text-gray-200">${esc(s.name)}</span>
      <span class="text-xs text-gray-400">${esc(s.category)}</span>
      <select data-jira-status="${esc(s.name)}" class="bg-surface border border-gray-600 rounded px-2 py-1 text-xs text-gray-200">
        <option value="">-- skip --</option>
        ${sovaStates.map(st => `<option value="${esc(st)}" ${suggested === st ? 'selected' : ''}>${esc(st)}</option>`).join('')}
      </select>`;
    table.appendChild(row);
  });
  document.getElementById('jira-status-section').classList.remove('hidden');
}

// A status row's select, delegated: the status name rides in data-jira-status, and an empty choice skips it.
function onStatusMappingChange(event) {
  const select = event.target.closest('select[data-jira-status]');
  if (!select) return;
  const status = select.dataset.jiraStatus;
  if (select.value) jiraStatusMapping[status] = select.value;
  else delete jiraStatusMapping[status];
}

export function init() {
  registerActions({
    'setup-jira-test': () => testJiraConnection(),
  });
  document.querySelector('[name="task_source"]').addEventListener('change', (e) => toggleJiraSection(e.target.value));
  document.querySelector('[name="jira_project_key"]')
    .addEventListener('change', (e) => onJiraProjectSelected(e.target.value));
  document.getElementById('jira-status-table').addEventListener('change', onStatusMappingChange);
}
