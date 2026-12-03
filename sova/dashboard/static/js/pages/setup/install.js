// Setup step 2: scan the selected project, show what was found, and install or update SOVA in it.

import { registerActions } from '../../components/actions.js';
import { API_PREFIX, getCurrentProjectPath } from './browser.js';

let installedSlug = null;

export function getInstalledSlug() {
  return installedSlug;
}

async function scanProject() {
  const currentProjectPath = getCurrentProjectPath();
  if (!currentProjectPath) return;
  const btn = document.getElementById('scan-btn');
  btn.textContent = 'Scanning...';
  btn.disabled = true;

  try {
    const res = await fetch(`${API_PREFIX}/setup/scan`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ project_path: currentProjectPath }),
    });
    if (!res.ok) {
      showToast(await getErrorDetail(res, 'Scan failed'), 'error');
      return;
    }
    const scanData = await res.json();

    document.getElementById('scan-results').classList.remove('hidden');
    document.getElementById('scan-name').textContent = scanData.project_name;
    document.getElementById('scan-repo').textContent = scanData.github_repo || '-';
    document.getElementById('scan-stack').textContent = scanData.tech_stack.join(', ') || 'none';
    document.getElementById('scan-persona').textContent = scanData.persona || 'none';
    document.getElementById('scan-branch').textContent = scanData.base_branch;
    document.getElementById('scan-test').textContent = scanData.test_cmd || '-';

    const badge = document.getElementById('install-status');
    if (scanData.already_installed) {
      badge.textContent = 'Installed';
      badge.className = 'sova-badge ' + stateBadgeClasses('green');
    } else {
      badge.textContent = 'Not installed';
      badge.className = 'sova-badge ' + stateBadgeClasses('yellow');
    }

    document.getElementById('config-section').classList.remove('hidden');
    prefillForm(scanData);
    document.getElementById('scan-results').scrollIntoView({ behavior: 'smooth', block: 'start' });
  } catch (err) {
    showToast('Scan failed: ' + err.message, 'error');
  } finally {
    btn.textContent = 'Scan & Continue';
    btn.disabled = false;
  }
}

function prefillForm(data) {
  const c = data.existing_config || {};
  const f = (name, val) => { const el = document.querySelector(`[name="${name}"]`); if (el && val) el.value = val; };
  const fc = (name, val) => { const el = document.querySelector(`[name="${name}"]`); if (el) el.checked = val; };

  f('github_repo', c['github_repo'] || data.github_repo);
  f('base_branch', c['base_branch'] || data.base_branch);
  f('task_source', c['task_source.type'] || 'github');
  f('agent_model', c['agent.model']);
  f('max_budget', c['agent.max_budget'] || '10.00');
  f('test_cmd', c['test_cmd'] || data.test_cmd);
  f('lint_cmd', c['lint_cmd'] || data.lint_cmd);
  f('format_cmd', c['format_cmd'] || data.format_cmd);
  fc('ai_coauthor', c['commit.ai_coauthor'] != null ? c['commit.ai_coauthor'] !== 'False' : c['commit.no_ai_coauthor'] !== 'True');
  fc('pr_auto_link', c['pr.auto_link_issues'] !== 'False');
}

async function installProject(updateOnly) {
  const currentProjectPath = getCurrentProjectPath();
  if (!currentProjectPath) return;
  // Strictly a boolean: the server reads update_only as one, and a truthy string would pick the wrong button.
  updateOnly = updateOnly === true;
  const btn = document.getElementById(updateOnly ? 'update-btn' : 'install-btn');
  const origText = btn.textContent;
  btn.textContent = 'Installing...';
  btn.disabled = true;

  const output = document.getElementById('install-output');
  try {
    const res = await fetch(`${API_PREFIX}/setup/install`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ project_path: currentProjectPath, update_only: updateOnly }),
    });
    if (!res.ok) {
      output.textContent = 'Failed: ' + await getErrorDetail(res, 'unknown');
      output.className = 'text-xs text-accent-red';
      return;
    }
    const result = await res.json();
    if (result.status === 'ok') {
      installedSlug = result.slug;
      document.getElementById('install-status').textContent = 'Installed';
      document.getElementById('install-status').className = 'sova-badge ' + stateBadgeClasses('green');
      showSuccessBanner(output.parentElement, result.slug, updateOnly ? 'Updated' : 'Installed');
    }
  } catch (err) {
    output.textContent = 'Failed: ' + err.message;
    output.className = 'text-xs text-accent-red';
  } finally {
    btn.textContent = origText;
    btn.disabled = false;
  }
}

export function showSuccessBanner(container, slug, action) {
  const banner = document.createElement('div');
  banner.className = 'mt-4 p-4 bg-accent-green/10 border border-accent-green/30 rounded-lg';
  banner.innerHTML = `
    <div class="flex items-center gap-2 mb-3">
      <span class="w-2 h-2 rounded-full bg-accent-green"></span>
      <span class="text-sm font-medium text-accent-green">${esc(action)} successfully</span>
    </div>
    <div class="flex items-center gap-3">
      <a href="${esc(pageUrl('/work', slug))}"
        class="px-4 py-2 bg-accent-green/20 text-accent-green rounded-lg hover:bg-accent-green/30 transition-colors text-sm font-medium">
        Go to Project
      </a>
      <a href="/"
        class="px-4 py-2 bg-surface-hover text-gray-300 rounded-lg hover:bg-gray-600 transition-colors text-sm font-medium">
        Back to Projects
      </a>
    </div>`;
  const existing = container.querySelector('.bg-accent-green\\/10.border');
  if (existing) existing.remove();
  container.appendChild(banner);
  banner.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

export function init() {
  registerActions({
    'setup-scan': () => scanProject(),
    'setup-install': (el, event, updateOnly) => installProject(updateOnly),
  });
}
