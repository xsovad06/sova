// The Commands page: the command list with its text and category filters, and the selected command's documentation.
// The URL hash names the selected command, so a link or the back button opens it.

import { actionAttrs, registerActions } from '../../components/actions.js';

let allCommands = [];
let activeCommand = null;

async function loadCommands() {
  try {
    const resp = await fetch(apiUrl('/roles/commands'));
    if (!resp.ok) {
      renderSectionError('cmd-list', 'Failed to load commands (HTTP ' + resp.status + ')');
      return;
    }
    const data = await resp.json();
    allCommands = data.commands || [];
    populateCategories();
    renderList();
    selectFromHash();
  } catch (e) {
    console.error('Failed to load commands', e);
    renderSectionError('cmd-list', 'Failed to load commands');
  }
}

function populateCategories() {
  const cats = [...new Set(allCommands.map(c => c.category))].sort();
  const sel = document.getElementById('cmd-category');
  cats.forEach(cat => {
    const opt = document.createElement('option');
    opt.value = cat;
    opt.textContent = cat;
    sel.appendChild(opt);
  });
}

function filteredCommands() {
  const q = document.getElementById('cmd-search').value.toLowerCase();
  const cat = document.getElementById('cmd-category').value;
  return allCommands.filter(c => {
    if (cat && c.category !== cat) return false;
    if (q && !c.name.toLowerCase().includes(q) && !c.description.toLowerCase().includes(q)) return false;
    return true;
  });
}

function renderList() {
  const cmds = filteredCommands();
  const container = document.getElementById('cmd-list');
  if (!cmds.length) {
    container.innerHTML = emptyStateHtml('No commands match the filter.');
    return;
  }

  container.innerHTML = cmds.map(c => {
    const isActive = activeCommand && activeCommand.name === c.name;
    const driftBadge = c.has_local_drift
      ? badgeHtml('drift', {color: 'yellow', className: 'ml-auto shrink-0'})
      : '';
    const installedDot = c.installed_path
      ? '<span class="w-1.5 h-1.5 rounded-full bg-accent-green shrink-0" data-tooltip="Installed"></span>'
      : '';
    return `<button type="button"${actionAttrs('commands-select', [c.name])}
      class="cmd-item w-full text-left px-3 py-2 rounded text-sm transition-colors flex items-center gap-2
             ${isActive ? 'bg-accent/20 text-accent' : 'text-gray-300 hover:bg-surface-card hover:text-gray-100'}">
      ${installedDot}
      <span class="truncate">${esc(c.name)}</span>
      ${driftBadge}
    </button>`;
  }).join('');
}

function selectByName(name) {
  const cmd = allCommands.find(c => c.name === name);
  if (cmd) selectCommand(cmd);
}

// Writing the hash fires hashchange, whose selectFromHash() then finds this command already selected.
function selectCommand(cmd) {
  activeCommand = cmd;
  window.location.hash = cmd.name;
  renderList();
  renderDetail(cmd);
}

function renderDetail(cmd) {
  const container = document.getElementById('cmd-detail');
  const statusBadges = [];
  if (cmd.installed_path) {
    statusBadges.push(badgeHtml('Installed', {color: 'green'}));
  } else {
    statusBadges.push(badgeHtml('Not installed', {color: 'gray'}));
  }
  if (cmd.has_local_drift) {
    statusBadges.push(badgeHtml('Local drift', {color: 'yellow'}));
  }
  if (cmd.user_invocable) {
    statusBadges.push(badgeHtml('User-invocable', {color: 'purple'}));
  }

  const contractHtml = [];
  if (cmd.inputs && cmd.inputs.length) {
    contractHtml.push(`<div>
      <span class="text-xs text-gray-500 uppercase tracking-wide">Inputs</span>
      <div class="flex flex-wrap gap-1 mt-1">${cmd.inputs.map(i => badgeHtml(i, {color: 'purple'})).join('')}</div>
    </div>`);
  }
  if (cmd.outputs && cmd.outputs.length) {
    contractHtml.push(`<div>
      <span class="text-xs text-gray-500 uppercase tracking-wide">Outputs</span>
      <div class="flex flex-wrap gap-1 mt-1">${cmd.outputs.map(o => badgeHtml(o, {color: 'green'})).join('')}</div>
    </div>`);
  }

  let contentHtml = '';
  if (cmd.content) {
    contentHtml = typeof renderMarkdown === 'function' ? renderMarkdown(cmd.content) : `<pre class="text-xs text-gray-300 whitespace-pre-wrap">${esc(cmd.content)}</pre>`;
  }

  container.innerHTML = `
    <div class="bg-surface-card rounded-lg border border-gray-700/50">
      <div class="p-6 border-b border-gray-700/30">
        <div class="flex items-center gap-3 mb-2">
          <h3 class="text-lg font-semibold text-gray-100">${esc(cmd.name)}</h3>
          ${badgeHtml(cmd.category, {color: 'blue'})}
          ${statusBadges.join('')}
        </div>
        <p class="text-sm text-gray-400">${esc(cmd.description)}</p>
        ${cmd.installed_path ? `<p class="text-xs text-gray-500 mt-2">Path: ${esc(cmd.installed_path)}</p>` : ''}
        ${contractHtml.length ? `<div class="flex gap-4 mt-3">${contractHtml.join('')}</div>` : ''}
      </div>
      <div class="p-6 prose prose-invert max-w-none text-sm">
        ${contentHtml || emptyStateHtml('No content available.')}
      </div>
    </div>`;
}

// The browser percent-encodes a hash written with a space or a non-ASCII character, so decode it before matching.
function hashCommandName() {
  const raw = window.location.hash.slice(1);
  try {
    return decodeURIComponent(raw);
  } catch (e) {
    return raw;
  }
}

function selectFromHash() {
  const name = hashCommandName();
  if (!name || (activeCommand && activeCommand.name === name)) return;
  selectByName(name);
}

export function init() {
  registerActions({
    'commands-select': function(el, event, name) { selectByName(name); },
  });
  document.getElementById('cmd-search').addEventListener('input', renderList);
  document.getElementById('cmd-category').addEventListener('change', renderList);
  window.addEventListener('hashchange', selectFromHash);
  loadCommands();
}
