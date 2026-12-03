// The Roles page: the built-in and custom roles as cards, the Create Custom Role modal, and a custom role's Delete.

import { registerActions } from '../../components/actions.js';

// A role's editor page, in this project (core/api.js's pageUrl()).
function roleUrl(name) {
  return pageUrl('/roles/' + encodeURIComponent(name));
}

async function loadRoles() {
  try {
    const resp = await fetch(apiUrl('/roles'));
    if (!resp.ok) throw new Error(`${resp.status}`);
    const data = await resp.json();
    renderRoles(data.roles || []);
  } catch (e) {
    document.getElementById('roles-grid').innerHTML = '<p class="text-accent-red text-sm col-span-full">Failed to load roles</p>';
  }
}

function renderRoles(roles) {
  const grid = document.getElementById('roles-grid');
  if (!roles.length) {
    grid.innerHTML = '<div class="col-span-full">' + emptyStateHtml('No roles found') + '</div>';
    return;
  }

  grid.innerHTML = roles.map(r => {
    const isBuiltin = r.is_builtin;
    const nodeCount = (r.graph_json?.nodes || []).length;
    const edgeCount = (r.graph_json?.edges || []).length;
    const statesBadges = (r.input_states || []).map(s =>
      badgeHtml(s, { color: 'purple' })
    ).join(' ');
    const outputBadge = r.output_state
      ? badgeHtml(r.output_state, { color: 'green' })
      : '';
    const typeBadge = isBuiltin
      ? badgeHtml('Built-in', { color: 'gray' })
      : badgeHtml('Custom', { color: 'blue' });

    const actions = isBuiltin
      ? `<a href="${escapeHtml(roleUrl(r.name))}" class="text-xs text-gray-400 hover:text-gray-200 transition-colors">View</a>`
      : `<a href="${escapeHtml(roleUrl(r.name))}" class="text-xs text-accent hover:text-blue-300 transition-colors">Edit</a>
         ${sovaBtn('Delete', { variant: 'danger', size: 'xs', attrs: { 'data-action': 'roles-delete', 'data-args': JSON.stringify([r.name]) } })}`;

    return `<div class="bg-surface-card rounded-lg border border-gray-700/50 p-4 flex flex-col">
      <div class="flex items-start justify-between mb-2">
        <div>
          <h3 class="text-sm font-medium text-gray-200">${esc(r.name)}</h3>
          <p class="text-xs text-gray-500 mt-0.5">${esc(r.description || 'No description')}</p>
        </div>
        ${typeBadge}
      </div>
      <div class="flex items-center gap-2 text-xs text-gray-500 mb-3">
        <span>${nodeCount} nodes</span>
        <span class="text-gray-700">|</span>
        <span>${edgeCount} edges</span>
      </div>
      <div class="flex flex-wrap gap-1 mb-3">
        ${statesBadges} ${outputBadge ? '&rarr; ' + outputBadge : ''}
      </div>
      <div class="mt-auto pt-3 border-t border-gray-700/30 flex items-center gap-3">
        ${actions}
      </div>
    </div>`;
  }).join('');
}

// The shared modal (core/modal.js) owns Escape, the backdrop, the Tab trap and focus return.
function showCreateModal() {
  sovaModalOpen(document.getElementById('create-modal'), { initialFocus: '#new-role-name' });
}

function hideCreateModal() {
  sovaModalClose(document.getElementById('create-modal'), 'cancel');
}

async function createRole() {
  const name = document.getElementById('new-role-name').value.trim();
  const desc = document.getElementById('new-role-desc').value.trim();
  if (!name) return;

  const graph = {
    nodes: [{ id: 'n1', command: '', label: 'Start', position: { x: 200, y: 80 }, params: {} }],
    edges: []
  };

  try {
    const resp = await fetch(apiUrl('/roles'), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name, description: desc, graph_json: graph, input_states: [], output_state: '' })
    });
    if (!resp.ok) {
      const data = await resp.json().catch(() => ({ detail: 'Create failed' }));
      const detail = data.detail;
      const msg = typeof detail === 'string' ? detail : detail?.error || 'Create failed';
      if (window.showToast) showToast(msg, 'error');
      return;
    }
    hideCreateModal();
    window.location.href = roleUrl(name);
  } catch (e) {
    if (window.showToast) showToast('Failed to create role', 'error');
  }
}

async function deleteRole(name) {
  var ok = await sovaConfirm('Delete role "' + name + '"?', { confirmText: 'Delete', confirmClass: 'danger' });
  if (!ok) return;
  try {
    const resp = await fetch(apiUrl(`/roles/${encodeURIComponent(name)}`), { method: 'DELETE' });
    if (!resp.ok) {
      if (window.showToast) showToast('Failed to delete role', 'error');
      return;
    }
    loadRoles();
  } catch (e) {
    if (window.showToast) showToast('Failed to delete role', 'error');
  }
}

export function init() {
  registerActions({
    'roles-show-create': function() { showCreateModal(); },
    'roles-hide-create': function() { hideCreateModal(); },
    'roles-create': function() { createRole(); },
    // sovaBtn() escapes every attrs value (core/components.js), so the JSON's quotes stay inside data-args.
    'roles-delete': function(el, event, name) { deleteRole(name); },
  });
  loadRoles();
}
