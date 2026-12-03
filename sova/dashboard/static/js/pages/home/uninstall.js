// The Fleet Manager home page's Uninstall action: the options dialog and the uninstall request.

import { registerActions } from '../../components/actions.js';

// Built per call on the shared modal component (core/modal.js); resolves the chosen options, or null when cancelled.
function showUninstallDialog(slug) {
  return new Promise(function(resolve) {
    var checkboxes = [
      { id: 'remove_commands', label: 'Remove managed commands' },
      { id: 'remove_rules', label: 'Remove guidelines/rules' },
      { id: 'remove_memory', label: 'Remove agent memory' },
      { id: 'remove_config', label: 'Remove config (sova.toml)' }
    ];

    var backdrop = document.createElement('div');
    backdrop.className = 'sova-modal-backdrop';
    backdrop.hidden = true;
    backdrop.innerHTML =
      '<div class="sova-modal-dialog sova-modal-dialog-md">' +
        '<div class="px-5 pt-5 pb-4 overflow-y-auto">' +
          '<p class="text-sm font-medium text-gray-200 mb-1" data-modal-title>Uninstall SOVA from "' + escapeHtml(slug) + '"</p>' +
          '<p class="text-xs text-gray-500 mb-3">Database and ephemeral files are always removed.</p>' +
          '<div class="space-y-1 pl-1" data-uninstall-options></div>' +
        '</div>' +
        '<div class="flex justify-end gap-2 px-5 pb-4">' +
          '<button type="button" class="sova-btn sova-btn-ghost sova-btn-md" data-uninstall-cancel>Cancel</button>' +
          '<button type="button" class="sova-btn sova-btn-danger sova-btn-md" data-uninstall-confirm>Uninstall</button>' +
        '</div>' +
      '</div>';

    var options = backdrop.querySelector('[data-uninstall-options]');
    checkboxes.forEach(function(cb) {
      var label = document.createElement('label');
      label.className = 'flex items-center gap-2 cursor-pointer py-1';
      var input = document.createElement('input');
      input.type = 'checkbox';
      input.id = 'uninstall-' + cb.id;
      input.className = 'w-4 h-4 rounded border-gray-600 bg-gray-700 text-accent accent-[var(--accent)]';
      var text = document.createElement('span');
      text.className = 'text-sm text-gray-300';
      text.textContent = cb.label;
      label.appendChild(input);
      label.appendChild(text);
      options.appendChild(label);
    });

    var result = null;
    var cancel = backdrop.querySelector('[data-uninstall-cancel]');
    cancel.addEventListener('click', function() { sovaModalClose(backdrop, 'cancel'); });
    backdrop.querySelector('[data-uninstall-confirm]').addEventListener('click', function() {
      result = {};
      checkboxes.forEach(function(cb) {
        result[cb.id] = backdrop.querySelector('#uninstall-' + cb.id).checked;
      });
      sovaModalClose(backdrop, 'confirm');
    });
    sovaModalOpen(backdrop, {
      initialFocus: cancel,
      removeOnClose: true,
      onClose: function() { resolve(result); },
    });
  });
}

// The click reaches this handler from the body-level dispatcher (components/actions.js), after it has bubbled through
// the project card, which has no click handler of its own. stopPropagation() here only keeps document-level
// listeners from seeing it.
async function uninstallProject(e, slug) {
  e.preventDefault();
  e.stopPropagation();
  var opts = await showUninstallDialog(slug);
  if (!opts) return;
  try {
    var resp = await fetch('/api/projects/uninstall', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        slug: slug,
        remove_files: true,
        remove_commands: opts.remove_commands || false,
        remove_rules: opts.remove_rules || false,
        remove_memory: opts.remove_memory || false,
        remove_config: opts.remove_config || false
      })
    });
    if (resp.ok) {
      window.location.reload();
    } else {
      var data = await resp.json().catch(function() { return {}; });
      var msg = data.detail;
      if (typeof msg !== 'string') msg = JSON.stringify(msg) || resp.statusText;
      showToast('Uninstall failed: ' + msg, 'error');
    }
  } catch (err) {
    showToast('Uninstall failed: ' + err.message, 'error');
  }
}

export function init() {
  registerActions({
    'home-uninstall-project': function(el, event) { uninstallProject(event, el.dataset.slug); },
  });
}
