// The supervisor persona card: a preview of the persona file and an Edit button that opens it in an editor.

import { registerActions } from '../../components/actions.js';

// Supervisor Persona
export async function loadSupervisorPersona() {
  try {
    const res = await fetch(apiUrl(`/supervisor/persona`), {cache: 'no-store'});
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const d = await res.json();
    const lines = (d.content || '').split('\n').slice(0, 15);
    document.getElementById('supervisor-persona-preview').textContent = lines.join('\n') + (d.content && d.content.split('\n').length > 15 ? '\n...' : '');
  } catch (err) {
    document.getElementById('supervisor-persona-preview').textContent = 'Failed to load persona';
  }
}

async function openSupervisorPersona() {
  try {
    const res = await fetch(apiUrl(`/supervisor/persona/open`), {method: 'POST'});
    if (!res.ok) {
      const d = await res.json().catch(() => ({}));
      showToast(d.detail || 'Failed to open persona editor', 'error');
    }
  } catch (err) {
    showToast('Failed to open persona editor', 'error');
  }
}

export function init() {
  registerActions({ 'persona-edit': openSupervisorPersona });
}
