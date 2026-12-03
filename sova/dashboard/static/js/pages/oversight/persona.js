// The Oversight page's operations persona preview and its Edit button.

import { registerActions } from '../../components/actions.js';
import { flash } from './flash.js';

export async function loadPersona() {
  try {
    const res = await fetch(apiUrl('/settings/persona'));
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const d = await res.json();
    const lines = (d.content || '').split('\n').slice(0, 15);
    document.getElementById('persona-preview').textContent = lines.join('\n') + (d.content && d.content.split('\n').length > 15 ? '\n...' : '');
  } catch (err) {
    document.getElementById('persona-preview').textContent = 'Failed to load persona';
  }
}

async function openPersona() {
  try {
    const res = await fetch(apiUrl('/settings/persona/open'), {method: 'POST'});
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
  } catch (err) {
    flash('Failed to open persona editor', 'error');
  }
}

export function init() {
  registerActions({
    'oversight-open-persona': () => openPersona(),
  });
}
