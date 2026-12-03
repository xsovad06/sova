// Setup step 1: the directory browser, its breadcrumb and the project the user selects in it.

import { registerActions } from '../../components/actions.js';

// The setup page is served outside any project, so its API is never under /p/<slug>.
export const API_PREFIX = '/api';

let currentProjectPath = '';

export function getCurrentProjectPath() {
  return currentProjectPath;
}

// Never rejects: every caller is an event handler or the page's first load, so a network failure is reported here.
export async function browseTo(path) {
  try {
    const res = await fetch(`${API_PREFIX}/setup/browse`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ path: path || '' }),
    });
    if (!res.ok) {
      showToast(await getErrorDetail(res, 'Cannot browse that path'), 'warning');
      return;
    }
    renderBrowser(await res.json());
  } catch (err) {
    showToast('Cannot list directories: ' + err.message, 'error');
  }
}

function renderBrowser(data) {
  document.getElementById('path-input').value = data.current;

  const bc = document.getElementById('breadcrumb');
  const parts = data.current.split('/').filter(Boolean);
  const rootParts = (data.root || '/').split('/').filter(Boolean);
  // Ancestors above the allowed root would only produce a 403, so they render as plain text.
  const crumbBtn = (path, label) => `<button type="button" class="hover:text-gray-200" data-path="${esc(path)}">${esc(label)}</button>`;
  const crumbText = (label) => `<span class="text-gray-600">${esc(label)}</span>`;
  let crumbPath = '';
  const crumbs = [rootParts.length === 0 ? crumbBtn('/', '/') : crumbText('/')];
  parts.forEach((part, i) => {
    crumbPath += '/' + part;
    const reachable = i + 1 >= rootParts.length;
    crumbs.push(`<span class="text-gray-600">/</span>${reachable ? crumbBtn(crumbPath, part) : crumbText(part)}`);
  });
  bc.innerHTML = crumbs.join('');

  const listing = document.getElementById('dir-listing');
  if (data.entries.length === 0) {
    listing.innerHTML = emptyStateHtml('Empty directory');
    return;
  }

  listing.innerHTML = data.entries.map(e => {
    const isParent = e.name === '..';
    const badges = [];
    if (e.is_project) badges.push(badgeHtml('project', { color: 'blue' }));
    if (e.has_sova) badges.push(badgeHtml('SOVA', { color: 'green' }));

    return `
      <div class="flex items-center px-4 py-2 hover:bg-surface-hover cursor-pointer border-b border-gray-700/20 group"
           data-path="${esc(e.path)}" data-name="${esc(e.name)}" data-project="${e.is_project ? '1' : ''}">
        <span class="text-gray-500 w-5 text-center mr-2 text-xs">${isParent ? '&larr;' : (e.is_project ? '&bull;' : '&rsaquo;')}</span>
        <span class="flex-1 text-sm ${e.is_project ? 'text-gray-200 font-medium' : 'text-gray-400'}">${esc(e.name)}</span>
        <span class="flex items-center gap-1.5">${badges.join('')}</span>
      </div>`;
  }).join('');
}

function selectProject(path, name) {
  currentProjectPath = path;
  document.getElementById('selected-bar').classList.remove('hidden');
  document.getElementById('selected-name').textContent = name;

  document.querySelectorAll('#dir-listing > div').forEach(row => {
    row.classList.remove('bg-accent-green/5', 'border-l-2', 'border-accent-green');
    if (row.querySelector('span.flex-1')?.textContent === name) {
      row.classList.add('bg-accent-green/5', 'border-l-2', 'border-accent-green');
    }
  });
}

export function init() {
  registerActions({
    'setup-browse-path': () => browseTo(document.getElementById('path-input').value),
  });
  document.getElementById('path-input').addEventListener('keydown', (event) => {
    if (event.key === 'Enter') {
      event.preventDefault();
      browseTo(event.target.value);
    }
  });

  // Delegated handlers: paths and names travel in data attributes (never in inline JS), so a
  // directory name containing quotes, angle brackets or backticks cannot break out of the markup.
  document.getElementById('breadcrumb').addEventListener('click', (ev) => {
    const crumb = ev.target.closest('[data-path]');
    if (crumb) browseTo(crumb.dataset.path);
  });

  const dirListing = document.getElementById('dir-listing');
  dirListing.addEventListener('click', (ev) => {
    const row = ev.target.closest('[data-path]');
    if (!row) return;
    if (row.dataset.project) selectProject(row.dataset.path, row.dataset.name);
    else browseTo(row.dataset.path);
  });
  dirListing.addEventListener('dblclick', (ev) => {
    const row = ev.target.closest('[data-path]');
    if (row) browseTo(row.dataset.path);
  });
}
