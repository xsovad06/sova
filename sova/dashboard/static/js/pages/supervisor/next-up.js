// The graph's Next up row: the Work page's own Up next list, each chip centring its issue on the graph.

import { apiBase } from './context.js';
import { scrollToGraphNode } from './graph.js';

// The Work page's own Up next (`up_next` of GET /work/board), shown as returned: hidden and queued issues are
// already left out there, so no filtering or re-ranking happens here.
// The board is the expensive build, so the 30 s graph poll refetches it only when the graph changed or the
// list is older than NEXT_UP_REFRESH_MS.
const NEXT_UP_REFRESH_MS = 120000;
let nextUpSeq = 0;
let nextUpLoaded = false;
let nextUpAt = 0;
export async function loadNextUp() {
  nextUpAt = Date.now();
  const host = document.getElementById('graph-next-up-items');
  if (!host) return;
  const seq = ++nextUpSeq;
  const message = (text) => { host.replaceChildren(Object.assign(document.createElement('span'), { className: 'text-gray-600', textContent: text })); };
  try {
    const data = await fetchAPI(`${apiBase}/work/board`);
    // A slower, older request must not overwrite the result of a newer one.
    if (seq !== nextUpSeq) return;
    const tasks = data.up_next || [];
    nextUpLoaded = true;
    markRefresh('next-up', true);
    if (tasks.length === 0) { message('Nothing ready for an agent'); return; }
    host.replaceChildren(...tasks.map(t => {
      const chip = document.createElement('button');
      chip.type = 'button';
      chip.className = 'dep-next-up px-2 py-0.5 rounded border border-gray-700/60 text-gray-300 hover:border-gray-500 transition-colors';
      chip.dataset.issue = t.number;
      chip.textContent = `#${t.number} ${t.title || ''}`;
      if (t.title) chip.setAttribute('data-tooltip', t.title);
      else chip.removeAttribute('data-tooltip');
      return chip;
    }));
  } catch (e) {
    if (seq !== nextUpSeq) return;
    // Keep the last good list on screen and mark it stale; the error text shows only when nothing has loaded.
    if (nextUpLoaded) markRefresh('next-up', false);
    else message('Could not load the next-up list');
  }
}

// Whether the graph poll should refetch the list as well: it has never loaded, or it is older than the refresh age.
export function isNextUpDue() {
  return !nextUpLoaded || Date.now() - nextUpAt > NEXT_UP_REFRESH_MS;
}

export function init() {
  document.getElementById('graph-next-up').addEventListener('click', e => {
    const chip = e.target.closest('.dep-next-up');
    if (!chip) return;
    const issue = +chip.dataset.issue;
    if (document.querySelector(`.dep-node[data-issue="${issue}"]`)) scrollToGraphNode(issue);
    else showToast(`Issue #${issue} is not on the graph`, 'info');
  });
}
