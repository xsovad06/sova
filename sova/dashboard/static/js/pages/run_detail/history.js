// The run history row: every run for the same issue, oldest first, each one a link to its own page.

import { actionAttrs } from '../../components/actions.js';

export async function loadRunChain(issueNumber, currentRunId) {
  try {
    var data = await fetchAPI(apiUrl('/work/issue/' + encodeURIComponent(issueNumber)));
    if (data.runs && data.runs.length > 1) {
      var prefix = window.SOVA_PROJECT_SLUG ? '/p/' + window.SOVA_PROJECT_SLUG : '';
      var el = document.getElementById('run-chain-content');
      el.innerHTML = '<span class="text-gray-500 mr-1">Run history:</span>' +
        data.runs.slice().reverse().map(function(r, i) {
          var isCurrent = r.id === currentRunId;
          var cls = isCurrent
            ? 'px-2 py-1 rounded bg-accent/20 text-accent font-medium'
            : 'px-2 py-1 rounded bg-surface-hover text-gray-400 hover:text-white cursor-pointer';
          var link = isCurrent ? '' : actionAttrs('navigate', [prefix + '/work/' + r.id]);
          var dot = '<span class="w-1.5 h-1.5 rounded-full inline-block ' + statusDot(r.status) + ' mr-1"></span>';
          return (i > 0 ? '<span class="text-gray-600">&#8594;</span>' : '') +
            '<span class="' + cls + '"' + link + '>' + dot + '#' + escapeHtml(String(r.id)) + ' ' + escapeHtml(r.status) + '</span>';
        }).join('');
      document.getElementById('run-chain').classList.remove('hidden');
    }
  } catch (e) {
    // Run chain not critical
  }
}
