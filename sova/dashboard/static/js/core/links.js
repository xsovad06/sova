/* PR and issue links (GitHub or Jira) from the project's tracker settings, and GitHub avatar addresses.

   Exports: prLink, issueLink, issueOrPrLink, issueOrPrLabel, githubAvatarUrl, window.SOVA_GITHUB_REPO,
   window.SOVA_JIRA_BASE_URL, window.SOVA_JIRA_PROJECT_KEY
   Read by other code: _initGithubRepo (init.js) */

window.SOVA_GITHUB_REPO = null;
window.SOVA_JIRA_BASE_URL = null;
window.SOVA_JIRA_PROJECT_KEY = null;

function _initGithubRepo() {
  fetchAPI(apiUrl('/settings/config')).then(function(data) {
    var cfg = data.config || {};
    window.SOVA_GITHUB_REPO = cfg.github_repo || null;
    window.SOVA_JIRA_BASE_URL = cfg['task_source.jira_base_url'] || null;
    window.SOVA_JIRA_PROJECT_KEY = cfg['task_source.jira_project_key'] || null;
  }).catch(function() {});
}

function githubAvatarUrl(login) {
  return 'https://avatars.githubusercontent.com/' + encodeURIComponent(login) + '?size=32';
}

// opts.bare drops the "PR " prefix, for a column whose header already says PR.
function prLink(prNumber, opts) {
  if (!prNumber) return '--';
  var safe = escapeHtml(String(prNumber));
  var text = (opts && opts.bare ? '#' : 'PR #') + safe;
  var repo = window.SOVA_GITHUB_REPO;
  if (repo) {
    return '<a href="https://github.com/' + escapeHtml(repo) + '/pull/' + safe + '" target="_blank" rel="noopener" ' +
      'class="text-accent-lavender hover:underline" onclick="event.stopPropagation()">' + text + '</a>';
  }
  return text;
}

function issueLink(issueNumber, url) {
  if (!issueNumber) return '--';
  var safe = escapeHtml(String(issueNumber));
  var jiraBase = window.SOVA_JIRA_BASE_URL;
  var jiraKey = window.SOVA_JIRA_PROJECT_KEY;

  if (url) {
    if (!/^https?:\/\//i.test(url)) url = '';
    if (!url) return safe;
    return '<a href="' + escapeHtml(url) + '" target="_blank" rel="noopener" ' +
      'class="text-accent hover:underline" onclick="event.stopPropagation()">' + safe + '</a>';
  }
  if (jiraBase && jiraKey) {
    var key = /^\d+$/.test(String(issueNumber)) ? jiraKey + '-' + safe : safe;
    return '<a href="' + escapeHtml(jiraBase) + '/browse/' + escapeHtml(key) + '" target="_blank" rel="noopener" ' +
      'class="text-accent hover:underline" onclick="event.stopPropagation()">' + escapeHtml(key) + '</a>';
  }
  if (!/^\d+$/.test(String(issueNumber))) {
    return safe;
  }
  var repo = window.SOVA_GITHUB_REPO;
  if (repo) {
    return '<a href="https://github.com/' + escapeHtml(repo) + '/issues/' + safe + '" target="_blank" rel="noopener" ' +
      'class="text-accent hover:underline" onclick="event.stopPropagation()">#' + safe + '</a>';
  }
  return '#' + safe;
}

function issueOrPrLink(issueNumber, prNumber, issueUrl) {
  if (issueNumber) return issueLink(issueNumber, issueUrl);
  if (prNumber) return prLink(prNumber);
  return '--';
}

function issueOrPrLabel(issueNumber, prNumber) {
  if (issueNumber) return '<span class="text-accent">#' + escapeHtml(String(issueNumber)) + '</span>';
  if (prNumber) return '<span class="text-accent-lavender">PR #' + escapeHtml(String(prNumber)) + '</span>';
  return '<span class="text-gray-500">--</span>';
}
