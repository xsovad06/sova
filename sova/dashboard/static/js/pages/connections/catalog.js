// The Connections page's catalog: loads the AI providers and coding agents, renders their cards, and owns the
// Claude Code reconnect flow shown on the claude-code card.

import { actionAttrs, registerActions } from '../../components/actions.js';

var CATALOG = null;

var ACTIVE_BADGE = '<span class="sova-badge bg-accent-green/15 text-accent-green">active</span>';

var claudeFlow = null;

/* Named apart from core/status.js's global statusDot(), which maps a run status to a
   color class rather than rendering an availability dot. */
function availabilityDot(available) {
  return '<span class="resource-widget-dot ' + (available ? 'resource-dot-green' : 'resource-dot-red') + ' inline-block mr-1.5"></span>';
}

export async function loadCatalog() {
  try {
    CATALOG = await fetchAPI(apiUrl('/connections'));
  } catch (e) {
    document.getElementById('llm-provider-list').innerHTML = '<p class="text-red-400 text-sm">Failed to load: ' + escapeHtml(e.message) + '</p>';
    document.getElementById('runtime-list').innerHTML = '';
    return;
  }
  document.getElementById('llm-provider-list').innerHTML = CATALOG.llm_providers.map(renderLLMCard).join('');
  document.getElementById('runtime-list').innerHTML = CATALOG.runtimes.map(renderRuntimeCard).join('');
  // claudeFlow is null when init() failed (initPageModules() reported it); the cards still render without the flow.
  if (claudeFlow && document.getElementById('reconnect-start-btn')) claudeFlow.adopt();
}

function renderLLMCard(c) {
  var modelPlaceholder = c.requires_model ? 'model (required)' : 'model (optional)';
  var modelField = '<input type="text" class="sova-input text-xs" style="width:auto" id="model-' + c.id +
    '" placeholder="' + modelPlaceholder + '" value="' + escapeHtml(c.configured_model) + '">';

  var apiBaseField = '<input type="text" class="sova-input text-xs" style="width:auto" id="apibase-' + c.id +
    '" placeholder="api base (optional)" value="' + escapeHtml(c.configured_api_base) + '">';

  var reconnectHtml = c.id === 'claude-code' ? renderReconnectBlock(c) : '';
  var apiKeyHtml = (c.id === 'anthropic' || c.id === 'openai') ? renderApiKeyBlock(c.id) : '';

  return '' +
  '<div class="bg-surface-card rounded-lg border border-gray-700/50 p-4" id="card-llm-' + c.id + '">' +
    '<div class="flex items-center justify-between flex-wrap gap-2">' +
      '<div class="flex items-center gap-2">' +
        availabilityDot(c.available) +
        '<span class="text-sm font-medium text-gray-200">' + escapeHtml(c.label) + '</span>' +
        (c.active ? ACTIVE_BADGE : '') +
      '</div>' +
      '<div class="flex items-center gap-2 max-md:flex-wrap">' +
        modelField +
        apiBaseField +
        '<button type="button" class="sova-btn sova-btn-primary"' + actionAttrs('connections-llm-validate', [c.id]) + '>Validate</button>' +
        '<button type="button" class="sova-btn sova-btn-success"' + actionAttrs('connections-llm-activate', [c.id]) + '>Activate</button>' +
        '<button type="button" class="sova-btn sova-btn-warning"' + actionAttrs('connections-llm-test', [c.id]) + '>Test</button>' +
      '</div>' +
    '</div>' +
    '<p class="text-xs text-gray-500 mt-2">' + escapeHtml(c.detail || '') + '</p>' +
    '<p class="text-xs mt-1" id="result-llm-' + c.id + '"></p>' +
    reconnectHtml +
    apiKeyHtml +
  '</div>';
}

function renderReconnectBlock(c) {
  var reconnectNote = '<div class="mt-3 pt-3 border-t border-gray-700/40 text-xs text-gray-400">';
  if (c.routing_backend === 'vertex') {
    return reconnectNote +
      'This deployment routes Claude Code through ' + escapeHtml(c.routing_backend) + '. Reconnect by refreshing your Google Application Default Credentials ' +
      '(<code class="bg-black/30 px-1 rounded">gcloud auth application-default login</code>), then click Validate above.' +
      '</div>';
  }
  if (c.routing_backend === 'bedrock') {
    // Google ADC does not renew AWS credentials, and `claude auth login` does not apply to Bedrock.
    return reconnectNote +
      'This deployment routes Claude Code through Bedrock. Reconnect by renewing your AWS credentials, then click Validate above.' +
      '</div>';
  }
  var reconnect = CATALOG.reconnect || {can_reconnect: true, detail: ''};
  if (!reconnect.can_reconnect) {
    // The server already decided this session cannot complete a
    // browser-based `claude auth login` (non-loopback dashboard access, or
    // a routing backend that doesn't use it at all): show its reasoning
    // and the terminal fallback instead of a button that can never succeed.
    return '<div class="mt-3 pt-3 border-t border-gray-700/40 text-xs text-gray-400">' +
      escapeHtml(reconnect.detail || 'Reconnect cannot be completed from this session.') + ' Use ' +
      '<code class="bg-black/30 px-1 rounded">claude auth login</code> in a terminal on the server that has a browser, ' +
      'then click Validate above to recheck.' +
      '</div>';
  }
  return '<div class="mt-3 pt-3 border-t border-gray-700/40">' +
    '<div class="flex items-center gap-2 max-md:flex-wrap">' +
      '<button type="button" class="sova-btn sova-btn-primary" id="reconnect-start-btn"' + actionAttrs('connections-reconnect-start') + '>Start reconnect (claude auth login)</button>' +
      '<button type="button" class="sova-btn sova-btn-danger hidden" id="reconnect-cancel-btn"' + actionAttrs('connections-reconnect-cancel') + '>Cancel</button>' +
      '<span class="text-xs text-gray-500" id="reconnect-status-text"></span>' +
    '</div>' +
    '<p class="text-xs text-gray-500 mt-2">A browser window opens for the Claude.ai login. If no browser is available (SSH, container, headless), use <code class="bg-black/30 px-1 rounded">claude auth login</code> in a terminal on the server that has one, then click Validate above to recheck.</p>' +
  '</div>';
}

/* Both the Anthropic API and OpenAI (via LiteLLM) providers read llm.api_key
   (see create_provider), scoped per (project, provider): for openai, the
   resolved value is threaded explicitly as the api_key= argument to the
   underlying LiteLLM call, taking precedence over any OPENAI_API_KEY
   exported in the server's own environment. */
function renderApiKeyBlock(providerId) {
  var keyringNote = CATALOG.keyring_available ? '' : '<span class="text-accent-yellow"> (OS keyring unavailable; stored as plaintext in the project database)</span>';
  var envNote = providerId === 'openai'
    ? ' Used in preference to any OPENAI_API_KEY exported in the server\'s environment.'
    : '';
  return '<div class="mt-3 pt-3 border-t border-gray-700/40">' +
    '<div class="flex items-center gap-2 max-md:flex-wrap">' +
      '<input type="password" class="sova-input text-xs" style="width:auto" id="apikey-' + providerId + '" placeholder="' + (CATALOG.api_key_configured ? '••••••••' : 'API key') + '">' +
      '<button type="button" class="sova-btn sova-btn-primary"' + actionAttrs('connections-save-api-key', [providerId]) + '>Save key</button>' +
    '</div>' +
    '<p class="text-xs text-gray-500 mt-1">Stored as llm.api_key.' + envNote + keyringNote + '</p>' +
    (providerId === 'openai' ? renderSharedKeyBlock() : '') +
  '</div>';
}

/* The machine-level OpenAI key: one keyring entry for every project that opts in. The effects of a save are listed
   here because one of them (the Codex login) reaches outside SOVA. */
function renderSharedKeyBlock() {
  var shared = CATALOG.shared_key;
  // Without a keyring a project cannot opt in, but one that did (on another machine) can still opt out.
  var disabled = CATALOG.keyring_available || shared.in_use ? '' : ' disabled';
  var checked = shared.in_use ? ' checked' : '';
  return '<label class="flex items-center gap-2 text-xs text-gray-300 mt-3">' +
      '<input type="checkbox" id="apikey-shared-openai"' + checked + disabled + '>' +
      'Use the shared key (one key for every project that opts in)' +
    '</label>' +
    '<p class="text-xs text-gray-500 mt-1">With this ticked, Save key stores the key once for this machine, removes this project\'s own key, ' +
      'and replaces the Codex CLI login, including a ChatGPT subscription login. Leave the field empty to switch this project to the shared key already stored.</p>' +
    '<p class="text-xs text-gray-400 mt-1" id="shared-key-usage">' + escapeHtml(sharedKeyUsageText(shared)) + '</p>';
}

function sharedKeyUsageText(shared) {
  var text = (shared.entry_exists ? 'Shared key stored. ' : 'No shared key stored. ') +
    (shared.projects.length ? 'Used by: ' + shared.projects.join(', ') + '.' : 'Used by no project.');
  if (shared.shadowed.length) text += ' Still using their own stored key: ' + shared.shadowed.join(', ') + '.';
  if (shared.unreadable.length) text += ' Settings unreadable: ' + shared.unreadable.join(', ') + '.';
  if (!shared.registry_readable) text += ' The project list could not be read, so this may be incomplete.';
  return text;
}

function renderRuntimeCard(c) {
  return '' +
  '<div class="bg-surface-card rounded-lg border border-gray-700/50 p-4">' +
    '<div class="flex items-center justify-between flex-wrap gap-2">' +
      '<div class="flex items-center gap-2">' +
        availabilityDot(c.available) +
        '<span class="text-sm font-medium text-gray-200">' + escapeHtml(c.label) + '</span>' +
        (c.active ? ACTIVE_BADGE : '') +
      '</div>' +
      '<div class="flex items-center gap-2 max-md:flex-wrap">' +
        '<button type="button" class="sova-btn sova-btn-primary"' + actionAttrs('connections-runtime-validate', [c.id]) + '>Validate</button>' +
        '<button type="button" class="sova-btn sova-btn-success"' + actionAttrs('connections-runtime-activate', [c.id]) + '>Activate</button>' +
      '</div>' +
    '</div>' +
    '<p class="text-xs text-gray-500 mt-2">' + escapeHtml(c.detail || '') + '</p>' +
    '<p class="text-xs mt-1" id="result-runtime-' + c.id + '"></p>' +
  '</div>';
}

/* The reconnect block is a single shared control (one claude-code card owns
   it), so its two buttons and status line are flipped through these helpers
   rather than mutated ad hoc at each of the start/poll/cancel call sites.
   All three tolerate a missing block: it is not rendered at all when the
   deployment routes Claude Code through Vertex/Bedrock. */
function setReconnectStatus(text) {
  var el = document.getElementById('reconnect-status-text');
  if (el) el.textContent = text;
}

function setReconnectRunning(running) {
  var start = document.getElementById('reconnect-start-btn');
  var cancel = document.getElementById('reconnect-cancel-btn');
  if (!start || !cancel) return;
  start.classList.toggle('hidden', running);
  cancel.classList.toggle('hidden', !running);
}

export function init() {
  /* The shared driver (reconnect-flow.js) runs the claude login; this page only renders its state. */
  claudeFlow = createReconnectFlow({
    flow: 'claude',
    onState: function (state) {
      setReconnectRunning(state.phase === 'running');
      setReconnectStatus(state.text);
    },
    onCompleted: loadCatalog,
  });
  registerActions({
    'connections-reconnect-start': function() { claudeFlow.start(); },
    'connections-reconnect-cancel': function() { claudeFlow.cancel(); },
  });
}
