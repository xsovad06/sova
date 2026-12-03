// The Connections page's card buttons: validate, activate and test an AI provider, validate and activate a coding
// agent, and save a provider's API key.

import { registerActions } from '../../components/actions.js';
import { loadCatalog } from './catalog.js';

/* Request body shared by the validate/activate/test LLM calls: all three read
   the same per-card model and api base inputs. */
function llmPayload(id) {
  var model = (document.getElementById('model-' + id) || {}).value || '';
  var apiBase = (document.getElementById('apibase-' + id) || {}).value || '';
  return JSON.stringify({provider: id, model: model, api_base: apiBase});
}

function showResult(elId, ok, detail) {
  var el = document.getElementById(elId);
  if (!el) return;
  el.className = 'text-xs mt-1 ' + (ok ? 'text-accent-green' : 'text-red-400');
  el.textContent = detail || (ok ? 'OK' : 'Failed');
}

async function validateLLM(id) {
  try {
    var data = await fetchAPI(apiUrl('/connections/llm/validate'), {
      method: 'POST',
      headers: jsonCsrfHeaders(),
      body: llmPayload(id),
    });
    showResult('result-llm-' + id, data.ok, data.detail);
  } catch (e) {
    showResult('result-llm-' + id, false, e.message);
  }
}

async function activateLLM(id) {
  try {
    var res = await fetch(apiUrl('/connections/llm/activate'), {
      method: 'POST',
      headers: jsonCsrfHeaders(),
      body: llmPayload(id),
    });
    if (!res.ok) {
      showResult('result-llm-' + id, false, await getErrorDetail(res, 'Activation failed'));
      return;
    }
    var data = await res.json();
    if (data.status === 'ok') {
      showToast(data.provider + ' activated', 'success');
      loadCatalog();
    } else {
      showResult('result-llm-' + id, false, data.detail || 'Activation failed');
    }
  } catch (e) {
    showResult('result-llm-' + id, false, e.message);
  }
}

async function testLLM(id) {
  showResult('result-llm-' + id, true, 'Running test call...');
  try {
    var res = await fetch(apiUrl('/connections/llm/test'), {
      method: 'POST',
      headers: jsonCsrfHeaders(),
      body: llmPayload(id),
    });
    if (!res.ok) {
      showResult('result-llm-' + id, false, await getErrorDetail(res, 'Test call failed'));
      return;
    }
    var data = await res.json();
    if (data.ok) {
      showResult('result-llm-' + id, true, 'Reply: "' + data.text + '" (model ' + data.model + ', $' + parseFloat(data.cost_usd || 0).toFixed(4) + ')');
    } else {
      showResult('result-llm-' + id, false, data.detail || 'Test call failed');
    }
  } catch (e) {
    showResult('result-llm-' + id, false, e.message);
  }
}

async function validateRuntime(id) {
  try {
    var data = await fetchAPI(apiUrl('/connections/runtime/validate'), {
      method: 'POST',
      headers: jsonCsrfHeaders(),
      body: JSON.stringify({runtime: id}),
    });
    showResult('result-runtime-' + id, data.ok, data.detail);
  } catch (e) {
    showResult('result-runtime-' + id, false, e.message);
  }
}

async function activateRuntime(id) {
  try {
    var res = await fetch(apiUrl('/connections/runtime/activate'), {
      method: 'POST',
      headers: jsonCsrfHeaders(),
      body: JSON.stringify({runtime: id}),
    });
    if (!res.ok) {
      showResult('result-runtime-' + id, false, await getErrorDetail(res, 'Activation failed'));
      return;
    }
    var data = await res.json();
    if (data.status === 'ok') {
      showToast(data.runtime + ' activated', 'success');
      loadCatalog();
    } else {
      showResult('result-runtime-' + id, false, data.detail || 'Activation failed');
    }
  } catch (e) {
    showResult('result-runtime-' + id, false, e.message);
  }
}

async function saveApiKey(providerId) {
  var input = document.getElementById('apikey-' + providerId);
  if (!input || !input.value) {
    showToast('Enter a key first', 'warning');
    return;
  }
  try {
    var res = await fetch(apiUrl('/settings/config'), {
      method: 'POST',
      headers: jsonCsrfHeaders(),
      body: JSON.stringify({key: 'llm.api_key', value: input.value, provider: providerId}),
    });
    if (!res.ok) {
      showToast(await getErrorDetail(res, 'Failed to save key'), 'error');
      return;
    }
    var data = await res.json();
    if (data.error) {
      showToast(data.error, 'error');
    } else {
      showToast(data.warning || 'API key saved', data.warning ? 'warning' : 'success');
      input.value = '';
      loadCatalog();
    }
  } catch (e) {
    showToast('Failed to save key: ' + e.message, 'error');
  }
}

export function init() {
  registerActions({
    'connections-llm-validate': function(el, e, id) { validateLLM(id); },
    'connections-llm-activate': function(el, e, id) { activateLLM(id); },
    'connections-llm-test': function(el, e, id) { testLLM(id); },
    'connections-runtime-validate': function(el, e, id) { validateRuntime(id); },
    'connections-runtime-activate': function(el, e, id) { activateRuntime(id); },
    'connections-save-api-key': function(el, e, providerId) { saveApiKey(providerId); },
  });
}
