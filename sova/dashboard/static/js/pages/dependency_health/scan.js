// The Dependency Health page's scan state: which panel shows (off, scanning, no manifests, results), the summary
// cards and health bar, the header Scanning switch and the Rescan button.

import { registerActions } from '../../components/actions.js';
import { renderPackageTable, setPackages } from './table.js';

// The header switch's control, set by init().
var _scanControls = {};

// One scan at a time: the switch's onSaved and the Rescan button both start one, and the server has no lock.
var _scanInFlight = null;

// The page states are mutually exclusive: show one, hide the rest.
function showState(id) {
  ['disabled-state', 'loading-state', 'empty-state', 'content-section'].forEach(function(state) {
    document.getElementById(state).classList.toggle('hidden', state !== id);
  });
}

function renderSummary(snapshot) {
  document.getElementById('stat-total').textContent = snapshot.total;
  document.getElementById('stat-up-to-date').textContent = snapshot.up_to_date;
  document.getElementById('stat-major-behind').textContent = snapshot.major_behind;
  document.getElementById('stat-deprecated').textContent = snapshot.deprecated;
  document.getElementById('stat-vulnerable').textContent = snapshot.vulnerable;
  document.getElementById('stat-stale').textContent = snapshot.stale;

  var pct = snapshot.health_percent;
  document.getElementById('health-percent-label').textContent = pct + '%';
  var fill = document.getElementById('health-bar-fill');
  fill.style.width = pct + '%';
  fill.className = 'h-full rounded-full transition-all ' + (pct >= 80 ? 'bg-accent-green' : pct >= 50 ? 'bg-accent-yellow' : 'bg-accent-red');

  var generated = snapshot.generated_at ? new Date(snapshot.generated_at).toLocaleString() : '';
  document.getElementById('generated-at-label').textContent = generated ? 'Scanned ' + generated : '';

  var warning = document.getElementById('truncated-warning');
  if (snapshot.truncated) {
    warning.textContent = 'Scan truncated: ' + snapshot.truncated_count + ' package(s) were not scanned (per-ecosystem limit reached).';
    warning.classList.remove('hidden');
  } else {
    warning.classList.add('hidden');
  }
}

async function loadAll() {
  try {
    // A save that completes while this request is in flight makes its answer stale for the header switch.
    var savesBefore = settingSaveCount();
    var snapshot = await fetchAPI(apiUrl('/dependency-health/snapshot'));
    var scanSwitch = _scanControls['dependency_health.enabled'];
    if (scanSwitch && settingSaveCount() === savesBefore) scanSwitch.sovaSetValue(!!snapshot.enabled);
    document.getElementById('refresh-btn').disabled = !snapshot.enabled || !!_scanInFlight;
    if (!snapshot.enabled) {
      showState('disabled-state');
      return;
    }
    if (snapshot.total === 0 && snapshot.ecosystems.length === 0) {
      showState('empty-state');
      return;
    }
    showState('content-section');
    renderSummary(snapshot);

    var pkgData = await fetchAPI(apiUrl('/dependency-health/packages'));
    setPackages(pkgData.packages || []);
    renderPackageTable();
  } catch (err) {
    console.error('Failed to load dependency health:', err);
    document.getElementById('package-table').innerHTML = '<p class="text-red-400 text-sm">Failed to load dependency health data</p>';
  }
}

function refreshSnapshot() {
  if (_scanInFlight) return _scanInFlight;
  var btn = document.getElementById('refresh-btn');
  btn.disabled = true;
  btn.textContent = 'Scanning...';
  // The off panel must not keep claiming scanning is off while the scan the switch just started runs.
  showState('loading-state');
  _scanInFlight = (async function() {
    try {
      await fetchAPI(apiUrl('/dependency-health/refresh'), {method: 'POST'});
    } catch (err) {
      console.error('Failed to refresh dependency health:', err);
      showToast('Scan failed: ' + (err && err.message ? err.message : err), 'error');
    }
    btn.textContent = 'Rescan';
    _scanInFlight = null;
    await loadAll();  // disables Rescan again while scanning is off
  })();
  return _scanInFlight;
}

export function init() {
  // The header switch (settingSwitch in core/setting-controls.js) saves dependency_health.enabled, which every
  // snapshot request reads: switching it on starts a scan, switching it off shows the off state.
  _scanControls = mountSettingControls(document, {
    'dependency_health.enabled': {
      onSaved: function(on) { if (on) refreshSnapshot(); else loadAll(); },
    },
  });
  registerActions({
    'dependency-health-rescan': function() { refreshSnapshot(); },
  });
  loadAll();
}
