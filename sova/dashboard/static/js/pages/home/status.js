// The Fleet Manager home page's live status: the summary bar and each project card's agent and queue counts, polled
// every 5 s, and the per-project slot sliders.

const POLL_MS = 5000;

function updateText(el, value) {
  if (!el) return;
  var s = String(value);
  if (el.textContent !== s) el.textContent = s;
}

var _slotDebounce = {};

function updateSlots(slug, value) {
  if (_slotDebounce[slug]) clearTimeout(_slotDebounce[slug]);
  _slotDebounce[slug] = setTimeout(function() {
    fetch('/api/fleet-manager/projects/' + encodeURIComponent(slug) + '/slots', {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ value: value })
    }).catch(function(err) {
      console.error('Slot update failed:', err);
    });
  }, 300);
}

function loadFleetStatus() {
  fetch('/api/fleet-manager/status')
    .then(function(r) { return r.json(); })
    .then(function(data) {
      // Update summary
      var activeEl = document.getElementById('summary-active');
      var slotsEl = document.getElementById('summary-slots');
      var queuedEl = document.getElementById('summary-queued');
      var crEl = document.getElementById('summary-cr');

      updateText(activeEl, data.total_active_agents);
      updateText(slotsEl, data.total_max_slots);
      updateText(queuedEl, data.total_queued);
      if (crEl) {
        // Remaining capacity, not consumption. "No limit" only when the server says every read limit is
        // unlimited; a total of 0 can also mean no project's config could be read.
        var crLimit = data.global_coderabbit_limit;
        updateText(crEl, data.global_coderabbit_unlimited ? 'No limit'
          : crLimit === 0 ? 'No data'
          : Math.max(crLimit - data.global_coderabbit_used, 0) + ' of ' + crLimit + ' available');
        setColorClasses(crEl, data.global_coderabbit_can_create ? 'text-accent-green' : 'text-accent-red');
      }

      // Track known slugs for stale card removal
      var knownSlugs = new Set();
      var projects = data.projects || [];
      for (var i = 0; i < projects.length; i++) {
        knownSlugs.add(projects[i].slug);
      }

      // Remove orphaned cards
      var cards = document.querySelectorAll('[data-project]');
      for (var j = 0; j < cards.length; j++) {
        if (!knownSlugs.has(cards[j].dataset.project)) {
          cards[j].remove();
        }
      }

      // Update per-project stats
      for (var k = 0; k < projects.length; k++) {
        var p = projects[k];
        var statsEl = document.querySelector('[data-stats="' + CSS.escape(p.slug) + '"]');
        if (!statsEl) continue;

        var agentColor = p.active_agents > 0 ? 'text-accent-green' : 'text-gray-500';
        var queueColor = p.queued_tasks > 0 ? 'text-accent-yellow' : 'text-gray-500';

        statsEl.innerHTML =
          '<span class="' + agentColor + '" data-tooltip="Active agents">' +
            escapeHtml(p.active_agents + '/' + p.max_concurrent) + ' agents</span>' +
          '<span class="' + queueColor + '" data-tooltip="Queued tasks">' +
            escapeHtml(p.queued_tasks) + ' queued</span>';

        if (p.error) {
          statsEl.innerHTML += '<span class="text-accent-red text-xs" data-tooltip="' + escapeHtml(p.error) + '" data-tooltip-wide>error</span>';
        }

        // Sync slider value (avoid overwriting during user interaction)
        var slider = document.querySelector('[data-slot-slider="' + CSS.escape(p.slug) + '"]');
        if (slider && document.activeElement !== slider) {
          slider.value = p.max_concurrent;
          var label = slider.nextElementSibling;
          if (label) label.textContent = p.max_concurrent;
        }
      }
    })
    .catch(function(err) {
      console.error('Fleet status poll failed:', err);
    });
}

// The slider's label follows it as it moves; the new value is saved once it is let go.
function bindSlotSliders() {
  var fleetGrid = document.getElementById('fleet-grid');
  if (!fleetGrid) {
    // Without it no slot change would ever be saved, with nothing on screen to say so.
    console.error('home page: #fleet-grid is missing, so the slot sliders are not bound');
    return;
  }
  fleetGrid.addEventListener('input', function(e) {
    var slider = e.target.closest('[data-slot-slider]');
    if (!slider) return;
    var label = slider.nextElementSibling;
    if (label) label.textContent = slider.value;
  });
  fleetGrid.addEventListener('change', function(e) {
    var slider = e.target.closest('[data-slot-slider]');
    if (slider) updateSlots(slider.dataset.slotSlider, parseInt(slider.value));
  });
}

// The poll runs whether or not the tab is visible, as the page's inline script did before it moved here (#1278).
export function init() {
  bindSlotSliders();
  loadFleetStatus();
  setInterval(loadFleetStatus, POLL_MS);
}
