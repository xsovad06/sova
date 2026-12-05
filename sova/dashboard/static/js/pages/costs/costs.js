// The Costs page: the summary and energy cards, the 14-day chart and the cost tables (by routing reason, issue, phase
// and model), each loaded once and failing on its own, and the header's per-issue spending limit.

function setElementError(elementId, errorText) {
  var el = document.getElementById(elementId);
  if (!el) return;
  el.textContent = errorText;
  setColorClasses(el, 'text-red-400');
}

// A summary figure with an estimated share reads "~$" and says how much of it was estimated; one without reads "$".
function setCostFigure(elementId, costUsd, estimatedUsd) {
  var el = document.getElementById(elementId);
  var cost = parseFloat(costUsd || 0);
  var estimated = parseFloat(estimatedUsd || 0);
  el.textContent = (estimated > 0 ? '~$' : '$') + cost.toFixed(2);
  if (estimated > 0) {
    el.setAttribute('data-tooltip', 'Includes $' + estimated.toFixed(2) + ' estimated from token counts');
  } else {
    el.removeAttribute('data-tooltip');
  }
}

async function loadSummary() {
  try {
    // "Today" starts at midnight in the browser's zone; an unreadable zone falls back to the server's UTC day.
    var zone = 'UTC';
    try { zone = Intl.DateTimeFormat().resolvedOptions().timeZone || 'UTC'; } catch (e) { /* keep UTC */ }
    var summary = await fetchAPI(apiUrl('/costs/summary?tz=' + encodeURIComponent(zone)));
    var totalEl = document.getElementById('cost-total');
    setCostFigure('cost-total', summary.total_cost_usd, summary.estimated_cost_usd);
    // A reload after a failed one: setElementError() left the value red.
    setColorClasses(totalEl, 'text-accent-green');
    setCostFigure('cost-today', summary.today_cost_usd, summary.today_estimated_cost_usd);
    setCostFigure('cost-7d', summary.rolling_7d_usd, summary.rolling_7d_estimated_usd);
    document.getElementById('cost-invocations').textContent = summary.total_invocations;
    var tokensSaved = parseInt(summary.tokens_saved || 0, 10);
    document.getElementById('cost-tokens-saved').textContent = formatTokenCount(tokensSaved) + ' tok';
    // Spend SOVA priced itself from token counts (a metered Codex run) rather than read from the provider.
    var estimatedUsd = parseFloat(summary.estimated_cost_usd || 0);
    document.getElementById('cost-total-detail').textContent = estimatedUsd > 0 ? 'incl. ~$' + estimatedUsd.toFixed(2) + ' estimated' : '';
    var savingsUsd = parseFloat(summary.compression_savings_usd || 0);
    document.getElementById('cost-savings-detail').textContent = savingsUsd > 0 ? '~$' + savingsUsd.toFixed(2) + ' saved' : '';
  } catch (err) {
    setElementError('cost-total', 'Error');
    console.error('Failed to load cost summary:', err);
  }
}

async function loadEnergy() {
  try {
    var energy = await fetchAPI(apiUrl('/resources/energy/total'));
    var ewh = parseFloat(energy.total_energy_wh || 0);
    var energyEl = document.getElementById('cost-energy');
    energyEl.textContent = ewh >= 1 ? ewh.toFixed(2) + ' Wh' : (ewh * 1000).toFixed(1) + ' mWh';
    setColorClasses(energyEl, 'text-accent-purple');
    var co2g = parseFloat(energy.total_co2_grams || 0);
    var co2El = document.getElementById('cost-co2');
    co2El.textContent = co2g >= 1 ? co2g.toFixed(2) + ' g' : (co2g * 1000).toFixed(1) + ' mg';
    setColorClasses(co2El, 'text-accent-purple');
    if (energy.run_count > 0) {
      document.getElementById('cost-energy-detail').textContent = energy.run_count + ' runs tracked';
      document.getElementById('cost-co2-detail').textContent = energy.run_count + ' runs tracked';
    }
  } catch (err) {
    setElementError('cost-energy', 'Error');
    setElementError('cost-co2', 'Error');
    var detail1 = document.getElementById('cost-energy-detail');
    if (detail1) detail1.textContent = '';
    var detail2 = document.getElementById('cost-co2-detail');
    if (detail2) detail2.textContent = '';
    console.error('Failed to load energy data:', err);
  }
}

async function loadDailyChart() {
  try {
    var daily = await fetchAPI(apiUrl('/costs/daily'));
    var maxCost = Math.max(...daily.map(d => parseFloat(d.cost_usd || 0)), 0.01);
    document.getElementById('daily-chart').innerHTML = daily.length === 0
      ? emptyStateHtml('No cost data')
      : `<div class="flex gap-1 h-32">
          ${daily.map(d => {
            const pct = (parseFloat(d.cost_usd || 0) / maxCost) * 100;
            const approx = parseFloat(d.estimated_cost_usd || 0) > 0 ? '~' : '';
            return `<div class="flex flex-col items-center flex-1 group">
              <div class="flex-1 flex flex-col items-center justify-end w-full">
                <span class="text-xs text-gray-500 opacity-0 group-hover:opacity-100 transition-opacity mb-1">${approx}$${parseFloat(d.cost_usd || 0).toFixed(2)}</span>
                <div class="w-full bg-accent/70 rounded-t transition-all" style="height: ${Math.max(pct, 2)}%"></div>
              </div>
              <span class="text-xs text-gray-600 mt-1">${escapeHtml(d.date.substring(5))}</span>
            </div>`;
          }).join('')}
        </div>`;
  } catch (err) {
    renderSectionError('daily-chart', 'Failed to load daily costs');
    console.error('Failed to load daily chart:', err);
  }
}

async function loadCostTable(endpoint, containerId, keyField, emptyMessage) {
  try {
    var data = await fetchAPI(apiUrl(endpoint));
    var container = document.getElementById(containerId);
    if (data.length === 0) {
      container.innerHTML = emptyStateHtml(emptyMessage);
    } else {
      container.innerHTML = renderCostTable(data, keyField);
    }
  } catch (err) {
    renderSectionError(containerId, 'Failed to load data');
    console.error('Failed to load ' + containerId + ':', err);
  }
}

async function loadCosts() {
  await Promise.all([
    loadSummary(),
    loadEnergy(),
    loadDailyChart(),
    loadCostTable('/costs/by-issue', 'by-issue', 'issue', 'No data'),
    loadCostTable('/costs/by-phase', 'by-phase', 'phase', 'No data'),
    loadCostTable('/costs/by-model', 'by-model', 'model', 'No data'),
    loadCostTable('/costs/by-routing', 'by-routing', 'reason', 'No routing data yet'),
  ]);
}

// A cost with an estimated share (priced by SOVA from token counts, not reported by the provider) reads "~$".
function renderCost(row) {
  var cost = '$' + parseFloat(row.cost_usd || 0).toFixed(2);
  var estimated = parseFloat(row.estimated_cost_usd || 0);
  if (estimated <= 0) return cost;
  return `<span data-tooltip="Includes $${estimated.toFixed(2)} estimated from token counts">~${cost}</span>`;
}

function renderCostTable(data, keyField) {
  return `<table class="w-full text-sm">
    <thead><tr class="text-gray-500 text-xs uppercase">
      <th class="text-left pb-2">${keyField}</th><th class="text-right pb-2">Cost</th>
      <th class="text-right pb-2">Count</th>
    </tr></thead>
    <tbody>${data.map(row => `<tr class="border-t border-gray-700/30">
      <td class="py-1.5 text-accent">${escapeHtml(row[keyField])}</td>
      <td class="py-1.5 text-right text-accent-green">${renderCost(row)}</td>
      <td class="py-1.5 text-right text-gray-400">${row.count || row.invocations || 0}</td>
    </tr>`).join('')}</tbody>
  </table>`;
}

export function init() {
  // Header stepper for agent.max_issue_budget (settingStepper in core/setting-controls.js): steps of 5 USD, never
  // below 5.
  mountSettingControls(document);
  loadCosts();
}
