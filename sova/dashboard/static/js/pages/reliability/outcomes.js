// The Reliability page's outcome sections: success rate by role, spend on completing and non-completing runs, and the
// failure taxonomy, each for the selected time window.

export function renderEmpty(containerId, message) {
  var el = document.getElementById(containerId);
  if (el) el.innerHTML = emptyStateHtml(message);
}

export async function loadSuccessByRole(days) {
  try {
    var rows = await fetchAPI(apiUrl('/reliability/success-by-role?days=' + days));
    if (rows.length === 0) {
      renderEmpty('success-by-role', 'No terminal runs in the last ' + days + ' days');
      return;
    }
    document.getElementById('success-by-role').innerHTML = `<table class="w-full text-sm">
      <thead><tr class="text-gray-500 text-xs uppercase">
        <th class="text-left pb-2">Role</th>
        <th class="text-left pb-2">Success Rate</th>
        <th class="text-right pb-2">Done</th>
        <th class="text-right pb-2">Failures</th>
        <th class="text-right pb-2">Paused by SOVA</th>
        <th class="text-right pb-2">Stopped by you</th>
        <th class="text-right pb-2">Total</th>
      </tr></thead>
      <tbody>${rows.map(function(row) {
        // success / (success + failures): halted runs are reported beside the rate, not in it.
        var pct = (row.success_rate || 0) * 100;
        var barColor = row.insufficient_data ? 'bg-gray-500' : (pct >= 70 ? 'bg-accent-green' : (pct >= 40 ? 'bg-accent-yellow' : 'bg-red-500'));
        var rateLabel = row.insufficient_data
          ? '<span class="text-gray-500 text-xs">too few runs (' + (row.done + row.failures) + ')</span>'
          : pct.toFixed(1) + '%';
        return `<tr class="border-t border-gray-700/30">
          <td class="py-2 text-accent">${escapeHtml(row.role)}</td>
          <td class="py-2">
            <div class="flex items-center gap-2">
              <div class="w-32 h-2 rounded bg-gray-700/50 overflow-hidden shrink-0">
                <div class="${barColor} h-full" style="width: ${Math.max(pct, 2)}%"></div>
              </div>
              ${rateLabel}
            </div>
          </td>
          <td class="py-2 text-right text-accent-green">${row.done}</td>
          <td class="py-2 text-right text-red-400">${row.failures}</td>
          <td class="py-2 text-right text-gray-400">${esc(row.paused_by_sova)}</td>
          <td class="py-2 text-right text-gray-400">${esc(row.stopped_by_user)}</td>
          <td class="py-2 text-right text-gray-400">${row.total_runs}</td>
        </tr>`;
      }).join('')}</tbody>
    </table>`;
  } catch (err) {
    renderSectionError('success-by-role', 'Failed to load success rate by role');
    console.error('Failed to load success-by-role:', err);
  }
}

var _spendCardSeq = 0;

// Built detached so the markup returned already holds the figures (statCardHtml emits '--' placeholders).
function renderSpendCard(title, bucket) {
  var cost = parseFloat(bucket.cost_usd || 0);
  var tokensIn = parseInt(bucket.tokens_in || 0, 10);
  var tokensOut = parseInt(bucket.tokens_out || 0, 10);
  var valueId = 'spend-card-' + (++_spendCardSeq);
  var holder = document.createElement('div');
  holder.innerHTML = statCardHtml(title, valueId, {size: 'md', valueClass: 'text-accent-green', detailId: valueId + '-detail'});
  holder.querySelector('#' + valueId).textContent = '$' + cost.toFixed(2);
  var detail = holder.querySelector('#' + valueId + '-detail');
  detail.textContent = bucket.run_count + ' run' + (bucket.run_count === 1 ? '' : 's');
  var tokens = detail.cloneNode(false);
  tokens.removeAttribute('id');
  tokens.textContent = formatTokenCount(tokensIn) + ' in / ' + formatTokenCount(tokensOut) + ' out tok';
  detail.after(tokens);
  return holder.innerHTML;
}

export async function loadSpendByOutcome(days) {
  try {
    var data = await fetchAPI(apiUrl('/reliability/spend-by-outcome?days=' + days));
    if (data.completing.run_count === 0 && data.non_completing.run_count === 0) {
      renderEmpty('spend-by-outcome', 'No terminal runs in the last ' + days + ' days');
      return;
    }
    var nonCompletingLabel = 'Non-Completing (' + (data.non_completing_statuses || []).join('/') + ')';
    document.getElementById('spend-by-outcome').innerHTML =
      renderSpendCard('Completing (done)', data.completing) +
      renderSpendCard(nonCompletingLabel, data.non_completing);
  } catch (err) {
    renderSectionError('spend-by-outcome', 'Failed to load spend by outcome');
    console.error('Failed to load spend-by-outcome:', err);
  }
}

export async function loadFailureTaxonomy(days) {
  try {
    var rows = await fetchAPI(apiUrl('/reliability/failure-taxonomy?days=' + days));
    if (rows.length === 0) {
      renderEmpty('failure-taxonomy', 'No failures in the last ' + days + ' days');
      return;
    }
    var maxCount = Math.max.apply(null, rows.map(function(r) { return r.count; }));
    document.getElementById('failure-taxonomy').innerHTML = `<table class="w-full text-sm">
      <thead><tr class="text-gray-500 text-xs uppercase">
        <th class="text-left pb-2">Cause</th>
        <th class="text-left pb-2">Share</th>
        <th class="text-right pb-2">Count</th>
        <th class="text-left pb-2">Top Failing Step</th>
      </tr></thead>
      <tbody>${rows.map(function(row) {
        var pct = (row.count / maxCount) * 100;
        return `<tr class="border-t border-gray-700/30">
          <td class="py-2 text-accent">${escapeHtml(row.cause)}</td>
          <td class="py-2">
            <div class="w-32 h-2 rounded bg-gray-700/50 overflow-hidden">
              <div class="bg-red-500 h-full" style="width: ${Math.max(pct, 2)}%"></div>
            </div>
          </td>
          <td class="py-2 text-right text-gray-400">${row.count}</td>
          <td class="py-2 text-gray-500">${row.top_failing_step ? escapeHtml(row.top_failing_step) : '--'}</td>
        </tr>`;
      }).join('')}</tbody>
    </table>`;
  } catch (err) {
    renderSectionError('failure-taxonomy', 'Failed to load failure taxonomy');
    console.error('Failed to load failure-taxonomy:', err);
  }
}
