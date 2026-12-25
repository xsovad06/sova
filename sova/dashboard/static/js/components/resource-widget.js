/* SOVA Dashboard: Resource monitoring floating widget */

(function () {
  'use strict';

  var POLL_INTERVAL = 5000;
  var CROSS_PROJECT_POLL_INTERVAL = 10000;
  var MAX_BACKOFF = 30000;
  var STALE_THRESHOLD = 30000; // 30s before showing stale indicator
  var HISTORY_MAX = 60; // 5 minutes at 5s intervals
  var STORAGE_KEY = 'sova-resource-widget-expanded';

  var cpuHistory = [];
  var memHistory = [];
  var consecutiveErrors = 0;
  var lastSuccessTime = Date.now();
  var crossProjectData = null;
  var prevCrossProjectJSON = '';

  function init() {
    var widget = document.getElementById('resource-widget');
    if (!widget) return;

    // Uses global initWidgetToggle(toggleId, panelId, storageKey) from core/storage.js
    initWidgetToggle('resource-widget-toggle', 'resource-widget-panel', STORAGE_KEY);
    watchSparklineSize();

    seedHistory().then(function () {
      schedulePoll();
    });
    scheduleCrossProjectPoll(true);
  }

  async function seedHistory() {
    try {
      var history = await fetchAPI(apiUrl('/resources/system/history'));
      if (Array.isArray(history)) {
        for (var i = 0; i < history.length; i++) {
          cpuHistory.push(history[i].cpu_percent);
          memHistory.push(history[i].memory_percent);
        }
        if (cpuHistory.length > HISTORY_MAX) cpuHistory.splice(0, cpuHistory.length - HISTORY_MAX);
        if (memHistory.length > HISTORY_MAX) memHistory.splice(0, memHistory.length - HISTORY_MAX);

        if (cpuHistory.length >= 2) redrawSparklines();
      }
    } catch (_e) {
      // History endpoint unavailable; start with empty charts
    }
  }

  function getBackoffDelay() {
    if (consecutiveErrors === 0) return POLL_INTERVAL;
    return Math.min(POLL_INTERVAL * Math.pow(2, consecutiveErrors), MAX_BACKOFF);
  }

  function schedulePoll() {
    setTimeout(async function () {
      if (document.hidden) {
        schedulePoll();
        return;
      }
      await poll();
      schedulePoll();
    }, getBackoffDelay());
  }

  async function poll() {
    var widget = document.getElementById('resource-widget');
    if (!widget) return;

    try {
      var data = await fetchAPI(apiUrl('/resources/system/metrics'));
    } catch (_e) {
      consecutiveErrors++;
      updateStaleIndicator(widget);
      return;
    }

    consecutiveErrors = 0;
    lastSuccessTime = Date.now();
    window._sovaSystemMetrics = { data: data, ts: Date.now() };

    if (!data.available) {
      widget.style.display = 'none';
      return;
    }
    widget.style.display = '';
    updateStaleIndicator(widget);

    updateIndicator(data);
    updatePanel(data);
    updateSparklines(data);
  }

  function updateStaleIndicator(widget) {
    var isStale = (Date.now() - lastSuccessTime) > STALE_THRESHOLD;
    var panel = document.getElementById('resource-widget-panel');
    if (panel) {
      panel.classList.toggle('opacity-50', isStale);
    }
    var dot = document.getElementById('resource-widget-dot');
    if (dot) {
      dot.classList.toggle('opacity-50', isStale);
    }
  }

  function updateIndicator(data) {
    var dot = document.getElementById('resource-widget-dot');
    var label = document.getElementById('resource-widget-label');
    if (!dot || !label) return;

    var agentCount = data.agent_slots.used;

    dot.className = 'resource-widget-dot ' + machineDotClass(data.system);
    label.textContent = agentCount + ' agent' + (agentCount !== 1 ? 's' : '');
  }

  var DOT_CLASSES = ['resource-dot-green', 'resource-dot-yellow', 'resource-dot-red'];

  // The worst of CPU load, the memory guard's verdict and the kernel's own level, which the dot shows even when the
  // guard is off or does not act on it.
  function machineDotClass(sys) {
    return DOT_CLASSES[Math.max(
      cpuSeverity(sys.cpu_percent), memorySeverity(sys.memory_pressure), memorySeverity(sys.kernel_pressure)
    )];
  }

  // 0 below 60%, 1 from 60 to 85%, 2 from 85%
  function cpuSeverity(cpu) {
    if (cpu == null || cpu < 60) return 0;
    return cpu < 85 ? 1 : 2;
  }

  function memorySeverity(level) {
    if (level === 'critical') return 2;
    return level === 'warning' ? 1 : 0;
  }

  // Any other level ("unknown", from every system but macOS) hides the row.
  var KERNEL_PRESSURE = {
    normal: { label: 'Normal', color: 'text-accent-green' },
    warning: { label: 'Warning', color: 'text-accent-yellow' },
    critical: { label: 'Critical', color: 'text-accent-red' },
  };

  function updateMemoryRows(sys) {
    var pressure = KERNEL_PRESSURE[sys.kernel_pressure];
    var pressureVal = document.getElementById('rw-pressure-val');
    pressureVal.textContent = pressure ? pressure.label : '--';
    pressureVal.className = 'text-xs' + (pressure ? ' ' + pressure.color : '');
    document.getElementById('rw-pressure-row').classList.toggle('hidden', !pressure);

    // No total or percentage: macOS grows the swap file as it needs to. Zero is a reading; null is not.
    var swap = sys.swap_used_bytes;
    setText('rw-swap-val', swap != null ? (swap / 1073741824).toFixed(1) + ' GB' : '--');
    document.getElementById('rw-swap-row').classList.toggle('hidden', swap == null);
  }

  function updatePanel(data) {
    var sys = data.system;

    setText('rw-cpu-val', formatCpuPercent(sys.cpu_percent));
    setText('rw-cpu-cores', sys.cpu_count != null ? sys.cpu_count + ' cores' : '');

    if (sys.memory_used_bytes != null && sys.memory_total_bytes != null) {
      setText('rw-mem-val', fmtBytes(sys.memory_used_bytes) + ' / ' + fmtBytes(sys.memory_total_bytes));
      setText('rw-mem-pct', sys.memory_percent != null ? sys.memory_percent.toFixed(1) + '%' : '');
    } else {
      setText('rw-mem-val', '--');
      setText('rw-mem-pct', '');
    }

    updateMemoryRows(sys);

    var loadRow = document.getElementById('rw-load-row');
    if (loadRow) {
      if (sys.load_avg) {
        loadRow.classList.remove('hidden');
        setText('rw-load-val', sys.load_avg.map(function (v) { return v.toFixed(2); }).join(', '));
      } else {
        loadRow.classList.add('hidden');
      }
    }

    // Same running and limit numbers as the Agents page's "N of M agents running".
    setText('rw-slots-val', data.agent_slots.used + ' of ' + data.agent_slots.max + ' running');

    // Agent table
    var tbody = document.getElementById('rw-agent-tbody');
    if (tbody) {
      if (data.agents.length === 0) {
        // Not emptyStateHtml(): its page-level padding would make this compact widget row several times taller.
        tbody.innerHTML = '<tr><td colspan="4" class="text-center text-gray-500 py-2 text-xs">No agents running</td></tr>';
      } else {
        tbody.innerHTML = data.agents.map(function (a) {
          // The header carries the unit ("CPU (cores)"), so each row shows only the number.
          var cpu = formatCpuCoresValue(a.cpu_percent);
          var mem = a.memory_rss_bytes != null ? fmtBytes(a.memory_rss_bytes) : '--';
          return '<tr class="border-t border-gray-700/30">' +
            '<td class="py-1.5 px-2 text-xs">#' + escapeHtml(String(a.issue)) + '</td>' +
            '<td class="py-1.5 px-2 text-xs"><span class="sova-badge ' + roleColor(a.role, a.pipeline_variant).badge + '">' + escapeHtml(formatRole(a.role, a.pipeline_variant)) + '</span></td>' +
            '<td class="py-1.5 px-2 text-xs text-right whitespace-nowrap">' + cpu + '</td>' +
            '<td class="py-1.5 px-2 text-xs text-right whitespace-nowrap">' + mem + '</td>' +
            '</tr>';
        }).join('');
      }
    }
  }

  function updateSparklines(data) {
    var cpu = data.system.cpu_percent;
    var memPct = data.system.memory_percent;

    cpuHistory.push(cpu);
    memHistory.push(memPct);
    if (cpuHistory.length > HISTORY_MAX) cpuHistory.shift();
    if (memHistory.length > HISTORY_MAX) memHistory.shift();

    redrawSparklines();
  }

  // Draws both sparklines from the kept history; a collapsed panel is skipped (its canvases have no layout size).
  function redrawSparklines() {
    var panel = document.getElementById('resource-widget-panel');
    if (panel && panel.classList.contains('hidden')) return;
    drawSparkline('rw-spark-cpu', cpuHistory, 'rgb(137, 180, 250)', 'rgba(137, 180, 250, 0.15)');
    drawSparkline('rw-spark-mem', memHistory, 'rgb(166, 227, 161)', 'rgba(166, 227, 161, 0.15)');
  }

  // A canvas gets its layout size only once the panel opens (or the phone sheet holding it opens or changes width),
  // so redraw then rather than leaving it blank until the next poll. Without ResizeObserver, redraw after a toggle.
  function watchSparklineSize() {
    if (typeof ResizeObserver !== 'undefined') {
      var observer = new ResizeObserver(redrawSparklines);
      ['rw-spark-cpu', 'rw-spark-mem'].forEach(function (id) {
        var canvas = document.getElementById(id);
        if (canvas) observer.observe(canvas);
      });
      return;
    }
    var toggle = document.getElementById('resource-widget-toggle');
    if (toggle) toggle.addEventListener('click', function () { requestAnimationFrame(redrawSparklines); });
  }

  function drawSparkline(canvasId, values, strokeColor, fillColor) {
    var canvas = document.getElementById(canvasId);
    if (!canvas) return;
    // The canvas is fluid (CSS width 100%), so draw at the size it is laid out at, not its width attribute.
    // A hidden canvas has no layout size: skip it, the next draw after the panel opens fills it in.
    var w = canvas.clientWidth;
    var h = canvas.clientHeight;
    if (!w || !h) return;
    var dpr = window.devicePixelRatio || 1;
    var bufferW = Math.round(w * dpr);
    var bufferH = Math.round(h * dpr);
    // High-DPI: the drawing buffer has device pixels; resizing it clears the context's transform, so set it each time.
    if (canvas.width !== bufferW || canvas.height !== bufferH) {
      canvas.width = bufferW;
      canvas.height = bufferH;
    }
    var ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    ctx.clearRect(0, 0, w, h);
    if (values.length < 2) return;

    var max = 100; // percentage scale
    var stepX = w / (HISTORY_MAX - 1);
    var offsetX = (HISTORY_MAX - values.length) * stepX;

    // Build segments of non-null consecutive points
    var segments = [];
    var seg = [];
    for (var i = 0; i < values.length; i++) {
      if (values[i] != null) {
        seg.push({ x: offsetX + i * stepX, y: h - (values[i] / max) * h });
      } else {
        if (seg.length >= 2) segments.push(seg);
        seg = [];
      }
    }
    if (seg.length >= 2) segments.push(seg);

    for (var s = 0; s < segments.length; s++) {
      var pts = segments[s];
      ctx.beginPath();
      ctx.moveTo(pts[0].x, pts[0].y);
      for (var j = 1; j < pts.length; j++) {
        ctx.lineTo(pts[j].x, pts[j].y);
      }
      ctx.strokeStyle = strokeColor;
      ctx.lineWidth = 1.5;
      ctx.stroke();

      // Fill area
      ctx.lineTo(pts[pts.length - 1].x, h);
      ctx.lineTo(pts[0].x, h);
      ctx.closePath();
      ctx.fillStyle = fillColor;
      ctx.fill();
    }
  }

  function scheduleCrossProjectPoll(immediate) {
    var delay = immediate ? 0 : CROSS_PROJECT_POLL_INTERVAL;
    setTimeout(async function () {
      if (!document.hidden) {
        await pollCrossProject();
      }
      scheduleCrossProjectPoll(false);
    }, delay);
  }

  async function pollCrossProject() {
    try {
      crossProjectData = await fetchAPI(apiUrl('/resources/cross-project'));
    } catch (_e) {
      crossProjectData = null;
    }
    updateMachineSection();
  }

  // A hub request (one with a project slug) gets every hub project, its own included, so the section shows even
  // with a single project. A single-project dashboard lists only the other dashboards and hides the section without one.
  function isHub() {
    return Boolean(window.SOVA_PROJECT_SLUG);
  }

  function machineProjects(data) {
    if (!data) return [];
    var others = data.other_projects || [];
    if (!isHub()) return others;
    return (data.this_project ? [data.this_project] : []).concat(others);
  }

  function updateMachineSection() {
    var section = document.getElementById('rw-machine-section');
    var content = document.getElementById('rw-machine-content');
    if (!section || !content) return;

    var projects = machineProjects(crossProjectData);
    if (projects.length === 0) {
      section.classList.add('hidden');
      content.innerHTML = '';
      prevCrossProjectJSON = '';
      return;
    }

    var json = JSON.stringify(crossProjectData);
    if (json === prevCrossProjectJSON) return;
    prevCrossProjectJSON = json;

    section.classList.remove('hidden');
    var totals = crossProjectData.machine_totals;

    var html = machineRow('Projects', totals.project_count + (isHub() ? ' in this hub' : ' active')) +
      machineRow('Total agents', totals.total_agents_used + ' / ' + totals.total_agents_max) +
      machineRow('Agent CPU', formatCpuCores(totals.total_agent_cpu_percent)) +
      machineRow('Agent memory', fmtBytes(totals.total_agent_memory_bytes));

    var rows = machineProjectRows(projects);
    html += '<div class="mt-1.5 pt-1.5 border-t border-gray-700/30">';
    for (var i = 0; i < rows.length; i++) {
      html += '<div class="flex items-center justify-between gap-2 py-0.5">' +
        '<span class="text-xs text-gray-400 truncate min-w-0">' + escapeHtml(rows[i].label) + '</span>' +
        '<span class="text-xs text-gray-500 shrink-0">' + agentLabel(rows[i].agents) + '</span>' +
        '</div>';
    }
    html += '</div>';

    content.innerHTML = html;
  }

  // The project list is bounded so the popup's height does not grow with the size of a hub's registry: a list of at
  // most MAX_MACHINE_PROJECT_ROWS + 1 projects shows every one by name (busy first, then idle by name, so a single
  // idle project keeps its own name). A longer list shows MAX_MACHINE_PROJECT_ROWS busy projects (most agents
  // first) and one row for every other project, idle or not: never more than MAX_MACHINE_PROJECT_ROWS + 1 rows.
  var MAX_MACHINE_PROJECT_ROWS = 4;

  function projectAgentCount(p) {
    return (p.agent_slots && p.agent_slots.used) || 0;
  }

  function machineProjectRows(projects) {
    var ordered = projects.slice().sort(function (a, b) {
      var diff = projectAgentCount(b) - projectAgentCount(a);
      if (diff !== 0) return diff;
      return String(a.project_name).localeCompare(String(b.project_name));
    });
    var toRow = function (p) { return { label: p.project_name, agents: projectAgentCount(p) }; };
    if (ordered.length <= MAX_MACHINE_PROJECT_ROWS + 1) return ordered.map(toRow);

    var shown = ordered.filter(function (p) { return projectAgentCount(p) > 0; }).slice(0, MAX_MACHINE_PROJECT_ROWS);
    var rows = shown.map(toRow);
    var rest = ordered.slice(shown.length);
    var restAgents = rest.reduce(function (sum, p) { return sum + projectAgentCount(p); }, 0);
    // "3 idle projects", "2 more idle projects" or, past the cap, "5 more projects" with their agents.
    var label = rest.length + ' ' + (shown.length ? 'more ' : '') + (restAgents ? '' : 'idle ') +
      'project' + (rest.length !== 1 ? 's' : '');
    rows.push({ label: label, agents: restAgents });
    return rows;
  }

  function agentLabel(count) {
    return count + ' agent' + (count !== 1 ? 's' : '');
  }

  function machineRow(label, value) {
    return '<div class="flex items-center justify-between">' +
      '<span class="text-xs text-gray-500">' + label + '</span>' +
      '<span class="text-xs text-gray-300">' + value + '</span>' +
      '</div>';
  }

  // Uses global formatBytes(bytes, compact) from core/format.js
  function fmtBytes(bytes) {
    return formatBytes(bytes, false);
  }

  // Initialize when DOM is ready
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
