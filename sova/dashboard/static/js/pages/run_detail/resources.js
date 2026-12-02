// The resource usage card: peak and average figures and the CPU and memory chart, once the run has samples.

import { _RUN_ID } from './context.js';

function resourceCard(label, value, cls) {
  return '<div class="bg-[var(--color-surface)] rounded p-2">' +
    '<p class="text-xs text-gray-500">' + escapeHtml(label) + '</p>' +
    '<p class="text-sm font-medium ' + (cls || 'text-gray-200') + '">' + escapeHtml(String(value)) + '</p></div>';
}

export async function loadResources() {
  try {
    var results = await Promise.all([
      fetchAPI(apiUrl('/resources/' + _RUN_ID + '/summary')),
      fetchAPI(apiUrl('/resources/' + _RUN_ID + '/samples'))
    ]);
    var summaryData = results[0];
    var samplesData = results[1];

    if (!summaryData || summaryData.summary == null) return;
    var s = summaryData.summary;
    var section = document.getElementById('resource-section');
    section.classList.remove('hidden');
    document.getElementById('resource-cards').innerHTML =
      resourceCard('Peak CPU', formatCpuCores(s.peak_cpu_percent), 'text-accent') +
      resourceCard('Avg CPU', formatCpuCores(s.avg_cpu_percent), 'text-accent') +
      resourceCard('Peak Memory', formatBytes(s.peak_memory_rss_bytes), 'text-accent-green') +
      resourceCard('Peak Threads', s.peak_num_threads, 'text-accent-yellow') +
      (s.total_io_read_bytes != null ? resourceCard('I/O Read', formatBytes(s.total_io_read_bytes), 'text-gray-300') : '') +
      (s.total_io_write_bytes != null ? resourceCard('I/O Write', formatBytes(s.total_io_write_bytes), 'text-gray-300') : '') +
      (s.energy_wh != null ? resourceCard('Energy', parseFloat(s.energy_wh).toFixed(3) + ' Wh', 'text-accent-purple') : '') +
      (s.co2_grams != null ? resourceCard('CO2', parseFloat(s.co2_grams).toFixed(3) + ' g', 'text-accent-purple') : '') +
      (s.chip_name != null ? resourceCard('Chip', s.chip_name, 'text-gray-400') : '') +
      resourceCard('Samples', s.sample_count, 'text-gray-400');

    if (samplesData && samplesData.samples && samplesData.samples.length >= 2) {
      document.getElementById('resource-chart-container').classList.remove('hidden');
      drawResourceChart(samplesData.samples);
    }
  } catch (e) {
    // Resource data not available
  }
}

function drawResourceChart(samples) {
  var canvas = document.getElementById('resource-chart');
  var ctx = canvas.getContext('2d');
  var dpr = window.devicePixelRatio || 1;
  var w = canvas.clientWidth;
  var h = canvas.clientHeight;
  canvas.width = w * dpr;
  canvas.height = h * dpr;
  ctx.scale(dpr, dpr);

  var pad = {top: 10, right: 50, bottom: 20, left: 40};
  var cw = w - pad.left - pad.right;
  var ch = h - pad.top - pad.bottom;

  // Extract data
  // CPU is plotted in cores (the API's percent of one core / 100). The first sample of a run has no CPU
  // reading (null): the line starts at the first measured one.
  var cpuVals = samples.map(function(s) { return s.cpu_percent != null ? parseFloat(s.cpu_percent) / 100 : null; });
  var memVals = samples.map(function(s) { return s.memory_rss_bytes / 1048576; }); // MB

  var measuredCpu = cpuVals.filter(function(v) { return v !== null; });
  // Rounded up to the precision the axis label prints (hundredths under one core, else tenths).
  var peakCpu = Math.max.apply(null, measuredCpu.concat([0])) * 1.1;
  var cpuScale = peakCpu < 1 ? 100 : 10;
  var maxCpu = Math.max(0.1, Math.ceil(peakCpu * cpuScale) / cpuScale);
  var maxMem = Math.max(10, Math.ceil(Math.max.apply(null, memVals) * 1.1));

  // Background
  ctx.fillStyle = getComputedStyle(document.documentElement).getPropertyValue('--ctp-base').trim() || '#1e1e2e';
  ctx.fillRect(0, 0, w, h);

  // Grid lines
  ctx.strokeStyle = 'rgba(' + (getComputedStyle(document.documentElement).getPropertyValue('--ctp-surface0-rgb').trim() || '49 50 68').replace(/ /g, ',') + ',0.4)';
  ctx.lineWidth = 1;
  for (var i = 0; i <= 4; i++) {
    var gy = pad.top + (ch * i / 4);
    ctx.beginPath(); ctx.moveTo(pad.left, gy); ctx.lineTo(w - pad.right, gy); ctx.stroke();
  }

  // Draw line helper
  function drawLine(vals, maxVal, color) {
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    var penDown = false;
    for (var j = 0; j < vals.length; j++) {
      if (vals[j] === null) { penDown = false; continue; }
      var x = pad.left + (j / (vals.length - 1)) * cw;
      var y = pad.top + ch - (vals[j] / maxVal) * ch;
      if (!penDown) { ctx.moveTo(x, y); penDown = true; } else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }

  var blue = getComputedStyle(document.documentElement).getPropertyValue('--ctp-blue').trim() || '#89b4fa';
  var green = getComputedStyle(document.documentElement).getPropertyValue('--ctp-green').trim() || '#a6e3a1';
  drawLine(cpuVals, maxCpu, blue);
  drawLine(memVals, maxMem, green);

  // Y-axis labels
  ctx.fillStyle = getComputedStyle(document.documentElement).getPropertyValue('--ctp-overlay1').trim() || '#7f849c';
  ctx.font = '10px monospace';
  ctx.textAlign = 'right';
  ctx.fillText(maxCpu.toFixed(maxCpu < 1 ? 2 : 1), pad.left - 4, pad.top + 10);
  ctx.fillText('0', pad.left - 4, pad.top + ch);
  ctx.textAlign = 'left';
  ctx.fillText(maxMem.toFixed(0) + 'M', w - pad.right + 4, pad.top + 10);
  ctx.fillText('0M', w - pad.right + 4, pad.top + ch);

  // X-axis time labels
  ctx.textAlign = 'center';
  var first = new Date(samples[0].sampled_at);
  var last = new Date(samples[samples.length - 1].sampled_at);
  var mid = new Date((first.getTime() + last.getTime()) / 2);
  var fmt = function(d) { return d.toLocaleTimeString([], {hour: '2-digit', minute: '2-digit'}); };
  ctx.fillText(fmt(first), pad.left, h - 4);
  ctx.fillText(fmt(mid), pad.left + cw / 2, h - 4);
  ctx.fillText(fmt(last), pad.left + cw, h - 4);
}
