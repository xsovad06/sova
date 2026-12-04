// The dependency graph: loading and drawing it, its legend, zoom and Show/Hide Done, and centring a node.
// The graph state (zoom, selection, the last payload) is private here; other modules call the exported functions.

import { registerActions } from '../../components/actions.js';
import { hideDrawer, showDrawer } from './drawer.js';
import {
  GRAPH_DIM_OPACITY, GRAPH_DIMMED_MODES, badgeWidth, graphModeBadge, modeDisplay, modeTag, _computeGraphKey, isDoneState,
  nodeMode, priorityColor,
} from './graph-model.js';
import { isNextUpDue, loadNextUp } from './next-up.js';

// Graph state
let _graphKey = null;
let _zoomBehavior = null;
let _svgSel = null;
let _selectedNodeId = null;
let _fitTransform = null;
let _savedTransform = null;  // user's current pan/zoom, preserved across re-renders
let _lastGraphData = null;
// The socket, its reconnect, Poll Now and the poll can each start a load: only the latest one may draw (as next-up.js).
let _graphSeq = 0;
// The drawn graph's highlight pass, kept so a Next up chip can select a node without a redraw.
let _applyHighlight = () => {};

function _lsGet(key) {
  try { return localStorage.getItem(key); } catch { return null; }
}

function _lsSet(key, val) {
  try { localStorage.setItem(key, val); } catch { /* noop */ }
}

let _hideDone = _lsGet('sova-graph-hide-done') !== '0';

function zoomIn()  { if (_svgSel && _zoomBehavior) _svgSel.transition().duration(300).call(_zoomBehavior.scaleBy, 1.35); }
function zoomOut() { if (_svgSel && _zoomBehavior) _svgSel.transition().duration(300).call(_zoomBehavior.scaleBy, 0.74); }
function zoomFit() { if (_svgSel && _zoomBehavior && _fitTransform) _svgSel.transition().duration(350).call(_zoomBehavior.transform, _fitTransform); }

function toggleHideDone() {
  _hideDone = !_hideDone;
  _lsSet('sova-graph-hide-done', _hideDone ? '1' : '0');
  _updateHideDoneBtn();
  if (_lastGraphData) {
    if (_svgSel) _savedTransform = d3.zoomTransform(_svgSel.node());
    renderGraph(_lastGraphData);
  }
}

function _updateHideDoneBtn() {
  const btn = document.getElementById('hide-done-btn');
  if (btn) btn.textContent = _hideDone ? 'Show Done' : 'Hide Done';
}

// A message (an error, no nodes) replaces the graph: drop the payload and the drawing, so Show/Hide Done cannot redraw
// a stale graph beside it and the next good payload redraws even if it matches the last one drawn.
function _dropGraph() {
  _graphKey = null;
  _lastGraphData = null;
  d3.select('#graph-svg').selectAll('*').remove();
}

export async function loadGraph() {
  const seq = ++_graphSeq;
  const nextUpDue = isNextUpDue();
  if (nextUpDue) loadNextUp();
  const loading = document.getElementById('graph-loading');
  const errorEl = document.getElementById('graph-error');

  try {
    const res = await fetch(apiUrl(`/dependencies/graph`));
    if (seq !== _graphSeq) return;
    if (!res.ok) {
      _dropGraph();
      loading.classList.add('hidden');
      errorEl.classList.remove('hidden');
      if (res.status === 503) {
        errorEl.innerHTML = `
          <div class="max-w-lg text-center">
            <div class="inline-flex items-center justify-center w-12 h-12 rounded-full bg-accent-yellow/20 mb-3">
              <svg class="w-6 h-6 text-accent-yellow" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2">
                <path stroke-linecap="round" stroke-linejoin="round" d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z" />
              </svg>
            </div>
            <h3 class="text-base font-medium text-gray-300 mb-2">Setup Required</h3>
            <p class="text-sm text-gray-500 mb-4">
              Task source adapter is not configured.
              Configure GitHub or Jira integration to use the supervisor.
            </p>
            <a href="${esc(pageUrl('/settings#task_source'))}"
               class="inline-block px-4 py-2 text-sm bg-accent/20 text-accent border border-accent/40 rounded hover:bg-accent/30 transition-colors">
              Go to Settings
            </a>
          </div>
        `;
      } else {
        errorEl.innerHTML = `<p class="text-sm text-gray-500">Failed to load graph: HTTP ${res.status}</p>`;
      }
      return;
    }
    const data = await res.json();
    if (seq !== _graphSeq) return;
    loading.classList.add('hidden');

    if (!data.nodes || data.nodes.length === 0) {
      _dropGraph();
      renderStateLegend([]);
      errorEl.classList.remove('hidden');
      errorEl.innerHTML = emptyStateHtml('No issues with dependencies found');
      return;
    }

    const newKey = _computeGraphKey(data);
    if (newKey === _graphKey) return;
    _graphKey = newKey;
    if (!nextUpDue) loadNextUp();  // a changed graph means the ranking may have moved

    // Capture current user position before re-render so it can be restored after.
    if (_svgSel) _savedTransform = d3.zoomTransform(_svgSel.node());

    errorEl.classList.add('hidden');
    _lastGraphData = data;
    renderGraph(data);
  } catch (e) {
    if (seq !== _graphSeq) return;
    _dropGraph();
    loading.classList.add('hidden');
    errorEl.classList.remove('hidden');
    errorEl.innerHTML = `<p class="text-sm text-gray-500">Failed to load graph: ${esc(e.message)}</p>`;
  }
}

// The legend is built from the label and color token the API attached to each node on screen, so it
// lists exactly the colors the graph draws and cannot drift from them (the display registry, work/display.py, owns both).
function renderStateLegend(nodes) {
  document.querySelectorAll('[data-mode-badge]').forEach(pill => {
    // Every mode pill (Human, Interactive, Blocked, Unclassified) takes its mode's registry colour, as the nodes do. A
    // pill naming no registered mode is left unstyled rather than stopping the legend and the graph after it.
    const shown = displayRow('suitability_modes', pill.dataset.modeBadge);
    if (!shown) return;
    const hex = stateHex(shown.color);
    pill.style.borderColor = hex;
    pill.style.backgroundColor = `color-mix(in srgb, ${hex} 20%, transparent)`;
  });
  const host = document.getElementById('graph-state-legend');
  if (!host) return;
  const tokens = new Map();
  nodes.forEach(n => { if (n.state_label && !tokens.has(n.state_label)) tokens.set(n.state_label, n.state_color); });
  host.replaceChildren();
  [...tokens.entries()].sort((a, b) => a[0].localeCompare(b[0])).forEach(([label, token]) => {
    const item = document.createElement('span');
    item.className = 'flex items-center gap-1';
    const dot = document.createElement('span');
    dot.className = 'w-2 h-2 rounded-full inline-block';
    dot.style.backgroundColor = stateHex(token);
    item.appendChild(dot);
    item.appendChild(document.createTextNode(' ' + label));
    host.appendChild(item);
  });
}

function renderGraph(data) {
  const container = document.getElementById('graph-container');
  const cw = container.clientWidth  || 900;
  const ch = container.clientHeight || 560;

  // Node and layout constants
  const NW = 190, NH = 52;    // node width / height
  const NPX = 20, NPY = 18;   // gap between nodes within a group
  const GH  = 28;              // group header height
  const GP  = 20;              // group inner padding
  const GGX = 72;              // horizontal gap between group columns
  const GGY = 64;              // vertical gap between group rows
  const LARGE_GROUP_THRESH = 8;// groups with more nodes than this get subgroup labels
  const MAX_SG_COL = 4;        // max nodes per column within a subgroup
  const SG_LABEL_H = 18;       // height of a subgroup label row
  const SG_SEP_H   = 30;       // vertical gap between subgroups (includes divider)
  const MARGIN = 36;

  // Build tier map from parallel_groups
  const tierMap = {};
  (data.parallel_groups || []).forEach(g => g.task_ids.forEach(id => { tierMap[id] = g.tier; }));
  (data.nodes || []).forEach(n => { if (tierMap[n.id] == null) tierMap[n.id] = 0; });

  // Keep terminal nodes in the API for dependency evaluation, but omit them
  // from the default presentation. Edges to hidden nodes naturally disappear
  // because they have no rendered position.
  const visibleNodes = (data.nodes || []).filter(n => !_hideDone || !isDoneState(n.state));
  renderStateLegend(visibleNodes);

  // Group nodes by milestone; nodes without a milestone go into "(Independent)"
  const msMap = new Map();
  visibleNodes.forEach(n => {
    const m = n.milestone || '(Independent)';
    if (!msMap.has(m)) msMap.set(m, []);
    msMap.get(m).push(n);
  });
  // Sort within each group by (global tier, priority, id) so high-priority items appear first.
  const order = _priorityRankMap();  // core/priority.js
  msMap.forEach(nodes => nodes.sort((a, b) => {
    const td = (tierMap[a.id] ?? 0) - (tierMap[b.id] ?? 0);
    if (td !== 0) return td;
    const pa = order[a.priority || ''] ?? 99;
    const pb = order[b.priority || ''] ?? 99;
    const pd = pa - pb;
    return pd !== 0 ? pd : a.id - b.id;
  }));

  // Sort groups: by min tier, then alpha, "(Independent)" last
  function groupMinTier(m) { return Math.min(...msMap.get(m).map(n => tierMap[n.id] ?? 0)); }
  const sortedMs = [...msMap.keys()].sort((a, b) => {
    const td = groupMinTier(a) - groupMinTier(b);
    if (td !== 0) return td;
    if (a === '(Independent)') return 1;
    if (b === '(Independent)') return -1;
    return a.localeCompare(b);
  });

  // Distinct palette: opaque bg + accent border + header text color. The header is a SOVA_COLORS token; the
  // bg/border tints are derived dark shades no token fits.
  const PALETTE = [
    { bg: '#1e1e32', border: '#585b70', head: sovaColor('purple') },
    { bg: '#192a19', border: '#3d6b3d', head: sovaColor('green') },
    { bg: '#2a1919', border: '#7a4040', head: sovaColor('red') },
    { bg: '#192a2a', border: '#3d6b6b', head: sovaColor('sky') },
    { bg: '#2a2a19', border: '#6b6b3d', head: sovaColor('yellow') },
    { bg: '#19192a', border: '#3d3d7a', head: sovaColor('accent') },
    { bg: '#2a192a', border: '#6b3d6b', head: sovaColor('pink') },
    { bg: '#192a2e', border: '#3d6b70', head: sovaColor('teal') },
    { bg: '#2a2419', border: '#6b603d', head: sovaColor('peach') },
    { bg: '#1e2a19', border: '#4f6b3d', head: sovaColor('lavender') },
  ];
  const groupPal = new Map();
  sortedMs.forEach((m, i) => groupPal.set(m, PALETTE[i % PALETTE.length]));

  // Helper: extract a human-readable subgroup label from an issue title
  function sgLabel(title) {
    const t = (title || '').toLowerCase();
    const cc = t.match(/^(?:feat|fix|refactor|docs|chore|test|perf|bug)\(([^)]+)\):/);
    if (cc) {
      const s = cc[1];
      if (s.includes('awareness'))                          return 'Awareness';
      if (s.includes('oversight'))                          return 'Oversight';
      if (s.includes('dashboard'))                          return 'Dashboard';
      if (s.includes('supervisor') || s.includes('orchestrator')) return 'Supervisor';
      if (s.includes('adapter'))                            return 'Adapters';
      if (s.includes('db'))                                 return 'Database';
      if (s.includes('cli'))                               return 'CLI';
      if (s.includes('core') || s === 'sova')              return 'Core';
      if (s.includes('knowledge'))                         return 'Knowledge';
      if (s.includes('commands'))                          return 'Commands';
      if (s.includes('llm'))                               return 'LLM';
      if (s.includes('config'))                            return 'Config';
      if (s.includes('ipc'))                               return 'IPC';
      return s.slice(0, 1).toUpperCase() + s.slice(1);
    }
    const plain = t.match(/^(feat|fix|refactor|docs|bug|chore):\s/);
    if (plain) {
      if (t.includes('gitlab') || t.includes('forge')) return 'GitLab';
      if (t.includes('jira'))   return 'JIRA';
      if (t.includes('llm'))    return 'LLM';
      return plain[1].slice(0, 1).toUpperCase() + plain[1].slice(1);
    }
    return 'Other';
  }

  // Compute internal layout for each group.
  // Small groups (≤ LARGE_GROUP_THRESH nodes): flat tier-column layout.
  // Large groups: split by subgroup label, each subgroup laid out as its own
  //   tier-column section, stacked vertically with a separator and label.
  const groupLayouts = new Map();
  sortedMs.forEach(m => {
    const nodes = msMap.get(m);
    const nodeLPos   = new Map();
    const subgroupMeta = []; // [{text, labelLY, dividerLY}] – drawn when rendering boxes

    if (nodes.length <= LARGE_GROUP_THRESH) {
      // flat layout (same as before)
      const byTier = new Map();
      nodes.forEach(n => {
        const t = tierMap[n.id] ?? 0;
        if (!byTier.has(t)) byTier.set(t, []);
        byTier.get(t).push(n);
      });
      const tiers = [...byTier.keys()].sort((a, b) => a - b);
      let col = 0, maxRows = 0;
      tiers.forEach(t => {
        byTier.get(t).forEach((n, row) => {
          nodeLPos.set(n.id, { lx: GP + col * (NW + NPX), ly: GH + GP + row * (NH + NPY) });
          if (row + 1 > maxRows) maxRows = row + 1;
        });
        col++;
      });
      const boxW = GP * 2 + col * (NW + NPX) - NPX;
      const boxH = GH + GP * 2 + maxRows * (NH + NPY) - NPY;
      groupLayouts.set(m, { nodeLPos, boxW: Math.max(boxW, NW + GP * 2), boxH, subgroupMeta });

    } else {
      // subgroup layout
      const subMap = new Map();
      nodes.forEach(n => {
        const sg = sgLabel(n.title);
        if (!subMap.has(sg)) subMap.set(sg, []);
        subMap.get(sg).push(n);
      });
      // Sort subgroups by their earliest global tier then alpha
      const sortedSgs = [...subMap.keys()].sort((a, b) => {
        const minT = s => Math.min(...subMap.get(s).map(n => tierMap[n.id] ?? 0));
        const td = minT(a) - minT(b);
        return td !== 0 ? td : a.localeCompare(b);
      });

      let curY = GH + GP;
      let maxW  = 0;

      sortedSgs.forEach((sg, sgi) => {
        const sgNodes = subMap.get(sg);

        // Divider line above all subgroups except the first
        const dividerLY = sgi > 0 ? curY - SG_SEP_H / 2 : null;
        const labelLY   = curY + SG_LABEL_H - 5;
        subgroupMeta.push({ text: sg.toUpperCase(), labelLY, dividerLY });
        curY += SG_LABEL_H;

        // Internal tier columns
        const byTier = new Map();
        sgNodes.forEach(n => {
          const t = tierMap[n.id] ?? 0;
          if (!byTier.has(t)) byTier.set(t, []);
          byTier.get(t).push(n);
        });
        const tiers = [...byTier.keys()].sort((a, b) => a - b);

        let sgCol = 0, sgMaxRows = 0;
        const placements = [];
        tiers.forEach(t => {
          const colNodes = byTier.get(t);
          for (let i = 0; i < colNodes.length; i += MAX_SG_COL) {
            const chunk = colNodes.slice(i, i + MAX_SG_COL);
            chunk.forEach((n, row) => {
              placements.push({ id: n.id, col: sgCol, row });
              if (row + 1 > sgMaxRows) sgMaxRows = row + 1;
            });
            sgCol++;
          }
        });

        placements.forEach(({ id, col, row }) => {
          nodeLPos.set(id, {
            lx: GP + col * (NW + NPX),
            ly: curY + row * (NH + NPY),
          });
        });

        const sgH = sgMaxRows > 0 ? sgMaxRows * (NH + NPY) - NPY : NH;
        const sgW = GP * 2 + sgCol * (NW + NPX) - NPX;
        if (sgW > maxW) maxW = sgW;
        curY += sgH + SG_SEP_H;
      });

      const boxW = Math.max(maxW, NW + GP * 2);
      const boxH = curY - SG_SEP_H + GP;
      groupLayouts.set(m, { nodeLPos, boxW, boxH, subgroupMeta });
    }
  });

  // Determine completed groups and visibility
  const TOMBSTONE_H = 28;

  function isGroupCompleted(m) {
    const nodes = msMap.get(m);
    return !nodes.length || nodes.every(n => isDoneState(n.state));
  }

  const visibleMs = _hideDone
    ? sortedMs.filter(m => !isGroupCompleted(m))
    : [...sortedMs];

  const collapsedGroups = new Set();
  visibleMs.forEach(m => {
    if (isGroupCompleted(m) && _lsGet(`sova-graph-expanded:${m}`) !== '1') {
      collapsedGroups.add(m);
    }
  });

  // Arrange groups in a 2-column grid (even-index groups = left column, odd = right)
  const col0MaxW = Math.max(...visibleMs.filter((_, i) => i % 2 === 0).map(m => groupLayouts.get(m).boxW), NW + GP * 2);
  const col0X = MARGIN;
  const col1X = col0X + col0MaxW + GGX;

  const groupPos = new Map();
  let curY0 = MARGIN, curY1 = MARGIN;
  visibleMs.forEach((m, i) => {
    const h = collapsedGroups.has(m) ? TOMBSTONE_H : groupLayouts.get(m).boxH;
    if (i % 2 === 0) { groupPos.set(m, { x: col0X, y: curY0 }); curY0 += h + GGY; }
    else             { groupPos.set(m, { x: col1X, y: curY1 }); curY1 += h + GGY; }
  });

  // Build global nodePos from group origin + local position (skip collapsed groups)
  const nodePos = {};
  visibleMs.forEach(m => {
    if (collapsedGroups.has(m)) return;
    const { x: gx, y: gy } = groupPos.get(m);
    groupLayouts.get(m).nodeLPos.forEach((lp, id) => {
      const nx = gx + lp.lx, ny = gy + lp.ly;
      nodePos[id] = { x: nx, y: ny, cx: nx + NW / 2, cy: ny + NH / 2 };
    });
  });

  const allX = Object.values(nodePos).map(p => p.x + NW);
  const allY = Object.values(nodePos).map(p => p.y + NH);
  collapsedGroups.forEach(m => {
    const { x, y } = groupPos.get(m);
    allX.push(x + groupLayouts.get(m).boxW);
    allY.push(y + TOMBSTONE_H);
  });
  const contentW = (allX.length ? Math.max(...allX) + GP : 600) + MARGIN;
  const contentH = (allY.length ? Math.max(...allY) + GP : 400) + MARGIN;

  // --- SVG setup (zoom, markers, background click) ---
  const svg = d3.select('#graph-svg').style('cursor', 'grab');
  svg.selectAll('*').remove();
  _svgSel = svg;

  const defs = svg.append('defs');
  function addMarker(id, color) {
    defs.append('marker')
      .attr('id', id).attr('viewBox', '0 -4 8 8')
      .attr('refX', 7).attr('refY', 0)
      .attr('markerWidth', 5).attr('markerHeight', 5).attr('orient', 'auto')
      .append('path').attr('d', 'M0,-4L8,0L0,4').attr('fill', color);
  }
  // One color per edge state, used for both the edge stroke and its arrow marker so the two always match.
  const EDGE_COLORS = { dim: sovaColor('base'), def: sovaColor('surface1'), anc: sovaColor('yellow'), desc: sovaColor('accent') };
  addMarker('arr-dim',  EDGE_COLORS.dim);
  addMarker('arr-def',  EDGE_COLORS.def);
  addMarker('arr-anc',  EDGE_COLORS.anc);
  addMarker('arr-desc', EDGE_COLORS.desc);

  const zoom = d3.zoom()
    .scaleExtent([0.08, 3])
    .on('zoom', event => {
      mainG.attr('transform', event.transform);
      svg.style('cursor', event.sourceEvent?.buttons === 1 ? 'grabbing' : 'grab');
    });
  _zoomBehavior = zoom;
  svg.call(zoom);

  svg.append('rect').attr('width', '100%').attr('height', '100%').attr('fill', 'transparent')
    .on('click', () => { _selectedNodeId = null; applyHighlight(); hideDrawer(); });

  const mainG = svg.append('g').attr('class', 'main-group');

  // --- adjacency maps ---
  const edges = data.edges || [];
  // Constants used in node rendering. The badge widths follow their registry tags (badgeWidth()).
  const EPIC_BADGE_WIDTH = badgeWidth(modeTag('epic'), 7.5);
  const EPIC_BADGE_HEIGHT = 16;

  const adjDeps = {}, adjDependents = {};
  (data.nodes || []).forEach(n => { adjDeps[n.id] = []; adjDependents[n.id] = []; });
  edges.forEach(e => {
    if (adjDeps[e.from])     adjDeps[e.from].push(e.to);
    if (adjDependents[e.to]) adjDependents[e.to].push(e.from);
  });

  function bfsSet(startId, adj) {
    const visited = new Set();
    const queue = [startId];
    while (queue.length) {
      const cur = queue.shift();
      (adj[cur] || []).forEach(d => { if (!visited.has(d)) { visited.add(d); queue.push(d); } });
    }
    return visited;
  }

  _applyHighlight = applyHighlight;
  function applyHighlight() {
    const id = _selectedNodeId;
    const ancestors   = id != null ? bfsSet(id, adjDeps)       : new Set();
    const descendants = id != null ? bfsSet(id, adjDependents) : new Set();

    mainG.selectAll('.dep-node').each(function() {
      const nid = +this.dataset.issue;
      const active = id == null || nid === id || ancestors.has(nid) || descendants.has(nid);
      const color = this.dataset.color;
      const border = this.dataset.border || (color + '66');
      d3.select(this).attr('opacity', active ? +this.dataset.opacity : 0.08);
      d3.select(this).select('rect.node-bg')
        .attr('stroke', nid === id ? sovaColor('text') : (active ? border : color + '1a'))
        .attr('stroke-width', nid === id ? 2 : 1);
    });

    // Also dim non-involved group boxes
    mainG.selectAll('.group-box').each(function() {
      if (id == null) { d3.select(this).attr('opacity', 1); return; }
      const members = JSON.parse(this.dataset.members);
      const hasActive = members.some(nid => nid === id || ancestors.has(nid) || descendants.has(nid));
      d3.select(this).attr('opacity', hasActive ? 1 : 0.25);
    });

    mainG.selectAll('.dep-edge').each(function() {
      const ef = +this.dataset.from, et = +this.dataset.to;
      if (id == null) {
        d3.select(this).attr('stroke', EDGE_COLORS.def).attr('opacity', 0.45).attr('stroke-width', 1).attr('marker-end', 'url(#arr-def)');
        return;
      }
      const onAnc  = (ancestors.has(ef)   || ef === id) && (ancestors.has(et)   || et === id);
      const onDesc = (descendants.has(ef) || ef === id) && (descendants.has(et) || et === id);
      if      (onAnc)  d3.select(this).attr('stroke', EDGE_COLORS.anc).attr('opacity', 0.9).attr('stroke-width', 1.8).attr('marker-end', 'url(#arr-anc)');
      else if (onDesc) d3.select(this).attr('stroke', EDGE_COLORS.desc).attr('opacity', 0.9).attr('stroke-width', 1.8).attr('marker-end', 'url(#arr-desc)');
      else             d3.select(this).attr('stroke', EDGE_COLORS.dim).attr('opacity', 0.08).attr('stroke-width', 1).attr('marker-end', 'url(#arr-dim)');
    });
  }

  // --- draw group boxes (behind edges and nodes) ---
  visibleMs.forEach(m => {
    const { x, y } = groupPos.get(m);
    const { boxW, boxH, nodeLPos, subgroupMeta } = groupLayouts.get(m);
    const { bg, border, head } = groupPal.get(m);
    const memberIds = JSON.stringify([...nodeLPos.keys()]);
    const completed = isGroupCompleted(m);

    if (collapsedGroups.has(m)) {
      const grp = mainG.append('g')
        .attr('class', 'group-box group-tombstone')
        .attr('data-members', memberIds)
        .style('cursor', 'pointer');

      grp.append('rect')
        .attr('x', x).attr('y', y).attr('width', boxW).attr('height', TOMBSTONE_H)
        .attr('rx', 6)
        .attr('fill', bg).attr('fill-opacity', 0.6)
        .attr('stroke', border).attr('stroke-width', 1).attr('stroke-opacity', 0.4);

      const label = m.replace(/^Phase \d+:\s*/i, '');
      const tDisplay = label.length > 40 ? label.slice(0, 39) + '...' : label;
      grp.append('text')
        .attr('x', x + 10).attr('y', y + 18)
        .attr('fill', head).attr('font-size', '9px').attr('font-weight', '600')
        .attr('font-family', 'system-ui, sans-serif').attr('letter-spacing', '0.04em')
        .attr('opacity', 0.7)
        .text(tDisplay.toUpperCase());

      const nodeCount = msMap.get(m).length;
      grp.append('text')
        .attr('x', x + boxW - 10).attr('y', y + 18)
        .attr('text-anchor', 'end')
        .attr('fill', stateHex('green-strong')).attr('font-size', '9px').attr('font-weight', '500')
        .attr('font-family', 'system-ui, sans-serif')
        .attr('opacity', 0.6)
        .text(`${nodeCount} done`);

      grp.on('click', () => {
        _lsSet(`sova-graph-expanded:${m}`, '1');
        if (_svgSel) _savedTransform = d3.zoomTransform(_svgSel.node());
        renderGraph(_lastGraphData);
      });
      return;
    }

    const grp = mainG.append('g').attr('class', 'group-box').attr('data-members', memberIds);

    // Main box
    grp.append('rect')
      .attr('x', x).attr('y', y).attr('width', boxW).attr('height', boxH)
      .attr('rx', 10)
      .attr('fill', bg)
      .attr('stroke', border).attr('stroke-width', 1.5);

    // Separator line under milestone header
    grp.append('line')
      .attr('x1', x + GP).attr('x2', x + boxW - GP)
      .attr('y1', y + GH).attr('y2', y + GH)
      .attr('stroke', border).attr('stroke-width', 0.5).attr('opacity', 0.5);

    // Milestone title
    const label = m.replace(/^Phase \d+:\s*/i, '');
    const display = label.length > 54 ? label.slice(0, 53) + '…' : label;
    grp.append('text')
      .attr('x', x + GP).attr('y', y + GH - 8)
      .attr('fill', head).attr('font-size', '10.5px').attr('font-weight', '700')
      .attr('font-family', 'system-ui, sans-serif').attr('letter-spacing', '0.04em')
      .text(display.toUpperCase());

    if (completed) {
      grp.append('text')
        .attr('x', x + boxW - GP).attr('y', y + GH - 8)
        .attr('text-anchor', 'end')
        .attr('fill', head).attr('font-size', '8.5px').attr('font-weight', '500')
        .attr('font-family', 'system-ui, sans-serif')
        .attr('opacity', 0.5)
        .style('cursor', 'pointer')
        .text('collapse')
        .on('click', (event) => {
          event.stopPropagation();
          _lsSet(`sova-graph-expanded:${m}`, '0');
          if (_svgSel) _savedTransform = d3.zoomTransform(_svgSel.node());
          renderGraph(_lastGraphData);
        });
    }

    // Subgroup dividers and labels (for large groups only)
    subgroupMeta.forEach(sg => {
      // Divider line above this subgroup (except first)
      if (sg.dividerLY != null) {
        grp.append('line')
          .attr('x1', x + GP).attr('x2', x + boxW - GP)
          .attr('y1', y + sg.dividerLY).attr('y2', y + sg.dividerLY)
          .attr('stroke', border).attr('stroke-width', 0.75).attr('stroke-dasharray', '4 3')
          .attr('opacity', 0.4);
      }
      // Subgroup label
      grp.append('text')
        .attr('x', x + GP).attr('y', y + sg.labelLY)
        .attr('fill', head).attr('font-size', '8.5px').attr('font-weight', '600')
        .attr('font-family', 'system-ui, sans-serif').attr('letter-spacing', '0.06em')
        .attr('opacity', 0.6)
        .text(sg.text);
    });
  });

  // --- edges (drawn above boxes, below nodes) ---
  edges.forEach(e => {
    const dep = nodePos[e.to], dnt = nodePos[e.from];
    if (!dep || !dnt) return;
    const sx = dep.x + NW, sy = dep.cy;
    const tx = dnt.x,      ty = dnt.cy;
    const dx = Math.max(Math.abs(tx - sx) * 0.5, 40);
    mainG.append('path')
      .attr('class', 'dep-edge')
      .attr('data-from', e.from).attr('data-to', e.to)
      .attr('d', `M${sx},${sy} C${sx+dx},${sy} ${tx-dx},${ty} ${tx},${ty}`)
      .attr('fill', 'none').attr('stroke', EDGE_COLORS.def).attr('stroke-width', 1).attr('opacity', 0.45)
      .attr('marker-end', 'url(#arr-def)');
  });

  // --- nodes ---
  visibleNodes.forEach(n => {
    const pos = nodePos[n.id];
    if (!pos) return;
    const color = stateHex(n.state_color);
    const isDone = isDoneState(n.state);

    const prc = n.pr_state_color ? stateHex(n.pr_state_color) : null;
    const borderColor = prc || (color + '66');

    const isEpic = n.is_epic === true;
    const mode = nodeMode(n);
    const isHumanOnly = mode === 'human';
    const isInteractive = mode === 'interactive';
    // A done node keeps its stronger dimming instead of stacking the two.
    const baseOpacity = isDone ? 0.35 : (n.suitability && GRAPH_DIMMED_MODES.has(mode) ? GRAPH_DIM_OPACITY : 1);

    // The registry's mode colours and node tags (modeTag()), which the drawer and the legend read too.
    const humanHex = stateHex(modeDisplay('human').color), interactiveHex = stateHex(modeDisplay('interactive').color);
    const humanBorder = isHumanOnly ? humanHex : (isInteractive ? interactiveHex : null);
    const effectiveBorder = humanBorder || borderColor;

    const g = mainG.append('g')
      .attr('class', 'dep-node')
      .attr('data-issue', n.id).attr('data-color', color).attr('data-border', effectiveBorder).attr('data-opacity', baseOpacity)
      .attr('opacity', baseOpacity)
      .style('cursor', 'pointer');
    const bgRect = g.append('rect').attr('class', 'node-bg')
      .attr('x', pos.x).attr('y', pos.y).attr('width', NW).attr('height', NH).attr('rx', 5)
      .attr('fill', isHumanOnly ? humanHex + '10' : (isInteractive ? interactiveHex + '10' : color + '18'))
      .attr('stroke', effectiveBorder).attr('stroke-width', (humanBorder || prc) ? 1.5 : (isEpic ? 1.5 : 1));
    if (isEpic && isInteractive) {
      bgRect.attr('stroke-dasharray', '5,2,2,2');
    } else if (isEpic) {
      bgRect.attr('stroke-dasharray', '4,3');
    } else if (isInteractive) {
      bgRect.attr('stroke-dasharray', '6,3');
    }

    // Priority left-border stripe (3px, clipped to node corner radius) + icon
    const prioColor = priorityColor(n.priority);
    if (prioColor) {
      g.append('rect')
        .attr('x', pos.x).attr('y', pos.y).attr('width', 3).attr('height', NH).attr('rx', 2)
        .attr('fill', prioColor).attr('opacity', 0.9);
    }

    // Priority icon at bottom-left (always render, even without color stripe)
    {
      const ICON_SIZE = 12;
      const ICON_OFFSET_NORMAL = 5;
      const ICON_OFFSET_EPIC = 4 + EPIC_BADGE_WIDTH + 6;  // epicBadgeX + width + margin
      const ICON_BOTTOM_MARGIN = 12;
      const iconX = isEpic ? pos.x + ICON_OFFSET_EPIC : pos.x + ICON_OFFSET_NORMAL;
      const iconY = pos.y + NH - ICON_BOTTOM_MARGIN;
      const iconUrl = priorityIconUrl(n.priority);
      const icon = g.append('image')
        .attr('href', iconUrl)
        .attr('x', iconX)
        .attr('y', iconY)
        .attr('width', ICON_SIZE)
        .attr('height', ICON_SIZE)
        .attr('opacity', 0.9);
      icon.append('title').text(`Priority: ${priorityDisplayName(n.priority)}`);
    }

    // Epic badge at bottom-left (similar to PR badge)
    if (isEpic) {
      const EPIC_BADGE_COLOR = stateHex(modeDisplay('epic').color);
      const epicBadgeX = pos.x + 4;
      const epicBadgeY = pos.y + NH - 18;
      g.append('rect')
        .attr('x', epicBadgeX).attr('y', epicBadgeY).attr('width', EPIC_BADGE_WIDTH).attr('height', EPIC_BADGE_HEIGHT).attr('rx', 7)
        .attr('fill', EPIC_BADGE_COLOR).attr('fill-opacity', 0.3).attr('stroke', EPIC_BADGE_COLOR).attr('stroke-width', 0.5);
      g.append('text')
        .attr('x', epicBadgeX + EPIC_BADGE_WIDTH/2).attr('y', epicBadgeY + 10)
        .attr('text-anchor', 'middle')
        .attr('fill', EPIC_BADGE_COLOR).attr('font-size', '7.5px').attr('font-weight', '600').attr('font-family', 'monospace')
        .text(modeTag('epic'));
    }

    // Human-only / interactive-recommended badge at bottom-left (after epic badge if present)
    if (isHumanOnly) {
      const HUMAN_BADGE_COLOR = humanHex;
      const HUMAN_BADGE_W = badgeWidth(modeTag('human'), 7);
      const hbX = isEpic ? pos.x + 4 + EPIC_BADGE_WIDTH + 4 : pos.x + 4;
      const hbY = pos.y + NH - 18;
      g.append('rect')
        .attr('x', hbX).attr('y', hbY).attr('width', HUMAN_BADGE_W).attr('height', EPIC_BADGE_HEIGHT).attr('rx', 7)
        .attr('fill', HUMAN_BADGE_COLOR).attr('fill-opacity', 0.25).attr('stroke', HUMAN_BADGE_COLOR).attr('stroke-width', 0.5);
      g.append('text')
        .attr('x', hbX + HUMAN_BADGE_W/2).attr('y', hbY + 10)
        .attr('text-anchor', 'middle')
        .attr('fill', HUMAN_BADGE_COLOR).attr('font-size', '7px').attr('font-weight', '600').attr('font-family', 'monospace')
        .text(modeTag('human'));
    } else if (isInteractive) {
      const INTER_BADGE_COLOR = interactiveHex;
      const INTER_BADGE_W = badgeWidth(modeTag('interactive'), 7);
      const ibX = isEpic ? pos.x + 4 + EPIC_BADGE_WIDTH + 4 : pos.x + 4;
      const ibY = pos.y + NH - 18;
      g.append('rect')
        .attr('x', ibX).attr('y', ibY).attr('width', INTER_BADGE_W).attr('height', EPIC_BADGE_HEIGHT).attr('rx', 7)
        .attr('fill', INTER_BADGE_COLOR).attr('fill-opacity', 0.2).attr('stroke', INTER_BADGE_COLOR).attr('stroke-width', 0.5).attr('stroke-dasharray', '3,2');
      g.append('text')
        .attr('x', ibX + INTER_BADGE_W/2).attr('y', ibY + 10)
        .attr('text-anchor', 'middle')
        .attr('fill', INTER_BADGE_COLOR).attr('font-size', '7px').attr('font-weight', '600').attr('font-family', 'monospace')
        .text(modeTag('interactive'));
    } else if (mode === 'blocked' || mode === 'unclassified') {
      const { label, token, width: modeW } = graphModeBadge(mode);
      const modeHex = stateHex(token);
      // Placed after the priority icon, which these common badges would otherwise cover.
      const mbX = (isEpic ? pos.x + 4 + EPIC_BADGE_WIDTH + 4 : pos.x + 4) + 18;
      const mbY = pos.y + NH - 18;
      g.append('rect')
        .attr('x', mbX).attr('y', mbY).attr('width', modeW).attr('height', EPIC_BADGE_HEIGHT).attr('rx', 7)
        .attr('fill', modeHex).attr('fill-opacity', 0.2).attr('stroke', modeHex).attr('stroke-width', 0.5);
      g.append('text')
        .attr('x', mbX + modeW/2).attr('y', mbY + 10)
        .attr('text-anchor', 'middle')
        .attr('fill', modeHex).attr('font-size', '7px').attr('font-weight', '600').attr('font-family', 'monospace')
        .text(label);
    }

    g.append('circle').attr('cx', pos.x + 12).attr('cy', pos.y + 17).attr('r', 4).attr('fill', color);

    g.append('text')
      .attr('x', pos.x + 24).attr('y', pos.y + 21)
      .attr('fill', sovaColor('text')).attr('font-size', '10.5px').attr('font-weight', '700').attr('font-family', 'monospace')
      .text(`#${n.id}`);

    // Agent running indicator (pulsing dot at top-left)
    if (n.agent_running) {
      const pulseG = g.append('g');
      pulseG.append('circle')
        .attr('cx', pos.x + 6).attr('cy', pos.y + 6).attr('r', 4)
        .attr('fill', stateHex('green')).attr('opacity', 0.3)
        .append('animate').attr('attributeName', 'r').attr('values', '4;7;4').attr('dur', '1.5s').attr('repeatCount', 'indefinite');
      pulseG.append('circle')
        .attr('cx', pos.x + 6).attr('cy', pos.y + 6).attr('r', 3)
        .attr('fill', stateHex('green'));
    }

    // Handoff pending indicator (small badge at bottom-right)
    if (n.handoff_pending && !n.agent_running) {
      const hbX = pos.x + NW - 10, hbY = pos.y + NH - 10;
      g.append('circle')
        .attr('cx', hbX).attr('cy', hbY).attr('r', 4)
        .attr('fill', stateHex('peach'));
    }

    // Failed last run indicator (small red badge at bottom-right, only when no agent and no handoff)
    if ((n.last_run_status === 'failed' || n.last_run_status === 'interrupted') && !n.agent_running && !n.handoff_pending) {
      const fbX = pos.x + NW - 10, fbY = pos.y + NH - 10;
      g.append('circle')
        .attr('cx', fbX).attr('cy', fbY).attr('r', 4)
        .attr('fill', stateHex('red'));
    }

    // Queue position badge (sapphire pill at bottom-right, offset left of status indicators)
    if (n.queue_position) {
      const QUEUE_COLOR = sovaColor('sapphire');  // Catppuccin sapphire, as the legend
      const qbW = 26, qbH = 14;
      const qbX = pos.x + NW - qbW - 16, qbY = pos.y + NH - qbH - 2;
      g.append('rect')
        .attr('x', qbX).attr('y', qbY).attr('width', qbW).attr('height', qbH).attr('rx', 7)
        .attr('fill', QUEUE_COLOR + '30').attr('stroke', QUEUE_COLOR).attr('stroke-width', 0.5);
      g.append('text')
        .attr('x', qbX + qbW / 2).attr('y', qbY + 10)
        .attr('text-anchor', 'middle')
        .attr('fill', QUEUE_COLOR).attr('font-size', '7.5px').attr('font-weight', '600').attr('font-family', 'monospace')
        .text(`Q${n.queue_position}`);
    }

    // PR badge (small pill at the top-right corner of the node)
    if (n.pr_number && prc) {
      const badgeX = pos.x + NW - 38, badgeY = pos.y + 4;
      g.append('rect')
        .attr('x', badgeX).attr('y', badgeY).attr('width', 34).attr('height', 14).attr('rx', 7)
        .attr('fill', prc + '30').attr('stroke', prc).attr('stroke-width', 0.5);
      g.append('text')
        .attr('x', badgeX + 17).attr('y', badgeY + 10)
        .attr('text-anchor', 'middle')
        .attr('fill', prc).attr('font-size', '7.5px').attr('font-weight', '600').attr('font-family', 'monospace')
        .text(`PR#${n.pr_number}`);
    }

    const titleMax = n.pr_number ? 22 : 28;
    const t1 = (n.title || '').slice(0, titleMax) + ((n.title || '').length > titleMax ? '…' : '');
    g.append('text')
      .attr('x', pos.x + 24).attr('y', pos.y + 35)
      .attr('fill', sovaColor('subtext0')).attr('font-size', '9px').attr('font-family', 'sans-serif')
      .text(t1);

    g.on('mouseenter', function() {
      if (+this.dataset.issue !== _selectedNodeId)
        d3.select(this).select('rect.node-bg').attr('stroke', humanBorder || prc || (color + 'bb'));
    })
    .on('mouseleave', function() {
      if (+this.dataset.issue !== _selectedNodeId)
        d3.select(this).select('rect.node-bg').attr('stroke', effectiveBorder);
    })
    .on('click', event => {
      event.stopPropagation();
      if (_selectedNodeId === n.id) { _selectedNodeId = null; applyHighlight(); hideDrawer(); }
      else                          { _selectedNodeId = n.id; applyHighlight(); showDrawer(n); }
    });
  });

  // --- fit to view ---
  const scale = Math.max(Math.min(cw / contentW, ch / contentH, 1), 0.08);
  const tx = (cw - contentW * scale) / 2;
  const ty = Math.max((ch - contentH * scale) / 2, MARGIN * scale);
  _fitTransform = d3.zoomIdentity.translate(tx, ty).scale(scale);
  // Restore the user's prior pan/zoom if they had one; only fit-to-view on first load.
  svg.call(zoom.transform, _savedTransform || _fitTransform);
}

// Fits the graph to its container again, for a container that changed size: the phone's graph sheet moves the
// card in and out (graph-sheet.js) and fits it each time it opens.
export function refitGraph() {
  if (!_lastGraphData) return;
  _savedTransform = null;
  renderGraph(_lastGraphData);
}

export function scrollToGraphNode(issueNum) {
  const nodeEl = document.querySelector(`.dep-node[data-issue="${issueNum}"]`);
  if (!nodeEl) return;
  _selectedNodeId = issueNum;
  _applyHighlight();

  const nodeRect = nodeEl.querySelector('rect.node-bg');
  if (nodeRect) {
    nodeRect.classList.add('graph-node-highlight');
    nodeRect.addEventListener('animationend', () => nodeRect.classList.remove('graph-node-highlight'), { once: true });
  }

  const graphContainer = document.getElementById('graph-container');
  if (!graphContainer || !_svgSel || !_zoomBehavior || !nodeRect) return;

  const nx = +nodeRect.getAttribute('x'), ny = +nodeRect.getAttribute('y');
  const nw = +nodeRect.getAttribute('width'), nh = +nodeRect.getAttribute('height');
  const centerX = nx + nw / 2, centerY = ny + nh / 2;

  const cw = graphContainer.clientWidth, ch = graphContainer.clientHeight;
  const scale = 1.2;
  const tx = cw / 2 - centerX * scale, ty = ch / 2 - centerY * scale;
  const t = d3.zoomIdentity.translate(tx, ty).scale(scale);
  _savedTransform = t;
  _svgSel.transition().duration(600).call(_zoomBehavior.transform, t);

  const nodeData = _lastGraphData && (_lastGraphData.nodes || []).find(n => n.id === issueNum);
  if (nodeData) {
    showDrawer(nodeData);
  } else {
    showToast('Graph data still loading, try again shortly', 'info');
  }
}

// Poll Now forces the next load to redraw even when the payload is unchanged.
export function invalidateGraph() {
  _graphKey = null;
}

export function init() {
  registerActions({
    'graph-zoom-in': zoomIn,
    'graph-zoom-out': zoomOut,
    'graph-zoom-fit': zoomFit,
    'graph-toggle-done': toggleHideDone,
  });
  _updateHideDoneBtn();
}
