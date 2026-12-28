// The graph's pure helpers: a node's mode, its drawer badges and queue button, the change key and the priority colors.
// No DOM and no page state; the renderer (graph.js) and the drawer (drawer.js) both read them.

import { actionAttrs } from '../../components/actions.js';

export function isDoneState(state) {
  const normalized = (state || '').toLowerCase();
  return normalized === 'done' || normalized === 'closed';
}

// The verdict is part of the change signature: a hold added to a node that is already dependency-blocked
// changes the reasons, not the mode, so the reason values are keyed with the mode and eligibility.
export function _suitabilityKey(n) {
  const sv = n.suitability;
  if (!sv) return '';
  return `${sv.mode}~${(sv.reasons || []).map(r => r.value).join('+')}~${sv.eligible ? 1 : 0}`;
}

// A node with no verdict (an older payload or cache) falls back to the legacy label flags and is never dimmed.
export const GRAPH_DIM_OPACITY = 0.6;
export const GRAPH_DIMMED_MODES = new Set(['human', 'epic', 'blocked', 'unclassified']);

// A suitability mode's label and colour token, from the display registry (SOVA_DISPLAY.suitability_modes). The node
// badges, the legend pills and the drawer all read it, so a mode cannot be recoloured in one place only.
export function modeDisplay(mode) {
  return displayEntry('suitability_modes', mode);
}

// A mode's tag inside a node: the registry's tag form (its label in capitals when it has none).
export function modeTag(mode) {
  const shown = modeDisplay(mode);
  return shown.tag || shown.label.toUpperCase();
}

// A node badge's width for its text: the badges are monospace, so the text is about 0.6 of the font size per
// character, plus padding. Sized from the text rather than fixed, so a renamed or longer registry tag never overflows
// its badge.
export function badgeWidth(text, fontPx) {
  return Math.ceil(String(text).length * fontPx * 0.6) + 14;
}

// The node badge for the common modes: the registry's tag and token, at a width that fits the tag; null for a mode
// drawn another way (or not at all).
const GRAPH_BADGE_MODES = ['blocked', 'unclassified'];
const GRAPH_MODE_BADGE_FONT_PX = 7;

export function graphModeBadge(mode) {
  if (!GRAPH_BADGE_MODES.includes(mode)) return null;
  const label = modeTag(mode);
  return { label, token: modeDisplay(mode).color, width: badgeWidth(label, GRAPH_MODE_BADGE_FONT_PX) };
}

export function nodeMode(n) {
  if (n.suitability) return n.suitability.mode;
  if (n.is_human_only) return 'human';
  return n.is_interactive_recommended ? 'interactive' : null;
}

export function nodeReasonLabel(r) {
  return r.source === 'dependency' ? `Waiting on #${r.value}` : String(r.value);
}

// The modes the drawer names with a badge.
const DRAWER_BADGE_MODES = ['human', 'interactive', 'blocked', 'unclassified'];

// The drawer's mode badge, then one chip per classifier reason for a node no agent will pick up.
export function drawerModeBadges(node) {
  const mode = nodeMode(node);
  let html = '';
  if (DRAWER_BADGE_MODES.includes(mode)) {
    const shown = modeDisplay(mode);
    // The dashed outline sets the one mode a person may still take on interactively apart from the hard stops.
    const className = mode === 'interactive' ? 'border border-dashed border-current' : '';
    html = badgeHtml(shown.label, { color: shown.color, className });
  }
  if (['blocked', 'human', 'epic'].includes(mode)) {
    ((node.suitability && node.suitability.reasons) || []).forEach(r => {
      html += badgeHtml(nodeReasonLabel(r), { color: 'gray', className: 'dep-reason-chip' });
    });
  }
  return html;
}

// The drawer's lane badge, '' for a node without a lane (an epic, a hold, no suitability label, a closed issue).
export function drawerLaneBadge(node) {
  return node.lane_label ? badgeHtml(`Lane: ${node.lane_label}`, { color: 'gray' }) : '';
}

// The verdict decides, so a held or blocked ticket offers no Add button; a node without one keeps the label check.
// An already queued node keeps its "In queue" label until queue maintenance prunes it.
export function drawerQueueHtml(node) {
  if (isDoneState(node.state)) return '';
  if (node.queue_position) {
    return badgeHtml(`In queue (Q${node.queue_position})`, { color: 'blue' });
  }
  const canQueue = node.suitability ? node.suitability.eligible : (!node.is_epic && !node.is_human_only);
  if (!canQueue) return '';
  return `<button type="button"${actionAttrs('drawer-add-to-queue', [node.id])} class="dep-queue-btn sova-btn sova-btn-primary">Add to Queue</button>`;
}

export function _computeGraphKey(data) {
  // agent_elapsed_seconds is intentionally excluded: it changes every poll while an agent runs
  // and would cause a full re-render (and position reset) on every poll cycle.
  // pr_state is the collapsed state (review_addressed reads awaiting_review, approved reads
  // approved_ci_green), while the PR dot and the drawer draw pr_state_color/pr_state_label from the raw
  // computed state, so the display fields are keyed too or a raw-state change would never repaint.
  const n = (data.nodes || []).map(n => `${n.id}:${n.state}:${n.state_color||''}:${n.milestone||''}:${n.pr_state||''}:${n.pr_state_color||''}:${n.pr_state_label||''}:${n.agent_running?1:0}:${n.agent_run_id||''}:${n.agent_role||''}:${n.handoff_pending?1:0}:${n.handoff_action||''}:${n.last_run_status||''}:${n.last_run_id||''}:${n.priority||''}:${n.is_human_only?1:0}:${n.is_interactive_recommended?1:0}:${_suitabilityKey(n)}:${n.lane||''}:${n.queue_position||0}`).sort().join(',');
  const e = (data.edges || []).map(e => `${e.from}:${e.to}`).sort().join(',');
  return n + '|' + e;
}

// A priority's stripe colour, the registry's token for it (SOVA_DISPLAY.priorities, core/priority.js).
// 'undefined' is the tracker's own level (Priority.UNDEFINED, the priority:undefined label). A node with no priority
// (a missing field, null or '') reads as that level too, so every unprioritized node gets the same stripe.
// A value that is no registered level draws no stripe (null), as before the registry.
export function priorityColor(priority) {
  const token = priorityColorToken(priority);
  return token ? stateHex(token) : null;
}
