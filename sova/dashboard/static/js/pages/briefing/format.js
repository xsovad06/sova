// The briefing page's pure helpers: an item's urgency marker and a short "5m ago" age.

export function urgencyBadge(urgency) {
  if (urgency >= 2) return '<span class="text-accent-red">!!!</span>';
  if (urgency === 1) return '<span class="text-accent-yellow">!!</span>';
  return '<span class="text-gray-500">!</span>';
}

// The core timeAgo() (core/format.js), except under a minute: it counts seconds there ("45s ago"), and the briefing
// has always said "just now", which suits a page refreshed every 90 s. A future time also reads "just now".
export function briefingTimeAgo(iso) {
  var then = iso ? new Date(iso).getTime() : NaN;
  if (!isNaN(then) && Date.now() - then < 60000) return 'just now';
  return timeAgo(iso);
}
