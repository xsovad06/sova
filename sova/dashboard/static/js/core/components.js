/* JS twins of the templates/_components.html macros.

   Exports: sovaBtn, badgeHtml, emptyStateHtml, owlAvatarHtml, statCardHtml, setColorClasses, SOVA_BTN_VARIANTS,
   SOVA_BTN_SIZES, SOVA_STAT_SIZES, SOVA_OWL_SIZES
   Read by other code: _sovaBtnClass (modal.js) */

// Each table and class string below must equal the macro's in templates/_components.html:
// tests/test_dashboard_component_vocabulary.py renders both and compares them.
var SOVA_BTN_VARIANTS = ['primary', 'success', 'danger', 'warning', 'purple', 'secondary', 'ghost'];
var SOVA_BTN_SIZES = ['xs', 'md', 'icon'];
var SOVA_STAT_SIZES = { md: 'sova-stat-value-md', sm: 'sova-stat-value-sm' };

// ' name="value"' for each entry, both escaped; the caller's attrs never become markup. `skip` names attributes the
// helper owns (class, and type on a button): they are left out here so the element never gets a second, ignored one.
function _attrsHtml(attrs, skip) {
  return Object.keys(attrs || {}).filter(function (k) {
    return k !== 'class' && (skip || []).indexOf(k) === -1;
  }).map(function (k) {
    return ' ' + escapeHtml(k) + '="' + escapeHtml(attrs[k]) + '"';
  }).join('');
}

// The extra classes a caller adds (opts.className plus a stray attrs.class, merged rather than emitted twice),
// as ' a b' or ''. Escaped: a class string is data.
function _extraClass(opts) {
  var extra = [opts.className, opts.attrs && opts.attrs['class']].filter(Boolean).join(' ').trim();
  return extra ? ' ' + escapeHtml(extra) : '';
}

// The component classes for opts.variant and opts.size: sovaBtn()'s, and a button built with DOM calls (sovaConfirm).
function _sovaBtnClass(opts) {
  var variant = SOVA_BTN_VARIANTS.indexOf(opts.variant) !== -1 ? opts.variant : 'primary';
  return 'sova-btn sova-btn-' + variant + (SOVA_BTN_SIZES.indexOf(opts.size) !== -1 ? ' sova-btn-' + opts.size : '');
}

// opts: {variant, size (a SOVA_BTN_SIZES entry), id, type, tooltip, disabled, attrs, iconHtml, className (extra
// classes such as 'ml-auto' or 'hidden', appended after the component's own)}. An unknown variant
// renders as primary and an unknown size as the default. The label is always escaped text. iconHtml is trusted
// markup (an icon() or ICONS svg, never user data) placed before the label; an icon-only ('icon') button passes
// iconHtml, an empty label and an aria-label in attrs.
function sovaBtn(label, opts) {
  opts = opts || {};
  return '<button type="' + escapeHtml(opts.type || 'button') + '" class="' + _sovaBtnClass(opts) + _extraClass(opts) + '"' +
    (opts.id ? ' id="' + escapeHtml(opts.id) + '"' : '') +
    (opts.tooltip ? ' data-tooltip="' + escapeHtml(opts.tooltip) + '"' : '') +
    (opts.disabled ? ' disabled' : '') +
    _attrsHtml(opts.attrs, ['type']) + '>' + (opts.iconHtml || '') + escapeHtml(label) + '</button>';
}

// opts: {color (a state color token, as stateBadgeClasses() takes; unknown renders as gray), attrs, className}.
function badgeHtml(label, opts) {
  opts = opts || {};
  return '<span class="sova-badge ' + stateBadgeClasses(opts.color) + _extraClass(opts) + '"' + _attrsHtml(opts.attrs) + '>' +
    escapeHtml(label) + '</span>';
}

// Plain strings only: both are escaped. A caller that needs markup inside builds its own block.
function emptyStateHtml(title, hint) {
  return '<div class="sova-empty"><p>' + escapeHtml(title) + '</p>' +
    (hint ? '<p class="sova-empty-hint">' + escapeHtml(hint) + '</p>' : '') + '</div>';
}

// The SOVA owl, whole (the owl_avatar macro's twin): the circle is a backdrop and the image is never clipped, so the
// ears stick out past it. size: 'sm' | 'md' | 'lg'; anything else is 'md'.
var SOVA_OWL_SIZES = ['sm', 'md', 'lg'];
function owlAvatarHtml(size) {
  var s = SOVA_OWL_SIZES.indexOf(size) !== -1 ? size : 'md';
  return '<span class="sova-owl sova-owl-' + s + '" aria-hidden="true"><img src="/static/owl-avatar.png" alt=""></span>';
}

// opts: {size ('md' | 'sm'; anything else is the default size), valueClass, detailId, detail (fixed text for the line
// under the value, escaped)}. The value shows '--' until filled; detailId or detail renders the detail line.
function statCardHtml(label, valueId, opts) {
  opts = opts || {};
  var sizeClass = Object.prototype.hasOwnProperty.call(SOVA_STAT_SIZES, opts.size) ? ' ' + SOVA_STAT_SIZES[opts.size] : '';
  var detailLine = opts.detailId || opts.detail
    ? '<p class="sova-stat-detail"' + (opts.detailId ? ' id="' + escapeHtml(opts.detailId) + '"' : '') + '>' +
      escapeHtml(opts.detail || '') + '</p>'
    : '';
  return '<div class="sova-stat"><p class="sova-stat-label">' + escapeHtml(label) + '</p>' +
    '<p class="sova-stat-value' + sizeClass + (opts.valueClass ? ' ' + escapeHtml(opts.valueClass) : '') +
    '" id="' + escapeHtml(valueId) + '">--</p>' + detailLine + '</div>';
}

// A palette colour utility: a text or background colour (`text-accent-red`, `bg-gray-600/30`, `text-white`,
// `text-red-400`) or an accent border colour. Size, alignment and surface classes (`text-xs`, `text-right`,
// `bg-surface-card`) and neutral borders (`border-gray-700/50`, part of a card's shape) are not colours here.
var _COLOR_CLASS_RE = /^(?:(?:text|bg)-(?:accent(?:-[a-z]+)?|white|black|(?:gray|red|green|yellow|blue|orange|sky|purple|teal|pink)-\d{2,3})|border-accent(?:-[a-z]+)?)(?:\/\d{1,3})?$/;

// Swap the colour of an element built by a component (a stat value, a badge): every palette colour class
// (_COLOR_CLASS_RE) is removed and colorClasses ('text-accent-red', or a stateBadgeClasses() pair; '' for none) added,
// so the component's own classes (sova-stat-value and its size, sova-badge, text-xs, ml-2) survive the update a
// wholesale className write would drop.
function setColorClasses(el, colorClasses) {
  if (!el) return;
  Array.prototype.slice.call(el.classList).forEach(function(c) {
    if (_COLOR_CLASS_RE.test(c)) el.classList.remove(c);
  });
  (colorClasses || '').split(/\s+/).filter(Boolean).forEach(function(c) { el.classList.add(c); });
}
