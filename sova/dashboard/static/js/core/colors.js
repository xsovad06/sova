/* Colours and the display registry reader, in three parts: the Catppuccin colours (SOVA_COLORS, read from style.css);
   the token lookups that turn a display registry colour token into badge classes, its other class forms or a hex
   (STATE_BADGE_CLASSES, TOKEN_CLASSES, stateHex); and the readers of the registry itself (window.SOVA_DISPLAY), which
   every registry table goes through, not only the states (displayRow, displayEntry).

   Exports: getCSSVar, initColors, sovaColor, window.SOVA_COLORS, STATE_BADGE_CLASSES, stateBadgeClasses, stateHex,
   TOKEN_CLASSES, tokenClasses, displayRow, displayEntry */

function getCSSVar(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

window.SOVA_COLORS = {};

function initColors() {
  window.SOVA_COLORS = {
    accent:  getCSSVar('--ctp-blue'),
    green:   getCSSVar('--ctp-green'),
    greenStrong: getCSSVar('--ctp-green-strong'),
    red:     getCSSVar('--ctp-red'),
    yellow:  getCSSVar('--ctp-yellow'),
    purple:  getCSSVar('--ctp-mauve'),
    teal:    getCSSVar('--ctp-teal'),
    peach:    getCSSVar('--ctp-peach'),
    lavender: getCSSVar('--ctp-lavender'),
    sapphire: getCSSVar('--ctp-sapphire'),
    gray:     getCSSVar('--ctp-overlay0'),
    grayDim:  getCSSVar('--ctp-surface2'),
    surface: getCSSVar('--ctp-surface0'),
    muted:   getCSSVar('--ctp-overlay1'),
    base:      getCSSVar('--ctp-base'),
    mantle:    getCSSVar('--ctp-mantle'),
    crust:     getCSSVar('--ctp-crust'),
    surface1:  getCSSVar('--ctp-surface1'),
    overlay2:  getCSSVar('--ctp-overlay2'),
    subtext0:  getCSSVar('--ctp-subtext0'),
    subtext1:  getCSSVar('--ctp-subtext1'),
    text:      getCSSVar('--ctp-text'),
    sky:       getCSSVar('--ctp-sky'),
    flamingo:  getCSSVar('--ctp-flamingo'),
    pink:      getCSSVar('--ctp-pink'),
    rosewater: getCSSVar('--ctp-rosewater'),
    maroon:    getCSSVar('--ctp-maroon'),
  };
}

// style.css values for every SOVA_COLORS key, used when initColors() has not run or a token is missing from it
// (tests/test_dashboard_component_vocabulary.py keeps this table equal to style.css).
var _SOVA_COLOR_FALLBACK = {
  accent: '#89b4fa', green: '#a6e3a1', greenStrong: '#40a02b', red: '#f38ba8', yellow: '#f9e2af',
  purple: '#cba6f7', teal: '#94e2d5', peach: '#fab387', lavender: '#b4befe', sapphire: '#74c7ec',
  gray: '#6c7086', grayDim: '#585b70', surface: '#313244', muted: '#7f849c',
  base: '#1e1e2e', mantle: '#181825', crust: '#11111b', surface1: '#45475a', overlay2: '#9399b2',
  subtext0: '#a6adc8', subtext1: '#bac2de', text: '#cdd6f4', sky: '#89dceb', flamingo: '#f2cdcd',
  pink: '#f5c2e7', rosewater: '#f5e0dc', maroon: '#eba0ac',
};

// A SOVA_COLORS token as a hex string: never undefined, so an SVG attribute or inline style stays valid.
function sovaColor(key) {
  return (window.SOVA_COLORS && window.SOVA_COLORS[key]) || _SOVA_COLOR_FALLBACK[key] || _SOVA_COLOR_FALLBACK.gray;
}

/* Colour tokens. The display registry (sova/work/display.py) decides which token a value gets: per API row
   (state_color) or in window.SOVA_DISPLAY. These lookups only turn a token into badge classes, the other class
   forms or a hex, so no page keeps its own value-to-colour table. The four tables cover exactly
   sova.work.display.COLOR_TOKENS (tests/test_display_registry.py). */
var STATE_BADGE_CLASSES = {
  'gray':         'bg-gray-600/30 text-gray-400',
  'gray-dim':     'bg-gray-600/30 text-gray-500',
  'yellow':       'bg-accent-yellow/20 text-accent-yellow',
  'peach':        'bg-accent-peach/20 text-accent-peach',
  'green':        'bg-accent-green/20 text-accent-green',
  'green-strong': 'bg-accent-green/30 text-accent-green',
  'purple':       'bg-accent-purple/20 text-accent-purple',
  'blue':         'bg-accent/20 text-accent',
  'red':          'bg-accent-red/20 text-accent-red',
  'lavender':     'bg-accent-lavender/20 text-accent-lavender',
  'teal':         'bg-accent-teal/20 text-accent-teal',
  'pink':         'bg-accent-pink/20 text-accent-pink',
};

function stateBadgeClasses(token) {
  return Object.prototype.hasOwnProperty.call(STATE_BADGE_CLASSES, token) ? STATE_BADGE_CLASSES[token] : STATE_BADGE_CLASSES.gray;
}

var _STATE_HEX_KEYS = {
  'gray': 'gray', 'gray-dim': 'grayDim', 'yellow': 'yellow', 'peach': 'peach', 'green': 'green',
  'green-strong': 'greenStrong', 'purple': 'purple', 'blue': 'accent', 'red': 'red', 'lavender': 'lavender',
  'teal': 'teal', 'pink': 'pink',
};

function stateHex(token) {
  var key = Object.prototype.hasOwnProperty.call(_STATE_HEX_KEYS, token) ? _STATE_HEX_KEYS[token] : 'gray';
  return sovaColor(key);
}

// A token's other class forms: a soft fill (bg), its text colour, a solid dot, a border and a focus ring. bg and text
// are the token's badge pair (STATE_BADGE_CLASSES), so a token draws one fill and one text colour on every page,
// whichever helper draws it (tests/test_display_registry.py).
var TOKEN_CLASSES = {
  'gray':         { bg: 'bg-gray-600/30',          text: 'text-gray-400',          dot: 'bg-gray-500',          border: 'border-gray-600',            ring: 'ring-gray-500/30' },
  'gray-dim':     { bg: 'bg-gray-600/30',          text: 'text-gray-500',          dot: 'bg-gray-600',          border: 'border-gray-700',            ring: 'ring-gray-600/30' },
  'yellow':       { bg: 'bg-accent-yellow/20',     text: 'text-accent-yellow',     dot: 'bg-accent-yellow',     border: 'border-accent-yellow/40',    ring: 'ring-accent-yellow/30' },
  'peach':        { bg: 'bg-accent-peach/20',      text: 'text-accent-peach',      dot: 'bg-accent-peach',      border: 'border-accent-peach/40',     ring: 'ring-accent-peach/30' },
  'green':        { bg: 'bg-accent-green/20',      text: 'text-accent-green',      dot: 'bg-accent-green',      border: 'border-accent-green/40',     ring: 'ring-accent-green/30' },
  'green-strong': { bg: 'bg-accent-green/30',      text: 'text-accent-green',      dot: 'bg-accent-green',      border: 'border-accent-green/40',     ring: 'ring-accent-green/30' },
  'purple':       { bg: 'bg-accent-purple/20',     text: 'text-accent-purple',     dot: 'bg-accent-purple',     border: 'border-accent-purple/40',    ring: 'ring-accent-purple/30' },
  'blue':         { bg: 'bg-accent/20',            text: 'text-accent',            dot: 'bg-accent',            border: 'border-accent/40',           ring: 'ring-accent/30' },
  'red':          { bg: 'bg-accent-red/20',        text: 'text-accent-red',        dot: 'bg-accent-red',        border: 'border-accent-red/40',       ring: 'ring-accent-red/30' },
  'lavender':     { bg: 'bg-accent-lavender/20',   text: 'text-accent-lavender',   dot: 'bg-accent-lavender',   border: 'border-accent-lavender/40',  ring: 'ring-accent-lavender/30' },
  'teal':         { bg: 'bg-accent-teal/20',       text: 'text-accent-teal',       dot: 'bg-accent-teal',       border: 'border-accent-teal/40',      ring: 'ring-accent-teal/30' },
  'pink':         { bg: 'bg-accent-pink/20',       text: 'text-accent-pink',       dot: 'bg-accent-pink',       border: 'border-accent-pink/40',      ring: 'ring-accent-pink/30' },
};

// Every form of a token at once: {bg, text, dot, border, ring, badge, hex}; an unknown token is gray. hex is a
// getter, read when drawn, since SOVA_COLORS is filled by initColors() after this script loads.
function tokenClasses(token) {
  var key = Object.prototype.hasOwnProperty.call(TOKEN_CLASSES, token) ? token : 'gray';
  var c = TOKEN_CLASSES[key];
  return {
    bg: c.bg, text: c.text, dot: c.dot, border: c.border, ring: c.ring, badge: STATE_BADGE_CLASSES[key],
    get hex() { return stateHex(key); },
  };
}

// One value's entry in a table of the display registry (window.SOVA_DISPLAY, emitted by base.html): {label, color,
// ...}, or null when the table lacks the value or the page has no registry (home.html and setup.html do not extend
// base.html).
function displayRow(table, value) {
  var tables = window.SOVA_DISPLAY;
  var rows = tables && Object.prototype.hasOwnProperty.call(tables, table) ? tables[table] : null;
  return rows && value != null && Object.prototype.hasOwnProperty.call(rows, value) ? rows[value] : null;
}

// displayRow(), except that a value without an entry shows itself in gray, so nothing renders blank.
function displayEntry(table, value) {
  return displayRow(table, value) || { label: value == null ? '' : String(value), color: 'gray' };
}
