/* Catppuccin colour tokens (SOVA_COLORS, read from style.css) and the state colour tables.

   Exports: getCSSVar, initColors, sovaColor, window.SOVA_COLORS, STATE_BADGE_CLASSES, stateBadgeClasses, stateHex,
   PHASE_STATUS_COLORS, phaseStatusColors, SPEC_STATUS_CONFIG, specStatusConfig, SPEC_COMPLEXITY_COLORS,
   specComplexityColor */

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

/* State colors. The API decides which token a state gets (state_color, from
   sova/dashboard/services/work_state.py); these two lookups only turn a token into
   badge classes or a hex, so no page keeps its own state-to-color table. */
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
};

function stateBadgeClasses(token) {
  return Object.prototype.hasOwnProperty.call(STATE_BADGE_CLASSES, token) ? STATE_BADGE_CLASSES[token] : STATE_BADGE_CLASSES.gray;
}

var _STATE_HEX_KEYS = {
  'gray': 'gray', 'gray-dim': 'grayDim', 'yellow': 'yellow', 'peach': 'peach', 'green': 'green',
  'green-strong': 'greenStrong', 'purple': 'purple', 'blue': 'accent', 'red': 'red', 'lavender': 'lavender',
};

function stateHex(token) {
  var key = Object.prototype.hasOwnProperty.call(_STATE_HEX_KEYS, token) ? _STATE_HEX_KEYS[token] : 'gray';
  return sovaColor(key);
}

var PHASE_STATUS_COLORS = {
  completed: { bg: 'bg-accent-green',  text: 'text-accent-green',  ring: 'ring-accent-green/30' },
  active:    { bg: 'bg-accent',        text: 'text-accent',        ring: 'ring-accent/30' },
  failed:    { bg: 'bg-accent-red',    text: 'text-accent-red',    ring: 'ring-accent-red/30' },
  stopped:   { bg: 'bg-accent-purple', text: 'text-accent-purple', ring: 'ring-accent-purple/30' },
  skipped:   { bg: 'bg-gray-600',      text: 'text-gray-500',      ring: 'ring-gray-600/30' },
  'default': { bg: 'bg-gray-700',      text: 'text-gray-500',      ring: 'ring-gray-700/30' },
};

function phaseStatusColors(status) {
  return Object.prototype.hasOwnProperty.call(PHASE_STATUS_COLORS, status) ? PHASE_STATUS_COLORS[status] : PHASE_STATUS_COLORS['default'];
}

var SPEC_STATUS_CONFIG = {
  draft:    { label: 'Draft',    badge: 'bg-accent-yellow/20 text-accent-yellow', border: 'border-accent-yellow/30' },
  approved: { label: 'Approved', badge: 'bg-accent-green/20 text-accent-green',   border: 'border-accent-green/30' },
  rejected: { label: 'Rejected', badge: 'bg-accent-red/20 text-accent-red',       border: 'border-accent-red/30' },
};

function specStatusConfig(status) {
  return Object.prototype.hasOwnProperty.call(SPEC_STATUS_CONFIG, status) ? SPEC_STATUS_CONFIG[status] : SPEC_STATUS_CONFIG.draft;
}

var SPEC_COMPLEXITY_COLORS = {
  trivial:  'bg-gray-600/30 text-gray-400',
  simple:   'bg-accent-green/20 text-accent-green',
  moderate: 'bg-accent-yellow/20 text-accent-yellow',
  complex:  'bg-accent-red/20 text-accent-red',
  unknown:  'bg-gray-600/30 text-gray-500',
};

function specComplexityColor(complexity) {
  return Object.prototype.hasOwnProperty.call(SPEC_COMPLEXITY_COLORS, complexity) ? SPEC_COMPLEXITY_COLORS[complexity] : SPEC_COMPLEXITY_COLORS.unknown;
}
