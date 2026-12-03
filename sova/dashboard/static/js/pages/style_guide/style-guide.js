// The style guide page: the colour swatches, read from the live CSS variables, the step pipeline of each role, and
// the toast demo buttons.

import { registerActions } from '../../components/actions.js';

var baseColors = [
  { name: 'Crust',    var: '--ctp-crust' },
  { name: 'Mantle',   var: '--ctp-mantle' },
  { name: 'Base',     var: '--ctp-base' },
  { name: 'Surface0', var: '--ctp-surface0' },
  { name: 'Surface1', var: '--ctp-surface1' },
  { name: 'Surface2', var: '--ctp-surface2' },
  { name: 'Overlay0', var: '--ctp-overlay0' },
  { name: 'Overlay1', var: '--ctp-overlay1' },
  { name: 'Text',     var: '--ctp-text' },
];

var accentColors = [
  { name: 'Blue',      var: '--ctp-blue' },
  { name: 'Green',     var: '--ctp-green' },
  { name: 'Red',       var: '--ctp-red' },
  { name: 'Yellow',    var: '--ctp-yellow' },
  { name: 'Mauve',     var: '--ctp-mauve' },
  { name: 'Teal',      var: '--ctp-teal' },
  { name: 'Peach',     var: '--ctp-peach' },
  { name: 'Sky',       var: '--ctp-sky' },
  { name: 'Lavender',  var: '--ctp-lavender' },
  { name: 'Flamingo',  var: '--ctp-flamingo' },
  { name: 'Pink',      var: '--ctp-pink' },
  { name: 'Rosewater', var: '--ctp-rosewater' },
  { name: 'Sapphire',  var: '--ctp-sapphire' },
  { name: 'Maroon',    var: '--ctp-maroon' },
];

var semanticColors = [
  { name: 'Accent',        var: '--color-accent' },
  { name: 'Accent Green',  var: '--color-accent-green' },
  { name: 'Accent Red',    var: '--color-accent-red' },
  { name: 'Accent Yellow', var: '--color-accent-yellow' },
  { name: 'Accent Purple', var: '--color-accent-purple' },
  { name: 'Surface',       var: '--color-surface' },
  { name: 'Surface Card',  var: '--color-surface-card' },
  { name: 'Border',        var: '--color-border' },
  { name: 'Text',          var: '--color-text' },
  { name: 'Text Muted',    var: '--color-text-muted' },
  { name: 'Text Faint',    var: '--color-text-faint' },
];

function renderSwatches(colors, targetId) {
  var el = document.getElementById(targetId);
  el.innerHTML = colors.map(function(c) {
    var hex = getCSSVar(c.var);
    return '<div class="flex flex-col items-center gap-1">' +
      '<div class="w-14 h-14 rounded-lg border border-gray-700/30" style="background:' + hex + '"></div>' +
      '<span class="text-xs text-gray-400">' + c.name + '</span>' +
      '<span class="text-xs text-gray-600 font-mono">' + hex + '</span>' +
    '</div>';
  }).join('');
}

export function init() {
  // First, so the toast demo buttons work even if a swatch or pipeline demo below throws.
  registerActions({
    'style-guide-toast': function(el, event, message, level) { showToast(message, level); },
  });

  renderSwatches(baseColors, 'base-swatches');
  renderSwatches(accentColors, 'accent-swatches');
  renderSwatches(semanticColors, 'semantic-swatches');

  // Pipeline demos
  var roles = ['developer', 'triage', 'researcher', 'reviewer'];
  var demo = document.getElementById('pipeline-demos');
  demo.innerHTML = roles.map(function(role) {
    return '<div>' +
      '<span class="text-xs text-gray-500 uppercase tracking-wide block mb-2">' + role + '</span>' +
      renderStepPipeline('develop', role, false) +
    '</div>';
  }).join('');
}
