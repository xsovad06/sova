/* Each kind of run's name and colour, from the server's table (window.SOVA_RUN_ACTIONS).

   Exports: runActionColors, runActionFor, formatRole, roleColor */

/* Each kind of run's name, running form and colour token come from the server's table
   (sova.work.state.RUN_ACTIONS), emitted once per page as window.SOVA_RUN_ACTIONS. These helpers only
   normalize a stored role, look it up, and turn a colour token into classes. A page without the
   table (home.html and setup.html do not extend base.html) still shows the command or role name. */

var _RUN_ACTION_CLASSES = {
  blue:   { bg: 'bg-accent/20',        text: 'text-accent',        dot: 'bg-accent',        border: 'border-accent/40',        hexKey: 'accent' },
  green:  { bg: 'bg-accent-green/20',  text: 'text-accent-green',  dot: 'bg-accent-green',  border: 'border-accent-green/40',  hexKey: 'green' },
  mauve:  { bg: 'bg-accent-purple/20', text: 'text-accent-purple', dot: 'bg-accent-purple', border: 'border-accent-purple/40', hexKey: 'purple' },
  yellow: { bg: 'bg-accent-yellow/20', text: 'text-accent-yellow', dot: 'bg-accent-yellow', border: 'border-accent-yellow/40', hexKey: 'yellow' },
  teal:   { bg: 'bg-accent-teal/20',   text: 'text-accent-teal',   dot: 'bg-accent-teal',   border: 'border-accent-teal/40',   hexKey: 'teal' },
  gray:   { bg: 'bg-gray-500/20',      text: 'text-gray-400',      dot: 'bg-gray-500',      border: 'border-gray-600',         hexKey: 'muted' },
};

function runActionColors(token) {
  var c = Object.prototype.hasOwnProperty.call(_RUN_ACTION_CLASSES, token) ? _RUN_ACTION_CLASSES[token] : _RUN_ACTION_CLASSES.gray;
  return {
    bg: c.bg, text: c.text, dot: c.dot, border: c.border,
    get hex() { return sovaColor(c.hexKey); },
  };
}

// command:<name> without a leading slash or arguments, as sova.work.state.command_role() does; other roles unchanged.
function _commandRole(role) {
  if (role.indexOf('command:') !== 0) return role;
  var words = role.slice('command:'.length).trim().split(/\s+/);
  return 'command:' + words[0].replace(/^\/+/, '');
}

// The action a run performed: {key, label, running, color}. Mirrors sova.work.state.run_action() over the same table.
function runActionFor(role, pipelineVariant) {
  if (!role) return { key: 'auto', label: 'Auto', running: 'Running', color: 'gray' };
  var table = window.SOVA_RUN_ACTIONS;
  var own = function(obj, k) { return !!obj && Object.prototype.hasOwnProperty.call(obj, k); };
  var normalized = _commandRole(role);
  var key = null;
  if (table) {
    var byVariant = own(table.variants, role) ? table.variants[role] : null;
    if (own(byVariant, pipelineVariant || '')) key = byVariant[pipelineVariant];
    else if (own(table.roles, normalized)) key = table.roles[normalized];
  }
  if (key !== null && own(table.actions, key)) {
    var a = table.actions[key];
    return { key: key, label: a.label, running: a.running, color: a.color };
  }
  // An unlisted command or role named after a registered action takes that action's name and colour.
  var named = function(name, label) {
    if (table && own(table.actions, name)) {
      var reg = table.actions[name];
      return { key: name, label: reg.label, running: reg.running, color: reg.color };
    }
    return { key: name, label: label, running: 'Running', color: 'gray' };
  };
  if (normalized.indexOf('command:') === 0 && normalized !== 'command:') {
    var name = normalized.slice('command:'.length);
    // With the table loaded, an unlisted command reads like the server names it ("Health audit").
    return named(name, table ? name.charAt(0).toUpperCase() + name.slice(1).toLowerCase().replace(/-/g, ' ') : name);
  }
  return named(role, role);
}

function formatRole(role, pipelineVariant) {
  return runActionFor(role, pipelineVariant).label;
}

function roleColor(role, pipelineVariant) {
  return runActionColors(runActionFor(role, pipelineVariant).color);
}
