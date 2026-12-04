/* Each kind of run's name and colour, from the display registry (window.SOVA_DISPLAY.run_actions).

   Exports: runActionTable, runActionFor, formatRole, roleColor */

/* Each kind of run's name, running form and colour token come from the server's table
   (sova.work.display.RUN_ACTIONS), emitted once per page in window.SOVA_DISPLAY. These helpers only normalize a
   stored role and look it up; tokenClasses() (colors.js) turns the token into classes. A page without the registry
   (home.html and setup.html do not extend base.html) still shows the command or role name. */

// The run action table, or null on a page without the registry.
function runActionTable() {
  var tables = window.SOVA_DISPLAY;
  return (tables && tables.run_actions) || null;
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
  var table = runActionTable();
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
  return tokenClasses(runActionFor(role, pipelineVariant).color);
}
