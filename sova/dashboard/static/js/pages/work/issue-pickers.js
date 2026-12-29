import { createOptionPicker } from '../../components/option-picker.js';

// What the issue drawer changes on the tracker: the issue's priority, its assignee and its labels, each a shared option
// picker with this issue's choices. `opts` is what all three pass on to it: { issue, error, iconHtml, onSaved, onFailed,
// onIdle }.

function _picker(field, label, opts, choices) {
  return createOptionPicker(Object.assign({
    label: label + ' of #' + opts.issue,
    url: apiUrl('/issues/' + encodeURIComponent(opts.issue) + '/' + field),
    field: field,
    failText: 'Could not change the ' + field + ' of #' + opts.issue,
  }, opts, choices));
}

var LEVELS = ['blocker', 'critical', 'high', 'medium', 'low'];

function _priorityIcon(level) {
  var img = document.createElement('img');
  img.src = priorityIconUrl(level);
  img.alt = '';
  img.width = 16;
  img.height = 16;
  return img;
}

export function createPriorityPicker(priority, opts) {
  var stored = (priority || '').toLowerCase();
  var levels = !stored || LEVELS.indexOf(stored) !== -1 ? LEVELS : LEVELS.concat(stored);
  return _picker('priority', 'Priority', opts, {
    value: stored,
    emptyText: 'No priority',
    options: levels.map(function(level) {
      return { value: level, text: priorityDisplayName(level), picture: function() { return _priorityIcon(level); } };
    }),
  });
}

// A round picture per person: the GitHub avatar over the name's first letter, which shows when there is no avatar (a
// Jira name) or it fails to load. No person is the outline of one.
function _avatars(names, isLogin, iconHtml) {
  var wrap = document.createElement('span');
  wrap.className = 'inline-flex items-center gap-0.5 shrink-0';
  wrap.setAttribute('aria-hidden', 'true');
  // Three at most: more would overflow the drawer's half-width button on a phone.
  (names.length ? names.slice(0, 3) : ['']).forEach(function(name) {
    var circle = document.createElement('span');
    circle.className = 'sova-avatar';
    if (name) circle.textContent = name.charAt(0).toUpperCase();
    else circle.innerHTML = iconHtml('user');
    if (name && isLogin) {
      var img = document.createElement('img');
      img.src = githubAvatarUrl(name);
      img.alt = '';
      img.setAttribute('data-hide-on-error', '');
      circle.appendChild(img);
    }
    wrap.appendChild(circle);
  });
  if (names.length > 3) {
    var more = document.createElement('span');
    more.className = 'text-xs text-gray-500';
    more.textContent = '+' + (names.length - 3);
    wrap.appendChild(more);
  }
  return wrap;
}

// The choices for an issue's assignees: the ones it has now when they are several (picking anyone else replaces them
// all), then me, nobody, and everyone else assigned to an issue of the project. `me` is empty when the project does
// not say who I am on its tracker.
export function assigneeChoices(assignees, me, people) {
  var isMe = function(name) { return !!me && name.toLowerCase() === me.toLowerCase(); };
  var mine = assignees.concat(people).filter(isMe)[0] || me;  // spelled as the tracker spells it
  var others = assignees.concat(people).filter(function(name, i, all) {
    return !isMe(name) && all.indexOf(name) === i;
  });
  others.sort(function(a, b) { return a.localeCompare(b); });
  return (assignees.length > 1 ? [{ names: assignees, text: assignees.join(', ') }] : [])
    .concat(mine ? [{ names: [mine], text: mine, note: 'you' }] : [])
    .concat([{ names: [], text: 'Unassigned' }])
    .concat(others.map(function(name) { return { names: [name], text: name }; }));
}

// who: { me, people, isLogin }: isLogin says the names are GitHub logins, so they have avatars.
export function createAssigneePicker(assignees, who, opts) {
  return _picker('assignee', 'Assignee', opts, {
    value: assignees.join(', '),
    options: assigneeChoices(assignees, who.me, who.people).map(function(choice) {
      return {
        value: choice.names.join(', '),
        text: choice.text,
        note: choice.note,
        picture: function() { return _avatars(choice.names, who.isLogin, opts.iconHtml); },
      };
    }),
  });
}

// `choices` are the labels the project offers; one the issue carries is offered whether or not it is among them.
export function createLabelPicker(labels, choices, opts) {
  var offered = labels.concat(choices).filter(function(name, i, all) { return all.indexOf(name) === i; });
  offered.sort(function(a, b) { return a.localeCompare(b); });
  return _picker('labels', 'Labels', opts, {
    field: 'label',
    value: labels,
    emptyText: 'No labels',
    buttonText: 'Edit',
    options: offered.map(function(name) { return { value: name, text: name }; }),
  });
}
