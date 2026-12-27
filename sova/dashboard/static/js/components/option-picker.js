// A picker for one value of an issue (its priority, its assignee): a button showing the current choice's picture and
// name that opens a menu of the choices, the current one checked. Choosing one saves it with a PUT, shows that it is
// saving, and shows the API's own error message when the save fails, returning to the stored value.
//
// It holds nothing page-specific: a page passes the choices, the current value and what to do after a save.
// While its menu is open, or a save is in flight, the picker carries data-open or data-saving, so a page can
// hold a redraw that would replace it; onIdle tells the page when it may redraw (the menu closed without a
// save, or a save ended), and onFailed carries a failed save's message to a picker the page draws afresh.

// opts: { label, options, value, emptyText, url, field, failText, error, onSaved(value), onFailed(message), onIdle(),
// iconHtml(name) }. Each option is { value, text, note, picture() }: picture returns a new element for the choice, note
// is a muted word after its name in the menu. A value no option has shows as emptyText. The save sends
// { [field]: value } to url. iconHtml, when given, returns a named icon's SVG markup (the page's own icon set) for the
// button's chevron and the current choice's check. Returns the element.
export function createOptionPicker(opts) {
  var iconHtml = opts.iconHtml || function() { return ''; };
  var stored = opts.value;

  var wrap = document.createElement('div');
  wrap.className = 'sova-option-picker flex flex-col gap-1 min-w-0';

  var row = document.createElement('div');
  row.className = 'relative flex items-center gap-2';

  var button = document.createElement('button');
  button.type = 'button';
  button.className = 'sova-option-picker-btn';
  button.setAttribute('aria-haspopup', 'listbox');
  button.setAttribute('aria-expanded', 'false');

  var menu = document.createElement('ul');
  menu.className = 'sova-option-picker-menu';
  menu.setAttribute('role', 'listbox');
  menu.setAttribute('aria-label', opts.label);
  menu.hidden = true;

  var status = document.createElement('span');
  status.className = 'sr-only';
  status.setAttribute('role', 'status');

  var error = document.createElement('p');
  error.className = 'hidden text-xs text-accent-red';
  error.setAttribute('role', 'alert');
  if (opts.error) {
    error.textContent = opts.error;
    error.classList.remove('hidden');
  }

  function textSpan(text, cls) {
    var span = document.createElement('span');
    span.className = cls;
    span.textContent = text;
    return span;
  }

  // `busy` stands in for the name while a save runs: text beside the button would squeeze the name in a narrow column.
  function drawButton(busy) {
    var current = opts.options.filter(function(o) { return o.value === stored; })[0];
    var text = current ? current.text : opts.emptyText;
    button.textContent = '';
    button.setAttribute('aria-label', opts.label + ': ' + text);
    if (current) button.appendChild(current.picture());
    button.appendChild(textSpan(busy || text, 'truncate'));
    var chevron = document.createElement('span');
    chevron.className = 'sova-option-picker-chevron';
    chevron.setAttribute('aria-hidden', 'true');
    chevron.innerHTML = iconHtml('chevron-down');
    button.appendChild(chevron);
  }

  function drawMenu() {
    menu.textContent = '';
    opts.options.forEach(function(option) {
      var item = document.createElement('li');
      item.setAttribute('role', 'option');
      item.setAttribute('aria-selected', option.value === stored ? 'true' : 'false');
      item.dataset.value = option.value;
      item.tabIndex = -1;
      item.className = 'sova-option-picker-option';
      item.appendChild(option.picture());
      item.appendChild(textSpan(option.text, 'break-words min-w-0'));
      if (option.note) item.appendChild(textSpan(option.note, 'text-xs text-gray-500'));
      var check = document.createElement('span');
      check.className = 'sova-option-picker-check';
      check.setAttribute('aria-hidden', 'true');
      if (option.value === stored) check.innerHTML = iconHtml('check');
      item.appendChild(check);
      menu.appendChild(item);
    });
  }

  function items() { return Array.prototype.slice.call(menu.querySelectorAll('[role="option"]')); }

  function onOutside(e) {
    if (!wrap.contains(e.target)) {
      close(false);
      idle();
    }
  }

  function open() {
    drawMenu();
    menu.hidden = false;
    wrap.dataset.open = 'true';
    button.setAttribute('aria-expanded', 'true');
    var choices = items();
    var current = choices.filter(function(i) { return i.dataset.value === stored; })[0] || choices[0];
    if (current) current.focus();
    document.addEventListener('mousedown', onOutside, true);
  }

  function close(refocus) {
    if (menu.hidden) return;
    menu.hidden = true;
    delete wrap.dataset.open;
    button.setAttribute('aria-expanded', 'false');
    document.removeEventListener('mousedown', onOutside, true);
    if (refocus) button.focus();
  }

  // The picker has nothing in flight: a page holding a redraw for it may apply it now.
  function idle() {
    if (opts.onIdle && !wrap.dataset.open && !wrap.dataset.saving) opts.onIdle();
  }

  async function save(wanted) {
    close(true);
    if (wanted === stored) {
      idle();
      return;
    }
    var previous = stored;
    stored = wanted;
    drawButton('Saving...');
    wrap.dataset.saving = 'true';
    button.disabled = true;
    status.textContent = 'Saving...';
    error.classList.add('hidden');
    try {
      var res = await fetch(opts.url, {
        method: 'PUT',
        headers: jsonCsrfHeaders(),
        body: JSON.stringify({ [opts.field]: wanted }),
      });
      if (!res.ok) throw new Error(await getErrorDetail(res, opts.failText));
      drawButton();
      status.textContent = 'Saved';
      if (opts.onSaved) opts.onSaved(wanted);
    } catch (e) {
      stored = previous;
      drawButton();
      status.textContent = '';
      error.textContent = (e && e.message) || opts.failText;
      error.classList.remove('hidden');
      if (opts.onFailed) opts.onFailed(error.textContent);
    } finally {
      button.disabled = false;
      delete wrap.dataset.saving;
      idle();
    }
  }

  button.addEventListener('click', function(e) {
    e.stopPropagation();
    if (menu.hidden) {
      open();
    } else {
      close(true);
      idle();
    }
  });
  button.addEventListener('keydown', function(e) {
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') { e.preventDefault(); open(); }
  });
  menu.addEventListener('click', function(e) {
    e.stopPropagation();
    var item = e.target.closest('[role="option"]');
    if (item) save(item.dataset.value);
  });
  menu.addEventListener('keydown', function(e) {
    var choices = items();
    var at = choices.indexOf(document.activeElement);
    if (e.key === 'ArrowDown') { e.preventDefault(); choices[Math.min(at + 1, choices.length - 1)].focus(); }
    else if (e.key === 'ArrowUp') { e.preventDefault(); choices[Math.max(at - 1, 0)].focus(); }
    else if (e.key === 'Home') { e.preventDefault(); choices[0].focus(); }
    else if (e.key === 'End') { e.preventDefault(); choices[choices.length - 1].focus(); }
    else if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); if (at >= 0) save(choices[at].dataset.value); }
    else if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); close(true); idle(); }
    else if (e.key === 'Tab') { close(false); idle(); }
  });

  drawButton();
  row.appendChild(button);
  row.appendChild(menu);
  row.appendChild(status);
  wrap.appendChild(row);
  wrap.appendChild(error);
  return wrap;
}
