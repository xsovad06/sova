// The shared click dispatcher every page module uses (the Work, phone, queue, run and Supervisor pages).
//
// Markup that is rebuilt on every refresh (board cards, PR rows, history rows, planner
// cards) names its handler with data-action and passes arguments as a JSON array
// in data-args, instead of an inline onclick attribute. JSON replaces the old
// hand-escaped JS string literals, so a quote or newline in a title, label or
// merge-blocker text cannot break out of the attribute. A module's functions are not
// globals, so an inline onclick could not call them anyway.
//
// One listener on document.body resolves the closest [data-action] ancestor, which
// is also what lets a nested control (a link or button inside a clickable card)
// win over the card, the way event.stopPropagation() did for the inline handlers.
// A handler receives that element as its first argument: use it, not event.target,
// which may be a label or icon inside the button.
// It sits on body rather than document so a handler that calls
// event.stopPropagation() still keeps document-level listeners (the card-menu
// closer) from seeing the click.
//
// Action names share one namespace across every page that loads this module, so registering a name that another
// module already registered with a different handler is reported (tests/test_template_inline_script.py also checks
// that no two page modules register the same name).

// No prototype: a data-action named constructor or toString must read as unregistered, not resolve to an
// inherited Object.prototype member and be called with the click's arguments.
var _handlers = Object.create(null);

var _started = false;

export function registerActions(map) {
  Object.keys(map).forEach(function(name) {
    if (_handlers[name] && _handlers[name] !== map[name]) {
      console.warn('data-action registered twice, the later handler replaces the earlier one:', name);
    }
    _handlers[name] = map[name];
  });
}

// Only a same-origin path or an http(s) URL: a data-args value can come from server or tracker data, and a
// javascript: URL assigned to window.location would run in the dashboard's origin.
export function safeNavigationUrl(url) {
  if (typeof url !== 'string' || !url) return null;
  var parsed;
  try {
    parsed = new URL(url, window.location.href);
  } catch (unparsable) {
    return null;
  }
  return parsed.protocol === 'http:' || parsed.protocol === 'https:' ? parsed.href : null;
}

export function actionAttrs(name, args) {
  var attrs = ' data-action="' + name + '"';
  if (args && args.length) attrs += ' data-args="' + escapeHtml(JSON.stringify(args)) + '"';
  return attrs;
}

function _dispatch(e) {
  var el = e.target.closest('[data-action]');
  if (!el) return;
  var name = el.getAttribute('data-action');
  var handler = _handlers[name];
  if (!handler) {
    console.warn('No handler registered for data-action', name);
    return;
  }
  var raw = el.getAttribute('data-args');
  var args = [];
  if (raw) {
    try {
      args = JSON.parse(raw);
    } catch (err) {
      // A template mistake would otherwise throw out of the body listener and the click would do nothing, silently.
      console.error('Malformed data-args for data-action', name, raw, err);
      return;
    }
  }
  handler.apply(null, [el, e].concat(args));
}

export function init() {
  // A page that starts two module groups (the phone shell over a page) must not add a second body listener, which
  // would run every handler twice per click.
  if (_started) return;
  _started = true;
  registerActions({
    // A control inside a clickable card that must not trigger the card's own action
    // (links, checkboxes): the closest-action lookup already stops at it.
    'stop': function(el, e) { e.stopPropagation(); },
    'navigate': function(el, e, url) {
      var target = safeNavigationUrl(url);
      if (target) {
        window.location = target;
      } else {
        console.warn('Refusing to navigate to a non-http(s) URL', url);
      }
    },
  });
  document.body.addEventListener('click', _dispatch);

  // An <img> error event does not bubble, so catch it in the capture phase to hide an <img data-hide-on-error>
  // (a PR row's author avatar) that failed to load, without an inline onerror attribute.
  // It lives here, with the page-wide click listener, so it is in place whichever page module renders the markup.
  document.addEventListener('error', function(e) {
    if (e.target.matches && e.target.matches('img[data-hide-on-error]')) e.target.style.display = 'none';
  }, true);
}
