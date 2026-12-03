/* API URLs, fetch helpers and the CSRF header, which a fetch() wrapper installed here adds to every mutating call.

   Exports: apiUrl, pageUrl, fetchAPI, getErrorDetail, csrfHeaders, jsonCsrfHeaders, CSRF_REJECTED_DETAIL, STALE_PAGE_DETAIL */

function apiUrl(path) {
  return (window.SOVA_API_PREFIX || '/api') + path;
}

/* A dashboard page's URL: path under the project's "/p/<slug>" prefix in hub mode (the server's own `prefix`), as is
   in single-project mode. `slug` names another project (the setup page links to the one it just installed) and
   defaults to the page's own when the argument is left out (an explicit empty or undefined slug adds no prefix). The slug is URL-encoded, so the result is safe in an href once HTML-escaped. */
function pageUrl(path, slug) {
  if (arguments.length < 2) slug = window.SOVA_PROJECT_SLUG;
  return (slug ? '/p/' + encodeURIComponent(slug) : '') + path;
}

async function fetchAPI(url, options) {
  var res = await fetch(url, options);
  if (!res.ok) throw new Error('API error: ' + res.status);
  return res.json();
}

async function getErrorDetail(res, fallback) {
  // A bodiless or detail-less error would otherwise show only the caller's generic text; the status
  // tells the operator whether the server is erroring (5xx) or rejecting the request (4xx).
  var withStatus = fallback + ' (HTTP ' + res.status + ')';
  try {
    var body = await res.json();
    if (!body.detail) return withStatus;
    if (Array.isArray(body.detail)) {
      return body.detail.map(function (item) {
        return (item && typeof item === 'object' && item.msg) ? item.msg : JSON.stringify(item);
      }).join('; ') || withStatus;
    }
    // A structured detail (budget_exceeded, suitability_blocked) carries its readable text as `message`.
    if (typeof body.detail === 'object' && body.detail.message) return body.detail.message;
    // An object detail without a `message` has no readable text: never render it as '[object Object]'.
    return typeof body.detail === 'string' ? body.detail : withStatus;
  }
  catch (_e) { return withStatus; }
}

/* Double-submit CSRF header for a state-changing fetch(): reads the
   sova_csrf cookie (set by issue_csrf_cookie() on a page's own GET route)
   and echoes it back as X-CSRF-Token, matching require_same_origin_csrf()'s
   comparison. Empty on a page that never issued the cookie, which the guard
   rejects the same as a mismatch: there is no silent bypass either way. */
function csrfHeaders() {
  var match = document.cookie.match(/(?:^|; )sova_csrf=([^;]*)/);
  return match ? {'X-CSRF-Token': decodeURIComponent(match[1])} : {};
}

/* Headers for a state-changing fetch() that sends a JSON body: every guarded
   POST in the dashboard needs both the content type and the CSRF echo. */
function jsonCsrfHeaders() {
  return Object.assign({'Content-Type': 'application/json'}, csrfHeaders());
}

/* Router-level CSRF enforcement (#1204) means every mutating route is guarded
   now, not just the handful that used to opt in individually, so every
   mutating fetch() in the dashboard needs the X-CSRF-Token header. Patching
   fetch() once here covers every existing call site (and any added later)
   without requiring each one to call csrfHeaders() itself. A call that
   already set the header explicitly is left alone.

   A rejected pair means the page itself is stale (opened before a dashboard
   restart or deploy, so it has no cookie), and only a reload fixes it. Callers
   show the 403 detail verbatim, so the wrapper rewrites that one detail into a
   reload hint and keeps one sticky toast with a Reload button on screen (never
   an automatic reload, which would discard an open form). The detail string
   must match CSRF_REJECTED_DETAIL in sova/dashboard/security.py. */
var CSRF_REJECTED_DETAIL = 'Missing or invalid CSRF token';
var STALE_PAGE_DETAIL = 'This page is out of date (the dashboard was restarted or updated). Reload the page and try again.';
var _stalePageToast = null;

function _notifyStalePage() {
  if (_stalePageToast && _stalePageToast.isConnected) return;
  _stalePageToast = showToast(STALE_PAGE_DETAIL, 'warning', 0, {
    label: 'Reload',
    onClick: function () { window.location.reload(); },
  });
}

function _rewriteCsrfRejection(res) {
  if (res.status !== 403) return res;
  return res.clone().json().then(function (body) {
    if (!body || body.detail !== CSRF_REJECTED_DETAIL) return res;
    _notifyStalePage();
    return new Response(JSON.stringify({detail: STALE_PAGE_DETAIL}), {
      status: res.status,
      statusText: res.statusText,
      headers: {'Content-Type': 'application/json'},
    });
  }, function () { return res; });
}

(function patchFetchForCsrf() {
  var MUTATING_METHODS = ['POST', 'PUT', 'PATCH', 'DELETE'];
  var originalFetch = window.fetch.bind(window);
  window.fetch = function (input, init) {
    init = init || {};
    var request = (typeof Request !== 'undefined' && input instanceof Request) ? input : null;
    var method = (init.method || (request && request.method) || 'GET').toUpperCase();
    if (MUTATING_METHODS.indexOf(method) === -1) return originalFetch(input, init);
    var headers = new Headers(init.headers || (request ? request.headers : {}));
    var echoed = '';
    if (!headers.has('X-CSRF-Token')) {
      var csrf = csrfHeaders();
      if (csrf['X-CSRF-Token']) {
        echoed = csrf['X-CSRF-Token'];
        headers.set('X-CSRF-Token', echoed);
      }
    }
    init = Object.assign({}, init, {headers: headers});
    return originalFetch(input, init).then(function (res) {
      /* A signed cookie is renewed past half its life, so a call whose header was read just before a
         concurrent response renewed it is refused as a mismatch. One retry with the renewed cookie
         recovers it; a Request object (a body that may be spent) and a caller's own header are not retried. */
      var renewed = csrfHeaders()['X-CSRF-Token'];
      if (res.status !== 403 || request || !echoed || !renewed || renewed === echoed) return res;
      return res.clone().json().then(function (body) {
        if (!body || body.detail !== CSRF_REJECTED_DETAIL) return res;
        var retryHeaders = new Headers(headers);
        retryHeaders.set('X-CSRF-Token', renewed);
        return originalFetch(input, Object.assign({}, init, {headers: retryHeaders}));
      }, function () { return res; });
    }).then(_rewriteCsrfRejection);
  };
})();
