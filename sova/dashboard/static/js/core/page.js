/* What a page's ES modules share at start: the server values its template passes in the one
   <script type="application/json" id="page-data"> block (written with Jinja's |tojson), so no Jinja is
   interpolated into JavaScript, and the loop that starts its modules.

   Exports: readPageData, initPageModules */

var _pageDataCache = null;

/* The page's data object. A page that declares no block reads {}; a block that does not parse throws, since a page
   running on missing values would look loaded while every request it sends is wrong. */
function readPageData() {
  if (_pageDataCache) return _pageDataCache;
  var el = document.getElementById('page-data');
  if (!el) return (_pageDataCache = {});
  var parsed = JSON.parse(el.textContent);
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new Error('#page-data must hold a JSON object');
  }
  return (_pageDataCache = parsed);
}

/* Runs a page's module inits in order, each on its own: one that throws (an id renamed in the template, a restricted
   browser context) is logged and does not stop the rest. inits is a list of [name, init] pairs; the shared click
   dispatcher (pages/agents/actions.js) goes first, since the others register their handlers into it. */
function initPageModules(page, inits) {
  inits.forEach(function(entry) {
    try {
      entry[1]();
    } catch (e) {
      console.error(page + ' page: ' + entry[0] + ' init failed', e);
    }
  });
}
