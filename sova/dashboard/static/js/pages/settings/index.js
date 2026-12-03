// The Settings page's entry: page.js's init reads the section list from the page-data block, then loads and draws
// the settings. It is async and shows its own failure on the page; a failure it could not show is logged here.

import { init as initPage } from './page.js';

initPageModules('settings', [
  ['page', function() { initPage().catch(function(e) { console.error('settings page: init failed', e); }); }],
]);
