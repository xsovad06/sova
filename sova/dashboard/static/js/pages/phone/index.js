// The phone page's (Home) entry: page.js's init starts the click dispatcher and each section, subscribes to the
// status socket and reloads the sections the socket says nothing about on its own timer.

import { init as initPage } from './page.js';

initPageModules('phone', [
  ['page', initPage],
]);
