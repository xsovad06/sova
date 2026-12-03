// The Costs page's entry: starts its one module, which loads every section once.

import { init as initCosts } from './costs.js';

initPageModules('costs', [
  ['costs', initCosts],
]);
