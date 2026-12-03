// The Reliability page's entry: starts its module, then loads every section once. Nothing polls.

import { loadReliability, init as initReliability } from './reliability.js';

initPageModules('reliability', [
  ['reliability', initReliability],
]);

loadReliability();
