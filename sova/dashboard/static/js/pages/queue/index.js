// The queue page's entry: starts each module, then loads the queue every 15 s while the tab is visible.

import { init as initActions } from '../../components/actions.js';
import { init as initBulk } from './bulk.js';
import { init as initFilters } from './filters.js';
import { deselectAll, loadQueue, init as initQueue } from './queue.js';

initPageModules('queue', [
  ['actions', initActions],
  ['queue', initQueue],
  ['filters', initFilters],
  ['bulk', initBulk],
]);

// A finished or cancelled batch (core/batch.js) leaves a stale selection and stale states behind.
onGlobalBatchCleared(function() {
  deselectAll();
  loadQueue();
});

visibilityAwarePoll(loadQueue, 15000);
