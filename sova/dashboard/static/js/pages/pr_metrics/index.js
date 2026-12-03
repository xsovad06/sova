// The PR Metrics page's entry: starts each module; metrics.js's init loads the panels once for the default window.

import { init as initActions } from '../../components/actions.js';
import { init as initBackfill } from './backfill.js';
import { init as initMetrics } from './metrics.js';

initPageModules('pr_metrics', [
  ['actions', initActions],
  ['backfill', initBackfill],
  ['metrics', initMetrics],
]);
