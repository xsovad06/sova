// The Fleet Insights page's entry: starts each module, then loads the fleet data every 5 minutes while the tab is
// visible.

import { init as initActions } from '../../components/actions.js';
import { loadFleet, init as initInsights } from './insights.js';
import { init as initPropose } from './propose.js';

const POLL_MS = 5 * 60 * 1000;

initPageModules('fleet', [
  ['actions', initActions],
  ['insights', initInsights],
  ['propose', initPropose],
]);

visibilityAwarePoll(() => loadFleet(false), POLL_MS);
