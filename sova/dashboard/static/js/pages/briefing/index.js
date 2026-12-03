// The briefing page's entry: starts each module; briefing.js's init loads the briefing every 90 s while the tab is
// visible and refreshes its "Last updated" age every 30 s.

import { init as initActions } from '../../components/actions.js';
import { init as initBriefing } from './briefing.js';
import { init as initItems } from './items.js';

initPageModules('briefing', [
  ['actions', initActions],
  ['items', initItems],
  ['briefing', initBriefing],
]);
