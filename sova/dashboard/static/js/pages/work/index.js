// The Work page's entry: starts the Agents page modules it still hosts (the launch modal, PR tracker, agent cards,
// the plan, history, log viewer and live status) and the board's own modules. The shared click dispatcher goes first, since
// the others register their handlers into it.

import { init as initActions } from '../../components/actions.js';
import { init as initLaunchModal } from '../agents/launch-modal.js';
import { init as initPrTracker } from '../agents/pr-tracker.js';
import { init as initAgentCards } from '../agents/agent-cards.js';
import { init as initPlanCard } from '../agents/plan-card.js';
import { init as initHistory } from '../agents/history.js';
import { init as initLogViewer } from '../agents/log-viewer.js';
import { init as initLiveStatus } from '../agents/live-status.js';
import { init as initHeader } from './header.js';
import { init as initSelection } from './selection.js';
import { init as initBoard } from './board.js';
import { init as initChains } from './chains.js';
import { init as initDrawer } from './drawer.js';
import { init as initSearch } from './search.js';
import { init as initWorkActions } from './actions.js';

initPageModules('work', [
  ['actions', initActions],
  ['launch-modal', initLaunchModal],
  ['pr-tracker', initPrTracker],
  ['agent-cards', initAgentCards],
  ['plan-card', initPlanCard],
  ['history', initHistory],
  ['log-viewer', initLogViewer],
  ['live-status', initLiveStatus],
  ['header', initHeader],
  ['selection', initSelection],
  ['work-actions', initWorkActions],
  ['chains', initChains],
  ['drawer', initDrawer],
  ['search', initSearch],
  ['board', initBoard],
]);
