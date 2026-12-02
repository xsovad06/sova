// The Supervisor page's entry: starts each panel's module, then the shared socket and the 30 s refresh.

import { init as initActions } from '../../components/actions.js';
import { loadDecisions, init as initDecisions } from './decisions.js';
import { init as initDrawer } from './drawer.js';
import { loadGraph, refitGraph, init as initGraph } from './graph.js';
import { init as initGraphSheet } from './graph-sheet.js';
import { init as initNextUp } from './next-up.js';
import { loadSupervisorPersona, init as initPersona } from './persona.js';
import { loadPlan, init as initPlan } from './plan.js';
import { loadCIBudget, loadPlannerHealth, loadQuota, loadStatus, init as initStatus } from './status.js';

initPageModules('supervisor', [
  ['actions', initActions],
  ['status', initStatus],
  ['graph', initGraph],
  ['next-up', initNextUp],
  ['drawer', initDrawer],
  ['plan', initPlan],
  ['decisions', initDecisions],
  ['persona', initPersona],
  ['graph-sheet', () => initGraphSheet({ refit: () => refitGraph() })],
]);

// Real-time graph invalidation arrives over the tab's shared status socket. The socket closes while the tab is
// hidden and a graph_invalidated sent then is lost, so every open after the first (the page's own startup load
// covers that one) re-reads the graph and plan. While the socket is down, the 30s poll below is the fallback.
let _supervisorSocketOpened = false;
subscribeSovaSocket({
  onOpen: () => {
    if (_supervisorSocketOpened) {
      loadGraph();
      loadPlan();
    }
    _supervisorSocketOpened = true;
  },
  onMessage: (msg) => {
    if (msg.type === 'graph_invalidated') {
      loadGraph();
      loadPlan();
    }
  },
});

// Loads every panel now and every 30s while the tab is visible; loadGraph re-renders only when the data changes.
visibilityAwarePoll(() => {
  loadStatus(); loadQuota(); loadCIBudget(); loadPlannerHealth(); loadDecisions(); loadGraph(); loadPlan();
  loadSupervisorPersona();
}, 30000);
