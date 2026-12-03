// The Oversight page's entry: starts each module, then loads the status, findings and run history every 15 s while
// the tab is visible, and the persona preview once.

import { init as initActions } from '../../components/actions.js';
import { loadFindings, init as initFindings } from './findings.js';
import { loadPersona, init as initPersona } from './persona.js';
import { loadRuns } from './runs.js';
import { loadStatus, init as initStatus } from './status.js';

const POLL_MS = 15000;

initPageModules('oversight', [
  ['actions', initActions],
  ['status', initStatus],
  ['findings', initFindings],
  ['persona', initPersona],
]);

visibilityAwarePoll(() => { loadStatus(); loadFindings(); loadRuns(); }, POLL_MS);
loadPersona();
