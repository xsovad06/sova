// The run page's entry: starts each module; run.js does the first load and owns the live updates.

import { init as initActions } from '../../components/actions.js';
import { init as initControls } from './controls.js';
import { init as initRun } from './run.js';
import { init as initSteps } from './steps.js';

// run goes last: its init does the first load.
initPageModules('run', [
  ['actions', initActions],
  ['steps', initSteps],
  ['controls', initControls],
  ['run', initRun],
]);
