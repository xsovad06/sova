// The Fleet Manager home page's entry: starts each module; status.js's init polls the fleet status every 5 s.

import { init as initActions } from '../../components/actions.js';
import { init as initStatus } from './status.js';
import { init as initUninstall } from './uninstall.js';

initPageModules('home', [
  ['actions', initActions],
  ['status', initStatus],
  ['uninstall', initUninstall],
]);
