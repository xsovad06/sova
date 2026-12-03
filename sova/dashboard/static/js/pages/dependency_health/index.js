// The Dependency Health page's entry: starts each module; scan.js's init loads the last scan once.

import { init as initActions } from '../../components/actions.js';
import { init as initScan } from './scan.js';
import { init as initTable } from './table.js';

initPageModules('dependency_health', [
  ['actions', initActions],
  ['table', initTable],
  ['scan', initScan],
]);
