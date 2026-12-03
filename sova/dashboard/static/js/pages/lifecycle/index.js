// The lifecycle page's entry: starts each module; lifecycle.js's init loads the lifecycle every 5 s while the tab is
// visible.

import { init as initActions } from '../../components/actions.js';
import { init as initLifecycle } from './lifecycle.js';

initPageModules('lifecycle', [
  ['actions', initActions],
  ['lifecycle', initLifecycle],
]);
