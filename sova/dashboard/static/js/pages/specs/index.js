// The Specs page's entry: starts each module; specs.js's init loads the specs once.

import { init as initActions } from '../../components/actions.js';
import { init as initSpecs } from './specs.js';

initPageModules('specs', [
  ['actions', initActions],
  ['specs', initSpecs],
]);
