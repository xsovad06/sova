// The Connections page's entry: starts each module, then loads the provider and coding agent catalog once.

import { init as initActions } from '../../components/actions.js';
import { loadCatalog, init as initCatalog } from './catalog.js';
import { init as initControls } from './controls.js';

initPageModules('connections', [
  ['actions', initActions],
  ['catalog', initCatalog],
  ['controls', initControls],
]);

loadCatalog();
