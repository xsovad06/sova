// The Roles page's entry: starts each module; roles.js's init loads the roles once.

import { init as initActions } from '../../components/actions.js';
import { init as initRoles } from './roles.js';

initPageModules('roles', [
  ['actions', initActions],
  ['roles', initRoles],
]);
