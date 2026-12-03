// The Commands page's entry: starts the shared click dispatcher, then its one module, which loads the commands once.

import { init as initActions } from '../../components/actions.js';
import { init as initCommands } from './commands.js';

initPageModules('commands', [
  ['actions', initActions],
  ['commands', initCommands],
]);
