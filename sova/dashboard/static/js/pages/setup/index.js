// The setup page's entry: starts each module, then lists the first allowed browse root.

import { init as initActions } from '../../components/actions.js';
import { browseTo, init as initBrowser } from './browser.js';
import { init as initForm } from './form.js';
import { init as initInstall } from './install.js';
import { init as initJira } from './jira.js';

initPageModules('setup', [
  ['actions', initActions],
  ['browser', initBrowser],
  ['install', initInstall],
  ['jira', initJira],
  ['form', initForm],
]);

// An empty path lets the server pick the first allowed root. browseTo() reports its own failures and never rejects.
browseTo('');
