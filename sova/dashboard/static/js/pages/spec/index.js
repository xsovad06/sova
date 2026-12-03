// The spec page's entry: starts each module; review.js's init loads the spec once.

import { init as initActions } from '../../components/actions.js';
import { init as initRender } from './render.js';
import { init as initReview } from './review.js';

// review goes last: its init does the first load, which renders through render.js.
initPageModules('spec', [
  ['actions', initActions],
  ['render', initRender],
  ['review', initReview],
]);
