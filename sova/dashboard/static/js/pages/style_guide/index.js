// The style guide page's entry: starts each module; style-guide.js's init draws the swatches and pipelines once.

import { init as initActions } from '../../components/actions.js';
import { init as initStyleGuide } from './style-guide.js';

initPageModules('style_guide', [
  ['actions', initActions],
  ['style-guide', initStyleGuide],
]);
