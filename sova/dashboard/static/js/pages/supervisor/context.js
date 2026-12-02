// The Supervisor page's server values, from the template's page-data block (readPageData() in core/page.js). API
// requests go through the global apiUrl() (core/api.js), the one place that scopes a path to the project.
// A leaf: it imports nothing from its siblings.

// Read here, at module evaluation, so a malformed block is caught: a throw would abort the whole module graph before
// initPageModules() could name the failure. Without the block the links and the graph fall back to the
// unprefixed paths.
function _readData() {
  try {
    return readPageData();
  } catch (e) {
    console.error('supervisor page: #page-data could not be read', e);
    return {};
  }
}

const data = _readData();

export const prefix = data.prefix || '';
export const githubRepo = data.githubRepo;
