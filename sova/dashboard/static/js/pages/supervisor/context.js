// The Supervisor page's server values, from the template's page-data block (readPageData() in core/page.js). API
// requests and page links go through the globals apiUrl() and pageUrl() (core/api.js), which scope a path to the
// project.
// A leaf: it imports nothing from its siblings.

// Read here, at module evaluation, so a malformed block is caught: a throw would abort the whole module graph before
// initPageModules() could name the failure. Without the block the drawer has no repository for its GitHub links.
function _readData() {
  try {
    return readPageData();
  } catch (e) {
    console.error('supervisor page: #page-data could not be read', e);
    return {};
  }
}

const data = _readData();

export const githubRepo = data.githubRepo;
