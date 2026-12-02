// The Supervisor page's server values, from the template's page-data block (readPageData() in core/page.js).
// A leaf: it imports nothing from its siblings.

const data = readPageData();

export const prefix = data.prefix || '';
export const apiBase = prefix ? `${prefix}/api` : '/api';
export const githubRepo = data.githubRepo;
