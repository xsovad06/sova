/* Page start: reads the colour tokens, starts the sidebar polling and the batch bar. Loaded last, so every other
   core file is defined when it runs.

   Exports: nothing */

initColors();
_initGithubRepo();
initSidebarCollapse();
initSidebarTooltips();
initSidebarMore();
if (document.getElementById('activity-dot')) {
  initBrowserNotifications();
  startSidebarPolling();
} else if (document.getElementById('restart-banner')) {
  // Pages without the sidebar (Fleet home, Setup) still carry the restart banner.
  _pollRestartRequired();
  _restartPollInterval = setInterval(_pollRestartRequired, 15000);
}
initGlobalBatch();
