/* Toasts and browser notifications.

   Exports: showToast, MAX_TOASTS, initBrowserNotifications, requestNotificationPermission, dismissPermissionBanner,
   sendBrowserNotification */

var _browserNotifPermission = 'default';
// The banner's buttons are bound once, however often initBrowserNotifications() runs, so one click never asks twice.
var _notifBannerBound = false;

function initBrowserNotifications() {
  // The banner's buttons are bound here rather than by an inline onclick (tests/test_template_inline_script.py).
  // Each is null-guarded: home.html and setup.html load the core scripts without base.html's banner.
  if (!_notifBannerBound) {
    _notifBannerBound = true;
    var dismiss = document.getElementById('notif-permission-dismiss');
    if (dismiss) dismiss.addEventListener('click', dismissPermissionBanner);
    // Enable has nothing to ask for without the Notification API (the banner then stays hidden too).
    var enable = 'Notification' in window ? document.getElementById('notif-permission-enable') : null;
    if (enable) enable.addEventListener('click', requestNotificationPermission);
  }
  if (!('Notification' in window)) return;
  _browserNotifPermission = Notification.permission;

  if (_browserNotifPermission === 'default' && !localStorage.getItem('sova-notif-dismissed')) {
    var banner = document.getElementById('notif-permission-banner');
    if (banner) {
      banner.classList.remove('hidden');
      banner.classList.add('flex');
    }
  }
}

function requestNotificationPermission() {
  if (!('Notification' in window)) return;
  Notification.requestPermission().then(function(result) {
    _browserNotifPermission = result;
    var banner = document.getElementById('notif-permission-banner');
    if (banner) banner.classList.toggle('hidden', true);
  });
}

function dismissPermissionBanner() {
  localStorage.setItem('sova-notif-dismissed', '1');
  var banner = document.getElementById('notif-permission-banner');
  if (banner) banner.classList.toggle('hidden', true);
}

function sendBrowserNotification(title, body) {
  if (_browserNotifPermission !== 'granted') return;
  if (document.hasFocus()) return;
  try {
    var notif = new Notification(title, {
      body: body,
      icon: '/static/favicon-32x32.png',
      tag: 'sova-' + Date.now(),
    });
    notif.onclick = function() {
      window.focus();
      notif.close();
    };
  } catch (e) { /* ignore */ }
}

var _toastContainer = null;
var MAX_TOASTS = 3;

function _ensureToastContainer() {
  if (_toastContainer) return;
  _toastContainer = document.createElement('div');
  _toastContainer.id = 'toast-container';
  document.body.appendChild(_toastContainer);
}

/* duration: milliseconds before auto-dismiss (default 6000); 0 keeps the toast
   until the user dismisses it. action: optional {label, onClick} rendered as a
   button beside the dismiss control. Returns the toast element. */
function showToast(message, type, duration, action) {
  _ensureToastContainer();

  while (_toastContainer.children.length >= MAX_TOASTS) {
    _toastContainer.removeChild(_toastContainer.firstChild);
  }

  var typeClass = type === 'warning' ? 'sova-toast-warning' :
                  type === 'error'   ? 'sova-toast-error' :
                  type === 'success' ? 'sova-toast-success' :
                                       'sova-toast-info';

  var toast = document.createElement('div');
  toast.className = 'sova-toast ' + typeClass;
  toast.innerHTML =
    '<div style="flex:1;min-width:0">' +
      '<p class="text-sm text-gray-200">' + escapeHtml(message) + '</p>' +
      '<p class="text-xs text-gray-500 mt-0.5">' + escapeHtml(new Date().toLocaleTimeString()) + '</p>' +
    '</div>' +
    '<button onclick="this.parentElement.remove()" class="text-gray-500 hover:text-gray-300 text-sm shrink-0 ml-2" aria-label="Dismiss">&times;</button>';

  if (action) {
    var actionBtn = document.createElement('button');
    actionBtn.className = 'sova-btn sova-btn-warning shrink-0 ml-2';
    actionBtn.textContent = action.label;
    actionBtn.addEventListener('click', action.onClick);
    toast.insertBefore(actionBtn, toast.lastChild);
  }

  _toastContainer.appendChild(toast);

  requestAnimationFrame(function() {
    requestAnimationFrame(function() {
      toast.classList.add('sova-toast-visible');
    });
  });

  if (duration === 0) return toast;
  setTimeout(function() {
    toast.classList.remove('sova-toast-visible');
    setTimeout(function() {
      if (toast.parentElement) toast.remove();
    }, 300);
  }, duration !== undefined && duration !== null ? duration : 6000);
  return toast;
}
