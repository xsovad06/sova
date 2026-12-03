// The Oversight page's flash message, which every module reports its results through. A leaf: it imports nothing
// from its siblings.

export function flash(msg, type) {
  const el = document.getElementById('flash-msg');
  el.textContent = msg;
  el.className = 'mb-4 px-4 py-3 rounded text-sm ' +
    (type === 'error' ? 'bg-accent-red/10 border border-accent-red/30 text-accent-red'
                      : 'bg-accent-green/10 border border-accent-green/30 text-accent-green');
  el.classList.remove('hidden');
  setTimeout(() => el.classList.add('hidden'), 5000);
}
