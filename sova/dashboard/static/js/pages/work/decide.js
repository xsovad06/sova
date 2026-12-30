import { entryKey } from './board.js';

// Deciding a finding the PR's last address cycle left for the user, in the issue drawer: a text field and two buttons
// under each waiting finding (board.js, waitingHtml()). The buttons post through actions.js ('work-decide').
//
// The drawer is drawn again on every board change, so what is typed is kept here, by finding and question, until the
// decision is posted: a redraw, another card or a refused decision never loses it. A question that changed starts
// with an empty field.

var _drafts = new Map();

function _key(ref, version) { return ref + ' ' + version; }

// The text to post for a finding: what was typed, else the answer already on the PR.
export function decisionText(ref, version, answer) {
  var typed = _drafts.get(_key(ref, version));
  return typed !== undefined ? typed : answer || '';
}

export function forgetDecision(ref, version) { _drafts.delete(_key(ref, version)); }

function _button(label, variant, disabled, args) {
  return sovaBtn(label, {
    variant: variant, disabled: disabled,
    attrs: { 'data-action': 'work-decide', 'data-decide': '', 'data-args': JSON.stringify(args) },
  });
}

// How many of the PR's waiting findings still have no answer, `but` left out.
function _undecided(entry, but) {
  return (entry.waiting_findings || []).filter(function(w) { return w !== but && !w.answer; }).length;
}

// The field and the buttons of one waiting finding. A run acts on every answer at once, so while another finding is
// undecided an answer can also be posted alone, leaving the run to the last decision.
export function decisionHtml(entry, w) {
  var pr = entry.pr_number || (entry.pr && entry.pr.number);
  if (!w.ref || !pr) return '';
  var text = decisionText(w.ref, w.version, w.answer);
  var busy = actionIsRunning(entryKey(entry));
  var off = busy || !text.trim();
  var args = [entry.number == null ? null : entry.number, pr, w.ref, w.version, w.answer || ''];
  var alone = _undecided(entry, w)
    ? _button('Answer', 'secondary', off, args.concat('answer', false))
    : '';
  return '<div class="mt-2 flex flex-col gap-2">' +
    (w.answer ? '<p class="text-xs text-accent-green">You answered this. No run has carried it out yet.</p>' : '') +
    '<textarea class="sova-input resize-y" rows="3" maxlength="2000" data-decision-text="' + escapeHtml(w.ref) + '"' +
      ' data-decision-version="' + escapeHtml(w.version) + '" aria-label="Your decision: ' + escapeHtml(w.question || w.finding) + '"' +
      ' placeholder="Your answer, or why it is fine as it is"' + (busy ? ' readonly' : '') + '>' + escapeHtml(text) + '</textarea>' +
    '<div class="flex flex-wrap items-center gap-2">' +
      _button('Answer and rerun', 'primary', off, args.concat('answer', true)) + alone +
      _button('Accept as is', 'secondary', off, args.concat('accept', false)) +
    '</div></div>';
}

// What the buttons lead to, once under the findings: which address cycle a rerun is, or what holds it back.
export function decisionNote(entry) {
  if (!(entry.waiting_findings || []).length) return '';
  var alone = entry.waiting_findings.some(function(w) { return _undecided(entry, w) > 0; });
  var waits = alone ? 'Answer alone leaves the run to your last decision. ' : '';
  return waits + (entry.rerun_note || '');
}

// True while the user types a decision or is on one of its buttons: a redraw would take either from under them.
export function isTypingDecision() {
  var el = document.activeElement;
  return !!(el && el.matches && el.matches('[data-decision-text], [data-decide]'));
}

// Takes the focus from the field once its button is pressed. Safari on a phone leaves it there, which would hold every
// redraw back (isTypingDecision()) and keep the keyboard over the result.
export function leaveDecision() {
  if (isTypingDecision()) document.activeElement.blur();
}

// Keeps what is typed, and turns the finding's buttons on once there is something to post.
export function onDecisionInput(e) {
  var field = e.target;
  if (!field || !field.matches || !field.matches('[data-decision-text]')) return;
  _drafts.set(_key(field.getAttribute('data-decision-text'), field.getAttribute('data-decision-version')), field.value);
  var box = field.closest('[data-waiting]');
  if (!box) return;
  box.querySelectorAll('[data-decide]').forEach(function(b) { b.disabled = !field.value.trim(); });
}
