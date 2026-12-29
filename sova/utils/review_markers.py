"""Machine-readable markers SOVA embeds in GitHub pull request reviews.

Leaf module (no intra-project imports) so the pipeline steps under
``sova/core/`` and the dashboard's verdict resolver can share one definition
without pulling ``sova.roles`` into an import cycle.

The markers:

* ``<!-- sova-review: {verdict} sha={sha} -->`` opens every SOVA review body
  (formatted by ``sova.core.review.formatting``). The dashboard reads the
  verdict and the reviewed commit from it.
* ``<!-- sova-review-partial -->`` marks a review that left files unread, whatever else it found, so no
  re-review takes its commit as already reviewed.
* ``<!-- sova-review-advisory: {count} -->`` follows an approving verdict that
  recorded advisory findings, which ``review.final_fix_pass`` sends to one
  address cycle.
* ``<!-- sova-addressed: sha={sha} -->`` opens the summary an address cycle
  posts once it has pushed its fixes. It is posted as a COMMENT-state PR
  review, not an issue comment, so it arrives in the same review history
  (with a server timestamp) that the verdict scan already reads: a review body
  newer than the verdict carrying this marker means the verdict has been
  addressed. Both the autonomous address-review pipeline
  (``ResolveReviewThreadsStep``) and the ``/address-pr`` command (through ``sova finish-address``) emit it, so
  the two address paths are tracked the same way. One summary is posted per
  pushed head, so a retry finds the marker for its head and posts no second one
  (``sova finish-address`` updates that summary in place instead); a pipeline
  cycle that pushed nothing always posts its own marker, so the budget counts it.
  A ``<!-- sova-addressed-lines: {n} -->`` line under it states the cycle's size in the PR's own patch, left out
  when it could not be read or the round left work open. A separate marker, so a reader that predates it still
  counts the round.
  Only a summary SOVA's own login wrote counts.
* ``<!-- sova-pre-push-review: run={run} sha={sha} -->`` under a ``sova-addressed`` marker says the summary is of the
  review a developer run made of its own diff before the PR existed, and names that run and the commit reviewed (no
  ``sha`` when part of the diff went unread). That commit is what the first review on the PR compares against.
* ``<!-- sova-handled: <ref> ... -->`` closes a ``sova finish-address`` summary
  and names the review-body claims it recorded as verified (fixed or already
  fixed). A later round retires exactly those claims; a declined, uncertain or
  unprocessed claim stays listed.
* ``<!-- sova-declined-closed: <thread id> ... -->`` names the review threads
  SOVA answered as declined and resolved on the summary's head. A rerun on that
  head finds SOVA's declined reply as the last word of an unresolved thread in
  two cases GitHub's thread state cannot tell apart: the earlier resolve failed
  (retry it) or a person reopened the thread since (leave it open). A thread
  this marker names was resolved, so it is the second.
* ``<!-- sova-waiting: <row>=<ref>[,<comment id>] ... -->`` names each row of the summary the cycle left for the
  operator (a question only a person can answer, or a finding set aside for assessment) and the finding it is about.
  While that summary is on the PR's head, those findings wait for a decision, not for another address cycle.
"""

from __future__ import annotations

import html
import re
from collections.abc import Iterable

# Opens the summary of a review the model could not complete (``ReviewResult.unavailable_summary()``).
# A review that failed outright carries exactly ``REVIEW_UNAVAILABLE_PREFIX`` followed by the causes;
# a panel review of an unsplit diff that reviewed some dimensions but got no summary carries
# ``REVIEW_UNAVAILABLE_PREFIX + REVIEW_UNAVAILABLE_PARTIAL``. A partly reviewed split diff carries neither.
REVIEW_UNAVAILABLE_PREFIX = "LLM review unavailable"
REVIEW_UNAVAILABLE_PARTIAL = " for part of the diff"


def reviewed_nothing(summary: str) -> bool:
    """True when a reviewer run's summary says the model reviewed none of the diff."""
    return summary.startswith(REVIEW_UNAVAILABLE_PREFIX) and not summary.startswith(
        REVIEW_UNAVAILABLE_PREFIX + REVIEW_UNAVAILABLE_PARTIAL
    )


SOVA_ADDRESSED_MARKER_RE = re.compile(
    r"<!--\s*sova-addressed(?:\s*:\s*sha=([0-9a-f]{7,40}))?\s*-->",
    re.IGNORECASE,
)

SOVA_VERDICT_MARKER_RE = re.compile(
    r"<!--\s*sova-review:\s*(approve|revise|block)(?:\s+sha=([0-9a-f]{7,40}))?\s*-->",
    re.IGNORECASE,
)

# Closes a finish-address summary: the review-body claim refs (``review:<id>[#<n>]@<digest>``) it verified.
SOVA_HANDLED_MARKER_RE = re.compile(r"<!--\s*sova-handled:([^<>]*)-->", re.IGNORECASE)
# A verified claim ref: a review-body claim, a conversation comment's claim (by position and digest, or by the
# reviewer's own finding id, which never starts with a digit: a positional ``comment:<id>#<n>`` counts only with its
# digest, which binds it to the claim's text), or a reviewer handoff entry GitHub does not show.
_HANDLED_REF_RE = re.compile(
    r"review:\d{1,20}(?:#\d{1,9})?@[0-9a-f]{8}"
    r"|comment:\d{1,20}(?:#\d{1,9})?@[0-9a-f]{8}|comment:\d{1,20}#[A-Za-z_][\w-]{0,63}"
    r"|handoff:[0-9a-f]{12}"
)

# Names the review threads (GraphQL node ids) SOVA answered as declined and resolved on the summary's head.
SOVA_DECLINED_CLOSED_MARKER_RE = re.compile(r"<!--\s*sova-declined-closed:([^<>]*)-->", re.IGNORECASE)
_THREAD_NODE_ID_RE = re.compile(r"[A-Za-z0-9_=-]{1,128}")

# Names the summary rows left for the operator: the row's number, the finding's ref and a thread's comment id.
SOVA_WAITING_MARKER_RE = re.compile(r"<!--\s*sova-waiting:([^<>]*)-->", re.IGNORECASE)
_WAITING_REF_RE = re.compile(rf"thread:{_THREAD_NODE_ID_RE.pattern}|{_HANDLED_REF_RE.pattern}")
_WAITING_ENTRY_RE = re.compile(rf"(\d{{1,4}})=({_WAITING_REF_RE.pattern})(?:,(\d{{1,20}}))?")

# A git object id: 7 to 40 hex digits. Shared with sova.core.review.formatting so
# both markers accept exactly the same anchor.
SHA_RE = re.compile(r"[0-9a-f]{7,40}", re.IGNORECASE)

# Placeholder a review body carries instead of a finding's full text when that
# finding already has its own inline PR review comment. Lives here, in the leaf
# module, because both sides of the boundary need the exact same string:
# sova.core.review.formatting writes it, and sova.core.steps.address_review
# recognizes it as "the real text is in the inline comment, go fetch it".
INLINE_COMMENT_STUB = "see inline comment above."

# Category of the synthetic finding that caps the verdict when part of the diff was never reviewed. It is a
# result-level condition, not an LLM finding: never an inline comment, an actionable finding, or a finding the
# address-review step tries to fix.
INCOMPLETE_REVIEW_CATEGORY = "incomplete-review"

# Second marker a review body carries, right after ``sova-review``, when its only blocking finding is that
# incomplete-review cap. The verdict stays ``revise`` (never ``approve``), but the verdict resolver reads this
# marker to route the PR to a manual re-review instead of an address-review cycle, which cannot fix an
# unreviewed chunk. A separate marker rather than a token inside ``sova-review``, so the verdict marker's shape
# (and every reader of it) is unchanged.
SOVA_INCOMPLETE_REVIEW_MARKER = "<!-- sova-review-incomplete -->"
SOVA_INCOMPLETE_REVIEW_MARKER_RE = re.compile(r"<!--\s*sova-review-incomplete\s*-->", re.IGNORECASE)

# Follows the verdict marker of a review that left files unread, also when real findings block beside the gap.
SOVA_PARTIAL_REVIEW_MARKER = "<!-- sova-review-partial -->"
SOVA_PARTIAL_REVIEW_MARKER_RE = re.compile(r"<!--\s*sova-review-partial\s*-->", re.IGNORECASE)

_FINDING_TEXT_MAX = 140
# The longest question an agent is asked for, by the pipeline's prompt and the /address-pr command alike.
QUESTION_MAX_CHARS = 2000
# Where a writer cuts one. Above the length asked for, since a summary cell also holds a label and the escapes that
# make the text inert: only a runaway text, or many long ones together, is cut, to stay under GitHub's
# 65,536-character limit on a review body, past which the whole summary would be lost.
QUESTION_WRITE_MAX_CHARS = 2 * QUESTION_MAX_CHARS
_QUESTIONS_TOTAL_MAX = 40_000

# How a summary row for a question left to the operator opens: the pipeline's writer, then the two /address-pr
# writes. parse_waiting_rows() strips these, so a new writer adds its lead here. The pipeline's keeps "Open", which
# its self-review verdict reads.
PIPELINE_QUESTION_LEAD = "Open: needs operator input"
QUESTION_LABEL = "Needs input (open)"
RESOLVED_QUESTION_LABEL = "Needs input (thread already resolved)"

# Why a fix the agent reported stays open when its cycle pushed nothing: its summary row reads "Open: <this>.", and a
# reader asking whether a run claimed a fix must recognize it.
UNPUSHED_FIX_REASON = "reported fixed, but no change was pushed"


def leaves_diff_unread(body: str) -> bool:
    """True when a review body's leading markers say part of the diff was not reviewed."""
    markers = _leading_markers(body)
    return bool(SOVA_INCOMPLETE_REVIEW_MARKER_RE.search(markers) or SOVA_PARTIAL_REVIEW_MARKER_RE.search(markers))


def parse_verdict_marker(body: str) -> tuple[str, str | None] | None:
    """Read (verdict, reviewed sha) from a ``sova-review`` marker, or None if absent.

    The marker is the sole source of a SOVA verdict: a review body without one
    (a human review, or a pre-marker SOVA review) is not recognizable and must
    be skipped by the caller rather than guessed at.
    """
    m = SOVA_VERDICT_MARKER_RE.search(body)
    if not m:
        return None
    sha = m.group(2)
    return m.group(1).lower(), (sha.lower() if sha else None)


def addressed_marker(sha: str | None = None, lines: int | None = None) -> str:
    """Return the ``sova-addressed`` marker, anchored to ``sha`` when one is known.

    ``lines`` is how many lines the cycle changed in the PR's own patch, stated on a second marker line, only with
    a ``sha`` and only when given (``None`` for an unknown size or an unfinished round, never a small pass).
    """
    if sha and SHA_RE.fullmatch(sha):
        size = f"\n<!-- sova-addressed-lines: {lines} -->" if lines is not None and lines >= 0 else ""
        return f"<!-- sova-addressed: sha={sha.lower()} -->{size}"
    return "<!-- sova-addressed -->"


# The run of HTML comments a body opens with: where SOVA writes its markers, ahead of any quoted text.
_LEADING_MARKERS_RE = re.compile(r"\s*(?:<!--.*?-->\s*)*", re.DOTALL)


def _leading_markers(body: str) -> str:
    m = _LEADING_MARKERS_RE.match(body)
    return m.group(0) if m else ""


SOVA_PRE_PUSH_MARKER_RE = re.compile(
    r"<!--\s*sova-pre-push-review:\s*run=(\d{1,12})(?:\s+sha=([0-9a-f]{40}))?\s*-->", re.IGNORECASE
)


def pre_push_marker(run_id: int, reviewed_sha: str = "") -> str:
    """The ``sova-pre-push-review`` marker of run ``run_id``, naming the commit reviewed when all of it was read."""
    sha = f" sha={reviewed_sha.lower()}" if re.fullmatch(r"[0-9a-fA-F]{40}", reviewed_sha) else ""
    return f"<!-- sova-pre-push-review: run={run_id}{sha} -->"


def is_pre_push_summary(body: str) -> bool:
    """True when an address summary is of a pre-push review, so no review on the PR came before it."""
    return SOVA_PRE_PUSH_MARKER_RE.search(_leading_markers(body)) is not None


def parse_pre_push_sha(body: str) -> str | None:
    """The commit a ``sova-pre-push-review`` marker says was reviewed, or None without a marker or a commit."""
    m = SOVA_PRE_PUSH_MARKER_RE.search(_leading_markers(body))
    return m.group(2).lower() if m and m.group(2) else None


_ADDRESSED_LINES_RE = re.compile(r"<!--\s*sova-addressed-lines:\s*(\d{1,9})\s*-->", re.IGNORECASE)


def parse_addressed_lines(body: str) -> int | None:
    """The size a ``sova-addressed-lines`` marker states, or None when the body has none."""
    m = _ADDRESSED_LINES_RE.search(_leading_markers(body))
    return int(m.group(1)) if m else None


# Follows the verdict marker of an approving review that recorded advisory findings, with their count: what
# ``review.final_fix_pass`` routes to one address cycle. A separate marker, so the verdict marker's shape is unchanged.
SOVA_ADVISORY_MARKER_RE = re.compile(r"<!--\s*sova-review-advisory:\s*(\d{1,4})\s*-->", re.IGNORECASE)


def advisory_marker(count: int) -> str:
    """The ``sova-review-advisory`` marker for ``count`` advisory findings, or "" for none."""
    return f"<!-- sova-review-advisory: {count} -->" if count > 0 else ""


def parse_advisory_count(body: str) -> int:
    """The advisory-finding count a review body's ``sova-review-advisory`` marker states, 0 without one."""
    m = SOVA_ADVISORY_MARKER_RE.search(_leading_markers(body))
    return int(m.group(1)) if m else 0


def handled_marker(refs: Iterable[str]) -> str:
    """The ``sova-handled`` marker naming ``refs`` (only well-formed claim refs), or "" for none."""
    valid = sorted({str(r) for r in refs if _HANDLED_REF_RE.fullmatch(str(r))})
    return f"<!-- sova-handled: {' '.join(valid)} -->" if valid else ""


# Names the address cycle a pipeline summary belongs to, so a retried or resumed cycle finds and rewrites its own
# summary on GitHub instead of posting a second round marker (a local "posted" flag alone can miss a post).
SOVA_CYCLE_MARKER_RE = re.compile(r"<!--\s*sova-cycle:\s*([A-Za-z0-9_-]{1,64})\s*-->")
_CYCLE_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")


def cycle_marker(cycle_id: str) -> str:
    """The hidden ``sova-cycle`` marker naming ``cycle_id``, or "" for none or a malformed id."""
    return f"<!-- sova-cycle: {cycle_id} -->" if cycle_id and _CYCLE_ID_RE.fullmatch(cycle_id) else ""


def parse_cycle_id(body: str) -> str:
    """The cycle id a summary's ``sova-cycle`` marker names, or "" when it carries none."""
    marker = SOVA_CYCLE_MARKER_RE.search(body)
    return marker.group(1) if marker else ""


def declined_closed_marker(thread_ids: Iterable[str]) -> str:
    """The ``sova-declined-closed`` marker naming ``thread_ids`` (only well-formed node ids), or "" for none."""
    valid = sorted({str(t) for t in thread_ids if _THREAD_NODE_ID_RE.fullmatch(str(t))})
    return f"<!-- sova-declined-closed: {' '.join(valid)} -->" if valid else ""


def parse_declined_closed(body: str) -> set[str]:
    """The thread ids every ``sova-declined-closed`` marker in ``body`` names."""
    ids: set[str] = set()
    for marker in SOVA_DECLINED_CLOSED_MARKER_RE.finditer(body):
        ids.update(t for t in marker.group(1).split() if _THREAD_NODE_ID_RE.fullmatch(t))
    return ids


# A row of the address summary table (``| N | finding | action |``), and the cell separator: a pipe a cell did not
# escape (``_cell()`` writes a pipe inside a cell as ``\|``).
_SUMMARY_ROW_RE = re.compile(r"^\|\s*(\d{1,4})\s*\|(.*)\|\s*$")
_CELL_SEPARATOR_RE = re.compile(r"(?<!\\)\|")


def parse_summary_rows(body: str) -> list[tuple[str, str]]:
    """The ``(finding, action)`` cells of every row of an address summary's table (:func:`format_address_summary`).

    A cell escapes its pipes, so a finding's text cannot add a cell of its own and pass for SOVA's action; a line
    that does not split into exactly the two cells is skipped. The caller decides whose summary ``body`` is.
    """
    return [(finding, action) for _, finding, action in _numbered_rows(body)]


def _numbered_rows(body: str) -> list[tuple[int, str, str]]:
    """The ``(number, finding, action)`` cells of every row of an address summary's table."""
    rows: list[tuple[int, str, str]] = []
    for line in body.splitlines():
        row = _SUMMARY_ROW_RE.match(line.strip())
        cells = _CELL_SEPARATOR_RE.split(row.group(2)) if row else []
        if row and len(cells) == 2:
            finding, action = (cell.strip().replace("\\|", "|") for cell in cells)
            rows.append((int(row.group(1)), finding, action))
    return rows


def _waiting_marker(rows: Iterable[dict]) -> str:
    """The ``sova-waiting`` marker for the rows carrying ``waiting`` (``(ref, comment id)`` pairs), or "" for none."""
    entries = [
        f"{number}={ref}" + (f",{comment_id}" if comment_id else "")
        for number, row in enumerate(rows, start=1)
        for ref, comment_id in row.get("waiting") or ()
        if _WAITING_REF_RE.fullmatch(str(ref))
    ]
    return f"<!-- sova-waiting: {' '.join(entries)} -->" if entries else ""


# The code span around a row's location, as against a backtick of the finding's own text, which is escaped.
_CODE_TICK_RE = re.compile(r"(?<!\\)`")
# How a row left for the operator opens, ahead of the question itself or the reason it was set aside.
_QUESTION_LEADS = "|".join(map(re.escape, (PIPELINE_QUESTION_LEAD, QUESTION_LABEL, RESOLVED_QUESTION_LABEL)))
_WAITING_LEAD_RE = re.compile(rf"^(?:(?P<question>{_QUESTION_LEADS})[.:]?|Open:)\s*")


def parse_waiting_rows(body: str) -> list[dict]:
    """The rows a summary left for the operator, by its ``sova-waiting`` marker, in the table's order.

    Each is ``{"refs", "thread_ids", "anchor", "finding", "question"}``. A row stands for every copy of its finding
    (a reviewer's report restating its own thread, say), so ``refs`` can name several and they are one decision.
    ``thread_ids`` is empty for a claim with no review thread, ``anchor`` is the fragment of the PR's URL that shows
    the finding on GitHub ("" when unknown), and the two texts are the row's cells as plain text (a reviewer's finding
    and an agent's question, never instructions). An entry naming a row the table does not have is skipped. The
    caller decides whose summary ``body`` is.
    """
    named: dict[int, list[tuple[str, str]]] = {}
    for marker in SOVA_WAITING_MARKER_RE.finditer(body):
        for entry in marker.group(1).split():
            m = _WAITING_ENTRY_RE.fullmatch(entry)
            if m is not None:
                named.setdefault(int(m.group(1)), []).append((m.group(2), m.group(3) or ""))
    return [
        {
            "refs": [ref for ref, _ in named[number]],
            "thread_ids": [ref.removeprefix("thread:") for ref, _ in named[number] if ref.startswith("thread:")],
            "anchor": next(filter(None, (_ref_anchor(*pair) for pair in named[number])), ""),
            "finding": _plain(_CODE_TICK_RE.sub("", finding)),
            "question": _waiting_question(action),
        }
        for number, finding, action in _numbered_rows(body)
        if number in named
    ]


def _waiting_question(action: str) -> str:
    """The question, or the reason a finding was set aside, a row left for the operator states ("" for neither)."""
    lead = _WAITING_LEAD_RE.match(action)
    text = _plain(action[lead.end() :] if lead else action)
    # A question is shown as asked; only the reason a finding was set aside is tidied into a sentence of its own.
    set_aside = lead is not None and lead.group("question") is None
    return text[:1].upper() + text[1:].rstrip(".") if set_aside else text


def _ref_anchor(ref: str, comment_id: str) -> str:
    """The fragment of a PR's URL that shows the finding ``ref`` names, or "" when GitHub does not show it."""
    kind, _, rest = ref.partition(":")
    if kind == "thread":
        return f"discussion_r{comment_id}" if comment_id else ""
    source = re.match(r"\d+", rest)
    prefix = {"review": "pullrequestreview-", "comment": "issuecomment-"}.get(kind)
    return f"{prefix}{source.group(0)}" if prefix and source else ""


def _plain(text: str) -> str:
    """A summary cell's text as it reads on GitHub: its markdown escapes, entities and broken mentions undone."""
    return html.unescape(re.sub(r"\\([\\`*_\[\]!])", r"\1", text)).replace("\u200b", "")


def parse_handled_refs(body: str) -> set[str]:
    """The claim refs every ``sova-handled`` marker in ``body`` names."""
    refs: set[str] = set()
    for marker in SOVA_HANDLED_MARKER_RE.finditer(body):
        refs.update(r for r in marker.group(1).split() if _HANDLED_REF_RE.fullmatch(r))
    return refs


def inert_name(text: str) -> str:
    """A name SOVA does not control (a CI check's), made unable to mention, link or format in markdown."""
    flat = " ".join(str(text).split())
    return re.sub(r"([\\`*_\[\]!])", r"\\\1", flat).replace("@", "@\u200b")


def _cell(text: str, limit: int = _FINDING_TEXT_MAX) -> str:
    """Make ``text`` safe for a single markdown table cell."""
    flat = " ".join(str(text).split())
    if len(flat) > limit:
        flat = flat[: limit - 3].rstrip() + "..."
    return flat.replace("|", "\\|")


def _finding_cell(finding: dict) -> str:
    """One finding's table cell. Its text is reviewer data: no hidden marker (a ``sova-handled`` comment an
    outsider wrote would retire other claims once SOVA posts it), raw HTML or @mention survives, and an open
    assessment row (a finding from an untrusted author, or one the prompt guard withheld) is also stripped of
    markdown, so it cannot dress itself up as SOVA's own text.
    """
    location = _inert_line(str(finding.get("file") or "").strip().replace("`", "'"))
    line = finding.get("line")
    if location and line:
        location = f"{location}:{line}"
    text = _inert_line(finding.get("description") or "")
    description = _cell(inert_name(text) if finding.get("needs_assessment") else text)
    severity = finding.get("severity")
    prefix = f"[{severity}/10] " if isinstance(severity, int) and not isinstance(severity, bool) else ""
    if location:
        return f"{prefix}`{_cell(location)}`: {description}"
    return f"{prefix}{description}"


def _inert_line(text: str) -> str:
    """Flatten ``text`` to one line that can carry no hidden marker, raw HTML or @mention.

    For a line built from names SOVA does not control, such as CI check-run names a workflow author picks
    (each also escaped through :func:`inert_name` where the line is built): ``<`` and ``>`` become entities
    and an @mention is broken, so it pings nobody.
    """
    flat = " ".join(str(text).split()).replace("<", "&lt;").replace(">", "&gt;")
    return re.sub(r"@(?!\u200b)", "@\u200b", flat)


def format_address_summary(
    findings: list[dict],
    *,
    head_sha: str | None,
    round_no: int = 1,
    pushed: bool = True,
    ci_line: str | None = None,
    docs_only: bool = False,
    handled_refs: Iterable[str] = (),
    cycle_id: str = "",
    notice: str = "",
    declined_closed: Iterable[str] = (),
    pass_lines: int | None = None,
    pre_push: tuple[int, str] | None = None,
) -> str:
    """Format the summary body an address cycle posts after pushing its fixes.

    Mirrors the ``## Address Review: Round N`` table, with the marker on the first line so the dashboard
    can find it in the PR's review list. A finding carrying an ``action`` shows it in the Action column
    (``sova finish-address`` gives every finding its own disposition); one without shows "Addressed in <sha>.".

    ``pushed=False`` renders a cycle whose fixes did not reach the branch: the marker still opens the body
    (it is what counts the cycle against the address budget), and only the findings given, each with its own
    action (an already-fixed one, or one left open), are listed.
    ``ci_line`` states the CI state of the head at posting time; check names in it are not SOVA's, so it is
    flattened and neutralized before it lands in a body the verdict scan reads.
    ``docs_only`` says the push carried deferred documentation only, which a caller states only when it knows.
    ``handled_refs`` are the review-body claims this summary verified, closed by a hidden ``sova-handled`` marker.
    ``cycle_id`` names the pipeline cycle the summary belongs to (:func:`cycle_marker`), and ``notice`` is a line
    SOVA states above the rows, such as why a cycle's decisions could not be applied yet. ``declined_closed`` are
    the review threads SOVA answered as declined and resolved on ``head_sha`` (a hidden ``sova-declined-closed``
    marker). ``pass_lines`` is the cycle's size in the PR's own patch, stated in the marker (:func:`addressed_marker`).
    ``pre_push`` is the run and the reviewed commit of a review made before the PR existed (:func:`pre_push_marker`).
    A row with no ``action`` of an unpushed cycle is open, never "Addressed": nothing reached the branch.
    A finding carrying ``waiting`` (the ``(ref, comment id)`` pairs its row stands for) was left for the operator: its
    action, the question, is shown whole and the row is named in a hidden ``sova-waiting`` marker.
    """
    short = head_sha[:7] if head_sha else None
    if not pushed:
        action = "Open: not processed yet."
    else:
        action = f"Addressed in {short}." if short else "Addressed."
    lines = [addressed_marker(head_sha, pass_lines)]
    if pre_push is not None:
        lines.append(pre_push_marker(*pre_push))
    lines.extend(["", f"## Address Review: Round {round_no}", ""])
    lines.extend(_summary_intro(bool(findings), pushed=pushed, docs_only=docs_only, notice=notice))
    if findings:
        if not pushed:
            # A cycle that changed nothing still verifies: each row carries its own decision (already fixed, open).
            lines.extend(["No changes were pushed in this cycle.", ""])
        lines.extend(["| # | Finding | Action |", "|---|---------|--------|"])
        asked = sum(1 for f in findings if f.get("waiting"))
        whole = min(QUESTION_WRITE_MAX_CHARS, _QUESTIONS_TOTAL_MAX // max(asked, 1))
        lines.extend(
            f"| {i} | {_finding_cell(f)} | "
            f"{_cell(f.get('action') or action, whole if f.get('waiting') else _FINDING_TEXT_MAX)} |"
            for i, f in enumerate(findings, start=1)
        )
    lines.extend(_summary_footer(ci_line, handled_refs, cycle_id))
    for marker in (declined_closed_marker(declined_closed), _waiting_marker(findings)):
        if marker:
            lines.extend(["", marker])
    return "\n".join(lines)


def _summary_intro(has_findings: bool, *, pushed: bool, docs_only: bool, notice: str) -> list[str]:
    """The lines an address summary states above its rows: SOVA's notice, or why there are no rows."""
    if notice:
        return [_inert_line(notice), ""] if has_findings else [_inert_line(notice)]
    if has_findings:
        return []
    if not pushed:
        return ["No changes were pushed in this cycle; no finding was addressed and no thread was resolved."]
    if docs_only:
        return ["No review findings were pending; the push carried deferred documentation only."]
    return ["No review findings were pending."]


def _summary_footer(ci_line: str | None, handled_refs: Iterable[str], cycle_id: str) -> list[str]:
    """The lines an address summary ends with: the CI state, then its hidden handled and cycle markers."""
    lines: list[str] = []
    if ci_line:
        lines.extend(["", _inert_line(ci_line)])
    handled = handled_marker(handled_refs)
    if handled:
        lines.extend(["", handled])
    cycle = cycle_marker(cycle_id)
    if cycle:
        lines.extend(["", cycle])
    return lines
