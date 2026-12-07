"""Machine-readable markers SOVA embeds in GitHub pull request reviews.

Leaf module (no intra-project imports) so the pipeline steps under
``sova/core/`` and the dashboard's verdict resolver can share one definition
without pulling ``sova.roles`` into an import cycle.

Two markers exist:

* ``<!-- sova-review: {verdict} sha={sha} -->`` opens every SOVA review body
  (formatted by ``sova.roles._review_format``). The dashboard reads the
  verdict and the reviewed commit from it.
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
  Only a summary SOVA's own login wrote counts.
* ``<!-- sova-handled: <ref> ... -->`` closes a ``sova finish-address`` summary
  and names the review-body claims it recorded as verified (fixed or already
  fixed). A later round retires exactly those claims; a declined, uncertain or
  unprocessed claim stays listed.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

# Opens the summary of a review the model could not complete (``ReviewResult.unavailable_summary()``).
# A review that failed outright carries exactly ``REVIEW_UNAVAILABLE_PREFIX`` followed by the causes;
# one that reviewed part of the diff carries ``REVIEW_UNAVAILABLE_PREFIX + REVIEW_UNAVAILABLE_PARTIAL``.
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

# A git object id: 7 to 40 hex digits. Shared with sova.roles._review_format so
# both markers accept exactly the same anchor.
SHA_RE = re.compile(r"[0-9a-f]{7,40}", re.IGNORECASE)

# Placeholder a review body carries instead of a finding's full text when that
# finding already has its own inline PR review comment. Lives here, in the leaf
# module, because both sides of the boundary need the exact same string:
# sova.roles._review_format writes it, and sova.core.steps.address_review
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

_FINDING_TEXT_MAX = 140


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


def addressed_marker(sha: str | None = None) -> str:
    """Return the ``sova-addressed`` marker, anchored to ``sha`` when one is known."""
    if sha and SHA_RE.fullmatch(sha):
        return f"<!-- sova-addressed: sha={sha.lower()} -->"
    return "<!-- sova-addressed -->"


def handled_marker(refs: Iterable[str]) -> str:
    """The ``sova-handled`` marker naming ``refs`` (only well-formed claim refs), or "" for none."""
    valid = sorted({str(r) for r in refs if _HANDLED_REF_RE.fullmatch(str(r))})
    return f"<!-- sova-handled: {' '.join(valid)} -->" if valid else ""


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


def _cell(text: str) -> str:
    """Make ``text`` safe for a single markdown table cell."""
    flat = " ".join(str(text).split())
    if len(flat) > _FINDING_TEXT_MAX:
        flat = flat[: _FINDING_TEXT_MAX - 3].rstrip() + "..."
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
) -> str:
    """Format the summary body an address cycle posts after pushing its fixes.

    Mirrors the ``## Address Review: Round N`` table, with the marker on the first line so the dashboard
    can find it in the PR's review list. A finding carrying an ``action`` shows it in the Action column
    (``sova finish-address`` gives every finding its own disposition); one without shows "Addressed in <sha>.".

    ``pushed=False`` renders a cycle whose fixes did not reach the branch: the marker still opens the body
    (it is what counts the cycle against the address budget) but no finding is listed as addressed.
    ``ci_line`` states the CI state of the head at posting time; check names in it are not SOVA's, so it is
    flattened and neutralized before it lands in a body the verdict scan reads.
    ``docs_only`` says the push carried deferred documentation only, which a caller states only when it knows.
    ``handled_refs`` are the review-body claims this summary verified, closed by a hidden ``sova-handled`` marker.
    """
    short = head_sha[:7] if head_sha else None
    action = f"Addressed in {short}." if short else "Addressed."
    lines = [addressed_marker(head_sha), "", f"## Address Review: Round {round_no}", ""]
    if not pushed:
        lines.append("No changes were pushed in this cycle; no finding was addressed and no thread was resolved.")
    elif not findings and docs_only:
        lines.append("No review findings were pending; the push carried deferred documentation only.")
    elif not findings:
        lines.append("No review findings were pending.")
    else:
        lines.extend(["| # | Finding | Action |", "|---|---------|--------|"])
        lines.extend(
            f"| {i} | {_finding_cell(f)} | {_cell(f.get('action') or action)} |"
            for i, f in enumerate(findings, start=1)
        )
    if ci_line:
        lines.extend(["", _inert_line(ci_line)])
    handled = handled_marker(handled_refs)
    if handled:
        lines.extend(["", handled])
    return "\n".join(lines)
