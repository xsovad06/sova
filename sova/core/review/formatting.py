"""Shared review body formatting.

Single source of truth for review markdown output, severity labels,
and verdict logic. Used by both the review itself (comments.py)
and the /review-pr command (via format_from_json for CLI access).
"""

from __future__ import annotations

import json
from collections import Counter

from sova.utils.review_markers import (
    INCOMPLETE_REVIEW_CATEGORY,
    INLINE_COMMENT_STUB,
    SHA_RE,
    SOVA_INCOMPLETE_REVIEW_MARKER,
    SOVA_PARTIAL_REVIEW_MARKER,
    advisory_marker,
)

_SEVERITY_CRITICAL = 7
_SEVERITY_HIGH = 5
_SEVERITY_MEDIUM = 3

# Opens a finding whose quoted evidence the review was not shown (``verify_evidence()``).
UNVERIFIED_EVIDENCE_PREFIX = "[Unverified: the cited code is not in the diff or context the review was shown] "

# Findings no fix cycle can act on: a human approves a protected path, a re-run closes a review gap.
_NON_ACTIONABLE_CATEGORIES = frozenset({"protected-path", INCOMPLETE_REVIEW_CATEGORY})


def clamp_severity(severity: int) -> int:
    """Clamp severity to the 1-10 range."""
    return max(1, min(10, severity))


def severity_label(severity: int) -> str:
    """Map a numeric severity (1-10) to a categorical label."""
    clamped = clamp_severity(severity)
    if clamped >= _SEVERITY_CRITICAL:
        return "CRITICAL"
    if clamped >= _SEVERITY_HIGH:
        return "HIGH"
    if clamped >= _SEVERITY_MEDIUM:
        return "MEDIUM"
    return "LOW"


def verdict_from_severities(
    severities: list[int],
    *,
    revise_at: int = _SEVERITY_MEDIUM,
    block_at: int = _SEVERITY_CRITICAL,
) -> str:
    """Determine the review verdict from a list of severity ints.

    A finding below ``revise_at`` is advisory and does not affect the verdict.
    Returns ``APPROVE``, ``REVISE``, or ``BLOCK``.
    """
    if not severities:
        return "APPROVE"
    max_sev = max(clamp_severity(s) for s in severities)
    if max_sev >= block_at:
        return "BLOCK"
    if max_sev >= revise_at:
        return "REVISE"
    return "APPROVE"


def verdict_from_findings(
    findings: list[dict],
    *,
    revise_at: int = _SEVERITY_MEDIUM,
    block_at: int = _SEVERITY_CRITICAL,
) -> str:
    """Determine the review verdict from a list of finding dicts.

    Each dict must have a ``severity`` key (int). Returns ``APPROVE``,
    ``REVISE``, or ``BLOCK``.
    """
    return verdict_from_severities([f.get("severity", 5) for f in findings], revise_at=revise_at, block_at=block_at)


def _verdict_action(verdict: str) -> str:
    if verdict == "APPROVE":
        return "Approved"
    if verdict == "BLOCK":
        return "Block"
    return "Request changes"


_SEVERITY_LABEL_ORDER = ("CRITICAL", "HIGH", "MEDIUM", "LOW")


def _verdict_rationale(verdict: str, findings: list[dict], *, revise_at: int = _SEVERITY_MEDIUM) -> str:
    """Summarize the findings driving a non-APPROVE verdict as a per-severity count.

    e.g. "2 critical, 1 high finding(s) require changes". Only findings at or
    above ``revise_at`` count: advisory findings never drove the verdict.
    """
    if verdict == "APPROVE" or not findings:
        return "no issues found"
    blocking = [s for s in (clamp_severity(f.get("severity", 5)) for f in findings) if s >= revise_at]
    if not blocking:
        return "no issues found"
    counts = Counter(severity_label(s) for s in blocking)
    parts = [f"{counts[label]} {label.lower()}" for label in _SEVERITY_LABEL_ORDER if label in counts]
    return f"{', '.join(parts)} finding(s) require changes"


def _escape_markers(text: str) -> str:
    """Keep model prose from opening a marker: the history scan reads one anywhere in a body as a control record."""
    return text.replace("<!--", "&lt;!--")


def _format_finding_line(f: dict, inline_comment_keys: set[tuple[str, int]] | None = None) -> str:
    """Format a single finding dict as a markdown list entry.

    When the finding's ``(file, line)`` is in ``inline_comment_keys``, its
    full text was already posted as an inline PR review comment, so the body
    entry collapses to a one-line reference instead of repeating it.
    """
    sev = clamp_severity(f.get("severity", 5))
    label = severity_label(sev)
    file_path = f.get("file") or "unknown"
    line_num = f.get("line")
    shown = _escape_markers(str(file_path))
    loc = f"`{shown}:{line_num}`" if line_num is not None else f"`{shown}`"
    cat = _escape_markers(str(f.get("category", "other")))

    if inline_comment_keys and (file_path, line_num) in inline_comment_keys:
        return f"- **[{label} {sev}/10]** [{cat}] {loc}: {INLINE_COMMENT_STUB}"

    # Flattened to a single physical line: _parse_finding_lines() in
    # address_review.py reads findings line-by-line, so an embedded newline
    # in an LLM-authored description would otherwise silently truncate it
    # on round-trip.
    desc = _escape_markers(" ".join((f.get("description") or "Issue detected").split()))
    suggestion = _escape_markers(" ".join((f.get("suggestion") or "").split()))

    entry = f"- **[{label} {sev}/10]** [{cat}] {loc}: {desc}"
    if suggestion:
        entry += f" Fix: {suggestion}"
    return entry


def _marker_lines(
    verdict: str,
    findings: list[dict],
    blocking: list[dict],
    advisory: list[dict],
    *,
    sha: str | None,
    rerun_pending: bool,
) -> list[str]:
    """The hidden markers that open a review body: the verdict first, then what SOVA reads next to it."""
    sha_suffix = f" sha={sha}" if sha else ""
    lines = [f"<!-- sova-review: {verdict.lower()}{sha_suffix} -->"]
    if rerun_pending or (blocking and all(f.get("category") == INCOMPLETE_REVIEW_CATEGORY for f in blocking)):
        lines.append(SOVA_INCOMPLETE_REVIEW_MARKER)
    if any(f.get("category") == INCOMPLETE_REVIEW_CATEGORY for f in findings):
        lines.append(SOVA_PARTIAL_REVIEW_MARKER)
    if verdict == "APPROVE":
        fixable = [f for f in advisory if f.get("category") not in _NON_ACTIONABLE_CATEGORIES]
        # An evidence-rejected finding is a human's call, and a final pass would take on every finding.
        rejected = any(str(f.get("description", "")).startswith(UNVERIFIED_EVIDENCE_PREFIX) for f in findings)
        if fixable and not rejected:
            lines.append(advisory_marker(len(fixable)))
    return lines


def _finding_list_lines(
    findings: list[dict],
    *,
    count_note: str = "",
    inline_comment_keys: set[tuple[str, int]] | None = None,
) -> list[str]:
    """A bold finding count, followed by *count_note*, then the findings from most to least severe."""
    count_label = "finding" if len(findings) == 1 else "findings"
    ordered = sorted(findings, key=lambda f: clamp_severity(f.get("severity", 5)), reverse=True)
    return [
        f"**{len(findings)} {count_label}**{count_note}",
        "",
        *(_format_finding_line(f, inline_comment_keys) for f in ordered),
    ]


def format_review_body(
    findings: list[dict],
    summary: str = "",
    positives: list[str] | None = None,
    sha: str | None = None,
    *,
    revise_at: int = _SEVERITY_MEDIUM,
    block_at: int = _SEVERITY_CRITICAL,
    inline_comment_keys: set[tuple[str, int]] | None = None,
    rerun_pending: bool = False,
) -> str:
    """Format a complete review body in markdown.

    Args:
        findings: List of finding dicts with keys: file, line, severity,
            category, description, suggestion.
        summary: Overall review summary text.
        positives: Positive observations. Section omitted when empty/None.
        sha: Full SHA of the reviewed PR head commit. When known, embedded in
            the marker so the verdict can be anchored to the reviewed commit.
            When every blocking finding is the incomplete-review cap, the
            ``sova-review-incomplete`` marker follows the verdict marker.
        revise_at: Severity at or above which a finding blocks the verdict
            and is listed under ``### Findings``. Findings below this are
            advisory: still recorded, listed under
            ``### Advisory (not blocking)`` instead.
        block_at: Severity at or above which the verdict is ``BLOCK`` rather
            than ``REVISE``.
        inline_comment_keys: ``(file, line)`` pairs that already got their own
            inline PR review comment. Their body entry collapses to a
            one-line reference instead of repeating the full text.
        rerun_pending: The reviewer re-runs this partly reviewed diff itself, so
            the ``sova-review-incomplete`` marker is added whatever else
            blocks: no fix cycle may start from half a review.
    """
    verdict = verdict_from_findings(findings, revise_at=revise_at, block_at=block_at)
    blocking = [f for f in findings if clamp_severity(f.get("severity", 5)) >= revise_at]
    advisory = [f for f in findings if clamp_severity(f.get("severity", 5)) < revise_at]

    lines = _marker_lines(verdict, findings, blocking, advisory, sha=sha, rerun_pending=rerun_pending)
    lines.extend(["", f"## Review: {verdict}", ""])

    effective_summary = _escape_markers(summary or "").strip() or "Review of changes."
    lines.extend([effective_summary, ""])

    lines.append("### Findings")
    lines.append("")
    if not blocking:
        no_findings_text = "No issues found after thorough review."
        no_blocking_text = "No blocking issues found after thorough review."
        lines.append(no_blocking_text if findings else no_findings_text)
    else:
        lines.extend(_finding_list_lines(blocking, inline_comment_keys=inline_comment_keys))

    if advisory:
        lines.extend(("", "### Advisory (not blocking)", ""))
        count_note = " (recorded for a later fix round, does not block approval)"
        lines.extend(_finding_list_lines(advisory, count_note=count_note))

    if positives:
        lines.append("")
        lines.append("### What's Done Well")
        lines.extend(f"- {_escape_markers(str(p))}" for p in positives)

    lines.append("")
    lines.append("### Verdict")
    action = _verdict_action(verdict)
    rationale = _verdict_rationale(verdict, findings, revise_at=revise_at)
    lines.append(f"**{action}**: {rationale}.")

    return "\n".join(lines)


def normalize_sha(value: object) -> str | None:
    """Normalize a review's commit anchor, or None when it is unusable.

    Lowercased so the anchor compares equal to the lowercase head sha GitHub
    reports; a case mismatch would read as a stale verdict. An unknown or
    malformed anchor leaves the marker unanchored (fresh, never stale) rather
    than embedding a value the dashboard cannot parse.
    """
    if isinstance(value, str) and SHA_RE.fullmatch(value):
        return value.lower()
    return None


def format_from_data(
    data: dict,
    *,
    revise_at: int = _SEVERITY_MEDIUM,
    block_at: int = _SEVERITY_CRITICAL,
    inline_comment_keys: set[tuple[str, int]] | None = None,
) -> str:
    """Format an already-parsed review payload as a markdown review body.

    Shared by format_from_json() and by build_review_payload_from_json(), which
    needs the parsed findings anyway to place inline comments, so the body and
    the comments are always built from the same parse of the same data.
    """
    return format_review_body(
        data.get("findings", []),
        data.get("summary", ""),
        data.get("positives"),
        sha=normalize_sha(data.get("sha")),
        revise_at=revise_at,
        block_at=block_at,
        inline_comment_keys=inline_comment_keys,
    )


def format_from_json(
    json_text: str,
    *,
    revise_at: int = _SEVERITY_MEDIUM,
    block_at: int = _SEVERITY_CRITICAL,
    inline_comment_keys: set[tuple[str, int]] | None = None,
) -> str:
    """Parse JSON review data and format as markdown review body.

    For CLI use from the /review-pr command::

        python3 -c "import sys; from sova.core.review.formatting import format_from_json; \\
            print(format_from_json(sys.stdin.read()))" < /tmp/review.json
    """
    return format_from_data(
        json.loads(json_text),
        revise_at=revise_at,
        block_at=block_at,
        inline_comment_keys=inline_comment_keys,
    )
