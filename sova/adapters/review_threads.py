"""Review findings, thread replies, the address summary and bot-review dismissal, shared by every address path.

The one implementation behind ``sova finish-address`` (what ``/address-pr`` calls) and the address-review
pipeline's ``ResolveReviewThreadsStep`` and ``ResolveExternalReviewsStep``. Every helper takes explicit
arguments (repo, PR, head SHA, thread ids, findings) and never an ``ExecutionContext``, so a CLI call and a
pipeline step reach GitHub through exactly the same code.

Reviewer text is untrusted data. It is parsed into findings and shown back only as a short, neutralized
excerpt, and it never authorizes a write: replies and resolutions follow a verified disposition, and dismissal
follows the pipeline's own policy (every bot review, narrowed by ``--allow-dismiss`` in the command), passing CI
on the verified head, and every finding of that review verified. A reply marker, and a ``sova-addressed``
summary marker, counts only when SOVA's own login wrote it. Human formal reviews are never dismissed.
"""

from __future__ import annotations

import base64
import hashlib
import html
import json
import re
from collections.abc import Awaitable, Callable, Collection, Iterable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

from sova.adapters.external_reviews import DEFAULT_CODERABBIT_AUTHORS
from sova.utils.gh import TRUSTED_AUTHOR_ASSOCIATIONS
from sova.utils.logging import get_logger
from sova.utils.review_markers import (
    ANSWER_KEPT_MARKER,
    INCOMPLETE_REVIEW_CATEGORY,
    INLINE_COMMENT_STUB,
    OPERATOR_ANSWER_MARKER,
    QUESTION_LABEL,
    QUESTION_WRITE_MAX_CHARS,
    RESOLVED_QUESTION_LABEL,
    SHA_RE,
    SOVA_ADDRESSED_MARKER_RE,
    SOVA_VERDICT_MARKER_RE,
    UNPUSHED_FIX_REASON,
    accepted_rows,
    format_address_summary,
    is_pre_push_summary,
    parse_cycle_id,
    parse_declined_closed,
    parse_handled_refs,
    parse_operator_answer,
    parse_operator_decisions,
    parse_verdict_marker,
)
from sova.utils.shell import run

if TYPE_CHECKING:
    from sova.adapters.base import TaskAdapter

log = get_logger(component="adapters.review_threads")

# Hidden marker every SOVA thread reply carries: a rerun that finds it on a thread's last comment retries only
# the resolution, so a reply that landed before a failed resolve is never posted twice.
REPLY_MARKER = "<!-- sova-reply -->"
# A declined thread's reply: SOVA's word on the thread, never evidence that the finding was fixed.
DECLINED_MARKER = "<!-- sova-declined -->"
# A question only a person can answer, left on a thread that stays open: neither a fix nor a decline.
NEEDS_INPUT_MARKER = "<!-- sova-needs-input -->"
# Any kind of SOVA thread reply, for a caller asking whether SOVA has the last word rather than whether it fixed.
_ANY_SOVA_REPLY = (REPLY_MARKER, DECLINED_MARKER, NEEDS_INPUT_MARKER)
REPLY_MAX_CHARS = 280
_BODY_MAX_CHARS = 2000
# Every page of a PR's reviews; a hung gh call must not block a listing, a summary or a dismissal for good.
_REVIEWS_FETCH_TIMEOUT_SECONDS = 60
# The login suffix GitHub's REST API gives an app account (GraphQL's login omits it).
_BOT_SUFFIX = "[bot]"
# The prefix of a review thread finding's ref (``thread:<node id>``).
_THREAD_REF_PREFIX = "thread:"
_THREAD_WRITE_FAILED_EVENT = "review_threads.thread_write_failed"

VERIFIED_STATUSES = frozenset({"fixed", "already_fixed"})
DISPOSITION_STATUSES = VERIFIED_STATUSES | {"declined", "needs_input"}

# The review bots an address cycle trusts by name; any other bot can echo text a PR author controls.
_TRUSTED_REVIEW_BOTS = frozenset({"coderabbitai", "coderabbit", "sourcery-ai"})
# Why a finding from any other author stays open: only the operator may take it up.
UNTRUSTED_REASON = "needs operator assessment (author not trusted)"

# Reviewers whose review body is a walkthrough, not findings: their findings are their inline threads, plus the
# architecture rows their body alone carries (:func:`_coderabbit_architecture_items`).
_THREAD_ONLY_AUTHORS = DEFAULT_CODERABBIT_AUTHORS
# Review states whose body can carry claims. An approval can still list a concrete finding (SOVA's APPROVE lists
# its advisory entries), so its body is read too; approval-only prose is no claim (:func:`_is_non_claim`). A
# dismissed or pending review's body asks for no work.
_CLAIM_STATES = frozenset({"CHANGES_REQUESTED", "COMMENTED", "APPROVED"})
# Sections of a review body that praise or conclude rather than claim (SOVA's "What's Done Well", "Verdict").
_NON_CLAIM_HEADING_RE = re.compile(r"done well|strength|praise|positive|verdict|walkthrough", re.IGNORECASE)

_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_DETAILS_RE = re.compile(r"<details\b.*?</details>", re.DOTALL | re.IGNORECASE)
# The marker and its text are split by blanks the text cannot start with, so a match never backtracks.
_LIST_ITEM_RE = re.compile(r"^(?:[-*+]|\d{1,9}[.)])[ \t]+(\S.*)$")
_WORDS_RE = re.compile(r"[a-z0-9]+")
# A spaced double dash used as punctuation, which the project's prose rules (and public replies) replace with a colon.
_DOUBLE_DASH_RE = re.compile(r" -{2} ")
# A short body that only points at the review's inline comments ("Found 3 issues, see inline comments") makes
# no claim of its own: its findings are those threads.
_POINTER_RE = re.compile(
    r"\binline\s+(?:comments?|findings?|threads?|suggestions?)\b|\bcomments?\s+(?:below|above)\b"
    r"|\bsee\s+(?:the\s+|my\s+)?(?:review\s+)?comments?\b",
    re.IGNORECASE,
)
_POINTER_MAX_CHARS = 200
# A summary item a bot reviewer labels as its own rejected candidate (Platex's "Rejected: ..."), not a claim.
# Only the label form counts: a claim that merely starts with the word ("Rejected tokens are logged") is kept.
_REJECTED_ITEM_RE = re.compile(r"^\W*rejected\s*[:\-\u2013\u2014]", re.IGNORECASE)
# The excerpt of reviewer text a public summary row shows; the full text stays on GitHub behind the link.
_ROW_EXCERPT_CHARS = 120
# Markdown that would turn republished reviewer text into a link, an image, inline HTML or code.
# ``|`` is left to the table cell's own escaping (``review_markers._cell``), which would otherwise double it.
_MARKDOWN_ACTIVE_RE = re.compile(r"([\\`*_\[\]!])")
# A reviewer's own stable id for an inline finding (Fullsend's ``<!-- finding:f_... -->``).
_PROVIDER_ID_RE = re.compile(r"<!--\s*finding:([\w-]{1,64})\s*-->")
# Fullsend's report comment, the findings it encodes (each with its stable id), and its run-status comment.
_FULLSEND_REPORT_RE = re.compile(r"<!--\s*fullsend:review-agent\s*-->")
_FULLSEND_FINDINGS_RE = re.compile(r"<!--\s*fullsend:review-findings-v\d+:([A-Za-z0-9+/=]{1,20000})\s*-->")
_FULLSEND_STATUS_RE = re.compile(r"<!--\s*fullsend:(?:agent-status|status):")
_FULLSEND_FINDINGS_HEADING_RE = re.compile(r"^#{2,4}\s*Findings\s*$", re.MULTILINE)
_HORIZONTAL_RULE_RE = re.compile(r"^-{3,}\s*$", re.MULTILINE)
# Platex's conversation comments: a question it needs answered (one claim, with its id), and its own bookkeeping.
_PLATEX_QUESTION_RE = re.compile(r"<!--\s*dev-review-bot:missing-context:([\w-]{1,64})\s*-->")
_PLATEX_FOOTER_RE = re.compile(
    r"<!--\s*dev-review-bot:comment-footer:start\s*-->.*?<!--\s*dev-review-bot:comment-footer:end\s*-->", re.DOTALL
)
_PLATEX_BOOKKEEPING_RE = re.compile(r"<!--\s*dev-review-bot:review-approval:")
# Platex's review: a findings table, one row per finding with its id and status; the rest is its walkthrough.
_PLATEX_MARKER_RE = re.compile(r"<!--\s*dev-review-bot:")
_PLATEX_FINDINGS_RE = re.compile(r"^#{2,4}\s*Findings\b.*$", re.MULTILINE)
_PLATEX_CLOSED_STATUSES = ("rejected", "addressed")
# SonarCloud's report comment: its gate line, and the linked counts a report of a passed gate states.
_SONARCLOUD_LOGINS = frozenset({"sonarqubecloud", "sonarcloud"})
_SONAR_GATE_PASSED_RE = re.compile(r"\*\*Quality Gate passed\*\*", re.IGNORECASE)
_SONAR_NO_NEW_ISSUES_RE = re.compile(r"\[0 New issues\]\(", re.IGNORECASE)
_SONAR_HOTSPOTS_RE = re.compile(r"\[[1-9]\d* Security Hotspots?\]\(", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^<>]{0,200}>")
# A real HTML tag, by name: a CodeRabbit row keeps ``Map<String, Integer>``, ``Optional<int>`` and ``a<b && c>d``,
# which a tag-shaped pattern would take for markup, and drops only a tag a review body is built from.
_HTML_TAG_NAMES = (
    "a|abbr|b|blockquote|br|code|dd|del|details|div|dl|dt|em|h[1-6]|hr|i|img|ins|kbd|li|mark|ol|p|picture|pre|s"
    "|source|span|strong|sub|summary|sup|svg|table|tbody|td|th|thead|tr|u|ul"
)
# A tag's attributes are ``name`` or ``name=value`` words, so ``<b && c>`` (a comparison) is not a ``<b>`` tag.
_HTML_ATTRS = r"""(?:\s+[\w:-]{1,40}(?:\s*=\s*(?:"[^"<>]{0,200}"|'[^'<>]{0,200}'|[^\s<>"']{1,200}))?){0,20}"""
_KNOWN_TAG_RE = re.compile(rf"</?(?:{_HTML_TAG_NAMES}){_HTML_ATTRS}\s*/?>", re.IGNORECASE)
# CodeRabbit's machine-readable boundary of one "Architecture Findings" row, a finding with no inline thread.
_CODERABBIT_ROW_START_RE = re.compile(r"<!--\s*actionable-architecture-row:start\s*-->")
_CODERABBIT_ROW_END_RE = re.compile(r"<!--\s*actionable-architecture-row:end\s*-->")
_CODERABBIT_SEVERITY_RE = re.compile(r"<!--\s*severity:([\w-]{1,32})\s*-->")
# The "Prompt to fix all issues" block that closes the body repeats findings already listed above it. Only its
# opening is matched here: ``_drop_prompt_blocks`` finds its closing tag, since the block may nest a ``<details>``.
_CODERABBIT_PROMPT_OPEN_RE = re.compile(
    r"<details[^>]*>\s*<summary[^>]*>[^<]*?\bPrompt\b[^<]*</summary>", re.IGNORECASE
)
_DETAILS_TAG_RE = re.compile(r"<(/?)details\b[^>]*>", re.IGNORECASE)
_INVISIBLE_RE = re.compile("[\u200b-\u200d\u2060\ufeff]")
_FINDING_ID_RE = re.compile(r"[\w-]{1,64}")
# A comment that only asks a bot to act (``/fs-review``, ``@coderabbitai review``, ``Review bot: yes RA-1``). A
# mention of a person (``@alice this breaks``, ``@abbott``, ``@robotics-lead``) is not one: only an app account
# (``[bot]``), a login ending in ``-bot``/``_bot``, or a known review bot, followed by a short command of a few
# words, so ``@coderabbitai the retry loop leaks a handle when ...`` stays a claim. A slash command counts only
# under a known command name (a review trigger such as ``/fs-review`` or ``/review-bot``, or a CI or merge-bot
# verb), with a few arguments at most, so a claim that opens with a path or an endpoint (``/tmp is never
# cleaned``, ``/health returns 500``) stays; only the provider's own ``Review bot: yes|no`` syntax counts,
# never prose such as ``Note about the bot: it crashes``.
_SLASH_COMMANDS = (
    r"(?:[a-z]{1,12}-)?review(?:-[a-z]{1,12})?|retest|ok-to-test|recheck|rerun|retry|rebase|lgtm|approve"
    r"|hold|unhold|assign|unassign|cc|help|coderabbit|gemini|sourcery|fullsend|platex"
)
_COMMAND_RE = re.compile(
    rf"^(?:/(?:{_SLASH_COMMANDS})(?:\s+[\w-]+){{0,3}}"
    r"|@(?:coderabbitai|sourcery-ai|dependabot|renovate|[\w-]+[-_]bot|[\w-]+\[bot\])(?:\s+[\w-]+){0,4}[.!]?"
    r"|review\s+bot:\s*(?:yes|no)\b[\w ,-]{0,40})$",
    re.IGNORECASE,
)
# A reviewer's acknowledgement on a resolved thread ("Thanks for the fix!", "Confirmed, looks good."): no new
# claim, so it never reopens the thread. A reply that asks for more ("thanks, but ...", "still", a question) does.
_ACK_RE = re.compile(
    r"^(?:@[\w-]+(?:\[bot\])?\s+)?(?:thanks?|thank you|thx|great|perfect|nice|confirmed|lgtm|looks good|"
    r"resolved|fixed|addressed|verified|awesome|excellent|ok(?:ay)?)\b",
    re.IGNORECASE,
)
_ACK_OBJECTION_RE = re.compile(
    r"\b(?:but|however|still|not|isn't|doesn't|missing|please|should|must|except|although|though|unless|"
    r"apart from|other than|aside from)\b|\?",
    re.IGNORECASE,
)
# A file path or code span in a reply names something to look at: a new claim, never a plain thanks.
_ACK_SUBJECT_RE = re.compile(r"`|\b[\w-]+\.[a-z]{1,5}(?::\d+)?\b|\w/\w")
_ACK_MAX_CHARS = 300
# Approval prose with no claim of its own ("LGTM", "Looks good to me, thanks!"): only thanks or praise may follow,
# so "LGTM but fix the typo" or "LGTM. Please rename foo." stays a claim. The repeated unit matches one
# punctuation character at a time: a ``+`` inside the ``*`` would backtrack exponentially on "LGTM!!!...!x".
_APPROVAL_RE = re.compile(
    r"^(?:lgtm|looks good(?: to me)?|approved?|ship it|\+1|:\+1:)"
    r"(?:[\s!.,]|thanks?|thank you|thx|great|nice|work|job|:[\w+-]{1,40}:)*$",
    re.IGNORECASE,
)
# A link to a review thread's comment, or to a conversation comment, by its GitHub id.
_THREAD_LINK_RE = re.compile(r"#discussion_r(\d+)\b")
_COMMENT_LINK_RE = re.compile(r"(https://github\.com/[\w.-]+/[\w.-]+/pull/\d+)#issuecomment-(\d+)\b")
_MARKDOWN_LINK_RE = re.compile(r"\[([^\]]*)\]\([^)]*\)")


# ---------------------------------------------------------------------------
# Findings
# ---------------------------------------------------------------------------


@dataclass
class ReviewFinding:
    """One reviewer claim: an unresolved review thread, or one item of a review body (a summary-only finding).

    ``ref`` is stable across calls: ``thread:<node id>``, ``review:<id>`` for a body read as one claim, or
    ``review:<id>#<n>`` for its n-th list item; a PR conversation comment's claim is ``comment:<id>#<provider
    id>`` or ``comment:<id>#<n>``, and a reviewer handoff entry GitHub does not show is ``handoff:<digest>``.
    ``review_id`` is the formal review the claim belongs to, which is what the dismissal gate groups by.
    ``duplicate_of`` names an earlier finding making the same claim, and ``ambiguous`` marks a summary entry
    that could restate more than one thread, so it stays visible for assessment. ``github_id`` is the GitHub
    comment or review id the text was read from, ``provider_id`` the reviewer's own stable finding id, and
    ``author_association`` GitHub's relation of the author to the repository (``OWNER``, ``MEMBER``, ...).
    ``reply`` is a thread's latest comment when its own reviewer wrote it as a follow-up (why it was reopened).
    ``followup_digest`` is a digest of a thread's last comment when anyone but SOVA wrote it after the opening
    one (:func:`followup_fingerprint`): only the digest, so another participant's text never rides into a prompt.
    ``operator_answer`` is what the operator decided when an address cycle left this finding for them, read only from
    what SOVA's own login wrote (:func:`_operator_answer`).
    """

    ref: str
    kind: str  # "thread" | "summary"
    author: str
    author_is_bot: bool
    body: str
    url: str = ""
    thread_id: str = ""
    path: str = ""
    line: int | None = None
    original_line: int | None = None
    outdated: bool = False
    review_id: int | None = None
    replied: bool = False
    duplicate_of: str = ""
    github_id: int | None = None
    provider_id: str = ""
    ambiguous: bool = False
    reopened: bool = False
    author_association: str = ""
    reply: str = ""
    followup_digest: str = ""
    operator_answer: str = ""

    def to_dict(self) -> dict:
        data = asdict(self)
        data["body"] = self.body[:_BODY_MAX_CHARS]
        data["reply"] = self.reply[:_BODY_MAX_CHARS]
        return data


@dataclass
class ReviewSnapshot:
    """What a PR's reviewers have said right now: the open findings, every thread by id, and the raw reviews.

    ``retired`` holds the body claims an earlier round's summary verified (:func:`summary_claims`), and
    ``sova_login`` the account SOVA writes as, the only author whose reply or summary marker counts.
    ``unreadable`` names the source that could not be read in full (``reviews``, ``threads`` or ``comments``):
    such a snapshot holds no findings and is never a short list standing in for the whole. ``head_sha`` is the
    commit the snapshot was read for, whose own summary retires nothing (:func:`_handled_refs`), and
    ``handoff_items`` the raw handoff entry behind each ``handoff:`` finding :func:`merge_handoff` added.
    """

    findings: list[ReviewFinding]
    threads: dict[str, dict]
    reviews: list[dict]
    retired: list[ReviewFinding] = field(default_factory=list)
    sova_login: str = ""
    comments: list[dict] = field(default_factory=list)
    unreadable: str = ""
    head_sha: str = ""
    handoff_items: dict[str, dict] = field(default_factory=dict)

    @property
    def complete(self) -> bool:
        return not self.unreadable


def _is_bot(author: dict | None) -> bool:
    """True for a bot account, from a GraphQL author (``__typename``) or a REST user (``type``)."""
    author = author or {}
    login = str(author.get("login") or "")
    return "Bot" in (author.get("__typename"), author.get("type")) or login.endswith(_BOT_SUFFIX)


def _bare_login(login: object) -> str:
    """A login compared case-insensitively and without the ``[bot]`` suffix REST gives an app (GraphQL omits it)."""
    return str(login or "").lower().removesuffix(_BOT_SUFFIX)


def is_trusted_finding(finding: ReviewFinding, own_logins: Collection[str]) -> bool:
    """True when an unattended address cycle may act on ``finding``.

    That is SOVA's own reviewer handoff, or a finding by one of its own logins, a maintainer
    (``TRUSTED_AUTHOR_ASSOCIATIONS``) or a named review bot. With no login of its own known, no GitHub author is
    trusted. Every other author's finding is still collected and listed.
    """
    if finding.kind == "handoff":
        return True
    login = _bare_login(finding.author)
    return bool(own_logins) and (
        login in {_bare_login(name) for name in own_logins}
        or finding.author_association in TRUSTED_AUTHOR_ASSOCIATIONS
        or (finding.author_is_bot and login in _TRUSTED_REVIEW_BOTS)
    )


def untrusted_undecided(
    snapshot: ReviewSnapshot, dispositions: Iterable[Disposition], pending: Collection[str], own_logins: Collection[str]
) -> dict[str, str]:
    """Why each open finding of an author the cycle does not trust is left for the operator, by ref.

    Only a finding no disposition decides (its own, or one it inherits from the finding it repeats), that is not
    already ``pending`` for another reason, and that this head's own summary does not record as verified: a person's
    earlier run on this head settled that one.
    """
    decided = set(effective_dispositions(snapshot.findings, dispositions, pending))
    if snapshot.head_sha:
        decided |= head_summary_handled_refs(snapshot.reviews, snapshot.head_sha, snapshot.sova_login)
    return {
        f.ref: UNTRUSTED_REASON
        for f in snapshot.findings
        if f.ref not in decided and f.ref not in pending and not is_trusted_finding(f, own_logins)
    }


def _last_comment(thread: dict) -> dict:
    nodes = (thread.get("lastComment") or {}).get("nodes") or []
    return (nodes[-1] or {}) if nodes else {}


def _is_sova_reply(thread: dict, sova_login: str, *markers: str) -> bool:
    """True when the thread's last comment carries one of ``markers`` and SOVA's own login wrote it.

    With no ``markers`` only :data:`REPLY_MARKER` (a fix reply) counts, so a caller asking "did SOVA state a fix
    here?" can never read a declined reply as one; a caller that wants any SOVA reply passes
    :data:`_ANY_SOVA_REPLY`. The marker is visible in SOVA's source, so anyone who can comment can paste it: only
    its author makes it SOVA's. An unknown ``sova_login`` recognizes no reply, which costs a repeated reply or a
    kept review, never a resolution or a dismissal resting on someone else's words.
    """
    last = _last_comment(thread)
    body = str(last.get("body") or "")
    if not any(m in body for m in markers or (REPLY_MARKER,)):
        return False
    author = _bare_login((last.get("author") or {}).get("login"))
    return bool(sova_login) and author == _bare_login(sova_login)


def is_sova_comment(thread: dict, sova_login: str) -> bool:
    """True when the thread's last comment is one SOVA wrote for itself or for the operator, by its own login."""
    return _is_sova_reply(thread, sova_login, *_ANY_SOVA_REPLY, OPERATOR_ANSWER_MARKER)


def _latest_sova_reply_kind(thread: dict, sova_login: str) -> str:
    """The marker of SOVA's latest reply among the comments the thread query read, or "" when it read none.

    Unlike :func:`_is_sova_reply` the reply need not be the last comment: a reviewer's acknowledgement after
    SOVA's declined reply still leaves that reply as SOVA's last word on the thread. Only SOVA's own login counts.
    """
    if not sova_login:
        return ""
    login = _bare_login(sova_login)
    for node in reversed((thread.get("lastComment") or {}).get("nodes") or []):
        node = node or {}
        if _bare_login((node.get("author") or {}).get("login")) != login:
            continue
        body = str(node.get("body") or "")
        kind = next((m for m in (DECLINED_MARKER, NEEDS_INPUT_MARKER, REPLY_MARKER) if m in body), "")
        if kind:
            return kind
    return ""


def _operator_answer(thread: dict, sova_login: str) -> str | None:
    """The operator's answer when it is the latest thing SOVA's login wrote on the thread, "" when something else is.

    A reviewer's comment after it does not take it back; a later question, decline or fix reply of SOVA's does. None
    when none of the comments the thread query read is SOVA's, so the thread does not tell.
    """
    login = _bare_login(sova_login)
    for node in reversed((thread.get("lastComment") or {}).get("nodes") or []):
        body = str((node or {}).get("body") or "")
        if not login or _bare_login(((node or {}).get("author") or {}).get("login")) != login:
            continue
        if any(marker in body for marker in (*_ANY_SOVA_REPLY, OPERATOR_ANSWER_MARKER)):
            return parse_operator_answer(body)
    return None


def newest_sova_summary(reviews: Iterable[dict], sova_login: str) -> dict:
    """The address summary SOVA's own login posted last (a REST review), or {} for none."""
    ours = [r for r in reviews if _is_sova_summary(r, sova_login) and r.get("state") != "DISMISSED"]
    return max(ours, key=lambda r: str(r.get("submitted_at") or ""), default={})


def attach_operator_decisions(snapshot: ReviewSnapshot) -> None:
    """Set each finding's ``operator_answer``: from its thread, else from the row of SOVA's newest address summary."""
    login = snapshot.sova_login
    decisions = parse_operator_decisions(str(newest_sova_summary(snapshot.reviews, login).get("body") or ""))
    for finding in snapshot.findings:
        on_thread = _operator_answer(snapshot.threads.get(finding.thread_id) or {}, login)
        finding.operator_answer = on_thread if on_thread is not None else decisions.get(finding.ref, "")


def thread_already_replied(
    thread: dict, head_sha: str | None = None, *, sova_login: str, marker: str | None = None
) -> bool:
    """True when the thread's last comment is a SOVA reply, left by an earlier attempt that did not resolve it.

    With ``head_sha``, only a reply naming that head counts: a reply an earlier round left for another commit
    does not explain this one, so the thread gets a new reply before it is resolved. With ``marker``, only a reply
    of that kind counts: a declined reply never stands in for a fix reply, nor the other way round. Without it,
    either kind does.
    """
    if not _is_sova_reply(thread, sova_login, *((marker,) if marker else _ANY_SOVA_REPLY)):
        return False
    return head_sha is None or f"`{head_sha[:7]}`" in str(_last_comment(thread).get("body") or "")


def _is_sova_summary(review: dict, sova_login: str) -> bool:
    """True for a ``sova-addressed`` summary SOVA's own login wrote: a review whose body opens with the marker.

    The marker is visible in SOVA's source, so any reviewer could paste it into a review: only its author makes
    it a round SOVA posted, which counts toward the round number, deduplicates a retry and retires claims. An
    unknown ``sova_login`` recognizes no summary.
    """
    if not SOVA_ADDRESSED_MARKER_RE.match(str(review.get("body") or "").lstrip()):
        return False
    author = _bare_login((review.get("user") or {}).get("login"))
    return bool(sova_login) and author == _bare_login(sova_login)


def cycle_start_sha(
    reviews: list[dict], sova_login: str, head: str, *, cycle_id: str = "", amend_round: bool = False
) -> str | None:
    """The PR head an address cycle started on, by SOVA's own newest review or address marker, or None without one.

    This cycle's own summary is passed over: one that carries ``cycle_id``, one already anchored to ``head`` (an
    earlier run on this head), or with ``amend_round`` the latest one, posted before a CI fix moved the head.
    A review of ``head`` is not, since a cycle that pushed nothing (every finding declined) ends where it started.
    """
    login = _bare_login(sova_login)
    own = [r for r in reviews if login and _bare_login((r.get("user") or {}).get("login")) == login]
    amending = amend_round
    for review in sorted(own, key=lambda r: str(r.get("submitted_at") or ""), reverse=True):
        body = str(review.get("body") or "")
        verdict = parse_verdict_marker(body)
        addressed = SOVA_ADDRESSED_MARKER_RE.search(body)
        if verdict:
            return verdict[1]
        if addressed is None or (cycle_id and parse_cycle_id(body) == cycle_id):
            continue
        sha = addressed.group(1)
        if amending or (sha and head.lower().startswith(sha.lower())):
            amending = False
            continue
        return sha
    return None


def _resolved_by_sova_or_reviewer(thread: dict, sova_login: str) -> bool:
    """True for a resolved thread whose last word is a SOVA fix reply, or that its own reviewer resolved.

    Anyone else resolving a thread (a person closing it as declined, say) is no evidence that it was fixed, and
    neither is SOVA's own declined reply, whoever resolved the thread after it and whatever acknowledgement follows
    it (:func:`_latest_sova_reply_kind`): a reviewer resolving a declined thread accepts the decline, not a fix.
    """
    if not thread.get("isResolved") or _latest_sova_reply_kind(thread, sova_login) == DECLINED_MARKER:
        return False
    if _is_sova_reply(thread, sova_login):
        return True
    first = next(iter((thread.get("comments") or {}).get("nodes") or []), None) or {}
    reviewer = _bare_login((first.get("author") or {}).get("login"))
    return bool(reviewer) and reviewer == _bare_login((thread.get("resolvedBy") or {}).get("login"))


def _reviewer_reply(thread: dict) -> str:
    """The thread's last comment when its own reviewer wrote it as a reply (not the first comment), else "".

    Only the reviewer's follow-up belongs to the finding: anyone else's reply is not the reviewer's claim, and
    since the reply rides into the fix prompt with the finding, a participant the step does not trust must not
    be able to add text under a trusted reviewer's name by replying on their thread.
    """
    first = next(iter((thread.get("comments") or {}).get("nodes") or []), None) or {}
    last = _last_comment(thread)
    reviewer = _bare_login((first.get("author") or {}).get("login"))
    if not reviewer or reviewer != _bare_login((last.get("author") or {}).get("login")):
        return ""
    first_id, last_id = first.get("databaseId"), last.get("databaseId")
    if first_id is not None and last_id is not None:
        same = first_id == last_id
    else:
        same = last.get("body") == first.get("body")
    return "" if same else str(last.get("body") or "")


def _is_acknowledgement(text: str) -> bool:
    """True for a short reply that only thanks or confirms, or approval prose.

    Every sentence must itself be thanks or confirmation (``_ACK_RE``), with no objection and naming no file or
    code: "Great catch. One more: bar.py leaks the same handle." opens with praise but carries a new claim.
    """
    flat = " ".join(_DETAILS_RE.sub("", _HTML_COMMENT_RE.sub("", text)).split())
    if not flat or _is_non_claim(flat):
        return True
    if len(flat) > _ACK_MAX_CHARS or _ACK_OBJECTION_RE.search(flat) or _ACK_SUBJECT_RE.search(flat):
        return False
    sentences = [s for s in re.split(r"(?<=[.!])\s+", flat) if s.strip(" .!")]
    return all(_ACK_RE.match(s) or _is_non_claim(s) for s in sentences)


def _reopened(thread: dict, sova_login: str) -> bool:
    """True for a resolved thread whose reviewer followed up with a new claim: the concern is back.

    GitHub's thread gives no resolution time, so the order of a reply and the resolution cannot be read. A reply
    that only thanks or confirms (the reviewer's "thanks" before the author resolved it, or a bot's "Thanks for
    the fix!" after SOVA's resolution) is no evidence the concern is back and leaves the thread closed. Only the
    thread's own reviewer reopens it, and only with a reply that is itself a claim (:func:`_reviewer_reply`). A
    reviewer who resolved the thread themselves, or a SOVA reply (of either kind) as the last word, leaves it closed.
    """
    if not thread.get("isResolved") or is_sova_comment(thread, sova_login):
        return False
    first = next(iter((thread.get("comments") or {}).get("nodes") or []), None) or {}
    reviewer = _bare_login((first.get("author") or {}).get("login"))
    if reviewer == _bare_login((thread.get("resolvedBy") or {}).get("login")):
        return False
    reply = _reviewer_reply(thread)
    return bool(reply) and not _is_acknowledgement(reply)


def _is_open(thread: dict, sova_login: str) -> bool:
    return bool(thread.get("id")) and (not thread.get("isResolved") or _reopened(thread, sova_login))


def _thread_finding(thread: dict, sova_login: str) -> ReviewFinding:
    first = next(iter((thread.get("comments") or {}).get("nodes") or []), None) or {}
    author = first.get("author") or {}
    review = first.get("pullRequestReview") or {}
    review_id = review.get("databaseId")
    comment_id = first.get("databaseId")
    provider = _PROVIDER_ID_RE.search(str(first.get("body") or ""))
    return ReviewFinding(
        ref=f"{_THREAD_REF_PREFIX}{thread['id']}",
        kind="thread",
        author=str(author.get("login") or ""),
        author_is_bot=_is_bot(author),
        body=str(first.get("body") or ""),
        url=str(first.get("url") or ""),
        thread_id=str(thread["id"]),
        path=str(thread.get("path") or ""),
        line=thread.get("line"),
        original_line=thread.get("originalLine"),
        outdated=bool(thread.get("isOutdated")),
        review_id=review_id if isinstance(review_id, int) else None,
        replied=thread_already_replied(thread, sova_login=sova_login),
        github_id=comment_id if isinstance(comment_id, int) else None,
        provider_id=provider.group(1) if provider else "",
        reopened=_reopened(thread, sova_login),
        author_association=str(first.get("authorAssociation") or ""),
        reply="" if is_sova_comment(thread, sova_login) else _reviewer_reply(thread),
        followup_digest=_last_word_digest(thread, sova_login),
    )


def _last_word_digest(thread: dict, sova_login: str) -> str:
    """A digest of the thread's last comment when anyone but SOVA wrote it after the opening comment, else "".

    A thread lists only its first and last comment, so a reviewer's pushback followed by anyone else's comment,
    or a pushback from another participant, is visible only as a new last comment: any such comment changes the
    digest (its id is part of it), an acknowledgement included, since it can hide an objection posted before it. The
    operator's answer is one too, though SOVA's login posts it: the finding it decides must be assessed again.
    """
    if _is_sova_reply(thread, sova_login, *_ANY_SOVA_REPLY):
        return ""
    first = next(iter((thread.get("comments") or {}).get("nodes") or []), None) or {}
    last = _last_comment(thread)
    if not last:
        return ""
    first_id, last_id = first.get("databaseId"), last.get("databaseId")
    if first_id is not None and last_id is not None:
        if first_id == last_id:
            return ""
    elif last.get("body") == first.get("body"):
        return ""
    words = _words(str(last.get("body") or ""))
    return hashlib.sha256(f"{last_id}\n{words}".encode()).hexdigest()[:16]


def _continues(kind: str, raw: str, prev_blank: bool) -> bool:
    """True when ``raw`` carries on the open block: a paragraph's next line, or a list item's continuation."""
    return kind == "prose" or raw.startswith((" ", "\t")) or not prev_blank


def _open_block(blocks: list[tuple[str, list[str]]], kind: str, text: str, *, keep: bool) -> list[str] | None:
    """Start a ``kind`` block holding ``text`` and return it, or ``None`` (nothing kept) outside a claim section."""
    if not keep:
        return None
    block = [text]
    blocks.append((kind, block))
    return block


def _claim_blocks(text: str) -> tuple[list[tuple[str, list[str]]], bool]:
    """The list items and prose paragraphs of a body's claim sections, in order, and whether it has any list."""
    blocks: list[tuple[str, list[str]]] = []
    current: list[str] | None = None
    kind = ""
    in_claims = True
    saw_list = False
    prev_blank = True
    for raw in text.splitlines():
        stripped = raw.strip()
        match = _LIST_ITEM_RE.match(raw)
        if raw.startswith("#"):
            in_claims = not _NON_CLAIM_HEADING_RE.search(raw)
            current = None
        elif match:
            saw_list = True
            kind, current = "item", _open_block(blocks, "item", match.group(1).strip(), keep=in_claims)
        elif not stripped:
            current = None if kind == "prose" else current
        elif current is not None and _continues(kind, raw, prev_blank):
            current.append(stripped)
        elif in_claims:
            kind, current = "prose", _open_block(blocks, "prose", stripped, keep=True)
        prev_blank = not stripped
    return blocks, saw_list


def _is_pointer(text: str) -> bool:
    """True for prose that makes no claim of its own: a lead-in (ends with a colon) or a pointer at inline comments."""
    flat = " ".join(text.split())
    if flat.endswith(":") or INLINE_COMMENT_STUB in flat.lower():
        return True
    return len(flat) <= _POINTER_MAX_CHARS and bool(_POINTER_RE.search(flat))


def _generic_summary_items(body: str, *, lists_only: bool = False) -> list[str]:
    """Split a review body into its claims: each list item and prose paragraph, or the whole body with no list.

    The reader for any reviewer without a provider-specific one, so an unfamiliar reviewer's body is never
    dropped: a paragraph is a claim of its own unless it only leads into a list (it ends with a colon) or only
    points at the inline comments, with or without a list next to it. ``lists_only`` reads the list items alone,
    for a format whose every finding is one. Collapsed ``<details>`` blocks and HTML comments are presentation,
    not claims.
    """
    text = _DETAILS_RE.sub("", _HTML_COMMENT_RE.sub("", body)).strip()
    if not text:
        return []
    blocks, saw_list = _claim_blocks(text)
    if not saw_list:
        return [] if lists_only or _is_pointer(text) else [text]
    claims: list[str] = []
    for kind, parts in blocks:
        claim = " ".join(parts).strip()
        if kind == "prose" and (lists_only or _is_pointer(claim)):
            continue
        if claim and INLINE_COMMENT_STUB not in claim.lower():
            claims.append(claim)
    return claims


def _is_non_claim(text: str) -> bool:
    """True for a body that asks for no work: a bot command or approval prose."""
    flat = " ".join(_HTML_COMMENT_RE.sub("", text).split())
    return bool(_COMMAND_RE.match(flat) or _APPROVAL_RE.match(flat))


# The whole of what is left once the links are removed: a pointer phrase and filler words, nothing more, so
# "Details: foo.py:12 dereferences None, see [thread](...)" keeps its claim.
_POINTER_FILLER = (
    r"(?:\s+(?:the|my|our|this|full|complete|review|report|findings?|details|summary|comment"
    r"|here|below|above|attached|linked|inline|for|of))*"
)
_LINK_POINTER_RE = re.compile(
    rf"^(?:(?:please\s+)?(?:see|view|read){_POINTER_FILLER}"
    rf"|(?:full\s+|the\s+)?(?:review\s+)?(?:report|findings|details|summary){_POINTER_FILLER}"
    r"|(?:review|code review)\s+(?:complete|completed|posted|summary)"
    r"|found\s+\d+\s+(?:issues?|findings?))$",
    re.IGNORECASE,
)
_BARE_URL_RE = re.compile(r"https?://\S+")


def _is_link_pointer(body: str) -> bool:
    """True for a body that only links to the conversation comment holding its findings (Fullsend's review).

    The links (their URL and link text) are removed first: what is left must be empty, or one short pointer
    phrase ("See the full report", "Found 4 issues"). A body that says anything more ("The retry loop leaks a
    handle. See [report](...)") keeps its own claim.
    """
    text = _MARKDOWN_LINK_RE.sub(" ", _HTML_COMMENT_RE.sub("", body))
    flat = " ".join(_BARE_URL_RE.sub(" ", text).split()).strip(" .:;-*_>#")
    if not flat:
        return True
    sentences = [s.strip(" .!:;,") for s in re.split(r"(?<=[.!])\s+", flat) if s.strip(" .!:;,")]
    if len(flat) > _POINTER_MAX_CHARS or _ACK_SUBJECT_RE.search(flat):
        return False
    return all(_LINK_POINTER_RE.match(s) for s in sentences) or (len(sentences) == 1 and _is_pointer(flat))


def _table_cell(cell: str) -> str:
    return " ".join(_INVISIBLE_RE.sub("", _HTML_TAG_RE.sub("", html.unescape(cell))).split())


def _platex_table_items(body: str) -> list[tuple[str, str]] | None:
    """Platex's findings table as (claim, finding id), one per row it did not reject or mark addressed.

    None when the body is not a Platex review with a findings table, so the generic reader takes it.
    """
    heading = _PLATEX_FINDINGS_RE.search(body)
    if heading is None or not _PLATEX_MARKER_RE.search(body):
        return None
    items: list[tuple[str, str]] = []
    in_table = False
    for raw in body[heading.end() :].splitlines():
        line = raw.strip()
        if not line.startswith("|"):
            if in_table:
                break
            continue
        in_table = True
        item = _platex_row_item([_table_cell(c) for c in line.strip("|").split("|")])
        if item is not None:
            items.append(item)
    return items


def _platex_row_item(cells: list[str]) -> tuple[str, str] | None:
    """One Platex findings-table row as (claim, finding id); None for a header, divider, or closed row."""
    if len(cells) < 3 or not cells[0] or set(cells[0]) <= set("-: ") or cells[0].lower() == "id":
        return None
    text = " | ".join(cells[2:]).strip()
    if not text or cells[1].lower().startswith(_PLATEX_CLOSED_STATUSES):
        return None
    return text, cells[0] if _FINDING_ID_RE.fullmatch(cells[0]) else ""


def _strip_markup(text: str) -> str:
    """``text`` without HTML comments, tags and zero-width characters, whitespace collapsed."""
    flat = _INVISIBLE_RE.sub("", _HTML_TAG_RE.sub(" ", _HTML_COMMENT_RE.sub("", text)))
    return " ".join(flat.split())


def _strip_known_markup(text: str) -> str:
    """``text`` without a hidden marker or a real HTML tag, keeping a literal ``<`` or ``>`` and a generic type."""
    flat = _INVISIBLE_RE.sub("", _KNOWN_TAG_RE.sub(" ", _HTML_COMMENT_RE.sub("", text)))
    return " ".join(flat.split())


def _drop_prompt_blocks(body: str) -> str:
    """``body`` without each "Prompt to fix all issues" block, to its matching closing tag or the end of the body.

    The close is found by counting ``<details>`` nesting, so a collapse inside the block does not end it early and
    leave the rows after it to be read as extra claims.
    """
    parts: list[str] = []
    pos = 0
    while (opening := _CODERABBIT_PROMPT_OPEN_RE.search(body, pos)) is not None:
        parts.append(body[pos : opening.start()])
        depth = 1
        end = len(body)
        for tag in _DETAILS_TAG_RE.finditer(body, opening.start() + 1):
            depth += -1 if tag.group(1) else 1
            if depth == 0:
                end = tag.end()
                break
        if _CODERABBIT_ROW_START_RE.search(body, opening.end(), end):
            log.debug("review_threads.coderabbit_rows_in_prompt_block")
        pos = end
    parts.append(body[pos:])
    return "".join(parts)


def _coderabbit_architecture_items(body: str) -> list[tuple[str, str]]:
    """CodeRabbit's architecture rows as (claim, ""), each led by its ``[severity]`` when the row names one.

    The rest of the body (walkthrough, summaries, the collapsed nitpicks its inline threads mirror) is no claim.
    Read from the raw body, since the rows sit inside ``<details>`` blocks the generic reader drops. A row whose
    end marker is missing (a truncated body) is skipped, so it never takes in the content after it. The "Prompt
    to fix all issues" block (a ``<details>`` whose summary names a prompt) repeats the rows above it, so a copy
    is not another finding: it is removed first, to its closing tag or the end of a truncated body. Only that
    block goes, never the rest of the body, so a row after it is still read. The claim is stripped of markup again
    after unescaping, since an escaped comment or tag in a row would otherwise come back as a literal hidden marker;
    both passes remove only a comment or a known HTML tag, so an escaped comparison or a generic type stays readable.
    """
    body = _drop_prompt_blocks(body)
    items: list[tuple[str, str]] = []
    for chunk in _CODERABBIT_ROW_START_RE.split(body)[1:]:
        end = _CODERABBIT_ROW_END_RE.search(chunk)
        if end is None:
            log.debug("review_threads.coderabbit_architecture_row_unterminated")
            continue
        row = chunk[: end.start()]
        severity = _CODERABBIT_SEVERITY_RE.search(row)
        text = _strip_known_markup(html.unescape(_strip_known_markup(row)))
        if text:
            items.append((f"[{severity.group(1).lower()}] {text}" if severity else text, ""))
    return items


def _summary_items(review: dict, sova_login: str = "", *, links_comment: bool = False) -> list[tuple[str, str]]:
    """The (claim, provider finding id) pairs of a review body."""
    login = str((review.get("user") or {}).get("login") or "").lower()
    body = str(review.get("body") or "")
    if _is_sova_summary(review, sova_login):
        return []
    if login in _THREAD_ONLY_AUTHORS:
        return _coderabbit_architecture_items(body)
    if not sova_login and SOVA_ADDRESSED_MARKER_RE.search(body):
        # With SOVA's login unknown, its own summary cannot be told from a pasted marker: read neither as claims.
        return []
    if _is_non_claim(body) or (links_comment and _is_link_pointer(body)):
        return []
    table = _platex_table_items(body)
    if table is not None:
        return table
    if not SOVA_VERDICT_MARKER_RE.search(body):
        return [(claim, "") for claim in _generic_summary_items(body)]
    # A SOVA review lists every finding as an item; its prose is the summary, the counts and the verdict. An
    # incomplete-review entry is a gap in the review, not a code defect, so no address run can act on it.
    gap = f"[{INCOMPLETE_REVIEW_CATEGORY}]"
    return [(item, "") for item in _generic_summary_items(body, lists_only=True) if gap not in item.lower()]


def _claim_ref(prefix: str, source_id: int, n: int | None, claim: str) -> str:
    """``<prefix>:<id>`` or ``<prefix>:<id>#<n>``, bound to the claim's text by ``@<digest>``.

    A review body or comment can be edited, which would let the same position name another claim: a disposition
    written for the old text then names no finding at all, and is rejected, rather than passing to the new claim.
    """
    digest = hashlib.sha256(claim.encode("utf-8")).hexdigest()[:8]
    return f"{prefix}:{source_id}#{n}@{digest}" if n else f"{prefix}:{source_id}@{digest}"


def _without_rejected(found: list[ReviewFinding]) -> list[ReviewFinding]:
    """Drop a bot's own rejected candidate, which is no claim. Numbered before it is dropped, so other refs stay."""
    return [f for f in found if not (f.author_is_bot and _REJECTED_ITEM_RE.match(f.body))]


def _summary_findings(review: dict, sova_login: str = "", *, links_comment: bool = False) -> list[ReviewFinding]:
    if review.get("state") not in _CLAIM_STATES or not isinstance(review.get("id"), int):
        return []
    items = _summary_items(review, sova_login, links_comment=links_comment)
    user = review.get("user") or {}
    common = {
        "kind": "summary",
        "author": str(user.get("login") or ""),
        "author_is_bot": _is_bot(user),
        "url": str(review.get("html_url") or ""),
        "review_id": review["id"],
        "github_id": review["id"],
        "author_association": str(review.get("author_association") or ""),
    }
    numbered = len(items) > 1
    return _without_rejected(
        [
            ReviewFinding(
                ref=_claim_ref("review", review["id"], n if numbered else None, item),
                body=item,
                provider_id=provider_id,
                **common,
            )
            for n, (item, provider_id) in enumerate(items, 1)
        ]
    )


def _fullsend_encoded(body: str) -> list[tuple[str, str]]:
    """The (finding id, file) of each finding Fullsend encodes in its report; empty when it cannot be read."""
    match = _FULLSEND_FINDINGS_RE.search(body)
    if match is None:
        return []
    try:
        data = json.loads(base64.b64decode(match.group(1), validate=True))
    except (ValueError, RecursionError):  # binascii.Error and JSONDecodeError are ValueErrors; deep nesting recurses
        # Anyone who can comment can post this marker: an unreadable payload costs only the ids, never the read.
        log.warning("review_threads.fullsend_findings_unreadable", exc_info=True)
        return []
    found = data.get("findings") if isinstance(data, dict) else None
    if not isinstance(found, list) or not all(isinstance(f, dict) for f in found):
        return []
    out: list[tuple[str, str]] = []
    for finding in found:
        fid, file = finding.get("id"), finding.get("file")
        valid_id = isinstance(fid, str) and re.fullmatch(r"[\w-]{1,64}", fid) is not None
        out.append((fid if valid_id else "", file if isinstance(file, str) else ""))
    return out


def _fullsend_items(body: str) -> list[tuple[str, str]]:
    """Fullsend's report as (claim, finding id): each list item of its Findings section, paired in order with
    the ids its encoded findings carry. A pairing whose count differs, or whose item does not name the encoded
    file, gives no id, so the claim stays and is matched by its text instead. A Findings section written as
    headings or paragraphs (no list item) is read by the generic parser, so its claims stay listed without ids.
    """
    heading = _FULLSEND_FINDINGS_HEADING_RE.search(body)
    if heading is None:
        return [(claim, "") for claim in _generic_summary_items(body)]
    section = body[heading.end() :]
    rule = _HORIZONTAL_RULE_RE.search(section)
    findings_text = section[: rule.start()] if rule else section
    claims = _generic_summary_items(findings_text, lists_only=True)
    if not claims:
        log.warning("review_threads.fullsend_findings_unlisted")
        return [(claim, "") for claim in _generic_summary_items(findings_text) or _generic_summary_items(body)]
    encoded = _fullsend_encoded(body)
    if len(encoded) != len(claims):
        log.warning("review_threads.fullsend_ids_unpaired", claims=len(claims), encoded=len(encoded))
        return [(claim, "") for claim in claims]
    return [(claim, fid if file and file in claim else "") for claim, (fid, file) in zip(claims, encoded, strict=True)]


def _is_clean_sonar_report(login: str, body: str) -> bool:
    """True for SonarCloud's report of a passed gate with no new issue or security hotspot, which asks for nothing."""
    if _bare_login(login) not in _SONARCLOUD_LOGINS:
        return False
    passed = _SONAR_GATE_PASSED_RE.search(body) and _SONAR_NO_NEW_ISSUES_RE.search(body)
    return bool(passed) and not _SONAR_HOTSPOTS_RE.search(body)


def _asks_for_no_work(login: str, body: str, sova_login: str) -> bool:
    """True for a PR conversation comment that is no finding.

    These are SOVA's own comments, CodeRabbit's walkthroughs, a provider's status or bookkeeping comments,
    SonarCloud's clean report (:func:`_is_clean_sonar_report`), bot commands and approval prose.
    """
    if not login or login.lower() in _THREAD_ONLY_AUTHORS:
        return True
    own = _bare_login(login) == _bare_login(sova_login) if sova_login else "<!-- sova-" in body
    if own or _FULLSEND_STATUS_RE.search(body) or _PLATEX_BOOKKEEPING_RE.search(body):
        return True
    return _is_non_claim(body) or _is_clean_sonar_report(login, body)


def _comment_items(comment: dict, sova_login: str) -> list[tuple[str, str]]:
    """The (claim, provider finding id) pairs of a PR conversation comment; none for one that asks for no work.

    Fullsend's report and Platex's question carry their own finding ids; any other comment is read by the generic
    parser, so an unfamiliar reviewer stays visible for assessment.
    """
    login = str((comment.get("user") or {}).get("login") or "")
    body = str(comment.get("body") or "")
    if _asks_for_no_work(login, body, sova_login):
        return []
    if _FULLSEND_REPORT_RE.search(body):
        return _fullsend_items(body)
    body = _PLATEX_FOOTER_RE.sub("", body)
    question = _PLATEX_QUESTION_RE.search(body)
    if question:
        text = _HTML_COMMENT_RE.sub("", body).strip()
        return [(text, question.group(1))] if text else []
    return [(claim, "") for claim in _generic_summary_items(body)]


def _comment_findings(comment: dict, sova_login: str, review: dict | None = None) -> list[ReviewFinding]:
    """The claims of one PR conversation comment; ``review`` is the formal review that links to it, if any."""
    comment_id = comment.get("id")
    if not isinstance(comment_id, int) or isinstance(comment_id, bool):
        return []
    items = _comment_items(comment, sova_login)
    user = comment.get("user") or {}
    review_id = (review or {}).get("id")
    common = {
        "kind": "summary",
        "author": str(user.get("login") or ""),
        "author_is_bot": _is_bot(user),
        "url": str(comment.get("html_url") or ""),
        "review_id": review_id if isinstance(review_id, int) else None,
        "github_id": comment_id,
        "author_association": str(comment.get("author_association") or ""),
    }
    found = [
        ReviewFinding(ref=ref, body=claim, provider_id=provider_id, **common)
        for ref, (claim, provider_id) in zip(_comment_refs(comment_id, items), items, strict=True)
    ]
    return _without_rejected(found)


def _comment_refs(comment_id: int, items: list[tuple[str, str]]) -> list[str]:
    """One ref per comment claim: the provider's own id when it is set and unique, else a claim ref."""
    numbered = len(items) > 1
    refs: list[str] = []
    seen: set[str] = set()
    for n, (claim, provider_id) in enumerate(items, 1):
        # An id that starts with a digit would read as a position: only a non-digit id names the claim alone.
        if provider_id and provider_id not in seen and not provider_id[0].isdigit():
            refs.append(f"comment:{comment_id}#{provider_id}")
        else:
            refs.append(_claim_ref("comment", comment_id, n if numbered else None, claim))
        seen.add(provider_id)
    return refs


def _linked_comments(reviews: Iterable[dict], comments: Iterable[dict]) -> tuple[dict[int, dict], set[int]]:
    """Each conversation comment a review links to on this PR, mapped to the review that owns it, and the
    ``id()`` of every review that links one.

    The owner is the latest CHANGES_REQUESTED review linking the comment, else the latest review linking it: a
    later COMMENTED review pointing at the same report never takes its findings out of an active change
    request's dismissal gate. Every linking review, not only the owner, is a pointer whose own body is read
    as one (:func:`_is_link_pointer`). A link to another PR's comment or to any other URL is ignored: only a
    comment this PR holds, at the same pull request URL, is the one the review points at, and only when the
    review's author wrote that comment: a link to someone else's comment (a person's review citing a bot's
    report, or anyone attaching a review to that report) neither takes the review's claims nor the report's.
    """
    by_id = {c["id"]: c for c in comments if isinstance(c.get("id"), int)}
    links: dict[int, dict] = {}
    linking: set[int] = set()
    for review in reviews:
        for comment_id in _own_linked_comment_ids(review, by_id):
            linking.add(id(review))
            owner = links.get(comment_id)
            if owner is None or owner.get("state") != "CHANGES_REQUESTED" or review.get("state") == "CHANGES_REQUESTED":
                links[comment_id] = review
    return links, linking


def _own_linked_comment_ids(review: dict, by_id: dict[int, dict]) -> list[int]:
    """The ids of this PR's conversation comments ``review`` links to at their own URL, written by its author."""
    author = _bare_login((review.get("user") or {}).get("login") or "")
    ids: list[int] = []
    for page, comment_id in _COMMENT_LINK_RE.findall(str(review.get("body") or "")):
        comment = by_id.get(int(comment_id))
        if comment is None or str(comment.get("html_url") or "").split("#", 1)[0] != page:
            continue
        if _bare_login((comment.get("user") or {}).get("login") or "") == author:
            ids.append(comment["id"])
    return ids


def _handled_refs(reviews: Iterable[dict], head_sha: str | None, sova_login: str) -> set[str]:
    """The claim refs SOVA's own summaries on other commits than ``head_sha`` recorded as verified.

    A summary on ``head_sha`` itself is this round's own (a rerun updates it), so it retires nothing.
    """
    handled: set[str] = set()
    for review in reviews:
        body = str(review.get("body") or "")
        if _is_sova_summary(review, sova_login) and not (head_sha and _summary_matches(body, head_sha)):
            handled |= parse_handled_refs(body)
    return handled


def summary_claims(
    reviews: list[dict], head_sha: str | None = None, *, sova_login: str = "", comments: Iterable[dict] = ()
) -> tuple[list[ReviewFinding], list[ReviewFinding]]:
    """The review-body and PR conversation comment claims of a PR as (active, retired).

    A body claim cannot be resolved like a thread, so it retires once an earlier round's summary, posted by
    SOVA's own login on another commit, recorded it as verified (fixed or already fixed) in its ``sova-handled``
    marker. A declined, uncertain or unprocessed claim stays active round after round, and so does every claim
    of a still-active CHANGES_REQUESTED review, which its dismissal gate needs. A comment a review links to
    (Fullsend's report) belongs to that review, whose own body is then only the pointer.
    """
    comments = list(comments)  # read twice below: a one-shot iterable must not lose its claims
    handled = _handled_refs(reviews, head_sha, sova_login)
    links, linking = _linked_comments(reviews, comments)
    active: list[ReviewFinding] = []
    retired: list[ReviewFinding] = []

    def place(claims: list[ReviewFinding], review: dict | None) -> None:
        if (review or {}).get("state") == "CHANGES_REQUESTED":
            active.extend(claims)
            return
        active.extend(c for c in claims if c.ref not in handled)
        retired.extend(c for c in claims if c.ref in handled)

    for review in reviews:
        place(_summary_findings(review, sova_login, links_comment=id(review) in linking), review)
    for comment in comments:
        review = links.get(comment.get("id"))
        place(_comment_findings(comment, sova_login, review), review)
    return active, retired


def _claim_key(finding: ReviewFinding) -> str:
    """The location and full wording of a claim; empty for a claim with no words, which matches nothing."""
    words = _words(finding.body)
    if not words:
        return ""
    line = finding.line or finding.original_line
    return f"{finding.path}:{line or ''}\n{words}"


def _words(text: str) -> str:
    return " ".join(_WORDS_RE.findall(text.lower()))


def _contains_claim(finding: ReviewFinding, thread: ReviewFinding) -> bool:
    """True when ``finding``'s text carries the thread's whole claim (it restates the thread)."""
    words = _words(thread.body)
    return bool(words) and f" {words} " in f" {_words(finding.body)} "


def _cited_threads(finding: ReviewFinding, threads: Iterable[ReviewFinding]) -> list[ReviewFinding]:
    """The threads a summary entry links to (``#discussion_r<id>``), whoever wrote them."""
    ids = {int(m) for m in _THREAD_LINK_RE.findall(finding.body)}
    return [t for t in threads if t.kind == "thread" and t.github_id is not None and t.github_id in ids]


def _linked_threads(finding: ReviewFinding, threads: Iterable[ReviewFinding]) -> list[ReviewFinding]:
    """The threads a summary entry names by a stable identity: a link to the thread's comment, else the
    reviewer's own finding id (Fullsend's report and its inline comments share one).

    A link counts only when the entry is the thread's reviewer's own, or restates the thread's whole claim: a
    distinct claim that only cites a thread for context ("same pattern as #discussion_r1, but bar.py also
    leaks") is not that thread and stays a claim of its own (marked ``ambiguous`` by the caller).
    """
    threads = [t for t in threads if t.kind == "thread"]
    author = _bare_login(finding.author)
    linked = [
        t for t in _cited_threads(finding, threads) if _bare_login(t.author) == author or _contains_claim(finding, t)
    ]
    if not linked and finding.provider_id:
        # Only the reviewer's own thread: an id pasted into someone else's comment is text, not an identity.
        linked = [t for t in threads if t.provider_id == finding.provider_id and _bare_login(t.author) == author]
    return linked


def _restating_threads(finding: ReviewFinding, threads: Iterable[ReviewFinding]) -> list[ReviewFinding]:
    """The inline threads summary entry ``finding`` restates: those it names by a stable identity, else the ones
    from the same reviewer whose path it names and whose whole claim it contains (Platex's summary repeats
    each inline finding as a list entry naming the file).
    """
    threads = list(threads)
    linked = _linked_threads(finding, threads)
    if linked:
        return linked
    claim = f" {_words(finding.body)} "
    return [
        t
        for t in threads
        if t.kind == "thread"
        and t.path
        and _words(t.body)
        and _bare_login(t.author) == _bare_login(finding.author)
        and t.path in finding.body
        and f" {_words(t.body)} " in claim
    ]


def _restated_thread(finding: ReviewFinding, threads: Iterable[ReviewFinding]) -> str:
    """The ref of the one inline thread summary entry ``finding`` restates (:func:`_restating_threads`), or "".

    With more than one such thread the match is ambiguous: no thread is returned, so the entry follows none of
    them and stays visible (:func:`_link_summary_entries` marks it ``ambiguous``).
    """
    matches = _restating_threads(finding, threads)
    return matches[0].ref if len(matches) == 1 else ""


def _link_summary_entries(findings: list[ReviewFinding]) -> None:
    """Mark a summary entry ``duplicate_of`` the one open inline thread it restates, or ``ambiguous`` when it could
    restate several, or cites a thread it does not follow (another reviewer's, a claim it does not restate)."""
    threads = [f for f in findings if f.kind == "thread"]
    for finding in findings:
        if finding.kind == "summary" and not finding.duplicate_of:
            matches = _restating_threads(finding, threads)
            finding.duplicate_of = matches[0].ref if len(matches) == 1 else ""
            several = len(matches) > 1
            finding.ambiguous = finding.ambiguous or several or (not matches and _cites_unfollowed(finding, threads))


def _cites_unfollowed(finding: ReviewFinding, threads: Iterable[ReviewFinding]) -> bool:
    """True when the entry links a thread that :func:`_linked_threads` does not let it follow."""
    threads = list(threads)
    cited = _cited_threads(finding, threads)
    return bool(cited) and len(_linked_threads(finding, cited)) < len(cited)


def _collect(
    threads: Iterable[dict],
    reviews: Iterable[dict],
    comments: Iterable[dict],
    *,
    sova_login: str,
    head_sha: str | None,
) -> tuple[list[ReviewFinding], list[ReviewFinding]]:
    """The open findings and the retired claims of a PR (:func:`build_findings`)."""
    threads = list(threads)
    reviews = list(reviews)
    findings = [_thread_finding(t, sova_login) for t in threads if _is_open(t, sova_login)]
    closed = [_thread_finding(t, sova_login) for t in threads if t.get("id") and not _is_open(t, sova_login)]
    active, retired = summary_claims(reviews, head_sha, sova_login=sova_login, comments=list(comments))
    states = {r.get("id"): r.get("state") for r in reviews}
    for claim in active:
        # A claim naming a thread by a stable identity follows it: once the thread is resolved, so is the claim.
        # Only its reviewer's own claim, or one restating it, follows (:func:`_linked_threads`); a distinct claim
        # that merely cites a resolved thread stays listed, marked ambiguous for assessment.
        follows_closed = not _linked_threads(claim, findings) and _linked_threads(claim, closed)
        if follows_closed and states.get(claim.review_id) != "CHANGES_REQUESTED":
            retired.append(claim)
            continue
        claim.ambiguous = _cites_unfollowed(claim, closed)
        findings.append(claim)
    first_by_key: dict[str, str] = {}
    for finding in findings:
        key = _claim_key(finding)
        if key:
            finding.duplicate_of = first_by_key.setdefault(key, finding.ref)
            if finding.duplicate_of == finding.ref:
                finding.duplicate_of = ""
    _link_summary_entries(findings)
    return findings, retired


def build_findings(
    threads: Iterable[dict],
    reviews: Iterable[dict],
    *,
    sova_login: str = "",
    head_sha: str | None = None,
    comments: Iterable[dict] = (),
) -> list[ReviewFinding]:
    """The open findings of a PR: every unresolved thread (outdated included, and a resolved one its reviewer
    reopened with a reply), every active review-body claim and every active PR conversation comment claim.

    A claim repeated across reviews, comments or rounds keeps its own entry, marked ``duplicate_of`` the first
    one with the same file, line and full wording, or the inline thread a summary entry restates (named by a
    link or the reviewer's own finding id first, then by its text). A near match is left unmarked, and a
    summary entry that could restate several threads, or cites one it does not restate, is marked
    ``ambiguous``: both stay visible for verification. Retired claims are left out (:func:`summary_claims`).
    """
    return _collect(threads, reviews, comments, sova_login=sova_login, head_sha=head_sha)[0]


async def _fetch_rest_list(path: str, pr_number: int, what: str, *, github_user: str | None) -> list[dict] | None:
    """Every item of a paginated REST list; None when any page could not be read or parsed (never a short list)."""
    from sova.utils.gh import resolve_gh_env

    try:
        env = await resolve_gh_env(github_user)
        result = await run(
            "gh", "api", "--paginate", path, "--jq", ".[]", env=env, timeout=_REVIEWS_FETCH_TIMEOUT_SECONDS
        )
    except OSError:  # gh could not be started or timed out (TimeoutError): an unread source, never an exception
        log.warning(f"review_threads.{what}_fetch_failed", pr=pr_number, exc_info=True)
        return None
    if not result.success:
        log.warning(f"review_threads.{what}_fetch_failed", pr=pr_number, stderr=result.stderr[:200])
        return None
    items: list[dict] = []
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            log.warning(f"review_threads.{what}_parse_failed", pr=pr_number, exc_info=True)
            return None
        if isinstance(item, dict):
            items.append(item)
    return items


async def fetch_pr_reviews(repo: str, pr_number: int, *, github_user: str | None = None) -> list[dict] | None:
    """Every formal review on a PR (all pages), with ids and author types; None when they could not be read."""
    path = f"repos/{repo}/pulls/{pr_number}/reviews?per_page=100"
    return await _fetch_rest_list(path, pr_number, "reviews", github_user=github_user)


async def fetch_pr_comments(repo: str, pr_number: int, *, github_user: str | None = None) -> list[dict] | None:
    """Every PR conversation comment (all pages); None when they could not be read."""
    path = f"repos/{repo}/issues/{pr_number}/comments?per_page=100"
    return await _fetch_rest_list(path, pr_number, "comments", github_user=github_user)


async def resolve_sova_login(github_user: str | None) -> str:
    """The login SOVA's replies are posted as: the configured ``github_user``, else the acting ``gh`` account.

    Empty when neither is known, which recognizes no SOVA reply (see :func:`_is_sova_reply`).
    """
    if github_user:
        return github_user
    from sova.utils.gh import get_acting_gh_login

    return await get_acting_gh_login(None) or ""


def _unreadable(source: str, pr_number: int) -> ReviewSnapshot:
    log.warning("review_threads.snapshot_incomplete", pr=pr_number, source=source)
    return ReviewSnapshot(findings=[], threads={}, reviews=[], unreadable=source)


async def read_review_snapshot(
    repo: str, pr_number: int, *, github_user: str | None = None, head_sha: str | None = None
) -> ReviewSnapshot:
    """Read a PR's reviews, threads and conversation comments (every page) into the one list of its findings.

    The single collector behind every address path: ``sova finish-address --list``, the ``/address-pr``
    command and the address-review pipeline. A source that cannot be read in full is named in ``unreadable``
    and the snapshot holds no findings, so a caller never acts on part of the feedback. The reviews are read
    first, so every review a dismissal could act on had its inline threads submitted before the thread read,
    and the comments last, so a comment a review links to exists by then. ``head_sha`` is the commit this round
    verifies, whose own summary retires no claim. Only a failed read is an unreadable source: any other
    exception (a parsing bug) propagates, so it is reported as the internal error it is, never as a GitHub
    hiccup worth retrying.
    """
    from sova.adapters import external_reviews

    reviews = await fetch_pr_reviews(repo, pr_number, github_user=github_user)
    if reviews is None:
        return _unreadable("reviews", pr_number)
    try:
        threads = await external_reviews.fetch_review_threads(repo, pr_number, github_user=github_user)
    except OSError:  # gh could not be started or timed out (TimeoutError is an OSError)
        log.warning("review_threads.threads_fetch_failed", pr=pr_number, exc_info=True)
        threads = None
    if threads is None:
        return _unreadable("threads", pr_number)
    comments = await fetch_pr_comments(repo, pr_number, github_user=github_user)
    if comments is None:
        return _unreadable("comments", pr_number)
    sova_login = await resolve_sova_login(github_user)
    findings, retired = _collect(threads, reviews, comments, sova_login=sova_login, head_sha=head_sha)
    return ReviewSnapshot(
        findings=findings,
        threads={str(t["id"]): t for t in threads if t.get("id")},
        reviews=reviews,
        retired=retired,
        sova_login=sova_login,
        comments=comments,
        head_sha=head_sha or "",
    )


async def fetch_review_snapshot(
    repo: str, pr_number: int, *, github_user: str | None = None, head_sha: str | None = None
) -> ReviewSnapshot | None:
    """The complete snapshot (:func:`read_review_snapshot`), or None when any source could not be read in full."""
    snapshot = await read_review_snapshot(repo, pr_number, github_user=github_user, head_sha=head_sha)
    return snapshot if snapshot.complete else None


# ---------------------------------------------------------------------------
# The reviewer handoff, a supplement to GitHub
# ---------------------------------------------------------------------------


def handoff_ref(item: dict) -> str:
    """``handoff:<digest>`` of a handoff entry's file, line and wording: the same entry gives the same ref."""
    text = f"{item.get('file') or ''}:{item.get('line') or ''}\n{_words(str(item.get('description') or ''))}"
    return f"handoff:{hashlib.sha256(text.encode('utf-8')).hexdigest()[:12]}"


def _same_line(item: dict, finding: ReviewFinding) -> bool:
    """False only when the handoff entry and the GitHub finding both name a line and the lines differ."""
    line = item.get("line")
    if not isinstance(line, int) or isinstance(line, bool):
        return True
    shown = finding.line or finding.original_line
    return shown is None or shown == line


def _shown_on_github(item: dict, shown: list[ReviewFinding]) -> bool:
    """True when a GitHub finding carries the handoff entry's whole wording at its file and line (or it has no
    words). The same wording at another line of the file can be another defect, so both stay visible."""
    words = _words(str(item.get("description") or ""))
    if not words:
        return True
    path = str(item.get("file") or "")
    return any(
        f" {words} " in f" {_words(f.body)} " and (not path or f.path == path or path in f.body) and _same_line(item, f)
        for f in shown
    )


def handoff_finding(item: dict, ref: str) -> ReviewFinding:
    line = item.get("line")
    return ReviewFinding(
        ref=ref,
        kind="handoff",
        author="",
        author_is_bot=False,
        body=str(item.get("description") or ""),
        path=str(item.get("file") or ""),
        line=line if isinstance(line, int) and not isinstance(line, bool) else None,
    )


def merge_handoff(snapshot: ReviewSnapshot, items: Iterable[object]) -> list[ReviewFinding]:
    """Add the reviewer handoff's entries that GitHub does not show to ``snapshot.findings``; return them.

    The handoff supplements GitHub and never replaces or hides it: every GitHub finding stays. An entry GitHub
    shows (open, resolved or retired) is GitHub's to report, so a handoff never revives a claim a resolution or
    an earlier round closed. An entry GitHub never shows retires only once SOVA's own summary on another commit
    than ``snapshot.head_sha`` recorded its ref as verified (``sova-handled``), like a review-body claim: a
    declined, needs-input or unreached entry stays listed on every later read. With ``snapshot.head_sha``
    unknown no summary can be told for an earlier round's, so none retires an entry: a nonempty handoff never
    loses items to a guess. The same entry twice is one.
    """
    entries = [item for item in items if isinstance(item, dict)]
    if not entries or not snapshot.complete:
        return []
    handled = _handled_refs(snapshot.reviews, snapshot.head_sha, snapshot.sova_login) if snapshot.head_sha else set()
    shown = [
        *snapshot.findings,
        *snapshot.retired,
        *(_thread_finding(t, snapshot.sova_login) for t in snapshot.threads.values()),
    ]
    known = {f.ref for f in snapshot.findings} | {f.ref for f in snapshot.retired}
    added: list[ReviewFinding] = []
    for item in entries:
        ref = handoff_ref(item)
        if ref in known or _shown_on_github(item, shown):
            continue
        known.add(ref)
        if ref in handled:
            snapshot.retired.append(handoff_finding(item, ref))
        else:
            added.append(handoff_finding(item, ref))
            snapshot.handoff_items[ref] = item
    snapshot.findings.extend(added)
    return added


# ---------------------------------------------------------------------------
# Dispositions
# ---------------------------------------------------------------------------


class DispositionsError(ValueError):
    """The dispositions file is unreadable or malformed (a usage error, exit code 2)."""


@dataclass(frozen=True)
class Disposition:
    """The agent's verified decision on one finding, checked against ``checked_head``.

    ``reply`` is written to GitHub, on the thread and in the summary, so whoever builds one redacts its secrets first.
    """

    ref: str
    status: str
    checked_head: str
    evidence: str
    reply: str = ""

    @property
    def verified(self) -> bool:
        return self.status in VERIFIED_STATUSES


def _required_text(entry: dict, key: str, index: int) -> str:
    value = entry.get(key)
    if not isinstance(value, str) or not value.strip():
        raise DispositionsError(f"dispositions[{index}].{key} must be a non-empty string")
    return value.strip()


def _parse_disposition(entry: object, index: int) -> Disposition:
    """One entry of a dispositions file, its reply redacted. Raises :class:`DispositionsError` on any defect."""
    from sova.llm.egress import scan_and_redact

    if not isinstance(entry, dict):
        raise DispositionsError(f"dispositions[{index}] must be a JSON object")
    ref = _required_text(entry, "ref", index)
    status = _required_text(entry, "status", index)
    if status not in DISPOSITION_STATUSES:
        raise DispositionsError(
            f"dispositions[{index}].status {status!r} is not one of {', '.join(sorted(DISPOSITION_STATUSES))}"
        )
    head = _required_text(entry, "checked_head", index).lower()
    if not SHA_RE.fullmatch(head):
        raise DispositionsError(f"dispositions[{index}].checked_head {head!r} is not a commit SHA")
    reply = entry.get("reply", "")
    if not isinstance(reply, str):
        raise DispositionsError(f"dispositions[{index}].reply must be a string")
    evidence = _required_text(entry, "evidence", index)
    reply = scan_and_redact(reply.strip()).redacted_text
    disposition = Disposition(ref=ref, status=status, checked_head=head, evidence=evidence, reply=reply)
    if status == "needs_input" and not _has_question(disposition):
        raise DispositionsError(f"dispositions[{index}].reply must state the question for needs_input")
    return disposition


def parse_dispositions(data: object, *, pr_number: int) -> list[Disposition]:
    """Validate a parsed dispositions document strictly. Raises :class:`DispositionsError` on any defect.

    Each reply's secrets are redacted here, once for every public text made from it: a later filter over the finished
    body would miss a token whose underscores were escaped.
    """
    if not isinstance(data, dict):
        raise DispositionsError("the dispositions file must hold a JSON object")
    if data.get("pr") != pr_number or isinstance(data.get("pr"), bool):
        raise DispositionsError(f"the dispositions file is for PR {data.get('pr')!r}, not PR {pr_number}")
    entries = data.get("dispositions")
    if not isinstance(entries, list):
        raise DispositionsError("dispositions must be a JSON array")
    out: list[Disposition] = []
    seen: set[str] = set()
    for index, entry in enumerate(entries):
        disposition = _parse_disposition(entry, index)
        if disposition.ref in seen:
            raise DispositionsError(f"finding {disposition.ref} has more than one disposition")
        seen.add(disposition.ref)
        out.append(disposition)
    return out


def load_dispositions(path: Path, *, pr_number: int) -> list[Disposition]:
    """Read and validate a dispositions file. Raises :class:`DispositionsError` with a clear message."""
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise DispositionsError(f"cannot read dispositions file {path}: {exc}") from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise DispositionsError(f"dispositions file {path} is not valid JSON: {exc}") from exc
    return parse_dispositions(data, pr_number=pr_number)


def stale_dispositions(dispositions: Iterable[Disposition], head_sha: str) -> list[str]:
    """Refs whose decision was checked at another commit than the current remote head."""
    head = head_sha.lower()
    return [d.ref for d in dispositions if not head.startswith(d.checked_head)]


def _duplicate_chain(finding: ReviewFinding, by_ref: dict[str, ReviewFinding]) -> list[str]:
    """``finding``'s ref, then each earlier finding's down its ``duplicate_of`` chain (a cycle is cut short)."""
    chain = [finding.ref]
    current: ReviewFinding | None = finding
    while current is not None and current.duplicate_of and current.duplicate_of not in chain:
        chain.append(current.duplicate_of)
        current = by_ref.get(current.duplicate_of)
    return chain


def effective_dispositions(
    findings: Iterable[ReviewFinding],
    dispositions: Iterable[Disposition],
    pending: Collection[str] = (),
) -> dict[str, Disposition]:
    """Each finding's disposition: its own, else the nearest one down the chain of earlier findings it duplicates.

    The walk stops at the first ref in ``pending`` (a decision that no longer holds, or a finding set aside for
    assessment): that finding, and every one inheriting through it, has no disposition and stays open with that
    reason, so a duplicate whose own decision went stale never inherits its original's verified one.
    """
    findings = list(findings)
    by_ref = {d.ref: d for d in dispositions}
    by_finding = {f.ref: f for f in findings}
    out: dict[str, Disposition] = {}
    for finding in findings:
        for ref in _duplicate_chain(finding, by_finding):
            if ref in pending:
                break
            if ref in by_ref:
                out[finding.ref] = by_ref[ref]
                break
    return out


# ---------------------------------------------------------------------------
# Thread replies and resolution
# ---------------------------------------------------------------------------


def _short_text(text: str, limit: int = REPLY_MAX_CHARS) -> str:
    flat = " ".join(_DOUBLE_DASH_RE.sub(": ", _HTML_COMMENT_RE.sub("", text)).split())
    return flat if len(flat) <= limit else flat[: limit - 3].rstrip() + "..."


def declined_reason(text: str) -> str:
    """A declined decision's public reason, made inert (:func:`_excerpt`), or "" when it states none.

    The reason is written while reading untrusted review text, so a copied claim cannot ping anyone, link out or
    forge a SOVA marker in the thread reply or the summary row. Hidden markers, HTML comments and collapsed blocks
    are stripped first, so a reply made only of them (or of whitespace and punctuation) states no reason.
    """
    reason = _excerpt(text, REPLY_MAX_CHARS)
    return reason if re.search(r"[^\W_]", reason) else ""


def _has_declined_reason(disposition: Disposition) -> bool:
    """True for a declined decision that states a reason: only such a decline may close its finding."""
    return disposition.status == "declined" and bool(declined_reason(disposition.reply))


def _has_question(disposition: Disposition) -> bool:
    """True for a needs-input decision that states its question: only such a one is asked on its thread."""
    return disposition.status == "needs_input" and bool(re.search(r"[^\W_]", _question(disposition.reply)))


def _question(text: str) -> str:
    """A needs-input decision's question for its thread: whole, its line breaks kept, each line inert."""
    visible = _DETAILS_RE.sub("", _HTML_COMMENT_RE.sub("", text)).strip()
    if len(visible) > QUESTION_WRITE_MAX_CHARS:
        visible = visible[: QUESTION_WRITE_MAX_CHARS - 3].rstrip() + "..."
    lines = [_excerpt(line, QUESTION_WRITE_MAX_CHARS) for line in visible.splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines))


def inert_text(text: str) -> str:
    """:func:`_question` for a caller outside this module: a person's text, its line breaks kept, for a public write."""
    return _question(text)


def format_thread_reply(head_sha: str, *, status: str = "fixed", text: str = "") -> str:
    """The public reply for a verified or declined thread, or the question a needs-input decision asks on one.

    A declined reply opens with "Declined" and carries :data:`DECLINED_MARKER` instead of :data:`REPLY_MARKER`, so it
    is never read as evidence of a fix. Its reason is required: the caller writes no declined reply without one, and
    no question without its text. A question names no commit, so a later cycle can tell it asked the same one.
    The full evidence stays in the run record.
    """
    short = head_sha[:7]
    if status == "needs_input":
        return f"Needs a decision before this can be addressed:\n\n{_question(text)}\n\n{NEEDS_INPUT_MARKER}"
    if status == "declined":
        return f"Declined at `{short}`: {declined_reason(text)}\n\n{DECLINED_MARKER}"
    lead = f"Already fixed at `{short}`." if status == "already_fixed" else f"Addressed in `{short}`."
    note = _short_text(text)
    return f"{lead} {note}\n\n{REPLY_MARKER}" if note else f"{lead}\n\n{REPLY_MARKER}"


@dataclass
class ThreadWrite:
    """What happened to one thread: replied, resolved and unresolved are None when the write was not needed."""

    thread_id: str
    replied: bool | None = None
    resolved: bool | None = None
    # A thread GitHub still showed as resolved, opened again for the question asked on it.
    unresolved: bool | None = None
    # A declined thread SOVA resolved on this head before that someone has reopened since: left open, not written.
    reopened: bool = False

    @property
    def failed(self) -> bool:
        return self.replied is False or self.resolved is False or self.unresolved is False


async def reply_and_resolve(
    replies: Iterable[tuple[str, str] | tuple[str, str, str]],
    threads: dict[str, dict],
    *,
    head_sha: str | None = None,
    github_user: str | None = None,
    sova_login: str = "",
    settled: Collection[str] = (),
) -> list[ThreadWrite]:
    """Reply to and resolve each (thread id, reply body[, reply marker]) whose thread is still open.

    The marker (:data:`REPLY_MARKER` when omitted, or :data:`DECLINED_MARKER`) is the kind of reply the body is, stated
    by the caller rather than read back from the body, so a retry recognizes only an earlier reply of that kind. A
    question (:data:`NEEDS_INPUT_MARKER`) is posted and its thread left unresolved (:func:`_ask_on_thread`).

    A thread already resolved (unless its reviewer reopened it with a new claim, :func:`_reopened`), or absent,
    is skipped. A thread whose last comment already is a SOVA reply (by
    ``sova_login``) for ``head_sha`` gets only the resolution, unless it is a declined thread an earlier call
    already resolved on ``head_sha`` (``settled``): a person reopened it since, so it is left open
    (:attr:`ThreadWrite.reopened`) rather than closed again without a new decision. A failed reply leaves the
    thread open rather than closed with no explanation, and one thread's failure, even a raised one, never stops
    the rest or loses the record of what was already written.
    """
    out: list[ThreadWrite] = []
    for thread_id, body, *kind in replies:
        marker = kind[0] if kind else REPLY_MARKER
        write = ThreadWrite(thread_id)
        out.append(write)
        thread = threads.get(thread_id)
        # A thread its reviewer reopened with a new claim is open for SOVA, though GitHub still shows it resolved.
        if thread is None or not _is_open(thread, sova_login):
            log.info("review_threads.thread_not_open", thread_id=thread_id)
            continue
        if marker == NEEDS_INPUT_MARKER:
            await _ask_on_thread(write, thread, body, github_user=github_user, sova_login=sova_login)
            continue
        await _reply_and_resolve_one(
            write,
            thread,
            body,
            marker=marker,
            head_sha=head_sha,
            github_user=github_user,
            sova_login=sova_login,
            settled=thread_id in settled,
        )
    return out


async def _ask_on_thread(
    write: ThreadWrite, thread: dict, body: str, *, github_user: str | None, sova_login: str
) -> None:
    """Post a question on one open thread, unless SOVA's same question already is its last word. Never raises.

    The thread stays unresolved: only a person's answer settles it. One its reviewer reopened with a new claim is
    still resolved on GitHub, and with SOVA's question as the last word nothing would show it open, so it is
    unresolved first. In that order a failed write leaves the reviewer's claim last, which lists the thread again.
    """
    if thread.get("isResolved"):
        write.unresolved = await _unresolve(write.thread_id, github_user)
        if not write.unresolved:
            return
    last = str(_last_comment(thread).get("body") or "")
    if _is_sova_reply(thread, sova_login, NEEDS_INPUT_MARKER) and last.split() == body.split():
        log.info("review_threads.question_already_posted", thread_id=write.thread_id)
        return
    write.replied = await _reply_only(write.thread_id, body, github_user)


async def _unresolve(thread_id: str, github_user: str | None) -> bool:
    """Open one resolved thread again. Never raises."""
    from sova.adapters import external_reviews

    try:
        return bool(await external_reviews.unresolve_review_thread(thread_id, github_user=github_user))
    except Exception:  # noqa: BLE001 (any gh or network error fails only this thread; the rest go on)
        log.warning(_THREAD_WRITE_FAILED_EVENT, thread_id=thread_id, exc_info=True)
        return False


async def _reply_and_resolve_one(
    write: ThreadWrite,
    thread: dict,
    body: str,
    *,
    marker: str = REPLY_MARKER,
    head_sha: str | None,
    github_user: str | None,
    sova_login: str,
    settled: bool = False,
) -> None:
    """Reply to and resolve one open thread, recording each outcome on ``write``. Never raises.

    ``marker`` is the kind of reply ``body`` is: only an earlier SOVA reply of that kind on ``head_sha`` stands in
    for posting it again. ``settled`` says an earlier call on ``head_sha`` resolved this thread as declined: with
    that reply still its last word, the thread being open again means a person reopened it, not a failed resolve.
    """
    from sova.adapters import external_reviews

    thread_id = write.thread_id
    replying = True
    try:
        if thread_already_replied(thread, head_sha, sova_login=sova_login, marker=marker):
            if settled and marker == DECLINED_MARKER:
                log.info("review_threads.declined_thread_reopened", thread_id=thread_id)
                write.reopened = True
                return
            log.info("review_threads.reply_already_posted", thread_id=thread_id)
        else:
            write.replied = await external_reviews.reply_to_review_thread(thread_id, body, github_user=github_user)
            if not write.replied:
                return
        replying = False
        write.resolved = await external_reviews.resolve_review_thread(thread_id, github_user=github_user)
    except Exception:  # noqa: BLE001 (any gh or network or parse error fails only this thread; the rest go on)
        log.warning(_THREAD_WRITE_FAILED_EVENT, thread_id=thread_id, exc_info=True)
        if replying:
            write.replied = False
        else:
            write.resolved = False


# ---------------------------------------------------------------------------
# Address summary
# ---------------------------------------------------------------------------

SUMMARY_POSTED = "posted"
SUMMARY_ALREADY_POSTED = "already_posted"
SUMMARY_UPDATED = "updated"
SUMMARY_FAILED = "failed"


async def post_address_summary(
    adapter: TaskAdapter,
    pr_number: int,
    *,
    rows: list[dict],
    head_sha: str | None,
    round_ctx: RoundContext | None = None,
    ci_line: str | None = None,
    skip_if_on_head: bool = False,
    prior_reviews: Iterable[dict] | None = None,
    sova_login: str = "",
    handled_refs: Iterable[str] = (),
    notice: str = "",
    declined_closed: Iterable[str] = (),
) -> str:
    """Post the ``sova-addressed`` summary as a COMMENT review. Returns posted, already_posted or failed.

    The round is one more than the summaries SOVA's own login (``sova_login``) already posted on the PR; a marker
    anyone else pasted counts for nothing. With ``skip_if_on_head``, such a summary already anchored to
    ``head_sha`` means this head's summary is on the PR, so it is not posted again (one summary, and one counted
    round, per verified head); a failed lookup then fails too, since posting blind could post it twice. Without
    ``skip_if_on_head`` a failed lookup only costs the round number. ``prior_reviews`` are the REST reviews the
    caller already read in full. ``handled_refs`` are the review-body claims this summary verified. A post the
    egress filter blocked counts as failed. Never raises.

    ``round_ctx`` supplies ``pushed`` and ``docs_only`` (what the round's push carried, as in
    :func:`format_address_summary`) and ``cycle_id``, the pipeline cycle the summary belongs to; the default is a
    pushed round with no cycle. SOVA's summary already carrying ``cycle_id`` means this cycle's summary is on the PR
    (a retry or a resume whose earlier attempt posted it), so it is not posted again, and a failed lookup fails too.
    ``notice`` is a line stated above the rows (:func:`format_address_summary`),
    ``declined_closed`` the threads SOVA resolved as declined on ``head_sha``, and ``round_ctx.pass_lines`` the
    round's size in the marker.
    """
    round_ctx = round_ctx if round_ctx is not None else RoundContext()
    cycle_id = round_ctx.cycle_id
    round_no = 1
    try:
        if prior_reviews is None:
            prior_reviews = [
                {"user": {"login": r.reviewer}, "body": r.body or ""} for r in await adapter.get_pr_reviews(pr_number)
            ]
        bodies = [str(r.get("body") or "") for r in prior_reviews if _is_sova_summary(r, sova_login)]
        round_no += len(bodies)
        if skip_if_on_head and head_sha and any(_summary_matches(b, head_sha) for b in bodies):
            log.info("review_threads.summary_already_posted", pr=pr_number, head=head_sha[:7])
            return SUMMARY_ALREADY_POSTED
        if cycle_id and any(parse_cycle_id(b) == cycle_id for b in bodies):
            log.info("review_threads.cycle_summary_already_posted", pr=pr_number, cycle=cycle_id)
            return SUMMARY_ALREADY_POSTED
    except Exception:  # noqa: BLE001 (adapter raises AdapterError/ValueError too; handled by the dedup rule below)
        log.warning("review_threads.round_lookup_failed", pr=pr_number, exc_info=True)
        if (skip_if_on_head and head_sha) or cycle_id:
            return SUMMARY_FAILED

    body = format_address_summary(
        rows,
        head_sha=head_sha,
        round_no=round_no,
        pushed=round_ctx.pushed,
        ci_line=ci_line,
        docs_only=round_ctx.docs_only,
        handled_refs=handled_refs,
        cycle_id=cycle_id,
        notice=notice,
        declined_closed=declined_closed,
        pass_lines=round_ctx.pass_lines,
        pre_push=round_ctx.pre_push,
        answer_kept=round_ctx.answer_kept,
    )
    try:
        posted = await adapter.post_pr_review(pr_number, body=body, event="COMMENT", comments=[])
    except Exception:  # noqa: BLE001 (adapter raises AdapterError/ValueError too; the caller reports the failure)
        log.warning("review_threads.summary_post_failed", pr=pr_number, exc_info=True)
        return SUMMARY_FAILED
    if posted is False:
        log.warning("review_threads.summary_post_blocked", pr=pr_number)
        return SUMMARY_FAILED
    log.info("review_threads.summary_posted", pr=pr_number, rows=len(rows), round=round_no)
    return SUMMARY_POSTED


def _summary_matches(body: str, head_sha: str) -> bool:
    """True when *body* is an address round's summary of ``head_sha``. A pre-push review's never is: rewriting it as
    the PR's first round would drop the commit it reviewed and leave that round uncounted."""
    if is_pre_push_summary(body):
        return False
    marker = SOVA_ADDRESSED_MARKER_RE.search(body)
    return marker is not None and (marker.group(1) or "").lower() == head_sha.lower()


async def _update_summary(repo: str, pr_number: int, review_id: int, body: str, github_user: str | None) -> str:
    """Rewrite the body of SOVA's own summary review, egress-filtered like every post. Returns updated or failed.

    Never raises: a blocked or failed update is reported as failed, and the caller's rerun retries it.
    """
    from sova.adapters.base import _get_egress_mode
    from sova.llm.egress import filter_egress
    from sova.utils.gh import resolve_gh_env

    try:
        filtered = filter_egress(body, mode=_get_egress_mode(), destination="update_pr_review.body")
        if filtered is None:
            log.warning("review_threads.summary_update_blocked", pr=pr_number)
            return SUMMARY_FAILED
        result = await run(
            "gh",
            "api",
            "-X",
            "PUT",
            f"repos/{repo}/pulls/{pr_number}/reviews/{review_id}",
            "-f",
            f"body={filtered}",
            env=await resolve_gh_env(github_user),
            timeout=30,
        )
    except Exception:  # noqa: BLE001 (a gh or environment or config error fails only the update; a rerun retries it)
        log.warning("review_threads.summary_update_failed", pr=pr_number, exc_info=True)
        return SUMMARY_FAILED
    if not result.success:
        log.warning("review_threads.summary_update_failed", pr=pr_number, stderr=result.stderr[:200])
        return SUMMARY_FAILED
    log.info("review_threads.summary_updated", pr=pr_number, review_id=review_id)
    return SUMMARY_UPDATED


# ---------------------------------------------------------------------------
# The pipeline's per-finding decisions
# ---------------------------------------------------------------------------


def claim_fingerprint(finding: ReviewFinding) -> str:
    """A short digest of a claim's file and wording: a material edit to the claim changes it.

    The line is left out, since a push that edits lines above a thread moves it without changing what it claims,
    and so is formatting: only the claim's words count. The reviewer's follow-up has its own digest
    (:func:`followup_fingerprint`).
    """
    return hashlib.sha256(f"{finding.path}\n{_words(finding.body)}".encode()).hexdigest()[:16]


def followup_fingerprint(finding: ReviewFinding) -> str:
    """A short digest of a thread's follow-up, or "" when there is none.

    A thread read from GitHub carries the digest of its last comment by anyone but SOVA (``followup_digest``,
    :func:`_last_word_digest`), so a pushback hidden behind a later comment, or one from another participant,
    still changes it. A finding built without one falls back to its own-reviewer ``reply``, where a follow-up that
    only thanks or confirms (:func:`_is_acknowledgement`) counts as none. It is kept apart from
    :func:`claim_fingerprint` because SOVA's own reply, once posted, hides the follow-up it answered (a thread lists
    only its first and last comment): a missing follow-up is never read as a change.
    """
    if finding.followup_digest:
        return finding.followup_digest
    reply = finding.reply
    if not reply or _is_acknowledgement(reply):
        return ""
    return hashlib.sha256(_words(reply).encode()).hexdigest()[:16]


# Evidence for a verified decision names an artifact: a file (a name with a known extension, optionally in a
# directory and with ``:line``), a path under a known top-level directory, a test id (``::test`` or ``test_...``)
# or a commit SHA (hex with a digit and a letter). Prose such as "and/or" or "fine.Done" names none.
_EVIDENCE_EXTENSIONS = "py|md|js|mjs|ts|tsx|jsx|json|toml|ya?ml|sh|html?|css|txt|cfg|ini|sql|j2|lock|rst|csv|xml|svg"
_EVIDENCE_DIRECTORIES = (
    "sova|tests|docs|invariants|knowledge|templates|deploy|assets|plugins|\\.claude|\\.github|\\.agents"
)
_EVIDENCE_FILE = (
    rf"(?<![\w/.-])(?:~?/)?(?:[\w.-]+/)*[\w-]+\.(?:{_EVIDENCE_EXTENSIONS})(?![A-Za-z0-9_])"
    rf"|(?<![\w/.-])(?:{_EVIDENCE_DIRECTORIES})/[\w./-]+"
)
_EVIDENCE_FILE_RE = re.compile(_EVIDENCE_FILE)
_EVIDENCE_ARTIFACT_RE = re.compile(
    rf"{_EVIDENCE_FILE}|::\w+|\btest_\w+|\b(?=[0-9a-f]*[a-f])(?=[0-9a-f]*\d)[0-9a-f]{{7,40}}\b"
)


def evidence_names_artifact(evidence: str) -> bool:
    """True when ``evidence`` names a concrete artifact a verified decision can rest on: a file, test or commit."""
    return bool(_EVIDENCE_ARTIFACT_RE.search(evidence or ""))


def _without_test_ids(evidence: str) -> str:
    """``evidence`` minus its pytest ids: an id names a test, not the file the fix changed."""
    return " ".join(word for word in re.split(r"[\s`]+", evidence) if "::" not in word)


def _evidence_files(evidence: str) -> frozenset[str]:
    """The file and directory paths ``evidence`` names, as written (a call such as ``resp.json()`` names none)."""
    text = evidence or ""
    return frozenset(
        m.group(0).removeprefix("./").rstrip("./")
        for m in _EVIDENCE_FILE_RE.finditer(text)
        if not text.startswith("(", m.end())
    )


def _is_cited(path: str, cited: frozenset[str]) -> bool:
    """True when a cited path is ``path``, its trailing part, a directory holding it or an absolute spelling of it."""
    return any(
        path == name
        or path.endswith(f"/{name}")
        or path.startswith(f"{name}/")
        or (name.startswith(("/", "~/")) and name.endswith(f"/{path}"))
        for name in cited
    )


def claim_pending_reason(
    finding: ReviewFinding,
    *,
    status: str,
    evidence: str,
    fingerprint: str,
    followup: str,
    cycle_files: frozenset[str] | None = None,
) -> str:
    """Why a decision on ``finding`` cannot be applied against this read (it stays open), or "" when it holds.

    The one rule both routes share (the pipeline's :func:`verify_decisions` and ``sova finish-address``): a
    verified decision must cite a file, test or commit (:func:`evidence_names_artifact`), a ``fixed`` decision whose
    evidence names a file outside a test id must name one the cycle changed (``cycle_files``, deleted files
    included; None when that could not be read, which skips the rule), a decision with no claim
    fingerprint is never applied, and a claim edited since (:func:`claim_fingerprint`) or a thread followed up
    since (:func:`followup_fingerprint`) is re-assessed.
    """
    if status in VERIFIED_STATUSES and not evidence_names_artifact(evidence):
        return "the decision cites no file, test or commit as evidence: re-assess"
    if (
        status == "fixed"
        and cycle_files is not None
        and _evidence_files(_without_test_ids(evidence or ""))
        and not any(_is_cited(path, _evidence_files(evidence)) for path in cycle_files)
    ):
        return "the cited file did not change in this cycle: re-assess"
    if not fingerprint:
        return "the decision carries no claim fingerprint: re-assess"
    if claim_fingerprint(finding) != fingerprint:
        return "the claim changed after the decision: re-assess"
    current = followup_fingerprint(finding)
    if current and current != followup:
        return "the reviewer replied after the decision: re-assess"
    return ""


def listed_fingerprints(findings: Iterable[ReviewFinding]) -> dict[str, dict]:
    """Each finding's claim and follow-up fingerprints, as ``sova finish-address --list`` records them."""
    return {f.ref: {"fingerprint": claim_fingerprint(f), "followup": followup_fingerprint(f)} for f in findings}


def check_listed_claims(
    dispositions: Iterable[Disposition],
    snapshot: ReviewSnapshot,
    listed: dict[str, dict],
    cycle_files: frozenset[str] | None = None,
) -> tuple[list[Disposition], dict[str, str]]:
    """``sova finish-address``'s dispositions still valid against this read, and why each other one is pending.

    ``listed`` holds each ref's fingerprints as the agent's last ``--list`` showed them (what it decided on): a
    disposition whose ref that listing did not name, whose claim was edited or whose thread was followed up since,
    or whose verified status cites no artifact, stays open (:func:`claim_pending_reason`), as in the pipeline.
    A ref the read does not know is left to :func:`unknown_refs`.
    """
    known = _known_claims(snapshot)
    valid: list[Disposition] = []
    pending: dict[str, str] = {}
    for d in dispositions:
        finding = known.get(d.ref)
        entry = listed.get(d.ref)
        if finding is None:
            valid.append(d)
            continue
        if not isinstance(entry, dict):
            pending[d.ref] = "the finding was not in the last --list output: list again and re-assess"
            continue
        why = claim_pending_reason(
            finding,
            status=d.status,
            evidence=d.evidence,
            fingerprint=str(entry.get("fingerprint") or ""),
            followup=str(entry.get("followup") or ""),
            cycle_files=cycle_files,
        )
        if why:
            pending[d.ref] = why
        else:
            valid.append(d)
    return valid, pending


def _known_claims(snapshot: ReviewSnapshot) -> dict[str, ReviewFinding]:
    """Every ref a decision may name, open or closed, with the finding behind it as the fresh read shows it."""
    known: dict[str, ReviewFinding] = {
        f"{_THREAD_REF_PREFIX}{thread_id}": _thread_finding(thread, snapshot.sova_login)
        for thread_id, thread in snapshot.threads.items()
        if thread_id
    }
    known.update({f.ref: f for f in snapshot.retired})
    known.update({f.ref: f for f in snapshot.findings})
    return known


def _head_pending_reason(head_sha: str, local_head: str | None, local_tree: str | None) -> str:
    """Why no decision can hold against this head, or "" when the checked-out head is the PR's head."""
    if not local_head or not local_tree:
        return "the local head could not be read: re-assess"
    if local_head.lower() != head_sha.lower():
        return f"the PR head moved to {head_sha[:7]} after the decision: re-assess"
    return ""


_DECISION_MALFORMED_EVENT = "review_threads.decision_malformed"


def _malformed_decision_reason(d: dict) -> str:
    """Why a recorded decision is malformed (an unknown status, no checked tree, no fingerprint), or "" if not.

    A malformed record is a contract break rather than a routine re-assessment, so it is logged as a warning.
    """
    ref = str(d["ref"])
    status = d.get("status")
    if status not in DISPOSITION_STATUSES:
        log.warning(_DECISION_MALFORMED_EVENT, ref=ref, problem="status", status=str(status)[:40])
        return "the recorded decision has no valid status: re-assess"
    if not str(d.get("checked_tree") or ""):
        log.warning(_DECISION_MALFORMED_EVENT, ref=ref, problem="checked_tree")
        return "no checked commit was recorded for the decision: re-assess"
    if not str(d.get("fingerprint") or ""):
        # Logged here as a contract break; claim_pending_reason() states the reason.
        log.warning(_DECISION_MALFORMED_EVENT, ref=ref, problem="fingerprint")
    return ""


@dataclass(frozen=True)
class TreeDrift:
    """How the tree being pushed differs from the tree a decision was checked at.

    ``later`` is the paths a later step of the cycle (a commit hook, an autofix, a pre-push fix) changed after the
    decision was checked. ``fix`` is the paths the cycle's own change touched before that (from the cycle's base
    head to the checked tree), or None when the base head is unknown.
    """

    later: frozenset[str]
    fix: frozenset[str] | None = None


def _names_path(text: str, path: str) -> bool:
    """True when ``text`` names ``path``, its file name, or one of its parent directories written as a directory.

    A directory counts only when written on its own (``sova/adapters/``), not as the start of a longer path, so a
    claim naming ``sova/runs/db.py`` does not name every changed file under ``sova/``. A file name alone matches a
    file of that name in any directory, which can only keep a decision open, never close one.
    """
    parts = path.split("/")
    names = [path, parts[-1]]
    names += ["/".join(parts[:i]) + "/" for i in range(1, len(parts))]
    return any(re.search(rf"(?<![\w.-]){re.escape(name)}(?![\w-])", text) for name in names if name.strip("/"))


def _drift_spares(d: dict, finding: ReviewFinding, drift: TreeDrift | None) -> bool:
    """True when the code a later step changed cannot bear on this decision, so the decision still holds.

    The decision rests on the finding's own file and on every changed path its claim, evidence or reason names; a
    ``fixed`` decision also rests on every file the cycle's fix changed. It holds only when none of those is among
    the paths the later step changed. A verified decision with no file to rest on (no finding path, and evidence
    naming no file) never holds, nor does any decision when the changed paths, or a fix's own files, are unknown.
    """
    if drift is None or not drift.later:
        return False
    status = str(d.get("status"))
    evidence = str(d.get("evidence") or "")
    if finding.path and finding.path in drift.later:
        return False
    text = " ".join((finding.body, evidence, str(d.get("reply") or "")))
    if any(_names_path(text, path) for path in drift.later):
        return False
    if status == "fixed" and (drift.fix is None or drift.fix & drift.later):
        return False
    return not (status in VERIFIED_STATUSES and not finding.path and not _EVIDENCE_FILE_RE.search(evidence))


def _decision_pending_reason(
    d: dict,
    finding: ReviewFinding,
    *,
    local_tree: str,
    pushed: bool,
    tree_changes: dict[str, str] | None = None,
    tree_drift: dict[str, TreeDrift] | None = None,
    cycle_files: frozenset[str] | None = None,
) -> str:
    """Why one recorded decision cannot be applied now (it stays open for re-assessment), or "" when it holds.

    A malformed record (:func:`_malformed_decision_reason`) is logged as a warning; it still never closes anything.
    ``tree_changes`` maps a tree a later step produced to that step's name, so a decision a commit hook, an autofix
    or a pre-push fix invalidated says which step changed the code. ``tree_drift`` maps a checked tree to what that
    later step changed (:class:`TreeDrift`): a decision whose files it left alone still holds (:func:`_drift_spares`).
    """
    malformed = _malformed_decision_reason(d)
    if malformed:
        return malformed
    status = str(d.get("status"))
    checked_tree = str(d.get("checked_tree") or "")
    if checked_tree != local_tree and _drift_spares(d, finding, (tree_drift or {}).get(checked_tree)):
        log.info("review_threads.decision_kept_after_tree_change", ref=str(d["ref"]), status=status)
    elif checked_tree != local_tree:
        checked = str(d.get("checked_head") or "")[:7] or "an earlier commit"
        changed_by = (tree_changes or {}).get(local_tree)
        if changed_by:
            return f"the {changed_by} step changed the code after the decision was checked at {checked}: re-assess"
        return f"the code changed after the decision was checked at {checked}: re-assess"
    why = claim_pending_reason(
        finding,
        status=status,
        evidence=str(d.get("evidence") or ""),
        fingerprint=str(d.get("fingerprint") or ""),
        followup=str(d.get("followup") or ""),
        cycle_files=cycle_files,
    )
    if why:
        return why
    if status == "fixed" and not pushed:
        return UNPUSHED_FIX_REASON
    return ""


def verify_decisions(
    decisions: Iterable[dict],
    snapshot: ReviewSnapshot,
    *,
    head_sha: str,
    local_head: str | None,
    local_tree: str | None,
    pushed: bool,
    tree_changes: dict[str, str] | None = None,
    tree_drift: dict[str, TreeDrift] | None = None,
    cycle_files: frozenset[str] | None = None,
) -> tuple[list[Disposition], dict[str, str]]:
    """The recorded decisions still valid against a fresh read, and why each of the others is pending.

    A decision holds only while the checked-out commit is the PR's head (``head_sha``, read fresh) and its tree is
    the one the agent checked (the decision's ``checked_tree``): a force-push, a person's push, or a later step
    that changed the code (a hook fix, an autofix) since the decision invalidates it, and an unreadable local head
    invalidates every decision. A claim whose fingerprint (:func:`claim_fingerprint`) changed was edited after it
    was assessed, a thread whose reviewer followed up since (:func:`followup_fingerprint`) was answered after it,
    and ``fixed`` with no change pushed is no fix: all stay open for re-assessment, as does a malformed record
    (:func:`_decision_pending_reason`, which names the step that changed the code when ``tree_changes`` records
    it). A later step's change invalidates only the decisions whose files it touched: ``tree_drift`` lists what it
    changed per checked tree, and without an entry every decision on another tree is invalidated. A decision
    naming a ref the fresh read no longer knows is dropped. ``cycle_files`` are the files the cycle changed
    (:func:`claim_pending_reason`). Never raises.
    """
    decisions = [d for d in decisions if isinstance(d, dict) and d.get("ref")]
    reason = _head_pending_reason(head_sha, local_head, local_tree)
    if reason:
        return [], {str(d["ref"]): reason for d in decisions}
    known = _known_claims(snapshot)
    valid: list[Disposition] = []
    pending: dict[str, str] = {}
    for d in decisions:
        ref = str(d["ref"])
        finding = known.get(ref)
        if finding is None:
            log.info("review_threads.decision_ref_gone", ref=ref)
            continue
        why = _decision_pending_reason(
            d,
            finding,
            local_tree=str(local_tree),
            pushed=pushed,
            tree_changes=tree_changes,
            tree_drift=tree_drift,
            cycle_files=cycle_files,
        )
        if why:
            pending[ref] = why
            continue
        valid.append(
            Disposition(
                ref=ref,
                status=str(d["status"]),
                checked_head=head_sha.lower(),
                evidence=str(d.get("evidence") or ""),
                reply=str(d.get("reply") or ""),
            )
        )
    return valid, pending


def head_summary_handled_refs(reviews: Iterable[dict], head_sha: str, sova_login: str) -> set[str]:
    """The claim refs SOVA's newest summary on ``head_sha`` recorded as verified at that commit.

    The pipeline's dismissal gate reads them for the summary-only claims a decision verified, since a claim of a
    still-active review never retires and its verification lives only in that summary's ``sova-handled`` marker.
    Several summaries can name one head (each cycle that pushed nothing posts its own round), and only the newest
    (by ``submitted_at``, then list order) counts: a claim an earlier cycle verified but a later one declined or
    left pending is not verified.
    """
    ours = [
        (str(review.get("submitted_at") or ""), index, str(review.get("body") or ""))
        for index, review in enumerate(reviews)
        if _is_sova_summary(review, sova_login) and _summary_matches(str(review.get("body") or ""), head_sha)
    ]
    if not ours:
        return set()
    return parse_handled_refs(max(ours)[2])


def head_declined_closed(reviews: Iterable[dict], head_sha: str, sova_login: str) -> set[str]:
    """The threads SOVA's own summaries on ``head_sha`` record as answered as declined and resolved at that commit.

    GitHub's thread state cannot tell a declined thread whose resolve failed from one a person reopened since:
    both are unresolved with SOVA's declined reply as their last word. A thread named here was resolved, so it is
    the second (:func:`reply_and_resolve`'s ``settled``).
    """
    closed: set[str] = set()
    for review in reviews:
        body = str(review.get("body") or "")
        if _is_sova_summary(review, sova_login) and _summary_matches(body, head_sha):
            closed |= parse_declined_closed(body)
    return closed


# ---------------------------------------------------------------------------
# Bot-review dismissal
# ---------------------------------------------------------------------------

DISMISS_MESSAGE = "Findings verified as fixed at the current head with passing CI. See the Address Review summary."


@dataclass
class DismissOutcome:
    dismissed: list[int] = field(default_factory=list)
    kept: list[dict] = field(default_factory=list)
    failed: list[int] = field(default_factory=list)


@dataclass(frozen=True)
class DismissalRequest:
    """The bot reviews an operator authorized dismissing (``allow``), and what must hold for it.

    ``still_passing`` and ``still_head`` are asked after the call's writes, right before the dismissal, since the
    checks the base asks for and the PR's head can both change meanwhile.
    """

    allow: Collection[int]
    ci_passing: bool
    still_head: Callable[[], Awaitable[bool]] | None = None
    still_passing: Callable[[], Awaitable[bool]] | None = None


def dismissal_blockers(review_id: int, findings: Iterable[ReviewFinding], verified_refs: set[str]) -> list[str]:
    """Refs of the review's open findings that lack a verified disposition (each keeps the review active)."""
    return [f.ref for f in findings if f.review_id == review_id and f.ref not in verified_refs]


def resolved_thread_evidence(threads: Iterable[dict], sova_login: str) -> tuple[list[ReviewFinding], set[str]]:
    """The resolved threads as findings, and the refs of those whose resolution counts as verified.

    A resolved thread still belongs to its review, and only a SOVA reply (by ``sova_login``) or the reviewer's
    own resolution verifies it. A thread someone else closed keeps the review.
    """
    findings: list[ReviewFinding] = []
    verified: set[str] = set()
    for thread in threads:
        if not thread.get("id") or _is_open(thread, sova_login):
            continue
        finding = _thread_finding(thread, sova_login)
        findings.append(finding)
        if _resolved_by_sova_or_reviewer(thread, sova_login):
            verified.add(finding.ref)
    return findings, verified


def verified_for_dismissal(
    findings: Iterable[ReviewFinding],
    resolved: Iterable[ReviewFinding],
    verified: Collection[str],
    *,
    blocked: Collection[str] = (),
    unverified: Collection[str] = (),
) -> set[str]:
    """The refs that count as verified for dismissal, with each summary entry following the finding it restates.

    A summary entry that repeats another finding (``duplicate_of``) or restates one inline thread, open or
    resolved (:func:`_restated_thread`, Platex's summary of its inline items), is verified exactly when that
    finding is, and is blocked with it. ``blocked`` refs (a failed reply or resolve, a thread still open) never
    count, nor does an entry restating one, even from another review; an entry's own declined or needs-input
    decision (``unverified``) is never lifted by its thread.
    """
    findings = list(findings)
    blocked_refs = set(blocked)
    held = set(unverified)
    out = set(verified) - blocked_refs
    threads = [*(f for f in findings if f.kind == "thread"), *resolved]
    for finding in findings:
        if finding.kind != "summary":
            continue
        target = finding.duplicate_of or _restated_thread(finding, threads)
        if not target:
            continue
        if target in blocked_refs:
            blocked_refs.add(finding.ref)
            out.discard(finding.ref)
        elif target in out and finding.ref not in held:
            out.add(finding.ref)
        else:
            out.discard(finding.ref)
    return out


def _hold_reason(review: dict, findings: list[ReviewFinding], verified_refs: set[str], ci_passing: bool) -> dict | None:
    """Why an authorized CHANGES_REQUESTED review stays active, or None when it may be dismissed."""
    review_id = review["id"]
    if (review.get("user") or {}).get("type") != "Bot":
        return {"review_id": review_id, "reason": "human review: left to its author"}
    if not ci_passing:
        return {"review_id": review_id, "reason": "CI is not passing on the verified head"}
    blockers = dismissal_blockers(review_id, findings, verified_refs)
    if blockers:
        return {"review_id": review_id, "reason": "unverified findings", "refs": blockers}
    return None


async def dismiss_bot_reviews(
    repo: str,
    pr_number: int,
    *,
    reviews: list[dict],
    findings: list[ReviewFinding],
    verified_refs: set[str],
    ci_passing: bool,
    authorized: Callable[[int], bool],
    github_user: str | None = None,
    message: str = DISMISS_MESSAGE,
) -> DismissOutcome:
    """Dismiss each authorized bot CHANGES_REQUESTED review whose every finding is verified, on passing CI.

    A human review is never dismissed, whatever was authorized. A review stays active while CI is not passing
    on the verified head or while any of its findings is declined, pending or unverified. ``message`` is the
    dismissal text GitHub shows under the review.
    """
    from sova.utils.gh import resolve_gh_env

    outcome = DismissOutcome()
    env = None
    for review in reviews:
        review_id = review.get("id")
        if review.get("state") != "CHANGES_REQUESTED" or not isinstance(review_id, int) or not authorized(review_id):
            continue
        hold = _hold_reason(review, findings, verified_refs, ci_passing)
        if hold is not None:
            outcome.kept.append(hold)
            continue
        try:
            if env is None:
                env = await resolve_gh_env(github_user)
            result = await run(
                "gh",
                "api",
                "-X",
                "PUT",
                f"repos/{repo}/pulls/{pr_number}/reviews/{review_id}/dismissals",
                "-f",
                f"message={message}",
                env=env,
                timeout=15,
            )
        except Exception:  # noqa: BLE001 (a raised gh or environment error fails only this review and never the whole call)
            log.warning("review_threads.dismiss_failed", review_id=review_id, exc_info=True)
            outcome.failed.append(review_id)
            continue
        if result.success:
            outcome.dismissed.append(review_id)
            login = (review.get("user") or {}).get("login")
            log.info("review_threads.review_dismissed", review_id=review_id, user=login)
        else:
            outcome.failed.append(review_id)
            log.warning("review_threads.dismiss_failed", review_id=review_id, stderr=result.stderr[:200])
    return outcome


# ---------------------------------------------------------------------------
# Applying a dispositions file (sova finish-address phase 1)
# ---------------------------------------------------------------------------

_ACTIONS = {
    "fixed": "Fixed in {short}.",
    "already_fixed": "Already fixed at {short}.",
    "declined": "Declined (open)",
    "needs_input": QUESTION_LABEL,
}

# A declined thread SOVA answered with its reason and resolved (or a claim restating one): still declined, never
# fixed. Kept apart from ``_ACTIONS``, which maps disposition statuses only.
_DECLINED_CLOSED_ACTION = "Declined"
# A declined or needs-input decision on a thread someone else already resolved: still remaining work, but the row
# must not call a resolved thread open.
_RESOLVED_THREAD_ACTIONS = {
    "declined": "Declined (thread already resolved)",
    "needs_input": RESOLVED_QUESTION_LABEL,
}


# Why a finding stays open, as each ``FinishOutcome.remaining`` item's ``kind``: a deliberate decision, a decision
# that no longer holds, a finding set aside for an operator's assessment, no decision at all, or a failed write.
OPEN_KINDS = ("declined", "needs_input", "pending", "needs_assessment", "unprocessed", "write_failed")
# The kinds only the operator can move on: a question the agent asked, and a finding it may not act on by itself.
_WAITING_KINDS = frozenset({"needs_input", "needs_assessment"})


@dataclass(frozen=True)
class RoundContext:
    """How one ``apply_dispositions()`` call's summary relates to the PR's address rounds.

    ``amend_round`` (a rerun on the new head a CI fix pushed) moves the round's summary to this head, and
    ``new_round`` (a cycle that pushed nothing) posts a new round even on a head an earlier summary names.
    ``cycle_id`` names the pipeline cycle: SOVA's summary carrying it is this cycle's, rewritten rather than posted
    again however the call was retried or resumed. ``pushed`` and ``docs_only`` state what the round's push
    carried, and ``pending`` says why a finding with no valid decision is open (``assessment`` names the pending
    refs set aside for an operator, as against a decision that no longer holds). ``reply_on_closed=False`` writes
    nothing to a thread that is already resolved (the pipeline's rule: a thread a person resolved is recorded as
    already resolved, never replied to). The defaults are a ``sova finish-address`` call's.
    """

    amend_round: bool = False
    new_round: bool = False
    cycle_id: str = ""
    pushed: bool = True
    docs_only: bool = False
    pending: dict[str, str] = field(default_factory=dict)
    assessment: frozenset[str] = frozenset()
    reply_on_closed: bool = True
    # Lines the round changed in the PR's own patch, stated in the summary's marker; None when not read.
    pass_lines: int | None = None
    # The run and the reviewed commit of the review made before the PR existed, for its summary alone.
    pre_push: tuple[int, str] | None = None
    # A finding was declined as the operator's answer asked (``ANSWER_KEPT_MARKER``).
    answer_kept: bool = False


@dataclass
class FinishOutcome:
    """What a ``sova finish-address`` call did: handled findings, remaining work, failed writes.

    ``waiting`` names the findings left for the operator, one per summary row its ``sova-waiting`` marker lists.
    """

    head: str
    ci: dict
    handled: list[dict] = field(default_factory=list)
    remaining: list[dict] = field(default_factory=list)
    failed: list[dict] = field(default_factory=list)
    summary: str = ""
    dismissed: list[int] = field(default_factory=list)
    kept_reviews: list[dict] = field(default_factory=list)
    waiting: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.failed and self.summary != SUMMARY_FAILED

    def to_dict(self) -> dict:
        return {**asdict(self), "ok": self.ok}

    def record_dismissals(self, result: DismissOutcome) -> None:
        self.dismissed = result.dismissed
        self.kept_reviews = result.kept
        for review_id in result.failed:
            self.failed.append({"ref": f"review:{review_id}", "action": "dismiss", "error": "dismiss failed"})


def unknown_refs(dispositions: Iterable[Disposition], snapshot: ReviewSnapshot) -> list[str]:
    """Refs that name no open finding, no retired claim and no known thread on the PR."""
    known = (
        {f.ref for f in snapshot.findings}
        | {f.ref for f in snapshot.retired}
        | {f"{_THREAD_REF_PREFIX}{t}" for t in snapshot.threads}
    )
    return [d.ref for d in dispositions if d.ref not in known]


def _excerpt(text: str, limit: int = _ROW_EXCERPT_CHARS) -> str:
    """A short, inert excerpt of untrusted text for SOVA's public summary.

    Hidden markers and collapsed blocks are dropped, markdown that could link, embed or format is escaped,
    ``<`` and ``>`` become entities (no raw HTML), and an @mention is broken so republishing it pings nobody.
    """
    flat = _short_text(_DETAILS_RE.sub("", text), limit)
    flat = _MARKDOWN_ACTIVE_RE.sub(r"\\\1", flat.replace("<", "&lt;").replace(">", "&gt;"))
    return flat.replace("@", "@\u200b")


def inert_excerpt(text: str, limit: int = _ROW_EXCERPT_CHARS) -> str:
    """:func:`_excerpt` for a caller outside this module: untrusted-influenced text made inert for a public write."""
    return _excerpt(text, limit)


def _row(finding: ReviewFinding, action: str) -> dict:
    who = f"{_excerpt(finding.author, 40)}: " if finding.author else ""
    return {
        # Reviewer text and file names are untrusted: no marker, mention, link or markup rides into SOVA's summary.
        "file": _HTML_COMMENT_RE.sub("", finding.path).replace("`", "'"),
        "line": finding.line or finding.original_line,
        "description": who + _excerpt(finding.body),
        "action": action,
    }


def _writes_thread(disposition: Disposition | None) -> bool:
    """True for a decision that writes to its open thread: verified, declined with a reason, or asking a question."""
    if disposition is None:
        return False
    return disposition.verified or _has_declined_reason(disposition) or _has_question(disposition)


def _thread_replies(
    findings: Iterable[ReviewFinding], effective: dict[str, Disposition], head_sha: str
) -> list[tuple[str, str, str]]:
    """(thread id, reply body, reply marker) for each open thread verified, declined with a reason, or asked about.

    A declined decision with no reason, a needs-input one with no question and a finding with no valid decision write
    nothing. The marker comes from the decision's status, never from the body text.
    """
    markers = {"declined": DECLINED_MARKER, "needs_input": NEEDS_INPUT_MARKER}
    replies: list[tuple[str, str, str]] = []
    for finding in findings:
        disposition = effective.get(finding.ref)
        if finding.kind == "thread" and disposition is not None and _writes_thread(disposition):
            body = format_thread_reply(head_sha, status=disposition.status, text=disposition.reply)
            replies.append((finding.thread_id, body, markers.get(disposition.status, REPLY_MARKER)))
    return replies


def _record_finding(
    outcome: FinishOutcome,
    finding: ReviewFinding,
    disposition: Disposition | None,
    write: ThreadWrite | None,
    pending: str = "",
    pending_kind: str = "pending",
    declined_closed: bool = False,
) -> str:
    """Record one finding as handled, remaining or failed in ``outcome``; return its summary action.

    A finding with no disposition is open: ``pending`` says why (a stale decision, an author not trusted) and
    ``pending_kind`` which of those it is, and with none it is unprocessed work. Each remaining item carries its
    ``kind`` (one of :data:`OPEN_KINDS`), so no caller reads it back from the wording of its reason.
    ``declined_closed`` marks a declined finding whose thread SOVA answered and resolved (or a summary entry
    restating it): it is handled as declined, never as fixed.
    """
    if disposition is None:
        return _record_undecided(outcome, finding, pending, pending_kind)
    if write is not None and write.reopened:
        return _record_reopened(outcome, finding)
    if write is not None and write.failed:
        return _record_write_failed(outcome, finding, write)
    if declined_closed and _has_declined_reason(disposition):
        written = write is not None and finding.kind == "thread"
        return _record_declined_closed(
            outcome,
            finding.ref,
            disposition,
            replied=bool(written and write.replied),
            resolved=bool(written and write.resolved),
        )
    if disposition.verified:
        return _record_verified(outcome, finding.ref, disposition, write)
    return _record_open_decision(outcome, finding.ref, disposition, url=finding.url)


def _record_undecided(outcome: FinishOutcome, finding: ReviewFinding, pending: str, pending_kind: str) -> str:
    """Record a finding with no disposition as open work: pending (with its reason) or unprocessed."""
    kind = pending_kind if pending else "unprocessed"
    outcome.remaining.append({"ref": finding.ref, "kind": kind, "reason": pending or "unprocessed", "url": finding.url})
    return f"Open: {pending.rstrip('.')}." if pending else "Open: not processed yet."


def _record_reopened(outcome: FinishOutcome, finding: ReviewFinding) -> str:
    """Record a declined thread a person reopened after SOVA resolved it as pending: its decline needs re-assessing."""
    reason = "reopened after SOVA declined and resolved it: re-assess"
    outcome.remaining.append({"ref": finding.ref, "kind": "pending", "reason": reason, "url": finding.url})
    return "Open: reopened after SOVA declined it."


def _record_write_failed(outcome: FinishOutcome, finding: ReviewFinding, write: ThreadWrite) -> str:
    """Record a finding whose reply, resolve or unresolve failed as failed and remaining; return its summary action."""
    if write.unresolved is False:
        step = "unresolve"
    elif write.replied is False:
        step = "reply"
    else:
        step = "resolve"
    outcome.failed.append({"ref": finding.ref, "action": step, "error": f"{step} failed"})
    outcome.remaining.append(
        {"ref": finding.ref, "kind": "write_failed", "reason": f"{step} failed", "url": finding.url}
    )
    return f"Open: the {step} failed."


def _record_verified(outcome: FinishOutcome, ref: str, disposition: Disposition, write: ThreadWrite | None) -> str:
    """Record a verified decision as handled, with what this call wrote to its thread; return its summary action."""
    outcome.handled.append(
        {
            "ref": ref,
            "status": disposition.status,
            "evidence": disposition.evidence,
            "replied": bool(write and write.replied),
            "resolved": bool(write and write.resolved),
        }
    )
    return _ACTIONS[disposition.status].format(short=outcome.head[:7])


def _record_open_decision(
    outcome: FinishOutcome, ref: str, disposition: Disposition, *, thread_resolved: bool = False, **extra: object
) -> str:
    """Record a declined or needs-input decision as remaining work; return its summary action.

    ``thread_resolved`` names a thread someone else already resolved: its row says so instead of "(open)".
    """
    outcome.remaining.append(
        {
            "ref": ref,
            "kind": disposition.status,
            "reason": disposition.status,
            "evidence": disposition.evidence,
            **extra,
        }
    )
    # The evidence stays in the run record; only the reply is public, made inert: a decline's as a short note, a
    # question whole, since the operator decides from it.
    note = _excerpt(disposition.reply, QUESTION_WRITE_MAX_CHARS if disposition.status == "needs_input" else 100)
    label = (_RESOLVED_THREAD_ACTIONS if thread_resolved else _ACTIONS)[disposition.status]
    return f"{label}: {note}" if note else f"{label}."


def _record_declined_closed(
    outcome: FinishOutcome,
    ref: str,
    disposition: Disposition,
    *,
    replied: bool = False,
    resolved: bool = False,
    **extra: object,
) -> str:
    """Record a declined finding whose thread SOVA closed with its reason as handled; return its summary action.

    It is handled with its ``declined`` status, never as a fix: dismissal and verification still read the decision.
    Like a verified entry it always carries ``replied`` and ``resolved`` (what this call wrote to the thread, False
    for a summary claim or a thread closed earlier), and ``thread`` says whether the ref names a review thread.
    """
    outcome.handled.append(
        {
            "ref": ref,
            "status": "declined",
            "evidence": disposition.evidence,
            "replied": replied,
            "resolved": resolved,
            "thread": ref.startswith(_THREAD_REF_PREFIX),
            **extra,
        }
    )
    note = _excerpt(disposition.reply, 100)
    action = _DECLINED_CLOSED_ACTION
    return f"{action}: {note}" if note else f"{action}."


def _record_repeat_failed(outcome: FinishOutcome, finding: ReviewFinding) -> str:
    """Record a summary entry whose restated finding could not be written: it stays open with it."""
    outcome.remaining.append(
        {"ref": finding.ref, "kind": "write_failed", "reason": "repeated finding not written", "url": finding.url}
    )
    return "Open: the reply or resolve of the finding it repeats failed."


def _open_finding_action(
    outcome: FinishOutcome,
    finding: ReviewFinding,
    disposition: Disposition | None,
    write: ThreadWrite | None,
    blocked: set[str],
    pending: str = "",
    pending_kind: str = "pending",
    declined_closed: bool = False,
) -> str:
    """Record one open finding's outcome and return its summary action, adding it to ``blocked`` on a failed write.

    A summary entry repeating a finding whose write failed stays open with it.
    """
    if finding.kind == "summary" and finding.duplicate_of in blocked:
        blocked.add(finding.ref)
        return _record_repeat_failed(outcome, finding)
    if write is not None and write.failed:
        blocked.add(finding.ref)
    return _record_finding(outcome, finding, disposition, write, pending, pending_kind, declined_closed)


def _record_open(
    outcome: FinishOutcome,
    findings: Iterable[ReviewFinding],
    effective: dict[str, Disposition],
    written: Iterable[ThreadWrite],
    pending: dict[str, str],
    assessment: Collection[str] = (),
    declined: _DeclinedThreads | None = None,
) -> tuple[list[dict], set[str], set[str]]:
    """Record every open finding; return the summary rows, the blocked refs and the verified body claims.

    A duplicate gets its own summary row only when its outcome differs from the original's, and follows the
    nearest pending reason down its chain of originals when it has none of its own. A declined thread this call
    answered and resolved is handled as declined, and so is a declined entry repeating it or one SOVA closed as
    declined earlier (``declined``), whatever order the snapshot lists them in (:func:`_closed_declined_refs`).
    The findings left for the operator are named on the outcome and on their rows (:func:`_note_waiting`).
    """
    declined = declined or _DeclinedThreads()
    findings = list(findings)
    already_open = len(outcome.remaining)
    by_ref = {f.ref: f for f in findings}
    writes = {w.thread_id: w for w in written}
    closed = _closed_declined_refs(findings, effective, writes, declined)
    actions: dict[str, str] = {}
    rows: list[dict] = []
    row_of: dict[str, dict] = {}
    blocked: set[str] = set()
    handled_claims: set[str] = set()
    for finding in findings:
        write = writes.get(finding.thread_id) if finding.kind == "thread" else None
        disposition = effective.get(finding.ref)
        reason, kind = _pending_reason(finding, by_ref, pending, assessment)
        closes = finding.ref in closed
        action = _open_finding_action(outcome, finding, disposition, write, blocked, reason, kind, closes)
        actions[finding.ref] = action
        verified_claim = finding.kind in ("summary", "handoff") and disposition is not None and disposition.verified
        if verified_claim and finding.ref not in blocked:
            handled_claims.add(finding.ref)
        if not finding.duplicate_of or action != actions.get(finding.duplicate_of):
            row_of[finding.ref] = _row(finding, action)
            rows.append(row_of[finding.ref])
        else:
            row_of[finding.ref] = row_of[finding.duplicate_of]
    waiting = [by_ref[item["ref"]] for item in outcome.remaining[already_open:] if item["kind"] in _WAITING_KINDS]
    _note_waiting(outcome, waiting, row_of)
    return rows, blocked, handled_claims


def _note_waiting(outcome: FinishOutcome, waiting: Iterable[ReviewFinding], row_of: dict[str, dict]) -> None:
    """Name the findings left for the operator: one per row in ``outcome.waiting``, every copy in the row's own."""
    for finding in waiting:
        row = row_of[finding.ref]
        if "waiting" not in row:
            row["waiting"] = []
            outcome.waiting.append(finding.ref)
        row["waiting"].append((finding.ref, finding.github_id if finding.kind == "thread" else None))


def _pending_reason(
    finding: ReviewFinding,
    by_ref: dict[str, ReviewFinding],
    pending: dict[str, str],
    assessment: Collection[str],
) -> tuple[str, str]:
    """The nearest pending reason down ``finding``'s chain of originals, and its kind (empty when none applies)."""
    reason_ref = next((r for r in _duplicate_chain(finding, by_ref) if pending.get(r)), "")
    kind = "needs_assessment" if reason_ref in assessment else "pending"
    return pending.get(reason_ref, ""), kind


def _closes_declined(
    finding: ReviewFinding,
    disposition: Disposition | None,
    write: ThreadWrite | None,
    declined: _DeclinedThreads,
    closed: Collection[str],
) -> bool:
    """Whether a declined ``finding`` is closed: its thread resolved now, or a summary entry restating a closed one.

    Only a decline with a stated reason closes anything: a reasonless one stays remaining work.
    """
    if disposition is None or not _has_declined_reason(disposition):
        return False
    if finding.kind == "thread":
        return write is not None and bool(write.resolved)
    target = finding.duplicate_of or declined.followers.get(finding.ref, "")
    return target in closed


def _closed_declined_refs(
    findings: list[ReviewFinding],
    effective: dict[str, Disposition],
    writes: dict[str, ThreadWrite],
    declined: _DeclinedThreads,
) -> set[str]:
    """Every ref closed as declined: threads SOVA closed earlier or in this call, and the entries restating them.

    Worked out before any finding is recorded and repeated until nothing changes, so a summary entry listed ahead of
    the thread it restates (or of the entry it duplicates) is closed all the same.
    """
    closed = set(declined.closed)
    changed = True
    while changed:
        changed = False
        for finding in findings:
            if finding.ref in closed:
                continue
            write = writes.get(finding.thread_id) if finding.kind == "thread" else None
            if _closes_declined(finding, effective.get(finding.ref), write, declined, closed):
                closed.add(finding.ref)
                changed = True
    return closed


@dataclass(frozen=True)
class _DeclinedThreads:
    """The threads SOVA already closed as declined, and the summary claims restating one of them.

    ``closed`` holds the refs of resolved, not reopened threads whose latest SOVA reply is its declined reply
    (:func:`_declined_close`), and ``followers`` maps each summary claim, open or retired, that restates one of them
    to that thread's ref.
    """

    closed: frozenset[str] = frozenset()
    followers: dict[str, str] = field(default_factory=dict)


def _declined_close(thread: dict, sova_login: str) -> bool:
    """True for a resolved, not reopened thread whose latest SOVA reply is SOVA's declined reply.

    The declined reply need not be the last comment: a reviewer's acknowledgement after it leaves the thread closed
    as declined (:func:`_reopened` reads only a new claim as reopening). A later SOVA fix reply supersedes it. Only
    the comments the thread query reads (its last few) are searched (:func:`_latest_sova_reply_kind`).
    """
    if _is_open(thread, sova_login) or not thread.get("isResolved"):
        return False
    return _latest_sova_reply_kind(thread, sova_login) == DECLINED_MARKER


def _declined_threads(snapshot: ReviewSnapshot) -> _DeclinedThreads:
    """The threads SOVA closed as declined in an earlier call, and the summary claims restating each one."""
    login = snapshot.sova_login
    closed = frozenset(
        f"{_THREAD_REF_PREFIX}{thread_id}"
        for thread_id, thread in snapshot.threads.items()
        if thread_id and _declined_close(thread, login)
    )
    if not closed:
        return _DeclinedThreads()
    threads = [_thread_finding(t, login) for thread_id, t in snapshot.threads.items() if thread_id]
    followers: dict[str, str] = {}
    for finding in (*snapshot.findings, *snapshot.retired):
        if finding.kind == "summary" and not finding.duplicate_of:
            target = _restated_thread(finding, threads)
            if target in closed:
                followers[finding.ref] = target
    return _DeclinedThreads(closed, followers)


def _inherit_declined(
    effective: dict[str, Disposition],
    declined: _DeclinedThreads,
    dispositions: Iterable[Disposition],
    pending: Collection[str],
    findings: Iterable[ReviewFinding] = (),
) -> None:
    """Give an open summary claim with no decision of its own the declined decision of the closed thread it restates.

    A summary claim follows its thread through ``duplicate_of`` only while the thread is open: once SOVA closed the
    thread as declined, a rerun on the same head still records the claim as declined, never as unprocessed. The
    restored decision then passes down ``findings``' duplicate chains, as :func:`effective_dispositions` would pass
    it: an entry duplicating such a claim inherits it too. A claim or thread whose decision no longer holds
    (``pending``) inherits nothing and passes nothing on, and an explicit decision on the way stops the walk.
    """
    by_ref = {d.ref: d for d in dispositions}
    restored: dict[str, Disposition] = {}
    for ref, target in declined.followers.items():
        decision = by_ref.get(target)
        if ref in effective or ref in pending or target in pending or decision is None:
            continue
        if decision.status == "declined":
            effective[ref] = restored[ref] = decision
    if restored:
        _pass_down_restored(effective, restored, by_ref, pending, list(findings))


def _pass_down_restored(
    effective: dict[str, Disposition],
    restored: dict[str, Disposition],
    explicit: Collection[str],
    pending: Collection[str],
    findings: list[ReviewFinding],
) -> None:
    """Give each undecided finding the restored decision its duplicate chain reaches first."""
    by_finding = {f.ref: f for f in findings}
    for finding in findings:
        if finding.ref in effective:
            continue
        for ref in _duplicate_chain(finding, by_finding):
            if ref in pending or ref in explicit:
                break
            if ref in restored:
                effective[finding.ref] = restored[ref]
                break


async def apply_dispositions(
    *,
    adapter: TaskAdapter,
    repo: str,
    pr_number: int,
    github_user: str | None,
    head_sha: str,
    snapshot: ReviewSnapshot,
    dispositions: list[Disposition],
    ci_line: str,
    ci: dict,
    dismissal: DismissalRequest | None = None,
    round_ctx: RoundContext | None = None,
) -> FinishOutcome:
    """Reply to and resolve verified threads, ask what only a person can answer, post the summary, and dismiss what the
    operator authorized.

    The caller has already rejected a stale or unknown disposition. A finding with no disposition stays open
    and is listed as remaining work. Replies, resolutions and the summary never depend on the CI state; only
    ``dismissal`` does, and it waits for its ``still_passing()`` and ``still_head()`` to confirm, after those writes,
    that a passing CI still is what the base branch asks for and that the PR has not moved off ``head_sha``. A
    duplicate gets its own summary row only when its outcome differs from the original's, and a summary entry
    repeating a finding whose write failed stays open with it. The summary is one per verified head: a rerun on
    the same head (a retry, or one that adds dispositions) rewrites that summary with every row instead of
    posting a second round marker, and ``round_ctx.amend_round`` (a rerun on the new head a CI fix pushed) moves
    the round's summary to this head (:func:`_publish_summary`).

    The address-review pipeline passes the rest of ``round_ctx`` (:class:`RoundContext`): why a finding with no
    valid decision is open, what its push carried, and whether a cycle that pushed nothing is a new round.
    """
    if round_ctx is None:
        round_ctx = RoundContext()
    outcome = FinishOutcome(head=head_sha, ci=ci)
    effective = effective_dispositions(snapshot.findings, dispositions, round_ctx.pending)
    declined = _declined_threads(snapshot)
    _inherit_declined(effective, declined, dispositions, round_ctx.pending, snapshot.findings)
    replies = _thread_replies(snapshot.findings, effective, head_sha)
    settled = head_declined_closed(snapshot.reviews, head_sha, snapshot.sova_login)
    written = await reply_and_resolve(
        replies,
        snapshot.threads,
        head_sha=head_sha,
        github_user=github_user,
        sova_login=snapshot.sova_login,
        settled=settled,
    )
    declined_ids = {thread_id for thread_id, _body, marker in replies if marker == DECLINED_MARKER}
    settled |= {w.thread_id for w in written if w.resolved and w.thread_id in declined_ids}
    rows, blocked, handled_claims = _record_open(
        outcome, snapshot.findings, effective, written, round_ctx.pending, round_ctx.assessment, declined
    )

    closed_rows, replied_now = await _record_closed(
        outcome,
        snapshot,
        dispositions,
        github_user=github_user,
        reply_on_closed=round_ctx.reply_on_closed,
        declined=declined,
    )
    rows.extend(closed_rows)
    retired = {f.ref for f in snapshot.retired}
    handled_claims |= {d.ref for d in dispositions if d.verified and d.ref in retired}
    if outcome.remaining or outcome.failed:
        # A round with work left states no size, so it never reads as a final fix pass that needs no re-review.
        round_ctx = replace(round_ctx, pass_lines=None)
    answered = {f.ref for f in snapshot.findings if f.operator_answer}
    if any(h["ref"] in answered and h["status"] == "declined" for h in outcome.handled):
        round_ctx = replace(round_ctx, answer_kept=True)
    outcome.summary = await _publish_summary(
        adapter,
        repo,
        pr_number,
        github_user,
        snapshot,
        rows=rows,
        head_sha=head_sha,
        ci_line=ci_line,
        handled=handled_claims,
        unverified={d.ref for d in dispositions if not d.verified},
        round_ctx=round_ctx,
        declined_closed=settled,
    )
    if dismissal is None or not dismissal.allow:
        return outcome
    ci_passing = dismissal.ci_passing and (dismissal.still_passing is None or await dismissal.still_passing())
    if dismissal.still_head is not None and not await dismissal.still_head():
        reason = "the PR head moved during the call"
        outcome.kept_reviews = [{"review_id": review_id, "reason": reason} for review_id in dismissal.allow]
        return outcome
    result = await dismiss_verified_reviews(
        repo,
        pr_number,
        github_user=github_user,
        snapshot=snapshot,
        dispositions=dispositions,
        ci_passing=ci_passing,
        allow_dismiss=dismissal.allow,
        failed_refs={f["ref"] for f in outcome.failed} | blocked,
        replied=replied_now,
        pending=round_ctx.pending,
    )
    outcome.record_dismissals(result)
    return outcome


async def _publish_summary(
    adapter: TaskAdapter,
    repo: str,
    pr_number: int,
    github_user: str | None,
    snapshot: ReviewSnapshot,
    *,
    rows: list[dict],
    head_sha: str,
    ci_line: str,
    handled: set[str],
    unverified: set[str],
    round_ctx: RoundContext,
    declined_closed: Collection[str] = (),
) -> str:
    """Post this round's summary, or rewrite the one SOVA already posted for it. Returns posted, updated or failed.

    One summary per verified head: SOVA's summary already on ``head_sha`` is rewritten with this call's rows.
    With ``round_ctx.amend_round`` and none on the head yet, SOVA's latest summary (this round's, posted
    before a CI fix moved the head) is rewritten and re-anchored to ``head_sha`` instead of posting another
    marker, which ``pipeline.max_address_review_cycles`` would count as another round. A rewritten summary
    keeps its round number and the claims it verified before, unless this call gave one of them a declined or
    needs-input decision or left it pending (a decision that no longer holds); one re-anchored to another head
    keeps only those the fresh read still retires. The snapshot read every review page (or the call stopped before
    any write), so the lookup never rests on a partial list.

    SOVA's summary carrying ``round_ctx.cycle_id`` is this cycle's own (an earlier attempt posted it, perhaps before a
    write failed or the run died): it is rewritten and re-anchored to ``head_sha``, whatever else the call says, so a
    retried or resumed cycle never posts a second marker. Otherwise ``round_ctx.new_round`` (a cycle that pushed
    nothing) posts a round of its own even on a head an earlier cycle's summary names.

    ``declined_closed`` (the threads SOVA resolved as declined on ``head_sha``, this call or earlier) rides in the
    summary's ``sova-declined-closed`` marker, so a later rerun on this head respects a person reopening one.
    """
    pushed, docs_only, new_round = round_ctx.pushed, round_ctx.docs_only, round_ctx.new_round
    ours = [r for r in snapshot.reviews if _is_sova_summary(r, snapshot.sova_login) and isinstance(r.get("id"), int)]
    bodies = [str(r.get("body") or "") for r in ours]
    latest_first = range(len(ours) - 1, -1, -1)
    position = None
    if round_ctx.cycle_id:
        position = next((i for i in latest_first if parse_cycle_id(bodies[i]) == round_ctx.cycle_id), None)
    if position is None and not new_round:
        position = next((i for i in latest_first if _summary_matches(bodies[i], head_sha)), None)
        if position is None and round_ctx.amend_round and ours and not is_pre_push_summary(bodies[-1]):
            position = len(ours) - 1
    if position is None:
        return await post_address_summary(
            adapter,
            pr_number,
            rows=rows,
            head_sha=head_sha,
            round_ctx=round_ctx,
            ci_line=ci_line,
            skip_if_on_head=not new_round,
            prior_reviews=snapshot.reviews,
            sova_login=snapshot.sova_login,
            handled_refs=handled,
            declined_closed=declined_closed,
        )
    target = ours[position]
    # A claim this call left pending (its decision no longer holds) or declined is never carried forward. On a
    # summary re-anchored to another head, an earlier verification carries forward only for a claim the fresh read
    # still retires (verified at an earlier commit): anything else must be verified again by this call.
    kept = parse_handled_refs(bodies[position]) - unverified - set(round_ctx.pending)
    # A finding the operator accepted is closed, so this call has no row for it: its own row is written again.
    listed = {f.ref for f in snapshot.findings}
    accepted = [r for r in accepted_rows(bodies[position]) if not any(ref in listed for ref, _ in r["accepted"])]
    if not _summary_matches(bodies[position], head_sha):
        kept &= {f.ref for f in snapshot.retired}
    # A retried write no longer sees the answered thread it resolved, so the head's own marker is carried.
    answer_kept = round_ctx.answer_kept or (
        _summary_matches(bodies[position], head_sha) and ANSWER_KEPT_MARKER in bodies[position]
    )
    body = format_address_summary(
        [*rows, *accepted],
        head_sha=head_sha,
        round_no=position + 1,
        pushed=pushed,
        ci_line=ci_line,
        docs_only=docs_only,
        handled_refs=handled | kept,
        cycle_id=round_ctx.cycle_id or parse_cycle_id(bodies[position]),
        declined_closed=declined_closed,
        pass_lines=round_ctx.pass_lines,
        answer_kept=answer_kept,
    )
    return await _update_summary(repo, pr_number, target["id"], body, github_user)


async def _reply_only(thread_id: str, body: str, github_user: str | None) -> bool:
    """Post one reply on an already-resolved thread, without touching its resolution. Never raises."""
    from sova.adapters import external_reviews

    try:
        return bool(await external_reviews.reply_to_review_thread(thread_id, body, github_user=github_user))
    except Exception:  # noqa: BLE001 (any gh or network error fails only this reply; the rest go on)
        log.warning(_THREAD_WRITE_FAILED_EVENT, thread_id=thread_id, exc_info=True)
        return False


async def _closed_action(
    outcome: FinishOutcome,
    d: Disposition,
    *,
    earlier_round: bool,
    thread: dict | None,
    github_user: str | None,
    replied: set[str],
    reply_on_closed: bool = True,
    declined_closed: bool = False,
) -> str:
    """Record one closed finding's disposition and return its summary action.

    ``thread`` is the resolved thread to reply on (its last word is not a SOVA fix reply), else ``None``; a reply
    that lands adds the ref to ``replied``. With ``reply_on_closed=False`` such a thread (one a person resolved) is
    only recorded as already resolved: nothing is written to it. ``declined_closed`` marks a thread SOVA closed as
    declined, or a claim restating one: a declined decision on it is handled as declined, and nothing is written.
    """
    note = "reported in an earlier round" if earlier_round else "thread already resolved"
    entry = {"ref": d.ref, "status": d.status, "evidence": d.evidence, "note": note}
    if declined_closed and _has_declined_reason(d):
        return _record_declined_closed(outcome, d.ref, d, note=note)
    if not d.verified:
        on_thread = not earlier_round and d.ref.startswith(_THREAD_REF_PREFIX)
        return _record_open_decision(outcome, d.ref, d, thread_resolved=on_thread, note=note)
    if earlier_round:
        outcome.handled.append(entry)
        return "Already reported as fixed."
    if thread is not None and not reply_on_closed:
        outcome.handled.append(entry)
        return "Already resolved."
    if thread is not None:
        body = format_thread_reply(outcome.head, status=d.status, text=d.reply)
        if not await _reply_only(str(thread["id"]), body, github_user):
            outcome.failed.append({"ref": d.ref, "action": "reply", "error": "reply failed"})
            outcome.remaining.append({**entry, "kind": "write_failed", "reason": "reply failed"})
            return "Resolved, but the reply failed."
        replied.add(d.ref)
        entry = {**entry, "replied": True}
    outcome.handled.append(entry)
    return _ACTIONS[d.status].format(short=outcome.head[:7])


def _closed_target(
    snapshot: ReviewSnapshot, retired: dict[str, ReviewFinding], ref: str
) -> tuple[dict | None, ReviewFinding | None]:
    """The resolved thread a closed finding's ``ref`` names (if any), and the finding its summary row describes."""
    thread = snapshot.threads.get(ref.removeprefix(_THREAD_REF_PREFIX)) if ref.startswith(_THREAD_REF_PREFIX) else None
    finding = retired.get(ref) or (_thread_finding(thread, snapshot.sova_login) if thread else None)
    return thread, finding


async def _record_closed(
    outcome: FinishOutcome,
    snapshot: ReviewSnapshot,
    dispositions: Iterable[Disposition],
    *,
    github_user: str | None,
    reply_on_closed: bool = True,
    declined: _DeclinedThreads | None = None,
) -> tuple[list[dict], set[str]]:
    """Record the dispositions of findings that are no longer open; return their summary rows and the replied refs.

    A thread resolved by an earlier run or a person, or a body claim an earlier round's summary verified. A
    verified decision on a resolved thread whose last word is not a SOVA fix reply gets the one short reply (never
    a re-resolve), so the fix is stated on the thread and the thread counts as verified for dismissal; until that
    reply lands, a thread someone else closed does not. A declined decision on a thread SOVA closed as declined
    (``declined``), or on a claim restating one, is handled as declined; any other declined or needs-input decision
    is remaining work wherever the finding stands. ``reply_on_closed=False`` (the pipeline) writes nothing to a
    resolved thread.
    """
    declined = declined or _DeclinedThreads()
    open_refs = {f.ref for f in snapshot.findings}
    retired = {f.ref: f for f in snapshot.retired}
    rows: list[dict] = []
    replied: set[str] = set()
    for d in dispositions:
        if d.ref in open_refs:
            continue
        thread, finding = _closed_target(snapshot, retired, d.ref)
        # Only a SOVA fix reply stands for a fix: a thread SOVA closed as declined still gets a later fix's reply.
        fix_replied = thread is not None and _is_sova_reply(thread, snapshot.sova_login, REPLY_MARKER)
        reply_thread = None if fix_replied else thread
        action = await _closed_action(
            outcome,
            d,
            earlier_round=d.ref in retired,
            thread=reply_thread,
            github_user=github_user,
            replied=replied,
            reply_on_closed=reply_on_closed,
            declined_closed=_has_declined_reason(d)
            and (d.ref in declined.closed or declined.followers.get(d.ref, "") in declined.closed),
        )
        if finding is not None:
            rows.append(_row(finding, action))
    return rows, replied


async def dismiss_verified_reviews(
    repo: str,
    pr_number: int,
    *,
    github_user: str | None,
    snapshot: ReviewSnapshot,
    dispositions: list[Disposition],
    ci_passing: bool,
    allow_dismiss: Collection[int],
    failed_refs: Collection[str] = (),
    replied: Collection[str] = (),
    pending: Collection[str] = (),
) -> DismissOutcome:
    """Dismiss the authorized bot reviews whose every finding, open or resolved, is verified.

    An open finding needs a verified disposition. A resolved thread still belongs to its review: it is verified
    only by a SOVA reply on it or its reviewer's own resolution (:func:`resolved_thread_evidence`), or by the
    reply this call just posted on it (``replied``), never by a disposition alone; a thread a person closed with
    no SOVA reply keeps the review, and so does any declined or needs-input decision. A summary entry follows the
    finding it restates (:func:`verified_for_dismissal`), and every ``failed_refs`` finding keeps its review, as does
    a ``pending`` one (a decision that no longer holds), which inherits no disposition from the finding it repeats.
    """
    effective = effective_dispositions(snapshot.findings, dispositions, pending)
    verified = {ref for ref, d in effective.items() if d.verified}
    resolved, closed_by_sova = resolved_thread_evidence(snapshot.threads.values(), snapshot.sova_login)
    own = {d.ref: d for d in dispositions}
    for finding in resolved:
        decision = own.get(finding.ref)
        if decision is not None and not decision.verified:
            continue
        if finding.ref in closed_by_sova or finding.ref in replied:
            verified.add(finding.ref)
    verified_refs = verified_for_dismissal(
        snapshot.findings,
        resolved,
        verified,
        blocked=failed_refs,
        unverified={ref for ref, d in effective.items() if not d.verified},
    )
    return await dismiss_bot_reviews(
        repo,
        pr_number,
        reviews=snapshot.reviews,
        findings=[*snapshot.findings, *resolved],
        verified_refs=verified_refs,
        ci_passing=ci_passing,
        authorized=lambda review_id: review_id in allow_dismiss,
        github_user=github_user,
    )
