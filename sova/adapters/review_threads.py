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

import hashlib
import json
import re
from collections.abc import Awaitable, Callable, Collection, Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from sova.adapters.external_reviews import DEFAULT_CODERABBIT_AUTHORS
from sova.utils.logging import get_logger
from sova.utils.review_markers import (
    INLINE_COMMENT_STUB,
    SHA_RE,
    SOVA_ADDRESSED_MARKER_RE,
    SOVA_VERDICT_MARKER_RE,
    format_address_summary,
    parse_handled_refs,
)
from sova.utils.shell import run

if TYPE_CHECKING:
    from sova.adapters.base import TaskAdapter

log = get_logger(component="adapters.review_threads")

# Hidden marker every SOVA thread reply carries: a rerun that finds it on a thread's last comment retries only
# the resolution, so a reply that landed before a failed resolve is never posted twice.
REPLY_MARKER = "<!-- sova-reply -->"
REPLY_MAX_CHARS = 280
_BODY_MAX_CHARS = 2000
# Every page of a PR's reviews; a hung gh call must not block a listing, a summary or a dismissal for good.
_REVIEWS_FETCH_TIMEOUT_SECONDS = 60
# The login suffix GitHub's REST API gives an app account (GraphQL's login omits it).
_BOT_SUFFIX = "[bot]"

VERIFIED_STATUSES = frozenset({"fixed", "already_fixed"})
DISPOSITION_STATUSES = VERIFIED_STATUSES | {"declined", "needs_input"}

# Reviewers whose review body is a walkthrough, not findings: their findings are their inline threads.
_THREAD_ONLY_AUTHORS = DEFAULT_CODERABBIT_AUTHORS
# Review states whose body can carry claims; an approval's or a dismissed review's body does not ask for work.
_CLAIM_STATES = frozenset({"CHANGES_REQUESTED", "COMMENTED"})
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


# ---------------------------------------------------------------------------
# Findings
# ---------------------------------------------------------------------------


@dataclass
class ReviewFinding:
    """One reviewer claim: an unresolved review thread, or one item of a review body (a summary-only finding).

    ``ref`` is stable across calls: ``thread:<node id>``, ``review:<id>`` for a body read as one claim, or
    ``review:<id>#<n>`` for its n-th list item. ``review_id`` is the formal review the claim belongs to, which
    is what the dismissal gate groups by. ``duplicate_of`` names an earlier finding making the same claim.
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

    def to_dict(self) -> dict:
        data = asdict(self)
        data["body"] = self.body[:_BODY_MAX_CHARS]
        return data


@dataclass
class ReviewSnapshot:
    """What a PR's reviewers have said right now: the open findings, every thread by id, and the raw reviews.

    ``retired`` holds the body claims an earlier round's summary verified (:func:`summary_claims`), and
    ``sova_login`` the account SOVA writes as, the only author whose reply or summary marker counts.
    """

    findings: list[ReviewFinding]
    threads: dict[str, dict]
    reviews: list[dict]
    retired: list[ReviewFinding] = field(default_factory=list)
    sova_login: str = ""


def _is_bot(author: dict | None) -> bool:
    """True for a bot account, from a GraphQL author (``__typename``) or a REST user (``type``)."""
    author = author or {}
    login = str(author.get("login") or "")
    return "Bot" in (author.get("__typename"), author.get("type")) or login.endswith(_BOT_SUFFIX)


def _bare_login(login: object) -> str:
    """A login compared case-insensitively and without the ``[bot]`` suffix REST gives an app (GraphQL omits it)."""
    return str(login or "").lower().removesuffix(_BOT_SUFFIX)


def _last_comment(thread: dict) -> dict:
    nodes = (thread.get("lastComment") or {}).get("nodes") or []
    return (nodes[-1] or {}) if nodes else {}


def _is_sova_reply(thread: dict, sova_login: str) -> bool:
    """True when the thread's last comment carries :data:`REPLY_MARKER` and SOVA's own login wrote it.

    The marker is visible in SOVA's source, so anyone who can comment can paste it: only its author makes it
    SOVA's. An unknown ``sova_login`` recognizes no reply, which costs a repeated reply or a kept review,
    never a resolution or a dismissal resting on someone else's words.
    """
    last = _last_comment(thread)
    if REPLY_MARKER not in str(last.get("body") or ""):
        return False
    author = _bare_login((last.get("author") or {}).get("login"))
    return bool(sova_login) and author == _bare_login(sova_login)


def thread_already_replied(thread: dict, head_sha: str | None = None, *, sova_login: str) -> bool:
    """True when the thread's last comment is a SOVA reply, left by an earlier attempt that did not resolve it.

    With ``head_sha``, only a reply naming that head counts: a reply an earlier round left for another commit
    does not explain this one, so the thread gets a new reply before it is resolved.
    """
    if not _is_sova_reply(thread, sova_login):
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


def _resolved_by_sova_or_reviewer(thread: dict, sova_login: str) -> bool:
    """True for a resolved thread whose last word is a SOVA reply, or that its own reviewer resolved.

    Anyone else resolving a thread (a person closing it as declined, say) is no evidence that it was fixed.
    """
    if not thread.get("isResolved"):
        return False
    if _is_sova_reply(thread, sova_login):
        return True
    first = next(iter((thread.get("comments") or {}).get("nodes") or []), None) or {}
    reviewer = _bare_login((first.get("author") or {}).get("login"))
    return bool(reviewer) and reviewer == _bare_login((thread.get("resolvedBy") or {}).get("login"))


def _thread_finding(thread: dict, sova_login: str) -> ReviewFinding:
    first = next(iter((thread.get("comments") or {}).get("nodes") or []), None) or {}
    author = first.get("author") or {}
    review = first.get("pullRequestReview") or {}
    review_id = review.get("databaseId")
    return ReviewFinding(
        ref=f"thread:{thread['id']}",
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
    )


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
        return [] if _is_pointer(text) else [text]
    claims: list[str] = []
    for kind, parts in blocks:
        claim = " ".join(parts).strip()
        if kind == "prose" and (lists_only or _is_pointer(claim)):
            continue
        if claim and INLINE_COMMENT_STUB not in claim.lower():
            claims.append(claim)
    return claims


def _summary_items(review: dict, sova_login: str = "") -> list[str]:
    login = str((review.get("user") or {}).get("login") or "").lower()
    body = str(review.get("body") or "")
    if login in _THREAD_ONLY_AUTHORS or _is_sova_summary(review, sova_login):
        return []
    if not sova_login and SOVA_ADDRESSED_MARKER_RE.search(body):
        # With SOVA's login unknown, its own summary cannot be told from a pasted marker: read neither as claims.
        return []
    # A SOVA review lists every finding as an item; its prose is the summary, the counts and the verdict.
    return _generic_summary_items(body, lists_only=bool(SOVA_VERDICT_MARKER_RE.search(body)))


def _summary_ref(review_id: int, n: int | None, claim: str) -> str:
    """``review:<id>`` or ``review:<id>#<n>``, bound to the claim's text by ``@<digest>``.

    A review body can be edited, which would let the same position name another claim: a disposition written
    for the old text then names no finding at all, and is rejected, rather than passing to the new claim.
    """
    digest = hashlib.sha256(claim.encode("utf-8")).hexdigest()[:8]
    return f"review:{review_id}#{n}@{digest}" if n else f"review:{review_id}@{digest}"


def _summary_findings(review: dict, sova_login: str = "") -> list[ReviewFinding]:
    if review.get("state") not in _CLAIM_STATES or not isinstance(review.get("id"), int):
        return []
    items = _summary_items(review, sova_login)
    user = review.get("user") or {}
    common = {
        "kind": "summary",
        "author": str(user.get("login") or ""),
        "author_is_bot": _is_bot(user),
        "url": str(review.get("html_url") or ""),
        "review_id": review["id"],
    }
    if len(items) == 1:
        found = [ReviewFinding(ref=_summary_ref(review["id"], None, items[0]), body=items[0], **common)]
    else:
        found = [
            ReviewFinding(ref=_summary_ref(review["id"], n, item), body=item, **common)
            for n, item in enumerate(items, 1)
        ]
    # A bot's own rejected candidate is no claim. Numbered before it is dropped, so the other refs stay stable.
    return [f for f in found if not (f.author_is_bot and _REJECTED_ITEM_RE.match(f.body))]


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
    reviews: list[dict], head_sha: str | None = None, *, sova_login: str = ""
) -> tuple[list[ReviewFinding], list[ReviewFinding]]:
    """The review-body claims of a PR as (active, retired).

    A body claim cannot be resolved like a thread, so it retires once an earlier round's summary, posted by
    SOVA's own login on another commit, recorded it as verified (fixed or already fixed) in its ``sova-handled``
    marker. A declined, uncertain or unprocessed claim stays active round after round, and so does every claim
    of a still-active CHANGES_REQUESTED review, which its dismissal gate needs.
    """
    handled = _handled_refs(reviews, head_sha, sova_login)
    active: list[ReviewFinding] = []
    retired: list[ReviewFinding] = []
    for review in reviews:
        claims = _summary_findings(review, sova_login)
        if review.get("state") == "CHANGES_REQUESTED":
            active.extend(claims)
            continue
        active.extend(c for c in claims if c.ref not in handled)
        retired.extend(c for c in claims if c.ref in handled)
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


def _restated_thread(finding: ReviewFinding, threads: Iterable[ReviewFinding]) -> str:
    """The ref of the one inline thread from the same reviewer that summary entry ``finding`` restates, or "".

    A provider summary (Platex's) repeats each inline finding as a list entry naming the file: the entry names
    the thread's path and contains the thread's whole claim. With more than one such thread the match is
    ambiguous, so the entry stays unmarked and visible for verification.
    """
    claim = f" {_words(finding.body)} "
    matches = [
        t
        for t in threads
        if t.kind == "thread"
        and t.path
        and _words(t.body)
        and _bare_login(t.author) == _bare_login(finding.author)
        and t.path in finding.body
        and f" {_words(t.body)} " in claim
    ]
    return matches[0].ref if len(matches) == 1 else ""


def _link_summary_entries(findings: list[ReviewFinding]) -> None:
    """Mark a summary entry ``duplicate_of`` the one open inline thread it restates (:func:`_restated_thread`)."""
    threads = [f for f in findings if f.kind == "thread"]
    for finding in findings:
        if finding.kind == "summary" and not finding.duplicate_of:
            finding.duplicate_of = _restated_thread(finding, threads)


def build_findings(
    threads: Iterable[dict], reviews: Iterable[dict], *, sova_login: str = "", head_sha: str | None = None
) -> list[ReviewFinding]:
    """The open findings of a PR: every unresolved thread (outdated included) and every active review-body claim.

    A claim repeated across reviews or rounds keeps its own entry, marked ``duplicate_of`` the first one with
    the same file, line and full wording, or the inline thread a summary entry restates; a near match is left
    unmarked, so it stays visible for verification. Retired body claims are left out (:func:`summary_claims`).
    """
    findings = [_thread_finding(t, sova_login) for t in threads if t.get("id") and not t.get("isResolved")]
    findings.extend(summary_claims(list(reviews), head_sha, sova_login=sova_login)[0])
    first_by_key: dict[str, str] = {}
    for finding in findings:
        key = _claim_key(finding)
        if key:
            finding.duplicate_of = first_by_key.setdefault(key, finding.ref)
            if finding.duplicate_of == finding.ref:
                finding.duplicate_of = ""
    _link_summary_entries(findings)
    return findings


async def fetch_pr_reviews(repo: str, pr_number: int, *, github_user: str | None = None) -> list[dict] | None:
    """Every formal review on a PR (all pages), with ids and author types; None when they could not be read."""
    from sova.utils.gh import resolve_gh_env

    env = await resolve_gh_env(github_user)
    result = await run(
        "gh",
        "api",
        "--paginate",
        f"repos/{repo}/pulls/{pr_number}/reviews?per_page=100",
        "--jq",
        ".[]",
        env=env,
        timeout=_REVIEWS_FETCH_TIMEOUT_SECONDS,
    )
    if not result.success:
        log.warning("review_threads.reviews_fetch_failed", pr=pr_number, stderr=result.stderr[:200])
        return None
    reviews: list[dict] = []
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        try:
            review = json.loads(line)
        except json.JSONDecodeError:
            log.warning("review_threads.reviews_parse_failed", pr=pr_number, exc_info=True)
            return None
        if isinstance(review, dict):
            reviews.append(review)
    return reviews


async def resolve_sova_login(github_user: str | None) -> str:
    """The login SOVA's replies are posted as: the configured ``github_user``, else the acting ``gh`` account.

    Empty when neither is known, which recognizes no SOVA reply (see :func:`_is_sova_reply`).
    """
    if github_user:
        return github_user
    from sova.utils.gh import get_acting_gh_login

    return await get_acting_gh_login(None) or ""


async def fetch_review_snapshot(
    repo: str, pr_number: int, *, github_user: str | None = None, head_sha: str | None = None
) -> ReviewSnapshot | None:
    """Read a PR's reviews and threads (every page). None when either could not be read in full.

    The reviews are read first, so every review a dismissal could act on had its inline threads submitted
    before the thread read: a review landing in between cannot appear without its open findings. ``head_sha``
    is the commit this round verifies, whose own summary retires no claim.
    """
    from sova.adapters import external_reviews

    reviews = await fetch_pr_reviews(repo, pr_number, github_user=github_user)
    if reviews is None:
        return None
    threads = await external_reviews.fetch_review_threads(repo, pr_number, github_user=github_user)
    if threads is None:
        return None
    sova_login = await resolve_sova_login(github_user)
    by_id = {str(t["id"]): t for t in threads if t.get("id")}
    return ReviewSnapshot(
        findings=build_findings(threads, reviews, sova_login=sova_login, head_sha=head_sha),
        threads=by_id,
        reviews=reviews,
        retired=summary_claims(reviews, head_sha, sova_login=sova_login)[1],
        sova_login=sova_login,
    )


# ---------------------------------------------------------------------------
# Dispositions
# ---------------------------------------------------------------------------


class DispositionsError(ValueError):
    """The dispositions file is unreadable or malformed (a usage error, exit code 2)."""


@dataclass(frozen=True)
class Disposition:
    """The agent's verified decision on one finding, checked against ``checked_head``."""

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


def parse_dispositions(data: object, *, pr_number: int) -> list[Disposition]:
    """Validate a parsed dispositions document strictly. Raises :class:`DispositionsError` on any defect."""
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
        if not isinstance(entry, dict):
            raise DispositionsError(f"dispositions[{index}] must be a JSON object")
        ref = _required_text(entry, "ref", index)
        if ref in seen:
            raise DispositionsError(f"finding {ref} has more than one disposition")
        seen.add(ref)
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
        out.append(Disposition(ref=ref, status=status, checked_head=head, evidence=evidence, reply=reply.strip()))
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


def effective_dispositions(
    findings: Iterable[ReviewFinding], dispositions: Iterable[Disposition]
) -> dict[str, Disposition]:
    """Each finding's disposition: its own, else the one of the earlier finding it duplicates."""
    by_ref = {d.ref: d for d in dispositions}
    out: dict[str, Disposition] = {}
    for finding in findings:
        own = by_ref.get(finding.ref) or (by_ref.get(finding.duplicate_of) if finding.duplicate_of else None)
        if own is not None:
            out[finding.ref] = own
    return out


# ---------------------------------------------------------------------------
# Thread replies and resolution
# ---------------------------------------------------------------------------


def _short_text(text: str, limit: int = REPLY_MAX_CHARS) -> str:
    flat = " ".join(_DOUBLE_DASH_RE.sub(": ", _HTML_COMMENT_RE.sub("", text)).split())
    return flat if len(flat) <= limit else flat[: limit - 3].rstrip() + "..."


def format_thread_reply(head_sha: str, *, status: str = "fixed", text: str = "") -> str:
    """The short public reply for a verified thread; the full evidence stays in the run record."""
    short = head_sha[:7]
    lead = f"Already fixed at `{short}`." if status == "already_fixed" else f"Addressed in `{short}`."
    note = _short_text(text)
    return f"{lead} {note}\n\n{REPLY_MARKER}" if note else f"{lead}\n\n{REPLY_MARKER}"


@dataclass
class ThreadWrite:
    """What happened to one thread: replied and resolved are None when the write was not needed."""

    thread_id: str
    replied: bool | None = None
    resolved: bool | None = None

    @property
    def failed(self) -> bool:
        return self.replied is False or self.resolved is False


async def reply_and_resolve(
    replies: Iterable[tuple[str, str]],
    threads: dict[str, dict],
    *,
    head_sha: str | None = None,
    github_user: str | None = None,
    sova_login: str = "",
) -> list[ThreadWrite]:
    """Reply to and resolve each (thread id, reply body) whose thread is still open.

    A thread already resolved, or absent, is skipped. A thread whose last comment already is a SOVA reply (by
    ``sova_login``) for ``head_sha`` gets only the resolution. A failed reply leaves the thread open rather
    than closed with no explanation, and one thread's failure, even a raised one, never stops the rest or
    loses the record of what was already written.
    """
    out: list[ThreadWrite] = []
    for thread_id, body in replies:
        write = ThreadWrite(thread_id)
        out.append(write)
        thread = threads.get(thread_id)
        if thread is None or thread.get("isResolved"):
            log.info("review_threads.thread_not_open", thread_id=thread_id)
            continue
        await _reply_and_resolve_one(
            write, thread, body, head_sha=head_sha, github_user=github_user, sova_login=sova_login
        )
    return out


async def _reply_and_resolve_one(
    write: ThreadWrite,
    thread: dict,
    body: str,
    *,
    head_sha: str | None,
    github_user: str | None,
    sova_login: str,
) -> None:
    """Reply to and resolve one open thread, recording each outcome on ``write``. Never raises."""
    from sova.adapters import external_reviews

    thread_id = write.thread_id
    replying = True
    try:
        if thread_already_replied(thread, head_sha, sova_login=sova_login):
            log.info("review_threads.reply_already_posted", thread_id=thread_id)
        else:
            write.replied = await external_reviews.reply_to_review_thread(thread_id, body, github_user=github_user)
            if not write.replied:
                return
        replying = False
        write.resolved = await external_reviews.resolve_review_thread(thread_id, github_user=github_user)
    except Exception:  # noqa: BLE001 (any gh or network or parse error fails only this thread; the rest go on)
        log.warning("review_threads.thread_write_failed", thread_id=thread_id, exc_info=True)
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
    pushed: bool = True,
    ci_line: str | None = None,
    skip_if_on_head: bool = False,
    prior_reviews: Iterable[dict] | None = None,
    sova_login: str = "",
    docs_only: bool = False,
    handled_refs: Iterable[str] = (),
) -> str:
    """Post the ``sova-addressed`` summary as a COMMENT review. Returns posted, already_posted or failed.

    The round is one more than the summaries SOVA's own login (``sova_login``) already posted on the PR; a marker
    anyone else pasted counts for nothing. With ``skip_if_on_head``, such a summary already anchored to
    ``head_sha`` means this head's summary is on the PR, so it is not posted again (one summary, and one counted
    round, per verified head); a failed lookup then fails too, since posting blind could post it twice. Without
    ``skip_if_on_head`` a failed lookup only costs the round number. ``prior_reviews`` are the REST reviews the
    caller already read in full. ``handled_refs`` are the review-body claims this summary verified. A post the
    egress filter blocked counts as failed. Never raises.
    """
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
    except Exception:  # noqa: BLE001 (adapter raises AdapterError/ValueError too; handled by the dedup rule below)
        log.warning("review_threads.round_lookup_failed", pr=pr_number, exc_info=True)
        if skip_if_on_head and head_sha:
            return SUMMARY_FAILED

    body = format_address_summary(
        rows,
        head_sha=head_sha,
        round_no=round_no,
        pushed=pushed,
        ci_line=ci_line,
        docs_only=docs_only,
        handled_refs=handled_refs,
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


@dataclass
class CycleResult:
    """The pipeline's finished address cycle: whether it succeeded, a one-line summary, and the thread counts."""

    success: bool
    summary: str
    summary_posted: bool
    replied: int = 0
    resolved: int = 0


async def finish_address_cycle(
    *,
    adapter: TaskAdapter,
    repo: str,
    pr_number: int,
    github_user: str | None,
    head_sha: str | None,
    head_moved: bool,
    thread_ids: list[str],
    findings: list[dict],
    summary_already_posted: bool = False,
    ci_line: str | None = None,
) -> CycleResult:
    """Reply to and resolve a pipeline cycle's addressed threads and post its summary marker.

    Threads are touched only when the cycle's fixes reached the remote branch (``head_moved``). The marker is
    posted for every cycle, including one that changed nothing (rendered as "No changes were pushed"): it is
    what ``pipeline.max_address_review_cycles`` counts. A summary an earlier attempt of this cycle posted
    (``summary_already_posted``, or SOVA's marker already on a moved head) is not posted twice. The reviews are
    read in full (one retry). When they cannot be, a moved head's summary is not posted and the cycle fails, since
    a resumed run whose earlier post succeeded would otherwise post a second marker and burn a round of the
    budget; an unmoved head's summary still posts (it never deduplicates), its round read through the adapter.
    """
    sova_login = await resolve_sova_login(github_user)
    writes: list[ThreadWrite] = []
    if head_moved and head_sha and thread_ids:
        writes = await _reply_and_resolve_cycle(repo, pr_number, github_user, head_sha, thread_ids, sova_login)
    replied = sum(1 for w in writes if w.replied)
    resolved = sum(1 for w in writes if w.resolved)
    failed = {w.thread_id for w in writes if w.failed}
    if writes:
        log.info("review_threads.threads_resolved", replied=replied, resolved=resolved, failed=len(failed))

    if summary_already_posted:
        log.info("review_threads.summary_already_posted", pr=pr_number)
        status = SUMMARY_ALREADY_POSTED
    else:
        prior = await _read_prior_reviews(repo, pr_number, github_user)
        if prior is None and head_moved:
            summary = "Could not read the PR's reviews, so the address summary was not posted (a rerun retries it)"
            return CycleResult(False, summary, False, replied, resolved)
        status = await post_address_summary(
            adapter,
            pr_number,
            rows=_cycle_rows(findings, failed) if head_moved else [],
            head_sha=head_sha,
            pushed=head_moved,
            ci_line=ci_line,
            skip_if_on_head=head_moved,
            prior_reviews=prior,
            sova_login=sova_login,
            docs_only=head_moved and not findings,
        )
    if status == SUMMARY_FAILED:
        return CycleResult(False, "Could not post address summary", False, replied, resolved)
    parts = [f"{_count(resolved, 'thread')} resolved"] if resolved else []
    if failed:
        parts.append(f"{_count(len(failed), 'thread')} left open (the reply or resolve failed)")
    parts.append("address summary posted")
    return CycleResult(True, ", ".join(parts), True, replied, resolved)


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


async def _read_prior_reviews(repo: str, pr_number: int, github_user: str | None) -> list[dict] | None:
    """Every review on the PR, read in full with one retry; None when they could not be read.

    Read through :func:`fetch_pr_reviews`, which reports a failed read as None, never as an empty review list
    that would miscount the round and miss a summary already on the head.
    """
    for attempt in (1, 2):
        try:
            reviews = await fetch_pr_reviews(repo, pr_number, github_user=github_user)
        except Exception:  # noqa: BLE001 (a gh or environment failure is a failed read and is retried once)
            log.warning("review_threads.prior_reviews_failed", pr=pr_number, attempt=attempt, exc_info=True)
            reviews = None
        if reviews is not None:
            return reviews
    log.warning("review_threads.prior_reviews_unreadable", pr=pr_number)
    return None


async def _reply_and_resolve_cycle(
    repo: str, pr_number: int, github_user: str | None, head_sha: str, thread_ids: list[str], sova_login: str
) -> list[ThreadWrite]:
    """Reply to and resolve a pipeline cycle's threads. A failed thread read counts every thread as not written."""
    from sova.adapters import external_reviews

    try:
        threads = await external_reviews.fetch_review_threads(repo, pr_number, github_user=github_user)
        if threads is None:
            log.warning("review_threads.thread_fetch_failed", pr=pr_number)
            return [ThreadWrite(t, replied=False) for t in thread_ids]
        by_id = {str(t["id"]): t for t in threads if t.get("id")}
        body = format_thread_reply(head_sha)
        return await reply_and_resolve(
            ((t, body) for t in thread_ids),
            by_id,
            head_sha=head_sha,
            github_user=github_user,
            sova_login=sova_login,
        )
    except Exception:  # noqa: BLE001 (thread resolution is best effort; the summary must still post)
        log.warning("review_threads.thread_resolution_failed", pr=pr_number, exc_info=True)
        return [ThreadWrite(t, replied=False) for t in thread_ids]


def _cycle_rows(findings: list[dict], failed_threads: set[str]) -> list[dict]:
    """The cycle's summary rows, with a finding whose thread could not be replied to or resolved shown open."""
    if not failed_threads:
        return findings
    return [
        {**f, "action": "Open: the thread reply or resolve failed."} if f.get("thread_id") in failed_threads else f
        for f in findings
    ]


# ---------------------------------------------------------------------------
# Bot-review dismissal
# ---------------------------------------------------------------------------

DISMISS_MESSAGE = "Findings verified as fixed at the current head with passing CI. See the Address Review summary."


@dataclass
class DismissOutcome:
    dismissed: list[int] = field(default_factory=list)
    kept: list[dict] = field(default_factory=list)
    failed: list[int] = field(default_factory=list)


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
        if not thread.get("id") or not thread.get("isResolved"):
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
) -> DismissOutcome:
    """Dismiss each authorized bot CHANGES_REQUESTED review whose every finding is verified, on passing CI.

    A human review is never dismissed, whatever was authorized. A review stays active while CI is not passing
    on the verified head or while any of its findings is declined, pending or unverified.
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
                f"message={DISMISS_MESSAGE}",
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
    "needs_input": "Needs input (open)",
}


@dataclass
class FinishOutcome:
    """What a ``sova finish-address`` call did: handled findings, remaining work, failed writes."""

    head: str
    ci: dict
    handled: list[dict] = field(default_factory=list)
    remaining: list[dict] = field(default_factory=list)
    failed: list[dict] = field(default_factory=list)
    summary: str = ""
    dismissed: list[int] = field(default_factory=list)
    kept_reviews: list[dict] = field(default_factory=list)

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
        | {f"thread:{t}" for t in snapshot.threads}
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


def _row(finding: ReviewFinding, action: str) -> dict:
    who = f"{_excerpt(finding.author, 40)}: " if finding.author else ""
    return {
        # Reviewer text and file names are untrusted: no marker, mention, link or markup rides into SOVA's summary.
        "file": _HTML_COMMENT_RE.sub("", finding.path).replace("`", "'"),
        "line": finding.line or finding.original_line,
        "description": who + _excerpt(finding.body),
        "action": action,
    }


def _thread_replies(
    findings: Iterable[ReviewFinding], effective: dict[str, Disposition], head_sha: str
) -> list[tuple[str, str]]:
    """(thread id, reply body) for every open thread whose disposition is verified."""
    replies: list[tuple[str, str]] = []
    for finding in findings:
        disposition = effective.get(finding.ref)
        if finding.kind == "thread" and disposition is not None and disposition.verified:
            replies.append(
                (finding.thread_id, format_thread_reply(head_sha, status=disposition.status, text=disposition.reply))
            )
    return replies


def _record_finding(
    outcome: FinishOutcome, finding: ReviewFinding, disposition: Disposition | None, write: ThreadWrite | None
) -> str:
    """Record one finding as handled, remaining or failed in ``outcome``; return its summary action."""
    if disposition is None:
        outcome.remaining.append({"ref": finding.ref, "reason": "unprocessed", "url": finding.url})
        return "Open: not processed yet."
    if write is not None and write.failed:
        step = "reply" if write.replied is False else "resolve"
        outcome.failed.append({"ref": finding.ref, "action": step, "error": f"{step} failed"})
        outcome.remaining.append({"ref": finding.ref, "reason": f"{step} failed", "url": finding.url})
        return f"Open: the {step} failed."
    if disposition.verified:
        outcome.handled.append(
            {
                "ref": finding.ref,
                "status": disposition.status,
                "evidence": disposition.evidence,
                "replied": bool(write and write.replied),
                "resolved": bool(write and write.resolved),
            }
        )
        return _ACTIONS[disposition.status].format(short=outcome.head[:7])
    return _record_open_decision(outcome, finding.ref, disposition, url=finding.url)


def _record_open_decision(outcome: FinishOutcome, ref: str, disposition: Disposition, **extra: object) -> str:
    """Record a declined or needs-input decision as remaining work; return its summary action."""
    outcome.remaining.append({"ref": ref, "reason": disposition.status, "evidence": disposition.evidence, **extra})
    # The evidence stays in the run record; only the optional short reply note is public.
    note = _short_text(disposition.reply, 100)
    return f"{_ACTIONS[disposition.status]}: {note}" if note else f"{_ACTIONS[disposition.status]}."


def _record_repeat_failed(outcome: FinishOutcome, finding: ReviewFinding) -> str:
    """Record a summary entry whose restated finding could not be written: it stays open with it."""
    outcome.remaining.append({"ref": finding.ref, "reason": "repeated finding not written", "url": finding.url})
    return "Open: the reply or resolve of the finding it repeats failed."


def _open_finding_action(
    outcome: FinishOutcome,
    finding: ReviewFinding,
    disposition: Disposition | None,
    write: ThreadWrite | None,
    blocked: set[str],
) -> str:
    """Record one open finding's outcome and return its summary action, adding it to ``blocked`` on a failed write.

    A summary entry repeating a finding whose write failed stays open with it.
    """
    if finding.kind == "summary" and finding.duplicate_of in blocked:
        blocked.add(finding.ref)
        return _record_repeat_failed(outcome, finding)
    if write is not None and write.failed:
        blocked.add(finding.ref)
    return _record_finding(outcome, finding, disposition, write)


def _record_open(
    outcome: FinishOutcome,
    findings: Iterable[ReviewFinding],
    effective: dict[str, Disposition],
    written: Iterable[ThreadWrite],
) -> tuple[list[dict], set[str], set[str]]:
    """Record every open finding; return the summary rows, the blocked refs and the verified body claims.

    A duplicate gets its own summary row only when its outcome differs from the original's.
    """
    writes = {w.thread_id: w for w in written}
    actions: dict[str, str] = {}
    rows: list[dict] = []
    blocked: set[str] = set()
    handled_claims: set[str] = set()
    for finding in findings:
        write = writes.get(finding.thread_id) if finding.kind == "thread" else None
        disposition = effective.get(finding.ref)
        action = _open_finding_action(outcome, finding, disposition, write, blocked)
        actions[finding.ref] = action
        verified_claim = finding.kind == "summary" and disposition is not None and disposition.verified
        if verified_claim and finding.ref not in blocked:
            handled_claims.add(finding.ref)
        if not finding.duplicate_of or action != actions.get(finding.duplicate_of):
            rows.append(_row(finding, action))
    return rows, blocked, handled_claims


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
    ci_passing: bool,
    allow_dismiss: Collection[int] = (),
    still_head: Callable[[], Awaitable[bool]] | None = None,
    amend_round: bool = False,
) -> FinishOutcome:
    """Reply to and resolve verified threads, post the summary, and dismiss what the operator authorized.

    The caller has already rejected a stale or unknown disposition. A finding with no disposition stays open
    and is listed as remaining work. Replies, resolutions and the summary never depend on the CI state; only
    dismissal does, and it waits for ``still_head()`` to confirm, after those writes, that the PR has not
    moved off ``head_sha``. A duplicate gets its own summary row only when its outcome differs from the
    original's, and a summary entry repeating a finding whose write failed stays open with it. The summary is
    one per verified head: a rerun on the same head (a retry, or one that adds dispositions) rewrites that
    summary with every row instead of posting a second round marker, and ``amend_round`` (a rerun on the new
    head a CI fix pushed) moves the round's summary to this head (:func:`_publish_summary`).
    """
    outcome = FinishOutcome(head=head_sha, ci=ci)
    effective = effective_dispositions(snapshot.findings, dispositions)
    replies = _thread_replies(snapshot.findings, effective, head_sha)
    written = await reply_and_resolve(
        replies, snapshot.threads, head_sha=head_sha, github_user=github_user, sova_login=snapshot.sova_login
    )
    rows, blocked, handled_claims = _record_open(outcome, snapshot.findings, effective, written)

    closed_rows, replied_now = await _record_closed(outcome, snapshot, dispositions, github_user=github_user)
    rows.extend(closed_rows)
    retired = {f.ref for f in snapshot.retired}
    handled_claims |= {d.ref for d in dispositions if d.verified and d.ref in retired}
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
        amend_round=amend_round,
    )
    if allow_dismiss and still_head is not None and not await still_head():
        outcome.kept_reviews = [{"review_id": r, "reason": "the PR head moved during the call"} for r in allow_dismiss]
    elif allow_dismiss:
        result = await dismiss_verified_reviews(
            repo,
            pr_number,
            github_user=github_user,
            snapshot=snapshot,
            dispositions=dispositions,
            ci_passing=ci_passing,
            allow_dismiss=allow_dismiss,
            failed_refs={f["ref"] for f in outcome.failed} | blocked,
            replied=replied_now,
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
    amend_round: bool,
) -> str:
    """Post this round's summary, or rewrite the one SOVA already posted for it. Returns posted, updated or failed.

    One summary per verified head: SOVA's summary already on ``head_sha`` is rewritten with this call's rows.
    With ``amend_round`` and none on the head yet, SOVA's latest summary (this round's, posted before a CI fix
    moved the head) is rewritten and re-anchored to ``head_sha`` instead of posting another marker, which
    ``pipeline.max_address_review_cycles`` would count as another round. A rewritten summary keeps its round
    number and the claims it verified before, unless this call gave one of them a declined or needs-input
    decision. The snapshot read every review page (or the call stopped before any write), so the lookup never
    rests on a partial list.
    """
    ours = [r for r in snapshot.reviews if _is_sova_summary(r, snapshot.sova_login) and isinstance(r.get("id"), int)]
    position = next(
        (i for i in range(len(ours) - 1, -1, -1) if _summary_matches(str(ours[i].get("body") or ""), head_sha)), None
    )
    if position is None and amend_round and ours:
        position = len(ours) - 1
    if position is None:
        return await post_address_summary(
            adapter,
            pr_number,
            rows=rows,
            head_sha=head_sha,
            ci_line=ci_line,
            skip_if_on_head=True,
            prior_reviews=snapshot.reviews,
            sova_login=snapshot.sova_login,
            handled_refs=handled,
        )
    target = ours[position]
    kept = parse_handled_refs(str(target.get("body") or "")) - unverified
    body = format_address_summary(
        rows, head_sha=head_sha, round_no=position + 1, ci_line=ci_line, handled_refs=handled | kept
    )
    return await _update_summary(repo, pr_number, target["id"], body, github_user)


async def _reply_only(thread_id: str, body: str, github_user: str | None) -> bool:
    """Post one reply on an already-resolved thread, without touching its resolution. Never raises."""
    from sova.adapters import external_reviews

    try:
        return bool(await external_reviews.reply_to_review_thread(thread_id, body, github_user=github_user))
    except Exception:  # noqa: BLE001 (any gh or network error fails only this reply; the rest go on)
        log.warning("review_threads.thread_write_failed", thread_id=thread_id, exc_info=True)
        return False


async def _closed_action(
    outcome: FinishOutcome,
    d: Disposition,
    *,
    earlier_round: bool,
    thread: dict | None,
    github_user: str | None,
    replied: set[str],
) -> str:
    """Record one closed finding's disposition and return its summary action.

    ``thread`` is the resolved thread to reply on (its last word is not a SOVA reply), else ``None``; a reply
    that lands adds the ref to ``replied``.
    """
    note = "reported in an earlier round" if earlier_round else "thread already resolved"
    entry = {"ref": d.ref, "status": d.status, "evidence": d.evidence, "note": note}
    if not d.verified:
        return _record_open_decision(outcome, d.ref, d, note=note)
    if earlier_round:
        outcome.handled.append(entry)
        return "Already reported as fixed."
    if thread is not None:
        body = format_thread_reply(outcome.head, status=d.status, text=d.reply)
        if not await _reply_only(str(thread["id"]), body, github_user):
            outcome.failed.append({"ref": d.ref, "action": "reply", "error": "reply failed"})
            outcome.remaining.append({**entry, "reason": "reply failed"})
            return "Resolved, but the reply failed."
        replied.add(d.ref)
        entry = {**entry, "replied": True}
    outcome.handled.append(entry)
    return _ACTIONS[d.status].format(short=outcome.head[:7])


async def _record_closed(
    outcome: FinishOutcome, snapshot: ReviewSnapshot, dispositions: Iterable[Disposition], *, github_user: str | None
) -> tuple[list[dict], set[str]]:
    """Record the dispositions of findings that are no longer open; return their summary rows and the replied refs.

    A thread resolved by an earlier run or a person, or a body claim an earlier round's summary verified. A
    verified decision on a resolved thread whose last word is not a SOVA reply gets the one short reply (never
    a re-resolve), so the fix is stated on the thread and the thread counts as verified for dismissal; until that
    reply lands, a thread someone else closed does not. A declined or needs-input decision is remaining work
    wherever the finding stands.
    """
    open_refs = {f.ref for f in snapshot.findings}
    retired = {f.ref: f for f in snapshot.retired}
    rows: list[dict] = []
    replied: set[str] = set()
    for d in dispositions:
        if d.ref in open_refs:
            continue
        thread = snapshot.threads.get(d.ref.removeprefix("thread:")) if d.ref.startswith("thread:") else None
        finding = retired.get(d.ref) or (_thread_finding(thread, snapshot.sova_login) if thread else None)
        reply_thread = thread if thread is not None and not _is_sova_reply(thread, snapshot.sova_login) else None
        action = await _closed_action(
            outcome, d, earlier_round=d.ref in retired, thread=reply_thread, github_user=github_user, replied=replied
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
) -> DismissOutcome:
    """Dismiss the authorized bot reviews whose every finding, open or resolved, is verified.

    An open finding needs a verified disposition. A resolved thread still belongs to its review: it is verified
    only by a SOVA reply on it or its reviewer's own resolution (:func:`resolved_thread_evidence`), or by the
    reply this call just posted on it (``replied``), never by a disposition alone; a thread a person closed with
    no SOVA reply keeps the review, and so does any declined or needs-input decision. A summary entry follows the
    finding it restates (:func:`verified_for_dismissal`), and every ``failed_refs`` finding keeps its review.
    """
    effective = effective_dispositions(snapshot.findings, dispositions)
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
