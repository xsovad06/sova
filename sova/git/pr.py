"""Pull request management via gh CLI."""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Collection
from dataclasses import dataclass, field
from datetime import date
from enum import StrEnum
from urllib.parse import urlparse

from sova.utils.gh import closing_pattern_for, is_bot_author, resolve_gh_env
from sova.utils.logging import get_logger
from sova.utils.markdown import extract_section
from sova.utils.shell import ShellResult, run

log = get_logger(component="git.pr")

_FIND_PR_CACHE_TTL = 90.0  # seconds
_find_pr_cache: dict[tuple[str, str, str], tuple[float, PRInfo | None]] = {}
_SEARCH_FAILED = object()

# Short on purpose: a closed PR can be reopened, and a longer TTL would keep a
# stale "not open" answer alive.
_PR_OPEN_CACHE_TTL = 30.0  # seconds
# A merged PR is terminal and cannot reopen, so repeating its lookup can never change the answer.
_PR_MERGED_CACHE_TTL = 3600.0  # seconds
_PR_OPEN_CACHE_MAX = 256  # entries; expired ones are evicted on write once the dict passes this
# Value is (expiry on the monotonic clock, state): the TTL depends on the state.
_pr_open_cache: dict[tuple[str, str, int], tuple[float, PROpenState]] = {}

# ``gh pr list --limit`` for list_open_prs(): a list this long may be truncated.
OPEN_PR_LIST_LIMIT = 100


def _track_gh_rate_limit(result: ShellResult, github_user: str = "") -> None:
    """Record rate limit state from a gh CLI call into the global tracker."""
    from sova.supervisor.github_quota import track_rate_limit

    track_rate_limit(result, github_user)


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


class CheckStatus(StrEnum):
    """GitHub Actions check run status."""

    QUEUED = "QUEUED"
    IN_PROGRESS = "IN_PROGRESS"
    COMPLETED = "COMPLETED"


class CheckConclusion(StrEnum):
    """GitHub Actions check run conclusion."""

    SUCCESS = "SUCCESS"
    FAILURE = "FAILURE"
    NEUTRAL = "NEUTRAL"
    CANCELLED = "CANCELLED"
    TIMED_OUT = "TIMED_OUT"
    ACTION_REQUIRED = "ACTION_REQUIRED"
    SKIPPED = "SKIPPED"


@dataclass
class PRInfo:
    """Minimal PR info returned after creation."""

    number: int
    url: str
    branch: str = ""
    author_login: str = ""

    @classmethod
    def from_gh_json(cls, pr: dict) -> "PRInfo":
        """Build PRInfo from a gh CLI JSON dict."""
        number = pr.get("number")
        if number is None:
            raise ValueError(f"PR JSON missing required 'number' field: {pr!r}")
        author = pr.get("author")
        author_login = author.get("login", "") if isinstance(author, dict) else ""
        return cls(
            number=number,
            url=pr.get("url", ""),
            branch=pr.get("headRefName", "") or "",
            author_login=author_login,
        )


@dataclass
class PRStatus:
    """Current status of a pull request."""

    number: int
    state: str
    mergeable: str
    review_decision: str
    url: str
    title: str
    merge_state: str = ""  # GitHub mergeStateStatus: CLEAN|BEHIND|BLOCKED|DIRTY|UNSTABLE|HAS_HOOKS|DRAFT|UNKNOWN

    @property
    def is_mergeable(self) -> bool:
        return self.mergeable == "MERGEABLE"

    @property
    def is_approved(self) -> bool:
        return self.review_decision == "APPROVED"


@dataclass
class CICheck:
    """A single CI check result."""

    name: str
    status: CheckStatus
    conclusion: CheckConclusion | None
    details_url: str
    started_at: str = ""  # ISO time on GitHub's clock, "" when the lookup that built it does not report one
    completed_at: str = ""  # the same, for the time it finished

    @property
    def is_completed(self) -> bool:
        return self.status == CheckStatus.COMPLETED

    @property
    def is_passed(self) -> bool:
        return self.is_completed and self.conclusion == CheckConclusion.SUCCESS

    @property
    def is_failed(self) -> bool:
        return self.is_completed and self.conclusion in (
            CheckConclusion.FAILURE,
            CheckConclusion.TIMED_OUT,
            CheckConclusion.ACTION_REQUIRED,
        )


# ---------------------------------------------------------------------------
# PR operations
# ---------------------------------------------------------------------------


async def create_pr(
    *,
    title: str,
    body: str,
    base: str,
    head: str,
    repo: str,
    github_user: str = "",
) -> PRInfo:
    """Create a pull request via gh CLI and return its info."""
    log.info("git.create_pr", title=title[:80], base=base, head=head)

    env = await resolve_gh_env(github_user)
    result = await run(
        "gh",
        "pr",
        "create",
        "--repo",
        repo,
        "--title",
        title,
        "--body",
        body,
        "--base",
        base,
        "--head",
        head,
        env=env,
    )
    _track_gh_rate_limit(result, github_user)

    if not result.success:
        raise RuntimeError(f"Failed to create PR: {result.stderr[:200]}")

    pr_url = result.stdout.strip()
    try:
        pr_number = int(pr_url.rstrip("/").split("/")[-1])
    except (ValueError, IndexError) as exc:
        raise RuntimeError(f"Failed to parse PR number from: {pr_url}") from exc

    return PRInfo(number=pr_number, url=pr_url)


async def assign_pr(pr_number: int, *, assignee: str, repo: str, github_user: str = "") -> None:
    """Assign a pull request to a user via gh CLI."""
    log.info("git.assign_pr", pr=pr_number, assignee=assignee)
    env = await resolve_gh_env(github_user)
    result = await run(
        "gh",
        "pr",
        "edit",
        str(pr_number),
        "--repo",
        repo,
        "--add-assignee",
        assignee,
        env=env,
    )
    _track_gh_rate_limit(result, github_user)
    if not result.success:
        log.warning("git.assign_pr.failed", pr=pr_number, stderr=result.stderr[:200])


class PRLookupError(RuntimeError):
    """A GitHub PR lookup or listing that could not be confirmed.

    Distinct from an empty result ("no PR found", "no open PRs"): the call failed or its output was
    unreadable, so the negative result is not trustworthy. Raised by :func:`find_pr_for_issue_checked`
    (every underlying search failed, or a quota-forced skip) and by ``list_open_prs(raise_on_error=True)``,
    and passed on by ``list_open_prs_with_state(raise_on_error=True)`` and ``/api/prs/open``.
    """


async def _find_pr_for_issue_impl(
    issue_num: str, *, repo: str, env: dict[str, str], github_user: str
) -> tuple[PRInfo | None, bool]:
    """Search for an open PR linked to an issue. Returns (result, failed).

    ``failed=True`` means the search could not be confirmed one way or the
    other (shell/API failure, or a quota-forced skip) and the accompanying
    ``None`` must not be read as "confirmed no PR".
    """
    body_result = await _search_prs_by_body(issue_num, repo=repo, env=env, github_user=github_user)
    if isinstance(body_result, PRInfo):
        return body_result, False

    from sova.supervisor.github_quota import get_github_quota_tracker

    if get_github_quota_tracker(github_user).should_skip():
        return None, True

    branch_result = await _search_prs_by_branch(issue_num, repo=repo, env=env, github_user=github_user)
    if isinstance(branch_result, PRInfo):
        return branch_result, False

    # Confirmed empty only when both searches actually succeeded: a PR linked
    # only via body text is invisible to the branch search and vice versa, so
    # either one failing leaves the other's empty result unconfirmed.
    body_ok = body_result is not _SEARCH_FAILED
    branch_ok = branch_result is not _SEARCH_FAILED
    if body_ok and branch_ok:
        return None, False
    return None, True


async def _find_pr_for_issue_cached(
    issue_id: str, *, repo: str, github_user: str, raise_on_failure: bool, trust_cached_miss: bool = True
) -> PRInfo | None:
    """Shared cache/lookup path for find_pr_for_issue() and find_pr_for_issue_checked().

    Only a confirmed result (found or confirmed-empty) is cached; a failed
    lookup is never cached, so the next call re-checks rather than treating
    the failure as a stable 90s negative result.
    """
    issue_num = issue_id.lstrip("#").strip()
    cache_key = (repo, github_user, issue_num)
    now = time.monotonic()
    cached = _find_pr_cache.get(cache_key)
    if cached and (now - cached[0]) < _FIND_PR_CACHE_TTL and (trust_cached_miss or cached[1] is not None):
        return cached[1]

    log.info("git.find_pr_for_issue", issue=issue_id, repo=repo)
    env = await resolve_gh_env(github_user)
    result, failed = await _find_pr_for_issue_impl(issue_num, repo=repo, env=env, github_user=github_user)
    if failed:
        if raise_on_failure:
            raise PRLookupError(f"Could not confirm PR lookup for issue {issue_id!r} in repo {repo!r}")
        return None

    _find_pr_cache[cache_key] = (now, result)
    return result


async def find_pr_for_issue(issue_id: str, *, repo: str, github_user: str = "") -> PRInfo | None:
    """Find an open PR linked to an issue via gh CLI search.

    Searches for PRs whose body contains 'Closes #N' (or variants), whose
    branch name matches, or whose body's own ``## Issue`` section contains
    'Part of #N' (see :func:`_match_pr_results`), and verifies the match to
    avoid false positives from free-text search. Falls back to branch name
    search for JIRA issues where the body contains 'PROJ-N' instead of
    '#N'.

    Returns ``None`` both when no PR is found and when the lookup itself
    failed; use :func:`find_pr_for_issue_checked` when the caller must
    distinguish the two.
    """
    return await _find_pr_for_issue_cached(issue_id, repo=repo, github_user=github_user, raise_on_failure=False)


async def find_pr_for_issue_checked(
    issue_id: str, *, repo: str, github_user: str = "", trust_cached_miss: bool = True
) -> PRInfo | None:
    """Like :func:`find_pr_for_issue`, but raises :class:`PRLookupError` instead of
    silently returning ``None`` when the lookup could not be confirmed. Shares
    the same 90-second TTL cache, so no new uncached GitHub API call is added.
    With ``trust_cached_miss=False`` a cached "no PR" is looked up again (a found PR is still reused), for a
    caller that acts destructively on "no PR".
    """
    return await _find_pr_for_issue_cached(
        issue_id, repo=repo, github_user=github_user, raise_on_failure=True, trust_cached_miss=trust_cached_miss
    )


async def _search_prs_by_body(
    issue_num: str, *, repo: str, env: dict[str, str], github_user: str = ""
) -> PRInfo | None | object:
    """Return PRInfo on match, None on successful empty search, _SEARCH_FAILED on API error."""
    result = await run(
        "gh",
        "pr",
        "list",
        "--repo",
        repo,
        "--state",
        "open",
        "--search",
        f"#{issue_num} in:body",
        "--json",
        "number,url,body,headRefName,author",
        "--limit",
        "5",
        env=env,
    )
    _track_gh_rate_limit(result, github_user)
    if not result.success:
        log.warning("git.find_pr_for_issue.body_search_failed", stderr=result.stderr[:200])
        return _SEARCH_FAILED

    return _match_pr_results(result.stdout, issue_num)


async def _search_prs_by_branch(
    issue_num: str, *, repo: str, env: dict[str, str], github_user: str = ""
) -> PRInfo | None | object:
    """Return PRInfo on match, None only when every prefix lookup succeeds with no match,
    _SEARCH_FAILED if any prefix lookup fails (a confirmed negative requires all three:
    a match on an unchecked prefix would otherwise be missed)."""

    async def _lookup(prefix: str) -> PRInfo | None | object:
        result = await run(
            "gh",
            "pr",
            "list",
            "--repo",
            repo,
            "--state",
            "open",
            "--head",
            f"{prefix}{issue_num}",
            "--json",
            "number,url,body,headRefName,author",
            "--limit",
            "1",
            env=env,
        )
        _track_gh_rate_limit(result, github_user)
        if not result.success:
            return _SEARCH_FAILED
        try:
            prs = json.loads(result.stdout)
        except json.JSONDecodeError:
            return _SEARCH_FAILED
        if prs:
            return PRInfo.from_gh_json(prs[0])
        return None

    results = await asyncio.gather(*(_lookup(prefix) for prefix in ("feat/issue-", "fix/issue-", "issue-")))
    found = next((r for r in results if isinstance(r, PRInfo)), None)
    if found:
        return found
    if any(r is _SEARCH_FAILED for r in results):
        return _SEARCH_FAILED
    return None


def _match_pr_results(stdout: str, issue_num: str) -> PRInfo | None | object:
    try:
        prs = json.loads(stdout)
    except json.JSONDecodeError:
        return _SEARCH_FAILED

    closing_pattern = closing_pattern_for(issue_num)
    # "part of" is SOVA's own deterministic marker for a PR that only
    # partially satisfies an issue's acceptance criteria
    # (sova/core/steps/_pr_body.py); it still links the PR for dedup purposes,
    # just without auto-closing the issue on merge. Ranked below the closing
    # keywords and the branch name, not folded into one pattern with them:
    # this repo also uses "Part of #N" for epic linkage, so a sub-issue's PR
    # that merely mentions its epic that way must not be mistaken for the
    # epic's own PR while a stronger signal (a closing keyword or this
    # PR's branch name) is available on some other PR in the result set.
    # The match is additionally required to be inside the PR body's own
    # "## Issue" section, not anywhere in the body: that is the heading
    # compose_body() always renders this PR's own closing decision under, so
    # an epic merely mentioned elsewhere (e.g. "## Summary") never qualifies,
    # which is what makes find_pr_for_issue(<epic>) safe to call for an
    # epic that is only tracked, never itself implemented by any PR.
    part_of_pattern = re.compile(rf"part of\s+#?{re.escape(issue_num)}\b", re.IGNORECASE)
    branch_pattern = f"issue-{issue_num}"

    part_of_match: dict | None = None
    for pr in prs:
        body = pr.get("body", "") or ""
        head = pr.get("headRefName", "") or ""
        if closing_pattern.search(body) or branch_pattern in head:
            return PRInfo.from_gh_json(pr)
        if part_of_match is None and part_of_pattern.search(extract_section(body, "Issue")):
            part_of_match = pr

    return PRInfo.from_gh_json(part_of_match) if part_of_match is not None else None


async def list_open_prs(
    *, repo: str, github_user: str = "", author: str | None = None, raise_on_error: bool = False
) -> list[dict]:
    """List open PRs (up to ``OPEN_PR_LIST_LIMIT``) with metadata via a single gh CLI call.

    A failed or unparseable call returns ``[]``, which looks the same as "no open PRs";
    pass ``raise_on_error=True`` to get a :class:`PRLookupError` instead.
    """
    env = await resolve_gh_env(github_user)
    cmd: list[str] = [
        "gh",
        "pr",
        "list",
        "--repo",
        repo,
        "--state",
        "open",
        "--json",
        "number,title,headRefName,headRefOid,url,reviewDecision,isDraft,author,"
        "labels,createdAt,updatedAt,body,state,statusCheckRollup,mergeable,mergeStateStatus,"
        "latestReviews,closingIssuesReferences,"
        "additions,deletions,changedFiles,assignees",
        "--limit",
        str(OPEN_PR_LIST_LIMIT),
    ]
    if author:
        cmd.extend(["--author", author])
    result = await run(*cmd, env=env)
    _track_gh_rate_limit(result, github_user)
    if not result.success:
        log.warning("git.list_open_prs.failed", stderr=result.stderr[:200])
        if raise_on_error:
            raise PRLookupError(f"Could not list open PRs in repo {repo!r}")
        return []

    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError:
        log.warning("git.list_open_prs.parse_failed", stdout=result.stdout[:200], exc_info=True)
        if raise_on_error:
            raise PRLookupError(f"Could not parse the open PR list for repo {repo!r}") from None
        return []


# Merged PRs read for the Work board's "done today"; a day with more merges is read in part.
MERGED_PR_LIST_LIMIT = 100
# What the board needs of each merged PR; a caller that only counts asks for less (bodies dominate the payload).
MERGED_PR_FIELDS = "number,title,url,mergedAt,body,headRefName,closingIssuesReferences,author,assignees"


async def list_merged_prs_since(
    *,
    repo: str,
    since: date,
    github_user: str = "",
    limit: int = MERGED_PR_LIST_LIMIT,
    fields: str = MERGED_PR_FIELDS,
) -> list[dict]:
    """PRs merged on or after the calendar day ``since`` (GitHub compares the day in UTC), newest first.

    At most ``limit`` PRs come back (a result of exactly ``limit`` may be cut short), each with the ``--json``
    ``fields``. A caller needing a deadline shorter than the shell default wraps the call in ``asyncio.timeout()``:
    cancellation kills the ``gh`` process group.

    The day is a coarse filter: callers cut at the exact instant with each PR's ``mergedAt``. A failed or
    unparseable call raises :class:`PRLookupError`, never ``[]``, so an outage does not read as "nothing merged".
    """
    env = await resolve_gh_env(github_user)
    result = await run(
        "gh",
        "pr",
        "list",
        "--repo",
        repo,
        "--state",
        "merged",
        "--search",
        f"merged:>={since.isoformat()}",
        "--json",
        fields,
        "--limit",
        str(limit),
        env=env,
    )
    _track_gh_rate_limit(result, github_user)
    if not result.success:
        log.warning("git.list_merged_prs.failed", stderr=result.stderr[:200])
        raise PRLookupError(f"Could not list merged PRs in repo {repo!r}")
    try:
        prs = json.loads(result.stdout)
    except json.JSONDecodeError:
        log.warning("git.list_merged_prs.parse_failed", stdout=result.stdout[:200], exc_info=True)
        raise PRLookupError(f"Could not parse the merged PR list for repo {repo!r}") from None
    if not isinstance(prs, list):
        raise PRLookupError(f"Unexpected merged PR list for repo {repo!r}")
    return prs


@dataclass
class PRReviewData:
    """Per-PR review signals batched from a single GraphQL call.

    ``unresolved_thread_ids`` are the GraphQL node ids of the threads still open, so a caller can tell which are open
    and not only how many: one thread resolved and one raised since leave the counts as they were.

    ``bot_cr_commit_sha`` is the commit SHA of the most recently submitted bot
    CHANGES_REQUESTED review with a known commit oid (empty if none). Kept for
    backward compatibility / display purposes; it is NOT sufficient on its own
    to decide supersession when multiple bots have outstanding CR reviews.

    ``bot_cr_superseded`` is the authoritative signal: True only when every
    distinct bot with a currently-outstanding CHANGES_REQUESTED review has a
    known (non-empty) commit oid that differs from ``head_sha``. If any bot's
    latest CR review has an unknown/empty oid, this is False regardless of the
    other bots (fail closed on the unknown one), since GitHub does not
    auto-dismiss bot reviews on push and an unresolvable bot's status relative
    to head cannot be determined.

    ``standing_cr_reviews`` is every author's standing CHANGES_REQUESTED review
    from ``latestOpinionatedReviews``, or None when that window is truncated and
    holds none (a truncated non-empty list may be incomplete, but still blocks). It
    includes authors without write access, whom ``reviewDecision`` ignores (the
    query leaves ``writersOnly`` at its default, false). ``latestReviews`` cannot
    replace it: a bot's later COMMENTED thread reply hides the change request there.

    ``review_history`` is the last 100 reviews (any state, including DISMISSED
    and COMMENT), each as ``{"state", "body", "submitted_at", "edited_at", "author"}``
    (``edited_at`` is when its body was last rewritten, ``""`` for never, and
    ``author`` the review's lowercased GitHub login, or ``""`` when GitHub
    did not resolve one), for
    ``sova.work.verdict.parse_review_history()`` to scan for
    SOVA markers. Fetched in the same GraphQL call as the thread/bot-CR fields
    above so a SOVA verdict costs no extra API round trip. The author is
    required because a SOVA marker is otherwise forgeable by any reviewer who
    can submit a COMMENT review; ``parse_review_history()`` filters on it.

    ``review_history_truncated`` is True when the last-100 window (the
    GraphQL connection maximum for a single page) does not cover the PR's
    full review history (``hasPreviousPage``). A truncated window can drop
    older ``sova-addressed`` markers out of the count, so
    ``resolve_sova_verdict()`` must treat it the same as "could not be looked
    up" rather than report an undercounted ``address_cycles``. Backward
    pagination past this single page is a deliberately deferred follow-up
    (see PR #1145 review discussion): it would add a per-PR GraphQL round
    trip plus an unbounded page-count cap, and 100 reviews already covers
    all but the longest-lived PRs.
    """

    thread_total: int
    thread_resolved: int
    head_sha: str
    bot_cr_commit_sha: str = ""
    bot_cr_superseded: bool = False
    standing_cr_reviews: list[dict] | None = None
    review_history: list[dict] = field(default_factory=list)
    review_history_truncated: bool = False
    unresolved_thread_ids: list[str] = field(default_factory=list)


async def _fetch_pr_review_data(
    pr_numbers: list[int],
    *,
    repo: str,
    github_user: str = "",
) -> dict[int, PRReviewData | None] | None:
    """Single batched GraphQL call for review threads, head SHA, and bot CR reviews.

    Returns None on total API/parse failure (every PR unknown). A per-PR value
    of None means that PR's alias was missing or null in the response (e.g. a
    PR force-deleted mid-query), distinct from a genuinely-empty result.
    """
    if not pr_numbers:
        return {}

    owner, name = repo.split("/", 1)
    aliases = []
    for pr_num in pr_numbers:
        aliases.append(
            f"pr{pr_num}: pullRequest(number:{pr_num}) {{"
            f" headRefOid"
            f" reviewThreads(first:100) {{ totalCount pageInfo {{ hasNextPage }} nodes {{ id isResolved }} }}"
            f" reviews: latestOpinionatedReviews(last:10) {{"
            f" pageInfo {{ hasPreviousPage }}"
            f" nodes {{ state commit {{ oid }} author {{ login __typename }} submittedAt }} }}"
            f" history: reviews(last:100) {{"
            f" pageInfo {{ hasPreviousPage }}"
            f" nodes {{ state body submittedAt lastEditedAt author {{ login }} }} }} }}"
        )

    query = f'{{ repository(owner:"{owner}", name:"{name}") {{ {" ".join(aliases)} }} }}'
    env = await resolve_gh_env(github_user)
    result = await run("gh", "api", "graphql", "-f", f"query={query}", env=env)
    _track_gh_rate_limit(result, github_user)

    if not result.success:
        log.warning("git.review_data.failed", stderr=result.stderr[:200])
        return None

    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError:
        log.warning("git.review_data.parse_failed", exc_info=True)
        return None

    from sova.adapters.external_reviews import DEFAULT_CODERABBIT_AUTHORS

    repo_data = (data.get("data") or {}).get("repository") or {}
    out: dict[int, PRReviewData | None] = {}
    for pr_num in pr_numbers:
        pr_data = repo_data.get(f"pr{pr_num}")
        if pr_data is None:
            out[pr_num] = None
            continue
        threads = pr_data.get("reviewThreads") or {}
        if (threads.get("pageInfo") or {}).get("hasNextPage", False):
            # totalCount covers the full connection but nodes are capped at 100,
            # so a resolved-count diffed against totalCount would silently
            # miscount past that point. Fail closed: treat the whole PR as
            # undetermined rather than report a number that may be wrong.
            log.warning("git.review_data.threads_truncated", pr_number=pr_num)
            out[pr_num] = None
            continue
        total = threads.get("totalCount", 0)
        resolved = sum(1 for n in threads.get("nodes", []) if n.get("isResolved"))
        # An id GitHub did not send counts as an unknown open thread ("") rather than as none.
        unresolved_ids = [str(n.get("id") or "") for n in threads.get("nodes", []) if not n.get("isResolved")]
        head_sha = pr_data.get("headRefOid") or ""

        reviews_conn = pr_data.get("reviews") or {}
        reviews_truncated = (reviews_conn.get("pageInfo") or {}).get("hasPreviousPage", False)
        if reviews_truncated:
            log.warning("git.review_data.reviews_truncated", pr_number=pr_num)

        # latestOpinionatedReviews already yields at most one node per author
        # (their latest APPROVED/CHANGES_REQUESTED review), so this grouping
        # is defense-in-depth rather than a dedup necessity.
        bot_latest_by_login: dict[str, tuple[str, str]] = {}
        standing_cr_reviews: list[dict] = []
        for rev in reviews_conn.get("nodes", []) or []:
            # latestOpinionatedReviews returns each author's latest APPROVED or
            # CHANGES_REQUESTED review; a bot whose latest opinion is now an
            # approval must not be treated as still requesting changes.
            if rev.get("state") != "CHANGES_REQUESTED":
                continue
            standing_cr_reviews.append(rev)
            author = rev.get("author") or {}
            login = (author.get("login") or "").lower()
            # GraphQL bot logins carry no suffix, so __typename decides; the allowlist covers a
            # response without it (CodeRabbit's classic login).
            if not (is_bot_author(author) or login in DEFAULT_CODERABBIT_AUTHORS):
                continue
            sha = (rev.get("commit") or {}).get("oid") or ""
            ts = rev.get("submittedAt") or ""
            prev = bot_latest_by_login.get(login)
            if prev is None or ts > prev[0]:
                bot_latest_by_login[login] = (ts, sha)

        bot_cr_shas = [sha for _, sha in bot_latest_by_login.values()]
        bot_cr_sha = ""
        latest_ts = ""
        for ts, sha in bot_latest_by_login.values():
            if sha and (not bot_cr_sha or ts > latest_ts):
                bot_cr_sha = sha
                latest_ts = ts

        # Superseded only if EVERY bot with an outstanding CR review has a
        # known oid and it differs from head; any unknown oid fails closed.
        # A truncated reviews window (hasPreviousPage) means an older bot CR
        # review may have been pushed out of the last-10 slice while it is
        # still outstanding, so supersession cannot be confirmed either.
        all_known = bool(bot_cr_shas) and all(bool(sha) for sha in bot_cr_shas)
        bot_cr_superseded = not reviews_truncated and all_known and all(sha != head_sha for sha in bot_cr_shas)

        history_conn = pr_data.get("history") or {}
        history_truncated = bool((history_conn.get("pageInfo") or {}).get("hasPreviousPage", False))
        if history_truncated:
            # A SOVA verdict/address cycle older than the last 100 reviews is
            # dropped rather than guessed at; resolve_sova_verdict() treats
            # this flag as "could not be looked up" so the address-cycle
            # budget fails closed instead of under-counting.
            log.warning("git.review_data.history_truncated", pr_number=pr_num)
        review_history = [
            {
                "state": n.get("state") or "",
                "body": n.get("body") or "",
                "submitted_at": n.get("submittedAt") or "",
                "edited_at": n.get("lastEditedAt") or "",
                "author": ((n.get("author") or {}).get("login") or "").lower(),
            }
            for n in history_conn.get("nodes", []) or []
        ]

        out[pr_num] = PRReviewData(
            thread_total=total,
            thread_resolved=resolved,
            head_sha=head_sha,
            bot_cr_commit_sha=bot_cr_sha,
            bot_cr_superseded=bot_cr_superseded,
            standing_cr_reviews=None if reviews_truncated and not standing_cr_reviews else standing_cr_reviews,
            review_history=review_history,
            review_history_truncated=history_truncated,
            unresolved_thread_ids=unresolved_ids,
        )
    return out


async def get_pr_review_data(
    pr_numbers: list[int],
    *,
    repo: str,
    github_user: str = "",
) -> dict[int, PRReviewData | None]:
    """Batch-fetch review threads, head SHA, and bot CR review SHA for multiple PRs.

    Returns {pr_number: PRReviewData}, with None for any PR whose data could
    not be determined (missing from the response, or the whole call failed).
    """
    if not pr_numbers:
        return {}
    data = await _fetch_pr_review_data(pr_numbers, repo=repo, github_user=github_user)
    if data is None:
        return dict.fromkeys(pr_numbers)
    return data


_GET_PR_BRANCH_FAILED_EVENT = "git.get_pr_branch.failed"


async def get_pr_branch(pr_number: int, *, repo: str, github_user: str = "") -> str:
    """Get the head branch name of a PR. Returns empty string on failure."""
    env = await resolve_gh_env(github_user)
    result = await run(
        "gh",
        "pr",
        "view",
        str(pr_number),
        "--repo",
        repo,
        "--json",
        "headRefName",
        env=env,
    )
    _track_gh_rate_limit(result, github_user)
    if not result.success:
        log.warning(_GET_PR_BRANCH_FAILED_EVENT, pr=pr_number, reason="gh_command_failed", stderr=result.stderr[:200])
        return ""
    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError:
        log.warning(_GET_PR_BRANCH_FAILED_EVENT, pr=pr_number, reason="json_decode_failed", stdout=result.stdout[:200])
        return ""
    branch = data.get("headRefName", "") or ""
    if not branch:
        log.warning(_GET_PR_BRANCH_FAILED_EVENT, pr=pr_number, reason="missing_head_ref_name")
    return branch


async def get_pr_author(pr_number: int, *, repo: str, github_user: str = "") -> str:
    """The login that opened a PR, ``""`` when GitHub reports no author.

    Raises RuntimeError when the lookup fails or times out, so a caller can tell "no author" from "unread".
    """
    env = await resolve_gh_env(github_user)
    result = await run("gh", "pr", "view", str(pr_number), "--repo", repo, "--json", "author", env=env)
    _track_gh_rate_limit(result, github_user)
    if not result.success:
        raise RuntimeError(f"Failed to read the author of PR #{pr_number}: {result.stderr[:200]}")
    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Failed to parse PR #{pr_number} response: {result.stdout[:200]}") from exc
    author = data.get("author") if isinstance(data, dict) else None
    return (author.get("login") or "") if isinstance(author, dict) else ""


async def get_pr_head_sha(pr_number: int, *, repo: str, github_user: str = "") -> str:
    """Get the current head commit SHA of a PR. Returns empty string on failure."""
    env = await resolve_gh_env(github_user)
    result = await run(
        "gh",
        "pr",
        "view",
        str(pr_number),
        "--repo",
        repo,
        "--json",
        "headRefOid",
        env=env,
    )
    _track_gh_rate_limit(result, github_user)
    if not result.success:
        return ""
    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError:
        return ""
    return data.get("headRefOid", "") or ""


async def get_pr_base_branch(pr_number: int, *, repo: str, github_user: str = "") -> str:
    """The branch a PR targets. Returns empty string on failure."""
    env = await resolve_gh_env(github_user)
    result = await run("gh", "pr", "view", str(pr_number), "--repo", repo, "--json", "baseRefName", env=env)
    _track_gh_rate_limit(result, github_user)
    if not result.success:
        return ""
    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError:
        return ""
    return data.get("baseRefName", "") or ""


async def get_pr_branch_and_head_sha(pr_number: int, *, repo: str, github_user: str = "") -> tuple[str, str]:
    """Get the head branch name and head commit SHA of a PR in a single API call.

    Returns (branch, head_sha), each an empty string on failure or a missing field.
    """
    env = await resolve_gh_env(github_user)
    result = await run(
        "gh",
        "pr",
        "view",
        str(pr_number),
        "--repo",
        repo,
        "--json",
        "headRefName,headRefOid",
        env=env,
    )
    _track_gh_rate_limit(result, github_user)
    if not result.success:
        return "", ""
    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError:
        return "", ""
    return data.get("headRefName", "") or "", data.get("headRefOid", "") or ""


async def get_pr_status(pr_number: int, *, repo: str, github_user: str = "") -> PRStatus:
    """Get the current status of a pull request."""
    env = await resolve_gh_env(github_user)
    result = await run(
        "gh",
        "pr",
        "view",
        str(pr_number),
        "--repo",
        repo,
        "--json",
        "number,state,mergeable,mergeStateStatus,reviewDecision,url,title",
        env=env,
    )
    _track_gh_rate_limit(result, github_user)

    if not result.success:
        raise RuntimeError(f"Failed to get PR #{pr_number}: {result.stderr[:200]}")

    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Failed to parse PR #{pr_number} response: {result.stdout[:200]}") from exc

    return PRStatus(
        number=data["number"],
        state=data.get("state", ""),
        mergeable=data.get("mergeable", ""),
        review_decision=data.get("reviewDecision", "") or "",
        url=data.get("url", ""),
        title=data.get("title", ""),
        merge_state=data.get("mergeStateStatus") or "",
    )


def _evict_expired_open_states(now: float) -> None:
    """Bound ``_pr_open_cache``: drop expired entries, then the soonest to expire, once it passes the cap."""
    if len(_pr_open_cache) <= _PR_OPEN_CACHE_MAX:
        return
    for key in [k for k, (expires, _) in _pr_open_cache.items() if expires <= now]:
        del _pr_open_cache[key]
    overflow = len(_pr_open_cache) - _PR_OPEN_CACHE_MAX
    if overflow > 0:
        for key in sorted(_pr_open_cache, key=lambda k: _pr_open_cache[k][0])[:overflow]:
            del _pr_open_cache[key]


class PROpenState(StrEnum):
    """Whether a PR is still open. ``UNKNOWN`` means the lookup failed, never "merged"."""

    OPEN = "open"
    NOT_OPEN = "not_open"
    UNKNOWN = "unknown"


def pr_open_state_from_list(pr_number: int, open_prs: Collection[int] | None) -> PROpenState:
    """Classify *pr_number* against an already-fetched open-PR number list, with no GitHub call.

    ``None`` (a failed fetch) is ``UNKNOWN``. An empty list from a successful fetch means no PR is
    open. The caller that fetched the list decides whether it was truncated at ``OPEN_PR_LIST_LIMIT``
    and passes ``None`` then: the length of a list merged with other numbers says nothing about that.
    """
    if open_prs is None:
        return PROpenState.UNKNOWN
    return PROpenState.OPEN if pr_number in open_prs else PROpenState.NOT_OPEN


async def get_pr_open_state(pr_number: int, *, repo: str, github_user: str = "") -> PROpenState:
    """Look up whether a PR is open: one ``get_pr_status()`` call, cached for ``_PR_OPEN_CACHE_TTL``.

    ``MERGED`` and ``CLOSED`` are ``NOT_OPEN``; drafts are still ``OPEN``. A merged result is cached
    for ``_PR_MERGED_CACHE_TTL`` (it is terminal), the others for ``_PR_OPEN_CACHE_TTL``. A lookup
    failure or an unrecognised state is ``UNKNOWN``, logged and never cached, so callers keep their
    current behavior and the next call retries.
    """
    cache_key = (repo, github_user, pr_number)
    now = time.monotonic()
    cached = _pr_open_cache.get(cache_key)
    if cached and now < cached[0]:
        return cached[1]

    try:
        status = await get_pr_status(pr_number, repo=repo, github_user=github_user)
    except (RuntimeError, OSError, KeyError, ValueError):
        # KeyError/ValueError: a malformed gh payload (get_pr_status indexes data["number"]).
        log.warning("git.pr_open_state.lookup_failed", pr=pr_number, repo=repo, exc_info=True)
        return PROpenState.UNKNOWN

    gh_state = status.state.upper()
    if gh_state == "OPEN":
        state, ttl = PROpenState.OPEN, _PR_OPEN_CACHE_TTL
    elif gh_state == "MERGED":
        state, ttl = PROpenState.NOT_OPEN, _PR_MERGED_CACHE_TTL
    elif gh_state == "CLOSED":
        state, ttl = PROpenState.NOT_OPEN, _PR_OPEN_CACHE_TTL
    else:
        # A missing or unexpected state is not proof the PR is gone: failure must not look like merged.
        log.warning("git.pr_open_state.unexpected_state", pr=pr_number, repo=repo, state=status.state)
        return PROpenState.UNKNOWN
    _evict_expired_open_states(now)
    _pr_open_cache[cache_key] = (now + ttl, state)
    return state


async def get_pr_body(pr_number: int, *, repo: str, github_user: str = "") -> str:
    """Fetch a pull request's current body via gh CLI."""
    env = await resolve_gh_env(github_user)
    result = await run("gh", "pr", "view", str(pr_number), "--repo", repo, "--json", "body", env=env)
    _track_gh_rate_limit(result, github_user)

    if not result.success:
        raise RuntimeError(f"Failed to get body for PR #{pr_number}: {result.stderr[:200]}")

    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Failed to parse PR #{pr_number} response: {result.stdout[:200]}") from exc

    return data.get("body", "") or ""


async def get_pr_title_body_state(pr_number: int, *, repo: str, github_user: str = "") -> tuple[str, str, str]:
    """Fetch a pull request's title, body and state (``OPEN``/``CLOSED``/``MERGED``) via gh CLI in one call."""
    env = await resolve_gh_env(github_user)
    result = await run("gh", "pr", "view", str(pr_number), "--repo", repo, "--json", "title,body,state", env=env)
    _track_gh_rate_limit(result, github_user)

    if not result.success:
        raise RuntimeError(f"Failed to get title, body and state for PR #{pr_number}: {result.stderr[:200]}")

    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Failed to parse PR #{pr_number} response: {result.stdout[:200]}") from exc

    return data.get("title", "") or "", data.get("body", "") or "", data.get("state", "") or ""


class EmptyPrBodyError(RuntimeError):
    """A PR body write was refused because the new body is empty or whitespace only (#1724)."""


async def update_pr_body(pr_number: int, *, body: str, repo: str, github_user: str = "") -> None:
    """Overwrite a pull request's body via gh CLI.

    Raises :class:`EmptyPrBodyError` without a ``gh`` call when *body* is empty or whitespace only: a blank body
    drops the PR's closing keyword, so GitHub would no longer close the issue on merge (PR #1715).
    """
    if not body.strip():
        log.warning("git.update_pr_body.empty_refused", pr=pr_number)
        raise EmptyPrBodyError(f"Refusing to write an empty body to PR #{pr_number}")
    log.info("git.update_pr_body", pr=pr_number)
    env = await resolve_gh_env(github_user)
    result = await run("gh", "pr", "edit", str(pr_number), "--repo", repo, "--body", body, env=env)
    _track_gh_rate_limit(result, github_user)

    if not result.success:
        raise RuntimeError(f"Failed to update PR #{pr_number} body: {result.stderr[:200]}")


_GH_STATE_MAP: dict[str, tuple[CheckStatus, CheckConclusion | None]] = {
    "SUCCESS": (CheckStatus.COMPLETED, CheckConclusion.SUCCESS),
    "FAILURE": (CheckStatus.COMPLETED, CheckConclusion.FAILURE),
    "TIMED_OUT": (CheckStatus.COMPLETED, CheckConclusion.TIMED_OUT),
    "ERROR": (CheckStatus.COMPLETED, CheckConclusion.FAILURE),
    "STARTUP_FAILURE": (CheckStatus.COMPLETED, CheckConclusion.FAILURE),
    "PENDING": (CheckStatus.IN_PROGRESS, None),
    "QUEUED": (CheckStatus.QUEUED, None),
    "IN_PROGRESS": (CheckStatus.IN_PROGRESS, None),
    "SKIPPING": (CheckStatus.COMPLETED, CheckConclusion.SKIPPED),
    "SKIPPED": (CheckStatus.COMPLETED, CheckConclusion.SKIPPED),
    "CANCELLED": (CheckStatus.COMPLETED, CheckConclusion.CANCELLED),
    "NEUTRAL": (CheckStatus.COMPLETED, CheckConclusion.NEUTRAL),
    "EXPECTED": (CheckStatus.COMPLETED, CheckConclusion.NEUTRAL),
    "STALE": (CheckStatus.COMPLETED, CheckConclusion.NEUTRAL),
    "ACTION_REQUIRED": (CheckStatus.COMPLETED, CheckConclusion.ACTION_REQUIRED),
}


# A read the reviewer cannot do without (the PR's diff and file list) is retried this many times when gh
# never reached GitHub: one dropped TLS handshake otherwise failed the whole review run.
_NETWORK_RETRIES = 2
_NETWORK_RETRY_DELAY_SECONDS = 3.0


async def _run_gh_read(*args: str, env: dict[str, str] | None = None) -> ShellResult:
    """Run a read-only gh command, retrying it when the network was unreachable.

    Only a transport failure is retried (``ShellResult.is_network_unreachable``): a 404, an auth error or a
    rate limit reached GitHub and would fail identically. Safe for reads only, never for a write.
    """
    result = await run(*args, env=env)
    for attempt in range(1, _NETWORK_RETRIES + 1):
        if not result.is_network_unreachable:
            break
        log.warning("gh.read_network_retry", command=" ".join(args[:3]), attempt=attempt, stderr=result.stderr[:200])
        await asyncio.sleep(_NETWORK_RETRY_DELAY_SECONDS * attempt)
        result = await run(*args, env=env)
    return result


class PRDiffTooLargeError(RuntimeError):
    """GitHub refused to serve a PR's diff for its size (HTTP 406 ``too_large``), counted in lines or in files."""


def _diff_read_error(what: str, pr_number: int, stderr: str) -> RuntimeError:
    """The error for a failed ``gh pr diff``. The size refusal is told by its status and error code, not its wording."""
    failed = f"Failed to get {what} for PR #{pr_number}"
    if re.search(r"\bHTTP 406\b", stderr) and re.search(r"\btoo_large\b", stderr):
        return PRDiffTooLargeError(f"{failed}: {' '.join(stderr.split())}")
    return RuntimeError(f"{failed}: {stderr[:200]}")


async def get_pr_diff(pr_number: int, *, repo: str, github_user: str = "") -> str:
    """Fetch the full diff of a pull request via gh CLI. Raises :class:`PRDiffTooLargeError` when it is too large."""
    env = await resolve_gh_env(github_user)
    result = await _run_gh_read(
        "gh",
        "pr",
        "diff",
        str(pr_number),
        "--repo",
        repo,
        env=env,
    )
    _track_gh_rate_limit(result, github_user)
    if not result.success:
        raise _diff_read_error("diff", pr_number, result.stderr)
    return result.stdout


async def get_pr_files(pr_number: int, *, repo: str, github_user: str = "") -> list[str]:
    """Fetch the list of changed file paths in a pull request. Raises as :func:`get_pr_diff` does."""
    env = await resolve_gh_env(github_user)
    result = await _run_gh_read(
        "gh",
        "pr",
        "diff",
        str(pr_number),
        "--repo",
        repo,
        "--name-only",
        env=env,
    )
    _track_gh_rate_limit(result, github_user)
    if not result.success:
        raise _diff_read_error("files", pr_number, result.stderr)
    # Lines are not trimmed: a filename may start or end with a space.
    return [f for f in result.stdout.splitlines() if f.strip()]


async def get_ci_checks(pr_number: int, *, repo: str, github_user: str = "") -> list[CICheck] | None:
    """Get CI check results for a pull request.

    Returns ``None`` on fetch failures (network, auth, CLI errors) so
    callers can distinguish "no checks configured" (``[]``) from
    "unable to query GitHub" (``None``). ``gh pr checks`` exits non-zero
    with "no checks reported" on stderr when the PR genuinely has none;
    that specific case returns ``[]`` rather than ``None``, since it is
    a legitimate empty result, not a fetch failure.

    An empty result is still ambiguous between "this PR has no CI" and
    "the checks have not registered yet", because ``gh pr checks`` reads
    the PR's head commit, the same commit a SHA-scoped lookup reads. A
    caller that turns an empty list into a passing outcome must therefore
    corroborate it with :func:`sha_has_workflow_runs` rather than trust
    the empty list alone.
    """
    env = await resolve_gh_env(github_user)
    result = await run(
        "gh",
        "pr",
        "checks",
        str(pr_number),
        "--repo",
        repo,
        "--json",
        "name,state,link",
        env=env,
    )
    _track_gh_rate_limit(result, github_user)

    if not result.success:
        if "no checks reported" in result.stderr:
            log.info("git.ci_checks.none_reported", pr=pr_number)
            return []
        log.warning("git.ci_checks.failed", pr=pr_number, stderr=result.stderr[:200])
        return None

    try:
        checks_data = json.loads(result.stdout)
    except json.JSONDecodeError:
        log.warning("git.ci_checks.bad_json", stdout=result.stdout[:200])
        return None

    return [_check_in_state(item["name"], item.get("state", "PENDING"), item.get("link", "")) for item in checks_data]


def _check_in_state(name: str, state: str, details_url: str) -> CICheck:
    if state not in _GH_STATE_MAP:
        log.warning("git.ci_checks.unknown_state", check=name, state=state)
    status, conclusion = _GH_STATE_MAP.get(state, (CheckStatus.IN_PROGRESS, None))
    return CICheck(name=name, status=status, conclusion=conclusion, details_url=details_url)


# One page of the checks of the PR's last commit. `event` is what tells two runs of one workflow apart below.
_PR_CHECKS_QUERY = (
    "query($owner:String!,$name:String!,$number:Int!,$endCursor:String){repository(owner:$owner,name:$name)"
    "{pullRequest(number:$number){commits(last:1){nodes{commit{oid statusCheckRollup"
    "{contexts(first:100,after:$endCursor){pageInfo{hasNextPage endCursor} nodes{"
    "... on CheckRun{name status conclusion detailsUrl startedAt checkSuite{workflowRun{event workflow{name}}}} "
    "... on StatusContext{context state targetUrl createdAt}}}}}}}}}}"
)


async def get_ci_checks_with_head(
    pr_number: int, *, repo: str, github_user: str = ""
) -> tuple[list[CICheck] | None, str]:
    """The checks :func:`get_ci_checks` reports, and the head commit they are of, read in one call.

    ``gh pr checks`` does not say which commit it read, so a caller that also reads something else of the head cannot
    tell whether a push landed in between. ``(None, "")`` when the lookup failed.
    """
    env = await resolve_gh_env(github_user)
    owner, _, name = repo.partition("/")
    fields = (
        "-f",
        f"query={_PR_CHECKS_QUERY}",
        "-f",
        f"owner={owner}",
        "-f",
        f"name={name}",
        "-F",
        f"number={pr_number}",
    )
    pages = ("--paginate", "--jq", ".data.repository.pullRequest.commits.nodes[0].commit | tojson")
    result = await run("gh", "api", "graphql", *fields, *pages, env=env)
    _track_gh_rate_limit(result, github_user)
    if not result.success:
        log.warning("git.ci_checks_with_head.failed", pr=pr_number, stderr=result.stderr[:200])
        return None, ""
    try:
        commits = [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
        [head] = {commit["oid"] for commit in commits}  # more than one: a push landed between two pages
        contexts = [
            context
            for commit in commits
            for context in ((commit["statusCheckRollup"] or {}).get("contexts") or {}).get("nodes") or []
        ]
        return [_rollup_check(context) for context in _latest_contexts(contexts)], head
    except (ValueError, KeyError, TypeError, AttributeError):
        log.warning(
            "git.ci_checks_with_head.unexpected_output", pr=pr_number, stdout=result.stdout[:200], exc_info=True
        )
        return None, ""


def _latest_contexts(contexts: list[dict]) -> list[dict]:
    """The newest check of each name, workflow and event, the ones ``gh pr checks`` keeps: a rerun replaces a result."""
    latest: dict[tuple[str, ...], dict] = {}
    for context in sorted(contexts, key=lambda c: c.get("startedAt") or c.get("createdAt") or ""):
        if "context" in context:
            latest[(context["context"],)] = context
            continue
        workflow_run = (context.get("checkSuite") or {}).get("workflowRun") or {}
        workflow = (workflow_run.get("workflow") or {}).get("name") or ""
        latest[(context["name"], workflow, workflow_run.get("event") or "")] = context
    return list(latest.values())


def _rollup_check(context: dict) -> CICheck:
    if "context" in context:
        return _check_in_state(context["context"], context["state"], context.get("targetUrl") or "")
    state = (context["conclusion"] or "PENDING") if context["status"] == "COMPLETED" else context["status"]
    return _check_in_state(context["name"], state, context.get("detailsUrl") or "")


def actions_unavailable(result: ShellResult) -> bool:
    """Whether a failed run lookup means the repository has no Actions, by the rule of :func:`sha_has_workflow_runs`."""
    return not result.is_rate_limited and "HTTP 404" in (result.stderr or "")


async def sha_has_workflow_runs(sha: str, *, repo: str, github_user: str = "") -> bool | None:
    """Whether GitHub Actions has any workflow run recorded for *sha*.

    Independent corroboration for an empty check list. A commit with no
    check of any kind is ambiguous between "no CI was ever triggered for
    it" (every workflow's path filters excluded the change) and "the
    checks exist but have not registered yet", and neither the PR-level
    nor the SHA-scoped check lookup can tell the two apart, since both
    read the same (still empty) check rollup. A workflow run record is
    created when a workflow is triggered, before and independently of the
    check runs it later reports, so zero runs plus zero checks is the one
    combination that confirms CI never started. A broken workflow file or
    an exhausted Actions budget still creates a (failed) run, so this
    never reports "no runs" for those.

    Returns ``None`` when the lookup itself fails (network, auth, CLI, or
    unparseable output): an unreadable answer is not evidence either way,
    and callers must not read it as "CI never triggered".

    A 404 from the Actions endpoint is the one failure read as a real
    answer (``False``) rather than as unknown. It means Actions is
    unavailable for this repository (disabled, or never enabled on a
    project whose CI is an external service posting commit statuses), and
    on such a repository every call would fail the same way forever, so
    returning ``None`` would leave a caller polling to its own timeout
    with no outcome that can ever change. It cannot be a mistyped *repo*
    either: callers reach this only after a PR-level lookup against the
    same repository already succeeded.

    ``HTTP 403`` is deliberately excluded from that carve-out: besides
    GitHub's primary and secondary rate limits, a 403 also covers a
    fine-grained token or GitHub App missing Actions scope, a SAML/SSO or
    IP-allowlist restriction, or any other permission-denied response.
    None of those mean "Actions is unavailable here", only "this call's
    credentials could not read it", so a non-rate-limited 403 falls
    through to the generic failed-lookup path and returns ``None`` rather
    than a false "no runs".
    """
    env = await resolve_gh_env(github_user)
    result = await run(
        "gh",
        "run",
        "list",
        "--repo",
        repo,
        "--commit",
        sha,
        "--limit",
        "1",
        "--json",
        "databaseId",
        env=env,
    )
    _track_gh_rate_limit(result, github_user)

    if not result.success:
        stderr = result.stderr or ""
        if result.is_rate_limited:
            log.warning("git.workflow_runs.rate_limited", sha=sha[:8], stderr=stderr[:200])
            return None
        if actions_unavailable(result):
            log.info("git.workflow_runs.actions_unavailable", sha=sha[:8], stderr=stderr[:200])
            return False
        log.warning("git.workflow_runs.failed", sha=sha[:8], stderr=stderr[:200])
        return None

    try:
        runs = json.loads(result.stdout)
    except json.JSONDecodeError:
        log.warning("git.workflow_runs.bad_json", sha=sha[:8], stdout=result.stdout[:200])
        return None
    if not isinstance(runs, list):
        log.warning("git.workflow_runs.bad_shape", sha=sha[:8], stdout=result.stdout[:200])
        return None
    return bool(runs)


_CHECK_RUN_STATUS_MAP: dict[str, CheckStatus] = {
    "queued": CheckStatus.QUEUED,
    "in_progress": CheckStatus.IN_PROGRESS,
    "completed": CheckStatus.COMPLETED,
}

_CHECK_RUN_CONCLUSION_MAP: dict[str, CheckConclusion] = {
    "success": CheckConclusion.SUCCESS,
    "failure": CheckConclusion.FAILURE,
    "neutral": CheckConclusion.NEUTRAL,
    "cancelled": CheckConclusion.CANCELLED,
    "timed_out": CheckConclusion.TIMED_OUT,
    "action_required": CheckConclusion.ACTION_REQUIRED,
    "skipped": CheckConclusion.SKIPPED,
    "stale": CheckConclusion.NEUTRAL,
    "startup_failure": CheckConclusion.FAILURE,
}

_COMMIT_STATUS_STATE_MAP: dict[str, tuple[CheckStatus, CheckConclusion | None]] = {
    "success": (CheckStatus.COMPLETED, CheckConclusion.SUCCESS),
    "failure": (CheckStatus.COMPLETED, CheckConclusion.FAILURE),
    "error": (CheckStatus.COMPLETED, CheckConclusion.FAILURE),
    "pending": (CheckStatus.IN_PROGRESS, None),
}


_MAX_CHECK_PAGES = 50  # 50 pages of 100 entries per endpoint; a hard stop against a pathological total_count


class UnknownCommitError(RuntimeError):
    """Raised when GitHub has no record of the requested commit SHA at all.

    Distinguishes a permanently unresolvable SHA (never pushed, or the push
    silently failed) from a transient fetch failure: :func:`get_ci_checks_for_sha`
    signals the latter by returning ``None`` instead, which callers retry.
    Retrying a SHA GitHub will never recognize can only burn the full
    polling budget, so callers should treat this as terminal. Only raised
    when *both* the check-runs and commit-status endpoints fail with a
    404/422 "no such commit" response: either endpoint alone succeeding
    proves the commit exists, so a single endpoint's 404 (a Checks/Status
    API hiccup, or an endpoint-specific permission quirk) returns ``None``
    instead and is retried like any other transient failure.
    """


def _is_unknown_commit_error(result: ShellResult) -> bool:
    """Detect a 404/422 "no such commit" response from ``gh api``."""
    if result.success:
        return False
    stderr = result.stderr or ""
    return "HTTP 404" in stderr or "HTTP 422" in stderr or "No commit found" in stderr


def _has_more_pages(items: list[dict], total_count: int | None) -> bool:
    """Whether a full (len % 100 == 0) page suggests another page remains."""
    return bool(items) and len(items) % 100 == 0 and (total_count is None or len(items) < total_count)


async def _fetch_remaining_pages(
    *,
    sha: str,
    repo: str,
    endpoint: str,
    items_key: str,
    items: list[dict],
    total_count: int | None,
    env: dict,
    github_user: str,
) -> list[dict] | None:
    """Fetch pages 2.. of a paginated commit sub-resource, appending to *items*.

    Shared by the check-runs and commit-status loops in
    :func:`get_ci_checks_for_sha`, which differ only in *endpoint* (``"check-runs"``
    or ``"status"``) and *items_key* (``"check_runs"`` or ``"statuses"``). Returns
    ``None`` (never a truncated list) on a failed page fetch, bad JSON, or when
    the page cap (:data:`_MAX_CHECK_PAGES`) is hit, since a partial result could
    silently report "all completed" while an unfetched check is still pending
    or failing.
    """
    page = 2
    while _has_more_pages(items, total_count):
        if page > _MAX_CHECK_PAGES:
            log.warning("git.ci_checks_for_sha.page_limit", sha=sha[:8], endpoint=endpoint, pages=page - 1)
            return None
        page_result = await run(
            "gh",
            "api",
            f"repos/{repo}/commits/{sha}/{endpoint}",
            "--method",
            "GET",
            "-f",
            "per_page=100",
            "-f",
            f"page={page}",
            env=env,
        )
        _track_gh_rate_limit(page_result, github_user)
        if not page_result.success:
            log.warning(
                "git.ci_checks_for_sha.page_failed",
                sha=sha[:8],
                endpoint=endpoint,
                page=page,
                stderr=page_result.stderr[:200],
            )
            return None
        try:
            page_data = json.loads(page_result.stdout)
        except json.JSONDecodeError:
            log.warning("git.ci_checks_for_sha.page_bad_json", sha=sha[:8], endpoint=endpoint, page=page)
            return None
        page_items = page_data.get(items_key, [])
        items.extend(page_items)
        if len(page_items) < 100:
            break
        page += 1
    return items


async def get_ci_checks_for_sha(sha: str, *, repo: str, github_user: str = "") -> list[CICheck] | None:
    """Get CI check results reported against a specific commit SHA.

    Unlike :func:`get_ci_checks`, which asks ``gh pr checks`` for whatever
    the PR currently reports, this binds the lookup to *sha* via GitHub's
    REST check-runs and commit-status endpoints, so a poll right after a
    force-push can never see a prior commit's stale (and possibly green)
    check results. Returns ``None`` on transient fetch failures (network,
    auth, CLI errors) so callers can distinguish "no checks reported yet"
    (``[]``) from "unable to query GitHub" (``None``); a SHA GitHub hasn't
    registered checks for yet also returns ``[]``, which callers must treat
    as pending. Raises :class:`UnknownCommitError` when GitHub reports the
    SHA itself does not exist (404/422), since that can never resolve on
    retry and callers should fail terminally rather than keep polling.

    GitHub caps ``per_page`` at 100, so a SHA with more than 100 check runs
    or commit statuses needs follow-up pages fetched here, or a later
    check's completion status goes unseen. Returns ``None`` (rather than a
    truncated list) if a page cap is hit, since a partial result could
    silently report "all completed" while an unfetched check is still
    pending or failing.
    """
    env = await resolve_gh_env(github_user)
    check_runs_result, status_result = await asyncio.gather(
        run(
            "gh",
            "api",
            f"repos/{repo}/commits/{sha}/check-runs",
            "--method",
            "GET",
            "-f",
            "per_page=100",
            env=env,
        ),
        run(
            "gh",
            "api",
            f"repos/{repo}/commits/{sha}/status",
            "--method",
            "GET",
            "-f",
            "per_page=100",
            env=env,
        ),
    )
    _track_gh_rate_limit(check_runs_result, github_user)
    _track_gh_rate_limit(status_result, github_user)

    if not check_runs_result.success or not status_result.success:
        if (
            not check_runs_result.success
            and not status_result.success
            and _is_unknown_commit_error(check_runs_result)
            and _is_unknown_commit_error(status_result)
        ):
            stderr = (check_runs_result.stderr or status_result.stderr)[:200]
            log.warning("git.ci_checks_for_sha.unknown_commit", sha=sha[:8], stderr=stderr)
            raise UnknownCommitError(f"GitHub has no record of commit {sha}")
        log.warning(
            "git.ci_checks_for_sha.failed",
            sha=sha[:8],
            stderr=(check_runs_result.stderr or status_result.stderr)[:200],
        )
        return None

    try:
        check_runs_data = json.loads(check_runs_result.stdout)
        status_data = json.loads(status_result.stdout)
    except json.JSONDecodeError:
        log.warning("git.ci_checks_for_sha.bad_json", sha=sha[:8])
        return None

    check_run_items: list[dict] | None = list(check_runs_data.get("check_runs", []))
    total_count = check_runs_data.get("total_count")
    check_run_items = await _fetch_remaining_pages(
        sha=sha,
        repo=repo,
        endpoint="check-runs",
        items_key="check_runs",
        items=check_run_items,
        total_count=total_count,
        env=env,
        github_user=github_user,
    )
    if check_run_items is None:
        return None

    status_items: list[dict] | None = list(status_data.get("statuses", []))
    status_total = status_data.get("total_count")
    status_items = await _fetch_remaining_pages(
        sha=sha,
        repo=repo,
        endpoint="status",
        items_key="statuses",
        items=status_items,
        total_count=status_total,
        env=env,
        github_user=github_user,
    )
    if status_items is None:
        return None

    checks: list[CICheck] = []
    for item in check_run_items:
        status_raw = item.get("status", "")
        if status_raw not in _CHECK_RUN_STATUS_MAP:
            log.warning("git.ci_checks_for_sha.unknown_status", check=item.get("name"), status=status_raw)
        status = _CHECK_RUN_STATUS_MAP.get(status_raw, CheckStatus.IN_PROGRESS)

        conclusion_raw = item.get("conclusion") or ""
        conclusion = _CHECK_RUN_CONCLUSION_MAP.get(conclusion_raw)
        if status == CheckStatus.COMPLETED and conclusion_raw and conclusion is None:
            # An unrecognized conclusion on a completed run must not look like a
            # pass (conclusion=None, like a still-running check, reads as neither
            # failed nor passed). Fail closed so an unknown value blocks instead
            # of silently joining the non-blocking bucket.
            log.warning(
                "git.ci_checks_for_sha.unknown_conclusion",
                check=item.get("name"),
                conclusion=conclusion_raw,
            )
            conclusion = CheckConclusion.FAILURE

        checks.append(
            CICheck(
                name=item.get("name", ""),
                status=status,
                conclusion=conclusion,
                details_url=item.get("details_url") or "",
                started_at=item.get("started_at") or "",
                completed_at=item.get("completed_at") or "",
            )
        )

    for item in status_items:
        state_raw = item.get("state", "")
        if state_raw not in _COMMIT_STATUS_STATE_MAP:
            log.warning("git.ci_checks_for_sha.unknown_status_state", check=item.get("context"), state=state_raw)
        status, conclusion = _COMMIT_STATUS_STATE_MAP.get(state_raw, (CheckStatus.IN_PROGRESS, None))
        checks.append(
            CICheck(
                name=item.get("context", ""),
                status=status,
                conclusion=conclusion,
                details_url=item.get("target_url", "") or "",
                started_at=item.get("created_at") or "",
                completed_at=(item.get("updated_at") or "") if status == CheckStatus.COMPLETED else "",
            )
        )

    return checks


def _parse_run_id(details_url: str) -> str | None:
    """Extract the GitHub Actions run ID from a check's details URL."""
    # Format: https://github.com/owner/repo/actions/runs/<run_id>/job/<job_id>
    parts = urlparse(details_url).path.strip("/").split("/")
    try:
        idx = parts.index("runs")
        run_id = parts[idx + 1]
        return run_id if run_id.isdigit() else None
    except (ValueError, IndexError):
        return None


async def get_ci_failure_logs(
    failed_checks: list[CICheck],
    *,
    repo: str,
    github_user: str = "",
    max_log_chars: int = 8000,
) -> str:
    """Fetch CI failure logs for the given failed checks.

    Extracts the run ID from each check's details_url and fetches the
    failed job logs via ``gh run view --log-failed``.
    """
    env = await resolve_gh_env(github_user)
    seen_runs: set[str] = set()
    sections: list[str] = []
    remaining = max_log_chars

    for check in failed_checks:
        run_id = _parse_run_id(check.details_url)
        if not run_id or run_id in seen_runs:
            continue
        seen_runs.add(run_id)

        output = await _fetch_run_log(run_id, repo, env, github_user=github_user)
        if not output:
            continue

        remaining, done = _append_log_section(sections, check.name, run_id, output, remaining)
        if done:
            break

    return "\n\n".join(sections)


async def _fetch_run_log(run_id: str, repo: str, env: dict[str, str] | None, *, github_user: str = "") -> str:
    """Fetch the failed-job log for a single run."""
    result = await run("gh", "run", "view", run_id, "--repo", repo, "--log-failed", env=env)
    _track_gh_rate_limit(result, github_user)
    if not result.success:
        log.warning("git.ci_logs.fetch_failed", run_id=run_id, stderr=result.stderr[:200])
        return ""
    return result.stdout.strip()


def _append_log_section(sections: list[str], name: str, run_id: str, output: str, remaining: int) -> tuple[int, bool]:
    """Append a log section respecting the char budget. Returns (remaining, budget_exhausted)."""
    if remaining <= 0:
        return remaining, True
    join_cost = 2 if sections else 0
    header = f"=== {name} (run {run_id}) ===\n"
    budget = remaining - len(header) - join_cost
    if budget <= 0:
        return remaining, True
    if len(output) > budget:
        output = output[-budget:]
    section = header + output
    sections.append(section)
    return remaining - len(section) - join_cost, False
