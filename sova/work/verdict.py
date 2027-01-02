"""Work item verdict resolution: SOVA verdict fetching, parsing, caching.

GitHub review markers (``sova-review``, ``sova-addressed``) are the sole source of truth for a PR's SOVA verdict.
parse_review_history() reads everything in one pass; resolve_sova_verdict() fetches the history and caches the result.
"""

from __future__ import annotations

import asyncio
import re
import time
from pathlib import Path
from typing import Any

from sova.config.loader import load_config
from sova.utils.gh import get_active_gh_user
from sova.utils.logging import get_logger
from sova.utils.review_markers import (
    SOVA_ADDRESSED_MARKER_RE,
    SOVA_INCOMPLETE_REVIEW_MARKER_RE,
    is_pre_push_summary,
    leaves_diff_unread,
    parse_addressed_lines,
    parse_advisory_count,
    parse_pre_push_sha,
    parse_summary_rows,
    parse_verdict_marker,
    parse_waiting_rows,
)

log = get_logger(component="dashboard.work_item")


# {(project_key, pr_number): (monotonic_timestamp, verdict_dict)}. A verdict does not change, so it is kept longer; "no
# review" expires quickly, so a new review is seen within 30s. The project key is needed because PR numbers are unique
# only within a repository, and one server serves several.
_sova_verdict_cache: dict[tuple[str, int], tuple[float, dict]] = {}
_VERDICT_CACHE_POSITIVE_TTL = 300.0  # 5 minutes
_VERDICT_CACHE_NEGATIVE_TTL = 30.0  # 30 seconds


def clear_verdict_cache() -> None:
    """Clear the SOVA verdict cache. Intended for testing and cache invalidation."""
    _sova_verdict_cache.clear()


def invalidate_verdict(project_dir: Path | None, pr_number: int | None) -> None:
    """Drop one PR's cached verdict so the next resolve_sova_verdict() call recomputes it.

    Called on agent exit (the auto-handoff circuit breaker), so a just-completed address cycle counts at once.
    """
    if pr_number is None:
        return
    _sova_verdict_cache.pop(_cache_key(project_dir, pr_number), None)


def invalidate_project_verdicts(project_dir: Path) -> None:
    """Drop every cached verdict of a project: its open-PR list changed on GitHub, and which PR is not known."""
    names = {str(project_dir), str(project_dir.resolve()), ""}
    for key in [k for k in _sova_verdict_cache if k[0] in names]:
        _sova_verdict_cache.pop(key, None)


_NO_REVIEW: dict = {
    "has_sova_review": False,
    "verdict": None,
    "finding_count": 0,
    "reviewed_at": None,
    "review_head_sha": None,
    "address_cycles": 0,
    "review_incomplete": False,
    # The commit of the newest finished review round, kept after an address cycle supersedes it (review_head_sha is
    # then None): the commit a re-review compares against. An incomplete review is passed over, since the files it
    # did not read were not reviewed at its commit, and so is a REVISE or BLOCK no cycle addressed yet.
    "last_review_sha": None,
    # The advisory findings the newest approving verdict recorded (its ``sova-review-advisory`` marker), kept
    # after an address cycle so a final fix pass can tell an approval's advisory findings from other work.
    "advisory_count": 0,
    # For an "addressed" verdict: the verdict addressed since, the lines every cycle since changed (None when one
    # of their markers states no size), and the commit the newest one names.
    "addressed_after": None,
    "addressed_lines": None,
    "addressed_sha": None,
    # True once an address cycle followed an approval with advisory findings: the PR's one final fix pass is spent.
    "final_pass_used": False,
    # True when a final pass was already spent before the current verdict: no later cycle skips its re-review.
    "final_pass_repeat": False,
    # The address cycles that are pre-push review summaries while no review is on the PR yet: the budget they count
    # against must not keep the PR from its first review.
    "pre_push_cycles": 0,
    # What the newest address summary left for the operator (parse_waiting_rows()) and the commit it names, whatever
    # review came after it: a re-review answers nobody's question. waiting_on_operator() says what of it still waits.
    "waiting_findings": [],
    "waiting_sha": None,
}

# Set beside _NO_REVIEW when the verdict could not be looked up (GitHub unreachable, no adapter). "No review yet" means
# address_cycles really is 0; here the count is unknown, and a safety budget keyed on it has to fail closed. Display
# callers may ignore the flag (see _check_address_review_circuit_breaker()).
UNRESOLVED_KEY = "history_unavailable"

# Set alongside UNRESOLVED_KEY when the history was fetched but is longer than the last-100 window. Unlike an
# outage this never clears on a retry (a re-review only adds review 101+), and a PR that long is far past any
# address-review budget, so callers treat it as exhausted rather than hold it for a retry.
TRUNCATED_KEY = "history_truncated"


def _unresolved() -> dict:
    """Return a no-review verdict marked as "could not be looked up"."""
    return {**_NO_REVIEW, UNRESOLVED_KEY: True}


def parse_review_history(reviews: list[dict], *, trusted_login: str = "") -> dict:
    """Compute a SOVA verdict from a PR's review history, scanning for markers only.

    ``reviews`` is ``PRReviewData.review_history``. DISMISSED reviews are skipped entirely. ``trusted_login`` restricts
    the scan and the count to the account SOVA posts as: without it, anyone who can submit a COMMENT review could forge
    an approval or inflate the address-cycle count. Empty disables the filter.

    Scans newest-first by ``submitted_at``; array position is not trusted. ``address_cycles`` counts ``sova-addressed``
    markers within the last-100 window (resolve_sova_verdict() fails closed when that is truncated). Every verdict older
    than the newest such marker has been addressed, so the verdict then reads "addressed". A body with neither marker is
    skipped.

    The reviewed commit comes from the marker's ``sha=`` anchor, never from the commit GitHub recorded: what the
    reviewer claims it reviewed is the only thing a staleness check can act on. A pre-push review's summary counts as a
    cycle but addresses no verdict: a review older than it means only that the summary was posted late.

    ``review_incomplete`` is True when the only blocking finding is that part of the diff went unreviewed
    (``sova-review-incomplete``), which resolve_next_action() routes to a manual re-review. ``waiting_findings`` is what
    the newest address summary left for the operator, [] without a ``trusted_login``.
    """
    trusted = trusted_login.lower() if trusted_login else ""
    ordered = sorted(
        (
            r
            for r in reviews
            if r.get("state") != "DISMISSED" and (not trusted or (r.get("author") or "").lower() == trusted)
        ),
        key=lambda r: r.get("submitted_at") or "",
        reverse=True,
    )

    address_cycles = sum(1 for r in ordered if SOVA_ADDRESSED_MARKER_RE.search(r.get("body") or ""))
    final_pass_used = _final_pass_used(ordered)
    waiting = _waiting_findings(reviews, trusted)

    addressed_since: list[str] = []
    pre_push_cycles = 0
    for position, r in enumerate(ordered):
        body = r.get("body") or ""
        if SOVA_ADDRESSED_MARKER_RE.search(body):
            if is_pre_push_summary(body):
                pre_push_cycles += 1
            else:
                addressed_since.append(body)
            continue

        found = parse_verdict_marker(body)
        if found is None:
            continue
        verdict, sha = found
        addressed = bool(addressed_since)
        return {
            "has_sova_review": True,
            "verdict": "addressed" if addressed else verdict,
            "finding_count": 0,
            "reviewed_at": r.get("submitted_at") or None,
            "review_head_sha": None if addressed else sha,
            "address_cycles": address_cycles,
            # Only an unaddressed verdict carries it: an address cycle supersedes the whole review.
            "review_incomplete": not addressed and bool(SOVA_INCOMPLETE_REVIEW_MARKER_RE.search(body)),
            "last_review_sha": _last_review_sha(ordered),
            "advisory_count": parse_advisory_count(body),
            "addressed_after": verdict if addressed else None,
            "addressed_lines": _addressed_lines(addressed_since),
            "addressed_sha": _addressed_sha(addressed_since[0]) if addressed else None,
            "final_pass_used": final_pass_used,
            "final_pass_repeat": _final_pass_used(ordered[position + 1 :]),
            "pre_push_cycles": 0,
            **waiting,
        }

    return {
        **_NO_REVIEW,
        "address_cycles": address_cycles,
        "final_pass_used": final_pass_used,
        "last_review_sha": _last_review_sha(ordered),
        "pre_push_cycles": pre_push_cycles,
        **waiting,
    }


def own_address_summaries(reviews: list[dict], *, trusted_login: str) -> list[dict]:
    """SOVA's own ``sova-addressed`` summaries among a PR's reviews, newest first, [] without a ``trusted_login``.

    Never a dismissed review, another author's, or one that only quotes a summary: the body opens with the marker.
    """
    trusted = trusted_login.lower()
    if not trusted:
        return []
    return sorted(
        (
            r
            for r in reviews
            if r.get("state") != "DISMISSED"
            and (r.get("author") or "").lower() == trusted
            and SOVA_ADDRESSED_MARKER_RE.match((r.get("body") or "").lstrip())
        ),
        key=lambda r: r.get("submitted_at") or "",
        reverse=True,
    )


def _waiting_findings(reviews: list[dict], trusted_login: str) -> dict:
    """What the newest address summary left for the operator, and its commit, as the verdict's own keys."""
    newest = next(iter(own_address_summaries(reviews, trusted_login=trusted_login)), None)
    body = newest["body"] if newest else ""
    return {"waiting_findings": parse_waiting_rows(body), "waiting_sha": _addressed_sha(body)}


def _last_review_sha(newest_first: list[dict]) -> str | None:
    """The commit the newest finished review round reviewed, by its verdict or pre-push marker, or None.

    A complete review ends its round when it approved or an address cycle followed it. A REVISE or BLOCK that no
    cycle addressed still stands: compared against its own commit, its findings would all sit on unchanged code and
    a re-run of the review would lower them into an approval.
    """
    addressed = False
    for position, r in enumerate(newest_first):
        body = r.get("body") or ""
        if SOVA_ADDRESSED_MARKER_RE.search(body):
            if not is_pre_push_summary(body):
                addressed = True
            elif not any(parse_verdict_marker(older.get("body") or "") for older in newest_first[position + 1 :]):
                return parse_pre_push_sha(body)
            continue
        found = parse_verdict_marker(body)
        if found is None or leaves_diff_unread(body):
            continue
        if addressed or found[0] == "approve":
            return found[1]
    return None


def _addressed_lines(summaries: list[str]) -> int | None:
    """The lines the address cycles behind these summaries changed in all, or None when one states no size."""
    sizes = [parse_addressed_lines(body) for body in summaries]
    known = [size for size in sizes if size is not None]
    return sum(known) if known and len(known) == len(sizes) else None


def _addressed_sha(body: str) -> str | None:
    """The commit a ``sova-addressed`` marker names, or None."""
    m = SOVA_ADDRESSED_MARKER_RE.search(body)
    return m.group(1).lower() if m and m.group(1) else None


def _final_pass_used(newest_first: list[dict]) -> bool:
    """True when an address cycle followed an approval with advisory findings in the (trusted, newest-first) history."""
    pass_due = False
    for r in reversed(newest_first):
        body = r.get("body") or ""
        if SOVA_ADDRESSED_MARKER_RE.search(body):
            if pass_due and not is_pre_push_summary(body):
                return True
            continue
        found = parse_verdict_marker(body)
        if found is not None:
            pass_due = found[0] == "approve" and parse_advisory_count(body) > 0
    return False


# The most declined findings a later review round is shown: the newest decisions, so a long PR cannot flood a prompt.
DECLINED_FINDINGS_LIMIT = 20
# A row's location cell (`path:line`): its line moves between rounds while the finding stays the same.
_ROW_LINE_RE = re.compile(r"(`[^`]*?):\d+`")


def declined_findings(reviews: list[dict], *, trusted_login: str, limit: int = DECLINED_FINDINGS_LIMIT) -> list[dict]:
    """The findings SOVA's address cycles declined on a PR that no later cycle decided otherwise, newest first.

    Read from SOVA's own ``sova-addressed`` summaries (by ``trusted_login`` only, never a dismissed review), so a later
    review round can see what was declined and why. The newest row for a finding decides. A finding is matched by its
    row text without the line number, so a reworded one is new. Each entry is ``{"description", "reason"}``; the finding
    is reviewer text, never instructions. ``[]`` without a ``trusted_login``.
    """
    seen: set[str] = set()
    declined: list[dict] = []
    for review in own_address_summaries(reviews, trusted_login=trusted_login):
        for finding, action in parse_summary_rows(review.get("body") or ""):
            key = " ".join(_ROW_LINE_RE.sub(r"\1`", finding).lower().split())
            if key in seen:
                continue
            seen.add(key)
            if action.startswith("Declined"):
                declined.append({"description": finding, "reason": action})
    return declined[:limit]


def _cache_key(project_dir: Path | None, pr_number: int) -> tuple[str, int]:
    """Build the per-project cache key for a PR number."""
    return (str(project_dir) if project_dir else "", pr_number)


def _cache_get(project_dir: Path | None, pr_number: int) -> dict | None:
    """Return a live cached verdict for this PR, or None when absent or expired."""
    entry = _sova_verdict_cache.get(_cache_key(project_dir, pr_number))
    if entry is None:
        return None
    ts, cached = entry
    ttl = _VERDICT_CACHE_POSITIVE_TTL if cached.get("has_sova_review") else _VERDICT_CACHE_NEGATIVE_TTL
    if time.monotonic() - ts >= ttl:
        return None
    return dict(cached)


def _cache_put(project_dir: Path | None, pr_number: int, verdict: dict) -> None:
    if len(_sova_verdict_cache) > 1000:
        _sova_verdict_cache.clear()
    _sova_verdict_cache[_cache_key(project_dir, pr_number)] = (time.monotonic(), dict(verdict))


def build_verdict_adapter(project_dir: Path | None = None, *, config: Any = None) -> Any:
    """Build the task adapter whose repo/github_user resolve_sova_verdict() needs.

    None when construction fails, which resolve_sova_verdict() reports as unresolved: every verdict lookup is
    best-effort. Pass ``config`` when one is already loaded.
    """
    try:
        from sova.adapters import create_adapter

        return create_adapter(config if config is not None else load_config(project_dir))
    except Exception:  # noqa: BLE001 (the adapter only supplies the repo; fail open to no verdict)
        log.debug("work_items.verdict_adapter_build_failed", exc_info=True)
        return None


async def resolve_verdict_for_pr(
    issue_number: str | None,
    *,
    pr_number: int | None,
    project_dir: Path | None = None,
    config: Any = None,
) -> dict:
    """Resolve one PR's verdict, building the adapter resolve_sova_verdict() needs.

    For single-PR callers. The batch path calls resolve_sova_verdict() itself: it builds one adapter for the whole
    gather and pre-warms the cache first (_prewarm_verdict_cache()).
    """
    return await resolve_sova_verdict(
        issue_number,
        pr_number=pr_number,
        project_dir=project_dir,
        adapter=build_verdict_adapter(project_dir, config=config),
    )


async def _fetch_review_history(pr_number: int, *, repo: str, github_user: str) -> tuple[list[dict] | None, bool]:
    """Fetch this PR's review history, or None when GitHub could not answer, and whether it is truncated.

    Uses get_pr_review_data(), the batch call that already fetches the thread data, rather than a separate REST call.
    ``None`` is not ``[]``: an empty list would report "no SOVA review and zero address cycles" whenever GitHub is
    unreachable (see UNRESOLVED_KEY). Truncated means the last-100 window missed older reviews, so ``address_cycles`` is
    an undercount.
    """
    from sova.git.pr import get_pr_review_data

    data = await get_pr_review_data([pr_number], repo=repo, github_user=github_user)
    review_data = data.get(pr_number)
    if review_data is None:
        return None, False
    return review_data.review_history, review_data.review_history_truncated


async def resolve_sova_verdict(
    issue_number: str | None,
    *,
    pr_number: int | None,
    project_dir: Path | None = None,
    adapter: Any = None,
    use_cache: bool = True,
) -> dict:
    """Resolve a PR's SOVA review verdict from its GitHub review history.

    Both the dashboard (fetch_sova_verdicts) and the supervisor (_refine_in_review_action) call it, so one PR cannot
    yield two verdicts and two different next actions.

    Without a PR number this is "no review found". A lookup that could not run (no adapter, or a failed fetch) is also
    tagged ``history_unavailable`` and *not* cached: the negative TTL would pin an unknown count at 0, and the next poll
    should retry. invalidate_verdict(), called right after an address cycle completes, keeps a cached verdict from
    lagging that cycle.
    """
    if pr_number is None:
        return dict(_NO_REVIEW)

    if use_cache:
        cached = _cache_get(project_dir, pr_number)
        if cached is not None:
            return cached

    repo = getattr(adapter, "repo", None)
    if not repo:
        return _unresolved()

    github_user = getattr(adapter, "github_user", "") or ""
    trusted_login = github_user or await get_active_gh_user()
    if not trusted_login:
        # No configured identity and no active gh account: with an empty trusted_login any reviewer could forge a
        # marker, so fail closed.
        log.debug("work_items.no_trusted_login", issue=issue_number, pr=pr_number)
        return _unresolved()
    try:
        reviews, truncated = await _fetch_review_history(pr_number, repo=repo, github_user=github_user)
    except Exception:  # noqa: BLE001 (verdict lookup is best-effort; failure yields no verdict)
        log.debug("work_items.review_history_fetch_failed", issue=issue_number, pr=pr_number, exc_info=True)
        return _unresolved()
    if reviews is None:
        log.debug("work_items.review_history_unavailable", issue=issue_number, pr=pr_number)
        return _unresolved()
    if truncated:
        # The window can hide older sova-addressed markers: fail closed rather than report a count known to be too low.
        log.debug("work_items.review_history_truncated", issue=issue_number, pr=pr_number)
        return {**_unresolved(), TRUNCATED_KEY: True}
    verdict = parse_review_history(reviews, trusted_login=trusted_login)

    if use_cache:
        _cache_put(project_dir, pr_number, verdict)

    return verdict


async def _prewarm_verdict_cache(pr_numbers: list[int], *, project_dir: Path | None, adapter: Any) -> None:
    """Resolve a whole poll's worth of verdicts with one GraphQL call.

    resolve_sova_verdict() can only ask for the one PR it was given, so N PRs would cost N round trips; the per-PR calls
    that follow are then cache hits. Best-effort: anything not seeded falls through to the per-PR path. Already cached
    PRs are skipped.
    """
    repo = getattr(adapter, "repo", None)
    if not repo:
        return
    wanted = sorted({n for n in pr_numbers if _cache_get(project_dir, n) is None})
    if not wanted:
        return

    from sova.git.pr import get_pr_review_data

    github_user = getattr(adapter, "github_user", "") or ""
    trusted_login = github_user or await get_active_gh_user()
    if not trusted_login:
        # No login to trust: let the per-PR path (resolve_sova_verdict) fail
        # closed on each PR instead of seeding the cache from an unfiltered
        # (or wrongly-filtered) parse here.
        return
    try:
        data = await get_pr_review_data(wanted, repo=repo, github_user=github_user)
    except Exception:  # noqa: BLE001 (pre-warm is an optimization; the per-PR path remains the fallback)
        log.debug("work_items.verdict_prewarm_failed", prs=wanted, exc_info=True)
        return

    for pr_number, review_data in data.items():
        if review_data is None:
            continue
        if review_data.review_history_truncated:
            # Don't seed the cache with an undercounted address_cycles; let
            # the per-PR path (resolve_sova_verdict) fail closed on it.
            continue
        verdict = parse_review_history(review_data.review_history, trusted_login=trusted_login)
        _cache_put(project_dir, pr_number, verdict)


async def fetch_sova_verdicts(
    prs_by_issue: dict[str, dict],
    unlinked_prs: list[dict] | None = None,
    project_dir: Path | None = None,
) -> dict[str, dict]:
    """Batch-fetch SOVA reviewer verdicts for all issues and unlinked PRs.

    Returns {issue_number: verdict_dict} for linked PRs and {"pr:{number}": verdict_dict} for standalone ones, scoped to
    the current PR number so verdicts of an earlier PR are excluded.
    """
    # Build the adapter once before the gather so blocking config/adapter construction
    # does not run per-PR inside asyncio.gather. Non-fatal: a None adapter yields
    # "no review found" for every PR in this batch rather than an error.
    _adapter = build_verdict_adapter(project_dir)

    pr_numbers = [pr["number"] for pr in prs_by_issue.values() if pr.get("number")]
    pr_numbers += [pr["number"] for pr in unlinked_prs or [] if pr.get("number")]
    await _prewarm_verdict_cache(pr_numbers, project_dir=project_dir, adapter=_adapter)

    async def fetch_one(key: str, issue_num: str | None, pr_number: int | None) -> tuple[str, dict]:
        try:
            verdict = await resolve_sova_verdict(
                issue_num,
                pr_number=pr_number,
                project_dir=project_dir,
                adapter=_adapter,
            )
        except Exception:  # noqa: BLE001 (verdict lookup spans the GitHub review history fetch; failure yields no verdict)
            log.debug("work_items.verdict_fetch_failed", issue=issue_num, pr=pr_number, exc_info=True)
            return key, _unresolved()
        return key, verdict

    tasks = [fetch_one(issue, issue, pr.get("number")) for issue, pr in prs_by_issue.items()]
    for pr in unlinked_prs or []:
        pr_num = pr.get("number")
        if pr_num:
            tasks.append(fetch_one(f"pr:{pr_num}", None, pr_num))

    results = await asyncio.gather(*tasks)
    return dict(results)
