"""GitHub CLI authentication helpers for per-project user isolation."""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from sova.utils.logging import get_logger
from sova.utils.markdown import extract_section, mask_fenced_blocks
from sova.utils.shell import ShellResult, run

log = get_logger(component="utils.gh")

# Preflight check: must fail open quickly so an unreachable/slow GitHub
# never blocks a run's first step for anywhere near the default 300s.
_PUSH_PERMISSION_TIMEOUT_SECONDS = 15

# Repo push permissions change rarely; cache confirmed (ALLOWED/DENIED)
# results to avoid spending the shared 5000/hr GitHub API quota re-checking
# on every SyncStep run under fleet concurrency, matching the TTL-cache
# pattern used by coderabbit_quota.py, work/pr_state.py, and git/pr.py's
# _find_pr_cache. UNKNOWN is never cached: it can reflect a transient
# failure, and the fail-open contract already tolerates re-checking it.
_PUSH_PERMISSION_CACHE_TTL = 300.0  # 5 minutes
_push_permission_cache: dict[tuple[str, str], tuple[float, "PushPermissionCheck"]] = {}


class PushPermission(Enum):
    """Result of a push-permission check against a GitHub repo."""

    ALLOWED = "allowed"
    DENIED = "denied"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class PushPermissionCheck:
    """Outcome of :func:`check_push_permission`, including which identity was checked.

    ``checked_as`` is the github_user whose token was confirmed to be in use for
    the API call (i.e. ``resolve_gh_env`` succeeded for it). It is ``None`` when
    no user was configured, or when a user was configured but token resolution
    failed and the call ran under whatever account is ambient-active instead:
    in that case the caller must not report the configured user as the one that
    was actually checked.
    """

    permission: PushPermission
    checked_as: str | None = None


async def resolve_gh_env(github_user: str | None) -> dict[str, str] | None:
    """Build an env dict with GH_TOKEN for the configured GitHub user.

    Uses ``gh auth token --user <user>`` to retrieve the token from the
    local gh credential store, then injects it as GH_TOKEN so each
    subprocess authenticates as the correct user without mutating
    global ``gh auth`` state.

    Returns None if no user is configured (inherits parent env).
    """
    if not github_user:
        return None

    result = await run("gh", "auth", "token", "--user", github_user)
    if not result.success:
        log.warning(
            "gh.token_resolve_failed",
            user=github_user,
            stderr=result.stderr[:200],
        )
        return None

    token = result.stdout.strip()
    if not token:
        log.warning("gh.empty_token", user=github_user)
        return None

    return {**os.environ, "GH_TOKEN": token}


async def get_active_gh_user() -> str | None:
    """Return the login of the currently active ``gh auth`` account.

    Parses the JSON output of ``gh auth status --json hosts`` to find
    the account with ``active: true``. Returns None on any failure
    (gh not installed, no active account, parse error).
    """
    result = await run("gh", "auth", "status", "--json", "hosts")
    if not result.success:
        log.debug("gh.active_user_failed", stderr=result.stderr[:200])
        return None

    try:
        data = json.loads(result.stdout)
    except (json.JSONDecodeError, TypeError):
        log.debug("gh.active_user_parse_failed")
        return None

    try:
        for accounts in data.get("hosts", {}).values():
            for account in accounts:
                if account.get("active"):
                    return account.get("login")
    except (AttributeError, TypeError, KeyError):
        log.debug("gh.active_user_traverse_failed")
        return None

    return None


# Bounded like the push-permission preflight: a start path must never wait on GitHub for long.
_GH_LOGIN_TIMEOUT_SECONDS = 15
# Only a login that matches github_user is cached: an unreadable one, and a mismatch the operator is told to fix
# with `gh auth switch`, are re-read on the next call so the fix takes effect at once.
_GH_LOGIN_CACHE_TTL = 300.0  # 5 minutes
_gh_login_cache: dict[str, tuple[float, str]] = {}
_ACTING_LOGIN_FAILED = "gh.acting_login_failed"


# GitHub author associations that mean the account was let into the repository: OWNER and COLLABORATOR were granted
# access, MEMBER is membership of the owning organization (no push access implied, kept so an organization's team
# counts). Every other association (CONTRIBUTOR, FIRST_TIME_CONTRIBUTOR, FIRST_TIMER, MANNEQUIN, NONE) is an outsider.
TRUSTED_AUTHOR_ASSOCIATIONS = frozenset({"OWNER", "MEMBER", "COLLABORATOR"})


def same_login(first: str, second: str) -> bool:
    """True when two GitHub logins name the same account (GitHub logins are case-insensitive)."""
    return first.casefold() == second.casefold()


def is_bot_author(author: dict | str | None) -> bool:
    """True when a PR or review *author* is a bot account (Dependabot, Renovate, any GitHub App).

    *author* is an author object or a bare login. ``gh --json author`` marks a bot with ``is_bot`` and spells
    its login ``app/<name>``; the REST API sets ``type: "Bot"`` and spells it ``<name>[bot]``; GraphQL sets
    ``__typename: "Bot"`` and spells it ``<name>`` with no marker, so a bare GraphQL login is only known as a
    bot by its object. Any of these counts. An ordinary login, an empty one or None is not a bot.
    """
    if isinstance(author, dict):
        if author.get("is_bot") is True or "Bot" in (author.get("type"), author.get("__typename")):
            return True
        author = author.get("login")
    login = (author or "").casefold() if isinstance(author, str) else ""
    return login.startswith("app/") or login.endswith("[bot]")


async def get_acting_gh_login(github_user: str | None) -> str | None:
    """The login SOVA's ``gh`` calls act as for *github_user*, or None when it cannot be read.

    Runs ``gh api user`` with the same environment every SOVA ``gh`` call uses (``resolve_gh_env``), so the
    answer is the account a write would really be made as: *github_user* when its token is in the credential
    store, else the machine's active ``gh`` account. None means unknown (``gh`` missing, logged out, timed
    out or unreadable output): the caller must fail open on it, never read it as a match.
    """
    key = github_user or ""
    cached = _gh_login_cache.get(key)
    if cached is not None and time.monotonic() < cached[0]:
        return cached[1]
    try:
        env = await resolve_gh_env(github_user)
        result = await run("gh", "api", "user", "--jq", ".login", env=env, timeout=_GH_LOGIN_TIMEOUT_SECONDS)
    except OSError:
        log.warning(_ACTING_LOGIN_FAILED, user=github_user, reason="gh_unavailable", exc_info=True)
        return None
    except Exception:  # noqa: BLE001 (fail open: a credential-store failure leaves the login unknown, logged)
        log.warning(_ACTING_LOGIN_FAILED, user=github_user, reason="env_unavailable", exc_info=True)
        return None
    login = result.stdout.strip() if result.success else ""
    if not login:
        log.warning(
            _ACTING_LOGIN_FAILED,
            user=github_user,
            reason="timed_out" if result.timed_out else "unreadable",
            stderr=result.stderr[:200],
        )
        return None
    if github_user and same_login(login, github_user):
        _gh_login_cache[key] = (time.monotonic() + _GH_LOGIN_CACHE_TTL, login)
    return login


async def gh_login_mismatch(github_user: str) -> str | None:
    """A refusal message naming both logins when ``gh`` acts as another account than *github_user*, else None.

    None also when *github_user* is empty or the acting login cannot be read: both fail open (logged by
    ``get_acting_gh_login``), so a broken ``gh`` never blocks a start on its own.
    """
    if not github_user:
        return None
    login = await get_acting_gh_login(github_user)
    if login is None or same_login(login, github_user):
        return None
    return (
        f"gh is logged in as {login}, but this project acts as {github_user}: "
        f"run `gh auth login` as {github_user} (or `gh auth switch --user {github_user}`) before writing to GitHub"
    )


async def _get_origin_url(cwd: Path | str) -> str | None:
    """Return the configured URL of the 'origin' remote, or None if unknown."""
    result = await run("git", "remote", "get-url", "origin", cwd=cwd)
    if not result.success:
        return None
    return result.stdout.strip() or None


def _is_ssh_remote(url: str) -> bool:
    """Return True if *url* is an SSH-based git remote, not HTTPS.

    check_push_permission() verifies push access via a GitHub REST API
    token, which has no bearing on SSH key-based push authentication: the
    actual ``git push`` (sova/git/branch.py:push()) authenticates over
    whichever channel the remote uses, with no GH_TOKEN override, so an SSH
    remote's real push auth is a completely different mechanism than this
    check exercises (this repo's own CLAUDE.md documents `core.sshCommand`
    for exactly this reason). Skip the API check entirely for SSH remotes
    rather than reporting a DENIED/ALLOWED verdict that reflects an auth
    path the real push will not use.
    """
    return url.startswith(("git@", "ssh://"))


async def _skip_for_ssh_remote(repo: str, cwd: Path | str | None) -> bool:
    """Return True when *cwd*'s origin remote is SSH-based (see ``_is_ssh_remote``)."""
    if cwd is None:
        return False
    origin_url = await _get_origin_url(cwd)
    if origin_url and _is_ssh_remote(origin_url):
        log.debug("gh.push_permission_check_skipped", repo=repo, reason="ssh_remote")
        return True
    return False


def _classify_permission_result(result: ShellResult, repo: str, checked_as: str | None) -> PushPermissionCheck:
    """Classify a completed ``gh api repos/{repo} --jq .permissions.push`` call.

    DENIED only for a definitive GitHub answer (``push: false``, or an HTTP
    404 the account cannot see). Every other shape (network error, malformed
    output, a permissions object missing the ``push`` key) is UNKNOWN, so a
    flaky or unreachable GitHub check never blocks a run on its own.
    """
    if not result.success:
        stderr = result.stderr.lower()
        if "http 404" in stderr:
            log.warning("gh.push_permission_denied", repo=repo, reason="repo_not_found")
            return PushPermissionCheck(PushPermission.DENIED, checked_as)
        log.debug("gh.push_permission_check_failed", repo=repo, stderr=result.stderr[:200])
        return PushPermissionCheck(PushPermission.UNKNOWN, checked_as)

    output = result.stdout.strip()
    if output == "true":
        return PushPermissionCheck(PushPermission.ALLOWED, checked_as)
    if output == "false":
        log.warning("gh.push_permission_denied", repo=repo, reason="permissions_push_false")
        return PushPermissionCheck(PushPermission.DENIED, checked_as)

    log.debug("gh.push_permission_unexpected_output", repo=repo, output=output[:100])
    return PushPermissionCheck(PushPermission.UNKNOWN, checked_as)


def _cache_lookup(repo: str, checked_as: str | None) -> PushPermissionCheck | None:
    """Return a cached confirmed result, or None on a miss.

    Caching is skipped entirely when ``checked_as`` is None: the API call ran
    under whatever gh account is ambient-active (no user configured, or a
    configured user's token failed to resolve), and that account can change
    between calls (a human running ``gh auth switch``, or a different CI job
    on a shared runner). There is no stable identity to key an entry on, so
    a hit here would risk silently reusing a different account's verdict.
    """
    if checked_as is None:
        return None
    cached = _push_permission_cache.get((repo, checked_as))
    if cached and (time.monotonic() - cached[0]) < _PUSH_PERMISSION_CACHE_TTL:
        return cached[1]
    return None


def _cache_store(repo: str, checked_as: str | None, check: PushPermissionCheck) -> None:
    """Store a confirmed result, mirroring the skip-when-unresolved rule above."""
    if checked_as is None:
        return
    _push_permission_cache[(repo, checked_as)] = (time.monotonic(), check)


async def check_push_permission(
    repo: str, *, github_user: str | None = None, cwd: Path | str | None = None
) -> PushPermissionCheck:
    """Check whether the active gh account can push to *repo*.

    Returns DENIED only when GitHub definitively reports no push access; see
    ``_classify_permission_result``. Every other outcome (gh not installed,
    network error, malformed output) returns UNKNOWN, so a flaky or
    unreachable GitHub check never blocks a run on its own. A short, explicit
    timeout keeps that fail-open guarantee fast even when the GitHub API
    hangs instead of erroring immediately.

    When *cwd* is given and the repo's ``origin`` remote is SSH-based, the
    API call is skipped entirely (see ``_is_ssh_remote``): a REST
    permissions check cannot represent SSH push auth, so checking it would
    produce a verdict unrelated to what the real push actually uses.

    Confirmed results (ALLOWED/DENIED) are cached for a few minutes per
    (repo, checked_as) to avoid spending API quota re-checking permissions
    that change rarely, under fleet concurrency where many runs start close
    together. Caching is skipped entirely when ``checked_as`` is None (see
    ``_cache_lookup``/``_cache_store``).

    The returned ``checked_as`` tells the caller which identity's token was
    actually used, so a caller reporting a denial never blames an identity
    whose credentials were never exercised (see ``PushPermissionCheck``).
    """
    if not repo:
        return PushPermissionCheck(PushPermission.UNKNOWN)

    if await _skip_for_ssh_remote(repo, cwd):
        return PushPermissionCheck(PushPermission.UNKNOWN)

    try:
        env = await resolve_gh_env(github_user)
    except OSError:
        # gh not installed: resolve_gh_env's own `gh auth token` call raises
        # before this function's own try/except (guarding the API call
        # below) is even reached. Fail open like every other gh-unavailable
        # path here, rather than letting the run crash on a missing binary.
        log.debug("gh.push_permission_check_error", repo=repo, exc_info=True)
        return PushPermissionCheck(PushPermission.UNKNOWN)
    checked_as = github_user if github_user and env is not None else None

    cached = _cache_lookup(repo, checked_as)
    if cached is not None:
        return cached

    try:
        result = await run(
            "gh",
            "api",
            f"repos/{repo}",
            "--jq",
            ".permissions.push",
            env=env,
            timeout=_PUSH_PERMISSION_TIMEOUT_SECONDS,
        )
    except OSError:
        log.debug("gh.push_permission_check_error", repo=repo, exc_info=True)
        return PushPermissionCheck(PushPermission.UNKNOWN, checked_as)

    from sova.supervisor.github_quota import track_rate_limit

    # checked_as, not github_user: when token resolution for a configured
    # github_user failed, the API call above actually ran under whatever
    # account is ambient-active, and crediting the quota hit to the
    # configured (unexercised) identity would misattribute it, the same
    # bug this PR fixed for the user-facing error message below.
    track_rate_limit(result, checked_as or "")

    check = _classify_permission_result(result, repo, checked_as)
    if check.permission is not PushPermission.UNKNOWN:
        _cache_store(repo, checked_as, check)
    return check


# The one place the auto-close keyword list lives: GitHub's full set of nine forms
# (close/closes/closed, fix/fixes/fixed, resolve/resolves/resolved). Every pattern that reads
# or rewrites a PR body for a closing reference builds from it (CLOSES_RE and
# closing_pattern_for() here, plus the two line-anchored patterns in
# sova/core/steps/_pr_body.py), so a PR body that writes "Fix #42" cannot be stripped as an
# auto-close reference by one reader and ignored as a link to the issue by another.
#
# The keyword list alone is not the shared shape: the readers and the rewriter in _pr_body.py
# must also agree on the optional colon after it (so "Fixes: #42", which GitHub honors, is a
# closing reference to all of them: CLOSING_SEPARATOR) and on the leading word boundary (so
# "bugfix #12" and "disclosed #7" are not: CLOSING_REFERENCE_PREFIX, which the two readers here
# start from; the line-anchored patterns in _pr_body.py get their boundary from the line start,
# and its inline rewriter spells the "\b" itself because it must capture the separator).
CLOSING_KEYWORDS = r"(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?)"
CLOSING_SEPARATOR = r"\s*:?\s+"
CLOSING_REFERENCE_PREFIX = rf"\b{CLOSING_KEYWORDS}{CLOSING_SEPARATOR}"
CLOSES_RE = re.compile(rf"{CLOSING_REFERENCE_PREFIX}#(\d+)", re.IGNORECASE)
# Every form GitHub closes on: ``#N``, ``owner/repo#N`` and the issue's URL. Read by closing_issue_refs() only:
# CLOSES_RE feeds callers that act on a bare number in the PR's own repository, where another one's must not appear.
_CLOSES_ANY_REPO_RE = re.compile(
    rf"{CLOSING_REFERENCE_PREFIX}"
    r"(?:(?P<repo>[\w.-]+/[\w.-]+)?#|https://github\.com/(?P<url_repo>[\w.-]+/[\w.-]+)/issues/)(?P<number>\d+)",
    re.IGNORECASE,
)

# The issue number SOVA's own branches carry (``feat/issue-1354``); shared by the dashboard resolver and
# resolve_linked_issue() so both break a multi-issue tie the same way.
BRANCH_ISSUE_RE = re.compile(r"(?:^|/)issue-(\d+)(?=$|[-_/])")
# A GitHub issue in a PR title: ``(#N)`` or ``[#N]``. Jira keys (``[PROJ-N]``) are not matched.
TITLE_ISSUE_RE = re.compile(r"[(\[]#(\d+)[)\]]")


def closing_pattern_for(issue_num: str) -> re.Pattern[str]:
    """Pattern matching a closing keyword that references exactly *issue_num*.

    A numeric GitHub issue needs its ``#``, as in CLOSES_RE: GitHub does not auto-close on
    ``Fixes 42``, and a bare number would make ``Fixed 3 flaky tests`` look like the PR for
    issue #3, so ``find_pr_for_issue()`` could adopt the wrong PR. A Jira-keyed issue is
    never written with a ``#`` (``Closes PROJ-123``), so for a non-numeric key it is optional.
    """
    hash_prefix = "#" if re.fullmatch(r"[0-9]+", issue_num) else "#?"
    return re.compile(rf"{CLOSING_REFERENCE_PREFIX}{hash_prefix}{re.escape(issue_num)}\b", re.IGNORECASE)


# "part of" is not a GitHub auto-close keyword. SOVA no longer writes it, but a
# hand-written or older PR body can carry it; it still links the PR to the
# issue, just without auto-closing it on merge. Checked
# only after CLOSES_RE finds nothing: this repo also uses "Part of #N" for
# epic linkage, so a PR body that mentions an epic that way before its own
# "Closes #N" must still resolve to the PR's own issue, not the epic. The
# search itself is scoped to the "## Issue" section first (see
# resolve_linked_issue()), the heading _pr_body.py always renders the PR's
# own closing line under, so an epic mention written earlier in
# "## Summary" can never win a bare whole-body search.
_PART_OF_RE = re.compile(r"part of\s+#(\d+)", re.IGNORECASE)

# GitHub links nothing written in a code span, so a PR body that quotes `Closes #12` while
# describing a test must not close #12.
# A span ends at the next backtick run as long as the one that opened it; a run with no partner is text.
INLINE_CODE_RE = re.compile(r"(?<!`)(`+)(?!`)[^\n]+?(?<!`)\1(?!`)")


@dataclass(frozen=True)
class IssueLinks:
    """The issues a PR body links to, split by what merging the PR must do to each.

    ``closes`` holds every issue a closing keyword names (``Closes #N``, ``Fixed: #N``): the PR
    finishes it. ``part_of`` holds the ``Part of #N`` issues the PR only partly satisfies, which
    stay open. A bare ``#N`` is in neither: it is a mention, not a link. Both keep the body's
    order without duplicates, and an issue the body both closes and calls "part of" is closed.
    """

    closes: tuple[str, ...]
    part_of: tuple[str, ...]


def linkable_prose(body: str) -> str:
    """*body* without its fenced blocks and code spans, where GitHub links nothing."""
    return INLINE_CODE_RE.sub(" ", mask_fenced_blocks(body))


def closing_issue_refs(body: str, *, repo: str) -> set[tuple[str, int]]:
    """Every issue a closing keyword in *body* names, as ``(owner/repo, number)`` with the repository in lower case.

    A bare ``#N`` belongs to *repo*, so ``Closes #5`` and ``Closes owner/repo#5`` are the same issue there.
    """
    return {
        ((m["repo"] or m["url_repo"] or repo).lower(), int(m["number"]))
        for m in _CLOSES_ANY_REPO_RE.finditer(linkable_prose(body))
    }


def parse_issue_links(body: str) -> IssueLinks:
    """Split the issue references in a PR *body* into closing and "Part of" links.

    Fenced blocks and code spans are ignored. Closing keywords are read from the whole body,
    as GitHub reads them. A "Part of" link is read from the ``## Issue`` section when the body
    has one (the section _pr_body.py and /pr write the closing decision under), so a
    "Part of #<epic>" mention in ``## Summary`` is not taken for the PR's own issue; without
    that section the whole body is read, as in resolve_linked_issue().

    Keyword matching is textual and does not understand negation or quotation, which keeps it at
    parity with GitHub: GitHub closes on "does not close #12" and "Doesn't fix #7 yet" too, so
    ignoring such text here would not stop the close. A PR body that must mention a closing
    phrase without linking has to put it in a code span or fenced block, or word it differently
    (for example "stays open" instead of "does not close #12").
    """
    prose = linkable_prose(body)
    closes = tuple(dict.fromkeys(m.group(1) for m in CLOSES_RE.finditer(prose)))
    part_of_scope = extract_section(prose, "Issue") or prose
    part_of = tuple(
        number
        for number in dict.fromkeys(m.group(1) for m in _PART_OF_RE.finditer(part_of_scope))
        if number not in closes
    )
    return IssueLinks(closes=closes, part_of=part_of)


@dataclass(frozen=True)
class PrIssueChoice:
    """The issues one PR resolves to, best candidate first, and which signal picked the first.

    ``signal`` is ``"section"`` (the ``## Issue`` section decided it), ``"branch"`` (the branch's
    ``issue-N`` did), ``"body"`` (a closing or "Part of" reference outside that section) or
    ``"none"`` (nothing decided it: the first GitHub reference, or no candidate at all).
    """

    candidates: tuple[str, ...]
    signal: str

    @property
    def primary(self) -> str | None:
        return self.candidates[0] if self.candidates else None


def choose_pr_issue(body: str, branch: str, closing_refs: Iterable[int | str] = ()) -> PrIssueChoice:
    """Resolve the issue a PR is for from its *body*, *branch* and GitHub's *closing_refs*.

    The one rule set behind the dashboard rows and the run's recorded issue. resolve_linked_issue()
    shares it but passes no *closing_refs* (it never fetches closingIssuesReferences), so it applies
    only the no-reference rules below. Code spans and fenced blocks never name an issue
    (parse_issue_links()).

    With GitHub closing references, the first rule that applies wins:

    1. The ``## Issue`` section names the branch's ``issue-N``: N, even when GitHub lists another
       issue (a stray closing phrase elsewhere in the body made it list that one).
    2. The section names a listed reference: that one, so a stacked PR that states its closing
       issue in the section keeps it.
    3. The branch encodes ``issue-N``: N, even when GitHub lists only other issues.
    4. Otherwise the first listed reference.

    When the winner is not among the listed references (rules 1 and 3 can pick one GitHub does not
    list), the listed references are dropped from ``candidates`` rather than kept as fallbacks.

    Without references the ``## Issue`` section is read first (closing before "Part of"), then the
    body's closing references, then its "Part of" references; the branch's issue breaks a tie inside
    the scope that is read. Every other candidate follows, so a caller that must reject one (a PR
    number) can try the next. A branch with no ``issue-N`` leaves the order to the body.
    """
    branch_match = BRANCH_ISSUE_RE.search(branch or "")
    branch_issue = branch_match.group(1) if branch_match else None
    section_links = parse_issue_links(extract_section(body or "", "Issue"))
    section_issues = section_links.closes + section_links.part_of

    refs = tuple(dict.fromkeys(str(n) for n in closing_refs))
    if refs:
        listed_in_section = [n for n in refs if n in section_issues]
        if branch_issue in section_issues:
            chosen, signal = branch_issue, "section"
        elif listed_in_section:
            chosen, signal = listed_in_section[0], "section"
        elif branch_issue is not None:
            chosen, signal = branch_issue, "branch"
        else:
            chosen, signal = refs[0], "none"
        if chosen not in refs:
            # The branch or section overrode every listed reference: they are strays, so no caller
            # may fall back to one of them (it would file the work under the issue just rejected).
            return PrIssueChoice((chosen,), signal)
        return PrIssueChoice((chosen, *(n for n in refs if n != chosen)), signal)

    body_links = parse_issue_links(body or "")
    scopes = (("section", section_issues), ("body", body_links.closes), ("body", body_links.part_of))
    winning = next(((name, scope) for name, scope in scopes if scope), None)
    if winning is None:
        return PrIssueChoice((), "none")
    signal, scope = winning
    first = branch_issue if branch_issue in scope else scope[0]
    ordered = dict.fromkeys((first, *(n for _, group in scopes for n in group)))
    return PrIssueChoice(tuple(ordered), signal)


def github_title_or_branch_issue(title: str, branch: str) -> str | None:
    """Last-resort issue for a PR from GitHub syntax only: title ``(#N)``, then branch ``issue-N``.

    Jira keys in the title or branch are deliberately not read, so a Jira-backed PR never has its
    ``PROJ-42`` mistaken for GitHub issue 42. The dashboard reader layers its Jira fallbacks on top.
    """
    for pattern, text in ((TITLE_ISSUE_RE, title or ""), (BRANCH_ISSUE_RE, branch or "")):
        match = pattern.search(text)
        if match:
            return match.group(1)
    return None


async def resolve_linked_issue(
    pr_number: int,
    *,
    repo: str,
    github_user: str | None = None,
) -> str | None:
    """Extract the linked issue number from a PR body (e.g. 'Closes #26' or 'Part of #26').

    References are read with parse_issue_links(), so keywords inside fenced blocks and code spans
    are ignored. The ``## Issue`` section is read first, closing references before "Part of" ones, so
    a "Part of #<epic>" mention or a stray closing phrase elsewhere in the body never wins over the
    PR's own issue. Only when that section names no issue are the body's closing references, then
    its "Part of" references, used. When several issues are named in the winning scope, the branch's
    ``issue-N`` breaks the tie if it is one of them, otherwise the first is returned.

    Returns the issue number as a string, or None if the body has no link.
    Raises RuntimeError when the PR body cannot be fetched or parsed, so a
    failed lookup is never mistaken for a PR without a linked issue.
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
        "body,headRefName",
        env=env,
    )
    if not result.success:
        log.warning("gh.pr_view_failed", pr=pr_number, stderr=result.stderr[:200])
        raise RuntimeError(f"Failed to fetch PR #{pr_number} body: {result.stderr[:200]}")

    try:
        payload = json.loads(result.stdout)
        body = payload.get("body", "") or ""
        branch = payload.get("headRefName", "") or ""
    except (json.JSONDecodeError, TypeError, AttributeError) as exc:
        log.warning("gh.pr_body_parse_failed", pr=pr_number)
        raise RuntimeError(f"Failed to parse PR #{pr_number} body: {result.stdout[:200]}") from exc

    issue_num = choose_pr_issue(body, branch).primary
    if issue_num is not None:
        log.info("gh.resolved_linked_issue", pr=pr_number, issue=issue_num)
        return issue_num

    log.warning("gh.no_linked_issue", pr=pr_number)
    return None
