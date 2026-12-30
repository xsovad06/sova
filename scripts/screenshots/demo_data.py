"""The invented project the screenshots show: issues, pull requests and runs of a small online bookshop.

Everything here is made up. Times are offsets from the moment of the capture, so the pictures never look old. No
import from ``sova``: ``capture.py`` reads this outside the demo's own environment.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from datetime import datetime, timedelta

REPO = "bookshop-demo/bookshop"
PROJECT_NAME = "bookshop"
# Neither login exists on GitHub (checked 2026-12-30), so no picture can point at a person.
USER = "demo-robin"
TEAMMATE = "demo-noor"

CHECKOUT = "Checkout 2.0"
SEARCH = "Catalog search"
_READY = ("agent:ready", "agent:researched")

SETTINGS = {
    "github_repo": REPO,
    "github_user": USER,
    "max_parallel_agents": "4",
    "supervisor.enabled": "true",
    "supervisor.require_approval": "true",
    "supervisor.auto_develop": "true",
    "supervisor.auto_research": "true",
    "supervisor.auto_review": "true",
    "supervisor.auto_address_review": "true",
    "supervisor.auto_queue": "false",
    "supervisor.task_queue": "[191, 192]",
    "dashboard.gc_on_startup": "false",
}


@dataclass(frozen=True)
class Issue:
    number: int
    title: str
    labels: tuple[str, ...] = ()
    milestone: str = ""
    needs: tuple[int, ...] = ()
    assignee: str = USER
    closed: bool = False


@dataclass(frozen=True)
class PullRequest:
    number: int
    issue: int
    title: str
    branch: str
    size: tuple[int, int, int]
    opened_hours: float
    checks: str = "SUCCESS"
    review: str = ""
    threads: tuple[int, int] = (0, 0)
    question: str = ""


@dataclass(frozen=True)
class Run:
    issue: int
    role: str
    started: timedelta
    minutes: float
    cost: float
    status: str = "done"
    step: str | None = None
    pr: int | None = None
    error: str = ""
    failure: str = ""
    done_steps: tuple[str, ...] = ()


ISSUES = (
    Issue(184, "Refund an order from the admin page", ("type: feature", "priority: high", *_READY), CHECKOUT),
    Issue(186, "Search books by author and title", ("type: feature", "priority: high", *_READY), SEARCH),
    Issue(187, "Limit failed login attempts", ("type: bug", "priority: critical", *_READY)),
    Issue(188, "Send an order confirmation email", ("type: feature", "priority: high", *_READY), CHECKOUT),
    Issue(189, "Cache the bestseller list", ("type: task", "priority: medium", *_READY), "", (), TEAMMATE),
    Issue(190, "Show stock levels in the catalog", ("type: feature", "priority: medium", *_READY), SEARCH),
    Issue(191, "Store gift wrap options with the order", ("type: feature", "priority: medium", *_READY), CHECKOUT),
    Issue(192, "Resize cover images on upload", ("type: task", "priority: medium", *_READY)),
    Issue(193, "Paginate the order history", ("type: feature", "priority: high", *_READY), CHECKOUT),
    Issue(194, "Export monthly sales as CSV", ("type: feature", "priority: medium", "agent:ready", "agent:triaged")),
    Issue(195, "Suggest titles while typing", ("type: feature", "priority: medium", *_READY), SEARCH, (186,)),
    Issue(196, "Filter search results by genre", ("type: feature", "priority: low", *_READY), SEARCH, (186, 190)),
    Issue(197, "Show the delivery date at checkout", ("type: feature", "priority: medium", *_READY), CHECKOUT, (191,)),
    Issue(198, "Email a reminder for abandoned carts", ("type: feature", "priority: low", *_READY), CHECKOUT, (188,)),
    Issue(
        199,
        "Choose a payment provider for subscriptions",
        ("type: feature", "priority: high", "agent:interactive-recommended", "agent:triaged"),
        CHECKOUT,
    ),
    Issue(
        200, "Agree on the return policy text", ("type: task", "priority: medium", "agent:human-only"), "", (), TEAMMATE
    ),
    Issue(201, "Share a wishlist by link", ("type: feature", "priority: low")),
    Issue(202, "Remember the last used filters", ("type: feature", "priority: low", *_READY), SEARCH, (196,)),
    Issue(182, "Apply discount codes at checkout", ("type: feature", "priority: high"), CHECKOUT, closed=True),
    Issue(183, "Fix rounding in the VAT total", ("type: bug", "priority: critical"), CHECKOUT, closed=True),
    Issue(181, "Keep the cart after signing in", ("type: bug", "priority: high"), CHECKOUT, closed=True),
    Issue(180, "Index the catalog for search", ("type: task", "priority: high"), SEARCH, closed=True),
    Issue(179, "Add a health check endpoint", ("type: infra", "priority: medium"), closed=True),
    Issue(178, "Validate ISBN numbers on import", ("type: bug", "priority: medium"), closed=True),
    Issue(177, "Move product photos to object storage", ("type: infra", "priority: medium"), closed=True),
    Issue(176, "Log out on every device after a password change", ("type: bug", "priority: high"), closed=True),
    Issue(175, "Round-trip test for the order export", ("type: task", "priority: low"), closed=True),
    Issue(174, "Show related books on the product page", ("type: feature", "priority: medium"), closed=True),
    Issue(173, "Cut the image size of the web container", ("type: infra", "priority: low"), closed=True),
    Issue(172, "Retry failed payment callbacks", ("type: bug", "priority: critical"), closed=True),
)

OPEN_PRS = (
    PullRequest(224, 187, "fix(auth): limit failed login attempts", "fix/issue-187", (148, 12, 6), 5.0,
                review="approve", threads=(4, 4)),
    PullRequest(222, 184, "feat(admin): refund an order from the admin page", "feat/issue-184", (412, 37, 11), 26.0,
                review="question", threads=(6, 5),
                question="Should a partial refund also return the shipping cost? The issue does not say, and the "
                "two answers need different accounting entries."),
    PullRequest(225, 186, "feat(search): search books by author and title", "feat/issue-186", (530, 64, 14), 3.2,
                review="revise", threads=(5, 2)),
    PullRequest(226, 190, "feat(catalog): show stock levels", "feat/issue-190", (203, 18, 8), 1.1),
    PullRequest(227, 189, "perf(catalog): cache the bestseller list", "feat/issue-189", (96, 21, 4), 0.4,
                checks="IN_PROGRESS"),
)  # fmt: skip

# (issue, PR, when it merged): "today" merges show in Done today, the rest feed the Merged tile and the history.
MERGED = (
    (183, 223, timedelta(hours=1.6)), (182, 221, timedelta(hours=3.1)),
    (181, 220, timedelta(days=1, hours=2)), (180, 219, timedelta(days=1, hours=7)),
    (179, 218, timedelta(days=2, hours=3)), (178, 217, timedelta(days=3, hours=5)),
    (177, 216, timedelta(days=4, hours=1)), (176, 215, timedelta(days=5, hours=4)),
    (175, 214, timedelta(days=8, hours=2)), (174, 213, timedelta(days=9, hours=6)),
    (173, 212, timedelta(days=10, hours=3)), (172, 211, timedelta(days=12, hours=5)),
)  # fmt: skip

_BEFORE_DEVELOP = ("sync", "assess", "create_worktree", "capture_baseline")


def live_runs() -> list[Run]:
    """The runs shown as running. Each started under five minutes ago: SOVA takes a process for a run's own agent
    only when the two started within five minutes of each other."""
    return [
        Run(188, "developer", timedelta(minutes=4, seconds=20), 0, 0.64, "running", "develop",
            done_steps=_BEFORE_DEVELOP),
        Run(186, "developer", timedelta(minutes=3, seconds=10), 0, 0.41, "running", "address_review", 225,
            done_steps=("ensure_worktree", "rebase")),
        Run(190, "reviewer", timedelta(minutes=1, seconds=40), 0, 0.17, "running", "review", 226),
    ]  # fmt: skip


def finished_runs() -> list[Run]:
    """Today's finished runs, and two weeks of history behind the header's figures."""
    rng = random.Random(1587)
    today = [
        Run(187, "reviewer", timedelta(hours=2.2), 9, 0.74, pr=224),
        Run(187, "developer", timedelta(hours=5.6), 41, 2.86, pr=224),
        Run(184, "developer", timedelta(hours=1.3), 22, 1.67, pr=222),
        Run(189, "developer", timedelta(hours=1.2), 44, 2.05, pr=227),
        Run(186, "reviewer", timedelta(hours=1.0), 11, 0.88, pr=225),
        Run(193, "researcher", timedelta(hours=4.0), 7, 0.46),
    ]
    history = []
    for issue, pr, ago in MERGED:
        history += [
            Run(issue, "command:integrate-pr", ago + timedelta(minutes=6), 5, round(rng.uniform(0.15, 0.35), 2), pr=pr),
            Run(issue, "reviewer", ago + timedelta(minutes=50), 9, round(rng.uniform(0.5, 1.1), 2), pr=pr),
            Run(issue, "developer", ago + timedelta(hours=2), 48, round(rng.uniform(2.4, 5.2), 2), pr=pr),
            Run(issue, "researcher", ago + timedelta(hours=3), 8, round(rng.uniform(0.3, 0.7), 2)),
        ]
    history.append(
        Run(178, "developer", timedelta(days=3, hours=9), 31, 1.94, "failed", "validate",
            error="Validation failed: 2 tests still fail after 3 attempts", failure="validation_failed")
    )  # fmt: skip
    history.append(
        Run(176, "developer", timedelta(days=5, hours=9), 12, 0.71, "stopped", "develop", error="Stopped by the user")
    )
    return today + history


def sha(seed: str) -> str:
    return hashlib.sha1(f"bookshop {seed}".encode(), usedforsecurity=False).hexdigest()


def iso(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def issue_url(number: int) -> str:
    return f"https://github.com/{REPO}/issues/{number}"


def pr_url(number: int) -> str:
    return f"https://github.com/{REPO}/pull/{number}"


def _issue_json(issue: Issue, now: datetime) -> dict:
    needs = "\n".join(f"#{n}" for n in issue.needs) or "None"
    body = (
        f"## Objective\n{issue.title}, so customers of the shop get it without asking support.\n\n"
        "## Acceptance Criteria\n- [ ] It works on a phone and on a desktop\n- [ ] Tests cover the new behaviour\n\n"
        f"## Dependencies\n{needs}\n"
    )
    return {
        "number": issue.number,
        "title": issue.title,
        "body": body,
        "state": "CLOSED" if issue.closed else "OPEN",
        "labels": [{"name": name} for name in issue.labels],
        "assignees": [{"login": issue.assignee}],
        "author": {"login": USER},
        "milestone": {"title": issue.milestone} if issue.milestone else None,
        "url": issue_url(issue.number),
        "createdAt": iso(now - timedelta(days=(206 - issue.number) * 0.6)),
        "comments": [],
    }


def _reviews(pr: PullRequest, now: datetime) -> list[dict]:
    """The review history of *pr*: SOVA's verdict markers, as ``sova.utils.review_markers`` reads them."""
    head = sha(f"head {pr.number}")

    def review(body: str, hours: float) -> dict:
        moment = iso(now - timedelta(hours=hours))
        return {"state": "COMMENTED", "body": body, "submittedAt": moment, "author": {"login": USER}}

    if pr.review == "approve":
        return [review(f"<!-- sova-review: approve sha={head} -->\n\nNo blocking findings.", 1.9)]
    if pr.review == "revise":
        return [review(f"<!-- sova-review: revise sha={head} -->\n\nThree findings to address.", 0.8)]
    if pr.review == "question":
        thread = f"PRRT_demo{pr.number}open0"
        summary = (
            f"<!-- sova-addressed: sha={head} -->\n\n## Address Review: Round 1\n\n"
            "| # | Finding | Action |\n|---|---------|--------|\n"
            "| 1 | [6/10] `shop/refunds.py:58`: A refund can exceed the paid amount | Addressed. |\n"
            f"| 2 | [5/10] `shop/refunds.py:91`: Shipping is never refunded | Needs input (open): {pr.question} |\n\n"
            f"<!-- sova-waiting: 2=thread:{thread} -->"
        )
        return [
            review(f"<!-- sova-review: revise sha={sha(f'old {pr.number}')} -->\n\nTwo findings.", 3.0),
            review(summary, 0.9),
        ]
    return []


def _pr_json(pr: PullRequest, now: datetime) -> dict:
    labels = {i.number: i.labels for i in ISSUES}[pr.issue]
    running = pr.checks != "SUCCESS"
    check = {
        "__typename": "CheckRun",
        "status": "IN_PROGRESS" if running else "COMPLETED",
        "conclusion": "" if running else "SUCCESS",
        "workflowName": "CI",
        "detailsUrl": pr_url(pr.number),
        "startedAt": iso(now - timedelta(minutes=9)),
        "completedAt": None if running else iso(now - timedelta(minutes=4)),
    }
    done_check = {**check, "status": "COMPLETED", "conclusion": "SUCCESS"}
    return {
        "number": pr.number,
        "title": pr.title,
        "headRefName": pr.branch,
        "headRefOid": sha(f"head {pr.number}"),
        "baseRefName": "main",
        "url": pr_url(pr.number),
        "reviewDecision": "",
        "isDraft": False,
        "author": {"login": USER},
        "assignees": [{"login": USER}],
        "labels": [{"name": name} for name in labels if name.startswith("type:")],
        "createdAt": iso(now - timedelta(hours=pr.opened_hours)),
        "updatedAt": iso(now - timedelta(minutes=20)),
        "body": f"Closes #{pr.issue}",
        "state": "OPEN",
        "statusCheckRollup": [{**done_check, "name": "lint"}, {**check, "name": "test"}, {**check, "name": "build"}],
        "mergeable": "MERGEABLE",
        "mergeStateStatus": "UNSTABLE" if running else "CLEAN",
        "latestReviews": [],
        "closingIssuesReferences": [{"number": pr.issue, "url": issue_url(pr.issue)}],
        "additions": pr.size[0],
        "deletions": pr.size[1],
        "changedFiles": pr.size[2],
    }


def _review_data(pr: PullRequest, now: datetime) -> dict:
    total, resolved = pr.threads
    threads = [{"id": f"PRRT_demo{pr.number}done{n}", "isResolved": True} for n in range(resolved)]
    threads += [{"id": f"PRRT_demo{pr.number}open{n}", "isResolved": False} for n in range(total - resolved)]
    return {
        "headRefOid": sha(f"head {pr.number}"),
        "reviewThreads": {"totalCount": total, "pageInfo": {"hasNextPage": False}, "nodes": threads},
        "reviews": {"pageInfo": {"hasPreviousPage": False}, "nodes": []},
        "history": {"pageInfo": {"hasPreviousPage": False}, "nodes": _reviews(pr, now)},
    }


def merged_at(ago: timedelta, now: datetime, midnight: datetime) -> datetime:
    """When a PR merged; one meant for today stays after *midnight* when the capture runs early in the morning."""
    moment = now - ago
    return max(moment, midnight + (now - midnight) / 2) if ago < timedelta(hours=12) else moment


def _merged_json(now: datetime, midnight: datetime) -> list[dict]:
    titles = {i.number: i.title for i in ISSUES}
    return [
        {
            "number": pr,
            "title": titles[issue],
            "url": pr_url(pr),
            "state": "MERGED",
            "mergedAt": iso(merged_at(ago, now, midnight)),
            "body": f"Closes #{issue}",
            "headRefName": f"feat/issue-{issue}",
            "labels": [],
            "closingIssuesReferences": [{"number": issue, "url": issue_url(issue)}],
            "author": {"login": USER},
            "assignees": [{"login": USER}],
        }
        for issue, pr, ago in MERGED
    ]


def github(now: datetime, midnight: datetime) -> dict:
    """Everything ``fake_gh.py`` can answer with; *now* and *midnight* are UTC moments."""
    return {
        "repo": REPO,
        "user": USER,
        "issues": [_issue_json(issue, now) for issue in ISSUES],
        "open_prs": [_pr_json(pr, now) for pr in OPEN_PRS],
        "merged_prs": _merged_json(now, midnight),
        "review_data": {str(pr.number): _review_data(pr, now) for pr in OPEN_PRS},
        "stars": 42,
    }
