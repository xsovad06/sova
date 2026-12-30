"""Merge operations: merge queue detection, config-aware merge, queue polling."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import quote

from sova.adapters.base import IN_REVIEW_FROM, REVIEW_RETURN_LABELS, ReviewReturn, TaskState
from sova.config.models import IntegrationConfig
from sova.git.pr import list_open_prs
from sova.utils.gh import BRANCH_ISSUE_RE, IssueLinks, parse_issue_links, resolve_gh_env
from sova.utils.logging import get_logger
from sova.utils.shell import run

if TYPE_CHECKING:
    from sova.adapters.base import Task, TaskAdapter

log = get_logger(component="git.merge")


@dataclass
class MergeQueueStatus:
    in_queue: bool
    state: str
    position: int | None
    estimated_time: str

    @property
    def is_merged(self) -> bool:
        return self.state == "MERGED"

    @property
    def is_failed(self) -> bool:
        return self.state in ("UNMERGEABLE", "LOCKED")


@dataclass
class MergeResult:
    success: bool
    merged: bool
    enqueued: bool
    message: str
    needs_poll: bool


_MERGE_QUEUE_DETECTION_QUERY = """
query($owner: String!, $name: String!, $branch: String!) {
  repository(owner: $owner, name: $name) {
    mergeQueue(branch: $branch) {
      configuration {
        mergeMethod
      }
    }
  }
}
"""

_MERGE_QUEUE_STATUS_QUERY = """
query($owner: String!, $name: String!, $pr: Int!) {
  repository(owner: $owner, name: $name) {
    pullRequest(number: $pr) {
      mergeQueueEntry {
        state
        position
        estimatedTimeToMerge
      }
      merged
    }
  }
}
"""


async def detect_merge_queue(
    *,
    repo: str,
    base_branch: str = "main",
    github_user: str = "",
) -> bool | None:
    owner, name = repo.split("/", 1)
    query = _MERGE_QUEUE_DETECTION_QUERY
    env = await resolve_gh_env(github_user)

    result = await run(
        "gh",
        "api",
        "graphql",
        "-f",
        f"owner={owner}",
        "-f",
        f"name={name}",
        "-f",
        f"branch={base_branch}",
        "-f",
        f"query={query}",
        env=env,
    )

    if not result.success:
        log.warning("git.merge.detect_queue_failed", stderr=result.stderr[:200])
        return None

    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError:
        log.warning("git.merge.detect_queue_parse_failed", exc_info=True)
        return None

    repo_data = (data.get("data") or {}).get("repository") or {}
    merge_queue = repo_data.get("mergeQueue")
    if merge_queue is None:
        return False

    return merge_queue.get("configuration") is not None


async def should_use_merge_queue(
    cfg: IntegrationConfig,
    *,
    repo: str,
    base_branch: str = "main",
    github_user: str = "",
) -> bool:
    if cfg.merge_queue_enabled == "true":
        return True
    if cfg.merge_queue_enabled == "false":
        return False

    detected = await detect_merge_queue(repo=repo, base_branch=base_branch, github_user=github_user)
    if detected is None:
        log.warning("git.merge.queue_detection_failed_fallback", msg="Falling back to non-queue merge path")
        return False
    return detected


def _build_merge_args(
    pr_number: int,
    *,
    repo: str,
    cfg: IntegrationConfig,
    use_queue: bool,
    subject: str = "",
) -> list[str]:
    """Build the ``gh pr merge`` argv. *subject* (a validated squash subject) rides only on a direct squash."""
    args = ["gh", "pr", "merge", str(pr_number), "--repo", repo]

    if not use_queue:
        if cfg.merge_method == "squash":
            args.append("--squash")
            if subject:
                args.extend(["--subject", subject])
        elif cfg.merge_method == "rebase":
            args.append("--rebase")
        elif cfg.merge_method == "merge":
            args.append("--merge")

    if cfg.delete_branch and not use_queue:
        args.append("--delete-branch")

    return args


# The repository setting behind each `gh pr merge` method flag, in the stable order a message lists them.
_ALLOWED_FIELDS = {"merge": "mergeCommitAllowed", "rebase": "rebaseMergeAllowed", "squash": "squashMergeAllowed"}


async def read_allowed_merge_methods(*, repo: str, env: dict[str, str] | None) -> tuple[str, ...] | None:
    """The merge methods *repo* allows, in a stable order (merge, rebase, squash).

    None when they cannot be read, and when none is allowed: a repository allowing nothing is no answer to act on,
    so an empty tuple never stands for "unreadable".
    """
    result = await run("gh", "repo", "view", repo, "--json", ",".join(_ALLOWED_FIELDS.values()), env=env)
    if not result.success:
        log.warning("git.merge.allowed_methods_failed", repo=repo, stderr=result.stderr[:200])
        return None
    try:
        data = json.loads(result.stdout)
        flags = {method: data[key] for method, key in _ALLOWED_FIELDS.items()}
    except (json.JSONDecodeError, KeyError, TypeError):
        log.warning("git.merge.allowed_methods_unparseable", repo=repo)
        return None
    if not all(isinstance(flag, bool) for flag in flags.values()):
        log.warning("git.merge.allowed_methods_unparseable", repo=repo)
        return None
    allowed = tuple(method for method, flag in flags.items() if flag)
    if not allowed:
        log.warning("git.merge.no_allowed_methods", repo=repo)
        return None
    return allowed


async def squash_is_sole_merge_method(*, repo: str, github_user: str = "") -> bool | None:
    """True when the repository allows squash merging and nothing else, False otherwise.

    None when the allowed methods cannot be read, so "could not tell" never reads as "several methods".
    Under ``merge_method = "auto"`` the merge squashes only in this case (:func:`resolve_merge_method`).
    """
    allowed = await read_allowed_merge_methods(repo=repo, env=await resolve_gh_env(github_user))
    return None if allowed is None else allowed == ("squash",)


@dataclass(frozen=True)
class MergeMethodChoice:
    """The method a direct merge passes to `gh pr merge`, or why there is none.

    *method* is set when the method is configured, or is ``auto`` and the repository allows exactly one.
    Otherwise *allowed* lists the several methods the repository allows, or is None when they could not be read.
    """

    method: str = ""
    allowed: tuple[str, ...] | None = None

    @property
    def unreadable(self) -> bool:
        return not self.method and self.allowed is None

    def refusal(self, repo: str) -> str:
        """Why there is no method, naming the setting that fixes it."""
        if self.allowed is None:
            return (
                f"cannot read the merge methods {repo} allows, so integration.merge_method auto cannot be resolved: "
                "retry, or set integration.merge_method explicitly"
            )
        return (
            f"integration.merge_method is auto and {repo} allows several merge methods ({', '.join(self.allowed)}): "
            "set integration.merge_method to the one to use"
        )


async def resolve_merge_method(cfg: IntegrationConfig, *, repo: str, env: dict[str, str] | None) -> MergeMethodChoice:
    """Resolve ``auto`` to the repository's one allowed method; an explicit method is returned without a lookup.

    `gh pr merge` without a method flag prompts for one, which fails headless, so the `sova pr merge` path
    (:func:`sova.git.pr_phases.merge`, through ``direct_merge_config``) and its revert gate resolve ``auto`` here
    before building the command. :func:`merge_pr` does not: it passes ``auto`` on as no flag, for a caller that
    resolves the method first.
    """
    if cfg.merge_method != "auto":
        return MergeMethodChoice(method=cfg.merge_method)
    allowed = await read_allowed_merge_methods(repo=repo, env=env)
    if allowed is not None and len(allowed) == 1:
        return MergeMethodChoice(method=allowed[0])
    return MergeMethodChoice(allowed=allowed)


async def _get_pr_base_branch(
    pr_number: int,
    *,
    repo: str,
    github_user: str = "",
) -> str:
    env = await resolve_gh_env(github_user)
    result = await run(
        "gh",
        "pr",
        "view",
        str(pr_number),
        "--repo",
        repo,
        "--json",
        "baseRefName",
        "--jq",
        ".baseRefName",
        env=env,
    )
    if result.success and result.stdout.strip():
        return result.stdout.strip()
    log.warning("git.merge.base_branch_lookup_failed", pr=pr_number, msg="Falling back to 'main'")
    return "main"


async def merge_pr(
    pr_number: int,
    *,
    repo: str,
    cfg: IntegrationConfig,
    github_user: str = "",
    base_branch: str = "",
    subject: str = "",
) -> MergeResult:
    if not base_branch:
        base_branch = await _get_pr_base_branch(pr_number, repo=repo, github_user=github_user)

    use_queue = await should_use_merge_queue(
        cfg,
        repo=repo,
        base_branch=base_branch,
        github_user=github_user,
    )

    log.info(
        "git.merge.start",
        pr=pr_number,
        method=cfg.merge_method,
        use_queue=use_queue,
    )

    args = _build_merge_args(pr_number, repo=repo, cfg=cfg, use_queue=use_queue, subject=subject)
    env = await resolve_gh_env(github_user)
    result = await run(*args, env=env)

    if not result.success:
        return MergeResult(
            success=False,
            merged=False,
            enqueued=False,
            message=result.stderr.strip() or result.stdout.strip(),
            needs_poll=False,
        )

    output = result.stdout.strip()

    if use_queue or "already queued" in output.lower() or "added to merge queue" in output.lower():
        return MergeResult(
            success=True,
            merged=False,
            enqueued=True,
            message=output or "PR enqueued in merge queue",
            needs_poll=True,
        )

    return MergeResult(
        success=True,
        merged=True,
        enqueued=False,
        message=output or "PR merged successfully",
        needs_poll=False,
    )


async def get_merge_queue_status(
    pr_number: int,
    *,
    repo: str,
    github_user: str = "",
) -> MergeQueueStatus:
    owner, name = repo.split("/", 1)
    env = await resolve_gh_env(github_user)

    result = await run(
        "gh",
        "api",
        "graphql",
        "-f",
        f"owner={owner}",
        "-f",
        f"name={name}",
        "-F",
        f"pr={pr_number}",
        "-f",
        f"query={_MERGE_QUEUE_STATUS_QUERY}",
        env=env,
    )

    if not result.success:
        log.warning("git.merge.queue_status_failed", pr=pr_number, stderr=result.stderr[:200])
        return MergeQueueStatus(in_queue=True, state="UNKNOWN", position=None, estimated_time="")

    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError:
        log.warning("git.merge.queue_status_parse_failed", pr=pr_number, exc_info=True)
        return MergeQueueStatus(in_queue=True, state="UNKNOWN", position=None, estimated_time="")

    pr_data = ((data.get("data") or {}).get("repository") or {}).get("pullRequest") or {}

    if pr_data.get("merged"):
        return MergeQueueStatus(in_queue=False, state="MERGED", position=None, estimated_time="")

    entry = pr_data.get("mergeQueueEntry")
    if entry is None:
        return MergeQueueStatus(in_queue=False, state="NOT_QUEUED", position=None, estimated_time="")

    return MergeQueueStatus(
        in_queue=True,
        state=entry.get("state", "QUEUED"),
        position=entry.get("position"),
        estimated_time=entry.get("estimatedTimeToMerge") or "",
    )


async def poll_merge_queue(
    pr_number: int,
    *,
    repo: str,
    cfg: IntegrationConfig,
    github_user: str = "",
) -> MergeQueueStatus:
    loop = asyncio.get_event_loop()
    start_time = loop.time()
    interval = cfg.merge_queue_poll_interval
    timeout = cfg.merge_queue_timeout
    consecutive_unknown = 0
    max_consecutive_unknown = 5

    while True:
        elapsed = loop.time() - start_time
        if elapsed >= timeout:
            break

        status = await get_merge_queue_status(pr_number, repo=repo, github_user=github_user)

        if status.is_merged:
            log.info("git.merge.queue_merged", pr=pr_number)
            return status

        if status.is_failed:
            log.warning("git.merge.queue_ejected", pr=pr_number, state=status.state)
            return status

        if not status.in_queue:
            log.info("git.merge.queue_left", pr=pr_number, state=status.state)
            return status

        if status.state == "UNKNOWN":
            consecutive_unknown += 1
            if consecutive_unknown >= max_consecutive_unknown:
                log.warning(
                    "git.merge.queue_api_unavailable",
                    pr=pr_number,
                    failures=consecutive_unknown,
                    msg="Too many consecutive API failures, stopping poll",
                )
                return MergeQueueStatus(
                    in_queue=True,
                    state="TIMEOUT",
                    position=None,
                    estimated_time="",
                )
        else:
            consecutive_unknown = 0

        position_info = f" (position {status.position})" if status.position is not None else ""
        log.info("git.merge.queue_waiting", pr=pr_number, state=status.state, position=position_info)

        remaining = timeout - (loop.time() - start_time)
        if remaining <= 0:
            break
        await asyncio.sleep(min(interval, remaining))

    log.warning("git.merge.queue_timeout", pr=pr_number, timeout=timeout)
    return MergeQueueStatus(
        in_queue=True,
        state="TIMEOUT",
        position=None,
        estimated_time="",
    )


async def delete_remote_branch(
    branch: str,
    *,
    repo: str,
    github_user: str = "",
) -> bool:
    env = await resolve_gh_env(github_user)
    result = await run(
        "gh",
        "api",
        "-X",
        "DELETE",
        f"repos/{repo}/git/refs/heads/{branch}",
        env=env,
    )
    if not result.success:
        log.warning("git.merge.delete_branch_failed", branch=branch, stderr=result.stderr[:200])
        return False
    log.info("git.merge.branch_deleted", branch=branch)
    return True


async def handle_post_merge_state(
    issue_number: str | int | None,
    *,
    post_merge_state: str,
    repo: str,
    github_user: str = "",
    adapter: TaskAdapter | None = None,
    project_dir: Path | None = None,
) -> bool:
    """Move one issue to *post_merge_state*. Returns False when nothing was moved.

    An adapter's own failure propagates as its exception; the gh fallback logs it and returns False.
    A closed issue (state ``done``) also leaves ``supervisor.task_queue`` when *project_dir* is given,
    so the queue loses it whether or not the supervisor runs.
    """
    if not issue_number:
        return False
    moved = await _move_to_post_merge_state(
        issue_number, post_merge_state=post_merge_state, repo=repo, github_user=github_user, adapter=adapter
    )
    if moved and _post_merge_target(post_merge_state) is TaskState.DONE and project_dir is not None:
        await _drop_from_task_queue(issue_number, project_dir)
    return moved


async def _drop_from_task_queue(issue_number: str | int, project_dir: Path) -> None:
    """Remove a just-closed issue from the saved queue; a failure is logged, never raised.

    The close already happened, so a persistence error must not turn it into a failed merge step.
    """
    from sova.config.db_loader import remove_from_task_queue

    try:
        number = int(issue_number)
    except (TypeError, ValueError):
        return  # a Jira key is not a queue entry
    try:
        await remove_from_task_queue(project_dir, [number])
    except Exception:  # noqa: BLE001 (the issue is already closed; a queue write failure must not undo that result)
        log.warning("git.merge.queue_prune_failed", issue=issue_number, exc_info=True)


# The post-merge states that finish an issue. Any other value leaves it open and in play, so it is not moved
# and its labels stay.
_POST_MERGE_TARGETS = frozenset({TaskState.DONE, TaskState.ON_QA})


def _post_merge_target(post_merge_state: str) -> TaskState | None:
    """The state *post_merge_state* moves a merged PR's issue to, or None for a value that moves nothing.

    The single parse of ``integration.post_merge_state``: the move and the label strip both read it, so the
    strip can never skip an issue the move finished, nor run on one it left alone.
    """
    try:
        target = TaskState(post_merge_state)
    except ValueError:
        return None
    return target if target in _POST_MERGE_TARGETS else None


async def _move_to_post_merge_state(
    issue_number: str | int,
    *,
    post_merge_state: str,
    repo: str,
    github_user: str,
    adapter: TaskAdapter | None,
) -> bool:
    target_state = _post_merge_target(post_merge_state)
    if target_state is None:
        log.warning(
            "git.merge.unknown_post_merge_state",
            state=post_merge_state,
            issue=issue_number,
            msg="Unsupported post_merge_state value, skipping state transition",
        )
        return False

    if adapter is not None:
        await adapter.transition_state(str(issue_number), target_state)
        return True

    env = await resolve_gh_env(github_user)

    if target_state is TaskState.DONE:
        result = await run(
            "gh",
            "issue",
            "close",
            str(issue_number),
            "--repo",
            repo,
            env=env,
        )
        if not result.success:
            log.warning("git.merge.close_issue_failed", issue=issue_number, stderr=result.stderr[:200])
        return result.success

    result = await run(
        "gh",
        "issue",
        "edit",
        str(issue_number),
        "--repo",
        repo,
        "--add-label",
        "agent:on-qa",
        env=env,
    )
    if not result.success:
        log.warning("git.merge.on_qa_label_failed", issue=issue_number, stderr=result.stderr[:200])
    return result.success


# Workflow labels that no longer apply once a merged PR has finished an issue. Suitability and hold labels
# (agent:ready, agent:on-hold) are a person's call and stay, sova:approved as a finished issue's record;
# agent:on-qa is the on_qa state itself.
# TestMergedStripLabelsProse pins the commands' prose to this tuple.
_MERGED_STRIP_LABELS = ("agent:in-review", "agent:in-progress", "sova:revise", "sova:block")
# The merged PR's review verdict, which a "Part of" issue must not carry into its next PR: sova:approved alone
# satisfies the supervisor's review_completed gate. The next PR's own verdict is on its review marker.
_VERDICT_LABELS = ("sova:approved", "sova:revise", "sova:block")


@dataclass
class MergedIssues:
    """What :func:`handle_merged_pr_issues` did to each issue a merged PR body closes or is part of.

    Of the "Part of" issues, ``returned`` went from review to TRIAGED, ``restored`` went back to the states a
    person had set before the review, and ``part_of`` were left in their state.
    ``labels_left`` maps a moved issue whose workflow labels were not all removed to the labels still on it,
    or to None when its labels could not be read. ``labels_missing`` maps a restored issue to the labels it did
    not get back. Each is a failure (:attr:`has_failures`).
    """

    transitioned: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    part_of: list[str] = field(default_factory=list)
    returned: list[str] = field(default_factory=list)
    restored: dict[str, tuple[TaskState, ...]] = field(default_factory=dict)
    labels_left: dict[str, tuple[str, ...] | None] = field(default_factory=dict)
    labels_missing: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def has_failures(self) -> bool:
        return bool(self.failed or self.labels_left or self.labels_missing)

    def describe(self, post_merge_state: str) -> list[str]:
        # A "Part of" issue is a deliberate skip, not a failure: it is listed so the operator can tell
        # "left open on purpose" from "not linked".
        return (
            [f"issue #{n} moved to {post_merge_state}" for n in self.transitioned]
            + [f"issue #{n} not updated (see log)" for n in self.failed]
            + [_describe_labels_left(n, left) for n, left in self.labels_left.items()]
            + [f"issue #{n} lost {', '.join(labels)}: add by hand" for n, labels in self.labels_missing.items()]
            + [f"issue #{n} left open (Part of): back to {TaskState.TRIAGED.value}" for n in self.returned]
            + [
                f"issue #{n} left open (Part of): back to {' and '.join(map(_label_name, states))}"
                for n, states in self.restored.items()
            ]
            + [f"issue #{n} left open (Part of): state unchanged" for n in self.part_of]
        )


def _label_name(state: TaskState) -> str:
    """*state* as its ``agent:`` label spells it, without that prefix."""
    return state.value.replace("_", "-")


def _describe_labels_left(issue: str, left: tuple[str, ...] | None) -> str:
    if left is None:
        return f"issue #{issue} labels unreadable: workflow labels may remain, remove them by hand"
    return f"issue #{issue} still labeled {', '.join(left)}: remove by hand"


async def _strip_workflow_labels(
    issue: str, labels: tuple[str, ...], *, repo: str, env: dict[str, str] | None
) -> tuple[str, ...] | None:
    """Remove those of *labels* the issue carries. Returns the ones left, or None if unreadable.

    Only carried labels are removed, so a repository that never created one (``sova:block``) is no error, and a
    label already gone by the time of the delete ("Label does not exist") counts as removed. A removal that fails
    or raises leaves that label in the result and the rest are still tried, so a partial removal never reads as
    unreadable labels.
    """
    view = await run("gh", "issue", "view", issue, "--repo", repo, "--json", "labels", env=env)
    if not view.success:
        log.warning("git.merge.labels_unreadable", issue=issue, stderr=view.stderr[:200])
        return None
    try:
        carried = {label["name"] for label in json.loads(view.stdout).get("labels", [])}
    except (json.JSONDecodeError, AttributeError, KeyError, TypeError):
        log.warning("git.merge.labels_unparseable", issue=issue)
        return None
    left: list[str] = []
    for label in labels:
        if label not in carried:
            continue
        if not await _remove_label(issue, label, repo=repo, env=env):
            left.append(label)
    return tuple(left)


# GitHub's message when a label DELETE names a label the issue no longer carries. A bare 404 is not enough:
# GitHub also answers 404 for a missing issue or repository, or one the token cannot see, and then the label
# is still there.
_LABEL_ALREADY_GONE = "label does not exist"


async def _remove_label(issue: str, label: str, *, repo: str, env: dict[str, str] | None) -> bool:
    """Remove *label* from *issue*; True when it is gone, including GitHub's "Label does not exist" answer."""
    path = f"repos/{repo}/issues/{issue}/labels/{quote(label, safe='')}"
    try:
        result = await run("gh", "api", "--method", "DELETE", path, env=env)
    except Exception:  # noqa: BLE001 (one label's error must not hide which other labels were removed)
        log.warning("git.merge.label_remove_failed", issue=issue, label=label, exc_info=True)
        return False
    if result.success:
        return True
    # gh prints the error message on stderr and the response body on stdout; either may carry it.
    if _LABEL_ALREADY_GONE in f"{result.stderr}\n{result.stdout}".lower():
        return True
    log.warning("git.merge.label_remove_failed", issue=issue, label=label, stderr=result.stderr[:200])
    return False


async def read_pr_body(pr_number: int, *, repo: str, env: dict[str, str] | None) -> str | None:
    """Read PR *pr_number*'s body. None when it cannot be read, so "could not tell" is not an empty body."""
    result = await run("gh", "pr", "view", str(pr_number), "--repo", repo, "--json", "body", env=env)
    if not result.success:
        log.warning("git.merge.pr_body_unreadable", pr=pr_number, stderr=result.stderr[:200])
        return None
    try:
        return json.loads(result.stdout).get("body") or ""
    except (json.JSONDecodeError, AttributeError):
        log.warning("git.merge.pr_body_unparseable", pr=pr_number)
        return None


async def read_issue_links(pr_number: int, *, repo: str, env: dict[str, str] | None) -> IssueLinks | None:
    """Read PR *pr_number*'s body and parse its issue links. None when the body cannot be read."""
    body = await read_pr_body(pr_number, repo=repo, env=env)
    return None if body is None else parse_issue_links(body)


async def _strip_moved_issue_labels(
    issue: str, labels: tuple[str, ...], *, pr_number: int, repo: str, env: dict[str, str] | None
) -> tuple[str, ...] | None:
    """:func:`_strip_workflow_labels` for an issue already moved, where an error reads as unreadable labels.

    A removal's own error is already a label left (:func:`_remove_label`), so what reaches this catch is the
    label read. The issue is already moved, so that failure must not abort the other issues the PR links.
    """
    try:
        return await _strip_workflow_labels(issue, labels, repo=repo, env=env)
    except Exception:  # noqa: BLE001 (the issue is already moved; a label failure must not abort the rest)
        log.warning("git.merge.label_strip_failed", issue=issue, pr=pr_number, exc_info=True)
        return None


async def _issues_of_other_open_prs(pr_number: int, *, repo: str, github_user: str) -> set[str] | None:
    """The issues an open PR other than *pr_number* links or is named after. None when the PRs cannot be listed."""
    issues: set[str] = set()
    try:
        for pr in await list_open_prs(repo=repo, github_user=github_user, raise_on_error=True):
            if pr.get("number") == pr_number:
                continue
            links = parse_issue_links(pr.get("body") or "")
            issues.update(links.closes, links.part_of)
            if branch := BRANCH_ISSUE_RE.search(pr.get("headRefName") or ""):
                issues.add(branch.group(1))
    except Exception:  # noqa: BLE001 (the issues the PR closes are already handled; their result must not be lost)
        log.warning("git.merge.open_prs_unreadable", pr=pr_number, exc_info=True)
        return None
    return issues


def _return_labels_on(task: Task) -> frozenset[str]:
    """The ``REVIEW_RETURN_LABELS`` that *task* carries."""
    return REVIEW_RETURN_LABELS & {label.casefold() for label in task.labels}


async def _restore_other_states(
    outcome: MergedIssues, issue: str, taken: tuple[TaskState, ...], adapter: TaskAdapter
) -> None:
    """Label *issue*, already moved to the first of *taken*, with the others too, and record what it got back.

    A state move leaves one state label, so an issue that carried two needs a second write. A second ``--apply``
    does not repeat one that fails, since the issue is out of review by then: it is listed in ``labels_missing``.
    """
    outcome.restored[issue] = taken[:1]
    for state in taken[1:]:
        label = f"agent:{_label_name(state)}"
        try:
            await adapter.add_label(issue, label)
            outcome.restored[issue] += (state,)
        except Exception:  # noqa: BLE001 (the issue is already moved; the other issues must still be handled)
            log.warning("git.merge.part_of_label_not_restored", issue=issue, label=label, exc_info=True)
            outcome.labels_missing[issue] = (*outcome.labels_missing.get(issue, ()), label)


async def _return_part_of_issues(
    outcome: MergedIssues,
    *,
    pr_number: int,
    repo: str,
    github_user: str,
    env: dict[str, str] | None,
    adapter: TaskAdapter,
) -> None:
    """Move each "Part of" issue still in review out of it: its PR is merged and work remains.

    It goes back to the human-only or needs-spec state a person's start on the PR took from it, else to TRIAGED. An
    issue another open PR links stays in review, and any other state is not this merge's to change. An issue in
    review loses the merged PR's verdict labels either way. The labels that decide who may work on the issue
    (``agent:ready``, ``agent:interactive-recommended``) are not touched, so only an issue SOVA was allowed to start
    becomes startable again.
    """
    in_open_prs = await _issues_of_other_open_prs(pr_number, repo=repo, github_user=github_user)
    linked, outcome.part_of = outcome.part_of, []
    for issue in linked:
        may_leave = in_open_prs is not None and issue not in in_open_prs
        try:
            history = await adapter.states_taken_by_review(issue) if may_leave else ReviewReturn()
            may_leave = may_leave and history is not None
            taken, carried = history if history is not None else ReviewReturn()
            task, moved = await adapter.transition_state_if(
                issue,
                taken[0] if taken else TaskState.TRIAGED,
                lambda task, may_leave=may_leave, carried=carried: (
                    may_leave and task.state is TaskState.IN_REVIEW and _return_labels_on(task) == carried
                ),
            )
        except Exception:  # noqa: BLE001 (one issue's failure must not abort the other issues)
            log.warning("git.merge.part_of_return_failed", issue=issue, pr=pr_number, exc_info=True)
            outcome.failed.append(issue)
            continue
        stays_in_review = not moved and task.state is TaskState.IN_REVIEW
        # Refused although it might leave: a label the decision used changed after the history read.
        if stays_in_review and (may_leave or in_open_prs is None or history is None):
            unknown = "labels_changed"
            if in_open_prs is None:
                unknown = "open_prs"
            elif history is None:
                unknown = "label_history"
            log.warning("git.merge.part_of_return_unknown", issue=issue, pr=pr_number, unknown=unknown)
            outcome.failed.append(issue)
            continue
        if moved and taken:
            await _restore_other_states(outcome, issue, taken, adapter)
        else:
            (outcome.returned if moved else outcome.part_of).append(issue)
        if moved or stays_in_review:
            left = await _strip_moved_issue_labels(issue, _VERDICT_LABELS, pr_number=pr_number, repo=repo, env=env)
            if left is None or left:
                outcome.labels_left[issue] = left


async def handle_merged_pr_issues(
    pr_number: int,
    *,
    post_merge_state: str,
    repo: str,
    github_user: str = "",
    adapter: TaskAdapter | None = None,
    project_dir: Path | None = None,
) -> MergedIssues | None:
    """Apply *post_merge_state* to the issues a merged GitHub PR closes, and take its "Part of" issues out of review.

    The merged PR's body decides, through :func:`parse_issue_links`: an issue a closing keyword
    names moves to *post_merge_state*. A ``Part of #N`` issue (a hand-written or older PR body) stays open;
    with an *adapter*, one still in review goes back (:func:`_return_part_of_issues`), since
    :func:`mark_pr_issues_in_review` or a person's start moved it there. A bare ``#N`` is left untouched. Which
    issue the caller associates with the PR plays no part (#1340). Returns None when the PR body cannot be read, so
    "could not tell" never reads as "nothing linked".

    A closing issue moved to ``done`` or ``on_qa`` also loses the :data:`_MERGED_STRIP_LABELS` it carries,
    whether the adapter or the ``gh`` fallback moved it. A removal that fails is listed in ``labels_left``;
    the close itself stands (#1425). GitHub only: every caller (``sova linked-issues --apply``, the merge queue
    monitor, crash recovery) checks ``task_source.type == "github"`` first, so a Jira ticket never reaches the
    ``gh`` label calls.
    """
    env = await resolve_gh_env(github_user)
    links = await read_issue_links(pr_number, repo=repo, env=env)
    if links is None:
        return None
    outcome = MergedIssues(part_of=list(links.part_of))
    for issue in links.closes:
        try:
            moved = await handle_post_merge_state(
                issue,
                post_merge_state=post_merge_state,
                repo=repo,
                github_user=github_user,
                adapter=adapter,
                project_dir=project_dir,
            )
        except Exception:  # noqa: BLE001 (one issue's failure must not abort the other issues)
            log.warning("git.merge.post_merge_state_failed", issue=issue, pr=pr_number, exc_info=True)
            moved = False
        (outcome.transitioned if moved else outcome.failed).append(issue)
        # Only a move to a finishing state reports moved (_post_merge_target), so a moved issue is finished.
        if moved:
            left = await _strip_moved_issue_labels(issue, _MERGED_STRIP_LABELS, pr_number=pr_number, repo=repo, env=env)
            if left is None or left:
                outcome.labels_left[issue] = left
    if outcome.part_of and adapter is not None:
        await _return_part_of_issues(
            outcome, pr_number=pr_number, repo=repo, github_user=github_user, env=env, adapter=adapter
        )
    log.info(
        "git.merge.merged_pr_issues_handled",
        pr=pr_number,
        transitioned=outcome.transitioned,
        part_of_ignored=outcome.part_of,
        part_of_returned=outcome.returned,
        part_of_restored=outcome.restored,
        failed=outcome.failed,
        labels_left=outcome.labels_left,
        labels_missing=outcome.labels_missing,
    )
    return outcome


@dataclass
class OpenedPrIssues:
    """What :func:`mark_pr_issues_in_review` did to each issue an open PR body links."""

    moved: list[str] = field(default_factory=list)
    already: list[str] = field(default_factory=list)
    left: list[tuple[str, TaskState]] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)

    def describe(self) -> list[str]:
        return (
            [f"issue #{n} moved to {TaskState.IN_REVIEW.value}" for n in self.moved]
            + [f"issue #{n} already {TaskState.IN_REVIEW.value}" for n in self.already]
            + [f"issue #{n} left at {state.value} (not moved)" for n, state in self.left]
            + [f"issue #{n} not updated (see log)" for n in self.failed]
        )


async def mark_pr_issues_in_review(
    pr_number: int, *, repo: str, adapter: TaskAdapter, github_user: str = ""
) -> OpenedPrIssues | None:
    """Move each issue an open PR closes or is part of to IN_REVIEW, as the pipeline's create_pr step does.

    An interactive ``/pr`` has no create_pr step, so without this the issue keeps reading as BACKLOG and a
    developer run on it fails its state gate. Only an issue in ``IN_REVIEW_FROM`` moves. Returns None when
    the PR body cannot be read.
    """
    env = await resolve_gh_env(github_user)
    links = await read_issue_links(pr_number, repo=repo, env=env)
    if links is None:
        return None
    outcome = OpenedPrIssues()
    for issue in (*links.closes, *links.part_of):
        try:
            state = await adapter.get_state(issue)
            if state is TaskState.IN_REVIEW:
                outcome.already.append(issue)
            elif state in IN_REVIEW_FROM:
                await adapter.transition_state(issue, TaskState.IN_REVIEW)
                outcome.moved.append(issue)
            else:
                outcome.left.append((issue, state))
        except Exception:  # noqa: BLE001 (one issue's failure must not abort the other issues)
            log.warning("git.merge.mark_in_review_failed", issue=issue, pr=pr_number, exc_info=True)
            outcome.failed.append(issue)
    log.info(
        "git.merge.opened_pr_issues_handled",
        pr=pr_number,
        moved=outcome.moved,
        already=outcome.already,
        left=[issue for issue, _ in outcome.left],
        failed=outcome.failed,
    )
    return outcome
