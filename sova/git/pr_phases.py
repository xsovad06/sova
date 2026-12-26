"""The mechanical phases of `/pr` and `/integrate-pr`, run by `sova pr` (issue #1337).

Each phase ends with one verdict line whose first word(s) are a token from :data:`VERDICTS`, the one table the
subcommands, the command prompts and the tests share. A phase never turns an unreadable answer into a pass: a
failed lookup raises :class:`PhaseError`, which the CLI prints and exits 1 on.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from sova.config.models import IntegrationConfig
from sova.git.merge import _build_merge_args, resolve_merge_method
from sova.git.pr import (
    CheckConclusion,
    CICheck,
    UnknownCommitError,
    get_ci_checks_for_sha,
    sha_has_workflow_runs,
    update_pr_body,
)
from sova.git.workflow_paths import owed_run
from sova.utils.files import read_text_or_none
from sova.utils.gh import TRUSTED_AUTHOR_ASSOCIATIONS, closing_issue_refs, parse_issue_links
from sova.utils.shell import run

if TYPE_CHECKING:
    from sova.adapters.review_threads import DismissOutcome, ReviewFinding, ReviewSnapshot

NO_CI_TRIGGERED = "NO CI TRIGGERED"

# Verdict token -> exit code, per subcommand. A failed lookup exits ERROR_EXIT with an "ERROR:" line instead.
VERDICTS: dict[str, dict[str, int]] = {
    "wait-ci": {
        "CI PASSED": 0,
        "CI FAILED": 10,
        "CI CANCELED": 11,
        "CI PENDING": 12,
        NO_CI_TRIGGERED: 13,
        "NO CHECKS": 14,
    },
    "mergeability": {"MERGEABLE": 0, "UPDATE_REQUIRED": 20, "CONFLICTING": 21, "MERGED": 22, "CLOSED": 23},
    "revert-gate": {
        "GATE_PASS": 0,
        "GATE_SKIPPED": 0,
        "GATE_CONFLICT": 30,
        "GATE_REPLAY_CONFLICT": 31,
        "GUARD_NOT_LIVE": 32,
        "GATE_FAIL": 33,
        "GATE_ERROR": 34,
        "GATE_TITLE_SCOPE": 35,
    },
    "revert-audit": {
        "AUDIT_PASS": 0,
        "AUDIT_SKIPPED": 0,
        "GUARD_NOT_LIVE": 32,
        "AUDIT_FAIL": 40,
        "AUDIT_UNRESOLVED": 41,
    },
    "merge": {"MERGED": 0, "ENQUEUED": 0, "HEAD_CHANGED": 50, "POLICY_BLOCKED": 51, "MERGE_FAILED": 52, "MAIN_RED": 53},
    "dropped-files": {"DROPPED_FILE_CHECK_PASS": 0, "DROPPED_FILE_CHECK_FAIL": 60, "DROPPED_FILE_CHECK_ERROR": 61},
    "change-requests": {
        "NO_CHANGE_REQUESTS": 0,
        "STALE_DISMISSED": 0,
        "HEAD_CHANGED": 50,
        "CHANGES_REQUESTED": 70,
        "DISMISS_FAILED": 71,
        "CI_NOT_PASSED": 72,
    },
    "set-body": {
        "BODY_SET": 0,
        "BODY_FILE_INVALID": 80,
        "CLOSING_LINK_DROPPED": 81,
        "WRITE_FAILED": 82,
        "READBACK_FAILED": 83,
        "READBACK_MISMATCH": 84,
    },
}
ERROR_EXIT = 1

# The Bash tool caps one call at 600 s, so a wait-ci call returns within this many seconds.
WAIT_CI_BUDGET_SECONDS = 540.0
WAIT_CI_INTERVAL_SECONDS = 30.0
# Consecutive polls that saw no check and no workflow run before a head counts as never having triggered CI.
NO_CI_POLLS = 5
MERGEABILITY_RETRIES = 5
MERGEABILITY_RETRY_SECONDS = 5.0
# gh's answer for the rulesets endpoint on a plan that has none: no ruleset can require anything there.
_NO_RULESETS_PLAN = "Upgrade to GitHub Pro"
_NO_REQUIRED = ("no required checks reported", "no checks reported")
# GitHub's files endpoint ends its list here without saying so.
_MAX_LISTED_FILES = 3000
_WORKFLOWS_QUERY = (
    "query($owner:String!,$name:String!,$tree:String!){repository(owner:$owner,name:$name)"
    "{object(expression:$tree){... on Tree{entries{name object{... on Blob{text}}}}}}}"
)


class PhaseError(RuntimeError):
    """A lookup failed, so the phase has no verdict. Never read as a pass."""


@dataclass(frozen=True)
class Verdict:
    token: str
    detail: str = ""

    @property
    def line(self) -> str:
        return f"{self.token}: {self.detail}" if self.detail else self.token


@dataclass(frozen=True)
class FullSuiteLabel:
    """``ci.full_suite_label`` for one wait (issue #1703). An empty name: every push already runs the full suite."""

    name: str = ""
    # False (`/pr`): never add the label, judge what the push ran. The full suite is due once, at integration.
    request: bool = True
    grace: float = 120.0  # ci.no_checks_grace_period


# One poll's verdict, or None and what is still pending.
_Judgement = tuple[Verdict | None, str]
_PollJudge = Callable[[list[CICheck], list[str]], _Judgement]


def exit_code(command: str, token: str) -> int:
    return VERDICTS[command][token]


def bucket(check: CICheck) -> str:
    """gh's bucket for a check: pass, skipping, pending, cancel or fail (any other conclusion)."""
    if not check.is_completed or check.conclusion is None:
        return "pending"
    if check.conclusion in (CheckConclusion.SUCCESS, CheckConclusion.NEUTRAL):
        return "pass"
    if check.conclusion == CheckConclusion.SKIPPED:
        return "skipping"
    if check.conclusion == CheckConclusion.CANCELLED:
        return "cancel"
    return "fail"


async def _gh(*args: str, env: dict[str, str] | None, cwd: Path | None = None) -> tuple[bool, str, str]:
    try:
        result = await run("gh", *args, env=env, cwd=cwd)
    except OSError as exc:
        raise PhaseError(f"Unable to start gh: {exc}") from exc
    return result.success, result.stdout, result.stderr


def _json_documents(text: str) -> list[object]:
    """Every JSON document in *text*: `gh api --paginate` prints one array per page, back to back."""
    decoder = json.JSONDecoder()
    docs: list[object] = []
    pos = 0
    text = text.strip()
    while pos < len(text):
        doc, end = decoder.raw_decode(text, pos)
        docs.append(doc)
        pos = end
        while pos < len(text) and text[pos].isspace():
            pos += 1
    return docs


async def read_branch_rules(repo: str, base: str, *, env: dict[str, str] | None) -> list[dict]:
    """Every rule the rulesets apply to *base* (all pages). A plan without rulesets has none."""
    ok, out, err = await _gh("api", "--paginate", f"repos/{repo}/rules/branches/{base}?per_page=100", env=env)
    if not ok:
        if _NO_RULESETS_PLAN in out + err:
            return []
        raise PhaseError(f"Unable to read the rulesets of {base}: {err.strip() or out.strip()}")
    try:
        pages = _json_documents(out)
    except json.JSONDecodeError:
        raise PhaseError(f"Unable to parse the rulesets of {base}") from None
    if not pages or any(not isinstance(page, list) for page in pages):
        raise PhaseError(f"Unable to parse the rulesets of {base}: not a rule list")
    return [rule for page in pages for rule in page if isinstance(rule, dict)]


def required_check_names(rules: list[dict]) -> list[str]:
    names = {
        str(check.get("context", ""))
        for rule in rules
        if rule.get("type") == "required_status_checks"
        for check in (rule.get("parameters") or {}).get("required_status_checks") or []
    }
    return sorted(name for name in names if name)


def strict_policy(rules: list[dict]) -> bool:
    return any(
        rule.get("type") == "required_status_checks"
        and bool((rule.get("parameters") or {}).get("strict_required_status_checks_policy"))
        for rule in rules
    )


async def classic_strict_policy(repo: str, base: str, *, env: dict[str, str] | None) -> bool:
    """Whether classic branch protection (not a ruleset) requires *base* to be up to date. Unprotected: False."""
    ok, out, err = await _gh("api", f"repos/{repo}/branches/{base}/protection/required_status_checks", env=env)
    if ok:
        try:
            data = json.loads(out)
        except json.JSONDecodeError:
            raise PhaseError(f"Unable to parse the branch protection of {base}") from None
        # A 200 that is not a protection object says nothing about the policy: never read it as "not strict".
        if not isinstance(data, dict) or not isinstance(data.get("strict"), bool):
            raise PhaseError(f"Unexpected branch protection response for {base}")
        return data["strict"]
    text = out + err
    # 404: no classic protection, or no required status checks on it. Anything else is an unreadable policy.
    if "HTTP 404" in text or "Branch not protected" in text or "not enabled" in text:
        return False
    raise PhaseError(f"Unable to read the branch protection of {base}: {err.strip() or out.strip()}")


async def pr_view(pr: int, fields: str, *, repo: str, env: dict[str, str] | None) -> dict:
    ok, out, err = await _gh("pr", "view", str(pr), "--repo", repo, "--json", fields, env=env)
    if not ok:
        raise PhaseError(f"Unable to read PR #{pr}: {err.strip() or 'no error output'}")
    try:
        data = json.loads(out)
    except json.JSONDecodeError:
        raise PhaseError(f"Unable to parse PR #{pr}") from None
    if not isinstance(data, dict):
        raise PhaseError(f"Unable to parse PR #{pr}")
    return data


async def _gh_required_names(pr: int, *, repo: str, env: dict[str, str] | None) -> list[str]:
    """The names `gh pr checks --required` reports (rulesets or classic protection), [] when it reports none."""
    _, out, err = await _gh("pr", "checks", str(pr), "--repo", repo, "--required", "--json", "name", env=env)
    try:
        rows = json.loads(out) if out.strip() else None
    except json.JSONDecodeError:
        rows = None
    # gh exits non-zero while a check is pending or failing and still prints the rows.
    if isinstance(rows, list):
        return sorted({str(row.get("name", "")) for row in rows if isinstance(row, dict)})
    if any(marker in err for marker in _NO_REQUIRED):
        return []
    raise PhaseError(f"Unable to read the required checks of PR #{pr}: {err.strip() or 'no error output'}")


def _carries(data: dict, label: str) -> bool:
    """Whether a `pr view --json labels` answer holds *label* (GitHub compares label names without case)."""
    return label.casefold() in {str(row.get("name", "")).casefold() for row in data.get("labels") or []}


async def _add_label(pr: int, label: str, *, repo: str, env: dict[str, str] | None) -> None:
    # The project's own credentials: GitHub starts no workflow for a label a workflow token added.
    endpoint = f"repos/{repo}/issues/{pr}/labels"
    ok, _, err = await _gh("api", endpoint, "--method", "POST", "-f", f"labels[]={label}", env=env)
    if not ok:
        raise PhaseError(f"Unable to add the label {label} to PR #{pr}: {err.strip() or 'no error output'}")


async def _labeled_at(pr: int, label: str, *, repo: str, env: dict[str, str] | None) -> str:
    """When *label* last went on the PR (ISO time on GitHub's clock), or "" while the events do not show it on."""
    ok, out, err = await _gh("api", f"repos/{repo}/issues/{pr}/events?per_page=100", "--paginate", env=env)
    if not ok:
        raise PhaseError(f"Unable to read the label events of PR #{pr}: {err.strip() or 'no error output'}")
    changes = [
        event
        for page in _json_documents(out)
        if isinstance(page, list)
        for event in page
        if event.get("event") in ("labeled", "unlabeled")
        and str((event.get("label") or {}).get("name", "")).casefold() == label.casefold()
    ]
    # The last change is a removal while GitHub does not list the new event yet: an earlier time would let a run
    # from before the label through.
    return str(changes[-1].get("created_at", "")) if changes and changes[-1]["event"] == "labeled" else ""


@dataclass(frozen=True)
class _HeadRun:
    workflow: str
    created_at: str  # ISO time on GitHub's clock
    status: str  # "completed", or any of GitHub's names for a run that is not


async def _head_runs(sha: str, *, repo: str, env: dict[str, str] | None) -> dict[str, _HeadRun]:
    """The workflow runs of *sha*, by run id."""
    fields = "databaseId,workflowDatabaseId,createdAt,status"
    args = ("run", "list", "--repo", repo, "--commit", sha, "--limit", "100", "--json", fields)
    ok, out, err = await _gh(*args, env=env)
    try:
        rows = json.loads(out) if ok else None
    except json.JSONDecodeError:
        rows = None
    if not isinstance(rows, list):
        raise PhaseError(f"Unable to list the workflow runs of {sha}: {err.strip() or 'unexpected output'}")
    return {
        str(row.get("databaseId", "")): _HeadRun(
            str(row.get("workflowDatabaseId", "")), str(row.get("createdAt", "")), str(row.get("status", ""))
        )
        for row in rows
    }


async def _changed_files(pr: int, *, repo: str, env: dict[str, str] | None) -> list[str]:
    """Every path the PR changes, a renamed file's old one included."""
    ok, out, err = await _gh("api", f"repos/{repo}/pulls/{pr}/files?per_page=100", "--paginate", env=env)
    try:
        pages = _json_documents(out) if ok else []
    except json.JSONDecodeError:
        pages = []
    if not pages or any(not isinstance(page, list) for page in pages):
        raise PhaseError(f"Unable to list the changed files of PR #{pr}: {err.strip() or 'unexpected output'}")
    rows = [row for page in pages for row in page]
    if len(rows) >= _MAX_LISTED_FILES:
        raise PhaseError(f"PR #{pr} changes more files than GitHub lists ({_MAX_LISTED_FILES})")
    return [str(row[key]) for row in rows for key in ("filename", "previous_filename") if row.get(key)]


async def _base_workflows(base: str, *, repo: str, env: dict[str, str] | None) -> dict[str, str]:
    """The text of each workflow file on *base*, by name: a PR's own copy must not say whether its suite is due."""
    owner, _, name = repo.partition("/")
    # The full ref: git reads a short name as the tag when a tag and the branch share it.
    tree_at = f"refs/heads/{base}:.github/workflows"
    fields = {"query": _WORKFLOWS_QUERY, "owner": owner, "name": name, "tree": tree_at}
    args = [arg for key, value in fields.items() for arg in ("-f", f"{key}={value}")]
    ok, out, err = await _gh("api", "graphql", *args, env=env)
    try:
        tree = json.loads(out)["data"]["repository"]["object"] if ok else None
        entries = tree["entries"] if tree else []
    except (ValueError, KeyError, TypeError):
        ok, entries = False, []
    if not ok:
        raise PhaseError(f"Unable to read the workflows of {base}: {err.strip() or 'unexpected output'}")
    return {
        entry["name"]: (entry.get("object") or {}).get("text") or ""
        for entry in entries
        if entry["name"].endswith((".yml", ".yaml"))
    }


def _run_of(check: CICheck, repo: str) -> str:
    """The id of the workflow run *check* links to, or "" for another service's check."""
    match = re.search(rf"/{re.escape(repo)}/(?:actions/)?runs/(\d+)", check.details_url, re.IGNORECASE)
    return match.group(1) if match else ""


@dataclass
class _LabeledRun:
    """The run ``ci.full_suite_label`` starts, as the only proof of the full suite on the PR's head."""

    pr: int
    label: str
    repo: str
    env: dict[str, str] | None
    base: str
    labeled_at: str = ""
    runs: dict[str, _HeadRun] | None = None
    none_due: bool = False  # `owed` found that path filters skip every changed file

    async def snapshot(self, sha: str) -> None:
        """Read the label time and the runs of *sha*. Call it before reading the checks.

        A run that is ``completed`` here has registered every job by the time the checks are read; the other
        order can miss a job that registers and fails in between, and pass on the jobs before it.
        """
        self.runs = None
        self.labeled_at = self.labeled_at or await _labeled_at(self.pr, self.label, repo=self.repo, env=self.env)
        if self.labeled_at:
            self.runs = await _head_runs(sha, repo=self.repo, env=self.env)

    def deciding(self, checks: list[CICheck], names: list[str]) -> tuple[list[CICheck], list[str]] | None:
        """The checks that count and the names that decide, or None while the snapshot shows no run after the label.

        Both dates come from GitHub, so a later call reaches the same answer: a run from before the label never
        counts, however often the wait is repeated. A deciding check of a workflow that ignores the label therefore
        reads as not registered, whatever its earlier result was.
        """
        runs = self.runs
        if runs is None:
            return None
        started = {run for run, info in runs.items() if info.created_at >= self.labeled_at}
        if not started:
            return None
        counted = [check for check in checks if self._counts(check, runs)]
        suite, owed = self._suite(counted, names, runs, started)
        if names:
            return counted, sorted({*names, *suite, *owed})
        # Every check decides: one whose workflow did not start again is owed, not dropped with its result.
        rerun = {runs[run].workflow for run in started}
        owed |= {check.name for check in checks if check not in counted and self._workflow(check, runs) not in rerun}
        return counted, sorted(owed | {check.name for check in counted}) if owed else []

    async def owed(self) -> str | None:
        """Why the label should have started a run, or None when path filters keep every workflow from starting.

        Call it once `deciding` found no run. Any run on the head leaves one owed: its files do start workflows.
        """
        if self.runs is None:
            return "GitHub does not show when the label went on"
        if self.runs:
            return "the head has an earlier run"
        if self.none_due:
            return None
        files = await _changed_files(self.pr, repo=self.repo, env=self.env)
        reason = owed_run(files, await _base_workflows(self.base, repo=self.repo, env=self.env), self.base)
        self.none_due = reason is None
        return reason

    def _suite(
        self, counted: list[CICheck], names: list[str], runs: dict[str, _HeadRun], started: set[str]
    ) -> tuple[set[str], set[str]]:
        """The checks that decide beside the required *names*, and the started runs that still owe a check.

        Nothing says which started workflow is the full suite, so one that reports no required check decides in full.
        """
        suite: set[str] = set()
        owed: set[str] = set()
        for run_id in started:
            info = runs[run_id]
            own = [check for check in counted if self._run_of(check) == run_id]
            reported = {check.name for check in counted if self._workflow(check, runs) == info.workflow}
            if reported.isdisjoint(names):
                suite |= reported
            elif own:
                continue
            # A job registers only once the jobs it needs are done, so a run can be going with no check pending. A
            # completed run without a check never started (awaiting approval, invalid workflow): that is no pass.
            unfinished = info.status != "completed" or not reported
            if unfinished and not any(bucket(check) == "pending" for check in own):
                owed.add(f"workflow run {run_id} ({info.status or 'status unknown'})")
        return suite, owed

    def _workflow(self, check: CICheck, runs: dict[str, _HeadRun]) -> str:
        run = runs.get(self._run_of(check))
        return run.workflow if run else ""

    def _counts(self, check: CICheck, runs: dict[str, _HeadRun]) -> bool:
        run = self._run_of(check)
        if not run:
            return True  # another service's check: no workflow run can replace it
        # A check a following workflow posts (a coverage scan) links to no run of the head: its own start counts.
        return (runs[run].created_at if run in runs else check.started_at) >= self.labeled_at

    def _run_of(self, check: CICheck) -> str:
        return _run_of(check, self.repo)


@dataclass(frozen=True)
class _LabeledJudge:
    """Judge each poll by the labelled run, which has *grace* seconds from *since* to start.

    When path filters keep it from starting, the checks decide as on a project without the label.
    """

    run: _LabeledRun
    grace: float
    since: float
    clock: Callable[[], float]
    emit: Callable[[str], None]

    async def snapshot(self, sha: str) -> None:
        await self.run.snapshot(sha)

    async def judge(self, sha: str, checks: list[CICheck], names: list[str]) -> _Judgement:
        found = self.run.deciding(checks, names)
        if found is not None:
            return _judge(*found, self.emit)
        label = self.run.label
        if self.clock() - self.since < self.grace:
            return None, f"no workflow run has followed the label {label} yet"
        first = not self.run.none_due
        if owed := await self.run.owed():
            # Phase 4 of /integrate-pr stops on NO CI TRIGGERED only after a `missing` line.
            self.emit(f"missing\ta workflow run started by the label {label}")
            return Verdict(NO_CI_TRIGGERED, f"no workflow run for head {sha} followed the label {label}: {owed}"), ""
        if first:
            self.emit(f"path filters skip every changed file, so the label {label} starts no workflow run")
        judgement = _judge(checks, names, self.emit)
        return judgement if checks else (_never_ran(sha), "")


def _never_ran(sha: str) -> Verdict:
    return Verdict(NO_CI_TRIGGERED, f"no check and no workflow run for head {sha}")


@dataclass
class _PushJudge:
    """Judge a push before the label is on: a required check may belong to the full suite and never register.

    Every job in the workflow run of a required check decides, since the one that stands in for the full suite has a
    name no ruleset requires (#1746). A pass must hold for *grace* seconds, since a scan can register after the
    checks it follows. When no required check has registered *grace* seconds into the wait, every check decides.
    """

    label: str
    grace: float
    since: float
    clock: Callable[[], float]
    emit: Callable[[str], None]
    repo: str
    env: dict[str, str] | None
    unfinished: set[str] = field(default_factory=set)  # the head's runs that can still register a job
    held: tuple[list[str], float] | None = None  # the required checks registered when the pass began, and when

    async def snapshot(self, sha: str) -> None:
        """Read the head's runs. Call it before reading the checks, as for `_LabeledRun.snapshot`."""
        runs = await _head_runs(sha, repo=self.repo, env=self.env)
        self.unfinished = {run for run, info in runs.items() if info.status != "completed"}

    async def judge(self, sha: str, checks: list[CICheck], names: list[str]) -> _Judgement:
        registered = {check.name for check in checks}
        present = [name for name in names if name in registered]
        waiting = [name for name in names if name not in registered]
        unregistered = f"not registered before the label {self.label} is on: {', '.join(waiting)}"
        runs = {_run_of(check, self.repo) for check in checks if check.name in present} - {""}
        own = [check for check in checks if _run_of(check, self.repo) in runs]
        beside = {check.name for check in own} - set(present)
        # A job of another run can share a name with one beside a required check: only the latter decides.
        counted = [check for check in checks if check.name not in beside or check in own]
        verdict, detail = _judge(counted, sorted({*present, *beside}), self.emit)
        if verdict is not None and verdict.token == "CI PASSED" and (going := sorted(runs & self.unfinished)):
            # A job registers only once the jobs it needs are done, so a run can be going with no check pending.
            verdict, detail = None, f"{verdict.detail}; not completed: workflow run {', '.join(going)}"
        if verdict is None or verdict.token != "CI PASSED":
            self.held = None
        elif self.held is None or self.held[0] != present:
            self.held = (present, self.clock())
        if names and not present and self.clock() - self.since < self.grace:
            return None, unregistered
        if verdict is None or self.held is None or not waiting:
            return verdict, detail
        if self.clock() - self.held[1] < self.grace:
            return None, unregistered
        return Verdict("CI PASSED", f"{verdict.detail}; {unregistered}"), detail


async def wait_ci(
    pr: int,
    *,
    repo: str,
    env: dict[str, str] | None,
    github_user: str = "",
    full_suite: FullSuiteLabel = FullSuiteLabel(),
    emit: Callable[[str], None] = print,
    budget: float = WAIT_CI_BUDGET_SECONDS,
    interval: float = WAIT_CI_INTERVAL_SECONDS,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> Verdict:
    """Poll the checks of the PR's head SHA until they decide, or until *budget* seconds are nearly used.

    Every required check name of the base branch must register with bucket pass or skipping. The names
    `gh pr checks --required` reports join the deciding set only when the rulesets name at least one check
    (#1321 as corrected by #1434); otherwise every check decides.

    With a *full_suite* label, a PR without it gets it and only what ran since then decides (issue #1703), unless
    path filters keep the label from starting anything (issue #1792).
    """
    state: dict[str, str] = {}
    try:
        # A lookup that starts near the deadline must not overrun it: bound the whole wait, setup included.
        return await asyncio.wait_for(
            _poll_ci(pr, state, repo, env, github_user, full_suite, emit, budget, interval, clock, sleep),
            timeout=budget,
        )
    except TimeoutError:
        head = state.get("sha", "")
        return Verdict("CI PENDING", f"the {budget:.0f} s wait ran out during a lookup; head {head or 'unresolved'}")


async def _poll_ci(
    pr: int,
    state: dict[str, str],
    repo: str,
    env: dict[str, str] | None,
    github_user: str,
    full_suite: FullSuiteLabel,
    emit: Callable[[str], None],
    budget: float,
    interval: float,
    clock: Callable[[], float],
    sleep: Callable[[float], Awaitable[None]],
) -> Verdict:
    deadline = clock() + budget
    sha, base, labeled = await _wait_target(pr, full_suite.name, repo=repo, env=env)
    state["sha"] = sha
    ruleset_names = required_check_names(await read_branch_rules(repo, base, env=env))
    judge = await _judge_for(pr, sha, base, full_suite, labeled, emit, clock, repo=repo, env=env)
    label_decides = isinstance(judge, _LabeledJudge)
    no_ci_polls = 0
    while True:
        if isinstance(judge, _LabeledJudge | _PushJudge):
            await judge.snapshot(sha)
        checks = await _read_checks(sha, repo=repo, github_user=github_user)
        decide = await _deciding_names(pr, ruleset_names, repo=repo, env=env)
        if decide and (moved := await _moved_head(pr, sha, repo=repo, env=env)):
            # `gh pr checks --required` reads the PR's current head: names from another head must not decide this one.
            return Verdict("CI PENDING", f"the PR head moved from {sha} to {moved} during the wait; run it again")
        verdict, pending_detail = await _judge_poll(judge, sha, checks, decide)
        if verdict is not None:
            return verdict
        # A head without any run is what the label's grace period waits out: only that may call it NO CI TRIGGERED.
        if not label_decides:
            no_ci_polls = await _next_no_ci_polls(
                checks, sha, no_ci_polls, repo=repo, github_user=github_user, emit=emit
            )
            if no_ci_polls >= NO_CI_POLLS:
                return _never_ran(sha)
        if clock() + interval >= deadline:
            return _undecided(bool(checks) or label_decides, pending_detail)
        await sleep(interval)


async def _wait_target(pr: int, label: str, *, repo: str, env: dict[str, str] | None) -> tuple[str, str, bool]:
    """The PR's head SHA and base branch, and whether it carries *label* (read only when one is configured)."""
    fields = "headRefOid,baseRefName,labels" if label else "headRefOid,baseRefName"
    data = await pr_view(pr, fields, repo=repo, env=env)
    sha, base = str(data.get("headRefOid", "")), str(data.get("baseRefName", ""))
    if not sha or not base:
        raise PhaseError(f"Unable to resolve the head and base of PR #{pr}")
    return sha, base, _carries(data, label)


def _undecided(expected: bool, pending_detail: str) -> Verdict:
    """The verdict when the budget ends first. *expected*: a check registered, or the label's run is still due."""
    if expected:
        return Verdict("CI PENDING", pending_detail)
    return Verdict("NO CHECKS", "none reported on the PR head, though a workflow run exists or was unreadable")


async def _judge_poll(
    judge: _PollJudge | _LabeledJudge | _PushJudge, sha: str, checks: list[CICheck], names: list[str]
) -> _Judgement:
    if isinstance(judge, _LabeledJudge | _PushJudge):
        verdict, detail = await judge.judge(sha, checks, names)
    else:
        verdict, detail = judge(checks, names)
    if verdict is not None and verdict.token == "CI PASSED":
        # A pass names the head it checked, so a push that lands during a later step cannot ride on it.
        verdict = Verdict(verdict.token, f"{verdict.detail} (head {sha})")
    return verdict, detail


async def _judge_for(
    pr: int,
    sha: str,
    base: str,
    full_suite: FullSuiteLabel,
    labeled: bool,
    emit: Callable[[str], None],
    clock: Callable[[], float],
    *,
    repo: str,
    env: dict[str, str] | None,
) -> _PollJudge | _LabeledJudge | _PushJudge:
    """How each poll is judged: as the checks stand, by the labelled run, or by what the push ran (`/pr`)."""
    label, grace = full_suite.name, full_suite.grace
    if not label:
        return partial(_judge, emit=emit)
    if not labeled and not full_suite.request:
        return _PushJudge(label, grace, since=clock(), clock=clock, emit=emit, repo=repo, env=env)
    if not labeled:
        await _add_label(pr, label, repo=repo, env=env)
        emit(f"added the label {label} to PR #{pr}: only the run it starts on head {sha} decides")
    return _LabeledJudge(_LabeledRun(pr, label, repo, env, base), grace, since=clock(), clock=clock, emit=emit)


async def _moved_head(pr: int, sha: str, *, repo: str, env: dict[str, str] | None) -> str:
    """The PR's current head when it is no longer *sha*, else an empty string."""
    head = str((await pr_view(pr, "headRefOid", repo=repo, env=env)).get("headRefOid", ""))
    return head if head and head != sha else ""


async def _read_checks(sha: str, *, repo: str, github_user: str) -> list[CICheck]:
    try:
        checks = await get_ci_checks_for_sha(sha, repo=repo, github_user=github_user)
    except UnknownCommitError:
        raise PhaseError(f"GitHub does not know the head commit {sha}") from None
    if checks is None:
        raise PhaseError(f"Unable to read the checks of {sha}")
    return checks


async def _deciding_names(pr: int, ruleset_names: list[str], *, repo: str, env: dict[str, str] | None) -> list[str]:
    """Without ruleset names, `--required` rows alone would let an unregistered check through: all decide ([])."""
    if not ruleset_names:
        return []
    return sorted(set(ruleset_names) | set(await _gh_required_names(pr, repo=repo, env=env)))


async def _next_no_ci_polls(
    checks: list[CICheck], sha: str, polls: int, *, repo: str, github_user: str, emit: Callable[[str], None]
) -> int:
    """The count of consecutive polls with no check and no workflow run for *sha*."""
    if checks:
        return 0
    runs = await sha_has_workflow_runs(sha, repo=repo, github_user=github_user)
    if runs is None:
        emit("Unable to list the workflow runs for the PR head")
    return polls + 1 if runs is False else 0


def _judge(checks: list[CICheck], decide: list[str], emit: Callable[[str], None]) -> _Judgement:
    """The verdict for one poll, or None and the pending detail when the checks have not decided yet."""
    for check in checks:
        emit(f"{bucket(check)}\t{check.name}\t{check.details_url}")
    deciding = [c for c in checks if c.name in decide] if decide else checks
    missing = sorted(set(decide) - {c.name for c in checks})
    for name in missing:
        emit(f"missing\t{name}")
    noun = "required checks" if decide else "checks"
    buckets = [bucket(c) for c in deciding]
    pending, failed, canceled = buckets.count("pending"), buckets.count("fail"), buckets.count("cancel")
    total = len(deciding)
    detail = f"{pending} of {total} {noun} still pending"
    if missing:
        detail += f"; {len(missing)} required not registered: {', '.join(missing)}"
    if total and not pending:
        if failed:
            return Verdict("CI FAILED", f"{failed} of {total} {noun} did not pass"), detail
        if canceled:
            return Verdict("CI CANCELED", f"{canceled} of {total} {noun} canceled"), detail
        if not missing:
            return Verdict("CI PASSED", f"all {total} {noun} passed or were skipped"), detail
    return None, detail


async def failed_checks(pr: int, *, repo: str, env: dict[str, str] | None, github_user: str = "") -> list[CICheck]:
    data = await pr_view(pr, "headRefOid", repo=repo, env=env)
    checks = await get_ci_checks_for_sha(str(data.get("headRefOid", "")), repo=repo, github_user=github_user)
    if checks is None:
        raise PhaseError(f"Unable to read the checks of PR #{pr}")
    return [c for c in checks if bucket(c) in ("fail", "cancel")]


async def mergeability(
    pr: int,
    *,
    repo: str,
    env: dict[str, str] | None,
    retries: int = MERGEABILITY_RETRIES,
    retry_seconds: float = MERGEABILITY_RETRY_SECONDS,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> Verdict:
    """Whether the PR can merge as it stands. BEHIND needs an update only under a strict status-check policy."""
    for attempt in range(retries + 1):
        data = await pr_view(pr, "state,mergeable,mergeStateStatus,baseRefName", repo=repo, env=env)
        state = str(data.get("state", ""))
        if state in ("MERGED", "CLOSED"):
            return Verdict(state)
        mergeable = str(data.get("mergeable", ""))
        if mergeable != "UNKNOWN":
            break
        if attempt < retries:
            await sleep(retry_seconds)
    else:
        raise PhaseError(f"GitHub still reports mergeable UNKNOWN for PR #{pr} after {retries} retries")
    if mergeable == "CONFLICTING":
        return Verdict("CONFLICTING", "the base branch moved and conflicts with this PR")
    if mergeable != "MERGEABLE":
        raise PhaseError(f"Unexpected mergeable value {mergeable!r} for PR #{pr}")
    if str(data.get("mergeStateStatus", "")) == "BEHIND":
        base = str(data.get("baseRefName", ""))
        if strict_policy(await read_branch_rules(repo, base, env=env)):
            return Verdict("UPDATE_REQUIRED", f"behind {base}, whose rulesets require an up-to-date branch")
        if await classic_strict_policy(repo, base, env=env):
            return Verdict("UPDATE_REQUIRED", f"behind {base}, whose branch protection requires an up-to-date branch")
        return Verdict("MERGEABLE", f"behind {base}, but no strict status-check policy requires an update")
    return Verdict("MERGEABLE")


# The states that set a reviewer's standing decision on GitHub; a COMMENTED review leaves the earlier one in force.
_DECISION_STATES = frozenset({"APPROVED", "CHANGES_REQUESTED", "DISMISSED"})
STALE_DISMISS_MESSAGE = (
    "Stale: requested on an earlier commit; no open finding at the head being integrated. Dismissed by /integrate-pr."
)


async def read_review_snapshot(repo: str, pr: int, **kwargs: object) -> ReviewSnapshot:
    """`sova.adapters.review_threads.read_review_snapshot`, imported only by the phase that reads reviews."""
    from sova.adapters.review_threads import read_review_snapshot as read

    return await read(repo, pr, **kwargs)  # type: ignore[arg-type]


async def dismiss_bot_reviews(repo: str, pr: int, **kwargs: object) -> DismissOutcome:
    """`sova.adapters.review_threads.dismiss_bot_reviews`, imported only by the phase that dismisses reviews."""
    from sova.adapters.review_threads import dismiss_bot_reviews as dismiss

    return await dismiss(repo, pr, **kwargs)  # type: ignore[arg-type]


# A person's review counts as a decision only with a ``TRUSTED_AUTHOR_ASSOCIATIONS`` relation to the repository, as
# GitHub's own ``reviewDecision`` counts only reviewers with write access: a drive-by request must not stall the merge.


def active_change_requests(reviews: list[dict]) -> list[dict]:
    """The CHANGES_REQUESTED reviews still in force: each reviewer's latest decision, when it requests changes.

    A bot's review always counts. A person's counts only with write-level standing (``author_association`` OWNER,
    MEMBER or COLLABORATOR), matching GitHub's ``reviewDecision``, so a non-collaborator cannot block the merge.
    """
    latest: dict[str, dict] = {}
    for review in sorted(reviews, key=lambda r: str(r.get("submitted_at") or "")):
        user = review.get("user") or {}
        login = str(user.get("login") or "").lower()
        if user.get("type") != "Bot" and str(review.get("author_association") or "") not in TRUSTED_AUTHOR_ASSOCIATIONS:
            continue
        if login and review.get("state") in _DECISION_STATES:
            latest[login] = review
    return [r for r in latest.values() if r.get("state") == "CHANGES_REQUESTED"]


def change_request_hold(review: dict, head: str, findings: list[ReviewFinding]) -> str | None:
    """Why a change request still blocks the merge, or None when it is a stale bot review /integrate-pr may dismiss.

    Stale means a bot made it on an earlier commit and that bot has no open finding at *head*, in this review or a
    later one. A person's review is never stale here, and neither is a bot's on the head itself: that one is
    current, whatever its threads say.
    """
    from sova.adapters.review_threads import dismissal_blockers

    login = str((review.get("user") or {}).get("login") or "unknown")
    if (review.get("user") or {}).get("type") != "Bot":
        return f"{login} (person): left to its author"
    if str(review.get("commit_id") or "") == head:
        return f"{login}: requested on the current head"
    open_refs = dismissal_blockers(review["id"], findings, set())
    bot = login.lower().removesuffix("[bot]")
    open_refs += [
        f.ref
        for f in findings
        if f.ref not in open_refs and f.author_is_bot and f.author.lower().removesuffix("[bot]") == bot
    ]
    if open_refs:
        return f"{login}: {len(open_refs)} open finding(s) ({', '.join(open_refs)})"
    return None


async def ci_hold(
    pr: int, head: str, *, repo: str, env: dict[str, str] | None, github_user: str, full_suite_label: str = ""
) -> str | None:
    """Why CI on *head* does not allow a dismissal, or None when it passed or never ran (no check, no workflow run).

    One read, judged as `wait-ci` judges a poll: the same deciding names, so a standalone call with any ``--head``
    cannot dismiss a review while that head's CI is pending, failing or missing a required check. With a
    *full_suite_label*, a head whose labelled suite has not run did not pass, unless path filters skip it.
    """
    data = await pr_view(pr, "baseRefName,labels" if full_suite_label else "baseRefName", repo=repo, env=env)
    if full_suite_label and not _carries(data, full_suite_label):
        return f"the full suite has not run on {head}: PR #{pr} does not carry the label {full_suite_label}"
    base = str(data.get("baseRefName", ""))
    ruleset_names = required_check_names(await read_branch_rules(repo, base, env=env))
    suite = _LabeledRun(pr, full_suite_label, repo, env, base)
    if full_suite_label:
        await suite.snapshot(head)
    checks = await _read_checks(head, repo=repo, github_user=github_user)
    decide = await _deciding_names(pr, ruleset_names, repo=repo, env=env)
    if full_suite_label:
        found = suite.deciding(checks, decide)
        if found is not None:
            checks, decide = found
        elif owed := await suite.owed():
            return f"no workflow run for {head} followed the label {full_suite_label}: {owed}"
    verdict, pending_detail = _judge(checks, decide, lambda _line: None)
    if verdict is not None:
        return None if verdict.token == "CI PASSED" else f"{verdict.token}: {verdict.detail}"
    if not checks and not decide and await sha_has_workflow_runs(head, repo=repo, github_user=github_user) is False:
        return None
    return f"CI on {head} has not passed: {pending_detail}"


async def change_requests(
    pr: int,
    *,
    head: str,
    repo: str,
    env: dict[str, str] | None,
    github_user: str | None = None,
    full_suite_label: str = "",
) -> Verdict:
    """Phase 4 after CI passed: is a change request still in force, and is each one a stale bot review?

    A stale bot review blocks the merge forever, since a bot that never re-reviews never clears it: dismiss those
    when nothing else blocks and CI on *head* passed (or never ran). Any review that still holds (a person's, a
    bot's on *head*, or one with an open finding) stops the merge and dismisses nothing. Only a complete read of
    the PR's feedback decides.
    """
    data = await pr_view(pr, "headRefOid", repo=repo, env=env)
    if str(data.get("headRefOid", "")) != head:
        return Verdict("HEAD_CHANGED", f"the head is {data.get('headRefOid')}, not the gated {head}")
    snapshot = await read_review_snapshot(repo, pr, github_user=github_user or None, head_sha=head)
    if not snapshot.complete:
        raise PhaseError(f"Unable to read the {snapshot.unreadable} of PR #{pr}")
    active = active_change_requests(snapshot.reviews)
    if not active:
        return Verdict("NO_CHANGE_REQUESTS")
    holds = [hold for review in active if (hold := change_request_hold(review, head, snapshot.findings))]
    if holds:
        return Verdict("CHANGES_REQUESTED", "; ".join(holds))
    if ci := await ci_hold(
        pr, head, repo=repo, env=env, github_user=github_user or "", full_suite_label=full_suite_label
    ):
        return Verdict("CI_NOT_PASSED", ci)
    ids = {int(review["id"]) for review in active}
    # Dismissal cannot be undone: re-read the head right before it, so a push during the reads above is caught.
    data = await pr_view(pr, "headRefOid", repo=repo, env=env)
    if str(data.get("headRefOid", "")) != head:
        return Verdict("HEAD_CHANGED", f"the head is {data.get('headRefOid')}, not the gated {head}")
    outcome = await dismiss_bot_reviews(
        repo,
        pr,
        reviews=active,
        findings=snapshot.findings,
        verified_refs=set(),
        ci_passing=True,
        authorized=ids.__contains__,
        github_user=github_user or None,
        message=STALE_DISMISS_MESSAGE,
    )
    if outcome.failed or outcome.kept or set(outcome.dismissed) != ids:
        kept = [str(k.get("review_id")) for k in outcome.kept]
        return Verdict("DISMISS_FAILED", f"failed {outcome.failed}, kept {kept}, dismissed {outcome.dismissed}")
    stale = ", ".join(f"{(r.get('user') or {}).get('login')} review {r['id']}" for r in active)
    return Verdict("STALE_DISMISSED", stale)


async def resolve_base(cwd: Path, *, env: dict[str, str] | None) -> str:
    """The current branch's PR base, or the repository default only when the branch has no PR."""
    ok, out, err = await _gh("pr", "view", "--json", "baseRefName", "--jq", ".baseRefName", env=env, cwd=cwd)
    if ok and out.strip():
        return out.strip()
    if not ok and "no pull requests found" in err:
        ok, out, err = await _gh(
            "repo", "view", "--json", "defaultBranchRef", "--jq", ".defaultBranchRef.name", env=env, cwd=cwd
        )
        if ok and out.strip():
            return out.strip()
    raise PhaseError(f"Unable to resolve the base branch: {err.strip() or 'empty answer'}")


# The branch ci.yml's main-red-alert job watches, and the exact title of the one issue it keeps open while that branch
# is red (main-red-alert.sh; tests/test_sova_pr_phases.py checks the two agree). It lists open issues by this label,
# never by --search, whose index lags behind a just-created issue.
RED_MAIN_BRANCH = "main"
RED_MAIN_ISSUE_TITLE = "main is red: CI failed on a push to main"
RED_MAIN_ISSUE_LABEL = "priority: critical"


async def red_main_issue(*, repo: str, env: dict[str, str] | None) -> int | None:
    """The open `main is red` alert issue's number, None when there is none; an unreadable list is an error."""
    ok, out, err = await _gh(
        "issue", "list", "--repo", repo, "--state", "open", "--label", RED_MAIN_ISSUE_LABEL,
        "--limit", "200", "--json", "number,title", env=env,
    )  # fmt: skip
    try:
        issues = json.loads(out) if ok else None
    except json.JSONDecodeError:
        issues = None
    if not isinstance(issues, list):
        raise PhaseError(f"Unable to check whether {RED_MAIN_BRANCH} is red: {err.strip() or 'unreadable issue list'}")
    for issue in issues:
        if isinstance(issue, dict) and issue.get("title") == RED_MAIN_ISSUE_TITLE:
            return int(issue["number"])
    return None


async def direct_merge_config(
    pr: int, cfg: IntegrationConfig, *, repo: str, env: dict[str, str] | None
) -> IntegrationConfig | Verdict:
    """*cfg* with ``auto`` resolved to the repository's one allowed method, for a direct (not queued) merge.

    A direct merge always names its method: `gh pr merge` prompts for one otherwise, which fails headless (#1709).
    Several allowed methods are MERGE_FAILED; unreadable ones a :class:`PhaseError`, never a guessed method.
    """
    if cfg.merge_method != "auto":
        return cfg
    choice = await resolve_merge_method(cfg, repo=repo, env=env)
    if choice.unreadable:
        raise PhaseError(f"Unable to merge PR #{pr}: {choice.refusal(repo)}")
    if not choice.method:
        return Verdict("MERGE_FAILED", choice.refusal(repo))
    return cfg.model_copy(update={"merge_method": choice.method})


async def merge(
    pr: int,
    *,
    match_head: str,
    subject: str,
    cfg: IntegrationConfig,
    use_queue: bool,
    repo: str,
    env: dict[str, str] | None,
    queue_marker_dir: Path,
    issue_number: str = "",
    allow_red_main: bool = False,
    title_checked: bool = True,
) -> Verdict:
    """Merge *pr* only at *match_head* with the configured method, or enqueue it (*use_queue*).

    Under ``auto`` a direct merge takes the repository's one allowed method; several allowed methods are
    MERGE_FAILED without a merge, and unreadable ones a :class:`PhaseError`, never a guessed method.

    A PR into a red main is held (MAIN_RED) while the main-red-alert issue is open (#1679): the ruleset is
    non-strict (#1188), so merging more onto a broken main only buries the break. *allow_red_main* is the person's
    override, for the PR that fixes main; an automatic run never passes it.

    *title_checked* is False when the caller skipped the squash title check because it could not resolve ``auto``.
    A squash that resolves here then is MERGE_FAILED rather than a merge with no checked subject: a lookup that
    failed once may succeed now, and the title was never judged.
    """
    data = await pr_view(pr, "headRefOid,baseRefName,headRefName", repo=repo, env=env)
    if str(data.get("headRefOid", "")) != match_head:
        return Verdict("HEAD_CHANGED", f"the head is {data.get('headRefOid')}, not the gated {match_head}")
    base, branch = str(data.get("baseRefName", "")), str(data.get("headRefName", ""))
    if base == RED_MAIN_BRANCH and not allow_red_main:
        alert = await red_main_issue(repo=repo, env=env)
        if alert is not None:
            return Verdict(
                "MAIN_RED",
                f"{base} is red (issue #{alert}): integration holds until that issue is closed once {base} is green; "
                "merge the fix itself with --allow-red-main",
            )
    if not use_queue:
        resolved = await direct_merge_config(pr, cfg, repo=repo, env=env)
        if isinstance(resolved, Verdict):
            return resolved
        cfg = resolved
        if not title_checked and cfg.merge_method == "squash":
            return Verdict(
                "MERGE_FAILED",
                f"the squash title of PR #{pr} was not checked (the merge method could not be resolved earlier): "
                "re-run the merge",
            )
    args = _build_merge_args(pr, repo=repo, cfg=cfg, use_queue=use_queue, subject=subject)
    # The queue request is bound to the gated head too: it fails when the head moved since the gate ran.
    args += ["--match-head-commit", match_head]
    result = await run(*args, env=env)
    if not result.success:
        text = result.stderr.strip() or result.stdout.strip() or "no error output"
        reason, lowered = text.splitlines()[0], text.lower()
        if "base branch policy prohibits the merge" in lowered:
            return Verdict("POLICY_BLOCKED", reason)
        if "head branch was modified" in lowered or "expected head" in lowered:
            return Verdict("HEAD_CHANGED", reason)
        return Verdict("MERGE_FAILED", reason)
    if use_queue:
        marker = {"pr_number": pr, "repo": repo, "issue_number": issue_number, "branch_name": branch}
        marker_path = queue_marker_dir / f"merge-queue-{pr}.json"
        try:
            queue_marker_dir.mkdir(parents=True, exist_ok=True)
            marker_path.write_text(json.dumps(marker), encoding="utf-8")
        except OSError as exc:
            # GitHub already accepted the enqueue: say so, and never advise repeating the merge request blindly.
            return Verdict(
                "ENQUEUED",
                f"PR #{pr} is in the merge queue of {base}, but the marker {marker_path} could not be written "
                f"({exc}); do NOT run the merge again: check the queue, and run `sova pr post-merge {pr}` "
                "once the PR has merged",
            )
        return Verdict("ENQUEUED", f"PR #{pr} is in the merge queue of {base}")
    return Verdict("MERGED", f"PR #{pr} merged at {match_head}")


# /pr step 9: AI attribution, the configured identity on every commit, and no double dash used as punctuation.
_ATTRIBUTION_RE = re.compile(r"^co-authored-by:|generated with claude|noreply@anthropic\.com|^claude <", re.I | re.M)
_DOUBLE_DASH = " " + "-" * 2 + " "  # spelled out: the literal is what the rule flags
_DOUBLE_DASH_EOL_RE = re.compile(" " + "-" * 2 + r"\s*$")  # the marker also matches at the end of a line
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_CODE_SPAN_RE = re.compile(r"``(?:[^`]|`[^`])*``|`[^`]*`")


async def _git(cwd: Path, *args: str) -> str:
    result = await run("git", *args, cwd=cwd)
    if not result.success:
        raise PhaseError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout


def _prose_lines(text: str) -> list[tuple[int, str]]:
    """Numbered lines outside fenced blocks, with code spans removed (the no-double-dash rule's view)."""
    lines: list[tuple[int, str]] = []
    fence = ""  # the opening delimiter while inside a fenced block
    for number, line in enumerate(text.splitlines(), start=1):
        match = _FENCE_RE.match(line)
        if fence:
            # Only a delimiter of the same character, at least as long, and with nothing after it closes the fence.
            closes = match and match.group(1)[0] == fence[0] and len(match.group(1)) >= len(fence)
            if closes and not line.strip().strip(fence[0]):
                fence = ""
            continue
        if match:
            fence = match.group(1)
            continue
        lines.append((number, _CODE_SPAN_RE.sub("", line)))
    return lines


def _double_dash_lines(text: str) -> list[tuple[int, str]]:
    return [
        (number, line)
        for number, line in _prose_lines(text)
        if _DOUBLE_DASH in line or _DOUBLE_DASH_EOL_RE.search(line)
    ]


async def check_text(cwd: Path, base: str, body: str, *, issue: str = "") -> list[str]:
    """Every step 9 hit in the branch's commits (``origin/<base>..HEAD``) and the PR body, one line each."""
    span = f"origin/{base}..HEAD"
    hits: list[str] = []
    email = (await _git(cwd, "config", "user.email")).strip()
    for record in (await _git(cwd, "log", span, "--format=%h%x1f%an <%ae>%n%cn <%ce>%n%B%x1e")).split("\x1e"):
        if not record.strip():
            continue
        sha, _, text = record.strip().partition("\x1f")
        hits += [f"attribution in commit {sha}: {m.group(0)}" for m in _ATTRIBUTION_RE.finditer(text)]
        message = text.split("\n", 2)[2] if text.count("\n") >= 2 else ""
        hits += [f"double dash in commit {sha}: {line.strip()}" for _, line in _double_dash_lines(message)]
    for address in sorted(set((await _git(cwd, "log", span, "--format=%ae%n%ce")).split())):
        if address != email:
            hits.append(f"identity: {address} is not the configured user.email {email}")
    hits += [f"attribution in the PR body: {m.group(0)}" for m in _ATTRIBUTION_RE.finditer(body)]
    hits += [f"double dash in the PR body, line {n}: {line.strip()}" for n, line in _double_dash_lines(body)]
    stray = stray_closing_links(body, issue)
    if stray:
        target = f"not only #{issue.lstrip('#')}" if issue else "but no issue was given"
        hits.append(f"the PR body would close {', '.join('#' + n for n in stray)}, {target}")
    return hits


def stray_closing_links(body: str, issue: str) -> list[str]:
    """Issues a closing keyword in *body* names other than *issue* (#1354): a quoted `Closes #12` still closes."""
    return [n for n in parse_issue_links(body).closes if n != issue.lstrip("#")]


def _normalized_body(body: str) -> str:
    return body.replace("\r\n", "\n").strip()


async def set_body(pr: int, body_file: Path, *, repo: str, env: dict[str, str] | None, github_user: str) -> Verdict:
    """Write *body_file* as PR *pr*'s body, then read it back (#1724).

    Refuses before any write when the file is missing, unreadable, empty or holds a NUL character (no process
    argument can carry one), or when the new body drops a closing reference the current body has, in any repository.
    An unreadable current body raises :class:`PhaseError`, never reads as "": an empty current body would disable the
    closing check, the hole PR #1715 lost its issue link through.
    """
    body = read_text_or_none(body_file)
    if body is None:
        return Verdict("BODY_FILE_INVALID", f"{body_file} is missing or not readable UTF-8 text")
    if not body.strip():
        return Verdict("BODY_FILE_INVALID", f"{body_file} is empty")
    if "\0" in body:
        return Verdict("BODY_FILE_INVALID", f"{body_file} contains a NUL character")
    current = str((await pr_view(pr, "body", repo=repo, env=env)).get("body") or "")
    dropped = sorted(closing_issue_refs(current, repo=repo) - closing_issue_refs(body, repo=repo))
    if dropped:
        own = repo.lower()
        refs = ", ".join(f"#{number}" if name == own else f"{name}#{number}" for name, number in dropped)
        return Verdict("CLOSING_LINK_DROPPED", f"the new body no longer closes {refs}: nothing written")
    try:
        await update_pr_body(pr, body=body, repo=repo, github_user=github_user)
    except (RuntimeError, OSError) as exc:  # OSError: gh did not start, e.g. the body exceeds the argument limit
        return Verdict("WRITE_FAILED", " ".join(str(exc).split()))
    try:
        written = str((await pr_view(pr, "body", repo=repo, env=env)).get("body") or "")
    except PhaseError as exc:
        return Verdict("READBACK_FAILED", " ".join(str(exc).split()))
    if _normalized_body(written) != _normalized_body(body):
        return Verdict("READBACK_MISMATCH", f"PR #{pr}'s body differs from {body_file} after the write")
    return Verdict("BODY_SET", f"PR #{pr}'s body matches {body_file}")
