"""Which checks the base branch of a PR requires, and whether a commit has what they ask for.

The one implementation of that rule, for ``sova pr wait-ci`` (:mod:`sova.git.pr_phases`) and the CI state of an
address-review round (:mod:`sova.git.head_ci`). A failed lookup raises :class:`PhaseError`: it never reads as a
branch that requires nothing.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from sova.config.models import CIConfig
from sova.git.pr import CheckConclusion, CICheck, actions_unavailable
from sova.utils.gh import resolve_gh_env
from sova.utils.shell import ShellResult, run

if TYPE_CHECKING:
    from sova.git.pr_phases import LabeledRun

# gh's answer for the rulesets endpoint on a plan that has none: no ruleset can require anything there.
_NO_RULESETS_PLAN = "Upgrade to GitHub Pro"
_NO_REQUIRED = ("no required checks reported", "no checks reported")

# The one verdict token that lets a phase go on.
CI_PASSED = "CI PASSED"


class PhaseError(RuntimeError):
    """A lookup failed, so the phase has no verdict. Never read as a pass."""


@dataclass(frozen=True)
class Verdict:
    token: str
    detail: str = ""

    @property
    def line(self) -> str:
        return f"{self.token}: {self.detail}" if self.detail else self.token


# One poll's verdict, or None and what is still pending.
Judgement = tuple[Verdict | None, str]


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


async def run_gh(*args: str, env: dict[str, str] | None, cwd: Path | None = None) -> tuple[bool, str, str]:
    try:
        result = await run("gh", *args, env=env, cwd=cwd)
    except OSError as exc:
        raise PhaseError(f"Unable to start gh: {exc}") from exc
    return result.success, result.stdout, result.stderr


def json_documents(text: str) -> list[object]:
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
    ok, out, err = await run_gh("api", "--paginate", f"repos/{repo}/rules/branches/{base}?per_page=100", env=env)
    if not ok:
        if _NO_RULESETS_PLAN in out + err:
            return []
        raise PhaseError(f"Unable to read the rulesets of {base}: {err.strip() or out.strip()}")
    try:
        pages = json_documents(out)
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


async def classic_required_names(repo: str, base: str, *, env: dict[str, str] | None) -> list[str]:
    """The checks classic branch protection requires on *base*, registered or not.

    Read from the branch, which any reader of the repository may see: its protection endpoint is for administrators.
    """
    ok, out, err = await run_gh("api", f"repos/{repo}/branches/{base}", env=env)
    if not ok:
        raise PhaseError(f"Unable to read the branch protection of {base}: {err.strip() or out.strip()}")
    try:
        contexts = json.loads(out)["protection"]["required_status_checks"]["contexts"]
    except (json.JSONDecodeError, KeyError, TypeError):
        contexts = None
    if not isinstance(contexts, list):
        raise PhaseError(f"Unable to parse the branch protection of {base}")
    return sorted({str(name) for name in contexts if name})


async def pr_view(pr: int, fields: str, *, repo: str, env: dict[str, str] | None) -> dict:
    ok, out, err = await run_gh("pr", "view", str(pr), "--repo", repo, "--json", fields, env=env)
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
    _, out, err = await run_gh("pr", "checks", str(pr), "--repo", repo, "--required", "--json", "name", env=env)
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


async def deciding_names(pr: int, ruleset_names: list[str], *, repo: str, env: dict[str, str] | None) -> list[str]:
    """Without ruleset names, `--required` rows alone would let an unregistered check through: all decide ([])."""
    if not ruleset_names:
        return []
    return sorted(set(ruleset_names) | set(await _gh_required_names(pr, repo=repo, env=env)))


def carries_label(data: dict, label: str) -> bool:
    """Whether a `pr view --json labels` answer holds *label* (GitHub compares label names without case)."""
    return label.casefold() in {str(row.get("name", "")).casefold() for row in data.get("labels") or []}


@dataclass(frozen=True)
class HeadRun:
    workflow: str
    created_at: str  # ISO time on GitHub's clock
    status: str  # "completed", or any of GitHub's names for a run that is not


class NoActionsError(PhaseError):
    """The run lookup answered 404: no runs, unless a check of the commit links to an Actions run."""


async def head_runs(sha: str, *, repo: str, env: dict[str, str] | None) -> dict[str, HeadRun]:
    """The workflow runs of *sha*, by run id."""
    fields = "databaseId,workflowDatabaseId,createdAt,status"
    args = ("run", "list", "--repo", repo, "--commit", sha, "--limit", "100", "--json", fields)
    ok, out, err = await run_gh(*args, env=env)
    if not ok and actions_unavailable(ShellResult(returncode=1, stdout=out, stderr=err)):
        raise NoActionsError(f"Unable to list the workflow runs of {sha}: {err.strip()}")
    try:
        rows = json.loads(out) if ok else None
    except json.JSONDecodeError:
        rows = None
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise PhaseError(f"Unable to list the workflow runs of {sha}: {err.strip() or 'unexpected output'}")
    return {
        str(row.get("databaseId", "")): HeadRun(
            str(row.get("workflowDatabaseId", "")), str(row.get("createdAt", "")), str(row.get("status", ""))
        )
        for row in rows
    }


def run_of(check: CICheck, repo: str) -> str:
    """The id of the workflow run *check* links to, or "" for another service's check."""
    match = re.search(rf"/{re.escape(repo)}/(?:actions/)?runs/(\d+)", check.details_url, re.IGNORECASE)
    return match.group(1) if match else ""


async def try_head_runs(sha: str, *, repo: str, env: dict[str, str] | None) -> dict[str, HeadRun] | PhaseError:
    """:func:`head_runs`, or the error of a failed lookup, for a caller that must judge the checks first."""
    try:
        return await head_runs(sha, repo=repo, env=env)
    except PhaseError as exc:
        return exc


def run_label(run_id: str, info: HeadRun) -> str:
    return f"workflow run {run_id} ({info.status or 'status unknown'})"


def unfinished_runs(
    runs: dict[str, HeadRun], *, checks: Collection[CICheck] = (), exclude: Collection[str] = (), repo: str = ""
) -> dict[str, str]:
    """Those of *runs* that can still register a job, by run id, with the name to show for each.

    A job registers only once the jobs it needs are done, so a run can be going with no check pending. The runs must
    have been read before the checks they are held against: one that ends in between then stays unfinished.

    With *exclude* patterns, a run that waits only for *checks* they match is left out. One with no unfinished check
    is not: nothing says that the job it has yet to register is an excluded one.
    """
    going = {run_id: run_label(run_id, info) for run_id, info in runs.items() if info.status != "completed"}
    if not going or not exclude:
        return going
    waits_for: dict[str, list[str]] = {}
    for check in checks:
        if not check.is_completed:
            waits_for.setdefault(run_of(check, repo), []).append(check.name)
    excused = {run for run, names in waits_for.items() if all(any(pat in name for pat in exclude) for name in names)}
    return {run_id: label for run_id, label in going.items() if run_id not in excused}


def run_hold(
    runs: dict[str, HeadRun] | PhaseError,
    *,
    checks: Collection[CICheck] = (),
    exclude: Collection[str] = (),
    repo: str = "",
) -> str:
    """Why *runs* keep green checks from being a pass, or "" when they do not."""
    # Only an /actions/runs/ link proves Actions is on: another service's check run can link to /runs/<id>.
    if isinstance(runs, NoActionsError) and not any(
        "/actions/runs/" in check.details_url and run_of(check, repo) for check in checks
    ):
        return ""
    if isinstance(runs, PhaseError):
        return str(runs)
    going = unfinished_runs(runs, checks=checks, exclude=exclude, repo=repo)
    return f"not completed: {', '.join(sorted(going.values()))}" if going else ""


def missing_checks(checks: list[CICheck], names: Collection[str]) -> list[str]:
    """The required *names* no check of the commit carries yet. A skipped check carries its name."""
    return sorted(set(names) - {check.name for check in checks})


def judge_checks(checks: list[CICheck], decide: list[str], emit: Callable[[str], None]) -> Judgement:
    """The verdict for one poll, or None and the pending detail when the checks have not decided yet."""
    for check in checks:
        emit(f"{bucket(check)}\t{check.name}\t{check.details_url}")
    deciding = [c for c in checks if c.name in decide] if decide else checks
    missing = missing_checks(checks, decide)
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
            return Verdict(CI_PASSED, f"all {total} {noun} passed or were skipped"), detail
    return None, detail


@dataclass
class PushJudge:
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
    runs: dict[str, HeadRun] = field(default_factory=dict)  # the head's
    held: tuple[list[str], float] | None = None  # the required checks registered when the pass began, and when
    # A pass began when its last check finished, not when it was first seen, so that a single read can tell whether it
    # held. *clock* is then the time of day, which is what GitHub's dates compare with.
    dated: bool = False

    async def snapshot(self, sha: str) -> None:
        """Read the head's runs. Call before reading the checks: a run ending in between stays unfinished."""
        self.runs = await head_runs(sha, repo=self.repo, env=self.env)

    def weigh(self, checks: list[CICheck], names: list[str]) -> tuple[Verdict | None, str, list[str]]:
        """The judgement of one poll, and the names in force: those of *names* a pass still depends on, and any
        workflow run that can still register a job."""
        registered = {check.name for check in checks}
        present = [name for name in names if name in registered]
        waiting = [name for name in names if name not in registered]
        unregistered = f"not registered before the label {self.label} is on: {', '.join(waiting)}"
        runs = {run_of(check, self.repo) for check in checks if check.name in present} - {""}
        own = [check for check in checks if run_of(check, self.repo) in runs]
        beside = {check.name for check in own} - set(present)
        # A job of another run can share a name with one beside a required check: only the latter decides.
        counted = [check for check in checks if check.name not in beside or check in own]
        verdict, detail = judge_checks(counted, sorted({*present, *beside}), self.emit)
        in_force = present
        # Without required names every check decides, so a job of any run does.
        deciding = {run_id: info for run_id, info in self.runs.items() if run_id in runs or not names}
        if verdict is not None and verdict.token == CI_PASSED and (hold := run_hold(deciding)):
            verdict, detail = None, f"{verdict.detail}; {hold}"
            in_force = [*present, *unfinished_runs(deciding).values()]
        if verdict is None or verdict.token != CI_PASSED:
            self.held = None
        elif (began := self._pass_began(counted)) is not None:
            # On every read: a check that finishes later moves the start, whichever required ones have registered.
            self.held = (present, began)
        elif self.held is None or self.held[0] != present:
            self.held = (present, self.clock())
        since = self.since if self.held is None else min(self.since, self.held[1])
        if names and not present and self.clock() - since < self.grace:
            return None, unregistered, names
        if verdict is None or self.held is None or not waiting:
            return verdict, detail, in_force
        if self.clock() - self.held[1] < self.grace:
            return None, unregistered, names
        return Verdict(CI_PASSED, f"{verdict.detail}; {unregistered}"), detail, in_force

    def _pass_began(self, counted: list[CICheck]) -> float | None:
        """When the last of *counted* finished, or None when that is not known or not asked for (*dated*)."""
        finished = [_epoch(check.completed_at) for check in counted] if self.dated else []
        dates = [date for date in finished if date is not None]
        return min(self.clock(), max(dates)) if dates and len(dates) == len(finished) else None


def _epoch(iso: str) -> float | None:
    try:
        return datetime.fromisoformat(iso).timestamp()
    except ValueError:
        return None


@dataclass
class RequiredChecks:
    """What the base branch of one PR requires, for every read of its head's checks in one wait.

    Classic branch protection counts too: the caller weighs every check, so its names only add ones to wait for.
    The base branch and its rules are looked up once, until :meth:`expire`. A lookup that fails is not kept, so the next
    read tries again.
    A PR without ``ci.full_suite_label`` is judged as `sova pr wait-ci --push-checks` judges it, until it carries
    the label: from then on only the workflow runs created after the label count, as `sova pr wait-ci` counts them.
    """

    pr: int
    repo: str
    ci: CIConfig
    github_user: str = ""
    clock: Callable[[], float] = time.time
    _names: list[str] | None = field(default=None, init=False)
    _env: dict[str, str] | None = field(default=None, init=False)  # of the last lookup
    _push: PushJudge | None = field(default=None, init=False)
    _suite: LabeledRun | None = field(default=None, init=False)  # set while the PR carries the label
    _owed: str | None = field(default=None, init=False)  # why the label still owes a run
    _base: str = field(default="", init=False)
    _known: set[str] | None = field(default=None, init=False)  # the names of the last lookup, kept past `expire`
    _added: set[str] = field(default_factory=set, init=False)  # required only since the first lookup

    async def prepare(self, sha: str) -> None:
        """Look up what is not known yet; raises when it cannot. Call it before reading the checks of *sha*."""
        if self._names is None:
            await self._look_up()
        elif self._push is not None and await self._labeled_since(self._push):
            self._follow_label(self._push.env)
            self._push = None
        if self._push is not None:
            await self._push.snapshot(sha)
        if self._suite is not None:
            await self._suite.snapshot(sha)
            self._owed = await self._suite.owed() if self._suite.deciding([], []) is None else None

    async def head_runs(self, sha: str) -> dict[str, HeadRun]:
        """The runs whose jobs all count beside what :meth:`weigh` holds. Call it after `prepare`, before the checks.

        Empty with ``ci.full_suite_label``: there `weigh` holds a pass for the runs that decide.
        """
        if self.ci.full_suite_label:
            return {}
        return await head_runs(sha, repo=self.repo, env=self._env)

    def expire(self) -> None:
        """Look the base branch, its rules and the label up again on the next read: none is bound to a commit."""
        self._names = None

    def weigh(self, checks: list[CICheck]) -> tuple[list[CICheck], list[str]]:
        """The *checks* that count and the names a pass of them depends on.

        With the label on, a run from before it proves nothing, a check it registered as skipped included.
        """
        if self._names is None:
            raise PhaseError(f"The required checks of PR #{self.pr} were not looked up")
        if self._push is not None:
            in_force = self._push.weigh(checks, self._names)[2]
            # A rule added since the first lookup is no full-suite check that the push judge may waive.
            return checks, [*in_force, *sorted(self._added.difference(in_force))]
        if self._suite is None:
            return checks, self._names
        if found := self._suite.deciding(checks, self._names):
            return self._keep_failures(self._suite, checks, *found)
        if self._owed is None:  # path filters keep every workflow from starting
            return checks, self._names
        external = [check for check in checks if not run_of(check, self.repo)]
        return external, [*self._names, f"a workflow run after the label {self._suite.label}"]

    def _keep_failures(
        self, suite: LabeledRun, checks: list[CICheck], counted: list[CICheck], names: list[str]
    ) -> tuple[list[CICheck], list[str]]:
        """Keep each earlier failure whose workflow did not start again; while its new run goes, its name is due."""
        runs = suite.runs or {}
        restarted = {info.workflow: info.status for info in runs.values() if info.created_at >= suite.labeled_at}
        replaced = {check.name for check in counted}
        kept: list[CICheck] = []
        due: set[str] = set()
        for check in checks:
            if check in counted or check.name in replaced or bucket(check) not in ("fail", "cancel"):
                continue
            run = runs.get(run_of(check, self.repo))
            status = restarted.get(run.workflow) if run else None
            if status is None:
                kept.append(check)
            elif status != "completed":
                due.add(check.name)
        return [*counted, *kept], sorted({*names, *due})

    def _follow_label(self, env: dict[str, str] | None) -> None:
        from sova.git.pr_phases import LabeledRun  # pr_phases imports this module

        self._suite = LabeledRun(self.pr, self.ci.full_suite_label, self.repo, env, self._base)

    async def _labeled_since(self, push: PushJudge) -> bool:
        return carries_label(await pr_view(self.pr, "labels", repo=self.repo, env=push.env), push.label)

    async def _look_up(self) -> None:
        self._env = env = await resolve_gh_env(self.github_user)
        label = self.ci.full_suite_label
        data = await pr_view(self.pr, "baseRefName,labels" if label else "baseRefName", repo=self.repo, env=env)
        base = str(data.get("baseRefName") or "")
        if not base:
            raise PhaseError(f"Unable to resolve the base of PR #{self.pr}")
        ruleset_names = required_check_names(await read_branch_rules(self.repo, base, env=env))
        names = {
            *await deciding_names(self.pr, ruleset_names, repo=self.repo, env=env),
            *await classic_required_names(self.repo, base, env=env),
        }
        self._base, self._suite = base, None
        if not label:
            self._push = None
        elif carries_label(data, label):
            self._push = None
            self._follow_label(env)
        elif self._push is None:  # an expired lookup keeps the judge, which knows since when an undated pass has held
            self._push = PushJudge(
                label,
                self.ci.no_checks_grace_period,
                since=self.clock(),
                clock=self.clock,
                emit=lambda _line: None,
                repo=self.repo,
                env=env,
                dated=True,
            )
        if self._known is not None:
            self._added |= names - self._known
        self._known = names
        self._names = sorted(names)
