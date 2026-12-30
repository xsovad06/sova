"""Run outcome validation: whether a finished agent run did what its role or command promised.

``finalize`` calls the entry points when an agent process exits 0: ``_validate_triage_outcome()`` for a triage
run, and for any other run ``_validate_command_outcome()`` (a command run: address-pr, review-pr, integrate-pr,
rearrange-commits or pr) then ``_validate_pipeline_outcome()`` (a developer, researcher or planner run); each
passes a run whose role it does not cover. They read the run's persisted output and steps through ``sova.runs.db``
and the PR through ``gh`` (``sova.runs.gh_reads``), and report a failure reason or an ``OutcomeValidation``.

The ``gh_reads`` helpers are called through the module (``gh_reads._fetch_pr_fields``), never bound here by name, so
a test patches ``sova.runs.gh_reads.<name>`` once and both run start and outcome validation see the patch. Only
``gh_reads`` follows that rule: ``_fetch_output_lines``, ``get_session`` and ``load_config`` are bound by name, so a
test patches them on ``sova.runs.outcome``.
"""

from __future__ import annotations

import asyncio
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from sqlalchemy.exc import SQLAlchemyError

from sova.adapters.base import TaskState
from sova.config.loader import load_config
from sova.db.session import get_session
from sova.runs import gh_reads
from sova.runs.context import jira_credential_error
from sova.runs.db import _fetch_output_lines
from sova.runs.pool import AgentState, _strip_command_prefix
from sova.utils.logging import get_logger
from sova.utils.review_markers import (
    ANSWER_KEPT_MARKER,
    SOVA_ADDRESSED_MARKER_RE,
    SOVA_VERDICT_MARKER_RE,
    UNPUSHED_FIX_REASON,
    parse_summary_rows,
    parse_waiting_rows,
)
from sova.work.state import COMMAND_PREFIX, names_commit

if TYPE_CHECKING:
    from sova.core.pr_diff_guard import PinDowngrade

log = get_logger(component="runs.outcome")

_HEX_SHA_RE = re.compile(r"[0-9a-fA-F]{7,64}")


async def _check_pr_pushed_via_sha(agent: AgentState) -> tuple[bool | None, bool]:
    """Compare the PR's current headRefOid against the pre-run snapshot.

    Returns ``(answer, network_blocked)`` where answer is:
        True: SHA changed (agent pushed) or PR is merged
        False: the PR head is unchanged
        None: inconclusive (no pre_run_sha or API error)
    """
    if agent.pre_run_sha is None or not agent.pr_number:
        return None, False

    output, network_blocked = await gh_reads._fetch_pr_fields(
        agent.pr_number, agent.project_dir, "headRefOid,state", "[.headRefOid, .state] | @tsv"
    )
    if not output:
        return None, network_blocked

    parts = output.split("\t")
    if len(parts) < 2:
        return None, False
    current_sha, state = parts[0], parts[1]

    if not current_sha or not state:
        return None, False

    if state == "MERGED":
        log.info("check_pr_pushed_via_sha.merged", pr=agent.pr_number)
        return True, False

    if current_sha != agent.pre_run_sha:
        log.info(
            "check_pr_pushed_via_sha.sha_changed",
            pr=agent.pr_number,
            before=agent.pre_run_sha[:12],
            after=current_sha[:12],
        )
        return True, False

    log.debug("check_pr_pushed_via_sha.unchanged", pr=agent.pr_number)
    return False, False


def _address_summary_shas(reviews: list, agent: AgentState) -> list[str | None]:
    """The marker sha of each address summary submitted since this run started (None for a marker without one)."""
    started = agent.started_at_utc
    if started.tzinfo is None:
        started = started.replace(tzinfo=timezone.utc)
    shas: list[str | None] = []
    for review in reviews:
        if not isinstance(review, dict):
            continue
        marker = SOVA_ADDRESSED_MARKER_RE.search(review.get("body") or "")
        submitted = review.get("submittedAt")
        if marker is None or not isinstance(submitted, str):
            continue
        try:
            submitted_at = datetime.fromisoformat(submitted.replace("Z", "+00:00"))
        except ValueError:
            continue
        if submitted_at.tzinfo is not None and submitted_at >= started:
            shas.append(marker.group(1))
    return shas


async def _check_address_summary(agent: AgentState) -> tuple[bool | None, bool]:
    """Check for an addressed review posted during this command run."""
    output, network_blocked = await gh_reads._fetch_pr_fields(agent.pr_number, agent.project_dir, "reviews", ".reviews")
    if output is None:
        return None, network_blocked
    try:
        reviews = json.loads(output)
    except json.JSONDecodeError:
        return None, False
    if not isinstance(reviews, list):
        return None, False
    return bool(_address_summary_shas(reviews, agent)), False


class OutcomeValidation(NamedTuple):
    """Result of validating a run's expected remote outcome.

    ``network_blocked`` means the required remote evidence was unavailable.
    Callers record the unverified outcome as "interrupted". ``decisions_left`` is how many findings an address-pr
    run that did its work left for the operator to decide, or None when its summary could not be read to tell.
    """

    failure_reason: str | None
    network_blocked: bool = False
    decisions_left: int | None = 0


_VALID = OutcomeValidation(None)


def _is_pin_downgrade_exempted(downgrade: PinDowngrade, exemption_text: str) -> bool:
    """Check if a pin downgrade was explicitly named in the operator's own intent.

    Requires both the file and the package name as a case-insensitive
    substring match against ``exemption_text``: the file name alone is too
    common in dependency-adjacent prose (``pyproject.toml`` or
    ``requirements.txt`` appears in almost any Python dependency spec, even
    one that only adds a package) to mean "this specific package's downgrade
    was intended". No structured exemptions config is introduced, keeping
    the check dependency-free; the nameless lockfile fallback
    (``<lockfile entry>``, used only when no enclosing package key could be
    resolved from the diff) is exempted on the file name alone, since there
    is no real package name to match.
    """
    if not exemption_text:
        return False
    lowered = exemption_text.lower()
    if downgrade.file.lower() not in lowered:
        return False
    if downgrade.package == "<lockfile entry>":
        return True
    return downgrade.package.lower() in lowered


async def _resolve_pin_downgrade_exemption_text(agent: AgentState) -> str:
    """Build the text an operator-approved pin downgrade is expected to be named in.

    For a project with the command installed under ``.claude/commands/``,
    ``agent.prompt`` is just e.g. ``"/address-pr pr=123"`` (see
    `sova/runs/context.py::_resolve_command_prompt`), which can never name a
    dependency file, so the prompt alone cannot express intent. The issue's
    spec document and tracker body carry the operator's actual request, so
    both are checked too; each lookup is independently best-effort (a missing
    spec, an unassigned issue, or an adapter failure must not block the
    outcome check), and the prompt is always included as a fallback.
    """
    parts: list[str] = []
    if agent.prompt:
        parts.append(agent.prompt)

    if agent.issue:
        try:
            from sova.core.spec_utils import read_spec

            spec = read_spec(agent.issue, agent.project_dir)
            if spec and spec.get("raw_content"):
                parts.append(spec["raw_content"])
        except Exception:  # noqa: BLE001 (exemption lookup must not block the outcome check)
            log.debug("pin_downgrade_exemption.spec_read_failed", issue=agent.issue, exc_info=True)

        try:
            from sova.adapters import close_adapter, create_adapter

            cfg = await asyncio.to_thread(load_config, agent.project_dir)
            adapter = create_adapter(cfg)
            try:
                task = await adapter.get_task(agent.issue)
            finally:
                await close_adapter(adapter)
            if task.body:
                parts.append(task.body)
        except Exception:  # noqa: BLE001 (exemption lookup must not block the outcome check)
            log.debug("pin_downgrade_exemption.issue_fetch_failed", issue=agent.issue, exc_info=True)

    return "\n".join(parts)


async def _resolve_diff_refs(
    agent: AgentState, repo_dir: Path | str, base_branch: str, cmd_name: str
) -> tuple[str, str] | OutcomeValidation:
    """The ``(head_ref, base_branch)`` pair the diff guard compares, read from the PR when the run has one.

    Without a PR number (or when the PR's fields come back empty without a network failure), the guard
    diffs the checkout's ``HEAD`` against the configured base branch. A network-blocked read is returned as
    an unverified outcome instead, since the guard cannot tell which branches to diff.
    """
    head_ref = "HEAD"
    if not agent.pr_number:
        return head_ref, base_branch
    fields, network_blocked = await gh_reads._fetch_pr_fields(
        agent.pr_number,
        agent.project_dir,
        "headRefName,baseRefName",
        "[.headRefName, .baseRefName] | @tsv",
        cwd=repo_dir,
    )
    if not fields:
        if network_blocked:
            return OutcomeValidation(
                f"{cmd_name} could not fetch PR #{agent.pr_number} branch info to verify the diff",
                network_blocked=True,
            )
        return head_ref, base_branch
    parts = fields.split("\t")
    branch = parts[0] if parts else ""
    pr_base = parts[1] if len(parts) > 1 else ""
    return branch or head_ref, pr_base or base_branch


async def _introduced_pin_downgrades(
    repo_dir: Path | str, pre_run: tuple[str, str], post_run: tuple[str, str], cmd_name: str
) -> list[PinDowngrade] | OutcomeValidation:
    """The pin downgrades the ``post_run`` span adds over those the ``pre_run`` span already had.

    Each span is a ``(fork_point, tip)`` pair. Both sides diff from their own fork point, never from the
    pre-run SHA on the post-run side: a rebase pulls in whatever the base advanced by, and attributing that
    span to the agent would flag a pin the base itself moved. The pre-run side establishes which downgrades
    already existed (and were presumably already reviewed) before this run started, so only a downgrade
    absent from that set is "introduced" by this run. An inconclusive diff on either side is returned as an
    unverified outcome.
    """
    from sova.core.pr_diff_guard import check_pin_downgrades

    pre_run_downgrades, pre_inconclusive = await check_pin_downgrades(repo_dir, *pre_run)
    post_run_downgrades, post_inconclusive = await check_pin_downgrades(repo_dir, *post_run)
    if pre_inconclusive or post_inconclusive:
        return OutcomeValidation(
            f"{cmd_name} outcome unverified: could not diff dependency pin changes",
            network_blocked=True,
        )
    pre_keys = {(d.file, d.package) for d in pre_run_downgrades}
    return [d for d in post_run_downgrades if (d.file, d.package) not in pre_keys]


async def _check_pr_diff_guard(agent: AgentState) -> OutcomeValidation:
    """Run the pure git-diff silent-revert and pin-downgrade guards against a pushed squash-capable command.

    A squash-capable command rewrites history, which can silently discard a
    sibling PR's change that landed on the base since the fork point, or
    quietly downgrade a dependency pin while resolving a rebase conflict (see
    `sova/core/pr_diff_guard.py`). Skips (returns valid) when there is no
    recorded pre-run baseline: a missing baseline means "cannot verify", not
    "verified bad", and this check is additive on top of the push tiers above.
    Shared by ``address-pr``, ``rearrange-commits`` and ``pr``, so messages
    use the agent's own command name rather than hardcoding one.

    Runs against ``agent.worktree_path``, preferring it over
    ``agent.project_dir``: a PR-based command run always has a worktree set
    (both `start_agent()` and `start_command()` populate it from the resolved
    ``cwd``, and a PR-based run aborts if that equals ``project_dir``), so
    resolving ``HEAD`` against ``project_dir`` instead would check out a
    different checkout entirely (typically parked on the base branch); the
    fallback exists only for a run that has no worktree at all.

    Falls back to ``agent.pre_run_head_sha`` (the worktree's local HEAD at
    spawn time, captured whenever ``pre_run_sha`` could not be) when
    ``agent.pre_run_sha`` is unset: a non-PR command run (e.g. an operator
    hand-posting ``rearrange-commits`` without a PR number) never gets a
    ``pre_run_sha``, since that field is only ever captured from a PR's
    ``headRefOid``, and a PR run whose head could not be read at spawn gets
    the local HEAD instead. The guard skips only when both are unset.
    """
    baseline_sha = agent.pre_run_sha if agent.pre_run_sha is not None else agent.pre_run_head_sha
    if baseline_sha is None:
        return _VALID

    from sova.core.pr_diff_guard import check_silent_revert

    repo_dir = agent.worktree_path or agent.project_dir
    cmd_name = _strip_command_prefix(agent.role) or "address-pr"

    try:
        cfg = load_config(agent.project_dir)
        refs = await _resolve_diff_refs(agent, repo_dir, cfg.base_branch, cmd_name)
        if isinstance(refs, OutcomeValidation):
            return refs
        head_ref, base_branch = refs

        revert_result = await check_silent_revert(repo_dir, base_branch, baseline_sha, head_ref=head_ref)
        if not revert_result.ok:
            return OutcomeValidation(f"{cmd_name} {revert_result.reason}", network_blocked=revert_result.inconclusive)

        if revert_result.pre_merge_base is None or revert_result.post_merge_base is None:
            # check_silent_revert() itself could not resolve a usable fork
            # point (e.g. baseline_sha is not present locally) and already
            # skipped with ok=True for exactly that "cannot verify" reason.
            # Diffing pin downgrades against that same unresolvable SHA would
            # just rediscover the same failure as a false network_blocked
            # outcome, cancelling the skip this branch exists to provide.
            return _VALID

        downgrades = await _introduced_pin_downgrades(
            repo_dir,
            (revert_result.pre_merge_base, baseline_sha),
            (revert_result.post_merge_base, head_ref),
            cmd_name,
        )
    except Exception:  # noqa: BLE001 (a guard failure must not block an otherwise-valid push)
        log.debug("check_pr_diff_guard.failed", pr_number=agent.pr_number, exc_info=True)
        return _VALID

    if isinstance(downgrades, OutcomeValidation):
        return downgrades
    if not downgrades:
        return _VALID

    exemption_text = await _resolve_pin_downgrade_exemption_text(agent)
    unexempted = [d for d in downgrades if not _is_pin_downgrade_exempted(d, exemption_text)]
    if unexempted:
        detail = ", ".join(f"{d.package} {d.from_version}->{d.to_version} in {d.file}" for d in unexempted)
        return OutcomeValidation(f"{cmd_name} introduced a dependency pin downgrade: {detail}")

    return _VALID


class _RunSummary(NamedTuple):
    """What SOVA's newest address summary on the PR says, when this run posted or rewrote it."""

    waiting: int = 0
    stopped_on_decisions: bool = False  # it leaves a finding for the operator, on the PR's head, and claims no fix
    answer_kept: bool = False  # it declined as the operator answered, on the PR's head, and claims no fix

    @property
    def done_without_push(self) -> bool:
        return self.stopped_on_decisions or self.answer_kept


# How a summary row opens when the cycle claims it changed the code, pushed or not. "Already fixed at" claims no such
# change.
_FIX_CLAIMS = ("Fixed in", "Addressed", f"Open: {UNPUSHED_FIX_REASON}")
# The pause before the one more read of an unreadable summary.
_SUMMARY_RETRY_DELAY_SECONDS = 2.0


async def _read_run_summary(agent: AgentState) -> _RunSummary | None:
    """:func:`_fetch_run_summary`, read once more after a failure: one failed gh call must not leave it unknown."""
    summary = await _fetch_run_summary(agent)
    if summary is None:
        await asyncio.sleep(_SUMMARY_RETRY_DELAY_SECONDS)
        summary = await _fetch_run_summary(agent)
    return summary


async def _fetch_run_summary(agent: AgentState) -> _RunSummary | None:
    """What this run's address summary left for the operator; None when it could not be read.

    A project with no repo has no summary. With a repo but no login to tell SOVA's own summary by, it is unread.
    Only the newest summary by SOVA's own login counts, and only when it was posted or last rewritten during the run:
    a rerun on an unchanged head rewrites that head's summary, whose submission time stays the first run's.
    """
    from sova.git.pr import get_pr_review_data
    from sova.utils.gh import get_active_gh_user
    from sova.work.verdict import own_address_summaries

    try:
        config = await asyncio.to_thread(load_config, agent.project_dir)
        if not config.github_repo:
            return _RunSummary()
        login = config.github_user or await get_active_gh_user()
        if not login:
            log.warning("validate_address_pr.login_unknown", pr=agent.pr_number)
            return None
        data = await get_pr_review_data([agent.pr_number], repo=config.github_repo, github_user=config.github_user)
    except Exception:  # noqa: BLE001 (config and gh errors alike leave the summary unread and that is no verdict)
        log.warning("validate_address_pr.summary_unread", pr=agent.pr_number, exc_info=True)
        return None
    found = data.get(agent.pr_number)
    if found is None:
        return None
    newest = next(iter(own_address_summaries(found.review_history, trusted_login=login)), None)
    if newest is None or not _during_run(max(newest["submitted_at"], newest.get("edited_at") or ""), agent):
        return _RunSummary()
    marker = SOVA_ADDRESSED_MARKER_RE.search(newest["body"])
    claims_fix = any(action.startswith(_FIX_CLAIMS) for _, action in parse_summary_rows(newest["body"]))
    rows = parse_waiting_rows(newest["body"])
    if any(row["answer"] for row in rows):
        # The operator's answer is written into the summary just before the run it starts. A summary that still
        # carries one was not rewritten by this run, which then did nothing with the answer.
        return _RunSummary()
    waiting = len(rows)
    on_head = names_commit(marker.group(1) if marker else None, found.head_sha)
    unchanged = on_head and not claims_fix
    return _RunSummary(
        waiting,
        stopped_on_decisions=waiting > 0 and unchanged,
        answer_kept=ANSWER_KEPT_MARKER in newest["body"] and unchanged,
    )


def _during_run(stamp: object, agent: AgentState) -> bool:
    """Whether a GitHub timestamp is at or after the run's start (to the second, the precision it is given in)."""
    if not isinstance(stamp, str):
        return False
    try:
        moment = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    except ValueError:
        return False
    started = agent.started_at_utc
    if started.tzinfo is None:
        started = started.replace(tzinfo=timezone.utc)
    return moment.tzinfo is not None and moment >= started.replace(microsecond=0)


async def _validate_unpushed_address_pr(agent: AgentState) -> OutcomeValidation:
    """The outcome of an address-pr run on an unchanged head: done only when the operator's decisions explain it.

    Its own summary is the evidence (:func:`_read_run_summary`): it left findings for the operator, or declined one as
    they answered. Any other run that fixed or left nothing, or claims a fix it never pushed, did not do its work.
    """
    summary = await _read_run_summary(agent)
    if summary is None:
        return OutcomeValidation(
            f"address-pr pushed no change, and its summary on PR #{agent.pr_number} could not be read to tell "
            "whether it left findings for you",
            network_blocked=True,
        )
    if not summary.done_without_push:
        return OutcomeValidation("address-pr completed without pushing changes")
    log.info("validate_address_pr.left_decisions", pr=agent.pr_number, findings=summary.waiting)
    return OutcomeValidation(None, decisions_left=summary.waiting)


async def _with_decisions_left(validation: OutcomeValidation, agent: AgentState) -> OutcomeValidation:
    """*validation* of a run that pushed, with how many findings it left for the operator (None: unread)."""
    if validation.failure_reason:
        return validation
    summary = await _read_run_summary(agent)
    return validation._replace(decisions_left=summary.waiting if summary is not None else None)


async def _validate_address_pr(run_id: int, agent: AgentState) -> OutcomeValidation:
    """Check that address-pr actually committed and pushed changes, or stopped on findings only the operator decides.

    A branch being synchronized with its remote is not proof that this run
    pushed anything: it is also true before a failed run. Output prose is not
    evidence either. Require a captured pre-run PR head and a changed remote
    head before accepting completion, or, on an unchanged head, this run's own
    summary leaving findings for the operator (_validate_unpushed_address_pr()).

    A confirmed push also runs the silent-revert diff guard
    (`_check_pr_diff_guard`) before the outcome is accepted as valid.
    """
    if agent.pr_number is None:
        return OutcomeValidation("address-pr run has no associated PR number")

    # Output must exist (agent actually ran).
    lines = await _fetch_output_lines(run_id, agent.project_dir)
    if lines is None:
        return OutcomeValidation("address-pr produced no output (agent never ran meaningfully)")

    if agent.pre_run_sha is None:
        return await _validate_address_pr_without_baseline(agent)

    sha_pushed, sha_blocked = await _check_pr_pushed_via_sha(agent)
    if sha_pushed is True:
        summary_posted, summary_blocked = await _check_address_summary(agent)
        if summary_posted is False:
            return OutcomeValidation(f"address-pr exited before posting the address summary for PR #{agent.pr_number}")
        if summary_posted is None:
            return OutcomeValidation(
                f"address-pr outcome unverified: could not check PR #{agent.pr_number} reviews",
                network_blocked=summary_blocked,
            )
        return await _with_decisions_left(await _check_pr_diff_guard(agent), agent)
    if sha_blocked or sha_pushed is None:
        return OutcomeValidation(
            f"address-pr outcome unverified: could not check PR #{agent.pr_number} head",
            network_blocked=sha_blocked,
        )

    return await _validate_unpushed_address_pr(agent)


# The ``gh`` filters of the no-baseline address-pr check: the PR's head and reviews, then the head commit's own
# committer date, read by sha rather than from ``gh pr view --json commits``, a connection gh reads only the
# first 100 entries of, so a longer PR would leave its head out.
_ADDRESS_PR_FIELDS = "headRefOid,reviews,url"
_ADDRESS_PR_FIELDS_JQ = "{headRefOid, reviews, url}"
# ``gh pr view --json reviews`` reads one fixed first page of this size, oldest first: a list this long may have
# left the newest address summary out, so an empty summary set read from it proves nothing.
_GH_REVIEWS_PAGE_CAP = 100
_PR_URL_RE = re.compile(r"^https://(?P<host>[^/\s]+)/(?P<owner>[^/\s]+)/(?P<repo>[^/\s]+)/pull/\d+")
_HEAD_COMMIT_DATE_JQ = ".commit.committer.date"


async def _fetch_address_pr_payload(agent: AgentState) -> dict | None:
    """The PR's ``{headRefOid, reviews, url}`` payload, or None when it is unreadable or lacks a head or reviews."""
    output, _ = await gh_reads._fetch_pr_fields(
        agent.pr_number, agent.project_dir, _ADDRESS_PR_FIELDS, _ADDRESS_PR_FIELDS_JQ
    )
    try:
        payload = json.loads(output) if output else None
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    head = payload.get("headRefOid")
    if not isinstance(head, str) or not head or not isinstance(payload.get("reviews"), list):
        return None
    return payload


async def _validate_address_pr_without_baseline(agent: AgentState) -> OutcomeValidation:
    """Verify an address-pr run that has no pre-run PR head from its own address summary and the PR's head commit.

    The summary's marker names the commit the run addressed. A summary submitted during this run whose sha is
    the PR's current head, on a head commit committed during this run, shows both the push and the summary; a
    summary naming an unchanged head committed before the run would not prove a push. With several summaries in
    the run, the newest one decides. No summary posted during
    the run is a fact read from the PR, as on the baseline path, so that run fails. Anything that cannot be tied
    to the head (a marker naming another commit after a later force-push, a head older than the run or of an
    unreadable date, an unreadable PR) is unverified and keeps its reason, never promoted to done on a guess.

    A verified run still goes through ``_check_pr_diff_guard()``, but with no pre-run commit to diff from that
    guard skips: neither the summary's commit nor the PR base is the head before the run (the run may have
    rewritten every commit), so the skip is logged rather than run against a substitute baseline.
    """
    prefix = "address-pr outcome unverified: PR head baseline was unavailable"
    payload = await _fetch_address_pr_payload(agent)
    if payload is None:
        return OutcomeValidation(f"{prefix} and PR #{agent.pr_number} could not be read", network_blocked=True)
    head, reviews = payload["headRefOid"], payload["reviews"]

    shas = _address_summary_shas(reviews, agent)
    if not shas and len(reviews) >= _GH_REVIEWS_PAGE_CAP:
        return OutcomeValidation(
            f"{prefix} and PR #{agent.pr_number} has {len(reviews)} reviews, so its newest address summary may be "
            "past the page gh reads",
            network_blocked=True,
        )
    if not shas:
        return OutcomeValidation(
            f"address-pr exited before posting the address summary for PR #{agent.pr_number} "
            "(no PR head baseline was captured)"
        )
    # The newest summary decides (gh lists reviews oldest first): an earlier one naming a commit since replaced
    # proves nothing, and a newer one naming another commit means the head moved after the run's last summary.
    named = shas[-1]
    if not (named and head.lower().startswith(named.lower())):
        detail = f"names {named[:12]}" if named else "names no commit"
        return OutcomeValidation(
            f"{prefix} and the address summary {detail}, not the current head {head[:12]}", network_blocked=True
        )
    committed = await _fetch_head_committed_date(agent, head, payload.get("url"))
    if committed is None:
        return OutcomeValidation(
            f"{prefix} and the commit date of the head {head[:12]} could not be read", network_blocked=True
        )
    if not _during_run(committed, agent):
        # The head is older than the run, so nothing was pushed: only a stop on the operator's decisions is an outcome.
        summary = await _read_run_summary(agent)
        if summary is not None and summary.done_without_push:
            return OutcomeValidation(None, decisions_left=summary.waiting)
        return OutcomeValidation(
            f"{prefix} and the head {head[:12]} the address summary names was not committed during this run",
            network_blocked=True,
        )
    log.info("validate_address_pr.verified_from_summary", pr=agent.pr_number, head=head[:12])
    if agent.pre_run_head_sha is None:
        log.warning("validate_address_pr.diff_guard_skipped", pr=agent.pr_number, reason="no pre-run baseline")
    return await _with_decisions_left(await _check_pr_diff_guard(agent), agent)


async def _fetch_head_committed_date(agent: AgentState, head: str, pr_url: object = None) -> str | None:
    """The committer date of commit *head* in the PR's repo, or None (logged) when it cannot be read.

    The repo comes from the PR's own *pr_url* when it parses, so the read never depends on which remote the cwd
    resolves; otherwise ``gh`` resolves ``{owner}/{repo}`` from the run's checkout, as ``_check_pr_diff_guard`` does.
    """
    from sova.utils.shell import run as run_shell

    if not _HEX_SHA_RE.fullmatch(head):
        log.warning("validate_address_pr.head_date_failed", pr=agent.pr_number, cause="head is not a commit sha")
        return None
    try:
        env = await gh_reads._project_gh_env(agent.project_dir) if agent.project_dir is not None else None
        match = _PR_URL_RE.match(pr_url) if isinstance(pr_url, str) else None
        endpoint = (
            f"repos/{match['owner']}/{match['repo']}/commits/{head}"
            if match
            else f"repos/{{owner}}/{{repo}}/commits/{head}"
        )
        host = ("--hostname", match["host"]) if match and match["host"] != "github.com" else ()
        result = await run_shell(
            "gh",
            "api",
            *host,
            endpoint,
            "--jq",
            _HEAD_COMMIT_DATE_JQ,
            cwd=agent.worktree_path or agent.project_dir,
            timeout=10,
            env=env,
        )
        gh_reads._track_connectivity_safe(result)
        if result.success and (output := result.stdout.strip()):
            return output
        cause = "gh returned no value" if result.success else (str(result.stderr or "").strip()[:300] or "gh failed")
    except (RuntimeError, OSError) as exc:
        cause = str(exc) or type(exc).__name__
    log.warning("validate_address_pr.head_date_failed", pr=agent.pr_number, head=head[:12], cause=cause)
    return None


async def _check_pr_branch_pushed(agent: AgentState) -> tuple[bool | None, bool]:
    """Check if the PR branch has unpushed commits.

    Returns ``(answer, network_blocked)``; answer is None when inconclusive.
    A failed ``git fetch`` is the common inconclusive case during an outage,
    which is why its transport failure is reported rather than discarded.
    """
    from sova.utils.shell import run as run_shell

    if not agent.pr_number:
        return None, False
    try:
        branch, network_blocked = await gh_reads._fetch_pr_fields(
            agent.pr_number, agent.project_dir, "headRefName", ".headRefName"
        )
        if not branch:
            return None, network_blocked

        fetch_result = await run_shell("git", "fetch", "origin", branch, cwd=agent.project_dir, timeout=15)
        if not fetch_result.success:
            return None, fetch_result.is_network_unreachable

        count_result = await run_shell(
            "git",
            "rev-list",
            "--count",
            f"origin/{branch}..{branch}",
            cwd=agent.project_dir,
            timeout=5,
        )
        if count_result.success and count_result.stdout.strip() == "0":
            return True, False
        if count_result.success and count_result.stdout.strip().isdigit():
            return False, False
    except (RuntimeError, OSError):
        log.debug("check_pr_branch_pushed.failed", pr=agent.pr_number, exc_info=True)
    return None, False


_VERDICT_TO_NEXT_ACTION = {
    "approve": "approve",
    "revise": "address_review",
    "block": "address_review",
}


def _extract_review_verdict_marker(lines: list[str]) -> tuple[str, str | None] | None:
    """Extract verdict and SHA from <!-- sova-review: X sha=Y --> marker in output lines.

    Scans lines in reverse, and each line's own matches last-first, so the last
    marker in the output wins (per spec). Returns (verdict, sha) where sha is
    None if the marker predates SHA-anchoring. Shares the marker pattern with
    the GitHub-review scan but not its parse_verdict_marker() helper, which
    reports a body's *first* match: the opposite tiebreak.
    """
    for line in reversed(lines):
        matches = SOVA_VERDICT_MARKER_RE.findall(line)
        if matches:
            verdict, sha = matches[-1]
            return verdict.lower(), (sha or None)
    return None


async def _persist_review_verdict(run_id: int, verdict: str, project_dir: Path | None, sha: str | None = None) -> None:
    """Write structured handoff_json to a review-pr TaskRun."""
    from sova.db.models import TaskRun

    next_action = _VERDICT_TO_NEXT_ACTION.get(verdict, "address_review")
    handoff_data = {
        "next_action": next_action,
        "pending_findings": [],
        "metadata": {"review_head_sha": sha},
    }

    try:
        async with await get_session(project_dir=project_dir) as session, session.begin():
            task_run = await session.get(TaskRun, run_id)
            if task_run is None:
                return
            if task_run.handoff_json is not None:
                log.debug("review_pr.handoff_already_set", run_id=run_id)
                return
            task_run.handoff_json = handoff_data
            log.info("review_pr.verdict_persisted", run_id=run_id, verdict=verdict, next_action=next_action)
    except Exception:  # noqa: BLE001 (logged then re-raised; the caller decides how to handle it)
        log.warning("review_pr.persist_verdict_failed", run_id=run_id, exc_info=True)
        raise


async def _validate_review_pr(run_id: int, agent: AgentState) -> OutcomeValidation:
    """Check that review-pr posted a review, then persist the verdict as handoff_json."""
    if agent.pr_number is None:
        return OutcomeValidation("review-pr run has no associated PR number")

    lines = await _fetch_output_lines(run_id, agent.project_dir)
    if lines is None:
        return OutcomeValidation("review-pr has no recorded output")

    has_post_evidence = any(
        "review posted" in line.lower()
        or "pullrequestreview" in line.lower()
        or ("pulls/" in line.lower() and "/reviews" in line.lower())
        for line in lines
    )

    if not has_post_evidence:
        return OutcomeValidation("review-pr completed without posting a review on GitHub")

    marker = _extract_review_verdict_marker(lines)
    if marker:
        verdict, sha = marker
    else:
        # No sova-review marker in the output: the GitHub review body posted
        # (confirmed above by has_post_evidence) is the verdict's sole source
        # of truth, so there is nothing left to guess from output text. Default
        # to the conservative "revise" so a missing marker never reads as approved.
        verdict, sha = "revise", None
    await _persist_review_verdict(run_id, verdict, agent.project_dir, sha=sha)

    return _VALID


async def _has_active_merge_queue_entry(pr_number: int, project_dir: Path) -> bool:
    """Check for an unresolved MergeQueueEntry for this PR.

    A merge-role agent that enqueues a PR and exits is not a validation
    failure: MergeQueueMonitor tracks the PR to completion independently
    (see `_check_merge_queue_marker_file`, which converts the marker file
    into this DB row before outcome validation runs).
    """
    from sqlalchemy import select

    from sova.db.models import MergeQueueEntry

    try:
        async with await get_session(project_dir=project_dir) as session:
            stmt = select(MergeQueueEntry).where(
                MergeQueueEntry.pr_number == pr_number,
                MergeQueueEntry.status == "queued",
            )
            result = await session.execute(stmt)
            return result.scalars().first() is not None
    except (OSError, RuntimeError, SQLAlchemyError):
        log.debug("check_merge_queue_entry.failed", pr_number=pr_number, exc_info=True)
        return False


async def _validate_merge_command(run_id: int, agent: AgentState) -> OutcomeValidation:
    """Check that integrate-pr actually reached a terminal PR state.

    A headless `claude -p` process can exit cleanly (exit 0, is_error=False)
    after the model spawns a long-running wait (e.g. the CI-polling phase) as
    a background task, then ends its turn believing something will resume it
    later. Headless mode has no such resumption mechanism: the process
    exits on that text-only turn, so the run dies mid-pipeline with the PR
    still open while looking like a clean success. Fail-closed: require the
    PR to be MERGED, legitimately CLOSED (the command's own documented
    early-stop), or actively tracked by the merge queue monitor before
    accepting "done".
    """
    if agent.pr_number is None:
        return _VALID

    from sova.git.pr import get_pr_status

    try:
        cfg = load_config(agent.project_dir)
        repo = cfg.github_repo
        if not repo:
            return _VALID
        pr_status = await get_pr_status(agent.pr_number, repo=repo, github_user=cfg.github_user)
    except Exception:  # noqa: BLE001 (config load or PR status lookup failure aborts validation gracefully)
        # Unlike _validate_address_pr, this path needs no network-blocked
        # branch: get_pr_status() raises on a transport failure and this
        # already degrades to "no accusation", so an outage leaves the run as
        # it was rather than reporting a merge that did not happen.
        log.debug("validate_merge_command.pr_status_failed", pr_number=agent.pr_number, exc_info=True)
        return _VALID

    if pr_status.state in ("MERGED", "CLOSED"):
        return _VALID

    if await _has_active_merge_queue_entry(agent.pr_number, agent.project_dir):
        return _VALID

    cmd_name = _strip_command_prefix(agent.role)
    return OutcomeValidation(f"{cmd_name} exited without merging PR #{agent.pr_number} (state={pr_status.state})")


async def _validate_squash_command(run_id: int, agent: AgentState) -> OutcomeValidation:  # noqa: ARG001 (run_id kept for _COMMAND_VALIDATORS' shared signature)
    """Check that rearrange-commits or pr did not silently revert a sibling PR's change.

    Unlike address-pr, neither has a "confirm the push happened" tier to gate
    on first: rearrange-commits never pushes on its own, and pr may be
    creating the PR rather than updating one. The squash-capable rewrite both
    can perform (soft-reset to the fork point, then recommit) is exactly the
    risk `_check_pr_diff_guard` exists to catch, so it runs directly against
    the branch.
    """
    return await _check_pr_diff_guard(agent)


_COMMAND_VALIDATORS = {
    "address-pr": _validate_address_pr,
    "review-pr": _validate_review_pr,
    "integrate-pr": _validate_merge_command,
    "rearrange-commits": _validate_squash_command,
    "pr": _validate_squash_command,
}

_PIPELINE_ROLES = frozenset({"developer", "researcher"})


async def _validate_command_outcome(run_id: int, agent: AgentState) -> OutcomeValidation:
    """Validate that a command run actually produced its expected outcome.

    For known command types (those in ``_COMMAND_VALIDATORS``), checks evidence of
    the expected side effects (commits pushed, review posted, etc.).
    Returns a failure reason if validation fails, and whether the verification
    itself was blocked by the network being unreachable.
    """
    if not agent.role or not agent.role.startswith(COMMAND_PREFIX):
        return _VALID

    cmd_name = _strip_command_prefix(agent.role)
    validator_fn = _COMMAND_VALIDATORS.get(cmd_name)
    if not validator_fn:
        return _VALID

    gh_envs = gh_reads._validation_gh_envs.set({})
    try:
        return await validator_fn(run_id, agent)
    except Exception:  # noqa: BLE001 (external validation can raise unexpectedly)
        log.debug("validate_command.failed", run_id=run_id, cmd=cmd_name, exc_info=True)
        if cmd_name == "address-pr":
            return OutcomeValidation("address-pr outcome unverified: validation failed")
        return _VALID
    finally:
        gh_reads._validation_gh_envs.reset(gh_envs)


def _collect_bypass_diagnostics(
    started_at: object | None,
    worktree_path: str | None,
    project_dir: object | None,
) -> list[str]:
    """Collect non-empty diagnostic fields for bypass messages."""
    parts: list[str] = []
    if started_at:
        parts.append(f"started_at={started_at}")
    if worktree_path:
        parts.append(f"worktree={worktree_path}")
    if project_dir:
        parts.append(f"project_dir={project_dir}")
    return parts


def _build_bypass_message(
    role: str,
    pr_number: int | None,
    prompt: str | None,
    run_id: int,
    *,
    diagnostics: list[str] | None = None,
) -> str:
    """Build the error message for a pipeline bypass detection."""
    msg = (
        f"Pipeline bypassed: {role} agent completed without "
        f"executing workflow steps (current_step still 'agent', "
        f"0 step executions)"
    )
    if role == "developer" and pr_number is None:
        msg += " and no PR was created"
    if diagnostics:
        msg += f" [{', '.join(diagnostics)}]"
    if prompt:
        log.warning(
            "validate_pipeline.bypass_diagnostic",
            run_id=run_id,
            role=role,
            prompt_sent=prompt[:500],
        )
    return msg


async def _check_incomplete_pr(run_id: int, session: object) -> str | None:
    """Check if a developer run committed code but never produced a PR.

    Two cases:
    1. push/create_pr step completed but pr_number is still None (existing).
    2. commit step completed but push/create_pr never ran: pipeline stopped
       mid-flight after committing code.
    """
    from sqlalchemy import select

    from sova.core.state import STEP_DONE_STATUSES
    from sova.db.models import StepExecution

    done_steps_stmt = select(StepExecution.step_name).where(
        StepExecution.task_run_id == run_id,
        StepExecution.status.in_(STEP_DONE_STATUSES),
    )
    result = await session.execute(done_steps_stmt)
    done_names = {row[0] for row in result.fetchall()}
    if "create_pr" in done_names or "push" in done_names:
        return "Pipeline incomplete: developer agent reached push/create_pr step but pr_number is still None"
    if "commit" in done_names:
        return "Pipeline incomplete: developer agent committed code but never pushed or created a PR"
    return None


async def _check_interrupted_step(run_id: int, session: object) -> str | None:
    """Check if a pipeline step was interrupted (died mid-execution).

    After _finalize_orphaned_steps runs, steps that were still 'running' when
    the process exited are marked 'interrupted'. If the last step in the
    pipeline is interrupted and no subsequent steps ran, the pipeline crashed
    silently during that step.
    """
    from sqlalchemy import select

    from sova.db.models import StepExecution

    stmt = (
        select(StepExecution.step_name, StepExecution.status)
        .where(StepExecution.task_run_id == run_id)
        .order_by(StepExecution.id.desc())
        .limit(1)
    )
    result = await session.execute(stmt)
    row = result.first()
    if row and row[1] == "interrupted":
        return f"Pipeline incomplete: '{row[0]}' step was interrupted (process exited mid-step)"
    return None


async def _check_pipeline_steps(
    run_id: int,
    role: str,
    prompt: str | None,
    project_dir: str | None,
    session: object,
) -> str | None:
    """Check pipeline execution within an active DB session."""
    from sqlalchemy import func, select

    from sova.db.models import StepExecution, TaskRun

    task_run = await session.get(TaskRun, run_id)
    if task_run is None:
        return None

    sentinel_active = task_run.current_step == "agent"

    stmt = select(func.count()).where(StepExecution.task_run_id == run_id)
    result = await session.execute(stmt)
    step_count = result.scalar() or 0

    if sentinel_active and step_count == 0:
        diag = _collect_bypass_diagnostics(task_run.started_at, task_run.worktree_path, project_dir)
        return _build_bypass_message(role, task_run.pr_number, prompt, run_id, diagnostics=diag)

    if role == "developer" and step_count > 0 and task_run.pr_number is None:
        incomplete = await _check_incomplete_pr(run_id, session)
        if incomplete:
            return incomplete

    return await _check_interrupted_step(run_id, session)


_TRIAGE_STATE_LABELS = {
    TaskState.TRIAGED: "agent:triaged",
    TaskState.NEEDS_SPEC: "agent:needs-spec",
    TaskState.HUMAN_ONLY: "agent:human-only",
}
_TRIAGE_OUTCOME_TIMEOUT_S = 15


async def _validate_triage_outcome(run_id: int, agent: AgentState) -> OutcomeValidation:
    """Require a trusted CLI exit and the tracker state label a writing triage run should leave."""
    from sova.adapters import close_adapter, create_adapter

    if agent.runtime_name is not None:
        return OutcomeValidation(
            "Triage ran through a coding-agent wrapper. Its command exit could not be verified. Retry triage."
        )
    if not agent.issue:
        return OutcomeValidation("Triage could not be verified because the run has no associated issue.")

    try:
        cfg = await asyncio.to_thread(load_config, agent.project_dir)
        if cfg.triage.mode == "dry_run" or not cfg.triage.write_transition:
            return _VALID
        if error := jira_credential_error(cfg):
            return OutcomeValidation(error, network_blocked=True)
        async with asyncio.timeout(_TRIAGE_OUTCOME_TIMEOUT_S):
            adapter = create_adapter(cfg, require_configured_github_auth=True)
            try:
                task = await adapter.get_task(agent.issue)
            finally:
                await close_adapter(adapter)
    except Exception:  # noqa: BLE001 (an unreadable tracker cannot confirm a successful triage)
        log.warning("validate_triage.tracker_read_failed", run_id=run_id, issue=agent.issue, exc_info=True)
        return OutcomeValidation(
            f"Could not verify triage on the tracker for {agent.issue}. Check tracker access before retrying.",
            network_blocked=True,
        )

    label = _TRIAGE_STATE_LABELS.get(task.state)
    if label is None or label not in task.labels:
        return OutcomeValidation(
            f"Triage did not leave the expected state label on the tracker for {task.id} "
            f"(state: {task.state.value}). Check tracker write permissions and retry."
        )
    return _VALID


async def _check_planner_run(run_id: int, project_dir: Path) -> str | None:
    """A planner run runs no steps: it did its work when it stored its plan."""
    from sova.db.models import TaskRun
    from sova.ipc.handoff import UnreadableHandoffError
    from sova.roles.plan import read_plan
    from sova.roles.planner import PLAN_STORED_KEY

    try:
        plan = await asyncio.to_thread(read_plan, project_dir)
    except (OSError, UnreadableHandoffError):
        log.warning("validate_planner.plan_unreadable", run_id=run_id, exc_info=True)
        plan = None
    if plan is not None and plan.run_id == run_id:
        return None
    # A newer run may have replaced the plan between this run's exit and this check.
    async with await get_session(project_dir=project_dir) as session:
        task_run = await session.get(TaskRun, run_id)
    handoff = task_run.handoff_json if task_run is not None else None
    if isinstance(handoff, dict) and (handoff.get("metadata") or {}).get(PLAN_STORED_KEY):
        return None
    return "The planner run ended without storing a plan"


async def _validate_pipeline_outcome(run_id: int, agent: AgentState) -> str | None:
    """Return a failure reason for a bypassed workflow, or for a planner run that stored no plan."""
    if agent.role == "planner":
        try:
            return await _check_planner_run(run_id, agent.project_dir)
        except (OSError, RuntimeError, SQLAlchemyError):
            # The stored plan is not this run's by now, so nothing else says that it stored one.
            log.warning("validate_planner.failed", run_id=run_id, exc_info=True)
            return "Could not verify that the planner run stored its plan"
    if not agent.role or agent.role not in _PIPELINE_ROLES:
        return None

    try:
        async with await get_session(project_dir=agent.project_dir) as session, session.begin():
            return await _check_pipeline_steps(
                run_id,
                agent.role,
                agent.prompt,
                agent.project_dir,
                session,
            )
    except (OSError, RuntimeError, SQLAlchemyError):
        log.debug("validate_pipeline.failed", run_id=run_id, exc_info=True)
        return None
