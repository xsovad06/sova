"""The PR's review findings for every address route: the shared GitHub collector plus the PR's reviewer handoff.

``sova finish-address`` (the ``/address-pr`` command and its skill) and the address-review pipeline's
``AddressReviewStep`` both read a PR's findings here, so for the same PR, commit and handoff they get the same
refs. The handoff is selected by PR, never by issue alone: a handoff naming another PR, or naming none, never
feeds this PR's list.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy.exc import SQLAlchemyError

from sova.adapters import review_threads
from sova.adapters.review_threads import ReviewSnapshot, handoff_ref, merge_handoff
from sova.core.state import TaskStatus
from sova.ipc.handoff import handoff_findings, read_pr_handoff
from sova.utils.logging import get_logger

if TYPE_CHECKING:
    from pathlib import Path

log = get_logger(component="core.review_findings")

# The runs whose handoff carries reviewer findings.
_REVIEWER_ROLES = ("reviewer", "command:review-pr")
# How many recent reviewer runs (this PR's, or ones recorded with no PR number) the database fallback looks through.
_DB_HANDOFF_SCAN = 20


def _names_pr(run_pr: int | None, data: object, pr_number: int) -> bool:
    """True when a reviewer run's handoff belongs to ``pr_number``: by the run's own PR, else by its handoff's."""
    if not isinstance(data, dict):
        return False
    named = data.get("pr_number")
    if run_pr is not None:
        return run_pr == pr_number and named in (None, pr_number)
    return named == pr_number


async def _db_reviewer_findings(project_dir: Path, pr_number: int) -> list[dict]:
    """The pending findings of the most recent reviewer run recorded for ``pr_number``, or [] when none.

    The fallback for a handoff file the auto-handoff cleared before it spawned the address run. A run recorded
    before its PR number was known (``TaskRun.pr_number`` null) counts when its handoff names this PR; one whose
    handoff names no PR is never read as this PR's. A failed read is logged and gives no entries: the handoff
    only supplements GitHub, which still lists every claim it shows.
    """
    from sqlalchemy import or_, select

    from sova.db.models import TaskRun
    from sova.db.session import get_session

    try:
        async with await get_session(project_dir) as session:
            stmt = (
                select(TaskRun)
                .where(
                    or_(TaskRun.pr_number == pr_number, TaskRun.pr_number.is_(None)),
                    TaskRun.role.in_(_REVIEWER_ROLES),
                    TaskRun.status.in_(
                        [TaskStatus.DONE, TaskStatus.FAILED, TaskStatus.INTERRUPTED, TaskStatus.STOPPED]
                    ),
                    TaskRun.handoff_json.isnot(None),
                )
                .order_by(TaskRun.started_at.desc())
                .limit(_DB_HANDOFF_SCAN)
            )
            records = list((await session.execute(stmt)).scalars())
    except (OSError, RuntimeError, SQLAlchemyError):
        log.warning("review_findings.db_handoff_failed", pr=pr_number, exc_info=True)
        return []
    data = next((r.handoff_json for r in records if _names_pr(r.pr_number, r.handoff_json, pr_number)), None)
    if not isinstance(data, dict):
        return []
    found = data.get("pending_findings")
    return [item for item in found if isinstance(item, dict)] if isinstance(found, list) else []


async def read_pr_handoff_entries(project_dir: Path | None, pr_number: int) -> list[dict]:
    """The reviewer handoff entries for ``pr_number``, each once (by :func:`handoff_ref`).

    The newest handoff file a reviewer wrote naming this PR (:func:`read_pr_handoff`), else the newest reviewer
    run recorded for it in the database: both sources read only the reviewer's handoff, so a newer developer
    handoff for the same PR neither hides the reviewer's entries nor revives addressed ones. Without a project
    directory there is no handoff.
    """
    if project_dir is None:
        return []
    handoff = read_pr_handoff(project_dir, pr_number, sources=_REVIEWER_ROLES)
    items = handoff_findings(handoff) if handoff is not None else await _db_reviewer_findings(project_dir, pr_number)
    return list({handoff_ref(item): item for item in items}.values())


async def read_address_snapshot(
    repo: str,
    pr_number: int,
    *,
    github_user: str | None,
    head_sha: str | None,
    project_dir: Path | None,
) -> ReviewSnapshot:
    """The PR's findings: :func:`read_review_snapshot`, plus the PR's handoff entries GitHub does not show, each with
    what the operator decided on it, if anything (``ReviewFinding.operator_answer``).

    ``head_sha`` is the commit this round verifies, whose own summary retires nothing; every route passes the
    PR's current head, so they retire the same claims. A source that could not be read is named in
    ``unreadable`` (never a partial list); any other exception is a bug and propagates to the caller's
    internal-error handling rather than passing for a failed GitHub read.
    """
    snapshot = await review_threads.read_review_snapshot(repo, pr_number, github_user=github_user, head_sha=head_sha)
    if snapshot.complete:
        merge_handoff(snapshot, await read_pr_handoff_entries(project_dir, pr_number))
        review_threads.attach_operator_decisions(snapshot)
    return snapshot
