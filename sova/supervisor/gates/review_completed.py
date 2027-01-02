"""Review completed gate: blocks SPAWN_INTEGRATE when no review exists.

Any of three sources satisfies it: the sova:approved label (sova:revise and sova:block reject the PR and must not
count), a ``sova-review`` marker on GitHub, or a non-bot GitHub approval.

Unresolved review threads block regardless, and so does a thread state that could not be read: an old "reviewed" signal
must not authorize integration while conversations are, or might be, open.

Known residual gap: the marker source only checks that a review was posted, so a "revise" marker satisfies it although
the label would not. Deliberately deferred to #991. A rejection is no veto either, so a person's approval after one
still authorizes integration when no thread is open (docs/architecture/merge-gates-default-on.md).

Only supervisor autonomy is blocked; the dashboard's "Integrate" button stays available.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sova.supervisor.gates import BlockReason
from sova.utils.gh import is_bot_author
from sova.utils.logging import get_logger

if TYPE_CHECKING:
    from pathlib import Path

log = get_logger(component="supervisor.gates.review_completed")

_APPROVED_LABEL = "sova:approved"


async def check_review_completed_gate(
    issue_number: int,
    *,
    labels: list[str],
    pr_number: int | None,
    project_dir: Path,
    pr_data: dict | None = None,
) -> BlockReason | None:
    """Block SPAWN_INTEGRATE when no review of any kind exists.

    Returns BlockReason if no review found, None if review exists.
    """
    unresolved = _unresolved_thread_count(pr_data)
    if unresolved is None:
        return BlockReason(
            gate="review_completed",
            detail=f"PR #{pr_number} thread resolution state is unknown: cannot verify before integration",
        )
    if unresolved > 0:
        return BlockReason(
            gate="review_completed",
            detail=f"PR #{pr_number} has {unresolved} unresolved review thread(s): "
            "requires thread resolution before integration",
        )

    if _has_sova_label(labels):
        return None

    if await _has_review_marker(issue_number, pr_number, project_dir):
        return None

    if _has_human_approval(pr_data):
        return None

    return BlockReason(
        gate="review_completed",
        detail=f"No review found for issue #{issue_number}: "
        "requires SOVA review, human approval, or completed reviewer run",
    )


def _has_sova_label(labels: list[str]) -> bool:
    """Check if the sova:approved label is present on the issue.

    sova:revise and sova:block are deliberately excluded: they mean a review
    explicitly rejected the PR, not that integration was authorized.
    """
    return _APPROVED_LABEL in labels


def _unresolved_thread_count(pr_data: dict | None) -> int | None:
    """Return the unresolved review thread count from enriched PR data.

    No PR data at all (a failed enrichment) is zero, so the gate falls through to its other sources. Only a dict whose
    thread keys are ``None`` is unknown: the fetch succeeded but its data is unusable.
    """
    if pr_data is None:
        return 0

    from sova.work.pr_state import get_unresolved_thread_count

    return get_unresolved_thread_count(pr_data)


async def _has_review_marker(
    issue_number: int,
    pr_number: int | None,
    project_dir: Path,
) -> bool:
    """Check if a SOVA review marker exists on GitHub for this issue/PR.

    One is only posted once a review finished, so its presence is the completion signal. Deliberately blind to the
    verdict: see the module docstring's "Known residual gap".
    """
    try:
        from sova.work.verdict import resolve_verdict_for_pr

        verdict = await resolve_verdict_for_pr(str(issue_number), pr_number=pr_number, project_dir=project_dir)
        return verdict.get("has_sova_review", False)
    except Exception:  # noqa: BLE001 (one of three review sources; failure falls through to the others)
        log.debug("review_completed.marker_check_failed", exc_info=True)
        return False


def _has_human_approval(pr_data: dict | None) -> bool:
    """Check if a non-bot human approved the PR on GitHub.

    CodeRabbit's approval alone is not enough. ``gh pr list`` returns no author type, so bots are mostly told by their
    login, and CodeRabbit's has no suffix, hence ``DEFAULT_CODERABBIT_AUTHORS``.
    """
    if pr_data is None:
        return False
    review_decision = pr_data.get("review_decision", "")
    if review_decision != "APPROVED":
        return False

    from sova.adapters.external_reviews import DEFAULT_CODERABBIT_AUTHORS

    latest_reviews = pr_data.get("latest_reviews") or []
    for review in latest_reviews:
        if review.get("state") != "APPROVED":
            continue
        user = review.get("author", {}) or review.get("user", {}) or {}
        if is_bot_author(user) or (user.get("login") or "").lower() in DEFAULT_CODERABBIT_AUTHORS:
            continue
        return True
    return False
