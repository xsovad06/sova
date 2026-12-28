"""Workflow step registry.

Provides the built-in ordered step lists for each pipeline variant, a
name-to-class registry (STEP_REGISTRY), and builders that turn user-configured
step name lists into instantiated pipelines.

Allowed imports: sova.core, sova.work, sova.llm, sova.git, sova.ipc, sova.adapters, sova.db, sova.config, sova.utils.
Outside the layers contract (import-linter does not check these): sova.commands.
"""

from __future__ import annotations

from sova.core.steps.address_external_findings import AddressExternalFindingsStep
from sova.core.steps.address_review import AddressReviewStep
from sova.core.steps.address_sonarcloud_findings import AddressSonarCloudFindingsStep
from sova.core.steps.assess import AssessStep
from sova.core.steps.base import BaseStep
from sova.core.steps.capture_baseline import CaptureBaselineStep
from sova.core.steps.check_new_code import CheckNewCodeRulesStep, CheckNewCodeStep
from sova.core.steps.commit import CommitStep
from sova.core.steps.confidence_score import ConfidenceScoreStep
from sova.core.steps.create_pr import CreatePRStep
from sova.core.steps.create_worktree import WorktreeStep
from sova.core.steps.develop import DevelopStep
from sova.core.steps.ensure_worktree import EnsureWorktreeStep
from sova.core.steps.fetch_task import FetchTaskStep
from sova.core.steps.generate_tasks import GenerateTasksStep
from sova.core.steps.handoff_to_reviewer import HandoffToReviewerStep
from sova.core.steps.handoff_to_user import HandoffToUserStep
from sova.core.steps.monitor_ci import MonitorCIStep
from sova.core.steps.post_review_summary import PostReviewSummaryStep
from sova.core.steps.push import PushStep
from sova.core.steps.rearrange_commits import RearrangeCommitsStep
from sova.core.steps.rebase import RebaseStep
from sova.core.steps.refresh_pr_body import RefreshPrBodyStep
from sova.core.steps.research import ResearchStep
from sova.core.steps.resolve_external_reviews import ResolveExternalReviewsStep
from sova.core.steps.resolve_review_threads import ResolveReviewThreadsStep
from sova.core.steps.revalidate import RevalidateStep
from sova.core.steps.review import ReviewStep
from sova.core.steps.scan_project import ScanProjectStep
from sova.core.steps.spec import SpecStep
from sova.core.steps.sync import SyncStep
from sova.core.steps.validate import ValidateStep
from sova.core.steps.validate_tasks import ValidateTasksStep
from sova.core.steps.wait_for_external_reviews import WaitForExternalReviewsStep
from sova.utils.logging import get_logger

log = get_logger(component="core.steps")


def get_developer_steps() -> list[BaseStep]:
    """Return the ordered step list for the Developer pipeline.

    ``review`` runs the reviewer's own review on the local diff and ``address_review`` fixes what it found, both
    before the first push, so the reviewer that the final handoff starts is a re-review.
    """
    return [
        SyncStep(),
        AssessStep(),
        WorktreeStep(),
        CaptureBaselineStep(),
        DevelopStep(),
        CheckNewCodeStep(),
        CheckNewCodeRulesStep(),
        CommitStep(),
        ValidateStep(),
        ReviewStep(),
        AddressReviewStep(),
        RevalidateStep(),
        PushStep(),
        CreatePRStep(),
        PostReviewSummaryStep(),
        WaitForExternalReviewsStep(),
        AddressExternalFindingsStep(),
        MonitorCIStep(),
        AddressSonarCloudFindingsStep(),
        ConfidenceScoreStep(),
        HandoffToReviewerStep(),
    ]


def get_address_review_steps() -> list[BaseStep]:
    """Return the step list for a Developer respawned to address review findings.

    Picks up from the review findings, fixes them, pushes, and hands off
    to the Reviewer for a re-review of the new head, so the loop reaches an
    approving verdict (which the sova_reviewed integration gate requires)
    without a human click. The reviewer -> developer direction is bounded by
    pipeline.max_address_review_cycles; a project that wants the old manual
    stop can set [pipelines] address_review to end with handoff_to_user.
    """
    return [
        EnsureWorktreeStep(),
        RebaseStep(),
        AddressReviewStep(),
        RearrangeCommitsStep(),
        ValidateStep(),
        PushStep(),
        ResolveReviewThreadsStep(),
        RefreshPrBodyStep(),
        MonitorCIStep(),
        AddressSonarCloudFindingsStep(),
        ResolveExternalReviewsStep(),
        HandoffToReviewerStep(),
    ]


def get_researcher_steps() -> list[BaseStep]:
    """Return the ordered step list for the Researcher pipeline.

    Fetches the task, runs codebase research via the /research command, and writes the spec. No worktree or git
    operations.
    """
    return [
        FetchTaskStep(),
        ResearchStep(),
        SpecStep(),
    ]


def get_researcher_step_names() -> list[str]:
    """Return the ordered step name list for the Researcher pipeline."""
    return [s.name for s in get_researcher_steps()]


def get_developer_step_names() -> list[str]:
    """Return the ordered step name list for the Developer pipeline."""
    return [s.name for s in get_developer_steps()]


def get_address_review_step_names() -> list[str]:
    """Return the ordered step name list for the address-review pipeline."""
    return [s.name for s in get_address_review_steps()]


def get_planner_steps() -> list[BaseStep]:
    """Return the ordered step list for the Planner pipeline."""
    return [
        ScanProjectStep(),
        GenerateTasksStep(),
        ValidateTasksStep(),
    ]


def get_planner_step_names() -> list[str]:
    """Return the ordered step name list for the Planner pipeline."""
    return [s.name for s in get_planner_steps()]


STEP_REGISTRY: dict[str, type[BaseStep]] = {
    step_cls.name: step_cls
    for step_cls in (
        AddressExternalFindingsStep,
        AddressReviewStep,
        AddressSonarCloudFindingsStep,
        AssessStep,
        CaptureBaselineStep,
        CheckNewCodeRulesStep,
        CheckNewCodeStep,
        CommitStep,
        ConfidenceScoreStep,
        CreatePRStep,
        WorktreeStep,
        DevelopStep,
        EnsureWorktreeStep,
        FetchTaskStep,
        GenerateTasksStep,
        HandoffToReviewerStep,
        HandoffToUserStep,
        MonitorCIStep,
        PostReviewSummaryStep,
        PushStep,
        RearrangeCommitsStep,
        RebaseStep,
        RefreshPrBodyStep,
        ResearchStep,
        ResolveExternalReviewsStep,
        ResolveReviewThreadsStep,
        RevalidateStep,
        ReviewStep,
        ScanProjectStep,
        SpecStep,
        SyncStep,
        ValidateStep,
        ValidateTasksStep,
        WaitForExternalReviewsStep,
    )
}

# Steps a stored run or a ``pipelines.*`` setting may still name, with the step a run stopped at one continues after:
# None is wherever its completed steps end, which is right for a step that did nothing.
RETIRED_STEPS: dict[str, str | None] = {"simplify": "develop", "self_review": "develop", "extract_memory": None}

# The pre-push review and the steps that work on its findings.
_PRE_PUSH_REVIEW_STEPS = frozenset({"review", "address_review", "revalidate"})

# Ordering constraints: (earlier_step, later_step). Both steps must be present
# in the pipeline for the constraint to apply; violated constraints produce
# non-fatal warnings from validate_pipeline().
_ORDERING_CONSTRAINTS: tuple[tuple[str, str], ...] = (
    ("create_worktree", "develop"),
    ("develop", "check_new_code"),
    ("check_new_code", "commit"),
    ("check_new_code", "check_new_code_rules"),
    ("check_new_code_rules", "commit"),
    ("commit", "review"),
    ("review", "address_review"),
    ("address_review", "revalidate"),
    ("address_review", "push"),
    ("revalidate", "push"),
    ("commit", "push"),
    ("push", "create_pr"),
    ("create_pr", "post_review_summary"),
    ("push", "refresh_pr_body"),
    ("push", "resolve_review_threads"),
    ("monitor_ci", "address_sonarcloud_findings"),
)


def build_pipeline(step_names: list[str]) -> list[BaseStep]:
    """Instantiate a pipeline from an ordered list of step names.

    Raises ValueError listing available step names if any name is unknown,
    or listing duplicated names if any step appears more than once.
    """
    unknown = [name for name in step_names if name not in STEP_REGISTRY]
    if unknown:
        available = ", ".join(sorted(STEP_REGISTRY))
        raise ValueError(f"Unknown pipeline step(s): {', '.join(unknown)}. Available steps: {available}")
    dupes = sorted({name for name in step_names if step_names.count(name) > 1})
    if dupes:
        raise ValueError(f"Duplicate pipeline step(s): {', '.join(dupes)}")
    return [STEP_REGISTRY[name]() for name in step_names]


def validate_pipeline(step_names: list[str]) -> list[str]:
    """Check ordering constraints (and the address cycle's record step) and return warning messages.

    Unknown step names are not checked here; build_pipeline() raises for
    those. Ordering violations are non-fatal (logged, not raised).
    """
    warnings: list[str] = []
    for earlier, later in _ORDERING_CONSTRAINTS:
        if earlier not in step_names or later not in step_names:
            continue
        if step_names.index(earlier) > step_names.index(later):
            warnings.append(f"step '{earlier}' should come before '{later}'")
    if "review" in step_names:
        # The findings of a pre-push review need all three: without them it costs a review nobody acts on, or the
        # reviewer after CI cannot tell what was already reviewed.
        missing = [name for name in ("address_review", "revalidate", "post_review_summary") if name not in step_names]
        if missing:
            warnings.append(f"step 'review' without {', '.join(repr(name) for name in missing)}")
    elif "address_review" in step_names and "resolve_review_threads" not in step_names:
        # An override persisted before the step existed: resolve_external_reviews falls back to posting the
        # sova-addressed marker (so the budget still counts the cycle), but only after CI, so a CI timeout
        # strands the threads and the marker.
        warnings.append(
            "step 'address_review' without 'resolve_review_threads': threads are resolved and the "
            "sova-addressed marker is posted only by 'resolve_external_reviews' after CI (or never, without "
            "it); add 'resolve_review_threads' after 'push'"
        )
    return warnings


def without_retired_steps(step_names: list[str]) -> list[str]:
    """*step_names* without the steps this version removed (``RETIRED_STEPS``)."""
    return [name for name in step_names if name not in RETIRED_STEPS]


def resumed_steps(
    completed: frozenset[str],
    resume_step: str,
    step_names: tuple[str, ...],
    *,
    review_recorded: bool = True,
    fixes_recorded: bool = True,
) -> frozenset[str]:
    """The *completed* steps a resumed run may skip in the pipeline *step_names*, given where it stopped.

    A run stopped at a removed step that edited the code runs again from the step after the one it followed, since
    what came next may have been checked before those edits. A run that completed ``push`` skips the pre-push review
    with its fixes and second validation: the code it would review is on the PR's branch already. An attempted push
    proves nothing. Before that push, a completed review whose record was lost (*review_recorded* is False: the run
    was killed between storing the step and its findings) runs again, with the steps that depend on it. So does a
    completed ``address_review`` whose decisions were lost the same way (*fixes_recorded* is False).
    """
    anchor = RETIRED_STEPS.get(resume_step)
    if anchor in step_names:
        completed -= set(step_names[step_names.index(anchor) + 1 :])
    if "review" in step_names:
        if "push" in completed:
            completed |= _PRE_PUSH_REVIEW_STEPS
        elif "review" in completed and not review_recorded:
            log.warning("pipeline.review_record_lost", resume_step=resume_step)
            completed -= _PRE_PUSH_REVIEW_STEPS
        elif "address_review" in completed and not fixes_recorded:
            log.warning("pipeline.review_decisions_lost", resume_step=resume_step)
            completed -= _PRE_PUSH_REVIEW_STEPS - {"review"}
    return completed


def build_configured_pipeline(default_names: list[str], configured_names: list[str]) -> list[BaseStep]:
    """Build a pipeline from user-configured step names, falling back to defaults when empty.

    Ordering warnings and a removed step's name are logged (non-fatal); unknown step names raise via
    build_pipeline().
    """
    retired = [name for name in configured_names if name in RETIRED_STEPS]
    if retired:
        log.warning("pipeline.retired_steps_ignored", steps=retired)
    # A list naming only removed steps is as good as unset: never an empty pipeline.
    names = without_retired_steps(configured_names) or default_names
    for warning in validate_pipeline(names):
        log.warning("pipeline.ordering_warning", warning=warning)
    return build_pipeline(names)
