"""Agent pipeline progress: step tracking and variant detection.

Separated from agent_lifecycle to isolate pipeline progress computation.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Collection
from pathlib import Path

from sova.config.loader import load_config
from sova.core.steps import (
    get_address_review_step_names,
    get_developer_step_names,
    get_planner_step_names,
    get_researcher_step_names,
    without_retired_steps,
)
from sova.utils.logging import get_logger

log = get_logger(component="dashboard.agent_progress")

DEVELOPER_PIPELINE = get_developer_step_names()
ADDRESS_REVIEW_PIPELINE = get_address_review_step_names()
RESEARCHER_PIPELINE = get_researcher_step_names()
PLANNER_PIPELINE = get_planner_step_names()

_BUILTIN_PIPELINES: dict[str, list[str]] = {
    "developer": DEVELOPER_PIPELINE,
    "address_review": ADDRESS_REVIEW_PIPELINE,
    "researcher": RESEARCHER_PIPELINE,
    "planner": PLANNER_PIPELINE,
}

# Projects may override step pipelines via [pipelines] in sova.toml, so the
# progress bar cannot assume the built-in lists. load_config() reads TOML plus
# the settings DB, which is too expensive for a per-agent polling path, hence
# the short TTL cache (config edits show up on the next expiry).
_PIPELINE_CACHE_TTL_SECONDS = 60.0
_pipeline_cache: dict[str, tuple[float, dict[str, list[str]]]] = {}


async def _resolve_pipelines(project_dir: Path | None) -> dict[str, list[str]]:
    """Return the step name lists for each variant, honouring project config.

    Falls back to the built-in pipelines when no project is known or the
    config cannot be read: progress display must never break a run listing.
    """
    if project_dir is None:
        return _BUILTIN_PIPELINES

    cache_key = str(project_dir)
    now = time.monotonic()
    cached = _pipeline_cache.get(cache_key)
    if cached is not None and now - cached[0] < _PIPELINE_CACHE_TTL_SECONDS:
        return cached[1]

    resolved = dict(_BUILTIN_PIPELINES)
    try:
        pipelines = (await asyncio.to_thread(load_config, project_dir)).pipelines
        for variant in ("developer", "address_review", "researcher"):
            configured = getattr(pipelines, variant, None)
            if configured:
                resolved[variant] = without_retired_steps(configured)
    except Exception:  # noqa: BLE001 (config may fail for many reasons (missing file, bad TOML, import errors))
        log.warning("agent_progress.pipeline_config_load_failed", project_dir=cache_key, exc_info=True)

    _pipeline_cache[cache_key] = (now, resolved)
    return resolved


# Steps that appear only in the address-review pipeline, used to recognise that
# variant from a step name alone. handoff_to_user is kept because a project can
# still configure it as the address pipeline's terminal step. A step both pipelines
# share (address_review, validate, push, ...) names neither, so a caller that has
# the run's step history passes it as ``executed_steps``.
_ADDRESS_REVIEW_ONLY = frozenset(
    {
        "ensure_worktree",
        "rebase",
        "rearrange_commits",
        "resolve_review_threads",
        "refresh_pr_body",
        "resolve_external_reviews",
        "handoff_to_user",
    }
)


def ran_address_review(executed_steps: Collection[str]) -> bool:
    """True when a run's step history is the address-review pipeline's.

    ``address_review`` alone decides only in a run that never developed: before its first push a developer run fixes
    its own review in a step of the same name.
    """
    return not _ADDRESS_REVIEW_ONLY.isdisjoint(executed_steps) or (
        "address_review" in executed_steps and "develop" not in executed_steps
    )


def on_address_review(current_step: str | None, pr_number: int | None) -> bool:
    """True when a run with no known history sits on a step of the address-review pipeline.

    A developer run has no PR yet when it reaches its own ``address_review``.
    """
    return current_step in _ADDRESS_REVIEW_ONLY or (current_step == "address_review" and pr_number is not None)


_STANDALONE_ROLES = frozenset({"reviewer"})
_RESEARCHER_ONLY = frozenset({"fetch_task", "research"})
_PLANNER_ONLY = frozenset({"scan_project", "generate_tasks", "validate_tasks"})


def _detect_pipeline(
    current_step: str | None,
    role: str | None,
    pr_number: int | None,
    pipelines: dict[str, list[str]] | None = None,
    executed_steps: Collection[str] = (),
) -> tuple[list[str], str]:
    """Return (pipeline_steps, variant_name) for the given run context.

    Defaults to the built-in step lists when no resolved pipelines are given. ``executed_steps`` (the run's step
    history) settles a step the developer and address-review pipelines share.
    """
    pipelines = pipelines or _BUILTIN_PIPELINES
    if role == "planner" or (current_step is not None and current_step in _PLANNER_ONLY):
        return pipelines["planner"], "planner"
    if role == "researcher" or (current_step is not None and current_step in _RESEARCHER_ONLY):
        return pipelines["researcher"], "researcher"

    # A project may put an address-review step in its developer pipeline: that step names neither variant.
    address_markers = _ADDRESS_REVIEW_ONLY.difference(pipelines["developer"])
    is_address_review = (
        (current_step in (None, "agent") and role == "developer" and pr_number is not None)
        or (current_step is not None and current_step in address_markers)
        or not address_markers.isdisjoint(executed_steps)
        or ("address_review" in executed_steps and "develop" not in executed_steps)
        # A developer run cannot hold a PR before it has run a step, so a PR with no history, sitting on an
        # address-review step the project's developer pipeline also names, is the address-review run just started.
        or (
            role == "developer"
            and pr_number is not None
            and not executed_steps
            and on_address_review(current_step, pr_number)
        )
    )
    if is_address_review:
        return pipelines["address_review"], "address_review"

    return pipelines["developer"], "developer"


async def get_step_progress(
    current_step: str | None,
    *,
    role: str | None = None,
    pr_number: int | None = None,
    project_dir: Path | None = None,
    executed_steps: Collection[str] = (),
) -> dict:
    """Compute step index from current_step name.

    Uses role+pr_number only when current_step is None or "agent" (the
    dashboard outer-process TaskRun sentinel). WorkflowEngine TaskRuns
    progress through real step names and acquire pr_number mid-pipeline
    via _sync_task_run_context, so gating on current_step avoids false
    positives for developer runs that created a PR.

    Pass project_dir to honour a project's [pipelines] config overrides;
    without it the built-in step lists are used. Pass executed_steps (the
    run's step names so far) to tell the address-review pipeline from the
    developer one on a step both share.
    """
    is_command = role is not None and (role.startswith("command:") or role in _STANDALONE_ROLES)
    if is_command:
        return {
            "step_index": 0,
            "total_steps": 1,
            "steps": ["running"],
            "pipeline_variant": "command",
        }

    pipeline, variant = _detect_pipeline(
        current_step, role, pr_number, await _resolve_pipelines(project_dir), executed_steps
    )

    if current_step is None or current_step == "agent":
        idx = 0
    else:
        try:
            idx = pipeline.index(current_step)
        except ValueError:
            idx = 0

    return {
        "step_index": idx,
        "total_steps": len(pipeline),
        "steps": pipeline,
        "pipeline_variant": variant,
    }
