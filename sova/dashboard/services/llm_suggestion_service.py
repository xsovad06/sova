"""Launch-modal suggestions and model checks: complexity tier, model suggestion, and model validation.

The complexity and suitability halves of the launch modal degrade to partial data on purpose (a warning or a
suggestion must never fail the modal), so their broad handlers stay. The model validators raise
``ModelOverrideError`` carrying the HTTP status and detail the route reports.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, TypedDict

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

from sova.config.loader import load_config
from sova.dashboard.services.work_item_service import load_classification_graph
from sova.db.session import get_session
from sova.runs.validation import classify_for_launch
from sova.supervisor.suitability import AGENT_ELIGIBLE_MODES, Suitability
from sova.utils.logging import get_logger

log = get_logger(component="dashboard.llm_suggestion")


class ComplexitySuitability(TypedDict):
    """The launch modal's suitability warning: the issue's mode and the reasons behind it."""

    mode: str
    reasons: list[dict[str, Any]]


class IssueComplexityResponse(TypedDict):
    """``GET /agents/issue/{issue_number}/complexity``: the tier, the model it routes to, and any warning."""

    complexity: str
    suggested_model: str
    suggested_model_id: str
    reason: str
    confirm_model: str
    suitability: ComplexitySuitability | None


# The launch modal's warning waits this long for the tracker, the dependency graph and the classification
# together, and the tier this long for the tracker, so a slow tracker delays the modal by at most this and costs
# only the warning and the issue-based tier.
_SUITABILITY_DISPLAY_TIMEOUT_S = 5.0


class ModelOverrideError(Exception):
    """A model or internal LLM model override the run cannot honor; ``status_code`` is the HTTP status to report."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


async def _fetch_task_or_none(cfg: Any, issue_number: str) -> Any:
    """The tracker issue for the launch modal, or None (logged) when it cannot be read."""
    from sova.adapters import create_adapter

    try:
        return await create_adapter(cfg).get_task(issue_number)
    except Exception:  # noqa: BLE001 (complexity assessment falls back to the moderate tier)
        log.debug("complexity.task_fetch_failed", issue=issue_number, exc_info=True)
        return None


async def _display_suitability(
    issue_number: str, role: str | None, project_dir: Path, cfg: Any, task_future: asyncio.Future
) -> Suitability | None:
    """The issue's classification for the launch modal, dependencies included, or None when unknown.

    Shares the complexity step's task fetch (*task_future*), shielded so this wait running out does not cancel it.
    Without a dependency graph the classification uses labels only, rather than fail closed to a `blocked` that says
    nothing about the issue.
    """
    try:
        async with asyncio.timeout(_SUITABILITY_DISPLAY_TIMEOUT_S):
            task = await asyncio.shield(task_future)
            if task is None:
                return None
            graph = await load_classification_graph(project_dir)
            return await classify_for_launch(
                issue_number,
                role,
                project_dir,
                task=task,
                cfg=cfg,
                graph=graph,
                timeout_s=_SUITABILITY_DISPLAY_TIMEOUT_S,
            )
    except TimeoutError:
        log.warning("complexity.suitability_timed_out", issue=issue_number, timeout_s=_SUITABILITY_DISPLAY_TIMEOUT_S)
        return None
    except Exception:  # noqa: BLE001 (a warning must never fail the launch modal)
        log.warning("complexity.suitability_failed", issue=issue_number, exc_info=True)
        return None


async def _task_within_display_timeout(task_future: asyncio.Future) -> Any:
    """The tracker issue if it arrives within ``_SUITABILITY_DISPLAY_TIMEOUT_S``, else None (the tier falls back).

    Shielded, so giving up here does not cancel the fetch the suitability warning still shares.
    """
    try:
        return await asyncio.wait_for(asyncio.shield(task_future), _SUITABILITY_DISPLAY_TIMEOUT_S)
    except TimeoutError:
        log.warning("complexity.task_fetch_timed_out", timeout_s=_SUITABILITY_DISPLAY_TIMEOUT_S)
        return None


async def _resolve_tier(issue_number: str, project_dir: Path | None, task: Any) -> str:
    """The issue's tier for the launch modal: AssessStep's answer when *task* was read, else a fallback.

    Without the issue, the spec's rating still answers, then triage's stored assessment, then moderate. Each
    fallback is only a suggestion, so a failure moves on to the next rather than failing the modal.
    """
    from sova.core.issue_tier import resolve_issue_tier, spec_tier
    from sova.llm.complexity import ComplexityTier

    if task is not None:
        try:
            resolved = await asyncio.to_thread(
                resolve_issue_tier,
                issue_number,
                title=task.title,
                body=task.body or "",
                labels=list(task.labels or []),
                project_dir=project_dir,
            )
            return resolved.tier.value
        except Exception:  # noqa: BLE001 (a suggestion must never fail the launch modal)
            log.warning("complexity.resolve_failed", issue=issue_number, exc_info=True)
    try:
        from_spec = await asyncio.to_thread(spec_tier, issue_number, project_dir)
    except Exception:  # noqa: BLE001 (a suggestion must never fail the launch modal)
        log.warning("complexity.spec_tier_failed", issue=issue_number, exc_info=True)
        from_spec = None
    if from_spec is not None:
        return from_spec.value
    return await _recorded_tier(issue_number, project_dir) or ComplexityTier.MODERATE.value


async def _recorded_tier(issue_number: str, project_dir: Path | None) -> str | None:
    """Triage's latest stored tier for the issue, or None when there is none or the lookup fails."""
    from sova.db.models import TaskAssessmentRecord

    try:
        async with await get_session(project_dir) as session:
            return (
                await session.execute(
                    select(TaskAssessmentRecord.estimated_complexity)
                    .where(
                        TaskAssessmentRecord.issue_number == issue_number,
                        # A /find-task suitability row stores no tier and must not hide triage's older one.
                        TaskAssessmentRecord.estimated_complexity != "",
                    )
                    .order_by(TaskAssessmentRecord.assessed_at.desc())
                    .limit(1)
                )
            ).scalar_one_or_none()
    except (SQLAlchemyError, OSError):
        log.warning("complexity.assessment_lookup_failed", issue=issue_number, exc_info=True)
        return None


async def get_issue_complexity(issue_number: str, role: str | None = None) -> IssueComplexityResponse:
    """Return complexity tier and suggested model for an issue.

    The tier is the one AssessStep will route the run by (``resolve_issue_tier()``). When the issue cannot be read, the
    spec's rating still answers, then the latest TaskAssessmentRecord (triage's), then moderate.

    ``suitability`` is set only when the issue is anything but autonomous or unclassified, so the modal can warn before
    the start. It is resolved concurrently under ``_SUITABILITY_DISPLAY_TIMEOUT_S``, so a slow tracker costs at most
    that. A triage or reviewer run is never refused, so it is null when *role*, or without one the role the dispatcher
    would pick, is one of those.
    """
    from sova.config.context import resolve_project_dir_or_none
    from sova.llm.complexity import ComplexityTier
    from sova.llm.routing import route_model
    from sova.runs.pool import get_default_project_dir

    # The single-project default counts: a dashboard started for a project elsewhere must read that project.
    project_dir = resolve_project_dir_or_none(default_project_dir=get_default_project_dir())
    cfg = load_config(project_dir)

    # One tracker read serves the tier and the suitability warning.
    task_future = asyncio.ensure_future(_fetch_task_or_none(cfg, issue_number))
    suitability_future = asyncio.ensure_future(_display_suitability(issue_number, role, project_dir, cfg, task_future))
    try:
        complexity_str = await _resolve_tier(issue_number, project_dir, await _task_within_display_timeout(task_future))
        suitability = await suitability_future
    finally:
        for pending in (suitability_future, task_future):
            if not pending.done():
                pending.cancel()

    try:
        tier = ComplexityTier(complexity_str)
    except ValueError:
        log.debug("complexity.invalid_db_value", value=complexity_str, issue=issue_number)
        tier = ComplexityTier.MODERATE
    model_alias, reason = route_model(tier, llm_config=cfg.llm)

    # The runtime catalog lists concrete IDs, never a bare tier alias, so the modal can preselect the suggestion only
    # once it is resolved. An alias left unresolved matches nothing, which is "no override".
    try:
        from sova.llm.client import resolve_alias

        suggested_model_id = resolve_alias(model_alias, cfg.llm)
    except Exception:  # noqa: BLE001 (a suggestion must never fail the launch modal)
        log.debug("complexity.resolve_alias_failed", alias=model_alias, exc_info=True)
        suggested_model_id = model_alias

    warn = suitability is not None and suitability.mode not in AGENT_ELIGIBLE_MODES

    # No option list: the modal's Model select comes from runtime-layer discovery (GET
    # /api/models/available?layer=runtime).
    return {
        "complexity": tier.value,
        "suggested_model": model_alias,
        "suggested_model_id": suggested_model_id,
        "reason": reason,
        "confirm_model": cfg.dashboard.confirm_model,
        "suitability": {"mode": suitability.mode.value, "reasons": suitability.reasons} if warn else None,
    }


async def validate_llm_model_override(role: str | None, model_id: str) -> None:
    """Reject an override the run could not honor, before anything is spawned.

    Checked against a fresh read of the ``layer="llm"`` discovery the modal used, so an ID that stopped being valid
    since the page load is caught here.

    A ``source: "curated"`` answer is no catalog to validate against: it is the Anthropic-only static fallback for a
    provider that is unauthenticated, misconfigured or timed out, so it would let an ID through that the configured
    provider cannot serve.

    Raises ``ModelOverrideError`` (400 for a bad role or unknown ID, 503 when discovery cannot verify it).
    """
    from sova.config.context import resolve_project_dir
    from sova.runs.lifecycle import llm_model_override_role_error
    from sova.runs.pool import get_default_project_dir
    from sova.settings import model_catalog

    role_error = llm_model_override_role_error(role)
    if role_error:
        raise ModelOverrideError(400, role_error)

    try:
        available = await model_catalog.get_available_models(
            resolve_project_dir(default_project_dir=get_default_project_dir()), layer="llm"
        )
    except Exception as exc:  # noqa: BLE001 (any discovery failure means the override cannot be verified)
        log.warning("agents.llm_model_override_discovery_failed", model=model_id, exc_info=True)
        raise ModelOverrideError(
            503, "Could not verify the internal LLM model override: model discovery is unavailable"
        ) from exc

    if available.get("source") == "curated":
        log.warning("agents.llm_model_override_discovery_curated", model=model_id)
        raise ModelOverrideError(
            503,
            "Could not verify the internal LLM model override: the current provider's model "
            "discovery is unavailable (serving a curated fallback list)",
        )

    known_ids = {entry.get("id") for entry in available.get("models", [])}
    if model_id not in known_ids:
        raise ModelOverrideError(
            400,
            f"Unknown internal LLM model {model_id!r}: not offered by the current provider's model discovery",
        )


async def validate_runtime_model(model_id: str) -> None:
    """Reject a runtime model the run could not honor, before anything is spawned.

    ``validate_llm_model_override()`` for ``layer="runtime"``. A runtime that ignores the caller's model (Codex) is a
    400, not a silent no-op; an ``"unavailable"`` catalog vouches for no ID, so it is a 503 like a failed fetch.
    """
    from sova.config.context import resolve_project_dir
    from sova.runs.pool import get_default_project_dir
    from sova.settings import model_catalog

    try:
        available = await model_catalog.get_available_models(
            resolve_project_dir(default_project_dir=get_default_project_dir()), layer="runtime"
        )
    except Exception as exc:  # noqa: BLE001 (any discovery failure means the model cannot be verified)
        log.warning("agents.runtime_model_discovery_failed", model=model_id, exc_info=True)
        raise ModelOverrideError(503, "Could not verify the runtime model: model discovery is unavailable") from exc

    if available.get("source") == "unavailable":
        log.warning("agents.runtime_model_discovery_unavailable", model=model_id)
        raise ModelOverrideError(
            503, "Could not verify the runtime model: the agent runtime is unavailable or unauthenticated"
        )
    if available.get("honours_model_override") is False:
        raise ModelOverrideError(
            400, f"The {available.get('provider_identity')} runtime does not support choosing a model"
        )
    known_ids = {entry.get("id") for entry in available.get("models", [])}
    if model_id not in known_ids:
        raise ModelOverrideError(400, f"Unknown runtime model {model_id!r}: not in the active runtime's catalog")
