"""Models API: read-only LLM/runtime model enumeration."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, HTTPException

from sova.config.context import resolve_project_dir
from sova.runs.pool import get_default_project_dir
from sova.settings import model_catalog
from sova.settings.model_catalog import AvailableModelsResponse
from sova.utils.logging import get_logger

router = APIRouter(prefix="/models")
log = get_logger(component="dashboard.models")


@router.get(
    "/available",
    responses={
        429: {"description": "Refresh rate limit exceeded"},
        503: {"description": "Model enumeration unavailable"},
    },
)
async def available_models(layer: Literal["llm", "runtime"], refresh: bool = False) -> AvailableModelsResponse:
    project_dir = resolve_project_dir(default_project_dir=get_default_project_dir())
    try:
        return await model_catalog.get_available_models(project_dir, layer=layer, refresh=refresh)
    except model_catalog.ModelsRefreshRateLimitedError as exc:
        raise HTTPException(
            status_code=429,
            detail=f"Refresh rate-limited; retry after {exc.retry_after_seconds}s",
            headers={"Retry-After": str(exc.retry_after_seconds)},
        ) from exc
    except Exception as exc:  # noqa: BLE001 (enumeration calls provider SDKs and the network: any failure is an upstream outage, a 503)
        log.warning("models.available.error", exc_info=True)
        raise HTTPException(status_code=503, detail="Failed to fetch available models") from exc
