"""Commands API router: the command catalog the Commands page lists and opens."""

from __future__ import annotations

from typing import Any
from urllib.parse import quote

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import RedirectResponse

from sova.config.context import resolve_project_dir_or_none
from sova.dashboard.services import command_catalog_service
from sova.runs.pool import get_default_project_dir

router = APIRouter(prefix="/commands", tags=["commands"])
# The paths the catalog had under the removed Roles router, redirected for one release.
moved_router = APIRouter(prefix="/roles/commands", tags=["commands"])
_MOVED: dict[int | str, dict[str, Any]] = {301: {"description": "Moved to /commands"}}


@router.get("")
async def list_commands() -> dict[str, list[dict[str, Any]]]:
    """List available commands with content, install path, and drift metadata."""
    pdir = _resolve_commands_project_dir()
    commands = command_catalog_service.get_available_commands(pdir)
    return {"commands": commands}


@router.get("/{name}", responses={404: {"description": "Command not found"}})
async def get_command(name: str) -> dict[str, Any]:
    """Get a single command by name."""
    pdir = _resolve_commands_project_dir()
    cmd = command_catalog_service.get_command_detail(name, pdir)
    if cmd is None:
        raise HTTPException(status_code=404, detail=f"Command not found: {name}")
    return cmd


@moved_router.get("", status_code=301, responses=_MOVED)
async def list_commands_moved(request: Request) -> RedirectResponse:
    """The old list path: redirect to ``/commands`` under the same API prefix."""
    return _moved_to_commands(request)


@moved_router.get("/{name}", status_code=301, responses=_MOVED)
async def get_command_moved(request: Request, name: str) -> RedirectResponse:
    """The old detail path: redirect to ``/commands/{name}`` under the same API prefix."""
    return _moved_to_commands(request, f"/{quote(name, safe='')}")


def _moved_to_commands(request: Request, suffix: str = "") -> RedirectResponse:
    api_prefix = request.url.path.rsplit("/roles/commands", 1)[0]
    return RedirectResponse(url=f"{api_prefix}/commands{suffix}", status_code=301)


def _resolve_commands_project_dir() -> str | None:
    """The active project directory as a string, or ``None`` when no project is selected.

    ``None`` is meaningful to ``command_catalog_service``: it serves the canonical command catalog with no
    project drift metadata. The cwd is therefore not a fallback here, or a dashboard started from
    an unrelated directory that has its own ``.claude/commands/`` would serve those as the project's.
    """
    pdir = resolve_project_dir_or_none(default_project_dir=get_default_project_dir())
    return str(pdir) if pdir is not None else None
