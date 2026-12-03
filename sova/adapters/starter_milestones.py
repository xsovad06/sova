"""Starter milestones: the default phase milestones a new project gets on its tracker.

``sova install`` and the dashboard setup wizard both create them through ``create_starter_milestones()``,
which skips any title the tracker already has.
"""

from __future__ import annotations

from pathlib import Path

from sova.config.loader import load_config
from sova.utils.logging import get_logger

log = get_logger(component="dashboard.setup")

DEFAULT_PHASE_TITLES = [
    "Phase 1: Now",
    "Phase 2: Next",
    "Phase 3: Later",
    "Phase 4: Future",
]

DEFAULT_PHASE_DESCRIPTIONS = [
    "Current sprint work",
    "Backlog - next sprint",
    "Future enhancements",
    "Long-term vision",
]


async def create_starter_milestones(
    project_dir: Path,
    titles: list[str] | None = None,
) -> dict:
    """Create default phase milestones on the tracker, skipping existing ones.

    Returns a dict with created, skipped, and failed lists.
    """
    from sova.adapters import create_adapter

    effective_titles = list(DEFAULT_PHASE_TITLES) if titles is None else titles

    try:
        cfg = load_config(project_dir)
    except (FileNotFoundError, ValueError, KeyError) as e:
        return {"status": "error", "detail": f"Failed to load config: {e}"}

    try:
        adapter = create_adapter(cfg)
    except ValueError as e:
        return {"status": "error", "detail": str(e)}

    try:
        existing = await adapter.list_milestones(state="all")
    except Exception as e:  # noqa: BLE001 (adapter raises AdapterError/ValueError too; stay fail-open)
        log.warning("create_starter_milestones.list_failed", exc_info=True)
        return {"status": "error", "detail": f"Failed to list milestones: {e}"}

    existing_titles = {m.title for m in existing}

    created: list[str] = []
    skipped: list[str] = []
    failed: list[dict[str, str]] = []

    for i, title in enumerate(effective_titles):
        if title in existing_titles:
            skipped.append(title)
            continue
        try:
            desc = DEFAULT_PHASE_DESCRIPTIONS[i] if i < len(DEFAULT_PHASE_DESCRIPTIONS) else ""
            await adapter.create_milestone(title=title, description=desc)
            created.append(title)
        except Exception as e:  # noqa: BLE001 (adapter raises AdapterError/ValueError too; stay fail-open)
            log.warning("setup.milestone_create_failed", title=title, exc_info=True)
            failed.append({"title": title, "error": str(e)})

    return {
        "status": "ok",
        "created": created,
        "skipped": skipped,
        "failed": failed,
    }
