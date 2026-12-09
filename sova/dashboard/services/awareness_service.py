"""Async wrapper around BriefingService and the awareness provider registry.

Owns briefing serialization for every consumer: the `/api/briefing` page
endpoints and the activity feed's briefing card.
"""

from __future__ import annotations

import asyncio
from collections.abc import Collection
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from sova.awareness import create_providers
from sova.awareness.base import AwarenessItem, AwarenessProvider
from sova.awareness.briefing import BriefingService
from sova.awareness.rendering.models import Briefing
from sova.config.loader import load_config
from sova.config.models import AwarenessConfig
from sova.db.models import DISMISSED_PROVIDER_MAX, DismissedItem
from sova.db.session import ProjectNotResolvedError, get_session
from sova.runs.pool import get_default_project_dir
from sova.utils.logging import get_logger

log = get_logger(component="dashboard.awareness")

# Id to provider of every item the most recently generated briefing showed, per project, so a dismiss records the
# provider that showed the item and logs an id that was never shown (stale client, garbage input) instead of silently
# succeeding. Process memory only: the dismissals themselves are DismissedItem rows in the project's database.
_known_items: dict[str, dict[str, str]] = {}


def _project_key(project_dir: Path | None) -> str:
    """Resolve a stable per-project key for the ids the last briefing showed."""
    resolved = project_dir or get_default_project_dir()
    return str(resolved.resolve()) if resolved else "__default__"


def _get_providers(project_dir: Path | None) -> list[AwarenessProvider]:
    """Instantiate configured providers for the project, or [] if unconfigured."""
    cfg = load_config(project_dir or get_default_project_dir())
    if not cfg.awareness.enabled or not cfg.awareness.providers:
        return []
    try:
        # create_providers() already catches per-provider constructor failures
        # (logs + skips that provider); this guards the call itself so a
        # malformed cfg.awareness object can't take down the whole page.
        return create_providers(cfg.awareness)
    except Exception:  # noqa: BLE001 (a malformed provider config must degrade, never crash the page)
        log.warning("create_providers_failed", exc_info=True)
        return []


def is_awareness_enabled(project_dir: Path | None) -> bool:
    """Whether awareness is enabled for the project, used to gate the nav item.

    Fails closed (False) on any config error so a broken/missing config never
    crashes page rendering, just hides the nav entry.
    """
    try:
        cfg = load_config(project_dir or get_default_project_dir())
    except Exception:  # noqa: BLE001 (fails closed so a broken config only hides the nav item)
        return False
    return bool(cfg.awareness.enabled)


async def get_briefing(project_dir: Path | None, *, since: datetime | None = None) -> dict[str, Any]:
    """Generate and serialize a full briefing for the given project.

    Returns an empty-but-valid briefing when awareness is disabled or no
    providers are configured, so callers can render an empty state instead
    of an error.
    """
    providers = _get_providers(project_dir)
    if not providers:
        return empty_briefing()

    briefing = await BriefingService(providers).generate_briefing(since=since)
    _known_items[_project_key(project_dir)] = {
        i.id: i.provider for i in (*briefing.attention_items, *briefing.informational_items, *briefing.schedule)
    }
    # Read after the provider fetch, so no session is held open across the network calls.
    dismissed = await _active_dismissals(project_dir)
    # Unreadable dismissals hide nothing rather than failing the briefing (issue #390: a dismiss storage failure must
    # not break briefing rendering), so a locked database shows dismissed items again until it recovers.
    return serialize_briefing(
        briefing,
        display_names={p.name: p.display_name for p in providers},
        dismissed=dismissed if dismissed is not None else (),
    )


async def _active_dismissals(project_dir: Path | None) -> frozenset[str] | None:
    """Ids of this project's unexpired dismissals, or None when the table could not be read."""
    now = datetime.now(timezone.utc)
    try:
        async with await get_session(project_dir=project_dir) as session:
            result = await session.execute(select(DismissedItem.item_id).where(DismissedItem.expires_at > now))
            return frozenset(result.scalars())
    except (SQLAlchemyError, OSError, ProjectNotResolvedError):
        log.warning("briefing.dismissals_unreadable", exc_info=True)
        return None


async def get_provider_statuses(project_dir: Path | None) -> list[dict[str, Any]]:
    """Return health status for each configured provider, without fetching items."""
    providers = _get_providers(project_dir)
    if not providers:
        return []

    results = await asyncio.gather(*(p.health_check() for p in providers), return_exceptions=True)
    statuses: list[dict[str, Any]] = []
    for provider, result in zip(providers, results):
        if isinstance(result, BaseException):
            log.warning("provider_health_check_failed", provider=provider.name, error=str(result))
            ok, message = False, str(result)
        else:
            ok, message = result
        statuses.append({"name": provider.name, "display_name": provider.display_name, "ok": ok, "message": message})
    return statuses


async def _write_dismissal(
    project_dir: Path | None, item_id: str, provider: str, now: datetime, expires_at: datetime
) -> None:
    """Delete expired rows and upsert the item's row in one transaction.

    Two requests dismissing the same new item can both find no row; the unique index rejects the second insert,
    which is then retried as an update of the row the first one wrote.
    """
    for attempt in range(2):
        try:
            async with await get_session(project_dir=project_dir) as session:
                await session.execute(delete(DismissedItem).where(DismissedItem.expires_at <= now))
                row = (
                    await session.execute(select(DismissedItem).where(DismissedItem.item_id == item_id))
                ).scalar_one_or_none()
                if row is None:
                    session.add(
                        DismissedItem(item_id=item_id, provider=provider, dismissed_at=now, expires_at=expires_at)
                    )
                else:
                    row.provider, row.dismissed_at, row.expires_at = provider, now, expires_at
                await session.commit()
            return
        except IntegrityError:
            if attempt:
                raise


def _expiry_days(project_dir: Path | None) -> int:
    """The project's `awareness.dismiss_expiry_days`, or the default when its config cannot be loaded.

    Synchronous on purpose: `load_config()` is cached, and an await before the shielded write would let a cancelled
    request skip the dismissal.
    """
    try:
        config = load_config(project_dir or get_default_project_dir())
    except Exception:  # noqa: BLE001 (a bad stored config must not block a dismissal; the default window applies)
        log.warning("briefing.dismiss.config_unreadable", exc_info=True)
        return AwarenessConfig().dismiss_expiry_days
    return config.awareness.dismiss_expiry_days


async def dismiss_item(project_dir: Path | None, item_id: str) -> None:
    """Hide an awareness item from this project's briefings for `awareness.dismiss_expiry_days`.

    Writes the item's DismissedItem row (or moves an existing row's timestamps forward) and, in the same
    transaction, deletes every expired row, so the table holds about one expiry window of dismissals. The write
    goes to the project's own database, so a dismissal never hides the same id in another project. Raises
    SQLAlchemyError, OSError or ProjectNotResolvedError when the write fails.
    """
    key = _project_key(project_dir)
    known = _known_items.get(key, {})
    # Only warn once a briefing has been generated for this project in this process: with no baseline there is
    # nothing to judge "unrecognized" by (a dismiss right after a restart is normal).
    if known and item_id not in known:
        log.warning("briefing.dismiss.unrecognized_id", project=key, item_id=item_id)
    provider = (known.get(item_id) or item_id.partition(":")[0])[:DISMISSED_PROVIDER_MAX]
    days = _expiry_days(project_dir)
    now = datetime.now(timezone.utc)
    expires_at = now + timedelta(days=days)
    # Shield the whole transaction: a request cancelled between the statements and the commit would leave the
    # connection holding SQLite's write lock (docs/database-guidelines.md, "Cancellation and the write lock").
    await asyncio.shield(_write_dismissal(project_dir, item_id, provider, now, expires_at))
    log.debug("briefing.dismiss", project=key, item_id=item_id, expires_at=expires_at.isoformat())


def empty_briefing() -> dict[str, Any]:
    """An empty briefing payload, shaped like `serialize_briefing()` output."""
    return {
        "generated_at": None,
        "attention_items": [],
        "informational_items": [],
        "schedule": [],
        "project_pulses": [],
        "provider_statuses": [],
        "since": None,
    }


def serialize_item(item: AwarenessItem) -> dict[str, Any]:
    """Serialize one awareness item, including optional recurrence metadata."""
    result = {
        "id": item.id,
        "provider": item.provider,
        "category": item.category.value if hasattr(item.category, "value") else str(item.category),
        "title": item.title,
        "body": item.body,
        "source_url": item.source_url,
        "timestamp": item.timestamp.isoformat() if item.timestamp else None,
        "urgency": item.urgency,
        "action_hint": item.action_hint,
    }
    occurrence_count = getattr(item, "occurrence_count", 0)
    if occurrence_count:
        result["occurrence_count"] = occurrence_count
    metadata = getattr(item, "metadata", {})
    if metadata.get("is_recurring_exception"):
        result["is_recurring_exception"] = True
    if metadata.get("recurring_event_id"):
        result["recurring_event_id"] = metadata["recurring_event_id"]
    return result


def _visible(items: list[AwarenessItem], dismissed: Collection[str]) -> list[dict[str, Any]]:
    return [serialize_item(i) for i in items if i.id not in dismissed]


def serialize_briefing(
    briefing: Briefing,
    display_names: dict[str, str] | None = None,
    dismissed: Collection[str] = (),
) -> dict[str, Any]:
    """Serialize a briefing to JSON, omitting the items whose ids are in `dismissed`.

    `display_names` maps a provider's config key to its human label so status
    badges can render "Google Calendar" instead of the raw `gcal` key.
    `ProviderStatus` carries only the key, so the mapping is supplied by the
    caller, which still holds the provider instances. `dismissed` holds the
    ids of the project's unexpired dismissals (`get_briefing()` reads them).
    """
    names = display_names or {}
    return {
        "generated_at": briefing.generated_at.isoformat() if briefing.generated_at else None,
        "attention_items": _visible(briefing.attention_items, dismissed),
        "informational_items": _visible(briefing.informational_items, dismissed),
        "schedule": _visible(briefing.schedule, dismissed),
        "project_pulses": [
            {
                "project_slug": p.project_slug,
                "open_prs": p.open_prs,
                "agent_status": p.agent_status,
                "last_ci": p.last_ci,
            }
            for p in briefing.project_pulses
        ],
        "provider_statuses": [
            {
                "name": s.name,
                "display_name": names.get(s.name, s.name),
                "ok": s.ok,
                "message": s.message,
                "items_fetched": s.items_fetched,
                "fetch_time_ms": s.fetch_time_ms,
            }
            for s in briefing.provider_statuses
        ],
        "since": briefing.since.isoformat() if briefing.since else None,
    }
