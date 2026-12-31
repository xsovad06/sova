"""Posts stored CodeRabbit review requests, one per free review slot (``sova/core/coderabbit_requests.py``)."""

from __future__ import annotations

import asyncio
import re
from datetime import datetime, timezone
from pathlib import Path

from sova.config.loader import load_config
from sova.config.models import ProjectConfig
from sova.core.coderabbit_requests import (
    LOOP_INTERVAL_SECONDS,
    REVIEW_COMMENT,
    claim_request,
    discard_claim,
    drop_all_requests,
    drop_request,
    heartbeat_fresh,
    heartbeat_path,
    pending_requests,
    release_claim,
)
from sova.db.session import get_session
from sova.git.pr import PROpenState, get_pr_open_state
from sova.supervisor.coderabbit_quota import get_quota_status, sync_from_github
from sova.supervisor.github_quota import get_github_quota_tracker, track_rate_limit
from sova.utils import daemon_health
from sova.utils.gh import resolve_gh_env
from sova.utils.logging import bind_log_scope, get_logger, project_scope
from sova.utils.shell import ShellResult, run

log = get_logger(component="supervisor.review_requests")

# After this many failed passes in a row the loop stops reading as alive, so runs post their comment themselves.
_MAX_FAILED_CYCLES = 3

# A refusal no later attempt can get past. Any other failure keeps its request: a dropped one costs the PR its review.
_PERMANENT_FAILURE_RE = re.compile(r"could not resolve to|\bis locked\b|\bHTTP (?:404|410)\b", re.IGNORECASE)


async def post_next_request(project_dir: Path, config: ProjectConfig) -> int | None:
    """Post the oldest pending request whose PR is still open, if a slot is free. Returns the PR number posted."""
    slug = config.github_repo
    user = config.github_user
    async with await get_session(project_dir=project_dir) as session:
        waiting = await pending_requests(session, slug)
        if waiting and not config.external_reviews.coderabbit.trigger_review:
            log.info("review_requests.dropped_all", count=len(waiting), reason="trigger_review is off")
            await drop_all_requests(session, slug)
            await session.commit()
            return None
        if not waiting or get_github_quota_tracker(user).should_skip():
            return None
        await sync_from_github(session, slug, config.coderabbit_quota, project_slug=slug, github_user=user)
        quota = await get_quota_status(session, config.coderabbit_quota, project_slug=slug, repo=slug, github_user=user)
    if not quota.slot_free:
        log.debug("review_requests.no_free_slot", waiting=len(waiting), next_minutes=quota.next_available_minutes)
        return None

    for pr_number in waiting:
        state = await get_pr_open_state(pr_number, repo=slug, github_user=user)
        if state is PROpenState.UNKNOWN:
            continue  # keeps its request for the next cycle, and must not hold up the others
        if state is PROpenState.OPEN:
            return pr_number if await _post(pr_number, project_dir, config) else None
        log.info("review_requests.dropped", pr=pr_number, reason="the pull request is no longer open")
        async with await get_session(project_dir=project_dir) as session, session.begin():
            await drop_request(session, pr_number, slug)
    return None


async def _post(pr_number: int, project_dir: Path, config: ProjectConfig) -> bool:
    """Claim the request, then post it. A request that failed for a passing reason goes back to the queue."""
    slug = config.github_repo
    env = await resolve_gh_env(config.github_user) if config.github_user else None
    async with await get_session(project_dir=project_dir) as session, session.begin():
        claim = await claim_request(session, pr_number, slug)
    if claim is None:
        return False

    result: ShellResult | None = None
    try:
        result = await run("gh", "pr", "comment", str(pr_number), "--repo", slug, "--body", REVIEW_COMMENT, env=env)
        track_rate_limit(result, config.github_user)
    finally:
        # Also when the call raises or the server stops. Whether the comment went out is then unknown: asking twice
        # costs one slot, while a dropped request costs the PR its review.
        if result is None or not result.success:
            await asyncio.shield(_give_back(pr_number, claim, project_dir, config, result))
    if result.success:
        log.info("review_requests.posted", pr=pr_number)
    return result.success


async def _give_back(
    pr_number: int, claim: tuple[str, datetime], project_dir: Path, config: ProjectConfig, result: ShellResult | None
) -> None:
    in_place = result is None or result.is_rate_limited or result.is_network_unreachable
    # To the back of the queue, so a PR GitHub keeps failing on does not hold up the others.
    later = not in_place and _PERMANENT_FAILURE_RE.search(result.stderr) is None
    log.warning(
        "review_requests.post_failed",
        pr=pr_number,
        retry=in_place or later,
        stderr=result.stderr[:200] if result is not None else "",
    )
    claim_id, queued_at = claim
    try:
        async with await get_session(project_dir=project_dir) as session, session.begin():
            if in_place or later:
                if later:
                    queued_at = datetime.now(timezone.utc)
                await release_claim(session, claim_id, pr_number, queued_at, config.github_repo)
            else:
                await discard_claim(session, claim_id, config.github_repo)
    except Exception:  # noqa: BLE001 (raising here would replace the CancelledError or error already in flight)
        log.warning("review_requests.give_back_failed", pr=pr_number, exc_info=True)


class ReviewRequestLoop:
    """One project's background loop. Reads the project's settings every cycle, so it needs no reload."""

    def __init__(self, project_dir: Path) -> None:
        self._project_dir = project_dir
        self._wake_event = asyncio.Event()

    def wake(self) -> None:
        """Run the next cycle now (a quota setting changed)."""
        self._wake_event.set()

    async def _interruptible_sleep(self, delay: float) -> None:
        try:
            await asyncio.wait_for(self._wake_event.wait(), timeout=delay)
        except TimeoutError:
            pass
        finally:
            self._wake_event.clear()

    def _beat(self) -> None:
        """Tell runs that this project's requests are being posted. A failed write only makes them post directly."""
        path = heartbeat_path(self._project_dir)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        except OSError:
            log.warning("review_requests.heartbeat_failed", path=str(path), exc_info=True)
            return
        self._prune_heartbeats(path.parent)

    @staticmethod
    def _prune_heartbeats(directory: Path) -> None:
        """Remove the files crashed servers left. A stale one never reads as alive."""
        try:
            for stale in directory.glob("review-requests.*.heartbeat"):
                if not heartbeat_fresh(stale):
                    stale.unlink(missing_ok=True)
        except OSError:
            log.debug("review_requests.heartbeat_prune_failed", exc_info=True)

    def _clear_heartbeat(self) -> None:
        try:
            heartbeat_path(self._project_dir).unlink(missing_ok=True)
        except OSError:
            log.warning("review_requests.heartbeat_clear_failed", exc_info=True)

    async def _keep_beating(self) -> None:
        """A slow pass must not age the heartbeat until runs take the loop for dead."""
        while True:
            await asyncio.sleep(LOOP_INTERVAL_SECONDS)
            self._beat()

    async def _cycle(self) -> bool:
        """One pass. False when it could not do its work."""
        try:
            config = await asyncio.to_thread(load_config, self._project_dir)
            if config.lacks_stored_settings:
                return False
            await post_next_request(self._project_dir, config)
        except Exception:  # noqa: BLE001 (the loop must survive any single-cycle error)
            log.warning("review_requests.cycle_failed", exc_info=True)
            return False
        return True

    async def run(self) -> None:
        """Post pending requests until cancelled, and take the heartbeat away on the way out."""
        bind_log_scope(**project_scope(self._project_dir))
        daemon_health.loop_started(self._project_dir, daemon_health.REVIEW_REQUESTS, interval_s=LOOP_INTERVAL_SECONDS)
        failures = 0
        try:
            while True:
                beating: asyncio.Task[None] | None = None
                if failures < _MAX_FAILED_CYCLES:
                    # Not left to the task: a pass that never yields would finish before the task's first step.
                    self._beat()
                    beating = asyncio.create_task(self._keep_beating())
                else:
                    self._clear_heartbeat()
                try:
                    ok = await self._cycle()
                finally:
                    if beating is not None:
                        beating.cancel()
                failures = 0 if ok else failures + 1
                daemon_health.record_cycle(
                    self._project_dir, daemon_health.REVIEW_REQUESTS, ok=ok, interval_s=LOOP_INTERVAL_SECONDS
                )
                await self._interruptible_sleep(LOOP_INTERVAL_SECONDS)
        finally:
            self._clear_heartbeat()
