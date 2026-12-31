"""PR monitor: background loop that polls open PRs for state changes.

Detects state transitions (CI pass/fail, approval, changes requested, ready
to merge), sends desktop notifications, and asks CodeRabbit again for a review
it refused over its limit. Notifications cover every PR; the retry skips one
another login opened (``supervisor.respect_ownership``).

Integrated into the dashboard lifespan alongside the liveness sweep and
review request loops.
"""

from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from sova.config.loader import load_config
from sova.config.models import PRMonitorConfig
from sova.core.coderabbit_requests import REVIEW_COMMENT, forget_request, queue_after_refusal, request_loop_alive
from sova.core.ownership import pr_owned_by_other
from sova.utils import daemon_health
from sova.utils.logging import bind_log_scope, get_logger, project_scope
from sova.work.pr_state import ComputedPRState
from sova.work.state import state_label

if TYPE_CHECKING:
    from sova.config.models import NotificationConfig, ProjectConfig
    from sova.utils.shell import ShellResult

log = get_logger(component="supervisor.pr_monitor")

# CodeRabbit's own marker and heading: a walkthrough of a delivered review may merely mention rate limits.
_REFUSAL_RE = re.compile(
    r"<!-- This is an auto-generated comment: rate limited by coderabbit\.ai -->|^[> \t]*#{1,6} +Review limit reached",
    re.IGNORECASE | re.MULTILINE,
)
_RATE_CHECK_CACHE_TTL = 300.0  # 5 minutes
_rate_check_cache: dict[tuple[str, int], tuple[float, bool]] = {}  # (repo, pr_number) -> (monotonic_ts, is_limited)


def _track_gh_rate_limit_pr_monitor(result: "ShellResult", github_user: str = "") -> None:
    """Record rate limit state from a gh CLI call in the PR monitor."""
    from sova.supervisor.github_quota import track_rate_limit

    track_rate_limit(result, github_user)


_CODERABBIT_LOGINS = frozenset({"coderabbitai", "coderabbit-ai[bot]", "coderabbitai[bot]"})

_NOTIFY_STATES: dict[str, str] = {
    ComputedPRState.APPROVED: "notify_on_approval",
    ComputedPRState.APPROVED_CI_GREEN: "notify_on_ready_to_merge",
    ComputedPRState.CHANGES_REQUESTED: "notify_on_changes_requested",
    ComputedPRState.CI_FAILED: "notify_on_ci_failure",
}

# compute_pr_state() treats ci_status == "none" (no CI configured) as neutral rather than
# blocking (issue #1109), so an approved + mergeable PR in a CI-less repo now computes to
# APPROVED_CI_GREEN instead of APPROVED. This mapping is unchanged, but the condition that
# selects an entry from it shifted: that PR now fires notify_on_ready_to_merge instead of
# notify_on_approval. Pinned by test_ci_less_approved_pr_fires_ready_to_merge_not_approval
# in tests/test_pr_monitor.py.

# Validate that every config flag in _NOTIFY_STATES is a real PRMonitorConfig field
for _flag in _NOTIFY_STATES.values():
    if _flag not in PRMonitorConfig.model_fields:
        raise AttributeError(f"_NOTIFY_STATES references unknown PRMonitorConfig field: {_flag!r}")
del _flag

# A ready-to-merge PR waits on the user to merge it; every other monitored state is
# handled by the agents or is informational, so it is sent as an info notification.
_NEEDS_USER_STATES = frozenset({ComputedPRState.APPROVED_CI_GREEN})


@dataclass
class PRSnapshot:
    """Minimal PR state snapshot for change detection."""

    number: int
    computed_state: str
    title: str
    rate_limited: bool = False


@dataclass
class PRMonitor:
    """Polls open PRs and fires notifications on state transitions."""

    project_dir: Path
    monitor_config: PRMonitorConfig
    notification_config: NotificationConfig
    repo: str
    github_user: str

    _last_state: dict[int, PRSnapshot] = field(default_factory=dict)
    _initialized: bool = False
    _wake_event: asyncio.Event = field(default_factory=asyncio.Event)

    def reload_config(
        self,
        monitor_config: PRMonitorConfig,
        notification_config: "NotificationConfig",
    ) -> None:
        """Hot-reload config (called by settings router after a save)."""
        self.monitor_config = monitor_config
        self.notification_config = notification_config
        self._wake_event.set()

    async def _interruptible_sleep(self, delay: float) -> None:
        """Sleep for *delay* seconds, but wake early if config is reloaded."""
        try:
            await asyncio.wait_for(self._wake_event.wait(), timeout=delay)
        except (TimeoutError, asyncio.TimeoutError):
            pass
        finally:
            self._wake_event.clear()

    async def run_loop(self) -> None:
        """Main polling loop. Runs until cancelled."""
        bind_log_scope(**project_scope(self.project_dir))
        log.info("pr_monitor.started", poll_interval=self.monitor_config.poll_interval)
        daemon_health.loop_started(
            self.project_dir, daemon_health.PR_MONITOR, interval_s=self.monitor_config.poll_interval
        )
        while True:
            cycle_ok = False
            try:
                cycle_ok = await self._poll_cycle()
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 (monitor loop must survive any single-cycle error)
                log.warning("pr_monitor.cycle_error", exc_info=True)
            daemon_health.record_cycle(
                self.project_dir,
                daemon_health.PR_MONITOR,
                ok=cycle_ok,
                interval_s=self.monitor_config.poll_interval,
            )
            await self._interruptible_sleep(self.monitor_config.poll_interval)

    async def _poll_cycle(self) -> bool:
        """Single poll cycle: fetch PRs, detect transitions, act. False when handling a PR's transition failed."""
        from sova.config.context import clear_project_context, set_project_context
        from sova.supervisor.github_quota import get_github_quota_tracker
        from sova.work.pr_state import list_open_prs_with_state

        tracker = get_github_quota_tracker(self.github_user)
        if tracker.should_skip():
            log.info("pr_monitor.skipped_rate_limited")
            return True

        # Background tasks have no request middleware to set the project
        # ContextVar, so set it for anything below that reads it, and pass the
        # project to list_open_prs_with_state() explicitly.
        slug = self.repo.replace("/", "-")
        set_project_context(self.project_dir, slug)
        try:
            # Raises on failure: an empty list would clear _last_state, so the next cycle would notify every PR again.
            prs = await list_open_prs_with_state(self.project_dir, raise_on_error=True)
        finally:
            clear_project_context()
        current: dict[int, PRSnapshot] = {}

        rate_limits: dict[int, bool] = {}
        if self.monitor_config.auto_retry_coderabbit and prs:
            rate_limits = await self._read_rate_limits(prs)

        # Recheck: _is_coderabbit_rate_limited calls above may have
        # triggered a rate limit hit during the gather.
        if tracker.should_skip():
            log.info("pr_monitor.skipped_rate_limited_mid_cycle")
            return True

        handled_all = True
        for pr in prs:
            number = pr["number"]
            snapshot = PRSnapshot(
                number=number,
                computed_state=pr["computed_state"],
                title=pr["title"],
                rate_limited=rate_limits.get(number, False),
            )
            current[number] = snapshot

            if not self._initialized:
                continue

            prev = self._last_state.get(number)
            try:
                await self._handle_transition(prev, snapshot)
            except Exception:  # noqa: BLE001 (monitor loop must survive any single-cycle error)
                log.warning("pr_monitor.transition_error", pr=number, exc_info=True)
                handled_all = False

        self._last_state = current
        if not self._initialized:
            self._initialized = True
            log.info("pr_monitor.initialized", pr_count=len(current))
        return handled_all

    async def _read_rate_limits(self, prs: list[dict]) -> dict[int, bool]:
        """Whether CodeRabbit is rate limited, for each PR this login may retry.

        An unknown answer keeps the PR's last flag: read as "not limited", it would post a retry nobody confirmed.
        """
        limits = {number: snapshot.rate_limited for number, snapshot in self._last_state.items()}
        others = {pr["number"] for pr in prs if pr_owned_by_other(pr.get("author") or "", self.github_user)}
        respected = await self._respects_ownership() if others else False
        if respected is False:
            others = set()
        elif respected:
            log.debug("pr_monitor.retry_left_to_owner", prs=sorted(others))
            # A PR tracked as limited before it was skipped would otherwise read as "limit cleared" and be retried.
            for number in others & self._last_state.keys():
                self._last_state[number].rate_limited = False
                limits[number] = False

        numbers = [pr["number"] for pr in prs if pr["number"] not in others]
        results = await asyncio.gather(
            *(_is_coderabbit_rate_limited(n, repo=self.repo, github_user=self.github_user) for n in numbers),
            return_exceptions=True,
        )
        for number, result in zip(numbers, results):
            if isinstance(result, BaseException):
                log.debug("pr_monitor.rate_limit_check_failed", pr=number, exc_info=result)
            elif result is not None:
                limits[number] = result
        return limits

    async def _respects_ownership(self) -> bool | None:
        """``supervisor.respect_ownership``, None while the stored settings cannot be read.

        Reads the setting on every call, so a change needs no restart. A config that cannot be loaded raises:
        the cycle ends with ``_last_state`` kept, and the next one sees the same transitions.
        """
        cfg = await asyncio.to_thread(load_config, self.project_dir)
        if cfg.lacks_stored_settings:
            log.debug("pr_monitor.ownership_setting_unknown")
            return None
        return cfg.supervisor.respect_ownership

    async def _handle_transition(
        self,
        prev: PRSnapshot | None,
        curr: PRSnapshot,
    ) -> None:
        """Process a single PR's state change."""
        prev_state = prev.computed_state if prev else None

        if curr.computed_state != prev_state:
            self._maybe_notify(curr)

        was_rate_limited = prev.rate_limited if prev else False
        # Level-triggered while refused: a request that could not be stored, or a repeated refusal, has no new edge.
        if (was_rate_limited or curr.rate_limited) and self.monitor_config.auto_retry_coderabbit:
            await self._follow_up_refusal(curr.number, refused=curr.rate_limited, was_refused=was_rate_limited)

    def _maybe_notify(self, snapshot: PRSnapshot) -> None:
        """Send a notification if the new state is one we care about."""
        config_flag = _NOTIFY_STATES.get(snapshot.computed_state)
        if not config_flag:
            return
        if not getattr(self.monitor_config, config_flag, False):
            return

        from sova.ipc.notifications import NotificationKind, notify

        label = state_label(snapshot.computed_state)
        kind = NotificationKind.NEEDS_HUMAN if snapshot.computed_state in _NEEDS_USER_STATES else NotificationKind.INFO
        notify(
            self.notification_config,
            title="SOVA",
            subtitle=f"PR #{snapshot.number} {label}",
            message=snapshot.title,
            kind=kind,
            group=f"sova-pr-{snapshot.number}",
            pr_number=snapshot.number,
            project_dir=self.project_dir,
        )
        log.info(
            "pr_monitor.notified",
            pr=snapshot.number,
            state=snapshot.computed_state,
        )

    async def _follow_up_refusal(self, pr_number: int, *, refused: bool, was_refused: bool) -> None:
        """Ask again for a review CodeRabbit refused over its limit (*refused*), or whose refusal is gone.

        With the quota tracked, a refusal queues a request once the window holds none, which waits for a free slot:
        CodeRabbit leaves its refusal on the PR after the limit has ended, so that text going away is a poor signal.
        It is the only one left without the queue (the quota or ``trigger_review`` off, or no request loop running).
        """
        cfg = await asyncio.to_thread(load_config, self.project_dir)
        queued = cfg.coderabbit_quota.enabled and cfg.external_reviews.coderabbit.trigger_review
        if not (queued and request_loop_alive(self.project_dir)):
            if was_refused and not refused and await self._retry_coderabbit_review(pr_number):
                await forget_request(cfg, pr_number, project_dir=self.project_dir)
        elif refused and not await queue_after_refusal(cfg, pr_number, project_dir=self.project_dir):
            log.warning("pr_monitor.retry_not_queued", pr=pr_number)

    async def _retry_coderabbit_review(self, pr_number: int) -> bool:
        """Post @coderabbitai review comment to trigger a re-review. True when it was posted."""
        from sova.utils.gh import resolve_gh_env
        from sova.utils.shell import run

        log.info("pr_monitor.retry_coderabbit", pr=pr_number)
        try:
            env = await resolve_gh_env(self.github_user) if self.github_user else None
        except (RuntimeError, OSError):
            log.warning("pr_monitor.gh_env_failed", pr=pr_number, exc_info=True)
            return False
        result = await run(
            "gh",
            "pr",
            "comment",
            str(pr_number),
            "--repo",
            self.repo,
            "--body",
            REVIEW_COMMENT,
            env=env,
        )
        _track_gh_rate_limit_pr_monitor(result, self.github_user)
        if not result.success:
            log.warning(
                "pr_monitor.retry_coderabbit_failed",
                pr=pr_number,
                stderr=result.stderr[:200],
            )
        return result.success


def pr_monitor_enabled(cfg: ProjectConfig) -> bool:
    """Whether a project gets a PR monitor at startup."""
    return cfg.pr_monitor.enabled and bool(cfg.github_repo)


def create_monitors_for_projects() -> list[PRMonitor]:
    """Create PRMonitor instances for all registered projects with monitoring enabled.

    Returns monitors for projects that have valid config, pr_monitor enabled,
    and a github_repo configured. Logs warnings for projects that fail config
    loading and silently skips disabled/unconfigured ones.
    """
    from sova.config.registry import list_projects

    monitors: list[PRMonitor] = []
    for path_str in list_projects().values():
        p = Path(path_str)
        if not p.is_dir():
            continue
        try:
            pcfg = load_config(p)
        except Exception:  # noqa: BLE001 (one unloadable project must not abort monitor startup)
            log.warning("pr_monitor.config_load_failed", project=str(p), exc_info=True)
            continue
        if not pr_monitor_enabled(pcfg):
            continue
        monitors.append(
            PRMonitor(
                project_dir=p,
                monitor_config=pcfg.pr_monitor,
                notification_config=pcfg.notification,
                repo=pcfg.github_repo,
                github_user=pcfg.github_user,
            )
        )
    return monitors


async def _is_coderabbit_rate_limited(
    pr_number: int,
    *,
    repo: str,
    github_user: str = "",
) -> bool | None:
    """Check if CodeRabbit's most recent comment on the PR indicates rate limiting, None when it cannot be read.

    Results are cached per-PR for ``_RATE_CHECK_CACHE_TTL`` seconds to avoid
    fetching all comments on every poll cycle. A rate-limited result is
    cached for half the TTL so recovery is detected faster.
    """
    import json

    now = time.monotonic()
    cache_key = (repo, pr_number)
    cached = _rate_check_cache.get(cache_key)
    if cached is not None:
        ts, was_limited = cached
        ttl = _RATE_CHECK_CACHE_TTL / 2 if was_limited else _RATE_CHECK_CACHE_TTL
        if (now - ts) < ttl:
            return was_limited

    from sova.utils.gh import resolve_gh_env
    from sova.utils.shell import run

    env = await resolve_gh_env(github_user) if github_user else None
    result = await run(
        "gh",
        "pr",
        "view",
        str(pr_number),
        "--repo",
        repo,
        "--json",
        "comments",
        env=env,
    )
    _track_gh_rate_limit_pr_monitor(result, github_user)
    if not result.success:
        log.debug("pr_monitor.rate_limit_lookup_failed", pr=pr_number, stderr=result.stderr[:200])
        return None

    try:
        data = json.loads(result.stdout)
    except ValueError:
        log.debug("pr_monitor.rate_limit_lookup_unreadable", pr=pr_number)
        return None

    comments = data.get("comments") or []
    is_limited = False
    for comment in reversed(comments):
        author = (comment.get("author") or {}).get("login", "").lower()
        if author not in _CODERABBIT_LOGINS:
            continue
        is_limited = _REFUSAL_RE.search(comment.get("body") or "") is not None
        break

    _rate_check_cache[cache_key] = (now, is_limited)

    if len(_rate_check_cache) > 200:
        expired = [k for k, (ts, _) in _rate_check_cache.items() if (now - ts) > _RATE_CHECK_CACHE_TTL]
        for k in expired:
            del _rate_check_cache[k]

    return is_limited
