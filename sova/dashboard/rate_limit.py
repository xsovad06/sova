"""Per-minute request limit for the dashboard's included API routers (#1518).

`SlowAPIMiddleware` finds a handler by scanning `app.routes` flat, and FastAPI keeps an included router as one entry
there, so on its own it exempts all of `/api`. `rate_limit_dependency()` is passed to `include_router()` once per router
instead, so every route is limited by construction. The middleware stays for the routes declared on the app itself.

Buckets are per route and per client: the Work and phone pages poll several routes at once, and one shared bucket would
throttle normal use. The client is the address uvicorn resolved, so one device never throttles another.

Known gaps, accepted because the dashboard listens on loopback or a tailnet only: a request whose JSON does not parse is
answered before any dependency runs and never counted, and the agents on this host share one key for `POST /api/mcp`,
which no SOVA client calls today (docs/security-guidelines.md, "Dashboard Security Model").
"""

from __future__ import annotations

import math
import time
from collections.abc import Awaitable, Callable

from fastapi import HTTPException, Request
from limits import RateLimitItemPerMinute
from limits.storage import MemoryStorage
from limits.strategies import FixedWindowRateLimiter
from slowapi.util import get_remote_address

from sova.utils.logging import get_logger

log = get_logger(component="dashboard.rate_limit")

# `app.state` attribute holding the ApiRateLimiter; absent when the limit is 0 (disabled).
API_RATE_LIMITER_STATE = "api_rate_limiter"

# The SSE routes, which are exempt, as path templates relative to the registration prefix: matched by template, so
# `/commands/{name}` stays limited when a client asks for `/commands/stream`. tests/test_dashboard_rate_limit.py checks
# every StreamingResponse route is listed.
STREAM_ROUTE_PATHS = frozenset({"/feed/stream", "/agents/{run_id}/output/stream"})


def rate_limit_key(request: Request) -> str | None:
    """Return the client key a request is counted under, or None for an exempt path.

    WebSocket and static paths are exempt. Shared by the slowapi middleware and
    `rate_limit_dependency()`, which also exempts the SSE routes in `STREAM_ROUTE_PATHS`.
    """
    path = request.url.path
    if path.startswith("/ws/") or path.startswith("/static/"):
        return None
    return get_remote_address(request)


class ApiRateLimiter:
    """In-memory, per-process fixed-window counter: slowapi's default storage and strategy."""

    def __init__(self, per_minute: int) -> None:
        self.per_minute = per_minute
        self._item = RateLimitItemPerMinute(per_minute)
        self._storage = MemoryStorage()
        self._strategy = FixedWindowRateLimiter(self._storage)

    def hit(self, client: str, bucket: str) -> int | None:
        """Count one request; return None when allowed, else the seconds until the window resets."""
        if self._strategy.hit(self._item, client, bucket):
            return None
        reset_time, _remaining = self._strategy.get_window_stats(self._item, client, bucket)
        return max(1, math.ceil(reset_time - time.time()))

    def reset(self) -> None:
        """Clear every counter."""
        self._storage.reset()


def rate_limit_dependency(prefix: str) -> Callable[[Request], Awaitable[None]]:
    """Build the router-level dependency enforcing the limit for routes mounted under *prefix*.

    The bucket is the method, *prefix* and the route's path template, so a route with parameters is one bucket however
    many ids a client tries. The prefix is passed in because one route object serves both registrations
    (`/api` and `/p/{slug}/api`, counted apart) and carries none. A request whose route has no path template passes with
    one warning, rather than share a single bucket with every other one.

    Place it before `require_same_origin_csrf`, so a request the CSRF guard rejects still counts.
    """

    warned_unresolved = False

    # Async with no await on purpose (python S7503 accepted): FastAPI runs a sync dependency in
    # its threadpool, and this check runs on every /api request.
    async def enforce_rate_limit(request: Request) -> None:  # NOSONAR(S7503)
        nonlocal warned_unresolved
        limiter: ApiRateLimiter | None = getattr(request.app.state, API_RATE_LIMITER_STATE, None)
        if limiter is None:
            return
        client = rate_limit_key(request)
        if client is None:
            return
        route_path = getattr(request.scope.get("route"), "path", None)
        if not isinstance(route_path, str) or not route_path:
            if not warned_unresolved:
                warned_unresolved = True
                log.warning("dashboard.rate_limit_route_unresolved", prefix=prefix, path=request.url.path)
            return
        if route_path in STREAM_ROUTE_PATHS:
            return
        bucket = f"{request.method} {prefix}{route_path}"
        try:
            retry_after = limiter.hit(client, bucket)
        except Exception:  # noqa: BLE001 (a limiter storage failure must not take the API down)
            # Log and allow the request, as slowapi's swallow_errors does.
            log.warning("dashboard.rate_limit_check_failed", bucket=bucket, exc_info=True)
            return
        if retry_after is not None:
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded: {limiter.per_minute} per 1 minute",
                headers={"Retry-After": str(retry_after)},
            )

    return enforce_rate_limit
