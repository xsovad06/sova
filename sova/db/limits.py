"""Shared bounds for the dashboard's list views and the list endpoints its pages poll.

A list read takes ``limit`` (default ``LIST_LIMIT_DEFAULT``), and a route declares it as
``Query(ge=1, le=LIST_LIMIT_MAX)`` so no client can ask for an unbounded page. The liveness sweep and the
recovery selects are not list views: they must see every active run and never take these bounds.
"""

from __future__ import annotations

LIST_LIMIT_DEFAULT = 100
LIST_LIMIT_MAX = 500
# The default page of a compact panel (the Agents page's Up next list and interrupted-runs banner): still capped
# by ``LIST_LIMIT_MAX``.
PANEL_LIMIT_DEFAULT = 5
