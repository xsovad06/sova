"""The dashboard's entry point to the display registry: what `base.html` emits once per page as `window.SOVA_DISPLAY`.

The registry's tables are defined one layer down, in `sova.work.display`: `sova.work.state` reads the state tables
from it to attach `state_label`/`state_color` to each API row, and a dashboard module there would be an upward import
in the layers contract (pyproject.toml). This module is the registry's dashboard-facing name. It re-exports every
table and `display_payload()`, and owns `display_json()`, the Jinja global that serialises the payload into
`base.html`'s inline script. Read the tables from either module; add or change an entry in `sova.work.display`.
"""

from __future__ import annotations

from jinja2.utils import htmlsafe_json_dumps
from markupsafe import Markup

from sova.work.display import (
    COLOR_TOKENS,
    COMPLEXITIES,
    DECISION_ACTIONS,
    DECISION_EVENTS,
    FALLBACK_COLOR,
    HISTORY_STATES,
    ISSUE_TYPES,
    LIFECYCLE_PHASES,
    PHASE_STATUSES,
    PLAN_WAITING,
    PR_ONLY_STATES,
    PRIORITIES,
    QUEUE_ACTIONS,
    ROLE_ACTIONS,
    RUN_ACTIONS,
    RUN_STATUSES,
    SPEC_STATUSES,
    STEP_STATUSES,
    STEPS,
    SUITABILITY_MODES,
    SYNC_STATUSES,
    TASK_ONLY_STATES,
    VARIANT_ACTIONS,
    WORK_ITEM_STATES,
    WORK_STAGES,
    Display,
    RunAction,
    StepDisplay,
    display_payload,
)

__all__ = [
    "COLOR_TOKENS",
    "COMPLEXITIES",
    "DECISION_ACTIONS",
    "DECISION_EVENTS",
    "FALLBACK_COLOR",
    "HISTORY_STATES",
    "ISSUE_TYPES",
    "LIFECYCLE_PHASES",
    "PHASE_STATUSES",
    "PLAN_WAITING",
    "PRIORITIES",
    "PR_ONLY_STATES",
    "QUEUE_ACTIONS",
    "ROLE_ACTIONS",
    "RUN_ACTIONS",
    "RUN_STATUSES",
    "SPEC_STATUSES",
    "STEPS",
    "STEP_STATUSES",
    "SUITABILITY_MODES",
    "SYNC_STATUSES",
    "TASK_ONLY_STATES",
    "VARIANT_ACTIONS",
    "WORK_ITEM_STATES",
    "WORK_STAGES",
    "Display",
    "RunAction",
    "StepDisplay",
    "display_json",
    "display_payload",
]


def display_json() -> Markup:
    """Jinja global: the registry (`display_payload()`) as JSON for `window.SOVA_DISPLAY` (see base.html).

    HTML-safe, as Jinja's `|tojson` is: `<`, `>`, `&` and `'` are written as `\\u` escapes, so no label can close the
    surrounding script element or start an HTML comment, whatever a future registry entry holds.
    """
    return htmlsafe_json_dumps(display_payload())
