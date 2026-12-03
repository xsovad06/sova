"""Short model names (``sonnet``) in effect, and the exact model ID each runs as today.

``short_name_settings()`` lists every model setting whose value is a short name with the ID Pin would write;
``sova.settings.store.pin_short_names()`` writes them, and the dashboard's Models view shows them. The resolution
is the one the call sites use: ``pin_to_configured_model()``, then ``select_model()``, then the single model of
that family in the available-models list.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

from sova.llm.client import select_model
from sova.llm.routing import (
    get_model_family,
    is_short_name,
    pin_to_configured_model,
)

if TYPE_CHECKING:
    from sova.config.models import ProjectConfig


def _dotted(cfg: ProjectConfig, key: str) -> Any:
    value: Any = cfg
    for part in key.split("."):
        value = getattr(value, part)
    return value


# --- Short model names: Pin and Pin all -------------------------------------------------------------------


def setting_value(cfg: ProjectConfig, key: str) -> Any:
    """The value *key* has in *cfg*, a routing row (``llm.routing.<step>``) included."""
    if key.startswith("llm.routing."):
        return cfg.llm.routing.get(key.removeprefix("llm.routing."))
    return _dotted(cfg, key)


def _model_settings() -> tuple[list[str], list[str]]:
    """The LLM-layer model settings: (single-model keys, list keys). Runtime-layer ones name the coding agent's
    own catalog, which select_model() does not resolve, so they are left out."""
    from sova.config.settings_meta import REGISTRY

    scalars = [m.key for m in REGISTRY if m.options_source == "llm" and m.value_type != "list"]
    lists = [m.key for m in REGISTRY if m.options_source == "llm" and m.value_type == "list"]
    return scalars, lists


def _exact_id(cfg: ProjectConfig, name: str, catalog: list[str] | None, *, pin_family: bool) -> str | None:
    """The exact model ID *name* runs as today, or None when that is ambiguous.

    A routing entry is first pinned to agent.model's family, as ``route_task_type()`` does. Then
    ``select_model()`` (``resolve_alias()``): the alias map, else the backend's ID for a tier name. When that
    leaves the short name unresolved, the single model of that family in *catalog* (the available-models list)
    is used; none or several is ambiguous.
    """
    if pin_family:
        pinned = pin_to_configured_model(name, cfg.agent.model)
        if pinned != name:
            return pinned
    resolved = select_model(name, cfg)
    if resolved and resolved != name and not is_short_name(resolved):
        # Pin writes *resolved* where *name* was, and it is resolved again: a target that is itself an alias key
        # would run as another model, so it is ambiguous.
        return resolved if select_model(resolved, cfg) == resolved else None
    family = get_model_family(name)
    if family is None or not catalog:
        return None
    matches = sorted({m for m in catalog if get_model_family(m) == family and not is_short_name(m)})
    return matches[0] if len(matches) == 1 else None


def short_name_settings(
    cfg: ProjectConfig, catalog: list[str] | None = None, *, environ: dict[str, str] | None = None
) -> list[dict[str, Any]]:
    """Every model setting whose value in effect is a short name, with the exact ID Pin would write.

    One entry per setting: a single-model setting, a list setting (``entries`` names the short entries) or one
    routing row (``llm.routing.<step>``). ``pin_to`` is None when the exact ID is ambiguous, and ``env_var``
    names the ``SOVA_`` variable that sets the value, which Pin cannot change.
    """
    from sova.config.loader import env_override_var

    env = environ if environ is not None else {name.upper(): value for name, value in os.environ.items()}
    scalars, lists = _model_settings()
    found: list[dict[str, Any]] = []

    def add(key: str, value: Any, pin_to: Any, entries: list[str] | None = None) -> None:
        item = {"key": key, "value": value, "pin_to": pin_to, "env_var": env_override_var(key, env) or ""}
        if entries is not None:
            item["entries"] = entries
        found.append(item)

    for key in scalars:
        value = _dotted(cfg, key)
        if is_short_name(value):
            add(key, value, _exact_id(cfg, value, catalog, pin_family=False))
    for key in lists:
        value = _dotted(cfg, key)
        short = [entry for entry in (value or []) if is_short_name(entry)]
        if not short:
            continue
        pinned = [
            entry if not is_short_name(entry) else _exact_id(cfg, entry, catalog, pin_family=False) for entry in value
        ]
        add(key, list(value), None if None in pinned else pinned, entries=short)
    routing_env = env_override_var("llm.routing", env) or ""
    for step, value in sorted(cfg.llm.routing.items()):
        if is_short_name(value):
            add(f"llm.routing.{step}", value, _exact_id(cfg, value, catalog, pin_family=True))
            found[-1]["env_var"] = routing_env
    return found
