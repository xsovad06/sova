"""Which model each role and step runs on, and why: the Settings page's Models view (#1463).

``build_model_map()`` derives every answer from the resolvers the steps themselves call (``route_model()``,
``route_task_type()``, ``select_model()``, ``resolve_bare_tier_for_provider()`` and
``ProjectConfig.fallback_models_for()``), with the precedence each call site applies, so the page shows what a
run does rather than a copy of the rules. The step table below records, per step, which config the call site
reads; tests/test_role_model_config.py pins each row against a config with a step setting, a role model and the
default.

Short model names (``sonnet``) are listed with the exact ID each runs as today (``sova.settings.short_names``), and
``sova.settings.store.pin_short_names()`` writes those IDs (Pin and Pin all).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sova.config.models import DEFAULT_SONNET_MODEL
from sova.llm.client import resolve_bare_tier_for_provider, select_model
from sova.llm.complexity import ComplexityTier
from sova.llm.routing import (
    _DEFAULT_ROUTING,
    ROUTING_KEYS,
    route_model,
    route_task_type,
)
from sova.settings.short_names import setting_value
from sova.utils.logging import get_logger

if TYPE_CHECKING:
    from sova.config.models import ProjectConfig

log = get_logger(component="dashboard.model_map")

# Built-in defaults the call sites fall back to (sova/roles/reviewer.py _DEFAULT_REVIEW_MODEL,
# sova/supervisor/planner.py _DEFAULT_MODEL, sova/llm/routing.py resolve_extraction_model()).
_REVIEW_DEFAULT = DEFAULT_SONNET_MODEL
_PLANNER_DEFAULT = DEFAULT_SONNET_MODEL
_EXTRACTION_DEFAULT = "haiku"

# Pipelines a developer-role step runs in. Only the developer pipeline has AssessStep, which is the only place
# roles.developer_model and the issue-size routing apply; an address-review run passes agent.model instead.
_DEV = "developer"
_ADDRESS = "address_review"


@dataclass(frozen=True)
class _Step:
    step: str  # the llm.routing key the call site routes by
    what: str
    rule: str  # how the call site picks its model when no route applies (see _base_model)
    role: str | None  # the role whose fallbacks the call walks; None: the default chain
    tools: bool = False  # a requires_tools step: the developer runtime pin applies
    first_fix_attempt_only: bool = False  # validate, monitor_ci: the route applies to fix attempt 1 only
    pipelines: tuple[str, ...] = ()
    note: str = ""


_ROLE_BLOCKS: tuple[tuple[str, str, str, str, tuple[_Step, ...]], ...] = (
    (
        "triage",
        "Triage",
        "Sorts and labels new issues",
        "roles.triage_model",
        (_Step("triage", "Classify an issue and judge if it is ready", "triage", "triage"),),
    ),
    (
        "researcher",
        "Researcher",
        "Reads the code and writes the plan",
        "roles.researcher_model",
        (
            _Step("research", "Investigate before work starts", "researcher", "researcher"),
            _Step("spec", "Write the implementation spec", "researcher", "researcher"),
        ),
    ),
    (
        "developer",
        "Developer",
        "Writes and fixes the code",
        "roles.developer_model",
        (
            _Step("develop", "Write the change", "dev", "developer", tools=True, pipelines=(_DEV,)),
            _Step(
                "develop_fix", "Fix what the develop checks found", "dev", "developer", tools=True, pipelines=(_DEV,)
            ),
            _Step(
                "validate",
                "Run the checks and fix failures",
                "dev",
                "developer",
                tools=True,
                first_fix_attempt_only=True,
                pipelines=(_DEV, _ADDRESS),
            ),
            _Step(
                "monitor_ci",
                "Fix CI failures",
                "dev",
                "developer",
                tools=True,
                first_fix_attempt_only=True,
                pipelines=(_DEV, _ADDRESS),
            ),
            _Step(
                "address_review",
                "Address review comments and external reviewer findings",
                "dev",
                "developer",
                tools=True,
                pipelines=(_DEV, _ADDRESS),
                note="Also the route for address_external_findings and address_sonarcloud_findings.",
            ),
            _Step("rearrange_commits", "Reorganize commits", "dev", "developer", tools=True, pipelines=(_ADDRESS,)),
            _Step(
                "rebase",
                "Resolve rebase conflicts",
                "default",
                "developer",
                pipelines=(_ADDRESS,),
                note="Passes the default model, never the developer model.",
            ),
        ),
    ),
    (
        "reviewer",
        "Reviewer",
        "Reviews pull requests",
        "roles.reviewer_model",
        (
            _Step(
                "review",
                "Review a PR, or a change before its first push",
                "review",
                "reviewer",
                note="Before a first push, an empty reviewer model means the model is picked by issue size.",
            ),
            _Step("review_panel", "Panel review, one reviewer per dimension", "review_panel", "reviewer"),
        ),
    ),
    (
        "planner",
        "Planner",
        "Plans each supervisor cycle and proposes new issues",
        "roles.planner_model",
        (
            _Step(
                "planner",
                "Decide what the supervisor starts next",
                "supervisor_planner",
                "planner",
                note="The Planner role's issue proposal uses this route too; without it, the provider default.",
            ),
            _Step("generate_tasks", "Propose new issues from a project scan", "provider_default", "planner"),
        ),
    ),
)


def _develop_step() -> _Step:
    """The step whose model a developer run is known by: the one that writes the change.

    Looked up on use, not at import, so a renamed or removed step fails the one call (a card's facts fail open)
    with a message naming it, never the dashboard's import; ``tests/test_role_model_config.py`` pins that it exists.
    """
    for role_id, _label, _what, _key, steps in _ROLE_BLOCKS:
        if role_id == _DEV:
            for step in steps:
                if step.step == "develop":
                    return step
    raise RuntimeError('model_map_service: the developer block in _ROLE_BLOCKS has no "develop" step')


_WRITING_STEPS: tuple[_Step, ...] = (
    _Step("commit_message", "Commit messages", "dev_text", "developer", pipelines=(_DEV,)),
    _Step("pr_body", "PR descriptions", "dev_text", "developer", pipelines=(_DEV, _ADDRESS)),
    _Step(
        "extraction",
        "Lessons for agent memory, implementation notes",
        "extraction",
        None,
        note="Walks the fallbacks of the role running it (developer or researcher), else the default fallbacks.",
    ),
    _Step("confidence_score", "Confidence score before handoff", "confidence", "developer", pipelines=(_DEV,)),
    _Step("harden", "Rewrite a thin issue", "provider_default", None),
)

# What an empty role model means, by role: the model each call site passes instead.
_UNSET_LABELS: dict[str, str] = {
    "triage": "Not set: the provider default",
    "researcher": "Not set: the default model",
    "developer": "Not set: by issue size",
    "reviewer": f"Not set: built-in {_REVIEW_DEFAULT}",
    "planner": f"Not set: built-in {_PLANNER_DEFAULT}",
}

_OTHER_MODELS: tuple[tuple[str, str], ...] = (
    ("oversight.analysis_model", "Oversight agent"),
    ("confidence.model", "Confidence scoring"),
)


class _Resolver:
    """Resolves model names for one config, remembering each answer (``resolve_alias()`` logs every mapping)."""

    def __init__(self, cfg: ProjectConfig) -> None:
        self.cfg = cfg
        self._runs_as: dict[str, str | None] = {}

    def runs_as(self, model: str | None) -> str | None:
        """The model ID a name reaches the provider as: ``select_model()``, which applies ``llm.model_aliases``
        and resolves a short tier name for the detected backend. None means the provider's own default."""
        if not model:
            return None
        if model not in self._runs_as:
            self._runs_as[model] = select_model(model, self.cfg)
        return self._runs_as[model]

    def route(self, step: str) -> tuple[str, str] | None:
        """``llm.routing[step]`` pinned to agent.model's family, as ``route_task_type()`` hands it to the call."""
        return route_task_type(step, llm_config=self.cfg.llm, agent_model=self.cfg.agent.model)


def _outcome(model: str | None, runs_as: str | None, source: str, why: str) -> dict[str, Any]:
    return {"model": model, "runs_as": runs_as, "source": source, "why": why}


def _by_size(res: _Resolver) -> list[dict[str, Any]]:
    """The developer model AssessStep picks per issue size when roles.developer_model is empty."""
    out = []
    for tier in ComplexityTier:
        model, _reason = route_model(tier, llm_config=res.cfg.llm, agent_model=res.cfg.agent.model)
        routed = res.cfg.llm.routing.get(tier.value)
        out.append(
            {
                "tier": tier.value,
                "model": model,
                "runs_as": res.runs_as(model),
                "source": "route" if routed is not None else "built_in",
            }
        )
    return out


def _developer_model(res: _Resolver, pipelines: tuple[str, ...]) -> dict[str, Any]:
    """``ctx.resolved_model or agent.model``, the model a developer step passes, in the pipelines it runs in."""
    cfg = res.cfg
    agent_model = cfg.agent.model
    address = _outcome(agent_model, res.runs_as(agent_model), "default", "Default model (address-review runs)")
    if _DEV not in pipelines:
        return {**address, "why": "Default model: an address-review run has no assess step"}
    if cfg.roles.developer_model:
        model = cfg.roles.developer_model
        main = _outcome(model, res.runs_as(model), "role", "Developer model")
    else:
        main = {**_outcome(None, None, "size", "Picked by issue size at launch"), "by_size": _by_size(res)}
    if _ADDRESS in pipelines:
        main["address_review"] = address
    return main


def _base_model(res: _Resolver, step: _Step) -> dict[str, Any]:
    """The model the call site passes when no route and no pin apply."""
    cfg = res.cfg
    rule = step.rule
    if rule in ("dev", "dev_text"):
        return _developer_model(res, step.pipelines)
    if rule == "default":
        return _outcome(cfg.agent.model, res.runs_as(cfg.agent.model), "default", "Default model")
    if rule == "researcher":
        if cfg.roles.researcher_model:
            model = cfg.roles.researcher_model
            return _outcome(model, res.runs_as(model), "role", "Researcher model")
        return _outcome(cfg.agent.model, res.runs_as(cfg.agent.model), "default", "Default model")
    if rule == "triage":
        if cfg.roles.triage_model:
            model = cfg.roles.triage_model
            return _outcome(model, res.runs_as(model), "role", "Triage model")
        return _outcome(None, None, "provider_default", "Provider default (no triage model)")
    if rule in ("review", "review_panel"):
        review = _review_model(res)
        if rule == "review_panel" and cfg.review.panel.dimension_models:
            review["dimension_models"] = {
                dim: res.runs_as(model) for dim, model in cfg.review.panel.dimension_models.items()
            }
            review["why"] += "; dimensions with their own model use it"
        return review
    if rule == "supervisor_planner":
        if cfg.roles.planner_model:
            model = cfg.roles.planner_model
            return _outcome(model, res.runs_as(model), "role", "Planner model")
        return _outcome(_PLANNER_DEFAULT, res.runs_as(_PLANNER_DEFAULT), "built_in", "Built-in default")
    if rule == "confidence":
        model = cfg.confidence.model
        if model:
            return _outcome(model, res.runs_as(model), "setting", "Confidence model (confidence.model)")
        return _outcome(None, None, "provider_default", "Provider default (no confidence model)")
    if rule == "extraction":
        return _outcome(_EXTRACTION_DEFAULT, res.runs_as(_EXTRACTION_DEFAULT), "built_in", "Built-in default")
    return _outcome(None, None, "provider_default", "Provider default")


def _review_model(res: _Resolver) -> dict[str, Any]:
    """core.review.run.resolve_review_model(): the reviewer model, else the built-in default, made servable for a
    provider that cannot expand a short name. A standalone review has no issue size, so size routing is unused; the
    review inside a developer run has one, which the step's note states."""
    cfg = res.cfg
    if cfg.roles.reviewer_model:
        model, source, why = cfg.roles.reviewer_model, "role", "Reviewer model"
    else:
        model, source, why = _REVIEW_DEFAULT, "built_in", "Built-in default"
    tier_model = resolve_bare_tier_for_provider(model, cfg.llm)
    runs_as = res.runs_as(tier_model[0] if tier_model else model)
    return _outcome(model, runs_as, source, why)


def _effective(res: _Resolver, step: _Step, *, runtime_pin: str, runtime_fixed: str) -> dict[str, Any]:
    """The model *step* runs on and why: the runtime's own model when it drops a caller's model, else the
    developer pin, then the step's route, then the call site's model."""
    if step.tools and runtime_fixed:
        return _outcome(runtime_fixed, runtime_fixed, "runtime", "Runtime model (this runtime ignores a step's model)")
    if step.tools and runtime_pin:
        return _outcome(runtime_pin, runtime_pin, "pin", "Developer pin (code-editing steps)")
    routed = res.route(step.step)
    if routed is not None:
        model = routed[0]
        outcome = _outcome(model, res.runs_as(model), "route", "Set for this step")
        if step.first_fix_attempt_only:
            later = _base_model(res, step)
            outcome["why"] = "Set for this step (fix attempt 1); later attempts run the developer model"
            outcome["later_attempts"] = later
        return outcome
    return _base_model(res, step)


def _chain(res: _Resolver, role: str | None, primary: str | None) -> list[str]:
    """The fallbacks a call walks after *primary*, as ``_build_candidate_chain()`` builds them (duplicates
    dropped, an entry equal to the model already tried skipped)."""
    seen = {primary} if primary else set()
    chain: list[str] = []
    for entry in res.cfg.fallback_models_for(role):
        candidate = res.runs_as(entry)
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        chain.append(candidate)
    return chain


def _step_entry(res: _Resolver, step: _Step, *, runtime_pin: str, runtime_fixed: str) -> dict[str, Any]:
    effective = _effective(res, step, runtime_pin=runtime_pin, runtime_fixed=runtime_fixed)
    # A runtime that drops the model also skips the fallback walk, so a tool step on it has no chain.
    runtime_owned = bool(step.tools and runtime_fixed)
    if effective.get("by_size"):
        # A run skips the fallback equal to the model it picked, which differs by issue size.
        for size in effective["by_size"]:
            size["fallbacks"] = _chain(res, step.role, size["runs_as"])
    return {
        "step": step.step,
        "what": step.what,
        "route": res.cfg.llm.routing.get(step.step, ""),
        "pin_applies": step.tools,
        "fallback_role": step.role,
        "fallbacks": [] if runtime_owned else _chain(res, step.role, effective.get("runs_as")),
        "note": step.note,
        **effective,
    }


def _role_fallbacks(cfg: ProjectConfig, role: str) -> dict[str, Any]:
    own = cfg.roles.fallback_models_for(role)
    return {
        "key": f"roles.{role}_fallback_models",
        "own": own is not None,
        "models": list(own) if own is not None else list(cfg.agent.fallback_models),
    }


def _runtime_overrides(cfg: ProjectConfig, runtime_honours_model: bool) -> tuple[str, str]:
    """``(runtime_pin, runtime_fixed)`` for ``_effective()``: the developer pin when the runtime honours a step's
    model, else the runtime's own model (``codex.model``, else the runtime's name). The one derivation the Models
    view and the Work board's spec card share, so the two cannot name different models."""
    if runtime_honours_model:
        return cfg.roles.developer_runtime_model, ""
    return "", cfg.codex.model or cfg.agent.runtime


def build_model_map(cfg: ProjectConfig, *, runtime_honours_model: bool = True) -> dict[str, Any]:
    """The Models view's payload: the default model and fallbacks, one block per role with its steps, the writing
    tasks, the issue-size models and the other model settings, each step with the model it runs on and why.

    *runtime_honours_model* is False for a runtime that drops a caller's model (Codex), where the developer pin
    has no effect, as ``resolve_runtime_model_pin()`` decides. Its tool steps report the runtime's own model
    (``codex.model``, else the runtime's name) and no fallbacks, as ``dispatch_prompt()`` runs them.
    """
    res = _Resolver(cfg)
    runtime_pin, runtime_fixed = _runtime_overrides(cfg, runtime_honours_model)
    roles = []
    for role_id, label, what, model_key, steps in _ROLE_BLOCKS:
        block: dict[str, Any] = {
            "id": role_id,
            "label": label,
            "what": what,
            "model_key": model_key,
            "model": getattr(cfg.roles, model_key.split(".", 1)[1]),
            "unset_label": _UNSET_LABELS[role_id],
            "fallbacks": _role_fallbacks(cfg, role_id),
            "steps": [_step_entry(res, step, runtime_pin=runtime_pin, runtime_fixed=runtime_fixed) for step in steps],
        }
        if role_id == "developer":
            block["pin"] = {
                "key": "roles.developer_runtime_model",
                "model": cfg.roles.developer_runtime_model,
                "applies": runtime_honours_model,
            }
        roles.append(block)
    return {
        "default": {"key": "agent.model", "model": cfg.agent.model, "runs_as": res.runs_as(cfg.agent.model)},
        "fallbacks": {"key": "agent.fallback_models", "models": list(cfg.agent.fallback_models)},
        "roles": roles,
        "writing": [
            _step_entry(res, step, runtime_pin=runtime_pin, runtime_fixed=runtime_fixed) for step in _WRITING_STEPS
        ],
        "tiers": [
            {
                **entry,
                "built_in": _DEFAULT_ROUTING[ComplexityTier(entry["tier"])],
                "route": cfg.llm.routing.get(entry["tier"], ""),
            }
            for entry in _by_size(res)
        ],
        "other": [
            {
                "key": key,
                "label": label,
                "model": setting_value(cfg, key),
                "runs_as": res.runs_as(setting_value(cfg, key)),
            }
            for key, label in _OTHER_MODELS
        ],
        "routing_keys": sorted(ROUTING_KEYS),
    }


def develop_model_for(
    cfg: ProjectConfig, tier: ComplexityTier, *, runtime_honours_model: bool = True
) -> dict[str, Any]:
    """The model a developer run's develop step runs on for an issue of size *tier*, and why.

    The develop row of ``build_model_map()``, with a size-routed answer narrowed to *tier*, so a card can name the
    model before the run starts (the Work board's spec card). ``source`` is ``runtime``, ``pin``, ``route``,
    ``role`` or ``size``; only ``size`` depends on *tier*.
    """
    res = _Resolver(cfg)
    runtime_pin, runtime_fixed = _runtime_overrides(cfg, runtime_honours_model)
    effective = _effective(res, _develop_step(), runtime_pin=runtime_pin, runtime_fixed=runtime_fixed)
    # Only a size-routed answer depends on the tier: a pin, route, role or runtime model wins whatever by_size says.
    sizes = effective.get("by_size") if effective.get("source") == "size" else None
    for size in sizes or ():
        if size["tier"] == tier.value:
            return _outcome(size["model"], size["runs_as"], "size", f"Picked by issue size ({tier.value})")
    return _outcome(effective["model"], effective["runs_as"], effective["source"], effective["why"])
