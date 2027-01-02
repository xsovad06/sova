"""Model routing rules: complexity-based and task-type-based, with overrides from ``LLMConfig.routing``.

A generic alias (``"opus"``) becomes ``agent_model``'s pinned version of the same family (``"claude-opus-4-6"``) when
there is one: the Claude CLI could resolve the alias to a newer version the deployment does not have.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sova.llm.backends import TIER_NAMES
from sova.llm.complexity import ComplexityTier

if TYPE_CHECKING:
    from sova.config.models import LLMConfig

_DEFAULT_ROUTING: dict[ComplexityTier, str] = {
    ComplexityTier.TRIVIAL: "haiku",
    ComplexityTier.SIMPLE: "sonnet",
    ComplexityTier.MODERATE: "sonnet",
    ComplexityTier.COMPLEX: "opus",
    ComplexityTier.EPIC: "opus",
}

_MODEL_FAMILIES: tuple[str, ...] = ("opus", "sonnet", "haiku", "fable")

# Known task-type keys, for consumers that must tell them from the complexity-tier keys in the same dict (settings UI,
# config validation). Advisory: routing itself never checks membership here.
TASK_TYPE_KEYS: frozenset[str] = frozenset(
    {
        "triage",
        "extraction",
        "pr_body",
        "commit_message",
        "develop",
        "develop_fix",
        "review",
        "review_panel",
        "validate",
        "monitor_ci",
        "confidence_score",
        "rebase",
        "address_review",
        "rearrange_commits",
        "research",
        "spec",
        "harden",
        "planner",
    }
)

# The step ids a routing row may name: the task types plus the complexity tiers (``llm.routing.<id>``).
ROUTING_KEYS: frozenset[str] = TASK_TYPE_KEYS | frozenset(tier.value for tier in ComplexityTier)

SHORT_NAMES: frozenset[str] = TIER_NAMES | frozenset(_MODEL_FAMILIES)


def is_short_name(value: object) -> bool:
    return isinstance(value, str) and value.strip().lower() in SHORT_NAMES


def get_model_family(model_id: str) -> str | None:
    """Extract the family name from a model ID or alias.

    Returns the family (``"opus"``, ``"sonnet"``, ``"haiku"``, ``"fable"``) if
    recognized, or ``None`` for unrecognized models (e.g. local/third-party,
    or a future first-party family this list hasn't caught up to yet).
    """
    lower = model_id.lower()
    for family in _MODEL_FAMILIES:
        if family in lower:
            return family
    return None


def _is_pinned_version(model_id: str) -> bool:
    """Return True if model_id is a specific version, not a bare alias."""
    return model_id not in _MODEL_FAMILIES


def pin_to_configured_model(alias: str, agent_model: str | None) -> str:
    """If agent_model is a pinned version in the same family as alias, use it."""
    if not agent_model or not _is_pinned_version(agent_model):
        return alias
    alias_family = get_model_family(alias)
    agent_family = get_model_family(agent_model)
    if alias_family and alias_family == agent_family:
        return agent_model
    return alias


def route_model(
    complexity: ComplexityTier,
    *,
    task_type: str | None = None,
    llm_config: LLMConfig | None = None,
    agent_model: str | None = None,
) -> tuple[str, str]:
    """Select a model alias and its reason: task-type routing, then a complexity override, then the default table.

    A generic alias is replaced by *agent_model*'s pinned version of the same family (see the module docstring).
    """
    # Task-type routing (most specific)
    routed = route_task_type(task_type, llm_config=llm_config, agent_model=agent_model)
    if routed is not None:
        return routed

    # Complexity config override
    if llm_config is not None:
        override = llm_config.routing.get(complexity.value)
        if override is not None:
            return _apply_pin(override, agent_model, f"config:override->{override}")

    model = _DEFAULT_ROUTING.get(complexity, "sonnet")
    return _apply_pin(model, agent_model, f"complexity:{complexity.value}->{model}")


def route_task_type(
    task_type: str | None,
    *,
    llm_config: LLMConfig | None,
    agent_model: str | None = None,
) -> tuple[str, str] | None:
    """Resolve ``llm.routing[task_type]`` to a pinned (model, reason) pair; None without a configured route.

    Shared by ``route_model()`` and the client's task-type path, so both derive the same model and reason.
    """
    if not task_type or llm_config is None:
        return None
    override = llm_config.routing.get(task_type)
    if override is None:
        return None
    return _apply_pin(override, agent_model, f"task_type:{task_type}->{override}")


def _apply_pin(model: str, agent_model: str | None, reason: str) -> tuple[str, str]:
    """Pin model alias to agent_model if same family, appending to reason."""
    pinned = pin_to_configured_model(model, agent_model)
    if pinned != model:
        return pinned, f"{reason},pinned->{pinned}"
    return model, reason


def _vendor_prefix(model_id: str) -> str | None:
    """Return a litellm-style ``<vendor>/`` prefix from *model_id*, or ``None`` for a bare id.

    The vendor dialect a model id is written in, which family matching alone
    cannot see: ``"ollama/sonnet"`` and ``"claude-sonnet-5"`` share the
    ``sonnet`` family but not a dialect any one CLI parses.
    """
    vendor, _, rest = model_id.partition("/")
    return vendor.lower() if rest else None


def task_type_model_compatible(model: str | None, catalog: list[str] | None) -> bool:
    """Return whether *model* is one a runtime's own *catalog* can serve.

    Fails open without a catalog. An exact id matches, and so does a shared model family, but only under the same
    ``<vendor>/`` prefix: ``"ollama/sonnet"`` shares a family with every Claude ``sonnet`` id while naming a model the
    Claude CLI cannot parse. A model of no known family matches on the vendor prefix alone: that is evidence that
    ``_MODEL_FAMILIES`` is stale, not that the model cannot run (docs/architecture/fix-loop-one-cheap-try.md).

    Takes the already-fetched catalog, not a runtime, so this module never imports ``sova.ipc.runtime``.
    """
    if not model or not catalog:
        return True
    if model in catalog:
        return True
    vendor = _vendor_prefix(model)
    family = get_model_family(model)
    if family is None:
        return any(_vendor_prefix(candidate) == vendor for candidate in catalog)
    return any(get_model_family(candidate) == family and _vendor_prefix(candidate) == vendor for candidate in catalog)


def resolve_extraction_model(cfg: LLMConfig | None) -> str:
    """Resolve the model for extraction-tier sub-tasks (implementation notes, the review retro).

    Returns ``llm.routing["extraction"]`` when configured, else ``"haiku"``.
    """
    if cfg is not None:
        override = cfg.routing.get("extraction")
        if override:
            return override
    return "haiku"
