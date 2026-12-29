"""Pydantic configuration models for SOVA."""

from __future__ import annotations

import ipaddress
import json
import re
from decimal import Decimal
from functools import lru_cache
from typing import Annotated, ClassVar, Literal
from urllib.parse import urlparse

from pydantic import Field, PrivateAttr, ValidationInfo, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from sova.utils.logging import get_logger

log = get_logger(component="config.models")

# The Claude CLI's moving aliases; a setting that must name a pinned model rejects them.
_BARE_CLAUDE_ALIASES = frozenset({"opus", "sonnet", "haiku"})

# ``llm.routing`` keys of pipeline steps SOVA no longer has: a stored one is dropped, not an error.
_RETIRED_ROUTES = frozenset({"simplify", "self_review"})

# Shipped model defaults are explicit IDs, never one of the aliases above: an alias resolves to whatever the CLI
# picks next, which a backend such as Vertex may not serve (.claude/rules/architecture.md, "Model Selection System").
# The role fallbacks (reviewer, planner, review panel) use them too. sova/llm/backends.py:_SHIPPED_DEFAULT_TIERS
# maps each to the tier it replaced, so a project that never set the key keeps its Vertex or Bedrock candidate.
DEFAULT_OPUS_MODEL = "claude-opus-5-6"
DEFAULT_SONNET_MODEL = "claude-sonnet-5-6"


@lru_cache(maxsize=None)
def _warn_retired_routes(routes: tuple[str, ...]) -> None:
    """Warn once per process: config is loaded many times in one run."""
    log.warning("config.retired_routes_ignored", routes=list(routes))


_VALID_TASK_STATES = frozenset(
    {
        "backlog",
        "triaged",
        "researched",
        "in_progress",
        "in_review",
        "on_qa",
        "done",
        "needs_spec",
        "human_only",
    }
)

# Mirrors sova.adapters.priority.Priority's values; config sits below adapters in the import layering, so it
# cannot import the enum itself (tests/test_config.py pins the two to the same set).
_VALID_PRIORITY_LEVELS = frozenset({"blocker", "critical", "high", "medium", "low", "undefined"})

# Illustrative llm.model shape per vendor-specific provider type. Used only to
# make the "you must set llm.model" validation error actionable; SOVA never
# picks one of these automatically (see LLMConfig._default_model_for_litellm).
_VENDOR_MODEL_EXAMPLES = {
    "openai": "gpt-5",
    "ollama": "ollama/llama3.1",
    "vertex": "vertex_ai/gemini-2.5-pro",
}


class TaskSourceConfig(BaseSettings):
    """Task source configuration."""

    type: Literal["github", "jira"] = "github"

    # Scope of the watch loop's automatic pickup: a milestone, and comma-separated labels an issue must all carry
    milestone: str = ""
    labels: str = ""

    # GitHub Projects V2 board integration (0 = disabled)
    github_project_number: int = 0

    # Jira Cloud
    jira_base_url: str = ""
    jira_email: str = ""
    jira_api_token: str = Field("", repr=False)
    jira_project_key: str = ""
    jira_component: str = ""
    jira_jql_filter: str = ""
    jira_state_transitions: dict[str, str] = Field(default_factory=dict)
    jira_status_mapping: dict[str, str] = Field(default_factory=dict)
    jira_priority_mapping: dict[str, str] = Field(default_factory=dict)
    jira_track_agent_work: bool = False
    jira_display_name: str = ""

    @property
    def is_jira(self) -> bool:
        return self.type == "jira" and bool(self.jira_project_key) and bool(self.jira_base_url)

    def jira_issue_key(self, issue_number: str) -> str:
        """Return the full JIRA issue key, e.g. ``PROJ-48767``."""
        return f"{self.jira_project_key}-{issue_number}"

    def jira_browse_url(self, issue_number: str) -> str:
        """Return the JIRA browse URL for an issue."""
        return f"{self.jira_base_url.rstrip('/')}/browse/{self.jira_issue_key(issue_number)}"

    @field_validator("jira_status_mapping")
    @classmethod
    def _validate_status_mapping(cls, v: dict[str, str]) -> dict[str, str]:
        for jira_status, sova_state in v.items():
            if sova_state not in _VALID_TASK_STATES:
                raise ValueError(
                    f"Invalid SOVA state {sova_state!r} for JIRA status {jira_status!r}. "
                    f"Valid states: {', '.join(sorted(_VALID_TASK_STATES))}"
                )
        return v

    @field_validator("jira_priority_mapping")
    @classmethod
    def _validate_priority_mapping(cls, v: dict[str, str]) -> dict[str, str]:
        for jira_priority, level in v.items():
            if level.strip().lower() not in _VALID_PRIORITY_LEVELS:
                raise ValueError(
                    f"Invalid SOVA priority {level!r} for JIRA priority {jira_priority!r}. "
                    f"Valid priorities: {', '.join(sorted(_VALID_PRIORITY_LEVELS))}"
                )
        return v

    model_config = SettingsConfigDict(extra="ignore", env_prefix="SOVA_TASK_")


class LLMConfig(BaseSettings):
    """LLM provider configuration."""

    provider: Literal["claude-code", "litellm", "hybrid", "anthropic", "openai", "ollama", "vertex"] = "claude-code"
    model: str = ""
    fallback_model: str = ""
    api_base: str = ""
    api_key: str = Field("", repr=False)
    routing: dict[str, str] = Field(default_factory=dict)
    # Client-side alias map: generic tier names (opus/sonnet/fast/smart) to the
    # model IDs a given deployment actually serves. Resolved by
    # sova/llm/client.py:select_model (per-call) and sova/llm/provider.py:
    # create_provider (this field and fallback_model at construction time),
    # never inside a provider's own normalize_model_name. Empty default
    # reproduces today's resolution exactly.
    model_aliases: dict[str, str] = Field(default_factory=dict)
    # Backend-aware safety net for the six generic tier names (opus/sonnet/
    # haiku/fast/smart/cheap), and for a pinned candidate ID reached directly:
    # when the resolved value can't be served by the detected backend (e.g. a
    # bare tier name sent to Vertex/Bedrock via CLAUDE_CODE_USE_VERTEX/
    # CLAUDE_CODE_USE_BEDROCK, or a stale pinned ID left over from a backend
    # switch), it is corrected to a servable one: sova/llm/backends.py's
    # built-in candidate table on Vertex/Bedrock, or sova/llm/models.py's
    # subscription-valid mapping on firstParty (so SOVA resolves a bare tier
    # name itself rather than leaving it for the Claude CLI). Set False to
    # restore byte-identical passthrough resolution.
    resolve_tier_aliases: bool = True
    # Per-deployment override of the built-in Vertex/Bedrock tier candidate
    # table. Keyed "{backend}:{tier}" (backend one of firstparty/vertex/
    # bedrock/litellm, tier one of the six generic names); value a JSON array
    # or comma-separated ordered list of model IDs. Empty default uses the
    # built-in table.
    tier_candidates: dict[str, str] = Field(default_factory=dict)
    batch_eligible_tasks: list[str] = Field(default_factory=lambda: ["triage", "triage_enrich"])
    batch_gcs_bucket: str = ""
    batch_gcs_prefix: str = "sova-batch"
    batch_poll_interval: int = Field(60, gt=0)
    batch_timeout: int = Field(86400, gt=0)
    cli_timeout: int = Field(900, gt=0)
    # Fallback is owned by sova/llm/client.py. Set True only to restore the
    # legacy WorkflowEngine-driven advance as a rollback path.
    engine_owned_fallback: bool = False

    model_config = SettingsConfigDict(extra="ignore", env_prefix="SOVA_LLM_")

    @field_validator("routing", mode="after")
    @classmethod
    def _drop_retired_routes(cls, value: dict[str, str]) -> dict[str, str]:
        retired = sorted(value.keys() & _RETIRED_ROUTES)
        if retired:
            _warn_retired_routes(tuple(retired))
        return {step: model for step, model in value.items() if step not in _RETIRED_ROUTES}

    @model_validator(mode="after")
    def _default_model_for_litellm(self) -> LLMConfig:
        """Ensure litellm provider always has an explicit model."""
        if self.provider in ("litellm", "hybrid") and not self.model:
            self.model = "claude-sonnet-4-6"
        elif self.provider in _VENDOR_MODEL_EXAMPLES and not self.model:
            # Unlike litellm/hybrid (an Anthropic-first default makes sense),
            # these vendor-specific provider types have no shared default
            # model: guessing one would silently route to an unexpected paid
            # model instead of failing fast at config-validation time.
            raise ValueError(
                f"llm.provider={self.provider!r} requires an explicit llm.model "
                f"(e.g. {_VENDOR_MODEL_EXAMPLES[self.provider]!r})"
            )
        return self


class AgentConfig(BaseSettings):
    """Agent behavior configuration."""

    # Must match the sova/ipc/runtime.py:_RUNTIMES registry keys exactly (pinned by
    # tests/test_ipc.py::test_runtime_literal_matches_registry_and_settings_meta).
    runtime: Literal["claude-code", "aider", "codex"] = "claude-code"
    model: str = DEFAULT_OPUS_MODEL
    fallback_models: list[str] = Field(default_factory=list)
    max_budget: Decimal = Field(Decimal("10.00"), gt=0)
    max_issue_budget: Decimal = Field(Decimal("50.00"), gt=0)
    # Legacy flat timeout. No longer read by WorkflowEngine._step_timeout (see
    # step_timeout_normal/_complex below); still read directly by steps that
    # invoke the LLM outside the engine's hard timeout (research, spec,
    # rearrange_commits, confidence_score, address_review) and by
    # sova/mcp/tools.py.
    step_timeout: int = Field(1800, gt=0)
    # Per-tier bases read by WorkflowEngine._step_timeout() for every step
    # except develop (see DevelopConfig.step_timeout_normal/_complex) and
    # monitor_ci (ci.max_wait + 120, unaffected by tier). Defaults match the
    # old step_timeout base and its COMPLEX multiplier. A project that had
    # customized the legacy step_timeout does not have that customization
    # carried over automatically; it must also set these fields explicitly.
    step_timeout_normal: int = Field(1800, gt=0)
    step_timeout_complex: int = Field(2700, gt=0)
    env_passthrough: list[str] = Field(default_factory=list)
    # Claude Code only. Off: an agent loads no MCP server but the one mcp.atlassian configures.
    inherit_mcp_servers: bool = False
    # Claude Code only. On: a step that neither commits nor needs the network runs in Claude Code's sandbox.
    sandbox: bool = False

    model_config = SettingsConfigDict(extra="ignore", env_prefix="SOVA_AGENT_")


class CodexConfig(BaseSettings):
    """Codex CLI runtime configuration.

    Applies when ``agent.runtime = "codex"`` (the pipeline roles spawn through
    ``CodexRuntime``), and also when ``review.repo_context_agent`` is enabled
    (the reviewer's optional read-only repo-context sub-call reads ``model``
    regardless of ``agent.runtime``, since the reviewer never goes through
    any ``AgentRuntime`` at all; see ``ReviewerRole._gather_repo_context()``).

    Deliberately minimal: user-level Codex configuration (profiles, MCP
    servers, approval policy, reasoning effort) remains owned by Codex's own
    ``config.toml``. This section only covers what SOVA's spawn boundary
    needs to select a model and a sandbox policy per project.
    """

    # Empty means the Codex CLI's own configured default model is used.
    # CodexRuntime.spawn() never forwards the caller-supplied model (a Claude
    # model id resolved from agent.model) to `codex exec --model`; the
    # reviewer's repo-context sub-call honours this field the same way.
    model: str = ""
    # "danger-full-access" is deliberately not a valid value: the default
    # spawn surface must never grant Codex unrestricted filesystem/network
    # access. Deliberately NOT honoured by the repo-context sub-call, which
    # always hardcodes "read-only" regardless of this setting: do not "fix"
    # that inconsistency without re-checking the sub-call's threat model.
    sandbox: Literal["read-only", "workspace-write"] = "workspace-write"
    # Upper bound (seconds) on how long dashboard finalization waits for the
    # output reader to drain a Codex process's terminal JSONL event after
    # exit, before falling back to the exit code alone. See
    # sova/runs/finalize.py:_drain_stream_reader.
    reader_drain_timeout: float = Field(10.0, gt=0)
    # Codex CLI has no mechanism to enforce a dollar cap (CodexRuntime.spawn()
    # cannot pass max_budget_usd to `codex exec` the way ClaudeCodeRuntime
    # passes --max-budget-usd). Defaulting to False means spawn() rejects any
    # caller-supplied max_budget_usd outright rather than silently proceeding
    # with an unenforced cap that looks protective but is not: every pipeline
    # step passes agent.max_budget - ctx.cost_usd, so a project that sets
    # agent.runtime = "codex" must set this to True to run the pipeline at
    # all, a deliberate choice rather than a default that could be missed.
    # Set True to proceed anyway, accepting unbounded cost within one spawn
    # (logged at warning level on every such spawn). A metered spawn's
    # estimated cost still lands in ctx.cost_usd, so agent.max_budget and the
    # per-issue gate stop the run between steps. Issues #1128, #1394.
    allow_unenforced_budget: bool = False
    # Whether an authenticated Codex CLI session is billed against a flat-rate
    # ChatGPT subscription (no incremental per-call cost) or metered per token.
    # Defaults to "unknown" deliberately: neither the presence/absence of
    # CODEX_API_KEY nor `codex login status`'s logged-in/logged-out signal is
    # positive evidence of billing mode (an API key can also live in Codex's
    # own keyring via `codex login --api-key`, invisible to both checks), and
    # inferring SUBSCRIPTION from an unset env var risks the "treat unknown
    # cost as free" failure CostSource.SUBSCRIPTION exists to be distinct
    # from. Only an explicit operator declaration here promotes a spawn's
    # cost_source to SUBSCRIPTION; a CODEX_API_KEY env var, if set, still
    # always wins (confirmed metered), overriding this setting. "unknown" is
    # priced as metered (CostSource.ESTIMATED, from LiteLLM's price table),
    # so no separate "api" value: declaring metered billing explicitly would
    # change nothing, and offering it would let an operator believe they
    # recorded a fact that is actually discarded. Issues #1128, #1394.
    billing_mode: Literal["unknown", "subscription"] = "unknown"

    model_config = SettingsConfigDict(extra="ignore", env_prefix="SOVA_CODEX_")


class ReviewPanelConfig(BaseSettings):
    """Panel review configuration: focused dimension reviewers over a shared diff."""

    KNOWN_DIMENSIONS: ClassVar[frozenset[str]] = frozenset(
        {"correctness", "security", "error_handling", "design", "test_coverage"}
    )

    enabled: bool = False
    combined: bool = True
    dimensions: list[str] = Field(
        default_factory=lambda: ["correctness", "security", "error_handling", "design", "test_coverage"],
    )
    dimension_models: dict[str, str] = Field(default_factory=dict)
    line_proximity: int = Field(3, ge=0)

    model_config = SettingsConfigDict(extra="ignore", env_prefix="SOVA_REVIEW_PANEL_")

    @model_validator(mode="after")
    def _validate_dimensions(self) -> ReviewPanelConfig:
        unknown = set(self.dimensions) - self.KNOWN_DIMENSIONS
        if unknown:
            import warnings

            warnings.warn(
                f"Unknown review panel dimensions: {sorted(unknown)}. "
                f"Known: {sorted(self.KNOWN_DIMENSIONS)}. "
                "Unknown dimensions will use a generic prompt.",
                UserWarning,
                stacklevel=2,
            )
        return self


_DEFAULT_REREVIEW_REVISE_SEVERITY = 5


class ReviewConfig(BaseSettings):
    """Automated review configuration."""

    enabled: bool = True
    # Findings at or above this severity block the verdict and start a fix
    # round; findings below it are advisory (recorded, never discarded, but
    # do not block approval). Default matches the existing _SEVERITY_MEDIUM
    # boundary in core/review/formatting.py, so only LOW (1-2) becomes advisory.
    revise_severity: int = Field(3, ge=1, le=10)
    # Findings at or above this severity verdict as BLOCK rather than REVISE.
    # Default matches the existing _SEVERITY_CRITICAL boundary.
    block_severity: int = Field(7, ge=1, le=10)
    # The revise threshold for a re-review (a round after a fix cycle). A
    # re-review is never stricter than the first round: the higher of this and
    # revise_severity applies. Default 5 (HIGH): later rounds kept raising new
    # medium findings, few of them worth another full cycle, so they become
    # advisory there and the loop converges.
    rereview_revise_severity: int = Field(_DEFAULT_REREVIEW_REVISE_SEVERITY, ge=1, le=10)
    panel: ReviewPanelConfig = Field(default_factory=ReviewPanelConfig)
    protected_paths: list[str] = Field(default_factory=list)
    # Optional, narrowly-scoped sub-call: asks a read-only Codex sandbox for
    # extra repository context (beyond the diff) to fold into the existing
    # LLM-driven review prompt. Off by default so an OpenAI/Anthropic-backed
    # reviewer is not forced to have Codex installed. The sub-call never gets
    # a GitHub token or database access; see
    # ReviewerRole._gather_repo_context().
    repo_context_agent: bool = False
    # Upper bound (seconds) the repo-context sub-call is allowed to run before
    # being treated as a failure (review proceeds diff-only).
    repo_context_timeout: float = Field(120.0, gt=0)
    # Upper bound (characters) kept from the sub-call's last agent message.
    # Deliberately a dedicated budget rather than reusing codex.py's
    # _MAX_CONTENT_CHARS (2000): that constant is a display cap for a
    # terminal stream, and tying this feature's usefulness to a future
    # tightening of that unrelated cap would silently shrink it.
    repo_context_max_chars: int = Field(8000, gt=0)
    # An approving review that recorded advisory findings resolves to one address cycle that fixes them (#1736);
    # a pass that changes at most final_fix_pass_max_lines lines of the PR's patch then goes to Integrate without
    # a re-review. 0 is a legitimate limit: every pass that changed a line is then re-reviewed.
    final_fix_pass: bool = True
    final_fix_pass_max_lines: int = Field(150, ge=0)

    model_config = SettingsConfigDict(extra="ignore", env_prefix="SOVA_REVIEW_")

    @model_validator(mode="after")
    def _validate_severity_thresholds(self) -> ReviewConfig:
        if self.revise_severity > self.block_severity:
            raise ValueError(
                f"review.revise_severity ({self.revise_severity}) must be <= "
                f"review.block_severity ({self.block_severity})"
            )
        # The default is not rejected: a config valid before this field existed (block_severity below 5) must
        # still load, and revise_at() caps the default at block_severity. Tracking "was it set" through
        # model_fields_set would break on a dump and re-validate, which marks every field as set.
        if (
            self.rereview_revise_severity != _DEFAULT_REREVIEW_REVISE_SEVERITY
            and self.rereview_revise_severity > self.block_severity
        ):
            raise ValueError(
                f"review.rereview_revise_severity ({self.rereview_revise_severity}) must be <= "
                f"review.block_severity ({self.block_severity})"
            )
        return self

    def revise_at(self, *, rereview: bool) -> int:
        """Return the revise threshold for a first review or a re-review (never stricter than the first)."""
        if not rereview:
            return self.revise_severity
        # The cap only ever changes the default (the validator rejects any other value above block_severity).
        return max(self.revise_severity, min(self.rereview_revise_severity, self.block_severity))


class DevelopConfig(BaseSettings):
    """Inner check loop configuration for the develop step.

    Most timeout defaults are sized from measured step durations rather than
    guessed: across two production projects the p90 of *successful* develop
    steps was 1172s and 1365s, p95 ~1500s, max 2344s. The previous 1200s
    step_timeout therefore sat at the p90 of work that would otherwise have
    succeeded, killing roughly the slowest tenth of viable develop steps.
    fix_timeout's 600s bump is directly evidenced by observed
    "Command timed out after 180s" failures, and max_fix_time's 1800s is a
    clean arithmetic fit for two fix_timeout-bounded cycles. check_timeout's
    300->600 bump is not backed by an equivalent measurement of check-phase
    (e.g. ``make check``) duration alone; it was raised for consistency with
    the other budgets since a longer timeout is strictly safer. Revisit with
    real check-phase duration data if this proves too conservative or too
    loose.
    """

    max_fix_cycles: int = Field(3, ge=0)
    check_timeout: int = Field(600, gt=0)
    # How long a full check (this step's, the test baseline's, the regression run's) waits for the machine-wide
    # turn before it gives up; check_timeout starts only once the turn is held. Covers two checks ahead at 2700s.
    check_queue_timeout: int = Field(7200, gt=0)
    guard_test_weakening: bool = True
    max_fix_time: int = Field(1800, gt=0)
    fix_timeout: int = Field(600, gt=0)
    # Legacy flat timeout. DevelopStep's ceiling for its own /develop
    # invocation, which is further shortened to leave one worst-case fix
    # cycle of the step's outer deadline (deliberately not tier-aware: the
    # widened complex-tier headroom on step_timeout_complex below must reach
    # the inner check/fix loop, not just the LLM call itself).
    step_timeout: int = Field(2400, gt=0)
    # Per-tier bases for the develop step's outer hard timeout, read by
    # WorkflowEngine._step_timeout(). Deliberately NOT clamped by
    # agent.step_timeout_normal/_complex: the step-specific knob is more
    # specific and must win (see the regression documented on
    # WorkflowEngine._step_timeout).
    step_timeout_normal: int = Field(2400, gt=0)
    step_timeout_complex: int = Field(3600, gt=0)
    # Bounds the tracker round-trip DevelopStep falls back to when an earlier
    # step (SyncStep/FetchTaskStep) was skipped from the pipeline and
    # ctx.task is still None at spec-freshness-check time. DevelopStep
    # otherwise does no network I/O of its own, so a hanging tracker call
    # must not be able to silently eat into the step's own timeout budget.
    task_fetch_timeout: int = Field(15, gt=0)

    model_config = SettingsConfigDict(extra="ignore", env_prefix="SOVA_DEVELOP_")


class ValidateConfig(BaseSettings):
    """Pre-push hook validation and fix loop configuration.

    ``fix_timeout`` is shared by ValidateStep and MonitorCIStep, so it is not
    covered by raising ``develop.fix_timeout`` alone.
    """

    fix_timeout: int = Field(600, gt=0)
    max_fix_attempts: int = Field(2, ge=0)
    hook_timeout: int = Field(120, gt=0)
    gate_timeout: int = Field(60, gt=0)
    verify_timeout: int = Field(0, ge=0)
    # The comment and docstring length check on added Python lines (sova.core.local_prose_rules).
    prose_budget: bool = True
    max_comment_block_lines: int = Field(6, ge=1)
    max_docstring_lines: int = Field(8, ge=1)

    model_config = SettingsConfigDict(extra="ignore", env_prefix="SOVA_VALIDATE_")


class CIConfig(BaseSettings):
    """CI monitoring configuration."""

    poll_interval: int = Field(60, gt=0)
    max_wait: int = Field(1500, gt=0)
    no_checks_grace_period: int = Field(120, ge=0)
    # Capped at 3 to bound CI-fix spend.
    max_fix_attempts: int = Field(2, ge=0, le=3)
    exclude_checks: list[str] = Field(default_factory=list)
    # Adding this label to a PR starts its full test suite; `sova pr wait-ci` adds it at integration. Empty: no label.
    full_suite_label: str = ""

    model_config = SettingsConfigDict(extra="ignore", env_prefix="SOVA_CI_")

    @field_validator("full_suite_label")
    @classmethod
    def _strip_full_suite_label(cls, value: str) -> str:
        return value.strip()


class ConfidenceConfig(BaseSettings):
    """Confidence scoring configuration for the developer pipeline.

    Advisory by default: the score is computed and persisted but does not
    influence handoff routing unless ``gate_enabled`` is also set.
    """

    enabled: bool = False
    gate_enabled: bool = False
    auto_merge_threshold: int = Field(80, ge=0, le=100)
    review_threshold: int = Field(60, ge=0, le=100)
    critical_threshold: int = Field(50, ge=0, le=100)
    model: str = DEFAULT_SONNET_MODEL
    max_budget_usd: Decimal = Field(Decimal("0.05"), gt=0)

    model_config = SettingsConfigDict(extra="ignore", env_prefix="SOVA_CONFIDENCE_")

    @model_validator(mode="after")
    def _thresholds_ordered(self) -> ConfidenceConfig:
        if self.gate_enabled and not self.enabled:
            raise ValueError("confidence gating requires confidence scoring to be enabled")
        if not (self.critical_threshold <= self.review_threshold <= self.auto_merge_threshold):
            raise ValueError("confidence thresholds must satisfy critical <= review <= auto_merge")
        return self


class WatchConfig(BaseSettings):
    """Watch mode configuration."""

    interval_active: int = Field(300, gt=0)
    interval_idle: int = Field(1800, gt=0)
    veto_seconds: int = Field(30, gt=0)
    # The label a maintainer applies to accept an outsider's issue for automatic pickup (empty: none accepted).
    # Not an ``agent:`` label: those are SOVA's own state labels.
    accept_label: str = "sova:accepted"

    model_config = SettingsConfigDict(extra="ignore", env_prefix="SOVA_WATCH_")


class WorktreeConfig(BaseSettings):
    """Worktree management configuration."""

    copy_files: list[str] = Field(default_factory=lambda: [".env", ".env.local"])

    model_config = SettingsConfigDict(extra="ignore", env_prefix="SOVA_WORKTREE_")


# Conventional-commit types/scopes accepted from an LLM-proposed commit subject
# or PR title (sova/core/steps/commit_convention.py). SOVA's own convention
# (AGENTS.md "Commit Messages", invariants/commit-format.sh). They are not the
# CommitConfig field defaults: the loader resolves an unset list per project
# (sova/config/commit_lists.py) and yields these lists only for the SOVA
# repository itself.
# The shape every configured commit.types entry must match: a
# conventional-commit type segment, never capitalized or hyphenated, matching
# sova/core/steps/commit_convention.py's _LINE_RE type group exactly, so a
# configured type can always validate a line built from it.
_TYPE_RE = re.compile(r"^[a-z][a-z0-9]*$")

# Scopes have no such parsing constraint (commit_convention._LINE_RE's scope
# group is "[^)]+", matching anything but a closing paren), so this is
# deliberately wider than _TYPE_RE: a project's real convention routinely
# uses hyphenated or underscored scopes (e.g. "api-gateway", "health_score"),
# and rejecting those would leave it stuck on SOVA's own scope list, the
# exact drift this configuration exists to stop.
_SCOPE_RE = re.compile(r"^[a-z][a-z0-9_-]*$")

DEFAULT_COMMIT_TYPES: tuple[str, ...] = ("feat", "fix", "refactor", "test", "docs", "chore", "ci")

# What a project with no commit convention of its own gets: the conventional set without "ci" (which needs a
# scopeless form). The CommitConfig field defaults, so only the loader's SOVA-repository gate yields the SOVA lists.
FALLBACK_COMMIT_TYPES: tuple[str, ...] = ("feat", "fix", "refactor", "test", "docs", "chore")
DEFAULT_COMMIT_SCOPES: tuple[str, ...] = (
    "dashboard",
    "commands",
    "personas",
    "invariants",
    "knowledge",
    "cli",
    "docs",
    "scheduler",
    "ipc",
    "adapters",
    "roles",
    "core",
    "config",
    "supervisor",
    "mcp",
    "monitoring",
    "db",
    "awareness",
    "oversight",
    "work",
    "runs",
    "deps",
)


class CommitConfig(BaseSettings):
    """Commit and PR configuration."""

    format: Literal["conventional", "freeform"] = "conventional"
    ai_coauthor: bool = True
    author: str = ""
    pr_title_format: Literal["conventional", "freeform"] = "conventional"
    branch_naming: Literal["conventional", "freeform"] = "conventional"
    types: list[str] = Field(default_factory=lambda: list(FALLBACK_COMMIT_TYPES))
    scopes: list[str] = Field(default_factory=list)
    # Time budget of one PR-body LLM call. A timed-out first call is retried once with half the diff it
    # first sent (at most half of pr_body_diff_cap). 120s used to cut off a real diff at ~114s.
    pr_body_timeout: int = Field(300, gt=0)
    # Largest diff (characters) the PR-body prompt carries; a longer one is cut to this size after the diff stat.
    pr_body_diff_cap: int = Field(8000, gt=0)

    model_config = SettingsConfigDict(extra="ignore", env_prefix="SOVA_COMMIT_")

    @field_validator("types", "scopes", mode="after")
    @classmethod
    def _validate_type_scope_entries(cls, value: list[str], info: ValidationInfo) -> list[str]:
        """Reject an empty types list or an entry a conventional-commit line could never carry.

        ``sova/core/steps/commit_convention.py``'s ``is_valid_commit_line()``
        rejects any type/scope outside this list, and its fallback builder
        (``resolve_default_scope``/``resolve_default_type``) has nothing safe
        to fall back to once the list is empty or holds a value its own regex
        can't match (capitalized, hyphenated, ...): both ends of that pipeline
        would then produce a commit line that can never validate, raising out
        of ``CommitStep``. Catching the typo here, at config-set time, with a
        message naming the exact bad entry, is cheaper than discovering it
        mid-pipeline on an autonomous run.
        """
        pattern = _TYPE_RE if info.field_name == "types" else _SCOPE_RE
        shape = (
            "lowercase, alphanumeric, starting with a letter"
            if info.field_name == "types"
            else "lowercase letters, digits, '_' or '-', starting with a letter"
        )
        cleaned = [v.strip() for v in value]
        invalid = [v for v in cleaned if not pattern.match(v)]
        if invalid:
            raise ValueError(
                f"commit.{info.field_name} entries must match {pattern.pattern!r} ({shape}); invalid: {invalid!r}"
            )
        # An empty scope list is valid: it means no scope restriction (a project whose history has no scopes).
        if not cleaned and info.field_name == "types":
            raise ValueError("commit.types must not be empty")
        return cleaned


# The suitability labels by triage verdict. An issue carries at most one of them.
EXCLUSIVE_LABELS_BY_KEY: dict[str, str] = {
    "ready": "agent:ready",
    "interactive": "agent:interactive-recommended",
    "human_only": "agent:human-only",
}


class TriageConfig(BaseSettings):
    """Triage role configuration."""

    auto_label: bool = True
    min_confidence: float = Field(0.7, ge=0, le=1)

    mode: Literal["full", "comment", "dry_run"] = "full"
    write_body: bool = True
    write_transition: bool = True
    labels: dict[str, str] = Field(default_factory=dict)
    skip_title_prefixes: list[str] = Field(default_factory=list)
    skip_labels: list[str] = Field(default_factory=list)
    interactive_title_prefixes: list[str] = Field(default_factory=list)
    interactive_labels: list[str] = Field(default_factory=list)

    # Quality gate
    min_quality_score: int = Field(4, ge=0, le=8)
    auto_enrich: bool = False

    model_config = SettingsConfigDict(extra="ignore", env_prefix="SOVA_TRIAGE_")


class ServerConfig(BaseSettings):
    """Server daemon configuration."""

    host: str = "127.0.0.1"
    port: int = 8111
    pid_file: str = ""
    # The single-project watch loop picks up tracker issues on its own, so it runs only when an operator turns it on.
    scheduler_enabled: bool = False
    log_max_bytes: int = 10_485_760
    log_backup_count: int = 5
    # Daily SQLite backups (`<db>.db.daily`, `.db.daily.1`, ...) the server keeps; separate from the pre-migration
    # `.db.bak` pair, which this never rotates.
    db_backup_generations: int = Field(7, ge=1)

    model_config = SettingsConfigDict(extra="ignore", env_prefix="SOVA_SERVER_")


class NotificationConfig(BaseSettings):
    """Notification configuration for human-in-the-loop."""

    desktop: bool = False
    slack_webhook_url: str = Field("", repr=False)

    email_enabled: bool = False
    email_to: str = ""
    email_from: str = ""
    email_smtp_host: str = ""
    email_smtp_port: int = 587
    email_smtp_starttls: bool = True
    email_smtp_user: str = Field("", repr=False)
    email_smtp_password: str = Field("", repr=False)

    # The path of a webhook URL is often its credential (a token in the URL), so it is a secret like the Slack one.
    webhook_url: str = Field("", repr=False)
    webhook_headers: str = Field("", repr=False)

    # Self-hosted ntfy server (JSON publish to the server root). Skipped when url or topic is empty.
    ntfy_url: str = ""
    ntfy_topic: str = ""
    # Plain kind strings (see NotificationKind): the per-kind filter applies to ntfy only.
    # NoDecode: pydantic-settings must not JSON-decode the env value, so SOVA_NOTIFICATION_NTFY_EVENTS accepts
    # comma-separated text as well as a JSON array (see _split_ntfy_events).
    ntfy_events: Annotated[list[str], NoDecode] = Field(default_factory=lambda: ["needs_human", "failed"])
    # Bearer token. Read through keyring_store.resolve_ntfy_token() at send time, never logged.
    ntfy_token: str = Field("", repr=False)
    # Dashboard base URL used to build the notification click/url link.
    link_base_url: str = ""

    @field_validator("ntfy_events", mode="before")
    @classmethod
    def _split_ntfy_events(cls, v: object) -> list[str]:
        """Normalize to a list of lowercase, stripped kind strings; never raise and never return a non-list.

        Accepts comma-separated text, a JSON array string (an env override arrives as text), or a real list
        (TOML or DB). Malformed text such as ``[needs_human`` falls back to comma splitting, non-string
        elements are coerced with ``str()``, and empty entries are dropped. An unknown kind is not rejected
        here: notify() ignores it with a warning (a stored value must never make load_config() raise).
        """
        items: list[object]
        if isinstance(v, str):
            text = v.strip()
            parsed: object = None
            if text.startswith("["):
                try:
                    parsed = json.loads(text)
                except json.JSONDecodeError:
                    parsed = None
                    text = text.strip("[]")
            if isinstance(parsed, list):
                items = parsed
            else:
                items = [part.strip(" \t'\"") for part in text.split(",")]
        elif isinstance(v, (list, tuple, set, frozenset)):
            items = list(v)
        elif v is None:
            items = []
        else:
            items = [v]
        return [entry for entry in (str(item).strip().lower() for item in items) if entry]

    model_config = SettingsConfigDict(extra="ignore", env_prefix="SOVA_NOTIFICATION_")


class RolesConfig(BaseSettings):
    """Agent roles configuration."""

    default: str = "developer"
    # Empty by design, like developer_model below: a non-empty default would
    # silently retarget every research/spec run away from the operator's
    # pinned agent.model (see .claude/rules/architecture.md and #619/#702).
    researcher_model: str = ""
    triage_model: str = DEFAULT_SONNET_MODEL
    reviewer_model: str = DEFAULT_SONNET_MODEL
    # Empty by design: a non-empty default would short-circuit complexity-based
    # routing for every developer run, since role config outranks it.
    developer_model: str = ""
    planner_model: str = DEFAULT_SONNET_MODEL
    # Pins the model the coding-agent runtime runs for this role's tool-using
    # pipeline steps, ahead of the routed model above (issue #1039). Sourced
    # from the runtime's own catalog (layer 1), unlike the *_model fields,
    # which also drive text-only LLM calls (layer 2). Empty means no pin.
    # Only developer has a field: it is the only role whose steps reach the
    # runtime (requires_tools), so a reviewer/researcher/planner/triage pin
    # would silently do nothing. A role gaining such steps adds its field
    # here and to _RUNTIME_MODEL_FIELDS.
    developer_runtime_model: str = ""
    # Models tried in order when the role's model hits a billing or rate-limit error (#1463). None (the
    # default) uses agent.fallback_models; an empty list means the role has no fallbacks.
    triage_fallback_models: list[str] | None = None
    researcher_fallback_models: list[str] | None = None
    developer_fallback_models: list[str] | None = None
    reviewer_fallback_models: list[str] | None = None
    planner_fallback_models: list[str] | None = None
    nicknames: dict[str, str] = Field(default_factory=dict)

    model_config = SettingsConfigDict(extra="ignore", env_prefix="SOVA_ROLES_")

    def runtime_model_for(self, role: str) -> str:
        """Return *role*'s runtime-model pin, or "" when it has none or no field."""
        field_name = _RUNTIME_MODEL_FIELDS.get(role)
        return getattr(self, field_name) if field_name else ""

    def fallback_models_for(self, role: str | None) -> list[str] | None:
        """Return *role*'s own fallback list, or None when it has none set (or no field), so the default applies."""
        field_name = ROLE_FALLBACK_FIELDS.get(role or "")
        return getattr(self, field_name) if field_name else None


_RUNTIME_MODEL_FIELDS: dict[str, str] = {"developer": "developer_runtime_model"}

# The roles with their own fallback list, by the role name a run carries (ExecutionContext.role, and the name
# sova.llm.client.running_role() is given). "planner" covers both the supervisor planner and the Planner role.
ROLE_FALLBACK_FIELDS: dict[str, str] = {
    "triage": "triage_fallback_models",
    "researcher": "researcher_fallback_models",
    "developer": "developer_fallback_models",
    "reviewer": "reviewer_fallback_models",
    "planner": "planner_fallback_models",
}

# The roles a runtime-model pin applies to, from either source (the config
# field above or the launch modal's per-run override). One set, read by
# sova.ipc.runtime.resolve_runtime_model_pin() and the dashboard's start path,
# so the sources cannot disagree about which roles can be pinned.
RUNTIME_MODEL_PIN_ROLES: frozenset[str] = frozenset(_RUNTIME_MODEL_FIELDS)


class SpecConfig(BaseSettings):
    """Specification step configuration."""

    threshold: Literal["always", "trivial", "simple", "moderate", "complex", "never"] = "moderate"
    auto_approve_simple: bool = True

    model_config = SettingsConfigDict(extra="ignore", env_prefix="SOVA_SPEC_")


class PipelineConfig(BaseSettings):
    """Pipeline orchestration configuration."""

    auto_handoff: bool = True
    auto_address_review: bool = True
    max_address_review_cycles: int = Field(3, ge=0)

    model_config = SettingsConfigDict(extra="ignore", env_prefix="SOVA_PIPELINE_")


class PipelineDefinitions(BaseSettings):
    """User-overridable step pipeline definitions.

    Step names must match sova.core.steps.STEP_REGISTRY keys; a step an older
    version had (RETIRED_STEPS) is dropped with a warning. An empty list
    falls back to the built-in hardcoded pipeline (defaults below mirror
    sova/core/steps/__init__.py; this module cannot import from sova.core to
    avoid a circular import, since sova.core.context imports this module).

    validate_pipeline() only checks explicit ordering constraints (e.g.
    'commit' before 'push') and build_pipeline() only rejects unknown or
    duplicated step names. Neither models implicit dependencies between
    steps: removing a step whose output a later step relies on (e.g.
    dropping 'create_worktree' while keeping 'develop', which needs a
    worktree to edit) is not caught at config-load time and will fail at
    runtime instead, inside whichever downstream step first needs the
    missing state.
    """

    developer: list[str] = Field(
        default_factory=lambda: [
            "sync",
            "assess",
            "create_worktree",
            "capture_baseline",
            "develop",
            "check_new_code",
            "check_new_code_rules",
            "commit",
            "validate",
            "review",
            "address_review",
            "revalidate",
            "push",
            "create_pr",
            "post_review_summary",
            "wait_for_external_reviews",
            "address_external_findings",
            "monitor_ci",
            "address_sonarcloud_findings",
            "confidence_score",
            "handoff_to_reviewer",
        ]
    )
    address_review: list[str] = Field(
        default_factory=lambda: [
            "ensure_worktree",
            "rebase",
            "address_review",
            "rearrange_commits",
            "validate",
            "push",
            "resolve_review_threads",
            "refresh_pr_body",
            "monitor_ci",
            "address_sonarcloud_findings",
            "resolve_external_reviews",
            "handoff_to_reviewer",
        ]
    )
    researcher: list[str] = Field(default_factory=lambda: ["fetch_task", "research", "spec"])

    model_config = SettingsConfigDict(extra="ignore", env_prefix="SOVA_PIPELINES_")


class SonarCloudConfig(BaseSettings):
    """SonarCloud-specific configuration."""

    project_key: str = ""
    coverage_threshold: Decimal = Decimal("80.0")
    # The pre-push check_new_code step: new-code coverage from coverage.xml plus the local SonarCloud rules.
    local_precheck: bool = True
    # Also bounds the passes for prose findings (validation.prose_budget), which run without SonarCloud too.
    local_precheck_attempts: int = Field(2, ge=0)

    model_config = SettingsConfigDict(extra="ignore", env_prefix="SOVA_SONARCLOUD_")


class CodeRabbitConfig(BaseSettings):
    """CodeRabbit-specific configuration (uses gh CLI auth)."""

    trigger_review: bool = False

    model_config = SettingsConfigDict(extra="ignore", env_prefix="SOVA_CODERABBIT_")


class ExternalReviewsConfig(BaseSettings):
    """External review tool integration for the developer pipeline."""

    enabled: bool = False
    tools: list[str] = Field(default_factory=list)
    poll_interval: int = Field(30, gt=0)
    timeout: int = Field(15, gt=0)
    # address_external_findings leaves its findings to the steps after CI: monitor_ci folds them into its first
    # fix of a red head, address_sonarcloud_findings into its SonarCloud fix, so they share a push.
    batch_fixes: bool = True

    sonarcloud: SonarCloudConfig = Field(default_factory=SonarCloudConfig)
    coderabbit: CodeRabbitConfig = Field(default_factory=CodeRabbitConfig)

    model_config = SettingsConfigDict(extra="ignore", env_prefix="SOVA_EXTERNAL_REVIEWS_")

    @property
    def sonarcloud_configured(self) -> bool:
        """True when this project has SonarCloud set up for SOVA to read: enabled, listed, and keyed."""
        return self.enabled and "sonarcloud" in self.tools and bool(self.sonarcloud.project_key)


# Person profile fields an LDAP directory can fill, and the standard (inetOrgPerson / RFC 2798)
# attributes they read by default. A field without a default has no standard attribute.
LDAP_PROFILE_FIELDS: tuple[str, ...] = (
    "job_title",
    "cost_center",
    "cost_center_desc",
    "organization",
    "team_lead",
    "geo",
    "location",
)
DEFAULT_LDAP_ATTRIBUTE_MAP: dict[str, str] = {
    "job_title": "title",
    "cost_center": "departmentNumber",
    "organization": "o",
    "location": "l",
}


class LdapConfig(BaseSettings):
    """LDAP directory configuration for issue routing and reviewer suggestions.

    Opt-in and organization-specific: ``server``, ``base_dn`` and ``group_base_dn``
    have no default. Enabling LDAP while ``server`` or ``base_dn`` is empty is a no-op
    that logs ``ldap.not_configured`` instead of querying a directory nobody chose
    (``group_base_dn`` is only needed for team mappings). Queries may require VPN
    connectivity; callers must degrade gracefully to ``github_user`` when the
    directory is unreachable.
    """

    enabled: bool = False
    server: str = ""
    base_dn: str = ""
    group_base_dn: str = ""
    timeout_seconds: int = Field(5, gt=0)
    cache_ttl_seconds: int = Field(300, ge=0)
    # Directory-specific naming attribute for a person's unique id. Most OpenLDAP-derived
    # directories use "uid"; Active Directory-derived servers commonly use "sAMAccountName"
    # instead. Used for person-search filters, requested attributes, and parsing uids out of
    # group-member DNs.
    uid_attribute: str = "uid"
    # Cleartext (non-ldaps://) servers are rejected by default (CWE-319). Set True only for a
    # local development directory that has no TLS listener.
    allow_insecure: bool = False
    # Optional PEM CA bundle path for validating the server certificate. Empty string uses the
    # system trust store.
    ca_cert_file: str = ""
    # Maps a technical area/component label (e.g. "auth", "dashboard") to an LDAP group cn.
    # Assignment suggestions only auto-assign when a label resolves through this mapping to
    # exactly one group member; otherwise the match is a suggestion only.
    team_mapping: dict[str, str] = Field(default_factory=dict)
    # Maps a github_user to its corresponding LDAP uid, since the two identifiers are frequently
    # different (e.g. GitHub username vs. Kerberos id). Unmapped users fall back to using
    # github_user as the LDAP uid directly (a best-effort assumption, not a guarantee).
    uid_mapping: dict[str, str] = Field(default_factory=dict)
    # Maps a Person profile field to the directory attribute that holds it. The defaults are
    # standard inetOrgPerson attributes; entries you set are merged over them, so a directory
    # with its own schema overrides only the fields it names. An empty attribute name turns a
    # field off, and a field with no attribute stays empty.
    attribute_map: dict[str, str] = Field(default_factory=lambda: dict(DEFAULT_LDAP_ATTRIBUTE_MAP))

    model_config = SettingsConfigDict(extra="ignore", env_prefix="SOVA_LDAP_")

    @field_validator("attribute_map")
    @classmethod
    def _known_profile_fields(cls, value: dict[str, str]) -> dict[str, str]:
        unknown = sorted(set(value) - set(LDAP_PROFILE_FIELDS))
        if unknown:
            msg = f"ldap.attribute_map has unknown field(s) {unknown}; valid fields: {list(LDAP_PROFILE_FIELDS)}"
            raise ValueError(msg)
        return {**DEFAULT_LDAP_ATTRIBUTE_MAP, **value}

    @model_validator(mode="after")
    def _require_secure_scheme(self) -> LdapConfig:
        if self.server and not self.allow_insecure and urlparse(self.server).scheme != "ldaps":
            msg = (
                f"ldap.server must use the ldaps:// scheme (got {self.server!r}). "
                "Set ldap.allow_insecure = true for a development-only cleartext directory."
            )
            raise ValueError(msg)
        return self


class EgressConfig(BaseSettings):
    """Egress filter configuration for outbound text scanning."""

    mode: Literal["off", "warn", "block"] = "warn"

    model_config = SettingsConfigDict(extra="forbid", env_prefix="SOVA_EGRESS_")


class SecurityConfig(BaseSettings):
    """Prompt injection guard configuration."""

    prompt_guard: bool = True
    prompt_guard_threshold: float = Field(0.7, ge=0, le=1)
    custom_deny_patterns: list[str] = Field(default_factory=list)

    model_config = SettingsConfigDict(extra="ignore", env_prefix="SOVA_SECURITY_")


class DashboardConfig(BaseSettings):
    """Dashboard UI configuration."""

    confirm_model: Literal["complex_only", "always", "never"] = "complex_only"
    gc_on_startup: bool = False
    port: int = 8111
    rate_limit_per_minute: int = 60
    csrf_secret: str = Field("", repr=False)
    # Directories the setup wizard may browse, scan, install into and configure. `~` is expanded.
    # The project the dashboard was started with is always allowed in addition to these.
    setup_roots: list[str] = Field(default_factory=lambda: ["~"])
    # Issue numbers the Work board leaves out of "Up next". Display only: hiding changes no label, tracker
    # state, queue entry or supervisor decision.
    hidden_issues: list[int] = Field(default_factory=list, json_schema_extra={"items": {"exclusiveMinimum": 0}})

    @field_validator("hidden_issues", mode="before")
    @classmethod
    def _validate_hidden_issues_items(cls, v: list[int]) -> list[int]:
        if not isinstance(v, list):
            return v
        for item in v:
            if type(item) is not int or item <= 0:
                msg = f"hidden_issues items must be positive integers, got {item!r}"
                raise ValueError(msg)
        return v

    # HTTPS origins of a reverse proxy in front of the loopback bind (Tailscale Serve), stored
    # normalized as `https://host` or `https://host:port`. Each one is trusted as a Host and an
    # Origin, and a request addressed to it must carry an allowed `Tailscale-User-Login`
    # (`sova/dashboard/security.py`, `ProxyIdentityMiddleware`). The bind itself stays loopback.
    proxy_origins: list[str] = Field(default_factory=list)
    proxy_allowed_logins: list[str] = Field(default_factory=list)

    model_config = SettingsConfigDict(extra="ignore", env_prefix="SOVA_DASHBOARD_")

    @field_validator("proxy_origins", mode="after")
    @classmethod
    def _normalize_proxy_origins(cls, value: list[str]) -> list[str]:
        """Normalize each entry to the exact `Origin` a browser sends, or reject it.

        Only `https` is accepted: Tailscale Serve terminates TLS, and the identity header it
        sets means nothing on a plain-HTTP hop. A path, query, fragment or userinfo is
        refused rather than dropped, since it signals a URL was pasted where an origin was
        meant. A loopback or wildcard host is refused, and so is a `*` in the host (Starlette's
        trusted-host check treats it as a glob, which would let any Host through): either would
        put the identity check in front of the loopback dashboard itself, which has no proxy to
        set the header.
        """
        normalized: list[str] = []
        for raw in value:
            entry = raw.strip()
            parts = urlparse(entry)
            if parts.scheme.lower() != "https":
                raise ValueError(f"proxy origin {entry!r} must start with https://")
            if parts.path not in ("", "/") or parts.query or parts.fragment or parts.params or "@" in parts.netloc:
                raise ValueError(f"proxy origin {entry!r} must be scheme://host[:port] only, without a path")
            try:
                port = parts.port
            except ValueError as exc:
                raise ValueError(f"proxy origin {entry!r} has an invalid port") from exc
            host = (parts.hostname or "").lower()
            if not host:
                raise ValueError(f"proxy origin {entry!r} has no host")
            if "*" in host or host == "localhost" or _is_loopback_or_wildcard_ip(host):
                raise ValueError(f"proxy origin {entry!r} must name the proxy, not a loopback or wildcard address")
            shown = f"[{host}]" if ":" in host else host
            origin = f"https://{shown}" if port in (None, 443) else f"https://{shown}:{port}"
            if origin not in normalized:
                normalized.append(origin)
        return normalized

    @field_validator("proxy_allowed_logins", mode="after")
    @classmethod
    def _clean_proxy_logins(cls, value: list[str]) -> list[str]:
        """Strip each login and reject an empty one, which could never match a real header."""
        cleaned = [v.strip() for v in value]
        if any(not v for v in cleaned):
            raise ValueError("proxy_allowed_logins entries must not be empty")
        return cleaned


def _is_loopback_or_wildcard_ip(host: str) -> bool:
    """True when `host` is an IP literal on the loopback interface or the unspecified address."""
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return False
    return addr.is_loopback or addr.is_unspecified


class AtlassianMCPConfig(BaseSettings):
    """mcp-atlassian sidecar server configuration (Confluence + enhanced Jira access).

    Opt-in per project. Separate from ``TaskSourceConfig``'s Jira fields: this drives
    a read-only MCP tool server (github.com/sooperset/mcp-atlassian) exposed to agents
    for research/context, not the TaskAdapter used for issue state transitions.
    """

    enabled: bool = False
    jira_url: str = ""
    confluence_url: str = ""
    auth_type: Literal["pat", "api_token"] = "api_token"
    email: str = ""
    token: str = Field("", repr=False)
    read_only: bool = True
    toolsets: list[str] = Field(default_factory=lambda: ["default"])

    model_config = SettingsConfigDict(extra="ignore", env_prefix="SOVA_MCP_ATLASSIAN_")


class MCPConfig(BaseSettings):
    """MCP (Model Context Protocol) endpoint configuration."""

    enabled: bool = True
    token_secret: str = Field("", repr=False)
    token_expiry_hours: int = Field(24, gt=0)
    atlassian: AtlassianMCPConfig = Field(default_factory=AtlassianMCPConfig)

    model_config = SettingsConfigDict(extra="ignore", env_prefix="SOVA_MCP_")


class OutputConfig(BaseSettings):
    """Agent output storage configuration."""

    retention_days: int = Field(30, ge=1)
    # Step history of finished runs. A year covers the Reliability page's longest window (365 days) and its default
    # six-month usage view, which split developer runs by their step rows.
    step_retention_days: int = Field(365, ge=1)

    model_config = SettingsConfigDict(extra="ignore", env_prefix="SOVA_OUTPUT_")


class FeedConfig(BaseSettings):
    """Activity feed (chat-style cockpit) configuration."""

    retention_days: int = Field(30, ge=1)

    model_config = SettingsConfigDict(extra="ignore", env_prefix="SOVA_FEED_")


class ConversationConfig(BaseSettings):
    """Conversation tabs of the feed panel: read-only agent turns that answer questions about the project."""

    # Empty falls back to agent.model. A pinned model id, never a bare alias (opus, sonnet, haiku).
    model: str = ""
    max_concurrent: int = Field(3, ge=1, le=20)
    turn_timeout: int = Field(600, gt=0)
    max_turn_budget_usd: float = Field(1.0, gt=0)

    model_config = SettingsConfigDict(extra="ignore", env_prefix="SOVA_CONVERSATION_")

    @field_validator("model")
    @classmethod
    def _model_is_pinned(cls, value: str) -> str:
        cleaned = value.strip()
        if cleaned.lower() in _BARE_CLAUDE_ALIASES:
            raise ValueError(f"conversation.model must be a pinned model id, not the bare alias {cleaned!r}")
        return cleaned


class DependencyHealthConfig(BaseSettings):
    """Dependency health scanning: manifest detection, registry lookups, urgency scoring."""

    enabled: bool = False
    cache_ttl_minutes: int = Field(30, gt=0)
    registry_timeout_seconds: int = Field(10, gt=0)

    model_config = SettingsConfigDict(extra="ignore", env_prefix="SOVA_DEPENDENCY_HEALTH_")


class TestingConfig(BaseSettings):
    """Test baseline, regression detection and check-command worker configuration."""

    baseline_enabled: bool = True
    baseline_timeout: int = Field(300, gt=0)
    # pytest-xdist workers a SOVA-run check command (and a dispatched agent's own check) gets
    # through PYTEST_XDIST_AUTO_NUM_WORKERS: 0 splits the cores and available memory between the agents
    # running now (sova.utils.env.decide_pytest_workers; max_parallel_agents only sizes the fallback
    # when leases or memory cannot be read), any other value is a fixed count. An operator's own
    # PYTEST_XDIST_AUTO_NUM_WORKERS still wins over both.
    check_workers: int = Field(0, ge=0)

    model_config = SettingsConfigDict(extra="ignore", env_prefix="SOVA_TESTING_")


class MonitoringConfig(BaseSettings):
    """Resource monitoring configuration for agent processes."""

    enabled: bool = True
    interval: float = Field(5.0, gt=0)
    tdp_override: float | None = Field(None, gt=0, description="Override auto-detected TDP (watts)")
    safety_margin: float = Field(0.2, ge=0.0, le=0.5, description="Fraction of capacity to reserve")
    co2_grams_per_kwh: float = Field(
        436.0, ge=0.0, description="Grid carbon intensity (g CO2/kWh) for emissions estimation"
    )

    model_config = SettingsConfigDict(extra="ignore", env_prefix="SOVA_MONITORING_")


class CodeRabbitQuotaConfig(BaseSettings):
    """CodeRabbit rate-limit quota tracking configuration."""

    enabled: bool = False
    plan: Literal["free", "oss", "pro", "pro_plus"] = "free"
    reviews_per_hour: int | None = Field(None, ge=0)
    window_minutes: int = Field(60, gt=0)

    model_config = SettingsConfigDict(extra="ignore", env_prefix="SOVA_CODERABBIT_QUOTA_")

    @property
    def reviews_per_hour_is_explicit(self) -> bool:
        """Whether reviews_per_hour was stored (including 0) instead of left to the plan.

        An unset value stays ``None`` so the distinction survives ``model_dump()``, JSON snapshots and a settings
        round-trip. ``effective_reviews_per_hour()`` derives the limit from the plan and the star count.
        """
        return self.reviews_per_hour is not None


class IntegrationConfig(BaseSettings):
    """Merge execution and post-merge behavior configuration."""

    merge_method: Literal["auto", "squash", "rebase", "merge"] = "auto"
    delete_branch: bool = True
    merge_queue_enabled: Literal["auto", "true", "false"] = "auto"
    merge_queue_poll_interval: int = Field(30, gt=0)
    merge_queue_timeout: int = Field(1800, gt=0)
    post_merge_state: str = "done"

    model_config = SettingsConfigDict(extra="ignore", env_prefix="SOVA_INTEGRATION_")


class PRMonitorConfig(BaseSettings):
    """PR monitoring background loop configuration."""

    enabled: bool = False
    poll_interval: int = Field(120, gt=0)
    notify_on_approval: bool = True
    notify_on_changes_requested: bool = True
    notify_on_ci_failure: bool = True
    notify_on_ready_to_merge: bool = True
    auto_retry_coderabbit: bool = True

    model_config = SettingsConfigDict(extra="ignore", env_prefix="SOVA_PR_MONITOR_")


class RTKConfig(BaseSettings):
    """RTK (context compression) integration configuration."""

    enabled: bool = True

    model_config = SettingsConfigDict(extra="ignore", env_prefix="SOVA_RTK_")


class HeadroomConfig(BaseSettings):
    """Headroom prompt compression configuration (optional ``compression`` extra)."""

    enabled: bool = False
    min_chars: int = Field(500, ge=0)

    model_config = SettingsConfigDict(extra="ignore", env_prefix="SOVA_COMPRESSION_")


class MemoryGuardConfig(BaseSettings):
    """Memory pressure gate: pre-spawn (dashboard + supervisor) and runtime (watchdog).

    ``sova.utils.memory.memory_verdict()`` applies the thresholds and macOS's critical pressure level.
    """

    enabled: bool = True
    warn_threshold_gb: float = Field(3.0, ge=1.0)
    block_threshold_gb: float = Field(1.5, ge=0.5)
    # Checked by the AgentWatchdog against agents already running, which the
    # pre-spawn gate never sees. "stop_newest" stops the most recently started
    # agent on low available memory only, with cause "memory_pressure" so the
    # reason is recorded rather than inferred. Killing an agent discards paid
    # work, so the default is "warn" (a feed event only).
    runtime_action: Literal["warn", "stop_newest"] = "warn"

    model_config = SettingsConfigDict(extra="ignore", env_prefix="SOVA_MEMORY_GUARD_")

    @model_validator(mode="after")
    def _block_below_warn(self) -> MemoryGuardConfig:
        if self.block_threshold_gb >= self.warn_threshold_gb:
            msg = (
                f"block_threshold_gb ({self.block_threshold_gb}) must be less than "
                f"warn_threshold_gb ({self.warn_threshold_gb})"
            )
            raise ValueError(msg)
        return self


class NetworkGuardConfig(BaseSettings):
    """Network reachability gate and outage self-heal."""

    enabled: bool = True
    # Refuse new spawns while the network is confirmed down. An agent spawned
    # during an outage dies within seconds having accomplished nothing, so the
    # block saves a slot and a wall of misleading failures rather than
    # withholding useful work. force=True still bypasses it, matching the
    # memory guard.
    block_spawns: bool = True
    # Resume runs that failed because of the outage once it clears. Only runs
    # whose persisted error text positively identifies a transport failure are
    # ever eligible; see attempt_network_self_heal().
    auto_resume: bool = True
    # Seconds the connection must be continuously healthy before any resume.
    # Resuming the instant a flapping connection first answers would spend the
    # retry budget on an outage that has not actually ended.
    recovery_grace_seconds: int = Field(120, ge=0)
    # How recently a run must have failed to be resumed. Older failures are
    # assumed to have been superseded or handled by hand.
    resume_window_minutes: int = Field(30, ge=1)
    max_auto_resumes_per_hour: int = Field(3, ge=0)

    model_config = SettingsConfigDict(extra="ignore", env_prefix="SOVA_NETWORK_GUARD_")


class RecoveryConfig(BaseSettings):
    """Restart recovery of agent runs that outlived the previous server process."""

    # Off by default: a live agent whose server restarted is adopted and left running. On, startup
    # recovery SIGTERMs (then SIGKILLs) a live orphan whose identity matches its run, and marks the
    # run interrupted. A dead or mismatched PID is never signalled whatever this is set to.
    kill_orphans: bool = False

    model_config = SettingsConfigDict(extra="ignore", env_prefix="SOVA_RECOVERY_")


class WatchdogConfig(BaseSettings):
    """Agent watchdog: detects stuck, zombie, and bypassed agent processes."""

    enabled: bool = False
    check_interval_seconds: int = Field(600, gt=0)
    pipeline_adopt_timeout_minutes: int = Field(5, gt=0)
    no_output_warn_minutes: int = Field(15, gt=0)
    no_output_kill_minutes: int = Field(25, gt=0)
    step_warn_minutes: int = Field(45, gt=0)
    step_kill_minutes: int = Field(60, gt=0)
    cooldown_minutes: int = Field(10, gt=0)

    model_config = SettingsConfigDict(extra="ignore", env_prefix="SOVA_WATCHDOG_")

    @model_validator(mode="after")
    def _validate_thresholds(self) -> WatchdogConfig:
        if self.no_output_kill_minutes <= self.no_output_warn_minutes:
            msg = (
                f"no_output_kill_minutes ({self.no_output_kill_minutes}) must be "
                f"greater than no_output_warn_minutes ({self.no_output_warn_minutes})"
            )
            raise ValueError(msg)
        if self.step_kill_minutes <= self.step_warn_minutes:
            msg = (
                f"step_kill_minutes ({self.step_kill_minutes}) must be "
                f"greater than step_warn_minutes ({self.step_warn_minutes})"
            )
            raise ValueError(msg)
        return self


class RunawayConfig(BaseSettings):
    """Cost-independent runaway guards (docs/model-selection-risk-assessment.md, R6).

    Backstops the dollar-based agent.max_budget/max_issue_budget checks, which
    go blind against a provider that always reports cost_usd=0. Each limit
    disables independently at 0, unlike the budget fields (gt=0), because a
    deployment that never enables a non-Anthropic provider should see no
    behavior change. Wall clock is scaled by task complexity (via
    sova.llm.complexity.complexity_multiplier, applied in
    WorkflowEngine._check_runaway_guard) so a legitimate EPIC-complexity
    run is not paused by the flat default ceiling. max_llm_calls backstops
    retry/fix loops that burn LLM calls inside a single step's execute()
    without incrementing steps_completed (MonitorCIStep's CI-fix loop,
    AddressReviewStep's consensus loop). max_step_attempts caps total attempts
    at a single step across fallback-model switches, since each switch resets
    the inner per-model retry counter and could otherwise multiply attempts
    unbounded. See WorkflowEngine._check_runaway_guard.
    """

    max_run_wall_clock_seconds: int = Field(14400, ge=0)
    max_run_steps: int = Field(100, ge=0)
    max_llm_calls: int = Field(250, ge=0)
    max_step_attempts: int = Field(80, ge=0)

    model_config = SettingsConfigDict(extra="ignore", env_prefix="SOVA_RUNAWAY_")


class SupervisorConfig(BaseSettings):
    """Supervisor: dependency-aware task progression engine."""

    enabled: bool = False
    auto_triage: bool = False
    auto_research: bool = False
    auto_develop: bool = False
    auto_address_review: bool = False
    auto_review: bool = False
    auto_integrate: bool = False
    auto_rebase: bool = False
    require_approval: bool = True
    respect_dependencies: bool = True
    respect_ownership: bool = True
    file_overlap_gate: bool = True
    file_overlap_threshold: float = Field(0.0, ge=0.0, le=1.0)
    max_spawns_per_cycle: int = Field(2, ge=1)
    # At least 60 s, so each cycle's GitHub and LLM calls stay within quota.
    poll_interval_seconds: int = Field(120, ge=60)
    log_retention_days: int = Field(30, gt=0)
    max_researcher_failures: int = Field(3, ge=0)
    max_developer_failures: int = Field(3, ge=0)
    research_lookahead: int = Field(2, ge=0)
    ci_warn_minutes: int = Field(200, ge=0)
    ci_block_minutes: int = Field(50, ge=0)
    persona_path: str = ""
    llm_planning: bool = False
    planner_timeout_seconds: int = Field(180, ge=10)
    planner_max_attempts: int = Field(3, ge=1)
    planner_retry_backoff_seconds: float = Field(1.0, ge=0)
    planner_issue_health_max_rows: int = Field(50, ge=1)
    planner_max_failures_in_context: int = Field(20, ge=1)
    auto_queue: bool = True
    max_queue_size: int = Field(10, ge=0)
    task_queue: list[int] = Field(default_factory=list, json_schema_extra={"items": {"exclusiveMinimum": 0}})
    decision_staleness_threshold_seconds: int = Field(1800, ge=60)

    @field_validator("task_queue", mode="before")
    @classmethod
    def _validate_task_queue_items(cls, v: list[int]) -> list[int]:
        if not isinstance(v, list):
            return v
        for item in v:
            if not isinstance(item, int) or item <= 0:
                msg = f"task_queue items must be positive integers, got {item!r}"
                raise ValueError(msg)
        return v

    model_config = SettingsConfigDict(extra="ignore", env_prefix="SOVA_SUPERVISOR_")


class ConflictResolutionConfig(BaseSettings):
    """Multi-model consensus for rebase conflict resolution."""

    models: list[str] = Field(default_factory=list)
    consensus_threshold: float = Field(0.66, ge=0.0, le=1.0)
    prompt_templates: dict[str, str] = Field(default_factory=dict)

    model_config = SettingsConfigDict(extra="ignore", env_prefix="SOVA_CONFLICT_RESOLUTION_")


class A2AConfig(BaseSettings):
    """A2A (Agent-to-Agent) protocol configuration."""

    enabled: bool = False
    endpoint_base: str = ""

    model_config = SettingsConfigDict(extra="ignore", env_prefix="SOVA_A2A_")


class OversightConfig(BaseSettings):
    """Oversight agent configuration."""

    enabled: bool = False
    wake_interval_minutes: int = Field(60, ge=1)
    auto_create_issues: bool = False
    auto_triage: bool = False
    confidence_threshold: float = Field(0.7, ge=0.0, le=1.0)
    persona_path: str = ""
    analysis_model: str = DEFAULT_SONNET_MODEL
    dedup_window_days: int = Field(14, ge=1)
    analysis_timeout_seconds: int = Field(120, ge=10)

    model_config = SettingsConfigDict(extra="ignore", env_prefix="SOVA_OVERSIGHT_")


class TelemetryConfig(BaseSettings):
    """Outbound telemetry push to a remote hub after pipeline finalization."""

    hub_url: str = ""
    hub_token: str = Field("", repr=False)
    machine_id: str = ""

    model_config = SettingsConfigDict(extra="ignore", env_prefix="SOVA_TELEMETRY_")


class FleetConfig(BaseSettings):
    """Fleet insights: cross-project aggregation from local SOVA databases."""

    cache_ttl_seconds: int = Field(300, gt=0)
    query_timeout_seconds: int = Field(10, gt=0)
    telemetry_window_days: int = Field(90, gt=0)
    sova_repo: str = "xsovad06/sova"

    model_config = SettingsConfigDict(extra="ignore", env_prefix="SOVA_FLEET_")


class AwarenessConfig(BaseSettings):
    """Awareness subsystem configuration (briefing, email, calendar)."""

    enabled: bool = False
    providers: list[str] = Field(default_factory=list)

    # Gmail
    gmail_token_path: str = ""
    gmail_lookback_hours: int = Field(24, gt=0)
    gmail_ignore_labels: list[str] = Field(default_factory=lambda: ["SPAM", "TRASH"])

    # Google Calendar
    gcal_calendars: list[str] = Field(default_factory=lambda: ["primary"])
    gcal_lookahead_hours: int = Field(36, gt=0)

    # Apple Reminders
    reminders_lists: list[str] = Field(default_factory=lambda: ["Reminders"])

    # PR status (cross-project)
    pr_github_user: str = ""

    # Briefing: how long a dismissed item stays hidden (DismissedItem.expires_at)
    dismiss_expiry_days: int = Field(7, ge=1, le=365)

    model_config = SettingsConfigDict(extra="ignore", env_prefix="SOVA_AWARENESS_")


class ProjectConfig(BaseSettings):
    """Root configuration model for a SOVA project.

    Loaded from SOVA project settings (stored in the project database),
    with env var overrides (SOVA_ prefix).
    """

    # Set by load_config() on a config built without the database. It travels with the object and its copies, unlike
    # a later look at the loader's cache, which a concurrent load or invalidation can change.
    _lacks_stored_settings: bool = PrivateAttr(False)

    @property
    def lacks_stored_settings(self) -> bool:
        return self._lacks_stored_settings

    def mark_stored_settings_missing(self) -> None:
        self._lacks_stored_settings = True

    # Project settings
    github_repo: str = ""
    github_user: str = ""
    project_name: str = ""
    base_branch: str = "main"
    test_cmd: str = "make test"
    lint_cmd: str = "make lint"
    format_cmd: str = "make format"
    check_cmd: str = ""
    fast_check_cmd: str = ""
    render_cmd: str = ""

    # Persona
    persona_map: str = ""

    max_parallel_agents: int = 2

    # Nested config sections
    llm: LLMConfig = Field(default_factory=LLMConfig)
    task_source: TaskSourceConfig = Field(default_factory=TaskSourceConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    codex: CodexConfig = Field(default_factory=CodexConfig)
    review: ReviewConfig = Field(default_factory=ReviewConfig)
    develop: DevelopConfig = Field(default_factory=DevelopConfig)
    validation: ValidateConfig = Field(default_factory=ValidateConfig)
    ci: CIConfig = Field(default_factory=CIConfig)
    confidence: ConfidenceConfig = Field(default_factory=ConfidenceConfig)
    watch: WatchConfig = Field(default_factory=WatchConfig)
    worktree: WorktreeConfig = Field(default_factory=WorktreeConfig)
    commit: CommitConfig = Field(default_factory=CommitConfig)
    triage: TriageConfig = Field(default_factory=TriageConfig)
    roles: RolesConfig = Field(default_factory=RolesConfig)
    pipeline: PipelineConfig = Field(default_factory=PipelineConfig)
    pipelines: PipelineDefinitions = Field(default_factory=PipelineDefinitions)
    spec: SpecConfig = Field(default_factory=SpecConfig)
    notification: NotificationConfig = Field(default_factory=NotificationConfig)
    server: ServerConfig = Field(default_factory=ServerConfig)
    external_reviews: ExternalReviewsConfig = Field(default_factory=ExternalReviewsConfig)
    ldap: LdapConfig = Field(default_factory=LdapConfig)
    egress: EgressConfig = Field(default_factory=EgressConfig)
    security: SecurityConfig = Field(default_factory=SecurityConfig)
    dashboard: DashboardConfig = Field(default_factory=DashboardConfig)
    mcp: MCPConfig = Field(default_factory=MCPConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    feed: FeedConfig = Field(default_factory=FeedConfig)
    conversation: ConversationConfig = Field(default_factory=ConversationConfig)
    testing: TestingConfig = Field(default_factory=TestingConfig)
    monitoring: MonitoringConfig = Field(default_factory=MonitoringConfig)
    integration: IntegrationConfig = Field(default_factory=IntegrationConfig)
    rtk: RTKConfig = Field(default_factory=RTKConfig)
    compression: HeadroomConfig = Field(default_factory=HeadroomConfig)
    coderabbit_quota: CodeRabbitQuotaConfig = Field(default_factory=CodeRabbitQuotaConfig)
    pr_monitor: PRMonitorConfig = Field(default_factory=PRMonitorConfig)
    supervisor: SupervisorConfig = Field(default_factory=SupervisorConfig)
    runaway: RunawayConfig = Field(default_factory=RunawayConfig)
    memory_guard: MemoryGuardConfig = Field(default_factory=MemoryGuardConfig)
    network_guard: NetworkGuardConfig = Field(default_factory=NetworkGuardConfig)
    recovery: RecoveryConfig = Field(default_factory=RecoveryConfig)
    watchdog: WatchdogConfig = Field(default_factory=WatchdogConfig)
    telemetry: TelemetryConfig = Field(default_factory=TelemetryConfig)
    fleet: FleetConfig = Field(default_factory=FleetConfig)
    awareness: AwarenessConfig = Field(default_factory=AwarenessConfig)
    oversight: OversightConfig = Field(default_factory=OversightConfig)
    a2a: A2AConfig = Field(default_factory=A2AConfig)
    conflict_resolution: ConflictResolutionConfig = Field(default_factory=ConflictResolutionConfig)
    dependency_health: DependencyHealthConfig = Field(default_factory=DependencyHealthConfig)

    model_config = SettingsConfigDict(extra="ignore", env_prefix="SOVA_")

    def fallback_models_for(self, role: str | None) -> list[str]:
        """The fallback chain a call made for *role* walks: the role's own list when set, else agent.fallback_models.

        The one rule for both chain walks (``sova.llm.client._build_candidate_chain()`` and the WorkflowEngine's
        step fallback). A role without its own field, or no role at all, uses ``agent.fallback_models``.
        """
        own = self.roles.fallback_models_for(role)
        return list(own) if own is not None else list(self.agent.fallback_models)
