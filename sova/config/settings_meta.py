"""Settings metadata registry: groups, labels, descriptions for config keys."""

from __future__ import annotations

from dataclasses import dataclass

from sova.config.models import LDAP_PROFILE_FIELDS


@dataclass(frozen=True, slots=True)
class SettingMeta:
    key: str
    label: str
    description: str
    group: str
    value_type: str = "string"
    requires_restart: bool = False
    options: tuple[str, ...] = ()
    options_source: str = ""
    # Entry type of a ``list`` setting: ``string``, or ``int`` for one whose entries are positive whole numbers
    # (issue numbers). The editor still sends comma-separated text; the server casts each entry.
    item_type: str = "string"
    # An ``object`` setting the settings page edits as JSON text, where a save replaces the whole mapping. Only a
    # flat name-to-value mapping opts in; every other object stays a read-only table that keeps its stored rows.
    json_editable: bool = False


_LABEL_POLL_INTERVAL = "Poll interval (s)"

GROUPS: dict[str, str] = {
    "project": "Project",
    "llm": "LLM Provider",
    "agent": "Agent",
    "runaway": "Runaway Guards",
    "pipeline": "Pipeline",
    "pipelines": "Step Pipelines",
    "task_source": "Task Source",
    "review": "Code Review",
    "develop": "Development",
    "validation": "Validation",
    "ci": "CI / CD",
    "confidence": "Confidence Scoring",
    "watch": "Watch Mode",
    "worktree": "Worktrees",
    "commit": "Commits & PRs",
    "triage": "Triage",
    "roles": "Roles",
    "spec": "Specification",
    "server": "Server & Notifications",
    "external_reviews": "External Reviews",
    "ldap": "LDAP Directory",
    "security": "Security",
    "dashboard": "Dashboard",
    "dependency_health": "Dependency Health",
    "mcp": "MCP Endpoint",
    "integration": "Integration",
    "supervisor": "Supervisor",
    "agent_health": "Agent Health",
    "fleet": "Fleet",
    "awareness": "Awareness",
    "oversight": "Oversight Agent",
    "a2a": "A2A Protocol",
    "conflict_resolution": "Conflict Resolution",
    "conversation": "Conversations",
}

GROUP_ORDER: list[str] = [
    "project",
    "llm",
    "agent",
    "runaway",
    "pipeline",
    "pipelines",
    "spec",
    "roles",
    "task_source",
    "commit",
    "review",
    "develop",
    "validation",
    "ci",
    "confidence",
    "triage",
    "watch",
    "worktree",
    "server",
    "external_reviews",
    "ldap",
    "security",
    "dashboard",
    "dependency_health",
    "mcp",
    "integration",
    "supervisor",
    "agent_health",
    "fleet",
    "awareness",
    "oversight",
    "a2a",
    "conflict_resolution",
    "conversation",
]

# The Settings page's section list (#1463): each section shows whole groups, and every group in GROUP_ORDER sits in
# exactly one section (tests/test_settings_meta.py). Overview holds no group: it repeats OVERVIEW_KEYS, which also
# stay in their own groups. A section id equal to a group id must hold that group, since `/settings#<id>` opens the
# section first.
SECTIONS: dict[str, tuple[str, ...]] = {
    "overview": (),
    "project-and-tracker": ("project", "task_source", "commit", "ci", "external_reviews", "security"),
    "models-and-agents": ("llm", "agent", "roles", "runaway", "conversation"),
    "pipeline": (
        "pipeline",
        "pipelines",
        "spec",
        "triage",
        "develop",
        "review",
        "validation",
        "confidence",
        "conflict_resolution",
        "worktree",
        "watch",
    ),
    "automation": ("supervisor", "oversight", "agent_health", "awareness"),
    "integrations": ("integration", "mcp", "a2a", "ldap", "dependency_health", "fleet"),
    "server": ("server", "dashboard"),
}

SECTION_LABELS: dict[str, str] = {
    "overview": "Overview",
    "project-and-tracker": "Project and tracker",
    "models-and-agents": "Models and agents",
    "pipeline": "Pipeline",
    "automation": "Automation",
    "integrations": "Integrations",
    "server": "Server",
}


def sections_page_data() -> list[dict[str, object]]:
    """The section list in the order the Settings page shows it, each with its label and groups: the `sections` value
    of the page's page-data block, so the template serializes it whole with one `|tojson`."""
    return [{"id": sid, "label": SECTION_LABELS[sid], "groups": list(groups)} for sid, groups in SECTIONS.items()]


# The supervisor's 13 switches as the Supervisor page and the Settings Overview group them.
SUPERVISOR_SWITCH_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "Steps it may start",
        (
            "supervisor.auto_triage",
            "supervisor.auto_research",
            "supervisor.auto_develop",
            "supervisor.auto_review",
            "supervisor.auto_address_review",
            "supervisor.auto_integrate",
            "supervisor.auto_rebase",
            "supervisor.auto_queue",
        ),
    ),
    (
        "Guards",
        (
            "supervisor.require_approval",
            "supervisor.respect_dependencies",
            "supervisor.respect_ownership",
            "supervisor.file_overlap_gate",
        ),
    ),
    ("Planning", ("supervisor.llm_planning",)),
)

# The everyday settings the Overview repeats: the agent limit, the supervisor with its switches, and oversight.
OVERVIEW_KEYS: tuple[str, ...] = (
    "max_parallel_agents",
    "supervisor.enabled",
    *(key for _title, keys in SUPERVISOR_SWITCH_GROUPS for key in keys),
    "oversight.enabled",
)

REGISTRY: list[SettingMeta] = [
    # Project
    SettingMeta(
        "github_repo", "GitHub repository", "Owner/repo slug for GitHub API calls (e.g. user/my-project)", "project"
    ),
    SettingMeta("github_user", "GitHub user", "GitHub account to authenticate with for this project", "project"),
    SettingMeta(
        "project_name",
        "Project name",
        "Human-readable project name used in rendered commands/skills. Falls back to the github_repo slug when empty",
        "project",
    ),
    SettingMeta("base_branch", "Base branch", "Default branch to branch from and merge into", "project"),
    SettingMeta("test_cmd", "Test command", "Shell command to run the test suite", "project"),
    SettingMeta("lint_cmd", "Lint command", "Shell command to run the linter", "project"),
    SettingMeta("format_cmd", "Format command", "Shell command to auto-format code", "project"),
    SettingMeta(
        "check_cmd",
        "Check command",
        "Full CI-equivalent command (e.g. make check). If empty, commands fall back to lint_cmd + test_cmd",
        "project",
    ),
    SettingMeta(
        "fast_check_cmd",
        "Fast check command",
        "Quicker check the develop, simplify, review and address-pr commands run instead of the full check "
        "(e.g. make ci-fast). The pipeline runs the full check once in the develop step; after address-pr fixes, "
        "CI runs it. If empty, they run the check command (or lint + test when that is empty too)",
        "project",
    ),
    SettingMeta(
        "render_cmd",
        "Render command",
        "Shell command that regenerates checked-in generated files (e.g. make commands-render). SOVA runs it in the "
        "run's worktree, outside the sandbox, after each agent that worked inside it, because Claude Code refuses "
        "that agent's writes to .claude/commands and .claude/skills. If empty, nothing is rendered",
        "project",
    ),
    SettingMeta("persona_map", "Persona map", "Path to a custom persona mapping file", "project"),
    SettingMeta(
        "project_type",
        "Technology guidance",
        "Which technology guidance file agents are told to read before they change code. auto uses the detected "
        "stack, none turns it off, and a named type overrides detection. The file itself is installed or replaced "
        "by Sync all on this page or by sova install --update",
        "project",
        "select",
        options=("auto", "none", "django", "fastapi"),
    ),
    SettingMeta(
        "max_parallel_agents",
        "Max parallel agents",
        "Maximum number of agents that can run concurrently",
        "project",
        "number",
    ),
    # LLM Provider
    SettingMeta(
        "llm.provider",
        "Provider",
        "LLM provider backend (claude-code, litellm, hybrid, anthropic for direct API access, "
        "or the openai/ollama/vertex vendor-specific LiteLLM shortcuts)",
        "llm",
        "select",
        options=("claude-code", "litellm", "hybrid", "anthropic", "openai", "ollama", "vertex"),
    ),
    SettingMeta(
        "llm.model",
        "Model",
        "Default model for LiteLLM and Anthropic providers (e.g. claude-sonnet-5, gpt-4o, ollama/qwen3-coder)",
        "llm",
        options_source="llm",
    ),
    SettingMeta(
        "llm.fallback_model",
        "Fallback model",
        "Fallback model if primary fails (LiteLLM only)",
        "llm",
        options_source="llm",
    ),
    SettingMeta(
        "llm.api_base",
        "API base URL",
        "Base URL for LiteLLM proxy mode (leave empty for direct API calls)",
        "llm",
    ),
    SettingMeta(
        "llm.api_key",
        "API key",
        "API key for the anthropic provider. Stored in the OS keychain when available, otherwise "
        "in the project database as plaintext. Leave blank to use the ANTHROPIC_API_KEY environment variable",
        "llm",
        "secret",
    ),
    SettingMeta(
        "llm.routing",
        "Model routing",
        "Model per task type or issue size, as a JSON object of explicit model IDs. Set one with "
        "sova config set llm.routing.<task> <model ID>, or choose it per step in the Models view",
        "llm",
        "object",
    ),
    SettingMeta(
        "llm.model_aliases",
        "Model aliases",
        "Maps generic model names (opus/sonnet/fast/smart) to the model IDs this deployment "
        "serves. Applied client-side before the model reaches the provider; empty means no aliasing. "
        "A key may also be scoped to a specific backend as '{backend}:{alias}' (backend one of "
        "firstparty/vertex/bedrock/litellm, e.g. 'vertex:sonnet'), which is tried before the bare "
        "key and ignored entirely when the detected backend does not match",
        "llm",
        "object",
    ),
    SettingMeta(
        "llm.resolve_tier_aliases",
        "Resolve tier aliases per backend",
        "Fall through to a backend-servable model ID when a generic tier name (opus/sonnet/"
        "haiku/fast/smart/cheap) can't be served by the detected backend (e.g. Vertex/Bedrock "
        "via CLAUDE_CODE_USE_VERTEX/CLAUDE_CODE_USE_BEDROCK). Off restores byte-identical "
        "passthrough resolution",
        "llm",
        "boolean",
    ),
    SettingMeta(
        "llm.tier_candidates",
        "Tier candidate overrides",
        "Per-deployment override of the built-in tier candidate table. Keyed "
        "'{backend}:{tier}' (e.g. 'vertex:opus'), value a JSON array or comma-separated "
        "ordered list of model IDs. Empty uses the built-in table",
        "llm",
        "object",
    ),
    SettingMeta(
        "llm.batch_eligible_tasks",
        "Batch-eligible tasks",
        "Task types routed through the Batch API when available (50% discount, async delivery)",
        "llm",
        "list",
    ),
    SettingMeta(
        "llm.batch_gcs_bucket",
        "Batch GCS bucket",
        "Google Cloud Storage bucket for Vertex AI batch I/O (required for Vertex backend)",
        "llm",
    ),
    SettingMeta(
        "llm.batch_gcs_prefix",
        "Batch GCS prefix",
        "Path prefix within the GCS bucket for batch files (default: sova-batch)",
        "llm",
    ),
    SettingMeta(
        "llm.batch_poll_interval",
        "Batch poll interval",
        "Seconds between polling for batch completion (default 60)",
        "llm",
        "number",
    ),
    SettingMeta(
        "llm.batch_timeout",
        "Batch timeout",
        "Maximum seconds to wait for batch completion (default 86400 = 24h)",
        "llm",
        "number",
    ),
    SettingMeta(
        "llm.cli_timeout",
        "CLI timeout",
        "Default timeout for LLM CLI calls in seconds (default 900 = 15 min)",
        "llm",
        "number",
    ),
    SettingMeta(
        "llm.engine_owned_fallback",
        "Engine-owned model fallback",
        "Let the workflow engine advance the model fallback chain as well as the LLM client. "
        "Off by default: the client owns fallback, and enabling both nests two chain walks",
        "llm",
        "boolean",
    ),
    # Agent
    SettingMeta(
        "agent.runtime",
        "Agent runtime",
        "Coding agent backend that runs pipeline steps",
        "agent",
        "select",
        options=("claude-code", "aider", "codex"),
    ),
    SettingMeta(
        "agent.model",
        "Model",
        "Model for agent work; pin an explicit ID (e.g. claude-sonnet-5), not a bare alias",
        "agent",
        options_source="llm",
    ),
    SettingMeta(
        "agent.fallback_models",
        "Fallback models",
        "Ordered list of models to try when the primary hits rate-limit or model-availability errors. A used-up "
        "budget or quota stops the run, also when a fallback belongs to another provider. "
        "Pin explicit IDs (e.g. claude-sonnet-5), not bare aliases",
        "agent",
        "list",
        options_source="llm",
    ),
    SettingMeta(
        "agent.max_budget", "Max budget (USD)", "Maximum spend per agent run before auto-abort", "agent", "number"
    ),
    SettingMeta(
        "agent.max_issue_budget",
        "Max issue budget (USD)",
        "Maximum cumulative spend across all runs for a single issue",
        "agent",
        "number",
    ),
    SettingMeta(
        "agent.step_timeout",
        "Step timeout, legacy (s)",
        "Legacy flat step timeout. Superseded by the per-tier fields below for pipeline step hard "
        "timeouts; still used by steps that invoke the LLM outside the engine timeout (research, "
        "spec, address-review). Independent of the per-tier fields; not inherited by them (must be > 0)",
        "agent",
        "number",
    ),
    SettingMeta(
        "agent.step_timeout_normal",
        "Step timeout, normal tier (s)",
        "Hard timeout for non-develop steps on TRIVIAL/SIMPLE/MODERATE complexity issues. "
        "Does not apply to monitor_ci, which always uses ci.max_wait + 120",
        "agent",
        "number",
    ),
    SettingMeta(
        "agent.step_timeout_complex",
        "Step timeout, complex tier (s)",
        "Hard timeout for non-develop steps on COMPLEX/EPIC complexity issues. "
        "Does not apply to monitor_ci, which always uses ci.max_wait + 120",
        "agent",
        "number",
    ),
    SettingMeta(
        "agent.env_passthrough",
        "Environment passthrough",
        "Provider-routing variables preserved when spawning agents (e.g. CLAUDE_CODE_USE_VERTEX). "
        "Empty means SOVA scrubs all of them so the configured provider always wins",
        "agent",
        "list",
    ),
    SettingMeta(
        "agent.inherit_mcp_servers",
        "Inherit MCP servers",
        "Load your own Claude Code MCP servers in every agent. Off, an agent gets only the Atlassian sidecar when "
        "that is enabled, which makes its starting prompt smaller and saves memory. Applies to Claude Code only",
        "agent",
        "boolean",
    ),
    SettingMeta(
        "agent.sandbox",
        "Sandbox code-editing steps",
        "Run the develop, new-code check, address-review and conflict-resolution agents in Claude Code's sandbox: no "
        "network for their commands, writes only in the worktree and temporary folders, no reading of the listed "
        "credential paths (a .env in the worktree stays readable). It lowers risk and is not a hard boundary: MCP "
        "servers (the Atlassian sidecar, and your own with Inherit MCP servers) run outside it. Start a run whose "
        "issue needs the network with SOVA_AGENT_SANDBOX=false. Applies to Claude Code only",
        "agent",
        "boolean",
    ),
    SettingMeta(
        "codex.model",
        "Codex model",
        "Model for the Codex CLI runtime (e.g. gpt-5-codex). Empty uses the Codex CLI's own "
        "configured default. Only applies when agent.runtime = codex; agent.model is never "
        "forwarded to codex exec",
        "agent",
    ),
    SettingMeta(
        "codex.sandbox",
        "Codex sandbox",
        "Filesystem/network sandbox policy for Codex CLI spawns. Only applies when agent.runtime = codex",
        "agent",
        "select",
        options=("read-only", "workspace-write"),
    ),
    SettingMeta(
        "codex.reader_drain_timeout",
        "Codex reader drain timeout (s)",
        "How long dashboard finalization waits for a Codex run's output reader to drain its "
        "terminal JSONL event after process exit, before falling back to the exit code alone",
        "agent",
        "number",
    ),
    SettingMeta(
        "codex.allow_unenforced_budget",
        "Allow unenforced Codex budget cap",
        "Codex CLI cannot enforce a dollar budget cap. When off (default), spawning a Codex "
        "agent with a budget cap set fails instead of silently running unbounded. Turn on to "
        "proceed anyway; a single spawn's cost is not limited, though its estimated cost still "
        "counts toward the run and per-issue budgets checked between steps",
        "agent",
        "boolean",
    ),
    SettingMeta(
        "codex.billing_mode",
        "Codex billing mode",
        "Declares whether the authenticated Codex CLI session is a flat-rate ChatGPT "
        "subscription (no incremental cost). SOVA cannot detect this automatically, so it "
        "defaults to unknown, where each turn's cost is estimated from its tokens and LiteLLM's "
        "price table (as for a CODEX_API_KEY, which always wins)",
        "agent",
        "select",
        options=("unknown", "subscription"),
    ),
    # Runaway Guards (cost-independent backstops for R6)
    SettingMeta(
        "runaway.max_run_wall_clock_seconds",
        "Max run wall clock (s)",
        "Cost-independent runaway guard: pause a run after this many total seconds (scaled by "
        "task complexity) regardless of reported cost (0 disables)",
        "runaway",
        "number",
    ),
    SettingMeta(
        "runaway.max_run_steps",
        "Max run steps",
        "Cost-independent runaway guard: pause a run after this many completed steps regardless "
        "of reported cost (0 disables). A single run cannot exceed its pipeline length "
        "(16 steps for the developer pipeline), so this is a ceiling for future longer "
        "pipelines, not an active limit today",
        "runaway",
        "number",
    ),
    SettingMeta(
        "runaway.max_llm_calls",
        "Max LLM calls",
        "Cost-independent runaway guard: pause a run after this many LLM invocations regardless "
        "of reported cost (0 disables). Catches retry/fix loops (CI-fix, address-review consensus) "
        "that burn calls inside a single step without advancing steps_completed",
        "runaway",
        "number",
    ),
    SettingMeta(
        "runaway.max_step_attempts",
        "Max step attempts",
        "Cap on total attempts at a single step across fallback-model switches (0 disables). "
        "Prevents a fallback chain from resetting the per-model retry counter into unbounded "
        "total attempts",
        "runaway",
        "number",
    ),
    # Pipeline
    SettingMeta(
        "pipeline.auto_handoff",
        "Auto-handoff to reviewer",
        "Automatically spawn Reviewer after Developer creates a PR and CI passes",
        "pipeline",
        "boolean",
    ),
    SettingMeta(
        "pipeline.auto_address_review",
        "Auto-address review findings",
        "Automatically spawn Developer to fix Reviewer findings",
        "pipeline",
        "boolean",
    ),
    SettingMeta(
        "pipeline.max_address_review_cycles",
        "Max address-review cycles",
        "Maximum auto address-review runs per PR before the PR is treated as review-budget-exhausted "
        "and routed to Integrate (0 = unlimited)",
        "pipeline",
        "number",
    ),
    # Step Pipelines
    SettingMeta(
        "pipelines.developer",
        "Developer pipeline steps",
        "Ordered step names for the Developer pipeline. Empty falls back to the built-in default",
        "pipelines",
        "list",
    ),
    SettingMeta(
        "pipelines.address_review",
        "Address-review pipeline steps",
        "Ordered step names for the address-review pipeline. Empty falls back to the built-in default",
        "pipelines",
        "list",
    ),
    SettingMeta(
        "pipelines.researcher",
        "Researcher pipeline steps",
        "Ordered step names for the Researcher pipeline. Empty falls back to the built-in default",
        "pipelines",
        "list",
    ),
    # Spec
    SettingMeta(
        "spec.threshold",
        "Complexity threshold",
        "Minimum task complexity to trigger spec generation (always/trivial/simple/moderate/complex/never)",
        "spec",
    ),
    SettingMeta(
        "spec.auto_approve_simple",
        "Auto-approve simple specs",
        "Automatically approve specs for simple tasks with no open questions",
        "spec",
        "boolean",
    ),
    # Task Source
    SettingMeta("task_source.type", "Source type", "Where tasks come from (github, jira, linear)", "task_source"),
    SettingMeta(
        "task_source.milestone",
        "Milestone filter",
        "Limit automatic pickup (the watch loop) to issues in this milestone",
        "task_source",
        requires_restart=True,
    ),
    SettingMeta(
        "task_source.labels",
        "Label filter",
        "Limit automatic pickup (the watch loop) to issues carrying all of these labels (comma-separated)",
        "task_source",
        requires_restart=True,
    ),
    SettingMeta(
        "task_source.github_project_number",
        "Project board number",
        "GitHub Projects V2 board number (0 = disabled)",
        "task_source",
        "number",
    ),
    SettingMeta(
        "task_source.jira_api_token",
        "JIRA API token",
        "API token for JIRA authentication (Atlassian account settings)",
        "task_source",
        "secret",
    ),
    SettingMeta("task_source.jira_base_url", "JIRA base URL", "Base URL for JIRA API calls", "task_source"),
    SettingMeta("task_source.jira_email", "JIRA email", "Email for JIRA authentication", "task_source"),
    SettingMeta("task_source.jira_project_key", "JIRA project key", "Jira project key (e.g. PROJ)", "task_source"),
    SettingMeta("task_source.jira_component", "JIRA component", "Filter issues by Jira component name", "task_source"),
    SettingMeta(
        "task_source.jira_jql_filter",
        "JIRA JQL filter",
        "Additional JQL clause appended to queries (e.g. assignee = currentUser())",
        "task_source",
    ),
    SettingMeta(
        "task_source.jira_status_mapping",
        "JIRA status mapping",
        'Map JIRA board status names to SOVA states (e.g. ON_QA = "done", Selected for Development = "triaged")',
        "task_source",
        "object",
    ),
    SettingMeta(
        "task_source.jira_priority_mapping",
        "JIRA priority mapping",
        'Map JIRA priority names to SOVA priorities, checked before the built-in names (e.g. "Urgent" = "critical")',
        "task_source",
        "object",
        json_editable=True,
    ),
    SettingMeta(
        "task_source.jira_state_transitions",
        "JIRA state transitions",
        'Map SOVA states to JIRA transition names for status changes (e.g. in_progress = "Start Work")',
        "task_source",
        "object",
    ),
    SettingMeta(
        "task_source.jira_track_agent_work",
        "Track agent work (Jira)",
        "Create Jira sub-tasks to track agent activity on parent issues",
        "task_source",
        "boolean",
    ),
    SettingMeta(
        "task_source.jira_display_name",
        "JIRA display name",
        "Your JIRA display name, for the Mine filter and for assigning an issue to yourself (e.g. Damian Sova)",
        "task_source",
    ),
    # Review
    SettingMeta("review.enabled", "Enabled", "Run automated code review after development", "review", "boolean"),
    SettingMeta(
        "review.revise_severity",
        "Revise severity",
        "Findings at or above this severity (1-10) block the verdict and start a fix round. "
        "Findings below it are still recorded (shown as Advisory) but do not block approval",
        "review",
        "number",
    ),
    SettingMeta(
        "review.rereview_revise_severity",
        "Re-review revise severity",
        "On a review after a fix round, only findings at or above this severity (1-10) start another round. "
        "The higher of this and Revise severity applies, so a re-review is never stricter than the first",
        "review",
        "number",
    ),
    SettingMeta(
        "review.block_severity",
        "Block severity",
        "Findings at or above this severity (1-10) verdict as BLOCK instead of REVISE",
        "review",
        "number",
    ),
    SettingMeta(
        "review.final_fix_pass",
        "Final fix pass",
        "An approving review with advisory findings runs one address cycle to fix them. A pass within "
        "Final fix pass max lines then goes to Integrate without a re-review; a larger one is re-reviewed",
        "review",
        "boolean",
    ),
    SettingMeta(
        "review.final_fix_pass_max_lines",
        "Final fix pass max lines",
        "The most lines (added plus removed in the PR's own patch) a final fix pass may change and still go "
        "to Integrate without a re-review. 0 re-reviews every pass that changed a line",
        "review",
        "number",
    ),
    SettingMeta(
        "review.protected_paths",
        "Protected paths",
        "File path prefixes requiring human approval (e.g. .github/, deploy/, CODEOWNERS). "
        "PRs touching these paths cannot receive an APPROVE verdict.",
        "review",
        "list",
    ),
    SettingMeta(
        "review.repo_context_agent",
        "Repo context sub-agent",
        "Ask a read-only Codex sandbox for extra repository context beyond the diff, folded into "
        "the review prompt. Requires the codex CLI; never gets a GitHub token or database access. "
        "On a metered key its cost is estimated from LiteLLM's price table and counts toward "
        "agent.max_budget and the per-issue budget; a model with no price entry records $0",
        "review",
        "boolean",
    ),
    SettingMeta(
        "review.repo_context_timeout",
        "Repo context sub-agent timeout",
        "Upper bound in seconds on how long the repo context sub-call may run before the review proceeds diff-only",
        "review",
        "number",
    ),
    SettingMeta(
        "review.repo_context_max_chars",
        "Repo context max characters",
        "Upper bound on characters kept from the repo context sub-call's last message, independent of the "
        "unrelated terminal-stream display cap",
        "review",
        "number",
    ),
    SettingMeta(
        "review.panel.enabled",
        "Panel review",
        "Review the diff against focused dimensions (correctness, security, ...) instead of a single "
        "monolithic review. Cost depends on the combined setting below",
        "review",
        "boolean",
    ),
    SettingMeta(
        "review.panel.combined",
        "Combined panel call",
        "Review every dimension sharing a model in a single LLM call per diff chunk "
        "instead of one call per dimension (much cheaper; disable to restore per-dimension calls)",
        "review",
        "boolean",
    ),
    SettingMeta(
        "review.panel.dimensions",
        "Dimensions",
        "Review dimensions to evaluate (correctness, security, error_handling, design, test_coverage)",
        "review",
        "list",
    ),
    SettingMeta(
        "review.panel.dimension_models",
        "Dimension models",
        "Per-dimension model overrides (e.g. security=opus, test_coverage=haiku)",
        "review",
        "object",
    ),
    SettingMeta(
        "review.panel.line_proximity",
        "Line proximity",
        "Lines within this distance with the same category are deduplicated",
        "review",
        "number",
    ),
    # Develop Step
    SettingMeta(
        "develop.max_fix_cycles",
        "Max fix cycles",
        "Maximum check-fix cycles after development before giving up (0 = disabled)",
        "develop",
        "number",
    ),
    SettingMeta(
        "develop.check_timeout",
        "Check timeout (s)",
        "Timeout in seconds for each check command execution",
        "develop",
        "number",
    ),
    SettingMeta(
        "develop.check_queue_timeout",
        "Check queue timeout (s)",
        "How long a full check waits for another run's full check on this machine before giving up. "
        "The wait does not count against the check timeout or the step's deadline.",
        "develop",
        "number",
    ),
    SettingMeta(
        "develop.guard_test_weakening",
        "Guard test weakening",
        "Detect and reject LLM fixes that weaken test files instead of fixing code",
        "develop",
        "boolean",
    ),
    SettingMeta(
        "develop.max_fix_time",
        "Max fix time (s)",
        "Time budget (s) for inner check loop. Checked at cycle start; may overshoot by one fix+check cycle.",
        "develop",
        "number",
    ),
    SettingMeta(
        "develop.fix_timeout",
        "Fix timeout (s)",
        "Timeout in seconds for a single LLM fix invocation in the inner check loop",
        "develop",
        "number",
    ),
    SettingMeta(
        "develop.step_timeout",
        "Step timeout, legacy (s)",
        "Ceiling for the develop step's own /develop LLM invocation, which is shortened to leave one "
        "fix cycle of the step's outer hard timeout. Independent of the per-tier fields below; not inherited by them",
        "develop",
        "number",
    ),
    SettingMeta(
        "develop.step_timeout_normal",
        "Step timeout, normal tier (s)",
        "Develop step's outer hard timeout on TRIVIAL/SIMPLE/MODERATE complexity issues, NOT capped "
        "by agent.step_timeout_normal",
        "develop",
        "number",
    ),
    SettingMeta(
        "develop.step_timeout_complex",
        "Step timeout, complex tier (s)",
        "Develop step's outer hard timeout on COMPLEX/EPIC complexity issues, NOT capped by agent.step_timeout_complex",
        "develop",
        "number",
    ),
    SettingMeta(
        "develop.task_fetch_timeout",
        "Task fetch timeout (s)",
        "Timeout for the tracker round-trip the develop step falls back to for its spec-freshness "
        "check when an earlier sync step was skipped",
        "develop",
        "number",
    ),
    # Validation
    SettingMeta(
        "validation.fix_timeout",
        "Fix timeout (s)",
        "Timeout in seconds for a single LLM fix invocation in the validate step hook fix loop",
        "validation",
        "number",
    ),
    SettingMeta(
        "validation.max_fix_attempts",
        "Max fix attempts",
        "Maximum number of attempts to fix pre-push hook failures before giving up",
        "validation",
        "number",
    ),
    SettingMeta(
        "validation.hook_timeout",
        "Hook timeout (s)",
        "Timeout in seconds for each pre-push hook execution",
        "validation",
        "number",
    ),
    SettingMeta(
        "validation.gate_timeout",
        "Gate timeout (s)",
        "Maximum cap in seconds for structural gate checks; actual timeout is min(step_timeout, gate_timeout)",
        "validation",
        "number",
    ),
    SettingMeta(
        "validation.verify_timeout",
        "Verify timeout (s)",
        (
            "Maximum cap in seconds for heavyweight verification;"
            " 0 uses full step_timeout, non-zero clamps via min(step_timeout, verify_timeout)"
        ),
        "validation",
        "number",
    ),
    SettingMeta(
        "validation.prose_budget",
        "Comment and docstring length check",
        "Report over-long added comment blocks and function docstrings in Python files to the agent in "
        "check_new_code and check_new_code_rules, and fail invariants/prose-budget.sh on them",
        "validation",
        "boolean",
    ),
    SettingMeta(
        "validation.max_comment_block_lines",
        "Max comment block lines",
        "Longest run of consecutive comment-only lines an added comment block may have (minimum 1)",
        "validation",
        "number",
    ),
    SettingMeta(
        "validation.max_docstring_lines",
        "Max docstring lines",
        "Longest added function docstring allowed when it is also longer than the function body (minimum 1)",
        "validation",
        "number",
    ),
    # CI
    SettingMeta("ci.poll_interval", _LABEL_POLL_INTERVAL, "Seconds between CI status checks", "ci", "number"),
    SettingMeta("ci.max_wait", "Max wait (s)", "Maximum seconds to wait for CI to complete", "ci", "number"),
    SettingMeta(
        "ci.no_checks_grace_period",
        "Grace period (s)",
        "Seconds to wait before declaring 'no CI checks found'",
        "ci",
        "number",
    ),
    SettingMeta(
        "ci.max_fix_attempts",
        "Max fix attempts",
        "Maximum LLM-driven CI fix attempts before giving up (0 = disabled, at most 3)",
        "ci",
        "number",
    ),
    SettingMeta(
        "ci.exclude_checks",
        "Exclude checks",
        "Substring patterns for CI checks to skip entirely during polling (e.g. 'integration-tekton')",
        "ci",
        "list",
    ),
    SettingMeta(
        "ci.full_suite_label",
        "Full suite label",
        "PR label that starts the project's full test suite. Integrate adds it when it is missing and merges only "
        "after the runs it starts are green, so every workflow with a required check (or every workflow that reports "
        "on the PR, when the rulesets require none) must run when the label is added. A PR whose changed files the "
        "workflows' path filters all skip needs no run. Empty: every push already runs the full suite",
        "ci",
        "string",
    ),
    # Confidence Scoring
    SettingMeta(
        "confidence.enabled",
        "Enabled",
        "Compute an LLM-generated confidence score (0-100) for each PR after CI passes",
        "confidence",
        "boolean",
    ),
    SettingMeta(
        "confidence.gate_enabled",
        "Gate on score",
        "Let the score influence handoff routing (advisory-only when disabled)",
        "confidence",
        "boolean",
    ),
    SettingMeta(
        "confidence.auto_merge_threshold",
        "Auto-merge threshold",
        "Score at or above which a PR is flagged as an auto-merge candidate",
        "confidence",
        "number",
    ),
    SettingMeta(
        "confidence.review_threshold",
        "Review threshold",
        "Score at or above which a PR proceeds to normal review",
        "confidence",
        "number",
    ),
    SettingMeta(
        "confidence.critical_threshold",
        "Critical threshold",
        "Score below which a PR is flagged as critical risk",
        "confidence",
        "number",
    ),
    SettingMeta(
        "confidence.model",
        "Model",
        "LLM model used for confidence scoring",
        "confidence",
        "string",
        options_source="llm",
    ),
    SettingMeta(
        "confidence.max_budget_usd",
        "Max budget (USD)",
        "Maximum spend per confidence scoring call",
        "confidence",
        "number",
    ),
    # Watch
    SettingMeta(
        "watch.interval_active",
        "Active interval (s)",
        "Seconds between polls when agents are running",
        "watch",
        "number",
        requires_restart=True,
    ),
    SettingMeta(
        "watch.interval_idle",
        "Idle interval (s)",
        "Seconds between polls when no agents are running",
        "watch",
        "number",
        requires_restart=True,
    ),
    SettingMeta(
        "watch.veto_seconds",
        "Veto window (s)",
        "Seconds to wait for human veto before starting auto-selected work",
        "watch",
        "number",
    ),
    SettingMeta(
        "watch.accept_label",
        "Accept label",
        "Label a maintainer applies to let the watch loop pick up an issue opened by someone outside the repository "
        "(empty: never)",
        "watch",
    ),
    # Worktree
    SettingMeta(
        "worktree.copy_files",
        "Copy files",
        "Files to copy into each new worktree (e.g. .env, .env.local)",
        "worktree",
        "list",
    ),
    # Commit
    SettingMeta(
        "commit.format", "Commit format", "Commit message style: conventional (type(scope): msg) or freeform", "commit"
    ),
    SettingMeta("commit.ai_coauthor", "AI co-author", "Include AI co-author lines in commits", "commit", "boolean"),
    SettingMeta(
        "commit.author", "Author override", "Override the Git author for commits (empty = use git config)", "commit"
    ),
    SettingMeta("commit.pr_title_format", "PR title format", "PR title style: conventional or freeform", "commit"),
    SettingMeta(
        "commit.types",
        "Commit types",
        "Conventional-commit types accepted from an LLM-proposed commit subject or PR title "
        "(when unset: the project's AGENTS.md/CLAUDE.md 'Valid types:' line, else its git history; "
        "sova install and sova commands update store the result)",
        "commit",
        "list",
    ),
    SettingMeta(
        "commit.scopes",
        "Commit scopes",
        "Conventional-commit scopes accepted from an LLM-proposed commit subject or PR title "
        "(empty = no restriction; when unset: the project's 'Valid scopes:' line, else its git history)",
        "commit",
        "list",
    ),
    SettingMeta(
        "commit.branch_naming",
        "Branch naming",
        "Branch name style: conventional (feat/fix/refactor) or freeform",
        "commit",
    ),
    SettingMeta(
        "commit.pr_body_timeout",
        "PR body timeout (seconds)",
        "Time budget of the LLM call that writes the PR description. "
        "A call that times out is retried once with half the diff it first sent (at most half of the diff cap)",
        "commit",
        "number",
    ),
    SettingMeta(
        "commit.pr_body_diff_cap",
        "PR body diff cap (characters)",
        "Largest diff the PR description prompt carries after the diff stat; a longer diff is cut to this size. "
        "Lower it when the PR-body call times out on large diffs",
        "commit",
        "number",
    ),
    # Triage
    SettingMeta(
        "triage.mode",
        "Triage mode",
        "How triage writes results: full (label + body + transition), comment (post comment), dry_run (assess only)",
        "triage",
    ),
    SettingMeta(
        "triage.auto_label", "Auto-label", "Automatically apply suitability labels during triage", "triage", "boolean"
    ),
    SettingMeta(
        "triage.write_body",
        "Write to body",
        "Append assessment text to the issue description (in full mode)",
        "triage",
        "boolean",
    ),
    SettingMeta(
        "triage.write_transition",
        "Trigger transitions",
        "Move issues to TRIAGED state after assessment",
        "triage",
        "boolean",
    ),
    SettingMeta(
        "triage.min_confidence",
        "Min confidence",
        "Minimum confidence threshold (0-1) for auto-triage decisions",
        "triage",
        "number",
    ),
    SettingMeta(
        "triage.labels",
        "Custom labels",
        "Map suitability outcomes to custom label names (empty value = skip labeling for that outcome)",
        "triage",
        "object",
    ),
    SettingMeta(
        "triage.skip_title_prefixes",
        "Skip title prefixes",
        "Tickets with these title prefixes are auto-classified as human_only (e.g. [QE], [Ops])",
        "triage",
        "list",
    ),
    SettingMeta(
        "triage.skip_labels",
        "Skip labels",
        "Tickets with any of these labels are auto-classified as human_only (e.g. post-mvp, QE)",
        "triage",
        "list",
    ),
    SettingMeta(
        "triage.interactive_title_prefixes",
        "Interactive title prefixes",
        "Tickets with these title prefixes are auto-classified as interactive (empty by default; try [Spike])",
        "triage",
        "list",
    ),
    SettingMeta(
        "triage.interactive_labels",
        "Interactive labels",
        "Tickets with any of these labels are auto-classified as interactive (e.g. investigation, spike)",
        "triage",
        "list",
    ),
    SettingMeta(
        "triage.min_quality_score",
        "Min quality score",
        "Minimum issue body quality score (0-8) for agent:ready. Issues below this are blocked or enriched.",
        "triage",
        "number",
    ),
    SettingMeta(
        "triage.auto_enrich",
        "Auto-enrich",
        "Use a focused LLM call to add missing structural sections to low-quality issue bodies during triage",
        "triage",
        "boolean",
    ),
    # Roles
    SettingMeta(
        "roles.default",
        "Default role",
        "Role to assign when none is specified (developer, researcher, triage)",
        "roles",
    ),
    SettingMeta(
        "roles.researcher_model",
        "Researcher model",
        "Model for the researcher role, used by both its research and spec steps",
        "roles",
        options_source="llm",
    ),
    SettingMeta(
        "roles.triage_model",
        "Triage model",
        "Model for the triage role",
        "roles",
        options_source="llm",
    ),
    SettingMeta(
        "roles.reviewer_model",
        "Reviewer model",
        "Model for the reviewer role",
        "roles",
        options_source="llm",
    ),
    SettingMeta(
        "roles.developer_model",
        "Developer model",
        "Model for the developer role (leave empty to route by task complexity)",
        "roles",
        options_source="llm",
    ),
    SettingMeta(
        "roles.developer_runtime_model",
        "Developer runtime model",
        "Model the coding agent runs for every developer step that edits code (develop, "
        "address-review, fix loops), picked from the active runtime's own catalog. Overrides "
        "Developer model and per-step routing for those steps only; summaries and other text "
        "calls keep their routing. Empty means no pin. Hidden for a runtime that does not "
        "support choosing a model (e.g. Codex)",
        "roles",
        options_source="runtime",
    ),
    SettingMeta(
        "roles.planner_model",
        "Planner model",
        "Model for the supervisor planner and the Planner role",
        "roles",
        options_source="llm",
    ),
    *(
        SettingMeta(
            f"roles.{role}_fallback_models",
            f"{label} fallbacks",
            f"Models tried in order when a {who} call hits a billing or rate-limit error. Not set uses the "
            "default fallbacks (agent.fallback_models); an empty list means no fallbacks. Pin explicit IDs",
            "roles",
            "list",
            options_source="llm",
        )
        for role, label, who in (
            ("triage", "Triage", "triage"),
            ("researcher", "Researcher", "research or spec"),
            ("developer", "Developer", "developer pipeline (or address-review)"),
            ("reviewer", "Reviewer", "review or panel review"),
            ("planner", "Planner", "supervisor planner or Planner role"),
        )
    ),
    SettingMeta(
        "roles.nicknames", "Role nicknames", "Short aliases for role names (e.g. dev=developer)", "roles", "object"
    ),
    # Notifications
    SettingMeta(
        "notification.desktop",
        "Desktop notifications",
        "Show native desktop notifications for agent events",
        "server",
        "boolean",
    ),
    SettingMeta(
        "notification.slack_webhook_url",
        "Slack webhook URL",
        "Incoming webhook URL for Slack notifications",
        "server",
        "secret",
    ),
    SettingMeta(
        "notification.email_enabled",
        "Email enabled",
        "Enable email notifications via SMTP",
        "server",
        "boolean",
    ),
    SettingMeta(
        "notification.email_to",
        "Email to",
        "Recipient email address for notifications",
        "server",
    ),
    SettingMeta(
        "notification.email_from",
        "Email from",
        "Sender email address for notifications",
        "server",
    ),
    SettingMeta(
        "notification.email_smtp_host",
        "SMTP host",
        "SMTP server hostname",
        "server",
    ),
    SettingMeta(
        "notification.email_smtp_port",
        "SMTP port",
        "SMTP server port (default 587)",
        "server",
        "number",
    ),
    SettingMeta(
        "notification.email_smtp_starttls",
        "SMTP STARTTLS",
        "Enable STARTTLS encryption for SMTP connection",
        "server",
        "boolean",
    ),
    SettingMeta(
        "notification.email_smtp_user",
        "SMTP username",
        "SMTP authentication username (env: SOVA_NOTIFICATION_EMAIL_SMTP_USER)",
        "server",
        "secret",
    ),
    SettingMeta(
        "notification.email_smtp_password",
        "SMTP password",
        "SMTP authentication password (env: SOVA_NOTIFICATION_EMAIL_SMTP_PASSWORD)",
        "server",
        "secret",
    ),
    SettingMeta(
        "notification.webhook_url",
        "Webhook URL",
        "HTTP POST endpoint for webhook notifications",
        "server",
        "secret",
    ),
    SettingMeta(
        "notification.webhook_headers",
        "Webhook headers",
        'JSON object with custom HTTP headers (e.g. {"Authorization": "Bearer token"})',
        "server",
        "secret",
    ),
    SettingMeta(
        "notification.ntfy_url",
        "ntfy server URL",
        "Base URL of a self-hosted ntfy server (e.g. https://ntfy.example.com); empty disables ntfy",
        "server",
    ),
    SettingMeta(
        "notification.ntfy_topic",
        "ntfy topic",
        "ntfy topic to publish to; empty disables ntfy",
        "server",
    ),
    SettingMeta(
        "notification.ntfy_events",
        "ntfy events",
        "Notification kinds sent to ntfy (needs_human, failed, finished, info); other channels get every event",
        "server",
        "list",
    ),
    SettingMeta(
        "notification.ntfy_token",
        "ntfy access token",
        "Bearer token for an ntfy server that requires authentication "
        "(env SOVA_NOTIFICATION_NTFY_TOKEN overrides the stored token)",
        "server",
        "secret",
    ),
    SettingMeta(
        "notification.link_base_url",
        "Notification link base URL",
        "Dashboard base URL (e.g. https://sova.example.com) used to link a notification to its run or the Agents page",
        "server",
    ),
    # Server
    SettingMeta(
        "server.host",
        "Host",
        "IP address or hostname to bind the dashboard server to",
        "server",
        requires_restart=True,
    ),
    SettingMeta(
        "server.port",
        "Port",
        "TCP port for the dashboard server",
        "server",
        "number",
        requires_restart=True,
    ),
    SettingMeta("server.pid_file", "PID file", "Path to the server PID file (empty = default location)", "server"),
    SettingMeta(
        "server.scheduler_enabled",
        "Scheduler enabled",
        "Run the watch loop, which picks up tracker issues on its own, alongside a single-project dashboard",
        "server",
        "boolean",
        requires_restart=True,
    ),
    SettingMeta(
        "server.log_max_bytes",
        "Log max bytes",
        "Maximum size of log file before rotation (default 10 MB)",
        "server",
        "number",
        requires_restart=True,
    ),
    SettingMeta(
        "server.log_backup_count",
        "Log backup count",
        "Number of rotated log files to keep (default 5)",
        "server",
        "number",
        requires_restart=True,
    ),
    SettingMeta(
        "server.db_backup_generations",
        "Daily database backups kept",
        "How many daily SQLite backups (sova.db.daily, sova.db.daily.1, ...) the server keeps (default 7, at least 1). "
        "A lower value removes the surplus at the next daily backup. The pre-migration backup is separate.",
        "server",
        "number",
    ),
    # External Reviews
    SettingMeta(
        "external_reviews.enabled",
        "Enabled",
        "Enable external review tool integration (e.g. SonarCloud, CodeRabbit, Sourcery)",
        "external_reviews",
        "boolean",
    ),
    SettingMeta(
        "external_reviews.tools",
        "Review tools",
        "External review tools to poll (e.g. sonarcloud, coderabbit, sourcery)",
        "external_reviews",
        "list",
    ),
    SettingMeta(
        "external_reviews.poll_interval",
        _LABEL_POLL_INTERVAL,
        "Seconds between external review status checks",
        "external_reviews",
        "number",
    ),
    SettingMeta(
        "external_reviews.timeout",
        "Timeout (min)",
        "Minutes to wait for external reviews before proceeding",
        "external_reviews",
        "number",
    ),
    SettingMeta(
        "external_reviews.batch_fixes",
        "Batch post-CI fixes",
        "Fix the external review findings in the same push as the fix that follows CI (monitor_ci's for a red "
        "head, address_sonarcloud_findings' after it passes), instead of address_external_findings pushing its own "
        "fix before CI. Needs SonarCloud set up",
        "external_reviews",
        "boolean",
    ),
    SettingMeta(
        "external_reviews.sonarcloud.project_key",
        "SonarCloud project key",
        "SonarCloud project key (e.g. org_repo)",
        "external_reviews",
    ),
    SettingMeta(
        "external_reviews.sonarcloud.coverage_threshold",
        "Coverage threshold",
        "Minimum coverage percentage on new code (must match SonarCloud quality gate)",
        "external_reviews",
        "number",
    ),
    SettingMeta(
        "external_reviews.sonarcloud.local_precheck",
        "Check new code before the first push",
        "Before the first push, measure the share of added lines the test run covered (from the coverage.xml "
        "`make check` wrote) and run SonarCloud's most frequent rules locally, and have the agent fix a shortfall",
        "external_reviews",
        "boolean",
    ),
    SettingMeta(
        "external_reviews.sonarcloud.local_precheck_attempts",
        "New-code fix attempts",
        "Agent passes each pre-push new-code check may run (after develop, and the rules-only re-check before "
        "commit): a coverage gap gets one, rule and comment-length findings are re-checked after each. A shortfall "
        "left after them is logged and the push goes ahead (0 reports without fixing)",
        "external_reviews",
        "number",
    ),
    SettingMeta(
        "external_reviews.coderabbit.trigger_review",
        "Trigger review",
        "Ask for a review (@coderabbitai review) after PR creation, for repos with <10 stars",
        "external_reviews",
        "boolean",
    ),
    # LDAP Directory
    SettingMeta(
        "ldap.enabled",
        "Enabled",
        "Enable LDAP-based issue routing and reviewer suggestions",
        "ldap",
        "boolean",
    ),
    SettingMeta(
        "ldap.server",
        "LDAP server",
        "LDAP server URI (e.g. ldaps://ldap.example.com)",
        "ldap",
    ),
    SettingMeta(
        "ldap.base_dn",
        "Base DN",
        "Search base for people entries (e.g. ou=users,dc=example,dc=com)",
        "ldap",
    ),
    SettingMeta(
        "ldap.group_base_dn",
        "Group base DN",
        "Search base for group entries",
        "ldap",
    ),
    SettingMeta(
        "ldap.timeout_seconds",
        "Timeout (s)",
        "Seconds to wait for LDAP connectivity and queries before failing open",
        "ldap",
        "number",
    ),
    SettingMeta(
        "ldap.cache_ttl_seconds",
        "Cache TTL (s)",
        "Seconds to cache LDAP query results to avoid repeated queries during batch triage",
        "ldap",
        "number",
    ),
    SettingMeta(
        "ldap.uid_attribute",
        "UID attribute",
        "Directory attribute holding a person's unique id (uid for OpenLDAP, sAMAccountName for AD)",
        "ldap",
    ),
    SettingMeta(
        "ldap.allow_insecure",
        "Allow insecure",
        "Allow a non-ldaps:// server URI (development directories only)",
        "ldap",
        "boolean",
    ),
    SettingMeta(
        "ldap.ca_cert_file",
        "CA cert file",
        "PEM CA bundle path for validating the server certificate (empty uses the system trust store)",
        "ldap",
    ),
    SettingMeta(
        "ldap.team_mapping",
        "Team mapping",
        "Maps a technical area/component label to an LDAP group cn for assignee resolution",
        "ldap",
        "object",
    ),
    SettingMeta(
        "ldap.uid_mapping",
        "UID mapping",
        "Maps a github_user to its LDAP uid when the two identifiers differ",
        "ldap",
        "object",
    ),
    SettingMeta(
        "ldap.attribute_map",
        "Profile attribute map",
        f"Maps a person profile field ({', '.join(LDAP_PROFILE_FIELDS)}) to the directory attribute that holds "
        "it; entries are merged over the standard inetOrgPerson defaults, and an empty value turns a field off",
        "ldap",
        "object",
    ),
    # Security
    SettingMeta(
        "egress.mode",
        "Egress filter mode",
        "Egress filter: off (passthrough), warn (redact and post), block (skip the post)",
        "security",
    ),
    SettingMeta(
        "security.prompt_guard",
        "Prompt injection guard",
        "Scan assembled LLM prompts for injection patterns before sending",
        "security",
        "boolean",
    ),
    SettingMeta(
        "security.prompt_guard_threshold",
        "Guard threshold",
        "Risk score threshold (0-1) above which prompts are blocked",
        "security",
        "number",
    ),
    SettingMeta(
        "security.custom_deny_patterns",
        "Custom deny patterns",
        "Additional regex patterns to flag as prompt injection (one per line)",
        "security",
        "list",
    ),
    # Dashboard
    SettingMeta(
        "dashboard.confirm_model",
        "Model confirmation",
        "When to show the model selection modal: complex_only (prompt for complex/epic), always, or never",
        "dashboard",
        "string",
    ),
    SettingMeta(
        "dashboard.gc_on_startup",
        "GC on startup",
        "Run issue-aware GC (worktree and branch cleanup) on dashboard startup (single-project mode only)",
        "dashboard",
        "boolean",
    ),
    SettingMeta(
        "dashboard.port",
        "Dashboard port",
        "TCP port the dashboard server listens on",
        "dashboard",
        "number",
    ),
    SettingMeta(
        "dashboard.rate_limit_per_minute",
        "Rate limit per minute",
        "Maximum requests per minute to one route from one client address (default 60, set 0 to disable)",
        "dashboard",
        "number",
    ),
    SettingMeta(
        "dashboard.csrf_secret",
        "CSRF secret",
        "Signs the CSRF token on a non-loopback bind, where every API request needs it; "
        "without it, or with one shorter than 32 characters or with fewer than 8 distinct characters, "
        "such a bind refuses every request but its health probes and self-authenticating machine endpoints. "
        "Generate with: python -c 'import secrets; print(secrets.token_urlsafe(32))'. Unused on a loopback bind",
        "dashboard",
        "secret",
    ),
    SettingMeta(
        "dashboard.setup_roots",
        "Setup roots",
        "Directories the setup wizard may browse and install into (default: your home directory). "
        "The project the dashboard was started with is always allowed. On the global multi-project hub "
        "no project is in scope, so set SOVA_DASHBOARD_SETUP_ROOTS in the server environment instead, "
        'as a JSON array such as ["~/code"] (a comma-separated value is not accepted there)',
        "dashboard",
        "list",
    ),
    SettingMeta(
        "dashboard.hidden_issues",
        "Hidden issues",
        "Issue numbers the Work board leaves out of Up next. Display only: hiding changes no label, "
        "tracker state, queue entry or supervisor decision",
        "dashboard",
        "list",
        item_type="int",
    ),
    SettingMeta(
        "dashboard.proxy_origins",
        "Proxy origins",
        "HTTPS origins of a Tailscale Serve proxy in front of this loopback dashboard, such as "
        "https://mac.example.ts.net. Each is trusted as a Host and Origin, and a request to it must "
        "carry an allowed Tailscale login (see Proxy allowed logins). Never use Tailscale Funnel: "
        "Funnel requests are always refused. Server-wide, read at startup from the project the server serves "
        "(on the multi-project hub, the directory it was started in). "
        "Env: SOVA_DASHBOARD_PROXY_ORIGINS as a JSON array",
        "dashboard",
        "list",
        requires_restart=True,
    ),
    SettingMeta(
        "dashboard.proxy_allowed_logins",
        "Proxy allowed logins",
        "Tailscale logins (the Tailscale-User-Login header Serve sets, such as you@github) allowed "
        "through a proxy origin. Empty refuses every proxied request. Read at startup from the same project as "
        "Proxy origins. Env: SOVA_DASHBOARD_PROXY_ALLOWED_LOGINS as a JSON array",
        "dashboard",
        "list",
        requires_restart=True,
    ),
    # MCP
    SettingMeta(
        "mcp.enabled",
        "Enabled",
        "Enable MCP (Model Context Protocol) endpoint for agent self-inspection",
        "mcp",
        "boolean",
    ),
    SettingMeta(
        "mcp.token_secret",
        "Token secret",
        "HMAC secret for signing MCP tokens (auto-generated if empty)",
        "mcp",
        "secret",
    ),
    SettingMeta(
        "mcp.token_expiry_hours",
        "Token expiry (hours)",
        "Hours before an MCP token expires (default 24)",
        "mcp",
        "number",
    ),
    # MCP: Atlassian sidecar (mcp-atlassian)
    SettingMeta(
        "mcp.atlassian.enabled",
        "Atlassian sidecar enabled",
        "Give agents Confluence and enhanced Jira access via the mcp-atlassian MCP server",
        "mcp",
        "boolean",
    ),
    SettingMeta(
        "mcp.atlassian.jira_url",
        "Jira URL",
        "Base URL of the Jira instance for the Atlassian MCP sidecar (Cloud or on-prem)",
        "mcp",
    ),
    SettingMeta(
        "mcp.atlassian.confluence_url",
        "Confluence URL",
        "Base URL of the Confluence instance for the Atlassian MCP sidecar",
        "mcp",
    ),
    SettingMeta(
        "mcp.atlassian.auth_type",
        "Auth type",
        "Authentication method: personal access token (on-prem) or API token (Cloud)",
        "mcp",
        "select",
        options=("pat", "api_token"),
    ),
    SettingMeta(
        "mcp.atlassian.email",
        "Email",
        "Account email for API token authentication (Cloud only, not needed for PAT)",
        "mcp",
    ),
    SettingMeta(
        "mcp.atlassian.token",
        "Token",
        "Personal access token or API token for the Atlassian MCP sidecar",
        "mcp",
        "secret",
    ),
    SettingMeta(
        "mcp.atlassian.read_only",
        "Read-only mode",
        "Restrict the Atlassian MCP sidecar to read-only operations (recommended)",
        "mcp",
        "boolean",
    ),
    SettingMeta(
        "mcp.atlassian.toolsets",
        "Toolsets",
        "mcp-atlassian toolsets exposed to agents (e.g. default, all, jira_agile)",
        "mcp",
        "list",
    ),
    # Testing (in Development group)
    SettingMeta(
        "testing.baseline_enabled",
        "Test baseline",
        "Capture a test baseline snapshot before development to detect regressions",
        "develop",
        "boolean",
    ),
    SettingMeta(
        "testing.baseline_timeout",
        "Baseline timeout (s)",
        "Maximum seconds for the baseline test suite run (must be > 0)",
        "develop",
        "number",
    ),
    SettingMeta(
        "testing.check_workers",
        "Check workers",
        "pytest-xdist workers for each check command SOVA runs or an agent it starts runs (sets "
        "PYTEST_XDIST_AUTO_NUM_WORKERS unless already set). 0 splits the cores and available memory between the "
        "agents running now (counted machine-wide from lease files), at least 2; any other value is a fixed count",
        "develop",
        "number",
    ),
    # Output
    SettingMeta(
        "output.retention_days",
        "Output retention (days)",
        "Days to keep agent output lines after run completion",
        "dashboard",
        "number",
        requires_restart=True,
    ),
    SettingMeta(
        "output.step_retention_days",
        "Step history retention (days)",
        "Days to keep a finished run's step rows after it ends; paused runs and runs awaiting approval keep theirs",
        "dashboard",
        "number",
        requires_restart=True,
    ),
    # Activity Feed
    SettingMeta(
        "feed.retention_days",
        "Feed retention (days)",
        "Days to keep persisted activity feed events before pruning",
        "dashboard",
        "number",
    ),
    # Conversations (feed panel tabs)
    SettingMeta(
        "conversation.model",
        "Conversation model",
        "Model for conversation turns; empty uses agent.model. Pin an explicit ID (e.g. claude-sonnet-5), "
        "not a bare alias",
        "conversation",
        # The turn runs on the agent runtime (its --model), so the choices are the runtime's, not the LLM provider's.
        options_source="runtime",
    ),
    SettingMeta(
        "conversation.max_concurrent",
        "Concurrent turns",
        "Conversation turns that may run at once in this project; they take no agent pool slot",
        "conversation",
        "number",
    ),
    SettingMeta(
        "conversation.turn_timeout",
        "Turn timeout (s)",
        "Seconds a conversation turn may run before it is stopped and recorded as failed",
        "conversation",
        "number",
    ),
    SettingMeta(
        "conversation.max_turn_budget_usd",
        "Turn budget (USD)",
        "Cost cap passed to the runtime for one conversation turn, where the runtime enforces one",
        "conversation",
        "number",
    ),
    # Dependency Health
    SettingMeta(
        "dependency_health.enabled",
        "Dependency health scanning",
        "Scan the target project's manifests for outdated, deprecated, and vulnerable dependencies",
        "dependency_health",
        "boolean",
    ),
    SettingMeta(
        "dependency_health.cache_ttl_minutes",
        "Cache TTL (minutes)",
        "How long a dependency scan snapshot is cached before a rescan is triggered",
        "dependency_health",
        "number",
    ),
    SettingMeta(
        "dependency_health.registry_timeout_seconds",
        "Registry timeout (s)",
        "Per-request timeout when querying package registries for latest version info",
        "dependency_health",
        "number",
    ),
    # Resource Monitoring (in Agent Health group)
    SettingMeta(
        "monitoring.enabled",
        "Resource monitoring",
        "Collect CPU, memory, and I/O metrics for agent processes",
        "agent_health",
        "boolean",
    ),
    SettingMeta(
        "monitoring.interval",
        "Monitoring interval (s)",
        "Seconds between resource samples (must be > 0)",
        "agent_health",
        "number",
    ),
    SettingMeta(
        "monitoring.tdp_override",
        "TDP override (W)",
        "Override auto-detected chip TDP in watts for energy estimation (empty = auto-detect)",
        "agent_health",
        "number",
    ),
    SettingMeta(
        "monitoring.safety_margin",
        "Safety margin",
        "Fraction of CPU/memory to reserve when computing capacity recommendations (0.0-0.5)",
        "agent_health",
        "number",
    ),
    SettingMeta(
        "monitoring.co2_grams_per_kwh",
        "Carbon intensity (g CO2/kWh)",
        "Grid carbon intensity for CO2 emissions estimation (default 436 = world average)",
        "agent_health",
        "number",
    ),
    # Integration
    SettingMeta(
        "integration.merge_method",
        "Merge method",
        "PR merge strategy: auto (the one method the repository allows), squash, rebase, or merge",
        "integration",
    ),
    SettingMeta(
        "integration.delete_branch",
        "Delete branch after merge",
        "Remove the remote branch after successful merge",
        "integration",
        "boolean",
    ),
    SettingMeta(
        "integration.merge_queue_enabled",
        "Merge queue",
        "Merge queue handling: auto (detect via GraphQL), true (always use), false (never use)",
        "integration",
    ),
    SettingMeta(
        "integration.merge_queue_poll_interval",
        "Queue poll interval (s)",
        "Seconds between merge queue status checks",
        "integration",
        "number",
    ),
    SettingMeta(
        "integration.merge_queue_timeout",
        "Queue timeout (s)",
        "Maximum seconds to wait for merge queue processing before timing out",
        "integration",
        "number",
    ),
    SettingMeta(
        "integration.post_merge_state",
        "Post-merge state",
        "State for each issue a merged PR closes with a closing keyword: done (close) or on_qa (add label, keep open). "
        "Jira accepts arbitrary state names.",
        "integration",
    ),
    # RTK
    SettingMeta(
        "rtk.enabled",
        "RTK compression",
        "Inject RTK PreToolUse hook into .claude/settings.json during install (no-op when RTK is not installed)",
        "agent",
        "boolean",
    ),
    # Prompt Compression (Headroom)
    SettingMeta(
        "compression.enabled",
        "Prompt compression",
        "Enable Headroom compression for standalone compress() calls (experimental; needs 'compression' extra).",
        "agent",
        "boolean",
    ),
    SettingMeta(
        "compression.min_chars",
        "Compression min size",
        "Minimum payload size in characters before compression is applied.",
        "agent",
        "number",
    ),
    # CodeRabbit Quota
    SettingMeta(
        "coderabbit_quota.enabled",
        "CodeRabbit quota tracking",
        "Track CodeRabbit's review limit and send each review request when a slot is free. A PR never waits for it",
        "external_reviews",
        "boolean",
    ),
    SettingMeta(
        "coderabbit_quota.plan",
        "CodeRabbit plan",
        "CodeRabbit plan (free, oss, pro, pro_plus): sets default reviews_per_hour, free and oss by star count",
        "external_reviews",
    ),
    SettingMeta(
        "coderabbit_quota.reviews_per_hour",
        "CR reviews per hour",
        "Maximum CodeRabbit reviews per rolling window (unset = derive from plan, 0 = unlimited)",
        "external_reviews",
        "number",
    ),
    SettingMeta(
        "coderabbit_quota.window_minutes",
        "CR quota window (min)",
        "Rolling window duration in minutes for rate limit tracking",
        "external_reviews",
        "number",
    ),
    # PR Monitor
    SettingMeta(
        "pr_monitor.enabled",
        "PR monitor",
        "Enable background PR monitoring with state-change notifications and CodeRabbit auto-retry",
        "external_reviews",
        "boolean",
        requires_restart=True,
    ),
    SettingMeta(
        "pr_monitor.poll_interval",
        "PR monitor poll interval (s)",
        "Seconds between PR state polling cycles",
        "external_reviews",
        "number",
        requires_restart=True,
    ),
    SettingMeta(
        "pr_monitor.notify_on_approval",
        "Notify on approval",
        "Desktop notification when a PR is approved",
        "external_reviews",
        "boolean",
    ),
    SettingMeta(
        "pr_monitor.notify_on_changes_requested",
        "Notify on changes requested",
        "Desktop notification when a reviewer requests changes",
        "external_reviews",
        "boolean",
    ),
    SettingMeta(
        "pr_monitor.notify_on_ci_failure",
        "Notify on CI failure",
        "Desktop notification when CI fails on a PR",
        "external_reviews",
        "boolean",
    ),
    SettingMeta(
        "pr_monitor.notify_on_ready_to_merge",
        "Notify on ready to merge",
        "Desktop notification when a PR is approved with green CI",
        "external_reviews",
        "boolean",
    ),
    SettingMeta(
        "pr_monitor.auto_retry_coderabbit",
        "Auto-retry CodeRabbit",
        "Automatically ask CodeRabbit again for a review it refused over its limit",
        "external_reviews",
        "boolean",
    ),
    # Supervisor
    SettingMeta(
        "supervisor.enabled",
        "Enabled",
        "Enable the dependency-aware task progression engine; saving starts or stops it at once",
        "supervisor",
        "boolean",
    ),
    SettingMeta(
        "supervisor.auto_triage",
        "Auto-triage",
        "Automatically spawn triage agent for new backlog issues",
        "supervisor",
        "boolean",
    ),
    SettingMeta(
        "supervisor.auto_research",
        "Auto-research",
        "Automatically spawn researcher after triage when dependencies are met",
        "supervisor",
        "boolean",
    ),
    SettingMeta(
        "supervisor.auto_develop",
        "Auto-develop",
        "Automatically spawn developer after research (requires spec approval by default)",
        "supervisor",
        "boolean",
    ),
    SettingMeta(
        "supervisor.auto_address_review",
        "Auto-address review",
        "Automatically spawn the address-review pipeline when the SOVA verdict is revise or block, "
        "and the /address-pr command when an external reviewer requested changes or threads are unresolved",
        "supervisor",
        "boolean",
    ),
    SettingMeta(
        "supervisor.auto_review",
        "Auto-review",
        "Automatically spawn the Reviewer when a PR has no current SOVA review or its findings were "
        "addressed (re-review), so the loop reaches an approving verdict without a human click",
        "supervisor",
        "boolean",
    ),
    SettingMeta(
        "supervisor.auto_integrate",
        "Auto-integrate",
        "Automatically run integration pipeline when PR is approved",
        "supervisor",
        "boolean",
    ),
    SettingMeta(
        "supervisor.auto_rebase",
        "Auto-rebase",
        "Automatically rebase PRs with merge conflicts using LLM-assisted conflict resolution",
        "supervisor",
        "boolean",
    ),
    SettingMeta(
        "supervisor.require_approval",
        "Require approval",
        "Store actionable decisions for human review instead of executing immediately",
        "supervisor",
        "boolean",
    ),
    SettingMeta(
        "supervisor.respect_dependencies",
        "Respect dependencies",
        "Gate agent spawning on dependency graph (block until all deps are DONE)",
        "supervisor",
        "boolean",
    ),
    SettingMeta(
        "supervisor.respect_ownership",
        "Respect ownership",
        "Automatic work, CodeRabbit review retries included, skips issues and PRs owned by other users and claims "
        "unassigned issues on spawn. "
        "A button you press runs on them too, as this install's GitHub user (when gh is logged in as that user)",
        "supervisor",
        "boolean",
    ),
    SettingMeta(
        "supervisor.file_overlap_gate",
        "File overlap gate",
        "Defer tasks whose predicted file changes overlap with in-flight branches",
        "supervisor",
        "boolean",
    ),
    SettingMeta(
        "supervisor.file_overlap_threshold",
        "File overlap threshold",
        "Minimum overlap ratio (common files / union) to trigger the gate (0.0 = any overlap blocks)",
        "supervisor",
        "number",
    ),
    SettingMeta(
        "supervisor.poll_interval_seconds",
        _LABEL_POLL_INTERVAL,
        "Seconds between progression evaluation cycles (at least 60)",
        "supervisor",
        "number",
    ),
    SettingMeta(
        "supervisor.log_retention_days",
        "Log retention (days)",
        "Days to retain supervisor decision logs before purging",
        "supervisor",
        "number",
    ),
    SettingMeta(
        "supervisor.max_spawns_per_cycle",
        "Max spawns per cycle",
        "Maximum number of agents the supervisor spawns per poll cycle",
        "supervisor",
        "number",
    ),
    SettingMeta(
        "supervisor.max_researcher_failures",
        "Max researcher failures",
        "Block researcher spawn after this many consecutive failures (0 = unlimited)",
        "supervisor",
        "number",
    ),
    SettingMeta(
        "supervisor.max_developer_failures",
        "Max developer failures",
        "Block developer spawn after this many consecutive failures (0 = unlimited)",
        "supervisor",
        "number",
    ),
    SettingMeta(
        "supervisor.research_lookahead",
        "Research lookahead",
        "Hold new researchers once this many queued issues already wait ahead of development: researched, "
        "or being researched (0 = unlimited)",
        "supervisor",
        "number",
    ),
    SettingMeta(
        "supervisor.ci_warn_minutes",
        "CI warn threshold (minutes)",
        "Warn in dashboard when remaining CI minutes drop below this value",
        "supervisor",
        "number",
    ),
    SettingMeta(
        "supervisor.ci_block_minutes",
        "CI block threshold (minutes)",
        "Block developer spawns when remaining CI minutes drop below this value",
        "supervisor",
        "number",
    ),
    SettingMeta(
        "supervisor.persona_path",
        "Persona path",
        "Override path for the supervisor persona file (default: ~/.config/sova/supervisor_persona.md)",
        "supervisor",
    ),
    SettingMeta(
        "supervisor.llm_planning",
        "LLM Planning",
        "Enable LLM-based planning before each supervisor cycle. "
        "Uses the configured LLM provider (default: Claude Code CLI). "
        "When disabled, the supervisor runs in purely deterministic mode.",
        "supervisor",
        "boolean",
    ),
    SettingMeta(
        "supervisor.planner_timeout_seconds",
        "Planner timeout (seconds)",
        "Timeout for the planner LLM call. Prompt size is bounded by planner_issue_health_max_rows and "
        "planner_max_failures_in_context regardless of queue length, so latency no longer scales with queue size. "
        "Minimum 10s.",
        "supervisor",
        "integer",
    ),
    SettingMeta(
        "supervisor.planner_max_attempts",
        "Planner max attempts",
        "Number of times to retry a timed-out planner LLM call, with exponential backoff "
        "(parse failures are never retried)",
        "supervisor",
        "integer",
    ),
    SettingMeta(
        "supervisor.planner_retry_backoff_seconds",
        "Planner retry backoff (seconds)",
        "Base delay between planner retry attempts; doubles after each attempt, and each wait is jittered to "
        "between half and all of it. 0 retries immediately with no delay.",
        "supervisor",
        "number",
    ),
    SettingMeta(
        "supervisor.planner_issue_health_max_rows",
        "Planner issue health max rows",
        "Maximum number of queued issues rendered in the planner's Issue Health prompt section (bounds prompt size). "
        "Distinct from the dashboard's Planner Health widget, which tracks LLM call success/failure, not issue rows.",
        "supervisor",
        "integer",
    ),
    SettingMeta(
        "supervisor.planner_max_failures_in_context",
        "Planner max failures in context",
        "Maximum number of recent failure records rendered in the planner's Recent Failures prompt section",
        "supervisor",
        "integer",
    ),
    SettingMeta(
        "supervisor.auto_queue",
        "Auto queue",
        "Enable deterministic queue maintenance: prune done issues, "
        "discover ready issues, and apply LLM planner queue changes each cycle.",
        "supervisor",
        "boolean",
    ),
    SettingMeta(
        "supervisor.max_queue_size",
        "Max queue size",
        "Maximum number of issues in the task queue (0 = unlimited, default 10). "
        "The cap only limits additions; existing entries are never removed to satisfy it.",
        "supervisor",
        "integer",
    ),
    SettingMeta(
        "supervisor.task_queue",
        "Task queue",
        "Ordered list of issue numbers for the supervisor to evaluate "
        "(empty = evaluate nothing; use auto-queue to populate)",
        "supervisor",
        "list",
        item_type="int",
    ),
    SettingMeta(
        "supervisor.decision_staleness_threshold_seconds",
        "Decision staleness threshold (seconds)",
        "Flag an open, non-done issue whose most recent supervisor decision is older than this "
        "while it is absent from the current cycle's evaluated set (dropped out of the scan)",
        "supervisor",
        "integer",
    ),
    # Agent Health: Memory Guard
    SettingMeta(
        "memory_guard.enabled",
        "Memory guard",
        "Check system memory before spawning agents: available memory against the two thresholds below and, on macOS, "
        "the operating system's own critical memory pressure",
        "agent_health",
        "boolean",
    ),
    SettingMeta(
        "memory_guard.warn_threshold_gb",
        "Memory warn threshold (GB)",
        "Show a warning banner when available memory drops below this value",
        "agent_health",
        "number",
    ),
    SettingMeta(
        "memory_guard.block_threshold_gb",
        "Memory block threshold (GB)",
        "Block agent spawning when available memory drops below this value; "
        "critical macOS memory pressure blocks it too",
        "agent_health",
        "number",
    ),
    SettingMeta(
        "memory_guard.runtime_action",
        "Memory pressure runtime action",
        "What the watchdog does when already-running agents push available memory below the "
        "block threshold: warn only, or stop the most-recently-started agent (on by default: warn). "
        "Critical macOS memory pressure alone only warns",
        "agent_health",
        "select",
        options=("warn", "stop_newest"),
    ),
    # Agent Health: Network Guard
    SettingMeta(
        "network_guard.enabled",
        "Network guard",
        "Detect loss of connectivity to GitHub and the LLM provider (on by default)",
        "agent_health",
        "boolean",
    ),
    SettingMeta(
        "network_guard.block_spawns",
        "Block spawns while offline",
        "Refuse new agent spawns while the network is unreachable, since they fail within "
        "seconds having done nothing (on by default). Force still bypasses this",
        "agent_health",
        "boolean",
    ),
    SettingMeta(
        "network_guard.auto_resume",
        "Resume after an outage",
        "Resume runs that failed because of a network outage once the connection returns, "
        "skipping the steps they had already completed (on by default)",
        "agent_health",
        "boolean",
    ),
    SettingMeta(
        "network_guard.recovery_grace_seconds",
        "Recovery grace period (seconds)",
        "How long the connection must stay healthy before anything is resumed, so a flapping "
        "connection does not spend the retry budget",
        "agent_health",
        "integer",
    ),
    SettingMeta(
        "recovery.kill_orphans",
        "Kill orphaned agents on restart",
        "When the server restarts and finds an agent it launched still running, stop it and mark the run "
        "interrupted instead of adopting it (off by default: the agent is adopted and left running)",
        "agent_health",
        "boolean",
    ),
    SettingMeta(
        "network_guard.resume_window_minutes",
        "Resume window (minutes)",
        "Only runs that failed this recently are resumed; older failures are left alone",
        "agent_health",
        "integer",
    ),
    SettingMeta(
        "network_guard.max_auto_resumes_per_hour",
        "Max auto-resumes per hour",
        "Per-project cap on automatic resumes (0 disables the cap)",
        "agent_health",
        "integer",
    ),
    # Agent Health: Watchdog
    SettingMeta(
        "watchdog.enabled",
        "Agent watchdog",
        "Detect stuck, zombie, and bypassed agent processes",
        "agent_health",
        "boolean",
    ),
    SettingMeta(
        "watchdog.check_interval_seconds",
        "Watchdog interval (s)",
        "Seconds between watchdog scan cycles",
        "agent_health",
        "number",
    ),
    SettingMeta(
        "watchdog.pipeline_adopt_timeout_minutes",
        "Pipeline adopt timeout (min)",
        "Minutes before a developer or researcher run that has not started its step pipeline is killed; "
        "other runs (reviews, plans, triage, dashboard commands) have no pipeline and are exempt",
        "agent_health",
        "number",
    ),
    SettingMeta(
        "watchdog.no_output_warn_minutes",
        "No-output warn (min)",
        "Minutes without output before emitting a warning feed event",
        "agent_health",
        "number",
    ),
    SettingMeta(
        "watchdog.no_output_kill_minutes",
        "No-output kill (min)",
        "Minutes without output before killing the agent process",
        "agent_health",
        "number",
    ),
    SettingMeta(
        "watchdog.step_warn_minutes",
        "Step warn (min)",
        "Minutes on one attempt at a pipeline step before emitting a warning feed event, but never before the "
        "step's own time limit has passed",
        "agent_health",
        "number",
    ),
    SettingMeta(
        "watchdog.step_kill_minutes",
        "Step kill (min)",
        "Minutes on one attempt at a pipeline step before killing the agent process, but never sooner than 10 "
        "minutes after the step's own time limit (such as develop.step_timeout_complex), which should end it first",
        "agent_health",
        "number",
    ),
    SettingMeta(
        "watchdog.cooldown_minutes",
        "Cooldown (min)",
        "Minutes between repeated alerts for the same run and signal type",
        "agent_health",
        "number",
    ),
    # Fleet
    SettingMeta(
        "fleet.cache_ttl_seconds",
        "Fleet cache TTL (s)",
        "Seconds to cache fleet-wide aggregation results before re-querying project databases",
        "fleet",
        "number",
    ),
    SettingMeta(
        "fleet.query_timeout_seconds",
        "Fleet query timeout (s)",
        "Maximum seconds to wait for a single project database query before skipping that project",
        "fleet",
        "number",
    ),
    SettingMeta(
        "fleet.sova_repo",
        "SOVA repository",
        "GitHub repository (owner/repo) where fleet-proposed issues are created",
        "fleet",
        "string",
    ),
    # Awareness
    SettingMeta(
        "awareness.enabled",
        "Enabled",
        "Enable the awareness subsystem (briefing, providers)",
        "awareness",
        "boolean",
    ),
    SettingMeta(
        "awareness.providers",
        "Providers",
        "List of enabled provider names (gmail, gcal, reminders, pr_status, agent_runs, dependency_health)",
        "awareness",
        "list",
    ),
    SettingMeta(
        "awareness.gmail_token_path",
        "Gmail token path",
        "Path to Google OAuth token pickle (empty = default location)",
        "awareness",
    ),
    SettingMeta(
        "awareness.gmail_lookback_hours",
        "Gmail lookback (hours)",
        "How far back to fetch unread emails",
        "awareness",
        "number",
    ),
    SettingMeta(
        "awareness.gmail_ignore_labels",
        "Gmail ignore labels",
        "Gmail labels to exclude from briefing",
        "awareness",
        "list",
    ),
    SettingMeta(
        "awareness.gcal_calendars",
        "Calendar IDs",
        "Google Calendar IDs to include (primary = default calendar)",
        "awareness",
        "list",
    ),
    SettingMeta(
        "awareness.gcal_lookahead_hours",
        "Calendar lookahead (hours)",
        "How far ahead to show calendar events",
        "awareness",
        "number",
    ),
    SettingMeta(
        "awareness.reminders_lists",
        "Reminders lists",
        "Apple Reminders lists to include",
        "awareness",
        "list",
    ),
    SettingMeta(
        "awareness.pr_github_user",
        "GitHub user for PRs",
        "GitHub username for review-requested detection across projects",
        "awareness",
    ),
    SettingMeta(
        "awareness.dismiss_expiry_days",
        "Dismiss expiry (days)",
        "How long a dismissed briefing item stays hidden; after that it shows again if it still applies (1 to 365)",
        "awareness",
        "number",
    ),
    # Oversight Agent
    SettingMeta(
        "oversight.enabled",
        "Enabled",
        "Enable the oversight agent background daemon for autonomous project monitoring",
        "oversight",
        "boolean",
    ),
    SettingMeta(
        "oversight.wake_interval_minutes",
        "Wake interval (min)",
        "Minutes between oversight agent wake cycles (minimum 1)",
        "oversight",
        "number",
    ),
    SettingMeta(
        "oversight.auto_create_issues",
        "Auto-create issues",
        "Automatically create GitHub Issues from oversight findings above the confidence threshold",
        "oversight",
        "boolean",
    ),
    SettingMeta(
        "oversight.auto_triage",
        "Auto-triage",
        "Automatically run sova triage on global issues created by the oversight agent",
        "oversight",
        "boolean",
    ),
    SettingMeta(
        "oversight.confidence_threshold",
        "Confidence threshold",
        "Minimum confidence score (0.0 to 1.0) for a finding to be filed as an issue",
        "oversight",
        "number",
    ),
    SettingMeta(
        "oversight.persona_path",
        "Persona path",
        "Override path for the operations persona file (default: ~/.config/sova/operations_persona.md)",
        "oversight",
    ),
    SettingMeta(
        "oversight.analysis_model",
        "Analysis model",
        "LLM model for oversight analysis; pin an explicit ID (e.g. claude-sonnet-5), not a bare alias",
        "oversight",
        options_source="llm",
    ),
    SettingMeta(
        "oversight.dedup_window_days",
        "Dedup window (days)",
        "Number of days to look back when deduplicating analysis findings (minimum 1)",
        "oversight",
        "number",
    ),
    SettingMeta(
        "oversight.analysis_timeout_seconds",
        "Analysis timeout (sec)",
        "Timeout in seconds for the LLM analysis call (minimum 10)",
        "oversight",
        "number",
    ),
    # A2A Protocol
    SettingMeta(
        "a2a.enabled",
        "Enable A2A protocol",
        "Expose SOVA roles as discoverable A2A agents (disabled by default for security)",
        "a2a",
        "boolean",
    ),
    SettingMeta(
        "a2a.endpoint_base",
        "Endpoint base URL",
        "Base URL for A2A Agent Card (e.g. http://localhost:8111). Auto-detected if empty.",
        "a2a",
    ),
    # Conflict Resolution
    SettingMeta(
        "conflict_resolution.models",
        "Models",
        "LiteLLM model IDs for multi-model consensus conflict resolution (e.g. claude-sonnet-4-6, gemini/gemini-pro)",
        "conflict_resolution",
        "list",
    ),
    SettingMeta(
        "conflict_resolution.consensus_threshold",
        "Consensus threshold",
        "Fraction of models that must agree for auto-apply (0.0-1.0, default 0.66)",
        "conflict_resolution",
        "number",
    ),
    SettingMeta(
        "conflict_resolution.prompt_templates",
        "Prompt templates",
        "Per-model prompt templates keyed by model ID prefix (e.g. gemini, claude).",
        "conflict_resolution",
        "object",
    ),
]

META_BY_KEY: dict[str, SettingMeta] = {m.key: m for m in REGISTRY}

# Every setting whose value must never be displayed or returned in plaintext.
SECRET_KEYS: frozenset[str] = frozenset(m.key for m in REGISTRY if m.value_type == "secret")


def get_meta(key: str) -> SettingMeta | None:
    """Look up metadata for a config key."""
    return META_BY_KEY.get(key)


# Which saved settings a running server applies live (the reload target) and which need a restart. The
# dashboard dispatches the reloads; ``sova config set`` only warns, since it cannot reach a running server.

RESTART_REQUIRED_PREFIXES = frozenset({"server.", "watch.", "database_url"})

RELOAD_PREFIX_MAP: dict[str, str] = {
    "supervisor.": "supervisor",
    "oversight.": "oversight",
    "watchdog.": "watchdog",
    "memory_guard.": "watchdog",
    "pr_monitor.": "pr_monitor",
    "coderabbit_quota.": "coderabbit_quota",
    "integration.": "integration",
    "llm.": "llm",
    "agent.runtime": "runtime",
    "codex.": "runtime",
}


def match_reload_target(key: str) -> str | None:
    """Match a config key to a reload target via prefix lookup."""
    for prefix, target in RELOAD_PREFIX_MAP.items():
        if key == prefix.rstrip(".") or key.startswith(prefix):
            return target
    return None


def key_requires_restart(key: str) -> bool:
    """Return True when changing *key* only takes effect after a server restart."""
    meta = get_meta(key)
    if meta is not None and meta.requires_restart:
        return True
    return any(key == prefix or key.startswith(prefix) for prefix in RESTART_REQUIRED_PREFIXES)
