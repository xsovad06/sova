# Model Selection Architecture

Status: proposal for review (author: Opus 4.8, 2026-09-02)
Grounding: every claim below is verified against the current code at file:line. Where the
original briefing (`docs/specs/model-selection-research-context.md` and `docs/specs/model-selection-task-plan.md`) was wrong, the correction is called out inline.
Companion documents: [model-selection-task-plan.md](specs/model-selection-task-plan.md),
[model-selection-risk-assessment.md](model-selection-risk-assessment.md).

---

## Routing and Discovery Summary

Moved from `.claude/rules/architecture.md` (issue #1338).

Model routing is config-driven via three mechanisms: task-type-specific overrides (`llm.routing.{task_type}`), complexity-tier defaults (`llm.routing.{tier}`), and per-role fallbacks (`roles.{role}_model`). The system unifies LLM provider selection (Claude Code CLI, Anthropic API, LiteLLM multi-provider) behind an abstract `LLMProvider` ABC with pluggable error classification, availability checking, and fallback chaining. The sections below give the complete design, verified root causes, and migration roadmap.

**Always pin explicit model IDs in `sova.toml`, never generic aliases.** A bare alias (`opus`, `sonnet`, `haiku`) is resolved by the Claude CLI, not SOVA, so a new CLI release can silently point it at a model unavailable on Vertex (issue #619, PR #702, #828). Applies to `agent.model`, `roles.researcher_model`, `roles.triage_model`, `oversight.analysis_model`, and every `agent.fallback_models` entry. The shipped defaults follow the same rule: `agent.model` defaults to `claude-opus-5-6`, and `confidence.model`, `roles.triage_model`, `roles.reviewer_model`, `roles.planner_model` and `oversight.analysis_model` to `claude-sonnet-5-6` (#1381, #1753), and so do the reviewer, planner and review-panel fallbacks. A project that never set these keys must resolve exactly as it did with the old bare defaults, so `sova/llm/backends.py:tier_for_shipped_default()` maps each shipped ID, and the 5.5 IDs shipped before it, back to the tier it replaced: an `llm.model_aliases` entry for that tier (`vertex:sonnet`, then `sonnet`) still governs the shipped ID on every backend unless an entry keyed by the ID itself exists, and on Vertex and Bedrock `resolve_alias()` expands an unmapped shipped ID to that tier's candidate (`claude-sonnet-5-6` becomes the Vertex `sonnet` candidate), and `resolve_bare_tier_for_provider()` treats it as a bare tier on every provider but `claude-code` and `anthropic` (a backend candidate, else `llm.model`). On `openai` or `ollama`, which serve no Claude model, the reviewer replaces any Claude ID with `llm.model` the same way. To run the shipped model itself on Vertex or Bedrock, map the default with a backend-scoped `llm.model_aliases` entry (key `vertex:claude-sonnet-5-6`), override the tier with `llm.tier_candidates`, or pin the backend ID in the field; `sova doctor` warns on one missing from the catalog. Verify availability on Vertex before pinning (404 = not found, 429 = quota-limited). `route_model()` auto-pins bare aliases to `agent.model` as a defense-in-depth backstop, but that is not a substitute for pinning explicitly. See section 2.3 below for the pinning mechanism.

**Discovery is proactive enumeration, not an on-demand probe (#1031, A1-A5, #1039).** `GET /api/models/available?layer=llm|runtime[&refresh=1]` (`sova/settings/model_catalog.py:get_available_models()`) feeds every LLM- and runtime-layer model dropdown (settings page, launch modal), backed by `LLMProvider.list_available_models(*, allow_probe=True)` (`sova/llm/provider.py`), which three of the four concrete providers override to call their real catalog: `AnthropicAPIProvider` (SDK `models.list()`), `ClaudeCodeProvider` (auth-probe plus a probe per curated candidate, since the CLI has no listing endpoint), and `LiteLLMProvider` (fans out to Vertex, Ollama, and an OpenAI-compatible endpoint). Fail-open per the Q2 guarantee: an unauthenticated, misconfigured, or timed-out provider reports `source: "curated"` and is never cached, so the next poll always retries; `layer="runtime"` instead reports an unreachable runtime as `source: "unavailable"` (also uncached) and a reachable one with no catalog as `source: "reachable"` (cached, since `check_available()` already confirmed it). See section 2.9 below for the full design.

**Layer-1 enumeration is a separate axis from layer-2, and an "unavailable" answer expires fast (#1038).** `agent.runtime` carries its own credential, so an Anthropic API key can make layer 2 (`llm.provider`) work while the Claude Code CLI stays unauthenticated, and `codex login` is the reverse. `AgentRuntime.list_available_models()` (`sova/ipc/runtime.py`) is the layer-1 counterpart of `LLMProvider.list_available_models()`: `None` means unavailable, `[]` means reachable with no model IDs of its own; `_RuntimeModelCache` splits its TTL between the two (1800s for a real catalog, 300s for "unavailable", since a mid-session `claude login` must become visible quickly). `get_model_capabilities()` (`sova/llm/provider.py`) composes both layers, each probed independently under its own timeout; the layer-1 catalog itself reaches the UI only via `layer="runtime"`, feeding `roles.developer_runtime_model` and the launch modal's per-run Model select (#1039), applied to tool-using steps via `resolve_runtime_model_pin()`. See section 2.10 below for the full design.

**Alias resolution is backend-aware, not just provider-aware (#1033).** `CLAUDE_CODE_USE_VERTEX`/`CLAUDE_CODE_USE_BEDROCK` silently redirect the CLI to a deployment that rejects a bare tier name and needs a fully-qualified, dialect-specific ID. `sova/llm/backends.py` adds `detect_backend()`, `backend_can_serve()`, and `tier_candidates_for()`; `sova/llm/client.py:resolve_alias()` is the one choke point `select_model()` and `create_provider()` share, falling through to a servable candidate when the resolved one is unservable for the backend detected from the spawned CLI child's actual (scrubbed) environment. `llm.resolve_tier_aliases=false` restores byte-identical passthrough. See section 2.7 below for the full design.

**Fallbacks are per role, and the Settings page shows which model each step runs on (#1463).** `roles.{triage,researcher,developer,reviewer,planner}_fallback_models` (`list[str] | None`) give a role its own fallback chain: `None` uses `agent.fallback_models`, `[]` means none. `ProjectConfig.fallback_models_for(role)` is the one rule, read by both chain walks. The Settings page's Models view (`/settings#models`) is built server side by `model_map_service.build_model_map()`, and writes `llm.routing.<step>` one row at a time. See section 2.13 below for the full design.

**Configured model diagnostics (#923).** `sova doctor` and the dashboard health panel warn when a configured
model ID is absent from a discovered catalog. The fields come from `configured_model_fields()`
(`sova/utils/diagnostics.py`), the same enumeration the openai-only check filters. Fields `llm.provider` serves
(`llm.*`, routing and alias targets, role models, `agent.model`, `agent.fallback_models` and the role fallback lists, oversight, confidence,
review-panel dimension models) are resolved through `resolve_alias()` and then the provider's own `normalize_model_name()` (so a bare tier such
as `sonnet` behind an alias, or with `llm.resolve_tier_aliases = false`, is checked as the ID the provider sends) and
compared with the provider's catalog;
`conflict_resolution.models` is left out, since rebase consensus builds its own provider per entry. Runtime pins
(`roles.developer_runtime_model`, and `codex.model` when Codex is selected) are compared verbatim with the layer-1
catalog, as `resolve_runtime_model_pin()` hands them to the runtime unresolved, but only when a runtime exposes an
independent catalog. No current runtime does: Claude Code declares a curated list, Codex echoes `codex.model`, and
Aider does not override `_probe_models()`, so its models service answer is `reachable` with no model list. Runtime
pins are therefore always listed under "not checked" today (a typo there surfaces only when the run fails); the
comparison path exists for a future runtime that enumerates its own models. Provider discovery reuses the
enumeration cache and capability timeout; runtime discovery reuses the project-scoped models service cache and
timeout. Claude Code provider probes are disabled because they run billable turns. A field no catalog can settle
(curated answer, unavailable or empty catalog, missing backend or Vertex publisher, Claude Code's curated runtime
dialect, Codex's echo of its configured model) gets no row of its own: all of them are listed in one informational
"configured models" row, so a provider that cannot enumerate never produces a warning. A Vertex `@`-pinned snapshot
matches its publisher catalog entry by model name, and an undated Anthropic API ID such as `claude-sonnet-4-5`
matches a catalog entry that adds an 8-digit date suffix (the floating `-0` and `-latest` aliases, such as
`claude-sonnet-4-0`, match the same way after dropping that suffix). An `llm.model_aliases` row checks its target
without a second alias hop, since `resolve_alias()` is a single hop, and `roles.reviewer_model` is checked as the ID
`ReviewerRole` sends (the shared `resolve_bare_tier_for_provider()` rule: a bare tier on a non-Claude provider falls
back to `llm.model`). Discovery errors are isolated per layer and never expose their exception text. Configuration loading remains offline and performs no discovery.

## 1. Executive summary

SOVA's model selection is not one broken thing; it is four disconnected mechanisms plus one
crash path. The verified root causes are:

1. **The unavailability crash.** `ClaudeCodeProvider.invoke()` has a partial-success recovery
   path (parse valid JSON even when the CLI exits 1) but it is gated on *empty stderr*
   ([claude_code.py:58](sova/llm/providers/claude_code.py#L58)). A "model not available"
   warning is written to stderr, which defeats the recovery, falls through to
   [claude_code.py:76-78](sova/llm/providers/claude_code.py#L76-L78), and raises a bare,
   untyped `RuntimeError`. No caller can distinguish "unavailable, try another model" from
   "real failure". (The briefing's claim that SOVA "logs it and moves on" is wrong; it hard
   crashes.)

2. **Task-type routing was wired to nothing** (fixed in PR4). `route_model(..., task_type=...)`
   and `_resolve_task_type_model` both existed, but two facts killed them: `invoke()` only
   loaded config when `model is None` and every step passes `model=ctx.resolved_model`, so the
   task_type branch was never reached; and `invoke_command()` did not accept a `task_type`
   parameter, so the six slash-command steps of the time (develop, simplify, self_review, research,
   address_review, rearrange_commits) could not route at all. Both paths are live now: a
   configured `llm.routing[task_type]` outranks the passed model, and each of the six steps
   carried a `BaseStep.TASK_TYPE` tag it passed via `ctx.routing_task_type()` (`generate_tasks`
   made seven). A third fact had to be fixed with them: every one of those steps except
   `research` passes `cwd=ctx.working_dir`, a linked worktree that holds neither `sova.toml` nor
   the gitignored `.claude/sova.db`, so `_try_load_config()` returned bare defaults and no route
   could ever match. `client.py:_config_root()` now resolves such a directory back to the primary
   checkout. That also restores `agent.fallback_models` and `compression` inside the pipeline,
   which the same lookup had been silently emptying.

   *Resolved by PR7 (#916):* `pr_body` ([create_pr.py:372](sova/core/steps/create_pr.py#L372)),
   `validate` ([validate.py:163](sova/core/steps/validate.py#L163)), `monitor_ci`
   ([monitor_ci.py:430](sova/core/steps/monitor_ci.py#L430)), and `review` (`reviewer.py:494,513`,
   tagged since PR5 but inert until the PR4 resolver flip) now route live. `triage` and
   `extraction` still resolve primarily through `_ROLE_MODEL_FIELDS` (`roles.triage_model`), not
   `llm.routing`, but `roles/triage.py` also carries a `task_type="triage"` tag for the config
   surface. `TASK_TYPE_KEYS` remains advisory and gates nothing at runtime, so an unconsumed key
   still fails silently: config accepts it and nothing reports that it was ignored.

3. **Role hardcoding.** Seven literal model names bypass all config:
   `reviewer.py:471,489` (`"sonnet"`), `panel_review.py:231` (`"sonnet"` default),
   `supervisor/planner.py:36` (`"sonnet"`), `develop.py:96` (`"haiku"` fallback),
   `knowledge/lifecycle.py:340` (`"haiku"`), and `llm_suggestion_service.py`
   (full version strings, via a direct httpx bypass of the abstraction; resolved by #924,
   which replaced both literals with the `"haiku"` tier resolved through `resolve_alias()`). Correction to the
   briefing: `RolesConfig` has `researcher_model` and `triage_model` but **no**
   `reviewer_model` ([models.py:288-297](sova/config/models.py#L288-L297)), so the reviewer
   literally has no config field to read even if we un-hardcode it.

   *Resolved for the first three by PR5 (#914):* `RolesConfig` now carries
   `reviewer_model` (`"sonnet"`, an explicit Sonnet ID since #1381), `developer_model` (`""`), and
   `planner_model` (likewise), registered in `_ROLE_MODEL_FIELDS` under both the task-type key (`"review"`) and the role
   name (`"reviewer"`). The reviewer resolves once per review and reuses the result for every
   diff chunk, every schema retry, and as the panel's `default_model`; the supervisor planner
   resolves in `plan()` and passes the model into `_call_llm`. The `task_type="review"` tags
   added at the reviewer's two `invoke` sites were inert until PR4 flipped the resolver
   precedence (see 2.2); they route live now.
   `developer_model` defaults to empty on purpose: role config is consulted *before* complexity
   routing, so a non-empty default would silently pin every developer run to one model. The two
   `"haiku"` literals and the suggestion service remain, by design, for PR6 and a later PR.

4. **Fallback is split across three layers that do not cooperate.** The Claude CLI's own
   `--fallback-model` (fast, Anthropic-only, opaque to SOVA), `WorkflowEngine._advance_fallback`
   ([workflow.py:340-358](sova/core/workflow.py#L340-L358)), and per-site
   `fallback_model=ctx.get_cli_fallback_model()` passing that only 7 of 14 step sites actually
   do. Steps that create PRs, validate, monitor CI, generate tasks, and write specs get no
   intra-session model fallback at all.

5. **No availability detection and no vendor-neutral config.** `check_available()` returns a
   binary `tuple[bool, str]` ([provider.py:178](sova/llm/provider.py#L178)); nothing can ask
   "which models exist?". `agent.model="opus"` is an Anthropic-only alias with no mapping layer,
   which is what blocks OpenAI/Ollama migration.

The recommended solution is the **minimal-change spine** (design 1) corrected by the two
adversarial critiques, with the provider-agnostic end-state (design 2) reached incrementally in
a later phase. We do **not** adopt the largest design wholesale (startup probing and per-request
provider caches that cannot reach pipeline subprocesses), and we drop load-time Pydantic
model-name validation (infeasible on the hot config path).

The single most important architectural rule that emerged from the critique: **fallback must
have exactly one owner, land in one atomic flag-gated PR, and walk its chain under one shared
deadline derived from the WorkflowEngine step timeout** (otherwise the outer
`asyncio.timeout` guillotines the second attempt and turns a recoverable failure into a hard
timeout, because the complexity multiplier is 1.0 for TRIVIAL/SIMPLE/MODERATE, so the outer
step budget equals a single inner attempt's budget:
[workflow.py:618-627](sova/core/workflow.py#L618-L627)).

---

## 2. Verified current-state map

### 2.1 The abstraction

- `LLMProvider` ABC ([provider.py](sova/llm/provider.py)): 3 abstract methods (`invoke`,
  `invoke_streaming`, `check_available`) plus concrete template-method defaults
  (`invoke_command`, `invoke_batch`, `normalize_model_name`). `create_provider` factory
  dispatches `claude-code` / `litellm` / `hybrid` / `anthropic` as base branches; `openai` /
  `ollama` / `vertex` alias into the `litellm` branch (see section 4).
- Global singleton via `get_provider()` / `set_provider()` / `reload_provider()`
  ([client.py](sova/llm/client.py)). Created once at CLI startup (`_init_llm_provider`) and
  dashboard startup (`create_app`).
- `normalize_model_name` is **not in the invoke hot path**: only `anthropic_api.py` calls it.
  `ClaudeCodeProvider` and `LiteLLMProvider` never do, and `client.py` never does. Therefore
  provider-owned alias resolution is effectively dead today, and any design that "resolves
  aliases via normalize_model_name" is a no-op. Alias resolution must be an explicit
  client-side step.

### 2.2 The four selection mechanisms

| Mechanism | Location | State | Applies pinning? |
|---|---|---|---|
| Complexity routing | [routing.py:26-32,97-127](sova/llm/routing.py#L97-L127) | works | yes |
| Config override (`llm.routing[tier]`) | [routing.py:120-124](sova/llm/routing.py#L120-L124) | works | yes |
| Task-type routing (`llm.routing[task_type]`) | [routing.py:130-148](sova/llm/routing.py#L130-L148), [client.py:_resolve_task_type_model](sova/llm/client.py) | works (PR4); PR7 extends the `BaseStep.TASK_TYPE` tag from the original seven steps to every remaining pipeline call site, all live immediately since the PR4 resolver already outranks an explicit model | yes (PR4) |
| Role config (`researcher_model`, `triage_model`) | [client.py:691-695](sova/llm/client.py#L691-L695) | works for those two roles | via `route_model` |

Correction to the briefing: task-type routing was *not* entirely dead code even before PR4.
`harden.py:116`, `batch_service.py:335`, and `planner.py:133` already passed `task_type`; it was
dead only in the pipeline steps, which all pass an explicit `model=`.

PR7 extends the `BaseStep.TASK_TYPE` tagging begun by the original seven steps
(`address_review`, `develop`, `generate_tasks`, `rearrange_commits`, `research`, `self_review`,
`simplify`; the last two are gone since #1737 and `generate_tasks` since #1839, and a stored route for any of
them is ignored with a warning)
to every remaining pipeline `invoke()`/`invoke_command()` call site: `validate`,
`monitor_ci`, `spec`, `pr_body` (`create_pr.py`), `rebase`, `develop_fix`, and `triage`.
`address_external_findings.py` reuses the `address_review` key rather than getting one of its
own: both steps address reviewer findings against an open PR, and a second key would split one
routing decision across two config entries. The implementation-notes call in `develop.py` is
tagged `extraction` for the same reason: PR6 (#915) already routes it through
`resolve_extraction_model`, so a second key would split one routing decision across two config
entries. `invoke_command()` also gains the `task_type` parameter so the six slash-command steps
route too. Because PR4 already landed, every one of these tags is live selection immediately
rather than a future hook. Two call sites are deliberately left untagged and documented as such
in place: `cli/commands/pr.py` (dynamic user-invoked CLI command) and `mcp/tools.py`
(caller-supplied arbitrary command). Both inherit `config.agent.model` and client-level fallback
without task-type routing.

One known gap remains outside the pipeline: `core/review/panel.py` tags each dimension with a
dynamic `review_{dimension}` key built from user-configurable `panel_config.dimensions`, so those
keys cannot be enumerated in `TASK_TYPE_KEYS`. A consumer that validates config keys against that
frozenset would reject them; resolving this needs prefix-aware matching, tracked separately. Its
static aggregate key, `review_panel`, is enumerated like any other fixed tag.

### 2.3 The pinning trap (critical)

Pinning exists precisely to stop the CLI resolving `"opus"` to a newer version the deployment
does not have ([routing.py:81-89](sova/llm/routing.py#L81-L89)). The task-type branch used to
return its override **without** `_apply_pin`, whereas the complexity branches pinned
([routing.py:119,122](sova/llm/routing.py#L119-L122)), so "just wire up task-type routing" would
have reintroduced the exact unavailable-version bug this whole effort exists to fix. **The
task-type path must also pin**, and as of PR4 both task-type paths do, through one shared
`routing.py:route_task_type()` that `route_model` and `client.py:_resolve_task_type_model` both
call. It pins against `agent.model` (the same source
[assess.py:48-60](sova/core/steps/assess.py#L48-L60) already feeds `route_model`).

Pinning is family-scoped by design, which has two consequences worth stating: a route to `haiku`
under an opus-pinned `agent.model` is intentionally *not* pinned, and a route to a non-family
model (`ollama/*`) is returned verbatim, so local-model offloading is never overridden by the
pin.

### 2.4 What `ctx.resolved_model` actually is

`AssessStep` sets it via `resolve_model(role, roles, complexity, llm_config, agent_model)`
([assess.py:48-60](sova/core/steps/assess.py#L48-L60)), which returns the role config first,
else the complexity route with pinning; `agent.model` is only the last-resort fallback
(line 59). So a MODERATE issue runs on `sonnet`, a COMPLEX issue on the pinned opus, a TRIVIAL
issue on `haiku`. The tier is `sova.core.issue_tier.resolve_issue_tier()`'s: the spec's rating, else research's, else the keyword heuristic's (docs/architecture-deep-dive.md). A `llm.routing.develop` route outranks it for the develop step, so size routing reaches develop only while that route is unset. Correction to the briefing and to designs 1 and 3: the backward-compat
invariant is **not** "opus everywhere". Any defaults-parity test must assert the correct model
**per complexity tier**, or it will mask a real routing regression.

Known gap opened by PR4: `ctx.resolved_model` is what `WorkflowEngine._update_step_execution`
writes into `CostRecord.model` and `CostRecord.model_selection_reason`
([workflow.py:862-865](sova/core/workflow.py#L862-L865)), but a task-type route is resolved
inside `client.py` and never travels back up to the context. So a step whose model came from
`llm.routing[task_type]` has its cost filed under the complexity-routed model instead of the
one that actually ran, and the `/costs` per-model breakdown is wrong for exactly those steps.
The dollar totals stay correct (they come from the provider result); only the attribution is
off. Inert under the default empty `llm.routing`. Closing it means carrying the winning model
back on `StepResult`, which is a cross-cutting change to every step and is deliberately not
part of PR4.

### 2.5 Invocation inventory (32 sites)

22 direct `invoke()` and 10 `invoke_command()` sites across `roles/`, `core/steps/`,
`supervisor/`, `dashboard/services/`, `git/`, `knowledge/`, `cli/commands/`, `mcp/`. One
deliberately bypasses the client abstraction: `git/rebase.py:146` (multi-model consensus
fan-out). The
batch path (`triage.py` -> `invoke_batch` -> `anthropic_batch.py`) used to send bare aliases to
an API that needs full model IDs; `invoke_batch()` now resolves `task_type` routing and expands
aliases via `models.py:resolve_model_alias()` before either backend is reached.

### 2.6 Cost and budget coupling

The rate card is Anthropic-only and returns `Decimal("0")` for unknown models
([models.py:78-119](sova/config/models.py#L78-L119)); the per-issue budget guard reads the
recorded cost. `--max-budget-usd` is a claude-code CLI-only per-run cap. Consequence: the
moment a non-Anthropic or unknown model runs, cost is recorded as `$0`, the dollar-budget
runaway guard goes blind, and switching off claude-code loses the per-run cap entirely. A
wall-clock / step-count runaway guard must exist **before** any non-Anthropic provider is
enabled.

Three tables in `sova/llm/models.py` name the current Anthropic models and must be edited
together when a release ships: `_ALIAS_TO_CURRENT_MODEL` (the six bare names; its `smart`/`fast`/
`cheap` targets also fix `model_tier_for_id()`), `CURATED_MODELS` (the enumeration fallback), and
`_ANTHROPIC_RATE_CARD`. The same change moves `DEFAULT_OPUS_MODEL` and `DEFAULT_SONNET_MODEL`
(`sova/config/models.py`) and adds the new IDs to `_SHIPPED_DEFAULT_TIERS` (`sova/llm/backends.py`),
which keeps the earlier ones. A model that leaves the first two keeps its rate card entry so recorded
runs still price. `_lookup_rates()` takes the exact ID, else the ID with one trailing snapshot date
(`-YYYYMMDD` or `@YYYYMMDD`) stripped, so a dated snapshot falls back to its family. Nothing else
falls back: a release whose ID merely extends an older one (`claude-opus-5-5` vs `claude-opus-5`,
`claude-opus-4-6` vs `claude-opus-4`) must be given its own entry in the same change that adds it,
and until it has one it reports `CostSource.UNKNOWN` and costs `$0` instead of inheriting the older
model's rate. The same holds for an alias spelling such as `claude-sonnet-4-5` or `claude-opus-4-0`:
each is its own key. The oversight analysis default follows the `cheap` alias, so it needs no edit.
Each entry carries its own cache-read multiplier (0.1 of the input rate by default, 0.05 for
Opus 5.5, Opus 5.6 and Sonnet 5.6, 0.025 for Fable 5.1), and Haiku 5.5 bills a second input/output pair
once the whole prompt (`input_tokens + cache_read_tokens + cache_creation_tokens`) exceeds
100K tokens. `compute_anthropic_cost()` bills `input_tokens` in full, as the Messages API reports
it: that field already excludes cached tokens. It used to subtract the cache counts from it a
second time, which under-billed every cached call, so a `CostRecord` written before this change is
lower than the same call priced now; history is not recomputed. The Vertex and Bedrock tier
candidates in `sova/llm/backends.py` are a separate table that is not updated by a release here.

### 2.7 Backend-aware alias resolution (#1033)

`LLMConfig.model_aliases` (Q3) resolves a generic tier name to a native ID, but the native ID a
deployment needs depends on which model-ID *dialect* the active endpoint actually speaks, not
only on `llm.provider`: the Claude CLI's own `CLAUDE_CODE_USE_VERTEX`/`CLAUDE_CODE_USE_BEDROCK`
env vars silently redirect `provider="claude-code"` to Vertex/Bedrock, which reject a bare tier
name and require a fully-qualified, dialect-specific ID. `sova/llm/backends.py` is a leaf module
(no intra-`sova` imports at runtime) adding this layer:

- `detect_backend(cfg: LLMConfig, env: Mapping[str, str] | None = None) -> Backend` maps
  `llm.provider` plus those two env vars to one of `firstparty` / `vertex` / `bedrock` /
  `litellm` (the permissive catch-all and fail-open default for an unrecognized provider).
  Reads `env` if given, else `os.environ` at call time (never cached). `sova/llm/client.py:
  resolve_alias()` is the one caller that must pass an explicit `env`: it runs in the *parent*
  process (dashboard/server/CLI), not inside the spawned Claude CLI child whose model it is
  resolving, and that child's environment is scrubbed by `scrub_agent_env()` (stripping
  `CLAUDE_CODE_USE_VERTEX`/`CLAUDE_CODE_USE_BEDROCK` unless `agent.env_passthrough` opts them
  back in). Reading the parent's raw, unscrubbed `os.environ` there could detect `vertex` from a
  routing var that happens to be set in the parent's environment but is never forwarded to the
  child, resolve an `@`-pinned Vertex ID, and hand it to a child that actually runs `firstparty`
  once scrubbed, where that ID is not servable (CodeRabbit, PR #1106). `resolve_alias()` therefore
  builds the same scrubbed environment `scrub_agent_env(passthrough=configured_passthrough())`
  would produce for the real spawn, but only when `cfg.provider == "claude-code"` and
  `routing_env_vars_present()` (a raw-`os.environ` pre-check with no config load) finds either var
  set, so the `agent.env_passthrough` config load behind `configured_passthrough()` is skipped
  for the common case where neither var is set at all.
- `backend_can_serve(backend, model_id) -> bool` is fail-open except for three known-wrong
  combinations: a bare tier name on vertex/bedrock, an `@`-pinned Vertex snapshot ID on
  firstparty, and a Bedrock-dialect ID (`anthropic.*`/`us.anthropic.*`) anywhere but bedrock.
- `tier_candidates_for(backend, tier, overrides)` returns the ordered, backend-servable candidate
  list for vertex/bedrock (built-in table, or `llm.tier_candidates` override, JSON-array- or
  comma-separated). The built-in table's entries are bare, unprefixed IDs (e.g.
  `claude-opus-4-6@20260401`), correct for the claude-code CLI's own env-based Vertex/Bedrock
  routing. firstparty has no candidate table here: `sova/llm/client.py:resolve_alias()`
  resolves a firstParty tier name through `sova.llm.models.resolve_model_alias()` instead (the
  same subscription-valid mapping the cost model and `normalize_model_name` already use), so SOVA
  resolves it itself rather than leaving a bare `"opus"`/`"sonnet"` for the Claude CLI to resolve;
  issue #619 is exactly a CLI-side alias-resolution change silently retargeting a config nobody
  edited. When `cfg.provider == "vertex"` the resolved candidate instead reaches
  `LiteLLMProvider`, which forwards the model ID to litellm unchanged; litellm's Vertex AI dialect
  requires the `vertex_ai/` prefix (`_VENDOR_MODEL_EXAMPLES` in `sova/config/models.py`), so
  `resolve_alias()` prefixes the resolved candidate in that case only (CodeRabbit, PR #1106):
  never for `Backend.VERTEX` generally, since that also covers the CLI's own bare-ID routing.
- `tier_for_known_candidate(model_id)` reverse-looks-up a known pinned candidate ID to its tier,
  so a pinned ID reached *directly* (not via a tier alias, e.g. `agent.model` set to a Vertex
  snapshot ID) whose backend has since drifted is corrected the same way a bare tier name is.

`resolve_alias()`'s lookup order is unchanged at the top: `"{backend}:{model}"` in
`model_aliases`, then the bare `model` key, then *model* itself, still a single hop. The
backend-aware correction (gated by `llm.resolve_tier_aliases`, default on; `false` restores
byte-identical passthrough) applies only when the resolved value is a known-unservable tier name
or pinned ID for the detected backend; an explicit, already-servable override always wins and is
never second-guessed. `create_provider()` (`sova/llm/provider.py`) and `select_model()` share this
one function, so `llm.model`/`llm.fallback_model`/the primary `model=`/`agent.fallback_models`
chain are all backend-aware the same way. The `llm.model_alias` log line's `reason` field
(`explicit` / `backend_scoped` / `tier_candidate`; `passthrough` is never actually logged, since
an unchanged resolution is not logged at all) names which path fired.

Vertex/Bedrock-pinned candidate IDs in `sova/llm/backends.py` are a best-effort table, not
verified against a live deployment at the time of writing (PR9): per the pinning-verification
rule in `.claude/rules/architecture.md`, confirm availability (404 vs 429) before relying on them
in production, and update the table if they have drifted.

### 2.8 Per-run internal LLM model override (#1036)

The dashboard's launch modal offers an "Internal LLM model (this run only)" select, populated from
`GET /api/models/available?layer=llm` and defaulting to "no override" (a suggested model is never
pre-selected). It is the R13 mitigation: the choice crosses the `spawn_direct()` boundary as the
`SOVA_LLM_MODEL_OVERRIDE` env var, set only in that run's `extra_env` (layered after the spawn
scrub), never in the dashboard process, `sova.toml`, or the settings DB. Inside the `sova run`
child, `_invoke_with_fallback()` reads it via `run_model_override()`, alias-resolves it, and
prepends it to the candidate chain, so a fallback-eligible failure still walks the configured
primary and `agent.fallback_models`, and `LLMResult.model` reports whichever model actually ran.
The AgentRuntime walk in `sova.core.agent_dispatch` does not see it: that path uses the coding
agent's own model namespace (the runtime model picker is #1039).

Only `researcher`, `developer`, `planner` and `reviewer` (the direct-spawn roles,
`sova.runs.lifecycle.LLM_MODEL_OVERRIDE_ROLES`) can honor it. The modal disables the control for any
other role, `POST /api/agents/start` rejects such a request with 400, and also rejects with 400 an
ID the current `layer="llm"` discovery no longer offers (503 when discovery itself fails, or when it
answers with `source: "curated"`, which is `sova.settings.model_catalog`'s Anthropic-only static fallback rather
than the provider's real catalog and so validates nothing), so a stale page or a scripted call can
never launch with an ignored or invalid override.

### 2.9 Model discovery and enumeration (#1031, A1-A5)

Section 3 Q1 originally specified `list_models() -> list[ModelInfo]`, default `[]` meaning
"cannot enumerate". That design was superseded once A1-A5 landed: discovery is **proactive
enumeration**, not an unimplemented stub, and three of the four real providers genuinely list
their catalog rather than returning empty.

- `LLMProvider.list_available_models(*, allow_probe=True) -> list[ModelInfo]`
  (`sova/llm/provider.py`) is the shipped primitive (renamed and widened from the Q1 sketch).
  The base concrete default returns the curated static list; three of the four concrete providers
  override it (`BatchProvider`, `sova/llm/providers/anthropic_batch.py`, used by `invoke_batch()`
  for triage, keeps the curated default):
  - `AnthropicAPIProvider` (`sova/llm/providers/anthropic_api.py`) calls the SDK's
    `client.models.list()` (Anthropic `/v1/models`), falling back to curated on a missing SDK,
    missing key, or any exception.
  - `ClaudeCodeProvider` (`sova/llm/providers/claude_code.py`) has no listing endpoint to
    call: there is no `/v1/models`-equivalent for the CLI, so it probes auth once and then probes
    each curated candidate with a minimal `claude -p` turn, caching each outcome individually.
  - `LiteLLMProvider` (`sova/llm/litellm_provider.py`) fans out via `_enumerate_all_backends`
    to `_enumerate_vertex()` (the Vertex `publishers.models.list` catalog, gated on
    `ANTHROPIC_VERTEX_PROJECT_ID`), `_enumerate_ollama()` (`GET /api/tags`), and
    `_enumerate_openai_compatible()`, run concurrently and merged; a source that isn't configured
    returns `None` (not `[]`) so "not configured" and "configured but produced nothing" (an
    outage) are distinguishable and only the latter skips caching (`cached_enumeration()`, Q2).
  - `_enumerate_vertex()` additionally filters the `openai` publisher to the `OPENAI_OSS` model
    family only (`litellm_provider.py:_fetch_vertex_publisher()`, called per publisher from
    `_enumerate_vertex()`): Vertex's `openai` publisher catalog
    lists proprietary GPT/o-series entries that no Vertex credential actually grants access to, so
    reporting them as reachable would be a false positive discovery.
- `GET /api/models/available?layer=llm[&refresh=1]` (`sova/dashboard/routers/models.py`,
  `available_models` handler, `sova/settings/model_catalog.py:get_available_models()`)
  is the one HTTP surface that feeds every LLM-layer dropdown (the launch modal's per-run override
  in 2.8, and the settings UI's grouped `<select>` pattern documented in
  `.claude/rules/architecture.md`). `layer="runtime"` is served as well (#1039) and backs the
  launch modal's separate agent/runtime "Model" select plus the `roles.developer_runtime_model`
  setting; the complexity suggestion endpoint now only supplies the default that select
  preselects for a role that hands the choice straight to `runtime.spawn()`.
  That layer has no cross-runtime curated catalog to fall open to (a model ID's shape is
  specific to one runtime), so instead of borrowing one it reports an unreachable or unknown
  runtime as an empty list with `source: "unavailable"`, and a reachable runtime with no
  catalog of its own as `source: "reachable"`. Every reachable answer, an empty `"reachable"`
  one included, is cached for the full TTL: a runtime reaches that point having passed
  `check_available()`, so even an empty catalog is a confirmed answer rather than an outage.
  `"unavailable"` is not cached (the same
  retry-soon contract the LLM layer's curated fallback gets), nor is it absorbed by
  `AgentRuntime`'s own per-instance cache, since this path builds a project-scoped runtime per
  call rather than reusing the `get_runtime()` singleton; a `claude login` therefore shows up on
  the next request. Runtime-layer payloads also carry `honours_model_override`, mirrored from
  the runtime class, which the launch modal's Model select gates its visibility on. The settings
  page hides `roles.developer_runtime_model` from a mirrored `_NO_MODEL_CHOICE_RUNTIMES` set
  instead (row visibility must be settled before it measures group heights), pinned to the same
  class property by `tests/test_settings_template.py`.
- Just-in-time, fail-open, and cached at two independent layers, matching the Q2 guarantee this
  primitive is built on: each provider's own `cached_enumeration()` (`sova/llm/client.py`, 1800s
  TTL) dedupes repeated probes/API calls across every caller, and `sova/settings/model_catalog.py` adds a
  10-minute per-project cache on top (`_MODELS_CACHE_TTL`) so a polling dropdown never re-runs
  `load_config()` and `create_provider()` per poll, plus a 60s rate limit on `?refresh=1`
  (`_REFRESH_MIN_INTERVAL`), a 45s enumeration timeout (`_ENUMERATION_TIMEOUT_SECONDS`), and a
  single-flight lock per project. A result is cached at this layer only when it has at least one
  model and a `source` other than `"curated"`: `"curated"` is the fail-open fallback for an
  unauthenticated, misconfigured, or timed-out provider, not a real catalog, so it is never pinned
  for the full TTL (the next poll always retries).
- Discovery and backend-aware resolution (2.7) are related but not unified at the servability
  layer: discovery never consults `backend_can_serve()` or `tier_candidates_for()` (the `openai`
  publisher's `OPENAI_OSS`-only filter lives entirely in `litellm_provider.py`, independent of
  those two functions). Discovery's only use of `sova/llm/backends.py` is `detect_backend()`,
  which `sova/settings/model_catalog.py` calls to build the reported `provider_identity`
  (`f"{cfg.llm.provider}:{detect_backend(cfg.llm)}"`), used only in the response payload and in
  this module's log fields; the enumeration caches are keyed independently (project dir alone in
  `sova/settings/model_catalog.py`, and one layer down in `cached_enumeration()` by each provider's own
  enumeration identity: `LiteLLMProvider._enumeration_identity()`,
  `_anthropic_api_enumeration_identity(key)`, or `_claude_code_enumeration_identity(auth)`, which
  `litellm_provider.py` notes "may differ from `client.provider_identity()`", the separate
  per-model availability/probe cache key), so a `detect_backend()` change alters what discovery
  reports, not what it caches under.

### 2.10 Layer-1 (agent-runtime) enumeration and the per-layer capability view (#1038)

2.9 covers layer 2 (`llm.provider`, the text-only LLM). The coding-agent runtime
(`agent.runtime`) is an independent axis with its own credential: an Anthropic API key makes
layer 2 work while leaving the Claude Code CLI unauthenticated, and `codex login` is the reverse.
A dropdown fed only by 2.9 would therefore offer models the active runtime cannot drive.

- `AgentRuntime.list_available_models() -> list[str] | None` (`sova/ipc/runtime.py`) is the
  layer-1 counterpart. `None` is the "unavailable" sentinel (CLI missing, unauthenticated, or a
  failed probe), kept distinct from `[]` (reachable, but no model IDs of its own to report),
  mirroring `_enumerate_vertex()`'s `None`/`[]` distinction in 2.9. Subclasses override
  `_probe_models()`, never `list_available_models()`: the base method applies the
  `check_available()` gate once for every runtime (so no subclass can forget the "CLI missing
  means `None`" half of the contract), absorbs any exception from that gate or from the override
  into `None` (so the "never raises" half holds even for an out-of-tree runtime, and even though
  `check_available()` itself makes no such promise), and owns the cache.
  - `ClaudeCodeRuntime` reports `CURATED_MODELS`' IDs: the CLI runs whatever Anthropic model it
    is handed, so its reachable set is the one SOVA already curates, and re-probing per candidate
    here would duplicate `ClaudeCodeProvider`'s layer-2 pass.
  - `CodexRuntime` reports `[codex.model]`, or `[]` when that is empty. The Codex CLI has no
    listing endpoint and `honours_model_override` is False, so an authenticated Codex runtime
    drives exactly one model; an empty `codex.model` means "the CLI's own configured default",
    which SOVA cannot name.
  - `AiderRuntime` keeps the ABC default: `[]` once its CLI is installed, `None` when it is not.
    Its `--model` is an arbitrary litellm-style string and the CLI has no discovery endpoint, so
    there is nothing to enumerate. Reporting the configured layer-2 provider's catalog instead
    would fuse the two axes this view exists to separate: the same list would appear under both
    `layer1` and `layer2`, and a layer-2 credential failure would report layer 1 unavailable
    while the Aider CLI is installed and usable. The empty answer here is deliberate, not an
    oversight to "fix" for consistency with the `LLMProvider` ABC default (which does return a
    curated Anthropic list, a family Aider is never pinned to).
- Caching is per runtime instance (`_RuntimeModelCache`), not a module-level identity map: every
  concrete runtime is already a process-wide singleton via `get_runtime()`, so caching on `self`
  is equivalent to keying a shared cache by runtime identity without a second global registry. It
  mirrors `cached_enumeration()`'s check / lock / re-check / compute / store sequence and its
  split TTLs: a real catalog keeps `_RUNTIME_MODEL_CACHE_TTL` (1800s, matching
  `_ENUMERATION_TTL_SECONDS`), while an "unavailable" answer keeps only
  `_RUNTIME_MODEL_UNAVAILABLE_TTL` (300s, matching `_UNAVAILABLE_TTL_SECONDS`). Pinning the
  negative for the full positive TTL would be the one thing `cached_enumeration()` explicitly
  refuses to do, and it is worse here: this cache has no `clear_enumeration()` equivalent, so a
  `claude login` or a CLI install done mid-session would be invisible for half an hour.
- The probe never runs on the spawn hot path. `spawn()` does not touch enumeration for any
  runtime (pinned by `tests/test_ipc.py::TestNoModelProbeOnSpawnHotPath`, which patches
  `_probe_models()` to raise rather than merely counting calls), so an agent launch pays no probe
  latency and gains no hang surface.
- `get_model_capabilities()` (`sova/llm/provider.py`) composes the two layers into
  `{"layer1": [...] | "unavailable", "layer2": [...] | "unavailable"}` for whatever
  `get_runtime()`/`get_provider()` currently point at (both kept in sync with config by
  `reload_runtime()`/`reload_provider()`, so no credential or config argument is threaded
  through). Each layer is probed under its own `try`/`except` and its own
  `CAPABILITY_PROBE_TIMEOUT` (45s, the same figure as `sova.settings.model_catalog`'s
  `_ENUMERATION_TIMEOUT_SECONDS`, duplicated rather than imported because `sova.llm` must not
  depend on `sova.dashboard`), so a provider that raises on a misconfigured deployment, or a CLI
  probe that hangs, degrades that one layer while the other still reports its real catalog.
  Neither layer's enumeration has an internal timeout, which is why this view supplies one. The
  two run concurrently (`asyncio.gather`), so the worst case is one timeout, not two in series.
- No UI consumes `get_model_capabilities()` itself. The layer-1 catalog reaches the UI through
  `layer="runtime"` (2.9) instead, which feeds the `roles.developer_runtime_model` setting and
  the launch modal's per-run Model select (#1039).
- A runtime-model pin is per role, and it reaches the pipeline (#1039). `RolesConfig` carries
  `roles.<role>_runtime_model`, read through `RolesConfig.runtime_model_for(role)`; only
  `developer_runtime_model` exists, because the developer role is the only one with steps that
  reach the coding-agent runtime (every `requires_tools = True` step runs under it), so a
  reviewer, researcher, planner or triage field would silently do nothing. A role that gains such
  steps adds its field to `RolesConfig` and to `_RUNTIME_MODEL_FIELDS`.
  `resolve_runtime_model_pin()` (`sova/ipc/runtime.py`) decides the pin: the per-run
  `SOVA_RUNTIME_MODEL_OVERRIDE` (the launch modal's choice, set by `start_agent()` only in the
  `sova run` child's env, never persisted) beats `roles.<role>_runtime_model`, and neither applies
  to a runtime whose `honours_model_override` is False (Codex). `agent_dispatch` applies it in
  both `dispatch_command()` and `dispatch_prompt()` after `prepare_invocation()`, so for a
  tool-using step it replaces the routed model (`llm.routing[task_type]`, role or complexity
  routing) as the primary; `agent.fallback_models` still applies after it, and text-only calls
  (implementation notes, PR text, research) keep their routing untouched. The pin is read from
  `prepare_invocation()`'s fresh config load, so a change saved mid-run applies from the next
  step. `ctx.resolved_model` is deliberately left alone (later text-only steps read it); the
  pinned result is instead tagged with `runtime_name`, so its spend lands in the step's runtime
  `CostRecord` labelled with the model that ran, the same mechanism the Codex branch uses
  (issue #1128). The launch modal mirrors `RUNTIME_MODEL_PIN_ROLES`: a developer launch offers
  the select defaulting to "no override" (never the complexity suggestion, since a pin overrides
  per-step routing), the other direct-spawn roles get no select, and the dashboard's own
  `runtime.spawn()` paths (`start_command()`, non-direct roles) keep reading `agent.model` through
  `_resolve_config_model()`. `POST /api/agents/start` accepts a bare alias in `model` as before
  and checks any other value against a fresh `layer="runtime"` discovery, mirroring the
  `llm_model_override` check: 400 for an ID outside the catalog or a runtime without model
  choice, 503 when the catalog is unavailable or the fetch fails. That check only runs for a
  role in `RUNTIME_MODEL_PIN_ROLES` or a role outside `LLM_MODEL_OVERRIDE_ROLES` (a non-direct-spawn
  role, whose `model` reaches `runtime.spawn()` directly): a direct-spawn role with no pin field
  (`reviewer`, `researcher`, `planner`) always ignores `model` with a warning, so validating it
  there would 400 or 503 a request for a value the server was never going to use. A bare tier alias
  (`sova.llm.backends.TIER_NAMES`) is never forwarded as a pin: the pin is applied after
  `prepare_invocation()`'s `resolve_alias()`, so an alias would skip the backend-aware correction
  and be unservable on Vertex and Bedrock; a developer start with an alias keeps ignoring it with
  a warning. Both pin sources (config field and per-run env) are gated on the one
  `RUNTIME_MODEL_PIN_ROLES` set in `sova/config/models.py`.

### 2.11 Role/step model evaluation harness (#1129)

Choosing a model per role and step is a measurement problem, not a reading-the-price-list problem,
so the comparison figure is **cost per accepted result**, not token price: a cheap model that is
rejected and escalated twice costs more per shipped output than a pricier one accepted first time.
The harness that produces those numbers lives under `tests/evaluation/`:

- `fixtures.py`: `FIXTURES`, one or more fixtures per workload named in issue #1129 (triage,
  planning, research, spec drafting, development, review, validation and CI fixes,
  PR-body drafting, and oversight (the #1129 extraction workload has had no fixture since the
  `extract_memory` step was removed); ten fixtures total, since the researcher role contributes both
  a `research` and a `spec` fixture and `validate`/`monitor_ci` each get their own). Each carries
  the prompt and the `accept_marker` that decides
  pass or fail, plus (for most fixtures) `required_content`, substrings a genuinely correct answer
  must contain, not merely a correctly-formatted one (e.g. `review`'s diff has a real
  `ZeroDivisionError` the response must name). Five fixtures use a custom `accept` override instead
  of `required_content`. `planner` sends the role's real prompt for four issues and accepts only a plan that
  `sova/roles/plan.py` would store without a correction. The other four avoid a prompt-echo false accept: `research` and `triage`
  word-boundary/negative-match the classification instead of a plain substring (their prompts hand
  the model the exact value, "45", or list "bug, feature, or task" outright, so a naive substring
  check also accepts a restated prompt, or "450"), `develop` counts `assert` occurrences since
  "three test cases" has no fixed string to check for, and `monitor_ci` requires a conditional guard
  on the zero case because its prompt's CI log already contains both "ZeroDivisionError" and
  "division by zero". `validate`'s prompt deliberately withholds the
  diagnosis term (`StopIteration`) it requires in the answer, for the same reason. One fixture
  (`oversight/analysis`) stays heading-only: its prompt has no
  single correct answer to verify against, so that row's `cost_per_accepted_result()` reflects
  format compliance, not answer quality, and should be read that way when comparing candidates. The
  `role`/`step` pair is the pipeline's own naming, so a result maps straight back to the
  `roles.*_model` / `agent.model` setting it stands in for; `oversight` is the one exception, a
  background daemon configured by `oversight.analysis_model` rather than a pipeline role. `validate`
  and `monitor_ci` have separate fixtures as of #780, since a default worth adopting for
  `llm.routing["monitor_ci"]` needs its own measured cost per accepted fix rather than borrowing
  `validate`'s.
- `harness.py`: provider-independent attempt recording and aggregation. `run_fixture()` times one
  call and records tokens, cost, acceptance, the served model snapshot (`LLMResult.model`, which
  litellm routinely resolves away from the requested alias) and the verbatim response text, so a
  merged results file can say which concrete model produced a number and a false accept/reject can
  be spot-checked without re-paying for the whole matrix. `run_fixture_with_escalation()` retries a
  rejected attempt once on an escalation model and tags it `escalated_from_model`, keeping the
  escalation's spend attributed to the role/step that triggered it rather than to a synthetic
  escalation row; an escalation call's own provider exception is caught inside this function and
  recorded as a synthetic failed attempt (tagged with the escalation model id), so it can never
  discard the primary attempt that already succeeded and was already billed.
  `cost_per_accepted_result()` returns `None` rather than `0` when nothing was accepted, since a
  zero would read as "this model is free". `combined_cost_source()` folds each attempt's
  `LLMResult.cost_source` with `combine_cost_sources()`, so a total built from a subscription-backed
  or unpriced turn reports `subscription`/`unknown` instead of presenting a 0.00 as a priced figure
  (and one with an estimated Codex turn reports `estimated`);
  an attempt carrying `error` is excluded from the fold, since a call that never completed is a known
  zero rather than an unpriced one and must not make an otherwise fully-priced group report
  `unknown`. `run_matrix()` catches a per-call provider exception (a transient 429, a read timeout),
  records it as a failed `EvalAttempt` (`accepted=False`, `error` set) instead of abandoning the rest
  of the already-billed matrix, and re-raises only when every call failed; only a *primary* call
  failure counts toward that, since an escalation failure is already captured by
  `run_fixture_with_escalation` above. A `repeats` parameter (default 1) runs each fixture that many
  times, since LLM acceptance is nondeterministic and a single sample per role/step cannot rank
  candidate models on anything but price. Being provider-free, all of this is unit-tested at zero
  cost in `tests/test_evaluation_harness.py`, which runs in the default suite.
- `test_role_step_matrix.py`: the only part that spends money. Gated three ways, mirroring
  `tests/runtime/test_codex_smoke.py`'s own tool-availability gate: the `evaluation` marker keeps
  it out of `make test-py` (but not CI or `make test-all`, which collect it with no `-m`
  deselection); a `skipif` requiring `SOVA_EVAL_LIVE=1` plus `SOVA_EVAL_MODEL_ID`; and a `skipif`
  on the `litellm` extra (`importlib.util.find_spec`), since every `SOVA_EVAL_PROVIDER` value
  routes through `LiteLLMProvider`. The per-call timeout (`SOVA_EVAL_PER_CALL_TIMEOUT_S`, default
  300s, passed explicitly into `provider.invoke(timeout=...)`) and the overall `pytest.mark.timeout`
  (`SOVA_EVAL_TIMEOUT_S`, default `2 * per_call_timeout * len(FIXTURES) * repeats`) are both scaled
  to the matrix size, so one slow turn fails that fixture rather than the whole billed run being
  killed before its summary prints. `SOVA_EVAL_REPEATS` (default 1) is threaded straight into
  `run_matrix(repeats=...)`: a meaningful cost-per-accepted-result requires more than one sample per
  role/step, since acceptance is nondeterministic. Setting `SOVA_EVAL_OUTPUT` to a file path makes
  every `EvalAttempt` (plus a run id and UTC timestamp) durable as a JSON line, so a killed run's
  already-billed attempts, and several runs across candidate models or repeats, can be merged by
  script rather than copied by hand from terminal output; the per-role/step summary line also lists
  the distinct model ids behind its blended cost figure, so it is never mistaken for one model's
  number.

Run it with `make test-evaluation` after setting `SOVA_EVAL_MODEL_ID` (the candidate),
optionally `SOVA_EVAL_ESCALATION_MODEL_ID` and `SOVA_EVAL_REPEATS` (N re-runs per fixture, needed for
a meaningful cost-per-accepted-result since acceptance is nondeterministic), and the credentials
`SOVA_EVAL_PROVIDER` (default `openai`, requires the `litellm` extra: `pip install "sova[litellm]"`)
and `SOVA_LLM_API_KEY` resolve to. That target passes `-s` deliberately: the run's only output is
printed per attempt as it completes, and pytest's default capture would discard all of it on a
passing test (pytest does still show captured output for a failing or erroring test, so a provider
error partway through is not at risk here).

This change also fixes a real mismatch: `roles.researcher_model` drove `SpecStep` but not
`ResearchStep`, which read `agent.model` directly. `ResearchStep` now reads
`roles.researcher_model` too (`sova/core/steps/research.py`), the same setting `SpecStep` already
used, so both researcher-role steps are governed by one knob. Fixing that required changing
`roles.researcher_model`'s default from `"opus"` to `""` (`sova/config/models.py`): empty now means
"fall through to the operator's pinned `agent.model`", consistent with `developer_model`'s existing
empty-by-design default, rather than every research/spec run being silently pinned to a bare `opus`
alias regardless of what the operator configured for `agent.model`. A deployment that left
`roles.researcher_model` unset therefore sees `SpecStep` (and now `ResearchStep`) move from `opus`
to its pinned `agent.model`; one that set it explicitly is unaffected.

**Deferred (not in this change, tracked as follow-up work against #1129):** provider-aware
role/task model profiles in `sova/config/models.py`, `sova/llm/routing.py`, `sova/ipc/runtime.py`;
load-time config validation rejecting a role/step with no provider-valid candidate; rejection of
reasoning-effort settings on backends that do not support them; per-role/step effective-model
dropdown controls in Settings beyond the metadata description change; and applying the
backend-scoped `"{backend}:{alias}"` key pattern (Design Decision 2 above) to role/step model
routing. A dedicated tracking issue for these five items (opened against, or as a follow-up to,
#1129) should exist before this list is treated as closed; filing it is a tracker/process decision
left to the PR's human reviewer rather than this change.

The harness produces evidence; it does not change any model-routing default beyond making
`roles.researcher_model` default to unset (above). Adopting a mapping, or any deferred item above,
is a separate, explicit config or code change, which is what makes it rollback-able.

### 2.12 Fix-loop task-type routing and escalation (#780)

`ValidateStep` and `MonitorCIStep` are the two steps whose LLM call is a *repair* attempt against a
known-failing tree, so they are the two where a cheap model is worth one try before the dev model.
Both now resolve each attempt through one shared helper, `resolve_fix_attempt_route()`
(`sova/core/steps/base.py`), rather than duplicating the decision:

- **Attempt 1** passes the step's `TASK_TYPE` (`"validate"` / `"monitor_ci"`) through
  `ctx.routing_task_type()`, so a configured `llm.routing[task_type]` route outranks the passed dev
  model exactly as `_resolve_task_type_model()` already specifies, and a model fallback already in
  flight (`fallback_model_index > 0`) still suppresses the route rather than being pinned back to
  the model it is escaping.
- **Every later attempt** passes `task_type=None`. The model argument is the dev model on every
  attempt; dropping the task type is what changes which model runs, because a configured route
  resolves ahead of that argument. One cheap try, then the model the rest of the developer pipeline
  uses.
- **The escalation is recorded step-scoped**, on `ExecutionContext.step_model_selection_reason`,
  which `WorkflowEngine` resets before every step attempt and prefers over the run-wide
  `model_selection_reason` when writing the provider `CostRecord`. `model_selection_reason` itself
  is written once by `AssessStep` and read by every later step's record, so a step writing its own
  reason there would relabel every subsequent step's cost row. The string names the real attempt
  number (`f"task_type:{task_type} fix attempt {attempt - 1} failed, escalated to dev model
  {dev_model}"`, not a hardcoded "1"). The reason is written only when
  `ExecutionContext.routed_spend` is non-empty, i.e. only when attempt 1 is *observed* to have
  actually run a different model, not merely because a route was configured for that task type.
  Config alone is not enough: a route can be configured and still never take effect on attempt 1
  (the default empty `llm.routing`; a fallback already in flight suppressing the route;
  `_ensure_task_type_model_compatible()` already swapping the route back to the dev model because
  the runtime cannot honour it; a role-level runtime pin (`roles.developer_runtime_model`, #1039)
  overriding it; a runtime whose `honours_model_override` is `False`, e.g. Codex; or a route that
  pins back to the same model as `agent.model`), and in every one of those cases claiming an
  escalation happened would be a false cost-analysis record. The evidence for "actually run a
  different model" is the *dispatch layer's own report* (`LLMResult.routed_task_type_model`,
  `sova/llm/models.py`, set by `dispatch_command()`/`dispatch_prompt()` only when a configured
  route survives both checks described below), not an after-the-fact comparison of the reported
  model id against `resolved_model`: that comparison cannot distinguish a route already swapped back
  to the dev model, or one that merely spells it differently, from a route that genuinely ran
  something else (issue #780 review).
- **The routed attempt's spend gets its own `CostRecord`**. The fix loops pass `routed_reason` (from
  `fix_attempt_routed_reason()`, non-`None` only when the `LLMResult` attempt 1 actually dispatched
  carries `routed_task_type_model`, read from the result itself rather than re-derived from
  `ctx.config.llm.routing`'s run-start snapshot, so a mid-run `llm.routing` edit is reflected
  identically to how dispatch itself saw it) to `ctx.add_usage()`, which buckets that result in
  `ExecutionContext.routed_spend` (one `RoutedSpend` per model that ran, keyed by `result.model`,
  falling back to `routed_task_type_model` only when the provider reported no model name at all)
  instead of the step's provider totals. `WorkflowEngine` resets it before every step attempt,
  writes one record per bucket labelled with that model and the escalation reason, and subtracts
  each bucket from the provider record, so a cheap attempt and the dev-model attempt that escalated
  past it are never merged under one model id.

No default route ships. `llm.routing` stays empty, so a deployment that configures nothing keeps
today's behaviour (every attempt on the dev model) and the cost-per-accepted-fix evidence for
choosing a value comes from the `validate` and `monitor_ci` fixtures in 2.11.

On the dispatch side, a role-level runtime pin (`_apply_runtime_model_pin()`, #1039) is resolved
*first*. When `roles.developer_runtime_model` applies, it outranks a task-type route by design
(both run under the `developer` role), so the compatibility check below is skipped entirely, along
with its warning log: a route that was never going to be spawned must not be judged, or logged as
incompatible, against a dispatch it had no bearing on (issue #780 review).

Only when no pin applies does `_ensure_task_type_model_compatible()` (`sova/core/agent_dispatch.py`)
run, stopping a configured route from reaching a runtime that cannot serve it. It returns
`(model_to_dispatch, route_honoured)`, and `route_honoured` is the single source `dispatch_command()`/
`dispatch_prompt()` use to tag the eventual `LLMResult.routed_task_type_model` (see above). The check
is scoped to `_TASK_TYPE_MODEL_COMPATIBILITY_SCOPE` (`{"validate", "monitor_ci"}`, the only task
types with a dev-model escalation path to fall back to): every other tool-using task type
(`develop`, `address_review`, ...) falls through unchanged here and keeps hitting the
pre-existing fail-loud `_sanitize_model_for_runtime()` check inside `_dispatch_to_runtime()`, so a
misrouted model there still raises an actionable `AgentRuntimeUnavailableError` instead of silently
downgrading. Within that scope it fires only when a route exists for the task type, and falls the
dispatch back to the step's dev model, resolved through `client.select_model()` (the same
`llm.model_aliases` / backend-aware chokepoint every other model on this path goes through, not the
raw, possibly-bare-alias argument `dispatch_command()`/`dispatch_prompt()` was called with) and
logged at warning so a misconfiguration is visible, when either the runtime's
`honours_model_override` is False (the route could not change what runs anyway) or the routed
model, *sanitized to the form the spawn will actually receive* (`_sanitize_model_for_runtime()`, so
a `vertex_ai/`-prefixed route is compared with that prefix already stripped, matching what a
`claude-code` runtime is actually handed), shares no id and no model family with the runtime's own
catalog (`task_type_model_compatible()` in `sova/llm/routing.py`). A route the sanitizer itself
rejects (a foreign vendor prefix `agent.runtime="claude-code"` cannot serve under any spelling) is
incompatible by construction, with no catalog lookup needed. `route_honoured` is `True` only when
the route is additionally compatible *and* differs from the dev model: a route in the same family
as `agent.model` collapses to that literal string via `sova.llm.routing.pin_to_configured_model()`'s
pinning, so both attempts would run one model under one spelling, and treating that as "routed"
would split identical spend into two `CostRecord`s (issue #780 review).

Family matching is a substring test, so it also requires the litellm-style `<vendor>/` prefix to
match the catalog entry's own (none for a bare id): `"ollama/sonnet"` shares the `sonnet` family
with every Claude id but names a model the Claude CLI cannot parse. `_MODEL_FAMILIES` covers
`opus`/`sonnet`/`haiku`/`fable`; a model whose family isn't in that list at all falls open to
compatible whenever some catalog entry shares its vendor prefix, rather than incompatible outright,
since an unrecognized family is evidence the list itself is stale, not evidence the model can't run:
a dated, pinned id in a not-yet-catalogued first-party family is exactly the configuration this
doc's own guidance recommends, and judging it incompatible for lack of family recognition was the
silent-downgrade failure mode this check exists to prevent (issue #780 review). That catalog comes
from `AgentRuntime.cached_models()`, which never probes: a warm enumeration entry when one exists,
else the runtime's static `declared_models()` (`ClaudeCodeRuntime` declares `CURATED_MODELS`' ids, a
statement about the dialect `claude --model` parses, not about availability), else `None`, which
fails open. The static declaration is what makes the check work at all inside a `sova run` process,
where nothing ever calls `list_available_models()` (the dashboard's enumeration builds a separate
project-scoped instance) and the per-instance cache is therefore permanently cold.

`MonitorCIStep._try_fix_ci()` accumulates its own fix-loop cost (`total_fix_cost`) across every
attempt and returns it on every exit path, including the two paths that return another helper's
`StepResult` (`_validate_fix()`, `_poll_ci()`) rather than building one directly, mirroring
`ValidateStep`'s long-standing handling: without it, the most common failure exit (attempts
exhausted) reported `cost_usd=0`, and `WorkflowEngine`'s `provider_cost = max(result.cost_usd -
routed.cost_usd, 0)` subtraction floored the dev-model attempt's real spend to `$0` whenever a
routed attempt 1 preceded it (issue #780 review).

### 2.13 Fallbacks per role and the Models view (#1463)

**Fallbacks per role.** `RolesConfig` has `triage_fallback_models`, `researcher_fallback_models`,
`developer_fallback_models`, `reviewer_fallback_models` and `planner_fallback_models`, each
`list[str] | None`. `ProjectConfig.fallback_models_for(role)` returns the role's own list when it is
set (an empty list included, which means no fallbacks) and `agent.fallback_models` otherwise, also for
a role with no field (`custom`) and for no role at all. `"planner"` covers both the supervisor planner
and the Planner role, which share `llm.routing.planner`.

Both chain walks read it. The engine's (`WorkflowEngine._execute_with_retries()`,
`_has_fallback_models()`, `_advance_fallback()`) and the CLI `--fallback-model` hint
(`ExecutionContext.get_cli_fallback_model()`) use `ctx.fallback_chain`, from `ctx.role`. The client's
`_build_candidate_chain()` cannot see a context, and the role reaches it through a context variable:
`running_role(role)` (`sova/llm/client.py`) marks the calls made inside one role's run, and
`current_role()` reads it. The scope is set once where each role runs: `WorkflowEngine.run()` (every
pipeline, with `ctx.role`), and `@runs_as_role(...)` on `TriageRole.assess_task_with_llm()`,
`assess_tasks_batch()` and `_assess_and_enrich()` (the batch and CLI paths call these directly, not
`execute()`), `ReviewerRole.execute()` (panel review included), `PlannerRole.execute()` and
`SupervisorPlanner._call_llm()`. Explicit threading would have touched every LLM call site, the
commit-message and PR-body helpers included, and a forgotten one would fail silently. A role's run is
a synchronous scope, not deferred work (AGENTS.md, "Pass context explicitly into deferred work"): a
task created inside it is that role's work, and anything outside every scope (a `sova harden`, a
dashboard spawn, a scheduler loop) reads `None` and walks `agent.fallback_models`, never another
role's list.

**The Models view.** `/settings#models`, first in Models and agents, shows the default model and
fallbacks, one block per role with its model, its fallbacks and its steps, the writing tasks, the
issue-size models and the oversight and confidence models. Which model a step runs on, and why, comes
from `sova/dashboard/services/model_map_service.py:build_model_map()` (`GET
/api/settings/models/map`), which calls the resolvers the steps call (`route_model()`,
`route_task_type()`, `select_model()`, `resolve_bare_tier_for_provider()`) with each call site's
precedence, recorded per step in its step table:

- A code-editing step (`requires_tools`) runs the developer runtime pin first, when the runtime
  honours a model override, then its route, then the developer model. On a runtime that drops the
  model (Codex) it shows the runtime's own model (`codex.model`, else the runtime's name) with no
  fallbacks, since the runtime ignores both.
- A route (`llm.routing.<step>`) outranks the model the step passes. `validate` and `monitor_ci` use
  it on fix attempt 1 only (section 2.12).
- The developer model is `roles.developer_model`, else the issue-size route, else the built-in tier
  pinned to `agent.model`'s family, and only in a developer-pipeline run: `AssessStep` is the only
  place it is resolved, so an address-review run passes `agent.model`. `rebase` always passes
  `agent.model`.
- `triage` with no triage model, and `harden` with no route, pass no model, which
  means the provider's own default, not `agent.model`.
- `extraction` falls back to the built-in short name `haiku`; `review` and the supervisor planner to
  `sonnet`.

Each step also lists the fallbacks its role walks, minus the model already tried first. A step's
dropdown writes exactly one `llm.routing.<step>` row, and "Use the role model" deletes it
(`sova.settings.store.set_step_model()`, `clear_step_model()`, `POST /api/settings/models/step`; the
names are task types in `TASK_TYPE_KEYS` and the issue sizes). An older whole-table `llm.routing` row
is split into per-step rows on the first write, since it would otherwise replace them when the config
is assembled. The `sova config set llm.routing` forms (#1323) reuse these two functions.

**Short model names and Pin.** `sova.settings.short_names.short_name_settings()` lists every LLM-layer model
setting whose value in effect is a short name (`sonnet`, `opus`, `haiku`, `fable`, `fast`, `smart`,
`cheap`; a default counts), every list setting holding one, and every routing row holding one, with
the exact ID Pin would write: for a routing row the `agent.model` family pin first (as
`route_task_type()` applies it), then `select_model()` (`resolve_alias()`), else the single model of
that family in `GET /api/models/available?layer=llm`. Several or none is ambiguous, and Pin leaves the
setting alone and says so; a value a `SOVA_` variable sets is never written. `POST
/api/settings/models/pin` (`sova.settings.store.pin_short_names()`) pins the given keys ("Pin") or all of
them ("Pin all"). The model list is fetched only when `resolve_alias()` leaves a short name
unresolved, since enumerating can take seconds. A target that is itself an alias key is ambiguous
(`select_model()` would resolve it again to another model). The value each key had when read is
compared under the settings write lock, and a key edited since is refused with a 409 rather than
overwritten. Single-model and list settings are written in one transaction and routing rows in another;
when the routing write fails after the first committed, the error lists the stored settings as `committed`
and the route still reloads those. Every write here (the bulk transaction, a step's row, and a clear with its
`sova.toml` removal) runs through `_run_to_completion()`, so a cancelled request finishes it before the
cancellation propagates.

**Routes from the terminal.** `sova config set llm.routing '<JSON object>'` replaces the whole routing
table in one transaction (`sova.settings.store.replace_routing()`): a task or issue size left out loses its
row, `'{}'` clears every route, and a stray whole-table `llm.routing` row goes with them. Every entry is
checked first, so an unknown name (the error lists the valid task types and issue sizes), a non-string or
empty or whitespace-bearing model, or JSON that is not an object rejects the whole write. `sova config
set llm.routing.<step> <model>` sets one step through `set_step_model()` and an empty value deletes its row
through `clear_step_model()`; a value already in effect and already stored as per-step rows answers
`unchanged` without a write (a whole-table `llm.routing` row can mask a per-step row a later write would bring
back, so it is normalized instead), and a short model name is stored with a warning to pin an explicit ID.
When a whole-table replace cannot remove `llm.routing` from `sova.toml` and a step it drops still applies,
the result carries a warning naming that step. `sova config get llm.routing` prints the table
as JSON (`{}` when empty) and `get llm.routing.<step>` prints the model, or exits 1 for an unset or
unknown step. `POST /settings/config/reset` accepts `llm.routing.<step>` and deletes that one row. A
`SOVA_LLM_ROUTING` variable refuses every write, as it does in the Models view; a per-step
`SOVA_LLM_ROUTING_<STEP>` variable is not supported (the settings models set no nested delimiter, so
`load_config()` ignores it) and needs no check. When the routing rows are committed but the `sova.toml` mirror
cannot be updated, the write still succeeds and carries a warning, since the new table is already in effect.
`sova config set llm.routing.<step>` checks "unchanged" under the update lock, so a concurrent write cannot
invalidate it.

**Default profile for new projects.** "Save as default for new projects" (Models view,
`POST /api/settings/models/profile`, `sova.settings.model_profile.save_model_profile()`) copies the model
settings a project stores into `~/.config/sova/model-profile.json`, beside `projects.json`: `agent.model`,
`agent.fallback_models`, `oversight.analysis_model`, `roles.<role>_model`, `roles.<role>_fallback_models`
and `llm.routing.<step>`. Only stored rows are saved, never a resolved built-in default, so a later change
to a default still reaches projects that never chose a value. A short model name (`opus`, which older installs
seeded into `agent.model`) is left out, since it would spread an unpinned alias: the result lists it in
`skipped` with a `warning` that the Models view shows, pointing to Pin. User-facing text names the file as
`~/.config/sova/model-profile.json`; the absolute path stays out of responses. It is refused, with nothing written, when
the project stores none of them (422), when the profile file exists but cannot be read (409, never
replaced behind the user's back) and when the home directory is unknown or not writable (503). `sova
install` (which `sova setup` runs, so it applies the profile too) and the dashboard wizard's configure step
then call `sova.settings.model_profile.apply_model_profile()`, which inserts the profile's keys a project has no row for in
one transaction through `db_loader.insert_setting_if_absent()` and never updates one (a row another install
commits in between, a row holding the
default, and a whole-table `llm.routing` row all keep the project's own value). A key the project's
`sova.toml` sets is skipped too: the install's default rows keep `sova.toml` from being migrated into the
database, and a row would override it. An unreadable `sova.toml` applies nothing and is reported. Errors
carry fixed text; the exception goes to the server log only. `sova install --update`
does not apply it. A missing profile applies nothing; an unreadable one, or an entry outside the allowed
set, a stale task name or a value of the wrong shape, is logged with the file path, skipped and returned as
a `warning` the install prints (and the wizard shows), so an install never fails on it. A short model name
(`opus`) in the profile is skipped the same way, as `save` already leaves it out, so the profile never spreads an
unpinned alias. The install defaults
write no `agent.model` row (the built-in `claude-opus-5-6` applies), which is what lets the profile fill it; the
dashboard wizard's Model select starts on "My default profile (else built-in)", which sends no `agent_model`;
choosing Opus or Sonnet stores that model and the profile fills the other keys. A configure request that names no
`agent_model` keeps the model the project already stores, else stores none, so the profile, else the built-in
default, applies. A reconfigure keeps every model row the project stores (`agent.model`, `agent.fallback_models`,
`roles.<role>_model` and `roles.<role>_fallback_models`, which saving the rewritten `agent` and `roles` sections
would otherwise delete), and applies the profile only when the project stored no model setting before the
request, so a reconfigure never replaces the project's own choices or brings back a route it cleared
(`sova.settings.model_profile.keep_stored_model_settings()`). The response lists the keys the profile filled in
`profile_applied`. A stored `llm.routing.<step>` row for a step no longer named in `TASK_TYPE_KEYS` can still be
deleted (`sova config set llm.routing.<step> ""`, or Reset on the Settings page); only setting one is refused.
`SOVA_` variables still win over stored rows. Editing the profile changes no project by itself; re-running
`sova install` (without `--update`) on an existing project fills only the keys it still has no row for.

---

## 3. Answers to the eight investigation questions

### Q1. How do we model different providers in one abstraction?

Keep the existing 3-abstract-method `LLMProvider` ABC and add capability introspection as
**concrete defaults** (never new abstract methods, so no existing or third-party provider
breaks):

- `capabilities -> ProviderCapabilities` (supports_cli_fallback, supports_budget_cap,
  reports_cost, dynamic_models). This is what lets the fallback and budget layers stop
  assuming Claude-CLI features.
- `list_models() -> list[ModelInfo]`, default `[]` meaning "cannot enumerate". **Superseded
  (#1031, A1-A5): see section 2.9.** The shipped primitive is `list_available_models()`, and
  the default-to-empty design never shipped; three of the four real providers genuinely
  enumerate (SDK call, CLI auth-probe, or publisher-catalog fetch) rather than returning `[]`.
- `supports_model(model) -> tuple[bool | None, str]`, default derived from `list_models()`;
  `None` means "cannot verify, treat as available" (fail-open). **Also never shipped (#1031,
  A1-A5):** there is no `supports_model()` on `LLMProvider`. Its fail-open intent survives in two
  other places instead: `sova/llm/backends.py:backend_can_serve()` (which answers servability from
  static backend dialect rules, not from an enumerated catalog) and
  `setup_service.py:_unknown_model_hint()` (which compares a submitted ID against the enumerated
  catalog and returns an advisory hint, never a rejection).

LiteLLM is the universal adapter for OpenAI / Ollama / Vertex (prefixed IDs like
`openai/gpt-5`, `ollama/llama3.1`, `vertex_ai/claude-...`), so adding those backends is
config plus one `create_provider` case, not new provider classes. `create_provider` should
accept the whole `LLMConfig` (not a growing positional signature) so a new field can never be
silently dropped by one of its four call sites (notably `reload_provider`, the config
hot-reload path).

### Q2. Availability: startup or just-in-time?

**Just-in-time and fail-open. Never probe in the CLI callback or in the `spawn_direct`
subprocess.** The critique caught a fatal flaw in startup probing: `_init_llm_provider` runs on
the Typer `@app.callback()` ([cli/app.py](sova/cli/app.py)), so it fires for *every* `sova`
subcommand, and every pipeline role is spawned as a fresh `sova run` subprocess
([runtime.py spawn_direct](sova/ipc/runtime.py)), which re-enters that callback. A network
probe there would run at the start of every agent spawn and every CLI command, add a hang
surface on the hot path, and break offline/CI use.

The strategy:
- A process-local `ModelAvailabilityCache` keyed by `(provider_identity, resolved_model_id)`
  with a short TTL and a shorter negative TTL, plus a `reset()` hook for test isolation.
- Populated reactively: when the client's fallback loop catches `ModelUnavailableError` for
  model X, it records X unavailable *before* trying the next candidate, so a bad model is tried
  at most once per process.
- Ollama's dynamic set is handled by a short TTL and a live `GET /api/tags` on cache miss;
  daemon-down maps to `ProviderUnavailableError` and fails open.
- Optional: a long-lived `sova server` process may warm the cache once at startup behind a hard
  (<= 2s) timeout. This is an optimization, never a correctness dependency.

Guarantee framing: "a bad model is tried at most once" is **per-process**, not per-issue
(process-local caches are lost on resume/restart). Document it as such.

### Q3. Minimal vendor-agnostic config schema

Both target sections (`llm`, `roles`) are already in `_NESTED_SECTIONS`, so no loader change is
needed; only `models.py` fields plus `settings_meta.py` entries (field-level triple
registration). Additions, all backward-compatible by default:

- `LLMConfig.model_aliases: dict[str, str] = {}`: the vendor-neutrality lever. Maps generic
  tiers (opus/sonnet/haiku/fast/smart/cheap) to provider-native IDs per deployment. Empty
  default preserves today's behavior. Resolved **client-side** (not via `normalize_model_name`).
- `RolesConfig.reviewer_model: str = "sonnet"` (and optionally `developer_model`,
  `planner_model`, default `""` = fall through). Register each in `_ROLE_MODEL_FIELDS`.
- Keep both model fields, now documented: `AgentConfig.model="opus"` is the runtime primary
  tier fed into pinning; `LLMConfig.model` is the provider-level default for non-CLI providers.

No Pydantic model-name validator (see Q6/Q3-rationale below). `dict[str,str]` renders in the
settings UI (precedent: `dimension_models`); verify `list`/enum value types render before
shipping those fields.

Correction to design 3: load-time model-name validation is **architecturally infeasible**.
`load_config()` runs per-invoke (`client.py:96`, `_resolve_timeout`, `maybe_compress`), often
offline and keyless (CI, tests). Enumerating provider catalogs synchronously in a Pydantic
`model_validator` would be slow, flaky, key-dependent, and would break the default claude-code
path. Validation belongs in an opt-in `sova doctor` check. (The parenthetical this bullet
originally carried, that the claude-code path "cannot enumerate anyway", no longer holds: per
section 2.9 it enumerates by auth-probing and then probing each curated candidate. That makes the
conclusion stronger, not weaker, since each probe is a `claude -p` subprocess turn and so is
exactly the per-invoke cost a `load_config()` validator must not pay.)

### Q4. Where should model selection happen?

One resolution choke point in `client.py` (`select_model`), unifying the three fragmented
paths with this precedence (most specific first):

Shipped so far (PR8): `select_model` exists and applies the `llm.model_aliases` map only, but it
is already wired into every model-selection surface, not just the primary `model=` argument.
Concretely: `invoke()`, `invoke_streaming()` and `invoke_command()` alias the resolved primary
before the provider call; `invoke_batch()` aliases each `BatchRequest.model`; and
`_build_candidate_chain()` aliases every fallback entry (the running role's list, else `agent.fallback_models`; not only the primary), so
a fallback hop never reaches the provider unmapped. `create_provider()` in `sova/llm/provider.py`
also resolves `llm.model`/`llm.fallback_model` through the same map (via the shared
`sova/llm/client.py:resolve_alias` helper) before constructing a `LiteLLMProvider` or
`AnthropicAPIProvider`, so a deployment can point those config fields at a generic tier name too.
The other resolution paths still live where they were (`_resolve_task_type_model` in `client.py`,
`resolve_model`/`route_model` in `llm/routing.py`); PR4 folds them in to complete the precedence
chain below.

```
explicit model= arg  >  llm.routing[task_type]  >  role config (_ROLE_MODEL_FIELDS)
  >  complexity route (route_model, with pinning)  >  ctx.resolved_model  >  agent.model
```

Two wiring facts had to be fixed for this to actually fire (both missed by design 1), and both
landed in PR4:
1. `invoke()` loads config even when `model` is provided, so a configured task_type route can
   override the passed `ctx.resolved_model`. This is a deliberate, documented semantic change;
   it is a no-op under the default empty `llm.routing`.
2. `invoke_command()` takes a `task_type` parameter and routes it through the resolver;
   otherwise the six slash-command steps get no routing.

And pinning is applied on the task_type branch (section 2.3).

One deviation from the precedence above, also PR4: `llm.routing[task_type]` outranks the explicit
`model=` argument rather than losing to it. Every pipeline step passes
`model=ctx.resolved_model or ctx.config.agent.model`, so a route that lost to an explicit model
could never fire. The exception is a fallback in flight: `ctx.routing_task_type()` returns `None`
once `fallback_model_index > 0`, so a configured route cannot pin a step back to the model the
engine just fell back *from*.

### Q5. Fallback: SOVA-orchestrated or provider-delegated?

**Hybrid, but SOVA is the source of truth.** One client-owned fallback loop builds the chain
once (`[resolved primary] + ProjectConfig.fallback_models_for(role)`, the running role's own list or else `agent.fallback_models`, alias-resolved and de-duped; section 2.13), walks it on
fallback-eligible error *categories*, records unavailable models in the cache, and re-raises a
terminal error only on exhaustion. The category comes from the exception's type once providers
raise the typed hierarchy, and from its message until then, so the loop is not dead while the
provider layer still raises bare `RuntimeError`. The Claude CLI's `--fallback-model` stays as a fast,
provider-internal, capability-gated inner layer: SOVA hands it the same next chain hop it would
pick, so CLI-internal and SOVA-level fallback agree, and cost is reconciled via `result.model`.
Cross-provider fallback (claude -> ollama) can only happen in the client loop.

Two non-negotiable constraints from the critique:
- The chain walk shares **one deadline** computed from the step timeout (subtract elapsed per
  attempt), so attempt #2 is never guillotined by the outer `asyncio.timeout`.
- The PR that adds client-level fallback **in the same commit** neuters
  `WorkflowEngine._advance_fallback` behind a single flag, to avoid nested N*N double fallback
  during the migration window.

**Accepted gap: `ctx.resolved_model` is not updated by the client-owned loop.** With
`llm.engine_owned_fallback=False` (the default), a step that recovers via a fallback candidate
does not write the winner back to `ExecutionContext`, so the next step still calls
`invoke(model=ctx.resolved_model or ctx.config.agent.model, ...)` with the original (possibly
still-unavailable) primary and relies on `ModelAvailabilityCache`'s TTL to skip it quickly. This
is deliberate, not an oversight: `LLMResult.model` is not a uniform signal to propagate, since
`providers/claude_code.py` echoes back the alias it was given while `providers/anthropic_api.py`
sets it to `response.model`, the concrete API model ID. Writing that back into
`ctx.resolved_model` unconditionally would work for claude-code but silently break every
alias-based comparison downstream (`_advance_fallback`, `route_model`, `_ROLE_MODEL_FIELDS`) the
moment a non-claude-code provider is active. Propagating the winner correctly needs client-side
alias resolution (`LLMConfig.model_aliases`, Q3) landing first so the loop can report "which
alias won" rather than "what the provider echoed"; that is PR8 scope. Until then, the practical
mitigation is the availability cache's TTL: keep it short enough that a dead model is not retried
across steps for long, and long enough to avoid re-probing a model that is actually still down.

**Audit note (#924): `_advance_fallback` is a rollback path, not a provider bypass.**
`WorkflowEngine._advance_fallback()` (`sova/core/workflow.py`) only walks
`ctx.fallback_chain` (the run's role list, else `agent.fallback_models`) and returns the next model-name string; it never invokes a provider
itself, so it does not join the inventory of direct-API bypasses that issue audited. It is
reachable only when `WorkflowEngine._has_fallback_models()` (`sova/core/workflow.py:731-748`)
returns `True`, which requires `llm.engine_owned_fallback=True`
(`sova/config/models.py:129`), which is `False` by default, matching the "neutered behind a single
flag" design above. With the flag off (the default), `_try_step_with_retries()` never produces
the `"billing_exhausted"` status that would trigger `_advance_fallback`, so the method is live
code guarded by a flag, not dead code: flipping `engine_owned_fallback` back on is the documented
rollback path to the legacy engine-driven advance, exercised by the
`llm={"engine_owned_fallback": True}` cases in `tests/test_workflow_engine.py` and by
`tests/test_llm_fallback_loop.py`. It is kept, not removed, exactly per this file's Q5 design.

**Audit note (#924): rebase consensus resolution is gated on `is_anthropic_capable()`.**
`sova/git/rebase.py:_create_providers()` instantiates `LiteLLMProvider` directly, one per
`[conflict_resolution].models` entry, bypassing `sova.llm.provider.create_provider()` and the
operator's configured `llm.provider` entirely. Those model IDs are Anthropic model names by
convention (the consensus feature was designed around Claude), so running them unconditionally
would silently reach Anthropic even when the operator configured `llm.provider="openai"` or
another non-Anthropic backend. `_load_consensus_config()` (`sova/git/rebase.py`) now checks
`sova.llm.backends.is_anthropic_capable(cfg.llm)` and drops the entries
`is_anthropic_model_id()` recognizes when the configured provider cannot serve them. Entries
naming some other vendor survive: an explicitly listed `"gpt-5"` pair under
`llm.provider="openai"` is a coherent operator choice, not the implicit Anthropic assumption
this guards, so emptying the whole list would have broken a valid config. When fewer than two
entries survive, `rebase_with_conflict_resolution()`'s existing
`use_consensus = len(cr_models) >= 2` check degrades automatically to the single-model
`_resolve_conflicts_with_llm()` path, which calls `invoke_command()` and so is already routed
through the configured provider. A config-load failure still falls back to the pre-existing
defaults (empty models list), which was already fail-closed for this path.

**Audit note (#924): an advisory widget's model must be tier-named, not pinned.**
`llm_suggestion_service.py` pinned two literal IDs (`"claude-haiku-4-5-20251001"` for the
direct API, `"claude-haiku-4-5"` for Vertex) because it built both requests itself and so knew
which dialect each one spoke. Routing it through `create_provider()` (and, in a later pass,
`sova.llm.client.invoke()`) removes that knowledge: a per-call `model=` argument never passes
through `resolve_alias()` on its own (only `select_model()` and `create_provider()`'s own
`cfg.model`/`cfg.fallback_model` do), so a literal would reach the provider verbatim and only one
backend's dialect can be written down at a time. The service
therefore names the tier (`_TIER = "haiku"`) and resolves it through `resolve_alias(_TIER,
cfg.llm)`, which yields the firstParty ID on `claude-code`/`anthropic`, the `@`-pinned snapshot
on a `CLAUDE_CODE_USE_VERTEX`-routed CLI (which rejects the firstParty form), and the
`vertex_ai/`-prefixed snapshot on `llm.provider="vertex"` (without which litellm reads a bare
`claude-...` ID as Anthropic-direct and leaves the operator's Vertex project entirely).
`litellm`/`hybrid` also resolve the cheap tier (rather than deferring to the operator's own
configured model, which may be a deliberately expensive pin): the vendor prefix is taken from
`cfg.model` (e.g. `"anthropic/"`, `"vertex_ai/"`) and reapplied to the resolved tier, falling
back to `model=None` only when `cfg.model` is bare and carries no prefix to infer. That gate also treats
`llm.provider="vertex"` as conditional rather than Claude-only, since `vertex` is generic LiteLLM
Vertex routing whose documented example model is `vertex_ai/gemini-2.5-pro`.

### Q6. Keeping `agent.model="opus"` working

Guaranteed by: (a) generic aliases stay in the default alias set and resolve to native IDs;
(b) pinning behavior in `route_model` is preserved and now also applied on the task_type path;
(c) new exceptions subclass `RuntimeError`, so `except RuntimeError` sites
([create_pr.py:373](sova/core/steps/create_pr.py#L373)) and the WorkflowEngine string
classifier keep working; (d) all new config fields default to today's behavior; (e) the
existing suite (`test_llm.py`, `test_model_routing_pinning.py`, `test_model_fallback_cli.py`,
`test_assess_step_routing.py`) must pass **unmodified** as the acceptance gate. The parity
tests assert per-tier models (haiku/sonnet/opus), not "opus everywhere".

### Q7. Testing provider switching without heavyweight deps

- Typed-error classification: unit tests feeding real CLI stderr/stdout-JSON fixtures through
  `classify_error`, including the exit-1-with-valid-JSON-and-empty-stderr partial-success case
  (must still return success and must **not** trigger client fallback).
- Fallback **execution** path (not just parameter passthrough, which is all the current tests
  do): a fake provider whose first model raises `ModelUnavailableError` and whose second
  succeeds; assert advance, exhaustion-terminal, and empty-chain-no-op.
- The keystone test: a SIMPLE-tier task with a 2-model chain must complete attempt #2 inside
  the WorkflowEngine step timeout (proves the shared-deadline fix).
- Availability: inject fake `list_available_models` / `/api/tags` / `models.list()`; assert
  fail-open on probe error; reset the cache in the fixture.
- `reload_provider` honors a changed alias map (config hot-reload regression).
- Anti-hardcoding grep guard: a test that fails if any `invoke`/`invoke_command` call passes a
  string literal `model=`.

No Ollama daemon or API keys in CI; everything is mocked/faked.

### Q8. Migration order

See [model-selection-task-plan.md](specs/model-selection-task-plan.md). In brief: typed errors ->
crash fix plus unified fallback -> routing wiring plus pinning -> de-hardcode roles ->
multi-provider config and cost/runaway guards -> new provider types -> observability and
cleanup. Every risky PR is a config or flag flip to roll back.

---

## 4. Target architecture (end state)

```
config (sova.db)
  llm.provider           claude-code | litellm | hybrid | anthropic | openai | ollama | vertex
  llm.model_aliases      { opus: claude-opus-4-8, smart: ollama/llama3.1:70b, ... }
  llm.routing            { develop: sonnet, review: haiku, complex: opus, ... }  (task_type + tier)
  agent.model            opus   (primary tier, drives pinning)
  agent.fallback_models  [sonnet, haiku]
  roles.reviewer_model   sonnet

        v
AssessStep -> ctx.resolved_model  (complexity route + pin; per tier)

        v
step / role  ->  invoke(prompt, model=ctx.resolved_model, task_type="<step>")
             ->  invoke_command("/cmd", args, model=..., task_type="<step>")

        v
sova/llm/client.py  (ONE choke point)
  guard_prompt -> maybe_compress -> select_model(precedence) -> alias map (client-side)
    -> _invoke_with_fallback(chain, shared_deadline):
         try candidate -> on fallback-eligible category: cache-unavailable, advance
         exhausted -> raise terminal

        v
provider.invoke(model=native_id, fallback_model=next_hop)   [typed errors, subclass RuntimeError]
  claude-code | litellm(openai/ollama/vertex) | anthropic-api | anthropic-batch

        v
ModelAvailabilityCache (process-local, JIT, fail-open, reset hook)
CostRecord (model, model_selection_reason)  ->  per-tier aggregation (dashboard)
```

Residual uncovered surface (explicitly decided, not hand-waved): `git/rebase.py`'s consensus
fan-out still does not pass through `client.py`, and is documented as an intentional exception
whose Anthropic-by-convention model IDs are gated on `detect_backend() is Backend.FIRSTPARTY`,
not just `is_anthropic_capable()` (#924): a route check, since `is_anthropic_capable()` alone
passes `llm.provider="vertex"`/a Vertex/Bedrock-redirected `claude-code` CLI, both of which the
bare, unprefixed consensus model IDs would still misroute to the direct Anthropic API.
`llm_suggestion_service.py`'s httpx bypass is gone: #924 moved it onto `create_provider()`, and a
later pass moved it again onto `sova.llm.client.invoke()`, so only the one exception above
qualifies "one authoritative place".

---

## 5. What we explicitly reject and why

- **Startup / provider-init availability probing** (designs 2 and 3 PR5): runs on every CLI
  command and every pipeline subprocess spawn; breaks offline/CI; adds a hot-path hang surface.
  **Partly superseded (#1031, A1-A5): see section 2.9.** What still stands: no probing at CLI
  startup or pipeline subprocess spawn, for exactly the reasons above. What shipped instead:
  probe-based enumeration behind the opt-in `GET /api/models/available` HTTP surface, fetched only
  when a dropdown is opened, cached per-project for 10 minutes, and fail-open to the curated list
  on any auth/config/timeout failure, so it never becomes a hot-path hang.
- **Load-time Pydantic model-name validation** (design 3): `load_config` is a per-invoke,
  often-offline hot path; a raised `ValueError` at load blocks all commands until the config is
  edited, and a valid-but-unlisted model (new release, fine-tune, not-yet-pulled Ollama tag)
  would fail startup even though it works. Use `sova doctor` instead.
- **Per-request provider cache as the multi-project fix** (design 2 PR8): it lives in the
  dashboard process and cannot reach `developer`/`researcher`/`planner`, which run as separate
  `sova run` subprocesses with their own cold provider. Per-project selection must be threaded
  into the subprocess via CLI flag or `SOVA_LLM_*` env at spawn time, not an in-process cache.
- **Relying on `normalize_model_name` as the alias choke point** (designs 1 and 2): it is not
  in the invoke hot path, so it would be dead code. Alias resolution is client-side.
- **A `[providers]` nested-object registry now** (design 2): the flat `SettingMeta` UI cannot
  render `dict[str, ProviderProfile]`; it needs new UI machinery. Defer.
