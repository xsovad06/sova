"""Execution context for a task run.

Replaces the bash agent's global variables with a typed, validated context
object that is threaded through every step of the workflow.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sova.adapters.base import Task, TaskAdapter, TaskState
from sova.config.models import ProjectConfig
from sova.core.planning import PlannerFacts
from sova.core.pre_push_review import PrePushReview
from sova.llm.complexity import ComplexityTier
from sova.llm.models import CostSource, combine_cost_sources

if TYPE_CHECKING:
    from sova.core.output import OutputWriter
    from sova.llm.models import LLMResult


@contextmanager
def timeout_paused(scope: asyncio.Timeout | None) -> Iterator[None]:
    """Keep *scope* from expiring inside the block, and give it back the time it had left. None is a no-op."""
    deadline = scope.when() if scope is not None and not scope.expired() else None
    if scope is None or deadline is None:
        yield
        return
    scope.reschedule(None)
    start = time.monotonic()
    try:
        yield
    finally:
        scope.reschedule(deadline + time.monotonic() - start)


# Budget degradation thresholds (fraction of max_budget remaining).
# Below each threshold, the developer pipeline degrades gracefully rather
# than risking being killed mid-critical-step.
BUDGET_SKIP_OPTIONAL_THRESHOLD = 0.40
BUDGET_STOP_RETRY_THRESHOLD = 0.20
BUDGET_SKIP_HOOKS_THRESHOLD = 0.08


def state_accepted(
    state: TaskState,
    allowed: frozenset[TaskState] | set[TaskState],
    *,
    force: bool = False,
    override_suitability: bool = False,
) -> bool:
    """Whether a role or step may pick up an issue in *state*.

    ``force`` accepts any state. ``override_suitability`` accepts a human-only issue and nothing else, so every
    other state is still checked against *allowed*. Shared by ``AgentRole.validate_preconditions`` and
    ``FetchTaskStep`` so the override rule cannot drift between the developer and researcher pipelines.
    """
    if force:
        return True
    if override_suitability and state == TaskState.HUMAN_ONLY:
        return True
    return state in allowed


def _delta_saved(after: int | None, before: int | None, compressed_calls: int) -> int | None:
    """Compression saving attributable to one window; None when no call in it ran compression.

    None is not 0 ("ran and saved nothing"), and CostRecord keeps them apart too. The cumulative totals cannot tell: a
    window without compression subtracts to 0 as well, hence the count of compressed calls.
    """
    if compressed_calls <= 0:
        return None
    return (0 if after is None else after) - (0 if before is None else before)


@dataclass(frozen=True)
class TokenUsage:
    """Immutable snapshot of accumulated token counters.

    Subtracting two snapshots yields the usage attributable to the work done
    between them, which is how per-step attribution is derived.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    tokens_saved: int | None = None
    compressed_calls: int = 0
    # How many calls reported a cache-write figure. Zero means none did (a Codex-only step), so cache_write_tokens'
    # total of 0 is not a confirmed zero and must not be stored as one.
    cache_write_reported_calls: int = 0
    # Codex-only. Kept apart from output_tokens, which already includes them (LLMResult.reasoning_output_tokens).
    reasoning_tokens: int = 0
    reasoning_reported_calls: int = 0
    # Agent-session turns (LLMResult.num_turns) and how many calls reported
    # them: only the Claude CLI does, so a window of Codex or API calls keeps
    # turns_reported_calls at 0 and its CostRecord.num_turns stays NULL.
    turns: int = 0
    turns_reported_calls: int = 0

    def __sub__(self, other: TokenUsage) -> TokenUsage:
        compressed_calls = self.compressed_calls - other.compressed_calls
        return TokenUsage(
            input_tokens=self.input_tokens - other.input_tokens,
            output_tokens=self.output_tokens - other.output_tokens,
            cache_read_tokens=self.cache_read_tokens - other.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens - other.cache_write_tokens,
            tokens_saved=_delta_saved(self.tokens_saved, other.tokens_saved, compressed_calls),
            compressed_calls=compressed_calls,
            cache_write_reported_calls=self.cache_write_reported_calls - other.cache_write_reported_calls,
            reasoning_tokens=self.reasoning_tokens - other.reasoning_tokens,
            reasoning_reported_calls=self.reasoning_reported_calls - other.reasoning_reported_calls,
            turns=self.turns - other.turns,
            turns_reported_calls=self.turns_reported_calls - other.turns_reported_calls,
        )

    def __add__(self, other: TokenUsage) -> TokenUsage:
        # tokens_saved stays None only when neither side ran compression.
        tokens_saved = (
            None
            if self.tokens_saved is None and other.tokens_saved is None
            else (0 if self.tokens_saved is None else self.tokens_saved)
            + (0 if other.tokens_saved is None else other.tokens_saved)
        )
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
            tokens_saved=tokens_saved,
            compressed_calls=self.compressed_calls + other.compressed_calls,
            cache_write_reported_calls=self.cache_write_reported_calls + other.cache_write_reported_calls,
            reasoning_tokens=self.reasoning_tokens + other.reasoning_tokens,
            reasoning_reported_calls=self.reasoning_reported_calls + other.reasoning_reported_calls,
            turns=self.turns + other.turns,
            turns_reported_calls=self.turns_reported_calls + other.turns_reported_calls,
        )


@dataclass
class RoutedSpend:
    """One step-scoped provider spend bucket, for calls a step routed off ``resolved_model``.

    Carries everything ``WorkflowEngine._build_cost_record()`` needs to write
    that bucket as its own CostRecord: the model that ran, why it ran, the
    tokens, the dollars, and the provenance of those dollars.
    """

    model: str
    reason: str | None = None
    usage: TokenUsage = field(default_factory=TokenUsage)
    cost_usd: Decimal = Decimal("0")
    cost_source: CostSource | None = None


# Key in TaskRun.assessment_json holding ExecutionContext.address_cycle_state(), so a resumed run can finish the cycle.
ADDRESS_CYCLE_KEY = "address_cycle"
# The keys of an addressed finding a resume needs to post its summary: its refs (its own and its other copies'),
# its thread, and its action or open assessment row.
_PERSISTED_FINDING_KEYS = ("ref", "thread_id", "action", "needs_assessment", "assessment_reason", "duplicate_refs")
# Key in TaskRun.assessment_json holding the run's tier and its source ({"tier": ..., "source": ...}), for analysis;
# a resume never reads it back, because AssessStep re-runs whenever the routing state is missing.
COMPLEXITY_KEY = "complexity"
# Key in TaskRun.assessment_json holding ExecutionContext.test_failure_evidence: a resumed run skips develop.
TEST_FAILURE_EVIDENCE_KEY = "test_failure_evidence"
# Key in TaskRun.assessment_json holding ExecutionContext.rendered_paths, sorted: a resumed run skips the step whose
# agent call they were rendered after.
RENDERED_PATHS_KEY = "rendered_paths"


@dataclass
class ExecutionContext:
    """Mutable context passed through every workflow step."""

    # Required
    project_dir: Path
    config: ProjectConfig
    adapter: TaskAdapter
    issue_number: str = ""
    role: str = "developer"
    run_label: str = ""

    # Populated during execution
    task: Task | None = None
    # The issue as it was before the /research command ran: ResearchStep.execute() sets it so the gate checks
    # only a section this run added, against the title the run started for. None on the runtime path.
    research_snapshot: Task | None = None
    branch_name: str = ""
    worktree_dir: Path | None = None
    pr_number: int | None = None
    pr_url: str = ""
    test_baseline_path: Path | None = None
    session_id: str | None = None
    # Cumulative across a --resume chain, so the per-run runaway guard (agent.max_budget) sees the whole chain.
    cost_usd: Decimal = Decimal("0")
    # The resumed chain's spend that seeded cost_usd. Each earlier run's row already holds its own share, so this
    # run stores only own_cost_usd (issue #1373); zero for a run that resumes nothing.
    prior_cost_usd: Decimal = Decimal("0")
    # The part of cost_usd that Codex rollout recovery added (sova.ipc.codex_recovery): written as its own
    # CostRecord and added to the run total by the reconcile, so a step attempt's cost delta leaves it out.
    recovered_cost_usd: Decimal = Decimal("0")
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    tokens_saved: int | None = None
    compressed_calls: int = 0
    cache_write_reported_calls: int = 0
    reasoning_tokens: int = 0
    reasoning_reported_calls: int = 0
    turns: int = 0
    turns_reported_calls: int = 0
    force: bool = False
    # Set by `sova run --override-suitability`: lets a role accept a human-only issue (and nothing else
    # --force would) after the user chose to run an agent on it anyway.
    override_suitability: bool = False
    budget_override: bool = False
    task_run_id: int | None = None
    # The StepExecution of the step attempt running now, set by WorkflowEngine around step.execute(); None outside
    # the engine. A Codex spawn records its session id on it (sova.ipc.codex_recovery, issue #1395).
    step_exec_id: int | None = None
    # Codex sessions of this step attempt that delivered a terminal result, so the step's own CostRecord covers
    # them; reset with the other runtime fields before every attempt. A session missing here (killed before its
    # terminal event) stays unrecorded on the StepExecution for recovery to read from its rollout file.
    codex_sessions_billed: set[str] = field(default_factory=set)
    # Every Codex session whose stream result this run billed into cost_usd, across all attempts (never reset).
    # Passed to rollout recovery as already counted, so a session whose step transaction rolled back gets its
    # record back without its dollars entering cost_usd or the run total twice (sova.ipc.codex_recovery).
    codex_sessions_counted: set[str] = field(default_factory=set)
    # Codex sessions this step attempt recorded on its StepExecution, reset with codex_sessions_billed. One not
    # billed when the attempt ends is reconciled from its rollout file by the engine right away.
    codex_sessions_started: set[str] = field(default_factory=set)
    # The in-flight record_codex_session() writes of this attempt's spawns, reset with codex_sessions_billed. The
    # engine (or the SIGTERM handler) waits for them before recording the step's spend, since a step timeout can
    # cancel the dispatch that started them before it could wait itself.
    codex_session_writes: list[asyncio.Task[bool]] = field(default_factory=list)
    # What the Planner role plans from, gathered by `sova run` before the dispatch, and the operator's goal ("" for
    # none).
    planner_facts: PlannerFacts | None = None
    planner_goal: str = ""

    # State validation (set by roles that restrict input states)
    allowed_input_states: frozenset[TaskState] | None = None

    # Resume checkpoint (populated when --resume is used)
    resume_run_id: int | None = None
    completed_steps: frozenset[str] = field(default_factory=frozenset)
    # The step the resumed run stopped at, which may be one this version no longer has (``resumed_steps()``).
    resume_step: str = ""

    # The pipeline this run executes ("developer", "address_review", "researcher"), set by the role. A step that behaves
    # differently per pipeline cannot infer it from completed_steps, which only a resume fills.
    pipeline_variant: str = "developer"
    # The step names of the pipeline this run executes, in order, set by WorkflowEngine. A step whose work a later
    # step can take over (address_external_findings, batched into address_sonarcloud_findings) checks it, so a
    # custom pipeline without that later step never loses the work. Empty outside an engine run.
    pipeline_step_names: tuple[str, ...] = ()

    # Output writer (set by WorkflowEngine, used by steps for heartbeats)
    output_writer: OutputWriter | None = None

    # Set by CommitStep when working tree is clean but commits exist ahead of base.
    # MonitorCIStep uses this to check existing CI status instead of polling.
    no_new_commits: bool = False

    # Set by DevelopStep from its /develop report (check-fix rounds are told to change only source): how each
    # test it added or changed was seen failing. CreatePRStep writes it into the PR body, since a reviewer
    # reports a new test without such evidence.
    test_failure_evidence: str = ""

    # The review ReviewStep made before the first push, with AddressReviewStep's decisions on it; None before the
    # step ran and in every pipeline without it.
    pre_push_review: PrePushReview | None = None
    # HEAD when the pre-push hook last passed (ValidateStep), so RevalidateStep runs only when a fix moved it.
    validated_head: str = ""

    # Set by a step cancelled by the engine's hard timeout that could not put the branch back where it found
    # it (RearrangeCommitsStep): the reason, which _preserve_partial_work_on_timeout() must not commit over.
    # WorkflowEngine clears it before every attempt.
    partial_work_blocked: str = ""
    # The preserve commit DevelopStep last unwound into uncommitted changes for the project's check, or "":
    # a failed step has to commit them again.
    unwound_preserve_head: str = ""

    # Accumulated during the run
    files_changed: list[str] = field(default_factory=list)
    commits: list[str] = field(default_factory=list)
    addressed_external_findings: list[dict] = field(default_factory=list)
    # The HEAD SHA a fix was pushed to by address_sonarcloud_findings while its CI watch has not
    # yet passed, so a retry of that step re-watches CI on it instead of waiting for SonarCloud,
    # which never analyses a red head and would read as "did not report".
    sonarcloud_unverified_head: str = ""
    # Finding ids (a CodeRabbit finding's id is its thread's) that monitor_ci put in a CI fix it pushed, each mapped
    # to the head that fix started from. address_sonarcloud_findings settles those threads from the files the fix
    # changed instead of handing the same findings to the agent again.
    ci_folded_external: dict[str, str] = field(default_factory=dict)
    # coverage.xml's stamp (new_code_coverage.report_stamp) right after develop's own check run wrote it, or the one
    # stored with a reused pass, so check_new_code measures that report and not one a later targeted test run rewrote.
    # Empty means no known provenance: the coverage is then reported as unverified, never as a figure.
    coverage_report_stamp: str = ""
    # Set when SOVA's render after the last agent call (render_cmd, sova.core.render) changed the worktree or may have:
    # a check pass that agent recorded then says nothing about the files on disk. Reset before every agent call.
    render_changed_tree: bool = False
    # Every path a render of this run changed. The commit and stamp paths leave out untracked files in agent folders,
    # except these: a rendered new command is the branch's own. Persisted, because after a resume nothing names them
    # again: a completed step does not rerun, and the render of a rerun one finds them already written.
    rendered_paths: set[str] = field(default_factory=set)
    # Set by AddressReviewStep once the LLM has addressed the reviewer's findings,
    # read by ResolveReviewThreadsStep to post the address summary on the PR
    # after the push, and by the handoff step to record what was addressed.
    addressed_review_findings: list[dict] = field(default_factory=list)
    # The rest of an address cycle's record, set by AddressReviewStep: the threads the LLM was given, the HEAD the cycle
    # started from, and whether a cycle ran at all (a findings-free pending-docs drain counts). Persisted, so a resumed
    # run, which skips address_review, still knows what to reply to and resolve.
    addressed_review_thread_ids: list[str] = field(default_factory=list)
    address_cycle_base_head: str = ""
    address_cycle_recorded: bool = False
    # Set by ResolveReviewThreadsStep once it has posted the cycle's ``sova-addressed`` summary, so a
    # resumed run that re-executes the step never posts a second marker (each marker counts as a cycle).
    address_summary_posted: bool = False
    # Names this address cycle (set once by AddressReviewStep, kept across a retry or resume). Its summary carries
    # it in a hidden marker, so a retried or resumed ResolveReviewThreadsStep finds the summary it already posted
    # on GitHub and rewrites it instead of posting a second round marker.
    address_cycle_id: str = ""
    # The untrusted reviewers' findings a person's start admitted to assessment
    # (sova.core.ownership.operator_started()), fixed by the first address_review attempt. A later attempt admits only
    # these: what an unfamiliar reviewer posts after that start is set aside for assessment, as in an unattended run.
    operator_assessed_refs: list[str] | None = None
    # Set by AddressReviewStep when the cycle drained the pending-docs queue, so the summary states a push that
    # carried deferred documentation only when it knows that.
    address_docs_drained: bool = False
    # Set once the address cycle's own fix step finished: a developer run also completes an ``address_review`` step
    # before its first push, and a resume must tell the two apart.
    address_fix_done: bool = False
    # The agent's validated decision on each finding it was given ({ref, status, evidence, reply, fingerprint, followup,
    # checked_head, checked_tree}), and the entries AddressReviewStep rejected. ``checked_tree`` is the tree the agent's
    # checked worktree became, so a later code change invalidates the decision. Persisted, so a resumed
    # ResolveReviewThreadsStep applies the same ones.
    address_decisions: list[dict] = field(default_factory=list)
    address_decision_errors: list[str] = field(default_factory=list)
    # The tree a later step of the cycle (rearrange_commits, validate) left HEAD at when it differs from the tree the
    # decisions were checked at, mapped to that step's name, so a decision a commit hook, an autofix or a pre-push
    # fix invalidated is reported as such rather than as an unexplained code change.
    address_tree_changes: dict[str, str] = field(default_factory=dict)
    # Set by ResolveReviewThreadsStep: the code result (``pushed`` or ``unchanged``) apart from the GitHub write result
    # (``ok`` or ``failed``), so a fix that landed is never reported as failed, nor a failed write as success.
    # ``pushed_head`` with its ``cycle_id`` lets a rerun after the branch moved on still report the push.
    address_outcome: dict = field(default_factory=dict)

    # Set by ConfidenceScoreStep, read by HandoffToReviewerStep for score-based routing.
    confidence_score: int | None = None
    confidence_details: dict | None = None

    # Complexity-based routing (set by AssessStep, used by all LLM-invoking steps)
    complexity: ComplexityTier | None = None
    # Where AssessStep's tier came from (sova.core.issue_tier.TierSource: spec, research or heuristic), persisted
    # with the tier so a run's cost and review rounds can be compared by the tier it was routed by.
    complexity_source: str | None = None
    # Advisory set by DevelopStep when its diff scores two or more tiers above ``complexity``; written into the
    # reviewer handoff's details. In memory only, so a resumed run starts without it.
    diff_size_warning: str | None = None
    # A fallback winner is written back only by WorkflowEngine._advance_fallback (llm.engine_owned_fallback=True). With
    # the default client-owned fallback it is not, because LLMResult.model is a concrete API model ID for some
    # providers, which would break the alias comparisons elsewhere. So later steps ask for the original model again
    # until ModelAvailabilityCache skips it (docs/model-selection-architecture.md, Q5).
    resolved_model: str | None = None
    model_selection_reason: str | None = None

    # Step-scoped override for model_selection_reason, for a step that routed one attempt itself (the validate and
    # monitor_ci fix loops). model_selection_reason is run-wide, so a reason written there would relabel every later
    # step's CostRecord. Reset before every step attempt.
    step_model_selection_reason: str | None = None

    # Step-scoped spend of calls routed to another model than resolved_model, by the model that ran. WorkflowEngine
    # writes one CostRecord per entry and subtracts it from the step's provider record, or a cheap routed attempt and
    # the dev-model attempt that followed would share one label. Reset before every step attempt
    # (docs/architecture/fix-loop-one-cheap-try.md).
    routed_spend: dict[str, RoutedSpend] = field(default_factory=dict)

    # Step-scoped: what the AgentRuntime itself reported running, for a runtime that ignores the model override (Codex).
    # Only the CostRecord writer reads it, in preference to resolved_model. Kept apart from that, which later text-only
    # steps read to pick the model THEY ask for. Reset before every step attempt, so it never labels another step's
    # record (#1128).
    runtime_model: str | None = None
    runtime_model_reason: str | None = None

    # Step-scoped: the model with most of this attempt's provider-path spend, the largest entry of provider_model_spend.
    # Labels the provider share of the CostRecord before resolved_model, which a step may not have. Reset before every
    # step attempt.
    provider_model: str | None = None
    # Step-scoped: cost and output tokens of the provider-path results per reported model, in first-seen order, so a
    # small helper call after the agent session does not relabel the whole record. Reset with provider_model.
    provider_model_spend: dict[str, tuple[Decimal, int]] = field(default_factory=dict)

    # Where the dollars of this step's spend come from, split like the models: a result tagged with
    # LLMResult.runtime_name feeds runtime_cost_source, every other one cost_source. Combined with
    # combine_cost_sources(), never overwritten, so the label cannot depend on call order. Reset before every step
    # attempt.
    runtime_cost_source: CostSource | None = None
    cost_source: CostSource | None = None

    # Usage and cost of the runtime-tagged results of this step attempt; None when there were none. The step totals
    # still include them: the engine writes them as the runtime's own CostRecord and subtracts them from the step delta,
    # so an unpriced runtime's tokens never land in a record with the provider's model. Reset before every step attempt.
    runtime_usage: TokenUsage | None = None
    runtime_cost_usd: Decimal = Decimal("0")

    # Model fallback chain (index into fallback_chain: the role's own fallbacks, else agent.fallback_models)
    fallback_model_index: int = 0

    # time.monotonic() at the start of the run, mirrored from WorkflowEngine. 0.0 means not set (the reviewer role has
    # no engine), and then the wall clock puts no limit on resource_remaining_fraction.
    run_started_at: float = 0.0

    # Name of the step being executed, set by WorkflowEngine before each attempt. "" means no engine step has run.
    current_step: str = ""

    # Start of the current step attempt and its hard timeout in seconds, mirrored by WorkflowEngine right before
    # step.execute(). 0.0 and None mean not set.
    step_started_at: float = 0.0
    step_deadline_seconds: int | None = None

    # True when the run-wide runaway.max_run_wall_clock_seconds capped step_deadline_seconds. A retry loop must then not
    # bail out early on step_time_remaining: the engine's own timeout has to fire, which pauses the run so it can be
    # resumed, where a failed StepResult would end it.
    step_deadline_is_runaway: bool = False

    # The asyncio.timeout() that bounds the current step's execute() or verify_output(), set by WorkflowEngine for
    # exactly that long. step_clock_paused() moves its deadline.
    step_timeout_scope: asyncio.Timeout | None = None

    # Seconds this run spent with its step clock paused (step_clock_paused(): mostly waiting for the machine-wide check
    # turn), left out of every run-wide wall-clock limit.
    check_wait_seconds: float = 0.0

    def add_cost(self, amount: Decimal) -> None:
        """Accumulate cost from an LLM invocation."""
        self.cost_usd += amount

    def add_recovered_cost(self, amount: Decimal) -> None:
        """Count dollars rollout recovery recorded and added to the run total, so the budget sees them.

        Called by the reconcile before it commits (a failed commit calls it again with the negated amount).

        Kept apart in ``recovered_cost_usd`` too: the engine takes a step's spend from the ``cost_usd`` delta, and
        without the split a recovery landing mid-attempt would be written again as that step's own CostRecord.
        """
        self.cost_usd += amount
        self.recovered_cost_usd += amount

    def add_usage(self, result: LLMResult, *, routed_reason: str | None = None) -> None:
        """Accumulate cost and token usage from one LLM invocation.

        Use it over add_cost() wherever an LLMResult is in hand, or the CostRecord's token columns stay empty. A result
        tagged with ``runtime_name`` also counts into the step's runtime share.

        *routed_reason* comes from a fix loop that asked for a task-type route. The share goes to ``routed_spend`` only
        when ``result`` carries ``routed_task_type_model``, which dispatch sets when the route really took effect:
        comparing ``result.model`` with ``resolved_model`` would split on spelling alone (an undated alias, a
        ``vertex_ai/`` prefix).
        """
        runtime_before = self.usage_snapshot() if result.runtime_name is not None else None
        self.cost_usd += result.cost_usd
        self.input_tokens += result.input_tokens
        self.output_tokens += result.output_tokens
        self.cache_read_tokens += result.cache_read_tokens
        if result.cache_creation_tokens is not None:
            self.cache_write_tokens += result.cache_creation_tokens
            self.cache_write_reported_calls += 1
        if result.reasoning_output_tokens is not None:
            self.reasoning_tokens += result.reasoning_output_tokens
            self.reasoning_reported_calls += 1
        if result.num_turns is not None:
            self.turns += result.num_turns
            self.turns_reported_calls += 1
        if result.tokens_saved is not None:
            self.tokens_saved = (0 if self.tokens_saved is None else self.tokens_saved) + result.tokens_saved
            self.compressed_calls += 1

        if runtime_before is None:
            if routed_reason is not None and result.routed_task_type_model is not None:
                self._add_routed_spend(result, routed_reason)
                return
            self.cost_source = combine_cost_sources(self.cost_source, result.cost_source)
            self._note_provider_model(result)
            return
        delta = self.usage_snapshot() - runtime_before
        self.runtime_usage = delta if self.runtime_usage is None else self.runtime_usage + delta
        self.runtime_cost_usd += result.cost_usd
        self.runtime_cost_source = combine_cost_sources(self.runtime_cost_source, result.cost_source)

    def _note_provider_model(self, result: LLMResult) -> None:
        """Keep ``provider_model`` on the model that did most of this attempt's provider-path work.

        The same order ``sova.llm.models._primary_model()`` applies inside one CLI session: highest cost, then
        most output tokens, then the first one seen. A result that names no model changes nothing.
        """
        if not result.model:
            return
        cost, output_tokens = self.provider_model_spend.get(result.model, (Decimal("0"), 0))
        self.provider_model_spend[result.model] = (cost + result.cost_usd, output_tokens + result.output_tokens)
        names = list(self.provider_model_spend)
        self.provider_model = max(names, key=lambda name: (*self.provider_model_spend[name], -names.index(name)))

    def _add_routed_spend(self, result: LLMResult, reason: str) -> None:
        """Bucket one off-``resolved_model`` provider result under the model that ran.

        Labelled with ``result.model`` (what the provider actually reported),
        falling back to ``routed_task_type_model`` (what was asked for) only
        when the provider reported nothing at all.
        """
        model_key = result.model or result.routed_task_type_model
        bucket = self.routed_spend.get(model_key)
        if bucket is None:
            bucket = RoutedSpend(model=model_key, reason=reason)
            self.routed_spend[model_key] = bucket
        bucket.usage = bucket.usage + TokenUsage(
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            cache_read_tokens=result.cache_read_tokens,
            cache_write_tokens=result.cache_creation_tokens or 0,
            tokens_saved=result.tokens_saved,
            compressed_calls=1 if result.tokens_saved is not None else 0,
            cache_write_reported_calls=1 if result.cache_creation_tokens is not None else 0,
            reasoning_tokens=result.reasoning_output_tokens or 0,
            reasoning_reported_calls=1 if result.reasoning_output_tokens is not None else 0,
            turns=result.num_turns or 0,
            turns_reported_calls=1 if result.num_turns is not None else 0,
        )
        bucket.cost_usd += result.cost_usd
        bucket.cost_source = combine_cost_sources(bucket.cost_source, result.cost_source)

    def usage_snapshot(self) -> TokenUsage:
        """Accumulated token counters as an immutable snapshot."""
        return TokenUsage(
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            cache_read_tokens=self.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens,
            tokens_saved=self.tokens_saved,
            compressed_calls=self.compressed_calls,
            cache_write_reported_calls=self.cache_write_reported_calls,
            reasoning_tokens=self.reasoning_tokens,
            reasoning_reported_calls=self.reasoning_reported_calls,
            turns=self.turns,
            turns_reported_calls=self.turns_reported_calls,
        )

    @property
    def own_cost_usd(self) -> Decimal:
        """This run's own spend: cost_usd without the resumed chain's seed, the figure its TaskRun stores."""
        # Decimal(str(...)) keeps a float cost_usd (a raw SDK total) from raising TypeError against the Decimal seed.
        return Decimal(str(self.cost_usd)) - Decimal(str(self.prior_cost_usd))

    @property
    def is_budget_exceeded(self) -> bool:
        """Check if the accumulated cost exceeds the configured budget."""
        return self.cost_usd > self.config.agent.max_budget

    @property
    def budget_remaining_fraction(self) -> float:
        """Remaining budget as a fraction of max_budget, clamped to [0.0, 1.0]; 1.0 when no budget is set.

        For graceful degradation as the budget runs low (skip optional steps, stop retrying), before is_budget_exceeded
        ends it.
        """
        max_budget = self.config.agent.max_budget
        if not max_budget:
            return 1.0
        fraction = Decimal("1") - (self.cost_usd / max_budget)
        return float(max(Decimal("0"), min(Decimal("1"), fraction)))

    @property
    def _wall_clock_remaining_fraction(self) -> float:
        """Remaining wall-clock budget as a fraction; 1.0 when the guard is off or no run has started.

        Scaled by the multiplier WorkflowEngine._check_runaway_guard uses, so a complex run does not read as more
        constrained than it is.
        """
        from sova.llm.complexity import complexity_multiplier

        max_seconds = self.config.runaway.max_run_wall_clock_seconds
        if not max_seconds or not self.run_started_at:
            return 1.0

        scaled_max = max_seconds * complexity_multiplier(self.complexity)
        elapsed = time.monotonic() - self.run_started_at - self.check_wait_seconds
        fraction = 1.0 - (elapsed / scaled_max)
        return max(0.0, min(1.0, fraction))

    @property
    def _call_count_remaining_fraction(self) -> float:
        """Remaining LLM-call budget as a fraction of ``runaway.max_llm_calls``.

        Falls back to 1.0 (no constraint) when the guard is disabled (limit 0).
        """
        max_calls = self.config.runaway.max_llm_calls
        if not max_calls:
            return 1.0

        from sova.llm.client import get_call_count

        fraction = 1.0 - (get_call_count() / max_calls)
        return max(0.0, min(1.0, fraction))

    @property
    def resource_remaining_fraction(self) -> float:
        """The most constrained of budget, wall clock and LLM call count, for graceful degradation.

        Not the budget alone, which reads as 1.0 forever with a provider that always reports cost_usd=0
        (docs/model-selection-risk-assessment.md, R6).
        """
        return min(
            self.budget_remaining_fraction,
            self._wall_clock_remaining_fraction,
            self._call_count_remaining_fraction,
        )

    @property
    def step_time_remaining(self) -> float | None:
        """Seconds left before the current step's own hard timeout fires; None when no WorkflowEngine set one.

        Lets an inner fix loop stop cleanly with its own summary, before the engine's timeout kills the step mid-cycle.
        """
        if self.step_deadline_seconds is None or not self.step_started_at:
            return None

        elapsed = time.monotonic() - self.step_started_at
        return self.step_deadline_seconds - elapsed

    @contextmanager
    def step_clock_paused(self) -> Iterator[None]:
        """Leave the time spent in the block out of the step's deadline and the run's wall-clock limits.

        For time that is not the step's own work and has its own bound: another run's full check (#1749), or SOVA's
        render after an agent call. The engine's timeout cannot fire inside the block. The time is added back once per
        block, also when it is cancelled.
        """
        start = time.monotonic()
        try:
            with timeout_paused(self.step_timeout_scope):
                yield
        finally:
            waited = time.monotonic() - start
            if self.step_started_at:
                self.step_started_at += waited
            self.check_wait_seconds += waited

    def address_cycle_state(self) -> dict | None:
        """The address cycle's record in the shape persisted to ``TaskRun.assessment_json``, or None.

        Findings are cut down to what ``format_address_summary()`` renders, and a description to
        a little more than its table cell shows, so the column stays small.
        """
        if not self.address_cycle_recorded:
            return None
        return {
            "base_head": self.address_cycle_base_head,
            "summary_posted": self.address_summary_posted,
            "cycle_id": self.address_cycle_id,
            "docs_drained": self.address_docs_drained,
            "thread_ids": list(self.addressed_review_thread_ids),
            "decisions": list(self.address_decisions),
            "decision_errors": list(self.address_decision_errors),
            "tree_changes": dict(self.address_tree_changes),
            "outcome": dict(self.address_outcome),
            **({"fix_done": True} if self.address_fix_done else {}),
            **({"operator_refs": list(self.operator_assessed_refs)} if self.operator_assessed_refs is not None else {}),
            "findings": [
                {
                    "file": f.get("file"),
                    "line": f.get("line"),
                    "severity": f.get("severity"),
                    "description": str(f.get("description") or "")[:200],
                    # The summary's verified claim refs and its open assessment rows survive a resume.
                    **{k: f[k] for k in _PERSISTED_FINDING_KEYS if f.get(k)},
                }
                for f in self.addressed_review_findings
            ],
        }

    def restore_address_cycle(self, state: dict | None) -> None:
        """Load a record written by ``address_cycle_state()``; a missing or malformed one leaves the context unset."""
        if not isinstance(state, dict):
            return
        thread_ids = state.get("thread_ids")
        findings = state.get("findings")
        self.address_cycle_base_head = str(state.get("base_head") or "")
        self.address_summary_posted = state.get("summary_posted") is True
        self.address_cycle_id = str(state.get("cycle_id") or "")
        self.address_docs_drained = state.get("docs_drained") is True
        self.address_fix_done = state.get("fix_done") is True
        self.addressed_review_thread_ids = (
            [t for t in thread_ids if isinstance(t, str)] if isinstance(thread_ids, list) else []
        )
        self.addressed_review_findings = (
            [f for f in findings if isinstance(f, dict)] if isinstance(findings, list) else []
        )
        decisions = state.get("decisions")
        self.address_decisions = [d for d in decisions if isinstance(d, dict)] if isinstance(decisions, list) else []
        errors = state.get("decision_errors")
        self.address_decision_errors = [e for e in errors if isinstance(e, str)] if isinstance(errors, list) else []
        changes = state.get("tree_changes")
        self.address_tree_changes = (
            {str(k): str(v) for k, v in changes.items() if k and v} if isinstance(changes, dict) else {}
        )
        outcome = state.get("outcome")
        self.address_outcome = outcome if isinstance(outcome, dict) else {}
        operator_refs = state.get("operator_refs")
        if isinstance(operator_refs, list):
            self.operator_assessed_refs = [r for r in operator_refs if isinstance(r, str)]
        self.address_cycle_recorded = True

    def pre_push_state(self) -> dict | None:
        """The pre-push review and the validated commit as ``TaskRun.assessment_json`` stores them, or None."""
        if self.pre_push_review is None and not self.validated_head:
            return None
        review = self.pre_push_review.to_dict() if self.pre_push_review is not None else None
        return {"review": review, "validated_head": self.validated_head}

    def restore_pre_push(self, state: object) -> None:
        """Load what ``pre_push_state()`` stored; a missing or malformed record leaves the context unset."""
        if not isinstance(state, dict):
            return
        self.pre_push_review = PrePushReview.from_dict(state.get("review"))
        self.validated_head = str(state.get("validated_head") or "")

    @property
    def working_dir(self) -> Path:
        """The directory where steps should execute (worktree or project root)."""
        return self.worktree_dir if self.worktree_dir else self.project_dir

    @property
    def display_label(self) -> str:
        """Human-readable label for this run (issue number, run_label, or run ID)."""
        if self.issue_number:
            return f"#{self.issue_number}"
        if self.run_label:
            return self.run_label
        if self.task_run_id:
            return f"run-{self.task_run_id}"
        return "issue-less"

    @property
    def has_issue(self) -> bool:
        """Whether this run is associated with a specific issue."""
        return bool(self.issue_number)

    @property
    def notification_group(self) -> str:
        """Notification group key for macOS notification grouping."""
        return f"sova-{self.issue_number or self.run_label or 'run'}"

    @property
    def notification_item(self) -> dict[str, Any]:
        """The ``notify()`` keywords that identify this run (webhook payload, ntfy link and token scope)."""
        return {
            "issue": self.issue_number or None,
            "pr_number": self.pr_number,
            "run_id": self.task_run_id,
            "project_dir": self.project_dir,
        }

    @property
    def repo(self) -> str:
        return self.config.github_repo

    @property
    def base_branch(self) -> str:
        return self.config.base_branch

    def routing_task_type(self, task_type: str) -> str | None:
        """Return *task_type* for an ``llm.routing`` lookup, or None to skip routing.

        A route outranks the model a step passes, so with a fallback in flight it would pin every retry back to the
        model that just failed.
        """
        if self.fallback_model_index > 0:
            return None
        return task_type or None

    @property
    def fallback_chain(self) -> list[str]:
        """This run's model fallback chain: the role's own fallbacks when set, else ``agent.fallback_models``."""
        return self.config.fallback_models_for(self.role)

    def get_cli_fallback_model(self) -> str | None:
        """Get the next fallback model to pass to the Claude CLI via --fallback-model flag.

        Returns the model at fallback_chain[fallback_model_index], or None if exhausted.
        This enables intra-session resilience: if the primary model hits billing/rate-limit,
        Claude can fall back internally before the step-level retry kicks in.
        """
        fallback_chain = self.fallback_chain
        if self.fallback_model_index < len(fallback_chain):
            return fallback_chain[self.fallback_model_index]
        return None
