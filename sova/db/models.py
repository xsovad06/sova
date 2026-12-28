"""SQLAlchemy ORM models for SOVA."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from enum import StrEnum

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy import func as sa_func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, validates

from sova.utils.logging import get_logger

log = get_logger(component="db.models")


class Base(DeclarativeBase):
    """Base class for all ORM models."""


_FK_TASK_RUNS_ID = "task_runs.id"
# Width of failure_records.resolved_by; writers cut a longer name to it.
FAILURE_RESOLVED_BY_MAX_LENGTH = 100
_CASCADE_ALL_DELETE_ORPHAN = "all, delete-orphan"


class TaskRun(Base):
    """Audit trail for every task execution."""

    __tablename__ = "task_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    issue_number: Mapped[str | None] = mapped_column(String(50), nullable=True, default=None)
    run_label: Mapped[str] = mapped_column(String(200), default="")
    role: Mapped[str] = mapped_column(String(50), nullable=False, default="developer")
    status: Mapped[str] = mapped_column(String(30), nullable=False, default="pending")
    current_step: Mapped[str | None] = mapped_column(String(50))
    branch_name: Mapped[str] = mapped_column(String(200), default="")
    worktree_path: Mapped[str] = mapped_column(String(500), default="")
    pr_number: Mapped[int | None] = mapped_column(Integer)
    pid: Mapped[int | None] = mapped_column(Integer)
    total_cost_usd: Mapped[Decimal] = mapped_column(Numeric(10, 6), default=Decimal("0"))
    error_message: Mapped[str | None] = mapped_column(Text)
    project_slug: Mapped[str] = mapped_column(String(100), default="")
    assessment_json: Mapped[dict | None] = mapped_column(JSON)
    handoff_json: Mapped[dict | None] = mapped_column(JSON)
    # Per-phase breakdown of a command:* run, in first-seen order: a list of
    # {"phase", "model_calls", "input_tokens", "cache_read_tokens",
    # "cache_write_tokens", "context_tokens", "duration_ms"} dicts tallied from
    # the stream's per-message usage and the command's ::sova-phase:: markers.
    # NULL for every other run and for a stream with no per-message usage
    # (Codex). Tokens and time only: no dollar figure is apportioned.
    # none_as_null: a None write stays SQL NULL rather than the JSON text
    # "null", so `phase_usage IS NULL` means "no breakdown" for every row.
    phase_usage: Mapped[list | None] = mapped_column(JSON(none_as_null=True), nullable=True, default=None)
    resumed_from_id: Mapped[int | None] = mapped_column(Integer)
    output_file_path: Mapped[str | None] = mapped_column(String(500))
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # NULL means "unknown" (pre-existing row, or a process that exited normally).
    # Set to the TerminationRecord.cause (e.g. "manual_stop", "watchdog kill
    # signal name") for a deliberate stop, or "external_signal" for a
    # signal-shaped exit with no local record. Never treat NULL as "external".
    termination_reason: Mapped[str | None] = mapped_column(String(50))

    step_executions: Mapped[list["StepExecution"]] = relationship(back_populates="task_run")
    failure_records: Mapped[list["FailureRecord"]] = relationship(back_populates="task_run")
    cost_records: Mapped[list["CostRecord"]] = relationship(back_populates="task_run")
    output_lines: Mapped[list["OutputLine"]] = relationship(
        back_populates="task_run", cascade=_CASCADE_ALL_DELETE_ORPHAN
    )
    resource_samples: Mapped[list["ResourceSampleRecord"]] = relationship(
        back_populates="task_run", cascade=_CASCADE_ALL_DELETE_ORPHAN
    )
    resource_summary: Mapped["ResourceSummaryRecord | None"] = relationship(
        back_populates="task_run", cascade=_CASCADE_ALL_DELETE_ORPHAN, uselist=False
    )

    @validates("issue_number")
    def _normalize_issue_number(self, _key: str, value: str | None) -> str | None:
        """Strip '#' prefix so '#67' and '67' are stored consistently."""
        if value is None:
            return None
        return value.lstrip("#").strip() if value else value

    lifecycle_id: Mapped[int | None] = mapped_column(Integer, ForeignKey("issue_lifecycles.id"), index=True)
    workflow_definition_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("workflow_definitions.id", ondelete="SET NULL"), index=True
    )

    __table_args__ = (
        # Also serves a lookup by issue_number alone, as its leading column (migration 050 dropped ix_task_runs_issue).
        Index("ix_task_runs_issue_role_status", "issue_number", "role", "status"),
        Index("ix_task_runs_pr_number", "pr_number"),
        Index("ix_task_runs_status", "status"),
        Index("ix_task_runs_project", "project_slug"),
        Index("ix_task_runs_started", "started_at"),
    )


class OutputLine(Base):
    """Individual output line persisted from an agent run."""

    __tablename__ = "output_lines"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    task_run_id: Mapped[int] = mapped_column(Integer, ForeignKey(_FK_TASK_RUNS_ID), nullable=False)
    line_number: Mapped[int] = mapped_column(Integer, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    # Nullable on purpose: a line stored before write times were recorded has none, and the output renderer shows
    # such a row with its log line's own clock instead (migration 050 leaves these NULL rather than inventing a time).
    created_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )

    task_run: Mapped["TaskRun"] = relationship(back_populates="output_lines")

    __table_args__ = (Index("ix_output_lines_run_lineno", "task_run_id", "line_number"),)


class StepExecution(Base):
    """Record of each step execution within a task run."""

    __tablename__ = "step_executions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    task_run_id: Mapped[int] = mapped_column(Integer, ForeignKey(_FK_TASK_RUNS_ID), nullable=False, index=True)
    step_name: Mapped[str] = mapped_column(String(50), nullable=False)
    status: Mapped[str] = mapped_column(String(30), nullable=False, default="pending")
    cost_usd: Mapped[Decimal] = mapped_column(Numeric(10, 6), default=Decimal("0"))
    duration_ms: Mapped[int] = mapped_column(Integer, default=0)
    output_summary: Mapped[str | None] = mapped_column(Text)
    gate_check_result: Mapped[str | None] = mapped_column(Text)
    error_message: Mapped[str | None] = mapped_column(Text)
    retry_count: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # One entry per Codex spawn of this step, written at thread.started:
    # {"session_id", "recorded", "model", "cost_source"}. "recorded" flips when a CostRecord covers the spawn
    # (the step finished, or sova.ipc.codex_recovery recovered it from the rollout file), so it is the dedupe
    # key. NULL means the step spawned no Codex session (issue #1395).
    codex_sessions: Mapped[list | None] = mapped_column(JSON(none_as_null=True), nullable=True, default=None)

    task_run: Mapped["TaskRun"] = relationship(back_populates="step_executions")


# FailureRecord.context key set by the workflow engine when it sent the FAILED push for that failure itself.
FAILURE_ANNOUNCED_KEY = "notified"
# TaskRun.assessment_json key set by the workflow engine's _finalize when it records ``done`` and sends the FINISHED
# notice itself, so the dashboard's exit summary does not announce the same finish again (#1663).
FINISH_ANNOUNCED_KEY = "finish_notified"
# TaskRun.assessment_json key set by the workflow engine once the sends of an approval pause's notice completed. The
# dashboard's exit summary announces an ``awaiting_approval`` run itself unless it is set, so a worker that died
# between writing the pause and sending the notice still tells a person the run waits on them (#1663).
PAUSE_ANNOUNCED_KEY = "pause_notified"
# TaskRun.assessment_json key set when a person's approval claims a paused run straight to ``done``: the engine's
# pause notice was the announcement and the approval is the person's own act, so the exit summary of a process that
# exits after the approval announces nothing (#1663).
APPROVAL_CLAIMED_KEY = "approval_claimed"


class FailureRecord(Base):
    """Every failure with full context for observability."""

    __tablename__ = "failure_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    task_run_id: Mapped[int] = mapped_column(Integer, ForeignKey(_FK_TASK_RUNS_ID), nullable=False, index=True)
    step_name: Mapped[str] = mapped_column(String(50), nullable=False)
    failure_type: Mapped[str] = mapped_column(String(50), nullable=False)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    context: Mapped[dict] = mapped_column(JSON, default=dict)
    resolved: Mapped[bool] = mapped_column(Boolean, default=False)
    resolved_by: Mapped[str | None] = mapped_column(String(FAILURE_RESOLVED_BY_MAX_LENGTH))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    task_run: Mapped["TaskRun"] = relationship(back_populates="failure_records")


class CostRecord(Base):
    """Individual LLM invocation cost."""

    __tablename__ = "cost_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    task_run_id: Mapped[int | None] = mapped_column(Integer, ForeignKey(_FK_TASK_RUNS_ID), index=True)
    phase: Mapped[str] = mapped_column(String(50), nullable=False)
    issue: Mapped[str] = mapped_column(String(50), default="")
    model: Mapped[str] = mapped_column(String(255), nullable=False)
    input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    # cache_tokens: sum of cache_read_tokens + cache_write_tokens (denormalized for backward compatibility).
    # NULL in granular fields means cache token data not reported (old records or unsupported provider).
    # Zero cache tokens should be stored as 0, not NULL. Use granular fields for new queries.
    cache_tokens: Mapped[int] = mapped_column(Integer, default=0)
    cache_read_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True, default=None)
    cache_write_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True, default=None)
    # Codex-only breakdown of output_tokens (never a separate addend; see
    # LLMResult.reasoning_output_tokens). NULL means no source in this record
    # reported the figure (every non-Codex row, and any legacy row).
    reasoning_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True, default=None)
    # Agent-session turns as the Claude CLI counts them (num_turns: one per
    # tool result, plus the prompt), summed over the record's calls. NULL
    # means not reported (Codex, API providers, legacy rows), never zero.
    num_turns: Mapped[int | None] = mapped_column(Integer, nullable=True, default=None)
    cost_usd: Mapped[Decimal] = mapped_column(Numeric(10, 6), default=Decimal("0"))
    # Provenance of cost_usd (sova.llm.models.CostSource's value, e.g.
    # "priced"/"estimated"/"subscription"/"unknown"). NULL means legacy (pre-#1128) data
    # or a writer that never set it; distinct from "unknown", which is an
    # explicit, current statement that no trustworthy dollar figure exists.
    cost_source: Mapped[str | None] = mapped_column(String(20), nullable=True, default=None)
    duration_ms: Mapped[int] = mapped_column(Integer, default=0)
    model_selection_reason: Mapped[str | None] = mapped_column(String(200), nullable=True, default=None)
    # Compression accounting. NULL when compression did not run (disabled, below
    # min_chars, or non-compressed/historical rows); 0 when it ran but saved nothing.
    pre_compression_input_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True, default=None)
    tokens_saved: Mapped[int | None] = mapped_column(Integer, nullable=True, default=None)
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    task_run: Mapped["TaskRun | None"] = relationship(back_populates="cost_records")

    @validates("model")
    def _fit_model(self, _key: str, value: str | None) -> str | None:
        """Truncate an ID longer than the column, so one long name never fails the whole step write (#1426)."""
        limit = CostRecord.__table__.c.model.type.length
        if value and len(value) > limit:
            log.warning("cost_record.model_truncated", model=value, length=len(value), limit=limit)
            return value[:limit]
        return value

    __table_args__ = (Index("ix_cost_records_recorded", "recorded_at"),)


class TaskAssessmentRecord(Base):
    """Stored assessment for backlog issues."""

    __tablename__ = "task_assessments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    issue_number: Mapped[str] = mapped_column(String(50), nullable=False)
    project_slug: Mapped[str] = mapped_column(String(100), default="")
    suitability: Mapped[str] = mapped_column(String(30), nullable=False)
    confidence: Mapped[Decimal] = mapped_column(Numeric(4, 3), nullable=False)
    reasoning: Mapped[str] = mapped_column(Text, nullable=False)
    missing_context: Mapped[list] = mapped_column(JSON, default=list)
    estimated_complexity: Mapped[str] = mapped_column(String(30), default="moderate")
    suggested_role: Mapped[str] = mapped_column(String(50), default="developer")
    sub_tasks: Mapped[list] = mapped_column(JSON, default=list)
    assessed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    __table_args__ = (
        Index("ix_task_assessments_issue", "issue_number"),
        Index("ix_task_assessments_suitability", "suitability"),
        Index("ix_assessments_project_slug", "project_slug"),
    )


class IssueLifecycle(Base):
    """Spine connecting all TaskRuns for a single issue journey."""

    __tablename__ = "issue_lifecycles"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    issue_number: Mapped[str] = mapped_column(String(50), nullable=False)
    project_slug: Mapped[str] = mapped_column(String(100), default="")
    current_phase: Mapped[str] = mapped_column(String(30), nullable=False, default="development")
    phase_status: Mapped[str] = mapped_column(String(20), nullable=False, default="pending")
    pr_number: Mapped[int | None] = mapped_column(Integer)
    branch_name: Mapped[str] = mapped_column(String(200), default="")
    total_cost_usd: Mapped[Decimal] = mapped_column(Numeric(10, 6), default=Decimal("0"))
    metadata_json: Mapped[dict | None] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    phases: Mapped[list["LifecyclePhaseRecord"]] = relationship(
        back_populates="lifecycle", order_by="LifecyclePhaseRecord.id"
    )

    @validates("issue_number")
    def _normalize_issue_number(self, _key: str, value: str) -> str:
        return value.lstrip("#").strip() if value else value

    __table_args__ = (
        Index("ix_issue_lifecycles_issue", "issue_number"),
        Index("ix_issue_lifecycles_project", "project_slug"),
    )


class LifecyclePhaseRecord(Base):
    """Tracks each phase execution within a lifecycle."""

    __tablename__ = "lifecycle_phases"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    lifecycle_id: Mapped[int] = mapped_column(Integer, ForeignKey("issue_lifecycles.id"), nullable=False)
    phase: Mapped[str] = mapped_column(String(30), nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="pending")
    task_run_id: Mapped[int | None] = mapped_column(Integer, ForeignKey(_FK_TASK_RUNS_ID), index=True)
    error_message: Mapped[str | None] = mapped_column(Text)
    cost_usd: Mapped[Decimal] = mapped_column(Numeric(10, 6), default=Decimal("0"))
    attempt: Mapped[int] = mapped_column(Integer, default=1)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    lifecycle: Mapped["IssueLifecycle"] = relationship(back_populates="phases")

    __table_args__ = (Index("ix_lifecycle_phases_lifecycle_phase", "lifecycle_id", "phase"),)


class WorkflowDefinition(Base):
    """A saved command DAG defining a custom role."""

    __tablename__ = "workflow_definitions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(100), nullable=False, unique=True)
    description: Mapped[str] = mapped_column(Text, default="")
    graph_json: Mapped[dict] = mapped_column(JSON, nullable=False)
    input_states: Mapped[list] = mapped_column(JSON, default=list)
    output_state: Mapped[str] = mapped_column(String(50), default="")
    version: Mapped[int] = mapped_column(Integer, default=1)
    is_builtin: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )

    __table_args__ = (Index("ix_workflow_definitions_name", "name"),)


class CommandContract(Base):
    """Input/output schema for a command (enables DAG validation)."""

    __tablename__ = "command_contracts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    command_name: Mapped[str] = mapped_column(String(100), nullable=False, unique=True)
    inputs: Mapped[dict] = mapped_column(JSON, default=dict)
    outputs: Mapped[dict] = mapped_column(JSON, default=dict)
    estimated_cost_usd: Mapped[float] = mapped_column(Numeric(10, 4), default=0.0)
    estimated_duration_s: Mapped[int] = mapped_column(Integer, default=60)
    idempotent: Mapped[bool] = mapped_column(Boolean, default=False)
    max_retries: Mapped[int] = mapped_column(Integer, default=0)

    __table_args__ = (Index("ix_command_contracts_name", "command_name"),)


class CodeRabbitEvent(Base):
    """Tracks CodeRabbit review events for rate-limit quota tracking."""

    __tablename__ = "coderabbit_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    pr_number: Mapped[int] = mapped_column(Integer, nullable=False)
    event_type: Mapped[str] = mapped_column(String(30), nullable=False)
    review_id: Mapped[str] = mapped_column(String(100), nullable=False)
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    project_slug: Mapped[str] = mapped_column(String(100), default="")

    __table_args__ = (
        UniqueConstraint("review_id", "project_slug", name="uq_coderabbit_event_review"),
        Index("ix_coderabbit_events_recorded", "recorded_at"),
        Index("ix_coderabbit_events_project", "project_slug"),
    )


class ResourceSampleRecord(Base):
    """Time-series resource measurement for an agent run."""

    __tablename__ = "resource_samples"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    task_run_id: Mapped[int] = mapped_column(Integer, ForeignKey(_FK_TASK_RUNS_ID, ondelete="CASCADE"), nullable=False)
    sampled_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    cpu_percent: Mapped[float | None] = mapped_column(Numeric(8, 2))
    memory_rss_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    memory_vms_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    io_read_bytes: Mapped[int | None] = mapped_column(Integer)
    io_write_bytes: Mapped[int | None] = mapped_column(Integer)
    num_children: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    num_threads: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    task_run: Mapped["TaskRun"] = relationship(back_populates="resource_samples")

    __table_args__ = (Index("ix_resource_samples_run_time", "task_run_id", "sampled_at"),)


class ResourceSummaryRecord(Base):
    """Aggregated resource summary for an agent run (one per TaskRun)."""

    __tablename__ = "resource_summaries"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    task_run_id: Mapped[int] = mapped_column(
        Integer, ForeignKey(_FK_TASK_RUNS_ID, ondelete="CASCADE"), nullable=False, unique=True
    )
    sample_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    # NULL for a run with no CPU reading (it ended before its second sample), never 0.0.
    peak_cpu_percent: Mapped[float | None] = mapped_column(Numeric(8, 2))
    avg_cpu_percent: Mapped[float | None] = mapped_column(Numeric(8, 2))
    peak_memory_rss_bytes: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    peak_memory_vms_bytes: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    total_io_read_bytes: Mapped[int | None] = mapped_column(Integer)
    total_io_write_bytes: Mapped[int | None] = mapped_column(Integer)
    peak_num_threads: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    energy_wh: Mapped[float | None] = mapped_column(Numeric(10, 4))
    co2_grams: Mapped[float | None] = mapped_column(Numeric(10, 4))
    chip_name: Mapped[str | None] = mapped_column(String(128))
    tdp_watts: Mapped[float | None] = mapped_column(Numeric(8, 2))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    task_run: Mapped["TaskRun"] = relationship(back_populates="resource_summary")


class ActionFeedback(Base):
    """User feedback on PR action suggestions from the dual-evaluation experiment.

    Stores both the deterministic system's choice and the LLM's suggestion so
    disagreements can be analyzed to improve the deterministic model over time.
    user_choice is null until the user responds; null rows are valid (suggestion
    shown but user never clicked).
    """

    __tablename__ = "action_feedback"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    pr_number: Mapped[int] = mapped_column(Integer, nullable=False)
    issue_number: Mapped[str | None] = mapped_column(String(50), nullable=True)
    project_slug: Mapped[str] = mapped_column(String(100), default="")
    deterministic_state: Mapped[str] = mapped_column(String(50), nullable=False)
    deterministic_action_id: Mapped[str] = mapped_column(String(50), nullable=False)
    llm_action_id: Mapped[str] = mapped_column(String(50), nullable=False)
    llm_reasoning: Mapped[str] = mapped_column(Text, nullable=False, default="")
    user_choice: Mapped[str | None] = mapped_column(String(50), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    feedback_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        Index("ix_action_feedback_pr", "pr_number"),
        Index("ix_action_feedback_project_state", "project_slug", "deterministic_state"),
    )


class OversightRunStatus(StrEnum):
    """Status values for oversight agent wake cycles."""

    RUNNING = "running"
    DONE = "done"
    ERROR = "error"


class OversightRun(Base):
    """Record of each oversight agent wake cycle."""

    __tablename__ = "oversight_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default=OversightRunStatus.RUNNING)
    cycle_number: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    duration_ms: Mapped[int | None] = mapped_column(Integer)
    error: Mapped[str | None] = mapped_column(Text)
    snapshot_json: Mapped[dict | None] = mapped_column(JSON)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    findings: Mapped[list["OversightFinding"]] = relationship(back_populates="run", lazy="raise")

    __table_args__ = (
        Index("ix_oversight_runs_status", "status"),
        Index("ix_oversight_runs_started", "started_at"),
    )


class OversightFinding(Base):
    """Individual finding produced by the oversight analysis step."""

    __tablename__ = "oversight_findings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(String(36), ForeignKey("oversight_runs.id"), nullable=False)
    title: Mapped[str] = mapped_column(String(300), nullable=False)
    scope: Mapped[str] = mapped_column(String(20), nullable=False, default="global")
    severity: Mapped[str] = mapped_column(String(20), nullable=False, default="info")
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    recommendation: Mapped[str] = mapped_column(Text, nullable=False, default="")
    confidence: Mapped[float] = mapped_column(Numeric(4, 3), nullable=False, default=0.5)
    project_slug: Mapped[str] = mapped_column(String(100), default="")
    dismissed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    github_issue_number: Mapped[int | None] = mapped_column(Integer, nullable=True, default=None)
    fingerprint: Mapped[str | None] = mapped_column(String(16), nullable=True, default=None)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    run: Mapped["OversightRun"] = relationship(back_populates="findings", lazy="raise")

    __table_args__ = (
        Index("ix_oversight_findings_run", "run_id"),
        Index("ix_oversight_findings_title", "title"),
        Index("ix_oversight_findings_scope", "scope"),
        Index("ix_oversight_findings_created", "created_at"),
        Index("ix_oversight_findings_fingerprint", "fingerprint"),
    )


class PRQueueStatus(StrEnum):
    """Status values of ``PRCreationQueue`` rows."""

    PENDING = "pending"
    CREATING = "creating"
    CREATED = "created"
    FAILED = "failed"
    CANCELLED = "cancelled"


class PRCreationQueue(Base):
    """Old rows only: nothing writes this table since PRs stopped waiting for CodeRabbit (issue #1811)."""

    __tablename__ = "pr_creation_queue"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    task_run_id: Mapped[int] = mapped_column(Integer, ForeignKey(_FK_TASK_RUNS_ID), nullable=False)
    issue_number: Mapped[str | None] = mapped_column(String(50), nullable=True)
    title: Mapped[str] = mapped_column(String(500), nullable=False)
    body: Mapped[str] = mapped_column(Text, nullable=False)
    base_branch: Mapped[str] = mapped_column(String(200), nullable=False)
    head_branch: Mapped[str] = mapped_column(String(200), nullable=False)
    repo: Mapped[str] = mapped_column(String(200), nullable=False, default="")
    github_user: Mapped[str] = mapped_column(String(100), nullable=False, default="")
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="pending")
    pr_number: Mapped[int | None] = mapped_column(Integer)
    pr_url: Mapped[str | None] = mapped_column(String(500))
    error_message: Mapped[str | None] = mapped_column(Text)
    project_slug: Mapped[str] = mapped_column(String(100), default="")
    enqueued_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    processed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    __table_args__ = (
        Index("ix_pr_queue_status", "status"),
        Index("ix_pr_queue_task_run", "task_run_id"),
        Index("ix_pr_queue_enqueued", "enqueued_at"),
        Index("ix_pr_queue_project_status_enqueued", "project_slug", "status", "enqueued_at"),
    )


class TelemetryEvent(Base):
    """Ingested telemetry from remote SOVA instances."""

    __tablename__ = "telemetry_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    machine_id: Mapped[str] = mapped_column(String(100), nullable=False)
    run_id: Mapped[str] = mapped_column(String(100), nullable=False)
    project_slug: Mapped[str] = mapped_column(String(100), nullable=False)
    role: Mapped[str] = mapped_column(String(50), nullable=False)
    status: Mapped[str] = mapped_column(String(30), nullable=False)
    issue_number: Mapped[str | None] = mapped_column(String(50), nullable=True)
    pr_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cost_usd: Mapped[Decimal] = mapped_column(Numeric(10, 6), nullable=False, default=Decimal(0))
    duration_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    step_outcomes: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    run_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    received_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    __table_args__ = (
        UniqueConstraint("machine_id", "run_id", name="uq_telemetry_machine_run"),
        Index("ix_telemetry_events_machine", "machine_id"),
        Index("ix_telemetry_events_project", "project_slug"),
        Index("ix_telemetry_events_received", "received_at"),
    )


class SupervisorDecision(Base):
    """Append-only log of supervisor daemon decisions for diagnostics."""

    __tablename__ = "supervisor_decisions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    project_slug: Mapped[str] = mapped_column(String(100), default="")
    component: Mapped[str] = mapped_column(String(50), nullable=False)
    event_type: Mapped[str] = mapped_column(String(30), nullable=False)
    issue_number: Mapped[str | None] = mapped_column(String(50), nullable=True)
    action: Mapped[str] = mapped_column(String(50), nullable=False, default="")
    detail: Mapped[str] = mapped_column(Text, nullable=False, default="")
    metadata_json: Mapped[dict | None] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    __table_args__ = (
        Index("ix_supervisor_decisions_project", "project_slug"),
        Index("ix_supervisor_decisions_component", "component"),
        Index("ix_supervisor_decisions_created", "created_at"),
        Index("ix_supervisor_decisions_event_type", "event_type"),
    )


class PREvent(Base):
    """Append-only log of PR lifecycle events for metrics computation."""

    __tablename__ = "pr_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    pr_number: Mapped[int] = mapped_column(Integer, nullable=False)
    repo: Mapped[str] = mapped_column(String(200), nullable=False)
    event_type: Mapped[str] = mapped_column(String(30), nullable=False)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    actor: Mapped[str] = mapped_column(String(100), nullable=False, default="")
    metadata_json: Mapped[dict | None] = mapped_column(JSON)
    project_slug: Mapped[str] = mapped_column(String(100), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    __table_args__ = (
        UniqueConstraint("pr_number", "repo", "event_type", "timestamp", name="uq_pr_events_dedup"),
        Index("ix_pr_events_pr_repo", "pr_number", "repo"),
        Index("ix_pr_events_timestamp", "timestamp"),
        Index("ix_pr_events_project", "project_slug"),
    )


class ProjectSetting(Base):
    """Key-value store for DB-backed project configuration."""

    __tablename__ = "project_settings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    key: Mapped[str] = mapped_column(String(200), nullable=False)
    value: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        server_default=sa_func.now(),
    )

    __table_args__ = (Index("ix_project_settings_key", "key", unique=True),)


class MergeQueueEntry(Base):
    """Tracks PRs enqueued in GitHub merge queues for post-merge cleanup.

    Created when a merge-role agent exits while the PR is still in the queue.
    The MergeQueueMonitor background service polls these entries and triggers
    cleanup (branch deletion, issue state transition) when the PR merges.
    """

    __tablename__ = "merge_queue_entries"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    pr_number: Mapped[int] = mapped_column(Integer, nullable=False)
    repo: Mapped[str] = mapped_column(String(200), nullable=False)
    issue_number: Mapped[str | None] = mapped_column(String(50), nullable=True)
    project_dir: Mapped[str] = mapped_column(String(500), nullable=False)
    enqueued_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    task_run_id: Mapped[int | None] = mapped_column(Integer, ForeignKey(_FK_TASK_RUNS_ID), nullable=True)
    status: Mapped[str] = mapped_column(String(30), nullable=False, default="queued")
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    github_user: Mapped[str] = mapped_column(String(100), default="")
    branch_name: Mapped[str] = mapped_column(String(300), default="")

    __table_args__ = (
        Index("ix_merge_queue_status", "status"),
        Index("ix_merge_queue_pr_repo", "pr_number", "repo"),
    )


class FeedEventRecord(Base):
    """Persisted activity feed event for the chat-style cockpit timeline.

    The in-memory ring buffer in ``FeedService`` still drives SSE fan-out;
    these records give the feed durable history that survives page reloads
    and server restarts, and back the backward-pagination (infinite scroll)
    of the chat timeline.
    """

    __tablename__ = "feed_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    severity: Mapped[str] = mapped_column(String(16), nullable=False, default="info")
    title: Mapped[str] = mapped_column(String(500), nullable=False)
    detail: Mapped[str | None] = mapped_column(Text, nullable=True)
    category: Mapped[str] = mapped_column(String(64), nullable=False, default="system")
    metadata_json: Mapped[dict | None] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    __table_args__ = (Index("ix_feed_events_created", "created_at"),)


class BudgetOverride(Base):
    """Audit record for per-issue budget override confirmations.

    Created when a user clicks "Override" in the budget confirmation modal,
    re-invoking start_agent with force=True. Stores spend vs. limit at the
    time of override for auditability.
    """

    __tablename__ = "budget_overrides"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    issue_number: Mapped[str] = mapped_column(String(50), nullable=False)
    task_run_id: Mapped[int] = mapped_column(Integer, ForeignKey(_FK_TASK_RUNS_ID), nullable=False)
    spend_usd: Mapped[Decimal] = mapped_column(Numeric(10, 6), nullable=False)
    limit_usd: Mapped[Decimal] = mapped_column(Numeric(10, 6), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    __table_args__ = (
        Index("ix_budget_overrides_issue", "issue_number"),
        Index("ix_budget_overrides_created", "created_at"),
    )


class PrRetro(Base):
    """Per merged PR: which recorded rules its review findings repeat (``sova retro``, issue #744).

    ``findings`` holds every classified finding, matched or not, so a row can be audited; a finding whose
    ``same_as`` names an earlier round's finding is a re-raise and counts once, as that first occurrence.
    ``kinds_digest`` identifies the rule list the findings were matched against, so a report can tell rows
    classified against different rules apart.
    """

    __tablename__ = "pr_retros"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    pr_number: Mapped[int] = mapped_column(Integer, nullable=False)
    merged_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    recorded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc)
    )
    review_rounds: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    address_cycles: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    cost_usd: Mapped[Decimal] = mapped_column(Numeric(10, 6), nullable=False, default=Decimal("0"))
    classify_cost_usd: Mapped[Decimal] = mapped_column(Numeric(10, 6), nullable=False, default=Decimal("0"))
    classify_model: Mapped[str] = mapped_column(String(100), nullable=False, default="")
    findings_by_severity: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    kinds_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    kinds_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    findings: Mapped[list] = mapped_column(JSON, nullable=False, default=list)

    __table_args__ = (
        UniqueConstraint("pr_number", name="uq_pr_retros_pr_number"),
        Index("ix_pr_retros_merged_at", "merged_at"),
    )


class ConversationStatus(StrEnum):
    """Whether a conversation shows as a tab (open) or only under Past conversations (closed)."""

    OPEN = "open"
    CLOSED = "closed"


class MessageStatus(StrEnum):
    """Lifecycle of one conversation message; a user message is always ``done``."""

    RUNNING = "running"
    DONE = "done"
    STOPPED = "stopped"
    FAILED = "failed"


class Conversation(Base):
    """A feed-panel conversation: read-only agent turns about one project (issue #1544).

    Never a ``TaskRun``: a turn is kept out of run history and the feed. ``project_dir`` binds the conversation to
    the project it was opened in, so a multi-project server resolves every later call from the row, never from
    ambient state. ``session_ref`` is the runtime's own session id from the last turn, empty when the runtime
    cannot continue one (the transcript is replayed instead).
    """

    __tablename__ = "conversations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    project_dir: Mapped[str] = mapped_column(String(1000), nullable=False, default="")
    title: Mapped[str] = mapped_column(String(200), nullable=False, default="")
    issue_number: Mapped[str | None] = mapped_column(String(50), nullable=True, default=None)
    runtime: Mapped[str] = mapped_column(String(50), nullable=False, default="")
    session_ref: Mapped[str] = mapped_column(String(200), nullable=False, default="")
    status: Mapped[str] = mapped_column(String(20), nullable=False, default=ConversationStatus.OPEN)
    total_cost_usd: Mapped[Decimal] = mapped_column(Numeric(10, 6), nullable=False, default=Decimal("0"))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc)
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc)
    )

    messages: Mapped[list[ConversationMessage]] = relationship(
        back_populates="conversation", cascade=_CASCADE_ALL_DELETE_ORPHAN
    )
    proposals: Mapped[list[ConversationProposal]] = relationship(
        back_populates="conversation", cascade=_CASCADE_ALL_DELETE_ORPHAN
    )

    __table_args__ = (Index("ix_conversations_project_status", "project_dir", "status"),)


class ConversationMessage(Base):
    """One message of a conversation: the user's question or an agent turn's answer, with its cost."""

    __tablename__ = "conversation_messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    conversation_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False
    )
    role: Mapped[str] = mapped_column(String(20), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False, default="")
    # Tool lines the turn showed ("[sova_status]"), in order; kept so a reload shows them too.
    tools: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default=MessageStatus.DONE)
    error: Mapped[str] = mapped_column(Text, nullable=False, default="")
    cost_usd: Mapped[Decimal] = mapped_column(Numeric(10, 6), nullable=False, default=Decimal("0"))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc)
    )

    conversation: Mapped[Conversation] = relationship(back_populates="messages")

    __table_args__ = (
        Index("ix_conversation_messages_conversation_id", "conversation_id"),
        Index("ix_conversation_messages_status", "status"),
        Index("ix_conversation_messages_created_at", "created_at"),
    )


class ProposalStatus(StrEnum):
    """Lifecycle of a proposed conversation action. Only ``pending`` may be confirmed or dismissed, and only a
    compare-and-set from ``pending`` to ``executing`` starts a confirm, so a proposal executes at most once."""

    PENDING = "pending"
    EXECUTING = "executing"
    EXECUTED = "executed"
    FAILED = "failed"
    DISMISSED = "dismissed"


class ConversationProposal(Base):
    """An action a conversation turn proposed (``sova_propose_action``) and the user's decision (issue #1545).

    ``params`` are the registry's normalized params and ``preview`` the ``Preview.to_dict()`` the card shows; a
    confirm whose recomputed preview differs stores the new one here and stays ``pending`` with ``notice`` saying
    so. ``outcome`` is the server's reason for a failure, ``result`` and ``warning`` what an executed action did.
    ``message_id`` is the answer of the turn that proposed it, so the card is shown under that answer.
    """

    __tablename__ = "conversation_proposals"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    conversation_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False
    )
    message_id: Mapped[int | None] = mapped_column(Integer, nullable=True, default=None)
    kind: Mapped[str] = mapped_column(String(50), nullable=False)
    params: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    reason: Mapped[str] = mapped_column(Text, nullable=False, default="")
    preview: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default=ProposalStatus.PENDING)
    notice: Mapped[str] = mapped_column(Text, nullable=False, default="")
    outcome: Mapped[str] = mapped_column(Text, nullable=False, default="")
    result: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    warning: Mapped[str] = mapped_column(Text, nullable=False, default="")
    decided_by: Mapped[str] = mapped_column(String(100), nullable=False, default="")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc)
    )
    decided_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True, default=None)

    conversation: Mapped[Conversation] = relationship(back_populates="proposals")

    __table_args__ = (
        Index("ix_conversation_proposals_conversation_id", "conversation_id"),
        Index("ix_conversation_proposals_status", "status"),
    )


# Wide enough for a Google Calendar event id (up to 1024 characters) behind the "gcal:" prefix.
DISMISSED_ITEM_ID_MAX = 1100
DISMISSED_PROVIDER_MAX = 50


class DismissedItem(Base):
    """A briefing item the user dismissed, hidden from the briefing until ``expires_at`` (issue #390).

    One row per item (``item_id`` is unique): dismissing it again moves both timestamps forward. ``provider`` is the
    provider that showed the item, or the id's prefix when no briefing this process generated showed it. Expired rows
    are deleted by the next dismiss, so the table holds roughly one expiry window of dismissals.
    """

    __tablename__ = "dismissed_items"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    item_id: Mapped[str] = mapped_column(String(DISMISSED_ITEM_ID_MAX), nullable=False)
    provider: Mapped[str] = mapped_column(String(DISMISSED_PROVIDER_MAX), nullable=False)
    dismissed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc)
    )
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    __table_args__ = (Index("ix_dismissed_items_item_id", "item_id", unique=True),)
