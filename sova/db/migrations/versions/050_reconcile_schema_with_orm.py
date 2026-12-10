"""Reconcile the migrated schema with the ORM, and index task_runs for run-history filters (issue #1678).

Every real install is built by this chain and every test database by create_all, and the two had drifted: four
foreign keys the ORM declares were never created, 46 columns the ORM declares NOT NULL were nullable, three columns
were narrower in the ORM, task_runs carried a duplicate and an unused index, and the two task_assessments indexes
had one name in the chain and another in create_all builds. This revision:

- clears every row a foreign key would reject, the existing keys' as well as the new ones' (deletes an orphan whose
  reference cannot be NULL or whose key cascades, such as a step execution or output line of a missing run, and
  sets the reference to NULL otherwise, such as a cost record's run id or a run's lifecycle id), then creates the
  four foreign keys;
- backfills each NULL with the ORM's default for the column, then makes the column NOT NULL; a missing creation time
  gets the fixed epoch 1970-01-01 rather than the upgrade time, so the row keeps sorting where its NULL did (oldest on
  SQLite) and is not mistaken for a recent one;
- widens failure_records.failure_type, failure_records.resolved_by and task_assessments.estimated_complexity wherever
  they are narrower than the model (the chain already built them at these widths; create_all builds did not);
- adds ix_task_runs_pr_number and ix_task_runs_issue_role_status, and drops ix_task_runs_issue (a prefix of the new
  composite), ix_task_runs_workflow (a duplicate of ix_task_runs_workflow_definition_id) and ix_task_runs_run_label
  (no query filters on run_label);
- renames ix_assessments_issue and ix_assessments_suitability, which a create_all build made, to the chain's
  ix_task_assessments_issue and ix_task_assessments_suitability, now the model's names too.

Every step first reflects what the database already has, so a table that needs nothing is not rebuilt and a re-run
changes nothing. That also makes it a no-op on a database create_all built with the 050 shape (the self-healing
fallback, PostgreSQL today); one built before 050 gets only the three widenings and the task_runs and
task_assessments index changes.

On SQLite the rebuilt tables are dropped and recreated, and with PRAGMA foreign_keys=ON that DROP of task_runs would
cascade into its children and silently delete run history, so both directions refuse to run with enforcement on
(the pragma cannot be changed inside the migration's transaction). SOVA's own runner leaves it off during migrations.

Revision ID: 050
Revises: 049
Create Date: 2026-12-10
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import sqlalchemy as sa
from alembic import op

from sova.utils.logging import get_logger

revision: str = "050"
down_revision: str = "049"
branch_labels: str | None = None
depends_on: str | None = None

log = get_logger(component="db.migration.050")

# Only used to name an unnamed foreign key reflected off a create_all-built table, so the downgrade can drop it
# (migration 040 explains the technique). The keys this revision creates already carry the same names.
_NAMING_CONVENTION = {"fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s"}


# The backfill for a missing creation time: no time related to the row is recorded, and the upgrade time would make
# an old row look like the newest one (a feed event sorted first, a queued PR sent to the back of the queue).
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def _created_at() -> sa.ColumnElement:
    # Runs after the same table's created_at backfill (dict order below), so it is never NULL by then.
    return sa.column("created_at")


_STR, _INT, _NUM, _BOOL, _JSON, _TS = sa.String(), sa.Integer(), sa.Numeric(), sa.Boolean(), sa.JSON(), sa.DateTime()

# table -> column -> (type to bind the backfill with, backfill value or a callable building a SQL expression).
# The values are the ORM's Python defaults, except _EPOCH for a creation time (see above); cost_records.model and
# task_assessments.reasoning have none. output_lines.created_at is absent: the model keeps it nullable, since the
# output renderer shows a row with no write time by its log line's own clock.
_NOT_NULL: dict[str, dict[str, tuple[sa.types.TypeEngine, Any]]] = {
    "budget_overrides": {"created_at": (_TS, _EPOCH)},
    "coderabbit_events": {"project_slug": (_STR, "")},
    "command_contracts": {
        "estimated_cost_usd": (_NUM, 0),
        "estimated_duration_s": (_INT, 60),
        "idempotent": (_BOOL, False),
        "inputs": (_JSON, {}),
        "max_retries": (_INT, 0),
        "outputs": (_JSON, {}),
    },
    "cost_records": {
        "cache_tokens": (_INT, 0),
        "duration_ms": (_INT, 0),
        "input_tokens": (_INT, 0),
        "issue": (_STR, ""),
        "model": (_STR, "unknown"),
        "output_tokens": (_INT, 0),
    },
    "failure_records": {"context": (_JSON, {}), "resolved": (_BOOL, False)},
    "feed_events": {"created_at": (_TS, _EPOCH)},
    "issue_lifecycles": {
        "branch_name": (_STR, ""),
        "created_at": (_TS, _EPOCH),
        "project_slug": (_STR, ""),
        "total_cost_usd": (_NUM, 0),
        "updated_at": (_TS, _created_at),
    },
    "lifecycle_phases": {"attempt": (_INT, 1), "cost_usd": (_NUM, 0)},
    "merge_queue_entries": {"branch_name": (_STR, ""), "github_user": (_STR, "")},
    "pr_creation_queue": {"enqueued_at": (_TS, _EPOCH), "project_slug": (_STR, "")},
    "step_executions": {"duration_ms": (_INT, 0)},
    "task_assessments": {
        "estimated_complexity": (_STR, "moderate"),
        "missing_context": (_JSON, []),
        "project_slug": (_STR, ""),
        "reasoning": (_STR, ""),
        "sub_tasks": (_JSON, []),
        "suggested_role": (_STR, "developer"),
    },
    "task_runs": {
        "branch_name": (_STR, ""),
        "project_slug": (_STR, ""),
        "run_label": (_STR, ""),
        "worktree_path": (_STR, ""),
    },
    "workflow_definitions": {
        "created_at": (_TS, _EPOCH),
        "description": (_STR, ""),
        "input_states": (_JSON, []),
        "is_builtin": (_BOOL, False),
        "output_state": (_STR, ""),
        "updated_at": (_TS, _created_at),
        "version": (_INT, 1),
    },
}

# table -> (column, referred table) of the foreign keys this revision creates.
_FOREIGN_KEYS: dict[str, tuple[str, str]] = {
    "step_executions": ("task_run_id", "task_runs"),
    "failure_records": ("task_run_id", "task_runs"),
    "cost_records": ("task_run_id", "task_runs"),
    "task_runs": ("lifecycle_id", "issue_lifecycles"),
}

# Every foreign key the model declares, with what to do with a row whose referred row is missing: "delete" when the
# column is NOT NULL or the key cascades, "set_null" otherwise. All of them are cleared, not only the four above, so
# the upgraded database passes PRAGMA foreign_key_check: rows written while SQLite did not enforce keys (the real
# database held 50 such rows on existing keys, all for one missing run) are cleared too.
_ORPHAN_RULES: tuple[tuple[str, str, str, str], ...] = (
    ("budget_overrides", "task_run_id", "task_runs", "delete"),
    ("conversation_messages", "conversation_id", "conversations", "delete"),
    ("conversation_proposals", "conversation_id", "conversations", "delete"),
    ("cost_records", "task_run_id", "task_runs", "set_null"),
    ("failure_records", "task_run_id", "task_runs", "delete"),
    ("lifecycle_phases", "lifecycle_id", "issue_lifecycles", "delete"),
    ("lifecycle_phases", "task_run_id", "task_runs", "set_null"),
    ("merge_queue_entries", "task_run_id", "task_runs", "set_null"),
    ("output_lines", "task_run_id", "task_runs", "delete"),
    ("oversight_findings", "run_id", "oversight_runs", "delete"),
    ("pr_creation_queue", "task_run_id", "task_runs", "delete"),
    ("resource_samples", "task_run_id", "task_runs", "delete"),
    ("resource_summaries", "task_run_id", "task_runs", "delete"),
    ("step_executions", "task_run_id", "task_runs", "delete"),
    ("task_runs", "lifecycle_id", "issue_lifecycles", "set_null"),
    ("task_runs", "workflow_definition_id", "workflow_definitions", "set_null"),
)

# table -> column -> width the model declares.
_WIDTHS: dict[str, dict[str, int]] = {
    "failure_records": {"failure_type": 50, "resolved_by": 100},
    "task_assessments": {"estimated_complexity": 30},
}

# table -> index name -> columns.
_ADDED_INDEXES: dict[str, dict[str, list[str]]] = {
    "task_runs": {
        "ix_task_runs_pr_number": ["pr_number"],
        "ix_task_runs_issue_role_status": ["issue_number", "role", "status"],
    },
    "task_assessments": {
        "ix_task_assessments_issue": ["issue_number"],
        "ix_task_assessments_suitability": ["suitability"],
    },
}
_DROPPED_INDEXES: dict[str, dict[str, list[str]]] = {
    "task_runs": {
        "ix_task_runs_issue": ["issue_number"],
        "ix_task_runs_workflow": ["workflow_definition_id"],
        "ix_task_runs_run_label": ["run_label"],
    },
    "task_assessments": {
        "ix_assessments_issue": ["issue_number"],
        "ix_assessments_suitability": ["suitability"],
    },
}
# The downgrade restores task_runs' indexes only. The task_assessments names are the chain's own before 050 as well,
# and whether a database once carried the create_all names is not recorded.
_DOWNGRADE_INDEX_TABLES = ("task_runs",)


def _fk_name(table: str, column: str, referred: str) -> str:
    return _NAMING_CONVENTION["fk"] % {"table_name": table, "column_0_name": column, "referred_table_name": referred}


def _find_fk(inspector: sa.Inspector, table: str, column: str, referred: str) -> dict | None:
    for fk in inspector.get_foreign_keys(table):
        if fk.get("constrained_columns") == [column] and fk.get("referred_table") == referred:
            return fk
    return None


def _clear_orphans(table: str, column: str, referred: str, action: str) -> None:
    """Delete or detach rows whose reference is missing, so every foreign key accepts every existing row."""
    # Untyped: oversight_findings.run_id is a string, the other references integers.
    child = sa.table(table, sa.column(column))
    parent = sa.table(referred, sa.column("id"))
    orphan = sa.and_(child.c[column].is_not(None), ~sa.exists().where(parent.c.id == child.c[column]))
    if action == "delete":
        statement = sa.delete(child).where(orphan)
    else:
        statement = sa.update(child).where(orphan).values({column: None})
    count = op.get_bind().execute(statement).rowcount
    if count:
        log.warning("db.migration_050.orphans_cleared", table=table, column=column, action=action, rows=count)


def _clear_all_orphans() -> None:
    inspector = sa.inspect(op.get_bind())
    tables = set(inspector.get_table_names())
    columns = {t: {c["name"] for c in inspector.get_columns(t)} for t in tables}
    for table, column, referred, action in _ORPHAN_RULES:
        if table in tables and referred in tables and column in columns[table]:
            _clear_orphans(table, column, referred, action)


def _backfill(table: str, column: str, type_: sa.types.TypeEngine, value: Any) -> None:
    target = sa.table(table, sa.column(column, type_))
    fill = value() if callable(value) else value
    statement = sa.update(target).where(target.c[column].is_(None)).values({column: fill})
    count = op.get_bind().execute(statement).rowcount
    if count:
        log.warning("db.migration_050.nulls_backfilled", table=table, column=column, rows=count)


def _upgrade_table(inspector: sa.Inspector, table: str, tables: set[str]) -> None:
    columns = {c["name"]: c for c in inspector.get_columns(table)}
    changes: dict[str, dict[str, Any]] = {}
    for column in _NOT_NULL.get(table, {}):
        if column in columns and columns[column]["nullable"]:
            changes.setdefault(column, {})["nullable"] = False
    for column, width in _WIDTHS.get(table, {}).items():
        if column in columns and (getattr(columns[column]["type"], "length", None) or 0) < width:
            changes.setdefault(column, {})["type_"] = sa.String(width)
    fk = _FOREIGN_KEYS.get(table)
    # A partial schema (missing column or referred table) is skipped like 041 skips one: create_all completes it.
    add_fk = (
        fk is not None and fk[0] in columns and fk[1] in tables and _find_fk(inspector, table, fk[0], fk[1]) is None
    )
    if not changes and not add_fk:
        return

    for column, change in changes.items():
        if "nullable" in change:
            _backfill(table, column, *_NOT_NULL[table][column])
    # Batch mode (docs/database-guidelines.md): SQLite rebuilds the table, other dialects ALTER it in place.
    with op.batch_alter_table(table) as batch_op:
        for column, change in changes.items():
            batch_op.alter_column(
                column,
                existing_type=columns[column]["type"],
                existing_nullable=columns[column]["nullable"],
                **change,
            )
        if add_fk:
            batch_op.create_foreign_key(_fk_name(table, fk[0], fk[1]), fk[1], [fk[0]], ["id"])


def _sync_indexes(table: str, create: dict[str, list[str]], drop: dict[str, list[str]]) -> None:
    inspector = sa.inspect(op.get_bind())
    if not inspector.has_table(table):
        return
    present = {i["name"] for i in inspector.get_indexes(table)}
    existing_columns = {c["name"] for c in inspector.get_columns(table)}
    for name, columns in create.items():
        if name not in present and set(columns) <= existing_columns:
            op.create_index(name, table, columns)
    for name in drop:
        if name in present:
            op.drop_index(name, table_name=table)


def _refuse_enforced_foreign_keys() -> None:
    """Stop before any change when SQLite enforces foreign keys on this connection.

    A batch rebuild drops the original table, and with enforcement on, dropping task_runs runs an implicit DELETE
    that cascades into output_lines, resource_samples and the other ON DELETE CASCADE children. The pragma is a
    no-op inside a transaction, so the migration cannot turn it off itself.
    """
    bind = op.get_bind()
    if bind.dialect.name == "sqlite" and bind.exec_driver_sql("PRAGMA foreign_keys").scalar():
        raise RuntimeError(
            "Migration 050 rebuilds SQLite tables and refuses to run with PRAGMA foreign_keys=ON, which would "
            "cascade the rebuild's DROP TABLE into child rows and delete run history. Run it on a connection "
            "with foreign_keys=OFF (SOVA's own migration runner does)."
        )


def _tables_in_scope() -> list[str]:
    return sorted(set(_NOT_NULL) | set(_FOREIGN_KEYS) | set(_WIDTHS))


def upgrade() -> None:
    _refuse_enforced_foreign_keys()
    _clear_all_orphans()
    for table in _tables_in_scope():
        # A fresh inspector per table: the previous table's rebuild left the cached reflection stale.
        inspector = sa.inspect(op.get_bind())
        tables = set(inspector.get_table_names())
        if table in tables:
            _upgrade_table(inspector, table, tables)
    for table in _ADDED_INDEXES:
        _sync_indexes(table, create=_ADDED_INDEXES[table], drop=_DROPPED_INDEXES[table])


def _downgrade_table(inspector: sa.Inspector, table: str) -> None:
    columns = {c["name"]: c for c in inspector.get_columns(table)}
    relax = [c for c in _NOT_NULL.get(table, {}) if c in columns and not columns[c]["nullable"]]
    fk_spec = _FOREIGN_KEYS.get(table)
    fk = _find_fk(inspector, table, fk_spec[0], fk_spec[1]) if fk_spec else None
    if not relax and fk is None:
        return
    # The convention only matters when an unnamed key is dropped; otherwise it would rename other unnamed keys.
    naming = {"naming_convention": _NAMING_CONVENTION} if fk is not None else {}
    with op.batch_alter_table(table, **naming) as batch_op:
        if fk is not None:
            batch_op.drop_constraint(fk.get("name") or _fk_name(table, fk_spec[0], fk_spec[1]), type_="foreignkey")
        for column in relax:
            batch_op.alter_column(column, existing_type=columns[column]["type"], nullable=True)


def downgrade() -> None:
    # Widths stay: a chain-built database already had them before 050, and an earlier narrower width is not known.
    # Backfilled values stay too: nothing records which rows were NULL. Cleared orphans are not restored either.
    _refuse_enforced_foreign_keys()
    for table in _DOWNGRADE_INDEX_TABLES:
        _sync_indexes(table, create=_DROPPED_INDEXES[table], drop=_ADDED_INDEXES[table])
    for table in _tables_in_scope():
        inspector = sa.inspect(op.get_bind())
        if inspector.has_table(table):
            _downgrade_table(inspector, table)
