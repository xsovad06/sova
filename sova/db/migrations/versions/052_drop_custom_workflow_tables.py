"""Drop the custom workflow tables: workflow_definitions, command_contracts and task_runs.workflow_definition_id.

Custom workflows (custom roles and the DAG that ran them) were removed (issue #1815), so nothing reads or writes
these any more. Stored workflow definitions are not exported: their count and names are logged at WARNING, and on
SQLite the backup SOVA takes before a migration still holds them. Every task_runs row is kept, without its link to a
definition. The downgrade recreates the tables and the column empty, in the shape revision 051 left them.

On SQLite dropping the column rebuilds task_runs. With PRAGMA foreign_keys=ON the rebuild's DROP TABLE would cascade
into its children and delete run history, so both directions refuse to run with enforcement on, as revision 050 does.

Revision ID: 052
Revises: 051
Create Date: 2026-12-28
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

from sova.utils.logging import get_logger

revision: str = "052"
down_revision: str = "051"
branch_labels: str | None = None
depends_on: str | None = None

log = get_logger(component="db.migration.052")

_RUNS = "task_runs"
_DEFINITIONS = "workflow_definitions"
_CONTRACTS = "command_contracts"
_COLUMN = "workflow_definition_id"
_INDEX = "ix_task_runs_workflow_definition_id"
_FK_NAME = "fk_task_runs_workflow_definition"


def _refuse_enforced_foreign_keys() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "sqlite" and bind.exec_driver_sql("PRAGMA foreign_keys").scalar():
        raise RuntimeError(
            "Migration 052 rebuilds task_runs and refuses to run with PRAGMA foreign_keys=ON, which would cascade "
            "the rebuild's DROP TABLE into child rows and delete run history. Run it on a connection with "
            "foreign_keys=OFF (SOVA's own migration runner does)."
        )


def _has_column(inspector: sa.Inspector) -> bool:
    return inspector.has_table(_RUNS) and _COLUMN in {c["name"] for c in inspector.get_columns(_RUNS)}


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if inspector.has_table(_DEFINITIONS):
        names = list(bind.execute(sa.select(sa.column("name")).select_from(sa.table(_DEFINITIONS))).scalars())
        if names:
            log.warning("db.workflow_definitions_dropped", rows=len(names), names=names)

    if _has_column(inspector):
        _refuse_enforced_foreign_keys()
        # The rebuild recreates every index left on the table, so the column's own goes first.
        for index in inspector.get_indexes(_RUNS):
            if _COLUMN in index["column_names"]:
                op.drop_index(index["name"], table_name=_RUNS)
        # The foreign key goes with its column: a rebuild copies only constraints whose columns remain.
        with op.batch_alter_table(_RUNS) as batch_op:
            batch_op.drop_column(_COLUMN)

    for table in (_DEFINITIONS, _CONTRACTS):
        if inspector.has_table(table):
            op.drop_table(table)


def downgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    restore_column = inspector.has_table(_RUNS) and not _has_column(inspector)
    if restore_column:
        # Before any DDL: pysqlite autocommits it, so a later refusal would leave a half-downgraded schema.
        _refuse_enforced_foreign_keys()

    if not inspector.has_table(_DEFINITIONS):
        op.create_table(
            _DEFINITIONS,
            sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
            sa.Column("name", sa.String(100), nullable=False, unique=True),
            sa.Column("description", sa.Text, nullable=False, server_default=""),
            sa.Column("graph_json", sa.JSON, nullable=False),
            sa.Column("input_states", sa.JSON, nullable=False),
            sa.Column("output_state", sa.String(50), nullable=False, server_default=""),
            sa.Column("version", sa.Integer, nullable=False, server_default="1"),
            sa.Column("is_builtin", sa.Boolean, nullable=False, server_default=sa.false()),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        )
        op.create_index("ix_workflow_definitions_name", _DEFINITIONS, ["name"])

    if not inspector.has_table(_CONTRACTS):
        op.create_table(
            _CONTRACTS,
            sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
            sa.Column("command_name", sa.String(100), nullable=False, unique=True),
            sa.Column("inputs", sa.JSON, nullable=False),
            sa.Column("outputs", sa.JSON, nullable=False),
            sa.Column("estimated_cost_usd", sa.Numeric(10, 4), nullable=False, server_default="0"),
            sa.Column("estimated_duration_s", sa.Integer, nullable=False, server_default="60"),
            sa.Column("idempotent", sa.Boolean, nullable=False, server_default=sa.false()),
            sa.Column("max_retries", sa.Integer, nullable=False, server_default="0"),
        )
        op.create_index("ix_command_contracts_name", _CONTRACTS, ["command_name"])

    if restore_column:
        with op.batch_alter_table(_RUNS) as batch_op:
            batch_op.add_column(sa.Column(_COLUMN, sa.Integer(), nullable=True))
            batch_op.create_foreign_key(_FK_NAME, _DEFINITIONS, [_COLUMN], ["id"], ondelete="SET NULL")
        op.create_index(_INDEX, _RUNS, [_COLUMN])
