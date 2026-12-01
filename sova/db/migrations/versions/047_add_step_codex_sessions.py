"""Add step_executions.codex_sessions: the Codex session of every spawn a step made (issue #1395).

A run killed before its Codex spawn reported a terminal event loses that spawn's spend; the session id recorded
here lets recovery read its usage from the Codex rollout file. Nullable JSON: NULL means the step spawned no Codex
session, which is every pre-existing row.

Revision ID: 047
Revises: 046
Create Date: 2026-12-01
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision: str = "047"
down_revision: str = "046"
branch_labels: str | None = None
depends_on: str | None = None

_TABLE = "step_executions"
_COLUMN = "codex_sessions"


def _column_state() -> bool | None:
    """Whether the column exists, None when the table itself is missing (create_all builds it with the column)."""
    inspector = sa.inspect(op.get_bind())
    if not inspector.has_table(_TABLE):
        return None
    return _COLUMN in [c["name"] for c in inspector.get_columns(_TABLE)]


# Batch mode (docs/database-guidelines.md): a SQLite build without native DROP COLUMN would otherwise fail the
# downgrade.
def upgrade() -> None:
    if _column_state() is False:
        with op.batch_alter_table(_TABLE) as batch_op:
            batch_op.add_column(sa.Column(_COLUMN, sa.JSON(none_as_null=True), nullable=True))


def downgrade() -> None:
    if _column_state():
        with op.batch_alter_table(_TABLE) as batch_op:
            batch_op.drop_column(_COLUMN)
