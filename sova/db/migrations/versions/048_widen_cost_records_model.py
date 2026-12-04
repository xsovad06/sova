"""Widen cost_records.model from VARCHAR(50) to VARCHAR(255) (issue #1426).

A LiteLLM-routed model ID such as an `ollama_chat/` name runs past 50 characters, and on PostgreSQL the insert then
fails and rolls back the step's whole write. `CostRecord._fit_model()` truncates anything still longer than the
column. On PostgreSQL widening a VARCHAR is a metadata-only change; on SQLite, which stores no length, batch mode
rebuilds the table with the new declared type.

Revision ID: 048
Revises: 047
Create Date: 2026-12-04
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision: str = "048"
down_revision: str = "047"
branch_labels: str | None = None
depends_on: str | None = None

_TABLE = "cost_records"
_COLUMN = "model"
_OLD_LENGTH = 50
_NEW_LENGTH = 255


def _column_length() -> int | None:
    """The column's declared length, None when the table or column is missing (create_all builds it at 255)."""
    inspector = sa.inspect(op.get_bind())
    if not inspector.has_table(_TABLE):
        return None
    for column in inspector.get_columns(_TABLE):
        if column["name"] == _COLUMN:
            return getattr(column["type"], "length", None)
    return None


# Batch mode (docs/database-guidelines.md): SQLite has no ALTER COLUMN TYPE.
def upgrade() -> None:
    # Any width below the target is widened, so a column hand-altered to VARCHAR(64) is not left narrower than the
    # validator's 255 cut.
    length = _column_length()
    if length is not None and length < _NEW_LENGTH:
        with op.batch_alter_table(_TABLE) as batch_op:
            batch_op.alter_column(_COLUMN, existing_type=sa.String(length), type_=sa.String(_NEW_LENGTH))


def downgrade() -> None:
    if _column_length() != _NEW_LENGTH:
        return
    # Truncate longer IDs first, so PostgreSQL can narrow the column without a "value too long" error.
    op.execute(
        f"UPDATE {_TABLE} SET {_COLUMN} = substr({_COLUMN}, 1, {_OLD_LENGTH}) WHERE length({_COLUMN}) > {_OLD_LENGTH}"
    )
    with op.batch_alter_table(_TABLE) as batch_op:
        batch_op.alter_column(_COLUMN, existing_type=sa.String(_NEW_LENGTH), type_=sa.String(_OLD_LENGTH))
