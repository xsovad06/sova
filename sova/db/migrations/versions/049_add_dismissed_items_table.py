"""Add the dismissed_items table: briefing items the user dismissed, with an expiry (issue #390).

Revision ID: 049
Revises: 048
Create Date: 2026-12-09
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision: str = "049"
down_revision: str = "048"
branch_labels: str | None = None
depends_on: str | None = None


_TABLE = "dismissed_items"
_INDEX = "ix_dismissed_items_item_id"


def _has_table() -> bool:
    return sa.inspect(op.get_bind()).has_table(_TABLE)


def _has_index() -> bool:
    return any(i["name"] == _INDEX for i in sa.inspect(op.get_bind()).get_indexes(_TABLE))


def upgrade() -> None:
    # The self-healing create_all path, or an interrupted earlier run (SQLite DDL autocommits), may already have
    # built the table or its index: each is created only when missing.
    if not _has_table():
        op.create_table(
            _TABLE,
            sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
            sa.Column("item_id", sa.String(1100), nullable=False),
            sa.Column("provider", sa.String(50), nullable=False),
            sa.Column("dismissed_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        )
    if not _has_index():
        op.create_index(_INDEX, _TABLE, ["item_id"], unique=True)


def downgrade() -> None:
    if not _has_table():
        return
    if _has_index():
        op.drop_index(_INDEX, table_name=_TABLE)
    op.drop_table(_TABLE)
