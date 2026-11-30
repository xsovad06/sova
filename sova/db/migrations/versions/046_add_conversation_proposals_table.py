"""Add the conversation_proposals table: actions a feed conversation proposes and a user confirms (issue #1545).

Revision ID: 046
Revises: 045
Create Date: 2026-11-30
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision: str = "046"
down_revision: str = "045"
branch_labels: str | None = None
depends_on: str | None = None


_TABLE = "conversation_proposals"
_INDEXES = {
    "ix_conversation_proposals_conversation_id": ["conversation_id"],
    "ix_conversation_proposals_status": ["status"],
}


def _has_table(name: str) -> bool:
    return sa.inspect(op.get_bind()).has_table(name)


def _index_names() -> set[str]:
    return {i["name"] for i in sa.inspect(op.get_bind()).get_indexes(_TABLE)}


def _create_table() -> None:
    op.create_table(
        "conversation_proposals",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column(
            "conversation_id",
            sa.Integer,
            sa.ForeignKey("conversations.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("message_id", sa.Integer, nullable=True),
        sa.Column("kind", sa.String(50), nullable=False),
        sa.Column("params", sa.JSON, nullable=False),
        sa.Column("reason", sa.Text, nullable=False),
        sa.Column("preview", sa.JSON, nullable=False),
        sa.Column("status", sa.String(20), nullable=False),
        sa.Column("notice", sa.Text, nullable=False),
        sa.Column("outcome", sa.Text, nullable=False),
        sa.Column("result", sa.JSON, nullable=False),
        sa.Column("warning", sa.Text, nullable=False),
        sa.Column("decided_by", sa.String(100), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("decided_at", sa.DateTime(timezone=True), nullable=True),
    )


def upgrade() -> None:
    # The self-healing create_all path, or an interrupted earlier run (SQLite DDL autocommits), may already have
    # built the table or some of its indexes: each is created only when missing.
    if not _has_table(_TABLE):
        _create_table()
    existing = _index_names()
    for name, columns in _INDEXES.items():
        if name not in existing:
            op.create_index(name, _TABLE, columns)


def downgrade() -> None:
    if not _has_table(_TABLE):
        return
    existing = _index_names()
    for name in _INDEXES:
        if name in existing:
            op.drop_index(name, table_name=_TABLE)
    op.drop_table(_TABLE)
