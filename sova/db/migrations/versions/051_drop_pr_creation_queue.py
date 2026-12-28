"""Drop the pr_creation_queue table: a pull request no longer waits for a CodeRabbit slot (issue #1811).

Nothing reads or writes the table any more. Its rows are finished queue entries, so they are not exported: on SQLite
the backup SOVA takes before a migration still holds them. PostgreSQL has no automatic backup, so take one before the
first start on this version if the old rows matter. The downgrade recreates the table empty, in the shape revisions 016
and 050 left it.

Revision ID: 051
Revises: 050
Create Date: 2026-12-28
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision: str = "051"
down_revision: str = "050"
branch_labels: str | None = None
depends_on: str | None = None

_TABLE = "pr_creation_queue"
_INDEXES = {
    "ix_pr_queue_status": ["status"],
    "ix_pr_queue_task_run": ["task_run_id"],
    "ix_pr_queue_enqueued": ["enqueued_at"],
    "ix_pr_queue_project_status_enqueued": ["project_slug", "status", "enqueued_at"],
}


def _has_table(name: str) -> bool:
    return sa.inspect(op.get_bind()).has_table(name)


def upgrade() -> None:
    if _has_table(_TABLE):
        op.drop_table(_TABLE)


def downgrade() -> None:
    if not _has_table(_TABLE):
        op.create_table(
            _TABLE,
            sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
            sa.Column("task_run_id", sa.Integer, sa.ForeignKey("task_runs.id"), nullable=False),
            sa.Column("issue_number", sa.String(50), nullable=True),
            sa.Column("title", sa.String(500), nullable=False),
            sa.Column("body", sa.Text, nullable=False),
            sa.Column("base_branch", sa.String(200), nullable=False),
            sa.Column("head_branch", sa.String(200), nullable=False),
            sa.Column("repo", sa.String(200), nullable=False, server_default=""),
            sa.Column("github_user", sa.String(100), nullable=False, server_default=""),
            sa.Column("status", sa.String(20), nullable=False, server_default="pending"),
            sa.Column("pr_number", sa.Integer, nullable=True),
            sa.Column("pr_url", sa.String(500), nullable=True),
            sa.Column("error_message", sa.Text, nullable=True),
            sa.Column("project_slug", sa.String(100), nullable=False, server_default=""),
            sa.Column("enqueued_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
            sa.Column("processed_at", sa.DateTime(timezone=True), nullable=True),
        )
    existing = {i["name"] for i in sa.inspect(op.get_bind()).get_indexes(_TABLE)}
    for name, columns in _INDEXES.items():
        if name not in existing:
            op.create_index(name, _TABLE, columns)
