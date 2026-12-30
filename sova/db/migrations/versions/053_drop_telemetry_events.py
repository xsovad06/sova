"""Drop the telemetry_events table and the settings of the hub telemetry that filled it (issue #1843).

Nothing sends, receives or reads these events any more. The stored settings go too, rather than staying as unread
rows: telemetry.hub_token was a secret, and no registered setting marks it as one now. Rows are not exported: on SQLite
the backup SOVA takes before a migration still holds them, the token included. The downgrade recreates the table empty,
in the shape revision 024 gave it, and restores no setting.

Revision ID: 053
Revises: 052
Create Date: 2026-12-30
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision: str = "053"
down_revision: str = "052"
branch_labels: str | None = None
depends_on: str | None = None

_TABLE = "telemetry_events"
_SETTINGS = "project_settings"
_INDEXES = {
    "ix_telemetry_events_machine": ["machine_id"],
    "ix_telemetry_events_project": ["project_slug"],
    "ix_telemetry_events_received": ["received_at"],
}


def _has_table(name: str) -> bool:
    return sa.inspect(op.get_bind()).has_table(name)


def upgrade() -> None:
    if _has_table(_SETTINGS):
        settings = sa.table(_SETTINGS, sa.column("key", sa.String))
        op.execute(
            sa.delete(settings).where(
                sa.or_(settings.c.key.startswith("telemetry."), settings.c.key == "fleet.telemetry_window_days")
            )
        )
    if _has_table(_TABLE):
        op.drop_table(_TABLE)


def downgrade() -> None:
    if not _has_table(_TABLE):
        op.create_table(
            _TABLE,
            sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
            sa.Column("machine_id", sa.String(100), nullable=False),
            sa.Column("run_id", sa.String(100), nullable=False),
            sa.Column("project_slug", sa.String(100), nullable=False),
            sa.Column("role", sa.String(50), nullable=False),
            sa.Column("status", sa.String(30), nullable=False),
            sa.Column("issue_number", sa.String(50), nullable=True),
            sa.Column("pr_number", sa.Integer, nullable=True),
            sa.Column("cost_usd", sa.Numeric(10, 6), nullable=False, server_default="0"),
            sa.Column("duration_ms", sa.Integer, nullable=False, server_default="0"),
            sa.Column("step_outcomes", sa.JSON, nullable=True),
            sa.Column("error_message", sa.Text, nullable=True),
            sa.Column("run_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("received_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
            sa.UniqueConstraint("machine_id", "run_id", name="uq_telemetry_machine_run"),
        )
    existing = {i["name"] for i in sa.inspect(op.get_bind()).get_indexes(_TABLE)}
    for name, columns in _INDEXES.items():
        if name not in existing:
            op.create_index(name, _TABLE, columns)
