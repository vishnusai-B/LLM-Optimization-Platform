"""Create budget_alerts table for persistent user spend threshold alerts.

Revision ID: 0007_budget_alerts
Revises: 0006_semantic_cache_768_dim
Create Date: 2026-11-22 00:00:00.000000
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "0007_budget_alerts"
down_revision: Union[str, None] = "0006_semantic_cache_768_dim"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "budget_alerts",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            primary_key=True,
            server_default=sa.text("gen_random_uuid()"),
        ),
        sa.Column(
            "user_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("scope", sa.String(length=16), nullable=False),
        sa.Column("period_key", sa.String(length=16), nullable=False),
        sa.Column("threshold_pct", sa.Integer(), nullable=False),
        sa.Column("severity", sa.String(length=16), nullable=False),
        sa.Column("spent_usd", sa.Numeric(12, 8), nullable=False),
        sa.Column("limit_usd", sa.Numeric(12, 8), nullable=False),
        sa.Column("acknowledged_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.UniqueConstraint(
            "user_id",
            "scope",
            "period_key",
            "threshold_pct",
            name="uq_budget_alert_once",
        ),
        sa.CheckConstraint(
            "scope IN ('daily_user', 'monthly_user')",
            name="ck_budget_alert_scope",
        ),
        sa.CheckConstraint(
            "threshold_pct IN (50, 80, 100)",
            name="ck_budget_alert_threshold",
        ),
        sa.CheckConstraint(
            "severity IN ('info', 'warning', 'critical')",
            name="ck_budget_alert_severity",
        ),
        sa.CheckConstraint("spent_usd >= 0", name="ck_budget_alert_spent_nonneg"),
        sa.CheckConstraint("limit_usd >= 0", name="ck_budget_alert_limit_nonneg"),
    )
    op.create_index("ix_budget_alerts_user_id", "budget_alerts", ["user_id"])
    op.create_index(
        "idx_budget_alerts_user_created",
        "budget_alerts",
        ["user_id", "created_at"],
    )


def downgrade() -> None:
    op.drop_index("idx_budget_alerts_user_created", table_name="budget_alerts")
    op.drop_index("ix_budget_alerts_user_id", table_name="budget_alerts")
    op.drop_table("budget_alerts")
