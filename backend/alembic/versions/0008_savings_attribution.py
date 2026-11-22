"""Add additive savings attribution and routing telemetry columns.

Revision ID: 0008_savings_attribution
Revises: 0007_budget_alerts
Create Date: 2026-11-22 00:00:00.000000
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0008_savings_attribution"
down_revision: Union[str, None] = "0007_budget_alerts"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "cost_records",
        sa.Column("avoided_cost_usd", sa.Numeric(12, 8), nullable=True),
    )
    op.add_column(
        "cost_records",
        sa.Column("savings_source", sa.String(length=24), nullable=True),
    )
    op.create_check_constraint(
        "ck_cost_avoided_nonneg",
        "cost_records",
        "avoided_cost_usd >= 0",
    )
    op.create_check_constraint(
        "ck_cost_savings_source",
        "cost_records",
        "savings_source IN ('exact_cache', 'semantic_cache', 'routing', 'none')",
    )
    op.create_index(
        "idx_cost_records_savings_source",
        "cost_records",
        ["savings_source"],
    )

    op.add_column(
        "api_requests",
        sa.Column("provider_name", sa.String(length=64), nullable=True),
    )
    op.add_column(
        "api_requests",
        sa.Column("routing_used", sa.Boolean(), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("api_requests", "routing_used")
    op.drop_column("api_requests", "provider_name")

    op.drop_index("idx_cost_records_savings_source", table_name="cost_records")
    op.drop_constraint("ck_cost_savings_source", "cost_records", type_="check")
    op.drop_constraint("ck_cost_avoided_nonneg", "cost_records", type_="check")
    op.drop_column("cost_records", "savings_source")
    op.drop_column("cost_records", "avoided_cost_usd")
