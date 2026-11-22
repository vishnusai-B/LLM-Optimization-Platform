"""Make baseline_cost_usd and savings_usd nullable on cost_records.

Revision ID: 0002_nullable_baseline_savings
Revises: 0001_initial_schema
Create Date: 2026-11-19 00:01:00.000000
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0002_nullable_baseline_savings"
down_revision: Union[str, None] = "0001_initial_schema"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.alter_column(
        "cost_records",
        "baseline_cost_usd",
        existing_type=sa.Numeric(12, 8),
        nullable=True,
        server_default=None,
    )
    op.alter_column(
        "cost_records",
        "savings_usd",
        existing_type=sa.Numeric(12, 8),
        nullable=True,
        server_default=None,
    )


def downgrade() -> None:
    op.execute("UPDATE cost_records SET baseline_cost_usd = 0 WHERE baseline_cost_usd IS NULL")
    op.execute("UPDATE cost_records SET savings_usd = 0 WHERE savings_usd IS NULL")
    op.alter_column(
        "cost_records",
        "savings_usd",
        existing_type=sa.Numeric(12, 8),
        nullable=False,
        server_default="0",
    )
    op.alter_column(
        "cost_records",
        "baseline_cost_usd",
        existing_type=sa.Numeric(12, 8),
        nullable=False,
        server_default="0",
    )
