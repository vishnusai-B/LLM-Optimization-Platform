"""Initial schema: pgvector extension and core backend tables.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-11-19 00:00:00.000000
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "0001_initial_schema"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS pgcrypto")
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "llm_providers",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            primary_key=True,
            server_default=sa.text("gen_random_uuid()"),
        ),
        sa.Column("name", sa.String(length=64), nullable=False, unique=True),
        sa.Column("provider_type", sa.String(length=32), nullable=False),
        sa.Column("base_url", sa.String(length=255), nullable=False),
        sa.Column("api_key_env_var", sa.String(length=64), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
    )

    op.create_table(
        "model_configs",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            primary_key=True,
            server_default=sa.text("gen_random_uuid()"),
        ),
        sa.Column(
            "provider_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("llm_providers.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("model_name", sa.String(length=120), nullable=False),
        sa.Column("tier", sa.String(length=32), nullable=False, server_default="strong"),
        sa.Column("input_cost_per_1m", sa.Numeric(12, 6), nullable=False),
        sa.Column("output_cost_per_1m", sa.Numeric(12, 6), nullable=False),
        sa.Column("max_context_tokens", sa.Integer(), nullable=False, server_default="128000"),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.UniqueConstraint("provider_id", "model_name", name="uq_model_provider_name"),
        sa.CheckConstraint("input_cost_per_1m >= 0", name="ck_model_input_cost_nonneg"),
        sa.CheckConstraint("output_cost_per_1m >= 0", name="ck_model_output_cost_nonneg"),
        sa.CheckConstraint("max_context_tokens > 0", name="ck_model_context_positive"),
    )
    op.create_index("idx_model_configs_tier", "model_configs", ["tier"])

    op.create_table(
        "api_requests",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            primary_key=True,
            server_default=sa.text("gen_random_uuid()"),
        ),
        sa.Column("request_id", sa.String(length=64), nullable=False, unique=True),
        sa.Column("client_key_hash", sa.String(length=64), nullable=True),
        sa.Column("model_requested", sa.String(length=120), nullable=False),
        sa.Column("model_used", sa.String(length=120), nullable=True),
        sa.Column("status_code", sa.Integer(), nullable=False, server_default="200"),
        sa.Column("latency_ms", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("is_streaming", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.CheckConstraint("latency_ms >= 0", name="ck_api_requests_latency_nonneg"),
    )
    op.create_index("idx_api_requests_created_at", "api_requests", ["created_at"])
    op.create_index(
        "idx_api_requests_key_hash_created",
        "api_requests",
        ["client_key_hash", "created_at"],
    )

    op.create_table(
        "usage_records",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            primary_key=True,
            server_default=sa.text("gen_random_uuid()"),
        ),
        sa.Column(
            "api_request_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("api_requests.id", ondelete="CASCADE"),
            nullable=False,
            unique=True,
        ),
        sa.Column(
            "provider_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("llm_providers.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column(
            "model_config_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("model_configs.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("input_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("output_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("total_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.CheckConstraint("input_tokens >= 0", name="ck_usage_input_nonneg"),
        sa.CheckConstraint("output_tokens >= 0", name="ck_usage_output_nonneg"),
        sa.CheckConstraint("total_tokens >= 0", name="ck_usage_total_nonneg"),
    )
    op.create_index("idx_usage_records_created_at", "usage_records", ["created_at"])

    op.create_table(
        "cost_records",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            primary_key=True,
            server_default=sa.text("gen_random_uuid()"),
        ),
        sa.Column(
            "api_request_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("api_requests.id", ondelete="CASCADE"),
            nullable=False,
            unique=True,
        ),
        sa.Column("actual_cost_usd", sa.Numeric(12, 8), nullable=False, server_default="0"),
        sa.Column("baseline_cost_usd", sa.Numeric(12, 8), nullable=False, server_default="0"),
        sa.Column("savings_usd", sa.Numeric(12, 8), nullable=False, server_default="0"),
        sa.Column("currency", sa.String(length=3), nullable=False, server_default="USD"),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.CheckConstraint("actual_cost_usd >= 0", name="ck_cost_actual_nonneg"),
        sa.CheckConstraint("baseline_cost_usd >= 0", name="ck_cost_baseline_nonneg"),
    )
    op.create_index("idx_cost_records_created_at", "cost_records", ["created_at"])


def downgrade() -> None:
    op.drop_index("idx_cost_records_created_at", table_name="cost_records")
    op.drop_table("cost_records")
    op.drop_index("idx_usage_records_created_at", table_name="usage_records")
    op.drop_table("usage_records")
    op.drop_index("idx_api_requests_key_hash_created", table_name="api_requests")
    op.drop_index("idx_api_requests_created_at", table_name="api_requests")
    op.drop_table("api_requests")
    op.drop_index("idx_model_configs_tier", table_name="model_configs")
    op.drop_table("model_configs")
    op.drop_table("llm_providers")
