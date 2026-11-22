"""Semantic cache foundation: semantic_cache_entries table and APIRequest cache fields.

Revision ID: 0005_semantic_cache_foundation
Revises: 0004_case_insensitive_user_email
Create Date: 2026-11-20 00:02:00.000000
"""

from typing import Sequence, Union

from alembic import op
from pgvector.sqlalchemy import Vector
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "0005_semantic_cache_foundation"
down_revision: Union[str, None] = "0004_case_insensitive_user_email"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

# Changing this vector dimension after migration requires a dedicated migration.
_EMBEDDING_DIMENSIONS = 1536


def upgrade() -> None:
    op.create_table(
        "semantic_cache_entries",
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
        sa.Column("model", sa.String(length=120), nullable=False),
        sa.Column("parameter_hash", sa.String(length=64), nullable=False),
        sa.Column("normalized_fingerprint", sa.String(length=64), nullable=False),
        sa.Column("embedding", Vector(_EMBEDDING_DIMENSIONS), nullable=False),
        sa.Column("response_json", sa.JSON(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_index(
        "ix_semantic_cache_entries_user_id",
        "semantic_cache_entries",
        ["user_id"],
    )
    op.create_index(
        "idx_semantic_cache_lookup",
        "semantic_cache_entries",
        ["user_id", "model", "parameter_hash", "expires_at"],
    )
    op.create_index(
        "idx_semantic_cache_expires_at",
        "semantic_cache_entries",
        ["expires_at"],
    )
    op.create_index(
        "idx_semantic_cache_fingerprint",
        "semantic_cache_entries",
        ["user_id", "normalized_fingerprint"],
    )
    op.create_index(
        "idx_semantic_cache_embedding_hnsw",
        "semantic_cache_entries",
        ["embedding"],
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )

    op.add_column(
        "api_requests",
        sa.Column(
            "cache_hit",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("false"),
        ),
    )
    op.add_column(
        "api_requests",
        sa.Column("cache_type", sa.String(length=16), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("api_requests", "cache_type")
    op.drop_column("api_requests", "cache_hit")

    op.drop_index("idx_semantic_cache_embedding_hnsw", table_name="semantic_cache_entries")
    op.drop_index("idx_semantic_cache_fingerprint", table_name="semantic_cache_entries")
    op.drop_index("idx_semantic_cache_expires_at", table_name="semantic_cache_entries")
    op.drop_index("idx_semantic_cache_lookup", table_name="semantic_cache_entries")
    op.drop_index("ix_semantic_cache_entries_user_id", table_name="semantic_cache_entries")
    op.drop_table("semantic_cache_entries")
