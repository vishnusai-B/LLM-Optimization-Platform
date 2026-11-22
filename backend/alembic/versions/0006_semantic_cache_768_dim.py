"""Migrate semantic_cache_entries.embedding from 1536 to 768 dimensions.

Revision ID: 0006_semantic_cache_768_dim
Revises: 0005_semantic_cache_foundation
Create Date: 2026-11-21 00:00:00.000000
"""

from typing import Sequence, Union

from alembic import op

revision: str = "0006_semantic_cache_768_dim"
down_revision: Union[str, None] = "0005_semantic_cache_foundation"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Existing 1536-dim cached entries are ephemeral and incompatible with 768-dim vectors.
    op.execute("DELETE FROM semantic_cache_entries")
    op.drop_index("idx_semantic_cache_embedding_hnsw", table_name="semantic_cache_entries")
    op.execute(
        "ALTER TABLE semantic_cache_entries "
        "ALTER COLUMN embedding TYPE vector(768) USING embedding::vector(768)"
    )
    op.create_index(
        "idx_semantic_cache_embedding_hnsw",
        "semantic_cache_entries",
        ["embedding"],
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )


def downgrade() -> None:
    op.execute("DELETE FROM semantic_cache_entries")
    op.drop_index("idx_semantic_cache_embedding_hnsw", table_name="semantic_cache_entries")
    op.execute(
        "ALTER TABLE semantic_cache_entries "
        "ALTER COLUMN embedding TYPE vector(1536) USING embedding::vector(1536)"
    )
    op.create_index(
        "idx_semantic_cache_embedding_hnsw",
        "semantic_cache_entries",
        ["embedding"],
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )
