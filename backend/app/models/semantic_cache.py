from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any
import uuid

from pgvector.sqlalchemy import Vector
from sqlalchemy import JSON, DateTime, ForeignKey, Index, String, Uuid
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.config import SEMANTIC_CACHE_EMBEDDING_DIM
from app.database.session import Base

if TYPE_CHECKING:
    from app.models.user import User


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class SemanticCacheEntry(Base):
    """Per-user semantic cache entry storing prompt embedding and cached JSON response."""

    __tablename__ = "semantic_cache_entries"
    __table_args__ = (
        Index(
            "idx_semantic_cache_lookup",
            "user_id",
            "model",
            "parameter_hash",
            "expires_at",
        ),
        Index("idx_semantic_cache_expires_at", "expires_at"),
        Index("idx_semantic_cache_fingerprint", "user_id", "normalized_fingerprint"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    model: Mapped[str] = mapped_column(String(120), nullable=False)
    parameter_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    normalized_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    embedding: Mapped[list[float]] = mapped_column(
        Vector(SEMANTIC_CACHE_EMBEDDING_DIM), nullable=False
    )
    response_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )
    expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )

    user: Mapped["User"] = relationship(back_populates="semantic_cache_entries")
