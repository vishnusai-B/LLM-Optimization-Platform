from datetime import datetime, timezone
from typing import TYPE_CHECKING
import uuid

from sqlalchemy import Boolean, CheckConstraint, DateTime, ForeignKey, Index, Integer, String, Uuid
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.session import Base

if TYPE_CHECKING:
    from app.models.api_key import APIKey
    from app.models.cost_record import CostRecord
    from app.models.usage_record import UsageRecord


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class APIRequest(Base):
    """Metadata for an incoming proxy API request (no raw keys or prompt bodies)."""

    __tablename__ = "api_requests"
    __table_args__ = (
        CheckConstraint("latency_ms >= 0", name="ck_api_requests_latency_nonneg"),
        Index("idx_api_requests_created_at", "created_at"),
        Index("idx_api_requests_key_hash_created", "client_key_hash", "created_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    request_id: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    api_key_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid, ForeignKey("api_keys.id", ondelete="SET NULL"), nullable=True, index=True
    )
    client_key_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    model_requested: Mapped[str] = mapped_column(String(120), nullable=False)
    model_used: Mapped[str | None] = mapped_column(String(120), nullable=True)
    provider_name: Mapped[str | None] = mapped_column(String(64), nullable=True, default=None)
    routing_used: Mapped[bool | None] = mapped_column(Boolean, nullable=True, default=None)
    status_code: Mapped[int] = mapped_column(Integer, nullable=False, default=200)
    latency_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    is_streaming: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    cache_hit: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    cache_type: Mapped[str | None] = mapped_column(String(16), nullable=True, default=None)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )

    api_key: Mapped["APIKey | None"] = relationship(back_populates="api_requests")
    usage_record: Mapped["UsageRecord | None"] = relationship(
        back_populates="api_request", uselist=False, cascade="all, delete-orphan"
    )
    cost_record: Mapped["CostRecord | None"] = relationship(
        back_populates="api_request", uselist=False, cascade="all, delete-orphan"
    )
