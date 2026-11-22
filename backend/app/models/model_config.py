from datetime import datetime, timezone
from decimal import Decimal
from typing import TYPE_CHECKING
import uuid

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    UniqueConstraint,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.session import Base

if TYPE_CHECKING:
    from app.models.provider import LLMProvider
    from app.models.usage_record import UsageRecord


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class ModelConfig(Base):
    """Model pricing and capability configuration."""

    __tablename__ = "model_configs"
    __table_args__ = (
        UniqueConstraint("provider_id", "model_name", name="uq_model_provider_name"),
        CheckConstraint("input_cost_per_1m >= 0", name="ck_model_input_cost_nonneg"),
        CheckConstraint("output_cost_per_1m >= 0", name="ck_model_output_cost_nonneg"),
        CheckConstraint("max_context_tokens > 0", name="ck_model_context_positive"),
        Index("idx_model_configs_tier", "tier"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    provider_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("llm_providers.id", ondelete="CASCADE"), nullable=False
    )
    model_name: Mapped[str] = mapped_column(String(120), nullable=False)
    tier: Mapped[str] = mapped_column(String(32), nullable=False, default="strong")
    input_cost_per_1m: Mapped[Decimal] = mapped_column(Numeric(12, 6), nullable=False)
    output_cost_per_1m: Mapped[Decimal] = mapped_column(Numeric(12, 6), nullable=False)
    max_context_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=128000)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow
    )

    provider: Mapped["LLMProvider"] = relationship(back_populates="models")
    usage_records: Mapped[list["UsageRecord"]] = relationship(back_populates="model_config")
