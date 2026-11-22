from datetime import datetime, timezone
from typing import TYPE_CHECKING
import uuid

from sqlalchemy import CheckConstraint, DateTime, ForeignKey, Index, Integer, Uuid
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.session import Base

if TYPE_CHECKING:
    from app.models.api_request import APIRequest
    from app.models.model_config import ModelConfig
    from app.models.provider import LLMProvider


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class UsageRecord(Base):
    """Token usage counts linked to a single APIRequest."""

    __tablename__ = "usage_records"
    __table_args__ = (
        CheckConstraint("input_tokens >= 0", name="ck_usage_input_nonneg"),
        CheckConstraint("output_tokens >= 0", name="ck_usage_output_nonneg"),
        CheckConstraint("total_tokens >= 0", name="ck_usage_total_nonneg"),
        Index("idx_usage_records_created_at", "created_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    api_request_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("api_requests.id", ondelete="CASCADE"), nullable=False, unique=True
    )
    provider_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid, ForeignKey("llm_providers.id", ondelete="SET NULL"), nullable=True
    )
    model_config_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid, ForeignKey("model_configs.id", ondelete="SET NULL"), nullable=True
    )
    input_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    total_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )

    api_request: Mapped["APIRequest"] = relationship(back_populates="usage_record")
    provider: Mapped["LLMProvider | None"] = relationship(back_populates="usage_records")
    model_config: Mapped["ModelConfig | None"] = relationship(back_populates="usage_records")
