from datetime import datetime, timezone
from decimal import Decimal
from typing import TYPE_CHECKING
import uuid

from sqlalchemy import CheckConstraint, DateTime, ForeignKey, Index, Numeric, String, Uuid
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.session import Base

if TYPE_CHECKING:
    from app.models.api_request import APIRequest


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class CostRecord(Base):
    """Calculated actual, baseline, and savings amounts for an APIRequest."""

    __tablename__ = "cost_records"
    __table_args__ = (
        CheckConstraint("actual_cost_usd >= 0", name="ck_cost_actual_nonneg"),
        CheckConstraint("baseline_cost_usd >= 0", name="ck_cost_baseline_nonneg"),
        CheckConstraint("avoided_cost_usd >= 0", name="ck_cost_avoided_nonneg"),
        CheckConstraint(
            "savings_source IN ('exact_cache', 'semantic_cache', 'routing', 'none')",
            name="ck_cost_savings_source",
        ),
        Index("idx_cost_records_created_at", "created_at"),
        Index("idx_cost_records_savings_source", "savings_source"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    api_request_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("api_requests.id", ondelete="CASCADE"), nullable=False, unique=True
    )
    actual_cost_usd: Mapped[Decimal] = mapped_column(
        Numeric(12, 8), nullable=False, default=Decimal("0")
    )
    baseline_cost_usd: Mapped[Decimal | None] = mapped_column(
        Numeric(12, 8), nullable=True, default=None
    )
    savings_usd: Mapped[Decimal | None] = mapped_column(
        Numeric(12, 8), nullable=True, default=None
    )
    avoided_cost_usd: Mapped[Decimal | None] = mapped_column(
        Numeric(12, 8), nullable=True, default=None
    )
    savings_source: Mapped[str | None] = mapped_column(
        String(24), nullable=True, default=None
    )
    currency: Mapped[str] = mapped_column(String(3), nullable=False, default="USD")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )

    api_request: Mapped["APIRequest"] = relationship(back_populates="cost_record")
