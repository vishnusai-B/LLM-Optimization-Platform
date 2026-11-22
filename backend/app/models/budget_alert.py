from datetime import datetime, timezone
from decimal import Decimal
from typing import TYPE_CHECKING
import uuid

from sqlalchemy import (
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
    from app.models.user import User


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class BudgetAlert(Base):
    """Persistent threshold alert for a user's daily or monthly spend quota."""

    __tablename__ = "budget_alerts"
    __table_args__ = (
        UniqueConstraint(
            "user_id",
            "scope",
            "period_key",
            "threshold_pct",
            name="uq_budget_alert_once",
        ),
        CheckConstraint(
            "scope IN ('daily_user', 'monthly_user')",
            name="ck_budget_alert_scope",
        ),
        CheckConstraint(
            "threshold_pct IN (50, 80, 100)",
            name="ck_budget_alert_threshold",
        ),
        CheckConstraint(
            "severity IN ('info', 'warning', 'critical')",
            name="ck_budget_alert_severity",
        ),
        CheckConstraint("spent_usd >= 0", name="ck_budget_alert_spent_nonneg"),
        CheckConstraint("limit_usd >= 0", name="ck_budget_alert_limit_nonneg"),
        Index("idx_budget_alerts_user_created", "user_id", "created_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    scope: Mapped[str] = mapped_column(String(16), nullable=False)
    period_key: Mapped[str] = mapped_column(String(16), nullable=False)
    threshold_pct: Mapped[int] = mapped_column(Integer, nullable=False)
    severity: Mapped[str] = mapped_column(String(16), nullable=False)
    spent_usd: Mapped[Decimal] = mapped_column(Numeric(12, 8), nullable=False)
    limit_usd: Mapped[Decimal] = mapped_column(Numeric(12, 8), nullable=False)
    acknowledged_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True, default=None
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )

    user: Mapped["User"] = relationship("User", passive_deletes=True)
