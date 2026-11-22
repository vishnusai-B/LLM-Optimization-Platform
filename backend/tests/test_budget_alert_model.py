from decimal import Decimal
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from alembic.config import Config as AlembicConfig
from alembic.script import ScriptDirectory
import pytest
from sqlalchemy import delete, select, text
from sqlalchemy.exc import IntegrityError

from app.models import BudgetAlert, User
from app.services.auth_service import hash_password


def test_budget_alert_model_metadata_and_migration_0007() -> None:
    table = BudgetAlert.__table__
    assert table.name == "budget_alerts"
    assert {
        "id",
        "user_id",
        "scope",
        "period_key",
        "threshold_pct",
        "severity",
        "spent_usd",
        "limit_usd",
        "acknowledged_at",
        "created_at",
    }.issubset(set(table.columns.keys()))

    constraint_names = {c.name for c in table.constraints if c.name}
    assert "uq_budget_alert_once" in constraint_names

    index_names = {idx.name for idx in table.indexes}
    assert "idx_budget_alerts_user_created" in index_names

    alembic_ini = Path(__file__).resolve().parents[1] / "alembic.ini"
    cfg = AlembicConfig(str(alembic_ini))
    cfg.set_main_option("script_location", str(alembic_ini.parent / "alembic"))
    script = ScriptDirectory.from_config(cfg)
    assert script.get_current_head() == "0008_savings_attribution"

    migration_0007_path = (
        Path(__file__).resolve().parents[1]
        / "alembic"
        / "versions"
        / "0007_budget_alerts.py"
    )
    spec = spec_from_file_location("migration_0007", migration_0007_path)
    assert spec is not None and spec.loader is not None
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.revision == "0007_budget_alerts"
    assert mod.down_revision == "0006_semantic_cache_768_dim"
    assert callable(mod.upgrade)
    assert callable(mod.downgrade)


async def test_budget_alert_uniqueness_precision_and_cascade(sqlite_session_factory) -> None:
    user_a = User(
        email="alert-a@example.com",
        password_hash=hash_password("TestPassword123!"),
    )
    user_b = User(
        email="alert-b@example.com",
        password_hash=hash_password("TestPassword123!"),
    )

    async with sqlite_session_factory() as session:
        await session.execute(text("PRAGMA foreign_keys=ON"))
        session.add_all([user_a, user_b])
        await session.commit()
        await session.refresh(user_a)
        await session.refresh(user_b)
        user_a_id = user_a.id
        user_b_id = user_b.id

        a1 = BudgetAlert(
            user_id=user_a_id,
            scope="daily_user",
            period_key="2026-11-22",
            threshold_pct=50,
            severity="info",
            spent_usd=Decimal("0.00000015"),
            limit_usd=Decimal("0.00000030"),
        )
        session.add(a1)
        await session.commit()
        await session.refresh(a1)

        # Decimal(12, 8) precision preserved
        assert a1.spent_usd == Decimal("0.00000015")
        assert a1.limit_usd == Decimal("0.00000030")
        assert a1.acknowledged_at is None

        # Duplicate (user_id, scope, period_key, threshold_pct) rejected
        dup = BudgetAlert(
            user_id=user_a_id,
            scope="daily_user",
            period_key="2026-11-22",
            threshold_pct=50,
            severity="info",
            spent_usd=Decimal("0.00000020"),
            limit_usd=Decimal("0.00000030"),
        )
        session.add(dup)
        with pytest.raises(IntegrityError):
            await session.commit()
        await session.rollback()

        # Different thresholds, different periods, different scopes, and different users coexist
        await session.execute(text("PRAGMA foreign_keys=ON"))
        session.add_all(
            [
                BudgetAlert(
                    user_id=user_a_id,
                    scope="daily_user",
                    period_key="2026-11-22",
                    threshold_pct=80,
                    severity="warning",
                    spent_usd=Decimal("0.00000024"),
                    limit_usd=Decimal("0.00000030"),
                ),
                BudgetAlert(
                    user_id=user_a_id,
                    scope="daily_user",
                    period_key="2026-11-23",
                    threshold_pct=50,
                    severity="info",
                    spent_usd=Decimal("0.00000015"),
                    limit_usd=Decimal("0.00000030"),
                ),
                BudgetAlert(
                    user_id=user_a_id,
                    scope="monthly_user",
                    period_key="2026-11",
                    threshold_pct=50,
                    severity="info",
                    spent_usd=Decimal("0.50000000"),
                    limit_usd=Decimal("1.00000000"),
                ),
                BudgetAlert(
                    user_id=user_b_id,
                    scope="daily_user",
                    period_key="2026-11-22",
                    threshold_pct=50,
                    severity="info",
                    spent_usd=Decimal("0.00000015"),
                    limit_usd=Decimal("0.00000030"),
                ),
            ]
        )
        await session.commit()

        # User deletion cascades to BudgetAlert rows
        await session.execute(delete(User).where(User.id == user_a_id))
        await session.commit()

        remaining_a = (
            await session.execute(
                select(BudgetAlert).where(BudgetAlert.user_id == user_a_id)
            )
        ).scalars().all()
        remaining_b = (
            await session.execute(
                select(BudgetAlert).where(BudgetAlert.user_id == user_b_id)
            )
        ).scalars().all()
        assert remaining_a == []
        assert len(remaining_b) == 1
