from datetime import datetime, timezone
from pathlib import Path

from alembic.config import Config as AlembicConfig
from alembic.script import ScriptDirectory
import pytest
from sqlalchemy import delete, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import selectinload

from app.models import APIKey, APIRequest, User


async def test_user_model_fields_and_unique_email(sqlite_session_factory) -> None:
    async with sqlite_session_factory() as session:
        user = User(email="alice@example.com", password_hash="hashed_pw_placeholder")
        session.add(user)
        await session.commit()
        await session.refresh(user)

        assert user.id is not None
        assert user.is_active is True
        assert user.created_at is not None
        assert user.updated_at is not None

        dup = User(email="alice@example.com", password_hash="other_hash")
        session.add(dup)
        with pytest.raises(IntegrityError):
            await session.commit()
        await session.rollback()


async def test_api_key_model_and_user_relationship(sqlite_session_factory) -> None:
    async with sqlite_session_factory() as session:
        user = User(email="bob@example.com", password_hash="hashed_pw")
        session.add(user)
        await session.flush()

        key = APIKey(
            user_id=user.id,
            name="prod-key",
            key_hash="a" * 64,
            key_prefix="lco_live_1234",
        )
        session.add(key)
        await session.commit()

        loaded_user = (
            await session.execute(
                select(User)
                .where(User.id == user.id)
                .options(selectinload(User.api_keys))
            )
        ).scalar_one()
        assert len(loaded_user.api_keys) == 1
        assert loaded_user.api_keys[0].name == "prod-key"
        assert loaded_user.api_keys[0].is_active is True
        assert loaded_user.api_keys[0].expires_at is None
        assert loaded_user.api_keys[0].last_used_at is None
        assert loaded_user.api_keys[0].revoked_at is None

        dup_key = APIKey(
            user_id=user.id,
            name="dup-key",
            key_hash="a" * 64,
            key_prefix="lco_live_9999",
        )
        session.add(dup_key)
        with pytest.raises(IntegrityError):
            await session.commit()
        await session.rollback()


async def test_api_request_nullable_api_key_and_fk_delete_behaviors(
    sqlite_session_factory,
) -> None:
    async with sqlite_session_factory() as session:
        await session.execute(text("PRAGMA foreign_keys=ON"))

        # 1. Nullable api_key_id works
        unauth_req = APIRequest(
            request_id="req_unauth_1",
            api_key_id=None,
            client_key_hash=None,
            model_requested="gpt-4o-mini",
        )
        session.add(unauth_req)
        await session.commit()
        assert unauth_req.api_key_id is None

        # 2. Linked api_key_id -> ON DELETE SET NULL when APIKey is deleted
        user = User(email="carol@example.com", password_hash="hashed_pw")
        session.add(user)
        await session.flush()

        key = APIKey(
            user_id=user.id,
            name="temp-key",
            key_hash="b" * 64,
            key_prefix="lco_live_bbbb",
            expires_at=datetime.now(timezone.utc),
        )
        session.add(key)
        await session.flush()

        auth_req = APIRequest(
            request_id="req_auth_1",
            api_key_id=key.id,
            client_key_hash=key.key_hash,
            model_requested="gpt-4o-mini",
        )
        session.add(auth_req)
        await session.commit()

        await session.delete(key)
        await session.commit()

        refreshed_req = (
            await session.execute(
                select(APIRequest).where(APIRequest.request_id == "req_auth_1")
            )
        ).scalar_one()
        assert refreshed_req.api_key_id is None

        # 3. Deleting User cascades to APIKey
        cascade_key = APIKey(
            user_id=user.id,
            name="cascade-key",
            key_hash="c" * 64,
            key_prefix="lco_live_cccc",
        )
        session.add(cascade_key)
        await session.commit()

        await session.delete(user)
        await session.commit()

        remaining_keys = (await session.execute(select(APIKey))).scalars().all()
        assert len(remaining_keys) == 0


def test_alembic_migration_chain_includes_auth_and_api_keys() -> None:
    alembic_ini = Path(__file__).resolve().parents[1] / "alembic.ini"
    cfg = AlembicConfig(str(alembic_ini))
    cfg.set_main_option("script_location", str(alembic_ini.parent / "alembic"))
    script = ScriptDirectory.from_config(cfg)
    revisions = [rev.revision for rev in script.walk_revisions()]
    assert revisions[-3:] == [
        "0003_auth_and_api_keys",
        "0002_nullable_baseline_savings",
        "0001_initial_schema",
    ]


async def test_database_on_delete_cascade_for_user_api_keys(
    sqlite_session_factory,
) -> None:
    async with sqlite_session_factory() as session:
        await session.execute(text("PRAGMA foreign_keys=ON"))

        user = User(email="db-cascade@example.com", password_hash="hashed_pw")
        session.add(user)
        await session.flush()

        key = APIKey(
            user_id=user.id,
            name="core-delete-key",
            key_hash="d" * 64,
            key_prefix="lco_live_dddd",
        )
        session.add(key)
        await session.commit()

        # Core DELETE bypasses ORM cascade to test SQL ON DELETE CASCADE directly
        await session.execute(delete(User).where(User.id == user.id))
        await session.commit()

        remaining = (
            await session.execute(select(APIKey).where(APIKey.user_id == user.id))
        ).scalars().all()
        assert len(remaining) == 0


def test_user_model_metadata_has_unique_lower_email_index() -> None:
    indexes = {idx.name: idx for idx in User.__table__.indexes}
    assert "ix_users_email_lower" in indexes
    idx = indexes["ix_users_email_lower"]
    assert idx.unique is True
    assert "lower(email)" in str(idx.expressions[0]).lower()
