from datetime import datetime, timedelta, timezone
import logging
from pathlib import Path
import uuid

from alembic.config import Config as AlembicConfig
from alembic.script import ScriptDirectory
import jwt
from pydantic import SecretStr, ValidationError
import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from app.core.config import Settings
from app.main import create_app
from app.models import User
from app.services.auth_service import (
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)
from tests.conftest import create_test_client

_TEST_JWT_SECRET = "test-jwt-secret-key-with-at-least-32-chars"


def _build_auth_app(
    sqlite_session_factory,
    *,
    jwt_secret: str | None = _TEST_JWT_SECRET,
    app_env: str = "development",
):
    settings = Settings(
        app_env=app_env,
        database_url="sqlite+aiosqlite:///:memory:",
        redis_url="redis://localhost:6379/0",
        jwt_secret_key=SecretStr(jwt_secret) if jwt_secret is not None else None,
        jwt_algorithm="HS256",
        jwt_expire_minutes=60,
    )
    app = create_app(settings)
    app.state.session_factory = sqlite_session_factory
    return app


def test_jwt_settings_validation_and_secret_masking() -> None:
    s = Settings(jwt_secret_key=_TEST_JWT_SECRET)
    assert _TEST_JWT_SECRET not in repr(s)

    with pytest.raises(ValidationError):
        Settings(jwt_algorithm="none")
    with pytest.raises(ValidationError):
        Settings(jwt_expire_minutes=0)


def test_argon2_password_hashing_handles_long_passwords_without_truncation() -> None:
    pw_100 = "A" * 99 + "1"
    pw_100_diff_end = "A" * 99 + "2"
    hashed = hash_password(pw_100)
    assert hashed != pw_100
    assert verify_password(pw_100, hashed) is True
    # Proves >72 byte passwords are NOT truncated
    assert verify_password(pw_100_diff_end, hashed) is False


def test_jwt_strict_claim_and_algorithm_validation() -> None:
    settings = Settings(jwt_secret_key=SecretStr(_TEST_JWT_SECRET))
    uid = uuid.uuid4()
    token, expires_in = create_access_token(uid, settings)
    assert expires_in == 3600
    assert decode_access_token(token, settings) == uid

    now = datetime.now(timezone.utc)
    # Expired token
    expired = jwt.encode(
        {"sub": str(uid), "iat": int((now - timedelta(hours=2)).timestamp()), "exp": int((now - timedelta(hours=1)).timestamp())},
        _TEST_JWT_SECRET,
        algorithm="HS256",
    )
    with pytest.raises(Exception):
        decode_access_token(expired, settings)

    # Missing iat
    no_iat = jwt.encode(
        {"sub": str(uid), "exp": int((now + timedelta(hours=1)).timestamp())},
        _TEST_JWT_SECRET,
        algorithm="HS256",
    )
    with pytest.raises(Exception):
        decode_access_token(no_iat, settings)

    # Invalid sub UUID
    bad_sub = jwt.encode(
        {"sub": "not-a-uuid", "iat": int(now.timestamp()), "exp": int((now + timedelta(hours=1)).timestamp())},
        _TEST_JWT_SECRET,
        algorithm="HS256",
    )
    with pytest.raises(Exception):
        decode_access_token(bad_sub, settings)

    # Future iat
    future_iat = jwt.encode(
        {"sub": str(uid), "iat": int((now + timedelta(minutes=5)).timestamp()), "exp": int((now + timedelta(hours=1)).timestamp())},
        _TEST_JWT_SECRET,
        algorithm="HS256",
    )
    with pytest.raises(Exception):
        decode_access_token(future_iat, settings)

    # Wrong algorithm
    wrong_alg = jwt.encode(
        {"sub": str(uid), "iat": int(now.timestamp()), "exp": int((now + timedelta(hours=1)).timestamp())},
        _TEST_JWT_SECRET,
        algorithm="HS512",
    )
    with pytest.raises(Exception):
        decode_access_token(wrong_alg, settings)


async def test_register_normalizes_email_and_blocks_case_insensitive_duplicates(
    sqlite_session_factory, caplog
) -> None:
    app = _build_auth_app(sqlite_session_factory)
    with caplog.at_level(logging.INFO):
        async with await create_test_client(app) as client:
            r1 = await client.post(
                "/api/v1/auth/register",
                json={"email": "Alice@Example.com", "password": "StrongPassword123!"},
            )
            r2 = await client.post(
                "/api/v1/auth/register",
                json={"email": "alice@example.com", "password": "StrongPassword123!"},
            )

    assert r1.status_code == 201
    body = r1.json()
    assert body["email"] == "alice@example.com"
    assert body["is_active"] is True
    assert "password_hash" not in body
    assert "StrongPassword123!" not in caplog.text

    assert r2.status_code == 409

    # Also verify DB-level functional unique index ix_users_email_lower
    async with sqlite_session_factory() as session:
        session.add(User(email="ALICE@EXAMPLE.COM", password_hash="x"))
        with pytest.raises(IntegrityError):
            await session.commit()
        await session.rollback()


@pytest.mark.parametrize(
    "bad_password",
    [
        "short",
        "        ",
        "A" * 129,
    ],
)
async def test_register_rejects_invalid_and_oversized_passwords(
    sqlite_session_factory, bad_password: str
) -> None:
    app = _build_auth_app(sqlite_session_factory)
    async with await create_test_client(app) as client:
        resp = await client.post(
            "/api/v1/auth/register",
            json={"email": "bob@example.com", "password": bad_password},
        )
    assert resp.status_code == 422


async def test_login_me_and_auth_failures(sqlite_session_factory, caplog) -> None:
    app = _build_auth_app(sqlite_session_factory)
    with caplog.at_level(logging.INFO):
        async with await create_test_client(app) as client:
            await client.post(
                "/api/v1/auth/register",
                json={"email": "carol@example.com", "password": "CarolPassword123!"},
            )

            # Wrong password
            bad_pw = await client.post(
                "/api/v1/auth/login",
                json={"email": "carol@example.com", "password": "WrongPassword"},
            )
            assert bad_pw.status_code == 401

            # Unknown email
            bad_email = await client.post(
                "/api/v1/auth/login",
                json={"email": "nobody@example.com", "password": "CarolPassword123!"},
            )
            assert bad_email.status_code == 401

            # Successful login (case-insensitive email)
            ok_login = await client.post(
                "/api/v1/auth/login",
                json={"email": "CAROL@example.com", "password": "CarolPassword123!"},
            )
            assert ok_login.status_code == 200
            token_data = ok_login.json()
            assert token_data["token_type"] == "bearer"
            token = token_data["access_token"]

            # /me with valid token
            me_ok = await client.get(
                "/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"}
            )
            assert me_ok.status_code == 200
            assert me_ok.json()["email"] == "carol@example.com"
            assert "password_hash" not in me_ok.json()

            # /me without token or tampered token
            assert (await client.get("/api/v1/auth/me")).status_code == 401
            assert (
                await client.get(
                    "/api/v1/auth/me", headers={"Authorization": f"Bearer {token}x"}
                )
            ).status_code == 401

            # Deactivate user -> both /me and /login must reject with 401
            async with sqlite_session_factory() as session:
                u = (
                    await session.execute(
                        select(User).where(User.email == "carol@example.com")
                    )
                ).scalar_one()
                u.is_active = False
                await session.commit()

            assert (
                await client.get(
                    "/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"}
                )
            ).status_code == 401
            assert (
                await client.post(
                    "/api/v1/auth/login",
                    json={"email": "carol@example.com", "password": "CarolPassword123!"},
                )
            ).status_code == 401

    assert "CarolPassword123!" not in caplog.text
    assert _TEST_JWT_SECRET not in caplog.text
    assert token not in caplog.text


async def test_missing_or_weak_jwt_secret_fails_closed(sqlite_session_factory) -> None:
    app_no_secret = _build_auth_app(sqlite_session_factory, jwt_secret=None)
    async with await create_test_client(app_no_secret) as client:
        r_login = await client.post(
            "/api/v1/auth/login",
            json={"email": "a@example.com", "password": "password123"},
        )
        r_me = await client.get(
            "/api/v1/auth/me", headers={"Authorization": "Bearer some.jwt.token"}
        )
    assert r_login.status_code == 503
    assert r_me.status_code == 503

    from fastapi import HTTPException
    from pydantic import SecretStr, ValidationError

    with pytest.raises(ValidationError, match="32 characters"):
        Settings(
            app_env="production",
            database_url="sqlite+aiosqlite:///:memory:",
            jwt_secret_key=SecretStr("too-short"),
            cors_origins=["https://app.example.com"],
        )

    weak_prod_settings = Settings.model_construct(
        app_env="production",
        database_url="sqlite+aiosqlite:///:memory:",
        redis_url="redis://localhost:6379/0",
        jwt_secret_key=SecretStr("too-short"),
        cors_origins=["https://app.example.com"],
    )
    with pytest.raises(HTTPException) as prod_exc:
        create_app(weak_prod_settings)
    assert prod_exc.value.status_code == 503


def test_alembic_migration_chain_head_is_0006() -> None:
    alembic_ini = Path(__file__).resolve().parents[1] / "alembic.ini"
    cfg = AlembicConfig(str(alembic_ini))
    cfg.set_main_option("script_location", str(alembic_ini.parent / "alembic"))
    script = ScriptDirectory.from_config(cfg)
    assert script.get_current_head() == "0008_savings_attribution"
    rev_0006 = script.get_revision("0006_semantic_cache_768_dim")
    assert rev_0006 is not None
    assert rev_0006.down_revision == "0005_semantic_cache_foundation"
    revisions = [rev.revision for rev in script.walk_revisions()]
    assert revisions == [
        "0008_savings_attribution",
        "0007_budget_alerts",
        "0006_semantic_cache_768_dim",
        "0005_semantic_cache_foundation",
        "0004_case_insensitive_user_email",
        "0003_auth_and_api_keys",
        "0002_nullable_baseline_savings",
        "0001_initial_schema",
    ]
