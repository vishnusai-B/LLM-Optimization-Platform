from datetime import datetime, timedelta, timezone
import hashlib
import logging
import uuid

from pydantic import SecretStr
import pytest
from sqlalchemy import select

from app.core.config import Settings
from app.main import create_app
from app.models import APIKey, User
from app.services.api_key_service import authenticate_api_key
from tests.conftest import create_test_client

_TEST_JWT_SECRET = "test-jwt-secret-key-with-at-least-32-chars"


def _build_keys_app(sqlite_session_factory):
    settings = Settings(
        app_env="development",
        database_url="sqlite+aiosqlite:///:memory:",
        redis_url="redis://localhost:6379/0",
        jwt_secret_key=SecretStr(_TEST_JWT_SECRET),
    )
    app = create_app(settings)
    app.state.session_factory = sqlite_session_factory
    return app


async def _register_and_login(client, email: str, password: str = "StrongPass123!") -> str:
    reg = await client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": password},
    )
    assert reg.status_code == 201
    login = await client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": password},
    )
    assert login.status_code == 200
    return login.json()["access_token"]


async def test_create_key_stores_sha256_and_returns_raw_once(
    sqlite_session_factory, caplog
) -> None:
    app = _build_keys_app(sqlite_session_factory)
    with caplog.at_level(logging.INFO):
        async with await create_test_client(app) as client:
            token = await _register_and_login(client, "alice@example.com")
            headers = {"Authorization": f"Bearer {token}"}

            resp = await client.post(
                "/api/v1/keys",
                headers=headers,
                json={"name": "  prod-service  "},
            )
            assert resp.status_code == 201
            created = resp.json()
            raw_key = created["api_key"]
            assert raw_key.startswith("lco_live_")
            assert len(raw_key) == len("lco_live_") + 48
            assert created["name"] == "prod-service"
            assert created["key_prefix"] == raw_key[:16]
            assert created["is_active"] is True
            assert created["last_used_at"] is None
            assert "key_hash" not in created

            # Listing never returns raw key or key_hash
            listed = await client.get("/api/v1/keys", headers=headers)
            assert listed.status_code == 200
            items = listed.json()
            assert len(items) == 1
            assert "api_key" not in items[0]
            assert "key_hash" not in items[0]

    expected_hash = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()
    async with sqlite_session_factory() as session:
        stored = (await session.execute(select(APIKey))).scalar_one()
    assert stored.key_hash == expected_hash
    assert stored.key_prefix == raw_key[:16]

    assert raw_key not in caplog.text
    assert expected_hash not in caplog.text


@pytest.mark.parametrize(
    "payload",
    [
        {"name": ""},
        {"name": "   "},
        {"name": "x" * 121},
        {
            "name": "expired",
            "expires_at": (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat(),
        },
        {
            "name": "naive-tz",
            "expires_at": "2030-01-01T00:00:00",
        },
    ],
)
async def test_create_key_validation_rejects_bad_name_and_expiration(
    sqlite_session_factory, payload: dict
) -> None:
    app = _build_keys_app(sqlite_session_factory)
    async with await create_test_client(app) as client:
        token = await _register_and_login(client, "val@example.com")
        resp = await client.post(
            "/api/v1/keys",
            headers={"Authorization": f"Bearer {token}"},
            json=payload,
        )
    assert resp.status_code == 422


async def test_create_key_with_future_expiration_succeeds(sqlite_session_factory) -> None:
    app = _build_keys_app(sqlite_session_factory)
    future = (datetime.now(timezone.utc) + timedelta(days=30)).isoformat()
    async with await create_test_client(app) as client:
        token = await _register_and_login(client, "exp@example.com")
        resp = await client.post(
            "/api/v1/keys",
            headers={"Authorization": f"Bearer {token}"},
            json={"name": "expiring-key", "expires_at": future},
        )
    assert resp.status_code == 201
    assert resp.json()["expires_at"] is not None


async def test_user_isolation_and_idempotent_revocation(
    sqlite_session_factory, caplog
) -> None:
    app = _build_keys_app(sqlite_session_factory)
    with caplog.at_level(logging.INFO):
        async with await create_test_client(app) as client:
            tok_a = await _register_and_login(client, "usera@example.com")
            tok_b = await _register_and_login(client, "userb@example.com")

            create_a = await client.post(
                "/api/v1/keys",
                headers={"Authorization": f"Bearer {tok_a}"},
                json={"name": "key-a"},
            )
            key_a_id = create_a.json()["id"]
            raw_a = create_a.json()["api_key"]

            # User B cannot see User A's keys
            list_b = await client.get(
                "/api/v1/keys", headers={"Authorization": f"Bearer {tok_b}"}
            )
            assert list_b.status_code == 200
            assert list_b.json() == []

            # User B cannot revoke User A's key -> 404
            cross_revoke = await client.post(
                f"/api/v1/keys/{key_a_id}/revoke",
                headers={"Authorization": f"Bearer {tok_b}"},
            )
            assert cross_revoke.status_code == 404

            # User A revokes -> 200, no raw key or hash in response
            rev1 = await client.post(
                f"/api/v1/keys/{key_a_id}/revoke",
                headers={"Authorization": f"Bearer {tok_a}"},
            )
            assert rev1.status_code == 200
            rev1_body = rev1.json()
            assert rev1_body["is_active"] is False
            assert rev1_body["revoked_at"] is not None
            assert "api_key" not in rev1_body
            assert "key_hash" not in rev1_body

            # Repeated revocation is idempotent
            rev2 = await client.post(
                f"/api/v1/keys/{key_a_id}/revoke",
                headers={"Authorization": f"Bearer {tok_a}"},
            )
            assert rev2.status_code == 200
            assert rev2.json()["revoked_at"] == rev1_body["revoked_at"]

    assert raw_a not in caplog.text


async def test_keys_endpoints_require_authentication(sqlite_session_factory) -> None:
    app = _build_keys_app(sqlite_session_factory)
    async with await create_test_client(app) as client:
        assert (await client.post("/api/v1/keys", json={"name": "k"})).status_code == 401
        assert (await client.get("/api/v1/keys")).status_code == 401
        assert (
            await client.post(f"/api/v1/keys/{uuid.uuid4()}/revoke")
        ).status_code == 401


async def test_authenticate_api_key_lifecycle_and_last_used(
    sqlite_session_factory,
) -> None:
    app = _build_keys_app(sqlite_session_factory)
    async with await create_test_client(app) as client:
        tok = await _register_and_login(client, "authkey@example.com")
        headers = {"Authorization": f"Bearer {tok}"}

        k1_resp = await client.post("/api/v1/keys", headers=headers, json={"name": "valid"})
        raw_valid = k1_resp.json()["api_key"]
        k1_id = uuid.UUID(k1_resp.json()["id"])

        k2_resp = await client.post(
            "/api/v1/keys",
            headers=headers,
            json={
                "name": "soon-expired",
                "expires_at": (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat(),
            },
        )
        raw_expiring = k2_resp.json()["api_key"]
        k2_id = uuid.UUID(k2_resp.json()["id"])

    async with sqlite_session_factory() as session:
        # Invalid key -> None
        assert await authenticate_api_key(session, "lco_live_invalid") is None
        assert await authenticate_api_key(session, "") is None

        # Valid key -> succeeds & updates last_used_at
        res = await authenticate_api_key(session, raw_valid)
        assert res is not None
        authed_key, authed_user = res
        assert authed_key.id == k1_id
        assert authed_key.last_used_at is not None
        assert authed_user.email == "authkey@example.com"

        # Expired key -> None & last_used_at stays None
        exp_obj = (await session.execute(select(APIKey).where(APIKey.id == k2_id))).scalar_one()
        exp_obj.expires_at = datetime.now(timezone.utc) - timedelta(seconds=5)
        await session.commit()
        assert await authenticate_api_key(session, raw_expiring) is None
        await session.refresh(exp_obj)
        assert exp_obj.last_used_at is None

        # Revoked key -> None
        authed_key.is_active = False
        authed_key.revoked_at = datetime.now(timezone.utc)
        await session.commit()
        assert await authenticate_api_key(session, raw_valid) is None

        # Restore key, deactivate user -> None
        authed_key.is_active = True
        authed_key.revoked_at = None
        authed_user.is_active = False
        await session.commit()
        assert await authenticate_api_key(session, raw_valid) is None
