from datetime import datetime, timedelta, timezone
from decimal import Decimal
import logging

import httpx
from pydantic import SecretStr
import pytest
from sqlalchemy import select

from app.core.config import Settings
from app.main import create_app
from app.models import APIKey, APIRequest, CostRecord, UsageRecord, User
from app.services.auth_service import create_access_token
from app.services.pricing_seed import seed_default_pricing
from tests.conftest import create_test_client, seed_test_api_key


def _build_chat_auth_app(
    sqlite_session_factory,
    *,
    handler,
    openai_secret: str = "sk-provider-secret-do-not-leak",
):
    settings = Settings(
        app_env="development",
        database_url="sqlite+aiosqlite:///:memory:",
        redis_url="redis://localhost:6379/0",
        openai_enabled=True,
        openai_api_key=SecretStr(openai_secret),
    )
    app = create_app(settings)
    app.state.session_factory = sqlite_session_factory
    app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return app


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "Basic dXNlcjpwYXNz"},
        {"Authorization": "Bearer"},
        {"Authorization": "Bearer    "},
        {"Authorization": "Bearer lco_live_doesnotexist"},
    ],
)
async def test_missing_malformed_or_invalid_api_key_returns_401_without_calling_provider(
    sqlite_session_factory, headers: dict[str, str]
) -> None:
    provider_called = {"count": 0}

    def handler(_: httpx.Request) -> httpx.Response:
        provider_called["count"] += 1
        return httpx.Response(status_code=200, json={})

    app = _build_chat_auth_app(sqlite_session_factory, handler=handler)
    try:
        async with await create_test_client(app) as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers=headers,
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "Hello"}],
                },
            )
    finally:
        await app.state.http_client.aclose()

    assert resp.status_code == 401
    assert resp.json()["error"]["code"] == 401
    assert provider_called["count"] == 0


async def test_expired_revoked_inactive_key_and_inactive_user_return_401(
    sqlite_session_factory,
) -> None:
    provider_called = {"count": 0}

    def handler(_: httpx.Request) -> httpx.Response:
        provider_called["count"] += 1
        return httpx.Response(status_code=200, json={})

    user, key, raw_key = await seed_test_api_key(
        sqlite_session_factory, email="states@example.com"
    )
    app = _build_chat_auth_app(sqlite_session_factory, handler=handler)
    auth_headers = {"Authorization": f"Bearer {raw_key}"}
    payload = {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "Hi"}]}

    try:
        async with await create_test_client(app) as client:
            # 1. Expired key
            async with sqlite_session_factory() as session:
                db_key = (
                    await session.execute(select(APIKey).where(APIKey.id == key.id))
                ).scalar_one()
                db_key.expires_at = datetime.now(timezone.utc) - timedelta(minutes=1)
                await session.commit()
            assert (
                await client.post("/v1/chat/completions", headers=auth_headers, json=payload)
            ).status_code == 401

            # 2. Revoked key
            async with sqlite_session_factory() as session:
                db_key = (
                    await session.execute(select(APIKey).where(APIKey.id == key.id))
                ).scalar_one()
                db_key.expires_at = None
                db_key.is_active = False
                db_key.revoked_at = datetime.now(timezone.utc)
                await session.commit()
            assert (
                await client.post("/v1/chat/completions", headers=auth_headers, json=payload)
            ).status_code == 401

            # 3. Inactive key (without revoked_at)
            async with sqlite_session_factory() as session:
                db_key = (
                    await session.execute(select(APIKey).where(APIKey.id == key.id))
                ).scalar_one()
                db_key.revoked_at = None
                db_key.is_active = False
                await session.commit()
            assert (
                await client.post("/v1/chat/completions", headers=auth_headers, json=payload)
            ).status_code == 401

            # 4. Inactive user
            async with sqlite_session_factory() as session:
                db_key = (
                    await session.execute(select(APIKey).where(APIKey.id == key.id))
                ).scalar_one()
                db_user = (
                    await session.execute(select(User).where(User.id == user.id))
                ).scalar_one()
                db_key.is_active = True
                db_user.is_active = False
                await session.commit()
            assert (
                await client.post("/v1/chat/completions", headers=auth_headers, json=payload)
            ).status_code == 401
    finally:
        await app.state.http_client.aclose()

    assert provider_called["count"] == 0
    async with sqlite_session_factory() as session:
        refreshed_key = (
            await session.execute(select(APIKey).where(APIKey.id == key.id))
        ).scalar_one()
    assert refreshed_key.last_used_at is None


async def test_valid_api_key_persists_api_key_id_usage_cost_and_redacts_logs(
    sqlite_session_factory, caplog
) -> None:
    await seed_default_pricing(sqlite_session_factory)
    _, key, raw_key = await seed_test_api_key(
        sqlite_session_factory, email="valid-proxy@example.com"
    )
    assert key.last_used_at is None

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code=200,
            json={
                "id": "chatcmpl-auth-ok",
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "SECRET_REPLY"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
            },
        )

    app = _build_chat_auth_app(sqlite_session_factory, handler=handler)
    with caplog.at_level(logging.INFO):
        try:
            async with await create_test_client(app) as client:
                resp = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {raw_key}"},
                    json={
                        "model": "gpt-4o-mini",
                        "messages": [
                            {"role": "user", "content": "SECRET_PROMPT_CONTENT"}
                        ],
                    },
                )
        finally:
            await app.state.http_client.aclose()

    assert resp.status_code == 200
    assert raw_key not in caplog.text
    assert key.key_hash not in caplog.text
    assert "sk-provider-secret-do-not-leak" not in caplog.text
    assert "SECRET_PROMPT_CONTENT" not in caplog.text
    assert "SECRET_REPLY" not in caplog.text

    async with sqlite_session_factory() as session:
        refreshed_key = (
            await session.execute(select(APIKey).where(APIKey.id == key.id))
        ).scalar_one()
        req = (await session.execute(select(APIRequest))).scalar_one()
        usage = (await session.execute(select(UsageRecord))).scalar_one()
        cost = (await session.execute(select(CostRecord))).scalar_one()

    assert refreshed_key.last_used_at is not None
    assert req.api_key_id == key.id
    assert usage.total_tokens == 150
    assert cost.actual_cost_usd == Decimal("0.00004500")


async def test_failed_provider_request_still_persists_api_key_id(
    sqlite_session_factory,
) -> None:
    _, key, raw_key = await seed_test_api_key(
        sqlite_session_factory, email="fail-proxy@example.com"
    )

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code=429, json={"error": {"message": "rate limit"}})

    app = _build_chat_auth_app(sqlite_session_factory, handler=handler)
    try:
        async with await create_test_client(app) as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "Hello"}],
                },
            )
    finally:
        await app.state.http_client.aclose()

    assert resp.status_code == 429
    async with sqlite_session_factory() as session:
        req = (await session.execute(select(APIRequest))).scalar_one()
        usages = (await session.execute(select(UsageRecord))).scalars().all()
        costs = (await session.execute(select(CostRecord))).scalars().all()

    assert req.api_key_id == key.id
    assert req.status_code == 429
    assert len(usages) == 0
    assert len(costs) == 0


async def test_dashboard_jwt_rejected_on_chat_endpoint_without_calling_provider(
    sqlite_session_factory, caplog
) -> None:
    provider_called = {"count": 0}

    def handler(_: httpx.Request) -> httpx.Response:
        provider_called["count"] += 1
        return httpx.Response(status_code=200, json={})

    user, _, _ = await seed_test_api_key(
        sqlite_session_factory, email="jwt-reject@example.com"
    )
    settings = Settings(
        app_env="development",
        database_url="sqlite+aiosqlite:///:memory:",
        redis_url="redis://localhost:6379/0",
        openai_enabled=True,
        openai_api_key=SecretStr("sk-provider-secret-do-not-leak"),
        jwt_secret_key=SecretStr("test-jwt-secret-key-with-at-least-32-chars"),
    )
    app = create_app(settings)
    app.state.session_factory = sqlite_session_factory
    app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    jwt_token, _ = create_access_token(user.id, settings)

    with caplog.at_level(logging.INFO):
        try:
            async with await create_test_client(app) as client:
                resp = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {jwt_token}"},
                    json={
                        "model": "gpt-4o-mini",
                        "messages": [{"role": "user", "content": "Hello"}],
                    },
                )
        finally:
            await app.state.http_client.aclose()

    assert resp.status_code == 401
    assert resp.json()["error"]["code"] == 401
    assert provider_called["count"] == 0
    assert jwt_token not in caplog.text
