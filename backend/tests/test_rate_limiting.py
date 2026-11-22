import httpx
from pydantic import SecretStr, ValidationError
import pytest
from starlette.requests import Request

from app.core.config import Settings
from app.main import create_app
from app.services.api_key_service import create_user_api_key
from app.services.rate_limit_service import extract_client_ip
from app.services.redis_service import RedisService
from tests.conftest import FakeAsyncRedis, create_test_client, seed_test_api_key


def _make_request(*, client_host: str, headers: dict[str, str] | None = None) -> Request:
    raw_headers = [
        (k.lower().encode("latin-1"), v.encode("latin-1"))
        for k, v in (headers or {}).items()
    ]
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/v1/auth/login",
        "headers": raw_headers,
        "client": (client_host, 12345),
    }
    return Request(scope)


def _ok_handler(_: httpx.Request) -> httpx.Response:
    return httpx.Response(
        status_code=200,
        json={
            "id": "chatcmpl-rl",
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
        },
    )


def test_rate_limit_settings_defaults_and_validation() -> None:
    defaults = Settings()
    assert defaults.rate_limit_enabled is True
    assert defaults.rate_limit_chat_per_api_key_per_minute == 60
    assert defaults.rate_limit_chat_per_user_per_minute == 120
    assert defaults.rate_limit_login_per_ip_per_minute == 20
    assert defaults.rate_limit_register_per_ip_per_hour == 10
    assert defaults.rate_limit_trusted_proxies == ["127.0.0.1", "::1"]

    with pytest.raises(ValidationError):
        Settings(rate_limit_chat_per_api_key_per_minute=0)
    with pytest.raises(ValidationError):
        Settings(rate_limit_register_per_ip_per_hour=0)
    with pytest.raises(ValidationError):
        Settings(rate_limit_trusted_proxies=["*"])
    with pytest.raises(ValidationError):
        Settings(rate_limit_trusted_proxies=["0.0.0.0/0"])
    with pytest.raises(ValidationError):
        Settings(rate_limit_trusted_proxies=["not-an-ip"])
    with pytest.raises(ValidationError):
        Settings(
            app_env="production",
            database_url="postgresql+asyncpg://prod:strong_pw@db.internal:5432/llm_optimizer",
            jwt_secret_key=SecretStr("a" * 32),
            cors_origins=["https://app.example.com"],
            rate_limit_trust_forwarded_headers=True,
            rate_limit_trusted_proxies=[],
        )


def test_trusted_proxy_ip_extraction_ignores_spoofed_headers_from_untrusted_peers() -> None:
    settings = Settings(rate_limit_trusted_proxies=["127.0.0.1", "172.18.0.0/16"])

    # Untrusted peer cannot spoof X-Forwarded-For or X-Real-IP
    untrusted = _make_request(
        client_host="203.0.113.50",
        headers={"X-Forwarded-For": "198.51.100.1", "X-Real-IP": "198.51.100.2"},
    )
    assert extract_client_ip(untrusted, settings) == "203.0.113.50"

    # Trusted proxy forwards client IP via rightmost untrusted hop in X-Forwarded-For
    trusted_xff = _make_request(
        client_host="172.18.0.5",
        headers={"X-Forwarded-For": "198.51.100.1, 198.51.100.99, 127.0.0.1"},
    )
    assert extract_client_ip(trusted_xff, settings) == "198.51.100.99"

    # Trusted proxy with X-Real-IP fallback
    trusted_real = _make_request(
        client_host="127.0.0.1",
        headers={"X-Real-IP": "198.51.100.77"},
    )
    assert extract_client_ip(trusted_real, settings) == "198.51.100.77"


async def test_chat_per_api_key_limit_window_expiry_and_key_isolation(
    sqlite_session_factory,
) -> None:
    user1, _, key1 = await seed_test_api_key(
        sqlite_session_factory, email="rl1@example.com", name="k1"
    )
    _, _, key2 = await seed_test_api_key(
        sqlite_session_factory, email="rl2@example.com", name="k2"
    )

    clock = [1000.0]
    fake_redis = FakeAsyncRedis()
    fake_redis._now = lambda: clock[0]

    settings = Settings(
        app_env="development",
        database_url="sqlite+aiosqlite:///:memory:",
        redis_url="redis://localhost:6379/0",
        openai_enabled=True,
        openai_api_key=SecretStr("sk-test"),
        openai_base_url="https://mock.openai.local/v1",
        rate_limit_chat_per_api_key_per_minute=2,
        rate_limit_chat_per_user_per_minute=10,
    )
    app = create_app(settings)
    app.state.session_factory = sqlite_session_factory
    app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(_ok_handler))
    app.state.redis_service = RedisService.from_client(fake_redis)  # type: ignore[arg-type]

    payload = {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "Hi"}]}
    try:
        async with await create_test_client(app) as client:
            assert (
                await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key1}"},
                    json=payload,
                )
            ).status_code == 200
            assert (
                await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key1}"},
                    json=payload,
                )
            ).status_code == 200

            limited = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {key1}"},
                json=payload,
            )
            assert limited.status_code == 429
            assert int(limited.headers["retry-after"]) >= 1

            # Different user/key is isolated and succeeds
            other = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {key2}"},
                json=payload,
            )
            assert other.status_code == 200

            # Advance clock past 60s window -> key1 resets
            clock[0] += 61.0
            after_expiry = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {key1}"},
                json=payload,
            )
            assert after_expiry.status_code == 200
    finally:
        await app.state.http_client.aclose()


async def test_chat_per_user_limit_cannot_be_bypassed_with_multiple_keys(
    sqlite_session_factory,
) -> None:
    user, _, key_a = await seed_test_api_key(
        sqlite_session_factory, email="multi-key@example.com", name="key-a"
    )
    async with sqlite_session_factory() as session:
        _, key_b = await create_user_api_key(session, user_id=user.id, name="key-b")

    fake_redis = FakeAsyncRedis()
    settings = Settings(
        app_env="development",
        database_url="sqlite+aiosqlite:///:memory:",
        redis_url="redis://localhost:6379/0",
        openai_enabled=True,
        openai_api_key=SecretStr("sk-test"),
        openai_base_url="https://mock.openai.local/v1",
        rate_limit_chat_per_api_key_per_minute=5,
        rate_limit_chat_per_user_per_minute=2,
    )
    app = create_app(settings)
    app.state.session_factory = sqlite_session_factory
    app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(_ok_handler))
    app.state.redis_service = RedisService.from_client(fake_redis)  # type: ignore[arg-type]

    payload = {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "Hi"}]}
    try:
        async with await create_test_client(app) as client:
            assert (
                await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key_a}"},
                    json=payload,
                )
            ).status_code == 200
            assert (
                await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key_b}"},
                    json=payload,
                )
            ).status_code == 200

            # Third request using key_b hits the shared per-user limit
            blocked = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {key_b}"},
                json=payload,
            )
            assert blocked.status_code == 429
            assert "User rate limit exceeded" in blocked.json()["error"]["message"]
            assert int(blocked.headers["retry-after"]) >= 1
    finally:
        await app.state.http_client.aclose()


async def test_auth_login_and_register_ip_rate_limits_and_redis_fail_open(
    sqlite_session_factory,
) -> None:
    fake_redis = FakeAsyncRedis()
    settings = Settings(
        app_env="development",
        database_url="sqlite+aiosqlite:///:memory:",
        redis_url="redis://localhost:6379/0",
        jwt_secret_key=SecretStr("test-secret-key-at-least-32-chars-long!!"),
        rate_limit_login_per_ip_per_minute=2,
        rate_limit_register_per_ip_per_hour=1,
    )
    app = create_app(settings)
    app.state.session_factory = sqlite_session_factory
    app.state.redis_service = RedisService.from_client(fake_redis)  # type: ignore[arg-type]

    async with await create_test_client(app) as client:
        r1 = await client.post(
            "/api/v1/auth/register",
            json={"email": "new1@example.com", "password": "StrongPassword123!"},
        )
        assert r1.status_code == 201
        r2 = await client.post(
            "/api/v1/auth/register",
            json={"email": "new2@example.com", "password": "StrongPassword123!"},
        )
        assert r2.status_code == 429
        assert int(r2.headers["retry-after"]) >= 1

        l1 = await client.post(
            "/api/v1/auth/login",
            json={"email": "new1@example.com", "password": "WrongPassword!"},
        )
        assert l1.status_code == 401
        l2 = await client.post(
            "/api/v1/auth/login",
            json={"email": "new1@example.com", "password": "StrongPassword123!"},
        )
        assert l2.status_code == 200
        l3 = await client.post(
            "/api/v1/auth/login",
            json={"email": "new1@example.com", "password": "StrongPassword123!"},
        )
        assert l3.status_code == 429
        assert int(l3.headers["retry-after"]) >= 1

    # Redis outage fails closed safely on login, register, and chat
    app.state.redis_service = RedisService.from_client(FakeAsyncRedis(should_fail=True))  # type: ignore[arg-type]
    async with await create_test_client(app) as client:
        outage_login = await client.post(
            "/api/v1/auth/login",
            json={"email": "new1@example.com", "password": "StrongPassword123!"},
        )
        assert outage_login.status_code == 503
        assert "redis://" not in outage_login.text

        outage_register = await client.post(
            "/api/v1/auth/register",
            json={"email": "new3@example.com", "password": "StrongPassword123!"},
        )
        assert outage_register.status_code == 503
        assert "redis://" not in outage_register.text


async def test_chat_rate_limiting_fails_closed_on_redis_outage(
    sqlite_session_factory,
) -> None:
    _, _, raw_key = await seed_test_api_key(
        sqlite_session_factory, email="rl-outage@example.com", name="k-outage"
    )
    settings = Settings(
        app_env="development",
        database_url="sqlite+aiosqlite:///:memory:",
        redis_url="redis://:secret_pw@localhost:6379/0",
        openai_enabled=True,
        openai_api_key=SecretStr("sk-test"),
        openai_base_url="https://mock.openai.local/v1",
    )
    app = create_app(settings)
    app.state.session_factory = sqlite_session_factory
    app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(_ok_handler))
    app.state.redis_service = RedisService.from_client(FakeAsyncRedis(should_fail=True))  # type: ignore[arg-type]

    try:
        async with await create_test_client(app) as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "Hi"}]},
            )
        assert resp.status_code == 503
        assert "secret_pw" not in resp.text
        assert "redis://" not in resp.text
    finally:
        await app.state.http_client.aclose()
