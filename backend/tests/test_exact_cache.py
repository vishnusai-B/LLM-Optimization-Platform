from decimal import Decimal
import uuid

import httpx
from pydantic import SecretStr
from sqlalchemy import select

from app.core.config import Settings
from app.main import create_app
from app.models import APIRequest, CostRecord, UsageRecord
from app.providers.base import ProviderCompletionResponse
from app.schemas.chat import ChatCompletionRequest, ChatMessage
from app.services.exact_cache_service import (
    build_exact_cache_key,
    get_exact_cached_completion,
    store_exact_cached_completion,
)
from app.services.pricing_seed import seed_default_pricing
from app.services.redis_service import RedisService
from tests.conftest import FakeAsyncRedis, create_test_client, seed_test_api_key


def _make_request(
    *,
    model: str = "gpt-4o-mini",
    messages: list[ChatMessage] | None = None,
    temperature: float | None = 0.0,
    max_tokens: int | None = None,
    stream: bool = False,
) -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model=model,
        messages=messages or [ChatMessage(role="user", content="Hello")],
        temperature=temperature,
        max_tokens=max_tokens,
        stream=stream,
    )


def _build_cached_chat_app(
    sqlite_session_factory,
    *,
    handler,
    redis_client: FakeAsyncRedis | None = None,
    cache_enabled: bool = True,
    exact_ttl: int = 3600,
):
    settings = Settings(
        app_env="development",
        database_url="sqlite+aiosqlite:///:memory:",
        redis_url="redis://localhost:6379/0",
        openai_enabled=True,
        openai_api_key=SecretStr("sk-test-secret"),
        openai_base_url="https://api.openai.com/v1",
        cache_enabled=cache_enabled,
        semantic_cache_enabled=False,
        exact_cache_ttl_seconds=exact_ttl,
    )
    app = create_app(settings)
    app.state.session_factory = sqlite_session_factory
    app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app.state.redis_service = RedisService.from_client(redis_client or FakeAsyncRedis())  # type: ignore[arg-type]
    return app


def _ok_response(
    content: str = "Tokyo",
    *,
    finish_reason: str = "stop",
    prompt_tokens: int = 100,
    completion_tokens: int = 20,
) -> httpx.Response:
    return httpx.Response(
        status_code=200,
        json={
            "id": "chatcmpl-upstream",
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        },
    )


def test_exact_cache_key_determinism_and_isolation() -> None:
    uid_a = uuid.uuid4()
    uid_b = uuid.uuid4()
    req_1 = _make_request(
        model="gpt-4o-mini",
        messages=[
            ChatMessage(role="system", content="Be concise."),
            ChatMessage(role="user", content="Capital of Japan?"),
        ],
        temperature=0.0,
        max_tokens=50,
    )
    req_2 = _make_request(
        model="gpt-4o-mini",
        messages=[
            ChatMessage(role="system", content="Be concise."),
            ChatMessage(role="user", content="Capital of Japan?"),
        ],
        temperature=0.0,
        max_tokens=50,
    )

    key_1 = build_exact_cache_key(uid_a, req_1)
    assert key_1.startswith("lco:exact:v1:")
    assert "Capital of Japan?" not in key_1

    # 1. Identical requests -> identical key
    assert key_1 == build_exact_cache_key(uid_a, req_2)
    # 2. Different user IDs -> different keys
    assert key_1 != build_exact_cache_key(uid_b, req_1)
    # 3. Different models -> different keys
    assert key_1 != build_exact_cache_key(
        uid_a,
        _make_request(model="gpt-4o", messages=req_1.messages, temperature=0.0, max_tokens=50),
    )
    # 4. Different messages (including system prompt) -> different keys
    assert key_1 != build_exact_cache_key(
        uid_a,
        _make_request(
            model="gpt-4o-mini",
            messages=[
                ChatMessage(role="system", content="Be verbose."),
                ChatMessage(role="user", content="Capital of Japan?"),
            ],
            temperature=0.0,
            max_tokens=50,
        ),
    )
    # 5. Different response-affecting parameters -> different keys
    assert key_1 != build_exact_cache_key(
        uid_a,
        _make_request(model="gpt-4o-mini", messages=req_1.messages, temperature=0.0, max_tokens=100),
    )


async def test_exact_cache_redis_ttl_miss_outage_and_malformed_json() -> None:
    class RecordingRedis(FakeAsyncRedis):
        def __init__(self, *, should_fail: bool = False) -> None:
            super().__init__(should_fail=should_fail)
            self.last_ttl: int | None = None

        async def set(self, key: str, value: str, ex: int | None = None) -> bool:
            self.last_ttl = ex
            return await super().set(key, value, ex=ex)

    fake_redis = RecordingRedis()
    svc = RedisService.from_client(fake_redis)  # type: ignore[arg-type]
    result = ProviderCompletionResponse(
        provider_name="openai",
        model_name="gpt-4o-mini",
        content="Tokyo",
        input_tokens=10,
        output_tokens=2,
        total_tokens=12,
        finish_reason="stop",
    )

    # 6. Cache TTL is passed correctly
    stored = await store_exact_cached_completion(svc, "lco:exact:v1:abc", result, ttl_seconds=1800)
    assert stored is True
    assert fake_redis.last_ttl == 1800

    # 7. Redis miss
    assert await get_exact_cached_completion(svc, "lco:exact:v1:missing") is None

    # 8. Redis unavailable fallback
    down_svc = RedisService.from_client(RecordingRedis(should_fail=True))  # type: ignore[arg-type]
    assert await get_exact_cached_completion(down_svc, "lco:exact:v1:abc") is None
    assert await store_exact_cached_completion(down_svc, "lco:exact:v1:abc", result, ttl_seconds=60) is False

    # 9. Malformed JSON becomes a cache miss
    await fake_redis.set("lco:exact:v1:corrupt", "{not-valid-json", ex=60)
    assert await get_exact_cached_completion(svc, "lco:exact:v1:corrupt") is None


async def test_chat_exact_cache_hit_telemetry_and_cost_savings(sqlite_session_factory) -> None:
    await seed_default_pricing(sqlite_session_factory)
    _, _, raw_key = await seed_test_api_key(sqlite_session_factory)
    fake_redis = FakeAsyncRedis()
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _ok_response("Tokyo", prompt_tokens=1000, completion_tokens=500)

    app = _build_cached_chat_app(sqlite_session_factory, handler=handler, redis_client=fake_redis)
    payload = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "Capital of Japan?"}],
        "temperature": 0.0,
    }
    try:
        async with await create_test_client(app) as client:
            first = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json=payload,
            )
            second = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json=payload,
            )
    finally:
        await app.state.http_client.aclose()

    assert first.status_code == 200
    assert second.status_code == 200
    # 10. Cache hit skips provider call
    assert calls == 1
    assert second.json()["choices"][0]["message"]["content"] == "Tokyo"

    async with sqlite_session_factory() as session:
        reqs = (
            await session.execute(select(APIRequest).order_by(APIRequest.created_at.asc()))
        ).scalars().all()
        assert len(reqs) == 2
        miss_req, hit_req = reqs[0], reqs[1]
        assert miss_req.cache_hit is False
        assert miss_req.cache_type is None
        # 11. Cache hit records cache_hit=True, cache_type="exact"
        assert hit_req.cache_hit is True
        assert hit_req.cache_type == "exact"

        hit_usage = (
            await session.execute(select(UsageRecord).where(UsageRecord.api_request_id == hit_req.id))
        ).scalar_one()
        assert hit_usage.input_tokens == 0
        assert hit_usage.output_tokens == 0
        assert hit_usage.total_tokens == 0
        assert hit_usage.provider_id is None

        # 12. Zero actual cost and full baseline savings (gpt-4o: $2.50/1M in, $10/1M out -> $0.00750000)
        hit_cost = (
            await session.execute(select(CostRecord).where(CostRecord.api_request_id == hit_req.id))
        ).scalar_one()
        assert hit_cost.actual_cost_usd == Decimal("0.00000000")
        assert hit_cost.baseline_cost_usd == Decimal("0.00750000")
        assert hit_cost.savings_usd == Decimal("0.00750000")


async def test_chat_exact_cache_bypass_rules(sqlite_session_factory) -> None:
    _, _, raw_key = await seed_test_api_key(sqlite_session_factory, email="bypass@example.com")
    fake_redis = FakeAsyncRedis()
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _ok_response("ok")

    app = _build_cached_chat_app(sqlite_session_factory, handler=handler, redis_client=fake_redis)
    try:
        async with await create_test_client(app) as client:
            # 13. Omitted temperature bypasses cache
            for _ in range(2):
                r = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {raw_key}"},
                    json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "No temp"}]},
                )
                assert r.status_code == 200

            # 14. Non-zero temperature bypasses cache
            for _ in range(2):
                r = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {raw_key}"},
                    json={
                        "model": "gpt-4o-mini",
                        "messages": [{"role": "user", "content": "Warm temp"}],
                        "temperature": 0.5,
                    },
                )
                assert r.status_code == 200

            # 15. Streaming request bypasses cache
            r_stream = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "Stream"}],
                    "temperature": 0.0,
                    "stream": True,
                },
            )
            assert r_stream.status_code == 400

            # 16. X-Cache-Bypass: true bypasses lookup and storage
            for _ in range(2):
                r_bypass = await client.post(
                    "/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {raw_key}",
                        "X-Cache-Bypass": "true",
                    },
                    json={
                        "model": "gpt-4o-mini",
                        "messages": [{"role": "user", "content": "Bypassed"}],
                        "temperature": 0.0,
                    },
                )
                assert r_bypass.status_code == 200
    finally:
        await app.state.http_client.aclose()

    assert calls == 6
    assert fake_redis._store == {}


async def test_chat_exact_cache_excludes_failures_incomplete_and_tolerates_redis_store_error(
    sqlite_session_factory,
) -> None:
    _, _, raw_key = await seed_test_api_key(sqlite_session_factory, email="edge@example.com")
    fake_redis = FakeAsyncRedis()
    mode = "fail"
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if mode == "fail":
            return httpx.Response(status_code=500, json={"error": {"message": "upstream err"}})
        if mode == "incomplete":
            return _ok_response("partial", finish_reason="length")
        return _ok_response("complete", finish_reason="stop")

    app = _build_cached_chat_app(sqlite_session_factory, handler=handler, redis_client=fake_redis)
    try:
        async with await create_test_client(app) as client:
            # 17. Provider failures are not cached
            r_fail = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "Fail"}],
                    "temperature": 0.0,
                },
            )
            assert r_fail.status_code == 502

            # 18. Incomplete responses (finish_reason="length") are not cached
            mode = "incomplete"
            for _ in range(2):
                r_len = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {raw_key}"},
                    json={
                        "model": "gpt-4o-mini",
                        "messages": [{"role": "user", "content": "Truncated"}],
                        "temperature": 0.0,
                    },
                )
                assert r_len.status_code == 200
            assert fake_redis._store == {}

            # 19. Redis store failure does not fail a successful provider response
            mode = "ok"
            app.state.settings = app.state.settings.model_copy(update={"rate_limit_enabled": False})
            app.state.redis_service = RedisService.from_client(FakeAsyncRedis(should_fail=True))  # type: ignore[arg-type]
            r_ok = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "Still succeeds"}],
                    "temperature": 0.0,
                },
            )
            assert r_ok.status_code == 200
            assert r_ok.json()["choices"][0]["message"]["content"] == "complete"
    finally:
        await app.state.http_client.aclose()

    assert calls == 4
