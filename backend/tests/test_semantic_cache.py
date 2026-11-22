from datetime import datetime, timedelta, timezone
import math
import uuid

import pytest
from sqlalchemy import select
from sqlalchemy.exc import OperationalError

from app.core.config import Settings
from app.models import SemanticCacheEntry, User
from app.providers.base import (
    BaseProviderAdapter,
    ProviderCompletionResponse,
    ProviderTimeoutError,
)
from app.schemas.chat import ChatCompletionRequest, ChatMessage
from app.services.auth_service import hash_password
from app.services.semantic_cache_service import (
    build_normalized_fingerprint,
    build_semantic_parameter_hash,
    extract_final_user_prompt,
    lookup_semantic_cache,
    normalize_prompt_text,
    store_semantic_cache_entry,
)


def _make_req(
    *,
    model: str = "gpt-4o-mini",
    messages: list[ChatMessage] | None = None,
    temperature: float | None = 0.0,
    max_tokens: int | None = None,
    stream: bool = False,
) -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model=model,
        messages=messages or [ChatMessage(role="user", content="Capital of Japan?")],
        temperature=temperature,
        max_tokens=max_tokens,
        stream=stream,
    )


def _unit_vec(index: int = 0) -> list[float]:
    vec = [0.0] * 768
    vec[index] = 1.0
    return vec


class _StubEmbeddingAdapter(BaseProviderAdapter):
    provider_name = "openai"

    def __init__(
        self,
        *,
        provider_name: str = "openai",
        vector: list[float] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.provider_name = provider_name
        self._vector = vector if vector is not None else _unit_vec(0)
        self._error = error
        self.embedding_calls = 0
        self.last_model: str | None = None
        self.last_dimensions: int | None = None

    async def chat_completion(self, payload: dict[str, object]) -> ProviderCompletionResponse:
        raise NotImplementedError

    async def create_embedding(
        self,
        *,
        text: str,
        model: str,
        dimensions: int | None = None,
    ) -> list[float]:
        self.embedding_calls += 1
        self.last_model = model
        self.last_dimensions = dimensions
        if self._error is not None:
            raise self._error
        return self._vector


def _complete_response(content: str = "Tokyo", *, finish_reason: str | None = "stop") -> ProviderCompletionResponse:
    return ProviderCompletionResponse(
        provider_name="openai",
        model_name="gpt-4o-mini",
        content=content,
        input_tokens=10,
        output_tokens=2,
        total_tokens=12,
        finish_reason=finish_reason,
    )


def test_prompt_normalization_and_blank_rejection() -> None:
    # 1. Prompt normalization preserves case & punctuation, collapses whitespace
    assert normalize_prompt_text("  What   is\n\tTokyo's  population?  ") == "What is Tokyo's population?"
    # 2. Blank/missing final user message rejection
    with pytest.raises(ValueError):
        normalize_prompt_text("   \n\t  ")
    assistant_last = _make_req(
        messages=[
            ChatMessage(role="user", content="Hi"),
            ChatMessage(role="assistant", content="Hello"),
        ]
    )
    assert extract_final_user_prompt(assistant_last) is None


def test_parameter_hash_and_fingerprint_isolation() -> None:
    req_a = _make_req(
        messages=[
            ChatMessage(role="system", content="Be concise."),
            ChatMessage(role="user", content="Capital of Japan?"),
        ],
        max_tokens=50,
    )
    req_a_rephrased = _make_req(
        messages=[
            ChatMessage(role="system", content="Be concise."),
            ChatMessage(role="user", content="What is Japan's capital city?"),
        ],
        max_tokens=50,
    )
    # 3. Deterministic parameter hash (ignores final user prompt)
    assert build_semantic_parameter_hash(req_a) == build_semantic_parameter_hash(req_a_rephrased)

    # 4. System/developer message isolation
    req_diff_sys = _make_req(
        messages=[
            ChatMessage(role="developer", content="Reply in JSON."),
            ChatMessage(role="user", content="Capital of Japan?"),
        ],
        max_tokens=50,
    )
    assert build_semantic_parameter_hash(req_a) != build_semantic_parameter_hash(req_diff_sys)

    # 5. Prior conversation turn isolation
    req_multi_turn = _make_req(
        messages=[
            ChatMessage(role="system", content="Be concise."),
            ChatMessage(role="user", content="Tell me about Tokyo."),
            ChatMessage(role="assistant", content="Tokyo is in Japan."),
            ChatMessage(role="user", content="Capital of Japan?"),
        ],
        max_tokens=50,
    )
    assert build_semantic_parameter_hash(req_a) != build_semantic_parameter_hash(req_multi_turn)

    # 6. Different models produce different parameter hashes
    req_diff_model = _make_req(
        model="gpt-4o",
        messages=req_a.messages,
        max_tokens=50,
    )
    assert build_semantic_parameter_hash(req_a) != build_semantic_parameter_hash(req_diff_model)

    fp_1 = build_normalized_fingerprint("Capital of Japan?", build_semantic_parameter_hash(req_a))
    fp_2 = build_normalized_fingerprint("Capital of Japan?", build_semantic_parameter_hash(req_a))
    assert fp_1 == fp_2


class _ScalarResult:
    def __init__(self, obj: object) -> None:
        self._obj = obj

    def scalar_one_or_none(self) -> object:
        return self._obj


class _MockSession:
    def __init__(self, entries: list[SemanticCacheEntry], *, fail_exec: bool = False) -> None:
        self._entries = entries
        self._fail_exec = fail_exec
        self.last_stmt_sql: str | None = None

    async def __aenter__(self) -> "_MockSession":
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    async def execute(self, stmt: object) -> _ScalarResult:
        if self._fail_exec:
            raise OperationalError("SELECT 1", {}, Exception("db down"))
        # Simulate SQL WHERE predicates (user_id, model, parameter_hash, expires_at, cosine distance)
        # by inspecting compiled statement parameters and ordering by cosine distance.
        compiled = stmt.compile()  # type: ignore[attr-defined]
        self.last_stmt_sql = str(compiled)
        params = compiled.params
        user_id = next(v for k, v in params.items() if "user_id" in k)
        model = next(v for k, v in params.items() if "model" in k)
        param_hash = next(v for k, v in params.items() if "parameter_hash" in k)
        now = next(v for k, v in params.items() if "expires_at" in k)
        query_vec = next(v for v in params.values() if isinstance(v, list) and len(v) == 768)
        max_dist = next(v for v in params.values() if isinstance(v, float) and 0.0 <= v <= 2.0)

        def cosine_dist(a: list[float], b: list[float]) -> float:
            dot = sum(x * y for x, y in zip(a, b))
            na = math.sqrt(sum(x * x for x in a))
            nb = math.sqrt(sum(y * y for y in b))
            return 1.0 - (dot / (na * nb))

        matching = []
        for entry in self._entries:
            if entry.user_id != user_id or entry.model != model or entry.parameter_hash != param_hash:
                continue
            if entry.expires_at <= now:
                continue
            dist = cosine_dist(entry.embedding, query_vec)
            if dist <= max_dist:
                matching.append((dist, entry))
        matching.sort(key=lambda pair: pair[0])
        return _ScalarResult(matching[0][1] if matching else None)


def _mock_session_factory(entries: list[SemanticCacheEntry], *, fail_exec: bool = False):
    session = _MockSession(entries, fail_exec=fail_exec)

    def factory() -> _MockSession:
        return session

    return factory, session


async def test_semantic_lookup_isolation_expiry_threshold_and_validation() -> None:
    settings = Settings(semantic_cache_similarity_threshold=0.92)
    user_a = uuid.uuid4()
    user_b = uuid.uuid4()
    req = _make_req()
    param_hash = build_semantic_parameter_hash(req)
    now = datetime.now(timezone.utc)

    # Candidate with high similarity (~0.98) for user_a
    near_vec = [0.0] * 768
    near_vec[0] = 0.98
    near_vec[1] = math.sqrt(1.0 - 0.98**2)

    valid_entry = SemanticCacheEntry(
        user_id=user_a,
        model="gpt-4o-mini",
        parameter_hash=param_hash,
        normalized_fingerprint="f" * 64,
        embedding=near_vec,
        response_json={
            "provider_name": "openai",
            "model_name": "gpt-4o-mini",
            "content": "Tokyo",
            "input_tokens": 10,
            "output_tokens": 2,
            "total_tokens": 12,
            "finish_reason": "stop",
        },
        created_at=now - timedelta(minutes=5),
        expires_at=now + timedelta(hours=1),
    )
    expired_entry = SemanticCacheEntry(
        user_id=user_a,
        model="gpt-4o-mini",
        parameter_hash=param_hash,
        normalized_fingerprint="e" * 64,
        embedding=_unit_vec(0),
        response_json=valid_entry.response_json,
        created_at=now - timedelta(hours=2),
        expires_at=now - timedelta(minutes=1),
    )

    # 7. Different users cannot match; 8. Expired entries excluded; 9. Qualifying candidate accepted
    factory, session = _mock_session_factory([expired_entry, valid_entry])
    adapter = _StubEmbeddingAdapter(vector=_unit_vec(0))

    res_b = await lookup_semantic_cache(
        factory,  # type: ignore[arg-type]
        user_id=user_b,
        body=req,
        adapter=adapter,
        settings=settings,
    )
    assert res_b.hit is None
    assert "semantic_cache_entries.user_id =" in (session.last_stmt_sql or "")

    res_a = await lookup_semantic_cache(
        factory,  # type: ignore[arg-type]
        user_id=user_a,
        body=req,
        adapter=adapter,
        settings=settings,
    )
    assert res_a.hit is not None
    assert res_a.hit.content == "Tokyo"

    # 10. Non-qualifying candidate rejected by threshold
    far_vec = [0.0] * 768
    far_vec[0] = 0.50
    far_vec[1] = math.sqrt(1.0 - 0.50**2)
    far_entry = SemanticCacheEntry(
        user_id=user_a,
        model="gpt-4o-mini",
        parameter_hash=param_hash,
        normalized_fingerprint="d" * 64,
        embedding=far_vec,
        response_json=valid_entry.response_json,
        created_at=now,
        expires_at=now + timedelta(hours=1),
    )
    far_factory, _ = _mock_session_factory([far_entry])
    res_far = await lookup_semantic_cache(
        far_factory,  # type: ignore[arg-type]
        user_id=user_a,
        body=req,
        adapter=adapter,
        settings=settings,
    )
    assert res_far.hit is None

    # 11. Invalid cached response treated as a miss
    bad_entry = SemanticCacheEntry(
        user_id=user_a,
        model="gpt-4o-mini",
        parameter_hash=param_hash,
        normalized_fingerprint="b" * 64,
        embedding=_unit_vec(0),
        response_json={"corrupt": True},
        created_at=now,
        expires_at=now + timedelta(hours=1),
    )
    bad_factory, _ = _mock_session_factory([bad_entry])
    res_bad = await lookup_semantic_cache(
        bad_factory,  # type: ignore[arg-type]
        user_id=user_a,
        body=req,
        adapter=adapter,
        settings=settings,
    )
    assert res_bad.hit is None


async def test_semantic_cache_fail_open_and_disabled() -> None:
    settings = Settings()
    user_id = uuid.uuid4()
    req = _make_req()

    # 12. Embedding API failure -> miss
    failing_adapter = _StubEmbeddingAdapter(error=ProviderTimeoutError("timeout"))
    factory, _ = _mock_session_factory([])
    res_emb_fail = await lookup_semantic_cache(
        factory,  # type: ignore[arg-type]
        user_id=user_id,
        body=req,
        adapter=failing_adapter,
        settings=settings,
    )
    assert res_emb_fail.hit is None

    # 13. DB lookup failure -> miss
    failing_factory, _ = _mock_session_factory([], fail_exec=True)
    ok_adapter = _StubEmbeddingAdapter(vector=_unit_vec(0))
    res_db_fail = await lookup_semantic_cache(
        failing_factory,  # type: ignore[arg-type]
        user_id=user_id,
        body=req,
        adapter=ok_adapter,
        settings=settings,
    )
    assert res_db_fail.hit is None

    # 17. Semantic caching disabled -> no embedding or DB lookup
    disabled_adapter = _StubEmbeddingAdapter(vector=_unit_vec(0))
    disabled_settings = Settings(semantic_cache_enabled=False)
    res_disabled = await lookup_semantic_cache(
        failing_factory,  # type: ignore[arg-type]
        user_id=user_id,
        body=req,
        adapter=disabled_adapter,
        settings=disabled_settings,
    )
    assert res_disabled.hit is None
    assert disabled_adapter.embedding_calls == 0


async def test_semantic_storage_rules_and_failure_handling(sqlite_session_factory) -> None:
    settings = Settings(semantic_cache_ttl_seconds=7200)
    async with sqlite_session_factory() as session:
        user = User(email="semstore@example.com", password_hash=hash_password("TestPass123!"))
        session.add(user)
        await session.commit()
        await session.refresh(user)
        user_id = user.id

    req = _make_req()

    # 15. Incomplete (non-stop) responses are not stored
    stored_len = await store_semantic_cache_entry(
        sqlite_session_factory,
        user_id=user_id,
        body=req,
        result=_complete_response(finish_reason="length"),
        embedding=_unit_vec(0),
        settings=settings,
    )
    assert stored_len is False

    # 16. Wrong embedding dimensions rejected
    stored_bad_dim = await store_semantic_cache_entry(
        sqlite_session_factory,
        user_id=user_id,
        body=req,
        result=_complete_response(),
        embedding=[0.1] * 100,
        settings=settings,
    )
    assert stored_bad_dim is False

    # Valid stop response stored cleanly
    stored_ok = await store_semantic_cache_entry(
        sqlite_session_factory,
        user_id=user_id,
        body=req,
        result=_complete_response("Tokyo"),
        embedding=_unit_vec(0),
        settings=settings,
    )
    assert stored_ok is True

    async with sqlite_session_factory() as session:
        rows = (await session.execute(select(SemanticCacheEntry))).scalars().all()
        assert len(rows) == 1
        assert rows[0].user_id == user_id
        assert rows[0].model == "gpt-4o-mini"
        assert rows[0].response_json["content"] == "Tokyo"

    # 14. DB storage failure does not break the caller
    class _FailingWriteSession:
        async def __aenter__(self) -> "_FailingWriteSession":
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        def add(self, _: object) -> None:
            return None

        async def commit(self) -> None:
            raise OperationalError("INSERT", {}, Exception("db write error"))

    stored_db_err = await store_semantic_cache_entry(
        lambda: _FailingWriteSession(),  # type: ignore[arg-type]
        user_id=user_id,
        body=req,
        result=_complete_response(),
        embedding=_unit_vec(0),
        settings=settings,
    )
    assert stored_db_err is False


async def test_semantic_cache_selects_provider_embedding_model_and_768_dims() -> None:
    settings = Settings()
    user_id = uuid.uuid4()
    req = _make_req()
    factory, _ = _mock_session_factory([])

    ollama_adapter = _StubEmbeddingAdapter(provider_name="ollama")
    await lookup_semantic_cache(
        factory,  # type: ignore[arg-type]
        user_id=user_id,
        body=req,
        adapter=ollama_adapter,
        settings=settings,
    )
    assert ollama_adapter.last_model == "nomic-embed-text"
    assert ollama_adapter.last_dimensions == 768

    openai_adapter = _StubEmbeddingAdapter(provider_name="openai")
    await lookup_semantic_cache(
        factory,  # type: ignore[arg-type]
        user_id=user_id,
        body=req,
        adapter=openai_adapter,
        settings=settings,
    )
    assert openai_adapter.last_model == "text-embedding-3-small"
    assert openai_adapter.last_dimensions == 768
