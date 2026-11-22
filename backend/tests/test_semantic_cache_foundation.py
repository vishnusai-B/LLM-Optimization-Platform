from datetime import datetime, timedelta, timezone
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from alembic.config import Config as AlembicConfig
from alembic.script import ScriptDirectory
from pgvector.sqlalchemy import Vector
from pydantic import ValidationError
import pytest
from sqlalchemy import select

from app.core.config import Settings
from app.models import APIRequest, SemanticCacheEntry, User
from app.services.auth_service import hash_password


def test_cache_settings_defaults() -> None:
    settings = Settings()
    assert settings.cache_enabled is True
    assert settings.exact_cache_ttl_seconds == 3600
    assert settings.semantic_cache_ttl_seconds == 86400
    assert settings.semantic_cache_similarity_threshold == 0.92
    assert settings.embedding_model == "text-embedding-3-small"
    assert settings.embedding_dimensions == 768


def test_cache_settings_validation() -> None:
    assert Settings(embedding_dimensions=768).embedding_dimensions == 768

    with pytest.raises(ValidationError):
        Settings(exact_cache_ttl_seconds=0)
    with pytest.raises(ValidationError):
        Settings(semantic_cache_ttl_seconds=-10)
    with pytest.raises(ValidationError):
        Settings(semantic_cache_similarity_threshold=-0.01)
    with pytest.raises(ValidationError):
        Settings(semantic_cache_similarity_threshold=1.01)
    with pytest.raises(ValidationError):
        Settings(embedding_model="   ")
    with pytest.raises(ValidationError):
        Settings(embedding_dimensions=0)
    with pytest.raises(ValidationError):
        Settings(embedding_dimensions=1536)
    with pytest.raises(ValidationError):
        Settings(embedding_dimensions=3072)


def test_semantic_cache_model_metadata() -> None:
    table = SemanticCacheEntry.__table__
    assert table.name == "semantic_cache_entries"

    expected_cols = {
        "id",
        "user_id",
        "model",
        "parameter_hash",
        "normalized_fingerprint",
        "embedding",
        "response_json",
        "created_at",
        "expires_at",
    }
    assert expected_cols.issubset(set(table.c.keys()))

    embedding_col = table.c["embedding"]
    assert isinstance(embedding_col.type, Vector)
    assert embedding_col.type.dim == 768

    fk_targets = {fk.target_fullname for fk in table.c["user_id"].foreign_keys}
    assert "users.id" in fk_targets
    assert table.c["user_id"].nullable is False

    index_names = {idx.name for idx in table.indexes}
    assert "idx_semantic_cache_lookup" in index_names
    assert "idx_semantic_cache_expires_at" in index_names
    assert "idx_semantic_cache_fingerprint" in index_names


async def test_api_request_cache_fields_and_defaults(sqlite_session_factory) -> None:
    async with sqlite_session_factory() as session:
        user = User(email="cache-test@example.com", password_hash=hash_password("TestPass123!"))
        session.add(user)
        await session.flush()

        default_req = APIRequest(
            request_id="req_cache_default_1",
            model_requested="gpt-4o-mini",
            model_used="gpt-4o-mini",
            status_code=200,
            latency_ms=42,
        )
        hit_req = APIRequest(
            request_id="req_cache_hit_2",
            model_requested="gpt-4o-mini",
            model_used="gpt-4o-mini",
            status_code=200,
            latency_ms=5,
            cache_hit=True,
            cache_type="semantic",
        )
        session.add_all([default_req, hit_req])
        await session.commit()

        saved_default = (
            await session.execute(
                select(APIRequest).where(APIRequest.request_id == "req_cache_default_1")
            )
        ).scalar_one()
        assert saved_default.cache_hit is False
        assert saved_default.cache_type is None

        saved_hit = (
            await session.execute(
                select(APIRequest).where(APIRequest.request_id == "req_cache_hit_2")
            )
        ).scalar_one()
        assert saved_hit.cache_hit is True
        assert saved_hit.cache_type == "semantic"

        entry = SemanticCacheEntry(
            user_id=user.id,
            model="gpt-4o-mini",
            parameter_hash="b" * 64,
            normalized_fingerprint="c" * 64,
            embedding=[0.0] * 768,
            response_json={"id": "chatcmpl-test", "choices": []},
            expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
        )
        session.add(entry)
        await session.commit()
        assert entry.id is not None


def test_migration_0005_structure() -> None:
    migration_path = (
        Path(__file__).resolve().parents[1]
        / "alembic"
        / "versions"
        / "0005_semantic_cache_foundation.py"
    )
    spec = spec_from_file_location("migration_0005", migration_path)
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module.revision == "0005_semantic_cache_foundation"
    assert module.down_revision == "0004_case_insensitive_user_email"
    assert callable(module.upgrade)
    assert callable(module.downgrade)

    alembic_ini = Path(__file__).resolve().parents[1] / "alembic.ini"
    cfg = AlembicConfig(str(alembic_ini))
    cfg.set_main_option("script_location", str(alembic_ini.parent / "alembic"))
    script = ScriptDirectory.from_config(cfg)
    assert script.get_current_head() == "0008_savings_attribution"
    rev = script.get_revision("0005_semantic_cache_foundation")
    assert rev is not None
    assert rev.down_revision == "0004_case_insensitive_user_email"

    migration_0006_path = (
        Path(__file__).resolve().parents[1]
        / "alembic"
        / "versions"
        / "0006_semantic_cache_768_dim.py"
    )
    spec_0006 = spec_from_file_location("migration_0006", migration_0006_path)
    assert spec_0006 is not None and spec_0006.loader is not None
    mod_0006 = module_from_spec(spec_0006)
    spec_0006.loader.exec_module(mod_0006)
    assert mod_0006.revision == "0006_semantic_cache_768_dim"
    assert mod_0006.down_revision == "0005_semantic_cache_foundation"
    source_0006 = migration_0006_path.read_text(encoding="utf-8")
    assert "idx_semantic_cache_embedding_hnsw" in source_0006
    assert "vector_cosine_ops" in source_0006
    assert "vector(768)" in source_0006
