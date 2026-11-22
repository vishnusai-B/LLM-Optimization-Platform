from datetime import datetime, timezone
import hashlib
import hmac
import secrets
import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import APIKey, User

_KEY_PREFIX = "lco_live_"


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _as_utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def generate_raw_api_key() -> str:
    """Generate a cryptographically random API key with 192 bits of entropy."""
    return f"{_KEY_PREFIX}{secrets.token_hex(24)}"


def hash_api_key(raw_key: str) -> str:
    """Return the SHA-256 hex digest of a raw API key."""
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


async def create_user_api_key(
    db: AsyncSession,
    *,
    user_id: uuid.UUID,
    name: str,
    expires_at: datetime | None = None,
) -> tuple[APIKey, str]:
    """Create and persist a hashed APIKey for a user, returning (model, raw_key)."""
    raw_key = generate_raw_api_key()
    api_key = APIKey(
        user_id=user_id,
        name=name,
        key_hash=hash_api_key(raw_key),
        key_prefix=raw_key[:16],
        is_active=True,
        expires_at=expires_at,
    )
    db.add(api_key)
    await db.commit()
    await db.refresh(api_key)
    return api_key, raw_key


async def list_user_api_keys(
    db: AsyncSession,
    *,
    user_id: uuid.UUID,
) -> list[APIKey]:
    """Return all API keys owned by user_id ordered newest-first."""
    stmt = (
        select(APIKey)
        .where(APIKey.user_id == user_id)
        .order_by(APIKey.created_at.desc())
    )
    return list((await db.execute(stmt)).scalars().all())


async def revoke_user_api_key(
    db: AsyncSession,
    *,
    user_id: uuid.UUID,
    key_id: uuid.UUID,
) -> APIKey | None:
    """Idempotently revoke an API key owned by user_id."""
    stmt = select(APIKey).where(
        APIKey.id == key_id,
        APIKey.user_id == user_id,
    )
    api_key = (await db.execute(stmt)).scalar_one_or_none()
    if api_key is None:
        return None

    if api_key.is_active or api_key.revoked_at is None:
        api_key.is_active = False
        if api_key.revoked_at is None:
            api_key.revoked_at = _utcnow()
        await db.commit()
        await db.refresh(api_key)

    return api_key


async def authenticate_api_key(
    db: AsyncSession,
    raw_key: str,
) -> tuple[APIKey, User] | None:
    """Validate a raw API key and update last_used_at only on success."""
    if not raw_key or not raw_key.startswith(_KEY_PREFIX):
        return None

    candidate_hash = hash_api_key(raw_key)
    stmt = (
        select(APIKey, User)
        .join(User, APIKey.user_id == User.id)
        .where(APIKey.key_hash == candidate_hash)
    )
    row = (await db.execute(stmt)).first()
    if row is None:
        return None

    api_key, user = row[0], row[1]
    if not hmac.compare_digest(api_key.key_hash, candidate_hash):
        return None

    if not api_key.is_active or api_key.revoked_at is not None:
        return None

    if not user.is_active:
        return None

    now = _utcnow()
    if api_key.expires_at is not None and _as_utc(api_key.expires_at) <= now:
        return None

    api_key.last_used_at = now
    await db.commit()
    await db.refresh(api_key)
    return api_key, user
