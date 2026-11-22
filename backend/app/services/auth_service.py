from datetime import datetime, timedelta, timezone
import uuid

from fastapi import HTTPException, status
import jwt
from pwdlib import PasswordHash

from app.core.config import Settings

_PASSWORD_HASH = PasswordHash.recommended()
_MIN_PROD_SECRET_LEN = 32
_CLOCK_SKEW_SECONDS = 5


def normalize_email(email: str) -> str:
    return email.strip().lower()


def hash_password(plain_password: str) -> str:
    """Hash a password using Argon2id without truncation."""
    return _PASSWORD_HASH.hash(plain_password)


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify a plaintext password against a stored Argon2id hash."""
    try:
        return _PASSWORD_HASH.verify(plain_password, password_hash)
    except Exception:
        return False


def _get_jwt_secret(settings: Settings) -> str:
    secret = (
        settings.jwt_secret_key.get_secret_value().strip()
        if settings.jwt_secret_key is not None
        else ""
    )
    if not secret:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication is not configured",
        )
    if (
        settings.app_env.strip().lower() == "production"
        and len(secret) < _MIN_PROD_SECRET_LEN
    ):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication secret does not meet production requirements",
        )
    return secret


def ensure_jwt_configured(settings: Settings) -> None:
    """Validate that JWT signing configuration is present and strong."""
    _get_jwt_secret(settings)


def create_access_token(user_id: uuid.UUID, settings: Settings) -> tuple[str, int]:
    """Create a signed JWT access token returning (token, expires_in_seconds)."""
    secret = _get_jwt_secret(settings)
    now = datetime.now(timezone.utc)
    expires_delta = timedelta(minutes=settings.jwt_expire_minutes)
    exp = now + expires_delta
    payload = {
        "sub": str(user_id),
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
    }
    token = jwt.encode(payload, secret, algorithm=settings.jwt_algorithm)
    return token, int(expires_delta.total_seconds())


def decode_access_token(token: str, settings: Settings) -> uuid.UUID:
    """Strictly validate JWT signature, algorithm, iat, exp, and subject UUID."""
    secret = _get_jwt_secret(settings)
    try:
        payload = jwt.decode(
            token,
            secret,
            algorithms=[settings.jwt_algorithm],
            options={"require": ["exp", "iat", "sub"]},
        )
        iat = payload.get("iat")
        if not isinstance(iat, (int, float)) or isinstance(iat, bool):
            raise ValueError("Invalid iat claim")
        now_ts = datetime.now(timezone.utc).timestamp()
        if float(iat) > now_ts + _CLOCK_SKEW_SECONDS:
            raise ValueError("Token issued in the future")
        return uuid.UUID(str(payload["sub"]))
    except (jwt.InvalidTokenError, ValueError, TypeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token",
        ) from exc
