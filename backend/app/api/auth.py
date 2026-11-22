import logging

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.database.session import get_db_session
from app.models import User
from app.schemas.auth import (
    LoginRequest,
    RegisterRequest,
    TokenResponse,
    UserResponse,
)
from app.services.auth_service import (
    create_access_token,
    decode_access_token,
    ensure_jwt_configured,
    hash_password,
    normalize_email,
    verify_password,
)
from app.services.rate_limit_service import (
    check_login_rate_limit,
    check_register_rate_limit,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/auth", tags=["auth"])


def _extract_bearer_token(request: Request) -> str:
    auth_header = request.headers.get("authorization", "")
    parts = auth_header.strip().split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid authentication credentials",
        )
    return parts[1].strip()


async def get_current_user(
    request: Request,
    db: AsyncSession = Depends(get_db_session),
) -> User:
    """Authenticate Bearer JWT and return the active User."""
    settings: Settings = request.app.state.settings
    token = _extract_bearer_token(request)
    user_id = decode_access_token(token, settings)

    user = (
        await db.execute(select(User).where(User.id == user_id))
    ).scalar_one_or_none()
    if user is None or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token",
        )
    return user


@router.post(
    "/register",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED,
)
async def register_user(
    body: RegisterRequest,
    request: Request,
    db: AsyncSession = Depends(get_db_session),
) -> UserResponse:
    """Register a new user with normalized email and Argon2id password hash."""
    settings: Settings = request.app.state.settings
    redis_service = getattr(request.app.state, "redis_service", None)
    await check_register_rate_limit(request, redis_service, settings)

    normalized = normalize_email(str(body.email))
    existing = (
        await db.execute(
            select(User.id).where(func.lower(User.email) == normalized)
        )
    ).scalar_one_or_none()
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists",
        )

    user = User(
        email=normalized,
        password_hash=hash_password(body.password),
        is_active=True,
    )
    db.add(user)
    try:
        await db.commit()
    except IntegrityError as exc:
        await db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists",
        ) from exc
    await db.refresh(user)
    logger.info("User registered: user_id=%s", user.id)
    return UserResponse.model_validate(user)


@router.post("/login", response_model=TokenResponse)
async def login_user(
    body: LoginRequest,
    request: Request,
    db: AsyncSession = Depends(get_db_session),
) -> TokenResponse:
    """Verify credentials and issue a signed JWT access token."""
    settings: Settings = request.app.state.settings
    redis_service = getattr(request.app.state, "redis_service", None)
    await check_login_rate_limit(request, redis_service, settings)
    ensure_jwt_configured(settings)
    normalized = normalize_email(str(body.email))

    user = (
        await db.execute(select(User).where(func.lower(User.email) == normalized))
    ).scalar_one_or_none()

    if (
        user is None
        or not verify_password(body.password, user.password_hash)
        or not user.is_active
    ):
        logger.warning("Failed login attempt")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password",
        )

    token, expires_in = create_access_token(user.id, settings)
    logger.info("User logged in: user_id=%s", user.id)
    return TokenResponse(access_token=token, expires_in=expires_in)


@router.get("/me", response_model=UserResponse)
async def read_current_user(
    current_user: User = Depends(get_current_user),
) -> UserResponse:
    """Return the authenticated user's profile (never exposes password_hash)."""
    return UserResponse.model_validate(current_user)
