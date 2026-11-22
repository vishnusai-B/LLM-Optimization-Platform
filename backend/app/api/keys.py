import logging
import uuid

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.auth import get_current_user
from app.database.session import get_db_session
from app.models import User
from app.schemas.api_key import (
    APIKeyCreateRequest,
    APIKeyCreateResponse,
    APIKeyResponse,
)
from app.services.api_key_service import (
    create_user_api_key,
    list_user_api_keys,
    revoke_user_api_key,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/keys", tags=["keys"])


@router.post(
    "",
    response_model=APIKeyCreateResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_api_key(
    body: APIKeyCreateRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db_session),
) -> APIKeyCreateResponse:
    """Create a new API key for the authenticated user (raw key shown once)."""
    api_key, raw_key = await create_user_api_key(
        db,
        user_id=current_user.id,
        name=body.name,
        expires_at=body.expires_at,
    )
    logger.info("API key created: user_id=%s key_id=%s", current_user.id, api_key.id)
    base = APIKeyResponse.model_validate(api_key)
    return APIKeyCreateResponse(**base.model_dump(), api_key=raw_key)


@router.get("", response_model=list[APIKeyResponse])
async def list_api_keys(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db_session),
) -> list[APIKeyResponse]:
    """List API keys belonging to the authenticated user (never exposes hashes/secrets)."""
    keys = await list_user_api_keys(db, user_id=current_user.id)
    return [APIKeyResponse.model_validate(k) for k in keys]


@router.post("/{key_id}/revoke", response_model=APIKeyResponse)
async def revoke_api_key(
    key_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db_session),
) -> APIKeyResponse:
    """Idempotently revoke an API key owned by the authenticated user."""
    api_key = await revoke_user_api_key(
        db,
        user_id=current_user.id,
        key_id=key_id,
    )
    if api_key is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="API key not found",
        )
    logger.info("API key revoked: user_id=%s key_id=%s", current_user.id, api_key.id)
    return APIKeyResponse.model_validate(api_key)
