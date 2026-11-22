from datetime import datetime, timezone
import uuid

from pydantic import BaseModel, Field, field_validator


class APIKeyCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    expires_at: datetime | None = None

    @field_validator("name")
    @classmethod
    def validate_name_not_blank(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("API key name must not be blank")
        return stripped

    @field_validator("expires_at")
    @classmethod
    def validate_expires_at_future_aware(cls, v: datetime | None) -> datetime | None:
        if v is None:
            return None
        if v.tzinfo is None or v.utcoffset() is None:
            raise ValueError("expires_at must be timezone-aware")
        if v <= datetime.now(timezone.utc):
            raise ValueError("expires_at must be in the future")
        return v.astimezone(timezone.utc)


class APIKeyResponse(BaseModel):
    id: uuid.UUID
    name: str
    key_prefix: str
    is_active: bool
    expires_at: datetime | None
    last_used_at: datetime | None
    revoked_at: datetime | None
    created_at: datetime

    model_config = {"from_attributes": True}


class APIKeyCreateResponse(APIKeyResponse):
    api_key: str
