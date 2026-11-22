from pydantic import BaseModel


class SystemInfoResponse(BaseModel):
    app_name: str
    version: str
    environment: str
    log_level: str
    database_target: str
    redis_target: str
    cors_origins: list[str]
