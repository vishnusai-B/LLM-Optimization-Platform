from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    service: str
    environment: str


class LivenessResponse(BaseModel):
    status: str
    service: str
    uptime_seconds: float


class ReadinessResponse(BaseModel):
    status: str
    postgres: str
    redis: str
