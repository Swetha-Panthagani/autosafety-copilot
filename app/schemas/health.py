from typing import Literal

from pydantic import BaseModel

DependencyStatus = Literal["ok", "down"]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    mongo: DependencyStatus
    redis: DependencyStatus
