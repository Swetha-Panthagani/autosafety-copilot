from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    session_id: str | None = Field(
        default=None,
        max_length=64,
        pattern=r"^[A-Za-z0-9_-]+$",
        description="Reuse to continue a conversation; omitted = new session.",
    )
    stream: bool = Field(default=True, description="Server-Sent Events when true, JSON otherwise.")
    use_cache: bool = Field(
        default=True, description="Set false to bypass the answer cache (used by evals)."
    )


class Citation(BaseModel):
    label: str
    source_id: str
    title: str
    page: int
    section: str | None = None
    chunk_id: str
    url: str | None = None


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0


class ChatResponse(BaseModel):
    turn_id: str
    session_id: str
    answer: str
    citations: list[Citation]
    cached: bool = False
    latency_ms: float
    usage: Usage
    route: str | None = None


class Turn(BaseModel):
    turn_id: str
    session_id: str
    question: str
    answer: str
    citations: list[Citation]
    status: Literal["ok", "error"]
    cached: bool
    latency_ms: float
    created_at: datetime
    feedback: Literal["up", "down"] | None = None


class FeedbackRequest(BaseModel):
    turn_id: str
    rating: Literal["up", "down"]
    comment: str | None = Field(default=None, max_length=1000)


class FeedbackResponse(BaseModel):
    id: str
    turn_id: str
    rating: Literal["up", "down"]
