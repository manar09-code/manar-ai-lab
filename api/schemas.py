
from typing import Any

from pydantic import BaseModel, Field


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=8000)


class GenerateResponse(BaseModel):
    answer: str
    generation_time: float
    peak_vram_gb: float


class AgentRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=8000)
    max_tool_calls: int = Field(default=3, ge=1, le=5, strict=True)
    conversation_id: str | None = None


class AgentResponse(BaseModel):
    answer: str
    conversation_id: str
    tool_used: str | None = None
    tool_calls: int
    tool_history: list[dict[str, Any]] = Field(default_factory=list)
    generation_time: float
    peak_vram_gb: float


class ConversationCreateRequest(BaseModel):
    title: str | None = Field(default=None, max_length=200)


class ConversationMessage(BaseModel):
    role: str
    content: str
    created_at: str


class ConversationResponse(BaseModel):
    id: str
    title: str | None = None
    created_at: str
    updated_at: str


class ConversationDetailResponse(ConversationResponse):
    messages: list[ConversationMessage] = Field(default_factory=list)
