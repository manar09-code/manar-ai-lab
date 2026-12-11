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


class AgentResponse(BaseModel):
    answer: str
    tool_used: str | None = None
    tool_calls: int
    tool_history: list[dict[str, Any]] = Field(default_factory=list)
    generation_time: float
    peak_vram_gb: float
