from pydantic import BaseModel, Field


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1)


class GenerateResponse(BaseModel):
    answer: str
    generation_time: float
    peak_vram_gb: float


class AgentRequest(BaseModel):
    question: str = Field(..., min_length=1)


class AgentResponse(BaseModel):
    answer: str
    tool_used: str | None = None
    tool_calls: int
    generation_time: float
    peak_vram_gb: float
