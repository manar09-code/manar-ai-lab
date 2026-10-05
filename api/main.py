from fastapi import FastAPI

from agents.core.qwen_agent import QwenAgent
from api.schemas import (
    AgentRequest,
    AgentResponse,
    GenerateRequest,
    GenerateResponse,
)


app = FastAPI(
    title="Manar AI Lab",
    description="AI Gateway for LLM inference, tools, and RAG.",
    version="0.1.0",
)


agent = QwenAgent()


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "manar-ai-lab",
    }


@app.post("/generate", response_model=GenerateResponse)
def generate(request: GenerateRequest):
    result = agent.generate_direct(request.prompt)

    return GenerateResponse(
        answer=result["answer"],
        generation_time=result["generation_time_seconds"],
        peak_vram_gb=result["peak_vram_gb"],
    )


@app.post("/agent", response_model=AgentResponse)
def run_agent(request: AgentRequest):
    result = agent.run(request.question)

    return AgentResponse(
        answer=result["answer"],
        tool_used=result["tool_used"],
        tool_calls=result["tool_calls"],
        generation_time=result["generation_time_seconds"],
        peak_vram_gb=result["peak_vram_gb"],
    )
