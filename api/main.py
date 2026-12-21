import logging
import os
import threading
import time
import uuid
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from agents.core.qwen_agent import QwenAgent
from api.auth import require_api_key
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


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)

logger = logging.getLogger("manar-ai-lab")

_agent = None
_agent_state = "not_initialized"
_agent_lock = threading.Lock()



def configured_adapter_path() -> str | None:
    """Return a validated optional PEFT adapter directory."""
    configured_path = os.getenv("QWEN_ADAPTER_PATH")

    if configured_path is None or not configured_path.strip():
        return None

    adapter_dir = Path(configured_path).expanduser()

    if not adapter_dir.is_dir():
        raise FileNotFoundError(
            "QWEN_ADAPTER_PATH must reference an existing directory."
        )

    if not (adapter_dir / "adapter_config.json").is_file():
        raise FileNotFoundError(
            "The configured adapter directory is missing adapter_config.json."
        )

    weight_files = ("adapter_model.safetensors", "adapter_model.bin")
    if not any((adapter_dir / name).is_file() for name in weight_files):
        raise FileNotFoundError(
            "The configured adapter directory is missing adapter weights."
        )

    return str(adapter_dir.resolve())


def get_agent():
    global _agent, _agent_state

    if _agent is None:
        with _agent_lock:
            if _agent is None:
                _agent_state = "initializing"
                try:
                    adapter_path = configured_adapter_path()
                    quantized = os.getenv(
                        "QWEN_LOAD_IN_4BIT", ""
                    ).strip().lower() in {"1", "true", "yes", "on"}

                    if adapter_path is None:
                        _agent = (
                            QwenAgent(quantized=True)
                            if quantized
                            else QwenAgent()
                        )
                    else:
                        _agent = (
                            QwenAgent(
                                adapter_path=adapter_path,
                                quantized=True,
                            )
                            if quantized
                            else QwenAgent(adapter_path=adapter_path)
                        )
                except Exception:
                    _agent_state = "failed"
                    raise
                else:
                    _agent_state = "ready"

    return _agent


@app.middleware("http")
async def request_logging_middleware(request: Request, call_next):
    request_id = str(uuid.uuid4())
    start = time.perf_counter()

    response = await call_next(request)

    elapsed = time.perf_counter() - start

    response.headers["X-Request-ID"] = request_id

    logger.info(
        "request_id=%s method=%s path=%s status=%s latency_ms=%.2f",
        request_id,
        request.method,
        request.url.path,
        response.status_code,
        elapsed * 1000,
    )

    return response


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "manar-ai-lab",
    }


@app.get("/ready")
def readiness():
    state = _agent_state
    is_ready = state == "ready" and _agent is not None

    return JSONResponse(
        status_code=200 if is_ready else 503,
        content={
            "status": "ready" if is_ready else "not_ready",
            "service": "manar-ai-lab",
            "agent_state": state,
        },
    )


@app.post("/warmup")
def warmup(_: None = Depends(require_api_key)):
    try:
        get_agent()
    except Exception:
        logger.exception("Agent warm-up failed")
        raise HTTPException(
            status_code=503,
            detail="Agent initialization failed.",
        )

    return {
        "status": "ready",
        "service": "manar-ai-lab",
        "agent_state": _agent_state,
    }


@app.post("/generate", response_model=GenerateResponse)
def generate(request: GenerateRequest, _: None = Depends(require_api_key)):
    result = get_agent().generate_direct(request.prompt)

    return GenerateResponse(
        answer=result["answer"],
        generation_time=result["generation_time_seconds"],
        peak_vram_gb=result["peak_vram_gb"],
    )


@app.post("/agent", response_model=AgentResponse)
def run_agent(request: AgentRequest, _: None = Depends(require_api_key)):
    result = get_agent().run(
        request.question,
        max_tool_calls=request.max_tool_calls,
    )

    return AgentResponse(
        answer=result["answer"],
        tool_used=result["tool_used"],
        tool_calls=result["tool_calls"],
        tool_history=result["tool_history"],
        generation_time=result["generation_time_seconds"],
        peak_vram_gb=result["peak_vram_gb"],
    )
