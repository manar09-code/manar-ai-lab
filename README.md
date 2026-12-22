# Manar AI Lab

**An AI/LLM engineering prototype for inference, retrieval-augmented generation, tool-using agents, and controlled fine-tuning experiments.**

Manar AI Lab is a hands-on engineering repository built around the Qwen3-8B open-weight model. It combines a FastAPI gateway, a small FAISS-backed RAG knowledge base, an agent with calculator and retrieval tools, and reproducible evaluation scripts.

> **Project status:** Experimental / portfolio project. The runtime tool-order policy is validated by unit tests and an eight-case multi-step evaluation. The QLoRA adapter has **not** demonstrated a reliable overall quality improvement and is not recommended for deployment as an improvement.

## What is implemented

- **LLM inference:** Qwen3-8B integration using Transformers, with an optional PEFT/LoRA adapter.
- **RAG pipeline:** Markdown knowledge documents → overlapping text chunks → `all-MiniLM-L6-v2` embeddings → FAISS inner-product index → similarity-thresholded retrieval.
- **Tool-using agent:** Custom JSON tool-call protocol, calculator tool, knowledge-base search, and runtime ordering policy for questions that require retrieval and/or arithmetic.
- **API gateway:** FastAPI endpoints for health, direct generation, and agent requests. The generation and agent endpoints require an API key.
- **Fine-tuning experiments:** QLoRA training and evaluation scripts, with saved reports comparing base and adapted behavior.
- **Tests:** Unit and integration coverage for the agent protocol, tool policy, calculator, API authentication/validation, answer checking, and RAG retrieval.

## Architecture

```text
Client
  │
  ▼
FastAPI gateway ── API-key authentication
  │
  ├── GET /health
  ├── POST /generate ── Qwen3-8B inference
  └── POST /agent ───── Agent runtime
                           │
                           ├── Calculator
                           └── RAG search
                                 │
                                 ▼
                         Sentence Transformers
                                 │
                                 ▼
                             FAISS index
```

## Documentation

- [System Architecture](docs/architecture.md): components, workflows, API, RAG, and evaluation.
- [Setup and Usage](docs/setup-and-usage.md): installation, configuration, RAG preparation, and API commands.
- [Demo Guide](docs/demo-guide.md): reproducible examples for generation, calculator, RAG, and multi-step tool use.
- [Experiment Reports](docs/experiments/): implementation decisions, results, and limitations.
## Technology stack

| Area | Technologies |
|---|---|
| Model and inference | Qwen3-8B, PyTorch, Transformers |
| Fine-tuning | PEFT, TRL, bitsandbytes, QLoRA |
| Retrieval | Sentence Transformers, FAISS, NumPy |
| API | FastAPI, Uvicorn, Pydantic, API-key authentication |
| Evaluation and testing | Python `unittest`, case-based JSON evaluations |
| GPU environment | NVIDIA Brev, NVIDIA L40S 48 GB, CUDA |
| Engineering | Git, reproducible experiment reports |

## Repository layout

```text
agents/                 Agent runtime, tools, policies, evaluation cases
api/                    FastAPI routes, request schemas, authentication
docs/                    Architecture, setup, demo guides and diagrams
docs/diagrams/           Mermaid system and workflow diagrams
docs/experiments/        Experiment plans, results, decisions and limitations
llm/evaluation/          Model and adapter evaluation scripts
llm/fine-tuning/        LoRA/QLoRA training scripts and datasets
llm/inference/          Inference entry point
rag/data/               Source Markdown knowledge base and chunk builder
rag/embeddings/         FAISS index builder
rag/retrieval/          Retrieval implementation
tests/                  Unit and integration tests
```

## Local setup

Use Python 3.10 or newer. The full dependency file includes the model training and inference stack, which can download large packages. A GPU is **not** needed to run the current unit/API/RAG test suite, but real Qwen3-8B inference and training require suitable model resources.

```bash
git clone https://github.com/manar09-code/manar-ai-lab.git
cd manar-ai-lab

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Build the local RAG assets

The vector index and generated metadata are intentionally excluded from Git. Rebuild them from the versioned Markdown source documents:

```bash
python rag/data/build_chunks.py
python rag/embeddings/build_index.py
```

These commands create `rag/data/chunks.json`, `rag/embeddings/faiss.index`, and `rag/embeddings/metadata.json`. The embedding model `sentence-transformers/all-MiniLM-L6-v2` is downloaded when first needed.

### Run the tests

```bash
python -m unittest discover -s tests -v
```

**Latest regression verification (2026-12-22): 219 tests passed, 0 failed in 2.931 seconds.** The suite covers agent orchestration, API lifecycle and authentication, adapter configuration, calculator behaviour, RAG retrieval, evidence handling, and tool policies. Tests do not run Qwen3-8B inference or establish adapter performance.

## Run the API

Set an API key in the environment; never commit real secrets:

```bash
export MANAR_API_KEY='replace-with-a-local-secret'

# Optional: enable a PEFT adapter instead of the base model.
# Leave unset to use the base Qwen3-8B model.
# export QWEN_ADAPTER_PATH="$HOME/path/to/adapter-checkpoint"

uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Health check:

```bash
curl http://127.0.0.1:8000/health
```

Example agent request:

```bash
curl -X POST http://127.0.0.1:8000/agent \
  -H 'Content-Type: application/json' \
  -H "X-API-Key: $MANAR_API_KEY" \
  -d '{"question":"According to the internal knowledge base, how does QLoRA reduce GPU memory usage?"}'
```

`QWEN_ADAPTER_PATH` is optional. When unset or empty, the API loads the
base Qwen3-8B model. When configured, it must point to a directory containing
`adapter_config.json` and either `adapter_model.safetensors` or
`adapter_model.bin`. Invalid adapter paths fail initialization rather than
silently falling back to the base model. The setting is read during the first
agent initialization.

The `/generate` and `/agent` endpoints load the model on first use. Run them only in an environment with the model dependencies, model weights, and adequate memory available. The `/health` endpoint and the test suite do not require model generation.

## Evaluation results

### Experiment 012 — QLoRA tool-use experiment

This initial 30-case comparison used heuristic answer-term checks.

| Metric | Base model | QLoRA adapter |
|---|---:|---:|
| Correct tool sequences | 20/30 (66.7%) | 21/30 (70.0%) |
| Answer checks passed | 23/30 (76.7%) | 24/30 (80.0%) |
| Both checks passed | 17/30 (56.7%) | 18/30 (60.0%) |
| Average generation latency | 2.53 s | 4.04 s |
| Peak evaluation VRAM | 15.639 GB | 15.706 GB |
| Multi-step tool sequences | 2/8 | 0/8 |

The adapter's small overall score increase came with a clear multi-step regression and higher latency. Lower training loss alone was not sufficient evidence of better behavior.

### Experiment 013 — Runtime tool-policy follow-up

After adding runtime ordering enforcement, the same eight multi-step cases were evaluated offline from saved model outputs:

| Metric | Base model | QLoRA adapter |
|---|---:|---:|
| Required `rag_search → calculator` sequences | 8/8 | 8/8 |
| Normalized answer checks | 5/8 | 6/8 |
| Average generation latency | 3.92 s | 5.34 s |

This result validates tool orchestration for this small suite, not general reasoning improvement from fine-tuning. One score difference was due to normalizing equivalent wording (`4 bits` versus `4-bit`). Both models still failed the source-grounded `multi_05` calculation, returning 10 where the documented criteria imply 15.

Read the full reports:

- [Experiment 012: QLoRA results](docs/experiments/012-agent-qlora-tool-use-results.md)
- [Experiment 013: Runtime tool-policy evaluation](docs/experiments/013-agent-policy-evaluation.md)
- [Experiment 017: Agent runtime reliability hardening](docs/experiments/017-agent-runtime-reliability-hardening.md)
- [Experiment 018: API strict request validation](docs/experiments/018-api-strict-request-validation.md)
- [Experiment 019: API lifecycle and concurrency safety](docs/experiments/019-api-lifecycle-concurrency.md)
- [Experiment 020: API health and readiness management](docs/experiments/020-api-health-readiness.md)
- [Experiment 021: Explicit API model warm-up](docs/experiments/021-api-model-warmup.md)

## Limitations and next steps

- The evaluation set is small and synthetic; answer checks are string/term heuristics, not a semantic benchmark.
- Runtime policy enforcement improves the required tool sequence but does not guarantee that retrieved facts are counted or calculated correctly.
- The current adapter is an experiment, not a demonstrated improvement suitable for deployment.
- The RAG index, model weights, adapter checkpoints, local model cache, and generated experiment outputs are not stored in Git. Rebuild the RAG assets and obtain/model-train checkpoints separately when needed.
- Before another fine-tuning run, improve grounded multi-step answer quality, evaluate against a more robust held-out set, and define a measurable hypothesis.

## Engineering principles

- Report negative results as well as improvements.
- Keep generated artifacts and large checkpoints out of Git.
- Measure behavior, latency, and memory rather than relying on training loss alone.
- Preserve secrets in environment variables, not source code.
- Avoid GPU usage unless a clearly defined experiment requires it.
