# Manar AI Lab: System Architecture

## 1. Overview

Manar AI Lab is an experimental AI/LLM engineering project built around Qwen3-8B. It combines language-model inference, retrieval-augmented generation (RAG), tool-using agent orchestration, a FastAPI service, and evaluation tooling.

The project explores controlled tool use and evidence-grounded responses. It is a portfolio and research prototype, not a production-ready service.

## 2. High-Level Architecture

**Diagram:** [System Architecture](diagrams/system-architecture.mmd)

```mermaid
flowchart TD
    Client[Client] --> API[FastAPI API]
    API --> Auth[API Key Authentication]
    API --> Health[Health and Readiness]
    Auth --> Agent[QwenAgent]
    Agent --> Model[Qwen3-8B]
    Agent --> Policy[Required Tool Sequence]
    Agent --> Registry[Tool Registry]
    Registry --> Calc[Calculator]
    Registry --> RAGTool[RAG Search Tool]
    RAGTool --> Retriever[Retriever]
    Retriever --> Embed[Sentence Transformers]
    Retriever --> FAISS[FAISS Index]
    Retriever --> Metadata[Chunk Metadata]
    KB[Technical Knowledge Base] --> Embed
    Embed --> FAISS
```

## 3. Main Components

### 3.1 API Layer

The FastAPI application in `api/main.py` exposes:

| Endpoint | Method | Authentication | Purpose |
|---|---|---|---|
| `/health` | GET | No | Basic service health |
| `/ready` | GET | No | Reports whether the agent is initialized |
| `/warmup` | POST | Yes | Initializes the agent |
| `/generate` | POST | Yes | Direct language-model generation |
| `/agent` | POST | Yes | Runs the tool-using agent |

Protected endpoints use `MANAR_API_KEY`. Authentication compares supplied and configured keys using `hmac.compare_digest`.

The HTTP middleware assigns a request ID and logs the request method, path, response status, and latency.

The agent is initialized lazily and protected by a lock. An optional PEFT adapter can be configured through `QWEN_ADAPTER_PATH`. The configured directory must contain `adapter_config.json` and adapter weights (`adapter_model.safetensors` or `adapter_model.bin`).

### 3.2 Language Model and Agent

`agents/core/qwen_agent.py` implements `QwenAgent`.

The agent supports direct text generation, tool selection and execution, tool-call history, a configurable maximum number of tool calls, runtime enforcement of required tool order, duplicate tool-call prevention, and limits on policy reprompts.

It also reports generation time and peak VRAM when CUDA is available.

The agent uses Qwen3-8B and can optionally load a PEFT adapter.

### 3.3 Tool Policy and Registry

`agents/core/tool_policy.py` determines which tools a request requires.

The current policy uses regular-expression heuristics to detect explicit references to the internal knowledge base or supplied documentation, as well as common arithmetic requests and numerical expressions.

When both tools are required, the expected sequence is:

1. `rag_search`
2. `calculator`

`agents/core/register_tools.py` registers two tools:

| Tool | Purpose |
|---|---|
| `rag_search` | Retrieves evidence from the internal technical knowledge base |
| `calculator` | Evaluates arithmetic expressions |

The registry is implemented in `agents/core/tool_registry.py`.

### 3.4 Retrieval-Augmented Generation

The RAG subsystem retrieves relevant passages from a local technical knowledge base.

Its main components are:

- `rag/data/build_chunks.py`: prepares document chunks.
- `rag/embeddings/build_index.py`: builds the vector index and metadata.
- `rag/retrieval/retriever.py`: performs retrieval.
- `agents/tools/rag_search.py`: exposes retrieval as an agent tool.
- `agents/core/rag_evidence.py`: validates evidence records.

The retrieval process uses Sentence Transformers with `all-MiniLM-L6-v2`, normalized query embeddings, a FAISS inner-product index, a default similarity threshold of `0.30`, and a default retrieval limit of three results.

If the initial semantic search produces no acceptable results, the retriever can try query expansion for recognized RAG-related queries and a separate keyword fallback.

Question-aware evidence filters reject certain passages that do not contain the evidence type requested by supported query patterns, such as named optimizers or explicit GPU training counts.

### 3.5 Evidence Validation

Retrieved evidence is checked for:

- A positive integer rank.
- A finite numeric similarity score.
- A non-empty source filename.
- A non-negative integer chunk ID.
- Non-empty source text.

The RAG tool validates its output, and the agent validates the RAG payload again at its own boundary.

If retrieval fails, returns no usable evidence, or supplies malformed evidence, the agent refuses to calculate from unsupported values.

The citation safeguard appends references to retrieved source filenames when a final answer contains retrieved sources but lacks a valid citation.

This is structural and filename-based validation. It does not establish semantic entailment between every answer claim and its cited passage.

## 4. Execution Workflows

### 4.1 Agent Request Flow

**Diagram:** [Agent Workflow](diagrams/agent-workflow.mmd)

1. The client sends a question to `POST /agent` with an API key.
2. FastAPI validates the request and authenticates the client.
3. The agent determines the required tool sequence.
4. Qwen3-8B generates a response or requests a tool call.
5. The agent validates the requested tool and its arguments.
6. The tool registry executes the calculator or RAG search tool.
7. Tool results are added to the conversation context.
8. The model generates the final response.
9. The API returns the answer, tool history, execution time, and available VRAM metrics.

When a question requires both document evidence and arithmetic, the policy requires retrieval before calculation. If the retrieved evidence is insufficient or malformed, the agent refuses to calculate using unsupported values.

### 4.2 Retrieval Flow

**Diagram:** [RAG Retrieval Workflow](diagrams/rag-retrieval-workflow.mmd)

The retrieval process follows this sequence:

1. Validate the query and retrieval parameters.
2. Encode the query using `all-MiniLM-L6-v2`.
3. Search the FAISS index and apply the similarity threshold.
4. Apply question-aware evidence filtering.
5. If no results remain, try supported query expansion.
6. If expanded retrieval also returns no results, try keyword fallback.
7. Return validated, ranked evidence or an empty result.

The default retrieval configuration uses `top_k=3` and a similarity threshold of `0.30`. The keyword fallback uses a lower cosine-score floor under the default configuration. These mechanisms improve retrieval coverage but do not constitute general semantic verification.

## 5. Evaluation and Verification

### 5.1 Automated Tests

The latest recorded full regression run completed with:

| Metric | Result |
|---|---:|
| Tests passed | 216 |
| Tests failed | 0 |
| Runtime | 3.616 seconds |
| Overall code coverage | 55% |

Five core modules reached 100% test coverage: evidence validation, tool policy, tool registry, RAG search tool, and citation checks.

### 5.2 Retrieval Benchmark

The Phase 4 retrieval benchmark contained 22 cases:

| Metric | Result |
|---|---:|
| Answerable cases | 17 |
| Expected-source hit rate | 17/17 (100%) |
| Mean reciprocal rank | 1.0000 |
| Insufficient-evidence cases returning results | 0/5 |

The question-aware filter removed the observed false-positive retrievals while preserving all expected-source hits in this benchmark.

### 5.3 Interpretation and Limitations

These results describe the tested cases, not universal system reliability.

- Answer checks use normalized keyword and numeric matching rather than full semantic evaluation.
- Citation checks verify source filenames, not claim-level entailment.
- Question-aware evidence filters are targeted heuristics for selected query patterns.
- The retrieval benchmark contains a limited number of answerable and insufficient-evidence cases.
- A successful tool sequence does not guarantee a factually correct final answer.
- The optional QLoRA adapter has not demonstrated reliable overall quality improvement.

## 6. Security and Operational Considerations

- Keep `MANAR_API_KEY` in environment variables and never commit real secrets.
- The health and readiness endpoints do not require API-key authentication.
- Model initialization is lazy; generation and agent requests require model dependencies, weights, and sufficient memory.
- RAG index files, model checkpoints, caches, and generated evaluation artifacts are not all tracked in Git.
- GPU execution is optional for development tasks that do not require model inference.

## 7. Related Documentation

- [Project README](../README.md)
- [Setup and Usage](setup-and-usage.md)
- [Demo Guide](demo-guide.md)
- [Experiments](experiments/)
