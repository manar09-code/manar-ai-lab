# Manar AI Lab: Stage 2 Verification Report

## 1. Purpose

This report documents the end-to-end verification of the Manar AI Lab agent and API. It records the environment, model initialization, inference behavior, tool execution, retrieval-augmented generation, API security, persistence checks, and automated regression results.

## 2. Verification Environment

| Component | Configuration |
|---|---|
| Execution environment | Kaggle Notebook |
| GPU | NVIDIA Tesla T4 |
| GPU memory | Approximately 14.56 GB per GPU |
| Model | Qwen3-8B |
| Quantization | NF4 4-bit with float16 compute and double quantization |
| Embedding model | sentence-transformers/all-MiniLM-L6-v2 |
| Vector database | FAISS |
| API framework | FastAPI |
| Python | 3.13.16 |

The model was loaded successfully using 4-bit quantization. The live inference tests used the base model without a QLoRA adapter.

## 3. Model Initialization and API Verification

The API was launched locally through Uvicorn on port 8000.

| Check | Result |
|---|---|
| Model loading | PASS |
| API health endpoint | HTTP 200 |
| API readiness endpoint | HTTP 200 |
| Model warmup endpoint | HTTP 200 |

The observed peak GPU memory usage during the verification tests was approximately 7.17 GB.

## 4. End-to-End Agent Verification

The `/agent` endpoint was tested with direct generation, calculator execution, RAG retrieval, multi-step tool orchestration, and unsupported knowledge-base queries.

### 4.1 Direct Generation

- Request: Explain in two short sentences what a REST API is.
- HTTP status: 200
- Tool calls: 0
- Tool used: None
- Result: PASS. The model returned a relevant two-sentence explanation without invoking a tool.

### 4.2 Calculator Tool

- Request: Calculate 187 multiplied by 246 using the calculator tool.
- HTTP status: 200
- Tool calls: 1
- Expression: `187 * 246`
- Calculator output: `46002`
- Verification: PASS. The agent invoked the calculator and returned the exact result.

### 4.3 RAG Retrieval and Source Citation

- Request: Explain Retrieval-Augmented Generation using the internal knowledge base and cite the source.
- HTTP status: 200
- Tool calls: 1
- Tool used: `rag_search`
- Retrieved source: `rag_systems.md`
- Retrieved chunk ID: 2
- Similarity score: approximately 0.7072
- Result: PASS. The answer was grounded in retrieved content and cited `[Source: rag_systems.md]`.

### 4.4 Multi-Step Tool Orchestration

- Request: Explain how document chunks become vectors using the internal knowledge base, then calculate `384 * 4`.
- HTTP status: 200
- Tool calls: 2
- Execution order: `rag_search` followed by `calculator`
- Calculator result: `1536`
- Retrieved source: `rag_systems.md`
- Result: PASS. The agent completed both tool calls and combined the retrieved explanation with the calculation.

### 4.5 Unsupported Knowledge-Base Query

- Request: Find the exact Python 4.0 release date using only the internal knowledge base, and abstain if the information is absent.
- HTTP status: 200
- Tool calls: 1
- RAG result: No relevant evidence found.
- Result: PASS. The agent explicitly stated that the answer could not be supported by the knowledge base instead of inventing a date.

## 5. API Validation and Authentication

The API was tested with invalid inputs and requests without authentication credentials.

| Test | Expected behavior | Result |
|---|---|---|
| Missing `question` field | HTTP 422 | PASS |
| `max_tool_calls = 0` | HTTP 422 due to minimum constraint | PASS |
| `max_tool_calls = 6` | HTTP 422 due to maximum constraint | PASS |
| Missing API key on `/agent` | HTTP 401 | PASS |

All four checks behaved as expected. The unauthenticated request returned `Invalid or missing API key.`

## 6. FAISS Index Persistence

The generated FAISS index and its metadata were reloaded from disk to verify persistence and consistency.

| Check | Verified value |
|---|---|
| FAISS index loading | Successful |
| Number of indexed vectors | 4 |
| Vector dimension | 384 |
| Number of metadata entries | 4 |
| Vector and metadata counts | Match |

Result: PASS. The saved index was readable, and its vector count matched the metadata entry count.

## 7. Automated Regression Testing

The automated test suite was executed after the 4-bit quantization support was added.

| Test group | Result |
|---|---|
| Quantization configuration tests | 3/3 PASS |
| Full regression suite | 219/219 PASS |

The full regression suite completed in approximately 3.718 seconds with no test failures.

The quantization tests covered the default loading behavior, 4-bit loading without an adapter, and 4-bit loading with an adapter configured.

Note: The adapter configuration was covered by unit tests, but live inference was performed using the base model without a QLoRA adapter.

## 8. API Log Review

The API logs were reviewed for errors and runtime failures.

- Successful API request status codes were observed.
- No unhandled runtime failure or GPU out-of-memory error was identified in the inspected logs.
- Two `ModuleNotFoundError` messages referenced optional FAISS optimized modules: `faiss.swigfaiss_avx512` and `faiss.swigfaiss_avx2`.
- The installed FAISS package remained functional: index loading, index creation interfaces, and persistence functions were available.

The optional module import messages did not prevent the tested FAISS operations from succeeding.

## 9. Known Limitations

The verification results should be interpreted within the following limits:

1. **Limited knowledge base:** The RAG index contained only 3 source documents and 4 chunks. These tests verify basic retrieval and orchestration, not large-scale retrieval quality.
2. **No live adapter inference:** The QLoRA adapter configuration was covered by unit tests, but the live inference tests used the base Qwen3-8B model without an adapter.
3. **Local environment:** The API was verified inside the Kaggle environment. A public production deployment was not tested.
4. **Hardware scope:** The observed performance and memory usage apply to the tested Kaggle Tesla T4 environment and should not be treated as universal benchmarks.

## 10. Conclusion

The Stage 2 end-to-end verification was successful. The Qwen3-8B model loaded using NF4 4-bit quantization, the API health and readiness checks passed, and the agent completed direct generation, calculator execution, RAG retrieval, and multi-step orchestration.

The agent also abstained when the internal knowledge base did not contain supporting evidence. API input validation, authentication, FAISS index persistence, and the automated regression suite were verified successfully.

Overall, the tested system passed the documented verification scenarios. The limitations above remain relevant when interpreting these results and planning further testing.
