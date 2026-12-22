# Manar AI Lab: Demo Guide

## 1. Purpose

This guide provides a reproducible sequence for demonstrating the main capabilities of Manar AI Lab.

The demo covers:
1. API health and readiness checks.
2. Direct language-model generation.
3. Calculator tool usage.
4. Retrieval from the technical knowledge base.
5. Multi-step retrieval followed by calculation.
6. Unsupported-query abstention.
7. API authentication and invalid-key rejection.

The examples demonstrate system behavior and tool orchestration. They should not be interpreted as proof of general factual accuracy.

## 2. Prerequisites

Before starting:
- Install the project dependencies using the setup guide.
- Prepare the RAG chunks, FAISS index, and metadata.
- Configure `MANAR_API_KEY`.
- Ensure the Qwen3-8B model weights are accessible.
- Ensure the environment has sufficient memory for model inference.
- Start the API using Uvicorn.

Refer to [Setup and Usage](setup-and-usage.md) for installation and configuration instructions.

Set the API base URL and key in your shell:

```bash
export API_URL='http://127.0.0.1:8000'
export MANAR_API_KEY='replace-with-a-local-secret'
```

The examples below use `curl` and assume the API is already running.

## 3. Check Service Health

```bash
curl "$API_URL/health"
curl "$API_URL/ready"
```

The readiness endpoint can return HTTP `503` before the agent is initialized. This is expected.

Initialize the agent explicitly:

```bash
curl -X POST "$API_URL/warmup" \
  -H "X-API-Key: $MANAR_API_KEY"
```

## 4. Demo: Direct Generation

```bash
curl -X POST "$API_URL/generate" \
  -H 'Content-Type: application/json' \
  -H "X-API-Key: $MANAR_API_KEY" \
  -d '{"prompt":"Explain what a REST API is in three sentences."}'
```

This request uses direct generation and does not require agent tool orchestration.

## 5. Demo: Calculator Tool

```bash
curl -X POST "$API_URL/agent" \
  -H 'Content-Type: application/json' \
  -H "X-API-Key: $MANAR_API_KEY" \
  -d '{"question":"What is 125 multiplied by 8?","max_tool_calls":3}'
```

Inspect `tool_used`, `tool_calls`, and `tool_history` to confirm whether the calculator was invoked.

## 6. Demo: RAG Retrieval

```bash
curl -X POST "$API_URL/agent" \
  -H 'Content-Type: application/json' \
  -H "X-API-Key: $MANAR_API_KEY" \
  -d '{"question":"According to the knowledge base, what quantization format does the common QLoRA configuration use?","max_tool_calls":3}'
```

The expected evidence is in `rag/data/lora_qlora.md`, which states that a common QLoRA configuration uses 4-bit NF4 quantization and BF16 computation.

Inspect `tool_history` to confirm that `rag_search` was used and check whether the answer includes a source citation.

## 7. Demo: Multi-Step RAG Then Calculator

```bash
curl -X POST "$API_URL/agent" \
  -H 'Content-Type: application/json' \
  -H "X-API-Key: $MANAR_API_KEY" \
  -d '{"question":"According to the knowledge base, QLoRA uses 4-bit NF4 quantization in a common configuration. Retrieve that bit-width and multiply it by 8.","max_tool_calls":3}'
```

Expected tool order:
1. `rag_search` retrieves the QLoRA configuration from the knowledge base.
2. `calculator` evaluates `4 * 8`.

The expected arithmetic result is `32`. Verify the actual tool sequence and retrieved evidence in `tool_history`.

## 8. Demo: Unsupported-Query Abstention

```bash
curl -X POST "$API_URL/agent" \
  -H 'Content-Type: application/json' \
  -H "X-API-Key: $MANAR_API_KEY" \
  -d '{"question":"What is the exact release date of Python 4.0?","max_tool_calls":3}'
```

In the verified test, the agent returned:

> The internal knowledge base does not contain the requested information.

The response used no tools and made no unsupported factual claim. This demonstrates the tested behavior for this particular query, not a guarantee for every unsupported question.

## 9. Demo: API Authentication

Test rejection using an invalid key:

```bash
curl -i -X POST "$API_URL/agent" \
  -H 'Content-Type: application/json' \
  -H 'X-API-Key: invalid-demo-key' \
  -d '{"question":"What is 125 multiplied by 8?","max_tool_calls":3}'
```

The verified test returned HTTP `401` with:

```json
{"detail":"Invalid or missing API key."}
```

Do not include real API keys in screenshots, recordings, source files, or public documentation.

## 10. What to Show During the Demo

- API health and readiness responses.
- A direct generation response.
- Calculator invocation and its result.
- Retrieved evidence and source citation.
- The RAG-then-calculator tool sequence.
- Unsupported-query abstention.
- Rejection of an invalid API key.
- Execution time, tool-call count, and peak VRAM metrics.

A successful demonstration does not establish general reasoning accuracy or semantic citation correctness.

## 11. Verified Demo Run

The following results were recorded during a Kaggle demonstration run.

### Environment

- GPU: NVIDIA Tesla T4, approximately 15 GB reported memory per GPU.
- Model: Qwen3-8B with 4-bit NF4 quantization.
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`.
- Vector index: FAISS.
- API framework: FastAPI with Uvicorn.
- Authentication: `MANAR_API_KEY`.
- Live inference used the base Qwen3-8B model without a loaded LoRA adapter.

### Observed results

| Test | HTTP status | Tool calls | Observed duration |
|---|---:|---:|---:|
| Agent warmup | 200 | N/A | 132.79 s |
| Direct generation | 200 | N/A | 6.81 s |
| Calculator | 200 | 1 | 8.01 s |
| RAG retrieval | 200 | 1 | 11.59 s |
| Multi-step RAG then calculator | 200 | 2 | 17.89 s |
| Unsupported-query abstention | 200 | 0 | 2.05 s |
| Invalid API key | 401 | N/A | 1.27 ms |

Peak VRAM reported during successful inference tests ranged from approximately 5.70 GB to 7.01 GB.

The final service checks returned HTTP `200` for both `/health` and `/ready`, with agent state `ready`.

A separate idle GPU snapshot showed 9,435 MiB used on the active Tesla T4 and 3 MiB on the second T4. GPU utilization was 0% at that moment.

The API log review covered 200 lines and found no entries containing `ERROR`, `CRITICAL`, `Traceback`, or `Exception`.

These measurements describe one execution environment and one demonstration run. Results may vary with hardware and runtime configuration.

## 12. Related Documentation

- [Project README](../README.md)
- [System Architecture](architecture.md)
- [Setup and Usage](setup-and-usage.md)
- [Experiments](experiments/)
- [Stage 2 End-to-End Verification Report](stage2-verification-report.md)
