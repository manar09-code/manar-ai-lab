# Manar AI Lab: Demo Guide

## 1. Purpose

This guide provides a reproducible sequence for demonstrating the main capabilities of Manar AI Lab.

The demo covers:

1. API health and readiness checks.
2. Direct language-model generation.
3. Calculator tool usage.
4. Retrieval from the technical knowledge base.
5. A multi-step request requiring retrieval before calculation.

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

Check that the API process is responding:

```bash
curl "$API_URL/health"
```

Check whether the agent has been initialized:

```bash
curl "$API_URL/ready"
```

The readiness endpoint can return HTTP `503` before the agent is initialized. This is expected.

Initialize the agent explicitly:

```bash
curl -X POST "$API_URL/warmup" \
  -H "X-API-Key: $MANAR_API_KEY"
```

## 4. Demo: Direct Generation

Send a prompt directly to the language model:

```bash
curl -X POST "$API_URL/generate" \
  -H 'Content-Type: application/json' \
  -H "X-API-Key: $MANAR_API_KEY" \
  -d '{"prompt":"Explain what a REST API is in three sentences."}'
```

This request uses direct generation and does not require agent tool orchestration.

## 5. Demo: Calculator Tool

Submit an arithmetic question to the agent:

```bash
curl -X POST "$API_URL/agent" \
  -H 'Content-Type: application/json' \
  -H "X-API-Key: $MANAR_API_KEY" \
  -d '{"question":"What is 125 multiplied by 8?","max_tool_calls":3}'
```

Inspect the response fields `tool_used`, `tool_calls`, and `tool_history` to confirm whether the calculator was invoked.

## 6. Demo: RAG Retrieval

Ask a question explicitly grounded in the internal knowledge base:

```bash
curl -X POST "$API_URL/agent" \
  -H 'Content-Type: application/json' \
  -H "X-API-Key: $MANAR_API_KEY" \
  -d '{"question":"According to the knowledge base, what quantization format does the common QLoRA configuration use?","max_tool_calls":3}'
```

The expected evidence is in `rag/data/lora_qlora.md`, which states that a common QLoRA configuration uses 4-bit NF4 quantization and BF16 computation.

Inspect `tool_history` to confirm that `rag_search` was used. Check whether the answer includes a source citation.

## 7. Demo: Multi-Step RAG Then Calculator

This example combines a document-grounded question with arithmetic. The agent should retrieve the value before invoking the calculator.

```bash
curl -X POST "$API_URL/agent" \
  -H 'Content-Type: application/json' \
  -H "X-API-Key: $MANAR_API_KEY" \
  -d '{"question":"According to the knowledge base, QLoRA uses 4-bit NF4 quantization in a common configuration. Retrieve that bit-width and multiply it by 8.","max_tool_calls":3}'
```

Expected tool order:

1. `rag_search` retrieves the QLoRA configuration from the knowledge base.
2. `calculator` evaluates `4 * 8`.

The expected arithmetic result is `32`. Verify the actual tool sequence and retrieved evidence in `tool_history`; do not rely on the final answer alone.

## 8. What to Show During the Demo

- API health and readiness responses.
- A direct generation response.
- Calculator invocation and its result.
- Retrieved evidence and source citation.
- The RAG-then-calculator tool sequence.
- Execution time, tool-call count, and peak VRAM metrics.

A successful demonstration of these examples does not establish general reasoning accuracy or semantic citation correctness.

## 9. Related Documentation

- [Project README](../README.md)
- [System Architecture](architecture.md)
- [Setup and Usage](setup-and-usage.md)
- [Experiments](experiments/)
