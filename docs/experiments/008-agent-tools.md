# Experiment 008: Tool-Using Agent

## Objective

Build and evaluate a tool-using AI agent based on Qwen3-8B.

The agent should be able to:

- answer straightforward questions directly
- detect when a tool is required
- select the appropriate tool
- execute the tool safely
- incorporate the tool result into a final answer
- use the internal RAG knowledge base
- avoid inventing information when the retrieved context does not contain an answer

## Architecture

```text
User
  |
  v
Qwen3-8B Agent
  |
  +-- Direct answer
  |
  +-- Calculator tool
  |
  +-- RAG search tool
          |
          v
     FAISS Retriever
          |
          v
    Retrieved Context
          |
          v
       Qwen3-8B
          |
          v
      Final Answer
```
## Components

### Agent

`agents/core/qwen_agent.py`

The agent uses Qwen3-8B with BF16 precision and automatic device mapping.

The model first decides whether a tool is required. Tool calls use a constrained JSON protocol.

### Tool Registry

`agents/core/tool_registry.py`

Tools are registered using a common interface containing:

- name
- description
- parameter schema
- Python implementation

This allows additional tools to be added without changing the agent execution loop.

### Calculator Tool

`agents/tools/calculator.py`

The calculator evaluates basic arithmetic expressions using Python AST rather than arbitrary `eval()` execution.

Supported operations include addition, subtraction, multiplication, division, exponentiation, modulo, and unary plus/minus.

Example: `842 * 0.175 -> 147.35`

### RAG Search Tool

`agents/tools/rag_search.py`

The RAG tool connects the agent to the Experiment 007 retrieval pipeline.

It uses sentence-transformers embeddings, FAISS inner-product search, and the internal Markdown knowledge base.

The tool returns ranked chunks with similarity scores and source metadata.

## Evaluation

Five test cases were used.

| Test | Expected behavior |
|---|---|
| Calculator | Select calculator |
| REST API | Answer directly |
| QLoRA memory | Select RAG search and answer from context |
| Unknown optimizer | Select RAG search and acknowledge missing information |
| Inference metrics | Select RAG search and answer from context |

### Results

| Metric | Result |
|---|---:|
| Test cases | 5 |
| Tool-selection accuracy | **5/5 (100%)** |
| Deterministic answer checks | **5/5 (100%)** |
| Average latency | **3.39 s** |
| Median latency | **3.38 s** |
| Average peak VRAM | **15.49 GB** |
| Maximum peak VRAM | **15.57 GB** |

The answer checks are deterministic heuristic checks designed specifically for this evaluation suite. They should not be interpreted as a general-purpose measure of LLM answer quality.
## Key Findings

1. The agent selected the expected tool across all five evaluation cases.
2. The agent can ground answers using information retrieved from the internal knowledge base.
3. The agent can acknowledge when the retrieved context does not contain enough information.
4. Tool execution introduces additional latency compared with direct answers.
5. RAG-based tool execution increases peak GPU memory usage because the retrieval pipeline and generation model are active together.

## Limitations

- The evaluation uses only five test cases.
- Answer quality is checked using deterministic heuristics rather than a human or model-based semantic evaluator.
- The RAG retriever currently lacks a similarity threshold for rejecting unrelated queries.
- The agent currently supports a single tool-call loop.
- Tool selection relies on a model-generated JSON protocol.

## Conclusion

Experiment 008 extends the RAG pipeline into a tool-using AI agent.

The agent follows a structured workflow:

1. Interpret the user request.
2. Decide whether a tool is required.
3. Select the appropriate tool.
4. Execute the tool.
5. Provide the tool result back to the model.
6. Generate a final answer grounded in the available information.

On the five-case evaluation suite, the agent achieved 5/5 expected tool selections and 5/5 deterministic answer checks. The experiment provides the foundation for integrating the agent into the FastAPI AI Gateway planned in Experiment 009.
