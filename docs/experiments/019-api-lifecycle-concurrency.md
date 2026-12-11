# Experiment 019 — API Lifecycle and Concurrency Safety

**Date:** 2026-12-11

**Status:** Implementation complete; all 146 unit tests passed.

## Objective

Investigate and prevent concurrency problems involving shared API agent
initialization, RAG retriever initialization, retrieval execution, and
model inference.

The investigation focused on resources shared by concurrent requests
within a single Python process.

## Initial findings

Four concurrency problems were reproduced.

| Component | Concurrent operations | Initial behavior |
|---|---:|---:|
| API agent initialization | 8 | 8 instances created |
| RAG retriever initialization | 8 | 8 instances created |
| RAG retrieval | 8 | 8 overlapping calls |
| Model inference | 8 | 8 overlapping generations |

The inference overlap also risked inconsistent CUDA peak-memory
measurements because requests could reset and read shared device statistics
during another request.

## Implemented protections

### 1. Thread-safe API agent initialization

Added a module-level initialization lock in `api/main.py`.

Double-checked initialization ensures that simultaneous first requests
create only one `QwenAgent` instance within the process.

### 2. Thread-safe RAG retriever initialization

Added `_retriever_lock` in `agents/tools/rag_search.py`.

Concurrent first searches now initialize only one shared retriever.

### 3. Serialized RAG retrieval

Added `_retrieval_lock` around calls to the shared retriever.

This prevents overlapping retrieval operations on the same
SentenceTransformer and FAISS resources.

The lock is separate from the initialization lock because protecting
object construction does not automatically protect its subsequent use.

### 4. Serialized model inference

Added a per-instance `_inference_lock` to `QwenAgent`.

Both `run()` and `generate_direct()` acquire the same lock for their
complete operations.

This protects:

- Shared model generation.
- CUDA peak-memory counter resets.
- CUDA peak-memory measurements.
- Multi-step agent requests from overlapping another request on the
  same agent instance.

The lock covers the complete request rather than individual generation
calls so memory measurements remain associated with one operation.

## Concurrency regression tests

Added four tests:

- `test_concurrent_initialization_creates_one_agent`
- `test_concurrent_initialization_creates_one_retriever`
- `test_concurrent_retrieval_calls_are_serialized`
- `test_run_and_direct_generation_do_not_overlap`

The tests use controlled fake agents and retrievers. They do not require
loading Qwen3-8B or using a GPU.

Each test was able to reproduce the corresponding race before the
protection was added.

## Validation

API, agent-core, and RAG search tests were executed individually.

The complete test suite was then run:

`python -m unittest discover -s tests -v`

Results:

- Total tests: 146
- Passed: 146
- Failed: 0
- Runtime: approximately 5.27 seconds.

## Limitations

The synchronization locks are process-local.

If the application runs multiple server worker processes, each process
has its own agent instance, retriever instance, and locks. These locks do
not coordinate model loading or inference across processes.

The current design serializes inference on one agent instance and RAG
retrieval within one process. This favors resource safety over maximum
parallel throughput.

Future scaling could introduce a dedicated inference worker, controlled
request queue, model batching, or explicit cross-process resource
management.

## Conclusion

Experiment 019 identified and corrected four reproducible concurrency
problems.

API initialization, RAG initialization, RAG retrieval, and model
inference now have explicit synchronization protections within one
Python process.

All 146 automated tests pass.

Experiment 019's implementation and regression tests are complete.
