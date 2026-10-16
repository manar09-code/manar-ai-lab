# Experiment 013: Runtime Tool-Policy Evaluation

**Date:** 2026-10-16  
**Code commit:** `a7b9222`  
**Base model:** `Qwen/Qwen3-8B`  
**Adapter:** Existing `outputs/qwen3-8b-agent-qlora` checkpoint  
**Scope:** Eight multi-step held-out cases  
**Training:** None. Model weights were not changed.

## Objective

Check whether the new runtime policy enforces the required `rag_search`
followed by `calculator` sequence. Review the saved answers for correctness
without paying for another inference run.

## Results

All eight cases used the expected tool sequence with both model variants.

| Metric | Base | QLoRA adapter |
|---|---:|---:|
| Correct tool sequences | 8/8 | 8/8 |
| Answer checks under original literal matcher | 5/8 | 5/8 |
| Answer checks after normalization-only re-score | 5/8 | 6/8 |
| Average generation latency | 3.92 s | 5.34 s |

The normalized scores were computed offline from the saved answers. No model
was rerun. The updated matcher treats equivalent forms such as `4 bits` and
`4-bit` consistently and avoids matching the number `4` inside `14`.

## Review of failed cases

### `multi_01`: bit width and square

The source document `rag/data/lora_qlora.md` describes 4-bit NF4 quantization.

- Base answer: gives `16` but omits the bit width. It remains a failure.
- Adapter answer: says `4 bits` and gives `16`. The original literal checker
  rejected this wording; the normalized checker accepts it.

### `multi_02`: projection-module count

The same source document names `q_proj`, `k_proj`, `v_proj`, and `o_proj`.
There are four modules, so the expected calculation is `4 × 3 = 12`.

- Base answer: returns `12` but omits the intermediate count. It fails the
  benchmark's all-terms-required check, although its final number is correct.
- Adapter answer: returns `3`, which is incorrect.

### `multi_05`: RAG generation-quality criteria

The source document `rag/data/rag_systems.md` identifies three criteria:
factual grounding, relevance, and whether the answer is supported by retrieved
context. The expected calculation is `3 × 5 = 15`.

Both models returned `10`. This is a genuine source-grounded answer failure.

## Interpretation

The runtime policy reliably enforced tool order in this eight-case check.
That is an orchestration result, not evidence that QLoRA improved reasoning.
The adapter had the same raw literal-check score as the base model and higher
average latency in this run. Normalizing equivalent bit-width wording raises
the adapter's offline score by one case, but does not correct its failures on
`multi_02` or `multi_05`.

The suite is small, and its answer checks remain heuristic rather than a
semantic evaluation. In particular, requiring all answer terms measures
whether the response explicitly states intermediate facts as well as the
final result. Results should not be generalized beyond this suite.

## Decision

- Keep the runtime tool-order enforcement.
- Do not deploy the adapter as a demonstrated quality improvement.
- Do not retrain yet.
- Continue improving grounded multi-step answer quality and the evaluation
  methodology before considering another GPU run.

The original saved output is `outputs/evaluation/013-agent-policy-multistep.json`.
The generated `outputs/` directory is intentionally kept out of Git; this
report records the important outcomes.

## Local integration-test status

**Full local test suite: 58 tests passed** on 2026-10-16 with Python 3.10.12
inside an isolated `.venv`.

| Test group | Passed |
|---|---:|
| Agent core | 16 |
| Runtime policy | 3 |
| Answer checks | 10 |
| API | 6 |
| Calculator | 6 |
| RAG retrieval | 5 |
| Tool policy | 12 |
| **Total** | **58** |

API tests cover health, request validation, and API-key authentication.
RAG tests cover relevant and unrelated queries, input validation, and result
ranking. Retrieval uses the generated FAISS index and metadata files plus
`sentence-transformers/all-MiniLM-L6-v2`.

Generated index files and local virtual environments are excluded from Git.
Both Brev GPU instances remained stopped during local integration testing.

Reproduce the test run with:

`python -m unittest discover -s tests -v`

The local test environment uses FastAPI, `httpx2`, FAISS, and Sentence
Transformers.
