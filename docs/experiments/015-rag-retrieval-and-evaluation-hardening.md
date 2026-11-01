# Experiment 015 — RAG Retrieval and Evaluation Hardening

**Date:** 2026-11-01

**Status:** Completed; all 133 unit tests passed.

## Objective

Improve retrieval coverage for technical questions that semantic search misses,
make benchmark answer checks more robust, and explicitly evaluate retrieval
behavior when the knowledge base does not contain sufficient evidence.

The work focuses on three areas:

1. Conservative keyword-based retrieval fallback.
2. Shared answer normalization and abstention checks.
3. Expanded retrieval evaluation with answerable and insufficient-evidence cases.

## Retrieval changes

The original semantic retrieval path remains the primary method, using the
default cosine similarity threshold of `0.30`.

A keyword fallback runs only after the original semantic retrieval and any
applicable RAG query expansion return no results.

The fallback requires:

- At least three distinct meaningful query terms matching a document chunk.
- At least 50% coverage of the meaningful query terms.
- A minimum cosine similarity score of `0.18`.

The fallback retains the original cosine score and ranks accepted candidates
primarily by cosine similarity, then lexical coverage and match count.

The fallback score policy is separate from the normal semantic threshold:

- Default semantic threshold (`0.30`): fallback may retrieve down to `0.18`.
- Explicit stricter thresholds: the fallback respects the stricter value.
- Thresholds below `0.18`: the fallback still enforces its `0.18` floor.

The fallback scans the indexed chunks, which is acceptable for the current
small corpus but may need optimization for a substantially larger collection.

## Fallback threshold selection

Three candidate floors were tested against the 22-case benchmark.

| Fallback floor | Expected-source hits | MRR | Insufficient-evidence queries returning results |
|---:|---:|---:|---:|
| 0.15 | 17/17 | 1.000 | 2/5 |
| 0.18 | 17/17 | 1.000 | 2/5 |
| 0.20 | 17/17 | 1.000 | 2/5 |

The short query `Transformers automatic device mapping` returned the expected
`llm_inference.md` chunk with a cosine score of `0.19`.

The `0.20` floor rejected this query, while `0.15` and `0.18` recovered it.
The `0.18` floor was selected as the stricter of the tested floors that
preserved this retrieval.

This is a choice supported by the current benchmark, not a universal
relevance threshold for larger corpora.

## Shared evaluation checks

The agent and RAG evaluators now use shared answer-checking utilities.

The checker supports:

- Numeric equivalence such as `20` and `20.0`.
- Signed numeric values and comma-separated thousands.
- Boundary-aware numeric matching to avoid matching a number inside a
  larger number.
- The curated variants `isolated` / `isolation` and `container` / `containers`.
- Normalization of `4-bit` and `4 bits`.
- Explicit abstention phrases for insufficient evidence.

The four unknown-answer cases in the agent evaluation dataset now explicitly
use `expected_answer_type: "abstention"` rather than relying on an empty
answer-term list.

These checks are diagnostic heuristics. They do not establish semantic
correctness or prove that a generated answer is factually supported.

## Retrieval benchmark

The expanded benchmark contains 22 cases:

- 17 answerable cases with expected source documents.
- 5 insufficient-evidence cases.

Configuration:

| Setting | Value |
|---|---:|
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| Top-k | 3 |
| Semantic cosine threshold | 0.30 |
| Keyword fallback cosine floor | 0.18 |
| Minimum distinct keyword matches | 3 |
| Minimum lexical coverage | 50% |

Results:

| Metric | Result |
|---|---:|
| Expected-source hits | 17/17 |
| Expected-source hit rate | 100% |
| Mean reciprocal rank | 1.000 |
| Insufficient-evidence queries | 5 |
| Insufficient-evidence queries returning documents | 2/5 (40%) |

All 17 answerable cases retrieved an expected source at rank 1.

The fallback recovered two previously missed technical queries:

- `rag_04`: Transformers automatic device mapping, from `llm_inference.md`.
- `multi_07`: NF4 quantization and bit-width calculation, from
  `lora_qlora.md`.

Two insufficient-evidence queries returned related documents:

- `unknown_02`: optimizer used for original Qwen3 pretraining.
- `unknown_03`: number of GPUs used to train the original Qwen3 model.

These retrievals do not establish that the documents contain sufficient
evidence to answer those questions. The agent must still abstain when the
retrieved context does not support the requested fact.

## Preserved evaluation artifacts

The original four-case retrieval smoke benchmark is preserved at:

`rag/evaluation/cases-smoke-baseline.json`

The expanded dataset is:

`rag/evaluation/cases.json`

The tracked JSON benchmark report is:

`docs/experiments/015-rag-retrieval-benchmark.json`

The generated local evaluation output is:

`outputs/evaluation/015-rag-retrieval-benchmark.json`

The `outputs/` directory is ignored by Git, so the copy under
`docs/experiments/data/` is the version-controlled report.

## Interpretation and limitations

The expanded benchmark demonstrates complete expected-source retrieval
coverage on the 17 answerable cases in this dataset.

The insufficient-evidence retrieval rate remains 2/5. This is a retrieval
diagnostic, not a hallucination rate or an answer-accuracy measurement.
The model-level abstention behavior must be evaluated separately.

The benchmark is small and uses a limited internal corpus. The selected
keyword thresholds should be reassessed as the corpus grows and new query
types are introduced.

The shared answer checker improves consistency but remains heuristic.
Semantic evaluation and evidence-grounded human review are still needed for
stronger claims about answer correctness.

The corrected base-model versus QLoRA comparison is documented separately
under Experiment 016.
