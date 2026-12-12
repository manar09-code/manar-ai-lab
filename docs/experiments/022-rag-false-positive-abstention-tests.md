# Experiment 022: RAG False-Positive and Abstention Regression Tests

**Date:** 2026-12-12

## Objective

Strengthen regression coverage for questions where semantic retrieval returns
topically related passages that do not contain sufficient evidence to answer
the requested question.

## Problem Identified

The existing RAG retrieval benchmark achieved:

- Answerable source hits: 17/17 (100%).
- Mean reciprocal rank: 1.000.
- Insufficient-evidence queries returning results: 2/5 (40%).

Two unsupported questions retrieved unrelated technical passages:

- `unknown_02`: A QLoRA passage was retrieved for a question about the optimizer
  used during original Qwen3 pretraining.
- `unknown_03`: An inference passage was retrieved for a question about the
  number of GPUs used to train the original Qwen3 model.

The retrieved passages were semantically related but did not establish the
requested facts.

## Threshold Investigation

A CPU-only threshold sweep showed that increasing the similarity threshold
reduced false-positive retrieval but also significantly reduced answerable
source hits.

At the default threshold of 0.30, all 17 answerable cases found their expected
source. At 0.45, unsupported retrieval fell to 0/5, but answerable source hits
fell to 8/17.

The default threshold was therefore retained. A global lexical-overlap filter
was also avoided because valid paraphrased questions can have low literal
keyword overlap.

A separate top-k=1 run retained 17/17 answerable source hits but did not
reduce the two unsupported retrievals.

## Implementation

Added two regression tests without changing production retrieval behaviour.

### 1. RAG evaluator regression

File: `tests/test_rag_evaluation.py`

The new test uses the actual knowledge-base documents associated with
`unknown_02` and `unknown_03`.

It verifies that:
- An explicit abstention passes even when a semantically related passage
  was retrieved.
- An unsupported factual answer fails under the same retrieval conditions.

### 2. Agent-policy regression

File: `tests/test_agent_policy.py`

The new test simulates retrieval of the actual `lora_qlora.md` document for
the unsupported original-Qwen3-optimizer question.

It verifies that:
- The structurally valid retrieval result is forwarded to the model.
- The complete retrieved source text is included in the conversation.
- System and follow-up instructions distinguish similarity from factual
  support and require the model to acknowledge insufficient evidence.
- The agent completes the mocked interaction without executing an unnecessary
  calculator call.

## Validation

- RAG evaluation tests: 7 passed.
- Agent-policy tests: 11 passed.
- Full test suite: 159 passed.
- `git diff --check`: passed.
- CPU-only tests; no Qwen3 inference or GPU required.

## Limitations

These tests validate evaluator behaviour, evidence forwarding, and prompt
instructions using mocked model responses. They do not prove that the actual
Qwen3-8B model or recovered QLoRA adapter will reliably abstain.

The retrieval benchmark is also based on a small knowledge base containing
three Markdown documents and four chunks.

Real-model evaluation remains pending compatible GPU access.

## Conclusion

The project now has regression coverage for semantically related but
insufficient retrieval results at both the evaluation and agent-orchestration
levels.

The existing retrieval threshold and production behaviour remain unchanged.
Future improvements should focus on evidence sufficiency and knowledge-base
coverage rather than globally increasing the similarity threshold.
