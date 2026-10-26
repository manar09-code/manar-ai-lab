# Experiment 014 — Grounded Counting Evaluation

**Date:** 2026-10-22  
**Case:** `multi_05`  
**Status:** Passed for both the base model and QLoRA adapter.

## Objective

Verify that the agent counts generation-quality criteria from retrieved
RAG evidence and uses the calculator for the requested multiplication.

Question:

> According to the internal knowledge base, how many generation-quality
> criteria are listed for RAG? Multiply the count by 5.

## Environment

- Base model: `Qwen/Qwen3-8B`
- Adapter: `outputs/qwen3-8b-agent-qlora`
- GPU: NVIDIA L40S, approximately 46 GB
- PyTorch: `2.11.0+cu128`
- RAG chunks and FAISS index rebuilt from the experiment branch.

## Results

| Metric | Base model | QLoRA adapter |
|---|---:|---:|
| Required tool sequence | Pass | Pass |
| Tool sequence | `rag_search -> calculator` | `rag_search -> calculator` |
| Retrieved count | 3 | 3 |
| Calculator expression | `3 * 5` | `3 * 5` |
| Calculator result | 15 | 15 |
| Final answer | 15 | 15 |
| Generation latency | 7.29 s | 6.02 s |
| Peak GPU memory | 15.67 GB | 15.74 GB |

Both variants retrieved `rag_systems.md`, chunk 3, which lists:
1. Factual grounding.
2. Relevance.
3. Whether the answer is supported by retrieved context.

Both models passed the required tool sequence, used the retrieved count in
the calculator expression, and produced the expected answer of 15.

## Interpretation and limitations

The targeted `multi_05` failure was not reproduced after the source and
agent-policy changes. This is evidence that the fix works for this case
in the tested configuration.

This was one deterministic evaluation run per model on one case. It does
not establish a general improvement in reasoning quality or prove that
the adapter outperforms the base model. Broader evaluation and repeated
runs would be needed for those claims.

The generated evaluation output is saved separately at
`outputs/evaluation/014-grounded-counting-multi05.json` on the evaluation
machine.
