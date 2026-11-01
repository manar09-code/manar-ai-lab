# Experiment 012: QLoRA for Agent Tool Use

**Date:** 2026-10-14  
**Base model:** Qwen/Qwen3-8B  
**Method:** 4-bit NF4 QLoRA, BF16 compute, LoRA rank 16, alpha 32  
**Training data:** 64 examples  
**Validation data:** 16 examples  
**Evaluation:** 30 cases; heuristic answer-term checks

## Training

- Epochs completed: 3
- Optimizer steps: 24
- Training time: 86.14 seconds
- Training loss: 1.419
- Final evaluation loss: 0.9227
- Peak allocated training VRAM: 6.62 GB
- Adapter: `outputs/qwen3-8b-agent-qlora`

## Base vs. full adapter

| Metric | Base | Full adapter |
|---|---:|---:|
| Correct tool sequences | 20/30 (66.7%) | 21/30 (70.0%) |
| Answer checks passed | 23/30 (76.7%) | 24/30 (80.0%) |
| Both checks passed | 17/30 (56.7%) | 18/30 (60.0%) |
| Average generation latency | 2.53 s | 4.04 s |
| Peak allocated VRAM during evaluation | 15.639 GB | 15.706 GB |

## Results by category

| Category | Base: tool sequence | Adapter: tool sequence | Base: joint success | Adapter: joint success |
|---|---:|---:|---:|---:|
| Direct answer (6 cases) | 3/6 | 6/6 | 2/6 | 4/6 |
| Calculator (6 cases) | 5/6 | 5/6 | 5/6 | 5/6 |
| Grounded RAG (6 cases) | 6/6 | 6/6 | 5/6 | 5/6 |
| Unknown RAG (4 cases) | 4/4 | 4/4 | 4/4 | 4/4 |
| Multi-step (8 cases) | 2/8 | 0/8 | 1/8 | 0/8 |

## Interpretation

The adapter produced small overall gains on this 30-case test suite, but regressed on multi-step tool sequencing: 0/8 cases passed, versus 2/8 for the base model. Mean generation latency also increased in this run.

The evaluation uses exact tool-sequence matching and heuristic answer-term checks. This is a small evaluation suite, not evidence of general model improvement. The lower training and validation loss did not translate into better multi-step behavior.

**Decision:** Do not deploy this adapter or continue training blindly. Inspect the failed multi-step examples, verify training/runtime chat-template alignment, review dataset quality, and improve evaluation before another run.

The recovered full comparison report, including all 30 individual cases for each model variant, is preserved in `docs/experiments/012-agent-qlora-tool-use-report.json`. Its SHA-256 checksum matches the October 14 backup archive.

## Follow-up: runtime policy evaluation

A later eight-case test of the runtime tool policy is documented in [Experiment 013](013-agent-policy-evaluation.md). It tests orchestration without retraining and should be read separately from these pre-policy base-versus-adapter results.
