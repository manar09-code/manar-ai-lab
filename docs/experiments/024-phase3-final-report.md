# Phase 3: Evaluation Benchmark and Reliability

Generated: 2026-12-20T14:00:47.612447+00:00

## Benchmark

| Category | Cases |
|---|---:|
| direct_answer | 6 |
| calculator | 6 |
| rag_grounded | 6 |
| rag_unknown | 4 |
| multi_step | 8 |
| **Total** | **30** |

## Model comparison

| Metric | Base | QLoRA adapter |
|---|---:|---:|
| Tool-sequence accuracy | 100.00% | 100.00% |
| Answer-check accuracy | 100.00% | 100.00% |
| Joint success rate | 100.00% | 100.00% |
| Average latency (s) | 12.933 | 16.164 |
| Median latency (s) | 10.403 | 13.730 |
| Peak VRAM (GB) | 7.258 | 7.288 |
| Citation compliance | 64.29% | 57.14% |
| Grounded-counting success | 100.00% | 100.00% |

## Completed work

- Audited the 30-case benchmark structure and category coverage.
- Verified all 30 cases exist in both saved model evaluation results.
- Compared tool-sequence, answer-check and joint success metrics.
- Added and tested runtime citation safeguard.
- Added citation compliance auditing for saved evaluation results.
- Corrected exponent notation equivalence in grounded-counting evaluation.
- Verified all eight multi-step cases for both variants.
- Ran the full regression suite: 189 tests passed.

## Limitations

- Answer checks are heuristic and do not establish semantic correctness.
- Citation compliance checks source filename presence, not claim-level entailment.
- Historical saved benchmark answers predate the runtime citation safeguard; citation audit scores do not measure its effect.
- Only 14 cases were applicable to citation auditing.
- The saved benchmark results represent one recorded evaluation run, not repeated statistical trials.
- Grounded-counting checks validate recorded evidence, tool execution and outputs, not hidden model reasoning.
- No new model inference was performed during Phase 3 finalization.

## Status

offline evaluation and regression complete; limitations documented
