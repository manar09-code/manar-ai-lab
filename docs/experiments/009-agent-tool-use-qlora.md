# Agent QLoRA Experiment Plan

## Goal

Measure whether QLoRA specialization improves tool-routing reliability for Manar AI Lab's own custom JSON tool protocol, without weakening direct-answer quality or knowledge-base abstention.

## Training data

- Base model: `Qwen/Qwen3-8B`
- SFT records: 80 total, 64 train / 16 validation
- Categories: direct answers, calculator, grounded RAG, unknown RAG requests, and RAG-then-calculator chains
- Loss: assistant turns only, so user/system/tool-result text is context rather than the target behavior
- QLoRA: 4-bit NF4, BF16 compute, double quantization, LoRA rank 16, alpha 32, dropout 0.05
- Training default: 3 epochs, per-device batch size 1, gradient accumulation 8, max conversation length 1536

## Sequence

1. Validate all JSONL rows on CPU.
2. Start the L40S only when ready.
3. Run `python llm/fine-tuning/train_qwen3_agent_qlora.py --smoke-test`.
4. Inspect logs and ensure the adapter is saved. If this fails, fix the issue before full training.
5. Run the full training script.
6. Compare base and adapter on the same held-out prompts with identical generation settings.
7. Save per-case JSON, aggregate results, generation time, peak VRAM, and errors.
8. Push code and metrics to GitHub; preserve adapter files outside Git unless the repo explicitly uses Git LFS.
9. Stop the instance.

## Interpretation

The initial dataset is synthetic and small. It is intended to validate the fine-tuning pipeline and test for measurable changes, not establish broad generalization. Report results even if the adapter fails to improve. Do not claim improvement from training loss alone. Compare tool-sequence accuracy, answer checks, unsupported-query abstention, latency, and VRAM. Keep this validation split separate from any final evaluation prompts added later.
