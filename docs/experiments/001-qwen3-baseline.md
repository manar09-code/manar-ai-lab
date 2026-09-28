# Experiment 001: Qwen3-8B Baseline Inference

## Environment

- GPU: NVIDIA L40S
- VRAM: 48 GB
- Framework: PyTorch
- PyTorch: 2.14.0+cu126
- Transformers: 5.17.0
- Accelerate: 1.15.0
- Precision: BF16
- Model: Qwen/Qwen3-8B

## Results

| Metric | Result |
|---|---:|
| Model loading time | 64.59 s |
| VRAM allocated | 15.26 GB |
| Peak VRAM | 15.31 GB |
| Generated tokens | 256 |
| Generation time | 11.01 s |
| Throughput | 23.26 tokens/s |

## Prompt

> Explain what a REST API is to a software engineering student.

## Notes

The model successfully loaded and generated text on the NVIDIA L40S.

The generated output included the model's `<think>` reasoning section. This will need to be handled in the inference/API layer before production-style usage.

The Hugging Face download was performed without authentication.
