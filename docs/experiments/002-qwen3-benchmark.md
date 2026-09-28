# Experiment 002: Qwen3-8B Inference Benchmark

## Objective

Measure Qwen3-8B inference performance on the NVIDIA L40S using BF16 precision.

## Environment

- GPU: NVIDIA L40S
- VRAM: 48 GB
- Framework: PyTorch
- PyTorch: 2.14.0+cu126
- Transformers: 5.17.0
- Accelerate: 1.15.0
- Precision: BF16
- Model: Qwen/Qwen3-8B
- Runs per configuration: 3

## Prompt

> Explain the difference between REST APIs and GraphQL to a software engineering student.

## Results

| Max New Tokens | Avg Generation Time | Avg Tokens | Throughput | Peak VRAM |
|---:|---:|---:|---:|---:|
| 64 | 1.89 s | 64 | 33.82 tok/s | 15.28 GB |
| 128 | 3.40 s | 128 | 37.65 tok/s | 15.29 GB |
| 256 | 6.70 s | 256 | 38.22 tok/s | 15.30 GB |
| 512 | 13.44 s | 512 | 38.09 tok/s | 15.37 GB |

## Observations

- Throughput increased from short generations and stabilized around 38 tokens/second.
- The 256-token configuration reached the highest measured throughput at 38.22 tokens/second.
- Peak VRAM remained almost constant across all configurations.
- The 8B BF16 model uses approximately 15.3 GB of GPU memory.
- The L40S therefore has substantial remaining VRAM capacity for larger models, longer contexts, or additional inference components.

## Conclusion

Qwen3-8B runs successfully on the NVIDIA L40S with BF16 precision.

The benchmark establishes a reproducible baseline for future optimization and comparison against quantized models, fine-tuned models, RAG pipelines, and other inference configurations.

## Notes

The Hugging Face Hub was accessed without authentication. The model was already available locally after the initial download, so no authentication was required for this benchmark.
